//! 40-Layer Pure-Integer Zero-FP Zero-Softmax `UORQ40` Browser WASM SIMD128 Runtime.
//!
//! Reads hot core, vocab, tokenizer, and streaming OPFS shards (`ple_hybrid` + `moe_L00..L39`)
//! directly via the single synchronous host import `env.host_read_at`, backed by OPFS
//! `FileSystemSyncAccessHandle` in a dedicated Web Worker (or `fs.readSync` in Node parity tests).
//!
//! Supports `q40_init_tokenizer_only(tok_len)` so WebGPU mode only holds the ~8.9 MB Qwen4
//! tokenizer in WASM memory instead of duplicating the 1.13 GB hot core + vocab.

use std::cell::UnsafeCell;
use std::io;
use std::slice;

use uor_r4_core::q40::format::{
    MoeShardReader, PleShardReader, Q40Config, RandomAccessRead, UorqFile,
    KIND_E8_240_G256_RAW, KIND_HYBRID_INT4_E8_RAW,
};
use uor_r4_core::q40::forward::{Q40Model, Q40State, QsaMode};
use uor_r4_core::q40::int_ops::{
    decode_e8_240_g256_row_q16, decode_int4_bp_g256_row_q16, decode_int4_bp_g64_row_q16,
    fnv1a_i32, make_e8_256_i8,
};
use uor_r4_core::q40::tokenizer::Q40Tokenizer;

#[link(wasm_import_module = "env")]
extern "C" {
    fn host_read_at(handle_id: u32, off_lo: u32, off_hi: u32, dst_ptr: u32, len: u32) -> i32;
}

const HANDLE_HOT_CORE: u32 = 0;
const HANDLE_VOCAB: u32 = 1;
const HANDLE_TOKENIZER: u32 = 2;
const HANDLE_PLE_HYBRID: u32 = 3;
const HANDLE_MOE_BASE: u32 = 4; // 4..43 => moe_L00..L39
const READ_CHUNK_BYTES: usize = 16 * 1024 * 1024; // 16 MiB

struct HostReader {
    handle_id: u32,
}

// Single-threaded WASM32 Web Worker runtime.
unsafe impl Send for HostReader {}
unsafe impl Sync for HostReader {}

impl RandomAccessRead for HostReader {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        let mut done = 0usize;
        while done < buf.len() {
            let cur_off = offset + done as u64;
            let want = (buf.len() - done).min(READ_CHUNK_BYTES);
            let n = unsafe {
                host_read_at(
                    self.handle_id,
                    cur_off as u32,
                    (cur_off >> 32) as u32,
                    buf.as_mut_ptr().add(done) as u32,
                    want as u32,
                )
            };
            if n <= 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "host_read_at failed",
                ));
            }
            done += n as usize;
        }
        Ok(())
    }
}

fn read_all_from_host(handle_id: u32, total_len: usize) -> io::Result<Vec<u8>> {
    let mut out = vec![0u8; total_len];
    let rd = HostReader { handle_id };
    rd.read_exact_at(&mut out, 0)?;
    Ok(out)
}

#[inline]
fn decode_qsa_mode(mode: u32) -> QsaMode {
    match mode {
        0 => QsaMode::CubicRational,
        1 => QsaMode::RatPoly8,
        _ => QsaMode::RatPoly16,
    }
}

struct TokCell(UnsafeCell<Option<Q40Tokenizer>>);
unsafe impl Sync for TokCell {}

struct ModelCell(UnsafeCell<Option<(Q40Model, Q40State)>>);
unsafe impl Sync for ModelCell {}

static TOK: TokCell = TokCell(UnsafeCell::new(None));
static MODEL: ModelCell = ModelCell(UnsafeCell::new(None));

#[inline]
fn with_tok<R>(f: impl FnOnce(&Q40Tokenizer) -> R) -> Option<R> {
    let slot = unsafe { &*TOK.0.get() };
    slot.as_ref().map(f)
}

#[inline]
fn with_model<R>(f: impl FnOnce(&mut Q40Model, &mut Q40State) -> R) -> Option<R> {
    let slot = unsafe { &mut *MODEL.0.get() };
    slot.as_mut().map(|(m, s)| f(m, s))
}

#[no_mangle]
pub extern "C" fn q40_alloc(len: u32) -> u32 {
    if len == 0 {
        return 0;
    }
    let mut v = Vec::<u8>::with_capacity(len as usize);
    let ptr = v.as_mut_ptr();
    std::mem::forget(v);
    ptr as u32
}

#[no_mangle]
pub extern "C" fn q40_free(ptr: u32, len: u32) {
    if ptr == 0 || len == 0 {
        return;
    }
    unsafe {
        let _ = Vec::from_raw_parts(ptr as *mut u8, 0, len as usize);
    }
}

/// Load ONLY the Qwen4 tokenizer (`uorq40_tokenizer.bin`, ~8.9 MB) for WebGPU mode.
#[no_mangle]
pub extern "C" fn q40_init_tokenizer_only(tok_len: u32) -> i32 {
    let tok_bytes = match read_all_from_host(HANDLE_TOKENIZER, tok_len as usize) {
        Ok(b) => b,
        Err(_) => return -5,
    };
    let tok = match Q40Tokenizer::from_bytes(&tok_bytes) {
        Ok(t) => t,
        Err(_) => return -6,
    };
    unsafe {
        *TOK.0.get() = Some(tok);
        *MODEL.0.get() = None;
    }
    0
}

#[no_mangle]
pub extern "C" fn q40_init(hot_len: u32, vocab_len: u32, tok_len: u32, max_ctx: u32) -> i32 {
    let cfg = Q40Config::qwen4_35b_a3b();
    let hot_bytes = match read_all_from_host(HANDLE_HOT_CORE, hot_len as usize) {
        Ok(b) => b,
        Err(_) => return -1,
    };
    let hot = match UorqFile::from_bytes(hot_bytes) {
        Ok(f) => f,
        Err(_) => return -2,
    };
    let output_hot = if vocab_len > 0 {
        let vb = match read_all_from_host(HANDLE_VOCAB, vocab_len as usize) {
            Ok(b) => b,
            Err(_) => return -3,
        };
        match UorqFile::from_bytes(vb) {
            Ok(f) => Some(f),
            Err(_) => return -4,
        }
    } else {
        None
    };
    let tok_bytes = match read_all_from_host(HANDLE_TOKENIZER, tok_len as usize) {
        Ok(b) => b,
        Err(_) => return -5,
    };
    let tok = match Q40Tokenizer::from_bytes(&tok_bytes) {
        Ok(t) => t,
        Err(_) => return -6,
    };
    let ple = match PleShardReader::open_reader(Box::new(HostReader {
        handle_id: HANDLE_PLE_HYBRID,
    })) {
        Ok(p) => p,
        Err(_) => return -7,
    };
    let mut moe_readers = Vec::with_capacity(cfg.n_layer);
    for il in 0..cfg.n_layer {
        let rd = match MoeShardReader::open_reader(Box::new(HostReader {
            handle_id: HANDLE_MOE_BASE + il as u32,
        })) {
            Ok(r) => r,
            Err(_) => return -10 - (il as i32),
        };
        moe_readers.push(rd);
    }
    let ctx = if max_ctx == 0 { 2048 } else { max_ctx as usize };
    let state = Q40State::new(&cfg);
    let model = match Q40Model::from_parts(cfg, hot, output_hot, moe_readers, ple, ctx) {
        Ok(m) => m,
        Err(_) => return -100,
    };
    unsafe {
        *TOK.0.get() = Some(tok);
        *MODEL.0.get() = Some((model, state));
    }
    0
}

#[no_mangle]
pub extern "C" fn q40_reset() -> i32 {
    match with_model(|_, state| state.reset()) {
        Some(()) => 0,
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn q40_tokenize(utf8_ptr: u32, utf8_len: u32, out_ids_ptr: u32, max_ids: u32) -> i32 {
    let text = if utf8_len == 0 {
        ""
    } else {
        let bytes = unsafe { slice::from_raw_parts(utf8_ptr as *const u8, utf8_len as usize) };
        match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => return -2,
        }
    };
    match with_tok(|tok| {
        let ids = tok.encode(text);
        let n = ids.len().min(max_ids as usize);
        if n > 0 && out_ids_ptr != 0 {
            let out = unsafe { slice::from_raw_parts_mut(out_ids_ptr as *mut i32, n) };
            out.copy_from_slice(&ids[..n]);
        }
        ids.len() as i32
    }) {
        Some(n) => n,
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn q40_detokenize_one(tok_id: i32, out_utf8_ptr: u32, max_bytes: u32) -> i32 {
    match with_tok(|tok| {
        let piece = tok.decode_token(tok_id);
        let n = piece.len().min(max_bytes as usize);
        if n > 0 && out_utf8_ptr != 0 {
            let out = unsafe { slice::from_raw_parts_mut(out_utf8_ptr as *mut u8, n) };
            out.copy_from_slice(&piece[..n]);
        }
        piece.len() as i32
    }) {
        Some(n) => n,
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn q40_step(tok_id: i32, compute_next: u32, qsa_mode: u32) -> i32 {
    match with_model(|model, state| {
        match model.forward_token_argmax(tok_id, state, decode_qsa_mode(qsa_mode), compute_next != 0)
        {
            Ok(id) => id,
            Err(_) => -2,
        }
    }) {
        Some(v) => v,
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn q40_step_fnv1a64(tok_id: i32, qsa_mode: u32) -> u64 {
    match with_model(|model, state| {
        match model.forward_token_opt(tok_id, state, decode_qsa_mode(qsa_mode), None, true) {
            Ok(logits) => fnv1a_i32(&logits),
            Err(_) => 0,
        }
    }) {
        Some(h) => h,
        None => 0,
    }
}

/// Decode one `token_embd.weight` row from OPFS directly into Q16 `i32` for WebGPU mode
/// (saves ~93 MB VRAM by keeping `token_embd.weight` strictly on OPFS disk).
#[no_mangle]
pub extern "C" fn q40_decode_emb_row(
    handle_id: u32,
    tensor_off_lo: u32,
    tensor_off_hi: u32,
    kind: u32,
    d_model: u32,
    hot_rows: u32,
    tok_id: i32,
    out_q16_ptr: u32,
) -> i32 {
    if out_q16_ptr == 0 || d_model == 0 || (d_model % 64) != 0 {
        return -1;
    }
    let d = d_model as usize;
    let base_off = ((tensor_off_hi as u64) << 32) | (tensor_off_lo as u64);
    let t_idx = tok_id.max(0) as usize;
    let rd = HostReader { handle_id };
    let out = unsafe { slice::from_raw_parts_mut(out_q16_ptr as *mut i32, d) };
    let e8_tab = make_e8_256_i8();
    if kind == KIND_HYBRID_INT4_E8_RAW {
        let hr = hot_rows as usize;
        let hot_rb = (d / 256) * 132;
        let tail_rb = (d / 256) * 34;
        if t_idx < hr {
            let mut row = vec![0u8; hot_rb];
            if rd
                .read_exact_at(&mut row, base_off + 8 + (t_idx * hot_rb) as u64)
                .is_err()
            {
                return -2;
            }
            decode_int4_bp_g256_row_q16(&row, out);
        } else {
            let mut row = vec![0u8; tail_rb];
            if rd
                .read_exact_at(
                    &mut row,
                    base_off + 8 + (hr * hot_rb) as u64 + ((t_idx - hr) * tail_rb) as u64,
                )
                .is_err()
            {
                return -2;
            }
            decode_e8_240_g256_row_q16(&row, &e8_tab, out);
        }
    } else if kind == KIND_E8_240_G256_RAW {
        let row_b = (d / 256) * 34;
        let mut row = vec![0u8; row_b];
        if rd
            .read_exact_at(&mut row, base_off + (t_idx * row_b) as u64)
            .is_err()
        {
            return -2;
        }
        decode_e8_240_g256_row_q16(&row, &e8_tab, out);
    } else {
        let row_b = (d / 64) * 36;
        let mut row = vec![0u8; row_b];
        if rd
            .read_exact_at(&mut row, base_off + (t_idx * row_b) as u64)
            .is_err()
        {
            return -2;
        }
        decode_int4_bp_g64_row_q16(&row, out);
    }
    0
}
