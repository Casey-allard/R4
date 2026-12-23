//! `uor-r4-q40-serve` — Native pure-integer 40-layer UOR-R4 (`UORQ40`) CLI runtime.
//! Zero `llama.cpp`, zero Python, zero softmax / dense FP matmul in serving.

#[cfg(feature = "cuda")]
mod cuda_rt;

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;
use uor_r4_core::q40::format::{OracleRef, UorqFile, KIND_Q16_VEC};
use uor_r4_core::q40::forward::{Q40Model, Q40State, QsaMode};
use uor_r4_core::q40::int_ops::{fnv1a_i32, splitmix64, Q40Luts};
use uor_r4_core::q40::tokenizer::Q40Tokenizer;

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn json_get_string(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\":", key);
    let idx = line.find(&pat)?;
    let rest = line[idx + pat.len()..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut chars = rest[1..].chars();
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let hex: String = (0..4).filter_map(|_| chars.next()).collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(uc) = char::from_u32(code) {
                            out.push(uc);
                        }
                    }
                }
                other => out.push(other),
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

fn json_get_usize(line: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{}\":", key);
    let idx = line.find(&pat)?;
    let rest = line[idx + pat.len()..].trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn eval_score_logits(logits: &[i32], tgt: usize) -> (f64, bool, bool) {
    let mut mx = logits[0];
    let mut argmx = 0usize;
    for (v, &lv) in logits.iter().enumerate().skip(1) {
        if lv > mx {
            mx = lv;
            argmx = v;
        }
    }
    let lt = logits[tgt];
    let mut greater = 0usize;
    let mut se = 0.0f64;
    let mx_f = (mx as f64) / 65536.0;
    let lt_f = (lt as f64) / 65536.0;
    // Evaluation-only f64 cross-entropy loss (never used inside serving).
    for &lv in logits {
        if lv > lt {
            greater += 1;
        }
        let d = (lv as f64) / 65536.0 - mx_f;
        if d >= -24.0 {
            se += d.exp();
        }
    }
    let nll = mx_f + se.ln() - lt_f;
    (nll, argmx == tgt, greater < 5)
}

fn load_val_seqs(data_path: &str, val_offset: u64, n_eval: usize, seq_len: usize) -> io::Result<Vec<Vec<i32>>> {
    let bytes = std::fs::read(data_path)?;
    let total_tok = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let read_n = (total_tok - val_offset).min((n_eval * 2) as u64) as usize;
    let start = 64 + (val_offset as usize) * 2;
    let mut raw = Vec::with_capacity(read_n);
    for i in 0..read_n {
        let p = start + i * 2;
        raw.push(u16::from_le_bytes([bytes[p], bytes[p + 1]]));
    }
    let mut seqs = Vec::new();
    let mut pos = 0usize;
    let mut collected = 0usize;
    while pos < raw.len() && collected < n_eval {
        while pos < raw.len() && raw[pos] >= 32764 {
            pos += 1;
        }
        let mut s = Vec::new();
        while pos < raw.len() && raw[pos] < 32764 && s.len() < seq_len {
            s.push(raw[pos] as i32);
            pos += 1;
        }
        if s.len() >= 32 {
            collected += s.len() - 1;
            seqs.push(s);
        }
    }
    Ok(seqs)
}

#[cfg(feature = "cuda")]
#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let f = v.to_bits();
    let sign = ((f >> 16) & 0x8000) as u16;
    let exp = ((f >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = f & 0x7FFFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - exp);
        sign | (((m + 0x1000) >> 13) as u16)
    } else if exp >= 31 {
        sign | 0x7BFF
    } else {
        let mut m10 = (mant + 0x1000) >> 13;
        let mut e = exp;
        if m10 >= 1024 {
            m10 = 0;
            e += 1;
            if e >= 31 {
                return sign | 0x7BFF;
            }
        }
        sign | ((e as u16) << 10) | (m10 as u16)
    }
}

#[cfg(feature = "cuda")]
fn load_disjoint_train_seqs(data_path: &str, max_tok: usize, seq_len: usize) -> io::Result<Vec<Vec<i32>>> {
    const VAL_OFFSET_LIMIT: u64 = 654_250_223;
    let bytes = std::fs::read(data_path)?;
    let total_tok = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let stride = 12_000_000u64; // spread across magicoder / opencode / chat / prose strictly < 600M
    let mut seqs = Vec::new();
    let mut collected = 0usize;
    let mut chunk_idx = 0u64;
    while collected < max_tok {
        let base_off = chunk_idx * stride + 1024;
        assert!(base_off + (seq_len as u64) * 4 < VAL_OFFSET_LIMIT && base_off + (seq_len as u64) * 4 < total_tok,
                "train offset violated disjoint val boundary!");
        let start = 64 + (base_off as usize) * 2;
        let take = (seq_len * 4).min((VAL_OFFSET_LIMIT - base_off) as usize);
        let mut s = Vec::new();
        let mut p = 0usize;
        while p < take && u16::from_le_bytes([bytes[start + p * 2], bytes[start + p * 2 + 1]]) >= 32764 {
            p += 1;
        }
        while p < take && s.len() < seq_len {
            let tok = u16::from_le_bytes([bytes[start + p * 2], bytes[start + p * 2 + 1]]);
            if tok >= 32764 {
                break;
            }
            s.push(tok as i32);
            p += 1;
        }
        if s.len() >= 64 {
            let keep = s.len().min(max_tok - collected);
            s.truncate(keep);
            collected += s.len();
            seqs.push(s);
        }
        chunk_idx += 1;
    }
    Ok(seqs)
}

#[cfg(feature = "cuda")]
struct HealTapBuf {
    is_teacher: bool,
    tok_g: usize,
    seq_start: usize,
    pos: usize,
    max_seq: usize,
    _n_tok: usize,
    t_ffn: Vec<Vec<u16>>,
    t_moe: Vec<Vec<u16>>,
    s_cur: Vec<Vec<u16>>,
    s_moe: Vec<Vec<u16>>,
    // Per QSA slot (0..10 for layers 3,7,...,39)
    qsa_to: Vec<Vec<f32>>,
    qsa_bd: Vec<Vec<f32>>,
    qsa_qi: Vec<Vec<u8>>,
    qsa_qg: Vec<Vec<f32>>,
    qsa_ki: Vec<Vec<u8>>,
    qsa_kg: Vec<Vec<f32>>,
    qsa_vv: Vec<Vec<f32>>,
    qsa_gs: Vec<Vec<f32>>,
    cur_qn_q16: Vec<Vec<i32>>, // per QSA slot scratch
    cur_kn_seq: Vec<Vec<Vec<i32>>>, // per QSA slot [t][512]
    hopf_cb: uor_r4_core::weight_codes::Hopf2ICodebook,
    luts: Q40Luts,
}

#[cfg(feature = "cuda")]
extern "C" fn heal_tap_callback(il: i32, kind: i32, d_ptr: *const i32, n: i32, user: *mut std::ffi::c_void) {
    let st = unsafe { &mut *(user as *mut HealTapBuf) };
    let lu = il as usize;
    let mut h = vec![0i32; n as usize];
    cuda_rt::Q40CudaEngine::copy_d2h_i32(d_ptr, &mut h);
    let tok_g = st.tok_g;
    if st.is_teacher {
        if kind == 7 {
            let dst = &mut st.t_moe[lu][tok_g * 2048..(tok_g + 1) * 2048];
            for (o, &v) in dst.iter_mut().zip(h.iter()) {
                *o = f32_to_f16_bits(v as f32 / 65536.0);
            }
        } else if kind == 8 {
            let dst = &mut st.t_ffn[lu][tok_g * 2048..(tok_g + 1) * 2048];
            for (o, &v) in dst.iter_mut().zip(h.iter()) {
                *o = f32_to_f16_bits(v as f32 / 65536.0);
            }
        } else if kind == 1 && (il % 4 == 3) {
            let qi = lu / 4;
            let dst = &mut st.qsa_to[qi][tok_g * 4096..(tok_g + 1) * 4096];
            for (o, &v) in dst.iter_mut().zip(h.iter()) {
                *o = v as f32 / 65536.0;
            }
        }
    } else {
        if kind == 6 {
            let dst = &mut st.s_cur[lu][tok_g * 2048..(tok_g + 1) * 2048];
            for (o, &v) in dst.iter_mut().zip(h.iter()) {
                *o = f32_to_f16_bits(v as f32 / 65536.0);
            }
        } else if kind == 7 {
            let dst = &mut st.s_moe[lu][tok_g * 2048..(tok_g + 1) * 2048];
            for (o, &v) in dst.iter_mut().zip(h.iter()) {
                *o = f32_to_f16_bits(v as f32 / 65536.0);
            }
        } else if il % 4 == 3 {
            let qi = lu / 4;
            match kind {
                2 => {
                    // qsa_qn [16 * 256]
                    st.cur_qn_q16[qi] = h.clone();
                    for head in 0..16 {
                        for b in 0..64 {
                            let o = head * 256 + b * 4;
                            let (id, gn) = uor_r4_core::q40::int_ops::quantize_nearest_2i_q16(
                                &st.hopf_cb, &[h[o], h[o + 1], h[o + 2], h[o + 3]],
                            );
                            let idx = (tok_g * 16 + head) * 64 + b;
                            st.qsa_qi[qi][idx] = id;
                            st.qsa_qg[qi][idx] = gn as f32 / 65536.0;
                        }
                    }
                }
                3 => {
                    // qsa_gate [16 * 256] -> sigmoid(gate)
                    let dst = &mut st.qsa_gs[qi][tok_g * 4096..(tok_g + 1) * 4096];
                    for (o, &v) in dst.iter_mut().zip(h.iter()) {
                        *o = st.luts.sigmoid_q16(v) as f32 / 65536.0;
                    }
                }
                4 => {
                    // qsa_kn_cur [2 * 256]
                    if st.pos == 0 {
                        st.cur_kn_seq[qi].clear();
                    }
                    for head in 0..2 {
                        for b in 0..64 {
                            let o = head * 256 + b * 4;
                            let (id, gn) = uor_r4_core::q40::int_ops::quantize_nearest_2i_q16(
                                &st.hopf_cb, &[h[o], h[o + 1], h[o + 2], h[o + 3]],
                            );
                            let idx = (tok_g * 2 + head) * 64 + b;
                            st.qsa_ki[qi][idx] = id;
                            st.qsa_kg[qi][idx] = gn as f32 / 65536.0;
                        }
                    }
                    st.cur_kn_seq[qi].push(h);
                    // Precompute base_dot = q·k / 16 for t = 0..=pos
                    let max_s = st.max_seq;
                    for head in 0..16 {
                        let kvh = head / 8;
                        let qh = &st.cur_qn_q16[qi][head * 256..(head + 1) * 256];
                        for t in 0..=st.pos {
                            let kt = &st.cur_kn_seq[qi][t][kvh * 256..(kvh + 1) * 256];
                            let mut dot = 0.0f64;
                            for j in 0..256 {
                                dot += (qh[j] as f64 / 65536.0) * (kt[j] as f64 / 65536.0);
                            }
                            st.qsa_bd[qi][(tok_g * 16 + head) * max_s + t] = (dot / 16.0) as f32;
                        }
                    }
                    let _ = st.seq_start;
                }
                5 => {
                    // qsa_v_cur [2 * 256]
                    let dst = &mut st.qsa_vv[qi][tok_g * 512..(tok_g + 1) * 512];
                    for (o, &v) in dst.iter_mut().zip(h.iter()) {
                        *o = v as f32 / 65536.0;
                    }
                }
                _ => {}
            }
        }
    }
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();

    if let Some(out_path) = parse_arg(&args, "--emit-luts") {
        let luts = Q40Luts::build();
        let mut s = String::new();
        s.push_str("// Auto-generated exact Q16 integer LUTs from uor-r4-core::q40::int_ops::Q40Luts\n");
        let emit_arr = |buf: &mut String, name: &str, arr: &[i32; 257]| {
            buf.push_str(&format!("export const {}: readonly number[] = [", name));
            for (i, v) in arr.iter().enumerate() {
                if i > 0 {
                    buf.push(',');
                }
                buf.push_str(&v.to_string());
            }
            buf.push_str("];\n");
        };
        emit_arr(&mut s, "Q40_LUT_SIGMOID", &luts.sigmoid);
        emit_arr(&mut s, "Q40_LUT_SOFTPLUS", &luts.softplus);
        emit_arr(&mut s, "Q40_LUT_DECAY_EXP", &luts.decay_exp);
        std::fs::write(&out_path, s)?;
        println!("[emit-luts] wrote {}", out_path);
        return Ok(());
    }

    if let Some(out_path) = parse_arg(&args, "--emit-2i-bin") {
        let cb = uor_r4_core::weight_codes::Hopf2ICodebook::build();
        let alg = uor_r4_core::hopf2i::Hopf2IGroupAlgebra::build(&cb);
        let tbl = uor_r4_core::s3_harmonics::S3HarmonicTable::build(&cb, &alg);
        let mut b = Vec::with_capacity(120 * 4 + 120 * 4 + 30 * 4 + 120 * 120);
        for i in 0..120 { for k in 0..4 { b.push(cb.z_phi_a[i][k] as u8); } }
        for i in 0..120 { for k in 0..4 { b.push(cb.z_phi_b[i][k] as u8); } }
        for i in 0..30 { for k in 0..4 { b.push(cb.coset_table[i][k]); } }
        for q in 0..120 { b.extend_from_slice(&tbl.rel_class_lut[q]); }
        std::fs::write(&out_path, &b)?;
        println!("[emit-2i-bin] wrote {} ({} bytes)", out_path, b.len());
        return Ok(());
    }

    if let Some(out_path) = parse_arg(&args, "--emit-s3-tables") {
        let cb = uor_r4_core::weight_codes::Hopf2ICodebook::build();
        let alg = uor_r4_core::hopf2i::Hopf2IGroupAlgebra::build(&cb);
        let tbl = uor_r4_core::s3_harmonics::S3HarmonicTable::build(&cb, &alg);
        let mut s = String::new();
        s.push_str("// Auto-generated exact Pillar 3 2I / S^3 9-class tables from uor-r4-core\n");
        s.push_str("// DO NOT EDIT BY HAND — regenerate with `uor-r4-q40-serve --emit-s3-tables <path>`.\n\n");
        s.push_str("export const Q40_2I_ZPHI_A: readonly number[] = [");
        let mut first = true;
        for i in 0..120 {
            for k in 0..4 {
                if !first { s.push(','); }
                first = false;
                s.push_str(&cb.z_phi_a[i][k].to_string());
            }
        }
        s.push_str("];\nexport const Q40_2I_ZPHI_B: readonly number[] = [");
        first = true;
        for i in 0..120 {
            for k in 0..4 {
                if !first { s.push(','); }
                first = false;
                s.push_str(&cb.z_phi_b[i][k].to_string());
            }
        }
        s.push_str("];\nexport const Q40_2I_COSET: readonly number[] = [");
        first = true;
        for b in 0..30 {
            for p in 0..4 {
                if !first { s.push(','); }
                first = false;
                s.push_str(&cb.coset_table[b][p].to_string());
            }
        }
        s.push_str("];\n");
        let mut rel = Vec::with_capacity(120 * 120);
        for q in 0..120 {
            rel.extend_from_slice(&tbl.rel_class_lut[q]);
        }
        const B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut b64 = String::with_capacity((rel.len() + 2) / 3 * 4);
        for ch in rel.chunks(3) {
            let b0 = ch[0] as u32;
            let b1 = if ch.len() > 1 { ch[1] as u32 } else { 0 };
            let b2 = if ch.len() > 2 { ch[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            b64.push(B64[((n >> 18) & 63) as usize] as char);
            b64.push(B64[((n >> 12) & 63) as usize] as char);
            b64.push(if ch.len() > 1 { B64[((n >> 6) & 63) as usize] as char } else { '=' });
            b64.push(if ch.len() > 2 { B64[(n & 63) as usize] as char } else { '=' });
        }
        s.push_str(&format!("export const Q40_S3_REL_CLASS_B64 = \"{}\";\n", b64));
        std::fs::write(&out_path, s)?;
        println!("[emit-s3-tables] wrote {} (rel_bytes={} b64_len={})", out_path, rel.len(), b64.len());
        return Ok(());
    }

    if let Some(pos_idx) = args.iter().position(|a| a == "--emit-micro-v3") {
        if pos_idx + 2 >= args.len() {
            eprintln!("Usage: --emit-micro-v3 <in_micro.bin> <out_micro_v3.bin>");
            std::process::exit(1);
        }
        let in_p = PathBuf::from(&args[pos_idx + 1]);
        let out_p = PathBuf::from(&args[pos_idx + 2]);
        let f = UorqFile::load(&in_p)?;
        let mut recs: Vec<(String, u32, [u64; 4], u32, Vec<u8>)> = Vec::with_capacity(f.tensors.len() + 1);
        for m in &f.tensors {
            if m.name == "blk.3.attn_s3_class.weight" {
                continue;
            }
            recs.push((m.name.clone(), m.rank, m.dims, m.kind, f.tensor_bytes(&m.name).to_vec()));
        }
        let mut rng: u64 = 0x5333_4d49_4352_4f33;
        let mut s3_bytes = Vec::with_capacity(4 * 9 * 4);
        for _ in 0..(4 * 9) {
            let r = (splitmix64(&mut rng) % 10487) as i32 - 5243; // [-0.08..+0.08] in Q16
            let q = if r == 0 { 1311 } else { r }; // ensure every entry is non-zero
            s3_bytes.extend_from_slice(&q.to_le_bytes());
        }
        recs.push(("blk.3.attn_s3_class.weight".to_string(), 2, [9, 4, 1, 1], KIND_Q16_VEC, s3_bytes));
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"UORQ");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(recs.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&f.flags.to_le_bytes());
        let db_pos = hdr.len();
        hdr.extend_from_slice(&0u64.to_le_bytes());
        let mut cur: u64 = 0;
        for (nm, rk, dims, kind, data) in &recs {
            cur = (cur + 63) & !63;
            hdr.extend_from_slice(&(nm.len() as u32).to_le_bytes());
            hdr.extend_from_slice(nm.as_bytes());
            hdr.extend_from_slice(&rk.to_le_bytes());
            for d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
            hdr.extend_from_slice(&kind.to_le_bytes());
            hdr.extend_from_slice(&0u32.to_le_bytes());
            hdr.extend_from_slice(&cur.to_le_bytes());
            hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
            cur += data.len() as u64;
        }
        while hdr.len() % 64 != 0 { hdr.push(0); }
        let db = hdr.len() as u64;
        hdr[db_pos..db_pos + 8].copy_from_slice(&db.to_le_bytes());
        let mut out = hdr;
        let mut wr: u64 = 0;
        for (_, _, _, _, data) in &recs {
            let al = (wr + 63) & !63;
            if al > wr { out.resize(out.len() + (al - wr) as usize, 0); wr = al; }
            out.extend_from_slice(data);
            wr += data.len() as u64;
        }
        std::fs::write(&out_p, &out)?;
        println!("[emit-micro-v3] wrote {} ({} bytes, {} tensors)", out_p.display(), out.len(), recs.len());
        return Ok(());
    }

    let qsa_mode = match parse_arg(&args, "--qsa-mode").as_deref() {
        Some("diag-softmax") => QsaMode::DiagSoftmax,
        Some("ratpoly8") => QsaMode::RatPoly8,
        Some("ratpoly16") => QsaMode::RatPoly16,
        _ => QsaMode::CubicRational,
    };
    let use_cuda = has_flag(&args, "--cuda");

    if let Some(micro_path) = parse_arg(&args, "--micro") {
        let mut model = Q40Model::load_micro(&PathBuf::from(&micro_path), 128)?;
        if has_flag(&args, "--s3-null-ctrl") {
            model.s3_null_ctrl = Some(uor_r4_core::s3_harmonics::NullControlLut::new_shuffled_2i(0x5330_1234_5678u64));
        }
        if has_flag(&args, "--plant-s3-flip") {
            if let Some(m) = model.hot.meta("blk.3.attn_s3_class.weight") {
                let off = (model.hot.data_base + m.offset) as usize;
                model.hot.bytes[off + 4 * 4 + 2] ^= 0x04;
            }
        }
        if has_flag(&args, "--plant-moe-flip") {
            let m = model.hot.meta("blk.0.ffn_gate_exps.weight").unwrap();
            let off = (model.hot.data_base + m.offset) as usize;
            if let uor_r4_core::q40::forward::MoeSource::InMemory(ref mut f) = model.moe {
                f.bytes[off] ^= 1;
            }
        }
        if has_flag(&args, "--plant-ple-flip") {
            if let uor_r4_core::q40::forward::PleSource::InMemory(ref mut b) = model.ple {
                b[0] ^= 1;
            }
        }
        let tokens: Vec<i32> = (1..=8).map(|i| i * 7 + 3).collect();
        let mut st = Q40State::new(&model.cfg);
        let t0 = Instant::now();
        let mut cpu_logits = Vec::new();
        for &tok in &tokens {
            cpu_logits = model.forward_token(tok, &mut st, qsa_mode, None)?;
        }
        let dt = t0.elapsed().as_secs_f64();
        let h_cpu = fnv1a_i32(&cpu_logits);
        let top1_cpu = cpu_logits.iter().enumerate().max_by_key(|(_, &v)| v).map(|(i, _)| i).unwrap_or(0);
        println!(
            "[micro-cpu] tokens={} mode={:?} top1={} logits_fnv1a64=0x{:016x} elapsed={:.3}s ({:.2} tok/s)",
            tokens.len(), qsa_mode, top1_cpu, h_cpu, dt, tokens.len() as f64 / dt
        );

        #[cfg(feature = "cuda")]
        if use_cuda {
            let mut gpu = cuda_rt::Q40CudaEngine::from_model(&model, None, 128)?;
            let mut gpu_logits = vec![0i32; model.cfg.vocab_size];
            let mut top1_gpu = 0i32;
            let tg0 = Instant::now();
            for (ti, &tok) in tokens.iter().enumerate() {
                if ti + 1 == tokens.len() {
                    gpu.forward_token(tok, qsa_mode, Some(&mut gpu_logits), Some(&mut top1_gpu))?;
                } else {
                    gpu.forward_token(tok, qsa_mode, None, None)?;
                }
            }
            let dtg = tg0.elapsed().as_secs_f64();
            let h_gpu = fnv1a_i32(&gpu_logits);
            let max_diff = cpu_logits.iter().zip(gpu_logits.iter()).map(|(a, b)| (a - b).abs()).max().unwrap_or(0);
            println!(
                "[micro-gpu] tokens={} mode={:?} top1={} logits_fnv1a64=0x{:016x} max_abs_diff={} elapsed={:.3}s ({:.2} tok/s)",
                tokens.len(), qsa_mode, top1_gpu, h_gpu, max_diff, dtg, tokens.len() as f64 / dtg
            );
            if max_diff != 0 || h_gpu != h_cpu {
                for (i, (a, b)) in cpu_logits.iter().zip(gpu_logits.iter()).enumerate() {
                    if a != b {
                        eprintln!("  first diff idx={} cpu={} gpu={}", i, a, b);
                        break;
                    }
                }
                std::process::exit(2);
            }
            println!("[micro-parity] EXACT_MATCH CPU == CUDA (max_abs_diff=0)");
        }

        if let Some(json_out) = parse_arg(&args, "--dump-json") {
            let mut s = format!("{{\"fnv1a64\":\"0x{:016x}\",\"top1\":{},\"logits\":[", h_cpu, top1_cpu);
            for (i, v) in cpu_logits.iter().enumerate() {
                if i > 0 { s.push(','); }
                s.push_str(&v.to_string());
            }
            s.push_str("]}\n");
            std::fs::write(json_out, s)?;
        }
        return Ok(());
    }

    if let Some(dir) = parse_arg(&args, "--model-dir") {
        let dir_p = PathBuf::from(&dir);
        let t_load = Instant::now();
        let out_file = parse_arg(&args, "--output-file");
        let ple_file = parse_arg(&args, "--ple-file");
        let mut model = if let Some(ref pf) = ple_file {
            Q40Model::load_dir_with(&dir_p, 1024, out_file.as_deref(), pf)?
        } else {
            Q40Model::load_dir(&dir_p, 1024)?
        };
        if let Some(alpha_s) = parse_arg(&args, "--moe-alpha") {
            if let Ok(a) = alpha_s.parse::<f64>() {
                model.moe_alpha_q16 = (a * 65536.0).round() as i32;
            }
        }
        if has_flag(&args, "--s3-null-ctrl") {
            model.s3_null_ctrl = Some(uor_r4_core::s3_harmonics::NullControlLut::new_shuffled_2i(0x5330_1234_5678u64));
        }
        println!(
            "[q40] loaded hot_core ({} tensors) + 40 MoE + PLE in {:.2}s",
            model.hot.tensors.len(),
            t_load.elapsed().as_secs_f64()
        );

        #[cfg(feature = "cuda")]
        if use_cuda {
            if let Some(dump_dir) = parse_arg(&args, "--dump-heal-data") {
                let teacher_dir = PathBuf::from(parse_arg(&args, "--teacher-dir").expect("--teacher-dir required"));
                let data_path = parse_arg(&args, "--data").expect("--data required");
                let max_tok: usize = parse_arg(&args, "--n-tok").and_then(|v| v.parse().ok()).unwrap_or(4096);
                let seq_len: usize = parse_arg(&args, "--seq-len").and_then(|v| v.parse().ok()).unwrap_or(256);
                std::fs::create_dir_all(&dump_dir)?;
                let seqs = load_disjoint_train_seqs(&data_path, max_tok, seq_len)?;
                let mut seq_starts = Vec::with_capacity(seqs.len());
                let mut seq_lens = Vec::with_capacity(seqs.len());
                let mut n_tok = 0usize;
                let mut max_s = 0usize;
                for s in &seqs {
                    seq_starts.push(n_tok as i32);
                    seq_lens.push(s.len() as i32);
                    n_tok += s.len();
                    max_s = max_s.max(s.len());
                }
                println!("[dump-heal] n_tok={} n_seqs={} max_seq={} (strictly < 654,250,223)", n_tok, seqs.len(), max_s);
                let mut tap = HealTapBuf {
                    is_teacher: true,
                    tok_g: 0,
                    seq_start: 0,
                    pos: 0,
                    max_seq: max_s,
                    _n_tok: n_tok,
                    t_ffn: (0..40).map(|_| vec![0u16; n_tok * 2048]).collect(),
                    t_moe: (0..40).map(|_| vec![0u16; n_tok * 2048]).collect(),
                    s_cur: (0..40).map(|_| vec![0u16; n_tok * 2048]).collect(),
                    s_moe: (0..40).map(|_| vec![0u16; n_tok * 2048]).collect(),
                    qsa_to: (0..10).map(|_| vec![0f32; n_tok * 4096]).collect(),
                    qsa_bd: (0..10).map(|_| vec![0f32; n_tok * 16 * max_s]).collect(),
                    qsa_qi: (0..10).map(|_| vec![0u8; n_tok * 16 * 64]).collect(),
                    qsa_qg: (0..10).map(|_| vec![0f32; n_tok * 16 * 64]).collect(),
                    qsa_ki: (0..10).map(|_| vec![0u8; n_tok * 2 * 64]).collect(),
                    qsa_kg: (0..10).map(|_| vec![0f32; n_tok * 2 * 64]).collect(),
                    qsa_vv: (0..10).map(|_| vec![0f32; n_tok * 512]).collect(),
                    qsa_gs: (0..10).map(|_| vec![0f32; n_tok * 4096]).collect(),
                    cur_qn_q16: (0..10).map(|_| Vec::new()).collect(),
                    cur_kn_seq: (0..10).map(|_| Vec::new()).collect(),
                    hopf_cb: uor_r4_core::weight_codes::Hopf2ICodebook::build(),
                    luts: Q40Luts::build(),
                };
                // 1) Teacher pass (v1 diag_softmax)
                let t_mod = Q40Model::load_dir(&teacher_dir, 1024)?;
                let mut t_gpu = cuda_rt::Q40CudaEngine::from_model(&t_mod, Some(&teacher_dir), 1024)?;
                let tap_ptr = (&mut tap as *mut HealTapBuf) as *mut std::ffi::c_void;
                t_gpu.set_tap_cb(Some(heal_tap_callback), tap_ptr);
                let tt0 = Instant::now();
                let mut tg = 0usize;
                for s in &seqs {
                    t_gpu.reset()?;
                    tap.seq_start = tg;
                    for (p, &tok) in s.iter().enumerate() {
                        tap.tok_g = tg;
                        tap.pos = p;
                        t_gpu.forward_token(tok, QsaMode::DiagSoftmax, None, None)?;
                        tg += 1;
                    }
                }
                t_gpu.set_tap_cb(None, std::ptr::null_mut());
                drop(t_gpu);
                drop(t_mod);
                println!("[dump-heal] teacher pass done in {:.1}s", tt0.elapsed().as_secs_f64());
                // 2) Student pass (model_dir ratpoly16)
                tap.is_teacher = false;
                let mut s_gpu = cuda_rt::Q40CudaEngine::from_model(&model, Some(&dir_p), 1024)?;
                s_gpu.set_tap_cb(Some(heal_tap_callback), tap_ptr);
                let ts0 = Instant::now();
                tg = 0;
                for s in &seqs {
                    s_gpu.reset()?;
                    tap.seq_start = tg;
                    for (p, &tok) in s.iter().enumerate() {
                        tap.tok_g = tg;
                        tap.pos = p;
                        s_gpu.forward_token(tok, qsa_mode, None, None)?;
                        tg += 1;
                    }
                }
                s_gpu.set_tap_cb(None, std::ptr::null_mut());
                println!("[dump-heal] student pass done in {:.1}s", ts0.elapsed().as_secs_f64());
                // Write meta.bin + s3_rel_class.bin + per-layer files
                let dp = PathBuf::from(&dump_dir);
                {
                    let mut mb = Vec::new();
                    mb.extend_from_slice(&(n_tok as i32).to_le_bytes());
                    mb.extend_from_slice(&(seqs.len() as i32).to_le_bytes());
                    mb.extend_from_slice(&(max_s as i32).to_le_bytes());
                    for &v in &seq_starts { mb.extend_from_slice(&v.to_le_bytes()); }
                    for &v in &seq_lens { mb.extend_from_slice(&v.to_le_bytes()); }
                    std::fs::write(dp.join("meta.bin"), mb)?;
                }
                {
                    let mut rb = Vec::with_capacity(120 * 120);
                    for q in 0..120 { rb.extend_from_slice(&model.s3_tbl.rel_class_lut[q]); }
                    std::fs::write(dp.join("s3_rel_class.bin"), rb)?;
                }
                let write_u16 = |p: PathBuf, v: &[u16]| -> io::Result<()> {
                    let mut b = Vec::with_capacity(v.len() * 2);
                    for &x in v { b.extend_from_slice(&x.to_le_bytes()); }
                    std::fs::write(p, b)
                };
                let write_f32 = |f: &mut std::fs::File, v: &[f32]| -> io::Result<()> {
                    let mut b = Vec::with_capacity(v.len() * 4);
                    for &x in v { b.extend_from_slice(&x.to_le_bytes()); }
                    f.write_all(&b)
                };
                for il in 0..40 {
                    write_u16(dp.join(format!("t_ffn_L{:02}.f16", il)), &tap.t_ffn[il])?;
                    write_u16(dp.join(format!("t_moe_L{:02}.f16", il)), &tap.t_moe[il])?;
                    write_u16(dp.join(format!("s_cur_L{:02}.f16", il)), &tap.s_cur[il])?;
                    write_u16(dp.join(format!("s_moe_L{:02}.f16", il)), &tap.s_moe[il])?;
                }
                for qi in 0..10 {
                    let il = qi * 4 + 3;
                    let mut f = std::fs::File::create(dp.join(format!("qsa_L{:02}.bin", il)))?;
                    write_f32(&mut f, &tap.qsa_bd[qi])?;
                    f.write_all(&tap.qsa_qi[qi])?;
                    write_f32(&mut f, &tap.qsa_qg[qi])?;
                    f.write_all(&tap.qsa_ki[qi])?;
                    write_f32(&mut f, &tap.qsa_kg[qi])?;
                    write_f32(&mut f, &tap.qsa_vv[qi])?;
                    write_f32(&mut f, &tap.qsa_gs[qi])?;
                    write_f32(&mut f, &tap.qsa_to[qi])?;
                }
                println!("[dump-heal] wrote all heal buffers to {}", dump_dir);
                return Ok(());
            }
            let tu = Instant::now();
            let mut gpu = cuda_rt::Q40CudaEngine::from_model(&model, Some(&dir_p), 1024)?;
            println!("[q40-cuda] uploaded hot_core + 40 MoE shards to RTX 4090 VRAM in {:.2}s", tu.elapsed().as_secs_f64());

            if has_flag(&args, "--verify-cpu-gpu") {
                let oracle = OracleRef::load(&PathBuf::from(parse_arg(&args, "--verify-oracle").unwrap()))?;
                let mut st = Q40State::new(&model.cfg);
                let mut cpu_logits = Vec::new();
                let want_taps = has_flag(&args, "--dump-taps");
                let mut last_taps = Vec::new();
                for (ti, &tok) in oracle.tokens.iter().enumerate() {
                    let is_last = ti + 1 == oracle.tokens.len();
                    if want_taps && is_last {
                        let mut taps = Vec::new();
                        cpu_logits = model.forward_token_opt(tok, &mut st, qsa_mode, Some(&mut taps), true)?;
                        last_taps = taps;
                    } else {
                        cpu_logits = model.forward_token_opt(tok, &mut st, qsa_mode, None, is_last)?;
                    }
                }
                if want_taps {
                    for tap in &last_taps {
                        let ss: f64 = tap.data_q16.iter().map(|&v| { let f = v as f64 / 65536.0; f * f }).sum();
                        let v: Vec<f64> = tap.data_q16.iter().take(4).map(|&x| x as f64 / 65536.0).collect();
                        println!("[cpu-tap] {:<12} norm={:.6} v0..3=[{:+.5} {:+.5} {:+.5} {:+.5}]",
                                 tap.name, ss.sqrt(), v[0], v[1], v[2], v[3]);
                    }
                }
                gpu.reset()?;
                let mut gpu_logits = vec![0i32; model.cfg.vocab_size];
                let mut top1_gpu = 0i32;
                let tg = Instant::now();
                for (ti, &tok) in oracle.tokens.iter().enumerate() {
                    if ti + 1 == oracle.tokens.len() {
                        gpu.forward_token(tok, qsa_mode, Some(&mut gpu_logits), Some(&mut top1_gpu))?;
                    } else {
                        gpu.forward_token(tok, qsa_mode, None, None)?;
                    }
                }
                let dtg = tg.elapsed().as_secs_f64();
                let h_cpu = fnv1a_i32(&cpu_logits);
                let h_gpu = fnv1a_i32(&gpu_logits);
                let max_diff = cpu_logits.iter().zip(gpu_logits.iter()).map(|(a, b)| (a - b).abs()).max().unwrap_or(0);
                println!(
                    "[40L-cpu-gpu] mode={:?} n_tok={} cpu_fnv1a64=0x{:016x} gpu_fnv1a64=0x{:016x} max_abs_diff={} top1_gpu={} gpu_time={:.3}s ({:.2} tok/s)",
                    qsa_mode, oracle.tokens.len(), h_cpu, h_gpu, max_diff, top1_gpu, dtg, oracle.tokens.len() as f64 / dtg
                );
                if max_diff != 0 || h_cpu != h_gpu {
                    eprintln!("[40L-cpu-gpu] MISMATCH!");
                    std::process::exit(2);
                }
                if let Some(lb_path) = parse_arg(&args, "--dump-logits-bin") {
                    let mut lb = Vec::with_capacity(gpu_logits.len() * 4);
                    for &v in &gpu_logits { lb.extend_from_slice(&v.to_le_bytes()); }
                    std::fs::write(&lb_path, lb)?;
                    println!("[dump-logits-bin] wrote {} ({} logits)", lb_path, gpu_logits.len());
                }
                println!("[40L-parity] EXACT_MATCH 40-LAYER CPU == CUDA (max_abs_diff=0)");
            }

            if has_flag(&args, "--profile-phases") {
                gpu.reset()?;
                let ptoks: [i32; 16] = [12, 34, 56, 78, 90, 123, 456, 789, 100, 200, 300, 400, 500, 600, 700, 800];
                let mut top1_p = 0i32;
                // Warmup 2 tokens
                gpu.forward_token(ptoks[0], qsa_mode, None, Some(&mut top1_p))?;
                gpu.forward_token(ptoks[1], qsa_mode, None, Some(&mut top1_p))?;
                gpu.set_profile(true);
                let tp0 = Instant::now();
                for &t in &ptoks[2..12] {
                    gpu.forward_token(t, qsa_mode, None, Some(&mut top1_p))?;
                }
                let dtp = tp0.elapsed().as_secs_f64();
                gpu.dump_profile();
                gpu.set_profile(false);
                println!("[profile-wall] 10 tok wall={:.3}s ({:.2} tok/s)", dtp, 10.0 / dtp);
            }

            if let Some(data_path) = parse_arg(&args, "--eval-nll") {
                let val_off: u64 = parse_arg(&args, "--val-offset").and_then(|v| v.parse().ok()).unwrap_or(654_250_223);
                let n_eval: usize = parse_arg(&args, "--n-eval").and_then(|v| v.parse().ok()).unwrap_or(4096);
                let seq_len: usize = parse_arg(&args, "--seq-len").and_then(|v| v.parse().ok()).unwrap_or(512);
                let label = parse_arg(&args, "--label").unwrap_or_else(|| "q40_cuda".to_string());
                let seqs = load_val_seqs(&data_path, val_off, n_eval, seq_len)?;
                let mut sum_nll = 0.0f64;
                let mut n_pred = 0usize;
                let mut n_top1 = 0usize;
                let mut n_top5 = 0usize;
                let mut logits = vec![0i32; model.cfg.vocab_size];
                let te0 = Instant::now();
                for (si, seq) in seqs.iter().enumerate() {
                    gpu.reset()?;
                    let l_len = seq.len() - 1;
                    for i in 0..l_len {
                        gpu.forward_token(seq[i], qsa_mode, Some(&mut logits), None)?;
                        let tgt = seq[i + 1] as usize;
                        let (nll, t1, t5) = eval_score_logits(&logits, tgt);
                        sum_nll += nll;
                        if t1 { n_top1 += 1; }
                        if t5 { n_top5 += 1; }
                        n_pred += 1;
                    }
                    println!(
                        "[eval-progress] seq {}/{} n_pred={} running_nll={:.4} top1={:.2}% elapsed={:.1}s",
                        si + 1, seqs.len(), n_pred, sum_nll / n_pred as f64,
                        100.0 * n_top1 as f64 / n_pred as f64, te0.elapsed().as_secs_f64()
                    );
                    let _ = io::stdout().flush();
                }
                let eval_s = te0.elapsed().as_secs_f64();
                println!(
                    "[Q40-NLL] label={} mode={:?} seqs={} n_pred={} val_nll={:.4} top1={:.2}% top5={:.2}% eval_s={:.2} ({:.1} tok/s)",
                    label, qsa_mode, seqs.len(), n_pred,
                    sum_nll / n_pred.max(1) as f64,
                    100.0 * n_top1 as f64 / n_pred.max(1) as f64,
                    100.0 * n_top5 as f64 / n_pred.max(1) as f64,
                    eval_s, n_pred as f64 / eval_s.max(1e-6)
                );
            }

            if has_flag(&args, "--serve-stdio") {
                let tok_bin = Q40Tokenizer::load(&dir_p.join("uorq40_tokenizer.bin"))?;
                let stdin = io::stdin();
                let mut stdout = io::stdout();
                eprintln!("[serve-stdio] ready mode={:?}", qsa_mode);
                for line_res in stdin.lock().lines() {
                    let line = line_res?;
                    if line.trim().is_empty() { continue; }
                    let id = json_get_string(&line, "id").unwrap_or_default();
                    let prompt = json_get_string(&line, "prompt").unwrap_or_default();
                    let max_new = json_get_usize(&line, "max_tokens").unwrap_or(256);
                    let pids = tok_bin.encode(&prompt);
                    gpu.reset()?;
                    let t0 = Instant::now();
                    let mut top1 = 0i32;
                    for (i, &tid) in pids.iter().enumerate() {
                        if i + 1 == pids.len() {
                            gpu.forward_token(tid, qsa_mode, None, Some(&mut top1))?;
                        } else {
                            gpu.forward_token(tid, qsa_mode, None, None)?;
                        }
                    }
                    let mut gen = Vec::new();
                    for _ in 0..max_new {
                        gen.push(top1);
                        if top1 == tok_bin.eos_id as i32 || top1 == 248044 || top1 == 248046 {
                            break;
                        }
                        if gen.len() >= max_new { break; }
                        gpu.forward_token(top1, qsa_mode, None, Some(&mut top1))?;
                    }
                    let dt = t0.elapsed().as_secs_f64();
                    let text = tok_bin.decode(&gen);
                    let tok_s = (gen.len() as f64) / dt.max(1e-6);
                    writeln!(
                        stdout,
                        "{{\"id\":\"{}\",\"n_prompt\":{},\"n_gen\":{},\"tok_s\":{:.2},\"completion\":\"{}\"}}",
                        json_escape(&id), pids.len(), gen.len(), tok_s, json_escape(&text)
                    )?;
                    stdout.flush()?;
                }
            }
            return Ok(());
        }

        if let Some(oracle_path) = parse_arg(&args, "--verify-oracle") {
            let oracle = OracleRef::load(&PathBuf::from(oracle_path))?;
            let t0 = Instant::now();
            model.verify_against_oracle(&oracle, qsa_mode)?;
            println!("[verify-oracle] elapsed={:.2}s", t0.elapsed().as_secs_f64());
            return Ok(());
        }
    }

    let _ = use_cuda;
    eprintln!("Usage: uor-r4-q40-serve [--micro path | --model-dir dir] [--cuda] [--qsa-mode cubic|diag-softmax] ...");
    std::process::exit(1);
}
