//! Safe Rust FFI wrapper around `libuor_q40_cuda.so` (`cuda/q40_serve.cu`).

use std::ffi::c_void;
use std::io;
use std::path::Path;

use uor_r4_core::q40::format::{decode_ple_row_18b_q16, moe_shard_path, PleShardReader, Q40Config, UorqFile};
use uor_r4_core::q40::forward::{Q40Model, QsaMode};

#[repr(C)]
#[derive(Clone, Copy)]
struct Q40CudaLuts {
    sigmoid: [i32; 257],
    softplus: [i32; 257],
    decay_exp: [i32; 257],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Q40LayerOff {
    is_recr: i32,
    is_ple: i32,
    hc_attn_norm: u64,
    hc_attn_di: u64,
    hc_attn_up: u64,
    hc_ffn_norm: u64,
    hc_ffn_di: u64,
    hc_ffn_up: u64,
    wqkv_z: u64,
    ssm_ba: u64,
    ssm_conv: u64,
    ssm_a: u64,
    ssm_dt: u64,
    ssm_norm: u64,
    ssm_out: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    wqn: u64,
    wkn: u64,
    wo: u64,
    attn_s3_class: u64,
    has_s3_class: i32,
    s3_null_ctrl: i32,
    ffn_gate_inp: u64,
    ffn_gate_inp_shexp: u64,
    ffn_gate_shexp: u64,
    ffn_up_shexp: u64,
    ffn_down_shexp: u64,
    moe_gate_off: u64,
    moe_up_off: u64,
    moe_down_off: u64,
    moe_exp_stride: u64,
    moe_gate_exp_stride: u64,
    moe_down_exp_stride: u64,
    moe_kind: u32,
    attn_kind: u32,
    ple_key: u64,
    ple_val: u64,
    ple_nkey: u64,
    ple_nq: u64,
    ple_nconv: u64,
    ple_conv: u64,
}

extern "C" {
    fn q40_cuda_create(
        n_layer: i32,
        d_model: i32,
        hc_mult: i32,
        hc_lr: i32,
        vocab_size: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        rope_dim: i32,
        ssm_d_conv: i32,
        ssm_d_inner: i32,
        ssm_d_state: i32,
        ssm_dt_rank: i32,
        ssm_n_group: i32,
        n_expert: i32,
        n_ff_exp: i32,
        n_ff_shexp: i32,
        ple_n_heads: i32,
        ple_head_dim: i32,
        ple_conv_kern: i32,
        ple_ngram: i32,
        max_ctx: i32,
        is_recr: *const i32,
        hot_bytes: *const u8,
        hot_len: u64,
        luts: *const Q40CudaLuts,
        rope_cos: *const i16,
        rope_sin: *const i16,
        signs8: *const *const i8,
    ) -> *mut c_void;

    fn q40_cuda_upload_output(
        handle: *mut c_void,
        bytes: *const u8,
        len: u64,
    ) -> i32;

    fn q40_cuda_upload_s3_tables(
        handle: *mut c_void,
        zphi_a: *const i8,
        zphi_b: *const i8,
        coset: *const u8,
        rel_class: *const u8,
        null_perm: *const u8,
    ) -> i32;

    fn q40_cuda_upload_moe_layer(
        handle: *mut c_void,
        layer: i32,
        bytes: *const u8,
        len: u64,
    ) -> i32;

    fn q40_cuda_reset_state(
        handle: *mut c_void,
        n_layer: i32,
        ssm_d_conv: i32,
        ssm_d_inner: i32,
        ssm_d_state: i32,
        ssm_dt_rank: i32,
        ssm_n_group: i32,
        ple_conv_kern: i32,
        ple_ngram: i32,
        is_recr: *const i32,
    ) -> i32;

    fn q40_cuda_forward_token(
        handle: *mut c_void,
        tok: i32,
        pos: i32,
        n_layer: i32,
        d_model: i32,
        hc_mult: i32,
        hc_lr: i32,
        vocab_size: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        rope_dim: i32,
        ssm_d_conv: i32,
        ssm_d_inner: i32,
        ssm_d_state: i32,
        ssm_dt_rank: i32,
        ssm_n_group: i32,
        n_expert: i32,
        n_expert_used: i32,
        n_ff_exp: i32,
        n_ff_shexp: i32,
        ple_emb_len: i32,
        ple_conv_kern: i32,
        ple_ngram: i32,
        eps_q32: u64,
        cubic_mode: i32,
        bias_q16: i32,
        moe_in_hot: i32,
        emb_kind: u32,
        hc_kind: u32,
        trunk_kind: u32,
        out_kind: u32,
        moe_kind: u32,
        out_separate: i32,
        emb_hot_rows: u32,
        out_hot_rows: u32,
        moe_alpha_q16: i32,
        need_logits: i32,
        global_offs: *const u64,
        layers: *const Q40LayerOff,
        ple_emb_q16_host: *const i32,
        out_logits_host: *mut i32,
        out_top1_host: *mut i32,
    ) -> i32;

    fn q40_cuda_set_profile(handle: *mut c_void, enable: i32) -> i32;
    fn q40_cuda_dump_profile(handle: *mut c_void) -> i32;
    fn q40_cuda_set_tap_cb(
        handle: *mut c_void,
        cb: Option<extern "C" fn(i32, i32, *const i32, i32, *mut c_void)>,
        user: *mut c_void,
    ) -> i32;
    fn q40_cuda_copy_d2h_i32(d_src: *const i32, h_dst: *mut i32, n: i32) -> i32;
    fn q40_cuda_destroy(handle: *mut c_void);
}

fn off_of(hot: &UorqFile, name: &str) -> u64 {
    let m = hot
        .meta(name)
        .unwrap_or_else(|| panic!("missing tensor for CUDA: {}", name));
    hot.data_base + m.offset
}

pub struct Q40CudaEngine {
    handle: *mut c_void,
    pub cfg: Q40Config,
    is_recr_i32: Vec<i32>,
    global_offs: [u64; 5],
    layers: Vec<Q40LayerOff>,
    moe_in_hot: i32,
    emb_kind: u32,
    hc_kind: u32,
    trunk_kind: u32,
    out_kind: u32,
    moe_kind: u32,
    out_separate: i32,
    emb_hot_rows: u32,
    out_hot_rows: u32,
    pub moe_alpha_q16: i32,
    ple_disk: Option<PleShardReader>,
    ple_mem: Option<Vec<u8>>,
    pub pos: i32,
    pub prev_tokens: Vec<i32>,
}

impl Drop for Q40CudaEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { q40_cuda_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl Q40CudaEngine {
    pub fn from_model(model: &Q40Model, moe_dir: Option<&Path>, max_ctx: usize) -> io::Result<Self> {
        let cfg = model.cfg.clone();
        let hot = &model.hot;
        let is_recr_i32: Vec<i32> = cfg.is_recr.iter().map(|&b| if b { 1 } else { 0 }).collect();
        let luts = Q40CudaLuts {
            sigmoid: model.luts.sigmoid,
            softplus: model.luts.softplus,
            decay_exp: model.luts.decay_exp,
        };
        let signs8: [*const i8; 8] = [
            model.signs.s64.as_ptr(),
            model.signs.s128.as_ptr(),
            model.signs.s256.as_ptr(),
            model.signs.s512.as_ptr(),
            model.signs.s1024.as_ptr(),
            model.signs.s2048.as_ptr(),
            model.signs.s4096.as_ptr(),
            model.signs.s8192.as_ptr(),
        ];
        let handle = unsafe {
            q40_cuda_create(
                cfg.n_layer as i32,
                cfg.d_model as i32,
                cfg.hc_mult as i32,
                cfg.hc_low_rank as i32,
                cfg.vocab_size as i32,
                cfg.n_head as i32,
                cfg.n_head_kv as i32,
                cfg.head_dim as i32,
                cfg.rope_dim as i32,
                cfg.ssm_d_conv as i32,
                cfg.ssm_d_inner as i32,
                cfg.ssm_d_state as i32,
                cfg.ssm_dt_rank as i32,
                cfg.ssm_n_group as i32,
                cfg.n_expert as i32,
                cfg.n_ff_exp as i32,
                cfg.n_ff_shexp as i32,
                cfg.ple_n_heads as i32,
                cfg.ple_head_dim as i32,
                cfg.ple_conv_kernel as i32,
                cfg.ple_ngram_size as i32,
                max_ctx as i32,
                is_recr_i32.as_ptr(),
                hot.bytes.as_ptr(),
                hot.bytes.len() as u64,
                &luts,
                model.rope.cos.as_ptr(),
                model.rope.sin.as_ptr(),
                signs8.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(io::Error::new(io::ErrorKind::Other, "q40_cuda_create failed"));
        }

        // Upload Pillar 3 exact 2I / S^3 9-class character filter tables directly from uor-r4-core
        let mut za_flat = [0i8; 120 * 4];
        let mut zb_flat = [0i8; 120 * 4];
        for i in 0..120 {
            za_flat[i * 4..i * 4 + 4].copy_from_slice(&model.hopf_cb.z_phi_a[i]);
            zb_flat[i * 4..i * 4 + 4].copy_from_slice(&model.hopf_cb.z_phi_b[i]);
        }
        let mut coset_flat = [0u8; 30 * 4];
        for b in 0..30 {
            coset_flat[b * 4..b * 4 + 4].copy_from_slice(&model.hopf_cb.coset_table[b]);
        }
        let mut rel_flat = [0u8; 120 * 120];
        for q in 0..120 {
            rel_flat[q * 120..q * 120 + 120].copy_from_slice(&model.s3_tbl.rel_class_lut[q]);
        }
        let null_perm_storage = uor_r4_core::s3_harmonics::NullControlLut::new_shuffled_2i(0x5330_1234_5678u64);
        let null_perm: &[u8; 120] = match &model.s3_null_ctrl {
            Some(uor_r4_core::s3_harmonics::NullControlLut::Shuffled2I { idx_perm }) => idx_perm,
            _ => match &null_perm_storage {
                uor_r4_core::s3_harmonics::NullControlLut::Shuffled2I { idx_perm } => idx_perm,
                _ => unreachable!(),
            },
        };
        let rc_s3 = unsafe {
            q40_cuda_upload_s3_tables(
                handle,
                za_flat.as_ptr(),
                zb_flat.as_ptr(),
                coset_flat.as_ptr(),
                rel_flat.as_ptr(),
                null_perm.as_ptr(),
            )
        };
        if rc_s3 != 0 {
            return Err(io::Error::new(io::ErrorKind::Other, "s3 table upload failed"));
        }

        let out_file = model.output_hot.as_ref().unwrap_or(hot);
        let out_separate = if model.output_hot.is_some() { 1 } else { 0 };
        if let Some(ref oh) = model.output_hot {
            let rc = unsafe { q40_cuda_upload_output(handle, oh.bytes.as_ptr(), oh.bytes.len() as u64) };
            if rc != 0 {
                return Err(io::Error::new(io::ErrorKind::Other, "output upload failed"));
            }
        }
        let emb_file = if hot.has("token_embd.weight") { hot } else { out_file };
        let emb_kind = emb_file.meta("token_embd.weight").unwrap().kind;
        let out_kind = out_file.meta("output.weight").unwrap().kind;
        let emb_hot_rows = if emb_kind == uor_r4_core::q40::format::KIND_HYBRID_INT4_E8_RAW {
            let eb = emb_file.tensor_bytes("token_embd.weight");
            u32::from_le_bytes(eb[0..4].try_into().unwrap())
        } else {
            0
        };
        let out_hot_rows = if out_kind == uor_r4_core::q40::format::KIND_HYBRID_INT4_E8 {
            let ob = out_file.tensor_bytes("output.weight");
            u32::from_le_bytes(ob[0..4].try_into().unwrap())
        } else {
            0
        };
        let hc_kind = hot.meta("blk.0.hc_attn_down_inject.weight").unwrap().kind;
        let trunk_kind = hot.meta("blk.0.ffn_gate_inp.weight").unwrap().kind;
        let mut moe_kind = uor_r4_core::q40::format::KIND_TERNARY_BP_G256;
        let mut moe_kinds = vec![uor_r4_core::q40::format::KIND_TERNARY_BP_G256; cfg.n_layer];
        let moe_in_hot = if moe_dir.is_some() { 0 } else { 1 };
        if let Some(dir) = moe_dir {
            for il in 0..cfg.n_layer {
                let bytes = std::fs::read(moe_shard_path(dir, il))?;
                let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
                let lk = if ver >= 2 {
                    u32::from_le_bytes(bytes[32..36].try_into().unwrap())
                } else {
                    uor_r4_core::q40::format::KIND_TERNARY_BP_G256
                };
                moe_kinds[il] = lk;
                if il == 0 {
                    moe_kind = lk;
                }
                let rc = unsafe { q40_cuda_upload_moe_layer(handle, il as i32, bytes.as_ptr(), bytes.len() as u64) };
                if rc != 0 {
                    return Err(io::Error::new(io::ErrorKind::Other, "moe upload failed"));
                }
            }
        }

        let global_offs = [
            off_of(emb_file, "token_embd.weight"),
            off_of(out_file, "output.weight"),
            off_of(hot, "output_hc_norm.weight"),
            off_of(hot, "output_hc_down.weight"),
            off_of(hot, "output_hc_up.weight"),
        ];

        let (g_bytes_per_grp, w_per_grp): (u64, u64) = match moe_kind {
            uor_r4_core::q40::format::KIND_BW16_4096_G512 => (50, 512),
            uor_r4_core::q40::format::KIND_UOR_ADDR_16D_K64_SYM16 => (22, 256),
            _ => (68, 256),
        };
        let _gate_exp_stride = (cfg.n_ff_exp as u64) * ((cfg.d_model as u64) / w_per_grp) * g_bytes_per_grp;
        let _down_exp_stride = (cfg.d_model as u64) * ((cfg.n_ff_exp as u64) / w_per_grp) * g_bytes_per_grp;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{}.", il);
            let mut l = Q40LayerOff::default();
            l.is_recr = if cfg.is_recr[il] { 1 } else { 0 };
            l.is_ple = if cfg.ple_layer == Some(il) { 1 } else { 0 };
            l.hc_attn_norm = off_of(hot, &format!("{}hc_attn_norm.weight", p));
            l.hc_attn_di = off_of(hot, &format!("{}hc_attn_down_inject.weight", p));
            l.hc_attn_up = off_of(hot, &format!("{}hc_attn_up.weight", p));
            l.hc_ffn_norm = off_of(hot, &format!("{}hc_ffn_norm.weight", p));
            l.hc_ffn_di = off_of(hot, &format!("{}hc_ffn_down_inject.weight", p));
            l.hc_ffn_up = off_of(hot, &format!("{}hc_ffn_up.weight", p));
            if cfg.is_recr[il] {
                l.wqkv_z = off_of(hot, &format!("{}attn_qkv_gate.weight", p));
                l.attn_kind = hot.meta(&format!("{}attn_qkv_gate.weight", p)).unwrap().kind;
                l.ssm_ba = off_of(hot, &format!("{}ssm_beta_alpha.weight", p));
                l.ssm_conv = off_of(hot, &format!("{}ssm_conv1d.weight", p));
                l.ssm_a = off_of(hot, &format!("{}ssm_a", p));
                l.ssm_dt = off_of(hot, &format!("{}ssm_dt.bias", p));
                l.ssm_norm = off_of(hot, &format!("{}ssm_norm.weight", p));
                l.ssm_out = off_of(hot, &format!("{}ssm_out.weight", p));
            } else {
                l.wq = off_of(hot, &format!("{}attn_q.weight", p));
                l.attn_kind = hot.meta(&format!("{}attn_q.weight", p)).unwrap().kind;
                l.wk = off_of(hot, &format!("{}attn_k.weight", p));
                l.wv = off_of(hot, &format!("{}attn_v.weight", p));
                l.wqn = off_of(hot, &format!("{}attn_q_norm.weight", p));
                l.wkn = off_of(hot, &format!("{}attn_k_norm.weight", p));
                l.wo = off_of(hot, &format!("{}attn_output.weight", p));
                let s3_nm = format!("{}attn_s3_class.weight", p);
                if hot.has(&s3_nm) {
                    l.attn_s3_class = off_of(hot, &s3_nm);
                    l.has_s3_class = 1;
                    l.s3_null_ctrl = if model.s3_null_ctrl.is_some() { 1 } else { 0 };
                }
            }
            l.ffn_gate_inp = off_of(hot, &format!("{}ffn_gate_inp.weight", p));
            l.ffn_gate_inp_shexp = off_of(hot, &format!("{}ffn_gate_inp_shexp.weight", p));
            l.ffn_gate_shexp = off_of(hot, &format!("{}ffn_gate_shexp.weight", p));
            l.ffn_up_shexp = off_of(hot, &format!("{}ffn_up_shexp.weight", p));
            l.ffn_down_shexp = off_of(hot, &format!("{}ffn_down_shexp.weight", p));
            let lk = moe_kinds[il];
            let (lgb, lwg): (u64, u64) = match lk {
                uor_r4_core::q40::format::KIND_E8_240_G512 => (66, 512),
                uor_r4_core::q40::format::KIND_BW16_4096_G512 => (50, 512),
                uor_r4_core::q40::format::KIND_UOR_ADDR_16D_K64_SYM16 => (22, 256),
                _ => (68, 256),
            };
            let lg_str = (cfg.n_ff_exp as u64) * ((cfg.d_model as u64) / lwg) * lgb;
            let ld_str = (cfg.d_model as u64) * ((cfg.n_ff_exp as u64) / lwg) * lgb;
            l.moe_exp_stride = lg_str * 2 + ld_str;
            l.moe_gate_exp_stride = lg_str;
            l.moe_down_exp_stride = ld_str;
            l.moe_kind = lk;
            if moe_in_hot != 0 {
                l.moe_gate_off = off_of(hot, &format!("{}ffn_gate_exps.weight", p));
                l.moe_up_off = off_of(hot, &format!("{}ffn_up_exps.weight", p));
                l.moe_down_off = off_of(hot, &format!("{}ffn_down_exps.weight", p));
            }
            if cfg.ple_layer == Some(il) {
                l.ple_key = off_of(hot, &format!("{}ple_key.weight", p));
                l.ple_val = off_of(hot, &format!("{}ple_value.weight", p));
                l.ple_nkey = off_of(hot, &format!("{}ple_norm_key.weight", p));
                l.ple_nq = off_of(hot, &format!("{}ple_norm_query.weight", p));
                l.ple_nconv = off_of(hot, &format!("{}ple_norm_conv.weight", p));
                l.ple_conv = off_of(hot, &format!("{}ple_conv1d.weight", p));
            }
            layers.push(l);
        }

        let (ple_disk, ple_mem) = match &model.ple {
            uor_r4_core::q40::forward::PleSource::Disk(rd) => {
                let ple_path = match rd.kind {
                    uor_r4_core::q40::format::KIND_PLE_HYBRID_SIGN1 => moe_dir.unwrap().join("uorq40_ple_hybrid.bin"),
                    uor_r4_core::q40::format::KIND_PLE_VQ1B => moe_dir.unwrap().join("uorq40_ple_vq1b.bin"),
                    uor_r4_core::q40::format::KIND_PLE_VQ4B => moe_dir.unwrap().join("uorq40_ple_vq4b.bin"),
                    uor_r4_core::q40::format::KIND_PLE_VQ6B => moe_dir.unwrap().join("uorq40_ple_vq6b.bin"),
                    uor_r4_core::q40::format::KIND_PLE_VQ8B => moe_dir.unwrap().join("uorq40_ple_vq8b.bin"),
                    _ => moe_dir.unwrap().join("uorq40_ple_sign1.bin"),
                };
                (Some(PleShardReader::open(&ple_path)?), None)
            }
            uor_r4_core::q40::forward::PleSource::InMemory(buf) => (None, Some(buf.clone())),
        };

        Ok(Self {
            handle,
            cfg,
            is_recr_i32,
            global_offs,
            layers,
            moe_in_hot,
            emb_kind,
            hc_kind,
            trunk_kind,
            out_kind,
            moe_kind,
            out_separate,
            emb_hot_rows,
            out_hot_rows,
            moe_alpha_q16: model.moe_alpha_q16,
            ple_disk,
            ple_mem,
            pos: 0,
            prev_tokens: Vec::new(),
        })
    }

    pub fn reset(&mut self) -> io::Result<()> {
        self.pos = 0;
        self.prev_tokens.clear();
        let rc = unsafe {
            q40_cuda_reset_state(
                self.handle,
                self.cfg.n_layer as i32,
                self.cfg.ssm_d_conv as i32,
                self.cfg.ssm_d_inner as i32,
                self.cfg.ssm_d_state as i32,
                self.cfg.ssm_dt_rank as i32,
                self.cfg.ssm_n_group as i32,
                self.cfg.ple_conv_kernel as i32,
                self.cfg.ple_ngram_size as i32,
                self.is_recr_i32.as_ptr(),
            )
        };
        if rc != 0 {
            return Err(io::Error::new(io::ErrorKind::Other, "cuda reset failed"));
        }
        Ok(())
    }

    fn gather_ple_q16(&self, tok: i32) -> io::Result<Vec<i32>> {
        let cfg = &self.cfg;
        let n_gram = cfg.ple_ngram_size;
        let per_gram = cfg.ple_heads_per_ngram;
        let n_heads = cfg.ple_n_heads;
        let hd = cfg.ple_head_dim;
        let eos = cfg.ple_eos_token_id;
        let mut ctx = vec![0i64; n_gram];
        ctx[0] = tok as i64;
        let mut cut = false;
        for s in 1..n_gram {
            let t = if cut {
                -1
            } else if s <= self.prev_tokens.len() {
                self.prev_tokens[self.prev_tokens.len() - s] as i64
            } else {
                -1
            };
            if t < 0 || t == eos {
                cut = true;
            }
            ctx[s] = if cut { eos } else { t };
        }
        let mut emb = vec![0i32; n_heads * hd];
        for n in 2..=n_gram {
            let mut mixed: u64 = (ctx[0] as u64).wrapping_mul(cfg.ple_layer_multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(cfg.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let row = (mixed % cfg.ple_head_vocab_sizes[h_i]) + cfg.ple_head_offsets[h_i];
                let dst = &mut emb[h_i * hd..(h_i + 1) * hd];
                if let Some(rd) = &self.ple_disk {
                    rd.read_row_q16(row, dst)?;
                } else if let Some(mem) = &self.ple_mem {
                    let off = (row as usize) * 18;
                    decode_ple_row_18b_q16(&mem[off..off + 18], dst);
                }
            }
        }
        Ok(emb)
    }

    pub fn set_profile(&mut self, enable: bool) {
        unsafe { q40_cuda_set_profile(self.handle, if enable { 1 } else { 0 }) };
    }

    pub fn dump_profile(&self) {
        unsafe { q40_cuda_dump_profile(self.handle) };
    }

    pub fn set_tap_cb(
        &mut self,
        cb: Option<extern "C" fn(i32, i32, *const i32, i32, *mut c_void)>,
        user: *mut c_void,
    ) {
        unsafe { q40_cuda_set_tap_cb(self.handle, cb, user) };
    }

    pub fn copy_d2h_i32(d_src: *const i32, h_dst: &mut [i32]) {
        unsafe { q40_cuda_copy_d2h_i32(d_src, h_dst.as_mut_ptr(), h_dst.len() as i32) };
    }

    pub fn forward_token(
        &mut self,
        tok: i32,
        qsa_mode: QsaMode,
        out_logits: Option<&mut [i32]>,
        out_top1: Option<&mut i32>,
    ) -> io::Result<()> {
        let cfg = &self.cfg;
        let ple_emb = self.gather_ple_q16(tok)?;
        let need_logits = if out_logits.is_some() || out_top1.is_some() { 1 } else { 0 };
        let lptr = out_logits.map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
        let tptr = out_top1.map(|r| r as *mut i32).unwrap_or(std::ptr::null_mut());
        let cubic = match qsa_mode {
            QsaMode::CubicRational => 1,
            QsaMode::RatPoly8 => 2,
            QsaMode::RatPoly16 => 3,
            QsaMode::DiagSoftmax => 0,
        };
        let rc = unsafe {
            q40_cuda_forward_token(
                self.handle,
                tok,
                self.pos,
                cfg.n_layer as i32,
                cfg.d_model as i32,
                cfg.hc_mult as i32,
                cfg.hc_low_rank as i32,
                cfg.vocab_size as i32,
                cfg.n_head as i32,
                cfg.n_head_kv as i32,
                cfg.head_dim as i32,
                cfg.rope_dim as i32,
                cfg.ssm_d_conv as i32,
                cfg.ssm_d_inner as i32,
                cfg.ssm_d_state as i32,
                cfg.ssm_dt_rank as i32,
                cfg.ssm_n_group as i32,
                cfg.n_expert as i32,
                cfg.n_expert_used as i32,
                cfg.n_ff_exp as i32,
                cfg.n_ff_shexp as i32,
                (cfg.ple_n_heads * cfg.ple_head_dim) as i32,
                cfg.ple_conv_kernel as i32,
                cfg.ple_ngram_size as i32,
                cfg.rms_eps_q32,
                cubic,
                cfg.qsa_cubic_bias_q16,
                self.moe_in_hot,
                self.emb_kind,
                self.hc_kind,
                self.trunk_kind,
                self.out_kind,
                self.moe_kind,
                self.out_separate,
                self.emb_hot_rows,
                self.out_hot_rows,
                self.moe_alpha_q16,
                need_logits,
                self.global_offs.as_ptr(),
                self.layers.as_ptr(),
                ple_emb.as_ptr(),
                lptr,
                tptr,
            )
        };
        if rc != 0 {
            return Err(io::Error::new(io::ErrorKind::Other, "q40_cuda_forward_token failed"));
        }
        let max_prev = cfg.ple_ngram_size.saturating_sub(1);
        if max_prev > 0 {
            self.prev_tokens.push(tok);
            if self.prev_tokens.len() > max_prev {
                self.prev_tokens.remove(0);
            }
        }
        self.pos += 1;
        Ok(())
    }
}
