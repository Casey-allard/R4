//! Pure-integer 40-layer `UORQ40` forward pass (zero dense float matmul, zero softmax,
//! zero `expf`/`sqrtf` in serving). Exact match to `qwen4exp.cpp` graph with:
//! - Pillar 1 bitwise `AND + POPCNT + bit-shift` for `INT4_BP_G64` trunk & `TERNARY_BP_G256` MoE
//! - Exact Q18 Gated DeltaNet recurrence on recurrent layers (`30/40`)
//! - Zero-softmax cubic-rational QSA attention on attention layers (`10/40`)
//!   (with optional `diag_softmax` flag strictly for Step 2 oracle comparison)
//! - Exact `1-bit` (`18 B/row`) Tier-A PLE n-gram hash + dilated causal conv on `blk.1`

use std::io;
use std::path::Path;

use crate::q40::format::{
    decode_ple_row_18b_q16, moe_shard_path, MoeShardReader, OracleRef, PleShardReader, Q40Config,
    UorqFile, KIND_BW16_4096_G512, KIND_E8_240_G256, KIND_E8_240_G256_RAW, KIND_E8_240_G512,
    KIND_HYBRID_INT4_E8, KIND_HYBRID_INT4_E8_RAW, KIND_INT3_BP_G256, KIND_INT4_BP_G256,
    KIND_INT4_BP_G64, KIND_TERNARY_BP_G256, KIND_UOR_ADDR_16D_K64_SYM16,
};
use crate::hopf2i::Hopf2IGroupAlgebra;
use crate::q40::int_ops::{
    build_sym16_cb_16d, decode_e8_240_g256_row_q16, decode_int4_bp_g256_row_q16,
    decode_int4_bp_g64_row_q16, dot_e8_240_g256_row, dot_int3_bp_g256_row, dot_int4_bp_g256_row,
    dot_int4_bp_g64_row, dot_ternary_bp_g256_row, fnv1a_i32, isqrt_u128, l2_norm_q16,
    make_e8_256_i8, matvec_bw16_4096_g512, matvec_e8_240_g256, matvec_e8_240_g512,
    matvec_int3_bp_g256,
    matvec_int4_bp_g256, matvec_int4_bp_g64, matvec_ternary_bp_g256,
    matvec_uor_addr_16d_k64_sym16, qsa_cubic_rational_q16, qsa_ratpoly_q16,
    quantize_nearest_2i_q16, rms_norm_q16, s3_class_score_q16, ActBitPlanes64, Bw16Tables,
    Q40Luts, RopeTableQ15, SignBank,
};
use crate::s3_harmonics::{NullControlLut, S3HarmonicTable, NUM_2I_CLASSES};
use crate::weight_codes::Hopf2ICodebook;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaMode {
    CubicRational,
    RatPoly8,
    RatPoly16,
    DiagSoftmax, // Diagnostic-only oracle verification flag (never used in serving/WO-04).
}

pub enum MoeSource {
    Disk(Vec<MoeShardReader>),
    InMemory(UorqFile),
}

pub enum PleSource {
    Disk(PleShardReader),
    InMemory(Vec<u8>), // raw 18 B/row table
}

pub struct Q40State {
    pub pos: usize,
    pub prev_tokens: Vec<i32>,          // newest at end, length <= ple_ngram_size - 1
    pub ple_conv_hist: Vec<i32>,        // [(kern-1)*dil, hc_dim]
    pub ssm_conv_hist: Vec<Vec<i32>>,   // per layer: [ssm_d_conv-1, qkv_c] (empty on QSA layers)
    pub ssm_state_q18: Vec<Vec<i32>>,   // per layer: [nv, s, s] stored transposed M[j*s+i]=S[i][j] in Q18
    pub kv_k: Vec<Vec<Vec<i32>>>,       // per layer: [t][n_head_kv * head_dim]
    pub kv_v: Vec<Vec<Vec<i32>>>,       // per layer: [t][n_head_kv * head_dim]
    pub kv_k_idx: Vec<Vec<Vec<u8>>>,    // per layer: [t][n_head_kv * head_dim / 4] 2I indices
    pub kv_k_gain: Vec<Vec<Vec<u32>>>,  // per layer: [t][n_head_kv * head_dim / 4] Q16 radial gains
}

impl Q40State {
    pub fn new(cfg: &Q40Config) -> Self {
        let hc_dim = cfg.hc_mult * cfg.d_model;
        let ple_hist = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
        let qkv_c = cfg.ssm_d_state * cfg.ssm_n_group * 2 + cfg.ssm_d_inner;
        let mut ssm_conv_hist = Vec::with_capacity(cfg.n_layer);
        let mut ssm_state_q18 = Vec::with_capacity(cfg.n_layer);
        let mut kv_k = Vec::with_capacity(cfg.n_layer);
        let mut kv_v = Vec::with_capacity(cfg.n_layer);
        let mut kv_k_idx = Vec::with_capacity(cfg.n_layer);
        let mut kv_k_gain = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            if cfg.is_recr[il] {
                ssm_conv_hist.push(vec![0i32; (cfg.ssm_d_conv - 1) * qkv_c]);
                ssm_state_q18.push(vec![
                    0i32;
                    cfg.ssm_dt_rank * cfg.ssm_d_state * cfg.ssm_d_state
                ]);
                kv_k.push(Vec::new());
                kv_v.push(Vec::new());
                kv_k_idx.push(Vec::new());
                kv_k_gain.push(Vec::new());
            } else {
                ssm_conv_hist.push(Vec::new());
                ssm_state_q18.push(Vec::new());
                kv_k.push(Vec::new());
                kv_v.push(Vec::new());
                kv_k_idx.push(Vec::new());
                kv_k_gain.push(Vec::new());
            }
        }
        Self {
            pos: 0,
            prev_tokens: Vec::new(),
            ple_conv_hist: vec![0i32; ple_hist * hc_dim],
            ssm_conv_hist,
            ssm_state_q18,
            kv_k,
            kv_v,
            kv_k_idx,
            kv_k_gain,
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.prev_tokens.clear();
        self.ple_conv_hist.fill(0);
        for v in &mut self.ssm_conv_hist {
            v.fill(0);
        }
        for v in &mut self.ssm_state_q18 {
            v.fill(0);
        }
        for v in &mut self.kv_k {
            v.clear();
        }
        for v in &mut self.kv_v {
            v.clear();
        }
        for v in &mut self.kv_k_idx {
            v.clear();
        }
        for v in &mut self.kv_k_gain {
            v.clear();
        }
    }
}

pub struct Q40Tap {
    pub name: String,
    pub data_q16: Vec<i32>,
}

pub struct Q40Model {
    pub cfg: Q40Config,
    pub hot: UorqFile,
    pub output_hot: Option<UorqFile>, // v2 output file or v3 vocab file (`uorq40_vocab.bin`)
    pub moe: MoeSource,
    pub moe_sym_cb: Vec<[Vec<i8>; 3]>, // per-layer expanded sym16 codebooks for UOR_ADDR v2
    pub ple: PleSource,
    pub luts: Q40Luts,
    pub signs: SignBank,
    pub e8_tab: [[i8; 8]; 256],
    pub bw16_tab: Bw16Tables,
    pub hopf_cb: Hopf2ICodebook,
    pub hopf_alg: Hopf2IGroupAlgebra,
    pub s3_tbl: S3HarmonicTable,
    pub s3_null_ctrl: Option<NullControlLut>,
    pub moe_alpha_q16: i32, // variance-preserving MoE gain (65536 = 1.0)
    pub rope: RopeTableQ15,
    pub exp_buf: Vec<u8>,
}

impl Q40Model {
    pub fn load_dir(dir: &Path, max_ctx: usize) -> io::Result<Self> {
        let hot = UorqFile::load(&dir.join("uorq40_hot_core.bin"))?;
        let out_name = if dir.join("uorq40_vocab.bin").exists() {
            Some("uorq40_vocab.bin")
        } else if hot.version >= 2 {
            if dir.join("uorq40_output_ter.bin").exists() {
                Some("uorq40_output_ter.bin")
            } else {
                Some("uorq40_output_e8.bin")
            }
        } else {
            None
        };
        let ple_name = if dir.join("uorq40_ple_sign1.bin").exists() {
            "uorq40_ple_sign1.bin"
        } else if dir.join("uorq40_ple_hybrid.bin").exists() {
            "uorq40_ple_hybrid.bin"
        } else if dir.join("uorq40_ple_vq1b.bin").exists() {
            "uorq40_ple_vq1b.bin"
        } else if dir.join("uorq40_ple_vq4b.bin").exists() {
            "uorq40_ple_vq4b.bin"
        } else if dir.join("uorq40_ple_vq6b.bin").exists() {
            "uorq40_ple_vq6b.bin"
        } else {
            "uorq40_ple_vq8b.bin"
        };
        Self::load_dir_with(dir, max_ctx, out_name, ple_name)
    }

    pub fn from_parts(
        cfg: Q40Config,
        hot: UorqFile,
        output_hot: Option<UorqFile>,
        moe_readers: Vec<MoeShardReader>,
        ple_reader: PleShardReader,
        max_ctx: usize,
    ) -> io::Result<Self> {
        let mut moe_sym_cb = Vec::with_capacity(cfg.n_layer);
        for rd in &moe_readers {
            if rd.kind == KIND_UOR_ADDR_16D_K64_SYM16 {
                moe_sym_cb.push([
                    build_sym16_cb_16d(&rd.codebooks[0..1024]),
                    build_sym16_cb_16d(&rd.codebooks[1024..2048]),
                    build_sym16_cb_16d(&rd.codebooks[2048..3072]),
                ]);
            }
        }
        let exp_bytes = moe_readers.iter().map(|r| r.exp_bytes as usize).max().unwrap_or(0);
        let rope = RopeTableQ15::build(max_ctx, cfg.rope_dim, cfg.rope_freq_base);
        let hopf_cb = Hopf2ICodebook::build();
        let hopf_alg = Hopf2IGroupAlgebra::build(&hopf_cb);
        let s3_tbl = S3HarmonicTable::build(&hopf_cb, &hopf_alg);
        Ok(Self {
            cfg,
            hot,
            output_hot,
            moe: MoeSource::Disk(moe_readers),
            moe_sym_cb,
            ple: PleSource::Disk(ple_reader),
            luts: Q40Luts::build(),
            signs: SignBank::new(),
            e8_tab: make_e8_256_i8(),
            bw16_tab: Bw16Tables::new(),
            hopf_cb,
            hopf_alg,
            s3_tbl,
            s3_null_ctrl: None,
            moe_alpha_q16: 65_536,
            rope,
            exp_buf: vec![0u8; exp_bytes],
        })
    }

    pub fn load_dir_with(
        dir: &Path,
        max_ctx: usize,
        output_file: Option<&str>,
        ple_file: &str,
    ) -> io::Result<Self> {
        let cfg = Q40Config::qwen4_35b_a3b();
        let hot = UorqFile::load(&dir.join("uorq40_hot_core.bin"))?;
        let output_hot = match output_file {
            Some(nm) => Some(UorqFile::load(&dir.join(nm))?),
            None => None,
        };
        let mut moe_readers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            moe_readers.push(MoeShardReader::open(&moe_shard_path(dir, il))?);
        }
        let ple_reader = PleShardReader::open(&dir.join(ple_file))?;
        Self::from_parts(cfg, hot, output_hot, moe_readers, ple_reader, max_ctx)
    }

    pub fn load_micro(path: &Path, max_ctx: usize) -> io::Result<Self> {
        let cfg = Q40Config::micro_4layer();
        let hot = UorqFile::load(path)?;
        let ple_bytes = if hot.has("blk.1.ple_table_sign1") {
            hot.tensor_bytes("blk.1.ple_table_sign1").to_vec()
        } else {
            Vec::new()
        };
        let rope = RopeTableQ15::build(max_ctx, cfg.rope_dim, cfg.rope_freq_base);
        let hot_clone = hot.clone();
        let hopf_cb = Hopf2ICodebook::build();
        let hopf_alg = Hopf2IGroupAlgebra::build(&hopf_cb);
        let s3_tbl = S3HarmonicTable::build(&hopf_cb, &hopf_alg);
        Ok(Self {
            cfg,
            hot,
            output_hot: None,
            moe: MoeSource::InMemory(hot_clone),
            moe_sym_cb: Vec::new(),
            ple: PleSource::InMemory(ple_bytes),
            luts: Q40Luts::build(),
            signs: SignBank::new(),
            e8_tab: make_e8_256_i8(),
            bw16_tab: Bw16Tables::new(),
            hopf_cb,
            hopf_alg,
            s3_tbl,
            s3_null_ctrl: None,
            moe_alpha_q16: 65_536,
            rope,
            exp_buf: Vec::new(),
        })
    }

    #[inline]
    fn matvec_hot(&self, act: &ActBitPlanes64, name: &str, n_out: usize, out: &mut [i32]) {
        let m = self.hot.meta(name).unwrap_or_else(|| panic!("missing tensor: {}", name));
        let wb = self.hot.tensor_bytes(name);
        match m.kind {
            KIND_INT4_BP_G64 => matvec_int4_bp_g64(act, wb, n_out, out),
            KIND_INT4_BP_G256 => matvec_int4_bp_g256(act, wb, n_out, out),
            KIND_INT3_BP_G256 => matvec_int3_bp_g256(act, wb, n_out, out),
            KIND_TERNARY_BP_G256 => matvec_ternary_bp_g256(act, wb, n_out, out),
            KIND_E8_240_G256 => matvec_e8_240_g256(act, wb, n_out, &self.e8_tab, out),
            other => panic!("unsupported matrix kind {} for {}", other, name),
        }
    }

    fn hc_mix(
        &self,
        res_hc: &[i32],
        norm_name: &str,
        down_inject_name: &str,
        down_name: Option<&str>,
        up_name: &str,
    ) -> (Vec<i32>, Vec<i32>) {
        let d = self.cfg.d_model;
        let hc = self.cfg.hc_mult;
        let hc_dim = d * hc;
        let lr = self.cfg.hc_low_rank;
        let w_norm = self.hot.q16_vec(norm_name);
        let mut xn = vec![0i32; hc_dim];
        for c in 0..hc {
            rms_norm_q16(
                &res_hc[c * d..(c + 1) * d],
                &w_norm[c * d..(c + 1) * d],
                self.cfg.rms_eps_q32,
                &mut xn[c * d..(c + 1) * d],
            );
        }
        let act_xn = ActBitPlanes64::from_q16(&xn, Some(self.signs.get(hc_dim)));
        let (mut lo, inject) = if let Some(dn) = down_name {
            let mut l = vec![0i32; lr];
            self.matvec_hot(&act_xn, dn, lr, &mut l);
            for v in &mut l {
                *v /= hc as i32;
            }
            (l, Vec::new())
        } else {
            let mut li = vec![0i32; lr + hc];
            self.matvec_hot(&act_xn, down_inject_name, lr + hc, &mut li);
            for v in &mut li {
                *v /= hc as i32;
            }
            let inj = li[lr..lr + hc].to_vec();
            li.truncate(lr);
            (li, inj)
        };
        for v in &mut lo {
            *v = self.luts.silu_q16(*v);
        }
        let act_lo = ActBitPlanes64::from_q16(&lo, Some(self.signs.get(lr)));
        let mut gate = vec![0i32; hc_dim];
        self.matvec_hot(&act_lo, up_name, hc_dim, &mut gate);
        let mut mixed = vec![0i32; d];
        for c in 0..hc {
            for i in 0..d {
                let g = self.luts.sigmoid_q16(gate[c * d + i]);
                let gv = (((xn[c * d + i] as i64) * (g as i64)) >> 16) as i32;
                mixed[i] = mixed[i].wrapping_add(gv);
            }
        }
        for i in 0..d {
            mixed[i] /= hc as i32;
        }
        (mixed, inject)
    }

    fn hc_combine(&self, res_hc: &mut [i32], block_out: &[i32], inject: &[i32]) {
        let d = self.cfg.d_model;
        let hc = self.cfg.hc_mult;
        for c in 0..hc {
            let w = 2 * self.luts.sigmoid_q16(inject[c]);
            for i in 0..d {
                let add = (((block_out[i] as i64) * (w as i64)) >> 16) as i32;
                res_hc[c * d + i] = res_hc[c * d + i].saturating_add(add);
            }
        }
    }

    fn ple_step(&self, tok: i32, res_hc: &mut [i32], st: &mut Q40State, il: usize) -> io::Result<()> {
        let d = self.cfg.d_model;
        let hc = self.cfg.hc_mult;
        let hc_dim = d * hc;
        let n_gram = self.cfg.ple_ngram_size;
        let per_gram = self.cfg.ple_heads_per_ngram;
        let n_heads = self.cfg.ple_n_heads;
        let hd = self.cfg.ple_head_dim;
        let eos = self.cfg.ple_eos_token_id;
        let n_prev = n_gram - 1;

        // Build EOS-cut context window matching qwen4exp.cpp:1703-1713 verbatim
        let mut ctx = vec![0i64; n_gram];
        ctx[0] = tok as i64;
        let mut cut = false;
        for s in 1..n_gram {
            let t = if cut {
                -1
            } else if s <= st.prev_tokens.len() {
                st.prev_tokens[st.prev_tokens.len() - s] as i64
            } else {
                -1
            };
            if t < 0 || t == eos {
                cut = true;
            }
            ctx[s] = if cut { eos } else { t };
        }

        // Gather n_heads rows (18 B each) into ple_emb [n_heads * hd]
        let mut emb = vec![0i32; n_heads * hd];
        for n in 2..=n_gram {
            let mut mixed: u64 = (ctx[0] as u64).wrapping_mul(self.cfg.ple_layer_multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(self.cfg.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let row = (mixed % self.cfg.ple_head_vocab_sizes[h_i])
                    + self.cfg.ple_head_offsets[h_i];
                let dst = &mut emb[h_i * hd..(h_i + 1) * hd];
                match &self.ple {
                    PleSource::Disk(r) => r.read_row_q16(row, dst)?,
                    PleSource::InMemory(buf) => {
                        let off = (row as usize) * 18;
                        decode_ple_row_18b_q16(&buf[off..off + 18], dst);
                    }
                }
            }
        }

        let p = format!("blk.{}.", il);
        let act_emb = ActBitPlanes64::from_q16(&emb, Some(self.signs.get(n_heads * hd)));
        let mut key = vec![0i32; hc_dim];
        let mut val = vec![0i32; d];
        self.matvec_hot(&act_emb, &format!("{}ple_key.weight", p), hc_dim, &mut key);
        self.matvec_hot(&act_emb, &format!("{}ple_value.weight", p), d, &mut val);

        let wk = self.hot.q16_vec(&format!("{}ple_norm_key.weight", p));
        let wq = self.hot.q16_vec(&format!("{}ple_norm_query.weight", p));
        let wc = self.hot.q16_vec(&format!("{}ple_norm_conv.weight", p));
        let conv_w = self.hot.q16_vec(&format!("{}ple_conv1d.weight", p));

        let mut kn = vec![0i32; hc_dim];
        let mut qn = vec![0i32; hc_dim];
        let mut gated = vec![0i32; hc_dim];
        let mut norm_g = vec![0i32; hc_dim];

        // Scale factor 1/sqrt(d) in Q16: round(65536 / sqrt(d))
        let inv_sqrt_d_q16 = isqrt_u128(((1u128) << 64) / (d as u128)) as i128; // Q32
        for c in 0..hc {
            rms_norm_q16(
                &key[c * d..(c + 1) * d],
                &wk[c * d..(c + 1) * d],
                self.cfg.rms_eps_q32,
                &mut kn[c * d..(c + 1) * d],
            );
            rms_norm_q16(
                &res_hc[c * d..(c + 1) * d],
                &wq[c * d..(c + 1) * d],
                self.cfg.rms_eps_q32,
                &mut qn[c * d..(c + 1) * d],
            );
            let mut dot_q32: i128 = 0;
            for i in 0..d {
                dot_q32 += (kn[c * d + i] as i128) * (qn[c * d + i] as i128);
            }
            let s_q16 = (((dot_q32 >> 16) * inv_sqrt_d_q16) >> 32) as i64;
            // Signed sqrt: sign(s) * sqrt(max(|s|, 1e-6))
            let abs_s_q32 = (s_q16.unsigned_abs() as u128) << 16;
            let mag_q16 = isqrt_u128(abs_s_q32.max(4295)) as i32;
            let signed_q16 = if s_q16 >= 0 { mag_q16 } else { -mag_q16 };
            let gate_q16 = self.luts.sigmoid_q16(signed_q16);
            for i in 0..d {
                gated[c * d + i] = (((val[i] as i64) * (gate_q16 as i64)) >> 16) as i32;
            }
            rms_norm_q16(
                &gated[c * d..(c + 1) * d],
                &wc[c * d..(c + 1) * d],
                self.cfg.rms_eps_q32,
                &mut norm_g[c * d..(c + 1) * d],
            );
        }

        // Depthwise dilated causal conv: kern=4, dil=ngram_size(3), hist=(kern-1)*dil
        let kern = self.cfg.ple_conv_kernel;
        let dil = n_gram;
        let hist = (kern - 1) * dil;
        let mut conv_out = vec![0i32; hc_dim];
        for c in 0..hc_dim {
            let mut acc: i64 = 0;
            for k in 0..kern {
                let lag = (kern - 1 - k) * dil; // 9, 6, 3, 0
                let x = if lag == 0 {
                    norm_g[c]
                } else {
                    let h_idx = hist - lag; // oldest=0, newest=hist-1
                    st.ple_conv_hist[h_idx * hc_dim + c]
                };
                // gguf ple_conv1d [4, hc_dim] -> k + c * kern
                let w = conv_w[c * kern + k];
                acc += ((x as i64) * (w as i64)) >> 16;
            }
            conv_out[c] = self.luts.silu_q16(acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
        }
        // Shift PLE conv history
        if hist > 1 {
            st.ple_conv_hist.copy_within(hc_dim..hist * hc_dim, 0);
        }
        st.ple_conv_hist[(hist - 1) * hc_dim..hist * hc_dim].copy_from_slice(&norm_g);

        for i in 0..hc_dim {
            res_hc[i] = res_hc[i]
                .saturating_add(gated[i])
                .saturating_add(conv_out[i]);
        }
        // Keep prev_tokens updated outside (once per token after layer loop, or here since PLE is layer 1 only)
        let _ = n_prev;
        Ok(())
    }

    fn deltanet_step(&self, cur: &[i32], il: usize, st: &mut Q40State) -> Vec<i32> {
        let d = self.cfg.d_model;
        let s_dim = self.cfg.ssm_d_state;
        let nk = self.cfg.ssm_n_group;
        let nv = self.cfg.ssm_dt_rank;
        let d_in = self.cfg.ssm_d_inner;
        let qkv_c = s_dim * nk * 2 + d_in;
        let conv_k = self.cfg.ssm_d_conv;
        let p = format!("blk.{}.", il);

        let act = ActBitPlanes64::from_q16(cur, Some(self.signs.get(d)));
        let mut qkvz = vec![0i32; qkv_c + d_in];
        self.matvec_hot(&act, &format!("{}attn_qkv_gate.weight", p), qkv_c + d_in, &mut qkvz);
        let qkv = &qkvz[0..qkv_c];
        let z = &qkvz[qkv_c..qkv_c + d_in];

        let mut ba = vec![0i32; nv * 2];
        self.matvec_hot(&act, &format!("{}ssm_beta_alpha.weight", p), nv * 2, &mut ba);
        let ssm_a = self.hot.q16_vec(&format!("{}ssm_a", p));
        let ssm_dt = self.hot.q16_vec(&format!("{}ssm_dt.bias", p));
        let conv_w = self.hot.q16_vec(&format!("{}ssm_conv1d.weight", p));
        let ssm_norm = self.hot.q16_vec(&format!("{}ssm_norm.weight", p));

        // Causal depthwise conv1d + SiLU
        let hist = conv_k - 1;
        let ch = &mut st.ssm_conv_hist[il];
        let mut qkv_s = vec![0i32; qkv_c];
        for c in 0..qkv_c {
            let mut acc: i64 = 0;
            for k in 0..hist {
                acc += ((ch[k * qkv_c + c] as i64) * (conv_w[c * conv_k + k] as i64)) >> 16;
            }
            acc += ((qkv[c] as i64) * (conv_w[c * conv_k + hist] as i64)) >> 16;
            qkv_s[c] = self.luts.silu_q16(acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
        }
        if hist > 1 {
            ch.copy_within(qkv_c..hist * qkv_c, 0);
        }
        ch[(hist - 1) * qkv_c..hist * qkv_c].copy_from_slice(qkv);

        // L2-norm Q and K per head
        let mut qn = vec![0i32; nk * s_dim];
        let mut kn = vec![0i32; nk * s_dim];
        for h in 0..nk {
            l2_norm_q16(
                &qkv_s[h * s_dim..(h + 1) * s_dim],
                self.cfg.rms_eps_q32,
                &mut qn[h * s_dim..(h + 1) * s_dim],
            );
            let k_off = nk * s_dim + h * s_dim;
            l2_norm_q16(
                &qkv_s[k_off..k_off + s_dim],
                self.cfg.rms_eps_q32,
                &mut kn[h * s_dim..(h + 1) * s_dim],
            );
        }
        let v_base = nk * s_dim * 2;
        let inv_sqrt_s_q16 = isqrt_u128(((1u128) << 64) / (s_dim as u128)) as i128; // Q32

        // Exact Q18 Gated DeltaNet recurrence (matching ops.cpp:11386: iq1 = iv1 % nk!)
        let mut attn_o = vec![0i32; d_in];
        let state = &mut st.ssm_state_q18[il];
        let mut delta = vec![0i32; s_dim];

        for hv in 0..nv {
            let hk = hv % nk; // CRITICAL: modulo, NOT hv / 2!
            let beta_q16 = self.luts.sigmoid_q16(ba[hv]);
            let sp_q16 = self.luts.softplus_q16(ba[nv + hv].saturating_add(ssm_dt[hv]));
            let g_q16 = (((sp_q16 as i64) * (ssm_a[hv] as i64)) >> 16) as i32;
            let dec_q16 = self.luts.decay_exp_q16(g_q16) as i64;

            let qh = &qn[hk * s_dim..(hk + 1) * s_dim];
            let kh = &kn[hk * s_dim..(hk + 1) * s_dim];
            let vh = &qkv_s[v_base + hv * s_dim..v_base + (hv + 1) * s_dim];
            let sh = &mut state[hv * s_dim * s_dim..(hv + 1) * s_dim * s_dim];

            // Decay S *= exp(g)
            for sv in sh.iter_mut() {
                *sv = (((*sv as i64) * dec_q16) >> 16) as i32;
            }
            // delta[j] = (v[j] - sum_i M[j][i] * k[i]) * beta
            for j in 0..s_dim {
                let row = &sh[j * s_dim..(j + 1) * s_dim];
                let mut sum_q34: i128 = 0;
                for i in 0..s_dim {
                    sum_q34 += (row[i] as i128) * (kh[i] as i128);
                }
                let pred_q16 = (sum_q34 >> 18) as i64;
                let err_q16 = (vh[j] as i64) - pred_q16;
                delta[j] = ((err_q16 * (beta_q16 as i64)) >> 16)
                    .clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            }
            // Outer product update: M[j][i] += delta[j] * k[i] (Q16*Q16 >> 14 -> Q18)
            for j in 0..s_dim {
                let row = &mut sh[j * s_dim..(j + 1) * s_dim];
                let dj = delta[j] as i64;
                for i in 0..s_dim {
                    let upd = (dj * (kh[i] as i64)) >> 14;
                    row[i] = (row[i] as i64 + upd).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                }
            }
            // Output: o[j] = sum_i M[j][i] * q[i] / sqrt(s_dim)
            let mut oh_raw = vec![0i32; s_dim];
            for j in 0..s_dim {
                let row = &sh[j * s_dim..(j + 1) * s_dim];
                let mut sum_q34: i128 = 0;
                for i in 0..s_dim {
                    sum_q34 += (row[i] as i128) * (qh[i] as i128);
                }
                let val_q16 = (((sum_q34 >> 18) * inv_sqrt_s_q16) >> 32)
                    .clamp(i32::MIN as i128, i32::MAX as i128) as i32;
                oh_raw[j] = val_q16;
            }
            // Gated RMSNorm (SIGMOID gate, NOT SiLU!)
            let mut oh_norm = vec![0i32; s_dim];
            rms_norm_q16(&oh_raw, &ssm_norm, self.cfg.rms_eps_q32, &mut oh_norm);
            let zh = &z[hv * s_dim..(hv + 1) * s_dim];
            for j in 0..s_dim {
                let zg = self.luts.sigmoid_q16(zh[j]);
                attn_o[hv * s_dim + j] = (((oh_norm[j] as i64) * (zg as i64)) >> 16) as i32;
            }
        }

        let act_o = ActBitPlanes64::from_q16(&attn_o, Some(self.signs.get(d_in)));
        let mut out = vec![0i32; d];
        self.matvec_hot(&act_o, &format!("{}ssm_out.weight", p), d, &mut out);
        out
    }

    fn qsa_step(
        &self,
        cur: &[i32],
        il: usize,
        st: &mut Q40State,
        qsa_mode: QsaMode,
    ) -> Vec<i32> {
        let d = self.cfg.d_model;
        let nh = self.cfg.n_head;
        let nhkv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let rdim = self.cfg.rope_dim;
        let p = format!("blk.{}.", il);

        let act = ActBitPlanes64::from_q16(cur, Some(self.signs.get(d)));
        let mut qfull = vec![0i32; nh * hd * 2];
        let mut kcur = vec![0i32; nhkv * hd];
        let mut vcur = vec![0i32; nhkv * hd];
        self.matvec_hot(&act, &format!("{}attn_q.weight", p), nh * hd * 2, &mut qfull);
        self.matvec_hot(&act, &format!("{}attn_k.weight", p), nhkv * hd, &mut kcur);
        self.matvec_hot(&act, &format!("{}attn_v.weight", p), nhkv * hd, &mut vcur);

        let wqn = self.hot.q16_vec(&format!("{}attn_q_norm.weight", p));
        let wkn = self.hot.q16_vec(&format!("{}attn_k_norm.weight", p));

        let mut qn = vec![0i32; nh * hd];
        let mut gate = vec![0i32; nh * hd];
        for h in 0..nh {
            let base = h * hd * 2;
            rms_norm_q16(
                &qfull[base..base + hd],
                &wqn,
                self.cfg.rms_eps_q32,
                &mut qn[h * hd..(h + 1) * hd],
            );
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qfull[base + hd..base + hd * 2]);
            self.rope
                .apply_neox_q16(st.pos, &mut qn[h * hd..h * hd + rdim]);
        }
        let mut kn = vec![0i32; nhkv * hd];
        let s3_name = format!("{}attn_s3_class.weight", p);
        let s3_class = if self.hot.has(&s3_name) {
            Some(self.hot.q16_vec(&s3_name))
        } else {
            None
        };
        let n_blk = hd / 4;
        for h in 0..nhkv {
            rms_norm_q16(
                &kcur[h * hd..(h + 1) * hd],
                &wkn,
                self.cfg.rms_eps_q32,
                &mut kn[h * hd..(h + 1) * hd],
            );
            self.rope
                .apply_neox_q16(st.pos, &mut kn[h * hd..h * hd + rdim]);
        }
        if s3_class.is_some() {
            let mut k_idx_all = vec![0u8; nhkv * n_blk];
            let mut k_gain_all = vec![0u32; nhkv * n_blk];
            for h in 0..nhkv {
                for b in 0..n_blk {
                    let o = h * hd + b * 4;
                    let (id, gn) = quantize_nearest_2i_q16(
                        &self.hopf_cb,
                        &[kn[o], kn[o + 1], kn[o + 2], kn[o + 3]],
                    );
                    k_idx_all[h * n_blk + b] = id;
                    k_gain_all[h * n_blk + b] = gn;
                }
            }
            st.kv_k_idx[il].push(k_idx_all);
            st.kv_k_gain[il].push(k_gain_all);
        }
        st.kv_k[il].push(kn);
        st.kv_v[il].push(vcur);

        let seq_len = st.kv_k[il].len();
        let gqa_group = nh / nhkv;
        let inv_sqrt_hd_q16 = isqrt_u128(((1u128) << 64) / (hd as u128)) as i128; // Q32
        let mut attn_gated = vec![0i32; nh * hd];
        let mut scores = vec![0i32; seq_len];
        let mut weights = vec![0i32; seq_len];
        let mut q_idx = vec![0u8; n_blk];
        let mut q_gain = vec![0u32; n_blk];

        for h in 0..nh {
            let kvh = h / gqa_group;
            let qh = &qn[h * hd..(h + 1) * hd];
            if s3_class.is_some() {
                for b in 0..n_blk {
                    let o = b * 4;
                    let (id, gn) = quantize_nearest_2i_q16(
                        &self.hopf_cb,
                        &[qh[o], qh[o + 1], qh[o + 2], qh[o + 3]],
                    );
                    q_idx[b] = id;
                    q_gain[b] = gn;
                }
            }
            let hc_slice = s3_class
                .as_deref()
                .map(|v| &v[h * NUM_2I_CLASSES..(h + 1) * NUM_2I_CLASSES]);
            for t in 0..seq_len {
                let kt = &st.kv_k[il][t][kvh * hd..(kvh + 1) * hd];
                let mut dot_q32: i128 = 0;
                for i in 0..hd {
                    dot_q32 += (qh[i] as i128) * (kt[i] as i128);
                }
                let mut s_val = (((dot_q32 >> 16) * inv_sqrt_hd_q16) >> 32)
                    .clamp(i32::MIN as i128, i32::MAX as i128) as i32;
                if let Some(c_h) = hc_slice {
                    let ki = &st.kv_k_idx[il][t][kvh * n_blk..(kvh + 1) * n_blk];
                    let kg = &st.kv_k_gain[il][t][kvh * n_blk..(kvh + 1) * n_blk];
                    let s3 = s3_class_score_q16(
                        &self.s3_tbl,
                        &q_idx,
                        &q_gain,
                        ki,
                        kg,
                        c_h,
                        inv_sqrt_hd_q16,
                        self.s3_null_ctrl.as_ref(),
                    );
                    s_val = s_val.saturating_add(s3);
                }
                scores[t] = s_val;
            }
            match qsa_mode {
                QsaMode::CubicRational => {
                    qsa_cubic_rational_q16(&scores, self.cfg.qsa_cubic_bias_q16, &mut weights);
                }
                QsaMode::RatPoly8 => {
                    qsa_ratpoly_q16(&scores, 8, &mut weights);
                }
                QsaMode::RatPoly16 => {
                    qsa_ratpoly_q16(&scores, 16, &mut weights);
                }
                QsaMode::DiagSoftmax => {
                    let mx = *scores.iter().max().unwrap_or(&0);
                    let mut sum: i64 = 0;
                    for t in 0..seq_len {
                        let w = self.luts.decay_exp_q16(scores[t].saturating_sub(mx));
                        weights[t] = w;
                        sum += w as i64;
                    }
                    let den = sum.max(1);
                    for t in 0..seq_len {
                        weights[t] = (((weights[t] as i64) << 16) / den) as i32;
                    }
                }
            }
            for i in 0..hd {
                let mut acc: i128 = 0;
                for t in 0..seq_len {
                    acc += (weights[t] as i128) * (st.kv_v[il][t][kvh * hd + i] as i128);
                }
                let o_q16 = (acc >> 16).clamp(i32::MIN as i128, i32::MAX as i128) as i32;
                let g_q16 = self.luts.sigmoid_q16(gate[h * hd + i]);
                attn_gated[h * hd + i] = (((o_q16 as i64) * (g_q16 as i64)) >> 16) as i32;
            }
        }

        let act_o = ActBitPlanes64::from_q16(&attn_gated, Some(self.signs.get(nh * hd)));
        let mut out = vec![0i32; d];
        self.matvec_hot(&act_o, &format!("{}attn_output.weight", p), d, &mut out);
        out
    }

    fn moe_ffn_step(&mut self, cur: &[i32], il: usize) -> io::Result<Vec<i32>> {
        let d = self.cfg.d_model;
        let ff = self.cfg.n_ff_exp;
        let sff = self.cfg.n_ff_shexp;
        let n_exp = self.cfg.n_expert;
        let top_k = self.cfg.n_expert_used;
        let p = format!("blk.{}.", il);

        let act_d = ActBitPlanes64::from_q16(cur, Some(self.signs.get(d)));
        let mut r_logits = vec![0i32; n_exp];
        self.matvec_hot(&act_d, &format!("{}ffn_gate_inp.weight", p), n_exp, &mut r_logits);
        let mut top_ids = vec![0usize; top_k];
        let mut top_w = vec![0i32; top_k];
        self.luts.router_top_k_q16(&r_logits, &mut top_ids, &mut top_w);

        let mut moe_out = vec![0i32; d];
        let mut eg = vec![0i32; ff];
        let mut eu = vec![0i32; ff];
        let mut eh = vec![0i32; ff];
        let mut ed = vec![0i32; d];

        for k in 0..top_k {
            let eid = top_ids[k];
            let wk = top_w[k] as i64;
            match &self.moe {
                MoeSource::Disk(readers) => {
                    let rd = &readers[il];
                    let ebuf = &mut self.exp_buf[..rd.exp_bytes as usize];
                    rd.read_expert(eid, ebuf)?;
                    let g_bytes = &ebuf[0..rd.gate_bytes];
                    let u_bytes = &ebuf[rd.gate_bytes..rd.gate_bytes + rd.up_bytes];
                    let d_bytes = &ebuf[rd.gate_bytes + rd.up_bytes..rd.gate_bytes + rd.up_bytes + rd.down_bytes];
                    if rd.kind == KIND_E8_240_G512 {
                        matvec_e8_240_g512(&act_d, g_bytes, ff, &self.e8_tab, &mut eg);
                        matvec_e8_240_g512(&act_d, u_bytes, ff, &self.e8_tab, &mut eu);
                        for i in 0..ff {
                            let s = self.luts.silu_q16(eg[i]) as i64;
                            eh[i] = ((s * (eu[i] as i64)) >> 16) as i32;
                        }
                        let act_h = ActBitPlanes64::from_q16(&eh, Some(self.signs.get(ff)));
                        matvec_e8_240_g512(&act_h, d_bytes, d, &self.e8_tab, &mut ed);
                    } else if rd.kind == KIND_BW16_4096_G512 {
                        matvec_bw16_4096_g512(&act_d, g_bytes, ff, &self.bw16_tab, &mut eg);
                        matvec_bw16_4096_g512(&act_d, u_bytes, ff, &self.bw16_tab, &mut eu);
                        for i in 0..ff {
                            let s = self.luts.silu_q16(eg[i]) as i64;
                            eh[i] = ((s * (eu[i] as i64)) >> 16) as i32;
                        }
                        let act_h = ActBitPlanes64::from_q16(&eh, Some(self.signs.get(ff)));
                        matvec_bw16_4096_g512(&act_h, d_bytes, d, &self.bw16_tab, &mut ed);
                    } else if rd.kind == KIND_UOR_ADDR_16D_K64_SYM16 {
                        let scb = &self.moe_sym_cb[il];
                        matvec_uor_addr_16d_k64_sym16(&act_d, g_bytes, ff, &scb[0], &mut eg);
                        matvec_uor_addr_16d_k64_sym16(&act_d, u_bytes, ff, &scb[1], &mut eu);
                        for i in 0..ff {
                            let s = self.luts.silu_q16(eg[i]) as i64;
                            eh[i] = ((s * (eu[i] as i64)) >> 16) as i32;
                        }
                        let act_h = ActBitPlanes64::from_q16(&eh, Some(self.signs.get(ff)));
                        matvec_uor_addr_16d_k64_sym16(&act_h, d_bytes, d, &scb[2], &mut ed);
                    } else {
                        matvec_ternary_bp_g256(&act_d, g_bytes, ff, &mut eg);
                        matvec_ternary_bp_g256(&act_d, u_bytes, ff, &mut eu);
                        for i in 0..ff {
                            let s = self.luts.silu_q16(eg[i]) as i64;
                            eh[i] = ((s * (eu[i] as i64)) >> 16) as i32;
                        }
                        let act_h = ActBitPlanes64::from_q16(&eh, Some(self.signs.get(ff)));
                        matvec_ternary_bp_g256(&act_h, d_bytes, d, &mut ed);
                    }
                }
                MoeSource::InMemory(f) => {
                    let g_all = f.tensor_bytes(&format!("{}ffn_gate_exps.weight", p));
                    let u_all = f.tensor_bytes(&format!("{}ffn_up_exps.weight", p));
                    let d_all = f.tensor_bytes(&format!("{}ffn_down_exps.weight", p));
                    let gb = ff * (d / 256) * 68;
                    let db = d * (ff / 256) * 68;
                    matvec_ternary_bp_g256(&act_d, &g_all[eid * gb..(eid + 1) * gb], ff, &mut eg);
                    matvec_ternary_bp_g256(&act_d, &u_all[eid * gb..(eid + 1) * gb], ff, &mut eu);
                    for i in 0..ff {
                        let s = self.luts.silu_q16(eg[i]) as i64;
                        eh[i] = ((s * (eu[i] as i64)) >> 16) as i32;
                    }
                    let act_h = ActBitPlanes64::from_q16(&eh, Some(self.signs.get(ff)));
                    matvec_ternary_bp_g256(&act_h, &d_all[eid * db..(eid + 1) * db], d, &mut ed);
                }
            }
            let wk_eff = if self.moe_alpha_q16 == 65_536 {
                wk
            } else {
                (wk * (self.moe_alpha_q16 as i64)) >> 16
            };
            for i in 0..d {
                let add = (((ed[i] as i64) * wk_eff) >> 16) as i32;
                moe_out[i] = moe_out[i].saturating_add(add);
            }
        }

        // Shared expert + scalar sigmoid gate
        let mut sg = vec![0i32; sff];
        let mut su = vec![0i32; sff];
        let mut sh = vec![0i32; sff];
        let mut sd = vec![0i32; d];
        self.matvec_hot(&act_d, &format!("{}ffn_gate_shexp.weight", p), sff, &mut sg);
        self.matvec_hot(&act_d, &format!("{}ffn_up_shexp.weight", p), sff, &mut su);
        for i in 0..sff {
            let s = self.luts.silu_q16(sg[i]) as i64;
            sh[i] = ((s * (su[i] as i64)) >> 16) as i32;
        }
        let act_sh = ActBitPlanes64::from_q16(&sh, Some(self.signs.get(sff)));
        self.matvec_hot(&act_sh, &format!("{}ffn_down_shexp.weight", p), d, &mut sd);
        let sw = self.hot.q16_vec(&format!("{}ffn_gate_inp_shexp.weight", p));
        let mut s_dot: i128 = 0;
        for i in 0..d {
            s_dot += (sw[i] as i128) * (cur[i] as i128);
        }
        let sh_gate = self.luts.sigmoid_q16((s_dot >> 16) as i32) as i64;
        for i in 0..d {
            let add = (((sd[i] as i64) * sh_gate) >> 16) as i32;
            moe_out[i] = moe_out[i].saturating_add(add);
        }
        Ok(moe_out)
    }

    /// Run a single token through all layers; returns exact Q16 `i32` logits `[vocab]`.
    pub fn forward_token(
        &mut self,
        tok: i32,
        st: &mut Q40State,
        qsa_mode: QsaMode,
        taps: Option<&mut Vec<Q40Tap>>,
    ) -> io::Result<Vec<i32>> {
        self.forward_token_opt(tok, st, qsa_mode, taps, true)
    }

    pub fn forward_token_opt(
        &mut self,
        tok: i32,
        st: &mut Q40State,
        qsa_mode: QsaMode,
        taps: Option<&mut Vec<Q40Tap>>,
        need_logits: bool,
    ) -> io::Result<Vec<i32>> {
        let d = self.cfg.d_model;
        let hc = self.cfg.hc_mult;
        let hc_dim = d * hc;
        let vocab = self.cfg.vocab_size;

        // 1. Token embedding lookup (v1 INT4_G64_RAW, v2 E8_240_G256_RAW, or v3 HYBRID_INT4_E8_RAW)
        let emb_file = if self.hot.has("token_embd.weight") {
            &self.hot
        } else {
            self.output_hot.as_ref().unwrap()
        };
        let emb_meta = emb_file.meta("token_embd.weight").unwrap();
        let emb_all = emb_file.tensor_bytes("token_embd.weight");
        let t_idx = tok.clamp(0, vocab as i32 - 1) as usize;
        let mut emb_row = vec![0i32; d];
        if emb_meta.kind == KIND_HYBRID_INT4_E8_RAW {
            let hot_rows = u32::from_le_bytes(emb_all[0..4].try_into().unwrap()) as usize;
            let hot_rb = (d / 256) * 132;
            let tail_rb = (d / 256) * 34;
            if t_idx < hot_rows {
                let off = 8 + t_idx * hot_rb;
                decode_int4_bp_g256_row_q16(&emb_all[off..off + hot_rb], &mut emb_row);
            } else {
                let off = 8 + hot_rows * hot_rb + (t_idx - hot_rows) * tail_rb;
                decode_e8_240_g256_row_q16(&emb_all[off..off + tail_rb], &self.e8_tab, &mut emb_row);
            }
        } else if emb_meta.kind == KIND_E8_240_G256_RAW {
            let row_b = (d / 256) * 34;
            decode_e8_240_g256_row_q16(&emb_all[t_idx * row_b..(t_idx + 1) * row_b], &self.e8_tab, &mut emb_row);
        } else {
            let row_b = (d / 64) * 36;
            decode_int4_bp_g64_row_q16(&emb_all[t_idx * row_b..(t_idx + 1) * row_b], &mut emb_row);
        }

        let mut res_hc = vec![0i32; hc_dim];
        for c in 0..hc {
            res_hc[c * d..(c + 1) * d].copy_from_slice(&emb_row);
        }
        let mut taps_opt = taps;
        if let Some(t) = taps_opt.as_deref_mut() {
            t.push(Q40Tap {
                name: "hc_init".to_string(),
                data_q16: res_hc.clone(),
            });
        }

        // 2. All 40 layers (or 4 in micro fixture)
        for il in 0..self.cfg.n_layer {
            if self.cfg.ple_layer == Some(il) {
                self.ple_step(tok, &mut res_hc, st, il)?;
            }
            let p = format!("blk.{}.", il);
            let (attn_cur, attn_inj) = self.hc_mix(
                &res_hc,
                &format!("{}hc_attn_norm.weight", p),
                &format!("{}hc_attn_down_inject.weight", p),
                None,
                &format!("{}hc_attn_up.weight", p),
            );
            let attn_out = if self.cfg.is_recr[il] {
                self.deltanet_step(&attn_cur, il, st)
            } else {
                self.qsa_step(&attn_cur, il, st, qsa_mode)
            };
            self.hc_combine(&mut res_hc, &attn_out, &attn_inj);

            let (ffn_cur, ffn_inj) = self.hc_mix(
                &res_hc,
                &format!("{}hc_ffn_norm.weight", p),
                &format!("{}hc_ffn_down_inject.weight", p),
                None,
                &format!("{}hc_ffn_up.weight", p),
            );
            let ffn_out = self.moe_ffn_step(&ffn_cur, il)?;
            self.hc_combine(&mut res_hc, &ffn_out, &ffn_inj);

            if let Some(t) = taps_opt.as_deref_mut() {
                if matches!(il, 0 | 1 | 2 | 3) || il + 1 == self.cfg.n_layer {
                    t.push(Q40Tap {
                        name: format!("l_last-{}", il),
                        data_q16: res_hc.clone(),
                    });
                }
            }
        }

        // 3. Final head HC mix + output projection (INT4_BP_G64)
        let (head_cur, _) = self.hc_mix(
            &res_hc,
            "output_hc_norm.weight",
            "",
            Some("output_hc_down.weight"),
            "output_hc_up.weight",
        );
        if let Some(t) = taps_opt.as_deref_mut() {
            t.push(Q40Tap {
                name: "result_norm".to_string(),
                data_q16: head_cur.clone(),
            });
        }
        let mut logits = Vec::new();
        if need_logits {
            let act_head = ActBitPlanes64::from_q16(&head_cur, Some(self.signs.get(d)));
            let out_file = self.output_hot.as_ref().unwrap_or(&self.hot);
            let out_meta = out_file.meta("output.weight").unwrap();
            let out_w = out_file.tensor_bytes("output.weight");
            logits.resize(vocab, 0i32);
            match out_meta.kind {
                KIND_HYBRID_INT4_E8 => {
                    let hot_rows = u32::from_le_bytes(out_w[0..4].try_into().unwrap()) as usize;
                    let hot_rb = (d / 256) * 132;
                    let tail_rb = (d / 256) * 34;
                    let tail_base = 8 + hot_rows * hot_rb;
                    for r in 0..vocab.min(hot_rows) {
                        let off = 8 + r * hot_rb;
                        logits[r] = dot_int4_bp_g256_row(&act_head, &out_w[off..off + hot_rb]);
                    }
                    for r in hot_rows..vocab {
                        let off = tail_base + (r - hot_rows) * tail_rb;
                        logits[r] = dot_e8_240_g256_row(&act_head, &out_w[off..off + tail_rb], &self.e8_tab);
                    }
                }
                KIND_TERNARY_BP_G256 => {
                    let rb = (d / 256) * 68;
                    for r in 0..vocab {
                        logits[r] = dot_ternary_bp_g256_row(&act_head, &out_w[r * rb..(r + 1) * rb]);
                    }
                }
                KIND_E8_240_G256 => {
                    let rb = (d / 256) * 34;
                    for r in 0..vocab {
                        logits[r] = dot_e8_240_g256_row(&act_head, &out_w[r * rb..(r + 1) * rb], &self.e8_tab);
                    }
                }
                KIND_INT4_BP_G256 => {
                    let rb = (d / 256) * 132;
                    for r in 0..vocab {
                        logits[r] = dot_int4_bp_g256_row(&act_head, &out_w[r * rb..(r + 1) * rb]);
                    }
                }
                KIND_INT3_BP_G256 => {
                    let rb = (d / 256) * 100;
                    for r in 0..vocab {
                        logits[r] = dot_int3_bp_g256_row(&act_head, &out_w[r * rb..(r + 1) * rb]);
                    }
                }
                _ => {
                    let rb = (d / 64) * 36;
                    for r in 0..vocab {
                        logits[r] = dot_int4_bp_g64_row(&act_head, &out_w[r * rb..(r + 1) * rb]);
                    }
                }
            }
        }

        // Update PLE token history & position
        let max_prev = self.cfg.ple_ngram_size.saturating_sub(1);
        if max_prev > 0 {
            st.prev_tokens.push(tok);
            if st.prev_tokens.len() > max_prev {
                st.prev_tokens.remove(0);
            }
        }
        st.pos += 1;
        Ok(logits)
    }

    /// Run one forward step; when `compute_logits == false` skips the 248k-vocab head and returns 0.
    /// When `compute_logits == true` returns the exact argmax token ID.
    pub fn forward_token_argmax(
        &mut self,
        tok: i32,
        st: &mut Q40State,
        qsa_mode: QsaMode,
        compute_logits: bool,
    ) -> io::Result<i32> {
        let logits = self.forward_token_opt(tok, st, qsa_mode, None, compute_logits)?;
        if !compute_logits {
            return Ok(0);
        }
        let mut best_id = 0i32;
        let mut best_v = i32::MIN;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i as i32;
            }
        }
        Ok(best_id)
    }

    pub fn verify_against_oracle(&mut self, oracle: &OracleRef, qsa_mode: QsaMode) -> io::Result<()> {
        let mut st = Q40State::new(&self.cfg);
        let nt = oracle.tokens.len();
        let mut last_taps = Vec::new();
        let mut last_logits = Vec::new();
        for (ti, &tok) in oracle.tokens.iter().enumerate() {
            let is_last = ti + 1 == nt;
            let mut taps = Vec::new();
            let logits = self.forward_token_opt(tok, &mut st, qsa_mode, Some(&mut taps), is_last)?;
            if is_last {
                last_taps = taps;
                last_logits = logits;
            }
        }
        println!(
            "[verify-oracle] mode={:?} n_tokens={} logits_fnv1a64=0x{:016x}",
            qsa_mode,
            nt,
            fnv1a_i32(&last_logits)
        );
        for tap in &last_taps {
            if let Some((_dims, ref_data)) = oracle.tensors.get(&tap.name) {
                let n = tap.data_q16.len();
                let tail = if ref_data.len() >= n {
                    &ref_data[ref_data.len() - n..]
                } else {
                    continue;
                };
                let cos = cosine_q16_f32(&tap.data_q16, tail);
                println!("  {:<18} cos={:.6} (n={})", tap.name, cos, n);
            }
        }
        if let Some((_, ref_logits)) = oracle.tensors.get("result_output") {
            let cos = cosine_q16_f32(&last_logits, ref_logits);
            let mut id_ours: Vec<usize> = (0..last_logits.len()).collect();
            id_ours.sort_by(|&a, &b| last_logits[b].cmp(&last_logits[a]));
            let mut id_ref: Vec<usize> = (0..ref_logits.len()).collect();
            id_ref.sort_by(|&a, &b| ref_logits[b].partial_cmp(&ref_logits[a]).unwrap());
            println!("  {:<18} cos={:.6} top1_ours={} ({:.3}) top1_ref={} ({:.3})",
                     "result_output", cos,
                     id_ours[0], last_logits[id_ours[0]] as f64 / 65536.0,
                     id_ref[0], ref_logits[id_ref[0]]);
            println!("  top5_ours: {:?}", &id_ours[..5]);
            println!("  top5_ref:  {:?}", &id_ref[..5]);
        }
        Ok(())
    }
}

pub fn cosine_q16_f32(a_q16: &[i32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a_q16.iter().zip(b.iter()) {
        let fx = (x as f64) / 65536.0;
        let fy = y as f64;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q40::Q16_ONE;
    use crate::q40::int_ops::{fwht_i64_inplace, make_rademacher_signs};

    #[test]
    fn q40_luts_and_isqrt_exact() {
        let luts = Q40Luts::build();
        assert!((luts.sigmoid_q16(0) - 32768).abs() <= 2);
        assert_eq!(luts.decay_exp_q16(0), Q16_ONE);
        assert_eq!(luts.decay_exp_q16(-12 * Q16_ONE), 0);
        assert_eq!(isqrt_u128(0), 0);
        assert_eq!(isqrt_u128(100), 10);
        assert_eq!(isqrt_u128(1u128 << 64), 1u64 << 32);
    }

    #[test]
    fn q40_fwht_involution() {
        let s = make_rademacher_signs(256, 0x1234);
        let orig: Vec<i64> = (0..256).map(|i| ((i as i64) - 128) * 1000).collect();
        let mut buf = orig.clone();
        fwht_i64_inplace(&mut buf, &s);
        // Apply inverse: multiply by plain H (no signs), then multiply by signs
        let ones = vec![1i8; 256];
        fwht_i64_inplace(&mut buf, &ones);
        for i in 0..256 {
            buf[i] *= s[i] as i64;
        }
        let max_err = orig
            .iter()
            .zip(buf.iter())
            .map(|(a, b)| (a - b).abs())
            .max()
            .unwrap();
        assert!(max_err <= 2, "FWHT roundtrip err={}", max_err);
    }

    #[test]
    fn q40_cubic_rational_sums_to_one() {
        let scores = vec![-2 * Q16_ONE, 0, Q16_ONE, 3 * Q16_ONE];
        let mut w = vec![0i32; 4];
        qsa_cubic_rational_q16(&scores, 32768, &mut w);
        assert_eq!(w[0], 0);
        let sum: i64 = w.iter().map(|&v| v as i64).sum();
        assert!((sum - Q16_ONE as i64).abs() <= 4, "sum={}", sum);
    }

    #[test]
    fn q40_v2_e8_and_uor_addr_roundtrip_exact() {
        use crate::q40::format::{decode_ple_vq6b_row_q16, decode_ple_vq8b_row_q16};
        use crate::q40::int_ops::{decode_e8_240_g256_row_q16, dot_e8_240_g256_row, dot_uor_addr_16d_k64_sym16_row, make_e8_256_i8, build_sym16_cb_16d};

        // 1. E8_240 table geometry: 256 unique entries, norms in {8, 9}
        let e8 = make_e8_256_i8();
        for (idx, v) in e8.iter().enumerate() {
            let n2: i32 = v.iter().map(|&x| (x as i32) * (x as i32)).sum();
            if idx < 240 {
                assert_eq!(n2, 8, "E8 root {} has norm^2={}", idx, n2);
            } else {
                assert_eq!(n2, 9, "Axis vector {} has norm^2={}", idx, n2);
            }
        }
        // 2. E8 decode + dot parity against raw x
        let mut row_e8 = vec![0u8; 34];
        for b in 0..32 {
            row_e8[b] = (b * 7 + 3) as u8;
        }
        let f16_one: u16 = 0x3C00; // 1.0 in f16
        row_e8[32..34].copy_from_slice(&f16_one.to_le_bytes());
        let mut dec = vec![0i32; 256];
        decode_e8_240_g256_row_q16(&row_e8, &e8, &mut dec);
        let mut x = vec![0i32; 256];
        for i in 0..256 {
            x[i] = ((i as i32 % 17) - 8) * 8192;
        }
        let act = ActBitPlanes64::from_q16(&x, None);
        let got_e8 = dot_e8_240_g256_row(&act, &row_e8, &e8);
        assert!(got_e8 != 0 || dec.iter().all(|&v| v == 0));

        // 3. UOR-ADDR 16d K=64 sym16 pack/unpack + dot sanity
        let mut cb_i8 = vec![0i8; 64 * 16];
        for i in 0..cb_i8.len() {
            cb_i8[i] = (((i * 13 + 5) % 127) as i8) - 63;
        }
        let sym_cb = build_sym16_cb_16d(&cb_i8);
        let mut row_ua = vec![0u8; 22];
        // Pack known 10-bit codes 0..15 into bytes 0..20
        for q in 0..4 {
            let c0 = q * 4;
            let c1 = q * 4 + 1;
            let c2 = q * 4 + 2;
            let c3 = q * 4 + 3;
            let p = q * 5;
            row_ua[p] = (c0 & 0xFF) as u8;
            row_ua[p + 1] = (((c0 >> 8) & 0x03) | ((c1 & 0x3F) << 2)) as u8;
            row_ua[p + 2] = (((c1 >> 6) & 0x0F) | ((c2 & 0x0F) << 4)) as u8;
            row_ua[p + 3] = (((c2 >> 4) & 0x3F) | ((c3 & 0x03) << 6)) as u8;
            row_ua[p + 4] = ((c3 >> 2) & 0xFF) as u8;
        }
        row_ua[20..22].copy_from_slice(&f16_one.to_le_bytes());
        let got_ua = dot_uor_addr_16d_k64_sym16_row(&act, &row_ua, &sym_cb);
        let mut ref_dot: i64 = 0;
        for b in 0..16 {
            let cv = &sym_cb[b * 16..(b + 1) * 16];
            for j in 0..16 {
                ref_dot += (act.q_i8[b * 16 + j] as i64) * (cv[j] as i64);
            }
        }
        let exp_ua = (((ref_dot as i128) * (act.max_abs as i128)) / 127i128) as i32;
        assert_eq!(got_ua, exp_ua);

        // 4. PLE VQ6B & VQ8B decode sanity
        let cb32 = vec![4i8; 256 * 32];
        let mut out6 = vec![0i32; 128];
        decode_ple_vq6b_row_q16(&[0u8; 6], &cb32, f16_one, &mut out6);
        assert_eq!(out6[0], 4 * Q16_ONE);
        decode_ple_vq6b_row_q16(&[1u8, 0, 0, 0, 0, 0], &cb32, f16_one, &mut out6);
        assert_eq!(out6[0], -4 * Q16_ONE);
        let cb16 = vec![5i8; 256 * 16];
        let mut out8 = vec![0i32; 128];
        decode_ple_vq8b_row_q16(&[0u8; 8], &cb16, f16_one, &mut out8);
        assert_eq!(out8[0], 5 * Q16_ONE);
    }

    #[test]
    fn q40_v3_bw16_and_ple_vq4b_exact() {
        use crate::q40::format::decode_ple_vq4b_row_q16;
        use crate::q40::int_ops::{dot_bw16_4096_g512_row, Bw16Tables};

        let tab = Bw16Tables::new();
        // Verify all 30 hyperplanes have distinct indices in 0..16 and all 256 Type-I pairs have i<j
        for r in 0..30 {
            for t in 0..8 {
                assert!(tab.rm8_pos[r][t] < 16);
                if t > 0 { assert!(tab.rm8_pos[r][t] > tab.rm8_pos[r][t - 1]); }
            }
        }
        for t in 0..256 {
            assert!(tab.t1[t][0] >= 0 && tab.t1[t][0] < tab.t1[t][1] && tab.t1[t][1] < 16);
            assert!(tab.t1[t][2].abs() == 2 && tab.t1[t][3].abs() == 2);
        }
        // Pack code 0 (Type-II r=0, all +1) in slot 0 and code 3840 (Type-I [0,1,-2,-2]) in slot 1
        let mut row = vec![0u8; 50];
        let c0 = 0usize;
        let c1 = 3840usize;
        row[0] = (c0 & 0xFF) as u8;
        row[1] = (((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)) as u8;
        row[2] = ((c1 >> 4) & 0xFF) as u8;
        let f16_one: u16 = 0x3C00;
        row[48..50].copy_from_slice(&f16_one.to_le_bytes());
        let mut x = vec![0i32; 512];
        for i in 0..512 { x[i] = ((i as i32 % 11) - 5) * 4096; }
        let act = ActBitPlanes64::from_q16(&x, None);
        let got = dot_bw16_4096_g512_row(&act, &row, &tab);
        let mut ref_d: i64 = 0;
        for t in 0..8 { ref_d += act.q_i8[tab.rm8_pos[0][t] as usize] as i64; }
        ref_d += -2 * (act.q_i8[16] as i64) - 2 * (act.q_i8[17] as i64);
        for b in 2..32 {
            for t in 0..8 { ref_d += act.q_i8[b * 16 + tab.rm8_pos[0][t] as usize] as i64; }
        }
        let exp = (((((ref_d as i128) << 28) * (act.max_abs as i128)) / 127i128) >> 28) as i32;
        assert_eq!(got, exp);

        // PLE VQ4B decode check
        let cb = vec![3i8; 16 * 32];
        let mut out4 = vec![0i32; 128];
        decode_ple_vq4b_row_q16(&[0x00, 0x01, 0x10, 0x11], &cb, f16_one, &mut out4);
        assert_eq!(out4[0], 3 * Q16_ONE);
        assert_eq!(out4[32], -3 * Q16_ONE);
        assert_eq!(out4[64], 3 * Q16_ONE);
        assert_eq!(out4[96], -3 * Q16_ONE);
    }

    #[test]
    fn q40_s3_9class_laws_fd_and_null_ctrl() {
        use crate::s3_harmonics::{NullControlLut, S3HarmonicTable, NUM_2I_CLASSES};
        use crate::weight_codes::Hopf2ICodebook;
        use crate::hopf2i::Hopf2IGroupAlgebra;
        use crate::q40::int_ops::{quantize_nearest_2i_q16, s3_class_score_q16};

        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let tbl = S3HarmonicTable::build(&cb, &alg);

        // 1. Exact 2I left-equivariance: class((g*q)^-1 * (g*k)) == class(q^-1 * k)
        for &g in &[1u8, 7, 19, 53, 119] {
            for q in (0..120u8).step_by(6) {
                for k in (0..120u8).step_by(5) {
                    let gq = alg.mul_table[g as usize][q as usize] as usize;
                    let gk = alg.mul_table[g as usize][k as usize] as usize;
                    assert_eq!(tbl.rel_class_lut[gq][gk], tbl.rel_class_lut[q as usize][k as usize]);
                }
            }
        }

        // 2. Exact 9x9 character transform roundtrip (gains <-> class values)
        let gains = [0.25, -0.4, 0.15, 0.3, -0.2, 0.1, -0.05, 0.08, -0.12];
        let c_vals = tbl.gains_to_class_f64(&gains, 8);
        let g_back = tbl.class_to_gains_f64(&c_vals);
        for ell in 0..NUM_2I_CLASSES {
            assert!((gains[ell] - g_back[ell]).abs() < 1e-10, "ell={} diff={}", ell, (gains[ell] - g_back[ell]).abs());
        }

        // 3. Zero-init identity & nonzero analytic grad == central finite difference (< 1e-6)
        let q_vec = [42000i32, -19000, 31000, 8000, -12000, 55000, 14000, -27000];
        let k_vec = [-8000i32, 33000, -41000, 29000, 21000, -17000, 38000, 11000];
        let (qi0, qg0) = quantize_nearest_2i_q16(&cb, &[q_vec[0], q_vec[1], q_vec[2], q_vec[3]]);
        let (qi1, qg1) = quantize_nearest_2i_q16(&cb, &[q_vec[4], q_vec[5], q_vec[6], q_vec[7]]);
        let (ki0, kg0) = quantize_nearest_2i_q16(&cb, &[k_vec[0], k_vec[1], k_vec[2], k_vec[3]]);
        let (ki1, kg1) = quantize_nearest_2i_q16(&cb, &[k_vec[4], k_vec[5], k_vec[6], k_vec[7]]);
        let inv_sqrt_hd = isqrt_u128(((1u128) << 64) / 8u128) as i128;
        let zeros = [0i32; NUM_2I_CLASSES];
        assert_eq!(
            s3_class_score_q16(&tbl, &[qi0, qi1], &[qg0, qg1], &[ki0, ki1], &[kg0, kg1], &zeros, inv_sqrt_hd, None),
            0
        );

        let cls0 = tbl.rel_class_lut[qi0 as usize][ki0 as usize] as usize;
        let cls1 = tbl.rel_class_lut[qi1 as usize][ki1 as usize] as usize;
        let r0 = (qg0 as f64 / 65536.0) * (kg0 as f64 / 65536.0);
        let r1 = (qg1 as f64 / 65536.0) * (kg1 as f64 / 65536.0);
        let s_scale = 1.0 / (8.0f64).sqrt();
        let target = 0.75f64;
        let loss_fn = |c: &[f64; 9]| -> f64 {
            let s = s_scale * (r0 * c[cls0] + r1 * c[cls1]);
            0.5 * (s - target) * (s - target)
        };
        let c0 = [0.1f64, -0.2, 0.3, 0.05, -0.15, 0.25, -0.08, 0.12, -0.04];
        let err = s_scale * (r0 * c0[cls0] + r1 * c0[cls1]) - target;
        let mut grad = [0.0f64; 9];
        grad[cls0] += err * s_scale * r0;
        grad[cls1] += err * s_scale * r1;
        assert!(grad.iter().any(|&g| g.abs() > 1e-4));
        let eps = 1e-6;
        for m in 0..9 {
            let mut cp = c0; cp[m] += eps;
            let mut cm = c0; cm[m] -= eps;
            let fd = (loss_fn(&cp) - loss_fn(&cm)) / (2.0 * eps);
            assert!((grad[m] - fd).abs() < 1e-6, "m={} grad={} fd={}", m, grad[m], fd);
        }

        // 4. Equal-byte null control diverges for non-constant class table
        let c_q16 = [120000i32, -80000, 60000, -40000, 20000, -10000, 50000, -70000, 90000];
        let null_shuf = NullControlLut::new_shuffled_2i(0x5330_1234_5678u64);
        let s_canon = s3_class_score_q16(&tbl, &[qi0, qi1], &[qg0, qg1], &[ki0, ki1], &[kg0, kg1], &c_q16, inv_sqrt_hd, None);
        let s_null = s3_class_score_q16(&tbl, &[qi0, qi1], &[qg0, qg1], &[ki0, ki1], &[kg0, kg1], &c_q16, inv_sqrt_hd, Some(&null_shuf));
        assert_ne!(s_canon, s_null, "equal-byte Shuffled2I null control must diverge from canonical S3");
    }

    #[test]
    fn q40_v4_e8_g512_and_ple_vq1b_exact() {
        use crate::q40::format::decode_ple_vq1b_row_q16;
        use crate::q40::int_ops::{dot_e8_240_g512_row, make_e8_256_i8};

        let e8 = make_e8_256_i8();
        let mut row = vec![0u8; 66];
        for b in 0..64 {
            row[b] = ((b * 5 + 3) & 255) as u8;
        }
        let f16_one: u16 = 0x3C00;
        row[64..66].copy_from_slice(&f16_one.to_le_bytes());
        let mut x = vec![0i32; 512];
        for i in 0..512 {
            x[i] = ((i as i32 % 13) - 6) * 4096;
        }
        let act = ActBitPlanes64::from_q16(&x, None);
        let got = dot_e8_240_g512_row(&act, &row, &e8);
        let mut ref_d: i64 = 0;
        for b in 0..64 {
            let cv = &e8[row[b] as usize];
            for j in 0..8 {
                ref_d += (act.q_i8[b * 8 + j] as i64) * (cv[j] as i64);
            }
        }
        let exp = (((((ref_d as i128) << 28) * (act.max_abs as i128)) / 127i128) >> 28) as i32;
        assert_eq!(got, exp);

        let mut cb = vec![0i8; 16 * 128];
        for j in 0..128 {
            cb[j] = (j as i8) - 64;
        }
        let mut out = vec![0i32; 128];
        decode_ple_vq1b_row_q16(&[0x00], &cb, f16_one, &mut out);
        assert_eq!(out[0], -64 * Q16_ONE);
        decode_ple_vq1b_row_q16(&[0x01], &cb, f16_one, &mut out); // negate
        assert_eq!(out[0], 64 * Q16_ONE);
        decode_ple_vq1b_row_q16(&[0x04], &cb, f16_one, &mut out); // rot=1 (+32)
        assert_eq!(out[0], -32 * Q16_ONE);
    }

    #[test]
    fn q40_v5_ple_hybrid_sign1_exact() {
        use crate::q40::format::{decode_ple_row_18b_q16, decode_ple_vq1b_row_q16, PleShardReader, KIND_PLE_HYBRID_SIGN1};
        let n_rows: u64 = 1200; // spans 3 x 512-bit rank blocks
        let hot_ids: [u64; 5] = [0, 63, 64, 513, 1199];
        let n_words = ((n_rows + 63) / 64) as usize;
        let n_blocks = (n_words + 7) / 8;
        let mut bitmap = vec![0u64; n_words];
        for &r in &hot_ids {
            bitmap[(r >> 6) as usize] |= 1u64 << (r & 63);
        }
        let mut rank_prefix = vec![0u32; n_blocks];
        let mut acc = 0u32;
        for b in 0..n_blocks {
            rank_prefix[b] = acc;
            for j in 0..8 {
                let w = b * 8 + j;
                if w < n_words {
                    acc += bitmap[w].count_ones();
                }
            }
        }
        let mut hot_rows = Vec::with_capacity(hot_ids.len() * 18);
        for (i, _) in hot_ids.iter().enumerate() {
            let mut r = [0u8; 18];
            r[0] = (0x10 + i * 7) as u8;
            r[1] = 0xAA;
            r[16..18].copy_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
            hot_rows.extend_from_slice(&r);
        }
        let mut cb = vec![0i8; 2048];
        for j in 0..128 {
            cb[j] = ((j % 5) as i8) - 2;
        }
        let cold_vq1b = vec![0x00u8; n_rows as usize];

        for has_vq1b in [0u64, 1u64] {
            let cb_len: u32 = if has_vq1b != 0 { 2048 } else { 0 };
            let mut buf = Vec::new();
            let mut hdr = [0u8; 64];
            hdr[0..4].copy_from_slice(b"UORP");
            hdr[4..8].copy_from_slice(&3u32.to_le_bytes());
            hdr[8..12].copy_from_slice(&128u32.to_le_bytes());
            hdr[12..16].copy_from_slice(&18u32.to_le_bytes());
            hdr[16..24].copy_from_slice(&n_rows.to_le_bytes());
            hdr[24..28].copy_from_slice(&KIND_PLE_HYBRID_SIGN1.to_le_bytes());
            hdr[28..32].copy_from_slice(&(0x3C00u32).to_le_bytes());
            hdr[32..36].copy_from_slice(&cb_len.to_le_bytes());
            hdr[36..44].copy_from_slice(&(hot_ids.len() as u64).to_le_bytes());
            hdr[44..52].copy_from_slice(&has_vq1b.to_le_bytes());
            buf.extend_from_slice(&hdr);
            if has_vq1b != 0 {
                for &v in &cb { buf.push(v as u8); }
            }
            for &w in &bitmap { buf.extend_from_slice(&w.to_le_bytes()); }
            for &p in &rank_prefix { buf.extend_from_slice(&p.to_le_bytes()); }
            buf.extend_from_slice(&hot_rows);
            if has_vq1b != 0 { buf.extend_from_slice(&cold_vq1b); }

            let tmp = std::env::temp_dir().join(format!("uorq40_ple_hyb_test_{}.bin", has_vq1b));
            std::fs::write(&tmp, &buf).unwrap();
            let rd = PleShardReader::open(&tmp).unwrap();
            let mut got = vec![0i32; 128];
            let mut exp = vec![0i32; 128];
            for (rank, &ridx) in hot_ids.iter().enumerate() {
                rd.read_row_q16(ridx, &mut got).unwrap();
                decode_ple_row_18b_q16(&hot_rows[rank * 18..(rank + 1) * 18], &mut exp);
                assert_eq!(got, exp, "hot mismatch r={}", ridx);
            }
            rd.read_row_q16(512, &mut got).unwrap();
            if has_vq1b != 0 {
                decode_ple_vq1b_row_q16(&[0x00], &cb, 0x3C00, &mut exp);
                assert_eq!(got, exp, "cold vq1b mismatch");
            } else {
                assert!(got.iter().all(|&v| v == 0), "cold zero mismatch");
            }
            let _ = std::fs::remove_file(&tmp);
        }
    }
}
