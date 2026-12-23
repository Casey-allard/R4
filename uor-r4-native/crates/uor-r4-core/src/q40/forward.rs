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
    UorqFile,
};
use crate::q40::int_ops::{
    decode_int4_bp_g64_row_q16, dot_int4_bp_g64_row, fnv1a_i32, isqrt_u128, l2_norm_q16,
    matvec_int4_bp_g64, matvec_ternary_bp_g256, qsa_cubic_rational_q16, rms_norm_q16,
    ActBitPlanes64, Q40Luts, RopeTableQ15, SignBank,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaMode {
    CubicRational,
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
        for il in 0..cfg.n_layer {
            if cfg.is_recr[il] {
                ssm_conv_hist.push(vec![0i32; (cfg.ssm_d_conv - 1) * qkv_c]);
                ssm_state_q18.push(vec![
                    0i32;
                    cfg.ssm_dt_rank * cfg.ssm_d_state * cfg.ssm_d_state
                ]);
                kv_k.push(Vec::new());
                kv_v.push(Vec::new());
            } else {
                ssm_conv_hist.push(Vec::new());
                ssm_state_q18.push(Vec::new());
                kv_k.push(Vec::new());
                kv_v.push(Vec::new());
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
    }
}

pub struct Q40Tap {
    pub name: String,
    pub data_q16: Vec<i32>,
}

pub struct Q40Model {
    pub cfg: Q40Config,
    pub hot: UorqFile,
    pub moe: MoeSource,
    pub ple: PleSource,
    pub luts: Q40Luts,
    pub signs: SignBank,
    pub rope: RopeTableQ15,
    pub exp_buf: Vec<u8>,
}

impl Q40Model {
    pub fn load_dir(dir: &Path, max_ctx: usize) -> io::Result<Self> {
        let cfg = Q40Config::qwen4_35b_a3b();
        let hot = UorqFile::load(&dir.join("uorq40_hot_core.bin"))?;
        let mut moe_readers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            moe_readers.push(MoeShardReader::open(&moe_shard_path(dir, il))?);
        }
        let ple_reader = PleShardReader::open(&dir.join("uorq40_ple_sign1.bin"))?;
        let exp_bytes = moe_readers[0].exp_bytes as usize;
        let rope = RopeTableQ15::build(max_ctx, cfg.rope_dim, cfg.rope_freq_base);
        Ok(Self {
            cfg,
            hot,
            moe: MoeSource::Disk(moe_readers),
            ple: PleSource::Disk(ple_reader),
            luts: Q40Luts::build(),
            signs: SignBank::new(),
            rope,
            exp_buf: vec![0u8; exp_bytes],
        })
    }

    pub fn load_micro(path: &Path, max_ctx: usize) -> io::Result<Self> {
        let cfg = Q40Config::micro_4layer();
        let hot = UorqFile::load(path)?;
        let ple_bytes = hot.tensor_bytes("blk.1.ple_table_sign1").to_vec();
        let rope = RopeTableQ15::build(max_ctx, cfg.rope_dim, cfg.rope_freq_base);
        let hot_clone = hot.clone();
        Ok(Self {
            cfg,
            hot,
            moe: MoeSource::InMemory(hot_clone),
            ple: PleSource::InMemory(ple_bytes),
            luts: Q40Luts::build(),
            signs: SignBank::new(),
            rope,
            exp_buf: Vec::new(),
        })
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
            matvec_int4_bp_g64(&act_xn, self.hot.tensor_bytes(dn), lr, &mut l);
            for v in &mut l {
                *v /= hc as i32;
            }
            (l, Vec::new())
        } else {
            let mut li = vec![0i32; lr + hc];
            matvec_int4_bp_g64(
                &act_xn,
                self.hot.tensor_bytes(down_inject_name),
                lr + hc,
                &mut li,
            );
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
        matvec_int4_bp_g64(&act_lo, self.hot.tensor_bytes(up_name), hc_dim, &mut gate);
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
        matvec_int4_bp_g64(
            &act_emb,
            self.hot.tensor_bytes(&format!("{}ple_key.weight", p)),
            hc_dim,
            &mut key,
        );
        matvec_int4_bp_g64(
            &act_emb,
            self.hot.tensor_bytes(&format!("{}ple_value.weight", p)),
            d,
            &mut val,
        );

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
        matvec_int4_bp_g64(
            &act,
            self.hot.tensor_bytes(&format!("{}attn_qkv_gate.weight", p)),
            qkv_c + d_in,
            &mut qkvz,
        );
        let qkv = &qkvz[0..qkv_c];
        let z = &qkvz[qkv_c..qkv_c + d_in];

        let mut ba = vec![0i32; nv * 2];
        matvec_int4_bp_g64(
            &act,
            self.hot.tensor_bytes(&format!("{}ssm_beta_alpha.weight", p)),
            nv * 2,
            &mut ba,
        );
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
        matvec_int4_bp_g64(
            &act_o,
            self.hot.tensor_bytes(&format!("{}ssm_out.weight", p)),
            d,
            &mut out,
        );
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
        matvec_int4_bp_g64(
            &act,
            self.hot.tensor_bytes(&format!("{}attn_q.weight", p)),
            nh * hd * 2,
            &mut qfull,
        );
        matvec_int4_bp_g64(
            &act,
            self.hot.tensor_bytes(&format!("{}attn_k.weight", p)),
            nhkv * hd,
            &mut kcur,
        );
        matvec_int4_bp_g64(
            &act,
            self.hot.tensor_bytes(&format!("{}attn_v.weight", p)),
            nhkv * hd,
            &mut vcur,
        );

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
        st.kv_k[il].push(kn);
        st.kv_v[il].push(vcur);

        let seq_len = st.kv_k[il].len();
        let gqa_group = nh / nhkv;
        let inv_sqrt_hd_q16 = isqrt_u128(((1u128) << 64) / (hd as u128)) as i128; // Q32
        let mut attn_gated = vec![0i32; nh * hd];
        let mut scores = vec![0i32; seq_len];
        let mut weights = vec![0i32; seq_len];

        for h in 0..nh {
            let kvh = h / gqa_group;
            let qh = &qn[h * hd..(h + 1) * hd];
            for t in 0..seq_len {
                let kt = &st.kv_k[il][t][kvh * hd..(kvh + 1) * hd];
                let mut dot_q32: i128 = 0;
                for i in 0..hd {
                    dot_q32 += (qh[i] as i128) * (kt[i] as i128);
                }
                scores[t] = (((dot_q32 >> 16) * inv_sqrt_hd_q16) >> 32)
                    .clamp(i32::MIN as i128, i32::MAX as i128) as i32;
            }
            match qsa_mode {
                QsaMode::CubicRational => {
                    qsa_cubic_rational_q16(&scores, self.cfg.qsa_cubic_bias_q16, &mut weights);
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
        matvec_int4_bp_g64(
            &act_o,
            self.hot.tensor_bytes(&format!("{}attn_output.weight", p)),
            d,
            &mut out,
        );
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
        matvec_int4_bp_g64(
            &act_d,
            self.hot.tensor_bytes(&format!("{}ffn_gate_inp.weight", p)),
            n_exp,
            &mut r_logits,
        );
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
                    rd.read_expert(eid, &mut self.exp_buf)?;
                    let g_bytes = &self.exp_buf[0..rd.gate_bytes];
                    let u_bytes = &self.exp_buf[rd.gate_bytes..rd.gate_bytes + rd.up_bytes];
                    let d_bytes = &self.exp_buf[rd.gate_bytes + rd.up_bytes..];
                    matvec_ternary_bp_g256(&act_d, g_bytes, ff, &mut eg);
                    matvec_ternary_bp_g256(&act_d, u_bytes, ff, &mut eu);
                    for i in 0..ff {
                        let s = self.luts.silu_q16(eg[i]) as i64;
                        eh[i] = ((s * (eu[i] as i64)) >> 16) as i32;
                    }
                    let act_h = ActBitPlanes64::from_q16(&eh, Some(self.signs.get(ff)));
                    matvec_ternary_bp_g256(&act_h, d_bytes, d, &mut ed);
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
            for i in 0..d {
                let add = (((ed[i] as i64) * wk) >> 16) as i32;
                moe_out[i] = moe_out[i].saturating_add(add);
            }
        }

        // Shared expert + scalar sigmoid gate
        let mut sg = vec![0i32; sff];
        let mut su = vec![0i32; sff];
        let mut sh = vec![0i32; sff];
        let mut sd = vec![0i32; d];
        matvec_int4_bp_g64(
            &act_d,
            self.hot.tensor_bytes(&format!("{}ffn_gate_shexp.weight", p)),
            sff,
            &mut sg,
        );
        matvec_int4_bp_g64(
            &act_d,
            self.hot.tensor_bytes(&format!("{}ffn_up_shexp.weight", p)),
            sff,
            &mut su,
        );
        for i in 0..sff {
            let s = self.luts.silu_q16(sg[i]) as i64;
            sh[i] = ((s * (su[i] as i64)) >> 16) as i32;
        }
        let act_sh = ActBitPlanes64::from_q16(&sh, Some(self.signs.get(sff)));
        matvec_int4_bp_g64(
            &act_sh,
            self.hot.tensor_bytes(&format!("{}ffn_down_shexp.weight", p)),
            d,
            &mut sd,
        );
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

        // 1. Token embedding lookup (INT4_BP_G64_RAW, no FWHT)
        let emb_all = self.hot.tensor_bytes("token_embd.weight");
        let row_b = (d / 64) * 36;
        let t_idx = tok.clamp(0, vocab as i32 - 1) as usize;
        let mut emb_row = vec![0i32; d];
        decode_int4_bp_g64_row_q16(&emb_all[t_idx * row_b..(t_idx + 1) * row_b], &mut emb_row);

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
            let out_w = self.hot.tensor_bytes("output.weight");
            logits.resize(vocab, 0i32);
            for r in 0..vocab {
                logits[r] = dot_int4_bp_g64_row(&act_head, &out_w[r * row_b..(r + 1) * row_b]);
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
}
