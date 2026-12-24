//! Stage 3 (`R4-on-R4`) pure-Rust integer reference + strict causality & gradient checks:
//! - Stage 3A: Spatial phi-scale causal threshold adaptive routing (`z_t > 0` -> deep specialist blocks).
//! - Stage 3B: Temporal `R4-on-R4` (Token-Rate Core + Chunk-Rate Upper R4 Planner with causal `c - 1` shift).

use crate::isqrt_u64;
use crate::model::beta_gate_q8_v11e;
use crate::tilebank::UOR_ADDR_CL06_SYMS;
use crate::v9::Cl06Group;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stage3AConfig {
    pub split_block: usize,
    pub target_frac: f32,
    pub random_mode: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage3BConfig {
    pub n_low: usize,
    pub n_up: usize,
    pub n_post: usize,
    pub stride: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage3AParams {
    pub split_block: usize,
    pub b_s3a_q8: i32,
    pub w_s3a_q8: Vec<i16>,
}

impl Stage3AParams {
    pub const fn trailer_bytes(d_model: usize) -> usize {
        8 + 2 * d_model
    }

    pub fn validate(&self, num_blocks: usize, d_model: usize) -> Result<(), String> {
        if self.split_block == 0 || self.split_block >= num_blocks {
            return Err(format!(
                "Stage 3A requires 1 <= split_block < num_blocks ({num_blocks}), got {}",
                self.split_block
            ));
        }
        if self.w_s3a_q8.len() != d_model {
            return Err(format!(
                "Stage 3A w_s3a_q8 len {} != d_model {d_model}",
                self.w_s3a_q8.len()
            ));
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::trailer_bytes(self.w_s3a_q8.len()));
        out.extend_from_slice(&(self.split_block as u32).to_le_bytes());
        out.extend_from_slice(&self.b_s3a_q8.to_le_bytes());
        for &w in &self.w_s3a_q8 {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8], num_blocks: usize, d_model: usize) -> Result<Self, String> {
        let need = Self::trailer_bytes(d_model);
        if bytes.len() != need {
            return Err(format!(
                "Stage 3A trailer len {} != expected {need}",
                bytes.len()
            ));
        }
        let split_block = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let b_s3a_q8 = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let w_s3a_q8 = bytes[8..]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        let params = Self {
            split_block,
            b_s3a_q8,
            w_s3a_q8,
        };
        params.validate(num_blocks, d_model)?;
        Ok(params)
    }
}

/// Serialized Stage 3B (`R4-on-R4`) parameters stored in UORL v10 checkpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage3BParams {
    pub n_low: usize,
    pub n_up: usize,
    pub n_post: usize,
    pub stride: usize,
    pub w_up_inj_q10: Vec<i16>,
}

impl Stage3BParams {
    pub fn validate(&self, num_blocks: usize, d_model: usize) -> Result<(), String> {
        if self.n_low + self.n_up + self.n_post != num_blocks {
            return Err(format!(
                "Stage 3B block sum {}+{}+{} != num_blocks {}",
                self.n_low, self.n_up, self.n_post, num_blocks
            ));
        }
        if self.n_up == 0 {
            return Err("Stage 3B requires n_up >= 1".into());
        }
        if self.stride < 2 {
            return Err(format!("Stage 3B requires stride >= 2, got {}", self.stride));
        }
        if self.w_up_inj_q10.len() != d_model {
            return Err(format!(
                "Stage 3B w_up_inj_q10 len {} != d_model {}",
                self.w_up_inj_q10.len(),
                d_model
            ));
        }
        Ok(())
    }
}

/// Average active blocks per token for Stage 3A.
#[inline]
pub fn effective_active_blocks_3a(nb: usize, split_block: usize, frac: f32) -> f64 {
    let deep = nb.saturating_sub(split_block) as f64;
    (split_block as f64) + (frac.clamp(0.0, 1.0) as f64) * deep
}

/// Average active blocks per token for Stage 3B (`n_low + n_up / stride + n_post`).
#[inline]
pub fn effective_active_blocks_3b(n_low: usize, n_up: usize, n_post: usize, stride: usize) -> f64 {
    let s = stride.max(1) as f64;
    (n_low as f64) + (n_up as f64) / s + (n_post as f64)
}

/// Deterministic Stage 3A gate weight init (`±16` in Q8, i.e. `±0.0625`).
pub fn init_stage3a_w_q8(d: usize) -> Vec<i16> {
    (0..d)
        .map(|i| {
            let x = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x517C_C1B7_2722_0A95);
            if ((x >> 63) & 1) == 0 { 16 } else { -16 }
        })
        .collect()
}

/// Causal per-token Stage 3A score & gate (`h_norm`, `rms`, `z`, `active`, `g_q8`).
/// Matches CUDA `stage3a_gate_score_kernel` bit for bit on the forward integer path.
pub fn stage3a_gate_score_cpu(
    carriers_row: &[i32],
    w_s3a_q8: &[i16],
    b_s3a_q8: i32,
) -> (i32, bool, u16, f32, Vec<i16>) {
    let d = carriers_row.len();
    assert_eq!(w_s3a_q8.len(), d);
    let denom = d.max(1) as i64;
    let mut sum: i64 = 0;
    for &v in carriers_row {
        sum += v as i64;
    }
    let mean = sum / denom;
    let mut sum_sq: i64 = 0;
    for &v in carriers_row {
        let xc = (v as i64) - mean;
        sum_sq += xc * xc;
    }
    let mean_sq = (sum_sq / denom) + 64;
    let rms_i = isqrt_u64(mean_sq as u64).max(1) as i64;
    let inv_rms_q24 = (256i64 << 16) / rms_i;

    let mut h_norm = vec![0i16; d];
    let mut acc: i64 = 0;
    for i in 0..d {
        let xc = (carriers_row[i] as i64) - mean;
        let xn = ((xc * inv_rms_q24) >> 16).clamp(-2048, 2047) as i16;
        h_norm[i] = xn;
        acc += (xn as i64) * (w_s3a_q8[i] as i64);
    }
    let z = ((acc >> 11) + (b_s3a_q8 as i64)).clamp(-4096, 4096) as i32;
    let active = z > 0;
    let g_q8 = if active {
        beta_gate_q8_v11e(z) as u16
    } else {
        0u16
    };
    (z, active, g_q8, rms_i as f32, h_norm)
}

/// Deterministic causal splitmix64 coin flip for `S3A-Rand` control.
#[inline]
pub fn stage3a_random_active_cpu(seed: u64, tok_idx: usize, p_target_bps: u32) -> (i32, bool, u16) {
    let mut h = seed ^ (tok_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    let active = (h % 10_000) < (p_target_bps as u64);
    if active {
        (4096, true, 256)
    } else {
        (-4096, false, 0)
    }
}

/// Forward blend of a single token: `clamp(pre + ((sub - pre) * g_q8 + 128) >> 8, -32767, 32767)`.
pub fn stage3a_scatter_blend_fwd_tok_cpu(
    pre_car: &[i32],
    sub_car: &[i32],
    g_q8: u16,
    out_car: &mut [i32],
) {
    let d = pre_car.len();
    assert_eq!(sub_car.len(), d);
    assert_eq!(out_car.len(), d);
    let g = g_q8 as i64;
    for i in 0..d {
        let pre = pre_car[i] as i64;
        let delta = (sub_car[i] as i64) - pre;
        let blended = pre + ((delta * g + 128) >> 8);
        out_car[i] = blended.clamp(-32767, 32767) as i32;
    }
}

/// Exact analytical backward through one token's Stage 3A gated residual blend.
/// Returns `(d_sub_car, d_pre_car_updated, grad_w_s3a_contrib)`.
#[allow(clippy::too_many_arguments)]
pub fn stage3a_scatter_blend_bwd_tok_cpu(
    pre_car: &[i32],
    sub_car: &[i32],
    d_out: &[f32],
    z: i32,
    g_q8: u16,
    rms_in: f32,
    h_norm: &[i16],
    w_s3a_q8: &[i16],
    random_mode: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = pre_car.len();
    let mut d_sub = vec![0.0f32; d];
    let mut d_pre = vec![0.0f32; d];
    let mut grad_w = vec![0.0f32; d];

    let g = g_q8 as i64;
    let g_f = (g_q8 as f32) / 256.0f32;
    let mut dot_delta = 0.0f32;
    for i in 0..d {
        let pre = pre_car[i] as i64;
        let delta = (sub_car[i] as i64) - pre;
        let raw = pre + ((delta * g + 128) >> 8);
        let cm = if raw < -32767 || raw > 32767 { 0.0f32 } else { 1.0f32 };
        let dc_eff = d_out[i] * cm;
        d_sub[i] = dc_eff * g_f;
        d_pre[i] = dc_eff * (1.0f32 - g_f);
        dot_delta += dc_eff * ((delta as f32) / 256.0f32);
    }

    if !random_mode && g_q8 > 0 {
        let den = 128.0f32 + (z.abs() as f32);
        let r = 128.0f32 / den;
        let dbeta_dz = 1.5f32 * r * r * r / den;
        let dz = dot_delta * dbeta_dz;

        let mut mean_dh = 0.0f32;
        let mut dot_y_dh = 0.0f32;
        for i in 0..d {
            grad_w[i] = dz * ((h_norm[i] as f32) / 8.0f32);
            let dh = dz * ((w_s3a_q8[i] as f32) / 8.0f32);
            let y = (h_norm[i] as f32) / 256.0f32;
            mean_dh += dh;
            dot_y_dh += dh * y;
        }
        let inv_d = 1.0f32 / (d.max(1) as f32);
        mean_dh *= inv_d;
        dot_y_dh *= inv_d;
        let scale = (256.0f32 / rms_in.max(1.0f32)).clamp(0.0625f32, 16.0f32);
        for i in 0..d {
            let dh = dz * ((w_s3a_q8[i] as f32) / 8.0f32);
            let y = (h_norm[i] as f32) / 256.0f32;
            d_pre[i] += ((dh - mean_dh) - dot_y_dh * y) * scale;
        }
    }

    (d_sub, d_pre, grad_w)
}

/// Stage 3B forward chunk pooling: `round-half-away-from-zero` integer average over `stride` tokens.
pub fn stage3b_chunk_pool_fwd_cpu(
    carriers: &[i32],
    b_size: usize,
    t_len: usize,
    stride: usize,
    d: usize,
) -> Vec<i32> {
    assert_eq!(t_len % stride, 0);
    let t_up = t_len / stride;
    let mut up = vec![0i32; b_size * t_up * d];
    let half = (stride as i64) / 2;
    let s_i = stride as i64;
    for b in 0..b_size {
        for c in 0..t_up {
            for i in 0..d {
                let mut sum: i64 = 0;
                for j in 0..stride {
                    let t = c * stride + j;
                    sum += carriers[(b * t_len + t) * d + i] as i64;
                }
                let q = if sum >= 0 {
                    (sum + half) / s_i
                } else {
                    (sum - half) / s_i
                };
                up[(b * t_up + c) * d + i] = q.clamp(-32767, 32767) as i32;
            }
        }
    }
    up
}

/// Stage 3B strictly causal chunk injection: token `t` in chunk `c` reads `u_out[b, c - 1]` (or 0 if `c == 0`).
pub fn stage3b_chunk_inject_fwd_cpu(
    lower_car: &[i32],
    up_car: &[i32],
    w_up_inj_q10: &[i16],
    b_size: usize,
    t_len: usize,
    stride: usize,
    d: usize,
) -> Vec<i32> {
    let t_up = t_len / stride;
    let mut out = vec![0i32; b_size * t_len * d];
    for b in 0..b_size {
        for t in 0..t_len {
            let c = t / stride;
            let tok = b * t_len + t;
            if c == 0 {
                out[tok * d..(tok + 1) * d].copy_from_slice(&lower_car[tok * d..(tok + 1) * d]);
            } else {
                let u_off = (b * t_up + (c - 1)) * d;
                for i in 0..d {
                    let inj = ((up_car[u_off + i] as i64) * (w_up_inj_q10[i] as i64)) >> 10;
                    out[tok * d + i] =
                        ((lower_car[tok * d + i] as i64) + inj).clamp(-32767, 32767) as i32;
                }
            }
        }
    }
    out
}

/// Stage 3B backward through causal chunk injection. Returns `(lower_dc, up_dc, grad_w_up_inj)`.
pub fn stage3b_chunk_inject_bwd_cpu(
    lower_car: &[i32],
    up_car: &[i32],
    w_up_inj_q10: &[i16],
    d_out: &[f32],
    b_size: usize,
    t_len: usize,
    stride: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let t_up = t_len / stride;
    let mut lower_dc = vec![0.0f32; b_size * t_len * d];
    let mut up_dc = vec![0.0f32; b_size * t_up * d];
    let mut grad_w = vec![0.0f32; d];

    for b in 0..b_size {
        // Chunk 0 receives no injection.
        for j in 0..stride {
            let tok = b * t_len + j;
            lower_dc[tok * d..(tok + 1) * d].copy_from_slice(&d_out[tok * d..(tok + 1) * d]);
        }
        for c_prev in 0..(t_up.saturating_sub(1)) {
            let c = c_prev + 1;
            let u_off = (b * t_up + c_prev) * d;
            for i in 0..d {
                let u_val = up_car[u_off + i] as i64;
                let inj = (u_val * (w_up_inj_q10[i] as i64)) >> 10;
                let mut sum_dc = 0.0f32;
                for j in 0..stride {
                    let tok = b * t_len + c * stride + j;
                    let raw = (lower_car[tok * d + i] as i64) + inj;
                    let cm = if raw < -32767 || raw > 32767 { 0.0f32 } else { 1.0f32 };
                    let dc_eff = d_out[tok * d + i] * cm;
                    lower_dc[tok * d + i] = dc_eff;
                    sum_dc += dc_eff;
                }
                up_dc[u_off + i] = sum_dc * ((w_up_inj_q10[i] as f32) / 1024.0f32);
                grad_w[i] += sum_dc * ((up_car[u_off + i] as f32) / 256.0f32);
            }
        }
    }
    (lower_dc, up_dc, grad_w)
}

/// Stage 3B backward through mean chunk pooling.
pub fn stage3b_chunk_pool_bwd_cpu(
    lower_dc: &[f32],
    up_dc: &[f32],
    b_size: usize,
    t_len: usize,
    stride: usize,
    d: usize,
) -> Vec<f32> {
    let t_up = t_len / stride;
    let inv_s = 1.0f32 / (stride as f32);
    let mut out = vec![0.0f32; b_size * t_len * d];
    for b in 0..b_size {
        for t in 0..t_len {
            let c = t / stride;
            let tok = b * t_len + t;
            let u_off = (b * t_up + c) * d;
            for i in 0..d {
                out[tok * d + i] = lower_dc[tok * d + i] + up_dc[u_off + i] * inv_s;
            }
        }
    }
    out
}

// ============================================================================
// Stage 3B Cl(0,6) 64-Frame Multi-Tier Upper-R4 Gauge Equivariance
// ============================================================================

/// Number of `Cl+(0,6)` gauge frames (reuses locked `Cl06Group` table from `v9.rs` / `tilebank.rs`).
pub const STAGE3B_CL06_FRAMES: usize = UOR_ADDR_CL06_SYMS;

/// Number of leading channels fed into the compact `64 × 16` `Cl(0,6)` frame router.
pub const STAGE3B_CL06_DIM: usize = 16;

/// Total serialized byte footprint of `Stage3BCl06FrameSelector` (`64 × 16 = 1,024 B`).
pub const STAGE3B_CL06_BYTES: usize = STAGE3B_CL06_FRAMES * STAGE3B_CL06_DIM;

/// Pure-integer forward `Cl+(0,6)` signed-permutation action applied independently to every
/// 8-channel `E8` slice (`d % 8 == 0`). Zero multiplications, exact L2 norm preservation.
///
/// Matches `tilebank::apply_tile_cl06_forward` element-for-element on each 8-channel row:
/// `out[off + c] = sign[sym][c] * x[off + perm[sym][c]]`.
pub fn apply_cl06_vec_fwd_i32(x: &[i32], sym: u8, out: &mut [i32]) {
    assert_eq!(x.len(), out.len(), "Cl(0,6) fwd len mismatch");
    assert_eq!(x.len() % 8, 0, "Cl(0,6) fwd requires d % 8 == 0");
    assert!(
        (sym as usize) < STAGE3B_CL06_FRAMES,
        "Cl(0,6) frame index {sym} >= {STAGE3B_CL06_FRAMES}"
    );
    let grp = Cl06Group::get();
    let p = &grp.perm[sym as usize];
    let s = &grp.sign[sym as usize];
    let slices = x.len() / 8;
    for sl in 0..slices {
        let off = sl * 8;
        for c in 0..8 {
            let v = x[off + p[c] as usize];
            out[off + c] = if s[c] >= 0 { v } else { -v };
        }
    }
}

/// Pure-integer inverse `Cl+(0,6)` signed-permutation action via `Cl06Group::get().inverse[sym]`.
/// Exact roundtrip: `inv(fwd(x, f), f) == x` and `fwd(inv(x, f), f) == x` for all `f ∈ 0..64`.
pub fn apply_cl06_vec_inv_i32(x: &[i32], sym: u8, out: &mut [i32]) {
    assert!(
        (sym as usize) < STAGE3B_CL06_FRAMES,
        "Cl(0,6) frame index {sym} >= {STAGE3B_CL06_FRAMES}"
    );
    let inv_sym = Cl06Group::get().inverse[sym as usize];
    apply_cl06_vec_fwd_i32(x, inv_sym, out);
}

/// Float-space forward `Cl+(0,6)` signed-permutation action for differentiable STE checks.
pub fn apply_cl06_vec_fwd_f64(x: &[f64], sym: u8, out: &mut [f64]) {
    assert_eq!(x.len(), out.len(), "Cl(0,6) fwd_f64 len mismatch");
    assert_eq!(x.len() % 8, 0, "Cl(0,6) fwd_f64 requires d % 8 == 0");
    assert!(
        (sym as usize) < STAGE3B_CL06_FRAMES,
        "Cl(0,6) frame index {sym} >= {STAGE3B_CL06_FRAMES}"
    );
    let grp = Cl06Group::get();
    let p = &grp.perm[sym as usize];
    let s = &grp.sign[sym as usize];
    let slices = x.len() / 8;
    for sl in 0..slices {
        let off = sl * 8;
        for c in 0..8 {
            out[off + c] = (s[c] as f64) * x[off + p[c] as usize];
        }
    }
}

/// Equal-byte null control for `Stage3BCl06FrameSelector`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage3BCl06NullMode {
    /// Active learned `64 × 16` router selecting `f ∈ 0..64`.
    None,
    /// Equal-byte null control: keeps identical `1,024 B` weights but always selects identity frame `0`.
    FixedIdentity,
}

/// Output of the straight-through `Stage3BCl06FrameSelector` forward pass.
#[derive(Clone, Debug)]
pub struct Stage3BCl06Forward {
    pub frame: u8,
    pub logits: [f64; STAGE3B_CL06_FRAMES],
    pub probs: [f64; STAGE3B_CL06_FRAMES],
}

/// Compact `64 × 16` (`1,024 B`) integer router selecting one of the `64` `Cl+(0,6)` gauge frames
/// for each Upper-R4 chunk (`zero` extra Upper-R4 weight bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage3BCl06FrameSelector {
    /// Row-major `[64][16]` Q8 signed weights (`i8`).
    pub w_frame_q8: [i8; STAGE3B_CL06_BYTES],
}

impl Stage3BCl06FrameSelector {
    /// Function-preserving zero init: all logits tie at `0`, so frame `0` (identity) is selected.
    #[inline]
    pub const fn zeros() -> Self {
        Self {
            w_frame_q8: [0i8; STAGE3B_CL06_BYTES],
        }
    }

    pub fn to_bytes(&self) -> [u8; STAGE3B_CL06_BYTES] {
        let mut out = [0u8; STAGE3B_CL06_BYTES];
        for i in 0..STAGE3B_CL06_BYTES {
            out[i] = self.w_frame_q8[i] as u8;
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != STAGE3B_CL06_BYTES {
            return Err(format!(
                "Stage3BCl06FrameSelector len {} != expected {STAGE3B_CL06_BYTES}",
                bytes.len()
            ));
        }
        let mut w_frame_q8 = [0i8; STAGE3B_CL06_BYTES];
        for i in 0..STAGE3B_CL06_BYTES {
            w_frame_q8[i] = bytes[i] as i8;
        }
        Ok(Self { w_frame_q8 })
    }

    /// Exact pure-integer argmax dot product over the first `16` channels of `x_chunk`.
    /// Strict `>` tie-breaking guarantees `zeros()` always selects identity frame `0`.
    pub fn select_cl06_frame_exact(&self, x_chunk: &[i32]) -> u8 {
        assert!(
            x_chunk.len() >= STAGE3B_CL06_DIM,
            "x_chunk len {} < {STAGE3B_CL06_DIM}",
            x_chunk.len()
        );
        let mut best_f = 0u8;
        let mut best_dot = i64::MIN;
        for f in 0..STAGE3B_CL06_FRAMES {
            let base = f * STAGE3B_CL06_DIM;
            let mut acc: i64 = 0;
            for i in 0..STAGE3B_CL06_DIM {
                acc += (self.w_frame_q8[base + i] as i64) * (x_chunk[i] as i64);
            }
            if acc > best_dot {
                best_dot = acc;
                best_f = f as u8;
            }
        }
        best_f
    }

    /// Frame selection respecting the equal-byte `FixedIdentity` null control.
    #[inline]
    pub fn select_cl06_frame_with_null(
        &self,
        x_chunk: &[i32],
        null_mode: Stage3BCl06NullMode,
    ) -> u8 {
        match null_mode {
            Stage3BCl06NullMode::None => self.select_cl06_frame_exact(x_chunk),
            Stage3BCl06NullMode::FixedIdentity => 0,
        }
    }

    /// Straight-through forward pass: exact integer hard frame + smooth softmax probabilities
    /// over `inv_temp * (W_q8 / 256) · (x_chunk / 256)`.
    pub fn forward_ste(
        &self,
        x_chunk: &[i32],
        inv_temp: f64,
        null_mode: Stage3BCl06NullMode,
    ) -> Stage3BCl06Forward {
        assert!(
            x_chunk.len() >= STAGE3B_CL06_DIM,
            "x_chunk len {} < {STAGE3B_CL06_DIM}",
            x_chunk.len()
        );
        let mut w_f64 = [0.0f64; STAGE3B_CL06_BYTES];
        for i in 0..STAGE3B_CL06_BYTES {
            w_f64[i] = (self.w_frame_q8[i] as f64) / 256.0;
        }
        let mut x_f64 = [0.0f64; STAGE3B_CL06_DIM];
        for i in 0..STAGE3B_CL06_DIM {
            x_f64[i] = (x_chunk[i] as f64) / 256.0;
        }
        let mut out = Self::forward_ste_f64(&w_f64, &x_f64, inv_temp, null_mode);
        out.frame = self.select_cl06_frame_with_null(x_chunk, null_mode);
        out
    }

    /// Differentiable `f64` straight-through softmax/argmax forward pass for training & FD checks.
    pub fn forward_ste_f64(
        w_f64: &[f64; STAGE3B_CL06_BYTES],
        x_f64: &[f64; STAGE3B_CL06_DIM],
        inv_temp: f64,
        null_mode: Stage3BCl06NullMode,
    ) -> Stage3BCl06Forward {
        if null_mode == Stage3BCl06NullMode::FixedIdentity {
            let mut probs = [0.0f64; STAGE3B_CL06_FRAMES];
            probs[0] = 1.0;
            return Stage3BCl06Forward {
                frame: 0,
                logits: [0.0f64; STAGE3B_CL06_FRAMES],
                probs,
            };
        }
        let mut logits = [0.0f64; STAGE3B_CL06_FRAMES];
        let mut max_l = f64::NEG_INFINITY;
        let mut best_f = 0u8;
        let mut best_dot = f64::NEG_INFINITY;
        for f in 0..STAGE3B_CL06_FRAMES {
            let base = f * STAGE3B_CL06_DIM;
            let mut dot = 0.0f64;
            for i in 0..STAGE3B_CL06_DIM {
                dot += w_f64[base + i] * x_f64[i];
            }
            if dot > best_dot {
                best_dot = dot;
                best_f = f as u8;
            }
            let l = inv_temp * dot;
            logits[f] = l;
            if l > max_l {
                max_l = l;
            }
        }
        let mut probs = [0.0f64; STAGE3B_CL06_FRAMES];
        let mut sum_e = 0.0f64;
        for f in 0..STAGE3B_CL06_FRAMES {
            let e = (logits[f] - max_l).exp();
            probs[f] = e;
            sum_e += e;
        }
        let inv_s = 1.0 / sum_e.max(1e-30);
        for p in &mut probs {
            *p *= inv_s;
        }
        Stage3BCl06Forward {
            frame: best_f,
            logits,
            probs,
        }
    }

    /// Analytical backward through the straight-through softmax router probabilities.
    /// Given `d_probs[f] = ∂L / ∂p_f` (e.g. `⟨d_y, T_f(x)⟩` in STE), returns `(d_w, d_x)`.
    pub fn backward_ste_f64(
        w_f64: &[f64; STAGE3B_CL06_BYTES],
        x_f64: &[f64; STAGE3B_CL06_DIM],
        probs: &[f64; STAGE3B_CL06_FRAMES],
        d_probs: &[f64; STAGE3B_CL06_FRAMES],
        inv_temp: f64,
        null_mode: Stage3BCl06NullMode,
    ) -> ([f64; STAGE3B_CL06_BYTES], [f64; STAGE3B_CL06_DIM]) {
        let mut d_w = [0.0f64; STAGE3B_CL06_BYTES];
        let mut d_x = [0.0f64; STAGE3B_CL06_DIM];
        if null_mode == Stage3BCl06NullMode::FixedIdentity {
            return (d_w, d_x);
        }
        let mut dot_pd = 0.0f64;
        for f in 0..STAGE3B_CL06_FRAMES {
            dot_pd += probs[f] * d_probs[f];
        }
        for f in 0..STAGE3B_CL06_FRAMES {
            let d_logit = inv_temp * probs[f] * (d_probs[f] - dot_pd);
            let base = f * STAGE3B_CL06_DIM;
            for i in 0..STAGE3B_CL06_DIM {
                d_w[base + i] = d_logit * x_f64[i];
                d_x[i] += d_logit * w_f64[base + i];
            }
        }
        (d_w, d_x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stage3_flop_accounting() {
        assert!((effective_active_blocks_3a(12, 6, 1.0 / 3.0) - 8.0).abs() < 1e-6);
        assert!((effective_active_blocks_3b(3, 6, 3, 4) - 7.5).abs() < 1e-9);
        assert!((effective_active_blocks_3b(4, 4, 4, 8) - 8.5).abs() < 1e-9);
        assert!(effective_active_blocks_3b(3, 6, 3, 4) < 8.0);
        assert!(effective_active_blocks_3b(4, 4, 4, 8) < 9.0);
    }

    #[test]
    fn test_stage3a_strict_causality() {
        let b = 2usize;
        let t_len = 16usize;
        let d = 64usize;
        let w = init_stage3a_w_q8(d);
        let b_q8 = 12i32;

        let mut car_a = vec![0i32; b * t_len * d];
        for (idx, v) in car_a.iter_mut().enumerate() {
            *v = (((idx as i32 * 73 + 19) % 1024) - 512) * 3;
        }
        let mut car_b = car_a.clone();

        // Corrupt ALL tokens strictly after t_obs = 7 in both batch rows.
        let t_obs = 7usize;
        for bi in 0..b {
            for t in (t_obs + 1)..t_len {
                for i in 0..d {
                    let off = (bi * t_len + t) * d + i;
                    car_b[off] = -car_b[off] + 999;
                }
            }
        }

        // Verify per-token score, active decision, g_q8, compacted prefix, and blended output
        // at all t <= t_obs have ZERO diff when future tokens t > t_obs change.
        for bi in 0..b {
            let mut active_a = Vec::new();
            let mut active_b = Vec::new();
            for t in 0..t_len {
                let ra = &car_a[(bi * t_len + t) * d..(bi * t_len + t + 1) * d];
                let rb = &car_b[(bi * t_len + t) * d..(bi * t_len + t + 1) * d];
                let (za, aa, ga, _, ha) = stage3a_gate_score_cpu(ra, &w, b_q8);
                let (zb, ab, gb, _, hb) = stage3a_gate_score_cpu(rb, &w, b_q8);
                if t <= t_obs {
                    assert_eq!(za, zb, "z leaked future token at b={bi}, t={t}");
                    assert_eq!(aa, ab, "active leaked future token at b={bi}, t={t}");
                    assert_eq!(ga, gb, "g_q8 leaked future token at b={bi}, t={t}");
                    assert_eq!(ha, hb);
                    if aa {
                        active_a.push(t);
                    }
                    if ab {
                        active_b.push(t);
                    }
                }
            }
            assert_eq!(active_a, active_b, "compacted prefix leaked future token at b={bi}");
        }
    }

    #[test]
    fn test_stage3b_strict_causality() {
        let b = 2usize;
        let t_len = 16usize;
        let stride = 4usize;
        let d = 32usize;
        let w_up_inj = vec![256i16; d];

        let mut low_a = vec![0i32; b * t_len * d];
        for (idx, v) in low_a.iter_mut().enumerate() {
            *v = ((idx as i32 * 59 + 11) % 800) - 400;
        }
        let mut low_b = low_a.clone();

        // Corrupt chunk 2 and chunk 3 (t >= 8), leaving chunks 0..2 (t < 8) untouched.
        for bi in 0..b {
            for t in 8..t_len {
                for i in 0..d {
                    let off = (bi * t_len + t) * d + i;
                    low_b[off] = 15_000 - low_b[off];
                }
            }
        }

        // Simulate a causal Upper R4 transform over pooled chunks: y[c] depends only on u_in[0..=c].
        let causal_upper = |u_in: &[i32]| -> Vec<i32> {
            let t_up = t_len / stride;
            let mut u_out = vec![0i32; b * t_up * d];
            for bi in 0..b {
                for i in 0..d {
                    let mut state = 0i32;
                    for c in 0..t_up {
                        state = (state * 3) / 4 + u_in[(bi * t_up + c) * d + i];
                        u_out[(bi * t_up + c) * d + i] = state;
                    }
                }
            }
            u_out
        };

        let u_in_a = stage3b_chunk_pool_fwd_cpu(&low_a, b, t_len, stride, d);
        let u_in_b = stage3b_chunk_pool_fwd_cpu(&low_b, b, t_len, stride, d);
        let u_out_a = causal_upper(&u_in_a);
        let u_out_b = causal_upper(&u_in_b);
        let mid_a = stage3b_chunk_inject_fwd_cpu(&low_a, &u_out_a, &w_up_inj, b, t_len, stride, d);
        let mid_b = stage3b_chunk_inject_fwd_cpu(&low_b, &u_out_b, &w_up_inj, b, t_len, stride, d);

        // Even tokens inside chunk 1 (t in 4..8) only read chunk 0; tokens in chunk 0 read nothing;
        // furthermore chunk 1 itself (c=1) depends only on t < 8!
        for bi in 0..b {
            for t in 0..8 {
                let s = (bi * t_len + t) * d;
                assert_eq!(mid_a[s..s + d], mid_b[s..s + d], "Stage 3B leaked future chunk at b={bi}, t={t}");
            }
        }

        // Now corrupt ONLY chunk 1 (t in 4..8) and check tokens inside chunk 1 (t in 4..8) STILL don't see
        // chunk 1's own upper summary! Chunk 1's upper summary arrives ONLY at chunk 2 (t >= 8).
        let mut low_c = low_a.clone();
        for bi in 0..b {
            for t in 4..8 {
                for i in 0..d {
                    let off = (bi * t_len + t) * d + i;
                    low_c[off] = -20_000;
                }
            }
        }
        // Check that u_out[c=0] is completely unchanged (and chunk 1's upper injection equals mid_a on chunk 0, and u_out[0] didn't change).
        let u_in_c = stage3b_chunk_pool_fwd_cpu(&low_c, b, t_len, stride, d);
        let u_out_c = causal_upper(&u_in_c);
        for bi in 0..b {
            let off0 = (bi * (t_len / stride)) * d;
            assert_eq!(u_out_a[off0..off0 + d], u_out_c[off0..off0 + d], "c=0 leaked chunk 1");
            // Even more: at t = 4 (first token of chunk 1), modifying t = 7 (last token of chunk 1)
            // cannot change mid[t=4]!
            let mut low_d = low_a.clone();
            for i in 0..d {
                low_d[(bi * t_len + 7) * d + i] = 12_345;
            }
            let u_in_d = stage3b_chunk_pool_fwd_cpu(&low_d, b, t_len, stride, d);
            let u_out_d = causal_upper(&u_in_d);
            let mid_d = stage3b_chunk_inject_fwd_cpu(&low_d, &u_out_d, &w_up_inj, b, t_len, stride, d);
            let s4 = (bi * t_len + 4) * d;
            assert_eq!(mid_a[s4..s4 + d], mid_d[s4..s4 + d], "intra-chunk future token t=7 leaked to t=4!");
        }
    }

    #[test]
    fn test_stage3a_and_3b_analytical_gradients_match_fd() {
        // Stage 3A float-proxy FD check on scatter-blend wrt sub_car, pre_car, and z/w_s3a
        let d = 64usize;
        let w_q8: Vec<i16> = (0..d).map(|i| if i % 2 == 0 { 64 } else { -48 }).collect();
        let pre: Vec<i32> = (0..d).map(|i| ((i as i32 * 97) % 1400) - 700).collect();
        let sub: Vec<i32> = (0..d).map(|i| ((i as i32 * 131) % 1400) - 600).collect();
        let d_out: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
        let (z, active, g_q8, rms_in, h_norm) = stage3a_gate_score_cpu(&pre, &w_q8, 40);
        assert!(active);
        let (d_sub, d_pre, grad_w) = stage3a_scatter_blend_bwd_tok_cpu(
            &pre, &sub, &d_out, z, g_q8, rms_in, &h_norm, &w_q8, false,
        );
        // Check d_sub and grad_w via smooth float proxy
        let beta_f = |zf: f32| -> f32 {
            let den = 128.0 + zf.abs();
            let t = 0.5 * (128.0f32 / den).powi(3);
            if zf >= 0.0 { 1.0 - t } else { t }
        };
        let eval_loss = |pre_f: &[f32], sub_f: &[f32], w_f: &[f32]| -> f32 {
            let mean = pre_f.iter().sum::<f32>() / (d as f32);
            let sum_sq = pre_f.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>();
            let rms_f = (sum_sq / (d as f32) + (64.0 / 65536.0)).sqrt();
            let mut zf = 40.0f32;
            for i in 0..d {
                let hf = (pre_f[i] - mean) / rms_f; // unit RMS
                // z = sum (256 * hf) * (256 * wf) / 2048 = 32 * sum hf * wf
                zf += 32.0 * hf * w_f[i];
            }
            let gf = beta_f(zf);
            let mut loss = 0.0f32;
            for i in 0..d {
                let out = pre_f[i] + gf * (sub_f[i] - pre_f[i]);
                loss += out * d_out[i];
            }
            loss
        };
        let pre_f: Vec<f32> = pre.iter().map(|&x| x as f32 / 256.0).collect();
        let sub_f: Vec<f32> = sub.iter().map(|&x| x as f32 / 256.0).collect();
        let w_f: Vec<f32> = w_q8.iter().map(|&x| x as f32 / 256.0).collect();
        let eps = 1e-3f32;
        for i in 0..8 {
            let mut s_p = sub_f.clone();
            let mut s_m = sub_f.clone();
            s_p[i] += eps;
            s_m[i] -= eps;
            let fd_s = (eval_loss(&pre_f, &s_p, &w_f) - eval_loss(&pre_f, &s_m, &w_f)) / (2.0 * eps);
            assert!((fd_s - d_sub[i]).abs() < 5e-3, "d_sub[{i}]: fd={fd_s} got={}", d_sub[i]);

            let mut w_p = w_f.clone();
            let mut w_m = w_f.clone();
            w_p[i] += eps;
            w_m[i] -= eps;
            let fd_w = (eval_loss(&pre_f, &sub_f, &w_p) - eval_loss(&pre_f, &sub_f, &w_m)) / (2.0 * eps);
            assert!((fd_w - grad_w[i]).abs() < 0.035, "grad_w[{i}] quantized: fd={fd_w} got={}", grad_w[i]);

            let mut p_p = pre_f.clone();
            let mut p_m = pre_f.clone();
            p_p[i] += eps;
            p_m[i] -= eps;
            let fd_p = (eval_loss(&p_p, &sub_f, &w_f) - eval_loss(&p_m, &sub_f, &w_f)) / (2.0 * eps);
            assert!((fd_p - d_pre[i]).abs() < 0.035, "d_pre[{i}] quantized: fd={fd_p} got={}", d_pre[i]);
        }
        // Also verify exact unquantized float formula matches central FD to < 1e-3:
        let mean_p = pre_f.iter().sum::<f32>() / (d as f32);
        let rms_exact = (pre_f.iter().map(|&x| (x - mean_p) * (x - mean_p)).sum::<f32>() / (d as f32) + (64.0 / 65536.0)).sqrt();
        let hf_exact: Vec<f32> = pre_f.iter().map(|&x| (x - mean_p) / rms_exact).collect();
        let z_exact: f32 = 40.0 + 32.0 * hf_exact.iter().zip(w_f.iter()).map(|(h, w)| h * w).sum::<f32>();
        let den_ex = 128.0 + z_exact.abs();
        let r_ex = 128.0 / den_ex;
        let db_ex = 1.5 * r_ex * r_ex * r_ex / den_ex;
        let dot_d: f32 = d_out.iter().zip(sub_f.iter().zip(pre_f.iter())).map(|(g, (s, p))| g * (s - p)).sum();
        let dz_ex = dot_d * db_ex;
        for i in 0..8 {
            let mut w_p = w_f.clone();
            let mut w_m = w_f.clone();
            w_p[i] += eps;
            w_m[i] -= eps;
            let fd_w = (eval_loss(&pre_f, &sub_f, &w_p) - eval_loss(&pre_f, &sub_f, &w_m)) / (2.0 * eps);
            let gw_exact = dz_ex * 32.0 * hf_exact[i];
            assert!((fd_w - gw_exact).abs() < 1e-3, "grad_w[{i}] float-exact: fd={fd_w} exact={gw_exact}");
        }

        // Stage 3B pool + inject FD check
        let (b, t_len, stride, d3b) = (1usize, 8usize, 4usize, 16usize);
        let low: Vec<i32> = (0..b * t_len * d3b).map(|i| ((i as i32 * 43) % 600) - 300).collect();
        let w_inj_q10: Vec<i16> = (0..d3b).map(|i| 200 + (i as i16) * 8).collect();
        let u_in = stage3b_chunk_pool_fwd_cpu(&low, b, t_len, stride, d3b);
        let u_out: Vec<i32> = u_in.iter().map(|&x| x * 2 + 17).collect(); // identity-scaled dummy upper
        let d_mid: Vec<f32> = (0..b * t_len * d3b).map(|i| ((i as f32 * 0.21).cos()) * 0.3).collect();
        let (l_dc, u_dc, gw_inj) = stage3b_chunk_inject_bwd_cpu(&low, &u_out, &w_inj_q10, &d_mid, b, t_len, stride, d3b);
        let p_dc = stage3b_chunk_pool_bwd_cpu(&l_dc, &u_dc, b, t_len, stride, d3b);
        let w_inj_f: Vec<f32> = w_inj_q10.iter().map(|&x| x as f32 / 1024.0).collect();
        let eval_3b = |lf: &[f32], uf: &[f32], wf: &[f32]| -> f32 {
            let mut loss = 0.0f32;
            for t in 0..t_len {
                let c = t / stride;
                for i in 0..d3b {
                    let v = if c == 0 {
                        lf[t * d3b + i]
                    } else {
                        lf[t * d3b + i] + uf[(c - 1) * d3b + i] * wf[i]
                    };
                    loss += v * d_mid[t * d3b + i];
                }
            }
            loss
        };
        let lf: Vec<f32> = low.iter().map(|&x| x as f32 / 256.0).collect();
        let uf: Vec<f32> = u_out.iter().map(|&x| x as f32 / 256.0).collect();
        for i in 0..d3b {
            let mut wp = w_inj_f.clone();
            let mut wm = w_inj_f.clone();
            wp[i] += eps;
            wm[i] -= eps;
            let fd_w = (eval_3b(&lf, &uf, &wp) - eval_3b(&lf, &uf, &wm)) / (2.0 * eps);
            assert!((fd_w - gw_inj[i]).abs() < 5e-3, "gw_inj[{i}]: fd={fd_w} got={}", gw_inj[i]);
        }
        // Pool backward: p_dc should equal l_dc + mean-pool adjoint of u_dc
        for t in 0..stride {
            for i in 0..d3b {
                let expected = l_dc[t * d3b + i] + u_dc[i] / (stride as f32);
                assert!((p_dc[t * d3b + i] - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_stage3a_params_roundtrip_and_early_exit() {
        use crate::model::{forward_step_exact, UorlV2Model, UorlV2State};
        use crate::{SpeakerPhase, TIER_1_5M};
        let mut cfg = TIER_1_5M;
        cfg.num_blocks = 4;
        cfg.vocab_size = 64;
        let mut model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0010);
        model.to_v11c(0x554F_524C_2026_0010);
        model.mem_mode = 10;
        let d = cfg.d_model;
        let w_neg = init_stage3a_w_q8(d);
        let p = Stage3AParams {
            split_block: 2,
            b_s3a_q8: -4096, // forces early exit (active = false)
            w_s3a_q8: w_neg.clone(),
        };
        let bytes = p.to_bytes();
        assert_eq!(bytes.len(), Stage3AParams::trailer_bytes(d));
        let back = Stage3AParams::from_bytes(&bytes, cfg.num_blocks, d).unwrap();
        assert_eq!(back, p);
        assert!(Stage3AParams::from_bytes(&bytes[..bytes.len() - 1], cfg.num_blocks, d).is_err());

        // Early exit: mutating deep blocks 2..4 must have ZERO effect on output.
        model.stage3a = Some(p.clone());
        let mut st_a = UorlV2State::new(&model.header);
        let out_a = forward_step_exact(&model, &mut st_a, 7, SpeakerPhase::User, false);
        let mut mutated = model.clone();
        mutated.blocks[2].w_attn_q.row_scale_q15.fill(0);
        mutated.blocks[3].w_attn_q.row_scale_q15.fill(0);
        let mut st_b = UorlV2State::new(&mutated.header);
        let out_b = forward_step_exact(&mutated, &mut st_b, 7, SpeakerPhase::User, false);
        assert_eq!(out_a.0, out_b.0);
        assert_eq!(out_a.1, out_b.1);
        assert_eq!(st_a.carrier, st_b.carrier);

        // Active path: matches explicit stage3a_scatter_blend_fwd_tok_cpu bit-for-bit.
        let mut model_on = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0010);
        model_on.to_v11c(0x554F_524C_2026_0010);
        model_on.mem_mode = 10;
        let model_ref = model_on.clone();
        let p_on = Stage3AParams {
            split_block: 2,
            b_s3a_q8: 4096, // forces active = true
            w_s3a_q8: w_neg,
        };
        model_on.stage3a = Some(p_on.clone());
        let mut st_on = UorlV2State::new(&model_on.header);
        let _ = crate::model::forward_backbone_with(
            &model_on,
            &crate::model::V8RoutedExperts(&model_on),
            &mut st_on,
            5,
            SpeakerPhase::User,
            false,
        );
        let mut st_ref = UorlV2State::new(&model_ref.header);
        for i in 0..d {
            st_ref.carrier[i] = model_ref.embed_q8[5 * d + i] as i32;
        }
        let _ = crate::model::forward_block_step_exact(&model_ref, &crate::model::V8RoutedExperts(&model_ref), 0, &mut st_ref, SpeakerPhase::User);
        let _ = crate::model::forward_block_step_exact(&model_ref, &crate::model::V8RoutedExperts(&model_ref), 1, &mut st_ref, SpeakerPhase::User);
        let pre = st_ref.carrier.clone();
        let (_z, act, g_q8, _, _) = stage3a_gate_score_cpu(&pre, &p_on.w_s3a_q8, p_on.b_s3a_q8);
        assert!(act && g_q8 > 0);
        let _ = crate::model::forward_block_step_exact(&model_ref, &crate::model::V8RoutedExperts(&model_ref), 2, &mut st_ref, SpeakerPhase::User);
        let _ = crate::model::forward_block_step_exact(&model_ref, &crate::model::V8RoutedExperts(&model_ref), 3, &mut st_ref, SpeakerPhase::User);
        let sub = st_ref.carrier.clone();
        let mut expected = vec![0i32; d];
        stage3a_scatter_blend_fwd_tok_cpu(&pre, &sub, g_q8, &mut expected);
        assert_eq!(st_on.carrier, expected);
    }

    #[test]
    fn test_stage3b_streaming_matches_batched_and_causal() {
        use crate::model::{forward_step_exact, UorlV2Model, UorlV2State};
        use crate::{SpeakerPhase, TIER_1_5M};

        let mut cfg = TIER_1_5M;
        cfg.num_blocks = 3;
        cfg.vocab_size = 256;
        let d = cfg.d_model;
        let stride = 4usize;
        let t_len = 16usize;

        let mut model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0008);
        model.to_v11c(0x554F_524C_2026_0008);
        model.mem_mode = 10;
        let w_up_inj_q10: Vec<i16> = (0..d).map(|i| 192 + ((i as i16 * 17) % 128)).collect();
        let params = Stage3BParams {
            n_low: 1,
            n_up: 1,
            n_post: 1,
            stride,
            w_up_inj_q10: w_up_inj_q10.clone(),
        };
        params.validate(cfg.num_blocks, d).unwrap();
        model.stage3b = Some(params);

        let tokens: Vec<u32> = (0..t_len).map(|t| ((t * 71 + 13) % cfg.vocab_size) as u32).collect();
        let mut st_stream = UorlV2State::new(&model.header);
        let mut stream_preds = Vec::with_capacity(t_len);
        let mut stream_carriers = Vec::with_capacity(t_len * d);
        for (t, &tok) in tokens.iter().enumerate() {
            let phase = if t & 1 == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
            let (pred, _, _) = forward_step_exact(&model, &mut st_stream, tok, phase, false);
            stream_preds.push(pred);
            stream_carriers.extend_from_slice(&st_stream.carrier);
        }

        // Strict causality: mutating future tokens (t > 6) must not alter outputs at t <= 6.
        let t_obs = 6usize;
        let mut tokens_mut = tokens.clone();
        for tok in &mut tokens_mut[t_obs + 1..] {
            *tok = (*tok + 57) % (cfg.vocab_size as u32);
        }
        let mut st_causal = UorlV2State::new(&model.header);
        for (t, &tok) in tokens_mut.iter().enumerate() {
            let phase = if t & 1 == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
            let (pred, _, _) = forward_step_exact(&model, &mut st_causal, tok, phase, false);
            if t <= t_obs {
                assert_eq!(pred, stream_preds[t], "causality violated at pred t={t}");
                assert_eq!(
                    st_causal.carrier.as_slice(),
                    &stream_carriers[t * d..(t + 1) * d],
                    "causality violated at carrier t={t}"
                );
            }
        }

        // Batched verification: run Lower block (block 0), pool, Upper block (block 1), inject, Post block (block 2).
        let mut m_low = model.clone();
        m_low.stage3b = None;
        m_low.blocks = vec![model.blocks[0].clone()];
        m_low.header.num_blocks = 1;
        let mut st_low = UorlV2State::new(&m_low.header);
        let mut lower_car = Vec::with_capacity(t_len * d);
        for (t, &tok) in tokens.iter().enumerate() {
            let phase = if t & 1 == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
            let _ = forward_step_exact(&m_low, &mut st_low, tok, phase, false);
            lower_car.extend_from_slice(&st_low.carrier);
        }
        let up_in = stage3b_chunk_pool_fwd_cpu(&lower_car, 1, t_len, stride, d);

        let mut up_state = UorlV2State::new(&model.header);
        let t_up = t_len / stride;
        let mut up_out = Vec::with_capacity(t_up * d);
        for c in 0..t_up {
            up_state.carrier.copy_from_slice(&up_in[c * d..(c + 1) * d]);
            let _ = crate::model::forward_block_step_exact(
                &model,
                &crate::model::V8RoutedExperts(&model),
                1,
                &mut up_state,
                SpeakerPhase::User,
            );
            up_out.extend_from_slice(&up_state.carrier);
        }
        let post_in = stage3b_chunk_inject_fwd_cpu(&lower_car, &up_out, &w_up_inj_q10, 1, t_len, stride, d);

        let mut post_state = UorlV2State::new(&model.header);
        for t in 0..t_len {
            let phase = if t & 1 == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
            post_state.carrier.copy_from_slice(&post_in[t * d..(t + 1) * d]);
            let _ = crate::model::forward_block_step_exact(
                &model,
                &crate::model::V8RoutedExperts(&model),
                2,
                &mut post_state,
                phase,
            );
            assert_eq!(
                post_state.carrier.as_slice(),
                &stream_carriers[t * d..(t + 1) * d],
                "streaming vs batched carrier mismatch at t={t}"
            );
        }
    }

    #[test]
    fn test_cl06_vec_norm_preservation_and_roundtrip() {
        let grp = Cl06Group::get();
        let d = 64usize;
        let x: Vec<i32> = (0..d)
            .map(|i| ((i as i32 * 173 + 29) % 4096) - 2048)
            .collect();
        let norm_x: i64 = x.iter().map(|&v| (v as i64) * (v as i64)).sum();
        assert!(norm_x > 0);

        let mut fwd = vec![0i32; d];
        let mut back = vec![0i32; d];
        let mut inv_first = vec![0i32; d];
        let mut back2 = vec![0i32; d];

        for f in 0..STAGE3B_CL06_FRAMES {
            // 1. Exact norm preservation for all 64 frames.
            apply_cl06_vec_fwd_i32(&x, f as u8, &mut fwd);
            let norm_fwd: i64 = fwd.iter().map(|&v| (v as i64) * (v as i64)).sum();
            assert_eq!(norm_fwd, norm_x, "Cl(0,6) norm not preserved at frame {f}");

            // 2. Exact roundtrip inv(fwd(x, f), f) == x and fwd(inv(x, f), f) == x.
            apply_cl06_vec_inv_i32(&fwd, f as u8, &mut back);
            assert_eq!(back, x, "Cl(0,6) inv(fwd(x, {f}), {f}) != x");

            apply_cl06_vec_inv_i32(&x, f as u8, &mut inv_first);
            apply_cl06_vec_fwd_i32(&inv_first, f as u8, &mut back2);
            assert_eq!(back2, x, "Cl(0,6) fwd(inv(x, {f}), {f}) != x");

            // Check actual group inverse & order laws against Cl06Group::get().
            let inv_f = grp.inverse[f] as usize;
            assert_eq!(grp.compose[f][inv_f], 0, "compose[{f}][inv] != 0");
            assert_eq!(grp.compose[inv_f][f], 0, "compose[inv][{f}] != 0");

            let g2 = grp.compose[f][f] as usize;
            let g3 = grp.compose[g2][f] as usize;
            let g4 = grp.compose[g3][f] as usize;
            assert_eq!(g4, 0, "Cl+(0,6) element {f} has order not dividing 4");
            assert_eq!(
                g3, inv_f,
                "Cl+(0,6) element {f}: g^3 ({g3}) != inverse[{f}] ({inv_f})"
            );
        }

        // Verify composition compatibility: fwd(fwd(x, a), b) == fwd(x, compose[a][b]).
        let mut tmp = vec![0i32; d];
        let mut lhs = vec![0i32; d];
        let mut rhs = vec![0i32; d];
        for a in (0..STAGE3B_CL06_FRAMES).step_by(7) {
            for b in (0..STAGE3B_CL06_FRAMES).step_by(5) {
                apply_cl06_vec_fwd_i32(&x, a as u8, &mut tmp);
                apply_cl06_vec_fwd_i32(&tmp, b as u8, &mut lhs);
                apply_cl06_vec_fwd_i32(&x, grp.compose[a][b], &mut rhs);
                assert_eq!(lhs, rhs, "composition mismatch for ({a}, {b})");
            }
        }
    }

    #[test]
    fn test_cl06_identity_and_zero_init_preservation() {
        let d = 32usize;
        let x: Vec<i32> = (0..d).map(|i| (i as i32) * 37 - 512).collect();
        let mut out = vec![0i32; d];

        // Frame 0 is exact identity.
        apply_cl06_vec_fwd_i32(&x, 0, &mut out);
        assert_eq!(out, x);
        apply_cl06_vec_inv_i32(&x, 0, &mut out);
        assert_eq!(out, x);

        // Function-preserving zero init always selects identity frame 0.
        let sel_zero = Stage3BCl06FrameSelector::zeros();
        assert_eq!(sel_zero.select_cl06_frame_exact(&x), 0);
        let fwd_zero = sel_zero.forward_ste(&x, 1.0, Stage3BCl06NullMode::None);
        assert_eq!(fwd_zero.frame, 0);
        for &p in &fwd_zero.probs {
            assert!((p - 1.0 / (STAGE3B_CL06_FRAMES as f64)).abs() < 1e-12);
        }

        // Non-zero selector roundtrips 1,024 B and FixedIdentity null locks frame 0.
        let mut sel = Stage3BCl06FrameSelector::zeros();
        for f in 0..STAGE3B_CL06_FRAMES {
            for i in 0..STAGE3B_CL06_DIM {
                sel.w_frame_q8[f * STAGE3B_CL06_DIM + i] =
                    (((f * 29 + i * 17) as i16 % 199) - 99) as i8;
            }
        }
        // Align frame 19 with x[0..16] sign so argmax unambiguously selects a non-identity frame.
        for i in 0..STAGE3B_CL06_DIM {
            sel.w_frame_q8[19 * STAGE3B_CL06_DIM + i] = if x[i] >= 0 { 100 } else { -100 };
        }
        let bytes = sel.to_bytes();
        assert_eq!(bytes.len(), 1_024);
        let back = Stage3BCl06FrameSelector::from_bytes(&bytes).unwrap();
        assert_eq!(back, sel);
        assert!(Stage3BCl06FrameSelector::from_bytes(&bytes[..1_023]).is_err());

        let chosen = sel.select_cl06_frame_exact(&x);
        assert_eq!(chosen, 19, "non-zero test selector should pick aligned non-identity frame 19");
        assert_eq!(
            sel.select_cl06_frame_with_null(&x, Stage3BCl06NullMode::FixedIdentity),
            0
        );
    }

    #[test]
    fn test_cl06_frame_selector_ste_fd_gradcheck() {
        let mut w_f64 = [0.0f64; STAGE3B_CL06_BYTES];
        for f in 0..STAGE3B_CL06_FRAMES {
            for i in 0..STAGE3B_CL06_DIM {
                w_f64[f * STAGE3B_CL06_DIM + i] =
                    (((f * 13 + i * 7) as f64) * 0.23).sin() * 0.4;
            }
        }
        let mut x_f64 = [0.0f64; STAGE3B_CL06_DIM];
        for i in 0..STAGE3B_CL06_DIM {
            x_f64[i] = ((i as f64) * 0.37 + 0.1).cos() * 0.8;
        }
        // Construct d_probs via actual Cl(0,6) frame outputs: L = sum_f p_f * <d_y, T_f(x)>.
        let d_y: [f64; STAGE3B_CL06_DIM] =
            core::array::from_fn(|i| ((i as f64) * 0.29).sin() * 0.7);
        let mut d_probs = [0.0f64; STAGE3B_CL06_FRAMES];
        let mut tf_out = [0.0f64; STAGE3B_CL06_DIM];
        for f in 0..STAGE3B_CL06_FRAMES {
            apply_cl06_vec_fwd_f64(&x_f64, f as u8, &mut tf_out);
            d_probs[f] = (0..STAGE3B_CL06_DIM).map(|i| d_y[i] * tf_out[i]).sum();
        }

        let inv_temp = 1.7f64;
        let fwd = Stage3BCl06FrameSelector::forward_ste_f64(
            &w_f64,
            &x_f64,
            inv_temp,
            Stage3BCl06NullMode::None,
        );
        let (dw, dx) = Stage3BCl06FrameSelector::backward_ste_f64(
            &w_f64,
            &x_f64,
            &fwd.probs,
            &d_probs,
            inv_temp,
            Stage3BCl06NullMode::None,
        );

        let loss = |w: &[f64; STAGE3B_CL06_BYTES], x: &[f64; STAGE3B_CL06_DIM]| -> f64 {
            let fo = Stage3BCl06FrameSelector::forward_ste_f64(
                w,
                x,
                inv_temp,
                Stage3BCl06NullMode::None,
            );
            (0..STAGE3B_CL06_FRAMES).map(|f| fo.probs[f] * d_probs[f]).sum()
        };

        let eps = 1e-6f64;
        let mut num_w = 0.0f64;
        let mut den_w = 0.0f64;
        for idx in 0..STAGE3B_CL06_BYTES {
            let orig = w_f64[idx];
            w_f64[idx] = orig + eps;
            let lp = loss(&w_f64, &x_f64);
            w_f64[idx] = orig - eps;
            let lm = loss(&w_f64, &x_f64);
            w_f64[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            num_w += (fd - dw[idx]).powi(2);
            den_w += fd.powi(2);
        }
        let rel_w = (num_w / den_w.max(1e-30)).sqrt();
        assert!(rel_w < 1e-5, "d_w rel_l2 {rel_w:e} >= 1e-5");

        let mut num_x = 0.0f64;
        let mut den_x = 0.0f64;
        for i in 0..STAGE3B_CL06_DIM {
            let orig = x_f64[i];
            x_f64[i] = orig + eps;
            let lp = loss(&w_f64, &x_f64);
            x_f64[i] = orig - eps;
            let lm = loss(&w_f64, &x_f64);
            x_f64[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            num_x += (fd - dx[i]).powi(2);
            den_x += fd.powi(2);
        }
        let rel_x = (num_x / den_x.max(1e-30)).sqrt();
        assert!(rel_x < 1e-5, "d_x rel_l2 {rel_x:e} >= 1e-5");

        // Equal-byte FixedIdentity null mode yields strictly zero gradients.
        let (dw_null, dx_null) = Stage3BCl06FrameSelector::backward_ste_f64(
            &w_f64,
            &x_f64,
            &fwd.probs,
            &d_probs,
            inv_temp,
            Stage3BCl06NullMode::FixedIdentity,
        );
        assert!(dw_null.iter().all(|&v| v == 0.0));
        assert!(dx_null.iter().all(|&v| v == 0.0));
    }
}
