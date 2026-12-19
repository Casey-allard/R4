//! Stage 3C Core: Product-Key `2I × 2I` (`14,400`) Ultra-Sparse MoE & `2I`-Rotated Delta Composition.
//!
//! Architecture (Pillar 5):
//! - Product-key router splits `h ∈ ℝ^{ro_dim}` into `(h_a, h_b)`, scores `2 × 120` keys (`60×` fewer ops than `14,400`),
//!   takes top-`4` × top-`4` (`16` candidates) -> top-`6` micro-experts `(i1, i2)` (`6 × 64 = 384` active width).
//! - Shared-Base + `2I`-Hamilton-Rotated Delta composition over `120` base + `120` delta `64`-dim experts realizes
//!   `14,400` distinct micro-experts (`11.32B` addressable params at `12` blocks, `d_model=512`, `micro_inter=64`).

use crate::s3_harmonics::S3PrimaryTables;
use crate::weight_codes::Hopf2ICodebook;
use crate::{isqrt_u64, Q15_ONE};

pub const MOE_2I_SIZE: usize = 120;
pub const MOE_2I2I_COUNT: usize = MOE_2I_SIZE * MOE_2I_SIZE; // 14,400
pub const MOE_2I2I_TOP_K1: usize = 4;
pub const MOE_2I2I_TOP_K2: usize = 4;
pub const MOE_2I2I_ACTIVE_K: usize = 6;
pub const MOE_2I2I_MICRO_INTER: usize = 64;
pub const MOE_ROUTER_BIAS_CLAMP: f32 = 512.0;
pub const INV_SQRT2_F32: f32 = std::f32::consts::FRAC_1_SQRT_2;
pub const INV_SQRT2_Q15: i64 = 23_170;
pub const MOE_QUATS_Q15_FNV1A32: u32 = 0x3926_a7ed;

/// Exact addressable routed-MoE parameter count across `num_blocks`:
/// `num_blocks × 14,400 × (micro_inter × d_model × 2)`.
/// For `(12, 512, 64)` this equals `11,324,620,800` (`11.32B`).
#[inline]
pub fn addressable_params(num_blocks: usize, d_model: usize, micro_inter: usize) -> u64 {
    (num_blocks as u64)
        * (MOE_2I2I_COUNT as u64)
        * ((micro_inter as u64) * (d_model as u64) * 2)
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProductKeyRouteResult {
    pub top1: [(usize, f32); MOE_2I2I_TOP_K1],
    pub top2: [(usize, f32); MOE_2I2I_TOP_K2],
    pub pairs: [(usize, usize); MOE_2I2I_ACTIVE_K],
    /// Selection scores (`sel_s1[i1] + sel_s2[i2]`, with load-balance bias).
    pub scores: [f32; MOE_2I2I_ACTIVE_K],
    /// Unbiased affinity scores (`raw_s1[i1] + raw_s2[i2]`, NO bias) driving gating weights.
    pub aff_scores: [f32; MOE_2I2I_ACTIVE_K],
    pub weights: [f32; MOE_2I2I_ACTIVE_K],
    pub weights_q15: [i32; MOE_2I2I_ACTIVE_K],
}

/// Product-key `2I × 2I` router (`2 × 120` -> top-`4 × 4` -> top-`6` of `14,400`) with aux-loss-free biases.
#[derive(Clone, Debug)]
pub struct ProductKey2I2IRouter {
    pub ro_dim: usize,
    pub half: usize,
    pub w_r1: Vec<f32>, // [120 * half]
    pub w_r2: Vec<f32>, // [120 * half]
    pub b1: Vec<f32>,   // [120]
    pub b2: Vec<f32>,   // [120]
}

#[inline]
fn select_top4_strict(scores: &[f32; MOE_2I_SIZE]) -> [(usize, f32); MOE_2I2I_TOP_K1] {
    let mut best = [(usize::MAX, f32::NEG_INFINITY); MOE_2I2I_TOP_K1];
    for (idx, &sc) in scores.iter().enumerate() {
        for slot in 0..MOE_2I2I_TOP_K1 {
            if sc > best[slot].1 || (sc == best[slot].1 && idx < best[slot].0) {
                for j in (slot + 1..MOE_2I2I_TOP_K1).rev() {
                    best[j] = best[j - 1];
                }
                best[slot] = (idx, sc);
                break;
            }
        }
    }
    best
}

/// Pure-rational zero-`exp` gating weights from unbiased top-`6` affinities (`max(w) <= 0.50`).
pub fn rational_top6_f32(aff: &[f32; MOE_2I2I_ACTIVE_K]) -> [f32; MOE_2I2I_ACTIVE_K] {
    let mean = aff.iter().copied().sum::<f32>() / (MOE_2I2I_ACTIVE_K as f32);
    let mut u = [0.0f32; MOE_2I2I_ACTIVE_K];
    let mut sum_u = 0.0f32;
    for k in 0..MOE_2I2I_ACTIVE_K {
        let z = (aff[k] - mean).clamp(-2.0, 2.0);
        let uk = 4.0 + 2.0 * z + 0.5 * z * z;
        u[k] = uk;
        sum_u += uk;
    }
    let inv_s = 1.0f32 / sum_u;
    let mut w = [0.0f32; MOE_2I2I_ACTIVE_K];
    for k in 0..MOE_2I2I_ACTIVE_K {
        w[k] = u[k] * inv_s;
    }
    w
}

/// Pure-integer Q15 rational gating weights matching `rational_top6_f32` (`Σ w_q15 <= 32768`, zero `exp`).
pub fn rational_top6_q15(aff: &[f32; MOE_2I2I_ACTIVE_K]) -> [i32; MOE_2I2I_ACTIVE_K] {
    let mean = aff.iter().copied().sum::<f32>() / (MOE_2I2I_ACTIVE_K as f32);
    let mut u_q16 = [0i64; MOE_2I2I_ACTIVE_K];
    let mut sum_u_q16 = 0i64;
    for k in 0..MOE_2I2I_ACTIVE_K {
        let z_q8 = ((aff[k] - mean) * 256.0).round().clamp(-512.0, 512.0) as i64;
        let uk = (4i64 << 16) + (z_q8 << 9) + ((z_q8 * z_q8) >> 1);
        u_q16[k] = uk;
        sum_u_q16 += uk;
    }
    let mut w_q15 = [0i32; MOE_2I2I_ACTIVE_K];
    for k in 0..MOE_2I2I_ACTIVE_K {
        w_q15[k] = ((u_q16[k] * (Q15_ONE as i64)) / sum_u_q16) as i32;
    }
    w_q15
}

/// Exact analytical backward `∂L / ∂aff[0..6]` through `rational_top6_f32`.
pub fn rational_top6_bwd(
    aff: &[f32; MOE_2I2I_ACTIVE_K],
    weights: &[f32; MOE_2I2I_ACTIVE_K],
    d_weights: &[f32; MOE_2I2I_ACTIVE_K],
) -> [f32; MOE_2I2I_ACTIVE_K] {
    let mean = aff.iter().copied().sum::<f32>() / (MOE_2I2I_ACTIVE_K as f32);
    let mut z = [0.0f32; MOE_2I2I_ACTIVE_K];
    let mut sum_u = 0.0f32;
    for k in 0..MOE_2I2I_ACTIVE_K {
        let zk = (aff[k] - mean).clamp(-2.0, 2.0);
        z[k] = zk;
        sum_u += 4.0 + 2.0 * zk + 0.5 * zk * zk;
    }
    let mut dot = 0.0f32;
    for k in 0..MOE_2I2I_ACTIVE_K {
        dot += weights[k] * d_weights[k];
    }
    let mut g = [0.0f32; MOE_2I2I_ACTIVE_K];
    let mut sum_g = 0.0f32;
    for k in 0..MOE_2I2I_ACTIVE_K {
        if (aff[k] - mean).abs() < 2.0 {
            let gk = (2.0 + z[k]) * (d_weights[k] - dot) / sum_u;
            g[k] = gk;
            sum_g += gk;
        }
    }
    let mean_g = sum_g / (MOE_2I2I_ACTIVE_K as f32);
    let mut d_aff = [0.0f32; MOE_2I2I_ACTIVE_K];
    for k in 0..MOE_2I2I_ACTIVE_K {
        d_aff[k] = g[k] - mean_g;
    }
    d_aff
}

/// Pure-integer non-exp Q15 normalization of top-`6` scores (`Σ w_q15[k] <= 32768`, strictly positive).
#[allow(dead_code)]
pub fn normalize_top6_q15(scores: &[f32; MOE_2I2I_ACTIVE_K]) -> [i32; MOE_2I2I_ACTIVE_K] {
    let base = scores[MOE_2I2I_ACTIVE_K - 1];
    let mut num = [0i64; MOE_2I2I_ACTIVE_K];
    let mut sum = 0i64;
    for k in 0..MOE_2I2I_ACTIVE_K {
        let diff_q8 = ((scores[k] - base) * 256.0).round() as i64;
        let v = diff_q8.clamp(0, 1 << 20) + 256;
        num[k] = v;
        sum += v;
    }
    let mut w_q15 = [0i32; MOE_2I2I_ACTIVE_K];
    for k in 0..MOE_2I2I_ACTIVE_K {
        w_q15[k] = ((num[k] * (Q15_ONE as i64)) / sum) as i32;
    }
    w_q15
}

/// Numerically stable softmax across the selected top-`6` router logits.
pub fn softmax_top6(scores: &[f32; MOE_2I2I_ACTIVE_K]) -> [f32; MOE_2I2I_ACTIVE_K] {
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = [0.0f32; MOE_2I2I_ACTIVE_K];
    let mut sum = 0.0f32;
    for k in 0..MOE_2I2I_ACTIVE_K {
        let e = (scores[k] - max_s).exp();
        exps[k] = e;
        sum += e;
    }
    let inv = 1.0f32 / sum.max(1e-30);
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

impl ProductKey2I2IRouter {
    pub fn new(ro_dim: usize, w_r1: Vec<f32>, w_r2: Vec<f32>, b1: Vec<f32>, b2: Vec<f32>) -> Result<Self, String> {
        if ro_dim == 0 || ro_dim % 2 != 0 {
            return Err(format!("ro_dim ({ro_dim}) must be non-zero even"));
        }
        let half = ro_dim / 2;
        if w_r1.len() != MOE_2I_SIZE * half || w_r2.len() != MOE_2I_SIZE * half {
            return Err("router weight length mismatch".to_string());
        }
        if b1.len() != MOE_2I_SIZE || b2.len() != MOE_2I_SIZE {
            return Err("router bias length mismatch".to_string());
        }
        Ok(Self {
            ro_dim,
            half,
            w_r1,
            w_r2,
            b1,
            b2,
        })
    }

    pub fn zeros(ro_dim: usize) -> Result<Self, String> {
        if ro_dim == 0 || ro_dim % 2 != 0 {
            return Err(format!("ro_dim ({ro_dim}) must be non-zero even"));
        }
        let half = ro_dim / 2;
        Self::new(
            ro_dim,
            vec![0.0; MOE_2I_SIZE * half],
            vec![0.0; MOE_2I_SIZE * half],
            vec![0.0; MOE_2I_SIZE],
            vec![0.0; MOE_2I_SIZE],
        )
    }

    /// Unbiased affinity scores `raw_s1 = W_r1 @ h_a / sqrt(half)`, `raw_s2 = W_r2 @ h_b / sqrt(half)` (NO bias).
    #[inline]
    pub fn score_halves(&self, h: &[f32]) -> ([f32; MOE_2I_SIZE], [f32; MOE_2I_SIZE]) {
        assert!(h.len() >= self.ro_dim, "h.len() {} < ro_dim {}", h.len(), self.ro_dim);
        let h_a = &h[..self.half];
        let h_b = &h[self.half..self.ro_dim];
        let inv_sqrt_half = 1.0f32 / (self.half as f32).sqrt();
        let mut raw_s1 = [0.0f32; MOE_2I_SIZE];
        let mut raw_s2 = [0.0f32; MOE_2I_SIZE];
        for i in 0..MOE_2I_SIZE {
            let r_off = i * self.half;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            for j in 0..self.half {
                acc1 += self.w_r1[r_off + j] * h_a[j];
                acc2 += self.w_r2[r_off + j] * h_b[j];
            }
            raw_s1[i] = acc1 * inv_sqrt_half;
            raw_s2[i] = acc2 * inv_sqrt_half;
        }
        (raw_s1, raw_s2)
    }

    /// Returns `((raw_s1, sel_s1), (raw_s2, sel_s2))` where `sel = raw + b`.
    #[inline]
    pub fn score_halves_with_bias(
        &self,
        h: &[f32],
    ) -> (
        ([f32; MOE_2I_SIZE], [f32; MOE_2I_SIZE]),
        ([f32; MOE_2I_SIZE], [f32; MOE_2I_SIZE]),
    ) {
        let (raw_s1, raw_s2) = self.score_halves(h);
        let mut sel_s1 = [0.0f32; MOE_2I_SIZE];
        let mut sel_s2 = [0.0f32; MOE_2I_SIZE];
        for i in 0..MOE_2I_SIZE {
            sel_s1[i] = raw_s1[i] + self.b1[i];
            sel_s2[i] = raw_s2[i] + self.b2[i];
        }
        ((raw_s1, sel_s1), (raw_s2, sel_s2))
    }

    /// Product-key routing: `2 × 120` -> top-`4 × 4` (`16` candidates) via biased selection scores,
    /// and pure-rational gating weights over unbiased `aff_scores`.
    pub fn route_f32(&self, h: &[f32]) -> ProductKeyRouteResult {
        let ((raw_s1, sel_s1), (raw_s2, sel_s2)) = self.score_halves_with_bias(h);
        let top1 = select_top4_strict(&sel_s1);
        let top2 = select_top4_strict(&sel_s2);

        let mut best_pairs = [((usize::MAX, usize::MAX), f32::NEG_INFINITY); MOE_2I2I_ACTIVE_K];
        for &(i1, sc1) in &top1 {
            for &(i2, sc2) in &top2 {
                let sc = sc1 + sc2;
                let pair = (i1, i2);
                for slot in 0..MOE_2I2I_ACTIVE_K {
                    if sc > best_pairs[slot].1
                        || (sc == best_pairs[slot].1 && pair < best_pairs[slot].0)
                    {
                        for j in (slot + 1..MOE_2I2I_ACTIVE_K).rev() {
                            best_pairs[j] = best_pairs[j - 1];
                        }
                        best_pairs[slot] = (pair, sc);
                        break;
                    }
                }
            }
        }

        let mut pairs = [(0usize, 0usize); MOE_2I2I_ACTIVE_K];
        let mut scores = [0.0f32; MOE_2I2I_ACTIVE_K];
        let mut aff_scores = [0.0f32; MOE_2I2I_ACTIVE_K];
        for k in 0..MOE_2I2I_ACTIVE_K {
            let (i1, i2) = best_pairs[k].0;
            pairs[k] = (i1, i2);
            scores[k] = best_pairs[k].1;
            aff_scores[k] = raw_s1[i1] + raw_s2[i2];
        }
        let weights = rational_top6_f32(&aff_scores);
        let weights_q15 = rational_top6_q15(&aff_scores);
        ProductKeyRouteResult {
            top1,
            top2,
            pairs,
            scores,
            aff_scores,
            weights,
            weights_q15,
        }
    }

    /// Reference exhaustive `14,400`-pair scan using biased selection scores `sel_s1 + sel_s2`.
    pub fn route_exhaustive_top6(&self, h: &[f32]) -> [(usize, usize, f32); MOE_2I2I_ACTIVE_K] {
        let ((_, sel_s1), (_, sel_s2)) = self.score_halves_with_bias(h);
        let mut best = [((usize::MAX, usize::MAX), f32::NEG_INFINITY); MOE_2I2I_ACTIVE_K];
        for i1 in 0..MOE_2I_SIZE {
            for i2 in 0..MOE_2I_SIZE {
                let sc = sel_s1[i1] + sel_s2[i2];
                let pair = (i1, i2);
                for slot in 0..MOE_2I2I_ACTIVE_K {
                    if sc > best[slot].1 || (sc == best[slot].1 && pair < best[slot].0) {
                        for j in (slot + 1..MOE_2I2I_ACTIVE_K).rev() {
                            best[j] = best[j - 1];
                        }
                        best[slot] = (pair, sc);
                        break;
                    }
                }
            }
        }
        let mut out = [(0usize, 0usize, 0.0f32); MOE_2I2I_ACTIVE_K];
        for k in 0..MOE_2I2I_ACTIVE_K {
            out[k] = (best[k].0 .0, best[k].0 .1, best[k].1);
        }
        out
    }

    /// Aux-loss-free load-balancing bias update nudging `b1`, `b2` toward uniform `1/120`, clamped `[-512, 512]`.
    pub fn update_bias(
        &mut self,
        counts_1: &[u32; MOE_2I_SIZE],
        counts_2: &[u32; MOE_2I_SIZE],
        step_size: f32,
    ) {
        let total1: u32 = counts_1.iter().sum();
        let total2: u32 = counts_2.iter().sum();
        let target1 = (total1 as f32) / (MOE_2I_SIZE as f32);
        let target2 = (total2 as f32) / (MOE_2I_SIZE as f32);
        for i in 0..MOE_2I_SIZE {
            if total1 > 0 {
                let diff1 = target1 - (counts_1[i] as f32);
                if diff1.abs() > 0.0 {
                    self.b1[i] = (self.b1[i] + step_size * diff1.signum())
                        .clamp(-MOE_ROUTER_BIAS_CLAMP, MOE_ROUTER_BIAS_CLAMP);
                }
            }
            if total2 > 0 {
                let diff2 = target2 - (counts_2[i] as f32);
                if diff2.abs() > 0.0 {
                    self.b2[i] = (self.b2[i] + step_size * diff2.signum())
                        .clamp(-MOE_ROUTER_BIAS_CLAMP, MOE_ROUTER_BIAS_CLAMP);
                }
            }
        }
    }
}

/// Quaternion conjugate `conj(q) = (q0, -q1, -q2, -q3)` (= `q⁻¹` on unit `S³`).
#[inline]
pub fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Blockwise left quaternion multiplication `L(q) · v` across `v.len() / 4` 4-blocks.
pub fn quat_left_mul_blocks_into(q: [f32; 4], v: &[f32], out: &mut [f32]) {
    assert_eq!(v.len() % 4, 0, "vector len {} must be divisible by 4", v.len());
    assert!(out.len() >= v.len());
    let [q0, q1, q2, q3] = q;
    for b in 0..(v.len() / 4) {
        let o = b * 4;
        let [v0, v1, v2, v3] = [v[o], v[o + 1], v[o + 2], v[o + 3]];
        out[o] = q0 * v0 - q1 * v1 - q2 * v2 - q3 * v3;
        out[o + 1] = q1 * v0 + q0 * v1 - q3 * v2 + q2 * v3;
        out[o + 2] = q2 * v0 + q3 * v1 + q0 * v2 - q1 * v3;
        out[o + 3] = q3 * v0 - q2 * v1 + q1 * v2 + q0 * v3;
    }
}

pub fn quat_left_mul_blocks(q: [f32; 4], v: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; v.len()];
    quat_left_mul_blocks_into(q, v, &mut out);
    out
}

/// Pure-integer Q15 blockwise left quaternion multiplication `(L(q_q15) · v) >> 15`
/// using `S3PrimaryTables::quats_q15` for exact integer serving parity.
pub fn quat_left_mul_blocks_q15(q_q15: [i32; 4], v: &[i32]) -> Vec<i32> {
    assert_eq!(v.len() % 4, 0, "vector len {} must be divisible by 4", v.len());
    let [q0, q1, q2, q3] = [
        q_q15[0] as i64,
        q_q15[1] as i64,
        q_q15[2] as i64,
        q_q15[3] as i64,
    ];
    let mut out = vec![0i32; v.len()];
    for b in 0..(v.len() / 4) {
        let o = b * 4;
        let [v0, v1, v2, v3] = [v[o] as i64, v[o + 1] as i64, v[o + 2] as i64, v[o + 3] as i64];
        out[o] = ((q0 * v0 - q1 * v1 - q2 * v2 - q3 * v3) >> 15) as i32;
        out[o + 1] = ((q1 * v0 + q0 * v1 - q3 * v2 + q2 * v3) >> 15) as i32;
        out[o + 2] = ((q2 * v0 + q3 * v1 + q0 * v2 - q1 * v3) >> 15) as i32;
        out[o + 3] = ((q3 * v0 - q2 * v1 + q1 * v2 + q0 * v3) >> 15) as i32;
    }
    out
}

/// Gradients produced by `MoE2I2IExact::moe_2i2i_bwd_exact`.
#[derive(Clone, Debug)]
pub struct MoE2I2IBackward {
    pub dx: Vec<f32>,
    pub dw_base_up: Vec<Vec<f32>>,  // [120][micro_inter * d_model]
    pub dw_delta_up: Vec<Vec<f32>>, // [120][micro_inter * d_model]
    pub dw_base_dn: Vec<Vec<f32>>,  // [120][d_model * micro_inter]
    pub dw_delta_dn: Vec<Vec<f32>>, // [120][d_model * micro_inter]
    pub d_weights: Vec<f32>,        // [pairs.len()]
}

/// Stage 3C Nested `2I × 2I` Shared-Base + `2I`-Hamilton-Rotated Delta MoE (`120 × 120 = 14,400` micro-experts).
#[derive(Clone, Debug)]
pub struct MoE2I2IExact {
    pub d_model: usize,
    pub micro_inter: usize,
    pub quats: [[f32; 4]; MOE_2I_SIZE],
    pub quats_inv: [[f32; 4]; MOE_2I_SIZE],
    pub quats_q15: [[i32; 4]; MOE_2I_SIZE],
    pub w_base_up: Vec<Vec<f32>>,  // [120][micro_inter * d_model]
    pub w_delta_up: Vec<Vec<f32>>, // [120][micro_inter * d_model]
    pub w_base_dn: Vec<Vec<f32>>,  // [120][d_model * micro_inter]
    pub w_delta_dn: Vec<Vec<f32>>, // [120][d_model * micro_inter]
}

impl MoE2I2IExact {
    pub fn zeros(d_model: usize, micro_inter: usize) -> Result<Self, String> {
        if d_model == 0 || micro_inter == 0 || micro_inter % 4 != 0 {
            return Err(format!(
                "invalid shape d_model={d_model}, micro_inter={micro_inter} (must be >0 and micro_inter % 4 == 0)"
            ));
        }
        let cb = Hopf2ICodebook::build();
        let tables = S3PrimaryTables::build();
        let mut quats_inv = [[0.0f32; 4]; MOE_2I_SIZE];
        for i in 0..MOE_2I_SIZE {
            quats_inv[i] = quat_conj(cb.quats_f32[i]);
        }
        let up_len = micro_inter * d_model;
        let dn_len = d_model * micro_inter;
        Ok(Self {
            d_model,
            micro_inter,
            quats: cb.quats_f32,
            quats_inv,
            quats_q15: tables.quats_q15,
            w_base_up: vec![vec![0.0f32; up_len]; MOE_2I_SIZE],
            w_delta_up: vec![vec![0.0f32; up_len]; MOE_2I_SIZE],
            w_base_dn: vec![vec![0.0f32; dn_len]; MOE_2I_SIZE],
            w_delta_dn: vec![vec![0.0f32; dn_len]; MOE_2I_SIZE],
        })
    }

    #[inline]
    fn matvec_dense(mat: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
        for r in 0..rows {
            let row = &mat[r * cols..(r + 1) * cols];
            let mut sum = 0.0f32;
            for c in 0..cols {
                sum += row[c] * x[c];
            }
            out[r] = sum;
        }
    }

    #[inline]
    fn matvec_t_accum(mat: &[f32], rows: usize, cols: usize, dy: &[f32], dx: &mut [f32]) {
        for r in 0..rows {
            let d = dy[r];
            if d == 0.0 {
                continue;
            }
            let row = &mat[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dx[c] += row[c] * d;
            }
        }
    }

    #[inline]
    fn outer_accum(dmat: &mut [f32], rows: usize, cols: usize, dy: &[f32], x: &[f32]) {
        for r in 0..rows {
            let d = dy[r];
            if d == 0.0 {
                continue;
            }
            let row = &mut dmat[r * cols..(r + 1) * cols];
            for c in 0..cols {
                row[c] += d * x[c];
            }
        }
    }

    /// Unitary-scaled (`1/sqrt(2)` up and down) forward pass for selected micro-experts:
    /// `pre = INV_SQRT2_F32 * (W_base_up[i1]@x + L(q[i2])(W_delta_up[i2]@x))`
    /// `hid = ReLU(pre)`
    /// `y += w * INV_SQRT2_F32 * (W_base_dn[i1]@hid + W_delta_dn[i2]@L(q_inv[i2])(hid))`
    pub fn forward_selected(&self, x: &[f32], pairs: &[(usize, usize)], weights: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.d_model);
        assert_eq!(pairs.len(), weights.len());
        let mut y = vec![0.0f32; self.d_model];
        let mut u_base = vec![0.0f32; self.micro_inter];
        let mut u_delta = vec![0.0f32; self.micro_inter];
        let mut r_delta = vec![0.0f32; self.micro_inter];
        let mut hid = vec![0.0f32; self.micro_inter];
        let mut d_rot = vec![0.0f32; self.micro_inter];
        let mut z_base = vec![0.0f32; self.d_model];
        let mut z_delta = vec![0.0f32; self.d_model];

        for (&(i1, i2), &w) in pairs.iter().zip(weights.iter()) {
            assert!(i1 < MOE_2I_SIZE && i2 < MOE_2I_SIZE);
            Self::matvec_dense(&self.w_base_up[i1], self.micro_inter, self.d_model, x, &mut u_base);
            Self::matvec_dense(&self.w_delta_up[i2], self.micro_inter, self.d_model, x, &mut u_delta);
            quat_left_mul_blocks_into(self.quats[i2], &u_delta, &mut r_delta);
            for k in 0..self.micro_inter {
                let pre = INV_SQRT2_F32 * (u_base[k] + r_delta[k]);
                hid[k] = if pre > 0.0 { pre } else { 0.0 };
            }
            quat_left_mul_blocks_into(self.quats_inv[i2], &hid, &mut d_rot);
            Self::matvec_dense(&self.w_base_dn[i1], self.d_model, self.micro_inter, &hid, &mut z_base);
            Self::matvec_dense(
                &self.w_delta_dn[i2],
                self.d_model,
                self.micro_inter,
                &d_rot,
                &mut z_delta,
            );
            let ws = w * INV_SQRT2_F32;
            for r in 0..self.d_model {
                y[r] += ws * (z_base[r] + z_delta[r]);
            }
        }
        y
    }

    /// Integer `moe_2i2i_rot_up_kernel` match (`c_base_q15`, `c_delta_q15`, `>> 31`, `c_delta_q15 == 0` skips rotation):
    /// returns `(saved_hidden, hq_base_i8, hq_delta_i8)`.
    pub fn rot_up_q15_scaled(
        q_q15: [i32; 4],
        u_base_i64: &[i64],
        u_delta_i64: &[i64],
        c_base_q15: i64,
        c_delta_q15: i64,
    ) -> (Vec<i32>, Vec<i8>, Vec<i8>) {
        let len = u_base_i64.len();
        assert_eq!(len, u_delta_i64.len());
        assert_eq!(len % 4, 0);
        let [q0, q1, q2, q3] = [
            q_q15[0] as i64,
            q_q15[1] as i64,
            q_q15[2] as i64,
            q_q15[3] as i64,
        ];
        let q_pos = |hv: i32| -> i8 {
            if hv <= 0 {
                return 0;
            }
            ((hv * 3 + 128) >> 8).min(7) as i8
        };
        let q_sgn = |v: i64| -> i8 {
            let av = v.abs();
            let m = ((av * 3 + 128) >> 8).min(7) as i32;
            (if v < 0 { -m } else { m }) as i8
        };

        let mut saved_hidden = vec![0i32; len];
        let mut hq_base = vec![0i8; len];
        let mut hq_delta = vec![0i8; len];
        for b in 0..(len / 4) {
            let o = b * 4;
            let r = if c_delta_q15 != 0 {
                let [u0, u1, u2, u3] = [
                    u_delta_i64[o],
                    u_delta_i64[o + 1],
                    u_delta_i64[o + 2],
                    u_delta_i64[o + 3],
                ];
                [
                    (q0 * u0 - q1 * u1 - q2 * u2 - q3 * u3) >> 15,
                    (q1 * u0 + q0 * u1 - q3 * u2 + q2 * u3) >> 15,
                    (q2 * u0 + q3 * u1 + q0 * u2 - q1 * u3) >> 15,
                    (q3 * u0 - q2 * u1 + q1 * u2 + q0 * u3) >> 15,
                ]
            } else {
                [0i64; 4]
            };
            let mut hs = [0i64; 4];
            for j in 0..4 {
                let ps = (u_base_i64[o + j] * c_base_q15 + r[j] * c_delta_q15) >> 31;
                let h = if ps > 0 { ps.min(4096) as i32 } else { 0 };
                saved_hidden[o + j] = h;
                hq_base[o + j] = q_pos(h);
                hs[j] = h as i64;
            }
            // L(conj(q)) * h >> 15
            let d = [
                (q0 * hs[0] + q1 * hs[1] + q2 * hs[2] + q3 * hs[3]) >> 15,
                (-q1 * hs[0] + q0 * hs[1] + q3 * hs[2] - q2 * hs[3]) >> 15,
                (-q2 * hs[0] - q3 * hs[1] + q0 * hs[2] + q1 * hs[3]) >> 15,
                (-q3 * hs[0] + q2 * hs[1] - q1 * hs[2] + q0 * hs[3]) >> 15,
            ];
            for j in 0..4 {
                hq_delta[o + j] = q_sgn(d[j]);
            }
        }
        (saved_hidden, hq_base, hq_delta)
    }

    /// Integer `moe_2i2i_rot_up_kernel` match (`INV_SQRT2_Q15 = 23170`, `>> 31`):
    /// returns `(saved_hidden, hq_base_i8, hq_delta_i8)`.
    pub fn rot_up_q15(
        q_q15: [i32; 4],
        u_base_i64: &[i64],
        u_delta_i64: &[i64],
    ) -> (Vec<i32>, Vec<i8>, Vec<i8>) {
        Self::rot_up_q15_scaled(q_q15, u_base_i64, u_delta_i64, INV_SQRT2_Q15, INV_SQRT2_Q15)
    }

    /// Pure-integer Q15 routed-MoE forward matching `moe_2i2i_rot_up_kernel` (`INV_SQRT2_Q15`, `>> 31`)
    /// and `moe_2i2i_combine_fwd_kernel` (`(routed_sum * INV_SQRT2_Q15) >> 15`).
    pub fn forward_selected_q15(
        &self,
        x_i32: &[i32],
        pairs: &[(usize, usize)],
        weights_q15: &[i32],
        w_base_up_i8: &[Vec<i8>],
        w_delta_up_i8: &[Vec<i8>],
        w_base_dn_i8: &[Vec<i8>],
        w_delta_dn_i8: &[Vec<i8>],
        g_up: i64,
        g_dn: i64,
    ) -> Vec<i32> {
        assert_eq!(x_i32.len(), self.d_model);
        assert_eq!(pairs.len(), weights_q15.len());
        let mut routed_sum = vec![0i64; self.d_model];
        let mut u_base = vec![0i64; self.micro_inter];
        let mut u_delta = vec![0i64; self.micro_inter];

        for (&(i1, i2), &w_q15) in pairs.iter().zip(weights_q15.iter()) {
            assert!(i1 < MOE_2I_SIZE && i2 < MOE_2I_SIZE);
            for r in 0..self.micro_inter {
                let row = r * self.d_model;
                let mut sb = 0i64;
                let mut sd = 0i64;
                for c in 0..self.d_model {
                    let xv = x_i32[c] as i64;
                    sb += (w_base_up_i8[i1][row + c] as i64) * xv;
                    sd += (w_delta_up_i8[i2][row + c] as i64) * xv;
                }
                u_base[r] = sb * g_up;
                u_delta[r] = sd * g_up;
            }
            let (_saved_hid, hq_base, hq_delta) =
                Self::rot_up_q15(self.quats_q15[i2], &u_base, &u_delta);
            let w64 = w_q15 as i64;
            for r in 0..self.d_model {
                let row = r * self.micro_inter;
                let mut zb = 0i64;
                let mut zd = 0i64;
                for c in 0..self.micro_inter {
                    zb += (w_base_dn_i8[i1][row + c] as i64) * (hq_base[c] as i64);
                    zd += (w_delta_dn_i8[i2][row + c] as i64) * (hq_delta[c] as i64);
                }
                let contrib_base = (((zb * g_dn) >> 18) * w64) >> 15;
                let contrib_delta = (((zd * g_dn) >> 18) * w64) >> 15;
                routed_sum[r] += contrib_base + contrib_delta;
            }
        }
        routed_sum
            .into_iter()
            .map(|s| ((s * INV_SQRT2_Q15) >> 15) as i32)
            .collect()
    }

    /// Exact analytical backward pass returning `(dx, dw_base_up, dw_delta_up, dw_base_dn, dw_delta_dn, d_weights)`
    /// with unitary `INV_SQRT2_F32` scaling on both up and down paths.
    pub fn moe_2i2i_bwd_exact(
        &self,
        x: &[f32],
        pairs: &[(usize, usize)],
        weights: &[f32],
        dy: &[f32],
    ) -> MoE2I2IBackward {
        assert_eq!(x.len(), self.d_model);
        assert_eq!(dy.len(), self.d_model);
        assert_eq!(pairs.len(), weights.len());

        let up_len = self.micro_inter * self.d_model;
        let dn_len = self.d_model * self.micro_inter;
        let mut dx = vec![0.0f32; self.d_model];
        let mut dw_base_up = vec![vec![0.0f32; up_len]; MOE_2I_SIZE];
        let mut dw_delta_up = vec![vec![0.0f32; up_len]; MOE_2I_SIZE];
        let mut dw_base_dn = vec![vec![0.0f32; dn_len]; MOE_2I_SIZE];
        let mut dw_delta_dn = vec![vec![0.0f32; dn_len]; MOE_2I_SIZE];
        let mut d_weights = vec![0.0f32; pairs.len()];

        let mut u_base = vec![0.0f32; self.micro_inter];
        let mut u_delta = vec![0.0f32; self.micro_inter];
        let mut r_delta = vec![0.0f32; self.micro_inter];
        let mut hid = vec![0.0f32; self.micro_inter];
        let mut mask = vec![false; self.micro_inter];
        let mut d_rot = vec![0.0f32; self.micro_inter];
        let mut z_base = vec![0.0f32; self.d_model];
        let mut z_delta = vec![0.0f32; self.d_model];
        let mut dy_scaled = vec![0.0f32; self.d_model];
        let mut d_hid = vec![0.0f32; self.micro_inter];
        let mut d_d_rot = vec![0.0f32; self.micro_inter];
        let mut d_hid_delta = vec![0.0f32; self.micro_inter];
        let mut gu = vec![0.0f32; self.micro_inter];
        let mut d_u_delta = vec![0.0f32; self.micro_inter];

        for (slot, (&(i1, i2), &w)) in pairs.iter().zip(weights.iter()).enumerate() {
            assert!(i1 < MOE_2I_SIZE && i2 < MOE_2I_SIZE);
            Self::matvec_dense(&self.w_base_up[i1], self.micro_inter, self.d_model, x, &mut u_base);
            Self::matvec_dense(&self.w_delta_up[i2], self.micro_inter, self.d_model, x, &mut u_delta);
            quat_left_mul_blocks_into(self.quats[i2], &u_delta, &mut r_delta);
            for k in 0..self.micro_inter {
                let pre = INV_SQRT2_F32 * (u_base[k] + r_delta[k]);
                let active = pre > 0.0;
                mask[k] = active;
                hid[k] = if active { pre } else { 0.0 };
            }
            quat_left_mul_blocks_into(self.quats_inv[i2], &hid, &mut d_rot);
            Self::matvec_dense(&self.w_base_dn[i1], self.d_model, self.micro_inter, &hid, &mut z_base);
            Self::matvec_dense(
                &self.w_delta_dn[i2],
                self.d_model,
                self.micro_inter,
                &d_rot,
                &mut z_delta,
            );

            // Down backward (scaled by w * INV_SQRT2_F32)
            let mut dw = 0.0f32;
            let ws = w * INV_SQRT2_F32;
            for r in 0..self.d_model {
                dw += dy[r] * INV_SQRT2_F32 * (z_base[r] + z_delta[r]);
                dy_scaled[r] = ws * dy[r];
            }
            d_weights[slot] = dw;

            Self::outer_accum(&mut dw_base_dn[i1], self.d_model, self.micro_inter, &dy_scaled, &hid);
            Self::outer_accum(&mut dw_delta_dn[i2], self.d_model, self.micro_inter, &dy_scaled, &d_rot);

            d_hid.fill(0.0);
            d_d_rot.fill(0.0);
            Self::matvec_t_accum(&self.w_base_dn[i1], self.d_model, self.micro_inter, &dy_scaled, &mut d_hid);
            Self::matvec_t_accum(&self.w_delta_dn[i2], self.d_model, self.micro_inter, &dy_scaled, &mut d_d_rot);

            // Adjoint of L(q_inv[i2]) is L(q[i2]); up path carries INV_SQRT2_F32
            quat_left_mul_blocks_into(self.quats[i2], &d_d_rot, &mut d_hid_delta);
            for k in 0..self.micro_inter {
                let dh = d_hid[k] + d_hid_delta[k];
                gu[k] = if mask[k] { INV_SQRT2_F32 * dh } else { 0.0 };
            }

            // Adjoint of L(q[i2]) is L(q_inv[i2])
            quat_left_mul_blocks_into(self.quats_inv[i2], &gu, &mut d_u_delta);

            Self::outer_accum(&mut dw_base_up[i1], self.micro_inter, self.d_model, &gu, x);
            Self::outer_accum(&mut dw_delta_up[i2], self.micro_inter, self.d_model, &d_u_delta, x);
            Self::matvec_t_accum(&self.w_base_up[i1], self.micro_inter, self.d_model, &gu, &mut dx);
            Self::matvec_t_accum(&self.w_delta_up[i2], self.micro_inter, self.d_model, &d_u_delta, &mut dx);
        }

        MoE2I2IBackward {
            dx,
            dw_base_up,
            dw_delta_up,
            dw_base_dn,
            dw_delta_dn,
            d_weights,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((self.0 >> 32) as u32) as f32 / (u32::MAX as f32);
            u * 2.0 - 1.0
        }
    }

    #[test]
    fn stage3c_product_key_router_exact_bias_and_addressable_params() {
        assert_eq!(addressable_params(12, 512, 64), 11_324_620_800);

        let ro_dim = 256usize;
        let half = ro_dim / 2;
        let mut rng = Lcg(0x3C3C_2026_0001);
        let w_r1: Vec<f32> = (0..MOE_2I_SIZE * half).map(|_| rng.next_f32() * 0.1).collect();
        let w_r2: Vec<f32> = (0..MOE_2I_SIZE * half).map(|_| rng.next_f32() * 0.1).collect();
        let b1: Vec<f32> = (0..MOE_2I_SIZE).map(|i| (i as f32 - 60.0) * 0.002).collect();
        let b2: Vec<f32> = (0..MOE_2I_SIZE).map(|i| (60.0 - i as f32) * 0.002).collect();
        let mut router = ProductKey2I2IRouter::new(ro_dim, w_r1, w_r2, b1, b2).unwrap();

        for t in 0..8usize {
            let h: Vec<f32> = (0..ro_dim)
                .map(|j| ((j as f32 + 1.0) * (t as f32 + 0.5) * 0.13).sin())
                .collect();
            let res = router.route_f32(&h);
            // Verify res.pairs matches exhaustive top-6 of res.top1 x res.top2 unconditionally,
            // and matches exhaustive 14,400 scan whenever top-6 lie in top-4x4.
            let mut cart = Vec::with_capacity(16);
            for &(i1, sc1) in &res.top1 {
                for &(i2, sc2) in &res.top2 {
                    cart.push((i1, i2, sc1 + sc2));
                }
            }
            cart.sort_by(|a, b| {
                b.2.partial_cmp(&a.2)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| (a.0, a.1).cmp(&(b.0, b.1)))
            });
            for k in 0..MOE_2I2I_ACTIVE_K {
                assert_eq!(res.pairs[k].0, cart[k].0);
                assert_eq!(res.pairs[k].1, cart[k].1);
                assert!((res.scores[k] - cart[k].2).abs() < 1e-6);
            }
            let exh = router.route_exhaustive_top6(&h);
            let in_top4x4 = exh.iter().all(|(a, b, _)| {
                res.top1.iter().any(|x| x.0 == *a) && res.top2.iter().any(|x| x.0 == *b)
            });
            if in_top4x4 {
                for k in 0..MOE_2I2I_ACTIVE_K {
                    assert_eq!(res.pairs[k].0, exh[k].0);
                    assert_eq!(res.pairs[k].1, exh[k].1);
                    assert!((res.scores[k] - exh[k].2).abs() < 1e-6);
                }
            }
            let sum_w: f32 = res.weights.iter().sum();
            assert!((sum_w - 1.0).abs() < 1e-5);
            let sum_q15: i32 = res.weights_q15.iter().sum();
            assert!(sum_q15 > 0 && sum_q15 <= Q15_ONE);
        }

        // Constructed case where top-4 of s1 and top-4 of s2 strictly contain global top-6
        let mut r_dom = router.clone();
        for idx in [3usize, 19, 44, 97] {
            r_dom.b1[idx] += 20.0;
        }
        for idx in [7usize, 28, 61, 105] {
            r_dom.b2[idx] += 20.0;
        }
        let h0: Vec<f32> = (0..ro_dim).map(|j| ((j as f32) * 0.11).cos()).collect();
        let res_dom = r_dom.route_f32(&h0);
        let exh_dom = r_dom.route_exhaustive_top6(&h0);
        for k in 0..MOE_2I2I_ACTIVE_K {
            assert_eq!(res_dom.pairs[k].0, exh_dom[k].0);
            assert_eq!(res_dom.pairs[k].1, exh_dom[k].1);
            assert!((res_dom.scores[k] - exh_dom[k].2).abs() < 1e-6);
        }

        // Bias invariance: bias affects selection ONLY, never gating weights for fixed pairs.
        let mut r_biased = r_dom.clone();
        for b in &mut r_biased.b1 {
            *b += 5.0;
        }
        for b in &mut r_biased.b2 {
            *b += 3.0;
        }
        let res_b = r_biased.route_f32(&h0);
        assert_eq!(res_b.pairs, res_dom.pairs);
        assert_eq!(res_b.aff_scores, res_dom.aff_scores);
        assert_eq!(res_b.weights, res_dom.weights);
        assert_eq!(res_b.weights_q15, res_dom.weights_q15);
        for k in 0..MOE_2I2I_ACTIVE_K {
            assert!((res_b.scores[k] - (res_dom.scores[k] + 8.0)).abs() < 1e-5);
        }

        // Rational top-6 bounds, f32<->q15 parity, and FD gradcheck of rational_top6_bwd
        for (extreme, tol) in [
            ([100.0f32, -100.0, -100.0, -100.0, -100.0, -100.0], 1e-4f32),
            ([0.75, 0.25, -0.125, -0.375, -0.5, -0.75], 1e-4f32),
            ([0.8, 0.3, -0.1, -0.4, -0.6, -0.9], 2e-4f32),
        ] {
            let wf = rational_top6_f32(&extreme);
            let wq = rational_top6_q15(&extreme);
            let max_w = wf.iter().copied().fold(0.0f32, f32::max);
            assert!(max_w <= 0.50 + 1e-6, "max(w_f32)={max_w} exceeded 0.50");
            assert!((wf.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            for k in 0..MOE_2I2I_ACTIVE_K {
                let diff = ((wq[k] as f32) / 32768.0 - wf[k]).abs();
                assert!(diff < tol, "rational_top6 q15/f32 diff={diff} >= {tol} at k={k}");
            }
        }
        let aff_test = [0.6f32, 0.35, 0.1, -0.15, -0.35, -0.55];
        let dw_test = [0.7f32, -0.4, 0.9, -0.2, 0.3, -0.8];
        let w_test = rational_top6_f32(&aff_test);
        let d_aff = rational_top6_bwd(&aff_test, &w_test, &dw_test);
        let loss_rat = |a: &[f64; MOE_2I2I_ACTIVE_K]| -> f64 {
            let mean = a.iter().sum::<f64>() / 6.0;
            let mut u = [0.0f64; 6];
            let mut s = 0.0f64;
            for k in 0..6 {
                let z = (a[k] - mean).clamp(-2.0, 2.0);
                u[k] = 4.0 + 2.0 * z + 0.5 * z * z;
                s += u[k];
            }
            (0..6).map(|k| (u[k] / s) * (dw_test[k] as f64)).sum()
        };
        let mut aff_f64: [f64; 6] = std::array::from_fn(|k| aff_test[k] as f64);
        let eps_r = 1e-5f64;
        let mut fd_aff = [0.0f32; 6];
        for k in 0..6 {
            let o = aff_f64[k];
            aff_f64[k] = o + eps_r;
            let lp = loss_rat(&aff_f64);
            aff_f64[k] = o - eps_r;
            let lm = loss_rat(&aff_f64);
            aff_f64[k] = o;
            fd_aff[k] = ((lp - lm) / (2.0 * eps_r)) as f32;
        }
        let rat_rel = rel_l2(&d_aff, &fd_aff);
        println!("RAT_TOP6_FD_REL_L2={rat_rel:.3e}");
        assert!(rat_rel < 1e-5, "rational_top6_bwd FD rel_l2={rat_rel}");

        // Aux-loss-free bias clamping [-512, 512]
        let mut c1 = [0u32; MOE_2I_SIZE];
        let mut c2 = [0u32; MOE_2I_SIZE];
        c1[0] = 10_000;
        c2[119] = 10_000;
        for _ in 0..2000 {
            router.update_bias(&c1, &c2, 1.0);
        }
        assert_eq!(router.b1[0], -512.0);
        assert_eq!(router.b1[1], 512.0);
        assert_eq!(router.b2[119], -512.0);
        assert_eq!(router.b2[0], 512.0);
    }

    #[test]
    fn stage3c_quat_left_mul_blocks_inverse_and_norm_preservation() {
        let cb = Hopf2ICodebook::build();
        let v: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.27 - 3.0).cos()).collect();
        let v_norm2: f32 = v.iter().map(|&x| x * x).sum();
        for i in 0..MOE_2I_SIZE {
            let q = cb.quats_f32[i];
            let q_inv = quat_conj(q);
            let rot = quat_left_mul_blocks(q, &v);
            let rot_norm2: f32 = rot.iter().map(|&x| x * x).sum();
            assert!(
                (rot_norm2 - v_norm2).abs() < 1e-4,
                "norm mismatch at i={i}: {rot_norm2} vs {v_norm2}"
            );
            let back = quat_left_mul_blocks(q_inv, &rot);
            for k in 0..64 {
                assert!(
                    (back[k] - v[k]).abs() < 1e-6,
                    "L(q^-1)L(q)v != v at i={i}, k={k}: {} vs {}",
                    back[k],
                    v[k]
                );
            }
        }
    }

    fn rel_l2(an: &[f32], fd: &[f32]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&a, &f) in an.iter().zip(fd.iter()) {
            let d = (a as f64) - (f as f64);
            num += d * d;
            den += (a as f64) * (a as f64);
        }
        (num / den.max(1e-30)).sqrt()
    }

    #[test]
    fn stage3c_moe_2i2i_exact_fd_gradcheck_all_5_gradients() {
        let d_model = 16usize;
        let micro_inter = 64usize;
        let mut moe = MoE2I2IExact::zeros(d_model, micro_inter).unwrap();
        let mut rng = Lcg(0x3C3C_FEED_1234);

        let pairs = [(3usize, 11usize), (17, 42), (55, 79), (88, 5), (101, 118), (0, 63)];
        let weights = [0.28f32, 0.22, 0.18, 0.14, 0.11, 0.07];

        for i in 0..MOE_2I_SIZE {
            for v in &mut moe.w_base_up[i] {
                *v = rng.next_f32() * 0.4;
            }
            for v in &mut moe.w_delta_up[i] {
                *v = rng.next_f32() * 0.4;
            }
            for v in &mut moe.w_base_dn[i] {
                *v = rng.next_f32() * 0.4;
            }
            for v in &mut moe.w_delta_dn[i] {
                *v = rng.next_f32() * 0.4;
            }
        }
        // Positive bias on w_base_up row entries keeps ReLU pre-activations away from the 0 kink
        for &(i1, _) in &pairs {
            for c in 0..micro_inter {
                moe.w_base_up[i1][c * d_model] += 2.0;
            }
        }

        let mut x: Vec<f32> = (0..d_model).map(|_| rng.next_f32() * 0.6).collect();
        x[0] = 1.25;
        let dy: Vec<f32> = (0..d_model).map(|_| rng.next_f32() * 0.9).collect();

        // Sanity check f32 forward runs
        let _y_f32 = moe.forward_selected(&x, &pairs, &weights);
        let bwd = moe.moe_2i2i_bwd_exact(&x, &pairs, &weights, &dy);

        // Exact f64 forward oracle eliminates f32 catastrophic cancellation in FD quotients
        let qmul_f64 = |q: [f32; 4], v: &[f64]| -> Vec<f64> {
            let [q0, q1, q2, q3] = [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64];
            let mut out = vec![0.0f64; v.len()];
            for b in 0..(v.len() / 4) {
                let o = b * 4;
                let [v0, v1, v2, v3] = [v[o], v[o + 1], v[o + 2], v[o + 3]];
                out[o] = q0 * v0 - q1 * v1 - q2 * v2 - q3 * v3;
                out[o + 1] = q1 * v0 + q0 * v1 - q3 * v2 + q2 * v3;
                out[o + 2] = q2 * v0 + q3 * v1 + q0 * v2 - q1 * v3;
                out[o + 3] = q3 * v0 - q2 * v1 + q1 * v2 + q0 * v3;
            }
            out
        };
        let mut w_bu: Vec<Vec<f64>> = moe.w_base_up.iter().map(|v| v.iter().map(|&x| x as f64).collect()).collect();
        let mut w_du: Vec<Vec<f64>> = moe.w_delta_up.iter().map(|v| v.iter().map(|&x| x as f64).collect()).collect();
        let mut w_bd: Vec<Vec<f64>> = moe.w_base_dn.iter().map(|v| v.iter().map(|&x| x as f64).collect()).collect();
        let mut w_dd: Vec<Vec<f64>> = moe.w_delta_dn.iter().map(|v| v.iter().map(|&x| x as f64).collect()).collect();
        let mut w_f64: Vec<f64> = weights.iter().map(|&w| w as f64).collect();
        let mut x_f64: Vec<f64> = x.iter().map(|&v| v as f64).collect();

        let eval_loss_f64 = |bu: &[Vec<f64>], du: &[Vec<f64>], bd: &[Vec<f64>], dd: &[Vec<f64>], xv: &[f64], wv: &[f64]| -> f64 {
            let s = INV_SQRT2_F32 as f64;
            let mut y = vec![0.0f64; d_model];
            for (&(i1, i2), &w) in pairs.iter().zip(wv.iter()) {
                let mut u_base = vec![0.0f64; micro_inter];
                let mut u_delta = vec![0.0f64; micro_inter];
                for r in 0..micro_inter {
                    let row = r * d_model;
                    let mut sb = 0.0f64;
                    let mut sd = 0.0f64;
                    for c in 0..d_model {
                        sb += bu[i1][row + c] * xv[c];
                        sd += du[i2][row + c] * xv[c];
                    }
                    u_base[r] = sb;
                    u_delta[r] = sd;
                }
                let r_delta = qmul_f64(moe.quats[i2], &u_delta);
                let hid: Vec<f64> = (0..micro_inter)
                    .map(|k| {
                        let pre = s * (u_base[k] + r_delta[k]);
                        if pre > 0.0 { pre } else { 0.0 }
                    })
                    .collect();
                let d_rot = qmul_f64(moe.quats_inv[i2], &hid);
                for r in 0..d_model {
                    let row = r * micro_inter;
                    let mut zb = 0.0f64;
                    let mut zd = 0.0f64;
                    for c in 0..micro_inter {
                        zb += bd[i1][row + c] * hid[c];
                        zd += dd[i2][row + c] * d_rot[c];
                    }
                    y[r] += w * s * (zb + zd);
                }
            }
            y.iter().zip(dy.iter()).map(|(&a, &b)| a * (b as f64)).sum()
        };

        let eps = 1e-5f64;

        // 1. dx
        let mut fd_x = vec![0.0f32; d_model];
        for c in 0..d_model {
            let orig = x_f64[c];
            x_f64[c] = orig + eps;
            let lp = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
            x_f64[c] = orig - eps;
            let lm = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
            x_f64[c] = orig;
            fd_x[c] = ((lp - lm) / (2.0 * eps)) as f32;
        }
        assert!(rel_l2(&bwd.dx, &fd_x) < 1e-6, "dx rel_l2={}", rel_l2(&bwd.dx, &fd_x));

        // 2..5. w_base_up, w_delta_up, w_base_dn, w_delta_dn across active expert slots
        let mut an_bu = Vec::new();
        let mut fd_bu = Vec::new();
        let mut an_du = Vec::new();
        let mut fd_du = Vec::new();
        let mut an_bd = Vec::new();
        let mut fd_bd = Vec::new();
        let mut an_dd = Vec::new();
        let mut fd_dd = Vec::new();

        for &(i1, i2) in &pairs {
            for idx in (0..micro_inter * d_model).step_by(31) {
                let o1 = w_bu[i1][idx];
                w_bu[i1][idx] = o1 + eps;
                let lp1 = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
                w_bu[i1][idx] = o1 - eps;
                let lm1 = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
                w_bu[i1][idx] = o1;
                an_bu.push(bwd.dw_base_up[i1][idx]);
                fd_bu.push(((lp1 - lm1) / (2.0 * eps)) as f32);

                let o2 = w_du[i2][idx];
                w_du[i2][idx] = o2 + eps;
                let lp2 = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
                w_du[i2][idx] = o2 - eps;
                let lm2 = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
                w_du[i2][idx] = o2;
                an_du.push(bwd.dw_delta_up[i2][idx]);
                fd_du.push(((lp2 - lm2) / (2.0 * eps)) as f32);
            }
            for idx in (0..d_model * micro_inter).step_by(31) {
                let o3 = w_bd[i1][idx];
                w_bd[i1][idx] = o3 + eps;
                let lp3 = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
                w_bd[i1][idx] = o3 - eps;
                let lm3 = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
                w_bd[i1][idx] = o3;
                an_bd.push(bwd.dw_base_dn[i1][idx]);
                fd_bd.push(((lp3 - lm3) / (2.0 * eps)) as f32);

                let o4 = w_dd[i2][idx];
                w_dd[i2][idx] = o4 + eps;
                let lp4 = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
                w_dd[i2][idx] = o4 - eps;
                let lm4 = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
                w_dd[i2][idx] = o4;
                an_dd.push(bwd.dw_delta_dn[i2][idx]);
                fd_dd.push(((lp4 - lm4) / (2.0 * eps)) as f32);
            }
        }

        let mut fd_w = vec![0.0f32; pairs.len()];
        for s in 0..pairs.len() {
            let ow = w_f64[s];
            w_f64[s] = ow + eps;
            let lp = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
            w_f64[s] = ow - eps;
            let lm = eval_loss_f64(&w_bu, &w_du, &w_bd, &w_dd, &x_f64, &w_f64);
            w_f64[s] = ow;
            fd_w[s] = ((lp - lm) / (2.0 * eps)) as f32;
        }
        let r_w = rel_l2(&bwd.d_weights, &fd_w);
        let r_x = rel_l2(&bwd.dx, &fd_x);
        let r_bu = rel_l2(&an_bu, &fd_bu);
        let r_du = rel_l2(&an_du, &fd_du);
        let r_bd = rel_l2(&an_bd, &fd_bd);
        let r_dd = rel_l2(&an_dd, &fd_dd);
        println!(
            "MOE_2I2I_FD_REL_L2 dx={r_x:.3e} bu={r_bu:.3e} du={r_du:.3e} bd={r_bd:.3e} dd={r_dd:.3e} dw={r_w:.3e}"
        );
        assert!(r_w < 1e-5, "d_weights rel_l2={r_w}");
        assert!(r_x < 1e-5, "dx rel_l2={r_x}");
        assert!(r_bu < 1e-5, "dw_base_up rel_l2={r_bu}");
        assert!(r_du < 1e-5, "dw_delta_up rel_l2={r_du}");
        assert!(r_bd < 1e-5, "dw_base_dn rel_l2={r_bd}");
        assert!(r_dd < 1e-5, "dw_delta_dn rel_l2={r_dd}");
    }

    #[test]
    fn stage3c_moe_2i2i_rot_up_q15_and_forward_selected_q15_unitary() {
        let d_model = 16usize;
        let micro_inter = 64usize;
        let moe = MoE2I2IExact::zeros(d_model, micro_inter).unwrap();
        let pairs = [(0usize, 1usize), (3, 7)];
        let w_q15 = [16_384i32, 16_384i32];
        let mut w_bu = vec![vec![0i8; micro_inter * d_model]; MOE_2I_SIZE];
        let mut w_du = vec![vec![0i8; micro_inter * d_model]; MOE_2I_SIZE];
        let mut w_bd = vec![vec![0i8; d_model * micro_inter]; MOE_2I_SIZE];
        let mut w_dd = vec![vec![0i8; d_model * micro_inter]; MOE_2I_SIZE];
        for &(i1, i2) in &pairs {
            for k in 0..micro_inter * d_model {
                w_bu[i1][k] = ((k % 15) as i8) + 2;
                w_du[i2][k] = ((k % 11) as i8) - 3;
            }
            for k in 0..d_model * micro_inter {
                w_bd[i1][k] = ((k % 9) as i8) + 1;
                w_dd[i2][k] = ((k % 7) as i8) - 2;
            }
        }
        let x: Vec<i32> = (0..d_model).map(|i| ((i as i32) * 17) - 90).collect();
        let out = moe.forward_selected_q15(&x, &pairs, &w_q15, &w_bu, &w_du, &w_bd, &w_dd, 1024, 512);
        assert_eq!(out.len(), d_model);
        assert!(out.iter().any(|&v| v != 0));

        // Direct rot_up_q15 invariant check for identity quaternion (2^15, 0, 0, 0):
        // ((u_base + u_delta) * INV_SQRT2_Q15) >> 31
        let ub = vec![1i64 << 25; 8];
        let ud = vec![1i64 << 25; 8];
        let (h, hqb, hqd) = MoE2I2IExact::rot_up_q15(moe.quats_q15[0], &ub, &ud);
        for k in 0..8 {
            let expected = (((ub[k] + ud[k]) * INV_SQRT2_Q15) >> 31) as i32;
            assert_eq!(h[k], expected);
            assert_eq!(hqb[k], hqd[k]);
        }

        // Base-only mode (c_delta_q15 == 0) must ignore u_delta completely
        let ud_wild = vec![1i64 << 28; 8];
        let (hb_only, _, _) = MoE2I2IExact::rot_up_q15_scaled(moe.quats_q15[17], &ub, &ud_wild, 32_768, 0);
        for k in 0..8 {
            let expected = ((ub[k] * 32_768) >> 31) as i32;
            assert_eq!(hb_only[k], expected);
        }
    }

    #[test]
    fn stage3c_moe_2i2i_route_q12_determinism_ties_and_rational_bounds() {
        let ro_dim = 64usize;
        let half = ro_dim / 2;
        let mut rng = Lcg(0x0212_1012_2026);
        let w_r1: Vec<f32> = (0..MOE_2I_SIZE * half).map(|_| rng.next_f32() * 0.5).collect();
        let w_r2: Vec<f32> = (0..MOE_2I_SIZE * half).map(|_| rng.next_f32() * 0.5).collect();
        let b1: Vec<f32> = (0..MOE_2I_SIZE).map(|i| (i as f32 - 60.0) * 0.01).collect();
        let b2: Vec<f32> = (0..MOE_2I_SIZE).map(|i| (60.0 - i as f32) * 0.01).collect();
        let blk = MoE2I2IBlockParams::from_f32(ro_dim, &w_r1, &w_r2, &b1, &b2).unwrap();
        let params = MoE2I2IParams {
            version: 1,
            ro_dim: ro_dim as u32,
            micro_inter: 64,
            c_base_q15: INV_SQRT2_Q15 as u32,
            c_delta_q15: INV_SQRT2_Q15 as u32,
            blocks: vec![blk.clone()],
        };
        assert!(params.validate(1, 64).is_ok());
        assert_eq!(MoE2I2IParams::trailer_bytes(1, ro_dim), 24 + (240 * 64 + 960));

        let h_i8: Vec<i8> = (0..ro_dim).map(|j| (((j as i32 * 7) % 15) - 7) as i8).collect();
        let r1 = moe_2i2i_route_q12(&blk, &h_i8);
        let r2 = moe_2i2i_route_q12(&blk, &h_i8);
        assert_eq!(r1, r2);
        let sum_w: i32 = r1.weights_q15.iter().sum();
        assert!(sum_w > 0 && sum_w <= Q15_ONE);
        assert!(r1.weights_q15.iter().all(|&w| w > 0 && w <= 16_384));

        // Exact lowest-index tie-breaking when weights and biases are all zero
        let zero_blk = MoE2I2IBlockParams::zeros(ro_dim).unwrap();
        let r_tie = moe_2i2i_route_q12(&zero_blk, &h_i8);
        assert_eq!(
            r_tie.pairs,
            [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]
        );
    }
}

/// Pure-integer per-block parameters for Product-Key `2I × 2I` routing (`Q12` weights & biases, zero floats).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoE2I2IBlockParams {
    pub ro_dim: usize,
    pub w_r1_q12: Vec<i16>, // [120 * (ro_dim / 2)]
    pub w_r2_q12: Vec<i16>, // [120 * (ro_dim / 2)]
    pub b1_q12: Vec<i32>,   // [120]
    pub b2_q12: Vec<i32>,   // [120]
}

impl MoE2I2IBlockParams {
    pub fn zeros(ro_dim: usize) -> Result<Self, String> {
        if ro_dim == 0 || ro_dim % 2 != 0 {
            return Err(format!("MoE2I2IBlockParams ro_dim ({ro_dim}) must be non-zero even"));
        }
        let half = ro_dim / 2;
        Ok(Self {
            ro_dim,
            w_r1_q12: vec![0i16; MOE_2I_SIZE * half],
            w_r2_q12: vec![0i16; MOE_2I_SIZE * half],
            b1_q12: vec![0i32; MOE_2I_SIZE],
            b2_q12: vec![0i32; MOE_2I_SIZE],
        })
    }

    pub fn from_f32(
        ro_dim: usize,
        w_r1: &[f32],
        w_r2: &[f32],
        b1: &[f32],
        b2: &[f32],
    ) -> Result<Self, String> {
        if ro_dim == 0 || ro_dim % 2 != 0 {
            return Err(format!("MoE2I2IBlockParams ro_dim ({ro_dim}) must be non-zero even"));
        }
        let half = ro_dim / 2;
        if w_r1.len() != MOE_2I_SIZE * half || w_r2.len() != MOE_2I_SIZE * half {
            return Err("MoE2I2IBlockParams::from_f32 router weight len mismatch".to_string());
        }
        if b1.len() != MOE_2I_SIZE || b2.len() != MOE_2I_SIZE {
            return Err("MoE2I2IBlockParams::from_f32 router bias len mismatch".to_string());
        }
        let q12_i16 = |v: f32| -> i16 {
            ((v as f64) * 4096.0).round().clamp(-32_767.0, 32_767.0) as i16
        };
        let q12_i32 = |v: f32| -> i32 {
            ((v as f64) * 4096.0)
                .round()
                .clamp(i32::MIN as f64, i32::MAX as f64) as i32
        };
        Ok(Self {
            ro_dim,
            w_r1_q12: w_r1.iter().map(|&v| q12_i16(v)).collect(),
            w_r2_q12: w_r2.iter().map(|&v| q12_i16(v)).collect(),
            b1_q12: b1.iter().map(|&v| q12_i32(v)).collect(),
            b2_q12: b2.iter().map(|&v| q12_i32(v)).collect(),
        })
    }

    pub fn validate(&self, block_idx: usize) -> Result<(), String> {
        if self.ro_dim == 0 || self.ro_dim % 2 != 0 {
            return Err(format!(
                "moe_2i2i block {block_idx}: ro_dim ({}) must be non-zero even",
                self.ro_dim
            ));
        }
        let half = self.ro_dim / 2;
        if self.w_r1_q12.len() != MOE_2I_SIZE * half || self.w_r2_q12.len() != MOE_2I_SIZE * half {
            return Err(format!("moe_2i2i block {block_idx}: w_r1/w_r2 length mismatch"));
        }
        if self.b1_q12.len() != MOE_2I_SIZE || self.b2_q12.len() != MOE_2I_SIZE {
            return Err(format!("moe_2i2i block {block_idx}: b1/b2 length mismatch"));
        }
        Ok(())
    }
}

/// Container-level pure-integer parameters for `--moe-2i2i` (`UORL v10` trailer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoE2I2IParams {
    pub version: u32,
    pub ro_dim: u32,
    pub micro_inter: u32,
    pub c_base_q15: u32,
    pub c_delta_q15: u32,
    pub blocks: Vec<MoE2I2IBlockParams>,
}

impl MoE2I2IParams {
    pub const fn trailer_bytes(num_blocks: usize, ro_dim: usize) -> u64 {
        24u64 + (num_blocks as u64) * (240u64 * (ro_dim as u64) + 960u64)
    }

    pub fn validate(&self, num_blocks: usize, expert_inter: usize) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!("moe_2i2i unsupported version {}", self.version));
        }
        if self.ro_dim == 0 || self.ro_dim % 2 != 0 {
            return Err(format!("moe_2i2i bad ro_dim {}", self.ro_dim));
        }
        if self.micro_inter as usize != expert_inter
            || self.micro_inter == 0
            || self.micro_inter % 4 != 0
        {
            return Err(format!(
                "moe_2i2i micro_inter {} != expert_inter {expert_inter}",
                self.micro_inter
            ));
        }
        if self.c_base_q15 > 32_768 || self.c_delta_q15 > 32_768 {
            return Err(format!(
                "moe_2i2i c_base_q15={} / c_delta_q15={} > 32768",
                self.c_base_q15, self.c_delta_q15
            ));
        }
        if self.blocks.len() != num_blocks {
            return Err(format!(
                "moe_2i2i blocks {} != num_blocks {num_blocks}",
                self.blocks.len()
            ));
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            if blk.ro_dim != self.ro_dim as usize {
                return Err(format!(
                    "moe_2i2i block {b}: ro_dim {} != {}",
                    blk.ro_dim, self.ro_dim
                ));
            }
            blk.validate(b)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoE2I2IRouteQ12 {
    pub pairs: [(usize, usize); MOE_2I2I_ACTIVE_K],
    pub sel_q12: [i64; MOE_2I2I_ACTIVE_K],
    pub aff_q12: [i64; MOE_2I2I_ACTIVE_K],
    pub weights_q15: [i32; MOE_2I2I_ACTIVE_K],
}

#[inline]
fn select_top4_i64(scores: &[i64; MOE_2I_SIZE]) -> [(usize, i64); MOE_2I2I_TOP_K1] {
    let mut best = [(usize::MAX, i64::MIN); MOE_2I2I_TOP_K1];
    for (idx, &sc) in scores.iter().enumerate() {
        for slot in 0..MOE_2I2I_TOP_K1 {
            if sc > best[slot].1 || (sc == best[slot].1 && idx < best[slot].0) {
                for j in (slot + 1..MOE_2I2I_TOP_K1).rev() {
                    best[j] = best[j - 1];
                }
                best[slot] = (idx, sc);
                break;
            }
        }
    }
    best
}

/// Pure-integer Product-Key `2I × 2I` router (zero floats!):
/// `sqrt_half_q8 = isqrt_u64((half as u64) << 16)`, `denom = 3 * sqrt_half_q8`,
/// `raw_q12[side][i] = (dot_i64 << 8) / denom`, `sel_q12 = raw_q12 + b_q12`,
/// top-`4 × 4` -> top-`6`, pure-integer rational Q15 weights.
pub fn moe_2i2i_route_q12(blk: &MoE2I2IBlockParams, h_i8: &[i8]) -> MoE2I2IRouteQ12 {
    let ro_dim = blk.ro_dim;
    let half = ro_dim / 2;
    assert!(h_i8.len() >= ro_dim, "h_i8 len {} < ro_dim {ro_dim}", h_i8.len());
    let sqrt_half_q8 = isqrt_u64((half as u64) << 16) as i64;
    let denom = 3 * sqrt_half_q8.max(1);

    let mut raw0 = [0i64; MOE_2I_SIZE];
    let mut raw1 = [0i64; MOE_2I_SIZE];
    let mut sel0 = [0i64; MOE_2I_SIZE];
    let mut sel1 = [0i64; MOE_2I_SIZE];

    let h0 = &h_i8[..half];
    let h1 = &h_i8[half..ro_dim];
    for i in 0..MOE_2I_SIZE {
        let off = i * half;
        let mut d0 = 0i64;
        let mut d1 = 0i64;
        for j in 0..half {
            d0 += (blk.w_r1_q12[off + j] as i64) * (h0[j] as i64);
            d1 += (blk.w_r2_q12[off + j] as i64) * (h1[j] as i64);
        }
        raw0[i] = (d0 << 8) / denom;
        raw1[i] = (d1 << 8) / denom;
        sel0[i] = raw0[i] + (blk.b1_q12[i] as i64);
        sel1[i] = raw1[i] + (blk.b2_q12[i] as i64);
    }

    let top0 = select_top4_i64(&sel0);
    let top1 = select_top4_i64(&sel1);

    let mut best_pairs = [((usize::MAX, usize::MAX), i64::MIN); MOE_2I2I_ACTIVE_K];
    for &(i1, s1) in &top0 {
        for &(i2, s2) in &top1 {
            let sc = s1 + s2;
            let pair = (i1, i2);
            for slot in 0..MOE_2I2I_ACTIVE_K {
                if sc > best_pairs[slot].1
                    || (sc == best_pairs[slot].1 && pair < best_pairs[slot].0)
                {
                    for j in (slot + 1..MOE_2I2I_ACTIVE_K).rev() {
                        best_pairs[j] = best_pairs[j - 1];
                    }
                    best_pairs[slot] = (pair, sc);
                    break;
                }
            }
        }
    }

    let mut pairs = [(0usize, 0usize); MOE_2I2I_ACTIVE_K];
    let mut sel_q12 = [0i64; MOE_2I2I_ACTIVE_K];
    let mut aff_q12 = [0i64; MOE_2I2I_ACTIVE_K];
    let mut aff_sum = 0i64;
    for k in 0..MOE_2I2I_ACTIVE_K {
        let (i1, i2) = best_pairs[k].0;
        pairs[k] = (i1, i2);
        sel_q12[k] = best_pairs[k].1;
        let aff = raw0[i1] + raw1[i2];
        aff_q12[k] = aff;
        aff_sum += aff;
    }

    let mean_q12 = aff_sum / (MOE_2I2I_ACTIVE_K as i64);
    let mut u_q16 = [0i64; MOE_2I2I_ACTIVE_K];
    let mut sum_u_q16 = 0i64;
    for k in 0..MOE_2I2I_ACTIVE_K {
        let z_q8 = ((aff_q12[k] - mean_q12) >> 4).clamp(-512, 512);
        let uk = (4i64 << 16) + (z_q8 << 9) + ((z_q8 * z_q8) >> 1);
        u_q16[k] = uk;
        sum_u_q16 += uk;
    }
    let mut weights_q15 = [0i32; MOE_2I2I_ACTIVE_K];
    for k in 0..MOE_2I2I_ACTIVE_K {
        weights_q15[k] = ((u_q16[k] * (Q15_ONE as i64)) / sum_u_q16) as i32;
    }

    MoE2I2IRouteQ12 {
        pairs,
        sel_q12,
        aff_q12,
        weights_q15,
    }
}
