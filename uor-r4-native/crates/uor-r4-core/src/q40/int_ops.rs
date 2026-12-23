//! Exact pure-integer primitives for `UORQ40` serving (ZERO float matmul, ZERO softmax,
//! ZERO `expf`/`sqrtf` in hot loops). Shared verbatim by Rust CPU, CUDA SM 8.9, and Browser
//! WASM SIMD128.

use crate::q40::format::ScaleQ;
use crate::q40::{Q16_ONE, UORQ40_FWHT_SEED};

/// SplitMix64 PRNG — matches `uor_q40_export.cpp` & `q40_serve.cu` & `uorQ40Wasm.ts`.
#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn make_rademacher_signs(n: usize, seed: u64) -> Vec<i8> {
    let mut st = seed;
    let mut s = Vec::with_capacity(n);
    for _ in 0..n {
        s.push(if (splitmix64(&mut st) & 1) != 0 { 1 } else { -1 });
    }
    s
}

/// Pure-integer normalized FWHT on `i64` buffer (`len` must be a power of 2).
/// Divides by 2 every pair of stages (`>> 1` arithmetic shift), and multiplies by Q15
/// `round(32768 / sqrt(2)) = 23170` once if `log2(len)` is odd.
/// Identical across Rust CPU, CUDA SM 8.9, and Browser WASM SIMD128.
pub fn fwht_i64_inplace(x: &mut [i64], signs: &[i8]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    debug_assert_eq!(signs.len(), n);
    for i in 0..n {
        x[i] *= signs[i] as i64;
    }
    let mut stage = 0usize;
    let mut len = 1usize;
    while len < n {
        let step = len << 1;
        let mut i = 0;
        while i < n {
            for j in 0..len {
                let a = x[i + j];
                let b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
            i += step;
        }
        stage += 1;
        if stage % 2 == 0 {
            for v in x.iter_mut() {
                *v >>= 1;
            }
        }
        len <<= 1;
    }
    if stage % 2 == 1 {
        for v in x.iter_mut() {
            *v = (*v * 23_170) >> 15;
        }
    }
}

/// Bit-plane representation of signed `i8` activations `[-127, +127]` in 64-element lanes.
/// Each lane has 7 positive magnitude planes (`pos[0..7]`) and 7 negative planes (`neg[0..7]`).
#[derive(Clone, Debug)]
pub struct ActBitPlanes64 {
    pub k: usize,
    pub max_abs: i64, // exact integer max |x_fwht| in Q16 units
    pub pos: Vec<[u64; 7]>,
    pub neg: Vec<[u64; 7]>,
}

impl ActBitPlanes64 {
    pub fn from_q16(x_q16: &[i32], signs: Option<&[i8]>) -> Self {
        let k = x_q16.len();
        debug_assert_eq!(k % 64, 0);
        let mut buf: Vec<i64> = x_q16.iter().map(|&v| v as i64).collect();
        if let Some(s) = signs {
            fwht_i64_inplace(&mut buf, s);
        }
        let mut max_abs = 0i64;
        for &v in &buf {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        let n_lanes = k / 64;
        let mut pos = vec![[0u64; 7]; n_lanes];
        let mut neg = vec![[0u64; 7]; n_lanes];
        if max_abs > 0 {
            for lane in 0..n_lanes {
                let base = lane * 64;
                for bit_i in 0..64 {
                    let v = buf[base + bit_i];
                    // Symmetric round-toward-zero / nearest integer in [-127, +127]
                    let q = (((v.abs() as i128) * 127 + (max_abs as i128 / 2)) / (max_abs as i128))
                        .min(127) as u32;
                    let mask = 1u64 << bit_i;
                    if v >= 0 {
                        for b in 0..7 {
                            if (q & (1u32 << b)) != 0 {
                                pos[lane][b] |= mask;
                            }
                        }
                    } else {
                        for b in 0..7 {
                            if (q & (1u32 << b)) != 0 {
                                neg[lane][b] |= mask;
                            }
                        }
                    }
                }
            }
        }
        Self {
            k,
            max_abs,
            pos,
            neg,
        }
    }
}

/// Apply exact power-of-2 shift `(val << shift)` or `(val >> -shift)` in `i64` (saturating safely).
#[inline]
pub fn shift_i64(val: i64, shift: i32) -> i64 {
    if shift >= 0 {
        let s = shift.min(62) as u32;
        val.wrapping_shl(s)
    } else {
        let r = (-shift).min(63) as u32;
        val >> r
    }
}

/// Pillar 1: Exact bitwise `AND + POPCNT + bit-shift` dot product for `INT4_BP_G64` row.
/// Returns Q16 `i32` output (zero floating-point matmul!).
///
/// Layout per 64-weight group (36 B): `[w_sign: u64, w_b0: u64, w_b1: u64, w_b2: u64, ScaleQ(4)]`.
pub fn dot_int4_bp_g64_row(act: &ActBitPlanes64, row_bytes: &[u8]) -> i32 {
    if act.max_abs == 0 {
        return 0;
    }
    let n_groups = act.k / 64;
    debug_assert_eq!(row_bytes.len(), n_groups * 36);
    // Accumulate scaled group sums in Q28 fixed-point (`i128` for overflow immunity across all shifts).
    let mut acc_q28: i128 = 0;
    for g in 0..n_groups {
        let off = g * 36;
        let w_sign = u64::from_le_bytes(row_bytes[off..off + 8].try_into().unwrap());
        let w_b0 = u64::from_le_bytes(row_bytes[off + 8..off + 16].try_into().unwrap());
        let w_b1 = u64::from_le_bytes(row_bytes[off + 16..off + 24].try_into().unwrap());
        let w_b2 = u64::from_le_bytes(row_bytes[off + 24..off + 32].try_into().unwrap());
        let sq = ScaleQ::from_le_bytes(&row_bytes[off + 32..off + 36]);
        if sq.mant == 0 {
            continue;
        }
        let xp = &act.pos[g];
        let xn = &act.neg[g];
        let w_planes = [w_b0, w_b1, w_b2];
        let mut g_dot: i64 = 0;
        for m in 0..3 {
            let wm = w_planes[m];
            let wp = (!w_sign) & wm;
            let wn = w_sign & wm;
            let mut m_dot: i64 = 0;
            for b in 0..7 {
                let c = (xp[b] & wp).count_ones() as i64
                    - (xp[b] & wn).count_ones() as i64
                    - (xn[b] & wp).count_ones() as i64
                    + (xn[b] & wn).count_ones() as i64;
                m_dot += c << b;
            }
            g_dot += m_dot << m;
        }
        // w_hat = w_q * sq.mant * 2^(sq.shift). Target scale: Q28 (`2^28`).
        let prod = (g_dot as i128) * (sq.mant as i128);
        let sh = sq.shift as i32 + 28;
        acc_q28 += if sh >= 0 {
            prod << sh.min(60)
        } else {
            prod >> (-sh).min(120)
        };
    }
    // Multiply by act.max_abs (already Q16) / (127 * 2^28) -> Q16 result.
    let num = acc_q28 * (act.max_abs as i128);
    let den = 127i128;
    let q28 = num / den;
    let q16 = q28 >> 28;
    q16.clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

/// Pillar 1: Exact bitwise `AND + POPCNT + bit-shift` dot product for `TERNARY_BP_G256` (`Z/256Z`) row.
/// Layout per 256-weight group (68 B): `[pos[4]: u64, neg[4]: u64, ScaleQ(4)]`.
pub fn dot_ternary_bp_g256_row(act: &ActBitPlanes64, row_bytes: &[u8]) -> i32 {
    if act.max_abs == 0 {
        return 0;
    }
    let n_groups = act.k / 256;
    debug_assert_eq!(row_bytes.len(), n_groups * 68);
    let mut acc_q28: i128 = 0;
    for g in 0..n_groups {
        let off = g * 68;
        let sq = ScaleQ::from_le_bytes(&row_bytes[off + 64..off + 68]);
        if sq.mant == 0 {
            continue;
        }
        let mut g_dot: i64 = 0;
        for c4 in 0..4 {
            let lane = g * 4 + c4;
            let wp = u64::from_le_bytes(row_bytes[off + c4 * 8..off + c4 * 8 + 8].try_into().unwrap());
            let wn = u64::from_le_bytes(
                row_bytes[off + 32 + c4 * 8..off + 32 + c4 * 8 + 8]
                    .try_into()
                    .unwrap(),
            );
            let xp = &act.pos[lane];
            let xn = &act.neg[lane];
            for b in 0..7 {
                let c = (xp[b] & wp).count_ones() as i64
                    - (xp[b] & wn).count_ones() as i64
                    - (xn[b] & wp).count_ones() as i64
                    + (xn[b] & wn).count_ones() as i64;
                g_dot += c << b;
            }
        }
        let prod = (g_dot as i128) * (sq.mant as i128);
        let sh = sq.shift as i32 + 28;
        acc_q28 += if sh >= 0 {
            prod << sh.min(60)
        } else {
            prod >> (-sh).min(120)
        };
    }
    let q28 = (acc_q28 * (act.max_abs as i128)) / 127i128;
    let q16 = q28 >> 28;
    q16.clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

/// Decode a single `INT4_BP_G64_RAW` row (used for `token_embd` lookup) into Q16 `i32`.
pub fn decode_int4_bp_g64_row_q16(row_bytes: &[u8], out_q16: &mut [i32]) {
    let n_groups = out_q16.len() / 64;
    debug_assert_eq!(row_bytes.len(), n_groups * 36);
    for g in 0..n_groups {
        let off = g * 36;
        let w_sign = u64::from_le_bytes(row_bytes[off..off + 8].try_into().unwrap());
        let w_b0 = u64::from_le_bytes(row_bytes[off + 8..off + 16].try_into().unwrap());
        let w_b1 = u64::from_le_bytes(row_bytes[off + 16..off + 24].try_into().unwrap());
        let w_b2 = u64::from_le_bytes(row_bytes[off + 24..off + 32].try_into().unwrap());
        let sq = ScaleQ::from_le_bytes(&row_bytes[off + 32..off + 36]);
        let sh = sq.shift as i32 + 16;
        let base = g * 64;
        for i in 0..64 {
            let mag = (((w_b0 >> i) & 1)
                | (((w_b1 >> i) & 1) << 1)
                | (((w_b2 >> i) & 1) << 2)) as i64;
            let q = if (w_sign >> i) & 1 != 0 { -mag } else { mag };
            let prod = q * (sq.mant as i64);
            out_q16[base + i] = shift_i64(prod, sh).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
    }
}

pub fn matvec_int4_bp_g64(act: &ActBitPlanes64, w_bytes: &[u8], n_out: usize, out_q16: &mut [i32]) {
    let row_b = (act.k / 64) * 36;
    debug_assert_eq!(w_bytes.len(), n_out * row_b);
    debug_assert_eq!(out_q16.len(), n_out);
    for r in 0..n_out {
        out_q16[r] = dot_int4_bp_g64_row(act, &w_bytes[r * row_b..(r + 1) * row_b]);
    }
}

pub fn matvec_ternary_bp_g256(
    act: &ActBitPlanes64,
    w_bytes: &[u8],
    n_out: usize,
    out_q16: &mut [i32],
) {
    let row_b = (act.k / 256) * 68;
    debug_assert_eq!(w_bytes.len(), n_out * row_b);
    debug_assert_eq!(out_q16.len(), n_out);
    for r in 0..n_out {
        out_q16[r] = dot_ternary_bp_g256_row(act, &w_bytes[r * row_b..(r + 1) * row_b]);
    }
}

/// Exact integer square root (`u128 -> u64`).
#[inline]
pub fn isqrt_u128(n: u128) -> u64 {
    if n < 2 {
        return n as u64;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros() + 1) / 2);
    loop {
        let nx = (x + n / x) >> 1;
        if nx >= x {
            return x as u64;
        }
        x = nx;
    }
}

/// Exact integer RMSNorm in Q16: `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * w[i]`.
pub fn rms_norm_q16(x: &[i32], w_q16: &[i32], eps_q32: u64, out: &mut [i32]) {
    let n = x.len();
    debug_assert_eq!(w_q16.len(), n);
    debug_assert_eq!(out.len(), n);
    let mut sum_sq: u128 = 0;
    for &v in x {
        let av = (v as i64).unsigned_abs() as u128;
        sum_sq += av * av;
    }
    let mean_q32 = sum_sq / (n as u128) + (eps_q32 as u128);
    let rms_q16 = isqrt_u128(mean_q32).max(1) as i128;
    for i in 0..n {
        let xn_q16 = ((x[i] as i128) << 16) / rms_q16;
        out[i] = ((xn_q16 * (w_q16[i] as i128)) >> 16)
            .clamp(i32::MIN as i128, i32::MAX as i128) as i32;
    }
}

/// Exact integer L2 norm (`build_gdn_l2_norm`): `x / sqrt(sum(x^2) + eps)`.
pub fn l2_norm_q16(x: &[i32], eps_q32: u64, out: &mut [i32]) {
    let n = x.len();
    debug_assert_eq!(out.len(), n);
    let mut sum_sq: u128 = 0;
    for &v in x {
        let av = (v as i64).unsigned_abs() as u128;
        sum_sq += av * av;
    }
    let norm_q16 = isqrt_u128(sum_sq + eps_q32 as u128).max(1) as i128;
    for i in 0..n {
        out[i] = (((x[i] as i128) << 16) / norm_q16)
            .clamp(i32::MIN as i128, i32::MAX as i128) as i32;
    }
}

/// Deterministic 257-entry piecewise-linear integer LUTs (ZERO `expf` at serving!).
/// Initialized once from exact math at startup — identical constants can be emitted for CUDA/WASM.
pub struct Q40Luts {
    pub sigmoid: [i32; 257],   // domain [-8, +8], step = 1/16 = 4096 Q16
    pub softplus: [i32; 257],  // domain [-8, +8], step = 1/16 = 4096 Q16
    pub decay_exp: [i32; 257], // domain [-12, 0], step = 12/256 = 3072 Q16
}

impl Q40Luts {
    pub fn build() -> Self {
        let mut sigmoid = [0i32; 257];
        let mut softplus = [0i32; 257];
        let mut decay_exp = [0i32; 257];
        for i in 0..=256 {
            let x = -8.0f64 + (i as f64) * (16.0 / 256.0);
            let s = 1.0 / (1.0 + (-x).exp());
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            sigmoid[i] = (s * 65536.0).round() as i32;
            softplus[i] = (sp * 65536.0).round() as i32;

            let g = -12.0f64 + (i as f64) * (12.0 / 256.0);
            decay_exp[i] = (g.exp() * 65536.0).round() as i32;
        }
        Self {
            sigmoid,
            softplus,
            decay_exp,
        }
    }

    #[inline]
    pub fn sigmoid_q16(&self, x_q16: i32) -> i32 {
        let lo = -8 * Q16_ONE;
        let hi = 8 * Q16_ONE;
        if x_q16 <= lo {
            return 0;
        }
        if x_q16 >= hi {
            return Q16_ONE;
        }
        let u = (x_q16 - lo) as u32; // [0, 16*65536 = 2^20]
        let idx = (u >> 12) as usize; // step 4096
        let frac = (u & 4095) as i64;
        let a = self.sigmoid[idx] as i64;
        let b = self.sigmoid[idx + 1] as i64;
        (a + (((b - a) * frac) >> 12)) as i32
    }

    #[inline]
    pub fn silu_q16(&self, x_q16: i32) -> i32 {
        (((x_q16 as i64) * (self.sigmoid_q16(x_q16) as i64)) >> 16) as i32
    }

    #[inline]
    pub fn softplus_q16(&self, x_q16: i32) -> i32 {
        let lo = -8 * Q16_ONE;
        let hi = 8 * Q16_ONE;
        if x_q16 <= lo {
            return 0;
        }
        if x_q16 >= hi {
            return x_q16;
        }
        let u = (x_q16 - lo) as u32;
        let idx = (u >> 12) as usize;
        let frac = (u & 4095) as i64;
        let a = self.softplus[idx] as i64;
        let b = self.softplus[idx + 1] as i64;
        (a + (((b - a) * frac) >> 12)) as i32
    }

    #[inline]
    pub fn decay_exp_q16(&self, g_q16: i32) -> i32 {
        if g_q16 >= 0 {
            return Q16_ONE;
        }
        let lo = -12 * Q16_ONE;
        if g_q16 <= lo {
            return 0;
        }
        // Range 12 * 65536 = 786432 = 256 * 3072
        let u = (g_q16 - lo) as u32;
        let idx = (u / 3072) as usize;
        let frac = (u % 3072) as i64;
        let a = self.decay_exp[idx] as i64;
        let b = self.decay_exp[idx + 1] as i64;
        (a + ((b - a) * frac) / 3072) as i32
    }

    /// Top-K MoE router normalization with ZERO float softmax (`decay_exp_q16(z_i - z_max)`).
    pub fn router_top_k_q16(&self, logits: &[i32], out_ids: &mut [usize], out_w_q16: &mut [i32]) {
        let k = out_ids.len();
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].cmp(&logits[a]).then(a.cmp(&b)));
        let zmax = logits[idx[0]];
        let mut sum: i64 = 0;
        for i in 0..k {
            out_ids[i] = idx[i];
            let w = self.decay_exp_q16(logits[idx[i]].saturating_sub(zmax));
            out_w_q16[i] = w;
            sum += w as i64;
        }
        let den = sum.max(4);
        for i in 0..k {
            out_w_q16[i] = (((out_w_q16[i] as i64) << 16) / den) as i32;
        }
    }
}

/// Zero-softmax cubic-rational QSA attention weights (L0-3S exact integer law):
/// `u_j = max(0, s_j + bias)`, `u3_j = u_j^3`, `w_j = u3_j / (Σ u3_k + 7/65536)`.
pub fn qsa_cubic_rational_q16(scores_q16: &[i32], bias_q16: i32, out_w_q16: &mut [i32]) {
    let mut sum_u3: u128 = 0;
    let mut u3_buf = vec![0u64; scores_q16.len()];
    for (j, &s) in scores_q16.iter().enumerate() {
        let u = s.saturating_add(bias_q16).max(0) as u128;
        // Clamp u <= 16.0 (1048576) to prevent overflow while keeping sharp selectivity
        let uc = u.min(16 * Q16_ONE as u128);
        let u2 = (uc * uc) >> 16;
        let u3 = ((u2 * uc) >> 16) as u64;
        u3_buf[j] = u3;
        sum_u3 += u3 as u128;
    }
    let den = sum_u3 + 7u128; // 7 / 65536 ≈ 1.07e-4
    for (j, &u3) in u3_buf.iter().enumerate() {
        out_w_q16[j] = (((u3 as u128) << 16) / den).min(Q16_ONE as u128) as i32;
    }
}

/// Precomputed Q15 RoPE cos/sin table (zero trig at serving).
pub struct RopeTableQ15 {
    pub max_ctx: usize,
    pub half_dim: usize,
    pub cos: Vec<i16>,
    pub sin: Vec<i16>,
}

impl RopeTableQ15 {
    pub fn build(max_ctx: usize, rope_dim: usize, freq_base: f64) -> Self {
        let half = rope_dim / 2;
        let mut cos = vec![0i16; max_ctx * half];
        let mut sin = vec![0i16; max_ctx * half];
        for pos in 0..max_ctx {
            for i in 0..half {
                let freq = freq_base.powf(-(2.0 * (i as f64)) / (rope_dim as f64));
                let ang = (pos as f64) * freq;
                cos[pos * half + i] = (ang.cos() * 32767.0).round() as i16;
                sin[pos * half + i] = (ang.sin() * 32767.0).round() as i16;
            }
        }
        Self {
            max_ctx,
            half_dim: half,
            cos,
            sin,
        }
    }

    /// NeoX half-rotation on `x[0..2*half_dim]`.
    #[inline]
    pub fn apply_neox_q16(&self, pos: usize, x: &mut [i32]) {
        let p = pos.min(self.max_ctx - 1);
        let h = self.half_dim;
        let base = p * h;
        for i in 0..h {
            let x0 = x[i] as i64;
            let x1 = x[i + h] as i64;
            let c = self.cos[base + i] as i64;
            let s = self.sin[base + i] as i64;
            x[i] = ((x0 * c - x1 * s) >> 15) as i32;
            x[i + h] = ((x0 * s + x1 * c) >> 15) as i32;
        }
    }

    /// Interleaved NORM rotation (pair `(2*i, 2*i+1)`).
    #[inline]
    pub fn apply_norm_q16(&self, pos: usize, x: &mut [i32]) {
        let p = pos.min(self.max_ctx - 1);
        let h = self.half_dim;
        let base = p * h;
        for i in 0..h {
            let x0 = x[2 * i] as i64;
            let x1 = x[2 * i + 1] as i64;
            let c = self.cos[base + i] as i64;
            let s = self.sin[base + i] as i64;
            x[2 * i] = ((x0 * c - x1 * s) >> 15) as i32;
            x[2 * i + 1] = ((x0 * s + x1 * c) >> 15) as i32;
        }
    }
}

/// Exact default sign cache for all power-of-2 widths in Qwen4 & micro fixture.
pub struct SignBank {
    pub s64: Vec<i8>,
    pub s128: Vec<i8>,
    pub s256: Vec<i8>,
    pub s512: Vec<i8>,
    pub s1024: Vec<i8>,
    pub s2048: Vec<i8>,
    pub s4096: Vec<i8>,
    pub s8192: Vec<i8>,
}

impl SignBank {
    pub fn new() -> Self {
        Self {
            s64: make_rademacher_signs(64, UORQ40_FWHT_SEED),
            s128: make_rademacher_signs(128, UORQ40_FWHT_SEED),
            s256: make_rademacher_signs(256, UORQ40_FWHT_SEED),
            s512: make_rademacher_signs(512, UORQ40_FWHT_SEED),
            s1024: make_rademacher_signs(1024, UORQ40_FWHT_SEED),
            s2048: make_rademacher_signs(2048, UORQ40_FWHT_SEED),
            s4096: make_rademacher_signs(4096, UORQ40_FWHT_SEED),
            s8192: make_rademacher_signs(8192, UORQ40_FWHT_SEED),
        }
    }

    pub fn get(&self, k: usize) -> &[i8] {
        match k {
            64 => &self.s64,
            128 => &self.s128,
            256 => &self.s256,
            512 => &self.s512,
            1024 => &self.s1024,
            2048 => &self.s2048,
            4096 => &self.s4096,
            8192 => &self.s8192,
            _ => panic!("unsupported FWHT width {}", k),
        }
    }
}

impl Default for SignBank {
    fn default() -> Self {
        Self::new()
    }
}

/// Exact deterministic FNV-1a 64-bit hash over `i32` slice (little-endian bytes).
pub fn fnv1a_i32(vals: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in vals {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}
