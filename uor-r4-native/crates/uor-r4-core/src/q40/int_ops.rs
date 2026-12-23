//! Exact pure-integer primitives for `UORQ40` serving (ZERO float matmul, ZERO softmax,
//! ZERO `expf`/`sqrtf` in hot loops). Shared verbatim by Rust CPU, CUDA SM 8.9, and Browser
//! WASM SIMD128.

use crate::q40::format::{decode_f16_to_mant_shift, scale_i64_f16_to_q16, ScaleQ};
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
    pub q_i8: Vec<i8>, // exact same quantized values in [-127, +127] for E8 / UOR-ADDR kernels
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
        let mut q_i8 = vec![0i8; k];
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
                        q_i8[base + bit_i] = q as i8;
                        for b in 0..7 {
                            if (q & (1u32 << b)) != 0 {
                                pos[lane][b] |= mask;
                            }
                        }
                    } else {
                        q_i8[base + bit_i] = -(q as i8);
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
            q_i8,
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

/// Exact integer E8_240 + 16 axes codebook (`[-3, +3]` coordinates, ZERO float!).
/// Must match `uor_q40_pack5gb.cpp`, CUDA SM 8.9, and Browser WASM SIMD128 byte-for-byte.
pub fn make_e8_256_i8() -> [[i8; 8]; 256] {
    let mut tab = [[0i8; 8]; 256];
    let mut idx = 0usize;
    for i in 0..8 {
        for j in (i + 1)..8 {
            for si in [-2i8, 2i8] {
                for sj in [-2i8, 2i8] {
                    tab[idx][i] = si;
                    tab[idx][j] = sj;
                    idx += 1;
                }
            }
        }
    }
    for m in 0..256u32 {
        if (m.count_ones() & 1) != 0 {
            continue;
        }
        for k in 0..8 {
            tab[idx][k] = if ((m >> k) & 1) != 0 { -1 } else { 1 };
        }
        idx += 1;
    }
    for i in 0..8 {
        for s in [-3i8, 3i8] {
            tab[idx][i] = s;
            idx += 1;
        }
    }
    debug_assert_eq!(idx, 256);
    tab
}

/// Pillar 1 (`UORQ40 v2`): Exact bitwise `AND + POPCNT + bit-shift` dot product for `INT4_BP_G256`.
/// Layout per 256-weight group (132 B): `[sign[4], b0[4], b1[4], b2[4], ScaleQ(4)]`.
pub fn dot_int4_bp_g256_row(act: &ActBitPlanes64, row_bytes: &[u8]) -> i32 {
    if act.max_abs == 0 {
        return 0;
    }
    let n_groups = act.k / 256;
    debug_assert_eq!(row_bytes.len(), n_groups * 132);
    let mut acc_q28: i128 = 0;
    for g in 0..n_groups {
        let off = g * 132;
        let sq = ScaleQ::from_le_bytes(&row_bytes[off + 128..off + 132]);
        if sq.mant == 0 {
            continue;
        }
        let mut g_dot: i64 = 0;
        for c4 in 0..4 {
            let lane = g * 4 + c4;
            let w_sign = u64::from_le_bytes(row_bytes[off + c4 * 8..off + c4 * 8 + 8].try_into().unwrap());
            let w_b0 = u64::from_le_bytes(row_bytes[off + 32 + c4 * 8..off + 32 + c4 * 8 + 8].try_into().unwrap());
            let w_b1 = u64::from_le_bytes(row_bytes[off + 64 + c4 * 8..off + 64 + c4 * 8 + 8].try_into().unwrap());
            let w_b2 = u64::from_le_bytes(row_bytes[off + 96 + c4 * 8..off + 96 + c4 * 8 + 8].try_into().unwrap());
            let xp = &act.pos[lane];
            let xn = &act.neg[lane];
            let w_planes = [w_b0, w_b1, w_b2];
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
        }
        let prod = (g_dot as i128) * (sq.mant as i128);
        let sh = sq.shift as i32 + 28;
        acc_q28 += if sh >= 0 { prod << sh.min(60) } else { prod >> (-sh).min(120) };
    }
    let q28 = (acc_q28 * (act.max_abs as i128)) / 127i128;
    (q28 >> 28).clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

/// Pillar 1 (`UORQ40 v2`): Exact bitwise `AND + POPCNT + bit-shift` dot product for `INT3_BP_G256`.
/// Layout per 256-weight group (100 B): `[sign[4], b0[4], b1[4], ScaleQ(4)]`.
pub fn dot_int3_bp_g256_row(act: &ActBitPlanes64, row_bytes: &[u8]) -> i32 {
    if act.max_abs == 0 {
        return 0;
    }
    let n_groups = act.k / 256;
    debug_assert_eq!(row_bytes.len(), n_groups * 100);
    let mut acc_q28: i128 = 0;
    for g in 0..n_groups {
        let off = g * 100;
        let sq = ScaleQ::from_le_bytes(&row_bytes[off + 96..off + 100]);
        if sq.mant == 0 {
            continue;
        }
        let mut g_dot: i64 = 0;
        for c4 in 0..4 {
            let lane = g * 4 + c4;
            let w_sign = u64::from_le_bytes(row_bytes[off + c4 * 8..off + c4 * 8 + 8].try_into().unwrap());
            let w_b0 = u64::from_le_bytes(row_bytes[off + 32 + c4 * 8..off + 32 + c4 * 8 + 8].try_into().unwrap());
            let w_b1 = u64::from_le_bytes(row_bytes[off + 64 + c4 * 8..off + 64 + c4 * 8 + 8].try_into().unwrap());
            let xp = &act.pos[lane];
            let xn = &act.neg[lane];
            let w_planes = [w_b0, w_b1];
            for m in 0..2 {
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
        }
        let prod = (g_dot as i128) * (sq.mant as i128);
        let sh = sq.shift as i32 + 28;
        acc_q28 += if sh >= 0 { prod << sh.min(60) } else { prod >> (-sh).min(120) };
    }
    let q28 = (acc_q28 * (act.max_abs as i128)) / 127i128;
    (q28 >> 28).clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

/// Pillar 2 (`UORQ40 v4`): Exact integer `E8_240 + 16 axes` dot product (66 B / 512 w = 1.03125 bpw, 0 B cb).
pub fn dot_e8_240_g512_row(act: &ActBitPlanes64, row_bytes: &[u8], e8_tab: &[[i8; 8]; 256]) -> i32 {
    if act.max_abs == 0 {
        return 0;
    }
    let n_groups = act.k / 512;
    debug_assert_eq!(row_bytes.len(), n_groups * 66);
    let mut acc_q28: i128 = 0;
    for g in 0..n_groups {
        let off = g * 66;
        let f16_bits = u16::from_le_bytes([row_bytes[off + 64], row_bytes[off + 65]]);
        let (mant, shift) = decode_f16_to_mant_shift(f16_bits);
        if mant == 0 {
            continue;
        }
        let mut g_dot: i64 = 0;
        for b in 0..64 {
            let code = row_bytes[off + b] as usize;
            let cv = &e8_tab[code];
            let xb = &act.q_i8[g * 512 + b * 8..g * 512 + b * 8 + 8];
            for j in 0..8 {
                g_dot += (xb[j] as i64) * (cv[j] as i64);
            }
        }
        let prod = (g_dot as i128) * (mant as i128);
        let sh = shift + 28;
        acc_q28 += if sh >= 0 { prod << sh.min(60) } else { prod >> (-sh).min(120) };
    }
    let q28 = (acc_q28 * (act.max_abs as i128)) / 127i128;
    (q28 >> 28).clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

pub fn matvec_e8_240_g512(
    act: &ActBitPlanes64,
    w_bytes: &[u8],
    n_out: usize,
    e8_tab: &[[i8; 8]; 256],
    out_q16: &mut [i32],
) {
    let row_b = (act.k / 512) * 66;
    for r in 0..n_out {
        out_q16[r] = dot_e8_240_g512_row(act, &w_bytes[r * row_b..(r + 1) * row_b], e8_tab);
    }
}

/// Pillar 2 (`UORQ40 v2`): Exact integer `E8_240 + 16 axes` dot product (34 B / 256 w = 1.0625 bpw).
pub fn dot_e8_240_g256_row(act: &ActBitPlanes64, row_bytes: &[u8], e8_tab: &[[i8; 8]; 256]) -> i32 {
    if act.max_abs == 0 {
        return 0;
    }
    let n_groups = act.k / 256;
    debug_assert_eq!(row_bytes.len(), n_groups * 34);
    let mut acc_q28: i128 = 0;
    for g in 0..n_groups {
        let off = g * 34;
        let f16_bits = u16::from_le_bytes([row_bytes[off + 32], row_bytes[off + 33]]);
        let (mant, shift) = decode_f16_to_mant_shift(f16_bits);
        if mant == 0 {
            continue;
        }
        let mut g_dot: i64 = 0;
        for b in 0..32 {
            let code = row_bytes[off + b] as usize;
            let cv = &e8_tab[code];
            let xb = &act.q_i8[g * 256 + b * 8..g * 256 + b * 8 + 8];
            for j in 0..8 {
                g_dot += (xb[j] as i64) * (cv[j] as i64);
            }
        }
        let prod = (g_dot as i128) * (mant as i128);
        let sh = shift + 28;
        acc_q28 += if sh >= 0 { prod << sh.min(60) } else { prod >> (-sh).min(120) };
    }
    let q28 = (acc_q28 * (act.max_abs as i128)) / 127i128;
    (q28 >> 28).clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

/// Decode a single `E8_240_G256_RAW` row (`token_embd` lookup) to exact Q16 `i32`.
pub fn decode_e8_240_g256_row_q16(row_bytes: &[u8], e8_tab: &[[i8; 8]; 256], out_q16: &mut [i32]) {
    let n_groups = out_q16.len() / 256;
    debug_assert_eq!(row_bytes.len(), n_groups * 34);
    for g in 0..n_groups {
        let off = g * 34;
        let f16_bits = u16::from_le_bytes([row_bytes[off + 32], row_bytes[off + 33]]);
        for b in 0..32 {
            let cv = &e8_tab[row_bytes[off + b] as usize];
            let dst = g * 256 + b * 8;
            for j in 0..8 {
                out_q16[dst + j] = scale_i64_f16_to_q16(cv[j] as i64, f16_bits);
            }
        }
    }
}

/// Pre-expand 64 x 16-dim `i8` centroids by `sym16` -> `64 * 16 * 16 = 16,384` `i8` table.
pub fn build_sym16_cb_16d(cb_i8: &[i8]) -> Vec<i8> {
    debug_assert_eq!(cb_i8.len(), 64 * 16);
    let mut out = vec![0i8; 64 * 16 * 16];
    for k in 0..64 {
        for s in 0..16 {
            let sg: i8 = if (s & 1) != 0 { -1 } else { 1 };
            let rev = (s & 2) != 0;
            let rot = (s >> 2) & 3;
            let dst = &mut out[(k * 16 + s) * 16..(k * 16 + s + 1) * 16];
            for j in 0..16 {
                let idx = if rev { 15 - j } else { j };
                let idx = (idx + rot * 4) & 15;
                dst[j] = sg * cb_i8[k * 16 + idx];
            }
        }
    }
    out
}

#[inline]
pub fn unpack_4_10bit(p: &[u8]) -> [usize; 4] {
    let c0 = (p[0] as usize) | (((p[1] & 0x03) as usize) << 8);
    let c1 = (((p[1] >> 2) & 0x3F) as usize) | (((p[2] & 0x0F) as usize) << 6);
    let c2 = (((p[2] >> 4) & 0x0F) as usize) | (((p[3] & 0x3F) as usize) << 4);
    let c3 = (((p[3] >> 6) & 0x03) as usize) | ((p[4] as usize) << 2);
    [c0, c1, c2, c3]
}

/// Pillar 5 (`UORQ40 v2`): Exact integer `UOR-ADDR` `M_16d_k64_sym16` dot product (22 B / 256 w = 0.6875 bpw).
pub fn dot_uor_addr_16d_k64_sym16_row(act: &ActBitPlanes64, row_bytes: &[u8], sym_cb: &[i8]) -> i32 {
    if act.max_abs == 0 {
        return 0;
    }
    let n_groups = act.k / 256;
    debug_assert_eq!(row_bytes.len(), n_groups * 22);
    let mut acc_q28: i128 = 0;
    for g in 0..n_groups {
        let off = g * 22;
        let f16_bits = u16::from_le_bytes([row_bytes[off + 20], row_bytes[off + 21]]);
        let (mant, shift) = decode_f16_to_mant_shift(f16_bits);
        if mant == 0 {
            continue;
        }
        let mut g_dot: i64 = 0;
        for q in 0..4 {
            let codes = unpack_4_10bit(&row_bytes[off + q * 5..off + q * 5 + 5]);
            for t in 0..4 {
                let b = q * 4 + t;
                let cb_off = codes[t] * 16;
                let cv = &sym_cb[cb_off..cb_off + 16];
                let xb = &act.q_i8[g * 256 + b * 16..g * 256 + b * 16 + 16];
                for j in 0..16 {
                    g_dot += (xb[j] as i64) * (cv[j] as i64);
                }
            }
        }
        let prod = (g_dot as i128) * (mant as i128);
        let sh = shift + 28;
        acc_q28 += if sh >= 0 { prod << sh.min(60) } else { prod >> (-sh).min(120) };
    }
    let q28 = (acc_q28 * (act.max_abs as i128)) / 127i128;
    (q28 >> 28).clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

pub fn matvec_int4_bp_g256(act: &ActBitPlanes64, w_bytes: &[u8], n_out: usize, out_q16: &mut [i32]) {
    let row_b = (act.k / 256) * 132;
    for r in 0..n_out {
        out_q16[r] = dot_int4_bp_g256_row(act, &w_bytes[r * row_b..(r + 1) * row_b]);
    }
}

pub fn matvec_int3_bp_g256(act: &ActBitPlanes64, w_bytes: &[u8], n_out: usize, out_q16: &mut [i32]) {
    let row_b = (act.k / 256) * 100;
    for r in 0..n_out {
        out_q16[r] = dot_int3_bp_g256_row(act, &w_bytes[r * row_b..(r + 1) * row_b]);
    }
}

pub fn matvec_e8_240_g256(
    act: &ActBitPlanes64,
    w_bytes: &[u8],
    n_out: usize,
    e8_tab: &[[i8; 8]; 256],
    out_q16: &mut [i32],
) {
    let row_b = (act.k / 256) * 34;
    for r in 0..n_out {
        out_q16[r] = dot_e8_240_g256_row(act, &w_bytes[r * row_b..(r + 1) * row_b], e8_tab);
    }
}

pub fn matvec_uor_addr_16d_k64_sym16(
    act: &ActBitPlanes64,
    w_bytes: &[u8],
    n_out: usize,
    sym_cb: &[i8],
    out_q16: &mut [i32],
) {
    let row_b = (act.k / 256) * 22;
    for r in 0..n_out {
        out_q16[r] = dot_uor_addr_16d_k64_sym16_row(act, &w_bytes[r * row_b..(r + 1) * row_b], sym_cb);
    }
}

/// Exact Barnes-Wall `BW16_4096` structural tables (`1,264 B` total, ZERO learned codebook bytes!).
/// Must match `uor_q40_pack_v3.cpp`, CUDA SM 8.9, and Browser WASM SIMD128 byte-for-byte.
pub struct Bw16Tables {
    pub rm8_pos: [[u8; 8]; 30], // 30 RM(1,4) weight-8 hyperplanes
    pub t1: [[i8; 4]; 256],     // first 256 (+-2, +-2, 0^14) Type-I pairs: [i, j, si, sj]
}

impl Bw16Tables {
    pub fn new() -> Self {
        let mut rm8_pos = [[0u8; 8]; 30];
        let mut r = 0usize;
        for a in 1..16u8 {
            for b in 0..2u8 {
                let mut np = 0usize;
                for x in 0..16u8 {
                    if (((a & x).count_ones() as u8) & 1) == b {
                        rm8_pos[r][np] = x;
                        np += 1;
                    }
                }
                debug_assert_eq!(np, 8);
                r += 1;
            }
        }
        let mut t1 = [[0i8; 4]; 256];
        let mut ti = 0usize;
        'outer: for i in 0..16i8 {
            for j in (i + 1)..16i8 {
                for si in [-2i8, 2i8] {
                    for sj in [-2i8, 2i8] {
                        if ti >= 256 {
                            break 'outer;
                        }
                        t1[ti] = [i, j, si, sj];
                        ti += 1;
                    }
                }
            }
        }
        Self { rm8_pos, t1 }
    }
}

impl Default for Bw16Tables {
    fn default() -> Self {
        Self::new()
    }
}

/// Decode a single `INT4_BP_G256_RAW` row (hot prefix of `HYBRID_INT4_E8_RAW`) to exact Q16 `i32`.
pub fn decode_int4_bp_g256_row_q16(row_bytes: &[u8], out_q16: &mut [i32]) {
    let n_groups = out_q16.len() / 256;
    debug_assert_eq!(row_bytes.len(), n_groups * 132);
    for g in 0..n_groups {
        let off = g * 132;
        let sq = ScaleQ::from_le_bytes(&row_bytes[off + 128..off + 132]);
        let sh = sq.shift as i32 + 16;
        for c4 in 0..4 {
            let w_sign = u64::from_le_bytes(row_bytes[off + c4 * 8..off + c4 * 8 + 8].try_into().unwrap());
            let w_b0 = u64::from_le_bytes(row_bytes[off + 32 + c4 * 8..off + 32 + c4 * 8 + 8].try_into().unwrap());
            let w_b1 = u64::from_le_bytes(row_bytes[off + 64 + c4 * 8..off + 64 + c4 * 8 + 8].try_into().unwrap());
            let w_b2 = u64::from_le_bytes(row_bytes[off + 96 + c4 * 8..off + 96 + c4 * 8 + 8].try_into().unwrap());
            let base = g * 256 + c4 * 64;
            for i in 0..64 {
                let mag = (((w_b0 >> i) & 1) | (((w_b1 >> i) & 1) << 1) | (((w_b2 >> i) & 1) << 2)) as i64;
                let q = if ((w_sign >> i) & 1) != 0 { -mag } else { mag };
                let prod = q * (sq.mant as i64);
                out_q16[base + i] = shift_i64(prod, sh).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            }
        }
    }
}

/// Pillar 2/5 (`UORQ40 v3`): Exact zero-multiply `BW16_4096_G512` dot product (50 B / 512 w = 0.78125 bpw).
pub fn dot_bw16_4096_g512_row(act: &ActBitPlanes64, row_bytes: &[u8], tab: &Bw16Tables) -> i32 {
    if act.max_abs == 0 {
        return 0;
    }
    let n_groups = act.k / 512;
    debug_assert_eq!(row_bytes.len(), n_groups * 50);
    let mut acc_q28: i128 = 0;
    for g in 0..n_groups {
        let off = g * 50;
        let f16_bits = u16::from_le_bytes([row_bytes[off + 48], row_bytes[off + 49]]);
        let (mant, shift) = decode_f16_to_mant_shift(f16_bits);
        if mant == 0 {
            continue;
        }
        let mut g_dot: i64 = 0;
        for p in 0..16 {
            let bp = &row_bytes[off + p * 3..off + p * 3 + 3];
            let c0 = (bp[0] as usize) | (((bp[1] & 0x0F) as usize) << 8);
            let c1 = (((bp[1] >> 4) & 0x0F) as usize) | ((bp[2] as usize) << 4);
            let codes = [c0, c1];
            for t_i in 0..2 {
                let code = codes[t_i];
                let xb = &act.q_i8[g * 512 + (p * 2 + t_i) * 16..g * 512 + (p * 2 + t_i + 1) * 16];
                if code < 3840 {
                    let r = code >> 7;
                    let m7 = (code & 127) as u32;
                    let m8 = m7 | ((m7.count_ones() & 1) << 7);
                    let pos = &tab.rm8_pos[r];
                    for t in 0..8 {
                        let xv = xb[pos[t] as usize] as i64;
                        if ((m8 >> t) & 1) != 0 {
                            g_dot -= xv;
                        } else {
                            g_dot += xv;
                        }
                    }
                } else {
                    let q = tab.t1[code - 3840];
                    g_dot += (q[2] as i64) * (xb[q[0] as usize] as i64)
                        + (q[3] as i64) * (xb[q[1] as usize] as i64);
                }
            }
        }
        let prod = (g_dot as i128) * (mant as i128);
        let sh = shift + 28;
        acc_q28 += if sh >= 0 { prod << sh.min(60) } else { prod >> (-sh).min(120) };
    }
    let q28 = (acc_q28 * (act.max_abs as i128)) / 127i128;
    (q28 >> 28).clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

pub fn matvec_bw16_4096_g512(
    act: &ActBitPlanes64,
    w_bytes: &[u8],
    n_out: usize,
    tab: &Bw16Tables,
    out_q16: &mut [i32],
) {
    let row_b = (act.k / 512) * 50;
    for r in 0..n_out {
        out_q16[r] = dot_bw16_4096_g512_row(act, &w_bytes[r * row_b..(r + 1) * row_b], tab);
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

/// Zero-softmax max-centered rational-polynomial QSA attention weights (Taylor-rational `(1 + (s-m)/p)^p`):
/// - `p=8` (`3` integer squarings, Q16 intermediate): zero `exp`, zero `softmax`, zero LUTs.
/// - `p=16` (`4` integer squarings, Q20 intermediate): zero `exp`, zero `softmax`, zero LUTs.
pub fn qsa_ratpoly_q16(scores_q16: &[i32], p: u32, out_w_q16: &mut [i32]) {
    let n = scores_q16.len();
    if n == 0 {
        return;
    }
    let mx = *scores_q16.iter().max().unwrap();
    let mut vals = vec![0u64; n];
    let mut sum: u128 = 0;
    if p == 8 {
        for (j, &s) in scores_q16.iter().enumerate() {
            let d = (s as i64) - (mx as i64);
            let u_raw = (Q16_ONE as i64) + (d >> 3);
            let u = u_raw.max(0).min(Q16_ONE as i64) as u128;
            let u2 = (u * u) >> 16;
            let u4 = (u2 * u2) >> 16;
            let u8 = ((u4 * u4) >> 16) as u64;
            vals[j] = u8;
            sum += u8 as u128;
        }
    } else {
        // p == 16 with Q20 intermediate (`1 + (s-m)/16` = `(1<<20) + (s-m)` since s is Q16!)
        const Q20_ONE: i64 = 1 << 20;
        for (j, &s) in scores_q16.iter().enumerate() {
            let d = (s as i64) - (mx as i64);
            let u_raw = Q20_ONE + d;
            let u = u_raw.max(0).min(Q20_ONE) as u128;
            let u2 = (u * u) >> 20;
            let u4 = (u2 * u2) >> 20;
            let u8 = (u4 * u4) >> 20;
            let u16 = ((u8 * u8) >> 20) as u64;
            vals[j] = u16;
            sum += u16 as u128;
        }
    }
    let den = sum + 1u128;
    for (j, &v) in vals.iter().enumerate() {
        out_w_q16[j] = (((v as u128) << 16) / den).min(Q16_ONE as u128) as i32;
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

/// Pillar 3 (`UORQ40 v3`): Overflow-safe pure-integer nearest-`2I` quantizer for Q16 4-blocks.
/// Reuses `Hopf2ICodebook` directly (`z_phi_a`, `z_phi_b`, `coset_table`) and `PHI_Q30`.
/// Returns `(icosian_idx, gain_q16)` with ZERO floating-point ops; NEVER drops radial gain `r_b`.
#[inline]
pub fn quantize_nearest_2i_q16(
    cb: &crate::weight_codes::Hopf2ICodebook,
    x: &[i32; 4],
) -> (u8, u32) {
    let mut norm_sq: u128 = 0;
    for k in 0..4 {
        let ax = (x[k] as i64).unsigned_abs() as u128;
        norm_sq += ax * ax;
    }
    if norm_sq == 0 {
        return (0, 0);
    }
    let gain = isqrt_u128(norm_sq).min(u32::MAX as u64) as u32;
    let phi_half = (crate::s3_harmonics::PHI_Q30 >> 1) as i128;
    let mut best_idx = 0u8;
    let mut best_dot: i128 = -1;
    for b in 0..crate::weight_codes::HOPF_BASE_COUNT {
        for ph in 0..2 {
            let id = cb.coset_table[b][ph] as usize;
            let (a2, b2) = cb.dot_2x_zphi_add_only(id as u8, x);
            let dot_q30 = ((a2 as i128) << 29) + (b2 as i128) * phi_half;
            let abs_dot = dot_q30.abs();
            if abs_dot > best_dot {
                best_dot = abs_dot;
                best_idx = if dot_q30 >= 0 {
                    id as u8
                } else {
                    cb.coset_table[b][ph + 2]
                };
            }
        }
    }
    (best_idx, gain)
}

/// Pillar 3 (`UORQ40 v3`): Exact integer `2I` 9-class spherical harmonic character filter score.
/// `s3 = (1/sqrt(hd)) * Σ_b ((r_q[b] * r_k[b]) >> 16) * c[class(q̂_b⁻¹ k̂_b)]` in Q16.
/// Zero shape multiplies (`14.4 KB` L1-resident `rel_class_lut`).
#[inline]
pub fn s3_class_score_q16(
    tbl: &crate::s3_harmonics::S3HarmonicTable,
    q_idx: &[u8],
    q_gain: &[u32],
    k_idx: &[u8],
    k_gain: &[u32],
    class_q16: &[i32],
    inv_sqrt_hd_q32: i128,
    null_ctrl: Option<&crate::s3_harmonics::NullControlLut>,
) -> i32 {
    let mut s3_q32: i128 = 0;
    for b in 0..q_idx.len() {
        let cls = match null_ctrl {
            None => tbl.rel_class_lut[q_idx[b] as usize][k_idx[b] as usize] as usize,
            Some(crate::s3_harmonics::NullControlLut::Shuffled2I { idx_perm }) => {
                let qi = idx_perm[q_idx[b] as usize] as usize;
                let ki = idx_perm[k_idx[b] as usize] as usize;
                tbl.rel_class_lut[qi][ki] as usize
            }
            Some(crate::s3_harmonics::NullControlLut::PermutedClass { class_perm }) => {
                class_perm[tbl.rel_class_lut[q_idx[b] as usize][k_idx[b] as usize] as usize] as usize
            }
        };
        let gp_q16 = (((q_gain[b] as u128) * (k_gain[b] as u128)) >> 16) as i128;
        s3_q32 += gp_q16 * (class_q16[cls] as i128);
    }
    (((s3_q32 >> 16) * inv_sqrt_hd_q32) >> 32).clamp(i32::MIN as i128, i32::MAX as i128) as i32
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
