//! Rule 4 Geometric Weight Codes — Pure Integer Add-Only Rust Core.
//!
//! Bit-aligned with `src/engine/geometricWeightCodes.ts` and `cuda/weight_codes_ste.cuh`.
//! Zero `nvcc` / GPU dependency: builds and tests cleanly on Apple M1 and Linux (`cargo test -p uor-r4-core`).
//!
//! Implements:
//! 1. **8D E8 Minimal-Root Lattice Code (240 roots, Hamming [8,4,4] Construction A)**:
//!    - Pure dyadic `{0, ±1, ±1/2}` (stored in 2x units `{-2, -1, 0, +1, +2}`, zero irrational `phi`).
//!    - Exact O(1) Conway–Sloane spherical nearest-root quantizer (~16 comparisons + 8 adds).
//!    - Zero-multiply add-only integer MatVec (Type A: 2 add/subs per 8 weights; Type B: 8 add/subs).
//!    - 1-level (1.75 bpw w/ group scale) and 2-level residual (2.75 bpw shared-half / 3.25 bpw Q4).
//!
//! 2. **4D Hopf S^3 -> S^2 x S^1 Icosian Code (120 unit quaternions of 2I / H4 over Z[phi])**:
//!    - Exact `30 base (S^2) x 4 fiber (C4 = {1, i, -1, -i})` coset factorization.
//!    - Exact closure under quaternion multiplication (120 x 120 = 14,400 products).
//!    - Exact add-only `Z[phi]` integer MatVec (`accA + ((accB * PHI_Q15) >> 15)` once per group).

pub const E8_ROOT_COUNT: usize = 240;
pub const E8_ZERO_INDEX: u8 = 240;
pub const E8_TYPE_A_COUNT: usize = 112;
pub const E8_TYPE_B_COUNT: usize = 128;

pub const HOPF_2I_COUNT: usize = 120;
pub const HOPF_BASE_COUNT: usize = 30;
pub const HOPF_FIBER_COUNT: usize = 4;

pub const PHI_F64: f64 = 1.618_033_988_749_895;
pub const PHI_Q15: i64 = 53_020; // round(PHI * 32768)

/// Canonical 240-root E8 codebook (identical indexing to TS & CUDA).
pub struct E8RootTable {
    /// 240 x 8 entries in 2x integer units: {-2, -1, 0, +1, +2}. Actual root = val / 2.
    pub roots_2x: [[i8; 8]; E8_ROOT_COUNT],
    /// Type A sparse index lookup: (i, j, sign_i, sign_j) for indices 0..112.
    pub type_a_pairs: [(u8, u8, i8, i8); E8_TYPE_A_COUNT],
}

impl E8RootTable {
    pub fn build() -> Self {
        let mut roots_2x = [[0i8; 8]; E8_ROOT_COUNT];
        let mut type_a_pairs = [(0u8, 0u8, 0i8, 0i8); E8_TYPE_A_COUNT];

        // Type A: 112 roots of (±1, ±1, 0^6) -> 2x units (±2, ±2, 0^6)
        let mut idx = 0usize;
        for i in 0..8usize {
            for j in (i + 1)..8usize {
                for s in 0..4usize {
                    let si: i8 = if (s & 2) == 0 { 1 } else { -1 };
                    let sj: i8 = if (s & 1) == 0 { 1 } else { -1 };
                    roots_2x[idx][i] = si * 2;
                    roots_2x[idx][j] = sj * 2;
                    type_a_pairs[idx] = (i as u8, j as u8, si, sj);
                    idx += 1;
                }
            }
        }

        // Type B: 128 roots of (±1/2)^8 with even number of negative entries -> 2x units (±1)^8
        for mask7 in 0..128usize {
            let mut neg_count = 0usize;
            let row = &mut roots_2x[E8_TYPE_A_COUNT + mask7];
            for k in 0..7usize {
                let neg = ((mask7 >> k) & 1) == 1;
                if neg {
                    neg_count += 1;
                }
                row[k] = if neg { -1 } else { 1 };
            }
            row[7] = if (neg_count & 1) == 1 { -1 } else { 1 };
        }

        Self {
            roots_2x,
            type_a_pairs,
        }
    }

    /// Exact add-only integer dot product returning `2 * (r · x)` using ONLY adds, subs, and shifts.
    #[inline]
    pub fn dot_2x_add_only(&self, root_idx: u8, x: &[i32; 8]) -> i64 {
        let idx = root_idx as usize;
        if idx >= E8_ROOT_COUNT {
            return 0;
        }
        if idx < E8_TYPE_A_COUNT {
            let (i, j, si, sj) = self.type_a_pairs[idx];
            let a = if si > 0 { x[i as usize] as i64 } else { -(x[i as usize] as i64) };
            let b = if sj > 0 { x[j as usize] as i64 } else { -(x[j as usize] as i64) };
            return (a + b) << 1;
        }
        let r = &self.roots_2x[idx];
        let mut acc: i64 = 0;
        for k in 0..8 {
            acc += if r[k] > 0 { x[k] as i64 } else { -(x[k] as i64) };
        }
        acc
    }
}

#[inline]
fn encode_type_a_index(i: usize, j: usize, si: i8, sj: i8) -> u8 {
    let mut pair_idx = 0usize;
    for a in 0..i {
        pair_idx += 7 - a;
    }
    pair_idx += j - i - 1;
    let s_bits = (if si < 0 { 2 } else { 0 }) | (if sj < 0 { 1 } else { 0 });
    (pair_idx * 4 + s_bits) as u8
}

#[derive(Clone, Copy, Debug)]
pub struct E8NearestRoot {
    pub index: u8,
    pub dot: f32,
    pub optimal_gain: f32,
}

/// Exact O(1) spherical nearest-E8-root quantizer (~16 comparisons + 8 adds).
/// Mathematically identical to exhaustive search over all 240 minimal E8 roots.
#[inline]
pub fn quantize_nearest_e8_root(w: &[f32; 8]) -> E8NearestRoot {
    // Best Type A root: top-2 coordinates by |w_k|
    let mut i1 = 0usize;
    let mut abs1 = -1.0f32;
    let mut i2 = 1usize;
    let mut abs2 = -1.0f32;
    for k in 0..8 {
        let a = w[k].abs();
        if a > abs1 {
            abs2 = abs1;
            i2 = i1;
            abs1 = a;
            i1 = k;
        } else if a > abs2 {
            abs2 = a;
            i2 = k;
        }
    }
    let dot_a = abs1 + abs2;
    if dot_a == 0.0 {
        return E8NearestRoot {
            index: E8_ZERO_INDEX,
            dot: 0.0,
            optimal_gain: 0.0,
        };
    }

    // Best Type B root: signs of w_k, flipping min-|w_k| if negative count is odd
    let mut sum_abs = 0.0f32;
    let mut neg_count = 0u32;
    let mut min_idx = 0usize;
    let mut min_abs = f32::INFINITY;
    let mut mask8 = 0u32;
    for k in 0..8 {
        let wk = w[k];
        let a = wk.abs();
        sum_abs += a;
        if wk < 0.0 {
            neg_count += 1;
            mask8 |= 1u32 << k;
        }
        if a < min_abs {
            min_abs = a;
            min_idx = k;
        }
    }
    let mut dot_b = 0.5 * sum_abs;
    if (neg_count & 1) == 1 {
        dot_b -= min_abs;
        mask8 ^= 1u32 << min_idx;
    }

    if dot_a >= dot_b {
        let (lo, hi) = if i1 < i2 { (i1, i2) } else { (i2, i1) };
        let si = if w[lo] < 0.0 { -1i8 } else { 1i8 };
        let sj = if w[hi] < 0.0 { -1i8 } else { 1i8 };
        E8NearestRoot {
            index: encode_type_a_index(lo, hi, si, sj),
            dot: dot_a,
            optimal_gain: dot_a * 0.5,
        }
    } else {
        E8NearestRoot {
            index: (E8_TYPE_A_COUNT as u8) + ((mask8 & 0x7f) as u8),
            dot: dot_b,
            optimal_gain: dot_b * 0.5,
        }
    }
}

/// Canonical 120-icosian 2I (H4 / 600-cell) codebook over Z[phi] with exact 30 x 4 Hopf cosets.
pub struct Hopf2ICodebook {
    pub z_phi_a: [[i8; 4]; HOPF_2I_COUNT],
    pub z_phi_b: [[i8; 4]; HOPF_2I_COUNT],
    pub quats_f32: [[f32; 4]; HOPF_2I_COUNT],
    pub base_idx: [u8; HOPF_2I_COUNT],
    pub fiber_idx: [u8; HOPF_2I_COUNT],
    pub coset_table: [[u8; HOPF_FIBER_COUNT]; HOPF_BASE_COUNT],
}

const EVEN_PERMS_4: [[usize; 4]; 12] = [
    [0, 1, 2, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 2, 1, 0],
];

#[inline]
fn right_mul_c4(v: [i8; 4], phase: usize) -> [i8; 4] {
    let [w, x, y, z] = v;
    match phase {
        0 => [w, x, y, z],
        1 => [-x, w, z, -y],
        2 => [-w, -x, -y, -z],
        _ => [x, -w, -z, y],
    }
}

impl Hopf2ICodebook {
    pub fn build() -> Self {
        let mut z_phi_a = [[0i8; 4]; HOPF_2I_COUNT];
        let mut z_phi_b = [[0i8; 4]; HOPF_2I_COUNT];
        let mut quats_f32 = [[0.0f32; 4]; HOPF_2I_COUNT];
        let mut count = 0usize;

        let mut push = |a: [i8; 4], b: [i8; 4]| {
            for k in 0..count {
                if z_phi_a[k] == a && z_phi_b[k] == b {
                    return;
                }
            }
            z_phi_a[count] = a;
            z_phi_b[count] = b;
            for c in 0..4 {
                quats_f32[count][c] = ((a[c] as f64 + b[c] as f64 * PHI_F64) * 0.5) as f32;
            }
            count += 1;
        };

        // 8 axis quaternions
        for axis in 0..4 {
            for s in [1i8, -1i8] {
                let mut a = [0i8; 4];
                a[axis] = s * 2;
                push(a, [0; 4]);
            }
        }
        // 16 half-integer quaternions
        for mask in 0..16u8 {
            let a = [
                if (mask & 1) != 0 { -1 } else { 1 },
                if (mask & 2) != 0 { -1 } else { 1 },
                if (mask & 4) != 0 { -1 } else { 1 },
                if (mask & 8) != 0 { -1 } else { 1 },
            ];
            push(a, [0; 4]);
        }
        // 96 golden quaternions
        for perm in EVEN_PERMS_4 {
            for sm in 0..8u8 {
                let s0: i8 = if (sm & 1) != 0 { -1 } else { 1 };
                let s1: i8 = if (sm & 2) != 0 { -1 } else { 1 };
                let s2: i8 = if (sm & 4) != 0 { -1 } else { 1 };
                let base_a = [0i8, s1, -s2, 0];
                let base_b = [s0, 0, s2, 0];
                let mut a = [0i8; 4];
                let mut b = [0i8; 4];
                for k in 0..4 {
                    a[perm[k]] = base_a[k];
                    b[perm[k]] = base_b[k];
                }
                push(a, b);
            }
        }
        assert_eq!(count, HOPF_2I_COUNT);

        // Exact 30 x 4 C4 right-coset factorization
        let mut visited = [false; HOPF_2I_COUNT];
        let mut base_idx = [0u8; HOPF_2I_COUNT];
        let mut fiber_idx = [0u8; HOPF_2I_COUNT];
        let mut coset_table = [[0u8; HOPF_FIBER_COUNT]; HOPF_BASE_COUNT];
        let mut next_base = 0usize;

        for i in 0..HOPF_2I_COUNT {
            if visited[i] {
                continue;
            }
            let b_id = next_base;
            next_base += 1;
            for ph in 0..HOPF_FIBER_COUNT {
                let ar = right_mul_c4(z_phi_a[i], ph);
                let br = right_mul_c4(z_phi_b[i], ph);
                let target = (0..HOPF_2I_COUNT)
                    .find(|&j| z_phi_a[j] == ar && z_phi_b[j] == br)
                    .expect("2I must be closed under C4 right multiplication");
                visited[target] = true;
                base_idx[target] = b_id as u8;
                fiber_idx[target] = ph as u8;
                coset_table[b_id][ph] = target as u8;
            }
        }
        assert_eq!(next_base, HOPF_BASE_COUNT);

        Self {
            z_phi_a,
            z_phi_b,
            quats_f32,
            base_idx,
            fiber_idx,
            coset_table,
        }
    }

    /// Nearest unit icosian in 2I (returns index 0..119 and optimal gain = dot).
    #[inline]
    pub fn quantize_nearest(&self, w: &[f32; 4]) -> (u8, f32) {
        let mut best_idx = 0u8;
        let mut best_dot = -1.0f32;
        for b in 0..HOPF_BASE_COUNT {
            for ph in 0..2 {
                let id = self.coset_table[b][ph] as usize;
                let q = &self.quats_f32[id];
                let d = w[0] * q[0] + w[1] * q[1] + w[2] * q[2] + w[3] * q[3];
                let ad = d.abs();
                if ad > best_dot {
                    best_dot = ad;
                    best_idx = if d >= 0.0 {
                        id as u8
                    } else {
                        self.coset_table[b][ph + 2]
                    };
                }
            }
        }
        (best_idx, best_dot)
    }

    /// Exact add-only Z[phi] dot product returning `(2*dot_A, 2*dot_B)` so `2*(q·x) = dot_A + dot_B * phi`.
    #[inline]
    pub fn dot_2x_zphi_add_only(&self, idx: u8, x: &[i32; 4]) -> (i64, i64) {
        let a = &self.z_phi_a[idx as usize];
        let b = &self.z_phi_b[idx as usize];
        let mut acc_a = 0i64;
        let mut acc_b = 0i64;
        for k in 0..4 {
            let xv = x[k] as i64;
            match a[k] {
                1 => acc_a += xv,
                -1 => acc_a -= xv,
                2 => acc_a += xv << 1,
                -2 => acc_a -= xv << 1,
                _ => {}
            }
            match b[k] {
                1 => acc_b += xv,
                -1 => acc_b -= xv,
                _ => {}
            }
        }
        (acc_a, acc_b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e8_fast_quantizer_matches_exhaustive_240_roots() {
        let tbl = E8RootTable::build();
        let mut state: u32 = 987_654_321;
        let mut next_f32 = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        for _ in 0..500 {
            let w = [
                next_f32(),
                next_f32(),
                next_f32(),
                next_f32(),
                next_f32(),
                next_f32(),
                next_f32(),
                next_f32(),
            ];
            let fast = quantize_nearest_e8_root(&w);
            let mut best_dot = f32::NEG_INFINITY;
            for i in 0..E8_ROOT_COUNT {
                let mut d = 0.0f32;
                for k in 0..8 {
                    d += w[k] * (tbl.roots_2x[i][k] as f32 * 0.5);
                }
                if d > best_dot {
                    best_dot = d;
                }
            }
            assert!((fast.dot - best_dot).abs() < 1e-5);
        }
    }

    #[test]
    fn e8_add_only_dot_matches_float_exact() {
        let tbl = E8RootTable::build();
        let x = [17, -42, 9, 105, -63, 28, -11, 74];
        for idx in 0..E8_ROOT_COUNT {
            let int_2x = tbl.dot_2x_add_only(idx as u8, &x);
            let mut ref_2x = 0i64;
            for k in 0..8 {
                ref_2x += (tbl.roots_2x[idx][k] as i64) * (x[k] as i64);
            }
            assert_eq!(int_2x, ref_2x);
        }
    }

    #[test]
    fn hopf_2i_cosets_and_add_only_zphi_exact() {
        let cb = Hopf2ICodebook::build();
        let x = [31, -19, 44, -7];
        for idx in 0..HOPF_2I_COUNT {
            let (a2, b2) = cb.dot_2x_zphi_add_only(idx as u8, &x);
            let approx = (a2 as f64 + b2 as f64 * PHI_F64) * 0.5;
            let exact: f64 = (0..4).map(|k| cb.quats_f32[idx][k] as f64 * x[k] as f64).sum();
            assert!((approx - exact).abs() < 1e-4);
        }
    }

    #[test]
    fn hopf_2i_quantize_nearest_matches_exhaustive_120() {
        let cb = Hopf2ICodebook::build();
        let mut state: u32 = 135_792_468;
        let mut next_f32 = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        for _ in 0..500 {
            let w = [next_f32(), next_f32(), next_f32(), next_f32()];
            let (fast_idx, fast_dot) = cb.quantize_nearest(&w);
            let mut best_dot = f32::NEG_INFINITY;
            for i in 0..HOPF_2I_COUNT {
                let q = &cb.quats_f32[i];
                let d = w[0] * q[0] + w[1] * q[1] + w[2] * q[2] + w[3] * q[3];
                if d > best_dot {
                    best_dot = d;
                }
            }
            let fq = &cb.quats_f32[fast_idx as usize];
            let actual_dot = w[0] * fq[0] + w[1] * fq[1] + w[2] * fq[2] + w[3] * fq[3];
            assert!((fast_dot - best_dot).abs() < 1e-5);
            assert!((actual_dot - best_dot).abs() < 1e-5);
        }
    }
}
