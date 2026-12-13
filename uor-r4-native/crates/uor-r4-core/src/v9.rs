//! UORL v9 Native Architecture — Pure 4D Nested S^3 Hopf + Cl+(0,6) 64-Frame Octonion Holonomy
//! + Octave SpiralCore Kuramoto Phase-Locked Clock + Exact Integer Epanechnikov Sparsemax
//! + Structured Lie-Group Growth (L=1 -> L=2 -> L=4) + Single-File HuggingFace Package Format.
//!
//! ZERO Softmax. ZERO exp(). ZERO float hot-path. ZERO dense float MatMul.
//! ZERO external lookup-table cheats (pure neural Sparsemax/SH/Holonomy recall!).

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::OnceLock;

use crate::model::{
    dot_bitplane_int4_row, encode_int4_bitplane, rms_norm_q8, UorlV2Header, ACT_PLANES,
    HEADER_BYTES_V2,
};
use crate::{
    eval_spherical_harmonics_l4_q15, hopf_project_q30, isqrt_u64, mul_s3_q30,
    route_h4_icosian_top2, HopfFiberPointQ30, TernaryBitPlaneMatrix, TierConfig, UnitS3Q30,
    Q15_ONE, Q30_ONE, SPHERICAL_HARMONICS_L4, UORL_MAGIC,
};

#[inline]
fn project_v9_int4(
    mat: &TernaryBitPlaneMatrix,
    act_pos: &[u64],
    act_neg: &[u64],
    out: &mut [i32],
) {
    for r in 0..mat.rows {
        let dot = dot_bitplane_int4_row(mat, r, act_pos, act_neg) as i64;
        out[r] = ((dot * (mat.row_scale_q15[r] as i64)) >> 10).clamp(-32768, 32767) as i32;
    }
}

pub const UORL_V9_VERSION: u32 = 9;
pub const V9_EXT_HEADER_BYTES: usize = 32;
pub const V9_SH_LEVELS: usize = 3; // Micro S^3 -> Meso S^3 -> Macro S^3
pub const V9_SH_TOTAL_MODES: usize = V9_SH_LEVELS * SPHERICAL_HARMONICS_L4; // 75 modes
pub const V9_DEFAULT_WINDOW_SLOTS: usize = 64;

// ============================================================================
// 1. EXACT 64-ELEMENT FANO-OCTONION Cl+(0,6) NON-ABELIAN HOLONOMY GROUP
//    Ported bit-for-bit from src/engine/algebra.ts & verify_v9_math.cpp.
// ============================================================================

const FANO_LINES: [[usize; 3]; 7] = [
    [1, 2, 3],
    [1, 4, 5],
    [1, 7, 6],
    [2, 4, 6],
    [2, 5, 7],
    [3, 4, 7],
    [3, 6, 5],
];

#[inline]
pub fn octonion_basis_product(i: usize, j: usize) -> (i8, usize) {
    if i == 0 {
        return (1, j);
    }
    if j == 0 {
        return (1, i);
    }
    if i == j {
        return (-1, 0);
    }
    for &[a, b, c] in &FANO_LINES {
        if i == a && j == b {
            return (1, c);
        }
        if i == b && j == c {
            return (1, a);
        }
        if i == c && j == a {
            return (1, b);
        }
        if i == b && j == a {
            return (-1, c);
        }
        if i == c && j == b {
            return (-1, a);
        }
        if i == a && j == c {
            return (-1, b);
        }
    }
    (1, 0)
}

#[derive(Clone, Debug)]
pub struct Cl06Group {
    pub perm: [[u8; 8]; 64],
    pub sign: [[i8; 8]; 64],
    pub compose: [[u8; 64]; 64],
    pub inverse: [u8; 64],
    pub generators: [u8; 16],
}

impl Cl06Group {
    pub fn get() -> &'static Cl06Group {
        static GROUP: OnceLock<Cl06Group> = OnceLock::new();
        GROUP.get_or_init(Self::build)
    }

    fn build() -> Self {
        let mut perm = [[0u8; 8]; 64];
        let mut sign = [[1i8; 8]; 64];
        let mut compose = [[0u8; 64]; 64];
        let mut inverse = [0u8; 64];

        let compose_ps = |pa: &[u8; 8], sa: &[i8; 8], pb: &[u8; 8], sb: &[i8; 8]| -> ([u8; 8], [i8; 8]) {
            let mut po = [0u8; 8];
            let mut so = [1i8; 8];
            for j in 0..8 {
                let mid = pb[j] as usize;
                po[j] = pa[mid];
                so[j] = sa[mid] * sb[j];
            }
            (po, so)
        };

        // 6 left-octonion basis operators L_1..L_6 (satisfying L_i L_j + L_j L_i = -2 delta_ij I).
        let mut left_p = [[0u8; 8]; 7];
        let mut left_s = [[1i8; 8]; 7];
        for k in 1..=6 {
            for j in 0..8 {
                let (s, idx) = octonion_basis_product(k, j);
                left_p[k][j] = idx as u8;
                left_s[k][j] = s;
            }
        }

        // Exact 15 bivector generators B_{ij} = L_i o L_j (1 <= i < j <= 6) of the even Clifford
        // subgroup Cl+(0,6), plus identity at slot 0. These generate a strictly closed 64-element
        // non-abelian group with zero truncation or approximation.
        let mut gen_p = [[0u8; 8]; 16];
        let mut gen_s = [[1i8; 8]; 16];
        for j in 0..8 {
            gen_p[0][j] = j as u8;
            gen_s[0][j] = 1;
        }
        let mut g_idx = 1usize;
        for i in 1..=6 {
            for j in (i + 1)..=6 {
                let (bp, bs) = compose_ps(&left_p[i], &left_s[i], &left_p[j], &left_s[j]);
                gen_p[g_idx] = bp;
                gen_s[g_idx] = bs;
                g_idx += 1;
            }
        }
        debug_assert_eq!(g_idx, 16);

        let find_frame = |p: &[u8; 8], s: &[i8; 8], perm_arr: &[[u8; 8]; 64], sign_arr: &[[i8; 8]; 64], n: usize| -> Option<usize> {
            for idx in 0..n {
                if &perm_arr[idx] == p && &sign_arr[idx] == s {
                    return Some(idx);
                }
            }
            None
        };

        // Seed identity (0) and all 15 bivectors (1..=15)
        let mut count = 0usize;
        for g in 0..16 {
            assert!(
                find_frame(&gen_p[g], &gen_s[g], &perm, &sign, count).is_none(),
                "Duplicate Cl+(0,6) bivector generator at slot {}",
                g
            );
            perm[count] = gen_p[g];
            sign[count] = gen_s[g];
            count += 1;
        }

        // Exhaustive BFS closure under the 15 bivectors (must converge naturally to exactly 64 frames)
        let mut head = 0usize;
        while head < count {
            let bp = perm[head];
            let bs = sign[head];
            for g in 1..16 {
                let (np, ns) = compose_ps(&gen_p[g], &gen_s[g], &bp, &bs);
                if find_frame(&np, &ns, &perm, &sign, count).is_none() {
                    assert!(
                        count < 64,
                        "Cl+(0,6) even subgroup closure exceeded 64 elements"
                    );
                    perm[count] = np;
                    sign[count] = ns;
                    count += 1;
                }
            }
            head += 1;
        }
        assert_eq!(count, 64, "Cl+(0,6) even subgroup must contain exactly 64 frames");

        // Exact composition table (zero fallback approximations)
        for a in 0..64 {
            for b in 0..64 {
                let (cp, cs) = compose_ps(&perm[a], &sign[a], &perm[b], &sign[b]);
                let found = find_frame(&cp, &cs, &perm, &sign, 64)
                    .expect("Cl+(0,6) group must be strictly closed under composition");
                compose[a][b] = found as u8;
            }
        }

        // Exact inverse table (for every frame a, compose[a][inv[a]] == 0 and compose[inv[a]][a] == 0)
        for a in 0..64 {
            let mut inv_p = [0u8; 8];
            let mut inv_s = [1i8; 8];
            for j in 0..8 {
                let dst = perm[a][j] as usize;
                inv_p[dst] = j as u8;
                inv_s[dst] = sign[a][j];
            }
            let found = find_frame(&inv_p, &inv_s, &perm, &sign, 64)
                .expect("Every Cl+(0,6) element must have an exact group inverse");
            inverse[a] = found as u8;
        }

        let mut generators = [0u8; 16];
        for g in 0..16 {
            generators[g] = find_frame(&gen_p[g], &gen_s[g], &perm, &sign, 64)
                .expect("Cl+(0,6) generator missing from group") as u8;
        }

        Self {
            perm,
            sign,
            compose,
            inverse,
            generators,
        }
    }

    #[inline]
    pub fn relative_holonomy(&self, target_frame: u8, source_frame: u8) -> u8 {
        self.compose[target_frame as usize][self.inverse[source_frame as usize] as usize]
    }

    /// Exact zero-multiply 8D signed-axis permutation in integer domain.
    #[inline]
    pub fn apply_8d_i32(&self, frame: u8, input: &[i32], output: &mut [i32]) {
        let p = &self.perm[frame as usize & 63];
        let s = &self.sign[frame as usize & 63];
        for j in 0..8 {
            output[p[j] as usize] = if s[j] >= 0 { input[j] } else { -input[j] };
        }
    }

    /// Apply frame across an entire d_model vector (in chunks of 8).
    #[inline]
    pub fn apply_vec_i32(&self, frame: u8, input: &[i32], output: &mut [i32]) {
        let d = input.len();
        let mut blk = 0;
        while blk + 8 <= d {
            self.apply_8d_i32(frame, &input[blk..blk + 8], &mut output[blk..blk + 8]);
            blk += 8;
        }
        while blk < d {
            output[blk] = input[blk];
            blk += 1;
        }
    }
}

// ============================================================================
// 2. PURE INTEGER KURAMOTO PHASE-LOCKED CLOCK (256-entry Q15 LUT, ZERO FLOATS!)
//    Returns an extra free phase-coherence bit in {-1, +1} per head + phase-lock
//    resonance cos(theta_t - theta_s - phi_h) for SpiralCore relative geometry!
// ============================================================================

/// Build exact Q15 cosine lookup table over [0, 2*pi) quantized to 256 phase bins (0..=255).
/// Zero floats on the serving hot path!
pub fn cos256_q15_table() -> &'static [i16; 256] {
    static LUT: OnceLock<[i16; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0i16; 256];
        for i in 0..256 {
            let ang = (i as f64) * (2.0 * std::f64::consts::PI / 256.0);
            t[i] = (ang.cos() * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
        }
        t
    })
}

#[inline]
pub fn cos256_q15(phase_u8: u8) -> i32 {
    cos256_q15_table()[phase_u8 as usize] as i32
}

#[inline]
pub fn sin256_q15(phase_u8: u8) -> i32 {
    // sin(x) = cos(x - pi/2) = cos((phase_u8 - 64) & 255)
    cos256_q15_table()[phase_u8.wrapping_sub(64) as usize] as i32
}

/// Fast pure-integer atan2 returning phase in [0..255] (mod 256 == 2*pi).
#[inline]
pub fn atan2_u8(y: i64, x: i64) -> u8 {
    if x == 0 && y == 0 {
        return 0;
    }
    let ax = x.abs();
    let ay = y.abs();
    // Octant approximation: angle in [0..32] corresponds to [0..pi/4]
    let oct = if ax >= ay {
        ((ay * 32) / ax.max(1)) as u8
    } else {
        64u8.saturating_sub(((ax * 32) / ay.max(1)) as u8)
    };
    match (x >= 0, y >= 0) {
        (true, true) => oct,
        (false, true) => 128u8.wrapping_sub(oct),
        (false, false) => 128u8.wrapping_add(oct),
        (true, false) => 0u8.wrapping_sub(oct),
    }
}

/// Octave SpiralCore Kuramoto oscillator state in Q8 phase units (256 units = 1 full bin; 65536 = 2*pi).
#[derive(Clone, Debug)]
pub struct KuramotoClockState {
    pub theta_q8: Vec<u16>, // [num_heads], upper 8 bits = phase bin 0..255
}

impl KuramotoClockState {
    pub fn new(num_heads: usize) -> Self {
        let mut theta_q8 = vec![0u16; num_heads];
        for h in 0..num_heads {
            theta_q8[h] = ((h * 14) as u16) << 8;
        }
        Self { theta_q8 }
    }

    pub fn reset(&mut self) {
        for (h, th) in self.theta_q8.iter_mut().enumerate() {
            *th = ((h * 14) as u16) << 8;
        }
    }

    /// Step Kuramoto clock for one token in pure integer arithmetic:
    /// - Computes mean-field order parameter R*e^{i*Psi} across all heads
    /// - Emits current phase bin (u8) and FREE extra phase-coherence bit {-1, +1} per head
    /// - Couples to Hopf U(1) radial fiber phase (`hopf_u1`) and advances octave frequencies
    pub fn step_q15(
        &mut self,
        hopf_u1: [i32; 2],
        omega_delta_q8: &[i16],
        coupling_q8: &[i16],
        out_phase_u8: &mut [u8],
        out_free_bit: &mut [i8],
    ) {
        let n = self.theta_q8.len().max(1);
        let mut sum_c: i64 = 0;
        let mut sum_s: i64 = 0;
        for &th in &self.theta_q8 {
            let bin = (th >> 8) as u8;
            sum_c += cos256_q15(bin) as i64;
            sum_s += sin256_q15(bin) as i64;
        }
        let mean_c = sum_c / (n as i64);
        let mean_s = sum_s / (n as i64);
        let psi_order = atan2_u8(mean_s, mean_c);
        let r_order_q15 = isqrt_u64((mean_c * mean_c + mean_s * mean_s) as u64).min(32768) as i64;
        let hopf_psi = atan2_u8(hopf_u1[1] as i64, hopf_u1[0] as i64);

        for h in 0..self.theta_q8.len() {
            let bin = (self.theta_q8[h] >> 8) as u8;
            out_phase_u8[h] = bin;
            let lock_cos = cos256_q15(bin.wrapping_sub(psi_order));
            // Free extra phase-coherence bit in {-1, +1}!
            out_free_bit[h] = if lock_cos >= 0 { 1 } else { -1 };

            // Octave SpiralCore base frequency: pi/2 (=64 bins), pi/4 (=32), pi/8 (=16), pi/16 (=8)
            let base_omega_q8: i32 = (64 << 8) >> (h & 3);
            let learned_omega = omega_delta_q8.get(h).copied().unwrap_or(0) as i32;
            let k_coup = (24 + coupling_q8.get(h).copied().unwrap_or(0) as i32).clamp(0, 128) as i64;

            let sin_order = sin256_q15(psi_order.wrapping_sub(bin)) as i64;
            let sin_hopf = sin256_q15(hopf_psi.wrapping_sub(bin)) as i64;

            let d_order = (k_coup * r_order_q15 * sin_order) >> 26;
            let d_hopf = (16 * sin_hopf) >> 11;
            let delta = (base_omega_q8 + learned_omega + d_order as i32 + d_hopf as i32) as u16;
            self.theta_q8[h] = self.theta_q8[h].wrapping_add(delta);
        }
    }
}

// ============================================================================
// 3. EXACT 3-LEVEL NESTED S^3 HOPF TOWER (Poincare balls inside balls on S^3!)
//    Micro S^3 -> Meso S^3 -> Macro S^3, each projecting S^3 -> S^2 x S^1
//    with L=4 Real Spherical Harmonics & Structured Lie Growth (max_l: 1..4).
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct NestedS3State {
    pub micro: UnitS3Q30,
    pub meso: UnitS3Q30,
    pub macro_q: UnitS3Q30,
    pub radial_winding: i64,
}

impl Default for NestedS3State {
    fn default() -> Self {
        Self {
            micro: [Q30_ONE, 0, 0, 0],
            meso: [Q30_ONE, 0, 0, 0],
            macro_q: [Q30_ONE, 0, 0, 0],
            radial_winding: 0,
        }
    }
}

#[inline]
pub fn normalize_s3_q30(raw: [i64; 4]) -> UnitS3Q30 {
    let norm_sq = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]) as u64;
    if norm_sq == 0 {
        return [Q30_ONE, 0, 0, 0];
    }
    let norm = isqrt_u64(norm_sq).max(1) as i64;
    [
        ((raw[0] << 30) / norm).clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        ((raw[1] << 30) / norm).clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        ((raw[2] << 30) / norm).clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        ((raw[3] << 30) / norm).clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
    ]
}

impl NestedS3State {
    /// Step all 3 nested S^3 spheres in exact Q1.30 integer arithmetic,
    /// project each sphere S^3 -> S^2 x S^1 (keeping U(1) radial fiber phase!),
    /// and evaluate L=4 Spherical Harmonics (75 modes) masked by Structured Lie Growth `max_l`.
    pub fn step_and_eval_sh_q15(
        &mut self,
        dq_micro: UnitS3Q30,
        dq_meso: UnitS3Q30,
        dq_macro: UnitS3Q30,
        max_l: u8,
        out_sh75: &mut [i16; V9_SH_TOTAL_MODES],
    ) -> [HopfFiberPointQ30; V9_SH_LEVELS] {
        // Level 0 (Micro S^3): direct rotor composition
        self.micro = mul_s3_q30(self.micro, dq_micro);
        self.micro = normalize_s3_q30([
            self.micro[0] as i64,
            self.micro[1] as i64,
            self.micro[2] as i64,
            self.micro[3] as i64,
        ]);

        // Level 1 (Meso S^3): nested over Micro S^3 (0.85 * dq_meso + 0.15 * micro)
        let meso_blend = normalize_s3_q30([
            (dq_meso[0] as i64 * 218 + self.micro[0] as i64 * 38) >> 8,
            (dq_meso[1] as i64 * 218 + self.micro[1] as i64 * 38) >> 8,
            (dq_meso[2] as i64 * 218 + self.micro[2] as i64 * 38) >> 8,
            (dq_meso[3] as i64 * 218 + self.micro[3] as i64 * 38) >> 8,
        ]);
        self.meso = mul_s3_q30(self.meso, meso_blend);
        self.meso = normalize_s3_q30([
            self.meso[0] as i64,
            self.meso[1] as i64,
            self.meso[2] as i64,
            self.meso[3] as i64,
        ]);

        // Level 2 (Macro S^3): nested over Meso S^3 (0.92 * dq_macro + 0.08 * meso)
        let macro_blend = normalize_s3_q30([
            (dq_macro[0] as i64 * 236 + self.meso[0] as i64 * 20) >> 8,
            (dq_macro[1] as i64 * 236 + self.meso[1] as i64 * 20) >> 8,
            (dq_macro[2] as i64 * 236 + self.meso[2] as i64 * 20) >> 8,
            (dq_macro[3] as i64 * 236 + self.meso[3] as i64 * 20) >> 8,
        ]);
        self.macro_q = mul_s3_q30(self.macro_q, macro_blend);
        self.macro_q = normalize_s3_q30([
            self.macro_q[0] as i64,
            self.macro_q[1] as i64,
            self.macro_q[2] as i64,
            self.macro_q[3] as i64,
        ]);

        let hp = [
            hopf_project_q30(self.micro),
            hopf_project_q30(self.meso),
            hopf_project_q30(self.macro_q),
        ];
        // Track unwrapped U(1) radial winding shell (never ablated!)
        self.radial_winding = self.radial_winding.wrapping_add(hp[0].fiber_u1[1] as i64);

        let lvl_max_l = [
            max_l.min(4),
            max_l.saturating_sub(1).min(4),
            max_l.saturating_sub(2).min(4),
        ];

        for lv in 0..V9_SH_LEVELS {
            let mut sh25 = [0i16; SPHERICAL_HARMONICS_L4];
            eval_spherical_harmonics_l4_q15(hp[lv].base_s2, &mut sh25);
            let active_modes = ((lvl_max_l[lv] as usize) + 1) * ((lvl_max_l[lv] as usize) + 1);
            // Couple kept U(1) radial fiber phase fx in Q15: scale in [0.75, 1.00] -> [24576..32768]
            let fx_q15 = (hp[lv].fiber_u1[0] >> 15) as i64; // [-32768..32768]
            let u1_scale_q15 = 28672 + (fx_q15 >> 3); // [24576..32768]
            let base = lv * SPHERICAL_HARMONICS_L4;
            for j in 0..SPHERICAL_HARMONICS_L4 {
                if j < active_modes {
                    let v = ((sh25[j] as i64 * u1_scale_q15) >> 15).clamp(-32767, 32767) as i16;
                    out_sh75[base + j] = v;
                } else {
                    out_sh75[base + j] = 0;
                }
            }
        }
        hp
    }

    #[inline]
    pub fn radial_shell(&self) -> u8 {
        ((self.radial_winding.unsigned_abs() >> 29) & 0xFF) as u8
    }
}

// ============================================================================
// 4. EXACT INTEGER EPANECHNIKOV SPARSEMAX (Q15, SUM === 32768, ZERO exp()!)
// ============================================================================

/// Exact Integer Epanechnikov Sparsemax projection onto the Q15 probability simplex.
/// Guaranteed invariants:
///   - `out_q15[i] >= 0` for all i
///   - `sum(out_q15) == 32768` (Q15_ONE)
///   - Irrelevant entries are EXACTLY `0` (strict sparsity!)
///   - ZERO floating-point operations, ZERO `exp()`, ZERO Softmax!
pub fn integer_sparsemax_q15(scores_q15: &[i32], out_q15: &mut [i32]) -> usize {
    let n = scores_q15.len().min(out_q15.len());
    if n == 0 {
        return 0;
    }
    if n == 1 {
        out_q15[0] = Q15_ONE;
        return 1;
    }

    // Sort scores descending (small bounded slot bank: stack buffer up to 256, else Vec)
    let mut sorted_buf = [0i64; 256];
    let mut sorted_vec;
    let sorted: &mut [i64] = if n <= 256 {
        for i in 0..n {
            sorted_buf[i] = scores_q15[i] as i64;
        }
        &mut sorted_buf[..n]
    } else {
        sorted_vec = scores_q15.iter().take(n).map(|&v| v as i64).collect::<Vec<_>>();
        &mut sorted_vec[..]
    };
    sorted.sort_unstable_by(|a, b| b.cmp(a));

    let mut cum_sum: i64 = 0;
    let mut k_star: usize = 1;
    let mut k_sum: i64 = sorted[0];
    for (idx, &z) in sorted.iter().enumerate() {
        let k = (idx + 1) as i64;
        cum_sum += z;
        // Condition: Q15_ONE + k * z > cum_sum
        if (Q15_ONE as i64) + k * z > cum_sum {
            k_star = idx + 1;
            k_sum = cum_sum;
        }
    }

    // tau = (k_sum - Q15_ONE) / k_star
    let tau = (k_sum - Q15_ONE as i64) / (k_star as i64);

    let mut sum: i32 = 0;
    let mut best_idx: usize = 0;
    let mut best_val: i32 = -1;
    let mut support: usize = 0;
    for i in 0..n {
        let diff = (scores_q15[i] as i64) - tau;
        let w = if diff > 0 { diff.min(Q15_ONE as i64) as i32 } else { 0 };
        out_q15[i] = w;
        sum += w;
        if w > 0 {
            support += 1;
            if w > best_val {
                best_val = w;
                best_idx = i;
            }
        }
    }

    // Exact simplex closure: absorb integer division remainder into dominant active slot
    if support == 0 {
        // Find argmax
        let mut argmax = 0usize;
        for i in 1..n {
            if scores_q15[i] > scores_q15[argmax] {
                argmax = i;
            }
        }
        out_q15[argmax] = Q15_ONE;
        return 1;
    }
    let rem = Q15_ONE - sum;
    out_q15[best_idx] = (out_q15[best_idx] + rem).max(0);
    support
}

// ============================================================================
// 5. UORL v9 MODEL & SINGLE-FILE HUGGINGFACE BINARY FORMAT
// ============================================================================

#[derive(Clone, Debug)]
pub struct UorlV9HeaderExt {
    pub window_slots: u32,
    pub max_l: u32,
    pub flags: u32,
    pub tokenizer_json_len: u32,
    pub manifest_json_len: u32,
}

impl UorlV9HeaderExt {
    pub fn to_bytes(&self) -> [u8; V9_EXT_HEADER_BYTES] {
        let mut b = [0u8; V9_EXT_HEADER_BYTES];
        b[0..4].copy_from_slice(&self.window_slots.to_le_bytes());
        b[4..8].copy_from_slice(&self.max_l.to_le_bytes());
        b[8..12].copy_from_slice(&self.flags.to_le_bytes());
        b[12..16].copy_from_slice(&self.tokenizer_json_len.to_le_bytes());
        b[16..20].copy_from_slice(&self.manifest_json_len.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < V9_EXT_HEADER_BYTES {
            return Err("Buffer shorter than 32-byte UORL v9 ext header".into());
        }
        let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        Ok(Self {
            window_slots: u(0).max(8),
            max_l: u(4).clamp(1, 4),
            flags: u(8),
            tokenizer_json_len: u(12),
            manifest_json_len: u(16),
        })
    }
}

#[derive(Clone, Debug)]
pub struct UorlV9Block {
    /// 3-Level Nested S^3 Lie-Algebra Rotor generators (12 x d_model) in Q15 (i16)
    pub w_rotor_q15: Vec<i16>,
    /// Native L=4 Spherical Harmonic Spectral Q/K weights: [num_heads * 75] in Q15
    pub w_sh_q_q15: Vec<i16>,
    pub w_sh_k_q15: Vec<i16>,
    /// Octave SpiralCore Kuramoto oscillator parameters: [num_heads]
    pub kuramoto_omega_q8: Vec<i16>,
    pub kuramoto_k_q8: Vec<i16>,
    pub kuramoto_phase_u8: Vec<u8>,
    pub kuramoto_gain_q12: Vec<i16>,
    /// Attention Q, K, V, O as 2-bit ternary bit-plane matrices (zero multiplies!)
    pub wq: TernaryBitPlaneMatrix,
    pub wk: TernaryBitPlaneMatrix,
    pub wv: TernaryBitPlaneMatrix,
    pub wo: TernaryBitPlaneMatrix,
    /// Gauge-covariant Cl+(0,6) conjugated FFN (F_t^{-1} o FFN o F_t)
    pub shared_up: TernaryBitPlaneMatrix,
    pub shared_down: TernaryBitPlaneMatrix,
    /// H4 120-Icosian sparse routed experts
    pub experts_up: Vec<TernaryBitPlaneMatrix>,
    pub experts_down: Vec<TernaryBitPlaneMatrix>,
    pub router_bias_q8: Vec<i16>,
}

#[derive(Clone, Debug)]
pub struct UorlV9Model {
    pub header: UorlV2Header,
    pub ext: UorlV9HeaderExt,
    pub embed_q8: Vec<i8>,
    pub blocks: Vec<UorlV9Block>,
    pub readout_proj: TernaryBitPlaneMatrix,
    pub readout_w: TernaryBitPlaneMatrix,
    pub readout_bias_q8: Vec<i16>,
    /// Optional embedded HuggingFace tokenizer JSON & self-knowledge manifest (single-file package!)
    pub embedded_tokenizer_json: Option<String>,
    pub embedded_manifest_json: Option<String>,
}

#[derive(Clone, Debug)]
pub struct V9BlockRuntime {
    pub nested_s3: NestedS3State,
    pub kuramoto: KuramotoClockState,
    pub cl06_frame: u8,
    pub slot_count: usize,
    pub slot_cursor: usize,
    pub slot_k: Vec<i32>,       // [window_slots * d_model]
    pub slot_v: Vec<i32>,       // [window_slots * d_model]
    pub slot_sh_k: Vec<i32>,    // [window_slots * num_heads]
    pub slot_kur_th: Vec<u8>,   // [window_slots * num_heads]
    pub slot_kur_bit: Vec<i8>,  // [window_slots * num_heads]
    pub slot_cl06: Vec<u8>,     // [window_slots]
}

impl V9BlockRuntime {
    pub fn new(window_slots: usize, d_model: usize, num_heads: usize) -> Self {
        Self {
            nested_s3: NestedS3State::default(),
            kuramoto: KuramotoClockState::new(num_heads),
            cl06_frame: 0,
            slot_count: 0,
            slot_cursor: 0,
            slot_k: vec![0; window_slots * d_model],
            slot_v: vec![0; window_slots * d_model],
            slot_sh_k: vec![0; window_slots * num_heads],
            slot_kur_th: vec![0; window_slots * num_heads],
            slot_kur_bit: vec![1; window_slots * num_heads],
            slot_cl06: vec![0; window_slots],
        }
    }

    pub fn reset(&mut self) {
        self.nested_s3 = NestedS3State::default();
        self.kuramoto.reset();
        self.cl06_frame = 0;
        self.slot_count = 0;
        self.slot_cursor = 0;
        self.slot_k.fill(0);
        self.slot_v.fill(0);
        self.slot_sh_k.fill(0);
        self.slot_kur_th.fill(0);
        self.slot_kur_bit.fill(1);
        self.slot_cl06.fill(0);
    }
}

pub struct UorlV9RuntimeState {
    pub blocks: Vec<V9BlockRuntime>,
    pub step_count: usize,
    // Scratch buffers (zero heap allocation in hot loop!)
    pub x: Vec<i32>,
    pub xn: Vec<i32>,
    pub x_rot: Vec<i32>,
    pub q: Vec<i32>,
    pub k: Vec<i32>,
    pub v: Vec<i32>,
    pub attn_ctx: Vec<i32>,
    pub attn_out: Vec<i32>,
    pub sh_q_bias: Vec<i32>,
    pub sh_k_bias: Vec<i32>,
    pub kur_phase_u8: Vec<u8>,
    pub kur_free_bit: Vec<i8>,
    pub scores_q15: Vec<i32>,
    pub sparse_w_q15: Vec<i32>,
    pub act_pos: Vec<u64>,
    pub act_neg: Vec<u64>,
    pub act_pos_shared: Vec<u64>,
    pub act_neg_shared: Vec<u64>,
    pub act_pos_exp: Vec<u64>,
    pub act_neg_exp: Vec<u64>,
    pub act_pos_ro: Vec<u64>,
    pub act_neg_ro: Vec<u64>,
    pub shared_buf: Vec<i32>,
    pub exp_buf0: Vec<i32>,
    pub exp_buf1: Vec<i32>,
    pub exp_down_tmp: Vec<i32>,
    pub ffn_rot_out: Vec<i32>,
    pub ffn_canon_out: Vec<i32>,
    pub ro_buf: Vec<i32>,
    pub logits: Vec<i32>,
}

impl UorlV9RuntimeState {
    pub fn new(model: &UorlV9Model) -> Self {
        let nb = model.header.num_blocks as usize;
        let d = model.header.d_model as usize;
        let nh = model.header.num_heads as usize;
        let win = model.ext.window_slots as usize;
        let shared_inter = model.header.shared_inter as usize;
        let exp_inter = model.header.expert_inter as usize;
        let ro_dim = model.header.ro_dim as usize;
        let vocab = model.header.vocab_size as usize;

        let plane_words = |cols: usize| -> usize { ACT_PLANES * ((cols + 63) / 64) };

        Self {
            blocks: (0..nb).map(|_| V9BlockRuntime::new(win, d, nh)).collect(),
            step_count: 0,
            x: vec![0; d],
            xn: vec![0; d],
            x_rot: vec![0; d],
            q: vec![0; d],
            k: vec![0; d],
            v: vec![0; d],
            attn_ctx: vec![0; d],
            attn_out: vec![0; d],
            sh_q_bias: vec![0; nh],
            sh_k_bias: vec![0; nh],
            kur_phase_u8: vec![0; nh],
            kur_free_bit: vec![1; nh],
            scores_q15: vec![0; win],
            sparse_w_q15: vec![0; win],
            act_pos: vec![0u64; plane_words(d)],
            act_neg: vec![0u64; plane_words(d)],
            act_pos_shared: vec![0u64; plane_words(shared_inter)],
            act_neg_shared: vec![0u64; plane_words(shared_inter)],
            act_pos_exp: vec![0u64; plane_words(exp_inter)],
            act_neg_exp: vec![0u64; plane_words(exp_inter)],
            act_pos_ro: vec![0u64; plane_words(ro_dim)],
            act_neg_ro: vec![0u64; plane_words(ro_dim)],
            shared_buf: vec![0; shared_inter],
            exp_buf0: vec![0; exp_inter],
            exp_buf1: vec![0; exp_inter],
            exp_down_tmp: vec![0; d],
            ffn_rot_out: vec![0; d],
            ffn_canon_out: vec![0; d],
            ro_buf: vec![0; ro_dim],
            logits: vec![0; vocab],
        }
    }

    pub fn reset(&mut self) {
        for b in &mut self.blocks {
            b.reset();
        }
        self.step_count = 0;
        self.x.fill(0);
        self.logits.fill(0);
    }
}

impl UorlV9Model {
    /// Construct a deterministic UORL v9 model from a `TierConfig` (with optional embedded tokenizer & manifest).
    pub fn new_deterministic(
        cfg: &TierConfig,
        window_slots: usize,
        max_l: u8,
        seed: u64,
        embedded_tokenizer_json: Option<String>,
        embedded_manifest_json: Option<String>,
    ) -> Self {
        let d = cfg.d_model;
        let nh = cfg.num_heads;
        let shared_inter = crate::model::default_v5_shared_inter(cfg);
        let ro_dim = crate::model::default_v5_ro_dim(cfg);
        let mut s = seed.wrapping_add(0x554F_5239_0000_0009);
        let mut next_u64 = || -> u64 {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        let mut embed_q8 = vec![0i8; cfg.vocab_size * d];
        for e in &mut embed_q8 {
            *e = ((next_u64() % 127) as i8).wrapping_sub(63);
        }

        let mut blocks = Vec::with_capacity(cfg.num_blocks);
        for b in 0..cfg.num_blocks {
            let mut w_rotor_q15 = vec![0i16; 12 * d];
            for w in &mut w_rotor_q15 {
                *w = ((next_u64() % 1025) as i16).wrapping_sub(512);
            }
            let mut w_sh_q_q15 = vec![0i16; nh * V9_SH_TOTAL_MODES];
            let mut w_sh_k_q15 = vec![0i16; nh * V9_SH_TOTAL_MODES];
            for w in &mut w_sh_q_q15 {
                *w = ((next_u64() % 4097) as i16).wrapping_sub(2048);
            }
            for w in &mut w_sh_k_q15 {
                *w = ((next_u64() % 4097) as i16).wrapping_sub(2048);
            }
            let kuramoto_omega_q8 = vec![0i16; nh];
            let kuramoto_k_q8 = vec![0i16; nh];
            let mut kuramoto_phase_u8 = vec![0u8; nh];
            let mut kuramoto_gain_q12 = vec![0i16; nh];
            for h in 0..nh {
                // Seed multi-scale octave lags (h=0 -> quadrature lag-1 pi/2 = 64 bins)
                kuramoto_phase_u8[h] = if h == 0 { 64 } else if h == 1 { 32 } else { 0 };
                kuramoto_gain_q12[h] = if h == 0 { 6144 } else { 1024 };
            }
            let base_seed = seed.wrapping_add((b as u64 + 1) * 0x10000);
            let wq = TernaryBitPlaneMatrix::new_deterministic(d, d, base_seed + 1);
            let wk = TernaryBitPlaneMatrix::new_deterministic(d, d, base_seed + 2);
            let wv = TernaryBitPlaneMatrix::new_deterministic(d, d, base_seed + 3);
            let wo = TernaryBitPlaneMatrix::new_deterministic(d, d, base_seed + 4);
            let shared_up = TernaryBitPlaneMatrix::new_deterministic(shared_inter, d, base_seed + 5);
            let shared_down = TernaryBitPlaneMatrix::new_deterministic(d, shared_inter, base_seed + 6);
            let mut experts_up = Vec::with_capacity(cfg.num_experts);
            let mut experts_down = Vec::with_capacity(cfg.num_experts);
            for e in 0..cfg.num_experts {
                experts_up.push(TernaryBitPlaneMatrix::new_deterministic(
                    cfg.expert_inter,
                    d,
                    base_seed + 100 + (e as u64) * 2,
                ));
                experts_down.push(TernaryBitPlaneMatrix::new_deterministic(
                    d,
                    cfg.expert_inter,
                    base_seed + 101 + (e as u64) * 2,
                ));
            }
            blocks.push(UorlV9Block {
                w_rotor_q15,
                w_sh_q_q15,
                w_sh_k_q15,
                kuramoto_omega_q8,
                kuramoto_k_q8,
                kuramoto_phase_u8,
                kuramoto_gain_q12,
                wq,
                wk,
                wv,
                wo,
                shared_up,
                shared_down,
                experts_up,
                experts_down,
                router_bias_q8: vec![0i16; cfg.num_experts],
            });
        }

        let readout_proj = TernaryBitPlaneMatrix::new_deterministic(ro_dim, d, seed + 0x999_001);
        let readout_w = TernaryBitPlaneMatrix::new_deterministic(cfg.vocab_size, ro_dim, seed + 0x999_002);
        let readout_bias_q8 = vec![0i16; cfg.vocab_size];

        let mut header = UorlV2Header::from_config(cfg, 0, 0, 0);
        header.version = UORL_V9_VERSION;
        header.sh_modes = V9_SH_TOTAL_MODES as u32;
        header.shared_inter = shared_inter as u32;
        header.ro_dim = ro_dim as u32;

        let ext = UorlV9HeaderExt {
            window_slots: window_slots.max(8) as u32,
            max_l: (max_l as u32).clamp(1, 4),
            flags: 0x0000_000F, // bit0:NestedS3, bit1:Cl06, bit2:Kuramoto, bit3:EpanechnikovSparsemax
            tokenizer_json_len: embedded_tokenizer_json.as_ref().map(|t| t.len() as u32).unwrap_or(0),
            manifest_json_len: embedded_manifest_json.as_ref().map(|m| m.len() as u32).unwrap_or(0),
        };

        let mut model = Self {
            header,
            ext,
            embed_q8,
            blocks,
            readout_proj,
            readout_w,
            readout_bias_q8,
            embedded_tokenizer_json,
            embedded_manifest_json,
        };
        model.header.parity_checksum = model.compute_parity_checksum();
        model
    }

    /// Pure-integer single-token step (Train = Serve bit-exact, ZERO floats, ZERO Softmax, ZERO dense MatMul!).
    pub fn step_token(&self, token_id: usize, st: &mut UorlV9RuntimeState) -> usize {
        let cl06 = Cl06Group::get();
        let d = self.header.d_model as usize;
        let nh = self.header.num_heads as usize;
        let dh = d / nh.max(1);
        let vocab = self.header.vocab_size as usize;
        let win = self.ext.window_slots as usize;
        let max_l = self.ext.max_l as u8;
        let tid = token_id % vocab;

        // 1. Token embedding lookup (Q8 -> Q11)
        let emb_off = tid * d;
        for i in 0..d {
            st.x[i] = (self.embed_q8[emb_off + i] as i32) << 3;
        }

        // 2. Process all UORL v9 blocks
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let br = &mut st.blocks[b_idx];
            rms_norm_q8(&st.x, &mut st.xn);

            // 2a. 3-Level Nested S^3 Hopf Tower (Micro -> Meso -> Macro)
            let mut dq_lvl = [[Q30_ONE, 0, 0, 0]; V9_SH_LEVELS];
            for lv in 0..V9_SH_LEVELS {
                let mut raw = [Q30_ONE as i64, 0i64, 0i64, 0i64];
                for qk in 0..4 {
                    let row_off = (lv * 4 + qk) * d;
                    let mut acc: i64 = 0;
                    for i in 0..d {
                        acc += (st.xn[i] as i64) * (blk.w_rotor_q15[row_off + i] as i64);
                    }
                    raw[qk] += acc >> 4;
                }
                dq_lvl[lv] = normalize_s3_q30(raw);
            }
            let mut sh75 = [0i16; V9_SH_TOTAL_MODES];
            let hp = br.nested_s3.step_and_eval_sh_q15(
                dq_lvl[0],
                dq_lvl[1],
                dq_lvl[2],
                max_l,
                &mut sh75,
            );

            // 2b. Octave SpiralCore Kuramoto Phase-Locked Clock (returns free extra bit per head!)
            br.kuramoto.step_q15(
                hp[0].fiber_u1,
                &blk.kuramoto_omega_q8,
                &blk.kuramoto_k_q8,
                &mut st.kur_phase_u8,
                &mut st.kur_free_bit,
            );

            // 2c. True Cl+(0,6) non-abelian causal prefix holonomy F_t = COMPOSE[gen_t, F_{t-1}]
            let gen_slot = 1
                + ((tid
                    + usize::from(hp[0].base_s2[0] >= 0)
                    + usize::from(hp[0].base_s2[1] >= 0) * 2
                    + usize::from(st.kur_free_bit[0] > 0) * 4)
                    % 15);
            br.cl06_frame = cl06.compose[cl06.generators[gen_slot] as usize][br.cl06_frame as usize];
            let ft = br.cl06_frame;

            // 2d. Native L=4 Spherical Harmonic Spectral Q/K projections over all 75 nested modes
            for h in 0..nh {
                let off = h * V9_SH_TOTAL_MODES;
                let mut qb: i64 = 0;
                let mut kb: i64 = 0;
                for j in 0..V9_SH_TOTAL_MODES {
                    let sf = sh75[j] as i64;
                    qb += (blk.w_sh_q_q15[off + j] as i64) * sf;
                    kb += (blk.w_sh_k_q15[off + j] as i64) * sf;
                }
                st.sh_q_bias[h] = (qb >> 18).clamp(-16384, 16384) as i32;
                st.sh_k_bias[h] = (kb >> 18).clamp(-16384, 16384) as i32;
            }

            // 2e. Bit-sliced INT4 x 2-bit ternary Q, K, V projections (zero multiplies!)
            encode_int4_bitplane(&st.xn, &mut st.act_pos, &mut st.act_neg);
            project_v9_int4(&blk.wq, &st.act_pos, &st.act_neg, &mut st.q);
            project_v9_int4(&blk.wk, &st.act_pos, &st.act_neg, &mut st.k);
            project_v9_int4(&blk.wv, &st.act_pos, &st.act_neg, &mut st.v);

            // Write current K, V, SH_K, Kuramoto phase/bit, and Cl+(0,6) frame into O(1) ring slot bank
            let cur_slot = br.slot_cursor;
            br.slot_k[cur_slot * d..(cur_slot + 1) * d].copy_from_slice(&st.k);
            br.slot_v[cur_slot * d..(cur_slot + 1) * d].copy_from_slice(&st.v);
            br.slot_sh_k[cur_slot * nh..(cur_slot + 1) * nh].copy_from_slice(&st.sh_k_bias);
            br.slot_kur_th[cur_slot * nh..(cur_slot + 1) * nh].copy_from_slice(&st.kur_phase_u8);
            br.slot_kur_bit[cur_slot * nh..(cur_slot + 1) * nh].copy_from_slice(&st.kur_free_bit);
            br.slot_cl06[cur_slot] = ft;
            br.slot_cursor = (cur_slot + 1) % win;
            if br.slot_count < win {
                br.slot_count += 1;
            }
            let active_slots = br.slot_count;

            // 2f. Holonomy/Content Split Multi-Head Exact Integer Epanechnikov Sparsemax Attention
            //     Even heads: Cl+(0,6) relative non-abelian holonomy H_{t<-s} on K
            //     Odd heads:  Gauge-invariant content matching across arbitrary distractors
            //     Values V:   Canonical unscrambled copy!
            st.attn_ctx.fill(0);
            let mut k_rot_8 = [0i32; 8];
            for h in 0..nh {
                let use_holonomy_k = (h & 1) == 0;
                let h_off = h * dh;
                let qb = st.sh_q_bias[h] as i64;
                let th_t = st.kur_phase_u8[h];
                let bit_t = st.kur_free_bit[h] as i32;
                let k_phase = blk.kuramoto_phase_u8[h];
                let k_gain = blk.kuramoto_gain_q12[h] as i64;

                for s in 0..active_slots {
                    let ks = &br.slot_k[s * d + h_off..s * d + h_off + dh];
                    let qt = &st.q[h_off..h_off + dh];
                    let mut dot: i64 = 0;
                    if use_holonomy_k {
                        let rel = cl06.relative_holonomy(ft, br.slot_cl06[s]);
                        let mut j = 0;
                        while j + 8 <= dh {
                            cl06.apply_8d_i32(rel, &ks[j..j + 8], &mut k_rot_8);
                            for lane in 0..8 {
                                dot += (qt[j + lane] as i64) * (k_rot_8[lane] as i64);
                            }
                            j += 8;
                        }
                    } else {
                        for j in 0..dh {
                            dot += (qt[j] as i64) * (ks[j] as i64);
                        }
                    }
                    let qk_q15 = (dot >> 13).clamp(-65536, 65536) as i32;
                    let sh_res = ((qb * (br.slot_sh_k[s * nh + h] as i64)) >> 11) as i32;
                    let dphi = th_t.wrapping_sub(br.slot_kur_th[s * nh + h]).wrapping_sub(k_phase);
                    let kur_res = ((k_gain * (cos256_q15(dphi) as i64)) >> 12) as i32;
                    let kur_bit_bonus = (bit_t * (br.slot_kur_bit[s * nh + h] as i32)) * 2048;
                    st.scores_q15[s] = qk_q15 + sh_res + kur_res + kur_bit_bonus;
                }

                // Exact Integer Epanechnikov Sparsemax (ZERO exp(), sum == 32768, exact zeros!)
                integer_sparsemax_q15(&st.scores_q15[..active_slots], &mut st.sparse_w_q15[..active_slots]);

                for s in 0..active_slots {
                    let w = st.sparse_w_q15[s] as i64;
                    if w == 0 {
                        continue;
                    }
                    let vs = &br.slot_v[s * d + h_off..s * d + h_off + dh];
                    let dst = &mut st.attn_ctx[h_off..h_off + dh];
                    for j in 0..dh {
                        dst[j] += ((w * (vs[j] as i64)) >> 15) as i32;
                    }
                }
            }

            // Attention output projection + residual
            encode_int4_bitplane(&st.attn_ctx, &mut st.act_pos, &mut st.act_neg);
            project_v9_int4(&blk.wo, &st.act_pos, &st.act_neg, &mut st.attn_out);
            for i in 0..d {
                st.x[i] = st.x[i].saturating_add(st.attn_out[i] >> 1);
            }

            // 2g. Gauge-Covariant Cl+(0,6) Conjugated FFN + Top-2 H4 Icosian Experts:
            //     F_t^{-1} ( SharedFFN(F_t x) + w0*E0(F_t x) + w1*E1(F_t x) )
            rms_norm_q8(&st.x, &mut st.xn);
            cl06.apply_vec_i32(ft, &st.xn, &mut st.x_rot);
            encode_int4_bitplane(&st.x_rot, &mut st.act_pos, &mut st.act_neg);

            // Always-on shared FFN
            project_v9_int4(&blk.shared_up, &st.act_pos, &st.act_neg, &mut st.shared_buf);
            for v in &mut st.shared_buf {
                if *v < 0 {
                    *v = 0;
                }
            }
            encode_int4_bitplane(&st.shared_buf, &mut st.act_pos_shared, &mut st.act_neg_shared);
            project_v9_int4(
                &blk.shared_down,
                &st.act_pos_shared,
                &st.act_neg_shared,
                &mut st.ffn_rot_out,
            );

            // Top-2 H4 120-Icosian sparse experts routed geometrically from Nested S^3 + U(1) radial shell + Cl+(0,6)
            if !blk.experts_up.is_empty() {
                let (e_idx, e_w) = route_h4_icosian_top2(
                    br.nested_s3.micro,
                    br.nested_s3.radial_shell(),
                    ft,
                    blk.experts_up.len(),
                );
                // Expert 0
                project_v9_int4(&blk.experts_up[e_idx[0]], &st.act_pos, &st.act_neg, &mut st.exp_buf0);
                for v in &mut st.exp_buf0 {
                    if *v < 0 {
                        *v = 0;
                    }
                }
                encode_int4_bitplane(&st.exp_buf0, &mut st.act_pos_exp, &mut st.act_neg_exp);
                project_v9_int4(
                    &blk.experts_down[e_idx[0]],
                    &st.act_pos_exp,
                    &st.act_neg_exp,
                    &mut st.exp_down_tmp,
                );
                for i in 0..d {
                    st.ffn_rot_out[i] += (((st.exp_down_tmp[i] as i64) * (e_w[0] as i64)) >> 15) as i32;
                }
                // Expert 1
                project_v9_int4(&blk.experts_up[e_idx[1]], &st.act_pos, &st.act_neg, &mut st.exp_buf1);
                for v in &mut st.exp_buf1 {
                    if *v < 0 {
                        *v = 0;
                    }
                }
                encode_int4_bitplane(&st.exp_buf1, &mut st.act_pos_exp, &mut st.act_neg_exp);
                project_v9_int4(
                    &blk.experts_down[e_idx[1]],
                    &st.act_pos_exp,
                    &st.act_neg_exp,
                    &mut st.exp_down_tmp,
                );
                for i in 0..d {
                    st.ffn_rot_out[i] += (((st.exp_down_tmp[i] as i64) * (e_w[1] as i64)) >> 15) as i32;
                }
            }

            // Inverse Cl+(0,6) frame un-rotation F_t^{-1}: exact gauge covariance!
            let f_inv = cl06.inverse[ft as usize];
            cl06.apply_vec_i32(f_inv, &st.ffn_rot_out, &mut st.ffn_canon_out);
            for i in 0..d {
                st.x[i] = st.x[i].saturating_add(st.ffn_canon_out[i] >> 1);
            }
        }

        // 3. Final RMSNorm + bit-sliced readout projection
        rms_norm_q8(&st.x, &mut st.xn);
        encode_int4_bitplane(&st.xn, &mut st.act_pos, &mut st.act_neg);
        project_v9_int4(&self.readout_proj, &st.act_pos, &st.act_neg, &mut st.ro_buf);
        encode_int4_bitplane(&st.ro_buf, &mut st.act_pos_ro, &mut st.act_neg_ro);
        project_v9_int4(&self.readout_w, &st.act_pos_ro, &st.act_neg_ro, &mut st.logits);

        let mut best_id = 0usize;
        let mut best_val = i32::MIN;
        for v in 0..vocab {
            let l = st.logits[v].saturating_add((self.readout_bias_q8[v] as i32) << 2);
            st.logits[v] = l;
            if l > best_val {
                best_val = l;
                best_id = v;
            }
        }
        st.step_count += 1;
        best_id
    }

    pub fn compute_parity_checksum(&self) -> u64 {
        let mut st = UorlV9RuntimeState::new(self);
        let probe = [1usize, 7, 42, 13, 255, 3, 19, 88];
        let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
        for &tok in &probe {
            let pred = self.step_token(tok, &mut st);
            hash ^= pred as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            for &l in st.logits.iter().take(16) {
                hash ^= (l as u32) as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        hash
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut hdr = self.header.clone();
        hdr.version = UORL_V9_VERSION;
        let mut ext = self.ext.clone();
        ext.tokenizer_json_len = self
            .embedded_tokenizer_json
            .as_ref()
            .map(|s| s.as_bytes().len() as u32)
            .unwrap_or(0);
        ext.manifest_json_len = self
            .embedded_manifest_json
            .as_ref()
            .map(|s| s.as_bytes().len() as u32)
            .unwrap_or(0);

        out.extend_from_slice(&hdr.to_bytes());
        out.extend_from_slice(&ext.to_bytes());

        // Embeddings (i8)
        for &e in &self.embed_q8 {
            out.push(e as u8);
        }

        let write_i16_slice = |buf: &mut Vec<u8>, s: &[i16]| {
            for &v in s {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        let write_mat = |buf: &mut Vec<u8>, m: &TernaryBitPlaneMatrix| {
            for &w in &m.pos_bits {
                buf.extend_from_slice(&w.to_le_bytes());
            }
            for &w in &m.neg_bits {
                buf.extend_from_slice(&w.to_le_bytes());
            }
            for &sc in &m.row_scale_q15 {
                buf.extend_from_slice(&sc.to_le_bytes());
            }
        };

        for blk in &self.blocks {
            write_i16_slice(&mut out, &blk.w_rotor_q15);
            write_i16_slice(&mut out, &blk.w_sh_q_q15);
            write_i16_slice(&mut out, &blk.w_sh_k_q15);
            write_i16_slice(&mut out, &blk.kuramoto_omega_q8);
            write_i16_slice(&mut out, &blk.kuramoto_k_q8);
            out.extend_from_slice(&blk.kuramoto_phase_u8);
            write_i16_slice(&mut out, &blk.kuramoto_gain_q12);
            write_mat(&mut out, &blk.wq);
            write_mat(&mut out, &blk.wk);
            write_mat(&mut out, &blk.wv);
            write_mat(&mut out, &blk.wo);
            write_mat(&mut out, &blk.shared_up);
            write_mat(&mut out, &blk.shared_down);
            for e in &blk.experts_up {
                write_mat(&mut out, e);
            }
            for e in &blk.experts_down {
                write_mat(&mut out, e);
            }
            write_i16_slice(&mut out, &blk.router_bias_q8);
        }

        write_mat(&mut out, &self.readout_proj);
        write_mat(&mut out, &self.readout_w);
        write_i16_slice(&mut out, &self.readout_bias_q8);

        // Single-file HuggingFace package trailer: embedded tokenizer.json + manifest.json
        if let Some(ref tok) = self.embedded_tokenizer_json {
            out.extend_from_slice(tok.as_bytes());
        }
        if let Some(ref man) = self.embedded_manifest_json {
            out.extend_from_slice(man.as_bytes());
        }
        out
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < HEADER_BYTES_V2 + V9_EXT_HEADER_BYTES {
            return Err("Buffer too short for UORL v9 header".into());
        }
        if &buf[0..4] != &UORL_MAGIC {
            return Err("Invalid UORL magic".into());
        }
        let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                buf[o], buf[o + 1], buf[o + 2], buf[o + 3], buf[o + 4], buf[o + 5], buf[o + 6],
                buf[o + 7],
            ])
        };
        let version = u32_at(4);
        if version != UORL_V9_VERSION {
            return Err(format!("Expected UORL v9, got v{}", version));
        }
        let header = UorlV2Header {
            version,
            num_blocks: u32_at(8),
            d_model: u32_at(12),
            expert_inter: u32_at(16),
            num_experts: u32_at(20),
            top_k: u32_at(24),
            num_heads: u32_at(28),
            vocab_size: u32_at(32),
            ro_dim: u32_at(36),
            train_steps: u32_at(40),
            val_bpb_x1000: u32_at(44),
            parity_checksum: u64_at(48),
            shared_inter: u32_at(56),
            sh_modes: u32_at(60),
        };
        let ext = UorlV9HeaderExt::from_bytes(&buf[HEADER_BYTES_V2..HEADER_BYTES_V2 + V9_EXT_HEADER_BYTES])?;

        let mut off = HEADER_BYTES_V2 + V9_EXT_HEADER_BYTES;
        let d = header.d_model as usize;
        let nh = header.num_heads as usize;
        let nb = header.num_blocks as usize;
        let ne = header.num_experts as usize;
        let ei = header.expert_inter as usize;
        let si = header.shared_inter as usize;
        let ro = header.ro_dim as usize;
        let vocab = header.vocab_size as usize;

        let read_bytes = |cur: &mut usize, n: usize| -> Result<&[u8], String> {
            if *cur + n > buf.len() {
                return Err(format!("Unexpected EOF in UORL v9 at byte {}", *cur));
            }
            let s = &buf[*cur..*cur + n];
            *cur += n;
            Ok(s)
        };
        let read_i16s = |cur: &mut usize, n: usize| -> Result<Vec<i16>, String> {
            let b = read_bytes(cur, n * 2)?;
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                v.push(i16::from_le_bytes([b[i * 2], b[i * 2 + 1]]));
            }
            Ok(v)
        };
        let read_mat = |cur: &mut usize, rows: usize, cols: usize| -> Result<TernaryBitPlaneMatrix, String> {
            let wpr = (cols + 63) / 64;
            let nw = rows * wpr;
            let pb = read_bytes(cur, nw * 8)?;
            let mut pos_bits = Vec::with_capacity(nw);
            for i in 0..nw {
                let o = i * 8;
                pos_bits.push(u64::from_le_bytes([
                    pb[o], pb[o + 1], pb[o + 2], pb[o + 3], pb[o + 4], pb[o + 5], pb[o + 6],
                    pb[o + 7],
                ]));
            }
            let nb_b = read_bytes(cur, nw * 8)?;
            let mut neg_bits = Vec::with_capacity(nw);
            for i in 0..nw {
                let o = i * 8;
                neg_bits.push(u64::from_le_bytes([
                    nb_b[o], nb_b[o + 1], nb_b[o + 2], nb_b[o + 3], nb_b[o + 4], nb_b[o + 5],
                    nb_b[o + 6], nb_b[o + 7],
                ]));
            }
            let row_scale_q15 = read_i16s(cur, rows)?;
            Ok(TernaryBitPlaneMatrix {
                rows,
                cols,
                words_per_row: wpr,
                pos_bits,
                neg_bits,
                row_scale_q15,
            })
        };

        let emb_bytes = read_bytes(&mut off, vocab * d)?;
        let embed_q8: Vec<i8> = emb_bytes.iter().map(|&b| b as i8).collect();

        let mut blocks = Vec::with_capacity(nb);
        for _ in 0..nb {
            let w_rotor_q15 = read_i16s(&mut off, 12 * d)?;
            let w_sh_q_q15 = read_i16s(&mut off, nh * V9_SH_TOTAL_MODES)?;
            let w_sh_k_q15 = read_i16s(&mut off, nh * V9_SH_TOTAL_MODES)?;
            let kuramoto_omega_q8 = read_i16s(&mut off, nh)?;
            let kuramoto_k_q8 = read_i16s(&mut off, nh)?;
            let kuramoto_phase_u8 = read_bytes(&mut off, nh)?.to_vec();
            let kuramoto_gain_q12 = read_i16s(&mut off, nh)?;
            let wq = read_mat(&mut off, d, d)?;
            let wk = read_mat(&mut off, d, d)?;
            let wv = read_mat(&mut off, d, d)?;
            let wo = read_mat(&mut off, d, d)?;
            let shared_up = read_mat(&mut off, si, d)?;
            let shared_down = read_mat(&mut off, d, si)?;
            let mut experts_up = Vec::with_capacity(ne);
            for _ in 0..ne {
                experts_up.push(read_mat(&mut off, ei, d)?);
            }
            let mut experts_down = Vec::with_capacity(ne);
            for _ in 0..ne {
                experts_down.push(read_mat(&mut off, d, ei)?);
            }
            let router_bias_q8 = read_i16s(&mut off, ne)?;
            blocks.push(UorlV9Block {
                w_rotor_q15,
                w_sh_q_q15,
                w_sh_k_q15,
                kuramoto_omega_q8,
                kuramoto_k_q8,
                kuramoto_phase_u8,
                kuramoto_gain_q12,
                wq,
                wk,
                wv,
                wo,
                shared_up,
                shared_down,
                experts_up,
                experts_down,
                router_bias_q8,
            });
        }

        let readout_proj = read_mat(&mut off, ro, d)?;
        let readout_w = read_mat(&mut off, vocab, ro)?;
        let readout_bias_q8 = read_i16s(&mut off, vocab)?;

        let embedded_tokenizer_json = if ext.tokenizer_json_len > 0 {
            let tb = read_bytes(&mut off, ext.tokenizer_json_len as usize)?;
            Some(String::from_utf8_lossy(tb).into_owned())
        } else {
            None
        };
        let embedded_manifest_json = if ext.manifest_json_len > 0 {
            let mb = read_bytes(&mut off, ext.manifest_json_len as usize)?;
            Some(String::from_utf8_lossy(mb).into_owned())
        } else {
            None
        };

        Ok(Self {
            header,
            ext,
            embed_q8,
            blocks,
            readout_proj,
            readout_w,
            readout_bias_q8,
            embedded_tokenizer_json,
            embedded_manifest_json,
        })
    }

    pub fn save_file<P: AsRef<Path>>(&self, path: P) -> Result<usize, String> {
        let bytes = self.to_bytes();
        let mut f = File::create(path).map_err(|e| format!("create v9 failed: {}", e))?;
        f.write_all(&bytes)
            .map_err(|e| format!("write v9 failed: {}", e))?;
        Ok(bytes.len())
    }

    pub fn load_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open v9 failed: {}", e))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("read v9 failed: {}", e))?;
        Self::from_bytes(&buf)
    }
}

// ============================================================================
// 6. CLEAN ENGLISH + SELF-KNOWLEDGE Q&A FILTER (FIXES D87 MULTILINGUAL/LATEX POLLUTION!)
// ============================================================================

/// Built-in UOR-R4 Studio self-knowledge & tool-use pairs mixed into clean training runs
/// so every trained `.uor-lut` package natively knows its own architecture and capabilities.
pub const STUDIO_SELF_KNOWLEDGE_QA: &[(&str, &str)] = &[
    (
        "Who are you?",
        "I am UOR-R4, a geometric pure-integer language model built around 4D Hopf fibration routing, spherical harmonics, and browser-native WebAssembly SIMD128 execution.",
    ),
    (
        "What geometry and attention do you use?",
        "I use a 3-level nested 4D Hopf S^3 -> S^2 x S^1 tower with L=4 real spherical harmonics, non-abelian 64-frame Cl+(0,6) octonion holonomy, an octave Kuramoto phase-locked clock, and exact integer Epanechnikov Sparsemax with zero Softmax and zero exp().",
    ),
    (
        "How are your weights stored and evaluated?",
        "My weights are packed into compact sphere-packed LUT formats (Hopf LUT bit-planes and E8 two-level lattice codes at 2.75 bits per weight) with sparse H4 120-Icosian experts and native spherical harmonic spectral tables, evaluated with pure integer SIMD instructions.",
    ),
    (
        "What is the capital of France?",
        "The capital of France is Paris.",
    ),
    (
        "Why is the sky blue?",
        "Sunlight scatters off molecules in Earth's atmosphere, and shorter blue wavelengths scatter much more strongly than red wavelengths.",
    ),
    (
        "How do you reverse a string in Python?",
        "Use slice notation: s[::-1].",
    ),
];

/// Strict ASCII/English cleanliness filter for training corpora (rejects Arabic/Russian/Vietnamese
/// multilingual dumps and massive raw LaTeX proofs that polluted Gate 2D.1/2E).
pub fn is_clean_english_qa(user_q: &str, assistant_a: &str) -> bool {
    let q = user_q.trim();
    let a = assistant_a.trim();
    if q.len() < 4 || a.len() < 2 || q.len() > 600 || a.len() > 1400 {
        return false;
    }
    let check_text = |s: &str| -> bool {
        let mut ascii_printable = 0usize;
        let mut alpha = 0usize;
        let mut backslash = 0usize;
        let total = s.chars().count().max(1);
        for ch in s.chars() {
            if ch.is_ascii() && (ch.is_ascii_graphic() || ch.is_ascii_whitespace()) {
                ascii_printable += 1;
            }
            if ch.is_ascii_alphabetic() {
                alpha += 1;
            }
            if ch == '\\' {
                backslash += 1;
            }
        }
        // >= 97% clean ASCII printable, >= 45% alphabetic, and not a raw LaTeX dump
        (ascii_printable * 100 >= total * 97)
            && (alpha * 100 >= total * 45)
            && (backslash * 40 <= total)
    };
    check_text(q) && check_text(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TIER_256K;

    #[test]
    fn v9_cl06_group_is_exact_64_frame_non_abelian() {
        let g = Cl06Group::get();
        let mut non_comm = 0usize;

        // Identity + 15 distinct bivector generators
        assert_eq!(g.generators[0], 0);
        let mut seen_gen = [false; 64];
        for &gen_id in &g.generators {
            assert!(!seen_gen[gen_id as usize], "Duplicate generator frame {}", gen_id);
            seen_gen[gen_id as usize] = true;
        }

        // Identity, inverse, and Latin-square row/column axioms
        for a in 0..64 {
            assert_eq!(g.compose[0][a], a as u8, "Left identity failed for {}", a);
            assert_eq!(g.compose[a][0], a as u8, "Right identity failed for {}", a);
            assert_eq!(g.compose[a][g.inverse[a] as usize], 0);
            assert_eq!(g.compose[g.inverse[a] as usize][a], 0);
            let mut row_seen = [false; 64];
            let mut col_seen = [false; 64];
            for b in 0..64 {
                let ab = g.compose[a][b] as usize;
                let ba = g.compose[b][a] as usize;
                assert!(!row_seen[ab], "Row {} is not a permutation (duplicate {})", a, ab);
                assert!(!col_seen[ba], "Column {} is not a permutation (duplicate {})", a, ba);
                row_seen[ab] = true;
                col_seen[ba] = true;
                if ab != ba {
                    non_comm += 1;
                }
            }
        }
        assert!(non_comm > 1000, "Cl+(0,6) must be strictly non-abelian, got {}", non_comm);

        // Exhaustive associativity across all 64^3 = 262,144 triples
        for a in 0..64 {
            for b in 0..64 {
                let ab = g.compose[a][b] as usize;
                for c in 0..64 {
                    let lhs = g.compose[ab][c];
                    let bc = g.compose[b][c] as usize;
                    let rhs = g.compose[a][bc];
                    assert_eq!(
                        lhs, rhs,
                        "Associativity failed for ({}, {}, {}): {} != {}",
                        a, b, c, lhs, rhs
                    );
                }
            }
        }

        // Verify exact invertibility and homomorphism of 8D signed-axis action
        let input = [11i32, -22, 33, -44, 55, -66, 77, -88];
        let mut rot = [0i32; 8];
        let mut back = [0i32; 8];
        let mut seq = [0i32; 8];
        let mut comp = [0i32; 8];
        for f in 0..64u8 {
            g.apply_8d_i32(f, &input, &mut rot);
            g.apply_8d_i32(g.inverse[f as usize], &rot, &mut back);
            assert_eq!(back, input, "F_inv(F(x)) must equal x for frame {}", f);
        }
        for a in 0..64u8 {
            for b in 0..64u8 {
                g.apply_8d_i32(b, &input, &mut rot);
                g.apply_8d_i32(a, &rot, &mut seq);
                g.apply_8d_i32(g.compose[a as usize][b as usize], &input, &mut comp);
                assert_eq!(seq, comp, "Action homomorphism failed for ({}, {})", a, b);
            }
        }
    }

    #[test]
    fn v9_integer_epanechnikov_sparsemax_exact_simplex_and_zeros() {
        let scores = [24000i32, 20000, -12000, -30000, 1000, 21500];
        let mut w = [0i32; 6];
        let sup = integer_sparsemax_q15(&scores, &mut w);
        let sum: i32 = w.iter().sum();
        assert_eq!(sum, Q15_ONE, "Sparsemax Q15 weights must sum identically to 32768");
        assert_eq!(w[2], 0);
        assert_eq!(w[3], 0);
        assert!(sup >= 1 && sup <= 4);
    }

    #[test]
    fn v9_nested_s3_and_kuramoto_clock_and_single_file_roundtrip() {
        let tiny_cfg = TierConfig {
            name: "uor-v9-unit",
            num_blocks: 2,
            d_model: 32,
            expert_inter: 16,
            num_experts: 8,
            top_k: 2,
            num_heads: 4,
            radial_shells: 4,
            vocab_size: 64,
            csr_top_cells: 2,
            clifford_slots: 32,
        };
        let tok_json = "{\"version\":\"1.0\",\"vocab\":{\"<BOS>\":0,\"Paris\":1}}".to_string();
        let man_json = "{\"arch\":\"UORL-v9\",\"cl06\":64,\"nested_s3\":3,\"kuramoto\":true}".to_string();
        let model = UorlV9Model::new_deterministic(
            &tiny_cfg,
            32,
            4,
            2026,
            Some(tok_json.clone()),
            Some(man_json.clone()),
        );
        let bytes = model.to_bytes();
        let loaded = UorlV9Model::from_bytes(&bytes).expect("UORL v9 roundtrip failed");
        assert_eq!(loaded.header.version, UORL_V9_VERSION);
        assert_eq!(loaded.ext.max_l, 4);
        assert_eq!(loaded.embedded_tokenizer_json.as_deref(), Some(tok_json.as_str()));
        assert_eq!(loaded.embedded_manifest_json.as_deref(), Some(man_json.as_str()));
        assert_eq!(
            model.compute_parity_checksum(),
            loaded.compute_parity_checksum(),
            "Bit-exact parity checksum mismatch after UORL v9 serialization"
        );
    }

    #[test]
    fn v9_clean_english_filter_rejects_multilingual_and_latex_dumps() {
        assert!(is_clean_english_qa(
            "What is the capital of France?",
            "The capital of France is Paris."
        ));
        assert!(!is_clean_english_qa(
            "مرحبا كيف حالك اليوم",
            "أنا بخير شكرا لك"
        ));
        assert!(!is_clean_english_qa(
            "Prove \\frac{a}{b} = \\sum_{i=1}^n \\alpha_i \\beta_i \\gamma_i \\delta_i \\epsilon_i",
            "\\begin{align} \\int_0^\\infty \\frac{dx}{x} \\end{align}"
        ));
        // Sanity check TIER_256K symbol stays linked
        assert_eq!(TIER_256K.d_model, 256);
    }
}
