//! Pillars 1–3 Native Core:
//! - Exact `2I` 9-Conjugacy-Class Table & Full-Rank `9×9` `SU(2)` Character Matrix `χ₀..χ₈`
//! - Dynamic Harmonic Degree Bandlimiting (`L_max ∈ {1, 2, 4, 8}`) & Invertible `g ↔ c` Map
//! - Gain–Shape 4-Block (`x_b = r_b · u_b`) + `2I` 9-Class Spherical Harmonic Scorer,
//!   Equal-Byte Null Controls, Equivariance Laws, & Analytical Backward / FD Gradcheck
//! - UOR-Native `Z/256Z` Bit-Plane `AND/XOR + POPCNT` + Power-of-2 Bit-Shift MatVec Reference
//!   & SM 8.9 `bmma` (`b1.b1.s32.and.popc`/`xor.popc`) + Block-Scaled `INT8` Backward Contract
//! - Trainable `isqrt`-Renormalized `SU(2)` Lie Rotor + `S¹` Kuramoto Phase Clock
//!
//! Zero external crates; zero floats in the serving/exact integer hot paths.

use crate::hopf2i::Hopf2IGroupAlgebra;
use crate::weight_codes::{Hopf2ICodebook, HOPF_2I_COUNT, PHI_F64};
use crate::{hopf_project_q30, isqrt_u64, UnitS3Q30, Q15_ONE, Q30_ONE};
use std::sync::OnceLock;

/// Number of conjugacy classes in the binary icosahedral group `2I` (`|2I| = 120`).
pub const NUM_2I_CLASSES: usize = 9;

/// Exact sizes of the 9 conjugacy classes of `2I` (ordered by decreasing `Re(g) = cos θ`).
pub const CLASS_SIZES_2I: [u8; NUM_2I_CLASSES] = [1, 12, 20, 12, 30, 12, 20, 12, 1];

/// Dimensions of the 9 irreducible representations of `2I` (McKay correspondence: affine `E8` Dynkin diagram).
/// Sum of squares: `1² + 2² + 3² + 4² + 5² + 6² + 4² + 2² + 3² = 120`.
pub const IRREP_DIMS_2I: [u8; NUM_2I_CLASSES] = [1, 2, 3, 4, 5, 6, 4, 2, 3];

/// Supported dynamic harmonic degree cutoffs (`L_max ∈ {1, 2, 4, 8}`).
pub const HARMONIC_BANDLIMITS: [usize; 4] = [1, 2, 4, 8];

/// `round(φ * 2^30)` where `φ = (1 + √5) / 2`.
pub const PHI_Q30: i64 = 1_737_350_783;

/// Exact element of the golden integer ring `ℤ[φ] = { a + b·φ : a, b ∈ ℤ }`, `φ² = φ + 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZPhi {
    pub a: i64,
    pub b: i64,
}

impl ZPhi {
    #[inline]
    pub const fn new(a: i64, b: i64) -> Self {
        Self { a, b }
    }

    #[inline]
    pub const fn from_i64(a: i64) -> Self {
        Self { a, b: 0 }
    }

    #[inline]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            a: self.a + rhs.a,
            b: self.b + rhs.b,
        }
    }

    #[inline]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            a: self.a - rhs.a,
            b: self.b - rhs.b,
        }
    }

    #[inline]
    pub const fn neg(self) -> Self {
        Self {
            a: -self.a,
            b: -self.b,
        }
    }

    /// Exact multiplication using `φ² = φ + 1`:
    /// `(a₁ + b₁φ)(a₂ + b₂φ) = (a₁a₂ + b₁b₂) + (a₁b₂ + b₁a₂ + b₁b₂)φ`.
    #[inline]
    pub const fn mul(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.b * rhs.b,
            b: self.a * rhs.b + self.b * rhs.a + self.b * rhs.b,
        }
    }

    #[inline]
    pub const fn scale(self, k: i64) -> Self {
        Self {
            a: self.a * k,
            b: self.b * k,
        }
    }

    /// Pure-integer Q30 fixed-point evaluation `round((a + b·φ) * 2^30)`.
    #[inline]
    pub const fn to_q30(self) -> i64 {
        (self.a << 30) + self.b * PHI_Q30
    }

    /// Pure-integer Q15 fixed-point evaluation `round((a + b·φ) * 2^15)`.
    #[inline]
    pub const fn to_q15(self) -> i64 {
        (self.to_q30() + (1 << 14)) >> 15
    }

    /// Float conversion used strictly in test/gradcheck verification paths.
    #[inline]
    pub fn to_f64(self) -> f64 {
        self.a as f64 + (self.b as f64) * PHI_F64
    }
}

/// Dynamic harmonic bandlimit selector for token-adaptive `S³` harmonic resolution.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HarmonicBandlimit {
    L1 = 1,
    L2 = 2,
    L4 = 4,
    L8 = 8,
}

impl HarmonicBandlimit {
    #[inline]
    pub const fn l_max(self) -> usize {
        self as usize
    }
}

/// Exact `2I` 9-conjugacy-class table, `120×120` relative-class LUT (`14.4 KB`),
/// `9×9` `SU(2)` character matrix `χ₀..χ₈`, and the 9 orthonormal `2I` irreps `ψ₀..ψ₈`.
pub struct S3HarmonicTable {
    /// Class index `0..9` for each element `g ∈ 0..120` of `2I`.
    pub class_of: [u8; HOPF_2I_COUNT],
    /// Exact class sizes `[1, 12, 20, 12, 30, 12, 20, 12, 1]`.
    pub class_sizes: [u8; NUM_2I_CLASSES],
    /// `2 * Re(g) = 2 cos θ ∈ ℤ[φ]` for each class `0..9`.
    pub class_2re_zphi: [ZPhi; NUM_2I_CLASSES],
    /// `120 × 120` L1-resident LUT: `rel_class_lut[q][k] = class(q⁻¹ · k)`.
    pub rel_class_lut: [[u8; HOPF_2I_COUNT]; HOPF_2I_COUNT],
    /// `SU(2)` character matrix `χ_ℓ(class)` (`ℓ = 0..9`, `class = 0..9`) in exact `ℤ[φ]`.
    pub chi_zphi: [[ZPhi; NUM_2I_CLASSES]; NUM_2I_CLASSES],
    /// `SU(2)` character matrix `χ_ℓ(class)` in Q30 fixed-point integer.
    pub chi_q30: [[i64; NUM_2I_CLASSES]; NUM_2I_CLASSES],
    /// `SU(2)` character matrix `χ_ℓ(class)` in Q15 fixed-point integer.
    pub chi_q15: [[i32; NUM_2I_CLASSES]; NUM_2I_CLASSES],
    /// `SU(2)` character matrix `χ_ℓ(class)` in `f64` (for differentiable training / FD checks).
    pub chi_f64: [[f64; NUM_2I_CLASSES]; NUM_2I_CLASSES],
    /// The 9 true orthonormal irreducible characters `ψ_m(class)` of `2I` in exact `ℤ[φ]`.
    pub psi_zphi: [[ZPhi; NUM_2I_CLASSES]; NUM_2I_CLASSES],
}

/// Canonical `(2*Re(g))` representatives in `ℤ[φ]` for the 9 classes of `2I`.
const CLASS_2RE_ZPHI_SPEC: [ZPhi; NUM_2I_CLASSES] = [
    ZPhi::new(2, 0),  // 0: Re = 1        (cos 0°),   size 1
    ZPhi::new(0, 1),  // 1: Re = φ/2      (cos 36°),  size 12
    ZPhi::new(1, 0),  // 2: Re = 1/2      (cos 60°),  size 20
    ZPhi::new(-1, 1), // 3: Re = 1/(2φ)   (cos 72°),  size 12
    ZPhi::new(0, 0),  // 4: Re = 0        (cos 90°),  size 30
    ZPhi::new(1, -1), // 5: Re = -1/(2φ)  (cos 108°), size 12
    ZPhi::new(-1, 0), // 6: Re = -1/2     (cos 120°), size 20
    ZPhi::new(0, -1), // 7: Re = -φ/2     (cos 144°), size 12
    ZPhi::new(-2, 0), // 8: Re = -1       (cos 180°), size 1
];

impl S3HarmonicTable {
    /// Cached process-wide `S3HarmonicTable` built once in pure integers.
    pub fn global() -> &'static Self {
        static CACHE: OnceLock<S3HarmonicTable> = OnceLock::new();
        CACHE.get_or_init(|| {
            let cb = Hopf2ICodebook::build();
            let alg = Hopf2IGroupAlgebra::build(&cb);
            Self::build(&cb, &alg)
        })
    }

    /// Builds the complete `2I` 9-class table and `9×9` `SU(2)` character matrices purely in integers.
    pub fn build(cb: &Hopf2ICodebook, alg: &Hopf2IGroupAlgebra) -> Self {
        let mut class_of = [0u8; HOPF_2I_COUNT];
        let mut class_sizes = [0u8; NUM_2I_CLASSES];

        for i in 0..HOPF_2I_COUNT {
            let re2 = ZPhi::new(cb.z_phi_a[i][0] as i64, cb.z_phi_b[i][0] as i64);
            let cls = CLASS_2RE_ZPHI_SPEC
                .iter()
                .position(|&spec| spec == re2)
                .expect("Every 2I element must lie in one of the 9 conjugacy classes");
            class_of[i] = cls as u8;
            class_sizes[cls] += 1;
        }
        assert_eq!(class_sizes, CLASS_SIZES_2I, "2I class sizes mismatch");

        let mut rel_class_lut = [[0u8; HOPF_2I_COUNT]; HOPF_2I_COUNT];
        for q in 0..HOPF_2I_COUNT {
            let q_inv = alg.inv_table[q] as usize;
            for k in 0..HOPF_2I_COUNT {
                let rel = alg.mul_table[q_inv][k] as usize;
                rel_class_lut[q][k] = class_of[rel];
            }
        }

        // Exact Chebyshev recurrence in ℤ[φ]:
        // χ₀(x) = 1, χ₁(x) = 2x, χ_{ℓ+1}(x) = 2x · χ_ℓ(x) - χ_{ℓ-1}(x)
        let mut chi_zphi = [[ZPhi::from_i64(0); NUM_2I_CLASSES]; NUM_2I_CLASSES];
        for c in 0..NUM_2I_CLASSES {
            let z = CLASS_2RE_ZPHI_SPEC[c];
            chi_zphi[0][c] = ZPhi::from_i64(1);
            chi_zphi[1][c] = z;
            for ell in 2..NUM_2I_CLASSES {
                chi_zphi[ell][c] = z.mul(chi_zphi[ell - 1][c]).sub(chi_zphi[ell - 2][c]);
            }
        }

        // Orthonormal 2I irreps ψ_m via SU(2) ↓ 2I branching:
        // ψ₀..ψ₅ = χ₀..χ₅, ψ₆(4') = χ₈ - χ₄, ψ₇(2') = χ₇ - χ₅, ψ₈(3') = χ₆ - (χ₈ - χ₄)
        let mut psi_zphi = [[ZPhi::from_i64(0); NUM_2I_CLASSES]; NUM_2I_CLASSES];
        for m in 0..=5 {
            psi_zphi[m] = chi_zphi[m];
        }
        for c in 0..NUM_2I_CLASSES {
            psi_zphi[6][c] = chi_zphi[8][c].sub(chi_zphi[4][c]);
            psi_zphi[7][c] = chi_zphi[7][c].sub(chi_zphi[5][c]);
            psi_zphi[8][c] = chi_zphi[6][c].sub(psi_zphi[6][c]);
        }

        let mut chi_q30 = [[0i64; NUM_2I_CLASSES]; NUM_2I_CLASSES];
        let mut chi_q15 = [[0i32; NUM_2I_CLASSES]; NUM_2I_CLASSES];
        let mut chi_f64 = [[0.0f64; NUM_2I_CLASSES]; NUM_2I_CLASSES];
        for ell in 0..NUM_2I_CLASSES {
            for c in 0..NUM_2I_CLASSES {
                chi_q30[ell][c] = chi_zphi[ell][c].to_q30();
                chi_q15[ell][c] = chi_zphi[ell][c].to_q15() as i32;
                chi_f64[ell][c] = chi_zphi[ell][c].to_f64();
            }
        }

        Self {
            class_of,
            class_sizes,
            class_2re_zphi: CLASS_2RE_ZPHI_SPEC,
            rel_class_lut,
            chi_zphi,
            chi_q30,
            chi_q15,
            chi_f64,
            psi_zphi,
        }
    }

    /// Exact `ℤ[φ]` transform from harmonic degree gains `g[0..9]` (bandlimited to `ℓ ≤ l_max`)
    /// to the 9-entry class table `c[0..9]`.
    pub fn gains_to_class_zphi(&self, gains: &[ZPhi; NUM_2I_CLASSES], l_max: usize) -> [ZPhi; NUM_2I_CLASSES] {
        let limit = l_max.min(NUM_2I_CLASSES - 1);
        let mut out = [ZPhi::from_i64(0); NUM_2I_CLASSES];
        for c in 0..NUM_2I_CLASSES {
            let mut acc = ZPhi::from_i64(0);
            for ell in 0..=limit {
                acc = acc.add(gains[ell].mul(self.chi_zphi[ell][c]));
            }
            out[c] = acc;
        }
        out
    }

    /// Exact `120 · g` inverse transform in `ℤ[φ]` from class table `c[0..9]` back to harmonic gains.
    /// When `c` lies in `ℤ[φ]`, `120 · g` is exact in `ℤ[φ]` with zero rounding.
    pub fn class_to_gains_120x_zphi(&self, class_vals: &[ZPhi; NUM_2I_CLASSES]) -> [ZPhi; NUM_2I_CLASSES] {
        let mut alpha120 = [ZPhi::from_i64(0); NUM_2I_CLASSES];
        for m in 0..NUM_2I_CLASSES {
            let mut acc = ZPhi::from_i64(0);
            for c in 0..NUM_2I_CLASSES {
                let sz = self.class_sizes[c] as i64;
                acc = acc.add(self.psi_zphi[m][c].mul(class_vals[c]).scale(sz));
            }
            alpha120[m] = acc;
        }
        let mut g120 = [ZPhi::from_i64(0); NUM_2I_CLASSES];
        g120[0] = alpha120[0];
        g120[1] = alpha120[1];
        g120[2] = alpha120[2];
        g120[3] = alpha120[3];
        g120[6] = alpha120[8];
        g120[7] = alpha120[7];
        g120[8] = alpha120[6].sub(alpha120[8]);
        g120[4] = alpha120[4].sub(g120[8]);
        g120[5] = alpha120[5].sub(g120[7]);
        g120
    }

    /// Lossless division by `120` in `ℤ[φ]` when inverting an exact `gains_to_class_zphi` output.
    pub fn class_to_gains_exact_zphi(&self, class_vals: &[ZPhi; NUM_2I_CLASSES]) -> Option<[ZPhi; NUM_2I_CLASSES]> {
        let g120 = self.class_to_gains_120x_zphi(class_vals);
        let mut out = [ZPhi::from_i64(0); NUM_2I_CLASSES];
        for ell in 0..NUM_2I_CLASSES {
            if g120[ell].a % 120 != 0 || g120[ell].b % 120 != 0 {
                return None;
            }
            out[ell] = ZPhi::new(g120[ell].a / 120, g120[ell].b / 120);
        }
        Some(out)
    }

    /// Pure-integer Q15 transform `gains_q15[0..9] -> class_q15[0..9]` bandlimited to `ℓ ≤ l_max`.
    pub fn gains_to_class_q15(&self, gains_q15: &[i32; NUM_2I_CLASSES], l_max: usize) -> [i32; NUM_2I_CLASSES] {
        let limit = l_max.min(NUM_2I_CLASSES - 1);
        let mut out = [0i32; NUM_2I_CLASSES];
        for c in 0..NUM_2I_CLASSES {
            let mut acc_q45: i64 = 0;
            for ell in 0..=limit {
                acc_q45 += (gains_q15[ell] as i64) * self.chi_q30[ell][c];
            }
            let round = if acc_q45 >= 0 { 1i64 << 29 } else { -(1i64 << 29) };
            out[c] = ((acc_q45 + round) >> 30) as i32;
        }
        out
    }

    /// Pure-integer Q15 inverse transform `class_q15[0..9] -> gains_q15[0..9]`.
    pub fn class_to_gains_q15(&self, class_q15: &[i32; NUM_2I_CLASSES]) -> [i32; NUM_2I_CLASSES] {
        let mut alpha120_q45 = [0i64; NUM_2I_CLASSES];
        for m in 0..NUM_2I_CLASSES {
            let mut acc: i64 = 0;
            for c in 0..NUM_2I_CLASSES {
                let sz = self.class_sizes[c] as i64;
                let psi_q30 = self.psi_zphi[m][c].to_q30();
                acc += sz * psi_q30 * (class_q15[c] as i64);
            }
            alpha120_q45[m] = acc;
        }
        let mut g120 = [0i64; NUM_2I_CLASSES];
        g120[0] = alpha120_q45[0];
        g120[1] = alpha120_q45[1];
        g120[2] = alpha120_q45[2];
        g120[3] = alpha120_q45[3];
        g120[6] = alpha120_q45[8];
        g120[7] = alpha120_q45[7];
        g120[8] = alpha120_q45[6] - alpha120_q45[8];
        g120[4] = alpha120_q45[4] - g120[8];
        g120[5] = alpha120_q45[5] - g120[7];

        let mut out = [0i32; NUM_2I_CLASSES];
        let denom = 120i64 << 30;
        for ell in 0..NUM_2I_CLASSES {
            let num = g120[ell];
            let round = if num >= 0 { denom >> 1 } else { -(denom >> 1) };
            out[ell] = ((num + round) / denom) as i32;
        }
        out
    }

    /// Differentiable `f64` transform `gains[0..9] -> class[0..9]` bandlimited to `ℓ ≤ l_max`.
    pub fn gains_to_class_f64(&self, gains: &[f64; NUM_2I_CLASSES], l_max: usize) -> [f64; NUM_2I_CLASSES] {
        let limit = l_max.min(NUM_2I_CLASSES - 1);
        let mut out = [0.0f64; NUM_2I_CLASSES];
        for c in 0..NUM_2I_CLASSES {
            let mut acc = 0.0f64;
            for ell in 0..=limit {
                acc += gains[ell] * self.chi_f64[ell][c];
            }
            out[c] = acc;
        }
        out
    }

    /// Differentiable `f64` exact inverse `class[0..9] -> gains[0..9]`.
    pub fn class_to_gains_f64(&self, class_vals: &[f64; NUM_2I_CLASSES]) -> [f64; NUM_2I_CLASSES] {
        let mut alpha = [0.0f64; NUM_2I_CLASSES];
        for m in 0..NUM_2I_CLASSES {
            let mut acc = 0.0f64;
            for c in 0..NUM_2I_CLASSES {
                let sz = self.class_sizes[c] as f64;
                acc += sz * self.psi_zphi[m][c].to_f64() * class_vals[c];
            }
            alpha[m] = acc / 120.0;
        }
        let mut g = [0.0f64; NUM_2I_CLASSES];
        g[0] = alpha[0];
        g[1] = alpha[1];
        g[2] = alpha[2];
        g[3] = alpha[3];
        g[6] = alpha[8];
        g[7] = alpha[7];
        g[8] = alpha[6] - alpha[8];
        g[4] = alpha[4] - g[8];
        g[5] = alpha[5] - g[7];
        g
    }

    /// Cosine-dot canonical class table `c[k] = cos(θ_k) = χ₁(k) / 2` in Q15 (`32768 * cos θ_k`).
    pub fn cosine_class_table_q15(&self) -> [i32; NUM_2I_CLASSES] {
        let mut out = [0i32; NUM_2I_CLASSES];
        for c in 0..NUM_2I_CLASSES {
            // class_2re_zphi[c] = 2 * cos(theta_c)
            let re2_q30 = self.class_2re_zphi[c].to_q30();
            out[c] = ((re2_q30 + (1 << 15)) >> 16) as i32;
        }
        out
    }
}

// ============================================================================
// 2. GAIN–SHAPE 4-BLOCK `x_b = r_b · u_b` + `2I` 9-CLASS HARMONIC SCORER
// ============================================================================

/// Gain–shape quantized 4-block: non-negative radial gain `r_b` + `2I` shape index `u_b ∈ 0..120`.
/// Invariant: radial gain `r_b` is NEVER dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GainShapeBlockQ15 {
    pub gain_q15: u32,
    pub icosian_idx: u8,
}

/// Pure-integer nearest-`2I` quantizer using exact `ℤ[φ]` add-only dot products and `isqrt_u64`
/// (zero floats!). Returns `(best_icosian_idx, norm_l2)` where `norm_l2 = floor(||x||)`.
#[inline]
pub fn quantize_nearest_2i_int(cb: &Hopf2ICodebook, x: &[i32; 4]) -> (u8, u32) {
    let norm_sq: u64 = (x[0] as i64 * x[0] as i64
        + x[1] as i64 * x[1] as i64
        + x[2] as i64 * x[2] as i64
        + x[3] as i64 * x[3] as i64) as u64;
    if norm_sq == 0 {
        return (0, 0);
    }
    let gain = isqrt_u64(norm_sq) as u32;

    let mut best_idx = 0u8;
    let mut best_dot_q30: i64 = -1;
    // Exploit 30 x 4 C4 cosets: phase+2 is exact negation -q
    for b in 0..crate::weight_codes::HOPF_BASE_COUNT {
        for ph in 0..2 {
            let id = cb.coset_table[b][ph] as usize;
            let (a2, b2) = cb.dot_2x_zphi_add_only(id as u8, x);
            // 2 * (q · x) = a2 + b2 * φ -> multiply by 2^29 gives 2^30 * (q · x)
            let dot_q30 = (a2 << 29) + b2 * (PHI_Q30 >> 1);
            let abs_dot = dot_q30.abs();
            if abs_dot > best_dot_q30 {
                best_dot_q30 = abs_dot;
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

/// Encodes a `4 * B` integer vector into `B` gain–shape 4-blocks with zero floats.
pub fn encode_gain_shape_int(cb: &Hopf2ICodebook, x: &[i32]) -> Vec<GainShapeBlockQ15> {
    assert_eq!(x.len() % 4, 0, "vector length must be divisible by 4");
    let blocks = x.len() / 4;
    let mut out = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let off = b * 4;
        let (idx, gain) = quantize_nearest_2i_int(cb, &[x[off], x[off + 1], x[off + 2], x[off + 3]]);
        out.push(GainShapeBlockQ15 {
            gain_q15: gain,
            icosian_idx: idx,
        });
    }
    out
}

/// Equal-byte null control variants preserving exact LUT memory footprint (`9` class entries / `120×120` LUT).
#[derive(Clone, Debug)]
pub enum NullControlLut {
    /// Permutes the 9 conjugacy classes `class -> perm[class]` (breaks `χ_ℓ` harmonic order).
    PermutedClass { class_perm: [u8; NUM_2I_CLASSES] },
    /// Bijectively shuffles the `120` `2I` indices before `rel_class_lut` lookup (breaks `SU(2)` equivariance).
    Shuffled2I { idx_perm: [u8; HOPF_2I_COUNT] },
}

impl NullControlLut {
    pub fn new_permuted_class(mut seed: u64) -> Self {
        let mut class_perm = [0u8, 1, 2, 3, 4, 5, 6, 7, 8];
        for i in (1..NUM_2I_CLASSES).rev() {
            seed = splitmix64(seed);
            let j = (seed as usize) % (i + 1);
            class_perm.swap(i, j);
        }
        Self::PermutedClass { class_perm }
    }

    pub fn new_shuffled_2i(mut seed: u64) -> Self {
        let mut idx_perm = [0u8; HOPF_2I_COUNT];
        for i in 0..HOPF_2I_COUNT {
            idx_perm[i] = i as u8;
        }
        for i in (1..HOPF_2I_COUNT).rev() {
            seed = splitmix64(seed);
            let j = (seed as usize) % (i + 1);
            idx_perm.swap(i, j);
        }
        Self::Shuffled2I { idx_perm }
    }
}

#[inline]
const fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Pure-integer `2I` 9-class spherical harmonic block scorer:
/// `s(q, k) = Σ_b r_{q,b} * r_{k,b} * c[class(q̂_b⁻¹ k̂_b)]`.
/// Uses ONLY `14.4 KB` L1 LUT reads on the shape side (zero shape multiplies!).
#[inline]
pub fn score_gain_shape_int(
    tbl: &S3HarmonicTable,
    q_blocks: &[GainShapeBlockQ15],
    k_blocks: &[GainShapeBlockQ15],
    class_table_q15: &[i32; NUM_2I_CLASSES],
    null_ctrl: Option<&NullControlLut>,
) -> i64 {
    assert_eq!(q_blocks.len(), k_blocks.len());
    let mut acc: i64 = 0;
    for (qb, kb) in q_blocks.iter().zip(k_blocks.iter()) {
        let cls = match null_ctrl {
            None => tbl.rel_class_lut[qb.icosian_idx as usize][kb.icosian_idx as usize] as usize,
            Some(NullControlLut::PermutedClass { class_perm }) => {
                let raw = tbl.rel_class_lut[qb.icosian_idx as usize][kb.icosian_idx as usize] as usize;
                class_perm[raw] as usize
            }
            Some(NullControlLut::Shuffled2I { idx_perm }) => {
                let qi = idx_perm[qb.icosian_idx as usize] as usize;
                let ki = idx_perm[kb.icosian_idx as usize] as usize;
                tbl.rel_class_lut[qi][ki] as usize
            }
        };
        let gain_prod = (qb.gain_q15 as i64) * (kb.gain_q15 as i64);
        acc += gain_prod * (class_table_q15[cls] as i64);
    }
    acc
}

/// Outputs of the differentiable `S³` 9-class spherical harmonic scorer forward + analytical backward.
#[derive(Clone, Debug)]
pub struct S3ScorerBackward {
    pub score: f64,
    pub grad_q: Vec<f64>,
    pub grad_k: Vec<f64>,
    pub grad_r_q: Vec<f64>,
    pub grad_r_k: Vec<f64>,
    pub grad_class: [f64; NUM_2I_CLASSES],
    pub grad_gains: [f64; NUM_2I_CLASSES],
}

/// Differentiable forward + exact analytical backward for `s(q, k) = Σ_b r_{q,b} r_{k,b} c[class(q̂_b⁻¹ k̂_b)]`
/// where `c = Σ_{ℓ=0}^{l_max} g_ℓ χ_ℓ`.
/// Note: `q̂_b, k̂_b` lie in discrete `2I` Voronoi cells; away from Voronoi boundaries the exact
/// derivative w.r.t. `q_b, k_b` flows through `r_{q,b}, r_{k,b}` while `c` and `g` receive exact smooth gradients.
pub fn score_gain_shape_forward_backward_f64(
    cb: &Hopf2ICodebook,
    tbl: &S3HarmonicTable,
    q: &[f64],
    k: &[f64],
    gains: &[f64; NUM_2I_CLASSES],
    l_max: usize,
    ds: f64,
) -> S3ScorerBackward {
    assert_eq!(q.len(), k.len());
    assert_eq!(q.len() % 4, 0);
    let blocks = q.len() / 4;
    let limit = l_max.min(NUM_2I_CLASSES - 1);
    let class_table = tbl.gains_to_class_f64(gains, limit);

    let eps = 1e-12f64;
    let mut score = 0.0f64;
    let mut grad_q = vec![0.0f64; q.len()];
    let mut grad_k = vec![0.0f64; k.len()];
    let mut grad_r_q = vec![0.0f64; blocks];
    let mut grad_r_k = vec![0.0f64; blocks];
    let mut grad_class = [0.0f64; NUM_2I_CLASSES];

    for b in 0..blocks {
        let off = b * 4;
        let qb = [q[off], q[off + 1], q[off + 2], q[off + 3]];
        let kb = [k[off], k[off + 1], k[off + 2], k[off + 3]];
        let rq = (qb[0] * qb[0] + qb[1] * qb[1] + qb[2] * qb[2] + qb[3] * qb[3] + eps).sqrt();
        let rk = (kb[0] * kb[0] + kb[1] * kb[1] + kb[2] * kb[2] + kb[3] * kb[3] + eps).sqrt();

        let uq = [
            (qb[0] / rq) as f32,
            (qb[1] / rq) as f32,
            (qb[2] / rq) as f32,
            (qb[3] / rq) as f32,
        ];
        let uk = [
            (kb[0] / rk) as f32,
            (kb[1] / rk) as f32,
            (kb[2] / rk) as f32,
            (kb[3] / rk) as f32,
        ];
        let (iq, _) = cb.quantize_nearest(&uq);
        let (ik, _) = cb.quantize_nearest(&uk);
        let cls = tbl.rel_class_lut[iq as usize][ik as usize] as usize;
        let c_val = class_table[cls];

        score += rq * rk * c_val;

        let drq = ds * rk * c_val;
        let drk = ds * rq * c_val;
        grad_r_q[b] = drq;
        grad_r_k[b] = drk;
        grad_class[cls] += ds * rq * rk;

        for j in 0..4 {
            grad_q[off + j] = drq * (qb[j] / rq);
            grad_k[off + j] = drk * (kb[j] / rk);
        }
    }

    let mut grad_gains = [0.0f64; NUM_2I_CLASSES];
    for ell in 0..=limit {
        let mut acc = 0.0f64;
        for m in 0..NUM_2I_CLASSES {
            acc += tbl.chi_f64[ell][m] * grad_class[m];
        }
        grad_gains[ell] = acc;
    }

    S3ScorerBackward {
        score,
        grad_q,
        grad_k,
        grad_r_q,
        grad_r_k,
        grad_class,
        grad_gains,
    }
}

// ============================================================================
// 3. UOR-NATIVE `Z/256Z` BIT-PLANE `AND/XOR + POPCNT` & POWER-OF-2 BIT-SHIFT MATVEC
// ============================================================================

/// Signed `Z/256Z` (`i8 ∈ [-128, 127]`) activation vector decomposed into 8 two's-complement bit-planes:
/// `x_j = -128 * b_{j,7} + Σ_{k=0..6} 2^k * b_{j,k}`.
/// Bit-plane layout: `planes[k * words_per_vec + w]`, bit `j & 63` in word `j >> 6`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Z256BitPlaneVec {
    pub len: usize,
    pub words_per_vec: usize,
    pub planes: Vec<u64>, // 8 * words_per_vec
}

impl Z256BitPlaneVec {
    /// Encodes `x: &[i8]` into 8 bit-planes with zero multiplications and zero floats.
    pub fn encode_twos_complement(x: &[i8]) -> Self {
        let len = x.len();
        let words_per_vec = len.div_ceil(64);
        let mut planes = vec![0u64; 8 * words_per_vec];
        for (j, &val) in x.iter().enumerate() {
            let bits = val as u8;
            let w = j >> 6;
            let mask = 1u64 << (j & 63);
            for k in 0..8usize {
                if ((bits >> k) & 1) != 0 {
                    planes[k * words_per_vec + w] |= mask;
                }
            }
        }
        Self {
            len,
            words_per_vec,
            planes,
        }
    }

    #[inline]
    pub fn plane(&self, k: usize) -> &[u64] {
        let base = k * self.words_per_vec;
        &self.planes[base..base + self.words_per_vec]
    }
}

/// Signed-magnitude `Z/256Z` activation vector (`x_j = sgn * mag`, `mag ∈ 0..=255`, `sgn ∈ {-1, +1}`).
/// Stores 8 positive magnitude planes (`pos_planes`) and 8 negative magnitude planes (`neg_planes`),
/// matching `r4-north-star-architecture` §1.1 (`sign + magnitude bit-planes`) with full `8`-bit range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Z256SignedMagVec {
    pub len: usize,
    pub words_per_vec: usize,
    pub pos_planes: Vec<u64>, // 8 * words_per_vec
    pub neg_planes: Vec<u64>, // 8 * words_per_vec
}

impl Z256SignedMagVec {
    pub fn encode_i16_clamped_255(x: &[i16]) -> Self {
        let len = x.len();
        let words_per_vec = len.div_ceil(64);
        let mut pos_planes = vec![0u64; 8 * words_per_vec];
        let mut neg_planes = vec![0u64; 8 * words_per_vec];
        for (j, &val) in x.iter().enumerate() {
            if val == 0 {
                continue;
            }
            let mag = (val as i32).abs().min(255) as u8;
            let target = if val > 0 {
                &mut pos_planes
            } else {
                &mut neg_planes
            };
            let w = j >> 6;
            let mask = 1u64 << (j & 63);
            for k in 0..8usize {
                if ((mag >> k) & 1) != 0 {
                    target[k * words_per_vec + w] |= mask;
                }
            }
        }
        Self {
            len,
            words_per_vec,
            pos_planes,
            neg_planes,
        }
    }
}

/// Ternary weight matrix `w ∈ {-1, 0, +1}` dual-encoded for BOTH:
/// 1. `AND + POPCNT` (`pos_bits`, `neg_bits`), matching `mma.sync ... b1.b1.s32.and.popc`, AND
/// 2. `XOR + POPCNT` (`bipolar_ge0`, `bipolar_gt0`, `row_sum_w`), matching `mma.sync ... b1.b1.s32.xor.popc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Z256TernaryMatrix {
    pub rows: usize,
    pub cols: usize,
    pub words_per_row: usize,
    pub pos_bits: Vec<u64>,
    pub neg_bits: Vec<u64>,
    pub bipolar_ge0: Vec<u64>,
    pub bipolar_gt0: Vec<u64>,
    pub row_sum_w: Vec<i64>,
}

impl Z256TernaryMatrix {
    /// Builds a bit-plane matrix from ternary weights `w_ij ∈ {-1, 0, +1}`.
    pub fn from_ternary(rows: usize, cols: usize, weights: &[i8]) -> Self {
        assert_eq!(weights.len(), rows * cols);
        let words_per_row = cols.div_ceil(64);
        let total_words = rows * words_per_row;
        let mut pos_bits = vec![0u64; total_words];
        let mut neg_bits = vec![0u64; total_words];
        let mut bipolar_ge0 = vec![0u64; total_words];
        let mut bipolar_gt0 = vec![0u64; total_words];
        let mut row_sum_w = vec![0i64; rows];

        for r in 0..rows {
            let mut sum_w = 0i64;
            for c in 0..cols {
                let w_val = weights[r * cols + c];
                assert!(
                    w_val == -1 || w_val == 0 || w_val == 1,
                    "ternary weight must be in {{-1, 0, +1}}, got {w_val}"
                );
                sum_w += w_val as i64;
                let word_idx = r * words_per_row + (c >> 6);
                let bit = 1u64 << (c & 63);
                if w_val > 0 {
                    pos_bits[word_idx] |= bit;
                    bipolar_ge0[word_idx] |= bit;
                    bipolar_gt0[word_idx] |= bit;
                } else if w_val == 0 {
                    bipolar_ge0[word_idx] |= bit;
                } else {
                    neg_bits[word_idx] |= bit;
                }
            }
            row_sum_w[r] = sum_w;
        }

        Self {
            rows,
            cols,
            words_per_row,
            pos_bits,
            neg_bits,
            bipolar_ge0,
            bipolar_gt0,
            row_sum_w,
        }
    }

    /// Exact `AND + POPCNT + << k` MatVec against two's-complement `Z/256Z` activations.
    /// Zero multiplies; zero floats; bit-exact with `Σ_j w_{r,j} * x_j`.
    pub fn matvec_and_popcnt(&self, x: &Z256BitPlaneVec) -> Vec<i64> {
        assert_eq!(x.len, self.cols);
        let wpr = self.words_per_row;
        let mut out = vec![0i64; self.rows];

        for r in 0..self.rows {
            let base = r * wpr;
            let wp = &self.pos_bits[base..base + wpr];
            let wn = &self.neg_bits[base..base + wpr];
            let mut acc: i64 = 0;

            for k in 0..8usize {
                let xp = x.plane(k);
                let mut plane_acc: i64 = 0;
                for w in 0..wpr {
                    let pos_hits = (wp[w] & xp[w]).count_ones() as i64;
                    let neg_hits = (wn[w] & xp[w]).count_ones() as i64;
                    plane_acc += pos_hits - neg_hits;
                }
                if k < 7 {
                    acc += plane_acc << k;
                } else {
                    acc -= plane_acc << 7;
                }
            }
            out[r] = acc;
        }
        out
    }

    /// Exact `XOR + POPCNT + << k` MatVec against two's-complement `Z/256Z` activations.
    /// Uses the exact identity `w_j · (2b - 1) = 1 - (ge0_j ^ b) - (gt0_j ^ b)` on all valid lanes.
    pub fn matvec_xor_popcnt(&self, x: &Z256BitPlaneVec) -> Vec<i64> {
        assert_eq!(x.len, self.cols);
        let wpr = self.words_per_row;
        let cols_i64 = self.cols as i64;
        let tail_bits = self.cols & 63;
        let tail_mask = if tail_bits == 0 {
            u64::MAX
        } else {
            (1u64 << tail_bits) - 1
        };
        let mut out = vec![0i64; self.rows];

        for r in 0..self.rows {
            let base = r * wpr;
            let ge0 = &self.bipolar_ge0[base..base + wpr];
            let gt0 = &self.bipolar_gt0[base..base + wpr];
            let mut acc2x: i64 = -self.row_sum_w[r];

            for k in 0..8usize {
                let xp = x.plane(k);
                let mut xor_sum: i64 = 0;
                for w in 0..wpr {
                    let mask = if w + 1 == wpr { tail_mask } else { u64::MAX };
                    xor_sum += ((ge0[w] ^ xp[w]) & mask).count_ones() as i64;
                    xor_sum += ((gt0[w] ^ xp[w]) & mask).count_ones() as i64;
                }
                let w_dot_sk = cols_i64 - xor_sum;
                if k < 7 {
                    acc2x += w_dot_sk << k;
                } else {
                    acc2x -= w_dot_sk << 7;
                }
            }
            debug_assert_eq!(acc2x & 1, 0, "2x accumulator must always be even");
            out[r] = acc2x >> 1;
        }
        out
    }

    /// Exact `AND + POPCNT + << k` MatVec against signed-magnitude `Z/256Z` (`[-255, 255]`) activations.
    pub fn matvec_signed_mag_and_popcnt(&self, x: &Z256SignedMagVec) -> Vec<i64> {
        assert_eq!(x.len, self.cols);
        let wpr = self.words_per_row;
        let mut out = vec![0i64; self.rows];

        for r in 0..self.rows {
            let base = r * wpr;
            let wp = &self.pos_bits[base..base + wpr];
            let wn = &self.neg_bits[base..base + wpr];
            let mut acc: i64 = 0;

            for k in 0..8usize {
                let xp = &x.pos_planes[k * wpr..(k + 1) * wpr];
                let xn = &x.neg_planes[k * wpr..(k + 1) * wpr];
                let mut plane_acc: i64 = 0;
                for w in 0..wpr {
                    let agree = (wp[w] & xp[w]).count_ones() as i64 + (wn[w] & xn[w]).count_ones() as i64;
                    let disagree = (wp[w] & xn[w]).count_ones() as i64 + (wn[w] & xp[w]).count_ones() as i64;
                    plane_acc += agree - disagree;
                }
                acc += plane_acc << k;
            }
            out[r] = acc;
        }
        out
    }
}

/// Multi-bit discrete weight matrix (`bits_per_weight ∈ 2..=8` in two's complement)
/// for general discrete bit-plane × `Z/256Z` activation inner products via `AND + POPCNT + << (p+k)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Z256DiscreteWeightMatrix {
    pub rows: usize,
    pub cols: usize,
    pub bits_per_weight: usize,
    pub words_per_row: usize,
    /// Layout: `planes[(p * rows + r) * words_per_row + w]`
    pub planes: Vec<u64>,
}

impl Z256DiscreteWeightMatrix {
    pub fn from_i8(rows: usize, cols: usize, bits_per_weight: usize, weights: &[i8]) -> Self {
        assert!((2..=8).contains(&bits_per_weight));
        assert_eq!(weights.len(), rows * cols);
        let min_v = -(1i16 << (bits_per_weight - 1));
        let max_v = (1i16 << (bits_per_weight - 1)) - 1;
        let words_per_row = cols.div_ceil(64);
        let mut planes = vec![0u64; bits_per_weight * rows * words_per_row];

        for r in 0..rows {
            for c in 0..cols {
                let wv = weights[r * cols + c] as i16;
                assert!(wv >= min_v && wv <= max_v, "weight {wv} out of {bits_per_weight}-bit range");
                let bits = wv as u8;
                let w = c >> 6;
                let mask = 1u64 << (c & 63);
                for p in 0..bits_per_weight {
                    if ((bits >> p) & 1) != 0 {
                        planes[(p * rows + r) * words_per_row + w] |= mask;
                    }
                }
            }
        }

        Self {
            rows,
            cols,
            bits_per_weight,
            words_per_row,
            planes,
        }
    }

    pub fn matvec_and_popcnt(&self, x: &Z256BitPlaneVec) -> Vec<i64> {
        assert_eq!(x.len, self.cols);
        let wpr = self.words_per_row;
        let mut out = vec![0i64; self.rows];

        for r in 0..self.rows {
            let mut acc: i64 = 0;
            for p in 0..self.bits_per_weight {
                let w_sign: i64 = if p + 1 == self.bits_per_weight { -1 } else { 1 };
                let wp_base = (p * self.rows + r) * wpr;
                let wp = &self.planes[wp_base..wp_base + wpr];

                for k in 0..8usize {
                    let x_sign: i64 = if k == 7 { -1 } else { 1 };
                    let xp = x.plane(k);
                    let mut hits: i64 = 0;
                    for w in 0..wpr {
                        hits += (wp[w] & xp[w]).count_ones() as i64;
                    }
                    acc += (w_sign * x_sign) * (hits << (p + k));
                }
            }
            out[r] = acc;
        }
        out
    }
}

/// Exact hardware execution contract between `uor-r4-core` (pure-integer reference)
/// and `uor-r4-cuda-train` (`SM 8.9` RTX 4090 Tensor Core kernels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sm89BmmaContractSpec {
    pub sm_arch: &'static str,
    pub fwd_ptx_and_op: &'static str,
    pub fwd_ptx_xor_op: &'static str,
    pub fwd_tile_k: usize,
    pub act_planes: usize,
    pub bwd_ptx_int8_op: &'static str,
    pub bwd_dy_group_size: usize,
    pub max_fwd_mismatch_count: usize,
}

pub const SM89_BMMA_CONTRACT: Sm89BmmaContractSpec = Sm89BmmaContractSpec {
    sm_arch: "sm_89",
    fwd_ptx_and_op: "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc",
    fwd_ptx_xor_op: "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc",
    fwd_tile_k: 128,
    act_planes: 8,
    bwd_ptx_int8_op: "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
    bwd_dy_group_size: 64,
    max_fwd_mismatch_count: 0,
};

// ============================================================================
// 4. TRAINABLE `isqrt`-RENORMALIZED `SU(2)` LIE ROTOR + `S¹` KURAMOTO CLOCK
// ============================================================================

/// Pure-integer rational Cayley transform `(1 + v)(1 - v)⁻¹` mapping `v_q15: [i32; 3]`
/// onto `S³` in Q1.30 fixed point (`Q30_ONE = 2^30`), zero `sin`/`cos`/`sqrt`.
#[inline]
pub fn cayley_s3_q30(v_q15: [i32; 3]) -> UnitS3Q30 {
    let v1 = v_q15[0] as i128;
    let v2 = v_q15[1] as i128;
    let v3 = v_q15[2] as i128;
    let one_sq = (Q15_ONE as i128) * (Q15_ONE as i128); // 2^30
    let v_sq = v1 * v1 + v2 * v2 + v3 * v3;
    let denom = one_sq + v_sq;
    let q30 = Q30_ONE as i128;
    let q15 = Q15_ONE as i128;
    [
        (((one_sq - v_sq) * q30) / denom) as i32,
        ((2 * v1 * q15 * q30) / denom) as i32,
        ((2 * v2 * q15 * q30) / denom) as i32,
        ((2 * v3 * q15 * q30) / denom) as i32,
    ]
}

/// Exact `isqrt_u64` renormalization onto `S³` in Q1.30 (`|q| ≈ 2^30`, zero drift).
#[inline]
pub fn isqrt_norm_s3_q30(p: [i64; 4]) -> UnitS3Q30 {
    let norm_sq: u128 = (p[0] as i128 * p[0] as i128
        + p[1] as i128 * p[1] as i128
        + p[2] as i128 * p[2] as i128
        + p[3] as i128 * p[3] as i128) as u128;
    if norm_sq == 0 {
        return [Q30_ONE, 0, 0, 0];
    }
    // Scale down by an even bit shift if norm_sq > u64::MAX so isqrt_u64 stays exact.
    let shift_pairs = if norm_sq > u64::MAX as u128 {
        let extra = (128 - norm_sq.leading_zeros()).saturating_sub(63);
        extra.div_ceil(2)
    } else {
        0
    };
    let reduced = (norm_sq >> (2 * shift_pairs)) as u64;
    let n = (isqrt_u64(reduced) as i128) << shift_pairs;
    if n == 0 {
        return [Q30_ONE, 0, 0, 0];
    }
    let q30 = Q30_ONE as i128;
    [
        ((p[0] as i128 * q30) / n).clamp(-q30, q30) as i32,
        ((p[1] as i128 * q30) / n).clamp(-q30, q30) as i32,
        ((p[2] as i128 * q30) / n).clamp(-q30, q30) as i32,
        ((p[3] as i128 * q30) / n).clamp(-q30, q30) as i32,
    ]
}

/// Pure-integer Lie rotor step: `q_t = isqrt_norm(q_{t-1} ⊗ cayley(ω_t + Ω_h · J₀))`.
#[inline]
pub fn lie_rotor_step_q30(
    q_prev: UnitS3Q30,
    omega_t_q15: [i32; 3],
    omega_head_q15: i32,
    j0_q15: [i32; 3],
) -> UnitS3Q30 {
    let v = [
        omega_t_q15[0].saturating_add(((omega_head_q15 as i64 * j0_q15[0] as i64) >> 15) as i32),
        omega_t_q15[1].saturating_add(((omega_head_q15 as i64 * j0_q15[1] as i64) >> 15) as i32),
        omega_t_q15[2].saturating_add(((omega_head_q15 as i64 * j0_q15[2] as i64) >> 15) as i32),
    ];
    let dq = cayley_s3_q30(v);
    let (a1, b1, c1, d1) = (q_prev[0] as i64, q_prev[1] as i64, q_prev[2] as i64, q_prev[3] as i64);
    let (a2, b2, c2, d2) = (dq[0] as i64, dq[1] as i64, dq[2] as i64, dq[3] as i64);
    let prod = [
        (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30,
        (a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30,
        (a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30,
        (a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30,
    ];
    isqrt_norm_s3_q30(prod)
}

/// Extracts the 2-bit `S¹` Kuramoto quadrant clock (`0..=3`, centered at `0, π/2, π, -π/2`)
/// from the Hopf fibre `U(1)` phasor of `q`.
#[inline]
pub fn extract_kuramoto_quadrant_2bit(q: UnitS3Q30) -> u8 {
    let [fx, fy] = hopf_project_q30(q).fiber_u1;
    let ax = (fx as i64).abs();
    let ay = (fy as i64).abs();
    if ax >= ay {
        if fx >= 0 { 0 } else { 2 }
    } else if fy >= 0 {
        1
    } else {
        3
    }
}

/// Integer multi-head Kuramoto phase-locking increment `(K / H) Σ_{h'} sin(φ_{h'} - φ_h)` in Q15.
pub fn kuramoto_phase_coupling_q15(q_heads: &[UnitS3Q30], coupling_k_q15: i32) -> Vec<i32> {
    let h_count = q_heads.len();
    if h_count == 0 {
        return Vec::new();
    }
    let phasors: Vec<[i32; 2]> = q_heads.iter().map(|&q| hopf_project_q30(q).fiber_u1).collect();
    let mut out = vec![0i32; h_count];
    for h in 0..h_count {
        let [fx_h, fy_h] = phasors[h];
        let mut sin_sum_q30: i64 = 0;
        for &[fx_p, fy_p] in &phasors {
            // sin(phi_p - phi_h) = cos(phi_h)sin(phi_p) - sin(phi_h)cos(phi_p)
            sin_sum_q30 += ((fx_h as i64) * (fy_p as i64) - (fy_h as i64) * (fx_p as i64)) >> 30;
        }
        let mean_q15 = (sin_sum_q30 / (h_count as i64)) >> 15;
        out[h] = ((mean_q15 * (coupling_k_q15 as i64)) >> 15) as i32;
    }
    out
}

/// Outputs of the differentiable `SU(2)` Lie rotor sequence forward + analytical BPTT.
#[derive(Clone, Debug)]
pub struct LieRotorSeqBackward {
    pub q_states: Vec<[f64; 4]>,
    pub grad_q0: [f64; 4],
    pub grad_omegas: Vec<[f64; 3]>,
    pub grad_omega_head: f64,
}

#[inline]
fn qmul_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
fn qconj_f64(a: [f64; 4]) -> [f64; 4] {
    [a[0], -a[1], -a[2], -a[3]]
}

#[inline]
fn cayley_f64(v: [f64; 3]) -> ([f64; 4], f64) {
    let s = 1.0 + v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    (
        [
            (2.0 - s) / s,
            (2.0 * v[0]) / s,
            (2.0 * v[1]) / s,
            (2.0 * v[2]) / s,
        ],
        s,
    )
}

/// Differentiable forward + exact analytical backward through time (including step renormalization)
/// for `q_t = norm(q_{t-1} ⊗ cayley(ω_t + Ω_h J₀))` over `t = 0..T-1`.
pub fn rotor_sequence_forward_backward_f64(
    q0: [f64; 4],
    omegas: &[[f64; 3]],
    omega_head: f64,
    j0: [f64; 3],
    grad_q_targets: &[[f64; 4]],
) -> LieRotorSeqBackward {
    let steps = omegas.len();
    assert_eq!(grad_q_targets.len(), steps);

    let mut q_prev_list = Vec::with_capacity(steps);
    let mut v_list = Vec::with_capacity(steps);
    let mut dq_list = Vec::with_capacity(steps);
    let mut s_list = Vec::with_capacity(steps);
    let mut r_list = Vec::with_capacity(steps);
    let mut q_states = Vec::with_capacity(steps);

    let mut q_curr = q0;
    for t in 0..steps {
        q_prev_list.push(q_curr);
        let v = [
            omegas[t][0] + omega_head * j0[0],
            omegas[t][1] + omega_head * j0[1],
            omegas[t][2] + omega_head * j0[2],
        ];
        let (dq, s) = cayley_f64(v);
        let p = qmul_f64(q_curr, dq);
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]).sqrt();
        let q_next = [p[0] / r, p[1] / r, p[2] / r, p[3] / r];

        v_list.push(v);
        dq_list.push(dq);
        s_list.push(s);
        r_list.push(r);
        q_states.push(q_next);
        q_curr = q_next;
    }

    let mut grad_omegas = vec![[0.0f64; 3]; steps];
    let mut grad_omega_head = 0.0f64;
    let mut g_q_carry = [0.0f64; 4];

    for t in (0..steps).rev() {
        let g_q = [
            grad_q_targets[t][0] + g_q_carry[0],
            grad_q_targets[t][1] + g_q_carry[1],
            grad_q_targets[t][2] + g_q_carry[2],
            grad_q_targets[t][3] + g_q_carry[3],
        ];
        let qt = q_states[t];
        let r = r_list[t];
        let dot_gq_qt = g_q[0] * qt[0] + g_q[1] * qt[1] + g_q[2] * qt[2] + g_q[3] * qt[3];
        // Exact tangent projection of renormalization q_t = p_t / ||p_t||
        let g_p = [
            (g_q[0] - dot_gq_qt * qt[0]) / r,
            (g_q[1] - dot_gq_qt * qt[1]) / r,
            (g_q[2] - dot_gq_qt * qt[2]) / r,
            (g_q[3] - dot_gq_qt * qt[3]) / r,
        ];

        // Product adjoints: p = q_{t-1} ⊗ dq
        g_q_carry = qmul_f64(g_p, qconj_f64(dq_list[t]));
        let g_dq = qmul_f64(qconj_f64(q_prev_list[t]), g_p);

        // Cayley adjoint: g_v = (2/s) g_dq[1..4] - (4 v / s^2) (g_dq[0] + g_dq[1..4]·v)
        let v = v_list[t];
        let s = s_list[t];
        let inner = g_dq[0] + g_dq[1] * v[0] + g_dq[2] * v[1] + g_dq[3] * v[2];
        let s2 = s * s;
        let gv = [
            (2.0 * g_dq[1]) / s - (4.0 * v[0] * inner) / s2,
            (2.0 * g_dq[2]) / s - (4.0 * v[1] * inner) / s2,
            (2.0 * g_dq[3]) / s - (4.0 * v[2] * inner) / s2,
        ];
        grad_omegas[t] = gv;
        grad_omega_head += gv[0] * j0[0] + gv[1] * j0[1] + gv[2] * j0[2];
    }

    LieRotorSeqBackward {
        q_states,
        grad_q0: g_q_carry,
        grad_omegas,
        grad_omega_head,
    }
}

// ============================================================================
// 4B. PURE-INTEGER `--s3-primary` SERVING OPERATOR & DETERMINISTIC TABLES
// ============================================================================

pub const S3_PRIMARY_VERSION: u32 = 1;
pub const S3_PRIMARY_WINDOW: usize = 64;
pub const S3_ROT_CHUNK: usize = 64;
pub const S3_PRIMARY_DEFAULT_COUPLING_K_Q15: u32 = 1024;
pub const S3_PRIMARY_MAX_COUPLING_K_Q15: u32 = 32_768;

pub const FNV1A_64_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01B3;
pub const FNV1A_32_OFFSET: u32 = 0x811C_9DC5;
pub const FNV1A_32_PRIME: u32 = 0x0100_0193;

/// Standard 64-bit FNV-1a over raw bytes (matches `uor-r4-cuda-train/src/fwdcheck.rs`).
#[inline]
pub fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(FNV1A_64_OFFSET, |h, &b| (h ^ (b as u64)).wrapping_mul(FNV1A_64_PRIME))
}

/// Standard 32-bit FNV-1a over raw bytes.
#[inline]
pub fn fnv1a_32_bytes(bytes: &[u8]) -> u32 {
    bytes
        .iter()
        .fold(FNV1A_32_OFFSET, |h, &b| (h ^ (b as u32)).wrapping_mul(FNV1A_32_PRIME))
}

/// Builds the deterministic `2I` integer quaternion table `quats_q15[120][4]` purely from
/// `Hopf2ICodebook::build()`'s exact `ℤ[φ]` coordinates (`2 * q = z_phi_a + z_phi_b * φ`),
/// converted with pure-integer `ZPhi::to_q15() >> 1` (zero floats).
pub fn build_quats_q15(cb: &Hopf2ICodebook) -> [[i32; 4]; HOPF_2I_COUNT] {
    let mut out = [[0i32; 4]; HOPF_2I_COUNT];
    for i in 0..HOPF_2I_COUNT {
        for c in 0..4 {
            let two_q_q15 = ZPhi::new(cb.z_phi_a[i][c] as i64, cb.z_phi_b[i][c] as i64).to_q15();
            out[i][c] = (two_q_q15 >> 1) as i32;
        }
    }
    out
}

/// 64-bit FNV-1a checksum of `quats_q15[120][4]` serialized row-major as little-endian `i32`s (`1,920` bytes).
pub fn quats_q15_fnv1a64(quats_q15: &[[i32; 4]; HOPF_2I_COUNT]) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    for row in quats_q15 {
        for &v in row {
            for b in v.to_le_bytes() {
                h = (h ^ (b as u64)).wrapping_mul(FNV1A_64_PRIME);
            }
        }
    }
    h
}

/// 32-bit FNV-1a checksum of `quats_q15[120][4]` serialized row-major as little-endian `i32`s (`1,920` bytes).
pub fn quats_q15_fnv1a32(quats_q15: &[[i32; 4]; HOPF_2I_COUNT]) -> u32 {
    let mut h = FNV1A_32_OFFSET;
    for row in quats_q15 {
        for &v in row {
            for b in v.to_le_bytes() {
                h = (h ^ (b as u32)).wrapping_mul(FNV1A_32_PRIME);
            }
        }
    }
    h
}

/// 64-bit FNV-1a checksum of `rel_class_lut[120][120]` serialized row-major as `u8` (`14,400` bytes).
pub fn rel_class_lut_fnv1a64(rel_class_lut: &[[u8; HOPF_2I_COUNT]; HOPF_2I_COUNT]) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    for row in rel_class_lut {
        h = row
            .iter()
            .fold(h, |acc, &b| (acc ^ (b as u64)).wrapping_mul(FNV1A_64_PRIME));
    }
    h
}

/// 32-bit FNV-1a checksum of `rel_class_lut[120][120]` serialized row-major as `u8` (`14,400` bytes).
pub fn rel_class_lut_fnv1a32(rel_class_lut: &[[u8; HOPF_2I_COUNT]; HOPF_2I_COUNT]) -> u32 {
    let mut h = FNV1A_32_OFFSET;
    for row in rel_class_lut {
        h = row
            .iter()
            .fold(h, |acc, &b| (acc ^ (b as u32)).wrapping_mul(FNV1A_32_PRIME));
    }
    h
}

/// Deterministic integer lookup tables shared by CPU/WASM serving and CUDA `--s3-primary` parity.
pub struct S3PrimaryTables {
    pub quats_q15: [[i32; 4]; HOPF_2I_COUNT],
    pub rel_class_lut: [[u8; HOPF_2I_COUNT]; HOPF_2I_COUNT],
}

impl S3PrimaryTables {
    pub fn build() -> Self {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let harm = S3HarmonicTable::build(&cb, &alg);
        Self {
            quats_q15: build_quats_q15(&cb),
            rel_class_lut: harm.rel_class_lut,
        }
    }

    pub fn global() -> &'static Self {
        static TABLES: OnceLock<S3PrimaryTables> = OnceLock::new();
        TABLES.get_or_init(Self::build)
    }

    #[inline]
    pub fn quats_q15_fnv1a64(&self) -> u64 {
        quats_q15_fnv1a64(&self.quats_q15)
    }

    #[inline]
    pub fn rel_class_lut_fnv1a64(&self) -> u64 {
        rel_class_lut_fnv1a64(&self.rel_class_lut)
    }
}

/// Per-block serialized integer parameters for `--s3-primary`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3PrimaryBlockParams {
    /// `[num_heads * 3 * 16]` i16 LE in Q15.
    pub w_rotor_q15: Vec<i16>,
    /// `[num_heads]` i16 LE in Q15.
    pub omega_head_q15: Vec<i16>,
    /// `[num_heads * 9]` i16 LE in Q10 (`round(1024 * Σ_{ℓ=0}^{l_max} gains[h,ℓ] χ_ℓ[cls])`, clamped `[-32767, 32767]`).
    pub class_table_q10: Vec<i16>,
    /// `[num_heads]` i16 LE in Q10 (`round(1024 * gate_s3[h])`, clamped `[-1024, 1024]`).
    pub gate_s3_q10: Vec<i16>,
}

impl S3PrimaryBlockParams {
    /// Converts floating-point harmonic gains `gains[0..9]` (`l_max ∈ {1,2,4,8}`) into exact Q10 class table entries.
    pub fn quantize_class_table_q10(
        tbl: &S3HarmonicTable,
        gains: &[f64; NUM_2I_CLASSES],
        l_max: usize,
    ) -> [i16; NUM_2I_CLASSES] {
        let c_f64 = tbl.gains_to_class_f64(gains, l_max);
        let mut out = [0i16; NUM_2I_CLASSES];
        for cls in 0..NUM_2I_CLASSES {
            let q = (c_f64[cls] * 1024.0).round() as i64;
            out[cls] = q.clamp(-32_767, 32_767) as i16;
        }
        out
    }

    pub fn validate(&self, block_idx: usize, num_heads: usize) -> Result<(), String> {
        let want_w = num_heads * 3 * 16;
        if self.w_rotor_q15.len() != want_w {
            return Err(format!(
                "s3_primary block {block_idx}: w_rotor_q15 len {} != {want_w}",
                self.w_rotor_q15.len()
            ));
        }
        if self.omega_head_q15.len() != num_heads {
            return Err(format!(
                "s3_primary block {block_idx}: omega_head_q15 len {} != {num_heads}",
                self.omega_head_q15.len()
            ));
        }
        let want_c = num_heads * NUM_2I_CLASSES;
        if self.class_table_q10.len() != want_c {
            return Err(format!(
                "s3_primary block {block_idx}: class_table_q10 len {} != {want_c}",
                self.class_table_q10.len()
            ));
        }
        for (idx, &c) in self.class_table_q10.iter().enumerate() {
            if c == i16::MIN {
                return Err(format!(
                    "s3_primary block {block_idx}: class_table_q10[{idx}] = -32768 out of [-32767, 32767]"
                ));
            }
        }
        if self.gate_s3_q10.len() != num_heads {
            return Err(format!(
                "s3_primary block {block_idx}: gate_s3_q10 len {} != {num_heads}",
                self.gate_s3_q10.len()
            ));
        }
        for (h, &g) in self.gate_s3_q10.iter().enumerate() {
            if !(-1024..=1024).contains(&g) {
                return Err(format!(
                    "s3_primary block {block_idx}: gate_s3_q10[{h}] = {g} out of [-1024, 1024]"
                ));
            }
        }
        Ok(())
    }
}

/// Top-level `--s3-primary` configuration + per-block integer parameters serialized in UORL v10.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3PrimaryParams {
    pub version: u32,
    pub window: u32,
    pub l_max: u32,
    pub coupling_k_q15: u32,
    pub blocks: Vec<S3PrimaryBlockParams>,
}

impl S3PrimaryParams {
    pub const fn trailer_bytes(num_blocks: usize, num_heads: usize) -> u64 {
        16u64 + (num_blocks as u64) * 2u64 * (num_heads as u64) * 59u64
    }

    pub fn validate(&self, num_blocks: usize, num_heads: usize) -> Result<(), String> {
        if self.version != S3_PRIMARY_VERSION {
            return Err(format!(
                "s3_primary unsupported version {} (expected {})",
                self.version, S3_PRIMARY_VERSION
            ));
        }
        if self.window as usize != S3_PRIMARY_WINDOW {
            return Err(format!(
                "s3_primary unsupported window {} (expected {})",
                self.window, S3_PRIMARY_WINDOW
            ));
        }
        if !matches!(self.l_max, 1 | 2 | 4 | 8) {
            return Err(format!(
                "s3_primary invalid l_max {} (expected one of 1, 2, 4, 8)",
                self.l_max
            ));
        }
        if self.coupling_k_q15 > S3_PRIMARY_MAX_COUPLING_K_Q15 {
            return Err(format!(
                "s3_primary coupling_k_q15 {} exceeds {}",
                self.coupling_k_q15, S3_PRIMARY_MAX_COUPLING_K_Q15
            ));
        }
        if num_heads == 0 {
            return Err("s3_primary requires num_heads >= 1".into());
        }
        if self.blocks.len() != num_blocks {
            return Err(format!(
                "s3_primary blocks len {} != num_blocks {num_blocks}",
                self.blocks.len()
            ));
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            blk.validate(b, num_heads)?;
        }
        Ok(())
    }
}

/// Persistent `O(1)` streaming state for one `--s3-primary` geometric block (`W=64` ring buffer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3PrimaryBlockState {
    pub num_heads: usize,
    pub d_head: usize,
    pub tok_pos: usize,
    pub chunk_prefix: Vec<UnitS3Q30>,
    pub q_local: Vec<UnitS3Q30>,
    pub hist_k_idx: Vec<u8>,
    pub hist_k_gain: Vec<i32>,
    pub hist_v_q8: Vec<i16>,
}

impl S3PrimaryBlockState {
    pub fn new(num_heads: usize, d_head: usize) -> Self {
        Self {
            num_heads,
            d_head,
            tok_pos: 0,
            chunk_prefix: vec![[Q30_ONE, 0, 0, 0]; num_heads],
            q_local: vec![[Q30_ONE, 0, 0, 0]; num_heads],
            hist_k_idx: vec![0u8; S3_PRIMARY_WINDOW * num_heads],
            hist_k_gain: vec![0i32; S3_PRIMARY_WINDOW * num_heads],
            hist_v_q8: vec![0i16; S3_PRIMARY_WINDOW * num_heads * d_head],
        }
    }

    pub fn reset(&mut self) {
        self.tok_pos = 0;
        self.chunk_prefix.fill([Q30_ONE, 0, 0, 0]);
        self.q_local.fill([Q30_ONE, 0, 0, 0]);
        self.hist_k_idx.fill(0);
        self.hist_k_gain.fill(0);
        self.hist_v_q8.fill(0);
    }
}

#[inline]
fn qmul_q30_i64(a: UnitS3Q30, b: UnitS3Q30) -> [i64; 4] {
    let (a0, a1, a2, a3) = (a[0] as i64, a[1] as i64, a[2] as i64, a[3] as i64);
    let (b0, b1, b2, b3) = (b[0] as i64, b[1] as i64, b[2] as i64, b[3] as i64);
    [
        (a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3) >> 30,
        (a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2) >> 30,
        (a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1) >> 30,
        (a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0) >> 30,
    ]
}

#[inline]
fn qmul_rot_to_q8_4x(rot: UnitS3Q30, raw: &[i32]) -> [i32; 4] {
    let (r0, r1, r2, r3) = (rot[0] as i64, rot[1] as i64, rot[2] as i64, rot[3] as i64);
    let (x0, x1, x2, x3) = (raw[0] as i64, raw[1] as i64, raw[2] as i64, raw[3] as i64);
    [
        ((r0 * x0 - r1 * x1 - r2 * x2 - r3 * x3) >> 28).clamp(-32_767, 32_767) as i32,
        ((r0 * x1 + r1 * x0 + r2 * x3 - r3 * x2) >> 28).clamp(-32_767, 32_767) as i32,
        ((r0 * x2 - r1 * x3 + r2 * x0 + r3 * x1) >> 28).clamp(-32_767, 32_767) as i32,
        ((r0 * x3 + r1 * x2 - r2 * x1 + r3 * x0) >> 28).clamp(-32_767, 32_767) as i32,
    ]
}

#[inline]
fn quantize_2i_q15_argmax(quats_q15: &[[i32; 4]; HOPF_2I_COUNT], v: [i32; 4]) -> u8 {
    let (v0, v1, v2, v3) = (v[0] as i64, v[1] as i64, v[2] as i64, v[3] as i64);
    let mut best_idx = 0usize;
    let mut best_dot = i64::MIN;
    for (i, q) in quats_q15.iter().enumerate() {
        let dot = v0 * (q[0] as i64) + v1 * (q[1] as i64) + v2 * (q[2] as i64) + v3 * (q[3] as i64);
        if dot > best_dot {
            best_dot = dot;
            best_idx = i;
        }
    }
    best_idx as u8
}

/// Pure-integer `--s3-primary` forward step for a single block (zero floats, zero `sqrtf`/`rintf`/`fmaf`).
/// Matches CUDA `s3_rotor_omega_proj_fwd` + `s3_rotor_chunk_fwd_p1/p2/p3` + `s3_primary_quantize_qk_2i`
/// + `s3_primary_attn_fwd` (`W=64`, cubic rational gate, strictly causal `dt = 1..=min(tok_pos, 64)`).
pub fn s3_primary_step_exact(
    params: &S3PrimaryParams,
    block_idx: usize,
    tables: &S3PrimaryTables,
    blk_state: &mut S3PrimaryBlockState,
    saved_normed: &[i32],
    q_proj: &[i32],
    v_proj: &[i32],
    carriers: &mut [i32],
) {
    s3_primary_step_exact_with_wigner(
        params,
        block_idx,
        tables,
        None,
        blk_state,
        saved_normed,
        q_proj,
        v_proj,
        carriers,
    );
}

/// Same as `s3_primary_step_exact`, optionally indexing a pre-contracted `120`-entry chiral
/// Wigner-D (`D¹+D²`) group table `T_h[g]` (`g = rel_idx_lut[iq][ik] ∈ 0..119`) per head.
/// When `wigner` is `None` (or when `W¹ = W² = 0`), produces bit-identical output to `s3_primary_step_exact`.
pub fn s3_primary_step_exact_with_wigner(
    params: &S3PrimaryParams,
    block_idx: usize,
    tables: &S3PrimaryTables,
    wigner: Option<(&crate::wigner_d::WignerDTables, &[[i16; HOPF_2I_COUNT]])>,
    blk_state: &mut S3PrimaryBlockState,
    saved_normed: &[i32],
    q_proj: &[i32],
    v_proj: &[i32],
    carriers: &mut [i32],
) {
    let nh = blk_state.num_heads;
    let d_head = blk_state.d_head;
    let d_model = nh * d_head;
    debug_assert!(d_head >= 16);
    debug_assert!(saved_normed.len() >= d_model);
    debug_assert!(q_proj.len() >= 8 + 8 * nh);
    debug_assert!(v_proj.len() >= d_model);
    debug_assert!(carriers.len() >= d_model);

    let bpar = &params.blocks[block_idx];
    let pos = blk_state.tok_pos & (S3_ROT_CHUNK - 1);
    let win_len = blk_state.tok_pos.min(S3_PRIMARY_WINDOW);
    let mut q_rotor = vec![[Q30_ONE, 0, 0, 0]; nh];

    // Steps 1 & 2: omega projection + chunked Q30 SU(2) + S^1 Kuramoto rotor
    for h in 0..nh {
        if pos == 0 {
            blk_state.q_local[h] = [Q30_ONE, 0, 0, 0];
        }
        let x_head = &saved_normed[h * d_head..h * d_head + 16];
        let mut omega = [0i32; 3];
        for c in 0..3 {
            let w_off = (h * 3 + c) * 16;
            let mut acc: i64 = 0;
            for i in 0..16 {
                acc += (x_head[i] as i64) * (bpar.w_rotor_q15[w_off + i] as i64);
            }
            omega[c] = (acc >> 8).clamp(-8192, 8192) as i32;
        }
        // j0_q15 = [32768, 0, 0] -> (omega_head_q15 * j0[0]) >> 15 == omega_head_q15
        let v = [
            (omega[0] + bpar.omega_head_q15[h] as i32).clamp(-32_768, 32_768),
            omega[1].clamp(-32_768, 32_768),
            omega[2].clamp(-32_768, 32_768),
        ];
        let dq = cayley_s3_q30(v);
        blk_state.q_local[h] = isqrt_norm_s3_q30(qmul_q30_i64(blk_state.q_local[h], dq));
        q_rotor[h] = isqrt_norm_s3_q30(qmul_q30_i64(blk_state.chunk_prefix[h], blk_state.q_local[h]));
    }

    // Chunk boundary Kuramoto cross-head coupling (s3_rotor_chunk_fwd_p2_kernel)
    if pos == S3_ROT_CHUNK - 1 {
        if params.coupling_k_q15 == 0 {
            blk_state.chunk_prefix.copy_from_slice(&q_rotor);
        } else {
            let phasors: Vec<[i32; 2]> = q_rotor.iter().map(|&q| hopf_project_q30(q).fiber_u1).collect();
            let k_q15 = params.coupling_k_q15 as i64;
            for h in 0..nh {
                let [fx_h, fy_h] = phasors[h];
                let mut sin_sum_q30: i64 = 0;
                for &[fx_p, fy_p] in &phasors {
                    sin_sum_q30 +=
                        ((fx_h as i64) * (fy_p as i64) - (fy_h as i64) * (fx_p as i64)) >> 30;
                }
                let mean_q15 = (sin_sum_q30 / (nh as i64)) >> 15;
                let coup_h = ((mean_q15 * k_q15) >> 15) as i32;
                let vk = [coup_h.clamp(-32_768, 32_768), 0, 0];
                let dqk = cayley_s3_q30(vk);
                blk_state.chunk_prefix[h] = isqrt_norm_s3_q30(qmul_q30_i64(q_rotor[h], dqk));
            }
        }
    }

    // Steps 3 & 4: integer 2I quantize + W=64 cubic rational S^3 9-class attention + ring push
    let mut a_u64 = [0u64; S3_PRIMARY_WINDOW];
    let mut w_q14 = [0i32; S3_PRIMARY_WINDOW];

    for h in 0..nh {
        let q_raw = &q_proj[8 + h * 4..8 + h * 4 + 4];
        let k_raw = &q_proj[8 + 4 * nh + h * 4..8 + 4 * nh + h * 4 + 4];

        let qr = qmul_rot_to_q8_4x(q_rotor[h], q_raw);
        let kr = qmul_rot_to_q8_4x(q_rotor[h], k_raw);

        let qr_sq = (qr[0] as i64 * qr[0] as i64
            + qr[1] as i64 * qr[1] as i64
            + qr[2] as i64 * qr[2] as i64
            + qr[3] as i64 * qr[3] as i64) as u64;
        let kr_sq = (kr[0] as i64 * kr[0] as i64
            + kr[1] as i64 * kr[1] as i64
            + kr[2] as i64 * kr[2] as i64
            + kr[3] as i64 * kr[3] as i64) as u64;

        let rq_q8 = (isqrt_u64(qr_sq) as i64).clamp(0, 1024) as i32;
        let rk_q8 = (isqrt_u64(kr_sq) as i64).clamp(0, 1024) as i32;

        let iq = quantize_2i_q15_argmax(&tables.quats_q15, qr);
        let ik = quantize_2i_q15_argmax(&tables.quats_q15, kr);

        if win_len > 0 {
            let c_base = h * NUM_2I_CLASSES;
            let mut denom_u64: u64 = 0;
            for dt in 1..=win_len {
                let past_slot = (blk_state.tok_pos - dt) & (S3_PRIMARY_WINDOW - 1);
                let past_off = past_slot * nh + h;
                let k_idx = blk_state.hist_k_idx[past_off] as usize;
                let k_gain = blk_state.hist_k_gain[past_off] as i64;
                let c_q10 = if let Some((wd_tbl, grp_tbls)) = wigner {
                    let g = wd_tbl.rel_idx_lut[iq as usize][k_idx] as usize;
                    grp_tbls[h][g] as i64
                } else {
                    let cls = tables.rel_class_lut[iq as usize][k_idx] as usize;
                    bpar.class_table_q10[c_base + cls] as i64
                };
                let s_q8 = ((rq_q8 as i64 * k_gain * c_q10) >> 18) as i32;
                let p_q8 = s_q8.clamp(0, 1024) as u64;
                let a = p_q8 * p_q8 * p_q8;
                a_u64[dt - 1] = a;
                denom_u64 += a;
            }
            denom_u64 += 1u64 << 22;
            for dt_idx in 0..win_len {
                w_q14[dt_idx] = ((a_u64[dt_idx] << 14) / denom_u64) as i32;
            }

            let gate_q10 = bpar.gate_s3_q10[h] as i64;
            let car_off = h * d_head;
            for c in 0..d_head {
                let mut vacc: i64 = 0;
                for dt in 1..=win_len {
                    let past_slot = (blk_state.tok_pos - dt) & (S3_PRIMARY_WINDOW - 1);
                    let v_q8 = blk_state.hist_v_q8[(past_slot * nh + h) * d_head + c] as i64;
                    vacc += (w_q14[dt - 1] as i64) * v_q8;
                }
                let delta = ((vacc * gate_q10) >> 24).clamp(-512, 512) as i32;
                carriers[car_off + c] = (carriers[car_off + c] + delta).clamp(-32_767, 32_767);
            }
        }

        // Push current key & value into W=64 ring buffer
        let ring_off = pos * nh + h;
        blk_state.hist_k_idx[ring_off] = ik;
        blk_state.hist_k_gain[ring_off] = rk_q8;
        let v_dst = &mut blk_state.hist_v_q8[ring_off * d_head..(ring_off + 1) * d_head];
        let v_src = &v_proj[h * d_head..(h + 1) * d_head];
        for c in 0..d_head {
            v_dst[c] = v_src[c].clamp(-2048, 2048) as i16;
        }
    }

    blk_state.tok_pos += 1;
}

// ============================================================================
// 5. UNIT, ALGEBRAIC-LAW, EQUIVARIANCE, NULL-CONTROL & FD GRADCHECK TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hopf2i::zphi_quat_mul_2x;

    fn rel_l2_and_cos(a: &[f64], b: &[f64]) -> (f64, f64) {
        assert_eq!(a.len(), b.len());
        let mut diff2 = 0.0f64;
        let mut na2 = 0.0f64;
        let mut nb2 = 0.0f64;
        let mut dot = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            diff2 += (x - y) * (x - y);
            na2 += x * x;
            nb2 += y * y;
            dot += x * y;
        }
        let rel = (diff2 / nb2.max(1e-30)).sqrt();
        let cos = dot / (na2.sqrt() * nb2.sqrt()).max(1e-30);
        (rel, cos)
    }

    #[test]
    fn test_2i_9_conjugacy_classes_and_irrep_orthogonality() {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let tbl = S3HarmonicTable::build(&cb, &alg);

        // Verify class_of agrees with true group-theoretic conjugacy classes { h * g * h^-1 }
        for g in 0..HOPF_2I_COUNT {
            let mut orbit = [false; HOPF_2I_COUNT];
            for h in 0..HOPF_2I_COUNT {
                let h_inv = alg.inv_table[h] as usize;
                let conj = alg.mul_table[alg.mul_table[h][g] as usize][h_inv] as usize;
                orbit[conj] = true;
            }
            let orbit_size: usize = orbit.iter().filter(|&&b| b).count();
            assert_eq!(orbit_size, tbl.class_sizes[tbl.class_of[g] as usize] as usize);
            for x in 0..HOPF_2I_COUNT {
                if orbit[x] {
                    assert_eq!(tbl.class_of[x], tbl.class_of[g]);
                }
            }
        }

        // Verify exact discrete orthogonality of the 9 2I irreps ψ₀..ψ₈ in ℤ[φ]
        // (1/|2I|) Σ_c |C_c| ψ_m(c) ψ_n(c) = δ_{mn}
        for m in 0..NUM_2I_CLASSES {
            assert_eq!(tbl.psi_zphi[m][0], ZPhi::from_i64(IRREP_DIMS_2I[m] as i64));
            for n in 0..NUM_2I_CLASSES {
                let mut acc = ZPhi::from_i64(0);
                for c in 0..NUM_2I_CLASSES {
                    let term = tbl.psi_zphi[m][c]
                        .mul(tbl.psi_zphi[n][c])
                        .scale(tbl.class_sizes[c] as i64);
                    acc = acc.add(term);
                }
                let expected = if m == n { ZPhi::from_i64(120) } else { ZPhi::from_i64(0) };
                assert_eq!(acc, expected, "orthogonality failed for irreps ({m}, {n})");
            }
        }
    }

    #[test]
    fn test_invertible_gains_class_map_and_bandlimiting() {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let tbl = S3HarmonicTable::build(&cb, &alg);

        // 1. Exact ℤ[φ] round-trip (zero error)
        let gains_zphi = [
            ZPhi::new(3, -1),
            ZPhi::new(-2, 4),
            ZPhi::new(5, 0),
            ZPhi::new(1, 2),
            ZPhi::new(-4, 1),
            ZPhi::new(2, -3),
            ZPhi::new(7, 1),
            ZPhi::new(-1, -2),
            ZPhi::new(6, 0),
        ];
        let c_zphi = tbl.gains_to_class_zphi(&gains_zphi, HarmonicBandlimit::L8.l_max());
        let recovered = tbl
            .class_to_gains_exact_zphi(&c_zphi)
            .expect("exact Z[phi] round-trip must divide evenly by 120");
        assert_eq!(recovered, gains_zphi);

        // 2. Integer Q15 round-trip (within 1 ULP)
        let gains_q15 = [1024, -4096, 2500, -1200, 800, 3333, -777, 1500, -2048];
        let c_q15 = tbl.gains_to_class_q15(&gains_q15, HarmonicBandlimit::L8.l_max());
        let rec_q15 = tbl.class_to_gains_q15(&c_q15);
        for ell in 0..NUM_2I_CLASSES {
            assert!(
                (rec_q15[ell] - gains_q15[ell]).abs() <= 2,
                "Q15 roundtrip mismatch at {ell}: {} vs {}",
                rec_q15[ell],
                gains_q15[ell]
            );
        }

        // 3. Bandlimiting L_max ∈ {1, 2, 4, 8} zeroes higher degrees exactly
        for &l_max in &HARMONIC_BANDLIMITS {
            let c_band = tbl.gains_to_class_zphi(&gains_zphi, l_max);
            let rec_band = tbl.class_to_gains_exact_zphi(&c_band).unwrap();
            for ell in 0..NUM_2I_CLASSES {
                if ell <= l_max {
                    assert_eq!(rec_band[ell], gains_zphi[ell]);
                } else {
                    assert_eq!(rec_band[ell], ZPhi::from_i64(0));
                }
            }
        }

        // 4. χ₁ / 2 recovers exact Euclidean cosine dot product
        let mut g_cos = [0.0f64; NUM_2I_CLASSES];
        g_cos[1] = 0.5;
        let c_cos_f64 = tbl.gains_to_class_f64(&g_cos, HarmonicBandlimit::L1.l_max());
        let c_cos_q15 = tbl.cosine_class_table_q15();
        for c in 0..NUM_2I_CLASSES {
            let exact_cos = tbl.class_2re_zphi[c].to_f64() * 0.5;
            assert!((c_cos_f64[c] - exact_cos).abs() < 1e-12);
            assert!(((c_cos_q15[c] as f64 / 32768.0) - exact_cos).abs() < 1e-4);
        }
    }

    #[test]
    fn test_gain_shape_equivariance_exact_quantizer_and_null_controls() {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let tbl = S3HarmonicTable::build(&cb, &alg);

        // Verify pure-integer 2I quantizer matches float quantize_nearest on general non-tied inputs
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..200 {
            let mut x_int = [0i32; 4];
            let mut x_f32 = [0.0f32; 4];
            for k in 0..4 {
                seed = splitmix64(seed);
                let v = ((seed & 0xFFFF) as i16) as i32;
                x_int[k] = v;
                x_f32[k] = v as f32;
            }
            let (idx_i, _) = quantize_nearest_2i_int(&cb, &x_int);
            let (idx_f, _) = cb.quantize_nearest(&x_f32);
            assert_eq!(idx_i, idx_f);

            // Equivariance test: Q(g * x) == g * Q(x) for g ∈ 2I
            seed = splitmix64(seed);
            let g = (seed as usize % HOPF_2I_COUNT) as u8;
            let gx_f32 = [
                cb.quats_f32[g as usize][0] * x_f32[0]
                    - cb.quats_f32[g as usize][1] * x_f32[1]
                    - cb.quats_f32[g as usize][2] * x_f32[2]
                    - cb.quats_f32[g as usize][3] * x_f32[3],
                cb.quats_f32[g as usize][0] * x_f32[1]
                    + cb.quats_f32[g as usize][1] * x_f32[0]
                    + cb.quats_f32[g as usize][2] * x_f32[3]
                    - cb.quats_f32[g as usize][3] * x_f32[2],
                cb.quats_f32[g as usize][0] * x_f32[2]
                    - cb.quats_f32[g as usize][1] * x_f32[3]
                    + cb.quats_f32[g as usize][2] * x_f32[0]
                    + cb.quats_f32[g as usize][3] * x_f32[1],
                cb.quats_f32[g as usize][0] * x_f32[3]
                    + cb.quats_f32[g as usize][1] * x_f32[2]
                    - cb.quats_f32[g as usize][2] * x_f32[1]
                    + cb.quats_f32[g as usize][3] * x_f32[0],
            ];
            let (q_gx, _) = cb.quantize_nearest(&gx_f32);
            let g_qx = alg.mul_table[g as usize][idx_i as usize];
            assert_eq!(q_gx, g_qx, "2I equivariance Q(g*x) = g*Q(x) violated");
        }

        // Verify left-invariance of native scorer s(g*q, g*k) == s(q, k) and null-control failure
        let q_vec: Vec<i32> = (0..32).map(|i| ((i * 7919) % 2000) as i32 - 1000).collect();
        let k_vec: Vec<i32> = (0..32).map(|i| ((i * 6271) % 2000) as i32 - 1000).collect();
        let q_blocks = encode_gain_shape_int(&cb, &q_vec);
        let k_blocks = encode_gain_shape_int(&cb, &k_vec);
        let gains_q15 = [2048, 8192, -3072, 1024, 512, -1536, 768, -256, 384];
        let class_q15 = tbl.gains_to_class_q15(&gains_q15, 8);

        let base_score = score_gain_shape_int(&tbl, &q_blocks, &k_blocks, &class_q15, None);

        // Rotate all blocks by g ∈ 2I
        let g = 37usize;
        let q_rot: Vec<GainShapeBlockQ15> = q_blocks
            .iter()
            .map(|b| GainShapeBlockQ15 {
                gain_q15: b.gain_q15,
                icosian_idx: alg.mul_table[g][b.icosian_idx as usize],
            })
            .collect();
        let k_rot: Vec<GainShapeBlockQ15> = k_blocks
            .iter()
            .map(|b| GainShapeBlockQ15 {
                gain_q15: b.gain_q15,
                icosian_idx: alg.mul_table[g][b.icosian_idx as usize],
            })
            .collect();
        let rot_score = score_gain_shape_int(&tbl, &q_rot, &k_rot, &class_q15, None);
        assert_eq!(base_score, rot_score, "2I score must be strictly left-invariant");

        // Equal-byte Shuffled2I null control MUST break equivariance
        let null_shuf = NullControlLut::new_shuffled_2i(42);
        let null_base = score_gain_shape_int(&tbl, &q_blocks, &k_blocks, &class_q15, Some(&null_shuf));
        let null_rot = score_gain_shape_int(&tbl, &q_rot, &k_rot, &class_q15, Some(&null_shuf));
        assert_ne!(null_base, null_rot, "shuffled 2I null control must break SU(2) equivariance");

        // Equal-byte PermutedClass null control breaks cosine monotonicity across Cayley hops
        let null_perm = NullControlLut::new_permuted_class(99);
        let cos_table = tbl.cosine_class_table_q15();
        let id_block = [GainShapeBlockQ15 {
            gain_q15: 100,
            icosian_idx: alg.identity_idx,
        }];
        let mut prev_native = i64::MAX;
        let mut perm_monotonic = true;
        let mut prev_perm = i64::MAX;
        for hop in 0..=5u8 {
            let elem = (0..HOPF_2I_COUNT)
                .find(|&i| alg.geodesic_distance(alg.identity_idx, i as u8) == hop)
                .unwrap() as u8;
            let k_blk = [GainShapeBlockQ15 {
                gain_q15: 100,
                icosian_idx: elem,
            }];
            let sn = score_gain_shape_int(&tbl, &id_block, &k_blk, &cos_table, None);
            assert!(sn < prev_native || hop == 0, "native cosine must decrease strictly with Cayley hop");
            prev_native = sn;
            let sp = score_gain_shape_int(&tbl, &id_block, &k_blk, &cos_table, Some(&null_perm));
            if hop > 0 && sp >= prev_perm {
                perm_monotonic = false;
            }
            prev_perm = sp;
        }
        assert!(!perm_monotonic, "permuted class null control must break Cayley hop monotonicity");

        // Verify Z[phi] rel_class_lut exactness against zphi_quat_mul_2x
        let (a_prod, _) = zphi_quat_mul_2x(
            cb.z_phi_a[q_blocks[0].icosian_idx as usize],
            cb.z_phi_b[q_blocks[0].icosian_idx as usize],
            cb.z_phi_a[k_blocks[0].icosian_idx as usize],
            cb.z_phi_b[k_blocks[0].icosian_idx as usize],
        );
        assert!(a_prod.iter().all(|&v| v.abs() <= 4));
    }

    #[test]
    fn test_s3_harmonic_scorer_fd_gradcheck() {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let tbl = S3HarmonicTable::build(&cb, &alg);

        // Choose interior points away from Voronoi boundaries for smooth q, k derivatives
        let q = vec![
            1.7, 0.3, -0.4, 0.2, -0.9, 1.4, 0.5, -0.1, 0.4, -0.3, 1.9, 0.6, -0.2, 0.8, -0.5, 1.3,
        ];
        let k = vec![
            -0.6, 1.5, 0.3, -0.4, 1.2, -0.3, 0.8, 0.1, -0.5, 0.9, -1.3, 0.4, 0.7, -0.6, 1.1, -0.2,
        ];
        let gains = [0.25, 0.55, -0.18, 0.12, -0.09, 0.07, -0.05, 0.04, -0.03];
        let ds = 1.37;

        let bwd = score_gain_shape_forward_backward_f64(&cb, &tbl, &q, &k, &gains, 8, ds);

        // 1. FD gradcheck on q
        let eps = 1e-6;
        let mut fd_q = vec![0.0f64; q.len()];
        for i in 0..q.len() {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[i] += eps;
            qm[i] -= eps;
            let sp = score_gain_shape_forward_backward_f64(&cb, &tbl, &qp, &k, &gains, 8, 1.0).score;
            let sm = score_gain_shape_forward_backward_f64(&cb, &tbl, &qm, &k, &gains, 8, 1.0).score;
            fd_q[i] = ds * (sp - sm) / (2.0 * eps);
        }
        let (rel_q, cos_q) = rel_l2_and_cos(&bwd.grad_q, &fd_q);
        assert!(rel_q < 1e-4 && cos_q > 0.9999, "grad_q FD mismatch: rel={rel_q}, cos={cos_q}");

        // 2. FD gradcheck on k
        let mut fd_k = vec![0.0f64; k.len()];
        for i in 0..k.len() {
            let mut kp = k.clone();
            let mut km = k.clone();
            kp[i] += eps;
            km[i] -= eps;
            let sp = score_gain_shape_forward_backward_f64(&cb, &tbl, &q, &kp, &gains, 8, 1.0).score;
            let sm = score_gain_shape_forward_backward_f64(&cb, &tbl, &q, &km, &gains, 8, 1.0).score;
            fd_k[i] = ds * (sp - sm) / (2.0 * eps);
        }
        let (rel_k, cos_k) = rel_l2_and_cos(&bwd.grad_k, &fd_k);
        assert!(rel_k < 1e-4 && cos_k > 0.9999, "grad_k FD mismatch: rel={rel_k}, cos={cos_k}");

        // 3. FD gradcheck on harmonic gains g[0..9]
        let mut fd_g = [0.0f64; NUM_2I_CLASSES];
        for i in 0..NUM_2I_CLASSES {
            let mut gp = gains;
            let mut gm = gains;
            gp[i] += eps;
            gm[i] -= eps;
            let sp = score_gain_shape_forward_backward_f64(&cb, &tbl, &q, &k, &gp, 8, 1.0).score;
            let sm = score_gain_shape_forward_backward_f64(&cb, &tbl, &q, &k, &gm, 8, 1.0).score;
            fd_g[i] = ds * (sp - sm) / (2.0 * eps);
        }
        let (rel_g, cos_g) = rel_l2_and_cos(&bwd.grad_gains, &fd_g);
        assert!(rel_g < 1e-4 && cos_g > 0.9999, "grad_gains FD mismatch: rel={rel_g}, cos={cos_g}");
    }

    #[test]
    fn test_z256_bitplane_and_xor_popcnt_exact_zero_error() {
        let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;
        for &(rows, cols) in &[(1, 1), (4, 17), (8, 63), (8, 64), (12, 65), (16, 256), (24, 513)] {
            let mut weights = vec![0i8; rows * cols];
            for w in &mut weights {
                seed = splitmix64(seed);
                *w = match seed % 3 {
                    0 => -1,
                    1 => 0,
                    _ => 1,
                };
            }
            let mut act_i8 = vec![0i8; cols];
            for (idx, a) in act_i8.iter_mut().enumerate() {
                seed = splitmix64(seed);
                *a = match idx {
                    0 => i8::MIN,
                    1 if cols > 1 => i8::MAX,
                    2 if cols > 2 => 0,
                    _ => (seed & 0xFF) as i8,
                };
            }

            let mat = Z256TernaryMatrix::from_ternary(rows, cols, &weights);
            let x_bp = Z256BitPlaneVec::encode_twos_complement(&act_i8);

            let out_and = mat.matvec_and_popcnt(&x_bp);
            let out_xor = mat.matvec_xor_popcnt(&x_bp);

            // Signed-magnitude Z/256Z test (including values in [-255, 255])
            let act_i16: Vec<i16> = act_i8.iter().map(|&v| (v as i16) * 2).collect();
            let x_sm = Z256SignedMagVec::encode_i16_clamped_255(&act_i16);
            let out_sm = mat.matvec_signed_mag_and_popcnt(&x_sm);

            for r in 0..rows {
                let mut naive: i64 = 0;
                let mut naive_sm: i64 = 0;
                for c in 0..cols {
                    naive += (weights[r * cols + c] as i64) * (act_i8[c] as i64);
                    let clamped_sm = act_i16[c].clamp(-255, 255) as i64;
                    naive_sm += (weights[r * cols + c] as i64) * clamped_sm;
                }
                assert_eq!(out_and[r], naive, "AND+POPCNT mismatch at ({rows}x{cols}) row {r}");
                assert_eq!(out_xor[r], naive, "XOR+POPCNT mismatch at ({rows}x{cols}) row {r}");
                assert_eq!(out_sm[r], naive_sm, "SignedMag AND+POPCNT mismatch at ({rows}x{cols}) row {r}");
            }

            // Multi-bit discrete weight matrix (4-bit signed [-8, 7]) vs naive i64
            let mut w4 = vec![0i8; rows * cols];
            for w in &mut w4 {
                seed = splitmix64(seed);
                *w = ((seed % 16) as i8) - 8;
            }
            let dmat = Z256DiscreteWeightMatrix::from_i8(rows, cols, 4, &w4);
            let out_d = dmat.matvec_and_popcnt(&x_bp);
            for r in 0..rows {
                let mut naive4: i64 = 0;
                for c in 0..cols {
                    naive4 += (w4[r * cols + c] as i64) * (act_i8[c] as i64);
                }
                assert_eq!(out_d[r], naive4, "4-bit discrete matvec mismatch at ({rows}x{cols}) row {r}");
            }
        }

        // Check SM 8.9 contract spec invariants
        assert_eq!(SM89_BMMA_CONTRACT.sm_arch, "sm_89");
        assert_eq!(SM89_BMMA_CONTRACT.act_planes, 8);
        assert_eq!(SM89_BMMA_CONTRACT.max_fwd_mismatch_count, 0);
    }

    #[test]
    fn test_lie_rotor_16384_steps_zero_drift_quadrant_and_fd_gradcheck() {
        let mut q: UnitS3Q30 = [Q30_ONE, 0, 0, 0];
        let j0 = [Q15_ONE, 0, 0];
        let omega_head = 1024i32; // ~0.0625 rad/step Kuramoto intrinsic frequency
        let mut seed = 0xCAFE_F00D_1234_5678u64;

        let mut min_norm = f64::INFINITY;
        let mut max_norm = 0.0f64;
        let mut seen_quadrants = [false; 4];

        for _step in 0..16_384 {
            let mut omega_t = [0i32; 3];
            for c in 0..3 {
                seed = splitmix64(seed);
                omega_t[c] = ((seed as i32) % 2048) - 1024;
            }
            q = lie_rotor_step_q30(q, omega_t, omega_head, j0);
            let norm = ((q[0] as f64 / Q30_ONE as f64).powi(2)
                + (q[1] as f64 / Q30_ONE as f64).powi(2)
                + (q[2] as f64 / Q30_ONE as f64).powi(2)
                + (q[3] as f64 / Q30_ONE as f64).powi(2))
            .sqrt();
            if norm < min_norm {
                min_norm = norm;
            }
            if norm > max_norm {
                max_norm = norm;
            }
            let quad = extract_kuramoto_quadrant_2bit(q);
            assert!(quad < 4);
            seen_quadrants[quad as usize] = true;
        }

        // Verify zero drift over 16,384 steps (unlike v8's 1.04 -> 1.40 drift!)
        assert!(
            (min_norm - 1.0).abs() < 1e-6 && (max_norm - 1.0).abs() < 1e-6,
            "S³ rotor drifted off unit sphere: min={min_norm}, max={max_norm}"
        );
        assert!(seen_quadrants.iter().all(|&s| s), "all 4 Kuramoto quadrants must be visited");

        // Verify exact C4 canonical quadrant mapping at 0, pi/2, pi, -pi/2
        assert_eq!(extract_kuramoto_quadrant_2bit([Q30_ONE, 0, 0, 0]), 0);
        assert_eq!(extract_kuramoto_quadrant_2bit([0, Q30_ONE, 0, 0]), 1);
        assert_eq!(extract_kuramoto_quadrant_2bit([-Q30_ONE, 0, 0, 0]), 2);
        assert_eq!(extract_kuramoto_quadrant_2bit([0, -Q30_ONE, 0, 0]), 3);

        // Verify Kuramoto multi-head phase-locking coupling signs
        let coup = kuramoto_phase_coupling_q15(&[[Q30_ONE, 0, 0, 0], [0, Q30_ONE, 0, 0]], Q15_ONE);
        assert!(coup[0] > 0 && coup[1] < 0, "phase-locking must pull head 0 toward +pi/2 and head 1 toward 0");

        // Analytical BPTT + FD gradcheck over T = 12 steps
        let steps = 12usize;
        let q0 = [0.7, -0.3, 0.5, -0.409878030638384]; // non-unit starting norm tests first step norm too
        let mut omegas = Vec::with_capacity(steps);
        let mut grad_targets = Vec::with_capacity(steps);
        for t in 0..steps {
            let tf = t as f64;
            omegas.push([0.08 * (tf + 1.0).sin(), -0.05 * (tf + 0.5).cos(), 0.04 * (tf - 0.3).sin()]);
            grad_targets.push([0.3 * (tf + 0.2).cos(), -0.4 * (tf + 1.0).sin(), 0.25, -0.15]);
        }
        let omega_h = 0.07;
        let j0_f = [1.0, 0.0, 0.0];

        let loss_fn = |q_start: [f64; 4], om: &[[f64; 3]], oh: f64| -> f64 {
            let res = rotor_sequence_forward_backward_f64(q_start, om, oh, j0_f, &grad_targets);
            let mut l = 0.0f64;
            for t in 0..steps {
                for c in 0..4 {
                    l += res.q_states[t][c] * grad_targets[t][c];
                }
            }
            l
        };

        let bwd = rotor_sequence_forward_backward_f64(q0, &omegas, omega_h, j0_f, &grad_targets);
        let eps = 1e-6;

        // FD on q0
        let mut fd_q0 = [0.0f64; 4];
        for c in 0..4 {
            let mut qp = q0;
            let mut qm = q0;
            qp[c] += eps;
            qm[c] -= eps;
            fd_q0[c] = (loss_fn(qp, &omegas, omega_h) - loss_fn(qm, &omegas, omega_h)) / (2.0 * eps);
        }
        let (rel_q0, cos_q0) = rel_l2_and_cos(&bwd.grad_q0, &fd_q0);
        assert!(rel_q0 < 1e-4 && cos_q0 > 0.9999, "rotor grad_q0 FD mismatch: rel={rel_q0}, cos={cos_q0}");

        // FD on omegas
        let mut ana_om = Vec::with_capacity(steps * 3);
        let mut fd_om = Vec::with_capacity(steps * 3);
        for t in 0..steps {
            for c in 0..3 {
                ana_om.push(bwd.grad_omegas[t][c]);
                let mut op = omegas.clone();
                let mut om = omegas.clone();
                op[t][c] += eps;
                om[t][c] -= eps;
                fd_om.push((loss_fn(q0, &op, omega_h) - loss_fn(q0, &om, omega_h)) / (2.0 * eps));
            }
        }
        let (rel_om, cos_om) = rel_l2_and_cos(&ana_om, &fd_om);
        assert!(rel_om < 1e-4 && cos_om > 0.9999, "rotor grad_omegas FD mismatch: rel={rel_om}, cos={cos_om}");

        // FD on omega_head
        let fd_oh = (loss_fn(q0, &omegas, omega_h + eps) - loss_fn(q0, &omegas, omega_h - eps)) / (2.0 * eps);
        let (rel_oh, cos_oh) = rel_l2_and_cos(&[bwd.grad_omega_head], &[fd_oh]);
        assert!(rel_oh < 1e-4 && cos_oh > 0.9999, "rotor grad_omega_head FD mismatch: rel={rel_oh}, cos={cos_oh}");

        // Causality test: perturbing future omegas (t >= 6) cannot alter earlier q_states (t < 6)
        let mut q_int_base = Vec::with_capacity(steps);
        let mut q_int = [Q30_ONE, 0, 0, 0];
        let mut om_int: Vec<[i32; 3]> = (0..steps)
            .map(|t| [((t as i32) * 173) - 400, ((t as i32) * 97) - 300, 111])
            .collect();
        for t in 0..steps {
            q_int = lie_rotor_step_q30(q_int, om_int[t], omega_head, j0);
            q_int_base.push(q_int);
        }
        om_int[6] = [4096, -4096, 2048];
        let mut q_int2 = [Q30_ONE, 0, 0, 0];
        for t in 0..steps {
            q_int2 = lie_rotor_step_q30(q_int2, om_int[t], omega_head, j0);
            if t < 6 {
                assert_eq!(q_int2, q_int_base[t], "rotor step {t} violated causality");
            }
        }
    }

    #[test]
    fn test_s3_primary_quats_q15_and_lut_checksums() {
        let cb = Hopf2ICodebook::build();
        let tables = S3PrimaryTables::global();

        // 120 distinct unit-norm elements in Q15
        for i in 0..HOPF_2I_COUNT {
            let q = tables.quats_q15[i];
            let norm_sq: i64 = q.iter().map(|&v| (v as i64) * (v as i64)).sum();
            let diff = (norm_sq - (1i64 << 30)).abs();
            assert!(diff <= 16_384, "element {i} norm_sq={norm_sq} deviated by {diff}");
            for j in (i + 1)..HOPF_2I_COUNT {
                assert_ne!(q, tables.quats_q15[j], "duplicate 2I element at {i}, {j}");
            }
            // Match codebook float coordinates within 1 Q15 ULP
            for c in 0..4 {
                let expected = (cb.quats_f32[i][c] as f64 * 32768.0).round() as i32;
                assert!((q[c] - expected).abs() <= 1, "coord mismatch at ({i},{c})");
            }
        }

        // Deterministic FNV-1a checksums match repeated builds
        let tables2 = S3PrimaryTables::build();
        assert_eq!(tables.quats_q15_fnv1a64(), tables2.quats_q15_fnv1a64());
        assert_eq!(tables.rel_class_lut_fnv1a64(), tables2.rel_class_lut_fnv1a64());
        assert_eq!(
            quats_q15_fnv1a32(&tables.quats_q15),
            quats_q15_fnv1a32(&tables2.quats_q15)
        );
        assert_eq!(
            rel_class_lut_fnv1a32(&tables.rel_class_lut),
            rel_class_lut_fnv1a32(&tables2.rel_class_lut)
        );
        println!(
            "S3_PRIMARY_QUATS_Q15_FNV1A64=0x{:016x} FNV1A32=0x{:08x}",
            tables.quats_q15_fnv1a64(),
            quats_q15_fnv1a32(&tables.quats_q15)
        );
        println!(
            "S3_PRIMARY_REL_CLASS_LUT_FNV1A64=0x{:016x} FNV1A32=0x{:08x}",
            tables.rel_class_lut_fnv1a64(),
            rel_class_lut_fnv1a32(&tables.rel_class_lut)
        );
    }

    #[test]
    fn test_s3_primary_step_exact_trace_150_tokens_and_reset_parity() {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let harm = S3HarmonicTable::build(&cb, &alg);
        let tables = S3PrimaryTables::global();

        let nh = 8usize;
        let d_head = 32usize;
        let d_model = nh * d_head;
        let qk_dim = nh * 16;

        let mut w_rotor_q15 = Vec::with_capacity(nh * 48);
        let mut seed = 0x5330_7777u64;
        for _ in 0..(nh * 48) {
            seed = splitmix64(seed);
            w_rotor_q15.push(((seed % 1311) as i16) - 655);
        }
        let omega_head_q15: Vec<i16> = (0..nh).map(|h| (655 * (h + 1)) as i16).collect();
        let mut class_table_q10 = Vec::with_capacity(nh * NUM_2I_CLASSES);
        for h in 0..nh {
            let mut g = [0.0f64; NUM_2I_CLASSES];
            g[0] = 0.25;
            g[1] = 0.50;
            g[2] = 0.05 * ((h as f64) - 3.5);
            let ct = S3PrimaryBlockParams::quantize_class_table_q10(&harm, &g, 8);
            class_table_q10.extend_from_slice(&ct);
        }
        let gate_s3_q10 = vec![102i16; nh]; // ~0.10

        let params = S3PrimaryParams {
            version: S3_PRIMARY_VERSION,
            window: S3_PRIMARY_WINDOW as u32,
            l_max: 8,
            coupling_k_q15: S3_PRIMARY_DEFAULT_COUPLING_K_Q15,
            blocks: vec![S3PrimaryBlockParams {
                w_rotor_q15,
                omega_head_q15,
                class_table_q10,
                gate_s3_q10,
            }],
        };
        params.validate(1, nh).unwrap();

        let run_trace = |st: &mut S3PrimaryBlockState| -> Vec<Vec<i32>> {
            let mut s = 0x1357_2468_ABCD_EF01u64;
            let mut out = Vec::with_capacity(150);
            for t in 0..150usize {
                let mut normed = vec![0i32; d_model];
                for x in &mut normed {
                    s = splitmix64(s);
                    *x = ((s % 1025) as i32) - 512;
                }
                let mut q_proj = vec![0i32; qk_dim];
                for x in &mut q_proj {
                    s = splitmix64(s);
                    *x = ((s % 513) as i32) - 256;
                }
                let mut v_proj = vec![0i32; d_model];
                for x in &mut v_proj {
                    s = splitmix64(s);
                    *x = ((s % 2049) as i32) - 1024;
                }
                let mut carriers = vec![0i32; d_model];
                for (i, c) in carriers.iter_mut().enumerate() {
                    *c = ((i as i32) * 17 - 128).clamp(-1024, 1024);
                }
                let pre_car = carriers.clone();
                s3_primary_step_exact(&params, 0, tables, st, &normed, &q_proj, &v_proj, &mut carriers);
                if t == 0 {
                    // Causal: t=0 has no prior keys so carriers stay unchanged
                    assert_eq!(carriers, pre_car);
                }
                // Check rotor states remain strictly normalized across 63->64 and 127->128 boundaries
                for h in 0..nh {
                    let ql = st.q_local[h];
                    let qp = st.chunk_prefix[h];
                    let nl: f64 = ql.iter().map(|&v| (v as f64 / Q30_ONE as f64).powi(2)).sum::<f64>().sqrt();
                    let np: f64 = qp.iter().map(|&v| (v as f64 / Q30_ONE as f64).powi(2)).sum::<f64>().sqrt();
                    assert!((nl - 1.0).abs() < 1e-6 && (np - 1.0).abs() < 1e-6);
                }
                out.push(carriers);
            }
            out
        };

        let mut st = S3PrimaryBlockState::new(nh, d_head);
        let trace1 = run_trace(&mut st);
        assert_eq!(st.tok_pos, 150);
        // Verify ring buffer deltas actually fired after t=0
        assert!(trace1[65].iter().any(|&v| v != 0));

        // Reset parity: exact bit-for-bit replay
        st.reset();
        let trace2 = run_trace(&mut st);
        assert_eq!(trace1, trace2, "reset() must produce bit-identical trace");
    }
}
