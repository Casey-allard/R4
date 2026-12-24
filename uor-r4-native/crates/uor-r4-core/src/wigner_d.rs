//! Pillar 3 Non-Abelian Wigner-D Extension (`D¹(g) ∈ SO(3)` + `D²(g) ∈ SO(5)`) on `2I` (`|2I| = 120`).
//!
//! Pre-contracts per-head scalar character gains `g_char[0..9]` (`L_max ∈ {1,2,4,8}`),
//! Spin-1 non-abelian tensor `W¹ ∈ ℝ^{3×3}`, and Spin-2 non-abelian tensor `W² ∈ ℝ^{5×5}`
//! into a single `120`-entry `i16` Q10 group lookup table `T_h[0..120]` (`240 B/head`).
//!
//! At serving time:
//! - `rel_idx_lut[iq][ik] = idx(q̂⁻¹ k̂) ∈ 0..119` (`14.4 KB`, L1-resident)
//! - Zero extra multiplies and zero extra DRAM reads beyond `T_h[rel_idx_lut[iq][ik]]`.
//! - Exact `0`-bit-diff function preservation when `W¹ = W² = 0` vs `S3HarmonicTable::gains_to_class_q15`
//!   (with symmetric Q15→Q10 shift) and vs `S3PrimaryBlockParams::quantize_class_table_q10`.
//! - Zero external crates; zero floats in the integer serving/contraction path.

use crate::hopf2i::Hopf2IGroupAlgebra;
use crate::s3_harmonics::{
    fnv1a_32_bytes, fnv1a_64_bytes, S3HarmonicTable, S3PrimaryBlockParams, S3PrimaryTables,
    FNV1A_32_OFFSET, FNV1A_32_PRIME, FNV1A_64_OFFSET, FNV1A_64_PRIME, NUM_2I_CLASSES,
};
use crate::weight_codes::{Hopf2ICodebook, HOPF_2I_COUNT, PHI_F64};
use std::sync::OnceLock;

/// Trailer format version for `WignerDParams`.
pub const WIGNER_D_VERSION: u32 = 1;

/// Proposed UORL v10 extension flag bit for `WignerDParams`.
/// NOTE: `1 << 18` is already assigned to `V10_FLAG_STAGE3A` in `v10.rs`, so `1 << 19` is the next free bit.
/// Wire integration into `v10.rs` is intentionally deferred.
pub const V10_FLAG_WIGNER_D: u32 = 1 << 19;

/// Number of entries in Spin-1 matrix `W¹` (`3×3`).
pub const WIGNER_D_W1_ELEMS: usize = 9;

/// Number of entries in Spin-2 matrix `W²` (`5×5`).
pub const WIGNER_D_W2_ELEMS: usize = 25;

/// Header bytes for serialized `WignerDParams`: `[version, num_blocks, num_heads, flags]` as 4×u32 LE.
pub const WIGNER_D_HEADER_BYTES: usize = 16;

/// Serialized bytes per head: `(9 + 25) * size_of::<i16>() = 68 B`.
pub const WIGNER_D_HEAD_BYTES: usize = (WIGNER_D_W1_ELEMS + WIGNER_D_W2_ELEMS) * 2;

/// Sobolev damping factor for Spin-1 (`j = 1`, `2j = 2`): `1 / (1 + (2j)²) = 1 / 5`.
pub const SOBOLEV_DAMPING_W1: f64 = 1.0 / 5.0;

/// Sobolev damping factor for Spin-2 (`j = 2`, `2j = 4`): `1 / (1 + (2j)²) = 1 / 17`.
pub const SOBOLEV_DAMPING_W2: f64 = 1.0 / 17.0;

#[inline]
const fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Symmetric round-to-nearest integer right shift: `sign(v) * ((|v| + 2^(shift-1)) >> shift)`.
#[inline]
fn round_shift_sym_i64(val: i64, shift: u32) -> i64 {
    debug_assert!(shift >= 1 && shift < 62);
    let half = 1i64 << (shift - 1);
    if val >= 0 {
        (val + half) >> shift
    } else {
        -((-val + half) >> shift)
    }
}

/// Symmetric Q15 → Q10 quantization (`clamp(round_sym(v / 32), -32767, 32767)`).
#[inline]
pub fn q15_to_q10_sym(v: i32) -> i16 {
    round_shift_sym_i64(v as i64, 5).clamp(-32_767, 32_767) as i16
}

/// Exact `120 × 120` relative group index table checksum (`FNV-1a 64`, `14,400` row-major bytes).
pub fn rel_idx_lut_fnv1a64(rel_idx_lut: &[[u8; HOPF_2I_COUNT]; HOPF_2I_COUNT]) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    for row in rel_idx_lut {
        for &b in row {
            h = (h ^ (b as u64)).wrapping_mul(FNV1A_64_PRIME);
        }
    }
    h
}

/// Exact `120 × 120` relative group index table checksum (`FNV-1a 32`, `14,400` row-major bytes).
pub fn rel_idx_lut_fnv1a32(rel_idx_lut: &[[u8; HOPF_2I_COUNT]; HOPF_2I_COUNT]) -> u32 {
    let mut h = FNV1A_32_OFFSET;
    for row in rel_idx_lut {
        for &b in row {
            h = (h ^ (b as u32)).wrapping_mul(FNV1A_32_PRIME);
        }
    }
    h
}

/// 64-bit FNV-1a checksum over row-major little-endian `i32` entries of `d1_q15` (`120 * 9 * 4 = 4,320` bytes).
pub fn d1_q15_fnv1a64(d1_q15: &[[[i32; 3]; 3]; HOPF_2I_COUNT]) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    for mat in d1_q15 {
        for row in mat {
            for &v in row {
                for b in v.to_le_bytes() {
                    h = (h ^ (b as u64)).wrapping_mul(FNV1A_64_PRIME);
                }
            }
        }
    }
    h
}

/// 64-bit FNV-1a checksum over row-major little-endian `i32` entries of `d2_q15` (`120 * 25 * 4 = 12,000` bytes).
pub fn d2_q15_fnv1a64(d2_q15: &[[[i32; 5]; 5]; HOPF_2I_COUNT]) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    for mat in d2_q15 {
        for row in mat {
            for &v in row {
                for b in v.to_le_bytes() {
                    h = (h ^ (b as u64)).wrapping_mul(FNV1A_64_PRIME);
                }
            }
        }
    }
    h
}

/// Equal-byte null control for non-Abelian Wigner-D.
/// Preserves exact parameter count, `14.4 KB` LUT size, and `240 B/head` table size while
/// breaking the non-Abelian `SU(2)` homomorphism `D^j(g₁ g₂) = D^j(g₁) D^j(g₂)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WignerDNullMode {
    /// Authentic `SU(2)` / `2I` Wigner-D representation.
    None,
    /// Deterministic seeded bijection on `g ∈ 0..120` applied prior to `D¹`/`D²` lookup.
    PermutedGroup { perm: [u8; HOPF_2I_COUNT] },
}

impl WignerDNullMode {
    /// Builds a deterministic Fisher–Yates permutation of `0..120` from `seed`.
    pub fn permuted_group(mut seed: u64) -> Self {
        let mut perm = [0u8; HOPF_2I_COUNT];
        for i in 0..HOPF_2I_COUNT {
            perm[i] = i as u8;
        }
        for i in (1..HOPF_2I_COUNT).rev() {
            seed = splitmix64(seed);
            let j = (seed as usize) % (i + 1);
            perm.swap(i, j);
        }
        Self::PermutedGroup { perm }
    }

    #[inline]
    pub fn map_group_idx(&self, g: usize) -> usize {
        match self {
            Self::None => g,
            Self::PermutedGroup { perm } => perm[g] as usize,
        }
    }
}

/// Precomputed exact real orthogonal Wigner-D tables (`D¹ ∈ SO(3)`, `D² ∈ SO(5)`) and
/// `120 × 120` relative group index table aligned to `Hopf2ICodebook` / `S3PrimaryTables`.
pub struct WignerDTables {
    /// `120 × 120` L1-resident LUT: `rel_idx_lut[iq][ik] = idx(q̂⁻¹ · k̂) ∈ 0..119` (`14.4 KB`).
    pub rel_idx_lut: [[u8; HOPF_2I_COUNT]; HOPF_2I_COUNT],
    /// Inverse map `inv_table[g] = idx(g⁻¹)`.
    pub inv_table: [u8; HOPF_2I_COUNT],
    /// Exact `f64` `D¹(g) ∈ SO(3)` (`3×3`) for all `g ∈ 2I` (training / gradcheck).
    pub d1_f64: [[[f64; 3]; 3]; HOPF_2I_COUNT],
    /// Exact `f64` `D²(g) ∈ SO(5)` (`5×5`) for all `g ∈ 2I` (training / gradcheck).
    pub d2_f64: [[[f64; 5]; 5]; HOPF_2I_COUNT],
    /// Fixed-point Q15 `D¹(g)` (`round(x * 32768)`) for pure-integer serving/contraction.
    pub d1_q15: [[[i32; 3]; 3]; HOPF_2I_COUNT],
    /// Fixed-point Q15 `D²(g)` (`round(x * 32768)`) for pure-integer serving/contraction.
    pub d2_q15: [[[i32; 5]; 5]; HOPF_2I_COUNT],
}

/// Orthonormal basis `{E₀..E₄}` of real traceless symmetric `3×3` matrices `Sym₀²(ℝ³)`
/// under the Frobenius inner product `⟨A, B⟩ = Tr(Aᵀ B)` (real spherical harmonics `Y_{2,m}`).
fn sym0_basis_3x3() -> [[[f64; 3]; 3]; 5] {
    let s2 = 1.0 / 2.0_f64.sqrt();
    let s6 = 1.0 / 6.0_f64.sqrt();
    [
        // E0: sqrt(2) * xy (m = -2)
        [[0.0, s2, 0.0], [s2, 0.0, 0.0], [0.0, 0.0, 0.0]],
        // E1: sqrt(2) * yz (m = -1)
        [[0.0, 0.0, 0.0], [0.0, 0.0, s2], [0.0, s2, 0.0]],
        // E2: (2z^2 - x^2 - y^2) / sqrt(6) (m = 0)
        [[-s6, 0.0, 0.0], [0.0, -s6, 0.0], [0.0, 0.0, 2.0 * s6]],
        // E3: sqrt(2) * xz (m = +1)
        [[0.0, 0.0, s2], [0.0, 0.0, 0.0], [s2, 0.0, 0.0]],
        // E4: (x^2 - y^2) / sqrt(2) (m = +2)
        [[s2, 0.0, 0.0], [0.0, -s2, 0.0], [0.0, 0.0, 0.0]],
    ]
}

#[inline]
fn quat_to_so3_f64(w: f64, x: f64, y: f64, z: f64) -> [[f64; 3]; 3] {
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

#[inline]
fn so3_to_d2_f64(r: &[[f64; 3]; 3], basis: &[[[f64; 3]; 3]; 5]) -> [[f64; 5]; 5] {
    let mut d2 = [[0.0f64; 5]; 5];
    for b in 0..5 {
        // tmp = R * E_b
        let mut tmp = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += r[i][k] * basis[b][k][j];
                }
                tmp[i][j] = acc;
            }
        }
        // conj = tmp * R^T = R * E_b * R^T
        let mut conj = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += tmp[i][k] * r[j][k];
                }
                conj[i][j] = acc;
            }
        }
        // D²_{a,b} = Tr(E_a^T * R * E_b * R^T)
        for a in 0..5 {
            let mut tr = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    tr += basis[a][i][j] * conj[i][j];
                }
            }
            d2[a][b] = tr;
        }
    }
    d2
}

#[inline]
fn f64_to_q15_i32(v: f64) -> i32 {
    ((v * 32_768.0).round() as i64).clamp(-32_768, 32_768) as i32
}

impl WignerDTables {
    /// Builds `WignerDTables` from the exact canonical `Hopf2ICodebook` and `Hopf2IGroupAlgebra`.
    pub fn build(cb: &Hopf2ICodebook, alg: &Hopf2IGroupAlgebra) -> Self {
        let mut rel_idx_lut = [[0u8; HOPF_2I_COUNT]; HOPF_2I_COUNT];
        for iq in 0..HOPF_2I_COUNT {
            let q_inv = alg.inv_table[iq] as usize;
            for ik in 0..HOPF_2I_COUNT {
                rel_idx_lut[iq][ik] = alg.mul_table[q_inv][ik];
            }
        }

        let basis = sym0_basis_3x3();
        let mut d1_f64 = [[[0.0f64; 3]; 3]; HOPF_2I_COUNT];
        let mut d2_f64 = [[[0.0f64; 5]; 5]; HOPF_2I_COUNT];
        let mut d1_q15 = [[[0i32; 3]; 3]; HOPF_2I_COUNT];
        let mut d2_q15 = [[[0i32; 5]; 5]; HOPF_2I_COUNT];

        for g in 0..HOPF_2I_COUNT {
            // Exact f64 unit quaternion directly from Z[phi] integers (2*q = a + b*phi).
            let w = (cb.z_phi_a[g][0] as f64 + (cb.z_phi_b[g][0] as f64) * PHI_F64) * 0.5;
            let x = (cb.z_phi_a[g][1] as f64 + (cb.z_phi_b[g][1] as f64) * PHI_F64) * 0.5;
            let y = (cb.z_phi_a[g][2] as f64 + (cb.z_phi_b[g][2] as f64) * PHI_F64) * 0.5;
            let z = (cb.z_phi_a[g][3] as f64 + (cb.z_phi_b[g][3] as f64) * PHI_F64) * 0.5;

            let r = quat_to_so3_f64(w, x, y, z);
            let d2 = so3_to_d2_f64(&r, &basis);
            d1_f64[g] = r;
            d2_f64[g] = d2;

            for a in 0..3 {
                for b in 0..3 {
                    d1_q15[g][a][b] = f64_to_q15_i32(r[a][b]);
                }
            }
            for a in 0..5 {
                for b in 0..5 {
                    d2_q15[g][a][b] = f64_to_q15_i32(d2[a][b]);
                }
            }
        }

        Self {
            rel_idx_lut,
            inv_table: alg.inv_table,
            d1_f64,
            d2_f64,
            d1_q15,
            d2_q15,
        }
    }

    /// Global singleton initialized once using canonical `Hopf2ICodebook` ordering.
    pub fn global() -> &'static Self {
        static TABLES: OnceLock<WignerDTables> = OnceLock::new();
        TABLES.get_or_init(|| {
            let cb = Hopf2ICodebook::build();
            let alg = Hopf2IGroupAlgebra::build(&cb);
            Self::build(&cb, &alg)
        })
    }

    /// Raw `14,400`-byte serialization of `rel_idx_lut`.
    pub fn rel_idx_lut_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HOPF_2I_COUNT * HOPF_2I_COUNT);
        for row in &self.rel_idx_lut {
            out.extend_from_slice(row);
        }
        out
    }

    #[inline]
    pub fn rel_idx_lut_fnv1a64(&self) -> u64 {
        rel_idx_lut_fnv1a64(&self.rel_idx_lut)
    }

    #[inline]
    pub fn rel_idx_lut_fnv1a32(&self) -> u32 {
        rel_idx_lut_fnv1a32(&self.rel_idx_lut)
    }

    #[inline]
    pub fn d1_q15_fnv1a64(&self) -> u64 {
        d1_q15_fnv1a64(&self.d1_q15)
    }

    #[inline]
    pub fn d2_q15_fnv1a64(&self) -> u64 {
        d2_q15_fnv1a64(&self.d2_q15)
    }

    /// Verifies alignment with `S3PrimaryTables` (`rel_class_lut[q][k] == class_of[rel_idx_lut[q][k]]`).
    pub fn verify_alignment(&self, s3_tbl: &S3HarmonicTable, primary: &S3PrimaryTables) -> bool {
        for q in 0..HOPF_2I_COUNT {
            for k in 0..HOPF_2I_COUNT {
                let rel = self.rel_idx_lut[q][k] as usize;
                if s3_tbl.class_of[rel] != primary.rel_class_lut[q][k] {
                    return false;
                }
            }
        }
        true
    }
}

/// Pure-integer pre-contraction of scalar character gains `g_char_q15[0..9]` (`L_max ∈ {1,2,4,8}`),
/// Spin-1 weights `w1_q12[9]`, and Spin-2 weights `w2_q12[25]` into the single `120`-entry
/// `i16` Q10 group lookup table `T_h[0..120]` (`240 B/head`).
///
/// Exact `0`-bit-diff invariant: when `w1_q12 == 0` and `w2_q12 == 0`,
/// `T_h[g] == q15_to_q10_sym(s3_tbl.gains_to_class_q15(g_char_q15, l_max)[class_of[g]])` for all `g`.
pub fn contract_head_table_q10(
    tables: &WignerDTables,
    s3_tbl: &S3HarmonicTable,
    g_char_q15: &[i32; NUM_2I_CLASSES],
    l_max: usize,
    w1_q12: &[i16; WIGNER_D_W1_ELEMS],
    w2_q12: &[i16; WIGNER_D_W2_ELEMS],
    null_mode: &WignerDNullMode,
) -> [i16; HOPF_2I_COUNT] {
    let class_q15 = s3_tbl.gains_to_class_q15(g_char_q15, l_max);
    let mut class_q10 = [0i16; NUM_2I_CLASSES];
    for c in 0..NUM_2I_CLASSES {
        class_q10[c] = q15_to_q10_sym(class_q15[c]);
    }
    contract_head_table_from_class_q10(tables, s3_tbl, &class_q10, w1_q12, w2_q12, null_mode)
}

/// Pure-integer pre-contraction starting directly from an existing `S3PrimaryBlockParams`
/// Q10 class table `class_q10[0..9]`.
///
/// Exact `0`-bit-diff invariant: when `w1_q12 == 0` and `w2_q12 == 0`,
/// `T_h[g] == class_q10[s3_tbl.class_of[g]]` for all `g ∈ 0..120`.
pub fn contract_head_table_from_class_q10(
    tables: &WignerDTables,
    s3_tbl: &S3HarmonicTable,
    class_q10: &[i16; NUM_2I_CLASSES],
    w1_q12: &[i16; WIGNER_D_W1_ELEMS],
    w2_q12: &[i16; WIGNER_D_W2_ELEMS],
    null_mode: &WignerDNullMode,
) -> [i16; HOPF_2I_COUNT] {
    let mut out = [0i16; HOPF_2I_COUNT];
    for g in 0..HOPF_2I_COUNT {
        let cls = s3_tbl.class_of[g] as usize;
        let base_q10 = class_q10[cls] as i64;
        let g_eff = null_mode.map_group_idx(g);

        let mut delta_q27: i64 = 0;
        for a in 0..3 {
            for b in 0..3 {
                delta_q27 += (w1_q12[a * 3 + b] as i64) * (tables.d1_q15[g_eff][a][b] as i64);
            }
        }
        for a in 0..5 {
            for b in 0..5 {
                delta_q27 += (w2_q12[a * 5 + b] as i64) * (tables.d2_q15[g_eff][a][b] as i64);
            }
        }
        let delta_q10 = round_shift_sym_i64(delta_q27, 17);
        out[g] = (base_q10 + delta_q10).clamp(-32_767, 32_767) as i16;
    }
    out
}

/// Differentiable `f64` contraction `T[g] = Σ_{ℓ=0}^{l_max} g_char[ℓ] χ_ℓ[cls(g)] + ⟨W¹, D¹(g_eff)⟩ + ⟨W², D²(g_eff)⟩`.
pub fn contract_head_table_f64(
    tables: &WignerDTables,
    s3_tbl: &S3HarmonicTable,
    g_char: &[f64; NUM_2I_CLASSES],
    l_max: usize,
    w1: &[f64; WIGNER_D_W1_ELEMS],
    w2: &[f64; WIGNER_D_W2_ELEMS],
    null_mode: &WignerDNullMode,
) -> [f64; HOPF_2I_COUNT] {
    let class_f64 = s3_tbl.gains_to_class_f64(g_char, l_max);
    let mut out = [0.0f64; HOPF_2I_COUNT];
    for g in 0..HOPF_2I_COUNT {
        let cls = s3_tbl.class_of[g] as usize;
        let g_eff = null_mode.map_group_idx(g);
        let mut acc = class_f64[cls];
        for a in 0..3 {
            for b in 0..3 {
                acc += w1[a * 3 + b] * tables.d1_f64[g_eff][a][b];
            }
        }
        for a in 0..5 {
            for b in 0..5 {
                acc += w2[a * 5 + b] * tables.d2_f64[g_eff][a][b];
            }
        }
        out[g] = acc;
    }
    out
}

/// Quantizes `f64` gains + Wigner-D matrices to `i16` Q10 table matching
/// `S3PrimaryBlockParams::quantize_class_table_q10` bit-for-bit when `w1 == 0` and `w2 == 0`.
pub fn contract_head_table_q10_from_f64(
    tables: &WignerDTables,
    s3_tbl: &S3HarmonicTable,
    g_char: &[f64; NUM_2I_CLASSES],
    l_max: usize,
    w1: &[f64; WIGNER_D_W1_ELEMS],
    w2: &[f64; WIGNER_D_W2_ELEMS],
    null_mode: &WignerDNullMode,
) -> [i16; HOPF_2I_COUNT] {
    let is_zero = w1.iter().all(|&x| x == 0.0) && w2.iter().all(|&x| x == 0.0);
    if is_zero {
        let cls_q10 = S3PrimaryBlockParams::quantize_class_table_q10(s3_tbl, g_char, l_max);
        let mut out = [0i16; HOPF_2I_COUNT];
        for g in 0..HOPF_2I_COUNT {
            out[g] = cls_q10[s3_tbl.class_of[g] as usize];
        }
        return out;
    }
    let t_f64 = contract_head_table_f64(tables, s3_tbl, g_char, l_max, w1, w2, null_mode);
    let mut out = [0i16; HOPF_2I_COUNT];
    for g in 0..HOPF_2I_COUNT {
        out[g] = ((t_f64[g] * 1024.0).round() as i64).clamp(-32_767, 32_767) as i16;
    }
    out
}

/// Exact analytical backward of `contract_head_table_f64`.
/// Returns `(d_g_char, d_w1, d_w2)`.
///
/// When `apply_sobolev` is `true`, applies Sobolev damping factors:
/// - scalar character gain `ℓ`: `1 / (1 + ℓ²)`
/// - Spin-1 `W¹` (`j = 1`, `2j = 2`): `1 / (1 + 2²) = 1 / 5`
/// - Spin-2 `W²` (`j = 2`, `2j = 4`): `1 / (1 + 4²) = 1 / 17`
pub fn wigner_d_table_backward(
    tables: &WignerDTables,
    s3_tbl: &S3HarmonicTable,
    d_table: &[f64; HOPF_2I_COUNT],
    l_max: usize,
    apply_sobolev: bool,
    null_mode: &WignerDNullMode,
) -> (
    [f64; NUM_2I_CLASSES],
    [f64; WIGNER_D_W1_ELEMS],
    [f64; WIGNER_D_W2_ELEMS],
) {
    let limit = l_max.min(NUM_2I_CLASSES - 1);
    let mut d_class = [0.0f64; NUM_2I_CLASSES];
    let mut d_w1 = [0.0f64; WIGNER_D_W1_ELEMS];
    let mut d_w2 = [0.0f64; WIGNER_D_W2_ELEMS];

    for g in 0..HOPF_2I_COUNT {
        let dt = d_table[g];
        let cls = s3_tbl.class_of[g] as usize;
        let g_eff = null_mode.map_group_idx(g);
        d_class[cls] += dt;
        for a in 0..3 {
            for b in 0..3 {
                d_w1[a * 3 + b] += dt * tables.d1_f64[g_eff][a][b];
            }
        }
        for a in 0..5 {
            for b in 0..5 {
                d_w2[a * 5 + b] += dt * tables.d2_f64[g_eff][a][b];
            }
        }
    }

    let mut d_g_char = [0.0f64; NUM_2I_CLASSES];
    for ell in 0..=limit {
        let mut acc = 0.0f64;
        for cls in 0..NUM_2I_CLASSES {
            acc += d_class[cls] * s3_tbl.chi_f64[ell][cls];
        }
        d_g_char[ell] = acc;
    }

    if apply_sobolev {
        for ell in 0..=limit {
            d_g_char[ell] /= 1.0 + ((ell * ell) as f64);
        }
        for v in &mut d_w1 {
            *v *= SOBOLEV_DAMPING_W1;
        }
        for v in &mut d_w2 {
            *v *= SOBOLEV_DAMPING_W2;
        }
    }

    (d_g_char, d_w1, d_w2)
}

/// Per-head non-Abelian Wigner-D weights in Q12 (`68 B/head`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WignerDHeadParams {
    /// Spin-1 `3×3` matrix `W¹` in Q12 (`i16`, clamped `[-32767, 32767]`).
    pub w1_q12: [i16; WIGNER_D_W1_ELEMS],
    /// Spin-2 `5×5` matrix `W²` in Q12 (`i16`, clamped `[-32767, 32767]`).
    pub w2_q12: [i16; WIGNER_D_W2_ELEMS],
}

impl WignerDHeadParams {
    #[inline]
    pub const fn zeros() -> Self {
        Self {
            w1_q12: [0i16; WIGNER_D_W1_ELEMS],
            w2_q12: [0i16; WIGNER_D_W2_ELEMS],
        }
    }

    pub fn validate(&self, block_idx: usize, head_idx: usize) -> Result<(), String> {
        for (i, &v) in self.w1_q12.iter().enumerate() {
            if v == i16::MIN {
                return Err(format!(
                    "wigner_d block {block_idx} head {head_idx}: w1_q12[{i}] = -32768 out of [-32767, 32767]"
                ));
            }
        }
        for (i, &v) in self.w2_q12.iter().enumerate() {
            if v == i16::MIN {
                return Err(format!(
                    "wigner_d block {block_idx} head {head_idx}: w2_q12[{i}] = -32768 out of [-32767, 32767]"
                ));
            }
        }
        Ok(())
    }
}

/// Compact wire-serialized Wigner-D parameters across all blocks and heads
/// (`16 B` header + `num_blocks * num_heads * 68 B`; for 8 blocks × 8 heads: `16 + 4,352 = 4,368 B`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WignerDParams {
    pub version: u32,
    pub num_blocks: usize,
    pub num_heads: usize,
    pub flags: u32,
    /// Flattened `[num_blocks * num_heads]` in block-major, head-minor order.
    pub heads: Vec<WignerDHeadParams>,
}

impl WignerDParams {
    /// Exact payload byte count (`num_blocks * num_heads * 68`).
    #[inline]
    pub const fn payload_bytes(num_blocks: usize, num_heads: usize) -> usize {
        num_blocks * num_heads * WIGNER_D_HEAD_BYTES
    }

    /// Exact total serialized byte count (`16 + num_blocks * num_heads * 68`).
    #[inline]
    pub const fn trailer_bytes(num_blocks: usize, num_heads: usize) -> usize {
        WIGNER_D_HEADER_BYTES + Self::payload_bytes(num_blocks, num_heads)
    }

    /// Function-preserving zero initialization (`T_h` equals scalar character table identically).
    pub fn zeros(num_blocks: usize, num_heads: usize) -> Self {
        Self {
            version: WIGNER_D_VERSION,
            num_blocks,
            num_heads,
            flags: 0,
            heads: vec![WignerDHeadParams::zeros(); num_blocks * num_heads],
        }
    }

    #[inline]
    pub fn head(&self, block_idx: usize, head_idx: usize) -> &WignerDHeadParams {
        &self.heads[block_idx * self.num_heads + head_idx]
    }

    #[inline]
    pub fn head_mut(&mut self, block_idx: usize, head_idx: usize) -> &mut WignerDHeadParams {
        &mut self.heads[block_idx * self.num_heads + head_idx]
    }

    /// Pre-contracts all `120`-entry Q10 group lookup tables for a given block.
    pub fn contract_block_tables_q10(
        &self,
        block_idx: usize,
        tables: &WignerDTables,
        s3_tbl: &S3HarmonicTable,
        class_tables_q10: &[[i16; NUM_2I_CLASSES]],
        null_mode: &WignerDNullMode,
    ) -> Vec<[i16; HOPF_2I_COUNT]> {
        assert_eq!(class_tables_q10.len(), self.num_heads);
        let mut out = Vec::with_capacity(self.num_heads);
        for h in 0..self.num_heads {
            let hp = self.head(block_idx, h);
            out.push(contract_head_table_from_class_q10(
                tables,
                s3_tbl,
                &class_tables_q10[h],
                &hp.w1_q12,
                &hp.w2_q12,
                null_mode,
            ));
        }
        out
    }

    pub fn validate(&self, expected_blocks: usize, expected_heads: usize) -> Result<(), String> {
        if self.version != WIGNER_D_VERSION {
            return Err(format!(
                "wigner_d unsupported version {} (expected {})",
                self.version, WIGNER_D_VERSION
            ));
        }
        if self.flags != 0 {
            return Err(format!("wigner_d unknown flags 0x{:08x}", self.flags));
        }
        if expected_blocks == 0 || expected_heads == 0 {
            return Err("wigner_d requires num_blocks >= 1 and num_heads >= 1".into());
        }
        if self.num_blocks != expected_blocks {
            return Err(format!(
                "wigner_d num_blocks {} != expected {expected_blocks}",
                self.num_blocks
            ));
        }
        if self.num_heads != expected_heads {
            return Err(format!(
                "wigner_d num_heads {} != expected {expected_heads}",
                self.num_heads
            ));
        }
        let want_heads = expected_blocks * expected_heads;
        if self.heads.len() != want_heads {
            return Err(format!(
                "wigner_d heads len {} != expected {want_heads}",
                self.heads.len()
            ));
        }
        for b in 0..expected_blocks {
            for h in 0..expected_heads {
                self.head(b, h).validate(b, h)?;
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::trailer_bytes(self.num_blocks, self.num_heads));
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.num_blocks as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_heads as u32).to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        for hp in &self.heads {
            for &v in &hp.w1_q12 {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &hp.w2_q12 {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub fn from_bytes(
        bytes: &[u8],
        expected_blocks: usize,
        expected_heads: usize,
    ) -> Result<Self, String> {
        let need = Self::trailer_bytes(expected_blocks, expected_heads);
        if bytes.len() != need {
            return Err(format!(
                "wigner_d trailer len {} != expected {need}",
                bytes.len()
            ));
        }
        let version = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let num_blocks = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let num_heads = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let flags = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);

        let mut cursor = WIGNER_D_HEADER_BYTES;
        let total = expected_blocks * expected_heads;
        let mut heads = Vec::with_capacity(total);
        for _ in 0..total {
            let mut w1_q12 = [0i16; WIGNER_D_W1_ELEMS];
            for v in &mut w1_q12 {
                *v = i16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
                cursor += 2;
            }
            let mut w2_q12 = [0i16; WIGNER_D_W2_ELEMS];
            for v in &mut w2_q12 {
                *v = i16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
                cursor += 2;
            }
            heads.push(WignerDHeadParams { w1_q12, w2_q12 });
        }
        let params = Self {
            version,
            num_blocks,
            num_heads,
            flags,
            heads,
        };
        params.validate(expected_blocks, expected_heads)?;
        Ok(params)
    }

    pub fn fnv1a64(&self) -> u64 {
        fnv1a_64_bytes(&self.to_bytes())
    }

    pub fn fnv1a32(&self) -> u32 {
        fnv1a_32_bytes(&self.to_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_fixtures() -> (Hopf2ICodebook, Hopf2IGroupAlgebra, S3HarmonicTable, WignerDTables) {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let s3 = S3HarmonicTable::build(&cb, &alg);
        let wd = WignerDTables::build(&cb, &alg);
        (cb, alg, s3, wd)
    }

    #[test]
    fn test_wigner_d_orthogonality_and_homomorphism() {
        let (_cb, alg, s3, wd) = build_fixtures();
        let primary = S3PrimaryTables::global();
        assert!(wd.verify_alignment(&s3, primary));
        assert_eq!(wd.rel_idx_lut_bytes().len(), HOPF_2I_COUNT * HOPF_2I_COUNT);

        // 1. Orthogonality D^j(g)^T D^j(g) = I (tol < 1e-12) for all 120 g in 2I, j in {1, 2}.
        let mut max_orth_d1 = 0.0f64;
        let mut max_orth_d2 = 0.0f64;
        for g in 0..HOPF_2I_COUNT {
            for a in 0..3 {
                for b in 0..3 {
                    let mut dot = 0.0;
                    for k in 0..3 {
                        dot += wd.d1_f64[g][k][a] * wd.d1_f64[g][k][b];
                    }
                    let want = if a == b { 1.0 } else { 0.0 };
                    max_orth_d1 = max_orth_d1.max((dot - want).abs());
                }
            }
            for a in 0..5 {
                for b in 0..5 {
                    let mut dot = 0.0;
                    for k in 0..5 {
                        dot += wd.d2_f64[g][k][a] * wd.d2_f64[g][k][b];
                    }
                    let want = if a == b { 1.0 } else { 0.0 };
                    max_orth_d2 = max_orth_d2.max((dot - want).abs());
                }
            }
        }
        assert!(
            max_orth_d1 < 1e-12,
            "D1 orthogonality error {max_orth_d1:e} >= 1e-12"
        );
        assert!(
            max_orth_d2 < 1e-12,
            "D2 orthogonality error {max_orth_d2:e} >= 1e-12"
        );

        // 2. Exact group homomorphism D^j(g1 * g2) = D^j(g1) * D^j(g2) across all 14,400 pairs.
        let mut max_hom_d1 = 0.0f64;
        let mut max_hom_d2 = 0.0f64;
        for g1 in 0..HOPF_2I_COUNT {
            for g2 in 0..HOPF_2I_COUNT {
                let g12 = alg.mul_table[g1][g2] as usize;
                for a in 0..3 {
                    for b in 0..3 {
                        let mut prod = 0.0;
                        for k in 0..3 {
                            prod += wd.d1_f64[g1][a][k] * wd.d1_f64[g2][k][b];
                        }
                        max_hom_d1 = max_hom_d1.max((prod - wd.d1_f64[g12][a][b]).abs());
                    }
                }
                for a in 0..5 {
                    for b in 0..5 {
                        let mut prod = 0.0;
                        for k in 0..5 {
                            prod += wd.d2_f64[g1][a][k] * wd.d2_f64[g2][k][b];
                        }
                        max_hom_d2 = max_hom_d2.max((prod - wd.d2_f64[g12][a][b]).abs());
                    }
                }
            }
        }
        assert!(
            max_hom_d1 < 1e-11,
            "D1 homomorphism error {max_hom_d1:e} >= 1e-11"
        );
        assert!(
            max_hom_d2 < 1e-11,
            "D2 homomorphism error {max_hom_d2:e} >= 1e-11"
        );
    }

    #[test]
    fn test_wigner_d_characters_and_peter_weyl() {
        let (_cb, _alg, s3, wd) = build_fixtures();

        // 3. Exact character trace identities: Tr D¹(g) == χ₂(g) and Tr D²(g) == χ₄(g).
        let mut max_tr1 = 0.0f64;
        let mut max_tr2 = 0.0f64;
        for g in 0..HOPF_2I_COUNT {
            let cls = s3.class_of[g] as usize;
            let tr1 = wd.d1_f64[g][0][0] + wd.d1_f64[g][1][1] + wd.d1_f64[g][2][2];
            let tr2 = (0..5).map(|i| wd.d2_f64[g][i][i]).sum::<f64>();
            max_tr1 = max_tr1.max((tr1 - s3.chi_f64[2][cls]).abs());
            max_tr2 = max_tr2.max((tr2 - s3.chi_f64[4][cls]).abs());
        }
        assert!(max_tr1 < 1e-12, "Tr(D1) - chi_2 max err {max_tr1:e}");
        assert!(max_tr2 < 1e-12, "Tr(D2) - chi_4 max err {max_tr2:e}");

        // 4. Exact Peter–Weyl orthogonality across all j1, j2 in {1, 2}.
        let inv_n = 1.0 / (HOPF_2I_COUNT as f64);
        let mut max_pw = 0.0f64;
        // (1, 1) -> (1/3) delta_{ac} delta_{bd}
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        let s: f64 = (0..HOPF_2I_COUNT)
                            .map(|g| wd.d1_f64[g][a][b] * wd.d1_f64[g][c][d])
                            .sum::<f64>()
                            * inv_n;
                        let want = if a == c && b == d { 1.0 / 3.0 } else { 0.0 };
                        max_pw = max_pw.max((s - want).abs());
                    }
                }
            }
        }
        // (2, 2) -> (1/5) delta_{ac} delta_{bd}
        for a in 0..5 {
            for b in 0..5 {
                for c in 0..5 {
                    for d in 0..5 {
                        let s: f64 = (0..HOPF_2I_COUNT)
                            .map(|g| wd.d2_f64[g][a][b] * wd.d2_f64[g][c][d])
                            .sum::<f64>()
                            * inv_n;
                        let want = if a == c && b == d { 1.0 / 5.0 } else { 0.0 };
                        max_pw = max_pw.max((s - want).abs());
                    }
                }
            }
        }
        // (1, 2) -> 0 identically
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..5 {
                    for d in 0..5 {
                        let s: f64 = (0..HOPF_2I_COUNT)
                            .map(|g| wd.d1_f64[g][a][b] * wd.d2_f64[g][c][d])
                            .sum::<f64>()
                            * inv_n;
                        max_pw = max_pw.max(s.abs());
                    }
                }
            }
        }
        assert!(max_pw < 1e-12, "Peter-Weyl orthogonality error {max_pw:e}");
    }

    #[test]
    fn test_wigner_d_chirality_and_zero_bit_diff() {
        let (_cb, alg, s3, wd) = build_fixtures();

        // 5. Exact chirality: skew-symmetric W¹ yields T[g] != T[g⁻¹] and exact antisymmetry.
        let g_char = [0.25, 0.5, 0.15, -0.1, 0.08, -0.04, 0.03, 0.02, -0.01];
        let w1_skew = [
            0.0, 0.6, -0.35, //
            -0.6, 0.0, 0.45, //
            0.35, -0.45, 0.0,
        ];
        let w2_zero = [0.0f64; WIGNER_D_W2_ELEMS];
        let t_f64 = contract_head_table_f64(
            &wd,
            &s3,
            &g_char,
            8,
            &w1_skew,
            &w2_zero,
            &WignerDNullMode::None,
        );
        let mut chiral_count = 0usize;
        for g in 0..HOPF_2I_COUNT {
            let g_inv = alg.inv_table[g] as usize;
            let diff = t_f64[g] - t_f64[g_inv];
            if diff.abs() > 1e-6 {
                chiral_count += 1;
            }
            let expected_2w1d1: f64 = (0..3)
                .flat_map(|a| (0..3).map(move |b| (a, b)))
                .map(|(a, b)| 2.0 * w1_skew[a * 3 + b] * wd.d1_f64[g][a][b])
                .sum();
            assert!((diff - expected_2w1d1).abs() < 1e-12);
        }
        assert!(chiral_count > 0, "skew-symmetric W1 must break inversion symmetry");

        // 6. Exact 0-bit-diff function preservation when W¹ = W² = 0 across all L_max ∈ {1,2,4,8}.
        let g_char_q15 = [8192, 4096, -2048, 1024, 512, -256, 128, -64, 32];
        let w1_q12_z = [0i16; WIGNER_D_W1_ELEMS];
        let w2_q12_z = [0i16; WIGNER_D_W2_ELEMS];
        let w1_f_z = [0.0f64; WIGNER_D_W1_ELEMS];
        for &l_max in &[1usize, 2, 4, 8] {
            let t_q10 = contract_head_table_q10(
                &wd,
                &s3,
                &g_char_q15,
                l_max,
                &w1_q12_z,
                &w2_q12_z,
                &WignerDNullMode::None,
            );
            let cls_q15 = s3.gains_to_class_q15(&g_char_q15, l_max);
            for g in 0..HOPF_2I_COUNT {
                let want = q15_to_q10_sym(cls_q15[s3.class_of[g] as usize]);
                assert_eq!(t_q10[g], want, "0-bit-diff broken at l_max={l_max} g={g}");
            }

            let t_from_f64 = contract_head_table_q10_from_f64(
                &wd,
                &s3,
                &g_char,
                l_max,
                &w1_f_z,
                &w2_zero,
                &WignerDNullMode::None,
            );
            let ref_cls_q10 = S3PrimaryBlockParams::quantize_class_table_q10(&s3, &g_char, l_max);
            for g in 0..HOPF_2I_COUNT {
                assert_eq!(
                    t_from_f64[g],
                    ref_cls_q10[s3.class_of[g] as usize],
                    "0-bit-diff vs S3PrimaryBlockParams broken at l_max={l_max} g={g}"
                );
            }
        }
    }

    #[test]
    fn test_wigner_d_fd_gradcheck_and_sobolev() {
        let (_cb, _alg, s3, wd) = build_fixtures();
        let mut g_char = [0.12, -0.31, 0.22, -0.07, 0.19, 0.05, -0.11, 0.09, -0.04];
        let mut w1 = [0.0f64; WIGNER_D_W1_ELEMS];
        let mut w2 = [0.0f64; WIGNER_D_W2_ELEMS];
        for i in 0..WIGNER_D_W1_ELEMS {
            w1[i] = ((i as f64) * 0.71).sin() * 0.25;
        }
        for i in 0..WIGNER_D_W2_ELEMS {
            w2[i] = ((i as f64) * 0.43 + 0.2).cos() * 0.18;
        }
        let d_table: [f64; HOPF_2I_COUNT] = core::array::from_fn(|g| ((g as f64) * 0.17).sin());

        let l_max = 8usize;
        let mode = WignerDNullMode::None;
        let (dg, dw1, dw2) = wigner_d_table_backward(&wd, &s3, &d_table, l_max, false, &mode);
        let (dg_sob, dw1_sob, dw2_sob) =
            wigner_d_table_backward(&wd, &s3, &d_table, l_max, true, &mode);

        let loss = |gc: &[f64; 9], m1: &[f64; 9], m2: &[f64; 25]| -> f64 {
            let t = contract_head_table_f64(&wd, &s3, gc, l_max, m1, m2, &mode);
            (0..HOPF_2I_COUNT).map(|g| t[g] * d_table[g]).sum()
        };

        let eps = 1e-6f64;
        let mut num_g = 0.0;
        let mut den_g = 0.0;
        for i in 0..NUM_2I_CLASSES {
            let orig = g_char[i];
            g_char[i] = orig + eps;
            let lp = loss(&g_char, &w1, &w2);
            g_char[i] = orig - eps;
            let lm = loss(&g_char, &w1, &w2);
            g_char[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            num_g += (fd - dg[i]).powi(2);
            den_g += fd.powi(2);
            assert!((dg_sob[i] - dg[i] / (1.0 + (i * i) as f64)).abs() < 1e-12);
        }
        let rel_g = (num_g / den_g.max(1e-30)).sqrt();
        assert!(rel_g < 1e-6, "d_g_char rel_l2 {rel_g:e} >= 1e-6");

        let mut num_1 = 0.0;
        let mut den_1 = 0.0;
        for i in 0..WIGNER_D_W1_ELEMS {
            let orig = w1[i];
            w1[i] = orig + eps;
            let lp = loss(&g_char, &w1, &w2);
            w1[i] = orig - eps;
            let lm = loss(&g_char, &w1, &w2);
            w1[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            num_1 += (fd - dw1[i]).powi(2);
            den_1 += fd.powi(2);
            assert!((dw1_sob[i] - dw1[i] * SOBOLEV_DAMPING_W1).abs() < 1e-12);
        }
        let rel_1 = (num_1 / den_1.max(1e-30)).sqrt();
        assert!(rel_1 < 1e-6, "d_w1 rel_l2 {rel_1:e} >= 1e-6");

        let mut num_2 = 0.0;
        let mut den_2 = 0.0;
        for i in 0..WIGNER_D_W2_ELEMS {
            let orig = w2[i];
            w2[i] = orig + eps;
            let lp = loss(&g_char, &w1, &w2);
            w2[i] = orig - eps;
            let lm = loss(&g_char, &w1, &w2);
            w2[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            num_2 += (fd - dw2[i]).powi(2);
            den_2 += fd.powi(2);
            assert!((dw2_sob[i] - dw2[i] * SOBOLEV_DAMPING_W2).abs() < 1e-12);
        }
        let rel_2 = (num_2 / den_2.max(1e-30)).sqrt();
        assert!(rel_2 < 1e-6, "d_w2 rel_l2 {rel_2:e} >= 1e-6");
    }

    #[test]
    fn test_wigner_d_serialization_and_permuted_null() {
        let (_cb, alg, s3, wd) = build_fixtures();

        // 8. Wire serialization roundtrip & byte budget (8 blocks × 8 heads -> 4,352 B payload).
        let (nb, nh) = (8usize, 8usize);
        assert_eq!(WignerDParams::payload_bytes(nb, nh), 4_352);
        assert_eq!(WignerDParams::trailer_bytes(nb, nh), 16 + 4_352);

        let mut params = WignerDParams::zeros(nb, nh);
        for b in 0..nb {
            for h in 0..nh {
                let hp = params.head_mut(b, h);
                for i in 0..WIGNER_D_W1_ELEMS {
                    hp.w1_q12[i] = ((b * 97 + h * 31 + i * 13) as i16 % 4001) - 2000;
                }
                for i in 0..WIGNER_D_W2_ELEMS {
                    hp.w2_q12[i] = ((b * 53 + h * 19 + i * 29) as i16 % 3001) - 1500;
                }
            }
        }
        let bytes = params.to_bytes();
        assert_eq!(bytes.len(), WignerDParams::trailer_bytes(nb, nh));
        let back = WignerDParams::from_bytes(&bytes, nb, nh).expect("roundtrip must succeed");
        assert_eq!(back, params);
        assert!(WignerDParams::from_bytes(&bytes[..bytes.len() - 1], nb, nh).is_err());

        // Reject i16::MIN sentinel.
        let mut bad = params.clone();
        bad.head_mut(0, 0).w1_q12[0] = i16::MIN;
        assert!(bad.validate(nb, nh).is_err());

        // Equal-byte PermutedGroup null control must break the SU(2) homomorphism.
        let null = WignerDNullMode::permuted_group(0xD15E_A5E5_2026_0001);
        let mut seen = [false; HOPF_2I_COUNT];
        for g in 0..HOPF_2I_COUNT {
            seen[null.map_group_idx(g)] = true;
        }
        assert!(seen.iter().all(|&x| x), "PermutedGroup must be a bijection");

        let mut max_null_hom_d1 = 0.0f64;
        let mut max_null_hom_d2 = 0.0f64;
        for g1 in 0..HOPF_2I_COUNT {
            for g2 in 0..HOPF_2I_COUNT {
                let g12 = alg.mul_table[g1][g2] as usize;
                let p1 = null.map_group_idx(g1);
                let p2 = null.map_group_idx(g2);
                let p12 = null.map_group_idx(g12);
                let mut prod1 = 0.0;
                for k in 0..3 {
                    prod1 += wd.d1_f64[p1][0][k] * wd.d1_f64[p2][k][0];
                }
                max_null_hom_d1 = max_null_hom_d1.max((prod1 - wd.d1_f64[p12][0][0]).abs());
                let mut prod2 = 0.0;
                for k in 0..5 {
                    prod2 += wd.d2_f64[p1][0][k] * wd.d2_f64[p2][k][0];
                }
                max_null_hom_d2 = max_null_hom_d2.max((prod2 - wd.d2_f64[p12][0][0]).abs());
            }
        }
        assert!(
            max_null_hom_d1 > 0.5 && max_null_hom_d2 > 0.5,
            "PermutedGroup must break homomorphism: d1={max_null_hom_d1}, d2={max_null_hom_d2}"
        );

        // Equal-byte contracted tables differ when W¹, W² != 0.
        let class_q10 = [256i16; NUM_2I_CLASSES];
        let hp = params.head(0, 0);
        let t_real = contract_head_table_from_class_q10(
            &wd,
            &s3,
            &class_q10,
            &hp.w1_q12,
            &hp.w2_q12,
            &WignerDNullMode::None,
        );
        let t_null = contract_head_table_from_class_q10(
            &wd,
            &s3,
            &class_q10,
            &hp.w1_q12,
            &hp.w2_q12,
            &null,
        );
        assert_eq!(core::mem::size_of_val(&t_real), core::mem::size_of_val(&t_null));
        assert_ne!(t_real, t_null);
    }
}
