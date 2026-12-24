//! UORL v10: the UORL v8 file with the routed experts stored as E8 two-level share-half codes
//! (group 64, 2.75 bits per weight). Normative spec: `docs/uorl-v10-e8-spec.md`.
//!
//! This module is the file format only: the extension header, the manifest, the layout, the
//! canonical-form rules and the E8 root table. The integer expert forward lives with the
//! serving code.

use crate::hopf2i::{
    hopf2i_ham_expand_i8_zphi, Hopf2IFibreMode, Hopf2IHamGroup, Hopf2IHamMatrix, Hopf2IHamMode,
    HOPF2I_HAM_GROUP_BLOCKS, HOPF2I_HAM_ZERO_SENTINEL,
};
use crate::model::{
    forward_step_exact_with, RoutedExperts, UorlV2Header, UorlV2Model, UorlV2State,
    ASSOC_MODES_V11B, HEADER_BYTES_V2, UORL_V6_VERSION,
};
use crate::p3_csr_distill::{csr_trailer_bytes, CsrReadoutParams};
use crate::p3c_mtp_rlvr::{
    mtp_trailer_bytes, MtpParams, MTP_MAX_HEADS, MTP_MIN_HEADS, MTP_VERSION,
};
use crate::s3_harmonics::{
    quats_q15_fnv1a32, S3PrimaryBlockParams, S3PrimaryParams, S3PrimaryTables, NUM_2I_CLASSES,
};
use crate::stage3::{Stage3AParams, Stage3BParams};
use crate::stage3c::{
    moe_2i2i_route_q12, MoE2I2IBlockParams, MoE2I2IExact, MoE2I2IParams, MOE_2I2I_ACTIVE_K,
    MOE_2I_SIZE, MOE_QUATS_Q15_FNV1A32,
};
use crate::tilebank::{
    decode_tile_4x4, pack_slot_4x4, unpack_slot_4x4, UorAddrTile4Matrix, B4_PERM_COUNT,
    B4_TABLES_FNV1A32, DEFAULT_TILE4_CODEBOOK_K, TILE4_ELEMS, TILE4_Q_DENOM,
};
use crate::weight_codes::{Hopf2ICodebook, HOPF_2I_COUNT, PHI_Q15};
use crate::{HopfFiberPointQ30, SpeakerPhase};
use std::fmt;
use std::sync::OnceLock;

pub const UORL_V10_VERSION: u32 = 10;
pub const V10_EXT_BYTES: usize = 64;
pub const V10_MANIFEST_OFFSET: usize = HEADER_BYTES_V2 + V10_EXT_BYTES;
pub const V10_WEIGHT_CODE_E8: u32 = 1;
pub const V10_WEIGHT_CODE_HOPF2I_HAM2: u32 = 3;
pub const V10_WEIGHT_CODE_UOR_ADDR_TILE4: u32 = 4;
pub const V10_GROUP_SIZE: usize = 64;
pub const V10_HAM_GROUP_SIZE: usize = 256;
pub const V10_TILE4_GROUP_SIZE: usize = 256;
pub const V10_GSCALE_SHIFT: u32 = 17;
pub const V10_G_MAX: u16 = 32_767;
pub const V10_ZERO_INDEX: u8 = 240;
pub const V10_FLAG_TRAINED: u32 = 1;
pub const V10_FLAG_TOKENIZER_EMBEDDED: u32 = 2;
/// The file appends the Phase 3 / P3-C Multi-Token Prediction heads trailer to the body.
pub const V10_FLAG_MTP: u32 = 1 << 2;
/// The file appends the Phase 3 / P3-B two-stage `256`-cell `E8/2I` CSR readout trailer to the body.
pub const V10_FLAG_CSR_READOUT: u32 = 1 << 3;
/// The file appends the Stage 3C Product-Key `2I × 2I` pure-integer router trailer to the body.
pub const V10_FLAG_MOE_2I2I: u32 = 1 << 4;
/// The file appends the Pillar 3 `--s3-primary` trailer (after Stage 3B if present) to the body.
pub const V10_FLAG_S3_PRIMARY: u32 = 1 << 5;
/// The file appends the Stage 3B temporal `R4-on-R4` header & `w_up_inj_q10` trailer to the body.
pub const V10_FLAG_STAGE3B: u32 = 1 << 6;
/// The file records its `mem_mode` in flags bits 8..=15. Files from before this bit have it clear: the mode is then
/// unknown and the caller must give it (`UorlV10Model::resolve_mem_mode`). Readers from before it reject the file.
pub const V10_FLAG_MEM_MODE: u32 = 1 << 7;
pub const V10_MEM_MODE_SHIFT: u32 = 8;
pub const V10_MEM_MODE_MASK: u32 = 0xFF << V10_MEM_MODE_SHIFT;
/// The highest `mem_mode` this build knows.
pub const V10_MEM_MODE_MAX: u8 = 10;
/// The file omits `ro_proj` and feeds final `rms_norm + encode_int4` directly into `vocab_rows` (`ro_dim == d_model`).
pub const V10_FLAG_DIRECT_READOUT: u32 = 1 << 16;
/// The file appends the Mechanism 11 / Tier-A Engram prime-modulus N-gram trailer after `[MTP]`.
pub const V10_FLAG_ENGRAM: u32 = 1 << 17;
/// The file appends the Stage 3A spatial `φ`-scale early-exit trailer at the very end of `body`.
pub const V10_FLAG_STAGE3A: u32 = 1 << 18;
/// The file appends the Pillar 3 Non-Abelian Wigner-D (`D¹+D²` on `2I`) trailer after `[STAGE3A]`.
pub use crate::wigner_d::V10_FLAG_WIGNER_D;
/// The file appends the Stage 3B `Cl(0,6)` 64-frame Upper-R4 selector (`1,024 B`) after `[WIGNER_D]`.
pub const V10_FLAG_STAGE3B_CL06: u32 = 1 << 20;
/// Seed of the 32-token parity probe for v10 files (spec §7).
pub const V10_PARITY_SEED: u64 = 0x554F_524C_000A_0000;
pub const V10_WEIGHT_CODE_NAME: &str = "e8-2level-sharehalf-g64";
pub const V10_WEIGHT_CODE_HAM2_NAME: &str = "hopf2i-ham2-l21-g256";
pub const V10_WEIGHT_CODE_TILE4_NAME: &str = "uor-addr-tile4-b4-g256";

/// `align4096(x) = (x + 4095) & !4095`: an aligned `x` maps to itself.
pub const fn align4096(x: u64) -> u64 {
    (x + 4095) & !4095
}

// ---------------------------------------------------------------------------------------------
// E8 roots, doubled to integers (spec §5.1)
// ---------------------------------------------------------------------------------------------

const fn build_e8_roots_2x() -> [[i8; 8]; 241] {
    let mut t = [[0i8; 8]; 241];
    // Type A: pairs (i, j), i < j, in lexicographic order; idx = 4*pair + s.
    let mut pair = 0usize;
    let mut i = 0usize;
    while i < 8 {
        let mut j = i + 1;
        while j < 8 {
            let mut s = 0usize;
            while s < 4 {
                let idx = 4 * pair + s;
                t[idx][i] = if s & 2 != 0 { -2 } else { 2 };
                t[idx][j] = if s & 1 != 0 { -2 } else { 2 };
                s += 1;
            }
            pair += 1;
            j += 1;
        }
        i += 1;
    }
    // Type B: m = idx - 112; coordinate k < 7 negative if bit k set; coordinate 7 negative on
    // odd popcount (an even number of minus signs overall).
    let mut m = 0usize;
    while m < 128 {
        let idx = 112 + m;
        let mut k = 0usize;
        while k < 7 {
            t[idx][k] = if (m >> k) & 1 == 1 { -1 } else { 1 };
            k += 1;
        }
        t[idx][7] = if (m as u32).count_ones() % 2 == 1 {
            -1
        } else {
            1
        };
        m += 1;
    }
    // Index 240 stays all zero (the sentinel).
    t
}

/// `R[i] = 2·root_i` for i in 0..240, and `R[240] = 0`.
pub static E8_ROOTS_2X: [[i8; 8]; 241] = build_e8_roots_2x();

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    Up,
    Down,
}

/// Why one group breaks the canonical form of spec §4.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonicalFault {
    IndexOutOfRange { block: u8, value: u8 },
    QOutOfRange { block: u8, value: u8 },
    NonCanonicalZeroBlock { block: u8 },
    GTooLarge { g: u16 },
    GPositiveAllZero,
    GZeroWithNonzeroBlock { block: u8 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum V10Error {
    Truncated {
        need: u64,
        have: u64,
    },
    Header(String),
    WrongVersion(u32),
    BadExtField {
        field: &'static str,
        value: u64,
    },
    UnsupportedShape {
        what: &'static str,
        value: u64,
    },
    OffsetMismatch {
        what: &'static str,
        expected: u64,
        found: u64,
    },
    NonzeroPadding {
        offset: u64,
    },
    TrailingBytes {
        expected_len: u64,
        found_len: u64,
    },
    Body(String),
    NonCanonical {
        block: usize,
        expert: usize,
        matrix: Matrix,
        group: usize,
        fault: CanonicalFault,
    },
    Manifest(String),
    ManifestMismatch {
        field: &'static str,
    },
    TokenizerShaMismatch,
    /// Writer only: a matrix or plane does not have the size the header implies.
    ShapeMismatch(String),
    /// The file does not record its `mem_mode` and none was given.
    MemModeUnknown,
    /// The `mem_mode` given by the caller is not the one the file records.
    MemModeConflict {
        recorded: u8,
        requested: u8,
    },
}

impl fmt::Display for V10Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UORL v10: {self:?}")
    }
}

impl std::error::Error for V10Error {}

// ---------------------------------------------------------------------------------------------
// One E8-coded matrix
// ---------------------------------------------------------------------------------------------

/// One routed-expert matrix in the v10 group format. Group `n = row * (cols/64) + g`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct E8ExpertMatrix {
    pub rows: usize,
    pub cols: usize,
    /// 16 bytes per group: `idx1[0..8]`, then `idx2[0..8]`.
    pub idx: Vec<u8>,
    /// 4 bytes per group: byte `k>>1` holds `q1[k]`, low nibble for even `k`.
    pub q: Vec<u8>,
    /// One group scale `G` per group.
    pub g: Vec<u16>,
}

impl E8ExpertMatrix {
    /// The canonical all-zero matrix (every group `G = 0`, every block zero).
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let n = rows * (cols / V10_GROUP_SIZE);
        Self {
            rows,
            cols,
            idx: vec![V10_ZERO_INDEX; 16 * n],
            q: vec![0; 4 * n],
            g: vec![0; n],
        }
    }

    pub fn groups_per_row(&self) -> usize {
        self.cols / V10_GROUP_SIZE
    }

    pub fn num_groups(&self) -> usize {
        self.rows * self.groups_per_row()
    }

    #[inline]
    pub fn q1(&self, group: usize, k: usize) -> u8 {
        let byte = self.q[4 * group + (k >> 1)];
        if k & 1 == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        }
    }

    pub fn check_group(&self, group: usize) -> Result<(), CanonicalFault> {
        let idx = &self.idx[16 * group..16 * group + 16];
        for (pos, &v) in idx.iter().enumerate() {
            if v > V10_ZERO_INDEX {
                return Err(CanonicalFault::IndexOutOfRange {
                    block: (pos & 7) as u8,
                    value: v,
                });
            }
        }
        let g = self.g[group];
        if g > V10_G_MAX {
            return Err(CanonicalFault::GTooLarge { g });
        }
        let mut first_nonzero: Option<u8> = None;
        for k in 0..8 {
            let q1 = self.q1(group, k);
            let (i1, i2) = (idx[k], idx[8 + k]);
            let zero = q1 == 0 || i1 == V10_ZERO_INDEX;
            if zero {
                if q1 != 0 || i1 != V10_ZERO_INDEX || i2 != V10_ZERO_INDEX {
                    return Err(CanonicalFault::NonCanonicalZeroBlock { block: k as u8 });
                }
            } else if first_nonzero.is_none() {
                first_nonzero = Some(k as u8);
            }
        }
        match (g, first_nonzero) {
            (0, Some(block)) => Err(CanonicalFault::GZeroWithNonzeroBlock { block }),
            (g, None) if g > 0 => Err(CanonicalFault::GPositiveAllZero),
            _ => Ok(()),
        }
    }

    /// Checks every group; returns the first faulty group's index.
    pub fn validate_canonical(&self) -> Result<(), (usize, CanonicalFault)> {
        for n in 0..self.num_groups() {
            self.check_group(n).map_err(|f| (n, f))?;
        }
        Ok(())
    }

    /// `W̃ = q1·(2·R[idx1] + R[idx2])` for the 64 columns of one group, each in [−90, 90].
    pub fn w_tilde_group(&self, group: usize) -> [i8; 64] {
        let mut out = [0i8; 64];
        let idx = &self.idx[16 * group..16 * group + 16];
        for k in 0..8 {
            let q1 = self.q1(group, k) as i32;
            let r1 = &E8_ROOTS_2X[idx[k] as usize];
            let r2 = &E8_ROOTS_2X[idx[8 + k] as usize];
            for j in 0..8 {
                out[8 * k + j] = (q1 * (2 * r1[j] as i32 + r2[j] as i32)) as i8;
            }
        }
        out
    }

    fn check_shape(&self, rows: usize, cols: usize, what: &str) -> Result<(), V10Error> {
        let n = rows * (cols / V10_GROUP_SIZE);
        if self.rows != rows
            || self.cols != cols
            || self.idx.len() != 16 * n
            || self.q.len() != 4 * n
            || self.g.len() != n
        {
            return Err(V10Error::ShapeMismatch(format!(
                "{what}: expected {rows}x{cols} ({n} groups), found {}x{} with planes {}/{}/{}",
                self.rows,
                self.cols,
                self.idx.len(),
                self.q.len(),
                self.g.len()
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// One Stage 2B Hopf2I Ham2 (2.0625 bpw) matrix
// ---------------------------------------------------------------------------------------------

/// One routed-expert matrix in the Stage 2B orthogonal Hamilton `2I` (`ℤ[φ]`) format (`Ham2L21`,
/// `4×64 = 256` weights per group, `66` bytes/group = `2.0625 bpw`).
/// Group `n = (row >> 2) * (cols >> 6) + (col >> 6)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hopf2IHam2ExpertMatrix {
    pub rows: usize,
    pub cols: usize,
    /// `48` bytes per group: `[idx0_1[0..16], idx0_2[0..16], idx1_1[0..16]]`.
    pub idx: Vec<u8>,
    /// `16` bytes per group: `q[b] = (q0[b] & 0x0F) | ((q1[b] & 0x07) << 4)`, bit 7 == `0`.
    pub q: Vec<u8>,
    /// `1` group scale `G ∈ 0..=32767` per group (`g_u16`).
    pub g: Vec<u16>,
}

impl Hopf2IHam2ExpertMatrix {
    /// The canonical all-zero matrix (`G = 0`, every block zero sentinel `240`).
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let n = (rows / 4) * (cols / 64);
        Self {
            rows,
            cols,
            idx: vec![HOPF2I_HAM_ZERO_SENTINEL; 48 * n],
            q: vec![0; 16 * n],
            g: vec![0; n],
        }
    }

    #[inline]
    pub fn groups_per_row(&self) -> usize {
        self.cols / 64
    }

    #[inline]
    pub fn num_groups(&self) -> usize {
        (self.rows / 4) * self.groups_per_row()
    }

    #[inline]
    pub fn q0(&self, group: usize, b: usize) -> u8 {
        self.q[16 * group + b] & 0x0F
    }

    #[inline]
    pub fn q1(&self, group: usize, b: usize) -> u8 {
        (self.q[16 * group + b] >> 4) & 0x07
    }

    pub fn check_group(&self, group: usize) -> Result<(), CanonicalFault> {
        let idx = &self.idx[48 * group..48 * group + 48];
        for (pos, &v) in idx.iter().enumerate() {
            if (v as usize) >= HOPF_2I_COUNT && v != HOPF2I_HAM_ZERO_SENTINEL {
                return Err(CanonicalFault::IndexOutOfRange {
                    block: (pos & 15) as u8,
                    value: v,
                });
            }
        }
        let q_slice = &self.q[16 * group..16 * group + 16];
        for (b, &qv) in q_slice.iter().enumerate() {
            if (qv >> 4) > 7 {
                return Err(CanonicalFault::QOutOfRange {
                    block: b as u8,
                    value: qv,
                });
            }
        }
        let g = self.g[group];
        if g > V10_G_MAX {
            return Err(CanonicalFault::GTooLarge { g });
        }

        let mut first_nonzero: Option<u8> = None;
        for b in 0..HOPF2I_HAM_GROUP_BLOCKS {
            let q0 = self.q0(group, b);
            let q1 = self.q1(group, b);
            let i0_1 = idx[b];
            let i0_2 = idx[16 + b];
            let i1_1 = idx[32 + b];

            let zero0 = q0 == 0 || i0_1 == HOPF2I_HAM_ZERO_SENTINEL;
            if zero0 {
                if q0 != 0 || i0_1 != HOPF2I_HAM_ZERO_SENTINEL || i0_2 != HOPF2I_HAM_ZERO_SENTINEL {
                    return Err(CanonicalFault::NonCanonicalZeroBlock { block: b as u8 });
                }
            } else if first_nonzero.is_none() {
                first_nonzero = Some(b as u8);
            }

            let zero1 = q1 == 0 || i1_1 == HOPF2I_HAM_ZERO_SENTINEL;
            if zero1 {
                if q1 != 0 || i1_1 != HOPF2I_HAM_ZERO_SENTINEL {
                    return Err(CanonicalFault::NonCanonicalZeroBlock { block: b as u8 });
                }
            } else if first_nonzero.is_none() {
                first_nonzero = Some(b as u8);
            }
        }

        match (g, first_nonzero) {
            (0, Some(block)) => Err(CanonicalFault::GZeroWithNonzeroBlock { block }),
            (g, None) if g > 0 => Err(CanonicalFault::GPositiveAllZero),
            _ => Ok(()),
        }
    }

    /// Checks every group; returns the first faulty group's index.
    pub fn validate_canonical(&self) -> Result<(), (usize, CanonicalFault)> {
        for n in 0..self.num_groups() {
            self.check_group(n).map_err(|f| (n, f))?;
        }
        Ok(())
    }

    pub fn check_shape(&self, rows: usize, cols: usize, what: &str) -> Result<(), V10Error> {
        if rows % 4 != 0 || cols % 64 != 0 {
            return Err(V10Error::ShapeMismatch(format!(
                "{what}: Ham2 requires rows % 4 == 0 and cols % 64 == 0, got {rows}x{cols}"
            )));
        }
        let n = (rows / 4) * (cols / 64);
        if self.rows != rows
            || self.cols != cols
            || self.idx.len() != 48 * n
            || self.q.len() != 16 * n
            || self.g.len() != n
        {
            return Err(V10Error::ShapeMismatch(format!(
                "{what}: expected {rows}x{cols} ({n} groups), found {}x{} with planes {}/{}/{}",
                self.rows,
                self.cols,
                self.idx.len(),
                self.q.len(),
                self.g.len()
            )));
        }
        Ok(())
    }

    /// Extracts one group into `Hopf2IHamGroup`.
    pub fn to_ham_group(&self, group: usize) -> Hopf2IHamGroup {
        let idx = &self.idx[48 * group..48 * group + 48];
        let mut idx0_1 = [HOPF2I_HAM_ZERO_SENTINEL; HOPF2I_HAM_GROUP_BLOCKS];
        let mut idx0_2 = [HOPF2I_HAM_ZERO_SENTINEL; HOPF2I_HAM_GROUP_BLOCKS];
        let mut idx1_1 = [HOPF2I_HAM_ZERO_SENTINEL; HOPF2I_HAM_GROUP_BLOCKS];
        let mut q0 = [0u8; HOPF2I_HAM_GROUP_BLOCKS];
        let mut q1 = [0u8; HOPF2I_HAM_GROUP_BLOCKS];
        idx0_1.copy_from_slice(&idx[0..16]);
        idx0_2.copy_from_slice(&idx[16..32]);
        idx1_1.copy_from_slice(&idx[32..48]);
        for b in 0..HOPF2I_HAM_GROUP_BLOCKS {
            q0[b] = self.q0(group, b);
            q1[b] = self.q1(group, b);
        }
        Hopf2IHamGroup {
            idx0_1,
            idx0_2,
            q0,
            idx1_1,
            q1,
            g_u16: self.g[group],
        }
    }

    /// Packs a `Hopf2IHamMatrix` (`Ham2L21`) into `Hopf2IHam2ExpertMatrix`.
    pub fn from_ham_matrix(m: &Hopf2IHamMatrix) -> Result<Self, V10Error> {
        if m.mode != Hopf2IHamMode::Ham2L21 {
            return Err(V10Error::ShapeMismatch(format!(
                "expected Ham2L21 matrix for V10_WEIGHT_CODE_HOPF2I_HAM2, got {:?}",
                m.mode
            )));
        }
        let n = m.groups.len();
        let mut idx = vec![HOPF2I_HAM_ZERO_SENTINEL; 48 * n];
        let mut q = vec![0u8; 16 * n];
        let mut g = vec![0u16; n];
        for (gi, grp) in m.groups.iter().enumerate() {
            idx[48 * gi..48 * gi + 16].copy_from_slice(&grp.idx0_1);
            idx[48 * gi + 16..48 * gi + 32].copy_from_slice(&grp.idx0_2);
            idx[48 * gi + 32..48 * gi + 48].copy_from_slice(&grp.idx1_1);
            for b in 0..HOPF2I_HAM_GROUP_BLOCKS {
                q[16 * gi + b] = (grp.q0[b] & 0x0F) | ((grp.q1[b] & 0x07) << 4);
            }
            g[gi] = grp.g_u16;
        }
        Ok(Self {
            rows: m.rows,
            cols: m.cols,
            idx,
            q,
            g,
        })
    }

    /// Converts back to `Hopf2IHamMatrix` (`Ham2L21`) for `--resume` and cross-checks.
    pub fn to_ham_matrix(&self, fibre_mode: Hopf2IFibreMode) -> Hopf2IHamMatrix {
        let groups = (0..self.num_groups())
            .map(|gi| self.to_ham_group(gi))
            .collect();
        Hopf2IHamMatrix {
            rows: self.rows,
            cols: self.cols,
            mode: Hopf2IHamMode::Ham2L21,
            fibre_mode,
            groups,
        }
    }

    /// Exact `ℤ[φ]` `i8` expansion `(w8_a, w8_b)` for one `4×64` group (`|w8_a| <= 118, |w8_b| <= 59`).
    pub fn expand_group_i8_zphi(&self, group: usize, cb: &Hopf2ICodebook) -> ([i8; 256], [i8; 256]) {
        let grp = self.to_ham_group(group);
        let (w8_a, w8_b, _) = hopf2i_ham_expand_i8_zphi(cb, &grp, Hopf2IHamMode::Ham2L21);
        (w8_a, w8_b)
    }

    /// Dequantized `f32` `4×64` group weights for `--resume` shadow reconstruction.
    pub fn dequant_f32_planes(&self, group: usize, cb: &Hopf2ICodebook) -> [f32; 256] {
        let grp = self.to_ham_group(group);
        let (_, _, deq) = hopf2i_ham_expand_i8_zphi(cb, &grp, Hopf2IHamMode::Ham2L21);
        deq
    }
}

// ---------------------------------------------------------------------------------------------
// One Stage 3C UOR-ADDR 4x4 B_4 (1.125 bpw) matrix + codebook trailer
// ---------------------------------------------------------------------------------------------

/// One routed-expert matrix in Stage 3C `4×4 B_4` (`384`-sym, `1.125 bpw`) format:
/// `4×64 = 256` weights (`16` slots) per group, `36` bytes/group (`32B` idx + `2B` q_hi + `2B` g_u16).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UorAddrTile4ExpertMatrix {
    pub rows: usize,
    pub cols: usize,
    /// `32` bytes per group: `16 × u16 LE` holding `tid[0..5) | perm_id[5..10) | sign_mask[10..14) | q_lo[14..16)`.
    pub idx: Vec<u8>,
    /// `2` bytes per group (`u16 LE` bitmask): bit `s` = `(q_tile >> 2) & 1` for slot `s ∈ 0..16`.
    pub q: Vec<u8>,
    /// `1` group scale `g_u16 ∈ 0..=32767` per group.
    pub g: Vec<u16>,
}

impl UorAddrTile4ExpertMatrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let n = (rows / 4) * (cols / 64);
        Self {
            rows,
            cols,
            idx: vec![0u8; 32 * n],
            q: vec![0u8; 2 * n],
            g: vec![0u16; n],
        }
    }

    pub fn groups_per_row(&self) -> usize {
        self.cols / 64
    }

    pub fn num_groups(&self) -> usize {
        (self.rows / 4) * self.groups_per_row()
    }

    #[inline]
    pub fn slot_u32(&self, group: usize, s: usize) -> u32 {
        let io = 32 * group + 2 * s;
        let lo = u16::from_le_bytes([self.idx[io], self.idx[io + 1]]) as u32;
        let qmask = u16::from_le_bytes([self.q[2 * group], self.q[2 * group + 1]]);
        let q_hi = ((qmask >> s) & 1) as u32;
        lo | (q_hi << 16)
    }

    #[inline]
    pub fn unpack_slot(&self, group: usize, s: usize) -> (u8, u8, u8, u8) {
        unpack_slot_4x4(self.slot_u32(group, s))
    }

    pub fn check_group(&self, group: usize, k_tiles: usize) -> Result<(), CanonicalFault> {
        let g = self.g[group];
        if g > V10_G_MAX {
            return Err(CanonicalFault::GTooLarge { g });
        }
        let mut first_nz: Option<u8> = None;
        for s in 0..16 {
            let (tid, perm_id, sign_mask, q_tile) = self.unpack_slot(group, s);
            if (tid as usize) >= k_tiles {
                return Err(CanonicalFault::IndexOutOfRange {
                    block: s as u8,
                    value: tid,
                });
            }
            if (perm_id as usize) >= B4_PERM_COUNT {
                return Err(CanonicalFault::IndexOutOfRange {
                    block: s as u8,
                    value: perm_id,
                });
            }
            if q_tile == 0 {
                if tid != 0 || perm_id != 0 || sign_mask != 0 {
                    return Err(CanonicalFault::NonCanonicalZeroBlock { block: s as u8 });
                }
            } else if first_nz.is_none() {
                first_nz = Some(s as u8);
            }
        }
        match (g, first_nz) {
            (0, Some(block)) => Err(CanonicalFault::GZeroWithNonzeroBlock { block }),
            (g, None) if g > 0 => Err(CanonicalFault::GPositiveAllZero),
            _ => Ok(()),
        }
    }

    pub fn validate_canonical(&self, k_tiles: usize) -> Result<(), (usize, CanonicalFault)> {
        for n in 0..self.num_groups() {
            self.check_group(n, k_tiles).map_err(|f| (n, f))?;
        }
        Ok(())
    }

    pub fn check_shape(&self, rows: usize, cols: usize, what: &str) -> Result<(), V10Error> {
        if rows % 4 != 0 || cols % 64 != 0 {
            return Err(V10Error::ShapeMismatch(format!(
                "{what}: Tile4 requires rows % 4 == 0 and cols % 64 == 0, got {rows}x{cols}"
            )));
        }
        let n = (rows / 4) * (cols / 64);
        if self.rows != rows
            || self.cols != cols
            || self.idx.len() != 32 * n
            || self.q.len() != 2 * n
            || self.g.len() != n
        {
            return Err(V10Error::ShapeMismatch(format!(
                "{what}: expected {rows}x{cols} ({n} groups), found {}x{} with planes {}/{}/{}",
                self.rows,
                self.cols,
                self.idx.len(),
                self.q.len(),
                self.g.len()
            )));
        }
        Ok(())
    }

    pub fn from_tile4_matrix(mat: &UorAddrTile4Matrix, k_tiles: usize) -> Result<Self, V10Error> {
        if k_tiles == 0 || k_tiles > DEFAULT_TILE4_CODEBOOK_K {
            return Err(V10Error::BadExtField {
                field: "k_tiles",
                value: k_tiles as u64,
            });
        }
        if mat.rows % 4 != 0 || mat.cols % 64 != 0 {
            return Err(V10Error::ShapeMismatch(format!(
                "Tile4 requires rows % 4 == 0 and cols % 64 == 0, got {}x{}",
                mat.rows, mat.cols
            )));
        }
        let n = mat.tiles_y * mat.ngr;
        let mut idx = vec![0u8; 32 * n];
        let mut q = vec![0u8; 2 * n];
        let mut g = vec![0u16; n];
        for ty in 0..mat.tiles_y {
            for kc in 0..mat.ngr {
                let gi = ty * mat.ngr + kc;
                let mut qmask = 0u16;
                for s in 0..16 {
                    let slot = ty * mat.tiles_x + (kc << 4) + s;
                    let raw = mat.packed_slots[slot];
                    let (tid, perm_id, sign_mask, q_tile) = unpack_slot_4x4(raw);
                    if (tid as usize) >= k_tiles || (perm_id as usize) >= B4_PERM_COUNT {
                        return Err(V10Error::NonCanonical {
                            block: 0,
                            expert: 0,
                            matrix: Matrix::Up,
                            group: gi,
                            fault: CanonicalFault::IndexOutOfRange {
                                block: s as u8,
                                value: if (tid as usize) >= k_tiles { tid } else { perm_id },
                            },
                        });
                    }
                    let lo = (raw & 0xFFFF) as u16;
                    let io = 32 * gi + 2 * s;
                    idx[io..io + 2].copy_from_slice(&lo.to_le_bytes());
                    if (q_tile >> 2) & 1 != 0 {
                        qmask |= 1u16 << s;
                    }
                    let _ = sign_mask;
                }
                q[2 * gi..2 * gi + 2].copy_from_slice(&qmask.to_le_bytes());
                g[gi] = mat.g_plane[gi];
            }
        }
        Ok(Self {
            rows: mat.rows,
            cols: mat.cols,
            idx,
            q,
            g,
        })
    }

    pub fn to_tile4_matrix(&self) -> UorAddrTile4Matrix {
        let tiles_y = self.rows / 4;
        let tiles_x = self.cols / 4;
        let ngr = self.cols / 64;
        let mut packed_slots = vec![0u32; tiles_y * tiles_x];
        let mut g_plane = vec![0u16; tiles_y * ngr];
        for ty in 0..tiles_y {
            for kc in 0..ngr {
                let gi = ty * ngr + kc;
                g_plane[gi] = self.g[gi];
                for s in 0..16 {
                    let (tid, perm_id, sign_mask, q_tile) = self.unpack_slot(gi, s);
                    let slot = ty * tiles_x + (kc << 4) + s;
                    packed_slots[slot] = pack_slot_4x4(tid, perm_id, sign_mask, q_tile);
                }
            }
        }
        UorAddrTile4Matrix {
            rows: self.rows,
            cols: self.cols,
            tiles_y,
            tiles_x,
            ngr,
            packed_slots,
            g_plane,
        }
    }
}

/// Per-block `4×4 B_4` `INT8` canonical codebooks trailer (`weight_code = 4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UorAddrTile4Codebooks {
    pub version: u32,
    pub k_tiles: u32,
    pub up_cb_i8: Vec<Vec<[i8; TILE4_ELEMS]>>,
    pub down_cb_i8: Vec<Vec<[i8; TILE4_ELEMS]>>,
}

impl UorAddrTile4Codebooks {
    pub const fn trailer_bytes(num_blocks: usize, k_tiles: usize) -> u64 {
        12u64 + (num_blocks as u64) * 2u64 * (k_tiles as u64) * (TILE4_ELEMS as u64)
    }

    pub fn validate(&self, num_blocks: usize) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!("tile4_codebooks unsupported version {}", self.version));
        }
        let kt = self.k_tiles as usize;
        if kt == 0 || kt > DEFAULT_TILE4_CODEBOOK_K {
            return Err(format!("tile4_codebooks k_tiles={kt} must be in 1..={DEFAULT_TILE4_CODEBOOK_K}"));
        }
        if self.up_cb_i8.len() != num_blocks || self.down_cb_i8.len() != num_blocks {
            return Err(format!(
                "tile4_codebooks block count ({}/{}) != {num_blocks}",
                self.up_cb_i8.len(),
                self.down_cb_i8.len()
            ));
        }
        for b in 0..num_blocks {
            if self.up_cb_i8[b].len() != kt || self.down_cb_i8[b].len() != kt {
                return Err(format!("tile4_codebooks block {b}: tile count != {kt}"));
            }
            for t in self.up_cb_i8[b].iter().chain(self.down_cb_i8[b].iter()) {
                if t.iter().any(|&v| v == i8::MIN) {
                    return Err(format!("tile4_codebooks block {b}: -128 forbidden in i8 codebook"));
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Extension header and layout (spec §2, §3, §4.2)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UorlV10Ext {
    pub ext_bytes: u32,
    pub weight_code: u32,
    pub group_size: u32,
    pub gscale_shift: u32,
    pub flags: u32,
    pub val_nll_x10000: u32,
    pub manifest_bytes: u32,
    pub tokenizer_bytes: u32,
    pub body_offset: u64,
    pub body_bytes: u64,
    pub expert_offset: u64,
    pub expert_bytes: u64,
}

impl UorlV10Ext {
    pub fn to_bytes(&self) -> [u8; V10_EXT_BYTES] {
        let mut b = [0u8; V10_EXT_BYTES];
        let words = [
            self.ext_bytes,
            self.weight_code,
            self.group_size,
            self.gscale_shift,
            self.flags,
            self.val_nll_x10000,
            self.manifest_bytes,
            self.tokenizer_bytes,
        ];
        for (i, w) in words.iter().enumerate() {
            b[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        let longs = [
            self.body_offset,
            self.body_bytes,
            self.expert_offset,
            self.expert_bytes,
        ];
        for (i, l) in longs.iter().enumerate() {
            b[32 + 8 * i..40 + 8 * i].copy_from_slice(&l.to_le_bytes());
        }
        b
    }

    pub fn from_bytes(b: &[u8; V10_EXT_BYTES]) -> Self {
        let w = |i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        let l = |i: usize| u64::from_le_bytes(b[32 + 8 * i..40 + 8 * i].try_into().unwrap());
        Self {
            ext_bytes: w(0),
            weight_code: w(1),
            group_size: w(2),
            gscale_shift: w(3),
            flags: w(4),
            val_nll_x10000: w(5),
            manifest_bytes: w(6),
            tokenizer_bytes: w(7),
            body_offset: l(0),
            body_bytes: l(1),
            expert_offset: l(2),
            expert_bytes: l(3),
        }
    }
}

/// Where everything sits in a v10 file. All offsets are from the file start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V10Layout {
    pub body_offset: u64,
    pub body_bytes: u64,
    pub expert_offset: u64,
    pub i_offset: u64,
    pub i_bytes: u64,
    pub q_offset: u64,
    pub q_bytes: u64,
    pub g_offset: u64,
    pub g_bytes: u64,
    pub expert_bytes: u64,
    pub file_bytes: u64,
}

pub fn v10_layout(
    manifest_bytes: u64,
    tokenizer_bytes: u64,
    body_bytes: u64,
    total_groups: u64,
) -> V10Layout {
    v10_layout_for(
        V10_WEIGHT_CODE_E8,
        manifest_bytes,
        tokenizer_bytes,
        body_bytes,
        total_groups,
    )
}

pub fn v10_layout_for(
    weight_code: u32,
    manifest_bytes: u64,
    tokenizer_bytes: u64,
    body_bytes: u64,
    total_groups: u64,
) -> V10Layout {
    let (i_per, q_per) = match weight_code {
        V10_WEIGHT_CODE_UOR_ADDR_TILE4 => (32u64, 2u64),
        V10_WEIGHT_CODE_HOPF2I_HAM2 => (48u64, 16u64),
        _ => (16u64, 4u64),
    };
    let body_offset = align4096(V10_MANIFEST_OFFSET as u64 + manifest_bytes + tokenizer_bytes);
    let expert_offset = align4096(body_offset + body_bytes);
    let i_offset = expert_offset;
    let i_bytes = i_per * total_groups;
    let q_offset = align4096(i_offset + i_bytes);
    let q_bytes = q_per * total_groups;
    let g_offset = align4096(q_offset + q_bytes);
    let g_bytes = 2 * total_groups;
    V10Layout {
        body_offset,
        body_bytes,
        expert_offset,
        i_offset,
        i_bytes,
        q_offset,
        q_bytes,
        g_offset,
        g_bytes,
        expert_bytes: g_offset + g_bytes - expert_offset,
        file_bytes: g_offset + g_bytes,
    }
}

/// Groups in all routed-expert matrices for E8 (`nb · ne · (inter·d/64 + d·inter/64)`).
pub fn v10_total_groups(h: &UorlV2Header) -> Option<u64> {
    v10_total_groups_for(h, V10_WEIGHT_CODE_E8)
}

/// Groups in all routed-expert matrices for `weight_code` (`64` weights/group for E8, `256` for Ham2 / Tile4).
/// `None` when the count does not fit in `u64` (only a hostile header can do that).
pub fn v10_total_groups_for(h: &UorlV2Header, weight_code: u32) -> Option<u64> {
    let (nb, ne, d, inter) = (
        h.num_blocks as u64,
        h.num_experts as u64,
        h.d_model as u64,
        h.expert_inter as u64,
    );
    let group_weights = match weight_code {
        V10_WEIGHT_CODE_HOPF2I_HAM2 | V10_WEIGHT_CODE_UOR_ADDR_TILE4 => V10_TILE4_GROUP_SIZE as u64,
        _ => V10_GROUP_SIZE as u64,
    };
    (inter.checked_mul(d)? / group_weights)
        .checked_mul(2)?
        .checked_mul(ne)?
        .checked_mul(nb)
}

fn check_shape_header(h: &UorlV2Header) -> Result<(), V10Error> {
    let g = V10_GROUP_SIZE as u32;
    for (what, v) in [
        ("num_blocks", h.num_blocks),
        ("num_experts", h.num_experts),
        ("d_model", h.d_model),
        ("expert_inter", h.expert_inter),
    ] {
        if v == 0 {
            return Err(V10Error::UnsupportedShape { what, value: 0 });
        }
    }
    if h.d_model % g != 0 {
        return Err(V10Error::UnsupportedShape {
            what: "d_model % 64",
            value: h.d_model as u64,
        });
    }
    if h.expert_inter % g != 0 {
        return Err(V10Error::UnsupportedShape {
            what: "expert_inter % 64",
            value: h.expert_inter as u64,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Manifest (spec §6)
// ---------------------------------------------------------------------------------------------

/// The provenance manifest. Its JSON form is canonical: fixed key order, no whitespace, integers
/// bare, `val_nll`/`val_bpb` with exactly 4 decimals, strings without escapes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V10Manifest {
    pub trained: bool,
    pub steps: u32,
    pub val_nll_x10000: u32,
    pub val_bpb_x10000: u32,
    pub trainer_commit: String,
    pub run: String,
    pub data: String,
    pub tokenizer_sha256: String,
    pub created_utc: String,
}

fn fmt_fixed4(x: u32) -> String {
    format!("{}.{:04}", x / 10_000, x % 10_000)
}

fn check_plain_string(field: &str, s: &str) -> Result<(), V10Error> {
    if s.bytes().any(|c| c == b'"' || c == b'\\' || c < 0x20) {
        return Err(V10Error::Manifest(format!(
            "{field}: quotes, backslashes and control characters are not allowed"
        )));
    }
    Ok(())
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

impl V10Manifest {
    /// `round(val_bpb · 1000)`, halves rounding up: the v8 header's `val_bpb_x1000`.
    pub fn val_bpb_x1000(&self) -> u32 {
        ((self.val_bpb_x10000 as u64 + 5) / 10) as u32
    }

    pub fn to_json(&self) -> Result<String, V10Error> {
        self.to_json_for(V10_WEIGHT_CODE_E8)
    }

    pub fn to_json_for(&self, weight_code: u32) -> Result<String, V10Error> {
        let (wc_name, wc_bpw) = match weight_code {
            V10_WEIGHT_CODE_E8 => (V10_WEIGHT_CODE_NAME, "2.75"),
            V10_WEIGHT_CODE_HOPF2I_HAM2 => (V10_WEIGHT_CODE_HAM2_NAME, "2.0625"),
            V10_WEIGHT_CODE_UOR_ADDR_TILE4 => (V10_WEIGHT_CODE_TILE4_NAME, "1.125"),
            _ => {
                return Err(V10Error::BadExtField {
                    field: "weight_code",
                    value: weight_code as u64,
                })
            }
        };
        for (f, s) in [
            ("trainer_commit", &self.trainer_commit),
            ("run", &self.run),
            ("data", &self.data),
            ("tokenizer_sha256", &self.tokenizer_sha256),
            ("created_utc", &self.created_utc),
        ] {
            check_plain_string(f, s)?;
        }
        Ok(format!(
            concat!(
                "{{\"format\":\"uorl\",\"version\":10,\"trained\":{},\"steps\":{},",
                "\"val_nll\":{},\"val_bpb\":{},\"weight_code\":\"{}\",\"expert_bpw\":{},",
                "\"other_tensors\":\"uorl-v8-hopf-lut\",\"trainer\":\"uor-r4-cuda-train\",",
                "\"trainer_commit\":\"{}\",\"run\":\"{}\",\"data\":\"{}\",",
                "\"tokenizer_sha256\":\"{}\",\"created_utc\":\"{}\"}}"
            ),
            self.trained,
            self.steps,
            fmt_fixed4(self.val_nll_x10000),
            fmt_fixed4(self.val_bpb_x10000),
            wc_name,
            wc_bpw,
            self.trainer_commit,
            self.run,
            self.data,
            self.tokenizer_sha256,
            self.created_utc
        ))
    }

    /// Parses a manifest (E8 default) and requires it to be byte-identical to its own canonical form.
    pub fn parse(bytes: &[u8]) -> Result<Self, V10Error> {
        Self::parse_for(bytes, V10_WEIGHT_CODE_E8)
    }

    /// Parses a manifest for `weight_code` and requires it to be byte-identical to its canonical form.
    pub fn parse_for(bytes: &[u8], weight_code: u32) -> Result<Self, V10Error> {
        let bad = |m: String| V10Error::Manifest(m);
        let text = std::str::from_utf8(bytes).map_err(|_| bad("not UTF-8".into()))?;
        let fields = parse_flat_json(text).map_err(bad)?;
        let get = |k: &str| {
            fields
                .iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v)
                .ok_or_else(|| V10Error::Manifest(format!("missing key {k}")))
        };
        let string = |k: &str| match get(k)? {
            JVal::Str(s) => Ok(s.clone()),
            _ => Err(V10Error::Manifest(format!("{k} must be a string"))),
        };
        let number = |k: &str| match get(k)? {
            JVal::Num(s) => Ok(s.clone()),
            _ => Err(V10Error::Manifest(format!("{k} must be a number"))),
        };
        let trained = match get("trained")? {
            JVal::Bool(b) => *b,
            _ => return Err(bad("trained must be true or false".into())),
        };
        let steps: u32 = number("steps")?.parse().map_err(|_| bad("steps".into()))?;
        let val_nll_x10000 =
            parse_fixed4(&number("val_nll")?).ok_or_else(|| bad("val_nll".into()))?;
        let val_bpb_x10000 =
            parse_fixed4(&number("val_bpb")?).ok_or_else(|| bad("val_bpb".into()))?;
        let m = Self {
            trained,
            steps,
            val_nll_x10000,
            val_bpb_x10000,
            trainer_commit: string("trainer_commit")?,
            run: string("run")?,
            data: string("data")?,
            tokenizer_sha256: string("tokenizer_sha256")?,
            created_utc: string("created_utc")?,
        };
        if m.to_json_for(weight_code)?.as_bytes() != bytes {
            return Err(bad("not in canonical form (spec §6)".into()));
        }
        Ok(m)
    }
}

enum JVal {
    Str(String),
    Num(String),
    Bool(bool),
}

/// A flat JSON object of strings (no escapes), unsigned decimal numbers and booleans.
fn parse_flat_json(s: &str) -> Result<Vec<(String, JVal)>, String> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let expect = |i: &mut usize, c: u8| -> Result<(), String> {
        if *i < b.len() && b[*i] == c {
            *i += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at byte {}", c as char, *i))
        }
    };
    let mut out = Vec::new();
    expect(&mut i, b'{')?;
    loop {
        let key = parse_json_str(b, &mut i)?;
        expect(&mut i, b':')?;
        let val = if i < b.len() && b[i] == b'"' {
            JVal::Str(parse_json_str(b, &mut i)?)
        } else if b[i..].starts_with(b"true") {
            i += 4;
            JVal::Bool(true)
        } else if b[i..].starts_with(b"false") {
            i += 5;
            JVal::Bool(false)
        } else {
            let start = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if start == i {
                return Err(format!("bad value at byte {start}"));
            }
            JVal::Num(s[start..i].to_string())
        };
        out.push((key, val));
        if i < b.len() && b[i] == b',' {
            i += 1;
            continue;
        }
        expect(&mut i, b'}')?;
        break;
    }
    if i != b.len() {
        return Err(format!("trailing bytes after byte {i}"));
    }
    Ok(out)
}

fn parse_json_str(b: &[u8], i: &mut usize) -> Result<String, String> {
    if *i >= b.len() || b[*i] != b'"' {
        return Err(format!("expected a string at byte {}", *i));
    }
    *i += 1;
    let start = *i;
    while *i < b.len() && b[*i] != b'"' {
        if b[*i] == b'\\' || b[*i] < 0x20 {
            return Err(format!("escape or control character at byte {}", *i));
        }
        *i += 1;
    }
    if *i >= b.len() {
        return Err("unterminated string".into());
    }
    let s = std::str::from_utf8(&b[start..*i]).map_err(|_| "string not UTF-8".to_string())?;
    *i += 1;
    Ok(s.to_string())
}

/// `"D.DDDD"` (exactly 4 decimals) to `D·10000 + DDDD`.
fn parse_fixed4(s: &str) -> Option<u32> {
    let (int, frac) = s.split_once('.')?;
    if int.is_empty() || frac.len() != 4 || !frac.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let int: u32 = int.parse().ok()?;
    let frac: u32 = frac.parse().ok()?;
    int.checked_mul(10_000)?.checked_add(frac)
}

// ---------------------------------------------------------------------------------------------
// The model file
// ---------------------------------------------------------------------------------------------

/// A whole v10 file. `base` holds the header and every tensor except the routed experts: its
/// blocks' `experts_up`/`experts_down` are empty, so `base` must not be served on its own (the
/// v8 forward would fall back to its non-learned routing).
#[derive(Clone, Debug)]
pub struct UorlV10Model {
    pub base: UorlV2Model,
    pub manifest: V10Manifest,
    pub tokenizer: Option<Vec<u8>>,
    /// `[block][expert]`, each `expert_inter × d_model` (E8 `weight_code = 1`; empty when `ham2_up` is `Some`).
    pub e8_up: Vec<Vec<E8ExpertMatrix>>,
    /// `[block][expert]`, each `d_model × expert_inter` (E8 `weight_code = 1`; empty when `ham2_down` is `Some`).
    pub e8_down: Vec<Vec<E8ExpertMatrix>>,
    /// `[block][expert]`, each `expert_inter × d_model` (Stage 2B `weight_code = 3`).
    pub ham2_up: Option<Vec<Vec<Hopf2IHam2ExpertMatrix>>>,
    /// `[block][expert]`, each `d_model × expert_inter` (Stage 2B `weight_code = 3`).
    pub ham2_down: Option<Vec<Vec<Hopf2IHam2ExpertMatrix>>>,
    /// Per-block `4×4 B_4` `INT8` canonical codebooks trailer (`weight_code = 4`).
    pub tile4_codebooks: Option<UorAddrTile4Codebooks>,
    /// `[block][expert]`, each `expert_inter × d_model` (Stage 3C `weight_code = 4`).
    pub tile4_up: Option<Vec<Vec<UorAddrTile4ExpertMatrix>>>,
    /// `[block][expert]`, each `d_model × expert_inter` (Stage 3C `weight_code = 4`).
    pub tile4_down: Option<Vec<Vec<UorAddrTile4ExpertMatrix>>>,
    /// Whether the file records `base.mem_mode` (flags bit 7). The trainer always sets it; a file from before the bit
    /// loads with `false` and `base.mem_mode` 0, and is written back byte for byte.
    pub mem_mode_recorded: bool,
}

fn pad_to(out: &mut Vec<u8>, offset: u64) {
    out.resize(offset as usize, 0);
}

fn check_zero(bytes: &[u8], from: u64, to: u64) -> Result<(), V10Error> {
    match bytes[from as usize..to as usize]
        .iter()
        .position(|&b| b != 0)
    {
        Some(p) => Err(V10Error::NonzeroPadding {
            offset: from + p as u64,
        }),
        None => Ok(()),
    }
}

impl UorlV10Model {
    #[inline]
    pub fn weight_code(&self) -> u32 {
        if self.tile4_up.is_some() {
            V10_WEIGHT_CODE_UOR_ADDR_TILE4
        } else if self.ham2_up.is_some() {
            V10_WEIGHT_CODE_HOPF2I_HAM2
        } else {
            V10_WEIGHT_CODE_E8
        }
    }

    /// Serializes the file. The header's `train_steps` and `val_bpb_x1000` must already agree
    /// with the manifest; the version is written as 10.
    pub fn to_bytes(&self) -> Result<Vec<u8>, V10Error> {
        let h = &self.base.header;
        check_shape_header(h)?;
        let (nb, ne) = (h.num_blocks as usize, h.num_experts as usize);
        let (d, inter) = (h.d_model as usize, h.expert_inter as usize);
        if self.ham2_up.is_some() != self.ham2_down.is_some() {
            return Err(V10Error::ShapeMismatch(
                "ham2_up and ham2_down must both be Some or both None".into(),
            ));
        }
        if self.tile4_up.is_some() != self.tile4_down.is_some()
            || self.tile4_up.is_some() != self.tile4_codebooks.is_some()
        {
            return Err(V10Error::ShapeMismatch(
                "tile4_up, tile4_down, and tile4_codebooks must all be Some or all None".into(),
            ));
        }
        if self.tile4_up.is_some() && self.ham2_up.is_some() {
            return Err(V10Error::ShapeMismatch(
                "model cannot hold both tile4 and ham2 experts".into(),
            ));
        }
        let wc = self.weight_code();
        if self.base.blocks.len() != nb {
            return Err(V10Error::ShapeMismatch("block count".into()));
        }
        if let (Some(ref cb), Some(ref tu), Some(ref td)) =
            (&self.tile4_codebooks, &self.tile4_up, &self.tile4_down)
        {
            if !self.e8_up.is_empty() || !self.e8_down.is_empty() {
                return Err(V10Error::ShapeMismatch(
                    "tile4 model must have empty e8_up and e8_down".into(),
                ));
            }
            cb.validate(nb).map_err(V10Error::ShapeMismatch)?;
            let kt = cb.k_tiles as usize;
            if tu.len() != nb || td.len() != nb {
                return Err(V10Error::ShapeMismatch("tile4 block count".into()));
            }
            for b in 0..nb {
                if tu[b].len() != ne || td[b].len() != ne {
                    return Err(V10Error::ShapeMismatch(format!(
                        "tile4 expert count in block {b}"
                    )));
                }
                if !self.base.blocks[b].experts_up.is_empty()
                    || !self.base.blocks[b].experts_down.is_empty()
                {
                    return Err(V10Error::ShapeMismatch(format!(
                        "block {b}: base must not hold v8 routed experts"
                    )));
                }
                for e in 0..ne {
                    for (m, mat, rows, cols) in [
                        (Matrix::Up, &tu[b][e], inter, d),
                        (Matrix::Down, &td[b][e], d, inter),
                    ] {
                        mat.check_shape(rows, cols, &format!("block {b} expert {e} {m:?}"))?;
                        mat.validate_canonical(kt)
                            .map_err(|(group, fault)| V10Error::NonCanonical {
                                block: b,
                                expert: e,
                                matrix: m,
                                group,
                                fault,
                            })?;
                    }
                }
            }
        } else if let (Some(ref hu), Some(ref hd)) = (&self.ham2_up, &self.ham2_down) {
            if !self.e8_up.is_empty() || !self.e8_down.is_empty() {
                return Err(V10Error::ShapeMismatch(
                    "ham2 model must have empty e8_up and e8_down".into(),
                ));
            }
            if hu.len() != nb || hd.len() != nb {
                return Err(V10Error::ShapeMismatch("ham2 block count".into()));
            }
            for b in 0..nb {
                if hu[b].len() != ne || hd[b].len() != ne {
                    return Err(V10Error::ShapeMismatch(format!(
                        "ham2 expert count in block {b}"
                    )));
                }
                if !self.base.blocks[b].experts_up.is_empty()
                    || !self.base.blocks[b].experts_down.is_empty()
                {
                    return Err(V10Error::ShapeMismatch(format!(
                        "block {b}: base must not hold v8 routed experts"
                    )));
                }
                for e in 0..ne {
                    for (m, mat, rows, cols) in [
                        (Matrix::Up, &hu[b][e], inter, d),
                        (Matrix::Down, &hd[b][e], d, inter),
                    ] {
                        mat.check_shape(rows, cols, &format!("block {b} expert {e} {m:?}"))?;
                        mat.validate_canonical()
                            .map_err(|(group, fault)| V10Error::NonCanonical {
                                block: b,
                                expert: e,
                                matrix: m,
                                group,
                                fault,
                            })?;
                    }
                }
            }
        } else {
            if self.e8_up.len() != nb || self.e8_down.len() != nb {
                return Err(V10Error::ShapeMismatch("block count".into()));
            }
            for b in 0..nb {
                if self.e8_up[b].len() != ne || self.e8_down[b].len() != ne {
                    return Err(V10Error::ShapeMismatch(format!(
                        "expert count in block {b}"
                    )));
                }
                if !self.base.blocks[b].experts_up.is_empty()
                    || !self.base.blocks[b].experts_down.is_empty()
                {
                    return Err(V10Error::ShapeMismatch(format!(
                        "block {b}: base must not hold v8 routed experts"
                    )));
                }
                for e in 0..ne {
                    for (m, mat, rows, cols) in [
                        (Matrix::Up, &self.e8_up[b][e], inter, d),
                        (Matrix::Down, &self.e8_down[b][e], d, inter),
                    ] {
                        mat.check_shape(rows, cols, &format!("block {b} expert {e} {m:?}"))?;
                        mat.validate_canonical()
                            .map_err(|(group, fault)| V10Error::NonCanonical {
                                block: b,
                                expert: e,
                                matrix: m,
                                group,
                                fault,
                            })?;
                    }
                }
            }
        }
        let man = &self.manifest;
        if man.steps != h.train_steps {
            return Err(V10Error::ManifestMismatch { field: "steps" });
        }
        if man.val_bpb_x1000() != h.val_bpb_x1000 {
            return Err(V10Error::ManifestMismatch { field: "val_bpb" });
        }
        check_provenance(man)?;
        if self.mem_mode_recorded {
            check_mem_mode(&self.base, self.base.mem_mode)?;
        } else if self.base.mem_mode != 0 {
            return Err(V10Error::MemModeUnknown);
        }
        // write_body picks tensors by version: only a v8 or v10 base writes the body read_body reads.
        if h.version != crate::model::UORL_V8_VERSION && h.version != UORL_V10_VERSION {
            return Err(V10Error::WrongVersion(h.version));
        }
        if self.tokenizer.as_ref().is_some_and(|t| t.is_empty()) {
            return Err(V10Error::BadExtField {
                field: "tokenizer_bytes",
                value: 0,
            });
        }
        let tok_len = self.tokenizer.as_ref().map_or(0, |t| t.len());
        if let Some(tok) = &self.tokenizer {
            if sha256_hex(tok) != man.tokenizer_sha256 {
                return Err(V10Error::TokenizerShaMismatch);
            }
        }
        let manifest = man.to_json_for(wc)?;
        if self.base.direct_readout && h.ro_dim != h.d_model {
            return Err(V10Error::ShapeMismatch(format!(
                "direct_readout requires ro_dim == d_model, got {} != {}",
                h.ro_dim, h.d_model
            )));
        }
        let mut body = Vec::new();
        self.base.write_body(&mut body, false);
        if let Some(ref s3b) = self.base.stage3b {
            s3b.validate(nb, d).map_err(V10Error::ShapeMismatch)?;
            for &v in &[s3b.n_low as u32, s3b.n_up as u32, s3b.n_post as u32, s3b.stride as u32] {
                body.extend_from_slice(&v.to_le_bytes());
            }
            for &w in &s3b.w_up_inj_q10 {
                body.extend_from_slice(&w.to_le_bytes());
            }
        }
        if let Some(ref s3p) = self.base.s3_primary {
            check_s3_primary_shape(&self.base, s3p)?;
            for &v in &[s3p.version, s3p.window, s3p.l_max, s3p.coupling_k_q15] {
                body.extend_from_slice(&v.to_le_bytes());
            }
            for blk in &s3p.blocks {
                for &w in &blk.w_rotor_q15 {
                    body.extend_from_slice(&w.to_le_bytes());
                }
                for &w in &blk.omega_head_q15 {
                    body.extend_from_slice(&w.to_le_bytes());
                }
                for &w in &blk.class_table_q10 {
                    body.extend_from_slice(&w.to_le_bytes());
                }
                for &w in &blk.gate_s3_q10 {
                    body.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        if let Some(ref cb) = self.tile4_codebooks {
            cb.validate(nb).map_err(V10Error::ShapeMismatch)?;
            for &v in &[cb.version, cb.k_tiles, B4_TABLES_FNV1A32] {
                body.extend_from_slice(&v.to_le_bytes());
            }
            for b in 0..nb {
                for t in &cb.up_cb_i8[b] {
                    for &v in t {
                        body.push(v as u8);
                    }
                }
                for t in &cb.down_cb_i8[b] {
                    for &v in t {
                        body.push(v as u8);
                    }
                }
            }
        }
        if let Some(ref m2) = self.base.moe_2i2i {
            m2.validate(nb, inter).map_err(V10Error::ShapeMismatch)?;
            if ne != 2 * MOE_2I_SIZE {
                return Err(V10Error::ShapeMismatch(format!(
                    "moe_2i2i requires num_experts == 240, got {ne}"
                )));
            }
            for &v in &[
                m2.version,
                m2.ro_dim,
                m2.micro_inter,
                m2.c_base_q15,
                m2.c_delta_q15,
                MOE_QUATS_Q15_FNV1A32,
            ] {
                body.extend_from_slice(&v.to_le_bytes());
            }
            for blk in &m2.blocks {
                for &w in &blk.w_r1_q12 {
                    body.extend_from_slice(&w.to_le_bytes());
                }
                for &w in &blk.w_r2_q12 {
                    body.extend_from_slice(&w.to_le_bytes());
                }
                for &w in &blk.b1_q12 {
                    body.extend_from_slice(&w.to_le_bytes());
                }
                for &w in &blk.b2_q12 {
                    body.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        if let Some(ref csr) = self.base.csr_readout {
            csr.validate(h.vocab_size as usize, h.ro_dim as usize)
                .map_err(V10Error::ShapeMismatch)?;
            body.extend_from_slice(&csr.to_bytes());
        }
        if let Some(ref mtp) = self.base.mtp {
            mtp.validate(h.ro_dim as usize, d)
                .map_err(V10Error::ShapeMismatch)?;
            body.extend_from_slice(&mtp.to_bytes());
        }
        if let Some(ref eng) = self.base.engram {
            eng.validate(d, nb).map_err(V10Error::ShapeMismatch)?;
            if let Some(ref s3b) = self.base.stage3b {
                for s in &eng.sites {
                    let ab = s.after_block as usize;
                    if ab >= s3b.n_low && ab < s3b.n_low + s3b.n_up {
                        return Err(V10Error::ShapeMismatch(format!(
                            "engram after_block={ab} cannot sit inside Stage 3B upper blocks {}..{}",
                            s3b.n_low,
                            s3b.n_low + s3b.n_up
                        )));
                    }
                }
            }
            eng.write_trailer(&mut body);
        }
        if let Some(ref s3a) = self.base.stage3a {
            s3a.validate(nb, d).map_err(V10Error::ShapeMismatch)?;
            if let Some(ref s3b) = self.base.stage3b {
                if s3a.split_block != s3b.n_low + s3b.n_up {
                    return Err(V10Error::ShapeMismatch(format!(
                        "Stage 3A split_block={} must equal Stage 3B n_low+n_up={}",
                        s3a.split_block,
                        s3b.n_low + s3b.n_up
                    )));
                }
            }
            body.extend_from_slice(&s3a.to_bytes());
        }
        if let Some(ref wd) = self.base.wigner_d {
            if self.base.s3_primary.is_none() {
                return Err(V10Error::ShapeMismatch(
                    "V10_FLAG_WIGNER_D requires V10_FLAG_S3_PRIMARY".into(),
                ));
            }
            wd.validate(nb, h.num_heads as usize).map_err(V10Error::ShapeMismatch)?;
            body.extend_from_slice(&wd.to_bytes());
        }
        if let Some(ref cl06) = self.base.stage3b_cl06 {
            if self.base.stage3b.is_none() {
                return Err(V10Error::ShapeMismatch(
                    "V10_FLAG_STAGE3B_CL06 requires V10_FLAG_STAGE3B".into(),
                ));
            }
            body.extend_from_slice(&cl06.to_bytes());
        }
        let total = v10_total_groups_for(h, wc).ok_or(V10Error::UnsupportedShape {
            what: "routed-expert group count",
            value: u64::MAX,
        })?;
        let manifest_bytes = u32::try_from(manifest.len()).map_err(|_| V10Error::BadExtField {
            field: "manifest_bytes",
            value: manifest.len() as u64,
        })?;
        let tokenizer_bytes = u32::try_from(tok_len).map_err(|_| V10Error::BadExtField {
            field: "tokenizer_bytes",
            value: tok_len as u64,
        })?;
        let lay = v10_layout_for(
            wc,
            manifest.len() as u64,
            tok_len as u64,
            body.len() as u64,
            total,
        );
        let flags = (man.trained as u32) * V10_FLAG_TRAINED
            + (self.tokenizer.is_some() as u32) * V10_FLAG_TOKENIZER_EMBEDDED
            + (self.base.mtp.is_some() as u32) * V10_FLAG_MTP
            + (self.base.csr_readout.is_some() as u32) * V10_FLAG_CSR_READOUT
            + (self.base.moe_2i2i.is_some() as u32) * V10_FLAG_MOE_2I2I
            + (self.base.s3_primary.is_some() as u32) * V10_FLAG_S3_PRIMARY
            + (self.base.stage3b.is_some() as u32) * V10_FLAG_STAGE3B
            + (self.base.direct_readout as u32) * V10_FLAG_DIRECT_READOUT
            + (self.base.engram.is_some() as u32) * V10_FLAG_ENGRAM
            + (self.base.stage3a.is_some() as u32) * V10_FLAG_STAGE3A
            + (self.base.wigner_d.is_some() as u32) * V10_FLAG_WIGNER_D
            + (self.base.stage3b_cl06.is_some() as u32) * V10_FLAG_STAGE3B_CL06
            + (self.mem_mode_recorded as u32)
                * (V10_FLAG_MEM_MODE | (self.base.mem_mode as u32) << V10_MEM_MODE_SHIFT);
        let group_size = match wc {
            V10_WEIGHT_CODE_UOR_ADDR_TILE4 => V10_TILE4_GROUP_SIZE as u32,
            V10_WEIGHT_CODE_HOPF2I_HAM2 => V10_HAM_GROUP_SIZE as u32,
            _ => V10_GROUP_SIZE as u32,
        };
        let ext = UorlV10Ext {
            ext_bytes: V10_EXT_BYTES as u32,
            weight_code: wc,
            group_size,
            gscale_shift: V10_GSCALE_SHIFT,
            flags,
            val_nll_x10000: man.val_nll_x10000,
            manifest_bytes,
            tokenizer_bytes,
            body_offset: lay.body_offset,
            body_bytes: lay.body_bytes,
            expert_offset: lay.expert_offset,
            expert_bytes: lay.expert_bytes,
        };
        let mut header = h.clone();
        header.version = UORL_V10_VERSION;

        let mut out = Vec::with_capacity(lay.file_bytes as usize);
        out.extend_from_slice(&header.to_bytes());
        out.extend_from_slice(&ext.to_bytes());
        out.extend_from_slice(manifest.as_bytes());
        if let Some(tok) = &self.tokenizer {
            out.extend_from_slice(tok);
        }
        pad_to(&mut out, lay.body_offset);
        out.extend_from_slice(&body);
        if let (Some(ref tu), Some(ref td)) = (&self.tile4_up, &self.tile4_down) {
            pad_to(&mut out, lay.i_offset);
            for b in 0..nb {
                for e in 0..ne {
                    out.extend_from_slice(&tu[b][e].idx);
                    out.extend_from_slice(&td[b][e].idx);
                }
            }
            pad_to(&mut out, lay.q_offset);
            for b in 0..nb {
                for e in 0..ne {
                    out.extend_from_slice(&tu[b][e].q);
                    out.extend_from_slice(&td[b][e].q);
                }
            }
            pad_to(&mut out, lay.g_offset);
            for b in 0..nb {
                for e in 0..ne {
                    for m in [&tu[b][e], &td[b][e]] {
                        for &g in &m.g {
                            out.extend_from_slice(&g.to_le_bytes());
                        }
                    }
                }
            }
        } else if let (Some(ref hu), Some(ref hd)) = (&self.ham2_up, &self.ham2_down) {
            pad_to(&mut out, lay.i_offset);
            for b in 0..nb {
                for e in 0..ne {
                    out.extend_from_slice(&hu[b][e].idx);
                    out.extend_from_slice(&hd[b][e].idx);
                }
            }
            pad_to(&mut out, lay.q_offset);
            for b in 0..nb {
                for e in 0..ne {
                    out.extend_from_slice(&hu[b][e].q);
                    out.extend_from_slice(&hd[b][e].q);
                }
            }
            pad_to(&mut out, lay.g_offset);
            for b in 0..nb {
                for e in 0..ne {
                    for m in [&hu[b][e], &hd[b][e]] {
                        for &g in &m.g {
                            out.extend_from_slice(&g.to_le_bytes());
                        }
                    }
                }
            }
        } else {
            pad_to(&mut out, lay.i_offset);
            for b in 0..nb {
                for e in 0..ne {
                    out.extend_from_slice(&self.e8_up[b][e].idx);
                    out.extend_from_slice(&self.e8_down[b][e].idx);
                }
            }
            pad_to(&mut out, lay.q_offset);
            for b in 0..nb {
                for e in 0..ne {
                    out.extend_from_slice(&self.e8_up[b][e].q);
                    out.extend_from_slice(&self.e8_down[b][e].q);
                }
            }
            pad_to(&mut out, lay.g_offset);
            for b in 0..nb {
                for e in 0..ne {
                    for m in [&self.e8_up[b][e], &self.e8_down[b][e]] {
                        for &g in &m.g {
                            out.extend_from_slice(&g.to_le_bytes());
                        }
                    }
                }
            }
        }
        debug_assert_eq!(out.len() as u64, lay.file_bytes);
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, V10Error> {
        let len = bytes.len() as u64;
        if len < V10_MANIFEST_OFFSET as u64 {
            return Err(V10Error::Truncated {
                need: V10_MANIFEST_OFFSET as u64,
                have: len,
            });
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if &bytes[0..4] == b"UORL" && version != UORL_V10_VERSION {
            return Err(V10Error::WrongVersion(version));
        }
        // The v8 header parser accepts v4..v8 only; parse the fields through it and restore 10.
        let mut hb = [0u8; HEADER_BYTES_V2];
        hb.copy_from_slice(&bytes[..HEADER_BYTES_V2]);
        hb[4..8].copy_from_slice(&8u32.to_le_bytes());
        let mut header = UorlV2Header::from_bytes(&hb).map_err(V10Error::Header)?;
        header.version = UORL_V10_VERSION;
        check_shape_header(&header)?;

        let ext = UorlV10Ext::from_bytes(bytes[64..128].try_into().unwrap());
        let want_group_size = match ext.weight_code {
            V10_WEIGHT_CODE_E8 => V10_GROUP_SIZE as u32,
            V10_WEIGHT_CODE_HOPF2I_HAM2 => V10_HAM_GROUP_SIZE as u32,
            V10_WEIGHT_CODE_UOR_ADDR_TILE4 => V10_TILE4_GROUP_SIZE as u32,
            other => {
                return Err(V10Error::BadExtField {
                    field: "weight_code",
                    value: other as u64,
                })
            }
        };
        for (field, value, want) in [
            ("ext_bytes", ext.ext_bytes, V10_EXT_BYTES as u32),
            ("group_size", ext.group_size, want_group_size),
            ("gscale_shift", ext.gscale_shift, V10_GSCALE_SHIFT),
        ] {
            if value != want {
                return Err(V10Error::BadExtField {
                    field,
                    value: value as u64,
                });
            }
        }
        let known = V10_FLAG_TRAINED
            | V10_FLAG_TOKENIZER_EMBEDDED
            | V10_FLAG_MTP
            | V10_FLAG_CSR_READOUT
            | V10_FLAG_MOE_2I2I
            | V10_FLAG_S3_PRIMARY
            | V10_FLAG_STAGE3B
            | V10_FLAG_MEM_MODE
            | V10_MEM_MODE_MASK
            | V10_FLAG_DIRECT_READOUT
            | V10_FLAG_ENGRAM
            | V10_FLAG_STAGE3A
            | V10_FLAG_WIGNER_D
            | V10_FLAG_STAGE3B_CL06;
        if ext.flags & !known != 0 {
            return Err(V10Error::BadExtField {
                field: "flags",
                value: ext.flags as u64,
            });
        }
        let has_direct_readout = ext.flags & V10_FLAG_DIRECT_READOUT != 0;
        if has_direct_readout && header.ro_dim != header.d_model {
            return Err(V10Error::ShapeMismatch(format!(
                "direct_readout requires ro_dim == d_model, got {} != {}",
                header.ro_dim, header.d_model
            )));
        }
        let has_s3b = ext.flags & V10_FLAG_STAGE3B != 0;
        let s3b_trailer_bytes = if has_s3b {
            16u64 + 2u64 * (header.d_model as u64)
        } else {
            0
        };
        let has_s3p = ext.flags & V10_FLAG_S3_PRIMARY != 0;
        let s3p_trailer_bytes = if has_s3p {
            S3PrimaryParams::trailer_bytes(header.num_blocks as usize, header.num_heads as usize)
        } else {
            0
        };
        let has_tile4 = ext.weight_code == V10_WEIGHT_CODE_UOR_ADDR_TILE4;
        let has_moe_2i2i = ext.flags & V10_FLAG_MOE_2I2I != 0;
        let has_csr = ext.flags & V10_FLAG_CSR_READOUT != 0;
        let has_mtp = ext.flags & V10_FLAG_MTP != 0;
        let has_engram = ext.flags & V10_FLAG_ENGRAM != 0;
        let has_s3a = ext.flags & V10_FLAG_STAGE3A != 0;
        let has_wigner_d = ext.flags & V10_FLAG_WIGNER_D != 0;
        let has_s3b_cl06 = ext.flags & V10_FLAG_STAGE3B_CL06 != 0;
        if has_wigner_d && !has_s3p {
            return Err(V10Error::ShapeMismatch(
                "V10_FLAG_WIGNER_D requires V10_FLAG_S3_PRIMARY".into(),
            ));
        }
        if has_s3b_cl06 && !has_s3b {
            return Err(V10Error::ShapeMismatch(
                "V10_FLAG_STAGE3B_CL06 requires V10_FLAG_STAGE3B".into(),
            ));
        }
        let s3a_trailer_bytes = if has_s3a {
            Stage3AParams::trailer_bytes(header.d_model as usize) as u64
        } else {
            0
        };
        let wd_trailer_bytes = if has_wigner_d {
            crate::wigner_d::WignerDParams::trailer_bytes(
                header.num_blocks as usize,
                header.num_heads as usize,
            ) as u64
        } else {
            0
        };
        let cl06_trailer_bytes = if has_s3b_cl06 {
            crate::stage3::STAGE3B_CL06_BYTES as u64
        } else {
            0
        };
        let tail_trailer_bytes = s3a_trailer_bytes
            .saturating_add(wd_trailer_bytes)
            .saturating_add(cl06_trailer_bytes);
        if has_csr && (header.ro_dim == 0 || header.ro_dim % 64 != 0) {
            return Err(V10Error::ShapeMismatch(format!(
                "csr_readout requires ro_dim % 64 == 0, got {}",
                header.ro_dim
            )));
        }
        if has_mtp
            && (header.ro_dim == 0
                || header.ro_dim % 64 != 0
                || header.d_model == 0
                || header.d_model % 64 != 0)
        {
            return Err(V10Error::ShapeMismatch(format!(
                "mtp requires ro_dim and d_model positive multiples of 64, got {}x{}",
                header.ro_dim, header.d_model
            )));
        }
        let csr_trailer_bytes = if has_csr {
            csr_trailer_bytes(header.vocab_size as usize, header.ro_dim as usize) as u64
        } else {
            0
        };
        let fixed_trailer_bytes = s3b_trailer_bytes.saturating_add(s3p_trailer_bytes);
        let mem_mode_recorded = ext.flags & V10_FLAG_MEM_MODE != 0;
        let mem_mode = ((ext.flags & V10_MEM_MODE_MASK) >> V10_MEM_MODE_SHIFT) as u8;
        if mem_mode > V10_MEM_MODE_MAX || (!mem_mode_recorded && mem_mode != 0) {
            return Err(V10Error::BadExtField {
                field: "flags.mem_mode",
                value: mem_mode as u64,
            });
        }
        let embedded = ext.flags & V10_FLAG_TOKENIZER_EMBEDDED != 0;
        if embedded != (ext.tokenizer_bytes > 0) {
            return Err(V10Error::BadExtField {
                field: "tokenizer_bytes",
                value: ext.tokenizer_bytes as u64,
            });
        }

        // Every offset below is a sum of these terms; bounding each by the file length first keeps
        // the arithmetic far from u64 overflow on hostile headers.
        if ext.body_bytes > len
            || ext.body_bytes < fixed_trailer_bytes.saturating_add(csr_trailer_bytes).saturating_add(tail_trailer_bytes)
        {
            return Err(V10Error::BadExtField {
                field: "body_bytes",
                value: ext.body_bytes,
            });
        }
        let bytes_per_group = match ext.weight_code {
            V10_WEIGHT_CODE_UOR_ADDR_TILE4 => 36u64,
            V10_WEIGHT_CODE_HOPF2I_HAM2 => 66u64,
            _ => 22u64,
        };
        let total = v10_total_groups_for(&header, ext.weight_code)
            .filter(|&t| t.checked_mul(bytes_per_group).is_some_and(|b| b <= len))
            .ok_or(V10Error::UnsupportedShape {
                what: "routed-expert group count",
                value: v10_total_groups_for(&header, ext.weight_code).unwrap_or(u64::MAX),
            })?;
        let lay = v10_layout_for(
            ext.weight_code,
            ext.manifest_bytes as u64,
            ext.tokenizer_bytes as u64,
            ext.body_bytes,
            total,
        );
        for (what, expected, found) in [
            ("body_offset", lay.body_offset, ext.body_offset),
            ("expert_offset", lay.expert_offset, ext.expert_offset),
            ("expert_bytes", lay.expert_bytes, ext.expert_bytes),
        ] {
            if expected != found {
                return Err(V10Error::OffsetMismatch {
                    what,
                    expected,
                    found,
                });
            }
        }
        if len < lay.file_bytes {
            return Err(V10Error::Truncated {
                need: lay.file_bytes,
                have: len,
            });
        }
        if len > lay.file_bytes {
            return Err(V10Error::TrailingBytes {
                expected_len: lay.file_bytes,
                found_len: len,
            });
        }

        let man_end = V10_MANIFEST_OFFSET as u64 + ext.manifest_bytes as u64;
        let tok_end = man_end + ext.tokenizer_bytes as u64;
        let body_end_full = lay.body_offset + lay.body_bytes;
        let cl06_start = body_end_full - cl06_trailer_bytes;
        let wd_start = cl06_start - wd_trailer_bytes;
        let body_end = wd_start - s3a_trailer_bytes;
        check_zero(bytes, tok_end, lay.body_offset)?;
        check_zero(bytes, body_end_full, lay.expert_offset)?;
        check_zero(bytes, lay.i_offset + lay.i_bytes, lay.q_offset)?;
        check_zero(bytes, lay.q_offset + lay.q_bytes, lay.g_offset)?;

        let (core_body_end, tile4_start, moe_start, csr_start, mtp_start, engram_start) =
            if !has_tile4 && !has_moe_2i2i && !has_mtp && !has_engram {
                let csr_off = body_end - csr_trailer_bytes;
                let core_end = csr_off - fixed_trailer_bytes;
                (core_end, csr_off, csr_off, csr_off, body_end, body_end)
            } else {
                let nb = header.num_blocks as usize;
                let nh = header.num_heads as usize;
                let shm = header.sh_modes as usize;
                let is_v6 = header.version >= UORL_V6_VERSION;
                let candidates: Vec<usize> = if !is_v6 || shm != ASSOC_MODES_V11B {
                    vec![nh * shm]
                } else if has_s3p {
                    vec![nh * shm]
                } else if mem_mode_recorded {
                    vec![if mem_mode == 6 { 0 } else { nh }]
                } else {
                    vec![nh, 0]
                };
                let r_u32_at = |off: u64| -> u32 {
                    let p = off as usize;
                    u32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]])
                };
                let mut resolved: Option<(u64, u64, u64, u64, u64, u64)> = None;
                let mut last_err: Option<V10Error> = None;
                for gate_rows in candidates {
                    let core_len =
                        UorlV2Model::core_body_byte_len_ex(&header, false, gate_rows, has_direct_readout) as u64;
                    let core_end = lay.body_offset + core_len;
                    let mut cur = core_end + fixed_trailer_bytes;
                    if cur > body_end {
                        last_err = Some(V10Error::BadExtField {
                            field: "body_bytes",
                            value: ext.body_bytes,
                        });
                        continue;
                    }
                    let t4_off = cur;
                    if has_tile4 {
                        if cur + 12 > body_end {
                            last_err = Some(V10Error::Truncated {
                                need: cur + 12,
                                have: body_end,
                            });
                            continue;
                        }
                        let ver = r_u32_at(cur);
                        let k_tiles = r_u32_at(cur + 4);
                        let b4_fnv = r_u32_at(cur + 8);
                        if ver != 1 {
                            last_err = Some(V10Error::BadExtField {
                                field: "tile4.version",
                                value: ver as u64,
                            });
                            continue;
                        }
                        if k_tiles == 0 || k_tiles as usize > DEFAULT_TILE4_CODEBOOK_K {
                            last_err = Some(V10Error::BadExtField {
                                field: "tile4.k_tiles",
                                value: k_tiles as u64,
                            });
                            continue;
                        }
                        if b4_fnv != B4_TABLES_FNV1A32 {
                            last_err = Some(V10Error::BadExtField {
                                field: "tile4.b4_fnv1a32",
                                value: b4_fnv as u64,
                            });
                            continue;
                        }
                        let tb = UorAddrTile4Codebooks::trailer_bytes(nb, k_tiles as usize);
                        if cur + tb > body_end {
                            last_err = Some(V10Error::Truncated {
                                need: cur + tb,
                                have: body_end,
                            });
                            continue;
                        }
                        cur += tb;
                    }
                    let m2_off = cur;
                    if has_moe_2i2i {
                        if cur + 24 > body_end {
                            last_err = Some(V10Error::Truncated {
                                need: cur + 24,
                                have: body_end,
                            });
                            continue;
                        }
                        let ver = r_u32_at(cur);
                        let ro_dim = r_u32_at(cur + 4);
                        let micro_inter = r_u32_at(cur + 8);
                        let cbq = r_u32_at(cur + 12);
                        let cdq = r_u32_at(cur + 16);
                        let qfnv = r_u32_at(cur + 20);
                        if ver != 1 {
                            last_err = Some(V10Error::BadExtField {
                                field: "moe_2i2i.version",
                                value: ver as u64,
                            });
                            continue;
                        }
                        if ro_dim == 0 || ro_dim % 2 != 0 {
                            last_err = Some(V10Error::BadExtField {
                                field: "moe_2i2i.ro_dim",
                                value: ro_dim as u64,
                            });
                            continue;
                        }
                        if micro_inter != header.expert_inter || micro_inter % 4 != 0 {
                            last_err = Some(V10Error::BadExtField {
                                field: "moe_2i2i.micro_inter",
                                value: micro_inter as u64,
                            });
                            continue;
                        }
                        if cbq > 32_768 || cdq > 32_768 {
                            last_err = Some(V10Error::BadExtField {
                                field: "moe_2i2i.c_q15",
                                value: cbq.max(cdq) as u64,
                            });
                            continue;
                        }
                        if qfnv != MOE_QUATS_Q15_FNV1A32 {
                            last_err = Some(V10Error::BadExtField {
                                field: "moe_2i2i.quats_fnv1a32",
                                value: qfnv as u64,
                            });
                            continue;
                        }
                        if header.num_experts as usize != 2 * MOE_2I_SIZE {
                            last_err = Some(V10Error::UnsupportedShape {
                                what: "moe_2i2i requires num_experts == 240",
                                value: header.num_experts as u64,
                            });
                            continue;
                        }
                        let mb = MoE2I2IParams::trailer_bytes(nb, ro_dim as usize);
                        if cur + mb > body_end {
                            last_err = Some(V10Error::Truncated {
                                need: cur + mb,
                                have: body_end,
                            });
                            continue;
                        }
                        cur += mb;
                    }
                    let csr_off = cur;
                    if has_csr {
                        if cur + csr_trailer_bytes > body_end {
                            last_err = Some(V10Error::Truncated {
                                need: cur + csr_trailer_bytes,
                                have: body_end,
                            });
                            continue;
                        }
                        cur += csr_trailer_bytes;
                    }
                    let mtp_off = cur;
                    if has_mtp {
                        if cur + 16 > body_end {
                            last_err = Some(V10Error::Truncated {
                                need: cur + 16,
                                have: body_end,
                            });
                            continue;
                        }
                        let ver = r_u32_at(cur);
                        let mtp_heads = r_u32_at(cur + 4);
                        let mtp_ro = r_u32_at(cur + 8);
                        let mtp_d = r_u32_at(cur + 12);
                        if ver != MTP_VERSION {
                            last_err = Some(V10Error::BadExtField {
                                field: "mtp.version",
                                value: ver as u64,
                            });
                            continue;
                        }
                        if !(MTP_MIN_HEADS..=MTP_MAX_HEADS).contains(&(mtp_heads as usize)) {
                            last_err = Some(V10Error::BadExtField {
                                field: "mtp.num_heads",
                                value: mtp_heads as u64,
                            });
                            continue;
                        }
                        if mtp_ro != header.ro_dim {
                            last_err = Some(V10Error::BadExtField {
                                field: "mtp.ro_dim",
                                value: mtp_ro as u64,
                            });
                            continue;
                        }
                        if mtp_d != header.d_model {
                            last_err = Some(V10Error::BadExtField {
                                field: "mtp.d_model",
                                value: mtp_d as u64,
                            });
                            continue;
                        }
                        let mtp_b = mtp_trailer_bytes(
                            mtp_heads as usize,
                            header.ro_dim as usize,
                            header.d_model as usize,
                        ) as u64;
                        if cur + mtp_b > body_end {
                            last_err = Some(V10Error::Truncated {
                                need: cur + mtp_b,
                                have: body_end,
                            });
                            continue;
                        }
                        cur += mtp_b;
                    }
                    let eng_off = cur;
                    if has_engram {
                        match crate::prime_router::EngramParams::parse_trailer(
                            &bytes[cur as usize..body_end as usize],
                            header.d_model as usize,
                            nb,
                        ) {
                            Ok((_ep, used)) => {
                                cur += used as u64;
                            }
                            Err(msg) => {
                                last_err = Some(V10Error::ShapeMismatch(msg));
                                continue;
                            }
                        }
                    }
                    if cur != body_end {
                        last_err = Some(V10Error::OffsetMismatch {
                            what: "body_bytes",
                            expected: cur - lay.body_offset,
                            found: lay.body_bytes,
                        });
                        continue;
                    }
                    resolved = Some((core_end, t4_off, m2_off, csr_off, mtp_off, eng_off));
                    break;
                }
                match resolved {
                    Some(r) => r,
                    None => {
                        return Err(last_err.unwrap_or(V10Error::BadExtField {
                            field: "body_bytes",
                            value: ext.body_bytes,
                        }))
                    }
                }
            };
        let s3b_end = core_body_end + s3b_trailer_bytes;
        let s3p_end = s3b_end + s3p_trailer_bytes;
        let total_trailer_bytes = body_end - core_body_end;
        let mut pos = lay.body_offset as usize;
        let mut base = UorlV2Model::read_body_ex(
            header,
            &bytes[..core_body_end as usize],
            &mut pos,
            false,
            has_direct_readout,
        )
        .map_err(V10Error::Body)?;
        if pos as u64 != core_body_end {
            return Err(V10Error::OffsetMismatch {
                what: "body_bytes",
                expected: (pos as u64 - lay.body_offset) + total_trailer_bytes,
                found: lay.body_bytes,
            });
        }
        if has_s3b {
            let t = &bytes[core_body_end as usize..s3b_end as usize];
            let r_u32 = |off: usize| u32::from_le_bytes(t[off..off + 4].try_into().unwrap()) as usize;
            let n_low = r_u32(0);
            let n_up = r_u32(4);
            let n_post = r_u32(8);
            let stride = r_u32(12);
            let d = base.header.d_model as usize;
            let w_up_inj_q10: Vec<i16> = t[16..16 + 2 * d]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            let s3b = Stage3BParams {
                n_low,
                n_up,
                n_post,
                stride,
                w_up_inj_q10,
            };
            s3b.validate(base.header.num_blocks as usize, d)
                .map_err(V10Error::ShapeMismatch)?;
            base.stage3b = Some(s3b);
        }
        if has_s3p {
            let t = &bytes[s3b_end as usize..s3p_end as usize];
            let r_u32 = |off: usize| u32::from_le_bytes(t[off..off + 4].try_into().unwrap());
            let version = r_u32(0);
            let window = r_u32(4);
            let l_max = r_u32(8);
            let coupling_k_q15 = r_u32(12);
            let nb = base.header.num_blocks as usize;
            let nh = base.header.num_heads as usize;
            let mut off = 16usize;
            let mut read_i16s = |count: usize| -> Vec<i16> {
                let end = off + count * 2;
                let v: Vec<i16> = t[off..end]
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]))
                    .collect();
                off = end;
                v
            };
            let mut blocks = Vec::with_capacity(nb);
            for _ in 0..nb {
                let w_rotor_q15 = read_i16s(nh * 3 * 16);
                let omega_head_q15 = read_i16s(nh);
                let class_table_q10 = read_i16s(nh * NUM_2I_CLASSES);
                let gate_s3_q10 = read_i16s(nh);
                blocks.push(S3PrimaryBlockParams {
                    w_rotor_q15,
                    omega_head_q15,
                    class_table_q10,
                    gate_s3_q10,
                });
            }
            let s3p = S3PrimaryParams {
                version,
                window,
                l_max,
                coupling_k_q15,
                blocks,
            };
            check_s3_primary_shape(&base, &s3p)?;
            base.s3_primary = Some(s3p);
        }
        let tile4_codebooks = if has_tile4 {
            let t = &bytes[tile4_start as usize..moe_start as usize];
            let r_u32 = |off: usize| u32::from_le_bytes(t[off..off + 4].try_into().unwrap());
            let version = r_u32(0);
            let k_tiles = r_u32(4);
            let nb = base.header.num_blocks as usize;
            let kt = k_tiles as usize;
            let mut off = 12usize;
            let mut read_cb = || -> Vec<[i8; TILE4_ELEMS]> {
                let mut tiles = Vec::with_capacity(kt);
                for _ in 0..kt {
                    let mut tile = [0i8; TILE4_ELEMS];
                    for c in 0..TILE4_ELEMS {
                        tile[c] = t[off + c] as i8;
                    }
                    off += TILE4_ELEMS;
                    tiles.push(tile);
                }
                tiles
            };
            let mut up_cb_i8 = Vec::with_capacity(nb);
            let mut down_cb_i8 = Vec::with_capacity(nb);
            for _ in 0..nb {
                up_cb_i8.push(read_cb());
                down_cb_i8.push(read_cb());
            }
            let cb = UorAddrTile4Codebooks {
                version,
                k_tiles,
                up_cb_i8,
                down_cb_i8,
            };
            cb.validate(nb).map_err(V10Error::ShapeMismatch)?;
            Some(cb)
        } else {
            None
        };
        if has_moe_2i2i {
            let t = &bytes[moe_start as usize..csr_start as usize];
            let r_u32 = |off: usize| u32::from_le_bytes(t[off..off + 4].try_into().unwrap());
            let version = r_u32(0);
            let ro_dim = r_u32(4);
            let micro_inter = r_u32(8);
            let c_base_q15 = r_u32(12);
            let c_delta_q15 = r_u32(16);
            let nb = base.header.num_blocks as usize;
            let half = (ro_dim as usize) / 2;
            let mut off = 24usize;
            let read_i16s = |off: &mut usize, count: usize| -> Vec<i16> {
                let end = *off + count * 2;
                let v: Vec<i16> = t[*off..end]
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]))
                    .collect();
                *off = end;
                v
            };
            let read_i32s = |off: &mut usize, count: usize| -> Vec<i32> {
                let end = *off + count * 4;
                let v: Vec<i32> = t[*off..end]
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                *off = end;
                v
            };
            let mut blocks = Vec::with_capacity(nb);
            for _ in 0..nb {
                let w_r1_q12 = read_i16s(&mut off, MOE_2I_SIZE * half);
                let w_r2_q12 = read_i16s(&mut off, MOE_2I_SIZE * half);
                let b1_q12 = read_i32s(&mut off, MOE_2I_SIZE);
                let b2_q12 = read_i32s(&mut off, MOE_2I_SIZE);
                blocks.push(MoE2I2IBlockParams {
                    ro_dim: ro_dim as usize,
                    w_r1_q12,
                    w_r2_q12,
                    b1_q12,
                    b2_q12,
                });
            }
            let m2 = MoE2I2IParams {
                version,
                ro_dim,
                micro_inter,
                c_base_q15,
                c_delta_q15,
                blocks,
            };
            m2.validate(nb, base.header.expert_inter as usize)
                .map_err(V10Error::ShapeMismatch)?;
            base.moe_2i2i = Some(m2);
        }
        if has_csr {
            let csr = CsrReadoutParams::from_bytes(
                &bytes[csr_start as usize..mtp_start as usize],
                base.header.vocab_size as usize,
                base.header.ro_dim as usize,
            )
            .map_err(V10Error::ShapeMismatch)?;
            base.csr_readout = Some(csr);
        }
        if has_mtp {
            let ro_dim = base.header.ro_dim as usize;
            let d_model = base.header.d_model as usize;
            let (mtp, used) = MtpParams::from_bytes(
                &bytes[mtp_start as usize..body_end as usize],
                ro_dim,
                d_model,
            )
            .map_err(V10Error::ShapeMismatch)?;
            if mtp_start + (used as u64) != engram_start {
                return Err(V10Error::OffsetMismatch {
                    what: "mtp.trailer_bytes",
                    expected: used as u64,
                    found: engram_start - mtp_start,
                });
            }
            base.mtp = Some(mtp);
        }
        if has_engram {
            let d_model = base.header.d_model as usize;
            let num_blocks = base.header.num_blocks as usize;
            let (eng, used) = crate::prime_router::EngramParams::parse_trailer(
                &bytes[engram_start as usize..body_end as usize],
                d_model,
                num_blocks,
            )
            .map_err(V10Error::ShapeMismatch)?;
            if engram_start + (used as u64) != body_end {
                return Err(V10Error::OffsetMismatch {
                    what: "engram.trailer_bytes",
                    expected: used as u64,
                    found: body_end - engram_start,
                });
            }
            if let Some(ref s3b) = base.stage3b {
                for s in &eng.sites {
                    let ab = s.after_block as usize;
                    if ab >= s3b.n_low && ab < s3b.n_low + s3b.n_up {
                        return Err(V10Error::ShapeMismatch(format!(
                            "engram after_block={ab} cannot sit inside Stage 3B upper blocks {}..{}",
                            s3b.n_low,
                            s3b.n_low + s3b.n_up
                        )));
                    }
                }
            }
            base.engram = Some(eng);
        }
        if has_s3a {
            let d_model = base.header.d_model as usize;
            let num_blocks = base.header.num_blocks as usize;
            let s3a = Stage3AParams::from_bytes(
                &bytes[body_end as usize..wd_start as usize],
                num_blocks,
                d_model,
            )
            .map_err(V10Error::ShapeMismatch)?;
            if let Some(ref s3b) = base.stage3b {
                if s3a.split_block != s3b.n_low + s3b.n_up {
                    return Err(V10Error::ShapeMismatch(format!(
                        "Stage 3A split_block={} must equal Stage 3B n_low+n_up={}",
                        s3a.split_block,
                        s3b.n_low + s3b.n_up
                    )));
                }
            }
            base.stage3a = Some(s3a);
        }
        if has_wigner_d {
            let wd = crate::wigner_d::WignerDParams::from_bytes(
                &bytes[wd_start as usize..cl06_start as usize],
                base.header.num_blocks as usize,
                base.header.num_heads as usize,
            )
            .map_err(V10Error::ShapeMismatch)?;
            base.wigner_d = Some(wd);
        }
        if has_s3b_cl06 {
            let cl06 = crate::stage3::Stage3BCl06FrameSelector::from_bytes(
                &bytes[cl06_start as usize..body_end_full as usize],
            )
            .map_err(V10Error::ShapeMismatch)?;
            base.stage3b_cl06 = Some(cl06);
        }
        if mem_mode_recorded {
            check_mem_mode(&base, mem_mode)?;
            base.mem_mode = mem_mode;
        }

        let h = &base.header;
        let (nb, ne) = (h.num_blocks as usize, h.num_experts as usize);
        let (d, inter) = (h.d_model as usize, h.expert_inter as usize);
        let (mut ip, mut qp, mut gp) = (
            lay.i_offset as usize,
            lay.q_offset as usize,
            lay.g_offset as usize,
        );
        let (e8_up, e8_down, ham2_up, ham2_down, tile4_up, tile4_down) =
            if ext.weight_code == V10_WEIGHT_CODE_UOR_ADDR_TILE4 {
                let kt = tile4_codebooks.as_ref().unwrap().k_tiles as usize;
                let mut tu = Vec::with_capacity(nb);
                let mut td = Vec::with_capacity(nb);
                for b in 0..nb {
                    let mut ups = Vec::with_capacity(ne);
                    let mut downs = Vec::with_capacity(ne);
                    for e in 0..ne {
                        for (m, rows, cols) in [(Matrix::Up, inter, d), (Matrix::Down, d, inter)] {
                            let n = (rows / 4) * (cols / 64);
                            let mat = UorAddrTile4ExpertMatrix {
                                rows,
                                cols,
                                idx: bytes[ip..ip + 32 * n].to_vec(),
                                q: bytes[qp..qp + 2 * n].to_vec(),
                                g: bytes[gp..gp + 2 * n]
                                    .chunks_exact(2)
                                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                                    .collect(),
                            };
                            ip += 32 * n;
                            qp += 2 * n;
                            gp += 2 * n;
                            mat.validate_canonical(kt)
                                .map_err(|(group, fault)| V10Error::NonCanonical {
                                    block: b,
                                    expert: e,
                                    matrix: m,
                                    group,
                                    fault,
                                })?;
                            if m == Matrix::Up {
                                ups.push(mat);
                            } else {
                                downs.push(mat);
                            }
                        }
                    }
                    tu.push(ups);
                    td.push(downs);
                }
                (Vec::new(), Vec::new(), None, None, Some(tu), Some(td))
            } else if ext.weight_code == V10_WEIGHT_CODE_HOPF2I_HAM2 {
                let mut hu = Vec::with_capacity(nb);
                let mut hd = Vec::with_capacity(nb);
                for b in 0..nb {
                    let mut ups = Vec::with_capacity(ne);
                    let mut downs = Vec::with_capacity(ne);
                    for e in 0..ne {
                        for (m, rows, cols) in [(Matrix::Up, inter, d), (Matrix::Down, d, inter)] {
                            let n = (rows / 4) * (cols / 64);
                            let mat = Hopf2IHam2ExpertMatrix {
                                rows,
                                cols,
                                idx: bytes[ip..ip + 48 * n].to_vec(),
                                q: bytes[qp..qp + 16 * n].to_vec(),
                                g: bytes[gp..gp + 2 * n]
                                    .chunks_exact(2)
                                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                                    .collect(),
                            };
                            ip += 48 * n;
                            qp += 16 * n;
                            gp += 2 * n;
                            mat.validate_canonical()
                                .map_err(|(group, fault)| V10Error::NonCanonical {
                                    block: b,
                                    expert: e,
                                    matrix: m,
                                    group,
                                    fault,
                                })?;
                            if m == Matrix::Up {
                                ups.push(mat);
                            } else {
                                downs.push(mat);
                            }
                        }
                    }
                    hu.push(ups);
                    hd.push(downs);
                }
                (Vec::new(), Vec::new(), Some(hu), Some(hd), None, None)
            } else {
                let mut e8_up = Vec::with_capacity(nb);
                let mut e8_down = Vec::with_capacity(nb);
                for b in 0..nb {
                    let mut ups = Vec::with_capacity(ne);
                    let mut downs = Vec::with_capacity(ne);
                    for e in 0..ne {
                        for (m, rows, cols) in [(Matrix::Up, inter, d), (Matrix::Down, d, inter)] {
                            let n = rows * (cols / V10_GROUP_SIZE);
                            let mat = E8ExpertMatrix {
                                rows,
                                cols,
                                idx: bytes[ip..ip + 16 * n].to_vec(),
                                q: bytes[qp..qp + 4 * n].to_vec(),
                                g: bytes[gp..gp + 2 * n]
                                    .chunks_exact(2)
                                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                                    .collect(),
                            };
                            ip += 16 * n;
                            qp += 4 * n;
                            gp += 2 * n;
                            mat.validate_canonical()
                                .map_err(|(group, fault)| V10Error::NonCanonical {
                                    block: b,
                                    expert: e,
                                    matrix: m,
                                    group,
                                    fault,
                                })?;
                            if m == Matrix::Up {
                                ups.push(mat);
                            } else {
                                downs.push(mat);
                            }
                        }
                    }
                    e8_up.push(ups);
                    e8_down.push(downs);
                }
                (e8_up, e8_down, None, None, None, None)
            };

        let manifest = V10Manifest::parse_for(&bytes[V10_MANIFEST_OFFSET..man_end as usize], ext.weight_code)?;
        if manifest.steps != h.train_steps {
            return Err(V10Error::ManifestMismatch { field: "steps" });
        }
        if manifest.val_nll_x10000 != ext.val_nll_x10000 {
            return Err(V10Error::ManifestMismatch { field: "val_nll" });
        }
        if manifest.val_bpb_x1000() != h.val_bpb_x1000 {
            return Err(V10Error::ManifestMismatch { field: "val_bpb" });
        }
        if manifest.trained != (ext.flags & V10_FLAG_TRAINED != 0) {
            return Err(V10Error::ManifestMismatch { field: "trained" });
        }
        check_provenance(&manifest)?;
        let tokenizer = if embedded {
            let tok = bytes[man_end as usize..tok_end as usize].to_vec();
            if sha256_hex(&tok) != manifest.tokenizer_sha256 {
                return Err(V10Error::TokenizerShaMismatch);
            }
            Some(tok)
        } else {
            None
        };
        Ok(Self {
            base,
            manifest,
            tokenizer,
            e8_up,
            e8_down,
            ham2_up,
            ham2_down,
            tile4_codebooks,
            tile4_up,
            tile4_down,
            mem_mode_recorded,
        })
    }

    /// Settles the memory mode before serving: a recorded mode wins and a different `requested` mode is an error; an
    /// unrecorded one must be requested and must fit the tensors. Returns the mode now set in `base`.
    pub fn resolve_mem_mode(&mut self, requested: Option<u8>) -> Result<u8, V10Error> {
        let mode = match (self.mem_mode_recorded, requested) {
            (true, Some(r)) if r != self.base.mem_mode => {
                return Err(V10Error::MemModeConflict {
                    recorded: self.base.mem_mode,
                    requested: r,
                })
            }
            (true, _) => self.base.mem_mode,
            (false, Some(r)) => r,
            (false, None) => return Err(V10Error::MemModeUnknown),
        };
        check_mem_mode(&self.base, mode)?;
        self.base.mem_mode = mode;
        Ok(mode)
    }

    pub fn save_file(&self, path: &str) -> Result<usize, Box<dyn std::error::Error>> {
        let data = self.to_bytes()?;
        std::fs::write(path, &data)?;
        Ok(data.len())
    }

    pub fn load_file(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = std::fs::read(path)?;
        Ok(Self::from_bytes(&bytes)?)
    }
}

fn check_s3_primary_shape(base: &UorlV2Model, s3p: &S3PrimaryParams) -> Result<(), V10Error> {
    let nb = base.header.num_blocks as usize;
    let nh = base.header.num_heads as usize;
    let d = base.header.d_model as usize;
    let shm = base.header.sh_modes as usize;
    if nh == 0 || d / nh < 16 {
        return Err(V10Error::ShapeMismatch(format!(
            "s3_primary requires d_head >= 16 (d_model={d}, num_heads={nh})"
        )));
    }
    let qk_dim = nh * shm;
    if qk_dim < 8 + 8 * nh {
        return Err(V10Error::ShapeMismatch(format!(
            "s3_primary requires qk_dim >= {} (got {qk_dim})",
            8 + 8 * nh
        )));
    }
    if base.blocks.iter().any(|b| b.w_attn_q.rows != qk_dim) {
        return Err(V10Error::ShapeMismatch(format!(
            "s3_primary requires w_attn_q.rows == {qk_dim}, got {:?}",
            base.blocks.first().map(|b| b.w_attn_q.rows)
        )));
    }
    s3p.validate(nb, nh).map_err(V10Error::ShapeMismatch)
}

/// A mode fits the tensors when its key width and write-gate rows are the stored ones: modes 0..=5 have 8 content modes
/// per head, mode 6 has 16 and no `w_attn_q` rows, modes 7 and up have 16 and `num_heads` gate rows (or `num_heads * sh_modes`
/// when `s3_primary` is active). Modes 7..=10 share one shape, so only the recorded number tells them apart.
fn check_mem_mode(base: &UorlV2Model, mode: u8) -> Result<(), V10Error> {
    if mode > V10_MEM_MODE_MAX {
        return Err(V10Error::BadExtField {
            field: "flags.mem_mode",
            value: mode as u64,
        });
    }
    let wide = base.header.sh_modes as usize == ASSOC_MODES_V11B;
    let nh = base.header.num_heads as usize;
    let qk_dim = nh * (base.header.sh_modes as usize);
    if base.s3_primary.is_some() && qk_dim < 8 + 8 * nh {
        return Err(V10Error::ShapeMismatch(format!(
            "s3_primary requires qk_dim >= {} (got {qk_dim})",
            8 + 8 * nh
        )));
    }
    let gate = match mode {
        0..=5 => None,
        6 => Some(0),
        _ => Some(if base.s3_primary.is_some() { qk_dim } else { nh }),
    };
    if wide != gate.is_some()
        || gate.is_some_and(|rows| base.blocks.iter().any(|b| b.w_attn_q.rows != rows))
    {
        return Err(V10Error::ShapeMismatch(format!(
            "mem_mode {mode} does not fit sh_modes {} with {:?} w_attn_q rows",
            base.header.sh_modes,
            base.blocks.first().map(|b| b.w_attn_q.rows)
        )));
    }
    Ok(())
}

/// Spec §6: a trained file has steps > 0, a nonzero val_nll and a tokenizer hash; an untrained
/// file has val_nll 0.
fn check_provenance(m: &V10Manifest) -> Result<(), V10Error> {
    if m.trained {
        if m.steps == 0 {
            return Err(V10Error::ManifestMismatch {
                field: "trained file with steps 0",
            });
        }
        if m.val_nll_x10000 == 0 {
            return Err(V10Error::ManifestMismatch {
                field: "trained file with val_nll 0",
            });
        }
        if !is_sha256_hex(&m.tokenizer_sha256) {
            return Err(V10Error::ManifestMismatch {
                field: "tokenizer_sha256",
            });
        }
    } else if m.val_nll_x10000 != 0 {
        return Err(V10Error::ManifestMismatch {
            field: "untrained file with val_nll",
        });
    }
    if !m.tokenizer_sha256.is_empty() && !is_sha256_hex(&m.tokenizer_sha256) {
        return Err(V10Error::ManifestMismatch {
            field: "tokenizer_sha256",
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Integer expert forward (spec §5.3)
// ---------------------------------------------------------------------------------------------

/// Signed INT4 activations `a[c] = Σ_p 2^p (pos_p[c] − neg_p[c])` ∈ [−7, 7] from the three
/// planes `encode_int4_bitplane` writes (plane-major, `n.div_ceil(64)` words per plane).
pub fn int4_from_planes(act_pos: &[u64], act_neg: &[u64], out: &mut [i32]) {
    let n = out.len();
    let wpr = n.div_ceil(64);
    for (c, dst) in out.iter_mut().enumerate() {
        let (w, bit) = (c >> 6, c & 63);
        let mut a = 0i32;
        for p in 0..3 {
            let pos = ((act_pos[p * wpr + w] >> bit) & 1) as i32;
            let neg = ((act_neg[p * wpr + w] >> bit) & 1) as i32;
            a += (pos - neg) << p;
        }
        *dst = a;
    }
}

/// `acc = Σ_g G_g · D_g` for one row, with `D_g = Σ_c x[c]·W̃[c]` exact in i32.
#[inline]
fn e8_row_acc(m: &E8ExpertMatrix, row: usize, x: &[i32]) -> i64 {
    let gpr = m.groups_per_row();
    let mut acc = 0i64;
    for g in 0..gpr {
        let n = row * gpr + g;
        let gs = m.g[n];
        if gs == 0 {
            continue;
        }
        let wt = m.w_tilde_group(n);
        let xs = &x[64 * g..64 * g + 64];
        let mut dg = 0i32;
        for c in 0..64 {
            dg += xs[c] * wt[c] as i32;
        }
        acc += gs as i64 * dg as i64;
    }
    acc
}

/// Up projection: `hidden[r] = acc > 0 ? min(acc >> 16, 4096) : 0`.
pub fn e8_matvec_up(m: &E8ExpertMatrix, a: &[i32], hidden: &mut [i32]) {
    for (r, h) in hidden.iter_mut().enumerate().take(m.rows) {
        let acc = e8_row_acc(m, r, a);
        *h = if acc > 0 {
            (acc >> 16).min(4096) as i32
        } else {
            0
        };
    }
}

/// Down projection: `out[i] += ((acc >> 18) · w_q15) >> 15`, with `h[c] = min(7, (hv·3+128)>>8)`.
pub fn e8_matvec_down_accum(m: &E8ExpertMatrix, h: &[i32], w_q15: i64, out: &mut [i32]) {
    for (i, o) in out.iter_mut().enumerate().take(m.rows) {
        let scaled = e8_row_acc(m, i, h) >> 18;
        *o += ((scaled * w_q15) >> 15) as i32;
    }
}

/// The 3-bit hidden magnitude the down projection reads (v8's uint4 encode, as values).
pub fn hidden_magnitude(hv: i32) -> i32 {
    if hv > 0 {
        ((hv * 3 + 128) >> 8).min(7)
    } else {
        0
    }
}

struct Ham2FastTables {
    za: [[i32; 4]; 241],
    zb: [[i32; 4]; 241],
}

#[inline]
fn ham2_fast_tables() -> &'static Ham2FastTables {
    static HAM2_FAST: OnceLock<Ham2FastTables> = OnceLock::new();
    HAM2_FAST.get_or_init(|| {
        let cb = Hopf2ICodebook::build();
        let mut za = [[0i32; 4]; 241];
        let mut zb = [[0i32; 4]; 241];
        for i in 0..HOPF_2I_COUNT {
            for k in 0..4 {
                za[i][k] = cb.z_phi_a[i][k] as i32;
                zb[i][k] = cb.z_phi_b[i][k] as i32;
            }
        }
        Ham2FastTables { za, zb }
    })
}

/// Fused bit-exact `ℤ[φ]` LUT-GEMV for one 4-row tile (`rg`) using `p = q0 + q1, m = q0 - q1`.
#[inline]
fn ham2_rowtile_acc_zphi(
    t: &Ham2FastTables,
    m: &Hopf2IHam2ExpertMatrix,
    rg: usize,
    x: &[i32],
) -> [i64; 4] {
    let g_cols = m.cols >> 6;
    let mut acc4 = [0i64; 4];
    let gi_base = rg * g_cols;
    for kc in 0..g_cols {
        let gi = gi_base + kc;
        let g = m.g[gi] as i64;
        if g == 0 {
            continue;
        }
        let idx_base = gi * 48;
        let q_base = gi * 16;
        let c0 = kc << 6;
        let mut sum_a = [0i32; 4];
        let mut sum_b = [0i32; 4];
        for b in 0..16 {
            let qb = m.q[q_base + b] as i32;
            let q0 = qb & 0x0f;
            let q1 = (qb >> 4) & 0x07;
            let i0_1 = (m.idx[idx_base + b] as usize).min(240);
            let i0_2 = (m.idx[idx_base + 16 + b] as usize).min(240);
            let i1_1 = (m.idx[idx_base + 32 + b] as usize).min(240);

            let z0a = t.za[i0_1];
            let z2a = t.za[i0_2];
            let z1a = t.za[i1_1];
            let z0b = t.zb[i0_1];
            let z2b = t.zb[i0_2];
            let z1b = t.zb[i1_1];

            let mut pa = [0i32; 4];
            let mut ma = [0i32; 4];
            let mut pb = [0i32; 4];
            let mut mb = [0i32; 4];
            for k in 0..4 {
                let qa0 = (2 * z0a[k] + z2a[k]) * q0;
                let qa1 = (2 * z1a[k]) * q1;
                pa[k] = qa0 + qa1;
                ma[k] = qa0 - qa1;

                let qb0 = (2 * z0b[k] + z2b[k]) * q0;
                let qb1 = (2 * z1b[k]) * q1;
                pb[k] = qb0 + qb1;
                mb[k] = qb0 - qb1;
            }

            let xc = c0 + (b << 2);
            let x0 = x[xc];
            let x1 = x[xc + 1];
            let x2 = x[xc + 2];
            let x3 = x[xc + 3];

            sum_a[0] += x0 * pa[0] - x1 * pa[1] - x2 * ma[2] - x3 * ma[3];
            sum_a[1] += x0 * pa[1] + x1 * pa[0] - x2 * ma[3] + x3 * ma[2];
            sum_a[2] += x0 * pa[2] + x1 * pa[3] + x2 * ma[0] - x3 * ma[1];
            sum_a[3] += x0 * pa[3] - x1 * pa[2] + x2 * ma[1] + x3 * ma[0];

            sum_b[0] += x0 * pb[0] - x1 * pb[1] - x2 * mb[2] - x3 * mb[3];
            sum_b[1] += x0 * pb[1] + x1 * pb[0] - x2 * mb[3] + x3 * mb[2];
            sum_b[2] += x0 * pb[2] + x1 * pb[3] + x2 * mb[0] - x3 * mb[1];
            sum_b[3] += x0 * pb[3] - x1 * pb[2] + x2 * mb[1] + x3 * mb[0];
        }
        for r in 0..4 {
            let group_zphi_q15 = ((sum_a[r] as i64) << 15) + (sum_b[r] as i64) * PHI_Q15;
            acc4[r] += (group_zphi_q15 * g) >> 15;
        }
    }
    acc4
}

/// Pure-integer `ℤ[φ]` LUT-GEMV accumulator for `Hopf2IHam2ExpertMatrix` (`acc[0..m.rows]`).
pub fn ham2_matvec_acc_zphi(m: &Hopf2IHam2ExpertMatrix, x: &[i32], acc_out: &mut [i64]) {
    let t = ham2_fast_tables();
    let g_rows = m.rows >> 2;
    for rg in 0..g_rows {
        let r0 = rg << 2;
        let acc4 = ham2_rowtile_acc_zphi(t, m, rg, x);
        acc_out[r0..r0 + 4].copy_from_slice(&acc4);
    }
}

/// Stage 2B `Ham2` up projection: `hidden[r] = acc > 0 ? min(acc >> 16, 4096) : 0`.
pub fn ham2_matvec_up(m: &Hopf2IHam2ExpertMatrix, a: &[i32], hidden: &mut [i32]) {
    let t = ham2_fast_tables();
    let g_rows = m.rows >> 2;
    for rg in 0..g_rows {
        let r0 = rg << 2;
        let acc4 = ham2_rowtile_acc_zphi(t, m, rg, a);
        for dr in 0..4 {
            let v = acc4[dr];
            hidden[r0 + dr] = if v > 0 {
                (v >> 16).min(4096) as i32
            } else {
                0
            };
        }
    }
}

/// Stage 2B `Ham2` down projection: `out[i] += ((acc >> 18) · w_q15) >> 15`.
pub fn ham2_matvec_down_accum(
    m: &Hopf2IHam2ExpertMatrix,
    h: &[i32],
    w_q15: i64,
    out: &mut [i32],
) {
    let t = ham2_fast_tables();
    let g_rows = m.rows >> 2;
    for rg in 0..g_rows {
        let r0 = rg << 2;
        let acc4 = ham2_rowtile_acc_zphi(t, m, rg, h);
        for dr in 0..4 {
            let scaled = acc4[dr] >> 18;
            out[r0 + dr] += ((scaled * w_q15) >> 15) as i32;
        }
    }
}

/// Stage 3C `Tile4 B_4` pure-integer row-tile accumulator (`4` rows × `64` cols per group).
#[inline]
fn tile4_rowtile_acc(
    cb: &[[i8; TILE4_ELEMS]],
    m: &UorAddrTile4ExpertMatrix,
    ty: usize,
    x: &[i32],
) -> [i64; 4] {
    let ngr = m.cols >> 6;
    let mut acc4 = [0i64; 4];
    for kc in 0..ngr {
        let gi = ty * ngr + kc;
        let g = m.g[gi] as i64;
        if g == 0 {
            continue;
        }
        let mut sum4 = [0i64; 4];
        for s in 0..16 {
            let (tid, perm_id, sign_mask, q_tile) = m.unpack_slot(gi, s);
            if q_tile == 0 {
                continue;
            }
            let dec = decode_tile_4x4(&cb[tid as usize], perm_id, sign_mask);
            let q = q_tile as i32;
            let c0 = (kc << 6) + (s << 2);
            for lr in 0..4 {
                let off = lr * 4;
                let mut dot = 0i32;
                for lc in 0..4 {
                    let w8 = (q * (dec[off + lc] as i32)) / TILE4_Q_DENOM;
                    dot += w8 * x[c0 + lc];
                }
                sum4[lr] += dot as i64;
            }
        }
        for lr in 0..4 {
            acc4[lr] += sum4[lr] * g;
        }
    }
    acc4
}

/// Pure-integer `Tile4 B_4` matrix-vector accumulator (`acc_out[0..m.rows]`).
pub fn tile4_matvec_acc(
    cb: &[[i8; TILE4_ELEMS]],
    m: &UorAddrTile4ExpertMatrix,
    x: &[i32],
    acc_out: &mut [i64],
) {
    let tiles_y = m.rows >> 2;
    for ty in 0..tiles_y {
        let r0 = ty << 2;
        let acc4 = tile4_rowtile_acc(cb, m, ty, x);
        acc_out[r0..r0 + 4].copy_from_slice(&acc4);
    }
}

/// Stage 3C `Tile4 B_4` standalone up projection: `hidden[r] = acc > 0 ? min(acc >> 16, 4096) : 0`.
pub fn tile4_matvec_up(
    cb: &[[i8; TILE4_ELEMS]],
    m: &UorAddrTile4ExpertMatrix,
    a: &[i32],
    hidden: &mut [i32],
) {
    let tiles_y = m.rows >> 2;
    for ty in 0..tiles_y {
        let r0 = ty << 2;
        let acc4 = tile4_rowtile_acc(cb, m, ty, a);
        for dr in 0..4 {
            let v = acc4[dr];
            hidden[r0 + dr] = if v > 0 {
                (v >> 16).min(4096) as i32
            } else {
                0
            };
        }
    }
}

/// Stage 3C `Tile4 B_4` down projection into `i32` output: `out[i] += ((acc >> 18) · w_q15) >> 15`.
pub fn tile4_matvec_down_accum(
    cb: &[[i8; TILE4_ELEMS]],
    m: &UorAddrTile4ExpertMatrix,
    h: &[i32],
    w_q15: i64,
    out: &mut [i32],
) {
    let tiles_y = m.rows >> 2;
    for ty in 0..tiles_y {
        let r0 = ty << 2;
        let acc4 = tile4_rowtile_acc(cb, m, ty, h);
        for dr in 0..4 {
            let scaled = acc4[dr] >> 18;
            out[r0 + dr] += ((scaled * w_q15) >> 15) as i32;
        }
    }
}

/// Stage 3C `Tile4 B_4` down projection into `i64` buffer (`moe_2i2i` combine accumulation).
#[inline]
fn tile4_matvec_down_accum_i64(
    cb: &[[i8; TILE4_ELEMS]],
    m: &UorAddrTile4ExpertMatrix,
    h: &[i32],
    w_q15: i64,
    out: &mut [i64],
) {
    let tiles_y = m.rows >> 2;
    for ty in 0..tiles_y {
        let r0 = ty << 2;
        let acc4 = tile4_rowtile_acc(cb, m, ty, h);
        for dr in 0..4 {
            let scaled = acc4[dr] >> 18;
            out[r0 + dr] += (scaled * w_q15) >> 15;
        }
    }
}

#[inline]
fn moe_quats_q15() -> &'static [[i32; 4]; HOPF_2I_COUNT] {
    static QUATS: OnceLock<[[i32; 4]; HOPF_2I_COUNT]> = OnceLock::new();
    QUATS.get_or_init(|| {
        let q = S3PrimaryTables::build().quats_q15;
        debug_assert_eq!(quats_q15_fnv1a32(&q), MOE_QUATS_Q15_FNV1A32);
        q
    })
}

/// A v10 file's routed experts as the expert source of the exact integer forward.
pub struct V10RoutedExperts<'a>(pub &'a UorlV10Model);

impl RoutedExperts for V10RoutedExperts<'_> {
    fn num_experts(&self, block: usize) -> usize {
        if let Some(ref tu) = self.0.tile4_up {
            tu[block].len()
        } else if let Some(ref hu) = self.0.ham2_up {
            hu[block].len()
        } else {
            self.0.e8_up[block].len()
        }
    }

    fn apply(&self, block: usize, eid: usize, w_q15: i64, state: &mut UorlV2State) {
        if let (Some(ref cb), Some(ref tu), Some(ref td)) =
            (&self.0.tile4_codebooks, &self.0.tile4_up, &self.0.tile4_down)
        {
            let up = &tu[block][eid];
            let down = &td[block][eid];
            let mut a = vec![0i32; up.cols];
            int4_from_planes(&state.act_pos, &state.act_neg, &mut a);
            tile4_matvec_up(&cb.up_cb_i8[block], up, &a, &mut state.hidden[..up.rows]);
            let h: Vec<i32> = state.hidden[..up.rows]
                .iter()
                .map(|&v| hidden_magnitude(v))
                .collect();
            tile4_matvec_down_accum(&cb.down_cb_i8[block], down, &h, w_q15, &mut state.expert_out);
        } else if let (Some(ref hu), Some(ref hd)) = (&self.0.ham2_up, &self.0.ham2_down) {
            let up = &hu[block][eid];
            let down = &hd[block][eid];
            let mut a = vec![0i32; up.cols];
            int4_from_planes(&state.act_pos, &state.act_neg, &mut a);
            ham2_matvec_up(up, &a, &mut state.hidden[..up.rows]);
            let h: Vec<i32> = state.hidden[..up.rows]
                .iter()
                .map(|&v| hidden_magnitude(v))
                .collect();
            ham2_matvec_down_accum(down, &h, w_q15, &mut state.expert_out);
        } else {
            let up = &self.0.e8_up[block][eid];
            let down = &self.0.e8_down[block][eid];
            let mut a = vec![0i32; up.cols];
            int4_from_planes(&state.act_pos, &state.act_neg, &mut a);
            e8_matvec_up(up, &a, &mut state.hidden[..up.rows]);
            let h: Vec<i32> = state.hidden[..up.rows]
                .iter()
                .map(|&v| hidden_magnitude(v))
                .collect();
            e8_matvec_down_accum(down, &h, w_q15, &mut state.expert_out);
        }
    }

    fn apply_moe_2i2i(&self, block: usize, moe: &MoE2I2IParams, state: &mut UorlV2State) {
        let d = state.carrier.len();
        let inter = moe.micro_inter as usize;
        let ro_dim = moe.ro_dim as usize;
        let mut a = vec![0i32; d];
        int4_from_planes(&state.act_pos, &state.act_neg, &mut a);
        let h_i8: Vec<i8> = a[..ro_dim].iter().map(|&v| v as i8).collect();
        let route = moe_2i2i_route_q12(&moe.blocks[block], &h_i8);
        let quats = moe_quats_q15();

        let cb_q15 = moe.c_base_q15 as i64;
        let cd_q15 = moe.c_delta_q15 as i64;
        let mut u_base = vec![0i64; inter];
        let mut u_delta = vec![0i64; inter];
        let mut r_base = vec![0i64; d];
        let mut r_delta = vec![0i64; d];

        for k in 0..MOE_2I2I_ACTIVE_K {
            let (i1, i2) = route.pairs[k];
            let w_q15 = route.weights_q15[k] as i64;

            if let (Some(ref cb), Some(ref tu), Some(ref td)) =
                (&self.0.tile4_codebooks, &self.0.tile4_up, &self.0.tile4_down)
            {
                tile4_matvec_acc(&cb.up_cb_i8[block], &tu[block][i1], &a, &mut u_base);
                if cd_q15 != 0 {
                    tile4_matvec_acc(&cb.up_cb_i8[block], &tu[block][120 + i2], &a, &mut u_delta);
                } else {
                    u_delta.fill(0);
                }
                let (_, hqb, hqd) =
                    MoE2I2IExact::rot_up_q15_scaled(quats[i2], &u_base, &u_delta, cb_q15, cd_q15);
                let hqb_i32: Vec<i32> = hqb.iter().map(|&v| v as i32).collect();
                tile4_matvec_down_accum_i64(
                    &cb.down_cb_i8[block],
                    &td[block][i1],
                    &hqb_i32,
                    w_q15,
                    &mut r_base,
                );
                if cd_q15 != 0 {
                    let hqd_i32: Vec<i32> = hqd.iter().map(|&v| v as i32).collect();
                    tile4_matvec_down_accum_i64(
                        &cb.down_cb_i8[block],
                        &td[block][120 + i2],
                        &hqd_i32,
                        w_q15,
                        &mut r_delta,
                    );
                }
            } else if let (Some(ref hu), Some(ref hd)) = (&self.0.ham2_up, &self.0.ham2_down) {
                ham2_matvec_acc_zphi(&hu[block][i1], &a, &mut u_base);
                if cd_q15 != 0 {
                    ham2_matvec_acc_zphi(&hu[block][120 + i2], &a, &mut u_delta);
                } else {
                    u_delta.fill(0);
                }
                let (_, hqb, hqd) =
                    MoE2I2IExact::rot_up_q15_scaled(quats[i2], &u_base, &u_delta, cb_q15, cd_q15);
                let hqb_i32: Vec<i32> = hqb.iter().map(|&v| v as i32).collect();
                let t = ham2_fast_tables();
                for rg in 0..(d >> 2) {
                    let r0 = rg << 2;
                    let acc4 = ham2_rowtile_acc_zphi(t, &hd[block][i1], rg, &hqb_i32);
                    for dr in 0..4 {
                        r_base[r0 + dr] += ((acc4[dr] >> 18) * w_q15) >> 15;
                    }
                }
                if cd_q15 != 0 {
                    let hqd_i32: Vec<i32> = hqd.iter().map(|&v| v as i32).collect();
                    for rg in 0..(d >> 2) {
                        let r0 = rg << 2;
                        let acc4 = ham2_rowtile_acc_zphi(t, &hd[block][120 + i2], rg, &hqd_i32);
                        for dr in 0..4 {
                            r_delta[r0 + dr] += ((acc4[dr] >> 18) * w_q15) >> 15;
                        }
                    }
                }
            } else {
                for r in 0..inter {
                    u_base[r] = e8_row_acc(&self.0.e8_up[block][i1], r, &a);
                    u_delta[r] = if cd_q15 != 0 {
                        e8_row_acc(&self.0.e8_up[block][120 + i2], r, &a)
                    } else {
                        0
                    };
                }
                let (_, hqb, hqd) =
                    MoE2I2IExact::rot_up_q15_scaled(quats[i2], &u_base, &u_delta, cb_q15, cd_q15);
                let hqb_i32: Vec<i32> = hqb.iter().map(|&v| v as i32).collect();
                for i in 0..d {
                    let sb = e8_row_acc(&self.0.e8_down[block][i1], i, &hqb_i32) >> 18;
                    r_base[i] += (sb * w_q15) >> 15;
                }
                if cd_q15 != 0 {
                    let hqd_i32: Vec<i32> = hqd.iter().map(|&v| v as i32).collect();
                    for i in 0..d {
                        let sd = e8_row_acc(&self.0.e8_down[block][120 + i2], i, &hqd_i32) >> 18;
                        r_delta[i] += (sd * w_q15) >> 15;
                    }
                }
            }
        }

        for i in 0..d {
            state.expert_out[i] += ((r_base[i] * cb_q15 + r_delta[i] * cd_q15) >> 15) as i32;
        }
    }
}

impl UorlV10Model {
    /// One exact integer step: the v8 forward with the routed experts read from the E8 planes.
    pub fn forward_step(
        &self,
        state: &mut UorlV2State,
        token_id: u32,
        speaker: SpeakerPhase,
        use_clifford_store: bool,
    ) -> (u32, i32, HopfFiberPointQ30) {
        forward_step_exact_with(
            &self.base,
            &V10RoutedExperts(self),
            state,
            token_id,
            speaker,
            use_clifford_store,
        )
    }

    pub fn new_state(&self) -> UorlV2State {
        UorlV2State::new(&self.base.header)
    }

    /// The 32-token parity probe of spec §7: tokens `(t·173 + 29) mod vocab`, User on even `t`,
    /// Assistant on odd, no Clifford store; `checksum = checksum·6364136223846793005 + pred`
    /// (wrapping) from `V10_PARITY_SEED`.
    pub fn parity_probe(&self) -> u64 {
        let vocab = self.base.header.vocab_size as usize;
        let mut state = self.new_state();
        let mut checksum = V10_PARITY_SEED;
        for t in 0..32usize {
            let tok = ((t * 173 + 29) % vocab) as u32;
            let phase = if t & 1 == 0 {
                SpeakerPhase::User
            } else {
                SpeakerPhase::Assistant
            };
            let (pred, _, _) = self.forward_step(&mut state, tok, phase, false);
            checksum = checksum
                .wrapping_mul(6364136223846793005)
                .wrapping_add(pred as u64);
        }
        checksum
    }
}

// ---------------------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), for `tokenizer_sha256`
// ---------------------------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher (`O(1)` RAM for multi-GB `.uort` shards).
#[derive(Clone)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    fn compress_block(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for t in 0..16 {
            w[t] = u32::from_be_bytes(block[4 * t..4 * t + 4].try_into().unwrap());
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[t])
                .wrapping_add(w[t]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (i, v) in [a, b, c, d, e, f, g, hh].iter().enumerate() {
            h[i] = h[i].wrapping_add(*v);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress_block(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress_block(&mut self.state, blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            Self::compress_block(&mut self.state, &blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        Self::compress_block(&mut self.state, &blk);
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&self.state[i].to_be_bytes());
        }
        out
    }

    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    Sha256Hasher::digest(data)
}

pub fn sha256_hex(data: &[u8]) -> String {
    sha256(data).iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests;
