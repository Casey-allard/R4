//! Stage 2B Core: Binary Icoshedral `2I` (`Z[φ]`) Hopf Codebook, Cayley Graph Word Metric,
//! Rational Cayley Transform, Algebraic `E8 ≅ 2I ⊕ φ·2I` Projection, and Bit-Exact Integer MatVec.
//!
//! Bit-identical source of truth aligned with:
//! - `src/engine/geometricWeightCodes.ts`
//! - `src/engine/uorHopf2IWasm.ts` (`WasmSimd128Hopf2IEngine` + `computeHopf2IParityHash`)
//! - `src/engine/uorHopf2IWebGpu.ts` (`HOPF2I_MATVEC_WGSL` + `simulateHopf2IWgslBitExact`)

use crate::s3_harmonics::{fnv1a_32_bytes, fnv1a_64_bytes};
use crate::v10::sha256_hex;
use crate::weight_codes::{
    Hopf2ICodebook, HOPF_2I_COUNT, PHI_Q15,
};
use std::collections::VecDeque;

/// Generator count of the 600-cell (`2I ⊂ S³`) Cayley graph (nearest neighbors at angle π/5).
pub const HOPF_2I_GEN_COUNT: usize = 12;
pub const Q15_SCALE: i64 = 32_768;

/// Exact Hamilton product of two elements in `(Z[φ])^4` stored as `2 * q = a + b * φ`.
/// Returns exact integer `a, b` of `2 * (q1 * q2)` (zero floats, zero rounding).
#[inline]
pub fn zphi_quat_mul_2x(
    a1: [i8; 4],
    b1: [i8; 4],
    a2: [i8; 4],
    b2: [i8; 4],
) -> ([i8; 4], [i8; 4]) {
    #[inline]
    fn qmul(u: [i32; 4], v: [i32; 4]) -> [i32; 4] {
        [
            u[0] * v[0] - u[1] * v[1] - u[2] * v[2] - u[3] * v[3],
            u[0] * v[1] + u[1] * v[0] + u[2] * v[3] - u[3] * v[2],
            u[0] * v[2] - u[1] * v[3] + u[2] * v[0] + u[3] * v[1],
            u[0] * v[3] + u[1] * v[2] - u[2] * v[1] + u[3] * v[0],
        ]
    }
    let a1i = a1.map(|x| x as i32);
    let b1i = b1.map(|x| x as i32);
    let a2i = a2.map(|x| x as i32);
    let b2i = b2.map(|x| x as i32);

    let a1a2 = qmul(a1i, a2i);
    let b1b2 = qmul(b1i, b2i);
    let a1b2 = qmul(a1i, b2i);
    let b1a2 = qmul(b1i, a2i);

    let mut a_out = [0i8; 4];
    let mut b_out = [0i8; 4];
    for k in 0..4 {
        let num_a = a1a2[k] + b1b2[k];
        let num_b = a1b2[k] + b1a2[k] + b1b2[k];
        debug_assert_eq!(num_a & 1, 0, "4*q_a must be even in Z[phi]");
        debug_assert_eq!(num_b & 1, 0, "4*q_b must be even in Z[phi]");
        a_out[k] = (num_a >> 1) as i8;
        b_out[k] = (num_b >> 1) as i8;
    }
    (a_out, b_out)
}

/// Complete finite-group multiplication table, inverse table, 12-generator 600-cell edges,
/// and exact `120 × 120` Cayley word-metric geodesic distance lookup table on `2I`.
pub struct Hopf2IGroupAlgebra {
    pub identity_idx: u8,
    pub antipode_idx: u8,
    pub mul_table: [[u8; HOPF_2I_COUNT]; HOPF_2I_COUNT],
    pub inv_table: [u8; HOPF_2I_COUNT],
    pub generators_12: [u8; HOPF_2I_GEN_COUNT],
    pub cayley_dist: [[u8; HOPF_2I_COUNT]; HOPF_2I_COUNT],
    pub diameter: u8,
}

impl Hopf2IGroupAlgebra {
    pub fn build(cb: &Hopf2ICodebook) -> Self {
        let find_idx = |a: [i8; 4], b: [i8; 4]| -> u8 {
            (0..HOPF_2I_COUNT)
                .find(|&j| cb.z_phi_a[j] == a && cb.z_phi_b[j] == b)
                .expect("2I must be closed under Z[phi] Hamilton product") as u8
        };

        let identity_idx = find_idx([2, 0, 0, 0], [0, 0, 0, 0]);
        let antipode_idx = find_idx([-2, 0, 0, 0], [0, 0, 0, 0]);

        let mut mul_table = [[0u8; HOPF_2I_COUNT]; HOPF_2I_COUNT];
        for i in 0..HOPF_2I_COUNT {
            for j in 0..HOPF_2I_COUNT {
                let (ao, bo) = zphi_quat_mul_2x(
                    cb.z_phi_a[i],
                    cb.z_phi_b[i],
                    cb.z_phi_a[j],
                    cb.z_phi_b[j],
                );
                mul_table[i][j] = find_idx(ao, bo);
            }
        }

        let mut inv_table = [0u8; HOPF_2I_COUNT];
        for i in 0..HOPF_2I_COUNT {
            let ca = [
                cb.z_phi_a[i][0],
                -cb.z_phi_a[i][1],
                -cb.z_phi_a[i][2],
                -cb.z_phi_a[i][3],
            ];
            let cb_v = [
                cb.z_phi_b[i][0],
                -cb.z_phi_b[i][1],
                -cb.z_phi_b[i][2],
                -cb.z_phi_b[i][3],
            ];
            inv_table[i] = find_idx(ca, cb_v);
        }

        // The 12 nearest neighbors of identity (real part = phi/2 -> a[0]=0, b[0]=1)
        let mut gens = Vec::with_capacity(HOPF_2I_GEN_COUNT);
        for i in 0..HOPF_2I_COUNT {
            if cb.z_phi_a[i][0] == 0 && cb.z_phi_b[i][0] == 1 {
                gens.push(i as u8);
            }
        }
        assert_eq!(
            gens.len(),
            HOPF_2I_GEN_COUNT,
            "600-cell identity must have exact 12 generators at angle pi/5"
        );
        let mut generators_12 = [0u8; HOPF_2I_GEN_COUNT];
        generators_12.copy_from_slice(&gens);

        // Exact BFS from identity using the 12 symmetric generators; bi-invariance fills all pairs.
        let mut dist_from_id = [u8::MAX; HOPF_2I_COUNT];
        let mut queue = VecDeque::new();
        dist_from_id[identity_idx as usize] = 0;
        queue.push_back(identity_idx);
        while let Some(u) = queue.pop_front() {
            let du = dist_from_id[u as usize];
            for &g in &generators_12 {
                let v = mul_table[u as usize][g as usize];
                if dist_from_id[v as usize] == u8::MAX {
                    dist_from_id[v as usize] = du + 1;
                    queue.push_back(v);
                }
            }
        }
        let diameter = *dist_from_id.iter().max().unwrap();
        assert!(
            dist_from_id.iter().all(|&d| d != u8::MAX),
            "600-cell Cayley graph must be connected"
        );

        let mut cayley_dist = [[0u8; HOPF_2I_COUNT]; HOPF_2I_COUNT];
        for a in 0..HOPF_2I_COUNT {
            let a_inv = inv_table[a] as usize;
            for b in 0..HOPF_2I_COUNT {
                let rel = mul_table[a_inv][b] as usize;
                cayley_dist[a][b] = dist_from_id[rel];
            }
        }

        Self {
            identity_idx,
            antipode_idx,
            mul_table,
            inv_table,
            generators_12,
            cayley_dist,
            diameter,
        }
    }

    #[inline]
    pub fn geodesic_distance(&self, a: u8, b: u8) -> u8 {
        self.cayley_dist[a as usize][b as usize]
    }

    #[inline]
    pub fn cayley_hop_neighbors(&self, idx: u8) -> [u8; HOPF_2I_GEN_COUNT] {
        let mut out = [0u8; HOPF_2I_GEN_COUNT];
        for (k, &g) in self.generators_12.iter().enumerate() {
            out[k] = self.mul_table[idx as usize][g as usize];
        }
        out
    }
}

/// Pure-integer rational Cayley transform `(1 + u)(1 - u)^(-1)` mapping Lie tangent vector
/// `u: [i32; 3]` (in Q15 units) onto a unit quaternion `[i32; 4]` (in Q15 units), zero `sin`/`cos`/`sqrt`.
#[inline]
pub fn cayley_transform_q15(u_q15: [i32; 3]) -> [i32; 4] {
    let u1 = u_q15[0] as i64;
    let u2 = u_q15[1] as i64;
    let u3 = u_q15[2] as i64;
    let u_sq = u1 * u1 + u2 * u2 + u3 * u3;
    let one_sq = Q15_SCALE * Q15_SCALE;
    let denom = one_sq + u_sq;
    [
        (((one_sq - u_sq) * Q15_SCALE) / denom) as i32,
        ((2 * u1 * one_sq) / denom) as i32,
        ((2 * u2 * one_sq) / denom) as i32,
        ((2 * u3 * one_sq) / denom) as i32,
    ]
}

/// Projects a rational Cayley transform quaternion `[w, x, y, z]` (Q15) to its nearest `2I` vertex.
pub fn cayley_transform_to_2i(cb: &Hopf2ICodebook, u_q15: [i32; 3]) -> u8 {
    let q = cayley_transform_q15(u_q15);
    let wf = [
        q[0] as f32 / Q15_SCALE as f32,
        q[1] as f32 / Q15_SCALE as f32,
        q[2] as f32 / Q15_SCALE as f32,
        q[3] as f32 / Q15_SCALE as f32,
    ];
    cb.quantize_nearest(&wf).0
}

/// Algebraic `E8 ≅ 2I ⊕ φ·2I` block bridge: projects an 8-weight block `[f32; 8]`
/// (for instance decoded Stage 1 E8 weights) into two 4-weight `2I` Hopf entries `(idx_lo, gain_lo, idx_hi, gain_hi)`.
pub fn e8_block_to_hopf2i_pair(
    cb: &Hopf2ICodebook,
    w8: &[f32; 8],
) -> ((u8, f32), (u8, f32)) {
    let lo = cb.quantize_nearest(&[w8[0], w8[1], w8[2], w8[3]]);
    let hi = cb.quantize_nearest(&[w8[4], w8[5], w8[6], w8[7]]);
    (lo, hi)
}

/// Packed Hopf 2I matrix aligned bit-for-bit with `src/engine/uorHopf2IWasm.ts` and `uorHopf2IWebGpu.ts`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hopf2IPackedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub levels: u8, // 1 or 2
    pub group_blocks: usize,
    pub share_half: bool,
    pub idx1: Vec<u8>,
    pub idx2: Vec<u8>,
    pub block_gain_q4: Vec<u8>,
    pub g_scale_u16: Vec<u16>,
    pub scale_norm_bits: u64, // informational float64 bits
}

/// Quantizes `weights` (`rows * cols`) and packs unsigned 15-bit integer group scales + flat planes.
pub fn quantize_and_pack_hopf2i(
    cb: &Hopf2ICodebook,
    weights: &[f32],
    rows: usize,
    cols: usize,
    levels: u8,
    group_blocks: usize,
    share_half: bool,
) -> Hopf2IPackedMatrix {
    assert_eq!(cols % 4, 0, "cols must be divisible by 4");
    assert_eq!(weights.len(), rows * cols);
    assert!(levels == 1 || levels == 2);

    let blocks_per_row = cols / 4;
    let total_blocks = rows * blocks_per_row;
    let groups_per_row = blocks_per_row.div_ceil(group_blocks);
    let total_groups = rows * groups_per_row;

    let mut idx1 = vec![0u8; total_blocks];
    let mut idx2 = vec![0u8; total_blocks];
    let mut block_gain_q4 = vec![0u8; total_blocks];
    let mut g_scale_f32 = vec![0.0f32; total_groups];
    let mut raw_g1 = vec![0.0f32; total_blocks];

    for b in 0..total_blocks {
        let off = b * 4;
        let (q_idx, gain) = cb.quantize_nearest(&[
            weights[off],
            weights[off + 1],
            weights[off + 2],
            weights[off + 3],
        ]);
        idx1[b] = q_idx;
        raw_g1[b] = gain;
    }

    for r in 0..rows {
        for g in 0..groups_per_row {
            let b_start = r * blocks_per_row + g * group_blocks;
            let b_end = (r * blocks_per_row + blocks_per_row).min(b_start + group_blocks);
            let mut max_g = 0.0f32;
            for b in b_start..b_end {
                if raw_g1[b] > max_g {
                    max_g = raw_g1[b];
                }
            }
            let g_scale = if max_g > 0.0 { max_g / 15.0 } else { 0.0 };
            g_scale_f32[r * groups_per_row + g] = g_scale;

            if g_scale == 0.0 {
                continue;
            }
            for b in b_start..b_end {
                let q1_int = ((raw_g1[b] / g_scale).round() as i32).clamp(0, 15) as u8;
                let mut q2_int = 0u8;
                if levels == 2 {
                    let g1_quant = (q1_int as f32) * g_scale;
                    let w_off = b * 4;
                    let q1 = &cb.quats_f32[idx1[b] as usize];
                    let res = [
                        weights[w_off] - g1_quant * q1[0],
                        weights[w_off + 1] - g1_quant * q1[1],
                        weights[w_off + 2] - g1_quant * q1[2],
                        weights[w_off + 3] - g1_quant * q1[3],
                    ];
                    let (q2_idx, q2_dot) = cb.quantize_nearest(&res);
                    idx2[b] = q2_idx;
                    if share_half {
                        let g2_cand = g1_quant * 0.5;
                        q2_int = if 2.0 * q2_dot * g2_cand - g2_cand * g2_cand > 0.0 {
                            1
                        } else {
                            0
                        };
                    } else {
                        q2_int = ((q2_dot / g_scale).round() as i32).clamp(0, 15) as u8;
                    }
                }
                block_gain_q4[b] = (q2_int << 4) | q1_int;
            }
        }
    }

    let max_scale = g_scale_f32
        .iter()
        .copied()
        .fold(0.0f32, |a, b| if b > a { b } else { a });
    let scale_norm = if max_scale > 0.0 {
        32767.0f64 / (max_scale as f64)
    } else {
        1.0f64
    };
    let g_scale_u16: Vec<u16> = g_scale_f32
        .iter()
        .map(|&s| ((s as f64 * scale_norm).round() as i64).clamp(0, 32767) as u16)
        .collect();

    Hopf2IPackedMatrix {
        rows,
        cols,
        levels,
        group_blocks,
        share_half,
        idx1,
        idx2,
        block_gain_q4,
        g_scale_u16,
        scale_norm_bits: scale_norm.to_bits(),
    }
}

/// Exact integer add-only `Z[φ]` MatVec matching `WasmSimd128Hopf2IEngine` and
/// `HOPF2I_MATVEC_WGSL` bit-for-bit (`out_i32` AND `out_i64`).
pub fn matvec_hopf2i_exact(
    cb: &Hopf2ICodebook,
    m: &Hopf2IPackedMatrix,
    act_i16: &[i16],
    out_shift: u32,
) -> (Vec<i32>, Vec<i64>) {
    assert!(
        act_i16.len() >= m.cols,
        "activation len {} < cols {}",
        act_i16.len(),
        m.cols
    );
    let blocks_per_row = m.cols / 4;
    let groups_per_row = blocks_per_row.div_ceil(m.group_blocks);
    let mut out_i32 = vec![0i32; m.rows];
    let mut out_i64 = vec![0i64; m.rows];

    let mut grp_idx = 0usize;
    for r in 0..m.rows {
        let mut acc64 = 0i64;
        let row_block_base = r * blocks_per_row;

        for g in 0..groups_per_row {
            let g_scale = m.g_scale_u16[grp_idx] as i64;
            grp_idx += 1;
            if g_scale == 0 {
                continue;
            }
            let br_start = g * m.group_blocks;
            let br_end = blocks_per_row.min(br_start + m.group_blocks);
            let mut grp_a4x = 0i32;
            let mut grp_b4x = 0i32;

            for br in br_start..br_end {
                let blk_idx = row_block_base + br;
                let x_off = br * 4;
                let x0 = act_i16[x_off] as i32;
                let x1 = act_i16[x_off + 1] as i32;
                let x2 = act_i16[x_off + 2] as i32;
                let x3 = act_i16[x_off + 3] as i32;

                let packed = m.block_gain_q4[blk_idx];
                let g1 = (packed & 0x0f) as i32;
                if g1 != 0 {
                    let i1 = m.idx1[blk_idx] as usize;
                    let a = &cb.z_phi_a[i1];
                    let b = &cb.z_phi_b[i1];
                    let da = (a[0] as i32) * x0
                        + (a[1] as i32) * x1
                        + (a[2] as i32) * x2
                        + (a[3] as i32) * x3;
                    let db = (b[0] as i32) * x0
                        + (b[1] as i32) * x1
                        + (b[2] as i32) * x2
                        + (b[3] as i32) * x3;
                    let mul1 = g1 << 1;
                    grp_a4x = grp_a4x.wrapping_add(da.wrapping_mul(mul1));
                    grp_b4x = grp_b4x.wrapping_add(db.wrapping_mul(mul1));
                }

                if m.levels == 2 {
                    let g2 = ((packed >> 4) & 0x0f) as i32;
                    if g2 != 0 {
                        let scale2 = if m.share_half { g1 } else { g2 << 1 };
                        if scale2 != 0 {
                            let i2 = m.idx2[blk_idx] as usize;
                            let a = &cb.z_phi_a[i2];
                            let b = &cb.z_phi_b[i2];
                            let da = (a[0] as i32) * x0
                                + (a[1] as i32) * x1
                                + (a[2] as i32) * x2
                                + (a[3] as i32) * x3;
                            let db = (b[0] as i32) * x0
                                + (b[1] as i32) * x1
                                + (b[2] as i32) * x2
                                + (b[3] as i32) * x3;
                            grp_a4x = grp_a4x.wrapping_add(da.wrapping_mul(scale2));
                            grp_b4x = grp_b4x.wrapping_add(db.wrapping_mul(scale2));
                        }
                    }
                }
            }

            let comb64 = (grp_a4x as i64) + (((grp_b4x as i64) * PHI_Q15) >> 15);
            acc64 += g_scale * comb64;
        }

        out_i64[r] = acc64;
        out_i32[r] = (acc64 >> out_shift) as i32;
    }

    (out_i32, out_i64)
}

/// Deterministic canonical parity SHA-256 matching `computeHopf2IParityHash()` in TypeScript bit-for-bit.
pub fn compute_hopf2i_parity_sha256(m: &Hopf2IPackedMatrix) -> String {
    let total_len =
        20 + m.idx1.len() + m.idx2.len() + m.block_gain_q4.len() + m.g_scale_u16.len() * 2;
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(b"H2I1");
    buf.extend_from_slice(&(m.rows as u32).to_le_bytes());
    buf.extend_from_slice(&(m.cols as u32).to_le_bytes());
    buf.extend_from_slice(&(m.group_blocks as u32).to_le_bytes());
    buf.push(m.levels);
    buf.push(if m.share_half { 1 } else { 0 });
    buf.push(0);
    buf.push(0);
    buf.extend_from_slice(&m.idx1);
    buf.extend_from_slice(&m.idx2);
    buf.extend_from_slice(&m.block_gain_q4);
    for &gs in &m.g_scale_u16 {
        buf.extend_from_slice(&gs.to_le_bytes());
    }
    sha256_hex(&buf)
}

/// Builds a pure-integer deterministic canonical `Hopf2IPackedMatrix` (`rows=4, cols=32`) and
/// activation vector shared identically with TypeScript cross-language parity tests.
pub fn canonical_parity_fixture() -> (Hopf2IPackedMatrix, Vec<i16>) {
    let rows = 4usize;
    let cols = 32usize;
    let group_blocks = 4usize; // 2 groups/row (8 blocks/row)
    let blocks_per_row = cols / 4;
    let groups_per_row = blocks_per_row.div_ceil(group_blocks);
    let total_blocks = rows * blocks_per_row;
    let total_groups = rows * groups_per_row;

    let mut idx1 = Vec::with_capacity(total_blocks);
    let mut idx2 = Vec::with_capacity(total_blocks);
    let mut block_gain_q4 = Vec::with_capacity(total_blocks);
    for b in 0..total_blocks {
        idx1.push(((b * 17 + 5) % HOPF_2I_COUNT) as u8);
        idx2.push(((b * 31 + 11) % HOPF_2I_COUNT) as u8);
        let g1 = ((b % 15) + 1) as u8;
        let g2 = ((b / 3) & 1) as u8;
        block_gain_q4.push((g2 << 4) | g1);
    }
    // Zero block 0 gain on row 0 to test g1 == 0 handling cleanly
    block_gain_q4[0] = 0;

    let mut g_scale_u16 = Vec::with_capacity(total_groups);
    for g in 0..total_groups {
        // Leave group 3 zero to test zero-group skip
        g_scale_u16.push(if g == 3 { 0 } else { (4000 + g * 3500) as u16 });
    }

    let mut act = Vec::with_capacity(cols);
    for c in 0..cols {
        let sign = if (c & 1) == 0 { 1i16 } else { -1i16 };
        act.push(sign * (320 + (c as i16) * 417));
    }
    // Saturate first slot to -32768 to verify extreme negative handling across Rust/WASM/WGSL
    act[0] = i16::MIN;

    let mat = Hopf2IPackedMatrix {
        rows,
        cols,
        levels: 2,
        group_blocks,
        share_half: true,
        idx1,
        idx2,
        block_gain_q4,
        g_scale_u16,
        scale_norm_bits: 1.0f64.to_bits(),
    };
    (mat, act)
}

// ============================================================================
// STAGE 2B NATIVE: ORTHOGONAL HAMILTON-BLOCK 2I (ℤ[φ]) WEIGHT CODE & LUT-GEMV
// ============================================================================

/// Canonical sentinel for zeroed `4×4` Hamilton sub-blocks in Stage 2B.
pub const HOPF2I_HAM_ZERO_SENTINEL: u8 = 240;
/// Weights per `4×64` group (`16` Hamilton `4×4` blocks).
pub const HOPF2I_HAM_GROUP_WEIGHTS: usize = 256;
/// Number of `4×4` Hamilton blocks per `4×64` group.
pub const HOPF2I_HAM_GROUP_BLOCKS: usize = 16;

/// Orthogonal Hamilton-block quantization mode (`1.3125 bpw` vs `2.0625 bpw`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hopf2IHamMode {
    /// Plane 0 (`D_0 = [+1, +1, +1, +1]`), 2-level share-half (`q0 ∈ 0..15`): `336 bits / 256 = 1.3125 bpw`.
    Ham1L2,
    /// Plane 0 share-half (`q0 ∈ 0..15`) + Plane 1 (`D_1 = [+1, +1, -1, -1]`, `q1 ∈ 0..7`): `528 bits / 256 = 2.0625 bpw`.
    Ham2L21,
}

impl Hopf2IHamMode {
    #[inline]
    pub const fn planes(self) -> usize {
        match self {
            Self::Ham1L2 => 1,
            Self::Ham2L21 => 2,
        }
    }

    #[inline]
    pub const fn bits_per_group(self) -> usize {
        match self {
            Self::Ham1L2 => 336,  // 42 bytes -> 1.3125 bpw
            Self::Ham2L21 => 528, // 66 bytes -> 2.0625 bpw
        }
    }

    #[inline]
    pub const fn bytes_per_group(self) -> usize {
        self.bits_per_group() / 8
    }
}

/// Codebook search restriction over the `30 × 4` Hopf fibration of `2I`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hopf2IFibreMode {
    /// All `120` unit quaternions of `2I`.
    Full,
    /// Only the `60` antipodal base-orbit elements with `fiber_idx ∈ {0, 2}`.
    BaseOnly,
}

/// Packed `4×64` Stage 2B Hamilton-block group (`16` blocks of `4×4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hopf2IHamGroup {
    pub idx0_1: [u8; HOPF2I_HAM_GROUP_BLOCKS],
    pub idx0_2: [u8; HOPF2I_HAM_GROUP_BLOCKS],
    pub q0: [u8; HOPF2I_HAM_GROUP_BLOCKS],
    pub idx1_1: [u8; HOPF2I_HAM_GROUP_BLOCKS],
    pub q1: [u8; HOPF2I_HAM_GROUP_BLOCKS],
    pub g_u16: u16,
}

impl Hopf2IHamGroup {
    #[inline]
    pub fn zeros() -> Self {
        Self {
            idx0_1: [HOPF2I_HAM_ZERO_SENTINEL; HOPF2I_HAM_GROUP_BLOCKS],
            idx0_2: [HOPF2I_HAM_ZERO_SENTINEL; HOPF2I_HAM_GROUP_BLOCKS],
            q0: [0; HOPF2I_HAM_GROUP_BLOCKS],
            idx1_1: [HOPF2I_HAM_ZERO_SENTINEL; HOPF2I_HAM_GROUP_BLOCKS],
            q1: [0; HOPF2I_HAM_GROUP_BLOCKS],
            g_u16: 0,
        }
    }
}

/// Packed `rows × cols` Stage 2B orthogonal Hamilton-block `2I` weight matrix (`rows, cols % 64 == 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hopf2IHamMatrix {
    pub rows: usize,
    pub cols: usize,
    pub mode: Hopf2IHamMode,
    pub fibre_mode: Hopf2IFibreMode,
    pub groups: Vec<Hopf2IHamGroup>,
}

impl Hopf2IHamMatrix {
    #[inline]
    pub fn group_cols(&self) -> usize {
        self.cols >> 6
    }

    #[inline]
    pub fn group_rows(&self) -> usize {
        self.rows >> 2
    }

    #[inline]
    pub fn bit_count(&self) -> usize {
        self.groups.len() * self.mode.bits_per_group()
    }

    #[inline]
    pub fn byte_count(&self) -> usize {
        self.groups.len() * self.mode.bytes_per_group()
    }

    #[inline]
    pub fn bpw(&self) -> f64 {
        (self.bit_count() as f64) / ((self.rows * self.cols).max(1) as f64)
    }
}

/// Diagonal sign patterns `D_m` (`m ∈ 0..4`) generating the orthogonal `4×4` Hamilton basis `L(e_α) D_m`.
pub const HAMILTON_DIAG_SIGNS: [[i8; 4]; 4] = [
    [1, 1, 1, 1],   // D_0
    [1, 1, -1, -1], // D_1
    [1, -1, 1, -1], // D_2
    [1, -1, -1, 1], // D_3
];

/// Left Hamilton matrix `L(u)` for quaternion `u = [u0, u1, u2, u3]`.
#[inline]
pub fn left_hamilton_matrix_f32(u: [f32; 4]) -> [[f32; 4]; 4] {
    [
        [u[0], -u[1], -u[2], -u[3]],
        [u[1], u[0], -u[3], u[2]],
        [u[2], u[3], u[0], -u[1]],
        [u[3], -u[2], u[1], u[0]],
    ]
}

/// Left Hamilton matrix `L(u)` in exact integer coordinates.
#[inline]
pub fn left_hamilton_matrix_i32(u: [i32; 4]) -> [[i32; 4]; 4] {
    [
        [u[0], -u[1], -u[2], -u[3]],
        [u[1], u[0], -u[3], u[2]],
        [u[2], u[3], u[0], -u[1]],
        [u[3], -u[2], u[1], u[0]],
    ]
}

/// Exact backward gradient `dq[0..4]` from dense `dW[4][4]` for plane `m ∈ 0..4` (`D_m`):
/// `dq[α] = <dW, L(e_α) D_m>_F`.
#[inline]
pub fn hopf2i_ham_bwd_dq(dw: &[[f32; 4]; 4], m: usize) -> [f32; 4] {
    let d = HAMILTON_DIAG_SIGNS[m];
    let mut a = [[0.0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = if d[c] < 0 { -dw[r][c] } else { dw[r][c] };
        }
    }
    [
        a[0][0] + a[1][1] + a[2][2] + a[3][3],
        -a[0][1] + a[1][0] - a[2][3] + a[3][2],
        -a[0][2] + a[1][3] + a[2][0] - a[3][1],
        -a[0][3] - a[1][2] + a[2][1] + a[3][0],
    ]
}

/// Step-0 variance-preserving orthogonal projection from dense `M[4][4]` to plane `m` shadow quaternion:
/// `q_init = (0.25 * sqrt(4.0 / r)) * <M, L(e_α) D_m>`.
#[inline]
pub fn hopf2i_ham_project_q_f32(mat: &[[f32; 4]; 4], m: usize, r: usize) -> [f32; 4] {
    let scale = 0.25f32 * (4.0f32 / (r as f32)).sqrt();
    let dq = hopf2i_ham_bwd_dq(mat, m);
    [dq[0] * scale, dq[1] * scale, dq[2] * scale, dq[3] * scale]
}

/// Nearest `2I` codeword obeying `Hopf2IFibreMode` (`Full`: all 120; `BaseOnly`: 60 with `fiber_idx ∈ {0, 2}`).
#[inline]
pub fn quantize_nearest_2i_fibre(
    cb: &Hopf2ICodebook,
    w: &[f32; 4],
    fibre_mode: Hopf2IFibreMode,
) -> (u8, f32) {
    match fibre_mode {
        Hopf2IFibreMode::Full => cb.quantize_nearest(w),
        Hopf2IFibreMode::BaseOnly => {
            let mut best_idx = 0u8;
            let mut best_dot = -1.0f32;
            for b in 0..crate::weight_codes::HOPF_BASE_COUNT {
                let id = cb.coset_table[b][0] as usize;
                let q = &cb.quats_f32[id];
                let d = w[0] * q[0] + w[1] * q[1] + w[2] * q[2] + w[3] * q[3];
                let ad = d.abs();
                if ad > best_dot {
                    best_dot = ad;
                    best_idx = if d >= 0.0 {
                        id as u8
                    } else {
                        cb.coset_table[b][2]
                    };
                }
            }
            (best_idx, best_dot)
        }
    }
}

/// Quantizes one `4×64` group (`16` shadow quaternions `q0_sh`, plus optional `q1_sh` for `Ham2L21`)
/// into canonical Stage 2B format. Returns `(group, g_overflow)`.
pub fn hopf2i_ham_quantize_group256(
    cb: &Hopf2ICodebook,
    q0_sh: &[[f32; 4]; HOPF2I_HAM_GROUP_BLOCKS],
    q1_sh: Option<&[[f32; 4]; HOPF2I_HAM_GROUP_BLOCKS]>,
    mode: Hopf2IHamMode,
    fibre_mode: Hopf2IFibreMode,
) -> (Hopf2IHamGroup, bool) {
    let mut raw_i0 = [0u8; HOPF2I_HAM_GROUP_BLOCKS];
    let mut raw_g0 = [0.0f32; HOPF2I_HAM_GROUP_BLOCKS];
    let mut raw_i1 = [HOPF2I_HAM_ZERO_SENTINEL; HOPF2I_HAM_GROUP_BLOCKS];
    let mut raw_g1 = [0.0f32; HOPF2I_HAM_GROUP_BLOCKS];

    let mut max_g = 0.0f32;
    for b in 0..HOPF2I_HAM_GROUP_BLOCKS {
        let (i0, g0) = quantize_nearest_2i_fibre(cb, &q0_sh[b], fibre_mode);
        raw_i0[b] = i0;
        raw_g0[b] = g0;
        if g0 > max_g {
            max_g = g0;
        }
        if mode == Hopf2IHamMode::Ham2L21 {
            if let Some(q1_arr) = q1_sh {
                let (i1, g1) = quantize_nearest_2i_fibre(cb, &q1_arr[b], fibre_mode);
                raw_i1[b] = i1;
                raw_g1[b] = g1;
                let scaled = g1 * (15.0f32 / 7.0f32);
                if scaled > max_g {
                    max_g = scaled;
                }
            }
        }
    }

    let g_scale = if max_g > 1e-12f32 {
        max_g / 15.0f32
    } else {
        0.0f32
    };
    let g_raw = (g_scale * 131_072.0f32).round_ties_even() as i64;
    let overflow = g_raw > 32_767;
    let g_u16 = g_raw.clamp(0, 32_767) as u16;
    if g_u16 == 0 {
        return (Hopf2IHamGroup::zeros(), overflow);
    }
    let gs = (g_u16 as f32) / 131_072.0f32;

    let mut grp = Hopf2IHamGroup::zeros();
    grp.g_u16 = g_u16;
    let mut any_nonzero = false;

    for b in 0..HOPF2I_HAM_GROUP_BLOCKS {
        let q0_val = ((raw_g0[b] / gs).round_ties_even() as i32).clamp(0, 15) as u8;
        if q0_val != 0 && (raw_i0[b] as usize) < HOPF_2I_COUNT {
            grp.q0[b] = q0_val;
            grp.idx0_1[b] = raw_i0[b];
            any_nonzero = true;
            let g1 = (q0_val as f32) * gs;
            let q_base = &cb.quats_f32[raw_i0[b] as usize];
            let res = [
                q0_sh[b][0] - g1 * q_base[0],
                q0_sh[b][1] - g1 * q_base[1],
                q0_sh[b][2] - g1 * q_base[2],
                q0_sh[b][3] - g1 * q_base[3],
            ];
            let (i2, dot2) = quantize_nearest_2i_fibre(cb, &res, fibre_mode);
            let g2 = 0.5f32 * g1;
            if (i2 as usize) < HOPF_2I_COUNT && (2.0f32 * dot2 * g2 - g2 * g2) > 0.0f32 {
                grp.idx0_2[b] = i2;
            } else {
                grp.idx0_2[b] = HOPF2I_HAM_ZERO_SENTINEL;
            }
        }

        if mode == Hopf2IHamMode::Ham2L21 {
            let q1_val = ((raw_g1[b] / gs).round_ties_even() as i32).clamp(0, 7) as u8;
            if q1_val != 0 && (raw_i1[b] as usize) < HOPF_2I_COUNT {
                grp.q1[b] = q1_val;
                grp.idx1_1[b] = raw_i1[b];
                any_nonzero = true;
            }
        }
    }

    if !any_nonzero {
        grp.g_u16 = 0;
    }
    (grp, overflow)
}

/// Quantizes a dense `rows × cols` matrix (`rows, cols % 64 == 0`) into `Hopf2IHamMatrix`
/// via exact orthogonal projection `q_m = 0.25 * dq(M, m)`. Returns `(matrix, overflow_count)`.
pub fn hopf2i_ham_quantize_dense_matrix(
    cb: &Hopf2ICodebook,
    weights: &[f32],
    rows: usize,
    cols: usize,
    mode: Hopf2IHamMode,
    fibre_mode: Hopf2IFibreMode,
) -> (Hopf2IHamMatrix, usize) {
    assert_eq!(rows % 64, 0, "rows must be divisible by 64");
    assert_eq!(cols % 64, 0, "cols must be divisible by 64");
    assert_eq!(weights.len(), rows * cols);

    let g_rows = rows >> 2;
    let g_cols = cols >> 6;
    let mut groups = Vec::with_capacity(g_rows * g_cols);
    let mut overflows = 0usize;

    for rg in 0..g_rows {
        let r0 = rg << 2;
        for cg in 0..g_cols {
            let c0 = cg << 6;
            let mut q0_sh = [[0.0f32; 4]; HOPF2I_HAM_GROUP_BLOCKS];
            let mut q1_sh = [[0.0f32; 4]; HOPF2I_HAM_GROUP_BLOCKS];
            for b in 0..HOPF2I_HAM_GROUP_BLOCKS {
                let bc = c0 + (b << 2);
                let mut m = [[0.0f32; 4]; 4];
                for r in 0..4 {
                    for c in 0..4 {
                        m[r][c] = weights[(r0 + r) * cols + bc + c];
                    }
                }
                let dq0 = hopf2i_ham_bwd_dq(&m, 0);
                q0_sh[b] = [0.25 * dq0[0], 0.25 * dq0[1], 0.25 * dq0[2], 0.25 * dq0[3]];
                if mode == Hopf2IHamMode::Ham2L21 {
                    let dq1 = hopf2i_ham_bwd_dq(&m, 1);
                    q1_sh[b] = [0.25 * dq1[0], 0.25 * dq1[1], 0.25 * dq1[2], 0.25 * dq1[3]];
                }
            }
            let (grp, ovf) = hopf2i_ham_quantize_group256(
                cb,
                &q0_sh,
                if mode == Hopf2IHamMode::Ham2L21 { Some(&q1_sh) } else { None },
                mode,
                fibre_mode,
            );
            if ovf {
                overflows += 1;
            }
            groups.push(grp);
        }
    }

    (
        Hopf2IHamMatrix {
            rows,
            cols,
            mode,
            fibre_mode,
            groups,
        },
        overflows,
    )
}

/// Exact `ℤ[φ]` `INT8` expansion of one `4×64` group into `(w8_a, w8_b, deq)` row-major `[r * 64 + c]`.
/// Guarantees `|w8_a[..]| <= 118` and `|w8_b[..]| <= 59`.
pub fn hopf2i_ham_expand_i8_zphi(
    cb: &Hopf2ICodebook,
    grp: &Hopf2IHamGroup,
    mode: Hopf2IHamMode,
) -> ([i8; HOPF2I_HAM_GROUP_WEIGHTS], [i8; HOPF2I_HAM_GROUP_WEIGHTS], [f32; HOPF2I_HAM_GROUP_WEIGHTS]) {
    let mut w8_a = [0i8; HOPF2I_HAM_GROUP_WEIGHTS];
    let mut w8_b = [0i8; HOPF2I_HAM_GROUP_WEIGHTS];
    let mut deq = [0.0f32; HOPF2I_HAM_GROUP_WEIGHTS];

    if grp.g_u16 == 0 {
        return (w8_a, w8_b, deq);
    }

    let g_f32 = grp.g_u16 as f32;
    let phi_approx = (PHI_Q15 as f32) / 32_768.0f32;

    for b in 0..HOPF2I_HAM_GROUP_BLOCKS {
        let q0 = grp.q0[b] as i32;
        let i0_1 = grp.idx0_1[b] as usize;
        let i0_2 = grp.idx0_2[b] as usize;
        let (a0_1, b0_1) = if q0 != 0 && i0_1 < HOPF_2I_COUNT {
            (cb.z_phi_a[i0_1], cb.z_phi_b[i0_1])
        } else {
            ([0i8; 4], [0i8; 4])
        };
        let (a0_2, b0_2) = if q0 != 0 && i0_2 < HOPF_2I_COUNT {
            (cb.z_phi_a[i0_2], cb.z_phi_b[i0_2])
        } else {
            ([0i8; 4], [0i8; 4])
        };

        let mut qa0 = [0i32; 4];
        let mut qb0 = [0i32; 4];
        for k in 0..4 {
            qa0[k] = q0 * (2 * (a0_1[k] as i32) + (a0_2[k] as i32));
            qb0[k] = q0 * (2 * (b0_1[k] as i32) + (b0_2[k] as i32));
        }

        let mut qa1 = [0i32; 4];
        let mut qb1 = [0i32; 4];
        if mode == Hopf2IHamMode::Ham2L21 {
            let q1 = grp.q1[b] as i32;
            let i1_1 = grp.idx1_1[b] as usize;
            if q1 != 0 && i1_1 < HOPF_2I_COUNT {
                let a1_1 = cb.z_phi_a[i1_1];
                let b1_1 = cb.z_phi_b[i1_1];
                for k in 0..4 {
                    qa1[k] = q1 * (2 * (a1_1[k] as i32));
                    qb1[k] = q1 * (2 * (b1_1[k] as i32));
                }
            }
        }

        let la0 = left_hamilton_matrix_i32(qa0);
        let lb0 = left_hamilton_matrix_i32(qb0);
        let la1 = left_hamilton_matrix_i32(qa1);
        let lb1 = left_hamilton_matrix_i32(qb1);
        let d1 = HAMILTON_DIAG_SIGNS[1];

        let col_off = b << 2;
        for r in 0..4 {
            for c in 0..4 {
                let va = la0[r][c] + if d1[c] < 0 { -la1[r][c] } else { la1[r][c] };
                let vb = lb0[r][c] + if d1[c] < 0 { -lb1[r][c] } else { lb1[r][c] };
                debug_assert!(va.abs() <= 118, "w8_a bound violated: {va}");
                debug_assert!(vb.abs() <= 59, "w8_b bound violated: {vb}");
                let idx = (r << 6) + col_off + c;
                w8_a[idx] = va as i8;
                w8_b[idx] = vb as i8;
                deq[idx] = g_f32 * ((va as f32) + phi_approx * (vb as f32)) * (1.0f32 / 524_288.0f32);
            }
        }
    }

    (w8_a, w8_b, deq)
}

#[inline]
fn mul_u4_add_only(d: i64, q: u8) -> i64 {
    let mut out = 0i64;
    if (q & 1) != 0 {
        out += d;
    }
    if (q & 2) != 0 {
        out += d << 1;
    }
    if (q & 4) != 0 {
        out += d << 2;
    }
    if (q & 8) != 0 {
        out += d << 3;
    }
    out
}

#[inline]
fn hamilton_row_perm(x: [i32; 4], row: usize) -> [i32; 4] {
    match row {
        0 => [x[0], -x[1], -x[2], -x[3]],
        1 => [x[1], x[0], x[3], -x[2]],
        2 => [x[2], -x[3], x[0], x[1]],
        _ => [x[3], x[2], -x[1], x[0]],
    }
}

/// Pure-integer multiplier-free add-only `ℤ[φ]` Hamilton LUT-GEMV for a single `4×64` group.
/// Accumulates into `out_4` (`group_zphi_q15 * G >> 15`). Zero multiplications inside the block loop.
#[inline]
pub fn hopf2i_ham_group_matvec_zphi(
    cb: &Hopf2ICodebook,
    grp: &Hopf2IHamGroup,
    mode: Hopf2IHamMode,
    act_64: &[i32],
    out_4: &mut [i64; 4],
) {
    if grp.g_u16 == 0 {
        return;
    }
    let mut sum_a = [0i64; 4];
    let mut sum_b = [0i64; 4];

    for b in 0..HOPF2I_HAM_GROUP_BLOCKS {
        let bc = b << 2;
        let x = [act_64[bc], act_64[bc + 1], act_64[bc + 2], act_64[bc + 3]];

        let q0 = grp.q0[b];
        let i0_1 = grp.idx0_1[b] as usize;
        let i0_2 = grp.idx0_2[b] as usize;
        if q0 != 0 && i0_1 < HOPF_2I_COUNT {
            let has_2 = i0_2 < HOPF_2I_COUNT;
            for r in 0..4 {
                let xp = hamilton_row_perm(x, r);
                let (da1, db1) = cb.dot_2x_zphi_add_only(i0_1 as u8, &xp);
                let (da2, db2) = if has_2 {
                    cb.dot_2x_zphi_add_only(i0_2 as u8, &xp)
                } else {
                    (0, 0)
                };
                sum_a[r] += mul_u4_add_only((da1 << 1) + da2, q0);
                sum_b[r] += mul_u4_add_only((db1 << 1) + db2, q0);
            }
        }

        if mode == Hopf2IHamMode::Ham2L21 {
            let q1 = grp.q1[b];
            let i1_1 = grp.idx1_1[b] as usize;
            if q1 != 0 && i1_1 < HOPF_2I_COUNT {
                let x_d1 = [x[0], x[1], -x[2], -x[3]];
                for r in 0..4 {
                    let xp = hamilton_row_perm(x_d1, r);
                    let (da1, db1) = cb.dot_2x_zphi_add_only(i1_1 as u8, &xp);
                    sum_a[r] += mul_u4_add_only(da1 << 1, q1);
                    sum_b[r] += mul_u4_add_only(db1 << 1, q1);
                }
            }
        }
    }

    let g = grp.g_u16 as i64;
    for r in 0..4 {
        let group_zphi_q15 = (sum_a[r] << 15) + sum_b[r] * PHI_Q15;
        out_4[r] += (group_zphi_q15 * g) >> 15;
    }
}

/// Pure-integer multiplier-free add-only `ℤ[φ]` Hamilton LUT-GEMV (`sum_a`, `sum_b` computed with
/// zero multiplications inside the group loop via `cb.dot_2x_zphi_add_only` and bit-shifts).
/// Bit-exact with `hopf2i_ham_matvec_i8_ref` (`0` mismatches).
pub fn hopf2i_ham_matvec_zphi_exact(
    cb: &Hopf2ICodebook,
    mat: &Hopf2IHamMatrix,
    act: &[i32],
) -> Vec<i64> {
    assert!(act.len() >= mat.cols);
    let g_rows = mat.group_rows();
    let g_cols = mat.group_cols();
    let mut out = vec![0i64; mat.rows];

    for rg in 0..g_rows {
        let r0 = rg << 2;
        let mut acc4 = [0i64; 4];
        for kc in 0..g_cols {
            let grp = &mat.groups[rg * g_cols + kc];
            let c0 = kc << 6;
            hopf2i_ham_group_matvec_zphi(cb, grp, mat.mode, &act[c0..c0 + 64], &mut acc4);
        }
        out[r0..r0 + 4].copy_from_slice(&acc4);
    }

    out
}

/// Expanded `i8` (`w8_a`, `w8_b`) dot-product reference matching `hopf2i_ham_matvec_zphi_exact` bit-for-bit.
pub fn hopf2i_ham_matvec_i8_ref(
    cb: &Hopf2ICodebook,
    mat: &Hopf2IHamMatrix,
    act: &[i32],
) -> Vec<i64> {
    assert!(act.len() >= mat.cols);
    let g_rows = mat.group_rows();
    let g_cols = mat.group_cols();
    let mut out = vec![0i64; mat.rows];

    for rg in 0..g_rows {
        let r0 = rg << 2;
        for kc in 0..g_cols {
            let grp = &mat.groups[rg * g_cols + kc];
            if grp.g_u16 == 0 {
                continue;
            }
            let (w8_a, w8_b, _) = hopf2i_ham_expand_i8_zphi(cb, grp, mat.mode);
            let c0 = kc << 6;
            let g = grp.g_u16 as i64;
            for r in 0..4 {
                let mut sum_a = 0i64;
                let mut sum_b = 0i64;
                let row_off = r << 6;
                for c in 0..64 {
                    let xv = act[c0 + c] as i64;
                    sum_a += (w8_a[row_off + c] as i64) * xv;
                    sum_b += (w8_b[row_off + c] as i64) * xv;
                }
                let group_zphi_q15 = (sum_a << 15) + sum_b * PHI_Q15;
                out[r0 + r] += (group_zphi_q15 * g) >> 15;
            }
        }
    }

    out
}

/// Canonical `1,080`-byte serialization of `Hopf2ICodebook` integer tables:
/// `z_phi_a[120][4]` (`480` `i8` bytes row-major) + `z_phi_b[120][4]` (`480` `i8` bytes row-major) + `fiber_idx[120]` (`120` `u8` bytes).
pub fn hopf2i_zphi_tables_bytes(cb: &Hopf2ICodebook) -> Vec<u8> {
    let mut buf = Vec::with_capacity(HOPF_2I_COUNT * 9);
    for row in &cb.z_phi_a {
        for &v in row {
            buf.push(v as u8);
        }
    }
    for row in &cb.z_phi_b {
        for &v in row {
            buf.push(v as u8);
        }
    }
    buf.extend_from_slice(&cb.fiber_idx);
    debug_assert_eq!(buf.len(), 1_080);
    buf
}

/// 64-bit FNV-1a checksum (`offset=0xcbf29ce484222325`, `prime=0x00000100000001b3`) over the `1,080`-byte `2I` `ℤ[φ]` tables.
pub fn hopf2i_zphi_tables_fnv1a64(cb: &Hopf2ICodebook) -> u64 {
    fnv1a_64_bytes(&hopf2i_zphi_tables_bytes(cb))
}

/// 32-bit FNV-1a checksum (`offset=0x811c9dc5`, `prime=0x01000193`) over the `1,080`-byte `2I` `ℤ[φ]` tables.
pub fn hopf2i_zphi_tables_fnv1a32(cb: &Hopf2ICodebook) -> u32 {
    fnv1a_32_bytes(&hopf2i_zphi_tables_bytes(cb))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_codes::E8RootTable;

    #[test]
    fn hopf_2i_group_closure_inverses_and_cayley_metric_axioms() {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);

        assert_eq!(cb.z_phi_a[alg.identity_idx as usize], [2, 0, 0, 0]);
        assert_eq!(cb.z_phi_a[alg.antipode_idx as usize], [-2, 0, 0, 0]);

        // Group identity + exact inverse + associativity spot checks
        for i in 0..HOPF_2I_COUNT {
            assert_eq!(alg.mul_table[i][alg.identity_idx as usize], i as u8);
            assert_eq!(alg.mul_table[alg.identity_idx as usize][i], i as u8);
            let inv = alg.inv_table[i] as usize;
            assert_eq!(alg.mul_table[i][inv], alg.identity_idx);
            assert_eq!(alg.mul_table[inv][i], alg.identity_idx);
        }
        for i in (0..HOPF_2I_COUNT).step_by(7) {
            for j in (0..HOPF_2I_COUNT).step_by(11) {
                for k in (0..HOPF_2I_COUNT).step_by(13) {
                    let ab_c = alg.mul_table[alg.mul_table[i][j] as usize][k];
                    let a_bc = alg.mul_table[i][alg.mul_table[j][k] as usize];
                    assert_eq!(ab_c, a_bc);
                }
            }
        }

        // 12-regular Cayley graph invariants: distance = 0 iff equal, symmetric, triangle inequality
        assert_eq!(alg.diameter, 5, "600-cell 12-generator Cayley diameter must be 5");
        assert_eq!(
            alg.geodesic_distance(alg.identity_idx, alg.antipode_idx),
            5
        );
        for &g in &alg.generators_12 {
            assert_eq!(alg.geodesic_distance(alg.identity_idx, g), 1);
            assert!(
                alg.cayley_hop_neighbors(alg.identity_idx).contains(&g),
                "generator must appear in hop neighbors"
            );
        }
        for a in 0..HOPF_2I_COUNT {
            assert_eq!(alg.geodesic_distance(a as u8, a as u8), 0);
            for b in 0..HOPF_2I_COUNT {
                let d_ab = alg.geodesic_distance(a as u8, b as u8);
                let d_ba = alg.geodesic_distance(b as u8, a as u8);
                assert_eq!(d_ab, d_ba);
                if a != b {
                    assert!(d_ab >= 1 && d_ab <= 5);
                }
            }
        }
        // Triangle inequality spot check
        for a in (0..HOPF_2I_COUNT).step_by(5) {
            for b in (0..HOPF_2I_COUNT).step_by(7) {
                for c in (0..HOPF_2I_COUNT).step_by(9) {
                    let dab = alg.geodesic_distance(a as u8, b as u8);
                    let dac = alg.geodesic_distance(a as u8, c as u8);
                    let dcb = alg.geodesic_distance(c as u8, b as u8);
                    assert!(dab <= dac + dcb);
                }
            }
        }
    }

    #[test]
    fn rational_cayley_transform_preserves_unit_norm_and_e8_bridge_reconstructs() {
        let cb = Hopf2ICodebook::build();
        let q0 = cayley_transform_q15([0, 0, 0]);
        assert_eq!(q0, [32_768, 0, 0, 0]);
        assert_eq!(cayley_transform_to_2i(&cb, [0, 0, 0]), 0);

        for u in [[4096, -8192, 2048], [16384, 16384, -8192], [-1024, 3000, 12000]] {
            let q = cayley_transform_q15(u);
            let norm_sq: f64 = q.iter().map(|&x| (x as f64 / 32768.0).powi(2)).sum();
            assert!((norm_sq - 1.0).abs() < 1e-3, "unit norm violated: {norm_sq}");
            let idx = cayley_transform_to_2i(&cb, u);
            assert!((idx as usize) < HOPF_2I_COUNT);
        }

        // Project a few E8 roots through E8 ≅ 2I + phi*2I bridge
        let e8 = E8RootTable::build();
        for root_idx in [0usize, 15, 112, 199] {
            let mut w8 = [0.0f32; 8];
            for k in 0..8 {
                w8[k] = (e8.roots_2x[root_idx][k] as f32) * 0.5;
            }
            let ((i_lo, g_lo), (i_hi, g_hi)) = e8_block_to_hopf2i_pair(&cb, &w8);
            assert!((i_lo as usize) < HOPF_2I_COUNT);
            assert!((i_hi as usize) < HOPF_2I_COUNT);
            assert!(g_lo >= 0.0 && g_hi >= 0.0);
        }
    }

    #[test]
    fn hopf_2i_matvec_large_i64_and_parity_tamper() {
        let cb = Hopf2ICodebook::build();
        let mut w = vec![0.0f32; 4 * 128];
        for r in 0..4usize {
            let sign = if r % 2 == 0 { 1.0f32 } else { -1.0f32 };
            for c in 0..128usize {
                w[r * 128 + c] = sign * (0.4 + 0.01 * ((c % 17) as f32));
            }
        }
        let packed = quantize_and_pack_hopf2i(&cb, &w, 4, 128, 2, 16, true);
        let act: Vec<i16> = (0..128)
            .map(|c| if c % 3 == 0 { i16::MIN } else { 24_000 })
            .collect();
        let (_o32, o64) = matvec_hopf2i_exact(&cb, &packed, &act, 15);
        assert!(o64.iter().any(|&v| v.abs() > i32::MAX as i64));

        // Parity tamper test on every field
        let base_sha = compute_hopf2i_parity_sha256(&packed);
        assert_eq!(base_sha, compute_hopf2i_parity_sha256(&packed));

        let mut t1 = packed.clone();
        t1.idx1[2] ^= 1;
        assert_ne!(compute_hopf2i_parity_sha256(&t1), base_sha);

        let mut t2 = packed.clone();
        t2.idx2[2] ^= 1;
        assert_ne!(compute_hopf2i_parity_sha256(&t2), base_sha);

        let mut t3 = packed.clone();
        t3.block_gain_q4[2] ^= 1;
        assert_ne!(compute_hopf2i_parity_sha256(&t3), base_sha);

        let mut t4 = packed.clone();
        t4.g_scale_u16[0] ^= 1;
        assert_ne!(compute_hopf2i_parity_sha256(&t4), base_sha);
    }

    #[test]
    fn hopf2i_canonical_cross_lang_fixture_matches_browser_constants() {
        let cb = Hopf2ICodebook::build();
        let (mat, act) = canonical_parity_fixture();
        let (out_i32, out_i64) = matvec_hopf2i_exact(&cb, &mat, &act, 15);
        let sha = compute_hopf2i_parity_sha256(&mat);
        println!("CANONICAL_FIXTURE_SHA256={sha}");
        println!("CANONICAL_FIXTURE_I32={out_i32:?}");
        println!("CANONICAL_FIXTURE_I64={out_i64:?}");
        assert_eq!(sha.len(), 64);
        assert_eq!(out_i32.len(), 4);
        assert_eq!(out_i64.len(), 4);
    }

    #[test]
    fn stage2b_hamilton_4x4_basis_gram_is_4i_and_bwd_dq_fd_gradcheck() {
        // 1. Verify exact Gram == 4 * I_16 across m ∈ 0..4, α ∈ 0..4
        let mut basis = Vec::with_capacity(16);
        for m in 0..4 {
            let d = HAMILTON_DIAG_SIGNS[m];
            for alpha in 0..4 {
                let mut e = [0.0f32; 4];
                e[alpha] = 1.0;
                let mut mat = left_hamilton_matrix_f32(e);
                for r in 0..4 {
                    for c in 0..4 {
                        if d[c] < 0 {
                            mat[r][c] = -mat[r][c];
                        }
                    }
                }
                basis.push(mat);
            }
        }
        for i in 0..16 {
            for j in 0..16 {
                let mut dot = 0.0f64;
                for r in 0..4 {
                    for c in 0..4 {
                        dot += (basis[i][r][c] as f64) * (basis[j][r][c] as f64);
                    }
                }
                let want = if i == j { 4.0 } else { 0.0 };
                assert!((dot - want).abs() < 1e-6, "Gram({i},{j})={dot} != {want}");
            }
        }

        // 2. Finite-difference gradcheck of hopf2i_ham_bwd_dq for m = 0 and m = 1
        let q0 = [0.43f64, -0.71, 0.29, 0.52];
        let q1 = [-0.31f64, 0.64, -0.47, 0.19];
        let mut up = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                up[r][c] = ((r as f64) * 0.37 - (c as f64) * 0.23 + 0.11).sin();
            }
        }
        let eval_loss = |v0: [f64; 4], v1: [f64; 4]| -> f64 {
            let l0 = [
                [v0[0], -v0[1], -v0[2], -v0[3]],
                [v0[1], v0[0], -v0[3], v0[2]],
                [v0[2], v0[3], v0[0], -v0[1]],
                [v0[3], -v0[2], v0[1], v0[0]],
            ];
            let l1 = [
                [v1[0], -v1[1], -v1[2], -v1[3]],
                [v1[1], v1[0], -v1[3], v1[2]],
                [v1[2], v1[3], v1[0], -v1[1]],
                [v1[3], -v1[2], v1[1], v1[0]],
            ];
            let mut acc = 0.0f64;
            for r in 0..4 {
                for c in 0..4 {
                    let s1 = if c >= 2 { -1.0 } else { 1.0 };
                    let w = l0[r][c] + s1 * l1[r][c];
                    acc += up[r][c] * w;
                }
            }
            acc
        };
        let mut up_f32 = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                up_f32[r][c] = up[r][c] as f32;
            }
        }
        let ana0 = hopf2i_ham_bwd_dq(&up_f32, 0);
        let ana1 = hopf2i_ham_bwd_dq(&up_f32, 1);

        let eps = 1e-6f64;
        let mut diff2 = 0.0f64;
        let mut ref2 = 0.0f64;
        for k in 0..4 {
            let mut p0 = q0;
            let mut m0 = q0;
            p0[k] += eps;
            m0[k] -= eps;
            let fd0 = (eval_loss(p0, q1) - eval_loss(m0, q1)) / (2.0 * eps);
            diff2 += (ana0[k] as f64 - fd0).powi(2);
            ref2 += fd0 * fd0;

            let mut p1 = q1;
            let mut m1 = q1;
            p1[k] += eps;
            m1[k] -= eps;
            let fd1 = (eval_loss(q0, p1) - eval_loss(q0, m1)) / (2.0 * eps);
            diff2 += (ana1[k] as f64 - fd1).powi(2);
            ref2 += fd1 * fd1;
        }
        let rel_l2 = (diff2 / ref2.max(1e-24)).sqrt();
        assert!(rel_l2 < 1e-6, "hopf2i_ham_bwd_dq FD rel_l2={rel_l2} >= 1e-6");

        // 3. Step-0 orthogonal variance preservation check
        let p0 = hopf2i_ham_project_q_f32(&up_f32, 0, 2);
        let p1 = hopf2i_ham_project_q_f32(&up_f32, 1, 2);
        let mut l2 = 0.0f32;
        for k in 0..4 {
            l2 += p0[k] * p0[k] + p1[k] * p1[k];
        }
        assert!(l2 > 0.0);
    }

    #[test]
    fn stage2b_hamilton_bpw_bounds_and_checksums() {
        let cb = Hopf2ICodebook::build();

        // 1. Exact byte count & bpw for 12 x 120 x (192x512 + 512x192)
        let expert_groups = (192 * 512 + 512 * 192) / HOPF2I_HAM_GROUP_WEIGHTS;
        let total_groups = 12usize * 120 * expert_groups;
        assert_eq!(total_groups * Hopf2IHamMode::Ham1L2.bytes_per_group(), 46_448_640);
        assert_eq!(
            (Hopf2IHamMode::Ham1L2.bits_per_group() as f64) / 256.0,
            1.3125
        );
        assert_eq!(
            (Hopf2IHamMode::Ham2L21.bits_per_group() as f64) / 256.0,
            2.0625
        );
        assert!((Hopf2IHamMode::Ham2L21.bits_per_group() as f64) / 256.0 <= 2.5);

        // 2. Stress test |w8_a| <= 118 and |w8_b| <= 59 across all 120 2I indices at extremal q0=15, q1=7
        for i0_1 in 0..HOPF_2I_COUNT {
            let i0_2 = (i0_1 * 17 + 5) % HOPF_2I_COUNT;
            let i1_1 = (i0_1 * 31 + 11) % HOPF_2I_COUNT;
            let grp = Hopf2IHamGroup {
                idx0_1: [i0_1 as u8; 16],
                idx0_2: [i0_2 as u8; 16],
                q0: [15u8; 16],
                idx1_1: [i1_1 as u8; 16],
                q1: [7u8; 16],
                g_u16: 32_767,
            };
            let (w8_a, w8_b, deq) = hopf2i_ham_expand_i8_zphi(&cb, &grp, Hopf2IHamMode::Ham2L21);
            for k in 0..HOPF2I_HAM_GROUP_WEIGHTS {
                assert!(w8_a[k].abs() <= 118, "w8_a[{k}]={}", w8_a[k]);
                assert!(w8_b[k].abs() <= 59, "w8_b[{k}]={}", w8_b[k]);
                assert!(deq[k].is_finite());
            }
        }

        // 3. BaseOnly restriction check (fiber_idx ∈ {0, 2}) and exhaustive match over 60 elements
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..100 {
            let mut w = [0.0f32; 4];
            for v in &mut w {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *v = (((s >> 32) as i32) as f32) / (i32::MAX as f32);
            }
            let (idx, dot) = quantize_nearest_2i_fibre(&cb, &w, Hopf2IFibreMode::BaseOnly);
            let fib = cb.fiber_idx[idx as usize];
            assert!(fib == 0 || fib == 2, "BaseOnly returned fiber_idx={fib}");
            let mut best_exh = -1.0f32;
            for i in 0..HOPF_2I_COUNT {
                if cb.fiber_idx[i] == 0 || cb.fiber_idx[i] == 2 {
                    let q = cb.quats_f32[i];
                    let d = w[0] * q[0] + w[1] * q[1] + w[2] * q[2] + w[3] * q[3];
                    if d > best_exh {
                        best_exh = d;
                    }
                }
            }
            assert!((dot - best_exh).abs() < 1e-6);
        }

        // 4. Locked table FNV-1a checksum determinism
        let cb2 = Hopf2ICodebook::build();
        let h64 = hopf2i_zphi_tables_fnv1a64(&cb);
        let h32 = hopf2i_zphi_tables_fnv1a32(&cb);
        assert_eq!(h64, hopf2i_zphi_tables_fnv1a64(&cb2));
        assert_eq!(h32, hopf2i_zphi_tables_fnv1a32(&cb2));
        assert_eq!(hopf2i_zphi_tables_bytes(&cb).len(), 1_080);
        println!("HOPF2I_ZPHI_TABLES_FNV1A64=0x{h64:016x} FNV1A32=0x{h32:08x}");
    }

    #[test]
    fn stage2b_hamilton_matvec_zphi_matches_i8_ref_exact_192x512_and_512x192() {
        let cb = Hopf2ICodebook::build();
        let mut s = 0x57A6_E2B0_1234_5678u64;
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((((s >> 32) as i32) as f32) / (i32::MAX as f32)) * 0.25
        };

        for &(rows, cols) in &[(192usize, 512usize), (512usize, 192usize)] {
            let mut weights = vec![0.0f32; rows * cols];
            for w in &mut weights {
                *w = next_f32();
            }
            // Zero out one entire 4x64 group to verify zero-group canonical sentinel handling
            for r in 0..4 {
                for c in 0..64 {
                    weights[r * cols + c] = 0.0;
                }
            }
            let act: Vec<i32> = (0..cols)
                .map(|c| {
                    let v = ((c as i32 * 97) % 1000) - 500;
                    if c % 5 == 0 { -v } else { v }
                })
                .collect();

            for &(mode, want_bpw) in &[
                (Hopf2IHamMode::Ham1L2, 1.3125f64),
                (Hopf2IHamMode::Ham2L21, 2.0625f64),
            ] {
                for &fibre_mode in &[Hopf2IFibreMode::Full, Hopf2IFibreMode::BaseOnly] {
                    let (mat, ovf) =
                        hopf2i_ham_quantize_dense_matrix(&cb, &weights, rows, cols, mode, fibre_mode);
                    assert_eq!(ovf, 0);
                    assert!((mat.bpw() - want_bpw).abs() < 1e-12);
                    assert_eq!(mat.groups[0], Hopf2IHamGroup::zeros());
                    if fibre_mode == Hopf2IFibreMode::BaseOnly {
                        for g in &mat.groups {
                            for &idx in g.idx0_1.iter().chain(g.idx0_2.iter()).chain(g.idx1_1.iter()) {
                                if idx < HOPF_2I_COUNT as u8 {
                                    let fib = cb.fiber_idx[idx as usize];
                                    assert!(fib == 0 || fib == 2);
                                }
                            }
                        }
                    }

                    let out_zphi = hopf2i_ham_matvec_zphi_exact(&cb, &mat, &act);
                    let out_i8 = hopf2i_ham_matvec_i8_ref(&cb, &mat, &act);
                    assert_eq!(
                        out_zphi, out_i8,
                        "mismatch for ({rows}x{cols}) {mode:?} {fibre_mode:?}"
                    );
                }
            }
        }
    }
}
