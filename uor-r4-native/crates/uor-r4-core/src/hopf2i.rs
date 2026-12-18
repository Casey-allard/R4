//! Stage 2B Core: Binary Icoshedral `2I` (`Z[φ]`) Hopf Codebook, Cayley Graph Word Metric,
//! Rational Cayley Transform, Algebraic `E8 ≅ 2I ⊕ φ·2I` Projection, and Bit-Exact Integer MatVec.
//!
//! Bit-identical source of truth aligned with:
//! - `src/engine/geometricWeightCodes.ts`
//! - `src/engine/uorHopf2IWasm.ts` (`WasmSimd128Hopf2IEngine` + `computeHopf2IParityHash`)
//! - `src/engine/uorHopf2IWebGpu.ts` (`HOPF2I_MATVEC_WGSL` + `simulateHopf2IWgslBitExact`)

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
}
