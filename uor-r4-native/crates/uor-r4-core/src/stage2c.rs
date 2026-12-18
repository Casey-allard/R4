//! Stage 2C Core: Exact `2T (24) ⊂ 2I (120)` Subgroup Closure & 5-Coset Split,
//! Function-Preserving Harmonic Degree Growth (`L=1 -> L=2 -> L=4`), and
//! `Cl+(0,6)` 64-Frame Non-Abelian Holonomy vs Equal-Budget Shuffled-Frame Null Control.
//!
//! Zero external crates, zero GPU dependency; builds and verifies deterministically
//! inside `uor-r4-core` alongside `weight_codes`, `hopf2i`, and `v9`.

use crate::hopf2i::Hopf2IGroupAlgebra;
use crate::v9::Cl06Group;
use crate::weight_codes::{Hopf2ICodebook, HOPF_2I_COUNT};

/// Order of the Binary Tetrahedral subgroup `2T ⊂ 2I` (24 Hurwitz unit quaternions).
pub const BINARY_TETRAHEDRAL_COUNT: usize = 24;
/// Exact index `[2I : 2T] = 120 / 24 = 5` (one parent expert splits into 5 coset children).
pub const COSET_SPLIT_FACTOR: usize = 5;

/// Real spherical harmonic basis dimension `(L + 1)^2` at `L = 1`.
pub const HARMONIC_DIM_L1: usize = 4;
/// Real spherical harmonic basis dimension `(L + 1)^2` at `L = 2`.
pub const HARMONIC_DIM_L2: usize = 9;
/// Real spherical harmonic basis dimension `(L + 1)^2` at `L = 4`.
pub const HARMONIC_DIM_L4: usize = 25;

/// Exact 24-element Binary Tetrahedral subgroup `2T ⊂ 2I` and its 5 cosets in `2I`.
pub struct BinaryTetrahedral2T {
    /// Subgroup indices in `2I` (exact 24 Hurwitz unit quaternions, `z_phi_b == [0; 4]`).
    pub members: [u8; BINARY_TETRAHEDRAL_COUNT],
    /// `is_in_2t[idx]` is `true` iff `idx ∈ 2T`.
    pub is_in_2t: [bool; HOPF_2I_COUNT],
    /// Right cosets `2T · g_c` for `c ∈ 0..5` (`cosets[0]` equals `members`).
    pub cosets: [[u8; BINARY_TETRAHEDRAL_COUNT]; COSET_SPLIT_FACTOR],
    /// Coset representative element in `2I` for each of the 5 cosets (`coset_reps[0] = identity`).
    pub coset_reps: [u8; COSET_SPLIT_FACTOR],
    /// For each `idx ∈ 0..120`, its canonical parent index `0..24` inside `2T`.
    pub parent_2t: [u8; HOPF_2I_COUNT],
    /// For each `idx ∈ 0..120`, which coset `0..5` it belongs to.
    pub coset_slot: [u8; HOPF_2I_COUNT],
    /// Inverse map: for each `p ∈ 0..24`, the 5 `2I` child indices (`cosets[c][p]` -> index in `0..120`).
    pub children_of_2t: [[u8; COSET_SPLIT_FACTOR]; BINARY_TETRAHEDRAL_COUNT],
}

impl BinaryTetrahedral2T {
    /// Extracts `2T ⊂ 2I` from `Hopf2ICodebook` and verifies subgroup closure and 5-coset partition.
    pub fn build(cb: &Hopf2ICodebook, alg: &Hopf2IGroupAlgebra) -> Self {
        let mut members_vec = Vec::with_capacity(BINARY_TETRAHEDRAL_COUNT);
        let mut is_in_2t = [false; HOPF_2I_COUNT];
        for i in 0..HOPF_2I_COUNT {
            if cb.z_phi_b[i] == [0, 0, 0, 0] {
                members_vec.push(i as u8);
                is_in_2t[i] = true;
            }
        }
        assert_eq!(
            members_vec.len(),
            BINARY_TETRAHEDRAL_COUNT,
            "2I must contain exact 24 Hurwitz unit quaternions of 2T"
        );
        let mut members = [0u8; BINARY_TETRAHEDRAL_COUNT];
        members.copy_from_slice(&members_vec);

        // Verify exact subgroup closure (identity, inverse, product)
        assert!(is_in_2t[alg.identity_idx as usize], "2T must contain identity");
        for &a in &members {
            let inv_a = alg.inv_table[a as usize];
            assert!(is_in_2t[inv_a as usize], "2T must be closed under inverses");
            for &b in &members {
                let prod = alg.mul_table[a as usize][b as usize];
                assert!(is_in_2t[prod as usize], "2T must be closed under multiplication");
            }
        }

        // Partition all 120 elements into exact right cosets `2T · g_c` (c = 0 is `2T · e = 2T`)
        let mut assigned = [false; HOPF_2I_COUNT];
        let mut cosets = [[0u8; BINARY_TETRAHEDRAL_COUNT]; COSET_SPLIT_FACTOR];
        let mut coset_reps = [0u8; COSET_SPLIT_FACTOR];
        let mut parent_2t = [0u8; HOPF_2I_COUNT];
        let mut coset_slot = [0u8; HOPF_2I_COUNT];
        let mut children_of_2t = [[0u8; COSET_SPLIT_FACTOR]; BINARY_TETRAHEDRAL_COUNT];

        // Put coset 0 first using identity representative so cosets[0] == members
        let mut rep_candidates = Vec::with_capacity(HOPF_2I_COUNT);
        rep_candidates.push(alg.identity_idx);
        for i in 0..HOPF_2I_COUNT {
            if i as u8 != alg.identity_idx {
                rep_candidates.push(i as u8);
            }
        }

        let mut c_count = 0usize;
        for rep in rep_candidates {
            if assigned[rep as usize] {
                continue;
            }
            assert!(
                c_count < COSET_SPLIT_FACTOR,
                "2T index in 2I must be exactly 5"
            );
            coset_reps[c_count] = rep;
            for (p_idx, &h) in members.iter().enumerate() {
                let elem = alg.mul_table[h as usize][rep as usize];
                assert!(
                    !assigned[elem as usize],
                    "Right cosets of 2T must be pairwise disjoint"
                );
                assigned[elem as usize] = true;
                cosets[c_count][p_idx] = elem;
                parent_2t[elem as usize] = p_idx as u8;
                coset_slot[elem as usize] = c_count as u8;
                children_of_2t[p_idx][c_count] = elem;
            }
            c_count += 1;
        }
        assert_eq!(c_count, COSET_SPLIT_FACTOR, "Must partition 2I into 5 cosets");
        assert!(assigned.iter().all(|&v| v), "Every 2I element must lie in one 2T coset");

        Self {
            members,
            is_in_2t,
            cosets,
            coset_reps,
            parent_2t,
            coset_slot,
            children_of_2t,
        }
    }
}

/// Dense routed-expert bank for exact function-preserving `2T (24) -> 2I (120)` coset split testing.
#[derive(Clone, Debug)]
pub struct ExpertBank {
    pub num_experts: usize,
    pub d_model: usize,
    pub d_inter: usize,
    /// `[num_experts, d_inter, d_model]`
    pub up: Vec<f32>,
    /// `[num_experts, d_model, d_inter]`
    pub down: Vec<f32>,
    /// `[num_experts, d_model]`
    pub router_w: Vec<f32>,
    /// `[num_experts]`
    pub router_bias: Vec<f32>,
}

impl ExpertBank {
    pub fn new(num_experts: usize, d_model: usize, d_inter: usize) -> Self {
        Self {
            num_experts,
            d_model,
            d_inter,
            up: vec![0.0; num_experts * d_inter * d_model],
            down: vec![0.0; num_experts * d_model * d_inter],
            router_w: vec![0.0; num_experts * d_model],
            router_bias: vec![0.0; num_experts],
        }
    }

    /// Evaluates softmax-routed ReLU expert mixture on `x` (`len == d_model`).
    pub fn forward_softmax(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.d_model, "input dim must match d_model");
        let mut logits = Vec::with_capacity(self.num_experts);
        let mut max_logit = f32::NEG_INFINITY;
        for e in 0..self.num_experts {
            let rw = &self.router_w[e * self.d_model..(e + 1) * self.d_model];
            let mut dot = self.router_bias[e];
            for c in 0..self.d_model {
                dot += rw[c] * x[c];
            }
            if dot > max_logit {
                max_logit = dot;
            }
            logits.push(dot);
        }

        let mut probs = vec![0.0f32; self.num_experts];
        let mut denom = 0.0f64;
        for e in 0..self.num_experts {
            let p = ((logits[e] - max_logit) as f64).exp();
            probs[e] = p as f32;
            denom += p;
        }
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };

        let mut out = vec![0.0f64; self.d_model];
        let mut hidden = vec![0.0f32; self.d_inter];
        for e in 0..self.num_experts {
            let w_gate = (probs[e] as f64) * inv_denom;
            if w_gate == 0.0 {
                continue;
            }
            let up_e = &self.up[e * self.d_inter * self.d_model..(e + 1) * self.d_inter * self.d_model];
            for r in 0..self.d_inter {
                let row = &up_e[r * self.d_model..(r + 1) * self.d_model];
                let mut acc = 0.0f32;
                for c in 0..self.d_model {
                    acc += row[c] * x[c];
                }
                hidden[r] = if acc > 0.0 { acc } else { 0.0 };
            }
            let dn_e = &self.down[e * self.d_model * self.d_inter..(e + 1) * self.d_model * self.d_inter];
            for o in 0..self.d_model {
                let row = &dn_e[o * self.d_inter..(o + 1) * self.d_inter];
                let mut acc = 0.0f32;
                for r in 0..self.d_inter {
                    acc += row[r] * hidden[r];
                }
                out[o] += w_gate * (acc as f64);
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    }
}

/// Function-preserving expert coset split from `2T` (`24` experts) to `2I` (`120` experts).
///
/// Each parent `p ∈ 0..24` replicates into its 5 coset children `t2.children_of_2t[p]`,
/// subtracting `ln(5)` from `router_bias` so the sum of child router probabilities equals the
/// parent probability identically. When `eps_symmetry_break == 0.0`, outputs agree to float rounding.
pub fn split_experts_2t_to_2i(
    bank_24: &ExpertBank,
    t2: &BinaryTetrahedral2T,
    eps_symmetry_break: f32,
) -> ExpertBank {
    assert_eq!(
        bank_24.num_experts, BINARY_TETRAHEDRAL_COUNT,
        "source bank must have 24 experts of 2T"
    );
    let mut dst = ExpertBank::new(HOPF_2I_COUNT, bank_24.d_model, bank_24.d_inter);
    let up_stride = bank_24.d_inter * bank_24.d_model;
    let dn_stride = bank_24.d_model * bank_24.d_inter;
    let bias_shift = (COSET_SPLIT_FACTOR as f32).ln();

    for p in 0..BINARY_TETRAHEDRAL_COUNT {
        let up_src = &bank_24.up[p * up_stride..(p + 1) * up_stride];
        let dn_src = &bank_24.down[p * dn_stride..(p + 1) * dn_stride];
        let rw_src = &bank_24.router_w[p * bank_24.d_model..(p + 1) * bank_24.d_model];
        let rb_src = bank_24.router_bias[p];

        for (c_idx, &child_id) in t2.children_of_2t[p].iter().enumerate() {
            let e = child_id as usize;
            dst.up[e * up_stride..(e + 1) * up_stride].copy_from_slice(up_src);
            dst.down[e * dn_stride..(e + 1) * dn_stride].copy_from_slice(dn_src);
            if eps_symmetry_break != 0.0 {
                // Zero-sum perturbation across the 5 cosets on nonlinear `up` + `down` breaks gradient symmetry cleanly
                let centered = (c_idx as f32) - 2.0;
                for (k, val) in dst.up[e * up_stride..(e + 1) * up_stride]
                    .iter_mut()
                    .enumerate()
                {
                    let sign = if (k & 1) == 0 { 1.0 } else { -1.0 };
                    *val += eps_symmetry_break * centered * sign;
                }
                for (k, val) in dst.down[e * dn_stride..(e + 1) * dn_stride]
                    .iter_mut()
                    .enumerate()
                {
                    let sign = if (k & 1) == 0 { 1.0 } else { -1.0 };
                    *val += eps_symmetry_break * centered * sign;
                }
            }
            dst.router_w[e * bank_24.d_model..(e + 1) * bank_24.d_model].copy_from_slice(rw_src);
            dst.router_bias[e] = rb_src - bias_shift;
        }
    }
    dst
}

/// Evaluates an orthonormal real spherical harmonic basis prefix up to `L = 4` (`25` dims)
/// on a unit direction `u = [x, y, z]`.
///
/// Prefix layout:
/// - `0..1`:  `L = 0` (1)
/// - `1..4`:  `L = 1` (3) -> total `4`  (`(1+1)^2`)
/// - `4..9`:  `L = 2` (5) -> total `9`  (`(2+1)^2`)
/// - `9..16`: `L = 3` (7) -> total `16` (`(3+1)^2`)
/// - `16..25`: `L = 4` (9) -> total `25` (`(4+1)^2`)
pub fn eval_harmonic_basis_l4(u: [f32; 3]) -> [f32; HARMONIC_DIM_L4] {
    let norm = ((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) as f64).sqrt();
    let (x, y, z) = if norm > 1e-12 {
        ((u[0] as f64) / norm, (u[1] as f64) / norm, (u[2] as f64) / norm)
    } else {
        (0.0, 0.0, 1.0)
    };
    let x2 = x * x;
    let y2 = y * y;
    let z2 = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;

    let mut out = [0.0f32; HARMONIC_DIM_L4];
    // L = 0 (dim 0)
    out[0] = 0.282_094_79_f32;
    // L = 1 (dims 1..4)
    out[1] = (0.488_602_51 * y) as f32;
    out[2] = (0.488_602_51 * z) as f32;
    out[3] = (0.488_602_51 * x) as f32;
    // L = 2 (dims 4..9)
    out[4] = (1.092_548_43 * xy) as f32;
    out[5] = (1.092_548_43 * yz) as f32;
    out[6] = (0.315_391_57 * (3.0 * z2 - 1.0)) as f32;
    out[7] = (1.092_548_43 * xz) as f32;
    out[8] = (0.546_274_22 * (x2 - y2)) as f32;
    // L = 3 (dims 9..16)
    out[9] = (0.590_043_59 * y * (3.0 * x2 - y2)) as f32;
    out[10] = (2.890_611_44 * xy * z) as f32;
    out[11] = (0.457_045_80 * y * (5.0 * z2 - 1.0)) as f32;
    out[12] = (0.373_176_33 * z * (5.0 * z2 - 3.0)) as f32;
    out[13] = (0.457_045_80 * x * (5.0 * z2 - 1.0)) as f32;
    out[14] = (1.445_305_72 * z * (x2 - y2)) as f32;
    out[15] = (0.590_043_59 * x * (x2 - 3.0 * y2)) as f32;
    // L = 4 (dims 16..25)
    out[16] = (2.503_342_94 * xy * (x2 - y2)) as f32;
    out[17] = (1.770_130_77 * yz * (3.0 * x2 - y2)) as f32;
    out[18] = (0.946_174_70 * xy * (7.0 * z2 - 1.0)) as f32;
    out[19] = (0.669_046_54 * yz * (7.0 * z2 - 3.0)) as f32;
    out[20] = (0.105_785_55 * (35.0 * z2 * z2 - 30.0 * z2 + 3.0)) as f32;
    out[21] = (0.669_046_54 * xz * (7.0 * z2 - 3.0)) as f32;
    out[22] = (0.473_087_35 * (x2 - y2) * (7.0 * z2 - 1.0)) as f32;
    out[23] = (1.770_130_77 * xz * (x2 - 3.0 * y2)) as f32;
    out[24] = (0.625_835_74 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2)) as f32;
    out
}

/// Function-preserving harmonic degree expansion from `src_l` (`(src_l+1)^2` cols) to `dst_l`.
///
/// Copies existing `[out_dim, src_dim]` coefficients into the lower-frequency band `0..src_dim`
/// and initializes all newly unlocked higher-degree bands `src_dim..dst_dim` to exact zero.
pub fn grow_harmonic_projection(
    weights: &[f32],
    out_dim: usize,
    src_l: usize,
    dst_l: usize,
) -> Vec<f32> {
    assert!(src_l <= dst_l, "harmonic growth requires src_l <= dst_l");
    let src_dim = (src_l + 1) * (src_l + 1);
    let dst_dim = (dst_l + 1) * (dst_l + 1);
    assert_eq!(
        weights.len(),
        out_dim * src_dim,
        "weights length must equal out_dim * (src_l + 1)^2"
    );
    let mut grown = vec![0.0f32; out_dim * dst_dim];
    for r in 0..out_dim {
        let src_row = &weights[r * src_dim..(r + 1) * src_dim];
        let dst_row = &mut grown[r * dst_dim..r * dst_dim + src_dim];
        dst_row.copy_from_slice(src_row);
    }
    grown
}

/// Applies `[out_dim, (deg_l+1)^2]` projection matrix to the corresponding prefix of `basis_l4`.
pub fn apply_harmonic_projection(
    weights: &[f32],
    out_dim: usize,
    deg_l: usize,
    basis_l4: &[f32; HARMONIC_DIM_L4],
) -> Vec<f32> {
    let in_dim = (deg_l + 1) * (deg_l + 1);
    assert!(in_dim <= HARMONIC_DIM_L4, "deg_l must be <= 4");
    assert_eq!(weights.len(), out_dim * in_dim);
    let mut y = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &weights[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0f32;
        for c in 0..in_dim {
            acc += row[c] * basis_l4[c];
        }
        y[r] = acc;
    }
    y
}

/// Ablation mode for the Stage 2C `Cl+(0,6)` 64-frame holonomy gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HolonomyAblation {
    /// Exact non-abelian `Cl+(0,6)` causal prefix product and relative holonomy.
    ExactCl06,
    /// Equal-budget shuffled-frame null control (bijection over the 64 frames breaking cocycle law).
    ShuffledFrame { seed: u64 },
    /// Frozen trivial frame `0`.
    Identity,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic 64-frame Fisher-Yates permutation for the shuffled-frame null ablation.
pub fn shuffled_frame_permutation(seed: u64) -> [u8; 64] {
    let mut perm = [0u8; 64];
    for i in 0..64 {
        perm[i] = i as u8;
    }
    let mut s = seed ^ 0xa076_1d64_78bd_642f;
    for i in (1..64).rev() {
        s = splitmix64(s);
        let j = (s as usize) % (i + 1);
        perm.swap(i, j);
    }
    perm
}

/// Computes prefix frame trajectory `F_t ∈ 0..64` over generator slots under `mode`.
pub fn compute_prefix_frames(gen_slots: &[u8], mode: HolonomyAblation) -> Vec<u8> {
    let cl06 = Cl06Group::get();
    let mut frames = Vec::with_capacity(gen_slots.len());
    match mode {
        HolonomyAblation::Identity => {
            frames.resize(gen_slots.len(), 0);
        }
        HolonomyAblation::ExactCl06 => {
            let mut cur = 0u8;
            for &slot in gen_slots {
                let g = cl06.generators[(slot as usize) & 15];
                cur = cl06.compose[g as usize][cur as usize];
                frames.push(cur);
            }
        }
        HolonomyAblation::ShuffledFrame { seed } => {
            let perm = shuffled_frame_permutation(seed);
            let mut cur = 0u8;
            for &slot in gen_slots {
                let g = cl06.generators[(slot as usize) & 15];
                cur = cl06.compose[g as usize][cur as usize];
                frames.push(perm[cur as usize]);
            }
        }
    }
    frames
}

/// Computes relative holonomy `H_{t<-s} = F_t · F_s^{-1}` row-major `[T, T]`.
pub fn relative_holonomy_matrix(frames: &[u8]) -> Vec<u8> {
    let cl06 = Cl06Group::get();
    let t_len = frames.len();
    let mut mat = vec![0u8; t_len * t_len];
    for t in 0..t_len {
        for s in 0..t_len {
            mat[t * t_len + s] = cl06.relative_holonomy(frames[t], frames[s]);
        }
    }
    mat
}

/// Counts parallel-transport law violations (`F_t · F_{t-1}^{-1} != generators[slot_t]`).
/// `ExactCl06` has `0` violations; `ShuffledFrame` preserves the marginal frame multiset while
/// breaking group parallel transport.
pub fn parallel_transport_violations(gen_slots: &[u8], frames: &[u8]) -> usize {
    assert_eq!(gen_slots.len(), frames.len());
    let cl06 = Cl06Group::get();
    let mut violations = 0usize;
    let mut prev = 0u8;
    for (&slot, &ft) in gen_slots.iter().zip(frames.iter()) {
        let step_rel = cl06.relative_holonomy(ft, prev);
        let expected = cl06.generators[(slot as usize) & 15];
        if step_rel != expected {
            violations += 1;
        }
        prev = ft;
    }
    violations
}

/// Exact pull representation of `Cl+(0,6)` frame `frame ∈ 0..64` on an 8D vector.
///
/// Uses `inv = cl06.inverse[frame]` so `out[i] = sign[inv][i] * x[perm[inv][i]]`, matching
/// `Cl06Group::apply_8d_i32(frame, x, &mut out)` bit-for-bit while reading sequentially per output lane.
#[inline]
pub fn apply_cl06_frame_i32(x: &[i32; 8], frame: u8) -> [i32; 8] {
    let cl06 = Cl06Group::get();
    let inv = cl06.inverse[(frame as usize) & 63] as usize;
    let mut out = [0i32; 8];
    for i in 0..8 {
        let j = cl06.perm[inv][i] as usize;
        out[i] = (cl06.sign[inv][i] as i32) * x[j];
    }
    out
}

/// Exact inverse (transpose) pull representation of `Cl+(0,6)` frame `frame ∈ 0..64`.
///
/// Satisfies `unapply_cl06_frame_i32(&apply_cl06_frame_i32(x, f), f) == *x` bit-for-bit.
#[inline]
pub fn unapply_cl06_frame_i32(y: &[i32; 8], frame: u8) -> [i32; 8] {
    let cl06 = Cl06Group::get();
    let f = (frame as usize) & 63;
    let mut out = [0i32; 8];
    for j in 0..8 {
        let i = cl06.perm[f][j] as usize;
        out[j] = (cl06.sign[f][j] as i32) * y[i];
    }
    out
}

/// Rotates a `d_model`-length router row by a unit `2I` coset quaternion `[w, x, y, z]` across
/// 4D quaternion chunks, blending `(1 - alpha) * q + alpha * (q * coset_quat)`.
///
/// When `alpha == 0.0` or `coset_quat == [1.0, 0.0, 0.0, 0.0]`, returns `parent_row` bit-identically.
pub fn rotate_wgate_coset_f32(parent_row: &[f32], coset_quat: [f32; 4], alpha: f32) -> Vec<f32> {
    assert_eq!(
        parent_row.len() % 4,
        0,
        "router row length must be divisible by 4 for 4D quaternion rotation"
    );
    if alpha == 0.0 || coset_quat == [1.0, 0.0, 0.0, 0.0] {
        return parent_row.to_vec();
    }
    let [qw, qx, qy, qz] = coset_quat;
    let one_minus_alpha = 1.0f32 - alpha;
    let mut out = Vec::with_capacity(parent_row.len());
    for chunk in parent_row.chunks_exact(4) {
        let (a, b, c, d) = (chunk[0], chunk[1], chunk[2], chunk[3]);
        let r0 = a * qw - b * qx - c * qy - d * qz;
        let r1 = a * qx + b * qw + c * qz - d * qy;
        let r2 = a * qy - b * qz + c * qw + d * qx;
        let r3 = a * qz + b * qy - c * qx + d * qw;
        out.push(one_minus_alpha * a + alpha * r0);
        out.push(one_minus_alpha * b + alpha * r1);
        out.push(one_minus_alpha * c + alpha * r2);
        out.push(one_minus_alpha * d + alpha * r3);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage2c_2t_subgroup_closure_and_5_cosets_of_2i() {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let t2 = BinaryTetrahedral2T::build(&cb, &alg);

        assert_eq!(t2.cosets[0], t2.members);
        assert_eq!(t2.coset_reps[0], alg.identity_idx);

        // Verify exact partition of all 120 elements
        let mut seen = [0u8; HOPF_2I_COUNT];
        for c in 0..COSET_SPLIT_FACTOR {
            for p in 0..BINARY_TETRAHEDRAL_COUNT {
                let idx = t2.cosets[c][p];
                seen[idx as usize] += 1;
                assert_eq!(t2.parent_2t[idx as usize], p as u8);
                assert_eq!(t2.coset_slot[idx as usize], c as u8);
                assert_eq!(t2.children_of_2t[p][c], idx);
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "Each 2I element must appear once");
    }

    #[test]
    fn stage2c_expert_coset_split_24_to_120_is_function_preserving() {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let t2 = BinaryTetrahedral2T::build(&cb, &alg);

        let d_model = 8;
        let d_inter = 12;
        let mut bank24 = ExpertBank::new(BINARY_TETRAHEDRAL_COUNT, d_model, d_inter);
        for (i, v) in bank24.up.iter_mut().enumerate() {
            *v = (((i * 37 + 11) % 97) as f32 - 48.0) * 0.025;
        }
        for (i, v) in bank24.down.iter_mut().enumerate() {
            *v = (((i * 53 + 7) % 89) as f32 - 44.0) * 0.025;
        }
        for (i, v) in bank24.router_w.iter_mut().enumerate() {
            *v = (((i * 19 + 3) % 41) as f32 - 20.0) * 0.05;
        }
        for (e, b) in bank24.router_bias.iter_mut().enumerate() {
            *b = ((e as f32) - 11.5) * 0.12;
        }

        let bank120_exact = split_experts_2t_to_2i(&bank24, &t2, 0.0);
        let bank120_broken = split_experts_2t_to_2i(&bank24, &t2, 1e-2);

        let mut max_diff = 0.0f32;
        let mut max_sym_delta = 0.0f32;
        for sample in 0..16 {
            let x: Vec<f32> = (0..d_model)
                .map(|c| (((sample * 13 + c * 7) % 29) as f32 - 14.0) * 0.15)
                .collect();
            let y24 = bank24.forward_softmax(&x);
            let y120 = bank120_exact.forward_softmax(&x);
            let y_brk = bank120_broken.forward_softmax(&x);
            for o in 0..d_model {
                max_diff = max_diff.max((y24[o] - y120[o]).abs());
                max_sym_delta = max_sym_delta.max((y24[o] - y_brk[o]).abs());
            }
        }
        assert!(
            max_diff < 1e-5,
            "Exact 24->120 coset split must preserve output (max_diff={max_diff})"
        );
        assert!(
            max_sym_delta > 1e-5,
            "Zero-sum symmetry break must produce measurable diversity (delta={max_sym_delta})"
        );
        // Coset children with symmetry break must have distinct weights
        let c0 = t2.children_of_2t[0][0] as usize;
        let c1 = t2.children_of_2t[0][1] as usize;
        let up_stride = d_inter * d_model;
        assert_ne!(
            &bank120_broken.up[c0 * up_stride..(c0 + 1) * up_stride],
            &bank120_broken.up[c1 * up_stride..(c1 + 1) * up_stride]
        );
    }

    #[test]
    fn stage2c_harmonic_degree_growth_l1_to_l2_to_l4_is_bit_exact() {
        let out_dim = 16;
        let mut w_l1 = vec![0.0f32; out_dim * HARMONIC_DIM_L1];
        for (i, w) in w_l1.iter_mut().enumerate() {
            *w = (((i * 23 + 5) % 61) as f32 - 30.0) * 0.1;
        }
        let w_l2 = grow_harmonic_projection(&w_l1, out_dim, 1, 2);
        let w_l4 = grow_harmonic_projection(&w_l2, out_dim, 2, 4);
        assert_eq!(w_l2.len(), out_dim * HARMONIC_DIM_L2);
        assert_eq!(w_l4.len(), out_dim * HARMONIC_DIM_L4);

        for s in 0..24 {
            let u = [
                ((s * 7 % 17) as f32) - 8.0,
                ((s * 11 % 19) as f32) - 9.0,
                ((s * 5 % 13) as f32) - 6.0 + 0.5,
            ];
            let basis = eval_harmonic_basis_l4(u);
            let y1 = apply_harmonic_projection(&w_l1, out_dim, 1, &basis);
            let y2 = apply_harmonic_projection(&w_l2, out_dim, 2, &basis);
            let y4 = apply_harmonic_projection(&w_l4, out_dim, 4, &basis);
            assert_eq!(y1, y2, "L=1 -> L=2 harmonic growth must be bit-identical");
            assert_eq!(y1, y4, "L=1 -> L=4 harmonic growth must be bit-identical");
        }
    }

    #[test]
    fn stage2c_cl06_holonomy_preserves_cocycle_while_shuffled_frame_breaks_it() {
        let cl06 = Cl06Group::get();
        let slots: Vec<u8> = (0..32).map(|t| ((t * 5 + 3) % 15 + 1) as u8).collect();

        let exact_frames = compute_prefix_frames(&slots, HolonomyAblation::ExactCl06);
        let shuffled_frames = compute_prefix_frames(&slots, HolonomyAblation::ShuffledFrame { seed: 42 });
        let id_frames = compute_prefix_frames(&slots, HolonomyAblation::Identity);

        assert!(id_frames.iter().all(|&f| f == 0));

        // Check exact cocycle law H_{t<-m} * H_{m<-s} == H_{t<-s} on ExactCl06
        let n = slots.len();
        let exact_rel = relative_holonomy_matrix(&exact_frames);
        for t in 0..n {
            for m in 0..n {
                for s in 0..n {
                    let e_tm = exact_rel[t * n + m] as usize;
                    let e_ms = exact_rel[m * n + s] as usize;
                    let e_ts = exact_rel[t * n + s];
                    assert_eq!(cl06.compose[e_tm][e_ms], e_ts);
                }
            }
        }
        assert_eq!(parallel_transport_violations(&slots, &exact_frames), 0);
        let shuf_violations = parallel_transport_violations(&slots, &shuffled_frames);
        assert!(
            shuf_violations > 0,
            "ShuffledFrame equal-budget null control must break Cl+(0,6) parallel transport"
        );
        assert!(parallel_transport_violations(&slots, &id_frames) > 0);
    }

    #[test]
    fn stage2c_cl06_pull_action_is_exact_orthogonal_representation() {
        let cl06 = Cl06Group::get();
        let x: [i32; 8] = [3, -7, 11, -13, 17, -19, 23, -29];
        let y: [i32; 8] = [-5, 9, -2, 14, -8, 6, -12, 4];
        let dot = |a: &[i32; 8], b: &[i32; 8]| -> i64 {
            a.iter()
                .zip(b.iter())
                .map(|(&u, &v)| (u as i64) * (v as i64))
                .sum()
        };
        let xy_dot = dot(&x, &y);

        for f in 0u8..64u8 {
            let fx = apply_cl06_frame_i32(&x, f);
            let fy = apply_cl06_frame_i32(&y, f);
            assert_eq!(unapply_cl06_frame_i32(&fx, f), x);
            assert_eq!(dot(&fx, &fy), xy_dot);
            let mut push_fx = [0i32; 8];
            cl06.apply_8d_i32(f, &x, &mut push_fx);
            assert_eq!(fx, push_fx);

            for g in 0u8..64u8 {
                let gfx = apply_cl06_frame_i32(&fx, g);
                let comp = cl06.compose[g as usize][f as usize];
                assert_eq!(gfx, apply_cl06_frame_i32(&x, comp));
            }
        }
    }

    #[test]
    fn stage2c_wgate_coset_rotation_identity_and_distinct_children() {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let t2 = BinaryTetrahedral2T::build(&cb, &alg);
        let parent_row: Vec<f32> = (0..16)
            .map(|i| (((i * 19 + 5) % 31) as f32 - 15.0) * 0.05)
            .collect();

        let id_rot = rotate_wgate_coset_f32(
            &parent_row,
            cb.quats_f32[t2.coset_reps[0] as usize],
            0.08,
        );
        assert_eq!(id_rot, parent_row);
        assert_eq!(
            rotate_wgate_coset_f32(&parent_row, cb.quats_f32[t2.coset_reps[1] as usize], 0.0),
            parent_row
        );

        let mut children = Vec::new();
        for c in 1..COSET_SPLIT_FACTOR {
            let child = rotate_wgate_coset_f32(
                &parent_row,
                cb.quats_f32[t2.coset_reps[c] as usize],
                0.08,
            );
            assert_ne!(child, parent_row);
            for prev in &children {
                assert_ne!(&child, prev);
            }
            children.push(child);
        }
    }
}
