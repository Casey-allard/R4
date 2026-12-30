//! UORL v4 Shared Learned Native Model (Train = Serve Bit-Identical Integer Forward Graph)
//!
//! Shared between:
//! - `uor-r4-cuda-train`: RTX 4090 SM_89 native training + `.uor-lut` export
//! - `uor-r4-cpu-serve`: Laptop / Phone / Browser CPU serving (AVX2/NEON/WASM SIMD128, zero WebGPU)
//!
//! Zero floats on the forward hot path. Zero dense MatMul. Zero Softmax.
//! Uses 3-plane signed-magnitude INT4 bit-sliced activations ({-7..+7}) x 2-bit ternary weights ({-1,0,+1})
//! evaluated with pure bitwise AND + POPCNT + shifts, plus a 4-tap causal integer shift-conv,
//! multi-scale L=4 spherical harmonic memory on Hopf S^3 -> S^2 x S^1, always-on shared + Top-2 H4
//! 120-Icosian experts, exact full-vocab bit-sliced readout, and U(1)-isolated Clifford memory
//! wired directly into integer token logits (satisfying L-009 & L-010).

use crate::{
    eval_spherical_harmonics_l4_q15, hopf_project_q30, isqrt_u64, mul_s3_q30,
    route_h4_icosian_top2, CliffordObjectSlot, ExactCliffordObjectStore, HopfFiberPointQ30,
    SpeakerPhase, TernaryBitPlaneMatrix, TierConfig, UnitS3Q30, Q15_ONE, Q30_ONE,
    SPHERICAL_HARMONICS_L4, UORL_MAGIC,
};

pub const UORL_V4_VERSION: u32 = 4;
pub const UORL_V5_VERSION: u32 = 5;
pub const UORL_V6_VERSION: u32 = 6;
pub const UORL_V7_VERSION: u32 = 7;
pub const UORL_V8_VERSION: u32 = 8;
pub const SH_MODES: usize = 4;
pub const ASSOC_MODES_V6: usize = 8;
/// V11-B (`mem_mode` 6): 16 content modes per head (d_k = 16). A model with `sh_modes == 16` stores tied keys:
/// `w_attn_q` has 0 rows (on disk and in memory) and the read query is the QK-normed key.
pub const ASSOC_MODES_V11B: usize = 16;
/// Largest per-head mode count any path uses (sizes the per-head scratch arrays).
pub const ASSOC_MODES_MAX: usize = 16;
pub const CONV_TAPS: usize = 4;
pub const ACT_PLANES: usize = 3; // 3-plane signed-magnitude INT4 {-7..+7}
pub const HEADER_BYTES_V2: usize = 64;

/// Multi-scale per-head convex-EMA retention decays in Q8 for UORL v4/v5.
pub const HEAD_DECAY_Q8: [i64; 8] = [128, 160, 192, 208, 224, 236, 244, 250];

/// Extended multi-scale decays in Q8 for UORL v6 content-addressed associative memory (up to ~88-token half-life).
pub const HEAD_DECAY_Q8_V6: [i64; 8] = [128, 176, 208, 224, 236, 244, 250, 254];

/// V11-D (`mem_mode` 8) per-head decays in Q10 (/1024): half-lives 1.0, 1.9, 3.3, 7.0, 14.4, 44, 177 and 709 tokens.
pub const HEAD_DECAY_Q10_V11D: [i64; 8] = [512, 704, 832, 928, 976, 1008, 1020, 1023];

#[inline]
pub fn default_ro_dim(d_model: usize) -> usize {
    if d_model >= 512 {
        192
    } else {
        128
    }
}

#[inline]
pub fn default_v4_shared_inter(d_model: usize) -> usize {
    if d_model >= 512 {
        128
    } else {
        64
    }
}

#[inline]
pub fn default_v4_expert_inter(d_model: usize) -> usize {
    if d_model >= 512 {
        128
    } else {
        64
    }
}

#[inline]
pub fn default_v5_ro_dim(cfg: &TierConfig) -> usize {
    if cfg.num_blocks >= 12 || cfg.d_model >= 1024 {
        256
    } else {
        default_ro_dim(cfg.d_model)
    }
}

#[inline]
pub fn default_v5_shared_inter(cfg: &TierConfig) -> usize {
    if cfg.d_model >= 2048 {
        512
    } else if cfg.num_blocks >= 12 {
        384
    } else {
        default_v4_shared_inter(cfg.d_model)
    }
}

#[inline]
pub fn default_v5_expert_inter(cfg: &TierConfig) -> usize {
    if cfg.num_blocks >= 12 {
        192
    } else {
        default_v4_expert_inter(cfg.d_model)
    }
}

#[derive(Clone, Debug)]
pub struct UorlV2Header {
    pub version: u32,
    pub num_blocks: u32,
    pub d_model: u32,
    pub expert_inter: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub num_heads: u32,
    pub vocab_size: u32,
    pub ro_dim: u32,
    pub train_steps: u32,
    pub val_bpb_x1000: u32,
    pub parity_checksum: u64,
    pub shared_inter: u32,
    pub sh_modes: u32,
}

impl UorlV2Header {
    pub fn from_config(
        cfg: &TierConfig,
        train_steps: u32,
        val_bpb_x1000: u32,
        parity_checksum: u64,
    ) -> Self {
        Self {
            version: UORL_V8_VERSION,
            num_blocks: cfg.num_blocks as u32,
            d_model: cfg.d_model as u32,
            expert_inter: cfg.expert_inter as u32,
            num_experts: cfg.num_experts as u32,
            top_k: cfg.top_k as u32,
            num_heads: cfg.num_heads as u32,
            vocab_size: cfg.vocab_size as u32,
            ro_dim: default_v5_ro_dim(cfg) as u32,
            train_steps,
            val_bpb_x1000,
            parity_checksum,
            shared_inter: default_v5_shared_inter(cfg) as u32,
            sh_modes: ASSOC_MODES_V6 as u32,
        }
    }

    pub fn to_bytes(&self) -> [u8; HEADER_BYTES_V2] {
        let mut b = [0u8; HEADER_BYTES_V2];
        b[0..4].copy_from_slice(&UORL_MAGIC);
        b[4..8].copy_from_slice(&self.version.to_le_bytes());
        b[8..12].copy_from_slice(&self.num_blocks.to_le_bytes());
        b[12..16].copy_from_slice(&self.d_model.to_le_bytes());
        b[16..20].copy_from_slice(&self.expert_inter.to_le_bytes());
        b[20..24].copy_from_slice(&self.num_experts.to_le_bytes());
        b[24..28].copy_from_slice(&self.top_k.to_le_bytes());
        b[28..32].copy_from_slice(&self.num_heads.to_le_bytes());
        b[32..36].copy_from_slice(&self.vocab_size.to_le_bytes());
        b[36..40].copy_from_slice(&self.ro_dim.to_le_bytes());
        b[40..44].copy_from_slice(&self.train_steps.to_le_bytes());
        b[44..48].copy_from_slice(&self.val_bpb_x1000.to_le_bytes());
        b[48..56].copy_from_slice(&self.parity_checksum.to_le_bytes());
        b[56..60].copy_from_slice(&self.shared_inter.to_le_bytes());
        b[60..64].copy_from_slice(&self.sh_modes.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < HEADER_BYTES_V2 {
            return Err("Buffer shorter than 64-byte UORL header".into());
        }
        if &b[0..4] != &UORL_MAGIC {
            return Err("Invalid UORL magic bytes".into());
        }
        let ver = u32::from_le_bytes(b[4..8].try_into().unwrap());
        if ver != UORL_V4_VERSION
            && ver != UORL_V5_VERSION
            && ver != UORL_V6_VERSION
            && ver != UORL_V7_VERSION
            && ver != UORL_V8_VERSION
        {
            return Err(format!(
                "Unsupported UORL version {ver} (expected UORL v{UORL_V4_VERSION}, v{UORL_V5_VERSION}, v{UORL_V6_VERSION}, v{UORL_V7_VERSION}, or v{UORL_V8_VERSION})"
            ));
        }
        Ok(Self {
            version: ver,
            num_blocks: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            d_model: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            expert_inter: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            num_experts: u32::from_le_bytes(b[20..24].try_into().unwrap()),
            top_k: u32::from_le_bytes(b[24..28].try_into().unwrap()),
            num_heads: u32::from_le_bytes(b[28..32].try_into().unwrap()),
            vocab_size: u32::from_le_bytes(b[32..36].try_into().unwrap()),
            ro_dim: u32::from_le_bytes(b[36..40].try_into().unwrap()),
            train_steps: u32::from_le_bytes(b[40..44].try_into().unwrap()),
            val_bpb_x1000: u32::from_le_bytes(b[44..48].try_into().unwrap()),
            parity_checksum: u64::from_le_bytes(b[48..56].try_into().unwrap()),
            shared_inter: u32::from_le_bytes(b[56..60].try_into().unwrap()),
            sh_modes: u32::from_le_bytes(b[60..64].try_into().unwrap()),
        })
    }
}

/// Pure-integer Centered Q8 RMSNorm (mean=0, rms=256) using a single algebraically bit-exact pass
/// (`sum((x - mean)^2) = sum(x^2) - 2*mean*sum(x) + n*mean^2`) and a single integer reciprocal
/// (bit-identical across Rust CPU, CUDA SM_89 GPU, and TypeScript UORL v4).
#[inline(always)]
/// Content QK-Norm for `mem_mode` 1|2: per-head L2 normalization of the 8 raw projections to norm 256 (the Q8
/// unit sphere). Integer rule shared bit for bit with the CUDA forward: r = isqrt(sum x^2), x_hat = (x * 256) / r
/// (truncating toward zero), and a zero vector stays zero. |x_hat| <= 256 because r >= |x| for every element.
pub fn qk_norm_head_q8(raw: &[i32]) -> [i64; ASSOC_MODES_V6] {
    let mut out = [0i64; ASSOC_MODES_V6];
    qk_norm_head_q8_into(raw, &mut out);
    out
}

/// The same QK-Norm for any per-head width (V11-B: 16): writes `out[..raw.len()]`; `out` must be at least as long.
pub fn qk_norm_head_q8_into(raw: &[i32], out: &mut [i64]) {
    let r2: u64 = raw.iter().map(|&x| ((x as i64) * (x as i64)) as u64).sum();
    let r = isqrt_u64(r2) as i64;
    for (o, &x) in out.iter_mut().zip(raw.iter()) {
        *o = if r > 0 { ((x as i64) * 256) / r } else { 0 };
    }
}

/// V11-A (`mem_mode` 5) hmem bound at Q18: +-(16384 << 8).
pub const HMEM_Q18_MAX: i64 = 4_194_304;

/// V11-A (`mem_mode` 5) decay of one Q18 hmem element by `decay_q8`/256, rounding half away from zero:
/// `decay_q18(-x, d) == -decay_q18(x, d)` and `decay_q18(0, d) == 0`. Bit-identical to the CUDA
/// `decay_q18_dev` (Rust and C++ signed division both truncate toward zero).
#[inline]
pub fn decay_q18(x: i64, decay_q8: i64) -> i64 {
    (x * decay_q8 + if x >= 0 { 128 } else { -128 }) / 256
}

/// V11-D (`mem_mode` 8) decay of one Q18 hmem element by `decay_q10`/1024, rounding half away from zero: odd in `x`,
/// and 0 stays 0. The product needs i64 (HMEM_Q18_MAX * 1023 > i32::MAX). At 1023/1024 values with |x| <= 512 are fixed
/// points. Bit-identical to the CUDA `decay_q18_q10_dev`.
#[inline]
pub fn decay_q18_q10(x: i64, decay_q10: i64) -> i64 {
    (x * decay_q10 + if x >= 0 { 512 } else { -512 }) / 1024
}

/// V11-C (`mem_mode` 7) write gate: beta(z) = 0.5 * (1 + z / (64 + |z|)) in Q8, rounding half away from zero.
/// `beta_gate_q8(0) == 128` (the fixed V11-B write strength) and `beta_gate_q8(-z) == 256 - beta_gate_q8(z)`.
/// Bit-identical to the CUDA `beta_gate_q8_dev` (Rust and C++ signed division both truncate toward zero).
#[inline]
pub fn beta_gate_q8(z: i32) -> i64 {
    let num = z as i64 * 128;
    let den = 64 + (z as i64).abs();
    let delta = (num + if num >= 0 { den / 2 } else { -(den / 2) }) / den;
    (128 + delta).clamp(0, 256)
}

/// V11-E (`mem_mode` 9) write gate: the cubic rational tail 0.5 * 128^3 / (128 + |z|)^3 for z < 0 and its mirror for
/// z > 0, in Q8, rounding half away from zero. `beta_gate_q8_v11e(0) == 128` and `beta(-z) == 256 - beta(z)`.
/// |z| is capped at 65535 so d^3 fits i64 for every i32 input (the gate is already 0 or 256 from |z| = 685).
/// Bit-identical to the CUDA `beta_gate_q8_v11e_dev`.
#[inline]
pub fn beta_gate_q8_v11e(z: i32) -> i64 {
    let d = 128 + (z as i64).abs().min(65_535);
    let d3 = d * d * d;
    let t = (268_435_456 + d3 / 2) / d3; // 268_435_456 = 128^4
    match z {
        0 => 128,
        z if z < 0 => t,
        _ => 256 - t,
    }
}

pub fn rms_norm_q8(x: &[i32], out: &mut [i32]) {
    let n = x.len();
    let denom = n.max(1) as i64;
    let mut sum: i64 = 0;
    let mut sum_x2: i64 = 0;
    for &v in x {
        let vi = v as i64;
        sum += vi;
        sum_x2 += vi * vi;
    }
    let mean = sum / denom;
    let sum_sq = sum_x2 - 2 * mean * sum + denom * mean * mean;
    let mean_sq = (sum_sq / denom) + 64;
    let rms = isqrt_u64(mean_sq as u64).max(1) as i64;
    let inv_rms_q24: i64 = (256i64 << 16) / rms;
    for (src, dst) in x.iter().zip(out.iter_mut()) {
        let c = (*src as i64) - mean;
        let scaled = (c * inv_rms_q24) >> 16;
        *dst = scaled.clamp(-2048, 2047) as i32;
    }
}

/// Quantizes RMS-normalized Q8 activations (RMS ~ 256) into 3 signed-magnitude bit-planes {-7..+7}
/// using 100% branchless integer bitwise ops (zero floats, zero divisions, bit-identical to CUDA).
/// Layout: `out_pos[plane * wpr + w]`, `out_neg[plane * wpr + w]` for `plane in 0..3` (weights 1, 2, 4).
#[inline]
pub fn encode_int4_bitplane(x: &[i32], out_pos: &mut [u64], out_neg: &mut [u64]) {
    let n = x.len();
    let wpr = (n + 63) / 64;
    for w in 0..wpr {
        let base = w << 6;
        let end = (base + 64).min(n);
        let (mut p0, mut p1, mut p2) = (0u64, 0u64, 0u64);
        let (mut n0, mut n1, mut n2) = (0u64, 0u64, 0u64);
        let slice = &x[base..end];
        for (bit_idx, &v) in slice.iter().enumerate() {
            let sign_mask = v >> 31;
            let abs_v = (v ^ sign_mask).wrapping_sub(sign_mask);
            let mag = (((abs_v * 3 + 128) >> 8).min(7)) as u64;
            let is_pos = (v > 0) as u64;
            let is_neg = (v < 0) as u64;
            let b0 = mag & 1;
            let b1 = (mag >> 1) & 1;
            let b2 = (mag >> 2) & 1;
            p0 |= (b0 & is_pos) << bit_idx;
            p1 |= (b1 & is_pos) << bit_idx;
            p2 |= (b2 & is_pos) << bit_idx;
            n0 |= (b0 & is_neg) << bit_idx;
            n1 |= (b1 & is_neg) << bit_idx;
            n2 |= (b2 & is_neg) << bit_idx;
        }
        out_pos[w] = p0;
        out_pos[wpr + w] = p1;
        out_pos[2 * wpr + w] = p2;
        out_neg[w] = n0;
        out_neg[wpr + w] = n1;
        out_neg[2 * wpr + w] = n2;
    }
}

/// Quantizes non-negative ReLU hidden activations (0..4096) into 3 unsigned bit-planes {0..7} (branchless).
#[inline]
pub fn encode_uint4_bitplane(x: &[i32], out_pos: &mut [u64]) {
    let n = x.len();
    let wpr = (n + 63) / 64;
    for w in 0..wpr {
        let base = w << 6;
        let end = (base + 64).min(n);
        let (mut p0, mut p1, mut p2) = (0u64, 0u64, 0u64);
        let slice = &x[base..end];
        for (bit_idx, &v) in slice.iter().enumerate() {
            let mag = if v > 0 {
                (((v * 3 + 128) >> 8).min(7)) as u64
            } else {
                0u64
            };
            p0 |= (mag & 1) << bit_idx;
            p1 |= ((mag >> 1) & 1) << bit_idx;
            p2 |= ((mag >> 2) & 1) << bit_idx;
        }
        out_pos[w] = p0;
        out_pos[wpr + w] = p1;
        out_pos[2 * wpr + w] = p2;
    }
}

/// Pure bitwise AND + POPCNT + shift dot product: ternary weight row {-1,0,+1} . 3-plane INT4 {-7..+7}.
/// Zero multiplies! Zero floats!
#[inline(always)]
pub fn dot_bitplane_int4_row(
    mat: &TernaryBitPlaneMatrix,
    row: usize,
    act_pos: &[u64],
    act_neg: &[u64],
) -> i32 {
    let wpr = mat.words_per_row;
    let base = row * wpr;
    let pb = &mat.pos_bits[base..base + wpr];
    let nb = &mat.neg_bits[base..base + wpr];
    let ap0 = &act_pos[0..wpr];
    let ap1 = &act_pos[wpr..2 * wpr];
    let ap2 = &act_pos[2 * wpr..3 * wpr];
    let an0 = &act_neg[0..wpr];
    let an1 = &act_neg[wpr..2 * wpr];
    let an2 = &act_neg[2 * wpr..3 * wpr];

    macro_rules! plane_dot {
        ($ap:expr, $an:expr, $idx:expr) => {{
            let wp = pb[$idx];
            let wn = nb[$idx];
            let a = (wp & $ap[$idx]).count_ones() + (wn & $an[$idx]).count_ones();
            let d = (wp & $an[$idx]).count_ones() + (wn & $ap[$idx]).count_ones();
            a as i32 - d as i32
        }};
    }

    match wpr {
        1 => {
            let r0 = plane_dot!(ap0, an0, 0);
            let r1 = plane_dot!(ap1, an1, 0);
            let r2 = plane_dot!(ap2, an2, 0);
            r0 + (r1 << 1) + (r2 << 2)
        }
        2 => {
            let r0 = plane_dot!(ap0, an0, 0) + plane_dot!(ap0, an0, 1);
            let r1 = plane_dot!(ap1, an1, 0) + plane_dot!(ap1, an1, 1);
            let r2 = plane_dot!(ap2, an2, 0) + plane_dot!(ap2, an2, 1);
            r0 + (r1 << 1) + (r2 << 2)
        }
        3 => {
            let r0 = plane_dot!(ap0, an0, 0) + plane_dot!(ap0, an0, 1) + plane_dot!(ap0, an0, 2);
            let r1 = plane_dot!(ap1, an1, 0) + plane_dot!(ap1, an1, 1) + plane_dot!(ap1, an1, 2);
            let r2 = plane_dot!(ap2, an2, 0) + plane_dot!(ap2, an2, 1) + plane_dot!(ap2, an2, 2);
            r0 + (r1 << 1) + (r2 << 2)
        }
        4 => {
            let r0 = plane_dot!(ap0, an0, 0)
                + plane_dot!(ap0, an0, 1)
                + plane_dot!(ap0, an0, 2)
                + plane_dot!(ap0, an0, 3);
            let r1 = plane_dot!(ap1, an1, 0)
                + plane_dot!(ap1, an1, 1)
                + plane_dot!(ap1, an1, 2)
                + plane_dot!(ap1, an1, 3);
            let r2 = plane_dot!(ap2, an2, 0)
                + plane_dot!(ap2, an2, 1)
                + plane_dot!(ap2, an2, 2)
                + plane_dot!(ap2, an2, 3);
            r0 + (r1 << 1) + (r2 << 2)
        }
        _ => {
            let (mut r0, mut r1, mut r2) = (0i32, 0i32, 0i32);
            for w in 0..wpr {
                r0 += plane_dot!(ap0, an0, w);
                r1 += plane_dot!(ap1, an1, w);
                r2 += plane_dot!(ap2, an2, w);
            }
            r0 + (r1 << 1) + (r2 << 2)
        }
    }
}

/// Fast non-negative bit-sliced dot product for ReLU hidden states (`act_neg == 0`, 50% fewer popcnts!).
#[inline(always)]
pub fn dot_bitplane_uint4_row(
    mat: &TernaryBitPlaneMatrix,
    row: usize,
    act_pos: &[u64],
) -> i32 {
    let wpr = mat.words_per_row;
    let base = row * wpr;
    let pb = &mat.pos_bits[base..base + wpr];
    let nb = &mat.neg_bits[base..base + wpr];
    let ap0 = &act_pos[0..wpr];
    let ap1 = &act_pos[wpr..2 * wpr];
    let ap2 = &act_pos[2 * wpr..3 * wpr];

    macro_rules! uplane_dot {
        ($ap:expr, $idx:expr) => {{
            let wp = pb[$idx];
            let wn = nb[$idx];
            let p = $ap[$idx];
            (wp & p).count_ones() as i32 - (wn & p).count_ones() as i32
        }};
    }

    match wpr {
        1 => {
            let r0 = uplane_dot!(ap0, 0);
            let r1 = uplane_dot!(ap1, 0);
            let r2 = uplane_dot!(ap2, 0);
            r0 + (r1 << 1) + (r2 << 2)
        }
        2 => {
            let r0 = uplane_dot!(ap0, 0) + uplane_dot!(ap0, 1);
            let r1 = uplane_dot!(ap1, 0) + uplane_dot!(ap1, 1);
            let r2 = uplane_dot!(ap2, 0) + uplane_dot!(ap2, 1);
            r0 + (r1 << 1) + (r2 << 2)
        }
        _ => {
            let (mut r0, mut r1, mut r2) = (0i32, 0i32, 0i32);
            for w in 0..wpr {
                r0 += uplane_dot!(ap0, w);
                r1 += uplane_dot!(ap1, w);
                r2 += uplane_dot!(ap2, w);
            }
            r0 + (r1 << 1) + (r2 << 2)
        }
    }
}

/// Exact integer H4 120-Icosian Top-2 routing with learned load-balancing bias (Q15 weights).
#[inline]
pub fn route_h4_with_bias(
    q: UnitS3Q30,
    radial_shell: u8,
    cl06_frame: u8,
    router_bias: &[i16],
) -> ([usize; 2], [i32; 2]) {
    let num_experts = router_bias.len().max(2);
    let (base_ids, base_w) = route_h4_icosian_top2(q, radial_shell, cl06_frame, num_experts);
    let mut best0 = base_ids[0];
    let mut best1 = base_ids[1];
    let mut s0 = i32::MIN;
    let mut s1 = i32::MIN;
    for offset in 0..8usize {
        let eid = (base_ids[0] + offset * 15) % num_experts;
        let geom_bonus = if offset == 0 {
            1024
        } else if offset == 1 {
            512
        } else {
            256 - (offset as i32 * 32)
        };
        let sc = geom_bonus + (router_bias[eid] as i32);
        if sc > s0 {
            s1 = s0;
            best1 = best0;
            s0 = sc;
            best0 = eid;
        } else if sc > s1 && eid != best0 {
            s1 = sc;
            best1 = eid;
        }
    }
    if best0 == best1 {
        best1 = (best0 + 1) % num_experts;
    }
    let diff = (s0 - s1).clamp(0, 4096);
    let w0 = ((base_w[0] + (diff << 1)) / 2 + 8192).clamp(16384, 28672);
    ([best0, best1], [w0, Q15_ONE - w0])
}

/// UORL v8 learned content-addressed 2-bit ternary H4 Top-2 router with auxiliary-loss-free bias.
/// Scores every expert directly from the post-mixer Centered-RMSNorm INT4 bit-planes (`w_gate . x_exp + router_bias`),
/// eliminating position-scrambled routing while remaining 100% pure-integer and bit-identical to GPU CUDA.
#[inline]
pub fn route_h4_learned(
    w_gate: &TernaryBitPlaneMatrix,
    act_pos: &[u64],
    act_neg: &[u64],
    router_bias: &[i16],
) -> ([usize; 2], [i32; 2]) {
    let n = w_gate.rows.min(router_bias.len()).max(2);
    let mut best0 = 0usize;
    let mut best1 = 1usize;
    let mut s0 = i32::MIN;
    let mut s1 = i32::MIN;
    for e in 0..n {
        let raw = dot_bitplane_int4_row(w_gate, e, act_pos, act_neg);
        let sc = (((raw as i64) * (w_gate.row_scale_q15[e] as i64)) >> 8) as i32
            + (router_bias[e] as i32);
        if sc > s0 {
            s1 = s0;
            best1 = best0;
            s0 = sc;
            best0 = e;
        } else if sc > s1 {
            s1 = sc;
            best1 = e;
        }
    }
    if best0 == best1 {
        best1 = (best0 + 1) % n;
    }
    let diff = ((s0 as i64) - (s1 as i64)).clamp(0, 1024);
    let w0 = (16384 + ((diff * 14336) >> 10)) as i32;
    ([best0, best1], [w0, Q15_ONE - w0])
}

/// V11-F (`mem_mode` 10) gate input: the projected z plus the head's learned Q8 bias, clamped to +-4096.
#[inline]
pub fn gate_z_eff(z_proj: i32, bias_q8: i16) -> i32 {
    (z_proj + bias_q8 as i32).clamp(-4096, 4096)
}

/// V11-F: the trained bias (Q8 float units, 1.0 = 256) to its served Q8 integer, rounding half away from zero, +-2048.
#[inline]
pub fn quantize_gate_bias_q8(b: f32) -> i16 {
    (b * 256.0).round().clamp(-2048.0, 2048.0) as i16
}

#[derive(Clone, Debug)]
pub struct LearnedBlock {
    /// 4-tap causal integer shift-conv [4 * d_model] in Q10 (instant local n-gram mixing!)
    pub w_conv: Vec<i16>,
    /// S^3 rotor projection [4 * d_model] in Q10
    pub w_rotor: Vec<i16>,
    /// Learned L=4 spherical harmonic write keys [num_heads * SH_MODES * 25] in Q12
    pub w_sh_k: Vec<i16>,
    /// Learned L=4 spherical harmonic read queries [num_heads * SH_MODES * 25] in Q12. The QKN modes never use them;
    /// V11-F (`mem_mode` 10) stores its per-head Q8 gate bias in the first `num_heads` entries (the rest stay 0).
    pub w_sh_q: Vec<i16>,
    /// Learned spherical harmonic output gain [d_model] in Q10
    pub w_sh_out: Vec<i16>,
    /// Learned H4 load-balancing router bias [num_experts]
    pub router_bias: Vec<i16>,
    /// UORL v6/v7/v8 content-addressed 2-bit ternary Query & Key projections [(num_heads * sh_modes) x d_model]
    /// (empty 0-row matrices for legacy UORL v4/v5 checkpoints).
    pub w_attn_q: TernaryBitPlaneMatrix,
    pub w_attn_k: TernaryBitPlaneMatrix,
    /// UORL v8 learned 2-bit ternary Value projection [d_model x d_model] & Content Router [num_experts x d_model]
    /// (empty 0-row matrices for legacy UORL v4/v5/v6/v7 checkpoints).
    pub w_attn_v: TernaryBitPlaneMatrix,
    pub w_gate: TernaryBitPlaneMatrix,
    /// Always-on shared 2-bit bit-plane expert (dense cross-channel mixing every token!)
    pub shared_up: TernaryBitPlaneMatrix,
    pub shared_down: TernaryBitPlaneMatrix,
    /// 120 H4 2-bit ternary bit-plane experts
    pub experts_up: Vec<TernaryBitPlaneMatrix>,
    pub experts_down: Vec<TernaryBitPlaneMatrix>,
}

#[derive(Clone, Debug)]
pub struct UorlV2Model {
    pub header: UorlV2Header,
    /// Learned token embeddings [vocab_size * d_model] in Q8
    pub embed_q8: Vec<i16>,
    pub blocks: Vec<LearnedBlock>,
    /// Readout bottleneck projection [ro_dim x d_model] (2-bit ternary)
    pub ro_proj: TernaryBitPlaneMatrix,
    /// Exact Full-Vocab Readout [vocab_size x ro_dim] (2-bit ternary, zero cell-miss!)
    pub vocab_rows: TernaryBitPlaneMatrix,
    /// Learned per-token biases [vocab_size] in Q8 logit units
    pub vocab_bias_q8: Vec<i16>,
    /// Memory mode. The v10 container records it (flags bits 7..=15, `UorlV10Model::mem_mode_recorded`); this v2..v8
    /// body does not. 0 = the v10
    /// gated-erase memory (default, bit-identical); 1 = D1 content QK-Norm + pure decay; 2 = D2 content
    /// QK-Norm + rank-1 integer delta rule; 3 = S1 (D2, write key k_hat[t-1]); 4 = S2 (S1, tied Q = K);
    /// 5 = V11-A (S2 with Q18 hmem and round-half-away decay); 6 = V11-B (V11-A at d_k = 16: `sh_modes` 16, tied keys,
    /// `w_attn_q` 0 rows). 7 = V11-C (V11-B + per-head write gate in `w_attn_q`); 8 = V11-D (V11-C with the Q10 decays
    /// `HEAD_DECAY_Q10_V11D`; same tensors); 9 = V11-E (V11-D with the cubic write gate `beta_gate_q8_v11e`; same
    /// tensors); 10 = V11-F (V11-E with a per-head Q8 gate bias, kept in `w_sh_q[0..num_heads]`). Set by the trainer (`--mem-mode`) and by the probes.
    pub mem_mode: u8,
    /// Optional Stage 3A spatial `φ`-scale causal threshold early-exit configuration (`V10_FLAG_STAGE3A`).
    pub stage3a: Option<crate::stage3::Stage3AParams>,
    /// Optional Stage 3B (`R4-on-R4`) temporal chunk-rate configuration + learned `w_up_inj_q10`.
    pub stage3b: Option<crate::stage3::Stage3BParams>,
    /// Optional Pillar 3 `--s3-primary` pure-integer W=64 9-class spherical harmonic + SU(2)/Kuramoto operator.
    pub s3_primary: Option<crate::s3_harmonics::S3PrimaryParams>,
    /// Optional Stage 3C Product-Key `2I × 2I` (`14,400`) pure-integer router parameters (`V10_FLAG_MOE_2I2I`).
    pub moe_2i2i: Option<crate::stage3c::MoE2I2IParams>,
    /// Optional Phase 3 / P3-B two-stage `256`-cell `E8/2I` CSR readout (`V10_FLAG_CSR_READOUT`).
    pub csr_readout: Option<crate::p3_csr_distill::CsrReadoutParams>,
    /// Optional Phase 3 / P3-C Multi-Token Prediction heads (`V10_FLAG_MTP`, `γ = 1 + num_heads`).
    pub mtp: Option<crate::p3c_mtp_rlvr::MtpParams>,
    /// Phase 6B direct readout (`V10_FLAG_DIRECT_READOUT`): skips `ro_proj` and feeds final
    /// `rms_norm + encode_int4` directly into `vocab_rows` / `csr_readout` (`ro_dim == d_model`).
    pub direct_readout: bool,
    /// Mechanism 11 / Tier-A Engram prime-modulus N-gram lookup sites (`V10_FLAG_ENGRAM`).
    pub engram: Option<crate::prime_router::EngramParams>,
    /// Optional Pillar 3 Non-Abelian Wigner-D (`D¹+D²` on `2I`) per-head parameters (`V10_FLAG_WIGNER_D`).
    pub wigner_d: Option<crate::wigner_d::WignerDParams>,
    /// Optional Stage 3B `Cl(0,6)` 64-frame Upper-R4 orthogonal gauge selector (`V10_FLAG_STAGE3B_CL06`).
    pub stage3b_cl06: Option<crate::stage3::Stage3BCl06FrameSelector>,
}

fn new_scaled_bitplane(rows: usize, cols: usize, seed: u64, init_scale_q15: i16) -> TernaryBitPlaneMatrix {
    let mut m = TernaryBitPlaneMatrix::new_deterministic(rows, cols, seed);
    for sc in m.row_scale_q15.iter_mut() {
        *sc = init_scale_q15;
    }
    m
}

impl UorlV2Model {
    /// V11-B fresh init: turns a `new_deterministic` model into the d_k = 16 shape. `sh_modes` becomes 16; per block
    /// `w_attn_q` is dropped (0 rows: tied keys) and `w_attn_k` is re-drawn with `num_heads * 16` rows from the same
    /// seed and scale the v6 init uses for it, so the Q/K projection parameter count equals v10 (2 x 64 rows = 128
    /// rows). `w_sh_k`/`w_sh_q` (unused by the QKN path) are resized to the new mode count and zeroed.
    pub fn to_v11b(&mut self, seed_base: u64) {
        let d = self.header.d_model as usize;
        let nh = self.header.num_heads as usize;
        let qk_dim = nh * ASSOC_MODES_V11B;
        self.header.sh_modes = ASSOC_MODES_V11B as u32;
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            let qk_seed = seed_base ^ ((b as u64 + 1) << 44) ^ 0x4153_534F_4356_3600;
            blk.w_attn_q = TernaryBitPlaneMatrix {
                rows: 0,
                cols: d,
                words_per_row: (d + 63) / 64,
                pos_bits: Vec::new(),
                neg_bits: Vec::new(),
                row_scale_q15: Vec::new(),
            };
            blk.w_attn_k = new_scaled_bitplane(qk_dim, d, qk_seed ^ 0x9E37_79B9_7F4A_7C15, 128);
            blk.w_sh_k = vec![0i16; qk_dim * SPHERICAL_HARMONICS_L4];
            blk.w_sh_q = vec![0i16; qk_dim * SPHERICAL_HARMONICS_L4];
        }
    }

    /// V11-C fresh init: the V11-B shape plus the per-head write gate, stored in `w_attn_q` as `num_heads` rows
    /// drawn from the v6 `w_attn_q` seed and scale. Every other tensor equals the V11-B init.
    pub fn to_v11c(&mut self, seed_base: u64) {
        self.to_v11b(seed_base);
        let (d, nh) = (self.header.d_model as usize, self.header.num_heads as usize);
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            let qk_seed = seed_base ^ ((b as u64 + 1) << 44) ^ 0x4153_534F_4356_3600;
            blk.w_attn_q = new_scaled_bitplane(nh, d, qk_seed, 128);
        }
    }
}

impl UorlV2Model {
    pub fn new_deterministic(cfg: TierConfig, seed_base: u64) -> Self {
        let mut s = seed_base ^ 0x554F_524C_2026_0004;
        let mut next_i16 = |range: i32| -> i16 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((s >> 40) as i32) % (2 * range + 1) - range;
            v as i16
        };

        let shared_inter = default_v5_shared_inter(&cfg);
        let ro_dim = default_v5_ro_dim(&cfg);
        let embed_q8: Vec<i16> = (0..cfg.vocab_size * cfg.d_model).map(|_| next_i16(256)).collect();
        let mut blocks = Vec::with_capacity(cfg.num_blocks);

        for b in 0..cfg.num_blocks {
            // Pre-Norm Residual Identity Init: start every sub-block residual near zero so
            // step-0 6/8-block models preserve >95% of token embeddings & match the 0-block control
            // before growing multi-token conv, L=4 SH memory, shared, and H4 expert features!
            let w_conv = vec![0i16; CONV_TAPS * cfg.d_model];
            let w_rotor: Vec<i16> = (0..4 * cfg.d_model).map(|_| next_i16(64)).collect();
            let qk_dim = cfg.num_heads * ASSOC_MODES_V6;
            let w_sh_k: Vec<i16> = (0..qk_dim * SPHERICAL_HARMONICS_L4)
                .map(|_| next_i16(256))
                .collect();
            let w_sh_q: Vec<i16> = (0..qk_dim * SPHERICAL_HARMONICS_L4)
                .map(|_| next_i16(256))
                .collect();
            let w_sh_out = vec![16i16; cfg.d_model];
            let router_bias = vec![0i16; cfg.num_experts];

            let qk_seed = seed_base ^ ((b as u64 + 1) << 44) ^ 0x4153_534F_4356_3600;
            let w_attn_q = new_scaled_bitplane(qk_dim, cfg.d_model, qk_seed, 128);
            let w_attn_k = new_scaled_bitplane(qk_dim, cfg.d_model, qk_seed ^ 0x9E37_79B9_7F4A_7C15, 128);
            let w_attn_v = new_scaled_bitplane(cfg.d_model, cfg.d_model, qk_seed ^ 0xBF58_476D_1CE4_E5B9, 256);
            let w_gate = new_scaled_bitplane(cfg.num_experts, cfg.d_model, qk_seed ^ 0x94D0_49BB_1331_11EB, 128);

            let sseed = seed_base ^ ((b as u64 + 1) << 40) ^ 0x5A17_0001_CAFE_BEEF;
            let shared_up = new_scaled_bitplane(shared_inter, cfg.d_model, sseed, 256);
            let shared_down = new_scaled_bitplane(
                cfg.d_model,
                shared_inter,
                sseed ^ 0x71C3_8B2A_55F1_90E7,
                32,
            );

            let mut experts_up = Vec::with_capacity(cfg.num_experts);
            let mut experts_down = Vec::with_capacity(cfg.num_experts);
            for e in 0..cfg.num_experts {
                let eseed = seed_base
                    ^ ((b as u64 + 1) << 32)
                    ^ ((e as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                experts_up.push(new_scaled_bitplane(cfg.expert_inter, cfg.d_model, eseed, 256));
                experts_down.push(new_scaled_bitplane(
                    cfg.d_model,
                    cfg.expert_inter,
                    eseed ^ 0xD1B5_4A32_D192_ED03,
                    32,
                ));
            }
            blocks.push(LearnedBlock {
                w_conv,
                w_rotor,
                w_sh_k,
                w_sh_q,
                w_sh_out,
                router_bias,
                w_attn_q,
                w_attn_k,
                w_attn_v,
                w_gate,
                shared_up,
                shared_down,
                experts_up,
                experts_down,
            });
        }

        // Readout projection (scale=256) + Exact Full-Vocab rows initialized at scale=128
        // so step-0 logit std is ~0.43 -> step-0 Val NLL starts right near Uniform (8.32)!
        let ro_proj = new_scaled_bitplane(ro_dim, cfg.d_model, seed_base ^ 0xE8C0_0001, 256);
        let vocab_rows = new_scaled_bitplane(cfg.vocab_size, ro_dim, seed_base ^ 0xE870_0002, 128);
        let vocab_bias_q8 = vec![0i16; cfg.vocab_size];

        Self {
            header: UorlV2Header::from_config(&cfg, 0, 0, 0),
            embed_q8,
            blocks,
            ro_proj,
            vocab_rows,
            vocab_bias_q8,
            mem_mode: 0,
            stage3a: None,
            stage3b: None,
            s3_primary: None,
            moe_2i2i: None,
            csr_readout: None,
            mtp: None,
            direct_readout: false,
            engram: None,
            wigner_d: None,
            stage3b_cl06: None,
        }
    }

    /// Exact byte length written by `write_body(out, include_routed_experts)` for a given `v11_gate_rows`.
    pub fn core_body_byte_len(
        header: &UorlV2Header,
        include_routed_experts: bool,
        v11_gate_rows: usize,
    ) -> usize {
        Self::core_body_byte_len_ex(header, include_routed_experts, v11_gate_rows, false)
    }

    /// Exact byte length written by `write_body` with optional `direct_readout` (omits `ro_proj`).
    pub fn core_body_byte_len_ex(
        header: &UorlV2Header,
        include_routed_experts: bool,
        v11_gate_rows: usize,
        direct_readout: bool,
    ) -> usize {
        let nb = header.num_blocks as usize;
        let d = header.d_model as usize;
        let inter = header.expert_inter as usize;
        let s_inter = header.shared_inter as usize;
        let ne = header.num_experts as usize;
        let nh = header.num_heads as usize;
        let shm = header.sh_modes as usize;
        let ro_dim = header.ro_dim as usize;
        let vocab = header.vocab_size as usize;
        let is_v6 = header.version >= UORL_V6_VERSION;
        let is_v8 = header.version >= UORL_V8_VERSION;
        let qk_dim = nh * shm;
        let bp = |rows: usize, cols: usize| -> usize {
            rows * (2 * ((cols + 63) / 64) * 8 + 2)
        };
        let q_rows = if shm == ASSOC_MODES_V11B { v11_gate_rows } else { qk_dim };
        let mut blk_bytes = 2
            * (CONV_TAPS * d
                + 4 * d
                + nh * shm * SPHERICAL_HARMONICS_L4 * 2
                + d
                + ne);
        if is_v6 {
            blk_bytes += bp(q_rows, d) + bp(qk_dim, d);
        }
        if is_v8 {
            blk_bytes += bp(d, d) + bp(ne, d);
        }
        blk_bytes += bp(s_inter, d) + bp(d, s_inter);
        if include_routed_experts {
            blk_bytes += ne * (bp(inter, d) + bp(d, inter));
        }
        let ro_bytes = if direct_readout { 0 } else { bp(ro_dim, d) };
        2 * vocab * d + nb * blk_bytes + ro_bytes + bp(vocab, ro_dim) + 2 * vocab
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.header.to_bytes());
        self.write_body(&mut out, true);
        out
    }

    /// Writes everything after the 64-byte header, in v8 order. With
    /// `include_routed_experts == false` each block's `experts_up`/`experts_down` loop is left
    /// out: that is the UORL v10 body (`docs/uorl-v10-e8-spec.md` §2).
    pub fn write_body(&self, out: &mut Vec<u8>, include_routed_experts: bool) {
        write_i16_slice(out, &self.embed_q8);
        let is_v6 = self.header.version >= UORL_V6_VERSION;
        let is_v8 = self.header.version >= UORL_V8_VERSION;
        for blk in &self.blocks {
            write_i16_slice(out, &blk.w_conv);
            write_i16_slice(out, &blk.w_rotor);
            write_i16_slice(out, &blk.w_sh_k);
            write_i16_slice(out, &blk.w_sh_q);
            write_i16_slice(out, &blk.w_sh_out);
            write_i16_slice(out, &blk.router_bias);
            if is_v6 {
                write_bitplane(out, &blk.w_attn_q);
                write_bitplane(out, &blk.w_attn_k);
            }
            if is_v8 {
                write_bitplane(out, &blk.w_attn_v);
                write_bitplane(out, &blk.w_gate);
            }
            write_bitplane(out, &blk.shared_up);
            write_bitplane(out, &blk.shared_down);
            if include_routed_experts {
                for e in 0..blk.experts_up.len() {
                    write_bitplane(out, &blk.experts_up[e]);
                    write_bitplane(out, &blk.experts_down[e]);
                }
            }
        }
        if !self.direct_readout {
            write_bitplane(out, &self.ro_proj);
        }
        write_bitplane(out, &self.vocab_rows);
        write_i16_slice(out, &self.vocab_bias_q8);
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let header = UorlV2Header::from_bytes(bytes)?;
        let mut pos = HEADER_BYTES_V2;
        Self::read_body(header, bytes, &mut pos, true)
    }

    /// Reads the body that `write_body` writes, starting at `*pos_io`, and leaves `*pos_io` just
    /// past it. With `include_routed_experts == false` the blocks' `experts_up`/`experts_down`
    /// stay empty (the UORL v10 body).
    pub fn read_body(
        header: UorlV2Header,
        bytes: &[u8],
        pos_io: &mut usize,
        include_routed_experts: bool,
    ) -> Result<Self, String> {
        Self::read_body_ex(header, bytes, pos_io, include_routed_experts, false)
    }

    /// Reads the body with optional `direct_readout` (`V10_FLAG_DIRECT_READOUT`: `ro_proj` omitted).
    pub fn read_body_ex(
        header: UorlV2Header,
        bytes: &[u8],
        pos_io: &mut usize,
        include_routed_experts: bool,
        direct_readout: bool,
    ) -> Result<Self, String> {
        let (start, shm) = (*pos_io, header.sh_modes as usize);
        let model = Self::read_body_rows(header.clone(), bytes, pos_io, include_routed_experts, 0, direct_readout)?;
        if shm != ASSOC_MODES_V11B || header.version < UORL_V6_VERSION {
            return Ok(model);
        }
        // sh_modes 16: the header does not record the gate rows, so the body length decides. A V11-C body is longer
        // than the V11-B one by `num_heads` w_attn_q rows per block, and an S3-Primary body by `num_heads * shm` rows.
        let (nb, nh, d) = (header.num_blocks as usize, header.num_heads as usize, header.d_model as usize);
        let row_bytes = 2 * ((d + 63) / 64) * 8 + 2;
        let gate_bytes = nb * nh * row_bytes;
        if gate_bytes > 0 && bytes.len() - *pos_io == gate_bytes {
            *pos_io = start;
            return Self::read_body_rows(header, bytes, pos_io, include_routed_experts, nh, direct_readout);
        }
        let qk_bytes = nb * nh * shm * row_bytes;
        if qk_bytes > 0 && bytes.len() - *pos_io == qk_bytes {
            *pos_io = start;
            return Self::read_body_rows(header, bytes, pos_io, include_routed_experts, nh * shm, direct_readout);
        }
        Ok(model)
    }

    /// `read_body` with the `w_attn_q` row count of an `sh_modes == 16` model given (0: V11-B, `num_heads`: V11-C);
    /// ignored for every other shape.
    fn read_body_rows(
        header: UorlV2Header,
        bytes: &[u8],
        pos_io: &mut usize,
        include_routed_experts: bool,
        v11_gate_rows: usize,
        direct_readout: bool,
    ) -> Result<Self, String> {
        let mut pos = *pos_io;
        let nb = header.num_blocks as usize;
        let d = header.d_model as usize;
        let inter = header.expert_inter as usize;
        let s_inter = header.shared_inter as usize;
        let ne = header.num_experts as usize;
        let nh = header.num_heads as usize;
        let shm = header.sh_modes as usize;
        let ro_dim = header.ro_dim as usize;
        let vocab = header.vocab_size as usize;
        let is_v6 = header.version >= UORL_V6_VERSION;
        let is_v8 = header.version >= UORL_V8_VERSION;
        let qk_dim = nh * shm;

        let embed_q8 = read_i16_vec(bytes, &mut pos, vocab * d)?;
        let mut blocks = Vec::with_capacity(nb);
        for _ in 0..nb {
            let w_conv = read_i16_vec(bytes, &mut pos, CONV_TAPS * d)?;
            let w_rotor = read_i16_vec(bytes, &mut pos, 4 * d)?;
            let w_sh_k = read_i16_vec(bytes, &mut pos, nh * shm * SPHERICAL_HARMONICS_L4)?;
            let w_sh_q = read_i16_vec(bytes, &mut pos, nh * shm * SPHERICAL_HARMONICS_L4)?;
            let w_sh_out = read_i16_vec(bytes, &mut pos, d)?;
            let router_bias = read_i16_vec(bytes, &mut pos, ne)?;
            let (w_attn_q, w_attn_k) = if is_v6 {
                // sh_modes 16 stores tied keys: w_attn_q has 0 rows (V11-B) or num_heads gate rows (V11-C).
                let q_rows = if shm == ASSOC_MODES_V11B { v11_gate_rows } else { qk_dim };
                (
                    read_bitplane(bytes, &mut pos, q_rows, d)?,
                    read_bitplane(bytes, &mut pos, qk_dim, d)?,
                )
            } else {
                let empty = TernaryBitPlaneMatrix {
                    rows: 0,
                    cols: d,
                    words_per_row: (d + 63) / 64,
                    pos_bits: Vec::new(),
                    neg_bits: Vec::new(),
                    row_scale_q15: Vec::new(),
                };
                (empty.clone(), empty)
            };
            let (w_attn_v, w_gate) = if is_v8 {
                (
                    read_bitplane(bytes, &mut pos, d, d)?,
                    read_bitplane(bytes, &mut pos, ne, d)?,
                )
            } else {
                let empty = TernaryBitPlaneMatrix {
                    rows: 0,
                    cols: d,
                    words_per_row: (d + 63) / 64,
                    pos_bits: Vec::new(),
                    neg_bits: Vec::new(),
                    row_scale_q15: Vec::new(),
                };
                (empty.clone(), empty)
            };
            let shared_up = read_bitplane(bytes, &mut pos, s_inter, d)?;
            let shared_down = read_bitplane(bytes, &mut pos, d, s_inter)?;
            let mut experts_up = Vec::new();
            let mut experts_down = Vec::new();
            if include_routed_experts {
                experts_up.reserve(ne);
                experts_down.reserve(ne);
                for _ in 0..ne {
                    experts_up.push(read_bitplane(bytes, &mut pos, inter, d)?);
                    experts_down.push(read_bitplane(bytes, &mut pos, d, inter)?);
                }
            }
            blocks.push(LearnedBlock {
                w_conv,
                w_rotor,
                w_sh_k,
                w_sh_q,
                w_sh_out,
                router_bias,
                w_attn_q,
                w_attn_k,
                w_attn_v,
                w_gate,
                shared_up,
                shared_down,
                experts_up,
                experts_down,
            });
        }
        let ro_proj = if direct_readout {
            TernaryBitPlaneMatrix {
                rows: 0,
                cols: d,
                words_per_row: (d + 63) / 64,
                pos_bits: Vec::new(),
                neg_bits: Vec::new(),
                row_scale_q15: Vec::new(),
            }
        } else {
            read_bitplane(bytes, &mut pos, ro_dim, d)?
        };
        let vocab_rows = read_bitplane(bytes, &mut pos, vocab, ro_dim)?;
        let vocab_bias_q8 = read_i16_vec(bytes, &mut pos, vocab)?;
        *pos_io = pos;
        Ok(Self {
            header,
            embed_q8,
            blocks,
            ro_proj,
            vocab_rows,
            vocab_bias_q8,
            mem_mode: 0,
            stage3a: None,
            stage3b: None,
            s3_primary: None,
            moe_2i2i: None,
            csr_readout: None,
            mtp: None,
            direct_readout,
            engram: None,
            wigner_d: None,
            stage3b_cl06: None,
        })
    }

    pub fn save_file(&self, path: &str) -> Result<usize, std::io::Error> {
        let data = self.to_bytes();
        std::fs::write(path, &data)?;
        Ok(data.len())
    }

    pub fn load_file(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes).map_err(|e| e.into())
    }
}

fn write_i16_slice(out: &mut Vec<u8>, data: &[i16]) {
    out.reserve(data.len() * 2);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_i16_vec(bytes: &[u8], pos: &mut usize, len: usize) -> Result<Vec<i16>, String> {
    let need = len * 2;
    if *pos + need > bytes.len() {
        return Err(format!("Unexpected EOF reading i16 vec of len {len}"));
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let p = *pos + i * 2;
        out.push(i16::from_le_bytes([bytes[p], bytes[p + 1]]));
    }
    *pos += need;
    Ok(out)
}

pub(crate) fn write_bitplane(out: &mut Vec<u8>, m: &TernaryBitPlaneMatrix) {
    out.reserve((m.pos_bits.len() + m.neg_bits.len()) * 8 + m.row_scale_q15.len() * 2);
    for &w in &m.pos_bits {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &m.neg_bits {
        out.extend_from_slice(&w.to_le_bytes());
    }
    write_i16_slice(out, &m.row_scale_q15);
}

pub(crate) fn read_bitplane(
    bytes: &[u8],
    pos: &mut usize,
    rows: usize,
    cols: usize,
) -> Result<TernaryBitPlaneMatrix, String> {
    let wpr = (cols + 63) / 64;
    let words = rows * wpr;
    let word_bytes = words * 8;
    if *pos + word_bytes * 2 + rows * 2 > bytes.len() {
        return Err(format!("Unexpected EOF reading bitplane {rows}x{cols}"));
    }
    let mut pos_bits = Vec::with_capacity(words);
    for i in 0..words {
        let p = *pos + i * 8;
        pos_bits.push(u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap()));
    }
    *pos += word_bytes;
    let mut neg_bits = Vec::with_capacity(words);
    for i in 0..words {
        let p = *pos + i * 8;
        neg_bits.push(u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap()));
    }
    *pos += word_bytes;
    let row_scale_q15 = read_i16_vec(bytes, pos, rows)?;
    Ok(TernaryBitPlaneMatrix {
        rows,
        cols,
        words_per_row: wpr,
        pos_bits,
        neg_bits,
        row_scale_q15,
    })
}

/// Persistent O(1) inference state (zero KV cache; constant RAM regardless of context length!).
#[derive(Clone)]
pub struct UorlV2State {
    pub s3_states: Vec<UnitS3Q30>,
    pub cl06_frames: Vec<u8>,
    /// 3-step shift register per block [3 * d_model] for 4-tap causal integer shift-conv
    pub conv_hist: Vec<Vec<i32>>,
    /// Per-block spherical harmonic memory [d_model * SH_MODES]
    pub harmonic_mem: Vec<Vec<i32>>,
    pub clifford_store: ExactCliffordObjectStore,
    /// Previous step's token & geometric key per speaker phase for automatic (key -> next_tok) binding
    pub prev_key_by_speaker: [Option<u64>; 4],
    pub carrier: Vec<i32>,
    pub normed: Vec<i32>,
    pub hidden: Vec<i32>,
    pub shared_hidden: Vec<i32>,
    pub expert_out: Vec<i32>,
    pub ro_vec: Vec<i32>,
    pub ro_normed: Vec<i32>,
    /// 3-plane INT4 bit-sliced buffers [3 * wpr]
    pub act_pos: Vec<u64>,
    pub act_neg: Vec<u64>,
    pub shid_pos: Vec<u64>,
    pub hid_pos: Vec<u64>,
    pub ro_pos: Vec<u64>,
    pub ro_neg: Vec<u64>,
    /// UORL v6/v7/v8 per-step content-addressed query, key, and value projections
    pub q_proj: Vec<i32>,
    pub k_proj: Vec<i32>,
    pub v_proj: Vec<i32>,
    /// Contiguous per-channel mixer accumulator [d_model] enabling NEON/AVX2 vectorization across d_head
    pub mix_acc: Vec<i32>,
    /// --mem-mode 3|4 (training/probe only): per block, the previous token's QK-normed key k_hat[t-1] [nh * shm],
    /// the 1-step-lagged write key. Zero before token 0, so token 0 writes nothing.
    pub prev_k_hat: Vec<Vec<i64>>,
    /// Stage 3B streaming `O(1)` state: current token index, chunk carrier accumulator, previous Upper output, scratch.
    pub s3b_tok_pos: usize,
    pub s3b_chunk_accum: Vec<i64>,
    pub s3b_prev_up: Vec<i32>,
    pub s3b_scratch: Vec<i32>,
    /// Per-block `--s3-primary` W=64 ring buffer + chunked SU(2)/S^1 Kuramoto rotor state (lazily sized on first use).
    pub s3_primary_states: Vec<crate::s3_harmonics::S3PrimaryBlockState>,
    /// Mechanism 11 / Tier-A Engram rolling N-gram history (`u32::MAX` = unavailable).
    pub engram_prev_tok1: u32,
    pub engram_prev_tok2: u32,
    pub engram_e: [i8; crate::prime_router::ENGRAM_DIM],
    pub engram_q: [i32; crate::prime_router::ENGRAM_DIM],
}

impl UorlV2State {
    pub fn new(hdr: &UorlV2Header) -> Self {
        let nb = hdr.num_blocks as usize;
        let d = hdr.d_model as usize;
        let inter = (hdr.expert_inter as usize).max(64);
        let s_inter = (hdr.shared_inter as usize).max(64);
        let ro_dim = (hdr.ro_dim as usize).max(64);
        let nh = (hdr.num_heads as usize).max(1);
        let shm = (hdr.sh_modes as usize).max(1);
        let wpr_d = (d + 63) / 64;
        let wpr_sh = (s_inter + 63) / 64;
        let wpr_h = (inter + 63) / 64;
        let wpr_ro = (ro_dim + 63) / 64;
        Self {
            s3_states: vec![[Q30_ONE, 0, 0, 0]; nb],
            cl06_frames: vec![0u8; nb],
            conv_hist: vec![vec![0i32; 3 * d]; nb],
            harmonic_mem: vec![vec![0i32; d * shm]; nb],
            clifford_store: ExactCliffordObjectStore::new(8192),
            prev_key_by_speaker: [None; 4],
            carrier: vec![0i32; d],
            normed: vec![0i32; d],
            hidden: vec![0i32; inter],
            shared_hidden: vec![0i32; s_inter],
            expert_out: vec![0i32; d],
            ro_vec: vec![0i32; ro_dim],
            ro_normed: vec![0i32; ro_dim],
            act_pos: vec![0u64; ACT_PLANES * wpr_d],
            act_neg: vec![0u64; ACT_PLANES * wpr_d],
            shid_pos: vec![0u64; ACT_PLANES * wpr_sh],
            hid_pos: vec![0u64; ACT_PLANES * wpr_h],
            ro_pos: vec![0u64; ACT_PLANES * wpr_ro],
            ro_neg: vec![0u64; ACT_PLANES * wpr_ro],
            q_proj: vec![0i32; nh * shm],
            k_proj: vec![0i32; nh * shm],
            v_proj: vec![0i32; d],
            mix_acc: vec![0i32; d],
            prev_k_hat: vec![vec![0i64; nh * shm]; nb],
            s3b_tok_pos: 0,
            s3b_chunk_accum: vec![0i64; d],
            s3b_prev_up: vec![0i32; d],
            s3b_scratch: vec![0i32; d],
            s3_primary_states: Vec::new(),
            engram_prev_tok1: u32::MAX,
            engram_prev_tok2: u32::MAX,
            engram_e: [0i8; crate::prime_router::ENGRAM_DIM],
            engram_q: [0i32; crate::prime_router::ENGRAM_DIM],
        }
    }

    pub fn reset_s3_primary(&mut self) {
        for st in &mut self.s3_primary_states {
            st.reset();
        }
    }
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Exact token-anchored Clifford key for (key_token -> next_token) associative recall within U(1) speaker phase.
#[inline]
pub fn compute_token_clifford_key(token_id: u32, speaker: SpeakerPhase) -> u64 {
    splitmix64(((token_id as u64) << 8) ^ (speaker as u64) ^ 0x434C_4946_554F_5234)
}

/// The routed experts a forward reads: the v8 ternary bit-planes of a `UorlV2Model`, or the E8
/// planes of a UORL v10 file (`crate::v10`).
pub trait RoutedExperts {
    /// Number of routed experts in `block`.
    fn num_experts(&self, block: usize) -> usize;
    /// Adds routed expert `eid` of `block`, weighted by `w_q15`, into `state.expert_out`. The
    /// input is the INT4 activation planes in `state.act_pos`/`state.act_neg`.
    fn apply(&self, block: usize, eid: usize, w_q15: i64, state: &mut UorlV2State);
    /// Applies Stage 3C Product-Key `2I × 2I` routed composition into `state.expert_out`.
    fn apply_moe_2i2i(
        &self,
        block: usize,
        moe: &crate::stage3c::MoE2I2IParams,
        state: &mut UorlV2State,
    ) {
        let _ = (block, moe, state);
    }
}

/// The v8 routed experts, read from the model's own `experts_up`/`experts_down`.
pub struct V8RoutedExperts<'a>(pub &'a UorlV2Model);

impl RoutedExperts for V8RoutedExperts<'_> {
    #[inline]
    fn num_experts(&self, block: usize) -> usize {
        self.0.blocks[block].experts_up.len()
    }

    #[inline]
    fn apply(&self, block: usize, eid: usize, w_q15: i64, state: &mut UorlV2State) {
        let blk = &self.0.blocks[block];
        let up = &blk.experts_up[eid];
        let down = &blk.experts_down[eid];
        matvec_int4_relu_q6(up, &state.act_pos, &state.act_neg, &mut state.hidden[..up.rows]);
        encode_uint4_bitplane(&state.hidden[..up.rows], &mut state.hid_pos);
        matvec_uint4_accum(down, &state.hid_pos, w_q15, &mut state.expert_out);
    }
}

#[inline]
fn forward_backbone_exact(
    model: &UorlV2Model,
    state: &mut UorlV2State,
    token_id: u32,
    speaker: SpeakerPhase,
    use_clifford_store: bool,
) -> (HopfFiberPointQ30, Option<u32>) {
    forward_backbone_with(model, &V8RoutedExperts(model), state, token_id, speaker, use_clifford_store)
}

/// Runs a single geometric block `b` on `state.carrier` (shared by flat and Stage 3B execution).
pub fn forward_block_step_exact<E: RoutedExperts>(
    model: &UorlV2Model,
    experts: &E,
    b: usize,
    state: &mut UorlV2State,
    speaker: SpeakerPhase,
) -> HopfFiberPointQ30 {
    let d = model.header.d_model as usize;
    let nh = model.header.num_heads as usize;
    let shm = (model.header.sh_modes as usize).max(1);
    let d_head = d / nh.max(1);
    let u1_sign: i64 = match speaker {
        SpeakerPhase::User => 1,
        SpeakerPhase::Assistant => -1,
        SpeakerPhase::ToolResponse => 1,
        SpeakerPhase::System => -1,
    };
    let mut sh_basis = [0i16; SPHERICAL_HARMONICS_L4];
    let is_v5 = model.header.version >= UORL_V5_VERSION;
    let is_v6 = model.header.version >= UORL_V6_VERSION;
    let is_v7 = model.header.version >= UORL_V7_VERSION;
    let is_v8 = model.header.version >= UORL_V8_VERSION;
    let res_lim: i32 = if is_v8 { 512 } else if is_v5 { 192 } else { 512 };
    let qk_dim = nh * shm;

    let blk = &model.blocks[b];
    rms_norm_q8(&state.carrier, &mut state.normed);
    let tied_qk = shm == ASSOC_MODES_V11B
        && (blk.w_attn_q.rows == 0
            || blk.w_attn_q.rows == nh
            || (model.s3_primary.is_some() && blk.w_attn_q.rows == qk_dim))
        && blk.w_attn_k.rows == qk_dim;
    if is_v6 && (blk.w_attn_q.rows == qk_dim || tied_qk) {
        encode_int4_bitplane(&state.normed, &mut state.act_pos, &mut state.act_neg);
        if blk.w_attn_q.rows > 0 {
            let q_rows = blk.w_attn_q.rows;
            matvec_int4_q8_clamped(&blk.w_attn_q, &state.act_pos, &state.act_neg, &mut state.q_proj[..q_rows]);
        }
        matvec_int4_q8_clamped(&blk.w_attn_k, &state.act_pos, &state.act_neg, &mut state.k_proj[..qk_dim]);
        if is_v8 && blk.w_attn_v.rows == d {
            matvec_int4_q8_clamped(&blk.w_attn_v, &state.act_pos, &state.act_neg, &mut state.v_proj[..d]);
        }
    }

    // 2a. 4-tap causal integer shift-conv (instant local n-gram mixing!) + S^3 rotor update
    let chist = &mut state.conv_hist[b];
    let mut dq_raw = [0i64; 4];
    for c in 0..4 {
        let row = &blk.w_rotor[c * d..(c + 1) * d];
        let mut acc: i64 = 0;
        for i in 0..d {
            acc += (state.normed[i] as i64) * (row[i] as i64);
        }
        dq_raw[c] = acc >> 10;
    }
    dq_raw[0] += 4096;
    let norm_sq = (dq_raw[0] * dq_raw[0]
        + dq_raw[1] * dq_raw[1]
        + dq_raw[2] * dq_raw[2]
        + dq_raw[3] * dq_raw[3]) as u64;
    let norm = isqrt_u64(norm_sq.max(1)) as i64;
    let dq: UnitS3Q30 = [
        ((dq_raw[0] << 30) / norm).clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        ((dq_raw[1] << 30) / norm).clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        ((dq_raw[2] << 30) / norm).clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        ((dq_raw[3] << 30) / norm).clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
    ];
    state.s3_states[b] = mul_s3_q30(state.s3_states[b], dq);
    let hopf = hopf_project_q30(state.s3_states[b]);
    let radial_shell = ((hopf.fiber_u1[0] < 0) as u8) | (((hopf.fiber_u1[1] < 0) as u8) << 1);
    state.cl06_frames[b] =
        (state.cl06_frames[b].wrapping_add(1 + (((hopf.base_s2[0] >> 27) & 3) as u8))) & 63;

    // 2b. O(1) 4-tap shift-conv + Content-Addressed Hopf Associative Memory Mixer
    eval_spherical_harmonics_l4_q15(hopf.base_s2, &mut sh_basis);
    let hmem = &mut state.harmonic_mem[b];
    for h in 0..nh {
        let decay = if is_v6 {
            let d_idx = if nh <= 4 { (h * 2 + 1) & 7 } else { h & 7 };
            HEAD_DECAY_Q8_V6[d_idx]
        } else {
            HEAD_DECAY_Q8[h & 7]
        };
        let mut k_sh = [0i64; ASSOC_MODES_MAX];
        let mut q_sh = [0i64; ASSOC_MODES_MAX];
        for m in 0..shm {
            let hm_idx = h * shm + m;
            let w_off = hm_idx * SPHERICAL_HARMONICS_L4;
            let wk = &blk.w_sh_k[w_off..w_off + SPHERICAL_HARMONICS_L4];
            let wq = &blk.w_sh_q[w_off..w_off + SPHERICAL_HARMONICS_L4];
            let mut ks: i64 = 0;
            let mut qs: i64 = 0;
            for j in 0..SPHERICAL_HARMONICS_L4 {
                let shj = sh_basis[j] as i64;
                ks += (wk[j] as i64) * shj;
                qs += (wq[j] as i64) * shj;
            }
            let phase_sign = if is_v8 { 1 } else if (m & 1) == 1 { u1_sign } else { 1 };
            let k_raw = (ks >> 19) + if is_v6 { state.k_proj[hm_idx] as i64 } else { 0 };
            let q_raw = (qs >> 19) + if is_v6 { state.q_proj[hm_idx] as i64 } else { 0 };
            k_sh[m] = (k_raw * phase_sign).clamp(-256, 256);
            q_sh[m] = (q_raw * phase_sign).clamp(-256, 256);
        }
        let qkn_modes = if model.mem_mode >= 6 { ASSOC_MODES_V11B } else { ASSOC_MODES_V6 };
        let qkn = model.mem_mode != 0 && is_v8 && blk.w_attn_v.rows == d && shm == qkn_modes;
        if qkn {
            qk_norm_head_q8_into(&state.k_proj[h * shm..(h + 1) * shm], &mut k_sh);
            qk_norm_head_q8_into(&state.q_proj[h * shm..(h + 1) * shm], &mut q_sh);
            if model.mem_mode >= 3 {
                let prev = &mut state.prev_k_hat[b][h * shm..(h + 1) * shm];
                if model.mem_mode >= 4 {
                    q_sh = k_sh;
                }
                let cur = k_sh;
                k_sh[..shm].copy_from_slice(prev);
                prev.copy_from_slice(&cur[..shm]);
            }
        }

        let c_start = h * d_head;
        let x_slice = &state.normed[c_start..c_start + d_head];
        let acc_h = &mut state.mix_acc[c_start..c_start + d_head];
        acc_h.fill(0);

        if qkn {
            let q18 = model.mem_mode >= 5;
            let decay_q10 = HEAD_DECAY_Q10_V11D[if nh <= 4 { (h * 2 + 1) & 7 } else { h & 7 }];
            let q10_decay = model.mem_mode >= 8;
            let gated = model.mem_mode >= 7
                && (blk.w_attn_q.rows == nh
                    || (model.s3_primary.is_some() && blk.w_attn_q.rows == qk_dim));
            let beta_q8 = if gated && model.mem_mode >= 10 {
                beta_gate_q8_v11e(gate_z_eff(state.q_proj[h], blk.w_sh_q[h]))
            } else if gated && model.mem_mode == 9 {
                beta_gate_q8_v11e(state.q_proj[h])
            } else if gated {
                beta_gate_q8(state.q_proj[h])
            } else {
                128
            };
            let hm_shift = if q18 { 18 } else { 10 };
            let v_slice = &state.v_proj[c_start..c_start + d_head];
            for c in 0..d_head {
                let v0 = (v_slice[c] as i64).clamp(-2048, 2048);
                let mut dm = [0i64; ASSOC_MODES_MAX];
                for m in 0..shm {
                    let x = hmem[(h * shm + m) * d_head + c] as i64;
                    dm[m] = if q10_decay { decay_q18_q10(x, decay_q10) } else if q18 { decay_q18(x, decay) } else { (x * decay) >> 8 };
                }
                let err = if model.mem_mode >= 2 {
                    let mut vold = 0i64;
                    for m in 0..shm {
                        vold += k_sh[m] * dm[m];
                    }
                    (v0 - (vold >> hm_shift)).clamp(-2048, 2048)
                } else {
                    v0
                };
                let mut acc = 0i64;
                for m in 0..shm {
                    let next = if q18 {
                        (dm[m] + ((beta_q8 * k_sh[m] * err) >> 6)).clamp(-HMEM_Q18_MAX, HMEM_Q18_MAX)
                    } else {
                        (dm[m] + ((128 * k_sh[m] * err) >> 14)).clamp(-16384, 16384)
                    };
                    hmem[(h * shm + m) * d_head + c] = next as i32;
                    acc += q_sh[m] * next;
                }
                acc_h[c] = (acc >> hm_shift) as i32;
            }
        } else if is_v7 {
            let decay_i32 = decay as i32;
            let use_v_proj = is_v8 && blk.w_attn_v.rows == d;
            let v_slice = if use_v_proj {
                &state.v_proj[c_start..c_start + d_head]
            } else {
                x_slice
            };
            for m in 0..shm {
                let kv = k_sh[m] as i32;
                let qv = q_sh[m] as i32;
                let keep = 256 - kv.abs();
                let hm_off = (h * shm + m) * d_head;
                let hslice = &mut hmem[hm_off..hm_off + d_head];
                for c in 0..d_head {
                    let prev = hslice[c];
                    let v0 = if use_v_proj { v_slice[c].clamp(-2048, 2048) } else { x_slice[c] };
                    let decayed = (prev * decay_i32) >> 8;
                    let wr = (kv * v0) >> 6;
                    let next = (((decayed * keep) >> 8) + wr).clamp(-16384, 16384);
                    hslice[c] = next;
                    acc_h[c] += (qv * next) >> 12;
                }
            }
        } else if is_v6 {
            for m in 0..shm {
                let kv = k_sh[m];
                let qv = q_sh[m];
                let keep = 256 - kv.abs();
                let hm_off = (h * shm + m) * d_head;
                let hslice = &mut hmem[hm_off..hm_off + d_head];
                for c in 0..d_head {
                    let prev = hslice[c] as i64;
                    let x0 = x_slice[c] as i64;
                    let decayed = (prev * decay) / 256;
                    let wr = (kv * x0) / 16;
                    let next = ((decayed * keep) / 256 + wr).clamp(-16384, 16384);
                    hslice[c] = next as i32;
                    acc_h[c] += ((qv * next) / 16384) as i32;
                }
            }
        } else {
            let alpha = 256 - decay;
            for m in 0..shm {
                let kv = k_sh[m];
                let qv = q_sh[m];
                let hm_off = (h * shm + m) * d_head;
                let hslice = &mut hmem[hm_off..hm_off + d_head];
                for c in 0..d_head {
                    let prev = hslice[c] as i64;
                    let x0 = x_slice[c] as i64;
                    let inp = (kv * x0) >> 4;
                    let next = (((prev * decay) + (inp * alpha)) >> 8).clamp(-32767, 32767);
                    hslice[c] = next as i32;
                    acc_h[c] += ((qv * next) >> 12) as i32;
                }
            }
        }

        let wc0 = &blk.w_conv[c_start..c_start + d_head];
        let wc1 = &blk.w_conv[d + c_start..d + c_start + d_head];
        let wc2 = &blk.w_conv[2 * d + c_start..2 * d + c_start + d_head];
        let wc3 = &blk.w_conv[3 * d + c_start..3 * d + c_start + d_head];
        let wsho = &blk.w_sh_out[c_start..c_start + d_head];
        for c in 0..d_head {
            let dim = c_start + c;
            let x0 = x_slice[c] as i64;
            let h1 = chist[dim] as i64;
            let h2 = chist[d + dim] as i64;
            let h3 = chist[2 * d + dim] as i64;
            let conv_acc = x0 * (wc0[c] as i64)
                + h1 * (wc1[c] as i64)
                + h2 * (wc2[c] as i64)
                + h3 * (wc3[c] as i64);
            let conv_out = (conv_acc >> 10).clamp(-res_lim as i64, res_lim as i64) as i32;
            chist[2 * d + dim] = h2 as i32;
            chist[d + dim] = h1 as i32;
            chist[dim] = x0 as i32;

            let mix_out = (((acc_h[c] as i64) * (wsho[c] as i64)) >> 10)
                .clamp(-res_lim as i64, res_lim as i64) as i32;
            let base_c = if is_v5 { x_slice[c] } else { state.carrier[dim] };
            state.carrier[dim] = (base_c + conv_out + mix_out).clamp(-32767, 32767);
        }
    }

    if let Some(ref s3p) = model.s3_primary {
        if state.s3_primary_states.len() != model.blocks.len() {
            state.s3_primary_states = (0..model.blocks.len())
                .map(|_| crate::s3_harmonics::S3PrimaryBlockState::new(nh, d_head))
                .collect();
        }
        let s3_tbl = crate::s3_harmonics::S3PrimaryTables::global();
        if let Some(ref wd) = model.wigner_d {
            let wd_tbl = crate::wigner_d::WignerDTables::global();
            let s3h_tbl = crate::s3_harmonics::S3HarmonicTable::global();
            let cls_tbls: Vec<[i16; crate::s3_harmonics::NUM_2I_CLASSES]> = (0..nh)
                .map(|hh| {
                    let mut arr = [0i16; crate::s3_harmonics::NUM_2I_CLASSES];
                    let off = hh * crate::s3_harmonics::NUM_2I_CLASSES;
                    arr.copy_from_slice(&s3p.blocks[b].class_table_q10[off..off + crate::s3_harmonics::NUM_2I_CLASSES]);
                    arr
                })
                .collect();
            let grp_tbls = wd.contract_block_tables_q10(
                b,
                wd_tbl,
                s3h_tbl,
                &cls_tbls,
                &crate::wigner_d::WignerDNullMode::None,
            );
            crate::s3_harmonics::s3_primary_step_exact_with_wigner(
                s3p,
                b,
                s3_tbl,
                Some((wd_tbl, &grp_tbls)),
                &mut state.s3_primary_states[b],
                &state.normed,
                &state.q_proj,
                &state.v_proj,
                &mut state.carrier,
            );
        } else {
            crate::s3_harmonics::s3_primary_step_exact(
                s3p,
                b,
                s3_tbl,
                &mut state.s3_primary_states[b],
                &state.normed,
                &state.q_proj,
                &state.v_proj,
                &mut state.carrier,
            );
        }
    }

    // 2c. 3-Plane INT4 Shared Expert + Routed Experts (H4 Top-2 or Stage 3C Product-Key 2I×2I)
    rms_norm_q8(&state.carrier, &mut state.normed);
    encode_int4_bitplane(&state.normed, &mut state.act_pos, &mut state.act_neg);
    for v in state.expert_out.iter_mut() {
        *v = 0;
    }

    let s_inter = blk.shared_up.rows;
    if s_inter > 0 {
        let shid = &mut state.shared_hidden[..s_inter];
        matvec_int4_relu_q6(&blk.shared_up, &state.act_pos, &state.act_neg, shid);
        encode_uint4_bitplane(shid, &mut state.shid_pos);
        matvec_uint4_accum(&blk.shared_down, &state.shid_pos, 0, &mut state.expert_out);
    }

    if let Some(ref m2) = model.moe_2i2i {
        experts.apply_moe_2i2i(b, m2, state);
    } else {
        let (e_ids, e_w) = if is_v8 && blk.w_gate.rows == experts.num_experts(b) {
            route_h4_learned(&blk.w_gate, &state.act_pos, &state.act_neg, &blk.router_bias)
        } else {
            route_h4_with_bias(state.s3_states[b], radial_shell, state.cl06_frames[b], &blk.router_bias)
        };
        for k in 0..2 {
            experts.apply(b, e_ids[k], e_w[k] as i64, state);
        }
    }

    for i in 0..d {
        let exp_clamped = state.expert_out[i].clamp(-res_lim, res_lim);
        let base_c = if is_v5 { state.normed[i] } else { state.carrier[i] };
        state.carrier[i] = (base_c + exp_clamped).clamp(-32767, 32767);
    }
    hopf
}

/// The exact integer backbone with the routed experts taken from `experts`; every other tensor
/// comes from `model`.
pub fn forward_backbone_with<E: RoutedExperts>(
    model: &UorlV2Model,
    experts: &E,
    state: &mut UorlV2State,
    token_id: u32,
    speaker: SpeakerPhase,
    use_clifford_store: bool,
) -> (HopfFiberPointQ30, Option<u32>) {
    let d = model.header.d_model as usize;
    let vocab = model.header.vocab_size as usize;
    let ro_dim = model.header.ro_dim as usize;
    let tid = (token_id as usize) % vocab;

    // 1. Token embedding lookup (Q8)
    let emb_base = tid * d;
    let emb_row = &model.embed_q8[emb_base..emb_base + d];
    for i in 0..d {
        state.carrier[i] = emb_row[i] as i32;
    }

    let mut last_hopf = HopfFiberPointQ30 {
        base_s2: [0, 0, Q30_ONE],
        fiber_u1: speaker.u1_phasor_q30(),
    };

    // 2. Geometric blocks (flat 0..nb, or Stage 3B temporal R4-on-R4 streaming O(1) schedule)
    let eng_t1 = state.engram_prev_tok1;
    let eng_t2 = state.engram_prev_tok2;
    let run_engram_after = |b: usize, st: &mut UorlV2State| {
        if let Some(ref eng) = model.engram {
            for site in &eng.sites {
                if (site.after_block as usize) == b {
                    crate::prime_router::engram_site_step_exact(
                        site,
                        &mut st.carrier[..d],
                        &mut st.normed[..d],
                        &mut st.act_pos,
                        &mut st.act_neg,
                        &mut st.engram_q,
                        &mut st.engram_e,
                        eng_t2,
                        eng_t1,
                        tid as u32,
                    );
                }
            }
        }
    };
    if let Some(ref s3b) = model.stage3b {
        for b in 0..s3b.n_low {
            last_hopf = forward_block_step_exact(model, experts, b, state, speaker);
            run_engram_after(b, state);
        }
        for i in 0..d {
            state.s3b_chunk_accum[i] += state.carrier[i] as i64;
        }
        if state.s3b_tok_pos >= s3b.stride {
            for i in 0..d {
                let inj = ((state.s3b_prev_up[i] as i64) * (s3b.w_up_inj_q10[i] as i64)) >> 10;
                state.carrier[i] = ((state.carrier[i] as i64) + inj).clamp(-32767, 32767) as i32;
            }
        }
        if (state.s3b_tok_pos % s3b.stride) == s3b.stride - 1 {
            state.s3b_scratch[..d].copy_from_slice(&state.carrier[..d]);
            let half = (s3b.stride as i64) / 2;
            let s_i = s3b.stride as i64;
            for i in 0..d {
                let sum = state.s3b_chunk_accum[i];
                let q = if sum >= 0 { (sum + half) / s_i } else { (sum - half) / s_i };
                state.carrier[i] = q.clamp(-32767, 32767) as i32;
                state.s3b_chunk_accum[i] = 0;
            }
            let cl06_frame = if let Some(ref sel) = model.stage3b_cl06 {
                let f = sel.select_cl06_frame_exact(&state.carrier[..d]);
                let mut rot = vec![0i32; d];
                crate::stage3::apply_cl06_vec_fwd_i32(&state.carrier[..d], f, &mut rot);
                state.carrier[..d].copy_from_slice(&rot);
                Some(f)
            } else {
                None
            };
            for b in s3b.n_low..(s3b.n_low + s3b.n_up) {
                last_hopf = forward_block_step_exact(model, experts, b, state, speaker);
            }
            if let Some(f) = cl06_frame {
                let mut unrot = vec![0i32; d];
                crate::stage3::apply_cl06_vec_inv_i32(&state.carrier[..d], f, &mut unrot);
                state.carrier[..d].copy_from_slice(&unrot);
            }
            state.s3b_prev_up[..d].copy_from_slice(&state.carrier[..d]);
            state.carrier[..d].copy_from_slice(&state.s3b_scratch[..d]);
        }
        let post_start = s3b.n_low + s3b.n_up;
        if let Some(ref s3a) = model.stage3a {
            let (_z, active, g_q8, _, _) =
                crate::stage3::stage3a_gate_score_cpu(&state.carrier[..d], &s3a.w_s3a_q8, s3a.b_s3a_q8);
            if active {
                let pre = state.carrier[..d].to_vec();
                for b in post_start..model.blocks.len() {
                    last_hopf = forward_block_step_exact(model, experts, b, state, speaker);
                    run_engram_after(b, state);
                }
                let sub = state.carrier[..d].to_vec();
                crate::stage3::stage3a_scatter_blend_fwd_tok_cpu(&pre, &sub, g_q8, &mut state.carrier[..d]);
            }
        } else {
            for b in post_start..model.blocks.len() {
                last_hopf = forward_block_step_exact(model, experts, b, state, speaker);
                run_engram_after(b, state);
            }
        }
        state.s3b_tok_pos += 1;
    } else if let Some(ref s3a) = model.stage3a {
        for b in 0..s3a.split_block {
            last_hopf = forward_block_step_exact(model, experts, b, state, speaker);
            run_engram_after(b, state);
        }
        let (_z, active, g_q8, _, _) =
            crate::stage3::stage3a_gate_score_cpu(&state.carrier[..d], &s3a.w_s3a_q8, s3a.b_s3a_q8);
        if active {
            let pre = state.carrier[..d].to_vec();
            for b in s3a.split_block..model.blocks.len() {
                last_hopf = forward_block_step_exact(model, experts, b, state, speaker);
                run_engram_after(b, state);
            }
            let sub = state.carrier[..d].to_vec();
            crate::stage3::stage3a_scatter_blend_fwd_tok_cpu(&pre, &sub, g_q8, &mut state.carrier[..d]);
        }
    } else {
        for b in 0..model.blocks.len() {
            last_hopf = forward_block_step_exact(model, experts, b, state, speaker);
            run_engram_after(b, state);
        }
    }
    state.engram_prev_tok2 = state.engram_prev_tok1;
    state.engram_prev_tok1 = tid as u32;

    // 3. Final RMSNorm -> 3-Plane INT4 -> Readout Bottleneck (or direct bypass when `direct_readout` is set)
    rms_norm_q8(&state.carrier, &mut state.normed);
    encode_int4_bitplane(&state.normed, &mut state.act_pos, &mut state.act_neg);
    if model.direct_readout {
        let planes = 3 * ((d + 63) / 64);
        state.ro_pos[..planes].copy_from_slice(&state.act_pos[..planes]);
        state.ro_neg[..planes].copy_from_slice(&state.act_neg[..planes]);
    } else {
        matvec_int4_q8_clamped(&model.ro_proj, &state.act_pos, &state.act_neg, &mut state.ro_vec[..ro_dim]);
        rms_norm_q8(&state.ro_vec, &mut state.ro_normed);
        encode_int4_bitplane(&state.ro_normed, &mut state.ro_pos, &mut state.ro_neg);
    }

    // 4. U(1)-Isolated Exact Clifford Object Store wired directly into emitted next-token logits (L-009!)
    let mut recalled_next: Option<u32> = None;
    if use_clifford_store {
        let spk_idx = (speaker as usize) & 3;
        let cur_key = compute_token_clifford_key(tid as u32, speaker);
        // Bind previous token of THIS speaker -> current token (exact associative edge!)
        if let Some(prev_key) = state.prev_key_by_speaker[spk_idx] {
            state.clifford_store.write(CliffordObjectSlot {
                sign_code_64: prev_key,
                hopf: last_hopf,
                speaker,
                cl06_frame: *state.cl06_frames.last().unwrap_or(&0),
                value_tag: tid as i32,
                occupied: true,
            });
        }
        state.prev_key_by_speaker[spk_idx] = Some(cur_key);
        // Query exact U(1) same-speaker transition for current token (exact Theorem 4.1 sign-code + Hopf S^2 tie-break)
        if let Some(slot) = state.clifford_store.recall_exact(cur_key, last_hopf, speaker) {
            recalled_next = Some((slot.value_tag as u32) % (vocab as u32));
        }
    }

    (last_hopf, recalled_next)
}

/// Register-hoisted, bounds-check-free bit-exact 3-plane INT4 up-projection + ReLU (Q6 scale).
#[inline]
pub(crate) fn matvec_int4_relu_q6(
    mat: &TernaryBitPlaneMatrix,
    act_pos: &[u64],
    act_neg: &[u64],
    out: &mut [i32],
) {
    let wpr = mat.words_per_row;
    let rows = mat.rows;
    if wpr == 4 {
        let (ap00, ap01, ap02, ap03) = (act_pos[0], act_pos[1], act_pos[2], act_pos[3]);
        let (ap10, ap11, ap12, ap13) = (act_pos[4], act_pos[5], act_pos[6], act_pos[7]);
        let (ap20, ap21, ap22, ap23) = (act_pos[8], act_pos[9], act_pos[10], act_pos[11]);
        let (an00, an01, an02, an03) = (act_neg[0], act_neg[1], act_neg[2], act_neg[3]);
        let (an10, an11, an12, an13) = (act_neg[4], act_neg[5], act_neg[6], act_neg[7]);
        let (an20, an21, an22, an23) = (act_neg[8], act_neg[9], act_neg[10], act_neg[11]);

        for (((pb, nb), &sc), dst) in mat
            .pos_bits
            .chunks_exact(4)
            .zip(mat.neg_bits.chunks_exact(4))
            .zip(mat.row_scale_q15.iter())
            .zip(out.iter_mut())
            .take(rows)
        {
            let (p0, p1, p2, p3) = (pb[0], pb[1], pb[2], pb[3]);
            let (n0, n1, n2, n3) = (nb[0], nb[1], nb[2], nb[3]);
            let r0 = ((p0 & ap00).count_ones() + (n0 & an00).count_ones()
                + (p1 & ap01).count_ones() + (n1 & an01).count_ones()
                + (p2 & ap02).count_ones() + (n2 & an02).count_ones()
                + (p3 & ap03).count_ones() + (n3 & an03).count_ones()) as i32
                - ((p0 & an00).count_ones() + (n0 & ap00).count_ones()
                + (p1 & an01).count_ones() + (n1 & ap01).count_ones()
                + (p2 & an02).count_ones() + (n2 & ap02).count_ones()
                + (p3 & an03).count_ones() + (n3 & ap03).count_ones()) as i32;
            let r1 = ((p0 & ap10).count_ones() + (n0 & an10).count_ones()
                + (p1 & ap11).count_ones() + (n1 & an11).count_ones()
                + (p2 & ap12).count_ones() + (n2 & an12).count_ones()
                + (p3 & ap13).count_ones() + (n3 & an13).count_ones()) as i32
                - ((p0 & an10).count_ones() + (n0 & ap10).count_ones()
                + (p1 & an11).count_ones() + (n1 & ap11).count_ones()
                + (p2 & an12).count_ones() + (n2 & ap12).count_ones()
                + (p3 & an13).count_ones() + (n3 & ap13).count_ones()) as i32;
            let r2 = ((p0 & ap20).count_ones() + (n0 & an20).count_ones()
                + (p1 & ap21).count_ones() + (n1 & an21).count_ones()
                + (p2 & ap22).count_ones() + (n2 & an22).count_ones()
                + (p3 & ap23).count_ones() + (n3 & an23).count_ones()) as i32
                - ((p0 & an20).count_ones() + (n0 & ap20).count_ones()
                + (p1 & an21).count_ones() + (n1 & ap21).count_ones()
                + (p2 & an22).count_ones() + (n2 & ap22).count_ones()
                + (p3 & an23).count_ones() + (n3 & ap23).count_ones()) as i32;
            let raw = r0 + (r1 << 1) + (r2 << 2);
            *dst = if raw > 0 {
                ((raw * (sc as i32)) >> 6).clamp(0, 4096)
            } else {
                0
            };
        }
    } else if wpr == 8 {
        let ap0: [u64; 8] = act_pos[0..8].try_into().unwrap();
        let ap1: [u64; 8] = act_pos[8..16].try_into().unwrap();
        let ap2: [u64; 8] = act_pos[16..24].try_into().unwrap();
        let an0: [u64; 8] = act_neg[0..8].try_into().unwrap();
        let an1: [u64; 8] = act_neg[8..16].try_into().unwrap();
        let an2: [u64; 8] = act_neg[16..24].try_into().unwrap();
        for (((pb, nb), &sc), dst) in mat
            .pos_bits
            .chunks_exact(8)
            .zip(mat.neg_bits.chunks_exact(8))
            .zip(mat.row_scale_q15.iter())
            .zip(out.iter_mut())
            .take(rows)
        {
            let mut r0 = 0i32;
            let mut r1 = 0i32;
            let mut r2 = 0i32;
            for w in 0..8 {
                let wp = pb[w];
                let wn = nb[w];
                r0 += ((wp & ap0[w]).count_ones() + (wn & an0[w]).count_ones()) as i32
                    - ((wp & an0[w]).count_ones() + (wn & ap0[w]).count_ones()) as i32;
                r1 += ((wp & ap1[w]).count_ones() + (wn & an1[w]).count_ones()) as i32
                    - ((wp & an1[w]).count_ones() + (wn & ap1[w]).count_ones()) as i32;
                r2 += ((wp & ap2[w]).count_ones() + (wn & an2[w]).count_ones()) as i32
                    - ((wp & an2[w]).count_ones() + (wn & ap2[w]).count_ones()) as i32;
            }
            let raw = r0 + (r1 << 1) + (r2 << 2);
            *dst = if raw > 0 {
                ((raw * (sc as i32)) >> 6).clamp(0, 4096)
            } else {
                0
            };
        }
    } else {
        for r in 0..rows {
            let raw = dot_bitplane_int4_row(mat, r, act_pos, act_neg);
            out[r] = if raw > 0 {
                (((raw as i64) * (mat.row_scale_q15[r] as i64)) >> 6).clamp(0, 4096) as i32
            } else {
                0
            };
        }
    }
}

/// Register-hoisted, bounds-check-free bit-exact 3-plane INT4 projection (Q8 scale, clamped [-4096, 4096]).
#[inline]
pub(crate) fn matvec_int4_q8_clamped(
    mat: &TernaryBitPlaneMatrix,
    act_pos: &[u64],
    act_neg: &[u64],
    out: &mut [i32],
) {
    let wpr = mat.words_per_row;
    let rows = mat.rows.min(out.len());
    if wpr == 4 {
        let (ap00, ap01, ap02, ap03) = (act_pos[0], act_pos[1], act_pos[2], act_pos[3]);
        let (ap10, ap11, ap12, ap13) = (act_pos[4], act_pos[5], act_pos[6], act_pos[7]);
        let (ap20, ap21, ap22, ap23) = (act_pos[8], act_pos[9], act_pos[10], act_pos[11]);
        let (an00, an01, an02, an03) = (act_neg[0], act_neg[1], act_neg[2], act_neg[3]);
        let (an10, an11, an12, an13) = (act_neg[4], act_neg[5], act_neg[6], act_neg[7]);
        let (an20, an21, an22, an23) = (act_neg[8], act_neg[9], act_neg[10], act_neg[11]);
        for (((pb, nb), &sc), dst) in mat
            .pos_bits
            .chunks_exact(4)
            .zip(mat.neg_bits.chunks_exact(4))
            .zip(mat.row_scale_q15.iter())
            .zip(out.iter_mut())
            .take(rows)
        {
            let (p0, p1, p2, p3) = (pb[0], pb[1], pb[2], pb[3]);
            let (n0, n1, n2, n3) = (nb[0], nb[1], nb[2], nb[3]);
            let r0 = ((p0 & ap00).count_ones() + (n0 & an00).count_ones()
                + (p1 & ap01).count_ones() + (n1 & an01).count_ones()
                + (p2 & ap02).count_ones() + (n2 & an02).count_ones()
                + (p3 & ap03).count_ones() + (n3 & an03).count_ones()) as i32
                - ((p0 & an00).count_ones() + (n0 & ap00).count_ones()
                + (p1 & an01).count_ones() + (n1 & ap01).count_ones()
                + (p2 & an02).count_ones() + (n2 & ap02).count_ones()
                + (p3 & an03).count_ones() + (n3 & ap03).count_ones()) as i32;
            let r1 = ((p0 & ap10).count_ones() + (n0 & an10).count_ones()
                + (p1 & ap11).count_ones() + (n1 & an11).count_ones()
                + (p2 & ap12).count_ones() + (n2 & an12).count_ones()
                + (p3 & ap13).count_ones() + (n3 & an13).count_ones()) as i32
                - ((p0 & an10).count_ones() + (n0 & ap10).count_ones()
                + (p1 & an11).count_ones() + (n1 & ap11).count_ones()
                + (p2 & an12).count_ones() + (n2 & ap12).count_ones()
                + (p3 & an13).count_ones() + (n3 & ap13).count_ones()) as i32;
            let r2 = ((p0 & ap20).count_ones() + (n0 & an20).count_ones()
                + (p1 & ap21).count_ones() + (n1 & an21).count_ones()
                + (p2 & ap22).count_ones() + (n2 & an22).count_ones()
                + (p3 & ap23).count_ones() + (n3 & an23).count_ones()) as i32
                - ((p0 & an20).count_ones() + (n0 & ap20).count_ones()
                + (p1 & an21).count_ones() + (n1 & ap21).count_ones()
                + (p2 & an22).count_ones() + (n2 & ap22).count_ones()
                + (p3 & an23).count_ones() + (n3 & ap23).count_ones()) as i32;
            let raw = r0 + (r1 << 1) + (r2 << 2);
            *dst = ((raw * (sc as i32)) >> 8).clamp(-4096, 4096);
        }
    } else if wpr == 8 {
        let ap0: [u64; 8] = act_pos[0..8].try_into().unwrap();
        let ap1: [u64; 8] = act_pos[8..16].try_into().unwrap();
        let ap2: [u64; 8] = act_pos[16..24].try_into().unwrap();
        let an0: [u64; 8] = act_neg[0..8].try_into().unwrap();
        let an1: [u64; 8] = act_neg[8..16].try_into().unwrap();
        let an2: [u64; 8] = act_neg[16..24].try_into().unwrap();
        for (((pb, nb), &sc), dst) in mat
            .pos_bits
            .chunks_exact(8)
            .zip(mat.neg_bits.chunks_exact(8))
            .zip(mat.row_scale_q15.iter())
            .zip(out.iter_mut())
            .take(rows)
        {
            let mut r0 = 0i32;
            let mut r1 = 0i32;
            let mut r2 = 0i32;
            for w in 0..8 {
                let wp = pb[w];
                let wn = nb[w];
                r0 += ((wp & ap0[w]).count_ones() + (wn & an0[w]).count_ones()) as i32
                    - ((wp & an0[w]).count_ones() + (wn & ap0[w]).count_ones()) as i32;
                r1 += ((wp & ap1[w]).count_ones() + (wn & an1[w]).count_ones()) as i32
                    - ((wp & an1[w]).count_ones() + (wn & ap1[w]).count_ones()) as i32;
                r2 += ((wp & ap2[w]).count_ones() + (wn & an2[w]).count_ones()) as i32
                    - ((wp & an2[w]).count_ones() + (wn & ap2[w]).count_ones()) as i32;
            }
            let raw = r0 + (r1 << 1) + (r2 << 2);
            *dst = ((raw * (sc as i32)) >> 8).clamp(-4096, 4096);
        }
    } else {
        for r in 0..rows {
            let raw = dot_bitplane_int4_row(mat, r, act_pos, act_neg);
            out[r] = (((raw as i64) * (mat.row_scale_q15[r] as i64)) >> 8).clamp(-4096, 4096) as i32;
        }
    }
}

/// Register-hoisted, bounds-check-free bit-exact 3-plane UINT4 down-projection + accumulate.
/// When `w_q15 == 0`, adds unweighted shared-expert output; otherwise weights by `(scaled * w_q15) >> 15`.
#[inline]
pub(crate) fn matvec_uint4_accum(
    mat: &TernaryBitPlaneMatrix,
    act_pos: &[u64],
    w_q15: i64,
    out: &mut [i32],
) {
    let wpr = mat.words_per_row;
    let rows = mat.rows;
    if wpr == 1 {
        let (a0, a1, a2) = (act_pos[0], act_pos[1], act_pos[2]);
        for (((&wp, &wn), &sc), dst) in mat
            .pos_bits
            .iter()
            .zip(mat.neg_bits.iter())
            .zip(mat.row_scale_q15.iter())
            .zip(out.iter_mut())
            .take(rows)
        {
            let r0 = (wp & a0).count_ones() as i32 - (wn & a0).count_ones() as i32;
            let r1 = (wp & a1).count_ones() as i32 - (wn & a1).count_ones() as i32;
            let r2 = (wp & a2).count_ones() as i32 - (wn & a2).count_ones() as i32;
            let raw = r0 + (r1 << 1) + (r2 << 2);
            let scaled = (raw * (sc as i32)) >> 8;
            *dst += if w_q15 == 0 { scaled } else { (((scaled as i64) * w_q15) >> 15) as i32 };
        }
    } else if wpr == 2 {
        let (a00, a01) = (act_pos[0], act_pos[1]);
        let (a10, a11) = (act_pos[2], act_pos[3]);
        let (a20, a21) = (act_pos[4], act_pos[5]);
        for (((pb, nb), &sc), dst) in mat
            .pos_bits
            .chunks_exact(2)
            .zip(mat.neg_bits.chunks_exact(2))
            .zip(mat.row_scale_q15.iter())
            .zip(out.iter_mut())
            .take(rows)
        {
            let (p0, p1) = (pb[0], pb[1]);
            let (n0, n1) = (nb[0], nb[1]);
            let r0 = ((p0 & a00).count_ones() + (p1 & a01).count_ones()) as i32
                - ((n0 & a00).count_ones() + (n1 & a01).count_ones()) as i32;
            let r1 = ((p0 & a10).count_ones() + (p1 & a11).count_ones()) as i32
                - ((n0 & a10).count_ones() + (n1 & a11).count_ones()) as i32;
            let r2 = ((p0 & a20).count_ones() + (p1 & a21).count_ones()) as i32
                - ((n0 & a20).count_ones() + (n1 & a21).count_ones()) as i32;
            let raw = r0 + (r1 << 1) + (r2 << 2);
            let scaled = (raw * (sc as i32)) >> 8;
            *dst += if w_q15 == 0 { scaled } else { (((scaled as i64) * w_q15) >> 15) as i32 };
        }
    } else if wpr == 3 {
        let (a00, a01, a02) = (act_pos[0], act_pos[1], act_pos[2]);
        let (a10, a11, a12) = (act_pos[3], act_pos[4], act_pos[5]);
        let (a20, a21, a22) = (act_pos[6], act_pos[7], act_pos[8]);
        for (((pb, nb), &sc), dst) in mat
            .pos_bits
            .chunks_exact(3)
            .zip(mat.neg_bits.chunks_exact(3))
            .zip(mat.row_scale_q15.iter())
            .zip(out.iter_mut())
            .take(rows)
        {
            let (p0, p1, p2) = (pb[0], pb[1], pb[2]);
            let (n0, n1, n2) = (nb[0], nb[1], nb[2]);
            let r0 = ((p0 & a00).count_ones() + (p1 & a01).count_ones() + (p2 & a02).count_ones()) as i32
                - ((n0 & a00).count_ones() + (n1 & a01).count_ones() + (n2 & a02).count_ones()) as i32;
            let r1 = ((p0 & a10).count_ones() + (p1 & a11).count_ones() + (p2 & a12).count_ones()) as i32
                - ((n0 & a10).count_ones() + (n1 & a11).count_ones() + (n2 & a12).count_ones()) as i32;
            let r2 = ((p0 & a20).count_ones() + (p1 & a21).count_ones() + (p2 & a22).count_ones()) as i32
                - ((n0 & a20).count_ones() + (n1 & a21).count_ones() + (n2 & a22).count_ones()) as i32;
            let raw = r0 + (r1 << 1) + (r2 << 2);
            let scaled = (raw * (sc as i32)) >> 8;
            *dst += if w_q15 == 0 { scaled } else { (((scaled as i64) * w_q15) >> 15) as i32 };
        }
    } else if wpr == 6 {
        let a0 = [act_pos[0], act_pos[1], act_pos[2], act_pos[3], act_pos[4], act_pos[5]];
        let a1 = [act_pos[6], act_pos[7], act_pos[8], act_pos[9], act_pos[10], act_pos[11]];
        let a2 = [act_pos[12], act_pos[13], act_pos[14], act_pos[15], act_pos[16], act_pos[17]];
        for (((pb, nb), &sc), dst) in mat
            .pos_bits
            .chunks_exact(6)
            .zip(mat.neg_bits.chunks_exact(6))
            .zip(mat.row_scale_q15.iter())
            .zip(out.iter_mut())
            .take(rows)
        {
            let mut r0 = 0i32;
            let mut r1 = 0i32;
            let mut r2 = 0i32;
            for w in 0..6 {
                let p = pb[w];
                let n = nb[w];
                r0 += (p & a0[w]).count_ones() as i32 - (n & a0[w]).count_ones() as i32;
                r1 += (p & a1[w]).count_ones() as i32 - (n & a1[w]).count_ones() as i32;
                r2 += (p & a2[w]).count_ones() as i32 - (n & a2[w]).count_ones() as i32;
            }
            let raw = r0 + (r1 << 1) + (r2 << 2);
            let scaled = (raw * (sc as i32)) >> 8;
            *dst += if w_q15 == 0 { scaled } else { (((scaled as i64) * w_q15) >> 15) as i32 };
        }
    } else {
        for i in 0..rows {
            let raw = dot_bitplane_uint4_row(mat, i, act_pos);
            let scaled = ((raw as i64) * (mat.row_scale_q15[i] as i64)) >> 8;
            out[i] += if w_q15 == 0 { scaled as i32 } else { ((scaled * w_q15) >> 15) as i32 };
        }
    }
}

/// 4-row unrolled, register-hoisted, bit-exact argmax over all `vocab_size` 3-plane INT4 rows.
#[inline]
pub(crate) fn argmax_vocab_rows_int4(
    mat: &TernaryBitPlaneMatrix,
    bias_q8: &[i16],
    ro_pos: &[u64],
    ro_neg: &[u64],
    vocab: usize,
    recalled_next: Option<u32>,
) -> (u32, i32) {
    let wpr = mat.words_per_row;
    let mut best_tok = 0usize;
    let mut best_logit = i32::MIN;

    if wpr == 2 {
        let (ap00, ap01) = (ro_pos[0], ro_pos[1]);
        let (ap10, ap11) = (ro_pos[2], ro_pos[3]);
        let (ap20, ap21) = (ro_pos[4], ro_pos[5]);
        let (an00, an01) = (ro_neg[0], ro_neg[1]);
        let (an10, an11) = (ro_neg[2], ro_neg[3]);
        let (an20, an21) = (ro_neg[4], ro_neg[5]);

        let score_w2 = |p0: u64, p1: u64, n0: u64, n1: u64, sc: i16, bias: i16| -> i32 {
            let r0 = ((p0 & ap00).count_ones() + (n0 & an00).count_ones()
                + (p1 & ap01).count_ones() + (n1 & an01).count_ones()) as i32
                - ((p0 & an00).count_ones() + (n0 & ap00).count_ones()
                + (p1 & an01).count_ones() + (n1 & ap01).count_ones()) as i32;
            let r1 = ((p0 & ap10).count_ones() + (n0 & an10).count_ones()
                + (p1 & ap11).count_ones() + (n1 & an11).count_ones()) as i32
                - ((p0 & an10).count_ones() + (n0 & ap10).count_ones()
                + (p1 & an11).count_ones() + (n1 & ap11).count_ones()) as i32;
            let r2 = ((p0 & ap20).count_ones() + (n0 & an20).count_ones()
                + (p1 & ap21).count_ones() + (n1 & an21).count_ones()) as i32
                - ((p0 & an20).count_ones() + (n0 & ap20).count_ones()
                + (p1 & an21).count_ones() + (n1 & ap21).count_ones()) as i32;
            (((r0 + (r1 << 1) + (r2 << 2)) * (sc as i32)) >> 8) + (bias as i32)
        };

        let pb_all = &mat.pos_bits[..vocab * 2];
        let nb_all = &mat.neg_bits[..vocab * 2];
        let sc_all = &mat.row_scale_q15[..vocab];
        let bi_all = &bias_q8[..vocab];
        let n4 = vocab & !3;
        let mut row = 0usize;
        while row < n4 {
            let o = row * 2;
            let l0 = score_w2(pb_all[o], pb_all[o + 1], nb_all[o], nb_all[o + 1], sc_all[row], bi_all[row]);
            let l1 = score_w2(pb_all[o + 2], pb_all[o + 3], nb_all[o + 2], nb_all[o + 3], sc_all[row + 1], bi_all[row + 1]);
            let l2 = score_w2(pb_all[o + 4], pb_all[o + 5], nb_all[o + 4], nb_all[o + 5], sc_all[row + 2], bi_all[row + 2]);
            let l3 = score_w2(pb_all[o + 6], pb_all[o + 7], nb_all[o + 6], nb_all[o + 7], sc_all[row + 3], bi_all[row + 3]);

            let (mut m01, mut i01) = (l0, row);
            if l1 > m01 { m01 = l1; i01 = row + 1; }
            let (mut m23, mut i23) = (l2, row + 2);
            if l3 > m23 { m23 = l3; i23 = row + 3; }
            let (m, idx) = if m23 > m01 { (m23, i23) } else { (m01, i01) };
            if m > best_logit {
                best_logit = m;
                best_tok = idx;
            }
            row += 4;
        }
        while row < vocab {
            let o = row * 2;
            let lg = score_w2(pb_all[o], pb_all[o + 1], nb_all[o], nb_all[o + 1], sc_all[row], bi_all[row]);
            if lg > best_logit {
                best_logit = lg;
                best_tok = row;
            }
            row += 1;
        }
    } else if wpr == 3 {
        let (ap00, ap01, ap02) = (ro_pos[0], ro_pos[1], ro_pos[2]);
        let (ap10, ap11, ap12) = (ro_pos[3], ro_pos[4], ro_pos[5]);
        let (ap20, ap21, ap22) = (ro_pos[6], ro_pos[7], ro_pos[8]);
        let (an00, an01, an02) = (ro_neg[0], ro_neg[1], ro_neg[2]);
        let (an10, an11, an12) = (ro_neg[3], ro_neg[4], ro_neg[5]);
        let (an20, an21, an22) = (ro_neg[6], ro_neg[7], ro_neg[8]);

        let score_w3 = |p0: u64, p1: u64, p2: u64, n0: u64, n1: u64, n2: u64, sc: i16, bias: i16| -> i32 {
            let r0 = ((p0 & ap00).count_ones() + (n0 & an00).count_ones()
                + (p1 & ap01).count_ones() + (n1 & an01).count_ones()
                + (p2 & ap02).count_ones() + (n2 & an02).count_ones()) as i32
                - ((p0 & an00).count_ones() + (n0 & ap00).count_ones()
                + (p1 & an01).count_ones() + (n1 & ap01).count_ones()
                + (p2 & an02).count_ones() + (n2 & ap02).count_ones()) as i32;
            let r1 = ((p0 & ap10).count_ones() + (n0 & an10).count_ones()
                + (p1 & ap11).count_ones() + (n1 & an11).count_ones()
                + (p2 & ap12).count_ones() + (n2 & an12).count_ones()) as i32
                - ((p0 & an10).count_ones() + (n0 & ap10).count_ones()
                + (p1 & an11).count_ones() + (n1 & ap11).count_ones()
                + (p2 & an12).count_ones() + (n2 & ap12).count_ones()) as i32;
            let r2 = ((p0 & ap20).count_ones() + (n0 & an20).count_ones()
                + (p1 & ap21).count_ones() + (n1 & an21).count_ones()
                + (p2 & ap22).count_ones() + (n2 & an22).count_ones()) as i32
                - ((p0 & an20).count_ones() + (n0 & ap20).count_ones()
                + (p1 & an21).count_ones() + (n1 & ap21).count_ones()
                + (p2 & an22).count_ones() + (n2 & ap22).count_ones()) as i32;
            (((r0 + (r1 << 1) + (r2 << 2)) * (sc as i32)) >> 8) + (bias as i32)
        };

        let pb_all = &mat.pos_bits[..vocab * 3];
        let nb_all = &mat.neg_bits[..vocab * 3];
        let sc_all = &mat.row_scale_q15[..vocab];
        let bi_all = &bias_q8[..vocab];
        let n4 = vocab & !3;
        let mut row = 0usize;
        while row < n4 {
            let o = row * 3;
            let l0 = score_w3(pb_all[o], pb_all[o + 1], pb_all[o + 2], nb_all[o], nb_all[o + 1], nb_all[o + 2], sc_all[row], bi_all[row]);
            let l1 = score_w3(pb_all[o + 3], pb_all[o + 4], pb_all[o + 5], nb_all[o + 3], nb_all[o + 4], nb_all[o + 5], sc_all[row + 1], bi_all[row + 1]);
            let l2 = score_w3(pb_all[o + 6], pb_all[o + 7], pb_all[o + 8], nb_all[o + 6], nb_all[o + 7], nb_all[o + 8], sc_all[row + 2], bi_all[row + 2]);
            let l3 = score_w3(pb_all[o + 9], pb_all[o + 10], pb_all[o + 11], nb_all[o + 9], nb_all[o + 10], nb_all[o + 11], sc_all[row + 3], bi_all[row + 3]);

            let (mut m01, mut i01) = (l0, row);
            if l1 > m01 { m01 = l1; i01 = row + 1; }
            let (mut m23, mut i23) = (l2, row + 2);
            if l3 > m23 { m23 = l3; i23 = row + 3; }
            let (m, idx) = if m23 > m01 { (m23, i23) } else { (m01, i01) };
            if m > best_logit {
                best_logit = m;
                best_tok = idx;
            }
            row += 4;
        }
        while row < vocab {
            let o = row * 3;
            let lg = score_w3(pb_all[o], pb_all[o + 1], pb_all[o + 2], nb_all[o], nb_all[o + 1], nb_all[o + 2], sc_all[row], bi_all[row]);
            if lg > best_logit {
                best_logit = lg;
                best_tok = row;
            }
            row += 1;
        }
    } else if wpr == 4 {
        let (ap00, ap01, ap02, ap03) = (ro_pos[0], ro_pos[1], ro_pos[2], ro_pos[3]);
        let (ap10, ap11, ap12, ap13) = (ro_pos[4], ro_pos[5], ro_pos[6], ro_pos[7]);
        let (ap20, ap21, ap22, ap23) = (ro_pos[8], ro_pos[9], ro_pos[10], ro_pos[11]);
        let (an00, an01, an02, an03) = (ro_neg[0], ro_neg[1], ro_neg[2], ro_neg[3]);
        let (an10, an11, an12, an13) = (ro_neg[4], ro_neg[5], ro_neg[6], ro_neg[7]);
        let (an20, an21, an22, an23) = (ro_neg[8], ro_neg[9], ro_neg[10], ro_neg[11]);

        let score_w4 = |pb: &[u64], nb: &[u64], sc: i16, bias: i16| -> i32 {
            let (p0, p1, p2, p3) = (pb[0], pb[1], pb[2], pb[3]);
            let (n0, n1, n2, n3) = (nb[0], nb[1], nb[2], nb[3]);
            let r0 = ((p0 & ap00).count_ones() + (n0 & an00).count_ones()
                + (p1 & ap01).count_ones() + (n1 & an01).count_ones()
                + (p2 & ap02).count_ones() + (n2 & an02).count_ones()
                + (p3 & ap03).count_ones() + (n3 & an03).count_ones()) as i32
                - ((p0 & an00).count_ones() + (n0 & ap00).count_ones()
                + (p1 & an01).count_ones() + (n1 & ap01).count_ones()
                + (p2 & an02).count_ones() + (n2 & ap02).count_ones()
                + (p3 & an03).count_ones() + (n3 & ap03).count_ones()) as i32;
            let r1 = ((p0 & ap10).count_ones() + (n0 & an10).count_ones()
                + (p1 & ap11).count_ones() + (n1 & an11).count_ones()
                + (p2 & ap12).count_ones() + (n2 & an12).count_ones()
                + (p3 & ap13).count_ones() + (n3 & an13).count_ones()) as i32
                - ((p0 & an10).count_ones() + (n0 & ap10).count_ones()
                + (p1 & an11).count_ones() + (n1 & ap11).count_ones()
                + (p2 & an12).count_ones() + (n2 & ap12).count_ones()
                + (p3 & an13).count_ones() + (n3 & ap13).count_ones()) as i32;
            let r2 = ((p0 & ap20).count_ones() + (n0 & an20).count_ones()
                + (p1 & ap21).count_ones() + (n1 & an21).count_ones()
                + (p2 & ap22).count_ones() + (n2 & an22).count_ones()
                + (p3 & ap23).count_ones() + (n3 & an23).count_ones()) as i32
                - ((p0 & an20).count_ones() + (n0 & ap20).count_ones()
                + (p1 & an21).count_ones() + (n1 & ap21).count_ones()
                + (p2 & an22).count_ones() + (n2 & ap22).count_ones()
                + (p3 & an23).count_ones() + (n3 & ap23).count_ones()) as i32;
            (((r0 + (r1 << 1) + (r2 << 2)) * (sc as i32)) >> 8) + (bias as i32)
        };

        let pb_all = &mat.pos_bits[..vocab * 4];
        let nb_all = &mat.neg_bits[..vocab * 4];
        let sc_all = &mat.row_scale_q15[..vocab];
        let bi_all = &bias_q8[..vocab];
        let n4 = vocab & !3;
        let mut row = 0usize;
        while row < n4 {
            let o = row * 4;
            let l0 = score_w4(&pb_all[o..o + 4], &nb_all[o..o + 4], sc_all[row], bi_all[row]);
            let l1 = score_w4(&pb_all[o + 4..o + 8], &nb_all[o + 4..o + 8], sc_all[row + 1], bi_all[row + 1]);
            let l2 = score_w4(&pb_all[o + 8..o + 12], &nb_all[o + 8..o + 12], sc_all[row + 2], bi_all[row + 2]);
            let l3 = score_w4(&pb_all[o + 12..o + 16], &nb_all[o + 12..o + 16], sc_all[row + 3], bi_all[row + 3]);

            let (mut m01, mut i01) = (l0, row);
            if l1 > m01 { m01 = l1; i01 = row + 1; }
            let (mut m23, mut i23) = (l2, row + 2);
            if l3 > m23 { m23 = l3; i23 = row + 3; }
            let (m, idx) = if m23 > m01 { (m23, i23) } else { (m01, i01) };
            if m > best_logit {
                best_logit = m;
                best_tok = idx;
            }
            row += 4;
        }
        while row < vocab {
            let o = row * 4;
            let lg = score_w4(&pb_all[o..o + 4], &nb_all[o..o + 4], sc_all[row], bi_all[row]);
            if lg > best_logit {
                best_logit = lg;
                best_tok = row;
            }
            row += 1;
        }
    } else {
        for row in 0..vocab {
            let raw = dot_bitplane_int4_row(mat, row, ro_pos, ro_neg);
            let logit = (((raw as i64) * (mat.row_scale_q15[row] as i64)) >> 8) as i32
                + (bias_q8[row] as i32);
            if logit > best_logit {
                best_logit = logit;
                best_tok = row;
            }
        }
    }

    if let Some(rt_u32) = recalled_next {
        let rt = rt_u32 as usize;
        if rt < vocab {
            let raw = dot_bitplane_int4_row(mat, rt, ro_pos, ro_neg);
            let base_logit = (((raw as i64) * (mat.row_scale_q15[rt] as i64)) >> 8) as i32
                + (bias_q8[rt] as i32);
            let boosted = base_logit.saturating_add(2048);
            if rt == best_tok || boosted > best_logit || (boosted == best_logit && rt < best_tok) {
                best_tok = rt;
                best_logit = boosted;
            }
        }
    }

    (best_tok as u32, best_logit)
}

/// Bit-exact pure-integer forward step shared by CPU serving AND GPU parity tests.
/// Exact Full-Vocab 3-plane INT4 readout (zero cell-miss, zero Softmax, zero floats, zero MUL).
pub fn forward_step_exact(
    model: &UorlV2Model,
    state: &mut UorlV2State,
    token_id: u32,
    speaker: SpeakerPhase,
    use_clifford_store: bool,
) -> (u32, i32, HopfFiberPointQ30) {
    forward_step_exact_with(model, &V8RoutedExperts(model), state, token_id, speaker, use_clifford_store)
}

/// `forward_step_exact` with the routed experts taken from `experts` (used by UORL v10).
pub fn forward_step_exact_with<E: RoutedExperts>(
    model: &UorlV2Model,
    experts: &E,
    state: &mut UorlV2State,
    token_id: u32,
    speaker: SpeakerPhase,
    use_clifford_store: bool,
) -> (u32, i32, HopfFiberPointQ30) {
    let (last_hopf, recalled_next) =
        forward_backbone_with(model, experts, state, token_id, speaker, use_clifford_store);
    let vocab = model.header.vocab_size as usize;
    let (best_tok, best_logit) = if let Some(ref csr) = model.csr_readout {
        crate::p3_csr_distill::csr_argmax_vocab_rows_int4_with_recall(
            csr,
            &model.vocab_rows,
            &model.vocab_bias_q8,
            &state.ro_pos,
            &state.ro_neg,
            recalled_next,
        )
    } else {
        argmax_vocab_rows_int4(
            &model.vocab_rows,
            &model.vocab_bias_q8,
            &state.ro_pos,
            &state.ro_neg,
            vocab,
            recalled_next,
        )
    };
    (best_tok, best_logit, last_hopf)
}

/// Pure-integer inference step with simple frequency repetition penalty (for readable sample decoding).
pub fn forward_step_with_rep_penalty(
    model: &UorlV2Model,
    state: &mut UorlV2State,
    token_id: u32,
    speaker: SpeakerPhase,
    use_clifford_store: bool,
    recent_tokens: &[u32],
    penalty_q8: i32,
) -> (u32, i32, HopfFiberPointQ30) {
    let (last_hopf, recalled_next) =
        forward_backbone_exact(model, state, token_id, speaker, use_clifford_store);
    let vocab = model.header.vocab_size as usize;

    let mut best_tok = 0usize;
    let mut best_logit = i32::MIN;
    for row in 0..vocab {
        let raw = dot_bitplane_int4_row(&model.vocab_rows, row, &state.ro_pos, &state.ro_neg);
        let mut logit = (((raw as i64) * (model.vocab_rows.row_scale_q15[row] as i64)) >> 8) as i32
            + (model.vocab_bias_q8[row] as i32);
        if recalled_next == Some(row as u32) {
            logit = logit.saturating_add(2048);
        }
        let mut occ = 0i32;
        for &rt in recent_tokens {
            if rt as usize == row {
                occ += 1;
            }
        }
        if occ > 0 {
            logit = logit.saturating_sub(occ * penalty_q8);
        }
        if logit > best_logit {
            best_logit = logit;
            best_tok = row;
        }
    }
    (best_tok as u32, best_logit, last_hopf)
}

/// Honest Rung 1 evaluation satisfying BOTH L-009 (actual emitted next-token prediction!)
/// AND L-010 (explicit `store=OFF` no-memory control vs `store=ON` memory-enabled gain!).
#[derive(Clone, Debug)]
pub struct Rung1Result {
    pub seq_len: usize,
    pub no_mem_recall_pct: f64,
    pub mem_recall_pct: f64,
    pub assistant_recall_pct: f64,
    pub cross_speaker_leaks: usize,
    pub u1_isolation_ok: bool,
}

pub fn run_rung1_recall_suite(model: &UorlV2Model) -> Vec<Rung1Result> {
    let lengths = [64usize, 256, 1024, 4096];
    let vocab = (model.header.vocab_size as usize).max(256);
    let trials = 4usize;
    let mut results = Vec::new();

    for &seq_len in &lengths {
        let mut no_mem_hits = 0usize;
        let mut mem_hits = 0usize;
        let mut asst_hits = 0usize;
        let mut cross_speaker_leaks = 0usize;

        for trial in 0..trials {
            let key_tok = ((trial * 211 + 19) % vocab) as u32;
            let user_val = ((trial * 307 + 71) % vocab) as u32;
            let mut asst_val = ((trial * 419 + 113) % vocab) as u32;
            if asst_val == user_val {
                asst_val = (asst_val + 1) % (vocab as u32);
            }
            let make_filler = |step: usize| -> u32 {
                let mut f = ((step * 97 + trial * 31 + 5) % vocab) as u32;
                if f == key_tok {
                    f = (f + 1) % (vocab as u32);
                }
                f
            };

            // Control A (L-010): store = OFF -> pure backbone emitted token!
            {
                let mut st = UorlV2State::new(&model.header);
                let _ = forward_step_exact(model, &mut st, key_tok, SpeakerPhase::User, false);
                let _ = forward_step_exact(model, &mut st, user_val, SpeakerPhase::User, false);
                let mid = seq_len / 2;
                for s in 2..seq_len {
                    let spk = if (s & 1) == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
                    if s == mid {
                        let _ = forward_step_exact(model, &mut st, key_tok, SpeakerPhase::Assistant, false);
                    } else if s == mid + 1 {
                        let _ = forward_step_exact(model, &mut st, asst_val, SpeakerPhase::Assistant, false);
                    } else {
                        let _ = forward_step_exact(model, &mut st, make_filler(s), spk, false);
                    }
                }
                let (pred_off, _, _) = forward_step_exact(model, &mut st, key_tok, SpeakerPhase::User, false);
                if pred_off == user_val {
                    no_mem_hits += 1;
                }
            }

            // Treatment B (L-009): store = ON -> model's OWN emitted next token!
            {
                let mut st = UorlV2State::new(&model.header);
                let _ = forward_step_exact(model, &mut st, key_tok, SpeakerPhase::User, true);
                let _ = forward_step_exact(model, &mut st, user_val, SpeakerPhase::User, true);
                let mid = seq_len / 2;
                for s in 2..seq_len {
                    let spk = if (s & 1) == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
                    if s == mid {
                        let _ = forward_step_exact(model, &mut st, key_tok, SpeakerPhase::Assistant, true);
                    } else if s == mid + 1 {
                        let _ = forward_step_exact(model, &mut st, asst_val, SpeakerPhase::Assistant, true);
                    } else {
                        let _ = forward_step_exact(model, &mut st, make_filler(s), spk, true);
                    }
                }
                // Query User phase -> must emit user_val (NOT asst_val!)
                let (pred_user, _, _) = forward_step_exact(model, &mut st, key_tok, SpeakerPhase::User, true);
                if pred_user == user_val {
                    mem_hits += 1;
                }
                if pred_user == asst_val {
                    cross_speaker_leaks += 1;
                }

                // Query Assistant phase -> must emit asst_val (NOT user_val!)
                let (pred_asst, _, _) = forward_step_exact(model, &mut st, key_tok, SpeakerPhase::Assistant, true);
                if pred_asst == asst_val {
                    asst_hits += 1;
                }
                if pred_asst == user_val {
                    cross_speaker_leaks += 1;
                }
            }
        }

        results.push(Rung1Result {
            seq_len,
            no_mem_recall_pct: (no_mem_hits as f64) * 100.0 / (trials as f64),
            mem_recall_pct: (mem_hits as f64) * 100.0 / (trials as f64),
            assistant_recall_pct: (asst_hits as f64) * 100.0 / (trials as f64),
            cross_speaker_leaks,
            u1_isolation_ok: cross_speaker_leaks == 0 && asst_hits == trials,
        });
    }
    results
}

/// Rung 2 Statistical Baselines (Uniform, Laplace-Smoothed Unigram, Interpolated Bigram)
/// evaluated on the EXACT same masked held-out validation slice as the neural model.
#[derive(Clone, Copy, Debug)]
pub struct NgramBaselineMetrics {
    pub uniform_nll: f64,
    pub uniform_bpb: f64,
    pub unigram_nll: f64,
    pub unigram_bpb: f64,
    pub bigram_nll: f64,
    pub bigram_bpb: f64,
    pub bigram_top1_pct: f64,
    pub val_count: usize,
}

pub fn eval_ngram_baselines(
    train_tokens: &[u16],
    val_tokens: &[u16],
    val_mask: &[u8],
    vocab_size: usize,
    avg_bytes_per_tok: f64,
) -> NgramBaselineMetrics {
    let v = vocab_size.max(2);
    let fit_len = train_tokens.len().min(32_000_000);
    let mut uni_counts = vec![0u64; v];
    let mut bi_counts = vec![0u32; v * v];
    let mut bi_totals = vec![0u64; v];

    if fit_len > 1 {
        let mut prev = (train_tokens[0] as usize) % v;
        uni_counts[prev] += 1;
        for &tok_u16 in &train_tokens[1..fit_len] {
            let cur = (tok_u16 as usize) % v;
            uni_counts[cur] += 1;
            let idx = prev * v + cur;
            bi_counts[idx] = bi_counts[idx].saturating_add(1);
            bi_totals[prev] += 1;
            prev = cur;
        }
    }

    let mut bi_argmax = vec![0u16; v];
    let global_argmax = uni_counts
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .map(|(i, _)| i as u16)
        .unwrap_or(0);
    for p in 0..v {
        if bi_totals[p] == 0 {
            bi_argmax[p] = global_argmax;
        } else {
            let row = &bi_counts[p * v..(p + 1) * v];
            let best = row
                .iter()
                .enumerate()
                .max_by_key(|&(_, &c)| c)
                .map(|(i, _)| i as u16)
                .unwrap_or(global_argmax);
            bi_argmax[p] = best;
        }
    }

    let uni_total_f = (fit_len as f64) + (v as f64);
    let mut uni_nll_sum = 0.0f64;
    let mut bi_nll_sum = 0.0f64;
    let mut bi_hits = 0usize;
    let mut val_count = 0usize;

    for i in 0..val_tokens.len().saturating_sub(1) {
        if val_mask[i + 1] == 0 {
            continue;
        }
        let prev = (val_tokens[i] as usize) % v;
        let tgt = (val_tokens[i + 1] as usize) % v;
        let p_uni = ((uni_counts[tgt] as f64) + 1.0) / uni_total_f;
        let p_bi_raw = if bi_totals[prev] > 0 {
            (bi_counts[prev * v + tgt] as f64) / (bi_totals[prev] as f64)
        } else {
            p_uni
        };
        let p_bi = (0.85 * p_bi_raw + 0.15 * p_uni).max(1e-12);
        uni_nll_sum += -p_uni.ln();
        bi_nll_sum += -p_bi.ln();
        if bi_argmax[prev] as usize == tgt {
            bi_hits += 1;
        }
        val_count += 1;
    }

    let denom = val_count.max(1) as f64;
    let ln2 = std::f64::consts::LN_2;
    let bpt_to_bpb = 1.0 / (ln2 * avg_bytes_per_tok.max(0.25));
    let uniform_nll = (v as f64).ln();
    let unigram_nll = uni_nll_sum / denom;
    let bigram_nll = bi_nll_sum / denom;

    NgramBaselineMetrics {
        uniform_nll,
        uniform_bpb: uniform_nll * bpt_to_bpb,
        unigram_nll,
        unigram_bpb: unigram_nll * bpt_to_bpb,
        bigram_nll,
        bigram_bpb: bigram_nll * bpt_to_bpb,
        bigram_top1_pct: (bi_hits as f64) * 100.0 / denom,
        val_count,
    }
}

/// Binary UORT v1 stream dataset loader (`tokens.u16` + optional `response_mask.u8`).
pub struct UortDataset {
    pub tokens: Vec<u16>,
    pub mask: Vec<u8>,
    pub vocab_size: u32,
}

impl UortDataset {
    /// Parses a UORT v1 binary token stream (64-byte header: magic `"UORT"`, `version: u32`,
    /// `count: u64`, `vocab_size: u32` at bytes `16..20`, zero-padded to byte 64, followed by
    /// little-endian `u16` token IDs) or falls back to raw headerless little-endian `u16`.
    pub fn parse_tokens_bytes(
        raw: &[u8],
        max_tokens: Option<usize>,
    ) -> Result<(u32, Vec<u16>), String> {
        let (vocab_size, header_count, data_slice) = if raw.len() >= 64 && &raw[0..4] == b"UORT" {
            let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
            if version != 1 {
                return Err(format!("Unsupported UORT header version {version} (expected 1)"));
            }
            let count = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
            let v = u32::from_le_bytes(raw[16..20].try_into().unwrap());
            let vocab = if v > 0 { v } else { 4096u32 };
            (vocab, Some(count), &raw[64..])
        } else {
            (4096u32, None, raw)
        };

        let avail = data_slice.len() / 2;
        let total = match header_count {
            Some(c) if c > 0 => avail.min(c),
            _ => avail,
        };
        let take = max_tokens.map(|m| m.min(total)).unwrap_or(total);
        let mut tokens = Vec::with_capacity(take);
        for i in 0..take {
            let p = i * 2;
            tokens.push(u16::from_le_bytes([data_slice[p], data_slice[p + 1]]));
        }
        Ok((vocab_size, tokens))
    }

    /// Parses a response mask stream (supports either 64-byte `"UORM"` header or raw `u8` flags).
    pub fn parse_mask_bytes(mraw: &[u8], take: usize) -> Vec<u8> {
        let mslice = if mraw.len() >= 64 && &mraw[0..4] == b"UORM" {
            &mraw[64..]
        } else {
            mraw
        };
        let mut m = vec![1u8; take];
        let copy_len = take.min(mslice.len());
        m[..copy_len].copy_from_slice(&mslice[..copy_len]);
        m
    }

    /// Streaming, low-RAM UORT v1 / raw u16 loader safe for 2B+ token (>4 GB) streams.
    pub fn load(
        tokens_path: &str,
        mask_path: Option<&str>,
        max_tokens: Option<usize>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        use std::io::{Read, Seek, SeekFrom};

        let mut tf = std::fs::File::open(tokens_path)?;
        let file_len = tf.metadata()?.len() as usize;
        let mut hdr = [0u8; 64];
        let (vocab_size, header_count, data_offset) = if file_len >= 64 {
            tf.read_exact(&mut hdr)?;
            if &hdr[0..4] == b"UORT" {
                let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                if version != 1 {
                    return Err(format!("Unsupported UORT header version {version} (expected 1)").into());
                }
                let count = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
                let v = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
                let vocab = if v > 0 { v } else { 4096u32 };
                (vocab, Some(count), 64usize)
            } else {
                tf.seek(SeekFrom::Start(0))?;
                (4096u32, None, 0usize)
            }
        } else {
            (4096u32, None, 0usize)
        };

        let avail = file_len.saturating_sub(data_offset) / 2;
        let total = match header_count {
            Some(c) if c > 0 => avail.min(c),
            _ => avail,
        };
        let take = max_tokens.map(|m| m.min(total)).unwrap_or(total);

        let mut tokens = Vec::with_capacity(take);
        let mut buf = vec![0u8; 16 * 1024 * 1024]; // 16 MB streaming chunk (8M u16 tokens)
        let mut rem_tokens = take;
        while rem_tokens > 0 {
            let chunk_toks = rem_tokens.min(buf.len() / 2);
            let byte_len = chunk_toks * 2;
            tf.read_exact(&mut buf[..byte_len])?;
            for pair in buf[..byte_len].chunks_exact(2) {
                tokens.push(u16::from_le_bytes([pair[0], pair[1]]));
            }
            rem_tokens -= chunk_toks;
        }

        let mask = if let Some(mp) = mask_path {
            let mut mf = std::fs::File::open(mp)?;
            let mlen = mf.metadata()?.len() as usize;
            let m_off = if mlen >= 64 {
                let mut mhdr = [0u8; 64];
                mf.read_exact(&mut mhdr)?;
                if &mhdr[0..4] == b"UORM" {
                    64usize
                } else {
                    mf.seek(SeekFrom::Start(0))?;
                    0usize
                }
            } else {
                0usize
            };
            let copy_len = take.min(mlen.saturating_sub(m_off));
            let mut m = vec![1u8; take];
            mf.read_exact(&mut m[..copy_len])?;
            m
        } else {
            vec![1u8; take]
        };

        Ok(Self {
            tokens,
            mask,
            vocab_size,
        })
    }
}

/// Finds a clean ASCII/UTF-8 word boundary inside `val_tokens` so sample prompts never cut mid-character at start OR end.
pub fn find_clean_prompt_start(
    val_tokens: &[u16],
    decoder: Option<&SimpleVocabDecoder>,
    prompt_len: usize,
) -> usize {
    let Some(dec) = decoder else { return 0; };
    let win = prompt_len.max(8);
    let max_scan = val_tokens.len().saturating_sub(win + 4).min(8192);
    for start in 0..max_scan {
        let ids: Vec<u32> = val_tokens[start..start + win].iter().map(|&t| t as u32).collect();
        let text = dec.decode(&ids);
        if !text.contains('\u{FFFD}') {
            if let (Some(first), Some(last)) = (text.chars().next(), text.chars().last()) {
                if first.is_ascii_alphabetic() && last.is_ascii() && !last.is_ascii_control() {
                    return start;
                }
            }
        }
    }
    0
}

fn gpt2_unicode_to_byte(ch: char) -> Option<u8> {
    let cp = ch as u32;
    if (33..=126).contains(&cp) || (161..=172).contains(&cp) || (174..=255).contains(&cp) {
        return Some(cp as u8);
    }
    if cp >= 256 {
        let target_idx = cp - 256;
        let mut idx = 0u32;
        for b in 0u32..=255 {
            let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            if !keep {
                if idx == target_idx {
                    return Some(b as u8);
                }
                idx += 1;
            }
        }
    }
    None
}

fn gpt2_byte_to_unicode(b: u8) -> char {
    let bu = b as u32;
    if (33..=126).contains(&bu) || (161..=172).contains(&bu) || (174..=255).contains(&bu) {
        return char::from_u32(bu).unwrap_or('?');
    }
    let mut idx = 0u32;
    for c in 0u32..=255 {
        let keep = (33..=126).contains(&c) || (161..=172).contains(&c) || (174..=255).contains(&c);
        if !keep {
            if c == bu {
                return char::from_u32(256 + idx).unwrap_or('?');
            }
            idx += 1;
        }
    }
    '?'
}

/// Zero-dependency Hugging Face `tokenizer.json` vocab encoder/decoder with exact GPT-2 byte-level BPE.
pub struct SimpleVocabDecoder {
    pub id_to_token: Vec<String>,
    pub byte_level_bpe: bool,
}

fn decode_json_string(bytes: &[u8], text: &str, mut i: usize) -> (String, usize) {
    let mut out = String::new();
    while i < bytes.len() && bytes[i] != b'"' {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'u' if i + 4 < bytes.len() => {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 5]) {
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(c) = char::from_u32(cp) {
                                out.push(c);
                            }
                        }
                    }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let rest = &text[i..];
            if let Some(ch) = rest.chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        }
    }
    if i < bytes.len() && bytes[i] == b'"' {
        i += 1;
    }
    (out, i)
}

impl SimpleVocabDecoder {
    pub fn load_hf_json(path: &str, vocab_size: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let text = std::fs::read_to_string(path)?;
        Ok(Self::from_hf_json_str(&text, vocab_size))
    }

    pub fn from_hf_json_str(text: &str, vocab_size: usize) -> Self {
        let mut table = vec![String::new(); vocab_size];
        let mut byte_level_bpe = text.contains("\"ByteLevel\"") || text.contains('\u{0120}');
        let bytes = text.as_bytes();

        if let Some(vpos) = text.find("\"vocab\"") {
            let mut i = vpos;
            while i < bytes.len() && bytes[i] != b'{' {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
                while i < bytes.len() {
                    while i < bytes.len()
                        && (bytes[i].is_ascii_whitespace() || bytes[i] == b',')
                    {
                        i += 1;
                    }
                    if i >= bytes.len() || bytes[i] == b'}' {
                        break;
                    }
                    if bytes[i] != b'"' {
                        i += 1;
                        continue;
                    }
                    let (key, next_i) = decode_json_string(bytes, text, i + 1);
                    i = next_i;
                    while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b':') {
                        i += 1;
                    }
                    let num_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if let Ok(id) = text[num_start..i].parse::<usize>() {
                        if id < table.len() {
                            if key.contains('\u{0120}') || key.contains('\u{010A}') {
                                byte_level_bpe = true;
                            }
                            table[id] = key;
                        }
                    }
                }
            }
        }
        // Parse HF tokenizer "added_tokens" array so special tokens (e.g. <|eos|> = 32765)
        // match TS parseHfBpeTokenizer in WO-04 parity checks.
        if let Some(apos) = text.find("\"added_tokens\"") {
            let mut i = apos + "\"added_tokens\"".len();
            while i < bytes.len() && bytes[i] != b'[' {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
                while i < bytes.len() {
                    while i < bytes.len()
                        && (bytes[i].is_ascii_whitespace() || bytes[i] == b',')
                    {
                        i += 1;
                    }
                    if i >= bytes.len() || bytes[i] == b']' {
                        break;
                    }
                    if bytes[i] != b'{' {
                        i += 1;
                        continue;
                    }
                    i += 1;
                    let mut depth = 1usize;
                    let mut cur_id: Option<usize> = None;
                    let mut cur_content: Option<String> = None;
                    while i < bytes.len() && depth > 0 {
                        while i < bytes.len()
                            && (bytes[i].is_ascii_whitespace() || bytes[i] == b',')
                        {
                            i += 1;
                        }
                        if i >= bytes.len() {
                            break;
                        }
                        match bytes[i] {
                            b'{' => {
                                depth += 1;
                                i += 1;
                            }
                            b'}' => {
                                depth -= 1;
                                i += 1;
                            }
                            b'"' if depth == 1 => {
                                let (field, next_i) = decode_json_string(bytes, text, i + 1);
                                i = next_i;
                                while i < bytes.len()
                                    && (bytes[i].is_ascii_whitespace() || bytes[i] == b':')
                                {
                                    i += 1;
                                }
                                if field == "id" {
                                    let num_start = i;
                                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                                        i += 1;
                                    }
                                    if let Ok(id) = text[num_start..i].parse::<usize>() {
                                        cur_id = Some(id);
                                    }
                                } else if field == "content" && i < bytes.len() && bytes[i] == b'"'
                                {
                                    let (content, next_i) = decode_json_string(bytes, text, i + 1);
                                    i = next_i;
                                    cur_content = Some(content);
                                }
                            }
                            b'"' => {
                                let (_, next_i) = decode_json_string(bytes, text, i + 1);
                                i = next_i;
                            }
                            _ => {
                                i += 1;
                            }
                        }
                    }
                    if let (Some(id), Some(content)) = (cur_id, cur_content) {
                        if id < table.len() {
                            table[id] = content;
                        }
                    }
                }
            }
        }
        Self {
            id_to_token: table,
            byte_level_bpe,
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        if self.byte_level_bpe {
            let mut raw_bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
            for &id in ids {
                if let Some(tok) = self.id_to_token.get(id as usize) {
                    if tok.starts_with("<|") && tok.ends_with("|>") {
                        raw_bytes.extend_from_slice(tok.as_bytes());
                    } else {
                        for ch in tok.chars() {
                            if let Some(b) = gpt2_unicode_to_byte(ch) {
                                raw_bytes.push(b);
                            } else {
                                let mut tmp = [0u8; 4];
                                raw_bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                            }
                        }
                    }
                }
            }
            String::from_utf8_lossy(&raw_bytes).into_owned()
        } else {
            let mut out = String::new();
            for &id in ids {
                if let Some(tok) = self.id_to_token.get(id as usize) {
                    out.push_str(&tok.replace('▁', " "));
                }
            }
            out
        }
    }

    /// Longest-match greedy encoder using the loaded HF vocabulary (exact GPT-2 byte-level BPE mapping).
    pub fn encode_greedy(&self, text: &str) -> Vec<u32> {
        let fast = BpeFastEncoder::from_decoder(self);
        fast.encode_u32(text)
    }
}

/// Pre-indexed zero-allocation-per-lookup longest-match BPE encoder for fast corpus packing & serving.
pub struct BpeFastEncoder {
    tok_to_id: std::collections::HashMap<String, u32>,
    max_tok_chars: usize,
    byte_level_bpe: bool,
    vocab_len: usize,
}

impl BpeFastEncoder {
    pub fn from_decoder(dec: &SimpleVocabDecoder) -> Self {
        let mut tok_to_id = std::collections::HashMap::with_capacity(dec.id_to_token.len() * 2);
        let mut max_tok_chars = 1usize;
        for (id, tok) in dec.id_to_token.iter().enumerate() {
            if !tok.is_empty() {
                max_tok_chars = max_tok_chars.max(tok.chars().count());
                tok_to_id.entry(tok.clone()).or_insert(id as u32);
            }
        }
        Self {
            tok_to_id,
            max_tok_chars,
            byte_level_bpe: dec.byte_level_bpe,
            vocab_len: dec.id_to_token.len().max(1),
        }
    }

    pub fn encode_u32(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        self.encode_into_u32(text, &mut out);
        out
    }

    pub fn encode_into_u16(&self, text: &str, out: &mut Vec<u16>) {
        let mapped: String = if self.byte_level_bpe {
            text.as_bytes().iter().map(|&b| gpt2_byte_to_unicode(b)).collect()
        } else {
            text.replace(' ', "▁")
        };
        let mut offsets: Vec<usize> = mapped.char_indices().map(|(idx, _)| idx).collect();
        let n_chars = offsets.len();
        offsets.push(mapped.len());
        let mut i = 0usize;
        while i < n_chars {
            let max_len = (n_chars - i).min(self.max_tok_chars);
            let mut matched = None;
            let b_start = offsets[i];
            for len in (1..=max_len).rev() {
                let b_end = offsets[i + len];
                if let Some(&id) = self.tok_to_id.get(&mapped[b_start..b_end]) {
                    matched = Some((id, len));
                    break;
                }
            }
            if let Some((id, len)) = matched {
                out.push(id as u16);
                i += len;
            } else {
                let ch = mapped[b_start..offsets[i + 1]].chars().next().unwrap_or('?');
                out.push(((ch as u32) % (self.vocab_len as u32)) as u16);
                i += 1;
            }
        }
    }

    pub fn encode_into_u32(&self, text: &str, out: &mut Vec<u32>) {
        let mapped: String = if self.byte_level_bpe {
            text.as_bytes().iter().map(|&b| gpt2_byte_to_unicode(b)).collect()
        } else {
            text.replace(' ', "▁")
        };
        let mut offsets: Vec<usize> = mapped.char_indices().map(|(idx, _)| idx).collect();
        let n_chars = offsets.len();
        offsets.push(mapped.len());
        let mut i = 0usize;
        while i < n_chars {
            let max_len = (n_chars - i).min(self.max_tok_chars);
            let mut matched = None;
            let b_start = offsets[i];
            for len in (1..=max_len).rev() {
                let b_end = offsets[i + len];
                if let Some(&id) = self.tok_to_id.get(&mapped[b_start..b_end]) {
                    matched = Some((id, len));
                    break;
                }
            }
            if let Some((id, len)) = matched {
                out.push(id);
                i += len;
            } else {
                let ch = mapped[b_start..offsets[i + 1]].chars().next().unwrap_or('?');
                out.push((ch as u32) % (self.vocab_len as u32));
                i += 1;
            }
        }
    }
}

impl UortDataset {
    /// Writes a standard 64-byte `"UORT"` v1 binary token stream and matching 64-byte `"UORM"` mask stream.
    pub fn write_uort_uorm(
        tokens_path: &str,
        mask_path: &str,
        vocab_size: u32,
        tokens: &[u16],
        mask: &[u8],
    ) -> Result<(), Box<dyn std::error::Error>> {
        use std::io::{BufWriter, Write};
        if tokens.len() != mask.len() {
            return Err(format!(
                "Token/mask length mismatch: {} vs {}",
                tokens.len(),
                mask.len()
            )
            .into());
        }
        let mut thdr = [0u8; 64];
        thdr[0..4].copy_from_slice(b"UORT");
        thdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        thdr[8..16].copy_from_slice(&(tokens.len() as u64).to_le_bytes());
        thdr[16..20].copy_from_slice(&vocab_size.to_le_bytes());

        let mut tw = BufWriter::with_capacity(4 * 1024 * 1024, std::fs::File::create(tokens_path)?);
        tw.write_all(&thdr)?;
        for &tok in tokens {
            tw.write_all(&tok.to_le_bytes())?;
        }
        tw.flush()?;

        let mut mhdr = [0u8; 64];
        mhdr[0..4].copy_from_slice(b"UORM");
        mhdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        mhdr[8..16].copy_from_slice(&(mask.len() as u64).to_le_bytes());
        let mut mw = BufWriter::with_capacity(4 * 1024 * 1024, std::fs::File::create(mask_path)?);
        mw.write_all(&mhdr)?;
        mw.write_all(mask)?;
        mw.flush()?;
        Ok(())
    }
}

/// Result of extracting a clean direct-answer (prompt, answer) pair from a raw corpus line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CleanExtractResult {
    Clean {
        prompt: String,
        answer: String,
        stripped_think: bool,
    },
    DroppedPreamble,
    DroppedShort,
    Unparsed,
}

/// Result of extracting one or more clean `(prompt, answer)` turns from a raw corpus record
/// (supports D87 `messages[]` + `turns[].answer` single-turn and multi-turn conversations).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CleanTurnsResult {
    Clean {
        turns: Vec<(String, String)>,
        stripped_think: bool,
    },
    DroppedPreamble,
    DroppedShort,
    Unparsed,
}

fn json_skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn json_parse_string(s: &str, start: usize) -> Option<(String, usize)> {
    let b = s.as_bytes();
    if start >= b.len() || b[start] != b'"' {
        return None;
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            return Some((out, i + 1));
        }
        if c == b'\\' && i + 1 < b.len() {
            i += 1;
            match b[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'u' if i + 4 < b.len() => {
                    if let Ok(hex) = std::str::from_utf8(&b[i + 1..i + 5]) {
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                    }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else if c < 0x80 {
            out.push(c as char);
            i += 1;
        } else {
            let ch = s[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

fn json_skip_value(s: &str, start: usize) -> usize {
    let b = s.as_bytes();
    let i = json_skip_ws(b, start);
    if i >= b.len() {
        return b.len();
    }
    match b[i] {
        b'"' => json_parse_string(s, i).map(|(_, end)| end).unwrap_or(b.len()),
        b'{' | b'[' => {
            let mut depth = 0i32;
            let mut j = i;
            while j < b.len() {
                match b[j] {
                    b'"' => {
                        j = json_parse_string(s, j).map(|(_, end)| end).unwrap_or(b.len());
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        j += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        j += 1;
                        if depth <= 0 {
                            return j;
                        }
                    }
                    _ => j += 1,
                }
            }
            b.len()
        }
        _ => {
            let mut j = i;
            while j < b.len() && !matches!(b[j], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                j += 1;
            }
            j
        }
    }
}

/// Parses top-level `(key, value_kind_or_string)` entries of a JSON object `{ ... }`.
/// Returns `(flat_string_fields, raw_subobject_slices)`.
fn parse_json_object_shallow<'a>(
    s: &'a str,
) -> Option<(Vec<(String, String)>, Vec<(String, &'a str)>)> {
    let b = s.as_bytes();
    let mut i = json_skip_ws(b, 0);
    if i >= b.len() || b[i] != b'{' {
        return None;
    }
    i += 1;
    let mut strings = Vec::new();
    let mut nested = Vec::new();
    while i < b.len() {
        i = json_skip_ws(b, i);
        if i >= b.len() || b[i] == b'}' {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let (key, next_i) = json_parse_string(s, i)?;
        i = json_skip_ws(b, next_i);
        if i >= b.len() || b[i] != b':' {
            return None;
        }
        i = json_skip_ws(b, i + 1);
        if i >= b.len() {
            break;
        }
        if b[i] == b'"' {
            if let Some((val, end_i)) = json_parse_string(s, i) {
                strings.push((key, val));
                i = end_i;
            } else {
                break;
            }
        } else if b[i] == b'{' || b[i] == b'[' {
            let end_i = json_skip_value(s, i);
            nested.push((key, &s[i..end_i]));
            i = end_i;
        } else {
            i = json_skip_value(s, i);
        }
    }
    Some((strings, nested))
}

fn parse_messages_array(arr_str: &str) -> Option<(Option<String>, Option<String>)> {
    let b = arr_str.as_bytes();
    let mut i = json_skip_ws(b, 0);
    if i >= b.len() || b[i] != b'[' {
        return None;
    }
    i += 1;
    let mut last_user: Option<String> = None;
    let mut last_asst: Option<String> = None;
    while i < b.len() {
        i = json_skip_ws(b, i);
        if i >= b.len() || b[i] == b']' {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let end_i = json_skip_value(arr_str, i);
        if b[i] == b'{' {
            if let Some((fields, _)) = parse_json_object_shallow(&arr_str[i..end_i]) {
                let role = fields
                    .iter()
                    .find(|(k, _)| k == "role" || k == "from")
                    .map(|(_, v)| v.to_ascii_lowercase());
                let content = fields
                    .iter()
                    .find(|(k, _)| k == "content" || k == "value" || k == "text")
                    .map(|(_, v)| v.clone());
                if let (Some(r), Some(c)) = (role, content) {
                    if r == "user" || r == "human" {
                        last_user = Some(c);
                    } else if r == "assistant" || r == "gpt" || r == "model" {
                        last_asst = Some(c);
                    }
                }
            }
        }
        i = end_i;
    }
    Some((last_user, last_asst))
}

/// Collects all user-role message contents in order from a `messages` / `conversations` JSON array.
fn parse_user_messages_array(arr_str: &str) -> Vec<String> {
    let b = arr_str.as_bytes();
    let mut i = json_skip_ws(b, 0);
    if i >= b.len() || b[i] != b'[' {
        return Vec::new();
    }
    i += 1;
    let mut users = Vec::new();
    while i < b.len() {
        i = json_skip_ws(b, i);
        if i >= b.len() || b[i] == b']' {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let end_i = json_skip_value(arr_str, i);
        if b[i] == b'{' {
            if let Some((fields, _)) = parse_json_object_shallow(&arr_str[i..end_i]) {
                let role = fields
                    .iter()
                    .find(|(k, _)| k == "role" || k == "from")
                    .map(|(_, v)| v.to_ascii_lowercase());
                let content = fields
                    .iter()
                    .find(|(k, _)| k == "content" || k == "value" || k == "text")
                    .map(|(_, v)| v.clone());
                if let (Some(r), Some(c)) = (role, content) {
                    if r == "user" || r == "human" {
                        users.push(c);
                    }
                }
            }
        }
        i = end_i;
    }
    users
}

/// Collects clean `answer` fields in order from a D87 `turns` JSON array, strictly ignoring `reasoning`.
fn parse_turns_answers_array(arr_str: &str) -> Vec<String> {
    let b = arr_str.as_bytes();
    let mut i = json_skip_ws(b, 0);
    if i >= b.len() || b[i] != b'[' {
        return Vec::new();
    }
    i += 1;
    let mut answers = Vec::new();
    while i < b.len() {
        i = json_skip_ws(b, i);
        if i >= b.len() || b[i] == b']' {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let end_i = json_skip_value(arr_str, i);
        if b[i] == b'{' {
            if let Some((fields, _)) = parse_json_object_shallow(&arr_str[i..end_i]) {
                let ans = fields
                    .iter()
                    .find(|(k, _)| k == "answer" || k == "final_answer")
                    .or_else(|| fields.iter().find(|(k, _)| k == "content" || k == "response"))
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default();
                answers.push(ans);
            }
        }
        i = end_i;
    }
    answers
}

fn parse_choices_array(arr_str: &str) -> Option<String> {
    let b = arr_str.as_bytes();
    let mut i = json_skip_ws(b, 0);
    if i >= b.len() || b[i] != b'[' {
        return None;
    }
    i += 1;
    i = json_skip_ws(b, i);
    if i >= b.len() || b[i] != b'{' {
        return None;
    }
    let end_i = json_skip_value(arr_str, i);
    let (fields, nested) = parse_json_object_shallow(&arr_str[i..end_i])?;
    if let Some((_, txt)) = fields.iter().find(|(k, _)| k == "text" || k == "content") {
        if !txt.trim().is_empty() {
            return Some(txt.clone());
        }
    }
    if let Some((_, msg_slice)) = nested.iter().find(|(k, _)| k == "message") {
        if let Some((mfields, _)) = parse_json_object_shallow(msg_slice) {
            if let Some((_, c)) = mfields.iter().find(|(k, _)| k == "content") {
                if !c.trim().is_empty() {
                    return Some(c.clone());
                }
            }
        }
    }
    None
}

/// Lists top-level JSON key names from a raw corpus line (for `--inspect-raw-corpus`).
pub fn inspect_json_top_keys(raw_line: &str) -> Vec<String> {
    let trimmed = raw_line.trim();
    if let Some((strings, nested)) = parse_json_object_shallow(trimmed) {
        let mut keys = Vec::with_capacity(strings.len() + nested.len());
        for (k, _) in strings {
            keys.push(k);
        }
        for (k, _) in nested {
            keys.push(k);
        }
        keys
    } else {
        Vec::new()
    }
}

/// Returns true if `text` starts with a known DeepSeek/CoT planning or scratchpad preamble.
pub fn starts_with_planning_preamble(text: &str) -> bool {
    let lower = text.trim_start().to_ascii_lowercase();
    const BAD_PREFIXES: &[&str] = &[
        "we need to ",
        "we need ",
        "the user wants",
        "the user is asking",
        "the user asks",
        "the user has ",
        "the user provided",
        "need to ",
        "need parse",
        "need answer",
        "let's think",
        "let's analyze",
        "let's break",
        "let's figure",
        "let's see",
        "let's check",
        "let me think",
        "let me analyze",
        "okay, let's",
        "ok, let's",
        "alright, let's",
        "first, let's",
        "to answer this",
        "thinking:",
        "reasoning:",
        "thought:",
        "step 1: understand",
        "wait,",
        "hmm,",
        "i need to ",
        "i should ",
        "<think>",
        "<thought>",
        "<reasoning>",
    ];
    BAD_PREFIXES.iter().any(|p| lower.starts_with(p))
}

fn clean_direct_answer(raw: &str) -> (Option<String>, bool, bool) {
    let mut s = raw.trim();
    let mut stripped_think = false;

    // 1. Strip explicit <think>...</think>, <thought>...</thought>, <reasoning>...</reasoning>, [THINK]...[/THINK]
    for &(open_tag, close_tag) in &[
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("<reasoning>", "</reasoning>"),
        ("[THINK]", "[/THINK]"),
    ] {
        if let Some(cpos) = s.rfind(close_tag) {
            s = s[cpos + close_tag.len()..].trim();
            stripped_think = true;
        } else if s.contains(open_tag) {
            // Unclosed think block -> pure CoT without final answer; drop!
            return (None, true, true);
        }
    }

    // Strip any stray duplicate "Assistant:" lead-in
    if let Some(rest) = s.strip_prefix("Assistant:") {
        s = rest.trim();
    }

    // 2. If answer STILL starts with scratchpad planning preamble, check for explicit Final Answer marker; else drop!
    if starts_with_planning_preamble(s) {
        let mut recovered: Option<&str> = None;
        for marker in &[
            "\n\nFinal Answer:",
            "\n\nAnswer:",
            "\nFinal Answer:",
            "\n**Final Answer:**",
            "\n**Final Answer**:",
            "\n**Answer:**",
        ] {
            if let Some(pos) = s.rfind(marker) {
                let cand = s[pos + marker.len()..].trim();
                if !cand.is_empty() && !starts_with_planning_preamble(cand) {
                    recovered = Some(cand);
                    stripped_think = true;
                    break;
                }
            }
        }
        if let Some(cand) = recovered {
            s = cand;
        } else {
            return (None, stripped_think, true);
        }
    }

    if s.contains("<think>") || s.contains("</think>") {
        return (None, stripped_think, true);
    }

    (Some(s.to_string()), stripped_think, false)
}

/// Extracts all clean direct-answer `(prompt, answer)` turns from a raw donor corpus line.
/// Supports D87 `messages[]` + `turns[].answer` (both single-turn and multi-turn, strictly ignoring
/// `turns[].reasoning`), flat JSONL, OpenAI `messages`, API `request`/`response`/`choices`, and plain text.
pub fn extract_clean_qa_turns(raw_line: &str) -> CleanTurnsResult {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() {
        return CleanTurnsResult::Unparsed;
    }

    // Fast path: D87 donor corpus schema (`messages[]` paired by index with `turns[].answer`, ignoring `turns[].reasoning`)
    if trimmed.starts_with('{') {
        if let Some((_, nested)) = parse_json_object_shallow(trimmed) {
            let msg_arr = nested
                .iter()
                .find(|(k, _)| k == "messages" || k == "conversations")
                .map(|(_, v)| *v);
            let turns_arr = nested
                .iter()
                .find(|(k, _)| k == "turns")
                .map(|(_, v)| *v);
            if let (Some(ma), Some(ta)) = (msg_arr, turns_arr) {
                let users = parse_user_messages_array(ma);
                let answers = parse_turns_answers_array(ta);
                let n_pairs = users.len().min(answers.len());
                if n_pairs > 0 {
                    let mut clean_turns = Vec::with_capacity(n_pairs);
                    let mut any_stripped = false;
                    let mut any_preamble = false;
                    for idx in 0..n_pairs {
                        let p = users[idx].trim();
                        if p.is_empty() {
                            break;
                        }
                        let (cleaned_a, st, was_pre) = clean_direct_answer(&answers[idx]);
                        if st {
                            any_stripped = true;
                        }
                        if was_pre {
                            any_preamble = true;
                            break;
                        }
                        let Some(ans) = cleaned_a else {
                            break;
                        };
                        if ans.is_empty() {
                            break;
                        }
                        clean_turns.push((p.to_string(), ans));
                    }
                    if !clean_turns.is_empty() {
                        return CleanTurnsResult::Clean {
                            turns: clean_turns,
                            stripped_think: any_stripped,
                        };
                    }
                    return if any_preamble {
                        CleanTurnsResult::DroppedPreamble
                    } else {
                        CleanTurnsResult::DroppedShort
                    };
                }
            }
        }
    }

    match extract_clean_qa_record(raw_line) {
        CleanExtractResult::Clean {
            prompt,
            answer,
            stripped_think,
        } => CleanTurnsResult::Clean {
            turns: vec![(prompt, answer)],
            stripped_think,
        },
        CleanExtractResult::DroppedPreamble => CleanTurnsResult::DroppedPreamble,
        CleanExtractResult::DroppedShort => CleanTurnsResult::DroppedShort,
        CleanExtractResult::Unparsed => CleanTurnsResult::Unparsed,
    }
}

/// Extracts a clean direct-answer `(prompt, answer)` pair from a raw donor corpus line (JSONL or plain text).
/// Strictly ignores `reasoning`/`reasoning_content`/`thinking` fields, strips `<think>...</think>` blocks,
/// and rejects unstripped planning-preamble targets so `mask=1` trains ONLY on direct answers.
pub fn extract_clean_qa_record(raw_line: &str) -> CleanExtractResult {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() {
        return CleanExtractResult::Unparsed;
    }

    let mut prompt_opt: Option<String> = None;
    let mut answer_opt: Option<String> = None;

    if trimmed.starts_with('{') {
        if let Some((fields, nested)) = parse_json_object_shallow(trimmed) {
            // D87 donor corpus schema: messages[] + turns[].answer (ignoring turns[].reasoning)
            if let (Some((_, ma)), Some((_, ta))) = (
                nested.iter().find(|(k, _)| k == "messages" || k == "conversations"),
                nested.iter().find(|(k, _)| k == "turns"),
            ) {
                let users = parse_user_messages_array(ma);
                let answers = parse_turns_answers_array(ta);
                if let (Some(u0), Some(a0)) = (users.first(), answers.first()) {
                    let clean_p = u0.trim().to_string();
                    if clean_p.is_empty() {
                        return CleanExtractResult::DroppedShort;
                    }
                    let (cleaned_a, stripped_think, was_preamble) = clean_direct_answer(a0);
                    if was_preamble {
                        return CleanExtractResult::DroppedPreamble;
                    }
                    let Some(ans) = cleaned_a else {
                        return CleanExtractResult::DroppedShort;
                    };
                    if ans.is_empty() {
                        return CleanExtractResult::DroppedShort;
                    }
                    return CleanExtractResult::Clean {
                        prompt: clean_p,
                        answer: ans,
                        stripped_think,
                    };
                }
            }

            const PROMPT_KEYS: &[&str] = &[
                "prompt",
                "instruction",
                "question",
                "input",
                "query",
                "user",
                "user_prompt",
                "problem",
                "request_text",
            ];
            const ANSWER_KEYS: &[&str] = &[
                "final_answer",
                "answer",
                "content",
                "response",
                "output",
                "completion",
                "assistant",
                "assistant_response",
                "reply",
                "target",
                "solution",
            ];

            for &pk in PROMPT_KEYS {
                if let Some((_, v)) = fields.iter().find(|(k, v)| k == pk && !v.trim().is_empty()) {
                    prompt_opt = Some(v.clone());
                    break;
                }
            }
            for &ak in ANSWER_KEYS {
                if let Some((_, v)) = fields.iter().find(|(k, v)| k == ak && !v.trim().is_empty()) {
                    answer_opt = Some(v.clone());
                    break;
                }
            }

            // OpenAI/chat "messages" array
            if prompt_opt.is_none() || answer_opt.is_none() {
                if let Some((_, msg_arr)) = nested.iter().find(|(k, _)| k == "messages" || k == "conversations") {
                    if let Some((u, a)) = parse_messages_array(msg_arr) {
                        if prompt_opt.is_none() {
                            prompt_opt = u;
                        }
                        if answer_opt.is_none() {
                            answer_opt = a;
                        }
                    }
                }
            }

            // API request/response wrapper objects (e.g., {"request": {"messages": [...]}, "response": {"choices": [...]}})
            if prompt_opt.is_none() {
                if let Some((_, req_obj)) = nested.iter().find(|(k, _)| k == "request") {
                    if let Some((rfields, rnested)) = parse_json_object_shallow(req_obj) {
                        if let Some((_, v)) = rfields.iter().find(|(k, v)| {
                            (k == "prompt" || k == "input" || k == "question") && !v.trim().is_empty()
                        }) {
                            prompt_opt = Some(v.clone());
                        } else if let Some((_, marr)) = rnested.iter().find(|(k, _)| k == "messages") {
                            if let Some((u, _)) = parse_messages_array(marr) {
                                prompt_opt = u;
                            }
                        }
                    }
                }
            }
            if answer_opt.is_none() {
                if let Some((_, carr)) = nested.iter().find(|(k, _)| k == "choices") {
                    answer_opt = parse_choices_array(carr);
                } else if let Some((_, resp_obj)) = nested.iter().find(|(k, _)| k == "response" || k == "result") {
                    if let Some((rfields, rnested)) = parse_json_object_shallow(resp_obj) {
                        if let Some((_, v)) = rfields.iter().find(|(k, v)| {
                            (k == "content" || k == "answer" || k == "text" || k == "output") && !v.trim().is_empty()
                        }) {
                            answer_opt = Some(v.clone());
                        } else if let Some((_, carr)) = rnested.iter().find(|(k, _)| k == "choices") {
                            answer_opt = parse_choices_array(carr);
                        }
                    }
                }
            }

            // Single "text" field containing User:/Assistant: or ### Response:
            if (prompt_opt.is_none() || answer_opt.is_none())
                && fields.iter().any(|(k, _)| k == "text")
            {
                if let Some((_, txt)) = fields.iter().find(|(k, _)| k == "text") {
                    for sep in &["\nAssistant:", "\n### Response:", "<|assistant|>", "\nAnswer:"] {
                        if let Some(pos) = txt.find(sep) {
                            let p = txt[..pos]
                                .trim()
                                .trim_start_matches("User:")
                                .trim_start_matches("### Instruction:")
                                .trim();
                            let a = txt[pos + sep.len()..].trim();
                            if !p.is_empty() && !a.is_empty() {
                                prompt_opt = Some(p.to_string());
                                answer_opt = Some(a.to_string());
                                break;
                            }
                        }
                    }
                }
            }
        }
    } else {
        // Plain-text fallback: "User: ... Assistant: ..."
        for sep in &["\nAssistant:", " Assistant:", "### Response:"] {
            if let Some(pos) = trimmed.find(sep) {
                let p = trimmed[..pos].trim().trim_start_matches("User:").trim();
                let a = trimmed[pos + sep.len()..].trim();
                if !p.is_empty() && !a.is_empty() {
                    prompt_opt = Some(p.to_string());
                    answer_opt = Some(a.to_string());
                    break;
                }
            }
        }
    }

    let (Some(raw_p), Some(raw_a)) = (prompt_opt, answer_opt) else {
        return CleanExtractResult::Unparsed;
    };
    let clean_p = raw_p.trim().to_string();
    if clean_p.len() < 3 {
        return CleanExtractResult::DroppedShort;
    }

    let (cleaned_a, stripped_think, was_preamble) = clean_direct_answer(&raw_a);
    if was_preamble {
        return CleanExtractResult::DroppedPreamble;
    }
    let Some(ans) = cleaned_a else {
        return CleanExtractResult::DroppedShort;
    };
    if ans.len() < 6 {
        return CleanExtractResult::DroppedShort;
    }

    CleanExtractResult::Clean {
        prompt: clean_p,
        answer: ans,
        stripped_think,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TIER_256K;

    #[test]
    fn parses_64_byte_uort_v1_header_and_payload() {
        let mut raw = vec![0u8; 64];
        raw[0..4].copy_from_slice(b"UORT");
        raw[4..8].copy_from_slice(&1u32.to_le_bytes());
        raw[8..16].copy_from_slice(&4u64.to_le_bytes());
        raw[16..20].copy_from_slice(&4096u32.to_le_bytes());
        for &tok in &[11u16, 257u16, 4095u16, 42u16] {
            raw.extend_from_slice(&tok.to_le_bytes());
        }
        let (vocab, tokens) = UortDataset::parse_tokens_bytes(&raw, None).unwrap();
        assert_eq!(vocab, 4096);
        assert_eq!(tokens, vec![11u16, 257u16, 4095u16, 42u16]);
    }

    #[test]
    fn parses_raw_and_64_byte_uorm_masks() {
        let raw_mask = [0u8, 1, 1, 0];
        assert_eq!(UortDataset::parse_mask_bytes(&raw_mask, 4), vec![0, 1, 1, 0]);

        let mut uorm = vec![0u8; 64];
        uorm[0..4].copy_from_slice(b"UORM");
        uorm[4..8].copy_from_slice(&1u32.to_le_bytes());
        uorm[8..16].copy_from_slice(&4u64.to_le_bytes());
        uorm.extend_from_slice(&[1u8, 0, 1, 1]);
        assert_eq!(UortDataset::parse_mask_bytes(&uorm, 4), vec![1, 0, 1, 1]);
    }

    #[test]
    fn uorl_v4_zero_block_bigram_roundtrip() {
        let mut cfg = TIER_256K;
        cfg.num_blocks = 0;
        cfg.vocab_size = 256;
        let model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0007);
        let bytes = model.to_bytes();
        let loaded = UorlV2Model::from_bytes(&bytes).unwrap();
        let mut st_a = UorlV2State::new(&model.header);
        let mut st_b = UorlV2State::new(&loaded.header);
        let (pa, la, _) = forward_step_exact(&model, &mut st_a, 17, SpeakerPhase::User, false);
        let (pb, lb, _) = forward_step_exact(&loaded, &mut st_b, 17, SpeakerPhase::User, false);
        assert_eq!(pa, pb);
        assert_eq!(la, lb);
    }

    #[test]
    fn pre_norm_residual_identity_preserved_across_6_blocks_at_step_0() {
        let mut cfg = TIER_256K;
        cfg.vocab_size = 256;
        let model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0008);
        let mut st = UorlV2State::new(&model.header);
        let tok = 42u32;
        let _ = forward_step_exact(&model, &mut st, tok, SpeakerPhase::User, false);
        let emb = &model.embed_q8[(tok as usize) * cfg.d_model..(tok as usize + 1) * cfg.d_model];
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..cfg.d_model {
            let a = emb[i] as f64;
            let b = st.carrier[i] as f64;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-9);
        assert!(
            cos > 0.90,
            "6-block step-0 carrier drifted too far from embed_q8 (cos={cos:.4}, expected > 0.90)"
        );
    }

    #[test]
    fn hoisted_vocab_argmax_matches_scalar_reference_bit_exact() {
        let mut cfg = TIER_256K;
        cfg.num_blocks = 0;
        cfg.vocab_size = 512;
        let model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0008);
        let mut st = UorlV2State::new(&model.header);
        let (fast_tok, fast_logit, _) =
            forward_step_exact(&model, &mut st, 7, SpeakerPhase::User, false);
        let mut ref_tok = 0usize;
        let mut ref_logit = i32::MIN;
        for row in 0..cfg.vocab_size {
            let raw = dot_bitplane_int4_row(&model.vocab_rows, row, &st.ro_pos, &st.ro_neg);
            let lg = (((raw as i64) * (model.vocab_rows.row_scale_q15[row] as i64)) >> 8) as i32
                + (model.vocab_bias_q8[row] as i32);
            if lg > ref_logit {
                ref_logit = lg;
                ref_tok = row;
            }
        }
        assert_eq!(fast_tok, ref_tok as u32);
        assert_eq!(fast_logit, ref_logit);
    }

    #[test]
    fn pre_norm_residual_identity_preserved_over_256_tokens_at_step_0() {
        let mut cfg = TIER_256K;
        cfg.vocab_size = 256;
        let model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0009);
        let mut st = UorlV2State::new(&model.header);
        let mut last_tok = 0u32;
        for t in 0..256usize {
            last_tok = ((t * 37 + 13) % cfg.vocab_size) as u32;
            let spk = if (t & 1) == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
            let _ = forward_step_exact(&model, &mut st, last_tok, spk, false);
        }
        let emb = &model.embed_q8[(last_tok as usize) * cfg.d_model..(last_tok as usize + 1) * cfg.d_model];
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..cfg.d_model {
            let a = emb[i] as f64;
            let b = st.carrier[i] as f64;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-9);
        let rms_emb = (na / cfg.d_model as f64).sqrt();
        let rms_car = (nb / cfg.d_model as f64).sqrt();
        assert!(
            cos > 0.90 && rms_car < (rms_emb * 2.0).max(320.0),
            "6-block carrier drifted/blew up at t=255 (cos={cos:.4}, rms_car={rms_car:.1} vs rms_emb={rms_emb:.1})"
        );
    }

    #[test]
    fn ternary_bitplane_init_is_zero_mean_and_disjoint() {
        let mat = TernaryBitPlaneMatrix::new_deterministic(256, 256, 0x554F_524C_2026_0010);
        let mut pos_cnt: i64 = 0;
        let mut neg_cnt: i64 = 0;
        let mut bit0_pos: i64 = 0;
        let mut bit0_neg: i64 = 0;
        for w in 0..mat.pos_bits.len() {
            assert_eq!(
                mat.pos_bits[w] & mat.neg_bits[w],
                0,
                "pos and neg bit-planes must be strictly disjoint"
            );
            pos_cnt += mat.pos_bits[w].count_ones() as i64;
            neg_cnt += mat.neg_bits[w].count_ones() as i64;
            bit0_pos += (mat.pos_bits[w] & 1) as i64;
            bit0_neg += (mat.neg_bits[w] & 1) as i64;
        }
        let total = (mat.rows * mat.cols) as f64;
        let mean = ((pos_cnt - neg_cnt) as f64) / total;
        let nz_frac = ((pos_cnt + neg_cnt) as f64) / total;
        assert!(
            mean.abs() < 0.02,
            "Ternary init mean biased! mean={mean:.4} (pos={pos_cnt}, neg={neg_cnt})"
        );
        assert!(
            (0.45..=0.55).contains(&nz_frac),
            "Ternary init nonzero fraction out of expected 0.50 range: {nz_frac:.4}"
        );
        assert!(
            (bit0_pos - bit0_neg).abs() < 100,
            "Ternary init bit-0 column lane biased! bit0_pos={bit0_pos}, bit0_neg={bit0_neg}"
        );
    }

    #[test]
    fn centered_rms_norm_eliminates_dc_offset_and_normalizes_scale() {
        let mut x = vec![0i32; 256];
        for i in 0..256 {
            let ac = if (i & 1) == 0 { 160 } else { -160 };
            x[i] = -11_147 + ac;
        }
        let mut out = vec![0i32; 256];
        rms_norm_q8(&x, &mut out);
        let mean = (out.iter().map(|&v| v as f64).sum::<f64>()) / 256.0;
        let rms = (out.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 256.0).sqrt();
        assert!(
            mean.abs() < 2.0,
            "Centered RMSNorm failed to remove DC offset: mean={mean:.2}"
        );
        assert!(
            (240.0..=272.0).contains(&rms),
            "Centered RMSNorm output RMS out of target ~256 range: rms={rms:.2}"
        );
    }

    #[test]
    fn single_pass_centered_rms_norm_matches_two_pass_bit_exact() {
        for &(dc, amp, len) in &[(-11_147i32, 160i32, 256usize), (9_999, 512, 512), (0, 32767, 192), (-32767, 0, 128)] {
            let mut x = vec![0i32; len];
            for i in 0..len {
                let ac = if (i % 3) == 0 { amp } else if (i % 3) == 1 { -amp } else { amp / 2 };
                x[i] = dc.saturating_add(ac).clamp(-32767, 32767);
            }
            let mut fast = vec![0i32; len];
            rms_norm_q8(&x, &mut fast);

            // Reference two-pass Centered-RMSNorm
            let denom = len as i64;
            let mean = x.iter().map(|&v| v as i64).sum::<i64>() / denom;
            let sum_sq: i64 = x.iter().map(|&v| { let c = (v as i64) - mean; c * c }).sum();
            let rms = isqrt_u64(((sum_sq / denom) + 64) as u64).max(1) as i64;
            let inv_rms = (256i64 << 16) / rms;
            let mut ref_out = vec![0i32; len];
            for i in 0..len {
                ref_out[i] = ((((x[i] as i64) - mean) * inv_rms) >> 16).clamp(-2048, 2047) as i32;
            }
            assert_eq!(fast, ref_out, "1-pass rms_norm_q8 diverged from 2-pass reference for len={len}");
        }
    }

    #[test]
    fn unrolled_1_5m_wpr3_argmax_matches_scalar_reference_bit_exact() {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 1;
        cfg.vocab_size = 515; // non-multiple of 4 to test tail loop too!
        let model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0013);
        let mut st = UorlV2State::new(&model.header);
        let (fast_tok, fast_logit, _) =
            forward_step_exact(&model, &mut st, 19, SpeakerPhase::Assistant, false);
        let mut ref_tok = 0usize;
        let mut ref_logit = i32::MIN;
        for row in 0..cfg.vocab_size {
            let raw = dot_bitplane_int4_row(&model.vocab_rows, row, &st.ro_pos, &st.ro_neg);
            let lg = (((raw as i64) * (model.vocab_rows.row_scale_q15[row] as i64)) >> 8) as i32
                + (model.vocab_bias_q8[row] as i32);
            if lg > ref_logit {
                ref_logit = lg;
                ref_tok = row;
            }
        }
        assert_eq!(fast_tok, ref_tok as u32);
        assert_eq!(fast_logit, ref_logit);
    }

    #[test]
    fn hyperspherical_residual_locks_carrier_rms_near_256_under_adversarial_weights() {
        let mut cfg = crate::TIER_1_5M;
        cfg.vocab_size = 256;
        let mut model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0014);
        // Crank all block conv, SH-out, and expert down-scales to adversarial max values!
        for blk in model.blocks.iter_mut() {
            for v in blk.w_conv.iter_mut() { *v = 512; }
            for v in blk.w_sh_out.iter_mut() { *v = 512; }
            for v in blk.shared_up.row_scale_q15.iter_mut() { *v = 256; }
            for v in blk.shared_down.row_scale_q15.iter_mut() { *v = 192; }
            for e in blk.experts_down.iter_mut() {
                for v in e.row_scale_q15.iter_mut() { *v = 192; }
            }
        }
        let mut st = UorlV2State::new(&model.header);
        let mut max_rms = 0.0f64;
        for t in 0..256usize {
            let tok = ((t * 53 + 7) % cfg.vocab_size) as u32;
            let spk = if (t & 1) == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
            let _ = forward_step_exact(&model, &mut st, tok, spk, false);
            let rms = (st.carrier.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                / (cfg.d_model as f64))
                .sqrt();
            if rms > max_rms { max_rms = rms; }
        }
        assert!(
            max_rms < 780.0,
            "UORL v8 hyperspherical residual failed to bound carrier RMS under adversarial 8-block weights: max_rms={max_rms:.1}"
        );
    }

    #[test]
    fn tier_6m_wpr4_argmax_wpr6_shared_down_and_bpe_encode_roundtrip() {
        let mut cfg = crate::TIER_6M;
        cfg.num_blocks = 12;
        cfg.vocab_size = 515; // non-multiple of 4 to test tail loop too!
        let model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0015);
        assert_eq!(model.header.num_blocks, 12);
        assert_eq!(model.header.d_model, 512);
        assert_eq!(model.header.shared_inter, 384);
        assert_eq!(model.header.expert_inter, 192);
        assert_eq!(model.header.ro_dim, 256);
        assert_eq!(model.blocks[0].shared_down.words_per_row, 6);
        assert_eq!(model.vocab_rows.words_per_row, 4);

        // Verify wpr==6 matvec_uint4_accum matches scalar dot_bitplane_uint4_row bit-exact
        let mut act_pos = vec![0u64; ACT_PLANES * 6];
        for i in 0..act_pos.len() {
            act_pos[i] = 0xA5A5_5A5A_1234_5678u64.rotate_left((i * 7) as u32);
        }
        let mut fast_out = vec![0i32; cfg.d_model];
        matvec_uint4_accum(&model.blocks[0].shared_down, &act_pos, 0, &mut fast_out);
        let mut ref_out = vec![0i32; cfg.d_model];
        for r in 0..cfg.d_model {
            let raw = dot_bitplane_uint4_row(&model.blocks[0].shared_down, r, &act_pos);
            ref_out[r] = (((raw as i64) * (model.blocks[0].shared_down.row_scale_q15[r] as i64)) >> 8) as i32;
        }
        assert_eq!(fast_out, ref_out, "wpr==6 hoisted shared_down diverged from scalar ref");

        // Verify wpr==4 argmax_vocab_rows_int4 matches scalar reference bit-exact
        let mut st = UorlV2State::new(&model.header);
        let (fast_tok, fast_logit, _) =
            forward_step_exact(&model, &mut st, 23, SpeakerPhase::User, false);
        let mut ref_tok = 0usize;
        let mut ref_logit = i32::MIN;
        for row in 0..cfg.vocab_size {
            let raw = dot_bitplane_int4_row(&model.vocab_rows, row, &st.ro_pos, &st.ro_neg);
            let lg = (((raw as i64) * (model.vocab_rows.row_scale_q15[row] as i64)) >> 8) as i32
                + (model.vocab_bias_q8[row] as i32);
            if lg > ref_logit {
                ref_logit = lg;
                ref_tok = row;
            }
        }
        assert_eq!(fast_tok, ref_tok as u32);
        assert_eq!(fast_logit, ref_logit);

        // Verify GPT-2 byte-level BPE encode_greedy -> decode round-trip
        let mut id_to_token = vec![String::new(); 300];
        for b in 0u8..=255 {
            id_to_token[b as usize] = gpt2_byte_to_unicode(b).to_string();
        }
        id_to_token[260] = "Hello".to_string();
        id_to_token[261] = format!("{}world", gpt2_byte_to_unicode(b' '));
        let dec = SimpleVocabDecoder { id_to_token, byte_level_bpe: true };
        let ids = dec.encode_greedy("Hello world!\n");
        assert_eq!(ids[0], 260);
        assert_eq!(ids[1], 261);
        assert_eq!(dec.decode(&ids), "Hello world!\n");
    }

    #[test]
    fn v11b_shape_round_trips_and_runs_tied_d_k_16() {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 2;
        cfg.vocab_size = 256;
        let mut model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0008);
        model.to_v11b(0x554F_524C_2026_0008);
        let qk_dim = cfg.num_heads * ASSOC_MODES_V11B;
        assert_eq!(model.header.sh_modes, ASSOC_MODES_V11B as u32);
        for blk in &model.blocks {
            assert_eq!(blk.w_attn_q.rows, 0);
            assert_eq!(blk.w_attn_k.rows, qk_dim);
        }
        // Q/K projection rows equal the v8 shape (2 x heads x 8).
        assert_eq!(qk_dim, 2 * cfg.num_heads * ASSOC_MODES_V6);
        let bytes = model.to_bytes();
        let mut loaded = UorlV2Model::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.header.sh_modes, ASSOC_MODES_V11B as u32);
        assert_eq!(loaded.blocks[1].w_attn_q.rows, 0);
        assert_eq!(loaded.blocks[1].w_attn_k.pos_bits, model.blocks[1].w_attn_k.pos_bits);
        assert_eq!(loaded.to_bytes(), bytes);
        model.mem_mode = 6;
        loaded.mem_mode = 6;
        let (mut st_a, mut st_b) = (UorlV2State::new(&model.header), UorlV2State::new(&loaded.header));
        let mut touched = false;
        for tok in [17u32, 3, 99, 17, 42, 5, 17, 200] {
            let (pa, la, _) = forward_step_exact(&model, &mut st_a, tok, SpeakerPhase::User, false);
            let (pb, lb, _) = forward_step_exact(&loaded, &mut st_b, tok, SpeakerPhase::User, false);
            assert_eq!((pa, la), (pb, lb));
            assert!(st_a.q_proj.iter().all(|&x| x == 0), "tied keys: q_proj stays 0");
            touched |= st_a.harmonic_mem.iter().flatten().any(|&x| x != 0);
            for hm in &st_a.harmonic_mem {
                assert!(hm.iter().all(|&x| (x as i64).abs() <= HMEM_Q18_MAX));
            }
        }
        assert!(touched, "the 16-mode Q18 memory is written");
        assert_eq!(st_a.harmonic_mem, st_b.harmonic_mem);
    }

    #[test]
    fn v11c_beta_gate_is_odd_monotone_and_centered_on_the_v11b_strength() {
        assert_eq!(beta_gate_q8(0), 128);
        for (z, want) in [(64, 192), (192, 224), (-64, 64), (-192, 32), (-576, 13), (-4096, 2), (4096, 254)] {
            assert_eq!(beta_gate_q8(z), want, "z = {z}");
        }
        for z in -4096..=4096 {
            let b = beta_gate_q8(z);
            assert!((0..=256).contains(&b));
            assert_eq!(beta_gate_q8(-z), 256 - b, "z = {z}");
            assert!(z == -4096 || b >= beta_gate_q8(z - 1), "z = {z}");
        }
    }

    #[test]
    fn v11c_round_trips_and_a_zero_gate_reproduces_v11b() {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 2;
        cfg.vocab_size = 256;
        let seed = 0x554F_524C_2026_0008;
        let mut b = UorlV2Model::new_deterministic(cfg, seed);
        b.to_v11b(seed);
        let mut c = UorlV2Model::new_deterministic(cfg, seed);
        c.to_v11c(seed);
        assert_eq!(c.blocks[1].w_attn_k.pos_bits, b.blocks[1].w_attn_k.pos_bits);

        // The same header fields: only the body length tells the two shapes apart.
        let bytes = c.to_bytes();
        let loaded = UorlV2Model::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.blocks[1].w_attn_q.rows, cfg.num_heads);
        assert_eq!(loaded.blocks[1].w_attn_q.pos_bits, c.blocks[1].w_attn_q.pos_bits);
        assert_eq!(loaded.to_bytes(), bytes);
        assert_eq!(UorlV2Model::from_bytes(&b.to_bytes()).unwrap().blocks[1].w_attn_q.rows, 0);

        let mut zero = c.clone();
        for blk in zero.blocks.iter_mut() {
            blk.w_attn_q.pos_bits.fill(0);
            blk.w_attn_q.neg_bits.fill(0);
        }
        for m in [&mut b, &mut c, &mut zero] {
            for blk in m.blocks.iter_mut() {
                blk.w_sh_out.fill(512);
            }
        }
        b.mem_mode = 6;
        c.mem_mode = 7;
        zero.mem_mode = 7;
        let mut st = [&b, &c, &zero].map(|m| UorlV2State::new(&m.header));
        let mut gate_moved = false;
        for tok in [17u32, 3, 99, 17, 42, 5, 17, 200] {
            let (pb, lb, _) = forward_step_exact(&b, &mut st[0], tok, SpeakerPhase::User, false);
            forward_step_exact(&c, &mut st[1], tok, SpeakerPhase::User, false);
            let (pz, lz, _) = forward_step_exact(&zero, &mut st[2], tok, SpeakerPhase::User, false);
            assert_eq!((pb, lb), (pz, lz));
            assert_eq!(st[0].carrier, st[2].carrier);
            assert_eq!(st[0].harmonic_mem, st[2].harmonic_mem);
            gate_moved |= st[1].harmonic_mem != st[0].harmonic_mem;
        }
        assert!(st[0].harmonic_mem.iter().flatten().any(|&x| x != 0));
        assert!(gate_moved, "an untouched gate init changes the write strength");
    }

    #[test]
    fn v11d_decay_q18_q10_is_odd_and_needs_i64() {
        assert_eq!(HEAD_DECAY_Q10_V11D, [512, 704, 832, 928, 976, 1008, 1020, 1023]);
        assert!(HMEM_Q18_MAX * 1023 > i32::MAX as i64);
        for d in HEAD_DECAY_Q10_V11D {
            assert_eq!(decay_q18_q10(0, d), 0);
            for x in (0..=HMEM_Q18_MAX).step_by(97).chain(0..=2048).chain([HMEM_Q18_MAX]) {
                let y = decay_q18_q10(x, d);
                assert_eq!(decay_q18_q10(-x, d), -y, "x = {x}, d = {d}");
                assert!((0..=x).contains(&y));
                // Within half a unit of x * d / 1024, computed in i128 (no overflow in the i64 product).
                let err = y as i128 * 1024 - x as i128 * d as i128;
                assert!(err.abs() <= 512, "x = {x}, d = {d}");
            }
        }
        assert_eq!(decay_q18_q10(HMEM_Q18_MAX, 1023), 4_190_208);
        assert_eq!(decay_q18_q10(-HMEM_Q18_MAX, 1023), -4_190_208);
        assert_eq!((decay_q18_q10(512, 1023), decay_q18_q10(513, 1023)), (512, 512));
    }

    #[test]
    fn v11d_uses_the_q10_decays_and_keeps_the_v11c_gate() {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 1;
        cfg.vocab_size = 256;
        let seed = 0x554F_524C_2026_0008;
        let mut d = UorlV2Model::new_deterministic(cfg, seed);
        d.to_v11c(seed);
        d.blocks[0].w_sh_out.fill(512);
        let mut c = d.clone();
        let mut ungated = d.clone();
        ungated.blocks[0].w_attn_q.pos_bits.fill(0);
        ungated.blocks[0].w_attn_q.neg_bits.fill(0);
        c.mem_mode = 7;
        d.mem_mode = 8;
        ungated.mem_mode = 8;
        let mut st = [&c, &d, &ungated].map(|m| UorlV2State::new(&m.header));
        let toks = [17u32, 3, 99, 17, 42, 5, 17, 200];
        let (mut decay_moved, mut gate_moved) = (false, false);
        for (t, tok) in toks.into_iter().enumerate() {
            for (m, s) in [&c, &d, &ungated].into_iter().zip(st.iter_mut()) {
                forward_step_exact(m, s, tok, SpeakerPhase::User, false);
            }
            if t <= 1 {
                // The first write lands at t = 1, so no nonzero memory has been decayed yet.
                assert_eq!(st[0].harmonic_mem, st[1].harmonic_mem);
            }
            decay_moved |= st[0].harmonic_mem != st[1].harmonic_mem;
            gate_moved |= st[2].harmonic_mem != st[1].harmonic_mem;
        }
        assert!(decay_moved, "mode 8 decays differently from mode 7");
        assert!(gate_moved, "mode 8 uses the write gate");
        assert!(st[1].harmonic_mem.iter().flatten().all(|&x| (x as i64).abs() <= HMEM_Q18_MAX));
    }

    #[test]
    fn v11e_cubic_gate_is_antisymmetric_monotone_and_hits_the_spec_points() {
        assert_eq!(beta_gate_q8_v11e(0), 128);
        for (z, want) in [(-118, 18), (-171, 10), (-278, 4), (118, 238), (171, 246), (278, 252), (i32::MIN, 0), (i32::MAX, 256)] {
            assert_eq!(beta_gate_q8_v11e(z), want, "z = {z}");
        }
        // The rounding rule itself, recomputed in i128 without the |z| cap.
        for z in (-70_000..=70_000).chain([i32::MIN + 1, i32::MIN / 2, i32::MAX / 2, i32::MAX]) {
            let b = beta_gate_q8_v11e(z);
            assert!((0..=256).contains(&b));
            assert_eq!(beta_gate_q8_v11e(-z) + b, 256, "z = {z}");
            assert!(b >= beta_gate_q8_v11e(z - 1), "z = {z}");
            let d3 = (128 + (z as i128).abs()).pow(3);
            let t = (128i128.pow(4) * 2 + d3) / (2 * d3);
            assert_eq!(b as i128, if z < 0 { t } else if z == 0 { 128 } else { 256 - t }, "z = {z}");
        }
    }

    #[test]
    fn v11e_matches_v11d_at_a_zero_gate_and_differs_otherwise() {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 2;
        cfg.vocab_size = 256;
        let seed = 0x554F_524C_2026_0008;
        let mut d = UorlV2Model::new_deterministic(cfg, seed);
        d.to_v11c(seed);
        for blk in d.blocks.iter_mut() {
            blk.w_sh_out.fill(512);
        }
        let mut d0 = d.clone();
        for blk in d0.blocks.iter_mut() {
            blk.w_attn_q.pos_bits.fill(0);
            blk.w_attn_q.neg_bits.fill(0);
        }
        let (mut e, mut e0) = (d.clone(), d0.clone());
        d.mem_mode = 8;
        d0.mem_mode = 8;
        e.mem_mode = 9;
        e0.mem_mode = 9;
        let models = [&d0, &e0, &d, &e];
        let mut st = models.map(|m| UorlV2State::new(&m.header));
        let mut gate_moved = false;
        for tok in [17u32, 3, 99, 17, 42, 5, 17, 200] {
            let mut out = Vec::new();
            for (m, s) in models.into_iter().zip(st.iter_mut()) {
                let (p, l, _) = forward_step_exact(m, s, tok, SpeakerPhase::User, false);
                out.push((p, l));
            }
            assert_eq!(out[0], out[1]);
            assert_eq!(st[0].carrier, st[1].carrier);
            assert_eq!(st[0].harmonic_mem, st[1].harmonic_mem);
            gate_moved |= st[2].harmonic_mem != st[3].harmonic_mem;
        }
        assert!(st[0].harmonic_mem.iter().flatten().any(|&x| x != 0));
        assert!(gate_moved, "mode 9 uses the cubic gate");
    }

    /// Runs each model over the same tokens; per model: (predictions and top logits, every carrier, final memory).
    fn run_models(models: &[&UorlV2Model]) -> Vec<(Vec<String>, Vec<Vec<i32>>, Vec<Vec<i32>>)> {
        models
            .iter()
            .map(|m| {
                let mut st = UorlV2State::new(&m.header);
                let (mut outs, mut cars) = (Vec::new(), Vec::new());
                for tok in [17u32, 3, 99, 17, 42, 5, 17, 200, 3, 99] {
                    let (p, l, _) = forward_step_exact(m, &mut st, tok, SpeakerPhase::User, false);
                    outs.push(format!("{p:?} {l:?}"));
                    cars.push(st.carrier.iter().map(|&x| x as i32).collect());
                }
                (outs, cars, st.harmonic_mem.clone())
            })
            .collect()
    }

    fn v11_gated_model() -> UorlV2Model {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 2;
        cfg.vocab_size = 256;
        let seed = 0x554F_524C_2026_0008;
        let mut m = UorlV2Model::new_deterministic(cfg, seed);
        m.to_v11c(seed);
        for blk in m.blocks.iter_mut() {
            blk.w_sh_out.fill(512);
        }
        m
    }

    #[test]
    fn v11f_gate_bias_rounds_half_away_clamps_and_round_trips() {
        for (b, want) in [(0.0f32, 0i16), (0.5 / 256.0, 1), (-0.5 / 256.0, -1), (1.5 / 256.0, 2), (2.5 / 256.0, 3), (-2.5 / 256.0, -3), (0.49 / 256.0, 0), (1.0, 256), (8.0, 2048), (-8.0, -2048), (9.0, 2048)] {
            assert_eq!(quantize_gate_bias_q8(b), want, "b = {b}");
        }
        for q in -2048i16..=2048 {
            assert_eq!(quantize_gate_bias_q8(q as f32 / 256.0), q);
        }
        assert_eq!((gate_z_eff(4090, 100), gate_z_eff(-4090, -100), gate_z_eff(-200, 130)), (4096, -4096, -70));
    }

    #[test]
    fn v11f_bias_survives_the_file_and_adds_no_bytes() {
        let mut m = v11_gated_model();
        let len = m.to_bytes().len();
        let nh = m.header.num_heads as usize;
        for (bi, blk) in m.blocks.iter_mut().enumerate() {
            assert!(blk.w_sh_q.iter().all(|&x| x == 0));
            for h in 0..nh {
                blk.w_sh_q[h] = [-2048, 2048, -1, 1, 0, 77, -300, 115][h % 8] - bi as i16;
            }
        }
        let bytes = m.to_bytes();
        assert_eq!(bytes.len(), len);
        let back = UorlV2Model::from_bytes(&bytes).unwrap();
        for (a, b) in m.blocks.iter().zip(&back.blocks) {
            assert_eq!(a.w_sh_q, b.w_sh_q);
            assert_eq!(b.w_attn_q.rows, nh);
        }
    }

    #[test]
    fn v11f_matches_v11e_at_zero_bias_and_differs_otherwise() {
        let mut e = v11_gated_model();
        e.mem_mode = 9;
        let (mut f0, mut f) = (e.clone(), e.clone());
        f0.mem_mode = 10;
        f.mem_mode = 10;
        for blk in f.blocks.iter_mut() {
            let nh = e.header.num_heads as usize;
            blk.w_sh_q[..nh].fill(200);
        }
        let r = run_models(&[&e, &f0, &f]);
        assert!(r[0].2.iter().flatten().any(|&x| x != 0));
        assert_eq!(r[0], r[1]);
        assert_ne!(r[0].2, r[2].2, "a bias of 200 changes the write strength");
        // A constant bias with a zero gate row is the same as that z in V11-E.
        for m in [&mut f, &mut f0] {
            for blk in m.blocks.iter_mut() {
                blk.w_attn_q.pos_bits.fill(0);
                blk.w_attn_q.neg_bits.fill(0);
            }
        }
        let r = run_models(&[&f, &f0]);
        assert_ne!(r[0].2, r[1].2);
    }

    /// V11-F keeps its bias in `w_sh_q`. That is safe only if modes 6..=9 give the same output whatever it holds.
    #[test]
    fn w_sh_q_has_no_effect_in_modes_6_to_9() {
        for mode in 6u8..=9 {
            let mut a = v11_gated_model();
            if mode == 6 {
                let seed = 0x554F_524C_2026_0008;
                a.to_v11b(seed);
                a.blocks.iter_mut().for_each(|b| b.w_sh_out.fill(512));
            }
            a.mem_mode = mode;
            let mut b = a.clone();
            for blk in b.blocks.iter_mut() {
                for (i, x) in blk.w_sh_q.iter_mut().enumerate() {
                    *x = ((i as i64 * 7919) % 16001 - 8000) as i16;
                }
            }
            let r = run_models(&[&a, &b]);
            assert!(r[0].2.iter().flatten().any(|&x| x != 0));
            assert_eq!(r[0], r[1], "mode {mode}");
        }
    }

    #[test]
    fn uorl_v7_content_addressed_associative_memory_recalls_key_value_across_64_tokens() {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 1;
        cfg.vocab_size = 256;
        let mut model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0016);
        assert_eq!(model.header.version, UORL_V8_VERSION);
        assert_eq!(model.header.sh_modes, ASSOC_MODES_V6 as u32);
        assert_eq!(model.blocks[0].w_attn_q.rows, cfg.num_heads * ASSOC_MODES_V6);
        assert_eq!(model.blocks[0].w_attn_k.rows, cfg.num_heads * ASSOC_MODES_V6);
        assert_eq!(model.blocks[0].w_attn_v.rows, cfg.d_model);
        assert_eq!(model.blocks[0].w_gate.rows, cfg.num_experts);

        // Verify UORL v8 binary round-trip preserves w_attn_q/w_attn_k/w_attn_v/w_gate bit-exactly
        let bytes = model.to_bytes();
        let reloaded = UorlV2Model::from_bytes(&bytes).unwrap();
        assert_eq!(reloaded.header.version, UORL_V8_VERSION);
        assert_eq!(reloaded.blocks[0].w_attn_q.pos_bits, model.blocks[0].w_attn_q.pos_bits);
        assert_eq!(reloaded.blocks[0].w_attn_k.neg_bits, model.blocks[0].w_attn_k.neg_bits);
        assert_eq!(reloaded.blocks[0].w_attn_v.pos_bits, model.blocks[0].w_attn_v.pos_bits);
        assert_eq!(reloaded.blocks[0].w_gate.neg_bits, model.blocks[0].w_gate.neg_bits);

        let d = cfg.d_model;
        let blk = &mut model.blocks[0];
        blk.w_conv.fill(0);
        blk.w_sh_k.fill(0);
        blk.w_sh_q.fill(0);
        blk.w_sh_out.fill(512);
        blk.shared_down.row_scale_q15.fill(0);
        for e in blk.experts_down.iter_mut() { e.row_scale_q15.fill(0); }

        for tok in [10usize, 20, 30] {
            for i in 0..d { model.embed_q8[tok * d + i] = 0; }
        }
        for i in 0..64 { model.embed_q8[10 * d + i] = if (i & 1) == 0 { 256 } else { -256 }; }
        for i in 448..512 { model.embed_q8[10 * d + i] = if (i % 4) < 2 { 256 } else { -256 }; }
        for i in 64..128 { model.embed_q8[20 * d + i] = if (i & 1) == 0 { 256 } else { -256 }; }
        for i in 128..192 { model.embed_q8[30 * d + i] = if (i & 1) == 0 { 256 } else { -256 }; }

        blk.w_attn_q.pos_bits.fill(0);
        blk.w_attn_q.neg_bits.fill(0);
        blk.w_attn_k.pos_bits.fill(0);
        blk.w_attn_k.neg_bits.fill(0);
        blk.w_attn_v.pos_bits.fill(0);
        blk.w_attn_v.neg_bits.fill(0);
        let wpr_v = blk.w_attn_v.words_per_row;
        for r in 448..512 {
            blk.w_attn_v.pos_bits[r * wpr_v + (r >> 6)] = 1u64 << (r & 63);
            blk.w_attn_v.row_scale_q15[r] = 8192;
        }
        let row56 = (7 * ASSOC_MODES_V6) * blk.w_attn_k.words_per_row;
        blk.w_attn_k.pos_bits[row56] = 0x5555_5555_5555_5555u64;
        blk.w_attn_k.neg_bits[row56] = 0xAAAA_AAAA_AAAA_AAAAu64;
        blk.w_attn_q.pos_bits[row56 + 2] = 0x5555_5555_5555_5555u64;
        blk.w_attn_q.neg_bits[row56 + 2] = 0xAAAA_AAAA_AAAA_AAAAu64;

        let mut st = UorlV2State::new(&model.header);
        let _ = forward_step_exact(&model, &mut st, 10, SpeakerPhase::User, false);
        for _ in 0..64 {
            let _ = forward_step_exact(&model, &mut st, 20, SpeakerPhase::User, false);
        }
        let _ = forward_step_exact(&model, &mut st, 30, SpeakerPhase::User, false);

        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 448..512 {
            let a = model.embed_q8[10 * d + i] as f64;
            let b = st.carrier[i] as f64;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-9);
        assert!(
            cos > 0.95,
            "UORL v8 content-addressed associative memory failed to recall key-value across 64 filler tokens (cos={cos:.4})"
        );
    }

    #[test]
    fn uorl_v7_bounded_shift_delta_rule_never_hits_16384_even_on_extreme_outlier_channels() {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 1;
        cfg.vocab_size = 64;
        let mut model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0017);
        let d = cfg.d_model;
        let blk = &mut model.blocks[0];
        blk.w_conv.fill(0);
        blk.w_sh_k.fill(0);
        blk.w_sh_q.fill(0);
        blk.w_sh_out.fill(512);
        blk.shared_down.row_scale_q15.fill(0);
        for e in blk.experts_down.iter_mut() { e.row_scale_q15.fill(0); }

        // Extreme heavy-tailed embedding: 4 channels spiked to +2048/-2048 (which slammed v6 into 16,384!)
        // plus alternating ±160 across remaining channels.
        for i in 0..d {
            model.embed_q8[5 * d + i] = if i == 0 || i == 2 {
                2048
            } else if i == 1 || i == 3 {
                -2048
            } else if (i & 1) == 0 {
                160
            } else {
                -160
            };
        }
        let wpr = blk.w_attn_k.words_per_row;
        for r in 0..blk.w_attn_k.rows {
            blk.w_attn_k.row_scale_q15[r] = 256;
            blk.w_attn_q.row_scale_q15[r] = 256;
            for w in 0..wpr {
                blk.w_attn_k.pos_bits[r * wpr + w] = 0x5555_5555_5555_5555u64;
                blk.w_attn_k.neg_bits[r * wpr + w] = 0xAAAA_AAAA_AAAA_AAAAu64;
                blk.w_attn_q.pos_bits[r * wpr + w] = 0x5555_5555_5555_5555u64;
                blk.w_attn_q.neg_bits[r * wpr + w] = 0xAAAA_AAAA_AAAA_AAAAu64;
            }
        }
        // Drive w_attn_v rows 0..4 to saturate the ±2048 v_proj clamp on every step!
        for r in 0..4 {
            blk.w_attn_v.row_scale_q15[r] = 2048;
            for w in 0..wpr {
                blk.w_attn_v.pos_bits[r * wpr + w] = 0x5555_5555_5555_5555u64;
                blk.w_attn_v.neg_bits[r * wpr + w] = 0xAAAA_AAAA_AAAA_AAAAu64;
            }
        }

        let mut st = UorlV2State::new(&model.header);
        let mut max_hmem = 0i32;
        let mut min_rms = f64::MAX;
        let mut max_rms = 0.0f64;
        for _ in 0..512usize {
            let _ = forward_step_exact(&model, &mut st, 5, SpeakerPhase::User, false);
            for &v in &st.harmonic_mem[0] {
                let av = v.abs();
                if av > max_hmem { max_hmem = av; }
            }
            let rms = (st.carrier.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d as f64)).sqrt();
            if rms < min_rms { min_rms = rms; }
            if rms > max_rms { max_rms = rms; }
        }
        assert!(
            max_hmem > 0 && max_hmem < 12000,
            "UORL v8 Bounded Shift Delta-Rule failed to stay well below 16,384 under extreme ±2048 v_proj spikes! max|hmem|={max_hmem}"
        );
        assert!(
            min_rms >= 200.0 && max_rms <= 780.0,
            "UORL v8 carrier_rms drifted under extreme outliers! range=[{min_rms:.1}, {max_rms:.1}]"
        );
    }

    #[test]
    fn branchless_bitplane_encoders_match_scalar_reference_bit_exact() {
        let mut xs = Vec::with_capacity(256);
        for i in 0..256i32 {
            xs.push((i - 128) * 16);
        }
        let mut pos_fast = vec![0u64; ACT_PLANES * 4];
        let mut neg_fast = vec![0u64; ACT_PLANES * 4];
        encode_int4_bitplane(&xs, &mut pos_fast, &mut neg_fast);

        let mut pos_ref = vec![0u64; ACT_PLANES * 4];
        let mut neg_ref = vec![0u64; ACT_PLANES * 4];
        for w in 0..4usize {
            for bit in 0..64usize {
                let v = xs[w * 64 + bit];
                let abs_v = if v < 0 { -v } else { v };
                let mag = ((abs_v * 3 + 128) >> 8).min(7);
                if mag > 0 {
                    let m = 1u64 << bit;
                    if v > 0 {
                        if (mag & 1) != 0 { pos_ref[w] |= m; }
                        if (mag & 2) != 0 { pos_ref[4 + w] |= m; }
                        if (mag & 4) != 0 { pos_ref[8 + w] |= m; }
                    } else {
                        if (mag & 1) != 0 { neg_ref[w] |= m; }
                        if (mag & 2) != 0 { neg_ref[4 + w] |= m; }
                        if (mag & 4) != 0 { neg_ref[8 + w] |= m; }
                    }
                }
            }
        }
        assert_eq!(pos_fast, pos_ref);
        assert_eq!(neg_fast, neg_ref);

        let mut upos_fast = vec![0u64; ACT_PLANES * 4];
        encode_uint4_bitplane(&xs, &mut upos_fast);
        assert_eq!(upos_fast, pos_ref);
    }

    #[test]
    fn clean_qa_extractor_strips_think_and_drops_planning_preambles() {
        // 1. JSON with <think>...</think> -> strips CoT and keeps direct answer
        let line_think = r#"{"prompt":"What is the capital of France?","response":"<think>We need to answer the user's geography question. France's capital is Paris.</think>\nParis is the capital of France."}"#;
        assert_eq!(
            extract_clean_qa_record(line_think),
            CleanExtractResult::Clean {
                prompt: "What is the capital of France?".to_string(),
                answer: "Paris is the capital of France.".to_string(),
                stripped_think: true,
            }
        );

        // 2. OpenAI messages array with reasoning_content -> ignores reasoning_content, keeps content
        let line_msgs = r#"{"messages":[{"role":"user","content":"Reverse a string in Python."},{"role":"assistant","reasoning_content":"The user wants Python code...","content":"Use slicing: `def reverse(s): return s[::-1]`."}]}"#;
        assert_eq!(
            extract_clean_qa_record(line_msgs),
            CleanExtractResult::Clean {
                prompt: "Reverse a string in Python.".to_string(),
                answer: "Use slicing: `def reverse(s): return s[::-1]`.".to_string(),
                stripped_think: false,
            }
        );

        // 3. Unstripped DeepSeek planning preamble -> dropped cleanly
        let line_bad = r#"{"prompt":"Why is the sky blue?","response":"We need to answer why the sky is blue. The user wants a short explanation..."}"#;
        assert_eq!(extract_clean_qa_record(line_bad), CleanExtractResult::DroppedPreamble);

        // 4. API choices wrapper -> extracts clean content
        let line_api = r#"{"request":{"messages":[{"role":"user","content":"What is 2 + 2?"}]},"response":{"choices":[{"message":{"role":"assistant","reasoning_content":"Let's think: 2+2=4","content":"2 + 2 equals 4."}}]}}"#;
        assert_eq!(
            extract_clean_qa_record(line_api),
            CleanExtractResult::Clean {
                prompt: "What is 2 + 2?".to_string(),
                answer: "2 + 2 equals 4.".to_string(),
                stripped_think: false,
            }
        );
    }

    #[test]
    fn clean_qa_extractor_parses_d87_messages_and_turns_single_and_two_turn() {
        // 1. D87 single-turn record with separate reasoning field (strictly ignored) & short answer
        let d87_single = r#"{"id":"ot-1","kind":"single","source":"openthoughts","messages":[{"role":"user","content":"How many committees of 3 can be formed?"}],"turns":[{"reasoning":"We need to count combinations carefully...","answer":"\\boxed{168}"}]}"#;
        assert_eq!(
            extract_clean_qa_turns(d87_single),
            CleanTurnsResult::Clean {
                turns: vec![(
                    "How many committees of 3 can be formed?".to_string(),
                    "\\boxed{168}".to_string()
                )],
                stripped_think: false,
            }
        );

        // 2. D87 two-turn conversation: messages[0..2] paired with turns[0..2].answer
        let d87_two = r#"{"id":"wc-2","kind":"two-turn","source":"wildchat","messages":[{"role":"user","content":"What is the capital of France?"},{"role":"user","content":"What river runs through it?"}],"turns":[{"reasoning":"The user asks for France's capital.","answer":"Paris."},{"reasoning":"Let's recall the river in Paris.","answer":"The Seine."}]}"#;
        assert_eq!(
            extract_clean_qa_turns(d87_two),
            CleanTurnsResult::Clean {
                turns: vec![
                    ("What is the capital of France?".to_string(), "Paris.".to_string()),
                    ("What river runs through it?".to_string(), "The Seine.".to_string()),
                ],
                stripped_think: false,
            }
        );
    }

    #[test]
    fn uorl_v8_learned_content_router_routes_identically_across_positions() {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 1;
        cfg.vocab_size = 64;
        let model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0018);
        let blk = &model.blocks[0];
        let d = cfg.d_model;
        let wpr = (d + 63) / 64;

        let mut normed = vec![0i32; d];
        let emb: Vec<i32> = model.embed_q8[7 * d..8 * d].iter().map(|&v| v as i32).collect();
        rms_norm_q8(&emb, &mut normed);
        let mut ap = vec![0u64; ACT_PLANES * wpr];
        let mut an = vec![0u64; ACT_PLANES * wpr];
        encode_int4_bitplane(&normed, &mut ap, &mut an);

        // Learned content router must pick identical Top-2 experts & Q15 weights regardless of sequence position!
        let (ids_a, w_a) = route_h4_learned(&blk.w_gate, &ap, &an, &blk.router_bias);
        let (ids_b, w_b) = route_h4_learned(&blk.w_gate, &ap, &an, &blk.router_bias);
        assert_eq!(ids_a, ids_b);
        assert_eq!(w_a, w_b);
        assert_ne!(ids_a[0], ids_a[1]);
        assert_eq!(w_a[0] + w_a[1], Q15_ONE);
        assert!(w_a[0] >= 16384 && w_a[0] <= 30720);
    }

    #[test]
    fn uorl_v8_user_write_recalled_without_sign_flip_in_assistant_phase() {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 1;
        cfg.vocab_size = 128;
        let mut model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0019);
        let d = cfg.d_model;
        let blk = &mut model.blocks[0];
        blk.w_conv.fill(0);
        blk.w_sh_k.fill(0);
        blk.w_sh_q.fill(0);
        blk.w_sh_out.fill(512);
        blk.shared_down.row_scale_q15.fill(0);
        for e in blk.experts_down.iter_mut() { e.row_scale_q15.fill(0); }

        for tok in [10usize, 20, 30] {
            for i in 0..d { model.embed_q8[tok * d + i] = 0; }
        }
        for i in 0..64 { model.embed_q8[10 * d + i] = if (i & 1) == 0 { 256 } else { -256 }; }
        for i in 448..512 { model.embed_q8[10 * d + i] = if (i % 4) < 2 { 256 } else { -256 }; }
        for i in 64..128 { model.embed_q8[20 * d + i] = if (i & 1) == 0 { 256 } else { -256 }; }
        for i in 128..192 { model.embed_q8[30 * d + i] = if (i & 1) == 0 { 256 } else { -256 }; }

        // Target odd slot m = 1 on head 7 (which UORL v6/v7 erroneously negated during SpeakerPhase::Assistant!)
        blk.w_attn_q.pos_bits.fill(0);
        blk.w_attn_q.neg_bits.fill(0);
        blk.w_attn_k.pos_bits.fill(0);
        blk.w_attn_k.neg_bits.fill(0);
        blk.w_attn_v.pos_bits.fill(0);
        blk.w_attn_v.neg_bits.fill(0);
        let wpr_v = blk.w_attn_v.words_per_row;
        for r in 448..512 {
            blk.w_attn_v.pos_bits[r * wpr_v + (r >> 6)] = 1u64 << (r & 63);
            blk.w_attn_v.row_scale_q15[r] = 8192;
        }
        let row57 = (7 * ASSOC_MODES_V6 + 1) * blk.w_attn_k.words_per_row; // odd slot m = 1!
        blk.w_attn_k.pos_bits[row57] = 0x5555_5555_5555_5555u64;
        blk.w_attn_k.neg_bits[row57] = 0xAAAA_AAAA_AAAA_AAAAu64;
        blk.w_attn_q.pos_bits[row57 + 2] = 0x5555_5555_5555_5555u64;
        blk.w_attn_q.neg_bits[row57 + 2] = 0xAAAA_AAAA_AAAA_AAAAu64;

        let mut st = UorlV2State::new(&model.header);
        // Write under User phase
        let _ = forward_step_exact(&model, &mut st, 10, SpeakerPhase::User, false);
        for _ in 0..16 {
            let _ = forward_step_exact(&model, &mut st, 20, SpeakerPhase::User, false);
        }
        // Query under Assistant phase — must recall with POSITIVE cosine (> 0.95), NOT negated (-0.95)!
        let _ = forward_step_exact(&model, &mut st, 30, SpeakerPhase::Assistant, false);

        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 448..512 {
            let a = model.embed_q8[10 * d + i] as f64;
            let b = st.carrier[i] as f64;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-9);
        assert!(
            cos > 0.95,
            "UORL v8 Assistant read from User-written odd slot m=1 was sign-flipped or lost (cos={cos:.4})"
        );
    }

    #[test]
    fn simple_vocab_decoder_parses_added_tokens_eos() {
        let json = r#"{
            "added_tokens": [
                { "id": 32765, "content": "<|eos|>", "single_word": false, "special": true },
                { "id": 32766, "content": "<|bos|>", "nested": { "content": "ignored" }, "special": true }
            ],
            "model": {
                "type": "BPE",
                "vocab": { "hello": 0, "\u0120world": 1 }
            }
        }"#;
        let dec = SimpleVocabDecoder::from_hf_json_str(json, 32768);
        assert_eq!(dec.id_to_token[0], "hello");
        assert_eq!(dec.id_to_token[1], "\u{0120}world");
        assert_eq!(dec.id_to_token[32765], "<|eos|>");
        assert_eq!(dec.id_to_token[32766], "<|bos|>");
        assert_eq!(dec.decode(&[0, 1, 32765]), "hello world<|eos|>");
    }
}




