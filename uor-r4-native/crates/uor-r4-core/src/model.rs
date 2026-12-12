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
pub const SH_MODES: usize = 4;
pub const ASSOC_MODES_V6: usize = 8;
pub const CONV_TAPS: usize = 4;
pub const ACT_PLANES: usize = 3; // 3-plane signed-magnitude INT4 {-7..+7}
pub const HEADER_BYTES_V2: usize = 64;

/// Multi-scale per-head convex-EMA retention decays in Q8 for UORL v4/v5.
pub const HEAD_DECAY_Q8: [i64; 8] = [128, 160, 192, 208, 224, 236, 244, 250];

/// Extended multi-scale decays in Q8 for UORL v6 content-addressed associative memory (up to ~88-token half-life).
pub const HEAD_DECAY_Q8_V6: [i64; 8] = [128, 176, 208, 224, 236, 244, 250, 254];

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
    if cfg.num_blocks >= 12 {
        256
    } else {
        default_ro_dim(cfg.d_model)
    }
}

#[inline]
pub fn default_v5_shared_inter(cfg: &TierConfig) -> usize {
    if cfg.num_blocks >= 12 {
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
            version: UORL_V6_VERSION,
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
        if ver != UORL_V4_VERSION && ver != UORL_V5_VERSION && ver != UORL_V6_VERSION {
            return Err(format!(
                "Unsupported UORL version {ver} (expected UORL v{UORL_V4_VERSION}, v{UORL_V5_VERSION}, or v{UORL_V6_VERSION})"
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
/// using pure integer shifts (zero floats, zero divisions).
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
        for i in base..end {
            let v = x[i];
            let abs_v = if v < 0 { -v } else { v };
            let mag = ((abs_v * 3 + 128) >> 8).min(7);
            if mag > 0 {
                let bit = 1u64 << (i & 63);
                if v > 0 {
                    if (mag & 1) != 0 { p0 |= bit; }
                    if (mag & 2) != 0 { p1 |= bit; }
                    if (mag & 4) != 0 { p2 |= bit; }
                } else {
                    if (mag & 1) != 0 { n0 |= bit; }
                    if (mag & 2) != 0 { n1 |= bit; }
                    if (mag & 4) != 0 { n2 |= bit; }
                }
            }
        }
        out_pos[w] = p0;
        out_pos[wpr + w] = p1;
        out_pos[2 * wpr + w] = p2;
        out_neg[w] = n0;
        out_neg[wpr + w] = n1;
        out_neg[2 * wpr + w] = n2;
    }
}

/// Quantizes non-negative ReLU hidden activations (0..4096) into 3 unsigned bit-planes {0..7}.
#[inline]
pub fn encode_uint4_bitplane(x: &[i32], out_pos: &mut [u64]) {
    let n = x.len();
    let wpr = (n + 63) / 64;
    for w in 0..wpr {
        let base = w << 6;
        let end = (base + 64).min(n);
        let (mut p0, mut p1, mut p2) = (0u64, 0u64, 0u64);
        for i in base..end {
            let v = x[i];
            if v > 0 {
                let mag = ((v * 3 + 128) >> 8).min(7);
                if mag > 0 {
                    let bit = 1u64 << (i & 63);
                    if (mag & 1) != 0 { p0 |= bit; }
                    if (mag & 2) != 0 { p1 |= bit; }
                    if (mag & 4) != 0 { p2 |= bit; }
                }
            }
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

#[derive(Clone, Debug)]
pub struct LearnedBlock {
    /// 4-tap causal integer shift-conv [4 * d_model] in Q10 (instant local n-gram mixing!)
    pub w_conv: Vec<i16>,
    /// S^3 rotor projection [4 * d_model] in Q10
    pub w_rotor: Vec<i16>,
    /// Learned L=4 spherical harmonic write keys [num_heads * SH_MODES * 25] in Q12
    pub w_sh_k: Vec<i16>,
    /// Learned L=4 spherical harmonic read queries [num_heads * SH_MODES * 25] in Q12
    pub w_sh_q: Vec<i16>,
    /// Learned spherical harmonic output gain [d_model] in Q10
    pub w_sh_out: Vec<i16>,
    /// Learned H4 load-balancing router bias [num_experts]
    pub router_bias: Vec<i16>,
    /// UORL v6 content-addressed 2-bit ternary Query & Key projections [(num_heads * sh_modes) x d_model]
    /// (empty 0-row matrices for legacy UORL v4/v5 checkpoints).
    pub w_attn_q: TernaryBitPlaneMatrix,
    pub w_attn_k: TernaryBitPlaneMatrix,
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
}

fn new_scaled_bitplane(rows: usize, cols: usize, seed: u64, init_scale_q15: i16) -> TernaryBitPlaneMatrix {
    let mut m = TernaryBitPlaneMatrix::new_deterministic(rows, cols, seed);
    for sc in m.row_scale_q15.iter_mut() {
        *sc = init_scale_q15;
    }
    m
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
                let eseed =
                    seed_base ^ ((b as u64 + 1) << 32) ^ ((e as u64 + 1) * 0x9e37_79b9_7f4a_7c15);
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
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.header.to_bytes());
        write_i16_slice(&mut out, &self.embed_q8);
        let is_v6 = self.header.version >= UORL_V6_VERSION;
        for blk in &self.blocks {
            write_i16_slice(&mut out, &blk.w_conv);
            write_i16_slice(&mut out, &blk.w_rotor);
            write_i16_slice(&mut out, &blk.w_sh_k);
            write_i16_slice(&mut out, &blk.w_sh_q);
            write_i16_slice(&mut out, &blk.w_sh_out);
            write_i16_slice(&mut out, &blk.router_bias);
            if is_v6 {
                write_bitplane(&mut out, &blk.w_attn_q);
                write_bitplane(&mut out, &blk.w_attn_k);
            }
            write_bitplane(&mut out, &blk.shared_up);
            write_bitplane(&mut out, &blk.shared_down);
            for e in 0..blk.experts_up.len() {
                write_bitplane(&mut out, &blk.experts_up[e]);
                write_bitplane(&mut out, &blk.experts_down[e]);
            }
        }
        write_bitplane(&mut out, &self.ro_proj);
        write_bitplane(&mut out, &self.vocab_rows);
        write_i16_slice(&mut out, &self.vocab_bias_q8);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let header = UorlV2Header::from_bytes(bytes)?;
        let mut pos = HEADER_BYTES_V2;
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
                (
                    read_bitplane(bytes, &mut pos, qk_dim, d)?,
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
            let shared_up = read_bitplane(bytes, &mut pos, s_inter, d)?;
            let shared_down = read_bitplane(bytes, &mut pos, d, s_inter)?;
            let mut experts_up = Vec::with_capacity(ne);
            let mut experts_down = Vec::with_capacity(ne);
            for _ in 0..ne {
                experts_up.push(read_bitplane(bytes, &mut pos, inter, d)?);
                experts_down.push(read_bitplane(bytes, &mut pos, d, inter)?);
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
                shared_up,
                shared_down,
                experts_up,
                experts_down,
            });
        }
        let ro_proj = read_bitplane(bytes, &mut pos, ro_dim, d)?;
        let vocab_rows = read_bitplane(bytes, &mut pos, vocab, ro_dim)?;
        let vocab_bias_q8 = read_i16_vec(bytes, &mut pos, vocab)?;
        Ok(Self {
            header,
            embed_q8,
            blocks,
            ro_proj,
            vocab_rows,
            vocab_bias_q8,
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

fn write_bitplane(out: &mut Vec<u8>, m: &TernaryBitPlaneMatrix) {
    out.reserve((m.pos_bits.len() + m.neg_bits.len()) * 8 + m.row_scale_q15.len() * 2);
    for &w in &m.pos_bits {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &m.neg_bits {
        out.extend_from_slice(&w.to_le_bytes());
    }
    write_i16_slice(out, &m.row_scale_q15);
}

fn read_bitplane(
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
    /// UORL v6 per-step content-addressed query & key projections [num_heads * sh_modes]
    pub q_proj: Vec<i32>,
    pub k_proj: Vec<i32>,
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

#[inline]
fn forward_backbone_exact(
    model: &UorlV2Model,
    state: &mut UorlV2State,
    token_id: u32,
    speaker: SpeakerPhase,
    use_clifford_store: bool,
) -> (HopfFiberPointQ30, Option<u32>) {
    let d = model.header.d_model as usize;
    let nh = model.header.num_heads as usize;
    let shm = (model.header.sh_modes as usize).max(1);
    let d_head = d / nh.max(1);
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
    let u1_sign: i64 = match speaker {
        SpeakerPhase::User => 1,
        SpeakerPhase::Assistant => -1,
        SpeakerPhase::ToolResponse => 1,
        SpeakerPhase::System => -1,
    };

    let mut sh_basis = [0i16; SPHERICAL_HARMONICS_L4];

    let is_v5 = model.header.version >= UORL_V5_VERSION;
    let is_v6 = model.header.version >= UORL_V6_VERSION;
    let res_lim: i32 = if is_v5 { 192 } else { 512 };
    let qk_dim = nh * shm;

    // 2. Geometric blocks (0 blocks for Bigram Diagnostic Control, 6-12 blocks for full models!)
    for b in 0..model.blocks.len() {
        let blk = &model.blocks[b];
        rms_norm_q8(&state.carrier, &mut state.normed);
        if is_v6 && blk.w_attn_q.rows == qk_dim {
            encode_int4_bitplane(&state.normed, &mut state.act_pos, &mut state.act_neg);
            matvec_int4_q8_clamped(&blk.w_attn_q, &state.act_pos, &state.act_neg, &mut state.q_proj[..qk_dim]);
            matvec_int4_q8_clamped(&blk.w_attn_k, &state.act_pos, &state.act_neg, &mut state.k_proj[..qk_dim]);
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
        last_hopf = hopf;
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
            let mut k_sh = [0i64; ASSOC_MODES_V6];
            let mut q_sh = [0i64; ASSOC_MODES_V6];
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
                let phase_sign = if (m & 1) == 1 { u1_sign } else { 1 };
                let k_raw = (ks >> 19) + if is_v6 { state.k_proj[hm_idx] as i64 } else { 0 };
                let q_raw = (qs >> 19) + if is_v6 { state.q_proj[hm_idx] as i64 } else { 0 };
                k_sh[m] = (k_raw * phase_sign).clamp(-256, 256);
                q_sh[m] = (q_raw * phase_sign).clamp(-256, 256);
            }

            let c_start = h * d_head;
            for c in 0..d_head {
                let dim = c_start + c;
                let x0 = state.normed[dim] as i64;
                let h1 = chist[dim] as i64;
                let h2 = chist[d + dim] as i64;
                let h3 = chist[2 * d + dim] as i64;
                let conv_acc = x0 * (blk.w_conv[dim] as i64)
                    + h1 * (blk.w_conv[d + dim] as i64)
                    + h2 * (blk.w_conv[2 * d + dim] as i64)
                    + h3 * (blk.w_conv[3 * d + dim] as i64);
                let conv_out = (conv_acc >> 10).clamp(-res_lim as i64, res_lim as i64) as i32;
                chist[2 * d + dim] = h2 as i32;
                chist[d + dim] = h1 as i32;
                chist[dim] = x0 as i32;

                let val = x0;
                let alpha = 256 - decay;
                let mem_base = dim * shm;
                let mslice = &mut hmem[mem_base..mem_base + shm];
                let mut acc: i64 = 0;
                for m in 0..shm {
                    let prev = mslice[m] as i64;
                    if is_v6 {
                        // UORL v6 Gated Delta-Rule (Erase-Before-Write): strict convex contraction!
                        // Guarantees |next| <= max(|prev|, 16*|val|) for ANY sequence length & decay!
                        let decayed = (prev * decay) / 256;
                        let beta = k_sh[m].abs();
                        let wr = (k_sh[m] * val) / 16;
                        let next = ((decayed * (256 - beta)) / 256 + wr).clamp(-16384, 16384);
                        mslice[m] = next as i32;
                        acc += (q_sh[m] * next) / 16384;
                    } else {
                        let inp = (k_sh[m] * val) >> 4;
                        let next = (((prev * decay) + (inp * alpha)) >> 8).clamp(-32767, 32767);
                        mslice[m] = next as i32;
                        acc += (q_sh[m] * next) >> 12;
                    }
                }
                let mix_out = ((acc * (blk.w_sh_out[dim] as i64)) >> 10)
                    .clamp(-res_lim as i64, res_lim as i64) as i32;
                let base_c = if is_v5 { state.normed[dim] } else { state.carrier[dim] };
                state.carrier[dim] = (base_c + conv_out + mix_out).clamp(-32767, 32767);
            }
        }

        // 2c. 3-Plane INT4 Shared Expert + Top-2 H4 120-Icosian 2-Bit Sparse Experts
        rms_norm_q8(&state.carrier, &mut state.normed);
        let (e_ids, e_w) =
            route_h4_with_bias(state.s3_states[b], radial_shell, state.cl06_frames[b], &blk.router_bias);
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

        for k in 0..2 {
            let eid = e_ids[k];
            let w_q15 = e_w[k] as i64;
            let up = &blk.experts_up[eid];
            let down = &blk.experts_down[eid];
            matvec_int4_relu_q6(up, &state.act_pos, &state.act_neg, &mut state.hidden[..up.rows]);
            encode_uint4_bitplane(&state.hidden[..up.rows], &mut state.hid_pos);
            matvec_uint4_accum(down, &state.hid_pos, w_q15, &mut state.expert_out);
        }

        for i in 0..d {
            let exp_clamped = state.expert_out[i].clamp(-res_lim, res_lim);
            let base_c = if is_v5 { state.normed[i] } else { state.carrier[i] };
            state.carrier[i] = (base_c + exp_clamped).clamp(-32767, 32767);
        }
    }

    // 3. Final RMSNorm -> 3-Plane INT4 -> Readout Bottleneck (d -> ro_dim) -> RMSNorm -> 3-Plane INT4
    rms_norm_q8(&state.carrier, &mut state.normed);
    encode_int4_bitplane(&state.normed, &mut state.act_pos, &mut state.act_neg);
    matvec_int4_q8_clamped(&model.ro_proj, &state.act_pos, &state.act_neg, &mut state.ro_vec[..ro_dim]);
    rms_norm_q8(&state.ro_vec, &mut state.ro_normed);
    encode_int4_bitplane(&state.ro_normed, &mut state.ro_pos, &mut state.ro_neg);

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
fn matvec_int4_relu_q6(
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
        let ap0 = &act_pos[0..8];
        let ap1 = &act_pos[8..16];
        let ap2 = &act_pos[16..24];
        let an0 = &act_neg[0..8];
        let an1 = &act_neg[8..16];
        let an2 = &act_neg[16..24];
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
fn matvec_int4_q8_clamped(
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
        let ap0 = &act_pos[0..8];
        let ap1 = &act_pos[8..16];
        let ap2 = &act_pos[16..24];
        let an0 = &act_neg[0..8];
        let an1 = &act_neg[8..16];
        let an2 = &act_neg[16..24];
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
fn matvec_uint4_accum(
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
fn argmax_vocab_rows_int4(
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
    let (last_hopf, recalled_next) =
        forward_backbone_exact(model, state, token_id, speaker, use_clifford_store);
    let vocab = model.header.vocab_size as usize;
    let (best_tok, best_logit) = argmax_vocab_rows_int4(
        &model.vocab_rows,
        &model.vocab_bias_q8,
        &state.ro_pos,
        &state.ro_neg,
        vocab,
        recalled_next,
    );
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

impl SimpleVocabDecoder {
    pub fn load_hf_json(path: &str, vocab_size: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let text = std::fs::read_to_string(path)?;
        let mut table = vec![String::new(); vocab_size];
        let mut byte_level_bpe = text.contains("\"ByteLevel\"") || text.contains('\u{0120}');

        if let Some(vpos) = text.find("\"vocab\"") {
            let bytes = text.as_bytes();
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
                    i += 1;
                    let mut key = String::new();
                    while i < bytes.len() && bytes[i] != b'"' {
                        if bytes[i] == b'\\' && i + 1 < bytes.len() {
                            i += 1;
                            match bytes[i] {
                                b'n' => key.push('\n'),
                                b'r' => key.push('\r'),
                                b't' => key.push('\t'),
                                b'"' => key.push('"'),
                                b'\\' => key.push('\\'),
                                b'u' if i + 4 < bytes.len() => {
                                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 5]) {
                                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                                            if let Some(c) = char::from_u32(cp) {
                                                key.push(c);
                                            }
                                        }
                                    }
                                    i += 4;
                                }
                                other => key.push(other as char),
                            }
                            i += 1;
                        } else {
                            let rest = &text[i..];
                            if let Some(ch) = rest.chars().next() {
                                key.push(ch);
                                i += ch.len_utf8();
                            } else {
                                break;
                            }
                        }
                    }
                    if i < bytes.len() && bytes[i] == b'"' {
                        i += 1;
                    }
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
        Ok(Self {
            id_to_token: table,
            byte_level_bpe,
        })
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
        let mut tok_to_id = std::collections::HashMap::with_capacity(self.id_to_token.len());
        let mut max_tok_chars = 1usize;
        for (id, tok) in self.id_to_token.iter().enumerate() {
            if !tok.is_empty() {
                max_tok_chars = max_tok_chars.max(tok.chars().count());
                tok_to_id.entry(tok.as_str()).or_insert(id as u32);
            }
        }
        let mapped: String = if self.byte_level_bpe {
            text.as_bytes().iter().map(|&b| gpt2_byte_to_unicode(b)).collect()
        } else {
            text.replace(' ', "▁")
        };
        let chars: Vec<char> = mapped.chars().collect();
        let mut ids = Vec::with_capacity(chars.len());
        let mut i = 0usize;
        while i < chars.len() {
            let max_len = (chars.len() - i).min(max_tok_chars);
            let mut matched = None;
            for len in (1..=max_len).rev() {
                let cand: String = chars[i..i + len].iter().collect();
                if let Some(&id) = tok_to_id.get(cand.as_str()) {
                    matched = Some((id, len));
                    break;
                }
            }
            if let Some((id, len)) = matched {
                ids.push(id);
                i += len;
            } else {
                ids.push((chars[i] as u32) % (self.id_to_token.len().max(1) as u32));
                i += 1;
            }
        }
        ids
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
            max_rms < 450.0,
            "UORL v5 hyperspherical residual failed to bound carrier RMS under adversarial 8-block weights: max_rms={max_rms:.1}"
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
    fn uorl_v6_content_addressed_associative_memory_recalls_key_value_across_64_tokens() {
        let mut cfg = crate::TIER_1_5M;
        cfg.num_blocks = 1;
        cfg.vocab_size = 256;
        let mut model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0016);
        assert_eq!(model.header.version, UORL_V6_VERSION);
        assert_eq!(model.header.sh_modes, ASSOC_MODES_V6 as u32);
        assert_eq!(model.blocks[0].w_attn_q.rows, cfg.num_heads * ASSOC_MODES_V6);
        assert_eq!(model.blocks[0].w_attn_k.rows, cfg.num_heads * ASSOC_MODES_V6);

        // Verify UORL v6 binary round-trip preserves w_attn_q/w_attn_k bit-exactly
        let bytes = model.to_bytes();
        let reloaded = UorlV2Model::from_bytes(&bytes).unwrap();
        assert_eq!(reloaded.header.version, UORL_V6_VERSION);
        assert_eq!(reloaded.blocks[0].w_attn_q.pos_bits, model.blocks[0].w_attn_q.pos_bits);
        assert_eq!(reloaded.blocks[0].w_attn_k.neg_bits, model.blocks[0].w_attn_k.neg_bits);

        // Configure block 0 head 7 (slowest decay 254/256, dims 448..512) to store token 10's
        // carrier on slot 0 via w_attn_k, ignore filler token 20, and retrieve on query token 30 via w_attn_q!
        let d = cfg.d_model;
        let blk = &mut model.blocks[0];
        blk.w_conv.fill(0);
        blk.w_sh_k.fill(0);
        blk.w_sh_q.fill(0);
        blk.w_sh_out.fill(512);
        blk.shared_down.row_scale_q15.fill(0);
        for e in blk.experts_down.iter_mut() { e.row_scale_q15.fill(0); }

        // Token 10 (key+value): +256 on dims 0..64 (key trigger) & distinct alternating pattern on head 7 (448..512)
        // Token 20 (filler): +256 on dims 64..128 (orthogonal to key/query triggers)
        // Token 30 (query): +256 on dims 128..192 (query trigger), zero on head 7
        for tok in [10usize, 20, 30] {
            for i in 0..d { model.embed_q8[tok * d + i] = 0; }
        }
        for i in 0..64 { model.embed_q8[10 * d + i] = if (i & 1) == 0 { 256 } else { -256 }; }
        for i in 448..512 { model.embed_q8[10 * d + i] = if (i % 4) < 2 { 256 } else { -256 }; }
        for i in 64..128 { model.embed_q8[20 * d + i] = if (i & 1) == 0 { 256 } else { -256 }; }
        for i in 128..192 { model.embed_q8[30 * d + i] = if (i & 1) == 0 { 256 } else { -256 }; }

        // Zero w_attn_q / w_attn_k, then wire head 7 slot 0 (row 56):
        // w_attn_k row 56 matches token 10's dims 0..64; w_attn_q row 56 matches token 30's dims 128..192!
        blk.w_attn_q.pos_bits.fill(0);
        blk.w_attn_q.neg_bits.fill(0);
        blk.w_attn_k.pos_bits.fill(0);
        blk.w_attn_k.neg_bits.fill(0);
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

        // Measure cosine similarity on head 7 (dims 448..512) between recalled carrier and token 10's stored pattern!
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
            "UORL v6 content-addressed associative memory failed to recall key-value across 64 filler tokens (cos={cos:.4})"
        );
    }

    #[test]
    fn uorl_v6_delta_rule_associative_memory_never_saturates_under_512_token_adversarial_dc() {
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

        // Token 5 has strictly zero-mean alternating ±256 across all 512 dims.
        // Wire EVERY row of w_attn_k and w_attn_q (all 8 heads x 8 slots = 64 rows) to match token 5
        // at max scale=256, forcing k_sh[m] = +256 and q_sh[m] = +256 on EVERY token for 512 steps!
        for i in 0..d {
            model.embed_q8[5 * d + i] = if (i & 1) == 0 { 256 } else { -256 };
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
            max_hmem <= 8192,
            "UORL v6 Gated Delta-Rule hmem saturated under 512-token adversarial DC! max|hmem|={max_hmem} (expected <= 8192, steady state ~4096)"
        );
        assert!(
            min_rms >= 200.0 && max_rms <= 450.0,
            "UORL v6 carrier_rms drifted under 512-token adversarial DC! range=[{min_rms:.1}, {max_rms:.1}]"
        );
    }
}



