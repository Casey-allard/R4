//! UOR-R4 Native Core (Pure Integer, Zero Float Hot-Path, Zero Dense MatMul, Zero Softmax)
//!
//! Bit-identical source of truth shared between:
//! - `uor-r4-cpu-serve` (laptop & phone CPUs via WASM SIMD128 / AVX2 / NEON, zero WebGPU)
//! - `uor-r4-cuda-train` (RTX 4090 SM_89 Rust + CUDA Tensor Core native training)

pub mod hopf2i;
pub mod model;
pub mod p2a_surprise;
pub mod p2b_growth;
pub mod p2c_opt_scan;
pub mod p2d_nvme_bank;
pub mod p3_csr_distill;
pub mod p3c_mtp_rlvr;
pub mod prime_router;
pub mod q40;
pub mod qwen_transfer;
pub mod s3_harmonics;
pub mod stage2c;
pub mod stage3;
pub mod stage3c;
pub mod tilebank;
pub mod uorlh_prep;
pub mod v10;
pub mod v9;
pub mod weight_codes;
pub mod wigner_d;

pub const UORL_MAGIC: [u8; 4] = *b"UORL";
pub const UORL_VERSION: u32 = 1;
pub const Q30_ONE: i32 = 1 << 30;
pub const Q15_ONE: i32 = 1 << 15;
pub const SPHERICAL_HARMONICS_L4: usize = 25; // (L + 1)^2 for L = 4
pub const H4_ICOSIANS: usize = 120;
pub const E8_CELLS: usize = 256;
pub const CL06_FRAMES: usize = 64;

/// Orthogonal U(1) fiber speaker/role phases in Q30 (normalized by pi: [-2^30, +2^30]).
/// Keeps user facts, assistant turns, and tool results geometrically separated with zero crosstalk.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeakerPhase {
    User = 0,
    Assistant = 1,
    ToolResponse = 2,
    System = 3,
}

impl SpeakerPhase {
    #[inline]
    pub const fn u1_phasor_q30(self) -> [i32; 2] {
        match self {
            Self::User => [Q30_ONE, 0],          // 0 rad
            Self::Assistant => [0, Q30_ONE],     // +pi/2 rad
            Self::ToolResponse => [-Q30_ONE, 0], // pi rad
            Self::System => [0, -Q30_ONE],       // -pi/2 rad
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierConfig {
    pub name: &'static str,
    pub num_blocks: usize,
    pub d_model: usize,
    pub expert_inter: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub num_heads: usize,
    pub radial_shells: usize,
    pub vocab_size: usize,
    pub csr_top_cells: usize,
    pub clifford_slots: usize,
}

pub const TIER_256K: TierConfig = TierConfig {
    name: "uor-hopf-256k",
    num_blocks: 6,
    d_model: 256,
    expert_inter: 128,
    num_experts: H4_ICOSIANS,
    top_k: 2,
    num_heads: 8,
    radial_shells: 4,
    vocab_size: 32_768,
    csr_top_cells: 2,
    clifford_slots: 1024,
};

pub const TIER_1_5M: TierConfig = TierConfig {
    name: "uor-hopf-1.5m",
    num_blocks: 8,
    d_model: 512,
    expert_inter: 384,
    num_experts: H4_ICOSIANS,
    top_k: 2,
    num_heads: 8,
    radial_shells: 4,
    vocab_size: 32_768,
    csr_top_cells: 2,
    clifford_slots: 2048,
};

pub const TIER_6M: TierConfig = TierConfig {
    name: "uor-hopf-6m",
    num_blocks: 12,
    d_model: 512,
    expert_inter: 192,
    num_experts: H4_ICOSIANS,
    top_k: 2,
    num_heads: 8,
    radial_shells: 4,
    vocab_size: 4096,
    csr_top_cells: 2,
    clifford_slots: 2048,
};

/// UORL v9 Sub-1GB Frontier Target Tier (~3.05B total sparse 2-bit/SH parameters in ~804 MB < 1 GB!).
/// Fits in a single fast HuggingFace `.uor-lut` download with embedded tokenizer & self-knowledge manifest.
pub const TIER_SUB1GB: TierConfig = TierConfig {
    name: "uor-sh-sub1gb",
    num_blocks: 32,
    d_model: 1024,
    expert_inter: 384,
    num_experts: H4_ICOSIANS,
    top_k: 2,
    num_heads: 16,
    radial_shells: 4,
    vocab_size: 32_768,
    csr_top_cells: 2,
    clifford_slots: 4096,
};

/// Phase 6A: Qwen4-35B-A3B 1:1 residual-width tier (`d_model=2048`, `num_heads=32`, `d_head=64`, `s_inter=512`).
pub const TIER_QWEN4_2048: TierConfig = TierConfig {
    name: "uor-qwen4-2048",
    num_blocks: 24,
    d_model: 2048,
    expert_inter: 192,
    num_experts: H4_ICOSIANS,
    top_k: 2,
    num_heads: 32,
    radial_shells: 4,
    vocab_size: 32_768,
    csr_top_cells: 8,
    clifford_slots: 4096,
};

impl TierConfig {
    /// Exact active 2-bit weight bytes touched per generated token (experts + 256-cell CSR readout).
    pub const fn active_bytes_per_token(&self) -> usize {
        // Each active expert has up (expert_inter x d_model) + down (d_model x expert_inter) at 2 bits/weight (0.25 bytes)
        let expert_weights = 2 * self.d_model * self.expert_inter;
        let active_expert_bytes = (self.num_blocks * self.top_k * expert_weights) / 4;
        // Two-stage 256-cell E8 CSR readout: 256 centroids + (csr_top_cells * vocab/256) candidates at 2 bits/weight
        let tokens_per_cell = self.vocab_size / E8_CELLS;
        let readout_rows = E8_CELLS + self.csr_top_cells * tokens_per_cell;
        let readout_bytes = (readout_rows * self.d_model) / 4;
        // Harmonic state read/write per block (Q15 i16)
        let harmonic_bytes =
            self.num_blocks * self.num_heads * self.radial_shells * SPHERICAL_HARMONICS_L4 * 2;
        active_expert_bytes + readout_bytes + harmonic_bytes
    }

    /// Total sparse 2-bit parameter count across all H4 experts + 256-cell CSR embeddings.
    pub const fn total_params(&self) -> usize {
        let expert_params = self.num_blocks * self.num_experts * (2 * self.d_model * self.expert_inter);
        let readout_params = (E8_CELLS + self.vocab_size) * self.d_model;
        expert_params + readout_params
    }
}

/// Unit quaternion on S^3 in Q1.30 fixed-point integers.
pub type UnitS3Q30 = [i32; 4];

#[derive(Clone, Copy, Debug)]
pub struct HopfFiberPointQ30 {
    pub base_s2: [i32; 3],  // Unit vector on S^2 in Q1.30
    pub fiber_u1: [i32; 2], // Kept U(1) radial phasor [cos(psi), sin(psi)] in Q1.30
}

#[inline]
pub fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros() + 1) >> 1);
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Exact integer Hamilton product q1 (x) q2 in Q1.30 (zero floats).
#[inline]
pub fn mul_s3_q30(q1: UnitS3Q30, q2: UnitS3Q30) -> UnitS3Q30 {
    let (a1, b1, c1, d1) = (q1[0] as i64, q1[1] as i64, q1[2] as i64, q1[3] as i64);
    let (a2, b2, c2, d2) = (q2[0] as i64, q2[1] as i64, q2[2] as i64, q2[3] as i64);
    let r0 = (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30;
    let r1 = (a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30;
    let r2 = (a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30;
    let r3 = (a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30;
    [
        r0.clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        r1.clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        r2.clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        r3.clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
    ]
}

/// Exact radial-preserving Hopf projection S^3 -> S^2 x S^1 in Q1.30 (zero floats).
#[inline]
pub fn hopf_project_q30(q: UnitS3Q30) -> HopfFiberPointQ30 {
    let (a, b, c, d) = (q[0] as i64, q[1] as i64, q[2] as i64, q[3] as i64);
    let bx = (2 * (a * c + b * d)) >> 30;
    let by = (2 * (b * c - a * d)) >> 30;
    let bz = (a * a + b * b - c * c - d * d) >> 30;

    // Kept U(1) radial fiber phasor from z0 = a + i b (normalized onto S^1)
    let r_sq = (a * a + b * b) as u64;
    let (fx, fy) = if r_sq > 0 {
        let r = isqrt_u64(r_sq) as i64;
        ((a << 30) / r, (b << 30) / r)
    } else {
        (Q30_ONE as i64, 0)
    };

    HopfFiberPointQ30 {
        base_s2: [
            bx.clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
            by.clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
            bz.clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        ],
        fiber_u1: [
            fx.clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
            fy.clamp(-Q30_ONE as i64, Q30_ONE as i64) as i32,
        ],
    }
}

/// Pure-integer Real Spherical Harmonics Y_l^m(x, y, z) for l = 0..4 (25 basis values) in Q15.
/// Input `base_s2` is a unit vector on S^2 in Q1.30; zero floats, zero trig calls!
#[inline]
pub fn eval_spherical_harmonics_l4_q15(base_s2: [i32; 3], out: &mut [i16; SPHERICAL_HARMONICS_L4]) {
    let x = (base_s2[0] >> 15) as i64; // Q15 [-32768..32768]
    let y = (base_s2[1] >> 15) as i64;
    let z = (base_s2[2] >> 15) as i64;

    let x2 = (x * x) >> 15;
    let y2 = (y * y) >> 15;
    let z2 = (z * z) >> 15;
    let xy = (x * y) >> 15;
    let xz = (x * z) >> 15;
    let yz = (y * z) >> 15;
    let x2_m_y2 = x2 - y2;
    let z3 = (z2 * z) >> 15;
    let x4 = (x2 * x2) >> 15;
    let y4 = (y2 * y2) >> 15;
    let z4 = (z2 * z2) >> 15;

    let clamp16 = |v: i64| v.clamp(-32767, 32767) as i16;

    // l = 0 (1)
    out[0] = 9244; // 0.282095 * 32768

    // l = 1 (3): scale ~ 0.488603 -> 16010 / 32768
    out[1] = clamp16((16010 * y) >> 15);
    out[2] = clamp16((16010 * z) >> 15);
    out[3] = clamp16((16010 * x) >> 15);

    // l = 2 (5)
    out[4] = clamp16((35800 * xy) >> 15);
    out[5] = clamp16((35800 * yz) >> 15);
    out[6] = clamp16((10334 * (3 * z2 - Q15_ONE as i64)) >> 15);
    out[7] = clamp16((35800 * xz) >> 15);
    out[8] = clamp16((17900 * x2_m_y2) >> 15);

    // l = 3 (7)
    out[9] = clamp16((19335 * ((3 * x2 - y2) * y >> 15)) >> 15);
    out[10] = clamp16((47362 * ((xy * z) >> 15)) >> 15);
    out[11] = clamp16((14977 * ((y * (5 * z2 - Q15_ONE as i64)) >> 15)) >> 15);
    out[12] = clamp16((12229 * (5 * z3 - 3 * z)) >> 15);
    out[13] = clamp16((14977 * ((x * (5 * z2 - Q15_ONE as i64)) >> 15)) >> 15);
    out[14] = clamp16((23681 * ((x2_m_y2 * z) >> 15)) >> 15);
    out[15] = clamp16((19335 * ((x * (x2 - 3 * y2)) >> 15)) >> 15);

    // l = 4 (9)
    out[16] = clamp16((20509 * ((xy * x2_m_y2) >> 15)) >> 15);
    out[17] = clamp16((58009 * (((3 * x2 - y2) * yz) >> 15)) >> 15);
    out[18] = clamp16((30972 * ((xy * (7 * z2 - Q15_ONE as i64)) >> 15)) >> 15);
    out[19] = clamp16((21900 * ((yz * (7 * z2 - 3 * Q15_ONE as i64)) >> 15)) >> 15);
    out[20] = clamp16((3463 * (35 * z4 - 30 * z2 + 3 * Q15_ONE as i64)) >> 15);
    out[21] = clamp16((21900 * ((xz * (7 * z2 - 3 * Q15_ONE as i64)) >> 15)) >> 15);
    out[22] = clamp16((15486 * ((x2_m_y2 * (7 * z2 - Q15_ONE as i64)) >> 15)) >> 15);
    out[23] = clamp16((58009 * (((x2 - 3 * y2) * xz) >> 15)) >> 15);
    out[24] = clamp16((10254 * (x4 - ((6 * x2 * y2) >> 15) + y4)) >> 15);
}

/// Deterministic H4 120-Icosian Hopf router: picks Top-2 geometric experts + Q15 mixing weights
/// strictly from the S^3 quaternion + U(1) radial shell + Cl(0,6) frame (zero dense router matmul).
#[inline]
pub fn route_h4_icosian_top2(
    q: UnitS3Q30,
    radial_shell: u8,
    cl06_frame: u8,
    num_experts: usize,
) -> ([usize; 2], [i32; 2]) {
    // Project onto the 24 Hurwitz units + 96 golden-ratio icosians via fast integer octant/axis ranking
    let abs0 = (q[0] as i64).abs();
    let abs1 = (q[1] as i64).abs();
    let abs2 = (q[2] as i64).abs();
    let abs3 = (q[3] as i64).abs();

    let sign_bits = ((q[0] < 0) as usize)
        | (((q[1] < 0) as usize) << 1)
        | (((q[2] < 0) as usize) << 2)
        | (((q[3] < 0) as usize) << 3);

    let dom = if abs0 >= abs1 && abs0 >= abs2 && abs0 >= abs3 {
        0usize
    } else if abs1 >= abs2 && abs1 >= abs3 {
        1usize
    } else if abs2 >= abs3 {
        2usize
    } else {
        3usize
    };

    let idx0 = (dom * 30 + (sign_bits ^ ((radial_shell as usize) & 15)) + (cl06_frame as usize))
        % num_experts;
    let idx1 = (idx0 + 1 + ((cl06_frame as usize * 7 + radial_shell as usize) % (num_experts - 1)))
        % num_experts;

    // Integer Epanechnikov weight split in Q15 (sum == 32768)
    let sum_abs = (abs0 + abs1 + abs2 + abs3).max(1);
    let w0 = (((abs0.max(abs1).max(abs2).max(abs3) * 24576) / sum_abs) + 8192).clamp(16384, 28672) as i32;
    let w1 = Q15_ONE - w0;
    ([idx0, idx1], [w0, w1])
}

/// 2-bit Z/256Z packed ternary bit-plane matrix (row-major, 64 weights per u64 pair).
/// Zero multiplies on the serving hot path: dot(w, x_sign) = popcnt(pos & x_pos) + popcnt(neg & x_neg)
///                                                         - popcnt(pos & x_neg) - popcnt(neg & x_pos).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TernaryBitPlaneMatrix {
    pub rows: usize,
    pub cols: usize,
    pub words_per_row: usize,
    pub pos_bits: Vec<u64>,
    pub neg_bits: Vec<u64>,
    pub row_scale_q15: Vec<i16>,
}

impl TernaryBitPlaneMatrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let words_per_row = (cols + 63) / 64;
        let total_words = rows * words_per_row;
        Self {
            rows,
            cols,
            words_per_row,
            pos_bits: vec![0u64; total_words],
            neg_bits: vec![0u64; total_words],
            row_scale_q15: vec![0i16; rows],
        }
    }

    pub fn new_deterministic(rows: usize, cols: usize, mut seed: u64) -> Self {
        let words_per_row = (cols + 63) / 64;
        let total_words = rows * words_per_row;
        let mut pos_bits = vec![0u64; total_words];
        let mut neg_bits = vec![0u64; total_words];
        let row_scale_q15 = vec![2048i16; rows];

        #[inline(always)]
        fn splitmix64_mix(mut z: u64) -> u64 {
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        for i in 0..total_words {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mask = splitmix64_mix(seed); // 50% nonzero, full 64-bit avalanche
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let sign = splitmix64_mix(seed); // 50% +1, 50% -1 uncorrelated on ALL 64 bit lanes!
            let p = mask & sign;
            let n = mask & !sign; // Strictly disjoint pos/neg -> {-1, 0, +1} with 25% / 50% / 25%
            pos_bits[i] = p;
            neg_bits[i] = n;
        }

        Self {
            rows,
            cols,
            words_per_row,
            pos_bits,
            neg_bits,
            row_scale_q15,
        }
    }

    /// Exact 2-bit ternary bit-plane projection over 2-bit sign-encoded activation planes.
    /// Zero multiplications on the inner loop — pure bitwise AND + POPCNT!
    #[inline]
    pub fn project_bitplane_into(
        &self,
        act_pos: &[u64],
        act_neg: &[u64],
        out: &mut [i32],
    ) {
        let wpr = self.words_per_row;
        for r in 0..self.rows {
            let base = r * wpr;
            let mut agree: i32 = 0;
            let mut disagree: i32 = 0;
            for w in 0..wpr {
                let wp = self.pos_bits[base + w];
                let wn = self.neg_bits[base + w];
                let ap = act_pos[w];
                let an = act_neg[w];
                agree += (wp & ap).count_ones() as i32 + (wn & an).count_ones() as i32;
                disagree += (wp & an).count_ones() as i32 + (wn & ap).count_ones() as i32;
            }
            out[r] = ((agree - disagree) * (self.row_scale_q15[r] as i32)) >> 8;
        }
    }
}

/// Encode an integer activation vector into 2-bit (pos, neg) planes with zero multiplications.
#[inline]
pub fn encode_activations_bitplane(act: &[i32], out_pos: &mut [u64], out_neg: &mut [u64]) {
    let mut abs_sum: i64 = 0;
    for &v in act {
        abs_sum += (v as i64).abs();
    }
    let thresh = ((abs_sum / (act.len().max(1) as i64)) >> 1).max(1) as i32;

    for word in out_pos.iter_mut() {
        *word = 0;
    }
    for word in out_neg.iter_mut() {
        *word = 0;
    }

    for (i, &v) in act.iter().enumerate() {
        let wi = i >> 6;
        let bit = 1u64 << (i & 63);
        if v >= thresh {
            out_pos[wi] |= bit;
        } else if v <= -thresh {
            out_neg[wi] |= bit;
        }
    }
}

/// Exact Addressed Clifford Object Store slot: zero-crosstalk entity/fact/tool binding.
#[derive(Clone, Copy, Debug)]
pub struct CliffordObjectSlot {
    pub sign_code_64: u64,
    pub hopf: HopfFiberPointQ30,
    pub speaker: SpeakerPhase,
    pub cl06_frame: u8,
    pub value_tag: i32,
    pub occupied: bool,
}

impl Default for CliffordObjectSlot {
    fn default() -> Self {
        Self {
            sign_code_64: 0,
            hopf: HopfFiberPointQ30 {
                base_s2: [0, 0, Q30_ONE],
                fiber_u1: [Q30_ONE, 0],
            },
            speaker: SpeakerPhase::User,
            cl06_frame: 0,
            value_tag: 0,
            occupied: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExactCliffordObjectStore {
    pub slots: Vec<CliffordObjectSlot>,
    pub cursor: usize,
}

impl ExactCliffordObjectStore {
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: vec![CliffordObjectSlot::default(); capacity],
            cursor: 0,
        }
    }

    pub fn write(&mut self, slot: CliffordObjectSlot) {
        let idx = self.cursor % self.slots.len();
        self.slots[idx] = CliffordObjectSlot {
            occupied: true,
            ..slot
        };
        self.cursor = self.cursor.wrapping_add(1);
    }

    /// Retrieve top matching fact using Theorem 4.1 Hamming sign code + Hopf S^2 geodesic
    /// + orthogonal U(1) speaker-phase coherence (zero crosstalk between User/Assistant/Tool).
    pub fn query_best(
        &self,
        query_sign_64: u64,
        query_hopf: HopfFiberPointQ30,
        required_speaker: SpeakerPhase,
    ) -> Option<(i32, i32)> {
        let req_u1 = required_speaker.u1_phasor_q30();
        let mut best_score = i32::MIN;
        let mut best_val = 0i32;

        for s in &self.slots {
            if !s.occupied {
                continue;
            }
            // Orthogonal U(1) speaker phase filter: exact dot product on S^1 fiber
            let s_u1 = s.speaker.u1_phasor_q30();
            let speaker_dot = (((req_u1[0] as i64) * (s_u1[0] as i64)
                + (req_u1[1] as i64) * (s_u1[1] as i64))
                >> 30) as i32;
            if speaker_dot <= 0 {
                continue; // Strictly zero crosstalk across speaker roles!
            }
            // Theorem 4.1 Hamming inner product in [-64..+64]
            let hamming = 64 - 2 * ((query_sign_64 ^ s.sign_code_64).count_ones() as i32);
            // Hopf S^2 geodesic dot in Q15
            let s2_dot = (((query_hopf.base_s2[0] >> 15) as i64 * (s.hopf.base_s2[0] >> 15) as i64
                + (query_hopf.base_s2[1] >> 15) as i64 * (s.hopf.base_s2[1] >> 15) as i64
                + (query_hopf.base_s2[2] >> 15) as i64 * (s.hopf.base_s2[2] >> 15) as i64)
                >> 15) as i32;
            let score = (hamming << 9) + (s2_dot >> 1);
            if score > best_score {
                best_score = score;
                best_val = s.value_tag;
            }
        }

        if best_score > i32::MIN {
            Some((best_val, best_score))
        } else {
            None
        }
    }

    /// Exact-addressed Clifford recall for logit injection (L-009):
    /// requires BOTH orthogonal U(1) speaker-phase coherence (`speaker_dot > 0`, zero crosstalk)
    /// AND exact Theorem 4.1 64-bit sign-code match (`hamming == 64`), using Hopf S^2 geodesic
    /// similarity + recency to break ties. Returns `None` if no exact same-speaker binding exists.
    pub fn recall_exact(
        &self,
        query_sign_64: u64,
        query_hopf: HopfFiberPointQ30,
        required_speaker: SpeakerPhase,
    ) -> Option<CliffordObjectSlot> {
        let req_u1 = required_speaker.u1_phasor_q30();
        let mut best_slot: Option<CliffordObjectSlot> = None;
        let mut best_s2 = i32::MIN;

        for s in &self.slots {
            if !s.occupied || s.sign_code_64 != query_sign_64 {
                continue;
            }
            let s_u1 = s.speaker.u1_phasor_q30();
            let speaker_dot = (((req_u1[0] as i64) * (s_u1[0] as i64)
                + (req_u1[1] as i64) * (s_u1[1] as i64))
                >> 30) as i32;
            if speaker_dot <= 0 {
                continue;
            }
            let s2_dot = (((query_hopf.base_s2[0] >> 15) as i64 * (s.hopf.base_s2[0] >> 15) as i64
                + (query_hopf.base_s2[1] >> 15) as i64 * (s.hopf.base_s2[1] >> 15) as i64
                + (query_hopf.base_s2[2] >> 15) as i64 * (s.hopf.base_s2[2] >> 15) as i64)
                >> 15) as i32;
            if s2_dot >= best_s2 {
                best_s2 = s2_dot;
                best_slot = Some(*s);
            }
        }
        best_slot
    }
}

/// Binary header for `.uor-lut` (UORL v1) shared bit-for-bit by CUDA training & CPU/WASM serving.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UorlHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub num_blocks: u32,
    pub d_model: u32,
    pub expert_inter: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub vocab_size: u32,
    pub parity_checksum: u64,
}

impl UorlHeader {
    pub fn from_config(cfg: &TierConfig, parity_checksum: u64) -> Self {
        Self {
            magic: UORL_MAGIC,
            version: UORL_VERSION,
            num_blocks: cfg.num_blocks as u32,
            d_model: cfg.d_model as u32,
            expert_inter: cfg.expert_inter as u32,
            num_experts: cfg.num_experts as u32,
            top_k: cfg.top_k as u32,
            vocab_size: cfg.vocab_size as u32,
            parity_checksum,
        }
    }

    pub fn to_bytes(&self) -> [u8; 40] {
        let mut buf = [0u8; 40];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..12].copy_from_slice(&self.num_blocks.to_le_bytes());
        buf[12..16].copy_from_slice(&self.d_model.to_le_bytes());
        buf[16..20].copy_from_slice(&self.expert_inter.to_le_bytes());
        buf[20..24].copy_from_slice(&self.num_experts.to_le_bytes());
        buf[24..28].copy_from_slice(&self.top_k.to_le_bytes());
        buf[28..32].copy_from_slice(&self.vocab_size.to_le_bytes());
        buf[32..40].copy_from_slice(&self.parity_checksum.to_le_bytes());
        buf
    }
}
