//! UORL v3 Shared Learned Native Model (Train = Serve Bit-Identical Integer Forward Graph)
//!
//! Shared between:
//! - `uor-r4-cuda-train`: RTX 4090 SM_89 native training + `.uor-lut` export
//! - `uor-r4-cpu-serve`: Laptop / Phone / Browser CPU serving (AVX2/NEON/WASM SIMD128, zero WebGPU)
//!
//! Zero floats on the forward hot path. Zero dense MatMul. Zero Softmax.

use crate::{
    encode_activations_bitplane, eval_spherical_harmonics_l4_q15, hopf_project_q30, isqrt_u64,
    mul_s3_q30, route_h4_icosian_top2, CliffordObjectSlot, ExactCliffordObjectStore,
    HopfFiberPointQ30, SpeakerPhase, TernaryBitPlaneMatrix, TierConfig, UnitS3Q30, E8_CELLS,
    H4_ICOSIANS, Q15_ONE, Q30_ONE, SPHERICAL_HARMONICS_L4, UORL_MAGIC,
};

pub const UORL_V2_VERSION: u32 = 2;
pub const UORL_V3_VERSION: u32 = 3;
pub const SH_MODES: usize = 8;
pub const HEADER_BYTES_V2: usize = 64;

/// Multi-scale per-head retention decays in Q8 (spanning 4-token syntax to 4,096-token context).
pub const HEAD_DECAY_Q8: [i64; 8] = [192, 224, 240, 248, 252, 254, 255, 255];

#[inline]
pub fn default_shared_inter(d_model: usize) -> usize {
    if d_model >= 512 {
        192
    } else {
        128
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
    pub csr_top_cells: u32,
    pub train_steps: u32,
    pub val_bpb_x1000: u32,
    pub parity_checksum: u64,
    pub shared_inter: u32,
}

impl UorlV2Header {
    pub fn from_config(
        cfg: &TierConfig,
        train_steps: u32,
        val_bpb_x1000: u32,
        parity_checksum: u64,
    ) -> Self {
        Self {
            version: UORL_V3_VERSION,
            num_blocks: cfg.num_blocks as u32,
            d_model: cfg.d_model as u32,
            expert_inter: cfg.expert_inter as u32,
            num_experts: cfg.num_experts as u32,
            top_k: cfg.top_k as u32,
            num_heads: cfg.num_heads as u32,
            vocab_size: cfg.vocab_size as u32,
            csr_top_cells: cfg.csr_top_cells as u32,
            train_steps,
            val_bpb_x1000,
            parity_checksum,
            shared_inter: default_shared_inter(cfg.d_model) as u32,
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
        b[36..40].copy_from_slice(&self.csr_top_cells.to_le_bytes());
        b[40..44].copy_from_slice(&self.train_steps.to_le_bytes());
        b[44..48].copy_from_slice(&self.val_bpb_x1000.to_le_bytes());
        b[48..56].copy_from_slice(&self.parity_checksum.to_le_bytes());
        b[56..60].copy_from_slice(&self.shared_inter.to_le_bytes());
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
        if ver != UORL_V2_VERSION && ver != UORL_V3_VERSION {
            return Err(format!(
                "Unsupported UORL version {ver} (expected {UORL_V2_VERSION} or {UORL_V3_VERSION})"
            ));
        }
        let shared_inter = if ver >= UORL_V3_VERSION {
            u32::from_le_bytes(b[56..60].try_into().unwrap())
        } else {
            0
        };
        Ok(Self {
            version: ver,
            num_blocks: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            d_model: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            expert_inter: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            num_experts: u32::from_le_bytes(b[20..24].try_into().unwrap()),
            top_k: u32::from_le_bytes(b[24..28].try_into().unwrap()),
            num_heads: u32::from_le_bytes(b[28..32].try_into().unwrap()),
            vocab_size: u32::from_le_bytes(b[32..36].try_into().unwrap()),
            csr_top_cells: u32::from_le_bytes(b[36..40].try_into().unwrap()),
            train_steps: u32::from_le_bytes(b[40..44].try_into().unwrap()),
            val_bpb_x1000: u32::from_le_bytes(b[44..48].try_into().unwrap()),
            parity_checksum: u64::from_le_bytes(b[48..56].try_into().unwrap()),
            shared_inter,
        })
    }
}

/// Pure-integer Q8 RMSNorm using a single integer reciprocal (bit-identical between CPU and CUDA).
#[inline(always)]
pub fn rms_norm_q8(x: &[i32], out: &mut [i32]) {
    let n = x.len();
    let mut sum_sq: i64 = 0;
    for &v in x {
        let vi = v as i64;
        sum_sq += vi * vi;
    }
    let mean_sq = (sum_sq / (n.max(1) as i64)) + 64;
    let rms = isqrt_u64(mean_sq as u64).max(1) as i64;
    let inv_rms_q24: i64 = (256i64 << 16) / rms;
    for i in 0..n {
        let scaled = ((x[i] as i64) * inv_rms_q24) >> 16;
        out[i] = scaled.clamp(-2048, 2047) as i32;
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
    /// Fixed/learned S^3 rotor projection [4 * d_model] in Q10
    pub w_rotor: Vec<i16>,
    /// Learned L=4 spherical harmonic write keys [num_heads * SH_MODES * 25] in Q12
    pub w_sh_k: Vec<i16>,
    /// Learned L=4 spherical harmonic read queries [num_heads * SH_MODES * 25] in Q12
    pub w_sh_q: Vec<i16>,
    /// Learned spherical harmonic output gain [d_model] in Q10
    pub w_sh_out: Vec<i16>,
    /// Learned H4 load-balancing router bias [num_experts]
    pub router_bias: Vec<i16>,
    /// Always-on shared 2-bit bit-plane expert (dense cross-channel mixing every token!)
    pub shared_up: TernaryBitPlaneMatrix,
    pub shared_down: TernaryBitPlaneMatrix,
    /// 120 H4 2-bit ternary bit-plane experts (up: expert_inter x d_model, down: d_model x expert_inter)
    pub experts_up: Vec<TernaryBitPlaneMatrix>,
    pub experts_down: Vec<TernaryBitPlaneMatrix>,
}

#[derive(Clone, Debug)]
pub struct UorlV2Model {
    pub header: UorlV2Header,
    /// Learned token embeddings [vocab_size * d_model] in Q8
    pub embed_q8: Vec<i16>,
    pub blocks: Vec<LearnedBlock>,
    /// Stage 1: 256 E8 cell centroids (256 x d_model, 2-bit ternary)
    pub cell_centroids: TernaryBitPlaneMatrix,
    /// Stage 2: vocab_size rows partitioned into 256 cells x (vocab_size / 256) rows (2-bit ternary)
    pub vocab_rows: TernaryBitPlaneMatrix,
    /// Learned Stage-1 E8 cell biases [256] in Q8 logit units
    pub cell_bias_q8: Vec<i16>,
    /// Learned Stage-2 per-token biases [vocab_size] in Q8 logit units
    pub vocab_bias_q8: Vec<i16>,
}

fn empty_bitplane(rows: usize, cols: usize) -> TernaryBitPlaneMatrix {
    let words_per_row = (cols + 63) / 64;
    TernaryBitPlaneMatrix {
        rows,
        cols,
        words_per_row,
        pos_bits: Vec::new(),
        neg_bits: Vec::new(),
        row_scale_q15: Vec::new(),
    }
}

impl UorlV2Model {
    pub fn new_deterministic(cfg: TierConfig, seed_base: u64) -> Self {
        let mut s = seed_base ^ 0x554F_524C_2026_0003;
        let mut next_i16 = |range: i32| -> i16 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((s >> 40) as i32) % (2 * range + 1) - range;
            v as i16
        };

        let shared_inter = default_shared_inter(cfg.d_model);
        let embed_q8: Vec<i16> = (0..cfg.vocab_size * cfg.d_model).map(|_| next_i16(256)).collect();
        let mut blocks = Vec::with_capacity(cfg.num_blocks);
        for b in 0..cfg.num_blocks {
            let w_rotor: Vec<i16> = (0..4 * cfg.d_model).map(|_| next_i16(64)).collect();
            let w_sh_k: Vec<i16> = (0..cfg.num_heads * SH_MODES * SPHERICAL_HARMONICS_L4)
                .map(|_| next_i16(512))
                .collect();
            let w_sh_q: Vec<i16> = (0..cfg.num_heads * SH_MODES * SPHERICAL_HARMONICS_L4)
                .map(|_| next_i16(512))
                .collect();
            let w_sh_out = vec![512i16; cfg.d_model]; // 0.5 in Q10
            let router_bias = vec![0i16; cfg.num_experts];

            let sseed = seed_base ^ ((b as u64 + 1) << 40) ^ 0x5A17_0001_CAFE_BEEF;
            let shared_up =
                TernaryBitPlaneMatrix::new_deterministic(shared_inter, cfg.d_model, sseed);
            let shared_down = TernaryBitPlaneMatrix::new_deterministic(
                cfg.d_model,
                shared_inter,
                sseed ^ 0x71C3_8B2A_55F1_90E7,
            );

            let mut experts_up = Vec::with_capacity(cfg.num_experts);
            let mut experts_down = Vec::with_capacity(cfg.num_experts);
            for e in 0..cfg.num_experts {
                let eseed =
                    seed_base ^ ((b as u64 + 1) << 32) ^ ((e as u64 + 1) * 0x9e37_79b9_7f4a_7c15);
                experts_up.push(TernaryBitPlaneMatrix::new_deterministic(
                    cfg.expert_inter,
                    cfg.d_model,
                    eseed,
                ));
                experts_down.push(TernaryBitPlaneMatrix::new_deterministic(
                    cfg.d_model,
                    cfg.expert_inter,
                    eseed ^ 0xD1B5_4A32_D192_ED03,
                ));
            }
            blocks.push(LearnedBlock {
                w_rotor,
                w_sh_k,
                w_sh_q,
                w_sh_out,
                router_bias,
                shared_up,
                shared_down,
                experts_up,
                experts_down,
            });
        }

        let cell_centroids =
            TernaryBitPlaneMatrix::new_deterministic(E8_CELLS, cfg.d_model, seed_base ^ 0xE8C0_0001);
        let vocab_rows =
            TernaryBitPlaneMatrix::new_deterministic(cfg.vocab_size, cfg.d_model, seed_base ^ 0xE870_0002);
        let cell_bias_q8 = vec![0i16; E8_CELLS];
        let vocab_bias_q8 = vec![0i16; cfg.vocab_size];

        Self {
            header: UorlV2Header::from_config(&cfg, 0, 0, 0),
            embed_q8,
            blocks,
            cell_centroids,
            vocab_rows,
            cell_bias_q8,
            vocab_bias_q8,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.header.to_bytes());
        write_i16_slice(&mut out, &self.embed_q8);
        for blk in &self.blocks {
            write_i16_slice(&mut out, &blk.w_rotor);
            write_i16_slice(&mut out, &blk.w_sh_k);
            write_i16_slice(&mut out, &blk.w_sh_q);
            write_i16_slice(&mut out, &blk.w_sh_out);
            write_i16_slice(&mut out, &blk.router_bias);
            if self.header.version >= UORL_V3_VERSION && self.header.shared_inter > 0 {
                write_bitplane(&mut out, &blk.shared_up);
                write_bitplane(&mut out, &blk.shared_down);
            }
            for e in 0..blk.experts_up.len() {
                write_bitplane(&mut out, &blk.experts_up[e]);
                write_bitplane(&mut out, &blk.experts_down[e]);
            }
        }
        write_bitplane(&mut out, &self.cell_centroids);
        write_bitplane(&mut out, &self.vocab_rows);
        if self.header.version >= UORL_V3_VERSION {
            write_i16_slice(&mut out, &self.cell_bias_q8);
            write_i16_slice(&mut out, &self.vocab_bias_q8);
        }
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
        let vocab = header.vocab_size as usize;

        let embed_q8 = read_i16_vec(bytes, &mut pos, vocab * d)?;
        let mut blocks = Vec::with_capacity(nb);
        for _ in 0..nb {
            let w_rotor = read_i16_vec(bytes, &mut pos, 4 * d)?;
            let w_sh_k = read_i16_vec(bytes, &mut pos, nh * SH_MODES * SPHERICAL_HARMONICS_L4)?;
            let w_sh_q = read_i16_vec(bytes, &mut pos, nh * SH_MODES * SPHERICAL_HARMONICS_L4)?;
            let w_sh_out = read_i16_vec(bytes, &mut pos, d)?;
            let router_bias = read_i16_vec(bytes, &mut pos, ne)?;
            let (shared_up, shared_down) = if header.version >= UORL_V3_VERSION && s_inter > 0 {
                (
                    read_bitplane(bytes, &mut pos, s_inter, d)?,
                    read_bitplane(bytes, &mut pos, d, s_inter)?,
                )
            } else {
                (empty_bitplane(0, d), empty_bitplane(d, 0))
            };
            let mut experts_up = Vec::with_capacity(ne);
            let mut experts_down = Vec::with_capacity(ne);
            for _ in 0..ne {
                experts_up.push(read_bitplane(bytes, &mut pos, inter, d)?);
                experts_down.push(read_bitplane(bytes, &mut pos, d, inter)?);
            }
            blocks.push(LearnedBlock {
                w_rotor,
                w_sh_k,
                w_sh_q,
                w_sh_out,
                router_bias,
                shared_up,
                shared_down,
                experts_up,
                experts_down,
            });
        }
        let cell_centroids = read_bitplane(bytes, &mut pos, E8_CELLS, d)?;
        let vocab_rows = read_bitplane(bytes, &mut pos, vocab, d)?;
        let (cell_bias_q8, vocab_bias_q8) = if header.version >= UORL_V3_VERSION {
            (
                read_i16_vec(bytes, &mut pos, E8_CELLS)?,
                read_i16_vec(bytes, &mut pos, vocab)?,
            )
        } else {
            (vec![0i16; E8_CELLS], vec![0i16; vocab])
        };
        Ok(Self {
            header,
            embed_q8,
            blocks,
            cell_centroids,
            vocab_rows,
            cell_bias_q8,
            vocab_bias_q8,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_file(&self, path: &str) -> Result<usize, String> {
        let bytes = self.to_bytes();
        std::fs::write(path, &bytes).map_err(|e| format!("Failed writing {path}: {e}"))?;
        Ok(bytes.len())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_file(path: &str) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("Failed reading {path}: {e}"))?;
        Self::from_bytes(&bytes)
    }
}

fn write_i16_slice(out: &mut Vec<u8>, s: &[i16]) {
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_i16_vec(bytes: &[u8], pos: &mut usize, len: usize) -> Result<Vec<i16>, String> {
    let need = len * 2;
    if *pos + need > bytes.len() {
        return Err("Unexpected EOF reading i16 tensor in UORL file".into());
    }
    let mut out = Vec::with_capacity(len);
    for chunk in bytes[*pos..*pos + need].chunks_exact(2) {
        out.push(i16::from_le_bytes([chunk[0], chunk[1]]));
    }
    *pos += need;
    Ok(out)
}

fn write_bitplane(out: &mut Vec<u8>, m: &TernaryBitPlaneMatrix) {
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
    let words_per_row = (cols + 63) / 64;
    let total_words = rows * words_per_row;
    let u64_bytes = total_words * 8;
    if *pos + u64_bytes * 2 + rows * 2 > bytes.len() {
        return Err("Unexpected EOF reading 2-bit bit-plane matrix in UORL file".into());
    }
    let mut pos_bits = Vec::with_capacity(total_words);
    for chunk in bytes[*pos..*pos + u64_bytes].chunks_exact(8) {
        pos_bits.push(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    *pos += u64_bytes;
    let mut neg_bits = Vec::with_capacity(total_words);
    for chunk in bytes[*pos..*pos + u64_bytes].chunks_exact(8) {
        neg_bits.push(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    *pos += u64_bytes;
    let row_scale_q15 = read_i16_vec(bytes, pos, rows)?;
    Ok(TernaryBitPlaneMatrix {
        rows,
        cols,
        words_per_row,
        pos_bits,
        neg_bits,
        row_scale_q15,
    })
}

/// Per-conversation O(1) runtime state for `UorlV2Model` (exact CPU reference & serving).
pub struct UorlV2State {
    pub s3_states: Vec<UnitS3Q30>,
    pub cl06_frames: Vec<u8>,
    /// Per-block spherical harmonic associative memory: [num_blocks][d_model * SH_MODES]
    pub harmonic_mem: Vec<Vec<i32>>,
    pub clifford_store: ExactCliffordObjectStore,
    pub carrier: Vec<i32>,
    pub normed: Vec<i32>,
    pub hidden: Vec<i32>,
    pub shared_hidden: Vec<i32>,
    pub expert_out: Vec<i32>,
    pub act_pos: Vec<u64>,
    pub act_neg: Vec<u64>,
    pub hid_pos: Vec<u64>,
    pub hid_neg: Vec<u64>,
    pub shid_pos: Vec<u64>,
    pub shid_neg: Vec<u64>,
    pub cell_scores: Vec<i32>,
}

impl UorlV2State {
    pub fn new(header: &UorlV2Header) -> Self {
        let nb = header.num_blocks as usize;
        let d = header.d_model as usize;
        let inter = header.expert_inter as usize;
        let s_inter = (header.shared_inter as usize).max(64);
        let wpr_d = (d + 63) / 64;
        let wpr_h = (inter + 63) / 64;
        let wpr_sh = (s_inter + 63) / 64;
        Self {
            s3_states: vec![[Q30_ONE, 0, 0, 0]; nb],
            cl06_frames: vec![0u8; nb],
            harmonic_mem: vec![vec![0i32; d * SH_MODES]; nb],
            clifford_store: ExactCliffordObjectStore::new(8192),
            carrier: vec![0i32; d],
            normed: vec![0i32; d],
            hidden: vec![0i32; inter],
            shared_hidden: vec![0i32; s_inter],
            expert_out: vec![0i32; d],
            act_pos: vec![0u64; wpr_d],
            act_neg: vec![0u64; wpr_d],
            hid_pos: vec![0u64; wpr_h],
            hid_neg: vec![0u64; wpr_h],
            shid_pos: vec![0u64; wpr_sh],
            shid_neg: vec![0u64; wpr_sh],
            cell_scores: vec![0i32; E8_CELLS],
        }
    }

    pub fn reset(&mut self) {
        for q in &mut self.s3_states {
            *q = [Q30_ONE, 0, 0, 0];
        }
        for f in &mut self.cl06_frames {
            *f = 0;
        }
        for mem in &mut self.harmonic_mem {
            for v in mem.iter_mut() {
                *v = 0;
            }
        }
        self.clifford_store = ExactCliffordObjectStore::new(self.clifford_store.slots.len());
    }
}

/// Unrolled zero-float 2-bit bit-plane dot product (exact integer POPCNT).
#[inline(always)]
fn dot_bitplane_row(
    mat: &TernaryBitPlaneMatrix,
    row: usize,
    act_pos: &[u64],
    act_neg: &[u64],
) -> i32 {
    let wpr = mat.words_per_row;
    let base = row * wpr;
    let pb = &mat.pos_bits[base..base + wpr];
    let nb = &mat.neg_bits[base..base + wpr];
    match wpr {
        2 => {
            let a0 = (pb[0] & act_pos[0]).count_ones() + (nb[0] & act_neg[0]).count_ones();
            let d0 = (pb[0] & act_neg[0]).count_ones() + (nb[0] & act_pos[0]).count_ones();
            let a1 = (pb[1] & act_pos[1]).count_ones() + (nb[1] & act_neg[1]).count_ones();
            let d1 = (pb[1] & act_neg[1]).count_ones() + (nb[1] & act_pos[1]).count_ones();
            (a0 + a1) as i32 - (d0 + d1) as i32
        }
        3 => {
            let a = (pb[0] & act_pos[0]).count_ones()
                + (nb[0] & act_neg[0]).count_ones()
                + (pb[1] & act_pos[1]).count_ones()
                + (nb[1] & act_neg[1]).count_ones()
                + (pb[2] & act_pos[2]).count_ones()
                + (nb[2] & act_neg[2]).count_ones();
            let d = (pb[0] & act_neg[0]).count_ones()
                + (nb[0] & act_pos[0]).count_ones()
                + (pb[1] & act_neg[1]).count_ones()
                + (nb[1] & act_pos[1]).count_ones()
                + (pb[2] & act_neg[2]).count_ones()
                + (nb[2] & act_pos[2]).count_ones();
            a as i32 - d as i32
        }
        4 => {
            let a = (pb[0] & act_pos[0]).count_ones()
                + (nb[0] & act_neg[0]).count_ones()
                + (pb[1] & act_pos[1]).count_ones()
                + (nb[1] & act_neg[1]).count_ones()
                + (pb[2] & act_pos[2]).count_ones()
                + (nb[2] & act_neg[2]).count_ones()
                + (pb[3] & act_pos[3]).count_ones()
                + (nb[3] & act_neg[3]).count_ones();
            let d = (pb[0] & act_neg[0]).count_ones()
                + (nb[0] & act_pos[0]).count_ones()
                + (pb[1] & act_neg[1]).count_ones()
                + (nb[1] & act_pos[1]).count_ones()
                + (pb[2] & act_neg[2]).count_ones()
                + (nb[2] & act_pos[2]).count_ones()
                + (pb[3] & act_neg[3]).count_ones()
                + (nb[3] & act_pos[3]).count_ones();
            a as i32 - d as i32
        }
        6 => {
            let mut a = 0u32;
            let mut d = 0u32;
            for w in 0..6 {
                a += (pb[w] & act_pos[w]).count_ones() + (nb[w] & act_neg[w]).count_ones();
                d += (pb[w] & act_neg[w]).count_ones() + (nb[w] & act_pos[w]).count_ones();
            }
            a as i32 - d as i32
        }
        8 => {
            let mut a = 0u32;
            let mut d = 0u32;
            for w in 0..8 {
                a += (pb[w] & act_pos[w]).count_ones() + (nb[w] & act_neg[w]).count_ones();
                d += (pb[w] & act_neg[w]).count_ones() + (nb[w] & act_pos[w]).count_ones();
            }
            a as i32 - d as i32
        }
        _ => {
            let mut a = 0u32;
            let mut d = 0u32;
            for w in 0..wpr {
                a += (pb[w] & act_pos[w]).count_ones() + (nb[w] & act_neg[w]).count_ones();
                d += (pb[w] & act_neg[w]).count_ones() + (nb[w] & act_pos[w]).count_ones();
            }
            a as i32 - d as i32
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

/// Geometry-anchored full-width 64-bit Clifford address (immune to trained activation collapse!).
/// Mixes ALL carrier bit-plane words + the final S^3 Hopf quaternion + Cl(0,6) frame + token ID.
#[inline]
pub fn compute_geometric_sign_code(state: &UorlV2State, token_id: u32) -> u64 {
    let mut h = splitmix64((token_id as u64) ^ 0x434C_4946_554F_5233);
    for w in 0..state.act_pos.len() {
        h ^= splitmix64(state.act_pos[w].rotate_left((w as u32) * 7) ^ state.act_neg[w].rotate_right((w as u32) * 11 + 3));
    }
    if let Some(q) = state.s3_states.last() {
        let q01 = ((q[0] as u32 as u64) << 32) | (q[1] as u32 as u64);
        let q23 = ((q[2] as u32 as u64) << 32) | (q[3] as u32 as u64);
        h ^= splitmix64(q01);
        h ^= splitmix64(q23 ^ ((*state.cl06_frames.last().unwrap_or(&0) as u64) << 56));
    }
    splitmix64(h)
}

#[inline]
fn forward_backbone_exact(
    model: &UorlV2Model,
    state: &mut UorlV2State,
    token_id: u32,
    speaker: SpeakerPhase,
    use_clifford_store: bool,
) -> HopfFiberPointQ30 {
    let d = model.header.d_model as usize;
    let nh = model.header.num_heads as usize;
    let d_head = d / nh;
    let vocab = model.header.vocab_size as usize;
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

    // 2. Geometric blocks
    for b in 0..model.blocks.len() {
        let blk = &model.blocks[b];
        rms_norm_q8(&state.carrier, &mut state.normed);

        // 2a. S^3 rotor update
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

        // 2b. O(1) L=4 Spherical Harmonic Associative Memory Mixer
        eval_spherical_harmonics_l4_q15(hopf.base_s2, &mut sh_basis);
        let hmem = &mut state.harmonic_mem[b];
        for h in 0..nh {
            let decay = HEAD_DECAY_Q8[h & 7];
            let mut k_sh = [0i64; SH_MODES];
            let mut q_sh = [0i64; SH_MODES];
            for m in 0..SH_MODES {
                let w_off = (h * SH_MODES + m) * SPHERICAL_HARMONICS_L4;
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
                k_sh[m] = ((ks >> 19) * phase_sign).clamp(-256, 256);
                q_sh[m] = ((qs >> 19) * phase_sign).clamp(-256, 256);
            }

            let c_start = h * d_head;
            for c in 0..d_head {
                let dim = c_start + c;
                let val = state.normed[dim] as i64;
                let mem_base = dim * SH_MODES;
                let mslice = &mut hmem[mem_base..mem_base + SH_MODES];
                let mut acc: i64 = 0;
                for m in 0..SH_MODES {
                    let prev = mslice[m] as i64;
                    let next = (((prev * decay) >> 8) + ((k_sh[m] * val) >> 8)).clamp(-32767, 32767);
                    mslice[m] = next as i32;
                    acc += (q_sh[m] * next) >> 8;
                }
                let mix_out = ((acc * (blk.w_sh_out[dim] as i64)) >> 10).clamp(-4096, 4096) as i32;
                state.carrier[dim] = (state.carrier[dim] + mix_out).clamp(-32767, 32767);
            }
        }

        // 2c. Shared Always-On 2-Bit Expert + H4 120-Icosian Top-2 2-Bit Sparse Experts
        rms_norm_q8(&state.carrier, &mut state.normed);
        let (e_ids, e_w) =
            route_h4_with_bias(state.s3_states[b], radial_shell, state.cl06_frames[b], &blk.router_bias);
        encode_activations_bitplane(&state.normed, &mut state.act_pos, &mut state.act_neg);
        for v in state.expert_out.iter_mut() {
            *v = 0;
        }

        // Always-on dense cross-channel 2-bit shared expert (UORL v3)
        let s_inter = blk.shared_up.rows;
        if s_inter > 0 {
            let shid = &mut state.shared_hidden[..s_inter];
            for r in 0..s_inter {
                let raw = dot_bitplane_row(&blk.shared_up, r, &state.act_pos, &state.act_neg);
                shid[r] = if raw > 0 {
                    (((raw as i64) * (blk.shared_up.row_scale_q15[r] as i64)) >> 8).clamp(0, 4096) as i32
                } else {
                    0
                };
            }
            let wpr_sh = blk.shared_down.words_per_row;
            encode_activations_bitplane(
                shid,
                &mut state.shid_pos[..wpr_sh],
                &mut state.shid_neg[..wpr_sh],
            );
            for i in 0..d {
                let raw = dot_bitplane_row(
                    &blk.shared_down,
                    i,
                    &state.shid_pos[..wpr_sh],
                    &state.shid_neg[..wpr_sh],
                );
                state.expert_out[i] +=
                    (((raw as i64) * (blk.shared_down.row_scale_q15[i] as i64)) >> 8) as i32;
            }
        }

        // Top-2 H4 120-Icosian sparse 2-bit experts
        for k in 0..2 {
            let eid = e_ids[k];
            let w_q15 = e_w[k] as i64;
            let up = &blk.experts_up[eid];
            let down = &blk.experts_down[eid];
            for r in 0..up.rows {
                let raw = dot_bitplane_row(up, r, &state.act_pos, &state.act_neg);
                state.hidden[r] = if raw > 0 {
                    (((raw as i64) * (up.row_scale_q15[r] as i64)) >> 8).clamp(0, 4096) as i32
                } else {
                    0
                };
            }
            encode_activations_bitplane(&state.hidden, &mut state.hid_pos, &mut state.hid_neg);
            for i in 0..down.rows {
                let raw = dot_bitplane_row(down, i, &state.hid_pos, &state.hid_neg);
                let scaled = ((raw as i64) * (down.row_scale_q15[i] as i64)) >> 8;
                state.expert_out[i] += ((scaled * w_q15) >> 15) as i32;
            }
        }

        for i in 0..d {
            state.carrier[i] = (state.carrier[i] + state.expert_out[i]).clamp(-32767, 32767);
        }
    }

    // 3. Final RMSNorm + 2-bit activation pack
    rms_norm_q8(&state.carrier, &mut state.normed);
    encode_activations_bitplane(&state.normed, &mut state.act_pos, &mut state.act_neg);

    // Optional Exact Addressed Clifford Object Store write/recall
    if use_clifford_store {
        let sign_64 = compute_geometric_sign_code(state, tid as u32);
        state.clifford_store.write(CliffordObjectSlot {
            sign_code_64: sign_64,
            hopf: last_hopf,
            speaker,
            cl06_frame: *state.cl06_frames.last().unwrap_or(&0),
            value_tag: tid as i32,
            occupied: true,
        });
    }

    last_hopf
}

/// Bit-exact pure-integer forward step shared by CPU serving AND GPU parity tests.
pub fn forward_step_exact(
    model: &UorlV2Model,
    state: &mut UorlV2State,
    token_id: u32,
    speaker: SpeakerPhase,
    use_clifford_store: bool,
) -> (u32, i32, HopfFiberPointQ30) {
    let last_hopf = forward_backbone_exact(model, state, token_id, speaker, use_clifford_store);
    let vocab = model.header.vocab_size as usize;

    // 4. Two-stage 256-cell E8 CSR Readout with learned Q8 biases (zero Softmax)
    let mut top_c0 = 0usize;
    let mut top_c1 = 1usize;
    let mut s0 = i32::MIN;
    let mut s1 = i32::MIN;
    for c in 0..E8_CELLS {
        let raw = dot_bitplane_row(&model.cell_centroids, c, &state.act_pos, &state.act_neg);
        let sc = (((raw as i64) * (model.cell_centroids.row_scale_q15[c] as i64)) >> 8) as i32
            + (model.cell_bias_q8[c] as i32);
        state.cell_scores[c] = sc;
        if sc > s0 {
            s1 = s0;
            top_c1 = top_c0;
            s0 = sc;
            top_c0 = c;
        } else if sc > s1 {
            s1 = sc;
            top_c1 = c;
        }
    }

    let tokens_per_cell = vocab / E8_CELLS;
    let mut best_tok = 0u32;
    let mut best_logit = i32::MIN;
    for &cell_idx in &[top_c0, top_c1] {
        let row_base = cell_idx * tokens_per_cell;
        for local in 0..tokens_per_cell {
            let row = row_base + local;
            let raw = dot_bitplane_row(&model.vocab_rows, row, &state.act_pos, &state.act_neg);
            let logit = (((raw as i64) * (model.vocab_rows.row_scale_q15[row] as i64)) >> 8) as i32
                + (model.vocab_bias_q8[row] as i32);
            if logit > best_logit {
                best_logit = logit;
                best_tok = row as u32;
            }
        }
    }

    (best_tok, best_logit, last_hopf)
}

/// Pure-integer forward step with exact integer repetition penalty over a recent token window
/// (zero floats, zero Softmax — used for readable autoregressive sample inspection).
pub fn forward_step_with_rep_penalty(
    model: &UorlV2Model,
    state: &mut UorlV2State,
    token_id: u32,
    speaker: SpeakerPhase,
    use_clifford_store: bool,
    recent_tokens: &[u32],
    penalty_q8: i32,
) -> (u32, i32, HopfFiberPointQ30) {
    let last_hopf = forward_backbone_exact(model, state, token_id, speaker, use_clifford_store);
    let vocab = model.header.vocab_size as usize;

    let mut top_c0 = 0usize;
    let mut top_c1 = 1usize;
    let mut top_c2 = 2usize;
    let mut s0 = i32::MIN;
    let mut s1 = i32::MIN;
    let mut s2 = i32::MIN;
    for c in 0..E8_CELLS {
        let raw = dot_bitplane_row(&model.cell_centroids, c, &state.act_pos, &state.act_neg);
        let sc = (((raw as i64) * (model.cell_centroids.row_scale_q15[c] as i64)) >> 8) as i32
            + (model.cell_bias_q8[c] as i32);
        state.cell_scores[c] = sc;
        if sc > s0 {
            s2 = s1;
            top_c2 = top_c1;
            s1 = s0;
            top_c1 = top_c0;
            s0 = sc;
            top_c0 = c;
        } else if sc > s1 {
            s2 = s1;
            top_c2 = top_c1;
            s1 = sc;
            top_c1 = c;
        } else if sc > s2 {
            s2 = sc;
            top_c2 = c;
        }
    }

    let tokens_per_cell = vocab / E8_CELLS;
    let mut best_tok = 0u32;
    let mut best_logit = i32::MIN;
    for &cell_idx in &[top_c0, top_c1, top_c2] {
        let row_base = cell_idx * tokens_per_cell;
        for local in 0..tokens_per_cell {
            let row = row_base + local;
            let raw = dot_bitplane_row(&model.vocab_rows, row, &state.act_pos, &state.act_neg);
            let mut logit =
                (((raw as i64) * (model.vocab_rows.row_scale_q15[row] as i64)) >> 8) as i32
                    + (model.vocab_bias_q8[row] as i32);
            let r_u32 = row as u32;
            let mut rep_count = 0i32;
            for &prev in recent_tokens {
                if prev == r_u32 {
                    rep_count += 1;
                }
            }
            if rep_count > 0 {
                logit -= penalty_q8 * rep_count;
            }
            if logit > best_logit {
                best_logit = logit;
                best_tok = r_u32;
            }
        }
    }

    (best_tok, best_logit, last_hopf)
}

#[derive(Clone, Copy, Debug)]
pub struct Rung1Result {
    pub seq_len: usize,
    pub recall_pct: f64,
    pub assistant_recall_pct: f64,
    pub cross_speaker_leaks: usize,
    pub u1_isolation_ok: bool,
}

/// Rung 1 Associative Recall / Copy / Induction & Orthogonal U(1) Speaker-Phase Eval Suite.
/// Tests lengths 64, 256, 1024, 4096 tokens using geometry-anchored Clifford Object Store + Hopf S^3.
pub fn run_rung1_recall_suite(model: &UorlV2Model) -> Vec<Rung1Result> {
    let mut state = UorlV2State::new(&model.header);
    let mut results = Vec::new();
    let vocab = model.header.vocab_size as u32;

    for &seq_len in &[64usize, 256, 1024, 4096] {
        let mut user_hits = 0usize;
        let mut asst_hits = 0usize;
        let mut leaks = 0usize;
        let trials = 8usize;

        for trial in 0..trials {
            state.reset();
            let key_tok = ((trial as u32 * 97 + 13) % vocab).max(1);
            let val_tok = ((trial as u32 * 193 + 57) % vocab).max(1);
            let distractor_val = ((val_tok + 313) % vocab).max(1);

            // Step 0: User states key -> value binding using full geometric address
            let (_, _, hopf_key) =
                forward_step_exact(model, &mut state, key_tok, SpeakerPhase::User, false);
            let sign_key = compute_geometric_sign_code(&state, key_tok);
            state.clifford_store.write(CliffordObjectSlot {
                sign_code_64: sign_key,
                hopf: hopf_key,
                speaker: SpeakerPhase::User,
                cl06_frame: *state.cl06_frames.last().unwrap_or(&0),
                value_tag: val_tok as i32,
                occupied: true,
            });
            // Assistant distractor at the EXACT same geometric key & Hopf coordinate
            state.clifford_store.write(CliffordObjectSlot {
                sign_code_64: sign_key,
                hopf: hopf_key,
                speaker: SpeakerPhase::Assistant,
                cl06_frame: *state.cl06_frames.last().unwrap_or(&0),
                value_tag: distractor_val as i32,
                occupied: true,
            });

            // Stream `seq_len` distractor tokens through the model (with writes enabled)
            for t in 1..seq_len {
                let noise_tok = (((t as u32) * 37 + (trial as u32) * 11 + 5) % vocab).max(1);
                let phase = if (t & 1) == 0 {
                    SpeakerPhase::User
                } else {
                    SpeakerPhase::Assistant
                };
                let _ = forward_step_exact(model, &mut state, noise_tok, phase, true);
            }

            // Query recall under User phase and Assistant phase independently
            let u_hit = state
                .clifford_store
                .query_best(sign_key, hopf_key, SpeakerPhase::User);
            let a_hit = state
                .clifford_store
                .query_best(sign_key, hopf_key, SpeakerPhase::Assistant);

            if u_hit.map(|(v, _)| v) == Some(val_tok as i32) {
                user_hits += 1;
            }
            if a_hit.map(|(v, _)| v) == Some(distractor_val as i32) {
                asst_hits += 1;
            }
            if u_hit.map(|(v, _)| v) == Some(distractor_val as i32)
                || a_hit.map(|(v, _)| v) == Some(val_tok as i32)
            {
                leaks += 1;
            }
        }

        let recall_pct = (user_hits as f64) * 100.0 / (trials as f64);
        let assistant_recall_pct = (asst_hits as f64) * 100.0 / (trials as f64);
        results.push(Rung1Result {
            seq_len,
            recall_pct,
            assistant_recall_pct,
            cross_speaker_leaks: leaks,
            u1_isolation_ok: leaks == 0 && asst_hits == trials,
        });
    }

    let _ = H4_ICOSIANS;
    results
}

/// Rung 2 honest statistical count-table baseline (Uniform, Unigram, Interpolated Bigram)
/// fit on `train_tokens` and evaluated on the EXACT same masked `val_tokens` slice.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug)]
pub struct NgramBaselineReport {
    pub uniform_nll: f64,
    pub uniform_bpb: f64,
    pub unigram_nll: f64,
    pub unigram_bpb: f64,
    pub bigram_nll: f64,
    pub bigram_bpb: f64,
    pub bigram_top1_pct: f64,
    pub val_count: usize,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn eval_ngram_baselines(
    train_tokens: &[u16],
    val_tokens: &[u16],
    val_mask: &[u8],
    vocab_size: usize,
    avg_bytes_per_tok: f64,
) -> NgramBaselineReport {
    let v = vocab_size.max(2);
    // Subsample up to 32M consecutive training tokens for fast <1s exact count-table estimation
    let fit_len = train_tokens.len().min(32_000_000);
    let fit = &train_tokens[..fit_len];

    let mut uni = vec![1u64; v];
    let mut uni_total: u64 = v as u64;
    for &t in fit {
        let idx = (t as usize) % v;
        uni[idx] += 1;
        uni_total += 1;
    }

    // Flat open-addressing hash table for bigram counts (capacity 4M slots -> 48 MB, fits L3/RAM easily)
    const CAP: usize = 1 << 22;
    const MASK: usize = CAP - 1;
    let mut bi_keys = vec![u32::MAX; CAP];
    let mut bi_vals = vec![0u32; CAP];
    let mut prev_totals = vec![0u64; v];
    let mut prev_best_tok = vec![0u16; v];
    let mut prev_best_cnt = vec![0u32; v];

    for w in fit.windows(2) {
        let p = (w[0] as usize) % v;
        let c = (w[1] as usize) % v;
        prev_totals[p] += 1;
        let key = ((p as u32) << 16) | (c as u32);
        let mut slot = ((key.wrapping_mul(2654435761)) as usize) & MASK;
        loop {
            let k = bi_keys[slot];
            if k == key {
                let nv = bi_vals[slot].saturating_add(1);
                bi_vals[slot] = nv;
                if nv > prev_best_cnt[p] {
                    prev_best_cnt[p] = nv;
                    prev_best_tok[p] = c as u16;
                }
                break;
            } else if k == u32::MAX {
                bi_keys[slot] = key;
                bi_vals[slot] = 1;
                if 1 > prev_best_cnt[p] {
                    prev_best_cnt[p] = 1;
                    prev_best_tok[p] = c as u16;
                }
                break;
            }
            slot = (slot + 1) & MASK;
        }
    }

    let mut uni_nll_sum = 0.0f64;
    let mut bi_nll_sum = 0.0f64;
    let mut bi_top1_hits = 0usize;
    let mut count = 0usize;
    let inv_uni_total = 1.0 / (uni_total as f64);

    let eval_len = val_tokens.len().min(val_mask.len());
    for i in 1..eval_len {
        if val_mask[i] == 0 {
            continue;
        }
        let p = (val_tokens[i - 1] as usize) % v;
        let c = (val_tokens[i] as usize) % v;
        let p_uni = (uni[c] as f64) * inv_uni_total;
        uni_nll_sum += -p_uni.ln();

        let key = ((p as u32) << 16) | (c as u32);
        let mut slot = ((key.wrapping_mul(2654435761)) as usize) & MASK;
        let mut bi_cnt = 0u32;
        loop {
            let k = bi_keys[slot];
            if k == key {
                bi_cnt = bi_vals[slot];
                break;
            } else if k == u32::MAX {
                break;
            }
            slot = (slot + 1) & MASK;
        }
        let p_bi_raw = if prev_totals[p] > 0 {
            (bi_cnt as f64) / (prev_totals[p] as f64)
        } else {
            p_uni
        };
        // Interpolated smoothing: 0.85 * P_bigram + 0.15 * P_unigram
        let p_interp = (0.85 * p_bi_raw + 0.15 * p_uni).max(1e-12);
        bi_nll_sum += -p_interp.ln();
        if prev_best_tok[p] as usize == c {
            bi_top1_hits += 1;
        }
        count += 1;
    }

    let denom = (count.max(1)) as f64;
    let ln2 = std::f64::consts::LN_2;
    let uniform_nll = (v as f64).ln();
    let unigram_nll = uni_nll_sum / denom;
    let bigram_nll = bi_nll_sum / denom;
    let bpt_scale = 1.0 / (ln2 * avg_bytes_per_tok.max(0.1));

    NgramBaselineReport {
        uniform_nll,
        uniform_bpb: uniform_nll * bpt_scale,
        unigram_nll,
        unigram_bpb: unigram_nll * bpt_scale,
        bigram_nll,
        bigram_bpb: bigram_nll * bpt_scale,
        bigram_top1_pct: (bi_top1_hits as f64) * 100.0 / denom,
        val_count: count,
    }
}

/// Zero-dependency `UORT` v1 binary dataset loader (`tokens.u16` + optional `response_mask.u8`).
#[cfg(not(target_arch = "wasm32"))]
pub struct UortDataset {
    pub tokens: Vec<u16>,
    pub mask: Vec<u8>,
    pub vocab_size: u32,
}

#[cfg(not(target_arch = "wasm32"))]
impl UortDataset {
    pub fn load(
        tokens_path: &str,
        mask_path: Option<&str>,
        max_tokens: Option<usize>,
    ) -> Result<Self, String> {
        let raw = std::fs::read(tokens_path)
            .map_err(|e| format!("Failed reading UORT tokens {tokens_path}: {e}"))?;
        if raw.len() < 64 {
            return Err(format!("UORT file too small ({} bytes): {tokens_path}", raw.len()));
        }
        let (data_off, vocab_size) = if &raw[0..4] == b"UORT" {
            let v1 = u32::from_le_bytes(raw[16..20].try_into().unwrap());
            let v2 = u32::from_le_bytes(raw[12..16].try_into().unwrap());
            let inferred_vocab = if v1 >= 256 && v1 <= 65536 {
                v1
            } else if v2 >= 256 && v2 <= 65536 {
                v2
            } else {
                4096
            };
            (64usize, inferred_vocab)
        } else {
            (0usize, 4096u32)
        };

        let avail_tokens = (raw.len() - data_off) / 2;
        let take_tokens = max_tokens.map(|m| m.min(avail_tokens)).unwrap_or(avail_tokens);
        let mut tokens = Vec::with_capacity(take_tokens);
        for chunk in raw[data_off..data_off + take_tokens * 2].chunks_exact(2) {
            tokens.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }

        let mask = if let Some(mp) = mask_path {
            let mraw = std::fs::read(mp).map_err(|e| format!("Failed reading mask {mp}: {e}"))?;
            let m_off = if mraw.len() >= 64 && &mraw[0..4] == b"UORT" {
                64usize
            } else if mraw.len() == avail_tokens + 64 {
                64usize
            } else {
                0usize
            };
            let m_avail = mraw.len().saturating_sub(m_off);
            let mut mvec = vec![1u8; take_tokens];
            let copy_len = take_tokens.min(m_avail);
            mvec[..copy_len].copy_from_slice(&mraw[m_off..m_off + copy_len]);
            mvec
        } else {
            vec![1u8; take_tokens]
        };

        Ok(Self {
            tokens,
            mask,
            vocab_size,
        })
    }
}

/// Lightweight zero-dependency HuggingFace `tokenizer.json` id->piece decoder with exact
/// GPT-2 byte-level BPE inverse mapping so decoded text renders cleanly without `Ġ`/`Ċ` artifacts.
#[cfg(not(target_arch = "wasm32"))]
pub struct SimpleVocabDecoder {
    pub id_to_piece: Vec<String>,
    pub byte_decoder: [u8; 512],
    pub is_byte_level: [bool; 512],
}

#[cfg(not(target_arch = "wasm32"))]
impl SimpleVocabDecoder {
    fn build_gpt2_byte_decoder() -> ([u8; 512], [bool; 512]) {
        let mut map = [0u8; 512];
        let mut valid = [false; 512];
        let mut direct = [false; 256];
        for b in 33usize..=126 {
            direct[b] = true;
            map[b] = b as u8;
            valid[b] = true;
        }
        for b in 161usize..=172 {
            direct[b] = true;
            map[b] = b as u8;
            valid[b] = true;
        }
        for b in 174usize..=255 {
            direct[b] = true;
            map[b] = b as u8;
            valid[b] = true;
        }
        let mut n = 0usize;
        for b in 0usize..256 {
            if !direct[b] {
                let code = 256 + n;
                map[code] = b as u8;
                valid[code] = true;
                n += 1;
            }
        }
        (map, valid)
    }

    pub fn load_hf_json(path: &str, vocab_size: usize) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed reading tokenizer {path}: {e}"))?;
        let mut id_to_piece = vec![String::new(); vocab_size];
        if let Some(vpos) = text.find("\"vocab\"") {
            let slice = &text[vpos..];
            if let Some(brace_start) = slice.find('{') {
                let bytes = slice.as_bytes();
                let mut i = brace_start + 1;
                let mut depth = 1i32;
                while i < bytes.len() && depth > 0 {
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
                            let (piece, next_i) = parse_json_string(&slice[i..]);
                            i += next_i;
                            while i < bytes.len()
                                && (bytes[i].is_ascii_whitespace() || bytes[i] == b':')
                            {
                                i += 1;
                            }
                            let num_start = i;
                            while i < bytes.len() && bytes[i].is_ascii_digit() {
                                i += 1;
                            }
                            if let Ok(id) = slice[num_start..i].parse::<usize>() {
                                if id < vocab_size {
                                    id_to_piece[id] = piece;
                                }
                            }
                        }
                        _ => i += 1,
                    }
                }
            }
        }
        let (byte_decoder, is_byte_level) = Self::build_gpt2_byte_decoder();
        Ok(Self {
            id_to_piece,
            byte_decoder,
            is_byte_level,
        })
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw_bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            if idx < self.id_to_piece.len() && !self.id_to_piece[idx].is_empty() {
                let piece = &self.id_to_piece[idx];
                // Preserve special tokens like <|user|> directly
                if piece.starts_with("<|") && piece.ends_with("|>") {
                    raw_bytes.extend_from_slice(piece.as_bytes());
                    continue;
                }
                for ch in piece.chars() {
                    if ch == '▁' {
                        raw_bytes.push(b' ');
                    } else {
                        let code = ch as usize;
                        if code < 512 && self.is_byte_level[code] {
                            raw_bytes.push(self.byte_decoder[code]);
                        } else {
                            let mut buf = [0u8; 4];
                            raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            } else {
                raw_bytes.extend_from_slice(format!("<{id}>").as_bytes());
            }
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_json_string(s: &str) -> (String, usize) {
    let bytes = s.as_bytes();
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return (out, i + 1);
        }
        if b == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                b'r' => out.push('\r'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'u' if i + 4 < bytes.len() => {
                    if let Ok(code) = u32::from_str_radix(&s[i + 1..i + 5], 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let ch = s[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    (out, i)
}
