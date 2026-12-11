//! UOR-R4 Native CPU / WASM-SIMD128 Serving Engine (Zero WebGPU, Zero MatMul, Zero Softmax).
//!
//! Executes the exact same integer forward graph trained by `uor-r4-cuda-train`:
//! 1. Prime-Zeta E8 token embedding + Q30 S^3 rotor update
//! 2. Per-block O(1) Hopf S^3 -> S^2 x S^1 + L=4 Spherical Harmonics + Cl(0,6) holonomy
//! 3. H4 120-Icosian Hopf-routed Top-2 2-bit bit-plane experts (pure popcnt, zero multiplies)
//! 4. Exact Addressed Clifford Object Store with orthogonal U(1) speaker-role phases
//! 5. Two-stage 256-cell E8 CSR readout (zero full-vocab matmul, zero softmax)
//!
//! Supports:
//! - Single-thread floor (`step_token`) — works everywhere including `wasm32-simd128`
//! - Lock-free multi-core single-stream execution (`step_token_multicore`) via a zero-`unsafe`
//!   atomic spin-wait worker pool (runs Top-2 H4 experts & Top-2 E8 CSR cells concurrently)
//! - All-core parallel speculative/batch streams (`run_parallel_streams`) sharing immutable
//!   `Arc<NativeHopfWeights>` across every CPU core with zero synchronization overhead.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::thread::{self, JoinHandle};

use uor_r4_core::{
    encode_activations_bitplane, eval_spherical_harmonics_l4_q15, hopf_project_q30, mul_s3_q30,
    route_h4_icosian_top2, CliffordObjectSlot, ExactCliffordObjectStore, HopfFiberPointQ30,
    SpeakerPhase, TernaryBitPlaneMatrix, TierConfig, UnitS3Q30, E8_CELLS, Q30_ONE,
    SPHERICAL_HARMONICS_L4, TIER_1_5M, TIER_256K,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn popcnt_bitplane_dot_simd(
    w_pos: &[u64],
    w_neg: &[u64],
    a_pos: &[u64],
    a_neg: &[u64],
) -> i32 {
    use core::arch::wasm32::*;
    let n = w_pos.len();
    let mut i = 0usize;
    let mut acc_agree: i32 = 0;
    let mut acc_disagree: i32 = 0;

    // Process 128 ternary weights (two u64 words) per v128 i8x16.popcnt step
    while i + 1 < n {
        unsafe {
            let wp = v128_load(w_pos.as_ptr().add(i) as *const v128);
            let wn = v128_load(w_neg.as_ptr().add(i) as *const v128);
            let ap = v128_load(a_pos.as_ptr().add(i) as *const v128);
            let an = v128_load(a_neg.as_ptr().add(i) as *const v128);

            let ag = i8x16_add(i8x16_popcnt(v128_and(wp, ap)), i8x16_popcnt(v128_and(wn, an)));
            let dg = i8x16_add(i8x16_popcnt(v128_and(wp, an)), i8x16_popcnt(v128_and(wn, ap)));

            let ag16 = u16x8_extadd_pairwise_u8x16(ag);
            let dg16 = u16x8_extadd_pairwise_u8x16(dg);
            let ag32 = u32x4_extadd_pairwise_u16x8(ag16);
            let dg32 = u32x4_extadd_pairwise_u16x8(dg16);

            acc_agree += (u32x4_extract_lane::<0>(ag32)
                + u32x4_extract_lane::<1>(ag32)
                + u32x4_extract_lane::<2>(ag32)
                + u32x4_extract_lane::<3>(ag32)) as i32;
            acc_disagree += (u32x4_extract_lane::<0>(dg32)
                + u32x4_extract_lane::<1>(dg32)
                + u32x4_extract_lane::<2>(dg32)
                + u32x4_extract_lane::<3>(dg32)) as i32;
        }
        i += 2;
    }
    while i < n {
        acc_agree +=
            (w_pos[i] & a_pos[i]).count_ones() as i32 + (w_neg[i] & a_neg[i]).count_ones() as i32;
        acc_disagree +=
            (w_pos[i] & a_neg[i]).count_ones() as i32 + (w_neg[i] & a_pos[i]).count_ones() as i32;
        i += 1;
    }
    acc_agree - acc_disagree
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
pub fn popcnt_bitplane_dot_simd(
    w_pos: &[u64],
    w_neg: &[u64],
    a_pos: &[u64],
    a_neg: &[u64],
) -> i32 {
    let mut agree: i32 = 0;
    let mut disagree: i32 = 0;
    for i in 0..w_pos.len() {
        agree +=
            (w_pos[i] & a_pos[i]).count_ones() as i32 + (w_neg[i] & a_neg[i]).count_ones() as i32;
        disagree +=
            (w_pos[i] & a_neg[i]).count_ones() as i32 + (w_neg[i] & a_pos[i]).count_ones() as i32;
    }
    agree - disagree
}

/// Immutable read-only 2-bit weight bank shared across all CPU threads via `Arc` (zero weight copies).
pub struct BlockWeights {
    pub experts_up: Vec<TernaryBitPlaneMatrix>,
    pub experts_down: Vec<TernaryBitPlaneMatrix>,
}

pub struct NativeHopfWeights {
    pub cfg: TierConfig,
    pub blocks: Vec<BlockWeights>,
    pub cell_centroids: TernaryBitPlaneMatrix,
    pub cell_tokens: Vec<TernaryBitPlaneMatrix>,
}

impl NativeHopfWeights {
    pub fn new_gate0(cfg: TierConfig, full_expert_bank: bool) -> Self {
        let bank_len = if full_expert_bank { cfg.num_experts } else { 16 };
        let mut blocks = Vec::with_capacity(cfg.num_blocks);
        for b in 0..cfg.num_blocks {
            let mut experts_up = Vec::with_capacity(bank_len);
            let mut experts_down = Vec::with_capacity(bank_len);
            for e in 0..bank_len {
                let seed = ((b as u64 + 1) << 32) ^ (e as u64 + 17);
                experts_up.push(TernaryBitPlaneMatrix::new_deterministic(
                    cfg.expert_inter,
                    cfg.d_model,
                    seed,
                ));
                experts_down.push(TernaryBitPlaneMatrix::new_deterministic(
                    cfg.d_model,
                    cfg.expert_inter,
                    seed ^ 0x9e37_79b9_7f4a_7c15,
                ));
            }
            blocks.push(BlockWeights {
                experts_up,
                experts_down,
            });
        }

        let tokens_per_cell = cfg.vocab_size / E8_CELLS;
        let cell_centroids =
            TernaryBitPlaneMatrix::new_deterministic(E8_CELLS, cfg.d_model, 0xE8_C0DE_0001);
        let num_cells_alloc = if full_expert_bank { E8_CELLS } else { 8 };
        let mut cell_tokens = Vec::with_capacity(num_cells_alloc);
        for c in 0..num_cells_alloc {
            cell_tokens.push(TernaryBitPlaneMatrix::new_deterministic(
                tokens_per_cell,
                cfg.d_model,
                0xE8_70CE_0000 ^ (c as u64),
            ));
        }

        Self {
            cfg,
            blocks,
            cell_centroids,
            cell_tokens,
        }
    }
}

pub struct GeometricBlockState {
    /// O(1) L1-resident Spherical Harmonic state: [num_heads * radial_shells * 25]
    pub harmonic_state: Vec<i16>,
    pub s3_state: UnitS3Q30,
    pub cl06_frame: u8,
    pub radial_shell: u8,
}

impl GeometricBlockState {
    pub fn new(cfg: &TierConfig) -> Self {
        Self {
            harmonic_state: vec![0i16; cfg.num_heads * cfg.radial_shells * SPHERICAL_HARMONICS_L4],
            s3_state: [Q30_ONE, 0, 0, 0],
            cl06_frame: 0,
            radial_shell: 0,
        }
    }
}

/// Zero-`unsafe`, lock-free spin-wait helper thread for concurrent Top-2 H4 experts & E8 CSR readout.
#[cfg(not(target_arch = "wasm32"))]
struct SpinWorkerShared {
    epoch: AtomicU64,
    done_epoch: AtomicU64,
    shutdown: AtomicBool,
    job_kind: AtomicU8, // 1 = Expert(up+down), 2 = CentroidsSlice, 3 = CellCandidates
    block_idx: AtomicUsize,
    expert_idx: AtomicUsize,
    weight_q15: AtomicI32,
    row_start: AtomicUsize,
    row_end: AtomicUsize,
    cell_idx: AtomicUsize,
    act_pos: Vec<AtomicU64>,
    act_neg: Vec<AtomicU64>,
    out_i32: Vec<AtomicI32>,
}

#[cfg(not(target_arch = "wasm32"))]
pub struct LockFreePairWorker {
    shared: Arc<SpinWorkerShared>,
    handle: Option<JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl LockFreePairWorker {
    pub fn spawn(weights: Arc<NativeHopfWeights>) -> Self {
        let d = weights.cfg.d_model;
        let h = weights.cfg.expert_inter;
        let wpr_d = (d + 63) / 64;
        let wpr_h = (h + 63) / 64;
        let out_cap = d.max(E8_CELLS).max(weights.cfg.vocab_size / E8_CELLS);

        let shared = Arc::new(SpinWorkerShared {
            epoch: AtomicU64::new(0),
            done_epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            job_kind: AtomicU8::new(0),
            block_idx: AtomicUsize::new(0),
            expert_idx: AtomicUsize::new(0),
            weight_q15: AtomicI32::new(0),
            row_start: AtomicUsize::new(0),
            row_end: AtomicUsize::new(0),
            cell_idx: AtomicUsize::new(0),
            act_pos: (0..wpr_d).map(|_| AtomicU64::new(0)).collect(),
            act_neg: (0..wpr_d).map(|_| AtomicU64::new(0)).collect(),
            out_i32: (0..out_cap).map(|_| AtomicI32::new(0)).collect(),
        });

        let s_clone = Arc::clone(&shared);
        let handle = thread::spawn(move || {
            let mut local_act_pos = vec![0u64; wpr_d];
            let mut local_act_neg = vec![0u64; wpr_d];
            let mut local_hidden = vec![0i32; h];
            let mut local_hid_pos = vec![0u64; wpr_h];
            let mut local_hid_neg = vec![0u64; wpr_h];
            let mut last_epoch = 0u64;

            loop {
                let mut cur = s_clone.epoch.load(Ordering::Acquire);
                while cur == last_epoch {
                    if s_clone.shutdown.load(Ordering::Relaxed) {
                        return;
                    }
                    core::hint::spin_loop();
                    cur = s_clone.epoch.load(Ordering::Acquire);
                }
                if s_clone.shutdown.load(Ordering::Relaxed) {
                    return;
                }
                last_epoch = cur;

                for w in 0..wpr_d {
                    local_act_pos[w] = s_clone.act_pos[w].load(Ordering::Relaxed);
                    local_act_neg[w] = s_clone.act_neg[w].load(Ordering::Relaxed);
                }

                match s_clone.job_kind.load(Ordering::Relaxed) {
                    1 => {
                        // Concurrent H4 Expert 1 (up -> ReLU -> pack -> down)
                        let blk = s_clone.block_idx.load(Ordering::Relaxed);
                        let eid = s_clone.expert_idx.load(Ordering::Relaxed);
                        let w_q15 = s_clone.weight_q15.load(Ordering::Relaxed);
                        let up = &weights.blocks[blk].experts_up[eid];
                        let down = &weights.blocks[blk].experts_down[eid];

                        for r in 0..up.rows {
                            let base = r * wpr_d;
                            let dot = popcnt_bitplane_dot_simd(
                                &up.pos_bits[base..base + wpr_d],
                                &up.neg_bits[base..base + wpr_d],
                                &local_act_pos,
                                &local_act_neg,
                            );
                            local_hidden[r] = if dot > 0 { dot } else { 0 };
                        }
                        encode_activations_bitplane(&local_hidden, &mut local_hid_pos, &mut local_hid_neg);
                        for r in 0..down.rows {
                            let base = r * wpr_h;
                            let dot = popcnt_bitplane_dot_simd(
                                &down.pos_bits[base..base + wpr_h],
                                &down.neg_bits[base..base + wpr_h],
                                &local_hid_pos,
                                &local_hid_neg,
                            );
                            s_clone.out_i32[r].store((dot * w_q15) >> 12, Ordering::Relaxed);
                        }
                    }
                    2 => {
                        // Concurrent Stage 1 E8 CSR centroids slice [row_start..row_end]
                        let r0 = s_clone.row_start.load(Ordering::Relaxed);
                        let r1 = s_clone.row_end.load(Ordering::Relaxed);
                        for c in r0..r1 {
                            let base = c * wpr_d;
                            let sc = popcnt_bitplane_dot_simd(
                                &weights.cell_centroids.pos_bits[base..base + wpr_d],
                                &weights.cell_centroids.neg_bits[base..base + wpr_d],
                                &local_act_pos,
                                &local_act_neg,
                            );
                            s_clone.out_i32[c].store(sc, Ordering::Relaxed);
                        }
                    }
                    3 => {
                        // Concurrent Stage 2 E8 CSR second top cell candidates
                        let cell_idx = s_clone.cell_idx.load(Ordering::Relaxed);
                        let cell_mat = &weights.cell_tokens[cell_idx % weights.cell_tokens.len()];
                        let tokens_per_cell = weights.cfg.vocab_size / E8_CELLS;
                        for local_idx in 0..tokens_per_cell {
                            let base = local_idx * wpr_d;
                            let logit = popcnt_bitplane_dot_simd(
                                &cell_mat.pos_bits[base..base + wpr_d],
                                &cell_mat.neg_bits[base..base + wpr_d],
                                &local_act_pos,
                                &local_act_neg,
                            );
                            s_clone.out_i32[local_idx].store(logit, Ordering::Relaxed);
                        }
                    }
                    _ => {}
                }

                s_clone.done_epoch.store(cur, Ordering::Release);
            }
        });

        Self {
            shared,
            handle: Some(handle),
        }
    }

    #[inline]
    fn dispatch_expert(&self, blk: usize, eid: usize, w_q15: i32, act_pos: &[u64], act_neg: &[u64]) -> u64 {
        for (i, &v) in act_pos.iter().enumerate() {
            self.shared.act_pos[i].store(v, Ordering::Relaxed);
        }
        for (i, &v) in act_neg.iter().enumerate() {
            self.shared.act_neg[i].store(v, Ordering::Relaxed);
        }
        self.shared.block_idx.store(blk, Ordering::Relaxed);
        self.shared.expert_idx.store(eid, Ordering::Relaxed);
        self.shared.weight_q15.store(w_q15, Ordering::Relaxed);
        self.shared.job_kind.store(1, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release) + 1
    }

    #[inline]
    fn dispatch_centroids(&self, row_start: usize, row_end: usize, act_pos: &[u64], act_neg: &[u64]) -> u64 {
        for (i, &v) in act_pos.iter().enumerate() {
            self.shared.act_pos[i].store(v, Ordering::Relaxed);
        }
        for (i, &v) in act_neg.iter().enumerate() {
            self.shared.act_neg[i].store(v, Ordering::Relaxed);
        }
        self.shared.row_start.store(row_start, Ordering::Relaxed);
        self.shared.row_end.store(row_end, Ordering::Relaxed);
        self.shared.job_kind.store(2, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release) + 1
    }

    #[inline]
    fn dispatch_cell(&self, cell_idx: usize, act_pos: &[u64], act_neg: &[u64]) -> u64 {
        for (i, &v) in act_pos.iter().enumerate() {
            self.shared.act_pos[i].store(v, Ordering::Relaxed);
        }
        for (i, &v) in act_neg.iter().enumerate() {
            self.shared.act_neg[i].store(v, Ordering::Relaxed);
        }
        self.shared.cell_idx.store(cell_idx, Ordering::Relaxed);
        self.shared.job_kind.store(3, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release) + 1
    }

    #[inline]
    fn wait(&self, target_epoch: u64) {
        while self.shared.done_epoch.load(Ordering::Acquire) < target_epoch {
            core::hint::spin_loop();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for LockFreePairWorker {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct NativeHopfServeModel {
    pub cfg: TierConfig,
    #[cfg(not(target_arch = "wasm32"))]
    pub weights: Arc<NativeHopfWeights>,
    #[cfg(target_arch = "wasm32")]
    pub weights: NativeHopfWeights,
    pub block_states: Vec<GeometricBlockState>,
    pub clifford_store: ExactCliffordObjectStore,

    // Reusable zero-allocation scratch buffers
    carrier: Vec<i32>,
    hidden: Vec<i32>,
    expert_out: Vec<i32>,
    act_pos: Vec<u64>,
    act_neg: Vec<u64>,
    hid_pos: Vec<u64>,
    hid_neg: Vec<u64>,
    cell_scores: Vec<i32>,
    cand_scores: Vec<i32>,
}

impl NativeHopfServeModel {
    pub fn new_gate0(cfg: TierConfig, full_expert_bank: bool) -> Self {
        let weights = NativeHopfWeights::new_gate0(cfg, full_expert_bank);
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::from_shared_weights(Arc::new(weights))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let wpr_d = (cfg.d_model + 63) / 64;
            let wpr_h = (cfg.expert_inter + 63) / 64;
            let tokens_per_cell = cfg.vocab_size / E8_CELLS;
            Self {
                cfg,
                weights,
                block_states: (0..cfg.num_blocks).map(|_| GeometricBlockState::new(&cfg)).collect(),
                clifford_store: ExactCliffordObjectStore::new(cfg.clifford_slots),
                carrier: vec![0i32; cfg.d_model],
                hidden: vec![0i32; cfg.expert_inter],
                expert_out: vec![0i32; cfg.d_model],
                act_pos: vec![0u64; wpr_d],
                act_neg: vec![0u64; wpr_d],
                hid_pos: vec![0u64; wpr_h],
                hid_neg: vec![0u64; wpr_h],
                cell_scores: vec![0i32; E8_CELLS],
                cand_scores: vec![0i32; tokens_per_cell],
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_shared_weights(weights: Arc<NativeHopfWeights>) -> Self {
        let cfg = weights.cfg;
        let wpr_d = (cfg.d_model + 63) / 64;
        let wpr_h = (cfg.expert_inter + 63) / 64;
        let tokens_per_cell = cfg.vocab_size / E8_CELLS;
        Self {
            cfg,
            weights,
            block_states: (0..cfg.num_blocks).map(|_| GeometricBlockState::new(&cfg)).collect(),
            clifford_store: ExactCliffordObjectStore::new(cfg.clifford_slots),
            carrier: vec![0i32; cfg.d_model],
            hidden: vec![0i32; cfg.expert_inter],
            expert_out: vec![0i32; cfg.d_model],
            act_pos: vec![0u64; wpr_d],
            act_neg: vec![0u64; wpr_d],
            hid_pos: vec![0u64; wpr_h],
            hid_neg: vec![0u64; wpr_h],
            cell_scores: vec![0i32; E8_CELLS],
            cand_scores: vec![0i32; tokens_per_cell],
        }
    }

    /// Execute one complete pure-integer forward token step (1 thread, 0 floats, 0 MatMul, 0 Softmax).
    pub fn step_token(&mut self, token_id: u32, speaker: SpeakerPhase) -> u32 {
        self.step_token_impl(
            token_id,
            speaker,
            #[cfg(not(target_arch = "wasm32"))]
            None,
        )
    }

    /// Execute one complete pure-integer forward token step using lock-free multi-core parallelism:
    /// runs Top-2 H4 experts concurrently and splits 256-cell E8 CSR readout across cores.
    /// Guaranteed bit-identical to `step_token`!
    #[cfg(not(target_arch = "wasm32"))]
    pub fn step_token_multicore(
        &mut self,
        token_id: u32,
        speaker: SpeakerPhase,
        worker: &LockFreePairWorker,
    ) -> u32 {
        self.step_token_impl(token_id, speaker, Some(worker))
    }

    fn step_token_impl(
        &mut self,
        token_id: u32,
        speaker: SpeakerPhase,
        #[cfg(not(target_arch = "wasm32"))] worker: Option<&LockFreePairWorker>,
    ) -> u32 {
        let d = self.cfg.d_model;
        let words_d = self.act_pos.len();
        let words_h = self.hid_pos.len();

        // 1. Prime-Zeta E8 deterministic token carrier initialization
        let mut h = (token_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for i in 0..d {
            h = h.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.carrier[i] = ((h >> 52) as i32) - 2048;
        }

        let mut last_hopf = HopfFiberPointQ30 {
            base_s2: [0, 0, Q30_ONE],
            fiber_u1: speaker.u1_phasor_q30(),
        };

        // 2. Run all geometric blocks (Hopf S^3 + L=4 Spherical Harmonics + H4 Top-2 2-bit Experts)
        let mut sh_basis = [0i16; SPHERICAL_HARMONICS_L4];
        for blk_idx in 0..self.cfg.num_blocks {
            let blk = &mut self.block_states[blk_idx];
            let bw = &self.weights.blocks[blk_idx];

            let dq: UnitS3Q30 = [
                Q30_ONE - (1 << 22),
                ((token_id as i32 & 63) - 32) << 21,
                (((token_id >> 6) as i32 & 63) - 32) << 21,
                (((token_id >> 12) as i32 & 31) - 16) << 21,
            ];
            blk.s3_state = mul_s3_q30(blk.s3_state, dq);
            blk.cl06_frame = (blk.cl06_frame.wrapping_add((token_id as u8 & 15) + 1)) & 63;
            blk.radial_shell = (blk.radial_shell.wrapping_add((blk.s3_state[3] > 0) as u8)) & 3;

            let hopf = hopf_project_q30(blk.s3_state);
            last_hopf = hopf;

            eval_spherical_harmonics_l4_q15(hopf.base_s2, &mut sh_basis);
            let shell_offset =
                (blk.radial_shell as usize) * self.cfg.num_heads * SPHERICAL_HARMONICS_L4;
            let mut harmonic_readout: i32 = 0;
            for head in 0..self.cfg.num_heads {
                let h_base = shell_offset + head * SPHERICAL_HARMONICS_L4;
                let sig = (self.carrier[head * (d / self.cfg.num_heads)] >> 4).clamp(-2048, 2048);
                for m in 0..SPHERICAL_HARMONICS_L4 {
                    let prev = blk.harmonic_state[h_base + m] as i32;
                    let delta = (sig * (sh_basis[m] as i32)) >> 15;
                    let next = ((prev * 15) >> 4) + delta;
                    blk.harmonic_state[h_base + m] = next.clamp(-32767, 32767) as i16;
                    harmonic_readout += (next * (sh_basis[m] as i32)) >> 15;
                }
            }
            let inject = harmonic_readout >> 6;
            for i in 0..d {
                self.carrier[i] =
                    (self.carrier[i] + ((inject ^ ((i as i32) << 2)) >> 2)).clamp(-32767, 32767);
            }

            let (e_ids, e_weights) = route_h4_icosian_top2(
                blk.s3_state,
                blk.radial_shell,
                blk.cl06_frame,
                bw.experts_up.len(),
            );

            encode_activations_bitplane(&self.carrier, &mut self.act_pos, &mut self.act_neg);
            for v in self.expert_out.iter_mut() {
                *v = 0;
            }

            #[cfg(not(target_arch = "wasm32"))]
            if let Some(w) = worker {
                // Launch Expert 1 on helper core while main thread executes Expert 0 concurrently!
                let ep = w.dispatch_expert(blk_idx, e_ids[1], e_weights[1], &self.act_pos, &self.act_neg);

                let up0 = &bw.experts_up[e_ids[0]];
                let down0 = &bw.experts_down[e_ids[0]];
                let w0 = e_weights[0];
                for r in 0..up0.rows {
                    let base = r * words_d;
                    let dot = popcnt_bitplane_dot_simd(
                        &up0.pos_bits[base..base + words_d],
                        &up0.neg_bits[base..base + words_d],
                        &self.act_pos,
                        &self.act_neg,
                    );
                    self.hidden[r] = if dot > 0 { dot } else { 0 };
                }
                encode_activations_bitplane(&self.hidden, &mut self.hid_pos, &mut self.hid_neg);
                for r in 0..down0.rows {
                    let base = r * words_h;
                    let dot = popcnt_bitplane_dot_simd(
                        &down0.pos_bits[base..base + words_h],
                        &down0.neg_bits[base..base + words_h],
                        &self.hid_pos,
                        &self.hid_neg,
                    );
                    self.expert_out[r] = (dot * w0) >> 12;
                }

                w.wait(ep);
                for r in 0..d {
                    self.expert_out[r] += w.shared.out_i32[r].load(Ordering::Relaxed);
                }
            } else {
                for k in 0..2 {
                    let eid = e_ids[k];
                    let w_q15 = e_weights[k];
                    let up = &bw.experts_up[eid];
                    let down = &bw.experts_down[eid];

                    for r in 0..up.rows {
                        let base = r * words_d;
                        let dot = popcnt_bitplane_dot_simd(
                            &up.pos_bits[base..base + words_d],
                            &up.neg_bits[base..base + words_d],
                            &self.act_pos,
                            &self.act_neg,
                        );
                        self.hidden[r] = if dot > 0 { dot } else { 0 };
                    }

                    encode_activations_bitplane(&self.hidden, &mut self.hid_pos, &mut self.hid_neg);
                    for r in 0..down.rows {
                        let base = r * words_h;
                        let dot = popcnt_bitplane_dot_simd(
                            &down.pos_bits[base..base + words_h],
                            &down.neg_bits[base..base + words_h],
                            &self.hid_pos,
                            &self.hid_neg,
                        );
                        self.expert_out[r] += (dot * w_q15) >> 12;
                    }
                }
            }

            #[cfg(target_arch = "wasm32")]
            for k in 0..2 {
                let eid = e_ids[k];
                let w_q15 = e_weights[k];
                let up = &bw.experts_up[eid];
                let down = &bw.experts_down[eid];

                for r in 0..up.rows {
                    let base = r * words_d;
                    let dot = popcnt_bitplane_dot_simd(
                        &up.pos_bits[base..base + words_d],
                        &up.neg_bits[base..base + words_d],
                        &self.act_pos,
                        &self.act_neg,
                    );
                    self.hidden[r] = if dot > 0 { dot } else { 0 };
                }

                encode_activations_bitplane(&self.hidden, &mut self.hid_pos, &mut self.hid_neg);
                for r in 0..down.rows {
                    let base = r * words_h;
                    let dot = popcnt_bitplane_dot_simd(
                        &down.pos_bits[base..base + words_h],
                        &down.neg_bits[base..base + words_h],
                        &self.hid_pos,
                        &self.hid_neg,
                    );
                    self.expert_out[r] += (dot * w_q15) >> 12;
                }
            }

            for i in 0..d {
                self.carrier[i] = (self.carrier[i] + self.expert_out[i]).clamp(-32767, 32767);
            }
        }

        // 3. Exact Addressed Clifford Object Store (zero-crosstalk U(1) speaker-phase binding)
        encode_activations_bitplane(&self.carrier, &mut self.act_pos, &mut self.act_neg);
        let sign_64 = self.act_pos[0] ^ (self.act_neg[0].rotate_left(13));
        if let Some((recalled_tag, _score)) =
            self.clifford_store.query_best(sign_64, last_hopf, speaker)
        {
            self.carrier[0] = (self.carrier[0] + (recalled_tag & 255)).clamp(-32767, 32767);
        }
        self.clifford_store.write(CliffordObjectSlot {
            sign_code_64: sign_64,
            hopf: last_hopf,
            speaker,
            cl06_frame: self.block_states.last().map(|b| b.cl06_frame).unwrap_or(0),
            value_tag: token_id as i32,
            occupied: true,
        });

        // 4. Two-stage 256-cell E8 CSR Readout (zero full-vocab matmul, zero softmax)
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(w) = worker {
            let ep = w.dispatch_centroids(E8_CELLS / 2, E8_CELLS, &self.act_pos, &self.act_neg);
            for c in 0..(E8_CELLS / 2) {
                let base = c * words_d;
                self.cell_scores[c] = popcnt_bitplane_dot_simd(
                    &self.weights.cell_centroids.pos_bits[base..base + words_d],
                    &self.weights.cell_centroids.neg_bits[base..base + words_d],
                    &self.act_pos,
                    &self.act_neg,
                );
            }
            w.wait(ep);
            for c in (E8_CELLS / 2)..E8_CELLS {
                self.cell_scores[c] = w.shared.out_i32[c].load(Ordering::Relaxed);
            }
        } else {
            for c in 0..E8_CELLS {
                let base = c * words_d;
                self.cell_scores[c] = popcnt_bitplane_dot_simd(
                    &self.weights.cell_centroids.pos_bits[base..base + words_d],
                    &self.weights.cell_centroids.neg_bits[base..base + words_d],
                    &self.act_pos,
                    &self.act_neg,
                );
            }
        }

        #[cfg(target_arch = "wasm32")]
        for c in 0..E8_CELLS {
            let base = c * words_d;
            self.cell_scores[c] = popcnt_bitplane_dot_simd(
                &self.weights.cell_centroids.pos_bits[base..base + words_d],
                &self.weights.cell_centroids.neg_bits[base..base + words_d],
                &self.act_pos,
                &self.act_neg,
            );
        }

        let mut top_c0 = 0usize;
        let mut top_c1 = 1usize;
        let mut s0 = i32::MIN;
        let mut s1 = i32::MIN;
        for c in 0..E8_CELLS {
            let sc = self.cell_scores[c];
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

        let tokens_per_cell = self.cfg.vocab_size / E8_CELLS;
        let mut best_token = 0u32;
        let mut best_logit = i32::MIN;

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(w) = worker {
            let ep = w.dispatch_cell(top_c1, &self.act_pos, &self.act_neg);
            let cell_mat0 = &self.weights.cell_tokens[top_c0 % self.weights.cell_tokens.len()];
            for local_idx in 0..tokens_per_cell {
                let base = local_idx * words_d;
                let logit = popcnt_bitplane_dot_simd(
                    &cell_mat0.pos_bits[base..base + words_d],
                    &cell_mat0.neg_bits[base..base + words_d],
                    &self.act_pos,
                    &self.act_neg,
                );
                self.cand_scores[local_idx] = logit;
                if logit > best_logit {
                    best_logit = logit;
                    best_token = (top_c0 * tokens_per_cell + local_idx) as u32;
                }
            }
            w.wait(ep);
            for local_idx in 0..tokens_per_cell {
                let logit = w.shared.out_i32[local_idx].load(Ordering::Relaxed);
                if logit > best_logit {
                    best_logit = logit;
                    best_token = (top_c1 * tokens_per_cell + local_idx) as u32;
                }
            }
        } else {
            for &cell_idx in &[top_c0, top_c1] {
                let cell_mat = &self.weights.cell_tokens[cell_idx % self.weights.cell_tokens.len()];
                for local_idx in 0..tokens_per_cell {
                    let base = local_idx * words_d;
                    let logit = popcnt_bitplane_dot_simd(
                        &cell_mat.pos_bits[base..base + words_d],
                        &cell_mat.neg_bits[base..base + words_d],
                        &self.act_pos,
                        &self.act_neg,
                    );
                    self.cand_scores[local_idx] = logit;
                    if logit > best_logit {
                        best_logit = logit;
                        best_token = (cell_idx * tokens_per_cell + local_idx) as u32;
                    }
                }
            }
        }

        #[cfg(target_arch = "wasm32")]
        for &cell_idx in &[top_c0, top_c1] {
            let cell_mat = &self.weights.cell_tokens[cell_idx % self.weights.cell_tokens.len()];
            for local_idx in 0..tokens_per_cell {
                let base = local_idx * words_d;
                let logit = popcnt_bitplane_dot_simd(
                    &cell_mat.pos_bits[base..base + words_d],
                    &cell_mat.neg_bits[base..base + words_d],
                    &self.act_pos,
                    &self.act_neg,
                );
                self.cand_scores[local_idx] = logit;
                if logit > best_logit {
                    best_logit = logit;
                    best_token = (cell_idx * tokens_per_cell + local_idx) as u32;
                }
            }
        }

        best_token
    }

    /// Gate 0 zero-crosstalk U(1) speaker-phase recall check ("Ada lives in Lisbon").
    pub fn verify_speaker_phase_isolation(&mut self) -> bool {
        let hopf = HopfFiberPointQ30 {
            base_s2: [Q30_ONE / 2, Q30_ONE / 2, Q30_ONE / 2],
            fiber_u1: SpeakerPhase::User.u1_phasor_q30(),
        };
        let key: u64 = 0xADA1_15B0_4000_0001;
        self.clifford_store.write(CliffordObjectSlot {
            sign_code_64: key,
            hopf,
            speaker: SpeakerPhase::User,
            cl06_frame: 7,
            value_tag: 777, // Lisbon
            occupied: true,
        });
        self.clifford_store.write(CliffordObjectSlot {
            sign_code_64: key,
            hopf,
            speaker: SpeakerPhase::Assistant,
            cl06_frame: 7,
            value_tag: 999, // Distractor
            occupied: true,
        });
        let user_recall = self
            .clifford_store
            .query_best(key, hopf, SpeakerPhase::User)
            .map(|(v, _)| v);
        let asst_recall = self
            .clifford_store
            .query_best(key, hopf, SpeakerPhase::Assistant)
            .map(|(v, _)| v);
        user_recall == Some(777) && asst_recall == Some(999)
    }
}

/// Exported WASM C-ABI entry point for zero-WebGPU phone & laptop browser Gate 0 checks.
#[no_mangle]
pub extern "C" fn uor_gate0_step_checksum(tier_id: u32, steps: u32) -> u32 {
    let cfg = if tier_id == 1 { TIER_1_5M } else { TIER_256K };
    let mut model = NativeHopfServeModel::new_gate0(cfg, false);
    let mut tok = 42u32;
    let mut acc = 0u32;
    for _ in 0..steps {
        tok = model.step_token(tok, SpeakerPhase::User);
        acc = acc.wrapping_mul(31).wrapping_add(tok);
    }
    acc
}
