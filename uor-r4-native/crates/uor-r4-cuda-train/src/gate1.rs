//! Gate 1 v5 Pure Rust + CUDA SM_89 Native Trainer, Bigram Control & Full-Model Parity Verifier (UORL v4).
//!
//! Zero Python. Zero PyTorch. Zero `cudarc`. Zero NVRTC. Zero external crates.
//! - 3-Plane Signed-Magnitude INT4 bit-sliced activations ({-7..+7}) x 2-bit ternary weights ({-1,0,+1})
//! - 4-Tap causal integer shift-conv + multi-scale L=4 Spherical Harmonics (SH_MODES=4)
//! - Always-On Shared 2-Bit Expert + Top-2 H4 120-Icosian 2-Bit Experts
//! - Exact Full-Vocab (4,096) Readout via bottleneck `ro_proj` + `vocab_rows` + `vocab_bias_q8`
//!   (ZERO cell-routing bottleneck, ZERO atomic contention in backward, step-0 NLL ~8.4 near Uniform!)
//! - Built-in `--diag-bigram` 0-block Bigram Control proving zero-multiply readout expressiveness
//! - Honest Rung 1 gate satisfying BOTH L-009 (store wired into emitted token) & L-010 (store=OFF control)

use crate::cuda_driver::{CUdeviceptr, CUfunction, CUstream, CudaDriver, DeviceBuf};
use crate::p13_native::{
    commit_s3_native_adamw, export_wigner_d_params, launch_compact_win_raw,
    launch_hopf2i_ham_commit_lowstate_matrix, launch_hopf2i_ham_commit_matrix,
    launch_hopf2i_ham_init_lowstate_matrix, launch_hopf2i_ham_init_matrix,
    launch_hopf2i_ham_quantize_scratch, launch_hopf2i_ham_quantize_scratch_q15,
    launch_hopf2i_ham_resume_expand, launch_moe_2i2i_router_adamw,
    launch_s3_native_bwd, launch_s3_native_fwd, launch_s3_primary_bwd, launch_s3_primary_bwd_win,
    launch_s3_primary_fwd, launch_s3_primary_serving_fwd, launch_s3_wigner_contract_tables,
    launch_uor_addr4_commit_lowstate_matrix,
    launch_uor_addr4_commit_matrix, launch_uor_addr4_init_lowstate_matrix,
    launch_uor_addr4_init_matrix, launch_uor_addr4_resume_expand, launch_uor_addr_commit_matrix,
    launch_uor_addr_init_matrix, pack_slots_from_tile4_mats, split_tile4_planes_from_gpu,
    tile4_cb_aux_tables, engram_null_salt, CsrReadoutGpu, GpuEngram, GpuEngramSite,
    Hopf2IHamBlock, Hopf2IHamTables, MoE2I2IBlock, WignerDNullArg,
    MoE2I2IScratch, MoE2I2ITables, MtpGpu, P13Kernels, S3GradRoute, S3NativeBlock,
    S3NativeScratch, S3NativeTables, S3NullMode, UorAddr4Block, UorAddr4Tables, UorAddrBlock,
    UorAddrTables,
};
use std::path::Path;
use std::f64::consts::LN_2;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// The training step a --grad-compare line belongs to (printed as step=N).
static GC_STEP: AtomicUsize = AtomicUsize::new(1);
use uor_r4_core::model::{
    default_v5_expert_inter, default_v5_ro_dim, default_v5_shared_inter, eval_ngram_baselines,
    find_clean_prompt_start, forward_step_exact, forward_step_with_rep_penalty, quantize_gate_bias_q8,
    run_rung1_recall_suite, LearnedBlock, SimpleVocabDecoder, UorlV2Header, UorlV2Model,
    UorlV2State, UortDataset, ACT_PLANES, ASSOC_MODES_V11B, ASSOC_MODES_V6, CONV_TAPS, UORL_V8_VERSION,
};
use uor_r4_core::p2a_surprise::{select_surprise_windows, SurpriseSelectMode};
use uor_r4_core::p2b_growth::{HarmonicGrowthSchedule, MoE2I2IGrowthSchedule};
use uor_r4_core::p2c_opt_scan::lowstate_vram_bytes;
use uor_r4_core::p3_csr_distill::{
    build_csr_readout_from_vocab, decode_uord_packet, encode_uord_packet, parse_uord_manifest,
    refine_csr_centroids_supervised, write_uord_manifest, CsrReadoutParams, UordCandidate,
    UordPacket, UordShardEntry, UordShardManifest, UordTokenRecord,
};
use uor_r4_core::p3c_mtp_rlvr::{
    grpo_group_advantages, mtp_draft_tokens_exact, speculative_verify_step, MtpParams,
    MTP_MAX_HEADS, MTP_VERSION,
};
use uor_r4_core::s3_harmonics::{S3PrimaryBlockParams, S3PrimaryParams};
use uor_r4_core::stage3::{
    effective_active_blocks_3a, effective_active_blocks_3b, init_stage3a_w_q8,
    Stage3AParams, Stage3BCl06FrameSelector, Stage3BParams, STAGE3B_CL06_BYTES,
    STAGE3B_CL06_FRAMES,
};
use uor_r4_core::v9::Cl06Group;
use uor_r4_core::wigner_d::WignerDParams;
use uor_r4_core::stage3c::{
    addressable_params as s3c_addressable_params, MoE2I2IBlockParams, MoE2I2IParams,
    MOE_2I2I_ACTIVE_K, MOE_2I2I_MICRO_INTER, MOE_2I_SIZE, MOE_ROUTER_BIAS_CLAMP,
};
use uor_r4_core::tilebank::{B4_PERM, DEFAULT_TILE4_CODEBOOK_K, TILE4_ELEMS};
use uor_r4_core::v10::{
    sha256_hex, E8ExpertMatrix, Hopf2IHam2ExpertMatrix, UorAddrTile4Codebooks,
    UorAddrTile4ExpertMatrix, UorlV10Model, V10Manifest, V10RoutedExperts, V10_GROUP_SIZE,
    V10_HAM_GROUP_SIZE, V10_PARITY_SEED,
};
use uor_r4_core::weight_codes::Hopf2ICodebook;
use uor_r4_core::{SpeakerPhase, TernaryBitPlaneMatrix, TierConfig, E8_CELLS, SPHERICAL_HARMONICS_L4};

pub(crate) const GATE1_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/uor_r4_gate1.ptx"));
pub(crate) const GATE1_PTX_EXPORT: &str = GATE1_PTX;

#[derive(Clone, Debug)]
pub struct Gate1Config {
    pub tier: TierConfig,
    pub smoke_test: bool,
    pub diag_bigram: bool,
    pub freeze_blocks: bool,
    pub tokens_path: Option<String>,
    pub mask_path: Option<String>,
    pub tokenizer_path: Option<String>,
    pub out_path: String,
    pub resume_path: Option<String>,
    pub start_cursor: usize,
    pub max_tokens: Option<usize>,
    pub steps: usize,
    pub batch: usize,
    pub seq_len: usize,
    pub lr: f32,
    pub eval_every: usize,
    /// P0: rows start at turn starts drawn from a global shuffle (false = v19 sequential cursor).
    pub turn_aligned: bool,
    /// P0: global gradient-norm clip threshold (0 = off, v19 behaviour).
    pub clip_norm: f32,
    /// P0: linear warmup as a fraction of steps (0 = v19 rule, steps/20 clamped to 5..=150).
    pub warmup_frac: f32,
    /// P0: router-bias update every step from an EMA of expert load (false = v19 every-20-step rule).
    pub router_ema: bool,
    /// Training log interval (0 = v19 default: 5 in smoke tests, else 100).
    pub log_every: usize,
    /// P0 diagnostics (read-only): per-tensor gradient breakdown, carrier-gradient size and router
    /// score/bias stats every N steps (0 = off). Needs clip_norm > 0 for the per-tensor norms.
    pub diag_every: usize,
    /// Stop the loop after this step while keeping the LR schedule of `steps` (0 = run all steps).
    pub stop_at_step: usize,
    /// Weight code 3 only: steps at which a full v10 file is written to `OUT.stepN.uor-lut` (each a multiple of
    /// `eval_every`, so the file carries that step's val pass). Empty = none.
    pub save_steps: Vec<usize>,
    /// B1 check (training only): at step 1, every block also runs the old atomicAdd expert backward on a copy of its inputs
    /// and prints the relative L2 error and cosine of grad_up and grad_down, and the bit mismatches of d_carrier and d_gate_diff.
    pub grad_compare: bool,
    /// With grad_compare: compare at steps 1..=grad_compare_steps (default 1), each against the old kernels on that step's inputs.
    pub grad_compare_steps: usize,
    /// Rule 4 bake-off: routed-expert weight code (0 = v19 ternary, 1 = E8 2-level share-half,
    /// 2 = Hopf 2I 1-level). Codes 1 and 2 train on a dequantized f32 copy and export nothing.
    pub weight_code: i32,
    /// UORL v10 manifest `run` and `data` names (weight code 3 only).
    pub v10_run: Option<String>,
    pub v10_data: Option<String>,
    /// P1: exact temporal-mixer backward (conv factor 1.0 instead of 0.5, zero derivative where the
    /// forward's conv/mix +-512, v +-2048 and k/q +-256 clamps saturate). false = v19 kernel.
    pub carrier_exact_bwd: bool,
    /// P1: pre-block and mid-block RMS-norm backward scaled by 256 / rms(norm input) instead of ~1.
    /// false = v19 behaviour.
    pub norm_true_scale: bool,
    /// D97 (training-only): one-sided mid-norm penalty lambda * sum_blocks mean_rows max(0, 1 - rms_in/256)^2,
    /// rms_in = centered RMS of the mid-block norm input (x_norm + conv + mix). 0 = off (no kernel launched).
    pub mid_norm_penalty: f32,
    /// Training-only per-channel residual conv gain bound: after each w_conv commit, a channel with
    /// ||(1 + wc0, wc1, wc2, wc3)||_1 > G is rescaled to G (conv_l1_project_kernel). 0 = off (no kernel).
    pub conv_gain_max: f32,
    /// Memory-path init A/B: every block's w_sh_out set to this Q10 value at fresh init (model default 16),
    /// and w_sh_out committed with its own bound +-16384 instead of w_conv's +-2048. 0 = off.
    pub w_sh_out_init_q10: i32,
    /// Studio 14 Dec QKN memory A/B (training/probe only, not serialized): 0 = v10 memory (default, bit-identical);
    /// 1 = D1 content QK-Norm + pure decay; 2 = D2 content QK-Norm + rank-1 integer delta rule; 3 = S1; 4 = S2;
    /// 5 = V11-A (S2 with Q18 hmem, round-half-away decay, i32 saved hmem); 6 = V11-B (V11-A at 16 modes per head,
    /// tied keys, no W_q); 7 = V11-C (V11-B with the learned per-head write gate in w_attn_q);
    /// 8 = V11-D (V11-C with the Q10 /1024 per-head decays HEAD_DECAY_Q10_V11D);
    /// 9 = V11-E (V11-D with the cubic write gate beta_gate_q8_v11e);
    /// 10 = V11-F (V11-E with a learned per-head Q8 gate bias in w_sh_q[0..num_heads]). Needs
    /// --carrier-exact-bwd, no --resume.
    pub mem_mode: u8,
    /// Stage 3 ablation: override tier.num_blocks (for equal-FLOP flat baselines F8 / F9).
    pub num_blocks_override: Option<usize>,
    /// Option A (P6-B5A): override default_v5_shared_inter(&cfg) (multiple of 64, <= 4096).
    pub shared_inter_override: Option<usize>,
    /// Stage 3A: spatial causal threshold gate after `stage3a_split_block` blocks (0 = off).
    pub stage3a_split_block: usize,
    pub stage3a_target_frac: f32,
    pub stage3a_random: bool,
    /// Stage 3B: Temporal R4-on-R4 `(n_low, n_up, n_post)` layout + chunk stride (None = off).
    pub stage3b_layout: Option<(usize, usize, usize)>,
    pub stage3b_stride: usize,
    pub stage3b_cl06: bool,
    pub stage3b_cl06_null: i32,
    /// Pillar 1 SM 8.9 Tensor-Core acceleration for projection & shared-expert backward hotspots.
    pub tc_trunk: bool,
    /// Pillar 3 native S^3 9-class spherical harmonics + trainable Lie rotor + Kuramoto clock.
    pub s3_harmonics_native: bool,
    pub s3_primary: bool,
    pub s3_bandlimit: usize,
    pub s3_null: S3NullMode,
    pub s3_grad_route: S3GradRoute,
    pub s3_grow_sched: HarmonicGrowthSchedule,
    pub s3_sobolev: bool,
    pub wigner_d: bool,
    pub wigner_d_null: WignerDNullArg,
    pub hopf_fibre_mode: i32,
    /// Stage 3C: UOR-ADDR `8x8` tile codebook size (`K in 16..=65536`, default `1024`) + `2I x 2I` ultra-sparse MoE.
    pub uor_addr_tiles: usize,
    pub uor_addr4_cb_lr_mult: f32,
    pub uor_addr4_cb_wd: f32,
    pub moe_2i2i: bool,
    pub moe_2i2i_grow_sched: MoE2I2IGrowthSchedule,
    pub moe_2i2i_lr_mult: f32,
    /// Phase 2 / P2-A: Surprise-gated window-compacted backward (`1.0` = OFF).
    pub surprise_bwd_keep: f32,
    pub surprise_bwd_win: usize,
    pub surprise_bwd_random: bool,
    pub surprise_force_compact: bool,
    /// Phase 2 / P2-C: 2-pass exact chunkwise-parallel V11-F backward scan (`W=256`) + `4.77x` low-state optimizer.
    pub chunk_bwd_scan: bool,
    pub opt_low_state: bool,
    /// Phase 3 / P3-B: Arbitrary vocab (`4096..65536`), `256`-cell CSR readout build/attach, & sparse top-K `UORD` distillation.
    pub vocab_size_override: Option<usize>,
    pub build_csr_topk: Option<usize>,
    pub distill_uord: Option<String>,
    pub distill_alpha: f32,
    pub distill_temp: f32,
    /// Phase 3 / P3-C + P3-D: Multi-Token Prediction (`1..=4`), supervised CSR centroids, and GRPO RLVR.
    pub mtp_heads: usize,
    pub train_csr_centroids: bool,
    pub rlvr_rollouts: Option<String>,
    pub rlvr_kl_beta: f32,
    pub rlvr_replay_data: Option<String>,
    pub rlvr_replay_every: usize,
    pub rlvr_neg_scale: f32,
    /// Phase 6B-1: bypass `ro_proj` bottleneck (`ro_dim = d_model`, `V10_FLAG_DIRECT_READOUT`).
    pub direct_readout: bool,
    /// Phase 6B-2a: initialize `d=2048, ro_dim=2048` weights from FWHT-rotated Qwen4 bundle.
    pub init_qwen4_bundle: Option<String>,
    /// Phase 6B-2a: skip `embed`, `vocab_rows`, and `vocab_bias` AdamW commits for the first N steps.
    pub freeze_embed_readout_steps: usize,
    /// Mechanism 11 / Tier-A Engram prime-modulus N-gram lookup (`V10_FLAG_ENGRAM`).
    pub engram_on: bool,
    pub engram_rows: usize,
    pub engram_sites: Vec<usize>,
    pub engram_null_perm: bool,
    pub engram_lr_mult: f32,
    /// Mechanism 10: L2-optimal group scale selection inside Tile4 quantizer.
    pub tile4_l2_scale: bool,
}

pub fn default_smoke_config(tier: TierConfig, out_path: &str) -> Gate1Config {
    Gate1Config {
        tier,
        smoke_test: true,
        diag_bigram: false,
        freeze_blocks: false,
        tokens_path: None,
        mask_path: None,
        tokenizer_path: None,
        out_path: out_path.to_string(),
        resume_path: None,
        start_cursor: 0,
        max_tokens: None,
        steps: 10,
        batch: 2,
        seq_len: 64,
        lr: 0.0020,
        eval_every: 10,
        turn_aligned: false,
        clip_norm: 1e30,
        warmup_frac: 0.0,
        router_ema: false,
        log_every: 10,
        diag_every: 0,
        stop_at_step: 0,
        save_steps: Vec::new(),
        grad_compare: false,
        grad_compare_steps: 1,
        weight_code: 3,
        carrier_exact_bwd: true,
        norm_true_scale: true,
        mid_norm_penalty: 4.0,
        conv_gain_max: 1.20,
        w_sh_out_init_q10: 2048,
        mem_mode: 10,
        v10_run: None,
        v10_data: None,
        num_blocks_override: None,
        shared_inter_override: None,
        stage3a_split_block: 0,
        stage3a_target_frac: 1.0,
        stage3a_random: false,
        stage3b_layout: None,
        stage3b_stride: 4,
        stage3b_cl06: false,
        stage3b_cl06_null: 0,
        tc_trunk: true,
        s3_harmonics_native: false,
        s3_primary: false,
        s3_bandlimit: 8,
        s3_null: S3NullMode::None,
        s3_grad_route: S3GradRoute::All,
        s3_grow_sched: HarmonicGrowthSchedule::disabled(),
        s3_sobolev: false,
        wigner_d: false,
        wigner_d_null: WignerDNullArg::None,
        hopf_fibre_mode: 0,
        uor_addr_tiles: 32,
        uor_addr4_cb_lr_mult: 24.0,
        uor_addr4_cb_wd: 0.05,
        moe_2i2i: false,
        moe_2i2i_grow_sched: MoE2I2IGrowthSchedule::disabled(),
        moe_2i2i_lr_mult: 1.0,
        surprise_bwd_keep: 1.0,
        surprise_bwd_win: 64,
        surprise_bwd_random: false,
        surprise_force_compact: false,
        chunk_bwd_scan: false,
        opt_low_state: false,
        vocab_size_override: None,
        build_csr_topk: None,
        distill_uord: None,
        distill_alpha: 0.0,
        distill_temp: 1.0,
        mtp_heads: 0,
        train_csr_centroids: false,
        rlvr_rollouts: None,
        rlvr_kl_beta: 0.05,
        rlvr_replay_data: None,
        rlvr_replay_every: 0,
        rlvr_neg_scale: 1.0,
        direct_readout: false,
        init_qwen4_bundle: None,
        freeze_embed_readout_steps: 0,
        engram_on: false,
        engram_rows: 16384,
        engram_sites: Vec::new(),
        engram_null_perm: false,
        engram_lr_mult: 4.0,
        tile4_l2_scale: false,
    }
}

fn read_f32_file_exact(path: &std::path::Path, expected_elems: usize) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let raw = std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let expected_bytes = expected_elems * 4;
    if raw.len() != expected_bytes {
        return Err(format!(
            "size mismatch on {}: got {} bytes ({} f32), expected {} bytes ({} f32)",
            path.display(),
            raw.len(),
            raw.len() / 4,
            expected_bytes,
            expected_elems
        )
        .into());
    }
    let mut out = Vec::with_capacity(expected_elems);
    for ch in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn normalize_rms_inplace(v: &mut [f32], target_rms: f32) -> f32 {
    let s2: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let rms = (s2 / (v.len().max(1) as f64)).sqrt() as f32;
    let sc = if rms > 1e-8 { target_rms / rms } else { 0.0 };
    for x in v.iter_mut() {
        *x *= sc;
    }
    rms
}

fn quantize_f32_to_ternary_with_shadow(
    w: &[f32],
    rows: usize,
    cols: usize,
    target_mean_q15: f32,
    max_q15: i16,
) -> (TernaryBitPlaneMatrix, Vec<f32>) {
    assert_eq!(w.len(), rows * cols);
    let wpr = (cols + 63) / 64;
    let mut am_rows = vec![0.0f64; rows];
    let mut am_sum_all = 0.0f64;
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let s: f64 = row.iter().map(|&x| (x as f64).abs()).sum();
        let am = (s / (cols.max(1) as f64)).max(1e-8);
        am_rows[r] = am;
        am_sum_all += am;
    }
    let am_mean = (am_sum_all / (rows.max(1) as f64)).max(1e-8);
    let mult = ((target_mean_q15 as f64) / 512.0) / am_mean;

    let mut pos_bits = vec![0u64; rows * wpr];
    let mut neg_bits = vec![0u64; rows * wpr];
    let mut row_scale_q15 = vec![1i16; rows];
    let mut shadow = vec![0.0f32; rows * cols];

    for r in 0..rows {
        let am_scaled = am_rows[r] * mult;
        let thr = (0.5 * am_scaled) as f32;
        let q15 = (am_scaled * 512.0).round().clamp(1.0, max_q15 as f64) as i16;
        row_scale_q15[r] = q15;
        let rbase = r * wpr;
        let sbase = r * cols;
        for c in 0..cols {
            let v = (w[sbase + c] as f64 * mult) as f32;
            shadow[sbase + c] = v;
            if v > thr {
                pos_bits[rbase + (c >> 6)] |= 1u64 << (c & 63);
            } else if v < -thr {
                neg_bits[rbase + (c >> 6)] |= 1u64 << (c & 63);
            }
        }
    }

    (
        TernaryBitPlaneMatrix {
            rows,
            cols,
            words_per_row: wpr,
            pos_bits,
            neg_bits,
            row_scale_q15,
        },
        shadow,
    )
}

#[inline]
fn arg_ptr<T>(v: &mut T) -> *mut c_void {
    (v as *mut T) as *mut c_void
}

/// Launch shape (grid, block) of every QKN memory kernel (hopf_qkn_seq_fwd/bwd*), for the trainer and both checks.
/// One block per (row, head) and one thread per channel of the head. The kernels hold two warps of shared sums.
pub fn qkn_launch_dims(batch: usize, d_model: usize, num_heads: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let d_head = d_model / num_heads;
    assert!(d_model % num_heads == 0 && (d_head == 32 || d_head == 64), "QKN memory kernels need d_head 32 or 64 (got {d_head})");
    ((batch as u32, num_heads as u32, 1), (d_head as u32, 1, 1))
}

/// Temporal mixer forward: hopf_sh_seq_fwd_kernel at mem_mode 0 (the v10 path, unchanged), else
/// hopf_qkn_seq_fwd_kernel with the same leading parameters plus `kq_r` (nullable) and the mode.
unsafe fn launch_mixer_fwd(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    params: &mut [*mut c_void],
    kq_r: *mut c_void,
    batch: usize,
    d_model: usize,
    num_heads: usize,
) -> Result<(), String> {
    if k.mem_mode == 0 {
        drv.launch(k.hopf_sh_fwd, (batch as u32, 1, 1), (d_model as u32, 1, 1), 0, params)
    } else {
        let mut mm = k.mem_mode;
        let mut p: Vec<*mut c_void> = params.to_vec();
        p.push(kq_r);
        p.push(arg_ptr(&mut mm));
        let (grid, block) = qkn_launch_dims(batch, d_model, num_heads);
        drv.launch(k.hopf_qkn_fwd, grid, block, 0, &mut p)
    }
}

/// Studio 14 Dec QKN A/B: per-block RMS of each causal-conv tap (Q10 -> float; wc1 = the 1-step shift tap).
fn log_wc_rms(drv: &CudaDriver, blocks: &[GpuBlock<'_>], d: usize, step: usize) -> Result<(), String> {
    let mut parts = Vec::with_capacity(blocks.len());
    for (bi, gb) in blocks.iter().enumerate() {
        let w = drv.dtoh_copy(&gb.w_conv)?;
        let r: Vec<String> = (0..4)
            .map(|tp| {
                let s: f64 = w[tp * d..(tp + 1) * d].iter().map(|&x| (x as f64 / 1024.0).powi(2)).sum();
                format!("{:.4}", (s / d as f64).sqrt())
            })
            .collect();
        parts.push(format!("b{bi} {}", r.join("/")));
    }
    println!("[WCONV step={step:5}] RMS wc0/wc1/wc2/wc3 per block: {}", parts.join(" | "));
    Ok(())
}

/// B1: routes per bucketing chunk (one thread per chunk in the count and scatter kernels).
const ROUTE_CHUNK: usize = 256;

/// B1 scratch: per-route GEMM rows and the stable expert buckets of the routes.
struct B1Bufs<'a> {
    gd_rows: DeviceBuf<'a, f32>,
    gu_rows: DeviceBuf<'a, f32>,
    hq_rows: DeviceBuf<'a, f32>,
    counts: DeviceBuf<'a, i32>,
    starts: DeviceBuf<'a, i32>,
    perm: DeviceBuf<'a, i32>,
    // B2(e): per-route rows of the bucketed prep (unmasked dhid, the rdot terms, the s_din sums).
    dhid_rows: DeviceBuf<'a, f32>,
    rd_rows: DeviceBuf<'a, f32>,
    din_rows: DeviceBuf<'a, f32>,
}

/// B1 routed-expert backward for weight codes 1-3. `ebwd_params` are the old kernel's 18 leading parameters (the grad_up
/// and grad_down slots are ignored); `up_deq`/`down_deq` follow. B2(e): the prep runs over the expert buckets
/// (exbwd_p1/p2 tiles, then h4_experts_bwd_combine_kernel per token) and writes d_carrier and d_gate_diff exactly as
/// h4_routed_experts_bwd_deq_kernel does, and the GEMM rows exactly as h4_routed_experts_bwd_deq_prep_kernel; then two grouped GEMMs over the expert buckets
/// (launch_route_buckets, run earlier for this block) store grad_down [ne][d][inter] and grad_up [ne][inter][d].
#[allow(clippy::too_many_arguments)]
unsafe fn launch_expert_bwd_b1(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    ebwd_params: &[*mut c_void],
    up_deq: *mut c_void,
    down_deq: *mut c_void,
    act_i8: *mut c_void,
    grad_up: *mut c_void,
    grad_down: *mut c_void,
    bb: &mut B1Bufs<'_>,
    n_tok: usize,
    d: usize,
    inter: usize,
    ne: usize,
) -> Result<(), String> {
    let (mut d_i, mut inter_i) = (d as i32, inter as i32);
    let mut p1 = [
        ebwd_params[11], down_deq, bb.perm.as_param(), bb.starts.as_param(), ebwd_params[1], ebwd_params[3],
        bb.gu_rows.as_param(), bb.hq_rows.as_param(), bb.dhid_rows.as_param(), bb.rd_rows.as_param(),
        arg_ptr(&mut d_i), arg_ptr(&mut inter_i),
    ];
    drv.launch(k.exbwd_p1, (ne as u32, (inter / 64) as u32, 1), (256, 1, 1), 0, &mut p1)?;
    let (mut d_j, mut inter_j) = (d as i32, inter as i32);
    let mut p2 = [
        bb.dhid_rows.as_param(), up_deq, bb.perm.as_param(), bb.starts.as_param(), bb.din_rows.as_param(),
        arg_ptr(&mut d_j), arg_ptr(&mut inter_j),
    ];
    drv.launch(k.exbwd_p2, (ne as u32, (d / 64) as u32, 1), (256, 1, 1), 0, &mut p2)?;
    let mut pc = [
        ebwd_params[10], ebwd_params[11], ebwd_params[14], ebwd_params[3], bb.rd_rows.as_param(), bb.din_rows.as_param(),
        bb.gd_rows.as_param(), ebwd_params[15], ebwd_params[16], ebwd_params[17],
    ];
    drv.launch(k.exbwd_combine, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pc)?;
    let ne_i = ne as i32;
    gemm_expert_grads_on_stream(drv, k, act_i8, grad_up, grad_down, bb, d, inter, ne_i, null_mut())
}

/// B3(b): prep half of launch_expert_bwd_b1 (exbwd_p1 + exbwd_p2 + exbwd_combine on stream 0).
#[allow(clippy::too_many_arguments)]
unsafe fn launch_expert_bwd_b1_prep(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    ebwd_params: &[*mut c_void],
    up_deq: *mut c_void,
    down_deq: *mut c_void,
    bb: &mut B1Bufs<'_>,
    d: usize,
    inter: usize,
    n_tok: usize,
    ne: usize,
) -> Result<(), String> {
    let (mut d_i, mut inter_i) = (d as i32, inter as i32);
    let mut p1 = [
        ebwd_params[11], down_deq, bb.perm.as_param(), bb.starts.as_param(), ebwd_params[1], ebwd_params[3],
        bb.gu_rows.as_param(), bb.hq_rows.as_param(), bb.dhid_rows.as_param(), bb.rd_rows.as_param(),
        arg_ptr(&mut d_i), arg_ptr(&mut inter_i),
    ];
    drv.launch(k.exbwd_p1, (ne as u32, (inter / 64) as u32, 1), (256, 1, 1), 0, &mut p1)?;
    let (mut d_j, mut inter_j) = (d as i32, inter as i32);
    let mut p2 = [
        bb.dhid_rows.as_param(), up_deq, bb.perm.as_param(), bb.starts.as_param(), bb.din_rows.as_param(),
        arg_ptr(&mut d_j), arg_ptr(&mut inter_j),
    ];
    drv.launch(k.exbwd_p2, (ne as u32, (d / 64) as u32, 1), (256, 1, 1), 0, &mut p2)?;
    let mut pc = [
        ebwd_params[10], ebwd_params[11], ebwd_params[14], ebwd_params[3], bb.rd_rows.as_param(), bb.din_rows.as_param(),
        bb.gd_rows.as_param(), ebwd_params[15], ebwd_params[16], ebwd_params[17],
    ];
    drv.launch(k.exbwd_combine, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pc)?;
    Ok(())
}

/// Stable expert buckets of this block's routes (count, scan, scatter): `perm` lists the routes m = 2n + k of each expert in
/// increasing m, `starts[e]..starts[e+1]` is expert e's range. Used by the B1 expert GEMMs and the B2 router gradient.
unsafe fn launch_route_buckets_r(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    expert_ids: *mut c_void,
    bb: &mut B1Bufs<'_>,
    r_routes: usize,
    ne: usize,
) -> Result<(), String> {
    let (mut r_i, mut chunk_i, mut ne_i) = (r_routes as i32, ROUTE_CHUNK as i32, ne as i32);
    let n_chunks = r_routes.div_ceil(ROUTE_CHUNK);
    let mut nch_i = n_chunks as i32;
    let cgrid = (n_chunks.div_ceil(128) as u32, 1, 1);
    let mut pc = [expert_ids, arg_ptr(&mut r_i), arg_ptr(&mut chunk_i), arg_ptr(&mut ne_i), bb.counts.as_param()];
    drv.launch(k.route_count, cgrid, (128, 1, 1), 0, &mut pc)?;
    let mut ps = [bb.counts.as_param(), arg_ptr(&mut nch_i), arg_ptr(&mut ne_i), bb.starts.as_param()];
    drv.launch(k.route_scan, (1, 1, 1), (256, 1, 1), 0, &mut ps)?;
    let mut pt = [expert_ids, arg_ptr(&mut r_i), arg_ptr(&mut chunk_i), arg_ptr(&mut ne_i), bb.counts.as_param(), bb.starts.as_param(), bb.perm.as_param()];
    drv.launch(k.route_scatter, cgrid, (128, 1, 1), 0, &mut pt)?;
    Ok(())
}

unsafe fn launch_route_buckets(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    expert_ids: *mut c_void,
    bb: &mut B1Bufs<'_>,
    n_tok: usize,
    ne: usize,
) -> Result<(), String> {
    launch_route_buckets_r(drv, k, expert_ids, bb, 2 * n_tok, ne)
}

/// The two B1 grouped GEMMs over the expert buckets (launch_route_buckets must have run for this block).
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_expert_grads_on_stream(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    act_i8: *mut c_void,
    grad_up: *mut c_void,
    grad_down: *mut c_void,
    bb: &mut B1Bufs<'_>,
    d: usize,
    inter: usize,
    ne_i: i32,
    stream: CUstream,
) -> Result<(), String> {
    let ne = ne_i as usize;
    let null_ptr: CUdeviceptr = 0;
    // grad_down[e][i][r] = sum_m gd_rows[m][i] * hq_rows[m][r]
    let (mut act0, mut pd, mut qd) = (0i32, d as i32, inter as i32);
    let mut pg = [
        bb.gd_rows.as_param(), bb.hq_rows.as_param(), null_param(&null_ptr), arg_ptr(&mut act0),
        bb.perm.as_param(), bb.starts.as_param(), grad_down, arg_ptr(&mut pd), arg_ptr(&mut qd),
    ];
    drv.launch_on_stream(k.expert_gemm, (((d / 64) * (inter / 64)) as u32, ne as u32, 1), (256, 1, 1), 0, stream, &mut pg)?;
    // grad_up[e][r][j] = sum_m gu_rows[m][r] * act_i8[m >> 1][j] / 3
    let (mut act1, mut pu, mut qu) = (1i32, inter as i32, d as i32);
    let mut pg2 = [
        bb.gu_rows.as_param(), null_param(&null_ptr), act_i8, arg_ptr(&mut act1),
        bb.perm.as_param(), bb.starts.as_param(), grad_up, arg_ptr(&mut pu), arg_ptr(&mut qu),
    ];
    drv.launch_on_stream(k.expert_gemm, (((inter / 64) * (d / 64)) as u32, ne as u32, 1), (256, 1, 1), 0, stream, &mut pg2)?;
    Ok(())
}

/// B2(a) or `--tc-trunk` INT8 Tensor Core: `grad[p][q]` for the first `p_rows` rows of a projection gradient (row stride of `d_act` is `lda`), q < d_model.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_seqred_proj(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    p13: Option<&P13Kernels>,
    d_act: *mut c_void,
    act_i8: *mut c_void,
    grad_buf: &mut DeviceBuf<'_, f32>,
    n_tok: usize,
    d: usize,
    lda: usize,
    p_rows: usize,
) -> Result<(), String> {
    if let Some(pk) = p13 {
        drv.zero_buf(grad_buf)?;
        let split_k: usize = if n_tok >= 4096 { if p_rows <= 64 { 32 } else { 8 } } else { 1 };
        let (mut n_i, mut d_i, mut lda_i, mut p_i) = (n_tok as i32, d as i32, lda as i32, p_rows as i32);
        let mut pp = [d_act, act_i8, grad_buf.as_param(), arg_ptr(&mut n_i), arg_ptr(&mut d_i), arg_ptr(&mut lda_i), arg_ptr(&mut p_i)];
        return drv.launch(
            pk.tc_seqred_proj,
            (p_rows.div_ceil(32) as u32, d.div_ceil(64) as u32, split_k as u32),
            (128, 1, 1),
            0,
            &mut pp,
        );
    }
    let (mut n_i, mut d_i, mut lda_i, mut p_i) = (n_tok as i32, d as i32, lda as i32, p_rows as i32);
    let mut pp = [d_act, act_i8, grad_buf.as_param(), arg_ptr(&mut n_i), arg_ptr(&mut d_i), arg_ptr(&mut lda_i), arg_ptr(&mut p_i)];
    let (f, g) = seqred_pick(k.seqred_proj, k.seqred_proj32, p_rows, d);
    drv.launch(f, (g, 1, 1), (256, 1, 1), 0, &mut pp)
}

/// B2(a) tile choice: the 64 x 64 kernel when it fills the GPU (>= 128 blocks), else the 32 x 32 one. Returns the kernel and its grid.
fn seqred_pick(f64_: CUfunction, f32_: CUfunction, p: usize, q: usize) -> (CUfunction, u32) {
    let b64 = p.div_ceil(64) * q.div_ceil(64);
    if b64 >= 128 { (f64_, b64 as u32) } else { (f32_, (p.div_ceil(32) * q.div_ceil(32)) as u32) }
}

/// B2(b) scratch for the int8 expert forward (one set, reused block by block).
struct FwdI8Bufs<'a> {
    up_w8: DeviceBuf<'a, i8>,
    down_w8: DeviceBuf<'a, i8>,
    hq8: DeviceBuf<'a, i8>,
    contrib: DeviceBuf<'a, i32>,
    bad: DeviceBuf<'a, i32>,
}

/// B2(b): the v10 routed-expert forward of one block. `exp_params` are h4_routed_experts_fwd_e8v10_kernel's 25 parameters
/// (index 16 carriers, 18 saved_hidden, 23 up_deq, 24 down_deq). Buckets the routes, factors the decoded weights into
/// G x int8 (pack), runs the up and down products per expert on tensor cores, then the per-token combine (shared expert,
/// routed contributions, carrier update).
#[allow(clippy::too_many_arguments)]
unsafe fn launch_expert_fwd_i8(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    exp_params: &[*mut c_void],
    act_i8: *mut c_void,
    up_g: *mut c_void,
    down_g: *mut c_void,
    bb: &mut B1Bufs<'_>,
    fb: &mut FwdI8Bufs<'_>,
    n_tok: usize,
    d: usize,
    inter: usize,
    ne: usize,
) -> Result<(), String> {
    launch_route_buckets(drv, k, exp_params[2], bb, n_tok, ne)?;
    let total = ne * inter * d;
    let mut tot_i = total as i64;
    let pgrid = (total.div_ceil(256) as u32, 1, 1);
    let mut pp = [exp_params[23], up_g, fb.up_w8.as_param(), arg_ptr(&mut tot_i), fb.bad.as_param()];
    drv.launch(k.e8v10_pack_i8, pgrid, (256, 1, 1), 0, &mut pp)?;
    let mut pp2 = [exp_params[24], down_g, fb.down_w8.as_param(), arg_ptr(&mut tot_i), fb.bad.as_param()];
    drv.launch(k.e8v10_pack_i8, pgrid, (256, 1, 1), 0, &mut pp2)?;
    let (mut inter_i, mut d_i) = (inter as i32, d as i32);
    let mut pu = [
        act_i8, fb.up_w8.as_param(), up_g, bb.perm.as_param(), bb.starts.as_param(), exp_params[18], fb.hq8.as_param(),
        arg_ptr(&mut inter_i), arg_ptr(&mut d_i),
    ];
    drv.launch(k.expert_fwd_up_i8, (ne as u32, (inter / 64) as u32, 1), (128, 1, 1), 0, &mut pu)?;
    let (mut d_j, mut inter_j) = (d as i32, inter as i32);
    let mut pd = [
        fb.hq8.as_param(), fb.down_w8.as_param(), down_g, bb.perm.as_param(), bb.starts.as_param(), exp_params[3],
        fb.contrib.as_param(), arg_ptr(&mut d_j), arg_ptr(&mut inter_j),
    ];
    drv.launch(k.expert_fwd_down_i8, (ne as u32, (d / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
    let mut pc = exp_params.to_vec();
    pc.push(fb.contrib.as_param());
    drv.launch(k.experts_combine_e8v10, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pc)
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_hopf2i_ham_fwd_i8(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    pk: &P13Kernels,
    exp_params: &[*mut c_void],
    act_i8: *mut c_void,
    hb: &mut Hopf2IHamBlock<'_>,
    bb: &mut B1Bufs<'_>,
    fb: &mut FwdI8Bufs<'_>,
    n_tok: usize,
    d: usize,
    inter: usize,
    ne: usize,
) -> Result<(), String> {
    launch_route_buckets(drv, k, exp_params[2], bb, n_tok, ne)?;
    let (mut inter_i, mut d_i) = (inter as i32, d as i32);
    let mut pu = [
        act_i8,
        hb.up_w8_a.as_param(),
        hb.up_w8_b.as_param(),
        hb.up_g.as_param(),
        bb.perm.as_param(),
        bb.starts.as_param(),
        exp_params[18],
        fb.hq8.as_param(),
        arg_ptr(&mut inter_i),
        arg_ptr(&mut d_i),
    ];
    drv.launch(pk.hopf2i_ham_fwd_i8_up, (ne as u32, (inter / 64) as u32, 1), (128, 1, 1), 0, &mut pu)?;
    let (mut d_j, mut inter_j) = (d as i32, inter as i32);
    let mut pd = [
        fb.hq8.as_param(),
        hb.down_w8_a.as_param(),
        hb.down_w8_b.as_param(),
        hb.down_g.as_param(),
        bb.perm.as_param(),
        bb.starts.as_param(),
        exp_params[3],
        fb.contrib.as_param(),
        arg_ptr(&mut d_j),
        arg_ptr(&mut inter_j),
    ];
    drv.launch(pk.hopf2i_ham_fwd_i8_down, (ne as u32, (d / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
    let mut pc = exp_params.to_vec();
    pc.push(fb.contrib.as_param());
    drv.launch(k.experts_combine_e8v10, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pc)
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_uor_addr_fwd_i8(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    pk: &P13Kernels,
    exp_params: &[*mut c_void],
    act_i8: *mut c_void,
    ub: &mut UorAddrBlock<'_>,
    bb: &mut B1Bufs<'_>,
    fb: &mut FwdI8Bufs<'_>,
    n_tok: usize,
    d: usize,
    inter: usize,
    ne: usize,
) -> Result<(), String> {
    launch_route_buckets(drv, k, exp_params[2], bb, n_tok, ne)?;
    let (mut inter_i, mut d_i) = (inter as i32, d as i32);
    let mut pu = [
        act_i8,
        ub.up_w8.as_param(),
        ub.up_g.as_param(),
        bb.perm.as_param(),
        bb.starts.as_param(),
        exp_params[18],
        fb.hq8.as_param(),
        arg_ptr(&mut inter_i),
        arg_ptr(&mut d_i),
    ];
    drv.launch(pk.uor_addr_fwd_i8_up, (ne as u32, (inter / 64) as u32, 1), (128, 1, 1), 0, &mut pu)?;
    let (mut d_j, mut inter_j) = (d as i32, inter as i32);
    let mut pd = [
        fb.hq8.as_param(),
        ub.down_w8.as_param(),
        ub.down_g.as_param(),
        bb.perm.as_param(),
        bb.starts.as_param(),
        exp_params[3],
        fb.contrib.as_param(),
        arg_ptr(&mut d_j),
        arg_ptr(&mut inter_j),
    ];
    drv.launch(pk.uor_addr_fwd_i8_down, (ne as u32, (d / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
    let mut pc = exp_params.to_vec();
    pc.push(fb.contrib.as_param());
    drv.launch(k.experts_combine_e8v10, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pc)
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_uor_addr4_fwd_i8(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    pk: &P13Kernels,
    exp_params: &[*mut c_void],
    act_i8: *mut c_void,
    ub: &mut UorAddr4Block<'_>,
    bb: &mut B1Bufs<'_>,
    fb: &mut FwdI8Bufs<'_>,
    n_tok: usize,
    d: usize,
    inter: usize,
    ne: usize,
) -> Result<(), String> {
    launch_route_buckets(drv, k, exp_params[2], bb, n_tok, ne)?;
    let (mut inter_i, mut d_i) = (inter as i32, d as i32);
    let mut pu = [
        act_i8,
        ub.up_w8.as_param(),
        ub.up_g.as_param(),
        bb.perm.as_param(),
        bb.starts.as_param(),
        exp_params[18],
        fb.hq8.as_param(),
        arg_ptr(&mut inter_i),
        arg_ptr(&mut d_i),
    ];
    drv.launch(pk.uor_addr4_fwd_i8_up, (ne as u32, (inter / 64) as u32, 1), (128, 1, 1), 0, &mut pu)?;
    let (mut d_j, mut inter_j) = (d as i32, inter as i32);
    let mut pd = [
        fb.hq8.as_param(),
        ub.down_w8.as_param(),
        ub.down_g.as_param(),
        bb.perm.as_param(),
        bb.starts.as_param(),
        exp_params[3],
        fb.contrib.as_param(),
        arg_ptr(&mut d_j),
        arg_ptr(&mut inter_j),
    ];
    drv.launch(pk.uor_addr4_fwd_i8_down, (ne as u32, (d / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
    let mut pc = exp_params.to_vec();
    pc.push(fb.contrib.as_param());
    drv.launch(k.experts_combine_e8v10, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pc)
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_moe_2i2i_fwd(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    pk: &P13Kernels,
    m_tbl: &mut MoE2I2ITables<'_>,
    mb: &mut MoE2I2IBlock<'_>,
    ms: &mut MoE2I2IScratch<'_>,
    gb: &mut GpuBlock<'_>,
    mut uor4_b: Option<&mut UorAddr4Block<'_>>,
    mut uor_b: Option<&mut UorAddrBlock<'_>>,
    mut hopf_b: Option<&mut Hopf2IHamBlock<'_>>,
    bb: &mut B1Bufs<'_>,
    fb: &mut FwdI8Bufs<'_>,
    cur_car: *mut c_void,
    n_tok: usize,
    d: usize,
    s_inter: usize,
    count_hits: bool,
    c_base_q15: i32,
    c_delta_q15: i32,
) -> Result<(), String> {
    let null_ptr: CUdeviceptr = 0;
    let (mut n_i, mut d_i, mut s_i) = (n_tok as i32, d as i32, s_inter as i32);
    let (mut cbq_i, mut cdq_i) = (c_base_q15, c_delta_q15);
    let base_only = c_delta_q15 == 0;
    let grid_e: u32 = if base_only { 120 } else { 240 };
    let mut rp = [
        null_param(&null_ptr),
        gb.saved_act_i8.as_param(),
        mb.w_r1.as_param(),
        mb.w_r2.as_param(),
        mb.b1.as_param(),
        mb.b2.as_param(),
        mb.pair_i1.as_param(),
        mb.pair_i2.as_param(),
        mb.aff_f32.as_param(),
        mb.w_f32.as_param(),
        mb.w_q15.as_param(),
        mb.expert_ids240.as_param(),
        mb.w_q15_240.as_param(),
        if count_hits { mb.counts_1.as_param() } else { null_param(&null_ptr) },
        if count_hits { mb.counts_2.as_param() } else { null_param(&null_ptr) },
        arg_ptr(&mut n_i),
        arg_ptr(&mut d_i),
    ];
    drv.launch(pk.moe_2i2i_route, (n_tok.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut rp)?;
    launch_route_buckets_r(drv, k, mb.expert_ids240.as_param(), bb, 12 * n_tok, 240)?;

    let mut inter_i = MOE_2I2I_MICRO_INTER as i32;
    let mut d_u = d as i32;
    if let Some(ref mut u4) = uor4_b {
        let mut pu = [
            gb.saved_act_i8.as_param(),
            u4.up_w8.as_param(),
            u4.up_g.as_param(),
            bb.perm.as_param(),
            bb.starts.as_param(),
            ms.u_raw_i64.as_param(),
            arg_ptr(&mut inter_i),
            arg_ptr(&mut d_u),
        ];
        drv.launch(pk.moe_2i2i_uor_addr4_up_raw, (grid_e, 1, 1), (128, 1, 1), 0, &mut pu)?;
    } else if let Some(ref mut ub) = uor_b {
        let mut pu = [
            gb.saved_act_i8.as_param(),
            ub.up_w8.as_param(),
            ub.up_g.as_param(),
            bb.perm.as_param(),
            bb.starts.as_param(),
            ms.u_raw_i64.as_param(),
            arg_ptr(&mut inter_i),
            arg_ptr(&mut d_u),
        ];
        drv.launch(pk.moe_2i2i_uor_addr_up_raw, (grid_e, 1, 1), (128, 1, 1), 0, &mut pu)?;
    } else if let Some(ref mut hb) = hopf_b {
        let mut pu = [
            gb.saved_act_i8.as_param(),
            hb.up_w8_a.as_param(),
            hb.up_w8_b.as_param(),
            hb.up_g.as_param(),
            bb.perm.as_param(),
            bb.starts.as_param(),
            ms.u_raw_i64.as_param(),
            arg_ptr(&mut inter_i),
            arg_ptr(&mut d_u),
        ];
        drv.launch(pk.moe_2i2i_ham2_up_raw, (grid_e, 1, 1), (128, 1, 1), 0, &mut pu)?;
    } else {
        return Err("--moe-2i2i requires uor-addr-tile4, uor-addr, or hopf2i-ham block".into());
    }

    let n_slots = n_tok * MOE_2I2I_ACTIVE_K;
    let mut ns_i = n_slots as i32;
    let mut prot = [
        ms.u_raw_i64.as_param(),
        mb.pair_i2.as_param(),
        m_tbl.quats_q15.as_param(),
        mb.saved_hidden.as_param(),
        mb.saved_hq8.as_param(),
        arg_ptr(&mut ns_i),
        arg_ptr(&mut cbq_i),
        arg_ptr(&mut cdq_i),
    ];
    drv.launch(pk.moe_2i2i_rot_up, (n_slots.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut prot)?;

    let (mut d_j, mut inter_j) = (d as i32, MOE_2I2I_MICRO_INTER as i32);
    if let Some(ref mut u4) = uor4_b {
        let mut pd = [
            mb.saved_hq8.as_param(),
            u4.down_w8.as_param(),
            u4.down_g.as_param(),
            bb.perm.as_param(),
            bb.starts.as_param(),
            mb.w_q15_240.as_param(),
            fb.contrib.as_param(),
            arg_ptr(&mut d_j),
            arg_ptr(&mut inter_j),
        ];
        drv.launch(pk.uor_addr4_fwd_i8_down, (grid_e, (d / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
    } else if let Some(ref mut ub) = uor_b {
        let mut pd = [
            mb.saved_hq8.as_param(),
            ub.down_w8.as_param(),
            ub.down_g.as_param(),
            bb.perm.as_param(),
            bb.starts.as_param(),
            mb.w_q15_240.as_param(),
            fb.contrib.as_param(),
            arg_ptr(&mut d_j),
            arg_ptr(&mut inter_j),
        ];
        drv.launch(pk.uor_addr_fwd_i8_down, (grid_e, (d / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
    } else if let Some(ref mut hb) = hopf_b {
        let mut pd = [
            mb.saved_hq8.as_param(),
            hb.down_w8_a.as_param(),
            hb.down_w8_b.as_param(),
            hb.down_g.as_param(),
            bb.perm.as_param(),
            bb.starts.as_param(),
            mb.w_q15_240.as_param(),
            fb.contrib.as_param(),
            arg_ptr(&mut d_j),
            arg_ptr(&mut inter_j),
        ];
        drv.launch(pk.hopf2i_ham_fwd_i8_down, (grid_e, (d / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
    }

    let mut pc = [
        gb.saved_act_pos.as_param(),
        gb.saved_act_neg.as_param(),
        gb.shared_up_pos.as_param(),
        gb.shared_up_neg.as_param(),
        gb.shared_up_scale.as_param(),
        gb.shared_dn_pos.as_param(),
        gb.shared_dn_neg.as_param(),
        gb.shared_dn_scale.as_param(),
        fb.contrib.as_param(),
        cur_car,
        gb.saved_shared_hidden.as_param(),
        arg_ptr(&mut n_i),
        arg_ptr(&mut d_i),
        arg_ptr(&mut s_i),
        arg_ptr(&mut cbq_i),
        arg_ptr(&mut cdq_i),
    ];
    if s_inter > 0 && s_inter % 64 == 0 && d >= 512 && d % 64 == 0 && ms.sh_hp.len >= n_tok * 3 * (s_inter / 64) {
        let mut pu = [
            gb.saved_act_pos.as_param(),
            gb.saved_act_neg.as_param(),
            gb.shared_up_pos.as_param(),
            gb.shared_up_neg.as_param(),
            gb.shared_up_scale.as_param(),
            gb.saved_shared_hidden.as_param(),
            arg_ptr(&mut n_i),
            arg_ptr(&mut d_i),
            arg_ptr(&mut s_i),
        ];
        drv.launch(pk.bmma_shared_up_fwd, (s_inter.div_ceil(32) as u32, n_tok.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pu)?;
        let mut ppk = [
            gb.saved_shared_hidden.as_param(),
            ms.sh_hp.as_param(),
            arg_ptr(&mut n_i),
            arg_ptr(&mut s_i),
        ];
        drv.launch(pk.pack_uint4_hidden, (n_tok as u32, 1, 1), (64, 1, 1), 0, &mut ppk)?;
        let mut pdn = [
            ms.sh_hp.as_param(),
            gb.shared_dn_pos.as_param(),
            gb.shared_dn_neg.as_param(),
            gb.shared_dn_scale.as_param(),
            fb.contrib.as_param(),
            cur_car,
            arg_ptr(&mut n_i),
            arg_ptr(&mut d_i),
            arg_ptr(&mut s_i),
            arg_ptr(&mut cbq_i),
            arg_ptr(&mut cdq_i),
        ];
        drv.launch(pk.bmma_shared_dn_combine_fwd, (d.div_ceil(32) as u32, n_tok.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pdn)
    } else {
        drv.launch(pk.moe_2i2i_combine_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pc)
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_moe_2i2i_bwd_raw(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    pk: &P13Kernels,
    m_tbl: &mut MoE2I2ITables<'_>,
    mb: &mut MoE2I2IBlock<'_>,
    ms: &mut MoE2I2IScratch<'_>,
    gb: &mut GpuBlock<'_>,
    bb: &mut B1Bufs<'_>,
    saved_act_i8: *mut c_void,
    expert_ids240: *mut c_void,
    saved_hq8: *mut c_void,
    w_f32: *mut c_void,
    aff_f32: *mut c_void,
    pair_i1: *mut c_void,
    pair_i2: *mut c_void,
    saved_hidden: *mut c_void,
    d_shared_din: *mut c_void,
    cur_dc: *mut c_void,
    d_grad_up: *mut c_void,
    d_grad_down: *mut c_void,
    n_tok: usize,
    d: usize,
    freeze_blocks: bool,
    c_base_f32: f32,
    c_delta_f32: f32,
) -> Result<(), String> {
    let null_ptr: CUdeviceptr = 0;
    let n_slots = n_tok * MOE_2I2I_ACTIVE_K;
    let n_routes = 12 * n_tok;
    let grid_e: u32 = if c_delta_f32 == 0.0 { 120 } else { 240 };
    launch_route_buckets_r(drv, k, expert_ids240, bb, n_routes, 240)?;

    let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
    let inv_sqrt_h = 1.0f32 / (MOE_2I2I_MICRO_INTER as f32).sqrt();
    let mut w_scale = 2.0f32;
    let mut dc_scale = inv_sqrt_d;
    let (mut cb_p1, mut cd_p1) = (c_base_f32, c_delta_f32);
    let mut d_i = d as i32;
    let mut exact0 = 0i32;
    let mut bp1 = [
        cur_dc,
        gb.down_deq.as_param(),
        bb.perm.as_param(),
        bb.starts.as_param(),
        saved_hq8,
        w_f32,
        bb.hq_rows.as_param(),
        bb.dhid_rows.as_param(),
        bb.rd_rows.as_param(),
        arg_ptr(&mut w_scale),
        arg_ptr(&mut dc_scale),
        arg_ptr(&mut cb_p1),
        arg_ptr(&mut cd_p1),
        arg_ptr(&mut d_i),
        arg_ptr(&mut exact0),
    ];
    drv.launch(pk.moe_2i2i_bwd_p1, (grid_e, 1, 1), (256, 1, 1), 0, &mut bp1)?;

    let (mut cb_rot, mut cd_rot) = (c_base_f32, c_delta_f32);
    let mut r_scale = inv_sqrt_d * inv_sqrt_h;
    let mut thresh = 5e-4f32;
    let mut ns_i = n_slots as i32;
    let mut brot = [
        bb.dhid_rows.as_param(),
        bb.gu_rows.as_param(),
        bb.rd_rows.as_param(),
        pair_i2,
        m_tbl.quats_f32.as_param(),
        saved_hidden,
        null_param(&null_ptr),
        ms.d_weights.as_param(),
        arg_ptr(&mut cb_rot),
        arg_ptr(&mut cd_rot),
        arg_ptr(&mut r_scale),
        arg_ptr(&mut thresh),
        arg_ptr(&mut ns_i),
    ];
    drv.launch(pk.moe_2i2i_bwd_rot, (n_slots.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut brot)?;

    let (mut d_p2, mut inter_p2) = (d as i32, MOE_2I2I_MICRO_INTER as i32);
    let mut bp2 = [
        bb.dhid_rows.as_param(),
        gb.up_deq.as_param(),
        bb.perm.as_param(),
        bb.starts.as_param(),
        bb.din_rows.as_param(),
        arg_ptr(&mut d_p2),
        arg_ptr(&mut inter_p2),
    ];
    drv.launch(k.exbwd_p2, (grid_e, (d / 64) as u32, 1), (256, 1, 1), 0, &mut bp2)?;

    let (mut cb_cmb, mut cd_cmb) = (c_base_f32, c_delta_f32);
    let mut din_scale = inv_sqrt_h;
    let mut r_inv_sh = 1.0f32 / ((d as f32) * 0.5f32).sqrt();
    let mut thr_c = 5e-4f32;
    let (mut n_c, mut d_c, mut clear0) = (n_tok as i32, d as i32, 0i32);
    let mut bcomb = [
        d_shared_din,
        cur_dc,
        bb.din_rows.as_param(),
        aff_f32,
        w_f32,
        ms.d_weights.as_param(),
        bb.gd_rows.as_param(),
        ms.dw_scores.as_param(),
        arg_ptr(&mut cb_cmb),
        arg_ptr(&mut cd_cmb),
        arg_ptr(&mut din_scale),
        arg_ptr(&mut r_inv_sh),
        arg_ptr(&mut thr_c),
        arg_ptr(&mut n_c),
        arg_ptr(&mut d_c),
        arg_ptr(&mut clear0),
    ];
    drv.launch(pk.moe_2i2i_bwd_combine, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut bcomb)?;

    if !freeze_blocks {
        let mut d_gup = d as i32;
        let mut bgup = [
            bb.gu_rows.as_param(),
            saved_act_i8,
            null_param(&null_ptr),
            bb.perm.as_param(),
            bb.starts.as_param(),
            d_grad_up,
            arg_ptr(&mut d_gup),
        ];
        drv.launch(pk.moe_2i2i_grad_up_gemm, ((d / 64) as u32, grid_e, 1), (256, 1, 1), 0, &mut bgup)?;

        let (mut act0, mut pd, mut qd) = (0i32, d as i32, MOE_2I2I_MICRO_INTER as i32);
        let mut bgdn = [
            bb.gd_rows.as_param(),
            bb.hq_rows.as_param(),
            null_param(&null_ptr),
            arg_ptr(&mut act0),
            bb.perm.as_param(),
            bb.starts.as_param(),
            d_grad_down,
            arg_ptr(&mut pd),
            arg_ptr(&mut qd),
        ];
        drv.launch(k.expert_gemm, (((d / 64) * (MOE_2I2I_MICRO_INTER / 64)) as u32, grid_e, 1), (256, 1, 1), 0, &mut bgdn)?;

        let mut ro_rg = d as i32;
        let _ = pair_i1;
        let mut brg = [
            saved_act_i8,
            bb.perm.as_param(),
            bb.starts.as_param(),
            ms.dw_scores.as_param(),
            mb.grad_r1.as_param(),
            mb.grad_r2.as_param(),
            arg_ptr(&mut ro_rg),
        ];
        drv.launch(pk.moe_2i2i_router_grad_bucketed, (MOE_2I_SIZE as u32, 2, 1), (256, 1, 1), 0, &mut brg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_moe_2i2i_bwd(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    pk: &P13Kernels,
    m_tbl: &mut MoE2I2ITables<'_>,
    mb: &mut MoE2I2IBlock<'_>,
    ms: &mut MoE2I2IScratch<'_>,
    gb: &mut GpuBlock<'_>,
    bb: &mut B1Bufs<'_>,
    d_shared_din: *mut c_void,
    cur_dc: *mut c_void,
    d_grad_up: *mut c_void,
    d_grad_down: *mut c_void,
    n_tok: usize,
    d: usize,
    freeze_blocks: bool,
    c_base_f32: f32,
    c_delta_f32: f32,
) -> Result<(), String> {
    let act8_p = gb.saved_act_i8.as_param();
    let eids_p = mb.expert_ids240.as_param();
    let hq8_p = mb.saved_hq8.as_param();
    let w_p = mb.w_f32.as_param();
    let aff_p = mb.aff_f32.as_param();
    let pi1_p = mb.pair_i1.as_param();
    let pi2_p = mb.pair_i2.as_param();
    let hid_p = mb.saved_hidden.as_param();
    launch_moe_2i2i_bwd_raw(
        drv, k, pk, m_tbl, mb, ms, gb, bb,
        act8_p, eids_p, hq8_p,
        w_p, aff_p, pi1_p, pi2_p,
        hid_p, d_shared_din, cur_dc, d_grad_up, d_grad_down,
        n_tok, d, freeze_blocks, c_base_f32, c_delta_f32,
    )
}

struct Stage3CEval<'a, 'b> {
    pub pk: &'b P13Kernels,
    pub uor4_blks: Option<&'b mut [UorAddr4Block<'a>]>,
    pub uor_blks: Option<&'b mut [UorAddrBlock<'a>]>,
    pub hopf_blks: Option<&'b mut [Hopf2IHamBlock<'a>]>,
    pub moe_state: Option<(&'b mut MoE2I2ITables<'a>, &'b mut [MoE2I2IBlock<'a>], &'b mut MoE2I2IScratch<'a>)>,
    pub b1_b: &'b mut B1Bufs<'a>,
    pub fi8_b: &'b mut FwdI8Bufs<'a>,
    pub moe_scales_q15: (i32, i32),
}

struct SurpriseCompactScratch<'a> {
    win_len: usize,
    n_win: usize,
    d_tok_loss: DeviceBuf<'a, f32>,
    d_win_ids: DeviceBuf<'a, u32>,
    c_tokens: DeviceBuf<'a, u16>,
    c_logits: DeviceBuf<'a, f32>,
    c_ro_act_i8: DeviceBuf<'a, i8>,
    c_ro_vec: DeviceBuf<'a, i32>,
    c_ro_dact: DeviceBuf<'a, f32>,
    c_carriers: DeviceBuf<'a, i32>,
    c_final_act_i8: DeviceBuf<'a, i8>,
    c_shared_hidden: DeviceBuf<'a, i32>,
    c_act_i8: DeviceBuf<'a, i8>,
    c_exp_normed: DeviceBuf<'a, i32>,
    c_rms_mid: DeviceBuf<'a, f32>,
    c_rms_pre: DeviceBuf<'a, f32>,
    c_normed: DeviceBuf<'a, i32>,
    c_pre_act_i8: DeviceBuf<'a, i8>,
    c_kq_sh: DeviceBuf<'a, i16>,
    c_kq_r: DeviceBuf<'a, f32>,
    c_expert_ids: DeviceBuf<'a, u32>,
    c_expert_w_q15: DeviceBuf<'a, i32>,
    c_saved_hidden: DeviceBuf<'a, i32>,
    c_mb_expert_ids240: DeviceBuf<'a, u32>,
    c_mb_saved_hq8: DeviceBuf<'a, i8>,
    c_mb_w_f32: DeviceBuf<'a, f32>,
    c_mb_aff_f32: DeviceBuf<'a, f32>,
    c_mb_pair_i1: DeviceBuf<'a, u32>,
    c_mb_pair_i2: DeviceBuf<'a, u32>,
    c_mb_saved_hidden: DeviceBuf<'a, i32>,
}

impl<'a> SurpriseCompactScratch<'a> {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        drv: &'a CudaDriver,
        n_tok: usize,
        batch: usize,
        seq_len: usize,
        win_len: usize,
        keep_frac: f32,
        vocab: usize,
        ro_dim: usize,
        d: usize,
        s_inter: usize,
        inter: usize,
        nh: usize,
        shm: usize,
        norm_true_scale: bool,
        moe_2i2i: bool,
    ) -> Result<Self, String> {
        let n_win = batch * (seq_len / win_len);
        let max_k_win = if keep_frac >= 1.0 {
            n_win
        } else {
            ((n_win as f32) * keep_frac).ceil().clamp(1.0, n_win as f32) as usize
        };
        let max_act = max_k_win * win_len;
        let std_sz = if !moe_2i2i { max_act } else { 1 };
        let moe_sz = if moe_2i2i { max_act } else { 1 };
        Ok(Self {
            win_len,
            n_win,
            d_tok_loss: drv.alloc_zeros::<f32>(n_tok)?,
            d_win_ids: drv.alloc_zeros::<u32>(n_win)?,
            c_tokens: drv.alloc_zeros::<u16>(max_act)?,
            c_logits: drv.alloc_zeros::<f32>(max_act * vocab)?,
            c_ro_act_i8: drv.alloc_zeros::<i8>(max_act * ro_dim)?,
            c_ro_vec: drv.alloc_zeros::<i32>(max_act * ro_dim)?,
            c_ro_dact: drv.alloc_zeros::<f32>(max_act * ro_dim)?,
            c_carriers: drv.alloc_zeros::<i32>(max_act * d)?,
            c_final_act_i8: drv.alloc_zeros::<i8>(max_act * d)?,
            c_shared_hidden: drv.alloc_zeros::<i32>(max_act * s_inter)?,
            c_act_i8: drv.alloc_zeros::<i8>(max_act * d)?,
            c_exp_normed: drv.alloc_zeros::<i32>(max_act * d)?,
            c_rms_mid: drv.alloc_zeros::<f32>(if norm_true_scale { max_act } else { 1 })?,
            c_rms_pre: drv.alloc_zeros::<f32>(if norm_true_scale { max_act } else { 1 })?,
            c_normed: drv.alloc_zeros::<i32>(max_act * d)?,
            c_pre_act_i8: drv.alloc_zeros::<i8>(max_act * d)?,
            c_kq_sh: drv.alloc_zeros::<i16>(max_act * nh * 2 * shm)?,
            c_kq_r: drv.alloc_zeros::<f32>(max_act * nh * 2)?,
            c_expert_ids: drv.alloc_zeros::<u32>(std_sz * 2)?,
            c_expert_w_q15: drv.alloc_zeros::<i32>(std_sz * 2)?,
            c_saved_hidden: drv.alloc_zeros::<i32>(std_sz * 2 * inter)?,
            c_mb_expert_ids240: drv.alloc_zeros::<u32>(moe_sz * 12)?,
            c_mb_saved_hq8: drv.alloc_zeros::<i8>(moe_sz * 12 * MOE_2I2I_MICRO_INTER)?,
            c_mb_w_f32: drv.alloc_zeros::<f32>(moe_sz * MOE_2I2I_ACTIVE_K)?,
            c_mb_aff_f32: drv.alloc_zeros::<f32>(moe_sz * MOE_2I2I_ACTIVE_K)?,
            c_mb_pair_i1: drv.alloc_zeros::<u32>(moe_sz * MOE_2I2I_ACTIVE_K)?,
            c_mb_pair_i2: drv.alloc_zeros::<u32>(moe_sz * MOE_2I2I_ACTIVE_K)?,
            c_mb_saved_hidden: drv.alloc_zeros::<i32>(moe_sz * MOE_2I2I_ACTIVE_K * MOE_2I2I_MICRO_INTER)?,
        })
    }
}

/// B2(c): adamw_ste_commit_v10_kernel as two launches. `p` holds that kernel's 19 parameters (shadow, m, v, grad, deq, rows,
/// cols, lr, inv_tokens, wd, bc1_inv, bc2_inv, max_row_scale, code, init_only, idx, q, g, overflow). The update pass runs the
/// old per-row code and marks the rows it changed; the quantize pass then runs one thread per 64-weight group over those
/// rows (every row when `init_only`, which skips the update as the old kernel does).
unsafe fn launch_adamw_v10_split(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    p: &[*mut c_void],
    rows: usize,
    cols: usize,
    init_only: bool,
    touched: &mut DeviceBuf<'_, u8>,
) -> Result<(), String> {
    let null_ptr: CUdeviceptr = 0;
    let tp = if init_only { null_param(&null_ptr) } else { touched.as_param() };
    if !init_only {
        let mut pu = p.to_vec();
        pu.push(tp);
        drv.launch(k.adamw_v10_update, (rows as u32, 1, 1), (256, 1, 1), 0, &mut pu)?;
    }
    let groups = rows * (cols / 64);
    let mut pq = [p[0], p[4], p[15], p[16], p[17], p[18], p[5], p[6], tp];
    drv.launch(k.e8v10_quantize_rows, (groups.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut pq)
}

/// B2 --grad-compare for the commit: runs the old adamw_ste_commit_v10_kernel on host-made copies of every buffer it writes,
/// then the split launches on the live buffers, and compares all eight buffers bit for bit. `p` as in launch_adamw_v10_split.
#[allow(clippy::too_many_arguments)]
unsafe fn adamw_v10_compare(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    p: &[*mut c_void],
    bufs: (&DeviceBuf<'_, f32>, &DeviceBuf<'_, f32>, &DeviceBuf<'_, f32>, &DeviceBuf<'_, f32>),
    planes: (&DeviceBuf<'_, u8>, &DeviceBuf<'_, u8>, &DeviceBuf<'_, u16>, &DeviceBuf<'_, i32>),
    rows: usize,
    cols: usize,
    touched: &mut DeviceBuf<'_, u8>,
    name: &str,
    block: usize,
) -> Result<(), String> {
    drv.synchronize()?;
    let (sh, m, v, dq) = bufs;
    let (ix, qn, gg, ov) = planes;
    let mut c_sh = drv.htod_copy(&drv.dtoh_copy(sh)?)?;
    let mut c_m = drv.htod_copy(&drv.dtoh_copy(m)?)?;
    let mut c_v = drv.htod_copy(&drv.dtoh_copy(v)?)?;
    let mut c_dq = drv.htod_copy(&drv.dtoh_copy(dq)?)?;
    let mut c_ix = drv.htod_copy(&drv.dtoh_copy(ix)?)?;
    let mut c_qn = drv.htod_copy(&drv.dtoh_copy(qn)?)?;
    let mut c_gg = drv.htod_copy(&drv.dtoh_copy(gg)?)?;
    let mut c_ov = drv.htod_copy(&drv.dtoh_copy(ov)?)?;
    let mut po = p.to_vec();
    po[0] = c_sh.as_param();
    po[1] = c_m.as_param();
    po[2] = c_v.as_param();
    po[4] = c_dq.as_param();
    po[15] = c_ix.as_param();
    po[16] = c_qn.as_param();
    po[17] = c_gg.as_param();
    po[18] = c_ov.as_param();
    drv.launch(k.adamw_v10, (rows as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
    launch_adamw_v10_split(drv, k, p, rows, cols, false, touched)?;
    drv.synchronize()?;
    fn bits<T: Copy, U: PartialEq>(a: &[T], b: &[T], f: impl Fn(T) -> U) -> usize {
        a.iter().zip(b).filter(|(x, y)| f(**x) != f(**y)).count()
    }
    let fb = |a: &DeviceBuf<'_, f32>, b: &DeviceBuf<'_, f32>| -> Result<usize, String> {
        Ok(bits(&drv.dtoh_copy(a)?, &drv.dtoh_copy(b)?, |x: f32| x.to_bits()))
    };
    let (e_sh, e_m, e_v, e_dq) = (fb(sh, &c_sh)?, fb(m, &c_m)?, fb(v, &c_v)?, fb(dq, &c_dq)?);
    let e_ix = bits(&drv.dtoh_copy(ix)?, &drv.dtoh_copy(&c_ix)?, |x: u8| x);
    let e_qn = bits(&drv.dtoh_copy(qn)?, &drv.dtoh_copy(&c_qn)?, |x: u8| x);
    let e_gg = bits(&drv.dtoh_copy(gg)?, &drv.dtoh_copy(&c_gg)?, |x: u16| x);
    let e_ov = bits(&drv.dtoh_copy(ov)?, &drv.dtoh_copy(&c_ov)?, |x: i32| x);
    let total = e_sh + e_m + e_v + e_dq + e_ix + e_qn + e_gg + e_ov;
    println!(
        "[GRAD-COMPARE-B2] step={} block={block} commit_{name} bit_mismatches={total}/{} shadow={e_sh} m={e_m} v={e_v} deq={e_dq} idx={e_ix} q={e_qn} g={e_gg} ovf={e_ov}",
        GC_STEP.load(Ordering::Relaxed),
        rows * cols
    );
    Ok(())
}

/// B2(d) tokens per block of the *_tok kernels (B2_TOK in the .cu).
const B2_TOK: usize = 8;
/// Tokens per block of shared_expert_bwd_dcarrier_t16_kernel (B2_TOK_SH in the .cu; it needs s_inter <= 384, d_model <= 512).
const B2_TOK_SH: usize = 16;

/// B2: launches `new` (grid `new_grid`, `new_block` threads). Under --grad-compare (`cmp`) it first runs `old` (grid n_tok) with the
/// parameters listed in `outs` pointed at copies of those buffers, then compares every listed buffer bit for bit.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_b2_pair(
    drv: &CudaDriver,
    cmp: bool,
    name: &str,
    block: usize,
    old: CUfunction,
    n_tok: usize,
    new: CUfunction,
    new_grid: usize,
    new_block: u32,
    params: &[*mut c_void],
    outs: &[(usize, &DeviceBuf<'_, f32>)],
) -> Result<(), String> {
    let mut copies = Vec::new();
    if cmp {
        drv.synchronize()?;
        for (_, b) in outs {
            copies.push(drv.htod_copy(&drv.dtoh_copy(b)?)?);
        }
        let mut po = params.to_vec();
        for ((idx, _), c) in outs.iter().zip(copies.iter_mut()) {
            po[*idx] = c.as_param();
        }
        drv.launch(old, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
    }
    let mut pn = params.to_vec();
    drv.launch(new, (new_grid as u32, 1, 1), (new_block, 1, 1), 0, &mut pn)?;
    for (k, ((_, b), c)) in outs.iter().zip(copies.iter()).enumerate() {
        let len = drv.dtoh_copy(c)?.len();
        b2_compare_print(drv, &format!("{name}_{k}"), block as i64, b, c, len)?;
    }
    Ok(())
}

/// B2 --grad-compare: two integer buffers bit for bit (the int8 expert forward against the old kernel).
fn b2_compare_bits_i32(drv: &CudaDriver, name: &str, block: usize, new: &DeviceBuf<'_, i32>, old: &DeviceBuf<'_, i32>) -> Result<(), String> {
    drv.synchronize()?;
    let (a, b) = (drv.dtoh_copy(new)?, drv.dtoh_copy(old)?);
    let mism = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    let first: Vec<(usize, i32, i32)> = a.iter().zip(&b).enumerate().filter(|(_, (x, y))| x != y).take(6).map(|(i, (x, y))| (i, *x, *y)).collect();
    if mism > 0 {
        println!("[GRAD-COMPARE-B2] {name} first mismatches (index, new, old): {first:?}");
    }
    println!("[GRAD-COMPARE-B2] step={} block={block} {name} bit_mismatches={mism}/{}", GC_STEP.load(Ordering::Relaxed), a.len());
    Ok(())
}

/// B2 --grad-compare: the first `len` values of a new kernel's output against the old kernel's (which the caller ran into
/// `old`): bit mismatches, relative L2 and cosine.
fn b2_compare_print(drv: &CudaDriver, name: &str, block: i64, new: &DeviceBuf<'_, f32>, old: &DeviceBuf<'_, f32>, len: usize) -> Result<(), String> {
    drv.synchronize()?;
    let (a, b) = (drv.dtoh_copy(new)?, drv.dtoh_copy(old)?);
    let (a, b) = (&a[..len], &b[..len]);
    let mism = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let (rel, cos) = rel_l2_cos(a, b);
    println!("[GRAD-COMPARE-B2] step={} block={block} {name} bit_mismatches={mism}/{len} rel_l2={rel:.3e} cos={cos:.9}", GC_STEP.load(Ordering::Relaxed));
    Ok(())
}

/// B3 --grad-compare helpers: print `[GRAD-COMPARE-B3]` lines for i32, i16, u32 slice, and f32 tensors.
fn b3_compare_bits_i32(drv: &CudaDriver, name: &str, block: usize, new: &DeviceBuf<'_, i32>, old: &DeviceBuf<'_, i32>) -> Result<(), String> {
    drv.synchronize()?;
    let (a, b) = (drv.dtoh_copy(new)?, drv.dtoh_copy(old)?);
    let mism = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    println!("[GRAD-COMPARE-B3] step={} block={block} {name} bit_mismatches={mism}/{}", GC_STEP.load(Ordering::Relaxed), a.len());
    Ok(())
}

fn b3_compare_bits_i16(drv: &CudaDriver, name: &str, block: usize, new: &DeviceBuf<'_, i16>, old: &DeviceBuf<'_, i16>) -> Result<(), String> {
    drv.synchronize()?;
    let (a, b) = (drv.dtoh_copy(new)?, drv.dtoh_copy(old)?);
    let mism = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    println!("[GRAD-COMPARE-B3] step={} block={block} {name} bit_mismatches={mism}/{}", GC_STEP.load(Ordering::Relaxed), a.len());
    Ok(())
}

fn b3_compare_bits_f32(drv: &CudaDriver, name: &str, block: usize, new: &DeviceBuf<'_, f32>, old: &DeviceBuf<'_, f32>, len: usize) -> Result<(), String> {
    drv.synchronize()?;
    let (a, b) = (drv.dtoh_copy(new)?, drv.dtoh_copy(old)?);
    let (a, b) = (&a[..len], &b[..len]);
    let mism = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let (rel, cos) = rel_l2_cos(a, b);
    println!("[GRAD-COMPARE-B3] step={} block={block} {name} bit_mismatches={mism}/{len} rel_l2={rel:.3e} cos={cos:.9}", GC_STEP.load(Ordering::Relaxed));
    Ok(())
}

fn b3_compare_u32_slice(name: &str, block: usize, new: &[u32], old: &[u32]) {
    let mism = new.iter().zip(old).filter(|(x, y)| x != y).count();
    println!("[GRAD-COMPARE-B3] step={} block={block} {name} bit_mismatches={mism}/{}", GC_STEP.load(Ordering::Relaxed), new.len());
}

/// Relative L2 error ||a - b|| / ||b|| and cosine of two gradient tensors (f64 sums).
fn rel_l2_cos(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dd, mut bb, mut aa, mut ab) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (x, y) = (x as f64, y as f64);
        dd += (x - y) * (x - y);
        bb += y * y;
        aa += x * x;
        ab += x * y;
    }
    let rel = if bb > 0.0 { (dd / bb).sqrt() } else if dd == 0.0 { 0.0 } else { f64::INFINITY };
    let cos = if aa > 0.0 && bb > 0.0 { ab / (aa.sqrt() * bb.sqrt()) } else if aa == 0.0 && bb == 0.0 { 1.0 } else { 0.0 };
    (rel, cos)
}

#[inline]
fn null_param(z: &CUdeviceptr) -> *mut c_void {
    (z as *const CUdeviceptr) as *mut c_void
}

fn bitplane_to_shadow_f32(mat: &TernaryBitPlaneMatrix) -> Vec<f32> {
    let mut shadow = vec![0.0f32; mat.rows * mat.cols];
    for r in 0..mat.rows {
        let base = r * mat.words_per_row;
        let sc = ((mat.row_scale_q15[r] as f32) / 512.0).clamp(0.05, 4.0);
        for c in 0..mat.cols {
            let w = c >> 6;
            let bit = c & 63;
            let p = ((mat.pos_bits[base + w] >> bit) & 1) as i32;
            let ng = ((mat.neg_bits[base + w] >> bit) & 1) as i32;
            shadow[r * mat.cols + c] = ((p - ng) as f32) * sc;
        }
    }
    shadow
}

fn bitplane_to_shadow_f32_resume(mat: &TernaryBitPlaneMatrix, max_row_scale: i32) -> Vec<f32> {
    let mut shadow = vec![0.0f32; mat.rows * mat.cols];
    let max_w = ((max_row_scale as f32) / 256.0).min(4.0);
    for r in 0..mat.rows {
        let base = r * mat.words_per_row;
        let sc = (mat.row_scale_q15[r] as f32) / 512.0;
        let mut nnz = 0usize;
        for c in 0..mat.cols {
            let w = c >> 6;
            let bit = c & 63;
            let p = (mat.pos_bits[base + w] >> bit) & 1;
            let ng = (mat.neg_bits[base + w] >> bit) & 1;
            if (p | ng) != 0 {
                nnz += 1;
            }
        }
        if nnz == 0 {
            continue;
        }
        let nz_val = (sc * (mat.cols as f32) / (nnz as f32)).min(max_w);
        for c in 0..mat.cols {
            let w = c >> 6;
            let bit = c & 63;
            let p = ((mat.pos_bits[base + w] >> bit) & 1) as i32;
            let ng = ((mat.neg_bits[base + w] >> bit) & 1) as i32;
            shadow[r * mat.cols + c] = ((p - ng) as f32) * nz_val;
        }
    }
    shadow
}

fn flatten_experts_bitplane(
    mats: &[TernaryBitPlaneMatrix],
) -> (Vec<u64>, Vec<u64>, Vec<i16>, Vec<f32>) {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    let mut scale = Vec::new();
    let mut shadow = Vec::new();
    for m in mats {
        pos.extend_from_slice(&m.pos_bits);
        neg.extend_from_slice(&m.neg_bits);
        scale.extend_from_slice(&m.row_scale_q15);
        shadow.extend_from_slice(&bitplane_to_shadow_f32(m));
    }
    (pos, neg, scale, shadow)
}

struct GpuBlock<'a> {
    w_conv: DeviceBuf<'a, i16>,
    w_conv_shadow: DeviceBuf<'a, f32>,
    w_conv_m: DeviceBuf<'a, f32>,
    w_conv_v: DeviceBuf<'a, f32>,
    w_rotor: DeviceBuf<'a, i16>,
    w_sh_k: DeviceBuf<'a, i16>,
    w_sh_k_shadow: DeviceBuf<'a, f32>,
    w_sh_k_m: DeviceBuf<'a, f32>,
    w_sh_k_v: DeviceBuf<'a, f32>,
    w_sh_q: DeviceBuf<'a, i16>,
    w_sh_q_shadow: DeviceBuf<'a, f32>,
    w_sh_q_m: DeviceBuf<'a, f32>,
    w_sh_q_v: DeviceBuf<'a, f32>,
    w_sh_out: DeviceBuf<'a, i16>,
    w_sh_out_shadow: DeviceBuf<'a, f32>,
    w_sh_out_m: DeviceBuf<'a, f32>,
    w_sh_out_v: DeviceBuf<'a, f32>,
    router_bias: DeviceBuf<'a, i16>,
    router_bias_host: Vec<i16>,
    expert_hits: DeviceBuf<'a, u32>,

    /// Live W_q rows on disk and in training: qk_dim, 0 (V11-B) or num_heads (V11-C gate). The GPU bit-planes always
    /// have qk_dim rows; the rest are zero.
    wq_rows: usize,
    wq_pos: DeviceBuf<'a, u64>,
    wq_neg: DeviceBuf<'a, u64>,
    wq_scale: DeviceBuf<'a, i16>,
    wq_shadow: DeviceBuf<'a, f32>,
    wq_m: DeviceBuf<'a, f32>,
    wq_v: DeviceBuf<'a, f32>,

    wk_pos: DeviceBuf<'a, u64>,
    wk_neg: DeviceBuf<'a, u64>,
    wk_scale: DeviceBuf<'a, i16>,
    wk_shadow: DeviceBuf<'a, f32>,
    wk_m: DeviceBuf<'a, f32>,
    wk_v: DeviceBuf<'a, f32>,

    wv_pos: DeviceBuf<'a, u64>,
    wv_neg: DeviceBuf<'a, u64>,
    wv_scale: DeviceBuf<'a, i16>,
    wv_shadow: DeviceBuf<'a, f32>,
    wv_m: DeviceBuf<'a, f32>,
    wv_v: DeviceBuf<'a, f32>,

    wgate_pos: DeviceBuf<'a, u64>,
    wgate_neg: DeviceBuf<'a, u64>,
    wgate_scale: DeviceBuf<'a, i16>,
    wgate_shadow: DeviceBuf<'a, f32>,
    wgate_m: DeviceBuf<'a, f32>,
    wgate_v: DeviceBuf<'a, f32>,

    shared_up_pos: DeviceBuf<'a, u64>,
    shared_up_neg: DeviceBuf<'a, u64>,
    shared_up_scale: DeviceBuf<'a, i16>,
    shared_up_shadow: DeviceBuf<'a, f32>,
    shared_up_m: DeviceBuf<'a, f32>,
    shared_up_v: DeviceBuf<'a, f32>,

    shared_dn_pos: DeviceBuf<'a, u64>,
    shared_dn_neg: DeviceBuf<'a, u64>,
    shared_dn_scale: DeviceBuf<'a, i16>,
    shared_dn_shadow: DeviceBuf<'a, f32>,
    shared_dn_m: DeviceBuf<'a, f32>,
    shared_dn_v: DeviceBuf<'a, f32>,

    up_pos: DeviceBuf<'a, u64>,
    up_neg: DeviceBuf<'a, u64>,
    up_scale: DeviceBuf<'a, i16>,
    up_shadow: DeviceBuf<'a, f32>,
    up_m: DeviceBuf<'a, f32>,
    up_v: DeviceBuf<'a, f32>,

    down_pos: DeviceBuf<'a, u64>,
    down_neg: DeviceBuf<'a, u64>,
    down_scale: DeviceBuf<'a, i16>,
    down_shadow: DeviceBuf<'a, f32>,
    down_m: DeviceBuf<'a, f32>,
    down_v: DeviceBuf<'a, f32>,
    /// Bake-off: dequantized code weights (len 1 when weight_code == 0).
    up_deq: DeviceBuf<'a, f32>,
    down_deq: DeviceBuf<'a, f32>,
    /// UORL v10 (weight code 3): E8 planes written by adamw_ste_commit_v10_kernel (len 1 otherwise).
    up_idx: DeviceBuf<'a, u8>,
    up_q: DeviceBuf<'a, u8>,
    up_g: DeviceBuf<'a, u16>,
    down_idx: DeviceBuf<'a, u8>,
    down_q: DeviceBuf<'a, u8>,
    down_g: DeviceBuf<'a, u16>,

    saved_normed: DeviceBuf<'a, i32>,
    saved_v_proj: DeviceBuf<'a, i32>,
    saved_pre_act_pos: DeviceBuf<'a, u64>,
    saved_pre_act_neg: DeviceBuf<'a, u64>,
    saved_pre_act_i8: DeviceBuf<'a, i8>,
    saved_exp_normed: DeviceBuf<'a, i32>,
    saved_kq_sh: DeviceBuf<'a, i16>,
    /// QKN (--mem-mode 1|2): integer r of k and q per token and head, for the QK-Norm tangent backward.
    saved_kq_r: DeviceBuf<'a, f32>,
    saved_sh_basis: DeviceBuf<'a, i16>,
    saved_hmem: DeviceBuf<'a, i16>,
    /// V11-A (--mem-mode 5): Q18 hmem saved per token as i32 (saved_hmem is then a 1-element placeholder).
    saved_hmem_q18: DeviceBuf<'a, i32>,
    /// B3(a): precomputed write-gate beta_q8 per (token, head) for mem_mode 10.
    saved_beta_q8: DeviceBuf<'a, u16>,
    saved_act_pos: DeviceBuf<'a, u64>,
    saved_act_neg: DeviceBuf<'a, u64>,
    saved_act_i8: DeviceBuf<'a, i8>,
    saved_shared_hidden: DeviceBuf<'a, i32>,
    saved_hidden: DeviceBuf<'a, i32>,
    expert_ids: DeviceBuf<'a, u32>,
    expert_w_q15: DeviceBuf<'a, i32>,
}

struct Gate1Kernels {
    embed_fwd: CUfunction,
    qk_proj_fwd: CUfunction,
    hopf_sh_fwd: CUfunction,
    pack_rms_int4: CUfunction,
    h4_router_fwd: CUfunction,
    experts_fwd: CUfunction,
    ro_proj_fwd: CUfunction,
    full_readout_fwd: CUfunction,
    full_readout_grad_voc: CUfunction,
    ro_proj_bwd_dcarrier: CUfunction,
    ro_proj_grad: CUfunction,
    centered_rmsnorm_bwd: CUfunction,
    shared_bwd_dcarrier: CUfunction,
    // B2(d): the ternary input-gradient kernels with 8 tokens per block (bit-identical).
    shared_bwd_dcarrier_t16: CUfunction,
    qk_proj_bwd_add_tok: CUfunction,
    v_proj_bwd_add_tok: CUfunction,
    shared_grad_up: CUfunction,
    shared_grad_down: CUfunction,
    experts_bwd: CUfunction,
    h4_router_grad: CUfunction,
    hopf_sh_bwd: CUfunction,
    qk_proj_bwd_add: CUfunction,
    v_proj_bwd_add: CUfunction,
    adamw_ste_2bit: CUfunction,
    embed_bwd: CUfunction,
    adamw_i16: CUfunction,
    grad_sumsq: CUfunction,
    grad_absmax: CUfunction,
    router_stats: CUfunction,
    experts_fwd_deq: CUfunction,
    experts_bwd_deq: CUfunction,
    // B1: routed-expert weight gradients as a grouped GEMM (h4_routed_experts_bwd_deq_prep_kernel + bucketing + GEMM).
    experts_bwd_prep: CUfunction,
    // B2(e): the prep's expert products over the buckets, and its per-token remainder (bit-identical).
    exbwd_p1: CUfunction,
    exbwd_p2: CUfunction,
    exbwd_combine: CUfunction,
    route_count: CUfunction,
    route_scan: CUfunction,
    route_scatter: CUfunction,
    expert_gemm: CUfunction,
    // B2(a): weight-gradient reductions in the old summation order, tiled (bit-identical).
    seqred_proj: CUfunction,
    seqred_proj32: CUfunction,
    seqred_shared_down: CUfunction,
    seqred_shared_down32: CUfunction,
    seqred_readout: CUfunction,
    router_grad_bucketed: CUfunction,
    adamw_code: CUfunction,
    experts_fwd_e8v10: CUfunction,
    adamw_v10: CUfunction,
    // B2(c): the v10 commit as an update pass and a quantize pass with one thread per group (bit-identical).
    adamw_v10_update: CUfunction,
    // B2(b): the v10 routed-expert forward as int8 tensor-core GEMMs over the expert buckets (bit-identical).
    e8v10_pack_i8: CUfunction,
    expert_fwd_up_i8: CUfunction,
    expert_fwd_down_i8: CUfunction,
    experts_combine_e8v10: CUfunction,
    e8v10_quantize_rows: CUfunction,
    /// Bake-off weight code (0 = ternary kernels).
    code: i32,
    // P1 (carrier-grad-fix); launched only when the P1 flags or diagnostics are on.
    hopf_sh_bwd_exact: CUfunction,
    hopf_clamp_stats: CUfunction,
    p2_mix_diag: CUfunction,
    // Studio 14 Dec QKN memory A/B (--mem-mode 1|2); never launched at mem_mode 0.
    hopf_qkn_fwd: CUfunction,
    hopf_qkn_bwd: CUfunction,
    // B3(a): warp-per-(row,head,warp) coalesced mode-10 memory scan kernels.
    hopf_m10_prep_kq: CUfunction,
    hopf_m10_fwd_scan: CUfunction,
    hopf_m10_bwd_scan: CUfunction,
    hopf_m10_bwd_scan_win: CUfunction,
    hopf_m10_chunk_bwd_mat: CUfunction,
    hopf_m10_chunk_bwd_pass1: CUfunction,
    hopf_m10_chunk_bwd_prefix: CUfunction,
    hopf_m10_chunk_bwd_pass2: CUfunction,
    hopf_m10_bwd_kq_post: CUfunction,
    hopf_m10_bwd_bias: CUfunction,
    b3_hmem_coalesced_to_strided: CUfunction,
    /// Content modes per head of the QKN path: 8, or 16 for V11-B (mem_mode 6, the *_dk16 kernels).
    shm: usize,
    mem_mode: i32,
    p2_expert_diag: CUfunction,
    row_rms: CUfunction,
    rmsnorm_bwd_inscale: CUfunction,
    /// D97: adds the one-sided mid-norm penalty gradient (launched only when --mid-norm-penalty > 0).
    d97_midnorm_bwd: CUfunction,
    conv_l1_project: CUfunction,
    // Stage 3 (R4-on-R4): Spatial adaptive routing (3A) & Temporal chunk-rate Upper R4 (3B); all OFF by default.
    s3a_copy_i32: CUfunction,
    s3a_gate_score: CUfunction,
    s3a_compact_index: CUfunction,
    s3a_gather: CUfunction,
    s3a_scatter_blend_fwd: CUfunction,
    s3a_scatter_blend_bwd: CUfunction,
    s3a_gather_bwd_add: CUfunction,
    s3b_chunk_pool_fwd: CUfunction,
    s3b_chunk_inject_fwd: CUfunction,
    s3b_chunk_inject_bwd: CUfunction,
    s3b_chunk_pool_bwd: CUfunction,
    s3b_cl06_select_apply_fwd: CUfunction,
    s3b_cl06_apply_inv: CUfunction,
    s3b_cl06_apply_fwd_grad: CUfunction,
    s3b_cl06_bwd: CUfunction,
    s3b_cl06_adamw_ste: CUfunction,
}

struct Stage3BCl06Gpu<'a> {
    cl06_perm: DeviceBuf<'a, u8>,
    cl06_sign: DeviceBuf<'a, i8>,
    cl06_inv: DeviceBuf<'a, u8>,
    w_frame_q8: DeviceBuf<'a, i8>,
    w_frame_shadow: DeviceBuf<'a, f32>,
    w_frame_m: DeviceBuf<'a, f32>,
    w_frame_v: DeviceBuf<'a, f32>,
    grad_w_frame: DeviceBuf<'a, f32>,
    up_pre_cl06: DeviceBuf<'a, i32>,
    frames: DeviceBuf<'a, u8>,
    probs: DeviceBuf<'a, f32>,
    null_mode: i32,
    inv_temp: f32,
}

const STAGE3B_CL06_SHUF_SEED: u64 = 0x434C_3036_5348_5546;

fn stage3b_cl06_null_label(null_mode: i32) -> &'static str {
    match null_mode {
        0 => "none",
        1 => "fixed",
        2 => "shuf",
        _ => "unknown",
    }
}

fn build_shuf_b8_frames(seed: u64) -> (Vec<u8>, Vec<i8>, Vec<u8>) {
    use std::collections::HashSet;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn invert_signed_perm(p: [u8; 8], s: [i8; 8]) -> ([u8; 8], [i8; 8]) {
        let mut p_inv = [0u8; 8];
        let mut s_inv = [1i8; 8];
        for c in 0..8 {
            let dst = p[c] as usize;
            p_inv[dst] = c as u8;
            s_inv[dst] = s[c];
        }
        (p_inv, s_inv)
    }

    let grp = Cl06Group::get();
    let mut cl06_set: HashSet<([u8; 8], [i8; 8])> = HashSet::with_capacity(STAGE3B_CL06_FRAMES);
    for f in 0..STAGE3B_CL06_FRAMES {
        cl06_set.insert((grp.perm[f], grp.sign[f]));
    }

    let mut perms = [[0u8; 8]; STAGE3B_CL06_FRAMES];
    let mut signs = [[1i8; 8]; STAGE3B_CL06_FRAMES];
    let mut inv = vec![0u8; STAGE3B_CL06_FRAMES];
    let id_p = [0u8, 1, 2, 3, 4, 5, 6, 7];
    let id_s = [1i8; 8];
    perms[0] = id_p;
    signs[0] = id_s;
    inv[0] = 0;

    let mut used: HashSet<([u8; 8], [i8; 8])> = HashSet::with_capacity(STAGE3B_CL06_FRAMES);
    used.insert((id_p, id_s));
    let mut rng = seed;

    // 31 distinct non-involution inverse pairs: (1,2), (3,4), ..., (61,62).
    for k in 0..31usize {
        let f_a = 1 + 2 * k;
        let f_b = f_a + 1;
        loop {
            let mut p = id_p;
            for i in (1..8).rev() {
                let j = (splitmix64(&mut rng) as usize) % (i + 1);
                p.swap(i, j);
            }
            let bits = splitmix64(&mut rng);
            let mut s = [1i8; 8];
            for i in 0..8 {
                s[i] = if ((bits >> i) & 1) == 0 { 1 } else { -1 };
            }
            let (pi, si) = invert_signed_perm(p, s);
            if (p, s) == (pi, si) {
                continue;
            }
            if cl06_set.contains(&(p, s)) || cl06_set.contains(&(pi, si)) {
                continue;
            }
            if used.contains(&(p, s)) || used.contains(&(pi, si)) {
                continue;
            }
            perms[f_a] = p;
            signs[f_a] = s;
            perms[f_b] = pi;
            signs[f_b] = si;
            inv[f_a] = f_b as u8;
            inv[f_b] = f_a as u8;
            used.insert((p, s));
            used.insert((pi, si));
            break;
        }
    }

    // Frame 63: single involution in B_8 \ Cl+(0,6) so inv[63] == 63.
    loop {
        let mut ord = id_p;
        for i in (1..8).rev() {
            let j = (splitmix64(&mut rng) as usize) % (i + 1);
            ord.swap(i, j);
        }
        let bits = splitmix64(&mut rng);
        let mut p = id_p;
        let mut s = [1i8; 8];
        for pair in 0..4 {
            let a = ord[2 * pair] as usize;
            let b = ord[2 * pair + 1] as usize;
            let sp = if ((bits >> pair) & 1) == 0 { 1i8 } else { -1i8 };
            p[a] = b as u8;
            p[b] = a as u8;
            s[a] = sp;
            s[b] = sp;
        }
        let (pi, si) = invert_signed_perm(p, s);
        assert_eq!((p, s), (pi, si));
        if cl06_set.contains(&(p, s)) || used.contains(&(p, s)) {
            continue;
        }
        perms[63] = p;
        signs[63] = s;
        inv[63] = 63;
        used.insert((p, s));
        break;
    }

    assert_eq!(used.len(), STAGE3B_CL06_FRAMES, "shuf B_8 frames must be 64 distinct operators");
    for f in 1..STAGE3B_CL06_FRAMES {
        assert!(!cl06_set.contains(&(perms[f], signs[f])), "non-identity shuf frame {f} must lie outside Cl+(0,6)");
    }
    let probe = [1i32, 2, 3, 4, 5, 6, 7, 8];
    for f in 0..STAGE3B_CL06_FRAMES {
        let fi = inv[f] as usize;
        let mut y = [0i32; 8];
        for c in 0..8 {
            y[c] = (signs[f][c] as i32) * probe[perms[f][c] as usize];
        }
        let mut z = [0i32; 8];
        for c in 0..8 {
            z[c] = (signs[fi][c] as i32) * y[perms[fi][c] as usize];
        }
        assert_eq!(z, probe, "shuf B_8 frame {f} inverse check failed");
    }

    let mut perm_flat = Vec::with_capacity(STAGE3B_CL06_FRAMES * 8);
    let mut sign_flat = Vec::with_capacity(STAGE3B_CL06_FRAMES * 8);
    for f in 0..STAGE3B_CL06_FRAMES {
        perm_flat.extend_from_slice(&perms[f]);
        sign_flat.extend_from_slice(&signs[f]);
    }
    (perm_flat, sign_flat, inv)
}

fn canonical_cl06_tables_flat() -> (Vec<u8>, Vec<i8>, Vec<u8>) {
    let grp = Cl06Group::get();
    let mut perm_flat = Vec::with_capacity(STAGE3B_CL06_FRAMES * 8);
    let mut sign_flat = Vec::with_capacity(STAGE3B_CL06_FRAMES * 8);
    for f in 0..STAGE3B_CL06_FRAMES {
        perm_flat.extend_from_slice(&grp.perm[f]);
        sign_flat.extend_from_slice(&grp.sign[f]);
    }
    (perm_flat, sign_flat, grp.inverse.to_vec())
}

impl<'a> Stage3BCl06Gpu<'a> {
    fn new(
        drv: &'a CudaDriver,
        total_chunks: usize,
        d_model: usize,
        init_sel: Option<&Stage3BCl06FrameSelector>,
        null_mode: i32,
    ) -> Result<Self, String> {
        let (perm_flat, sign_flat, inv_flat) = if null_mode == 2 {
            build_shuf_b8_frames(STAGE3B_CL06_SHUF_SEED)
        } else {
            canonical_cl06_tables_flat()
        };
        let w_q8_init: Vec<i8> = match init_sel {
            Some(s) if null_mode != 1 => s.w_frame_q8.to_vec(),
            _ => vec![0i8; STAGE3B_CL06_BYTES],
        };
        let w_sh_init: Vec<f32> = w_q8_init.iter().map(|&q| (q as f32) / 256.0).collect();
        let tc = total_chunks.max(1);
        Ok(Self {
            cl06_perm: drv.htod_copy(&perm_flat)?,
            cl06_sign: drv.htod_copy(&sign_flat)?,
            cl06_inv: drv.htod_copy(&inv_flat)?,
            w_frame_q8: drv.htod_copy(&w_q8_init)?,
            w_frame_shadow: drv.htod_copy(&w_sh_init)?,
            w_frame_m: drv.alloc_zeros::<f32>(STAGE3B_CL06_BYTES)?,
            w_frame_v: drv.alloc_zeros::<f32>(STAGE3B_CL06_BYTES)?,
            grad_w_frame: drv.alloc_zeros::<f32>(STAGE3B_CL06_BYTES)?,
            up_pre_cl06: drv.alloc_zeros::<i32>(tc * d_model)?,
            frames: drv.alloc_zeros::<u8>(tc)?,
            probs: drv.alloc_zeros::<f32>(tc * STAGE3B_CL06_FRAMES)?,
            null_mode,
            inv_temp: 1.0,
        })
    }

    fn swap_tables_for_canonical_parity(
        &mut self,
        drv: &'a CudaDriver,
    ) -> Result<Option<(DeviceBuf<'a, u8>, DeviceBuf<'a, i8>, DeviceBuf<'a, u8>)>, String> {
        if self.null_mode != 2 {
            return Ok(None);
        }
        let (perm_flat, sign_flat, inv_flat) = canonical_cl06_tables_flat();
        let mut p = drv.htod_copy(&perm_flat)?;
        let mut s = drv.htod_copy(&sign_flat)?;
        let mut inv = drv.htod_copy(&inv_flat)?;
        std::mem::swap(&mut self.cl06_perm, &mut p);
        std::mem::swap(&mut self.cl06_sign, &mut s);
        std::mem::swap(&mut self.cl06_inv, &mut inv);
        Ok(Some((p, s, inv)))
    }

    fn restore_tables(
        &mut self,
        saved: (DeviceBuf<'a, u8>, DeviceBuf<'a, i8>, DeviceBuf<'a, u8>),
    ) {
        self.cl06_perm = saved.0;
        self.cl06_sign = saved.1;
        self.cl06_inv = saved.2;
    }

    fn export_selector(&self, drv: &CudaDriver) -> Result<Stage3BCl06FrameSelector, String> {
        let v = drv.dtoh_copy(&self.w_frame_q8)?;
        let mut w_frame_q8 = [0i8; STAGE3B_CL06_BYTES];
        w_frame_q8.copy_from_slice(&v);
        Ok(Stage3BCl06FrameSelector { w_frame_q8 })
    }

    unsafe fn launch_select_apply_fwd(
        &mut self,
        drv: &CudaDriver,
        k: &Gate1Kernels,
        up_car: &mut DeviceBuf<'_, i32>,
        total_chunks: usize,
        d_model: usize,
    ) -> Result<(), String> {
        let mut tc_i = total_chunks as i32;
        let mut d_i = d_model as i32;
        let mut nm_i = if self.null_mode == 1 { 1 } else { 0 };
        let mut it_f = self.inv_temp;
        let mut params = [
            up_car.as_param(),
            self.up_pre_cl06.as_param(),
            self.w_frame_q8.as_param(),
            self.cl06_perm.as_param(),
            self.cl06_sign.as_param(),
            self.frames.as_param(),
            self.probs.as_param(),
            arg_ptr(&mut it_f),
            arg_ptr(&mut nm_i),
            arg_ptr(&mut tc_i),
            arg_ptr(&mut d_i),
        ];
        drv.launch(k.s3b_cl06_select_apply_fwd, (total_chunks as u32, 1, 1), (256, 1, 1), 0, &mut params)
    }

    unsafe fn launch_apply_inv(
        &mut self,
        drv: &CudaDriver,
        k: &Gate1Kernels,
        up_car: &mut DeviceBuf<'_, i32>,
        total_chunks: usize,
        d_model: usize,
    ) -> Result<(), String> {
        let mut tc_i = total_chunks as i32;
        let mut d_i = d_model as i32;
        let mut params = [
            up_car.as_param(),
            self.frames.as_param(),
            self.cl06_perm.as_param(),
            self.cl06_sign.as_param(),
            self.cl06_inv.as_param(),
            arg_ptr(&mut tc_i),
            arg_ptr(&mut d_i),
        ];
        drv.launch(k.s3b_cl06_apply_inv, (total_chunks as u32, 1, 1), (256, 1, 1), 0, &mut params)
    }

    unsafe fn launch_apply_fwd_grad(
        &mut self,
        drv: &CudaDriver,
        k: &Gate1Kernels,
        up_dc: &mut DeviceBuf<'_, f32>,
        total_chunks: usize,
        d_model: usize,
    ) -> Result<(), String> {
        let mut tc_i = total_chunks as i32;
        let mut d_i = d_model as i32;
        let mut params = [
            up_dc.as_param(),
            self.frames.as_param(),
            self.cl06_perm.as_param(),
            self.cl06_sign.as_param(),
            arg_ptr(&mut tc_i),
            arg_ptr(&mut d_i),
        ];
        drv.launch(k.s3b_cl06_apply_fwd_grad, (total_chunks as u32, 1, 1), (256, 1, 1), 0, &mut params)
    }

    unsafe fn launch_bwd(
        &mut self,
        drv: &CudaDriver,
        k: &Gate1Kernels,
        up_dc: &mut DeviceBuf<'_, f32>,
        total_chunks: usize,
        d_model: usize,
    ) -> Result<(), String> {
        let mut tc_i = total_chunks as i32;
        let mut d_i = d_model as i32;
        let mut nm_i = if self.null_mode == 1 { 1 } else { 0 };
        let mut it_f = self.inv_temp;
        let mut params = [
            up_dc.as_param(),
            self.up_pre_cl06.as_param(),
            self.w_frame_q8.as_param(),
            self.cl06_perm.as_param(),
            self.cl06_sign.as_param(),
            self.cl06_inv.as_param(),
            self.frames.as_param(),
            self.probs.as_param(),
            self.grad_w_frame.as_param(),
            arg_ptr(&mut it_f),
            arg_ptr(&mut nm_i),
            arg_ptr(&mut tc_i),
            arg_ptr(&mut d_i),
        ];
        drv.launch(k.s3b_cl06_bwd, (total_chunks as u32, 1, 1), (128, 1, 1), 0, &mut params)
    }

    unsafe fn launch_adamw_ste(
        &mut self,
        drv: &CudaDriver,
        k: &Gate1Kernels,
        lr: f32,
        inv_tok: f32,
        wd: f32,
        bc1_inv: f32,
        bc2_inv: f32,
    ) -> Result<(), String> {
        let mut nm_i = if self.null_mode == 1 { 1 } else { 0 };
        let mut lr_a = lr;
        let mut it_a = inv_tok;
        let mut wd_a = wd;
        let mut b1_a = bc1_inv;
        let mut b2_a = bc2_inv;
        let mut params = [
            self.w_frame_shadow.as_param(),
            self.w_frame_m.as_param(),
            self.w_frame_v.as_param(),
            self.grad_w_frame.as_param(),
            self.w_frame_q8.as_param(),
            arg_ptr(&mut nm_i),
            arg_ptr(&mut lr_a),
            arg_ptr(&mut it_a),
            arg_ptr(&mut wd_a),
            arg_ptr(&mut b1_a),
            arg_ptr(&mut b2_a),
        ];
        drv.launch(k.s3b_cl06_adamw_ste, (4, 1, 1), (256, 1, 1), 0, &mut params)
    }
}

struct Stage3State<'a> {
    s3a_active: bool,
    s3a_split: usize,
    s3a_target_frac: f32,
    s3a_target_bps: i32,
    s3a_random: bool,
    b_s3a_f: f32,
    b_s3a_q8: i32,
    s3a_frac_ema: f32,
    s3a_k_max: usize,
    s3a_total_active: usize,
    w_s3a: DeviceBuf<'a, i16>,
    w_s3a_shadow: DeviceBuf<'a, f32>,
    w_s3a_m: DeviceBuf<'a, f32>,
    w_s3a_v: DeviceBuf<'a, f32>,
    grad_w_s3a: DeviceBuf<'a, f32>,
    s3a_pre_car: DeviceBuf<'a, i32>,
    s3a_sub_car: DeviceBuf<'a, i32>,
    s3a_sub_dc: DeviceBuf<'a, f32>,
    s3a_z: DeviceBuf<'a, i32>,
    s3a_act: DeviceBuf<'a, u8>,
    s3a_gq8: DeviceBuf<'a, u16>,
    s3a_rms: DeviceBuf<'a, f32>,
    s3a_hnorm: DeviceBuf<'a, i16>,
    s3a_idx: DeviceBuf<'a, i32>,
    s3a_counts: DeviceBuf<'a, i32>,
    s3a_eval_active_sum: u64,
    s3a_eval_tok_sum: u64,
    s3b_active: bool,
    s3b_n_low: usize,
    s3b_n_up: usize,
    s3b_stride: usize,
    t_up: usize,
    w_up_inj: DeviceBuf<'a, i16>,
    w_up_inj_shadow: DeviceBuf<'a, f32>,
    w_up_inj_m: DeviceBuf<'a, f32>,
    w_up_inj_v: DeviceBuf<'a, f32>,
    grad_w_up_inj: DeviceBuf<'a, f32>,
    s3b_lower_car: DeviceBuf<'a, i32>,
    s3b_up_car: DeviceBuf<'a, i32>,
    s3b_lower_dc: DeviceBuf<'a, f32>,
    s3b_up_dc: DeviceBuf<'a, f32>,
    cl06: Option<Stage3BCl06Gpu<'a>>,
}

/// P0: per-block gradient buffers (v19 shared one set across blocks and committed each block
/// inside the reverse pass, which makes a global gradient norm impossible).
struct BlockGrads<'a> {
    wq: DeviceBuf<'a, f32>,
    wk: DeviceBuf<'a, f32>,
    wv: DeviceBuf<'a, f32>,
    wgate: DeviceBuf<'a, f32>,
    shared_up: DeviceBuf<'a, f32>,
    shared_dn: DeviceBuf<'a, f32>,
    up: DeviceBuf<'a, f32>,
    down: DeviceBuf<'a, f32>,
    w_conv: DeviceBuf<'a, f32>,
    sh_out: DeviceBuf<'a, f32>,
    sh_q: DeviceBuf<'a, f32>,
    sh_k: DeviceBuf<'a, f32>,
}

/// P1: counters per block written by hopf_clamp_stats_kernel (conv, mix, v, k, q, x_norm).
const HOPF_CLAMP_STATS: usize = 6;
/// P2: sums per block written by p2_mix_diag_kernel (x^2, c^2, m^2, xc, xm, cm, recompute mismatches)
/// and p2_expert_diag_kernel (n^2, e^2, ne).
const P2_MIX_SUMS: usize = 7;
const P2_EXP_SUMS: usize = 3;

/// CTAs per gradient buffer in the sum-of-squares reduction (one partial per CTA).
const NORM_GRID: usize = 64;
/// P0 router: EMA decay of per-step expert load (about a 10-step memory).
const ROUTER_EMA_DECAY: f32 = 0.9;
/// P0 router: bias step per training step. 0.2/step equals v19's average rate (4 per 20 steps).
const ROUTER_GAMMA: f32 = 0.2;

/// Writes NORM_GRID partial sums of (g*scale)^2 for one gradient buffer into slot `*slot`.
fn launch_sumsq(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    g: &mut DeviceBuf<'_, f32>,
    scale: f32,
    partials: &mut DeviceBuf<'_, f32>,
    slot: &mut i32,
) -> Result<(), String> {
    let mut n_i = g.len as i32;
    let mut sc = scale;
    let mut sl = *slot;
    let mut p = [g.as_param(), arg_ptr(&mut n_i), arg_ptr(&mut sc), partials.as_param(), arg_ptr(&mut sl)];
    unsafe {
        drv.launch(k.grad_sumsq, (NORM_GRID as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
    }
    *slot += 1;
    Ok(())
}

/// P0 diag slot names, in launch_sumsq order: 4 readout/embed slots, then 12 per block.
const DIAG_HEAD_NAMES: [&str; 4] = ["voc", "voc_bias", "ro", "embed"];
const DIAG_BLOCK_NAMES: [&str; 12] =
    ["shared_up", "shared_dn", "wgate", "up", "down", "wq", "wk", "wv", "w_conv", "sh_out", "sh_q", "sh_k"];

/// P0 diag (read-only): NORM_GRID partial max |g*scale| and counts of |g*scale| > thresh into slot `slot`.
fn launch_absmax(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    g: &mut DeviceBuf<'_, f32>,
    scale: f32,
    thresh: f32,
    pmax: &mut DeviceBuf<'_, f32>,
    pcnt: &mut DeviceBuf<'_, u32>,
    slot: i32,
) -> Result<(), String> {
    let mut n_i = g.len as i32;
    let mut sc = scale;
    let mut th = thresh;
    let mut sl = slot;
    let mut p = [g.as_param(), arg_ptr(&mut n_i), arg_ptr(&mut sc), arg_ptr(&mut th), pmax.as_param(), pcnt.as_param(), arg_ptr(&mut sl)];
    unsafe {
        drv.launch(k.grad_absmax, (NORM_GRID as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
    }
    Ok(())
}

/// Reduces NORM_GRID partials of slot `s`: (sum of squares, max, count).
fn diag_slot(sq: &[f32], mx: &[f32], ct: &[u32], s: usize) -> (f64, f32, u64) {
    let r = s * NORM_GRID..(s + 1) * NORM_GRID;
    (
        sq[r.clone()].iter().map(|&v| v as f64).sum(),
        mx[r.clone()].iter().cloned().fold(0.0f32, f32::max),
        ct[r].iter().map(|&v| v as u64).sum(),
    )
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// P0: turn starts in the packed corpus. The packer writes each turn as
/// "User: <prompt>\nAssistant:" (mask 0) then " <answer>\n\n" (mask 1), so a turn starts
/// exactly where the mask goes 1 -> 0 (or at index 0). Conversation boundaries are NOT
/// marked separately: consecutive turns of one conversation and the first turn of the next
/// (shuffled) conversation look the same. Only starts with a full window after them are kept.
fn find_turn_starts(mask: &[u8], seq_len: usize) -> Vec<u32> {
    let limit = mask.len().saturating_sub(seq_len + 2);
    let mut starts = Vec::new();
    for i in 0..limit {
        if mask[i] == 0 && (i == 0 || mask[i - 1] != 0) {
            starts.push(i as u32);
        }
    }
    starts
}

/// P0: minimum assistant (loss) targets a turn-aligned window must contain.
const MIN_ANSWER_TARGETS: usize = 16;

/// Keeps only turn starts whose prompt leaves at least MIN_ANSWER_TARGETS answer targets in
/// the window. Targets are mask[off+1..=off+L]; a window whose prompt fills it has no loss
/// tokens and trains nothing.
fn filter_starts_with_answer_room(mask: &[u8], starts: &[u32], seq_len: usize) -> Vec<u32> {
    let last_ok = seq_len + 1 - MIN_ANSWER_TARGETS; // first answer token at offset <= this
    starts
        .iter()
        .copied()
        .filter(|&s| {
            let s = s as usize;
            mask[s + 1..=s + last_ok].iter().any(|&m| m != 0)
        })
        .collect()
}

/// Prints turn-length statistics so the window length can be judged against the data.
fn report_turn_stats(mask: &[u8], starts: &[u32], seq_len: usize) {
    if starts.len() < 2 {
        println!("[TURNS] fewer than 2 turn starts found");
        return;
    }
    let mut turn_len: Vec<u32> = starts.windows(2).map(|w| w[1] - w[0]).collect();
    let mut prompt_len: Vec<u32> = Vec::with_capacity(starts.len());
    for w in starts.windows(2) {
        let (a, b) = (w[0] as usize, w[1] as usize);
        let p = mask[a..b].iter().position(|&m| m != 0).unwrap_or(b - a);
        prompt_len.push(p as u32);
    }
    let over = turn_len.iter().filter(|&&l| (l as usize) > seq_len).count();
    let prompt_over = prompt_len.iter().filter(|&&l| (l as usize) >= seq_len).count();
    turn_len.sort_unstable();
    prompt_len.sort_unstable();
    let q = |v: &Vec<u32>, f: f64| v[((v.len() - 1) as f64 * f) as usize];
    println!(
        "[TURNS] {} turn starts | turn tokens p10/p50/p90/p99 = {}/{}/{}/{} | prompt tokens p50/p90 = {}/{} | turns longer than L={}: {:.1}% | prompts filling the whole window: {:.2}%",
        starts.len(),
        q(&turn_len, 0.10), q(&turn_len, 0.50), q(&turn_len, 0.90), q(&turn_len, 0.99),
        q(&prompt_len, 0.50), q(&prompt_len, 0.90),
        seq_len,
        100.0 * over as f64 / turn_len.len() as f64,
        100.0 * prompt_over as f64 / prompt_len.len() as f64
    );
}

/// P0: each row is one window that begins at a turn start ("User: ..."), drawn from a global
/// shuffle of all turn starts (without replacement; reshuffled when exhausted). The recurrent
/// state (conv history, delta-rule memory, S^3 carrier) is reset at every row start by the
/// forward and backward kernels, so every row starts a turn from a fresh state.
fn fill_batch_turn_aligned(
    tokens: &[u16],
    mask: &[u8],
    order: &mut Vec<u32>,
    pos: &mut usize,
    rng: &mut u64,
    b_size: usize,
    seq_len: usize,
    out_in: &mut [u16],
    out_tgt: &mut [u16],
    out_mask: &mut [u8],
    out_spk: &mut [u8],
) {
    for b in 0..b_size {
        if *pos >= order.len() {
            for i in (1..order.len()).rev() {
                let j = (splitmix64(rng) % ((i + 1) as u64)) as usize;
                order.swap(i, j);
            }
            *pos = 0;
        }
        let off = order[*pos] as usize;
        *pos += 1;
        let dst_base = b * seq_len;
        for t in 0..seq_len {
            out_in[dst_base + t] = tokens[off + t];
            out_tgt[dst_base + t] = tokens[off + t + 1];
            out_mask[dst_base + t] = mask[off + t + 1];
            out_spk[dst_base + t] = if mask[off + t] != 0 { 1 } else { 0 };
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct EvalMetrics {
    nll: f64,
    bpt: f64,
    top1_tok_acc_pct: f64,
    count: f64,
}

fn fill_batch_from_slice(
    tokens: &[u16],
    mask: &[u8],
    start_cursor: usize,
    b_size: usize,
    seq_len: usize,
    out_in: &mut [u16],
    out_tgt: &mut [u16],
    out_mask: &mut [u8],
    out_spk: &mut [u8],
) {
    let max_start = tokens.len().saturating_sub(seq_len + 2).max(1);
    for b in 0..b_size {
        let off = (start_cursor
            .wrapping_add(b.wrapping_mul(seq_len + 1))
            .wrapping_add(b.wrapping_mul(104729)))
            % max_start;
        let dst_base = b * seq_len;
        for t in 0..seq_len {
            out_in[dst_base + t] = tokens[off + t];
            out_tgt[dst_base + t] = tokens[off + t + 1];
            let m = mask[off + t + 1];
            out_mask[dst_base + t] = m;
            out_spk[dst_base + t] = if mask[off + t] != 0 { 1 } else { 0 };
        }
    }
}

fn fill_batch_contiguous(
    tokens: &[u16],
    mask: &[u8],
    start_cursor: usize,
    b_size: usize,
    seq_len: usize,
    out_in: &mut [u16],
    out_tgt: &mut [u16],
    out_mask: &mut [u8],
    out_spk: &mut [u8],
) {
    let n_lim = tokens.len().saturating_sub(1).max(1);
    for b in 0..b_size {
        let base = start_cursor + b * seq_len;
        let dst_base = b * seq_len;
        for t in 0..seq_len {
            let idx = (base + t) % n_lim;
            out_in[dst_base + t] = tokens[idx];
            out_tgt[dst_base + t] = tokens[idx + 1];
            let m = mask[idx];
            out_mask[dst_base + t] = m;
            out_spk[dst_base + t] = if m != 0 { 1 } else { 0 };
        }
    }
}

fn build_synthetic_smoke_dataset(vocab_size: usize, total_len: usize) -> UortDataset {
    let mut tokens = Vec::with_capacity(total_len);
    let mut mask = vec![1u8; total_len];
    let motif: [u16; 16] = [12, 45, 78, 120, 33, 91, 204, 17, 64, 128, 255, 512, 77, 88, 99, 100];
    for i in 0..total_len {
        let m = motif[i % motif.len()];
        let tok = ((m as usize) + ((i / 64) % 8) * 16) % vocab_size;
        tokens.push(tok as u16);
        mask[i] = if (i % 32) < 6 { 0 } else { 1 };
    }
    UortDataset {
        tokens,
        mask,
        vocab_size: vocab_size as u32,
    }
}

/// `rows` of host data zero-padded to `len` elements (W_q with fewer live rows than the GPU shape).
fn zero_padded<T: Copy + Default>(v: &[T], len: usize) -> Vec<T> {
    let mut out = v.to_vec();
    out.resize(len, T::default());
    out
}

#[allow(clippy::too_many_arguments)]
fn download_model_from_gpu(
    drv: &CudaDriver,
    cfg: TierConfig,
    s_inter: usize,
    ro_dim: usize,
    shm: usize,
    d_embed_q8: &DeviceBuf<'_, i16>,
    gpu_blocks: &[GpuBlock<'_>],
    d_ro_pos: &DeviceBuf<'_, u64>,
    d_ro_neg: &DeviceBuf<'_, u64>,
    d_ro_scale: &DeviceBuf<'_, i16>,
    d_voc_pos: &DeviceBuf<'_, u64>,
    d_voc_neg: &DeviceBuf<'_, u64>,
    d_voc_scale: &DeviceBuf<'_, i16>,
    d_voc_bias: &DeviceBuf<'_, i16>,
    train_steps: u32,
    val_bpb_x1000: u32,
    parity_checksum: u64,
) -> Result<UorlV2Model, String> {
    let d = cfg.d_model;
    let inter = cfg.expert_inter;
    let ne = cfg.num_experts;
    let wpr_d = d / 64;
    let wpr_sh = s_inter / 64;
    let wpr_h = inter / 64;
    let wpr_ro = ro_dim / 64;

    let embed_q8 = drv.dtoh_copy(d_embed_q8)?;
    let mut blocks = Vec::with_capacity(gpu_blocks.len());

    // shm 16 (tied keys): W_q is exported with its live rows only, 0 for V11-B and num_heads for the V11-C gate.
    let qk_dim = cfg.num_heads * shm;
    for gb in gpu_blocks {
        let w_conv = drv.dtoh_copy(&gb.w_conv)?;
        let w_rotor = drv.dtoh_copy(&gb.w_rotor)?;
        let w_sh_k = drv.dtoh_copy(&gb.w_sh_k)?;
        let w_sh_q = drv.dtoh_copy(&gb.w_sh_q)?;
        let w_sh_out = drv.dtoh_copy(&gb.w_sh_out)?;
        let router_bias = gb.router_bias_host.clone();

        let w_attn_q = TernaryBitPlaneMatrix {
            rows: gb.wq_rows,
            cols: d,
            words_per_row: wpr_d,
            pos_bits: drv.dtoh_copy_prefix(&gb.wq_pos, gb.wq_rows * wpr_d)?,
            neg_bits: drv.dtoh_copy_prefix(&gb.wq_neg, gb.wq_rows * wpr_d)?,
            row_scale_q15: drv.dtoh_copy_prefix(&gb.wq_scale, gb.wq_rows)?,
        };
        let w_attn_k = TernaryBitPlaneMatrix {
            rows: qk_dim,
            cols: d,
            words_per_row: wpr_d,
            pos_bits: drv.dtoh_copy(&gb.wk_pos)?,
            neg_bits: drv.dtoh_copy(&gb.wk_neg)?,
            row_scale_q15: drv.dtoh_copy(&gb.wk_scale)?,
        };
        let w_attn_v = TernaryBitPlaneMatrix {
            rows: d,
            cols: d,
            words_per_row: wpr_d,
            pos_bits: drv.dtoh_copy(&gb.wv_pos)?,
            neg_bits: drv.dtoh_copy(&gb.wv_neg)?,
            row_scale_q15: drv.dtoh_copy(&gb.wv_scale)?,
        };
        let w_gate = TernaryBitPlaneMatrix {
            rows: ne,
            cols: d,
            words_per_row: wpr_d,
            pos_bits: drv.dtoh_copy(&gb.wgate_pos)?,
            neg_bits: drv.dtoh_copy(&gb.wgate_neg)?,
            row_scale_q15: drv.dtoh_copy(&gb.wgate_scale)?,
        };

        let shared_up = TernaryBitPlaneMatrix {
            rows: s_inter,
            cols: d,
            words_per_row: wpr_d,
            pos_bits: drv.dtoh_copy(&gb.shared_up_pos)?,
            neg_bits: drv.dtoh_copy(&gb.shared_up_neg)?,
            row_scale_q15: drv.dtoh_copy(&gb.shared_up_scale)?,
        };
        let shared_down = TernaryBitPlaneMatrix {
            rows: d,
            cols: s_inter,
            words_per_row: wpr_sh,
            pos_bits: drv.dtoh_copy(&gb.shared_dn_pos)?,
            neg_bits: drv.dtoh_copy(&gb.shared_dn_neg)?,
            row_scale_q15: drv.dtoh_copy(&gb.shared_dn_scale)?,
        };

        let all_up_pos = drv.dtoh_copy(&gb.up_pos)?;
        let all_up_neg = drv.dtoh_copy(&gb.up_neg)?;
        let all_up_sc = drv.dtoh_copy(&gb.up_scale)?;
        let all_dn_pos = drv.dtoh_copy(&gb.down_pos)?;
        let all_dn_neg = drv.dtoh_copy(&gb.down_neg)?;
        let all_dn_sc = drv.dtoh_copy(&gb.down_scale)?;

        let up_words = inter * wpr_d;
        let dn_words = d * wpr_h;
        let mut experts_up = Vec::with_capacity(ne);
        let mut experts_down = Vec::with_capacity(ne);
        for e in 0..ne {
            experts_up.push(TernaryBitPlaneMatrix {
                rows: inter,
                cols: d,
                words_per_row: wpr_d,
                pos_bits: all_up_pos[e * up_words..(e + 1) * up_words].to_vec(),
                neg_bits: all_up_neg[e * up_words..(e + 1) * up_words].to_vec(),
                row_scale_q15: all_up_sc[e * inter..(e + 1) * inter].to_vec(),
            });
            experts_down.push(TernaryBitPlaneMatrix {
                rows: d,
                cols: inter,
                words_per_row: wpr_h,
                pos_bits: all_dn_pos[e * dn_words..(e + 1) * dn_words].to_vec(),
                neg_bits: all_dn_neg[e * dn_words..(e + 1) * dn_words].to_vec(),
                row_scale_q15: all_dn_sc[e * d..(e + 1) * d].to_vec(),
            });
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

    let is_direct_ro = d_ro_scale.len == 0;
    let ro_proj = TernaryBitPlaneMatrix {
        rows: if is_direct_ro { 0 } else { ro_dim },
        cols: d,
        words_per_row: wpr_d,
        pos_bits: if is_direct_ro { Vec::new() } else { drv.dtoh_copy(d_ro_pos)? },
        neg_bits: if is_direct_ro { Vec::new() } else { drv.dtoh_copy(d_ro_neg)? },
        row_scale_q15: if is_direct_ro { Vec::new() } else { drv.dtoh_copy(d_ro_scale)? },
    };
    let vocab_rows = TernaryBitPlaneMatrix {
        rows: cfg.vocab_size,
        cols: ro_dim,
        words_per_row: wpr_ro,
        pos_bits: drv.dtoh_copy(d_voc_pos)?,
        neg_bits: drv.dtoh_copy(d_voc_neg)?,
        row_scale_q15: drv.dtoh_copy(d_voc_scale)?,
    };
    let vocab_bias_q8 = drv.dtoh_copy(d_voc_bias)?;

    Ok(UorlV2Model {
        header: {
            let mut h = UorlV2Header::from_config(&cfg, train_steps, val_bpb_x1000, parity_checksum);
            h.sh_modes = shm as u32;
            h.ro_dim = ro_dim as u32;
            h.shared_inter = s_inter as u32;
            h
        },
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
        direct_readout: is_direct_ro,
        engram: None,
        wigner_d: None,
        stage3b_cl06: None,
    })
}

/// Helper: run all Tier-A Engram sites attached immediately after `after_block` in pure-integer forward mode.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_engram_fwd_after_block(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    pk: &P13Kernels,
    eng: &mut GpuEngram<'_>,
    after_block: usize,
    tokens: &mut DeviceBuf<'_, u16>,
    carrier: &mut DeviceBuf<'_, i32>,
    seq_len: usize,
    n_tok: usize,
    d_model: usize,
    vocab_size: usize,
    null_salt: u64,
    save_for_bwd: bool,
) -> Result<(), String> {
    let mut ov_no = 0i32;
    let mut n_i = n_tok as i32;
    let mut d_i = d_model as i32;
    let mut sl_i = seq_len as i32;
    let mut v_i = vocab_size as i32;
    let mut eng_d = 256i32;
    let null_ptr: CUdeviceptr = 0;
    for site in eng.sites.iter_mut() {
        if site.after_block != after_block {
            continue;
        }
        let mut pack_p = [
            carrier.as_param(),
            site.tmp_act_pos.as_param(),
            site.tmp_act_neg.as_param(),
            null_param(&null_ptr),
            site.saved_normed.as_param(),
            arg_ptr(&mut ov_no),
            arg_ptr(&mut n_i),
            arg_ptr(&mut d_i),
        ];
        drv.launch(k.pack_rms_int4, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pack_p)?;

        let mut kp = [
            site.tmp_act_pos.as_param(),
            site.tmp_act_neg.as_param(),
            site.wk_pos.as_param(),
            site.wk_neg.as_param(),
            site.wk_scale.as_param(),
            site.saved_q.as_param(),
            arg_ptr(&mut n_i),
            arg_ptr(&mut d_i),
            arg_ptr(&mut eng_d),
        ];
        if d_model >= 128 && d_model % 64 == 0 && n_tok >= 8 {
            drv.launch(
                pk.bmma_int4_proj_fwd,
                (256u32.div_ceil(32), n_tok.div_ceil(32) as u32, 1),
                (128, 1, 1),
                0,
                &mut kp,
            )?;
        } else {
            drv.launch(k.ro_proj_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut kp)?;
        }

        let mut gb_i = site.gate_bias_q8 as i32;
        let mut ns_u = null_salt;
        let z_param = if save_for_bwd { site.saved_z.as_param() } else { null_param(&null_ptr) };
        let mut gp = [
            tokens.as_param(),
            site.tables_i8.as_param(),
            site.saved_q.as_param(),
            site.d_primes.as_param(),
            arg_ptr(&mut sl_i),
            arg_ptr(&mut n_i),
            arg_ptr(&mut v_i),
            arg_ptr(&mut gb_i),
            arg_ptr(&mut ns_u),
            site.saved_e.as_param(),
            site.saved_rows.as_param(),
            site.saved_gate.as_param(),
            z_param,
        ];
        drv.launch(pk.engram_gather_gate_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut gp)?;

        let vr_param = if save_for_bwd { site.saved_vraw.as_param() } else { null_param(&null_ptr) };
        let mut vp = [
            site.saved_e.as_param(),
            site.wv_pos.as_param(),
            site.wv_neg.as_param(),
            site.wv_scale.as_param(),
            site.saved_gate.as_param(),
            carrier.as_param(),
            vr_param,
            arg_ptr(&mut n_i),
            arg_ptr(&mut d_i),
        ];
        drv.launch(
            pk.engram_val_inject_fwd,
            (n_tok as u32, d_model.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            &mut vp,
        )?;
    }
    Ok(())
}

/// Helper: zero-atomic backward for all Tier-A Engram sites attached after `after_block`.
unsafe fn launch_engram_bwd_after_block(
    drv: &CudaDriver,
    pk: &P13Kernels,
    eng: &mut GpuEngram<'_>,
    after_block: usize,
    d_carrier: &mut DeviceBuf<'_, f32>,
    n_tok: usize,
    d_model: usize,
) -> Result<(), String> {
    let mut n_i = n_tok as i32;
    let mut d_i = d_model as i32;
    for site in eng.sites.iter_mut() {
        if site.after_block != after_block {
            continue;
        }
        let mut p1 = [
            d_carrier.as_param(),
            site.saved_vraw.as_param(),
            site.saved_gate.as_param(),
            site.wv_sh.as_param(),
            site.wv_scale.as_param(),
            site.tmp_dg.as_param(),
            site.tmp_de.as_param(),
            arg_ptr(&mut n_i),
            arg_ptr(&mut d_i),
        ];
        drv.launch(pk.engram_bwd_val_tok, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p1)?;
        let mut p2 = [
            d_carrier.as_param(),
            site.saved_gate.as_param(),
            site.saved_e.as_param(),
            site.wv_grad.as_param(),
            arg_ptr(&mut n_i),
            arg_ptr(&mut d_i),
        ];
        drv.launch(pk.engram_bwd_dwv, (d_model as u32, 1, 1), (256, 1, 1), 0, &mut p2)?;
        let mut p3 = [
            site.tmp_dg.as_param(),
            site.saved_z.as_param(),
            site.saved_q.as_param(),
            site.saved_e.as_param(),
            site.saved_rows.as_param(),
            site.tmp_de.as_param(),
            site.tmp_dq.as_param(),
            site.d_gate_bias.as_param(),
            site.tables_grad.as_param(),
            arg_ptr(&mut n_i),
        ];
        drv.launch(pk.engram_bwd_gate_table, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p3)?;
        let mut p4 = [
            site.tmp_dq.as_param(),
            site.saved_normed.as_param(),
            site.wk_grad.as_param(),
            arg_ptr(&mut n_i),
            arg_ptr(&mut d_i),
        ];
        drv.launch(pk.engram_bwd_dwk, (d_model as u32, 1, 1), (256, 1, 1), 0, &mut p4)?;
        let mut p5 = [
            site.tmp_dq.as_param(),
            site.wk_sh.as_param(),
            d_carrier.as_param(),
            arg_ptr(&mut n_i),
            arg_ptr(&mut d_i),
        ];
        drv.launch(
            pk.engram_bwd_dcarrier,
            (n_tok as u32, d_model.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            &mut p5,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_eval_pass<'a>(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    cfg: TierConfig,
    s_inter: usize,
    ro_dim: usize,
    val_tokens: &[u16],
    val_mask: &[u8],
    eval_batches: usize,
    b_size: usize,
    seq_len: usize,
    d_tokens: &mut DeviceBuf<'_, u16>,
    d_targets: &mut DeviceBuf<'_, u16>,
    d_mask: &mut DeviceBuf<'_, u8>,
    d_spk: &mut DeviceBuf<'_, u8>,
    d_carriers: &mut DeviceBuf<'a, i32>,
    d_q_proj: &mut DeviceBuf<'_, i32>,
    d_k_proj: &mut DeviceBuf<'_, i32>,
    d_final_act_pos: &mut DeviceBuf<'_, u64>,
    d_final_act_neg: &mut DeviceBuf<'_, u64>,
    d_ro_vec: &mut DeviceBuf<'_, i32>,
    d_ro_act_pos: &mut DeviceBuf<'_, u64>,
    d_ro_act_neg: &mut DeviceBuf<'_, u64>,
    d_pred_tok: &mut DeviceBuf<'_, u32>,
    d_accum_loss: &mut DeviceBuf<'_, f32>,
    d_embed_q8: &mut DeviceBuf<'_, i16>,
    gpu_blocks: &mut [GpuBlock<'_>],
    d_ro_pos: &mut DeviceBuf<'_, u64>,
    d_ro_neg: &mut DeviceBuf<'_, u64>,
    d_ro_scale: &mut DeviceBuf<'_, i16>,
    d_voc_pos: &mut DeviceBuf<'_, u64>,
    d_voc_neg: &mut DeviceBuf<'_, u64>,
    d_voc_scale: &mut DeviceBuf<'_, i16>,
    d_voc_bias: &mut DeviceBuf<'_, i16>,
    turn_starts: Option<&[u32]>,
    mut stage3: Option<&mut Stage3State<'a>>,
    mut p13_eval: Option<(&P13Kernels, &mut S3NativeTables<'a>, &mut [S3NativeBlock<'a>])>,
    mut hopf_eval: Option<(&P13Kernels, &mut [Hopf2IHamBlock<'a>], &mut B1Bufs<'a>, &mut FwdI8Bufs<'a>)>,
    mut s3c_eval: Option<Stage3CEval<'a, '_>>,
    p13_readout: Option<&P13Kernels>,
    mut tc_ro_eval: Option<(&mut DeviceBuf<'_, i8>, &mut DeviceBuf<'_, i8>, &mut DeviceBuf<'_, i8>)>,
    mut engram_eval: Option<(&P13Kernels, &mut GpuEngram<'a>)>,
) -> Result<EvalMetrics, String> {
    let n_tok = b_size * seq_len;
    let mut h_in = vec![0u16; n_tok];
    let mut h_tgt = vec![0u16; n_tok];
    let mut h_msk = vec![0u8; n_tok];
    let mut h_spk = vec![0u8; n_tok];
    let null_ptr: CUdeviceptr = 0;

    drv.zero_buf(d_accum_loss)?;

    let mut n_i32 = n_tok as i32;
    let mut b_i32 = b_size as i32;
    let mut t_i32 = seq_len as i32;
    let mut d_i32 = cfg.d_model as i32;
    let mut nh_i32 = cfg.num_heads as i32;
    let mut qk_i32 = (cfg.num_heads * k.shm) as i32;
    let mut ne_i32 = cfg.num_experts as i32;
    let mut sinter_i32 = s_inter as i32;
    let mut inter_i32 = cfg.expert_inter as i32;
    let mut ro_i32 = ro_dim as i32;
    let mut vocab_i32 = cfg.vocab_size as i32;
    let mut ov_yes = 1i32;
    let mut ov_no = 0i32;

    let use_tc_eval_ro = cfg.vocab_size > 4096
        && ro_dim <= 2048
        && p13_readout.is_some()
        && tc_ro_eval.as_ref().map(|(_, _, vi8)| vi8.len >= cfg.vocab_size * ro_dim).unwrap_or(false);
    if use_tc_eval_ro {
        if let (Some(pk), Some((_, _, d_vi8))) = (p13_readout, tc_ro_eval.as_mut()) {
            let mut up_p = [
                d_voc_pos.as_param(),
                d_voc_neg.as_param(),
                d_vi8.as_param(),
                arg_ptr(&mut vocab_i32),
                arg_ptr(&mut ro_i32),
            ];
            unsafe {
                drv.launch(pk.unpack_voc_ternary_i8, (cfg.vocab_size.div_ceil(4) as u32, 1, 1), (256, 1, 1), 0, &mut up_p)?;
            }
        }
    }
    let stride = (val_tokens.len().saturating_sub(seq_len + 2)) / eval_batches.max(1);
    for eb in 0..eval_batches {
        if let Some(starts) = turn_starts {
            // P0 turn-aligned val: rows begin at held-out turn starts, evenly spaced, fixed set.
            let n_rows = eval_batches * b_size;
            let t_stride = (starts.len() / n_rows.max(1)).max(1);
            for b in 0..b_size {
                let off = starts[((eb * b_size + b) * t_stride) % starts.len()] as usize;
                let dst = b * seq_len;
                for t in 0..seq_len {
                    h_in[dst + t] = val_tokens[off + t];
                    h_tgt[dst + t] = val_tokens[off + t + 1];
                    h_msk[dst + t] = val_mask[off + t + 1];
                    h_spk[dst + t] = if val_mask[off + t] != 0 { 1 } else { 0 };
                }
            }
        } else {
            fill_batch_from_slice(
                val_tokens,
                val_mask,
                eb.saturating_mul(stride.max(1)),
                b_size,
                seq_len,
                &mut h_in,
                &mut h_tgt,
                &mut h_msk,
                &mut h_spk,
            );
        }
        drv.htod_copy_into(&h_in, d_tokens)?;
        drv.htod_copy_into(&h_tgt, d_targets)?;
        drv.htod_copy_into(&h_msk, d_mask)?;
        drv.htod_copy_into(&h_spk, d_spk)?;

        let mut emb_params = [
            d_tokens.as_param(),
            d_embed_q8.as_param(),
            d_carriers.as_param(),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut vocab_i32),
        ];
        unsafe {
            drv.launch(k.embed_fwd, (n_tok as u32, 1, 1), (cfg.d_model.min(256) as u32, 1, 1), 0, &mut emb_params)?;
        }

        let mut s3a_k_max = 0usize;
        let nb = gpu_blocks.len();
        for (fbi, gb) in gpu_blocks.iter_mut().enumerate() {
            let mut t_blk = seq_len;
            let mut n_blk = n_tok;
            let mut use_s3a_sub = false;
            let mut use_s3b_up = false;

            if let Some(s3) = stage3.as_deref_mut() {
                if s3.s3a_active && fbi == s3.s3a_split {
                    let mut cnt_i64 = (n_tok * cfg.d_model) as i64;
                    let mut cp_params = [d_carriers.as_param(), s3.s3a_pre_car.as_param(), arg_ptr(&mut cnt_i64)];
                    unsafe {
                        drv.launch(k.s3a_copy_i32, (((n_tok * cfg.d_model).div_ceil(256)) as u32, 1, 1), (256, 1, 1), 0, &mut cp_params)?;
                    }
                    let seed: u64 = 0x5343_A000_0000_0001u64 ^ (eb as u64);
                    let mut seed_lo = (seed & 0xFFFF_FFFF) as u32;
                    let mut seed_hi = (seed >> 32) as u32;
                    let mut rand_i = if s3.s3a_random { 1i32 } else { 0i32 };
                    let mut bps_i = s3.s3a_target_bps;
                    let mut b_q8 = s3.b_s3a_q8;
                    let mut gs_params = [
                        d_carriers.as_param(),
                        s3.w_s3a.as_param(),
                        arg_ptr(&mut b_q8),
                        s3.s3a_z.as_param(),
                        s3.s3a_act.as_param(),
                        s3.s3a_gq8.as_param(),
                        s3.s3a_rms.as_param(),
                        s3.s3a_hnorm.as_param(),
                        arg_ptr(&mut n_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut rand_i),
                        arg_ptr(&mut seed_lo),
                        arg_ptr(&mut seed_hi),
                        arg_ptr(&mut bps_i),
                    ];
                    unsafe {
                        drv.launch(k.s3a_gate_score, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut gs_params)?;
                    }
                    let mut ci_params = [
                        s3.s3a_act.as_param(),
                        s3.s3a_idx.as_param(),
                        s3.s3a_counts.as_param(),
                        arg_ptr(&mut b_i32),
                        arg_ptr(&mut t_i32),
                    ];
                    unsafe {
                        drv.launch(k.s3a_compact_index, (b_size as u32, 1, 1), (32, 1, 1), 0, &mut ci_params)?;
                    }
                    drv.synchronize()?;
                    let counts = drv.dtoh_copy(&s3.s3a_counts)?;
                    let tot_act: u64 = counts.iter().take(b_size).map(|&c| c.max(0) as u64).sum();
                    s3.s3a_eval_active_sum += tot_act;
                    s3.s3a_eval_tok_sum += n_tok as u64;
                    s3a_k_max = counts.iter().take(b_size).map(|&c| c.max(0) as usize).max().unwrap_or(0);
                    if s3a_k_max > 0 {
                        let mut kmax_i = s3a_k_max as i32;
                        let mut g_params = [
                            s3.s3a_pre_car.as_param(),
                            s3.s3a_sub_car.as_param(),
                            s3.s3a_idx.as_param(),
                            s3.s3a_counts.as_param(),
                            arg_ptr(&mut b_i32),
                            arg_ptr(&mut t_i32),
                            arg_ptr(&mut kmax_i),
                            arg_ptr(&mut d_i32),
                        ];
                        unsafe {
                            drv.launch(k.s3a_gather, ((b_size * s3a_k_max) as u32, 1, 1), (256, 1, 1), 0, &mut g_params)?;
                        }
                    }
                }
                if s3.s3a_active && fbi >= s3.s3a_split {
                    if s3a_k_max == 0 {
                        continue;
                    }
                    t_blk = s3a_k_max;
                    n_blk = b_size * s3a_k_max;
                    use_s3a_sub = true;
                }
                if s3.s3b_active && fbi == s3.s3b_n_low {
                    let mut st_i = s3.s3b_stride as i32;
                    let t_up = seq_len / s3.s3b_stride;
                    let mut pool_params = [
                        d_carriers.as_param(),
                        s3.s3b_lower_car.as_param(),
                        s3.s3b_up_car.as_param(),
                        arg_ptr(&mut b_i32),
                        arg_ptr(&mut t_i32),
                        arg_ptr(&mut st_i),
                        arg_ptr(&mut d_i32),
                    ];
                    unsafe {
                        drv.launch(k.s3b_chunk_pool_fwd, ((b_size * t_up) as u32, 1, 1), (256, 1, 1), 0, &mut pool_params)?;
                        if let Some(ref mut cl06) = s3.cl06 {
                            cl06.launch_select_apply_fwd(drv, k, &mut s3.s3b_up_car, b_size * t_up, cfg.d_model)?;
                        }
                    }
                }
                if s3.s3b_active && fbi >= s3.s3b_n_low && fbi < s3.s3b_n_low + s3.s3b_n_up {
                    t_blk = seq_len / s3.s3b_stride;
                    n_blk = b_size * t_blk;
                    use_s3b_up = true;
                }
            }

            let mut t_blk_i32 = t_blk as i32;
            let mut n_blk_i32 = n_blk as i32;
            let cur_car: &mut DeviceBuf<'a, i32> = if let Some(s3) = stage3.as_deref_mut() {
                if use_s3a_sub {
                    &mut s3.s3a_sub_car
                } else if use_s3b_up {
                    &mut s3.s3b_up_car
                } else {
                    d_carriers
                }
            } else {
                d_carriers
            };

            let mut pre_pack_params = [
                cur_car.as_param(),
                gb.saved_pre_act_pos.as_param(),
                gb.saved_pre_act_neg.as_param(),
                null_param(&null_ptr),
                gb.saved_normed.as_param(),
                arg_ptr(&mut ov_no),
                arg_ptr(&mut n_blk_i32),
                arg_ptr(&mut d_i32),
            ];
            unsafe {
                drv.launch(k.pack_rms_int4, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut pre_pack_params)?;
            }

            if let Some(pk) = p13_readout.filter(|_| cfg.d_model >= 128 && cfg.d_model % 64 == 0) {
                let mut pq = [
                    gb.saved_pre_act_pos.as_param(), gb.saved_pre_act_neg.as_param(),
                    gb.wq_pos.as_param(), gb.wq_neg.as_param(), gb.wq_scale.as_param(),
                    d_q_proj.as_param(), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut qk_i32),
                ];
                let mut pk_p = [
                    gb.saved_pre_act_pos.as_param(), gb.saved_pre_act_neg.as_param(),
                    gb.wk_pos.as_param(), gb.wk_neg.as_param(), gb.wk_scale.as_param(),
                    d_k_proj.as_param(), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut qk_i32),
                ];
                let mut pv = [
                    gb.saved_pre_act_pos.as_param(), gb.saved_pre_act_neg.as_param(),
                    gb.wv_pos.as_param(), gb.wv_neg.as_param(), gb.wv_scale.as_param(),
                    gb.saved_v_proj.as_param(), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(pk.bmma_int4_proj_fwd, ((qk_i32 as usize).div_ceil(32) as u32, n_blk.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pq)?;
                    drv.launch(pk.bmma_int4_proj_fwd, ((qk_i32 as usize).div_ceil(32) as u32, n_blk.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pk_p)?;
                    drv.launch(pk.bmma_int4_proj_fwd, (cfg.d_model.div_ceil(32) as u32, n_blk.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pv)?;
                }
            } else {
                let mut qk_params = [
                    gb.saved_pre_act_pos.as_param(),
                    gb.saved_pre_act_neg.as_param(),
                    gb.wq_pos.as_param(),
                    gb.wq_neg.as_param(),
                    gb.wq_scale.as_param(),
                    gb.wk_pos.as_param(),
                    gb.wk_neg.as_param(),
                    gb.wk_scale.as_param(),
                    d_q_proj.as_param(),
                    d_k_proj.as_param(),
                    arg_ptr(&mut n_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut qk_i32),
                ];
                unsafe {
                    drv.launch(k.qk_proj_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut qk_params)?;
                }

                let mut v_params = [
                    gb.saved_pre_act_pos.as_param(),
                    gb.saved_pre_act_neg.as_param(),
                    gb.wv_pos.as_param(),
                    gb.wv_neg.as_param(),
                    gb.wv_scale.as_param(),
                    gb.saved_v_proj.as_param(),
                    arg_ptr(&mut n_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(k.ro_proj_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut v_params)?;
                }
            }

            let mut hopf_params = [
                gb.saved_normed.as_param(),
                cur_car.as_param(),
                d_q_proj.as_param(),
                d_k_proj.as_param(),
                gb.saved_v_proj.as_param(),
                gb.w_conv.as_param(),
                gb.w_rotor.as_param(),
                gb.w_sh_k.as_param(),
                gb.w_sh_q.as_param(),
                gb.w_sh_out.as_param(),
                null_param(&null_ptr),
                null_param(&null_ptr),
                null_param(&null_ptr),
                arg_ptr(&mut b_i32),
                arg_ptr(&mut t_blk_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut nh_i32),
            ];
            unsafe {
                launch_mixer_fwd(drv, k, &mut hopf_params, null_param(&null_ptr), b_size, cfg.d_model, cfg.num_heads)?;
            }
            if let Some((pk, ref mut tbl, ref mut s3_blks)) = p13_eval {
                let blk_car_ptr = cur_car.as_param();
                unsafe {
                    if tbl.s3_primary {
                        launch_s3_primary_serving_fwd(
                            drv, pk, tbl, &mut s3_blks[fbi],
                            gb.saved_normed.as_param(), d_q_proj.as_param(), gb.saved_v_proj.as_param(), blk_car_ptr,
                            b_size, t_blk, cfg.d_model, qk_i32 as usize, cfg.num_heads, 1024,
                        )?;
                    } else {
                        launch_s3_native_fwd(
                            drv, pk, tbl, &mut s3_blks[fbi],
                            gb.saved_normed.as_param(), d_k_proj.as_param(), gb.saved_v_proj.as_param(), blk_car_ptr,
                            b_size, t_blk, cfg.d_model, cfg.num_heads, false,
                        )?;
                    }
                }
            }

            let mut pack_params = [
                cur_car.as_param(),
                gb.saved_act_pos.as_param(),
                gb.saved_act_neg.as_param(),
                if hopf_eval.is_some() || s3c_eval.is_some() { gb.saved_act_i8.as_param() } else { null_param(&null_ptr) },
                null_param(&null_ptr),
                arg_ptr(&mut ov_yes),
                arg_ptr(&mut n_blk_i32),
                arg_ptr(&mut d_i32),
            ];
            unsafe {
                drv.launch(k.pack_rms_int4, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut pack_params)?;
            }

            let is_moe_2i2i_eval = s3c_eval.as_ref().map(|e| e.moe_state.is_some()).unwrap_or(false);
            if !is_moe_2i2i_eval {
                let mut router_params = [
                    gb.saved_act_pos.as_param(),
                    gb.saved_act_neg.as_param(),
                    gb.wgate_pos.as_param(),
                    gb.wgate_neg.as_param(),
                    gb.wgate_scale.as_param(),
                    gb.router_bias.as_param(),
                    gb.expert_ids.as_param(),
                    gb.expert_w_q15.as_param(),
                    null_param(&null_ptr),
                    arg_ptr(&mut n_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut ne_i32),
                ];
                unsafe {
                    drv.launch(k.h4_router_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut router_params)?;
                }
            }

            let mut exp_params = [
                gb.saved_act_pos.as_param(),
                gb.saved_act_neg.as_param(),
                gb.expert_ids.as_param(),
                gb.expert_w_q15.as_param(),
                gb.shared_up_pos.as_param(),
                gb.shared_up_neg.as_param(),
                gb.shared_up_scale.as_param(),
                gb.shared_dn_pos.as_param(),
                gb.shared_dn_neg.as_param(),
                gb.shared_dn_scale.as_param(),
                gb.up_pos.as_param(),
                gb.up_neg.as_param(),
                gb.up_scale.as_param(),
                gb.down_pos.as_param(),
                gb.down_neg.as_param(),
                gb.down_scale.as_param(),
                cur_car.as_param(),
                null_param(&null_ptr),
                null_param(&null_ptr),
                arg_ptr(&mut n_blk_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut sinter_i32),
                arg_ptr(&mut inter_i32),
            ];
            if k.code != 0 {
                let mut p2 = exp_params.to_vec();
                p2.push(gb.up_deq.as_param());
                p2.push(gb.down_deq.as_param());
                if let Some(ref mut ev) = s3c_eval {
                    if let Some((ref mut m_tbl, ref mut m_blks, ref mut ms)) = ev.moe_state {
                        let car_ptr = cur_car.as_param();
                        let uor4_b = ev.uor4_blks.as_mut().map(|u| &mut u[fbi]);
                        let uor_b = ev.uor_blks.as_mut().map(|u| &mut u[fbi]);
                        let hopf_b = ev.hopf_blks.as_mut().map(|h| &mut h[fbi]);
                        let (ev_cb_q15, ev_cd_q15) = ev.moe_scales_q15;
                        unsafe {
                            launch_moe_2i2i_fwd(
                                drv, k, ev.pk, m_tbl, &mut m_blks[fbi], ms, gb, uor4_b, uor_b, hopf_b,
                                ev.b1_b, ev.fi8_b, car_ptr, n_blk, cfg.d_model, s_inter, false,
                                ev_cb_q15, ev_cd_q15,
                            )?;
                        }
                    } else if let Some(ref mut u4_blks) = ev.uor4_blks {
                        unsafe {
                            launch_uor_addr4_fwd_i8(
                                drv, k, ev.pk, &p2, gb.saved_act_i8.as_param(), &mut u4_blks[fbi],
                                ev.b1_b, ev.fi8_b, n_blk, cfg.d_model, cfg.expert_inter, cfg.num_experts,
                            )?;
                        }
                    } else if let Some(ref mut u_blks) = ev.uor_blks {
                        unsafe {
                            launch_uor_addr_fwd_i8(
                                drv, k, ev.pk, &p2, gb.saved_act_i8.as_param(), &mut u_blks[fbi],
                                ev.b1_b, ev.fi8_b, n_blk, cfg.d_model, cfg.expert_inter, cfg.num_experts,
                            )?;
                        }
                    }
                } else if let Some((pk, ref mut h_blks, ref mut b1_b, ref mut fi8_b)) = hopf_eval.as_mut() {
                    unsafe {
                        launch_hopf2i_ham_fwd_i8(
                            drv, k, pk, &p2, gb.saved_act_i8.as_param(), &mut h_blks[fbi],
                            b1_b, fi8_b, n_blk, cfg.d_model, cfg.expert_inter, cfg.num_experts,
                        )?;
                    }
                } else {
                    unsafe {
                        drv.launch(if k.code == 3 { k.experts_fwd_e8v10 } else { k.experts_fwd_deq }, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut p2)?;
                    }
                }
            } else {
                unsafe {
                    drv.launch(k.experts_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut exp_params)?;
                }
            }

            if !use_s3b_up && !use_s3a_sub {
                if let Some((pk, ref mut eng)) = engram_eval.as_mut() {
                    let ns = if eng.null_perm { engram_null_salt(1_000_000 + eb, fbi) } else { 0 };
                    unsafe {
                        launch_engram_fwd_after_block(
                            drv, k, pk, eng, fbi, d_tokens, cur_car, seq_len, n_tok, cfg.d_model, cfg.vocab_size, ns, false,
                        )?;
                    }
                }
            }
            if let Some(s3) = stage3.as_deref_mut() {
                if s3.s3b_active && fbi + 1 == s3.s3b_n_low + s3.s3b_n_up {
                    if let Some(ref mut cl06) = s3.cl06 {
                        let t_up = seq_len / s3.s3b_stride;
                        unsafe {
                            cl06.launch_apply_inv(drv, k, &mut s3.s3b_up_car, b_size * t_up, cfg.d_model)?;
                        }
                    }
                    let mut st_i = s3.s3b_stride as i32;
                    let mut inj_params = [
                        s3.s3b_lower_car.as_param(),
                        s3.s3b_up_car.as_param(),
                        s3.w_up_inj.as_param(),
                        d_carriers.as_param(),
                        arg_ptr(&mut b_i32),
                        arg_ptr(&mut t_i32),
                        arg_ptr(&mut st_i),
                        arg_ptr(&mut d_i32),
                    ];
                    unsafe {
                        drv.launch(k.s3b_chunk_inject_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut inj_params)?;
                    }
                }
            }
        }
        if let Some(s3) = stage3.as_deref_mut() {
            if s3.s3a_active && nb > s3.s3a_split {
                let mut cnt_i64 = (n_tok * cfg.d_model) as i64;
                let mut cp_params = [s3.s3a_pre_car.as_param(), d_carriers.as_param(), arg_ptr(&mut cnt_i64)];
                unsafe {
                    drv.launch(k.s3a_copy_i32, (((n_tok * cfg.d_model).div_ceil(256)) as u32, 1, 1), (256, 1, 1), 0, &mut cp_params)?;
                }
                if s3a_k_max > 0 {
                    let mut kmax_i = s3a_k_max as i32;
                    let mut sb_params = [
                        s3.s3a_pre_car.as_param(),
                        s3.s3a_sub_car.as_param(),
                        d_carriers.as_param(),
                        s3.s3a_idx.as_param(),
                        s3.s3a_counts.as_param(),
                        s3.s3a_gq8.as_param(),
                        arg_ptr(&mut b_i32),
                        arg_ptr(&mut t_i32),
                        arg_ptr(&mut kmax_i),
                        arg_ptr(&mut d_i32),
                    ];
                    unsafe {
                        drv.launch(k.s3a_scatter_blend_fwd, ((b_size * s3a_k_max) as u32, 1, 1), (256, 1, 1), 0, &mut sb_params)?;
                    }
                }
            }
        }

        let mut fpack_params = [
            d_carriers.as_param(),
            d_final_act_pos.as_param(),
            d_final_act_neg.as_param(),
            if use_tc_eval_ro { tc_ro_eval.as_mut().unwrap().0.as_param() } else { null_param(&null_ptr) },
            null_param(&null_ptr),
            arg_ptr(&mut ov_no),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(k.pack_rms_int4, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut fpack_params)?;
        }

        let is_direct_ro = d_ro_scale.len == 0;
        let (eval_rap, eval_ran, eval_ri8) = if is_direct_ro {
            let ri8 = if use_tc_eval_ro { tc_ro_eval.as_mut().unwrap().0.as_param() } else { null_param(&null_ptr) };
            (d_final_act_pos.as_param(), d_final_act_neg.as_param(), ri8)
        } else {
            let mut rop_params = [
                d_final_act_pos.as_param(),
                d_final_act_neg.as_param(),
                d_ro_pos.as_param(),
                d_ro_neg.as_param(),
                d_ro_scale.as_param(),
                d_ro_vec.as_param(),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut ro_i32),
            ];
            unsafe {
                if let Some(pk) = p13_readout.filter(|_| cfg.d_model >= 128 && cfg.d_model % 64 == 0) {
                    drv.launch(pk.bmma_int4_proj_fwd, (ro_dim.div_ceil(32) as u32, n_tok.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut rop_params)?;
                } else {
                    drv.launch(k.ro_proj_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rop_params)?;
                }
            }

            let ri8 = if use_tc_eval_ro { tc_ro_eval.as_mut().unwrap().1.as_param() } else { null_param(&null_ptr) };
            let mut rpack_params = [
                d_ro_vec.as_param(),
                d_ro_act_pos.as_param(),
                d_ro_act_neg.as_param(),
                ri8,
                null_param(&null_ptr),
                arg_ptr(&mut ov_no),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut ro_i32),
            ];
            unsafe {
                drv.launch(k.pack_rms_int4, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rpack_params)?;
            }
            (d_ro_act_pos.as_param(), d_ro_act_neg.as_param(), ri8)
        };

        if use_tc_eval_ro {
            let pk = p13_readout.ok_or("TC eval readout requires P13Kernels")?;
            let vi8_p = tc_ro_eval.as_mut().unwrap().2.as_param();
            let mut k0_i32 = 0i32;
            let mut a0_f32 = 0.0f32;
            let mut t1_f32 = 1.0f32;
            if ro_dim > 256 {
                let mut ro_tc = [
                    eval_ri8, d_targets.as_param(), d_mask.as_param(), vi8_p,
                    d_voc_scale.as_param(), d_voc_bias.as_param(),
                    null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
                    null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
                    d_pred_tok.as_param(), d_accum_loss.as_param(), null_param(&null_ptr),
                    arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                    arg_ptr(&mut k0_i32), arg_ptr(&mut a0_f32), arg_ptr(&mut t1_f32),
                ];
                unsafe {
                    drv.launch(pk.tc_readout_fwd_distill_wide, (n_tok.div_ceil(64) as u32, 1, 1), (256, 1, 1), 0, &mut ro_tc)?;
                }
            } else {
                let mut ro_tc = [
                    eval_ri8, d_targets.as_param(), d_mask.as_param(), vi8_p,
                    d_voc_scale.as_param(), d_voc_bias.as_param(),
                    null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
                    null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
                    null_param(&null_ptr), // d_ro_act_out (nullable)
                    d_pred_tok.as_param(), d_accum_loss.as_param(), null_param(&null_ptr),
                    arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                    arg_ptr(&mut k0_i32), arg_ptr(&mut a0_f32), arg_ptr(&mut t1_f32),
                ];
                unsafe {
                    drv.launch(pk.tc_readout_fwd_distill, (n_tok.div_ceil(64) as u32, 1, 1), (256, 1, 1), 0, &mut ro_tc)?;
                }
            }
        } else if cfg.vocab_size > 4096 {
            let pk = p13_readout.ok_or("vocab > 4096 eval requires P13Kernels")?;
            let mut k0_i32 = 0i32;
            let mut a0_f32 = 0.0f32;
            let mut t1_f32 = 1.0f32;
            let mut ro_p = [
                eval_rap,
                eval_ran,
                d_targets.as_param(),
                d_mask.as_param(),
                d_voc_pos.as_param(),
                d_voc_neg.as_param(),
                d_voc_scale.as_param(),
                d_voc_bias.as_param(),
                null_param(&null_ptr),
                null_param(&null_ptr),
                null_param(&null_ptr),
                null_param(&null_ptr),
                d_pred_tok.as_param(),
                d_accum_loss.as_param(),
                null_param(&null_ptr),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut ro_i32),
                arg_ptr(&mut vocab_i32),
                arg_ptr(&mut k0_i32),
                arg_ptr(&mut a0_f32),
                arg_ptr(&mut t1_f32),
            ];
            unsafe {
                drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut ro_p)?;
            }
        } else {
            let mut ro_params = [
                eval_rap,
                eval_ran,
                d_targets.as_param(),
                d_mask.as_param(),
                d_voc_pos.as_param(),
                d_voc_neg.as_param(),
                d_voc_scale.as_param(),
                d_voc_bias.as_param(),
                null_param(&null_ptr),
                null_param(&null_ptr),
                d_pred_tok.as_param(),
                d_accum_loss.as_param(),
                null_param(&null_ptr),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut ro_i32),
                arg_ptr(&mut vocab_i32),
            ];
            unsafe {
                drv.launch(k.full_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut ro_params)?;
            }
        }
    }

    drv.synchronize()?;
    let acc = drv.dtoh_copy(d_accum_loss)?;
    let cnt = (acc[1] as f64).max(1.0);
    let nll = (acc[0] as f64) / cnt;
    Ok(EvalMetrics {
        nll,
        bpt: nll / LN_2,
        top1_tok_acc_pct: (acc[2] as f64) * 100.0 / cnt,
        count: cnt,
    })
}

struct MoE2I2IBlockQ12Gpu<'a> {
    w_r1_q12: DeviceBuf<'a, i16>,
    w_r2_q12: DeviceBuf<'a, i16>,
    b1_q12: DeviceBuf<'a, i32>,
    b2_q12: DeviceBuf<'a, i32>,
}

struct S3CParityGpu<'a, 'b> {
    pk: &'b P13Kernels,
    uor4_blks: &'b mut [UorAddr4Block<'a>],
    moe_gpu: Option<(&'b mut MoE2I2ITables<'a>, &'b mut [MoE2I2IBlockQ12Gpu<'a>], &'b mut MoE2I2IScratch<'a>, i32, i32)>,
    b1_b: &'b mut B1Bufs<'a>,
    fi8_b: &'b mut FwdI8Bufs<'a>,
}

/// Verifies 100% FULL-MODEL BIT-EXACT PARITY between GPU forward kernels and CPU `forward_step_exact`
/// on the disk-reloaded UORL v10 `.uor-lut` across 32 autoregressive steps (every token & carrier dim!).
#[allow(clippy::too_many_arguments)]
fn verify_full_model_gpu_cpu_parity(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    cfg: TierConfig,
    s_inter: usize,
    ro_dim: usize,
    reloaded_cpu_model: &UorlV2Model,
    d_embed_q8: &mut DeviceBuf<'_, i16>,
    gpu_blocks: &mut [GpuBlock<'_>],
    d_ro_pos: &mut DeviceBuf<'_, u64>,
    d_ro_neg: &mut DeviceBuf<'_, u64>,
    d_ro_scale: &mut DeviceBuf<'_, i16>,
    d_voc_pos: &mut DeviceBuf<'_, u64>,
    d_voc_neg: &mut DeviceBuf<'_, u64>,
    d_voc_scale: &mut DeviceBuf<'_, i16>,
    d_voc_bias: &mut DeviceBuf<'_, i16>,
    cpu_v10: Option<&UorlV10Model>,
    mut s3b_gpu: Option<(&Stage3BParams, &mut DeviceBuf<'_, i16>, Option<&mut Stage3BCl06Gpu<'_>>)>,
    mut s3p_gpu: Option<(&S3PrimaryParams, &P13Kernels, &mut S3NativeTables<'_>, &mut [S3NativeBlock<'_>])>,
    mut hopf_gpu: Option<(&P13Kernels, &mut [Hopf2IHamBlock<'_>], &mut B1Bufs<'_>, &mut FwdI8Bufs<'_>)>,
    mut s3c_gpu: Option<S3CParityGpu<'_, '_>>,
    p13_readout: Option<&P13Kernels>,
    mut csr_gpu: Option<&mut CsrReadoutGpu<'_>>,
    mut mtp_gpu: Option<&mut MtpGpu<'_>>,
    mut engram_gpu: Option<(&P13Kernels, &mut GpuEngram<'_>)>,
) -> Result<u64, String> {
    let t_len = 32usize;
    let d = cfg.d_model;
    let wpr_d = d / 64;
    let wpr_ro = ro_dim / 64;
    let null_ptr: CUdeviceptr = 0;
    let has_s3c = s3c_gpu.is_some();
    let has_s3c_moe = s3c_gpu.as_ref().is_some_and(|s| s.moe_gpu.is_some());

    let test_tokens: Vec<u16> = (0..t_len)
        .map(|t| ((t * 173 + 29) % cfg.vocab_size) as u16)
        .collect();
    let test_targets: Vec<u16> = (0..t_len)
        .map(|t| (((t + 1) * 173 + 29) % cfg.vocab_size) as u16)
        .collect();
    let test_mask = vec![1u8; t_len];
    let test_spk: Vec<u8> = (0..t_len).map(|t| (t & 1) as u8).collect();

    let mut d_toks = drv.htod_copy(&test_tokens)?;
    let mut d_tgts = drv.htod_copy(&test_targets)?;
    let mut d_msk = drv.htod_copy(&test_mask)?;
    let qk_dim = cfg.num_heads * k.shm;
    let mut d_carriers = drv.alloc_zeros::<i32>(t_len * d)?;
    let s3b_t_up = s3b_gpu.as_ref().map_or(1, |(p, _, _)| (t_len / p.stride).max(1));
    let mut d_s3b_lower = drv.alloc_zeros::<i32>(if s3b_gpu.is_some() { t_len * d } else { 1 })?;
    let mut d_s3b_up = drv.alloc_zeros::<i32>(if s3b_gpu.is_some() { s3b_t_up * d } else { 1 })?;
    let mut d_pre_normed = drv.alloc_zeros::<i32>(t_len * d)?;
    let mut d_q_proj = drv.alloc_zeros::<i32>(t_len * qk_dim)?;
    let mut d_k_proj = drv.alloc_zeros::<i32>(t_len * qk_dim)?;
    let mut d_v_proj = drv.alloc_zeros::<i32>(t_len * d)?;
    let mut d_ap = drv.alloc_zeros::<u64>(t_len * ACT_PLANES * wpr_d)?;
    let mut d_an = drv.alloc_zeros::<u64>(t_len * ACT_PLANES * wpr_d)?;
    let mut d_act_i8 = drv.alloc_zeros::<i8>(if hopf_gpu.is_some() || has_s3c { t_len * d } else { 1 })?;
    let mut d_ro_vec = drv.alloc_zeros::<i32>(t_len * ro_dim)?;
    let mut d_rap = drv.alloc_zeros::<u64>(t_len * ACT_PLANES * wpr_ro)?;
    let mut d_ran = drv.alloc_zeros::<u64>(t_len * ACT_PLANES * wpr_ro)?;
    let mut d_eids = drv.alloc_zeros::<u32>(t_len * 2)?;
    let mut d_ew = drv.alloc_zeros::<i32>(t_len * 2)?;
    let mut d_pred = drv.alloc_zeros::<u32>(t_len)?;
    let mut d_u4_hid = drv.alloc_zeros::<i32>(if has_s3c && !has_s3c_moe { t_len * 2 * cfg.expert_inter } else { 1 })?;
    let moe_slots = t_len * MOE_2I2I_ACTIVE_K;
    let mut d_moe_pi1 = drv.alloc_zeros::<u32>(if has_s3c_moe { moe_slots } else { 1 })?;
    let mut d_moe_pi2 = drv.alloc_zeros::<u32>(if has_s3c_moe { moe_slots } else { 1 })?;
    let mut d_moe_wq = drv.alloc_zeros::<i32>(if has_s3c_moe { moe_slots } else { 1 })?;
    let mut d_moe_e240 = drv.alloc_zeros::<u32>(if has_s3c_moe { moe_slots * 2 } else { 1 })?;
    let mut d_moe_wq240 = drv.alloc_zeros::<i32>(if has_s3c_moe { moe_slots * 2 } else { 1 })?;
    let mut d_moe_hid = drv.alloc_zeros::<i32>(if has_s3c_moe { moe_slots * MOE_2I2I_MICRO_INTER } else { 1 })?;
    let mut d_moe_hq8 = drv.alloc_zeros::<i8>(if has_s3c_moe { moe_slots * 2 * MOE_2I2I_MICRO_INTER } else { 1 })?;
    let mut d_moe_sh_hid = drv.alloc_zeros::<i32>(if has_s3c_moe { t_len * s_inter } else { 1 })?;

    let mut n_i32 = t_len as i32;
    let mut b_i32 = 1i32;
    let mut t_i32 = t_len as i32;
    let mut d_i32 = d as i32;
    let mut nh_i32 = cfg.num_heads as i32;
    let mut qk_i32 = qk_dim as i32;
    let mut ne_i32 = cfg.num_experts as i32;
    let mut sinter_i32 = s_inter as i32;
    let mut inter_i32 = cfg.expert_inter as i32;
    let mut ro_i32 = ro_dim as i32;
    let mut vocab_i32 = cfg.vocab_size as i32;
    let mut ov_yes = 1i32;
    let mut ov_no = 0i32;

    let mut emb_params = [
        d_toks.as_param(),
        d_embed_q8.as_param(),
        d_carriers.as_param(),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut vocab_i32),
    ];
    unsafe {
        drv.launch(k.embed_fwd, (t_len as u32, 1, 1), (d.min(256) as u32, 1, 1), 0, &mut emb_params)?;
    }

    for (fbi, gb) in gpu_blocks.iter_mut().enumerate() {
        let mut t_blk = t_len;
        let mut use_s3b_up = false;
        if let Some((s3b, _, cl06_opt)) = s3b_gpu.as_mut() {
            if fbi == s3b.n_low {
                let mut st_i = s3b.stride as i32;
                let mut pool_params = [
                    d_carriers.as_param(),
                    d_s3b_lower.as_param(),
                    d_s3b_up.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut st_i),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(k.s3b_chunk_pool_fwd, (s3b_t_up as u32, 1, 1), (256, 1, 1), 0, &mut pool_params)?;
                    if let Some(cl06) = cl06_opt.as_mut() {
                        cl06.launch_select_apply_fwd(drv, k, &mut d_s3b_up, s3b_t_up, d)?;
                    }
                }
            }
            if fbi >= s3b.n_low && fbi < s3b.n_low + s3b.n_up {
                t_blk = s3b_t_up;
                use_s3b_up = true;
            }
        }
        let mut t_blk_i32 = t_blk as i32;
        let mut n_blk_i32 = t_blk as i32;
        let cur_car: &mut DeviceBuf<'_, i32> = if use_s3b_up { &mut d_s3b_up } else { &mut d_carriers };

        let mut pre_pack_params = [
            cur_car.as_param(),
            d_ap.as_param(),
            d_an.as_param(),
            null_param(&null_ptr),
            d_pre_normed.as_param(),
            arg_ptr(&mut ov_no),
            arg_ptr(&mut n_blk_i32),
            arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(k.pack_rms_int4, (t_blk as u32, 1, 1), (256, 1, 1), 0, &mut pre_pack_params)?;
        }

        let mut qk_params = [
            d_ap.as_param(),
            d_an.as_param(),
            gb.wq_pos.as_param(),
            gb.wq_neg.as_param(),
            gb.wq_scale.as_param(),
            gb.wk_pos.as_param(),
            gb.wk_neg.as_param(),
            gb.wk_scale.as_param(),
            d_q_proj.as_param(),
            d_k_proj.as_param(),
            arg_ptr(&mut n_blk_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut qk_i32),
        ];
        unsafe {
            drv.launch(k.qk_proj_fwd, (t_blk as u32, 1, 1), (256, 1, 1), 0, &mut qk_params)?;
        }

        let mut v_params = [
            d_ap.as_param(),
            d_an.as_param(),
            gb.wv_pos.as_param(),
            gb.wv_neg.as_param(),
            gb.wv_scale.as_param(),
            d_v_proj.as_param(),
            arg_ptr(&mut n_blk_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(k.ro_proj_fwd, (t_blk as u32, 1, 1), (256, 1, 1), 0, &mut v_params)?;
        }

        let mut hopf_params = [
            d_pre_normed.as_param(),
            cur_car.as_param(),
            d_q_proj.as_param(),
            d_k_proj.as_param(),
            d_v_proj.as_param(),
            gb.w_conv.as_param(),
            gb.w_rotor.as_param(),
            gb.w_sh_k.as_param(),
            gb.w_sh_q.as_param(),
            gb.w_sh_out.as_param(),
            null_param(&null_ptr),
            null_param(&null_ptr),
            null_param(&null_ptr),
            arg_ptr(&mut b_i32),
            arg_ptr(&mut t_blk_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut nh_i32),
        ];
        unsafe {
            launch_mixer_fwd(drv, k, &mut hopf_params, null_param(&null_ptr), 1, d, cfg.num_heads)?;
        }
        if let Some((s3p, pk, tbl, s3_blks)) = s3p_gpu.as_mut() {
            let cur_car_ptr = cur_car.as_param();
            unsafe {
                launch_s3_primary_serving_fwd(
                    drv, pk, tbl, &mut s3_blks[fbi],
                    d_pre_normed.as_param(), d_q_proj.as_param(), d_v_proj.as_param(), cur_car_ptr,
                    1, t_blk, d, qk_dim, cfg.num_heads, s3p.coupling_k_q15 as i32,
                )?;
            }
        }

        let mut pack_params = [
            cur_car.as_param(),
            d_ap.as_param(),
            d_an.as_param(),
            if hopf_gpu.is_some() || has_s3c { d_act_i8.as_param() } else { null_param(&null_ptr) },
            null_param(&null_ptr),
            arg_ptr(&mut ov_yes),
            arg_ptr(&mut n_blk_i32),
            arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(k.pack_rms_int4, (t_blk as u32, 1, 1), (256, 1, 1), 0, &mut pack_params)?;
        }

        if !has_s3c_moe {
            let mut router_params = [
                d_ap.as_param(),
                d_an.as_param(),
                gb.wgate_pos.as_param(),
                gb.wgate_neg.as_param(),
                gb.wgate_scale.as_param(),
                gb.router_bias.as_param(),
                d_eids.as_param(),
                d_ew.as_param(),
                null_param(&null_ptr),
                arg_ptr(&mut n_blk_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut ne_i32),
            ];
            unsafe {
                drv.launch(k.h4_router_fwd, (t_blk as u32, 1, 1), (256, 1, 1), 0, &mut router_params)?;
            }
        }

        let mut exp_params = [
            d_ap.as_param(),
            d_an.as_param(),
            d_eids.as_param(),
            d_ew.as_param(),
            gb.shared_up_pos.as_param(),
            gb.shared_up_neg.as_param(),
            gb.shared_up_scale.as_param(),
            gb.shared_dn_pos.as_param(),
            gb.shared_dn_neg.as_param(),
            gb.shared_dn_scale.as_param(),
            gb.up_pos.as_param(),
            gb.up_neg.as_param(),
            gb.up_scale.as_param(),
            gb.down_pos.as_param(),
            gb.down_neg.as_param(),
            gb.down_scale.as_param(),
            cur_car.as_param(),
            null_param(&null_ptr),
            if has_s3c && !has_s3c_moe { d_u4_hid.as_param() } else { null_param(&null_ptr) },
            arg_ptr(&mut n_blk_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut sinter_i32),
            arg_ptr(&mut inter_i32),
        ];
        if let Some(ref mut s3c) = s3c_gpu {
            if let Some((m_tbl, q12_blks, ref mut ms, cb_q15, cd_q15)) = s3c.moe_gpu.as_mut() {
                let q12_b = &mut q12_blks[fbi];
                let mut m_ro_i = d as i32;
                let mut rp = [
                    d_act_i8.as_param(),
                    q12_b.w_r1_q12.as_param(),
                    q12_b.w_r2_q12.as_param(),
                    q12_b.b1_q12.as_param(),
                    q12_b.b2_q12.as_param(),
                    d_moe_pi1.as_param(),
                    d_moe_pi2.as_param(),
                    d_moe_wq.as_param(),
                    d_moe_e240.as_param(),
                    d_moe_wq240.as_param(),
                    arg_ptr(&mut n_blk_i32),
                    arg_ptr(&mut m_ro_i),
                ];
                let grid_e: u32 = if *cd_q15 == 0 { 120 } else { 240 };
                let u4 = &mut s3c.uor4_blks[fbi];
                let mut minter_i = MOE_2I2I_MICRO_INTER as i32;
                let mut d_u = d as i32;
                let mut d_j = d as i32;
                let mut minter_j = MOE_2I2I_MICRO_INTER as i32;
                let n_slots = t_blk * MOE_2I2I_ACTIVE_K;
                let mut ns_i = n_slots as i32;
                let (mut cbq_i, mut cdq_i) = (*cb_q15, *cd_q15);
                let mut s_i = s_inter as i32;
                let cur_car_ptr = cur_car.as_param();
                unsafe {
                    drv.launch(s3c.pk.moe_2i2i_route_q12, (t_blk.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &mut rp)?;
                    launch_route_buckets_r(drv, k, d_moe_e240.as_param(), s3c.b1_b, 12 * t_blk, 240)?;
                    let mut pu = [
                        d_act_i8.as_param(),
                        u4.up_w8.as_param(),
                        u4.up_g.as_param(),
                        s3c.b1_b.perm.as_param(),
                        s3c.b1_b.starts.as_param(),
                        ms.u_raw_i64.as_param(),
                        arg_ptr(&mut minter_i),
                        arg_ptr(&mut d_u),
                    ];
                    drv.launch(s3c.pk.moe_2i2i_uor_addr4_up_raw, (grid_e, 1, 1), (128, 1, 1), 0, &mut pu)?;
                    let mut prot = [
                        ms.u_raw_i64.as_param(),
                        d_moe_pi2.as_param(),
                        m_tbl.quats_q15.as_param(),
                        d_moe_hid.as_param(),
                        d_moe_hq8.as_param(),
                        arg_ptr(&mut ns_i),
                        arg_ptr(&mut cbq_i),
                        arg_ptr(&mut cdq_i),
                    ];
                    drv.launch(s3c.pk.moe_2i2i_rot_up, (n_slots.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut prot)?;
                    let mut pd = [
                        d_moe_hq8.as_param(),
                        u4.down_w8.as_param(),
                        u4.down_g.as_param(),
                        s3c.b1_b.perm.as_param(),
                        s3c.b1_b.starts.as_param(),
                        d_moe_wq240.as_param(),
                        s3c.fi8_b.contrib.as_param(),
                        arg_ptr(&mut d_j),
                        arg_ptr(&mut minter_j),
                    ];
                    drv.launch(s3c.pk.uor_addr4_fwd_i8_down, (grid_e, (d / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
                    let mut pc = [
                        d_ap.as_param(),
                        d_an.as_param(),
                        gb.shared_up_pos.as_param(),
                        gb.shared_up_neg.as_param(),
                        gb.shared_up_scale.as_param(),
                        gb.shared_dn_pos.as_param(),
                        gb.shared_dn_neg.as_param(),
                        gb.shared_dn_scale.as_param(),
                        s3c.fi8_b.contrib.as_param(),
                        cur_car_ptr,
                        d_moe_sh_hid.as_param(),
                        arg_ptr(&mut n_blk_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut s_i),
                        arg_ptr(&mut cbq_i),
                        arg_ptr(&mut cdq_i),
                    ];
                    drv.launch(s3c.pk.moe_2i2i_combine_fwd, (t_blk as u32, 1, 1), (256, 1, 1), 0, &mut pc)?;
                }
            } else {
                let mut p2 = exp_params.to_vec();
                p2.push(gb.up_deq.as_param());
                p2.push(gb.down_deq.as_param());
                unsafe {
                    launch_uor_addr4_fwd_i8(
                        drv, k, s3c.pk, &p2, d_act_i8.as_param(), &mut s3c.uor4_blks[fbi],
                        s3c.b1_b, s3c.fi8_b, t_blk, d, cfg.expert_inter, cfg.num_experts,
                    )?;
                }
            }
        } else if let Some((pk, ref mut h_blks, ref mut b1_b, ref mut fi8_b)) = hopf_gpu.as_mut() {
            let mut p2 = exp_params.to_vec();
            p2.push(gb.up_deq.as_param());
            p2.push(gb.down_deq.as_param());
            unsafe {
                launch_hopf2i_ham_fwd_i8(
                    drv, k, pk, &p2, d_act_i8.as_param(), &mut h_blks[fbi],
                    b1_b, fi8_b, t_blk, d, cfg.expert_inter, cfg.num_experts,
                )?;
            }
        } else if k.code == 3 {
            let mut p2 = exp_params.to_vec();
            p2.push(gb.up_deq.as_param());
            p2.push(gb.down_deq.as_param());
            unsafe {
                drv.launch(k.experts_fwd_e8v10, (t_blk as u32, 1, 1), (256, 1, 1), 0, &mut p2)?;
            }
        } else {
            unsafe {
                drv.launch(k.experts_fwd, (t_blk as u32, 1, 1), (256, 1, 1), 0, &mut exp_params)?;
            }
        }

        if !use_s3b_up {
            if let Some((pk, ref mut eng)) = engram_gpu.as_mut() {
                unsafe {
                    launch_engram_fwd_after_block(
                        drv, k, pk, eng, fbi, &mut d_toks, cur_car, t_len, t_len, d, cfg.vocab_size, 0, false,
                    )?;
                }
            }
        }
        if let Some((s3b, d_w_up_inj, cl06_opt)) = s3b_gpu.as_mut() {
            if fbi + 1 == s3b.n_low + s3b.n_up {
                if let Some(cl06) = cl06_opt.as_mut() {
                    unsafe {
                        cl06.launch_apply_inv(drv, k, &mut d_s3b_up, s3b_t_up, d)?;
                    }
                }
                let mut st_i = s3b.stride as i32;
                let mut inj_params = [
                    d_s3b_lower.as_param(),
                    d_s3b_up.as_param(),
                    d_w_up_inj.as_param(),
                    d_carriers.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut st_i),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(k.s3b_chunk_inject_fwd, (t_len as u32, 1, 1), (256, 1, 1), 0, &mut inj_params)?;
                }
            }
        }
    }

    let mut fpack_params = [
        d_carriers.as_param(),
        d_ap.as_param(),
        d_an.as_param(),
        null_param(&null_ptr),
        null_param(&null_ptr),
        arg_ptr(&mut ov_no),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut d_i32),
    ];
    unsafe {
        drv.launch(k.pack_rms_int4, (t_len as u32, 1, 1), (256, 1, 1), 0, &mut fpack_params)?;
    }

    let is_direct_ro = d_ro_scale.len == 0;
    let (par_rap, par_ran) = if is_direct_ro {
        (d_ap.as_param(), d_an.as_param())
    } else {
        let mut rop_params = [
            d_ap.as_param(),
            d_an.as_param(),
            d_ro_pos.as_param(),
            d_ro_neg.as_param(),
            d_ro_scale.as_param(),
            d_ro_vec.as_param(),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut ro_i32),
        ];
        unsafe {
            drv.launch(k.ro_proj_fwd, (t_len as u32, 1, 1), (256, 1, 1), 0, &mut rop_params)?;
        }

        let mut rpack_params = [
            d_ro_vec.as_param(),
            d_rap.as_param(),
            d_ran.as_param(),
            null_param(&null_ptr),
            null_param(&null_ptr),
            arg_ptr(&mut ov_no),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut ro_i32),
        ];
        unsafe {
            drv.launch(k.pack_rms_int4, (t_len as u32, 1, 1), (256, 1, 1), 0, &mut rpack_params)?;
        }
        (d_rap.as_param(), d_ran.as_param())
    };

    if let Some(csr) = csr_gpu.as_deref_mut() {
        let pk = p13_readout.ok_or("csr_readout parity requires P13Kernels")?;
        let mut k_cells_i32 = csr.top_k_cells;
        let mut csr_params = [
            par_rap,
            par_ran,
            csr.c_pos.as_param(),
            csr.c_neg.as_param(),
            csr.c_scale.as_param(),
            csr.cell_bias_q8.as_param(),
            csr.cell_offsets.as_param(),
            csr.cell_tokens.as_param(),
            d_voc_pos.as_param(),
            d_voc_neg.as_param(),
            d_voc_scale.as_param(),
            d_voc_bias.as_param(),
            d_pred.as_param(),
            null_param(&null_ptr),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut ro_i32),
            arg_ptr(&mut vocab_i32),
            arg_ptr(&mut k_cells_i32),
        ];
        unsafe {
            drv.launch(pk.csr_readout_fwd, (t_len as u32, 1, 1), (256, 1, 1), 0, &mut csr_params)?;
        }
    } else if cfg.vocab_size > 4096 {
        let pk = p13_readout.ok_or("vocab > 4096 parity requires P13Kernels")?;
        let mut k0_i32 = 0i32;
        let mut a0_f32 = 0.0f32;
        let mut t1_f32 = 1.0f32;
        let mut ro_p = [
            par_rap,
            par_ran,
            d_tgts.as_param(),
            d_msk.as_param(),
            d_voc_pos.as_param(),
            d_voc_neg.as_param(),
            d_voc_scale.as_param(),
            d_voc_bias.as_param(),
            null_param(&null_ptr),
            null_param(&null_ptr),
            null_param(&null_ptr),
            null_param(&null_ptr),
            d_pred.as_param(),
            null_param(&null_ptr),
            null_param(&null_ptr),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut ro_i32),
            arg_ptr(&mut vocab_i32),
            arg_ptr(&mut k0_i32),
            arg_ptr(&mut a0_f32),
            arg_ptr(&mut t1_f32),
        ];
        unsafe {
            drv.launch(pk.readout_fwd_distill, (t_len as u32, 1, 1), (256, 1, 1), 0, &mut ro_p)?;
        }
    } else {
        let mut ro_params = [
            par_rap,
            par_ran,
            d_tgts.as_param(),
            d_msk.as_param(),
            d_voc_pos.as_param(),
            d_voc_neg.as_param(),
            d_voc_scale.as_param(),
            d_voc_bias.as_param(),
            null_param(&null_ptr),
            null_param(&null_ptr),
            d_pred.as_param(),
            null_param(&null_ptr),
            null_param(&null_ptr),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut ro_i32),
            arg_ptr(&mut vocab_i32),
        ];
        unsafe {
            drv.launch(k.full_readout_fwd, (t_len as u32, 1, 1), (256, 1, 1), 0, &mut ro_params)?;
        }
    }
    drv.synchronize()?;

    let gpu_mtp_drafts: Option<(usize, Vec<u32>)> = if let Some(mgpu) = mtp_gpu.as_deref_mut() {
        let pk = p13_readout.ok_or("mtp parity requires P13Kernels")?;
        let nh_m = mgpu.num_heads as usize;
        let mut d_mtp_out = drv.alloc_zeros::<u32>(t_len * nh_m)?;
        mgpu.launch_draft_fwd(
            drv, pk, &mut d_ap, &mut d_an, csr_gpu,
            d_voc_pos, d_voc_neg, d_voc_scale, d_voc_bias,
            &mut d_mtp_out, t_len, cfg.vocab_size,
        )?;
        drv.synchronize()?;
        Some((nh_m, drv.dtoh_copy(&d_mtp_out)?))
    } else {
        None
    };

    let gpu_preds = drv.dtoh_copy(&d_pred)?;
    let gpu_carriers = drv.dtoh_copy(&d_carriers)?;

    let mut cpu_state = UorlV2State::new(&reloaded_cpu_model.header);
    let mut checksum: u64 = if cpu_v10.is_some() { V10_PARITY_SEED } else { 0x554F_524C_0008_0000 };
    for t in 0..t_len {
        let phase = if test_spk[t] == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
        let (cpu_pred, _, _) = match cpu_v10 {
            Some(m) => m.forward_step(&mut cpu_state, test_tokens[t] as u32, phase, false),
            None => forward_step_exact(reloaded_cpu_model, &mut cpu_state, test_tokens[t] as u32, phase, false),
        };
        let gpu_c_slice = &gpu_carriers[t * d..(t + 1) * d];
        if cpu_state.carrier.as_slice() != gpu_c_slice {
            for idx in 0..d {
                if cpu_state.carrier[idx] != gpu_c_slice[idx] {
                    return Err(format!(
                        "FULL-MODEL PARITY FAILURE at step t={t}, dim={idx}: CPU carrier={} vs GPU carrier={}",
                        cpu_state.carrier[idx], gpu_c_slice[idx]
                    ));
                }
            }
        }
        if cpu_pred != gpu_preds[t] {
            return Err(format!(
                "FULL-MODEL PARITY FAILURE at step t={t}: CPU pred={} vs GPU pred={}",
                cpu_pred, gpu_preds[t]
            ));
        }
        if let Some((nh_m, ref g_drafts)) = gpu_mtp_drafts {
            let cpu_drafts = mtp_draft_tokens_exact(reloaded_cpu_model, &cpu_state);
            if cpu_drafts.len() != nh_m {
                return Err(format!(
                    "MTP PARITY FAILURE: cpu drafts len {} != gpu num_heads {nh_m}",
                    cpu_drafts.len()
                ));
            }
            for k_m in 0..nh_m {
                let gd = g_drafts[t * nh_m + k_m];
                if cpu_drafts[k_m] != gd {
                    return Err(format!(
                        "MTP DRAFT PARITY FAILURE at step t={t}, head k={k_m}: CPU draft={cpu_drafts:?} vs GPU draft={gd}"
                    ));
                }
            }
        }
        checksum = checksum
            .wrapping_mul(6364136223846793005)
            .wrapping_add(cpu_pred as u64);
    }

    Ok(checksum)
}

pub fn verify_p2a_step1_parity(cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    let base = Gate1Config {
        tier: cfg,
        smoke_test: true,
        diag_bigram: false,
        freeze_blocks: false,
        tokens_path: None,
        mask_path: None,
        tokenizer_path: None,
        out_path: "/tmp/p2a_parity.uor-lut".to_string(),
        resume_path: None,
        start_cursor: 0,
        max_tokens: None,
        steps: 1,
        batch: 2,
        seq_len: 128,
        lr: 0.0020,
        eval_every: 10,
        turn_aligned: false,
        clip_norm: 1e30,
        warmup_frac: 0.0,
        router_ema: false,
        log_every: 10,
        diag_every: 0,
        stop_at_step: 1,
        save_steps: Vec::new(),
        grad_compare: false,
        grad_compare_steps: 1,
        weight_code: 7,
        v10_run: None,
        v10_data: None,
        carrier_exact_bwd: true,
        norm_true_scale: true,
        mid_norm_penalty: 4.0,
        conv_gain_max: 1.20,
        w_sh_out_init_q10: 2048,
        mem_mode: 10,
        num_blocks_override: Some(2),
        shared_inter_override: None,
        stage3a_split_block: 0,
        stage3a_target_frac: 1.0,
        stage3a_random: false,
        stage3b_layout: None,
        stage3b_stride: 4,
        stage3b_cl06: false,
        stage3b_cl06_null: 0,
        tc_trunk: true,
        s3_harmonics_native: true,
        s3_primary: true,
        s3_bandlimit: 1,
        s3_null: S3NullMode::None,
        s3_grad_route: S3GradRoute::All,
        s3_grow_sched: HarmonicGrowthSchedule::disabled(),
        s3_sobolev: false,
        wigner_d: false,
        wigner_d_null: WignerDNullArg::None,
        hopf_fibre_mode: 0,
        uor_addr_tiles: 32,
        uor_addr4_cb_lr_mult: 24.0,
        uor_addr4_cb_wd: 0.05,
        moe_2i2i: true,
        moe_2i2i_grow_sched: MoE2I2IGrowthSchedule::disabled(),
        moe_2i2i_lr_mult: 1.0,
        surprise_bwd_keep: 1.0,
        surprise_bwd_win: 128,
        surprise_bwd_random: false,
        surprise_force_compact: false,
        chunk_bwd_scan: false,
        opt_low_state: false,
        vocab_size_override: None,
        build_csr_topk: None,
        distill_uord: None,
        distill_alpha: 0.0,
        distill_temp: 1.0,
        mtp_heads: 0,
        train_csr_centroids: false,
        rlvr_rollouts: None,
        rlvr_kl_beta: 0.05,
        rlvr_replay_data: None,
        rlvr_replay_every: 0,
        rlvr_neg_scale: 1.0,
        direct_readout: false,
        init_qwen4_bundle: None,
        freeze_embed_readout_steps: 0,
        engram_on: false,
        engram_rows: 16384,
        engram_sites: Vec::new(),
        engram_null_perm: false,
        engram_lr_mult: 4.0,
        tile4_l2_scale: false,
    };
    let tensor_rel_cos = |a: &[f32], b: &[f32]| -> (f64, f64, f64) {
        let mut num = 0.0f64;
        let mut da = 0.0f64;
        let mut db = 0.0f64;
        let mut dot = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let fx = x as f64;
            let fy = y as f64;
            let df = fx - fy;
            num += df * df;
            da += fx * fx;
            db += fy * fy;
            dot += fx * fy;
        }
        let rel = if da <= 1e-30 && db <= 1e-30 { 0.0 } else { (num / da.max(db).max(1e-30)).sqrt() };
        let cos = if da <= 1e-30 && db <= 1e-30 { 1.0 } else { dot / (da * db).sqrt().max(1e-30) };
        (rel, cos, da.max(db))
    };
    for (tag, wc, m2, s3p) in [("S3C-Full-v2", 7, true, true), ("V11F-E8", 3, false, false)] {
        let mut cfg_off = base.clone();
        cfg_off.weight_code = wc;
        cfg_off.moe_2i2i = m2;
        cfg_off.s3_primary = s3p;
        cfg_off.s3_harmonics_native = s3p;
        let mut cfg_on = cfg_off.clone();
        cfg_on.surprise_force_compact = true;
        let mut g_off0: Vec<(String, Vec<f32>)> = Vec::new();
        let mut g_off1: Vec<(String, Vec<f32>)> = Vec::new();
        let mut g_on: Vec<(String, Vec<f32>)> = Vec::new();
        run_gate1_inner(cfg_off.clone(), Some(&mut g_off0))?;
        run_gate1_inner(cfg_off, Some(&mut g_off1))?;
        run_gate1_inner(cfg_on, Some(&mut g_on))?;
        assert_eq!(g_off0.len(), g_off1.len(), "P2A OFF grad dump len mismatch");
        assert_eq!(g_off0.len(), g_on.len(), "P2A ON grad dump len mismatch");

        let mut tot_elems = 0usize;
        let (mut oo_num, mut oo_den, mut oo_bit) = (0.0f64, 0.0f64, 0usize);
        let (mut on_num, mut on_den, mut on_bit) = (0.0f64, 0.0f64, 0usize);
        let (mut worst_rel, mut worst_cos, mut worst_name) = (0.0f64, 1.0f64, String::new());
        let (mut worst_oo_rel, mut worst_oo_name) = (0.0f64, String::new());
        for i in 0..g_off0.len() {
            let (ref n0, ref a0) = g_off0[i];
            let (ref n1, ref a1) = g_off1[i];
            let (ref n2, ref a2) = g_on[i];
            assert_eq!(n0, n1);
            assert_eq!(n0, n2);
            assert_eq!(a0.len(), a1.len());
            assert_eq!(a0.len(), a2.len());
            tot_elems += a0.len();

            for j in 0..a0.len() {
                let x0 = a0[j] as f64;
                let x1 = a1[j] as f64;
                let x2 = a2[j] as f64;
                let d01 = x0 - x1;
                let d02 = x0 - x2;
                oo_num += d01 * d01;
                oo_den += x0 * x0;
                on_num += d02 * d02;
                on_den += x0 * x0;
                if a0[j].to_bits() != a1[j].to_bits() { oo_bit += 1; }
                if a0[j].to_bits() != a2[j].to_bits() { on_bit += 1; }
            }

            let (t_oo_rel, _, _) = tensor_rel_cos(a0, a1);
            if t_oo_rel > worst_oo_rel {
                worst_oo_rel = t_oo_rel;
                worst_oo_name = n0.clone();
            }
            let (t_rel, t_cos, t_norm2) = tensor_rel_cos(a0, a2);
            if t_rel > worst_rel {
                worst_rel = t_rel;
                worst_cos = t_cos;
                worst_name = n0.clone();
            } else if t_cos < worst_cos {
                worst_cos = t_cos;
            }
            if t_norm2 > 1e-30 {
                assert!(
                    t_rel < 1e-5 && t_cos > 0.999999,
                    "[G-P2A-FULL-PARITY] {tag} tensor `{n0}` failed: on_vs_off rel_l2={t_rel:.3e} cos={t_cos:.9} (off_vs_off={t_oo_rel:.3e})"
                );
            } else {
                assert_eq!(t_rel, 0.0, "[G-P2A-FULL-PARITY] {tag} zero tensor `{n0}` became non-zero under compaction");
            }
        }
        let off_vs_off_rel = (oo_num / oo_den.max(1e-30)).sqrt();
        let on_vs_off_rel = (on_num / on_den.max(1e-30)).sqrt();
        let global_limit = (off_vs_off_rel * 3.0).max(1e-6);
        assert!(
            on_vs_off_rel <= global_limit,
            "[G-P2A-FULL-PARITY] {tag} global mismatch: on_vs_off={on_vs_off_rel:.3e} > limit={global_limit:.3e} (off_vs_off={off_vs_off_rel:.3e}, worst={worst_name}:{worst_rel:.3e})"
        );
        println!(
            "  [G-P2A-FULL-PARITY] {tag} ({} tensors, {tot_elems} elems): off_vs_off={off_vs_off_rel:.3e} (bit_mism={oo_bit}, worst={worst_oo_name}:{worst_oo_rel:.3e}) | on_vs_off={on_vs_off_rel:.3e} (<= {global_limit:.3e}, bit_mism={on_bit}) | worst_tensor={worst_name} rel_l2={worst_rel:.3e} (<1e-5) cos={worst_cos:.9} (>0.999999) | PASS",
            g_off0.len()
        );
    }
    Ok(())
}

struct MtpTrainHead<'a> {
    pos: DeviceBuf<'a, u64>,
    neg: DeviceBuf<'a, u64>,
    scale: DeviceBuf<'a, i16>,
    shadow: DeviceBuf<'a, f32>,
    m: DeviceBuf<'a, f32>,
    v: DeviceBuf<'a, f32>,
    grad: DeviceBuf<'a, f32>,
}

struct MtpTrainScratch<'a> {
    d_tgt: DeviceBuf<'a, u16>,
    d_msk: DeviceBuf<'a, u8>,
    d_ro_vec: DeviceBuf<'a, i32>,
    d_ro_pos: DeviceBuf<'a, u64>,
    d_ro_neg: DeviceBuf<'a, u64>,
    d_ro_i8: DeviceBuf<'a, i8>,
    d_ro_dact: DeviceBuf<'a, f32>,
    d_accum: DeviceBuf<'a, f32>,
    h_tgt: Vec<u16>,
    h_msk: Vec<u8>,
}

fn build_mtp_params_from_train(
    drv: &CudaDriver,
    heads: &[MtpTrainHead<'_>],
    ro_dim: usize,
    d_model: usize,
) -> Result<MtpParams, String> {
    let wpr_d = d_model / 64;
    let mut proj = Vec::with_capacity(heads.len());
    for h in heads {
        proj.push(TernaryBitPlaneMatrix {
            rows: ro_dim,
            cols: d_model,
            words_per_row: wpr_d,
            pos_bits: drv.dtoh_copy(&h.pos)?,
            neg_bits: drv.dtoh_copy(&h.neg)?,
            row_scale_q15: drv.dtoh_copy(&h.scale)?,
        });
    }
    let mtp = MtpParams {
        version: MTP_VERSION,
        num_heads: heads.len() as u32,
        ro_dim: ro_dim as u32,
        d_model: d_model as u32,
        proj,
    };
    mtp.validate(ro_dim, d_model)?;
    Ok(mtp)
}

struct RlvrRolloutRow {
    task_id: String,
    tokens: Vec<u16>,
    prompt_len: usize,
    reward: f32,
    group_id: u32,
}

fn json_extract_str(line: &str, key: &str) -> Result<String, String> {
    let pat = format!("\"{key}\"");
    let idx = line.find(&pat).ok_or_else(|| format!("missing key `{key}` in `{line}`"))?;
    let rest = line[idx + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':').ok_or_else(|| format!("expected `:` after `{key}`"))?.trim_start();
    let rest = rest.strip_prefix('"').ok_or_else(|| format!("expected string for `{key}`"))?;
    let end = rest.find('"').ok_or_else(|| format!("unterminated string for `{key}`"))?;
    Ok(rest[..end].to_string())
}

fn json_extract_num_str<'a>(line: &'a str, key: &str) -> Result<&'a str, String> {
    let pat = format!("\"{key}\"");
    let idx = line.find(&pat).ok_or_else(|| format!("missing key `{key}` in `{line}`"))?;
    let rest = line[idx + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':').ok_or_else(|| format!("expected `:` after `{key}`"))?.trim_start();
    let end = rest
        .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
        .unwrap_or(rest.len());
    Ok(&rest[..end])
}

fn parse_rlvr_rollouts_jsonl(path: &str, vocab: usize) -> Result<Vec<RlvrRolloutRow>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let mut rows = Vec::new();
    for (li, raw_line) in txt.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let task_id = json_extract_str(line, "task_id").unwrap_or_else(|_| format!("task-{li}"));
        let prompt_len: usize = json_extract_num_str(line, "prompt_len")?
            .parse()
            .map_err(|e| format!("line {li} prompt_len: {e}"))?;
        let reward: f32 = json_extract_num_str(line, "reward")?
            .parse()
            .map_err(|e| format!("line {li} reward: {e}"))?;
        let group_id: u32 = json_extract_num_str(line, "group_id")?
            .parse()
            .map_err(|e| format!("line {li} group_id: {e}"))?;
        let tpat = "\"tokens\"";
        let tidx = line.find(tpat).ok_or_else(|| format!("line {li}: missing `tokens`"))?;
        let after_k = &line[tidx + tpat.len()..];
        let lbr = after_k.find('[').ok_or_else(|| format!("line {li}: missing `[` for tokens"))?;
        let rbr = after_k[lbr + 1..].find(']').ok_or_else(|| format!("line {li}: missing `]` for tokens"))?;
        let arr_str = &after_k[lbr + 1..lbr + 1 + rbr];
        let mut tokens = Vec::new();
        for tok_s in arr_str.split(',') {
            let ts = tok_s.trim();
            if ts.is_empty() {
                continue;
            }
            let tid: usize = ts.parse().map_err(|e| format!("line {li} token `{ts}`: {e}"))?;
            if tid >= vocab {
                return Err(format!("line {li}: token id {tid} >= vocab {vocab}"));
            }
            tokens.push(tid as u16);
        }
        if tokens.len() < 2 {
            return Err(format!("line {li}: rollout has < 2 tokens"));
        }
        rows.push(RlvrRolloutRow {
            task_id,
            tokens,
            prompt_len,
            reward,
            group_id,
        });
    }
    if rows.is_empty() {
        return Err(format!("no rollouts found in {path}"));
    }
    Ok(rows)
}

struct RlvrBatchPlan {
    seq_len: usize,
    mb_batch: usize,
    num_mb: usize,
    mb_in: Vec<Vec<u16>>,
    mb_tgt: Vec<Vec<u16>>,
    mb_msk: Vec<Vec<u8>>,
    mb_spk: Vec<Vec<u8>>,
    mb_adv: Vec<Vec<f32>>,
    mb_pass_msk: Vec<Vec<u8>>,
    num_rollouts: usize,
    pass_rollouts: usize,
    fail_rollouts: usize,
}

fn build_rlvr_batch_plan(rows: &[RlvrRolloutRow], advs: &[f64], max_ntok: usize) -> Result<RlvrBatchPlan, String> {
    let max_len = rows.iter().map(|r| r.tokens.len()).max().unwrap_or(64);
    let seq_len = max_len.min(512).next_multiple_of(64).max(64);
    let mb_batch = (max_ntok / seq_len).clamp(1, rows.len());
    let num_mb = rows.len().div_ceil(mb_batch);
    let n_tok = mb_batch * seq_len;

    let mut mb_in = Vec::with_capacity(num_mb);
    let mut mb_tgt = Vec::with_capacity(num_mb);
    let mut mb_msk = Vec::with_capacity(num_mb);
    let mut mb_spk = Vec::with_capacity(num_mb);
    let mut mb_adv = Vec::with_capacity(num_mb);
    let mut mb_pass_msk = Vec::with_capacity(num_mb);

    for mb in 0..num_mb {
        let mut v_in = vec![0u16; n_tok];
        let mut v_tgt = vec![0u16; n_tok];
        let mut v_msk = vec![0u8; n_tok];
        let mut v_spk = vec![0u8; n_tok];
        let mut v_adv = vec![0.0f32; n_tok];
        let mut v_pm = vec![0u8; n_tok];

        for b in 0..mb_batch {
            let ri = mb * mb_batch + b;
            if ri >= rows.len() {
                continue;
            }
            let r = &rows[ri];
            let adv_f = advs[ri] as f32;
            let is_pass = r.reward > 0.5;
            let usable = r.tokens.len().saturating_sub(1).min(seq_len);
            let dst = b * seq_len;
            for t in 0..usable {
                v_in[dst + t] = r.tokens[t];
                v_tgt[dst + t] = r.tokens[t + 1];
                let tgt_pos = t + 1;
                v_spk[dst + t] = if t >= r.prompt_len { 1 } else { 0 };
                if tgt_pos >= r.prompt_len {
                    v_msk[dst + t] = 1;
                    v_adv[dst + t] = adv_f;
                    v_pm[dst + t] = if is_pass { 1 } else { 2 };
                }
            }
        }
        mb_in.push(v_in);
        mb_tgt.push(v_tgt);
        mb_msk.push(v_msk);
        mb_spk.push(v_spk);
        mb_adv.push(v_adv);
        mb_pass_msk.push(v_pm);
    }

    let pass_rollouts = rows.iter().filter(|r| r.reward > 0.5).count();
    let fail_rollouts = rows.len() - pass_rollouts;
    Ok(RlvrBatchPlan {
        seq_len,
        mb_batch,
        num_mb,
        mb_in,
        mb_tgt,
        mb_msk,
        mb_spk,
        mb_adv,
        mb_pass_msk,
        num_rollouts: rows.len(),
        pass_rollouts,
        fail_rollouts,
    })
}

pub fn run_gate1(gcfg: Gate1Config) -> Result<(), Box<dyn std::error::Error>> {
    run_gate1_inner(gcfg, None)
}

fn run_gate1_inner(mut gcfg: Gate1Config, mut grad_dump: Option<&mut Vec<(String, Vec<f32>)>>) -> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = gcfg.tier;
    cfg.expert_inter = default_v5_expert_inter(&cfg);
    if let Some(nb_ovr) = gcfg.num_blocks_override {
        cfg.num_blocks = nb_ovr;
    }
    if gcfg.diag_bigram {
        cfg.num_blocks = 0;
    }
    let d = cfg.d_model;
    let inter = cfg.expert_inter;
    let s_inter = gcfg.shared_inter_override.unwrap_or_else(|| default_v5_shared_inter(&cfg));
    if s_inter < 64 || s_inter > 4096 || s_inter % 64 != 0 {
        return Err(format!("--shared-inter must be a multiple of 64 in 64..=4096 (got {s_inter})").into());
    }
    let ro_dim = if gcfg.direct_readout { d } else { default_v5_ro_dim(&cfg) };
    let direct_readout = gcfg.direct_readout;
    if direct_readout && (ro_dim != d || d % 64 != 0) {
        return Err(format!("--direct-readout requires d_model multiple of 64 (d={d}, ro_dim={ro_dim})").into());
    }
    if gcfg.init_qwen4_bundle.is_some() {
        if gcfg.resume_path.is_some() {
            return Err("--init-qwen4-bundle cannot be combined with --resume".into());
        }
        if d != 2048 || !direct_readout || !gcfg.moe_2i2i || (gcfg.weight_code != 7 && gcfg.weight_code != 5) {
            return Err(
                "--init-qwen4-bundle requires d=2048, --direct-readout, --moe-2i2i, and --weight-code uor-addr-tile4 or hopf2i-ham2".into()
            );
        }
    }
    let ne = cfg.num_experts;
    let nh = cfg.num_heads;
    let nb = cfg.num_blocks;
    let wpr_d = d / 64;
    let wpr_ro = ro_dim / 64;

    let rlvr_plan: Option<RlvrBatchPlan> = if let Some(ref rpath) = gcfg.rlvr_rollouts {
        if gcfg.resume_path.is_none() {
            return Err("--rlvr-update requires --model <in.uor-lut>".into());
        }
        if !gcfg.rlvr_neg_scale.is_finite() || gcfg.rlvr_neg_scale < 0.0 {
            return Err(format!("--rlvr-neg-scale must be finite and >= 0 (got {})", gcfg.rlvr_neg_scale).into());
        }
        let rows = parse_rlvr_rollouts_jsonl(rpath, cfg.vocab_size)?;
        let mut by_group: std::collections::BTreeMap<u32, Vec<usize>> = std::collections::BTreeMap::new();
        for (idx, r) in rows.iter().enumerate() {
            by_group.entry(r.group_id).or_default().push(idx);
        }
        let mut advs = vec![0.0f64; rows.len()];
        for (_gid, idxs) in by_group {
            let grews: Vec<f32> = idxs.iter().map(|&ix| rows[ix].reward).collect();
            let ga = grpo_group_advantages(&grews);
            for (&ix, &a) in idxs.iter().zip(ga.iter()) {
                let a_f64 = a as f64;
                advs[ix] = if a_f64 < 0.0 {
                    a_f64 * (gcfg.rlvr_neg_scale as f64)
                } else {
                    a_f64
                };
            }
        }
        let rlvr_max_ntok = if d >= 2048 { 1024 } else { 12_288 };
        let plan = build_rlvr_batch_plan(&rows, &advs, rlvr_max_ntok)?;
        println!(
            "[RLVR] Loaded {} rollouts ({} pass, {} fail) from {} | seq_len={} mb_batch={} num_mb={} kl_beta={:.4} neg_scale={:.4} replay_data={} replay_every={} lr={:.6}",
            plan.num_rollouts, plan.pass_rollouts, plan.fail_rollouts, rpath,
            plan.seq_len, plan.mb_batch, plan.num_mb, gcfg.rlvr_kl_beta, gcfg.rlvr_neg_scale,
            gcfg.rlvr_replay_data.as_deref().unwrap_or("none"), gcfg.rlvr_replay_every, gcfg.lr
        );
        for (idx, row) in rows.iter().take(4).enumerate() {
            println!(
                "[RLVR-SAMPLE {idx}] task={} group={} len={} prompt={} reward={:.1} adv={:+.4}",
                row.task_id, row.group_id, row.tokens.len(), row.prompt_len, row.reward, advs[idx]
            );
        }
        gcfg.batch = plan.mb_batch;
        gcfg.seq_len = plan.seq_len;
        Some(plan)
    } else {
        None
    };

    let n_tok = gcfg.batch * gcfg.seq_len;

    let dataset = if rlvr_plan.is_some() {
        if let Some(ref rdata) = gcfg.rlvr_replay_data {
            let (tok_p, msk_p) = resolve_uort_paths(rdata, gcfg.mask_path.as_deref());
            let t_load = Instant::now();
            let ds = UortDataset::load(&tok_p, msk_p.as_deref(), gcfg.max_tokens)?;
            let max_tok = ds.tokens.iter().copied().max().unwrap_or(0) as usize;
            if max_tok >= cfg.vocab_size {
                return Err(format!(
                    "RLVR replay dataset {} has max token {} >= model vocab {}",
                    tok_p, max_tok, cfg.vocab_size
                ).into());
            }
            println!(
                "[DATA] Loaded RLVR replay UORT v1 stream: {} tokens (header_vocab={}, max_tok={}, model_vocab={}) from {} in {:.2}s",
                ds.tokens.len(),
                ds.vocab_size,
                max_tok,
                cfg.vocab_size,
                tok_p,
                t_load.elapsed().as_secs_f64()
            );
            ds
        } else {
            build_synthetic_smoke_dataset(cfg.vocab_size, (n_tok * 4).max(4096))
        }
    } else if gcfg.smoke_test && gcfg.tokens_path.is_none() {
        cfg.vocab_size = gcfg.vocab_size_override.map_or(4096, |v| v.div_ceil(E8_CELLS) * E8_CELLS);
        println!("[DATA] Using deterministic synthetic induction corpus for --smoke-test (vocab={})", cfg.vocab_size);
        build_synthetic_smoke_dataset(cfg.vocab_size, (n_tok * 16).max(32_768))
    } else {
        let tpath = gcfg
            .tokens_path
            .as_deref()
            .ok_or("Missing --tokens-path for Gate 1/2B training")?;
        let t_load = Instant::now();
        let ds = UortDataset::load(tpath, gcfg.mask_path.as_deref(), gcfg.max_tokens)?;
        let max_tok = ds.tokens.iter().copied().max().unwrap_or(0) as usize;
        let needed_vocab = (max_tok + 1)
            .max(ds.vocab_size as usize)
            .max(gcfg.vocab_size_override.unwrap_or(0))
            .max(E8_CELLS);
        cfg.vocab_size = ((needed_vocab + E8_CELLS - 1) / E8_CELLS) * E8_CELLS;
        if cfg.vocab_size > 65_536 {
            return Err(format!("UORL readout supports vocab <= 65536 (got {})", cfg.vocab_size).into());
        }
        println!(
            "[DATA] Loaded UORT v1 stream: {} tokens (header_vocab={}, max_tok={}, vocab={}) in {:.2}s",
            ds.tokens.len(),
            ds.vocab_size,
            max_tok,
            cfg.vocab_size,
            t_load.elapsed().as_secs_f64()
        );
        ds
    };
    let vocab = cfg.vocab_size;
    if !(0.0..=1.0).contains(&gcfg.distill_alpha) || !gcfg.distill_alpha.is_finite() {
        return Err(format!("--distill-alpha must be in [0, 1] (got {})", gcfg.distill_alpha).into());
    }
    if !(gcfg.distill_temp > 0.0 && gcfg.distill_temp.is_finite()) {
        return Err(format!("--distill-temp must be > 0 (got {})", gcfg.distill_temp).into());
    }
    if gcfg.distill_alpha > 0.0 && gcfg.distill_uord.is_none() {
        return Err("--distill-alpha > 0 requires --distill-uord <manifest.uord.json>".into());
    }
    if let Some(kt) = gcfg.build_csr_topk {
        if !(1..=16).contains(&kt) {
            return Err(format!("--build-csr-topk must be in 1..=16 (got {kt})").into());
        }
    }

    let mode_label = if gcfg.diag_bigram {
        "BIGRAM-CONTROL (0-block)"
    } else if gcfg.freeze_blocks {
        "FROZEN-BLOCKS CONTROL (identity highway)"
    } else if gcfg.stage3a_split_block > 0 {
        if gcfg.stage3a_random { "STAGE-3A-RANDOM" } else { "STAGE-3A-GATE" }
    } else if gcfg.stage3b_layout.is_some() {
        "STAGE-3B-R4-ON-R4"
    } else if gcfg.smoke_test {
        "SMOKE-TEST"
    } else if gcfg.resume_path.is_some() {
        "GATE 2E RESUME"
    } else {
        "GATE 2E FULL"
    };

    println!(
        "============================================================================\n\
         UOR-R4 Gate 2E (v19) Native Trainer (Pure Rust + CUDA SM_89, UORL v8 Learned Content-Router + Q/K/V Delta-Rule)\n\
         Mode={} | Tier={} | blocks={} d={} qk_dim={} ro_dim={} shared={} expert={} experts={} vocab={}\n\
         Batch={} x Seq={} ({} tok/step) | Steps={} | EvalEvery={} | Peak AdamW LR={:.4} | Out={}\n\
         ============================================================================",
        mode_label, cfg.name, nb, d, nh * if gcfg.mem_mode >= 6 { ASSOC_MODES_V11B } else { ASSOC_MODES_V6 }, ro_dim, s_inter, inter, ne, vocab,
        gcfg.batch, gcfg.seq_len, n_tok, gcfg.steps, gcfg.eval_every, gcfg.lr, gcfg.out_path
    );

    let val_len = if gcfg.smoke_test {
        (dataset.tokens.len() / 5).max(n_tok + 4).min(dataset.tokens.len() / 2)
    } else {
        2_000_000usize.min(dataset.tokens.len() / 10)
    };
    let train_len = dataset.tokens.len().saturating_sub(val_len);
    if train_len < gcfg.seq_len + 2 || val_len < gcfg.seq_len + 2 {
        return Err("Dataset too small for chosen seq_len".into());
    }
    let train_tokens = &dataset.tokens[..train_len];
    let train_mask = &dataset.mask[..train_len];
    let val_tokens = &dataset.tokens[train_len..];
    let val_mask = &dataset.mask[train_len..];
    println!(
        "[SPLIT] Train={} tokens | Strictly Held-Out Val={} tokens (zero overlap)",
        train_tokens.len(),
        val_tokens.len()
    );

    let decoder = match gcfg.tokenizer_path.as_deref() {
        Some(p) => match SimpleVocabDecoder::load_hf_json(p, vocab) {
            Ok(dec) => {
                println!("[TOKENIZER] Loaded HF vocab decoder (GPT-2 byte-level BPE inverse) from {p}");
                Some(dec)
            }
            Err(e) => {
                println!("[TOKENIZER] Warning: could not load {p}: {e}");
                None
            }
        },
        None => None,
    };

    let avg_bytes_per_tok = if let Some(ref dec) = decoder {
        let sample_n = 16_384.min(val_tokens.len());
        let sample_ids: Vec<u32> = val_tokens[..sample_n].iter().map(|&x| x as u32).collect();
        let decoded = dec.decode(&sample_ids);
        (decoded.len() as f64) / (sample_n.max(1) as f64)
    } else {
        2.5
    };

    let t_base = Instant::now();
    let ngram_base = eval_ngram_baselines(train_tokens, val_tokens, val_mask, vocab, avg_bytes_per_tok);
    println!(
        "[RUNG 2 BASELINES] ({:.2}s, n={}) Uniform: NLL={:.3} BPB={:.3} | Unigram: NLL={:.3} BPB={:.3} | Bigram: NLL={:.3} BPB={:.3} Top1={:.2}%",
        t_base.elapsed().as_secs_f64(),
        ngram_base.val_count,
        ngram_base.uniform_nll,
        ngram_base.uniform_bpb,
        ngram_base.unigram_nll,
        ngram_base.unigram_bpb,
        ngram_base.bigram_nll,
        ngram_base.bigram_bpb,
        ngram_base.bigram_top1_pct
    );

    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    let kernels = Gate1Kernels {
        embed_fwd: drv.get_function(module, "embed_lookup_fwd_kernel")?,
        qk_proj_fwd: drv.get_function(module, "qk_proj_fwd_kernel")?,
        hopf_sh_fwd: drv.get_function(module, "hopf_sh_seq_fwd_kernel")?,
        pack_rms_int4: drv.get_function(module, "pack_rms_int4_kernel")?,
        h4_router_fwd: drv.get_function(module, "h4_content_router_fwd_kernel")?,
        experts_fwd: drv.get_function(module, "h4_routed_experts_fwd_kernel")?,
        ro_proj_fwd: drv.get_function(module, "ro_proj_fwd_kernel")?,
        full_readout_fwd: drv.get_function(module, "full_readout_fwd_kernel")?,
        full_readout_grad_voc: drv.get_function(module, "full_readout_grad_voc_kernel")?,
        ro_proj_bwd_dcarrier: drv.get_function(module, "ro_proj_bwd_dcarrier_kernel")?,
        ro_proj_grad: drv.get_function(module, "ro_proj_grad_kernel")?,
        centered_rmsnorm_bwd: drv.get_function(module, "centered_rmsnorm_bwd_kernel")?,
        shared_bwd_dcarrier: drv.get_function(module, "shared_expert_bwd_dcarrier_kernel")?,
        shared_bwd_dcarrier_t16: drv.get_function(module, "shared_expert_bwd_dcarrier_t16_kernel")?,
        qk_proj_bwd_add_tok: drv.get_function(module, "qk_proj_bwd_add_dcarrier_tok_kernel")?,
        v_proj_bwd_add_tok: drv.get_function(module, "v_proj_bwd_add_dcarrier_tok_kernel")?,
        shared_grad_up: drv.get_function(module, "shared_expert_grad_up_kernel")?,
        shared_grad_down: drv.get_function(module, "shared_expert_grad_down_kernel")?,
        experts_bwd: drv.get_function(module, "h4_routed_experts_bwd_kernel")?,
        h4_router_grad: drv.get_function(module, "h4_content_router_grad_kernel")?,
        hopf_sh_bwd: drv.get_function(module, "hopf_sh_seq_bwd_kernel")?,
        qk_proj_bwd_add: drv.get_function(module, "qk_proj_bwd_add_dcarrier_kernel")?,
        v_proj_bwd_add: drv.get_function(module, "v_proj_bwd_add_dcarrier_kernel")?,
        adamw_ste_2bit: drv.get_function(module, "adamw_ste_commit_2bit_kernel")?,
        embed_bwd: drv.get_function(module, "embed_bwd_scatter_kernel")?,
        adamw_i16: drv.get_function(module, "adamw_commit_i16_kernel")?,
        grad_sumsq: drv.get_function(module, "grad_sumsq_partial_kernel")?,
        grad_absmax: drv.get_function(module, "grad_absmax_partial_kernel")?,
        router_stats: drv.get_function(module, "router_score_stats_kernel")?,
        experts_fwd_deq: drv.get_function(module, "h4_routed_experts_fwd_deq_kernel")?,
        experts_bwd_deq: drv.get_function(module, "h4_routed_experts_bwd_deq_kernel")?,
        experts_bwd_prep: drv.get_function(module, "h4_routed_experts_bwd_deq_prep_kernel")?,
        exbwd_p1: drv.get_function(module, "exbwd_p1_kernel")?,
        exbwd_p2: drv.get_function(module, "exbwd_p2_kernel")?,
        exbwd_combine: drv.get_function(module, "h4_experts_bwd_combine_kernel")?,
        route_count: drv.get_function(module, "expert_route_count_kernel")?,
        route_scan: drv.get_function(module, "expert_route_scan_kernel")?,
        route_scatter: drv.get_function(module, "expert_route_scatter_kernel")?,
        expert_gemm: drv.get_function(module, "expert_grad_gemm_kernel")?,
        seqred_proj: drv.get_function(module, "seqred_proj_grad_kernel")?,
        seqred_proj32: drv.get_function(module, "seqred_proj_grad32_kernel")?,
        seqred_shared_down: drv.get_function(module, "seqred_shared_down_grad_kernel")?,
        seqred_shared_down32: drv.get_function(module, "seqred_shared_down_grad32_kernel")?,
        seqred_readout: drv.get_function(module, "seqred_readout_grad_kernel")?,
        router_grad_bucketed: drv.get_function(module, "h4_router_grad_bucketed_kernel")?,
        adamw_code: drv.get_function(module, "adamw_ste_commit_code_kernel")?,
        experts_fwd_e8v10: drv.get_function(module, "h4_routed_experts_fwd_e8v10_kernel")?,
        adamw_v10: drv.get_function(module, "adamw_ste_commit_v10_kernel")?,
        adamw_v10_update: drv.get_function(module, "adamw_v10_update_kernel")?,
        e8v10_pack_i8: drv.get_function(module, "e8v10_pack_i8_kernel")?,
        expert_fwd_up_i8: drv.get_function(module, "expert_fwd_up_i8_kernel")?,
        expert_fwd_down_i8: drv.get_function(module, "expert_fwd_down_i8_kernel")?,
        experts_combine_e8v10: drv.get_function(module, "h4_experts_combine_e8v10_kernel")?,
        e8v10_quantize_rows: drv.get_function(module, "e8v10_quantize_rows_kernel")?,
        code: gcfg.weight_code,
        hopf_sh_bwd_exact: drv.get_function(module, "hopf_sh_seq_bwd_exact_kernel")?,
        hopf_clamp_stats: drv.get_function(module, "hopf_clamp_stats_kernel")?,
        p2_mix_diag: drv.get_function(module, "p2_mix_diag_kernel")?,
        hopf_qkn_fwd: drv.get_function(module, match gcfg.mem_mode { 10 => "hopf_qkn_seq_fwd_dk16_gate_q10_l3_bias_kernel", 9 => "hopf_qkn_seq_fwd_dk16_gate_q10_l3_kernel", 8 => "hopf_qkn_seq_fwd_dk16_gate_q10_kernel", 7 => "hopf_qkn_seq_fwd_dk16_gate_kernel", 6 => "hopf_qkn_seq_fwd_dk16_kernel", _ => "hopf_qkn_seq_fwd_kernel" })?,
        hopf_qkn_bwd: drv.get_function(module, match gcfg.mem_mode { 10 => "hopf_qkn_seq_bwd_dk16_gate_q10_l3_bias_kernel", 9 => "hopf_qkn_seq_bwd_dk16_gate_q10_l3_kernel", 8 => "hopf_qkn_seq_bwd_dk16_gate_q10_kernel", 7 => "hopf_qkn_seq_bwd_dk16_gate_kernel", 6 => "hopf_qkn_seq_bwd_dk16_kernel", _ => "hopf_qkn_seq_bwd_kernel" })?,
        hopf_m10_prep_kq: drv.get_function(module, "hopf_qkn_m10_prep_kq_kernel")?,
        hopf_m10_fwd_scan: drv.get_function(module, "hopf_qkn_m10_seq_fwd_scan_kernel")?,
        hopf_m10_bwd_scan: drv.get_function(module, "hopf_qkn_m10_seq_bwd_scan_kernel")?,
        hopf_m10_bwd_scan_win: drv.get_function(module, "hopf_qkn_m10_seq_bwd_scan_win_kernel")?,
        hopf_m10_chunk_bwd_mat: drv.get_function(module, "hopf_qkn_m10_chunk_bwd_mat_kernel")?,
        hopf_m10_chunk_bwd_pass1: drv.get_function(module, "hopf_qkn_m10_chunk_bwd_pass1_kernel")?,
        hopf_m10_chunk_bwd_prefix: drv.get_function(module, "hopf_qkn_m10_chunk_bwd_prefix_kernel")?,
        hopf_m10_chunk_bwd_pass2: drv.get_function(module, "hopf_qkn_m10_chunk_bwd_pass2_kernel")?,
        hopf_m10_bwd_kq_post: drv.get_function(module, "hopf_qkn_m10_bwd_kq_post_kernel")?,
        hopf_m10_bwd_bias: drv.get_function(module, "hopf_qkn_m10_bwd_bias_kernel")?,
        b3_hmem_coalesced_to_strided: drv.get_function(module, "b3_hmem_coalesced_to_strided_kernel")?,
        shm: if gcfg.mem_mode >= 6 { ASSOC_MODES_V11B } else { ASSOC_MODES_V6 },
        mem_mode: gcfg.mem_mode as i32,
        p2_expert_diag: drv.get_function(module, "p2_expert_diag_kernel")?,
        row_rms: drv.get_function(module, "row_rms_q8_kernel")?,
        rmsnorm_bwd_inscale: drv.get_function(module, "centered_rmsnorm_bwd_inscale_kernel")?,
        d97_midnorm_bwd: drv.get_function(module, "d97_midnorm_penalty_bwd_kernel")?,
        conv_l1_project: drv.get_function(module, "conv_l1_project_kernel")?,
        s3a_copy_i32: drv.get_function(module, "stage3a_copy_i32_kernel")?,
        s3a_gate_score: drv.get_function(module, "stage3a_gate_score_kernel")?,
        s3a_compact_index: drv.get_function(module, "stage3a_compact_index_kernel")?,
        s3a_gather: drv.get_function(module, "stage3a_gather_kernel")?,
        s3a_scatter_blend_fwd: drv.get_function(module, "stage3a_scatter_blend_fwd_kernel")?,
        s3a_scatter_blend_bwd: drv.get_function(module, "stage3a_scatter_blend_bwd_kernel")?,
        s3a_gather_bwd_add: drv.get_function(module, "stage3a_gather_bwd_add_kernel")?,
        s3b_chunk_pool_fwd: drv.get_function(module, "stage3b_chunk_pool_fwd_kernel")?,
        s3b_chunk_inject_fwd: drv.get_function(module, "stage3b_chunk_inject_fwd_kernel")?,
        s3b_chunk_inject_bwd: drv.get_function(module, "stage3b_chunk_inject_bwd_kernel")?,
        s3b_chunk_pool_bwd: drv.get_function(module, "stage3b_chunk_pool_bwd_kernel")?,
        s3b_cl06_select_apply_fwd: drv.get_function(module, "stage3b_cl06_select_apply_fwd_kernel")?,
        s3b_cl06_apply_inv: drv.get_function(module, "stage3b_cl06_apply_inv_kernel")?,
        s3b_cl06_apply_fwd_grad: drv.get_function(module, "stage3b_cl06_apply_fwd_grad_kernel")?,
        s3b_cl06_bwd: drv.get_function(module, "stage3b_cl06_bwd_kernel")?,
        s3b_cl06_adamw_ste: drv.get_function(module, "stage3b_cl06_adamw_ste_kernel")?,
    };

    let s3a_active = gcfg.stage3a_split_block > 0;
    let s3b_active = gcfg.stage3b_layout.is_some();
    if s3a_active && s3b_active {
        return Err("--stage3a-split-block and --stage3b-layout are mutually exclusive".into());
    }
    if s3a_active && (gcfg.diag_bigram || gcfg.freeze_blocks) {
        return Err("Stage 3A cannot be combined with --diag-bigram or --freeze-blocks".into());
    }
    if s3b_active && (gcfg.diag_bigram || gcfg.freeze_blocks) {
        return Err("Stage 3B cannot be combined with --diag-bigram or --freeze-blocks".into());
    }
    if s3a_active {
        if gcfg.stage3a_split_block >= nb {
            return Err(format!("--stage3a-split-block {} must be < num_blocks {}", gcfg.stage3a_split_block, nb).into());
        }
        if !(gcfg.stage3a_target_frac > 0.0 && gcfg.stage3a_target_frac <= 1.0 && gcfg.stage3a_target_frac.is_finite()) {
            return Err(format!("--stage3a-target-frac must be in (0, 1] (got {})", gcfg.stage3a_target_frac).into());
        }
        println!(
            "[STAGE3A] mode={} | split_block={} ({} trunk + {} gated) | target_frac={:.4} | avg_active_blocks={:.2}/{}",
            if gcfg.stage3a_random { "random" } else { "causal_gate" },
            gcfg.stage3a_split_block, gcfg.stage3a_split_block, nb - gcfg.stage3a_split_block,
            gcfg.stage3a_target_frac, effective_active_blocks_3a(nb, gcfg.stage3a_split_block, gcfg.stage3a_target_frac), nb
        );
    }
    if let Some((n_low, n_up, n_post)) = gcfg.stage3b_layout {
        if n_low + n_up + n_post != nb || n_up == 0 {
            return Err(format!("--stage3b-layout ({n_low},{n_up},{n_post}) must sum to num_blocks={nb} with n_up > 0").into());
        }
        if gcfg.stage3b_stride < 2 || gcfg.seq_len % gcfg.stage3b_stride != 0 {
            return Err(format!("--stage3b-stride {} must be >= 2 and divide seq_len {}", gcfg.stage3b_stride, gcfg.seq_len).into());
        }
        println!(
            "[STAGE3B] layout=({},{},{}) | stride={} (T_up={}) | avg_active_blocks={:.2}/{}",
            n_low, n_up, n_post, gcfg.stage3b_stride, gcfg.seq_len / gcfg.stage3b_stride,
            effective_active_blocks_3b(n_low, n_up, n_post, gcfg.stage3b_stride), nb
        );
    }

    let shm = kernels.shm;
    let qk_dim = nh * shm;
    // A v10 resume (modes 7-10, weight code e8v10, hopf2i-ham2 full, or uor-addr-tile4) loads a trained
    // .uor-lut v10 file and keeps every learned weight, memory weights included.
    let exportable_ham2 = gcfg.weight_code == 5 && gcfg.hopf_fibre_mode == 0 && !gcfg.moe_2i2i;
    let exportable_tile4 = gcfg.weight_code == 7;
    let v10_exportable = (gcfg.weight_code == 3 && !gcfg.moe_2i2i) || exportable_ham2 || exportable_tile4;
    let v10_resume = gcfg.resume_path.is_some() && (7..=10).contains(&gcfg.mem_mode) && v10_exportable;
    if s3b_active && gcfg.resume_path.is_some() && !v10_resume {
        return Err("Stage 3B --resume requires a UORL v10 checkpoint (--mem-mode v11c..v11f and --weight-code e8v10|hopf2i-ham2|uor-addr-tile4)".into());
    }
    if gcfg.mem_mode != 0 && (!gcfg.carrier_exact_bwd || (gcfg.resume_path.is_some() && !v10_resume) || gcfg.mem_mode > 10) {
        return Err("--mem-mode d1|d2|d2_kshift|d2_kshift_tied|v11a|v11b|v11c|v11d|v11e|v11f needs --carrier-exact-bwd and a fresh init (no --resume); --resume works with v11c|v11d|v11e|v11f and --weight-code e8v10|hopf2i-ham2|uor-addr-tile4 only".into());
    }
    // The last step this run completes: --stop-at-step ends the loop early.
    let last_step = if gcfg.stop_at_step > 0 { gcfg.stop_at_step.min(gcfg.steps) } else { gcfg.steps };
    for &s in &gcfg.save_steps {
        if !v10_exportable || s == 0 || s > last_step || gcfg.eval_every == 0 || s % gcfg.eval_every != 0 {
            return Err(format!(
                "--save-every/--save-at step {s}: save points need --weight-code e8v10|hopf2i-ham2 (fibre=full)|uor-addr-tile4 and steps in 1..={} (the last step this run completes) that are multiples of --eval-every {}",
                last_step, gcfg.eval_every
            ).into());
        }
    }
    if gcfg.w_sh_out_init_q10 != 0 && gcfg.resume_path.is_some() {
        return Err("--w-sh-out-init-q10 sets a fresh init and cannot be combined with --resume".into());
    }
    if !(gcfg.w_sh_out_init_q10 >= 0 && gcfg.w_sh_out_init_q10 <= 16384) {
        return Err("--w-sh-out-init-q10 must be in 0..=16384 (0 = off)".into());
    }
    if !(gcfg.conv_gain_max == 0.0 || (gcfg.conv_gain_max >= 1.0 && gcfg.conv_gain_max.is_finite())) {
        return Err("--conv-gain-max must be 0 (off) or a finite value >= 1.0 (zero taps have gain 1.0)".into());
    }
    // v10 resume: the file's E8, Ham2, or Tile4 expert planes, `[block][expert]`, uploaded as the live planes
    // instead of the starting quantization (see the bake-off block below).
    let mut resume_e8: Option<(Vec<Vec<E8ExpertMatrix>>, Vec<Vec<E8ExpertMatrix>>)> = None;
    let mut resume_ham2: Option<(Vec<Vec<Hopf2IHam2ExpertMatrix>>, Vec<Vec<Hopf2IHam2ExpertMatrix>>)> = None;
    let mut resume_tile4: Option<(UorAddrTile4Codebooks, Vec<Vec<UorAddrTile4ExpertMatrix>>, Vec<Vec<UorAddrTile4ExpertMatrix>>)> = None;
    let mut resume_moe_2i2i: Option<MoE2I2IParams> = None;
    let mut resume_w_up_inj: Option<Vec<i16>> = None;
    let mut resume_stage3b_cl06: Option<Stage3BCl06FrameSelector> = None;
    let mut resume_s3a: Option<Stage3AParams> = None;
    let mut resume_s3_primary: Option<S3PrimaryParams> = None;
    let mut resume_wigner_d: Option<WignerDParams> = None;
    let mut resume_engram: Option<uor_r4_core::prime_router::EngramParams> = None;
    let mut resume_csr: Option<CsrReadoutParams> = None;
    let mut resume_mtp: Option<MtpParams> = None;
    let mut resume_manifest: Option<V10Manifest> = None;
    let (mut init_model, prev_steps) = if v10_resume {
        let rpath = gcfg.resume_path.as_deref().unwrap();
        let loaded = UorlV10Model::load_file(rpath)?;
        if loaded.base.direct_readout != gcfg.direct_readout {
            return Err(format!(
                "RESUME: {rpath} has direct_readout={}, but CLI requested --direct-readout={}",
                loaded.base.direct_readout, gcfg.direct_readout
            ).into());
        }
        if !loaded.mem_mode_recorded || loaded.base.mem_mode != gcfg.mem_mode {
            return Err(format!(
                "RESUME: {rpath} records mem_mode {} (recorded={}), but this run asks for --mem-mode {}",
                loaded.base.mem_mode, loaded.mem_mode_recorded, gcfg.mem_mode
            ).into());
        }
        if gcfg.weight_code == 3 && (loaded.ham2_up.is_some() || loaded.tile4_up.is_some()) {
            return Err(format!(
                "RESUME: {rpath} does not use weight_code=e8, cannot resume with --weight-code e8v10"
            ).into());
        }
        if exportable_ham2 && loaded.ham2_up.is_none() {
            return Err(format!(
                "RESUME: {rpath} is not weight_code=ham2, cannot resume with --weight-code hopf2i-ham2"
            ).into());
        }
        if exportable_tile4 && loaded.tile4_up.is_none() {
            return Err(format!(
                "RESUME: {rpath} is not weight_code=tile4, cannot resume with --weight-code uor-addr-tile4"
            ).into());
        }
        match (&loaded.base.moe_2i2i, gcfg.moe_2i2i) {
            (Some(m2), true) => {
                if m2.ro_dim as usize != d || m2.micro_inter as usize != MOE_2I2I_MICRO_INTER {
                    return Err(format!(
                        "RESUME: {rpath} has moe_2i2i (ro_dim={}, micro_inter={}), expected ({d}, {MOE_2I2I_MICRO_INTER})",
                        m2.ro_dim, m2.micro_inter
                    ).into());
                }
            }
            (Some(_), false) => {
                return Err(format!("RESUME: {rpath} is a --moe-2i2i checkpoint; pass --moe-2i2i").into());
            }
            (None, true) => {
                return Err(format!("RESUME: {rpath} has no --moe-2i2i trailer").into());
            }
            (None, false) => {}
        }
        match (&loaded.base.wigner_d, gcfg.wigner_d) {
            (Some(wd), true) => {
                resume_wigner_d = Some(wd.clone());
            }
            (Some(_), false) => {
                return Err(format!(
                    "RESUME: {rpath} has Wigner-D weights (V10_FLAG_WIGNER_D); pass --wigner-d"
                ).into());
            }
            (None, true) => {
                println!("[WIGNER-D] RESUME: {rpath} has no Wigner-D trailer; initializing W1=W2=0 (function-preserving)");
            }
            (None, false) => {}
        }
        match (&loaded.base.stage3b_cl06, gcfg.stage3b_cl06) {
            (Some(sel), true) => {
                resume_stage3b_cl06 = Some(*sel);
            }
            (Some(_), false) => {
                return Err(format!(
                    "RESUME: {rpath} has Stage 3B Cl(0,6) selector (V10_FLAG_STAGE3B_CL06); pass --stage3b-cl06"
                ).into());
            }
            (None, true) => {
                println!("[STAGE3B-CL06] RESUME: {rpath} has no Cl(0,6) trailer; initializing w_frame_q8=0 (function-preserving)");
            }
            (None, false) => {}
        }
        match (&loaded.base.stage3b, gcfg.stage3b_layout) {
            (Some(s3b), Some((nl, nu, np))) => {
                if (s3b.n_low, s3b.n_up, s3b.n_post, s3b.stride) != (nl, nu, np, gcfg.stage3b_stride) {
                    return Err(format!(
                        "RESUME: {rpath} has stage3b ({},{},{})@{}, but CLI requested ({nl},{nu},{np})@{}",
                        s3b.n_low, s3b.n_up, s3b.n_post, s3b.stride, gcfg.stage3b_stride
                    ).into());
                }
                resume_w_up_inj = Some(s3b.w_up_inj_q10.clone());
            }
            (Some(s3b), None) => {
                return Err(format!(
                    "RESUME: {rpath} is a Stage 3B checkpoint ({},{},{})@{}; pass matching --stage3b-layout and --stage3b-stride",
                    s3b.n_low, s3b.n_up, s3b.n_post, s3b.stride
                ).into());
            }
            (None, Some((nl, nu, np))) => {
                return Err(format!(
                    "RESUME: {rpath} is a flat checkpoint, cannot resume with --stage3b-layout {nl},{nu},{np}"
                ).into());
            }
            (None, None) => {}
        }
        if let Some(ref ep) = loaded.base.engram {
            resume_engram = Some(ep.clone());
        }
        if let Some(ref s3a) = loaded.base.stage3a {
            if s3a_active && gcfg.stage3a_split_block != s3a.split_block {
                return Err(format!(
                    "RESUME: {rpath} has stage3a split_block={}, but CLI requested {}",
                    s3a.split_block, gcfg.stage3a_split_block
                ).into());
            }
            resume_s3a = Some(s3a.clone());
        }
        match (&loaded.base.s3_primary, gcfg.s3_primary) {
            (Some(s3p), true) => {
                if gcfg.s3_bandlimit != s3p.l_max as usize {
                    return Err(format!(
                        "RESUME: {rpath} has S3Primary L_max={}, but CLI requested --s3-bandlimit {}",
                        s3p.l_max, gcfg.s3_bandlimit
                    ).into());
                }
                resume_s3_primary = Some(s3p.clone());
            }
            (Some(s3p), false) => {
                return Err(format!(
                    "RESUME: {rpath} is a --s3-primary checkpoint (W={}, L_max={}); pass --s3-primary --s3-bandlimit {}",
                    s3p.window, s3p.l_max, s3p.l_max
                ).into());
            }
            (None, true) => {
                return Err(format!(
                    "RESUME: {rpath} has no S3Primary weights, cannot resume with --s3-primary"
                ).into());
            }
            (None, false) => {}
        }
        match (&loaded.base.wigner_d, gcfg.wigner_d) {
            (Some(wd), true) => {
                resume_wigner_d = Some(wd.clone());
            }
            (Some(_), false) => {
                return Err(format!(
                    "RESUME: {rpath} has Wigner-D weights (V10_FLAG_WIGNER_D); pass --wigner-d"
                ).into());
            }
            (None, true) => {
                println!("[WIGNER-D] RESUME: {rpath} has no Wigner-D trailer; initializing W1=W2=0 (function-preserving)");
            }
            (None, false) => {}
        }
        match (&loaded.base.stage3b_cl06, gcfg.stage3b_cl06) {
            (Some(sel), true) => {
                resume_stage3b_cl06 = Some(*sel);
            }
            (Some(_), false) => {
                return Err(format!(
                    "RESUME: {rpath} has Stage 3B Cl(0,6) selector (V10_FLAG_STAGE3B_CL06); pass --stage3b-cl06"
                ).into());
            }
            (None, true) => {
                println!("[STAGE3B-CL06] RESUME: {rpath} has no Cl(0,6) trailer; initializing w_frame_q8=0 (function-preserving)");
            }
            (None, false) => {}
        }
        if let Some(tok_path) = gcfg.tokenizer_path.as_deref() {
            let tok_sha = sha256_hex(&std::fs::read(tok_path)?);
            if tok_sha != loaded.manifest.tokenizer_sha256 {
                return Err(format!(
                    "RESUME: {rpath} was trained with tokenizer sha256 {}, but --tokenizer {tok_path} is {tok_sha}",
                    loaded.manifest.tokenizer_sha256
                ).into());
            }
        } else if rlvr_plan.is_none() {
            return Err("--resume of a v10 file needs --tokenizer".into());
        }
        // The fresh init of the same mode is the shape reference; its expert bitplanes size the GPU buffers
        // (weight code 3 trains the experts through the E8 planes and never reads them).
        let mut skeleton = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0008);
        skeleton.to_v11c(0x554F_524C_2026_0008);
        if loaded.base.direct_readout != direct_readout {
            return Err(format!(
                "RESUME: {rpath} has direct_readout={}, but CLI --direct-readout={}",
                loaded.base.direct_readout, direct_readout
            ).into());
        }
        if direct_readout {
            skeleton.header.ro_dim = ro_dim as u32;
            skeleton.direct_readout = true;
            skeleton.ro_proj = TernaryBitPlaneMatrix {
                rows: 0,
                cols: d,
                words_per_row: wpr_d,
                pos_bits: Vec::new(),
                neg_bits: Vec::new(),
                row_scale_q15: Vec::new(),
            };
            skeleton.vocab_rows = TernaryBitPlaneMatrix::new_deterministic(
                vocab,
                ro_dim,
                0x554F_524C_2026_0008 ^ 0xE870_0002,
            );
        }
        if gcfg.moe_2i2i {
            let eff_ne_skel = 2 * MOE_2I_SIZE;
            skeleton.header.num_experts = eff_ne_skel as u32;
            skeleton.header.expert_inter = MOE_2I2I_MICRO_INTER as u32;
            for (bi, blk) in skeleton.blocks.iter_mut().enumerate() {
                blk.router_bias = vec![0i16; eff_ne_skel];
                blk.w_gate = TernaryBitPlaneMatrix::new_deterministic(eff_ne_skel, d, 0x240 ^ (bi as u64));
            }
        }
        if skeleton.header.shared_inter as usize != s_inter {
            skeleton.header.shared_inter = s_inter as u32;
            for (bi, blk) in skeleton.blocks.iter_mut().enumerate() {
                blk.shared_up = TernaryBitPlaneMatrix::new_deterministic(s_inter, d, 0x5147_0100u64 ^ (bi as u64));
                blk.shared_down = TernaryBitPlaneMatrix::new_deterministic(d, s_inter, 0x5147_0200u64 ^ (bi as u64));
            }
        }
        if resume_s3_primary.is_some() {
            let qk_dim_skel = nh * kernels.shm;
            for (bi, blk) in skeleton.blocks.iter_mut().enumerate() {
                if blk.w_attn_q.rows < qk_dim_skel {
                    let mut m = TernaryBitPlaneMatrix::new_deterministic(
                        qk_dim_skel,
                        d,
                        0x5330_5052_0000_0001u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    m.row_scale_q15.fill(128);
                    let orig_rows = blk.w_attn_q.rows;
                    let orig_words = orig_rows * wpr_d;
                    if orig_words > 0 {
                        m.pos_bits[..orig_words].copy_from_slice(&blk.w_attn_q.pos_bits[..orig_words]);
                        m.neg_bits[..orig_words].copy_from_slice(&blk.w_attn_q.neg_bits[..orig_words]);
                        m.row_scale_q15[..orig_rows].copy_from_slice(&blk.w_attn_q.row_scale_q15[..orig_rows]);
                    }
                    blk.w_attn_q = m;
                }
            }
        }
        let UorlV10Model { mut base, manifest, e8_up, e8_down, ham2_up, ham2_down, tile4_codebooks, tile4_up, tile4_down, .. } = loaded;
        resume_manifest = Some(manifest.clone());
        resume_csr = base.csr_readout.clone();
        resume_mtp = base.mtp.take();
        if gcfg.mtp_heads > MTP_MAX_HEADS {
            return Err(format!("--mtp-heads {} exceeds MTP_MAX_HEADS={MTP_MAX_HEADS}", gcfg.mtp_heads).into());
        }
        if let Some(ref pm) = resume_mtp {
            if gcfg.mtp_heads > 0 && pm.num_heads as usize != gcfg.mtp_heads {
                return Err(format!(
                    "RESUME: {rpath} has mtp num_heads={}, CLI requested --mtp-heads {}",
                    pm.num_heads, gcfg.mtp_heads
                ).into());
            }
        }
        if let Some(diff) = v10_resume_shape_diff(
            &skeleton, &base, &e8_up, &e8_down, ham2_up.as_deref(), ham2_down.as_deref(),
            tile4_codebooks.as_ref(), tile4_up.as_deref(), tile4_down.as_deref(),
        ) {
            return Err(format!("RESUME SHAPE MISMATCH: {rpath}: {diff}").into());
        }
        if gcfg.moe_2i2i {
            let m2_taken = base.moe_2i2i.take();
            resume_moe_2i2i = m2_taken;
            base.header.num_experts = ne as u32;
            base.header.expert_inter = inter as u32;
            for (blk, sk) in base.blocks.iter_mut().zip(skeleton.blocks.iter()) {
                let mut sk_rb = vec![0i16; ne];
                sk_rb[..ne.min(blk.router_bias.len())].copy_from_slice(&blk.router_bias[..ne.min(blk.router_bias.len())]);
                blk.router_bias = sk_rb;
                blk.w_gate = TernaryBitPlaneMatrix::new_deterministic(ne, d, 0x554F_524C_2026_0008);
                blk.w_gate.row_scale_q15.fill(128);
                blk.experts_up = sk.experts_up.clone();
                blk.experts_down = sk.experts_down.clone();
            }
        } else {
            for (blk, sk) in base.blocks.iter_mut().zip(skeleton.blocks.into_iter()) {
                blk.experts_up = sk.experts_up;
                blk.experts_down = sk.experts_down;
            }
        }
        let ps = base.header.train_steps as usize;
        let wc_lbl = if exportable_tile4 { "tile4" } else if exportable_ham2 { "ham2" } else { "e8" };
        println!(
            "[RESUME] Loaded UORL v10 {} (mem_mode {}, weight_code {}, moe_2i2i={}, run {}, data {}, prev_steps={}, val_nll={:.4}, parity=0x{:016x}, start_cursor={}) | \
             every weight from the file, memory weights included; float shadows start from the integer weights (experts: the decoded {} planes); \
             AdamW moments start at 0; the LR schedule (warmup, cosine) restarts over this run's --steps {}; router EMA starts fresh",
            rpath, gcfg.mem_mode, wc_lbl, gcfg.moe_2i2i, manifest.run, manifest.data, ps,
            manifest.val_nll_x10000 as f64 / 10000.0,
            base.header.parity_checksum, gcfg.start_cursor,
            if exportable_tile4 { "Tile4" } else if exportable_ham2 { "Ham2" } else { "E8" },
            gcfg.steps
        );
        if exportable_tile4 {
            resume_tile4 = Some((tile4_codebooks.unwrap(), tile4_up.unwrap(), tile4_down.unwrap()));
        } else if exportable_ham2 {
            resume_ham2 = Some((ham2_up.unwrap(), ham2_down.unwrap()));
        } else {
            resume_e8 = Some((e8_up, e8_down));
        }
        (base, ps)
    } else if let Some(ref rpath) = gcfg.resume_path {
        let loaded = UorlV2Model::load_file(rpath)?;
        let h = &loaded.header;
        if h.version != UORL_V8_VERSION
            || h.num_blocks as usize != nb
            || h.d_model as usize != d
            || h.sh_modes as usize != ASSOC_MODES_V6
            || h.shared_inter as usize != s_inter
            || h.expert_inter as usize != inter
            || h.ro_dim as usize != ro_dim
            || h.vocab_size as usize != vocab
        {
            return Err(format!(
                "RESUME SHAPE MISMATCH: checkpoint {rpath} has v{} blocks={} d={} sh_modes={} shared={} expert={} ro_dim={} vocab={} vs requested v{} blocks={} d={} sh_modes={} shared={} expert={} ro_dim={} vocab={}",
                h.version, h.num_blocks, h.d_model, h.sh_modes, h.shared_inter, h.expert_inter, h.ro_dim, h.vocab_size,
                UORL_V8_VERSION, nb, d, ASSOC_MODES_V6, s_inter, inter, ro_dim, vocab
            ).into());
        }
        let ps = h.train_steps as usize;
        println!(
            "[RESUME] Loaded UORL v{} checkpoint {} (prev_steps={}, prev_val_BPB={:.3}, start_cursor={})",
            h.version, rpath, ps, (h.val_bpb_x1000 as f64) / 1000.0, gcfg.start_cursor
        );
        (loaded, ps)
    } else {
        let mut m = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0008);
        if m.header.shared_inter as usize != s_inter {
            m.header.shared_inter = s_inter as u32;
            for (bi, blk) in m.blocks.iter_mut().enumerate() {
                let mut su = TernaryBitPlaneMatrix::new_deterministic(s_inter, d, 0x5147_0100u64 ^ (bi as u64));
                su.row_scale_q15.fill(128);
                blk.shared_up = su;
                let mut sd = TernaryBitPlaneMatrix::new_deterministic(d, s_inter, 0x5147_0200u64 ^ (bi as u64));
                sd.row_scale_q15.fill(128);
                blk.shared_down = sd;
            }
        }
        if direct_readout {
            m.header.ro_dim = ro_dim as u32;
            m.direct_readout = true;
            m.ro_proj = TernaryBitPlaneMatrix {
                rows: 0,
                cols: d,
                words_per_row: wpr_d,
                pos_bits: Vec::new(),
                neg_bits: Vec::new(),
                row_scale_q15: Vec::new(),
            };
            let mut vr = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0x554F_524C_2026_0008 ^ 0xE870_0002);
            for sc in vr.row_scale_q15.iter_mut() {
                *sc = 128;
            }
            m.vocab_rows = vr;
        }
        (m, 0usize)
    };
    if gcfg.mem_mode == 6 {
        // V11-B: d_k 16, tied keys (W_q 0 rows), same seed as the v6 W_k init.
        init_model.to_v11b(0x554F_524C_2026_0008);
    }
    if gcfg.mem_mode >= 7 && !v10_resume {
        // V11-C to V11-F: the V11-B init plus the write-gate rows (num_heads) in w_attn_q.
        init_model.to_v11c(0x554F_524C_2026_0008);
    }
    if gcfg.w_sh_out_init_q10 > 0 {
        for blk in init_model.blocks.iter_mut() {
            blk.w_sh_out.fill(gcfg.w_sh_out_init_q10 as i16);
        }
    }
    let mut qwen4_voc_sh: Option<Vec<f32>> = None;
    let mut qwen4_blk_sh: Option<Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>> = None;
    if let Some(ref bdir) = gcfg.init_qwen4_bundle {
        let bp = std::path::Path::new(bdir);
        let mut emb_f = read_f32_file_exact(&bp.join("embed.f32"), vocab * d)?;
        let emb_raw_rms = normalize_rms_inplace(&mut emb_f, 150.0);
        for (dst, &src) in init_model.embed_q8.iter_mut().zip(emb_f.iter()) {
            *dst = src.round().clamp(-1024.0, 1024.0) as i16;
        }
        let emb_actual_rms: f64 = (init_model
            .embed_q8
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / (init_model.embed_q8.len().max(1) as f64))
            .sqrt();

        let voc_f = read_f32_file_exact(&bp.join("vocab.f32"), vocab * ro_dim)?;
        let (voc_m, voc_sh) =
            quantize_f32_to_ternary_with_shadow(&voc_f, vocab, ro_dim, 72.0, 384);
        init_model.vocab_rows = voc_m;
        qwen4_voc_sh = Some(voc_sh);
        init_model.vocab_bias_q8.fill(0);
        let voc_sc_mean: f64 = init_model
            .vocab_rows
            .row_scale_q15
            .iter()
            .map(|&x| x as f64)
            .sum::<f64>()
            / (vocab.max(1) as f64);

        let mut sh_up_sc_sum = 0.0f64;
        let mut sh_dn_sc_sum = 0.0f64;
        let mut wk_sc_sum = 0.0f64;
        let mut wq_sc_sum = 0.0f64;
        let mut blk_shs = Vec::with_capacity(nb);
        for (bi, blk) in init_model.blocks.iter_mut().enumerate() {
            let m = if nb <= 10 { bi } else { (bi * 9) / (nb - 1) };
            let sh_up_path = bp.join(format!("blk{m}_shared_up.f32"));
            let sh_dn_path = bp.join(format!("blk{m}_shared_down.f32"));
            let sh_up_bytes = std::fs::metadata(&sh_up_path)?.len() as usize;
            let (m_su, sh_su, m_sd, sh_sd) = if sh_up_bytes == s_inter * d * 4 {
                let sh_up_f = read_f32_file_exact(&sh_up_path, s_inter * d)?;
                let (m_su, sh_su) =
                    quantize_f32_to_ternary_with_shadow(&sh_up_f, s_inter, d, 128.0, 256);
                let sh_dn_f = read_f32_file_exact(&sh_dn_path, d * s_inter)?;
                let (m_sd, sh_sd) =
                    quantize_f32_to_ternary_with_shadow(&sh_dn_f, d, s_inter, 20.0, 192);
                (m_su, sh_su, m_sd, sh_sd)
            } else if s_inter > 512 && sh_up_bytes == 512 * d * 4 {
                let base_up = read_f32_file_exact(&sh_up_path, 512 * d)?;
                let base_dn = read_f32_file_exact(&sh_dn_path, d * 512)?;
                let (m_su_base, sh_su_base) =
                    quantize_f32_to_ternary_with_shadow(&base_up, 512, d, 128.0, 256);
                let base_up_rms = (base_up.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                    / (base_up.len().max(1) as f64))
                    .sqrt() as f32;
                let extra_rows = s_inter - 512;
                let extra_m = TernaryBitPlaneMatrix::new_deterministic(
                    extra_rows,
                    d,
                    0x5147_5749u64 ^ (bi as u64),
                );
                let mut extra_up = bitplane_to_shadow_f32(&extra_m);
                normalize_rms_inplace(&mut extra_up, base_up_rms.max(1e-4));
                let (m_su_ext, sh_su_ext) =
                    quantize_f32_to_ternary_with_shadow(&extra_up, extra_rows, d, 128.0, 256);
                let mut m_su_pos = Vec::with_capacity(s_inter * wpr_d);
                m_su_pos.extend_from_slice(&m_su_base.pos_bits);
                m_su_pos.extend_from_slice(&m_su_ext.pos_bits);
                let mut m_su_neg = Vec::with_capacity(s_inter * wpr_d);
                m_su_neg.extend_from_slice(&m_su_base.neg_bits);
                m_su_neg.extend_from_slice(&m_su_ext.neg_bits);
                let mut m_su_sc = Vec::with_capacity(s_inter);
                m_su_sc.extend_from_slice(&m_su_base.row_scale_q15);
                m_su_sc.extend_from_slice(&m_su_ext.row_scale_q15);
                let m_su = TernaryBitPlaneMatrix {
                    rows: s_inter,
                    cols: d,
                    words_per_row: wpr_d,
                    pos_bits: m_su_pos,
                    neg_bits: m_su_neg,
                    row_scale_q15: m_su_sc,
                };
                let mut sh_su = Vec::with_capacity(s_inter * d);
                sh_su.extend_from_slice(&sh_su_base);
                sh_su.extend_from_slice(&sh_su_ext);

                // Quantize base_dn[d, 512] first for exact 1.0x scale preservation, then zero-pad cols 512..s_inter.
                let (m_sd_base, sh_sd_base) =
                    quantize_f32_to_ternary_with_shadow(&base_dn, d, 512, 20.0, 192);
                let wpr_sh = s_inter / 64;
                let wpr_base = 512 / 64;
                let mut m_sd_pos = vec![0u64; d * wpr_sh];
                let mut m_sd_neg = vec![0u64; d * wpr_sh];
                let mut sh_sd = vec![0.0f32; d * s_inter];
                for r in 0..d {
                    m_sd_pos[r * wpr_sh..r * wpr_sh + wpr_base]
                        .copy_from_slice(&m_sd_base.pos_bits[r * wpr_base..(r + 1) * wpr_base]);
                    m_sd_neg[r * wpr_sh..r * wpr_sh + wpr_base]
                        .copy_from_slice(&m_sd_base.neg_bits[r * wpr_base..(r + 1) * wpr_base]);
                    sh_sd[r * s_inter..r * s_inter + 512]
                        .copy_from_slice(&sh_sd_base[r * 512..(r + 1) * 512]);
                }
                let m_sd = TernaryBitPlaneMatrix {
                    rows: d,
                    cols: s_inter,
                    words_per_row: wpr_sh,
                    pos_bits: m_sd_pos,
                    neg_bits: m_sd_neg,
                    row_scale_q15: m_sd_base.row_scale_q15,
                };
                println!("[TRANSPLANT-QWEN4-GROW] blk{bi}<-m{m}: shared_inter 512->{s_inter} (function-preserving zero-pad extra down cols, exact 1.0x base scale, extra up rms={:.4})", base_up_rms);
                (m_su, sh_su, m_sd, sh_sd)
            } else {
                return Err(format!("Unexpected shared_up byte size {sh_up_bytes} for s_inter={s_inter} d={d}").into());
            };
            blk.shared_up = m_su;
            blk.shared_down = m_sd;
            let wk_f = read_f32_file_exact(&bp.join(format!("blk{m}_wk.f32")), qk_dim * d)?;
            let (m_wk, sh_wk) =
                quantize_f32_to_ternary_with_shadow(&wk_f, qk_dim, d, 64.0, 256);
            blk.w_attn_k = m_wk;
            let wq_f = read_f32_file_exact(&bp.join(format!("blk{m}_wq.f32")), qk_dim * d)?;
            let (m_wq, sh_wq) =
                quantize_f32_to_ternary_with_shadow(&wq_f, qk_dim, d, 95.0, 256);
            blk.w_attn_q = m_wq;
            blk_shs.push((sh_su, sh_sd, sh_wk, sh_wq));

            sh_up_sc_sum += blk.shared_up.row_scale_q15.iter().map(|&x| x as f64).sum::<f64>() / (s_inter as f64);
            sh_dn_sc_sum += blk.shared_down.row_scale_q15.iter().map(|&x| x as f64).sum::<f64>() / (d as f64);
            wk_sc_sum += blk.w_attn_k.row_scale_q15.iter().map(|&x| x as f64).sum::<f64>() / (qk_dim as f64);
            wq_sc_sum += blk.w_attn_q.row_scale_q15.iter().map(|&x| x as f64).sum::<f64>() / (qk_dim as f64);
        }
        qwen4_blk_sh = Some(blk_shs);
        println!(
            "[TRANSPLANT-QWEN4-V2] Loaded FWHT bundle {} | embed_rms={:.1} (raw={:.4}) | voc_scale_mean={:.1} | avg_scales: sh_up={:.1} sh_dn={:.1} wk={:.1} wq={:.1} | blocks={} freeze_embed_readout_steps={}",
            bdir,
            emb_actual_rms,
            emb_raw_rms,
            voc_sc_mean,
            sh_up_sc_sum / (nb.max(1) as f64),
            sh_dn_sc_sum / (nb.max(1) as f64),
            wk_sc_sum / (nb.max(1) as f64),
            wq_sc_sum / (nb.max(1) as f64),
            nb,
            gcfg.freeze_embed_readout_steps
        );
    }
    let mut d_embed_q8 = drv.htod_copy(&init_model.embed_q8)?;
    let embed_shadow_init: Vec<f32> = init_model.embed_q8.iter().map(|&v| (v as f32) / 256.0).collect();
    let mut d_embed_shadow = drv.htod_copy(&embed_shadow_init)?;
    let mut d_embed_m = drv.alloc_zeros::<f32>(vocab * d)?;
    let mut d_embed_v = drv.alloc_zeros::<f32>(vocab * d)?;
    let mut d_grad_embed = drv.alloc_zeros::<f32>(vocab * d)?;

    let is_resume_init = gcfg.resume_path.is_some();
    let shadow_init = |mat: &TernaryBitPlaneMatrix, max_row_scale: i32| -> Vec<f32> {
        if is_resume_init {
            bitplane_to_shadow_f32_resume(mat, max_row_scale)
        } else {
            bitplane_to_shadow_f32(mat)
        }
    };
    let ro_alloc = if direct_readout { 0usize } else { ro_dim * d };
    let mut d_ro_pos = drv.htod_copy(&init_model.ro_proj.pos_bits)?;
    let mut d_ro_neg = drv.htod_copy(&init_model.ro_proj.neg_bits)?;
    let mut d_ro_scale = drv.htod_copy(&init_model.ro_proj.row_scale_q15)?;
    let mut d_ro_shadow = drv.htod_copy(&if direct_readout { Vec::new() } else { shadow_init(&init_model.ro_proj, 256) })?;
    let mut d_ro_m = drv.alloc_zeros::<f32>(ro_alloc)?;
    let mut d_ro_v = drv.alloc_zeros::<f32>(ro_alloc)?;
    let mut d_grad_ro = drv.alloc_zeros::<f32>(ro_alloc)?;

    let mut d_voc_pos = drv.htod_copy(&init_model.vocab_rows.pos_bits)?;
    let mut d_voc_neg = drv.htod_copy(&init_model.vocab_rows.neg_bits)?;
    let mut d_voc_scale = drv.htod_copy(&init_model.vocab_rows.row_scale_q15)?;
    let mut d_voc_shadow = match qwen4_voc_sh.take() {
        Some(sh) => drv.htod_copy(&sh)?,
        None => drv.htod_copy(&shadow_init(&init_model.vocab_rows, 384))?,
    };
    let mut d_voc_m = drv.alloc_zeros::<f32>(vocab * ro_dim)?;
    let mut d_voc_v = drv.alloc_zeros::<f32>(vocab * ro_dim)?;
    let mut d_grad_voc = drv.alloc_zeros::<f32>(vocab * ro_dim)?;

    let mut d_voc_bias = drv.htod_copy(&init_model.vocab_bias_q8)?;
    let voc_bias_shadow_init: Vec<f32> = init_model.vocab_bias_q8.iter().map(|&v| (v as f32) / 32.0).collect();
    let mut d_voc_bias_shadow = drv.htod_copy(&voc_bias_shadow_init)?;
    let mut d_voc_bias_m = drv.alloc_zeros::<f32>(vocab)?;
    let mut d_voc_bias_v = drv.alloc_zeros::<f32>(vocab)?;
    let mut d_grad_voc_bias = drv.alloc_zeros::<f32>(vocab)?;

    let hopf2i_ham = gcfg.weight_code == 4 || gcfg.weight_code == 5;
    let uor_addr = gcfg.weight_code == 6;
    let uor_addr4 = gcfg.weight_code == 7;
    let moe_2i2i = gcfg.moe_2i2i;
    let surprise_compacted = gcfg.surprise_bwd_keep < 1.0 || gcfg.surprise_force_compact;
    if surprise_compacted {
        if s3a_active {
            return Err("--surprise-bwd-keep < 1.0 cannot be combined with --stage3a".into());
        }
        if gcfg.mem_mode != 10 || !gcfg.carrier_exact_bwd || gcfg.diag_bigram {
            return Err("--surprise-bwd-keep < 1.0 requires --mem-mode v11f --carrier-exact-bwd (and not --diag-bigram)".into());
        }
        if gcfg.s3_harmonics_native && !gcfg.s3_primary {
            return Err("--surprise-bwd-keep < 1.0 requires --s3-primary (or S3 off)".into());
        }
        if gcfg.surprise_bwd_win < 64 || gcfg.seq_len % gcfg.surprise_bwd_win != 0 {
            return Err(format!(
                "--surprise-bwd-win ({}) must be >= 64 and divide seq_len ({})",
                gcfg.surprise_bwd_win, gcfg.seq_len
            ).into());
        }
    }
    let hopf_r: usize = if gcfg.weight_code == 4 { 1 } else { 2 };
    let hopf_permuted = hopf2i_ham && gcfg.hopf_fibre_mode == 2;
    if moe_2i2i && (hopf_permuted || (!hopf2i_ham && !uor_addr && !uor_addr4)) {
        return Err("--moe-2i2i requires --weight-code hopf2i-ham1|hopf2i-ham2 (full|base-only) or uor-addr|uor-addr-tile4".into());
    }
    let eff_ne = if moe_2i2i { 2 * MOE_2I_SIZE } else { ne };
    let eff_inter = if moe_2i2i { MOE_2I2I_MICRO_INTER } else { inter };
    let distill_active = gcfg.distill_alpha > 0.0;
    let mut uord_reader: Option<UordShardReader> = if let Some(ref mp) = gcfg.distill_uord {
        if distill_active {
            if gcfg.turn_aligned {
                return Err("--distill-uord requires sequential cursor (disable --turn-aligned)".into());
            }
            let rdr = UordShardReader::open(Path::new(mp), vocab)?;
            println!(
                "[UORD-DISTILL] Loaded manifest {} | shards={} total_tokens={} top_k={} alpha={:.3} temp={:.2}",
                mp, rdr.manifest.shard_count, rdr.manifest.total_tokens, rdr.top_k, gcfg.distill_alpha, gcfg.distill_temp
            );
            Some(rdr)
        } else {
            None
        }
    } else {
        None
    };
    let distill_top_k = uord_reader.as_ref().map_or(0usize, |r| r.top_k);
    let mut d_cand_ids = drv.alloc_zeros::<u32>(if distill_active { n_tok * distill_top_k } else { 1 })?;
    let mut d_cand_q88 = drv.alloc_zeros::<i16>(if distill_active { n_tok * distill_top_k } else { 1 })?;
    let mut h_cand_ids = vec![0u32; if distill_active { n_tok * distill_top_k } else { 0 }];
    let mut h_cand_q88 = vec![0i16; if distill_active { n_tok * distill_top_k } else { 0 }];
    let mut d_distill_pt = drv.alloc_zeros::<f32>(if distill_active { n_tok * distill_top_k } else { 1 })?;
    let mut d_distill_mt = drv.alloc_zeros::<f32>(if distill_active { n_tok } else { 1 })?;
    let mut d_distill_logz = drv.alloc_zeros::<f32>(if distill_active { n_tok } else { 1 })?;
    let use_fast_tc_ro = gcfg.tc_trunk && ro_dim <= 256 && (ro_dim % 32 == 0) && (vocab > 4096 || distill_active || gcfg.mtp_heads > 0);
    let use_wide_tc_ro = gcfg.tc_trunk && ro_dim > 256 && ro_dim <= 2048 && (ro_dim % 64 == 0);
    let use_fast_tc_gvoc = gcfg.tc_trunk && (ro_dim % 64 == 0) && (vocab % 64 == 0);
    let mut d_voc_i8 = drv.alloc_zeros::<i8>(if use_fast_tc_ro || use_wide_tc_ro { vocab * ro_dim } else { 1 })?;

    let p13_kernels = if gcfg.tc_trunk || gcfg.s3_harmonics_native || hopf2i_ham || uor_addr || uor_addr4 || moe_2i2i || surprise_compacted || vocab > 4096 || distill_active || gcfg.build_csr_topk.is_some() || resume_csr.is_some() || gcfg.mtp_heads > 0 || gcfg.train_csr_centroids || rlvr_plan.is_some() {
        Some(P13Kernels::load(&drv)?)
    } else {
        None
    };
    let mut gpu_blocks: Vec<GpuBlock<'_>> = Vec::with_capacity(nb);
    // UORL v10: groups whose raw G exceeded 32767 (adamw_ste_commit_v10_kernel only adds).
    let mut d_v10_ovf = drv.alloc_zeros::<i32>(1)?;
    // B2(c): per-row "updated this step" flags for the split v10 commit (rows of the larger expert matrix).
    let mut d_row_touched = drv.alloc_zeros::<u8>((eff_ne * eff_inter).max(eff_ne * d))?;
    for (bi, blk) in init_model.blocks.iter().enumerate() {
        let (up_p, up_n, up_s, up_sh) = flatten_experts_bitplane(&blk.experts_up);
        let (dn_p, dn_n, dn_s, dn_sh) = flatten_experts_bitplane(&blk.experts_down);
        let conv_sh: Vec<f32> = blk.w_conv.iter().map(|&v| (v as f32) / 1024.0).collect();
        let sh_k_sh: Vec<f32> = blk.w_sh_k.iter().map(|&v| (v as f32) / 4096.0).collect();
        let sh_q_sh: Vec<f32> = blk.w_sh_q.iter().map(|&v| (v as f32) / 4096.0).collect();
        let sh_o_sh: Vec<f32> = blk.w_sh_out.iter().map(|&v| (v as f32) / 1024.0).collect();
        let wq_expanded: Option<TernaryBitPlaneMatrix> = if gcfg.s3_primary && blk.w_attn_q.rows < qk_dim {
            let mut m = TernaryBitPlaneMatrix::new_deterministic(
                qk_dim,
                d,
                0x5330_5052_0000_0001u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            m.row_scale_q15.fill(128);
            let orig_rows = blk.w_attn_q.rows;
            let orig_words = orig_rows * wpr_d;
            if orig_words > 0 {
                m.pos_bits[..orig_words].copy_from_slice(&blk.w_attn_q.pos_bits[..orig_words]);
                m.neg_bits[..orig_words].copy_from_slice(&blk.w_attn_q.neg_bits[..orig_words]);
                m.row_scale_q15[..orig_rows].copy_from_slice(&blk.w_attn_q.row_scale_q15[..orig_rows]);
            }
            Some(m)
        } else {
            None
        };
        let wq_src = wq_expanded.as_ref().unwrap_or(&blk.w_attn_q);
        let (s3c_up_sh_opt, s3c_dn_sh_opt) = if (uor_addr || uor_addr4) && moe_2i2i {
            let mut m_up = TernaryBitPlaneMatrix::new_deterministic(
                eff_ne * eff_inter,
                d,
                0x3C21_0A01u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            m_up.row_scale_q15.fill(128);
            let mut m_dn = TernaryBitPlaneMatrix::new_deterministic(
                eff_ne * d,
                eff_inter,
                0x3C21_0B01u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            m_dn.row_scale_q15.fill(128);
            (Some(bitplane_to_shadow_f32(&m_up)), Some(bitplane_to_shadow_f32(&m_dn)))
        } else {
            (None, None)
        };

        gpu_blocks.push(GpuBlock {
            w_conv: drv.htod_copy(&blk.w_conv)?,
            w_conv_shadow: drv.htod_copy(&conv_sh)?,
            w_conv_m: drv.alloc_zeros::<f32>(CONV_TAPS * d)?,
            w_conv_v: drv.alloc_zeros::<f32>(CONV_TAPS * d)?,
            w_rotor: drv.htod_copy(&blk.w_rotor)?,
            w_sh_k: drv.htod_copy(&blk.w_sh_k)?,
            w_sh_k_shadow: drv.htod_copy(&sh_k_sh)?,
            w_sh_k_m: drv.alloc_zeros::<f32>(sh_k_sh.len())?,
            w_sh_k_v: drv.alloc_zeros::<f32>(sh_k_sh.len())?,
            w_sh_q: drv.htod_copy(&blk.w_sh_q)?,
            w_sh_q_shadow: drv.htod_copy(&sh_q_sh)?,
            w_sh_q_m: drv.alloc_zeros::<f32>(sh_q_sh.len())?,
            w_sh_q_v: drv.alloc_zeros::<f32>(sh_q_sh.len())?,
            w_sh_out: drv.htod_copy(&blk.w_sh_out)?,
            w_sh_out_shadow: drv.htod_copy(&sh_o_sh)?,
            w_sh_out_m: drv.alloc_zeros::<f32>(d)?,
            w_sh_out_v: drv.alloc_zeros::<f32>(d)?,
            router_bias: drv.htod_copy(&blk.router_bias)?,
            router_bias_host: blk.router_bias.clone(),
            expert_hits: drv.alloc_zeros::<u32>(ne)?,

            // Tied keys (V11-B 0 rows, V11-C num_heads gate rows): W_q keeps the full GPU shape with the other rows
            // zero, so qk_proj_fwd writes 0 there and qk_proj_bwd_add adds 0. Only the live rows get a gradient
            // and AdamW steps. Under --s3-primary, rows 8..127 hold dedicated Q_s3/K_s3 ternary projections.
            wq_rows: wq_src.rows,
            wq_pos: drv.htod_copy(&zero_padded(&wq_src.pos_bits, qk_dim * wpr_d))?,
            wq_neg: drv.htod_copy(&zero_padded(&wq_src.neg_bits, qk_dim * wpr_d))?,
            wq_scale: drv.htod_copy(&zero_padded(&wq_src.row_scale_q15, qk_dim))?,
            wq_shadow: if wq_src.rows == 0 {
                drv.alloc_zeros::<f32>(1)?
            } else if let Some(ref shs) = qwen4_blk_sh {
                drv.htod_copy(&shs[bi].3)?
            } else {
                drv.htod_copy(&shadow_init(wq_src, 256))?
            },
            wq_m: drv.alloc_zeros::<f32>((wq_src.rows * d).max(1))?,
            wq_v: drv.alloc_zeros::<f32>((wq_src.rows * d).max(1))?,

            wk_pos: drv.htod_copy(&blk.w_attn_k.pos_bits)?,
            wk_neg: drv.htod_copy(&blk.w_attn_k.neg_bits)?,
            wk_scale: drv.htod_copy(&blk.w_attn_k.row_scale_q15)?,
            wk_shadow: if let Some(ref shs) = qwen4_blk_sh {
                drv.htod_copy(&shs[bi].2)?
            } else {
                drv.htod_copy(&shadow_init(&blk.w_attn_k, 256))?
            },
            wk_m: drv.alloc_zeros::<f32>(qk_dim * d)?,
            wk_v: drv.alloc_zeros::<f32>(qk_dim * d)?,

            wv_pos: drv.htod_copy(&blk.w_attn_v.pos_bits)?,
            wv_neg: drv.htod_copy(&blk.w_attn_v.neg_bits)?,
            wv_scale: drv.htod_copy(&blk.w_attn_v.row_scale_q15)?,
            wv_shadow: drv.htod_copy(&shadow_init(&blk.w_attn_v, 512))?,
            wv_m: drv.alloc_zeros::<f32>(d * d)?,
            wv_v: drv.alloc_zeros::<f32>(d * d)?,

            wgate_pos: drv.htod_copy(&blk.w_gate.pos_bits)?,
            wgate_neg: drv.htod_copy(&blk.w_gate.neg_bits)?,
            wgate_scale: drv.htod_copy(&blk.w_gate.row_scale_q15)?,
            wgate_shadow: drv.htod_copy(&shadow_init(&blk.w_gate, 512))?,
            wgate_m: drv.alloc_zeros::<f32>(ne * d)?,
            wgate_v: drv.alloc_zeros::<f32>(ne * d)?,

            shared_up_pos: drv.htod_copy(&blk.shared_up.pos_bits)?,
            shared_up_neg: drv.htod_copy(&blk.shared_up.neg_bits)?,
            shared_up_scale: drv.htod_copy(&blk.shared_up.row_scale_q15)?,
            shared_up_shadow: if let Some(ref shs) = qwen4_blk_sh {
                drv.htod_copy(&shs[bi].0)?
            } else {
                drv.htod_copy(&shadow_init(&blk.shared_up, 256))?
            },
            shared_up_m: drv.alloc_zeros::<f32>(s_inter * d)?,
            shared_up_v: drv.alloc_zeros::<f32>(s_inter * d)?,

            shared_dn_pos: drv.htod_copy(&blk.shared_down.pos_bits)?,
            shared_dn_neg: drv.htod_copy(&blk.shared_down.neg_bits)?,
            shared_dn_scale: drv.htod_copy(&blk.shared_down.row_scale_q15)?,
            shared_dn_shadow: if let Some(ref shs) = qwen4_blk_sh {
                drv.htod_copy(&shs[bi].1)?
            } else {
                drv.htod_copy(&shadow_init(&blk.shared_down, 192))?
            },
            shared_dn_m: drv.alloc_zeros::<f32>(d * s_inter)?,
            shared_dn_v: drv.alloc_zeros::<f32>(d * s_inter)?,

            up_pos: drv.htod_copy(&up_p)?,
            up_neg: drv.htod_copy(&up_n)?,
            up_scale: drv.htod_copy(&up_s)?,
            up_shadow: if hopf2i_ham || (uor_addr4 && gcfg.opt_low_state) {
                drv.alloc_zeros::<f32>(1)?
            } else if let Some(ref s) = s3c_up_sh_opt {
                drv.htod_copy(s)?
            } else {
                drv.htod_copy(&up_sh)?
            },
            up_m: drv.alloc_zeros::<f32>(if hopf2i_ham || (uor_addr4 && gcfg.opt_low_state) { 1 } else { eff_ne * eff_inter * d })?,
            up_v: drv.alloc_zeros::<f32>(if hopf2i_ham || (uor_addr4 && gcfg.opt_low_state) { 1 } else { eff_ne * eff_inter * d })?,

            down_pos: drv.htod_copy(&dn_p)?,
            down_neg: drv.htod_copy(&dn_n)?,
            down_scale: drv.htod_copy(&dn_s)?,
            down_shadow: if hopf2i_ham || (uor_addr4 && gcfg.opt_low_state) {
                drv.alloc_zeros::<f32>(1)?
            } else if let Some(ref s) = s3c_dn_sh_opt {
                drv.htod_copy(s)?
            } else {
                drv.htod_copy(&dn_sh)?
            },
            down_m: drv.alloc_zeros::<f32>(if hopf2i_ham || (uor_addr4 && gcfg.opt_low_state) { 1 } else { eff_ne * d * eff_inter })?,
            down_v: drv.alloc_zeros::<f32>(if hopf2i_ham || (uor_addr4 && gcfg.opt_low_state) { 1 } else { eff_ne * d * eff_inter })?,
            up_deq: drv.alloc_zeros::<f32>(if gcfg.weight_code != 0 { eff_ne * eff_inter * d } else { 1 })?,
            down_deq: drv.alloc_zeros::<f32>(if gcfg.weight_code != 0 { eff_ne * d * eff_inter } else { 1 })?,
            up_idx: drv.alloc_zeros::<u8>(if gcfg.weight_code == 3 { up_sh.len() / 4 } else { 1 })?,
            up_q: drv.alloc_zeros::<u8>(if gcfg.weight_code == 3 { up_sh.len() / 16 } else { 1 })?,
            up_g: drv.alloc_zeros::<u16>(if gcfg.weight_code == 3 { up_sh.len() / 64 } else { 1 })?,
            down_idx: drv.alloc_zeros::<u8>(if gcfg.weight_code == 3 { dn_sh.len() / 4 } else { 1 })?,
            down_q: drv.alloc_zeros::<u8>(if gcfg.weight_code == 3 { dn_sh.len() / 16 } else { 1 })?,
            down_g: drv.alloc_zeros::<u16>(if gcfg.weight_code == 3 { dn_sh.len() / 64 } else { 1 })?,

            saved_normed: drv.alloc_zeros::<i32>(n_tok * d)?,
            saved_v_proj: drv.alloc_zeros::<i32>(n_tok * d)?,
            saved_pre_act_pos: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?,
            saved_pre_act_neg: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?,
            saved_pre_act_i8: drv.alloc_zeros::<i8>(n_tok * d)?,
            saved_exp_normed: drv.alloc_zeros::<i32>(n_tok * d)?,
            saved_kq_sh: drv.alloc_zeros::<i16>(n_tok * nh * 2 * shm)?,
            saved_kq_r: drv.alloc_zeros::<f32>(if gcfg.mem_mode != 0 { n_tok * nh * 2 } else { 1 })?,
            saved_sh_basis: drv.alloc_zeros::<i16>(n_tok * SPHERICAL_HARMONICS_L4)?,
            saved_hmem: drv.alloc_zeros::<i16>(if gcfg.mem_mode >= 5 { 1 } else { n_tok * d * ASSOC_MODES_V6 })?,
            saved_hmem_q18: drv.alloc_zeros::<i32>(if gcfg.mem_mode >= 5 { n_tok * d * shm } else { 1 })?,
            saved_beta_q8: drv.alloc_zeros::<u16>(if gcfg.mem_mode == 10 { n_tok * nh } else { 1 })?,
            saved_act_pos: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?,
            saved_act_neg: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?,
            saved_act_i8: drv.alloc_zeros::<i8>(n_tok * d)?,
            saved_shared_hidden: drv.alloc_zeros::<i32>(n_tok * s_inter)?,
            saved_hidden: drv.alloc_zeros::<i32>(n_tok * 2 * inter)?,
            expert_ids: drv.alloc_zeros::<u32>(n_tok * 2)?,
            expert_w_q15: drv.alloc_zeros::<i32>(n_tok * 2)?,
        });
    }

    // v10 resume: the live E8 planes are the file's planes, the dequantized weights are decoded from them, and the
    // float shadows start equal to those weights. The starting quantization is skipped: re-quantizing a decoded group
    // need not give back the same planes, and the forward must start on exactly the file's weights.
    let mut hopf_state: Option<(Hopf2IHamTables<'_>, Vec<Hopf2IHamBlock<'_>>, DeviceBuf<'_, f32>)> = None;
    let mut uor_state: Option<(UorAddrTables<'_>, Vec<UorAddrBlock<'_>>, DeviceBuf<'_, f32>)> = None;
    let mut uor4_state: Option<(UorAddr4Tables<'_>, Vec<UorAddr4Block<'_>>, DeviceBuf<'_, f32>)> = None;
    let mut moe_state: Option<(MoE2I2ITables<'_>, Vec<MoE2I2IBlock<'_>>, MoE2I2IScratch<'_>)> = None;
    if let Some((ref e8_up, ref e8_down)) = resume_e8 {
        for (bi, gb) in gpu_blocks.iter_mut().enumerate() {
            for which in 0..2 {
                let mats = if which == 0 { &e8_up[bi] } else { &e8_down[bi] };
                let (idx, q, g, deq) = flatten_e8_planes(mats);
                if which == 0 {
                    drv.htod_copy_into(&idx, &mut gb.up_idx)?;
                    drv.htod_copy_into(&q, &mut gb.up_q)?;
                    drv.htod_copy_into(&g, &mut gb.up_g)?;
                    drv.htod_copy_into(&deq, &mut gb.up_deq)?;
                    drv.htod_copy_into(&deq, &mut gb.up_shadow)?;
                } else {
                    drv.htod_copy_into(&idx, &mut gb.down_idx)?;
                    drv.htod_copy_into(&q, &mut gb.down_q)?;
                    drv.htod_copy_into(&g, &mut gb.down_g)?;
                    drv.htod_copy_into(&deq, &mut gb.down_deq)?;
                    drv.htod_copy_into(&deq, &mut gb.down_shadow)?;
                }
            }
        }
        drv.synchronize()?;
        println!("[RESUME] routed experts: the file's E8 v10 planes are the live planes; shadows = the decoded weights (no starting quantization)");
    } else if hopf2i_ham {
        let pk = p13_kernels.as_ref().expect("p13_kernels loaded for Stage 2B");
        let mut h_tbl = Hopf2IHamTables::build(&drv, hopf_r as i32, gcfg.hopf_fibre_mode)?;
        let mut h_blks = Vec::with_capacity(nb);
        let mut d_init_bad = drv.alloc_zeros::<i32>(1)?;
        let mut d_recon = drv.alloc_zeros::<f32>(2)?;
        if let Some((ref h2_up, ref h2_down)) = resume_ham2 {
            let up_q_len = ((ne * inter) / 4) * (d / 4) * hopf_r * 4;
            let dn_q_len = ((ne * d) / 4) * (inter / 4) * hopf_r * 4;
            let mut d_tmp_qsh = drv.alloc_zeros::<f32>(if gcfg.opt_low_state { up_q_len.max(dn_q_len) } else { 1 })?;
            for (bi, gb) in gpu_blocks.iter_mut().enumerate() {
                let mut hb = Hopf2IHamBlock::alloc(&drv, ne, inter, d, hopf_r, hopf_permuted, gcfg.opt_low_state)?;
                for which in 0..2 {
                    let (mats, rows, cols) = if which == 0 { (&h2_up[bi], ne * inter, d) } else { (&h2_down[bi], ne * d, inter) };
                    let (idx, q, g) = flatten_ham2_planes(mats);
                    if which == 0 {
                        drv.htod_copy_into(&idx, &mut hb.up_idx)?;
                        drv.htod_copy_into(&q, &mut hb.up_q)?;
                        drv.htod_copy_into(&g, &mut hb.up_g)?;
                        unsafe {
                            let q_dest = if gcfg.opt_low_state { &mut d_tmp_qsh } else { &mut hb.up_q_shadow };
                            launch_hopf2i_ham_resume_expand(
                                &drv, pk, &mut h_tbl, &mut hb.up_idx, &mut hb.up_q, &mut hb.up_g,
                                q_dest, &mut gb.up_deq, &mut hb.up_w8_a, &mut hb.up_w8_b,
                                &mut d_init_bad, rows, cols,
                            )?;
                            if gcfg.opt_low_state {
                                let mut n_i64 = up_q_len as i64;
                                let mut cp = [d_tmp_qsh.as_param(), hb.up_q_w15.as_param(), arg_ptr(&mut n_i64)];
                                drv.launch(pk.f32_to_q15, (up_q_len.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut cp)?;
                            }
                        }
                    } else {
                        drv.htod_copy_into(&idx, &mut hb.down_idx)?;
                        drv.htod_copy_into(&q, &mut hb.down_q)?;
                        drv.htod_copy_into(&g, &mut hb.down_g)?;
                        unsafe {
                            let q_dest = if gcfg.opt_low_state { &mut d_tmp_qsh } else { &mut hb.down_q_shadow };
                            launch_hopf2i_ham_resume_expand(
                                &drv, pk, &mut h_tbl, &mut hb.down_idx, &mut hb.down_q, &mut hb.down_g,
                                q_dest, &mut gb.down_deq, &mut hb.down_w8_a, &mut hb.down_w8_b,
                                &mut d_init_bad, rows, cols,
                            )?;
                            if gcfg.opt_low_state {
                                let mut n_i64 = dn_q_len as i64;
                                let mut cp = [d_tmp_qsh.as_param(), hb.down_q_w15.as_param(), arg_ptr(&mut n_i64)];
                                drv.launch(pk.f32_to_q15, (dn_q_len.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut cp)?;
                            }
                        }
                    }
                }
                h_blks.push(hb);
            }
            drv.synchronize()?;
            if drv.dtoh_copy(&d_init_bad)?[0] != 0 {
                return Err("Stage 2B resume exceeded |w8_a|<=118 or |w8_b|<=59 bound".into());
            }
            println!("[RESUME] routed experts: the file's Ham2 v10 planes (idx/q/g) are the live planes; q_shadow/w8_a/w8_b/deq expanded directly (no starting quantization)");
        } else {
            let mut d_tmp_sh = drv.alloc_zeros::<f32>((eff_ne * eff_inter * d).max(eff_ne * d * eff_inter))?;
            let up_q_len = ((eff_ne * eff_inter) / 4) * (d / 4) * hopf_r * 4;
            let dn_q_len = ((eff_ne * d) / 4) * (eff_inter / 4) * hopf_r * 4;
            let mut d_tmp_qsh = drv.alloc_zeros::<f32>(if gcfg.opt_low_state { up_q_len.max(dn_q_len) } else { 1 })?;
            for (bi, blk) in init_model.blocks.iter().enumerate() {
                let (up_sh, dn_sh) = if let Some(ref bdir) = gcfg.init_qwen4_bundle {
                    let m = if nb <= 10 { bi } else { (bi * 9) / (nb - 1) };
                    let bp = std::path::Path::new(bdir);
                    let mut u = read_f32_file_exact(&bp.join(format!("blk{m}_exp_up.f32")), eff_ne * eff_inter * d)?;
                    let mut dn = read_f32_file_exact(&bp.join(format!("blk{m}_exp_down.f32")), eff_ne * d * eff_inter)?;
                    let ur = normalize_rms_inplace(&mut u, 0.25);
                    let dr = normalize_rms_inplace(&mut dn, 0.08);
                    println!("[TRANSPLANT-QWEN4] blk{bi}<-m{m} experts: exp_up raw_rms={ur:.4}->0.2500 | exp_dn raw_rms={dr:.4}->0.0800");
                    (u, dn)
                } else if moe_2i2i {
                    let mut m_up = TernaryBitPlaneMatrix::new_deterministic(
                        eff_ne * eff_inter,
                        d,
                        0x3C21_0A01u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    m_up.row_scale_q15.fill(128);
                    let mut m_dn = TernaryBitPlaneMatrix::new_deterministic(
                        eff_ne * d,
                        eff_inter,
                        0x3C21_0B01u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    m_dn.row_scale_q15.fill(128);
                    (bitplane_to_shadow_f32(&m_up), bitplane_to_shadow_f32(&m_dn))
                } else {
                    let (_, _, _, u) = flatten_experts_bitplane(&blk.experts_up);
                    let (_, _, _, dn) = flatten_experts_bitplane(&blk.experts_down);
                    (u, dn)
                };
                let mut hb = Hopf2IHamBlock::alloc(&drv, eff_ne, eff_inter, d, hopf_r, hopf_permuted, gcfg.opt_low_state)?;
                drv.htod_copy_into(&up_sh, &mut d_tmp_sh)?;
                unsafe {
                    let (idx_opt, q_opt) = if exportable_ham2 {
                        (Some(&mut hb.up_idx), Some(&mut hb.up_q))
                    } else {
                        (None, None)
                    };
                    if gcfg.opt_low_state {
                        launch_hopf2i_ham_init_lowstate_matrix(
                            &drv, pk, &mut h_tbl, &mut d_tmp_sh, &mut d_tmp_qsh, &mut hb.up_q_w15,
                            &mut gpu_blocks[bi].up_deq, &mut hb.up_w8_a, &mut hb.up_w8_b, &mut hb.up_g,
                            idx_opt, q_opt, &mut d_v10_ovf, &mut d_init_bad, &mut d_recon, eff_ne * eff_inter, d,
                        )?;
                    } else {
                        launch_hopf2i_ham_init_matrix(
                            &drv, pk, &mut h_tbl, &mut d_tmp_sh, &mut hb.up_q_shadow,
                            &mut gpu_blocks[bi].up_deq, &mut hb.up_w8_a, &mut hb.up_w8_b, &mut hb.up_g,
                            idx_opt, q_opt, &mut d_v10_ovf, &mut d_init_bad, &mut d_recon, eff_ne * eff_inter, d,
                        )?;
                    }
                }
                drv.htod_copy_into(&dn_sh, &mut d_tmp_sh)?;
                unsafe {
                    let (idx_opt, q_opt) = if exportable_ham2 {
                        (Some(&mut hb.down_idx), Some(&mut hb.down_q))
                    } else {
                        (None, None)
                    };
                    if gcfg.opt_low_state {
                        launch_hopf2i_ham_init_lowstate_matrix(
                            &drv, pk, &mut h_tbl, &mut d_tmp_sh, &mut d_tmp_qsh, &mut hb.down_q_w15,
                            &mut gpu_blocks[bi].down_deq, &mut hb.down_w8_a, &mut hb.down_w8_b, &mut hb.down_g,
                            idx_opt, q_opt, &mut d_v10_ovf, &mut d_init_bad, &mut d_recon, eff_ne * d, eff_inter,
                        )?;
                    } else {
                        launch_hopf2i_ham_init_matrix(
                            &drv, pk, &mut h_tbl, &mut d_tmp_sh, &mut hb.down_q_shadow,
                            &mut gpu_blocks[bi].down_deq, &mut hb.down_w8_a, &mut hb.down_w8_b, &mut hb.down_g,
                            idx_opt, q_opt, &mut d_v10_ovf, &mut d_init_bad, &mut d_recon, eff_ne * d, eff_inter,
                        )?;
                    }
                }
                h_blks.push(hb);
            }
            drv.synchronize()?;
            if drv.dtoh_copy(&d_init_bad)?[0] != 0 {
                return Err("Stage 2B init exceeded |w8_a|<=118 or |w8_b|<=59 bound".into());
            }
            let rec_h = drv.dtoh_copy(&d_recon)?;
            let recon_err = (rec_h[0] as f64) / (rec_h[1] as f64).max(1e-30);
            let dense_bytes = nb * (eff_ne * eff_inter * d + eff_ne * d * eff_inter) * 3 * 4;
            let q_bytes = nb * ((eff_ne * eff_inter / 4) * (d / 4) + (eff_ne * d / 4) * (eff_inter / 4)) * hopf_r * 4 * 3 * 4;
            let saved_pct = 100.0 * (1.0 - (q_bytes as f64) / (dense_bytes as f64));
            let fstr = match gcfg.hopf_fibre_mode { 1 => "base-only", 2 => "permuted", _ => "full" };
            let bpw = if hopf_r == 1 { 1.3125 } else { 2.0625 };
            println!(
                "[BAKEOFF-STAGE2B] weight_code={} (hopf2i-ham{}, bpw={:.4}, fibre={}) | compact q_shadow/m/v={:.1} MiB vs dense={:.1} MiB (-{:.0}% optimizer VRAM) | step-0 recon_rel_sq_err={:.4}",
                gcfg.weight_code, hopf_r, bpw, fstr,
                (q_bytes as f64) / (1024.0 * 1024.0), (dense_bytes as f64) / (1024.0 * 1024.0), saved_pct, recon_err
            );
            if gcfg.opt_low_state {
                let ls_bytes = nb * (
                    lowstate_vram_bytes((eff_ne * eff_inter) / 4, d * hopf_r)
                    + lowstate_vram_bytes((eff_ne * d) / 4, eff_inter * hopf_r)
                );
                let ratio = (q_bytes as f64) / (ls_bytes as f64);
                println!(
                    "[P2C-OPT] --opt-low-state ON (Ham{}) | q_w15+m_i4+row_rms={:.1} MiB vs FP32 compact AdamW={:.1} MiB ({:.2}x compression)",
                    hopf_r, (ls_bytes as f64) / 1048576.0, (q_bytes as f64) / 1048576.0, ratio
                );
            }
        }
        hopf_state = Some((h_tbl, h_blks, d_recon));
    } else if uor_addr {
        let pk = p13_kernels.as_ref().expect("p13_kernels loaded for Stage 3C UOR-ADDR");
        let mut ua_tbl = UorAddrTables::build(&drv, gcfg.uor_addr_tiles)?;
        let mut u_blks = Vec::with_capacity(nb);
        let mut d_init_bad = drv.alloc_zeros::<i32>(1)?;
        let mut d_recon = drv.alloc_zeros::<f32>(2)?;
        for (bi, gb) in gpu_blocks.iter_mut().enumerate() {
            let mut ub = UorAddrBlock::alloc(&drv, eff_ne, eff_inter, d, ua_tbl.k_tiles)?;
            unsafe {
                launch_uor_addr_init_matrix(
                    &drv, pk, &mut ua_tbl, &mut gb.up_shadow,
                    &mut ub.up_cb_f32, &mut ub.up_cb_i8, &mut ub.up_cb_inv_norm,
                    &mut gb.up_deq, &mut ub.up_w8, &mut ub.up_tile_ids, &mut ub.up_syms,
                    &mut ub.up_q_tiles, &mut ub.up_g, &mut d_init_bad, &mut d_recon,
                    eff_ne * eff_inter, d,
                )?;
                launch_uor_addr_init_matrix(
                    &drv, pk, &mut ua_tbl, &mut gb.down_shadow,
                    &mut ub.down_cb_f32, &mut ub.down_cb_i8, &mut ub.down_cb_inv_norm,
                    &mut gb.down_deq, &mut ub.down_w8, &mut ub.down_tile_ids, &mut ub.down_syms,
                    &mut ub.down_q_tiles, &mut ub.down_g, &mut d_init_bad, &mut d_recon,
                    eff_ne * d, eff_inter,
                )?;
            }
            let _ = bi;
            u_blks.push(ub);
        }
        drv.synchronize()?;
        if drv.dtoh_copy(&d_init_bad)?[0] != 0 {
            return Err("Stage 3C UOR-ADDR init exceeded |w8| <= 119 bound".into());
        }
        let rec_h = drv.dtoh_copy(&d_recon)?;
        let recon_err = (rec_h[0] as f64) / (rec_h[1] as f64).max(1e-30);
        println!(
            "[BAKEOFF-STAGE3C] weight_code=6 (uor-addr, raw_bpw=0.4102, K={} canonical tiles -> {} rotated via Cl(0,6)) | step-0 recon_rel_sq_err={:.4}",
            ua_tbl.k_tiles, ua_tbl.k_tiles * 64, recon_err
        );
        uor_state = Some((ua_tbl, u_blks, d_recon));
    } else if uor_addr4 {
        let pk = p13_kernels.as_ref().expect("p13_kernels loaded for Stage 3C UOR-ADDR-TILE4");
        let k_req = if let Some((ref cb4, _, _)) = resume_tile4 {
            cb4.k_tiles as usize
        } else {
            gcfg.uor_addr_tiles
        };
        let mut ua4_tbl = UorAddr4Tables::build(&drv, k_req)?;
        ua4_tbl.l2_scale = gcfg.tile4_l2_scale;
        if gcfg.tile4_l2_scale {
            println!("[P6B3] --tile4-l2-scale ON (6-candidate L2-optimal group scale, zero wire-format change)");
        }
        let mut u4_blks = Vec::with_capacity(nb);
        let mut d_init_bad = drv.alloc_zeros::<i32>(1)?;
        let mut d_recon = drv.alloc_zeros::<f32>(2)?;
        if let Some((ref cb4, ref t4_up, ref t4_dn)) = resume_tile4 {
            for (bi, gb) in gpu_blocks.iter_mut().enumerate() {
                let mut ub4 = UorAddr4Block::alloc(&drv, eff_ne, eff_inter, d, ua4_tbl.k_tiles, gcfg.opt_low_state)?;
                let (ucb_f32, ucb_i8, ucb_col, ucb_inv) = tile4_cb_aux_tables(&cb4.up_cb_i8[bi]);
                drv.htod_copy_into(&ucb_f32, &mut ub4.up_cb_f32)?;
                drv.htod_copy_into(&ucb_i8, &mut ub4.up_cb_i8)?;
                drv.htod_copy_into(&ucb_col, &mut ub4.up_cb_col_i32)?;
                drv.htod_copy_into(&ucb_inv, &mut ub4.up_cb_inv_norm)?;
                let (dcb_f32, dcb_i8, dcb_col, dcb_inv) = tile4_cb_aux_tables(&cb4.down_cb_i8[bi]);
                drv.htod_copy_into(&dcb_f32, &mut ub4.down_cb_f32)?;
                drv.htod_copy_into(&dcb_i8, &mut ub4.down_cb_i8)?;
                drv.htod_copy_into(&dcb_col, &mut ub4.down_cb_col_i32)?;
                drv.htod_copy_into(&dcb_inv, &mut ub4.down_cb_inv_norm)?;

                let (up_ps, up_gp) = pack_slots_from_tile4_mats(&t4_up[bi]);
                drv.htod_copy_into(&up_ps, &mut ub4.up_packed_slots)?;
                drv.htod_copy_into(&up_gp, &mut ub4.up_g)?;
                let (dn_ps, dn_gp) = pack_slots_from_tile4_mats(&t4_dn[bi]);
                drv.htod_copy_into(&dn_ps, &mut ub4.down_packed_slots)?;
                drv.htod_copy_into(&dn_gp, &mut ub4.down_g)?;

                unsafe {
                    if gcfg.opt_low_state {
                        launch_uor_addr4_resume_expand(
                            &drv, pk, &mut ua4_tbl, &mut ub4.up_packed_slots, &mut ub4.up_g,
                            &mut ub4.up_cb_i8, &mut gb.up_deq, &mut ub4.up_w8,
                            Some(&mut ub4.up_w_q15), None, &mut d_init_bad, eff_ne * eff_inter, d,
                        )?;
                        launch_uor_addr4_resume_expand(
                            &drv, pk, &mut ua4_tbl, &mut ub4.down_packed_slots, &mut ub4.down_g,
                            &mut ub4.down_cb_i8, &mut gb.down_deq, &mut ub4.down_w8,
                            Some(&mut ub4.down_w_q15), None, &mut d_init_bad, eff_ne * d, eff_inter,
                        )?;
                    } else {
                        launch_uor_addr4_resume_expand(
                            &drv, pk, &mut ua4_tbl, &mut ub4.up_packed_slots, &mut ub4.up_g,
                            &mut ub4.up_cb_i8, &mut gb.up_deq, &mut ub4.up_w8,
                            None, Some(&mut gb.up_shadow), &mut d_init_bad, eff_ne * eff_inter, d,
                        )?;
                        launch_uor_addr4_resume_expand(
                            &drv, pk, &mut ua4_tbl, &mut ub4.down_packed_slots, &mut ub4.down_g,
                            &mut ub4.down_cb_i8, &mut gb.down_deq, &mut ub4.down_w8,
                            None, Some(&mut gb.down_shadow), &mut d_init_bad, eff_ne * d, eff_inter,
                        )?;
                    }
                }
                u4_blks.push(ub4);
            }
            drv.synchronize()?;
            if drv.dtoh_copy(&d_init_bad)?[0] != 0 {
                return Err("Stage 3C UOR-ADDR-TILE4 resume exceeded |w8| <= 111 or canonical bound".into());
            }
            println!("[RESUME] routed experts: the file's Tile4 B_4 v10 planes (packed_slots/g/codebooks) are the live planes; w8/deq expanded directly (no starting quantization)");
        } else {
        let mut d_tmp_sh = drv.alloc_zeros::<f32>(if gcfg.opt_low_state { (eff_ne * eff_inter * d).max(eff_ne * d * eff_inter) } else { 1 })?;
        for (bi, gb) in gpu_blocks.iter_mut().enumerate() {
            let mut ub4 = UorAddr4Block::alloc(&drv, eff_ne, eff_inter, d, ua4_tbl.k_tiles, gcfg.opt_low_state)?;
            if gcfg.opt_low_state {
                let (up_sh, dn_sh) = if let Some(ref bdir) = gcfg.init_qwen4_bundle {
                    let m = if nb <= 10 { bi } else { (bi * 9) / (nb - 1) };
                    let bp = std::path::Path::new(bdir);
                    let mut u = read_f32_file_exact(&bp.join(format!("blk{m}_exp_up.f32")), eff_ne * eff_inter * d)?;
                    let mut dn = read_f32_file_exact(&bp.join(format!("blk{m}_exp_down.f32")), eff_ne * d * eff_inter)?;
                    let ur = normalize_rms_inplace(&mut u, 0.25);
                    let dr = normalize_rms_inplace(&mut dn, 0.08);
                    println!("[TRANSPLANT-QWEN4] blk{bi}<-m{m} experts: exp_up raw_rms={ur:.4}->0.2500 | exp_dn raw_rms={dr:.4}->0.0800");
                    (u, dn)
                } else if moe_2i2i {
                    let mut m_up = TernaryBitPlaneMatrix::new_deterministic(
                        eff_ne * eff_inter,
                        d,
                        0x3C21_0A01u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    m_up.row_scale_q15.fill(128);
                    let mut m_dn = TernaryBitPlaneMatrix::new_deterministic(
                        eff_ne * d,
                        eff_inter,
                        0x3C21_0B01u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    m_dn.row_scale_q15.fill(128);
                    (bitplane_to_shadow_f32(&m_up), bitplane_to_shadow_f32(&m_dn))
                } else {
                    let blk = &init_model.blocks[bi];
                    let (_, _, _, u) = flatten_experts_bitplane(&blk.experts_up);
                    let (_, _, _, dn) = flatten_experts_bitplane(&blk.experts_down);
                    (u, dn)
                };
                drv.htod_copy_into(&up_sh, &mut d_tmp_sh)?;
                unsafe {
                    launch_uor_addr4_init_lowstate_matrix(
                        &drv, pk, &mut ua4_tbl, &mut d_tmp_sh, &mut ub4.up_w_q15,
                        &mut ub4.up_cb_f32, &mut ub4.up_cb_i8, &mut ub4.up_cb_col_i32, &mut ub4.up_cb_inv_norm,
                        &mut gb.up_deq, &mut ub4.up_w8, &mut ub4.up_packed_slots, &mut ub4.up_g,
                        &mut d_init_bad, &mut d_recon, eff_ne * eff_inter, d,
                    )?;
                }
                drv.htod_copy_into(&dn_sh, &mut d_tmp_sh)?;
                unsafe {
                    launch_uor_addr4_init_lowstate_matrix(
                        &drv, pk, &mut ua4_tbl, &mut d_tmp_sh, &mut ub4.down_w_q15,
                        &mut ub4.down_cb_f32, &mut ub4.down_cb_i8, &mut ub4.down_cb_col_i32, &mut ub4.down_cb_inv_norm,
                        &mut gb.down_deq, &mut ub4.down_w8, &mut ub4.down_packed_slots, &mut ub4.down_g,
                        &mut d_init_bad, &mut d_recon, eff_ne * d, eff_inter,
                    )?;
                }
            } else {
                unsafe {
                    launch_uor_addr4_init_matrix(
                        &drv, pk, &mut ua4_tbl, &mut gb.up_shadow,
                        &mut ub4.up_cb_f32, &mut ub4.up_cb_i8, &mut ub4.up_cb_col_i32, &mut ub4.up_cb_inv_norm,
                        &mut gb.up_deq, &mut ub4.up_w8, &mut ub4.up_packed_slots, &mut ub4.up_g,
                        &mut d_init_bad, &mut d_recon, eff_ne * eff_inter, d,
                    )?;
                    launch_uor_addr4_init_matrix(
                        &drv, pk, &mut ua4_tbl, &mut gb.down_shadow,
                        &mut ub4.down_cb_f32, &mut ub4.down_cb_i8, &mut ub4.down_cb_col_i32, &mut ub4.down_cb_inv_norm,
                        &mut gb.down_deq, &mut ub4.down_w8, &mut ub4.down_packed_slots, &mut ub4.down_g,
                        &mut d_init_bad, &mut d_recon, eff_ne * d, eff_inter,
                    )?;
                }
            }
            u4_blks.push(ub4);
        }
        drv.synchronize()?;
        if drv.dtoh_copy(&d_init_bad)?[0] != 0 {
            return Err("Stage 3C UOR-ADDR-TILE4 init exceeded |w8| <= 111 bound".into());
        }
        let rec_h = drv.dtoh_copy(&d_recon)?;
        let recon_err = (rec_h[0] as f64) / (rec_h[1] as f64).max(1e-30);
        let eff_bpw = if moe_2i2i { 1.125 / 60.0 } else { 1.125 };
        println!(
            "[BAKEOFF-STAGE3C] weight_code=7 (uor-addr-tile4, raw_bpw=1.1250, eff_bpw={:.4}, K={} 4x4 canonical tiles -> {} rotated via B_4) | step-0 recon_rel_sq_err={:.4}",
            eff_bpw, ua4_tbl.k_tiles, ua4_tbl.k_tiles * 384, recon_err
        );
        }
        if gcfg.opt_low_state && !u4_blks.is_empty() {
            let fp_bytes = nb * (eff_ne * eff_inter * d + eff_ne * d * eff_inter) * 12;
            let ls_bytes = nb * (
                lowstate_vram_bytes(u4_blks[0].up_opt_rows, u4_blks[0].up_opt_cols)
                + lowstate_vram_bytes(u4_blks[0].down_opt_rows, u4_blks[0].down_opt_cols)
            );
            let ratio = (fp_bytes as f64) / (ls_bytes as f64);
            println!(
                "[P2C-OPT] --opt-low-state ON (uor-addr-tile4) | w_q15+m_i4+row_rms={:.1} MiB vs FP32 AdamW={:.1} MiB ({:.2}x compression)",
                (ls_bytes as f64) / 1048576.0, (fp_bytes as f64) / 1048576.0, ratio
            );
        }
        uor4_state = Some((ua4_tbl, u4_blks, d_recon));
    } else if gcfg.weight_code != 0 {
        // Bake-off: quantize the starting shadows once so step 1 already trains through the code.
        let mut zero_f = 0.0f32;
        let mut one_f = 1.0f32;
        let mut code_arg = gcfg.weight_code;
        let mut init_arg = 1i32;
        let mut ms_arg = 1024i32;
        for gb in gpu_blocks.iter_mut() {
            for which in 0..2 {
                let (mut rows, mut cols) = if which == 0 { ((ne * inter) as i32, d as i32) } else { ((ne * d) as i32, inter as i32) };
                let (sh, m, v, dq) = if which == 0 {
                    (gb.up_shadow.as_param(), gb.up_m.as_param(), gb.up_v.as_param(), gb.up_deq.as_param())
                } else {
                    (gb.down_shadow.as_param(), gb.down_m.as_param(), gb.down_v.as_param(), gb.down_deq.as_param())
                };
                let p = [
                    sh, m, v, sh, dq,
                    arg_ptr(&mut rows), arg_ptr(&mut cols),
                    arg_ptr(&mut zero_f), arg_ptr(&mut one_f), arg_ptr(&mut zero_f),
                    arg_ptr(&mut one_f), arg_ptr(&mut one_f), arg_ptr(&mut ms_arg),
                    arg_ptr(&mut code_arg), arg_ptr(&mut init_arg),
                ];
                let mut pv: Vec<*mut c_void> = p.to_vec();
                let f_init = if gcfg.weight_code == 3 {
                    if which == 0 {
                        pv.extend([gb.up_idx.as_param(), gb.up_q.as_param(), gb.up_g.as_param()]);
                    } else {
                        pv.extend([gb.down_idx.as_param(), gb.down_q.as_param(), gb.down_g.as_param()]);
                    }
                    pv.push(d_v10_ovf.as_param());
                    kernels.adamw_v10
                } else {
                    kernels.adamw_code
                };
                unsafe {
                    if gcfg.weight_code == 3 {
                        launch_adamw_v10_split(&drv, &kernels, &pv, rows as usize, cols as usize, true, &mut d_row_touched)?;
                    } else {
                        drv.launch(f_init, (rows as u32, 1, 1), (256, 1, 1), 0, &mut pv)?;
                    }
                }
            }
        }
        drv.synchronize()?;
        println!("[BAKEOFF] routed-expert weight code {} ({}); starting shadows quantized", gcfg.weight_code,
            match gcfg.weight_code {
                1 => "E8 2-level share-half, 2.75 bpw",
                3 => "UORL v10 E8 2-level share-half g64, integer forward, 2.75 bpw",
                _ => "Hopf 2I 1-level, 3.00 bpw",
            });
    }

    let mut d_tokens = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_targets = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_mask = drv.alloc_zeros::<u8>(n_tok)?;
    let mut d_spk = drv.alloc_zeros::<u8>(n_tok)?;
    let mut d_carriers = drv.alloc_zeros::<i32>(n_tok * d)?;
    let mut d_q_proj = drv.alloc_zeros::<i32>(n_tok * qk_dim)?;
    let mut d_k_proj = drv.alloc_zeros::<i32>(n_tok * qk_dim)?;
    let mut d_dq_proj = drv.alloc_zeros::<f32>(n_tok * qk_dim)?;
    let mut d_dk_proj = drv.alloc_zeros::<f32>(n_tok * qk_dim)?;
    let mut d_dv_proj = drv.alloc_zeros::<f32>(n_tok * d)?;
    let mut d_gate_diff = drv.alloc_zeros::<f32>(n_tok)?;
    // B1 (weight codes 1-3): per-route rows, the route buckets and, for --grad-compare, the old kernel's outputs.
    let b1 = gcfg.weight_code != 0;
    if b1 && (d % 64 != 0 || inter % 64 != 0) {
        return Err(format!("B1 expert backward needs d_model and expert_inter multiples of 64 (d={d} inter={inter})").into());
    }
    if b1 && (inter > 256 || d > 2048) {
        return Err(format!("the expert backward needs expert_inter <= 256 and d_model <= 2048 (inter={inter} d={d})").into());
    }
    // Legacy non-TC input-gradient kernels hold d_model <= 2048 and shared_inter <= 512 in shared memory.
    if (s_inter > 512 && !gcfg.tc_trunk) || d > 2048 {
        return Err(format!("the input-gradient kernels need shared_inter <= 512 (or --tc-trunk) and d_model <= 2048 (s_inter={s_inter} d={d})").into());
    }
    if b1 && ne > 256 {
        return Err(format!("the expert route buckets support at most 256 experts ({ne})").into());
    }
    if !moe_2i2i && d > 512 {
        return Err(format!(
            "d_model={d} > 512 requires --moe-2i2i (legacy non-moe_2i2i kernels keep s_exp_out[512])"
        ).into());
    }
    // B2 kernels where their limits hold, else the old ones (weight code 0 only reaches the second case).
    let b2_shared = s_inter <= 384 && d <= 512;
    let b2_qkv_tok = d <= 512 && qk_dim <= 128;
    let b2_buckets = eff_ne <= 256;
    let r_routes = if moe_2i2i { 2 * MOE_2I2I_ACTIVE_K * n_tok } else { 2 * n_tok };
    let n_chunks = r_routes.div_ceil(ROUTE_CHUNK);
    let sz = |n: usize| if b1 { n } else { 1 };
    // The route buckets serve every weight code (B2 router gradient); the GEMM rows only codes 1-3 (B1).
    let mut b1_bufs = B1Bufs {
        gd_rows: drv.alloc_zeros::<f32>(sz(r_routes * d))?,
        gu_rows: drv.alloc_zeros::<f32>(sz(r_routes * eff_inter))?,
        hq_rows: drv.alloc_zeros::<f32>(sz(r_routes * eff_inter))?,
        counts: drv.alloc_zeros::<i32>(n_chunks * eff_ne)?,
        starts: drv.alloc_zeros::<i32>(eff_ne + 1)?,
        perm: drv.alloc_zeros::<i32>(r_routes)?,
        dhid_rows: drv.alloc_zeros::<f32>(sz(r_routes * eff_inter))?,
        rd_rows: drv.alloc_zeros::<f32>(sz(r_routes * eff_inter))?,
        din_rows: drv.alloc_zeros::<f32>(sz(r_routes * d))?,
    };
    let fwd_i8_w8_sz = |n: usize| if gcfg.weight_code == 3 { n } else { 1 };
    let fwd_i8_sz = |n: usize| if gcfg.weight_code == 3 || ((hopf2i_ham || uor_addr || uor_addr4 || moe_2i2i) && !hopf_permuted) { n } else { 1 };
    let mut fwd_i8 = FwdI8Bufs {
        up_w8: drv.alloc_zeros::<i8>(fwd_i8_w8_sz(ne * inter * d))?,
        down_w8: drv.alloc_zeros::<i8>(fwd_i8_w8_sz(ne * d * inter))?,
        hq8: drv.alloc_zeros::<i8>(fwd_i8_sz(r_routes * eff_inter))?,
        contrib: drv.alloc_zeros::<i32>(fwd_i8_sz(r_routes * d))?,
        bad: drv.alloc_zeros::<i32>(1)?,
    };
    // B2 --grad-compare scratch: the old row-reduction kernels write here (sized for the largest replaced output).
    let gc2_len = (vocab * ro_dim).max(ro_dim * d).max(d * d).max(qk_dim * d).max(s_inter * d).max(ne * d);
    let gc2_sz = |n: usize| if gcfg.grad_compare { n } else { 1 };
    let mut gc2_out = drv.alloc_zeros::<f32>(gc2_sz(gc2_len))?;
    let mut gc2_bias = drv.alloc_zeros::<f32>(gc2_sz(vocab))?;
    let cmp_sz = |n: usize| if b1 && gcfg.grad_compare { n } else { 1 };
    let mut gc_dc = drv.alloc_zeros::<f32>(cmp_sz(n_tok * d))?;
    let mut gc_gate = drv.alloc_zeros::<f32>(cmp_sz(n_tok))?;
    let mut gc_up = drv.alloc_zeros::<f32>(cmp_sz(eff_ne * eff_inter * d))?;
    let mut gc_down = drv.alloc_zeros::<f32>(cmp_sz(eff_ne * d * eff_inter))?;
    // B3(a)/(b): mode-10 coalesced scan partials, non-blocking weight-grad stream/events, and --grad-compare scratch.
    let b3_m10 = kernels.mem_mode == 10 && gcfg.carrier_exact_bwd && d % nh == 0 && (d / nh) % 32 == 0 && d / nh <= 64;
    let warps_per_head = if b3_m10 { (d / nh) / 32 } else { 1 };
    let b3_sz = |n: usize| if b3_m10 { n } else { 1 };
    let mut d_bwd_kq_part = drv.alloc_zeros::<f32>(b3_sz(n_tok * nh * warps_per_head * 32))?;
    let mut d_bwd_db_part = drv.alloc_zeros::<f32>(b3_sz(n_tok * nh * warps_per_head))?;
    let chunk_scan_w = 256usize;
    let chunk_scan_on = b3_m10 && gcfg.chunk_bwd_scan && gcfg.seq_len > chunk_scan_w && gcfg.seq_len % chunk_scan_w == 0;
    let chunk_scan_c = if chunk_scan_on { gcfg.seq_len / chunk_scan_w } else { 1 };
    let cs_sz = |n: usize| if chunk_scan_on { n } else { 1 };
    let mut d_chunk_m = drv.alloc_zeros::<f32>(cs_sz(gcfg.batch * chunk_scan_c * nh * 256))?;
    let mut d_chunk_loc = drv.alloc_zeros::<f32>(cs_sz(gcfg.batch * chunk_scan_c * nh * 16 * (d / nh)))?;
    let mut d_chunk_init = drv.alloc_zeros::<f32>(cs_sz(gcfg.batch * chunk_scan_c * nh * 16 * (d / nh)))?;
    let mut d_chunk_tail = drv.alloc_zeros::<f32>(cs_sz(gcfg.batch * chunk_scan_c * d * 3))?;
    if gcfg.chunk_bwd_scan {
        println!(
            "[P2C-SCAN] --chunk-bwd-scan {} | W={} C={} (2-pass exact V11-F parallel backward scan)",
            if chunk_scan_on { "ON" } else { "AUTO-FALLBACK(seq)" },
            chunk_scan_w, chunk_scan_c
        );
    }
    let b3_cmp_sz = |n: usize| if b3_m10 && gcfg.grad_compare { n } else { 1 };
    let mut gc_b3_car = drv.alloc_zeros::<i32>(b3_cmp_sz(n_tok * d))?;
    let mut gc_b3_kq_sh = drv.alloc_zeros::<i16>(b3_cmp_sz(n_tok * nh * 2 * shm))?;
    let mut gc_b3_kq_r = drv.alloc_zeros::<f32>(b3_cmp_sz(n_tok * nh * 2))?;
    let mut gc_b3_hmem_old = drv.alloc_zeros::<i32>(b3_cmp_sz(n_tok * d * shm))?;
    let mut gc_b3_hmem_strided = drv.alloc_zeros::<i32>(b3_cmp_sz(n_tok * d * shm))?;
    let mut gc_b3_dc = drv.alloc_zeros::<f32>(b3_cmp_sz(n_tok * d))?;
    let mut gc_b3_dq = drv.alloc_zeros::<f32>(b3_cmp_sz(n_tok * qk_dim))?;
    let mut gc_b3_dk = drv.alloc_zeros::<f32>(b3_cmp_sz(n_tok * qk_dim))?;
    let mut gc_b3_dv = drv.alloc_zeros::<f32>(b3_cmp_sz(n_tok * d))?;
    let mut gc_b3_gw_conv = drv.alloc_zeros::<f32>(b3_cmp_sz(CONV_TAPS * d))?;
    let mut gc_b3_gw_shout = drv.alloc_zeros::<f32>(b3_cmp_sz(d))?;
    let mut gc_b3_gw_shq = drv.alloc_zeros::<f32>(b3_cmp_sz(qk_dim * SPHERICAL_HARMONICS_L4))?;
    let mut gc_b3_gw_shk = drv.alloc_zeros::<f32>(b3_cmp_sz(qk_dim * SPHERICAL_HARMONICS_L4))?;
    let mut gc_b3_fuse = drv.alloc_zeros::<u32>(b3_cmp_sz(4))?;
    let mut gc_b3_gt4 = drv.alloc_zeros::<u32>(1)?;
    let stream_wg = drv.create_stream()?;
    let ev_prep_done = drv.create_event()?;
    let ev_wg_done = drv.create_event()?;
    let b3_allow_overlap = std::env::var_os("UOR_B3_NO_OVERLAP").is_none();
    let mut d_dcarrier = drv.alloc_zeros::<f32>(n_tok * d)?;
    let mut d_shared_dhid = drv.alloc_zeros::<f32>(n_tok * s_inter)?;
    let mut d_shared_din = drv.alloc_zeros::<f32>(n_tok * d)?;
    let mut d_final_act_pos = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?;
    let mut d_final_act_neg = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?;
    let mut d_final_act_i8 = drv.alloc_zeros::<i8>(n_tok * d)?;
    let mut d_ro_vec = drv.alloc_zeros::<i32>(n_tok * ro_dim)?;
    let mut d_ro_act_pos = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_ro)?;
    let mut d_ro_act_neg = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_ro)?;
    let mut d_ro_act_i8 = drv.alloc_zeros::<i8>(n_tok * ro_dim)?;
    let mut d_logits = drv.alloc_zeros::<f32>(n_tok * vocab)?;
    let mut d_ro_dact = drv.alloc_zeros::<f32>(n_tok * ro_dim)?;
    let mut d_pred_tok = drv.alloc_zeros::<u32>(n_tok)?;
    let mut d_accum_loss = drv.alloc_zeros::<f32>(3)?;

    let mut mtp_train: Option<(Vec<MtpTrainHead<'_>>, MtpTrainScratch<'_>)> = if gcfg.mtp_heads > 0 {
        if gcfg.mtp_heads > MTP_MAX_HEADS {
            return Err(format!("--mtp-heads {} must be in 1..={MTP_MAX_HEADS}", gcfg.mtp_heads).into());
        }
        let mut heads = Vec::with_capacity(gcfg.mtp_heads);
        for k_m in 0..gcfg.mtp_heads {
            let mat = if let Some(ref pm) = resume_mtp {
                pm.proj[k_m].clone()
            } else {
                TernaryBitPlaneMatrix::new_deterministic(ro_dim, d, 0x3C00_0000 + k_m as u64)
            };
            let mtp_shadow = if resume_mtp.is_some() {
                bitplane_to_shadow_f32_resume(&mat, 256)
            } else {
                bitplane_to_shadow_f32(&mat)
            };
            heads.push(MtpTrainHead {
                pos: drv.htod_copy(&mat.pos_bits)?,
                neg: drv.htod_copy(&mat.neg_bits)?,
                scale: drv.htod_copy(&mat.row_scale_q15)?,
                shadow: drv.htod_copy(&mtp_shadow)?,
                m: drv.alloc_zeros::<f32>(ro_dim * d)?,
                v: drv.alloc_zeros::<f32>(ro_dim * d)?,
                grad: drv.alloc_zeros::<f32>(ro_dim * d)?,
            });
        }
        let sc = MtpTrainScratch {
            d_tgt: drv.alloc_zeros::<u16>(n_tok)?,
            d_msk: drv.alloc_zeros::<u8>(n_tok)?,
            d_ro_vec: drv.alloc_zeros::<i32>(n_tok * ro_dim)?,
            d_ro_pos: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_ro)?,
            d_ro_neg: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_ro)?,
            d_ro_i8: drv.alloc_zeros::<i8>(n_tok * ro_dim)?,
            d_ro_dact: drv.alloc_zeros::<f32>(n_tok * ro_dim)?,
            d_accum: drv.alloc_zeros::<f32>(3)?,
            h_tgt: vec![0u16; n_tok],
            h_msk: vec![0u8; n_tok],
        };
        println!(
            "[MTP] Multi-Token Prediction training ON: num_heads={} (gamma={}) | ro_dim={} d_model={}",
            gcfg.mtp_heads, 1 + gcfg.mtp_heads, ro_dim, d
        );
        Some((heads, sc))
    } else {
        None
    };

    let mut rlvr_gpu = if let Some(ref rp) = rlvr_plan {
        let ref_len = if gcfg.rlvr_kl_beta > 0.0 { n_tok * vocab } else { 1 };
        let d_ref_mb = drv.alloc_zeros::<f32>(ref_len)?;
        let ref_mbs_host: Vec<Vec<f32>> = vec![Vec::new(); rp.num_mb];
        Some((
            drv.alloc_zeros::<f32>(n_tok)?,
            drv.alloc_zeros::<f32>(n_tok)?,
            drv.alloc_zeros::<f32>(n_tok)?,
            d_ref_mb,
            ref_mbs_host,
        ))
    } else {
        None
    };
    let mut rlvr_pre_pass_sum = 0.0f64;
    let mut rlvr_pre_pass_cnt = 0usize;
    let mut rlvr_pre_fail_sum = 0.0f64;
    let mut rlvr_pre_fail_cnt = 0usize;
    let mut rlvr_post_pass_sum = 0.0f64;
    let mut rlvr_post_pass_cnt = 0usize;
    let mut rlvr_post_fail_sum = 0.0f64;
    let mut rlvr_post_fail_cnt = 0usize;
    let mut rlvr_pre_margin = 0.0f64;
    let mut rlvr_pre_pass_nll = 0.0f64;
    let mut rlvr_pre_fail_nll = 0.0f64;
    let mut csr_samp_i8: Vec<i8> = Vec::new();
    let mut csr_samp_tgts: Vec<u32> = Vec::new();

    // P0: one gradient set per block, so every gradient exists before any commit (global clip).
    let mut blk_grads: Vec<BlockGrads<'_>> = Vec::with_capacity(nb);
    for _ in 0..nb {
        blk_grads.push(BlockGrads {
            wq: drv.alloc_zeros::<f32>(qk_dim * d)?,
            wk: drv.alloc_zeros::<f32>(qk_dim * d)?,
            wv: drv.alloc_zeros::<f32>(d * d)?,
            wgate: drv.alloc_zeros::<f32>(ne * d)?,
            shared_up: drv.alloc_zeros::<f32>(s_inter * d)?,
            shared_dn: drv.alloc_zeros::<f32>(d * s_inter)?,
            up: drv.alloc_zeros::<f32>(eff_ne * eff_inter * d)?,
            down: drv.alloc_zeros::<f32>(eff_ne * d * eff_inter)?,
            w_conv: drv.alloc_zeros::<f32>(CONV_TAPS * d)?,
            sh_out: drv.alloc_zeros::<f32>(d)?,
            sh_q: drv.alloc_zeros::<f32>(qk_dim * SPHERICAL_HARMONICS_L4)?,
            sh_k: drv.alloc_zeros::<f32>(qk_dim * SPHERICAL_HARMONICS_L4)?,
        });
    }
    let n_eng_sites = if let Some(ref ep) = resume_engram {
        ep.sites.len()
    } else if gcfg.engram_on {
        if gcfg.engram_sites.is_empty() { 2 } else { gcfg.engram_sites.len() }
    } else {
        0
    };
    let sumsq_cap = 4 + 12 * nb.max(1) + 3 * n_eng_sites;
    let mut d_norm_partials = drv.alloc_zeros::<f32>(sumsq_cap * NORM_GRID)?;
    let mut d_sumsq_ptrs = drv.alloc_zeros::<u64>(sumsq_cap)?;
    let mut d_sumsq_lens = drv.alloc_zeros::<i32>(sumsq_cap)?;
    let mut d_sumsq_scales = drv.alloc_zeros::<f32>(sumsq_cap)?;
    let mut d_sumsq_partial = drv.alloc_zeros::<f64>(512)?;
    let mut sumsq_ptrs_h: Vec<u64> = Vec::with_capacity(sumsq_cap);
    let mut sumsq_lens_h: Vec<i32> = Vec::with_capacity(sumsq_cap);
    let mut sumsq_scales_h: Vec<f32> = Vec::with_capacity(sumsq_cap);
    let mut sumsq_meta_ready = false;
    let mut clip_hits = 0usize;
    let mut gnorm_sum = 0.0f64;
    let mut gnorm_max = 0.0f64;
    let mut gnorm_n = 0usize;
    // P0 diagnostics buffers (read-only measurements; nothing here feeds the update).
    let n_slots = 4 + 12 * nb.max(1);
    let mut d_diag_max = drv.alloc_zeros::<f32>(n_slots * NORM_GRID)?;
    let mut d_diag_cnt = drv.alloc_zeros::<u32>(n_slots * NORM_GRID)?;
    let mut d_car_sq = drv.alloc_zeros::<f32>((nb + 1) * NORM_GRID)?;
    let mut d_car_max = drv.alloc_zeros::<f32>((nb + 1) * NORM_GRID)?;
    let mut d_car_cnt = drv.alloc_zeros::<u32>((nb + 1) * NORM_GRID)?;
    let mut d_router_stats: Vec<DeviceBuf<'_, u64>> =
        (0..nb).map(|_| drv.alloc_zeros::<u64>(5)).collect::<Result<_, _>>()?;
    // P1: per-row RMS of each block's pre-block and mid-block norm inputs (recorded when
    // --norm-true-scale is on, and on diag steps), forward clamp-saturation counts and backward
    // fuse counts per block (diag steps).
    if gcfg.mid_norm_penalty > 0.0 && !gcfg.norm_true_scale {
        return Err("--mid-norm-penalty needs --norm-true-scale (it reads the recorded mid-norm input RMS)".into());
    }
    if !(gcfg.mid_norm_penalty >= 0.0 && gcfg.mid_norm_penalty.is_finite()) {
        return Err("--mid-norm-penalty must be a finite value >= 0".into());
    }
    let rms_len = if gcfg.norm_true_scale || gcfg.diag_every > 0 { n_tok } else { 1 };
    let mut d_rms_pre: Vec<DeviceBuf<'_, f32>> =
        (0..nb).map(|_| drv.alloc_zeros::<f32>(rms_len)).collect::<Result<_, _>>()?;
    let mut d_rms_mid: Vec<DeviceBuf<'_, f32>> =
        (0..nb).map(|_| drv.alloc_zeros::<f32>(rms_len)).collect::<Result<_, _>>()?;
    let mut d_clamp_stats = drv.alloc_zeros::<u64>(HOPF_CLAMP_STATS * nb.max(1))?;
    let mut d_fuse_cnt = drv.alloc_zeros::<u32>(4 * nb.max(1))?;
    let mut d_dhmem_gt4 = drv.alloc_zeros::<u32>(nb.max(1))?;
    let mut gate_bias_q8 = vec![vec![0i16; nh]; nb]; // V11-F: the served biases, for the log
    // P2 (read-only diag): mid-norm input split and expert share, per block.
    let mut d_p2_mix = drv.alloc_zeros::<u64>(P2_MIX_SUMS * nb.max(1))?;
    let mut d_p2_exp = drv.alloc_zeros::<u64>(P2_EXP_SUMS * nb.max(1))?;
    if gcfg.diag_every > 0 {
        if gcfg.clip_norm <= 0.0 {
            return Err("--diag-every needs --clip-norm > 0 (use 1e30 to measure without clipping)".into());
        }
        if !gcfg.router_ema && gcfg.diag_every % 20 != 0 {
            return Err("--diag-every must be a multiple of 20 with the v19 router rule".into());
        }
    }

    let eval_batches = if gcfg.smoke_test {
        2
    } else if gcfg.seq_len >= 512 {
        8
    } else {
        16
    };
    let (s3b_n_low, s3b_n_up, _s3b_n_post) = gcfg.stage3b_layout.unwrap_or((0, 0, 0));
    let s3b_stride = gcfg.stage3b_stride.max(1);
    let s3b_t_up = if s3b_active { gcfg.seq_len / s3b_stride } else { 1 };
    let s3b_n_up_tok = if s3b_active { gcfg.batch * s3b_t_up } else { 1 };
    let s3a_sz = |n: usize| if s3a_active { n } else { 1 };
    let s3b_sz = |n: usize| if s3b_active { n } else { 1 };
    let w_s3a_init = if let Some(ref rs) = resume_s3a {
        rs.w_s3a_q8.clone()
    } else if s3a_active && !gcfg.stage3a_random {
        init_stage3a_w_q8(d)
    } else {
        vec![0i16; 1]
    };
    let b_s3a_init_q8 = resume_s3a.as_ref().map(|r| r.b_s3a_q8).unwrap_or(0i32);
    let w_s3a_shadow_init: Vec<f32> = w_s3a_init.iter().map(|&x| x as f32 / 256.0f32).collect();
    let w_up_inj_init = if let Some(ref w) = resume_w_up_inj {
        w.clone()
    } else if s3b_active {
        vec![256i16; d]
    } else {
        vec![0i16; 1]
    };
    let w_up_inj_shadow_init: Vec<f32> = w_up_inj_init.iter().map(|&x| x as f32 / 1024.0f32).collect();
    let mut s3_state = Stage3State {
        s3a_active,
        s3a_split: gcfg.stage3a_split_block,
        s3a_target_frac: gcfg.stage3a_target_frac,
        s3a_target_bps: (gcfg.stage3a_target_frac.clamp(0.0, 1.0) * 10_000.0).round() as i32,
        s3a_random: gcfg.stage3a_random,
        b_s3a_f: b_s3a_init_q8 as f32,
        b_s3a_q8: b_s3a_init_q8,
        s3a_frac_ema: gcfg.stage3a_target_frac,
        s3a_k_max: 0,
        s3a_total_active: 0,
        w_s3a: drv.htod_copy(&w_s3a_init)?,
        w_s3a_shadow: drv.htod_copy(&w_s3a_shadow_init)?,
        w_s3a_m: drv.alloc_zeros::<f32>(s3a_sz(d))?,
        w_s3a_v: drv.alloc_zeros::<f32>(s3a_sz(d))?,
        grad_w_s3a: drv.alloc_zeros::<f32>(s3a_sz(d))?,
        s3a_pre_car: drv.alloc_zeros::<i32>(s3a_sz(n_tok * d))?,
        s3a_sub_car: drv.alloc_zeros::<i32>(s3a_sz(n_tok * d))?,
        s3a_sub_dc: drv.alloc_zeros::<f32>(s3a_sz(n_tok * d))?,
        s3a_z: drv.alloc_zeros::<i32>(s3a_sz(n_tok))?,
        s3a_act: drv.alloc_zeros::<u8>(s3a_sz(n_tok))?,
        s3a_gq8: drv.alloc_zeros::<u16>(s3a_sz(n_tok))?,
        s3a_rms: drv.alloc_zeros::<f32>(s3a_sz(n_tok))?,
        s3a_hnorm: drv.alloc_zeros::<i16>(s3a_sz(n_tok * d))?,
        s3a_idx: drv.alloc_zeros::<i32>(s3a_sz(n_tok))?,
        s3a_counts: drv.alloc_zeros::<i32>(s3a_sz(gcfg.batch))?,
        s3a_eval_active_sum: 0,
        s3a_eval_tok_sum: 0,
        s3b_active,
        s3b_n_low,
        s3b_n_up,
        s3b_stride,
        t_up: s3b_t_up,
        w_up_inj: drv.htod_copy(&w_up_inj_init)?,
        w_up_inj_shadow: drv.htod_copy(&w_up_inj_shadow_init)?,
        w_up_inj_m: drv.alloc_zeros::<f32>(s3b_sz(d))?,
        w_up_inj_v: drv.alloc_zeros::<f32>(s3b_sz(d))?,
        grad_w_up_inj: drv.alloc_zeros::<f32>(s3b_sz(d))?,
        s3b_lower_car: drv.alloc_zeros::<i32>(s3b_sz(n_tok * d))?,
        s3b_up_car: drv.alloc_zeros::<i32>(s3b_sz(s3b_n_up_tok * d))?,
        s3b_lower_dc: drv.alloc_zeros::<f32>(s3b_sz(n_tok * d))?,
        s3b_up_dc: drv.alloc_zeros::<f32>(s3b_sz(s3b_n_up_tok * d))?,
        cl06: if s3b_active && gcfg.stage3b_cl06 {
            let sel = Stage3BCl06Gpu::new(
                &drv,
                s3b_n_up_tok,
                d,
                resume_stage3b_cl06.as_ref(),
                gcfg.stage3b_cl06_null,
            )?;
            println!(
                "[STAGE3B-CL06] 64-frame {} Upper-R4 gauge ON | null={} | chunks={} ({}x{}) | d={} | resumed={}",
                if gcfg.stage3b_cl06_null == 2 { "B_8\\Cl+(0,6) shuf" } else { "Cl+(0,6)" },
                stage3b_cl06_null_label(gcfg.stage3b_cl06_null),
                s3b_n_up_tok, gcfg.batch, s3b_t_up, d, resume_stage3b_cl06.is_some()
            );
            Some(sel)
        } else {
            None
        },
    };
    let mut block_t_len: Vec<usize> = vec![gcfg.seq_len; nb];
    let mut block_n_tok: Vec<usize> = vec![n_tok; nb];
    if s3b_active {
        for bi in s3b_n_low..(s3b_n_low + s3b_n_up) {
            block_t_len[bi] = s3b_t_up;
            block_n_tok[bi] = s3b_n_up_tok;
        }
    }
    let p13_tc = if gcfg.tc_trunk { p13_kernels.as_ref() } else { None };
    let s3_grow_sched = HarmonicGrowthSchedule {
        steps: gcfg.s3_grow_sched.steps,
        sobolev: gcfg.s3_sobolev,
    };
    s3_grow_sched.validate()?;
    let init_s3_lmax = s3_grow_sched.active_l_max(0, gcfg.s3_bandlimit);
    let mut s3_native_state = if gcfg.s3_harmonics_native {
        if gcfg.s3_primary && qk_dim < 8 + 8 * nh {
            return Err(format!(
                "--s3-primary requires qk_dim >= 8 + 8 * num_heads (got qk_dim={qk_dim}, num_heads={nh})"
            )
            .into());
        }
        let mut tbl = S3NativeTables::build(&drv, init_s3_lmax, gcfg.s3_null, gcfg.s3_grad_route, gcfg.s3_primary)?;
        tbl.s3_growth_enabled = s3_grow_sched.is_enabled();
        tbl.s3_sobolev = gcfg.s3_sobolev;
        if gcfg.wigner_d {
            if !gcfg.s3_primary {
                return Err("--wigner-d requires --s3-primary".into());
            }
            tbl.enable_wigner_d(&drv, gcfg.wigner_d_null)?;
        }
        let mut blks = Vec::with_capacity(nb);
        for bi in 0..nb {
            let mut sb = S3NativeBlock::new_with_primary(
                &drv,
                bi,
                gcfg.batch,
                block_t_len[bi],
                nh,
                qk_dim,
                init_s3_lmax,
                gcfg.s3_primary,
                Some(&tbl.harm_table),
                resume_s3_primary.as_ref().map(|p| &p.blocks[bi]),
            )?;
            if gcfg.wigner_d {
                let init_heads = resume_wigner_d.as_ref().map(|wd| &wd.heads[bi * nh..(bi + 1) * nh]);
                sb.enable_wigner_d(&drv, p13_kernels.as_ref().ok_or("P13Kernels missing for --wigner-d")?, &mut tbl, nh, init_heads)?;
            }
            blks.push(sb);
        }
        let sc = S3NativeScratch::new(&drv, n_tok, d, gcfg.batch, nh)?;
        println!(
            "[P13] S^3 9-class native harmonics + Lie rotor + Kuramoto ON | s3_primary={} | L_max={} (grow={:?} sobolev={}) | null={} | grad_route={} | tc_trunk={}",
            gcfg.s3_primary, tbl.l_max, s3_grow_sched.steps, gcfg.s3_sobolev, gcfg.s3_null.as_str(), gcfg.s3_grad_route.as_str(), gcfg.tc_trunk
        );
        if gcfg.wigner_d {
            println!(
                "[WIGNER-D] Non-Abelian D^1+D^2 on 2I ON | null={} | sobolev={} (W1 damp 1/5, W2 damp 1/17) | heads={}/blk | resumed={}",
                gcfg.wigner_d_null.as_str(), gcfg.s3_sobolev, nh, resume_wigner_d.is_some()
            );
        }
        Some((tbl, blks, sc))
    } else {
        if gcfg.tc_trunk {
            println!("[P13] --tc-trunk INT8 Tensor Core trunk/shared backward acceleration ON");
        }
        None
    };
    if moe_2i2i {
        let m_tbl = MoE2I2ITables::build(&drv)?;
        let mut m_blks = Vec::with_capacity(nb);
        for bi in 0..nb {
            let mut mb = MoE2I2IBlock::alloc(&drv, bi, block_n_tok[bi], d)?;
            if let Some(ref m2) = resume_moe_2i2i {
                let bp = &m2.blocks[bi];
                let w1_f: Vec<f32> = bp.w_r1_q12.iter().map(|&v| (v as f32) / 4096.0).collect();
                let w2_f: Vec<f32> = bp.w_r2_q12.iter().map(|&v| (v as f32) / 4096.0).collect();
                let b1_f: Vec<f32> = bp.b1_q12.iter().map(|&v| (v as f32) / 4096.0).collect();
                let b2_f: Vec<f32> = bp.b2_q12.iter().map(|&v| (v as f32) / 4096.0).collect();
                drv.htod_copy_into(&w1_f, &mut mb.w_r1)?;
                drv.htod_copy_into(&w2_f, &mut mb.w_r2)?;
                drv.htod_copy_into(&b1_f, &mut mb.b1)?;
                drv.htod_copy_into(&b2_f, &mut mb.b2)?;
                mb.b1_host = b1_f;
                mb.b2_host = b2_f;
            } else if gcfg.init_qwen4_bundle.is_some() && bi == 0 {
                println!("[TRANSPLANT-QWEN4-V2] MoE2I2I router: preserving isotropic MoE2I2IBlock::alloc init across all {nb} blocks (keeps all 240 transplanted experts alive)");
            }
            m_blks.push(mb);
        }
        let ms = MoE2I2IScratch::alloc(&drv, n_tok, s_inter)?;
        let addr_p = s3c_addressable_params(nb, d, eff_inter);
        println!(
            "[STAGE3C] --moe-2i2i ON | 2I x 2I = 14,400 micro-experts (top-6 x {} = 384 active) | 240 physical experts ({:.2}B addressable){}",
            eff_inter, (addr_p as f64) / 1e9,
            if let Some(ref m2) = resume_moe_2i2i { format!(" | RESUMED q12 router + SO(2)=({},{})", m2.c_base_q15, m2.c_delta_q15) } else { String::new() }
        );
        moe_state = Some((m_tbl, m_blks, ms));
    }
    if s3_grow_sched.is_enabled() || gcfg.s3_sobolev || (moe_2i2i && (gcfg.moe_2i2i_grow_sched.delta_start > 0 || (gcfg.moe_2i2i_lr_mult - 1.0).abs() > 1e-6)) || uor_addr4 {
        let (_, _, cb_q0, cd_q0) = gcfg.moe_2i2i_grow_sched.scales_for_step(0);
        println!(
            "[P2B] grow_steps={:?} sobolev={} | cb4_lr_mult={:.1} cb4_wd={:.3} | 2i2i_delta_start={} ramp={} lr_mult={:.2} step0_q15=({},{})",
            s3_grow_sched.steps, gcfg.s3_sobolev, gcfg.uor_addr4_cb_lr_mult, gcfg.uor_addr4_cb_wd,
            gcfg.moe_2i2i_grow_sched.delta_start, gcfg.moe_2i2i_grow_sched.delta_ramp, gcfg.moe_2i2i_lr_mult,
            cb_q0, cd_q0
        );
    }
    let mut engram_state: Option<GpuEngram<'_>> = if gcfg.engram_on || resume_engram.is_some() {
        let pk = p13_kernels.as_ref().expect("p13_kernels loaded for --engram");
        let _ = pk;
        let sites = if let Some(ref ep) = resume_engram {
            let mut v = Vec::with_capacity(ep.sites.len());
            for sp in &ep.sites {
                v.push(GpuEngramSite::from_params(&drv, sp, d, n_tok.max(32))?);
            }
            println!(
                "[ENGRAM] RESUMED {} site(s) from checkpoint (after_blocks={:?}, total_rows={:?}, null_perm={}, lr_mult={:.1})",
                v.len(),
                v.iter().map(|s| s.after_block).collect::<Vec<_>>(),
                v.iter().map(|s| s.total_rows).collect::<Vec<_>>(),
                gcfg.engram_null_perm,
                gcfg.engram_lr_mult,
            );
            v
        } else {
            let site_blocks: Vec<usize> = if !gcfg.engram_sites.is_empty() {
                gcfg.engram_sites.clone()
            } else if let Some((nl, nu, _)) = gcfg.stage3b_layout {
                vec![1.min(nl.saturating_sub(1)), (nl + nu).min(nb.saturating_sub(1))]
            } else {
                vec![1.min(nb.saturating_sub(1)), (nb / 2).min(nb.saturating_sub(1))]
            };
            let mut v = Vec::with_capacity(site_blocks.len());
            for (si, &ab) in site_blocks.iter().enumerate() {
                if let Some((nl, nu, _)) = gcfg.stage3b_layout {
                    if ab >= nl && ab < nl + nu {
                        return Err(format!("--engram-sites block {ab} sits inside Stage 3B upper blocks {nl}..{}", nl + nu).into());
                    }
                }
                v.push(GpuEngramSite::init_fresh(&drv, ab, d, gcfg.engram_rows, n_tok.max(32), 0xE67A_2026_0000_0000 + si as u64)?);
            }
            println!(
                "[ENGRAM] INIT {} fresh site(s) (after_blocks={:?}, rows/head~{}, total_rows={:?}, null_perm={}, lr_mult={:.1})",
                v.len(),
                v.iter().map(|s| s.after_block).collect::<Vec<_>>(),
                gcfg.engram_rows,
                v.iter().map(|s| s.total_rows).collect::<Vec<_>>(),
                gcfg.engram_null_perm,
                gcfg.engram_lr_mult,
            );
            v
        };
        Some(GpuEngram {
            d_model: d,
            sites,
            null_perm: gcfg.engram_null_perm,
            lr_mult: gcfg.engram_lr_mult,
        })
    } else {
        None
    };

    let active_moe_grow_sched = if resume_moe_2i2i.as_ref().is_some_and(|m2| m2.c_delta_q15 > 0) {
        MoE2I2IGrowthSchedule::disabled()
    } else {
        gcfg.moe_2i2i_grow_sched
    };
    let (init_cb_q15, init_cd_q15) = if let Some(ref m2) = resume_moe_2i2i {
        (m2.c_base_q15 as i32, m2.c_delta_q15 as i32)
    } else {
        let (_, _, cbq, cdq) = active_moe_grow_sched.scales_for_step(0);
        (cbq, cdq)
    };
    let mut last_moe_scales_q15 = (init_cb_q15, init_cd_q15);
    let (hopf_ev_init, s3c_ev_init) = if hopf2i_ham && !hopf_permuted && !moe_2i2i {
        let h_ev = match (&p13_kernels, &mut hopf_state) {
            (Some(pk), Some((_, ref mut h_blks, _))) => Some((pk, h_blks.as_mut_slice(), &mut b1_bufs, &mut fwd_i8)),
            _ => None,
        };
        (h_ev, None)
    } else if uor_addr || uor_addr4 || moe_2i2i {
        let s_ev = p13_kernels.as_ref().map(|pk| Stage3CEval {
            pk,
            uor4_blks: uor4_state.as_mut().map(|(_, ub4, _)| ub4.as_mut_slice()),
            uor_blks: uor_state.as_mut().map(|(_, ub, _)| ub.as_mut_slice()),
            hopf_blks: if moe_2i2i { hopf_state.as_mut().map(|(_, hb, _)| hb.as_mut_slice()) } else { None },
            moe_state: moe_state.as_mut().map(|(mt, mb, ms)| (mt, mb.as_mut_slice(), ms)),
            b1_b: &mut b1_bufs,
            fi8_b: &mut fwd_i8,
            moe_scales_q15: (init_cb_q15, init_cd_q15),
        });
        (None, s_ev)
    } else {
        (None, None)
    };
    let mut rlvr_prose_val_before: Option<EvalMetrics> = None;
    let val_init = if rlvr_plan.is_some() && gcfg.rlvr_replay_data.is_none() {
        EvalMetrics { nll: 0.0, bpt: 0.0, top1_tok_acc_pct: 0.0, count: 0.0 }
    } else {
        let ev = run_eval_pass(
            &drv, &kernels, cfg, s_inter, ro_dim, val_tokens, val_mask, eval_batches, gcfg.batch, gcfg.seq_len,
            &mut d_tokens, &mut d_targets, &mut d_mask, &mut d_spk, &mut d_carriers, &mut d_q_proj, &mut d_k_proj,
            &mut d_final_act_pos, &mut d_final_act_neg, &mut d_ro_vec, &mut d_ro_act_pos, &mut d_ro_act_neg,
            &mut d_pred_tok, &mut d_accum_loss, &mut d_embed_q8, &mut gpu_blocks,
            &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_voc_pos, &mut d_voc_neg, &mut d_voc_scale, &mut d_voc_bias,
            None,
            if s3a_active || s3b_active { Some(&mut s3_state) } else { None },
            match (&p13_kernels, &mut s3_native_state) {
                (Some(pk), Some((tbl, blks, _))) => Some((pk, tbl, blks.as_mut_slice())),
                _ => None,
            },
            hopf_ev_init,
            s3c_ev_init,
            p13_kernels.as_ref(),
            Some((&mut d_final_act_i8, &mut d_ro_act_i8, &mut d_voc_i8)),
            match (&p13_kernels, &mut engram_state) {
                (Some(pk), Some(eng)) => Some((pk, eng)),
                _ => None,
            },
        )?;
        if rlvr_plan.is_some() {
            if !ev.nll.is_finite() {
                return Err("NaN/Inf in RLVR prose val before".into());
            }
            println!(
                "[RLVR-PROSE-VAL-BEFORE] NLL={:.4} | BPT={:.3} | Top1={:.2}% (n={:.0})",
                ev.nll, ev.bpt, ev.top1_tok_acc_pct, ev.count
            );
            rlvr_prose_val_before = Some(ev);
        }
        ev
    };
    // P0: held-out turn-aligned val set (same filter as training rows); None when turn_aligned is off.
    let val_turn_starts: Option<Vec<u32>> = if gcfg.turn_aligned {
        let all = find_turn_starts(val_mask, gcfg.seq_len);
        let kept = filter_starts_with_answer_room(val_mask, &all, gcfg.seq_len);
        println!(
            "[VALT] held-out turn starts: {} found, {} with >= {} answer targets in L={} (rows used: {})",
            all.len(), kept.len(), MIN_ANSWER_TARGETS, gcfg.seq_len, eval_batches * gcfg.batch
        );
        if kept.len() < eval_batches * gcfg.batch {
            return Err(format!("turn-aligned val: only {} usable held-out turn starts", kept.len()).into());
        }
        Some(kept)
    } else {
        None
    };
    let mut best_valt_nll = f64::INFINITY;
    if let Some(ref vs) = val_turn_starts {
        let (hopf_ev_vt, s3c_ev_vt) = if hopf2i_ham && !hopf_permuted && !moe_2i2i {
            let h_ev = match (&p13_kernels, &mut hopf_state) {
                (Some(pk), Some((_, ref mut h_blks, _))) => Some((pk, h_blks.as_mut_slice(), &mut b1_bufs, &mut fwd_i8)),
                _ => None,
            };
            (h_ev, None)
        } else if uor_addr || uor_addr4 || moe_2i2i {
            let s_ev = p13_kernels.as_ref().map(|pk| Stage3CEval {
                pk,
                uor4_blks: uor4_state.as_mut().map(|(_, ub4, _)| ub4.as_mut_slice()),
                uor_blks: uor_state.as_mut().map(|(_, ub, _)| ub.as_mut_slice()),
                hopf_blks: if moe_2i2i { hopf_state.as_mut().map(|(_, hb, _)| hb.as_mut_slice()) } else { None },
                moe_state: moe_state.as_mut().map(|(mt, mb, ms)| (mt, mb.as_mut_slice(), ms)),
                b1_b: &mut b1_bufs,
                fi8_b: &mut fwd_i8,
                moe_scales_q15: (init_cb_q15, init_cd_q15),
            });
            (None, s_ev)
        } else {
            (None, None)
        };
        let vt = run_eval_pass(
            &drv, &kernels, cfg, s_inter, ro_dim, val_tokens, val_mask, eval_batches, gcfg.batch, gcfg.seq_len,
            &mut d_tokens, &mut d_targets, &mut d_mask, &mut d_spk, &mut d_carriers, &mut d_q_proj, &mut d_k_proj,
            &mut d_final_act_pos, &mut d_final_act_neg, &mut d_ro_vec, &mut d_ro_act_pos, &mut d_ro_act_neg,
            &mut d_pred_tok, &mut d_accum_loss, &mut d_embed_q8, &mut gpu_blocks,
            &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_voc_pos, &mut d_voc_neg, &mut d_voc_scale, &mut d_voc_bias,
            Some(vs),
            if s3a_active || s3b_active { Some(&mut s3_state) } else { None },
            match (&p13_kernels, &mut s3_native_state) {
                (Some(pk), Some((tbl, blks, _))) => Some((pk, tbl, blks.as_mut_slice())),
                _ => None,
            },
            hopf_ev_vt,
            s3c_ev_vt,
            p13_kernels.as_ref(),
            Some((&mut d_final_act_i8, &mut d_ro_act_i8, &mut d_voc_i8)),
            match (&p13_kernels, &mut engram_state) {
                (Some(pk), Some(eng)) => Some((pk, eng)),
                _ => None,
            },
        )?;
        println!(
            "[VALT step=   0] turn-aligned NLL={:.4} | PPL={:.2} | Serve_Top1={:.2}% (n={})",
            vt.nll, vt.nll.exp(), vt.top1_tok_acc_pct, vt.count
        );
    }
    println!(
        "[VAL step=   0] NLL={:.4} (Uniform={:.3}) | BPT={:.3} | est_BPB={:.3} | Serve_Top1={:.2}%",
        val_init.nll,
        ngram_base.uniform_nll,
        val_init.bpt,
        val_init.bpt / avg_bytes_per_tok,
        val_init.top1_tok_acc_pct
    );
    if nb > 0 && !gcfg.smoke_test {
        let emb_host = drv.dtoh_copy(&d_embed_q8)?;
        let emb_rms = (emb_host.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / (emb_host.len().max(1) as f64))
            .sqrt();
        let car_host = drv.dtoh_copy(&d_carriers)?;
        let car_mean = car_host.iter().map(|&v| v as f64).sum::<f64>() / (car_host.len().max(1) as f64);
        let car_rms = (car_host.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / (car_host.len().max(1) as f64))
            .sqrt();
        println!(
            "[XRAY  step=   0] embed_rms={:.1} | carrier_rms={:.1} | carrier_mean={:+.1}",
            emb_rms, car_rms, car_mean
        );
    }
    if !gcfg.smoke_test && val_init.nll > ngram_base.uniform_nll + 3.0 {
        return Err(format!(
            "INIT OVERCONFIDENCE CHECK FAILED: step-0 val NLL {:.3} > Uniform {:.3} + 3.0!",
            val_init.nll, ngram_base.uniform_nll
        ).into());
    }

    let mut h_in = vec![0u16; n_tok];
    let mut h_tgt = vec![0u16; n_tok];
    let mut h_msk = vec![0u8; n_tok];
    let mut h_spk = vec![0u8; n_tok];

    let mut n_i32 = n_tok as i32;
    let mut b_i32 = gcfg.batch as i32;
    let mut t_i32 = gcfg.seq_len as i32;
    let mut d_i32 = d as i32;
    let mut nh_i32 = nh as i32;
    let mut qk_i32 = qk_dim as i32;
    let mut ne_i32 = ne as i32;
    let mut sinter_i32 = s_inter as i32;
    let mut inter_i32 = inter as i32;
    let mut ro_i32 = ro_dim as i32;
    let mut vocab_i32 = vocab as i32;
    let mut up_total_rows = (eff_ne * eff_inter) as i32;
    let mut down_total_rows = (eff_ne * d) as i32;
    let mut conv_len_i32 = (CONV_TAPS * d) as i32;
    let mut sh_out_len_i32 = d as i32;
    let mut sh_kq_len_i32 = (qk_dim * SPHERICAL_HARMONICS_L4) as i32;
    let mut emb_len_i32 = (vocab * d) as i32;
    let null_ptr: CUdeviceptr = 0;
    let mut ov_yes = 1i32;
    let mut ov_no = 0i32;

    let t_train_start = Instant::now();
    let mut last_log_time = Instant::now();
    let mut last_log_step = 0usize;
    let cursor_mod = train_tokens.len().saturating_sub(gcfg.seq_len + 2).max(1);
    let mut cursor = gcfg.start_cursor % cursor_mod;
    let mut first_train_nll = None;
    let mut last_train_nll = val_init.nll;
    let mut last_val = val_init;
    let mut best_val_nll = f64::INFINITY;
    let mut best_ckpt: Option<(usize, EvalMetrics, UorlV2Model)> = None;
    let warmup_steps = if gcfg.warmup_frac > 0.0 {
        (((gcfg.steps as f64) * (gcfg.warmup_frac as f64)).round() as usize).max(1)
    } else {
        (gcfg.steps / 20).clamp(5, 150)
    };
    let log_every = if gcfg.log_every > 0 {
        gcfg.log_every
    } else if gcfg.smoke_test {
        5
    } else {
        100
    };

    // P0 batching: global shuffle over turn starts.
    let mut turn_order: Vec<u32> = if gcfg.turn_aligned {
        let all = find_turn_starts(train_mask, gcfg.seq_len);
        report_turn_stats(train_mask, &all, gcfg.seq_len);
        let s = filter_starts_with_answer_room(train_mask, &all, gcfg.seq_len);
        println!(
            "[TURNS] kept {} of {} train turn starts ({:.1}%) with >= {} answer targets in L={}",
            s.len(), all.len(), 100.0 * s.len() as f64 / all.len().max(1) as f64, MIN_ANSWER_TARGETS, gcfg.seq_len
        );
        if s.len() < gcfg.batch {
            return Err(format!("turn-aligned batching: only {} turn starts found", s.len()).into());
        }
        s
    } else {
        Vec::new()
    };
    let mut turn_pos = turn_order.len(); // forces the first shuffle
    let mut turn_rng: u64 = 0x5EED_0000_0000_0001 ^ (gcfg.start_cursor as u64);

    // P0 router: per-block EMA of per-step expert load and a float bias (rounded to i16 for the GPU).
    let mut load_ema: Vec<Vec<f32>> = vec![vec![0.0f32; ne]; nb];
    let mut bias_f: Vec<Vec<f32>> = gpu_blocks
        .iter()
        .map(|gb| gb.router_bias_host.iter().map(|&b| b as f32).collect())
        .collect();
    let mut ent_sum = 0.0f64;
    let mut ent_min = f64::INFINITY;
    let mut ent_n = 0usize;
    println!(
        "[P1] carrier_exact_bwd={} | norm_true_scale={}",
        gcfg.carrier_exact_bwd, gcfg.norm_true_scale
    );
    println!("[D97] mid_norm_penalty lambda={} (one-sided, training-only; 0 = off)", gcfg.mid_norm_penalty);
    println!(
        "[GAIN] conv_gain_max={} (per-channel ||(1+wc0,wc1,wc2,wc3)||_1 bound, training-only; 0 = off) | w_sh_out_init_q10={} (0 = model default, commit bound {})",
        gcfg.conv_gain_max,
        gcfg.w_sh_out_init_q10,
        if gcfg.w_sh_out_init_q10 > 0 { 16384 } else { 2048 }
    );
    println!(
        "[P0] turn_aligned={} | clip_norm={} | warmup_steps={} ({}) | router_ema={} | log_every={}",
        gcfg.turn_aligned,
        gcfg.clip_norm,
        warmup_steps,
        if gcfg.warmup_frac > 0.0 { format!("{:.1}% of steps", gcfg.warmup_frac * 100.0) } else { "v19 rule".to_string() },
        gcfg.router_ema,
        log_every
    );

    let mut d_c_dcarrier = drv.alloc_zeros::<f32>(if surprise_compacted { n_tok * d } else { 1 })?;
    let mut surprise_sc = if surprise_compacted {
        let sc = SurpriseCompactScratch::alloc(
            &drv, n_tok, gcfg.batch, gcfg.seq_len, gcfg.surprise_bwd_win, gcfg.surprise_bwd_keep,
            vocab, ro_dim, d, s_inter, inter, nh, kernels.shm, gcfg.norm_true_scale, moe_2i2i,
        )?;
        let mode_str = if gcfg.surprise_bwd_random {
            "random-null"
        } else if gcfg.surprise_bwd_keep >= 1.0 {
            "off-compact"
        } else {
            "top-surprise"
        };
        println!(
            "[P2A] Surprise-gated sparse window backward ON | mode={} | keep={:.3} | win_len={} | n_win={}",
            mode_str, gcfg.surprise_bwd_keep, sc.win_len, sc.n_win
        );
        Some(sc)
    } else {
        None
    };
    let mut last_p2a_stats: Option<(usize, usize, usize, usize, f64, f64)> = None;

    if gcfg.mem_mode != 0 {
        log_wc_rms(&drv, &gpu_blocks, d, 0)?;
    }
    let rlvr_num_mb = rlvr_plan.as_ref().map_or(0usize, |rp| rp.num_mb);
    let mut rlvr_mb_cursor = 0usize;
    let total_loop_iters = if rlvr_plan.is_some() {
        rlvr_num_mb + gcfg.steps + rlvr_num_mb
    } else {
        gcfg.steps
    };
    let loop_start = if rlvr_plan.is_some() { 0usize } else { 1usize };
    let loop_end = if rlvr_plan.is_some() { total_loop_iters.saturating_sub(1) } else { gcfg.steps };
    for loop_iter in loop_start..=loop_end {
        let (is_rlvr_pre, is_rlvr_post, is_replay_step, step, rlvr_mb) = if rlvr_plan.is_some() {
            if loop_iter < rlvr_num_mb {
                (true, false, false, 0usize, loop_iter)
            } else if loop_iter < rlvr_num_mb + gcfg.steps {
                let st = loop_iter - rlvr_num_mb + 1;
                let replay_now = gcfg.rlvr_replay_data.is_some()
                    && gcfg.rlvr_replay_every > 0
                    && st % gcfg.rlvr_replay_every == 0;
                if replay_now {
                    (false, false, true, st, 0usize)
                } else {
                    let mb = rlvr_mb_cursor % rlvr_num_mb;
                    rlvr_mb_cursor += 1;
                    (false, false, false, st, mb)
                }
            } else {
                (false, true, false, gcfg.steps + 1, loop_iter - rlvr_num_mb - gcfg.steps)
            }
        } else {
            (false, false, false, loop_iter, 0usize)
        };
        if !is_rlvr_pre && !is_rlvr_post {
            GC_STEP.store(step, Ordering::Relaxed);
            if s3_grow_sched.is_enabled() {
                if let Some((ref mut tbl, _, _)) = s3_native_state {
                    let new_lmax = s3_grow_sched.active_l_max(step, gcfg.s3_bandlimit);
                    if new_lmax != tbl.l_max {
                        println!(
                            "[P2B-GROW step={:4}] S^3 L_max: {} -> {} (sobolev={})",
                            step, tbl.l_max, new_lmax, gcfg.s3_sobolev
                        );
                        tbl.l_max = new_lmax;
                    }
                }
            }
        }
        let (moe_cb_f32, moe_cd_f32, moe_cb_q15, moe_cd_q15) = active_moe_grow_sched.scales_for_step(step.max(1));
        last_moe_scales_q15 = (moe_cb_q15, moe_cd_q15);
        if !is_rlvr_pre && !is_rlvr_post && moe_2i2i && active_moe_grow_sched.delta_start > 0 {
            if step == active_moe_grow_sched.delta_start + 1 {
                println!(
                    "[P2B-SO2  step={:4}] 2I x 2I delta ramp start: base_only -> SO(2) (c_base={:.4}, c_delta={:.4}, q15=({},{}))",
                    step, moe_cb_f32, moe_cd_f32, moe_cb_q15, moe_cd_q15
                );
            } else if active_moe_grow_sched.delta_ramp > 0 && step == active_moe_grow_sched.delta_start + active_moe_grow_sched.delta_ramp {
                println!(
                    "[P2B-SO2  step={:4}] 2I x 2I delta ramp complete: unitary (c_base={:.4}, c_delta={:.4}, q15=({},{}))",
                    step, moe_cb_f32, moe_cd_f32, moe_cb_q15, moe_cd_q15
                );
            }
        }
        let diag_now = !is_rlvr_pre && !is_rlvr_post && gcfg.diag_every > 0 && step % gcfg.diag_every == 0;
        if diag_now {
            for rs in d_router_stats.iter_mut() {
                drv.zero_buf(rs)?;
            }
            drv.zero_buf(&mut d_clamp_stats)?;
            drv.zero_buf(&mut d_fuse_cnt)?;
            drv.zero_buf(&mut d_dhmem_gt4)?;
            drv.zero_buf(&mut d_p2_mix)?;
            drv.zero_buf(&mut d_p2_exp)?;
        }
        let record_rms = !is_rlvr_pre && !is_rlvr_post && (gcfg.norm_true_scale || diag_now);
        if let (false, Some(ref rp)) = (is_replay_step, &rlvr_plan) {
            h_in.copy_from_slice(&rp.mb_in[rlvr_mb]);
            h_tgt.copy_from_slice(&rp.mb_tgt[rlvr_mb]);
            h_msk.copy_from_slice(&rp.mb_msk[rlvr_mb]);
            h_spk.copy_from_slice(&rp.mb_spk[rlvr_mb]);
            if let Some((ref mut d_adv, _, _, _, _)) = rlvr_gpu {
                drv.htod_copy_into(&rp.mb_adv[rlvr_mb], d_adv)?;
            }
        } else if gcfg.turn_aligned {
            fill_batch_turn_aligned(
                train_tokens, train_mask, &mut turn_order, &mut turn_pos, &mut turn_rng,
                gcfg.batch, gcfg.seq_len, &mut h_in, &mut h_tgt, &mut h_msk, &mut h_spk,
            );
        } else {
            let is_contig_uord = uord_reader
                .as_ref()
                .map(|r| (r.manifest.flags & 1) != 0)
                .unwrap_or(false);
            if is_contig_uord {
                let lim = train_tokens.len().saturating_sub(n_tok + 1);
                if cursor > lim {
                    cursor = 0;
                    if let Some(ref mut rdr) = uord_reader {
                        rdr.rewind();
                    }
                }
                fill_batch_contiguous(
                    train_tokens, train_mask, cursor, gcfg.batch, gcfg.seq_len,
                    &mut h_in, &mut h_tgt, &mut h_msk, &mut h_spk,
                );
                cursor += n_tok;
            } else {
                fill_batch_from_slice(
                    train_tokens, train_mask, cursor, gcfg.batch, gcfg.seq_len,
                    &mut h_in, &mut h_tgt, &mut h_msk, &mut h_spk,
                );
                let wrap_len = train_tokens.len().saturating_sub(gcfg.seq_len + 2).max(1);
                if let Some(ut) = uord_reader.as_ref().map(|r| r.manifest.total_tokens as usize) {
                    if ut >= n_tok && ut % n_tok == 0 {
                        let uord_base = gcfg.start_cursor % wrap_len;
                        let rel = (cursor + wrap_len - uord_base) % wrap_len;
                        cursor = (uord_base + ((rel + n_tok) % ut)) % wrap_len;
                    } else {
                        cursor = (cursor + n_tok) % wrap_len;
                    }
                } else {
                    cursor = (cursor + n_tok) % wrap_len;
                }
            }
        }
        let active_tokens = h_msk.iter().filter(|&&m| m != 0).count().max(1);

        drv.htod_copy_into(&h_in, &mut d_tokens)?;
        drv.htod_copy_into(&h_tgt, &mut d_targets)?;
        drv.htod_copy_into(&h_msk, &mut d_mask)?;
        drv.htod_copy_into(&h_spk, &mut d_spk)?;
        if let Some(ref mut rdr) = uord_reader {
            rdr.next_batch(&h_in, &mut h_cand_ids, &mut h_cand_q88)?;
            drv.htod_copy_into(&h_cand_ids, &mut d_cand_ids)?;
            drv.htod_copy_into(&h_cand_q88, &mut d_cand_q88)?;
        }
        drv.zero_buf(&mut d_accum_loss)?;
        drv.zero_buf(&mut d_grad_embed)?;
        if s3a_active && !gcfg.stage3a_random {
            drv.zero_buf(&mut s3_state.grad_w_s3a)?;
        }
        if s3b_active {
            drv.zero_buf(&mut s3_state.grad_w_up_inj)?;
            if let Some(ref mut cl06) = s3_state.cl06 {
                drv.zero_buf(&mut cl06.grad_w_frame)?;
            }
        }
        if let Some(ref mut eng) = engram_state {
            for s in &mut eng.sites {
                s.zero_grads(&drv)?;
            }
        }

        // --- FORWARD PASS ---
        let mut emb_params = [
            d_tokens.as_param(),
            d_embed_q8.as_param(),
            d_carriers.as_param(),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut vocab_i32),
        ];
        unsafe {
            drv.launch(kernels.embed_fwd, (n_tok as u32, 1, 1), (d.min(256) as u32, 1, 1), 0, &mut emb_params)?;
        }

        for (fbi, gb) in gpu_blocks.iter_mut().enumerate() {
            drv.zero_buf(&mut gb.expert_hits)?;
            if let Some((_, ref mut m_blks, _)) = moe_state {
                drv.zero_buf(&mut m_blks[fbi].counts_1)?;
                drv.zero_buf(&mut m_blks[fbi].counts_2)?;
            }
            if s3a_active && fbi == s3_state.s3a_split {
                let mut cnt_i64 = (n_tok * d) as i64;
                let mut cp_params = [d_carriers.as_param(), s3_state.s3a_pre_car.as_param(), arg_ptr(&mut cnt_i64)];
                unsafe {
                    drv.launch(kernels.s3a_copy_i32, (((n_tok * d).div_ceil(256)) as u32, 1, 1), (256, 1, 1), 0, &mut cp_params)?;
                }
                let seed: u64 = 0x5343_A000_1000_0000u64 ^ (step as u64);
                let mut seed_lo = (seed & 0xFFFF_FFFF) as u32;
                let mut seed_hi = (seed >> 32) as u32;
                let mut rand_i = if s3_state.s3a_random { 1i32 } else { 0i32 };
                let mut bps_i = s3_state.s3a_target_bps;
                let mut b_q8 = s3_state.b_s3a_q8;
                let mut gs_params = [
                    d_carriers.as_param(),
                    s3_state.w_s3a.as_param(),
                    arg_ptr(&mut b_q8),
                    s3_state.s3a_z.as_param(),
                    s3_state.s3a_act.as_param(),
                    s3_state.s3a_gq8.as_param(),
                    s3_state.s3a_rms.as_param(),
                    s3_state.s3a_hnorm.as_param(),
                    arg_ptr(&mut n_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut rand_i),
                    arg_ptr(&mut seed_lo),
                    arg_ptr(&mut seed_hi),
                    arg_ptr(&mut bps_i),
                ];
                unsafe {
                    drv.launch(kernels.s3a_gate_score, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut gs_params)?;
                }
                let mut ci_params = [
                    s3_state.s3a_act.as_param(),
                    s3_state.s3a_idx.as_param(),
                    s3_state.s3a_counts.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_i32),
                ];
                unsafe {
                    drv.launch(kernels.s3a_compact_index, (gcfg.batch as u32, 1, 1), (32, 1, 1), 0, &mut ci_params)?;
                }
                drv.synchronize()?;
                let counts = drv.dtoh_copy(&s3_state.s3a_counts)?;
                s3_state.s3a_total_active = counts.iter().take(gcfg.batch).map(|&c| c.max(0) as usize).sum();
                s3_state.s3a_k_max = counts.iter().take(gcfg.batch).map(|&c| c.max(0) as usize).max().unwrap_or(0);
                for bi_k in s3_state.s3a_split..nb {
                    block_t_len[bi_k] = s3_state.s3a_k_max;
                    block_n_tok[bi_k] = gcfg.batch * s3_state.s3a_k_max;
                }
                if s3_state.s3a_k_max > 0 {
                    let mut kmax_i = s3_state.s3a_k_max as i32;
                    let mut g_params = [
                        s3_state.s3a_pre_car.as_param(),
                        s3_state.s3a_sub_car.as_param(),
                        s3_state.s3a_idx.as_param(),
                        s3_state.s3a_counts.as_param(),
                        arg_ptr(&mut b_i32),
                        arg_ptr(&mut t_i32),
                        arg_ptr(&mut kmax_i),
                        arg_ptr(&mut d_i32),
                    ];
                    unsafe {
                        drv.launch(kernels.s3a_gather, ((gcfg.batch * s3_state.s3a_k_max) as u32, 1, 1), (256, 1, 1), 0, &mut g_params)?;
                    }
                }
            }
            if s3b_active && fbi == s3_state.s3b_n_low {
                let mut st_i = s3_state.s3b_stride as i32;
                let mut pool_params = [
                    d_carriers.as_param(),
                    s3_state.s3b_lower_car.as_param(),
                    s3_state.s3b_up_car.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut st_i),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(kernels.s3b_chunk_pool_fwd, ((gcfg.batch * s3_state.t_up) as u32, 1, 1), (256, 1, 1), 0, &mut pool_params)?;
                    if let Some(ref mut cl06) = s3_state.cl06 {
                        cl06.launch_select_apply_fwd(&drv, &kernels, &mut s3_state.s3b_up_car, gcfg.batch * s3_state.t_up, d)?;
                    }
                }
            }
            if s3a_active && fbi >= s3_state.s3a_split && s3_state.s3a_k_max == 0 {
                continue;
            }
            let t_blk = block_t_len[fbi];
            let n_blk = block_n_tok[fbi];
            let mut t_blk_i32 = t_blk as i32;
            let mut n_blk_i32 = n_blk as i32;
            let cur_car: &mut DeviceBuf<'_, i32> = if s3a_active && fbi >= s3_state.s3a_split {
                &mut s3_state.s3a_sub_car
            } else if s3b_active && fbi >= s3_state.s3b_n_low && fbi < s3_state.s3b_n_low + s3_state.s3b_n_up {
                &mut s3_state.s3b_up_car
            } else {
                &mut d_carriers
            };

            let mut pre_pack_params = [
                cur_car.as_param(),
                gb.saved_pre_act_pos.as_param(),
                gb.saved_pre_act_neg.as_param(),
                gb.saved_pre_act_i8.as_param(),
                gb.saved_normed.as_param(),
                arg_ptr(&mut ov_no),
                arg_ptr(&mut n_blk_i32),
                arg_ptr(&mut d_i32),
            ];
            if record_rms {
                // P1: RMS of the pre-block norm input (the residual carrier), before hopf overwrites it.
                let mut rr_params = [cur_car.as_param(), d_rms_pre[fbi].as_param(), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32)];
                unsafe {
                    drv.launch(kernels.row_rms, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut rr_params)?;
                }
            }
            unsafe {
                drv.launch(kernels.pack_rms_int4, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut pre_pack_params)?;
            }

            if let Some(pk) = p13_kernels.as_ref().filter(|_| gcfg.tc_trunk && d >= 128 && d % 64 == 0) {
                let mut pq = [
                    gb.saved_pre_act_pos.as_param(), gb.saved_pre_act_neg.as_param(),
                    gb.wq_pos.as_param(), gb.wq_neg.as_param(), gb.wq_scale.as_param(),
                    d_q_proj.as_param(), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut qk_i32),
                ];
                let mut pk_p = [
                    gb.saved_pre_act_pos.as_param(), gb.saved_pre_act_neg.as_param(),
                    gb.wk_pos.as_param(), gb.wk_neg.as_param(), gb.wk_scale.as_param(),
                    d_k_proj.as_param(), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut qk_i32),
                ];
                let mut pv = [
                    gb.saved_pre_act_pos.as_param(), gb.saved_pre_act_neg.as_param(),
                    gb.wv_pos.as_param(), gb.wv_neg.as_param(), gb.wv_scale.as_param(),
                    gb.saved_v_proj.as_param(), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(pk.bmma_int4_proj_fwd, ((qk_i32 as usize).div_ceil(32) as u32, n_blk.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pq)?;
                    drv.launch(pk.bmma_int4_proj_fwd, ((qk_i32 as usize).div_ceil(32) as u32, n_blk.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pk_p)?;
                    drv.launch(pk.bmma_int4_proj_fwd, (d.div_ceil(32) as u32, n_blk.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pv)?;
                }
            } else {
                let mut qk_params = [
                    gb.saved_pre_act_pos.as_param(),
                    gb.saved_pre_act_neg.as_param(),
                    gb.wq_pos.as_param(),
                    gb.wq_neg.as_param(),
                    gb.wq_scale.as_param(),
                    gb.wk_pos.as_param(),
                    gb.wk_neg.as_param(),
                    gb.wk_scale.as_param(),
                    d_q_proj.as_param(),
                    d_k_proj.as_param(),
                    arg_ptr(&mut n_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut qk_i32),
                ];
                unsafe {
                    drv.launch(kernels.qk_proj_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut qk_params)?;
                }

                let mut v_params = [
                    gb.saved_pre_act_pos.as_param(),
                    gb.saved_pre_act_neg.as_param(),
                    gb.wv_pos.as_param(),
                    gb.wv_neg.as_param(),
                    gb.wv_scale.as_param(),
                    gb.saved_v_proj.as_param(),
                    arg_ptr(&mut n_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(kernels.ro_proj_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut v_params)?;
                }
            }

            let fwd_cmp = gcfg.grad_compare && step <= gcfg.grad_compare_steps;
            if b3_m10 {
                if fwd_cmp {
                    drv.htod_copy_into(&drv.dtoh_copy(cur_car)?, &mut gc_b3_car)?;
                    let mut old_hopf_params = [
                        gb.saved_normed.as_param(),
                        gc_b3_car.as_param(),
                        d_q_proj.as_param(),
                        d_k_proj.as_param(),
                        gb.saved_v_proj.as_param(),
                        gb.w_conv.as_param(),
                        gb.w_rotor.as_param(),
                        gb.w_sh_k.as_param(),
                        gb.w_sh_q.as_param(),
                        gb.w_sh_out.as_param(),
                        gc_b3_kq_sh.as_param(),
                        gb.saved_sh_basis.as_param(),
                        gc_b3_hmem_old.as_param(),
                        arg_ptr(&mut b_i32),
                        arg_ptr(&mut t_blk_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut nh_i32),
                    ];
                    unsafe {
                        launch_mixer_fwd(&drv, &kernels, &mut old_hopf_params, gc_b3_kq_r.as_param(), gcfg.batch, d, nh)?;
                    }
                }
                let mut pkq_params = [
                    d_q_proj.as_param(),
                    d_k_proj.as_param(),
                    gb.w_sh_q.as_param(),
                    gb.saved_kq_sh.as_param(),
                    gb.saved_kq_r.as_param(),
                    gb.saved_beta_q8.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_blk_i32),
                    arg_ptr(&mut nh_i32),
                ];
                let pkq_grid = ((n_blk * nh).div_ceil(8) as u32, 1, 1);
                unsafe {
                    drv.launch(kernels.hopf_m10_prep_kq, pkq_grid, (128, 1, 1), 0, &mut pkq_params)?;
                }
                let mut fwd_scan_params = [
                    gb.saved_normed.as_param(),
                    cur_car.as_param(),
                    gb.saved_v_proj.as_param(),
                    gb.w_conv.as_param(),
                    gb.w_sh_out.as_param(),
                    gb.saved_kq_sh.as_param(),
                    gb.saved_beta_q8.as_param(),
                    gb.saved_hmem_q18.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut nh_i32),
                ];
                unsafe {
                    drv.launch(
                        kernels.hopf_m10_fwd_scan,
                        (gcfg.batch as u32, nh as u32, warps_per_head as u32),
                        (32, 1, 1),
                        0,
                        &mut fwd_scan_params,
                    )?;
                }
                if fwd_cmp {
                    let mut tr_params = [
                        gb.saved_hmem_q18.as_param(),
                        gc_b3_hmem_strided.as_param(),
                        arg_ptr(&mut b_i32),
                        arg_ptr(&mut t_blk_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut nh_i32),
                    ];
                    unsafe {
                        drv.launch(
                            kernels.b3_hmem_coalesced_to_strided,
                            ((n_blk * d * shm).div_ceil(256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &mut tr_params,
                        )?;
                    }
                    b3_compare_bits_i32(&drv, "fwd_carriers", fbi, cur_car, &gc_b3_car)?;
                    b3_compare_bits_i16(&drv, "fwd_kq_sh", fbi, &gb.saved_kq_sh, &gc_b3_kq_sh)?;
                    b3_compare_bits_f32(&drv, "fwd_kq_r", fbi, &gb.saved_kq_r, &gc_b3_kq_r, n_blk * nh * 2)?;
                    b3_compare_bits_i32(&drv, "fwd_hmem", fbi, &gc_b3_hmem_strided, &gc_b3_hmem_old)?;
                }
            } else {
                let mut hopf_params = [
                    gb.saved_normed.as_param(),
                    cur_car.as_param(),
                    d_q_proj.as_param(),
                    d_k_proj.as_param(),
                    gb.saved_v_proj.as_param(),
                    gb.w_conv.as_param(),
                    gb.w_rotor.as_param(),
                    gb.w_sh_k.as_param(),
                    gb.w_sh_q.as_param(),
                    gb.w_sh_out.as_param(),
                    gb.saved_kq_sh.as_param(),
                    gb.saved_sh_basis.as_param(),
                    if kernels.mem_mode >= 5 { gb.saved_hmem_q18.as_param() } else { gb.saved_hmem.as_param() },
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut nh_i32),
                ];
                unsafe {
                    launch_mixer_fwd(&drv, &kernels, &mut hopf_params, gb.saved_kq_r.as_param(), gcfg.batch, d, nh)?;
                }
            }
            if let (Some(pk), Some((ref mut tbl, ref mut s3_blks, _))) = (&p13_kernels, &mut s3_native_state) {
                if tbl.s3_primary {
                    let mut q_cnt = (n_blk * qk_dim) as i64;
                    let mut cp_params = [d_q_proj.as_param(), s3_blks[fbi].saved_q_proj.as_param(), arg_ptr(&mut q_cnt)];
                    unsafe {
                        drv.launch(kernels.s3a_copy_i32, ((n_blk * qk_dim).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut cp_params)?;
                        let blk_car_ptr = cur_car.as_param();
                        launch_s3_primary_fwd(
                            &drv, pk, tbl, &mut s3_blks[fbi],
                            gb.saved_normed.as_param(), d_q_proj.as_param(), gb.saved_v_proj.as_param(), blk_car_ptr,
                            gcfg.batch, t_blk, d, qk_dim, nh, true,
                        )?;
                    }
                } else {
                    let mut k_cnt = (n_blk * qk_dim) as i64;
                    let mut cp_params = [d_k_proj.as_param(), s3_blks[fbi].saved_k_proj.as_param(), arg_ptr(&mut k_cnt)];
                    unsafe {
                        drv.launch(kernels.s3a_copy_i32, ((n_blk * qk_dim).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut cp_params)?;
                        let blk_car_ptr = cur_car.as_param();
                        launch_s3_native_fwd(
                            &drv, pk, tbl, &mut s3_blks[fbi],
                            gb.saved_normed.as_param(), d_k_proj.as_param(), gb.saved_v_proj.as_param(), blk_car_ptr,
                            gcfg.batch, t_blk, d, nh, true,
                        )?;
                    }
                }
            }
            if diag_now {
                // P1 diag (read-only): forward clamp saturation of this block's temporal mixer.
                let mut slot_i = fbi as i32;
                let mut read_mode_i: i32 = if b3_m10 {
                    4
                } else {
                    match kernels.mem_mode {
                        0 => 0,
                        5 => 2,
                        6..=10 => 3,
                        _ => 1,
                    }
                };
                let mut cs_params = [
                    gb.saved_normed.as_param(),
                    gb.saved_v_proj.as_param(),
                    gb.saved_kq_sh.as_param(),
                    if kernels.mem_mode >= 5 { gb.saved_hmem_q18.as_param() } else { gb.saved_hmem.as_param() },
                    gb.w_conv.as_param(),
                    gb.w_sh_out.as_param(),
                    d_clamp_stats.as_param(),
                    arg_ptr(&mut slot_i),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut nh_i32),
                    arg_ptr(&mut read_mode_i),
                ];
                unsafe {
                    drv.launch(kernels.hopf_clamp_stats, (gcfg.batch as u32, 1, 1), (d as u32, 1, 1), 0, &mut cs_params)?;
                }
                // P2 diag (read-only): exact split of x_norm + conv_out + mix_out, checked against the carrier.
                let mut p2m_params = [
                    cur_car.as_param(),
                    gb.saved_normed.as_param(),
                    gb.saved_kq_sh.as_param(),
                    if kernels.mem_mode >= 5 { gb.saved_hmem_q18.as_param() } else { gb.saved_hmem.as_param() },
                    gb.w_conv.as_param(),
                    gb.w_sh_out.as_param(),
                    d_p2_mix.as_param(),
                    arg_ptr(&mut slot_i),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut nh_i32),
                    arg_ptr(&mut read_mode_i),
                ];
                unsafe {
                    drv.launch(kernels.p2_mix_diag, (gcfg.batch as u32, 1, 1), (d as u32, 1, 1), 0, &mut p2m_params)?;
                }
            }

            let mut pack_params = [
                cur_car.as_param(),
                gb.saved_act_pos.as_param(),
                gb.saved_act_neg.as_param(),
                gb.saved_act_i8.as_param(),
                gb.saved_exp_normed.as_param(),
                arg_ptr(&mut ov_yes),
                arg_ptr(&mut n_blk_i32),
                arg_ptr(&mut d_i32),
            ];
            if record_rms {
                // P1: RMS of the mid-block norm input (x_norm + conv + mix) before the pack overwrites it.
                let mut rr_params = [cur_car.as_param(), d_rms_mid[fbi].as_param(), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32)];
                unsafe {
                    drv.launch(kernels.row_rms, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut rr_params)?;
                }
            }
            unsafe {
                drv.launch(kernels.pack_rms_int4, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut pack_params)?;
            }

            if !moe_2i2i {
                let mut router_params = [
                    gb.saved_act_pos.as_param(),
                    gb.saved_act_neg.as_param(),
                    gb.wgate_pos.as_param(),
                    gb.wgate_neg.as_param(),
                    gb.wgate_scale.as_param(),
                    gb.router_bias.as_param(),
                    gb.expert_ids.as_param(),
                    gb.expert_w_q15.as_param(),
                    gb.expert_hits.as_param(),
                    arg_ptr(&mut n_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut ne_i32),
                ];
                unsafe {
                    drv.launch(kernels.h4_router_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut router_params)?;
                }
                if diag_now {
                    // Read-only: same scores as the router, reduced into per-block stats.
                    let mut rs_params = [
                        gb.saved_act_pos.as_param(),
                        gb.saved_act_neg.as_param(),
                        gb.wgate_pos.as_param(),
                        gb.wgate_neg.as_param(),
                        gb.wgate_scale.as_param(),
                        gb.router_bias.as_param(),
                        arg_ptr(&mut n_blk_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut ne_i32),
                        d_router_stats[fbi].as_param(),
                    ];
                    unsafe {
                        drv.launch(kernels.router_stats, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut rs_params)?;
                    }
                }
            }

            let mut exp_params = [
                gb.saved_act_pos.as_param(),
                gb.saved_act_neg.as_param(),
                gb.expert_ids.as_param(),
                gb.expert_w_q15.as_param(),
                gb.shared_up_pos.as_param(),
                gb.shared_up_neg.as_param(),
                gb.shared_up_scale.as_param(),
                gb.shared_dn_pos.as_param(),
                gb.shared_dn_neg.as_param(),
                gb.shared_dn_scale.as_param(),
                gb.up_pos.as_param(),
                gb.up_neg.as_param(),
                gb.up_scale.as_param(),
                gb.down_pos.as_param(),
                gb.down_neg.as_param(),
                gb.down_scale.as_param(),
                cur_car.as_param(),
                gb.saved_shared_hidden.as_param(),
                gb.saved_hidden.as_param(),
                arg_ptr(&mut n_blk_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut sinter_i32),
                arg_ptr(&mut inter_i32),
            ];
            if kernels.code != 0 {
                let mut p2 = exp_params.to_vec();
                p2.push(gb.up_deq.as_param());
                p2.push(gb.down_deq.as_param());
                if kernels.code == 3 {
                    let fwd_cmp = gcfg.grad_compare && step <= gcfg.grad_compare_steps;
                    // --grad-compare: the old kernel on copies of the three buffers it writes, compared after the new path.
                    let old = if fwd_cmp {
                        drv.synchronize()?;
                        let c_car = drv.htod_copy(&drv.dtoh_copy(cur_car)?)?;
                        let c_sh = drv.htod_copy(&drv.dtoh_copy(&gb.saved_shared_hidden)?)?;
                        let c_hid = drv.htod_copy(&drv.dtoh_copy(&gb.saved_hidden)?)?;
                        let mut po = p2.clone();
                        let (mut a, mut b, mut c) = (c_car, c_sh, c_hid);
                        po[16] = a.as_param();
                        po[17] = b.as_param();
                        po[18] = c.as_param();
                        unsafe {
                            drv.launch(kernels.experts_fwd_e8v10, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                        }
                        Some((a, b, c))
                    } else {
                        None
                    };
                    unsafe {
                        launch_expert_fwd_i8(
                            &drv, &kernels, &p2, gb.saved_act_i8.as_param(), gb.up_g.as_param(), gb.down_g.as_param(),
                            &mut b1_bufs, &mut fwd_i8, n_blk, d, inter, ne,
                        )?;
                    }
                    if let Some((a, b, c)) = old {
                        b2_compare_bits_i32(&drv, "expert_fwd_carriers", fbi, cur_car, &a)?;
                        b2_compare_bits_i32(&drv, "expert_fwd_shared_hidden", fbi, &gb.saved_shared_hidden, &b)?;
                        b2_compare_bits_i32(&drv, "expert_fwd_hidden", fbi, &gb.saved_hidden, &c)?;
                    }
                } else if moe_2i2i {
                    if let (Some(pk), Some((m_tbl, ref mut m_blks, ref mut ms))) = (&p13_kernels, &mut moe_state) {
                        let car_ptr = cur_car.as_param();
                        let uor4_b = uor4_state.as_mut().map(|(_, ub4, _)| &mut ub4[fbi]);
                        let uor_b = uor_state.as_mut().map(|(_, ub, _)| &mut ub[fbi]);
                        let hopf_b = hopf_state.as_mut().map(|(_, hb, _)| &mut hb[fbi]);
                        unsafe {
                            launch_moe_2i2i_fwd(
                                &drv, &kernels, pk, m_tbl, &mut m_blks[fbi], ms, gb, uor4_b, uor_b, hopf_b,
                                &mut b1_bufs, &mut fwd_i8, car_ptr, n_blk, d, s_inter, true,
                                moe_cb_q15, moe_cd_q15,
                            )?;
                        }
                    }
                } else if kernels.code == 7 {
                    if let (Some(pk), Some((_, ref mut u4_blks, _))) = (&p13_kernels, &mut uor4_state) {
                        unsafe {
                            launch_uor_addr4_fwd_i8(
                                &drv, &kernels, pk, &p2, gb.saved_act_i8.as_param(), &mut u4_blks[fbi],
                                &mut b1_bufs, &mut fwd_i8, n_blk, d, inter, ne,
                            )?;
                        }
                    }
                } else if kernels.code == 6 {
                    if let (Some(pk), Some((_, ref mut u_blks, _))) = (&p13_kernels, &mut uor_state) {
                        unsafe {
                            launch_uor_addr_fwd_i8(
                                &drv, &kernels, pk, &p2, gb.saved_act_i8.as_param(), &mut u_blks[fbi],
                                &mut b1_bufs, &mut fwd_i8, n_blk, d, inter, ne,
                            )?;
                        }
                    }
                } else if kernels.code >= 4 && !hopf_permuted {
                    if let (Some(pk), Some((_, ref mut h_blks, _))) = (&p13_kernels, &mut hopf_state) {
                        unsafe {
                            launch_hopf2i_ham_fwd_i8(
                                &drv, &kernels, pk, &p2, gb.saved_act_i8.as_param(), &mut h_blks[fbi],
                                &mut b1_bufs, &mut fwd_i8, n_blk, d, inter, ne,
                            )?;
                        }
                    }
                } else {
                    unsafe {
                        drv.launch(kernels.experts_fwd_deq, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut p2)?;
                    }
                }
            } else {
                unsafe {
                    drv.launch(kernels.experts_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut exp_params)?;
                }
            }
            if diag_now {
                // P2 diag (read-only): expert output (carrier - mid-norm output) against the mid-norm output.
                let mut slot_i = fbi as i32;
                let mut p2e_params = [
                    cur_car.as_param(),
                    gb.saved_exp_normed.as_param(),
                    d_p2_exp.as_param(),
                    arg_ptr(&mut slot_i),
                    arg_ptr(&mut n_blk_i32),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(kernels.p2_expert_diag, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut p2e_params)?;
                }
            }

            let eng_block_ok = !(s3b_active
                && fbi >= s3_state.s3b_n_low
                && fbi < s3_state.s3b_n_low + s3_state.s3b_n_up)
                && !(s3a_active && fbi >= s3_state.s3a_split);
            if eng_block_ok {
                if let (Some(pk), Some(ref mut eng)) = (&p13_kernels, &mut engram_state) {
                    let ns = if eng.null_perm { engram_null_salt(step, fbi) } else { 0 };
                    unsafe {
                        launch_engram_fwd_after_block(
                            &drv, &kernels, pk, eng, fbi, &mut d_tokens, cur_car, gcfg.seq_len, n_tok, d, vocab, ns, true,
                        )?;
                    }
                }
            }
            if s3b_active && fbi + 1 == s3_state.s3b_n_low + s3_state.s3b_n_up {
                if let Some(ref mut cl06) = s3_state.cl06 {
                    unsafe {
                        cl06.launch_apply_inv(&drv, &kernels, &mut s3_state.s3b_up_car, gcfg.batch * s3_state.t_up, d)?;
                    }
                }
                let mut st_i = s3_state.s3b_stride as i32;
                let mut inj_params = [
                    s3_state.s3b_lower_car.as_param(),
                    s3_state.s3b_up_car.as_param(),
                    s3_state.w_up_inj.as_param(),
                    d_carriers.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut st_i),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(kernels.s3b_chunk_inject_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut inj_params)?;
                }
            }
        }
        if s3a_active && nb > s3_state.s3a_split {
            let mut cnt_i64 = (n_tok * d) as i64;
            let mut cp_params = [s3_state.s3a_pre_car.as_param(), d_carriers.as_param(), arg_ptr(&mut cnt_i64)];
            unsafe {
                drv.launch(kernels.s3a_copy_i32, (((n_tok * d).div_ceil(256)) as u32, 1, 1), (256, 1, 1), 0, &mut cp_params)?;
            }
            if s3_state.s3a_k_max > 0 {
                let mut kmax_i = s3_state.s3a_k_max as i32;
                let mut sb_params = [
                    s3_state.s3a_pre_car.as_param(),
                    s3_state.s3a_sub_car.as_param(),
                    d_carriers.as_param(),
                    s3_state.s3a_idx.as_param(),
                    s3_state.s3a_counts.as_param(),
                    s3_state.s3a_gq8.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut kmax_i),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(kernels.s3a_scatter_blend_fwd, ((gcfg.batch * s3_state.s3a_k_max) as u32, 1, 1), (256, 1, 1), 0, &mut sb_params)?;
                }
            }
        }

        // --- FINAL PACK + RO_PROJ + EXACT FULL-4096 READOUT ---
        let mut fpack_params = [
            d_carriers.as_param(),
            d_final_act_pos.as_param(),
            d_final_act_neg.as_param(),
            d_final_act_i8.as_param(),
            null_param(&null_ptr),
            arg_ptr(&mut ov_no),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(kernels.pack_rms_int4, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut fpack_params)?;
        }

        let (trn_rap, trn_ran, trn_ri8) = if direct_readout {
            (d_final_act_pos.as_param(), d_final_act_neg.as_param(), d_final_act_i8.as_param())
        } else {
            let mut rop_params = [
                d_final_act_pos.as_param(),
                d_final_act_neg.as_param(),
                d_ro_pos.as_param(),
                d_ro_neg.as_param(),
                d_ro_scale.as_param(),
                d_ro_vec.as_param(),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut ro_i32),
            ];
            unsafe {
                if let Some(pk) = p13_kernels.as_ref().filter(|_| gcfg.tc_trunk && d >= 128 && d % 64 == 0) {
                    drv.launch(pk.bmma_int4_proj_fwd, (ro_dim.div_ceil(32) as u32, n_tok.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut rop_params)?;
                } else {
                    drv.launch(kernels.ro_proj_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rop_params)?;
                }
            }

            let mut rpack_params = [
                d_ro_vec.as_param(),
                d_ro_act_pos.as_param(),
                d_ro_act_neg.as_param(),
                d_ro_act_i8.as_param(),
                null_param(&null_ptr),
                arg_ptr(&mut ov_no),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut ro_i32),
            ];
            unsafe {
                drv.launch(kernels.pack_rms_int4, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rpack_params)?;
            }
            (d_ro_act_pos.as_param(), d_ro_act_neg.as_param(), d_ro_act_i8.as_param())
        };
        let trn_dro_param = if direct_readout && !surprise_compacted {
            d_dcarrier.as_param()
        } else {
            d_ro_dact.as_param()
        };

        if let (false, Some(ref rp), Some((ref mut d_adv, ref mut d_rlvr_ce, ref mut d_rlvr_loss, ref mut d_ref_mb, ref mut ref_mbs_host))) = (is_replay_step, &rlvr_plan, &mut rlvr_gpu) {
            let pk = p13_kernels.as_ref().ok_or("RLVR readout requires P13Kernels")?;
            let mut kl_f = gcfg.rlvr_kl_beta;
            if is_rlvr_pre && gcfg.rlvr_kl_beta > 0.0 {
                let mut save_yes = 1i32;
                let mut rp_save = [
                    trn_rap, trn_ran, d_targets.as_param(), d_mask.as_param(),
                    d_adv.as_param(), d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                    null_param(&null_ptr), d_ref_mb.as_param(), null_param(&null_ptr),
                    null_param(&null_ptr), null_param(&null_ptr),
                    arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                    arg_ptr(&mut kl_f), arg_ptr(&mut save_yes),
                ];
                unsafe {
                    drv.launch(pk.rlvr_adv_readout_bwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp_save)?;
                }
                drv.synchronize()?;
                ref_mbs_host[rlvr_mb] = drv.dtoh_copy(d_ref_mb)?;
            } else if !is_rlvr_pre && gcfg.rlvr_kl_beta > 0.0 {
                drv.htod_copy_into(&ref_mbs_host[rlvr_mb], d_ref_mb)?;
            }
            let mut save_no = 0i32;
            let mut rp_bwd = [
                trn_rap, trn_ran, d_targets.as_param(), d_mask.as_param(),
                d_adv.as_param(), d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                if gcfg.rlvr_kl_beta > 0.0 { d_ref_mb.as_param() } else { null_param(&null_ptr) },
                d_logits.as_param(), trn_dro_param, d_rlvr_ce.as_param(), d_rlvr_loss.as_param(),
                arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                arg_ptr(&mut kl_f), arg_ptr(&mut save_no),
            ];
            unsafe {
                drv.launch(pk.rlvr_adv_readout_bwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp_bwd)?;
            }
            if is_rlvr_pre || is_rlvr_post {
                drv.synchronize()?;
                let ce_h = drv.dtoh_copy(d_rlvr_ce)?;
                let rl_h = drv.dtoh_copy(d_rlvr_loss)?;
                for (i, &pm) in rp.mb_pass_msk[rlvr_mb].iter().enumerate() {
                    if pm == 0 {
                        continue;
                    }
                    let c = ce_h[i] as f64;
                    let r = rl_h[i] as f64;
                    if !c.is_finite() || !r.is_finite() {
                        return Err(format!("NaN/Inf in RLVR eval (token {i})").into());
                    }
                    if is_rlvr_pre {
                        if pm == 1 { rlvr_pre_pass_sum += c; rlvr_pre_pass_cnt += 1; }
                        else { rlvr_pre_fail_sum += c; rlvr_pre_fail_cnt += 1; }
                    } else if pm == 1 {
                        rlvr_post_pass_sum += c; rlvr_post_pass_cnt += 1;
                    } else {
                        rlvr_post_fail_sum += c; rlvr_post_fail_cnt += 1;
                    }
                }
                if is_rlvr_pre && rlvr_mb + 1 == rp.num_mb {
                    rlvr_pre_pass_nll = rlvr_pre_pass_sum / rlvr_pre_pass_cnt.max(1) as f64;
                    rlvr_pre_fail_nll = rlvr_pre_fail_sum / rlvr_pre_fail_cnt.max(1) as f64;
                    rlvr_pre_margin = rlvr_pre_fail_nll - rlvr_pre_pass_nll;
                    println!(
                        "[RLVR-BEFORE] pass_nll={:.4} (n={}) | fail_nll={:.4} (n={}) | fail_minus_pass={:+.4}",
                        rlvr_pre_pass_nll, rlvr_pre_pass_cnt, rlvr_pre_fail_nll, rlvr_pre_fail_cnt, rlvr_pre_margin
                    );
                } else if is_rlvr_post && rlvr_mb + 1 == rp.num_mb {
                    let post_pass = rlvr_post_pass_sum / rlvr_post_pass_cnt.max(1) as f64;
                    let post_fail = rlvr_post_fail_sum / rlvr_post_fail_cnt.max(1) as f64;
                    let post_margin = post_fail - post_pass;
                    println!(
                        "[RLVR-AFTER]  pass_nll={:.4} (delta={:+.4}) | fail_nll={:.4} (delta={:+.4}) | fail_minus_pass={:+.4} (before={:+.4}, delta={:+.4}) | 0 NaN/Inf",
                        post_pass, post_pass - rlvr_pre_pass_nll,
                        post_fail, post_fail - rlvr_pre_fail_nll,
                        post_margin, rlvr_pre_margin, post_margin - rlvr_pre_margin
                    );
                    if rlvr_prose_val_before.is_none() {
                        last_val = EvalMetrics {
                            nll: post_pass,
                            bpt: post_pass / LN_2,
                            top1_tok_acc_pct: 0.0,
                            count: rlvr_post_pass_cnt as f64,
                        };
                    }
                }
                continue;
            }
        } else if use_wide_tc_ro && !(gcfg.grad_compare && step <= gcfg.grad_compare_steps) {
            let pk = p13_kernels.as_ref().ok_or("tc_readout_fwd_distill_wide requires P13Kernels")?;
            let mut k_dist_i32 = distill_top_k as i32;
            let mut alpha_f32 = if distill_active { gcfg.distill_alpha } else { 0.0f32 };
            let mut temp_f32 = gcfg.distill_temp;
            let mut up_p = [
                d_voc_pos.as_param(),
                d_voc_neg.as_param(),
                d_voc_i8.as_param(),
                arg_ptr(&mut vocab_i32),
                arg_ptr(&mut ro_i32),
            ];
            unsafe {
                drv.launch(pk.unpack_voc_ternary_i8, (vocab.div_ceil(4) as u32, 1, 1), (256, 1, 1), 0, &mut up_p)?;
                if distill_active {
                    let mut pt_p = [
                        d_cand_q88.as_param(),
                        d_mask.as_param(),
                        d_distill_pt.as_param(),
                        d_distill_mt.as_param(),
                        d_distill_logz.as_param(),
                        arg_ptr(&mut n_i32),
                        arg_ptr(&mut k_dist_i32),
                        arg_ptr(&mut temp_f32),
                    ];
                    drv.launch(pk.prepare_uord_teacher_pt, (n_tok as u32, 1, 1), (64, 1, 1), 0, &mut pt_p)?;
                }
                let mut ro_tc = [
                    trn_ri8,
                    d_targets.as_param(),
                    d_mask.as_param(),
                    d_voc_i8.as_param(),
                    d_voc_scale.as_param(),
                    d_voc_bias.as_param(),
                    if distill_active { d_cand_ids.as_param() } else { null_param(&null_ptr) },
                    if distill_active { d_cand_q88.as_param() } else { null_param(&null_ptr) },
                    if distill_active { d_distill_pt.as_param() } else { null_param(&null_ptr) },
                    if distill_active { d_distill_mt.as_param() } else { null_param(&null_ptr) },
                    if distill_active { d_distill_logz.as_param() } else { null_param(&null_ptr) },
                    d_logits.as_param(),
                    d_pred_tok.as_param(),
                    d_accum_loss.as_param(),
                    if let Some(ref mut sc) = surprise_sc { sc.d_tok_loss.as_param() } else { null_param(&null_ptr) },
                    arg_ptr(&mut n_i32),
                    arg_ptr(&mut ro_i32),
                    arg_ptr(&mut vocab_i32),
                    arg_ptr(&mut k_dist_i32),
                    arg_ptr(&mut alpha_f32),
                    arg_ptr(&mut temp_f32),
                ];
                drv.launch(pk.tc_readout_fwd_distill_wide, (n_tok.div_ceil(64) as u32, 1, 1), (256, 1, 1), 0, &mut ro_tc)?;
                let mut dro_tc = [
                    d_logits.as_param(),
                    d_voc_i8.as_param(),
                    d_voc_scale.as_param(),
                    d_mask.as_param(),
                    trn_dro_param,
                    arg_ptr(&mut n_i32),
                    arg_ptr(&mut ro_i32),
                    arg_ptr(&mut vocab_i32),
                ];
                drv.launch(pk.tc_readout_bwd_dro, (n_tok.div_ceil(64) as u32, ro_dim.div_ceil(64) as u32, 1), (256, 1, 1), 0, &mut dro_tc)?;
            }
        } else if use_fast_tc_ro && !(gcfg.grad_compare && step <= gcfg.grad_compare_steps) {
            let pk = p13_kernels.as_ref().ok_or("tc_readout_fwd_distill requires P13Kernels")?;
            let mut k_dist_i32 = distill_top_k as i32;
            let mut alpha_f32 = if distill_active { gcfg.distill_alpha } else { 0.0f32 };
            let mut temp_f32 = gcfg.distill_temp;
            let mut up_p = [
                d_voc_pos.as_param(),
                d_voc_neg.as_param(),
                d_voc_i8.as_param(),
                arg_ptr(&mut vocab_i32),
                arg_ptr(&mut ro_i32),
            ];
            unsafe {
                drv.launch(pk.unpack_voc_ternary_i8, (vocab.div_ceil(4) as u32, 1, 1), (256, 1, 1), 0, &mut up_p)?;
                if distill_active {
                    let mut pt_p = [
                        d_cand_q88.as_param(),
                        d_mask.as_param(),
                        d_distill_pt.as_param(),
                        d_distill_mt.as_param(),
                        d_distill_logz.as_param(),
                        arg_ptr(&mut n_i32),
                        arg_ptr(&mut k_dist_i32),
                        arg_ptr(&mut temp_f32),
                    ];
                    drv.launch(pk.prepare_uord_teacher_pt, (n_tok as u32, 1, 1), (64, 1, 1), 0, &mut pt_p)?;
                }
                let mut ro_tc = [
                    trn_ri8,
                    d_targets.as_param(),
                    d_mask.as_param(),
                    d_voc_i8.as_param(),
                    d_voc_scale.as_param(),
                    d_voc_bias.as_param(),
                    if distill_active { d_cand_ids.as_param() } else { null_param(&null_ptr) },
                    if distill_active { d_cand_q88.as_param() } else { null_param(&null_ptr) },
                    if distill_active { d_distill_pt.as_param() } else { null_param(&null_ptr) },
                    if distill_active { d_distill_mt.as_param() } else { null_param(&null_ptr) },
                    if distill_active { d_distill_logz.as_param() } else { null_param(&null_ptr) },
                    d_logits.as_param(),
                    trn_dro_param,
                    d_pred_tok.as_param(),
                    d_accum_loss.as_param(),
                    if let Some(ref mut sc) = surprise_sc { sc.d_tok_loss.as_param() } else { null_param(&null_ptr) },
                    arg_ptr(&mut n_i32),
                    arg_ptr(&mut ro_i32),
                    arg_ptr(&mut vocab_i32),
                    arg_ptr(&mut k_dist_i32),
                    arg_ptr(&mut alpha_f32),
                    arg_ptr(&mut temp_f32),
                ];
                drv.launch(pk.tc_readout_fwd_distill, (n_tok.div_ceil(64) as u32, 1, 1), (256, 1, 1), 0, &mut ro_tc)?;
            }
        } else if vocab > 4096 || distill_active {
            let pk = p13_kernels.as_ref().ok_or("readout_fwd_distill requires P13Kernels")?;
            let mut k_dist_i32 = distill_top_k as i32;
            let mut alpha_f32 = if distill_active { gcfg.distill_alpha } else { 0.0f32 };
            let mut temp_f32 = gcfg.distill_temp;
            let mut ro_p = [
                trn_rap,
                trn_ran,
                d_targets.as_param(),
                d_mask.as_param(),
                d_voc_pos.as_param(),
                d_voc_neg.as_param(),
                d_voc_scale.as_param(),
                d_voc_bias.as_param(),
                if distill_active { d_cand_ids.as_param() } else { null_param(&null_ptr) },
                if distill_active { d_cand_q88.as_param() } else { null_param(&null_ptr) },
                d_logits.as_param(),
                trn_dro_param,
                d_pred_tok.as_param(),
                d_accum_loss.as_param(),
                if let Some(ref mut sc) = surprise_sc { sc.d_tok_loss.as_param() } else { null_param(&null_ptr) },
                arg_ptr(&mut n_i32),
                arg_ptr(&mut ro_i32),
                arg_ptr(&mut vocab_i32),
                arg_ptr(&mut k_dist_i32),
                arg_ptr(&mut alpha_f32),
                arg_ptr(&mut temp_f32),
            ];
            unsafe {
                drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut ro_p)?;
            }
        } else {
            let mut ro_params = [
                trn_rap,
                trn_ran,
                d_targets.as_param(),
                d_mask.as_param(),
                d_voc_pos.as_param(),
                d_voc_neg.as_param(),
                d_voc_scale.as_param(),
                d_voc_bias.as_param(),
                d_logits.as_param(),
                d_ro_dact.as_param(),
                d_pred_tok.as_param(),
                d_accum_loss.as_param(),
                if let Some(ref mut sc) = surprise_sc { sc.d_tok_loss.as_param() } else { null_param(&null_ptr) },
                arg_ptr(&mut n_i32),
                arg_ptr(&mut ro_i32),
                arg_ptr(&mut vocab_i32),
            ];
            unsafe {
                drv.launch(kernels.full_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut ro_params)?;
            }
        }

        if gcfg.train_csr_centroids && gcfg.build_csr_topk.is_some() && (rlvr_plan.is_none() || is_replay_step) && step + gcfg.rlvr_replay_every.max(2) >= last_step && csr_samp_tgts.len() < 4096 {
            drv.synchronize()?;
            let ro_i8_h = drv.dtoh_copy(if direct_readout { &d_final_act_i8 } else { &d_ro_act_i8 })?;
            let pred_h = drv.dtoh_copy(&d_pred_tok)?;
            for i in 0..n_tok {
                if h_msk[i] != 0 && csr_samp_tgts.len() < 4096 {
                    csr_samp_i8.extend_from_slice(&ro_i8_h[i * ro_dim..(i + 1) * ro_dim]);
                    csr_samp_tgts.push(pred_h[i]);
                }
            }
        }

        // B2(b): refuse a step whose expert weights were not G x int8 (deq not decoded from its planes).
        if (gcfg.weight_code == 3 || (hopf2i_ham && !hopf_permuted)) && drv.dtoh_copy(&fwd_i8.bad)?[0] != 0 {
            return Err(format!("step {step}: a v10/Stage2B expert weight is not its group scale times an int8 (or bound exceeded); the int8 expert forward refuses").into());
        }

        let (bwd_n_tok, bwd_k_win, bwd_win_len, bwd_active_tokens) = if let (Some(pk), Some(ref mut sc)) = (&p13_kernels, &mut surprise_sc) {
            drv.synchronize()?;
            let tok_loss_h = drv.dtoh_copy(&sc.d_tok_loss)?;
            let sel_mode = if gcfg.surprise_bwd_random {
                SurpriseSelectMode::RandomNull
            } else if gcfg.surprise_bwd_keep >= 1.0 {
                SurpriseSelectMode::Off
            } else {
                SurpriseSelectMode::TopSurprise
            };
            let sel = select_surprise_windows(
                &tok_loss_h,
                &h_msk,
                gcfg.batch,
                gcfg.seq_len,
                sc.win_len,
                gcfg.surprise_bwd_keep,
                sel_mode,
                0x5032_4100u64 ^ (step as u64),
            )?;
            let kw = sel.win_ids.len();
            drv.htod_copy_into(&sel.win_ids, &mut sc.d_win_ids)?;
            last_p2a_stats = Some((
                kw,
                sc.n_win,
                sel.active_bwd_tokens,
                sel.total_active_tokens,
                sel.mean_kept_loss as f64,
                sel.mean_skipped_loss as f64,
            ));
            unsafe {
                launch_compact_win_raw(&drv, pk.compact_win_f32, d_logits.as_param(), sc.c_logits.as_param(), sc.d_win_ids.as_param(), kw, sc.win_len, vocab)?;
                launch_compact_win_raw(&drv, pk.compact_win_i8, d_ro_act_i8.as_param(), sc.c_ro_act_i8.as_param(), sc.d_win_ids.as_param(), kw, sc.win_len, ro_dim)?;
                launch_compact_win_raw(&drv, pk.compact_win_i32, d_ro_vec.as_param(), sc.c_ro_vec.as_param(), sc.d_win_ids.as_param(), kw, sc.win_len, ro_dim)?;
                launch_compact_win_raw(&drv, pk.compact_win_f32, d_ro_dact.as_param(), if direct_readout { d_c_dcarrier.as_param() } else { sc.c_ro_dact.as_param() }, sc.d_win_ids.as_param(), kw, sc.win_len, ro_dim)?;
                launch_compact_win_raw(&drv, pk.compact_win_i32, d_carriers.as_param(), sc.c_carriers.as_param(), sc.d_win_ids.as_param(), kw, sc.win_len, d)?;
                launch_compact_win_raw(&drv, pk.compact_win_i8, d_final_act_i8.as_param(), sc.c_final_act_i8.as_param(), sc.d_win_ids.as_param(), kw, sc.win_len, d)?;
                launch_compact_win_raw(&drv, pk.compact_win_u16, d_tokens.as_param(), sc.c_tokens.as_param(), sc.d_win_ids.as_param(), kw, sc.win_len, 1)?;
            }
            (kw * sc.win_len, kw, sc.win_len, sel.active_bwd_tokens.max(1))
        } else {
            (n_tok, gcfg.batch, gcfg.seq_len, active_tokens)
        };
        let mut bwd_n_i32 = bwd_n_tok as i32;
        let (bwd_logits_ptr, bwd_ro_act_i8_ptr, bwd_ro_vec_ptr, bwd_ro_dact_ptr, bwd_carriers_ptr, bwd_final_act_i8_ptr, bwd_tokens_ptr) =
            if let Some(ref mut sc) = surprise_sc {
                (
                    sc.c_logits.as_param(),
                    if direct_readout { sc.c_final_act_i8.as_param() } else { sc.c_ro_act_i8.as_param() },
                    sc.c_ro_vec.as_param(),
                    sc.c_ro_dact.as_param(),
                    sc.c_carriers.as_param(),
                    sc.c_final_act_i8.as_param(),
                    sc.c_tokens.as_param(),
                )
            } else {
                (
                    d_logits.as_param(),
                    if direct_readout { d_final_act_i8.as_param() } else { d_ro_act_i8.as_param() },
                    d_ro_vec.as_param(),
                    if direct_readout { d_dcarrier.as_param() } else { d_ro_dact.as_param() },
                    d_carriers.as_param(),
                    d_final_act_i8.as_param(),
                    d_tokens.as_param(),
                )
            };
        let ro_dc: &mut DeviceBuf<'_, f32> = if surprise_compacted { &mut d_c_dcarrier } else { &mut d_dcarrier };

        // ZERO-ATOMIC coalesced gradients for vocab_rows & vocab_bias_q8!
        let mut gvoc_params = [
            bwd_logits_ptr,
            bwd_ro_act_i8_ptr,
            d_grad_voc.as_param(),
            d_grad_voc_bias.as_param(),
            arg_ptr(&mut bwd_n_i32),
            arg_ptr(&mut ro_i32),
            arg_ptr(&mut vocab_i32),
        ];
        let gc_now = gcfg.grad_compare && step <= gcfg.grad_compare_steps;
        if gc_now {
            let mut po = gvoc_params;
            po[2] = gc2_out.as_param();
            po[3] = gc2_bias.as_param();
            unsafe {
                drv.launch(kernels.full_readout_grad_voc, (vocab as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
            }
        }
        if use_fast_tc_gvoc && !gc_now {
            let pk = p13_kernels.as_ref().ok_or("tc_readout_grad_voc requires P13Kernels")?;
            unsafe {
                drv.launch(
                    pk.tc_readout_grad_voc,
                    (vocab.div_ceil(64) as u32, ro_dim.div_ceil(64) as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut gvoc_params,
                )?;
            }
        } else {
            unsafe {
                drv.launch(kernels.seqred_readout, ((vocab.div_ceil(64) * ro_dim.div_ceil(64)) as u32, 1, 1), (256, 1, 1), 0, &mut gvoc_params)?;
            }
        }
        if gc_now {
            b2_compare_print(&drv, "readout_voc", -1, &d_grad_voc, &gc2_out, vocab * ro_dim)?;
            b2_compare_print(&drv, "readout_bias", -1, &d_grad_voc_bias, &gc2_bias, vocab)?;
        }

        if direct_readout {
            // Direct readout: readout wrote d_ro_act_out straight into d_dcarrier (ro_dc).
            let mut car_norm_bwd_params = [
                bwd_carriers_ptr,
                ro_dc.as_param(),
                arg_ptr(&mut bwd_n_i32),
                arg_ptr(&mut d_i32),
            ];
            unsafe {
                drv.launch(kernels.centered_rmsnorm_bwd, (bwd_n_tok as u32, 1, 1), (256, 1, 1), 0, &mut car_norm_bwd_params)?;
            }
        } else {
            // Exact Centered-RMSNorm backward through ro_vec -> d_ro_dact (removes DC & radial bloat)
            let mut ro_norm_bwd_params = [
                bwd_ro_vec_ptr,
                bwd_ro_dact_ptr,
                arg_ptr(&mut bwd_n_i32),
                arg_ptr(&mut ro_i32),
            ];
            unsafe {
                drv.launch(kernels.centered_rmsnorm_bwd, (bwd_n_tok as u32, 1, 1), (256, 1, 1), 0, &mut ro_norm_bwd_params)?;
            }

            // Backward through ro_proj -> d_dcarrier & grad_ro_proj (ZERO atomics!)
            let mut ro_dc_params = [
                bwd_ro_dact_ptr,
                d_ro_pos.as_param(),
                d_ro_neg.as_param(),
                d_ro_scale.as_param(),
                ro_dc.as_param(),
                arg_ptr(&mut bwd_n_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut ro_i32),
            ];
            unsafe {
                drv.launch(kernels.ro_proj_bwd_dcarrier, (bwd_n_tok as u32, 1, 1), (256, 1, 1), 0, &mut ro_dc_params)?;
            }

            // Exact Centered-RMSNorm backward through final carrier -> d_dcarrier (0 DC, 0 radial blowup!)
            let mut car_norm_bwd_params = [
                bwd_carriers_ptr,
                ro_dc.as_param(),
                arg_ptr(&mut bwd_n_i32),
                arg_ptr(&mut d_i32),
            ];
            unsafe {
                drv.launch(kernels.centered_rmsnorm_bwd, (bwd_n_tok as u32, 1, 1), (256, 1, 1), 0, &mut car_norm_bwd_params)?;
            }

            let ro_g_params = [
                bwd_ro_dact_ptr,
                bwd_final_act_i8_ptr,
                d_grad_ro.as_param(),
                arg_ptr(&mut bwd_n_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut ro_i32),
            ];
            if gc_now {
                let mut po = ro_g_params;
                po[2] = gc2_out.as_param();
                unsafe {
                    drv.launch(kernels.ro_proj_grad, (ro_dim as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                }
            }
            unsafe {
                launch_seqred_proj(&drv, &kernels, p13_tc, bwd_ro_dact_ptr, bwd_final_act_i8_ptr, &mut d_grad_ro, bwd_n_tok, d, ro_dim, ro_dim)?;
            }
            if gc_now {
                b2_compare_print(&drv, "ro_proj", -1, &d_grad_ro, &gc2_out, ro_dim * d)?;
            }
        }

        // Linear warmup + cosine schedule (0.03 floor prevents late-step BitNet STE bit-flip thrashing!)
        let lr_step = if step <= warmup_steps {
            gcfg.lr * (step as f32) / (warmup_steps as f32)
        } else {
            let prog = ((step - warmup_steps) as f32) / ((gcfg.steps - warmup_steps).max(1) as f32);
            let cos_m = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            gcfg.lr * (0.03 + 0.97 * cos_m)
        };
        let mut lr_arg = lr_step;
        let mut lr_bias_arg = lr_step * 2.0;
        let block_ramp = if gcfg.smoke_test || gcfg.resume_path.is_some() {
            1.0f32
        } else {
            ((step as f32) / 200.0f32).min(1.0f32)
        };
        let mut lr_block_arg = lr_step * 0.35 * block_ramp;
        let mut inv_tok_arg = 1.0f32 / (bwd_active_tokens as f32);
        let mut wd_arg = 0.05f32;
        let mut wd_zero = 0.0f32;
        let mut bc1_inv = 1.0f32 / (1.0f32 - 0.9f32.powi(step as i32)).max(1e-6);
        let mut bc2_inv = 1.0f32 / (1.0f32 - 0.999f32.powi(step as i32)).max(1e-6);
        let mut max_scale_voc = 384i32;
        let mut max_scale_ro = 256i32;
        let mut max_scale_up = 256i32;
        let mut max_scale_down = 192i32;

        if let Some((ref mut heads, ref mut msc)) = mtp_train {
            let log_mtp = step == 1 || diag_now || (gcfg.eval_every > 0 && step % gcfg.eval_every == 0) || step == last_step;
            let mut head_logs = Vec::with_capacity(heads.len());
            for (k_m, mh) in heads.iter_mut().enumerate() {
                let shift = k_m + 1;
                msc.h_tgt.fill(0);
                msc.h_msk.fill(0);
                let mut m_active = 0usize;
                for b in 0..gcfg.batch {
                    let base = b * gcfg.seq_len;
                    for t in 0..gcfg.seq_len {
                        if t + shift < gcfg.seq_len {
                            msc.h_tgt[base + t] = h_tgt[base + t + shift];
                            let mk = h_msk[base + t + shift];
                            msc.h_msk[base + t] = mk;
                            if mk != 0 {
                                m_active += 1;
                            }
                        }
                    }
                }
                drv.htod_copy_into(&msc.h_tgt, &mut msc.d_tgt)?;
                drv.htod_copy_into(&msc.h_msk, &mut msc.d_msk)?;
                let mut rop_m = [
                    d_final_act_pos.as_param(), d_final_act_neg.as_param(),
                    mh.pos.as_param(), mh.neg.as_param(), mh.scale.as_param(),
                    msc.d_ro_vec.as_param(),
                    arg_ptr(&mut n_i32), arg_ptr(&mut d_i32), arg_ptr(&mut ro_i32),
                ];
                unsafe {
                    drv.launch(kernels.ro_proj_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rop_m)?;
                }
                let mut rpack_m = [
                    msc.d_ro_vec.as_param(), msc.d_ro_pos.as_param(), msc.d_ro_neg.as_param(),
                    msc.d_ro_i8.as_param(), null_param(&null_ptr), arg_ptr(&mut ov_no),
                    arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32),
                ];
                unsafe {
                    drv.launch(kernels.pack_rms_int4, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rpack_m)?;
                }
                if log_mtp {
                    drv.zero_buf(&mut msc.d_accum)?;
                }
                if use_wide_tc_ro && !gc_now {
                    let pk = p13_kernels.as_ref().ok_or("MTP tc_readout_fwd_distill_wide requires P13Kernels")?;
                    let (mut k0, mut a0, mut t1) = (0i32, 0.0f32, 1.0f32);
                    let mut rp_m = [
                        msc.d_ro_i8.as_param(), msc.d_tgt.as_param(), msc.d_msk.as_param(),
                        d_voc_i8.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                        null_param(&null_ptr), null_param(&null_ptr),
                        null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
                        d_logits.as_param(), null_param(&null_ptr),
                        if log_mtp { msc.d_accum.as_param() } else { null_param(&null_ptr) },
                        null_param(&null_ptr),
                        arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                        arg_ptr(&mut k0), arg_ptr(&mut a0), arg_ptr(&mut t1),
                    ];
                    let mut dro_m = [
                        d_logits.as_param(), d_voc_i8.as_param(), d_voc_scale.as_param(), msc.d_msk.as_param(),
                        msc.d_ro_dact.as_param(), arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                    ];
                    unsafe {
                        drv.launch(pk.tc_readout_fwd_distill_wide, (n_tok.div_ceil(64) as u32, 1, 1), (256, 1, 1), 0, &mut rp_m)?;
                        drv.launch(pk.tc_readout_bwd_dro, (n_tok.div_ceil(64) as u32, ro_dim.div_ceil(64) as u32, 1), (256, 1, 1), 0, &mut dro_m)?;
                    }
                } else if use_fast_tc_ro && !gc_now {
                    let pk = p13_kernels.as_ref().ok_or("MTP tc_readout_fwd_distill requires P13Kernels")?;
                    let (mut k0, mut a0, mut t1) = (0i32, 0.0f32, 1.0f32);
                    let mut rp_m = [
                        msc.d_ro_i8.as_param(), msc.d_tgt.as_param(), msc.d_msk.as_param(),
                        d_voc_i8.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                        null_param(&null_ptr), null_param(&null_ptr),
                        null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
                        null_param(&null_ptr), msc.d_ro_dact.as_param(), null_param(&null_ptr),
                        if log_mtp { msc.d_accum.as_param() } else { null_param(&null_ptr) },
                        null_param(&null_ptr),
                        arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                        arg_ptr(&mut k0), arg_ptr(&mut a0), arg_ptr(&mut t1),
                    ];
                    unsafe {
                        drv.launch(pk.tc_readout_fwd_distill, (n_tok.div_ceil(64) as u32, 1, 1), (256, 1, 1), 0, &mut rp_m)?;
                    }
                } else if vocab > 4096 {
                    let pk = p13_kernels.as_ref().ok_or("MTP V>4096 requires P13Kernels")?;
                    let (mut k0, mut a0, mut t1) = (0i32, 0.0f32, 1.0f32);
                    let mut rp_m = [
                        msc.d_ro_pos.as_param(), msc.d_ro_neg.as_param(), msc.d_tgt.as_param(), msc.d_msk.as_param(),
                        d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                        null_param(&null_ptr), null_param(&null_ptr),
                        d_logits.as_param(), msc.d_ro_dact.as_param(), null_param(&null_ptr),
                        if log_mtp { msc.d_accum.as_param() } else { null_param(&null_ptr) },
                        null_param(&null_ptr),
                        arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                        arg_ptr(&mut k0), arg_ptr(&mut a0), arg_ptr(&mut t1),
                    ];
                    unsafe {
                        drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp_m)?;
                    }
                } else {
                    let mut rp_m = [
                        msc.d_ro_pos.as_param(), msc.d_ro_neg.as_param(), msc.d_tgt.as_param(), msc.d_msk.as_param(),
                        d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                        d_logits.as_param(), msc.d_ro_dact.as_param(), null_param(&null_ptr),
                        if log_mtp { msc.d_accum.as_param() } else { null_param(&null_ptr) },
                        null_param(&null_ptr),
                        arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                    ];
                    unsafe {
                        drv.launch(kernels.full_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp_m)?;
                    }
                }
                let mut rnb_m = [
                    msc.d_ro_vec.as_param(), msc.d_ro_dact.as_param(),
                    arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32),
                ];
                unsafe {
                    drv.launch(kernels.centered_rmsnorm_bwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rnb_m)?;
                    launch_seqred_proj(&drv, &kernels, p13_tc, msc.d_ro_dact.as_param(), d_final_act_i8.as_param(), &mut mh.grad, n_tok, d, ro_dim, ro_dim)?;
                }
                let mut inv_mtp_tok = 1.0f32 / (m_active.max(1) as f32);
                let mut mtp_ste = [
                    mh.shadow.as_param(), mh.m.as_param(), mh.v.as_param(), mh.grad.as_param(),
                    mh.pos.as_param(), mh.neg.as_param(), mh.scale.as_param(),
                    arg_ptr(&mut ro_i32), arg_ptr(&mut d_i32),
                    arg_ptr(&mut lr_arg), arg_ptr(&mut inv_mtp_tok), arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv), arg_ptr(&mut bc2_inv), arg_ptr(&mut max_scale_ro),
                ];
                unsafe {
                    drv.launch(kernels.adamw_ste_2bit, (ro_dim as u32, 1, 1), (256, 1, 1), 0, &mut mtp_ste)?;
                }
                if log_mtp {
                    drv.synchronize()?;
                    let ah = drv.dtoh_copy(&msc.d_accum)?;
                    let c = (ah[1] as f64).max(1.0);
                    head_logs.push(format!("k{}:nll={:.3}/top1={:.2}%", k_m + 1, (ah[0] as f64) / c, (ah[2] as f64) * 100.0 / c));
                }
            }
            if log_mtp {
                println!("[MTP   step={:4}/{}] {}", step, gcfg.steps, head_logs.join(" | "));
            }
        }


        // --- REVERSE BACKPROP THROUGH GEOMETRIC BLOCKS (gradients only; commits are deferred) ---
        let mut wg_pending = false;
        let b3_stream_overlap = !surprise_compacted && !moe_2i2i && b3_m10 && b3_allow_overlap && kernels.code != 0 && b2_buckets && !gcfg.freeze_blocks && !gc_now;
        for (bi, gb) in gpu_blocks.iter_mut().enumerate().rev() {
            if s3a_active && bi + 1 == nb && nb > s3_state.s3a_split && s3_state.s3a_k_max > 0 {
                drv.zero_buf(&mut s3_state.s3a_sub_dc)?;
                let mut kmax_i = s3_state.s3a_k_max as i32;
                let mut rand_i = if s3_state.s3a_random { 1i32 } else { 0i32 };
                let mut sb_bwd_params = [
                    s3_state.s3a_pre_car.as_param(),
                    s3_state.s3a_sub_car.as_param(),
                    d_dcarrier.as_param(),
                    s3_state.s3a_sub_dc.as_param(),
                    s3_state.s3a_idx.as_param(),
                    s3_state.s3a_counts.as_param(),
                    s3_state.s3a_z.as_param(),
                    s3_state.s3a_gq8.as_param(),
                    s3_state.s3a_rms.as_param(),
                    s3_state.s3a_hnorm.as_param(),
                    s3_state.w_s3a.as_param(),
                    s3_state.grad_w_s3a.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut kmax_i),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut rand_i),
                ];
                unsafe {
                    drv.launch(kernels.s3a_scatter_blend_bwd, ((gcfg.batch * s3_state.s3a_k_max) as u32, 1, 1), (256, 1, 1), 0, &mut sb_bwd_params)?;
                }
            }
            if s3b_active && bi + 1 == s3_state.s3b_n_low + s3_state.s3b_n_up {
                if surprise_compacted {
                    if let (Some(pk), Some(ref mut sc)) = (&p13_kernels, &mut surprise_sc) {
                        drv.zero_buf(&mut d_dcarrier)?;
                        unsafe {
                            launch_compact_win_raw(&drv, pk.scatter_win_f32, d_c_dcarrier.as_param(), d_dcarrier.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, d)?;
                        }
                    }
                }
                let mut st_i = s3_state.s3b_stride as i32;
                let mut inj_bwd_params = [
                    s3_state.s3b_lower_car.as_param(),
                    s3_state.s3b_up_car.as_param(),
                    s3_state.w_up_inj.as_param(),
                    d_dcarrier.as_param(),
                    s3_state.s3b_lower_dc.as_param(),
                    s3_state.s3b_up_dc.as_param(),
                    s3_state.grad_w_up_inj.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut st_i),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(kernels.s3b_chunk_inject_bwd, ((gcfg.batch * s3_state.t_up) as u32, 1, 1), (256, 1, 1), 0, &mut inj_bwd_params)?;
                    if let Some(ref mut cl06) = s3_state.cl06 {
                        cl06.launch_apply_fwd_grad(&drv, &kernels, &mut s3_state.s3b_up_dc, gcfg.batch * s3_state.t_up, d)?;
                    }
                }
            }

            let BlockGrads {
                wq: d_grad_wq, wk: d_grad_wk, wv: d_grad_wv, wgate: d_grad_wgate,
                shared_up: d_grad_shared_up, shared_dn: d_grad_shared_dn,
                up: d_grad_up, down: d_grad_down, w_conv: d_grad_w_conv,
                sh_out: d_grad_sh_out, sh_q: d_grad_sh_q, sh_k: d_grad_sh_k,
            } = &mut blk_grads[bi];
            drv.zero_buf(d_grad_up)?;
            drv.zero_buf(d_grad_down)?;
            drv.zero_buf(d_grad_w_conv)?;
            drv.zero_buf(d_grad_sh_out)?;
            drv.zero_buf(d_grad_sh_q)?;
            drv.zero_buf(d_grad_sh_k)?;
            if s3a_active && bi >= s3_state.s3a_split && s3_state.s3a_k_max == 0 {
                drv.zero_buf(d_grad_wq)?;
                drv.zero_buf(d_grad_wk)?;
                drv.zero_buf(d_grad_wv)?;
                drv.zero_buf(d_grad_wgate)?;
                drv.zero_buf(d_grad_shared_up)?;
                drv.zero_buf(d_grad_shared_dn)?;
                continue;
            }
            let blk_is_upper = s3b_active && bi >= s3_state.s3b_n_low && bi < s3_state.s3b_n_low + s3_state.s3b_n_up;
            let blk_compact = surprise_compacted && !blk_is_upper;
            let t_blk = block_t_len[bi];
            let n_blk = block_n_tok[bi];
            let bwd_n_blk = if blk_compact { bwd_n_tok } else { n_blk };
            let mut t_blk_i32 = t_blk as i32;
            let mut bwd_n_blk_i32 = bwd_n_blk as i32;
            let mut bwd_b_i32 = if blk_compact { bwd_k_win as i32 } else { b_i32 };
            let mut bwd_t_i32 = if blk_compact { bwd_win_len as i32 } else { t_blk_i32 };
            if blk_compact {
            if let (Some(pk), Some(ref mut sc)) = (&p13_kernels, &mut surprise_sc) {
                unsafe {
                    launch_compact_win_raw(&drv, pk.compact_win_i32, gb.saved_shared_hidden.as_param(), sc.c_shared_hidden.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, s_inter)?;
                    launch_compact_win_raw(&drv, pk.compact_win_i8, gb.saved_act_i8.as_param(), sc.c_act_i8.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, d)?;
                    launch_compact_win_raw(&drv, pk.compact_win_i32, gb.saved_exp_normed.as_param(), sc.c_exp_normed.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, d)?;
                    launch_compact_win_raw(&drv, pk.compact_win_i32, gb.saved_normed.as_param(), sc.c_normed.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, d)?;
                    launch_compact_win_raw(&drv, pk.compact_win_i8, gb.saved_pre_act_i8.as_param(), sc.c_pre_act_i8.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, d)?;
                    launch_compact_win_raw(&drv, pk.compact_win_i16, gb.saved_kq_sh.as_param(), sc.c_kq_sh.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, nh * 2 * kernels.shm)?;
                    if gcfg.mem_mode != 0 {
                        launch_compact_win_raw(&drv, pk.compact_win_f32, gb.saved_kq_r.as_param(), sc.c_kq_r.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, nh * 2)?;
                    }
                    if gcfg.norm_true_scale {
                        launch_compact_win_raw(&drv, pk.compact_win_f32, d_rms_mid[bi].as_param(), sc.c_rms_mid.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, 1)?;
                        launch_compact_win_raw(&drv, pk.compact_win_f32, d_rms_pre[bi].as_param(), sc.c_rms_pre.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, 1)?;
                    }
                    if moe_2i2i {
                        if let Some((_, ref mut m_blks, _)) = moe_state {
                            let mb = &mut m_blks[bi];
                            launch_compact_win_raw(&drv, pk.compact_win_u32, mb.expert_ids240.as_param(), sc.c_mb_expert_ids240.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, 12)?;
                            launch_compact_win_raw(&drv, pk.compact_win_i8, mb.saved_hq8.as_param(), sc.c_mb_saved_hq8.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, 12 * MOE_2I2I_MICRO_INTER)?;
                            launch_compact_win_raw(&drv, pk.compact_win_f32, mb.w_f32.as_param(), sc.c_mb_w_f32.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, MOE_2I2I_ACTIVE_K)?;
                            launch_compact_win_raw(&drv, pk.compact_win_f32, mb.aff_f32.as_param(), sc.c_mb_aff_f32.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, MOE_2I2I_ACTIVE_K)?;
                            launch_compact_win_raw(&drv, pk.compact_win_u32, mb.pair_i1.as_param(), sc.c_mb_pair_i1.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, MOE_2I2I_ACTIVE_K)?;
                            launch_compact_win_raw(&drv, pk.compact_win_u32, mb.pair_i2.as_param(), sc.c_mb_pair_i2.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, MOE_2I2I_ACTIVE_K)?;
                            launch_compact_win_raw(&drv, pk.compact_win_i32, mb.saved_hidden.as_param(), sc.c_mb_saved_hidden.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, MOE_2I2I_ACTIVE_K * MOE_2I2I_MICRO_INTER)?;
                        }
                    } else {
                        launch_compact_win_raw(&drv, pk.compact_win_u32, gb.expert_ids.as_param(), sc.c_expert_ids.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, 2)?;
                        launch_compact_win_raw(&drv, pk.compact_win_i32, gb.expert_w_q15.as_param(), sc.c_expert_w_q15.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, 2)?;
                        launch_compact_win_raw(&drv, pk.compact_win_i32, gb.saved_hidden.as_param(), sc.c_saved_hidden.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, 2 * inter)?;
                    }
                }
            }
            }
            let (
                bwd_sh_hid_ptr,
                bwd_act_i8_ptr,
                bwd_exp_normed_ptr,
                bwd_normed_ptr,
                bwd_pre_act_i8_ptr,
                bwd_kq_sh_ptr,
                bwd_kq_r_ptr,
                bwd_rms_mid_ptr,
                bwd_rms_pre_ptr,
                bwd_expert_ids_ptr,
                bwd_expert_w_q15_ptr,
                bwd_saved_hidden_ptr,
            ) = if let (true, Some(ref mut sc)) = (blk_compact, &mut surprise_sc) {
                (
                    sc.c_shared_hidden.as_param(),
                    sc.c_act_i8.as_param(),
                    sc.c_exp_normed.as_param(),
                    sc.c_normed.as_param(),
                    sc.c_pre_act_i8.as_param(),
                    sc.c_kq_sh.as_param(),
                    sc.c_kq_r.as_param(),
                    sc.c_rms_mid.as_param(),
                    sc.c_rms_pre.as_param(),
                    sc.c_expert_ids.as_param(),
                    sc.c_expert_w_q15.as_param(),
                    sc.c_saved_hidden.as_param(),
                )
            } else {
                (
                    gb.saved_shared_hidden.as_param(),
                    gb.saved_act_i8.as_param(),
                    gb.saved_exp_normed.as_param(),
                    gb.saved_normed.as_param(),
                    gb.saved_pre_act_i8.as_param(),
                    gb.saved_kq_sh.as_param(),
                    gb.saved_kq_r.as_param(),
                    d_rms_mid[bi].as_param(),
                    d_rms_pre[bi].as_param(),
                    gb.expert_ids.as_param(),
                    gb.expert_w_q15.as_param(),
                    gb.saved_hidden.as_param(),
                )
            };
            let cur_dc: &mut DeviceBuf<'_, f32> = if blk_compact {
                &mut d_c_dcarrier
            } else if s3a_active && bi >= s3_state.s3a_split {
                &mut s3_state.s3a_sub_dc
            } else if s3b_active && bi >= s3_state.s3b_n_low && bi < s3_state.s3b_n_low + s3_state.s3b_n_up {
                &mut s3_state.s3b_up_dc
            } else {
                &mut d_dcarrier
            };
            if diag_now {
                // Read-only: size of the carrier gradient arriving at this block's output.
                let mut sl = bi as i32;
                launch_sumsq(&drv, &kernels, cur_dc, 1.0, &mut d_car_sq, &mut sl)?;
                launch_absmax(&drv, &kernels, cur_dc, 1.0, 3.999, &mut d_car_max, &mut d_car_cnt, bi as i32)?;
            }
            if !surprise_compacted && !(s3a_active && bi >= s3_state.s3a_split) && !(s3b_active && bi >= s3_state.s3b_n_low && bi < s3_state.s3b_n_low + s3_state.s3b_n_up) {
                if let (Some(pk), Some(ref mut eng)) = (&p13_kernels, &mut engram_state) {
                    unsafe {
                        launch_engram_bwd_after_block(&drv, pk, eng, bi, cur_dc, n_tok, d)?;
                    }
                }
            }

            let sh_dc_params = [
                bwd_sh_hid_ptr,
                gb.shared_up_pos.as_param(),
                gb.shared_up_neg.as_param(),
                gb.shared_up_scale.as_param(),
                gb.shared_dn_pos.as_param(),
                gb.shared_dn_neg.as_param(),
                gb.shared_dn_scale.as_param(),
                cur_dc.as_param(),
                d_shared_dhid.as_param(),
                d_shared_din.as_param(),
                arg_ptr(&mut bwd_n_blk_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut sinter_i32),
            ];
            unsafe {
                if let Some(pk) = p13_tc {
                    let ref_pair = if gc_now {
                        drv.synchronize()?;
                        let mut t_dhid = drv.htod_copy(&drv.dtoh_copy(&d_shared_dhid)?)?;
                        let mut t_din = drv.htod_copy(&drv.dtoh_copy(&d_shared_din)?)?;
                        let mut po = sh_dc_params;
                        po[8] = t_dhid.as_param();
                        po[9] = t_din.as_param();
                        drv.launch(kernels.shared_bwd_dcarrier, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                        Some((t_dhid, t_din))
                    } else {
                        None
                    };
                    let mut p1 = [
                        cur_dc.as_param(),
                        gb.shared_dn_scale.as_param(),
                        gb.shared_dn_pos.as_param(),
                        gb.shared_dn_neg.as_param(),
                        bwd_sh_hid_ptr,
                        d_shared_dhid.as_param(),
                        arg_ptr(&mut bwd_n_blk_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut sinter_i32),
                    ];
                    let mut p2 = [
                        d_shared_dhid.as_param(),
                        gb.shared_up_scale.as_param(),
                        gb.shared_up_pos.as_param(),
                        gb.shared_up_neg.as_param(),
                        d_shared_din.as_param(),
                        arg_ptr(&mut bwd_n_blk_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut sinter_i32),
                    ];
                    drv.launch(pk.tc_shared_bwd_dhid, (bwd_n_blk.div_ceil(32) as u32, s_inter.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut p1)?;
                    drv.launch(pk.tc_shared_bwd_din, (bwd_n_blk.div_ceil(32) as u32, d.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut p2)?;
                    if let Some((t_dhid, t_din)) = ref_pair {
                        b2_compare_print(&drv, "tc_shared_dhid", bi as i64, &d_shared_dhid, &t_dhid, bwd_n_blk * s_inter)?;
                        b2_compare_print(&drv, "tc_shared_din", bi as i64, &d_shared_din, &t_din, bwd_n_blk * d)?;
                    }
                } else if b2_shared {
                    launch_b2_pair(
                        &drv, gc_now, "shared_dcarrier", bi, kernels.shared_bwd_dcarrier, bwd_n_blk, kernels.shared_bwd_dcarrier_t16,
                        bwd_n_blk.div_ceil(B2_TOK_SH), 128, &sh_dc_params, &[(8, &d_shared_dhid), (9, &d_shared_din)],
                    )?;
                } else {
                    let mut p = sh_dc_params;
                    drv.launch(kernels.shared_bwd_dcarrier, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
                }
            }

            let sh_gu_params = [
                d_shared_dhid.as_param(),
                bwd_act_i8_ptr,
                d_grad_shared_up.as_param(),
                arg_ptr(&mut bwd_n_blk_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut sinter_i32),
            ];
            if gc_now {
                let mut po = sh_gu_params;
                po[2] = gc2_out.as_param();
                unsafe {
                    drv.launch(kernels.shared_grad_up, (s_inter as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                }
            }
            unsafe {
                launch_seqred_proj(&drv, &kernels, p13_tc, d_shared_dhid.as_param(), bwd_act_i8_ptr, d_grad_shared_up, bwd_n_blk, d, s_inter, s_inter)?;
            }
            if gc_now {
                b2_compare_print(&drv, "shared_up", bi as i64, d_grad_shared_up, &gc2_out, s_inter * d)?;
            }

            let mut sh_gd_params = [
                cur_dc.as_param(),
                bwd_sh_hid_ptr,
                d_grad_shared_dn.as_param(),
                arg_ptr(&mut bwd_n_blk_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut sinter_i32),
            ];
            if gc_now {
                let mut po = sh_gd_params;
                po[2] = gc2_out.as_param();
                unsafe {
                    drv.launch(kernels.shared_grad_down, (d as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                }
            }
            // B2(a): seqred_shared_down takes shared_expert_grad_down_kernel's parameters in the same order.
            unsafe {
                if let Some(pk) = p13_tc {
                    drv.zero_buf(d_grad_shared_dn)?;
                    let split_k: usize = if bwd_n_blk >= 4096 { 8 } else { 1 };
                    let mut p_tc = [
                        cur_dc.as_param(),
                        bwd_sh_hid_ptr,
                        d_grad_shared_dn.as_param(),
                        arg_ptr(&mut bwd_n_blk_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut sinter_i32),
                    ];
                    drv.launch(
                        pk.tc_seqred_shared_down,
                        (d.div_ceil(32) as u32, s_inter.div_ceil(64) as u32, split_k as u32),
                        (128, 1, 1),
                        0,
                        &mut p_tc,
                    )?;
                } else {
                    let (f, g) = seqred_pick(kernels.seqred_shared_down, kernels.seqred_shared_down32, d, s_inter);
                    drv.launch(f, (g, 1, 1), (256, 1, 1), 0, &mut sh_gd_params)?;
                }
            }
            if gc_now {
                b2_compare_print(&drv, "shared_down", bi as i64, d_grad_shared_dn, &gc2_out, d * s_inter)?;
            }

            // Stable expert buckets of this block's routes, for every weight code (B1 GEMMs, B2 router gradient).
            if wg_pending {
                drv.stream_wait_event(null_mut(), &ev_wg_done)?;
                wg_pending = false;
            }
            if moe_2i2i {
                if let (Some(pk), Some((m_tbl, ref mut m_blks, ref mut ms))) = (&p13_kernels, &mut moe_state) {
                    unsafe {
                        if let (true, Some(ref mut sc)) = (blk_compact, &mut surprise_sc) {
                            launch_moe_2i2i_bwd_raw(
                                &drv, &kernels, pk, m_tbl, &mut m_blks[bi], ms, gb, &mut b1_bufs,
                                sc.c_act_i8.as_param(), sc.c_mb_expert_ids240.as_param(), sc.c_mb_saved_hq8.as_param(),
                                sc.c_mb_w_f32.as_param(), sc.c_mb_aff_f32.as_param(), sc.c_mb_pair_i1.as_param(),
                                sc.c_mb_pair_i2.as_param(), sc.c_mb_saved_hidden.as_param(),
                                d_shared_din.as_param(), cur_dc.as_param(), d_grad_up.as_param(),
                                d_grad_down.as_param(), bwd_n_blk, d, gcfg.freeze_blocks,
                                moe_cb_f32, moe_cd_f32,
                            )?;
                        } else {
                            launch_moe_2i2i_bwd(
                                &drv, &kernels, pk, m_tbl, &mut m_blks[bi], ms, gb, &mut b1_bufs,
                                d_shared_din.as_param(), cur_dc.as_param(), d_grad_up.as_param(),
                                d_grad_down.as_param(), n_blk, d, gcfg.freeze_blocks,
                                moe_cb_f32, moe_cd_f32,
                            )?;
                        }
                    }
                }
            } else {
            if b2_buckets {
                unsafe {
                    launch_route_buckets(&drv, &kernels, bwd_expert_ids_ptr, &mut b1_bufs, bwd_n_blk, ne)?;
                }
            }

            let mut ebwd_params = [
                bwd_act_i8_ptr,
                bwd_saved_hidden_ptr,
                bwd_expert_ids_ptr,
                bwd_expert_w_q15_ptr,
                gb.up_pos.as_param(),
                gb.up_neg.as_param(),
                gb.up_scale.as_param(),
                gb.down_pos.as_param(),
                gb.down_neg.as_param(),
                gb.down_scale.as_param(),
                d_shared_din.as_param(),
                cur_dc.as_param(),
                d_grad_up.as_param(),
                d_grad_down.as_param(),
                d_gate_diff.as_param(),
                arg_ptr(&mut bwd_n_blk_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut inter_i32),
            ];
            if kernels.code != 0 {
                let compare = gcfg.grad_compare && step <= gcfg.grad_compare_steps;
                let mut dc_before: Vec<f32> = Vec::new();
                if compare {
                    // The old atomicAdd kernel on a copy of d_carrier, into zeroed scratch gradients and gate output.
                    let dc_host = drv.dtoh_copy(cur_dc)?;
                    dc_before = dc_host.clone();
                    drv.htod_copy_into(&dc_host, &mut gc_dc)?;
                    drv.zero_buf(&mut gc_up)?;
                    drv.zero_buf(&mut gc_down)?;
                    drv.zero_buf(&mut gc_gate)?;
                    let mut p_old = ebwd_params.to_vec();
                    p_old[11] = gc_dc.as_param();
                    p_old[12] = gc_up.as_param();
                    p_old[13] = gc_down.as_param();
                    p_old[14] = gc_gate.as_param();
                    p_old.push(gb.up_deq.as_param());
                    p_old.push(gb.down_deq.as_param());
                    unsafe {
                        drv.launch(kernels.experts_bwd_deq, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut p_old)?;
                    }
                }
                if b3_stream_overlap && !compare {
                    unsafe {
                        launch_expert_bwd_b1_prep(
                            &drv, &kernels, &ebwd_params, gb.up_deq.as_param(), gb.down_deq.as_param(),
                            &mut b1_bufs, d, inter, bwd_n_blk, ne,
                        )?;
                        drv.record_event(&ev_prep_done, null_mut())?;
                        drv.stream_wait_event(stream_wg.raw, &ev_prep_done)?;
                        gemm_expert_grads_on_stream(
                            &drv, &kernels, bwd_act_i8_ptr, d_grad_up.as_param(), d_grad_down.as_param(),
                            &mut b1_bufs, d, inter, ne as i32, stream_wg.raw,
                        )?;
                        let mut rb_params = [
                            bwd_act_i8_ptr,
                            bwd_expert_ids_ptr,
                            d_gate_diff.as_param(),
                            b1_bufs.perm.as_param(),
                            b1_bufs.starts.as_param(),
                            d_grad_wgate.as_param(),
                            arg_ptr(&mut d_i32),
                            arg_ptr(&mut ne_i32),
                        ];
                        drv.launch_on_stream(
                            kernels.router_grad_bucketed, (ne as u32, 1, 1), (256, 1, 1), 0, stream_wg.raw, &mut rb_params,
                        )?;
                        drv.record_event(&ev_wg_done, stream_wg.raw)?;
                        wg_pending = true;
                    }
                } else {
                    unsafe {
                        launch_expert_bwd_b1(
                            &drv, &kernels, &ebwd_params, gb.up_deq.as_param(), gb.down_deq.as_param(),
                            bwd_act_i8_ptr, d_grad_up.as_param(), d_grad_down.as_param(), &mut b1_bufs, bwd_n_blk, d, inter, ne,
                        )?;
                    }
                }
                if compare {
                    // B2(e): the B1 prep kernel on a copy of the starting d_carrier, against the bucketed prep, bit for bit.
                    let mut t_dc = drv.htod_copy(&dc_before)?;
                    let mut t_gate = drv.alloc_zeros::<f32>(bwd_n_blk)?;
                    let mut t_gd = drv.alloc_zeros::<f32>(2 * bwd_n_blk * d)?;
                    let mut t_gu = drv.alloc_zeros::<f32>(2 * bwd_n_blk * inter)?;
                    let mut t_hq = drv.alloc_zeros::<f32>(2 * bwd_n_blk * inter)?;
                    let mut pp = ebwd_params.to_vec();
                    pp[11] = t_dc.as_param();
                    pp[14] = t_gate.as_param();
                    pp.extend([gb.up_deq.as_param(), gb.down_deq.as_param(), t_gd.as_param(), t_gu.as_param(), t_hq.as_param()]);
                    unsafe {
                        drv.launch(kernels.experts_bwd_prep, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut pp)?;
                    }
                    b2_compare_print(&drv, "expert_bwd_dcarrier", bi as i64, cur_dc, &t_dc, bwd_n_blk * d)?;
                    b2_compare_print(&drv, "expert_bwd_gate", bi as i64, &d_gate_diff, &t_gate, bwd_n_blk)?;
                    b2_compare_print(&drv, "expert_bwd_gd_rows", bi as i64, &b1_bufs.gd_rows, &t_gd, 2 * bwd_n_blk * d)?;
                    b2_compare_print(&drv, "expert_bwd_gu_rows", bi as i64, &b1_bufs.gu_rows, &t_gu, 2 * bwd_n_blk * inter)?;
                    b2_compare_print(&drv, "expert_bwd_hq_rows", bi as i64, &b1_bufs.hq_rows, &t_hq, 2 * bwd_n_blk * inter)?;
                }
                if compare {
                    drv.synchronize()?;
                    let (ru, cu) = rel_l2_cos(&drv.dtoh_copy(d_grad_up)?, &drv.dtoh_copy(&gc_up)?);
                    let (rd, cd) = rel_l2_cos(&drv.dtoh_copy(d_grad_down)?, &drv.dtoh_copy(&gc_down)?);
                    let mism = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    let dcm = mism(&drv.dtoh_copy(cur_dc)?, &drv.dtoh_copy(&gc_dc)?);
                    let gtm = mism(&drv.dtoh_copy(&d_gate_diff)?, &drv.dtoh_copy(&gc_gate)?);
                    let starts = drv.dtoh_copy(&b1_bufs.starts)?;
                    let used = starts.windows(2).filter(|w| w[1] > w[0]).count();
                    println!(
                        "[GRAD-COMPARE] step={} block={bi} grad_up rel_l2={ru:.3e} cos={cu:.9} | grad_down rel_l2={rd:.3e} cos={cd:.9} | \
                         d_carrier bit mismatches={dcm}/{} | d_gate_diff bit mismatches={gtm}/{bwd_n_blk} | routes={} experts_used={used}",
                        GC_STEP.load(Ordering::Relaxed), bwd_n_blk * d, starts[ne]
                    );
                }
            } else {
                unsafe {
                    drv.launch(kernels.experts_bwd, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut ebwd_params)?;
                }
            }
            }

            // UORL v5/v8 hypersphere-tangent backward through mid-block Centered-RMSNorm
            let mut exp_norm_bwd_params = [
                bwd_exp_normed_ptr,
                cur_dc.as_param(),
                arg_ptr(&mut bwd_n_blk_i32),
                arg_ptr(&mut d_i32),
            ];
            if gcfg.norm_true_scale {
                // P1: same projection, scaled by 256 / rms(x_norm + conv + mix) recorded in the forward.
                let mut inscale_params = [
                    bwd_exp_normed_ptr,
                    bwd_rms_mid_ptr,
                    cur_dc.as_param(),
                    arg_ptr(&mut bwd_n_blk_i32),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(kernels.rmsnorm_bwd_inscale, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut inscale_params)?;
                }
                if gcfg.mid_norm_penalty > 0.0 {
                    // D97: d(lambda * max(0, 1 - r/256)^2)/d(v/256) = -2 lambda (1 - r/256) y / d, y = unit-RMS
                    // direction of the mid-norm input (= of its normed output), added per row.
                    let mut coef = 2.0f32 * gcfg.mid_norm_penalty / (d as f32);
                    let mut pen_params = [
                        bwd_exp_normed_ptr,
                        bwd_rms_mid_ptr,
                        cur_dc.as_param(),
                        arg_ptr(&mut coef),
                        arg_ptr(&mut bwd_n_blk_i32),
                        arg_ptr(&mut d_i32),
                    ];
                    unsafe {
                        drv.launch(kernels.d97_midnorm_bwd, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut pen_params)?;
                    }
                }
            } else {
                unsafe {
                    drv.launch(kernels.centered_rmsnorm_bwd, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut exp_norm_bwd_params)?;
                }
            }

            if !gcfg.freeze_blocks && !wg_pending && !moe_2i2i {
                let rgrad_params = [
                    bwd_act_i8_ptr,
                    bwd_expert_ids_ptr,
                    d_gate_diff.as_param(),
                    d_grad_wgate.as_param(),
                    arg_ptr(&mut bwd_n_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut ne_i32),
                ];
                if !b2_buckets {
                    let mut p = rgrad_params;
                    unsafe {
                        drv.launch(kernels.h4_router_grad, (ne as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
                    }
                }
                if b2_buckets && gc_now {
                    let mut po = rgrad_params;
                    po[3] = gc2_out.as_param();
                    unsafe {
                        drv.launch(kernels.h4_router_grad, (ne as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                    }
                }
                // B2(a): the same sums over each expert's own routes only (the buckets built above for this block).
                let mut rb_params = [
                    bwd_act_i8_ptr,
                    bwd_expert_ids_ptr,
                    d_gate_diff.as_param(),
                    b1_bufs.perm.as_param(),
                    b1_bufs.starts.as_param(),
                    d_grad_wgate.as_param(),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut ne_i32),
                ];
                if b2_buckets {
                    unsafe {
                        drv.launch(kernels.router_grad_bucketed, (ne as u32, 1, 1), (256, 1, 1), 0, &mut rb_params)?;
                    }
                }
                if b2_buckets && gc_now {
                    b2_compare_print(&drv, "router", bi as i64, d_grad_wgate, &gc2_out, ne * d)?;
                }

            }

            let mut sh_bwd_params = [
                gb.saved_normed.as_param(),
                gb.saved_v_proj.as_param(),
                gb.saved_kq_sh.as_param(),
                gb.saved_sh_basis.as_param(),
                if kernels.mem_mode >= 5 { gb.saved_hmem_q18.as_param() } else { gb.saved_hmem.as_param() },
                gb.w_conv.as_param(),
                gb.w_sh_out.as_param(),
                cur_dc.as_param(),
                d_dq_proj.as_param(),
                d_dk_proj.as_param(),
                d_dv_proj.as_param(),
                d_grad_w_conv.as_param(),
                d_grad_sh_out.as_param(),
                d_grad_sh_q.as_param(),
                d_grad_sh_k.as_param(),
                arg_ptr(&mut b_i32),
                arg_ptr(&mut t_blk_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut nh_i32),
            ];
            if gcfg.carrier_exact_bwd {
                // P1: exact temporal-mixer backward (conv factor 1.0, clamp masks, fuse counts on diag steps).
                let mut slot_i = bi as i32;
                let fuse_param = if diag_now { d_fuse_cnt.as_param() } else { null_param(&null_ptr) };
                let mut exact_params = [
                    gb.saved_normed.as_param(),
                    gb.saved_v_proj.as_param(),
                    gb.saved_kq_sh.as_param(),
                    gb.saved_sh_basis.as_param(),
                    if kernels.mem_mode >= 5 { gb.saved_hmem_q18.as_param() } else { gb.saved_hmem.as_param() },
                    gb.w_conv.as_param(),
                    gb.w_sh_out.as_param(),
                    cur_dc.as_param(),
                    d_dq_proj.as_param(),
                    d_dk_proj.as_param(),
                    d_dv_proj.as_param(),
                    d_grad_w_conv.as_param(),
                    d_grad_sh_out.as_param(),
                    d_grad_sh_q.as_param(),
                    d_grad_sh_k.as_param(),
                    fuse_param,
                    arg_ptr(&mut slot_i),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut nh_i32),
                ];
                if let (Some(_), Some((_, _, ref mut s3_sc))) = (&p13_kernels, &mut s3_native_state) {
                    let mut dc_cnt = (bwd_n_blk * d) as i64;
                    let mut cp_params = [cur_dc.as_param(), s3_sc.dc_in.as_param(), arg_ptr(&mut dc_cnt)];
                    unsafe {
                        drv.launch(kernels.s3a_copy_i32, ((bwd_n_blk * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut cp_params)?;
                    }
                }
                if b3_m10 {
                    if gc_now && !surprise_compacted {
                        drv.htod_copy_into(&drv.dtoh_copy(cur_dc)?, &mut gc_b3_dc)?;
                        let mut tr_params = [
                            gb.saved_hmem_q18.as_param(),
                            gc_b3_hmem_strided.as_param(),
                            arg_ptr(&mut b_i32),
                            arg_ptr(&mut t_blk_i32),
                            arg_ptr(&mut d_i32),
                            arg_ptr(&mut nh_i32),
                        ];
                        unsafe {
                            drv.launch(
                                kernels.b3_hmem_coalesced_to_strided,
                                ((n_blk * d * shm).div_ceil(256) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &mut tr_params,
                            )?;
                        }
                        drv.zero_buf(&mut gc_b3_gw_conv)?;
                        drv.zero_buf(&mut gc_b3_gw_shout)?;
                        drv.zero_buf(&mut gc_b3_gw_shq)?;
                        drv.zero_buf(&mut gc_b3_gw_shk)?;
                        drv.zero_buf(&mut gc_b3_fuse)?;
                        drv.zero_buf(&mut gc_b3_gt4)?;
                        let mut slot_zero = 0i32;
                        let mut mm = kernels.mem_mode;
                        let mut old_bwd_params = vec![
                            gb.saved_normed.as_param(),
                            gb.saved_v_proj.as_param(),
                            gb.saved_kq_sh.as_param(),
                            gb.saved_sh_basis.as_param(),
                            gc_b3_hmem_strided.as_param(),
                            gb.w_conv.as_param(),
                            gb.w_sh_out.as_param(),
                            gc_b3_dc.as_param(),
                            gc_b3_dq.as_param(),
                            gc_b3_dk.as_param(),
                            gc_b3_dv.as_param(),
                            gc_b3_gw_conv.as_param(),
                            gc_b3_gw_shout.as_param(),
                            gc_b3_gw_shq.as_param(),
                            gc_b3_gw_shk.as_param(),
                            if diag_now { gc_b3_fuse.as_param() } else { null_param(&null_ptr) },
                            arg_ptr(&mut slot_zero),
                            arg_ptr(&mut b_i32),
                            arg_ptr(&mut t_blk_i32),
                            arg_ptr(&mut d_i32),
                            arg_ptr(&mut nh_i32),
                            gb.saved_kq_r.as_param(),
                            arg_ptr(&mut mm),
                            if diag_now { gc_b3_gt4.as_param() } else { null_param(&null_ptr) },
                        ];
                        let (grid, block) = qkn_launch_dims(gcfg.batch, d, nh);
                        unsafe {
                            drv.launch(kernels.hopf_qkn_bwd, grid, block, 0, &mut old_bwd_params)?;
                        }
                    }

                    if let (true, Some(ref mut sc)) = (blk_compact, &mut surprise_sc) {
                        let mut b3_scan_win_params = [
                            gb.saved_normed.as_param(),
                            gb.saved_v_proj.as_param(),
                            gb.saved_kq_sh.as_param(),
                            gb.saved_beta_q8.as_param(),
                            gb.saved_hmem_q18.as_param(),
                            gb.w_conv.as_param(),
                            gb.w_sh_out.as_param(),
                            cur_dc.as_param(),
                            d_dv_proj.as_param(),
                            d_bwd_kq_part.as_param(),
                            d_bwd_db_part.as_param(),
                            d_grad_w_conv.as_param(),
                            d_grad_sh_out.as_param(),
                            fuse_param,
                            if diag_now { d_dhmem_gt4.as_param() } else { null_param(&null_ptr) },
                            arg_ptr(&mut slot_i),
                            sc.d_win_ids.as_param(),
                            arg_ptr(&mut bwd_b_i32),
                            arg_ptr(&mut bwd_t_i32),
                            arg_ptr(&mut b_i32),
                            arg_ptr(&mut t_blk_i32),
                            arg_ptr(&mut d_i32),
                            arg_ptr(&mut nh_i32),
                        ];
                        unsafe {
                            drv.launch(
                                kernels.hopf_m10_bwd_scan_win,
                                (bwd_k_win as u32, nh as u32, warps_per_head as u32),
                                (32, 1, 1),
                                0,
                                &mut b3_scan_win_params,
                            )?;
                        }
                    } else if chunk_scan_on && (t_blk_i32 as usize) > chunk_scan_w && (t_blk_i32 as usize) % chunk_scan_w == 0 {
                        let c_blk = (t_blk_i32 as usize) / chunk_scan_w;
                        let bc_blk = (b_i32 as usize) * c_blk;
                        let mut w_i32 = chunk_scan_w as i32;
                        let mut c_i32 = c_blk as i32;
                        let mut p_mat = [
                            gb.saved_kq_sh.as_param(),
                            gb.saved_beta_q8.as_param(),
                            d_chunk_m.as_param(),
                            arg_ptr(&mut b_i32),
                            arg_ptr(&mut t_blk_i32),
                            arg_ptr(&mut w_i32),
                            arg_ptr(&mut nh_i32),
                        ];
                        let mut p_p1 = [
                            gb.saved_normed.as_param(),
                            gb.saved_v_proj.as_param(),
                            gb.saved_kq_sh.as_param(),
                            gb.saved_beta_q8.as_param(),
                            gb.saved_hmem_q18.as_param(),
                            gb.w_conv.as_param(),
                            gb.w_sh_out.as_param(),
                            cur_dc.as_param(),
                            d_chunk_loc.as_param(),
                            d_chunk_tail.as_param(),
                            arg_ptr(&mut b_i32),
                            arg_ptr(&mut t_blk_i32),
                            arg_ptr(&mut w_i32),
                            arg_ptr(&mut d_i32),
                            arg_ptr(&mut nh_i32),
                        ];
                        let mut p_pre = [
                            d_chunk_m.as_param(),
                            d_chunk_loc.as_param(),
                            d_chunk_init.as_param(),
                            arg_ptr(&mut b_i32),
                            arg_ptr(&mut c_i32),
                            arg_ptr(&mut d_i32),
                            arg_ptr(&mut nh_i32),
                        ];
                        let mut p_p2 = [
                            gb.saved_normed.as_param(),
                            gb.saved_v_proj.as_param(),
                            gb.saved_kq_sh.as_param(),
                            gb.saved_beta_q8.as_param(),
                            gb.saved_hmem_q18.as_param(),
                            gb.w_conv.as_param(),
                            gb.w_sh_out.as_param(),
                            cur_dc.as_param(),
                            d_dv_proj.as_param(),
                            d_bwd_kq_part.as_param(),
                            d_bwd_db_part.as_param(),
                            d_grad_w_conv.as_param(),
                            d_grad_sh_out.as_param(),
                            fuse_param,
                            if diag_now { d_dhmem_gt4.as_param() } else { null_param(&null_ptr) },
                            d_chunk_init.as_param(),
                            d_chunk_tail.as_param(),
                            arg_ptr(&mut slot_i),
                            arg_ptr(&mut b_i32),
                            arg_ptr(&mut t_blk_i32),
                            arg_ptr(&mut w_i32),
                            arg_ptr(&mut d_i32),
                            arg_ptr(&mut nh_i32),
                        ];
                        unsafe {
                            drv.launch(kernels.hopf_m10_chunk_bwd_mat, (bc_blk as u32, nh as u32, 1), (16, 16, 1), 0, &mut p_mat)?;
                            drv.launch(kernels.hopf_m10_chunk_bwd_pass1, (bc_blk as u32, nh as u32, warps_per_head as u32), (32, 1, 1), 0, &mut p_p1)?;
                            drv.launch(kernels.hopf_m10_chunk_bwd_prefix, (b_i32 as u32, nh as u32, warps_per_head as u32), (32, 1, 1), 0, &mut p_pre)?;
                            drv.launch(kernels.hopf_m10_chunk_bwd_pass2, (bc_blk as u32, nh as u32, warps_per_head as u32), (32, 1, 1), 0, &mut p_p2)?;
                        }
                    } else {
                        let mut b3_scan_params = [
                            gb.saved_normed.as_param(),
                            gb.saved_v_proj.as_param(),
                            gb.saved_kq_sh.as_param(),
                            gb.saved_beta_q8.as_param(),
                            gb.saved_hmem_q18.as_param(),
                            gb.w_conv.as_param(),
                            gb.w_sh_out.as_param(),
                            cur_dc.as_param(),
                            d_dv_proj.as_param(),
                            d_bwd_kq_part.as_param(),
                            d_bwd_db_part.as_param(),
                            d_grad_w_conv.as_param(),
                            d_grad_sh_out.as_param(),
                            fuse_param,
                            if diag_now { d_dhmem_gt4.as_param() } else { null_param(&null_ptr) },
                            arg_ptr(&mut slot_i),
                            arg_ptr(&mut b_i32),
                            arg_ptr(&mut t_blk_i32),
                            arg_ptr(&mut d_i32),
                            arg_ptr(&mut nh_i32),
                        ];
                        unsafe {
                            drv.launch(
                                kernels.hopf_m10_bwd_scan,
                                (gcfg.batch as u32, nh as u32, warps_per_head as u32),
                                (32, 1, 1),
                                0,
                                &mut b3_scan_params,
                            )?;
                        }
                    }

                    let mut b3_post_params = [
                        d_bwd_kq_part.as_param(),
                        d_bwd_db_part.as_param(),
                        bwd_kq_sh_ptr,
                        bwd_kq_r_ptr,
                        d_dq_proj.as_param(),
                        d_dk_proj.as_param(),
                        fuse_param,
                        arg_ptr(&mut slot_i),
                        arg_ptr(&mut bwd_b_i32),
                        arg_ptr(&mut bwd_t_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut nh_i32),
                    ];
                    unsafe {
                        drv.launch(
                            kernels.hopf_m10_bwd_kq_post,
                            ((bwd_n_blk * nh).div_ceil(8) as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            &mut b3_post_params,
                        )?;
                    }

                    let mut b3_bias_params = [
                        d_dq_proj.as_param(),
                        d_grad_sh_q.as_param(),
                        arg_ptr(&mut bwd_b_i32),
                        arg_ptr(&mut bwd_t_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut nh_i32),
                    ];
                    unsafe {
                        drv.launch(
                            kernels.hopf_m10_bwd_bias,
                            (bwd_b_i32 as u32, nh as u32, 1),
                            (32, 1, 1),
                            0,
                            &mut b3_bias_params,
                        )?;
                    }

                    if gc_now && !surprise_compacted {
                        b3_compare_bits_f32(&drv, "bwd_dcarrier", bi, cur_dc, &gc_b3_dc, n_blk * d)?;
                        b3_compare_bits_f32(&drv, "bwd_dv", bi, &d_dv_proj, &gc_b3_dv, n_blk * d)?;
                        b3_compare_bits_f32(&drv, "bwd_dq", bi, &d_dq_proj, &gc_b3_dq, n_blk * qk_dim)?;
                        b3_compare_bits_f32(&drv, "bwd_dk", bi, &d_dk_proj, &gc_b3_dk, n_blk * qk_dim)?;
                        b3_compare_bits_f32(&drv, "bwd_grad_w_conv", bi, d_grad_w_conv, &gc_b3_gw_conv, CONV_TAPS * d)?;
                        b3_compare_bits_f32(&drv, "bwd_grad_w_sh_out", bi, d_grad_sh_out, &gc_b3_gw_shout, d)?;
                        b3_compare_bits_f32(&drv, "bwd_grad_w_sh_q", bi, d_grad_sh_q, &gc_b3_gw_shq, qk_dim * SPHERICAL_HARMONICS_L4)?;
                        if diag_now {
                            drv.synchronize()?;
                            let f_new = drv.dtoh_copy(&d_fuse_cnt)?;
                            let f_old = drv.dtoh_copy(&gc_b3_fuse)?;
                            b3_compare_u32_slice("bwd_fuse_counts", bi, &f_new[bi * 4..(bi + 1) * 4], &f_old[0..4]);
                            let g_new = drv.dtoh_copy(&d_dhmem_gt4)?;
                            let g_old = drv.dtoh_copy(&gc_b3_gt4)?;
                            b3_compare_u32_slice("bwd_dhmem_gt4", bi, &g_new[bi..bi + 1], &g_old[0..1]);
                        }
                    }
                } else if kernels.mem_mode != 0 {
                    let mut mm = kernels.mem_mode;
                    let mut qkn_params: Vec<*mut c_void> = exact_params.to_vec();
                    qkn_params.push(gb.saved_kq_r.as_param());
                    qkn_params.push(arg_ptr(&mut mm));
                    qkn_params.push(if diag_now { d_dhmem_gt4.as_param() } else { null_param(&null_ptr) });
                    let (grid, block) = qkn_launch_dims(gcfg.batch, d, nh);
                    unsafe {
                        drv.launch(kernels.hopf_qkn_bwd, grid, block, 0, &mut qkn_params)?;
                    }
                } else {
                    unsafe {
                        drv.launch(kernels.hopf_sh_bwd_exact, (gcfg.batch as u32, 1, 1), (d as u32, 1, 1), 0, &mut exact_params)?;
                    }
                }
            } else {
                unsafe {
                    drv.launch(kernels.hopf_sh_bwd, (gcfg.batch as u32, 1, 1), (d as u32, 1, 1), 0, &mut sh_bwd_params)?;
                }
            }

            if let (Some(pk), Some((ref mut tbl, ref mut s3_blks, ref mut s3_sc))) = (&p13_kernels, &mut s3_native_state) {
                unsafe {
                    if tbl.s3_primary {
                        if let (true, Some(ref mut sc)) = (blk_compact, &mut surprise_sc) {
                            launch_s3_primary_bwd_win(
                                &drv, pk, tbl, &mut s3_blks[bi], s3_sc,
                                gb.saved_normed.as_param(), gb.saved_v_proj.as_param(),
                                d_dq_proj.as_param(), d_dv_proj.as_param(),
                                sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len,
                                gcfg.batch, t_blk, d, qk_dim, nh,
                            )?;
                        } else {
                            launch_s3_primary_bwd(
                                &drv, pk, tbl, &mut s3_blks[bi], s3_sc,
                                gb.saved_normed.as_param(), gb.saved_v_proj.as_param(),
                                d_dq_proj.as_param(), d_dv_proj.as_param(),
                                gcfg.batch, t_blk, d, qk_dim, nh,
                            )?;
                        }
                    } else {
                        let cur_dc_ptr = cur_dc.as_param();
                        launch_s3_native_bwd(
                            &drv, pk, tbl, &mut s3_blks[bi], s3_sc,
                            gb.saved_normed.as_param(), gb.saved_v_proj.as_param(),
                            cur_dc_ptr, d_dk_proj.as_param(), d_dv_proj.as_param(),
                            gcfg.batch, t_blk, d, nh,
                        )?;
                    }
                }
            }

            // Exact UORL v8 backward through content-addressed 2-bit W_q, W_k, & W_v into d_dcarrier!
            let qk_bwd_dc_params = [
                d_dq_proj.as_param(),
                d_dk_proj.as_param(),
                gb.wq_pos.as_param(),
                gb.wq_neg.as_param(),
                gb.wq_scale.as_param(),
                gb.wk_pos.as_param(),
                gb.wk_neg.as_param(),
                gb.wk_scale.as_param(),
                cur_dc.as_param(),
                arg_ptr(&mut bwd_n_blk_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut qk_i32),
            ];
            unsafe {
                if let Some(pk) = p13_tc {
                    let ref_dc = if gc_now {
                        drv.synchronize()?;
                        let mut t_dc = drv.htod_copy(&drv.dtoh_copy(cur_dc)?)?;
                        let mut po = qk_bwd_dc_params;
                        po[8] = t_dc.as_param();
                        drv.launch(kernels.qk_proj_bwd_add, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                        Some(t_dc)
                    } else {
                        None
                    };
                    let mut p_qk = [
                        d_dq_proj.as_param(), d_dk_proj.as_param(),
                        gb.wq_pos.as_param(), gb.wq_neg.as_param(), gb.wq_scale.as_param(),
                        gb.wk_pos.as_param(), gb.wk_neg.as_param(), gb.wk_scale.as_param(),
                        cur_dc.as_param(), arg_ptr(&mut bwd_n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut qk_i32),
                    ];
                    drv.launch(pk.tc_qk_bwd_add, (bwd_n_blk.div_ceil(32) as u32, d.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut p_qk)?;
                    if let Some(t_dc) = ref_dc {
                        b2_compare_print(&drv, "tc_qk_dcarrier", bi as i64, cur_dc, &t_dc, bwd_n_blk * d)?;
                    }
                } else if b2_qkv_tok {
                    launch_b2_pair(
                        &drv, gc_now, "qk_dcarrier", bi, kernels.qk_proj_bwd_add, bwd_n_blk, kernels.qk_proj_bwd_add_tok,
                        bwd_n_blk.div_ceil(B2_TOK), 256, &qk_bwd_dc_params, &[(8, cur_dc)],
                    )?;
                } else {
                    let mut po = qk_bwd_dc_params;
                    drv.launch(kernels.qk_proj_bwd_add, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                }
            }

            let v_bwd_dc_params = [
                d_dv_proj.as_param(),
                gb.wv_pos.as_param(),
                gb.wv_neg.as_param(),
                gb.wv_scale.as_param(),
                cur_dc.as_param(),
                arg_ptr(&mut bwd_n_blk_i32),
                arg_ptr(&mut d_i32),
            ];
            unsafe {
                if let Some(pk) = p13_tc {
                    let ref_dc = if gc_now {
                        drv.synchronize()?;
                        let mut t_dc = drv.htod_copy(&drv.dtoh_copy(cur_dc)?)?;
                        let mut po = v_bwd_dc_params;
                        po[4] = t_dc.as_param();
                        drv.launch(kernels.v_proj_bwd_add, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                        Some(t_dc)
                    } else {
                        None
                    };
                    let mut p_v = [
                        d_dv_proj.as_param(),
                        gb.wv_pos.as_param(), gb.wv_neg.as_param(), gb.wv_scale.as_param(),
                        cur_dc.as_param(), arg_ptr(&mut bwd_n_blk_i32), arg_ptr(&mut d_i32),
                    ];
                    drv.launch(pk.tc_v_bwd_add, (bwd_n_blk.div_ceil(32) as u32, d.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut p_v)?;
                    if let Some(t_dc) = ref_dc {
                        b2_compare_print(&drv, "tc_v_dcarrier", bi as i64, cur_dc, &t_dc, bwd_n_blk * d)?;
                    }
                } else if b2_qkv_tok {
                    launch_b2_pair(
                        &drv, gc_now, "v_dcarrier", bi, kernels.v_proj_bwd_add, bwd_n_blk, kernels.v_proj_bwd_add_tok,
                        bwd_n_blk.div_ceil(B2_TOK), 256, &v_bwd_dc_params, &[(4, cur_dc)],
                    )?;
                } else {
                    let mut po = v_bwd_dc_params;
                    drv.launch(kernels.v_proj_bwd_add, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                }
            }

            // UORL v5/v8 hypersphere-tangent backward through pre-block Centered-RMSNorm (keeps embed_rms steady!)
            let mut sh_norm_bwd_params = [
                bwd_normed_ptr,
                cur_dc.as_param(),
                arg_ptr(&mut bwd_n_blk_i32),
                arg_ptr(&mut d_i32),
            ];
            if gcfg.norm_true_scale {
                // P1: same projection, scaled by 256 / rms(residual carrier entering the block).
                let mut inscale_params = [
                    bwd_normed_ptr,
                    bwd_rms_pre_ptr,
                    cur_dc.as_param(),
                    arg_ptr(&mut bwd_n_blk_i32),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(kernels.rmsnorm_bwd_inscale, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut inscale_params)?;
                }
            } else {
                unsafe {
                    drv.launch(kernels.centered_rmsnorm_bwd, (bwd_n_blk as u32, 1, 1), (256, 1, 1), 0, &mut sh_norm_bwd_params)?;
                }
            }

            if !gcfg.freeze_blocks {
                // Live W_q rows only: none for V11-B (tied keys), the num_heads gate rows for V11-C.
                if gb.wq_rows > 0 {
                    let wq_g_params = [
                        d_dq_proj.as_param(),
                        bwd_pre_act_i8_ptr,
                        d_grad_wq.as_param(),
                        arg_ptr(&mut bwd_n_blk_i32),
                        arg_ptr(&mut d_i32),
                        arg_ptr(&mut qk_i32),
                    ];
                    if gc_now {
                        let mut po = wq_g_params;
                        po[2] = gc2_out.as_param();
                        unsafe {
                            drv.launch(kernels.ro_proj_grad, (gb.wq_rows as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                        }
                    }
                    unsafe {
                        launch_seqred_proj(&drv, &kernels, p13_tc, d_dq_proj.as_param(), bwd_pre_act_i8_ptr, d_grad_wq, bwd_n_blk, d, qk_dim, gb.wq_rows)?;
                    }
                    if gc_now {
                        b2_compare_print(&drv, "wq", bi as i64, d_grad_wq, &gc2_out, gb.wq_rows * d)?;
                    }
                }

                let wk_g_params = [
                    d_dk_proj.as_param(),
                    bwd_pre_act_i8_ptr,
                    d_grad_wk.as_param(),
                    arg_ptr(&mut bwd_n_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut qk_i32),
                ];
                if gc_now {
                    let mut po = wk_g_params;
                    po[2] = gc2_out.as_param();
                    unsafe {
                        drv.launch(kernels.ro_proj_grad, (qk_dim as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                    }
                }
                unsafe {
                    launch_seqred_proj(&drv, &kernels, p13_tc, d_dk_proj.as_param(), bwd_pre_act_i8_ptr, d_grad_wk, bwd_n_blk, d, qk_dim, qk_dim)?;
                }
                if gc_now {
                    b2_compare_print(&drv, "wk", bi as i64, d_grad_wk, &gc2_out, qk_dim * d)?;
                }

                let wv_g_params = [
                    d_dv_proj.as_param(),
                    bwd_pre_act_i8_ptr,
                    d_grad_wv.as_param(),
                    arg_ptr(&mut bwd_n_blk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut d_i32),
                ];
                if gc_now {
                    let mut po = wv_g_params;
                    po[2] = gc2_out.as_param();
                    unsafe {
                        drv.launch(kernels.ro_proj_grad, (d as u32, 1, 1), (256, 1, 1), 0, &mut po)?;
                    }
                }
                unsafe {
                    launch_seqred_proj(&drv, &kernels, p13_tc, d_dv_proj.as_param(), bwd_pre_act_i8_ptr, d_grad_wv, bwd_n_blk, d, d, d)?;
                }
                if gc_now {
                    b2_compare_print(&drv, "wv", bi as i64, d_grad_wv, &gc2_out, d * d)?;
                }

            }

            if s3a_active && bi == s3_state.s3a_split && s3_state.s3a_k_max > 0 {
                let mut kmax_i = s3_state.s3a_k_max as i32;
                let mut gb_params = [
                    d_dcarrier.as_param(),
                    s3_state.s3a_sub_dc.as_param(),
                    s3_state.s3a_idx.as_param(),
                    s3_state.s3a_counts.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut kmax_i),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(kernels.s3a_gather_bwd_add, ((gcfg.batch * s3_state.s3a_k_max) as u32, 1, 1), (256, 1, 1), 0, &mut gb_params)?;
                }
            }
            if s3b_active && bi == s3_state.s3b_n_low {
                if let Some(ref mut cl06) = s3_state.cl06 {
                    unsafe {
                        cl06.launch_bwd(&drv, &kernels, &mut s3_state.s3b_up_dc, gcfg.batch * s3_state.t_up, d)?;
                    }
                }
                let mut st_i = s3_state.s3b_stride as i32;
                let mut pb_params = [
                    s3_state.s3b_lower_dc.as_param(),
                    s3_state.s3b_up_dc.as_param(),
                    d_dcarrier.as_param(),
                    arg_ptr(&mut b_i32),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut st_i),
                    arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(kernels.s3b_chunk_pool_bwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pb_params)?;
                }
                if surprise_compacted {
                    if let (Some(pk), Some(ref mut sc)) = (&p13_kernels, &mut surprise_sc) {
                        unsafe {
                            launch_compact_win_raw(&drv, pk.compact_win_f32, d_dcarrier.as_param(), d_c_dcarrier.as_param(), sc.d_win_ids.as_param(), bwd_k_win, bwd_win_len, d)?;
                        }
                    }
                }
            }
        }

        if wg_pending {
            drv.stream_wait_event(null_mut(), &ev_wg_done)?;
        }

        let emb_dc: &mut DeviceBuf<'_, f32> = if surprise_compacted { &mut d_c_dcarrier } else { &mut d_dcarrier };
        if diag_now {
            // Read-only: carrier gradient reaching the embedding (slot nb).
            let mut sl = nb as i32;
            launch_sumsq(&drv, &kernels, emb_dc, 1.0, &mut d_car_sq, &mut sl)?;
            launch_absmax(&drv, &kernels, emb_dc, 1.0, 3.999, &mut d_car_max, &mut d_car_cnt, nb as i32)?;
        }
        // --- EMBEDDING BACKWARD + SPARSE-SAFE ADAMW COMMIT ---
        let mut ebwd_sc_params = [
            bwd_tokens_ptr,
            emb_dc.as_param(),
            d_grad_embed.as_param(),
            arg_ptr(&mut bwd_n_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut vocab_i32),
        ];
        unsafe {
            drv.launch(kernels.embed_bwd, (bwd_n_tok as u32, 1, 1), (d.min(256) as u32, 1, 1), 0, &mut ebwd_sc_params)?;
        }

        if let Some(out) = grad_dump.as_deref_mut() {
            if step == 1 {
                drv.synchronize()?;
                out.push(("voc".to_string(), drv.dtoh_copy(&d_grad_voc)?));
                out.push(("voc_bias".to_string(), drv.dtoh_copy(&d_grad_voc_bias)?));
                out.push(("ro".to_string(), drv.dtoh_copy(&d_grad_ro)?));
                out.push(("embed".to_string(), drv.dtoh_copy(&d_grad_embed)?));
                for (bi, bg) in blk_grads.iter().enumerate() {
                    for (name, b) in [
                        ("shared_up", &bg.shared_up), ("shared_dn", &bg.shared_dn), ("wgate", &bg.wgate),
                        ("up", &bg.up), ("down", &bg.down), ("wq", &bg.wq), ("wk", &bg.wk), ("wv", &bg.wv),
                        ("w_conv", &bg.w_conv), ("sh_out", &bg.sh_out), ("sh_q", &bg.sh_q), ("sh_k", &bg.sh_k),
                    ] {
                        out.push((format!("blk[{bi}].{name}"), drv.dtoh_copy(b)?));
                    }
                }
                if let Some((_, ref s3_blks, _)) = s3_native_state {
                    for (bi, sb) in s3_blks.iter().enumerate() {
                        for (name, b) in [
                            ("grad_gains", &sb.grad_gains), ("grad_class", &sb.grad_class),
                            ("grad_omega_head", &sb.grad_omega_head), ("grad_w_rotor_p13", &sb.grad_w_rotor_p13),
                            ("grad_gate_s3", &sb.grad_gate_s3),
                        ] {
                            out.push((format!("s3_blks[{bi}].{name}"), drv.dtoh_copy(b)?));
                        }
                    }
                }
                if let Some((_, ref m_blks, _)) = moe_state {
                    for (bi, mb) in m_blks.iter().enumerate() {
                        out.push((format!("m_blks[{bi}].grad_r1"), drv.dtoh_copy(&mb.grad_r1)?));
                        out.push((format!("m_blks[{bi}].grad_r2"), drv.dtoh_copy(&mb.grad_r2)?));
                    }
                }
                return Ok(());
            }
        }

        // --- P0: every gradient is computed above; no weight has been committed yet this step. ---
        // Global gradient-norm clip: norm over the effective gradients (raw * per-group 1/tokens)
        // of every parameter group that is committed below. Deterministic: per-CTA partials,
        // summed on the host in a fixed order.
        let mut inv_exp_tok = ((ne as f32) / 2.0).sqrt() / (bwd_active_tokens as f32);
        let mut clip_scale = 1.0f32;
        if gcfg.clip_norm > 0.0 {
            let it = inv_tok_arg;
            let ie = inv_exp_tok;
            let mut slot = 0i32;
            let (parts, gnorm) = if let (false, Some(pk)) = (diag_now, p13_kernels.as_ref()) {
                if !sumsq_meta_ready {
                    sumsq_ptrs_h.clear();
                    sumsq_lens_h.clear();
                    sumsq_ptrs_h.push(d_grad_voc.ptr); sumsq_lens_h.push(d_grad_voc.len as i32);
                    sumsq_ptrs_h.push(d_grad_voc_bias.ptr); sumsq_lens_h.push(d_grad_voc_bias.len as i32);
                    sumsq_ptrs_h.push(d_grad_ro.ptr); sumsq_lens_h.push(d_grad_ro.len as i32);
                    sumsq_ptrs_h.push(d_grad_embed.ptr); sumsq_lens_h.push(d_grad_embed.len as i32);
                    if !gcfg.freeze_blocks {
                        for bg in blk_grads.iter() {
                            sumsq_ptrs_h.push(bg.shared_up.ptr); sumsq_lens_h.push(bg.shared_up.len as i32);
                            sumsq_ptrs_h.push(bg.shared_dn.ptr); sumsq_lens_h.push(bg.shared_dn.len as i32);
                            sumsq_ptrs_h.push(bg.wgate.ptr); sumsq_lens_h.push(bg.wgate.len as i32);
                            sumsq_ptrs_h.push(bg.up.ptr); sumsq_lens_h.push(bg.up.len as i32);
                            sumsq_ptrs_h.push(bg.down.ptr); sumsq_lens_h.push(bg.down.len as i32);
                            sumsq_ptrs_h.push(bg.wq.ptr); sumsq_lens_h.push(bg.wq.len as i32);
                            sumsq_ptrs_h.push(bg.wk.ptr); sumsq_lens_h.push(bg.wk.len as i32);
                            sumsq_ptrs_h.push(bg.wv.ptr); sumsq_lens_h.push(bg.wv.len as i32);
                            sumsq_ptrs_h.push(bg.w_conv.ptr); sumsq_lens_h.push(bg.w_conv.len as i32);
                            sumsq_ptrs_h.push(bg.sh_out.ptr); sumsq_lens_h.push(bg.sh_out.len as i32);
                            sumsq_ptrs_h.push(bg.sh_q.ptr); sumsq_lens_h.push(bg.sh_q.len as i32);
                            sumsq_ptrs_h.push(bg.sh_k.ptr); sumsq_lens_h.push(bg.sh_k.len as i32);
                        }
                    }
                    if let Some(ref eng) = engram_state {
                        for s in &eng.sites {
                            sumsq_ptrs_h.push(s.wk_grad.ptr); sumsq_lens_h.push(s.wk_grad.len as i32);
                            sumsq_ptrs_h.push(s.wv_grad.ptr); sumsq_lens_h.push(s.wv_grad.len as i32);
                            sumsq_ptrs_h.push(s.tables_grad.ptr); sumsq_lens_h.push(s.tables_grad.len as i32);
                        }
                    }
                    drv.htod_copy_into(&sumsq_ptrs_h, &mut d_sumsq_ptrs)?;
                    drv.htod_copy_into(&sumsq_lens_h, &mut d_sumsq_lens)?;
                    sumsq_meta_ready = true;
                }
                sumsq_scales_h.clear();
                sumsq_scales_h.extend_from_slice(&[it, it, it, it]);
                if !gcfg.freeze_blocks {
                    for _ in 0..blk_grads.len() {
                        sumsq_scales_h.extend_from_slice(&[it, it, ie, ie, ie, it, it, it, it, it, it, it]);
                    }
                }
                if let Some(ref eng) = engram_state {
                    for _ in 0..eng.sites.len() {
                        sumsq_scales_h.extend_from_slice(&[it, it, it]);
                    }
                }
                drv.htod_copy_into(&sumsq_scales_h, &mut d_sumsq_scales)?;
                let mut nb_i = sumsq_ptrs_h.len() as i32;
                let mut pf = [
                    d_sumsq_ptrs.as_param(), d_sumsq_lens.as_param(), d_sumsq_scales.as_param(),
                    arg_ptr(&mut nb_i), d_sumsq_partial.as_param(),
                ];
                unsafe {
                    drv.launch(pk.grad_sumsq_fused, (512, 1, 1), (256, 1, 1), 0, &mut pf)?;
                }
                let parts64 = drv.dtoh_copy(&d_sumsq_partial)?;
                (Vec::new(), parts64.iter().sum::<f64>().sqrt())
            } else {
                launch_sumsq(&drv, &kernels, &mut d_grad_voc, it, &mut d_norm_partials, &mut slot)?;
                launch_sumsq(&drv, &kernels, &mut d_grad_voc_bias, it, &mut d_norm_partials, &mut slot)?;
                launch_sumsq(&drv, &kernels, &mut d_grad_ro, it, &mut d_norm_partials, &mut slot)?;
                launch_sumsq(&drv, &kernels, &mut d_grad_embed, it, &mut d_norm_partials, &mut slot)?;
                if !gcfg.freeze_blocks {
                    for bg in blk_grads.iter_mut() {
                        launch_sumsq(&drv, &kernels, &mut bg.shared_up, it, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.shared_dn, it, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.wgate, ie, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.up, ie, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.down, ie, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.wq, it, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.wk, it, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.wv, it, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.w_conv, it, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.sh_out, it, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.sh_q, it, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut bg.sh_k, it, &mut d_norm_partials, &mut slot)?;
                    }
                }
                if let Some(ref mut eng) = engram_state {
                    for s in &mut eng.sites {
                        launch_sumsq(&drv, &kernels, &mut s.wk_grad, it, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut s.wv_grad, it, &mut d_norm_partials, &mut slot)?;
                        launch_sumsq(&drv, &kernels, &mut s.tables_grad, it, &mut d_norm_partials, &mut slot)?;
                    }
                }
                let p = drv.dtoh_copy_prefix(&d_norm_partials, (slot as usize) * NORM_GRID)?;
                let g = p.iter().map(|&v| v as f64).sum::<f64>().sqrt();
                (p, g)
            };
            if !gnorm.is_finite() {
                return Err(format!("Non-finite global grad norm at step {step}").into());
            }
            if gnorm > gcfg.clip_norm as f64 {
                clip_scale = (gcfg.clip_norm as f64 / gnorm) as f32;
                clip_hits += 1;
            }
            gnorm_sum += gnorm;
            gnorm_max = gnorm_max.max(gnorm);
            gnorm_n += 1;

            if diag_now {
                // Read-only breakdown. Same buffers, scales and slot order as the norm above, so
                // each value is exactly what the AdamW kernel sees before its per-element +-2 clamp.
                let mut lens: Vec<usize> = Vec::with_capacity(slot as usize);
                let mut s = 0i32;
                for (b, sc) in [(&mut d_grad_voc, it), (&mut d_grad_voc_bias, it), (&mut d_grad_ro, it), (&mut d_grad_embed, it)] {
                    lens.push(b.len);
                    launch_absmax(&drv, &kernels, b, sc, 2.0, &mut d_diag_max, &mut d_diag_cnt, s)?;
                    s += 1;
                }
                if !gcfg.freeze_blocks {
                    for bg in blk_grads.iter_mut() {
                        let list = [
                            (&mut bg.shared_up, it), (&mut bg.shared_dn, it), (&mut bg.wgate, ie),
                            (&mut bg.up, ie), (&mut bg.down, ie), (&mut bg.wq, it), (&mut bg.wk, it),
                            (&mut bg.wv, it), (&mut bg.w_conv, it), (&mut bg.sh_out, it),
                            (&mut bg.sh_q, it), (&mut bg.sh_k, it),
                        ];
                        for (b, sc) in list {
                            lens.push(b.len);
                            launch_absmax(&drv, &kernels, b, sc, 2.0, &mut d_diag_max, &mut d_diag_cnt, s)?;
                            s += 1;
                        }
                    }
                }
                let ns = s as usize;
                let mx = drv.dtoh_copy_prefix(&d_diag_max, ns * NORM_GRID)?;
                let ct = drv.dtoh_copy_prefix(&d_diag_cnt, ns * NORM_GRID)?;
                let name_of = |s: usize| -> String {
                    if s < 4 { DIAG_HEAD_NAMES[s].to_string() } else { format!("b{}.{}", (s - 4) / 12, DIAG_BLOCK_NAMES[(s - 4) % 12]) }
                };
                let total_sq: f64 = parts.iter().map(|&v| v as f64).sum();
                let mut rows: Vec<(usize, f64, f32, u64)> = (0..ns)
                    .map(|s| { let (sq, m, c) = diag_slot(&parts, &mx, &ct, s); (s, sq, m, c) })
                    .collect();
                let clamp_total: u64 = rows.iter().map(|r| r.3).sum();
                let elem_total: usize = lens.iter().sum();
                println!(
                    "[DIAG  step={:5}] grad_norm={:.4} (after the per-group 1/active_tokens scale, before AdamW's per-element +-2 clamp; no clip applied) | elements AdamW clamps at +-2: {} of {} ({:.4}%)",
                    step, gnorm, clamp_total, elem_total, 100.0 * clamp_total as f64 / elem_total.max(1) as f64
                );
                // By tensor type, summed over blocks.
                let mut types: Vec<(String, f64, f32, u64, usize)> = Vec::new();
                for &(s, sq, m, c) in &rows {
                    let t = if s < 4 { DIAG_HEAD_NAMES[s] } else { DIAG_BLOCK_NAMES[(s - 4) % 12] };
                    match types.iter_mut().find(|x| x.0 == t) {
                        Some(x) => { x.1 += sq; x.2 = x.2.max(m); x.3 += c; x.4 += lens[s]; }
                        None => types.push((t.to_string(), sq, m, c, lens[s])),
                    }
                }
                types.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let fmt_t = |x: &(String, f64, f32, u64, usize)| {
                    format!("{} {:.1}% norm={:.3} max|g|={:.3} clamped={}/{}", x.0, 100.0 * x.1 / total_sq.max(1e-30), x.1.sqrt(), x.2, x.3, x.4)
                };
                println!(
                    "[DIAG  step={:5}] top tensor types by share of norm^2: {} || {} || {}",
                    step,
                    types.get(0).map(fmt_t).unwrap_or_default(),
                    types.get(1).map(fmt_t).unwrap_or_default(),
                    types.get(2).map(fmt_t).unwrap_or_default()
                );
                rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let fmt_r = |r: &(usize, f64, f32, u64)| {
                    format!("{} {:.1}% norm={:.3} max|g|={:.3} clamped={}/{}", name_of(r.0), 100.0 * r.1 / total_sq.max(1e-30), r.1.sqrt(), r.2, r.3, lens[r.0])
                };
                println!(
                    "[DIAG  step={:5}] top single tensors: {} || {} || {}",
                    step,
                    rows.get(0).map(fmt_r).unwrap_or_default(),
                    rows.get(1).map(fmt_r).unwrap_or_default(),
                    rows.get(2).map(fmt_r).unwrap_or_default()
                );
                // Carrier (activation) gradient d_dcarrier entering each block's output, then the embedding.
                let csq = drv.dtoh_copy(&d_car_sq)?;
                let cmx = drv.dtoh_copy(&d_car_max)?;
                let cct = drv.dtoh_copy(&d_car_cnt)?;
                let n_el = (n_tok * d) as f64;
                let mut parts_c = Vec::with_capacity(nb + 1);
                for k in (0..=nb).rev() {
                    let (sq, m, c) = diag_slot(&csq, &cmx, &cct, k);
                    let label = if k == nb { "into_embed".to_string() } else { format!("b{}", k) };
                    let blk_el = if k < nb { (block_n_tok[k].max(1) * d) as f64 } else { n_el };
                    parts_c.push(format!("{} rms={:.3e} max={:.3e} >3.999:{}", label, (sq / blk_el).sqrt(), m, c));
                }
                // Order: slot nb is measured last (after block 0), so print blocks nb-1..0 then embed.
                let mut ordered: Vec<String> = parts_c[1..].to_vec();
                ordered.push(parts_c[0].clone());
                println!("[DIAG  step={:5}] carrier grad d_dcarrier (raw, per element; block output, last block first): {}", step, ordered.join(" | "));

                // P1 diagnostics (read-only): forward clamp saturation, w_conv gain, true norm scales,
                // and +-4 fuse hits of the exact mixer backward. Last block first.
                let cs = drv.dtoh_copy(&d_clamp_stats)?;
                let mut sat_parts = Vec::with_capacity(nb);
                let mut wc_parts = Vec::with_capacity(nb);
                let mut ns_parts = Vec::with_capacity(nb);
                let mut fz_parts = Vec::with_capacity(nb);
                let fc = drv.dtoh_copy(&d_fuse_cnt)?;
                let scale_stats = |v: &[f32]| -> (f64, f64, f64) {
                    let mut sum = 0.0f64;
                    let mut lo = f64::INFINITY;
                    let mut hi = 0.0f64;
                    for &r in v {
                        let sc = 256.0 / (r.max(1.0) as f64);
                        sum += sc;
                        lo = lo.min(sc);
                        hi = hi.max(sc);
                    }
                    (sum / (v.len().max(1) as f64), lo, hi)
                };
                for k in (0..nb).rev() {
                    let blk_el = (block_n_tok[k].max(1) * d) as f64;
                    let blk_kq = (block_n_tok[k].max(1) * qk_dim) as f64;
                    let c = &cs[k * HOPF_CLAMP_STATS..(k + 1) * HOPF_CLAMP_STATS];
                    sat_parts.push(format!(
                        "b{} conv={:.2}% mix={:.2}% v={:.2}% k={:.2}% q={:.2}% xn={:.3}%",
                        k,
                        100.0 * c[0] as f64 / blk_el,
                        100.0 * c[1] as f64 / blk_el,
                        100.0 * c[2] as f64 / blk_el,
                        100.0 * c[3] as f64 / blk_kq,
                        100.0 * c[4] as f64 / blk_kq,
                        100.0 * c[5] as f64 / blk_el
                    ));
                    let wc = drv.dtoh_copy(&gpu_blocks[k].w_conv)?;
                    let max_abs = wc.iter().map(|&w| (w as f64 / 1024.0).abs()).fold(0.0f64, f64::max);
                    let (mut g1_sum, mut g1_max, mut g5_sum, mut g5_max) = (0.0f64, f64::MIN, 0.0f64, f64::MIN);
                    let (mut l1_sum, mut l1_max) = (0.0f64, f64::MIN);
                    for ch in 0..d {
                        let sw: f64 = (0..CONV_TAPS).map(|tp| wc[tp * d + ch] as f64 / 1024.0).sum();
                        g1_sum += 1.0 + sw;
                        g1_max = g1_max.max(1.0 + sw);
                        g5_sum += 1.0 + 0.5 * sw;
                        g5_max = g5_max.max(1.0 + 0.5 * sw);
                        // Residual L1 gain ||(1 + wc0, wc1, wc2, wc3)||_1 of the committed i16 taps: the bound on
                        // |1 + sum_k wc_k e^{-iwk}| at every frequency, and on the conv path's backward d_x gain.
                        let l1: f64 = (1.0 + wc[ch] as f64 / 1024.0).abs()
                            + (1..CONV_TAPS).map(|tp| (wc[tp * d + ch] as f64 / 1024.0).abs()).sum::<f64>();
                        l1_sum += l1;
                        l1_max = l1_max.max(l1);
                    }
                    wc_parts.push(format!(
                        "b{} max|wc|={:.3} 1+sum(wc) mean={:.3} max={:.3} | ||u||_1 mean={:.3} max_ch={:.3} | v19 bwd 1+0.5*sum(wc) mean={:.3} max={:.3}",
                        k, max_abs, g1_sum / d as f64, g1_max, l1_sum / d as f64, l1_max, g5_sum / d as f64, g5_max
                    ));
                    let (pm, plo, phi) = scale_stats(&drv.dtoh_copy(&d_rms_pre[k])?);
                    let (mm, mlo, mhi) = scale_stats(&drv.dtoh_copy(&d_rms_mid[k])?);
                    ns_parts.push(format!(
                        "b{} pre-norm 256/rms mean={:.3} [{:.3}..{:.3}] mid-norm mean={:.3} [{:.3}..{:.3}]",
                        k, pm, plo, phi, mm, mlo, mhi
                    ));
                    if gcfg.carrier_exact_bwd {
                        let f = &fc[k * 4..(k + 1) * 4];
                        fz_parts.push(format!("b{} dhmem={} d_v={} d_qk={} d_carrier={}", k, f[0], f[1], f[2], f[3]));
                    }
                }
                println!("[P1    step={:5}] forward clamp saturation (share outside the clamp): {}", step, sat_parts.join(" | "));
                println!("[P1    step={:5}] w_conv carrier gain per channel (unsaturated): {}", step, wc_parts.join(" | "));
                println!(
                    "[P1    step={:5}] true norm Jacobian scale 256/rms(input) ({}): {}",
                    step,
                    if gcfg.norm_true_scale { "used by the backward" } else { "v19 backward uses ~1" },
                    ns_parts.join(" | ")
                );
                if gcfg.norm_true_scale {
                    // D97 (read-only report): per block mean max(0, 1 - r/256)^2 over rows and the share of rows
                    // with mid-norm input RMS below 256; the penalty added to the loss is lambda * the sum.
                    let mut pen_parts = Vec::with_capacity(nb);
                    let mut pen_sum = 0.0f64;
                    for k in (0..nb).rev() {
                        let v = drv.dtoh_copy(&d_rms_mid[k])?;
                        let (mut h2, mut below) = (0.0f64, 0usize);
                        for &r in &v {
                            let h = 1.0 - r as f64 / 256.0;
                            if h > 0.0 {
                                h2 += h * h;
                                below += 1;
                            }
                        }
                        let m = h2 / (v.len().max(1) as f64);
                        pen_sum += m;
                        pen_parts.push(format!("b{} hinge2={:.5} below256={:.1}%", k, m, 100.0 * below as f64 / (v.len().max(1) as f64)));
                    }
                    println!(
                        "[D97   step={:5}] mid-norm penalty lambda={} | sum_blocks hinge2={:.5} | lambda*sum={:.5} | {}",
                        step, gcfg.mid_norm_penalty, pen_sum, gcfg.mid_norm_penalty as f64 * pen_sum, pen_parts.join(" | ")
                    );
                }
                if gcfg.carrier_exact_bwd {
                    println!("[P1    step={:5}] exact mixer backward (+-4; dhmem +-16 in the memory modes) fuse hits this step: {}", step, fz_parts.join(" | "));
                    if gcfg.mem_mode != 0 {
                        let g = drv.dtoh_copy(&d_dhmem_gt4)?;
                        let parts: Vec<String> = (0..nb).rev().map(|k| format!("b{k} gt4={}", g[k])).collect();
                        println!("[P1    step={:5}] dhmem past +-4 this step (the old fuse; counted, not clipped): {}", step, parts.join(" | "));
                    }
                    if gcfg.mem_mode == 10 {
                        let parts: Vec<String> = (0..nb).rev().map(|k| format!("b{k} {:?}", gate_bias_q8[k])).collect();
                        println!("[GATEBIAS step={:5}] b_q8 per head used by this step: {}", step, parts.join(" | "));
                    }
                }

                // P2 (read-only): split of the mid-norm input and the expert share. Last block first.
                // sum^2/x^2 = 1 + (c^2 + 2xc)/x^2 + (m^2 + 2xm)/x^2 + 2cm/x^2: how much each part adds to
                // (or, negative, cancels) the energy of x_norm going into the mid-norm.
                let pm = drv.dtoh_copy(&d_p2_mix)?;
                let pe = drv.dtoh_copy(&d_p2_exp)?;
                let cosf = |a: f64, b: f64, ab: f64| if a > 0.0 && b > 0.0 { ab / (a * b).sqrt() } else { 0.0 };
                for k in (0..nb).rev() {
                    let blk_el = (block_n_tok[k].max(1) * d) as f64;
                    let rmsf = |v: f64| (v.max(0.0) / blk_el).sqrt();
                    let s: Vec<f64> = pm[k * P2_MIX_SUMS..k * P2_MIX_SUMS + 6].iter().map(|&v| v as i64 as f64).collect();
                    let e: Vec<f64> = pe[k * P2_EXP_SUMS..(k + 1) * P2_EXP_SUMS].iter().map(|&v| v as i64 as f64).collect();
                    let (sxx, scc, smm, sxc, sxm, scm) = (s[0], s[1], s[2], s[3], s[4], s[5]);
                    let out2 = sxx + scc + smm + 2.0 * (sxc + sxm + scm);
                    let x2 = sxx.max(1.0);
                    println!(
                        "[P2    step={:5}] b{} rms x_norm={:.1} conv={:.1} mix={:.1} sum={:.1} | cos(x,conv)={:+.3} cos(x,mix)={:+.3} cos(conv,mix)={:+.3} | sum^2/x^2={:.3} = 1 {:+.3} conv {:+.3} mix {:+.3} conv*mix | rms(experts)/rms(normed)={:.3} cos(normed,experts)={:+.3} | recompute_mismatch={}",
                        step, k, rmsf(sxx), rmsf(scc), rmsf(smm), rmsf(out2),
                        cosf(sxx, scc, sxc), cosf(sxx, smm, sxm), cosf(scc, smm, scm),
                        out2 / x2, (scc + 2.0 * sxc) / x2, (smm + 2.0 * sxm) / x2, 2.0 * scm / x2,
                        (e[1] / e[0].max(1.0)).sqrt(), cosf(e[0], e[1], e[2]), pm[k * P2_MIX_SUMS + 6]
                    );
                }
            }
        }
        inv_tok_arg *= clip_scale;
        inv_exp_tok *= clip_scale;

        // Commit vocab_rows, vocab_bias_q8, and ro_proj
        if step > gcfg.freeze_embed_readout_steps {
            let mut voc_ste_params = [
                d_voc_shadow.as_param(),
                d_voc_m.as_param(),
                d_voc_v.as_param(),
                d_grad_voc.as_param(),
                d_voc_pos.as_param(),
                d_voc_neg.as_param(),
                d_voc_scale.as_param(),
                arg_ptr(&mut vocab_i32),
                arg_ptr(&mut ro_i32),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut wd_arg),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
                arg_ptr(&mut max_scale_voc),
            ];
            unsafe {
                drv.launch(kernels.adamw_ste_2bit, (vocab as u32, 1, 1), (256, 1, 1), 0, &mut voc_ste_params)?;
            }

            let mut sc_bias = 32.0f32;
            let mut max_bias = 512i32;
            let mut vb_params = [
                d_voc_bias_shadow.as_param(),
                d_voc_bias_m.as_param(),
                d_voc_bias_v.as_param(),
                d_grad_voc_bias.as_param(),
                d_voc_bias.as_param(),
                arg_ptr(&mut vocab_i32),
                arg_ptr(&mut lr_bias_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut wd_zero),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
                arg_ptr(&mut sc_bias),
                arg_ptr(&mut max_bias),
            ];
            unsafe {
                drv.launch(kernels.adamw_i16, (((vocab + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut vb_params)?;
            }
        }

        if !direct_readout {
            let mut ro_ste_params = [
                d_ro_shadow.as_param(),
                d_ro_m.as_param(),
                d_ro_v.as_param(),
                d_grad_ro.as_param(),
                d_ro_pos.as_param(),
                d_ro_neg.as_param(),
                d_ro_scale.as_param(),
                arg_ptr(&mut ro_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut wd_arg),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
                arg_ptr(&mut max_scale_ro),
            ];
            unsafe {
                drv.launch(kernels.adamw_ste_2bit, (ro_dim as u32, 1, 1), (256, 1, 1), 0, &mut ro_ste_params)?;
            }
        }

        // Block commits (deferred from the reverse pass; same kernels, same arguments, same order).
        if !gcfg.freeze_blocks {
            for (bi, gb) in gpu_blocks.iter_mut().enumerate().rev() {
                let BlockGrads {
                    wq: d_grad_wq, wk: d_grad_wk, wv: d_grad_wv, wgate: d_grad_wgate,
                    shared_up: d_grad_shared_up, shared_dn: d_grad_shared_dn,
                    up: d_grad_up, down: d_grad_down, w_conv: d_grad_w_conv,
                    sh_out: d_grad_sh_out, sh_q: d_grad_sh_q, sh_k: d_grad_sh_k,
                } = &mut blk_grads[bi];
                let mut sh_up_ste = [
                    gb.shared_up_shadow.as_param(),
                    gb.shared_up_m.as_param(),
                    gb.shared_up_v.as_param(),
                    d_grad_shared_up.as_param(),
                    gb.shared_up_pos.as_param(),
                    gb.shared_up_neg.as_param(),
                    gb.shared_up_scale.as_param(),
                    arg_ptr(&mut sinter_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_tok_arg),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut max_scale_up),
                ];
                unsafe {
                    drv.launch(kernels.adamw_ste_2bit, (s_inter as u32, 1, 1), (256, 1, 1), 0, &mut sh_up_ste)?;
                }

                let mut sh_dn_ste = [
                    gb.shared_dn_shadow.as_param(),
                    gb.shared_dn_m.as_param(),
                    gb.shared_dn_v.as_param(),
                    d_grad_shared_dn.as_param(),
                    gb.shared_dn_pos.as_param(),
                    gb.shared_dn_neg.as_param(),
                    gb.shared_dn_scale.as_param(),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut sinter_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_tok_arg),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut max_scale_down),
                ];
                unsafe {
                    drv.launch(kernels.adamw_ste_2bit, (d as u32, 1, 1), (256, 1, 1), 0, &mut sh_dn_ste)?;
                }

                let mut max_scale_gate = 512i32;
                let mut wgate_ste_params = [
                    gb.wgate_shadow.as_param(),
                    gb.wgate_m.as_param(),
                    gb.wgate_v.as_param(),
                    d_grad_wgate.as_param(),
                    gb.wgate_pos.as_param(),
                    gb.wgate_neg.as_param(),
                    gb.wgate_scale.as_param(),
                    arg_ptr(&mut ne_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_exp_tok),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut max_scale_gate),
                ];
                if moe_2i2i {
                    if let (Some(pk), Some((_, ref mut m_blks, _))) = (&p13_kernels, &mut moe_state) {
                        unsafe {
                            launch_moe_2i2i_router_adamw(
                                &drv, pk, &mut m_blks[bi], d, lr_block_arg, inv_tok_arg, wd_arg, bc1_inv, bc2_inv,
                            )?;
                        }
                    }
                } else {
                    unsafe {
                        drv.launch(kernels.adamw_ste_2bit, (ne as u32, 1, 1), (256, 1, 1), 0, &mut wgate_ste_params)?;
                    }
                }

                let mut up_ste_params = [
                    gb.up_shadow.as_param(),
                    gb.up_m.as_param(),
                    gb.up_v.as_param(),
                    d_grad_up.as_param(),
                    gb.up_pos.as_param(),
                    gb.up_neg.as_param(),
                    gb.up_scale.as_param(),
                    arg_ptr(&mut up_total_rows),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_exp_tok),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut max_scale_up),
                ];
                let moe_exp_lr = if moe_2i2i { lr_block_arg * gcfg.moe_2i2i_lr_mult } else { lr_block_arg };
                let moe_base_only_commit = moe_2i2i && moe_cd_q15 == 0 && step < active_moe_grow_sched.delta_start;
                let eff_up_commit_rows = if moe_base_only_commit { (up_total_rows as usize) / 2 } else { up_total_rows as usize };
                let eff_dn_commit_rows = if moe_base_only_commit { (down_total_rows as usize) / 2 } else { down_total_rows as usize };
                if kernels.code == 7 {
                    if let (Some(pk), Some((ref mut ua4_tbl, ref mut u4_blks, _))) = (&p13_kernels, &mut uor4_state) {
                        let ub4 = &mut u4_blks[bi];
                        unsafe {
                            if ub4.opt_low_state {
                                launch_uor_addr4_commit_lowstate_matrix(
                                    &drv, pk, ua4_tbl, &mut ub4.up_w_q15, &mut ub4.up_m_i4,
                                    &mut ub4.up_m_scale, &mut ub4.up_v_row, ub4.up_opt_rows, ub4.up_opt_cols,
                                    d_grad_up.as_param(), &mut ub4.up_cb_f32, &mut ub4.up_cb_m, &mut ub4.up_cb_v,
                                    &mut ub4.up_d_cb, &mut ub4.up_cb_i8, &mut ub4.up_cb_col_i32, &mut ub4.up_cb_inv_norm,
                                    &mut gb.up_deq, &mut ub4.up_w8, &mut ub4.up_packed_slots, &mut ub4.up_g,
                                    &mut fwd_i8.bad, None,
                                    eff_up_commit_rows, d, moe_exp_lr, inv_exp_tok, wd_arg, bc1_inv, bc2_inv,
                                    gcfg.uor_addr4_cb_lr_mult, gcfg.uor_addr4_cb_wd,
                                )?;
                            } else {
                                launch_uor_addr4_commit_matrix(
                                    &drv, pk, ua4_tbl, &mut gb.up_shadow, &mut gb.up_m, &mut gb.up_v,
                                    d_grad_up.as_param(), &mut ub4.up_cb_f32, &mut ub4.up_cb_m, &mut ub4.up_cb_v,
                                    &mut ub4.up_d_cb, &mut ub4.up_cb_i8, &mut ub4.up_cb_col_i32, &mut ub4.up_cb_inv_norm,
                                    &mut gb.up_deq, &mut ub4.up_w8, &mut ub4.up_packed_slots, &mut ub4.up_g,
                                    &mut fwd_i8.bad, None,
                                    eff_up_commit_rows, d, moe_exp_lr, inv_exp_tok, wd_arg, bc1_inv, bc2_inv,
                                    gcfg.uor_addr4_cb_lr_mult, gcfg.uor_addr4_cb_wd,
                                )?;
                            }
                        }
                    }
                } else if kernels.code == 6 {
                    if let (Some(pk), Some((ref mut ua_tbl, ref mut u_blks, _))) = (&p13_kernels, &mut uor_state) {
                        let ub = &mut u_blks[bi];
                        unsafe {
                            launch_uor_addr_commit_matrix(
                                &drv, pk, ua_tbl, &mut gb.up_shadow, &mut gb.up_m, &mut gb.up_v,
                                d_grad_up.as_param(), &mut ub.up_cb_f32, &mut ub.up_cb_m, &mut ub.up_cb_v,
                                &mut ub.up_d_cb, &mut ub.up_cb_i8, &mut ub.up_cb_inv_norm,
                                &mut gb.up_deq, &mut ub.up_w8, &mut ub.up_tile_ids, &mut ub.up_syms,
                                &mut ub.up_q_tiles, &mut ub.up_g, &mut d_v10_ovf, None,
                                eff_up_commit_rows, d, moe_exp_lr, inv_exp_tok, wd_arg, bc1_inv, bc2_inv,
                            )?;
                        }
                    }
                } else if kernels.code >= 4 {
                    if let (Some(pk), Some((ref mut h_tbl, ref mut h_blks, _))) = (&p13_kernels, &mut hopf_state) {
                        let hb = &mut h_blks[bi];
                        let pass_planes = kernels.code == 5 && !hopf_permuted;
                        unsafe {
                            let (idx_opt, q_opt) = if pass_planes {
                                (Some(&mut hb.up_idx), Some(&mut hb.up_q))
                            } else {
                                (None, None)
                            };
                            if hb.opt_low_state {
                                launch_hopf2i_ham_commit_lowstate_matrix(
                                    &drv, pk, h_tbl, &mut hb.up_q_w15, &mut hb.up_q_m_i4,
                                    &mut hb.up_q_m_scale, &mut hb.up_q_v_row,
                                    d_grad_up.as_param(), &mut hb.up_rg_touched, &mut gb.up_deq,
                                    &mut hb.up_w8_a, &mut hb.up_w8_b, &mut hb.up_g,
                                    idx_opt, q_opt,
                                    &mut d_v10_ovf, &mut fwd_i8.bad, None,
                                    eff_up_commit_rows, d, moe_exp_lr, inv_exp_tok, wd_arg, bc1_inv, bc2_inv,
                                )?;
                            } else {
                                launch_hopf2i_ham_commit_matrix(
                                    &drv, pk, h_tbl, &mut hb.up_q_shadow, &mut hb.up_q_m, &mut hb.up_q_v,
                                    d_grad_up.as_param(), &mut hb.up_rg_touched, &mut gb.up_deq,
                                    &mut hb.up_w8_a, &mut hb.up_w8_b, &mut hb.up_g,
                                    idx_opt, q_opt,
                                    &mut d_v10_ovf, &mut fwd_i8.bad, None,
                                    eff_up_commit_rows, d, moe_exp_lr, inv_exp_tok, wd_arg, bc1_inv, bc2_inv,
                                )?;
                            }
                        }
                    }
                } else if kernels.code != 0 {
                    let mut code_arg = kernels.code;
                    let mut init_arg = 0i32;
                    let mut p2: Vec<*mut c_void> = up_ste_params[0..4].to_vec();
                    p2.push(gb.up_deq.as_param());
                    p2.extend_from_slice(&up_ste_params[7..15]);
                    p2.push(arg_ptr(&mut code_arg));
                    p2.push(arg_ptr(&mut init_arg));
                    let f_commit = if kernels.code == 3 {
                        p2.extend([gb.up_idx.as_param(), gb.up_q.as_param(), gb.up_g.as_param(), d_v10_ovf.as_param()]);
                        kernels.adamw_v10
                    } else {
                        kernels.adamw_code
                    };
                    unsafe {
                        if kernels.code == 3 && gc_now {
                            adamw_v10_compare(
                                &drv, &kernels, &p2,
                                (&gb.up_shadow, &gb.up_m, &gb.up_v, &gb.up_deq),
                                (&gb.up_idx, &gb.up_q, &gb.up_g, &d_v10_ovf),
                                up_total_rows as usize, d, &mut d_row_touched, "up", bi,
                            )?;
                        } else if kernels.code == 3 {
                            launch_adamw_v10_split(&drv, &kernels, &p2, up_total_rows as usize, d, false, &mut d_row_touched)?;
                        } else {
                            drv.launch(f_commit, (up_total_rows as u32, 1, 1), (256, 1, 1), 0, &mut p2)?;
                        }
                    }
                } else {
                    unsafe {
                        drv.launch(kernels.adamw_ste_2bit, (up_total_rows as u32, 1, 1), (256, 1, 1), 0, &mut up_ste_params)?;
                    }
                }

                let mut dn_ste_params = [
                    gb.down_shadow.as_param(),
                    gb.down_m.as_param(),
                    gb.down_v.as_param(),
                    d_grad_down.as_param(),
                    gb.down_pos.as_param(),
                    gb.down_neg.as_param(),
                    gb.down_scale.as_param(),
                    arg_ptr(&mut down_total_rows),
                    arg_ptr(&mut inter_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_exp_tok),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut max_scale_down),
                ];
                if kernels.code == 7 {
                    if let (Some(pk), Some((ref mut ua4_tbl, ref mut u4_blks, _))) = (&p13_kernels, &mut uor4_state) {
                        let ub4 = &mut u4_blks[bi];
                        unsafe {
                            if ub4.opt_low_state {
                                launch_uor_addr4_commit_lowstate_matrix(
                                    &drv, pk, ua4_tbl, &mut ub4.down_w_q15, &mut ub4.down_m_i4,
                                    &mut ub4.down_m_scale, &mut ub4.down_v_row, ub4.down_opt_rows, ub4.down_opt_cols,
                                    d_grad_down.as_param(), &mut ub4.down_cb_f32, &mut ub4.down_cb_m, &mut ub4.down_cb_v,
                                    &mut ub4.down_d_cb, &mut ub4.down_cb_i8, &mut ub4.down_cb_col_i32, &mut ub4.down_cb_inv_norm,
                                    &mut gb.down_deq, &mut ub4.down_w8, &mut ub4.down_packed_slots, &mut ub4.down_g,
                                    &mut fwd_i8.bad, None,
                                    eff_dn_commit_rows, eff_inter, moe_exp_lr, inv_exp_tok, wd_arg, bc1_inv, bc2_inv,
                                    gcfg.uor_addr4_cb_lr_mult, gcfg.uor_addr4_cb_wd,
                                )?;
                            } else {
                                launch_uor_addr4_commit_matrix(
                                    &drv, pk, ua4_tbl, &mut gb.down_shadow, &mut gb.down_m, &mut gb.down_v,
                                    d_grad_down.as_param(), &mut ub4.down_cb_f32, &mut ub4.down_cb_m, &mut ub4.down_cb_v,
                                    &mut ub4.down_d_cb, &mut ub4.down_cb_i8, &mut ub4.down_cb_col_i32, &mut ub4.down_cb_inv_norm,
                                    &mut gb.down_deq, &mut ub4.down_w8, &mut ub4.down_packed_slots, &mut ub4.down_g,
                                    &mut fwd_i8.bad, None,
                                    eff_dn_commit_rows, eff_inter, moe_exp_lr, inv_exp_tok, wd_arg, bc1_inv, bc2_inv,
                                    gcfg.uor_addr4_cb_lr_mult, gcfg.uor_addr4_cb_wd,
                                )?;
                            }
                        }
                    }
                } else if kernels.code == 6 {
                    if let (Some(pk), Some((ref mut ua_tbl, ref mut u_blks, _))) = (&p13_kernels, &mut uor_state) {
                        let ub = &mut u_blks[bi];
                        unsafe {
                            launch_uor_addr_commit_matrix(
                                &drv, pk, ua_tbl, &mut gb.down_shadow, &mut gb.down_m, &mut gb.down_v,
                                d_grad_down.as_param(), &mut ub.down_cb_f32, &mut ub.down_cb_m, &mut ub.down_cb_v,
                                &mut ub.down_d_cb, &mut ub.down_cb_i8, &mut ub.down_cb_inv_norm,
                                &mut gb.down_deq, &mut ub.down_w8, &mut ub.down_tile_ids, &mut ub.down_syms,
                                &mut ub.down_q_tiles, &mut ub.down_g, &mut d_v10_ovf, None,
                                eff_dn_commit_rows, eff_inter, moe_exp_lr, inv_exp_tok, wd_arg, bc1_inv, bc2_inv,
                            )?;
                        }
                    }
                } else if kernels.code >= 4 {
                    if let (Some(pk), Some((ref mut h_tbl, ref mut h_blks, _))) = (&p13_kernels, &mut hopf_state) {
                        let hb = &mut h_blks[bi];
                        let pass_planes = kernels.code == 5 && !hopf_permuted;
                        unsafe {
                            let (idx_opt, q_opt) = if pass_planes {
                                (Some(&mut hb.down_idx), Some(&mut hb.down_q))
                            } else {
                                (None, None)
                            };
                            if hb.opt_low_state {
                                launch_hopf2i_ham_commit_lowstate_matrix(
                                    &drv, pk, h_tbl, &mut hb.down_q_w15, &mut hb.down_q_m_i4,
                                    &mut hb.down_q_m_scale, &mut hb.down_q_v_row,
                                    d_grad_down.as_param(), &mut hb.down_rg_touched, &mut gb.down_deq,
                                    &mut hb.down_w8_a, &mut hb.down_w8_b, &mut hb.down_g,
                                    idx_opt, q_opt,
                                    &mut d_v10_ovf, &mut fwd_i8.bad, None,
                                    eff_dn_commit_rows, eff_inter, moe_exp_lr, inv_exp_tok, wd_arg, bc1_inv, bc2_inv,
                                )?;
                            } else {
                                launch_hopf2i_ham_commit_matrix(
                                    &drv, pk, h_tbl, &mut hb.down_q_shadow, &mut hb.down_q_m, &mut hb.down_q_v,
                                    d_grad_down.as_param(), &mut hb.down_rg_touched, &mut gb.down_deq,
                                    &mut hb.down_w8_a, &mut hb.down_w8_b, &mut hb.down_g,
                                    idx_opt, q_opt,
                                    &mut d_v10_ovf, &mut fwd_i8.bad, None,
                                    eff_dn_commit_rows, eff_inter, moe_exp_lr, inv_exp_tok, wd_arg, bc1_inv, bc2_inv,
                                )?;
                            }
                        }
                    }
                } else if kernels.code != 0 {
                    let mut code_arg = kernels.code;
                    let mut init_arg = 0i32;
                    let mut p2: Vec<*mut c_void> = dn_ste_params[0..4].to_vec();
                    p2.push(gb.down_deq.as_param());
                    p2.extend_from_slice(&dn_ste_params[7..15]);
                    p2.push(arg_ptr(&mut code_arg));
                    p2.push(arg_ptr(&mut init_arg));
                    let f_commit = if kernels.code == 3 {
                        p2.extend([gb.down_idx.as_param(), gb.down_q.as_param(), gb.down_g.as_param(), d_v10_ovf.as_param()]);
                        kernels.adamw_v10
                    } else {
                        kernels.adamw_code
                    };
                    unsafe {
                        if kernels.code == 3 && gc_now {
                            adamw_v10_compare(
                                &drv, &kernels, &p2,
                                (&gb.down_shadow, &gb.down_m, &gb.down_v, &gb.down_deq),
                                (&gb.down_idx, &gb.down_q, &gb.down_g, &d_v10_ovf),
                                down_total_rows as usize, inter, &mut d_row_touched, "down", bi,
                            )?;
                        } else if kernels.code == 3 {
                            launch_adamw_v10_split(&drv, &kernels, &p2, down_total_rows as usize, inter, false, &mut d_row_touched)?;
                        } else {
                            drv.launch(f_commit, (down_total_rows as u32, 1, 1), (256, 1, 1), 0, &mut p2)?;
                        }
                    }
                } else {
                    unsafe {
                        drv.launch(kernels.adamw_ste_2bit, (down_total_rows as u32, 1, 1), (256, 1, 1), 0, &mut dn_ste_params)?;
                    }
                }
                let mut max_scale_qk = 256i32;
                let mut wq_rows_i32 = gb.wq_rows as i32;
                let mut wq_ste_params = [
                    gb.wq_shadow.as_param(),
                    gb.wq_m.as_param(),
                    gb.wq_v.as_param(),
                    d_grad_wq.as_param(),
                    gb.wq_pos.as_param(),
                    gb.wq_neg.as_param(),
                    gb.wq_scale.as_param(),
                    arg_ptr(&mut wq_rows_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_tok_arg),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut max_scale_qk),
                ];
                if gb.wq_rows > 0 {
                    // V11-B has no live W_q row to step; V11-C steps the gate rows.
                    unsafe {
                        drv.launch(kernels.adamw_ste_2bit, (gb.wq_rows as u32, 1, 1), (256, 1, 1), 0, &mut wq_ste_params)?;
                    }
                }

                let mut wk_ste_params = [
                    gb.wk_shadow.as_param(),
                    gb.wk_m.as_param(),
                    gb.wk_v.as_param(),
                    d_grad_wk.as_param(),
                    gb.wk_pos.as_param(),
                    gb.wk_neg.as_param(),
                    gb.wk_scale.as_param(),
                    arg_ptr(&mut qk_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_tok_arg),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut max_scale_qk),
                ];
                unsafe {
                    drv.launch(kernels.adamw_ste_2bit, (qk_dim as u32, 1, 1), (256, 1, 1), 0, &mut wk_ste_params)?;
                }

                let mut max_scale_v = 512i32;
                let mut wv_ste_params = [
                    gb.wv_shadow.as_param(),
                    gb.wv_m.as_param(),
                    gb.wv_v.as_param(),
                    d_grad_wv.as_param(),
                    gb.wv_pos.as_param(),
                    gb.wv_neg.as_param(),
                    gb.wv_scale.as_param(),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_tok_arg),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut max_scale_v),
                ];
                unsafe {
                    drv.launch(kernels.adamw_ste_2bit, (d as u32, 1, 1), (256, 1, 1), 0, &mut wv_ste_params)?;
                }

                let mut sc_q10 = 1024.0f32;
                let mut max_q10 = 2048i32;
                let mut conv_params = [
                    gb.w_conv_shadow.as_param(),
                    gb.w_conv_m.as_param(),
                    gb.w_conv_v.as_param(),
                    d_grad_w_conv.as_param(),
                    gb.w_conv.as_param(),
                    arg_ptr(&mut conv_len_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_tok_arg),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut sc_q10),
                    arg_ptr(&mut max_q10),
                ];
                unsafe {
                    drv.launch(kernels.adamw_i16, ((((CONV_TAPS * d) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut conv_params)?;
                }
                if gcfg.conv_gain_max > 0.0 {
                    let mut g_max_arg = gcfg.conv_gain_max;
                    let mut d_ch = d as i32;
                    let mut proj_params = [
                        gb.w_conv_shadow.as_param(),
                        gb.w_conv.as_param(),
                        arg_ptr(&mut d_ch),
                        arg_ptr(&mut g_max_arg),
                        arg_ptr(&mut sc_q10),
                        arg_ptr(&mut max_q10),
                    ];
                    unsafe {
                        drv.launch(kernels.conv_l1_project, (((d + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut proj_params)?;
                    }
                }

                // w_sh_out shares w_conv's +-2048 (gain 2.0) commit bound unless the init A/B is on, which
                // needs room above Q10 2048 (an init of 4096/8192 would be clamped to 2048 on its first update).
                let mut max_q10_sh_out = if gcfg.w_sh_out_init_q10 > 0 { 16384i32 } else { max_q10 };
                let mut sho_params = [
                    gb.w_sh_out_shadow.as_param(),
                    gb.w_sh_out_m.as_param(),
                    gb.w_sh_out_v.as_param(),
                    d_grad_sh_out.as_param(),
                    gb.w_sh_out.as_param(),
                    arg_ptr(&mut sh_out_len_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_tok_arg),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut sc_q10),
                    arg_ptr(&mut max_q10_sh_out),
                ];
                unsafe {
                    drv.launch(kernels.adamw_i16, (((d + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut sho_params)?;
                }

                let mut sc_q12 = 4096.0f32;
                let mut max_q12 = 8192i32;
                let sh_grid = (((sh_kq_len_i32 as usize) + 255) / 256) as u32;
                // Modes 1..=9 give w_sh_q a zero gradient, which the kernel skips. V11-F trains the per-head gate bias
                // in its first num_heads entries: Q8, +-8.0, no weight decay, and the model's full rate (peak --lr)
                // rather than the 0.35x block rate.
                let gate_bias = kernels.mem_mode == 10;
                let mut lr_shq = if gate_bias { lr_arg } else { lr_block_arg };
                let mut wd_shq = if gate_bias { 0.0f32 } else { wd_arg };
                let mut sc_shq = if gate_bias { 256.0f32 } else { sc_q12 };
                let mut max_shq = if gate_bias { 2048i32 } else { max_q12 };
                let mut shq_params = [
                    gb.w_sh_q_shadow.as_param(),
                    gb.w_sh_q_m.as_param(),
                    gb.w_sh_q_v.as_param(),
                    d_grad_sh_q.as_param(),
                    gb.w_sh_q.as_param(),
                    arg_ptr(&mut sh_kq_len_i32),
                    arg_ptr(&mut lr_shq),
                    arg_ptr(&mut inv_tok_arg),
                    arg_ptr(&mut wd_shq),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut sc_shq),
                    arg_ptr(&mut max_shq),
                ];
                unsafe {
                    drv.launch(kernels.adamw_i16, (sh_grid, 1, 1), (256, 1, 1), 0, &mut shq_params)?;
                }
                if gate_bias {
                    // The kernel rounds halves to even; the V11-F rule is half away from zero, so commit from the shadow.
                    let b: Vec<i16> = drv.dtoh_copy_prefix(&gb.w_sh_q_shadow, nh)?.into_iter().map(quantize_gate_bias_q8).collect();
                    drv.htod_copy_into(&b, &mut gb.w_sh_q)?;
                    gate_bias_q8[bi] = b;
                }

                let mut shk_params = [
                    gb.w_sh_k_shadow.as_param(),
                    gb.w_sh_k_m.as_param(),
                    gb.w_sh_k_v.as_param(),
                    d_grad_sh_k.as_param(),
                    gb.w_sh_k.as_param(),
                    arg_ptr(&mut sh_kq_len_i32),
                    arg_ptr(&mut lr_block_arg),
                    arg_ptr(&mut inv_tok_arg),
                    arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv),
                    arg_ptr(&mut bc2_inv),
                    arg_ptr(&mut sc_q12),
                    arg_ptr(&mut max_q12),
                ];
                unsafe {
                    drv.launch(kernels.adamw_i16, (sh_grid, 1, 1), (256, 1, 1), 0, &mut shk_params)?;
                }
                if let (Some(pk), Some((ref mut tbl, ref mut s3_blks, _))) = (&p13_kernels, &mut s3_native_state) {
                    unsafe {
                        commit_s3_native_adamw(&drv, pk, tbl, &mut s3_blks[bi], nh, lr_step, inv_tok_arg, bc1_inv, bc2_inv)?;
                    }
                }
            }
        }

        let mut sc_q8 = 256.0f32;
        if step > gcfg.freeze_embed_readout_steps {
            let mut max_q8 = 1024i32;
            let mut emb_commit_params = [
                d_embed_shadow.as_param(),
                d_embed_m.as_param(),
                d_embed_v.as_param(),
                d_grad_embed.as_param(),
                d_embed_q8.as_param(),
                arg_ptr(&mut emb_len_i32),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut wd_arg),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
                arg_ptr(&mut sc_q8),
                arg_ptr(&mut max_q8),
            ];
            unsafe {
                drv.launch(kernels.adamw_i16, ((((vocab * d) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut emb_commit_params)?;
            }
        }

        if s3a_active && !gcfg.stage3a_random {
            let mut max_w_s3a = 2048i32;
            let mut s3a_commit_params = [
                s3_state.w_s3a_shadow.as_param(),
                s3_state.w_s3a_m.as_param(),
                s3_state.w_s3a_v.as_param(),
                s3_state.grad_w_s3a.as_param(),
                s3_state.w_s3a.as_param(),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut wd_zero),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
                arg_ptr(&mut sc_q8),
                arg_ptr(&mut max_w_s3a),
            ];
            unsafe {
                drv.launch(kernels.adamw_i16, (((d + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut s3a_commit_params)?;
            }
            let actual_frac = (s3_state.s3a_total_active as f32) / (n_tok.max(1) as f32);
            s3_state.s3a_frac_ema = if step == 1 {
                actual_frac
            } else {
                0.85 * s3_state.s3a_frac_ema + 0.15 * actual_frac
            };
            let err = s3_state.s3a_target_frac - s3_state.s3a_frac_ema;
            if err.abs() > 0.005 {
                s3_state.b_s3a_f = (s3_state.b_s3a_f + (err * 64.0).clamp(-16.0, 16.0)).clamp(-2048.0, 2048.0);
                s3_state.b_s3a_q8 = s3_state.b_s3a_f.round() as i32;
            }
        }
        if s3b_active {
            let mut sc_q10_inj = 1024.0f32;
            let mut max_w_inj = 4096i32;
            let mut s3b_commit_params = [
                s3_state.w_up_inj_shadow.as_param(),
                s3_state.w_up_inj_m.as_param(),
                s3_state.w_up_inj_v.as_param(),
                s3_state.grad_w_up_inj.as_param(),
                s3_state.w_up_inj.as_param(),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut wd_zero),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
                arg_ptr(&mut sc_q10_inj),
                arg_ptr(&mut max_w_inj),
            ];
            unsafe {
                drv.launch(kernels.adamw_i16, (((d + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut s3b_commit_params)?;
                if let Some(ref mut cl06) = s3_state.cl06 {
                    cl06.launch_adamw_ste(&drv, &kernels, lr_arg, inv_tok_arg, 1e-4, bc1_inv, bc2_inv)?;
                }
            }
        }
        if let (Some(pk), Some(ref mut eng)) = (&p13_kernels, &mut engram_state) {
            let mut eng_d = 256i32;
            let mut max_sc_eng = 2048i32;
            let mut lr_eng = lr_arg;
            let mut lr_proj = lr_arg * eng.lr_mult;
            let mut lr_mult_eng = eng.lr_mult;
            let mut log_parts = Vec::new();
            let do_log = step == 1 || step % gcfg.log_every.max(1) == 0 || step == gcfg.steps;
            for s in &mut eng.sites {
                let mut wk_p = [
                    s.wk_sh.as_param(), s.wk_m.as_param(), s.wk_v.as_param(), s.wk_grad.as_param(),
                    s.wk_pos.as_param(), s.wk_neg.as_param(), s.wk_scale.as_param(),
                    arg_ptr(&mut eng_d), arg_ptr(&mut d_i32),
                    arg_ptr(&mut lr_proj), arg_ptr(&mut inv_tok_arg), arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv), arg_ptr(&mut bc2_inv), arg_ptr(&mut max_sc_eng),
                ];
                let mut wv_p = [
                    s.wv_sh.as_param(), s.wv_m.as_param(), s.wv_v.as_param(), s.wv_grad.as_param(),
                    s.wv_pos.as_param(), s.wv_neg.as_param(), s.wv_scale.as_param(),
                    arg_ptr(&mut d_i32), arg_ptr(&mut eng_d),
                    arg_ptr(&mut lr_proj), arg_ptr(&mut inv_tok_arg), arg_ptr(&mut wd_arg),
                    arg_ptr(&mut bc1_inv), arg_ptr(&mut bc2_inv), arg_ptr(&mut max_sc_eng),
                ];
                let mut tr_i = s.total_rows as i32;
                let mut tb_p = [
                    s.tables_f32.as_param(), s.tables_m.as_param(), s.tables_v.as_param(),
                    s.tables_grad.as_param(), s.tables_i8.as_param(),
                    arg_ptr(&mut tr_i), arg_ptr(&mut lr_eng), arg_ptr(&mut inv_tok_arg),
                    arg_ptr(&mut bc1_inv), arg_ptr(&mut bc2_inv), arg_ptr(&mut wd_zero),
                    arg_ptr(&mut lr_mult_eng),
                ];
                unsafe {
                    drv.launch(kernels.adamw_ste_2bit, (256u32, 1, 1), (256, 1, 1), 0, &mut wk_p)?;
                    drv.launch(kernels.adamw_ste_2bit, (d as u32, 1, 1), (256, 1, 1), 0, &mut wv_p)?;
                    drv.launch(pk.engram_table_adamw_commit, (s.total_rows as u32, 1, 1), (64, 1, 1), 0, &mut tb_p)?;
                }
                let db_raw = drv.dtoh_copy(&s.d_gate_bias)?[0];
                let gb_g = (db_raw * inv_tok_arg).clamp(-2.0, 2.0);
                s.gb_m = 0.9 * s.gb_m + 0.1 * gb_g;
                s.gb_v = 0.999 * s.gb_v + 0.001 * gb_g * gb_g;
                let gb_step = (s.gb_m * bc1_inv) / ((s.gb_v * bc2_inv).sqrt() + 1e-10);
                s.gb_f32 = (s.gb_f32 - (lr_arg * eng.lr_mult * 256.0) * gb_step).clamp(-1024.0, 1024.0);
                s.gate_bias_q8 = s.gb_f32.round() as i16;
                if do_log {
                    let gs = drv.dtoh_copy(&s.saved_gate)?;
                    let g_mean = gs.iter().map(|&x| x as f64 / 1024.0).sum::<f64>() / (gs.len().max(1) as f64);
                    let g_var = gs.iter().map(|&x| { let d = x as f64 / 1024.0 - g_mean; d * d }).sum::<f64>() / (gs.len().max(1) as f64);
                    let tbl = drv.dtoh_copy(&s.tables_i8)?;
                    let t_rms = (tbl.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (tbl.len().max(1) as f64)).sqrt();
                    let wv_sc = drv.dtoh_copy(&s.wv_scale)?;
                    let wv_mean = wv_sc.iter().map(|&x| x as f64).sum::<f64>() / (wv_sc.len().max(1) as f64);
                    log_parts.push(format!("b{}:gate={:.3}+-{:.3}/bias={}/tbl_rms={:.2}/wv_sc={:.1}", s.after_block, g_mean, g_var.sqrt(), s.gate_bias_q8, t_rms, wv_mean));
                }
            }
            if do_log {
                println!("[ENGRAM step={:4}] {}", step, log_parts.join(" | "));
            }
        }

        // Auxiliary-loss-free H4 load balancing. v19: every 20 steps, +-4 from that one step's
        // hits. P0 (router_ema): every step, +-ROUTER_GAMMA from an EMA of per-step hits, with
        // the same +-15% dead band; the float bias is rounded to the i16 the GPU reads.
        let router_every = if gcfg.router_ema { 1 } else { 20 };
        if nb > 0 && !gcfg.freeze_blocks && (step % router_every == 0 || step == 1) {
            drv.synchronize()?;
            let mut router_diag: Vec<(f64, String)> = Vec::new();
            let mut total_alive = 0usize;
            for (bi, gb) in gpu_blocks.iter_mut().enumerate() {
                let blk_toks = block_n_tok[bi];
                if blk_toks == 0 {
                    continue;
                }
                if moe_2i2i {
                    if let Some((_, ref mut m_blks, _)) = moe_state {
                        let mb = &mut m_blks[bi];
                        let target_hits = ((blk_toks * MOE_2I2I_ACTIVE_K) as f32) / (MOE_2I_SIZE as f32);
                        let c1 = drv.dtoh_copy(&mb.counts_1)?;
                        let c2 = drv.dtoh_copy(&mb.counts_2)?;
                        let mut alive12 = 0usize;
                        for i in 0..MOE_2I_SIZE {
                            let h1 = c1[i] as f32;
                            if h1 > 0.0 { alive12 += 1; }
                            let d1 = if h1 > target_hits * 1.15 { -0.02f32 } else if h1 < target_hits * 0.85 { 0.02f32 } else { 0.0f32 };
                            mb.b1_host[i] = (mb.b1_host[i] + d1).clamp(-MOE_ROUTER_BIAS_CLAMP, MOE_ROUTER_BIAS_CLAMP);
                            let h2 = c2[i] as f32;
                            if h2 > 0.0 { alive12 += 1; }
                            let d2 = if h2 > target_hits * 1.15 { -0.02f32 } else if h2 < target_hits * 0.85 { 0.02f32 } else { 0.0f32 };
                            mb.b2_host[i] = (mb.b2_host[i] + d2).clamp(-MOE_ROUTER_BIAS_CLAMP, MOE_ROUTER_BIAS_CLAMP);
                        }
                        let tot_c: f64 = c1.iter().chain(c2.iter()).map(|&h| h as f64).sum();
                        if tot_c > 0.0 {
                            let h_nat: f64 = c1.iter().chain(c2.iter()).filter(|&&h| h > 0).map(|&h| {
                                let p = h as f64 / tot_c;
                                -p * p.ln()
                            }).sum();
                            let h_norm = h_nat / ((2 * MOE_2I_SIZE) as f64).ln();
                            ent_sum += h_norm;
                            ent_min = ent_min.min(h_norm);
                            ent_n += 1;
                        }
                        if diag_now {
                            let top1 = c1.iter().enumerate().max_by_key(|(_, &h)| h).map(|(i, &h)| (i, h)).unwrap_or((0, 0));
                            let top2 = c2.iter().enumerate().max_by_key(|(_, &h)| h).map(|(i, &h)| (i, h)).unwrap_or((0, 0));
                            router_diag.push((0.0, format!(
                                "b{} 2i2i top_i1=i{}({}) top_i2=i{}({}) alive_sides={}/240",
                                bi, top1.0, top1.1, top2.0, top2.1, alive12
                            )));
                        }
                        total_alive += alive12;
                        drv.htod_copy_into(&mb.b1_host, &mut mb.b1)?;
                        drv.htod_copy_into(&mb.b2_host, &mut mb.b2)?;
                    }
                    continue;
                }
                let target_hits = ((blk_toks * 2) as f32) / (ne as f32);
                let hits = drv.dtoh_copy(&gb.expert_hits)?;
                if diag_now {
                    // Read-only: bias as used in this step's forward (before this step's update).
                    let st = drv.dtoh_copy(&d_router_stats[bi])?;
                    let tot_h: u64 = hits.iter().take(ne).map(|&h| h as u64).sum();
                    let (top_e, top_h) = hits.iter().take(ne).enumerate().max_by_key(|(_, &h)| h).map(|(e, &h)| (e, h)).unwrap_or((0, 0));
                    let share = top_h as f64 / tot_h.max(1) as f64;
                    let sat_hi = gb.router_bias_host.iter().take(ne).filter(|&&b| b >= 512).count();
                    let sat_lo = gb.router_bias_host.iter().take(ne).filter(|&&b| b <= -512).count();
                    let max_b = gb.router_bias_host.iter().take(ne).map(|&b| (b as i32).abs()).max().unwrap_or(0);
                    router_diag.push((share, format!(
                        "b{} top_expert=e{} share={:.1}% (uniform {:.2}%) bias_at_+512={} at_-512={} max|bias|={} | max|content|={} max|score|={} token content range mean={:.0} max={} tokens_range>1024={:.1}%",
                        bi, top_e, 100.0 * share, 100.0 / ne as f64, sat_hi, sat_lo, max_b, st[0], st[1],
                        st[3] as f64 / blk_toks.max(1) as f64, st[2], 100.0 * st[4] as f64 / blk_toks.max(1) as f64
                    )));
                }
                // Router-balance entropy of this step's routing, normalised so 1.0 = uniform.
                let tot: f64 = hits.iter().take(ne).map(|&h| h as f64).sum();
                if tot > 0.0 {
                    let h_nat: f64 = hits
                        .iter()
                        .take(ne)
                        .filter(|&&h| h > 0)
                        .map(|&h| {
                            let p = h as f64 / tot;
                            -p * p.ln()
                        })
                        .sum();
                    let h_norm = h_nat / (ne as f64).ln();
                    ent_sum += h_norm;
                    ent_min = ent_min.min(h_norm);
                    ent_n += 1;
                }
                let mut alive = 0usize;
                for e in 0..ne {
                    let h = hits[e] as f32;
                    if h > 0.0 { alive += 1; }
                    if gcfg.router_ema {
                        let le = &mut load_ema[bi][e];
                        *le = if step == 1 { h } else { ROUTER_EMA_DECAY * *le + (1.0 - ROUTER_EMA_DECAY) * h };
                        let delta = if *le > target_hits * 1.15 {
                            -ROUTER_GAMMA
                        } else if *le < target_hits * 0.85 {
                            ROUTER_GAMMA
                        } else {
                            0.0
                        };
                        let bf = &mut bias_f[bi][e];
                        *bf = (*bf + delta).clamp(-512.0, 512.0);
                        gb.router_bias_host[e] = bf.round() as i16;
                    } else {
                        let delta = if h > target_hits * 1.15 { -4i32 } else if h < target_hits * 0.85 { 4i32 } else { 0i32 };
                        gb.router_bias_host[e] = ((gb.router_bias_host[e] as i32) + delta).clamp(-512, 512) as i16;
                    }
                }
                total_alive += alive;
                drv.htod_copy_into(&gb.router_bias_host, &mut gb.router_bias)?;
            }
            if diag_now {
                router_diag.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                for (_, line) in &router_diag {
                    println!("[DIAG  step={:5}] router {}", step, line);
                }
            }

            if step == 1 || step % log_every == 0 || step == gcfg.steps {
                let dt = last_log_time.elapsed().as_secs_f64().max(1e-6);
                let toks_since = (step - last_log_step).max(1) * n_tok;
                let tps = (toks_since as f64) / dt;
                last_log_time = Instant::now();
                last_log_step = step;
                let avg_alive = (total_alive as f64) / (nb as f64);
                if let (false, Some(ref rp), Some((_, ref mut d_rlvr_ce, ref mut d_rlvr_loss, _, _))) = (is_replay_step, &rlvr_plan, &mut rlvr_gpu) {
                    let ce_h = drv.dtoh_copy(d_rlvr_ce)?;
                    let rl_h = drv.dtoh_copy(d_rlvr_loss)?;
                    let (mut ps, mut pc, mut fs, mut fc, mut rsum) = (0.0f64, 0usize, 0.0f64, 0usize, 0.0f64);
                    for (i, &pm) in rp.mb_pass_msk[rlvr_mb].iter().enumerate() {
                        if pm == 0 { continue; }
                        let c = ce_h[i] as f64;
                        let r = rl_h[i] as f64;
                        if !c.is_finite() || !r.is_finite() {
                            return Err(format!("NaN/Inf RLVR loss at step {step}!").into());
                        }
                        rsum += r;
                        if pm == 1 { ps += c; pc += 1; } else { fs += c; fc += 1; }
                    }
                    let pn = ps / pc.max(1) as f64;
                    let fn_ = fs / fc.max(1) as f64;
                    if first_train_nll.is_none() { first_train_nll = Some(pn); }
                    last_train_nll = pn;
                    println!(
                        "[RLVR  step={:4}/{}] pass_nll={:.4} fail_nll={:.4} margin={:+.4} | rlvr_obj={:.4} | H4_alive={:.1}/{} | lr={:.6} | {:.0} tok/s",
                        step, gcfg.steps, pn, fn_, fn_ - pn, rsum / (pc + fc).max(1) as f64, avg_alive, eff_ne, lr_step, tps
                    );
                } else {
                    let acc = drv.dtoh_copy(&d_accum_loss)?;
                    let cnt = (acc[1] as f64).max(1.0);
                    let nll = (acc[0] as f64) / cnt;
                    if !nll.is_finite() {
                        return Err(format!("NaN/Inf loss detected at step {step}!").into());
                    }
                    if first_train_nll.is_none() { first_train_nll = Some(nll); }
                    last_train_nll = nll;
                    println!(
                        "[TRAIN step={:4}/{}] NLL={:.4} | BPT={:.3} | Top1={:.2}% | H4_alive={:.1}/{} | lr={:.5} | {:.0} tok/s",
                        step, gcfg.steps, nll, nll / LN_2, (acc[2] as f64) * 100.0 / cnt, avg_alive, eff_ne, lr_step, tps
                    );
                }
                if s3a_active {
                    let frac = (s3_state.s3a_total_active as f64) / (n_tok.max(1) as f64);
                    println!(
                        "[STAGE3A step={:4}] frac={:.4} (ema={:.4}, target={:.4}) k_max={}/{} b_s3a={} active_blocks={:.2}",
                        step, frac, s3_state.s3a_frac_ema, s3_state.s3a_target_frac, s3_state.s3a_k_max, gcfg.seq_len,
                        s3_state.b_s3a_q8, effective_active_blocks_3a(nb, s3_state.s3a_split, frac as f32)
                    );
                }
                if s3b_active {
                    let wi = drv.dtoh_copy(&s3_state.w_up_inj)?;
                    let mean_w = wi.iter().map(|&x| x as f64 / 1024.0).sum::<f64>() / (wi.len().max(1) as f64);
                    let rms_w = (wi.iter().map(|&x| (x as f64 / 1024.0).powi(2)).sum::<f64>() / (wi.len().max(1) as f64)).sqrt();
                    let max_w = wi.iter().map(|&x| (x as f64 / 1024.0).abs()).fold(0.0f64, f64::max);
                    println!(
                        "[STAGE3B step={:4}] w_up_inj mean={:+.4} rms={:.4} max|w|={:.4} (stride={}, T_up={})",
                        step, mean_w, rms_w, max_w, s3_state.s3b_stride, s3_state.t_up
                    );
                    if let Some(ref cl06) = s3_state.cl06 {
                        let gw = drv.dtoh_copy(&cl06.grad_w_frame)?;
                        let grad_cl06_l2 = gw.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() * inv_tok_arg as f64;
                        let wf = drv.dtoh_copy(&cl06.w_frame_q8)?;
                        let wf_rms = (wf.iter().map(|&x| (x as f64 / 256.0).powi(2)).sum::<f64>() / (wf.len().max(1) as f64)).sqrt();
                        let fr = drv.dtoh_copy(&cl06.frames)?;
                        let mut hist = [0u32; STAGE3B_CL06_FRAMES];
                        for &f in &fr {
                            if (f as usize) < STAGE3B_CL06_FRAMES {
                                hist[f as usize] += 1;
                            }
                        }
                        let total_f = fr.len().max(1) as f64;
                        let mut ent = 0.0f64;
                        let mut uniq = 0usize;
                        for &cnt in &hist {
                            if cnt > 0 {
                                uniq += 1;
                                let p = (cnt as f64) / total_f;
                                ent -= p * p.ln();
                            }
                        }
                        let norm_ent = ent / (STAGE3B_CL06_FRAMES as f64).ln();
                        println!(
                            "[STAGE3B-CL06 step={:4}] null={} | grad_cl06_frame={:.3e} w_cl06_rms={:.5} frame_ent={:.4} uniq_frames={}/64",
                            step, stage3b_cl06_null_label(cl06.null_mode),
                            grad_cl06_l2, wf_rms, norm_ent, uniq
                        );
                    }
                }
                if let Some((ref tbl, ref s3_blks, ref s3_sc)) = s3_native_state {
                    let mut g2_sum = 0.0f64;
                    let mut c2_sum = 0.0f64;
                    let mut oh2_sum = 0.0f64;
                    let mut wr2_sum = 0.0f64;
                    let mut gt2_sum = 0.0f64;
                    for sb in s3_blks {
                        g2_sum += drv.dtoh_copy(&sb.grad_gains)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                        c2_sum += drv.dtoh_copy(&sb.grad_class)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                        oh2_sum += drv.dtoh_copy(&sb.grad_omega_head)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                        wr2_sum += drv.dtoh_copy(&sb.grad_w_rotor_p13)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                        gt2_sum += drv.dtoh_copy(&sb.grad_gate_s3)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                    }
                    let om_l2 = drv.dtoh_copy(&s3_sc.grad_omegas)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                    let r2_sum = oh2_sum + wr2_sum;
                    println!(
                        "[S3-P13 step={:4}] s3_primary={} L_max={} null={} grad_route={} | grad_g={:.3e} grad_c={:.3e} grad_rotor={:.3e} (oh={:.3e} wrot={:.3e} om_blk0={:.3e}) grad_gate={:.3e}",
                        step, tbl.s3_primary, tbl.l_max, gcfg.s3_null.as_str(), gcfg.s3_grad_route.as_str(),
                        (g2_sum.sqrt()) * inv_tok_arg as f64,
                        (c2_sum.sqrt()) * inv_tok_arg as f64,
                        (r2_sum.sqrt()) * inv_tok_arg as f64,
                        (oh2_sum.sqrt()) * inv_tok_arg as f64,
                        (wr2_sum.sqrt()) * inv_tok_arg as f64,
                        om_l2 * inv_tok_arg as f64,
                        (gt2_sum.sqrt()) * inv_tok_arg as f64
                    );
                    if tbl.wigner_tables.is_some() {
                        let mut gw1_sq = 0.0f64;
                        let mut gw2_sq = 0.0f64;
                        let mut w1_sq = 0.0f64;
                        let mut w2_sq = 0.0f64;
                        let mut wd_cnt1 = 0usize;
                        let mut wd_cnt2 = 0usize;
                        for sb in s3_blks {
                            if let Some(ref wb) = sb.wigner {
                                gw1_sq += drv.dtoh_copy(&wb.grad_w1)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                                gw2_sq += drv.dtoh_copy(&wb.grad_w2)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                                let w1q = drv.dtoh_copy(&wb.w1_q12)?;
                                let w2q = drv.dtoh_copy(&wb.w2_q12)?;
                                w1_sq += w1q.iter().map(|&x| (x as f64 / 4096.0).powi(2)).sum::<f64>();
                                w2_sq += w2q.iter().map(|&x| (x as f64 / 4096.0).powi(2)).sum::<f64>();
                                wd_cnt1 += w1q.len();
                                wd_cnt2 += w2q.len();
                            }
                        }
                        println!(
                            "[WIGNER-D step={:4}] null={} | grad_w1={:.3e} grad_w2={:.3e} w1_rms={:.5} w2_rms={:.5}",
                            step, gcfg.wigner_d_null.as_str(),
                            gw1_sq.sqrt() * inv_tok_arg as f64,
                            gw2_sq.sqrt() * inv_tok_arg as f64,
                            (w1_sq / wd_cnt1.max(1) as f64).sqrt(),
                            (w2_sq / wd_cnt2.max(1) as f64).sqrt(),
                        );
                    }
                }
                if let Some((kw, nw, abt, tat, mkl, msl)) = last_p2a_stats {
                    let mode_str = if gcfg.surprise_bwd_random {
                        "random-null"
                    } else if gcfg.surprise_bwd_keep >= 1.0 {
                        "off-compact"
                    } else {
                        "top-surprise"
                    };
                    println!(
                        "[P2A   step={:4}] mode={} keep={:.3} W={} | win={}/{} tok={}/{} | mean_kept_loss={:.4} mean_skipped_loss={:.4}",
                        step, mode_str, gcfg.surprise_bwd_keep, gcfg.surprise_bwd_win, kw, nw, abt, tat, mkl, msl
                    );
                }
                // P0 window stats since the last log line.
                println!(
                    "[P0    step={:4}] route_entropy mean={:.4} min_block_step={:.4} (1.0=uniform over {} experts, {} samples) | grad_norm mean={:.4} max={:.4} clipped={}/{} steps",
                    step,
                    if ent_n > 0 { ent_sum / ent_n as f64 } else { f64::NAN },
                    ent_min,
                    ne,
                    ent_n,
                    if gnorm_n > 0 { gnorm_sum / gnorm_n as f64 } else { f64::NAN },
                    gnorm_max,
                    clip_hits,
                    gnorm_n
                );
                ent_sum = 0.0;
                ent_min = f64::INFINITY;
                ent_n = 0;
                gnorm_sum = 0.0;
                gnorm_max = 0.0;
                gnorm_n = 0;
                clip_hits = 0;
            }
        } else if step == 1 || step % log_every == 0 || step == gcfg.steps {
            drv.synchronize()?;
            if let (false, Some(ref rp), Some((_, ref mut d_rlvr_ce, ref mut d_rlvr_loss, _, _))) = (is_replay_step, &rlvr_plan, &mut rlvr_gpu) {
                let ce_h = drv.dtoh_copy(d_rlvr_ce)?;
                let rl_h = drv.dtoh_copy(d_rlvr_loss)?;
                let (mut ps, mut pc, mut fs, mut fc, mut rsum) = (0.0f64, 0usize, 0.0f64, 0usize, 0.0f64);
                for (i, &pm) in rp.mb_pass_msk[rlvr_mb].iter().enumerate() {
                    if pm == 0 { continue; }
                    let c = ce_h[i] as f64;
                    let r = rl_h[i] as f64;
                    if !c.is_finite() || !r.is_finite() {
                        return Err(format!("NaN/Inf RLVR loss at step {step}!").into());
                    }
                    rsum += r;
                    if pm == 1 { ps += c; pc += 1; } else { fs += c; fc += 1; }
                }
                let pn = ps / pc.max(1) as f64;
                let fn_ = fs / fc.max(1) as f64;
                if first_train_nll.is_none() { first_train_nll = Some(pn); }
                last_train_nll = pn;
                println!(
                    "[RLVR  step={:4}/{}] pass_nll={:.4} fail_nll={:.4} margin={:+.4} | rlvr_obj={:.4} | lr={:.6}",
                    step, gcfg.steps, pn, fn_, fn_ - pn, rsum / (pc + fc).max(1) as f64, lr_step
                );
            } else {
                let acc = drv.dtoh_copy(&d_accum_loss)?;
                let cnt = (acc[1] as f64).max(1.0);
                let nll = (acc[0] as f64) / cnt;
                if !nll.is_finite() {
                    return Err(format!("NaN/Inf loss detected at step {step}!").into());
                }
                if first_train_nll.is_none() { first_train_nll = Some(nll); }
                last_train_nll = nll;
                let dt = last_log_time.elapsed().as_secs_f64().max(1e-6);
                let toks_since = (step - last_log_step).max(1) * n_tok;
                let tps = (toks_since as f64) / dt;
                last_log_time = Instant::now();
                last_log_step = step;
                println!(
                    "[TRAIN step={:4}/{}] NLL={:.4} | BPT={:.3} | Top1={:.2}% | lr={:.5} | {:.0} tok/s",
                    step, gcfg.steps, nll, nll / LN_2, (acc[2] as f64) * 100.0 / cnt, lr_step, tps
                );
            }
        }

        if rlvr_plan.is_none() && (step % gcfg.eval_every == 0 || step == gcfg.steps) {
            s3_state.s3a_eval_active_sum = 0;
            s3_state.s3a_eval_tok_sum = 0;
            let (hopf_ev_val, s3c_ev_val) = if hopf2i_ham && !hopf_permuted && !moe_2i2i {
                let h_ev = match (&p13_kernels, &mut hopf_state) {
                    (Some(pk), Some((_, ref mut h_blks, _))) => Some((pk, h_blks.as_mut_slice(), &mut b1_bufs, &mut fwd_i8)),
                    _ => None,
                };
                (h_ev, None)
            } else if uor_addr || uor_addr4 || moe_2i2i {
                let s_ev = p13_kernels.as_ref().map(|pk| Stage3CEval {
                    pk,
                    uor4_blks: uor4_state.as_mut().map(|(_, ub4, _)| ub4.as_mut_slice()),
                    uor_blks: uor_state.as_mut().map(|(_, ub, _)| ub.as_mut_slice()),
                    hopf_blks: if moe_2i2i { hopf_state.as_mut().map(|(_, hb, _)| hb.as_mut_slice()) } else { None },
                    moe_state: moe_state.as_mut().map(|(mt, mb, ms)| (mt, mb.as_mut_slice(), ms)),
                    b1_b: &mut b1_bufs,
                    fi8_b: &mut fwd_i8,
                    moe_scales_q15: (moe_cb_q15, moe_cd_q15),
                });
                (None, s_ev)
            } else {
                (None, None)
            };
            last_val = run_eval_pass(
                &drv, &kernels, cfg, s_inter, ro_dim, val_tokens, val_mask, eval_batches, gcfg.batch, gcfg.seq_len,
                &mut d_tokens, &mut d_targets, &mut d_mask, &mut d_spk, &mut d_carriers, &mut d_q_proj, &mut d_k_proj,
                &mut d_final_act_pos, &mut d_final_act_neg, &mut d_ro_vec, &mut d_ro_act_pos, &mut d_ro_act_neg,
                &mut d_pred_tok, &mut d_accum_loss, &mut d_embed_q8, &mut gpu_blocks,
                &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_voc_pos, &mut d_voc_neg, &mut d_voc_scale, &mut d_voc_bias,
                None,
                if s3a_active || s3b_active { Some(&mut s3_state) } else { None },
                match (&p13_kernels, &mut s3_native_state) {
                    (Some(pk), Some((tbl, blks, _))) => Some((pk, tbl, blks.as_mut_slice())),
                    _ => None,
                },
                hopf_ev_val,
                s3c_ev_val,
                p13_kernels.as_ref(),
                Some((&mut d_final_act_i8, &mut d_ro_act_i8, &mut d_voc_i8)),
                match (&p13_kernels, &mut engram_state) {
                    (Some(pk), Some(eng)) => Some((pk, eng)),
                    _ => None,
                },
            )?;
            let val_bpb = last_val.bpt / avg_bytes_per_tok;
            println!(
                "[VAL   step={:4}/{}] NLL={:.4} | BPT={:.3} | est_BPB={:.3} (vs Uni={:+.3}, Bi={:+.3}) | Serve_Top1={:.2}% (n={:.0})",
                step, gcfg.steps, last_val.nll, last_val.bpt, val_bpb,
                val_bpb - ngram_base.unigram_bpb, val_bpb - ngram_base.bigram_bpb,
                last_val.top1_tok_acc_pct, last_val.count
            );
            if s3a_active && s3_state.s3a_eval_tok_sum > 0 {
                let eval_frac = s3_state.s3a_eval_active_sum as f64 / s3_state.s3a_eval_tok_sum as f64;
                println!(
                    "[STAGE3A-VAL step={:4}] eval_active_frac={:.4} ({}/{}) b_s3a={} active_blocks={:.2}",
                    step, eval_frac, s3_state.s3a_eval_active_sum, s3_state.s3a_eval_tok_sum,
                    s3_state.b_s3a_q8, effective_active_blocks_3a(nb, s3_state.s3a_split, eval_frac as f32)
                );
            }
            // P0: turn-aligned held-out metric; when present it selects the best checkpoint.
            let mut valt_improved = false;
            if let Some(ref vs) = val_turn_starts {
                let (hopf_ev_vt2, s3c_ev_vt2) = if hopf2i_ham && !hopf_permuted && !moe_2i2i {
                    let h_ev = match (&p13_kernels, &mut hopf_state) {
                        (Some(pk), Some((_, ref mut h_blks, _))) => Some((pk, h_blks.as_mut_slice(), &mut b1_bufs, &mut fwd_i8)),
                        _ => None,
                    };
                    (h_ev, None)
                } else if uor_addr || uor_addr4 || moe_2i2i {
                    let s_ev = p13_kernels.as_ref().map(|pk| Stage3CEval {
                        pk,
                        uor4_blks: uor4_state.as_mut().map(|(_, ub4, _)| ub4.as_mut_slice()),
                        uor_blks: uor_state.as_mut().map(|(_, ub, _)| ub.as_mut_slice()),
                        hopf_blks: if moe_2i2i { hopf_state.as_mut().map(|(_, hb, _)| hb.as_mut_slice()) } else { None },
                        moe_state: moe_state.as_mut().map(|(mt, mb, ms)| (mt, mb.as_mut_slice(), ms)),
                        b1_b: &mut b1_bufs,
                        fi8_b: &mut fwd_i8,
                        moe_scales_q15: (moe_cb_q15, moe_cd_q15),
                    });
                    (None, s_ev)
                } else {
                    (None, None)
                };
                let vt = run_eval_pass(
                    &drv, &kernels, cfg, s_inter, ro_dim, val_tokens, val_mask, eval_batches, gcfg.batch, gcfg.seq_len,
                    &mut d_tokens, &mut d_targets, &mut d_mask, &mut d_spk, &mut d_carriers, &mut d_q_proj, &mut d_k_proj,
                    &mut d_final_act_pos, &mut d_final_act_neg, &mut d_ro_vec, &mut d_ro_act_pos, &mut d_ro_act_neg,
                    &mut d_pred_tok, &mut d_accum_loss, &mut d_embed_q8, &mut gpu_blocks,
                    &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_voc_pos, &mut d_voc_neg, &mut d_voc_scale, &mut d_voc_bias,
                    Some(vs),
                    if s3a_active || s3b_active { Some(&mut s3_state) } else { None },
                    match (&p13_kernels, &mut s3_native_state) {
                        (Some(pk), Some((tbl, blks, _))) => Some((pk, tbl, blks.as_mut_slice())),
                        _ => None,
                    },
                    hopf_ev_vt2,
                    s3c_ev_vt2,
                    p13_kernels.as_ref(),
                    Some((&mut d_final_act_i8, &mut d_ro_act_i8, &mut d_voc_i8)),
                    match (&p13_kernels, &mut engram_state) {
                        (Some(pk), Some(eng)) => Some((pk, eng)),
                        _ => None,
                    },
                )?;
                println!(
                    "[VALT  step={:4}/{}] turn-aligned NLL={:.4} | PPL={:.2} | Serve_Top1={:.2}% (n={:.0})",
                    step, gcfg.steps, vt.nll, vt.nll.exp(), vt.top1_tok_acc_pct, vt.count
                );
                if vt.nll < best_valt_nll {
                    best_valt_nll = vt.nll;
                    valt_improved = true;
                }
            }
            if nb > 0 && !gcfg.smoke_test {
                let emb_host = drv.dtoh_copy(&d_embed_q8)?;
                let emb_rms = (emb_host.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                    / (emb_host.len().max(1) as f64))
                    .sqrt();
                let car_host = drv.dtoh_copy(&d_carriers)?;
                let mut sum_sq = 0.0f64;
                let mut sum_v = 0.0f64;
                for &v in &car_host {
                    let f = v as f64;
                    sum_sq += f * f;
                    sum_v += f;
                }
                let car_rms = (sum_sq / (car_host.len().max(1) as f64)).sqrt();
                let car_mean = sum_v / (car_host.len().max(1) as f64);
                let last_b = &gpu_blocks[nb - 1];
                let wc_h = drv.dtoh_copy(&last_b.w_conv)?;
                let wsh_h = drv.dtoh_copy(&last_b.w_sh_out)?;
                let wq_h = drv.dtoh_copy_prefix(&last_b.wq_scale, last_b.wq_rows)?;
                let wk_h = drv.dtoh_copy(&last_b.wk_scale)?;
                let wv_h = drv.dtoh_copy(&last_b.wv_scale)?;
                let wg_h = drv.dtoh_copy(&last_b.wgate_scale)?;
                // Reported in Q10 units in every mode (modes 5|6: |Q18| >> 8), saturated at the mode's clamp.
                let last_t = block_t_len[nb - 1].min(gcfg.seq_len).max(1);
                let hmem_sample: Vec<i32> = if gcfg.mem_mode >= 5 {
                    drv.dtoh_copy_prefix(&last_b.saved_hmem_q18, last_t * d * kernels.shm)?
                        .iter()
                        .map(|&x| x.abs() >> 8)
                        .collect()
                } else {
                    drv.dtoh_copy_prefix(&last_b.saved_hmem, last_t * d * ASSOC_MODES_V6)?
                        .iter()
                        .map(|&x| x as i32)
                        .collect()
                };
                let mut max_hmem = 0i32;
                let mut hmem_sat_cnt = 0usize;
                for &x in &hmem_sample {
                    let ax = x.abs();
                    if ax > max_hmem {
                        max_hmem = ax;
                    }
                    if ax >= 16384 {
                        hmem_sat_cnt += 1;
                    }
                }
                let hmem_sat_pct = (hmem_sat_cnt as f64) * 100.0 / (hmem_sample.len().max(1) as f64);
                let sup_h = drv.dtoh_copy(&last_b.shared_up_scale)?;
                let sdn_h = drv.dtoh_copy(&last_b.shared_dn_scale)?;
                let voc_h = drv.dtoh_copy(&d_voc_scale)?;
                let max_wc = wc_h.iter().map(|&x| (x as i32).abs()).max().unwrap_or(0) as f64 / 1024.0;
                let max_wsh = wsh_h.iter().map(|&x| (x as i32).abs()).max().unwrap_or(0) as f64 / 1024.0;
                let avg_wq = wq_h.iter().map(|&x| x as f64).sum::<f64>() / (wq_h.len().max(1) as f64);
                let avg_wk = wk_h.iter().map(|&x| x as f64).sum::<f64>() / (wk_h.len().max(1) as f64);
                let avg_wv = wv_h.iter().map(|&x| x as f64).sum::<f64>() / (wv_h.len().max(1) as f64);
                let avg_wg = wg_h.iter().map(|&x| x as f64).sum::<f64>() / (wg_h.len().max(1) as f64);
                let avg_sup = sup_h.iter().map(|&x| x as f64).sum::<f64>() / (sup_h.len().max(1) as f64);
                let avg_sdn = sdn_h.iter().map(|&x| x as f64).sum::<f64>() / (sdn_h.len().max(1) as f64);
                let avg_voc = voc_h.iter().map(|&x| x as f64).sum::<f64>() / (voc_h.len().max(1) as f64);
                println!(
                    "[XRAY  step={:4}] embed_rms={:.1} | carrier_rms={:.1} | carrier_mean={:+.1} | b{}_max|hmem|={} (sat={:.2}%) | b{}_max|w_conv|={:.3} | b{}_max|w_sh_out|={:.3} | b{}_q/k_sc={:.1}/{:.1} | b{}_v/g_sc={:.1}/{:.1} | b{}_up_sc={:.1} | b{}_dn_sc={:.1} | voc_sc={:.1}",
                    step, emb_rms, car_rms, car_mean, nb - 1, max_hmem, hmem_sat_pct, nb - 1, max_wc, nb - 1, max_wsh, nb - 1, avg_wq, avg_wk, nb - 1, avg_wv, avg_wg, nb - 1, avg_sup, nb - 1, avg_sdn, avg_voc
                );
            }
            if !gcfg.smoke_test && !gcfg.diag_bigram && !gcfg.freeze_blocks && step >= 500 && step == gcfg.eval_every {
                if last_val.nll >= ngram_base.unigram_nll - 1.0 {
                    return Err(format!(
                        "EARLY-STOP HEALTH GATE: at step {} full-model val NLL {:.3} failed to beat Unigram-1.0 ({:.3})! Stopping early to save GPU time.",
                        step, last_val.nll, ngram_base.unigram_nll - 1.0
                    ).into());
                }
            }
            if gcfg.weight_code == 3 || hopf2i_ham || uor_addr || uor_addr4 {
                let ovf = drv.dtoh_copy(&d_v10_ovf)?[0];
                println!(
                    "[{}] step={} overflow_groups={} (cumulative since start)",
                    if v10_exportable { "V10" } else if uor_addr || uor_addr4 || moe_2i2i { "STAGE3C" } else { "STAGE2B" },
                    step, ovf
                );
            }
            let improved = if val_turn_starts.is_some() { valt_improved } else { last_val.nll < best_val_nll };
            if gcfg.weight_code != 0 && improved {
                // Bake-off arms: the CPU/export path is ternary, so no checkpoint or parity here.
                best_val_nll = best_val_nll.min(last_val.nll);
                println!(
                    "[BEST  step={:4}/{}] New best val NLL={:.4} (est_BPB={:.3}) | weight code {} (no export)",
                    step, gcfg.steps, last_val.nll, val_bpb, gcfg.weight_code
                );
            }
            if !gcfg.smoke_test && !gcfg.diag_bigram && !gcfg.freeze_blocks && improved && gcfg.weight_code == 0 {
                best_val_nll = best_val_nll.min(last_val.nll);
                let cand_bpb_x1000 = (val_bpb * 1000.0).round().clamp(0.0, 65000.0) as u32;
                let mut cand = download_model_from_gpu(
                    &drv, cfg, s_inter, ro_dim, kernels.shm, &d_embed_q8, &gpu_blocks,
                    &d_ro_pos, &d_ro_neg, &d_ro_scale, &d_voc_pos, &d_voc_neg, &d_voc_scale, &d_voc_bias,
                    (prev_steps + step) as u32, cand_bpb_x1000, 0,
                )?;
                cand.mem_mode = gcfg.mem_mode;
                if let Some(ref eng) = engram_state {
                    cand.engram = Some(eng.export_params(&drv)?);
                }
                let cand_chk = verify_full_model_gpu_cpu_parity(
                    &drv, &kernels, cfg, s_inter, ro_dim, &cand, &mut d_embed_q8, &mut gpu_blocks,
                    &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_voc_pos, &mut d_voc_neg, &mut d_voc_scale, &mut d_voc_bias,
                    None, None, None, None, None, p13_kernels.as_ref(), None, None,
                    match (&p13_kernels, &mut engram_state) {
                        (Some(pk), Some(eng)) => Some((pk, eng)),
                        _ => None,
                    },
                )?;
                cand.header.parity_checksum = cand_chk;
                println!(
                    "[BEST  step={:4}/{}] New best val NLL={:.4} (est_BPB={:.3}) | GPU==CPU parity=0x{:016x} | cursor={}",
                    step, gcfg.steps, last_val.nll, val_bpb, cand_chk, cursor
                );
                best_ckpt = Some((step, last_val, cand));
            }
        }
        if gcfg.save_steps.contains(&step) && (!gcfg.s3_harmonics_native || gcfg.s3_primary) {
            // A multiple of --eval-every (checked at start), so last_val is this step's val pass.
            let sp = format!("{}.step{}.uor-lut", gcfg.out_path.strip_suffix(".uor-lut").unwrap_or(&gcfg.out_path), step);
            let s3b_exp = if s3b_active {
                gcfg.stage3b_layout.map(|l| (l, s3b_stride, &mut s3_state.w_up_inj, s3_state.cl06.as_mut()))
            } else {
                None
            };
            let s3p_exp = match (&p13_kernels, &mut s3_native_state) {
                (Some(pk), Some((ref mut tbl, ref mut blks, _))) if tbl.s3_primary => {
                    Some((pk, tbl, blks.as_mut_slice()))
                }
                _ => None,
            };
            let hopf_exp = match (&p13_kernels, &mut hopf_state) {
                (Some(pk), Some((ref mut h_tbl, ref mut h_blks, _))) if exportable_ham2 => {
                    Some((pk, h_tbl, h_blks.as_mut_slice()))
                }
                _ => None,
            };
            let uor4_exp = match (&p13_kernels, &mut uor4_state) {
                (Some(pk), Some((_, ref mut u4_blks, _))) if exportable_tile4 => {
                    Some((pk, u4_blks.as_mut_slice()))
                }
                _ => None,
            };
            let moe_exp = moe_state
                .as_mut()
                .filter(|_| exportable_tile4)
                .map(|(m_tbl, m_blks, ms)| (m_tbl, m_blks.as_mut_slice(), ms, (moe_cb_q15, moe_cd_q15)));
            let csr_exp = if gcfg.build_csr_topk.is_some() {
                gcfg.build_csr_topk
            } else {
                None
            };
            let mtp_save_opt = if let Some((ref heads, _)) = mtp_train {
                Some(build_mtp_params_from_train(&drv, heads, ro_dim, d)?)
            } else {
                resume_mtp.clone()
            };
            export_v10(
                &drv, &kernels, cfg, s_inter, ro_dim, &gcfg, &sp, (prev_steps + step) as u32, &last_val,
                avg_bytes_per_tok, resume_e8.as_ref(), resume_ham2.as_ref(), &mut d_embed_q8, &mut gpu_blocks,
                &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_voc_pos, &mut d_voc_neg, &mut d_voc_scale, &mut d_voc_bias,
                &mut b1_bufs, &mut fwd_i8,
                s3b_exp,
                s3p_exp,
                hopf_exp,
                uor4_exp,
                moe_exp,
                p13_kernels.as_ref(),
                csr_exp,
                resume_csr.as_ref().filter(|_| step == 0),
                mtp_save_opt,
                false,
                None,
                resume_manifest.as_ref(),
                engram_state.as_mut(),
                if s3a_active { Some((s3_state.s3a_split, s3_state.b_s3a_q8, &mut s3_state.w_s3a)) } else { None },
            )?;
        }
        if gcfg.mem_mode != 0 && matches!(step, 500 | 1000 | 2000) {
            log_wc_rms(&drv, &gpu_blocks, d, step)?;
        }
        if gcfg.stop_at_step > 0 && step >= gcfg.stop_at_step {
            println!("[STOP  step={:5}/{}] --stop-at-step reached (LR schedule kept for {} steps)", step, gcfg.steps, gcfg.steps);
            break;
        }
    }

    if let Some(ev_before) = rlvr_prose_val_before {
        let (hopf_ev_post, s3c_ev_post) = if hopf2i_ham && !hopf_permuted && !moe_2i2i {
            let h_ev = match (&p13_kernels, &mut hopf_state) {
                (Some(pk), Some((_, ref mut h_blks, _))) => Some((pk, h_blks.as_mut_slice(), &mut b1_bufs, &mut fwd_i8)),
                _ => None,
            };
            (h_ev, None)
        } else if uor_addr || uor_addr4 || moe_2i2i {
            let s_ev = p13_kernels.as_ref().map(|pk| Stage3CEval {
                pk,
                uor4_blks: uor4_state.as_mut().map(|(_, ub4, _)| ub4.as_mut_slice()),
                uor_blks: uor_state.as_mut().map(|(_, ub, _)| ub.as_mut_slice()),
                hopf_blks: if moe_2i2i { hopf_state.as_mut().map(|(_, hb, _)| hb.as_mut_slice()) } else { None },
                moe_state: moe_state.as_mut().map(|(mt, mb, ms)| (mt, mb.as_mut_slice(), ms)),
                b1_b: &mut b1_bufs,
                fi8_b: &mut fwd_i8,
                moe_scales_q15: last_moe_scales_q15,
            });
            (None, s_ev)
        } else {
            (None, None)
        };
        let ev_after = run_eval_pass(
            &drv, &kernels, cfg, s_inter, ro_dim, val_tokens, val_mask, eval_batches, gcfg.batch, gcfg.seq_len,
            &mut d_tokens, &mut d_targets, &mut d_mask, &mut d_spk, &mut d_carriers, &mut d_q_proj, &mut d_k_proj,
            &mut d_final_act_pos, &mut d_final_act_neg, &mut d_ro_vec, &mut d_ro_act_pos, &mut d_ro_act_neg,
            &mut d_pred_tok, &mut d_accum_loss, &mut d_embed_q8, &mut gpu_blocks,
            &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_voc_pos, &mut d_voc_neg, &mut d_voc_scale, &mut d_voc_bias,
            None,
            if s3a_active || s3b_active { Some(&mut s3_state) } else { None },
            match (&p13_kernels, &mut s3_native_state) {
                (Some(pk), Some((tbl, blks, _))) => Some((pk, tbl, blks.as_mut_slice())),
                _ => None,
            },
            hopf_ev_post,
            s3c_ev_post,
            p13_kernels.as_ref(),
            Some((&mut d_final_act_i8, &mut d_ro_act_i8, &mut d_voc_i8)),
            match (&p13_kernels, &mut engram_state) {
                (Some(pk), Some(eng)) => Some((pk, eng)),
                _ => None,
            },
        )?;
        if !ev_after.nll.is_finite() {
            return Err("NaN/Inf in RLVR prose val after".into());
        }
        println!(
            "[RLVR-PROSE-VAL-AFTER] NLL={:.4} (delta={:+.4}) | BPT={:.3} | Top1={:.2}% (delta={:+.2}pp, n={:.0})",
            ev_after.nll, ev_after.nll - ev_before.nll,
            ev_after.bpt,
            ev_after.top1_tok_acc_pct, ev_after.top1_tok_acc_pct - ev_before.top1_tok_acc_pct,
            ev_after.count
        );
        last_val = ev_after;
    }

    let total_secs = t_train_start.elapsed().as_secs_f64().max(1e-6);
    // Steps this run completed (--stop-at-step ends the loop early; --steps alone sets the LR schedule).
    let steps_done = if gcfg.stop_at_step > 0 { gcfg.stop_at_step.min(gcfg.steps) } else { gcfg.steps };
    let total_trained_tokens = steps_done * n_tok;
    let avg_train_tps = (total_trained_tokens as f64) / total_secs;
    let ms_per_step = (total_secs * 1000.0) / (steps_done.max(1) as f64);
    println!(
        "[DONE TRAIN] {} steps ({:.2}M tokens, next_cursor={}) in {:.1}s ({:.0} train tok/s) | train NLL {:.4} -> {:.4} | val NLL {:.4} -> {:.4}",
        steps_done, (total_trained_tokens as f64) / 1e6, cursor, total_secs, avg_train_tps,
        first_train_nll.unwrap_or(val_init.nll), last_train_nll, val_init.nll, last_val.nll
    );
    println!(
        "[P13-SPEED] steps={} | {:.2} ms/step | {:.0} train tok/s | tc_trunk={} | s3_harmonics_native={} | s3_primary={} | L_max={} | null={} | grad_route={}",
        steps_done, ms_per_step, avg_train_tps, gcfg.tc_trunk, gcfg.s3_harmonics_native, gcfg.s3_primary, gcfg.s3_bandlimit, gcfg.s3_null.as_str(), gcfg.s3_grad_route.as_str()
    );

    if v10_exportable {
        if gcfg.s3_harmonics_native && !gcfg.s3_primary {
            println!("[STAGE3] Skipping UORL v10 export (custom native topology)");
        } else {
            let s3b_exp = if s3b_active {
                gcfg.stage3b_layout.map(|l| (l, s3b_stride, &mut s3_state.w_up_inj, s3_state.cl06.as_mut()))
            } else {
                None
            };
            let s3p_exp = match (&p13_kernels, &mut s3_native_state) {
                (Some(pk), Some((ref mut tbl, ref mut blks, _))) if tbl.s3_primary => {
                    Some((pk, tbl, blks.as_mut_slice()))
                }
                _ => None,
            };
            let hopf_exp = match (&p13_kernels, &mut hopf_state) {
                (Some(pk), Some((ref mut h_tbl, ref mut h_blks, _))) if exportable_ham2 => {
                    Some((pk, h_tbl, h_blks.as_mut_slice()))
                }
                _ => None,
            };
            let uor4_exp = match (&p13_kernels, &mut uor4_state) {
                (Some(pk), Some((_, ref mut u4_blks, _))) if exportable_tile4 => {
                    Some((pk, u4_blks.as_mut_slice()))
                }
                _ => None,
            };
            let moe_exp = moe_state
                .as_mut()
                .filter(|_| exportable_tile4)
                .map(|(m_tbl, m_blks, ms)| (m_tbl, m_blks.as_mut_slice(), ms, last_moe_scales_q15));
            let mtp_final_opt = if let Some((ref heads, _)) = mtp_train {
                Some(build_mtp_params_from_train(&drv, heads, ro_dim, d)?)
            } else {
                resume_mtp.clone()
            };
            export_v10(
                &drv, &kernels, cfg, s_inter, ro_dim, &gcfg, &gcfg.out_path, (prev_steps + steps_done) as u32, &last_val,
                avg_bytes_per_tok, resume_e8.as_ref(), resume_ham2.as_ref(), &mut d_embed_q8, &mut gpu_blocks,
                &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_voc_pos, &mut d_voc_neg, &mut d_voc_scale, &mut d_voc_bias,
                &mut b1_bufs, &mut fwd_i8,
                s3b_exp,
                s3p_exp,
                hopf_exp,
                uor4_exp,
                moe_exp,
                p13_kernels.as_ref(),
                gcfg.build_csr_topk,
                resume_csr.as_ref().filter(|_| steps_done == 0 && rlvr_plan.is_none()),
                mtp_final_opt,
                gcfg.train_csr_centroids,
                if csr_samp_tgts.is_empty() { None } else { Some((&csr_samp_i8, &csr_samp_tgts)) },
                resume_manifest.as_ref(),
                engram_state.as_mut(),
                if s3a_active { Some((s3_state.s3a_split, s3_state.b_s3a_q8, &mut s3_state.w_s3a)) } else { None },
            )?;
            if mtp_train.is_some() && !gcfg.smoke_test {
                if let Some(ref dpath) = gcfg.tokens_path {
                    run_eval_mtp(&gcfg.out_path, dpath, gcfg.mask_path.as_deref(), 8, gcfg.batch.min(4), gcfg.seq_len.min(512))?;
                }
            }
        }
        return Ok(());
    }

    if hopf2i_ham || uor_addr || uor_addr4 || moe_2i2i {
        if let (Some(pk), Some((ref mut h_tbl, ref mut h_blks, ref mut d_recon))) = (&p13_kernels, &mut hopf_state) {
            let nb_last = gpu_blocks.len() - 1;
            let null_ptr: CUdeviceptr = 0;
            for &bi in &[0usize, nb_last] {
                let gb = &mut gpu_blocks[bi];
                let hb = &mut h_blks[bi];
                for which in 0..2 {
                    let (name, rows, cols, q_sh_param, dq, wa, wb, gp) = if which == 0 {
                        (
                            "up", eff_ne * eff_inter, d,
                            if hb.opt_low_state { hb.up_q_w15.as_param() } else { hb.up_q_shadow.as_param() },
                            &mut gb.up_deq, &mut hb.up_w8_a, &mut hb.up_w8_b, &mut hb.up_g,
                        )
                    } else {
                        (
                            "down", eff_ne * d, eff_inter,
                            if hb.opt_low_state { hb.down_q_w15.as_param() } else { hb.down_q_shadow.as_param() },
                            &mut gb.down_deq, &mut hb.down_w8_a, &mut hb.down_w8_b, &mut hb.down_g,
                        )
                    };
                    drv.zero_buf(d_recon)?;
                    let mut n_i32 = rows as i32;
                    let mut k_i32 = cols as i32;
                    let mut r_i32 = h_tbl.r;
                    let mut fm_i32 = h_tbl.fibre_mode;
                    let num_groups = (rows / 4) * (cols / 64);
                    let mut qp = [
                        q_sh_param, h_tbl.quats_f32.as_param(), h_tbl.coset_table.as_param(),
                        h_tbl.z_phi_a.as_param(), h_tbl.z_phi_b.as_param(), dq.as_param(),
                        wa.as_param(), wb.as_param(), gp.as_param(),
                        null_param(&null_ptr), null_param(&null_ptr),
                        d_v10_ovf.as_param(), fwd_i8.bad.as_param(), d_recon.as_param(),
                        null_param(&null_ptr),
                        arg_ptr(&mut n_i32), arg_ptr(&mut k_i32), arg_ptr(&mut r_i32), arg_ptr(&mut fm_i32),
                    ];
                    let f_qe = if hb.opt_low_state { pk.hopf2i_ham_quantize_expand_q15 } else { pk.hopf2i_ham_quantize_expand };
                    unsafe {
                        drv.launch(f_qe, (num_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut qp)?;
                    }
                    drv.synchronize()?;
                    let rh = drv.dtoh_copy(d_recon)?;
                    println!(
                        "[BAKEOFF-RECON] block {bi} expert {name}: rel_sq_err={:.4} (compact q_shadow)",
                        (rh[0] as f64) / (rh[1] as f64).max(1e-30)
                    );
                }
            }
        }
        if let (Some(pk), Some((ref mut ua_tbl, ref mut u_blks, ref mut d_recon))) = (&p13_kernels, &mut uor_state) {
            let nb_last = gpu_blocks.len() - 1;
            let mut kt_i32 = ua_tbl.k_tiles as i32;
            for &bi in &[0usize, nb_last] {
                let gb = &mut gpu_blocks[bi];
                let ub = &mut u_blks[bi];
                for which in 0..2 {
                    let (name, rows, cols, w_sh, cb_i8, cb_inv, dq, w8, tids, syms, qt, gp) = if which == 0 {
                        (
                            "up", eff_ne * eff_inter, d, &mut gb.up_shadow,
                            &mut ub.up_cb_i8, &mut ub.up_cb_inv_norm, &mut gb.up_deq, &mut ub.up_w8,
                            &mut ub.up_tile_ids, &mut ub.up_syms, &mut ub.up_q_tiles, &mut ub.up_g,
                        )
                    } else {
                        (
                            "down", eff_ne * d, eff_inter, &mut gb.down_shadow,
                            &mut ub.down_cb_i8, &mut ub.down_cb_inv_norm, &mut gb.down_deq, &mut ub.down_w8,
                            &mut ub.down_tile_ids, &mut ub.down_syms, &mut ub.down_q_tiles, &mut ub.down_g,
                        )
                    };
                    drv.zero_buf(d_recon)?;
                    let (mut n_i32, mut k_i32) = (rows as i32, cols as i32);
                    let num_slots = (rows / 8) * (cols / 8);
                    let mut qp = [
                        w_sh.as_param(), cb_i8.as_param(), cb_inv.as_param(),
                        ua_tbl.cl_perm.as_param(), ua_tbl.cl_sign.as_param(), ua_tbl.cl_inv.as_param(),
                        dq.as_param(), w8.as_param(), tids.as_param(), syms.as_param(), qt.as_param(), gp.as_param(),
                        d_v10_ovf.as_param(), d_recon.as_param(),
                        arg_ptr(&mut n_i32), arg_ptr(&mut k_i32), arg_ptr(&mut kt_i32),
                    ];
                    unsafe {
                        drv.launch(pk.uor_addr_quantize_expand, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)?;
                    }
                    drv.synchronize()?;
                    let rh = drv.dtoh_copy(d_recon)?;
                    println!(
                        "[BAKEOFF-RECON] block {bi} expert {name}: rel_sq_err={:.4} (uor-addr K={})",
                        (rh[0] as f64) / (rh[1] as f64).max(1e-30), ua_tbl.k_tiles
                    );
                }
            }
        }
        if let (Some(pk), Some((ref mut ua4_tbl, ref mut u4_blks, ref mut d_recon))) = (&p13_kernels, &mut uor4_state) {
            let nb_last = gpu_blocks.len() - 1;
            let mut kt_i32 = ua4_tbl.k_tiles as i32;
            for &bi in &[0usize, nb_last] {
                let gb = &mut gpu_blocks[bi];
                let ub4 = &mut u4_blks[bi];
                for which in 0..2 {
                    let (name, rows, cols, w_sh_param, cb_i8, cb_col, cb_inv, dq, w8, pslots, gp) = if which == 0 {
                        (
                            "up", eff_ne * eff_inter, d,
                            if ub4.opt_low_state { ub4.up_w_q15.as_param() } else { gb.up_shadow.as_param() },
                            &mut ub4.up_cb_i8, &mut ub4.up_cb_col_i32, &mut ub4.up_cb_inv_norm, &mut gb.up_deq, &mut ub4.up_w8,
                            &mut ub4.up_packed_slots, &mut ub4.up_g,
                        )
                    } else {
                        (
                            "down", eff_ne * d, eff_inter,
                            if ub4.opt_low_state { ub4.down_w_q15.as_param() } else { gb.down_shadow.as_param() },
                            &mut ub4.down_cb_i8, &mut ub4.down_cb_col_i32, &mut ub4.down_cb_inv_norm, &mut gb.down_deq, &mut ub4.down_w8,
                            &mut ub4.down_packed_slots, &mut ub4.down_g,
                        )
                    };
                    drv.zero_buf(d_recon)?;
                    let (mut n_i32, mut k_i32) = (rows as i32, cols as i32);
                    let num_slots = (rows / 4) * (cols / 4);
                    let mut spe_zero = 0i32;
                    let mut qp = [
                        w_sh_param, cb_i8.as_param(), cb_col.as_param(), cb_inv.as_param(),
                        ua4_tbl.b4_perm.as_param(),
                        dq.as_param(), w8.as_param(), pslots.as_param(), gp.as_param(),
                        fwd_i8.bad.as_param(), d_recon.as_param(),
                        arg_ptr(&mut n_i32), arg_ptr(&mut k_i32), arg_ptr(&mut kt_i32),
                        null_param(&null_ptr), null_param(&null_ptr), arg_ptr(&mut spe_zero),
                    ];
                    let f_qe = if ub4.opt_low_state { pk.uor_addr4_quantize_expand_q15 } else { pk.uor_addr4_quantize_expand };
                    unsafe {
                        drv.launch(f_qe, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)?;
                    }
                    drv.synchronize()?;
                    let rh = drv.dtoh_copy(d_recon)?;
                    println!(
                        "[BAKEOFF-RECON] block {bi} expert {name}: rel_sq_err={:.4} (uor-addr-tile4 K={})",
                        (rh[0] as f64) / (rh[1] as f64).max(1e-30), ua4_tbl.k_tiles
                    );
                }
            }
        }
        if moe_2i2i {
            let addr_p = s3c_addressable_params(nb, d, eff_inter);
            println!(
                "[STAGE3C] moe_2i2i=true (14,400 micro-experts, {:.2}B addressable) | weight_code={} ({}) | val NLL {:.4} -> {:.4} (best {:.4}) | Serve_Top1 {:.2}% | no .uor-lut export",
                (addr_p as f64) / 1e9, gcfg.weight_code,
                if uor_addr4 { "uor-addr-tile4 1.125 bpw (0.0188 eff)" } else if uor_addr { "uor-addr 0.41 bpw" } else { "hopf2i-ham2 2.06 bpw" },
                val_init.nll, last_val.nll, best_val_nll, last_val.top1_tok_acc_pct
            );
        } else if uor_addr4 {
            let kt = gcfg.uor_addr_tiles.clamp(1, DEFAULT_TILE4_CODEBOOK_K);
            println!(
                "[STAGE3C] weight code 7 (uor-addr-tile4 1.125 bpw, K={} canonical 4x4 -> {} rotated via B_4) | val NLL {:.4} -> {:.4} (best {:.4}) | Serve_Top1 {:.2}% | no .uor-lut export",
                kt, kt * 384, val_init.nll, last_val.nll, best_val_nll, last_val.top1_tok_acc_pct
            );
        } else if uor_addr {
            println!(
                "[STAGE3C] weight code 6 (uor-addr 0.41 bpw, K={} canonical -> {} rotated) | val NLL {:.4} -> {:.4} (best {:.4}) | Serve_Top1 {:.2}% | no .uor-lut export",
                gcfg.uor_addr_tiles.clamp(16, 65_536), gcfg.uor_addr_tiles.clamp(16, 65_536) * 64,
                val_init.nll, last_val.nll, best_val_nll, last_val.top1_tok_acc_pct
            );
        } else {
            println!(
                "[BAKEOFF] weight code {} (hopf2i-ham{}, fibre={}) | val NLL {:.4} -> {:.4} (best {:.4}) | Serve_Top1 {:.2}% | no .uor-lut export (training-only arm)",
                gcfg.weight_code, hopf_r, match gcfg.hopf_fibre_mode { 1 => "base-only", 2 => "permuted", _ => "full" },
                val_init.nll, last_val.nll, best_val_nll, last_val.top1_tok_acc_pct
            );
        }
        return Ok(());
    }

    if gcfg.weight_code != 0 {
        // Same trained shadow, two reconstructions: the code (what this arm trained through) and the
        // v19 ternary rule (gamma = mean |w| per row, threshold gamma/2, scale rounded to 1/512).
        let nb_last = gpu_blocks.len() - 1;
        for &bi in &[0usize, nb_last] {
            for which in 0..2 {
                let (name, sh, dq, cols, ms) = if which == 0 {
                    ("up", drv.dtoh_copy(&gpu_blocks[bi].up_shadow)?, drv.dtoh_copy(&gpu_blocks[bi].up_deq)?, d, 256i32)
                } else {
                    ("down", drv.dtoh_copy(&gpu_blocks[bi].down_shadow)?, drv.dtoh_copy(&gpu_blocks[bi].down_deq)?, inter, 192i32)
                };
                let (mut e_code, mut e_tern, mut nrm) = (0.0f64, 0.0f64, 0.0f64);
                for (row, qrow) in sh.chunks(cols).zip(dq.chunks(cols)) {
                    let gamma = (row.iter().map(|x| x.abs() as f64).sum::<f64>() / cols as f64).max(1e-4);
                    let s = (gamma * 512.0).round().clamp(16.0, ms as f64) / 512.0;
                    let half = 0.5 * gamma;
                    for (&w, &q) in row.iter().zip(qrow.iter()) {
                        let w = w as f64;
                        let t = if w >= half { s } else if w <= -half { -s } else { 0.0 };
                        e_code += (q as f64 - w) * (q as f64 - w);
                        e_tern += (t - w) * (t - w);
                        nrm += w * w;
                    }
                }
                println!(
                    "[BAKEOFF-RECON] block {bi} expert {name}: rel_sq_err code={:.4} ternary={:.4} (same trained shadow)",
                    e_code / nrm.max(1e-30),
                    e_tern / nrm.max(1e-30)
                );
            }
        }
        println!(
            "[BAKEOFF] weight code {} | val NLL {:.4} -> {:.4} (best {:.4}) | Serve_Top1 {:.2}% | no .uor-lut export (training-only arm)",
            gcfg.weight_code, val_init.nll, last_val.nll, best_val_nll, last_val.top1_tok_acc_pct
        );
        return Ok(());
    }

    if gcfg.diag_bigram || gcfg.freeze_blocks {
        let final_bpb = last_val.bpt / avg_bytes_per_tok;
        let required_nll = if gcfg.freeze_blocks {
            ngram_base.unigram_nll - 1.5
        } else {
            ngram_base.unigram_nll
        };
        if last_val.nll >= required_nll {
            return Err(format!(
                "{} FAILED: val NLL {:.3} did not beat {:.3} (Unigram={:.3})!",
                mode_label, last_val.nll, required_nll, ngram_base.unigram_nll
            ).into());
        }
        println!(
            "DIAG {} PASS | val_NLL={:.4} (Uni={:.3}, Bi={:.3}) | est_BPB={:.3} | Serve_Top1={:.2}% (Bi={:.2}%)",
            if gcfg.freeze_blocks { "FROZEN-BLOCKS" } else { "BIGRAM" },
            last_val.nll, ngram_base.unigram_nll, ngram_base.bigram_nll,
            final_bpb, last_val.top1_tok_acc_pct, ngram_base.bigram_top1_pct
        );
        return Ok(());
    }

    let (exported_step, exported_val, reloaded, parity_checksum, final_bytes) =
        if let Some((b_step, b_val, b_model)) = best_ckpt.take() {
            let b_bytes = b_model.save_file(&gcfg.out_path)?;
            let mut b_reloaded = UorlV2Model::load_file(&gcfg.out_path)?;
            b_reloaded.mem_mode = gcfg.mem_mode;
            // Verify disk-reloaded 32-step parity checksum matches GPU-verified header bit-exact!
            let mut st_chk = UorlV2State::new(&b_reloaded.header);
            let mut disk_chk: u64 = 0x554F_524C_0008_0000;
            for t in 0..32usize {
                let tok = ((t * 173 + 29) % vocab) as u32;
                let phase = if (t & 1) == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
                let (pred, _, _) = forward_step_exact(&b_reloaded, &mut st_chk, tok, phase, false);
                disk_chk = disk_chk.wrapping_mul(6364136223846793005).wrapping_add(pred as u64);
            }
            if disk_chk != b_model.header.parity_checksum {
                return Err(format!(
                    "DISK RELOAD PARITY MISMATCH on best checkpoint (step {b_step}): disk=0x{disk_chk:016x} vs gpu=0x{:016x}",
                    b_model.header.parity_checksum
                ).into());
            }
            println!(
                "[FULL-MODEL PARITY] BEST-VAL CHECKPOINT (step={}/{}, val_NLL={:.4} vs final={:.4}) GPU == CPU == Disk-Reloaded UORL v8 `.uor-lut`: BIT-EXACT | checksum=0x{:016x} | size={:.2} MB ({} bytes)",
                b_step, gcfg.steps, b_val.nll, last_val.nll, disk_chk, (b_bytes as f64) / (1024.0 * 1024.0), b_bytes
            );
            (b_step, b_val, b_reloaded, disk_chk, b_bytes)
        } else {
            let final_bpb_tmp = last_val.bpt / avg_bytes_per_tok;
            let val_bpb_x1000 = (final_bpb_tmp * 1000.0).round().clamp(0.0, 65000.0) as u32;
            let mut exported = download_model_from_gpu(
                &drv, cfg, s_inter, ro_dim, kernels.shm, &d_embed_q8, &gpu_blocks,
                &d_ro_pos, &d_ro_neg, &d_ro_scale, &d_voc_pos, &d_voc_neg, &d_voc_scale, &d_voc_bias,
                (prev_steps + gcfg.steps) as u32, val_bpb_x1000, 0,
            )?;
            exported.mem_mode = gcfg.mem_mode;
            let bytes_written = exported.save_file(&gcfg.out_path)?;
            let mut reloaded = UorlV2Model::load_file(&gcfg.out_path)?;
            reloaded.mem_mode = gcfg.mem_mode;
            let parity_checksum = verify_full_model_gpu_cpu_parity(
                &drv, &kernels, cfg, s_inter, ro_dim, &reloaded, &mut d_embed_q8, &mut gpu_blocks,
                &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_voc_pos, &mut d_voc_neg, &mut d_voc_scale, &mut d_voc_bias,
                None, None, None, None, None, p13_kernels.as_ref(), None, None, None,
            )?;
            exported.header.parity_checksum = parity_checksum;
            let final_bytes = exported.save_file(&gcfg.out_path)?;
            println!(
                "[FULL-MODEL PARITY] GPU == CPU == Disk-Reloaded UORL v8 `.uor-lut`: BIT-EXACT (0 diffs across 32 tokens x {} dims) | checksum=0x{:016x} | size={:.2} MB ({} bytes)",
                d, parity_checksum, (final_bytes as f64) / (1024.0 * 1024.0), bytes_written
            );
            (gcfg.steps, last_val, reloaded, parity_checksum, final_bytes)
        };
    let final_bpb = exported_val.bpt / avg_bytes_per_tok;
    let _ = (exported_step, final_bytes);

    // Honest Rung 1 Gate (L-009: actual emitted next token; L-010: store=OFF control vs store=ON gain!)
    let rung1 = run_rung1_recall_suite(&reloaded);
    print!("[RUNG 1 L-009/L-010] ");
    for r in &rung1 {
        print!(
            "L={}: OFF={:.0}% -> ON={:.0}% (asst={:.0}%, leaks={}, U1_ok={}) | ",
            r.seq_len, r.no_mem_recall_pct, r.mem_recall_pct, r.assistant_recall_pct, r.cross_speaker_leaks, r.u1_isolation_ok
        );
    }
    println!();
    for r in &rung1 {
        if r.mem_recall_pct < 100.0 || !r.u1_isolation_ok || r.cross_speaker_leaks > 0 {
            return Err(format!(
                "HARD GATE FAILURE (RUNG 1): L={} OFF={:.0}% ON={:.0}% asst={:.0}% leaks={} U1_ok={}",
                r.seq_len, r.no_mem_recall_pct, r.mem_recall_pct, r.assistant_recall_pct, r.cross_speaker_leaks, r.u1_isolation_ok
            ).into());
        }
    }
    println!("[RUNG 1 HARD GATE] PASS (emitted-token recall 100% with store=ON vs store=OFF control, 0 leaks at 64..4096!)");

    // Clean UTF-8 aligned autoregressive samples (primary greedy + rep-pen, plus 4-prompt Rung 3 rep-pen suite!)
    let prompt_start = find_clean_prompt_start(val_tokens, decoder.as_ref(), 24);
    let prompt_len = 24usize.min(val_tokens.len().saturating_sub(prompt_start));
    let prompt_ids: Vec<u32> = val_tokens[prompt_start..prompt_start + prompt_len]
        .iter()
        .map(|&t| t as u32)
        .collect();

    let mut greedy_state = UorlV2State::new(&reloaded.header);
    let mut next_tok = 0u32;
    for &pt in &prompt_ids {
        let (pred, _, _) = forward_step_exact(&reloaded, &mut greedy_state, pt, SpeakerPhase::User, false);
        next_tok = pred;
    }
    let mut greedy_ids = Vec::with_capacity(48);
    for _ in 0..48 {
        greedy_ids.push(next_tok);
        let (pred, _, _) = forward_step_exact(&reloaded, &mut greedy_state, next_tok, SpeakerPhase::Assistant, false);
        next_tok = pred;
    }

    let mut rep_state = UorlV2State::new(&reloaded.header);
    let mut r_next = 0u32;
    let mut recent: Vec<u32> = Vec::with_capacity(64);
    for &pt in &prompt_ids {
        let (pred, _, _) = forward_step_exact(&reloaded, &mut rep_state, pt, SpeakerPhase::User, false);
        recent.push(pt);
        r_next = pred;
    }
    let mut rep_ids = Vec::with_capacity(48);
    for _ in 0..48 {
        rep_ids.push(r_next);
        recent.push(r_next);
        let win_start = recent.len().saturating_sub(24);
        let (pred, _, _) = forward_step_with_rep_penalty(
            &reloaded, &mut rep_state, r_next, SpeakerPhase::Assistant, false, &recent[win_start..], 48,
        );
        r_next = pred;
    }

    if let Some(ref dec) = decoder {
        println!("[SAMPLE PROMPT]  {}", dec.decode(&prompt_ids).replace('\n', "\\n"));
        println!("[SAMPLE GREEDY]  {}", dec.decode(&greedy_ids).replace('\n', "\\n"));
        println!("[SAMPLE REP-PEN] {}", dec.decode(&rep_ids).replace('\n', "\\n"));

        if !gcfg.smoke_test {
            let q_len = val_tokens.len() / 4;
            for p_idx in 0..4usize {
                let slice_base = p_idx * q_len;
                let sub = &val_tokens[slice_base..];
                let off = find_clean_prompt_start(sub, Some(dec), 32);
                let plen = 32usize.min(sub.len().saturating_sub(off));
                let pids: Vec<u32> = sub[off..off + plen].iter().map(|&t| t as u32).collect();
                let mut st = UorlV2State::new(&reloaded.header);
                let mut rec: Vec<u32> = Vec::with_capacity(96);
                let mut nxt = 0u32;
                for &pt in &pids {
                    let (pred, _, _) = forward_step_exact(&reloaded, &mut st, pt, SpeakerPhase::User, false);
                    rec.push(pt);
                    nxt = pred;
                }
                let mut out_ids = Vec::with_capacity(64);
                for _ in 0..64 {
                    out_ids.push(nxt);
                    rec.push(nxt);
                    let ws = rec.len().saturating_sub(24);
                    let (pred, _, _) = forward_step_with_rep_penalty(
                        &reloaded, &mut st, nxt, SpeakerPhase::Assistant, false, &rec[ws..], 48,
                    );
                    nxt = pred;
                }
                println!(
                    "[RUNG 3 PROMPT {}/4] {} => {}",
                    p_idx + 1,
                    dec.decode(&pids).replace('\n', "\\n"),
                    dec.decode(&out_ids).replace('\n', "\\n")
                );
            }

            // Direct interactive Q&A Rung 3 probes (BOTH pure greedy and rep-pen!) encoded via GPT-2 byte-level BPE
            let qa_probes = [
                "User: What is the capital of France?\nAssistant:",
                "User: Write a short Python function to reverse a string.\nAssistant:",
                "User: Explain why the sky is blue in two sentences.\nAssistant:",
            ];
            for (q_idx, q_text) in qa_probes.iter().enumerate() {
                let q_ids = dec.encode_greedy(q_text);
                if q_ids.is_empty() {
                    continue;
                }
                // 1) Pure Greedy decode
                let mut st_g = UorlV2State::new(&reloaded.header);
                let mut nxt_g = 0u32;
                for &pt in &q_ids {
                    let (pred, _, _) = forward_step_exact(&reloaded, &mut st_g, pt, SpeakerPhase::User, false);
                    nxt_g = pred;
                }
                let mut out_g = Vec::with_capacity(96);
                for gen_i in 0..96 {
                    out_g.push(nxt_g);
                    if (gen_i + 1) % 8 == 0 && dec.decode(&out_g).contains("\nUser:") {
                        break;
                    }
                    let (pred, _, _) = forward_step_exact(&reloaded, &mut st_g, nxt_g, SpeakerPhase::Assistant, false);
                    nxt_g = pred;
                }
                let dec_g = dec.decode(&out_g);
                let trim_g = match dec_g.find("\nUser:") {
                    Some(idx) => &dec_g[..idx],
                    None => dec_g.as_str(),
                };
                println!(
                    "[RUNG 3 QA GREEDY {}/3] {} => {}",
                    q_idx + 1,
                    q_text.replace('\n', "\\n"),
                    trim_g.replace('\n', "\\n")
                );

                // 2) Rep-Penalty decode
                let mut st = UorlV2State::new(&reloaded.header);
                let mut rec: Vec<u32> = Vec::with_capacity(q_ids.len() + 128);
                let mut nxt = 0u32;
                for &pt in &q_ids {
                    let (pred, _, _) = forward_step_exact(&reloaded, &mut st, pt, SpeakerPhase::User, false);
                    rec.push(pt);
                    nxt = pred;
                }
                let mut out_ids = Vec::with_capacity(128);
                for gen_i in 0..128 {
                    out_ids.push(nxt);
                    rec.push(nxt);
                    if (gen_i + 1) % 8 == 0 && dec.decode(&out_ids).contains("\nUser:") {
                        break;
                    }
                    let ws = rec.len().saturating_sub(24);
                    let (pred, _, _) = forward_step_with_rep_penalty(
                        &reloaded, &mut st, nxt, SpeakerPhase::Assistant, false, &rec[ws..], 48,
                    );
                    nxt = pred;
                }
                let decoded_full = dec.decode(&out_ids);
                let trimmed = match decoded_full.find("\nUser:") {
                    Some(idx) => &decoded_full[..idx],
                    None => decoded_full.as_str(),
                };
                println!(
                    "[RUNG 3 QA REP-PEN {}/3] {} => {}",
                    q_idx + 1,
                    q_text.replace('\n', "\\n"),
                    trimmed.replace('\n', "\\n")
                );
            }
        }
    } else {
        println!("[SAMPLE GREEDY IDS]  {:?}", &greedy_ids[..greedy_ids.len().min(24)]);
        println!("[SAMPLE REP-PEN IDS] {:?}", &rep_ids[..rep_ids.len().min(24)]);
    }

    if gcfg.smoke_test {
        if exported_val.nll > val_init.nll + 0.25 {
            return Err(format!(
                "SMOKE-TEST WARNING: validation NLL did not improve ({:.4} -> {:.4})",
                val_init.nll, exported_val.nll
            ).into());
        }
        println!(
            "GATE 2E SMOKE-TEST PASS | tier={} | val_NLL {:.4} -> {:.4} | rung1=100% | full_model_parity=BIT-EXACT | file={}",
            cfg.name, val_init.nll, exported_val.nll, gcfg.out_path
        );
    } else {
        println!(
            "GATE 2E COMPLETE | tier={} | best_step={}/{} (cum={}) | val_NLL={:.4} | val_BPT={:.3} | est_BPB={:.3} (Uni={:.3}, Bi={:.3}) | Serve_Top1={:.2}% (Bi={:.2}%) | rung1=100% | parity=0x{:016x} | next_cursor={} | file={}",
            cfg.name, exported_step, gcfg.steps, prev_steps + exported_step, exported_val.nll, exported_val.bpt, final_bpb,
            ngram_base.unigram_bpb, ngram_base.bigram_bpb,
            exported_val.top1_tok_acc_pct, ngram_base.bigram_top1_pct,
            parity_checksum, cursor, gcfg.out_path
        );
    }

    Ok(())
}

// ---------------------------------------------------------------------------------------------
// UORL v10 host helpers (weight code 3)
// ---------------------------------------------------------------------------------------------

/// Splits one block's v10 planes (all experts' rows stacked, row-major then group) into per-expert
/// matrices of `rows × cols`.
/// UORL v10 export (docs/uorl-v10-e8-spec.md) of the live state, used for the final file and for every
/// `--save-every`/`--save-at` point. It changes no live buffer, so a save point leaves training as it was.
///
/// Each expert matrix is re-quantized from its float shadow (init_only=1) into scratch planes, and the raw-G
/// overflows are counted on them (spec 5.4: the exporter fails, never saturates). The file carries the live planes,
/// and every live group must equal its scratch group (the commit kernel keeps live planes == Q(shadow)), or, on a v10
/// resume, the file's own group (a row no update has touched since the resume keeps the file's planes). A fresh run
/// therefore writes the same planes as the in-place re-quantization it replaces.
#[allow(clippy::too_many_arguments)]
fn export_v10<'a>(
    drv: &'a CudaDriver,
    kernels: &Gate1Kernels,
    cfg: TierConfig,
    s_inter: usize,
    ro_dim: usize,
    gcfg: &Gate1Config,
    out_path: &str,
    train_steps: u32,
    last_val: &EvalMetrics,
    avg_bytes_per_tok: f64,
    resume_e8: Option<&(Vec<Vec<E8ExpertMatrix>>, Vec<Vec<E8ExpertMatrix>>)>,
    resume_ham2: Option<&(Vec<Vec<Hopf2IHam2ExpertMatrix>>, Vec<Vec<Hopf2IHam2ExpertMatrix>>)>,
    d_embed_q8: &mut DeviceBuf<'_, i16>,
    gpu_blocks: &mut [GpuBlock<'_>],
    d_ro_pos: &mut DeviceBuf<'_, u64>,
    d_ro_neg: &mut DeviceBuf<'_, u64>,
    d_ro_scale: &mut DeviceBuf<'_, i16>,
    d_voc_pos: &mut DeviceBuf<'_, u64>,
    d_voc_neg: &mut DeviceBuf<'_, u64>,
    d_voc_scale: &mut DeviceBuf<'_, i16>,
    d_voc_bias: &mut DeviceBuf<'_, i16>,
    b1_bufs_arg: &mut B1Bufs<'a>,
    fwd_i8_arg: &mut FwdI8Bufs<'a>,
    mut s3b_export: Option<((usize, usize, usize), usize, &mut DeviceBuf<'_, i16>, Option<&mut Stage3BCl06Gpu<'a>>)>,
    mut s3p_export: Option<(&P13Kernels, &mut S3NativeTables<'_>, &mut [S3NativeBlock<'_>])>,
    mut hopf_export: Option<(&P13Kernels, &mut Hopf2IHamTables<'_>, &mut [Hopf2IHamBlock<'_>])>,
    mut uor4_export: Option<(&P13Kernels, &mut [UorAddr4Block<'a>])>,
    moe_export: Option<(&mut MoE2I2ITables<'a>, &mut [MoE2I2IBlock<'_>], &mut MoE2I2IScratch<'a>, (i32, i32))>,
    p13_readout: Option<&P13Kernels>,
    build_csr_topk: Option<usize>,
    preserve_csr: Option<&CsrReadoutParams>,
    mtp_export: Option<MtpParams>,
    train_csr_centroids: bool,
    csr_samples: Option<(&[i8], &[u32])>,
    preserve_manifest: Option<&V10Manifest>,
    mut engram_export: Option<&mut GpuEngram<'a>>,
    s3a_export: Option<(usize, i32, &mut DeviceBuf<'_, i16>)>,
) -> Result<u64, Box<dyn std::error::Error>> {
    let (d, inter, ne, nb) = (cfg.d_model, cfg.expert_inter, cfg.num_experts, gpu_blocks.len());
    let has_moe = moe_export.is_some();
    let (eff_ne, eff_inter) = if has_moe { (2 * MOE_2I_SIZE, MOE_2I2I_MICRO_INTER) } else { (ne, inter) };
    let n_w = ne * inter * d;
    let (mut e8_up, mut e8_down) = (Vec::new(), Vec::new());
    let (mut ham2_up_opt, mut ham2_down_opt) = (None, None);
    let (mut tile4_cb_opt, mut tile4_up_opt, mut tile4_down_opt) = (None, None, None);
    let (mut from_shadow, mut from_file, mut stray) = (0usize, 0usize, 0usize);
    let (mut ovf_exported, mut ovf_file_only) = (0i32, 0i32);
    let cb = Hopf2ICodebook::build();
    if let Some((_, ref mut u4_blks)) = uor4_export.as_mut() {
        let ucb_flat0 = drv.dtoh_copy(&u4_blks[0].up_cb_i8)?;
        let kt = ucb_flat0.len() / TILE4_ELEMS;
        let mut up_cb_i8 = Vec::with_capacity(nb);
        let mut down_cb_i8 = Vec::with_capacity(nb);
        let mut tu = Vec::with_capacity(nb);
        let mut td = Vec::with_capacity(nb);
        let mut total_slots = 0usize;
        let mut total_groups = 0usize;
        for (bi, ub4) in u4_blks.iter().enumerate() {
            let ucb_flat = drv.dtoh_copy(&ub4.up_cb_i8)?;
            let dcb_flat = drv.dtoh_copy(&ub4.down_cb_i8)?;
            let ucb_blk: Vec<[i8; TILE4_ELEMS]> = ucb_flat.chunks_exact(TILE4_ELEMS).map(|c| c.try_into().unwrap()).collect();
            let dcb_blk: Vec<[i8; TILE4_ELEMS]> = dcb_flat.chunks_exact(TILE4_ELEMS).map(|c| c.try_into().unwrap()).collect();
            up_cb_i8.push(ucb_blk);
            down_cb_i8.push(dcb_blk);

            let ups = split_tile4_planes_from_gpu(
                &drv.dtoh_copy(&ub4.up_packed_slots)?, &drv.dtoh_copy(&ub4.up_g)?,
                eff_ne, eff_inter, d,
            );
            let dns = split_tile4_planes_from_gpu(
                &drv.dtoh_copy(&ub4.down_packed_slots)?, &drv.dtoh_copy(&ub4.down_g)?,
                eff_ne, d, eff_inter,
            );
            for (e, m) in ups.iter().chain(dns.iter()).enumerate() {
                if let Err((gn, fault)) = m.validate_canonical(kt) {
                    return Err(format!("TILE4 EXPORT: block {bi} expert {e} group {gn} non-canonical: {fault:?}").into());
                }
                total_groups += m.num_groups();
                total_slots += m.num_groups() * 16;
            }
            tu.push(ups);
            td.push(dns);
        }
        from_shadow = total_groups;
        let _ = total_slots;
        tile4_cb_opt = Some(UorAddrTile4Codebooks {
            version: 1,
            k_tiles: kt as u32,
            up_cb_i8,
            down_cb_i8,
        });
        tile4_up_opt = Some(tu);
        tile4_down_opt = Some(td);
    } else if let Some((pk, h_tbl, ref mut h_blks)) = hopf_export.as_mut() {
        let n_g = n_w / V10_HAM_GROUP_SIZE;
        let mut s_deq = drv.alloc_zeros::<f32>(n_w)?;
        let mut s_wa = drv.alloc_zeros::<i8>(n_w)?;
        let mut s_wb = drv.alloc_zeros::<i8>(n_w)?;
        let mut s_idx = drv.alloc_zeros::<u8>(n_g * 48)?;
        let mut s_q = drv.alloc_zeros::<u8>(n_g * 16)?;
        let mut s_g = drv.alloc_zeros::<u16>(n_g)?;
        let mut s_ovf = drv.alloc_zeros::<i32>(1)?;
        let mut s_bad = drv.alloc_zeros::<i32>(1)?;
        let mut s_q_sh: Option<DeviceBuf<'_, f32>> = None;
        let (mut h2_up, mut h2_down) = (Vec::with_capacity(nb), Vec::with_capacity(nb));
        for (bi, hb) in h_blks.iter_mut().enumerate() {
            for which in 0..2 {
                let (rows, cols) = if which == 0 { (inter, d) } else { (d, inter) };
                drv.zero_buf(&mut s_ovf)?;
                drv.zero_buf(&mut s_bad)?;
                {
                    unsafe {
                        if hb.opt_low_state {
                            let qw = if which == 0 { &mut hb.up_q_w15 } else { &mut hb.down_q_w15 };
                            launch_hopf2i_ham_quantize_scratch_q15(
                                drv, pk, h_tbl, qw, &mut s_deq, &mut s_wa, &mut s_wb,
                                &mut s_g, &mut s_idx, &mut s_q, &mut s_ovf, &mut s_bad, ne * rows, cols,
                            )?;
                        } else {
                            let q_sh = if which == 0 { &mut hb.up_q_shadow } else { &mut hb.down_q_shadow };
                            launch_hopf2i_ham_quantize_scratch(
                                drv, pk, h_tbl, q_sh, &mut s_deq, &mut s_wa, &mut s_wb,
                                &mut s_g, &mut s_idx, &mut s_q, &mut s_ovf, &mut s_bad, ne * rows, cols,
                            )?;
                        }
                    }
                    drv.synchronize()?;
                }
                if drv.dtoh_copy(&s_bad)?[0] != 0 {
                    return Err("HAM2 EXPORT: scratch re-quantization exceeded |w8_a|<=118 or |w8_b|<=59".into());
                }
                let scratch = split_ham2_planes(&drv.dtoh_copy(&s_idx)?, &drv.dtoh_copy(&s_q)?, &drv.dtoh_copy(&s_g)?, ne, rows, cols);
                let live = if which == 0 {
                    split_ham2_planes(&drv.dtoh_copy(&hb.up_idx)?, &drv.dtoh_copy(&hb.up_q)?, &drv.dtoh_copy(&hb.up_g)?, ne, rows, cols)
                } else {
                    split_ham2_planes(&drv.dtoh_copy(&hb.down_idx)?, &drv.dtoh_copy(&hb.down_q)?, &drv.dtoh_copy(&hb.down_g)?, ne, rows, cols)
                };
                for (e, lm) in live.iter().enumerate() {
                    if let Err((gn, fault)) = lm.validate_canonical() {
                        return Err(format!("HAM2 EXPORT: block {bi} expert {e} group {gn} non-canonical: {fault:?}").into());
                    }
                }
                let file = resume_ham2.map(|(u, dn)| if which == 0 { &u[bi] } else { &dn[bi] });
                let mut file_groups: Vec<(usize, usize)> = Vec::new();
                for (e, (lm, sm)) in live.iter().zip(scratch.iter()).enumerate() {
                    for n in 0..lm.num_groups() {
                        let in_file = file.is_some_and(|f| ham2_group_eq(lm, &f[e], n));
                        if in_file {
                            file_groups.push((e, n));
                        }
                        if ham2_group_eq(lm, sm, n) {
                            from_shadow += 1;
                        } else if in_file {
                            from_file += 1;
                        } else {
                            stray += 1;
                        }
                    }
                }
                let delta = drv.dtoh_copy(&s_ovf)?[0];
                let mut untrained = 0usize;
                let mut masked_q = Vec::new();
                if let (true, Some(f)) = (delta > 0 && !file_groups.is_empty(), file) {
                    if hb.opt_low_state {
                        let qw = if which == 0 { &hb.up_q_w15 } else { &hb.down_q_w15 };
                        masked_q = drv.dtoh_copy(qw)?.into_iter().map(|v| (v as f32) / 32_768.0).collect();
                    } else {
                        let q_sh = if which == 0 { &hb.up_q_shadow } else { &hb.down_q_shadow };
                        masked_q = drv.dtoh_copy(q_sh)?;
                    }
                    let g_cols = cols / 64;
                    let cols4 = cols / 4;
                    let rows4 = rows / 4;
                    for &(e, n) in &file_groups {
                        let grp = f[e].to_ham_group(n);
                        let rg_e = n / g_cols;
                        let cg = n % g_cols;
                        let gs = grp.g_u16 as f32 / 131_072.0;
                        let mut same = true;
                        for b in 0..16usize {
                            let blk = (e * rows4 + rg_e) * cols4 + (cg * 16 + b);
                            let qoff = blk * 8;
                            let mut exp_q = [0.0f32; 8];
                            if grp.g_u16 != 0 && grp.q0[b] != 0 && (grp.idx0_1[b] as usize) < 120 {
                                let g2 = 0.5f32 * (grp.q0[b] as f32) * gs;
                                let u1 = cb.quats_f32[grp.idx0_1[b] as usize];
                                let u2 = if (grp.idx0_2[b] as usize) < 120 { cb.quats_f32[grp.idx0_2[b] as usize] } else { [0.0; 4] };
                                for k in 0..4 {
                                    exp_q[k] = g2 * (2.0f32 * u1[k] + u2[k]);
                                }
                            }
                            if grp.g_u16 != 0 && grp.q1[b] != 0 && (grp.idx1_1[b] as usize) < 120 {
                                let g1s = (grp.q1[b] as f32) * gs;
                                let u1 = cb.quats_f32[grp.idx1_1[b] as usize];
                                for k in 0..4 {
                                    exp_q[4 + k] = g1s * u1[k];
                                }
                            }
                            if hb.opt_low_state {
                                for k in 0..8 {
                                    exp_q[k] = ((exp_q[k] * 32_768.0f32).round().clamp(-32_767.0, 32_767.0) as i16) as f32 / 32_768.0;
                                }
                            }
                            if !exp_q.iter().zip(&masked_q[qoff..qoff + 8]).all(|(a, b)| a.to_bits() == b.to_bits()) {
                                same = false;
                                break;
                            }
                        }
                        if same {
                            for b in 0..16usize {
                                let blk = (e * rows4 + rg_e) * cols4 + (cg * 16 + b);
                                let qoff = blk * 8;
                                masked_q[qoff..qoff + 8].fill(0.0);
                            }
                            untrained += 1;
                        }
                    }
                }
                if untrained > 0 {
                    if s_q_sh.is_none() {
                        s_q_sh = Some(drv.alloc_zeros::<f32>(masked_q.len())?);
                    }
                    let msh = s_q_sh.as_mut().unwrap();
                    drv.htod_copy_into(&masked_q, msh)?;
                    drv.zero_buf(&mut s_ovf)?;
                    drv.zero_buf(&mut s_bad)?;
                    unsafe {
                        launch_hopf2i_ham_quantize_scratch(
                            drv, pk, h_tbl, msh, &mut s_deq, &mut s_wa, &mut s_wb,
                            &mut s_g, &mut s_idx, &mut s_q, &mut s_ovf, &mut s_bad, ne * rows, cols,
                        )?;
                    }
                    drv.synchronize()?;
                    let exported = drv.dtoh_copy(&s_ovf)?[0];
                    ovf_exported += exported;
                    ovf_file_only += delta - exported;
                } else {
                    ovf_exported += delta;
                }
                if which == 0 { h2_up.push(live) } else { h2_down.push(live) }
            }
        }
        ham2_up_opt = Some(h2_up);
        ham2_down_opt = Some(h2_down);
    } else {
        let mut s_deq = drv.alloc_zeros::<f32>(n_w)?;
        let mut s_idx = drv.alloc_zeros::<u8>(n_w / 4)?;
        let mut s_q = drv.alloc_zeros::<u8>(n_w / 16)?;
        let mut s_g = drv.alloc_zeros::<u16>(n_w / 64)?;
        let mut s_ovf = drv.alloc_zeros::<i32>(1)?;
        let mut s_shadow: Option<DeviceBuf<'_, f32>> = None;
        e8_up = Vec::with_capacity(nb);
        e8_down = Vec::with_capacity(nb);
        for (bi, gb) in gpu_blocks.iter_mut().enumerate() {
            for which in 0..2 {
                let (rows, cols) = if which == 0 { (inter, d) } else { (d, inter) };
                let (sh, mm, vv) = if which == 0 {
                    (gb.up_shadow.as_param(), gb.up_m.as_param(), gb.up_v.as_param())
                } else {
                    (gb.down_shadow.as_param(), gb.down_m.as_param(), gb.down_v.as_param())
                };
                drv.zero_buf(&mut s_ovf)?;
                unsafe {
                    requant_v10_into(drv, kernels, [sh, mm, vv], [s_deq.as_param(), s_idx.as_param(), s_q.as_param(), s_g.as_param(), s_ovf.as_param()], ne * rows, cols)?;
                }
                let scratch = split_e8_planes(&drv.dtoh_copy(&s_idx)?, &drv.dtoh_copy(&s_q)?, &drv.dtoh_copy(&s_g)?, ne, rows, cols);
                let live = if which == 0 {
                    split_e8_planes(&drv.dtoh_copy(&gb.up_idx)?, &drv.dtoh_copy(&gb.up_q)?, &drv.dtoh_copy(&gb.up_g)?, ne, rows, cols)
                } else {
                    split_e8_planes(&drv.dtoh_copy(&gb.down_idx)?, &drv.dtoh_copy(&gb.down_q)?, &drv.dtoh_copy(&gb.down_g)?, ne, rows, cols)
                };
                let file = resume_e8.map(|(u, dn)| if which == 0 { &u[bi] } else { &dn[bi] });
                // (expert, group, offset in weights) of the live groups equal to the resumed file's group.
                let mut file_groups: Vec<(usize, usize, usize)> = Vec::new();
                for (e, (lm, sm)) in live.iter().zip(scratch.iter()).enumerate() {
                    for n in 0..lm.num_groups() {
                        let in_file = file.is_some_and(|f| e8_group_eq(lm, &f[e], n));
                        if in_file {
                            file_groups.push((e, n, e * rows * cols + n * V10_GROUP_SIZE));
                        }
                        if e8_group_eq(lm, sm, n) {
                            from_shadow += 1;
                        } else if in_file {
                            from_file += 1;
                        } else {
                            stray += 1;
                        }
                    }
                }
                // Raw-G overflow is counted on every group training changed. A group this run never trained keeps the file's
                // planes and its shadow still holds, bit for bit, the weights decoded from them (G·W̃·2^-19, as at resume): its
                // overflow belongs to the file, not to this run, and it is exported as the file's own planes. When this matrix
                // has overflows, it is re-quantized once more with those untrained groups' shadows zeroed (a zero group codes as
                // G = 0 and cannot overflow; groups are quantized independently). A trained group counts even when its clamped
                // re-quantization lands back on the file's planes.
                let delta = drv.dtoh_copy(&s_ovf)?[0];
                let mut untrained = 0usize;
                let mut masked = Vec::new();
                if let (true, Some(f)) = (delta > 0 && !file_groups.is_empty(), file) {
                    masked = drv.dtoh_copy(if which == 0 { &gb.up_shadow } else { &gb.down_shadow })?;
                    for &(e, n, o) in &file_groups {
                        let gs = f[e].g[n] as f32;
                        let same = f[e].w_tilde_group(n).iter().zip(&masked[o..o + V10_GROUP_SIZE])
                            .all(|(&w, &s)| (gs * w as f32 / 524_288.0).to_bits() == s.to_bits());
                        if same {
                            masked[o..o + V10_GROUP_SIZE].fill(0.0);
                            untrained += 1;
                        }
                    }
                }
                if untrained > 0 {
                    if s_shadow.is_none() {
                        s_shadow = Some(drv.alloc_zeros::<f32>(n_w)?);
                    }
                    let msh = s_shadow.as_mut().unwrap();
                    drv.htod_copy_into(&masked, msh)?;
                    drv.zero_buf(&mut s_ovf)?;
                    unsafe {
                        requant_v10_into(drv, kernels, [msh.as_param(), mm, vv], [s_deq.as_param(), s_idx.as_param(), s_q.as_param(), s_g.as_param(), s_ovf.as_param()], ne * rows, cols)?;
                    }
                    let exported = drv.dtoh_copy(&s_ovf)?[0];
                    ovf_exported += exported;
                    ovf_file_only += delta - exported;
                } else {
                    ovf_exported += delta;
                }
                if which == 0 { e8_up.push(live) } else { e8_down.push(live) }
            }
        }
    }
    if ovf_exported != 0 {
        return Err(format!(
            "V10 EXPORT REFUSED: {ovf_exported} exported groups have raw G > 32767 when the shadows are re-quantized (spec 5.4)"
        ).into());
    }
    if stray != 0 {
        return Err(format!(
            "V10 EXPORT: {stray} live groups equal neither the re-quantized shadow nor the resumed file ({from_shadow} equal the shadow, {from_file} the file)"
        ).into());
    }
    println!(
        "[V10-PLANES] {} | groups: {from_shadow} equal Q(shadow), {from_file} keep the resumed file's planes, 0 stray, overflow_groups=0{}",
        out_path,
        if ovf_file_only > 0 { format!(" ({ovf_file_only} raw-G overflows on groups this run never trained, exported as the resumed file's planes)") } else { String::new() }
    );

    let val_bpb = last_val.bpt / avg_bytes_per_tok;
    let val_bpb_x10000 = (val_bpb * 10000.0).round().clamp(0.0, 650_000_000.0) as u32;
    // Derived from the 4-decimal value so the manifest and the v8 header always agree (spec 6).
    let val_bpb_x1000 = (val_bpb_x10000 + 5) / 10;
    let val_nll_x10000 = (last_val.nll * 10000.0).round().clamp(1.0, u32::MAX as f64) as u32;

    let mut base = download_model_from_gpu(
        drv, cfg, s_inter, ro_dim, kernels.shm, d_embed_q8, gpu_blocks,
        d_ro_pos, d_ro_neg, d_ro_scale, d_voc_pos, d_voc_neg, d_voc_scale, d_voc_bias,
        train_steps, val_bpb_x1000, 0,
    )?;
    base.mem_mode = gcfg.mem_mode;
    if let Some(((n_low, n_up, n_post), stride, ref d_w_up_inj, ref mut cl06_opt)) = s3b_export {
        let w_up_inj_q10 = drv.dtoh_copy(*d_w_up_inj)?;
        let s3b = Stage3BParams { n_low, n_up, n_post, stride, w_up_inj_q10 };
        s3b.validate(nb, d)?;
        base.stage3b = Some(s3b);
        if let Some(cl06) = cl06_opt.as_deref_mut() {
            let sel = cl06.export_selector(drv)?;
            base.stage3b_cl06 = Some(sel);
        }
    }
    let mut wigner_null_saved: Option<i32> = None;
    if let Some((pk_wd, ref mut tbl, ref mut s3_blks)) = s3p_export.as_mut() {
        if let Some(ref wt) = tbl.wigner_tables {
            let wd = export_wigner_d_params(drv, s3_blks, cfg.num_heads)?;
            base.wigner_d = Some(wd);
            if wt.null_mode != 0 {
                // CPU model.rs evaluates WignerDParams with WignerDNullMode::None (null mode is train/eval only).
                // Temporarily re-contract t_q10 under canonical None to verify exported weight parity on disk.
                wigner_null_saved = Some(wt.null_mode);
                for sb in s3_blks.iter_mut() {
                    unsafe {
                        launch_s3_wigner_contract_tables(drv, pk_wd, tbl, sb, cfg.num_heads, Some(0))?;
                    }
                }
                println!("[WIGNER-D-NULL] parity check uses canonical identity map (train/eval used null={})", gcfg.wigner_d_null.as_str());
            }
        }
    }
    if let Some((_, ref tbl, ref s3_blks)) = s3p_export {
        let mut p_blks = Vec::with_capacity(nb);
        for sb in s3_blks.iter() {
            let w_rotor_q15 = drv.dtoh_copy(&sb.w_rotor_q15)?;
            let omega_head_q15: Vec<i16> = drv
                .dtoh_copy(&sb.omega_head_q15)?
                .into_iter()
                .map(|v| v.clamp(-32_767, 32_767) as i16)
                .collect();
            let class_table_q10 = drv.dtoh_copy(&sb.class_table_q10)?;
            let gate_s3_q10 = drv.dtoh_copy(&sb.gate_s3_q10)?;
            p_blks.push(S3PrimaryBlockParams {
                w_rotor_q15,
                omega_head_q15,
                class_table_q10,
                gate_s3_q10,
            });
        }
        let s3p = S3PrimaryParams {
            version: 1,
            window: 64,
            l_max: tbl.l_max as u32,
            coupling_k_q15: 1024,
            blocks: p_blks,
        };
        s3p.validate(nb, cfg.num_heads)?;
        base.s3_primary = Some(s3p);
    }
    let mut moe_q12_gpu: Option<Vec<MoE2I2IBlockQ12Gpu<'_>>> = None;
    if let Some((_, ref m_blks, _, (cb_q15, cd_q15))) = moe_export {
        base.header.num_experts = eff_ne as u32;
        base.header.expert_inter = eff_inter as u32;
        for (bi, blk) in base.blocks.iter_mut().enumerate() {
            blk.router_bias = vec![0i16; eff_ne];
            blk.w_gate = TernaryBitPlaneMatrix::new_deterministic(eff_ne, d, 0x240 ^ (bi as u64));
        }
        let mut m_blocks = Vec::with_capacity(nb);
        let mut q12_gpu = Vec::with_capacity(nb);
        for mb in m_blks.iter() {
            let w_r1_q12: Vec<i16> = drv.dtoh_copy(&mb.w_r1)?.into_iter().map(|v| (v * 4096.0).round().clamp(-32_767.0, 32_767.0) as i16).collect();
            let w_r2_q12: Vec<i16> = drv.dtoh_copy(&mb.w_r2)?.into_iter().map(|v| (v * 4096.0).round().clamp(-32_767.0, 32_767.0) as i16).collect();
            let b1_q12: Vec<i32> = drv.dtoh_copy(&mb.b1)?.into_iter().map(|v| (v * 4096.0).round() as i32).collect();
            let b2_q12: Vec<i32> = drv.dtoh_copy(&mb.b2)?.into_iter().map(|v| (v * 4096.0).round() as i32).collect();
            q12_gpu.push(MoE2I2IBlockQ12Gpu {
                w_r1_q12: drv.htod_copy(&w_r1_q12)?,
                w_r2_q12: drv.htod_copy(&w_r2_q12)?,
                b1_q12: drv.htod_copy(&b1_q12)?,
                b2_q12: drv.htod_copy(&b2_q12)?,
            });
            m_blocks.push(MoE2I2IBlockParams {
                ro_dim: d,
                w_r1_q12,
                w_r2_q12,
                b1_q12,
                b2_q12,
            });
        }
        let m2 = MoE2I2IParams {
            version: 1,
            ro_dim: d as u32,
            micro_inter: eff_inter as u32,
            c_base_q15: cb_q15 as u32,
            c_delta_q15: cd_q15 as u32,
            blocks: m_blocks,
        };
        m2.validate(nb, eff_inter)?;
        base.moe_2i2i = Some(m2);
        moe_q12_gpu = Some(q12_gpu);
    }
    for blk in base.blocks.iter_mut() {
        blk.experts_up.clear();
        blk.experts_down.clear();
    }
    if let Some(topk) = build_csr_topk {
        let mut csr = build_csr_readout_from_vocab(
            &base.vocab_rows,
            &base.vocab_bias_q8,
            topk,
            0x503B_4352u64 ^ (train_steps as u64),
        )?;
        if train_csr_centroids {
            if let Some((s_i8, s_tgts)) = csr_samples {
                let (b_rec, a_rec) = refine_csr_centroids_supervised(&mut csr, s_i8, s_tgts, 30, 0.05)?;
                println!(
                    "[CSR-SUPERVISED] V={} topk={} samples={} | cell_recall={:.2}% -> {:.2}% (delta={:+.2}%)",
                    cfg.vocab_size, topk, s_tgts.len(),
                    b_rec * 100.0, a_rec * 100.0, (a_rec - b_rec) * 100.0
                );
            }
        }
        csr.validate(cfg.vocab_size, ro_dim)?;
        base.csr_readout = Some(csr);
    } else if let Some(prev_c) = preserve_csr {
        prev_c.validate(cfg.vocab_size, ro_dim)?;
        base.csr_readout = Some(prev_c.clone());
    }
    if let Some(ref mtp) = mtp_export {
        mtp.validate(ro_dim, d)?;
        base.mtp = Some(mtp.clone());
    }

    let nb_last = nb - 1;
    let (mut v2_mismatch, mut v2_noncanon) = (0usize, 0usize);
    for bi in [0, nb_last] {
        let gb = &gpu_blocks[bi];
        let (m1, c1, m2, c2) = if let (Some(ref cb4), Some(ref t4u), Some(ref t4d)) = (&tile4_cb_opt, &tile4_up_opt, &tile4_down_opt) {
            let kt = cb4.k_tiles as usize;
            let (m1, c1) = v10_v2_tile4_check(&t4u[bi], &drv.dtoh_copy(&gb.up_deq)?, &cb4.up_cb_i8[bi], kt);
            let (m2, c2) = v10_v2_tile4_check(&t4d[bi], &drv.dtoh_copy(&gb.down_deq)?, &cb4.down_cb_i8[bi], kt);
            (m1, c1, m2, c2)
        } else if let (Some(ref h2u), Some(ref h2d)) = (&ham2_up_opt, &ham2_down_opt) {
            let (m1, c1) = v10_v2_ham2_check(&h2u[bi], &drv.dtoh_copy(&gb.up_deq)?, &cb);
            let (m2, c2) = v10_v2_ham2_check(&h2d[bi], &drv.dtoh_copy(&gb.down_deq)?, &cb);
            (m1, c1, m2, c2)
        } else {
            let (m1, c1) = v10_v2_check(&e8_up[bi], &drv.dtoh_copy(&gb.up_deq)?);
            let (m2, c2) = v10_v2_check(&e8_down[bi], &drv.dtoh_copy(&gb.down_deq)?);
            (m1, c1, m2, c2)
        };
        println!("[V10-V2] block {bi}: deq-vs-plane weight mismatches up={m1} down={m2} | non-canonical groups up={c1} down={c2}");
        v2_mismatch += m1 + m2;
        v2_noncanon += c1 + c2;
    }
    if v2_mismatch + v2_noncanon != 0 {
        return Err(format!("V10-V2 FAILED: {v2_mismatch} weight mismatches, {v2_noncanon} non-canonical groups").into());
    }

    let tok_sha = if let Some(tok_path) = gcfg.tokenizer_path.as_deref() {
        let tok_bytes = std::fs::read(tok_path)?;
        sha256_hex(&tok_bytes)
    } else if let Some(pm) = preserve_manifest {
        pm.tokenizer_sha256.clone()
    } else {
        return Err("v10 export needs --tokenizer (tokenizer_sha256 is required for trained files)".into());
    };
    let run_name = gcfg.v10_run.clone()
        .or_else(|| preserve_manifest.map(|pm| pm.run.clone()))
        .ok_or("v10 export needs --v10-run NAME")?;
    let data_name = gcfg.v10_data.clone()
        .or_else(|| preserve_manifest.map(|pm| pm.data.clone()))
        .ok_or("v10 export needs --v10-data NAME")?;
    let manifest = V10Manifest {
        trained: true,
        steps: train_steps,
        val_nll_x10000,
        val_bpb_x10000,
        trainer_commit: git_head_commit()?,
        run: run_name,
        data: data_name,
        tokenizer_sha256: tok_sha,
        created_utc: utc_now_iso8601(),
    };
    let wc_tag = if tile4_up_opt.is_some() { "tile4" } else if ham2_up_opt.is_some() { "ham2" } else { "e8" };
    let mut model = UorlV10Model {
        base,
        manifest,
        tokenizer: None,
        e8_up,
        e8_down,
        ham2_up: ham2_up_opt,
        ham2_down: ham2_down_opt,
        tile4_codebooks: tile4_cb_opt,
        tile4_up: tile4_up_opt,
        tile4_down: tile4_down_opt,
        mem_mode_recorded: true,
    };
    if let Some(eng) = engram_export.as_deref() {
        model.base.engram = Some(eng.export_params(drv)?);
    }
    let mut cl06_null_saved: Option<(DeviceBuf<'_, u8>, DeviceBuf<'_, i8>, DeviceBuf<'_, u8>)> = None;
    if let Some((_, _, _, ref mut cl06_opt)) = s3b_export.as_mut() {
        if let Some(cl06) = cl06_opt.as_deref_mut() {
            if let Some(saved) = cl06.swap_tables_for_canonical_parity(drv)? {
                println!("[STAGE3B-CL06-NULL] parity check uses canonical Cl06Group (train/eval used null=shuf)");
                cl06_null_saved = Some(saved);
            }
        }
    }
    let s3b_parity_ref = match s3b_export.as_mut() {
        Some((_, _, buf, cl06_opt)) => model.base.stage3b.as_ref().map(|p| (p, &mut **buf, cl06_opt.as_deref_mut())),
        None => None,
    };
    let s3p_parity_ref = match (s3p_export.as_mut(), model.base.s3_primary.as_ref()) {
        (Some((pk, tbl, blks)), Some(p)) => Some((p, *pk, &mut **tbl, &mut **blks)),
        _ => None,
    };
    let (hopf_parity_ref, s3c_parity_ref) = if let Some((pk, _, blks)) = hopf_export {
        (Some((pk, blks, b1_bufs_arg, fwd_i8_arg)), None)
    } else if let Some((pk, u4_blks)) = uor4_export {
        let moe_gpu = match (moe_export, moe_q12_gpu.as_deref_mut()) {
            (Some((m_tbl, _, ms, (cb_q15, cd_q15))), Some(q12_blks)) => {
                Some((m_tbl, q12_blks, ms, cb_q15, cd_q15))
            }
            _ => None,
        };
        (None, Some(S3CParityGpu { pk, uor4_blks: u4_blks, moe_gpu, b1_b: b1_bufs_arg, fi8_b: fwd_i8_arg }))
    } else {
        (None, None)
    };
    let mut csr_gpu_opt = match &model.base.csr_readout {
        Some(csr) => Some(CsrReadoutGpu::upload(drv, csr)?),
        None => None,
    };
    let mut mtp_gpu_opt = match &model.base.mtp {
        Some(m) => Some(MtpGpu::upload(drv, m)?),
        None => None,
    };
    let chk = verify_full_model_gpu_cpu_parity(
        drv, kernels, cfg, s_inter, ro_dim, &model.base, d_embed_q8, gpu_blocks,
        d_ro_pos, d_ro_neg, d_ro_scale, d_voc_pos, d_voc_neg, d_voc_scale, d_voc_bias,
        Some(&model),
        s3b_parity_ref,
        s3p_parity_ref,
        hopf_parity_ref,
        s3c_parity_ref,
        p13_readout,
        csr_gpu_opt.as_mut(),
        mtp_gpu_opt.as_mut(),
        match (p13_readout, engram_export.as_deref_mut()) {
            (Some(pk), Some(eng)) => Some((pk, eng)),
            _ => None,
        },
    )?;
    if let (Some(saved), Some((_, _, _, ref mut cl06_opt))) = (cl06_null_saved, s3b_export.as_mut()) {
        if let Some(cl06) = cl06_opt.as_deref_mut() {
            cl06.restore_tables(saved);
        }
    }
    if let (Some(_), Some((pk_wd, ref mut tbl, ref mut s3_blks))) = (wigner_null_saved, s3p_export.as_mut()) {
        for sb in s3_blks.iter_mut() {
            unsafe {
                launch_s3_wigner_contract_tables(drv, pk_wd, tbl, sb, cfg.num_heads, None)?;
            }
        }
    }
    model.base.header.parity_checksum = chk;
    // Attach Stage 3A trailer after full-depth GPU==CPU weight parity check;
    // Stage 3A early-exit forward parity is verified via 3-way WO-04 (Rust == TS == WASM SIMD128).
    if let Some((split_block, b_s3a_q8, d_w_s3a)) = s3a_export {
        let w_s3a_q8 = drv.dtoh_copy(d_w_s3a)?;
        let s3a = Stage3AParams { split_block, b_s3a_q8, w_s3a_q8 };
        s3a.validate(nb, d)?;
        model.base.stage3a = Some(s3a);
    }
    let bytes = model.save_file(out_path)?;
    // The reload gets its mode from the file alone.
    let reloaded = UorlV10Model::load_file(out_path)?;
    if !reloaded.mem_mode_recorded || reloaded.base.mem_mode != gcfg.mem_mode {
        return Err(format!("V10 EXPORT: the file records mem_mode {}, trained {}", reloaded.base.mem_mode, gcfg.mem_mode).into());
    }
    if reloaded.base.stage3a != model.base.stage3a {
        return Err("V10 EXPORT: reloaded Stage 3A config does not match exported model".into());
    }
    if reloaded.base.stage3b != model.base.stage3b {
        return Err("V10 EXPORT: reloaded Stage 3B config does not match exported model".into());
    }
    if reloaded.base.s3_primary != model.base.s3_primary {
        return Err("V10 EXPORT: reloaded S3Primary config does not match exported model".into());
    }
    if reloaded.base.wigner_d != model.base.wigner_d {
        return Err("V10 EXPORT: reloaded WignerD config does not match exported model".into());
    }
    if reloaded.base.stage3b_cl06 != model.base.stage3b_cl06 {
        return Err("V10 EXPORT: reloaded Stage3B Cl(0,6) selector does not match exported model".into());
    }
    if reloaded.base.moe_2i2i != model.base.moe_2i2i {
        return Err("V10 EXPORT: reloaded MoE2I2I config does not match exported model".into());
    }
    if reloaded.base.csr_readout != model.base.csr_readout {
        return Err("V10 EXPORT: reloaded CsrReadout config does not match exported model".into());
    }
    if reloaded.base.mtp != model.base.mtp {
        return Err("V10 EXPORT: reloaded MTP config does not match exported model".into());
    }
    if reloaded.base.engram != model.base.engram {
        return Err("V10 EXPORT: reloaded Engram config does not match exported model".into());
    }
    let disk_chk = reloaded.parity_probe();
    if model.base.stage3a.is_none() && disk_chk != chk {
        return Err(format!("V10 DISK RELOAD PARITY MISMATCH: disk=0x{disk_chk:016x} vs gpu=0x{chk:016x}").into());
    }
    let s3a_tag = match &reloaded.base.stage3a {
        Some(s) => format!(" | stage3a(split={},b={})", s.split_block, s.b_s3a_q8),
        None => String::new(),
    };
    let s3b_tag = match &reloaded.base.stage3b {
        Some(s) => format!(" | stage3b=({},{},{})@{}", s.n_low, s.n_up, s.n_post, s.stride),
        None => String::new(),
    };
    let s3p_tag = match &reloaded.base.s3_primary {
        Some(p) => format!(" | s3_primary(W={},L={},k={})", p.window, p.l_max, p.coupling_k_q15),
        None => String::new(),
    };
    let wd_tag = match &reloaded.base.wigner_d {
        Some(wd) => format!(" | wigner_d(B={},H={},bytes={})", wd.num_blocks, wd.num_heads, wd.to_bytes().len()),
        None => String::new(),
    };
    let cl06_tag = match &reloaded.base.stage3b_cl06 {
        Some(_) => format!(" | stage3b_cl06(frames={STAGE3B_CL06_FRAMES},bytes={STAGE3B_CL06_BYTES})"),
        None => String::new(),
    };
    let moe_tag = match &reloaded.base.moe_2i2i {
        Some(m) => format!(" | moe_2i2i(cb={},cd={})", m.c_base_q15, m.c_delta_q15),
        None => String::new(),
    };
    let csr_tag = match &reloaded.base.csr_readout {
        Some(c) => format!(" | csr_readout(cells={},topk={})", c.num_cells, c.top_k_cells),
        None => String::new(),
    };
    let mtp_tag = match &reloaded.base.mtp {
        Some(m) => format!(" | mtp(gamma={})", 1 + m.num_heads),
        None => String::new(),
    };
    let eng_tag = match &reloaded.base.engram {
        Some(e) => format!(
            " | engram(sites={:?})",
            e.sites.iter().map(|s| s.after_block).collect::<Vec<_>>()
        ),
        None => String::new(),
    };
    println!(
        "[V10-EXPORT] {} | {} bytes | weight_code={} | steps={} val_nll={:.4} val_bpb={:.4} | GPU==CPU parity=0x{:016x} | disk reload parity=0x{:016x} | overflow_groups=0 | trainer_commit={} | mem_mode={} (from the file){}{}{}{}{}{}{}{}{}",
        out_path, bytes, wc_tag, train_steps, val_nll_x10000 as f64 / 10000.0, val_bpb_x10000 as f64 / 10000.0,
        chk, disk_chk, reloaded.manifest.trainer_commit, reloaded.base.mem_mode, s3a_tag, s3b_tag, s3p_tag, wd_tag, cl06_tag, moe_tag, csr_tag, mtp_tag, eng_tag
    );
    Ok(chk)
}

/// One init_only=1 launch of adamw_ste_commit_v10_kernel: re-quantizes `rows x cols` shadow weights into the given deq and
/// plane buffers and adds raw-G overflows to the counter. `smv` = [shadow, m, v] (m and v are not touched with init_only=1);
/// `out` = [deq, idx, q, g, overflow].
unsafe fn requant_v10_into(
    drv: &CudaDriver,
    kernels: &Gate1Kernels,
    smv: [*mut c_void; 3],
    out: [*mut c_void; 5],
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let (mut rows_i, mut cols_i) = (rows as i32, cols as i32);
    let (mut zero_f, mut one_f, mut code_arg, mut init_arg, mut ms_arg) = (0.0f32, 1.0f32, 3i32, 1i32, 1024i32);
    let mut pv: Vec<*mut c_void> = vec![smv[0], smv[1], smv[2], smv[0], out[0]];
    pv.extend([
        arg_ptr(&mut rows_i), arg_ptr(&mut cols_i),
        arg_ptr(&mut zero_f), arg_ptr(&mut one_f), arg_ptr(&mut zero_f),
        arg_ptr(&mut one_f), arg_ptr(&mut one_f), arg_ptr(&mut ms_arg),
        arg_ptr(&mut code_arg), arg_ptr(&mut init_arg),
        out[1], out[2], out[3], out[4],
    ]);
    drv.launch(kernels.adamw_v10, (rows as u32, 1, 1), (256, 1, 1), 0, &mut pv)?;
    drv.synchronize()
}

/// Group `n` of two E8 matrices: the same 16 root indices, 4 q bytes and G.
fn e8_group_eq(a: &E8ExpertMatrix, b: &E8ExpertMatrix, n: usize) -> bool {
    a.g[n] == b.g[n] && a.idx[16 * n..16 * n + 16] == b.idx[16 * n..16 * n + 16] && a.q[4 * n..4 * n + 4] == b.q[4 * n..4 * n + 4]
}

/// The inverse of `split_e8_planes` for one block's experts, plus the dequantized weights `G·W̃·2^−19` the commit kernel
/// writes for the same planes (exact in f32: |G·W̃| < 2^22, and the division is by a power of two).
fn flatten_e8_planes(mats: &[E8ExpertMatrix]) -> (Vec<u8>, Vec<u8>, Vec<u16>, Vec<f32>) {
    let (mut idx, mut q, mut g, mut deq) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for m in mats {
        idx.extend_from_slice(&m.idx);
        q.extend_from_slice(&m.q);
        g.extend_from_slice(&m.g);
        for n in 0..m.num_groups() {
            let gs = m.g[n] as f32;
            deq.extend(m.w_tilde_group(n).iter().map(|&w| gs * w as f32 / 524_288.0));
        }
    }
    (idx, q, g, deq)
}

/// Shape check for a v10 resume: the loaded model against the fresh init of the same mode (header shape fields and
/// the length of every tensor), and the E8 or Ham2 expert planes against the expert shape. None = the shapes agree.
fn v10_resume_shape_diff(
    fresh: &UorlV2Model,
    loaded: &UorlV2Model,
    e8_up: &[Vec<E8ExpertMatrix>],
    e8_down: &[Vec<E8ExpertMatrix>],
    ham2_up: Option<&[Vec<Hopf2IHam2ExpertMatrix>]>,
    ham2_down: Option<&[Vec<Hopf2IHam2ExpertMatrix>]>,
    tile4_cb: Option<&UorAddrTile4Codebooks>,
    tile4_up: Option<&[Vec<UorAddrTile4ExpertMatrix>]>,
    tile4_down: Option<&[Vec<UorAddrTile4ExpertMatrix>]>,
) -> Option<String> {
    let (a, b) = (&fresh.header, &loaded.header);
    let ha = [a.num_blocks, a.d_model, a.num_heads, a.sh_modes, a.shared_inter, a.expert_inter, a.num_experts, a.ro_dim, a.vocab_size];
    let hb = [b.num_blocks, b.d_model, b.num_heads, b.sh_modes, b.shared_inter, b.expert_inter, b.num_experts, b.ro_dim, b.vocab_size];
    if ha != hb {
        return Some(format!("header [blocks d heads sh_modes shared expert experts ro_dim vocab] {hb:?}, this run {ha:?}"));
    }
    fn bp(m: &TernaryBitPlaneMatrix) -> [usize; 5] {
        [m.rows, m.cols, m.pos_bits.len(), m.neg_bits.len(), m.row_scale_q15.len()]
    }
    if fresh.embed_q8.len() != loaded.embed_q8.len()
        || bp(&fresh.ro_proj) != bp(&loaded.ro_proj)
        || bp(&fresh.vocab_rows) != bp(&loaded.vocab_rows)
        || fresh.vocab_bias_q8.len() != loaded.vocab_bias_q8.len()
        || fresh.blocks.len() != loaded.blocks.len()
    {
        return Some("embedding, readout or block count".into());
    }
    for (i, (f, l)) in fresh.blocks.iter().zip(loaded.blocks.iter()).enumerate() {
        let lf = [f.w_conv.len(), f.w_rotor.len(), f.w_sh_k.len(), f.w_sh_q.len(), f.w_sh_out.len(), f.router_bias.len()];
        let ll = [l.w_conv.len(), l.w_rotor.len(), l.w_sh_k.len(), l.w_sh_q.len(), l.w_sh_out.len(), l.router_bias.len()];
        let mf = [bp(&f.w_attn_q), bp(&f.w_attn_k), bp(&f.w_attn_v), bp(&f.w_gate), bp(&f.shared_up), bp(&f.shared_down)];
        let ml = [bp(&l.w_attn_q), bp(&l.w_attn_k), bp(&l.w_attn_v), bp(&l.w_gate), bp(&l.shared_up), bp(&l.shared_down)];
        if lf != ll || mf != ml {
            return Some(format!("block {i}: [conv rotor sh_k sh_q sh_out router] {ll:?} vs {lf:?}; [q k v gate shared_up shared_down] {ml:?} vs {mf:?}"));
        }
        let (inter, d, ne) = (fresh.header.expert_inter as usize, fresh.header.d_model as usize, fresh.header.num_experts as usize);
        if let (Some(cb4), Some(tu), Some(td)) = (tile4_cb, tile4_up, tile4_down) {
            let kt = cb4.k_tiles as usize;
            let ok = |ms: &Vec<UorAddrTile4ExpertMatrix>, r: usize, c: usize| {
                ms.len() == ne && ms.iter().all(|m| m.rows == r && m.cols == c && m.validate_canonical(kt).is_ok())
            };
            if cb4.up_cb_i8.len() <= i || cb4.down_cb_i8.len() <= i || tu.len() <= i || td.len() <= i || !ok(&tu[i], inter, d) || !ok(&td[i], d, inter) {
                return Some(format!("block {i}: Tile4 expert planes/codebooks invalid for {ne} x ({inter}x{d} up, {d}x{inter} down)"));
            }
        } else if let (Some(hu), Some(hd)) = (ham2_up, ham2_down) {
            let ok = |ms: &Vec<Hopf2IHam2ExpertMatrix>, r: usize, c: usize| ms.len() == ne && ms.iter().all(|m| m.rows == r && m.cols == c);
            if hu.len() <= i || hd.len() <= i || !ok(&hu[i], inter, d) || !ok(&hd[i], d, inter) {
                return Some(format!("block {i}: Ham2 expert planes are not {ne} x ({inter}x{d} up, {d}x{inter} down)"));
            }
        } else {
            let ok = |ms: &Vec<E8ExpertMatrix>, r: usize, c: usize| ms.len() == ne && ms.iter().all(|m| m.rows == r && m.cols == c);
            if e8_up.len() <= i || e8_down.len() <= i || !ok(&e8_up[i], inter, d) || !ok(&e8_down[i], d, inter) {
                return Some(format!("block {i}: E8 expert planes are not {ne} x ({inter}x{d} up, {d}x{inter} down)"));
            }
        }
    }
    None
}

fn v10_v2_tile4_check(
    mats: &[UorAddrTile4ExpertMatrix],
    deq: &[f32],
    cb_i8: &[[i8; TILE4_ELEMS]],
    k_tiles: usize,
) -> (usize, usize) {
    let (mut mism, mut nonc, mut off) = (0usize, 0usize, 0usize);
    for m in mats {
        let g_cols = m.cols / 64;
        for n in 0..m.num_groups() {
            if m.validate_canonical(k_tiles).is_err() && n == 0 {
                nonc += 1;
            }
            let rg = n / g_cols;
            let cg = n % g_cols;
            let gs = (m.g[n] as f32) * (1.0f32 / 524_288.0f32);
            let q_mask = u16::from_le_bytes([m.q[2 * n], m.q[2 * n + 1]]);
            for s in 0..16usize {
                let lo16 = u16::from_le_bytes([m.idx[32 * n + 2 * s], m.idx[32 * n + 2 * s + 1]]);
                let tid = (lo16 & 0x1F) as usize;
                let pi = ((lo16 >> 5) & 0x1F) as usize;
                let sgn = ((lo16 >> 10) & 0x0F) as u32;
                let q_lo = ((lo16 >> 14) & 0x03) as i32;
                let q_hi = (((q_mask >> s) & 1) as i32) << 2;
                let qt = q_lo | q_hi;
                if tid >= cb_i8.len() || pi >= 24 {
                    nonc += 1;
                    continue;
                }
                let perm = &B4_PERM[pi];
                let tile = &cb_i8[tid];
                for rr in 0..4usize {
                    let row_off = off + (rg * 4 + rr) * m.cols + cg * 64 + s * 4;
                    for cc in 0..4usize {
                        let s_c = if (sgn & (1 << cc)) != 0 { -1i32 } else { 1i32 };
                        let wv = if qt > 0 && m.g[n] > 0 {
                            (qt * s_c * (tile[rr * 4 + perm[cc] as usize] as i32)) / 8
                        } else {
                            0
                        };
                        let exp = (wv as f32) * gs;
                        if deq[row_off + cc].to_bits() != exp.to_bits() {
                            mism += 1;
                        }
                    }
                }
            }
        }
        off += m.rows * m.cols;
    }
    (mism, nonc)
}

fn split_ham2_planes(idx: &[u8], q: &[u8], g: &[u16], ne: usize, rows: usize, cols: usize) -> Vec<Hopf2IHam2ExpertMatrix> {
    let gpe = (rows / 4) * (cols / 64);
    (0..ne)
        .map(|e| {
            let mut m = Hopf2IHam2ExpertMatrix::zeros(rows, cols);
            m.idx.copy_from_slice(&idx[e * gpe * 48..(e + 1) * gpe * 48]);
            m.q.copy_from_slice(&q[e * gpe * 16..(e + 1) * gpe * 16]);
            m.g.copy_from_slice(&g[e * gpe..(e + 1) * gpe]);
            m
        })
        .collect()
}

fn flatten_ham2_planes(mats: &[Hopf2IHam2ExpertMatrix]) -> (Vec<u8>, Vec<u8>, Vec<u16>) {
    let (mut idx, mut q, mut g) = (Vec::new(), Vec::new(), Vec::new());
    for m in mats {
        idx.extend_from_slice(&m.idx);
        q.extend_from_slice(&m.q);
        g.extend_from_slice(&m.g);
    }
    (idx, q, g)
}

fn ham2_group_eq(a: &Hopf2IHam2ExpertMatrix, b: &Hopf2IHam2ExpertMatrix, n: usize) -> bool {
    a.g[n] == b.g[n] && a.idx[48 * n..48 * n + 48] == b.idx[48 * n..48 * n + 48] && a.q[16 * n..16 * n + 16] == b.q[16 * n..16 * n + 16]
}

fn v10_v2_ham2_check(mats: &[Hopf2IHam2ExpertMatrix], deq: &[f32], cb: &Hopf2ICodebook) -> (usize, usize) {
    let (mut mism, mut nonc, mut off) = (0usize, 0usize, 0usize);
    for m in mats {
        let g_cols = m.cols / 64;
        for n in 0..m.num_groups() {
            if m.check_group(n).is_err() {
                nonc += 1;
            }
            let rg = n / g_cols;
            let cg = n % g_cols;
            let exp_deq = m.dequant_f32_planes(n, cb);
            for rr in 0..4usize {
                let row_off = off + (rg * 4 + rr) * m.cols + cg * 64;
                for cc in 0..64usize {
                    if deq[row_off + cc].to_bits() != exp_deq[rr * 64 + cc].to_bits() {
                        mism += 1;
                    }
                }
            }
        }
        off += m.rows * m.cols;
    }
    (mism, nonc)
}

fn split_e8_planes(idx: &[u8], q: &[u8], g: &[u16], ne: usize, rows: usize, cols: usize) -> Vec<E8ExpertMatrix> {
    let gpe = rows * cols / V10_GROUP_SIZE;
    (0..ne)
        .map(|e| {
            let mut m = E8ExpertMatrix::zeros(rows, cols);
            m.idx.copy_from_slice(&idx[e * gpe * 16..(e + 1) * gpe * 16]);
            m.q.copy_from_slice(&q[e * gpe * 4..(e + 1) * gpe * 4]);
            m.g.copy_from_slice(&g[e * gpe..(e + 1) * gpe]);
            m
        })
        .collect()
}

/// V2: each dequantized weight the GPU trained through equals `G·W̃·2^−19` decoded from the
/// planes, bit for bit, and every group is canonical. Returns (weight mismatches, non-canonical
/// groups). `deq` is the matching `[ne·rows·cols]` f32 buffer.
fn v10_v2_check(mats: &[E8ExpertMatrix], deq: &[f32]) -> (usize, usize) {
    let (mut mism, mut nonc, mut off) = (0usize, 0usize, 0usize);
    for m in mats {
        for n in 0..m.num_groups() {
            if m.check_group(n).is_err() {
                nonc += 1;
            }
            let wt = m.w_tilde_group(n);
            let gs = m.g[n] as f64;
            for (c, &w) in wt.iter().enumerate() {
                if deq[off + n * 64 + c] as f64 * 524_288.0 != gs * w as f64 {
                    mism += 1;
                }
            }
        }
        off += m.rows * m.cols;
    }
    (mism, nonc)
}

/// The 40-hex commit of the trainer's source tree (the checkout this binary was built from).
fn git_head_commit() -> Result<String, String> {
    let out = std::process::Command::new("git")
        .args(["-C", env!("CARGO_MANIFEST_DIR"), "rev-parse", "HEAD"])
        .output()
        .map_err(|e| format!("git rev-parse HEAD: {e}"))?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.len() != 40 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("trainer_commit is not a 40-hex commit: {s:?}"));
    }
    Ok(s)
}

/// `YYYY-MM-DDTHH:MM:SSZ` for now (civil-from-days, proleptic Gregorian).
fn utc_now_iso8601() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (days, sod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", sod / 3600, (sod % 3600) / 60, sod % 60)
}

/// `--v10-selftest`: the v10 group quantizer (spec 8 R1) on six planted groups, checked on the
/// host against the core crate's canonical-form rules and the exact `q64 = G·W̃·2^−19`.
pub fn run_v10_selftest() -> Result<(), Box<dyn std::error::Error>> {
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    let f = drv.get_function(module, "e8_v10_selftest_kernel")?;

    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut uni = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    };
    const NG: usize = 6;
    let mut w = vec![0f32; NG * 64];
    for c in 0..64 {
        w[c] = 0.05 * uni(); // a: ordinary group
        // b: all zero (w[64..128] stays 0)
        w[128 + c] = if c / 8 == 3 { 0.0 } else { 0.05 * uni() }; // c: block 3 exactly zero
        w[192 + c] = 1.0e6 * uni(); // d: raw G far above 32767
        w[256 + c] = 1.0e-9 * uni(); // e: G rounds to 0 with nonzero blocks
        // f: block 5 is nonzero but its gain rounds to q1 = 0, so it must be coded as a zero block
        w[320 + c] = if c / 8 == 5 { 1.0e-4 * uni() } else { 0.05 * uni() };
    }
    let mut d_w = drv.htod_copy(&w)?;
    let mut d_q = drv.alloc_zeros::<f32>(NG * 64)?;
    let mut d_idx = drv.alloc_zeros::<u8>(NG * 16)?;
    let mut d_qn = drv.alloc_zeros::<u8>(NG * 4)?;
    let mut d_g = drv.alloc_zeros::<u16>(NG)?;
    let mut d_ovf = drv.alloc_zeros::<i32>(NG)?;
    let mut ng = NG as i32;
    let mut p = [
        d_w.as_param(), d_q.as_param(), d_idx.as_param(), d_qn.as_param(),
        d_g.as_param(), d_ovf.as_param(), arg_ptr(&mut ng),
    ];
    unsafe {
        drv.launch(f, (1, 1, 1), (32, 1, 1), 0, &mut p)?;
    }
    drv.synchronize()?;
    let q = drv.dtoh_copy(&d_q)?;
    let mut m = E8ExpertMatrix::zeros(NG, 64);
    m.idx = drv.dtoh_copy(&d_idx)?;
    m.q = drv.dtoh_copy(&d_qn)?;
    m.g = drv.dtoh_copy(&d_g)?;
    let ovf = drv.dtoh_copy(&d_ovf)?;

    let exact = |n: usize| {
        let wt = m.w_tilde_group(n);
        (0..64).all(|c| q[n * 64 + c] as f64 * 524_288.0 == m.g[n] as f64 * wt[c] as f64)
    };
    let all_zero = |n: usize| m.g[n] == 0 && m.idx[n * 16..n * 16 + 16].iter().all(|&i| i == 240)
        && m.q[n * 4..n * 4 + 4].iter().all(|&b| b == 0) && q[n * 64..n * 64 + 64].iter().all(|&v| v == 0.0);
    let (num, den) = (0..64).fold((0f64, 0f64), |(a, b), c| {
        let e = (q[c] - w[c]) as f64;
        (a + e * e, b + (w[c] as f64) * (w[c] as f64))
    });
    let c_block3 = m.q1(2, 3) == 0 && m.idx[2 * 16 + 3] == 240 && m.idx[2 * 16 + 8 + 3] == 240;
    let f_block5 = m.q1(5, 5) == 0 && m.idx[5 * 16 + 5] == 240 && m.idx[5 * 16 + 8 + 5] == 240;
    let cases = [
        ("a ordinary", m.check_group(0).is_ok() && exact(0) && ovf[0] == 0 && m.g[0] > 0 && num / den < 0.25),
        ("b all-zero", m.check_group(1).is_ok() && all_zero(1) && ovf[1] == 0),
        ("c zero block", m.check_group(2).is_ok() && exact(2) && c_block3 && m.g[2] > 0 && ovf[2] == 0),
        ("d overflow", ovf[3] != 0),
        ("e G rounds to 0", m.check_group(4).is_ok() && all_zero(4) && ovf[4] == 0),
        ("f small block codes as zero", m.check_group(5).is_ok() && exact(5) && f_block5 && m.g[5] > 0 && ovf[5] == 0),
    ];
    println!(
        "[V10-SELFTEST] a: G={} rel_sq_err={:.4} | c: G={} | d: overflow flag={} G={} | e: G={}",
        m.g[0], num / den, m.g[2], ovf[3], m.g[3], m.g[4]
    );
    let mut failed = 0;
    for (name, ok) in cases {
        println!("[V10-SELFTEST] case {name}: {}", if ok { "PASS" } else { "FAIL" });
        failed += (!ok) as usize;
    }
    if failed > 0 {
        return Err(format!("V10 SELFTEST FAILED: {failed} of 6 cases").into());
    }
    println!("[V10-SELFTEST] all 6 cases PASS");
    Ok(())
}

/// D97 self-test (--d97-selftest): d97_midnorm_penalty_bwd_kernel against a central finite difference
/// of P(v) = lambda * max(0, 1 - r(v)/256)^2, r(v) = sqrt(mean((v - mean v)^2) + 64) (the forward's
/// recorded centered RMS), in the trainer's float carrier units u = v/256. The kernel is fed what the
/// trainer feeds it, the norm output 256 (v - mean) / r. Rows below 256 must match the finite difference
/// (including one at r ~ 21.5, where the norm's +64 matters); a row above 256 must be left bit-identical;
/// a row starting at 3.999 must stay inside the +-4 bound.
pub fn run_d97_selftest() -> Result<(), Box<dyn std::error::Error>> {
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    let f = drv.get_function(module, "d97_midnorm_penalty_bwd_kernel")?;
    const D: usize = 512;
    // (target RMS, DC offset, starting gradient): four rows below 256, one above, one below with a large mean,
    // one at r ~ 21.5 where dropping the norm's +64 overstates the gradient by ~7% (issue #11), and one whose
    // starting gradient is 3.999 so the +-4 bound must engage (checked separately, not against the FD).
    let rows: [(f64, f64, Option<f32>); 8] = [
        (120.0, 0.0, None),
        (200.0, 0.0, None),
        (240.0, 0.0, None),
        (255.0, 0.0, None),
        (300.0, 0.0, None),
        (180.0, 90.0, None),
        (20.0, 0.0, None),
        (120.0, 0.0, Some(3.999)),
    ];
    let n = rows.len();
    let lambda = 4.0f64;
    let mut s = 0xD97D_97D9_7D97_D97Du64;
    let mut uni = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let rms_of = |v: &[f64]| -> f64 {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64 + 64.0).sqrt()
    };
    let pen = |v: &[f64]| -> f64 {
        let h = 1.0 - rms_of(v) / 256.0;
        if h > 0.0 { lambda * h * h } else { 0.0 }
    };
    let mut v_all = vec![0i32; n * D];
    // What the trainer passes: the norm's saved output 256 (x - mean) / r, r = sqrt(var + 64), rounded and
    // clamped as the forward does.
    let mut y_all = vec![0i32; n * D];
    let mut rms_all = vec![0f32; n];
    let mut g0 = vec![0f32; n * D];
    for (r, &(target, dc, g_start)) in rows.iter().enumerate() {
        let raw: Vec<f64> = (0..D).map(|_| uni()).collect();
        let m = raw.iter().sum::<f64>() / D as f64;
        let sd = (raw.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / D as f64).sqrt();
        for i in 0..D {
            v_all[r * D + i] = ((raw[i] - m) / sd * target + dc).round() as i32;
            g0[r * D + i] = g_start.unwrap_or((0.5 * uni()) as f32);
        }
        let vf: Vec<f64> = v_all[r * D..(r + 1) * D].iter().map(|&x| x as f64).collect();
        let rv = rms_of(&vf);
        rms_all[r] = rv as f32;
        let mv = vf.iter().sum::<f64>() / D as f64;
        for i in 0..D {
            y_all[r * D + i] = ((256.0 * (vf[i] - mv) / rv).round() as i32).clamp(-2048, 2047);
        }
    }
    let mut d_v = drv.htod_copy(&y_all)?;
    let mut d_r = drv.htod_copy(&rms_all)?;
    let mut d_g = drv.htod_copy(&g0)?;
    let mut coef = (2.0 * lambda / D as f64) as f32;
    let (mut n_i32, mut d_i32) = (n as i32, D as i32);
    let mut p = [d_v.as_param(), d_r.as_param(), d_g.as_param(), arg_ptr(&mut coef), arg_ptr(&mut n_i32), arg_ptr(&mut d_i32)];
    unsafe {
        drv.launch(f, (n as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
    }
    let g1 = drv.dtoh_copy(&d_g)?;
    let mut ok = true;
    for (r, &(target, dc, g_start)) in rows.iter().enumerate() {
        if g_start.is_some() {
            // Bound row: every output must stay within +-4 and some must sit exactly on +4.
            let out = &g1[r * D..(r + 1) * D];
            let over = out.iter().filter(|&&g| !(g.abs() <= 4.0)).count();
            let at4 = out.iter().filter(|&&g| g == 4.0).count();
            let pass = over == 0 && at4 > 0;
            ok &= pass;
            println!(
                "[D97-SELFTEST] row {} target_rms={} start_grad={:?} r={:.2} | bound row: |g|>4 count={} g==4 count={} -> {}",
                r, target, g_start, rms_all[r], over, at4, if pass { "PASS" } else { "FAIL" }
            );
            continue;
        }
        let vf: Vec<f64> = v_all[r * D..(r + 1) * D].iter().map(|&x| x as f64).collect();
        let (mut num, mut den, mut dot) = (0.0f64, 0.0f64, 0.0f64);
        let mut changed = 0usize;
        for i in 0..D {
            let mut vp = vf.clone();
            let mut vm = vf.clone();
            vp[i] += 0.5;
            vm[i] -= 0.5;
            let fd = 256.0 * (pen(&vp) - pen(&vm)) / 1.0; // dP/du_i, u = v/256, step 1.0 in v
            let got = (g1[r * D + i] - g0[r * D + i]) as f64;
            if g1[r * D + i].to_bits() != g0[r * D + i].to_bits() {
                changed += 1;
            }
            num += (got - fd) * (got - fd);
            den += fd * fd;
            dot += got * fd;
        }
        let rel = if den > 0.0 { (num / den).sqrt() } else { num.sqrt() };
        let cos = if den > 0.0 { dot / (den.sqrt() * (num + den).sqrt().max(1e-30)) } else { 0.0 };
        let below = rms_all[r] < 256.0;
        let pass = if below { rel < 1.0e-2 && dot > 0.0 } else { changed == 0 };
        ok &= pass;
        println!(
            "[D97-SELFTEST] row {} target_rms={} dc={} r={:.2} below256={} | rel_err_vs_fd={:.3e} sign_dot={:+.3e} changed={} -> {}",
            r, target, dc, rms_all[r], below, rel, dot, changed, if pass { "PASS" } else { "FAIL" }
        );
        let _ = cos;
    }
    if ok {
        println!("[D97-SELFTEST] PASS: penalty gradient matches the finite difference; rows >= 256 untouched; +-4 bound holds");
        Ok(())
    } else {
        Err("[D97-SELFTEST] FAIL".into())
    }
}

/// Conv gain bound self-test (--conv-bound-selftest): conv_l1_project_kernel against a host reference at
/// G = 1.05. Channels with ||(1 + wc0, wc1, wc2, wc3)||_1 <= G must stay bit-identical (shadow and i16);
/// channels above G must come out with u scaled by G/||u||_1 (shadow within 1e-6, i16 = round(shadow*1024))
/// and ||u||_1 <= G + 1e-5.
pub fn run_conv_bound_selftest() -> Result<(), Box<dyn std::error::Error>> {
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    let f = drv.get_function(module, "conv_l1_project_kernel")?;
    let g_max = 1.05f32;
    // Per channel (wc0, wc1, wc2, wc3) and a label.
    let cases: [([f32; 4], &str); 8] = [
        ([0.0, 0.0, 0.0, 0.0], "zero taps (gain 1.0)"),
        ([0.1, 0.05, 0.0, 0.0], "DC gain 1.15"),
        ([0.0, 0.8, -0.8, 0.8], "alternating taps"),
        ([-0.3, 0.3, 0.0, 0.0], "smoothing filter, ||u||_1 = 1.0"),
        ([-1.5, 0.2, 0.0, 0.0], "u0 = -0.5, ||u||_1 = 0.7"),
        ([1.0, 0.0, 0.0, 0.0], "lag-0 tap +1.0"),
        ([0.02, 0.0, 0.0, 0.0], "||u||_1 = 1.02 <= G"),
        ([-0.4, 0.5, -0.5, 0.5], "u0 = 0.6 with alternating lags"),
    ];
    let d = cases.len();
    let mut shadow = vec![0f32; CONV_TAPS * d];
    for (ch, (w, _)) in cases.iter().enumerate() {
        for k in 0..CONV_TAPS {
            shadow[k * d + ch] = w[k];
        }
    }
    let q0: Vec<i16> = shadow.iter().map(|&w| (w * 1024.0).round() as i16).collect();
    let mut d_sh = drv.htod_copy(&shadow)?;
    let mut d_q = drv.htod_copy(&q0)?;
    let (mut d_i32, mut g_arg, mut sc, mut mx) = (d as i32, g_max, 1024.0f32, 2048i32);
    let mut p = [d_sh.as_param(), d_q.as_param(), arg_ptr(&mut d_i32), arg_ptr(&mut g_arg), arg_ptr(&mut sc), arg_ptr(&mut mx)];
    unsafe {
        drv.launch(f, (1, 1, 1), (256, 1, 1), 0, &mut p)?;
    }
    let sh1 = drv.dtoh_copy(&d_sh)?;
    let q1 = drv.dtoh_copy(&d_q)?;
    let mut ok = true;
    for (ch, (w, label)) in cases.iter().enumerate() {
        let u: Vec<f64> = (0..CONV_TAPS).map(|k| if k == 0 { 1.0 + w[0] as f64 } else { w[k] as f64 }).collect();
        let l1_in: f64 = u.iter().map(|x| x.abs()).sum();
        let got: Vec<f32> = (0..CONV_TAPS).map(|k| sh1[k * d + ch]).collect();
        let got_q: Vec<i16> = (0..CONV_TAPS).map(|k| q1[k * d + ch]).collect();
        let l1_out: f64 = (1.0 + got[0] as f64).abs() + (1..CONV_TAPS).map(|k| (got[k] as f64).abs()).sum::<f64>();
        let pass = if l1_in <= g_max as f64 {
            (0..CONV_TAPS).all(|k| got[k].to_bits() == shadow[k * d + ch].to_bits() && got_q[k] == q0[k * d + ch])
        } else {
            let s = g_max as f64 / l1_in;
            let want: Vec<f64> = (0..CONV_TAPS).map(|k| if k == 0 { s * u[0] - 1.0 } else { s * u[k] }).collect();
            (0..CONV_TAPS).all(|k| {
                (got[k] as f64 - want[k]).abs() < 1e-6 && got_q[k] as i32 == (got[k] * 1024.0).round() as i32
            }) && l1_out <= g_max as f64 + 1e-5
        };
        ok &= pass;
        println!(
            "[GAIN-SELFTEST] ch {} {:<34} ||u||_1 in={:.4} out={:.4} taps_out=[{:+.4} {:+.4} {:+.4} {:+.4}] -> {}",
            ch, label, l1_in, l1_out, got[0], got[1], got[2], got[3], if pass { "PASS" } else { "FAIL" }
        );
    }
    if ok {
        println!("[GAIN-SELFTEST] PASS: channels <= G untouched; channels > G rescaled to ||u||_1 = G");
        Ok(())
    } else {
        Err("[GAIN-SELFTEST] FAIL".into())
    }
}

/// `[G-P2D-ROUNDTRIP-ALL5]`: Trains a smoke-size All-5-Pillars model (`weight_code=7 --moe-2i2i
/// --s3-primary --mem-mode 10 --opt-low-state`), exports `UORL v10`, reloads from disk, and
/// confirms a 0-step `--resume` reproduces exact `GPU == CPU == Disk Reload` parity (`0` mismatches).
pub fn verify_p2d_all5_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let tmp_dir = std::env::temp_dir().join(format!("uor_p2d_all5_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir)?;
    let tok_path = tmp_dir.join("tok.json");
    let model_path = tmp_dir.join("all5.uor-lut");
    let resume_out = tmp_dir.join("all5_resumed.uor-lut");
    std::fs::write(&tok_path, "{}")?;

    let mut train_cfg = Gate1Config {
        tier: uor_r4_core::TIER_6M,
        smoke_test: true,
        diag_bigram: false,
        freeze_blocks: false,
        tokens_path: None,
        mask_path: None,
        tokenizer_path: Some(tok_path.to_string_lossy().into_owned()),
        out_path: model_path.to_string_lossy().into_owned(),
        resume_path: None,
        start_cursor: 0,
        max_tokens: None,
        steps: 3,
        batch: 2,
        seq_len: 64,
        lr: 0.0020,
        eval_every: 10,
        turn_aligned: false,
        clip_norm: 1e30,
        warmup_frac: 0.0,
        router_ema: false,
        log_every: 10,
        diag_every: 0,
        stop_at_step: 3,
        save_steps: Vec::new(),
        grad_compare: false,
        grad_compare_steps: 1,
        weight_code: 7,
        v10_run: Some("p2d-all5-smoke".into()),
        v10_data: Some("synth".into()),
        carrier_exact_bwd: true,
        norm_true_scale: true,
        mid_norm_penalty: 4.0,
        conv_gain_max: 1.20,
        w_sh_out_init_q10: 2048,
        mem_mode: 10,
        num_blocks_override: Some(2),
        shared_inter_override: None,
        stage3a_split_block: 0,
        stage3a_target_frac: 1.0,
        stage3a_random: false,
        stage3b_layout: None,
        stage3b_stride: 4,
        stage3b_cl06: false,
        stage3b_cl06_null: 0,
        tc_trunk: true,
        s3_harmonics_native: true,
        s3_primary: true,
        s3_bandlimit: 8,
        s3_null: S3NullMode::None,
        s3_grad_route: S3GradRoute::All,
        s3_grow_sched: HarmonicGrowthSchedule { steps: [1, 2, 3], sobolev: true },
        s3_sobolev: true,
        wigner_d: false,
        wigner_d_null: WignerDNullArg::None,
        hopf_fibre_mode: 0,
        uor_addr_tiles: 32,
        uor_addr4_cb_lr_mult: 24.0,
        uor_addr4_cb_wd: 0.05,
        moe_2i2i: true,
        moe_2i2i_grow_sched: MoE2I2IGrowthSchedule { delta_start: 1, delta_ramp: 2 },
        moe_2i2i_lr_mult: 1.4,
        surprise_bwd_keep: 1.0,
        surprise_bwd_win: 64,
        surprise_bwd_random: false,
        surprise_force_compact: false,
        chunk_bwd_scan: false,
        opt_low_state: true,
        vocab_size_override: None,
        build_csr_topk: None,
        distill_uord: None,
        distill_alpha: 0.0,
        distill_temp: 1.0,
        mtp_heads: 0,
        train_csr_centroids: false,
        rlvr_rollouts: None,
        rlvr_kl_beta: 0.05,
        rlvr_replay_data: None,
        rlvr_replay_every: 0,
        rlvr_neg_scale: 1.0,
        direct_readout: false,
        init_qwen4_bundle: None,
        freeze_embed_readout_steps: 0,
        engram_on: false,
        engram_rows: 16384,
        engram_sites: Vec::new(),
        engram_null_perm: false,
        engram_lr_mult: 4.0,
        tile4_l2_scale: false,
    };
    run_gate1(train_cfg.clone())?;

    let m_orig = UorlV10Model::load_file(model_path.to_str().unwrap())?;
    let p_orig = m_orig.parity_probe();
    assert_eq!(m_orig.base.header.parity_checksum, p_orig);
    assert!(m_orig.tile4_up.is_some() && m_orig.base.moe_2i2i.is_some() && m_orig.base.s3_primary.is_some());

    // 0-step --resume from disk
    train_cfg.resume_path = Some(model_path.to_string_lossy().into_owned());
    train_cfg.out_path = resume_out.to_string_lossy().into_owned();
    train_cfg.steps = 0;
    train_cfg.stop_at_step = 0;
    train_cfg.w_sh_out_init_q10 = 0;
    train_cfg.s3_grow_sched = HarmonicGrowthSchedule::disabled();
    run_gate1(train_cfg)?;

    let m_resumed = UorlV10Model::load_file(resume_out.to_str().unwrap())?;
    let p_resumed = m_resumed.parity_probe();
    assert_eq!(p_resumed, p_orig, "0-step resume parity mismatch: 0x{p_resumed:016x} vs 0x{p_orig:016x}");
    assert_eq!(m_resumed.tile4_codebooks, m_orig.tile4_codebooks);
    assert_eq!(m_resumed.tile4_up, m_orig.tile4_up);
    assert_eq!(m_resumed.tile4_down, m_orig.tile4_down);
    assert_eq!(m_resumed.base.moe_2i2i, m_orig.base.moe_2i2i);
    assert_eq!(m_resumed.base.s3_primary, m_orig.base.s3_primary);

    let _ = std::fs::remove_dir_all(&tmp_dir);
    println!(
        "  [G-P2D-ROUNDTRIP-ALL5] weight_code=4 (tile4+moe_2i2i+s3_primary+mem_mode=10) export -> disk reload -> 0-step resume parity=0x{p_orig:016x} (0 mismatches) | PASS"
    );
    Ok(())
}

// ============================================================================================
// Phase 3 / P3-B: UORD v1 Streaming Reader, GPU Teacher Top-K Exporter, & CSR Recall Probe
// ============================================================================================

struct UordShardReader {
    dir: std::path::PathBuf,
    pub manifest: UordShardManifest,
    pub top_k: usize,
    cur_shard: usize,
    pkt: Option<UordPacket>,
    pos_in_shard: usize,
}

impl UordShardReader {
    pub fn rewind(&mut self) {
        self.cur_shard = 0;
        self.pos_in_shard = 0;
        self.pkt = None;
    }

    pub fn open(manifest_path: &Path, expected_vocab: usize) -> Result<Self, String> {
        let manifest = parse_uord_manifest(manifest_path)?;
        if manifest.vocab_size as usize != expected_vocab {
            return Err(format!(
                "UORD manifest vocab_size {} != training vocab {}",
                manifest.vocab_size, expected_vocab
            ));
        }
        if manifest.shards.is_empty() {
            return Err("UORD manifest has 0 shards".to_string());
        }
        let dir = manifest_path
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        let top_k = manifest.top_k as usize;
        Ok(Self {
            dir,
            manifest,
            top_k,
            cur_shard: 0,
            pkt: None,
            pos_in_shard: 0,
        })
    }

    fn ensure_loaded(&mut self) -> Result<(), String> {
        loop {
            let need_load = match &self.pkt {
                None => true,
                Some(p) => self.pos_in_shard >= p.tokens.len(),
            };
            if !need_load {
                return Ok(());
            }
            if self.pkt.is_some() {
                self.cur_shard = (self.cur_shard + 1) % self.manifest.shards.len();
                self.pos_in_shard = 0;
            }
            let entry = &self.manifest.shards[self.cur_shard];
            let sh_path = self.dir.join(&entry.filename);
            let bytes = std::fs::read(&sh_path)
                .map_err(|e| format!("failed to read UORD shard {}: {e}", sh_path.display()))?;
            let got_sha = sha256_hex(&bytes);
            if got_sha != entry.sha256 {
                return Err(format!(
                    "UORD shard {} SHA-256 mismatch: expected {}, got {}",
                    entry.filename, entry.sha256, got_sha
                ));
            }
            let pkt = decode_uord_packet(&bytes)?;
            if pkt.tokens.len() as u64 != entry.num_tokens || pkt.top_k as usize != self.top_k {
                return Err(format!(
                    "UORD shard {} metadata mismatch vs manifest",
                    entry.filename
                ));
            }
            self.pkt = Some(pkt);
        }
    }

    pub fn next_batch(
        &mut self,
        expected_tokens: &[u16],
        out_ids: &mut [u32],
        out_q88: &mut [i16],
    ) -> Result<(), String> {
        let k = self.top_k;
        assert_eq!(out_ids.len(), expected_tokens.len() * k);
        assert_eq!(out_q88.len(), expected_tokens.len() * k);
        for (i, &tok) in expected_tokens.iter().enumerate() {
            self.ensure_loaded()?;
            let pkt = self.pkt.as_ref().unwrap();
            let rec = &pkt.tokens[self.pos_in_shard];
            if rec.token_id != tok as u32 {
                return Err(format!(
                    "UORD shard alignment mismatch at shard {} pos {}: expected input token {}, shard has {}",
                    self.cur_shard, self.pos_in_shard, tok, rec.token_id
                ));
            }
            for (j, cand) in rec.candidates.iter().enumerate() {
                out_ids[i * k + j] = cand.id;
                out_q88[i * k + j] = cand.q88_logprob;
            }
            self.pos_in_shard += 1;
        }
        Ok(())
    }
}

/// Runs pure-integer GPU forward pass of a reloaded `UorlV10Model` up to `(d_ro_act_pos, d_ro_act_neg)`
/// for `--export-uord` and `--eval-csr-recall`.
#[allow(clippy::too_many_arguments)]
fn build_v10_forward_kernels<'a>(
    drv: &'a CudaDriver,
    loaded: &UorlV10Model,
    n_tok: usize,
) -> Result<(
    Gate1Kernels,
    TierConfig,
    usize,
    usize,
    usize,
    P13Kernels,
    DeviceBuf<'a, i16>,
    Vec<GpuBlock<'a>>,
    DeviceBuf<'a, u64>,
    DeviceBuf<'a, u64>,
    DeviceBuf<'a, i16>,
    DeviceBuf<'a, u64>,
    DeviceBuf<'a, u64>,
    DeviceBuf<'a, i16>,
    DeviceBuf<'a, i16>,
    Option<(S3NativeTables<'a>, Vec<S3NativeBlock<'a>>)>,
    Option<(Hopf2IHamTables<'a>, Vec<Hopf2IHamBlock<'a>>, B1Bufs<'a>, FwdI8Bufs<'a>)>,
    Option<(UorAddr4Tables<'a>, Vec<UorAddr4Block<'a>>, Option<(MoE2I2ITables<'a>, Vec<MoE2I2IBlockQ12Gpu<'a>>, MoE2I2IScratch<'a>, (i32, i32))>, B1Bufs<'a>, FwdI8Bufs<'a>)>,
    Option<(Stage3BParams, DeviceBuf<'a, i16>, Option<Stage3BCl06Gpu<'a>>)>,
), Box<dyn std::error::Error>> {
    let h = &loaded.base.header;
    let d = h.d_model as usize;
    let nb = h.num_blocks as usize;
    let ne = h.num_experts as usize;
    let inter = h.expert_inter as usize;
    let s_inter = h.shared_inter as usize;
    let ro_dim = h.ro_dim as usize;
    let nh = h.num_heads as usize;
    let vocab = h.vocab_size as usize;
    let shm = h.sh_modes as usize;
    let cfg = TierConfig {
        name: "v10-serve",
        num_blocks: nb,
        d_model: d,
        expert_inter: inter,
        num_experts: ne,
        top_k: h.top_k as usize,
        num_heads: nh,
        radial_shells: 4,
        vocab_size: vocab,
        csr_top_cells: loaded.base.csr_readout.as_ref().map_or(8, |c| c.top_k_cells as usize),
        clifford_slots: 64,
    };

    let module = drv.load_ptx(GATE1_PTX)?;
    let weight_code: i32 = if loaded.tile4_up.is_some() {
        7
    } else if loaded.ham2_up.is_some() {
        5
    } else {
        3
    };
    let mut kernels = Gate1Kernels {
        embed_fwd: drv.get_function(module, "embed_lookup_fwd_kernel")?,
        qk_proj_fwd: drv.get_function(module, "qk_proj_fwd_kernel")?,
        hopf_sh_fwd: drv.get_function(module, "hopf_sh_seq_fwd_kernel")?,
        pack_rms_int4: drv.get_function(module, "pack_rms_int4_kernel")?,
        h4_router_fwd: drv.get_function(module, "h4_content_router_fwd_kernel")?,
        experts_fwd: drv.get_function(module, "h4_routed_experts_fwd_kernel")?,
        ro_proj_fwd: drv.get_function(module, "ro_proj_fwd_kernel")?,
        full_readout_fwd: drv.get_function(module, "full_readout_fwd_kernel")?,
        full_readout_grad_voc: drv.get_function(module, "full_readout_grad_voc_kernel")?,
        ro_proj_bwd_dcarrier: drv.get_function(module, "ro_proj_bwd_dcarrier_kernel")?,
        ro_proj_grad: drv.get_function(module, "ro_proj_grad_kernel")?,
        centered_rmsnorm_bwd: drv.get_function(module, "centered_rmsnorm_bwd_kernel")?,
        shared_bwd_dcarrier: drv.get_function(module, "shared_expert_bwd_dcarrier_kernel")?,
        shared_bwd_dcarrier_t16: drv.get_function(module, "shared_expert_bwd_dcarrier_t16_kernel")?,
        qk_proj_bwd_add_tok: drv.get_function(module, "qk_proj_bwd_add_dcarrier_tok_kernel")?,
        v_proj_bwd_add_tok: drv.get_function(module, "v_proj_bwd_add_dcarrier_tok_kernel")?,
        shared_grad_up: drv.get_function(module, "shared_expert_grad_up_kernel")?,
        shared_grad_down: drv.get_function(module, "shared_expert_grad_down_kernel")?,
        experts_bwd: drv.get_function(module, "h4_routed_experts_bwd_kernel")?,
        h4_router_grad: drv.get_function(module, "h4_content_router_grad_kernel")?,
        hopf_sh_bwd: drv.get_function(module, "hopf_sh_seq_bwd_kernel")?,
        qk_proj_bwd_add: drv.get_function(module, "qk_proj_bwd_add_dcarrier_kernel")?,
        v_proj_bwd_add: drv.get_function(module, "v_proj_bwd_add_dcarrier_kernel")?,
        adamw_ste_2bit: drv.get_function(module, "adamw_ste_commit_2bit_kernel")?,
        embed_bwd: drv.get_function(module, "embed_bwd_scatter_kernel")?,
        adamw_i16: drv.get_function(module, "adamw_commit_i16_kernel")?,
        grad_sumsq: drv.get_function(module, "grad_sumsq_partial_kernel")?,
        grad_absmax: drv.get_function(module, "grad_absmax_partial_kernel")?,
        router_stats: drv.get_function(module, "router_score_stats_kernel")?,
        experts_fwd_deq: drv.get_function(module, "h4_routed_experts_fwd_deq_kernel")?,
        experts_bwd_deq: drv.get_function(module, "h4_routed_experts_bwd_deq_kernel")?,
        experts_bwd_prep: drv.get_function(module, "h4_routed_experts_bwd_deq_prep_kernel")?,
        exbwd_p1: drv.get_function(module, "exbwd_p1_kernel")?,
        exbwd_p2: drv.get_function(module, "exbwd_p2_kernel")?,
        exbwd_combine: drv.get_function(module, "h4_experts_bwd_combine_kernel")?,
        route_count: drv.get_function(module, "expert_route_count_kernel")?,
        route_scan: drv.get_function(module, "expert_route_scan_kernel")?,
        route_scatter: drv.get_function(module, "expert_route_scatter_kernel")?,
        expert_gemm: drv.get_function(module, "expert_grad_gemm_kernel")?,
        seqred_proj: drv.get_function(module, "seqred_proj_grad_kernel")?,
        seqred_proj32: drv.get_function(module, "seqred_proj_grad32_kernel")?,
        seqred_shared_down: drv.get_function(module, "seqred_shared_down_grad_kernel")?,
        seqred_shared_down32: drv.get_function(module, "seqred_shared_down_grad32_kernel")?,
        seqred_readout: drv.get_function(module, "seqred_readout_grad_kernel")?,
        router_grad_bucketed: drv.get_function(module, "h4_router_grad_bucketed_kernel")?,
        adamw_code: drv.get_function(module, "adamw_ste_commit_code_kernel")?,
        experts_fwd_e8v10: drv.get_function(module, "h4_routed_experts_fwd_e8v10_kernel")?,
        adamw_v10: drv.get_function(module, "adamw_ste_commit_v10_kernel")?,
        adamw_v10_update: drv.get_function(module, "adamw_v10_update_kernel")?,
        e8v10_pack_i8: drv.get_function(module, "e8v10_pack_i8_kernel")?,
        expert_fwd_up_i8: drv.get_function(module, "expert_fwd_up_i8_kernel")?,
        expert_fwd_down_i8: drv.get_function(module, "expert_fwd_down_i8_kernel")?,
        experts_combine_e8v10: drv.get_function(module, "h4_experts_combine_e8v10_kernel")?,
        e8v10_quantize_rows: drv.get_function(module, "e8v10_quantize_rows_kernel")?,
        code: weight_code,
        hopf_sh_bwd_exact: drv.get_function(module, "hopf_sh_seq_bwd_exact_kernel")?,
        hopf_clamp_stats: drv.get_function(module, "hopf_clamp_stats_kernel")?,
        p2_mix_diag: drv.get_function(module, "p2_mix_diag_kernel")?,
        hopf_qkn_fwd: drv.get_function(module, match loaded.base.mem_mode { 10 => "hopf_qkn_seq_fwd_dk16_gate_q10_l3_bias_kernel", 9 => "hopf_qkn_seq_fwd_dk16_gate_q10_l3_kernel", 8 => "hopf_qkn_seq_fwd_dk16_gate_q10_kernel", 7 => "hopf_qkn_seq_fwd_dk16_gate_kernel", 6 => "hopf_qkn_seq_fwd_dk16_kernel", _ => "hopf_qkn_seq_fwd_kernel" })?,
        hopf_qkn_bwd: drv.get_function(module, match loaded.base.mem_mode { 10 => "hopf_qkn_seq_bwd_dk16_gate_q10_l3_bias_kernel", 9 => "hopf_qkn_seq_bwd_dk16_gate_q10_l3_kernel", 8 => "hopf_qkn_seq_bwd_dk16_gate_q10_kernel", 7 => "hopf_qkn_seq_bwd_dk16_gate_kernel", 6 => "hopf_qkn_seq_bwd_dk16_kernel", _ => "hopf_qkn_seq_bwd_kernel" })?,
        hopf_m10_prep_kq: drv.get_function(module, "hopf_qkn_m10_prep_kq_kernel")?,
        hopf_m10_fwd_scan: drv.get_function(module, "hopf_qkn_m10_seq_fwd_scan_kernel")?,
        hopf_m10_bwd_scan: drv.get_function(module, "hopf_qkn_m10_seq_bwd_scan_kernel")?,
        hopf_m10_bwd_scan_win: drv.get_function(module, "hopf_qkn_m10_seq_bwd_scan_win_kernel")?,
        hopf_m10_chunk_bwd_mat: drv.get_function(module, "hopf_qkn_m10_chunk_bwd_mat_kernel")?,
        hopf_m10_chunk_bwd_pass1: drv.get_function(module, "hopf_qkn_m10_chunk_bwd_pass1_kernel")?,
        hopf_m10_chunk_bwd_prefix: drv.get_function(module, "hopf_qkn_m10_chunk_bwd_prefix_kernel")?,
        hopf_m10_chunk_bwd_pass2: drv.get_function(module, "hopf_qkn_m10_chunk_bwd_pass2_kernel")?,
        hopf_m10_bwd_kq_post: drv.get_function(module, "hopf_qkn_m10_bwd_kq_post_kernel")?,
        hopf_m10_bwd_bias: drv.get_function(module, "hopf_qkn_m10_bwd_bias_kernel")?,
        b3_hmem_coalesced_to_strided: drv.get_function(module, "b3_hmem_coalesced_to_strided_kernel")?,
        shm,
        mem_mode: loaded.base.mem_mode as i32,
        p2_expert_diag: drv.get_function(module, "p2_expert_diag_kernel")?,
        row_rms: drv.get_function(module, "row_rms_q8_kernel")?,
        rmsnorm_bwd_inscale: drv.get_function(module, "centered_rmsnorm_bwd_inscale_kernel")?,
        d97_midnorm_bwd: drv.get_function(module, "d97_midnorm_penalty_bwd_kernel")?,
        conv_l1_project: drv.get_function(module, "conv_l1_project_kernel")?,
        s3a_copy_i32: drv.get_function(module, "stage3a_copy_i32_kernel")?,
        s3a_gate_score: drv.get_function(module, "stage3a_gate_score_kernel")?,
        s3a_compact_index: drv.get_function(module, "stage3a_compact_index_kernel")?,
        s3a_gather: drv.get_function(module, "stage3a_gather_kernel")?,
        s3a_scatter_blend_fwd: drv.get_function(module, "stage3a_scatter_blend_fwd_kernel")?,
        s3a_scatter_blend_bwd: drv.get_function(module, "stage3a_scatter_blend_bwd_kernel")?,
        s3a_gather_bwd_add: drv.get_function(module, "stage3a_gather_bwd_add_kernel")?,
        s3b_chunk_pool_fwd: drv.get_function(module, "stage3b_chunk_pool_fwd_kernel")?,
        s3b_chunk_inject_fwd: drv.get_function(module, "stage3b_chunk_inject_fwd_kernel")?,
        s3b_chunk_inject_bwd: drv.get_function(module, "stage3b_chunk_inject_bwd_kernel")?,
        s3b_chunk_pool_bwd: drv.get_function(module, "stage3b_chunk_pool_bwd_kernel")?,
        s3b_cl06_select_apply_fwd: drv.get_function(module, "stage3b_cl06_select_apply_fwd_kernel")?,
        s3b_cl06_apply_inv: drv.get_function(module, "stage3b_cl06_apply_inv_kernel")?,
        s3b_cl06_apply_fwd_grad: drv.get_function(module, "stage3b_cl06_apply_fwd_grad_kernel")?,
        s3b_cl06_bwd: drv.get_function(module, "stage3b_cl06_bwd_kernel")?,
        s3b_cl06_adamw_ste: drv.get_function(module, "stage3b_cl06_adamw_ste_kernel")?,
    };
    let _ = &mut kernels;
    let pk = P13Kernels::load(drv)?;

    let d_embed_q8 = drv.htod_copy(&loaded.base.embed_q8)?;
    let d_ro_pos = drv.htod_copy(&loaded.base.ro_proj.pos_bits)?;
    let d_ro_neg = drv.htod_copy(&loaded.base.ro_proj.neg_bits)?;
    let d_ro_scale = drv.htod_copy(&loaded.base.ro_proj.row_scale_q15)?;
    let d_voc_pos = drv.htod_copy(&loaded.base.vocab_rows.pos_bits)?;
    let d_voc_neg = drv.htod_copy(&loaded.base.vocab_rows.neg_bits)?;
    let d_voc_scale = drv.htod_copy(&loaded.base.vocab_rows.row_scale_q15)?;
    let d_voc_bias = drv.htod_copy(&loaded.base.vocab_bias_q8)?;

    let wpr_d = d / 64;
    let qk_dim = nh * shm;
    let has_moe = loaded.base.moe_2i2i.is_some();
    let mut gpu_blocks = Vec::with_capacity(nb);
    for (bi, blk) in loaded.base.blocks.iter().enumerate() {
        let up_deq_buf = if let Some(ref e8u) = loaded.e8_up.get(bi) {
            let (_, _, _, deq) = flatten_e8_planes(e8u);
            drv.htod_copy(&deq)?
        } else {
            drv.alloc_zeros::<f32>(ne * inter * d)?
        };
        let dn_deq_buf = if let Some(ref e8d) = loaded.e8_down.get(bi) {
            let (_, _, _, deq) = flatten_e8_planes(e8d);
            drv.htod_copy(&deq)?
        } else {
            drv.alloc_zeros::<f32>(ne * d * inter)?
        };
        let mut rbias = blk.router_bias.clone();
        if rbias.len() != ne {
            rbias.resize(ne, 0);
        }
        let mut gp_len = blk.w_gate.pos_bits.len();
        let need_gw = ne * wpr_d;
        let mut gp = blk.w_gate.pos_bits.clone();
        let mut gn = blk.w_gate.neg_bits.clone();
        let mut gs = blk.w_gate.row_scale_q15.clone();
        if gp_len != need_gw {
            gp.resize(need_gw, 0);
            gn.resize(need_gw, 0);
            gs.resize(ne, 128);
            gp_len = need_gw;
        }
        let _ = gp_len;
        gpu_blocks.push(GpuBlock {
            w_conv: drv.htod_copy(&blk.w_conv)?,
            w_conv_shadow: drv.alloc_zeros::<f32>(1)?,
            w_conv_m: drv.alloc_zeros::<f32>(1)?,
            w_conv_v: drv.alloc_zeros::<f32>(1)?,
            w_rotor: drv.htod_copy(&blk.w_rotor)?,
            w_sh_k: drv.htod_copy(&blk.w_sh_k)?,
            w_sh_k_shadow: drv.alloc_zeros::<f32>(1)?,
            w_sh_k_m: drv.alloc_zeros::<f32>(1)?,
            w_sh_k_v: drv.alloc_zeros::<f32>(1)?,
            w_sh_q: drv.htod_copy(&blk.w_sh_q)?,
            w_sh_q_shadow: drv.alloc_zeros::<f32>(1)?,
            w_sh_q_m: drv.alloc_zeros::<f32>(1)?,
            w_sh_q_v: drv.alloc_zeros::<f32>(1)?,
            w_sh_out: drv.htod_copy(&blk.w_sh_out)?,
            w_sh_out_shadow: drv.alloc_zeros::<f32>(1)?,
            w_sh_out_m: drv.alloc_zeros::<f32>(1)?,
            w_sh_out_v: drv.alloc_zeros::<f32>(1)?,
            router_bias: drv.htod_copy(&rbias)?,
            router_bias_host: rbias,
            expert_hits: drv.alloc_zeros::<u32>(1)?,
            wq_rows: blk.w_attn_q.rows,
            wq_pos: drv.htod_copy(&zero_padded(&blk.w_attn_q.pos_bits, qk_dim * wpr_d))?,
            wq_neg: drv.htod_copy(&zero_padded(&blk.w_attn_q.neg_bits, qk_dim * wpr_d))?,
            wq_scale: drv.htod_copy(&zero_padded(&blk.w_attn_q.row_scale_q15, qk_dim))?,
            wq_shadow: drv.alloc_zeros::<f32>(1)?,
            wq_m: drv.alloc_zeros::<f32>(1)?,
            wq_v: drv.alloc_zeros::<f32>(1)?,
            wk_pos: drv.htod_copy(&blk.w_attn_k.pos_bits)?,
            wk_neg: drv.htod_copy(&blk.w_attn_k.neg_bits)?,
            wk_scale: drv.htod_copy(&blk.w_attn_k.row_scale_q15)?,
            wk_shadow: drv.alloc_zeros::<f32>(1)?,
            wk_m: drv.alloc_zeros::<f32>(1)?,
            wk_v: drv.alloc_zeros::<f32>(1)?,
            wv_pos: drv.htod_copy(&blk.w_attn_v.pos_bits)?,
            wv_neg: drv.htod_copy(&blk.w_attn_v.neg_bits)?,
            wv_scale: drv.htod_copy(&blk.w_attn_v.row_scale_q15)?,
            wv_shadow: drv.alloc_zeros::<f32>(1)?,
            wv_m: drv.alloc_zeros::<f32>(1)?,
            wv_v: drv.alloc_zeros::<f32>(1)?,
            wgate_pos: drv.htod_copy(&gp)?,
            wgate_neg: drv.htod_copy(&gn)?,
            wgate_scale: drv.htod_copy(&gs)?,
            wgate_shadow: drv.alloc_zeros::<f32>(1)?,
            wgate_m: drv.alloc_zeros::<f32>(1)?,
            wgate_v: drv.alloc_zeros::<f32>(1)?,
            shared_up_pos: drv.htod_copy(&blk.shared_up.pos_bits)?,
            shared_up_neg: drv.htod_copy(&blk.shared_up.neg_bits)?,
            shared_up_scale: drv.htod_copy(&blk.shared_up.row_scale_q15)?,
            shared_up_shadow: drv.alloc_zeros::<f32>(1)?,
            shared_up_m: drv.alloc_zeros::<f32>(1)?,
            shared_up_v: drv.alloc_zeros::<f32>(1)?,
            shared_dn_pos: drv.htod_copy(&blk.shared_down.pos_bits)?,
            shared_dn_neg: drv.htod_copy(&blk.shared_down.neg_bits)?,
            shared_dn_scale: drv.htod_copy(&blk.shared_down.row_scale_q15)?,
            shared_dn_shadow: drv.alloc_zeros::<f32>(1)?,
            shared_dn_m: drv.alloc_zeros::<f32>(1)?,
            shared_dn_v: drv.alloc_zeros::<f32>(1)?,
            up_pos: drv.alloc_zeros::<u64>(1)?,
            up_neg: drv.alloc_zeros::<u64>(1)?,
            up_scale: drv.alloc_zeros::<i16>(1)?,
            up_shadow: drv.alloc_zeros::<f32>(1)?,
            up_m: drv.alloc_zeros::<f32>(1)?,
            up_v: drv.alloc_zeros::<f32>(1)?,
            down_pos: drv.alloc_zeros::<u64>(1)?,
            down_neg: drv.alloc_zeros::<u64>(1)?,
            down_scale: drv.alloc_zeros::<i16>(1)?,
            down_shadow: drv.alloc_zeros::<f32>(1)?,
            down_m: drv.alloc_zeros::<f32>(1)?,
            down_v: drv.alloc_zeros::<f32>(1)?,
            up_deq: up_deq_buf,
            down_deq: dn_deq_buf,
            up_idx: drv.alloc_zeros::<u8>(1)?,
            up_q: drv.alloc_zeros::<u8>(1)?,
            up_g: drv.alloc_zeros::<u16>(1)?,
            down_idx: drv.alloc_zeros::<u8>(1)?,
            down_q: drv.alloc_zeros::<u8>(1)?,
            down_g: drv.alloc_zeros::<u16>(1)?,
            saved_normed: drv.alloc_zeros::<i32>(n_tok * d)?,
            saved_v_proj: drv.alloc_zeros::<i32>(n_tok * d)?,
            saved_pre_act_pos: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?,
            saved_pre_act_neg: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?,
            saved_pre_act_i8: drv.alloc_zeros::<i8>(1)?,
            saved_exp_normed: drv.alloc_zeros::<i32>(1)?,
            saved_kq_sh: drv.alloc_zeros::<i16>(n_tok * nh * 2 * shm)?,
            saved_kq_r: drv.alloc_zeros::<f32>(1)?,
            saved_sh_basis: drv.alloc_zeros::<i16>(n_tok * SPHERICAL_HARMONICS_L4)?,
            saved_hmem: drv.alloc_zeros::<i16>(if loaded.base.mem_mode >= 5 { 1 } else { n_tok * d * ASSOC_MODES_V6 })?,
            saved_hmem_q18: drv.alloc_zeros::<i32>(if loaded.base.mem_mode >= 5 { n_tok * d * shm } else { 1 })?,
            saved_beta_q8: drv.alloc_zeros::<u16>(if loaded.base.mem_mode == 10 { n_tok * nh } else { 1 })?,
            saved_act_pos: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?,
            saved_act_neg: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?,
            saved_act_i8: drv.alloc_zeros::<i8>(n_tok * d)?,
            saved_shared_hidden: drv.alloc_zeros::<i32>(1)?,
            saved_hidden: drv.alloc_zeros::<i32>(1)?,
            expert_ids: drv.alloc_zeros::<u32>(n_tok * 2)?,
            expert_w_q15: drv.alloc_zeros::<i32>(n_tok * 2)?,
        });
    }

    let s3b_gpu = match &loaded.base.stage3b {
        Some(s) => {
            let cl06 = match &loaded.base.stage3b_cl06 {
                Some(sel) => Some(Stage3BCl06Gpu::new(drv, (n_tok / s.stride).max(1), d, Some(sel), 0)?),
                None => None,
            };
            Some((s.clone(), drv.htod_copy(&s.w_up_inj_q10)?, cl06))
        }
        None => None,
    };

    let s3p_gpu = if let Some(ref s3p) = loaded.base.s3_primary {
        let mut tbl = S3NativeTables::build(drv, s3p.l_max as usize, S3NullMode::None, S3GradRoute::All, true)?;
        if loaded.base.wigner_d.is_some() {
            tbl.enable_wigner_d(drv, WignerDNullArg::None)?;
        }
        let mut blks = Vec::with_capacity(nb);
        for bi in 0..nb {
            let t_blk = if let Some((ref sb, _, _)) = s3b_gpu {
                if bi >= sb.n_low && bi < sb.n_low + sb.n_up { n_tok / sb.stride } else { n_tok }
            } else {
                n_tok
            };
            let mut sb = S3NativeBlock::new_with_primary(
                drv, bi, 1, t_blk, nh, qk_dim, s3p.l_max as usize, true, Some(&tbl.harm_table), Some(&s3p.blocks[bi]),
            )?;
            if let Some(ref wd) = loaded.base.wigner_d {
                sb.enable_wigner_d(drv, &pk, &mut tbl, nh, Some(&wd.heads[bi * nh..(bi + 1) * nh]))?;
            }
            blks.push(sb);
        }
        Some((tbl, blks))
    } else {
        None
    };

    let r_routes = if has_moe { 2 * MOE_2I2I_ACTIVE_K * n_tok } else { 2 * n_tok };
    let n_chunks = r_routes.div_ceil(ROUTE_CHUNK);
    let make_b1 = || -> Result<B1Bufs<'a>, String> {
        Ok(B1Bufs {
            gd_rows: drv.alloc_zeros::<f32>(1)?,
            gu_rows: drv.alloc_zeros::<f32>(1)?,
            hq_rows: drv.alloc_zeros::<f32>(1)?,
            counts: drv.alloc_zeros::<i32>(n_chunks * ne)?,
            starts: drv.alloc_zeros::<i32>(ne + 1)?,
            perm: drv.alloc_zeros::<i32>(r_routes)?,
            dhid_rows: drv.alloc_zeros::<f32>(1)?,
            rd_rows: drv.alloc_zeros::<f32>(1)?,
            din_rows: drv.alloc_zeros::<f32>(1)?,
        })
    };
    let make_fi8 = || -> Result<FwdI8Bufs<'a>, String> {
        Ok(FwdI8Bufs {
            up_w8: drv.alloc_zeros::<i8>(1)?,
            down_w8: drv.alloc_zeros::<i8>(1)?,
            hq8: drv.alloc_zeros::<i8>(r_routes * inter)?,
            contrib: drv.alloc_zeros::<i32>(r_routes * d)?,
            bad: drv.alloc_zeros::<i32>(1)?,
        })
    };

    let hopf_gpu = if let (Some(ref h2u), Some(ref h2d)) = (&loaded.ham2_up, &loaded.ham2_down) {
        let mut h_tbl = Hopf2IHamTables::build(drv, 2, 0)?;
        let mut h_blks = Vec::with_capacity(nb);
        let mut d_bad = drv.alloc_zeros::<i32>(1)?;
        let mut d_qsh = drv.alloc_zeros::<f32>(1)?;
        for bi in 0..nb {
            let mut hb = Hopf2IHamBlock::alloc(drv, ne, inter, d, 2, false, true)?;
            let (ui, uq, ug) = flatten_ham2_planes(&h2u[bi]);
            drv.htod_copy_into(&ui, &mut hb.up_idx)?;
            drv.htod_copy_into(&uq, &mut hb.up_q)?;
            drv.htod_copy_into(&ug, &mut hb.up_g)?;
            unsafe {
                launch_hopf2i_ham_resume_expand(
                    drv, &pk, &mut h_tbl, &mut hb.up_idx, &mut hb.up_q, &mut hb.up_g,
                    &mut d_qsh, &mut gpu_blocks[bi].up_deq, &mut hb.up_w8_a, &mut hb.up_w8_b,
                    &mut d_bad, ne * inter, d,
                )?;
            }
            let (di, dq, dg) = flatten_ham2_planes(&h2d[bi]);
            drv.htod_copy_into(&di, &mut hb.down_idx)?;
            drv.htod_copy_into(&dq, &mut hb.down_q)?;
            drv.htod_copy_into(&dg, &mut hb.down_g)?;
            unsafe {
                launch_hopf2i_ham_resume_expand(
                    drv, &pk, &mut h_tbl, &mut hb.down_idx, &mut hb.down_q, &mut hb.down_g,
                    &mut d_qsh, &mut gpu_blocks[bi].down_deq, &mut hb.down_w8_a, &mut hb.down_w8_b,
                    &mut d_bad, ne * d, inter,
                )?;
            }
            h_blks.push(hb);
        }
        drv.synchronize()?;
        if drv.dtoh_copy(&d_bad)?[0] != 0 {
            return Err("V10 serving load: Ham2 non-canonical plane expansion".into());
        }
        Some((h_tbl, h_blks, make_b1()?, make_fi8()?))
    } else {
        None
    };

    let s3c_gpu = if let (Some(ref cb4), Some(ref t4u), Some(ref t4d)) =
        (&loaded.tile4_codebooks, &loaded.tile4_up, &loaded.tile4_down)
    {
        let mut ua4_tbl = UorAddr4Tables::build(drv, cb4.k_tiles as usize)?;
        let mut u4_blks = Vec::with_capacity(nb);
        let mut d_bad = drv.alloc_zeros::<i32>(1)?;
        for bi in 0..nb {
            let mut ub4 = UorAddr4Block::alloc(drv, ne, inter, d, ua4_tbl.k_tiles, true)?;
            let (uf, ui8, uc, uinv) = tile4_cb_aux_tables(&cb4.up_cb_i8[bi]);
            drv.htod_copy_into(&uf, &mut ub4.up_cb_f32)?;
            drv.htod_copy_into(&ui8, &mut ub4.up_cb_i8)?;
            drv.htod_copy_into(&uc, &mut ub4.up_cb_col_i32)?;
            drv.htod_copy_into(&uinv, &mut ub4.up_cb_inv_norm)?;
            let (df, di8, dc, dinv) = tile4_cb_aux_tables(&cb4.down_cb_i8[bi]);
            drv.htod_copy_into(&df, &mut ub4.down_cb_f32)?;
            drv.htod_copy_into(&di8, &mut ub4.down_cb_i8)?;
            drv.htod_copy_into(&dc, &mut ub4.down_cb_col_i32)?;
            drv.htod_copy_into(&dinv, &mut ub4.down_cb_inv_norm)?;
            let (ups, ugp) = pack_slots_from_tile4_mats(&t4u[bi]);
            drv.htod_copy_into(&ups, &mut ub4.up_packed_slots)?;
            drv.htod_copy_into(&ugp, &mut ub4.up_g)?;
            let (dps, dgp) = pack_slots_from_tile4_mats(&t4d[bi]);
            drv.htod_copy_into(&dps, &mut ub4.down_packed_slots)?;
            drv.htod_copy_into(&dgp, &mut ub4.down_g)?;
            unsafe {
                launch_uor_addr4_resume_expand(
                    drv, &pk, &mut ua4_tbl, &mut ub4.up_packed_slots, &mut ub4.up_g,
                    &mut ub4.up_cb_i8, &mut gpu_blocks[bi].up_deq, &mut ub4.up_w8,
                    None, None, &mut d_bad, ne * inter, d,
                )?;
                launch_uor_addr4_resume_expand(
                    drv, &pk, &mut ua4_tbl, &mut ub4.down_packed_slots, &mut ub4.down_g,
                    &mut ub4.down_cb_i8, &mut gpu_blocks[bi].down_deq, &mut ub4.down_w8,
                    None, None, &mut d_bad, ne * d, inter,
                )?;
            }
            u4_blks.push(ub4);
        }
        drv.synchronize()?;
        if drv.dtoh_copy(&d_bad)?[0] != 0 {
            return Err("V10 serving load: Tile4 non-canonical plane expansion".into());
        }
        let moe_opt = if let Some(ref m2) = loaded.base.moe_2i2i {
            let m_tbl = MoE2I2ITables::build(drv)?;
            let mut q12_blks = Vec::with_capacity(nb);
            for bp in &m2.blocks {
                q12_blks.push(MoE2I2IBlockQ12Gpu {
                    w_r1_q12: drv.htod_copy(&bp.w_r1_q12)?,
                    w_r2_q12: drv.htod_copy(&bp.w_r2_q12)?,
                    b1_q12: drv.htod_copy(&bp.b1_q12)?,
                    b2_q12: drv.htod_copy(&bp.b2_q12)?,
                });
            }
            let ms = MoE2I2IScratch::alloc(drv, n_tok, s_inter)?;
            Some((m_tbl, q12_blks, ms, (m2.c_base_q15 as i32, m2.c_delta_q15 as i32)))
        } else {
            None
        };
        Some((ua4_tbl, u4_blks, moe_opt, make_b1()?, make_fi8()?))
    } else {
        None
    };

    Ok((
        kernels, cfg, s_inter, ro_dim, shm, pk, d_embed_q8, gpu_blocks,
        d_ro_pos, d_ro_neg, d_ro_scale, d_voc_pos, d_voc_neg, d_voc_scale, d_voc_bias,
        s3p_gpu, hopf_gpu, s3c_gpu, s3b_gpu,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_v10_backbone_forward<'a>(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    pk: &P13Kernels,
    cfg: TierConfig,
    s_inter: usize,
    ro_dim: usize,
    b_size: usize,
    seq_len: usize,
    d_toks: &mut DeviceBuf<'_, u16>,
    d_carriers: &mut DeviceBuf<'a, i32>,
    d_q_proj: &mut DeviceBuf<'_, i32>,
    d_k_proj: &mut DeviceBuf<'_, i32>,
    d_final_act_pos: &mut DeviceBuf<'_, u64>,
    d_final_act_neg: &mut DeviceBuf<'_, u64>,
    d_ro_vec: &mut DeviceBuf<'_, i32>,
    d_ro_act_pos: &mut DeviceBuf<'_, u64>,
    d_ro_act_neg: &mut DeviceBuf<'_, u64>,
    d_embed_q8: &mut DeviceBuf<'_, i16>,
    gpu_blocks: &mut [GpuBlock<'_>],
    d_ro_pos: &mut DeviceBuf<'_, u64>,
    d_ro_neg: &mut DeviceBuf<'_, u64>,
    d_ro_scale: &mut DeviceBuf<'_, i16>,
    d_s3b_lower: &mut DeviceBuf<'_, i32>,
    d_s3b_up: &mut DeviceBuf<'a, i32>,
    s3b_gpu: &mut Option<(Stage3BParams, DeviceBuf<'a, i16>, Option<Stage3BCl06Gpu<'a>>)>,
    s3p_gpu: &mut Option<(S3NativeTables<'a>, Vec<S3NativeBlock<'a>>)>,
    hopf_gpu: &mut Option<(Hopf2IHamTables<'a>, Vec<Hopf2IHamBlock<'a>>, B1Bufs<'a>, FwdI8Bufs<'a>)>,
    s3c_gpu: &mut Option<(UorAddr4Tables<'a>, Vec<UorAddr4Block<'a>>, Option<(MoE2I2ITables<'a>, Vec<MoE2I2IBlockQ12Gpu<'a>>, MoE2I2IScratch<'a>, (i32, i32))>, B1Bufs<'a>, FwdI8Bufs<'a>)>,
    d_moe_pi1: &mut DeviceBuf<'_, u32>,
    d_moe_pi2: &mut DeviceBuf<'_, u32>,
    d_moe_wq: &mut DeviceBuf<'_, i32>,
    d_moe_e240: &mut DeviceBuf<'_, u32>,
    d_moe_wq240: &mut DeviceBuf<'_, i32>,
    d_moe_hid: &mut DeviceBuf<'_, i32>,
    d_moe_hq8: &mut DeviceBuf<'_, i8>,
    d_moe_sh_hid: &mut DeviceBuf<'_, i32>,
    mut d_ro_act_i8_opt: Option<&mut DeviceBuf<'_, i8>>,
) -> Result<(), String> {
    let n_tok = b_size * seq_len;
    let d = cfg.d_model;
    let null_ptr: CUdeviceptr = 0;
    let mut n_i32 = n_tok as i32;
    let mut b_i32 = b_size as i32;
    let mut t_i32 = seq_len as i32;
    let mut d_i32 = d as i32;
    let mut nh_i32 = cfg.num_heads as i32;
    let mut qk_i32 = (cfg.num_heads * k.shm) as i32;
    let mut ne_i32 = cfg.num_experts as i32;
    let mut sinter_i32 = s_inter as i32;
    let mut inter_i32 = cfg.expert_inter as i32;
    let mut ro_i32 = ro_dim as i32;
    let mut vocab_i32 = cfg.vocab_size as i32;
    let mut ov_yes = 1i32;
    let mut ov_no = 0i32;
    let need_act_i8 = hopf_gpu.is_some() || s3c_gpu.is_some();

    let mut emb_params = [
        d_toks.as_param(), d_embed_q8.as_param(), d_carriers.as_param(),
        arg_ptr(&mut n_i32), arg_ptr(&mut d_i32), arg_ptr(&mut vocab_i32),
    ];
    unsafe {
        drv.launch(k.embed_fwd, (n_tok as u32, 1, 1), (d.min(256) as u32, 1, 1), 0, &mut emb_params)?;
    }

    for (fbi, gb) in gpu_blocks.iter_mut().enumerate() {
        let mut t_blk = seq_len;
        let mut use_s3b_up = false;
        if let Some((ref sb, _, ref mut cl06_opt)) = s3b_gpu {
            if fbi == sb.n_low {
                let mut st_i = sb.stride as i32;
                let mut pool_params = [
                    d_carriers.as_param(), d_s3b_lower.as_param(), d_s3b_up.as_param(),
                    arg_ptr(&mut b_i32), arg_ptr(&mut t_i32), arg_ptr(&mut st_i), arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(k.s3b_chunk_pool_fwd, ((b_size * (seq_len / sb.stride)) as u32, 1, 1), (256, 1, 1), 0, &mut pool_params)?;
                    if let Some(cl06) = cl06_opt.as_mut() {
                        cl06.launch_select_apply_fwd(drv, k, d_s3b_up, b_size * (seq_len / sb.stride), d)?;
                    }
                }
            }
            if fbi >= sb.n_low && fbi < sb.n_low + sb.n_up {
                t_blk = seq_len / sb.stride;
                use_s3b_up = true;
            }
        }
        let n_blk = b_size * t_blk;
        let mut n_blk_i32 = n_blk as i32;
        let mut t_blk_i32 = t_blk as i32;
        let cur_car: &mut DeviceBuf<'a, i32> = if use_s3b_up { d_s3b_up } else { d_carriers };

        let mut pre_pack = [
            cur_car.as_param(), gb.saved_pre_act_pos.as_param(), gb.saved_pre_act_neg.as_param(),
            null_param(&null_ptr), gb.saved_normed.as_param(), arg_ptr(&mut ov_no),
            arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(k.pack_rms_int4, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut pre_pack)?;
        }

        let mut qk_p = [
            gb.saved_pre_act_pos.as_param(), gb.saved_pre_act_neg.as_param(),
            gb.wq_pos.as_param(), gb.wq_neg.as_param(), gb.wq_scale.as_param(),
            gb.wk_pos.as_param(), gb.wk_neg.as_param(), gb.wk_scale.as_param(),
            d_q_proj.as_param(), d_k_proj.as_param(),
            arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut qk_i32),
        ];
        unsafe {
            drv.launch(k.qk_proj_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut qk_p)?;
        }

        let mut v_p = [
            gb.saved_pre_act_pos.as_param(), gb.saved_pre_act_neg.as_param(),
            gb.wv_pos.as_param(), gb.wv_neg.as_param(), gb.wv_scale.as_param(),
            gb.saved_v_proj.as_param(), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(k.ro_proj_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut v_p)?;
        }

        let mut hopf_p = [
            gb.saved_normed.as_param(), cur_car.as_param(), d_q_proj.as_param(), d_k_proj.as_param(),
            gb.saved_v_proj.as_param(), gb.w_conv.as_param(), gb.w_rotor.as_param(),
            gb.w_sh_k.as_param(), gb.w_sh_q.as_param(), gb.w_sh_out.as_param(),
            null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
            arg_ptr(&mut b_i32), arg_ptr(&mut t_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut nh_i32),
        ];
        unsafe {
            launch_mixer_fwd(drv, k, &mut hopf_p, null_param(&null_ptr), b_size, d, cfg.num_heads)?;
        }

        if let Some((ref mut tbl, ref mut s3_blks)) = s3p_gpu {
            let blk_car_ptr = cur_car.as_param();
            unsafe {
                launch_s3_primary_serving_fwd(
                    drv, pk, tbl, &mut s3_blks[fbi],
                    gb.saved_normed.as_param(), d_q_proj.as_param(), gb.saved_v_proj.as_param(), blk_car_ptr,
                    b_size, t_blk, d, qk_i32 as usize, cfg.num_heads, 1024,
                )?;
            }
        }

        let mut pack_p = [
            cur_car.as_param(), gb.saved_act_pos.as_param(), gb.saved_act_neg.as_param(),
            if need_act_i8 { gb.saved_act_i8.as_param() } else { null_param(&null_ptr) },
            null_param(&null_ptr), arg_ptr(&mut ov_yes), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(k.pack_rms_int4, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut pack_p)?;
        }

        let is_moe = s3c_gpu.as_ref().is_some_and(|s| s.2.is_some());
        if !is_moe {
            let mut r_p = [
                gb.saved_act_pos.as_param(), gb.saved_act_neg.as_param(),
                gb.wgate_pos.as_param(), gb.wgate_neg.as_param(), gb.wgate_scale.as_param(),
                gb.router_bias.as_param(), gb.expert_ids.as_param(), gb.expert_w_q15.as_param(),
                null_param(&null_ptr), arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut ne_i32),
            ];
            unsafe {
                drv.launch(k.h4_router_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut r_p)?;
            }
        }

        let exp_p = [
            gb.saved_act_pos.as_param(), gb.saved_act_neg.as_param(),
            gb.expert_ids.as_param(), gb.expert_w_q15.as_param(),
            gb.shared_up_pos.as_param(), gb.shared_up_neg.as_param(), gb.shared_up_scale.as_param(),
            gb.shared_dn_pos.as_param(), gb.shared_dn_neg.as_param(), gb.shared_dn_scale.as_param(),
            gb.up_pos.as_param(), gb.up_neg.as_param(), gb.up_scale.as_param(),
            gb.down_pos.as_param(), gb.down_neg.as_param(), gb.down_scale.as_param(),
            cur_car.as_param(), null_param(&null_ptr), null_param(&null_ptr),
            arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut sinter_i32), arg_ptr(&mut inter_i32),
        ];
        if let Some((_, ref mut u4_blks, ref mut moe_opt, ref mut bb, ref mut fi8)) = s3c_gpu {
            if let Some((ref mut m_tbl, ref mut q12_blks, ref mut ms, (cb_q15, cd_q15))) = moe_opt {
                let q12_b = &mut q12_blks[fbi];
                let mut m_ro_i = d as i32;
                let mut rp = [
                    gb.saved_act_i8.as_param(),
                    q12_b.w_r1_q12.as_param(), q12_b.w_r2_q12.as_param(),
                    q12_b.b1_q12.as_param(), q12_b.b2_q12.as_param(),
                    d_moe_pi1.as_param(), d_moe_pi2.as_param(), d_moe_wq.as_param(),
                    d_moe_e240.as_param(), d_moe_wq240.as_param(),
                    arg_ptr(&mut n_blk_i32), arg_ptr(&mut m_ro_i),
                ];
                let grid_e: u32 = if *cd_q15 == 0 { 120 } else { 240 };
                let u4 = &mut u4_blks[fbi];
                let mut minter_i = MOE_2I2I_MICRO_INTER as i32;
                let mut d_u = d as i32;
                let n_slots = n_blk * MOE_2I2I_ACTIVE_K;
                let mut ns_i = n_slots as i32;
                let (mut cbq_i, mut cdq_i) = (*cb_q15, *cd_q15);
                let cur_car_ptr = cur_car.as_param();
                unsafe {
                    drv.launch(pk.moe_2i2i_route_q12, (n_blk.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &mut rp)?;
                    launch_route_buckets_r(drv, k, d_moe_e240.as_param(), bb, 12 * n_blk, 240)?;
                    let mut pu = [
                        gb.saved_act_i8.as_param(), u4.up_w8.as_param(), u4.up_g.as_param(),
                        bb.perm.as_param(), bb.starts.as_param(), ms.u_raw_i64.as_param(),
                        arg_ptr(&mut minter_i), arg_ptr(&mut d_u),
                    ];
                    drv.launch(pk.moe_2i2i_uor_addr4_up_raw, (grid_e, 1, 1), (128, 1, 1), 0, &mut pu)?;
                    let mut prot = [
                        ms.u_raw_i64.as_param(), d_moe_pi2.as_param(), m_tbl.quats_q15.as_param(),
                        d_moe_hid.as_param(), d_moe_hq8.as_param(),
                        arg_ptr(&mut ns_i), arg_ptr(&mut cbq_i), arg_ptr(&mut cdq_i),
                    ];
                    drv.launch(pk.moe_2i2i_rot_up, (n_slots.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut prot)?;
                    let mut pd = [
                        d_moe_hq8.as_param(), u4.down_w8.as_param(), u4.down_g.as_param(),
                        bb.perm.as_param(), bb.starts.as_param(), d_moe_wq240.as_param(),
                        fi8.contrib.as_param(), arg_ptr(&mut d_u), arg_ptr(&mut minter_i),
                    ];
                    drv.launch(pk.uor_addr4_fwd_i8_down, (grid_e, (d / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
                    let mut pc = [
                        gb.saved_act_pos.as_param(), gb.saved_act_neg.as_param(),
                        gb.shared_up_pos.as_param(), gb.shared_up_neg.as_param(), gb.shared_up_scale.as_param(),
                        gb.shared_dn_pos.as_param(), gb.shared_dn_neg.as_param(), gb.shared_dn_scale.as_param(),
                        fi8.contrib.as_param(), cur_car_ptr, d_moe_sh_hid.as_param(),
                        arg_ptr(&mut n_blk_i32), arg_ptr(&mut d_i32), arg_ptr(&mut sinter_i32),
                        arg_ptr(&mut cbq_i), arg_ptr(&mut cdq_i),
                    ];
                    drv.launch(pk.moe_2i2i_combine_fwd, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut pc)?;
                }
            } else {
                let mut p2 = exp_p.to_vec();
                p2.push(gb.up_deq.as_param());
                p2.push(gb.down_deq.as_param());
                unsafe {
                    launch_uor_addr4_fwd_i8(
                        drv, k, pk, &p2, gb.saved_act_i8.as_param(), &mut u4_blks[fbi],
                        bb, fi8, n_blk, d, cfg.expert_inter, cfg.num_experts,
                    )?;
                }
            }
        } else if let Some((_, ref mut h_blks, ref mut bb, ref mut fi8)) = hopf_gpu {
            let mut p2 = exp_p.to_vec();
            p2.push(gb.up_deq.as_param());
            p2.push(gb.down_deq.as_param());
            unsafe {
                launch_hopf2i_ham_fwd_i8(
                    drv, k, pk, &p2, gb.saved_act_i8.as_param(), &mut h_blks[fbi],
                    bb, fi8, n_blk, d, cfg.expert_inter, cfg.num_experts,
                )?;
            }
        } else {
            let mut p2 = exp_p.to_vec();
            p2.push(gb.up_deq.as_param());
            p2.push(gb.down_deq.as_param());
            unsafe {
                drv.launch(k.experts_fwd_e8v10, (n_blk as u32, 1, 1), (256, 1, 1), 0, &mut p2)?;
            }
        }

        if let Some((ref sb, ref mut d_w_up_inj, ref mut cl06_opt)) = s3b_gpu {
            if fbi + 1 == sb.n_low + sb.n_up {
                if let Some(cl06) = cl06_opt.as_mut() {
                    unsafe {
                        cl06.launch_apply_inv(drv, k, d_s3b_up, b_size * (seq_len / sb.stride), d)?;
                    }
                }
                let mut st_i = sb.stride as i32;
                let mut inj_p = [
                    d_s3b_lower.as_param(), d_s3b_up.as_param(), d_w_up_inj.as_param(), d_carriers.as_param(),
                    arg_ptr(&mut b_i32), arg_ptr(&mut t_i32), arg_ptr(&mut st_i), arg_ptr(&mut d_i32),
                ];
                unsafe {
                    drv.launch(k.s3b_chunk_inject_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut inj_p)?;
                }
            }
        }
    }

    if d_ro_scale.len == 0 {
        let mut fpack = [
            d_carriers.as_param(), d_ro_act_pos.as_param(), d_ro_act_neg.as_param(),
            match d_ro_act_i8_opt {
                Some(ref mut buf) => buf.as_param(),
                None => null_param(&null_ptr),
            },
            null_param(&null_ptr), arg_ptr(&mut ov_no),
            arg_ptr(&mut n_i32), arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(k.pack_rms_int4, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut fpack)?;
        }
    } else {
        let mut fpack = [
            d_carriers.as_param(), d_final_act_pos.as_param(), d_final_act_neg.as_param(),
            null_param(&null_ptr), null_param(&null_ptr), arg_ptr(&mut ov_no),
            arg_ptr(&mut n_i32), arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(k.pack_rms_int4, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut fpack)?;
        }
        let mut rop = [
            d_final_act_pos.as_param(), d_final_act_neg.as_param(),
            d_ro_pos.as_param(), d_ro_neg.as_param(), d_ro_scale.as_param(),
            d_ro_vec.as_param(), arg_ptr(&mut n_i32), arg_ptr(&mut d_i32), arg_ptr(&mut ro_i32),
        ];
        unsafe {
            drv.launch(k.ro_proj_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rop)?;
        }
        let mut rpack = [
            d_ro_vec.as_param(), d_ro_act_pos.as_param(), d_ro_act_neg.as_param(),
            match d_ro_act_i8_opt {
                Some(ref mut buf) => buf.as_param(),
                None => null_param(&null_ptr),
            },
            null_param(&null_ptr), arg_ptr(&mut ov_no),
            arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32),
        ];
        unsafe {
            drv.launch(k.pack_rms_int4, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rpack)?;
        }
    }
    Ok(())
}

fn resolve_uort_paths(data_path: &str, mask_path: Option<&str>) -> (String, Option<String>) {
    let p = Path::new(data_path);
    if p.is_dir() {
        let tok = p.join("train.tokens.u16");
        let msk = p.join("train.mask.u8");
        let m_opt = mask_path.map(|s| s.to_string()).or_else(|| if msk.exists() { Some(msk.to_string_lossy().into_owned()) } else { None });
        return (tok.to_string_lossy().into_owned(), m_opt);
    }
    let m_opt = mask_path.map(|s| s.to_string()).or_else(|| {
        if let Some(parent) = p.parent() {
            let msk = parent.join("train.mask.u8");
            if msk.exists() && p.file_name().is_some_and(|n| n == "train.tokens.u16") {
                return Some(msk.to_string_lossy().into_owned());
            }
        }
        None
    });
    (data_path.to_string(), m_opt)
}

/// `--export-uord`: streams teacher forward pass over `train_tokens` (exact lockstep `fill_batch_from_slice`)
/// and writes SHA-256 verified `UORD v1` shards + `manifest.uord.json`.
pub fn run_export_uord(
    model_path: &str,
    data_path: &str,
    mask_path: Option<&str>,
    out_dir: &str,
    total_tokens: usize,
    top_k: usize,
    tokens_per_shard: usize,
    batch: usize,
    seq_len: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if !(1..=64).contains(&top_k) {
        return Err(format!("--top-k for --export-uord must be in 1..=64 (got {top_k})").into());
    }
    let loaded = UorlV10Model::load_file(model_path)?;
    let (tok_p, msk_p) = resolve_uort_paths(data_path, mask_path);
    let ds = UortDataset::load(&tok_p, msk_p.as_deref(), None)?;
    let val_len = 2_000_000usize.min(ds.tokens.len() / 10);
    let train_len = ds.tokens.len().saturating_sub(val_len);
    let train_tokens = &ds.tokens[..train_len];
    let train_mask = &ds.mask[..train_len];
    let n_tok = batch * seq_len;
    let drv = CudaDriver::new(0)?;
    let (
        k, cfg, s_inter, ro_dim, shm, pk, mut d_embed_q8, mut gpu_blocks,
        mut d_ro_pos, mut d_ro_neg, mut d_ro_scale, mut d_voc_pos, mut d_voc_neg, mut d_voc_scale, mut d_voc_bias,
        mut s3p_gpu, mut hopf_gpu, mut s3c_gpu, mut s3b_gpu,
    ) = build_v10_forward_kernels(&drv, &loaded, n_tok)?;

    let d = cfg.d_model;
    let wpr_d = d / 64;
    let wpr_ro = ro_dim / 64;
    let qk_dim = cfg.num_heads * shm;
    let has_moe = loaded.base.moe_2i2i.is_some();
    let moe_slots = n_tok * MOE_2I2I_ACTIVE_K;
    let mut d_toks = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_carriers = drv.alloc_zeros::<i32>(n_tok * d)?;
    let mut d_q_proj = drv.alloc_zeros::<i32>(n_tok * qk_dim)?;
    let mut d_k_proj = drv.alloc_zeros::<i32>(n_tok * qk_dim)?;
    let mut d_final_act_pos = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?;
    let mut d_final_act_neg = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?;
    let mut d_ro_vec = drv.alloc_zeros::<i32>(n_tok * ro_dim)?;
    let mut d_ro_act_pos = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_ro)?;
    let mut d_ro_act_neg = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_ro)?;
    let s3b_up_n = s3b_gpu.as_ref().map_or(1, |(s, _, _)| (n_tok / s.stride).max(1));
    let mut d_s3b_lower = drv.alloc_zeros::<i32>(if s3b_gpu.is_some() { n_tok * d } else { 1 })?;
    let mut d_s3b_up = drv.alloc_zeros::<i32>(if s3b_gpu.is_some() { s3b_up_n * d } else { 1 })?;
    let mut d_moe_pi1 = drv.alloc_zeros::<u32>(if has_moe { moe_slots } else { 1 })?;
    let mut d_moe_pi2 = drv.alloc_zeros::<u32>(if has_moe { moe_slots } else { 1 })?;
    let mut d_moe_wq = drv.alloc_zeros::<i32>(if has_moe { moe_slots } else { 1 })?;
    let mut d_moe_e240 = drv.alloc_zeros::<u32>(if has_moe { moe_slots * 2 } else { 1 })?;
    let mut d_moe_wq240 = drv.alloc_zeros::<i32>(if has_moe { moe_slots * 2 } else { 1 })?;
    let mut d_moe_hid = drv.alloc_zeros::<i32>(if has_moe { moe_slots * MOE_2I2I_MICRO_INTER } else { 1 })?;
    let mut d_moe_hq8 = drv.alloc_zeros::<i8>(if has_moe { moe_slots * 2 * MOE_2I2I_MICRO_INTER } else { 1 })?;
    let mut d_moe_sh_hid = drv.alloc_zeros::<i32>(if has_moe { n_tok * s_inter } else { 1 })?;

    let mut d_scratch_lg = drv.alloc_zeros::<i32>(if cfg.vocab_size > 4096 { n_tok * cfg.vocab_size } else { 1 })?;
    let mut d_cand_ids = drv.alloc_zeros::<u32>(n_tok * top_k)?;
    let mut d_cand_q88 = drv.alloc_zeros::<i16>(n_tok * top_k)?;

    let out_path = Path::new(out_dir);
    std::fs::create_dir_all(out_path)?;
    let mut h_in = vec![0u16; n_tok];
    let mut h_tgt = vec![0u16; n_tok];
    let mut h_msk = vec![0u8; n_tok];
    let mut h_spk = vec![0u8; n_tok];
    let cursor_mod = train_tokens.len().saturating_sub(seq_len + 2).max(1);
    let mut cursor = 0usize;
    let mut exported_tokens = 0usize;
    let mut shard_recs: Vec<UordTokenRecord> = Vec::with_capacity(tokens_per_shard);
    let mut shard_entries: Vec<UordShardEntry> = Vec::new();
    let mut shard_start_off = 0u64;
    let mut total_bytes = 0u64;
    let mut n_i32 = n_tok as i32;
    let mut ro_i32 = ro_dim as i32;
    let mut vocab_i32 = cfg.vocab_size as i32;
    let mut k_i32 = top_k as i32;
    let t0 = Instant::now();

    let flush_shard = |recs: &mut Vec<UordTokenRecord>,
                       entries: &mut Vec<UordShardEntry>,
                       start_off: &mut u64,
                       tot_bytes: &mut u64|
     -> Result<(), Box<dyn std::error::Error>> {
        if recs.is_empty() {
            return Ok(());
        }
        let idx = entries.len();
        let filename = format!("shard-{idx:06}.uord");
        let pkt = UordPacket {
            vocab_size: cfg.vocab_size as u32,
            top_k: top_k as u32,
            flags: 0,
            tokens: std::mem::take(recs),
        };
        let encoded = encode_uord_packet(&pkt)?;
        let sha = sha256_hex(&encoded);
        let sh_path = out_path.join(&filename);
        std::fs::write(&sh_path, &encoded)?;
        let num_tok = pkt.tokens.len() as u64;
        let byte_len = encoded.len() as u64;
        let end_off = *start_off + num_tok;
        entries.push(UordShardEntry {
            index: idx,
            filename,
            num_tokens: num_tok,
            byte_length: byte_len,
            token_offset_start: *start_off,
            token_offset_end: end_off,
            sha256: sha.clone(),
            uor_addr: format!("uor://sha256/{sha}"),
        });
        *start_off = end_off;
        *tot_bytes += byte_len;
        Ok(())
    };

    while exported_tokens < total_tokens {
        fill_batch_from_slice(train_tokens, train_mask, cursor, batch, seq_len, &mut h_in, &mut h_tgt, &mut h_msk, &mut h_spk);
        cursor = (cursor + n_tok) % cursor_mod;
        drv.htod_copy_into(&h_in, &mut d_toks)?;
        run_v10_backbone_forward(
            &drv, &k, &pk, cfg, s_inter, ro_dim, batch, seq_len,
            &mut d_toks, &mut d_carriers, &mut d_q_proj, &mut d_k_proj,
            &mut d_final_act_pos, &mut d_final_act_neg, &mut d_ro_vec,
            &mut d_ro_act_pos, &mut d_ro_act_neg, &mut d_embed_q8, &mut gpu_blocks,
            &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_s3b_lower, &mut d_s3b_up,
            &mut s3b_gpu, &mut s3p_gpu, &mut hopf_gpu, &mut s3c_gpu,
            &mut d_moe_pi1, &mut d_moe_pi2, &mut d_moe_wq, &mut d_moe_e240,
            &mut d_moe_wq240, &mut d_moe_hid, &mut d_moe_hq8, &mut d_moe_sh_hid,
            None,
        )?;
        let mut tp = [
            d_ro_act_pos.as_param(), d_ro_act_neg.as_param(),
            d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
            if cfg.vocab_size > 4096 { d_scratch_lg.as_param() } else { d_scratch_lg.as_param() },
            d_cand_ids.as_param(), d_cand_q88.as_param(),
            arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32), arg_ptr(&mut k_i32),
        ];
        unsafe {
            drv.launch(pk.teacher_logprob_topk, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut tp)?;
        }
        drv.synchronize()?;
        let ids_h = drv.dtoh_copy(&d_cand_ids)?;
        let q88_h = drv.dtoh_copy(&d_cand_q88)?;
        let take = (total_tokens - exported_tokens).min(n_tok);
        for i in 0..take {
            let mut cands = Vec::with_capacity(top_k);
            for j in 0..top_k {
                cands.push(UordCandidate {
                    id: ids_h[i * top_k + j],
                    q88_logprob: q88_h[i * top_k + j],
                });
            }
            shard_recs.push(UordTokenRecord {
                token_id: h_in[i] as u32,
                candidates: cands,
            });
            if shard_recs.len() >= tokens_per_shard {
                flush_shard(&mut shard_recs, &mut shard_entries, &mut shard_start_off, &mut total_bytes)?;
            }
        }
        exported_tokens += take;
        if exported_tokens % (n_tok * 100) == 0 || exported_tokens == total_tokens {
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            println!(
                "[EXPORT-UORD] {}/{} tokens ({:.1}%) | {:.0} tok/s | shards={}",
                exported_tokens, total_tokens, 100.0 * exported_tokens as f64 / total_tokens as f64,
                exported_tokens as f64 / dt, shard_entries.len()
            );
        }
    }
    flush_shard(&mut shard_recs, &mut shard_entries, &mut shard_start_off, &mut total_bytes)?;

    let man = UordShardManifest {
        schema_version: 1,
        format: "UORD-v1-shards".to_string(),
        vocab_size: cfg.vocab_size as u32,
        top_k: top_k as u32,
        flags: 0,
        tokens_per_shard: tokens_per_shard as u32,
        total_tokens: exported_tokens as u64,
        total_bytes,
        shard_count: shard_entries.len(),
        shards: shard_entries,
        manifest_sha256: String::new(),
        manifest_uor_addr: String::new(),
    };
    let man_path = out_path.join("manifest.uord.json");
    let man_sha = write_uord_manifest(&man, &man_path)?;
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    println!(
        "[EXPORT-UORD DONE] model={} | tokens={} top_k={} shards={} bytes={:.2} MiB ({}) | {:.1}s ({:.0} tok/s) | manifest={} sha256={}",
        model_path, exported_tokens, top_k, man.shard_count, (total_bytes as f64) / 1048576.0,
        total_bytes, dt, exported_tokens as f64 / dt, man_path.display(), man_sha
    );
    Ok(())
}

/// Evaluates `256`-cell CSR argmax recall vs full-vocab exact readout AND measures GPU readout latency speedup
/// on held-out `clean_direct` (or dataset) validation tokens.
pub fn run_eval_csr_recall(
    model_path: &str,
    data_path: &str,
    mask_path: Option<&str>,
    topk_list: &[usize],
    eval_batches: usize,
    batch: usize,
    seq_len: usize,
    train_csr_centroids: bool,
    v10_out: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut loaded = UorlV10Model::load_file(model_path)?;
    let (ds, val_len) = if let Some(v_str) = data_path.strip_prefix("synth:") {
        let v: usize = v_str.parse().map_err(|_| format!("invalid synth vocab '{v_str}'"))?;
        let n_tot = (batch * seq_len * 4).max(32_768);
        let ds = build_synthetic_smoke_dataset(v, n_tot);
        let vl = (ds.tokens.len() / 5).max(batch * seq_len + 4).min(ds.tokens.len() / 2);
        (ds, vl)
    } else {
        let (tok_p, msk_p) = resolve_uort_paths(data_path, mask_path);
        let ds = UortDataset::load(&tok_p, msk_p.as_deref(), None)?;
        let vl = 2_000_000usize.min(ds.tokens.len() / 10);
        (ds, vl)
    };
    let train_len = ds.tokens.len().saturating_sub(val_len);
    let train_tokens = &ds.tokens[..train_len];
    let train_mask = &ds.mask[..train_len];
    let val_tokens = &ds.tokens[train_len..];
    let val_mask = &ds.mask[train_len..];
    let n_tok = batch * seq_len;
    let drv = CudaDriver::new(0)?;
    let (
        k, cfg, s_inter, ro_dim, shm, pk, mut d_embed_q8, mut gpu_blocks,
        mut d_ro_pos, mut d_ro_neg, mut d_ro_scale, mut d_voc_pos, mut d_voc_neg, mut d_voc_scale, mut d_voc_bias,
        mut s3p_gpu, mut hopf_gpu, mut s3c_gpu, mut s3b_gpu,
    ) = build_v10_forward_kernels(&drv, &loaded, n_tok)?;

    let d = cfg.d_model;
    let wpr_d = d / 64;
    let wpr_ro = ro_dim / 64;
    let qk_dim = cfg.num_heads * shm;
    let has_moe = loaded.base.moe_2i2i.is_some();
    let moe_slots = n_tok * MOE_2I2I_ACTIVE_K;
    let mut d_toks = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_tgts = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_msk = drv.alloc_zeros::<u8>(n_tok)?;
    let mut d_carriers = drv.alloc_zeros::<i32>(n_tok * d)?;
    let mut d_q_proj = drv.alloc_zeros::<i32>(n_tok * qk_dim)?;
    let mut d_k_proj = drv.alloc_zeros::<i32>(n_tok * qk_dim)?;
    let mut d_final_act_pos = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?;
    let mut d_final_act_neg = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?;
    let mut d_ro_vec = drv.alloc_zeros::<i32>(n_tok * ro_dim)?;
    let mut d_ro_act_pos = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_ro)?;
    let mut d_ro_act_neg = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_ro)?;
    let mut d_ro_act_i8 = drv.alloc_zeros::<i8>(n_tok * ro_dim)?;
    let s3b_up_n = s3b_gpu.as_ref().map_or(1, |(s, _, _)| (n_tok / s.stride).max(1));
    let mut d_s3b_lower = drv.alloc_zeros::<i32>(if s3b_gpu.is_some() { n_tok * d } else { 1 })?;
    let mut d_s3b_up = drv.alloc_zeros::<i32>(if s3b_gpu.is_some() { s3b_up_n * d } else { 1 })?;
    let mut d_moe_pi1 = drv.alloc_zeros::<u32>(if has_moe { moe_slots } else { 1 })?;
    let mut d_moe_pi2 = drv.alloc_zeros::<u32>(if has_moe { moe_slots } else { 1 })?;
    let mut d_moe_wq = drv.alloc_zeros::<i32>(if has_moe { moe_slots } else { 1 })?;
    let mut d_moe_e240 = drv.alloc_zeros::<u32>(if has_moe { moe_slots * 2 } else { 1 })?;
    let mut d_moe_wq240 = drv.alloc_zeros::<i32>(if has_moe { moe_slots * 2 } else { 1 })?;
    let mut d_moe_hid = drv.alloc_zeros::<i32>(if has_moe { moe_slots * MOE_2I2I_MICRO_INTER } else { 1 })?;
    let mut d_moe_hq8 = drv.alloc_zeros::<i8>(if has_moe { moe_slots * 2 * MOE_2I2I_MICRO_INTER } else { 1 })?;
    let mut d_moe_sh_hid = drv.alloc_zeros::<i32>(if has_moe { n_tok * s_inter } else { 1 })?;

    let mut d_pred_full = drv.alloc_zeros::<u32>(n_tok)?;
    let mut d_pred_csr = drv.alloc_zeros::<u32>(n_tok)?;
    let mut d_acc = drv.alloc_zeros::<f32>(3)?;

    let mut h_in = vec![0u16; n_tok];
    let mut h_tgt = vec![0u16; n_tok];
    let mut h_msk = vec![0u8; n_tok];
    let mut h_spk = vec![0u8; n_tok];
    let mut n_i32 = n_tok as i32;
    let mut ro_i32 = ro_dim as i32;
    let mut vocab_i32 = cfg.vocab_size as i32;
    let null_ptr: CUdeviceptr = 0;

    let mut tr_samp_i8: Vec<i8> = Vec::new();
    let mut tr_samp_full: Vec<u32> = Vec::new();
    if train_csr_centroids {
        let tr_batches = 8usize;
        let per_batch_cap = (4096usize / tr_batches).max(1);
        let tr_stride = train_tokens.len().saturating_sub(seq_len + 2) / tr_batches.max(1);
        for tb in 0..tr_batches {
            fill_batch_from_slice(train_tokens, train_mask, tb * tr_stride, batch, seq_len, &mut h_in, &mut h_tgt, &mut h_msk, &mut h_spk);
            drv.htod_copy_into(&h_in, &mut d_toks)?;
            drv.htod_copy_into(&h_tgt, &mut d_tgts)?;
            drv.htod_copy_into(&h_msk, &mut d_msk)?;
            run_v10_backbone_forward(
                &drv, &k, &pk, cfg, s_inter, ro_dim, batch, seq_len,
                &mut d_toks, &mut d_carriers, &mut d_q_proj, &mut d_k_proj,
                &mut d_final_act_pos, &mut d_final_act_neg, &mut d_ro_vec,
                &mut d_ro_act_pos, &mut d_ro_act_neg, &mut d_embed_q8, &mut gpu_blocks,
                &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_s3b_lower, &mut d_s3b_up,
                &mut s3b_gpu, &mut s3p_gpu, &mut hopf_gpu, &mut s3c_gpu,
                &mut d_moe_pi1, &mut d_moe_pi2, &mut d_moe_wq, &mut d_moe_e240,
                &mut d_moe_wq240, &mut d_moe_hid, &mut d_moe_hq8, &mut d_moe_sh_hid,
                Some(&mut d_ro_act_i8),
            )?;
            if cfg.vocab_size > 4096 {
                let (mut k0, mut a0, mut t1) = (0i32, 0.0f32, 1.0f32);
                let mut rp = [
                    d_ro_act_pos.as_param(), d_ro_act_neg.as_param(), d_tgts.as_param(), d_msk.as_param(),
                    d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                    null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
                    d_pred_full.as_param(), null_param(&null_ptr), null_param(&null_ptr),
                    arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                    arg_ptr(&mut k0), arg_ptr(&mut a0), arg_ptr(&mut t1),
                ];
                unsafe { drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?; }
            } else {
                let mut rp = [
                    d_ro_act_pos.as_param(), d_ro_act_neg.as_param(), d_tgts.as_param(), d_msk.as_param(),
                    d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                    null_param(&null_ptr), null_param(&null_ptr), d_pred_full.as_param(),
                    null_param(&null_ptr), null_param(&null_ptr),
                    arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                ];
                unsafe { drv.launch(k.full_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?; }
            }
            drv.synchronize()?;
            let ro_h = drv.dtoh_copy(&d_ro_act_i8)?;
            let fp_h = drv.dtoh_copy(&d_pred_full)?;
            let mut taken = 0usize;
            let pick_step = (n_tok / per_batch_cap).max(1);
            for i in (0..n_tok).step_by(pick_step) {
                if h_msk[i] != 0 && taken < per_batch_cap && tr_samp_full.len() < 4096 {
                    tr_samp_i8.extend_from_slice(&ro_h[i * ro_dim..(i + 1) * ro_dim]);
                    tr_samp_full.push(fp_h[i]);
                    taken += 1;
                }
            }
            if taken < per_batch_cap {
                for i in 0..n_tok {
                    if h_msk[i] != 0 && taken < per_batch_cap && tr_samp_full.len() < 4096 {
                        tr_samp_i8.extend_from_slice(&ro_h[i * ro_dim..(i + 1) * ro_dim]);
                        tr_samp_full.push(fp_h[i]);
                        taken += 1;
                    }
                }
            }
        }
        println!(
            "[CSR-SUPERVISED] Collected {} disjoint training samples across {} batches (ro_act_i8 + full argmax) from {}",
            tr_samp_full.len(), tr_batches, data_path
        );
    }

    let mut csr_entries: Vec<(usize, CsrReadoutParams, CsrReadoutGpu<'_>)> = Vec::with_capacity(topk_list.len());
    for &tk in topk_list {
        let tb = Instant::now();
        let csr = build_csr_readout_from_vocab(&loaded.base.vocab_rows, &loaded.base.vocab_bias_q8, tk, 0x503B_C552)?;
        let dt_b = tb.elapsed().as_secs_f64();
        println!(
            "[CSR-BUILD] model={} V={} topk={} cells=256 trailer={} B built in {:.3}s",
            model_path, cfg.vocab_size, tk, csr.trailer_bytes(), dt_b
        );
        let cg = CsrReadoutGpu::upload(&drv, &csr)?;
        csr_entries.push((tk, csr, cg));
    }

    let mut full_time_s = 0.0f64;
    let mut full_agree_before = vec![0usize; topk_list.len()];
    let mut csr_top1_before = vec![0usize; topk_list.len()];
    let mut csr_time_before = vec![0.0f64; topk_list.len()];
    let mut active_cnt = 0usize;
    let mut full_top1_hits = 0usize;
    let stride = val_tokens.len().saturating_sub(seq_len + 2) / eval_batches.max(1);
    drv.zero_buf(&mut d_acc)?;

    for eb in 0..eval_batches {
        fill_batch_from_slice(val_tokens, val_mask, eb * stride, batch, seq_len, &mut h_in, &mut h_tgt, &mut h_msk, &mut h_spk);
        drv.htod_copy_into(&h_in, &mut d_toks)?;
        drv.htod_copy_into(&h_tgt, &mut d_tgts)?;
        drv.htod_copy_into(&h_msk, &mut d_msk)?;
        run_v10_backbone_forward(
            &drv, &k, &pk, cfg, s_inter, ro_dim, batch, seq_len,
            &mut d_toks, &mut d_carriers, &mut d_q_proj, &mut d_k_proj,
            &mut d_final_act_pos, &mut d_final_act_neg, &mut d_ro_vec,
            &mut d_ro_act_pos, &mut d_ro_act_neg, &mut d_embed_q8, &mut gpu_blocks,
            &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_s3b_lower, &mut d_s3b_up,
            &mut s3b_gpu, &mut s3p_gpu, &mut hopf_gpu, &mut s3c_gpu,
            &mut d_moe_pi1, &mut d_moe_pi2, &mut d_moe_wq, &mut d_moe_e240,
            &mut d_moe_wq240, &mut d_moe_hid, &mut d_moe_hq8, &mut d_moe_sh_hid,
            None,
        )?;
        drv.synchronize()?;

        let tf = Instant::now();
        if cfg.vocab_size > 4096 {
            let (mut k0, mut a0, mut t1) = (0i32, 0.0f32, 1.0f32);
            let mut rp = [
                d_ro_act_pos.as_param(), d_ro_act_neg.as_param(), d_tgts.as_param(), d_msk.as_param(),
                d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
                d_pred_full.as_param(), d_acc.as_param(), null_param(&null_ptr),
                arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                arg_ptr(&mut k0), arg_ptr(&mut a0), arg_ptr(&mut t1),
            ];
            unsafe { drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?; }
        } else {
            let mut rp = [
                d_ro_act_pos.as_param(), d_ro_act_neg.as_param(), d_tgts.as_param(), d_msk.as_param(),
                d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                null_param(&null_ptr), null_param(&null_ptr), d_pred_full.as_param(),
                d_acc.as_param(), null_param(&null_ptr),
                arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
            ];
            unsafe { drv.launch(k.full_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?; }
        }
        drv.synchronize()?;
        full_time_s += tf.elapsed().as_secs_f64();
        let fp = drv.dtoh_copy(&d_pred_full)?;

        for i in 0..n_tok {
            if h_msk[i] != 0 {
                active_cnt += 1;
                if fp[i] == h_tgt[i] as u32 {
                    full_top1_hits += 1;
                }
            }
        }

        for (ci, &mut (_tk, _, ref mut cg)) in csr_entries.iter_mut().enumerate() {
            let mut kc = cg.top_k_cells;
            let tc = Instant::now();
            let mut cp = [
                d_ro_act_pos.as_param(), d_ro_act_neg.as_param(),
                cg.c_pos.as_param(), cg.c_neg.as_param(), cg.c_scale.as_param(),
                cg.cell_bias_q8.as_param(), cg.cell_offsets.as_param(), cg.cell_tokens.as_param(),
                d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                d_pred_csr.as_param(), null_param(&null_ptr),
                arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32), arg_ptr(&mut kc),
            ];
            unsafe { drv.launch(pk.csr_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut cp)?; }
            drv.synchronize()?;
            csr_time_before[ci] += tc.elapsed().as_secs_f64();
            let cpred = drv.dtoh_copy(&d_pred_csr)?;
            for i in 0..n_tok {
                if h_msk[i] != 0 {
                    if cpred[i] == fp[i] {
                        full_agree_before[ci] += 1;
                    }
                    if cpred[i] == h_tgt[i] as u32 {
                        csr_top1_before[ci] += 1;
                    }
                }
            }
        }
    }

    let acc = drv.dtoh_copy(&d_acc)?;
    let full_nll = (acc[0] as f64) / (acc[1] as f64).max(1.0);
    let full_top1_pct = 100.0 * (full_top1_hits as f64) / (active_cnt.max(1) as f64);
    let tot_eval_toks = (eval_batches * n_tok) as f64;
    let full_ms = full_time_s * 1000.0;
    println!(
        "[CSR-EVAL BASE] model={} V={} tokens={} active={} | full_val_NLL={:.4} full_Top1={:.2}% | full_readout_time={:.2}ms ({:.2}M tok/s)",
        model_path, cfg.vocab_size, eval_batches * n_tok, active_cnt, full_nll, full_top1_pct, full_ms,
        tot_eval_toks / full_time_s.max(1e-9) / 1e6
    );
    let tag_b = if train_csr_centroids { "BEFORE" } else { "EVAL" };
    for (ci, &(tk, _, _)) in csr_entries.iter().enumerate() {
        let agree_pct = 100.0 * (full_agree_before[ci] as f64) / (active_cnt.max(1) as f64);
        let csr_top1_pct = 100.0 * (csr_top1_before[ci] as f64) / (active_cnt.max(1) as f64);
        let csr_ms = csr_time_before[ci] * 1000.0;
        let speedup = full_time_s / csr_time_before[ci].max(1e-9);
        println!(
            "[CSR-EVAL {tag_b} topk={:2}] argmax_agree_vs_full={:.2}% | csr_Top1={:.2}% (vs full {:.2}%) | csr_time={:.2}ms ({:.2}M tok/s) | readout_speedup={:.2}x",
            tk, agree_pct, csr_top1_pct, full_top1_pct, csr_ms, tot_eval_toks / csr_time_before[ci].max(1e-9) / 1e6, speedup
        );
    }

    if train_csr_centroids {
        for (_ci, (tk, ref mut csr, ref mut cg)) in csr_entries.iter_mut().enumerate() {
            let tr_t = Instant::now();
            let (tr_rec_b, tr_rec_a) = refine_csr_centroids_supervised(csr, &tr_samp_i8, &tr_samp_full, 25, 0.05)?;
            csr.validate(cfg.vocab_size, ro_dim)?;
            println!(
                "[CSR-TRAIN topk={:2}] refined 256 centroids (25 Adam steps on {} samples) in {:.2}s | train_cell_recall={:.2}% -> {:.2}%",
                tk, tr_samp_full.len(), tr_t.elapsed().as_secs_f64(), tr_rec_b * 100.0, tr_rec_a * 100.0
            );
            *cg = CsrReadoutGpu::upload(&drv, csr)?;
        }

        let mut full_agree_after = vec![0usize; topk_list.len()];
        let mut csr_top1_after = vec![0usize; topk_list.len()];
        let mut csr_time_after = vec![0.0f64; topk_list.len()];
        for eb in 0..eval_batches {
            fill_batch_from_slice(val_tokens, val_mask, eb * stride, batch, seq_len, &mut h_in, &mut h_tgt, &mut h_msk, &mut h_spk);
            drv.htod_copy_into(&h_in, &mut d_toks)?;
            drv.htod_copy_into(&h_tgt, &mut d_tgts)?;
            drv.htod_copy_into(&h_msk, &mut d_msk)?;
            run_v10_backbone_forward(
                &drv, &k, &pk, cfg, s_inter, ro_dim, batch, seq_len,
                &mut d_toks, &mut d_carriers, &mut d_q_proj, &mut d_k_proj,
                &mut d_final_act_pos, &mut d_final_act_neg, &mut d_ro_vec,
                &mut d_ro_act_pos, &mut d_ro_act_neg, &mut d_embed_q8, &mut gpu_blocks,
                &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_s3b_lower, &mut d_s3b_up,
                &mut s3b_gpu, &mut s3p_gpu, &mut hopf_gpu, &mut s3c_gpu,
                &mut d_moe_pi1, &mut d_moe_pi2, &mut d_moe_wq, &mut d_moe_e240,
                &mut d_moe_wq240, &mut d_moe_hid, &mut d_moe_hq8, &mut d_moe_sh_hid,
                None,
            )?;
            if cfg.vocab_size > 4096 {
                let (mut k0, mut a0, mut t1) = (0i32, 0.0f32, 1.0f32);
                let mut rp = [
                    d_ro_act_pos.as_param(), d_ro_act_neg.as_param(), d_tgts.as_param(), d_msk.as_param(),
                    d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                    null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
                    d_pred_full.as_param(), null_param(&null_ptr), null_param(&null_ptr),
                    arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                    arg_ptr(&mut k0), arg_ptr(&mut a0), arg_ptr(&mut t1),
                ];
                unsafe { drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?; }
            } else {
                let mut rp = [
                    d_ro_act_pos.as_param(), d_ro_act_neg.as_param(), d_tgts.as_param(), d_msk.as_param(),
                    d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                    null_param(&null_ptr), null_param(&null_ptr), d_pred_full.as_param(),
                    null_param(&null_ptr), null_param(&null_ptr),
                    arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                ];
                unsafe { drv.launch(k.full_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?; }
            }
            drv.synchronize()?;
            let fp = drv.dtoh_copy(&d_pred_full)?;

            for (ci, &mut (_tk, _, ref mut cg)) in csr_entries.iter_mut().enumerate() {
                let mut kc = cg.top_k_cells;
                let tc = Instant::now();
                let mut cp = [
                    d_ro_act_pos.as_param(), d_ro_act_neg.as_param(),
                    cg.c_pos.as_param(), cg.c_neg.as_param(), cg.c_scale.as_param(),
                    cg.cell_bias_q8.as_param(), cg.cell_offsets.as_param(), cg.cell_tokens.as_param(),
                    d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                    d_pred_csr.as_param(), null_param(&null_ptr),
                    arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32), arg_ptr(&mut kc),
                ];
                unsafe { drv.launch(pk.csr_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut cp)?; }
                drv.synchronize()?;
                csr_time_after[ci] += tc.elapsed().as_secs_f64();
                let cpred = drv.dtoh_copy(&d_pred_csr)?;
                for i in 0..n_tok {
                    if h_msk[i] != 0 {
                        if cpred[i] == fp[i] {
                            full_agree_after[ci] += 1;
                        }
                        if cpred[i] == h_tgt[i] as u32 {
                            csr_top1_after[ci] += 1;
                        }
                    }
                }
            }
        }
        for (ci, &(tk, _, _)) in csr_entries.iter().enumerate() {
            let b_agree = 100.0 * (full_agree_before[ci] as f64) / (active_cnt.max(1) as f64);
            let a_agree = 100.0 * (full_agree_after[ci] as f64) / (active_cnt.max(1) as f64);
            let b_top1 = 100.0 * (csr_top1_before[ci] as f64) / (active_cnt.max(1) as f64);
            let a_top1 = 100.0 * (csr_top1_after[ci] as f64) / (active_cnt.max(1) as f64);
            let csr_ms = csr_time_after[ci] * 1000.0;
            let speedup = full_time_s / csr_time_after[ci].max(1e-9);
            println!(
                "[CSR-EVAL AFTER  topk={:2}] argmax_agree_vs_full={:.2}% (delta={:+.2}%) | csr_Top1={:.2}% (delta={:+.2}%, vs full {:.2}%) | csr_time={:.2}ms ({:.2}M tok/s) | readout_speedup={:.2}x",
                tk, a_agree, a_agree - b_agree, a_top1, a_top1 - b_top1, full_top1_pct, csr_ms, tot_eval_toks / csr_time_after[ci].max(1e-9) / 1e6, speedup
            );
        }
        if let Some(out_p) = v10_out {
            if let Some((_tk, best_csr, _)) = csr_entries.pop() {
                loaded.base.csr_readout = Some(best_csr);
                let chk = loaded.parity_probe();
                loaded.base.header.parity_checksum = chk;
                let bytes = loaded.save_file(out_p)?;
                let reloaded = UorlV10Model::load_file(out_p)?;
                assert_eq!(reloaded.parity_probe(), chk, "reloaded CSR parity mismatch");
                println!("[CSR-SAVE] Wrote upgraded CSR checkpoint {} ({} bytes, parity=0x{:016x})", out_p, bytes, chk);
            }
        }
    }
    Ok(())
}

/// Evaluates held-out Multi-Token Prediction (MTP) per-head draft accuracy, teacher-forced
/// acceptance, and exact autoregressive `speculative_verify_step` acceptance (`0` mismatches).
pub fn run_eval_mtp(
    model_path: &str,
    data_path: &str,
    mask_path: Option<&str>,
    eval_batches: usize,
    batch: usize,
    seq_len: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let loaded = UorlV10Model::load_file(model_path)?;
    let mtp = loaded.base.mtp.as_ref().ok_or("model has no V10_FLAG_MTP trailer")?;
    let nh = mtp.num_heads as usize;
    let (tok_p, msk_p) = resolve_uort_paths(data_path, mask_path);
    let ds = UortDataset::load(&tok_p, msk_p.as_deref(), None)?;
    let val_len = 2_000_000usize.min(ds.tokens.len() / 10);
    let train_len = ds.tokens.len().saturating_sub(val_len);
    let val_tokens = &ds.tokens[train_len..];
    let val_mask = &ds.mask[train_len..];
    let n_tok = batch * seq_len;
    let drv = CudaDriver::new(0)?;
    let (
        k, cfg, s_inter, ro_dim, shm, pk, mut d_embed_q8, mut gpu_blocks,
        mut d_ro_pos, mut d_ro_neg, mut d_ro_scale, mut d_voc_pos, mut d_voc_neg, mut d_voc_scale, mut d_voc_bias,
        mut s3p_gpu, mut hopf_gpu, mut s3c_gpu, mut s3b_gpu,
    ) = build_v10_forward_kernels(&drv, &loaded, n_tok)?;

    let d = cfg.d_model;
    let wpr_d = d / 64;
    let wpr_ro = ro_dim / 64;
    let qk_dim = cfg.num_heads * shm;
    let has_moe = loaded.base.moe_2i2i.is_some();
    let moe_slots = n_tok * MOE_2I2I_ACTIVE_K;
    let mut d_toks = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_tgts = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_msk = drv.alloc_zeros::<u8>(n_tok)?;
    let mut d_carriers = drv.alloc_zeros::<i32>(n_tok * d)?;
    let mut d_q_proj = drv.alloc_zeros::<i32>(n_tok * qk_dim)?;
    let mut d_k_proj = drv.alloc_zeros::<i32>(n_tok * qk_dim)?;
    let mut d_final_act_pos = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?;
    let mut d_final_act_neg = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_d)?;
    let mut d_ro_vec = drv.alloc_zeros::<i32>(n_tok * ro_dim)?;
    let mut d_ro_act_pos = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_ro)?;
    let mut d_ro_act_neg = drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * wpr_ro)?;
    let s3b_up_n = s3b_gpu.as_ref().map_or(1, |(s, _, _)| (n_tok / s.stride).max(1));
    let mut d_s3b_lower = drv.alloc_zeros::<i32>(if s3b_gpu.is_some() { n_tok * d } else { 1 })?;
    let mut d_s3b_up = drv.alloc_zeros::<i32>(if s3b_gpu.is_some() { s3b_up_n * d } else { 1 })?;
    let mut d_moe_pi1 = drv.alloc_zeros::<u32>(if has_moe { moe_slots } else { 1 })?;
    let mut d_moe_pi2 = drv.alloc_zeros::<u32>(if has_moe { moe_slots } else { 1 })?;
    let mut d_moe_wq = drv.alloc_zeros::<i32>(if has_moe { moe_slots } else { 1 })?;
    let mut d_moe_e240 = drv.alloc_zeros::<u32>(if has_moe { moe_slots * 2 } else { 1 })?;
    let mut d_moe_wq240 = drv.alloc_zeros::<i32>(if has_moe { moe_slots * 2 } else { 1 })?;
    let mut d_moe_hid = drv.alloc_zeros::<i32>(if has_moe { moe_slots * MOE_2I2I_MICRO_INTER } else { 1 })?;
    let mut d_moe_hq8 = drv.alloc_zeros::<i8>(if has_moe { moe_slots * 2 * MOE_2I2I_MICRO_INTER } else { 1 })?;
    let mut d_moe_sh_hid = drv.alloc_zeros::<i32>(if has_moe { n_tok * s_inter } else { 1 })?;

    let mut d_pred0 = drv.alloc_zeros::<u32>(n_tok)?;
    let mut d_drafts = drv.alloc_zeros::<u32>(n_tok * nh)?;
    let mut mtp_gpu = MtpGpu::upload(&drv, mtp)?;
    let mut csr_gpu_opt = match &loaded.base.csr_readout {
        Some(c) => Some(CsrReadoutGpu::upload(&drv, c)?),
        None => None,
    };

    let mut h_in = vec![0u16; n_tok];
    let mut h_tgt = vec![0u16; n_tok];
    let mut h_msk = vec![0u8; n_tok];
    let mut h_spk = vec![0u8; n_tok];
    let mut n_i32 = n_tok as i32;
    let mut ro_i32 = ro_dim as i32;
    let mut vocab_i32 = cfg.vocab_size as i32;
    let null_ptr: CUdeviceptr = 0;

    let mut p0_hits = 0usize;
    let mut p0_cnt = 0usize;
    let mut head_hits = vec![0usize; nh];
    let mut head_cnts = vec![0usize; nh];
    let mut chain_accept_sum = 0usize;
    let mut chain_cnt = 0usize;
    let stride = val_tokens.len().saturating_sub(seq_len + 2) / eval_batches.max(1);

    for eb in 0..eval_batches {
        fill_batch_from_slice(val_tokens, val_mask, eb * stride, batch, seq_len, &mut h_in, &mut h_tgt, &mut h_msk, &mut h_spk);
        drv.htod_copy_into(&h_in, &mut d_toks)?;
        drv.htod_copy_into(&h_tgt, &mut d_tgts)?;
        drv.htod_copy_into(&h_msk, &mut d_msk)?;
        run_v10_backbone_forward(
            &drv, &k, &pk, cfg, s_inter, ro_dim, batch, seq_len,
            &mut d_toks, &mut d_carriers, &mut d_q_proj, &mut d_k_proj,
            &mut d_final_act_pos, &mut d_final_act_neg, &mut d_ro_vec,
            &mut d_ro_act_pos, &mut d_ro_act_neg, &mut d_embed_q8, &mut gpu_blocks,
            &mut d_ro_pos, &mut d_ro_neg, &mut d_ro_scale, &mut d_s3b_lower, &mut d_s3b_up,
            &mut s3b_gpu, &mut s3p_gpu, &mut hopf_gpu, &mut s3c_gpu,
            &mut d_moe_pi1, &mut d_moe_pi2, &mut d_moe_wq, &mut d_moe_e240,
            &mut d_moe_wq240, &mut d_moe_hid, &mut d_moe_hq8, &mut d_moe_sh_hid,
            None,
        )?;
        if let Some(ref mut cg) = csr_gpu_opt {
            let mut kc = cg.top_k_cells;
            let mut cp = [
                d_ro_act_pos.as_param(), d_ro_act_neg.as_param(),
                cg.c_pos.as_param(), cg.c_neg.as_param(), cg.c_scale.as_param(),
                cg.cell_bias_q8.as_param(), cg.cell_offsets.as_param(), cg.cell_tokens.as_param(),
                d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                d_pred0.as_param(), null_param(&null_ptr),
                arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32), arg_ptr(&mut kc),
            ];
            unsafe { drv.launch(pk.csr_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut cp)?; }
        } else if cfg.vocab_size > 4096 {
            let (mut k0, mut a0, mut t1) = (0i32, 0.0f32, 1.0f32);
            let mut rp = [
                d_ro_act_pos.as_param(), d_ro_act_neg.as_param(), d_tgts.as_param(), d_msk.as_param(),
                d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr), null_param(&null_ptr),
                d_pred0.as_param(), null_param(&null_ptr), null_param(&null_ptr),
                arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
                arg_ptr(&mut k0), arg_ptr(&mut a0), arg_ptr(&mut t1),
            ];
            unsafe { drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?; }
        } else {
            let mut rp = [
                d_ro_act_pos.as_param(), d_ro_act_neg.as_param(), d_tgts.as_param(), d_msk.as_param(),
                d_voc_pos.as_param(), d_voc_neg.as_param(), d_voc_scale.as_param(), d_voc_bias.as_param(),
                null_param(&null_ptr), null_param(&null_ptr), d_pred0.as_param(),
                null_param(&null_ptr), null_param(&null_ptr),
                arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut vocab_i32),
            ];
            unsafe { drv.launch(k.full_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?; }
        }
        let (mtp_ap, mtp_an) = if loaded.base.direct_readout {
            (&mut d_ro_act_pos, &mut d_ro_act_neg)
        } else {
            (&mut d_final_act_pos, &mut d_final_act_neg)
        };
        mtp_gpu.launch_draft_fwd(
            &drv, &pk, mtp_ap, mtp_an, csr_gpu_opt.as_mut(),
            &mut d_voc_pos, &mut d_voc_neg, &mut d_voc_scale, &mut d_voc_bias,
            &mut d_drafts, n_tok, cfg.vocab_size,
        )?;
        drv.synchronize()?;
        let p0 = drv.dtoh_copy(&d_pred0)?;
        let dr = drv.dtoh_copy(&d_drafts)?;
        for b in 0..batch {
            let base = b * seq_len;
            for t in 0..seq_len {
                let idx = base + t;
                if h_msk[idx] != 0 {
                    p0_cnt += 1;
                    if p0[idx] == h_tgt[idx] as u32 {
                        p0_hits += 1;
                    }
                }
                if t + nh < seq_len {
                    let mut all_valid = h_msk[idx] != 0;
                    for km in 0..nh {
                        if h_msk[idx + km + 1] == 0 {
                            all_valid = false;
                        }
                    }
                    if all_valid {
                        chain_cnt += 1;
                        let mut acc_len = 0usize;
                        for km in 0..nh {
                            if dr[idx * nh + km] == h_tgt[idx + km + 1] as u32 {
                                acc_len += 1;
                            } else {
                                break;
                            }
                        }
                        chain_accept_sum += acc_len;
                    }
                }
                for km in 0..nh {
                    let shift = km + 1;
                    if t + shift < seq_len && h_msk[idx + shift] != 0 {
                        head_cnts[km] += 1;
                        if dr[idx * nh + km] == h_tgt[idx + shift] as u32 {
                            head_hits[km] += 1;
                        }
                    }
                }
            }
        }
    }

    let p0_pct = 100.0 * p0_hits as f64 / p0_cnt.max(1) as f64;
    let tf_mean_acc = chain_accept_sum as f64 / chain_cnt.max(1) as f64;
    let head_strs: Vec<String> = (0..nh)
        .map(|km| format!("k{}={:.2}%", km + 1, 100.0 * head_hits[km] as f64 / head_cnts[km].max(1) as f64))
        .collect();
    println!(
        "[MTP-EVAL TF] model={} gamma={} held_out_tokens={} | primary_Top1={:.2}% | {} | tf_mean_accept={:.3} (mean_tok_per_cycle={:.3})",
        model_path, 1 + nh, p0_cnt, p0_pct, head_strs.join(" "), tf_mean_acc, 1.0 + tf_mean_acc
    );

    let experts = V10RoutedExperts(&loaded);
    let n_prompts = 8usize;
    let gen_steps = 24usize;
    let mut ar_accept_sum = 0usize;
    let mut ar_cycles = 0usize;
    let mut ar_tokens_checked = 0usize;
    let p_stride = (val_tokens.len().saturating_sub(64 + gen_steps)).max(1) / n_prompts;
    for pi in 0..n_prompts {
        let start = pi * p_stride;
        let prompt_len = 32.min(val_tokens.len().saturating_sub(start + 2));
        let mut st_ar = loaded.new_state();
        let mut st_sp = loaded.new_state();
        let mut last_tok = 0u32;
        for &pt in &val_tokens[start..start + prompt_len] {
            let (pred_a, _, _) = uor_r4_core::model::forward_step_exact_with(&loaded.base, &experts, &mut st_ar, pt as u32, SpeakerPhase::User, false);
            let (pred_s, _, _) = uor_r4_core::model::forward_step_exact_with(&loaded.base, &experts, &mut st_sp, pt as u32, SpeakerPhase::User, false);
            assert_eq!(pred_a, pred_s);
            last_tok = pred_a;
        }
        let mut ar_out = Vec::with_capacity(gen_steps);
        let mut tok_a = last_tok;
        for _ in 0..gen_steps {
            let (nxt, _, _) = uor_r4_core::model::forward_step_exact_with(&loaded.base, &experts, &mut st_ar, tok_a, SpeakerPhase::Assistant, false);
            ar_out.push(nxt);
            tok_a = nxt;
        }
        let mut sp_out = Vec::with_capacity(gen_steps);
        let mut tok_s = last_tok;
        while sp_out.len() < gen_steps {
            let (chunk, acc) = speculative_verify_step(&loaded.base, &experts, &mut st_sp, tok_s, SpeakerPhase::Assistant, false);
            ar_accept_sum += acc;
            ar_cycles += 1;
            tok_s = *chunk.last().unwrap();
            let take = chunk.len().min(gen_steps - sp_out.len());
            sp_out.extend_from_slice(&chunk[..take]);
        }
        assert_eq!(sp_out, ar_out, "speculative_verify_step != autoregressive exact output on prompt {pi}");
        ar_tokens_checked += gen_steps;
    }
    let ar_mean_acc = ar_accept_sum as f64 / ar_cycles.max(1) as f64;
    println!(
        "[MTP-EVAL AR] spec==AR {}/{} exact tokens (0 mismatches, {} cycles) | ar_mean_accept={:.3} (mean_tok_per_cycle={:.3})",
        ar_tokens_checked, ar_tokens_checked, ar_cycles, ar_mean_acc, 1.0 + ar_mean_acc
    );
    Ok(())
}
