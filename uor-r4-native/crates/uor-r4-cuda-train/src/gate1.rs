//! Gate 1 v4 Pure Rust + CUDA SM_89 Native Trainer & Full-Model Parity Verifier (UORL v3).
//!
//! Zero Python. Zero PyTorch. Zero `cudarc`. Zero NVRTC. Zero external crates.
//! - Trains directly on `UORT` v1 binary streams (`slice256m/tokens.u16` + `response_mask.u8`)
//! - Strict held-out validation on the final 2,000,000 tokens (zero overlap with training)
//! - Rung 2 statistical baseline comparison (Uniform, Unigram, Interpolated Bigram) on the EXACT same val slice
//! - Sparse-safe AdamW + Always-On Shared 2-Bit Expert + Top-2 H4 120-Icosian 2-Bit Experts
//! - Learned Q8 E8 cell & per-token biases + un-temperature-locked 1/16 readout scale
//! - Exports full UORL v3 `.uor-lut`, reloads from disk, and asserts:
//!   1. 100% FULL-MODEL GPU == CPU == DISK-RELOADED BIT-EXACT PARITY (0 diffs)
//!   2. HARD RUNG 1 GATE: 100% recall + 0 cross-speaker leaks at L = 64, 256, 1024, 4096

use crate::cuda_driver::{CUdeviceptr, CUfunction, CudaDriver, DeviceBuf};
use std::f64::consts::LN_2;
use std::ffi::c_void;
use std::time::Instant;
use uor_r4_core::model::{
    default_shared_inter, eval_ngram_baselines, forward_step_exact, forward_step_with_rep_penalty,
    run_rung1_recall_suite, LearnedBlock, SimpleVocabDecoder, UorlV2Header, UorlV2Model,
    UorlV2State, UortDataset, SH_MODES,
};
use uor_r4_core::{SpeakerPhase, TernaryBitPlaneMatrix, TierConfig, E8_CELLS, SPHERICAL_HARMONICS_L4};

const GATE1_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/uor_r4_gate1.ptx"));

#[derive(Clone, Debug)]
pub struct Gate1Config {
    pub tier: TierConfig,
    pub smoke_test: bool,
    pub tokens_path: Option<String>,
    pub mask_path: Option<String>,
    pub tokenizer_path: Option<String>,
    pub out_path: String,
    pub steps: usize,
    pub batch: usize,
    pub seq_len: usize,
    pub lr: f32,
    pub eval_every: usize,
}

#[inline]
fn arg_ptr<T>(v: &mut T) -> *mut c_void {
    (v as *mut T) as *mut c_void
}

#[inline]
fn null_param(z: &CUdeviceptr) -> *mut c_void {
    (z as *const CUdeviceptr) as *mut c_void
}

fn bitplane_to_shadow_f32(mat: &TernaryBitPlaneMatrix) -> Vec<f32> {
    let mut shadow = vec![0.0f32; mat.rows * mat.cols];
    for r in 0..mat.rows {
        let base = r * mat.words_per_row;
        let sc = ((mat.row_scale_q15[r] as f32) / 2048.0).clamp(0.1, 1.0);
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

    saved_normed: DeviceBuf<'a, i32>,
    saved_kq_sh: DeviceBuf<'a, i16>,
    saved_sh_basis: DeviceBuf<'a, i16>,
    saved_hmem: DeviceBuf<'a, i16>,
    saved_act_pos: DeviceBuf<'a, u64>,
    saved_act_neg: DeviceBuf<'a, u64>,
    saved_shared_hidden: DeviceBuf<'a, i32>,
    saved_hidden: DeviceBuf<'a, i32>,
    expert_ids: DeviceBuf<'a, u32>,
    expert_w_q15: DeviceBuf<'a, i32>,
}

struct Gate1Kernels {
    embed_fwd: CUfunction,
    hopf_sh_fwd: CUfunction,
    pack_rms: CUfunction,
    experts_fwd: CUfunction,
    readout_fwd_bwd: CUfunction,
    shared_bwd_dcarrier: CUfunction,
    shared_grad_up: CUfunction,
    shared_grad_down: CUfunction,
    experts_bwd: CUfunction,
    hopf_sh_bwd: CUfunction,
    adamw_ste_2bit: CUfunction,
    embed_bwd: CUfunction,
    adamw_i16: CUfunction,
}

#[derive(Clone, Copy, Debug)]
struct EvalMetrics {
    nll: f64,
    cell_nll: f64,
    within_cell_nll: f64,
    bpt: f64,
    top2_cell_hit_pct: f64,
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

#[allow(clippy::too_many_arguments)]
fn download_model_from_gpu(
    drv: &CudaDriver,
    cfg: TierConfig,
    s_inter: usize,
    d_embed_q8: &DeviceBuf<'_, i16>,
    gpu_blocks: &[GpuBlock<'_>],
    d_cent_pos: &DeviceBuf<'_, u64>,
    d_cent_neg: &DeviceBuf<'_, u64>,
    d_cent_scale: &DeviceBuf<'_, i16>,
    d_cell_bias: &DeviceBuf<'_, i16>,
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

    let embed_q8 = drv.dtoh_copy(d_embed_q8)?;
    let mut blocks = Vec::with_capacity(gpu_blocks.len());

    for gb in gpu_blocks {
        let w_rotor = drv.dtoh_copy(&gb.w_rotor)?;
        let w_sh_k = drv.dtoh_copy(&gb.w_sh_k)?;
        let w_sh_q = drv.dtoh_copy(&gb.w_sh_q)?;
        let w_sh_out = drv.dtoh_copy(&gb.w_sh_out)?;
        let router_bias = gb.router_bias_host.clone();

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

    let cell_centroids = TernaryBitPlaneMatrix {
        rows: E8_CELLS,
        cols: d,
        words_per_row: wpr_d,
        pos_bits: drv.dtoh_copy(d_cent_pos)?,
        neg_bits: drv.dtoh_copy(d_cent_neg)?,
        row_scale_q15: drv.dtoh_copy(d_cent_scale)?,
    };
    let vocab_rows = TernaryBitPlaneMatrix {
        rows: cfg.vocab_size,
        cols: d,
        words_per_row: wpr_d,
        pos_bits: drv.dtoh_copy(d_voc_pos)?,
        neg_bits: drv.dtoh_copy(d_voc_neg)?,
        row_scale_q15: drv.dtoh_copy(d_voc_scale)?,
    };
    let cell_bias_q8 = drv.dtoh_copy(d_cell_bias)?;
    let vocab_bias_q8 = drv.dtoh_copy(d_voc_bias)?;

    Ok(UorlV2Model {
        header: UorlV2Header::from_config(&cfg, train_steps, val_bpb_x1000, parity_checksum),
        embed_q8,
        blocks,
        cell_centroids,
        vocab_rows,
        cell_bias_q8,
        vocab_bias_q8,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_eval_pass(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    cfg: TierConfig,
    s_inter: usize,
    val_tokens: &[u16],
    val_mask: &[u8],
    eval_batches: usize,
    b_size: usize,
    seq_len: usize,
    d_tokens: &mut DeviceBuf<'_, u16>,
    d_targets: &mut DeviceBuf<'_, u16>,
    d_mask: &mut DeviceBuf<'_, u8>,
    d_spk: &mut DeviceBuf<'_, u8>,
    d_carriers: &mut DeviceBuf<'_, i32>,
    d_final_act_pos: &mut DeviceBuf<'_, u64>,
    d_final_act_neg: &mut DeviceBuf<'_, u64>,
    d_pred_tok: &mut DeviceBuf<'_, u32>,
    d_accum_loss: &mut DeviceBuf<'_, f32>,
    d_embed_q8: &mut DeviceBuf<'_, i16>,
    gpu_blocks: &mut [GpuBlock<'_>],
    d_cent_pos: &mut DeviceBuf<'_, u64>,
    d_cent_neg: &mut DeviceBuf<'_, u64>,
    d_cent_scale: &mut DeviceBuf<'_, i16>,
    d_cell_bias: &mut DeviceBuf<'_, i16>,
    d_voc_pos: &mut DeviceBuf<'_, u64>,
    d_voc_neg: &mut DeviceBuf<'_, u64>,
    d_voc_scale: &mut DeviceBuf<'_, i16>,
    d_voc_bias: &mut DeviceBuf<'_, i16>,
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
    let mut ne_i32 = cfg.num_experts as i32;
    let mut sinter_i32 = s_inter as i32;
    let mut inter_i32 = cfg.expert_inter as i32;
    let mut vocab_i32 = cfg.vocab_size as i32;

    let stride = (val_tokens.len().saturating_sub(seq_len + 2)) / eval_batches.max(1);
    for eb in 0..eval_batches {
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
            drv.launch(
                k.embed_fwd,
                (n_tok as u32, 1, 1),
                (cfg.d_model.min(256) as u32, 1, 1),
                0,
                &mut emb_params,
            )?;
        }

        for gb in gpu_blocks.iter_mut() {
            let mut hopf_params = [
                d_carriers.as_param(),
                d_spk.as_param(),
                gb.w_rotor.as_param(),
                gb.w_sh_k.as_param(),
                gb.w_sh_q.as_param(),
                gb.w_sh_out.as_param(),
                gb.router_bias.as_param(),
                null_param(&null_ptr),
                null_param(&null_ptr),
                null_param(&null_ptr),
                null_param(&null_ptr),
                gb.expert_ids.as_param(),
                gb.expert_w_q15.as_param(),
                null_param(&null_ptr),
                arg_ptr(&mut b_i32),
                arg_ptr(&mut t_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut nh_i32),
                arg_ptr(&mut ne_i32),
            ];
            unsafe {
                drv.launch(
                    k.hopf_sh_fwd,
                    (b_size as u32, 1, 1),
                    (cfg.d_model as u32, 1, 1),
                    0,
                    &mut hopf_params,
                )?;
            }

            let mut pack_params = [
                d_carriers.as_param(),
                gb.saved_act_pos.as_param(),
                gb.saved_act_neg.as_param(),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
            ];
            unsafe {
                drv.launch(
                    k.pack_rms,
                    (n_tok as u32, 1, 1),
                    (cfg.d_model as u32, 1, 1),
                    0,
                    &mut pack_params,
                )?;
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
                d_carriers.as_param(),
                null_param(&null_ptr),
                null_param(&null_ptr),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut sinter_i32),
                arg_ptr(&mut inter_i32),
            ];
            unsafe {
                drv.launch(
                    k.experts_fwd,
                    (n_tok as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut exp_params,
                )?;
            }
        }

        let mut fpack_params = [
            d_carriers.as_param(),
            d_final_act_pos.as_param(),
            d_final_act_neg.as_param(),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(
                k.pack_rms,
                (n_tok as u32, 1, 1),
                (cfg.d_model as u32, 1, 1),
                0,
                &mut fpack_params,
            )?;
        }

        let mut ro_params = [
            d_final_act_pos.as_param(),
            d_final_act_neg.as_param(),
            d_targets.as_param(),
            d_mask.as_param(),
            d_cent_pos.as_param(),
            d_cent_neg.as_param(),
            d_cent_scale.as_param(),
            d_cell_bias.as_param(),
            d_voc_pos.as_param(),
            d_voc_neg.as_param(),
            d_voc_scale.as_param(),
            d_voc_bias.as_param(),
            null_param(&null_ptr),
            null_param(&null_ptr),
            null_param(&null_ptr),
            null_param(&null_ptr),
            null_param(&null_ptr),
            d_pred_tok.as_param(),
            d_accum_loss.as_param(),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut vocab_i32),
        ];
        unsafe {
            drv.launch(
                k.readout_fwd_bwd,
                (n_tok as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut ro_params,
            )?;
        }
    }

    drv.synchronize()?;
    let acc = drv.dtoh_copy(d_accum_loss)?;
    let cnt = (acc[2] as f64).max(1.0);
    let cell_nll = (acc[0] as f64) / cnt;
    let within_cell_nll = (acc[1] as f64) / cnt;
    let nll = cell_nll + within_cell_nll;
    Ok(EvalMetrics {
        nll,
        cell_nll,
        within_cell_nll,
        bpt: nll / LN_2,
        top2_cell_hit_pct: (acc[3] as f64) * 100.0 / cnt,
        top1_tok_acc_pct: (acc[4] as f64) * 100.0 / cnt,
        count: cnt,
    })
}

/// Verifies 100% FULL-MODEL BIT-EXACT PARITY between GPU forward kernels and CPU `forward_step_exact`
/// on the disk-reloaded UORL v3 `.uor-lut` across 32 autoregressive steps (every token & carrier dim!).
#[allow(clippy::too_many_arguments)]
fn verify_full_model_gpu_cpu_parity(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    cfg: TierConfig,
    s_inter: usize,
    reloaded_cpu_model: &UorlV2Model,
    d_embed_q8: &mut DeviceBuf<'_, i16>,
    gpu_blocks: &mut [GpuBlock<'_>],
    d_cent_pos: &mut DeviceBuf<'_, u64>,
    d_cent_neg: &mut DeviceBuf<'_, u64>,
    d_cent_scale: &mut DeviceBuf<'_, i16>,
    d_cell_bias: &mut DeviceBuf<'_, i16>,
    d_voc_pos: &mut DeviceBuf<'_, u64>,
    d_voc_neg: &mut DeviceBuf<'_, u64>,
    d_voc_scale: &mut DeviceBuf<'_, i16>,
    d_voc_bias: &mut DeviceBuf<'_, i16>,
) -> Result<u64, String> {
    let t_len = 32usize;
    let d = cfg.d_model;
    let wpr_d = d / 64;
    let null_ptr: CUdeviceptr = 0;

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
    let mut d_spk = drv.htod_copy(&test_spk)?;
    let mut d_carriers = drv.alloc_zeros::<i32>(t_len * d)?;
    let mut d_ap = drv.alloc_zeros::<u64>(t_len * wpr_d)?;
    let mut d_an = drv.alloc_zeros::<u64>(t_len * wpr_d)?;
    let mut d_eids = drv.alloc_zeros::<u32>(t_len * 2)?;
    let mut d_ew = drv.alloc_zeros::<i32>(t_len * 2)?;
    let mut d_pred = drv.alloc_zeros::<u32>(t_len)?;

    let mut n_i32 = t_len as i32;
    let mut b_i32 = 1i32;
    let mut t_i32 = t_len as i32;
    let mut d_i32 = d as i32;
    let mut nh_i32 = cfg.num_heads as i32;
    let mut ne_i32 = cfg.num_experts as i32;
    let mut sinter_i32 = s_inter as i32;
    let mut inter_i32 = cfg.expert_inter as i32;
    let mut vocab_i32 = cfg.vocab_size as i32;

    let mut emb_params = [
        d_toks.as_param(),
        d_embed_q8.as_param(),
        d_carriers.as_param(),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut vocab_i32),
    ];
    unsafe {
        drv.launch(
            k.embed_fwd,
            (t_len as u32, 1, 1),
            (d.min(256) as u32, 1, 1),
            0,
            &mut emb_params,
        )?;
    }

    for gb in gpu_blocks.iter_mut() {
        let mut hopf_params = [
            d_carriers.as_param(),
            d_spk.as_param(),
            gb.w_rotor.as_param(),
            gb.w_sh_k.as_param(),
            gb.w_sh_q.as_param(),
            gb.w_sh_out.as_param(),
            gb.router_bias.as_param(),
            null_param(&null_ptr),
            null_param(&null_ptr),
            null_param(&null_ptr),
            null_param(&null_ptr),
            d_eids.as_param(),
            d_ew.as_param(),
            null_param(&null_ptr),
            arg_ptr(&mut b_i32),
            arg_ptr(&mut t_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut nh_i32),
            arg_ptr(&mut ne_i32),
        ];
        unsafe {
            drv.launch(
                k.hopf_sh_fwd,
                (1, 1, 1),
                (d as u32, 1, 1),
                0,
                &mut hopf_params,
            )?;
        }

        let mut pack_params = [
            d_carriers.as_param(),
            d_ap.as_param(),
            d_an.as_param(),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(
                k.pack_rms,
                (t_len as u32, 1, 1),
                (d as u32, 1, 1),
                0,
                &mut pack_params,
            )?;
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
            d_carriers.as_param(),
            null_param(&null_ptr),
            null_param(&null_ptr),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut sinter_i32),
            arg_ptr(&mut inter_i32),
        ];
        unsafe {
            drv.launch(
                k.experts_fwd,
                (t_len as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut exp_params,
            )?;
        }
    }

    let mut fpack_params = [
        d_carriers.as_param(),
        d_ap.as_param(),
        d_an.as_param(),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut d_i32),
    ];
    unsafe {
        drv.launch(
            k.pack_rms,
            (t_len as u32, 1, 1),
            (d as u32, 1, 1),
            0,
            &mut fpack_params,
        )?;
    }

    let mut ro_params = [
        d_ap.as_param(),
        d_an.as_param(),
        d_tgts.as_param(),
        d_msk.as_param(),
        d_cent_pos.as_param(),
        d_cent_neg.as_param(),
        d_cent_scale.as_param(),
        d_cell_bias.as_param(),
        d_voc_pos.as_param(),
        d_voc_neg.as_param(),
        d_voc_scale.as_param(),
        d_voc_bias.as_param(),
        null_param(&null_ptr),
        null_param(&null_ptr),
        null_param(&null_ptr),
        null_param(&null_ptr),
        null_param(&null_ptr),
        d_pred.as_param(),
        null_param(&null_ptr),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut vocab_i32),
    ];
    unsafe {
        drv.launch(
            k.readout_fwd_bwd,
            (t_len as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut ro_params,
        )?;
    }
    drv.synchronize()?;

    let gpu_preds = drv.dtoh_copy(&d_pred)?;
    let gpu_carriers = drv.dtoh_copy(&d_carriers)?;

    let mut cpu_state = UorlV2State::new(&reloaded_cpu_model.header);
    let mut checksum: u64 = 0x554F_524C_0002_0000;
    for t in 0..t_len {
        let phase = if test_spk[t] == 0 {
            SpeakerPhase::User
        } else {
            SpeakerPhase::Assistant
        };
        let (cpu_pred, _, _) =
            forward_step_exact(reloaded_cpu_model, &mut cpu_state, test_tokens[t] as u32, phase, false);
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
        checksum = checksum
            .wrapping_mul(6364136223846793005)
            .wrapping_add(cpu_pred as u64);
    }

    Ok(checksum)
}

pub fn run_gate1(gcfg: Gate1Config) -> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = gcfg.tier;
    let d = cfg.d_model;
    let inter = cfg.expert_inter;
    let s_inter = default_shared_inter(d);
    let ne = cfg.num_experts;
    let nh = cfg.num_heads;
    let nb = cfg.num_blocks;
    let wpr_d = d / 64;
    let n_tok = gcfg.batch * gcfg.seq_len;

    // 1. Load dataset first so cfg.vocab_size matches the UORT corpus exactly (multiple of E8_CELLS=256)
    let dataset = if gcfg.smoke_test && gcfg.tokens_path.is_none() {
        cfg.vocab_size = 4096;
        println!("[DATA] Using deterministic synthetic induction corpus for --smoke-test (vocab=4096)");
        build_synthetic_smoke_dataset(cfg.vocab_size, (n_tok * 4).max(32_768))
    } else {
        let tpath = gcfg
            .tokens_path
            .as_deref()
            .ok_or("Missing --tokens-path for Gate 1 training")?;
        let t_load = Instant::now();
        let ds = UortDataset::load(tpath, gcfg.mask_path.as_deref(), None)?;
        let max_tok = ds.tokens.iter().copied().max().unwrap_or(0) as usize;
        let needed_vocab = (max_tok + 1).max(ds.vocab_size as usize).max(E8_CELLS);
        cfg.vocab_size = ((needed_vocab + E8_CELLS - 1) / E8_CELLS) * E8_CELLS;
        println!(
            "[DATA] Loaded UORT v1 stream: {} tokens (header_vocab={}, max_tok={}, aligned_e8_vocab={}) in {:.2}s",
            ds.tokens.len(),
            ds.vocab_size,
            max_tok,
            cfg.vocab_size,
            t_load.elapsed().as_secs_f64()
        );
        ds
    };
    let vocab = cfg.vocab_size;

    println!(
        "============================================================================\n\
         UOR-R4 Gate 1 v4 Native Trainer (Pure Rust + CUDA SM_89, UORL v3, AdamW)\n\
         Mode={} | Tier={} | blocks={} d={} shared_inter={} expert_inter={} experts={} top_k={} vocab={} ({}/cell)\n\
         Batch={} x Seq={} ({} tok/step) | Steps={} | Peak AdamW LR={:.4} | Out={}\n\
         ============================================================================",
        if gcfg.smoke_test { "SMOKE-TEST" } else { "FULL GATE 1" },
        cfg.name,
        nb,
        d,
        s_inter,
        inter,
        ne,
        cfg.top_k,
        vocab,
        vocab / E8_CELLS,
        gcfg.batch,
        gcfg.seq_len,
        n_tok,
        gcfg.steps,
        gcfg.lr,
        gcfg.out_path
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

    // Compute exact Rung 2 statistical baselines on the EXACT same held-out val slice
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

    // 2. Initialize CUDA Driver + load nvcc-compiled Gate 1 v4 PTX
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    let kernels = Gate1Kernels {
        embed_fwd: drv.get_function(module, "embed_lookup_fwd_kernel")?,
        hopf_sh_fwd: drv.get_function(module, "hopf_sh_seq_fwd_kernel")?,
        pack_rms: drv.get_function(module, "pack_rms_bitplane_kernel")?,
        experts_fwd: drv.get_function(module, "h4_routed_experts_fwd_kernel")?,
        readout_fwd_bwd: drv.get_function(module, "e8_csr_readout_fwd_bwd_kernel")?,
        shared_bwd_dcarrier: drv.get_function(module, "shared_expert_bwd_dcarrier_kernel")?,
        shared_grad_up: drv.get_function(module, "shared_expert_grad_up_kernel")?,
        shared_grad_down: drv.get_function(module, "shared_expert_grad_down_kernel")?,
        experts_bwd: drv.get_function(module, "h4_routed_experts_bwd_kernel")?,
        hopf_sh_bwd: drv.get_function(module, "hopf_sh_seq_bwd_kernel")?,
        adamw_ste_2bit: drv.get_function(module, "adamw_ste_commit_2bit_kernel")?,
        embed_bwd: drv.get_function(module, "embed_bwd_scatter_kernel")?,
        adamw_i16: drv.get_function(module, "adamw_commit_i16_kernel")?,
    };

    // 3. Deterministic model init & upload to RTX 4090 VRAM (with AdamW m/v states)
    let init_model = UorlV2Model::new_deterministic(cfg, 0x554F_524C_2026_0004);
    let mut d_embed_q8 = drv.htod_copy(&init_model.embed_q8)?;
    let embed_shadow_init: Vec<f32> = init_model.embed_q8.iter().map(|&v| (v as f32) / 256.0).collect();
    let mut d_embed_shadow = drv.htod_copy(&embed_shadow_init)?;
    let mut d_embed_m = drv.alloc_zeros::<f32>(vocab * d)?;
    let mut d_embed_v = drv.alloc_zeros::<f32>(vocab * d)?;
    let mut d_grad_embed = drv.alloc_zeros::<f32>(vocab * d)?;

    let mut d_cent_pos = drv.htod_copy(&init_model.cell_centroids.pos_bits)?;
    let mut d_cent_neg = drv.htod_copy(&init_model.cell_centroids.neg_bits)?;
    let mut d_cent_scale = drv.htod_copy(&init_model.cell_centroids.row_scale_q15)?;
    let mut d_cent_shadow = drv.htod_copy(&bitplane_to_shadow_f32(&init_model.cell_centroids))?;
    let mut d_cent_m = drv.alloc_zeros::<f32>(E8_CELLS * d)?;
    let mut d_cent_v = drv.alloc_zeros::<f32>(E8_CELLS * d)?;
    let mut d_grad_cent = drv.alloc_zeros::<f32>(E8_CELLS * d)?;

    let mut d_cell_bias = drv.htod_copy(&init_model.cell_bias_q8)?;
    let mut d_cell_bias_shadow = drv.alloc_zeros::<f32>(E8_CELLS)?;
    let mut d_cell_bias_m = drv.alloc_zeros::<f32>(E8_CELLS)?;
    let mut d_cell_bias_v = drv.alloc_zeros::<f32>(E8_CELLS)?;
    let mut d_grad_cell_bias = drv.alloc_zeros::<f32>(E8_CELLS)?;

    let mut d_voc_pos = drv.htod_copy(&init_model.vocab_rows.pos_bits)?;
    let mut d_voc_neg = drv.htod_copy(&init_model.vocab_rows.neg_bits)?;
    let mut d_voc_scale = drv.htod_copy(&init_model.vocab_rows.row_scale_q15)?;
    let mut d_voc_shadow = drv.htod_copy(&bitplane_to_shadow_f32(&init_model.vocab_rows))?;
    let mut d_voc_m = drv.alloc_zeros::<f32>(vocab * d)?;
    let mut d_voc_v = drv.alloc_zeros::<f32>(vocab * d)?;
    let mut d_grad_voc = drv.alloc_zeros::<f32>(vocab * d)?;

    let mut d_voc_bias = drv.htod_copy(&init_model.vocab_bias_q8)?;
    let mut d_voc_bias_shadow = drv.alloc_zeros::<f32>(vocab)?;
    let mut d_voc_bias_m = drv.alloc_zeros::<f32>(vocab)?;
    let mut d_voc_bias_v = drv.alloc_zeros::<f32>(vocab)?;
    let mut d_grad_voc_bias = drv.alloc_zeros::<f32>(vocab)?;

    let mut gpu_blocks: Vec<GpuBlock<'_>> = Vec::with_capacity(nb);
    for blk in &init_model.blocks {
        let (up_p, up_n, up_s, up_sh) = flatten_experts_bitplane(&blk.experts_up);
        let (dn_p, dn_n, dn_s, dn_sh) = flatten_experts_bitplane(&blk.experts_down);
        let sh_k_sh: Vec<f32> = blk.w_sh_k.iter().map(|&v| (v as f32) / 4096.0).collect();
        let sh_q_sh: Vec<f32> = blk.w_sh_q.iter().map(|&v| (v as f32) / 4096.0).collect();
        let sh_o_sh: Vec<f32> = blk.w_sh_out.iter().map(|&v| (v as f32) / 1024.0).collect();

        gpu_blocks.push(GpuBlock {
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

            shared_up_pos: drv.htod_copy(&blk.shared_up.pos_bits)?,
            shared_up_neg: drv.htod_copy(&blk.shared_up.neg_bits)?,
            shared_up_scale: drv.htod_copy(&blk.shared_up.row_scale_q15)?,
            shared_up_shadow: drv.htod_copy(&bitplane_to_shadow_f32(&blk.shared_up))?,
            shared_up_m: drv.alloc_zeros::<f32>(s_inter * d)?,
            shared_up_v: drv.alloc_zeros::<f32>(s_inter * d)?,

            shared_dn_pos: drv.htod_copy(&blk.shared_down.pos_bits)?,
            shared_dn_neg: drv.htod_copy(&blk.shared_down.neg_bits)?,
            shared_dn_scale: drv.htod_copy(&blk.shared_down.row_scale_q15)?,
            shared_dn_shadow: drv.htod_copy(&bitplane_to_shadow_f32(&blk.shared_down))?,
            shared_dn_m: drv.alloc_zeros::<f32>(d * s_inter)?,
            shared_dn_v: drv.alloc_zeros::<f32>(d * s_inter)?,

            up_pos: drv.htod_copy(&up_p)?,
            up_neg: drv.htod_copy(&up_n)?,
            up_scale: drv.htod_copy(&up_s)?,
            up_shadow: drv.htod_copy(&up_sh)?,
            up_m: drv.alloc_zeros::<f32>(up_sh.len())?,
            up_v: drv.alloc_zeros::<f32>(up_sh.len())?,

            down_pos: drv.htod_copy(&dn_p)?,
            down_neg: drv.htod_copy(&dn_n)?,
            down_scale: drv.htod_copy(&dn_s)?,
            down_shadow: drv.htod_copy(&dn_sh)?,
            down_m: drv.alloc_zeros::<f32>(dn_sh.len())?,
            down_v: drv.alloc_zeros::<f32>(dn_sh.len())?,

            saved_normed: drv.alloc_zeros::<i32>(n_tok * d)?,
            saved_kq_sh: drv.alloc_zeros::<i16>(n_tok * nh * 16)?,
            saved_sh_basis: drv.alloc_zeros::<i16>(n_tok * SPHERICAL_HARMONICS_L4)?,
            saved_hmem: drv.alloc_zeros::<i16>(n_tok * d * SH_MODES)?,
            saved_act_pos: drv.alloc_zeros::<u64>(n_tok * wpr_d)?,
            saved_act_neg: drv.alloc_zeros::<u64>(n_tok * wpr_d)?,
            saved_shared_hidden: drv.alloc_zeros::<i32>(n_tok * s_inter)?,
            saved_hidden: drv.alloc_zeros::<i32>(n_tok * 2 * inter)?,
            expert_ids: drv.alloc_zeros::<u32>(n_tok * 2)?,
            expert_w_q15: drv.alloc_zeros::<i32>(n_tok * 2)?,
        });
    }

    // Shared transient activation & gradient buffers
    let mut d_tokens = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_targets = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_mask = drv.alloc_zeros::<u8>(n_tok)?;
    let mut d_spk = drv.alloc_zeros::<u8>(n_tok)?;
    let mut d_carriers = drv.alloc_zeros::<i32>(n_tok * d)?;
    let mut d_dcarrier = drv.alloc_zeros::<f32>(n_tok * d)?;
    let mut d_shared_dhid = drv.alloc_zeros::<f32>(n_tok * s_inter)?;
    let mut d_shared_din = drv.alloc_zeros::<f32>(n_tok * d)?;
    let mut d_final_act_pos = drv.alloc_zeros::<u64>(n_tok * wpr_d)?;
    let mut d_final_act_neg = drv.alloc_zeros::<u64>(n_tok * wpr_d)?;
    let mut d_pred_tok = drv.alloc_zeros::<u32>(n_tok)?;
    let mut d_accum_loss = drv.alloc_zeros::<f32>(5)?;

    let mut d_grad_shared_up = drv.alloc_zeros::<f32>(s_inter * d)?;
    let mut d_grad_shared_dn = drv.alloc_zeros::<f32>(d * s_inter)?;
    let mut d_grad_up = drv.alloc_zeros::<f32>(ne * inter * d)?;
    let mut d_grad_down = drv.alloc_zeros::<f32>(ne * d * inter)?;
    let mut d_grad_sh_out = drv.alloc_zeros::<f32>(d)?;
    let mut d_grad_sh_q = drv.alloc_zeros::<f32>(nh * SH_MODES * SPHERICAL_HARMONICS_L4)?;
    let mut d_grad_sh_k = drv.alloc_zeros::<f32>(nh * SH_MODES * SPHERICAL_HARMONICS_L4)?;

    // 4. Step 0 baseline on strictly held-out validation slice
    let eval_batches = if gcfg.smoke_test { 2 } else { 16 };
    let val_init = run_eval_pass(
        &drv,
        &kernels,
        cfg,
        s_inter,
        val_tokens,
        val_mask,
        eval_batches,
        gcfg.batch,
        gcfg.seq_len,
        &mut d_tokens,
        &mut d_targets,
        &mut d_mask,
        &mut d_spk,
        &mut d_carriers,
        &mut d_final_act_pos,
        &mut d_final_act_neg,
        &mut d_pred_tok,
        &mut d_accum_loss,
        &mut d_embed_q8,
        &mut gpu_blocks,
        &mut d_cent_pos,
        &mut d_cent_neg,
        &mut d_cent_scale,
        &mut d_cell_bias,
        &mut d_voc_pos,
        &mut d_voc_neg,
        &mut d_voc_scale,
        &mut d_voc_bias,
    )?;
    println!(
        "[VAL step=   0] NLL={:.4} (cell={:.3} + wc={:.3}) | BPT={:.3} | est_BPB={:.3} | E8_Top2_Hit={:.1}% | Serve_Top1={:.2}%",
        val_init.nll,
        val_init.cell_nll,
        val_init.within_cell_nll,
        val_init.bpt,
        val_init.bpt / avg_bytes_per_tok,
        val_init.top2_cell_hit_pct,
        val_init.top1_tok_acc_pct
    );

    // 5. Native RTX 4090 Training Loop (AdamW + Linear Warmup + Cosine Decay)
    let mut h_in = vec![0u16; n_tok];
    let mut h_tgt = vec![0u16; n_tok];
    let mut h_msk = vec![0u8; n_tok];
    let mut h_spk = vec![0u8; n_tok];

    let mut n_i32 = n_tok as i32;
    let mut b_i32 = gcfg.batch as i32;
    let mut t_i32 = gcfg.seq_len as i32;
    let mut d_i32 = d as i32;
    let mut nh_i32 = nh as i32;
    let mut ne_i32 = ne as i32;
    let mut sinter_i32 = s_inter as i32;
    let mut inter_i32 = inter as i32;
    let mut vocab_i32 = vocab as i32;
    let mut e8_i32 = E8_CELLS as i32;
    let mut up_total_rows = (ne * inter) as i32;
    let mut down_total_rows = (ne * d) as i32;
    let mut sh_out_len_i32 = d as i32;
    let mut sh_kq_len_i32 = (nh * SH_MODES * SPHERICAL_HARMONICS_L4) as i32;
    let mut emb_len_i32 = (vocab * d) as i32;

    let t_train_start = Instant::now();
    let mut last_log_time = Instant::now();
    let mut last_log_step = 0usize;
    let mut cursor = 0usize;
    let mut first_train_nll = None;
    let mut last_train_nll = val_init.nll;
    let mut last_val = val_init;
    let warmup_steps = (gcfg.steps / 20).clamp(5, 100);
    let log_every = if gcfg.smoke_test { 5 } else { 100 };

    for step in 1..=gcfg.steps {
        fill_batch_from_slice(
            train_tokens,
            train_mask,
            cursor,
            gcfg.batch,
            gcfg.seq_len,
            &mut h_in,
            &mut h_tgt,
            &mut h_msk,
            &mut h_spk,
        );
        cursor = (cursor + n_tok) % train_tokens.len().saturating_sub(gcfg.seq_len + 2).max(1);
        let active_tokens = h_msk.iter().filter(|&&m| m != 0).count().max(1);

        drv.htod_copy_into(&h_in, &mut d_tokens)?;
        drv.htod_copy_into(&h_tgt, &mut d_targets)?;
        drv.htod_copy_into(&h_msk, &mut d_mask)?;
        drv.htod_copy_into(&h_spk, &mut d_spk)?;
        drv.zero_buf(&mut d_accum_loss)?;
        drv.zero_buf(&mut d_grad_cent)?;
        drv.zero_buf(&mut d_grad_cell_bias)?;
        drv.zero_buf(&mut d_grad_voc)?;
        drv.zero_buf(&mut d_grad_voc_bias)?;
        drv.zero_buf(&mut d_grad_embed)?;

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
            drv.launch(
                kernels.embed_fwd,
                (n_tok as u32, 1, 1),
                (d.min(256) as u32, 1, 1),
                0,
                &mut emb_params,
            )?;
        }

        for gb in gpu_blocks.iter_mut() {
            drv.zero_buf(&mut gb.expert_hits)?;
            let mut hopf_params = [
                d_carriers.as_param(),
                d_spk.as_param(),
                gb.w_rotor.as_param(),
                gb.w_sh_k.as_param(),
                gb.w_sh_q.as_param(),
                gb.w_sh_out.as_param(),
                gb.router_bias.as_param(),
                gb.saved_normed.as_param(),
                gb.saved_kq_sh.as_param(),
                gb.saved_sh_basis.as_param(),
                gb.saved_hmem.as_param(),
                gb.expert_ids.as_param(),
                gb.expert_w_q15.as_param(),
                gb.expert_hits.as_param(),
                arg_ptr(&mut b_i32),
                arg_ptr(&mut t_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut nh_i32),
                arg_ptr(&mut ne_i32),
            ];
            unsafe {
                drv.launch(
                    kernels.hopf_sh_fwd,
                    (gcfg.batch as u32, 1, 1),
                    (d as u32, 1, 1),
                    0,
                    &mut hopf_params,
                )?;
            }

            let mut pack_params = [
                d_carriers.as_param(),
                gb.saved_act_pos.as_param(),
                gb.saved_act_neg.as_param(),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
            ];
            unsafe {
                drv.launch(
                    kernels.pack_rms,
                    (n_tok as u32, 1, 1),
                    (d as u32, 1, 1),
                    0,
                    &mut pack_params,
                )?;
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
                d_carriers.as_param(),
                gb.saved_shared_hidden.as_param(),
                gb.saved_hidden.as_param(),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut sinter_i32),
                arg_ptr(&mut inter_i32),
            ];
            unsafe {
                drv.launch(
                    kernels.experts_fwd,
                    (n_tok as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut exp_params,
                )?;
            }
        }

        // --- FINAL PACK + E8 CSR READOUT FORWARD & BACKWARD ---
        let mut fpack_params = [
            d_carriers.as_param(),
            d_final_act_pos.as_param(),
            d_final_act_neg.as_param(),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
        ];
        unsafe {
            drv.launch(
                kernels.pack_rms,
                (n_tok as u32, 1, 1),
                (d as u32, 1, 1),
                0,
                &mut fpack_params,
            )?;
        }

        let mut ro_params = [
            d_final_act_pos.as_param(),
            d_final_act_neg.as_param(),
            d_targets.as_param(),
            d_mask.as_param(),
            d_cent_pos.as_param(),
            d_cent_neg.as_param(),
            d_cent_scale.as_param(),
            d_cell_bias.as_param(),
            d_voc_pos.as_param(),
            d_voc_neg.as_param(),
            d_voc_scale.as_param(),
            d_voc_bias.as_param(),
            d_dcarrier.as_param(),
            d_grad_cent.as_param(),
            d_grad_cell_bias.as_param(),
            d_grad_voc.as_param(),
            d_grad_voc_bias.as_param(),
            d_pred_tok.as_param(),
            d_accum_loss.as_param(),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut vocab_i32),
        ];
        unsafe {
            drv.launch(
                kernels.readout_fwd_bwd,
                (n_tok as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut ro_params,
            )?;
        }

        // Linear warmup + cosine schedule for AdamW
        let lr_step = if step <= warmup_steps {
            gcfg.lr * (step as f32) / (warmup_steps as f32)
        } else {
            let prog = ((step - warmup_steps) as f32) / ((gcfg.steps - warmup_steps).max(1) as f32);
            let cos_m = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            gcfg.lr * (0.1 + 0.9 * cos_m)
        };
        let mut lr_arg = lr_step;
        let mut lr_bias_arg = lr_step * 2.0;
        let mut inv_tok_arg = 1.0f32 / (active_tokens as f32);
        let mut wd_arg = 0.01f32;
        let mut wd_zero = 0.0f32;
        let mut bc1_inv = 1.0f32 / (1.0f32 - 0.9f32.powi(step as i32)).max(1e-6);
        let mut bc2_inv = 1.0f32 / (1.0f32 - 0.999f32.powi(step as i32)).max(1e-6);

        // Commit E8 centroids, vocab rows, and learned Q8 biases via sparse-safe AdamW
        let mut cent_ste_params = [
            d_cent_shadow.as_param(),
            d_cent_m.as_param(),
            d_cent_v.as_param(),
            d_grad_cent.as_param(),
            d_cent_pos.as_param(),
            d_cent_neg.as_param(),
            d_cent_scale.as_param(),
            arg_ptr(&mut e8_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut lr_arg),
            arg_ptr(&mut inv_tok_arg),
            arg_ptr(&mut wd_arg),
            arg_ptr(&mut bc1_inv),
            arg_ptr(&mut bc2_inv),
        ];
        unsafe {
            drv.launch(
                kernels.adamw_ste_2bit,
                (E8_CELLS as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut cent_ste_params,
            )?;
        }

        let mut voc_ste_params = [
            d_voc_shadow.as_param(),
            d_voc_m.as_param(),
            d_voc_v.as_param(),
            d_grad_voc.as_param(),
            d_voc_pos.as_param(),
            d_voc_neg.as_param(),
            d_voc_scale.as_param(),
            arg_ptr(&mut vocab_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut lr_arg),
            arg_ptr(&mut inv_tok_arg),
            arg_ptr(&mut wd_arg),
            arg_ptr(&mut bc1_inv),
            arg_ptr(&mut bc2_inv),
        ];
        unsafe {
            drv.launch(
                kernels.adamw_ste_2bit,
                (vocab as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut voc_ste_params,
            )?;
        }

        let mut sc_bias = 16.0f32;
        let mut max_bias = 256i32;
        let mut cb_params = [
            d_cell_bias_shadow.as_param(),
            d_cell_bias_m.as_param(),
            d_cell_bias_v.as_param(),
            d_grad_cell_bias.as_param(),
            d_cell_bias.as_param(),
            arg_ptr(&mut e8_i32),
            arg_ptr(&mut lr_bias_arg),
            arg_ptr(&mut inv_tok_arg),
            arg_ptr(&mut wd_zero),
            arg_ptr(&mut bc1_inv),
            arg_ptr(&mut bc2_inv),
            arg_ptr(&mut sc_bias),
            arg_ptr(&mut max_bias),
        ];
        unsafe {
            drv.launch(kernels.adamw_i16, (1, 1, 1), (256, 1, 1), 0, &mut cb_params)?;
        }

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
            drv.launch(
                kernels.adamw_i16,
                (((vocab + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut vb_params,
            )?;
        }

        // --- REVERSE BACKPROP THROUGH GEOMETRIC BLOCKS ---
        for gb in gpu_blocks.iter_mut().rev() {
            drv.zero_buf(&mut d_grad_up)?;
            drv.zero_buf(&mut d_grad_down)?;
            drv.zero_buf(&mut d_grad_sh_out)?;
            drv.zero_buf(&mut d_grad_sh_q)?;
            drv.zero_buf(&mut d_grad_sh_k)?;

            // 1. Always-on Shared Expert backward (ZERO atomic contention!)
            let mut sh_dc_params = [
                gb.saved_shared_hidden.as_param(),
                gb.shared_up_pos.as_param(),
                gb.shared_up_neg.as_param(),
                gb.shared_up_scale.as_param(),
                gb.shared_dn_pos.as_param(),
                gb.shared_dn_neg.as_param(),
                gb.shared_dn_scale.as_param(),
                d_dcarrier.as_param(),
                d_shared_dhid.as_param(),
                d_shared_din.as_param(),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut sinter_i32),
            ];
            unsafe {
                drv.launch(
                    kernels.shared_bwd_dcarrier,
                    (n_tok as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut sh_dc_params,
                )?;
            }

            let mut sh_gu_params = [
                d_shared_dhid.as_param(),
                gb.saved_act_pos.as_param(),
                gb.saved_act_neg.as_param(),
                d_grad_shared_up.as_param(),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut sinter_i32),
            ];
            unsafe {
                drv.launch(
                    kernels.shared_grad_up,
                    (s_inter as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut sh_gu_params,
                )?;
            }

            let mut sh_gd_params = [
                d_dcarrier.as_param(),
                gb.saved_shared_hidden.as_param(),
                d_grad_shared_dn.as_param(),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut sinter_i32),
            ];
            unsafe {
                drv.launch(
                    kernels.shared_grad_down,
                    (d as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut sh_gd_params,
                )?;
            }

            // 2. Sparse Top-2 H4 Experts backward + residual merge with d_shared_din
            let mut ebwd_params = [
                gb.saved_act_pos.as_param(),
                gb.saved_act_neg.as_param(),
                gb.saved_hidden.as_param(),
                gb.expert_ids.as_param(),
                gb.expert_w_q15.as_param(),
                gb.up_pos.as_param(),
                gb.up_neg.as_param(),
                gb.up_scale.as_param(),
                gb.down_pos.as_param(),
                gb.down_neg.as_param(),
                gb.down_scale.as_param(),
                d_shared_din.as_param(),
                d_dcarrier.as_param(),
                d_grad_up.as_param(),
                d_grad_down.as_param(),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut inter_i32),
            ];
            unsafe {
                drv.launch(
                    kernels.experts_bwd,
                    (n_tok as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut ebwd_params,
                )?;
            }

            // Commit Shared Expert (AdamW + AbsMean 2-bit)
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
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut wd_arg),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
            ];
            unsafe {
                drv.launch(
                    kernels.adamw_ste_2bit,
                    (s_inter as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut sh_up_ste,
                )?;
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
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut wd_arg),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
            ];
            unsafe {
                drv.launch(
                    kernels.adamw_ste_2bit,
                    (d as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut sh_dn_ste,
                )?;
            }

            // Commit H4 120-Icosian Experts (sparse-safe AdamW: skips untouched rows!)
            let mut inv_exp_tok = ((ne as f32) / 2.0) / (active_tokens as f32);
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
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_exp_tok),
                arg_ptr(&mut wd_arg),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
            ];
            unsafe {
                drv.launch(
                    kernels.adamw_ste_2bit,
                    (up_total_rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut up_ste_params,
                )?;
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
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_exp_tok),
                arg_ptr(&mut wd_arg),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
            ];
            unsafe {
                drv.launch(
                    kernels.adamw_ste_2bit,
                    (down_total_rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut dn_ste_params,
                )?;
            }

            // 3. Exact BPTT through L=4 Spherical Harmonic associative memory mixer
            let mut sh_bwd_params = [
                gb.saved_normed.as_param(),
                gb.saved_kq_sh.as_param(),
                gb.saved_sh_basis.as_param(),
                gb.saved_hmem.as_param(),
                gb.w_sh_out.as_param(),
                d_dcarrier.as_param(),
                d_grad_sh_out.as_param(),
                d_grad_sh_q.as_param(),
                d_grad_sh_k.as_param(),
                arg_ptr(&mut b_i32),
                arg_ptr(&mut t_i32),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut nh_i32),
            ];
            unsafe {
                drv.launch(
                    kernels.hopf_sh_bwd,
                    (gcfg.batch as u32, 1, 1),
                    (d.min(256) as u32, 1, 1),
                    0,
                    &mut sh_bwd_params,
                )?;
            }

            let mut sc_q10 = 1024.0f32;
            let mut max_q10 = 2048i32;
            let mut sho_params = [
                gb.w_sh_out_shadow.as_param(),
                gb.w_sh_out_m.as_param(),
                gb.w_sh_out_v.as_param(),
                d_grad_sh_out.as_param(),
                gb.w_sh_out.as_param(),
                arg_ptr(&mut sh_out_len_i32),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut wd_arg),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
                arg_ptr(&mut sc_q10),
                arg_ptr(&mut max_q10),
            ];
            unsafe {
                drv.launch(
                    kernels.adamw_i16,
                    (((d + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut sho_params,
                )?;
            }

            let mut sc_q12 = 4096.0f32;
            let mut max_q12 = 8192i32;
            let sh_grid = (((sh_kq_len_i32 as usize) + 255) / 256) as u32;
            let mut shq_params = [
                gb.w_sh_q_shadow.as_param(),
                gb.w_sh_q_m.as_param(),
                gb.w_sh_q_v.as_param(),
                d_grad_sh_q.as_param(),
                gb.w_sh_q.as_param(),
                arg_ptr(&mut sh_kq_len_i32),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut wd_arg),
                arg_ptr(&mut bc1_inv),
                arg_ptr(&mut bc2_inv),
                arg_ptr(&mut sc_q12),
                arg_ptr(&mut max_q12),
            ];
            unsafe {
                drv.launch(kernels.adamw_i16, (sh_grid, 1, 1), (256, 1, 1), 0, &mut shq_params)?;
            }

            let mut shk_params = [
                gb.w_sh_k_shadow.as_param(),
                gb.w_sh_k_m.as_param(),
                gb.w_sh_k_v.as_param(),
                d_grad_sh_k.as_param(),
                gb.w_sh_k.as_param(),
                arg_ptr(&mut sh_kq_len_i32),
                arg_ptr(&mut lr_arg),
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
        }

        // --- EMBEDDING BACKWARD + SPARSE-SAFE ADAMW COMMIT ---
        let mut ebwd_sc_params = [
            d_tokens.as_param(),
            d_dcarrier.as_param(),
            d_grad_embed.as_param(),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut vocab_i32),
        ];
        unsafe {
            drv.launch(
                kernels.embed_bwd,
                (n_tok as u32, 1, 1),
                (d.min(256) as u32, 1, 1),
                0,
                &mut ebwd_sc_params,
            )?;
        }

        let mut sc_q8 = 256.0f32;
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
            drv.launch(
                kernels.adamw_i16,
                ((((vocab * d) + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut emb_commit_params,
            )?;
        }

        // Auxiliary-loss-free H4 load balancing every 20 steps
        if step % 20 == 0 || step == 1 {
            drv.synchronize()?;
            let target_hits = ((n_tok * 2) as f32) / (ne as f32);
            let mut total_alive = 0usize;
            for gb in gpu_blocks.iter_mut() {
                let hits = drv.dtoh_copy(&gb.expert_hits)?;
                let mut alive = 0usize;
                for e in 0..ne {
                    let h = hits[e] as f32;
                    if h > 0.0 {
                        alive += 1;
                    }
                    let delta = if h > target_hits * 1.15 {
                        -8i32
                    } else if h < target_hits * 0.85 {
                        8i32
                    } else {
                        0i32
                    };
                    gb.router_bias_host[e] =
                        ((gb.router_bias_host[e] as i32) + delta).clamp(-1024, 1024) as i16;
                }
                total_alive += alive;
                drv.htod_copy_into(&gb.router_bias_host, &mut gb.router_bias)?;
            }

            if step == 1 || step % log_every == 0 || step == gcfg.steps {
                let acc = drv.dtoh_copy(&d_accum_loss)?;
                let cnt = (acc[2] as f64).max(1.0);
                let cell_nll = (acc[0] as f64) / cnt;
                let wc_nll = (acc[1] as f64) / cnt;
                let nll = cell_nll + wc_nll;
                if !nll.is_finite() {
                    return Err(format!("NaN/Inf loss detected at step {step}!").into());
                }
                if first_train_nll.is_none() {
                    first_train_nll = Some(nll);
                }
                last_train_nll = nll;
                let dt = last_log_time.elapsed().as_secs_f64().max(1e-6);
                let toks_since = (step - last_log_step).max(1) * n_tok;
                let tps = (toks_since as f64) / dt;
                last_log_time = Instant::now();
                last_log_step = step;
                let avg_alive = (total_alive as f64) / (nb as f64);
                println!(
                    "[TRAIN step={:4}/{}] NLL={:.4} (cell={:.3}+wc={:.3}) | BPT={:.3} | E8_Top2={:.1}% | Top1={:.2}% | H4_alive={:.1}/{} | lr={:.5} | {:.0} tok/s",
                    step,
                    gcfg.steps,
                    nll,
                    cell_nll,
                    wc_nll,
                    nll / LN_2,
                    (acc[3] as f64) * 100.0 / cnt,
                    (acc[4] as f64) * 100.0 / cnt,
                    avg_alive,
                    ne,
                    lr_step,
                    tps
                );
            }
        } else if step % log_every == 0 || step == gcfg.steps {
            drv.synchronize()?;
            let acc = drv.dtoh_copy(&d_accum_loss)?;
            let cnt = (acc[2] as f64).max(1.0);
            let nll = ((acc[0] + acc[1]) as f64) / cnt;
            if !nll.is_finite() {
                return Err(format!("NaN/Inf loss detected at step {step}!").into());
            }
            if first_train_nll.is_none() {
                first_train_nll = Some(nll);
            }
            last_train_nll = nll;
            println!(
                "[TRAIN step={:4}/{}] NLL={:.4} | BPT={:.3} | E8_Top2={:.1}% | Top1={:.2}%",
                step,
                gcfg.steps,
                nll,
                nll / LN_2,
                (acc[3] as f64) * 100.0 / cnt,
                (acc[4] as f64) * 100.0 / cnt
            );
        }

        if step % gcfg.eval_every == 0 || step == gcfg.steps {
            last_val = run_eval_pass(
                &drv,
                &kernels,
                cfg,
                s_inter,
                val_tokens,
                val_mask,
                eval_batches,
                gcfg.batch,
                gcfg.seq_len,
                &mut d_tokens,
                &mut d_targets,
                &mut d_mask,
                &mut d_spk,
                &mut d_carriers,
                &mut d_final_act_pos,
                &mut d_final_act_neg,
                &mut d_pred_tok,
                &mut d_accum_loss,
                &mut d_embed_q8,
                &mut gpu_blocks,
                &mut d_cent_pos,
                &mut d_cent_neg,
                &mut d_cent_scale,
                &mut d_cell_bias,
                &mut d_voc_pos,
                &mut d_voc_neg,
                &mut d_voc_scale,
                &mut d_voc_bias,
            )?;
            let val_bpb = last_val.bpt / avg_bytes_per_tok;
            println!(
                "[VAL   step={:4}/{}] NLL={:.4} (cell={:.3}+wc={:.3}) | BPT={:.3} | est_BPB={:.3} (vs Uni={:+.3}, Bi={:+.3}) | E8_Top2_Hit={:.1}% | Serve_Top1={:.2}% (n={:.0})",
                step,
                gcfg.steps,
                last_val.nll,
                last_val.cell_nll,
                last_val.within_cell_nll,
                last_val.bpt,
                val_bpb,
                val_bpb - ngram_base.unigram_bpb,
                val_bpb - ngram_base.bigram_bpb,
                last_val.top2_cell_hit_pct,
                last_val.top1_tok_acc_pct,
                last_val.count
            );
        }
    }

    let total_secs = t_train_start.elapsed().as_secs_f64().max(1e-6);
    let total_trained_tokens = gcfg.steps * n_tok;
    let avg_train_tps = (total_trained_tokens as f64) / total_secs;
    println!(
        "[DONE TRAIN] {} steps ({:.2}M tokens) in {:.1}s ({:.0} train tok/s) | train NLL {:.4} -> {:.4} | val NLL {:.4} -> {:.4}",
        gcfg.steps,
        (total_trained_tokens as f64) / 1e6,
        total_secs,
        avg_train_tps,
        first_train_nll.unwrap_or(val_init.nll),
        last_train_nll,
        val_init.nll,
        last_val.nll
    );

    // 6. Export trained UORL v3 `.uor-lut`, reload from disk, and assert FULL-MODEL GPU == CPU bit-exact parity!
    let final_bpb = last_val.bpt / avg_bytes_per_tok;
    let val_bpb_x1000 = (final_bpb * 1000.0).round().clamp(0.0, 65000.0) as u32;
    let mut exported = download_model_from_gpu(
        &drv,
        cfg,
        s_inter,
        &d_embed_q8,
        &gpu_blocks,
        &d_cent_pos,
        &d_cent_neg,
        &d_cent_scale,
        &d_cell_bias,
        &d_voc_pos,
        &d_voc_neg,
        &d_voc_scale,
        &d_voc_bias,
        gcfg.steps as u32,
        val_bpb_x1000,
        0,
    )?;

    let bytes_written = exported.save_file(&gcfg.out_path)?;
    let reloaded = UorlV2Model::load_file(&gcfg.out_path)?;
    let parity_checksum = verify_full_model_gpu_cpu_parity(
        &drv,
        &kernels,
        cfg,
        s_inter,
        &reloaded,
        &mut d_embed_q8,
        &mut gpu_blocks,
        &mut d_cent_pos,
        &mut d_cent_neg,
        &mut d_cent_scale,
        &mut d_cell_bias,
        &mut d_voc_pos,
        &mut d_voc_neg,
        &mut d_voc_scale,
        &mut d_voc_bias,
    )?;

    exported.header.parity_checksum = parity_checksum;
    let final_bytes = exported.save_file(&gcfg.out_path)?;
    println!(
        "[FULL-MODEL PARITY] GPU == CPU == Disk-Reloaded UORL v3 `.uor-lut`: BIT-EXACT (0 diffs across 32 tokens x {} dims) | checksum=0x{:016x} | size={:.2} MB ({} bytes)",
        d,
        parity_checksum,
        (final_bytes as f64) / (1024.0 * 1024.0),
        bytes_written
    );

    // 7. HARD RUNG 1 GATE: Associative Recall (64..4,096 tok) + Zero Cross-Speaker Leakage
    let rung1 = run_rung1_recall_suite(&reloaded);
    print!("[RUNG 1 RECALL] ");
    for r in &rung1 {
        print!(
            "L={}: {:.0}% (asst={:.0}%, leaks={}, U1_ok={}) | ",
            r.seq_len, r.recall_pct, r.assistant_recall_pct, r.cross_speaker_leaks, r.u1_isolation_ok
        );
    }
    println!();
    for r in &rung1 {
        if r.recall_pct < 100.0 || !r.u1_isolation_ok || r.cross_speaker_leaks > 0 {
            return Err(format!(
                "HARD GATE FAILURE (RUNG 1): L={} recall={:.0}% asst_recall={:.0}% leaks={} U1_ok={}",
                r.seq_len,
                r.recall_pct,
                r.assistant_recall_pct,
                r.cross_speaker_leaks,
                r.u1_isolation_ok
            )
            .into());
        }
    }
    println!("[RUNG 1 HARD GATE] PASS (100% recall & 0 cross-speaker leaks at 64, 256, 1024, 4096 tokens!)");

    // 8. Clean autoregressive text samples from held-out validation prompt (Greedy + Rep-Penalty)
    let prompt_len = 24usize.min(val_tokens.len());
    let prompt_ids: Vec<u32> = val_tokens[..prompt_len].iter().map(|&t| t as u32).collect();

    let mut greedy_state = UorlV2State::new(&reloaded.header);
    let mut next_tok = 0u32;
    for &pt in &prompt_ids {
        let (pred, _, _) = forward_step_exact(&reloaded, &mut greedy_state, pt, SpeakerPhase::User, true);
        next_tok = pred;
    }
    let mut greedy_ids = Vec::with_capacity(48);
    for _ in 0..48 {
        greedy_ids.push(next_tok);
        let (pred, _, _) =
            forward_step_exact(&reloaded, &mut greedy_state, next_tok, SpeakerPhase::Assistant, true);
        next_tok = pred;
    }

    let mut rep_state = UorlV2State::new(&reloaded.header);
    let mut r_next = 0u32;
    let mut recent: Vec<u32> = Vec::with_capacity(64);
    for &pt in &prompt_ids {
        let (pred, _, _) = forward_step_exact(&reloaded, &mut rep_state, pt, SpeakerPhase::User, true);
        recent.push(pt);
        r_next = pred;
    }
    let mut rep_ids = Vec::with_capacity(48);
    for _ in 0..48 {
        rep_ids.push(r_next);
        recent.push(r_next);
        let win_start = recent.len().saturating_sub(24);
        let (pred, _, _) = forward_step_with_rep_penalty(
            &reloaded,
            &mut rep_state,
            r_next,
            SpeakerPhase::Assistant,
            true,
            &recent[win_start..],
            32,
        );
        r_next = pred;
    }

    if let Some(ref dec) = decoder {
        println!("[SAMPLE PROMPT]  {}", dec.decode(&prompt_ids).replace('\n', "\\n"));
        println!("[SAMPLE GREEDY]  {}", dec.decode(&greedy_ids).replace('\n', "\\n"));
        println!("[SAMPLE REP-PEN] {}", dec.decode(&rep_ids).replace('\n', "\\n"));
    } else {
        println!("[SAMPLE GREEDY IDS]  {:?}", &greedy_ids[..greedy_ids.len().min(24)]);
        println!("[SAMPLE REP-PEN IDS] {:?}", &rep_ids[..rep_ids.len().min(24)]);
    }

    if gcfg.smoke_test {
        if last_val.nll > val_init.nll + 0.25 {
            return Err(format!(
                "SMOKE-TEST WARNING: validation NLL did not stay bounded/improve ({:.4} -> {:.4})",
                val_init.nll, last_val.nll
            )
            .into());
        }
        println!(
            "GATE 1 SMOKE-TEST PASS | tier={} | val_NLL {:.4} -> {:.4} | rung1=100% | full_model_parity=BIT-EXACT | file={}",
            cfg.name, val_init.nll, last_val.nll, gcfg.out_path
        );
    } else {
        println!(
            "GATE 1 COMPLETE | tier={} | val_NLL={:.4} | val_BPT={:.3} | est_BPB={:.3} (Uni={:.3}, Bi={:.3}) | E8_Top2_Hit={:.1}% | Serve_Top1={:.2}% | rung1=100% | parity=0x{:016x} | file={}",
            cfg.name,
            last_val.nll,
            last_val.bpt,
            final_bpb,
            ngram_base.unigram_bpb,
            ngram_base.bigram_bpb,
            last_val.top2_cell_hit_pct,
            last_val.top1_tok_acc_pct,
            parity_checksum,
            gcfg.out_path
        );
    }

    Ok(())
}
