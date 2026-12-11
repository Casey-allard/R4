//! Gate 1 Pure Rust + CUDA SM_89 Native Trainer & Full-Model Parity Verifier.
//!
//! Zero Python. Zero PyTorch. Zero `cudarc`. Zero NVRTC. Zero external crates.
//! - Trains directly on `UORT` v1 binary streams (`slice256m/tokens.u16` + `response_mask.u8`)
//! - Strict held-out validation on the final 2,000,000 tokens (never seen during training)
//! - Exact normalized factorized full-vocab cross-entropy:
//!     NLL = -log P(E8_cell | x) - log P(target_tok | E8_cell, x)
//! - Auxiliary-loss-free H4 120-Icosian expert load balancing (`router_bias`)
//! - Exports full UORL v2 `.uor-lut` weights, reloads from disk, and asserts
//!   100% FULL-MODEL END-TO-END GPU == CPU BIT-EXACT PARITY (0 diffs on tokens & carriers)
//! - Runs Rung 1 (64, 256, 1024, 4096 tokens) associative recall + U(1) speaker-phase isolation
//! - Generates decoded text continuation from a held-out validation prompt

use crate::cuda_driver::{CUdeviceptr, CUfunction, CudaDriver, DeviceBuf};
use std::f64::consts::LN_2;
use std::ffi::c_void;
use std::time::Instant;
use uor_r4_core::model::{
    forward_step_exact, run_rung1_recall_suite, SimpleVocabDecoder, UorlV2Header, UorlV2Model,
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
    w_sh_k_mom: DeviceBuf<'a, f32>,
    w_sh_q: DeviceBuf<'a, i16>,
    w_sh_q_shadow: DeviceBuf<'a, f32>,
    w_sh_q_mom: DeviceBuf<'a, f32>,
    w_sh_out: DeviceBuf<'a, i16>,
    w_sh_out_shadow: DeviceBuf<'a, f32>,
    w_sh_out_mom: DeviceBuf<'a, f32>,
    router_bias: DeviceBuf<'a, i16>,
    router_bias_host: Vec<i16>,
    expert_hits: DeviceBuf<'a, u32>,

    up_pos: DeviceBuf<'a, u64>,
    up_neg: DeviceBuf<'a, u64>,
    up_scale: DeviceBuf<'a, i16>,
    up_shadow: DeviceBuf<'a, f32>,
    up_mom: DeviceBuf<'a, f32>,

    down_pos: DeviceBuf<'a, u64>,
    down_neg: DeviceBuf<'a, u64>,
    down_scale: DeviceBuf<'a, i16>,
    down_shadow: DeviceBuf<'a, f32>,
    down_mom: DeviceBuf<'a, f32>,

    // Per-block forward activations saved for exact BPTT / STE backward
    saved_normed: DeviceBuf<'a, i32>,
    saved_kq_sh: DeviceBuf<'a, i16>,
    saved_sh_basis: DeviceBuf<'a, i16>,
    saved_hmem: DeviceBuf<'a, i16>,
    saved_act_pos: DeviceBuf<'a, u64>,
    saved_act_neg: DeviceBuf<'a, u64>,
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
    experts_bwd: CUfunction,
    hopf_sh_bwd: CUfunction,
    ste_commit_2bit: CUfunction,
    embed_bwd: CUfunction,
    sgd_commit_i16: CUfunction,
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
        // Spread sequences cleanly across the slice using golden-ratio stride for decorrelation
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
            // Use response mask as natural User (0) / Assistant (1) U(1) speaker phase
            out_spk[dst_base + t] = if m != 0 { 1 } else { 0 };
        }
    }
}

fn build_synthetic_smoke_dataset(vocab_size: usize, total_len: usize) -> UortDataset {
    let mut tokens = Vec::with_capacity(total_len);
    let mut mask = vec![1u8; total_len];
    // Structured repeating motifs + induction pairs so smoke-test loss must drop cleanly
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

fn download_model_from_gpu(
    drv: &CudaDriver,
    cfg: TierConfig,
    d_embed_q8: &DeviceBuf<'_, i16>,
    gpu_blocks: &[GpuBlock<'_>],
    d_cent_pos: &DeviceBuf<'_, u64>,
    d_cent_neg: &DeviceBuf<'_, u64>,
    d_cent_scale: &DeviceBuf<'_, i16>,
    d_voc_pos: &DeviceBuf<'_, u64>,
    d_voc_neg: &DeviceBuf<'_, u64>,
    d_voc_scale: &DeviceBuf<'_, i16>,
    train_steps: u32,
    val_bpb_x1000: u32,
    parity_checksum: u64,
) -> Result<UorlV2Model, String> {
    let d = cfg.d_model;
    let inter = cfg.expert_inter;
    let ne = cfg.num_experts;
    let wpr_d = d / 64;
    let wpr_h = inter / 64;

    let embed_q8 = drv.dtoh_copy(d_embed_q8)?;
    let mut blocks = Vec::with_capacity(cfg.num_blocks);

    for gb in gpu_blocks {
        let w_rotor = drv.dtoh_copy(&gb.w_rotor)?;
        let w_sh_k = drv.dtoh_copy(&gb.w_sh_k)?;
        let w_sh_q = drv.dtoh_copy(&gb.w_sh_q)?;
        let w_sh_out = drv.dtoh_copy(&gb.w_sh_out)?;
        let router_bias = drv.dtoh_copy(&gb.router_bias)?;

        let up_pos_all = drv.dtoh_copy(&gb.up_pos)?;
        let up_neg_all = drv.dtoh_copy(&gb.up_neg)?;
        let up_scale_all = drv.dtoh_copy(&gb.up_scale)?;
        let down_pos_all = drv.dtoh_copy(&gb.down_pos)?;
        let down_neg_all = drv.dtoh_copy(&gb.down_neg)?;
        let down_scale_all = drv.dtoh_copy(&gb.down_scale)?;

        let mut experts_up = Vec::with_capacity(ne);
        let mut experts_down = Vec::with_capacity(ne);
        let up_words = inter * wpr_d;
        let down_words = d * wpr_h;
        for e in 0..ne {
            experts_up.push(TernaryBitPlaneMatrix {
                rows: inter,
                cols: d,
                words_per_row: wpr_d,
                pos_bits: up_pos_all[e * up_words..(e + 1) * up_words].to_vec(),
                neg_bits: up_neg_all[e * up_words..(e + 1) * up_words].to_vec(),
                row_scale_q15: up_scale_all[e * inter..(e + 1) * inter].to_vec(),
            });
            experts_down.push(TernaryBitPlaneMatrix {
                rows: d,
                cols: inter,
                words_per_row: wpr_h,
                pos_bits: down_pos_all[e * down_words..(e + 1) * down_words].to_vec(),
                neg_bits: down_neg_all[e * down_words..(e + 1) * down_words].to_vec(),
                row_scale_q15: down_scale_all[e * d..(e + 1) * d].to_vec(),
            });
        }
        blocks.push(uor_r4_core::model::LearnedBlock {
            w_rotor,
            w_sh_k,
            w_sh_q,
            w_sh_out,
            router_bias,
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

    Ok(UorlV2Model {
        header: UorlV2Header::from_config(&cfg, train_steps, val_bpb_x1000, parity_checksum),
        embed_q8,
        blocks,
        cell_centroids,
        vocab_rows,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_eval_pass(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    cfg: TierConfig,
    tokens: &[u16],
    mask: &[u8],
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
    d_voc_pos: &mut DeviceBuf<'_, u64>,
    d_voc_neg: &mut DeviceBuf<'_, u64>,
    d_voc_scale: &mut DeviceBuf<'_, i16>,
) -> Result<EvalMetrics, String> {
    let n_tok = b_size * seq_len;
    let mut h_in = vec![0u16; n_tok];
    let mut h_tgt = vec![0u16; n_tok];
    let mut h_mask = vec![1u8; n_tok];
    let mut h_spk = vec![0u8; n_tok];

    drv.zero_buf(d_accum_loss)?;

    let mut n_i32 = n_tok as i32;
    let mut b_i32 = b_size as i32;
    let mut t_i32 = seq_len as i32;
    let mut d_i32 = cfg.d_model as i32;
    let mut nh_i32 = cfg.num_heads as i32;
    let mut ne_i32 = cfg.num_experts as i32;
    let mut inter_i32 = cfg.expert_inter as i32;
    let mut vocab_i32 = cfg.vocab_size as i32;
    let null_ptr: CUdeviceptr = 0;

    for eb in 0..eval_batches {
        fill_batch_from_slice(
            tokens,
            mask,
            eb * n_tok,
            b_size,
            seq_len,
            &mut h_in,
            &mut h_tgt,
            &mut h_mask,
            &mut h_spk,
        );
        drv.htod_copy_into(&h_in, d_tokens)?;
        drv.htod_copy_into(&h_tgt, d_targets)?;
        drv.htod_copy_into(&h_mask, d_mask)?;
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
                gb.up_pos.as_param(),
                gb.up_neg.as_param(),
                gb.up_scale.as_param(),
                gb.down_pos.as_param(),
                gb.down_neg.as_param(),
                gb.down_scale.as_param(),
                d_carriers.as_param(),
                null_param(&null_ptr),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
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
            d_voc_pos.as_param(),
            d_voc_neg.as_param(),
            d_voc_scale.as_param(),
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

/// Full-model end-to-end GPU vs CPU bit-exact parity verification on trained weights!
#[allow(clippy::too_many_arguments)]
fn verify_full_model_gpu_cpu_parity(
    drv: &CudaDriver,
    k: &Gate1Kernels,
    cfg: TierConfig,
    reloaded_cpu_model: &UorlV2Model,
    d_embed_q8: &mut DeviceBuf<'_, i16>,
    gpu_blocks: &mut [GpuBlock<'_>],
    d_cent_pos: &mut DeviceBuf<'_, u64>,
    d_cent_neg: &mut DeviceBuf<'_, u64>,
    d_cent_scale: &mut DeviceBuf<'_, i16>,
    d_voc_pos: &mut DeviceBuf<'_, u64>,
    d_voc_neg: &mut DeviceBuf<'_, u64>,
    d_voc_scale: &mut DeviceBuf<'_, i16>,
) -> Result<u64, String> {
    let t_len = 32usize;
    let d = cfg.d_model;
    let wpr_d = d / 64;

    let test_tokens: Vec<u16> = (0..t_len)
        .map(|i| ((i * 173 + 29) % cfg.vocab_size) as u16)
        .collect();
    let test_targets: Vec<u16> = (0..t_len)
        .map(|i| (((i + 1) * 173 + 29) % cfg.vocab_size) as u16)
        .collect();
    let test_mask = vec![1u8; t_len];
    let test_spk: Vec<u8> = (0..t_len).map(|i| (i & 1) as u8).collect();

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
    let null_ptr: CUdeviceptr = 0;

    let mut n_i32 = t_len as i32;
    let mut b_i32 = 1i32;
    let mut t_i32 = t_len as i32;
    let mut d_i32 = d as i32;
    let mut nh_i32 = cfg.num_heads as i32;
    let mut ne_i32 = cfg.num_experts as i32;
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
            gb.up_pos.as_param(),
            gb.up_neg.as_param(),
            gb.up_scale.as_param(),
            gb.down_pos.as_param(),
            gb.down_neg.as_param(),
            gb.down_scale.as_param(),
            d_carriers.as_param(),
            null_param(&null_ptr),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut d_i32),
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
        d_voc_pos.as_param(),
        d_voc_neg.as_param(),
        d_voc_scale.as_param(),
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

    // Now run exact CPU forward_step_exact on the disk-reloaded UorlV2Model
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
    let cfg = gcfg.tier;
    let d = cfg.d_model;
    let inter = cfg.expert_inter;
    let ne = cfg.num_experts;
    let nh = cfg.num_heads;
    let nb = cfg.num_blocks;
    let vocab = cfg.vocab_size;
    let wpr_d = d / 64;
    let n_tok = gcfg.batch * gcfg.seq_len;

    println!(
        "============================================================================\n\
         UOR-R4 Gate 1 Native Trainer (Pure Rust + CUDA SM_89, Zero Python/PyTorch)\n\
         Mode={} | Tier={} | blocks={} d={} inter={} experts={} top_k={} vocab={}\n\
         Batch={} x Seq={} ({} tok/step) | Steps={} | Peak LR={:.4} | Out={}\n\
         ============================================================================",
        if gcfg.smoke_test { "SMOKE-TEST" } else { "FULL GATE 1" },
        cfg.name,
        nb,
        d,
        inter,
        ne,
        cfg.top_k,
        vocab,
        gcfg.batch,
        gcfg.seq_len,
        n_tok,
        gcfg.steps,
        gcfg.lr,
        gcfg.out_path
    );

    // 1. Load dataset (strictly held-out validation split)
    let dataset = if gcfg.smoke_test && gcfg.tokens_path.is_none() {
        println!("[DATA] Using deterministic synthetic induction corpus for --smoke-test");
        build_synthetic_smoke_dataset(vocab, (n_tok * 4).max(32_768))
    } else {
        let tpath = gcfg
            .tokens_path
            .as_deref()
            .ok_or("Missing --tokens-path for Gate 1 training")?;
        let t_load = Instant::now();
        let ds = UortDataset::load(tpath, gcfg.mask_path.as_deref(), None)?;
        println!(
            "[DATA] Loaded UORT v1 stream: {} tokens (vocab={}) in {:.2}s",
            ds.tokens.len(),
            ds.vocab_size,
            t_load.elapsed().as_secs_f64()
        );
        ds
    };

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
                println!("[TOKENIZER] Loaded HF vocab decoder from {p}");
                Some(dec)
            }
            Err(e) => {
                println!("[TOKENIZER] Warning: could not load {p}: {e}");
                None
            }
        },
        None => None,
    };

    // Estimate exact bytes/token on the held-out val slice for honest BPB conversion
    let avg_bytes_per_tok = if let Some(ref dec) = decoder {
        let sample_n = 16_384.min(val_tokens.len());
        let sample_ids: Vec<u32> = val_tokens[..sample_n].iter().map(|&x| x as u32).collect();
        let decoded = dec.decode(&sample_ids);
        (decoded.len() as f64) / (sample_n.max(1) as f64)
    } else {
        2.5
    };

    // 2. Initialize CUDA Driver + load nvcc-compiled Gate 1 PTX
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    let kernels = Gate1Kernels {
        embed_fwd: drv.get_function(module, "embed_lookup_fwd_kernel")?,
        hopf_sh_fwd: drv.get_function(module, "hopf_sh_seq_fwd_kernel")?,
        pack_rms: drv.get_function(module, "pack_rms_bitplane_kernel")?,
        experts_fwd: drv.get_function(module, "h4_routed_experts_fwd_kernel")?,
        readout_fwd_bwd: drv.get_function(module, "e8_csr_readout_fwd_bwd_kernel")?,
        experts_bwd: drv.get_function(module, "h4_routed_experts_bwd_kernel")?,
        hopf_sh_bwd: drv.get_function(module, "hopf_sh_seq_bwd_kernel")?,
        ste_commit_2bit: drv.get_function(module, "ste_commit_2bit_kernel")?,
        embed_bwd: drv.get_function(module, "embed_bwd_scatter_kernel")?,
        sgd_commit_i16: drv.get_function(module, "sgd_commit_i16_kernel")?,
    };

    // 3. Allocate deterministic initial UorlV2Model and upload weights + FP32 shadows to RTX 4090
    let seed = if cfg.d_model == 512 {
        0x2026_1500_0001_u64
    } else {
        0x2026_0256_0001_u64
    };
    let init_model = UorlV2Model::new_deterministic(cfg, seed);

    let embed_shadow_init: Vec<f32> = init_model.embed_q8.iter().map(|&v| (v as f32) / 256.0).collect();
    let mut d_embed_q8 = drv.htod_copy(&init_model.embed_q8)?;
    let mut d_embed_shadow = drv.htod_copy(&embed_shadow_init)?;
    let mut d_embed_mom = drv.alloc_zeros::<f32>(vocab * d)?;
    let mut d_embed_grad = drv.alloc_zeros::<f32>(vocab * d)?;

    let cent_shadow_init = bitplane_to_shadow_f32(&init_model.cell_centroids);
    let mut d_cent_pos = drv.htod_copy(&init_model.cell_centroids.pos_bits)?;
    let mut d_cent_neg = drv.htod_copy(&init_model.cell_centroids.neg_bits)?;
    let mut d_cent_scale = drv.htod_copy(&init_model.cell_centroids.row_scale_q15)?;
    let mut d_cent_shadow = drv.htod_copy(&cent_shadow_init)?;
    let mut d_cent_mom = drv.alloc_zeros::<f32>(E8_CELLS * d)?;
    let mut d_cent_grad = drv.alloc_zeros::<f32>(E8_CELLS * d)?;

    let voc_shadow_init = bitplane_to_shadow_f32(&init_model.vocab_rows);
    let mut d_voc_pos = drv.htod_copy(&init_model.vocab_rows.pos_bits)?;
    let mut d_voc_neg = drv.htod_copy(&init_model.vocab_rows.neg_bits)?;
    let mut d_voc_scale = drv.htod_copy(&init_model.vocab_rows.row_scale_q15)?;
    let mut d_voc_shadow = drv.htod_copy(&voc_shadow_init)?;
    let mut d_voc_mom = drv.alloc_zeros::<f32>(vocab * d)?;
    let mut d_voc_grad = drv.alloc_zeros::<f32>(vocab * d)?;

    let mut gpu_blocks: Vec<GpuBlock<'_>> = Vec::with_capacity(nb);
    for blk in &init_model.blocks {
        let (up_p, up_n, up_s, up_sh) = flatten_experts_bitplane(&blk.experts_up);
        let (dn_p, dn_n, dn_s, dn_sh) = flatten_experts_bitplane(&blk.experts_down);
        let sh_k_f: Vec<f32> = blk.w_sh_k.iter().map(|&v| (v as f32) / 4096.0).collect();
        let sh_q_f: Vec<f32> = blk.w_sh_q.iter().map(|&v| (v as f32) / 4096.0).collect();
        let sh_o_f: Vec<f32> = blk.w_sh_out.iter().map(|&v| (v as f32) / 1024.0).collect();

        gpu_blocks.push(GpuBlock {
            w_rotor: drv.htod_copy(&blk.w_rotor)?,
            w_sh_k: drv.htod_copy(&blk.w_sh_k)?,
            w_sh_k_shadow: drv.htod_copy(&sh_k_f)?,
            w_sh_k_mom: drv.alloc_zeros::<f32>(sh_k_f.len())?,
            w_sh_q: drv.htod_copy(&blk.w_sh_q)?,
            w_sh_q_shadow: drv.htod_copy(&sh_q_f)?,
            w_sh_q_mom: drv.alloc_zeros::<f32>(sh_q_f.len())?,
            w_sh_out: drv.htod_copy(&blk.w_sh_out)?,
            w_sh_out_shadow: drv.htod_copy(&sh_o_f)?,
            w_sh_out_mom: drv.alloc_zeros::<f32>(sh_o_f.len())?,
            router_bias: drv.htod_copy(&blk.router_bias)?,
            router_bias_host: blk.router_bias.clone(),
            expert_hits: drv.alloc_zeros::<u32>(ne)?,

            up_pos: drv.htod_copy(&up_p)?,
            up_neg: drv.htod_copy(&up_n)?,
            up_scale: drv.htod_copy(&up_s)?,
            up_shadow: drv.htod_copy(&up_sh)?,
            up_mom: drv.alloc_zeros::<f32>(up_sh.len())?,

            down_pos: drv.htod_copy(&dn_p)?,
            down_neg: drv.htod_copy(&dn_n)?,
            down_scale: drv.htod_copy(&dn_s)?,
            down_shadow: drv.htod_copy(&dn_sh)?,
            down_mom: drv.alloc_zeros::<f32>(dn_sh.len())?,

            saved_normed: drv.alloc_zeros::<i32>(n_tok * d)?,
            saved_kq_sh: drv.alloc_zeros::<i16>(n_tok * nh * 16)?,
            saved_sh_basis: drv.alloc_zeros::<i16>(n_tok * SPHERICAL_HARMONICS_L4)?,
            saved_hmem: drv.alloc_zeros::<i16>(n_tok * d * SH_MODES)?,
            saved_act_pos: drv.alloc_zeros::<u64>(n_tok * wpr_d)?,
            saved_act_neg: drv.alloc_zeros::<u64>(n_tok * wpr_d)?,
            saved_hidden: drv.alloc_zeros::<i32>(n_tok * 2 * inter)?,
            expert_ids: drv.alloc_zeros::<u32>(n_tok * 2)?,
            expert_w_q15: drv.alloc_zeros::<i32>(n_tok * 2)?,
        });
    }

    // Reusable scratch buffers (1 block's expert grads at a time -> keeps VRAM well under 6 GB!)
    let mut d_tokens = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_targets = drv.alloc_zeros::<u16>(n_tok)?;
    let mut d_mask = drv.alloc_zeros::<u8>(n_tok)?;
    let mut d_spk = drv.alloc_zeros::<u8>(n_tok)?;
    let mut d_carriers = drv.alloc_zeros::<i32>(n_tok * d)?;
    let mut d_dcarrier = drv.alloc_zeros::<f32>(n_tok * d)?;
    let mut d_final_act_pos = drv.alloc_zeros::<u64>(n_tok * wpr_d)?;
    let mut d_final_act_neg = drv.alloc_zeros::<u64>(n_tok * wpr_d)?;
    let mut d_pred_tok = drv.alloc_zeros::<u32>(n_tok)?;
    let mut d_accum_loss = drv.alloc_zeros::<f32>(5)?;

    let mut d_grad_up = drv.alloc_zeros::<f32>(ne * inter * d)?;
    let mut d_grad_down = drv.alloc_zeros::<f32>(ne * d * inter)?;
    let mut d_grad_sh_out = drv.alloc_zeros::<f32>(d)?;
    let mut d_grad_sh_q = drv.alloc_zeros::<f32>(nh * SH_MODES * SPHERICAL_HARMONICS_L4)?;
    let mut d_grad_sh_k = drv.alloc_zeros::<f32>(nh * SH_MODES * SPHERICAL_HARMONICS_L4)?;

    // 4. Baseline (Step 0) strictly held-out validation BEFORE any gradient update
    let eval_batches = if gcfg.smoke_test { 2 } else { 8 };
    let val_init = run_eval_pass(
        &drv,
        &kernels,
        cfg,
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
        &mut d_voc_pos,
        &mut d_voc_neg,
        &mut d_voc_scale,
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

    // 5. Main Native Gate 1 Training Loop
    let mut h_in = vec![0u16; n_tok];
    let mut h_tgt = vec![0u16; n_tok];
    let mut h_mask = vec![1u8; n_tok];
    let mut h_spk = vec![0u8; n_tok];

    let mut n_i32 = n_tok as i32;
    let mut b_i32 = gcfg.batch as i32;
    let mut t_i32 = gcfg.seq_len as i32;
    let mut d_i32 = d as i32;
    let mut nh_i32 = nh as i32;
    let mut ne_i32 = ne as i32;
    let mut inter_i32 = inter as i32;
    let mut vocab_i32 = vocab as i32;
    let mut e8_cells_i32 = E8_CELLS as i32;
    let mut up_total_rows = (ne * inter) as i32;
    let mut down_total_rows = (ne * d) as i32;
    let mut embed_len_i32 = (vocab * d) as i32;
    let mut sh_out_len_i32 = d as i32;
    let mut sh_kq_len_i32 = (nh * SH_MODES * SPHERICAL_HARMONICS_L4) as i32;

    let mut last_val = val_init;
    let mut first_train_nll: Option<f64> = None;
    let mut last_train_nll = val_init.nll;
    let t_train_start = Instant::now();
    let mut last_log_time = Instant::now();
    let mut tokens_since_log = 0usize;

    for step in 1..=gcfg.steps {
        // Cosine LR schedule with 5% linear warmup
        let warmup = (gcfg.steps / 20).max(2);
        let lr_now = if step <= warmup {
            gcfg.lr * (step as f32) / (warmup as f32)
        } else {
            let prog = ((step - warmup) as f64) / ((gcfg.steps - warmup).max(1) as f64);
            let cos_mul = 0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
            gcfg.lr * (cos_mul as f32)
        };

        fill_batch_from_slice(
            train_tokens,
            train_mask,
            step.wrapping_mul(n_tok),
            gcfg.batch,
            gcfg.seq_len,
            &mut h_in,
            &mut h_tgt,
            &mut h_mask,
            &mut h_spk,
        );
        drv.htod_copy_into(&h_in, &mut d_tokens)?;
        drv.htod_copy_into(&h_tgt, &mut d_targets)?;
        drv.htod_copy_into(&h_mask, &mut d_mask)?;
        drv.htod_copy_into(&h_spk, &mut d_spk)?;
        drv.zero_buf(&mut d_accum_loss)?;
        drv.zero_buf(&mut d_cent_grad)?;
        drv.zero_buf(&mut d_voc_grad)?;
        drv.zero_buf(&mut d_embed_grad)?;

        // --- FORWARD ---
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
                gb.up_pos.as_param(),
                gb.up_neg.as_param(),
                gb.up_scale.as_param(),
                gb.down_pos.as_param(),
                gb.down_neg.as_param(),
                gb.down_scale.as_param(),
                d_carriers.as_param(),
                gb.saved_hidden.as_param(),
                arg_ptr(&mut n_i32),
                arg_ptr(&mut d_i32),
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

        // --- READOUT FORWARD + BACKWARD ---
        let mut ro_params = [
            d_final_act_pos.as_param(),
            d_final_act_neg.as_param(),
            d_targets.as_param(),
            d_mask.as_param(),
            d_cent_pos.as_param(),
            d_cent_neg.as_param(),
            d_cent_scale.as_param(),
            d_voc_pos.as_param(),
            d_voc_neg.as_param(),
            d_voc_scale.as_param(),
            d_dcarrier.as_param(),
            d_cent_grad.as_param(),
            d_voc_grad.as_param(),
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

        // Commit readout 2-bit bit-planes immediately
        let mut lr_arg = lr_now;
        let mut inv_tok_arg = 1.0f32 / (n_tok as f32).max(1.0);
        let mut wd_arg = 1e-4f32;
        let mut cent_ste_params = [
            d_cent_shadow.as_param(),
            d_cent_mom.as_param(),
            d_cent_grad.as_param(),
            d_cent_pos.as_param(),
            d_cent_neg.as_param(),
            d_cent_scale.as_param(),
            arg_ptr(&mut e8_cells_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut lr_arg),
            arg_ptr(&mut inv_tok_arg),
            arg_ptr(&mut wd_arg),
        ];
        unsafe {
            drv.launch(
                kernels.ste_commit_2bit,
                (E8_CELLS as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut cent_ste_params,
            )?;
        }

        let mut voc_ste_params = [
            d_voc_shadow.as_param(),
            d_voc_mom.as_param(),
            d_voc_grad.as_param(),
            d_voc_pos.as_param(),
            d_voc_neg.as_param(),
            d_voc_scale.as_param(),
            arg_ptr(&mut vocab_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut lr_arg),
            arg_ptr(&mut inv_tok_arg),
            arg_ptr(&mut wd_arg),
        ];
        unsafe {
            drv.launch(
                kernels.ste_commit_2bit,
                (vocab as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut voc_ste_params,
            )?;
        }

        // --- REVERSE BLOCK BACKWARD + IMMEDIATE PER-BLOCK STE/SGD COMMIT ---
        let mut lr_exp_arg = lr_now * 2.0; // Sparse Top-2/120 experts get fewer hits -> slightly higher LR
        let mut inv_exp_tok = 60.0f32 / (n_tok as f32).max(1.0);
        for gb in gpu_blocks.iter_mut().rev() {
            drv.zero_buf(&mut d_grad_up)?;
            drv.zero_buf(&mut d_grad_down)?;
            drv.zero_buf(&mut d_grad_sh_out)?;
            drv.zero_buf(&mut d_grad_sh_q)?;
            drv.zero_buf(&mut d_grad_sh_k)?;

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

            let mut up_ste_params = [
                gb.up_shadow.as_param(),
                gb.up_mom.as_param(),
                d_grad_up.as_param(),
                gb.up_pos.as_param(),
                gb.up_neg.as_param(),
                gb.up_scale.as_param(),
                arg_ptr(&mut up_total_rows),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut lr_exp_arg),
                arg_ptr(&mut inv_exp_tok),
                arg_ptr(&mut wd_arg),
            ];
            unsafe {
                drv.launch(
                    kernels.ste_commit_2bit,
                    (up_total_rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut up_ste_params,
                )?;
            }

            let mut dn_ste_params = [
                gb.down_shadow.as_param(),
                gb.down_mom.as_param(),
                d_grad_down.as_param(),
                gb.down_pos.as_param(),
                gb.down_neg.as_param(),
                gb.down_scale.as_param(),
                arg_ptr(&mut down_total_rows),
                arg_ptr(&mut inter_i32),
                arg_ptr(&mut lr_exp_arg),
                arg_ptr(&mut inv_exp_tok),
                arg_ptr(&mut wd_arg),
            ];
            unsafe {
                drv.launch(
                    kernels.ste_commit_2bit,
                    (down_total_rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut dn_ste_params,
                )?;
            }

            // Exact BPTT through L=4 Spherical Harmonic associative memory mixer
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
                    (d as u32, 1, 1),
                    0,
                    &mut sh_bwd_params,
                )?;
            }

            let mut sc_q10 = 1024.0f32;
            let mut max_q10 = 2048i32;
            let mut sho_params = [
                gb.w_sh_out_shadow.as_param(),
                gb.w_sh_out_mom.as_param(),
                d_grad_sh_out.as_param(),
                gb.w_sh_out.as_param(),
                arg_ptr(&mut sh_out_len_i32),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut sc_q10),
                arg_ptr(&mut max_q10),
            ];
            unsafe {
                drv.launch(
                    kernels.sgd_commit_i16,
                    (((d + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut sho_params,
                )?;
            }

            let mut sc_q12 = 4096.0f32;
            let mut max_q12 = 4096i32;
            let sh_grid = (((sh_kq_len_i32 as usize) + 255) / 256).max(1) as u32;
            let mut shq_params = [
                gb.w_sh_q_shadow.as_param(),
                gb.w_sh_q_mom.as_param(),
                d_grad_sh_q.as_param(),
                gb.w_sh_q.as_param(),
                arg_ptr(&mut sh_kq_len_i32),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut sc_q12),
                arg_ptr(&mut max_q12),
            ];
            unsafe {
                drv.launch(kernels.sgd_commit_i16, (sh_grid, 1, 1), (256, 1, 1), 0, &mut shq_params)?;
            }

            let mut shk_params = [
                gb.w_sh_k_shadow.as_param(),
                gb.w_sh_k_mom.as_param(),
                d_grad_sh_k.as_param(),
                gb.w_sh_k.as_param(),
                arg_ptr(&mut sh_kq_len_i32),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut inv_tok_arg),
                arg_ptr(&mut sc_q12),
                arg_ptr(&mut max_q12),
            ];
            unsafe {
                drv.launch(kernels.sgd_commit_i16, (sh_grid, 1, 1), (256, 1, 1), 0, &mut shk_params)?;
            }
        }

        // --- EMBEDDING BACKWARD + COMMIT ---
        let mut ebwd_sc_params = [
            d_tokens.as_param(),
            d_dcarrier.as_param(),
            d_embed_grad.as_param(),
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
        let mut lr_emb = lr_now * 1.5;
        let mut emb_commit_params = [
            d_embed_shadow.as_param(),
            d_embed_mom.as_param(),
            d_embed_grad.as_param(),
            d_embed_q8.as_param(),
            arg_ptr(&mut embed_len_i32),
            arg_ptr(&mut lr_emb),
            arg_ptr(&mut inv_tok_arg),
            arg_ptr(&mut sc_q8),
            arg_ptr(&mut max_q8),
        ];
        unsafe {
            drv.launch(
                kernels.sgd_commit_i16,
                ((((vocab * d) + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut emb_commit_params,
            )?;
        }

        tokens_since_log += n_tok;

        // Auxiliary-loss-free H4 120-Icosian load balancing update every 20 steps
        if step % 20 == 0 || step == gcfg.steps {
            drv.synchronize()?;
            let mut total_alive = 0usize;
            for gb in gpu_blocks.iter_mut() {
                let hits = drv.dtoh_copy(&gb.expert_hits)?;
                let sum: u64 = hits.iter().map(|&h| h as u64).sum();
                let avg = (sum as f64) / (ne as f64);
                let mut alive = 0usize;
                for e in 0..ne {
                    if hits[e] > 0 {
                        alive += 1;
                    }
                    let delta: i16 = if (hits[e] as f64) < avg * 0.80 {
                        16
                    } else if (hits[e] as f64) > avg * 1.20 {
                        -16
                    } else {
                        0
                    };
                    gb.router_bias_host[e] = gb.router_bias_host[e].saturating_add(delta).clamp(-1024, 1024);
                }
                total_alive += alive;
                drv.htod_copy_into(&gb.router_bias_host, &mut gb.router_bias)?;
                drv.zero_buf(&mut gb.expert_hits)?;
            }

            let acc = drv.dtoh_copy(&d_accum_loss)?;
            let cnt = (acc[2] as f64).max(1.0);
            let tr_cell = (acc[0] as f64) / cnt;
            let tr_wc = (acc[1] as f64) / cnt;
            let tr_nll = tr_cell + tr_wc;
            if !tr_nll.is_finite() {
                return Err(format!("NaN/Inf loss detected at step {step}! Aborting immediately.").into());
            }
            if first_train_nll.is_none() {
                first_train_nll = Some(tr_nll);
            }
            last_train_nll = tr_nll;

            let log_every = if gcfg.smoke_test { 5 } else { 100 };
            if step == 20 || step % log_every == 0 || step == gcfg.steps {
                let dt = last_log_time.elapsed().as_secs_f64().max(1e-6);
                let tps = (tokens_since_log as f64) / dt;
                last_log_time = Instant::now();
                tokens_since_log = 0;
                println!(
                    "[TRAIN step={:4}/{}] NLL={:.4} (cell={:.3}+wc={:.3}) | BPT={:.3} | E8_Top2={:.1}% | Top1={:.2}% | H4_alive={:.1}/{} | lr={:.5} | {:.0} tok/s",
                    step,
                    gcfg.steps,
                    tr_nll,
                    tr_cell,
                    tr_wc,
                    tr_nll / LN_2,
                    (acc[3] as f64) * 100.0 / cnt,
                    (acc[4] as f64) * 100.0 / cnt,
                    (total_alive as f64) / (nb as f64),
                    ne,
                    lr_now,
                    tps
                );
            }
        } else if step == 1 {
            drv.synchronize()?;
            let acc = drv.dtoh_copy(&d_accum_loss)?;
            let cnt = (acc[2] as f64).max(1.0);
            let tr_nll = ((acc[0] + acc[1]) as f64) / cnt;
            if !tr_nll.is_finite() {
                return Err("NaN/Inf loss on step 1! Aborting immediately.".into());
            }
            first_train_nll = Some(tr_nll);
            last_train_nll = tr_nll;
            println!(
                "[TRAIN step=   1/{}] NLL={:.4} | BPT={:.3} | E8_Top2={:.1}% | Top1={:.2}%",
                gcfg.steps,
                tr_nll,
                tr_nll / LN_2,
                (acc[3] as f64) * 100.0 / cnt,
                (acc[4] as f64) * 100.0 / cnt
            );
        }

        // Periodic strictly held-out validation
        if step % gcfg.eval_every == 0 || step == gcfg.steps {
            last_val = run_eval_pass(
                &drv,
                &kernels,
                cfg,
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
                &mut d_voc_pos,
                &mut d_voc_neg,
                &mut d_voc_scale,
            )?;
            println!(
                "[VAL   step={:4}/{}] NLL={:.4} (cell={:.3}+wc={:.3}) | BPT={:.3} | est_BPB={:.3} | E8_Top2_Hit={:.1}% | Serve_Top1={:.2}% (n={:.0})",
                step,
                gcfg.steps,
                last_val.nll,
                last_val.cell_nll,
                last_val.within_cell_nll,
                last_val.bpt,
                last_val.bpt / avg_bytes_per_tok,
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

    // 6. Export trained UORL v2 `.uor-lut`, reload from disk, and prove FULL-MODEL GPU == CPU bit-exact parity!
    let val_bpb_x1000 = ((last_val.bpt / avg_bytes_per_tok) * 1000.0).round().clamp(0.0, 65000.0) as u32;
    let mut exported = download_model_from_gpu(
        &drv,
        cfg,
        &d_embed_q8,
        &gpu_blocks,
        &d_cent_pos,
        &d_cent_neg,
        &d_cent_scale,
        &d_voc_pos,
        &d_voc_neg,
        &d_voc_scale,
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
        &reloaded,
        &mut d_embed_q8,
        &mut gpu_blocks,
        &mut d_cent_pos,
        &mut d_cent_neg,
        &mut d_cent_scale,
        &mut d_voc_pos,
        &mut d_voc_neg,
        &mut d_voc_scale,
    )?;

    // Stamp verified parity checksum into header and re-save final `.uor-lut`
    exported.header.parity_checksum = parity_checksum;
    let final_bytes = exported.save_file(&gcfg.out_path)?;
    println!(
        "[FULL-MODEL PARITY] GPU == CPU == Disk-Reloaded `.uor-lut`: BIT-EXACT (0 diffs across 32 tokens x {} dims) | checksum=0x{:016x} | size={:.2} MB ({} bytes)",
        d,
        parity_checksum,
        (final_bytes as f64) / (1024.0 * 1024.0),
        bytes_written
    );

    // 7. Rung 1 Associative Recall / Copy / Induction & U(1) Speaker-Phase Isolation (64..4,096 tokens)
    let rung1 = run_rung1_recall_suite(&reloaded);
    print!("[RUNG 1 RECALL] ");
    for (len, acc, spk_ok) in &rung1 {
        print!("L={}: {:.0}% (U1_ok={}) | ", len, acc, spk_ok);
    }
    println!();

    // 8. Real autoregressive text sample from held-out validation prompt
    let prompt_len = 24usize.min(val_tokens.len());
    let prompt_ids: Vec<u32> = val_tokens[..prompt_len].iter().map(|&t| t as u32).collect();
    let mut gen_state = UorlV2State::new(&reloaded.header);
    let mut next_tok = 0u32;
    for &pt in &prompt_ids {
        let (pred, _, _) = forward_step_exact(&reloaded, &mut gen_state, pt, SpeakerPhase::User, true);
        next_tok = pred;
    }
    let mut gen_ids = Vec::with_capacity(48);
    for _ in 0..48 {
        gen_ids.push(next_tok);
        let (pred, _, _) =
            forward_step_exact(&reloaded, &mut gen_state, next_tok, SpeakerPhase::Assistant, true);
        next_tok = pred;
    }
    if let Some(ref dec) = decoder {
        let p_str = dec.decode(&prompt_ids).replace('\n', "\\n");
        let g_str = dec.decode(&gen_ids).replace('\n', "\\n");
        println!("[SAMPLE PROMPT] {}", p_str);
        println!("[SAMPLE OUTPUT] {}", g_str);
    } else {
        println!("[SAMPLE OUTPUT IDS] {:?}", &gen_ids[..gen_ids.len().min(24)]);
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
            "GATE 1 SMOKE-TEST PASS | tier={} | val_NLL {:.4} -> {:.4} | full_model_parity=BIT-EXACT | file={}",
            cfg.name, val_init.nll, last_val.nll, gcfg.out_path
        );
    } else {
        println!(
            "GATE 1 COMPLETE | tier={} | val_NLL={:.4} | val_BPT={:.3} | est_BPB={:.3} | E8_Top2_Hit={:.1}% | Serve_Top1={:.2}% | parity=0x{:016x} | file={}",
            cfg.name,
            last_val.nll,
            last_val.bpt,
            last_val.bpt / avg_bytes_per_tok,
            last_val.top2_cell_hit_pct,
            last_val.top1_tok_acc_pct,
            parity_checksum,
            gcfg.out_path
        );
    }

    Ok(())
}
