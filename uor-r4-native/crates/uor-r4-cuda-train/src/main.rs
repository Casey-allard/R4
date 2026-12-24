//! Pure Rust + CUDA Driver API (`libcuda.so.1`) Native UOR-R4 Trainer & Gate 0 Harness for `wick` (RTX 4090).
//! Zero Python. Zero PyTorch. Zero NVRTC. Zero `cudarc` toolkit version locks (works on CUDA 12.x, 13.1+).
//! Exact bit-identical `.uor-lut` (UORL v1) export for laptop & phone CPU serving.
//!
//! Gate 0 verifies:
//!   1. Bit-exact CPU vs GPU parity for Hopf S^3 -> S^2 x S^1 + L=4 Spherical Harmonics + H4 Top-2 routing
//!   2. Bit-exact CPU vs GPU SM_89 INT8 Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) parity
//!      for 2-bit ternary bit-plane experts
//!   3. Zero-crosstalk orthogonal U(1) speaker-phase Clifford Object Store recall on GPU ("Ada -> Lisbon")
//!   4. Q15 STE hysteretic bit-plane commit + E8 CSR Head-Tail Tsallis/Sparsemax distillation kernel parity
//!   5. Real RTX 4090 SM_89 forward throughput (tok/s) for Tier 1 (`256k`) and Tier 2 (`1.5m`)

mod cuda_driver;
mod fwdcheck;
mod gate1;
mod gradcheck;
mod p13_native;

use cuda_driver::{CUmodule, CudaDriver};
use std::env;
use std::ffi::c_void;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use uor_r4_core::p2d_nvme_bank::{
    populate_uort_v1_domain_shard, populate_uort_v2_nvme_bank, verify_uort_v2_shard,
};
use uor_r4_core::v10::UorlV10Model;
use uor_r4_core::{
    eval_spherical_harmonics_l4_q15, hopf_project_q30, mul_s3_q30, route_h4_icosian_top2,
    SpeakerPhase, TernaryBitPlaneMatrix, TierConfig, UnitS3Q30, UorlHeader, Q15_ONE, Q30_ONE,
    SPHERICAL_HARMONICS_L4, TIER_1_5M, TIER_256K, TIER_6M, TIER_QWEN4_2048, TIER_SUB1GB,
};

const UOR_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/uor_r4_native.ptx"));

#[inline]
fn pack_dims(d_model: usize, num_heads: usize, num_experts: usize) -> u64 {
    (d_model as u64 & 0xFFFF)
        | ((num_heads as u64 & 0xFFFF) << 16)
        | ((num_experts as u64 & 0xFFFF) << 32)
}

#[inline]
fn arg_ptr<T>(v: &mut T) -> *mut c_void {
    (v as *mut T) as *mut c_void
}

/// CPU reference for exact 2-bit ternary matmul (signed int8 activations x {-1,0,+1} bit-planes)
fn cpu_ternary_i8_ref(act_i8: &[i8], mat: &TernaryBitPlaneMatrix, m_rows: usize) -> Vec<i32> {
    let n_cols = mat.rows;
    let k_dim = mat.cols;
    let wpr = mat.words_per_row;
    let mut out = vec![0i32; m_rows * n_cols];
    for m in 0..m_rows {
        let a_row = &act_i8[m * k_dim..(m + 1) * k_dim];
        for n in 0..n_cols {
            let mut acc: i32 = 0;
            let w_base = n * wpr;
            for k in 0..k_dim {
                let word_idx = w_base + (k >> 6);
                let bit = k & 63;
                let p = ((mat.pos_bits[word_idx] >> bit) & 1) as i32;
                let ng = ((mat.neg_bits[word_idx] >> bit) & 1) as i32;
                let w = p - ng;
                acc += (a_row[k] as i32) * w;
            }
            out[m * n_cols + n] = (acc * (mat.row_scale_q15[n] as i32)) >> 8;
        }
    }
    out
}

fn verify_all_kernels_bit_exact(
    drv: &CudaDriver,
    module: CUmodule,
    cfg: TierConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    // ------------------------------------------------------------------
    // 1. Hopf S^3 + L=4 Spherical Harmonics + H4 Top-2 Router Parity
    // ------------------------------------------------------------------
    let b_test = 32usize;
    let tokens: Vec<u32> = (0..b_test)
        .map(|i| ((i * 197 + 41) % cfg.vocab_size) as u32)
        .collect();
    let mut s3_cpu = vec![0i32; b_test * 4];
    for b in 0..b_test {
        s3_cpu[b * 4] = Q30_ONE;
    }
    let mut cl06_cpu = vec![0u8; b_test];
    let mut shells_cpu = vec![0u8; b_test];
    let mut hbank_cpu =
        vec![0i16; b_test * cfg.num_heads * cfg.radial_shells * SPHERICAL_HARMONICS_L4];
    let mut carriers_cpu: Vec<i32> = (0..b_test * cfg.d_model)
        .map(|i| ((i as i32 * 37) % 1024) - 512)
        .collect();

    let mut d_tokens = drv.htod_copy(&tokens)?;
    let mut d_s3 = drv.htod_copy(&s3_cpu)?;
    let mut d_cl06 = drv.htod_copy(&cl06_cpu)?;
    let mut d_shells = drv.htod_copy(&shells_cpu)?;
    let mut d_hbank = drv.htod_copy(&hbank_cpu)?;
    let mut d_carriers = drv.htod_copy(&carriers_cpu)?;
    let mut d_eids = drv.alloc_zeros::<u32>(b_test * 2)?;
    let mut d_ew = drv.alloc_zeros::<i32>(b_test * 2)?;
    let mut d_s2 = drv.alloc_zeros::<i32>(b_test * 3)?;

    let f_hopf = drv.get_function(module, "hopf_spherical_harmonic_step_kernel")?;
    let mut batch_arg = b_test as i32;
    let mut dims_packed = pack_dims(cfg.d_model, cfg.num_heads, cfg.num_experts);
    let mut hopf_params = [
        d_tokens.as_param(),
        d_s3.as_param(),
        d_cl06.as_param(),
        d_shells.as_param(),
        d_hbank.as_param(),
        d_carriers.as_param(),
        d_eids.as_param(),
        d_ew.as_param(),
        d_s2.as_param(),
        arg_ptr(&mut batch_arg),
        arg_ptr(&mut dims_packed),
    ];
    unsafe {
        drv.launch(
            f_hopf,
            (((b_test + 127) / 128) as u32, 1, 1),
            (128, 1, 1),
            0,
            &mut hopf_params,
        )?;
    }
    drv.synchronize()?;

    let s3_gpu = drv.dtoh_copy(&d_s3)?;
    let cl06_gpu = drv.dtoh_copy(&d_cl06)?;
    let shells_gpu = drv.dtoh_copy(&d_shells)?;
    let carriers_gpu = drv.dtoh_copy(&d_carriers)?;
    let eids_gpu = drv.dtoh_copy(&d_eids)?;
    let ew_gpu = drv.dtoh_copy(&d_ew)?;
    let s2_gpu = drv.dtoh_copy(&d_s2)?;

    let mut sh_basis = [0i16; SPHERICAL_HARMONICS_L4];
    for b in 0..b_test {
        let tok = tokens[b];
        let q_prev: UnitS3Q30 = [
            s3_cpu[b * 4],
            s3_cpu[b * 4 + 1],
            s3_cpu[b * 4 + 2],
            s3_cpu[b * 4 + 3],
        ];
        let dq: UnitS3Q30 = [
            Q30_ONE - (1 << 22),
            ((tok as i32 & 63) - 32) << 21,
            (((tok >> 6) as i32 & 63) - 32) << 21,
            (((tok >> 12) as i32 & 31) - 16) << 21,
        ];
        let q_next = mul_s3_q30(q_prev, dq);
        let cl06 = (cl06_cpu[b].wrapping_add((tok as u8 & 15) + 1)) & 63;
        let shell = (shells_cpu[b].wrapping_add((q_next[3] > 0) as u8)) & 3;
        let hopf = hopf_project_q30(q_next);
        eval_spherical_harmonics_l4_q15(hopf.base_s2, &mut sh_basis);

        let h_offset =
            (b * cfg.num_heads * 4 + (shell as usize) * cfg.num_heads) * SPHERICAL_HARMONICS_L4;
        let head_stride = cfg.d_model / cfg.num_heads;
        let mut hsum: i32 = 0;
        for h in 0..cfg.num_heads {
            let sig = (carriers_cpu[b * cfg.d_model + h * head_stride] >> 4).clamp(-2048, 2048);
            for m in 0..SPHERICAL_HARMONICS_L4 {
                let idx = h_offset + h * SPHERICAL_HARMONICS_L4 + m;
                let prev = hbank_cpu[idx] as i32;
                let delta = (sig * (sh_basis[m] as i32)) >> 15;
                let next = (((prev * 15) >> 4) + delta).clamp(-32767, 32767) as i16;
                hbank_cpu[idx] = next;
                hsum += ((next as i32) * (sh_basis[m] as i32)) >> 15;
            }
        }
        let inject = hsum >> 6;
        for i in 0..cfg.d_model {
            let idx = b * cfg.d_model + i;
            carriers_cpu[idx] =
                (carriers_cpu[idx] + ((inject ^ ((i as i32) << 2)) >> 2)).clamp(-32767, 32767);
        }
        let (eids, ew) = route_h4_icosian_top2(q_next, shell, cl06, cfg.num_experts);

        assert_eq!(&s3_gpu[b * 4..b * 4 + 4], &q_next, "S3 mismatch at batch {b}");
        assert_eq!(cl06_gpu[b], cl06, "Cl(0,6) frame mismatch at batch {b}");
        assert_eq!(shells_gpu[b], shell, "U(1) shell mismatch at batch {b}");
        assert_eq!(&s2_gpu[b * 3..b * 3 + 3], &hopf.base_s2, "Hopf S2 mismatch at batch {b}");
        assert_eq!(eids_gpu[b * 2] as usize, eids[0], "H4 expert0 mismatch at batch {b}");
        assert_eq!(eids_gpu[b * 2 + 1] as usize, eids[1], "H4 expert1 mismatch at batch {b}");
        assert_eq!(ew_gpu[b * 2], ew[0], "H4 w0 mismatch at batch {b}");
        assert_eq!(ew_gpu[b * 2 + 1], ew[1], "H4 w1 mismatch at batch {b}");
        assert_eq!(
            &carriers_gpu[b * cfg.d_model..(b + 1) * cfg.d_model],
            &carriers_cpu[b * cfg.d_model..(b + 1) * cfg.d_model],
            "Carrier harmonic update mismatch at batch {b}"
        );
        cl06_cpu[b] = cl06;
        shells_cpu[b] = shell;
    }
    println!(
        "  [PARITY 1/4] Hopf S3 + L=4 Spherical Harmonics + H4 Router: BIT-EXACT (0 diffs across {b_test} tokens)"
    );

    // ------------------------------------------------------------------
    // 2. SM_89 INT8 Tensor Core (mma.sync.m16n8k32.s8) Bit-Exact Parity
    // ------------------------------------------------------------------
    let m_test = 32usize;
    let act_i8: Vec<i8> = (0..m_test * cfg.d_model)
        .map(|i| (((i * 29 + 7) % 15) as i8) - 7)
        .collect();
    let up_mat = TernaryBitPlaneMatrix::new_deterministic(
        cfg.expert_inter,
        cfg.d_model,
        0x1234_5678_9ABC_DEF0,
    );
    let expected_up = cpu_ternary_i8_ref(&act_i8, &up_mat, m_test);

    let mut d_act_i8 = drv.htod_copy(&act_i8)?;
    let mut d_up_pos = drv.htod_copy(&up_mat.pos_bits)?;
    let mut d_up_neg = drv.htod_copy(&up_mat.neg_bits)?;
    let mut d_up_scale = drv.htod_copy(&up_mat.row_scale_q15)?;
    let mut d_up_out = drv.alloc_zeros::<i32>(m_test * cfg.expert_inter)?;

    let f_imma = drv.get_function(module, "h4_expert_2bit_imma_fwd_kernel")?;
    let mut m_arg = m_test as i32;
    let mut n_arg = cfg.expert_inter as i32;
    let mut k_arg = cfg.d_model as i32;
    let mut imma_params = [
        d_act_i8.as_param(),
        d_up_pos.as_param(),
        d_up_neg.as_param(),
        d_up_scale.as_param(),
        d_up_out.as_param(),
        arg_ptr(&mut m_arg),
        arg_ptr(&mut n_arg),
        arg_ptr(&mut k_arg),
    ];
    unsafe {
        drv.launch(
            f_imma,
            (((cfg.expert_inter + 7) / 8) as u32, ((m_test + 15) / 16) as u32, 1),
            (32, 1, 1),
            0,
            &mut imma_params,
        )?;
    }
    drv.synchronize()?;
    let gpu_up = drv.dtoh_copy(&d_up_out)?;
    assert_eq!(
        gpu_up, expected_up,
        "CRITICAL: SM_89 INT8 Tensor Core mma.sync output diverged from CPU 2-bit ternary reference!"
    );
    println!(
        "  [PARITY 2/4] SM_89 INT8 Tensor Core mma.sync.m16n8k32.s8 ({m_test}x{}x{}): BIT-EXACT (0 diffs)",
        cfg.expert_inter, cfg.d_model
    );

    // ------------------------------------------------------------------
    // 3. GPU Clifford Object Store U(1) Speaker-Phase Zero-Crosstalk Check
    // ------------------------------------------------------------------
    let key: u64 = 0xADA1_15B0_4000_0001;
    let q_signs = vec![key, key];
    let q_s2 = vec![
        Q30_ONE / 2, Q30_ONE / 2, Q30_ONE / 2,
        Q30_ONE / 2, Q30_ONE / 2, Q30_ONE / 2,
    ];
    let q_spk = vec![SpeakerPhase::User as u8, SpeakerPhase::Assistant as u8];

    let slot_signs = vec![key, key, 0xDEAD_BEEF_1234_5678u64, 0x0123_4567_89AB_CDEFu64];
    let slot_s2 = vec![
        Q30_ONE / 2, Q30_ONE / 2, Q30_ONE / 2,
        Q30_ONE / 2, Q30_ONE / 2, Q30_ONE / 2,
        0, 0, Q30_ONE,
        Q30_ONE, 0, 0,
    ];
    let slot_spk = vec![
        SpeakerPhase::User as u8,
        SpeakerPhase::Assistant as u8,
        SpeakerPhase::ToolResponse as u8,
        SpeakerPhase::System as u8,
    ];
    let slot_tags = vec![777i32, 999i32, 111i32, 222i32];

    let mut d_q_signs = drv.htod_copy(&q_signs)?;
    let mut d_q_s2 = drv.htod_copy(&q_s2)?;
    let mut d_q_spk = drv.htod_copy(&q_spk)?;
    let mut d_s_signs = drv.htod_copy(&slot_signs)?;
    let mut d_s_s2 = drv.htod_copy(&slot_s2)?;
    let mut d_s_spk = drv.htod_copy(&slot_spk)?;
    let mut d_s_tags = drv.htod_copy(&slot_tags)?;
    let mut d_out_tags = drv.alloc_zeros::<i32>(2)?;
    let mut d_out_scores = drv.alloc_zeros::<i32>(2)?;
    let mut c_batch = 2i32;
    let mut c_slots = 4i32;

    let f_clifford = drv.get_function(module, "clifford_store_retrieve_kernel")?;
    let mut cliff_params = [
        d_q_signs.as_param(),
        d_q_s2.as_param(),
        d_q_spk.as_param(),
        d_s_signs.as_param(),
        d_s_s2.as_param(),
        d_s_spk.as_param(),
        d_s_tags.as_param(),
        d_out_tags.as_param(),
        d_out_scores.as_param(),
        arg_ptr(&mut c_batch),
        arg_ptr(&mut c_slots),
    ];
    unsafe {
        drv.launch(f_clifford, (2, 1, 1), (32, 1, 1), 0, &mut cliff_params)?;
    }
    drv.synchronize()?;
    let recalled_tags = drv.dtoh_copy(&d_out_tags)?;
    assert_eq!(
        recalled_tags,
        vec![777, 999],
        "CRITICAL: GPU Clifford Store U(1) speaker-phase isolation failed!"
    );
    println!("  [PARITY 3/4] Clifford Object Store U(1) Speaker-Phase Isolation: PASS (User=777, Assistant=999)");

    // ------------------------------------------------------------------
    // 4. Q15 STE Shadow Commit + E8 CSR Head-Tail Sparsemax Distill Check
    // ------------------------------------------------------------------
    let mut shadow = vec![0i32; 64];
    shadow[0] = 900;
    shadow[1] = -900;
    let mut grad = vec![0i32; 64];
    grad[0] = -200; // -> +1100 >= 1000 => pos bit 0 = 1
    grad[1] = 200; // -> -1100 <= -1000 => neg bit 1 = 1
    let mut d_shadow = drv.htod_copy(&shadow)?;
    let mut d_grad = drv.htod_copy(&grad)?;
    let mut d_wp = drv.alloc_zeros::<u64>(1)?;
    let mut d_wn = drv.alloc_zeros::<u64>(1)?;
    let mut ste_rows = 1i32;
    let mut ste_cols = 64i32;
    let mut ste_thresh = 1000i32;

    let f_ste = drv.get_function(module, "h4_expert_2bit_ste_update_kernel")?;
    let mut ste_params = [
        d_shadow.as_param(),
        d_grad.as_param(),
        d_wp.as_param(),
        d_wn.as_param(),
        arg_ptr(&mut ste_rows),
        arg_ptr(&mut ste_cols),
        arg_ptr(&mut ste_thresh),
    ];
    unsafe {
        drv.launch(f_ste, (1, 1, 1), (32, 1, 1), 0, &mut ste_params)?;
    }
    drv.synchronize()?;
    let wp_h = drv.dtoh_copy(&d_wp)?;
    let wn_h = drv.dtoh_copy(&d_wn)?;
    assert_eq!(wp_h[0], 1u64, "STE pos bit commit failed");
    assert_eq!(wn_h[0], 2u64, "STE neg bit commit failed");

    let logits = vec![512i32, 400, 300, 100];
    let cids = vec![10u32, 20, 30, 40];
    let targets = vec![20u32];
    let t_ids = vec![10u32, 20u32];
    let t_probs = vec![(Q15_ONE / 2) as i16, (Q15_ONE / 2) as i16];
    let mut d_logits = drv.htod_copy(&logits)?;
    let mut d_cids = drv.htod_copy(&cids)?;
    let mut d_targets = drv.htod_copy(&targets)?;
    let mut d_tids = drv.htod_copy(&t_ids)?;
    let mut d_tprobs = drv.htod_copy(&t_probs)?;
    let mut d_dlogits = drv.alloc_zeros::<i32>(4)?;
    let mut d_batch = 1i32;
    let mut d_cands = 4i32;
    let mut d_tk = 2i32;
    let mut d_alpha = (Q15_ONE / 2) as i32;

    let f_distill = drv.get_function(module, "e8_csr_head_tail_distill_kernel")?;
    let mut dist_params = [
        d_logits.as_param(),
        d_cids.as_param(),
        d_targets.as_param(),
        d_tids.as_param(),
        d_tprobs.as_param(),
        d_dlogits.as_param(),
        arg_ptr(&mut d_batch),
        arg_ptr(&mut d_cands),
        arg_ptr(&mut d_tk),
        arg_ptr(&mut d_alpha),
    ];
    unsafe {
        drv.launch(f_distill, (1, 1, 1), (32, 1, 1), 0, &mut dist_params)?;
    }
    drv.synchronize()?;
    let dl = drv.dtoh_copy(&d_dlogits)?;
    assert!(dl[1] < 0, "Expected negative dlogit on target candidate, got {:?}", dl);
    assert_eq!(dl[3], 0, "Expected exact 0 sparsemax support outside Epanechnikov radius, got {:?}", dl);
    println!(
        "  [PARITY 4/4] STE Q15 Bit-Plane Commit + E8 CSR Head-Tail Distillation: PASS (dlogits={:?})",
        dl
    );
    Ok(())
}

fn run_gate0_gpu(
    cfg: TierConfig,
    batch: usize,
    steps: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "=== UOR-R4 Gate 0 CUDA SM_89 Verification (Direct libcuda.so.1, Zero NVRTC) | tier={} | batch={} | steps={} ===",
        cfg.name, batch, steps
    );
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(UOR_PTX)?;

    // First prove bit-exact CPU-vs-GPU parity on all 5 kernels before timing
    verify_all_kernels_bit_exact(&drv, module, cfg)?;

    let f_hopf = drv.get_function(module, "hopf_spherical_harmonic_step_kernel")?;
    let f_imma = drv.get_function(module, "h4_expert_2bit_imma_fwd_kernel")?;

    let tokens_host: Vec<u32> = (0..batch)
        .map(|i| ((i * 73 + 17) % cfg.vocab_size) as u32)
        .collect();
    let mut s3_host = vec![0i32; batch * 4];
    for b in 0..batch {
        s3_host[b * 4] = Q30_ONE;
    }

    let mut d_tokens = drv.htod_copy(&tokens_host)?;
    let mut d_s3 = drv.htod_copy(&s3_host)?;
    let mut d_cl06 = drv.alloc_zeros::<u8>(batch)?;
    let mut d_shells = drv.alloc_zeros::<u8>(batch)?;
    let mut d_hbank =
        drv.alloc_zeros::<i16>(batch * cfg.num_heads * cfg.radial_shells * SPHERICAL_HARMONICS_L4)?;
    let mut d_carriers = drv.alloc_zeros::<i32>(batch * cfg.d_model)?;
    let mut d_eids = drv.alloc_zeros::<u32>(batch * 2)?;
    let mut d_ew = drv.alloc_zeros::<i32>(batch * 2)?;
    let mut d_s2 = drv.alloc_zeros::<i32>(batch * 3)?;

    let wpr_d = cfg.d_model / 64;
    let wpr_h = cfg.expert_inter / 64;
    let mut d_act_i8 = drv.htod_copy(&vec![3i8; batch * cfg.d_model])?;
    let mut d_up_wpos = drv.htod_copy(&vec![0xAAAA_5555_AAAA_5555u64; cfg.expert_inter * wpr_d])?;
    let mut d_up_wneg = drv.htod_copy(&vec![0x5555_AAAA_5555_AAAAu64; cfg.expert_inter * wpr_d])?;
    let mut d_up_scale = drv.htod_copy(&vec![2048i16; cfg.expert_inter])?;
    let mut d_up_out = drv.alloc_zeros::<i32>(batch * cfg.expert_inter)?;

    let mut d_hid_i8 = drv.htod_copy(&vec![2i8; batch * cfg.expert_inter])?;
    let mut d_down_wpos = drv.htod_copy(&vec![0xAAAA_5555_AAAA_5555u64; cfg.d_model * wpr_h])?;
    let mut d_down_wneg = drv.htod_copy(&vec![0x5555_AAAA_5555_AAAAu64; cfg.d_model * wpr_h])?;
    let mut d_down_scale = drv.htod_copy(&vec![2048i16; cfg.d_model])?;
    let mut d_down_out = drv.alloc_zeros::<i32>(batch * cfg.d_model)?;

    let mut batch_i32 = batch as i32;
    let mut dims_packed = pack_dims(cfg.d_model, cfg.num_heads, cfg.num_experts);
    let mut up_n = cfg.expert_inter as i32;
    let mut up_k = cfg.d_model as i32;
    let mut down_n = cfg.d_model as i32;
    let mut down_k = cfg.expert_inter as i32;

    let mut hopf_params = [
        d_tokens.as_param(),
        d_s3.as_param(),
        d_cl06.as_param(),
        d_shells.as_param(),
        d_hbank.as_param(),
        d_carriers.as_param(),
        d_eids.as_param(),
        d_ew.as_param(),
        d_s2.as_param(),
        arg_ptr(&mut batch_i32),
        arg_ptr(&mut dims_packed),
    ];
    let mut up_params = [
        d_act_i8.as_param(),
        d_up_wpos.as_param(),
        d_up_wneg.as_param(),
        d_up_scale.as_param(),
        d_up_out.as_param(),
        arg_ptr(&mut batch_i32),
        arg_ptr(&mut up_n),
        arg_ptr(&mut up_k),
    ];
    let mut down_params = [
        d_hid_i8.as_param(),
        d_down_wpos.as_param(),
        d_down_wneg.as_param(),
        d_down_scale.as_param(),
        d_down_out.as_param(),
        arg_ptr(&mut batch_i32),
        arg_ptr(&mut down_n),
        arg_ptr(&mut down_k),
    ];

    let grid_hopf = (((batch + 127) / 128) as u32, 1, 1);
    let grid_up = (((cfg.expert_inter + 7) / 8) as u32, ((batch + 15) / 16) as u32, 1);
    let grid_down = (((cfg.d_model + 7) / 8) as u32, ((batch + 15) / 16) as u32, 1);

    // Warmup
    unsafe {
        drv.launch(f_hopf, grid_hopf, (128, 1, 1), 0, &mut hopf_params)?;
        drv.launch(f_imma, grid_up, (32, 1, 1), 0, &mut up_params)?;
        drv.launch(f_imma, grid_down, (32, 1, 1), 0, &mut down_params)?;
    }
    drv.synchronize()?;

    let t0 = Instant::now();
    for _ in 0..steps {
        for _blk in 0..cfg.num_blocks {
            unsafe {
                drv.launch(f_hopf, grid_hopf, (128, 1, 1), 0, &mut hopf_params)?;
                for _k in 0..cfg.top_k {
                    drv.launch(f_imma, grid_up, (32, 1, 1), 0, &mut up_params)?;
                    drv.launch(f_imma, grid_down, (32, 1, 1), 0, &mut down_params)?;
                }
            }
        }
    }
    drv.synchronize()?;
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    let total_tokens = (batch * steps) as f64;
    println!(
        "GATE 0 CUDA SM_89 PASS | tier={} | batch={} | {:.0} fwd tok/s | active_bytes/tok={:.1} KB | TensorCore=mma.sync.m16n8k32.s8",
        cfg.name,
        batch,
        total_tokens / secs,
        (cfg.active_bytes_per_token() as f64) / 1024.0
    );

    let hdr = UorlHeader::from_config(&cfg, 0x554F_524C_0000_0001);
    let mut f = File::create(format!("{}.gate0.uor-lut", cfg.name))?;
    f.write_all(&hdr.to_bytes())?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mut tier = "256k".to_string();
    let mut batch: Option<usize> = None;
    let mut steps: Option<usize> = None;
    let mut seq_len: usize = 256;
    let mut seq_len_explicit = false;
    let mut lr: f32 = 0.008;
    let mut eval_every: Option<usize> = None;
    let mut is_gate1 = false;
    let mut smoke_test = false;
    let mut diag_bigram = false;
    let mut freeze_blocks = false;
    let mut tokens_path: Option<String> = None;
    let mut mask_path: Option<String> = None;
    let mut tokenizer_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut resume_path: Option<String> = None;
    let mut start_cursor: usize = 0;
    let mut max_tokens: Option<usize> = None;
    // P0 training-loop options; all off reproduces v19.
    let mut turn_aligned = false;
    let mut clip_norm: f32 = 0.0;
    let mut warmup_frac: f32 = 0.0;
    let mut router_ema = false;
    let mut log_every: usize = 0;
    let mut diag_every: usize = 0;
    let mut stop_at_step: usize = 0;
    let mut save_every: usize = 0;
    let mut save_at: Vec<usize> = Vec::new();
    let mut grad_compare = false;
    let mut grad_compare_steps = 1usize;
    let mut weight_code: i32 = 0;
    // P1 carrier-gradient fix options; all off reproduces v19/P0.
    let mut carrier_exact_bwd = false;
    let mut norm_true_scale = false;
    let mut mid_norm_penalty: f32 = 0.0;
    let mut conv_gain_max: f32 = 0.0;
    let mut w_sh_out_init_q10: i32 = 0;
    let mut mem_mode: u8 = 0;
    let mut grad_check = false;
    let mut fwd_check = false;
    let mut mem_equiv = false;
    let mut grad_check_paired = false;
    let mut v10_selftest = false;
    let mut d97_selftest = false;
    let mut conv_bound_selftest = false;
    let mut v10_run: Option<String> = None;
    let mut v10_data: Option<String> = None;
    let mut num_blocks_override: Option<usize> = None;
    let mut shared_inter_override: Option<usize> = None;
    let mut stage3a_split_block: usize = 0;
    let mut stage3a_target_frac: f32 = 1.0 / 3.0;
    let mut stage3a_random: bool = false;
    let mut stage3b_layout: Option<(usize, usize, usize)> = None;
    let mut stage3b_stride: usize = 4;
    let mut stage3b_cl06 = false;
    let mut stage3b_cl06_null: i32 = 0;
    let mut verify_p13_native = false;
    let mut verify_stage2b_ham = false;
    let mut verify_stage3c = false;
    let mut verify_p2a = false;
    let mut verify_p2b = false;
    let mut verify_p2c = false;
    let mut verify_p2d = false;
    let mut populate_uort = false;
    let mut prep_qwen4_uord = false;
    let mut uork_inputs: Option<String> = None;
    let mut q40_tokenizer: Option<String> = None;
    let mut populate_engram_onepass = false;
    let mut prime_out: Option<String> = None;
    let mut pop_model_path: Option<String> = None;
    let mut pop_out_dir: Option<String> = None;
    let mut pop_domains: u32 = 10;
    let mut pop_seed: u64 = 0x2D2D_2026_0001;
    let mut pop_v1_shard: Option<String> = None;
    let mut chunk_bwd_scan = false;
    let mut opt_low_state = false;
    let mut direct_readout = false;
    let mut init_qwen4_bundle: Option<String> = None;
    let mut freeze_embed_readout_steps: usize = 0;
    let mut tc_trunk = false;
    let mut s3_harmonics_native = false;
    let mut s3_primary = false;
    let mut s3_bandlimit: usize = 8;
    let mut s3_null = p13_native::S3NullMode::None;
    let mut s3_grad_route = p13_native::S3GradRoute::All;
    let mut s3_grow_steps: [usize; 3] = [0, 0, 0];
    let mut s3_sobolev = false;
    let mut wigner_d = false;
    let mut wigner_d_null = p13_native::WignerDNullArg::None;
    let mut hopf_fibre_mode: i32 = 0;
    let mut uor_addr_tiles: usize = 1024;
    let mut uor_addr4_cb_lr_mult: f32 = 24.0;
    let mut uor_addr4_cb_wd: f32 = 0.05;
    let mut moe_2i2i = false;
    let mut moe_2i2i_delta_start: usize = 0;
    let mut moe_2i2i_delta_ramp: usize = 200;
    let mut moe_2i2i_lr_mult: f32 = 1.0;
    let mut surprise_bwd_keep: f32 = 1.0;
    let mut surprise_bwd_win: usize = 512;
    let mut surprise_bwd_random = false;
    let mut surprise_force_compact = false;
    let mut verify_p3b = false;
    let mut vocab_size_override: Option<usize> = None;
    let mut build_csr_topk: Option<usize> = None;
    let mut distill_uord: Option<String> = None;
    let mut distill_alpha: f32 = 0.0;
    let mut distill_temp: f32 = 1.0;
    let mut export_uord = false;
    let mut eval_csr_recall = false;
    let mut uord_data_path: Option<String> = None;
    let mut uord_total_tokens: usize = 12_288_000;
    let mut uord_top_k: usize = 16;
    let mut uord_tokens_per_shard: usize = 1_228_800;
    let mut csr_topk_list: Vec<usize> = vec![4, 8];
    let mut csr_eval_batches: usize = 8;
    let mut verify_p3c = false;
    let mut verify_p6b2e = false;
    let mut verify_p6b3 = false;
    let mut export_prime_store: Option<String> = None;
    let mut engram_on = false;
    let mut engram_rows: usize = 16384;
    let mut engram_sites: Vec<usize> = Vec::new();
    let mut engram_null_perm = false;
    let mut engram_lr_mult: f32 = 4.0;
    let mut tile4_l2_scale = false;
    let mut train_csr_centroids = false;
    let mut mtp_heads: usize = 0;
    let mut eval_mtp = false;
    let mut rlvr_update = false;
    let mut rlvr_rollouts: Option<String> = None;
    let mut rlvr_steps: usize = 40;
    let mut rlvr_lr: f32 = 5e-4;
    let mut rlvr_kl_beta: f32 = 0.05;
    let mut rlvr_replay_data: Option<String> = None;
    let mut rlvr_replay_every: usize = 0;
    let mut rlvr_neg_scale: f32 = 1.0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--gate1" => {
                is_gate1 = true;
                i += 1;
            }
            "--uorlh-canonical" => {
                weight_code = 7;
                tile4_l2_scale = true;
                moe_2i2i = true;
                moe_2i2i_delta_start = 300;
                moe_2i2i_delta_ramp = 300;
                moe_2i2i_lr_mult = 1.4;
                mem_mode = 10;
                carrier_exact_bwd = true;
                tc_trunk = true;
                s3_primary = true;
                s3_harmonics_native = true;
                s3_bandlimit = 8;
                s3_grow_steps = [400, 900, 1400];
                s3_sobolev = true;
                build_csr_topk = Some(2);
                train_csr_centroids = true;
                mtp_heads = 4;
                engram_on = false;
                println!("[UORLH-CANONICAL] Pure multi-tiered S^3 spherical harmonic preset active (L=1->2->4->8 + Sobolev + SO(2) 2I x 2I + Tile4 + V11-F + CSR2 + MTP4; Engram OFF)");
                i += 1;
            }
            "--smoke-test" => {
                is_gate1 = true;
                smoke_test = true;
                i += 1;
            }
            "--diag-bigram" => {
                is_gate1 = true;
                diag_bigram = true;
                i += 1;
            }
            "--freeze-blocks" => {
                is_gate1 = true;
                freeze_blocks = true;
                i += 1;
            }
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].clone();
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().ok();
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps = args[i + 1].parse().ok();
                i += 2;
            }
            "--seq-len" if i + 1 < args.len() => {
                seq_len = args[i + 1].parse().unwrap_or(256);
                seq_len_explicit = true;
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr = args[i + 1].parse().unwrap_or(0.008);
                i += 2;
            }
            "--eval-every" if i + 1 < args.len() => {
                eval_every = args[i + 1].parse().ok();
                i += 2;
            }
            "--tokens-path" if i + 1 < args.len() => {
                tokens_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--mask-path" if i + 1 < args.len() => {
                mask_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--tokenizer" if i + 1 < args.len() => {
                tokenizer_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" | "--v10-out" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--resume" if i + 1 < args.len() => {
                resume_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--start-cursor" if i + 1 < args.len() => {
                start_cursor = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().ok();
                i += 2;
            }
            "--turn-aligned" => {
                turn_aligned = true;
                i += 1;
            }
            "--router-ema" => {
                router_ema = true;
                i += 1;
            }
            "--clip-norm" if i + 1 < args.len() => {
                clip_norm = args[i + 1].parse().expect("--clip-norm takes a number");
                i += 2;
            }
            "--warmup-frac" if i + 1 < args.len() => {
                warmup_frac = args[i + 1].parse().expect("--warmup-frac takes a number");
                i += 2;
            }
            "--log-every" if i + 1 < args.len() => {
                log_every = args[i + 1].parse().expect("--log-every takes an integer");
                i += 2;
            }
            "--diag-every" if i + 1 < args.len() => {
                diag_every = args[i + 1].parse().expect("--diag-every takes an integer");
                i += 2;
            }
            "--stop-at-step" if i + 1 < args.len() => {
                stop_at_step = args[i + 1].parse().expect("--stop-at-step takes an integer");
                i += 2;
            }
            "--grad-compare" => {
                grad_compare = true;
                i += 1;
            }
            "--grad-compare-steps" if i + 1 < args.len() => {
                grad_compare = true;
                grad_compare_steps = args[i + 1].parse().expect("--grad-compare-steps takes an integer");
                i += 2;
            }
            "--save-every" if i + 1 < args.len() => {
                save_every = args[i + 1].parse().expect("--save-every takes an integer");
                i += 2;
            }
            "--save-at" if i + 1 < args.len() => {
                save_at = args[i + 1].split(',').map(|s| s.trim().parse().expect("--save-at takes comma-separated step numbers")).collect();
                i += 2;
            }
            "--v10-run" if i + 1 < args.len() => {
                v10_run = Some(args[i + 1].clone());
                i += 2;
            }
            "--v10-data" if i + 1 < args.len() => {
                v10_data = Some(args[i + 1].clone());
                i += 2;
            }
            "--v10-selftest" => {
                v10_selftest = true;
                i += 1;
            }
            "--d97-selftest" => {
                d97_selftest = true;
                i += 1;
            }
            "--weight-code" if i + 1 < args.len() => {
                weight_code = match args[i + 1].as_str() {
                    "ternary" | "0" => 0,
                    "e8" | "1" => 1,
                    "hopf" | "2" => 2,
                    "e8v10" | "3" => 3,
                    "hopf2i-ham1" | "4" => 4,
                    "hopf2i-ham2" | "5" => 5,
                    "uor-addr" | "6" => 6,
                    "uor-addr-tile4" | "7" => 7,
                    other => panic!("--weight-code takes ternary, e8, hopf, e8v10, hopf2i-ham1, hopf2i-ham2, uor-addr or uor-addr-tile4 (got {other})"),
                };
                i += 2;
            }
            "--hopf-fibre-mode" if i + 1 < args.len() => {
                hopf_fibre_mode = match args[i + 1].as_str() {
                    "full" => 0,
                    "base-only" => 1,
                    "permuted" => 2,
                    other => panic!("--hopf-fibre-mode takes full, base-only or permuted (got {other})"),
                };
                i += 2;
            }
            "--mem-mode" => {
                mem_mode = match args[i + 1].as_str() {
                    "v10" | "0" => 0,
                    "d1" | "1" => 1,
                    "d2" | "2" => 2,
                    "d2_kshift" | "s1" | "3" => 3,
                    "d2_kshift_tied" | "s2" | "4" => 4,
                    "v11a" | "d2_kshift_tied_q18" | "5" => 5,
                    "v11b" | "d2_kshift_tied_q18_dk16" | "6" => 6,
                    "v11c" | "d2_kshift_tied_q18_dk16_gate" | "7" => 7,
                    "v11d" | "d2_kshift_tied_q18_dk16_gate_q10" | "8" => 8,
                    "v11e" | "d2_kshift_tied_q18_dk16_gate_q10_l3" | "9" => 9,
                    "v11f" | "d2_kshift_tied_q18_dk16_gate_q10_l3_bias" | "10" => 10,
                    other => panic!("--mem-mode takes v10, d1, d2, d2_kshift, d2_kshift_tied, v11a, v11b, v11c, v11d, v11e or v11f (got {other})"),
                };
                i += 2;
            }
            "--carrier-exact-bwd" => {
                carrier_exact_bwd = true;
                i += 1;
            }
            "--norm-true-scale" => {
                norm_true_scale = true;
                i += 1;
            }
            "--mid-norm-penalty" if i + 1 < args.len() => {
                mid_norm_penalty = args[i + 1].parse().expect("--mid-norm-penalty takes a number (lambda)");
                i += 2;
            }
            "--conv-gain-max" if i + 1 < args.len() => {
                conv_gain_max = args[i + 1].parse().expect("--conv-gain-max takes a number (G >= 1.0)");
                i += 2;
            }
            "--w-sh-out-init-q10" if i + 1 < args.len() => {
                w_sh_out_init_q10 = args[i + 1].parse().expect("--w-sh-out-init-q10 takes an integer (Q10)");
                i += 2;
            }
            "--conv-bound-selftest" => {
                conv_bound_selftest = true;
                i += 1;
            }
            "--grad-check" => {
                grad_check = true;
                i += 1;
            }
            "--grad-check-paired" => {
                grad_check_paired = true;
                i += 1;
            }
            "--fwd-check" => {
                fwd_check = true;
                i += 1;
            }
            "--mem-equiv" => {
                mem_equiv = true;
                i += 1;
            }
            "--num-blocks" if i + 1 < args.len() => {
                num_blocks_override = Some(args[i + 1].parse().expect("--num-blocks takes an integer"));
                i += 2;
            }
            "--shared-inter" if i + 1 < args.len() => {
                shared_inter_override = Some(args[i + 1].parse().expect("--shared-inter takes an integer"));
                i += 2;
            }
            "--stage3a-split-block" if i + 1 < args.len() => {
                stage3a_split_block = args[i + 1].parse().expect("--stage3a-split-block takes an integer");
                i += 2;
            }
            "--stage3a-target-frac" if i + 1 < args.len() => {
                stage3a_target_frac = args[i + 1].parse().expect("--stage3a-target-frac takes a float");
                i += 2;
            }
            "--stage3a-mode" if i + 1 < args.len() => {
                stage3a_random = match args[i + 1].as_str() {
                    "gate" => false,
                    "random" => true,
                    other => panic!("--stage3a-mode takes gate or random (got {other})"),
                };
                i += 2;
            }
            "--stage3b-layout" if i + 1 < args.len() => {
                let parts: Vec<usize> = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().parse().expect("--stage3b-layout takes N_LOW,N_UP,N_POST"))
                    .collect();
                assert_eq!(parts.len(), 3, "--stage3b-layout requires exactly 3 comma-separated integers");
                stage3b_layout = Some((parts[0], parts[1], parts[2]));
                i += 2;
            }
            "--stage3b-stride" if i + 1 < args.len() => {
                stage3b_stride = args[i + 1].parse().expect("--stage3b-stride takes an integer");
                i += 2;
            }
            "--stage3b-chunk" if i + 1 < args.len() => {
                stage3b_stride = args[i + 1].parse().expect("--stage3b-chunk takes an integer");
                if stage3b_layout.is_none() {
                    stage3b_layout = Some((4, 4, 4));
                }
                i += 2;
            }
            "--stage3b-cl06" => {
                stage3b_cl06 = true;
                i += 1;
            }
            "--stage3b-cl06-null" if i + 1 < args.len() => {
                stage3b_cl06_null = match args[i + 1].as_str() {
                    "none" => 0,
                    "fixed" => 1,
                    "shuf" => 2,
                    other => panic!("--stage3b-cl06-null takes none, fixed, or shuf (got {other})"),
                };
                stage3b_cl06 = true;
                i += 2;
            }
            "--wigner-d" => {
                wigner_d = true;
                i += 1;
            }
            "--wigner-d-null" if i + 1 < args.len() => {
                wigner_d_null = match args[i + 1].as_str() {
                    "none" => p13_native::WignerDNullArg::None,
                    "perm" => p13_native::WignerDNullArg::Perm,
                    other => panic!("--wigner-d-null takes none or perm (got {other})"),
                };
                wigner_d = true;
                i += 2;
            }
            "--verify-p13-native" => {
                verify_p13_native = true;
                i += 1;
            }
            "--verify-stage2b-ham" => {
                verify_stage2b_ham = true;
                i += 1;
            }
            "--verify-stage3c" => {
                verify_stage3c = true;
                i += 1;
            }
            "--verify-p2a" => {
                verify_p2a = true;
                i += 1;
            }
            "--verify-p2b" => {
                verify_p2b = true;
                i += 1;
            }
            "--verify-p2c" => {
                verify_p2c = true;
                i += 1;
            }
            "--verify-p2d" => {
                verify_p2d = true;
                i += 1;
            }
            "--verify-p3b" => {
                verify_p3b = true;
                i += 1;
            }
            "--vocab-size" | "--smoke-vocab" if i + 1 < args.len() => {
                vocab_size_override = Some(args[i + 1].parse().expect("--vocab-size/--smoke-vocab takes a positive integer"));
                i += 2;
            }
            "--build-csr-topk" if i + 1 < args.len() => {
                build_csr_topk = Some(args[i + 1].parse().expect("--build-csr-topk takes an integer in 1..=16"));
                i += 2;
            }
            "--distill-uord" if i + 1 < args.len() => {
                distill_uord = Some(args[i + 1].clone());
                i += 2;
            }
            "--distill-alpha" if i + 1 < args.len() => {
                distill_alpha = args[i + 1].parse().expect("--distill-alpha takes a float in [0, 1]");
                i += 2;
            }
            "--distill-temp" if i + 1 < args.len() => {
                distill_temp = args[i + 1].parse().expect("--distill-temp takes a float > 0");
                i += 2;
            }
            "--export-uord" => {
                export_uord = true;
                i += 1;
            }
            "--eval-csr-recall" => {
                eval_csr_recall = true;
                i += 1;
            }
            "--data" if i + 1 < args.len() => {
                uord_data_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--tokens" if i + 1 < args.len() => {
                uord_total_tokens = args[i + 1].parse().expect("--tokens takes a positive integer");
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                uord_top_k = args[i + 1].parse().expect("--top-k takes an integer in 1..=64");
                i += 2;
            }
            "--tokens-per-shard" if i + 1 < args.len() => {
                uord_tokens_per_shard = args[i + 1].parse().expect("--tokens-per-shard takes a positive integer");
                i += 2;
            }
            "--csr-topk-list" if i + 1 < args.len() => {
                csr_topk_list = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().parse().expect("--csr-topk-list takes comma-separated ints"))
                    .collect();
                i += 2;
            }
            "--eval-batches" if i + 1 < args.len() => {
                csr_eval_batches = args[i + 1].parse().expect("--eval-batches takes a positive integer");
                i += 2;
            }
            "--verify-p3c" => {
                verify_p3c = true;
                i += 1;
            }
            "--verify-p6b2e" => {
                verify_p6b2e = true;
                i += 1;
            }
            "--train-csr-centroids" => {
                train_csr_centroids = true;
                i += 1;
            }
            "--mtp-heads" if i + 1 < args.len() => {
                mtp_heads = args[i + 1].parse().expect("--mtp-heads takes an integer in 1..=4");
                i += 2;
            }
            "--eval-mtp" => {
                eval_mtp = true;
                i += 1;
            }
            "--rlvr-update" => {
                rlvr_update = true;
                i += 1;
            }
            "--rlvr-rollouts" if i + 1 < args.len() => {
                rlvr_rollouts = Some(args[i + 1].clone());
                i += 2;
            }
            "--rlvr-steps" if i + 1 < args.len() => {
                rlvr_steps = args[i + 1].parse().expect("--rlvr-steps takes a positive integer");
                i += 2;
            }
            "--rlvr-lr" if i + 1 < args.len() => {
                rlvr_lr = args[i + 1].parse().expect("--rlvr-lr takes a float > 0");
                i += 2;
            }
            "--rlvr-kl-beta" if i + 1 < args.len() => {
                rlvr_kl_beta = args[i + 1].parse().expect("--rlvr-kl-beta takes a float >= 0");
                i += 2;
            }
            "--rlvr-replay-data" if i + 1 < args.len() => {
                rlvr_replay_data = Some(args[i + 1].clone());
                i += 2;
            }
            "--rlvr-replay-every" if i + 1 < args.len() => {
                rlvr_replay_every = args[i + 1].parse().expect("--rlvr-replay-every takes a non-negative integer");
                i += 2;
            }
            "--rlvr-neg-scale" if i + 1 < args.len() => {
                rlvr_neg_scale = args[i + 1].parse().expect("--rlvr-neg-scale takes a finite float >= 0");
                assert!(rlvr_neg_scale.is_finite() && rlvr_neg_scale >= 0.0, "--rlvr-neg-scale must be finite and >= 0");
                i += 2;
            }
            "--populate-uort" => {
                populate_uort = true;
                i += 1;
            }
            "--prep-qwen4-uord" => {
                prep_qwen4_uord = true;
                i += 1;
            }
            "--uork-inputs" if i + 1 < args.len() => {
                uork_inputs = Some(args[i + 1].clone());
                i += 2;
            }
            "--q40-tokenizer" if i + 1 < args.len() => {
                q40_tokenizer = Some(args[i + 1].clone());
                i += 2;
            }
            "--populate-engram-onepass" => {
                populate_engram_onepass = true;
                i += 1;
            }
            "--prime-out" if i + 1 < args.len() => {
                prime_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                pop_model_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                pop_out_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--domains" if i + 1 < args.len() => {
                pop_domains = args[i + 1].parse().expect("--domains takes a positive integer");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                let s = args[i + 1].trim();
                pop_seed = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                    u64::from_str_radix(hex, 16).expect("--seed hex u64")
                } else {
                    s.parse().expect("--seed u64")
                };
                i += 2;
            }
            "--v1-shard" if i + 1 < args.len() => {
                pop_v1_shard = Some(args[i + 1].clone());
                i += 2;
            }
            "--chunk-bwd-scan" => {
                chunk_bwd_scan = true;
                i += 1;
            }
            "--opt-low-state" => {
                opt_low_state = true;
                i += 1;
            }
            "--s3-grow-steps" if i + 1 < args.len() => {
                let parts: Vec<usize> = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().parse::<usize>().expect("--s3-grow-steps takes S1,S2,S3 integers"))
                    .collect();
                assert_eq!(parts.len(), 3, "--s3-grow-steps requires exactly 3 comma-separated integers");
                s3_grow_steps = [parts[0], parts[1], parts[2]];
                i += 2;
            }
            "--s3-sobolev" => {
                s3_sobolev = true;
                i += 1;
            }
            "--uor-addr4-cb-lr-mult" if i + 1 < args.len() => {
                uor_addr4_cb_lr_mult = args[i + 1].parse().expect("--uor-addr4-cb-lr-mult takes a float >= 0");
                assert!(uor_addr4_cb_lr_mult.is_finite() && uor_addr4_cb_lr_mult >= 0.0);
                i += 2;
            }
            "--uor-addr4-cb-wd" if i + 1 < args.len() => {
                uor_addr4_cb_wd = args[i + 1].parse().expect("--uor-addr4-cb-wd takes a float >= 0");
                assert!(uor_addr4_cb_wd.is_finite() && uor_addr4_cb_wd >= 0.0);
                i += 2;
            }
            "--moe-2i2i-delta-start" if i + 1 < args.len() => {
                moe_2i2i_delta_start = args[i + 1].parse().expect("--moe-2i2i-delta-start takes a usize");
                i += 2;
            }
            "--moe-2i2i-delta-ramp" if i + 1 < args.len() => {
                moe_2i2i_delta_ramp = args[i + 1].parse().expect("--moe-2i2i-delta-ramp takes a usize");
                i += 2;
            }
            "--moe-2i2i-lr-mult" if i + 1 < args.len() => {
                moe_2i2i_lr_mult = args[i + 1].parse().expect("--moe-2i2i-lr-mult takes a float > 0");
                assert!(moe_2i2i_lr_mult.is_finite() && moe_2i2i_lr_mult > 0.0);
                i += 2;
            }
            "--surprise-bwd-keep" if i + 1 < args.len() => {
                surprise_bwd_keep = args[i + 1].parse().expect("--surprise-bwd-keep takes a float in (0, 1]");
                assert!(surprise_bwd_keep.is_finite() && surprise_bwd_keep > 0.0 && surprise_bwd_keep <= 1.0, "--surprise-bwd-keep must be in (0, 1]");
                i += 2;
            }
            "--surprise-bwd-win" if i + 1 < args.len() => {
                surprise_bwd_win = args[i + 1].parse().expect("--surprise-bwd-win takes an integer >= 64");
                i += 2;
            }
            "--surprise-bwd-random" => {
                surprise_bwd_random = true;
                i += 1;
            }
            "--surprise-force-compact" => {
                surprise_force_compact = true;
                i += 1;
            }
            "--uor-addr-tiles" if i + 1 < args.len() => {
                let k: usize = args[i + 1].parse().expect("--uor-addr-tiles takes an integer in 1..=65536");
                uor_addr_tiles = k.clamp(1, 65_536);
                i += 2;
            }
            "--uor-addr-tile4" => {
                weight_code = 7;
                i += 1;
            }
            "--hopf2i-ham" => {
                weight_code = 5;
                i += 1;
            }
            "--moe-2i2i" => {
                moe_2i2i = true;
                i += 1;
            }
            "--direct-readout" => {
                direct_readout = true;
                i += 1;
            }
            "--init-qwen4-bundle" if i + 1 < args.len() => {
                init_qwen4_bundle = Some(args[i + 1].clone());
                i += 2;
            }
            "--freeze-embed-readout-steps" if i + 1 < args.len() => {
                freeze_embed_readout_steps = args[i + 1].parse().expect("--freeze-embed-readout-steps takes a non-negative integer");
                i += 2;
            }
            "--engram" => {
                engram_on = true;
                i += 1;
            }
            "--engram-rows" if i + 1 < args.len() => {
                engram_rows = args[i + 1].parse().expect("--engram-rows takes a positive integer");
                i += 2;
            }
            "--engram-sites" if i + 1 < args.len() => {
                engram_sites = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().parse::<usize>().expect("--engram-sites takes comma-separated block indices"))
                    .collect();
                i += 2;
            }
            "--engram-null-perm" => {
                engram_null_perm = true;
                i += 1;
            }
            "--engram-lr-mult" if i + 1 < args.len() => {
                engram_lr_mult = args[i + 1].parse().expect("--engram-lr-mult takes a float > 0");
                assert!(engram_lr_mult.is_finite() && engram_lr_mult > 0.0);
                i += 2;
            }
            "--tile4-l2-scale" => {
                tile4_l2_scale = true;
                i += 1;
            }
            "--verify-p6b3" => {
                verify_p6b3 = true;
                i += 1;
            }
            "--export-prime-store" if i + 1 < args.len() => {
                export_prime_store = Some(args[i + 1].clone());
                i += 2;
            }
            "--tc-trunk" => {
                tc_trunk = true;
                i += 1;
            }
            "--s3-harmonics-native" => {
                s3_harmonics_native = true;
                tc_trunk = true;
                i += 1;
            }
            "--s3-primary" => {
                s3_primary = true;
                s3_harmonics_native = true;
                tc_trunk = true;
                i += 1;
            }
            "--s3-bandlimit" | "--s3-lmax" if i + 1 < args.len() => {
                let bl: usize = args[i + 1].parse().expect("--s3-bandlimit takes 1, 2, 4, or 8");
                assert!(matches!(bl, 1 | 2 | 4 | 8), "--s3-bandlimit must be 1, 2, 4, or 8 (got {bl})");
                s3_bandlimit = bl;
                i += 2;
            }
            "--s3-null" if i + 1 < args.len() => {
                s3_null = match args[i + 1].as_str() {
                    "none" => p13_native::S3NullMode::None,
                    "permuted-class" => p13_native::S3NullMode::PermutedClass,
                    "shuffled-2i" => p13_native::S3NullMode::Shuffled2I,
                    "permuted-class-live" => p13_native::S3NullMode::PermutedClassLive,
                    other => panic!(
                        "--s3-null takes none, permuted-class, shuffled-2i, or permuted-class-live (got {other})"
                    ),
                };
                i += 2;
            }
            "--s3-grad-route" if i + 1 < args.len() => {
                s3_grad_route = match args[i + 1].as_str() {
                    "all" => p13_native::S3GradRoute::All,
                    "rotor-only" => p13_native::S3GradRoute::RotorOnly,
                    "damped-0.1" => p13_native::S3GradRoute::Damped01,
                    other => panic!("--s3-grad-route takes all, rotor-only, or damped-0.1 (got {other})"),
                };
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut cfg = match tier.as_str() {
        "2048" | "qwen4-2048" => TIER_QWEN4_2048,
        "1024" | "sub1gb" => TIER_SUB1GB,
        "6m" | "tier3" => TIER_6M,
        "1.5m" | "tier2" => TIER_1_5M,
        _ => TIER_256K,
    };

    if verify_p13_native {
        return p13_native::run_verify_p13_native(cfg);
    }
    if verify_stage2b_ham {
        return p13_native::run_verify_stage2b_ham(cfg);
    }
    if verify_stage3c {
        return p13_native::run_verify_stage3c(cfg);
    }
    if verify_p2a {
        return p13_native::run_verify_p2a();
    }
    if verify_p2b {
        return p13_native::run_verify_p2b();
    }
    if verify_p2c {
        return p13_native::run_verify_p2c();
    }
    if verify_p2d {
        return p13_native::run_verify_p2d();
    }
    if verify_p3b {
        return p13_native::run_verify_p3b(cfg);
    }
    if verify_p3c {
        return p13_native::run_verify_p3c(cfg);
    }
    if verify_p6b2e {
        return p13_native::run_verify_p6b2e();
    }
    if verify_p6b3 {
        return Ok(p13_native::run_verify_p6b3(0)?);
    }
    if let Some(ref ppath) = export_prime_store {
        use uor_r4_core::prime_router::{build_default_r4_prime_store, format_kappa};
        let store = build_default_r4_prime_store();
        let bytes = store.to_bytes();
        if let Some(parent) = Path::new(ppath).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(ppath, &bytes)?;
        println!(
            "[EXPORT-PRIME-STORE] path={ppath} records={} bytes={} manifest_kappa={}",
            store.records.len(),
            bytes.len(),
            format_kappa(&store.manifest_kappa())
        );
        return Ok(());
    }
    if eval_mtp {
        let mpath = pop_model_path.as_deref().ok_or("--eval-mtp requires --model <model.uor-lut>")?;
        let dpath = uord_data_path.as_deref().or(tokens_path.as_deref()).ok_or("--eval-mtp requires --data <clean_direct>")?;
        let eb = batch.unwrap_or(8);
        let es = seq_len;
        return gate1::run_eval_mtp(mpath, dpath, mask_path.as_deref(), csr_eval_batches, eb, es);
    }
    if rlvr_update {
        let mpath = pop_model_path.as_deref().ok_or("--rlvr-update requires --model <in.uor-lut>")?;
        let rpath = rlvr_rollouts.clone().ok_or("--rlvr-update requires --rlvr-rollouts <path.jsonl>")?;
        let loaded = UorlV10Model::load_file(mpath)?;
        let h = &loaded.base.header;
        cfg = TierConfig {
            name: "rlvr",
            num_blocks: h.num_blocks as usize,
            d_model: h.d_model as usize,
            expert_inter: h.expert_inter as usize,
            num_experts: if loaded.base.moe_2i2i.is_some() { 120 } else { h.num_experts as usize },
            top_k: h.top_k as usize,
            num_heads: h.num_heads as usize,
            radial_shells: 4,
            vocab_size: h.vocab_size as usize,
            csr_top_cells: loaded.base.csr_readout.as_ref().map_or(8, |c| c.top_k_cells as usize),
            clifford_slots: 2048,
        };
        weight_code = if loaded.tile4_up.is_some() {
            7
        } else if loaded.ham2_up.is_some() {
            5
        } else {
            3
        };
        mem_mode = loaded.base.mem_mode;
        carrier_exact_bwd = true;
        norm_true_scale = true;
        tc_trunk = true;
        mid_norm_penalty = 4.0;
        conv_gain_max = 1.20;
        direct_readout = loaded.base.direct_readout;
        shared_inter_override = Some(h.shared_inter as usize);
        if cfg.d_model >= 2048 {
            if clip_norm <= 0.0 {
                clip_norm = 1.0;
            }
            router_ema = true;
        } else {
            clip_norm = 1e30;
        }
        chunk_bwd_scan = true;
        opt_low_state = weight_code == 7 || weight_code == 5;
        uor_addr4_cb_lr_mult = 1.0;
        uor_addr4_cb_wd = 0.01;
        s3_primary = loaded.base.s3_primary.is_some();
        s3_harmonics_native = s3_primary;
        s3_bandlimit = loaded.base.s3_primary.as_ref().map_or(8, |p| p.l_max as usize);
        wigner_d = loaded.base.wigner_d.is_some();
        moe_2i2i = loaded.base.moe_2i2i.is_some();
        if let Some(ref sb) = loaded.base.stage3b {
            stage3b_layout = Some((sb.n_low, sb.n_up, sb.n_post));
            stage3b_stride = sb.stride;
            stage3b_cl06 = loaded.base.stage3b_cl06.is_some();
        }
        if build_csr_topk.is_none() {
            build_csr_topk = loaded.base.csr_readout.as_ref().map(|c| c.top_k_cells as usize);
        }
        resume_path = Some(mpath.to_string());
        steps = Some(rlvr_steps);
        lr = rlvr_lr;
        rlvr_rollouts = Some(rpath);
        if log_every == 0 {
            log_every = 10;
        }
        is_gate1 = true;
    }
    if export_uord {
        let mpath = pop_model_path.as_deref().ok_or("--export-uord requires --model <teacher.uor-lut>")?;
        let dpath = uord_data_path.as_deref().or(tokens_path.as_deref()).ok_or("--export-uord requires --data <clean_direct>")?;
        let odir = pop_out_dir.as_deref().ok_or("--export-uord requires --out-dir <dir>")?;
        let eb = batch.unwrap_or(6);
        let es = if seq_len_explicit { seq_len } else { 2048 };
        return gate1::run_export_uord(
            mpath,
            dpath,
            mask_path.as_deref(),
            odir,
            uord_total_tokens,
            uord_top_k,
            uord_tokens_per_shard,
            eb,
            es,
        );
    }
    if eval_csr_recall {
        let mpath = pop_model_path.as_deref().ok_or("--eval-csr-recall requires --model <model.uor-lut>")?;
        let dpath = uord_data_path.as_deref().or(tokens_path.as_deref()).ok_or("--eval-csr-recall requires --data <clean_direct>")?;
        let eb = batch.unwrap_or(6);
        let es = seq_len;
        return gate1::run_eval_csr_recall(mpath, dpath, mask_path.as_deref(), &csr_topk_list, csr_eval_batches, eb, es, train_csr_centroids, out_path.as_deref());
    }
    if populate_uort {
        return run_populate_uort(
            pop_model_path.as_deref().ok_or("--populate-uort requires --model <path.uor-lut>")?,
            pop_out_dir.as_deref().ok_or("--populate-uort requires --out-dir <dir>")?,
            pop_domains,
            pop_seed,
            pop_v1_shard.as_deref(),
        );
    }
    if prep_qwen4_uord {
        let inputs_s = uork_inputs.as_deref().ok_or("--prep-qwen4-uord requires --uork-inputs <comma_paths>")?;
        let tok_p = q40_tokenizer.as_deref().ok_or("--prep-qwen4-uord requires --q40-tokenizer <uorq40_tokenizer.bin>")?;
        let odir = pop_out_dir.as_deref().ok_or("--prep-qwen4-uord requires --out-dir <dir>")?;
        let paths_owned: Vec<&Path> = inputs_s.split(',').map(|s| Path::new(s.trim())).collect();
        let st = uor_r4_core::uorlh_prep::prep_qwen4_uord(
            &paths_owned,
            Path::new(tok_p),
            Path::new(odir),
            16,
            524_288,
        )?;
        println!(
            "[PREP-QWEN4-UORD] total_seqs={} train_seqs={} val_seqs={} seq_len={} out_topk={} train_tokens={} val_tokens={} exact_1to1_coverage_pct={:.4} teacher_top1_in_32k_pct={:.4} shard_count={} manifest_sha256={}",
            st.total_seqs, st.train_seqs, st.val_seqs, st.seq_len, st.out_topk,
            st.train_tokens, st.val_tokens, st.exact_1to1_coverage_pct,
            st.teacher_top1_in_32k_pct, st.shard_count, st.manifest_sha256
        );
        return Ok(());
    }
    if populate_engram_onepass {
        let mpath = pop_model_path.as_deref().ok_or("--populate-engram-onepass requires --model <in.uor-lut>")?;
        let tpath = tokens_path.as_deref().ok_or("--populate-engram-onepass requires --tokens-path <train.tokens.u16>")?;
        let opath = out_path.as_deref().ok_or("--populate-engram-onepass requires --out <out.uor-lut>")?;
        let st = uor_r4_core::uorlh_prep::populate_engram_onepass(
            Path::new(mpath),
            Path::new(tpath),
            Path::new(opath),
            prime_out.as_deref().map(Path::new),
            max_tokens,
        )?;
        println!(
            "[POPULATE-ENGRAM-ONEPASS] tokens_scanned={} sites={} active_rows={}/{} ({:.2}%) prime_store_bytes={} prime_store_kappa={}",
            st.tokens_scanned,
            st.sites_populated,
            st.active_rows,
            st.total_rows,
            100.0 * (st.active_rows as f64) / (st.total_rows.max(1) as f64),
            st.prime_store_bytes,
            st.prime_store_kappa.as_deref().unwrap_or("none")
        );
        return Ok(());
    }
    if grad_check {
        return gradcheck::run_grad_check(cfg);
    }
    if grad_check_paired {
        return gradcheck::run_grad_check_paired(cfg);
    }
    if fwd_check {
        return fwdcheck::run_fwd_check(cfg);
    }
    if mem_equiv {
        return fwdcheck::run_mem_equiv(cfg);
    }
    if v10_selftest {
        return gate1::run_v10_selftest();
    }
    if conv_bound_selftest {
        return gate1::run_conv_bound_selftest();
    }
    if d97_selftest {
        return gate1::run_d97_selftest();
    }

    if is_gate1 {
        let default_batch = if smoke_test {
            4
        } else {
            32
        };
        let default_steps = if smoke_test {
            20
        } else if diag_bigram || freeze_blocks {
            500
        } else if cfg.num_blocks >= 12 {
            16_000
        } else if cfg.d_model == 512 {
            2000
        } else {
            3000
        };
        let eff_steps = steps.unwrap_or(default_steps);
        let eff_eval_every = eval_every.unwrap_or_else(|| {
            if smoke_test {
                10
            } else if diag_bigram || freeze_blocks {
                250
            } else {
                (eff_steps / 8).max(100)
            }
        });
        let eff_out = out_path.unwrap_or_else(|| {
            if diag_bigram {
                format!("{}-bigram.uor-lut", cfg.name)
            } else if freeze_blocks {
                format!("{}-frozen.uor-lut", cfg.name)
            } else if smoke_test {
                format!("{}-smoke.uor-lut", cfg.name)
            } else {
                format!("{}-gate2b.uor-lut", cfg.name)
            }
        });
        if shared_inter_override.is_none() {
            if let Some(ref rp) = resume_path {
                if let Ok(loaded_h) = UorlV10Model::load_file(rp) {
                    if loaded_h.base.header.shared_inter >= 64 {
                        shared_inter_override = Some(loaded_h.base.header.shared_inter as usize);
                    }
                }
            }
        }
        let gcfg = gate1::Gate1Config {
            tier: cfg,
            smoke_test,
            diag_bigram,
            freeze_blocks,
            tokens_path,
            mask_path,
            tokenizer_path,
            out_path: eff_out,
            resume_path,
            start_cursor,
            max_tokens,
            steps: eff_steps,
            batch: batch.unwrap_or(default_batch),
            seq_len: if smoke_test && !seq_len_explicit && seq_len > 64 { 64 } else { seq_len },
            lr,
            eval_every: eff_eval_every,
            turn_aligned,
            clip_norm,
            warmup_frac,
            router_ema,
            log_every,
            diag_every,
            stop_at_step,
            save_steps: {
                let mut v = save_at.clone();
                if save_every > 0 {
                    let last = if stop_at_step > 0 { stop_at_step.min(eff_steps) } else { eff_steps };
                    v.extend((1..=last / save_every).map(|k| k * save_every));
                }
                v.sort_unstable();
                v.dedup();
                v
            },
            grad_compare,
            grad_compare_steps,
            weight_code,
            carrier_exact_bwd,
            norm_true_scale,
            mid_norm_penalty,
            conv_gain_max,
            w_sh_out_init_q10,
            mem_mode,
            v10_run,
            v10_data,
            num_blocks_override,
            shared_inter_override,
            stage3a_split_block,
            stage3a_target_frac,
            stage3a_random,
            stage3b_layout,
            stage3b_stride,
            stage3b_cl06,
            stage3b_cl06_null,
            tc_trunk,
            s3_harmonics_native,
            s3_primary,
            s3_bandlimit,
            s3_null,
            s3_grad_route,
            s3_grow_sched: uor_r4_core::p2b_growth::HarmonicGrowthSchedule {
                steps: s3_grow_steps,
                sobolev: s3_sobolev,
            },
            s3_sobolev,
            wigner_d,
            wigner_d_null,
            hopf_fibre_mode,
            uor_addr_tiles,
            uor_addr4_cb_lr_mult,
            uor_addr4_cb_wd,
            moe_2i2i,
            moe_2i2i_grow_sched: uor_r4_core::p2b_growth::MoE2I2IGrowthSchedule {
                delta_start: moe_2i2i_delta_start,
                delta_ramp: moe_2i2i_delta_ramp,
            },
            moe_2i2i_lr_mult,
            surprise_bwd_keep,
            surprise_bwd_win,
            surprise_bwd_random,
            surprise_force_compact,
            chunk_bwd_scan,
            opt_low_state,
            direct_readout,
            init_qwen4_bundle,
            freeze_embed_readout_steps,
            engram_on,
            engram_rows,
            engram_sites,
            engram_null_perm,
            engram_lr_mult,
            tile4_l2_scale,
            vocab_size_override,
            build_csr_topk,
            distill_uord,
            distill_alpha,
            distill_temp,
            mtp_heads,
            train_csr_centroids,
            rlvr_rollouts: if rlvr_update { rlvr_rollouts } else { None },
            rlvr_kl_beta,
            rlvr_replay_data: if rlvr_update { rlvr_replay_data } else { None },
            rlvr_replay_every: if rlvr_update { rlvr_replay_every } else { 0 },
            rlvr_neg_scale: if rlvr_update { rlvr_neg_scale } else { 1.0 },
        };
        gate1::run_gate1(gcfg)
    } else {
        run_gate0_gpu(cfg, batch.unwrap_or(256), steps.unwrap_or(100))
    }
}

fn read_proc_vm_hwm_kb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let num = rest.split_whitespace().next()?;
            return num.parse::<u64>().ok();
        }
    }
    None
}

fn run_populate_uort(
    model_path: &str,
    out_dir: &str,
    domains: u32,
    seed: u64,
    v1_shard: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let model = UorlV10Model::load_file(model_path)?;
    let out = Path::new(out_dir);
    let manifest = populate_uort_v2_nvme_bank(out, &model, domains, seed)?;
    for sh in &manifest.shards {
        let p = out.join(&sh.filename);
        let st = verify_uort_v2_shard(&p)?;
        assert_eq!(
            st.sha256_hex, sh.sha256_hex,
            "SHA-256 mismatch on {}: {} vs {}",
            p.display(), st.sha256_hex, sh.sha256_hex
        );
    }
    let mut v1_info = String::new();
    if let Some(v1_path) = v1_shard {
        let su = &model.base.blocks[0].shared_up;
        let (rows, cols) = (su.rows, su.cols);
        let mut w_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let sc = (su.row_scale_q15[r] as f32) / 32768.0;
            for c in 0..cols {
                let widx = r * su.words_per_row + (c >> 6);
                let bit = 1u64 << (c & 63);
                let pos = (su.pos_bits[widx] & bit) != 0;
                let neg = (su.neg_bits[widx] & bit) != 0;
                let tr = if pos { 1.0f32 } else if neg { -1.0f32 } else { 0.0f32 };
                w_f32[r * cols + c] = tr * sc;
            }
        }
        let v1_bytes = populate_uort_v1_domain_shard(Path::new(v1_path), "blk0.shared_up", &w_f32, rows, cols)?;
        v1_info = format!(" | v1_shard={v1_path} ({v1_bytes} B)");
    }
    let rss_mb = read_proc_vm_hwm_kb().map_or(-1.0, |kb| kb as f64 / 1024.0);
    println!(
        "[POPULATE-UORT] domains={}/{} verified | disk={:.2} MiB ({} B) | wall={:.4}s ({:.1} MB/s) | peak_rss={:.1} MiB | eff_bpw={:.6} | addressable={:.2}B | 500B={} domains ({:.2} GiB) | 1T={} domains ({:.2} GiB){}",
        manifest.shards.len(),
        domains,
        (manifest.total_disk_bytes as f64) / 1048576.0,
        manifest.total_disk_bytes,
        manifest.wall_sec,
        manifest.throughput_mb_s,
        rss_mb,
        manifest.effective_bpw,
        (manifest.addressable_params as f64) / 1e9,
        manifest.domains_for_500b,
        (manifest.bytes_for_500b as f64) / (1024.0 * 1024.0 * 1024.0),
        manifest.domains_for_1t,
        (manifest.bytes_for_1t as f64) / (1024.0 * 1024.0 * 1024.0),
        v1_info
    );
    Ok(())
}
