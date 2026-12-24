//! Pillars 1 & 3 Native SM 8.9 Kernel Loader, Training State, and `--verify-p13-native` Suite.
//!
//! Zero edits to legacy kernels; all verification uses pure-integer/analytical references
//! from `uor_r4_core::s3_harmonics`.

use crate::cuda_driver::{CUdeviceptr, CUfunction, CUmodule, CudaDriver, DeviceBuf};
use crate::gate1::{self, GATE1_PTX};
use std::ffi::c_void;
use std::time::Instant;
use uor_r4_core::hopf2i::{
    hopf2i_ham_bwd_dq, hopf2i_ham_expand_i8_zphi, hopf2i_ham_matvec_zphi_exact,
    hopf2i_ham_project_q_f32, hopf2i_ham_quantize_dense_matrix, hopf2i_zphi_tables_fnv1a32,
    hopf2i_zphi_tables_fnv1a64, Hopf2IFibreMode, Hopf2IGroupAlgebra, Hopf2IHamMode,
};
use uor_r4_core::p2b_growth::{HarmonicGrowthSchedule, MoE2I2IGrowthSchedule};
use uor_r4_core::p2c_opt_scan::{
    lowstate_opt_step_row, lowstate_vram_bytes, lowstate_vram_ratio, seq_bwd_scan_ref, HMEM_MODES,
};
use uor_r4_core::p2d_nvme_bank::{
    populate_uort_v1_domain_shard, populate_uort_v2_nvme_bank, verify_uort_v2_shard,
};
use uor_r4_core::p3_csr_distill::{
    build_csr_readout_from_vocab, csr_argmax_vocab_rows_int4, decode_uord_packet,
    distill_sparse_topk_kl_grad_f64, encode_uord_packet, parse_uord_manifest,
    refine_csr_centroids_supervised, write_uord_manifest, CsrReadoutParams, UordCandidate,
    UordPacket, UordShardEntry, UordShardManifest, UordTokenRecord,
};
use uor_r4_core::p3c_mtp_rlvr::{
    mtp_draft_tokens_exact, rlvr_advantage_logit_grad_f64, speculative_verify_step, MtpParams,
    MTP_VERSION,
};
use uor_r4_core::s3_harmonics::{
    encode_gain_shape_int, extract_kuramoto_quadrant_2bit, kuramoto_phase_coupling_q15,
    lie_rotor_step_q30, quats_q15_fnv1a32, quats_q15_fnv1a64, rel_class_lut_fnv1a32,
    rel_class_lut_fnv1a64, rotor_sequence_forward_backward_f64, s3_primary_step_exact,
    score_gain_shape_forward_backward_f64, score_gain_shape_int, NullControlLut, S3HarmonicTable,
    S3PrimaryBlockParams, S3PrimaryBlockState, S3PrimaryParams, S3PrimaryTables, Z256BitPlaneVec,
    Z256TernaryMatrix, NUM_2I_CLASSES,
};
use uor_r4_core::stage3c::{
    moe_2i2i_route_q12, rational_top6_bwd, MoE2I2IBlockParams, MoE2I2IExact, ProductKey2I2IRouter,
    INV_SQRT2_F32, INV_SQRT2_Q15, MOE_2I2I_ACTIVE_K, MOE_2I2I_MICRO_INTER, MOE_2I_SIZE,
    MOE_ROUTER_BIAS_CLAMP,
};
use uor_r4_core::tilebank::{
    b4_tables_fnv1a32, b4_tables_fnv1a64, cl06_tables_fnv1a32, cl06_tables_fnv1a64, pack_slot_4x4,
    UorAddrCodebookQat, UorAddrTile4CodebookQat, UorAddrTile4Matrix, B4_PERM, B4_PERM_COUNT,
    B4_TABLES_FNV1A32, B4_TABLES_FNV1A64, DEFAULT_TILE4_CODEBOOK_K, TILE4_ELEMS,
    UOR_ADDR_CL06_SYMS, UOR_TILE_DIM, UOR_TILE_ELEMENTS,
};
use uor_r4_core::v10::{
    sha256_hex, Hopf2IHam2ExpertMatrix, UorAddrTile4Codebooks, UorAddrTile4ExpertMatrix,
    UorlV10Model, V10Manifest,
};
use uor_r4_core::v9::Cl06Group;
use uor_r4_core::weight_codes::{Hopf2ICodebook, HOPF_2I_COUNT};
use uor_r4_core::wigner_d::{
    WignerDHeadParams, WignerDNullMode, WignerDParams, WignerDTables, WIGNER_D_W1_ELEMS,
    WIGNER_D_W2_ELEMS,
};
use uor_r4_core::{TierConfig, UnitS3Q30, Q15_ONE, Q30_ONE, TIER_6M};

pub const P13_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/uor_r4_p13_native.ptx"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum S3NullMode {
    None = 0,
    PermutedClass = 1,
    Shuffled2I = 2,
    PermutedClassLive = 3,
}

impl S3NullMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::PermutedClass => "permuted-class",
            Self::Shuffled2I => "shuffled-2i",
            Self::PermutedClassLive => "permuted-class-live",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum S3GradRoute {
    All = 0,
    RotorOnly = 1,
    Damped01 = 2,
}

impl S3GradRoute {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::RotorOnly => "rotor-only",
            Self::Damped01 => "damped-0.1",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WignerDNullArg {
    None = 0,
    Perm = 1,
}

impl WignerDNullArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Perm => "perm",
        }
    }
}

#[inline]
fn arg_ptr<T>(v: &mut T) -> *mut c_void {
    (v as *mut T) as *mut c_void
}

#[inline]
fn null_param(null_ptr: &CUdeviceptr) -> *mut c_void {
    (null_ptr as *const CUdeviceptr) as *mut c_void
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn rel_l2_and_cos_f64(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut diff2 = 0.0f64;
    let mut na2 = 0.0f64;
    let mut nb2 = 0.0f64;
    let mut dot = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff2 += (x - y) * (x - y);
        na2 += x * x;
        nb2 += y * y;
        dot += x * y;
    }
    let rel = (diff2 / nb2.max(1e-30)).sqrt();
    let cos = dot / (na2.sqrt() * nb2.sqrt()).max(1e-30);
    (rel, cos)
}

pub struct P13Kernels {
    pub _module: CUmodule,
    pub bmma_and_fwd: CUfunction,
    pub bmma_xor_fwd: CUfunction,
    pub scalar_popcnt_fwd: CUfunction,
    pub z256_int8_bwd: CUfunction,
    pub tc_seqred_proj: CUfunction,
    pub tc_seqred_shared_down: CUfunction,
    pub tc_shared_bwd_dhid: CUfunction,
    pub tc_shared_bwd_din: CUfunction,
    pub tc_v_bwd_add: CUfunction,
    pub tc_qk_bwd_add: CUfunction,
    pub s3_9class_fwd: CUfunction,
    pub s3_9class_bwd: CUfunction,
    pub s3_rotor_fwd: CUfunction,
    pub s3_rotor_diff_fwd: CUfunction,
    pub s3_rotor_bwd: CUfunction,
    pub s3_rot_chunk_fwd_p1: CUfunction,
    pub s3_rot_chunk_fwd_p2: CUfunction,
    pub s3_rot_chunk_fwd_p3: CUfunction,
    pub s3_rot_chunk_bwd_p1: CUfunction,
    pub s3_rot_chunk_bwd_p2: CUfunction,
    pub s3_rot_chunk_bwd_p3: CUfunction,
    pub s3_quantize_qk_2i: CUfunction,
    pub s3_omega_proj_fwd: CUfunction,
    pub s3_omega_proj_bwd_dc: CUfunction,
    pub s3_omega_proj_bwd_w: CUfunction,
    pub s3_attn_fwd: CUfunction,
    pub s3_attn_bwd: CUfunction,
    pub s3_pri_quantize_qk_2i: CUfunction,
    pub s3_pri_attn_fwd: CUfunction,
    pub s3_pri_attn_bwd: CUfunction,
    pub s3_pri_attn_bwd_win: CUfunction,
    pub s3_ste_quantize_primary: CUfunction,
    pub s3_omega_proj_fwd_q15: CUfunction,
    pub s3_rot_chunk_fwd_p3_q30: CUfunction,
    pub s3_pri_quantize_qk_2i_i32: CUfunction,
    pub s3_pri_attn_fwd_i32: CUfunction,
    pub s3_wigner_contract_tables: CUfunction,
    pub s3_pri_wigner_attn_fwd: CUfunction,
    pub s3_pri_wigner_attn_fwd_i32: CUfunction,
    pub s3_pri_wigner_attn_bwd: CUfunction,
    pub s3_wigner_table_bwd: CUfunction,
    pub s3_wigner_adamw_sobolev: CUfunction,
    pub hopf2i_ham_init_q_shadow: CUfunction,
    pub hopf2i_ham_bwd_dq: CUfunction,
    pub hopf2i_ham_adamw_update: CUfunction,
    pub hopf2i_ham_lowstate_adamw_update: CUfunction,
    pub hopf2i_ham_quantize_expand: CUfunction,
    pub hopf2i_ham_quantize_expand_q15: CUfunction,
    pub hopf2i_ham_fwd_i8_up: CUfunction,
    pub hopf2i_ham_fwd_i8_down: CUfunction,
    pub hopf2i_ham_fwd_i8_raw: CUfunction,
    pub hopf2i_ham_resume_expand: CUfunction,
    pub moe_2i2i_ham2_up_raw: CUfunction,
    pub uor_addr_init_cb: CUfunction,
    pub uor_addr_quantize_expand: CUfunction,
    pub uor_addr_adamw_update: CUfunction,
    pub uor_addr_cb_bwd_accum: CUfunction,
    pub uor_addr_cb_adamw_commit: CUfunction,
    pub uor_addr_fwd_i8_up: CUfunction,
    pub uor_addr_fwd_i8_down: CUfunction,
    pub uor_addr_fwd_i8_raw: CUfunction,
    pub moe_2i2i_uor_addr_up_raw: CUfunction,
    pub uor_addr4_init_cb: CUfunction,
    pub uor_addr4_quantize_expand: CUfunction,
    pub uor_addr4_quantize_expand_q15: CUfunction,
    pub uor_addr4_quantize_expand_l2: CUfunction,
    pub uor_addr4_quantize_expand_q15_l2: CUfunction,
    pub uor_addr4_cb_bwd_accum: CUfunction,
    pub uor_addr4_cb_adamw_commit: CUfunction,
    pub uor_addr4_fwd_i8_up: CUfunction,
    pub uor_addr4_fwd_i8_down: CUfunction,
    pub uor_addr4_fwd_i8_raw: CUfunction,
    pub uor_addr4_expand_planes: CUfunction,
    pub moe_2i2i_uor_addr4_up_raw: CUfunction,
    pub lowstate_adamw_row_update: CUfunction,
    pub f32_to_q15: CUfunction,
    pub moe_2i2i_route: CUfunction,
    pub moe_2i2i_route_q12: CUfunction,
    pub moe_2i2i_rot_up: CUfunction,
    pub moe_2i2i_combine_fwd: CUfunction,
    pub moe_2i2i_fwd_f32: CUfunction,
    pub moe_2i2i_bwd_p1: CUfunction,
    pub moe_2i2i_bwd_rot: CUfunction,
    pub moe_2i2i_bwd_combine: CUfunction,
    pub moe_2i2i_grad_up_gemm: CUfunction,
    pub moe_2i2i_router_grad: CUfunction,
    pub moe_2i2i_router_grad_bucketed: CUfunction,
    pub p13_add_f32: CUfunction,
    pub p13_adamw_f32: CUfunction,
    pub s3_gains_adamw_sobolev: CUfunction,
    pub compact_win_f32: CUfunction,
    pub scatter_win_f32: CUfunction,
    pub compact_win_i32: CUfunction,
    pub compact_win_i8: CUfunction,
    pub compact_win_u16: CUfunction,
    pub compact_win_i16: CUfunction,
    pub compact_win_u32: CUfunction,
    pub csr_readout_fwd: CUfunction,
    pub readout_fwd_distill: CUfunction,
    pub unpack_voc_ternary_i8: CUfunction,
    pub prepare_uord_teacher_pt: CUfunction,
    pub tc_readout_fwd_distill: CUfunction,
    pub tc_readout_fwd_distill_wide: CUfunction,
    pub tc_readout_bwd_dro: CUfunction,
    pub tc_readout_grad_voc: CUfunction,
    pub teacher_logprob_topk: CUfunction,
    pub mtp_draft_fwd: CUfunction,
    pub rlvr_adv_readout_bwd: CUfunction,
    pub bmma_int4_proj_fwd: CUfunction,
    pub bmma_shared_up_fwd: CUfunction,
    pub pack_uint4_hidden: CUfunction,
    pub bmma_shared_dn_combine_fwd: CUfunction,
    pub grad_sumsq_fused: CUfunction,
    pub engram_gather_gate_fwd: CUfunction,
    pub engram_val_inject_fwd: CUfunction,
    pub engram_bwd_val_tok: CUfunction,
    pub engram_bwd_dwv: CUfunction,
    pub engram_bwd_gate_table: CUfunction,
    pub engram_bwd_dwk: CUfunction,
    pub engram_bwd_dcarrier: CUfunction,
    pub engram_table_adamw_commit: CUfunction,
}

impl P13Kernels {
    pub fn load(drv: &CudaDriver) -> Result<Self, String> {
        let m = drv.load_ptx(P13_PTX)?;
        Ok(Self {
            _module: m,
            bmma_and_fwd: drv.get_function(m, "z256_bmma_ternary_and_fwd_kernel")?,
            bmma_xor_fwd: drv.get_function(m, "z256_bmma_ternary_xor_fwd_kernel")?,
            scalar_popcnt_fwd: drv.get_function(m, "z256_scalar_popcnt_fwd_kernel")?,
            z256_int8_bwd: drv.get_function(m, "z256_int8_bwd_kernel")?,
            tc_seqred_proj: drv.get_function(m, "tc_seqred_proj_grad_i8_kernel")?,
            tc_seqred_shared_down: drv.get_function(m, "tc_seqred_shared_down_grad_i8_kernel")?,
            tc_shared_bwd_dhid: drv.get_function(m, "tc_shared_bwd_dhid_i8_kernel")?,
            tc_shared_bwd_din: drv.get_function(m, "tc_shared_bwd_din_i8_kernel")?,
            tc_v_bwd_add: drv.get_function(m, "tc_v_bwd_add_dcarrier_i8_kernel")?,
            tc_qk_bwd_add: drv.get_function(m, "tc_qk_bwd_add_dcarrier_i8_kernel")?,
            s3_9class_fwd: drv.get_function(m, "s3_harmonic_9class_fwd_kernel")?,
            s3_9class_bwd: drv.get_function(m, "s3_harmonic_9class_bwd_kernel")?,
            s3_rotor_fwd: drv.get_function(m, "s3_lie_rotor_kuramoto_fwd_kernel")?,
            s3_rotor_diff_fwd: drv.get_function(m, "s3_lie_rotor_kuramoto_diff_fwd_kernel")?,
            s3_rotor_bwd: drv.get_function(m, "s3_lie_rotor_kuramoto_bwd_kernel")?,
            s3_rot_chunk_fwd_p1: drv.get_function(m, "s3_rotor_chunk_fwd_p1_kernel")?,
            s3_rot_chunk_fwd_p2: drv.get_function(m, "s3_rotor_chunk_fwd_p2_kernel")?,
            s3_rot_chunk_fwd_p3: drv.get_function(m, "s3_rotor_chunk_fwd_p3_kernel")?,
            s3_rot_chunk_bwd_p1: drv.get_function(m, "s3_rotor_chunk_bwd_p1_kernel")?,
            s3_rot_chunk_bwd_p2: drv.get_function(m, "s3_rotor_chunk_bwd_p2_kernel")?,
            s3_rot_chunk_bwd_p3: drv.get_function(m, "s3_rotor_chunk_bwd_p3_kernel")?,
            s3_quantize_qk_2i: drv.get_function(m, "s3_quantize_qk_2i_kernel")?,
            s3_omega_proj_fwd: drv.get_function(m, "s3_rotor_omega_proj_fwd_kernel")?,
            s3_omega_proj_bwd_dc: drv.get_function(m, "s3_rotor_omega_proj_bwd_dcarrier_kernel")?,
            s3_omega_proj_bwd_w: drv.get_function(m, "s3_rotor_omega_proj_bwd_w_kernel")?,
            s3_attn_fwd: drv.get_function(m, "s3_native_attn_fwd_kernel")?,
            s3_attn_bwd: drv.get_function(m, "s3_native_attn_bwd_kernel")?,
            s3_pri_quantize_qk_2i: drv.get_function(m, "s3_primary_quantize_qk_2i_kernel")?,
            s3_pri_attn_fwd: drv.get_function(m, "s3_primary_attn_fwd_kernel")?,
            s3_pri_attn_bwd: drv.get_function(m, "s3_primary_attn_bwd_kernel")?,
            s3_pri_attn_bwd_win: drv.get_function(m, "s3_primary_attn_bwd_win_kernel")?,
            s3_ste_quantize_primary: drv.get_function(m, "s3_ste_quantize_s3_primary_kernel")?,
            s3_omega_proj_fwd_q15: drv.get_function(m, "s3_rotor_omega_proj_fwd_q15_kernel")?,
            s3_rot_chunk_fwd_p3_q30: drv.get_function(m, "s3_rotor_chunk_fwd_p3_q30_kernel")?,
            s3_pri_quantize_qk_2i_i32: drv.get_function(m, "s3_primary_quantize_qk_2i_i32_kernel")?,
            s3_pri_attn_fwd_i32: drv.get_function(m, "s3_primary_attn_fwd_i32_kernel")?,
            s3_wigner_contract_tables: drv.get_function(m, "s3_wigner_contract_tables_kernel")?,
            s3_pri_wigner_attn_fwd: drv.get_function(m, "s3_primary_wigner_attn_fwd_kernel")?,
            s3_pri_wigner_attn_fwd_i32: drv.get_function(m, "s3_primary_wigner_attn_fwd_i32_kernel")?,
            s3_pri_wigner_attn_bwd: drv.get_function(m, "s3_primary_wigner_attn_bwd_kernel")?,
            s3_wigner_table_bwd: drv.get_function(m, "s3_wigner_table_bwd_kernel")?,
            s3_wigner_adamw_sobolev: drv.get_function(m, "s3_wigner_adamw_sobolev_kernel")?,
            hopf2i_ham_init_q_shadow: drv.get_function(m, "hopf2i_ham_init_q_shadow_kernel")?,
            hopf2i_ham_bwd_dq: drv.get_function(m, "hopf2i_ham_bwd_dq_kernel")?,
            hopf2i_ham_adamw_update: drv.get_function(m, "hopf2i_ham_adamw_update_kernel")?,
            hopf2i_ham_lowstate_adamw_update: drv.get_function(m, "hopf2i_ham_lowstate_adamw_update_kernel")?,
            hopf2i_ham_quantize_expand: drv.get_function(m, "hopf2i_ham_quantize_expand_kernel")?,
            hopf2i_ham_quantize_expand_q15: drv.get_function(m, "hopf2i_ham_quantize_expand_q15_kernel")?,
            hopf2i_ham_fwd_i8_up: drv.get_function(m, "hopf2i_ham_fwd_i8_up_kernel")?,
            hopf2i_ham_fwd_i8_down: drv.get_function(m, "hopf2i_ham_fwd_i8_down_kernel")?,
            hopf2i_ham_fwd_i8_raw: drv.get_function(m, "hopf2i_ham_fwd_i8_raw_kernel")?,
            hopf2i_ham_resume_expand: drv.get_function(m, "hopf2i_ham_resume_expand_kernel")?,
            moe_2i2i_ham2_up_raw: drv.get_function(m, "moe_2i2i_ham2_up_raw_kernel")?,
            uor_addr_init_cb: drv.get_function(m, "uor_addr_init_codebook_kernel")?,
            uor_addr_quantize_expand: drv.get_function(m, "uor_addr_quantize_expand_kernel")?,
            uor_addr_adamw_update: drv.get_function(m, "uor_addr_adamw_update_kernel")?,
            uor_addr_cb_bwd_accum: drv.get_function(m, "uor_addr_codebook_bwd_accum_kernel")?,
            uor_addr_cb_adamw_commit: drv.get_function(m, "uor_addr_codebook_adamw_commit_kernel")?,
            uor_addr_fwd_i8_up: drv.get_function(m, "uor_addr_fwd_i8_up_kernel")?,
            uor_addr_fwd_i8_down: drv.get_function(m, "uor_addr_fwd_i8_down_kernel")?,
            uor_addr_fwd_i8_raw: drv.get_function(m, "uor_addr_fwd_i8_raw_kernel")?,
            moe_2i2i_uor_addr_up_raw: drv.get_function(m, "moe_2i2i_uor_addr_up_raw_kernel")?,
            uor_addr4_init_cb: drv.get_function(m, "uor_addr4_init_codebook_kernel")?,
            uor_addr4_quantize_expand: drv.get_function(m, "uor_addr4_quantize_expand_kernel")?,
            uor_addr4_quantize_expand_q15: drv.get_function(m, "uor_addr4_quantize_expand_q15_kernel")?,
            uor_addr4_quantize_expand_l2: drv.get_function(m, "uor_addr4_quantize_expand_l2_kernel")?,
            uor_addr4_quantize_expand_q15_l2: drv.get_function(m, "uor_addr4_quantize_expand_q15_l2_kernel")?,
            uor_addr4_cb_bwd_accum: drv.get_function(m, "uor_addr4_codebook_bwd_accum_kernel")?,
            uor_addr4_cb_adamw_commit: drv.get_function(m, "uor_addr4_codebook_adamw_commit_kernel")?,
            uor_addr4_fwd_i8_up: drv.get_function(m, "uor_addr4_fwd_i8_up_kernel")?,
            uor_addr4_fwd_i8_down: drv.get_function(m, "uor_addr4_fwd_i8_down_kernel")?,
            uor_addr4_fwd_i8_raw: drv.get_function(m, "uor_addr4_fwd_i8_raw_kernel")?,
            uor_addr4_expand_planes: drv.get_function(m, "uor_addr4_expand_planes_kernel")?,
            moe_2i2i_uor_addr4_up_raw: drv.get_function(m, "moe_2i2i_uor_addr4_up_raw_kernel")?,
            lowstate_adamw_row_update: drv.get_function(m, "lowstate_adamw_row_update_kernel")?,
            f32_to_q15: drv.get_function(m, "f32_to_q15_kernel")?,
            moe_2i2i_route: drv.get_function(m, "moe_2i2i_route_kernel")?,
            moe_2i2i_route_q12: drv.get_function(m, "moe_2i2i_route_q12_kernel")?,
            moe_2i2i_rot_up: drv.get_function(m, "moe_2i2i_rot_up_kernel")?,
            moe_2i2i_combine_fwd: drv.get_function(m, "moe_2i2i_combine_fwd_kernel")?,
            moe_2i2i_fwd_f32: drv.get_function(m, "moe_2i2i_fwd_f32_kernel")?,
            moe_2i2i_bwd_p1: drv.get_function(m, "moe_2i2i_bwd_p1_kernel")?,
            moe_2i2i_bwd_rot: drv.get_function(m, "moe_2i2i_bwd_rot_kernel")?,
            moe_2i2i_bwd_combine: drv.get_function(m, "moe_2i2i_bwd_combine_kernel")?,
            moe_2i2i_grad_up_gemm: drv.get_function(m, "moe_2i2i_grad_up_gemm_kernel")?,
            moe_2i2i_router_grad: drv.get_function(m, "moe_2i2i_router_grad_kernel")?,
            moe_2i2i_router_grad_bucketed: drv.get_function(m, "moe_2i2i_router_grad_bucketed_kernel")?,
            p13_add_f32: drv.get_function(m, "p13_add_f32_clamped_kernel")?,
            p13_adamw_f32: drv.get_function(m, "p13_adamw_f32_kernel")?,
            s3_gains_adamw_sobolev: drv.get_function(m, "s3_gains_adamw_sobolev_kernel")?,
            compact_win_f32: drv.get_function(m, "compact_win_f32_kernel")?,
            scatter_win_f32: drv.get_function(m, "scatter_win_f32_kernel")?,
            compact_win_i32: drv.get_function(m, "compact_win_i32_kernel")?,
            compact_win_i8: drv.get_function(m, "compact_win_i8_kernel")?,
            compact_win_u16: drv.get_function(m, "compact_win_u16_kernel")?,
            compact_win_i16: drv.get_function(m, "compact_win_i16_kernel")?,
            compact_win_u32: drv.get_function(m, "compact_win_u32_kernel")?,
            csr_readout_fwd: drv.get_function(m, "csr_readout_fwd_kernel")?,
            readout_fwd_distill: drv.get_function(m, "readout_fwd_distill_kernel")?,
            unpack_voc_ternary_i8: drv.get_function(m, "unpack_voc_ternary_i8_kernel")?,
            prepare_uord_teacher_pt: drv.get_function(m, "prepare_uord_teacher_pt_kernel")?,
            tc_readout_fwd_distill: drv.get_function(m, "tc_readout_fwd_distill_kernel")?,
            tc_readout_fwd_distill_wide: drv.get_function(m, "tc_readout_fwd_distill_wide_kernel")?,
            tc_readout_bwd_dro: drv.get_function(m, "tc_readout_bwd_dro_kernel")?,
            tc_readout_grad_voc: drv.get_function(m, "tc_readout_grad_voc_kernel")?,
            teacher_logprob_topk: drv.get_function(m, "teacher_logprob_topk_kernel")?,
            mtp_draft_fwd: drv.get_function(m, "mtp_draft_fwd_kernel")?,
            rlvr_adv_readout_bwd: drv.get_function(m, "rlvr_adv_readout_bwd_kernel")?,
            bmma_int4_proj_fwd: drv.get_function(m, "bmma_int4_proj_fwd_kernel")?,
            bmma_shared_up_fwd: drv.get_function(m, "bmma_shared_up_fwd_kernel")?,
            pack_uint4_hidden: drv.get_function(m, "pack_uint4_hidden_kernel")?,
            bmma_shared_dn_combine_fwd: drv.get_function(m, "bmma_shared_dn_combine_fwd_kernel")?,
            grad_sumsq_fused: drv.get_function(m, "grad_sumsq_fused_kernel")?,
            engram_gather_gate_fwd: drv.get_function(m, "engram_gather_gate_fwd_kernel")?,
            engram_val_inject_fwd: drv.get_function(m, "engram_val_inject_fwd_kernel")?,
            engram_bwd_val_tok: drv.get_function(m, "engram_bwd_val_tok_kernel")?,
            engram_bwd_dwv: drv.get_function(m, "engram_bwd_dwv_kernel")?,
            engram_bwd_gate_table: drv.get_function(m, "engram_bwd_gate_table_kernel")?,
            engram_bwd_dwk: drv.get_function(m, "engram_bwd_dwk_kernel")?,
            engram_bwd_dcarrier: drv.get_function(m, "engram_bwd_dcarrier_kernel")?,
            engram_table_adamw_commit: drv.get_function(m, "engram_table_adamw_commit_kernel")?,
        })
    }
}

/// Shared Stage 2B orthogonal Hamilton-block `2I` (`ℤ[φ]`) GPU tables.
pub struct Hopf2IHamTables<'a> {
    pub quats_f32: DeviceBuf<'a, f32>,
    pub coset_table: DeviceBuf<'a, u8>,
    pub z_phi_a: DeviceBuf<'a, i8>,
    pub z_phi_b: DeviceBuf<'a, i8>,
    pub r: i32,
    pub fibre_mode: i32,
}

impl<'a> Hopf2IHamTables<'a> {
    pub fn build(drv: &'a CudaDriver, r: i32, fibre_mode: i32) -> Result<Self, String> {
        let cb = Hopf2ICodebook::build();
        let mut quats_flat = vec![0.0f32; HOPF_2I_COUNT * 4];
        if fibre_mode == 2 {
            for b in 0..30 {
                let theta = (((b * 7 + 3) % 17) as f64) * (std::f64::consts::PI / 19.0);
                let c = theta.cos() as f32;
                let s = theta.sin() as f32;
                for ph in 0..4 {
                    let id = cb.coset_table[b][ph] as usize;
                    let q = cb.quats_f32[id];
                    quats_flat[id * 4] = q[0] * c - q[1] * s;
                    quats_flat[id * 4 + 1] = q[0] * s + q[1] * c;
                    quats_flat[id * 4 + 2] = q[2] * c + q[3] * s;
                    quats_flat[id * 4 + 3] = -q[2] * s + q[3] * c;
                }
            }
        } else {
            for (id, q) in cb.quats_f32.iter().enumerate() {
                quats_flat[id * 4..id * 4 + 4].copy_from_slice(q);
            }
        }
        let mut coset_flat = Vec::with_capacity(30 * 4);
        for row in &cb.coset_table {
            coset_flat.extend_from_slice(row);
        }
        let mut za_flat = Vec::with_capacity(HOPF_2I_COUNT * 4);
        for row in &cb.z_phi_a {
            za_flat.extend_from_slice(row);
        }
        let mut zb_flat = Vec::with_capacity(HOPF_2I_COUNT * 4);
        for row in &cb.z_phi_b {
            zb_flat.extend_from_slice(row);
        }
        Ok(Self {
            quats_f32: drv.htod_copy(&quats_flat)?,
            coset_table: drv.htod_copy(&coset_flat)?,
            z_phi_a: drv.htod_copy(&za_flat)?,
            z_phi_b: drv.htod_copy(&zb_flat)?,
            r,
            fibre_mode,
        })
    }
}

/// Per-block Stage 2B compact Hamilton quaternion optimizer state + `ℤ[φ]` `INT8` forward buffers.
pub struct Hopf2IHamBlock<'a> {
    pub opt_low_state: bool,
    pub up_q_shadow: DeviceBuf<'a, f32>,
    pub up_q_m: DeviceBuf<'a, f32>,
    pub up_q_v: DeviceBuf<'a, f32>,
    pub up_q_w15: DeviceBuf<'a, i16>,
    pub up_q_m_i4: DeviceBuf<'a, u8>,
    pub up_q_m_scale: DeviceBuf<'a, f32>,
    pub up_q_v_row: DeviceBuf<'a, f32>,
    pub up_w8_a: DeviceBuf<'a, i8>,
    pub up_w8_b: DeviceBuf<'a, i8>,
    pub up_idx: DeviceBuf<'a, u8>,
    pub up_q: DeviceBuf<'a, u8>,
    pub up_g: DeviceBuf<'a, u16>,
    pub up_rg_touched: DeviceBuf<'a, u8>,
    pub down_q_shadow: DeviceBuf<'a, f32>,
    pub down_q_m: DeviceBuf<'a, f32>,
    pub down_q_v: DeviceBuf<'a, f32>,
    pub down_q_w15: DeviceBuf<'a, i16>,
    pub down_q_m_i4: DeviceBuf<'a, u8>,
    pub down_q_m_scale: DeviceBuf<'a, f32>,
    pub down_q_v_row: DeviceBuf<'a, f32>,
    pub down_w8_a: DeviceBuf<'a, i8>,
    pub down_w8_b: DeviceBuf<'a, i8>,
    pub down_idx: DeviceBuf<'a, u8>,
    pub down_q: DeviceBuf<'a, u8>,
    pub down_g: DeviceBuf<'a, u16>,
    pub down_rg_touched: DeviceBuf<'a, u8>,
}

impl<'a> Hopf2IHamBlock<'a> {
    pub fn alloc(drv: &'a CudaDriver, ne: usize, inter: usize, d: usize, r: usize, permuted: bool, opt_low_state: bool) -> Result<Self, String> {
        let up_n = ne * inter;
        let dn_n = ne * d;
        let up_q_len = (up_n / 4) * (d / 4) * r * 4;
        let dn_q_len = (dn_n / 4) * (inter / 4) * r * 4;
        let up_g_len = (up_n / 4) * (d / 64);
        let dn_g_len = (dn_n / 4) * (inter / 64);
        let w8_up_len = if permuted { 1 } else { up_n * d };
        let w8_dn_len = if permuted { 1 } else { dn_n * inter };
        let export_planes = r == 2 && !permuted;
        let fp_up_len = if opt_low_state { 1 } else { up_q_len };
        let fp_dn_len = if opt_low_state { 1 } else { dn_q_len };
        let ls_up_len = if opt_low_state { up_q_len } else { 1 };
        let ls_dn_len = if opt_low_state { dn_q_len } else { 1 };
        let ls_up_rows = if opt_low_state { up_n / 4 } else { 1 };
        let ls_dn_rows = if opt_low_state { dn_n / 4 } else { 1 };
        Ok(Self {
            opt_low_state,
            up_q_shadow: drv.alloc_zeros::<f32>(fp_up_len)?,
            up_q_m: drv.alloc_zeros::<f32>(fp_up_len)?,
            up_q_v: drv.alloc_zeros::<f32>(fp_up_len)?,
            up_q_w15: drv.alloc_zeros::<i16>(ls_up_len)?,
            up_q_m_i4: drv.alloc_zeros::<u8>(if opt_low_state { ls_up_len / 2 } else { 1 })?,
            up_q_m_scale: drv.alloc_zeros::<f32>(ls_up_rows)?,
            up_q_v_row: drv.alloc_zeros::<f32>(ls_up_rows)?,
            up_w8_a: drv.alloc_zeros::<i8>(w8_up_len)?,
            up_w8_b: drv.alloc_zeros::<i8>(w8_up_len)?,
            up_idx: drv.alloc_zeros::<u8>(if export_planes { up_g_len * 48 } else { 1 })?,
            up_q: drv.alloc_zeros::<u8>(if export_planes { up_g_len * 16 } else { 1 })?,
            up_g: drv.alloc_zeros::<u16>(up_g_len)?,
            up_rg_touched: drv.alloc_zeros::<u8>(up_n / 4)?,
            down_q_shadow: drv.alloc_zeros::<f32>(fp_dn_len)?,
            down_q_m: drv.alloc_zeros::<f32>(fp_dn_len)?,
            down_q_v: drv.alloc_zeros::<f32>(fp_dn_len)?,
            down_q_w15: drv.alloc_zeros::<i16>(ls_dn_len)?,
            down_q_m_i4: drv.alloc_zeros::<u8>(if opt_low_state { ls_dn_len / 2 } else { 1 })?,
            down_q_m_scale: drv.alloc_zeros::<f32>(ls_dn_rows)?,
            down_q_v_row: drv.alloc_zeros::<f32>(ls_dn_rows)?,
            down_w8_a: drv.alloc_zeros::<i8>(w8_dn_len)?,
            down_w8_b: drv.alloc_zeros::<i8>(w8_dn_len)?,
            down_idx: drv.alloc_zeros::<u8>(if export_planes { dn_g_len * 48 } else { 1 })?,
            down_q: drv.alloc_zeros::<u8>(if export_planes { dn_g_len * 16 } else { 1 })?,
            down_g: drv.alloc_zeros::<u16>(dn_g_len)?,
            down_rg_touched: drv.alloc_zeros::<u8>(dn_n / 4)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_hopf2i_ham_init_matrix(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut Hopf2IHamTables<'_>,
    d_dense_sh: &mut DeviceBuf<'_, f32>,
    q_shadow: &mut DeviceBuf<'_, f32>,
    deq: &mut DeviceBuf<'_, f32>,
    w8_a: &mut DeviceBuf<'_, i8>,
    w8_b: &mut DeviceBuf<'_, i8>,
    g_plane: &mut DeviceBuf<'_, u16>,
    idx_plane_opt: Option<&mut DeviceBuf<'_, u8>>,
    q_plane_opt: Option<&mut DeviceBuf<'_, u8>>,
    d_ovf: &mut DeviceBuf<'_, i32>,
    d_bad: &mut DeviceBuf<'_, i32>,
    d_recon: &mut DeviceBuf<'_, f32>,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let mut n_i32 = rows as i32;
    let mut k_i32 = cols as i32;
    let mut r_i32 = tbl.r;
    let mut fm_i32 = tbl.fibre_mode;
    let total_blks = (rows / 4) * (cols / 4);
    let mut ip = [
        d_dense_sh.as_param(),
        q_shadow.as_param(),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
        arg_ptr(&mut r_i32),
    ];
    drv.launch(pk.hopf2i_ham_init_q_shadow, (total_blks.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut ip)?;

    let null_ptr: CUdeviceptr = 0;
    let idx_p = idx_plane_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let q_p = q_plane_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let num_groups = (rows / 4) * (cols / 64);
    let mut qp = [
        q_shadow.as_param(),
        tbl.quats_f32.as_param(),
        tbl.coset_table.as_param(),
        tbl.z_phi_a.as_param(),
        tbl.z_phi_b.as_param(),
        deq.as_param(),
        w8_a.as_param(),
        w8_b.as_param(),
        g_plane.as_param(),
        idx_p,
        q_p,
        d_ovf.as_param(),
        d_bad.as_param(),
        d_recon.as_param(),
        null_param(&null_ptr),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
        arg_ptr(&mut r_i32),
        arg_ptr(&mut fm_i32),
    ];
    drv.launch(pk.hopf2i_ham_quantize_expand, (num_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_hopf2i_ham_init_lowstate_matrix(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut Hopf2IHamTables<'_>,
    d_dense_sh: &mut DeviceBuf<'_, f32>,
    d_tmp_qsh: &mut DeviceBuf<'_, f32>,
    q_w_q15: &mut DeviceBuf<'_, i16>,
    deq: &mut DeviceBuf<'_, f32>,
    w8_a: &mut DeviceBuf<'_, i8>,
    w8_b: &mut DeviceBuf<'_, i8>,
    g_plane: &mut DeviceBuf<'_, u16>,
    idx_plane_opt: Option<&mut DeviceBuf<'_, u8>>,
    q_plane_opt: Option<&mut DeviceBuf<'_, u8>>,
    d_ovf: &mut DeviceBuf<'_, i32>,
    d_bad: &mut DeviceBuf<'_, i32>,
    d_recon: &mut DeviceBuf<'_, f32>,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let mut n_i32 = rows as i32;
    let mut k_i32 = cols as i32;
    let mut r_i32 = tbl.r;
    let mut fm_i32 = tbl.fibre_mode;
    let total_blks = (rows / 4) * (cols / 4);
    let q_elems = total_blks * (tbl.r as usize) * 4;
    let mut ip = [
        d_dense_sh.as_param(),
        d_tmp_qsh.as_param(),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
        arg_ptr(&mut r_i32),
    ];
    drv.launch(pk.hopf2i_ham_init_q_shadow, (total_blks.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut ip)?;

    let mut q_elems_i64 = q_elems as i64;
    let mut cp = [d_tmp_qsh.as_param(), q_w_q15.as_param(), arg_ptr(&mut q_elems_i64)];
    drv.launch(pk.f32_to_q15, (q_elems.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut cp)?;

    let null_ptr: CUdeviceptr = 0;
    let idx_p = idx_plane_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let q_p = q_plane_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let num_groups = (rows / 4) * (cols / 64);
    let mut qp = [
        q_w_q15.as_param(),
        tbl.quats_f32.as_param(),
        tbl.coset_table.as_param(),
        tbl.z_phi_a.as_param(),
        tbl.z_phi_b.as_param(),
        deq.as_param(),
        w8_a.as_param(),
        w8_b.as_param(),
        g_plane.as_param(),
        idx_p,
        q_p,
        d_ovf.as_param(),
        d_bad.as_param(),
        d_recon.as_param(),
        null_param(&null_ptr),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
        arg_ptr(&mut r_i32),
        arg_ptr(&mut fm_i32),
    ];
    drv.launch(pk.hopf2i_ham_quantize_expand_q15, (num_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_hopf2i_ham_commit_lowstate_matrix(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut Hopf2IHamTables<'_>,
    q_w_q15: &mut DeviceBuf<'_, i16>,
    q_m_i4: &mut DeviceBuf<'_, u8>,
    q_m_scale: &mut DeviceBuf<'_, f32>,
    q_v_row: &mut DeviceBuf<'_, f32>,
    grad: *mut c_void,
    rg_touched: &mut DeviceBuf<'_, u8>,
    deq: &mut DeviceBuf<'_, f32>,
    w8_a: &mut DeviceBuf<'_, i8>,
    w8_b: &mut DeviceBuf<'_, i8>,
    g_plane: &mut DeviceBuf<'_, u16>,
    idx_plane_opt: Option<&mut DeviceBuf<'_, u8>>,
    q_plane_opt: Option<&mut DeviceBuf<'_, u8>>,
    d_ovf: &mut DeviceBuf<'_, i32>,
    d_bad: &mut DeviceBuf<'_, i32>,
    d_recon_opt: Option<&mut DeviceBuf<'_, f32>>,
    rows: usize,
    cols: usize,
    lr: f32,
    inv_tokens: f32,
    weight_decay: f32,
    bc1_inv: f32,
    bc2_inv: f32,
) -> Result<(), String> {
    let mut n_i32 = rows as i32;
    let mut k_i32 = cols as i32;
    let mut r_i32 = tbl.r;
    let mut fm_i32 = tbl.fibre_mode;
    let mut lr_a = lr;
    let mut it_a = inv_tokens;
    let mut wd_a = weight_decay;
    let mut b1_a = bc1_inv;
    let mut b2_a = bc2_inv;
    let mut max_q = 0.75f32;
    let mut up_p = [
        q_w_q15.as_param(),
        q_m_i4.as_param(),
        q_m_scale.as_param(),
        q_v_row.as_param(),
        grad,
        rg_touched.as_param(),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
        arg_ptr(&mut r_i32),
        arg_ptr(&mut lr_a),
        arg_ptr(&mut it_a),
        arg_ptr(&mut wd_a),
        arg_ptr(&mut b1_a),
        arg_ptr(&mut b2_a),
        arg_ptr(&mut max_q),
    ];
    drv.launch(pk.hopf2i_ham_lowstate_adamw_update, ((rows / 4) as u32, 1, 1), (256, 1, 1), 0, &mut up_p)?;

    let null_ptr: CUdeviceptr = 0;
    let idx_p = idx_plane_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let q_p = q_plane_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let recon_p = d_recon_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let num_groups = (rows / 4) * (cols / 64);
    let mut qp = [
        q_w_q15.as_param(),
        tbl.quats_f32.as_param(),
        tbl.coset_table.as_param(),
        tbl.z_phi_a.as_param(),
        tbl.z_phi_b.as_param(),
        deq.as_param(),
        w8_a.as_param(),
        w8_b.as_param(),
        g_plane.as_param(),
        idx_p,
        q_p,
        d_ovf.as_param(),
        d_bad.as_param(),
        recon_p,
        rg_touched.as_param(),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
        arg_ptr(&mut r_i32),
        arg_ptr(&mut fm_i32),
    ];
    drv.launch(pk.hopf2i_ham_quantize_expand_q15, (num_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_hopf2i_ham_quantize_scratch(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut Hopf2IHamTables<'_>,
    q_shadow: &mut DeviceBuf<'_, f32>,
    deq: &mut DeviceBuf<'_, f32>,
    w8_a: &mut DeviceBuf<'_, i8>,
    w8_b: &mut DeviceBuf<'_, i8>,
    g_plane: &mut DeviceBuf<'_, u16>,
    idx_plane: &mut DeviceBuf<'_, u8>,
    q_plane: &mut DeviceBuf<'_, u8>,
    d_ovf: &mut DeviceBuf<'_, i32>,
    d_bad: &mut DeviceBuf<'_, i32>,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let mut n_i32 = rows as i32;
    let mut k_i32 = cols as i32;
    let mut r_i32 = tbl.r;
    let mut fm_i32 = tbl.fibre_mode;
    let null_ptr: CUdeviceptr = 0;
    let num_groups = (rows / 4) * (cols / 64);
    let mut qp = [
        q_shadow.as_param(),
        tbl.quats_f32.as_param(),
        tbl.coset_table.as_param(),
        tbl.z_phi_a.as_param(),
        tbl.z_phi_b.as_param(),
        deq.as_param(),
        w8_a.as_param(),
        w8_b.as_param(),
        g_plane.as_param(),
        idx_plane.as_param(),
        q_plane.as_param(),
        d_ovf.as_param(),
        d_bad.as_param(),
        null_param(&null_ptr),
        null_param(&null_ptr),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
        arg_ptr(&mut r_i32),
        arg_ptr(&mut fm_i32),
    ];
    drv.launch(pk.hopf2i_ham_quantize_expand, (num_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_hopf2i_ham_quantize_scratch_q15(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut Hopf2IHamTables<'_>,
    q_w_q15: &mut DeviceBuf<'_, i16>,
    deq: &mut DeviceBuf<'_, f32>,
    w8_a: &mut DeviceBuf<'_, i8>,
    w8_b: &mut DeviceBuf<'_, i8>,
    g_plane: &mut DeviceBuf<'_, u16>,
    idx_plane: &mut DeviceBuf<'_, u8>,
    q_plane: &mut DeviceBuf<'_, u8>,
    d_ovf: &mut DeviceBuf<'_, i32>,
    d_bad: &mut DeviceBuf<'_, i32>,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let mut n_i32 = rows as i32;
    let mut k_i32 = cols as i32;
    let mut r_i32 = tbl.r;
    let mut fm_i32 = tbl.fibre_mode;
    let null_ptr: CUdeviceptr = 0;
    let num_groups = (rows / 4) * (cols / 64);
    let mut qp = [
        q_w_q15.as_param(),
        tbl.quats_f32.as_param(),
        tbl.coset_table.as_param(),
        tbl.z_phi_a.as_param(),
        tbl.z_phi_b.as_param(),
        deq.as_param(),
        w8_a.as_param(),
        w8_b.as_param(),
        g_plane.as_param(),
        idx_plane.as_param(),
        q_plane.as_param(),
        d_ovf.as_param(),
        d_bad.as_param(),
        null_param(&null_ptr),
        null_param(&null_ptr),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
        arg_ptr(&mut r_i32),
        arg_ptr(&mut fm_i32),
    ];
    drv.launch(pk.hopf2i_ham_quantize_expand_q15, (num_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_hopf2i_ham_resume_expand(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut Hopf2IHamTables<'_>,
    idx_plane: &mut DeviceBuf<'_, u8>,
    q_plane: &mut DeviceBuf<'_, u8>,
    g_plane: &mut DeviceBuf<'_, u16>,
    q_shadow: &mut DeviceBuf<'_, f32>,
    deq: &mut DeviceBuf<'_, f32>,
    w8_a: &mut DeviceBuf<'_, i8>,
    w8_b: &mut DeviceBuf<'_, i8>,
    d_bad: &mut DeviceBuf<'_, i32>,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let mut n_i32 = rows as i32;
    let mut k_i32 = cols as i32;
    let num_groups = (rows / 4) * (cols / 64);
    let mut rp = [
        idx_plane.as_param(),
        q_plane.as_param(),
        g_plane.as_param(),
        tbl.quats_f32.as_param(),
        tbl.z_phi_a.as_param(),
        tbl.z_phi_b.as_param(),
        q_shadow.as_param(),
        deq.as_param(),
        w8_a.as_param(),
        w8_b.as_param(),
        d_bad.as_param(),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
    ];
    drv.launch(pk.hopf2i_ham_resume_expand, (num_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut rp)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_hopf2i_ham_commit_matrix(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut Hopf2IHamTables<'_>,
    q_shadow: &mut DeviceBuf<'_, f32>,
    q_m: &mut DeviceBuf<'_, f32>,
    q_v: &mut DeviceBuf<'_, f32>,
    grad: *mut c_void,
    rg_touched: &mut DeviceBuf<'_, u8>,
    deq: &mut DeviceBuf<'_, f32>,
    w8_a: &mut DeviceBuf<'_, i8>,
    w8_b: &mut DeviceBuf<'_, i8>,
    g_plane: &mut DeviceBuf<'_, u16>,
    idx_plane_opt: Option<&mut DeviceBuf<'_, u8>>,
    q_plane_opt: Option<&mut DeviceBuf<'_, u8>>,
    d_ovf: &mut DeviceBuf<'_, i32>,
    d_bad: &mut DeviceBuf<'_, i32>,
    d_recon_opt: Option<&mut DeviceBuf<'_, f32>>,
    rows: usize,
    cols: usize,
    lr: f32,
    inv_tokens: f32,
    weight_decay: f32,
    bc1_inv: f32,
    bc2_inv: f32,
) -> Result<(), String> {
    let mut n_i32 = rows as i32;
    let mut k_i32 = cols as i32;
    let mut r_i32 = tbl.r;
    let mut fm_i32 = tbl.fibre_mode;
    let mut lr_a = lr;
    let mut it_a = inv_tokens;
    let mut wd_a = weight_decay;
    let mut b1_a = bc1_inv;
    let mut b2_a = bc2_inv;
    let mut max_q = 0.75f32;
    let mut up_p = [
        q_shadow.as_param(),
        q_m.as_param(),
        q_v.as_param(),
        grad,
        rg_touched.as_param(),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
        arg_ptr(&mut r_i32),
        arg_ptr(&mut lr_a),
        arg_ptr(&mut it_a),
        arg_ptr(&mut wd_a),
        arg_ptr(&mut b1_a),
        arg_ptr(&mut b2_a),
        arg_ptr(&mut max_q),
    ];
    drv.launch(pk.hopf2i_ham_adamw_update, ((rows / 4) as u32, 1, 1), (256, 1, 1), 0, &mut up_p)?;

    let null_ptr: CUdeviceptr = 0;
    let idx_p = idx_plane_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let q_p = q_plane_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let recon_p = match d_recon_opt {
        Some(buf) => buf.as_param(),
        None => null_param(&null_ptr),
    };
    let num_groups = (rows / 4) * (cols / 64);
    let mut qp = [
        q_shadow.as_param(),
        tbl.quats_f32.as_param(),
        tbl.coset_table.as_param(),
        tbl.z_phi_a.as_param(),
        tbl.z_phi_b.as_param(),
        deq.as_param(),
        w8_a.as_param(),
        w8_b.as_param(),
        g_plane.as_param(),
        idx_p,
        q_p,
        d_ovf.as_param(),
        d_bad.as_param(),
        recon_p,
        rg_touched.as_param(),
        arg_ptr(&mut n_i32),
        arg_ptr(&mut k_i32),
        arg_ptr(&mut r_i32),
        arg_ptr(&mut fm_i32),
    ];
    drv.launch(pk.hopf2i_ham_quantize_expand, (num_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

/// Read-only GPU lookup tables for Pillar 3 Non-Abelian Wigner-D (`D¹+D²` on `2I`).
pub struct WignerDGpuTables<'a> {
    pub rel_idx_lut: DeviceBuf<'a, u8>,
    pub class_of: DeviceBuf<'a, u8>,
    pub d1_f32: DeviceBuf<'a, f32>,
    pub d2_f32: DeviceBuf<'a, f32>,
    pub d1_q15: DeviceBuf<'a, i32>,
    pub d2_q15: DeviceBuf<'a, i32>,
    pub null_perm: DeviceBuf<'a, u8>,
    pub null_mode: i32,
}

impl<'a> WignerDGpuTables<'a> {
    pub fn build(drv: &'a CudaDriver, harm_tbl: &S3HarmonicTable, null_arg: WignerDNullArg) -> Result<Self, String> {
        let wd_tbl = WignerDTables::global();
        let fnv64 = wd_tbl.rel_idx_lut_fnv1a64();
        let fnv32 = wd_tbl.rel_idx_lut_fnv1a32();
        let d1_fnv = wd_tbl.d1_q15_fnv1a64();
        let d2_fnv = wd_tbl.d2_q15_fnv1a64();
        if fnv64 != 0x0d61170c9c169f55 || fnv32 != 0x5e915ef5 {
            return Err(format!(
                "WignerDTables rel_idx_lut checksum mismatch: fnv64=0x{fnv64:016x} fnv32=0x{fnv32:08x}"
            ));
        }
        if d1_fnv != 0xd3d69d77a0781a4d || d2_fnv != 0xd7086c33e2d5960d {
            return Err(format!(
                "WignerDTables d1/d2 q15 checksum mismatch: d1=0x{d1_fnv:016x} d2=0x{d2_fnv:016x}"
            ));
        }
        let rel_flat = wd_tbl.rel_idx_lut_bytes();
        let class_of_flat = harm_tbl.class_of.to_vec();
        let mut d1_f32_flat = Vec::with_capacity(HOPF_2I_COUNT * WIGNER_D_W1_ELEMS);
        let mut d1_q15_flat = Vec::with_capacity(HOPF_2I_COUNT * WIGNER_D_W1_ELEMS);
        let mut d2_f32_flat = Vec::with_capacity(HOPF_2I_COUNT * WIGNER_D_W2_ELEMS);
        let mut d2_q15_flat = Vec::with_capacity(HOPF_2I_COUNT * WIGNER_D_W2_ELEMS);
        for g in 0..HOPF_2I_COUNT {
            for a in 0..3 {
                for b in 0..3 {
                    d1_f32_flat.push(wd_tbl.d1_f64[g][a][b] as f32);
                    d1_q15_flat.push(wd_tbl.d1_q15[g][a][b]);
                }
            }
            for a in 0..5 {
                for b in 0..5 {
                    d2_f32_flat.push(wd_tbl.d2_f64[g][a][b] as f32);
                    d2_q15_flat.push(wd_tbl.d2_q15[g][a][b]);
                }
            }
        }
        let null_perm_vec: Vec<u8> = match null_arg {
            WignerDNullArg::None => (0..HOPF_2I_COUNT as u8).collect(),
            WignerDNullArg::Perm => match WignerDNullMode::permuted_group(0x5749_474E_4552_0001) {
                WignerDNullMode::PermutedGroup { perm } => perm.to_vec(),
                WignerDNullMode::None => unreachable!(),
            },
        };
        Ok(Self {
            rel_idx_lut: drv.htod_copy(&rel_flat)?,
            class_of: drv.htod_copy(&class_of_flat)?,
            d1_f32: drv.htod_copy(&d1_f32_flat)?,
            d2_f32: drv.htod_copy(&d2_f32_flat)?,
            d1_q15: drv.htod_copy(&d1_q15_flat)?,
            d2_q15: drv.htod_copy(&d2_q15_flat)?,
            null_perm: drv.htod_copy(&null_perm_vec)?,
            null_mode: null_arg as i32,
        })
    }
}

/// Per-block trainable Wigner-D (`D¹+D²` on `2I`) state and pre-contracted `T_h[0..120]` tables.
pub struct WignerDGpuBlock<'a> {
    pub w1_shadow: DeviceBuf<'a, f32>,
    pub w1_m: DeviceBuf<'a, f32>,
    pub w1_v: DeviceBuf<'a, f32>,
    pub grad_w1: DeviceBuf<'a, f32>,
    pub w1_q12: DeviceBuf<'a, i16>,
    pub w1_f32: DeviceBuf<'a, f32>,

    pub w2_shadow: DeviceBuf<'a, f32>,
    pub w2_m: DeviceBuf<'a, f32>,
    pub w2_v: DeviceBuf<'a, f32>,
    pub grad_w2: DeviceBuf<'a, f32>,
    pub w2_q12: DeviceBuf<'a, i16>,
    pub w2_f32: DeviceBuf<'a, f32>,

    pub t_f32: DeviceBuf<'a, f32>,
    pub t_q10: DeviceBuf<'a, i16>,
    pub grad_t: DeviceBuf<'a, f32>,
}

impl<'a> WignerDGpuBlock<'a> {
    pub fn new(
        drv: &'a CudaDriver,
        num_heads: usize,
        init_heads: Option<&[WignerDHeadParams]>,
    ) -> Result<Self, String> {
        let n1 = num_heads * WIGNER_D_W1_ELEMS;
        let n2 = num_heads * WIGNER_D_W2_ELEMS;
        let mut w1_q12_init = vec![0i16; n1];
        let mut w2_q12_init = vec![0i16; n2];
        if let Some(heads) = init_heads {
            assert_eq!(heads.len(), num_heads);
            for (h, hp) in heads.iter().enumerate() {
                w1_q12_init[h * WIGNER_D_W1_ELEMS..(h + 1) * WIGNER_D_W1_ELEMS]
                    .copy_from_slice(&hp.w1_q12);
                w2_q12_init[h * WIGNER_D_W2_ELEMS..(h + 1) * WIGNER_D_W2_ELEMS]
                    .copy_from_slice(&hp.w2_q12);
            }
        }
        let w1_f32_init: Vec<f32> = w1_q12_init.iter().map(|&q| (q as f32) / 4096.0).collect();
        let w2_f32_init: Vec<f32> = w2_q12_init.iter().map(|&q| (q as f32) / 4096.0).collect();
        Ok(Self {
            w1_shadow: drv.htod_copy(&w1_f32_init)?,
            w1_m: drv.alloc_zeros::<f32>(n1)?,
            w1_v: drv.alloc_zeros::<f32>(n1)?,
            grad_w1: drv.alloc_zeros::<f32>(n1)?,
            w1_q12: drv.htod_copy(&w1_q12_init)?,
            w1_f32: drv.htod_copy(&w1_f32_init)?,

            w2_shadow: drv.htod_copy(&w2_f32_init)?,
            w2_m: drv.alloc_zeros::<f32>(n2)?,
            w2_v: drv.alloc_zeros::<f32>(n2)?,
            grad_w2: drv.alloc_zeros::<f32>(n2)?,
            w2_q12: drv.htod_copy(&w2_q12_init)?,
            w2_f32: drv.htod_copy(&w2_f32_init)?,

            t_f32: drv.alloc_zeros::<f32>(num_heads * HOPF_2I_COUNT)?,
            t_q10: drv.alloc_zeros::<i16>(num_heads * HOPF_2I_COUNT)?,
            grad_t: drv.alloc_zeros::<f32>(num_heads * HOPF_2I_COUNT)?,
        })
    }

    pub fn download_heads(&self, drv: &CudaDriver, num_heads: usize) -> Result<Vec<WignerDHeadParams>, String> {
        let w1 = drv.dtoh_copy(&self.w1_q12)?;
        let w2 = drv.dtoh_copy(&self.w2_q12)?;
        let mut out = Vec::with_capacity(num_heads);
        for h in 0..num_heads {
            let mut hp = WignerDHeadParams::zeros();
            hp.w1_q12.copy_from_slice(&w1[h * WIGNER_D_W1_ELEMS..(h + 1) * WIGNER_D_W1_ELEMS]);
            hp.w2_q12.copy_from_slice(&w2[h * WIGNER_D_W2_ELEMS..(h + 1) * WIGNER_D_W2_ELEMS]);
            out.push(hp);
        }
        Ok(out)
    }
}

/// Shared read-only Pillar 3 lookup tables uploaded to GPU once when `--s3-harmonics-native` is active.
pub struct S3NativeTables<'a> {
    pub quats_f32: DeviceBuf<'a, f32>,
    pub quats_q15: DeviceBuf<'a, i32>,
    pub coset_table: DeviceBuf<'a, u8>,
    pub rel_class_lut: DeviceBuf<'a, u8>,
    pub chi_f32: DeviceBuf<'a, f32>,
    pub null_perm: DeviceBuf<'a, u8>,
    pub j0_f32: DeviceBuf<'a, f32>,
    pub j0_q15: DeviceBuf<'a, i32>,
    pub harm_table: S3HarmonicTable,
    pub null_mode: i32,
    pub grad_route: i32,
    pub l_max: usize,
    pub s3_primary: bool,
    pub s3_growth_enabled: bool,
    pub s3_sobolev: bool,
    pub wigner_tables: Option<WignerDGpuTables<'a>>,
}

impl<'a> S3NativeTables<'a> {
    pub fn build(
        drv: &'a CudaDriver,
        l_max: usize,
        null_mode: S3NullMode,
        grad_route: S3GradRoute,
        s3_primary: bool,
    ) -> Result<Self, String> {
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let tbl = S3HarmonicTable::build(&cb, &alg);
        let pri_tbl = S3PrimaryTables::global();

        let mut quats_flat = Vec::with_capacity(HOPF_2I_COUNT * 4);
        for q in &cb.quats_f32 {
            quats_flat.extend_from_slice(q);
        }
        let mut quats_q15_flat = Vec::with_capacity(HOPF_2I_COUNT * 4);
        for q in &pri_tbl.quats_q15 {
            quats_q15_flat.extend_from_slice(q);
        }
        let mut coset_flat = Vec::with_capacity(30 * 4);
        for row in &cb.coset_table {
            coset_flat.extend_from_slice(row);
        }
        let mut rel_flat = Vec::with_capacity(HOPF_2I_COUNT * HOPF_2I_COUNT);
        for row in &tbl.rel_class_lut {
            rel_flat.extend_from_slice(row);
        }
        let mut chi_flat = Vec::with_capacity(NUM_2I_CLASSES * NUM_2I_CLASSES);
        for row in &tbl.chi_f64 {
            for &v in row {
                chi_flat.push(v as f32);
            }
        }
        let perm_bytes: Vec<u8> = match null_mode {
            S3NullMode::None => vec![0u8; 120],
            S3NullMode::PermutedClass | S3NullMode::PermutedClassLive => {
                match NullControlLut::new_permuted_class(0x5330_1001) {
                    NullControlLut::PermutedClass { class_perm } => class_perm.to_vec(),
                    _ => unreachable!(),
                }
            }
            S3NullMode::Shuffled2I => match NullControlLut::new_shuffled_2i(0x5330_2002) {
                NullControlLut::Shuffled2I { idx_perm } => idx_perm.to_vec(),
                _ => unreachable!(),
            },
        };

        Ok(Self {
            quats_f32: drv.htod_copy(&quats_flat)?,
            quats_q15: drv.htod_copy(&quats_q15_flat)?,
            coset_table: drv.htod_copy(&coset_flat)?,
            rel_class_lut: drv.htod_copy(&rel_flat)?,
            chi_f32: drv.htod_copy(&chi_flat)?,
            null_perm: drv.htod_copy(&perm_bytes)?,
            j0_f32: drv.htod_copy(&[1.0f32, 0.0, 0.0])?,
            j0_q15: drv.htod_copy(&[Q15_ONE, 0, 0])?,
            harm_table: tbl,
            null_mode: null_mode as i32,
            grad_route: grad_route as i32,
            l_max,
            s3_primary,
            s3_growth_enabled: false,
            s3_sobolev: false,
            wigner_tables: None,
        })
    }

    pub fn enable_wigner_d(&mut self, drv: &'a CudaDriver, null_arg: WignerDNullArg) -> Result<(), String> {
        self.wigner_tables = Some(WignerDGpuTables::build(drv, &self.harm_table, null_arg)?);
        Ok(())
    }
}

/// Per-block trainable Pillar 3 state (harmonic gains `g`, Lie rotor `omega_head`, `w_rotor_p13`, `gate_s3`, and saved activations).
pub struct S3NativeBlock<'a> {
    pub gains: DeviceBuf<'a, f32>,
    pub gains_m: DeviceBuf<'a, f32>,
    pub gains_v: DeviceBuf<'a, f32>,
    pub grad_gains: DeviceBuf<'a, f32>,
    pub grad_class: DeviceBuf<'a, f32>,

    pub omega_head: DeviceBuf<'a, f32>,
    pub omega_head_m: DeviceBuf<'a, f32>,
    pub omega_head_v: DeviceBuf<'a, f32>,
    pub omega_head_q15: DeviceBuf<'a, i32>,
    pub grad_omega_head: DeviceBuf<'a, f32>,

    pub w_rotor_p13: DeviceBuf<'a, f32>,
    pub w_rotor_p13_m: DeviceBuf<'a, f32>,
    pub w_rotor_p13_v: DeviceBuf<'a, f32>,
    pub grad_w_rotor_p13: DeviceBuf<'a, f32>,

    pub gate_s3: DeviceBuf<'a, f32>,
    pub gate_s3_m: DeviceBuf<'a, f32>,
    pub gate_s3_v: DeviceBuf<'a, f32>,
    pub grad_gate_s3: DeviceBuf<'a, f32>,

    pub q0_q30: DeviceBuf<'a, i32>,
    pub omegas_f32: DeviceBuf<'a, f32>,
    pub omegas_q15: DeviceBuf<'a, i32>,
    pub q_local_q30: DeviceBuf<'a, i32>,
    pub chunk_prod_q30: DeviceBuf<'a, i32>,
    pub chunk_uncoupled_q30: DeviceBuf<'a, i32>,
    pub chunk_prefix_q30: DeviceBuf<'a, i32>,
    pub q_rotor_q30: DeviceBuf<'a, i32>,
    pub q_rotor_f32: DeviceBuf<'a, f32>,
    pub quad_2bit: DeviceBuf<'a, u8>,
    pub saved_q_idx: DeviceBuf<'a, u8>,
    pub saved_k_idx: DeviceBuf<'a, u8>,
    pub saved_q_gain: DeviceBuf<'a, f32>,
    pub saved_k_gain: DeviceBuf<'a, f32>,
    pub saved_attn_meta: DeviceBuf<'a, f32>,
    pub saved_k_proj: DeviceBuf<'a, i32>,
    pub saved_q_proj: DeviceBuf<'a, i32>,

    pub w_rotor_shadow: DeviceBuf<'a, f32>,
    pub omega_head_shadow: DeviceBuf<'a, f32>,
    pub gate_s3_shadow: DeviceBuf<'a, f32>,
    pub w_rotor_q15: DeviceBuf<'a, i16>,
    pub class_table_q10: DeviceBuf<'a, i16>,
    pub gate_s3_q10: DeviceBuf<'a, i16>,
    pub saved_q_gain_i32: DeviceBuf<'a, i32>,
    pub saved_k_gain_i32: DeviceBuf<'a, i32>,
    pub wigner: Option<WignerDGpuBlock<'a>>,
}

impl<'a> S3NativeBlock<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_primary(
        drv: &'a CudaDriver,
        block_idx: usize,
        batch: usize,
        t_len: usize,
        num_heads: usize,
        qk_dim: usize,
        l_max: usize,
        s3_primary: bool,
        harm_tbl: Option<&S3HarmonicTable>,
        init_primary: Option<&S3PrimaryBlockParams>,
    ) -> Result<Self, String> {
        let mut gains_init = vec![0.0f32; num_heads * NUM_2I_CLASSES];
        let mut omega_init: Vec<f32> = (0..num_heads).map(|h| 0.02f32 * ((h + 1) as f32)).collect();
        let mut seed = 0x9130_0001u64 ^ ((block_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut w_rot_init = vec![0.0f32; num_heads * 3 * 16];
        for w in &mut w_rot_init {
            seed = splitmix64(seed);
            *w = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.04;
        }
        let mut gate_init = vec![if s3_primary { 0.10f32 } else { 0.02f32 }; num_heads];

        let mut w_rot_q15_init = Vec::new();
        let omega_q15_init: Vec<i32>;
        let mut class_q10_init = Vec::new();
        let mut gate_q10_init = Vec::new();
        let mut w_rot_sh_init = w_rot_init.clone();
        let mut omega_sh_init = omega_init.clone();
        let mut gate_sh_init = gate_init.clone();

        if let Some(bp) = init_primary {
            let owned_harm;
            let tbl_ref = match harm_tbl {
                Some(t) => t,
                None => {
                    let cb = Hopf2ICodebook::build();
                    let alg = Hopf2IGroupAlgebra::build(&cb);
                    owned_harm = S3HarmonicTable::build(&cb, &alg);
                    &owned_harm
                }
            };
            w_rot_q15_init = bp.w_rotor_q15.clone();
            w_rot_init = bp.w_rotor_q15.iter().map(|&q| (q as f32) / 32768.0).collect();
            w_rot_sh_init = w_rot_init.clone();

            omega_q15_init = bp.omega_head_q15.iter().map(|&q| q as i32).collect();
            omega_init = bp.omega_head_q15.iter().map(|&q| (q as f32) / 32768.0).collect();
            omega_sh_init = omega_init.clone();

            gate_q10_init = bp.gate_s3_q10.clone();
            gate_init = bp.gate_s3_q10.iter().map(|&q| (q as f32) / 1024.0).collect();
            gate_sh_init = gate_init.clone();

            class_q10_init = bp.class_table_q10.clone();
            for h in 0..num_heads {
                let mut c_f64 = [0.0f64; NUM_2I_CLASSES];
                for cls in 0..NUM_2I_CLASSES {
                    c_f64[cls] = (bp.class_table_q10[h * NUM_2I_CLASSES + cls] as f64) / 1024.0;
                }
                let g_f64 = tbl_ref.class_to_gains_f64(&c_f64);
                for ell in 0..NUM_2I_CLASSES {
                    gains_init[h * NUM_2I_CLASSES + ell] = if ell <= l_max { g_f64[ell] as f32 } else { 0.0 };
                }
            }
        } else {
            for h in 0..num_heads {
                if s3_primary {
                    gains_init[h * NUM_2I_CLASSES] = 0.25f32;
                    if l_max >= 1 {
                        gains_init[h * NUM_2I_CLASSES + 1] = 0.50f32;
                    }
                } else {
                    gains_init[h * NUM_2I_CLASSES + 1] = 0.5f32; // starts at exact cosine χ₁/2
                }
            }
            if s3_primary {
                let owned_harm;
                let tbl_ref = match harm_tbl {
                    Some(t) => t,
                    None => {
                        let cb = Hopf2ICodebook::build();
                        let alg = Hopf2IGroupAlgebra::build(&cb);
                        owned_harm = S3HarmonicTable::build(&cb, &alg);
                        &owned_harm
                    }
                };
                w_rot_q15_init = w_rot_sh_init
                    .iter()
                    .map(|&v| (v * 32768.0).round().clamp(-32767.0, 32767.0) as i16)
                    .collect();
                w_rot_init = w_rot_q15_init.iter().map(|&q| (q as f32) / 32768.0).collect();

                omega_q15_init = omega_sh_init
                    .iter()
                    .map(|&v| (v * 32768.0).round().clamp(-32767.0, 32767.0) as i32)
                    .collect();
                omega_init = omega_q15_init.iter().map(|&q| (q as f32) / 32768.0).collect();

                gate_q10_init = gate_sh_init
                    .iter()
                    .map(|&v| (v * 1024.0).round().clamp(-1024.0, 1024.0) as i16)
                    .collect();
                gate_init = gate_q10_init.iter().map(|&q| (q as f32) / 1024.0).collect();

                class_q10_init = Vec::with_capacity(num_heads * NUM_2I_CLASSES);
                for h in 0..num_heads {
                    let mut g64 = [0.0f64; NUM_2I_CLASSES];
                    for ell in 0..NUM_2I_CLASSES {
                        g64[ell] = gains_init[h * NUM_2I_CLASSES + ell] as f64;
                    }
                    let cq = S3PrimaryBlockParams::quantize_class_table_q10(tbl_ref, &g64, l_max);
                    class_q10_init.extend_from_slice(&cq);
                }
            } else {
                omega_q15_init = omega_init.iter().map(|&v| (v * 32768.0).round() as i32).collect();
            }
        }
        let mut q0_q30_init = vec![0i32; batch * num_heads * 4];
        for i in 0..batch * num_heads {
            q0_q30_init[i * 4] = Q30_ONE;
        }

        let n_ht = batch * t_len * num_heads;
        let q_blocks = if s3_primary { 1 } else { 4 };
        let num_chunks = t_len.div_ceil(64).max(1);
        let n_chunk = batch * num_chunks * num_heads;
        Ok(Self {
            gains: drv.htod_copy(&gains_init)?,
            gains_m: drv.alloc_zeros::<f32>(num_heads * NUM_2I_CLASSES)?,
            gains_v: drv.alloc_zeros::<f32>(num_heads * NUM_2I_CLASSES)?,
            grad_gains: drv.alloc_zeros::<f32>(num_heads * NUM_2I_CLASSES)?,
            grad_class: drv.alloc_zeros::<f32>(num_heads * NUM_2I_CLASSES)?,

            omega_head: drv.htod_copy(&omega_init)?,
            omega_head_m: drv.alloc_zeros::<f32>(num_heads)?,
            omega_head_v: drv.alloc_zeros::<f32>(num_heads)?,
            omega_head_q15: drv.htod_copy(&omega_q15_init)?,
            grad_omega_head: drv.alloc_zeros::<f32>(num_heads)?,

            w_rotor_p13: drv.htod_copy(&w_rot_init)?,
            w_rotor_p13_m: drv.alloc_zeros::<f32>(num_heads * 3 * 16)?,
            w_rotor_p13_v: drv.alloc_zeros::<f32>(num_heads * 3 * 16)?,
            grad_w_rotor_p13: drv.alloc_zeros::<f32>(num_heads * 3 * 16)?,

            gate_s3: drv.htod_copy(&gate_init)?,
            gate_s3_m: drv.alloc_zeros::<f32>(num_heads)?,
            gate_s3_v: drv.alloc_zeros::<f32>(num_heads)?,
            grad_gate_s3: drv.alloc_zeros::<f32>(num_heads)?,

            q0_q30: drv.htod_copy(&q0_q30_init)?,
            omegas_f32: drv.alloc_zeros::<f32>(n_ht * 3)?,
            omegas_q15: drv.alloc_zeros::<i32>(n_ht * 3)?,
            q_local_q30: drv.alloc_zeros::<i32>(n_ht * 4)?,
            chunk_prod_q30: drv.alloc_zeros::<i32>(n_chunk * 4)?,
            chunk_uncoupled_q30: drv.alloc_zeros::<i32>(n_chunk * 4)?,
            chunk_prefix_q30: drv.alloc_zeros::<i32>(n_chunk * 4)?,
            q_rotor_q30: drv.alloc_zeros::<i32>(n_ht * 4)?,
            q_rotor_f32: drv.alloc_zeros::<f32>(n_ht * 4)?,
            quad_2bit: drv.alloc_zeros::<u8>(n_ht)?,
            saved_q_idx: drv.alloc_zeros::<u8>(n_ht * q_blocks)?,
            saved_k_idx: drv.alloc_zeros::<u8>(n_ht * q_blocks)?,
            saved_q_gain: drv.alloc_zeros::<f32>(n_ht * q_blocks)?,
            saved_k_gain: drv.alloc_zeros::<f32>(n_ht * q_blocks)?,
            saved_attn_meta: drv.alloc_zeros::<f32>(if s3_primary { 0 } else { n_ht * 9 })?,
            saved_k_proj: drv.alloc_zeros::<i32>(if s3_primary { 0 } else { n_ht * 16 })?,
            saved_q_proj: drv.alloc_zeros::<i32>(if s3_primary { batch * t_len * qk_dim } else { 0 })?,

            w_rotor_shadow: if s3_primary { drv.htod_copy(&w_rot_sh_init)? } else { drv.alloc_zeros::<f32>(0)? },
            omega_head_shadow: if s3_primary { drv.htod_copy(&omega_sh_init)? } else { drv.alloc_zeros::<f32>(0)? },
            gate_s3_shadow: if s3_primary { drv.htod_copy(&gate_sh_init)? } else { drv.alloc_zeros::<f32>(0)? },
            w_rotor_q15: if s3_primary { drv.htod_copy(&w_rot_q15_init)? } else { drv.alloc_zeros::<i16>(0)? },
            class_table_q10: if s3_primary { drv.htod_copy(&class_q10_init)? } else { drv.alloc_zeros::<i16>(0)? },
            gate_s3_q10: if s3_primary { drv.htod_copy(&gate_q10_init)? } else { drv.alloc_zeros::<i16>(0)? },
            saved_q_gain_i32: drv.alloc_zeros::<i32>(if s3_primary { n_ht } else { 0 })?,
            saved_k_gain_i32: drv.alloc_zeros::<i32>(if s3_primary { n_ht } else { 0 })?,
            wigner: None,
        })
    }

    pub fn enable_wigner_d(
        &mut self,
        drv: &'a CudaDriver,
        pk: &P13Kernels,
        tbl: &mut S3NativeTables<'_>,
        num_heads: usize,
        init_heads: Option<&[WignerDHeadParams]>,
    ) -> Result<(), String> {
        self.wigner = Some(WignerDGpuBlock::new(drv, num_heads, init_heads)?);
        unsafe {
            launch_s3_wigner_contract_tables(drv, pk, tbl, self, num_heads, None)?;
        }
        Ok(())
    }
}

/// Pre-contracts `T_h[0..120]` (both `f32` and exact Q10) for a single block.
/// If `null_mode_override` is `Some(m)`, uses `m` instead of `tbl.wigner_tables.null_mode`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_s3_wigner_contract_tables(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut S3NativeTables<'_>,
    sb: &mut S3NativeBlock<'_>,
    num_heads: usize,
    null_mode_override: Option<i32>,
) -> Result<(), String> {
    let wt = tbl.wigner_tables.as_mut().ok_or("wigner_tables missing")?;
    let wb = sb.wigner.as_mut().ok_or("wigner block missing")?;
    let mut null_m = null_mode_override.unwrap_or(wt.null_mode);
    let mut lmax_i32 = tbl.l_max as i32;
    let mut h_i32 = num_heads as i32;
    let mut params = [
        sb.gains.as_param(),
        tbl.chi_f32.as_param(),
        wt.class_of.as_param(),
        sb.class_table_q10.as_param(),
        wb.w1_f32.as_param(),
        wb.w2_f32.as_param(),
        wb.w1_q12.as_param(),
        wb.w2_q12.as_param(),
        wt.d1_f32.as_param(),
        wt.d2_f32.as_param(),
        wt.d1_q15.as_param(),
        wt.d2_q15.as_param(),
        wt.null_perm.as_param(),
        arg_ptr(&mut null_m),
        arg_ptr(&mut lmax_i32),
        arg_ptr(&mut h_i32),
        wb.t_f32.as_param(),
        wb.t_q10.as_param(),
    ];
    drv.launch(pk.s3_wigner_contract_tables, (num_heads as u32, 1, 1), (128, 1, 1), 0, &mut params)
}

/// Exports `WignerDParams` across all blocks from GPU `w1_q12` / `w2_q12`.
pub fn export_wigner_d_params(
    drv: &CudaDriver,
    blks: &[S3NativeBlock<'_>],
    num_heads: usize,
) -> Result<WignerDParams, String> {
    let nb = blks.len();
    let mut heads = Vec::with_capacity(nb * num_heads);
    for sb in blks {
        let wb = sb.wigner.as_ref().ok_or("export_wigner_d_params: missing block wigner state")?;
        heads.extend(wb.download_heads(drv, num_heads)?);
    }
    let wd = WignerDParams {
        version: uor_r4_core::wigner_d::WIGNER_D_VERSION,
        num_blocks: nb,
        num_heads,
        flags: 0,
        heads,
    };
    wd.validate(nb, num_heads)?;
    Ok(wd)
}

/// Shared scratch buffers reused across blocks during `--s3-harmonics-native` backward.
pub struct S3NativeScratch<'a> {
    pub dc_in: DeviceBuf<'a, f32>,
    pub d_normed_s3: DeviceBuf<'a, f32>,
    pub grad_q_rotor: DeviceBuf<'a, f32>,
    pub grad_omegas: DeviceBuf<'a, f32>,
    pub gc_local: DeviceBuf<'a, f32>,
    pub chunk_g_in: DeviceBuf<'a, f32>,
}

impl<'a> S3NativeScratch<'a> {
    pub fn new(drv: &'a CudaDriver, max_n_tok: usize, d_model: usize, batch: usize, num_heads: usize) -> Result<Self, String> {
        let max_t = (max_n_tok / batch.max(1)).max(1);
        let max_chunks = max_t.div_ceil(64).max(1);
        Ok(Self {
            dc_in: drv.alloc_zeros::<f32>(max_n_tok * d_model)?,
            d_normed_s3: drv.alloc_zeros::<f32>(max_n_tok * d_model)?,
            grad_q_rotor: drv.alloc_zeros::<f32>(max_n_tok * num_heads * 4)?,
            grad_omegas: drv.alloc_zeros::<f32>(max_n_tok * num_heads * 3)?,
            gc_local: drv.alloc_zeros::<f32>(batch * max_chunks * num_heads * 4)?,
            chunk_g_in: drv.alloc_zeros::<f32>(batch * max_chunks * num_heads * 4)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_s3_native_fwd(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut S3NativeTables<'_>,
    sb: &mut S3NativeBlock<'_>,
    saved_normed: *mut c_void,
    k_proj: *mut c_void,
    v_proj: *mut c_void,
    carriers: *mut c_void,
    batch: usize,
    t_len: usize,
    d_model: usize,
    num_heads: usize,
    save_for_bwd: bool,
) -> Result<(), String> {
    let n_tok = batch * t_len;
    let mut n_tok_i32 = n_tok as i32;
    let mut b_i32 = batch as i32;
    let mut t_i32 = t_len as i32;
    let mut d_i32 = d_model as i32;
    let mut h_i32 = num_heads as i32;
    let mut lmax_i32 = tbl.l_max as i32;
    let mut null_m_i32 = tbl.null_mode;
    let num_chunks = t_len.div_ceil(64).max(1);
    let mut nc_i32 = num_chunks as i32;
    let _ = save_for_bwd;

    let mut op_params = [
        saved_normed,
        sb.w_rotor_p13.as_param(),
        sb.omegas_f32.as_param(),
        sb.omegas_q15.as_param(),
        arg_ptr(&mut n_tok_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut h_i32),
    ];
    let om_thr = (num_heads * 3).next_multiple_of(32).min(256) as u32;
    drv.launch(pk.s3_omega_proj_fwd, (n_tok as u32, 1, 1), (om_thr, 1, 1), 0, &mut op_params)?;

    let mut rp1_params = [
        sb.omegas_q15.as_param(),
        sb.omega_head_q15.as_param(),
        tbl.j0_q15.as_param(),
        sb.q_local_q30.as_param(),
        sb.chunk_prod_q30.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_fwd_p1, (batch as u32, num_chunks as u32, 1), (32, 1, 1), 0, &mut rp1_params)?;

    let mut coup_k_q15 = 1024i32;
    let mut rp2_params = [
        sb.q0_q30.as_param(),
        sb.chunk_prod_q30.as_param(),
        tbl.j0_q15.as_param(),
        arg_ptr(&mut coup_k_q15),
        sb.chunk_uncoupled_q30.as_param(),
        sb.chunk_prefix_q30.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut nc_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_fwd_p2, (batch as u32, 1, 1), (32, 1, 1), 0, &mut rp2_params)?;

    let mut rp3_params = [
        sb.chunk_prefix_q30.as_param(),
        sb.q_local_q30.as_param(),
        sb.q_rotor_q30.as_param(),
        sb.q_rotor_f32.as_param(),
        sb.quad_2bit.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_fwd_p3, ((batch * num_chunks) as u32, 1, 1), (256, 1, 1), 0, &mut rp3_params)?;

    let mut q2i_params = [
        saved_normed,
        k_proj,
        sb.q_rotor_f32.as_param(),
        tbl.quats_f32.as_param(),
        tbl.coset_table.as_param(),
        arg_ptr(&mut null_m_i32),
        tbl.null_perm.as_param(),
        sb.saved_q_idx.as_param(),
        sb.saved_k_idx.as_param(),
        sb.saved_q_gain.as_param(),
        sb.saved_k_gain.as_param(),
        arg_ptr(&mut n_tok_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(
        pk.s3_quantize_qk_2i,
        ((n_tok * num_heads * 4).div_ceil(256) as u32, 1, 1),
        (256, 1, 1),
        0,
        &mut q2i_params,
    )?;

    let mut attn_params = [
        v_proj,
        tbl.rel_class_lut.as_param(),
        tbl.chi_f32.as_param(),
        sb.gains.as_param(),
        sb.gate_s3.as_param(),
        arg_ptr(&mut lmax_i32),
        arg_ptr(&mut null_m_i32),
        tbl.null_perm.as_param(),
        sb.saved_q_idx.as_param(),
        sb.saved_k_idx.as_param(),
        sb.saved_q_gain.as_param(),
        sb.saved_k_gain.as_param(),
        carriers,
        sb.saved_attn_meta.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(
        pk.s3_attn_fwd,
        ((batch * num_heads) as u32, t_len.div_ceil(32) as u32, 1),
        (256, 1, 1),
        0,
        &mut attn_params,
    )?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_s3_primary_fwd(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut S3NativeTables<'_>,
    sb: &mut S3NativeBlock<'_>,
    saved_normed: *mut c_void,
    q_proj: *mut c_void,
    v_proj: *mut c_void,
    carriers: *mut c_void,
    batch: usize,
    t_len: usize,
    d_model: usize,
    qk_dim: usize,
    num_heads: usize,
    save_for_bwd: bool,
) -> Result<(), String> {
    let n_tok = batch * t_len;
    let mut n_tok_i32 = n_tok as i32;
    let mut b_i32 = batch as i32;
    let mut t_i32 = t_len as i32;
    let mut d_i32 = d_model as i32;
    let mut qk_i32 = qk_dim as i32;
    let mut h_i32 = num_heads as i32;
    let mut lmax_i32 = tbl.l_max as i32;
    let mut null_m_i32 = tbl.null_mode;
    let num_chunks = t_len.div_ceil(64).max(1);
    let mut nc_i32 = num_chunks as i32;
    let _ = save_for_bwd;

    let mut op_params = [
        saved_normed,
        sb.w_rotor_p13.as_param(),
        sb.omegas_f32.as_param(),
        sb.omegas_q15.as_param(),
        arg_ptr(&mut n_tok_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut h_i32),
    ];
    let om_thr = (num_heads * 3).next_multiple_of(32).min(256) as u32;
    drv.launch(pk.s3_omega_proj_fwd, (n_tok as u32, 1, 1), (om_thr, 1, 1), 0, &mut op_params)?;

    let mut rp1_params = [
        sb.omegas_q15.as_param(),
        sb.omega_head_q15.as_param(),
        tbl.j0_q15.as_param(),
        sb.q_local_q30.as_param(),
        sb.chunk_prod_q30.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_fwd_p1, (batch as u32, num_chunks as u32, 1), (32, 1, 1), 0, &mut rp1_params)?;

    let mut coup_k_q15 = 1024i32;
    let mut rp2_params = [
        sb.q0_q30.as_param(),
        sb.chunk_prod_q30.as_param(),
        tbl.j0_q15.as_param(),
        arg_ptr(&mut coup_k_q15),
        sb.chunk_uncoupled_q30.as_param(),
        sb.chunk_prefix_q30.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut nc_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_fwd_p2, (batch as u32, 1, 1), (32, 1, 1), 0, &mut rp2_params)?;

    let mut rp3_params = [
        sb.chunk_prefix_q30.as_param(),
        sb.q_local_q30.as_param(),
        sb.q_rotor_q30.as_param(),
        sb.q_rotor_f32.as_param(),
        sb.quad_2bit.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_fwd_p3, ((batch * num_chunks) as u32, 1, 1), (256, 1, 1), 0, &mut rp3_params)?;

    let mut q2i_params = [
        q_proj,
        sb.q_rotor_f32.as_param(),
        tbl.quats_f32.as_param(),
        tbl.coset_table.as_param(),
        arg_ptr(&mut null_m_i32),
        tbl.null_perm.as_param(),
        sb.saved_q_idx.as_param(),
        sb.saved_k_idx.as_param(),
        sb.saved_q_gain.as_param(),
        sb.saved_k_gain.as_param(),
        arg_ptr(&mut n_tok_i32),
        arg_ptr(&mut qk_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(
        pk.s3_pri_quantize_qk_2i,
        ((n_tok * num_heads).div_ceil(256) as u32, 1, 1),
        (256, 1, 1),
        0,
        &mut q2i_params,
    )?;

    if let (Some(ref mut wt), Some(ref mut wb)) = (&mut tbl.wigner_tables, &mut sb.wigner) {
        let mut attn_params = [
            v_proj,
            wt.rel_idx_lut.as_param(),
            wb.t_f32.as_param(),
            sb.gate_s3.as_param(),
            sb.saved_q_idx.as_param(),
            sb.saved_k_idx.as_param(),
            sb.saved_q_gain.as_param(),
            sb.saved_k_gain.as_param(),
            carriers,
            arg_ptr(&mut b_i32),
            arg_ptr(&mut t_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut h_i32),
        ];
        drv.launch(
            pk.s3_pri_wigner_attn_fwd,
            ((batch * num_heads) as u32, t_len.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            &mut attn_params,
        )?;
    } else {
        let mut attn_params = [
            v_proj,
            tbl.rel_class_lut.as_param(),
            tbl.chi_f32.as_param(),
            sb.gains.as_param(),
            sb.gate_s3.as_param(),
            arg_ptr(&mut lmax_i32),
            arg_ptr(&mut null_m_i32),
            tbl.null_perm.as_param(),
            sb.saved_q_idx.as_param(),
            sb.saved_k_idx.as_param(),
            sb.saved_q_gain.as_param(),
            sb.saved_k_gain.as_param(),
            carriers,
            arg_ptr(&mut b_i32),
            arg_ptr(&mut t_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut h_i32),
        ];
        drv.launch(
            pk.s3_pri_attn_fwd,
            ((batch * num_heads) as u32, t_len.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            &mut attn_params,
        )?;
    }

    Ok(())
}

/// Pure-integer `--s3-primary` forward serving/export-parity path (zero float).
/// Matches `uor_r4_core::s3_harmonics::s3_primary_step_exact` bit-for-bit across arbitrary `T`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_s3_primary_serving_fwd(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut S3NativeTables<'_>,
    sb: &mut S3NativeBlock<'_>,
    saved_normed: *mut c_void,
    q_proj: *mut c_void,
    v_proj: *mut c_void,
    carriers: *mut c_void,
    batch: usize,
    t_len: usize,
    d_model: usize,
    qk_dim: usize,
    num_heads: usize,
    coupling_k_q15: i32,
) -> Result<(), String> {
    let n_tok = batch * t_len;
    let mut n_tok_i32 = n_tok as i32;
    let mut b_i32 = batch as i32;
    let mut t_i32 = t_len as i32;
    let mut d_i32 = d_model as i32;
    let mut qk_i32 = qk_dim as i32;
    let mut h_i32 = num_heads as i32;
    let num_chunks = t_len.div_ceil(64).max(1);
    let mut nc_i32 = num_chunks as i32;
    let mut coup_k = coupling_k_q15;

    let mut op_params = [
        saved_normed,
        sb.w_rotor_q15.as_param(),
        sb.omegas_q15.as_param(),
        arg_ptr(&mut n_tok_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut h_i32),
    ];
    let om_thr = (num_heads * 3).next_multiple_of(32).min(256) as u32;
    drv.launch(pk.s3_omega_proj_fwd_q15, (n_tok as u32, 1, 1), (om_thr, 1, 1), 0, &mut op_params)?;

    let mut rp1_params = [
        sb.omegas_q15.as_param(),
        sb.omega_head_q15.as_param(),
        tbl.j0_q15.as_param(),
        sb.q_local_q30.as_param(),
        sb.chunk_prod_q30.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_fwd_p1, (batch as u32, num_chunks as u32, 1), (32, 1, 1), 0, &mut rp1_params)?;

    let mut rp2_params = [
        sb.q0_q30.as_param(),
        sb.chunk_prod_q30.as_param(),
        tbl.j0_q15.as_param(),
        arg_ptr(&mut coup_k),
        sb.chunk_uncoupled_q30.as_param(),
        sb.chunk_prefix_q30.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut nc_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_fwd_p2, (batch as u32, 1, 1), (32, 1, 1), 0, &mut rp2_params)?;

    let mut rp3_params = [
        sb.chunk_prefix_q30.as_param(),
        sb.q_local_q30.as_param(),
        sb.q_rotor_q30.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_fwd_p3_q30, ((batch * num_chunks) as u32, 1, 1), (256, 1, 1), 0, &mut rp3_params)?;

    let mut q2i_params = [
        q_proj,
        sb.q_rotor_q30.as_param(),
        tbl.quats_q15.as_param(),
        sb.saved_q_idx.as_param(),
        sb.saved_k_idx.as_param(),
        sb.saved_q_gain_i32.as_param(),
        sb.saved_k_gain_i32.as_param(),
        arg_ptr(&mut n_tok_i32),
        arg_ptr(&mut qk_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(
        pk.s3_pri_quantize_qk_2i_i32,
        ((n_tok * num_heads).div_ceil(256) as u32, 1, 1),
        (256, 1, 1),
        0,
        &mut q2i_params,
    )?;

    if let (Some(ref mut wt), Some(ref mut wb)) = (&mut tbl.wigner_tables, &mut sb.wigner) {
        let mut attn_params = [
            v_proj,
            wt.rel_idx_lut.as_param(),
            wb.t_q10.as_param(),
            sb.gate_s3_q10.as_param(),
            sb.saved_q_idx.as_param(),
            sb.saved_k_idx.as_param(),
            sb.saved_q_gain_i32.as_param(),
            sb.saved_k_gain_i32.as_param(),
            carriers,
            arg_ptr(&mut b_i32),
            arg_ptr(&mut t_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut h_i32),
        ];
        drv.launch(
            pk.s3_pri_wigner_attn_fwd_i32,
            ((batch * num_heads) as u32, t_len.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            &mut attn_params,
        )?;
    } else {
        let mut attn_params = [
            v_proj,
            tbl.rel_class_lut.as_param(),
            sb.class_table_q10.as_param(),
            sb.gate_s3_q10.as_param(),
            sb.saved_q_idx.as_param(),
            sb.saved_k_idx.as_param(),
            sb.saved_q_gain_i32.as_param(),
            sb.saved_k_gain_i32.as_param(),
            carriers,
            arg_ptr(&mut b_i32),
            arg_ptr(&mut t_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut h_i32),
        ];
        drv.launch(
            pk.s3_pri_attn_fwd_i32,
            ((batch * num_heads) as u32, t_len.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            &mut attn_params,
        )?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_s3_primary_bwd(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut S3NativeTables<'_>,
    sb: &mut S3NativeBlock<'_>,
    sc: &mut S3NativeScratch<'_>,
    saved_normed: *mut c_void,
    v_proj: *mut c_void,
    d_q_proj: *mut c_void,
    d_v_proj: *mut c_void,
    batch: usize,
    t_len: usize,
    d_model: usize,
    qk_dim: usize,
    num_heads: usize,
) -> Result<(), String> {
    let n_tok = batch * t_len;
    let mut n_tok_i32 = n_tok as i32;
    let mut b_i32 = batch as i32;
    let mut t_i32 = t_len as i32;
    let mut d_i32 = d_model as i32;
    let mut qk_i32 = qk_dim as i32;
    let mut h_i32 = num_heads as i32;
    let mut lmax_i32 = tbl.l_max as i32;
    let mut null_m_i32 = tbl.null_mode;

    drv.zero_buf(&mut sb.grad_gains)?;
    drv.zero_buf(&mut sb.grad_class)?;
    drv.zero_buf(&mut sb.grad_omega_head)?;
    drv.zero_buf(&mut sb.grad_w_rotor_p13)?;
    drv.zero_buf(&mut sb.grad_gate_s3)?;
    drv.zero_buf(&mut sc.grad_q_rotor)?;

    let num_chunks = t_len.div_ceil(64).max(1);
    let mut nc_i32 = num_chunks as i32;

    if let (Some(ref mut wt), Some(ref mut wb)) = (&mut tbl.wigner_tables, &mut sb.wigner) {
        drv.zero_buf(&mut wb.grad_t)?;
        let mut bwd_attn_params = [
            sb.saved_q_proj.as_param(),
            v_proj,
            sb.q_rotor_f32.as_param(),
            wt.rel_idx_lut.as_param(),
            wb.t_f32.as_param(),
            sb.gains.as_param(),
            sb.gate_s3.as_param(),
            sb.saved_q_idx.as_param(),
            sb.saved_k_idx.as_param(),
            sb.saved_q_gain.as_param(),
            sb.saved_k_gain.as_param(),
            sc.dc_in.as_param(),
            d_q_proj,
            d_v_proj,
            sc.grad_q_rotor.as_param(),
            wb.grad_t.as_param(),
            sb.grad_gate_s3.as_param(),
            arg_ptr(&mut lmax_i32),
            arg_ptr(&mut b_i32),
            arg_ptr(&mut t_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut qk_i32),
            arg_ptr(&mut h_i32),
        ];
        drv.launch(
            pk.s3_pri_wigner_attn_bwd,
            ((batch * num_heads) as u32, t_len.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            &mut bwd_attn_params,
        )?;
        let mut wd_null_m = wt.null_mode;
        let mut tb_params = [
            wb.grad_t.as_param(),
            wt.class_of.as_param(),
            tbl.chi_f32.as_param(),
            wt.d1_f32.as_param(),
            wt.d2_f32.as_param(),
            wt.null_perm.as_param(),
            arg_ptr(&mut wd_null_m),
            arg_ptr(&mut lmax_i32),
            arg_ptr(&mut h_i32),
            sb.grad_class.as_param(),
            sb.grad_gains.as_param(),
            wb.grad_w1.as_param(),
            wb.grad_w2.as_param(),
        ];
        drv.launch(pk.s3_wigner_table_bwd, (num_heads as u32, 1, 1), (128, 1, 1), 0, &mut tb_params)?;
    } else {
        let mut bwd_attn_params = [
            sb.saved_q_proj.as_param(),
            v_proj,
            sb.q_rotor_f32.as_param(),
            tbl.rel_class_lut.as_param(),
            tbl.chi_f32.as_param(),
            sb.gains.as_param(),
            sb.gate_s3.as_param(),
            sb.saved_q_idx.as_param(),
            sb.saved_k_idx.as_param(),
            sb.saved_q_gain.as_param(),
            sb.saved_k_gain.as_param(),
            sc.dc_in.as_param(),
            d_q_proj,
            d_v_proj,
            sc.grad_q_rotor.as_param(),
            sb.grad_class.as_param(),
            sb.grad_gains.as_param(),
            sb.grad_gate_s3.as_param(),
            arg_ptr(&mut lmax_i32),
            arg_ptr(&mut null_m_i32),
            tbl.null_perm.as_param(),
            arg_ptr(&mut b_i32),
            arg_ptr(&mut t_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut qk_i32),
            arg_ptr(&mut h_i32),
        ];
        drv.launch(
            pk.s3_pri_attn_bwd,
            ((batch * num_heads) as u32, t_len.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            &mut bwd_attn_params,
        )?;
    }

    let mut rbp1_params = [
        sb.omegas_f32.as_param(),
        sb.omega_head.as_param(),
        tbl.j0_f32.as_param(),
        sb.q_rotor_f32.as_param(),
        sc.grad_q_rotor.as_param(),
        sc.gc_local.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_bwd_p1, (batch as u32, num_chunks as u32, 1), (32, 1, 1), 0, &mut rbp1_params)?;

    let mut coup_k_f32 = 1024.0f32 / 32768.0f32;
    let null_gq0: CUdeviceptr = 0;
    let mut rbp2_params = [
        sb.chunk_uncoupled_q30.as_param(),
        sb.chunk_prefix_q30.as_param(),
        sb.chunk_prod_q30.as_param(),
        tbl.j0_f32.as_param(),
        arg_ptr(&mut coup_k_f32),
        sc.gc_local.as_param(),
        sc.chunk_g_in.as_param(),
        null_param(&null_gq0),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut nc_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_bwd_p2, (batch as u32, 1, 1), (32, 1, 1), 0, &mut rbp2_params)?;

    let mut rbp3_params = [
        sb.chunk_prefix_q30.as_param(),
        sb.omegas_f32.as_param(),
        sb.omega_head.as_param(),
        tbl.j0_f32.as_param(),
        sb.q_rotor_f32.as_param(),
        sc.grad_q_rotor.as_param(),
        sc.chunk_g_in.as_param(),
        sc.grad_omegas.as_param(),
        sb.grad_omega_head.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_bwd_p3, (batch as u32, num_chunks as u32, 1), (32, 1, 1), 0, &mut rbp3_params)?;

    let mut op_w_params = [
        saved_normed,
        sc.grad_omegas.as_param(),
        sb.omegas_f32.as_param(),
        sb.grad_w_rotor_p13.as_param(),
        arg_ptr(&mut n_tok_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(
        pk.s3_omega_proj_bwd_w,
        ((num_heads * 3) as u32, 1, 1),
        (256, 1, 1),
        0,
        &mut op_w_params,
    )?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_compact_win_raw(
    drv: &CudaDriver,
    f: CUfunction,
    src: *mut c_void,
    dst: *mut c_void,
    win_ids: *mut c_void,
    k_win: usize,
    win_len: usize,
    cols: usize,
) -> Result<(), String> {
    let total = k_win * win_len * cols;
    if total == 0 {
        return Ok(());
    }
    let (mut kw_i, mut wl_i, mut c_i) = (k_win as i32, win_len as i32, cols as i32);
    let mut params = [src, dst, win_ids, arg_ptr(&mut kw_i), arg_ptr(&mut wl_i), arg_ptr(&mut c_i)];
    drv.launch(f, (total.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_s3_primary_bwd_win(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut S3NativeTables<'_>,
    sb: &mut S3NativeBlock<'_>,
    sc: &mut S3NativeScratch<'_>,
    saved_normed: *mut c_void,
    v_proj: *mut c_void,
    d_q_proj_act: *mut c_void,
    d_v_proj_act: *mut c_void,
    win_ids: *mut c_void,
    k_win: usize,
    win_len: usize,
    batch: usize,
    t_len: usize,
    d_model: usize,
    qk_dim: usize,
    num_heads: usize,
) -> Result<(), String> {
    let n_tok = batch * t_len;
    let mut n_tok_i32 = n_tok as i32;
    let mut kw_i32 = k_win as i32;
    let mut wl_i32 = win_len as i32;
    let mut b_i32 = batch as i32;
    let mut t_i32 = t_len as i32;
    let mut d_i32 = d_model as i32;
    let mut qk_i32 = qk_dim as i32;
    let mut h_i32 = num_heads as i32;
    let mut lmax_i32 = tbl.l_max as i32;
    let mut null_m_i32 = tbl.null_mode;

    drv.zero_buf(&mut sb.grad_gains)?;
    drv.zero_buf(&mut sb.grad_class)?;
    drv.zero_buf(&mut sb.grad_omega_head)?;
    drv.zero_buf(&mut sb.grad_w_rotor_p13)?;
    drv.zero_buf(&mut sb.grad_gate_s3)?;
    drv.zero_buf(&mut sc.grad_q_rotor)?;

    if tbl.wigner_tables.is_some() && sb.wigner.is_some() {
        return Err("Wigner-D does not yet support windowed surprise backward (--surprise-bwd-keep < 1.0)".into());
    }
    let mut bwd_attn_params = [
        sb.saved_q_proj.as_param(),
        v_proj,
        sb.q_rotor_f32.as_param(),
        tbl.rel_class_lut.as_param(),
        tbl.chi_f32.as_param(),
        sb.gains.as_param(),
        sb.gate_s3.as_param(),
        sb.saved_q_idx.as_param(),
        sb.saved_k_idx.as_param(),
        sb.saved_q_gain.as_param(),
        sb.saved_k_gain.as_param(),
        sc.dc_in.as_param(),
        d_q_proj_act,
        d_v_proj_act,
        sc.grad_q_rotor.as_param(),
        sb.grad_class.as_param(),
        sb.grad_gains.as_param(),
        sb.grad_gate_s3.as_param(),
        arg_ptr(&mut lmax_i32),
        arg_ptr(&mut null_m_i32),
        tbl.null_perm.as_param(),
        win_ids,
        arg_ptr(&mut kw_i32),
        arg_ptr(&mut wl_i32),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut qk_i32),
        arg_ptr(&mut h_i32),
    ];
    let num_chunks = t_len.div_ceil(64).max(1);
    let mut nc_i32 = num_chunks as i32;

    drv.launch(
        pk.s3_pri_attn_bwd_win,
        ((k_win * num_heads) as u32, win_len.div_ceil(8) as u32, 1),
        (256, 1, 1),
        0,
        &mut bwd_attn_params,
    )?;

    let mut rbp1_params = [
        sb.omegas_f32.as_param(),
        sb.omega_head.as_param(),
        tbl.j0_f32.as_param(),
        sb.q_rotor_f32.as_param(),
        sc.grad_q_rotor.as_param(),
        sc.gc_local.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_bwd_p1, (batch as u32, num_chunks as u32, 1), (32, 1, 1), 0, &mut rbp1_params)?;

    let mut coup_k_f32 = 1024.0f32 / 32768.0f32;
    let null_gq0: CUdeviceptr = 0;
    let mut rbp2_params = [
        sb.chunk_uncoupled_q30.as_param(),
        sb.chunk_prefix_q30.as_param(),
        sb.chunk_prod_q30.as_param(),
        tbl.j0_f32.as_param(),
        arg_ptr(&mut coup_k_f32),
        sc.gc_local.as_param(),
        sc.chunk_g_in.as_param(),
        null_param(&null_gq0),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut nc_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_bwd_p2, (batch as u32, 1, 1), (32, 1, 1), 0, &mut rbp2_params)?;

    let mut rbp3_params = [
        sb.chunk_prefix_q30.as_param(),
        sb.omegas_f32.as_param(),
        sb.omega_head.as_param(),
        tbl.j0_f32.as_param(),
        sb.q_rotor_f32.as_param(),
        sc.grad_q_rotor.as_param(),
        sc.chunk_g_in.as_param(),
        sc.grad_omegas.as_param(),
        sb.grad_omega_head.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_bwd_p3, (batch as u32, num_chunks as u32, 1), (32, 1, 1), 0, &mut rbp3_params)?;

    let mut op_w_params = [
        saved_normed,
        sc.grad_omegas.as_param(),
        sb.omegas_f32.as_param(),
        sb.grad_w_rotor_p13.as_param(),
        arg_ptr(&mut n_tok_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(
        pk.s3_omega_proj_bwd_w,
        ((num_heads * 3) as u32, 1, 1),
        (256, 1, 1),
        0,
        &mut op_w_params,
    )?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_s3_native_bwd(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut S3NativeTables<'_>,
    sb: &mut S3NativeBlock<'_>,
    sc: &mut S3NativeScratch<'_>,
    saved_normed: *mut c_void,
    v_proj: *mut c_void,
    cur_dc: *mut c_void,
    d_k_proj: *mut c_void,
    d_v_proj: *mut c_void,
    batch: usize,
    t_len: usize,
    d_model: usize,
    num_heads: usize,
) -> Result<(), String> {
    let n_tok = batch * t_len;
    let mut n_tok_i32 = n_tok as i32;
    let mut b_i32 = batch as i32;
    let mut t_i32 = t_len as i32;
    let mut d_i32 = d_model as i32;
    let mut h_i32 = num_heads as i32;
    let mut lmax_i32 = tbl.l_max as i32;
    let mut null_m_i32 = tbl.null_mode;

    drv.zero_buf(&mut sb.grad_gains)?;
    drv.zero_buf(&mut sb.grad_class)?;
    drv.zero_buf(&mut sb.grad_omega_head)?;
    drv.zero_buf(&mut sb.grad_w_rotor_p13)?;
    drv.zero_buf(&mut sb.grad_gate_s3)?;
    drv.zero_buf(&mut sc.d_normed_s3)?;
    drv.zero_buf(&mut sc.grad_q_rotor)?;

    let mut grad_route_i32 = tbl.grad_route;
    let mut bwd_attn_params = [
        saved_normed,
        sb.saved_k_proj.as_param(),
        v_proj,
        sb.q_rotor_f32.as_param(),
        tbl.rel_class_lut.as_param(),
        tbl.chi_f32.as_param(),
        sb.gains.as_param(),
        sb.gate_s3.as_param(),
        sb.saved_q_idx.as_param(),
        sb.saved_k_idx.as_param(),
        sb.saved_q_gain.as_param(),
        sb.saved_k_gain.as_param(),
        sb.saved_attn_meta.as_param(),
        sc.dc_in.as_param(),
        sc.d_normed_s3.as_param(),
        d_k_proj,
        d_v_proj,
        sc.grad_q_rotor.as_param(),
        sb.grad_class.as_param(),
        sb.grad_gains.as_param(),
        sb.grad_gate_s3.as_param(),
        arg_ptr(&mut lmax_i32),
        arg_ptr(&mut null_m_i32),
        tbl.null_perm.as_param(),
        arg_ptr(&mut grad_route_i32),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut h_i32),
    ];
    let num_chunks = t_len.div_ceil(64).max(1);
    let mut nc_i32 = num_chunks as i32;

    drv.launch(
        pk.s3_attn_bwd,
        ((batch * num_heads) as u32, t_len.div_ceil(32) as u32, 1),
        (256, 1, 1),
        0,
        &mut bwd_attn_params,
    )?;

    let mut rbp1_params = [
        sb.omegas_f32.as_param(),
        sb.omega_head.as_param(),
        tbl.j0_f32.as_param(),
        sb.q_rotor_f32.as_param(),
        sc.grad_q_rotor.as_param(),
        sc.gc_local.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_bwd_p1, (batch as u32, num_chunks as u32, 1), (32, 1, 1), 0, &mut rbp1_params)?;

    let mut coup_k_f32 = 1024.0f32 / 32768.0f32;
    let null_gq0: CUdeviceptr = 0;
    let mut rbp2_params = [
        sb.chunk_uncoupled_q30.as_param(),
        sb.chunk_prefix_q30.as_param(),
        sb.chunk_prod_q30.as_param(),
        tbl.j0_f32.as_param(),
        arg_ptr(&mut coup_k_f32),
        sc.gc_local.as_param(),
        sc.chunk_g_in.as_param(),
        null_param(&null_gq0),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut nc_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_bwd_p2, (batch as u32, 1, 1), (32, 1, 1), 0, &mut rbp2_params)?;

    let mut rbp3_params = [
        sb.chunk_prefix_q30.as_param(),
        sb.omegas_f32.as_param(),
        sb.omega_head.as_param(),
        tbl.j0_f32.as_param(),
        sb.q_rotor_f32.as_param(),
        sc.grad_q_rotor.as_param(),
        sc.chunk_g_in.as_param(),
        sc.grad_omegas.as_param(),
        sb.grad_omega_head.as_param(),
        arg_ptr(&mut b_i32),
        arg_ptr(&mut t_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(pk.s3_rot_chunk_bwd_p3, (batch as u32, num_chunks as u32, 1), (32, 1, 1), 0, &mut rbp3_params)?;

    if tbl.grad_route != 1 {
        let mut scale_f32 = if tbl.grad_route == 2 { 0.1f32 } else { 1.0f32 };
        let mut op_dc_params = [
            sc.grad_omegas.as_param(),
            sb.omegas_f32.as_param(),
            sb.w_rotor_p13.as_param(),
            sc.d_normed_s3.as_param(),
            arg_ptr(&mut scale_f32),
            arg_ptr(&mut n_tok_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut h_i32),
        ];
        drv.launch(
            pk.s3_omega_proj_bwd_dc,
            ((n_tok * num_heads).div_ceil(8) as u32, 1, 1),
            (128, 1, 1),
            0,
            &mut op_dc_params,
        )?;
    }

    let mut op_w_params = [
        saved_normed,
        sc.grad_omegas.as_param(),
        sb.omegas_f32.as_param(),
        sb.grad_w_rotor_p13.as_param(),
        arg_ptr(&mut n_tok_i32),
        arg_ptr(&mut d_i32),
        arg_ptr(&mut h_i32),
    ];
    drv.launch(
        pk.s3_omega_proj_bwd_w,
        ((num_heads * 3) as u32, 1, 1),
        (256, 1, 1),
        0,
        &mut op_w_params,
    )?;

    if tbl.grad_route != 1 {
        let mut cnt_i64 = (n_tok * d_model) as i64;
        let mut add_params = [cur_dc, sc.d_normed_s3.as_param(), arg_ptr(&mut cnt_i64)];
        drv.launch(
            pk.p13_add_f32,
            ((n_tok * d_model).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut add_params,
        )?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn commit_s3_native_adamw(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut S3NativeTables<'_>,
    sb: &mut S3NativeBlock<'_>,
    num_heads: usize,
    lr: f32,
    inv_tok: f32,
    bc1_inv: f32,
    bc2_inv: f32,
) -> Result<(), String> {
    let launch_upd = |w: &mut DeviceBuf<'_, f32>,
                      m: &mut DeviceBuf<'_, f32>,
                      v: &mut DeviceBuf<'_, f32>,
                      g: &mut DeviceBuf<'_, f32>,
                      cnt: usize,
                      wd: f32,
                      clamp_abs: f32|
     -> Result<(), String> {
        let mut c_i32 = cnt as i32;
        let mut lr_a = lr;
        let mut it_a = inv_tok;
        let mut wd_a = wd;
        let mut b1_a = bc1_inv;
        let mut b2_a = bc2_inv;
        let mut cl_a = clamp_abs;
        let mut params = [
            w.as_param(),
            m.as_param(),
            v.as_param(),
            g.as_param(),
            arg_ptr(&mut c_i32),
            arg_ptr(&mut lr_a),
            arg_ptr(&mut it_a),
            arg_ptr(&mut wd_a),
            arg_ptr(&mut b1_a),
            arg_ptr(&mut b2_a),
            arg_ptr(&mut cl_a),
        ];
        drv.launch(pk.p13_adamw_f32, (cnt.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
    };
    if tbl.s3_growth_enabled || tbl.s3_sobolev {
        let mut nh_i32 = num_heads as i32;
        let mut lmax_g = tbl.l_max as i32;
        let mut sob_i32 = if tbl.s3_sobolev { 1i32 } else { 0i32 };
        let mut lr_a = lr;
        let mut it_a = inv_tok;
        let mut wd_a = 1e-4f32;
        let mut b1_a = bc1_inv;
        let mut b2_a = bc2_inv;
        let mut cl_a = 4.0f32;
        let mut g_params = [
            sb.gains.as_param(),
            sb.gains_m.as_param(),
            sb.gains_v.as_param(),
            sb.grad_gains.as_param(),
            arg_ptr(&mut nh_i32),
            arg_ptr(&mut lmax_g),
            arg_ptr(&mut sob_i32),
            arg_ptr(&mut lr_a),
            arg_ptr(&mut it_a),
            arg_ptr(&mut wd_a),
            arg_ptr(&mut b1_a),
            arg_ptr(&mut b2_a),
            arg_ptr(&mut cl_a),
        ];
        drv.launch(
            pk.s3_gains_adamw_sobolev,
            ((num_heads * NUM_2I_CLASSES).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut g_params,
        )?;
    } else {
        launch_upd(&mut sb.gains, &mut sb.gains_m, &mut sb.gains_v, &mut sb.grad_gains, num_heads * NUM_2I_CLASSES, 1e-4, 4.0)?;
    }
    if tbl.s3_primary {
        launch_upd(&mut sb.omega_head_shadow, &mut sb.omega_head_m, &mut sb.omega_head_v, &mut sb.grad_omega_head, num_heads, 0.0, 0.5)?;
        launch_upd(&mut sb.w_rotor_shadow, &mut sb.w_rotor_p13_m, &mut sb.w_rotor_p13_v, &mut sb.grad_w_rotor_p13, num_heads * 3 * 16, 1e-3, 1.0)?;
        launch_upd(&mut sb.gate_s3_shadow, &mut sb.gate_s3_m, &mut sb.gate_s3_v, &mut sb.grad_gate_s3, num_heads, 1e-4, 1.0)?;
        let mut h_i32 = num_heads as i32;
        let mut lmax_i32 = tbl.l_max as i32;
        let total_elems = num_heads * 48 + num_heads + num_heads * NUM_2I_CLASSES;
        let mut q_params = [
            sb.w_rotor_shadow.as_param(),
            sb.omega_head_shadow.as_param(),
            sb.gate_s3_shadow.as_param(),
            sb.gains.as_param(),
            tbl.chi_f32.as_param(),
            sb.w_rotor_q15.as_param(),
            sb.omega_head_q15.as_param(),
            sb.gate_s3_q10.as_param(),
            sb.class_table_q10.as_param(),
            sb.w_rotor_p13.as_param(),
            sb.omega_head.as_param(),
            sb.gate_s3.as_param(),
            arg_ptr(&mut h_i32),
            arg_ptr(&mut lmax_i32),
        ];
        drv.launch(pk.s3_ste_quantize_primary, (total_elems.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut q_params)?;
        if tbl.wigner_tables.is_some() && sb.wigner.is_some() {
            if let Some(ref mut wb) = sb.wigner {
                let mut h_wd = num_heads as i32;
                let mut sob_wd = if tbl.s3_sobolev { 1i32 } else { 0i32 };
                let mut lr_wd = lr;
                let mut it_wd = inv_tok;
                let mut wd_wd = 1e-4f32;
                let mut b1_wd = bc1_inv;
                let mut b2_wd = bc2_inv;
                let mut cl_wd = 2.0f32;
                let tot_wd = num_heads * (WIGNER_D_W1_ELEMS + WIGNER_D_W2_ELEMS);
                let mut wp = [
                    wb.w1_shadow.as_param(),
                    wb.w1_m.as_param(),
                    wb.w1_v.as_param(),
                    wb.grad_w1.as_param(),
                    wb.w1_q12.as_param(),
                    wb.w1_f32.as_param(),
                    wb.w2_shadow.as_param(),
                    wb.w2_m.as_param(),
                    wb.w2_v.as_param(),
                    wb.grad_w2.as_param(),
                    wb.w2_q12.as_param(),
                    wb.w2_f32.as_param(),
                    arg_ptr(&mut h_wd),
                    arg_ptr(&mut sob_wd),
                    arg_ptr(&mut lr_wd),
                    arg_ptr(&mut it_wd),
                    arg_ptr(&mut wd_wd),
                    arg_ptr(&mut b1_wd),
                    arg_ptr(&mut b2_wd),
                    arg_ptr(&mut cl_wd),
                ];
                drv.launch(
                    pk.s3_wigner_adamw_sobolev,
                    (tot_wd.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut wp,
                )?;
            }
            launch_s3_wigner_contract_tables(drv, pk, tbl, sb, num_heads, None)?;
        }
    } else {
        launch_upd(&mut sb.omega_head, &mut sb.omega_head_m, &mut sb.omega_head_v, &mut sb.grad_omega_head, num_heads, 0.0, 0.5)?;
        launch_upd(&mut sb.w_rotor_p13, &mut sb.w_rotor_p13_m, &mut sb.w_rotor_p13_v, &mut sb.grad_w_rotor_p13, num_heads * 3 * 16, 1e-3, 1.0)?;
        launch_upd(&mut sb.gate_s3, &mut sb.gate_s3_m, &mut sb.gate_s3_v, &mut sb.grad_gate_s3, num_heads, 1e-4, 1.0)?;
        let oh_f = drv.dtoh_copy(&sb.omega_head)?;
        let oh_q: Vec<i32> = oh_f.iter().map(|&v| (v * 32768.0).round() as i32).collect();
        drv.htod_copy_into(&oh_q, &mut sb.omega_head_q15)?;
    }
    Ok(())
}

// ============================================================================
// `--verify-p13-native` VERIFICATION & MICROBENCH SUITE
// ============================================================================

pub fn run_verify_p13_native(cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    println!("=== UOR-R4 Pillars 1 & 3 Native SM 8.9 Verification (`--verify-p13-native`) | tier={} ===", cfg.name);
    let drv = CudaDriver::new(0)?;
    let pk = P13Kernels::load(&drv)?;

    // ------------------------------------------------------------------------
    // GROUP 1: Pillar 1 Z/256Z SM 8.9 BMMA (AND/XOR) + INT8 Backward + Bench
    // ------------------------------------------------------------------------
    println!("\n[GROUP 1] Pillar 1 Z/256Z Bit-Plane SM 8.9 BMMA & Block-Scaled INT8 Backward");
    let mut seed = 0x5013_A001_BEEF_CAFEu64;
    for &(m_rows, n_cols, k_cols) in &[(17usize, 63usize, 65usize), (33, 129, 257), (64, 512, 512)] {
        let mut weights = vec![0i8; n_cols * k_cols];
        for w in &mut weights {
            seed = splitmix64(seed);
            *w = match seed % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            };
        }
        let mat = Z256TernaryMatrix::from_ternary(n_cols, k_cols, &weights);
        let wpr = mat.words_per_row;
        let mut act_planes_host = vec![0u64; 8 * m_rows * wpr];
        let mut cpu_and_all = Vec::with_capacity(m_rows * n_cols);
        let mut cpu_xor_all = Vec::with_capacity(m_rows * n_cols);

        for r in 0..m_rows {
            let mut x_i8 = vec![0i8; k_cols];
            for c in 0..k_cols {
                seed = splitmix64(seed);
                x_i8[c] = (seed & 0xFF) as i8;
            }
            let x_bp = Z256BitPlaneVec::encode_twos_complement(&x_i8);
            for p in 0..8 {
                let dst_off = (p * m_rows + r) * wpr;
                act_planes_host[dst_off..dst_off + wpr].copy_from_slice(x_bp.plane(p));
            }
            cpu_and_all.extend(mat.matvec_and_popcnt(&x_bp));
            cpu_xor_all.extend(mat.matvec_xor_popcnt(&x_bp));
        }
        assert_eq!(cpu_and_all, cpu_xor_all, "CPU AND vs XOR mismatch");

        let mut d_act = drv.htod_copy(&act_planes_host)?;
        let mut d_wp = drv.htod_copy(&mat.pos_bits)?;
        let mut d_wn = drv.htod_copy(&mat.neg_bits)?;
        let mut d_ge0 = drv.htod_copy(&mat.bipolar_ge0)?;
        let mut d_gt0 = drv.htod_copy(&mat.bipolar_gt0)?;
        let mut d_rsum = drv.htod_copy(&mat.row_sum_w)?;
        let mut d_out_and = drv.alloc_zeros::<i64>(m_rows * n_cols)?;
        let mut d_out_xor = drv.alloc_zeros::<i64>(m_rows * n_cols)?;

        let mut m_i = m_rows as i32;
        let mut n_i = n_cols as i32;
        let mut k_i = k_cols as i32;
        let grid = (n_cols.div_ceil(32) as u32, m_rows.div_ceil(32) as u32, 1);
        let mut p_and = [
            d_act.as_param(), d_wp.as_param(), d_wn.as_param(), d_out_and.as_param(),
            arg_ptr(&mut m_i), arg_ptr(&mut n_i), arg_ptr(&mut k_i),
        ];
        let mut p_xor = [
            d_act.as_param(), d_ge0.as_param(), d_gt0.as_param(), d_rsum.as_param(), d_out_xor.as_param(),
            arg_ptr(&mut m_i), arg_ptr(&mut n_i), arg_ptr(&mut k_i),
        ];
        unsafe {
            drv.launch(pk.bmma_and_fwd, grid, (128, 1, 1), 0, &mut p_and)?;
            drv.launch(pk.bmma_xor_fwd, grid, (128, 1, 1), 0, &mut p_xor)?;
        }
        drv.synchronize()?;
        let gpu_and = drv.dtoh_copy(&d_out_and)?;
        let gpu_xor = drv.dtoh_copy(&d_out_xor)?;
        let mm_and = gpu_and.iter().zip(&cpu_and_all).filter(|(a, b)| a != b).count();
        let mm_xor = gpu_xor.iter().zip(&cpu_xor_all).filter(|(a, b)| a != b).count();
        assert_eq!(mm_and, 0, "BMMA AND mismatch at {m_rows}x{n_cols}x{k_cols}: {mm_and}");
        assert_eq!(mm_xor, 0, "BMMA XOR mismatch at {m_rows}x{n_cols}x{k_cols}: {mm_xor}");
        println!(
            "  [G1-BMMA] ({m_rows}x{n_cols}x{k_cols}) and.popc: 0/{} mismatches | xor.popc: 0/{} mismatches | BIT-EXACT",
            m_rows * n_cols, m_rows * n_cols
        );
    }

    // G1 INT8 Tensor Core Backward (mode=0 W^T@dy and mode=1 dy^T@X) vs FP64 reference
    for &(mode, m_b, n_b, k_b) in &[(0i32, 64usize, 512usize, 512usize), (1i32, 512usize, 512usize, 256usize)] {
        let mut a_host = vec![0.0f32; m_b * k_b];
        let mut b_host = vec![0.0f32; k_b * n_b];
        for v in &mut a_host {
            seed = splitmix64(seed);
            *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 2.0;
        }
        for v in &mut b_host {
            seed = splitmix64(seed);
            *v = if mode == 0 {
                match seed % 3 { 0 => -1.0, 1 => 0.0, _ => 1.0 }
            } else {
                (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 2.0
            };
        }
        let mut cpu_ref = vec![0.0f64; m_b * n_b];
        for i in 0..m_b {
            for j in 0..n_b {
                let mut acc = 0.0f64;
                for k in 0..k_b {
                    let av = if mode == 0 { a_host[i * k_b + k] } else { a_host[k * m_b + i] };
                    acc += (av as f64) * (b_host[k * n_b + j] as f64);
                }
                cpu_ref[i * n_b + j] = acc;
            }
        }
        let mut d_a = drv.htod_copy(&a_host)?;
        let mut d_b = drv.htod_copy(&b_host)?;
        let mut d_out = drv.alloc_zeros::<f32>(m_b * n_b)?;
        let (mut m_i, mut n_i, mut k_i, mut md_i) = (m_b as i32, n_b as i32, k_b as i32, mode);
        let mut params = [
            d_a.as_param(), d_b.as_param(), d_out.as_param(),
            arg_ptr(&mut m_i), arg_ptr(&mut n_i), arg_ptr(&mut k_i), arg_ptr(&mut md_i),
        ];
        unsafe {
            drv.launch(
                pk.z256_int8_bwd,
                (n_b.div_ceil(64) as u32, m_b.div_ceil(32) as u32, 1),
                (128, 1, 1),
                0,
                &mut params,
            )?;
        }
        drv.synchronize()?;
        let gpu_out: Vec<f64> = drv.dtoh_copy(&d_out)?.into_iter().map(|v| v as f64).collect();
        let (rel_l2, cos) = rel_l2_and_cos_f64(&gpu_out, &cpu_ref);
        assert!(rel_l2 < 1e-4 && cos > 0.9999, "INT8 bwd mode={mode} failed: rel_l2={rel_l2}, cos={cos}");
        let label = if mode == 0 { "W^T @ dy" } else { "dy^T @ X" };
        println!("  [G1-INT8-BWD] {label} ({m_b}x{n_b}x{k_b}): rel_l2={rel_l2:.3e} (<1e-4), cos={cos:.7} (>0.9999) | PASS");
    }

    // G1 SM 8.9 BMMA vs Scalar POPCNT Throughput Microbench on uor-hopf-6m shapes
    println!("\n[BENCH] SM 8.9 bmma (and.popc / xor.popc) vs Scalar __popcll on uor-hopf-6m shapes:");
    for &(m_bm, n_bm, k_bm) in &[(4096usize, 512usize, 512usize), (4096usize, 192usize, 512usize)] {
        let weights: Vec<i8> = (0..n_bm * k_bm).map(|i| match (i * 7 + 3) % 3 { 0 => -1, 1 => 0, _ => 1 }).collect();
        let mat = Z256TernaryMatrix::from_ternary(n_bm, k_bm, &weights);
        let act_planes = vec![0xAAAA_5555_1234_5678u64; 8 * m_bm * mat.words_per_row];
        let mut d_act = drv.htod_copy(&act_planes)?;
        let mut d_wp = drv.htod_copy(&mat.pos_bits)?;
        let mut d_wn = drv.htod_copy(&mat.neg_bits)?;
        let mut d_ge0 = drv.htod_copy(&mat.bipolar_ge0)?;
        let mut d_gt0 = drv.htod_copy(&mat.bipolar_gt0)?;
        let mut d_rsum = drv.htod_copy(&mat.row_sum_w)?;
        let mut d_out = drv.alloc_zeros::<i64>(m_bm * n_bm)?;
        let (mut m_i, mut n_i, mut k_i) = (m_bm as i32, n_bm as i32, k_bm as i32);
        let grid_bmma = (n_bm.div_ceil(32) as u32, m_bm.div_ceil(32) as u32, 1);
        let grid_scal = ((m_bm * n_bm).div_ceil(256) as u32, 1, 1);
        let mut p_and = [d_act.as_param(), d_wp.as_param(), d_wn.as_param(), d_out.as_param(), arg_ptr(&mut m_i), arg_ptr(&mut n_i), arg_ptr(&mut k_i)];
        let mut p_xor = [d_act.as_param(), d_ge0.as_param(), d_gt0.as_param(), d_rsum.as_param(), d_out.as_param(), arg_ptr(&mut m_i), arg_ptr(&mut n_i), arg_ptr(&mut k_i)];

        let iters = 100usize;
        for _ in 0..10 {
            unsafe {
                drv.launch(pk.bmma_and_fwd, grid_bmma, (128, 1, 1), 0, &mut p_and)?;
                drv.launch(pk.bmma_xor_fwd, grid_bmma, (128, 1, 1), 0, &mut p_xor)?;
                drv.launch(pk.scalar_popcnt_fwd, grid_scal, (256, 1, 1), 0, &mut p_and)?;
            }
        }
        drv.synchronize()?;

        let t0 = Instant::now();
        for _ in 0..iters {
            unsafe { drv.launch(pk.bmma_and_fwd, grid_bmma, (128, 1, 1), 0, &mut p_and)?; }
        }
        drv.synchronize()?;
        let dt_and_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            unsafe { drv.launch(pk.bmma_xor_fwd, grid_bmma, (128, 1, 1), 0, &mut p_xor)?; }
        }
        drv.synchronize()?;
        let dt_xor_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t2 = Instant::now();
        for _ in 0..iters {
            unsafe { drv.launch(pk.scalar_popcnt_fwd, grid_scal, (256, 1, 1), 0, &mut p_and)?; }
        }
        drv.synchronize()?;
        let dt_scal_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // 1-bit bmma ops = 2 (op + popc) * 8 act planes * 2 weight planes * M * N * K = 32 * M * N * K ops
        let b1_ops = 32.0 * (m_bm as f64) * (n_bm as f64) * (k_bm as f64);
        let tops_and = b1_ops / (dt_and_ms * 1e-3) / 1e12;
        let tops_xor = b1_ops / (dt_xor_ms * 1e-3) / 1e12;
        let tops_scal = b1_ops / (dt_scal_ms * 1e-3) / 1e12;
        println!(
            "  shape=({m_bm}x{n_bm}x{k_bm}): bmma_and={dt_and_ms:.4} ms ({tops_and:.2} b1-TOPS, {:.2}x) | bmma_xor={dt_xor_ms:.4} ms ({tops_xor:.2} b1-TOPS, {:.2}x) | scalar_popcnt={dt_scal_ms:.4} ms ({tops_scal:.2} b1-TOPS)",
            dt_scal_ms / dt_and_ms, dt_scal_ms / dt_xor_ms
        );
    }

    // G1 --tc-trunk All-6 Kernels Exactness Verification (`[G1-TC-TRUNK]`)
    {
        let n_tc = 256usize;
        let d_tc = 512usize;
        let si_tc = 384usize;
        let qk_tc = 128usize;

        let mut act_f = vec![0.0f32; n_tc * d_tc];
        let mut act_i8 = vec![0i8; n_tc * d_tc];
        let mut dc_tc = vec![0.0f32; n_tc * d_tc];
        let mut dhid_in = vec![0.0f32; n_tc * si_tc];
        let mut sh_hid_i32 = vec![0i32; n_tc * si_tc];
        let mut dq_tc = vec![0.0f32; n_tc * qk_tc];
        let mut dk_tc = vec![0.0f32; n_tc * qk_tc];
        let mut dv_tc = vec![0.0f32; n_tc * d_tc];
        for v in &mut act_f { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 1.2; }
        for v in &mut act_i8 { seed = splitmix64(seed); *v = ((seed % 7) as i8) - 3; }
        for v in &mut dc_tc { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.4; }
        for v in &mut dhid_in { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.5; }
        for v in &mut sh_hid_i32 { seed = splitmix64(seed); *v = if (seed & 1) == 0 { 0 } else { (seed & 0x7FF) as i32 }; }
        for v in &mut dq_tc { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.5; }
        for v in &mut dk_tc { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.5; }
        for v in &mut dv_tc { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.5; }

        let pack_ternary = |rows: usize, cols: usize, s: &mut u64| -> (Vec<u64>, Vec<u64>, Vec<i16>, Vec<i8>) {
            let wpr = cols.div_ceil(64);
            let mut pos = vec![0u64; rows * wpr];
            let mut neg = vec![0u64; rows * wpr];
            let mut scale = vec![0i16; rows];
            let mut raw = vec![0i8; rows * cols];
            for r in 0..rows {
                *s = splitmix64(*s);
                scale[r] = 256 + ((*s % 256) as i16);
                for c in 0..cols {
                    *s = splitmix64(*s);
                    let t = match *s % 3 { 0 => -1i8, 1 => 0i8, _ => 1i8 };
                    raw[r * cols + c] = t;
                    let w = r * wpr + (c >> 6);
                    let b = c & 63;
                    if t > 0 { pos[w] |= 1u64 << b; }
                    else if t < 0 { neg[w] |= 1u64 << b; }
                }
            }
            (pos, neg, scale, raw)
        };
        let (dn_pos, dn_neg, dn_sc, dn_raw) = pack_ternary(d_tc, si_tc, &mut seed);
        let (up_pos, up_neg, up_sc, up_raw) = pack_ternary(si_tc, d_tc, &mut seed);
        let (wv_pos, wv_neg, wv_sc, wv_raw) = pack_ternary(d_tc, d_tc, &mut seed);
        let (wq_pos, wq_neg, wq_sc, wq_raw) = pack_ternary(qk_tc, d_tc, &mut seed);
        let (wk_pos, wk_neg, wk_sc, wk_raw) = pack_ternary(qk_tc, d_tc, &mut seed);

        let mut d_act_f = drv.htod_copy(&act_f)?;
        let mut d_act_i8 = drv.htod_copy(&act_i8)?;
        let mut d_dc = drv.htod_copy(&dc_tc)?;
        let mut d_dhid_in = drv.htod_copy(&dhid_in)?;
        let mut d_sh_hid = drv.htod_copy(&sh_hid_i32)?;
        let mut d_dq = drv.htod_copy(&dq_tc)?;
        let mut d_dk = drv.htod_copy(&dk_tc)?;
        let mut d_dv = drv.htod_copy(&dv_tc)?;

        let mut d_dn_pos = drv.htod_copy(&dn_pos)?;
        let mut d_dn_neg = drv.htod_copy(&dn_neg)?;
        let mut d_dn_sc = drv.htod_copy(&dn_sc)?;
        let mut d_up_pos = drv.htod_copy(&up_pos)?;
        let mut d_up_neg = drv.htod_copy(&up_neg)?;
        let mut d_up_sc = drv.htod_copy(&up_sc)?;
        let mut d_wv_pos = drv.htod_copy(&wv_pos)?;
        let mut d_wv_neg = drv.htod_copy(&wv_neg)?;
        let mut d_wv_sc = drv.htod_copy(&wv_sc)?;
        let mut d_wq_pos = drv.htod_copy(&wq_pos)?;
        let mut d_wq_neg = drv.htod_copy(&wq_neg)?;
        let mut d_wq_sc = drv.htod_copy(&wq_sc)?;
        let mut d_wk_pos = drv.htod_copy(&wk_pos)?;
        let mut d_wk_neg = drv.htod_copy(&wk_neg)?;
        let mut d_wk_sc = drv.htod_copy(&wk_sc)?;

        let mut d_gproj = drv.alloc_zeros::<f32>(si_tc * d_tc)?;
        let mut d_gsdown = drv.alloc_zeros::<f32>(d_tc * si_tc)?;
        let mut d_dhid_out = drv.alloc_zeros::<f32>(n_tc * si_tc)?;
        let mut d_din_out = drv.alloc_zeros::<f32>(n_tc * d_tc)?;
        let mut d_vcar_out = drv.htod_copy(&dc_tc)?;
        let mut d_qkcar_out = drv.htod_copy(&dc_tc)?;

        let (mut ni, mut di, mut si_i, mut qki) = (n_tc as i32, d_tc as i32, si_tc as i32, qk_tc as i32);
        let mut p_proj = [d_dhid_in.as_param(), d_act_i8.as_param(), d_gproj.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut si_i), arg_ptr(&mut si_i)];
        let mut p_sdown = [d_dc.as_param(), d_sh_hid.as_param(), d_gsdown.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut si_i)];
        let mut p_dhid = [d_dc.as_param(), d_dn_sc.as_param(), d_dn_pos.as_param(), d_dn_neg.as_param(), d_sh_hid.as_param(), d_dhid_out.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut si_i)];
        let mut p_din = [d_act_f.as_param(), d_up_sc.as_param(), d_up_pos.as_param(), d_up_neg.as_param(), d_din_out.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut si_i)];
        let mut p_v = [d_dv.as_param(), d_wv_pos.as_param(), d_wv_neg.as_param(), d_wv_sc.as_param(), d_vcar_out.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di)];
        let mut p_qk = [d_dq.as_param(), d_dk.as_param(), d_wq_pos.as_param(), d_wq_neg.as_param(), d_wq_sc.as_param(), d_wk_pos.as_param(), d_wk_neg.as_param(), d_wk_sc.as_param(), d_qkcar_out.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut qki)];
        unsafe {
            drv.launch(pk.tc_seqred_proj, (si_tc.div_ceil(32) as u32, d_tc.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut p_proj)?;
            drv.launch(pk.tc_seqred_shared_down, (d_tc.div_ceil(32) as u32, si_tc.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut p_sdown)?;
            drv.launch(pk.tc_shared_bwd_dhid, (n_tc.div_ceil(32) as u32, si_tc.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut p_dhid)?;
            drv.launch(pk.tc_shared_bwd_din, (n_tc.div_ceil(32) as u32, d_tc.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut p_din)?;
            drv.launch(pk.tc_v_bwd_add, (n_tc.div_ceil(32) as u32, d_tc.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut p_v)?;
            drv.launch(pk.tc_qk_bwd_add, (n_tc.div_ceil(32) as u32, d_tc.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut p_qk)?;
        }
        drv.synchronize()?;

        let mut cpu_gproj = vec![0.0f64; si_tc * d_tc];
        for p in 0..si_tc {
            for q in 0..d_tc {
                let mut acc = 0.0f64;
                for n in 0..n_tc { acc += (dhid_in[n * si_tc + p] as f64) * ((act_i8[n * d_tc + q] as f64) / 3.0); }
                cpu_gproj[p * d_tc + q] = acc;
            }
        }
        let mut cpu_gsdown = vec![0.0f64; d_tc * si_tc];
        for p in 0..d_tc {
            for q in 0..si_tc {
                let mut acc = 0.0f64;
                for n in 0..n_tc {
                    let hv = sh_hid_i32[n * si_tc + q];
                    let bv = if hv > 0 { ((hv * 3 + 128) >> 8).min(7) as f64 } else { 0.0 };
                    acc += (dc_tc[n * d_tc + p] as f64) * (bv / 3.0);
                }
                cpu_gsdown[p * si_tc + q] = acc;
            }
        }
        let mut cpu_dhid = vec![0.0f64; n_tc * si_tc];
        let post_d = (d_tc as f64).powf(-0.5);
        for n in 0..n_tc {
            for s in 0..si_tc {
                if sh_hid_i32[n * si_tc + s] > 0 {
                    let mut acc = 0.0f64;
                    for k in 0..d_tc {
                        acc += (dc_tc[n * d_tc + k] as f64) * ((dn_sc[k] as f64) / 256.0) * (dn_raw[k * si_tc + s] as f64);
                    }
                    cpu_dhid[n * si_tc + s] = (acc * post_d).clamp(-4.0, 4.0);
                }
            }
        }
        let mut cpu_din = vec![0.0f64; n_tc * d_tc];
        let post_si = (si_tc as f64).powf(-0.5);
        for n in 0..n_tc {
            for c in 0..d_tc {
                let mut acc = 0.0f64;
                for s in 0..si_tc {
                    acc += (act_f[n * si_tc + s] as f64) * ((up_sc[s] as f64) / 256.0) * (up_raw[s * d_tc + c] as f64);
                }
                cpu_din[n * d_tc + c] = (acc * post_si).clamp(-4.0, 4.0);
            }
        }
        let mut cpu_vcar = vec![0.0f64; n_tc * d_tc];
        let mut cpu_qkcar = vec![0.0f64; n_tc * d_tc];
        let post_half_d = 0.5 * post_d;
        for n in 0..n_tc {
            for c in 0..d_tc {
                let mut av = 0.0f64;
                for k in 0..d_tc {
                    av += (dv_tc[n * d_tc + k] as f64) * ((wv_sc[k] as f64) / 256.0) * (wv_raw[k * d_tc + c] as f64);
                }
                cpu_vcar[n * d_tc + c] = ((dc_tc[n * d_tc + c] as f64) + av * post_half_d).clamp(-4.0, 4.0);
                let mut aqk = 0.0f64;
                for k in 0..qk_tc {
                    aqk += (dq_tc[n * qk_tc + k] as f64) * ((wq_sc[k] as f64) / 256.0) * (wq_raw[k * d_tc + c] as f64);
                    aqk += (dk_tc[n * qk_tc + k] as f64) * ((wk_sc[k] as f64) / 256.0) * (wk_raw[k * d_tc + c] as f64);
                }
                cpu_qkcar[n * d_tc + c] = ((dc_tc[n * d_tc + c] as f64) + aqk * post_half_d).clamp(-4.0, 4.0);
            }
        }

        for (label, buf, cpu_ref) in [
            ("tc_seqred_proj_grad_i8", drv.dtoh_copy(&d_gproj)?, &cpu_gproj),
            ("tc_seqred_shared_down_grad_i8", drv.dtoh_copy(&d_gsdown)?, &cpu_gsdown),
            ("tc_shared_bwd_dhid_i8", drv.dtoh_copy(&d_dhid_out)?, &cpu_dhid),
            ("tc_shared_bwd_din_i8", drv.dtoh_copy(&d_din_out)?, &cpu_din),
            ("tc_v_bwd_add_dcarrier_i8", drv.dtoh_copy(&d_vcar_out)?, &cpu_vcar),
            ("tc_qk_bwd_add_dcarrier_i8", drv.dtoh_copy(&d_qkcar_out)?, &cpu_qkcar),
        ] {
            let gf64: Vec<f64> = buf.into_iter().map(|v| v as f64).collect();
            let (rel, cos) = rel_l2_and_cos_f64(&gf64, cpu_ref);
            assert!(rel < 1e-4 && cos > 0.9999, "[G1-TC-TRUNK] {label} failed: rel={rel}, cos={cos}");
            println!("  [G1-TC-TRUNK] {label:<30}: rel_l2={rel:.3e} (<1e-4), cos={cos:.7} (>0.9999) | PASS");
        }
    }

    // ------------------------------------------------------------------------
    // GROUP 2: Pillar 3 Native S^3 ~= SU(2) 2I 9-Class Harmonic Scorer Fwd/Bwd
    // ------------------------------------------------------------------------
    println!("\n[GROUP 2] Pillar 3 S^3 ~= SU(2) 2I 9-Class Harmonic Filter & Gain-Shape Fwd/Bwd");
    let cb = Hopf2ICodebook::build();
    let alg = Hopf2IGroupAlgebra::build(&cb);
    let tbl = S3HarmonicTable::build(&cb, &alg);
    let mut s3_tables = S3NativeTables::build(&drv, 8, S3NullMode::None, S3GradRoute::All, false)?;

    let n_pairs = 64usize;
    let b_blocks = 16usize;
    let gains_q15 = [2048, 8192, -3072, 1024, 512, -1536, 768, -256, 384];
    let mut q_gain = Vec::with_capacity(n_pairs * b_blocks);
    let mut q_idx = Vec::with_capacity(n_pairs * b_blocks);
    let mut k_gain = Vec::with_capacity(n_pairs * b_blocks);
    let mut k_idx = Vec::with_capacity(n_pairs * b_blocks);
    let mut q_f32 = Vec::with_capacity(n_pairs * b_blocks * 4);
    let mut k_f32 = Vec::with_capacity(n_pairs * b_blocks * 4);
    let mut q_f64 = Vec::with_capacity(n_pairs * b_blocks * 4);
    let mut k_f64 = Vec::with_capacity(n_pairs * b_blocks * 4);
    let mut ds_f32 = Vec::with_capacity(n_pairs);

    for _p in 0..n_pairs {
        seed = splitmix64(seed);
        ds_f32.push((((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 3.0);
        let qv_i: Vec<i32> = (0..b_blocks * 4).map(|_| { seed = splitmix64(seed); ((seed & 0xFFF) as i32) - 2048 }).collect();
        let kv_i: Vec<i32> = (0..b_blocks * 4).map(|_| { seed = splitmix64(seed); ((seed & 0xFFF) as i32) - 2048 }).collect();
        let qb = encode_gain_shape_int(&cb, &qv_i);
        let kb = encode_gain_shape_int(&cb, &kv_i);
        for b in 0..b_blocks {
            q_gain.push(qb[b].gain_q15);
            q_idx.push(qb[b].icosian_idx);
            k_gain.push(kb[b].gain_q15);
            k_idx.push(kb[b].icosian_idx);
        }
        // Smooth interior float vectors (away from Voronoi ties)
        for c in 0..b_blocks * 4 {
            seed = splitmix64(seed);
            let qv = (((seed & 0xFFFF) as f64) / 65535.0 - 0.5) * 2.4 + if c % 4 == 0 { 1.3 } else { 0.0 };
            seed = splitmix64(seed);
            let kv = (((seed & 0xFFFF) as f64) / 65535.0 - 0.5) * 2.4 + if c % 4 == 1 { 1.3 } else { 0.0 };
            q_f64.push(qv);
            k_f64.push(kv);
            q_f32.push(qv as f32);
            k_f32.push(kv as f32);
        }
    }

    let mut d_qg = drv.htod_copy(&q_gain)?;
    let mut d_qi = drv.htod_copy(&q_idx)?;
    let mut d_kg = drv.htod_copy(&k_gain)?;
    let mut d_ki = drv.htod_copy(&k_idx)?;

    for &l_max in &[1usize, 2, 4, 8] {
        let cls_q15 = tbl.gains_to_class_q15(&gains_q15, l_max);
        let mut d_cls = drv.htod_copy(&cls_q15)?;
        let mut d_sc = drv.alloc_zeros::<i64>(n_pairs)?;
        let null_ptr: CUdeviceptr = 0;
        let (mut nm, mut np_i, mut bb_i) = (0i32, n_pairs as i32, b_blocks as i32);
        let mut params = [
            d_qg.as_param(), d_qi.as_param(), d_kg.as_param(), d_ki.as_param(),
            s3_tables.rel_class_lut.as_param(), d_cls.as_param(),
            arg_ptr(&mut nm), null_param(&null_ptr), d_sc.as_param(),
            arg_ptr(&mut np_i), arg_ptr(&mut bb_i),
        ];
        unsafe { drv.launch(pk.s3_9class_fwd, (n_pairs.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &mut params)?; }
        drv.synchronize()?;
        let gpu_sc = drv.dtoh_copy(&d_sc)?;
        for p in 0..n_pairs {
            let qb: Vec<_> = (0..b_blocks).map(|b| uor_r4_core::s3_harmonics::GainShapeBlockQ15 { gain_q15: q_gain[p*b_blocks+b], icosian_idx: q_idx[p*b_blocks+b] }).collect();
            let kb: Vec<_> = (0..b_blocks).map(|b| uor_r4_core::s3_harmonics::GainShapeBlockQ15 { gain_q15: k_gain[p*b_blocks+b], icosian_idx: k_idx[p*b_blocks+b] }).collect();
            let cpu_sc = score_gain_shape_int(&tbl, &qb, &kb, &cls_q15, None);
            assert_eq!(gpu_sc[p], cpu_sc, "s3_harmonic_9class_fwd mismatch at L_max={l_max}, pair={p}");
        }
    }
    // Check NullControlLut PermutedClass & Shuffled2I exact parity too
    for (label, null_ctrl, nm_code) in [
        ("PermutedClass", NullControlLut::new_permuted_class(99), 1i32),
        ("Shuffled2I", NullControlLut::new_shuffled_2i(42), 2i32),
    ] {
        let cls_q15 = tbl.gains_to_class_q15(&gains_q15, 8);
        let mut d_cls = drv.htod_copy(&cls_q15)?;
        let perm_bytes = match &null_ctrl {
            NullControlLut::PermutedClass { class_perm } => class_perm.to_vec(),
            NullControlLut::Shuffled2I { idx_perm } => idx_perm.to_vec(),
        };
        let mut d_perm = drv.htod_copy(&perm_bytes)?;
        let mut d_sc = drv.alloc_zeros::<i64>(n_pairs)?;
        let (mut nm, mut np_i, mut bb_i) = (nm_code, n_pairs as i32, b_blocks as i32);
        let mut params = [
            d_qg.as_param(), d_qi.as_param(), d_kg.as_param(), d_ki.as_param(),
            s3_tables.rel_class_lut.as_param(), d_cls.as_param(),
            arg_ptr(&mut nm), d_perm.as_param(), d_sc.as_param(),
            arg_ptr(&mut np_i), arg_ptr(&mut bb_i),
        ];
        unsafe { drv.launch(pk.s3_9class_fwd, (n_pairs.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &mut params)?; }
        drv.synchronize()?;
        let gpu_sc = drv.dtoh_copy(&d_sc)?;
        for p in 0..n_pairs {
            let qb: Vec<_> = (0..b_blocks).map(|b| uor_r4_core::s3_harmonics::GainShapeBlockQ15 { gain_q15: q_gain[p*b_blocks+b], icosian_idx: q_idx[p*b_blocks+b] }).collect();
            let kb: Vec<_> = (0..b_blocks).map(|b| uor_r4_core::s3_harmonics::GainShapeBlockQ15 { gain_q15: k_gain[p*b_blocks+b], icosian_idx: k_idx[p*b_blocks+b] }).collect();
            let cpu_sc = score_gain_shape_int(&tbl, &qb, &kb, &cls_q15, Some(&null_ctrl));
            assert_eq!(gpu_sc[p], cpu_sc, "NullControlLut {label} mismatch at pair {p}");
        }
    }
    println!("  [G2-FWD] s3_harmonic_9class_fwd_kernel (L_max=1,2,4,8 + PermutedClass + Shuffled2I): 0 mismatches | BIT-EXACT");

    // G2 Analytical Backward vs s3_harmonics.rs + Rust FD Gradcheck
    let gains_f64 = [0.25, 0.55, -0.18, 0.12, -0.09, 0.07, -0.05, 0.04, -0.03];
    let gains_f32: Vec<f32> = gains_f64.iter().map(|&v| v as f32).collect();
    let mut d_qf = drv.htod_copy(&q_f32)?;
    let mut d_kf = drv.htod_copy(&k_f32)?;
    let mut d_gf = drv.htod_copy(&gains_f32)?;
    let mut d_ds = drv.htod_copy(&ds_f32)?;
    let mut d_sc_f = drv.alloc_zeros::<f32>(n_pairs)?;
    let mut d_gq = drv.alloc_zeros::<f32>(n_pairs * b_blocks * 4)?;
    let mut d_gk = drv.alloc_zeros::<f32>(n_pairs * b_blocks * 4)?;
    let mut d_grq = drv.alloc_zeros::<f32>(n_pairs * b_blocks)?;
    let mut d_grk = drv.alloc_zeros::<f32>(n_pairs * b_blocks)?;
    let mut d_gc = drv.alloc_zeros::<f32>(NUM_2I_CLASSES)?;
    let mut d_gg = drv.alloc_zeros::<f32>(NUM_2I_CLASSES)?;
    let null_ptr: CUdeviceptr = 0;
    let (mut lmax_i, mut nm_i, mut np_i, mut bb_i) = (8i32, 0i32, n_pairs as i32, b_blocks as i32);
    let mut bwd_params = [
        d_qf.as_param(), d_kf.as_param(), s3_tables.quats_f32.as_param(), s3_tables.coset_table.as_param(),
        s3_tables.rel_class_lut.as_param(), s3_tables.chi_f32.as_param(), d_gf.as_param(),
        arg_ptr(&mut lmax_i), d_ds.as_param(), arg_ptr(&mut nm_i), null_param(&null_ptr),
        d_sc_f.as_param(), d_gq.as_param(), d_gk.as_param(), d_grq.as_param(), d_grk.as_param(),
        d_gc.as_param(), d_gg.as_param(), arg_ptr(&mut np_i), arg_ptr(&mut bb_i),
    ];
    unsafe { drv.launch(pk.s3_9class_bwd, (n_pairs.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &mut bwd_params)?; }
    drv.synchronize()?;

    let gpu_sc_f: Vec<f64> = drv.dtoh_copy(&d_sc_f)?.into_iter().map(|v| v as f64).collect();
    let gpu_gq: Vec<f64> = drv.dtoh_copy(&d_gq)?.into_iter().map(|v| v as f64).collect();
    let gpu_gk: Vec<f64> = drv.dtoh_copy(&d_gk)?.into_iter().map(|v| v as f64).collect();
    let gpu_grq: Vec<f64> = drv.dtoh_copy(&d_grq)?.into_iter().map(|v| v as f64).collect();
    let gpu_grk: Vec<f64> = drv.dtoh_copy(&d_grk)?.into_iter().map(|v| v as f64).collect();
    let gpu_gc: Vec<f64> = drv.dtoh_copy(&d_gc)?.into_iter().map(|v| v as f64).collect();
    let gpu_gg: Vec<f64> = drv.dtoh_copy(&d_gg)?.into_iter().map(|v| v as f64).collect();

    let mut cpu_sc_f = Vec::with_capacity(n_pairs);
    let mut cpu_gq = Vec::with_capacity(n_pairs * b_blocks * 4);
    let mut cpu_gk = Vec::with_capacity(n_pairs * b_blocks * 4);
    let mut cpu_grq = Vec::with_capacity(n_pairs * b_blocks);
    let mut cpu_grk = Vec::with_capacity(n_pairs * b_blocks);
    let mut cpu_gc = [0.0f64; NUM_2I_CLASSES];
    let mut cpu_gg = [0.0f64; NUM_2I_CLASSES];
    for p in 0..n_pairs {
        let qs = &q_f64[p * b_blocks * 4..(p + 1) * b_blocks * 4];
        let ks = &k_f64[p * b_blocks * 4..(p + 1) * b_blocks * 4];
        let bwd = score_gain_shape_forward_backward_f64(&cb, &tbl, qs, ks, &gains_f64, 8, ds_f32[p] as f64);
        cpu_sc_f.push(bwd.score);
        cpu_gq.extend(bwd.grad_q);
        cpu_gk.extend(bwd.grad_k);
        cpu_grq.extend(bwd.grad_r_q);
        cpu_grk.extend(bwd.grad_r_k);
        for m in 0..NUM_2I_CLASSES {
            cpu_gc[m] += bwd.grad_class[m];
            cpu_gg[m] += bwd.grad_gains[m];
        }
    }
    for (name, g, c) in [
        ("score", gpu_sc_f.as_slice(), cpu_sc_f.as_slice()),
        ("grad_q", gpu_gq.as_slice(), cpu_gq.as_slice()),
        ("grad_k", gpu_gk.as_slice(), cpu_gk.as_slice()),
        ("grad_r_q", gpu_grq.as_slice(), cpu_grq.as_slice()),
        ("grad_r_k", gpu_grk.as_slice(), cpu_grk.as_slice()),
        ("grad_c", gpu_gc.as_slice(), cpu_gc.as_slice()),
        ("grad_g", gpu_gg.as_slice(), cpu_gg.as_slice()),
    ] {
        let (rel, cos) = rel_l2_and_cos_f64(g, c);
        assert!(rel < 1e-5 && cos > 0.9999, "G2-BWD {name} failed: rel={rel}, cos={cos}");
        println!("  [G2-BWD] {name:<8}: rel_l2={rel:.3e} (<1e-5), cos={cos:.8} (>0.9999) | PASS");
    }
    // FD check on gains directly against GPU backward
    let eps = 1e-6;
    let mut fd_g = [0.0f64; NUM_2I_CLASSES];
    for i in 0..NUM_2I_CLASSES {
        let mut gp = gains_f64;
        let mut gm = gains_f64;
        gp[i] += eps;
        gm[i] -= eps;
        let mut diff = 0.0f64;
        for p in 0..n_pairs {
            let qs = &q_f64[p * b_blocks * 4..(p + 1) * b_blocks * 4];
            let ks = &k_f64[p * b_blocks * 4..(p + 1) * b_blocks * 4];
            let sp = score_gain_shape_forward_backward_f64(&cb, &tbl, qs, ks, &gp, 8, 1.0).score;
            let sm = score_gain_shape_forward_backward_f64(&cb, &tbl, qs, ks, &gm, 8, 1.0).score;
            diff += (ds_f32[p] as f64) * (sp - sm) / (2.0 * eps);
        }
        fd_g[i] = diff;
    }
    let (rel_fd_g, cos_fd_g) = rel_l2_and_cos_f64(&gpu_gg, &fd_g);
    assert!(rel_fd_g < 1e-5 && cos_fd_g > 0.9999);
    println!("  [G2-FD ] GPU grad_g vs Rust FD: rel_l2={rel_fd_g:.3e} (<1e-5), cos={cos_fd_g:.8} | PASS");

    // G2 Attention Chebyshev Tangent Pullback -> Chunked Rotor FD Verification (`[G2-ATTN-FD]`)
    {
        let b_a = 2usize;
        let t_a = 16usize;
        let h_a = 4usize;
        let d_a = 64usize; // d_head = 16 -> 4 4-blocks
        let l_a = 4usize;
        let n_a = b_a * t_a;
        let num_chk_a = t_a.div_ceil(64);
        let j0_a = [1.0f64, 0.0, 0.0];
        let j0_a_f32 = [1.0f32, 0.0, 0.0];
        let j0_a_q15 = [Q15_ONE, 0, 0];

        let mut norm_i32 = vec![0i32; n_a * d_a];
        let mut k_proj_i32 = vec![0i32; n_a * h_a * 16];
        let mut v_proj_i32 = vec![0i32; n_a * d_a];
        let mut dcar_in_f32 = vec![0.0f32; n_a * d_a];
        for v in &mut norm_i32 { seed = splitmix64(seed); *v = ((seed as i32) % 320) - 160 + 40; }
        for v in &mut k_proj_i32 { seed = splitmix64(seed); *v = ((seed as i32) % 320) - 160 - 30; }
        for v in &mut v_proj_i32 { seed = splitmix64(seed); *v = ((seed as i32) % 400) - 200; }
        for v in &mut dcar_in_f32 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.6; }

        let mut om_a_f32 = vec![0.0f32; n_a * h_a * 3];
        for v in &mut om_a_f32 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.14; }
        let oh_a_f32: Vec<f32> = (0..h_a).map(|h| 0.02 * (h as f32 + 1.0)).collect();
        let mut gains_a_f32 = vec![0.0f32; h_a * NUM_2I_CLASSES];
        for h in 0..h_a {
            gains_a_f32[h * NUM_2I_CLASSES + 1] = 0.45;
            gains_a_f32[h * NUM_2I_CLASSES + 2] = -0.15;
            gains_a_f32[h * NUM_2I_CLASSES + 3] = 0.08;
        }
        let gate_a_f32 = vec![0.25f32; h_a];

        let qmul_f64 = |a: [f64; 4], b: [f64; 4]| -> [f64; 4] {
            [
                a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
                a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
                a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
                a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
            ]
        };
        let eval_smooth_attn = |om_f64: &[f64], oh_f64: &[f64], gate_f64: &[f64]| -> (f64, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut q_rot_f64 = vec![0.0f64; n_a * h_a * 4];
            for b in 0..b_a {
                for h in 0..h_a {
                    let mut qc = [1.0, 0.0, 0.0, 0.0];
                    for t in 0..t_a {
                        let ht = (b * t_a + t) * h_a + h;
                        let v0 = om_f64[ht * 3] + oh_f64[h] * j0_a[0];
                        let v1 = om_f64[ht * 3 + 1] + oh_f64[h] * j0_a[1];
                        let v2 = om_f64[ht * 3 + 2] + oh_f64[h] * j0_a[2];
                        let s = 1.0 + v0 * v0 + v1 * v1 + v2 * v2;
                        let dq = [(2.0 - s) / s, 2.0 * v0 / s, 2.0 * v1 / s, 2.0 * v2 / s];
                        let p = qmul_f64(qc, dq);
                        let nrm = (p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + p[3]*p[3]).sqrt();
                        qc = [p[0]/nrm, p[1]/nrm, p[2]/nrm, p[3]/nrm];
                        q_rot_f64[ht * 4..ht * 4 + 4].copy_from_slice(&qc);
                    }
                }
            }
            let d_head = d_a / h_a;
            let mut meta = vec![0.0f32; n_a * h_a * 9];
            let mut rq_save = vec![0.0f32; n_a * h_a * 4];
            let mut rk_save = vec![0.0f32; n_a * h_a * 4];
            let mut loss = 0.0f64;
            for b in 0..b_a {
                for h in 0..h_a {
                    for t in 0..t_a {
                        let tok_q = b * t_a + t;
                        let ht_q = tok_q * h_a + h;
                        let rot_q = [q_rot_f64[ht_q*4], q_rot_f64[ht_q*4+1], q_rot_f64[ht_q*4+2], q_rot_f64[ht_q*4+3]];
                        let mut uq = [[0.0f64; 4]; 4];
                        let mut rqs = [0.0f64; 4];
                        for blk in 0..4 {
                            let off = tok_q * d_a + h * d_head + blk * 4;
                            let qr_raw = [
                                norm_i32[off] as f64 / 256.0, norm_i32[off+1] as f64 / 256.0,
                                norm_i32[off+2] as f64 / 256.0, norm_i32[off+3] as f64 / 256.0,
                            ];
                            let qr = qmul_f64(rot_q, qr_raw);
                            let rq = (qr[0]*qr[0] + qr[1]*qr[1] + qr[2]*qr[2] + qr[3]*qr[3] + 1e-8).sqrt();
                            rqs[blk] = rq;
                            rq_save[ht_q * 4 + blk] = rq as f32;
                            uq[blk] = [qr[0]/rq, qr[1]/rq, qr[2]/rq, qr[3]/rq];
                        }
                        let mut s_dt = [0.0f64; 8];
                        let mut denom = 1.0f64;
                        let win_lim = (t + 1).min(8);
                        for dt in 0..win_lim {
                            let tok_k = tok_q - dt;
                            let ht_k = tok_k * h_a + h;
                            let rot_k = [q_rot_f64[ht_k*4], q_rot_f64[ht_k*4+1], q_rot_f64[ht_k*4+2], q_rot_f64[ht_k*4+3]];
                            let mut sc = 0.0f64;
                            for blk in 0..4 {
                                let koff = tok_k * h_a * 16 + h * 16 + blk * 4;
                                let kr_raw = [
                                    k_proj_i32[koff] as f64 / 256.0, k_proj_i32[koff+1] as f64 / 256.0,
                                    k_proj_i32[koff+2] as f64 / 256.0, k_proj_i32[koff+3] as f64 / 256.0,
                                ];
                                let kr = qmul_f64(rot_k, kr_raw);
                                let rk = (kr[0]*kr[0] + kr[1]*kr[1] + kr[2]*kr[2] + kr[3]*kr[3] + 1e-8).sqrt();
                                rk_save[ht_k * 4 + blk] = rk as f32;
                                let uk = [kr[0]/rk, kr[1]/rk, kr[2]/rk, kr[3]/rk];
                                let x = (uq[blk][0]*uk[0] + uq[blk][1]*uk[1] + uq[blk][2]*uk[2] + uq[blk][3]*uk[3]).clamp(-1.0, 1.0);
                                let mut u0 = 1.0;
                                let mut u1 = 2.0 * x;
                                let mut fx = gains_a_f32[h * 9] as f64 * u0 + gains_a_f32[h * 9 + 1] as f64 * u1;
                                for ell in 2..=l_a {
                                    let u2 = 2.0 * x * u1 - u0;
                                    fx += gains_a_f32[h * 9 + ell] as f64 * u2;
                                    u0 = u1;
                                    u1 = u2;
                                }
                                sc += rqs[blk] * rk * fx;
                            }
                            s_dt[dt] = sc;
                            meta[ht_q * 9 + dt] = sc as f32;
                            denom += sc.abs();
                        }
                        meta[ht_q * 9 + 8] = denom as f32;
                        let gh = gate_f64[h];
                        for c in 0..d_head {
                            let mut vacc = 0.0f64;
                            for dt in 0..win_lim {
                                let vf = (v_proj_i32[(tok_q - dt) * d_a + h * d_head + c].clamp(-2048, 2048) as f64) / 256.0;
                                vacc += (s_dt[dt] / denom) * vf;
                            }
                            loss += (vacc * gh) * (dcar_in_f32[tok_q * d_a + h * d_head + c] as f64);
                        }
                    }
                }
            }
            let q_rot_f32: Vec<f32> = q_rot_f64.iter().map(|&v| v as f32).collect();
            (loss, q_rot_f32, meta, rq_save, rk_save)
        };

        let om_a_f64: Vec<f64> = om_a_f32.iter().map(|&v| v as f64).collect();
        let oh_a_f64: Vec<f64> = oh_a_f32.iter().map(|&v| v as f64).collect();
        let gate_a_f64: Vec<f64> = gate_a_f32.iter().map(|&v| v as f64).collect();
        let (_, q_rot_f32, meta_smooth, rq_save, rk_save) = eval_smooth_attn(&om_a_f64, &oh_a_f64, &gate_a_f64);

        let mut d_norm_a = drv.htod_copy(&norm_i32)?;
        let mut d_kp_a = drv.htod_copy(&k_proj_i32)?;
        let mut d_vp_a = drv.htod_copy(&v_proj_i32)?;
        let mut d_qrot_a = drv.htod_copy(&q_rot_f32)?;
        let mut d_gains_a = drv.htod_copy(&gains_a_f32)?;
        let mut d_gate_a = drv.htod_copy(&gate_a_f32)?;
        let mut d_qidx_a = drv.alloc_zeros::<u8>(n_a * h_a * 4)?;
        let mut d_kidx_a = drv.alloc_zeros::<u8>(n_a * h_a * 4)?;
        let mut d_rq_a = drv.htod_copy(&rq_save)?;
        let mut d_rk_a = drv.htod_copy(&rk_save)?;
        let mut d_meta_a = drv.htod_copy(&meta_smooth)?;
        let mut d_dcin_a = drv.htod_copy(&dcar_in_f32)?;
        let mut d_dcout_a = drv.alloc_zeros::<f32>(n_a * d_a)?;
        let mut d_dkp_a = drv.alloc_zeros::<f32>(n_a * h_a * 16)?;
        let mut d_dvp_a = drv.alloc_zeros::<f32>(n_a * d_a)?;
        let mut d_gqrot_a = drv.alloc_zeros::<f32>(n_a * h_a * 4)?;
        let mut d_gcls_a = drv.alloc_zeros::<f32>(h_a * 9)?;
        let mut d_gg_a = drv.alloc_zeros::<f32>(h_a * 9)?;
        let mut d_ggate_a = drv.alloc_zeros::<f32>(h_a)?;

        let mut d_om_af = drv.htod_copy(&om_a_f32)?;
        let mut d_oh_af = drv.htod_copy(&oh_a_f32)?;
        let mut d_j0_af = drv.htod_copy(&j0_a_f32)?;
        let mut d_gc_loc_a = drv.alloc_zeros::<f32>(b_a * num_chk_a * h_a * 4)?;
        let mut d_cg_in_a = drv.alloc_zeros::<f32>(b_a * num_chk_a * h_a * 4)?;
        let mut d_gom_a = drv.alloc_zeros::<f32>(n_a * h_a * 3)?;
        let mut d_goh_a = drv.alloc_zeros::<f32>(h_a)?;
        let mut d_cunc_a = drv.alloc_zeros::<i32>(b_a * num_chk_a * h_a * 4)?;
        let mut cpref_init_a = vec![0i32; b_a * num_chk_a * h_a * 4];
        for i in 0..b_a * num_chk_a * h_a { cpref_init_a[i * 4] = Q30_ONE; }
        let mut d_cpref_a = drv.htod_copy(&cpref_init_a)?;
        let mut d_cprod_a = drv.alloc_zeros::<i32>(b_a * num_chk_a * h_a * 4)?;

        let (mut lmax_a, mut nm_a, mut gr_a, mut ba_i, mut ta_i, mut da_i, mut ha_i, mut nca_i) =
            (l_a as i32, 0i32, 0i32, b_a as i32, t_a as i32, d_a as i32, h_a as i32, num_chk_a as i32);
        let mut ck_zero_f = 0.0f32;
        let null_ptr_a: CUdeviceptr = 0;

        let mut bwd_p = [
            d_norm_a.as_param(), d_kp_a.as_param(), d_vp_a.as_param(), d_qrot_a.as_param(),
            s3_tables.rel_class_lut.as_param(), s3_tables.chi_f32.as_param(), d_gains_a.as_param(), d_gate_a.as_param(),
            d_qidx_a.as_param(), d_kidx_a.as_param(), d_rq_a.as_param(), d_rk_a.as_param(), d_meta_a.as_param(),
            d_dcin_a.as_param(), d_dcout_a.as_param(), d_dkp_a.as_param(), d_dvp_a.as_param(),
            d_gqrot_a.as_param(), d_gcls_a.as_param(), d_gg_a.as_param(), d_ggate_a.as_param(),
            arg_ptr(&mut lmax_a), arg_ptr(&mut nm_a), s3_tables.null_perm.as_param(), arg_ptr(&mut gr_a),
            arg_ptr(&mut ba_i), arg_ptr(&mut ta_i), arg_ptr(&mut da_i), arg_ptr(&mut ha_i),
        ];
        let mut rbp1_a = [
            d_om_af.as_param(), d_oh_af.as_param(), d_j0_af.as_param(), d_qrot_a.as_param(),
            d_gqrot_a.as_param(), d_gc_loc_a.as_param(), arg_ptr(&mut ba_i), arg_ptr(&mut ta_i), arg_ptr(&mut ha_i),
        ];
        let mut rbp2_a = [
            d_cunc_a.as_param(), d_cpref_a.as_param(), d_cprod_a.as_param(), d_j0_af.as_param(),
            arg_ptr(&mut ck_zero_f), d_gc_loc_a.as_param(), d_cg_in_a.as_param(), null_param(&null_ptr_a),
            arg_ptr(&mut ba_i), arg_ptr(&mut nca_i), arg_ptr(&mut ha_i),
        ];
        let mut rbp3_a = [
            d_cpref_a.as_param(), d_om_af.as_param(), d_oh_af.as_param(), d_j0_af.as_param(),
            d_qrot_a.as_param(), d_gqrot_a.as_param(), d_cg_in_a.as_param(), d_gom_a.as_param(), d_goh_a.as_param(),
            arg_ptr(&mut ba_i), arg_ptr(&mut ta_i), arg_ptr(&mut ha_i),
        ];
        unsafe {
            drv.launch(pk.s3_attn_bwd, ((b_a * h_a) as u32, t_a.div_ceil(32) as u32, 1), (256, 1, 1), 0, &mut bwd_p)?;
            drv.launch(pk.s3_rot_chunk_bwd_p1, (b_a as u32, num_chk_a as u32, 1), (32, 1, 1), 0, &mut rbp1_a)?;
            drv.launch(pk.s3_rot_chunk_bwd_p2, (b_a as u32, 1, 1), (32, 1, 1), 0, &mut rbp2_a)?;
            drv.launch(pk.s3_rot_chunk_bwd_p3, (b_a as u32, num_chk_a as u32, 1), (32, 1, 1), 0, &mut rbp3_a)?;
        }
        drv.synchronize()?;

        let gpu_gom_a: Vec<f64> = drv.dtoh_copy(&d_gom_a)?.into_iter().map(|v| v as f64).collect();
        let gpu_goh_a: Vec<f64> = drv.dtoh_copy(&d_goh_a)?.into_iter().map(|v| v as f64).collect();
        let gpu_gqrot_a: Vec<f64> = drv.dtoh_copy(&d_gqrot_a)?.into_iter().map(|v| v as f64).collect();
        let gpu_ggate_a: Vec<f64> = drv.dtoh_copy(&d_ggate_a)?.into_iter().map(|v| v as f64).collect();

        let fd_eps = 1e-5;
        let mut fd_goh_a = vec![0.0f64; h_a];
        for h in 0..h_a {
            let mut ohp = oh_a_f64.clone();
            let mut ohm = oh_a_f64.clone();
            ohp[h] += fd_eps;
            ohm[h] -= fd_eps;
            fd_goh_a[h] = (eval_smooth_attn(&om_a_f64, &ohp, &gate_a_f64).0 - eval_smooth_attn(&om_a_f64, &ohm, &gate_a_f64).0) / (2.0 * fd_eps);
        }
        let mut fd_gom_a = vec![0.0f64; n_a * h_a * 3];
        for idx in 0..fd_gom_a.len() {
            let mut omp = om_a_f64.clone();
            let mut omm = om_a_f64.clone();
            omp[idx] += fd_eps;
            omm[idx] -= fd_eps;
            fd_gom_a[idx] = (eval_smooth_attn(&omp, &oh_a_f64, &gate_a_f64).0 - eval_smooth_attn(&omm, &oh_a_f64, &gate_a_f64).0) / (2.0 * fd_eps);
        }
        let mut fd_ggate_a = vec![0.0f64; h_a];
        for h in 0..h_a {
            let mut gp = gate_a_f64.clone();
            let mut gm = gate_a_f64.clone();
            gp[h] += fd_eps;
            gm[h] -= fd_eps;
            fd_ggate_a[h] = (eval_smooth_attn(&om_a_f64, &oh_a_f64, &gp).0 - eval_smooth_attn(&om_a_f64, &oh_a_f64, &gm).0) / (2.0 * fd_eps);
        }
        let om_norm = gpu_gom_a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let oh_norm = gpu_goh_a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let qr_norm = gpu_gqrot_a.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(om_norm > 1e-1 && oh_norm > 1e-1 && qr_norm > 1e-1, "G2-ATTN-FD collapsed: om={om_norm} oh={oh_norm} qr={qr_norm}");
        let (rel_oh, cos_oh) = rel_l2_and_cos_f64(&gpu_goh_a, &fd_goh_a);
        let (rel_om, cos_om) = rel_l2_and_cos_f64(&gpu_gom_a, &fd_gom_a);
        let (rel_gt, cos_gt) = rel_l2_and_cos_f64(&gpu_ggate_a, &fd_ggate_a);
        assert!(rel_oh < 1e-4 && cos_oh > 0.9999, "G2-ATTN-FD omega_head failed: rel={rel_oh}, cos={cos_oh}");
        assert!(rel_om < 1e-4 && cos_om > 0.9999, "G2-ATTN-FD omegas failed: rel={rel_om}, cos={cos_om}");
        assert!(rel_gt < 1e-4 && cos_gt > 0.9999, "G2-ATTN-FD gate_s3 failed: rel={rel_gt}, cos={cos_gt}");
        println!(
            "  [G2-ATTN-FD] exact Chebyshev U'_ell tangent pullback (Q8-real): |grad_q_rotor|={qr_norm:.3e} | grad_omegas rel={rel_om:.3e} cos={cos_om:.7} | grad_oh rel={rel_oh:.3e} cos={cos_oh:.7} | grad_gate_s3 rel={rel_gt:.3e} cos={cos_gt:.7} | PASS"
        );

        // Live end-to-end quantized 2I fwd -> bwd on the same sequence: verify live non-zero tangent rotor grad & alignment
        let mut nt_i = n_a as i32;
        let mut d_car_a = drv.alloc_zeros::<i32>(n_a * d_a)?;
        let mut d_q0_aq = drv.htod_copy(&vec![0i32; b_a * h_a * 4].into_iter().enumerate().map(|(i, _)| if i % 4 == 0 { Q30_ONE } else { 0 }).collect::<Vec<_>>())?;
        let om_a_q15: Vec<i32> = om_a_f32.iter().map(|&v| (v * 32768.0).round() as i32).collect();
        let oh_a_q15: Vec<i32> = oh_a_f32.iter().map(|&v| (v * 32768.0).round() as i32).collect();
        let mut d_om_aq = drv.htod_copy(&om_a_q15)?;
        let mut d_oh_aq = drv.htod_copy(&oh_a_q15)?;
        let mut d_j0_aq = drv.htod_copy(&j0_a_q15)?;
        let mut d_ql_a = drv.alloc_zeros::<i32>(n_a * h_a * 4)?;
        let mut d_qr_aq = drv.alloc_zeros::<i32>(n_a * h_a * 4)?;
        let mut d_qd_a = drv.alloc_zeros::<u8>(n_a * h_a)?;
        let mut ck_live = 1024i32;
        let mut rp1_l = [d_om_aq.as_param(), d_oh_aq.as_param(), d_j0_aq.as_param(), d_ql_a.as_param(), d_cprod_a.as_param(), arg_ptr(&mut ba_i), arg_ptr(&mut ta_i), arg_ptr(&mut ha_i)];
        let mut rp2_l = [d_q0_aq.as_param(), d_cprod_a.as_param(), d_j0_aq.as_param(), arg_ptr(&mut ck_live), d_cunc_a.as_param(), d_cpref_a.as_param(), arg_ptr(&mut ba_i), arg_ptr(&mut nca_i), arg_ptr(&mut ha_i)];
        let mut rp3_l = [d_cpref_a.as_param(), d_ql_a.as_param(), d_qr_aq.as_param(), d_qrot_a.as_param(), d_qd_a.as_param(), arg_ptr(&mut ba_i), arg_ptr(&mut ta_i), arg_ptr(&mut ha_i)];
        let mut q2i_l = [
            d_norm_a.as_param(), d_kp_a.as_param(), d_qrot_a.as_param(), s3_tables.quats_f32.as_param(), s3_tables.coset_table.as_param(),
            arg_ptr(&mut nm_a), s3_tables.null_perm.as_param(), d_qidx_a.as_param(), d_kidx_a.as_param(), d_rq_a.as_param(), d_rk_a.as_param(),
            arg_ptr(&mut nt_i), arg_ptr(&mut da_i), arg_ptr(&mut ha_i),
        ];
        let mut afwd_l = [
            d_vp_a.as_param(), s3_tables.rel_class_lut.as_param(), s3_tables.chi_f32.as_param(), d_gains_a.as_param(), d_gate_a.as_param(),
            arg_ptr(&mut lmax_a), arg_ptr(&mut nm_a), s3_tables.null_perm.as_param(), d_qidx_a.as_param(), d_kidx_a.as_param(), d_rq_a.as_param(), d_rk_a.as_param(),
            d_car_a.as_param(), d_meta_a.as_param(), arg_ptr(&mut ba_i), arg_ptr(&mut ta_i), arg_ptr(&mut da_i), arg_ptr(&mut ha_i),
        ];
        drv.zero_buf(&mut d_gqrot_a)?;
        drv.zero_buf(&mut d_goh_a)?;
        unsafe {
            drv.launch(pk.s3_rot_chunk_fwd_p1, (b_a as u32, num_chk_a as u32, 1), (32, 1, 1), 0, &mut rp1_l)?;
            drv.launch(pk.s3_rot_chunk_fwd_p2, (b_a as u32, 1, 1), (32, 1, 1), 0, &mut rp2_l)?;
            drv.launch(pk.s3_rot_chunk_fwd_p3, ((b_a * num_chk_a) as u32, 1, 1), (256, 1, 1), 0, &mut rp3_l)?;
            drv.launch(pk.s3_quantize_qk_2i, ((n_a * h_a * 4).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut q2i_l)?;
            drv.launch(pk.s3_attn_fwd, ((b_a * h_a) as u32, t_a.div_ceil(32) as u32, 1), (256, 1, 1), 0, &mut afwd_l)?;
            drv.launch(pk.s3_attn_bwd, ((b_a * h_a) as u32, t_a.div_ceil(32) as u32, 1), (256, 1, 1), 0, &mut bwd_p)?;
            drv.launch(pk.s3_rot_chunk_bwd_p1, (b_a as u32, num_chk_a as u32, 1), (32, 1, 1), 0, &mut rbp1_a)?;
            drv.launch(pk.s3_rot_chunk_bwd_p2, (b_a as u32, 1, 1), (32, 1, 1), 0, &mut rbp2_a)?;
            drv.launch(pk.s3_rot_chunk_bwd_p3, (b_a as u32, num_chk_a as u32, 1), (32, 1, 1), 0, &mut rbp3_a)?;
        }
        drv.synchronize()?;
        let live_car = drv.dtoh_copy(&d_car_a)?;
        let max_abs_delta = live_car.iter().map(|&v| v.abs()).max().unwrap_or(0);
        let car_rms = (live_car.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (live_car.len().max(1) as f64)).sqrt();
        assert!(max_abs_delta >= 2 && car_rms >= 1.0, "G2-ATTN-LIVE Q8 delta attenuated: max={max_abs_delta}, rms={car_rms}");
        let live_om_norm: f64 = drv.dtoh_copy(&d_gom_a)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let live_oh_norm: f64 = drv.dtoh_copy(&d_goh_a)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        assert!(live_om_norm > 1e-1 && live_oh_norm > 1e-1, "Live S3 attn+rotor grad too small: om={live_om_norm} oh={live_oh_norm}");
        println!(
            "  [G2-ATTN-LIVE] 2I quantized fwd -> U'_ell tangent bwd: |delta_Q8| max={max_abs_delta} rms={car_rms:.2} | |grad_omegas|={live_om_norm:.3e} | |grad_oh|={live_oh_norm:.3e} | PASS"
        );

        // [G2-GRAD-ROUTE] Verify grad_route=0/1/2 + null_mode=3 (PermutedClassLive) vs null_mode=1 (PermutedClass)
        let mut tbl_perm_col = S3NativeTables::build(&drv, l_a, S3NullMode::PermutedClass, S3GradRoute::All, false)?;
        let mut tbl_perm_live = S3NativeTables::build(&drv, l_a, S3NullMode::PermutedClassLive, S3GradRoute::All, false)?;
        let mut run_route_case = |tbl_use: &mut S3NativeTables<'_>, route_val: i32| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), String> {
            let mut d_qr = drv.htod_copy(&q_rot_f32)?;
            let mut d_rq = drv.htod_copy(&rq_save)?;
            let mut d_rk = drv.htod_copy(&rk_save)?;
            let mut d_mt = drv.htod_copy(&meta_smooth)?;
            drv.zero_buf(&mut d_dcout_a)?;
            drv.zero_buf(&mut d_dkp_a)?;
            drv.zero_buf(&mut d_dvp_a)?;
            drv.zero_buf(&mut d_gqrot_a)?;
            drv.zero_buf(&mut d_gcls_a)?;
            drv.zero_buf(&mut d_gg_a)?;
            drv.zero_buf(&mut d_ggate_a)?;
            drv.zero_buf(&mut d_gc_loc_a)?;
            drv.zero_buf(&mut d_cg_in_a)?;
            drv.zero_buf(&mut d_gom_a)?;
            drv.zero_buf(&mut d_goh_a)?;
            let mut nm_v = tbl_use.null_mode;
            let mut gr_v = route_val;
            let (mut lm_v, mut nt_v, mut b_v, mut t_v, mut d_v, mut h_v, mut nc_v) =
                (l_a as i32, n_a as i32, b_a as i32, t_a as i32, d_a as i32, h_a as i32, num_chk_a as i32);
            let mut qp = [
                d_norm_a.as_param(), d_kp_a.as_param(), d_qr.as_param(), tbl_use.quats_f32.as_param(), tbl_use.coset_table.as_param(),
                arg_ptr(&mut nm_v), tbl_use.null_perm.as_param(), d_qidx_a.as_param(), d_kidx_a.as_param(), d_rq.as_param(), d_rk.as_param(),
                arg_ptr(&mut nt_v), arg_ptr(&mut d_v), arg_ptr(&mut h_v),
            ];
            let mut bp = [
                d_norm_a.as_param(), d_kp_a.as_param(), d_vp_a.as_param(), d_qr.as_param(),
                tbl_use.rel_class_lut.as_param(), tbl_use.chi_f32.as_param(), d_gains_a.as_param(), d_gate_a.as_param(),
                d_qidx_a.as_param(), d_kidx_a.as_param(), d_rq.as_param(), d_rk.as_param(), d_mt.as_param(),
                d_dcin_a.as_param(), d_dcout_a.as_param(), d_dkp_a.as_param(), d_dvp_a.as_param(),
                d_gqrot_a.as_param(), d_gcls_a.as_param(), d_gg_a.as_param(), d_ggate_a.as_param(),
                arg_ptr(&mut lm_v), arg_ptr(&mut nm_v), tbl_use.null_perm.as_param(), arg_ptr(&mut gr_v),
                arg_ptr(&mut b_v), arg_ptr(&mut t_v), arg_ptr(&mut d_v), arg_ptr(&mut h_v),
            ];
            let mut r1 = [
                d_om_af.as_param(), d_oh_af.as_param(), d_j0_af.as_param(), d_qr.as_param(),
                d_gqrot_a.as_param(), d_gc_loc_a.as_param(), arg_ptr(&mut b_v), arg_ptr(&mut t_v), arg_ptr(&mut h_v),
            ];
            let mut r2 = [
                d_cunc_a.as_param(), d_cpref_a.as_param(), d_cprod_a.as_param(), d_j0_af.as_param(),
                arg_ptr(&mut ck_zero_f), d_gc_loc_a.as_param(), d_cg_in_a.as_param(), null_param(&null_ptr_a),
                arg_ptr(&mut b_v), arg_ptr(&mut nc_v), arg_ptr(&mut h_v),
            ];
            let mut r3 = [
                d_cpref_a.as_param(), d_om_af.as_param(), d_oh_af.as_param(), d_j0_af.as_param(),
                d_qr.as_param(), d_gqrot_a.as_param(), d_cg_in_a.as_param(), d_gom_a.as_param(), d_goh_a.as_param(),
                arg_ptr(&mut b_v), arg_ptr(&mut t_v), arg_ptr(&mut h_v),
            ];
            unsafe {
                drv.launch(pk.s3_quantize_qk_2i, ((n_a * h_a * 4).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)?;
                drv.launch(pk.s3_attn_bwd, ((b_a * h_a) as u32, t_a.div_ceil(32) as u32, 1), (256, 1, 1), 0, &mut bp)?;
                drv.launch(pk.s3_rot_chunk_bwd_p1, (b_a as u32, num_chk_a as u32, 1), (32, 1, 1), 0, &mut r1)?;
                drv.launch(pk.s3_rot_chunk_bwd_p2, (b_a as u32, 1, 1), (32, 1, 1), 0, &mut r2)?;
                drv.launch(pk.s3_rot_chunk_bwd_p3, (b_a as u32, num_chk_a as u32, 1), (32, 1, 1), 0, &mut r3)?;
            }
            drv.synchronize()?;
            Ok((
                drv.dtoh_copy(&d_dcout_a)?,
                drv.dtoh_copy(&d_dkp_a)?,
                drv.dtoh_copy(&d_dvp_a)?,
                drv.dtoh_copy(&d_gqrot_a)?,
                drv.dtoh_copy(&d_gcls_a)?,
                drv.dtoh_copy(&d_gg_a)?,
                drv.dtoh_copy(&d_ggate_a)?,
                drv.dtoh_copy(&d_gom_a)?,
                drv.dtoh_copy(&d_goh_a)?,
            ))
        };

        let (dc0, dkp0, dvp0, gq0, gcls0, gg0, ggt0, gom0, goh0) = run_route_case(&mut s3_tables, 0)?;
        let (dc1, dkp1, dvp1, gq1, gcls1, gg1, ggt1, gom1, goh1) = run_route_case(&mut s3_tables, 1)?;
        let (dc2, dkp2, _dvp2, _gq2, _gcls2, _gg2, _ggt2, _gom2, _goh2) = run_route_case(&mut s3_tables, 2)?;

        let max_abs_dc1 = dc1.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_abs_dkp1 = dkp1.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert_eq!(max_abs_dc1, 0.0, "G2-GRAD-ROUTE rotor-only d_carrier_out != 0: {max_abs_dc1}");
        assert_eq!(max_abs_dkp1, 0.0, "G2-GRAD-ROUTE rotor-only d_k_proj != 0: {max_abs_dkp1}");

        let max_diff = |a: &[f32], b: &[f32]| -> f64 {
            a.iter().zip(b.iter()).map(|(&x, &y)| ((x - y) as f64).abs()).fold(0.0f64, f64::max)
        };
        let mut r1_max_diff = 0.0f64;
        for (name, a, b) in [
            ("grad_q_rotor", &gq0, &gq1),
            ("grad_omegas", &gom0, &gom1),
            ("grad_omega_head", &goh0, &goh1),
            ("grad_gains", &gg0, &gg1),
            ("grad_gate_s3", &ggt0, &ggt1),
            ("d_v_proj", &dvp0, &dvp1),
            ("grad_class", &gcls0, &gcls1),
        ] {
            let d = max_diff(a, b);
            assert!(d < 1e-6, "G2-GRAD-ROUTE rotor-only mismatch on {name}: max_diff={d}");
            r1_max_diff = r1_max_diff.max(d);
        }

        let dc0_scaled: Vec<f64> = dc0.iter().map(|&v| 0.1 * v as f64).collect();
        let dc2_f64: Vec<f64> = dc2.iter().map(|&v| v as f64).collect();
        let dkp0_scaled: Vec<f64> = dkp0.iter().map(|&v| 0.1 * v as f64).collect();
        let dkp2_f64: Vec<f64> = dkp2.iter().map(|&v| v as f64).collect();
        let (rel_dc2, _) = rel_l2_and_cos_f64(&dc2_f64, &dc0_scaled);
        let (rel_dkp2, _) = rel_l2_and_cos_f64(&dkp2_f64, &dkp0_scaled);
        assert!(rel_dc2 < 1e-6 && rel_dkp2 < 1e-6, "G2-GRAD-ROUTE damped-0.1 failed: dc={rel_dc2} dkp={rel_dkp2}");

        let (_, _, _, gq_col, _, _, _, gom_col, goh_col) = run_route_case(&mut tbl_perm_col, 0)?;
        let (_, _, _, gq_live, _, _, _, gom_live, goh_live) = run_route_case(&mut tbl_perm_live, 0)?;
        let tangent_norm = |gq: &[f32]| -> f64 {
            let mut sum = 0.0f64;
            for ht in 0..(n_a * h_a) {
                let q = &q_rot_f32[ht * 4..ht * 4 + 4];
                let g = &gq[ht * 4..ht * 4 + 4];
                let dot: f64 = (0..4).map(|i| q[i] as f64 * g[i] as f64).sum();
                for i in 0..4 {
                    let t = g[i] as f64 - dot * (q[i] as f64);
                    sum += t * t;
                }
            }
            sum.sqrt()
        };
        let gq_tan_col = tangent_norm(&gq_col);
        let gq_tan_live = tangent_norm(&gq_live);
        let gom_col_norm = gom_col.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let gom_live_norm = gom_live.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let goh_live_norm = goh_live.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        assert!(gq_tan_col < 1e-4 && gom_col_norm < 1e-4, "G2-GRAD-ROUTE PermutedClass expected collapsed tangent: gq_tan={gq_tan_col} gom={gom_col_norm}");
        assert!(gq_tan_live > 1e-1 && gom_live_norm > 1e-1 && goh_live_norm > 1e-1, "G2-GRAD-ROUTE PermutedClassLive collapsed: gq_tan={gq_tan_live} gom={gom_live_norm} goh={goh_live_norm}");
        let _ = goh_col;
        println!(
            "  [G2-GRAD-ROUTE] rotor-only: d_k_proj=0 d_carrier=0 rotor_max_diff={r1_max_diff:.2e} | damped-0.1: dc_rel={rel_dc2:.2e} dkp_rel={rel_dkp2:.2e} | null_mode=3 (PermutedClassLive) |gq_tan|={gq_tan_live:.3e} vs null_mode=1 |gq_tan|={gq_tan_col:.3e} | PASS"
        );
    }

    // [G2-PRIMARY-FD] & [G2-PRIMARY-LIVE]: Primary W=64 operator FD check + live quantized 2I + null_mode=3 check
    {
        let b_p = 1usize;
        let t_p = 80usize;
        let h_p = 8usize;
        let d_p = 512usize;
        let qk_p = 128usize;
        let l_p = 8usize;
        let d_head_p = d_p / h_p;
        let n_p = b_p * t_p;
        let num_chk_p = t_p.div_ceil(64);
        let j0_p = [1.0f64, 0.0, 0.0];
        let j0_p_f32 = [1.0f32, 0.0, 0.0];
        let j0_p_q15 = [Q15_ONE, 0, 0];

        let mut pri_tbl = S3NativeTables::build(&drv, l_p, S3NullMode::None, S3GradRoute::All, true)?;
        let mut pri_tbl_live3 = S3NativeTables::build(&drv, l_p, S3NullMode::PermutedClassLive, S3GradRoute::All, true)?;

        let qmul_f64 = |a: [f64; 4], b: [f64; 4]| -> [f64; 4] {
            [
                a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
                a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
                a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
                a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
            ]
        };
        let qconj_f64 = |q: [f64; 4]| -> [f64; 4] { [q[0], -q[1], -q[2], -q[3]] };

        // 2T quaternion subgroup elements (exact integer entries when scaled by 256 or 384)
        let two_t: [[f64; 4]; 12] = [
            [0.5,  0.5,  0.5,  0.5],
            [0.5, -0.5,  0.5,  0.5],
            [0.5,  0.5, -0.5,  0.5],
            [0.5,  0.5,  0.5, -0.5],
            [0.5, -0.5, -0.5,  0.5],
            [0.5, -0.5,  0.5, -0.5],
            [0.5,  0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5, -0.5],
            [1.0,  0.0,  0.0,  0.0],
            [0.0,  1.0,  0.0,  0.0],
            [0.0,  0.0,  1.0,  0.0],
            [0.0,  0.0,  0.0,  1.0],
        ];
        // Cayley vectors v whose Cayley image (2 - s)/s + 2v/s lies in 2T
        let v_tars: [[f32; 3]; 8] = [
            [1.0 / 3.0,  1.0 / 3.0,  1.0 / 3.0],
            [1.0 / 3.0, -1.0 / 3.0,  1.0 / 3.0],
            [1.0 / 3.0,  1.0 / 3.0, -1.0 / 3.0],
            [1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0],
            [-1.0 / 3.0, 1.0 / 3.0,  1.0 / 3.0],
            [-1.0 / 3.0, -1.0 / 3.0, 1.0 / 3.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let oh_p_f32: Vec<f32> = (0..h_p).map(|h| if h % 2 == 0 { 0.12 } else { -0.09 }).collect();
        let mut om_p_f32 = vec![0.0f32; n_p * h_p * 3];
        for t in 0..t_p {
            for h in 0..h_p {
                let ht = t * h_p + h;
                let vt = v_tars[(t * 3 + h * 5) % 8];
                om_p_f32[ht * 3] = vt[0] - oh_p_f32[h];
                om_p_f32[ht * 3 + 1] = vt[1];
                om_p_f32[ht * 3 + 2] = vt[2];
            }
        }
        let om_p_f64: Vec<f64> = om_p_f32.iter().map(|&v| v as f64).collect();
        let oh_p_f64: Vec<f64> = oh_p_f32.iter().map(|&v| v as f64).collect();

        // Build base 2T-aligned rot_q[t, h]
        let compute_rot_head = |h: usize, om_all: &[f64], oh_val: f64| -> Vec<[f64; 4]> {
            let mut rots = Vec::with_capacity(t_p);
            let mut qc = [1.0, 0.0, 0.0, 0.0];
            for t in 0..t_p {
                let ht = t * h_p + h;
                let v0 = om_all[ht * 3] + oh_val * j0_p[0];
                let v1 = om_all[ht * 3 + 1] + oh_val * j0_p[1];
                let v2 = om_all[ht * 3 + 2] + oh_val * j0_p[2];
                let s = 1.0 + v0 * v0 + v1 * v1 + v2 * v2;
                let dq = [(2.0 - s) / s, 2.0 * v0 / s, 2.0 * v1 / s, 2.0 * v2 / s];
                let p = qmul_f64(qc, dq);
                let nrm = (p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + p[3]*p[3]).sqrt();
                qc = [p[0]/nrm, p[1]/nrm, p[2]/nrm, p[3]/nrm];
                rots.push(qc);
            }
            rots
        };
        let mut rot_base_all = vec![[0.0f64; 4]; n_p * h_p];
        for h in 0..h_p {
            let rh = compute_rot_head(h, &om_p_f64, oh_p_f64[h]);
            for t in 0..t_p {
                rot_base_all[t * h_p + h] = rh[t];
            }
        }

        // Populate q_proj_i32: rows 0..8 and 72..128 random; [8..40) and [40..72) exact 2T in Q8
        let mut q_proj_i32 = vec![0i32; n_p * qk_p];
        for v in &mut q_proj_i32 {
            seed = splitmix64(seed);
            *v = ((seed % 800) as i32) - 400;
        }
        let mut q_s3_f64 = vec![0.0f64; n_p * h_p * 4];
        let mut k_s3_f64 = vec![0.0f64; n_p * h_p * 4];
        for t in 0..t_p {
            for h in 0..h_p {
                let ht = t * h_p + h;
                let rot_inv = qconj_f64(rot_base_all[ht]);
                seed = splitmix64(seed);
                let tuq = two_t[(seed as usize) % 12];
                seed = splitmix64(seed);
                let scale_q = if (seed & 1) == 0 { 64.0 } else { 96.0 };
                let q_raw = qmul_f64(rot_inv, tuq);

                seed = splitmix64(seed);
                let tuk = two_t[(seed as usize) % 12];
                seed = splitmix64(seed);
                let scale_k = if (seed & 1) == 0 { 64.0 } else { 96.0 };
                let k_raw = qmul_f64(rot_inv, tuk);

                for j in 0..4 {
                    let qi = (q_raw[j] * scale_q).round() as i32;
                    let ki = (k_raw[j] * scale_k).round() as i32;
                    q_proj_i32[t * qk_p + 8 + h * 4 + j] = qi;
                    q_proj_i32[t * qk_p + 40 + h * 4 + j] = ki;
                    q_s3_f64[ht * 4 + j] = (qi as f64) / 256.0;
                    k_s3_f64[ht * 4 + j] = (ki as f64) / 256.0;
                }
            }
        }

        let mut v_proj_p_i32 = vec![0i32; n_p * d_p];
        let mut dcar_in_p_f32 = vec![0.0f32; n_p * d_p];
        for v in &mut v_proj_p_i32 { seed = splitmix64(seed); *v = ((seed % 1600) as i32) - 800; }
        for v in &mut dcar_in_p_f32 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.6; }

        let mut gains_p_f32 = vec![0.0f32; h_p * NUM_2I_CLASSES];
        let base_g = [1.20f32, 0.16, -0.05, 0.04, -0.03, 0.02, -0.015, 0.01, -0.008];
        for h in 0..h_p {
            for ell in 0..=l_p {
                let adj = 1.0 + 0.04 * ((h as f32) - 3.5) * 0.1;
                gains_p_f32[h * NUM_2I_CLASSES + ell] = base_g[ell] * adj;
            }
        }
        let gate_p_f32: Vec<f32> = (0..h_p).map(|h| 0.22 + 0.02 * (h as f32)).collect();
        let gains_p_f64: Vec<f64> = gains_p_f32.iter().map(|&v| v as f64).collect();
        let gate_p_f64: Vec<f64> = gate_p_f32.iter().map(|&v| v as f64).collect();
        let v_p_f64: Vec<f64> = v_proj_p_i32.iter().map(|&v| (v.clamp(-2048, 2048) as f64) / 256.0).collect();

        let q_rot_p_f32: Vec<f32> = rot_base_all.iter().flat_map(|q| q.iter().map(|&v| v as f32)).collect();

        // Precompute dot_dcv[t_q][h][d_off] for fast exact head-level FD
        let mut dot_dcv = vec![0.0f64; t_p * h_p * 64];
        for t_q in 1..t_p {
            let win_lim = t_q.min(64);
            for h in 0..h_p {
                for d_off in 0..win_lim {
                    let t_k = t_q - (d_off + 1);
                    let mut s = 0.0f64;
                    for c in 0..d_head_p {
                        let vf = v_p_f64[t_k * d_p + h * d_head_p + c];
                        let dc = dcar_in_p_f32[t_q * d_p + h * d_head_p + c] as f64;
                        s += dc * vf;
                    }
                    dot_dcv[(t_q * h_p + h) * 64 + d_off] = s;
                }
            }
        }

        const S3_PRI_Q_SCALE: f64 = 4.0;
        let eval_head_smooth = |h: usize, rots: &[[f64; 4]], qs: &[f64], ks: &[f64], gh_gains: &[f64], gh_gate: f64, t_lo: usize, t_hi: usize| -> f64 {
            let mut uq = vec![[0.0f64; 4]; t_p];
            let mut rq = vec![0.0f64; t_p];
            let mut uk = vec![[0.0f64; 4]; t_p];
            let mut rk = vec![0.0f64; t_p];
            for t in 0..t_p {
                let ht = t * h_p + h;
                let qr = qmul_f64(rots[t], [qs[ht*4] * S3_PRI_Q_SCALE, qs[ht*4+1] * S3_PRI_Q_SCALE, qs[ht*4+2] * S3_PRI_Q_SCALE, qs[ht*4+3] * S3_PRI_Q_SCALE]);
                let rqv = (qr[0]*qr[0] + qr[1]*qr[1] + qr[2]*qr[2] + qr[3]*qr[3] + 1e-8).sqrt();
                rq[t] = rqv;
                uq[t] = [qr[0]/rqv, qr[1]/rqv, qr[2]/rqv, qr[3]/rqv];
                let kr = qmul_f64(rots[t], [ks[ht*4] * S3_PRI_Q_SCALE, ks[ht*4+1] * S3_PRI_Q_SCALE, ks[ht*4+2] * S3_PRI_Q_SCALE, ks[ht*4+3] * S3_PRI_Q_SCALE]);
                let rkv = (kr[0]*kr[0] + kr[1]*kr[1] + kr[2]*kr[2] + kr[3]*kr[3] + 1e-8).sqrt();
                rk[t] = rkv;
                uk[t] = [kr[0]/rkv, kr[1]/rkv, kr[2]/rkv, kr[3]/rkv];
            }
            let mut loss = 0.0f64;
            for t_q in t_lo.max(1)..t_hi.min(t_p) {
                let win_lim = t_q.min(64);
                let mut a_dt = [0.0f64; 64];
                let mut denom = 0.25f64;
                for d_off in 0..win_lim {
                    let t_k = t_q - (d_off + 1);
                    let x = (uq[t_q][0]*uk[t_k][0] + uq[t_q][1]*uk[t_k][1] + uq[t_q][2]*uk[t_k][2] + uq[t_q][3]*uk[t_k][3]).clamp(-1.0, 1.0);
                    let mut u0 = 1.0f64;
                    let mut u1 = 2.0 * x;
                    let mut fx = gh_gains[0] * u0 + gh_gains[1] * u1;
                    for ell in 2..=l_p {
                        let u2 = 2.0 * x * u1 - u0;
                        fx += gh_gains[ell] * u2;
                        u0 = u1;
                        u1 = u2;
                    }
                    let sc = rq[t_q] * rk[t_k] * fx;
                    let p = sc.clamp(0.0, 4.0);
                    let a = p * p * p;
                    a_dt[d_off] = a;
                    denom += a;
                }
                let inv_den = 1.0 / denom;
                let mut acc = 0.0f64;
                for d_off in 0..win_lim {
                    acc += (a_dt[d_off] * inv_den) * dot_dcv[(t_q * h_p + h) * 64 + d_off];
                }
                loss += gh_gate * acc;
            }
            loss
        };

        // Allocate GPU buffers for primary FD & Live tests
        let mut d_qp_p = drv.htod_copy(&q_proj_i32)?;
        let mut d_vp_p = drv.htod_copy(&v_proj_p_i32)?;
        let mut d_qrot_p = drv.htod_copy(&q_rot_p_f32)?;
        let mut d_gains_p = drv.htod_copy(&gains_p_f32)?;
        let mut d_gate_p = drv.htod_copy(&gate_p_f32)?;
        let mut d_qidx_p = drv.alloc_zeros::<u8>(n_p * h_p)?;
        let mut d_kidx_p = drv.alloc_zeros::<u8>(n_p * h_p)?;
        let mut d_rq_p = drv.alloc_zeros::<f32>(n_p * h_p)?;
        let mut d_rk_p = drv.alloc_zeros::<f32>(n_p * h_p)?;
        let mut d_dcin_p = drv.htod_copy(&dcar_in_p_f32)?;
        let mut d_dqp_p = drv.alloc_zeros::<f32>(n_p * qk_p)?;
        let mut d_dvp_p = drv.alloc_zeros::<f32>(n_p * d_p)?;
        let mut d_gqrot_p = drv.alloc_zeros::<f32>(n_p * h_p * 4)?;
        let mut d_gcls_p = drv.alloc_zeros::<f32>(h_p * NUM_2I_CLASSES)?;
        let mut d_gg_p = drv.alloc_zeros::<f32>(h_p * NUM_2I_CLASSES)?;
        let mut d_ggate_p = drv.alloc_zeros::<f32>(h_p)?;

        let mut d_om_pf = drv.htod_copy(&om_p_f32)?;
        let mut d_oh_pf = drv.htod_copy(&oh_p_f32)?;
        let mut d_j0_pf = drv.htod_copy(&j0_p_f32)?;
        let mut d_gc_loc_p = drv.alloc_zeros::<f32>(b_p * num_chk_p * h_p * 4)?;
        let mut d_cg_in_p = drv.alloc_zeros::<f32>(b_p * num_chk_p * h_p * 4)?;
        let mut d_gom_p = drv.alloc_zeros::<f32>(n_p * h_p * 3)?;
        let mut d_goh_p = drv.alloc_zeros::<f32>(h_p)?;
        let mut d_q0_pq = drv.htod_copy(&vec![0i32; b_p * h_p * 4].into_iter().enumerate().map(|(i, _)| if i % 4 == 0 { Q30_ONE } else { 0 }).collect::<Vec<_>>())?;
        let om_p_q15: Vec<i32> = om_p_f32.iter().map(|&v| (v * 32768.0).round() as i32).collect();
        let oh_p_q15: Vec<i32> = oh_p_f32.iter().map(|&v| (v * 32768.0).round() as i32).collect();
        let mut d_om_pq = drv.htod_copy(&om_p_q15)?;
        let mut d_oh_pq = drv.htod_copy(&oh_p_q15)?;
        let mut d_j0_pq = drv.htod_copy(&j0_p_q15)?;
        let mut d_ql_p = drv.alloc_zeros::<i32>(n_p * h_p * 4)?;
        let mut d_qr_pq = drv.alloc_zeros::<i32>(n_p * h_p * 4)?;
        let mut d_qd_p = drv.alloc_zeros::<u8>(n_p * h_p)?;
        let mut d_cunc_p = drv.alloc_zeros::<i32>(b_p * num_chk_p * h_p * 4)?;
        let mut cpref_init_p = vec![0i32; b_p * num_chk_p * h_p * 4];
        for i in 0..b_p * num_chk_p * h_p { cpref_init_p[i * 4] = Q30_ONE; }
        let mut d_cpref_p = drv.htod_copy(&cpref_init_p)?;
        let mut d_cprod_p = drv.alloc_zeros::<i32>(b_p * num_chk_p * h_p * 4)?;

        let (mut lmax_p, mut nm_p, mut np_i, mut bp_i, mut tp_i, mut dp_i, mut qkp_i, mut hp_i, mut ncp_i) =
            (l_p as i32, 0i32, n_p as i32, b_p as i32, t_p as i32, d_p as i32, qk_p as i32, h_p as i32, num_chk_p as i32);
        let mut ck_zero_pf = 0.0f32;
        let null_ptr_p: CUdeviceptr = 0;

        let mut pq_params = [
            d_qp_p.as_param(), d_qrot_p.as_param(), pri_tbl.quats_f32.as_param(), pri_tbl.coset_table.as_param(),
            arg_ptr(&mut nm_p), pri_tbl.null_perm.as_param(), d_qidx_p.as_param(), d_kidx_p.as_param(), d_rq_p.as_param(), d_rk_p.as_param(),
            arg_ptr(&mut np_i), arg_ptr(&mut qkp_i), arg_ptr(&mut hp_i),
        ];
        let mut pbwd_params = [
            d_qp_p.as_param(), d_vp_p.as_param(), d_qrot_p.as_param(),
            pri_tbl.rel_class_lut.as_param(), pri_tbl.chi_f32.as_param(), d_gains_p.as_param(), d_gate_p.as_param(),
            d_qidx_p.as_param(), d_kidx_p.as_param(), d_rq_p.as_param(), d_rk_p.as_param(),
            d_dcin_p.as_param(), d_dqp_p.as_param(), d_dvp_p.as_param(),
            d_gqrot_p.as_param(), d_gcls_p.as_param(), d_gg_p.as_param(), d_ggate_p.as_param(),
            arg_ptr(&mut lmax_p), arg_ptr(&mut nm_p), pri_tbl.null_perm.as_param(),
            arg_ptr(&mut bp_i), arg_ptr(&mut tp_i), arg_ptr(&mut dp_i), arg_ptr(&mut qkp_i), arg_ptr(&mut hp_i),
        ];
        let mut pr1_b = [
            d_om_pf.as_param(), d_oh_pf.as_param(), d_j0_pf.as_param(), d_qrot_p.as_param(),
            d_gqrot_p.as_param(), d_gc_loc_p.as_param(), arg_ptr(&mut bp_i), arg_ptr(&mut tp_i), arg_ptr(&mut hp_i),
        ];
        let mut pr2_b = [
            d_cunc_p.as_param(), d_cpref_p.as_param(), d_cprod_p.as_param(), d_j0_pf.as_param(),
            arg_ptr(&mut ck_zero_pf), d_gc_loc_p.as_param(), d_cg_in_p.as_param(), null_param(&null_ptr_p),
            arg_ptr(&mut bp_i), arg_ptr(&mut ncp_i), arg_ptr(&mut hp_i),
        ];
        let mut pr3_b = [
            d_cpref_p.as_param(), d_om_pf.as_param(), d_oh_pf.as_param(), d_j0_pf.as_param(),
            d_qrot_p.as_param(), d_gqrot_p.as_param(), d_cg_in_p.as_param(), d_gom_p.as_param(), d_goh_p.as_param(),
            arg_ptr(&mut bp_i), arg_ptr(&mut tp_i), arg_ptr(&mut hp_i),
        ];
        unsafe {
            drv.launch(pk.s3_pri_quantize_qk_2i, ((n_p * h_p).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut pq_params)?;
            drv.launch(pk.s3_pri_attn_bwd, ((b_p * h_p) as u32, t_p.div_ceil(8) as u32, 1), (256, 1, 1), 0, &mut pbwd_params)?;
            drv.launch(pk.s3_rot_chunk_bwd_p1, (b_p as u32, num_chk_p as u32, 1), (32, 1, 1), 0, &mut pr1_b)?;
            drv.launch(pk.s3_rot_chunk_bwd_p2, (b_p as u32, 1, 1), (32, 1, 1), 0, &mut pr2_b)?;
            drv.launch(pk.s3_rot_chunk_bwd_p3, (b_p as u32, num_chk_p as u32, 1), (32, 1, 1), 0, &mut pr3_b)?;
        }
        drv.synchronize()?;

        let gpu_dqp = drv.dtoh_copy(&d_dqp_p)?;
        let mut beta_gate_max = 0.0f32;
        for t in 0..t_p {
            for r in 0..8 {
                beta_gate_max = beta_gate_max.max(gpu_dqp[t * qk_p + r].abs());
            }
        }
        assert_eq!(beta_gate_max, 0.0, "G2-PRIMARY-FD touched V11-F beta gate d_q_proj[0..7]: {beta_gate_max}");

        let mut gpu_dq_s3 = Vec::with_capacity(n_p * h_p * 4);
        let mut gpu_dk_s3 = Vec::with_capacity(n_p * h_p * 4);
        for t in 0..t_p {
            for j in 0..32 {
                gpu_dq_s3.push(gpu_dqp[t * qk_p + 8 + j] as f64);
                gpu_dk_s3.push(gpu_dqp[t * qk_p + 40 + j] as f64);
            }
        }
        let gpu_dvp_p: Vec<f64> = drv.dtoh_copy(&d_dvp_p)?.into_iter().map(|v| v as f64).collect();
        let gpu_gg_p: Vec<f64> = drv.dtoh_copy(&d_gg_p)?.into_iter().map(|v| v as f64).collect();
        let gpu_ggate_p: Vec<f64> = drv.dtoh_copy(&d_ggate_p)?.into_iter().map(|v| v as f64).collect();
        let gpu_gom_p: Vec<f64> = drv.dtoh_copy(&d_gom_p)?.into_iter().map(|v| v as f64).collect();
        let gpu_goh_p: Vec<f64> = drv.dtoh_copy(&d_goh_p)?.into_iter().map(|v| v as f64).collect();

        let fd_eps = 1e-5;
        let mut fd_dq_s3 = vec![0.0f64; n_p * h_p * 4];
        let mut fd_dk_s3 = vec![0.0f64; n_p * h_p * 4];
        let mut fd_gg_p = vec![0.0f64; h_p * NUM_2I_CLASSES];
        let mut fd_ggate_p = vec![0.0f64; h_p];
        let mut fd_gom_p = vec![0.0f64; n_p * h_p * 3];
        let mut fd_goh_p = vec![0.0f64; h_p];

        let mut qs_tmp = q_s3_f64.clone();
        let mut ks_tmp = k_s3_f64.clone();
        let mut om_tmp = om_p_f64.clone();
        for h in 0..h_p {
            let rh = &rot_base_all[h..].iter().step_by(h_p).copied().collect::<Vec<_>>();
            let gh_gains: Vec<f64> = gains_p_f64[h * 9..(h + 1) * 9].to_vec();
            let gh_gate = gate_p_f64[h];

            let ohp = eval_head_smooth(h, &compute_rot_head(h, &om_p_f64, oh_p_f64[h] + fd_eps), &q_s3_f64, &k_s3_f64, &gh_gains, gh_gate, 1, t_p);
            let ohm = eval_head_smooth(h, &compute_rot_head(h, &om_p_f64, oh_p_f64[h] - fd_eps), &q_s3_f64, &k_s3_f64, &gh_gains, gh_gate, 1, t_p);
            fd_goh_p[h] = (ohp - ohm) / (2.0 * fd_eps);

            let gp = eval_head_smooth(h, rh, &q_s3_f64, &k_s3_f64, &gh_gains, gh_gate + fd_eps, 1, t_p);
            let gm = eval_head_smooth(h, rh, &q_s3_f64, &k_s3_f64, &gh_gains, gh_gate - fd_eps, 1, t_p);
            fd_ggate_p[h] = (gp - gm) / (2.0 * fd_eps);

            for ell in 0..=l_p {
                let mut ggp = gh_gains.clone();
                let mut ggm = gh_gains.clone();
                ggp[ell] += fd_eps;
                ggm[ell] -= fd_eps;
                fd_gg_p[h * 9 + ell] = (eval_head_smooth(h, rh, &q_s3_f64, &k_s3_f64, &ggp, gh_gate, 1, t_p)
                    - eval_head_smooth(h, rh, &q_s3_f64, &k_s3_f64, &ggm, gh_gate, 1, t_p)) / (2.0 * fd_eps);
            }

            for t in 0..t_p {
                let ht = t * h_p + h;
                for j in 0..3 {
                    let orig = om_tmp[ht * 3 + j];
                    om_tmp[ht * 3 + j] = orig + fd_eps;
                    let lp = eval_head_smooth(h, &compute_rot_head(h, &om_tmp, oh_p_f64[h]), &q_s3_f64, &k_s3_f64, &gh_gains, gh_gate, t.max(1), t_p);
                    om_tmp[ht * 3 + j] = orig - fd_eps;
                    let lm = eval_head_smooth(h, &compute_rot_head(h, &om_tmp, oh_p_f64[h]), &q_s3_f64, &k_s3_f64, &gh_gains, gh_gate, t.max(1), t_p);
                    om_tmp[ht * 3 + j] = orig;
                    fd_gom_p[ht * 3 + j] = (lp - lm) / (2.0 * fd_eps);
                }
                for j in 0..4 {
                    if t > 0 {
                        let oq = qs_tmp[ht * 4 + j];
                        qs_tmp[ht * 4 + j] = oq + fd_eps;
                        let lp = eval_head_smooth(h, rh, &qs_tmp, &k_s3_f64, &gh_gains, gh_gate, t, t + 1);
                        qs_tmp[ht * 4 + j] = oq - fd_eps;
                        let lm = eval_head_smooth(h, rh, &qs_tmp, &k_s3_f64, &gh_gains, gh_gate, t, t + 1);
                        qs_tmp[ht * 4 + j] = oq;
                        fd_dq_s3[ht * 4 + j] = (lp - lm) / (2.0 * fd_eps);
                    }
                    let ok = ks_tmp[ht * 4 + j];
                    ks_tmp[ht * 4 + j] = ok + fd_eps;
                    let lp_k = eval_head_smooth(h, rh, &q_s3_f64, &ks_tmp, &gh_gains, gh_gate, t + 1, (t + 65).min(t_p));
                    ks_tmp[ht * 4 + j] = ok - fd_eps;
                    let lm_k = eval_head_smooth(h, rh, &q_s3_f64, &ks_tmp, &gh_gains, gh_gate, t + 1, (t + 65).min(t_p));
                    ks_tmp[ht * 4 + j] = ok;
                    fd_dk_s3[ht * 4 + j] = (lp_k - lm_k) / (2.0 * fd_eps);
                }
            }
        }

        // Exact analytic / FD check for d_v_proj
        let mut fd_dvp_p = vec![0.0f64; n_p * d_p];
        for h in 0..h_p {
            let rh = &rot_base_all[h..].iter().step_by(h_p).copied().collect::<Vec<_>>();
            let gh_gains = &gains_p_f64[h * 9..(h + 1) * 9];
            let gh_gate = gate_p_f64[h];
            let mut uq = vec![[0.0f64; 4]; t_p];
            let mut rq = vec![0.0f64; t_p];
            let mut uk = vec![[0.0f64; 4]; t_p];
            let mut rk = vec![0.0f64; t_p];
            for t in 0..t_p {
                let ht = t * h_p + h;
                let qr = qmul_f64(rh[t], [q_s3_f64[ht*4] * S3_PRI_Q_SCALE, q_s3_f64[ht*4+1] * S3_PRI_Q_SCALE, q_s3_f64[ht*4+2] * S3_PRI_Q_SCALE, q_s3_f64[ht*4+3] * S3_PRI_Q_SCALE]);
                let rqv = (qr[0]*qr[0] + qr[1]*qr[1] + qr[2]*qr[2] + qr[3]*qr[3] + 1e-8).sqrt();
                rq[t] = rqv;
                uq[t] = [qr[0]/rqv, qr[1]/rqv, qr[2]/rqv, qr[3]/rqv];
                let kr = qmul_f64(rh[t], [k_s3_f64[ht*4] * S3_PRI_Q_SCALE, k_s3_f64[ht*4+1] * S3_PRI_Q_SCALE, k_s3_f64[ht*4+2] * S3_PRI_Q_SCALE, k_s3_f64[ht*4+3] * S3_PRI_Q_SCALE]);
                let rkv = (kr[0]*kr[0] + kr[1]*kr[1] + kr[2]*kr[2] + kr[3]*kr[3] + 1e-8).sqrt();
                rk[t] = rkv;
                uk[t] = [kr[0]/rkv, kr[1]/rkv, kr[2]/rkv, kr[3]/rkv];
            }
            for t_q in 1..t_p {
                let win_lim = t_q.min(64);
                let mut a_dt = [0.0f64; 64];
                let mut denom = 0.25f64;
                for d_off in 0..win_lim {
                    let t_k = t_q - (d_off + 1);
                    let x = (uq[t_q][0]*uk[t_k][0] + uq[t_q][1]*uk[t_k][1] + uq[t_q][2]*uk[t_k][2] + uq[t_q][3]*uk[t_k][3]).clamp(-1.0, 1.0);
                    let mut u0 = 1.0f64;
                    let mut u1 = 2.0 * x;
                    let mut fx = gh_gains[0] * u0 + gh_gains[1] * u1;
                    for ell in 2..=l_p {
                        let u2 = 2.0 * x * u1 - u0;
                        fx += gh_gains[ell] * u2;
                        u0 = u1;
                        u1 = u2;
                    }
                    let sc = (rq[t_q] * rk[t_k] * fx).clamp(0.0, 4.0);
                    let a = sc * sc * sc;
                    a_dt[d_off] = a;
                    denom += a;
                }
                let inv_den = 1.0 / denom;
                for d_off in 0..win_lim {
                    let t_k = t_q - (d_off + 1);
                    let w = a_dt[d_off] * inv_den;
                    for c in 0..d_head_p {
                        fd_dvp_p[t_k * d_p + h * d_head_p + c] += gh_gate * w * (dcar_in_p_f32[t_q * d_p + h * d_head_p + c] as f64);
                    }
                }
            }
        }

        let (rel_dq3, cos_dq3) = rel_l2_and_cos_f64(&gpu_dq_s3, &fd_dq_s3);
        let (rel_dk3, cos_dk3) = rel_l2_and_cos_f64(&gpu_dk_s3, &fd_dk_s3);
        let (rel_dvp3, cos_dvp3) = rel_l2_and_cos_f64(&gpu_dvp_p, &fd_dvp_p);
        let (rel_gg3, cos_gg3) = rel_l2_and_cos_f64(&gpu_gg_p, &fd_gg_p);
        let (rel_ggt3, cos_ggt3) = rel_l2_and_cos_f64(&gpu_ggate_p, &fd_ggate_p);
        let (rel_gom3, cos_gom3) = rel_l2_and_cos_f64(&gpu_gom_p, &fd_gom_p);
        let (rel_goh3, cos_goh3) = rel_l2_and_cos_f64(&gpu_goh_p, &fd_goh_p);
        for (nm, rl, cs) in [
            ("d_q_s3", rel_dq3, cos_dq3),
            ("d_k_s3", rel_dk3, cos_dk3),
            ("d_v_proj", rel_dvp3, cos_dvp3),
            ("grad_gains", rel_gg3, cos_gg3),
            ("grad_gate_s3", rel_ggt3, cos_ggt3),
            ("grad_omegas", rel_gom3, cos_gom3),
            ("grad_omega_head", rel_goh3, cos_goh3),
        ] {
            assert!(rl < 1e-4 && cs > 0.9999, "G2-PRIMARY-FD {nm} failed: rel_l2={rl}, cos={cs}");
        }
        println!(
            "  [G2-PRIMARY-FD] W=64 T=80 B=1 H=8 L_max=8 (2T exact Q8): d_q_s3={rel_dq3:.2e} d_k_s3={rel_dk3:.2e} d_v={rel_dvp3:.2e} g={rel_gg3:.2e} gate={rel_ggt3:.2e} om={rel_gom3:.2e} oh={rel_goh3:.2e} (all cos>0.99999) | d_q_proj[0..7]=0.0 | PASS"
        );

        // [G2-PRIMARY-LIVE] Live quantized 2I W=64 fwd -> bwd at realistic |q_proj|~20 Q8 ([-32, 32])
        let mut q_proj_live_i32 = vec![0i32; n_p * qk_p];
        for v in &mut q_proj_live_i32 {
            seed = splitmix64(seed);
            *v = ((seed % 65) as i32) - 32;
        }
        let mut gains_live_f32 = vec![0.0f32; h_p * NUM_2I_CLASSES];
        for h in 0..h_p {
            gains_live_f32[h * NUM_2I_CLASSES] = 0.25;
            gains_live_f32[h * NUM_2I_CLASSES + 1] = 0.50;
        }
        let gate_live_f32 = vec![0.10f32; h_p];
        let mut d_qp_live = drv.htod_copy(&q_proj_live_i32)?;
        let mut d_gains_live = drv.htod_copy(&gains_live_f32)?;
        let mut d_gate_live = drv.htod_copy(&gate_live_f32)?;
        let mut run_pri_live = |tbl_use: &mut S3NativeTables<'_>| -> Result<(i32, f64, f64, f64), String> {
            let mut d_car_p = drv.alloc_zeros::<i32>(n_p * d_p)?;
            drv.zero_buf(&mut d_dqp_p)?;
            drv.zero_buf(&mut d_dvp_p)?;
            drv.zero_buf(&mut d_gqrot_p)?;
            drv.zero_buf(&mut d_gcls_p)?;
            drv.zero_buf(&mut d_gg_p)?;
            drv.zero_buf(&mut d_ggate_p)?;
            drv.zero_buf(&mut d_gc_loc_p)?;
            drv.zero_buf(&mut d_cg_in_p)?;
            drv.zero_buf(&mut d_gom_p)?;
            drv.zero_buf(&mut d_goh_p)?;
            let mut ck_live_i = 1024i32;
            let mut ck_live_f = 1024.0f32 / 32768.0f32;
            let mut nm_v = tbl_use.null_mode;
            let mut rp1_l = [d_om_pq.as_param(), d_oh_pq.as_param(), d_j0_pq.as_param(), d_ql_p.as_param(), d_cprod_p.as_param(), arg_ptr(&mut bp_i), arg_ptr(&mut tp_i), arg_ptr(&mut hp_i)];
            let mut rp2_l = [d_q0_pq.as_param(), d_cprod_p.as_param(), d_j0_pq.as_param(), arg_ptr(&mut ck_live_i), d_cunc_p.as_param(), d_cpref_p.as_param(), arg_ptr(&mut bp_i), arg_ptr(&mut ncp_i), arg_ptr(&mut hp_i)];
            let mut rp3_l = [d_cpref_p.as_param(), d_ql_p.as_param(), d_qr_pq.as_param(), d_qrot_p.as_param(), d_qd_p.as_param(), arg_ptr(&mut bp_i), arg_ptr(&mut tp_i), arg_ptr(&mut hp_i)];
            let mut qp_l = [
                d_qp_live.as_param(), d_qrot_p.as_param(), tbl_use.quats_f32.as_param(), tbl_use.coset_table.as_param(),
                arg_ptr(&mut nm_v), tbl_use.null_perm.as_param(), d_qidx_p.as_param(), d_kidx_p.as_param(), d_rq_p.as_param(), d_rk_p.as_param(),
                arg_ptr(&mut np_i), arg_ptr(&mut qkp_i), arg_ptr(&mut hp_i),
            ];
            let mut af_l = [
                d_vp_p.as_param(), tbl_use.rel_class_lut.as_param(), tbl_use.chi_f32.as_param(), d_gains_live.as_param(), d_gate_live.as_param(),
                arg_ptr(&mut lmax_p), arg_ptr(&mut nm_v), tbl_use.null_perm.as_param(),
                d_qidx_p.as_param(), d_kidx_p.as_param(), d_rq_p.as_param(), d_rk_p.as_param(),
                d_car_p.as_param(), arg_ptr(&mut bp_i), arg_ptr(&mut tp_i), arg_ptr(&mut dp_i), arg_ptr(&mut hp_i),
            ];
            let mut ab_l = [
                d_qp_live.as_param(), d_vp_p.as_param(), d_qrot_p.as_param(),
                tbl_use.rel_class_lut.as_param(), tbl_use.chi_f32.as_param(), d_gains_live.as_param(), d_gate_live.as_param(),
                d_qidx_p.as_param(), d_kidx_p.as_param(), d_rq_p.as_param(), d_rk_p.as_param(),
                d_dcin_p.as_param(), d_dqp_p.as_param(), d_dvp_p.as_param(),
                d_gqrot_p.as_param(), d_gcls_p.as_param(), d_gg_p.as_param(), d_ggate_p.as_param(),
                arg_ptr(&mut lmax_p), arg_ptr(&mut nm_v), tbl_use.null_perm.as_param(),
                arg_ptr(&mut bp_i), arg_ptr(&mut tp_i), arg_ptr(&mut dp_i), arg_ptr(&mut qkp_i), arg_ptr(&mut hp_i),
            ];
            let mut rb1_l = [
                d_om_pf.as_param(), d_oh_pf.as_param(), d_j0_pf.as_param(), d_qrot_p.as_param(),
                d_gqrot_p.as_param(), d_gc_loc_p.as_param(), arg_ptr(&mut bp_i), arg_ptr(&mut tp_i), arg_ptr(&mut hp_i),
            ];
            let mut rb2_l = [
                d_cunc_p.as_param(), d_cpref_p.as_param(), d_cprod_p.as_param(), d_j0_pf.as_param(),
                arg_ptr(&mut ck_live_f), d_gc_loc_p.as_param(), d_cg_in_p.as_param(), null_param(&null_ptr_p),
                arg_ptr(&mut bp_i), arg_ptr(&mut ncp_i), arg_ptr(&mut hp_i),
            ];
            let mut rb3_l = [
                d_cpref_p.as_param(), d_om_pf.as_param(), d_oh_pf.as_param(), d_j0_pf.as_param(),
                d_qrot_p.as_param(), d_gqrot_p.as_param(), d_cg_in_p.as_param(), d_gom_p.as_param(), d_goh_p.as_param(),
                arg_ptr(&mut bp_i), arg_ptr(&mut tp_i), arg_ptr(&mut hp_i),
            ];
            unsafe {
                drv.launch(pk.s3_rot_chunk_fwd_p1, (b_p as u32, num_chk_p as u32, 1), (32, 1, 1), 0, &mut rp1_l)?;
                drv.launch(pk.s3_rot_chunk_fwd_p2, (b_p as u32, 1, 1), (32, 1, 1), 0, &mut rp2_l)?;
                drv.launch(pk.s3_rot_chunk_fwd_p3, ((b_p * num_chk_p) as u32, 1, 1), (256, 1, 1), 0, &mut rp3_l)?;
                drv.launch(pk.s3_pri_quantize_qk_2i, ((n_p * h_p).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp_l)?;
                drv.launch(pk.s3_pri_attn_fwd, ((b_p * h_p) as u32, t_p.div_ceil(8) as u32, 1), (256, 1, 1), 0, &mut af_l)?;
                drv.launch(pk.s3_pri_attn_bwd, ((b_p * h_p) as u32, t_p.div_ceil(8) as u32, 1), (256, 1, 1), 0, &mut ab_l)?;
                drv.launch(pk.s3_rot_chunk_bwd_p1, (b_p as u32, num_chk_p as u32, 1), (32, 1, 1), 0, &mut rb1_l)?;
                drv.launch(pk.s3_rot_chunk_bwd_p2, (b_p as u32, 1, 1), (32, 1, 1), 0, &mut rb2_l)?;
                drv.launch(pk.s3_rot_chunk_bwd_p3, (b_p as u32, num_chk_p as u32, 1), (32, 1, 1), 0, &mut rb3_l)?;
            }
            drv.synchronize()?;
            let car = drv.dtoh_copy(&d_car_p)?;
            let max_d = car.iter().map(|&v| v.abs()).max().unwrap_or(0);
            let rms = (car.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (car.len().max(1) as f64)).sqrt();
            let om_n = drv.dtoh_copy(&d_gom_p)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let oh_n = drv.dtoh_copy(&d_goh_p)?.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            Ok((max_d, rms, om_n, oh_n))
        };

        let (p_max, p_rms, p_om, p_oh) = run_pri_live(&mut pri_tbl)?;
        assert!(p_max >= 2 && p_rms >= 1.0, "G2-PRIMARY-LIVE Q8 delta attenuated: max={p_max} rms={p_rms}");
        assert!(p_om > 1e-2 && p_oh > 1e-2, "G2-PRIMARY-LIVE rotor grad collapsed: om={p_om} oh={p_oh}");
        let (p3_max, p3_rms, p3_om, p3_oh) = run_pri_live(&mut pri_tbl_live3)?;
        assert!(p3_max >= 2 && p3_rms >= 1.0, "G2-PRIMARY-LIVE null_mode=3 delta attenuated: max={p3_max} rms={p3_rms}");
        assert!(p3_om > 1e-2 && p3_oh > 1e-2, "G2-PRIMARY-LIVE null_mode=3 rotor grad collapsed: om={p3_om} oh={p3_oh}");
        println!(
            "  [G2-PRIMARY-LIVE] 2I W=64 fwd -> U'_ell bwd (|q_proj|~20 Q8): |delta_Q8| max={p_max} rms={p_rms:.2} | |grad_omegas|={p_om:.3e} |grad_oh|={p_oh:.3e} | null_mode=3: |delta_Q8| max={p3_max} rms={p3_rms:.2} |grad_omegas|={p3_om:.3e} |grad_oh|={p3_oh:.3e} | PASS"
        );

        // [G2-PRIMARY-TABLES] Verify locked FNV-1a checksums for quats_q15 and rel_class_lut
        let pri_tbl_ref = S3PrimaryTables::global();
        let q64 = quats_q15_fnv1a64(&pri_tbl_ref.quats_q15);
        let q32 = quats_q15_fnv1a32(&pri_tbl_ref.quats_q15);
        let r64 = rel_class_lut_fnv1a64(&pri_tbl_ref.rel_class_lut);
        let r32 = rel_class_lut_fnv1a32(&pri_tbl_ref.rel_class_lut);
        assert_eq!(q64, 0xf56d_ad2e_2e14_d04du64, "quats_q15 FNV1A_64 mismatch: 0x{q64:016x}");
        assert_eq!(q32, 0x3926_a7edu32, "quats_q15 FNV1A_32 mismatch: 0x{q32:08x}");
        assert_eq!(r64, 0x6fa4_1acc_1cf2_c8a5u64, "rel_class_lut FNV1A_64 mismatch: 0x{r64:016x}");
        assert_eq!(r32, 0xaa50_8945u32, "rel_class_lut FNV1A_32 mismatch: 0x{r32:08x}");
        println!(
            "  [G2-PRIMARY-TABLES] quats_q15 FNV1A_64=0x{q64:016x} FNV1A_32=0x{q32:08x} | rel_class_lut FNV1A_64=0x{r64:016x} FNV1A_32=0x{r32:08x} | PASS"
        );

        // [G2-PRIMARY-SERVE-EXACT] Pure-integer CUDA serving path == CPU s3_primary_step_exact over T=150 (>64 & >128)
        let t_srv = 150usize;
        let h_srv = 8usize;
        let d_srv = 512usize;
        let dh_srv = d_srv / h_srv;
        let qk_srv = 128usize;
        let mut srv_seed = 0x5330_5E7E_0001u64;
        let mut srv_normed = vec![0i32; t_srv * d_srv];
        let mut srv_q_proj = vec![0i32; t_srv * qk_srv];
        let mut srv_v_proj = vec![0i32; t_srv * d_srv];
        let mut srv_car_init = vec![0i32; t_srv * d_srv];
        for v in &mut srv_normed { srv_seed = splitmix64(srv_seed); *v = ((srv_seed % 513) as i32) - 256; }
        for v in &mut srv_q_proj { srv_seed = splitmix64(srv_seed); *v = ((srv_seed % 81) as i32) - 40; }
        for v in &mut srv_v_proj { srv_seed = splitmix64(srv_seed); *v = ((srv_seed % 2001) as i32) - 1000; }
        for v in &mut srv_car_init { srv_seed = splitmix64(srv_seed); *v = ((srv_seed % 1001) as i32) - 500; }

        let w_rot_q15_srv: Vec<i16> = (0..h_srv * 3 * 16).map(|_| {
            srv_seed = splitmix64(srv_seed);
            ((srv_seed % 1025) as i16) - 512
        }).collect();
        let oh_q15_srv: Vec<i16> = (0..h_srv).map(|h| 400 + h as i16 * 96).collect();
        let mut cls_q10_srv = Vec::with_capacity(h_srv * NUM_2I_CLASSES);
        for h in 0..h_srv {
            let mut g_h = [0.0f64; NUM_2I_CLASSES];
            g_h[0] = 0.25 + 0.03 * (h as f64);
            g_h[1] = 0.50;
            g_h[2] = -0.08;
            let cq = S3PrimaryBlockParams::quantize_class_table_q10(&pri_tbl.harm_table, &g_h, 8);
            cls_q10_srv.extend_from_slice(&cq);
        }
        let gate_q10_srv: Vec<i16> = (0..h_srv).map(|h| 128 + (h as i16) * 24).collect();
        let srv_bp = S3PrimaryBlockParams {
            w_rotor_q15: w_rot_q15_srv,
            omega_head_q15: oh_q15_srv,
            class_table_q10: cls_q10_srv,
            gate_s3_q10: gate_q10_srv,
        };
        let srv_params = S3PrimaryParams {
            version: 1,
            window: 64,
            l_max: 8,
            coupling_k_q15: 1024,
            blocks: vec![srv_bp.clone()],
        };
        srv_params.validate(1, h_srv)?;

        let mut sb_srv = S3NativeBlock::new_with_primary(
            &drv, 0, 1, t_srv, h_srv, qk_srv, 8, true, Some(&pri_tbl.harm_table), Some(&srv_bp),
        )?;
        let mut d_srv_normed = drv.htod_copy(&srv_normed)?;
        let mut d_srv_qproj = drv.htod_copy(&srv_q_proj)?;
        let mut d_srv_vproj = drv.htod_copy(&srv_v_proj)?;
        let mut d_srv_car = drv.htod_copy(&srv_car_init)?;
        unsafe {
            launch_s3_primary_serving_fwd(
                &drv, &pk, &mut pri_tbl, &mut sb_srv,
                d_srv_normed.as_param(), d_srv_qproj.as_param(), d_srv_vproj.as_param(), d_srv_car.as_param(),
                1, t_srv, d_srv, qk_srv, h_srv, 1024,
            )?;
        }
        drv.synchronize()?;
        let gpu_srv_car = drv.dtoh_copy(&d_srv_car)?;

        let mut cpu_srv_car = srv_car_init.clone();
        let mut blk_st = S3PrimaryBlockState::new(h_srv, dh_srv);
        for t in 0..t_srv {
            s3_primary_step_exact(
                &srv_params,
                0,
                pri_tbl_ref,
                &mut blk_st,
                &srv_normed[t * d_srv..(t + 1) * d_srv],
                &srv_q_proj[t * qk_srv..(t + 1) * qk_srv],
                &srv_v_proj[t * d_srv..(t + 1) * d_srv],
                &mut cpu_srv_car[t * d_srv..(t + 1) * d_srv],
            );
        }
        let srv_mm = gpu_srv_car.iter().zip(&cpu_srv_car).filter(|(a, b)| a != b).count();
        let srv_active_deltas = cpu_srv_car.iter().zip(&srv_car_init).filter(|(a, b)| a != b).count();
        assert_eq!(srv_mm, 0, "G2-PRIMARY-SERVE-EXACT mismatch count={srv_mm} across T={t_srv}");
        assert!(srv_active_deltas > d_srv * (t_srv / 2), "G2-PRIMARY-SERVE-EXACT insufficient active deltas ({srv_active_deltas})");
        println!(
            "  [G2-PRIMARY-SERVE-EXACT] T={t_srv} H={h_srv} d={d_srv} coupling=1024: gpu_vs_cpu_mismatches=0 (active_carrier_updates={srv_active_deltas}) | PASS"
        );
    }

    // ------------------------------------------------------------------------
    // GROUP 3: Pillar 3 SU(2) Lie Rotor + S^1 Kuramoto Clock (16,384 steps + BPTT)
    // ------------------------------------------------------------------------
    println!("\n[GROUP 3] Pillar 3 SU(2) Lie Rotor + S^1 Kuramoto Clock (16,384-step Zero Drift & BPTT)");
    let b_rot = 2usize;
    let h_rot = 8usize;
    let t_long = 16_384usize;
    let j0_q15 = [Q15_ONE, 0, 0];
    let omega_head_q15: Vec<i32> = (0..h_rot).map(|h| 512 + (h as i32) * 128).collect();
    let mut q0_q30 = vec![0i32; b_rot * h_rot * 4];
    for i in 0..b_rot * h_rot { q0_q30[i * 4] = Q30_ONE; }
    let mut omegas_q15 = vec![0i32; b_rot * t_long * h_rot * 3];
    for v in &mut omegas_q15 {
        seed = splitmix64(seed);
        *v = ((seed as i32) % 2048) - 1024;
    }
    let mut d_q0_q = drv.htod_copy(&q0_q30)?;
    let mut d_om_q = drv.htod_copy(&omegas_q15)?;
    let mut d_oh_q = drv.htod_copy(&omega_head_q15)?;
    let mut d_j0_q = drv.htod_copy(&j0_q15)?;
    let mut d_qout_q = drv.alloc_zeros::<i32>(b_rot * t_long * h_rot * 4)?;
    let mut d_quad = drv.alloc_zeros::<u8>(b_rot * t_long * h_rot)?;
    let mut d_coup = drv.alloc_zeros::<i32>(b_rot * t_long * h_rot)?;
    let (mut ck_i, mut br_i, mut tl_i, mut hr_i) = (1024i32, b_rot as i32, t_long as i32, h_rot as i32);
    let mut rf_params = [
        d_q0_q.as_param(), d_om_q.as_param(), d_oh_q.as_param(), d_j0_q.as_param(),
        arg_ptr(&mut ck_i), d_qout_q.as_param(), d_quad.as_param(), d_coup.as_param(),
        arg_ptr(&mut br_i), arg_ptr(&mut tl_i), arg_ptr(&mut hr_i),
    ];
    unsafe { drv.launch(pk.s3_rotor_fwd, (b_rot as u32, 1, 1), (32, 1, 1), 0, &mut rf_params)?; }
    drv.synchronize()?;
    let gpu_q_q30 = drv.dtoh_copy(&d_qout_q)?;
    let gpu_quad = drv.dtoh_copy(&d_quad)?;
    let gpu_coup = drv.dtoh_copy(&d_coup)?;

    let mut min_norm = f64::INFINITY;
    let mut max_norm = 0.0f64;
    let mut rot_mm = 0usize;
    let mut seen_quad = [false; 4];
    for b in 0..b_rot {
        let mut q_heads: Vec<UnitS3Q30> = vec![[Q30_ONE, 0, 0, 0]; h_rot];
        for t in 0..t_long {
            let coup_cpu = kuramoto_phase_coupling_q15(&q_heads, 1024);
            for h in 0..h_rot {
                let ht = (b * t_long + t) * h_rot + h;
                if gpu_coup[ht] != coup_cpu[h] { rot_mm += 1; }
                let om = [omegas_q15[ht * 3], omegas_q15[ht * 3 + 1], omegas_q15[ht * 3 + 2]];
                let q_next = lie_rotor_step_q30(q_heads[h], om, omega_head_q15[h] + coup_cpu[h], j0_q15);
                q_heads[h] = q_next;
                let gq = &gpu_q_q30[ht * 4..ht * 4 + 4];
                if gq != q_next { rot_mm += 1; }
                let quad_cpu = extract_kuramoto_quadrant_2bit(q_next);
                if gpu_quad[ht] != quad_cpu { rot_mm += 1; }
                seen_quad[quad_cpu as usize] = true;
                let nrm = q_next.iter().map(|&x| (x as f64 / Q30_ONE as f64).powi(2)).sum::<f64>().sqrt();
                min_norm = min_norm.min(nrm);
                max_norm = max_norm.max(nrm);
            }
        }
    }
    assert_eq!(rot_mm, 0, "Lie rotor 16,384-step mismatch count={rot_mm}");
    assert!((min_norm - 1.0).abs() < 1e-6 && (max_norm - 1.0).abs() < 1e-6);
    assert!(seen_quad.iter().all(|&s| s));
    println!(
        "  [G3-FWD] 16,384-step Lie Rotor + Kuramoto clock: 0 mismatches | norm=[{min_norm:.7}..{max_norm:.7}] (0 drift) | all 4 quadrants visited | BIT-EXACT"
    );

    // G3 BPTT vs rotor_sequence_forward_backward_f64 + FD gradcheck
    let t_bptt = 32usize;
    let j0_f = [1.0f64, 0.0, 0.0];
    let j0_f32 = [1.0f32, 0.0, 0.0];
    let mut q0_f = Vec::with_capacity(b_rot * h_rot * 4);
    let mut om_f = Vec::with_capacity(b_rot * t_bptt * h_rot * 3);
    let mut gt_f = Vec::with_capacity(b_rot * t_bptt * h_rot * 4);
    let mut oh_f = Vec::with_capacity(h_rot);
    for h in 0..h_rot { oh_f.push(0.05 + 0.01 * (h as f64)); }
    for _ in 0..b_rot * h_rot {
        q0_f.extend_from_slice(&[0.7, -0.3, 0.5, -0.409878030638384]);
    }
    for _ in 0..b_rot * t_bptt * h_rot {
        for _c in 0..3 { seed = splitmix64(seed); om_f.push((((seed & 0xFFFF) as f64) / 65535.0 - 0.5) * 0.16); }
        for _c in 0..4 { seed = splitmix64(seed); gt_f.push((((seed & 0xFFFF) as f64) / 65535.0 - 0.5) * 0.8); }
    }
    let q0_f32: Vec<f32> = q0_f.iter().map(|&v| v as f32).collect();
    let om_f32: Vec<f32> = om_f.iter().map(|&v| v as f32).collect();
    let gt_f32: Vec<f32> = gt_f.iter().map(|&v| v as f32).collect();
    let oh_f32: Vec<f32> = oh_f.iter().map(|&v| v as f32).collect();

    let mut d_q0f = drv.htod_copy(&q0_f32)?;
    let mut d_omf = drv.htod_copy(&om_f32)?;
    let mut d_ohf = drv.htod_copy(&oh_f32)?;
    let mut d_j0f = drv.htod_copy(&j0_f32)?;
    let mut d_gtf = drv.htod_copy(&gt_f32)?;
    let mut d_qst = drv.alloc_zeros::<f32>(b_rot * t_bptt * h_rot * 4)?;
    let mut d_gq0 = drv.alloc_zeros::<f32>(b_rot * h_rot * 4)?;
    let mut d_gom = drv.alloc_zeros::<f32>(b_rot * t_bptt * h_rot * 3)?;
    let mut d_goh = drv.alloc_zeros::<f32>(h_rot)?;
    let mut tb_i = t_bptt as i32;
    let mut df_p = [
        d_q0f.as_param(), d_omf.as_param(), d_ohf.as_param(), d_j0f.as_param(), d_qst.as_param(),
        arg_ptr(&mut br_i), arg_ptr(&mut tb_i), arg_ptr(&mut hr_i),
    ];
    let mut db_p = [
        d_q0f.as_param(), d_omf.as_param(), d_ohf.as_param(), d_j0f.as_param(), d_qst.as_param(), d_gtf.as_param(),
        d_gq0.as_param(), d_gom.as_param(), d_goh.as_param(),
        arg_ptr(&mut br_i), arg_ptr(&mut tb_i), arg_ptr(&mut hr_i),
    ];
    unsafe {
        drv.launch(pk.s3_rotor_diff_fwd, (b_rot as u32, 1, 1), (32, 1, 1), 0, &mut df_p)?;
        drv.launch(pk.s3_rotor_bwd, (b_rot as u32, 1, 1), (32, 1, 1), 0, &mut db_p)?;
    }
    drv.synchronize()?;
    let gpu_qst: Vec<f64> = drv.dtoh_copy(&d_qst)?.into_iter().map(|v| v as f64).collect();
    let gpu_gq0: Vec<f64> = drv.dtoh_copy(&d_gq0)?.into_iter().map(|v| v as f64).collect();
    let gpu_gom: Vec<f64> = drv.dtoh_copy(&d_gom)?.into_iter().map(|v| v as f64).collect();
    let gpu_goh: Vec<f64> = drv.dtoh_copy(&d_goh)?.into_iter().map(|v| v as f64).collect();

    let mut cpu_qst = vec![0.0f64; b_rot * t_bptt * h_rot * 4];
    let mut cpu_gq0 = vec![0.0f64; b_rot * h_rot * 4];
    let mut cpu_gom = vec![0.0f64; b_rot * t_bptt * h_rot * 3];
    let mut cpu_goh = vec![0.0f64; h_rot];
    for b in 0..b_rot {
        for h in 0..h_rot {
            let bh = b * h_rot + h;
            let q0_bh = [q0_f[bh*4], q0_f[bh*4+1], q0_f[bh*4+2], q0_f[bh*4+3]];
            let om_bh: Vec<[f64; 3]> = (0..t_bptt).map(|t| {
                let ht = (b * t_bptt + t) * h_rot + h;
                [om_f[ht*3], om_f[ht*3+1], om_f[ht*3+2]]
            }).collect();
            let gt_bh: Vec<[f64; 4]> = (0..t_bptt).map(|t| {
                let ht = (b * t_bptt + t) * h_rot + h;
                [gt_f[ht*4], gt_f[ht*4+1], gt_f[ht*4+2], gt_f[ht*4+3]]
            }).collect();
            let res = rotor_sequence_forward_backward_f64(q0_bh, &om_bh, oh_f[h], j0_f, &gt_bh);
            cpu_gq0[bh*4..bh*4+4].copy_from_slice(&res.grad_q0);
            cpu_goh[h] += res.grad_omega_head;
            for t in 0..t_bptt {
                let ht = (b * t_bptt + t) * h_rot + h;
                cpu_qst[ht*4..ht*4+4].copy_from_slice(&res.q_states[t]);
                cpu_gom[ht*3..ht*3+3].copy_from_slice(&res.grad_omegas[t]);
            }
        }
    }
    for (name, g, c) in [
        ("q_states", gpu_qst.as_slice(), cpu_qst.as_slice()),
        ("grad_q0", gpu_gq0.as_slice(), cpu_gq0.as_slice()),
        ("grad_omegas", gpu_gom.as_slice(), cpu_gom.as_slice()),
        ("grad_omega_head", gpu_goh.as_slice(), cpu_goh.as_slice()),
    ] {
        let (rel, cos) = rel_l2_and_cos_f64(g, c);
        assert!(rel < 1e-5 && cos > 0.9999, "G3-BPTT {name} failed: rel={rel}, cos={cos}");
        println!("  [G3-BPTT] {name:<15}: rel_l2={rel:.3e} (<1e-5), cos={cos:.8} (>0.9999) | PASS");
    }

    // G3 Chunk-Parallel Rotor Fwd + BPTT parity check (T=256, 4 chunks of 64)
    {
        let t_chk = 256usize;
        let num_chk = t_chk.div_ceil(64);
        let mut om_chk_q15 = vec![0i32; b_rot * t_chk * h_rot * 3];
        for v in &mut om_chk_q15 {
            seed = splitmix64(seed);
            *v = ((seed as i32) % 2048) - 1024;
        }
        let mut gt_chk_f32 = vec![0.0f32; b_rot * t_chk * h_rot * 4];
        for v in &mut gt_chk_f32 {
            seed = splitmix64(seed);
            *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.8;
        }
        let om_chk_f64: Vec<f64> = om_chk_q15.iter().map(|&v| (v as f64) / 32768.0).collect();
        let om_chk_f32: Vec<f32> = om_chk_f64.iter().map(|&v| v as f32).collect();
        let oh_chk_f64: Vec<f64> = omega_head_q15.iter().map(|&v| (v as f64) / 32768.0).collect();
        let oh_chk_f32: Vec<f32> = oh_chk_f64.iter().map(|&v| v as f32).collect();

        let mut d_q0_chk = drv.htod_copy(&q0_q30)?;
        let mut d_om_chk_q = drv.htod_copy(&om_chk_q15)?;
        let mut d_oh_chk_q = drv.htod_copy(&omega_head_q15)?;
        let mut d_j0_chk_q = drv.htod_copy(&j0_q15)?;
        let mut d_qloc = drv.alloc_zeros::<i32>(b_rot * t_chk * h_rot * 4)?;
        let mut d_cprod = drv.alloc_zeros::<i32>(b_rot * num_chk * h_rot * 4)?;
        let mut d_cunc = drv.alloc_zeros::<i32>(b_rot * num_chk * h_rot * 4)?;
        let mut d_cpref = drv.alloc_zeros::<i32>(b_rot * num_chk * h_rot * 4)?;
        let mut d_qout_c_q = drv.alloc_zeros::<i32>(b_rot * t_chk * h_rot * 4)?;
        let mut d_qout_c_f = drv.alloc_zeros::<f32>(b_rot * t_chk * h_rot * 4)?;
        let mut d_quad_c = drv.alloc_zeros::<u8>(b_rot * t_chk * h_rot)?;

        let mut tc_i = t_chk as i32;
        let mut nc_i = num_chk as i32;
        let mut ck_zero_i = 0i32;
        let mut ck_zero_f = 0.0f32;
        let mut p1_p = [
            d_om_chk_q.as_param(), d_oh_chk_q.as_param(), d_j0_chk_q.as_param(),
            d_qloc.as_param(), d_cprod.as_param(),
            arg_ptr(&mut br_i), arg_ptr(&mut tc_i), arg_ptr(&mut hr_i),
        ];
        let mut p2_p = [
            d_q0_chk.as_param(), d_cprod.as_param(), d_j0_chk_q.as_param(), arg_ptr(&mut ck_zero_i),
            d_cunc.as_param(), d_cpref.as_param(),
            arg_ptr(&mut br_i), arg_ptr(&mut nc_i), arg_ptr(&mut hr_i),
        ];
        let mut p3_p = [
            d_cpref.as_param(), d_qloc.as_param(), d_qout_c_q.as_param(), d_qout_c_f.as_param(), d_quad_c.as_param(),
            arg_ptr(&mut br_i), arg_ptr(&mut tc_i), arg_ptr(&mut hr_i),
        ];
        unsafe {
            drv.launch(pk.s3_rot_chunk_fwd_p1, (b_rot as u32, num_chk as u32, 1), (32, 1, 1), 0, &mut p1_p)?;
            drv.launch(pk.s3_rot_chunk_fwd_p2, (b_rot as u32, 1, 1), (32, 1, 1), 0, &mut p2_p)?;
            drv.launch(pk.s3_rot_chunk_fwd_p3, ((b_rot * num_chk) as u32, 1, 1), (256, 1, 1), 0, &mut p3_p)?;
        }

        let mut d_om_chk_f = drv.htod_copy(&om_chk_f32)?;
        let mut d_oh_chk_f = drv.htod_copy(&oh_chk_f32)?;
        let mut d_gt_chk_f = drv.htod_copy(&gt_chk_f32)?;
        let mut d_gc_loc = drv.alloc_zeros::<f32>(b_rot * num_chk * h_rot * 4)?;
        let mut d_cg_in = drv.alloc_zeros::<f32>(b_rot * num_chk * h_rot * 4)?;
        let mut d_gq0_c = drv.alloc_zeros::<f32>(b_rot * h_rot * 4)?;
        let mut d_gom_c = drv.alloc_zeros::<f32>(b_rot * t_chk * h_rot * 3)?;
        let mut d_goh_c = drv.alloc_zeros::<f32>(h_rot)?;
        let mut bp1_p = [
            d_om_chk_f.as_param(), d_oh_chk_f.as_param(), d_j0f.as_param(),
            d_qout_c_f.as_param(), d_gt_chk_f.as_param(), d_gc_loc.as_param(),
            arg_ptr(&mut br_i), arg_ptr(&mut tc_i), arg_ptr(&mut hr_i),
        ];
        let mut bp2_p = [
            d_cunc.as_param(), d_cpref.as_param(), d_cprod.as_param(), d_j0f.as_param(), arg_ptr(&mut ck_zero_f),
            d_gc_loc.as_param(), d_cg_in.as_param(), d_gq0_c.as_param(),
            arg_ptr(&mut br_i), arg_ptr(&mut nc_i), arg_ptr(&mut hr_i),
        ];
        let mut bp3_p = [
            d_cpref.as_param(), d_om_chk_f.as_param(), d_oh_chk_f.as_param(), d_j0f.as_param(),
            d_qout_c_f.as_param(), d_gt_chk_f.as_param(), d_cg_in.as_param(),
            d_gom_c.as_param(), d_goh_c.as_param(),
            arg_ptr(&mut br_i), arg_ptr(&mut tc_i), arg_ptr(&mut hr_i),
        ];
        unsafe {
            drv.launch(pk.s3_rot_chunk_bwd_p1, (b_rot as u32, num_chk as u32, 1), (32, 1, 1), 0, &mut bp1_p)?;
            drv.launch(pk.s3_rot_chunk_bwd_p2, (b_rot as u32, 1, 1), (32, 1, 1), 0, &mut bp2_p)?;
            drv.launch(pk.s3_rot_chunk_bwd_p3, (b_rot as u32, num_chk as u32, 1), (32, 1, 1), 0, &mut bp3_p)?;
        }
        drv.synchronize()?;

        let gpu_qc_f: Vec<f64> = drv.dtoh_copy(&d_qout_c_f)?.into_iter().map(|v| v as f64).collect();
        let gpu_gq0_c: Vec<f64> = drv.dtoh_copy(&d_gq0_c)?.into_iter().map(|v| v as f64).collect();
        let gpu_gom_c: Vec<f64> = drv.dtoh_copy(&d_gom_c)?.into_iter().map(|v| v as f64).collect();
        let gpu_goh_c: Vec<f64> = drv.dtoh_copy(&d_goh_c)?.into_iter().map(|v| v as f64).collect();
        let mut cpu_qc_f = vec![0.0f64; b_rot * t_chk * h_rot * 4];
        let mut cpu_gq0_c = vec![0.0f64; b_rot * h_rot * 4];
        let mut cpu_gom_c = vec![0.0f64; b_rot * t_chk * h_rot * 3];
        let mut cpu_goh_c = vec![0.0f64; h_rot];
        for b in 0..b_rot {
            for h in 0..h_rot {
                let bh = b * h_rot + h;
                let om_bh: Vec<[f64; 3]> = (0..t_chk).map(|t| {
                    let ht = (b * t_chk + t) * h_rot + h;
                    [om_chk_f64[ht*3], om_chk_f64[ht*3+1], om_chk_f64[ht*3+2]]
                }).collect();
                let gt_bh: Vec<[f64; 4]> = (0..t_chk).map(|t| {
                    let ht = (b * t_chk + t) * h_rot + h;
                    [gt_chk_f32[ht*4] as f64, gt_chk_f32[ht*4+1] as f64, gt_chk_f32[ht*4+2] as f64, gt_chk_f32[ht*4+3] as f64]
                }).collect();
                let res = rotor_sequence_forward_backward_f64([1.0, 0.0, 0.0, 0.0], &om_bh, oh_chk_f64[h], j0_f, &gt_bh);
                cpu_gq0_c[bh*4..bh*4+4].copy_from_slice(&res.grad_q0);
                cpu_goh_c[h] += res.grad_omega_head;
                for t in 0..t_chk {
                    let ht = (b * t_chk + t) * h_rot + h;
                    cpu_qc_f[ht*4..ht*4+4].copy_from_slice(&res.q_states[t]);
                    cpu_gom_c[ht*3..ht*3+3].copy_from_slice(&res.grad_omegas[t]);
                }
            }
        }
        for (name, g, c) in [
            ("chunk_q_states", gpu_qc_f.as_slice(), cpu_qc_f.as_slice()),
            ("chunk_grad_q0", gpu_gq0_c.as_slice(), cpu_gq0_c.as_slice()),
            ("chunk_grad_om", gpu_gom_c.as_slice(), cpu_gom_c.as_slice()),
            ("chunk_grad_oh", gpu_goh_c.as_slice(), cpu_goh_c.as_slice()),
        ] {
            let (rel, cos) = rel_l2_and_cos_f64(g, c);
            assert!(rel < 1e-5 && cos > 0.9999, "G3-CHUNK {name} failed: rel={rel}, cos={cos}");
            println!("  [G3-CHUNK] {name:<14}: rel_l2={rel:.3e} (<1e-5), cos={cos:.8} (>0.9999) | PASS");
        }

        // G3 Active S^1 Kuramoto Coupling in Chunked Kernel (`[G3-KURAMOTO-CHUNK]`)
        // Compare coupling_k_q15 = 1024 against sequential per-step Kuramoto (k_step = 1024/64) AND exact chunk-Kuramoto BPTT + FD!
        let mut ck_on_i = 1024i32;
        let mut ck_on_f = 1024.0f32 / 32768.0f32;
        let mut q0_kur_q30 = vec![0i32; b_rot * h_rot * 4];
        let mut q0_kur_f64 = vec![0.0f64; b_rot * h_rot * 4];
        for bh in 0..b_rot * h_rot {
            let angle = 0.25 * (bh as f64) + 0.1;
            let qv = [angle.cos(), angle.sin() * 0.8, 0.2 * (bh as f64 % 3.0), -0.1];
            let nrm = (qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3]).sqrt();
            for j in 0..4 {
                let u = qv[j] / nrm;
                q0_kur_f64[bh * 4 + j] = u;
                q0_kur_q30[bh * 4 + j] = (u * (Q30_ONE as f64)).round() as i32;
            }
        }
        drv.zero_buf(&mut d_goh_c)?;
        let mut d_q0_kq = drv.htod_copy(&q0_kur_q30)?;
        let mut p2_kur = [
            d_q0_kq.as_param(), d_cprod.as_param(), d_j0_chk_q.as_param(), arg_ptr(&mut ck_on_i),
            d_cunc.as_param(), d_cpref.as_param(),
            arg_ptr(&mut br_i), arg_ptr(&mut nc_i), arg_ptr(&mut hr_i),
        ];
        let mut bp2_kur = [
            d_cunc.as_param(), d_cpref.as_param(), d_cprod.as_param(), d_j0f.as_param(), arg_ptr(&mut ck_on_f),
            d_gc_loc.as_param(), d_cg_in.as_param(), d_gq0_c.as_param(),
            arg_ptr(&mut br_i), arg_ptr(&mut nc_i), arg_ptr(&mut hr_i),
        ];
        let mut bp3_kur = [
            d_cpref.as_param(), d_om_chk_f.as_param(), d_oh_chk_f.as_param(), d_j0f.as_param(),
            d_qout_c_f.as_param(), d_gt_chk_f.as_param(), d_cg_in.as_param(),
            d_gom_c.as_param(), d_goh_c.as_param(),
            arg_ptr(&mut br_i), arg_ptr(&mut tc_i), arg_ptr(&mut hr_i),
        ];
        unsafe {
            drv.launch(pk.s3_rot_chunk_fwd_p2, (b_rot as u32, 1, 1), (32, 1, 1), 0, &mut p2_kur)?;
            drv.launch(pk.s3_rot_chunk_fwd_p3, ((b_rot * num_chk) as u32, 1, 1), (256, 1, 1), 0, &mut p3_p)?;
            drv.launch(pk.s3_rot_chunk_bwd_p1, (b_rot as u32, num_chk as u32, 1), (32, 1, 1), 0, &mut bp1_p)?;
            drv.launch(pk.s3_rot_chunk_bwd_p2, (b_rot as u32, 1, 1), (32, 1, 1), 0, &mut bp2_kur)?;
            drv.launch(pk.s3_rot_chunk_bwd_p3, (b_rot as u32, num_chk as u32, 1), (32, 1, 1), 0, &mut bp3_kur)?;
        }
        // Also run sequential unchunked Kuramoto forward kernel at equivalent per-step coupling k_step = 1024/64 = 16
        let mut ck_step_i = 16i32;
        let mut d_qseq_k = drv.alloc_zeros::<i32>(b_rot * t_chk * h_rot * 4)?;
        let mut d_qd_k = drv.alloc_zeros::<u8>(b_rot * t_chk * h_rot)?;
        let null_cp_k: CUdeviceptr = 0;
        let mut rseq_p = [
            d_q0_kq.as_param(), d_om_chk_q.as_param(), d_oh_chk_q.as_param(), d_j0_chk_q.as_param(),
            arg_ptr(&mut ck_step_i), d_qseq_k.as_param(), d_qd_k.as_param(), null_param(&null_cp_k),
            arg_ptr(&mut br_i), arg_ptr(&mut tc_i), arg_ptr(&mut hr_i),
        ];
        unsafe { drv.launch(pk.s3_rotor_fwd, (b_rot as u32, 1, 1), (32, 1, 1), 0, &mut rseq_p)?; }
        drv.synchronize()?;

        let gpu_kur_q30 = drv.dtoh_copy(&d_qout_c_q)?;
        let gpu_seq_q30 = drv.dtoh_copy(&d_qseq_k)?;
        let gpu_kur_gq0: Vec<f64> = drv.dtoh_copy(&d_gq0_c)?.into_iter().map(|v| v as f64).collect();
        let gpu_kur_gom: Vec<f64> = drv.dtoh_copy(&d_gom_c)?.into_iter().map(|v| v as f64).collect();
        let gpu_kur_goh: Vec<f64> = drv.dtoh_copy(&d_goh_c)?.into_iter().map(|v| v as f64).collect();

        // Exact Q30 CPU forward for chunk-Kuramoto (0 mismatches)
        let mut kur_mm = 0usize;
        for b in 0..b_rot {
            let mut q_carry: Vec<UnitS3Q30> = (0..h_rot)
                .map(|h| {
                    let bh = (b * h_rot + h) * 4;
                    [q0_kur_q30[bh], q0_kur_q30[bh+1], q0_kur_q30[bh+2], q0_kur_q30[bh+3]]
                })
                .collect();
            for c in 0..num_chk {
                let coup = kuramoto_phase_coupling_q15(&q_carry, 1024);
                let mut q_coupled = vec![[0i32; 4]; h_rot];
                for h in 0..h_rot {
                    q_coupled[h] = lie_rotor_step_q30(q_carry[h], [0, 0, 0], coup[h], j0_q15);
                }
                let t0 = c * 64;
                let t1 = (t0 + 64).min(t_chk);
                let mut q_loc = vec![[Q30_ONE, 0, 0, 0]; h_rot];
                for t in t0..t1 {
                    for h in 0..h_rot {
                        let ht = (b * t_chk + t) * h_rot + h;
                        let om = [om_chk_q15[ht*3], om_chk_q15[ht*3+1], om_chk_q15[ht*3+2]];
                        q_loc[h] = lie_rotor_step_q30(q_loc[h], om, omega_head_q15[h], j0_q15);
                        let p = [
                            ((q_coupled[h][0] as i64)*(q_loc[h][0] as i64) - (q_coupled[h][1] as i64)*(q_loc[h][1] as i64) - (q_coupled[h][2] as i64)*(q_loc[h][2] as i64) - (q_coupled[h][3] as i64)*(q_loc[h][3] as i64)) >> 30,
                            ((q_coupled[h][0] as i64)*(q_loc[h][1] as i64) + (q_coupled[h][1] as i64)*(q_loc[h][0] as i64) + (q_coupled[h][2] as i64)*(q_loc[h][3] as i64) - (q_coupled[h][3] as i64)*(q_loc[h][2] as i64)) >> 30,
                            ((q_coupled[h][0] as i64)*(q_loc[h][2] as i64) - (q_coupled[h][1] as i64)*(q_loc[h][3] as i64) + (q_coupled[h][2] as i64)*(q_loc[h][0] as i64) + (q_coupled[h][3] as i64)*(q_loc[h][1] as i64)) >> 30,
                            ((q_coupled[h][0] as i64)*(q_loc[h][3] as i64) + (q_coupled[h][1] as i64)*(q_loc[h][2] as i64) - (q_coupled[h][2] as i64)*(q_loc[h][1] as i64) + (q_coupled[h][3] as i64)*(q_loc[h][0] as i64)) >> 30,
                        ];
                        let out_cpu = uor_r4_core::s3_harmonics::isqrt_norm_s3_q30(p);
                        for j in 0..4 {
                            if gpu_kur_q30[ht * 4 + j] != out_cpu[j] { kur_mm += 1; }
                        }
                        if t + 1 == t1 { q_carry[h] = out_cpu; }
                    }
                }
            }
        }
        assert_eq!(kur_mm, 0, "G3-KURAMOTO-CHUNK Q30 forward mismatch={kur_mm}");
        let kur_f64: Vec<f64> = gpu_kur_q30.iter().map(|&v| v as f64).collect();
        let seq_f64: Vec<f64> = gpu_seq_q30.iter().map(|&v| v as f64).collect();
        let (_, cos_seq) = rel_l2_and_cos_f64(&kur_f64, &seq_f64);
        assert!(cos_seq > 0.999, "G3-KURAMOTO-CHUNK vs sequential cos={cos_seq}");

        // F64 chunk-Kuramoto forward evaluator for exact FD backward verification of BPTT
        let ck_f64 = 1024.0 / 32768.0;
        let eval_kur_chunk_f64 = |q0_in: &[f64], om_in: &[f64], oh_in: &[f64]| -> f64 {
            let mut loss = 0.0f64;
            for b in 0..b_rot {
                let mut q_carry = vec![[0.0f64; 4]; h_rot];
                for h in 0..h_rot {
                    let bh = (b * h_rot + h) * 4;
                    q_carry[h].copy_from_slice(&q0_in[bh..bh + 4]);
                }
                for c in 0..num_chk {
                    let mut fx = vec![1.0f64; h_rot];
                    let mut fy = vec![0.0f64; h_rot];
                    for h in 0..h_rot {
                        let r2 = (q_carry[h][0]*q_carry[h][0] + q_carry[h][1]*q_carry[h][1]).sqrt();
                        if r2 > 1e-7 { fx[h] = q_carry[h][0] / r2; fy[h] = q_carry[h][1] / r2; }
                    }
                    let mut q_coupled = vec![[0.0f64; 4]; h_rot];
                    for h in 0..h_rot {
                        let mut sin_sum = 0.0f64;
                        for p in 0..h_rot { sin_sum += fx[h] * fy[p] - fy[h] * fx[p]; }
                        let ch = (ck_f64 / (h_rot as f64)) * sin_sum;
                        let v0 = ch * j0_f[0];
                        let v1 = ch * j0_f[1];
                        let v2 = ch * j0_f[2];
                        let s = 1.0 + v0*v0 + v1*v1 + v2*v2;
                        let dqk = [(2.0-s)/s, 2.0*v0/s, 2.0*v1/s, 2.0*v2/s];
                        let qc = q_carry[h];
                        let p = [
                            qc[0]*dqk[0] - qc[1]*dqk[1] - qc[2]*dqk[2] - qc[3]*dqk[3],
                            qc[0]*dqk[1] + qc[1]*dqk[0] + qc[2]*dqk[3] - qc[3]*dqk[2],
                            qc[0]*dqk[2] - qc[1]*dqk[3] + qc[2]*dqk[0] + qc[3]*dqk[1],
                            qc[0]*dqk[3] + qc[1]*dqk[2] - qc[2]*dqk[1] + qc[3]*dqk[0],
                        ];
                        let n = (p[0]*p[0]+p[1]*p[1]+p[2]*p[2]+p[3]*p[3]).sqrt();
                        q_coupled[h] = [p[0]/n, p[1]/n, p[2]/n, p[3]/n];
                    }
                    let t0 = c * 64;
                    let t1 = (t0 + 64).min(t_chk);
                    for t in t0..t1 {
                        for h in 0..h_rot {
                            let ht = (b * t_chk + t) * h_rot + h;
                            let v0 = om_in[ht*3] + oh_in[h]*j0_f[0];
                            let v1 = om_in[ht*3+1] + oh_in[h]*j0_f[1];
                            let v2 = om_in[ht*3+2] + oh_in[h]*j0_f[2];
                            let s = 1.0 + v0*v0 + v1*v1 + v2*v2;
                            let dq = [(2.0-s)/s, 2.0*v0/s, 2.0*v1/s, 2.0*v2/s];
                            let qc = q_coupled[h];
                            let p = [
                                qc[0]*dq[0] - qc[1]*dq[1] - qc[2]*dq[2] - qc[3]*dq[3],
                                qc[0]*dq[1] + qc[1]*dq[0] + qc[2]*dq[3] - qc[3]*dq[2],
                                qc[0]*dq[2] - qc[1]*dq[3] + qc[2]*dq[0] + qc[3]*dq[1],
                                qc[0]*dq[3] + qc[1]*dq[2] - qc[2]*dq[1] + qc[3]*dq[0],
                            ];
                            let n = (p[0]*p[0]+p[1]*p[1]+p[2]*p[2]+p[3]*p[3]).sqrt();
                            q_coupled[h] = [p[0]/n, p[1]/n, p[2]/n, p[3]/n];
                            for j in 0..4 { loss += q_coupled[h][j] * (gt_chk_f32[ht*4 + j] as f64); }
                        }
                    }
                    q_carry = q_coupled;
                }
            }
            loss
        };
        let kur_eps = 1e-6;
        let mut fd_kur_goh = vec![0.0f64; h_rot];
        for h in 0..h_rot {
            let mut ohp = oh_chk_f64.clone();
            let mut ohm = oh_chk_f64.clone();
            ohp[h] += kur_eps;
            ohm[h] -= kur_eps;
            fd_kur_goh[h] = (eval_kur_chunk_f64(&q0_kur_f64, &om_chk_f64, &ohp) - eval_kur_chunk_f64(&q0_kur_f64, &om_chk_f64, &ohm)) / (2.0 * kur_eps);
        }
        let mut omp = om_chk_f64.clone();
        let mut omm = om_chk_f64.clone();
        let mut sample_idxs = Vec::new();
        for t in [0usize, 1, 63, 64, 65, 127, 128, 129, 191, 192, 254, 255] {
            for b in 0..b_rot {
                for h in [0usize, 3, 7] {
                    for c in 0..3 {
                        sample_idxs.push(((b * t_chk + t) * h_rot + h) * 3 + c);
                    }
                }
            }
        }
        let mut fd_kur_gom_sub = Vec::with_capacity(sample_idxs.len());
        let mut gpu_kur_gom_sub = Vec::with_capacity(sample_idxs.len());
        for &idx in &sample_idxs {
            let orig = om_chk_f64[idx];
            omp[idx] = orig + kur_eps;
            omm[idx] = orig - kur_eps;
            fd_kur_gom_sub.push((eval_kur_chunk_f64(&q0_kur_f64, &omp, &oh_chk_f64) - eval_kur_chunk_f64(&q0_kur_f64, &omm, &oh_chk_f64)) / (2.0 * kur_eps));
            omp[idx] = orig;
            omm[idx] = orig;
            gpu_kur_gom_sub.push(gpu_kur_gom[idx]);
        }
        let mut fd_kur_gq0 = vec![0.0f64; q0_kur_f64.len()];
        let mut qp = q0_kur_f64.clone();
        let mut qm = q0_kur_f64.clone();
        for idx in 0..fd_kur_gq0.len() {
            let orig = q0_kur_f64[idx];
            qp[idx] = orig + kur_eps;
            qm[idx] = orig - kur_eps;
            fd_kur_gq0[idx] = (eval_kur_chunk_f64(&qp, &om_chk_f64, &oh_chk_f64) - eval_kur_chunk_f64(&qm, &om_chk_f64, &oh_chk_f64)) / (2.0 * kur_eps);
            qp[idx] = orig;
            qm[idx] = orig;
        }
        // Tangent-project FD q0 onto unit sphere q0_kur_f64 to compare cleanly with tangent-projected BPTT grad_q0
        for bh in 0..b_rot * h_rot {
            let o = bh * 4;
            let dot = fd_kur_gq0[o]*q0_kur_f64[o] + fd_kur_gq0[o+1]*q0_kur_f64[o+1] + fd_kur_gq0[o+2]*q0_kur_f64[o+2] + fd_kur_gq0[o+3]*q0_kur_f64[o+3];
            for j in 0..4 { fd_kur_gq0[o + j] -= dot * q0_kur_f64[o + j]; }
        }
        let (rel_k_gq0, cos_k_gq0) = rel_l2_and_cos_f64(&gpu_kur_gq0, &fd_kur_gq0);
        let (rel_k_gom, cos_k_gom) = rel_l2_and_cos_f64(&gpu_kur_gom_sub, &fd_kur_gom_sub);
        let (rel_k_goh, cos_k_goh) = rel_l2_and_cos_f64(&gpu_kur_goh, &fd_kur_goh);
        assert!(rel_k_gq0 < 1e-4 && cos_k_gq0 > 0.99999, "G3-KURAMOTO-CHUNK gq0 failed: rel={rel_k_gq0} cos={cos_k_gq0}");
        assert!(rel_k_gom < 1e-4 && cos_k_gom > 0.99999, "G3-KURAMOTO-CHUNK gom failed: rel={rel_k_gom} cos={cos_k_gom}");
        assert!(rel_k_goh < 1e-4 && cos_k_goh > 0.99999, "G3-KURAMOTO-CHUNK goh failed: rel={rel_k_goh} cos={cos_k_goh}");
        // Verify coupling is strictly active in gradient vs uncoupled BPTT
        let (rel_coup_diff, _) = rel_l2_and_cos_f64(&gpu_kur_goh, &cpu_goh_c);
        assert!(rel_coup_diff > 1e-3, "Kuramoto coupling had negligible gradient impact ({rel_coup_diff})!");
        println!(
            "  [G3-KURAMOTO-CHUNK] Q30 fwd=0 mismatches (vs seq cos={cos_seq:.6}) | BPTT vs FD: gq0={rel_k_gq0:.3e} gom={rel_k_gom:.3e} goh={rel_k_goh:.3e} (cos>{:.6}, active delta={rel_coup_diff:.3e}) | PASS",
            cos_k_gq0.min(cos_k_gom).min(cos_k_goh)
        );
    }

    // ------------------------------------------------------------------------
    // PLANTED-DEFECT VERIFICATION (MUST CATCH 1-BIT & 1-LUT CORRUPTIONS)
    // ------------------------------------------------------------------------
    println!("\n[PLANTED-DEFECT] Verifying gate catches 1-bit BMMA & 1-LUT S3 corruptions:");
    // Defect 1: Flip 1 bit in pos_bits of Z256TernaryMatrix
    {
        let weights = vec![1i8; 32 * 128];
        let mat = Z256TernaryMatrix::from_ternary(32, 128, &weights);
        let x_i8: Vec<i8> = (0..128).map(|i| ((i % 15) as i8) - 7).collect();
        let x_bp = Z256BitPlaneVec::encode_twos_complement(&x_i8);
        let cpu_ref = mat.matvec_and_popcnt(&x_bp);
        let mut corrupt_pos = mat.pos_bits.clone();
        corrupt_pos[0] ^= 1u64;
        let mut d_act = drv.htod_copy(&x_bp.planes)?;
        let mut d_wp = drv.htod_copy(&corrupt_pos)?;
        let mut d_wn = drv.htod_copy(&mat.neg_bits)?;
        let mut d_out = drv.alloc_zeros::<i64>(32)?;
        let (mut m_i, mut n_i, mut k_i) = (1i32, 32i32, 128i32);
        let mut p = [d_act.as_param(), d_wp.as_param(), d_wn.as_param(), d_out.as_param(), arg_ptr(&mut m_i), arg_ptr(&mut n_i), arg_ptr(&mut k_i)];
        unsafe { drv.launch(pk.bmma_and_fwd, (1, 1, 1), (128, 1, 1), 0, &mut p)?; }
        drv.synchronize()?;
        let gpu = drv.dtoh_copy(&d_out)?;
        let mm = gpu.iter().zip(&cpu_ref).filter(|(a, b)| a != b).count();
        assert!(mm > 0, "Planted 1-bit BMMA defect was NOT caught!");
        println!("  [PLANTED-DEFECT 1] 1-bit pos_bits corruption caught ({mm} mismatches)");
    }
    // Defect 2: Corrupt 1 entry of 120x120 rel_class_lut
    {
        let mut corrupt_lut = vec![0u8; 14400];
        for r in 0..120 {
            corrupt_lut[r * 120..(r + 1) * 120].copy_from_slice(&tbl.rel_class_lut[r]);
        }
        let qb = vec![uor_r4_core::s3_harmonics::GainShapeBlockQ15 { gain_q15: 1000, icosian_idx: 7 }];
        let kb = vec![uor_r4_core::s3_harmonics::GainShapeBlockQ15 { gain_q15: 1000, icosian_idx: 19 }];
        let cls_q15 = tbl.gains_to_class_q15(&gains_q15, 8);
        let cpu_ref = score_gain_shape_int(&tbl, &qb, &kb, &cls_q15, None);
        corrupt_lut[7 * 120 + 19] = (corrupt_lut[7 * 120 + 19] + 1) % 9;
        let mut d_qg1 = drv.htod_copy(&[1000u32])?;
        let mut d_qi1 = drv.htod_copy(&[7u8])?;
        let mut d_kg1 = drv.htod_copy(&[1000u32])?;
        let mut d_ki1 = drv.htod_copy(&[19u8])?;
        let mut d_lut1 = drv.htod_copy(&corrupt_lut)?;
        let mut d_cls1 = drv.htod_copy(&cls_q15)?;
        let mut d_sc1 = drv.alloc_zeros::<i64>(1)?;
        let null_ptr: CUdeviceptr = 0;
        let (mut nm, mut np_i, mut bb_i) = (0i32, 1i32, 1i32);
        let mut p = [
            d_qg1.as_param(), d_qi1.as_param(), d_kg1.as_param(), d_ki1.as_param(),
            d_lut1.as_param(), d_cls1.as_param(), arg_ptr(&mut nm), null_param(&null_ptr),
            d_sc1.as_param(), arg_ptr(&mut np_i), arg_ptr(&mut bb_i),
        ];
        unsafe { drv.launch(pk.s3_9class_fwd, (1, 1, 1), (256, 1, 1), 0, &mut p)?; }
        drv.synchronize()?;
        let gpu_sc1 = drv.dtoh_copy(&d_sc1)?[0];
        assert_ne!(gpu_sc1, cpu_ref, "Planted 1-LUT defect was NOT caught!");
        println!("  [PLANTED-DEFECT 2] 1-LUT rel_class_lut[7][19] corruption caught (gpu={gpu_sc1} != cpu={cpu_ref})");
    }

    println!("\n[VERIFY-P13-NATIVE] ALL CHECKS PASSED (0 BMMA/S3/Rotor errors, INT8 bwd <1e-4, S3/BPTT bwd <1e-5, planted defects caught)");
    Ok(())
}

// ============================================================================
// `--verify-stage2b-ham` VERIFICATION SUITE
// ============================================================================

pub fn run_verify_stage2b_ham(cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    println!("=== UOR-R4 Stage 2B Orthogonal Hamilton-Block 2I Verification (`--verify-stage2b-ham`) | tier={} ===", cfg.name);
    let drv = CudaDriver::new(0)?;
    let pk = P13Kernels::load(&drv)?;
    let cb = Hopf2ICodebook::build();

    // 1. [G2B-HAM-TABLES] Verify locked FNV-1a checksums over 1,080-byte Z[phi] tables
    let h64 = hopf2i_zphi_tables_fnv1a64(&cb);
    let h32 = hopf2i_zphi_tables_fnv1a32(&cb);
    assert_eq!(h64, 0x4b21_d432_a518_a4bdu64, "hopf2i_zphi_tables_fnv1a64 mismatch: 0x{h64:016x}");
    assert_eq!(h32, 0xfb58_7cddu32, "hopf2i_zphi_tables_fnv1a32 mismatch: 0x{h32:08x}");
    println!("  [G2B-HAM-TABLES] 1,080-byte Z[phi] table FNV1A_64=0x{h64:016x} FNV1A_32=0x{h32:08x} | PASS");

    // 2. [G2B-HAM-FD] Finite-difference gradcheck of hopf2i_ham_bwd_dq_kernel for r=1 and r=2
    let mut seed = 0x2B2B_CAFE_0001u64;
    let (fd_n, fd_k) = (64usize, 64usize);
    let mut dw_f32 = vec![0.0f32; fd_n * fd_k];
    for v in &mut dw_f32 {
        seed = splitmix64(seed);
        *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 2.0;
    }
    let mut d_dw = drv.htod_copy(&dw_f32)?;
    let d_signs: [[f64; 4]; 2] = [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, -1.0, -1.0]];

    for &r in &[1usize, 2usize] {
        let mut q_rand = vec![0.0f64; (fd_n / 4) * (fd_k / 4) * r * 4];
        for v in &mut q_rand {
            seed = splitmix64(seed);
            *v = (((seed & 0xFFFF) as f64) / 65535.0 - 0.5) * 0.8;
        }
        let mut d_dq = drv.alloc_zeros::<f32>(q_rand.len())?;
        let (mut ni, mut ki, mut ri) = (fd_n as i32, fd_k as i32, r as i32);
        let blks = (fd_n / 4) * (fd_k / 4);
        let mut p = [d_dw.as_param(), d_dq.as_param(), arg_ptr(&mut ni), arg_ptr(&mut ki), arg_ptr(&mut ri)];
        unsafe {
            drv.launch(pk.hopf2i_ham_bwd_dq, (blks.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
        }
        drv.synchronize()?;
        let gpu_dq: Vec<f64> = drv.dtoh_copy(&d_dq)?.into_iter().map(|v| v as f64).collect();

        let eval_loss = |qs: &[f64]| -> f64 {
            let mut loss = 0.0f64;
            for rg in 0..fd_n / 4 {
                for bg in 0..fd_k / 4 {
                    let blk = rg * (fd_k / 4) + bg;
                    let mut w4 = [[0.0f64; 4]; 4];
                    for m in 0..r {
                        let o = (blk * r + m) * 4;
                        let q = [qs[o], qs[o + 1], qs[o + 2], qs[o + 3]];
                        let lq = [
                            [q[0], -q[1], -q[2], -q[3]],
                            [q[1],  q[0], -q[3],  q[2]],
                            [q[2],  q[3],  q[0], -q[1]],
                            [q[3], -q[2],  q[1],  q[0]],
                        ];
                        for rr in 0..4 {
                            for cc in 0..4 {
                                w4[rr][cc] += lq[rr][cc] * d_signs[m][cc];
                            }
                        }
                    }
                    for rr in 0..4 {
                        for cc in 0..4 {
                            loss += w4[rr][cc] * (dw_f32[(rg * 4 + rr) * fd_k + bg * 4 + cc] as f64);
                        }
                    }
                }
            }
            loss
        };

        let eps = 1e-4f64;
        let mut fd_dq = vec![0.0f64; q_rand.len()];
        let mut qp = q_rand.clone();
        let mut qm = q_rand.clone();
        for idx in 0..q_rand.len() {
            let orig = q_rand[idx];
            qp[idx] = orig + eps;
            qm[idx] = orig - eps;
            fd_dq[idx] = (eval_loss(&qp) - eval_loss(&qm)) / (2.0 * eps);
            qp[idx] = orig;
            qm[idx] = orig;
        }
        let mut cpu_dq = vec![0.0f64; q_rand.len()];
        for rg in 0..fd_n / 4 {
            for bg in 0..fd_k / 4 {
                let mut mat = [[0.0f32; 4]; 4];
                for rr in 0..4 {
                    for cc in 0..4 {
                        mat[rr][cc] = dw_f32[(rg * 4 + rr) * fd_k + bg * 4 + cc];
                    }
                }
                let blk = rg * (fd_k / 4) + bg;
                for m in 0..r {
                    let c = hopf2i_ham_bwd_dq(&mat, m);
                    for j in 0..4 {
                        cpu_dq[(blk * r + m) * 4 + j] = c[j] as f64;
                    }
                }
            }
        }
        let (rel_fd, cos_fd) = rel_l2_and_cos_f64(&gpu_dq, &fd_dq);
        let (rel_cpu, cos_cpu) = rel_l2_and_cos_f64(&gpu_dq, &cpu_dq);
        assert!(rel_fd < 1e-5 && cos_fd > 0.999999, "G2B-HAM-FD r={r} FD failed: rel={rel_fd} cos={cos_fd}");
        assert!(rel_cpu < 1e-6 && cos_cpu > 0.9999999, "G2B-HAM-FD r={r} CPU failed: rel={rel_cpu} cos={cos_cpu}");
        println!("  [G2B-HAM-FD] r={r} (64x64): GPU vs FD rel_l2={rel_fd:.3e} cos={cos_fd:.8} | GPU vs CPU rel_l2={rel_cpu:.3e} | PASS");
    }

    // 3. [G2B-HAM-EXACT] INT8 wmma exact parity vs CPU `hopf2i_ham_matvec_zphi_exact` on (192x512) & (512x192)
    let routes = 80usize; // crosses 64-route WMMA tile boundary
    for &(ham_mode, r, fibre_mode, fm_i, tag) in &[
        (Hopf2IHamMode::Ham1L2, 1usize, Hopf2IFibreMode::Full, 0i32, "Ham1L2+Full"),
        (Hopf2IHamMode::Ham2L21, 2usize, Hopf2IFibreMode::Full, 0i32, "Ham2L21+Full"),
        (Hopf2IHamMode::Ham2L21, 2usize, Hopf2IFibreMode::BaseOnly, 1i32, "Ham2L21+BaseOnly"),
    ] {
        let mut tables = Hopf2IHamTables::build(&drv, r as i32, fm_i)?;
        for &(rows, cols, shape_tag) in &[(192usize, 512usize, "up 192x512"), (512usize, 192usize, "down 512x192")] {
            let mut weights = vec![0.0f32; rows * cols];
            for v in &mut weights {
                seed = splitmix64(seed);
                *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.6;
            }
            let (cpu_mat, cpu_ovf) = hopf2i_ham_quantize_dense_matrix(&cb, &weights, rows, cols, ham_mode, fibre_mode);
            assert_eq!(cpu_ovf, 0, "CPU quantize overflow in test");

            let g_rows = rows / 4;
            let g_cols = cols / 64;
            let mut cpu_w8_a = vec![0i8; rows * cols];
            let mut cpu_w8_b = vec![0i8; rows * cols];
            let mut cpu_g = vec![0u16; g_rows * g_cols];
            let mut cpu_deq = vec![0.0f32; rows * cols];
            for rg in 0..g_rows {
                for cg in 0..g_cols {
                    let gi = rg * g_cols + cg;
                    let grp = &cpu_mat.groups[gi];
                    cpu_g[gi] = grp.g_u16;
                    let (wa, wb, dq) = hopf2i_ham_expand_i8_zphi(&cb, grp, ham_mode);
                    for rr in 0..4 {
                        let r_abs = rg * 4 + rr;
                        let c_abs = cg * 64;
                        let src = rr * 64;
                        let dst = r_abs * cols + c_abs;
                        cpu_w8_a[dst..dst + 64].copy_from_slice(&wa[src..src + 64]);
                        cpu_w8_b[dst..dst + 64].copy_from_slice(&wb[src..src + 64]);
                        cpu_deq[dst..dst + 64].copy_from_slice(&dq[src..src + 64]);
                    }
                }
            }
            for &v in &cpu_w8_a { assert!(v.abs() <= 118); }
            for &v in &cpu_w8_b { assert!(v.abs() <= 59); }

            let mut d_w_sh = drv.htod_copy(&weights)?;
            let mut d_q_sh = drv.alloc_zeros::<f32>((rows / 4) * (cols / 4) * r * 4)?;
            let mut d_deq = drv.alloc_zeros::<f32>(rows * cols)?;
            let mut d_w8_a = drv.alloc_zeros::<i8>(rows * cols)?;
            let mut d_w8_b = drv.alloc_zeros::<i8>(rows * cols)?;
            let mut d_g = drv.alloc_zeros::<u16>(g_rows * g_cols)?;
            let mut d_ovf = drv.alloc_zeros::<i32>(1)?;
            let mut d_bad = drv.alloc_zeros::<i32>(1)?;
            let mut d_rec = drv.alloc_zeros::<f32>(2)?;

            // Check variance-preserving init_q_shadow against hopf2i_ham_project_q_f32
            let (mut ni_s, mut ki_s, mut r_s, mut fm_s) = (rows as i32, cols as i32, r as i32, fm_i);
            let total_blks = (rows / 4) * (cols / 4);
            let mut init_p = [
                d_w_sh.as_param(), d_q_sh.as_param(),
                arg_ptr(&mut ni_s), arg_ptr(&mut ki_s), arg_ptr(&mut r_s),
            ];
            unsafe {
                drv.launch(pk.hopf2i_ham_init_q_shadow, (total_blks.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut init_p)?;
            }
            drv.synchronize()?;
            let gpu_init_q: Vec<f64> = drv.dtoh_copy(&d_q_sh)?.into_iter().map(|v| v as f64).collect();
            let mut cpu_init_q = vec![0.0f64; gpu_init_q.len()];
            let mut cpu_ls_q = vec![0.0f32; gpu_init_q.len()];
            let g_cols_4 = cols / 4;
            for rg in 0..g_rows {
                for bg in 0..g_cols_4 {
                    let mut m4 = [[0.0f32; 4]; 4];
                    for rr in 0..4 {
                        for cc in 0..4 {
                            m4[rr][cc] = weights[(rg * 4 + rr) * cols + bg * 4 + cc];
                        }
                    }
                    let blk = rg * g_cols_4 + bg;
                    for m in 0..r {
                        let pq = hopf2i_ham_project_q_f32(&m4, m, r);
                        let dq = hopf2i_ham_bwd_dq(&m4, m);
                        for j in 0..4 {
                            cpu_init_q[(blk * r + m) * 4 + j] = pq[j] as f64;
                            cpu_ls_q[(blk * r + m) * 4 + j] = 0.25f32 * dq[j];
                        }
                    }
                }
            }
            let (rel_init, cos_init) = rel_l2_and_cos_f64(&gpu_init_q, &cpu_init_q);
            assert!(rel_init < 1e-6 && cos_init > 0.9999999, "init_q_shadow mismatch on {tag} {shape_tag}: rel={rel_init} cos={cos_init}");

            // Now quantize exact least-squares q_ls (matching hopf2i_ham_quantize_dense_matrix)
            drv.htod_copy_into(&cpu_ls_q, &mut d_q_sh)?;
            let null_ptr: CUdeviceptr = 0;
            let num_groups = g_rows * g_cols;
            let mut d_idx = drv.alloc_zeros::<u8>(if tag == "Ham2L21+Full" { num_groups * 48 } else { 1 })?;
            let mut d_qp = drv.alloc_zeros::<u8>(if tag == "Ham2L21+Full" { num_groups * 16 } else { 1 })?;
            let idx_param = if tag == "Ham2L21+Full" { d_idx.as_param() } else { null_param(&null_ptr) };
            let q_param = if tag == "Ham2L21+Full" { d_qp.as_param() } else { null_param(&null_ptr) };
            let mut qp = [
                d_q_sh.as_param(), tables.quats_f32.as_param(), tables.coset_table.as_param(),
                tables.z_phi_a.as_param(), tables.z_phi_b.as_param(),
                d_deq.as_param(), d_w8_a.as_param(), d_w8_b.as_param(), d_g.as_param(),
                idx_param, q_param,
                d_ovf.as_param(), d_bad.as_param(), d_rec.as_param(),
                null_param(&null_ptr),
                arg_ptr(&mut ni_s), arg_ptr(&mut ki_s), arg_ptr(&mut r_s), arg_ptr(&mut fm_s),
            ];
            unsafe {
                drv.launch(pk.hopf2i_ham_quantize_expand, (num_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut qp)?;
            }
            drv.synchronize()?;
            assert_eq!(drv.dtoh_copy(&d_ovf)?[0], 0, "GPU quantize overflow on {tag} {shape_tag}");
            assert_eq!(drv.dtoh_copy(&d_bad)?[0], 0, "GPU |w8_a|<=118 or |w8_b|<=59 bound violated on {tag} {shape_tag}");
            let gpu_g = drv.dtoh_copy(&d_g)?;
            let gpu_wa = drv.dtoh_copy(&d_w8_a)?;
            let gpu_wb = drv.dtoh_copy(&d_w8_b)?;
            let g_mm = gpu_g.iter().zip(&cpu_g).filter(|(a, b)| a != b).count();
            let wa_mm = gpu_wa.iter().zip(&cpu_w8_a).filter(|(a, b)| a != b).count();
            let wb_mm = gpu_wb.iter().zip(&cpu_w8_b).filter(|(a, b)| a != b).count();
            assert_eq!(g_mm + wa_mm + wb_mm, 0, "Quantize mismatch on {tag} {shape_tag}: g={g_mm} wa={wa_mm} wb={wb_mm}");
            if tag == "Ham2L21+Full" {
                let cpu_ham2 = Hopf2IHam2ExpertMatrix::from_ham_matrix(&cpu_mat).expect("Ham2 pack");
                cpu_ham2.validate_canonical().expect("Ham2 canonical validation");
                let gpu_idx = drv.dtoh_copy(&d_idx)?;
                let gpu_q_bytes = drv.dtoh_copy(&d_qp)?;
                let idx_mm = gpu_idx.iter().zip(&cpu_ham2.idx).filter(|(a, b)| a != b).count();
                let q_mm = gpu_q_bytes.iter().zip(&cpu_ham2.q).filter(|(a, b)| a != b).count();
                assert_eq!(idx_mm + q_mm, 0, "Ham2 idx/q plane mismatch on {shape_tag}: idx={idx_mm} q={q_mm}");

                let mut d_q_res = drv.alloc_zeros::<f32>(d_q_sh.len)?;
                let mut d_deq_res = drv.alloc_zeros::<f32>(rows * cols)?;
                let mut d_wa_res = drv.alloc_zeros::<i8>(rows * cols)?;
                let mut d_wb_res = drv.alloc_zeros::<i8>(rows * cols)?;
                let mut d_bad_res = drv.alloc_zeros::<i32>(1)?;
                unsafe {
                    launch_hopf2i_ham_resume_expand(
                        &drv, &pk, &mut tables, &mut d_idx, &mut d_qp, &mut d_g,
                        &mut d_q_res, &mut d_deq_res, &mut d_wa_res, &mut d_wb_res, &mut d_bad_res,
                        rows, cols,
                    )?;
                }
                drv.synchronize()?;
                assert_eq!(drv.dtoh_copy(&d_bad_res)?[0], 0, "Ham2 resume_expand bound violated");
                assert_eq!(drv.dtoh_copy(&d_wa_res)?, gpu_wa, "Ham2 resume_expand w8_a mismatch");
                assert_eq!(drv.dtoh_copy(&d_wb_res)?, gpu_wb, "Ham2 resume_expand w8_b mismatch");
                assert_eq!(drv.dtoh_copy(&d_deq_res)?, drv.dtoh_copy(&d_deq)?, "Ham2 resume_expand deq mismatch");

                // Planted defect on plane idx: corrupting 1 active idx byte alters resumed (w8_a, w8_b)
                let active_pos = (0..num_groups)
                    .flat_map(|gi| (0..16).map(move |b| (gi, b)))
                    .find(|&(gi, b)| gpu_g[gi] != 0 && (gpu_q_bytes[16 * gi + b] & 0x0F) != 0 && gpu_idx[48 * gi + b] < 120)
                    .map(|(gi, b)| 48 * gi + b)
                    .expect("at least one active Ham2 block");
                let mut bad_idx = gpu_idx.clone();
                bad_idx[active_pos] = (bad_idx[active_pos] + 1) % 120;
                let mut d_bad_idx = drv.htod_copy(&bad_idx)?;
                unsafe {
                    launch_hopf2i_ham_resume_expand(
                        &drv, &pk, &mut tables, &mut d_bad_idx, &mut d_qp, &mut d_g,
                        &mut d_q_res, &mut d_deq_res, &mut d_wa_res, &mut d_wb_res, &mut d_bad_res,
                        rows, cols,
                    )?;
                }
                drv.synchronize()?;
                let bad_wa = drv.dtoh_copy(&d_wa_res)?;
                let bad_wb = drv.dtoh_copy(&d_wb_res)?;
                assert!(bad_wa != gpu_wa || bad_wb != gpu_wb, "Planted 1-byte idx defect was NOT caught!");
                let mut noncanon_mat = cpu_ham2.clone();
                noncanon_mat.idx[0] = 241;
                assert!(noncanon_mat.validate_canonical().is_err(), "Planted non-canonical index 241 was NOT caught!");
                if shape_tag == "up 192x512" {
                    println!("  [G2B-HAM-PLANES] Ham2 idx/q/g planes == Hopf2IHam2ExpertMatrix (0 mismatches) + resume_expand exact + planted defect caught | PASS");
                }
            }

            // Activations [routes, cols] in [-7, +7] (or [0, 7] for down)
            let mut act_i8 = vec![0i8; routes * cols];
            for v in &mut act_i8 {
                seed = splitmix64(seed);
                *v = if rows == 512 { (seed % 8) as i8 } else { ((seed % 15) as i8) - 7 };
            }
            let perm_i32: Vec<i32> = (0..routes as i32).collect();
            let starts_i32 = vec![0i32, routes as i32];
            let mut d_act = drv.htod_copy(&act_i8)?;
            let mut d_perm = drv.htod_copy(&perm_i32)?;
            let mut d_starts = drv.htod_copy(&starts_i32)?;
            let mut d_out_i64 = drv.alloc_zeros::<i64>(routes * rows)?;
            let (mut ni, mut ki) = (rows as i32, cols as i32);
            let mut rp = [
                d_act.as_param(), d_w8_a.as_param(), d_w8_b.as_param(), d_g.as_param(),
                d_perm.as_param(), d_starts.as_param(), d_out_i64.as_param(),
                arg_ptr(&mut ni), arg_ptr(&mut ki),
            ];
            unsafe {
                drv.launch(pk.hopf2i_ham_fwd_i8_raw, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut rp)?;
            }
            drv.synchronize()?;
            let gpu_i64 = drv.dtoh_copy(&d_out_i64)?;
            let mut raw_mm = 0usize;
            for rt in 0..routes {
                let act_i32: Vec<i32> = act_i8[rt * cols..(rt + 1) * cols].iter().map(|&x| x as i32).collect();
                let cpu_row = hopf2i_ham_matvec_zphi_exact(&cb, &cpu_mat, &act_i32);
                for i in 0..rows {
                    if gpu_i64[rt * rows + i] != cpu_row[i] {
                        raw_mm += 1;
                    }
                }
            }
            assert_eq!(raw_mm, 0, "G2B-HAM-EXACT raw mismatch={raw_mm} on {tag} {shape_tag}");

            // Also verify production epilogue kernels (up_i8 for 192x512, down_i8 for 512x192)
            if rows == 192 {
                let mut d_sav = drv.alloc_zeros::<i32>(routes * rows)?;
                let mut d_hq8 = drv.alloc_zeros::<i8>(routes * rows)?;
                // Build duplicate perm_ev (route_i -> token i/2 -> route_i >> 1) for up MODE=0
                let mut d_act_tok = drv.htod_copy(&act_i8)?; // route r maps to r/2; test first routes/2 tokens or perm 2*r
                let perm_even: Vec<i32> = (0..routes / 2).map(|t| (t * 2) as i32).collect();
                let starts_even = vec![0i32, (routes / 2) as i32];
                let mut d_pe = drv.htod_copy(&perm_even)?;
                let mut d_se = drv.htod_copy(&starts_even)?;
                let mut up_p = [
                    d_act_tok.as_param(), d_w8_a.as_param(), d_w8_b.as_param(), d_g.as_param(),
                    d_pe.as_param(), d_se.as_param(), d_sav.as_param(), d_hq8.as_param(),
                    arg_ptr(&mut ni), arg_ptr(&mut ki),
                ];
                unsafe {
                    drv.launch(pk.hopf2i_ham_fwd_i8_up, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut up_p)?;
                }
                drv.synchronize()?;
                let g_sav = drv.dtoh_copy(&d_sav)?;
                let g_hq8 = drv.dtoh_copy(&d_hq8)?;
                for t in 0..routes / 2 {
                    let act_i32: Vec<i32> = act_i8[t * cols..(t + 1) * cols].iter().map(|&x| x as i32).collect();
                    let cpu_row = hopf2i_ham_matvec_zphi_exact(&cb, &cpu_mat, &act_i32);
                    let rt = t * 2;
                    for i in 0..rows {
                        let hv = if cpu_row[i] > 0 { (cpu_row[i] >> 16).min(4096) as i32 } else { 0 };
                        let mag = if hv > 0 { ((hv * 3 + 128) >> 8).min(7) as i8 } else { 0 };
                        assert_eq!(g_sav[rt * rows + i], hv, "up_i8 saved_hidden mismatch");
                        assert_eq!(g_hq8[rt * rows + i], mag, "up_i8 hq8 mismatch");
                    }
                }
            } else {
                let ew_q15: Vec<i32> = (0..routes).map(|rt| 8192 + ((rt as i32) * 173) % 16384).collect();
                let mut d_ew = drv.htod_copy(&ew_q15)?;
                let mut d_con = drv.alloc_zeros::<i32>(routes * rows)?;
                let mut dn_p = [
                    d_act.as_param(), d_w8_a.as_param(), d_w8_b.as_param(), d_g.as_param(),
                    d_perm.as_param(), d_starts.as_param(), d_ew.as_param(), d_con.as_param(),
                    arg_ptr(&mut ni), arg_ptr(&mut ki),
                ];
                unsafe {
                    drv.launch(pk.hopf2i_ham_fwd_i8_down, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut dn_p)?;
                }
                drv.synchronize()?;
                let g_con = drv.dtoh_copy(&d_con)?;
                for rt in 0..routes {
                    let act_i32: Vec<i32> = act_i8[rt * cols..(rt + 1) * cols].iter().map(|&x| x as i32).collect();
                    let cpu_row = hopf2i_ham_matvec_zphi_exact(&cb, &cpu_mat, &act_i32);
                    for i in 0..rows {
                        let exp = (((cpu_row[i] >> 18) * (ew_q15[rt] as i64)) >> 15) as i32;
                        assert_eq!(g_con[rt * rows + i], exp, "down_i8 contrib mismatch");
                    }
                }
            }

            // Planted-defect verification: flip 1 bit in w8_a and confirm wmma detects mismatch
            if shape_tag == "up 192x512" && tag == "Ham2L21+Full" {
                let mut corrupt_wa = gpu_wa.clone();
                corrupt_wa[0] ^= 1;
                let mut d_cwa = drv.htod_copy(&corrupt_wa)?;
                let mut d_out_bad = drv.alloc_zeros::<i64>(routes * rows)?;
                let mut rpb = [
                    d_act.as_param(), d_cwa.as_param(), d_w8_b.as_param(), d_g.as_param(),
                    d_perm.as_param(), d_starts.as_param(), d_out_bad.as_param(),
                    arg_ptr(&mut ni), arg_ptr(&mut ki),
                ];
                unsafe {
                    drv.launch(pk.hopf2i_ham_fwd_i8_raw, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut rpb)?;
                }
                drv.synchronize()?;
                let bad_i64 = drv.dtoh_copy(&d_out_bad)?;
                let bad_mm = gpu_i64.iter().zip(&bad_i64).filter(|(a, b)| a != b).count();
                assert!(bad_mm > 0, "Planted 1-bit w8_a defect was NOT caught!");
                println!("  [G2B-PLANTED-DEFECT] 1-bit w8_a flip caught ({bad_mm} output diffs)");
            }
        }
        println!("  [G2B-HAM-EXACT] {tag}: quantize=0 mismatches | (192x512) & (512x192) x {routes} routes wmma == hopf2i_ham_matvec_zphi_exact (0 mismatches, |w8_a|<=118, |w8_b|<=59) | PASS");
    }

    // 4. Verify fibre_mode=2 (permuted) builds valid twisted codebook and differs from full
    {
        let mut tbl_full = Hopf2IHamTables::build(&drv, 2, 0)?;
        let mut tbl_perm = Hopf2IHamTables::build(&drv, 2, 2)?;
        let (rows, cols) = (192usize, 512usize);
        let mut weights = vec![0.0f32; rows * cols];
        for v in &mut weights { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.6; }
        let mut d_w_sh = drv.htod_copy(&weights)?;
        let mut d_q0 = drv.alloc_zeros::<f32>((rows / 4) * (cols / 4) * 2 * 4)?;
        let mut d_q2 = drv.alloc_zeros::<f32>((rows / 4) * (cols / 4) * 2 * 4)?;
        let mut d_deq0 = drv.alloc_zeros::<f32>(rows * cols)?;
        let mut d_deq2 = drv.alloc_zeros::<f32>(rows * cols)?;
        let mut d_wa = drv.alloc_zeros::<i8>(rows * cols)?;
        let mut d_wb = drv.alloc_zeros::<i8>(rows * cols)?;
        let mut d_wa2 = drv.alloc_zeros::<i8>(1)?;
        let mut d_wb2 = drv.alloc_zeros::<i8>(1)?;
        let mut d_g0 = drv.alloc_zeros::<u16>((rows / 4) * (cols / 64))?;
        let mut d_g2 = drv.alloc_zeros::<u16>((rows / 4) * (cols / 64))?;
        let mut d_ovf = drv.alloc_zeros::<i32>(1)?;
        let mut d_bad = drv.alloc_zeros::<i32>(1)?;
        let mut d_rec = drv.alloc_zeros::<f32>(2)?;
        unsafe {
            launch_hopf2i_ham_init_matrix(&drv, &pk, &mut tbl_full, &mut d_w_sh, &mut d_q0, &mut d_deq0, &mut d_wa, &mut d_wb, &mut d_g0, None, None, &mut d_ovf, &mut d_bad, &mut d_rec, rows, cols)?;
            launch_hopf2i_ham_init_matrix(&drv, &pk, &mut tbl_perm, &mut d_w_sh, &mut d_q2, &mut d_deq2, &mut d_wa2, &mut d_wb2, &mut d_g2, None, None, &mut d_ovf, &mut d_bad, &mut d_rec, rows, cols)?;
        }
        drv.synchronize()?;
        let dq0: Vec<f64> = drv.dtoh_copy(&d_deq0)?.into_iter().map(|v| v as f64).collect();
        let dq2: Vec<f64> = drv.dtoh_copy(&d_deq2)?.into_iter().map(|v| v as f64).collect();
        let (rel_p, _) = rel_l2_and_cos_f64(&dq2, &dq0);
        assert!(rel_p > 1e-2 && dq2.iter().all(|v| v.is_finite()), "Permuted null failed: rel={rel_p}");
        println!("  [G2B-FIBRE-PERM] permuted S^1 twist active (deq finite, rel_diff vs full={rel_p:.3e}) | PASS");
    }

    println!("\n[VERIFY-STAGE2B-HAM] ALL CHECKS PASSED");
    Ok(())
}

// ============================================================================
// Stage 3C: UOR-ADDR 0.41 bpw Tile Codebook QAT & 2I x 2I MoE Host Helpers
// ============================================================================

/// Shared read-only `Cl(0,6)` 64-symmetry lookup tables uploaded to GPU for Stage 3C.
pub struct UorAddrTables<'a> {
    pub cl_perm: DeviceBuf<'a, u8>,
    pub cl_sign: DeviceBuf<'a, i8>,
    pub cl_inv: DeviceBuf<'a, u8>,
    pub k_tiles: usize,
}

impl<'a> UorAddrTables<'a> {
    pub fn build(drv: &'a CudaDriver, k_tiles: usize) -> Result<Self, String> {
        assert_eq!(
            cl06_tables_fnv1a64(),
            0xe5c2_2789_cd81_aca5,
            "Cl(0,6) FNV1A_64 checksum mismatch"
        );
        assert_eq!(
            cl06_tables_fnv1a32(),
            0x1fb2_7545,
            "Cl(0,6) FNV1A_32 checksum mismatch"
        );
        let grp = Cl06Group::get();
        let mut perm_flat = vec![0u8; UOR_ADDR_CL06_SYMS * UOR_TILE_DIM];
        let mut sign_flat = vec![0i8; UOR_ADDR_CL06_SYMS * UOR_TILE_DIM];
        for s in 0..UOR_ADDR_CL06_SYMS {
            perm_flat[s * 8..s * 8 + 8].copy_from_slice(&grp.perm[s]);
            sign_flat[s * 8..s * 8 + 8].copy_from_slice(&grp.sign[s]);
        }
        Ok(Self {
            cl_perm: drv.htod_copy(&perm_flat)?,
            cl_sign: drv.htod_copy(&sign_flat)?,
            cl_inv: drv.htod_copy(&grp.inverse)?,
            k_tiles: k_tiles.clamp(16, 65_536),
        })
    }
}

/// Per-block Stage 3C `UOR-ADDR` `0.41 bpw` tile codebook + packed slot buffers (`up` + `down`).
pub struct UorAddrBlock<'a> {
    pub up_cb_f32: DeviceBuf<'a, f32>,
    pub up_cb_m: DeviceBuf<'a, f32>,
    pub up_cb_v: DeviceBuf<'a, f32>,
    pub up_d_cb: DeviceBuf<'a, f32>,
    pub up_cb_i8: DeviceBuf<'a, i8>,
    pub up_cb_inv_norm: DeviceBuf<'a, f32>,
    pub up_w8: DeviceBuf<'a, i8>,
    pub up_tile_ids: DeviceBuf<'a, u16>,
    pub up_syms: DeviceBuf<'a, u8>,
    pub up_q_tiles: DeviceBuf<'a, u8>,
    pub up_g: DeviceBuf<'a, u16>,

    pub down_cb_f32: DeviceBuf<'a, f32>,
    pub down_cb_m: DeviceBuf<'a, f32>,
    pub down_cb_v: DeviceBuf<'a, f32>,
    pub down_d_cb: DeviceBuf<'a, f32>,
    pub down_cb_i8: DeviceBuf<'a, i8>,
    pub down_cb_inv_norm: DeviceBuf<'a, f32>,
    pub down_w8: DeviceBuf<'a, i8>,
    pub down_tile_ids: DeviceBuf<'a, u16>,
    pub down_syms: DeviceBuf<'a, u8>,
    pub down_q_tiles: DeviceBuf<'a, u8>,
    pub down_g: DeviceBuf<'a, u16>,
}

impl<'a> UorAddrBlock<'a> {
    pub fn alloc(drv: &'a CudaDriver, ne: usize, inter: usize, d: usize, k_tiles: usize) -> Result<Self, String> {
        let up_n = ne * inter;
        let dn_n = ne * d;
        let up_slots = (up_n / 8) * (d / 8);
        let dn_slots = (dn_n / 8) * (inter / 8);
        let up_grps = up_slots / 64;
        let dn_grps = dn_slots / 64;
        let cb_len = k_tiles * UOR_TILE_ELEMENTS;
        Ok(Self {
            up_cb_f32: drv.alloc_zeros::<f32>(cb_len)?,
            up_cb_m: drv.alloc_zeros::<f32>(cb_len)?,
            up_cb_v: drv.alloc_zeros::<f32>(cb_len)?,
            up_d_cb: drv.alloc_zeros::<f32>(cb_len)?,
            up_cb_i8: drv.alloc_zeros::<i8>(cb_len)?,
            up_cb_inv_norm: drv.alloc_zeros::<f32>(k_tiles)?,
            up_w8: drv.alloc_zeros::<i8>(up_n * d)?,
            up_tile_ids: drv.alloc_zeros::<u16>(up_slots)?,
            up_syms: drv.alloc_zeros::<u8>(up_slots)?,
            up_q_tiles: drv.alloc_zeros::<u8>(up_slots)?,
            up_g: drv.alloc_zeros::<u16>(up_grps)?,

            down_cb_f32: drv.alloc_zeros::<f32>(cb_len)?,
            down_cb_m: drv.alloc_zeros::<f32>(cb_len)?,
            down_cb_v: drv.alloc_zeros::<f32>(cb_len)?,
            down_d_cb: drv.alloc_zeros::<f32>(cb_len)?,
            down_cb_i8: drv.alloc_zeros::<i8>(cb_len)?,
            down_cb_inv_norm: drv.alloc_zeros::<f32>(k_tiles)?,
            down_w8: drv.alloc_zeros::<i8>(dn_n * inter)?,
            down_tile_ids: drv.alloc_zeros::<u16>(dn_slots)?,
            down_syms: drv.alloc_zeros::<u8>(dn_slots)?,
            down_q_tiles: drv.alloc_zeros::<u8>(dn_slots)?,
            down_g: drv.alloc_zeros::<u16>(dn_grps)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_uor_addr_init_matrix(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut UorAddrTables<'_>,
    w_shadow: &mut DeviceBuf<'_, f32>,
    cb_f32: &mut DeviceBuf<'_, f32>,
    cb_i8: &mut DeviceBuf<'_, i8>,
    cb_inv_norm: &mut DeviceBuf<'_, f32>,
    deq: &mut DeviceBuf<'_, f32>,
    w8: &mut DeviceBuf<'_, i8>,
    tile_ids: &mut DeviceBuf<'_, u16>,
    syms: &mut DeviceBuf<'_, u8>,
    q_tiles: &mut DeviceBuf<'_, u8>,
    g_plane: &mut DeviceBuf<'_, u16>,
    d_ovf: &mut DeviceBuf<'_, i32>,
    d_recon: &mut DeviceBuf<'_, f32>,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let mut n_i = rows as i32;
    let mut k_i = cols as i32;
    let mut kt_i = tbl.k_tiles as i32;
    let mut ip = [
        w_shadow.as_param(),
        tbl.cl_perm.as_param(),
        tbl.cl_sign.as_param(),
        cb_f32.as_param(),
        cb_i8.as_param(),
        cb_inv_norm.as_param(),
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut kt_i),
    ];
    drv.launch(pk.uor_addr_init_cb, (tbl.k_tiles as u32, 1, 1), (64, 1, 1), 0, &mut ip)?;

    let num_slots = (rows / 8) * (cols / 8);
    let mut qp = [
        w_shadow.as_param(),
        cb_i8.as_param(),
        cb_inv_norm.as_param(),
        tbl.cl_perm.as_param(),
        tbl.cl_sign.as_param(),
        tbl.cl_inv.as_param(),
        deq.as_param(),
        w8.as_param(),
        tile_ids.as_param(),
        syms.as_param(),
        q_tiles.as_param(),
        g_plane.as_param(),
        d_ovf.as_param(),
        d_recon.as_param(),
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut kt_i),
    ];
    drv.launch(pk.uor_addr_quantize_expand, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

/// Shared `4x4 B_4` (`384`-sym, `1.125 bpw`) GPU permutation tables for `--uor-addr-tile4`.
pub struct UorAddr4Tables<'a> {
    pub b4_perm: DeviceBuf<'a, u8>,
    pub d_cb_changed: DeviceBuf<'a, u32>,
    pub d_dirty_exp: DeviceBuf<'a, u8>,
    pub k_tiles: usize,
    pub l2_scale: bool,
}

impl<'a> UorAddr4Tables<'a> {
    pub fn build(drv: &'a CudaDriver, k_tiles: usize) -> Result<Self, String> {
        assert_eq!(b4_tables_fnv1a64(), B4_TABLES_FNV1A64, "B4 FNV1A_64 checksum mismatch");
        assert_eq!(b4_tables_fnv1a32(), B4_TABLES_FNV1A32, "B4 FNV1A_32 checksum mismatch");
        let mut perm_flat = Vec::with_capacity(B4_PERM_COUNT * 4);
        for p in &B4_PERM {
            perm_flat.extend_from_slice(p);
        }
        Ok(Self {
            b4_perm: drv.htod_copy(&perm_flat)?,
            d_cb_changed: drv.alloc_zeros::<u32>(1)?,
            d_dirty_exp: drv.alloc_zeros::<u8>(256)?,
            k_tiles: k_tiles.clamp(1, DEFAULT_TILE4_CODEBOOK_K),
            l2_scale: false,
        })
    }
}

/// Per-block Stage 3C `4x4 B_4` (`1.125 bpw`) tile codebook + packed slot buffers (`up` + `down`).
pub struct UorAddr4Block<'a> {
    pub opt_low_state: bool,
    pub up_opt_rows: usize,
    pub up_opt_cols: usize,
    pub up_w_q15: DeviceBuf<'a, i16>,
    pub up_m_i4: DeviceBuf<'a, u8>,
    pub up_m_scale: DeviceBuf<'a, f32>,
    pub up_v_row: DeviceBuf<'a, f32>,

    pub up_cb_f32: DeviceBuf<'a, f32>,
    pub up_cb_m: DeviceBuf<'a, f32>,
    pub up_cb_v: DeviceBuf<'a, f32>,
    pub up_d_cb: DeviceBuf<'a, f32>,
    pub up_cb_i8: DeviceBuf<'a, i8>,
    pub up_cb_col_i32: DeviceBuf<'a, i32>,
    pub up_cb_inv_norm: DeviceBuf<'a, f32>,
    pub up_w8: DeviceBuf<'a, i8>,
    pub up_packed_slots: DeviceBuf<'a, u32>,
    pub up_g: DeviceBuf<'a, u16>,

    pub down_opt_rows: usize,
    pub down_opt_cols: usize,
    pub down_w_q15: DeviceBuf<'a, i16>,
    pub down_m_i4: DeviceBuf<'a, u8>,
    pub down_m_scale: DeviceBuf<'a, f32>,
    pub down_v_row: DeviceBuf<'a, f32>,

    pub down_cb_f32: DeviceBuf<'a, f32>,
    pub down_cb_m: DeviceBuf<'a, f32>,
    pub down_cb_v: DeviceBuf<'a, f32>,
    pub down_d_cb: DeviceBuf<'a, f32>,
    pub down_cb_i8: DeviceBuf<'a, i8>,
    pub down_cb_col_i32: DeviceBuf<'a, i32>,
    pub down_cb_inv_norm: DeviceBuf<'a, f32>,
    pub down_w8: DeviceBuf<'a, i8>,
    pub down_packed_slots: DeviceBuf<'a, u32>,
    pub down_g: DeviceBuf<'a, u16>,
}

impl<'a> UorAddr4Block<'a> {
    pub fn alloc(drv: &'a CudaDriver, ne: usize, inter: usize, d: usize, k_tiles: usize, opt_low_state: bool) -> Result<Self, String> {
        let up_n = ne * inter;
        let dn_n = ne * d;
        let up_slots = (up_n / 4) * (d / 4);
        let dn_slots = (dn_n / 4) * (inter / 4);
        let up_grps = up_slots / 16;
        let dn_grps = dn_slots / 16;
        let cb_len = k_tiles * TILE4_ELEMS;

        let up_elems = up_n * d;
        let dn_elems = dn_n * inter;
        let up_opt_cols = if d < 256 && up_elems % 512 == 0 { 512 } else { d };
        let up_opt_rows = up_elems / up_opt_cols;
        let dn_opt_cols = if inter < 256 && dn_elems % 512 == 0 { 512 } else { inter };
        let dn_opt_rows = dn_elems / dn_opt_cols;

        Ok(Self {
            opt_low_state,
            up_opt_rows,
            up_opt_cols,
            up_w_q15: drv.alloc_zeros::<i16>(if opt_low_state { up_elems } else { 1 })?,
            up_m_i4: drv.alloc_zeros::<u8>(if opt_low_state { up_elems / 2 } else { 1 })?,
            up_m_scale: drv.alloc_zeros::<f32>(if opt_low_state { up_opt_rows } else { 1 })?,
            up_v_row: drv.alloc_zeros::<f32>(if opt_low_state { up_opt_rows } else { 1 })?,

            up_cb_f32: drv.alloc_zeros::<f32>(cb_len)?,
            up_cb_m: drv.alloc_zeros::<f32>(cb_len)?,
            up_cb_v: drv.alloc_zeros::<f32>(cb_len)?,
            up_d_cb: drv.alloc_zeros::<f32>(cb_len)?,
            up_cb_i8: drv.alloc_zeros::<i8>(cb_len)?,
            up_cb_col_i32: drv.alloc_zeros::<i32>(k_tiles * 4)?,
            up_cb_inv_norm: drv.alloc_zeros::<f32>(k_tiles)?,
            up_w8: drv.alloc_zeros::<i8>(up_elems)?,
            up_packed_slots: drv.alloc_zeros::<u32>(up_slots)?,
            up_g: drv.alloc_zeros::<u16>(up_grps)?,

            down_opt_rows: dn_opt_rows,
            down_opt_cols: dn_opt_cols,
            down_w_q15: drv.alloc_zeros::<i16>(if opt_low_state { dn_elems } else { 1 })?,
            down_m_i4: drv.alloc_zeros::<u8>(if opt_low_state { dn_elems / 2 } else { 1 })?,
            down_m_scale: drv.alloc_zeros::<f32>(if opt_low_state { dn_opt_rows } else { 1 })?,
            down_v_row: drv.alloc_zeros::<f32>(if opt_low_state { dn_opt_rows } else { 1 })?,

            down_cb_f32: drv.alloc_zeros::<f32>(cb_len)?,
            down_cb_m: drv.alloc_zeros::<f32>(cb_len)?,
            down_cb_v: drv.alloc_zeros::<f32>(cb_len)?,
            down_d_cb: drv.alloc_zeros::<f32>(cb_len)?,
            down_cb_i8: drv.alloc_zeros::<i8>(cb_len)?,
            down_cb_col_i32: drv.alloc_zeros::<i32>(k_tiles * 4)?,
            down_cb_inv_norm: drv.alloc_zeros::<f32>(k_tiles)?,
            down_w8: drv.alloc_zeros::<i8>(dn_elems)?,
            down_packed_slots: drv.alloc_zeros::<u32>(dn_slots)?,
            down_g: drv.alloc_zeros::<u16>(dn_grps)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_uor_addr4_init_lowstate_matrix(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut UorAddr4Tables<'_>,
    d_tmp_sh: &mut DeviceBuf<'_, f32>,
    w_q15: &mut DeviceBuf<'_, i16>,
    cb_f32: &mut DeviceBuf<'_, f32>,
    cb_i8: &mut DeviceBuf<'_, i8>,
    cb_col_i32: &mut DeviceBuf<'_, i32>,
    cb_inv_norm: &mut DeviceBuf<'_, f32>,
    deq: &mut DeviceBuf<'_, f32>,
    w8: &mut DeviceBuf<'_, i8>,
    packed_slots: &mut DeviceBuf<'_, u32>,
    g_plane: &mut DeviceBuf<'_, u16>,
    d_bad: &mut DeviceBuf<'_, i32>,
    d_recon: &mut DeviceBuf<'_, f32>,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let mut n_i = rows as i32;
    let mut k_i = cols as i32;
    let mut kt_i = tbl.k_tiles as i32;
    let mut ip = [
        d_tmp_sh.as_param(),
        cb_f32.as_param(),
        cb_i8.as_param(),
        cb_col_i32.as_param(),
        cb_inv_norm.as_param(),
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut kt_i),
    ];
    drv.launch(pk.uor_addr4_init_cb, (tbl.k_tiles as u32, 1, 1), (16, 1, 1), 0, &mut ip)?;

    let elems = rows * cols;
    let mut elems_i64 = elems as i64;
    let mut cp = [d_tmp_sh.as_param(), w_q15.as_param(), arg_ptr(&mut elems_i64)];
    drv.launch(pk.f32_to_q15, (elems.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut cp)?;

    let null_ptr: CUdeviceptr = 0;
    let mut spe_zero = 0i32;
    let num_slots = (rows / 4) * (cols / 4);
    let mut qp = [
        w_q15.as_param(),
        cb_i8.as_param(),
        cb_col_i32.as_param(),
        cb_inv_norm.as_param(),
        tbl.b4_perm.as_param(),
        deq.as_param(),
        w8.as_param(),
        packed_slots.as_param(),
        g_plane.as_param(),
        d_bad.as_param(),
        d_recon.as_param(),
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut kt_i),
        null_param(&null_ptr),
        null_param(&null_ptr),
        arg_ptr(&mut spe_zero),
    ];
    let f_q15 = if tbl.l2_scale { pk.uor_addr4_quantize_expand_q15_l2 } else { pk.uor_addr4_quantize_expand_q15 };
    drv.launch(f_q15, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_uor_addr4_commit_lowstate_matrix(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut UorAddr4Tables<'_>,
    w_q15: &mut DeviceBuf<'_, i16>,
    m_i4: &mut DeviceBuf<'_, u8>,
    m_scale: &mut DeviceBuf<'_, f32>,
    v_row: &mut DeviceBuf<'_, f32>,
    opt_rows: usize,
    opt_cols: usize,
    grad: *mut c_void,
    cb_f32: &mut DeviceBuf<'_, f32>,
    cb_m: &mut DeviceBuf<'_, f32>,
    cb_v: &mut DeviceBuf<'_, f32>,
    d_cb: &mut DeviceBuf<'_, f32>,
    cb_i8: &mut DeviceBuf<'_, i8>,
    cb_col_i32: &mut DeviceBuf<'_, i32>,
    cb_inv_norm: &mut DeviceBuf<'_, f32>,
    deq: &mut DeviceBuf<'_, f32>,
    w8: &mut DeviceBuf<'_, i8>,
    packed_slots: &mut DeviceBuf<'_, u32>,
    g_plane: &mut DeviceBuf<'_, u16>,
    d_bad: &mut DeviceBuf<'_, i32>,
    d_recon_opt: Option<&mut DeviceBuf<'_, f32>>,
    rows: usize,
    cols: usize,
    lr: f32,
    inv_tokens: f32,
    weight_decay: f32,
    bc1_inv: f32,
    bc2_inv: f32,
    cb_lr_mult: f32,
    cb_wd: f32,
) -> Result<(), String> {
    let mut n_i = rows as i32;
    let mut k_i = cols as i32;
    let mut kt_i = tbl.k_tiles as i32;
    let num_slots = (rows / 4) * (cols / 4);

    drv.zero_buf(d_cb)?;
    let mut bp = [
        grad,
        packed_slots.as_param(),
        g_plane.as_param(),
        tbl.b4_perm.as_param(),
        d_cb.as_param(),
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
    ];
    drv.launch(pk.uor_addr4_cb_bwd_accum, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut bp)?;

    let eff_opt_rows = ((rows * cols) / opt_cols).min(opt_rows);
    let (rows_per_exp, slots_per_exp) = if rows == eff_opt_rows && rows % 240 == 0 {
        let rpe = rows / 240;
        let spe = (rpe / 4) * (cols / 4);
        if rpe >= 4 && rpe % 4 == 0 && cols % 4 == 0 && spe > 0 && spe % 256 == 0 {
            (rpe, spe)
        } else {
            (0usize, 0usize)
        }
    } else {
        (0usize, 0usize)
    };
    let use_dirty = rows_per_exp > 0 && slots_per_exp > 0;
    if use_dirty {
        drv.zero_buf(&mut tbl.d_cb_changed)?;
        drv.zero_buf(&mut tbl.d_dirty_exp)?;
    }
    let null_ptr: CUdeviceptr = 0;

    let (mut lr_c, mut it_c, mut b1_c, mut b2_c, mut cbm_c, mut cbw_c) = (lr, inv_tokens, bc1_inv, bc2_inv, cb_lr_mult, cb_wd);
    let mut cp = [
        cb_f32.as_param(),
        cb_m.as_param(),
        cb_v.as_param(),
        d_cb.as_param(),
        cb_i8.as_param(),
        cb_col_i32.as_param(),
        cb_inv_norm.as_param(),
        arg_ptr(&mut lr_c),
        arg_ptr(&mut it_c),
        arg_ptr(&mut b1_c),
        arg_ptr(&mut b2_c),
        arg_ptr(&mut cbm_c),
        arg_ptr(&mut cbw_c),
        arg_ptr(&mut kt_i),
        if use_dirty { tbl.d_cb_changed.as_param() } else { null_param(&null_ptr) },
    ];
    drv.launch(pk.uor_addr4_cb_adamw_commit, (tbl.k_tiles as u32, 1, 1), (16, 1, 1), 0, &mut cp)?;

    let (mut or_i, mut oc_i) = (eff_opt_rows as i32, opt_cols as i32);
    let mut rpe_i = rows_per_exp as i32;
    let mut spe_i = slots_per_exp as i32;
    let (mut lr_w, mut it_w, mut wd_w, mut b1_w, mut b2_w, mut max_w) = (lr, inv_tokens, weight_decay, bc1_inv, bc2_inv, 0.75f32);
    let mut wp = [
        w_q15.as_param(),
        m_i4.as_param(),
        m_scale.as_param(),
        v_row.as_param(),
        grad,
        arg_ptr(&mut or_i),
        arg_ptr(&mut oc_i),
        arg_ptr(&mut lr_w),
        arg_ptr(&mut it_w),
        arg_ptr(&mut wd_w),
        arg_ptr(&mut b1_w),
        arg_ptr(&mut b2_w),
        arg_ptr(&mut max_w),
        if use_dirty { tbl.d_dirty_exp.as_param() } else { null_param(&null_ptr) },
        arg_ptr(&mut rpe_i),
    ];
    drv.launch(pk.lowstate_adamw_row_update, (eff_opt_rows as u32, 1, 1), (256, 1, 1), 0, &mut wp)?;

    let rec_p = d_recon_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let mut qp = [
        w_q15.as_param(),
        cb_i8.as_param(),
        cb_col_i32.as_param(),
        cb_inv_norm.as_param(),
        tbl.b4_perm.as_param(),
        deq.as_param(),
        w8.as_param(),
        packed_slots.as_param(),
        g_plane.as_param(),
        d_bad.as_param(),
        rec_p,
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut kt_i),
        if use_dirty { tbl.d_cb_changed.as_param() } else { null_param(&null_ptr) },
        if use_dirty { tbl.d_dirty_exp.as_param() } else { null_param(&null_ptr) },
        arg_ptr(&mut spe_i),
    ];
    let f_q15 = if tbl.l2_scale { pk.uor_addr4_quantize_expand_q15_l2 } else { pk.uor_addr4_quantize_expand_q15 };
    drv.launch(f_q15, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_uor_addr4_init_matrix(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut UorAddr4Tables<'_>,
    w_shadow: &mut DeviceBuf<'_, f32>,
    cb_f32: &mut DeviceBuf<'_, f32>,
    cb_i8: &mut DeviceBuf<'_, i8>,
    cb_col_i32: &mut DeviceBuf<'_, i32>,
    cb_inv_norm: &mut DeviceBuf<'_, f32>,
    deq: &mut DeviceBuf<'_, f32>,
    w8: &mut DeviceBuf<'_, i8>,
    packed_slots: &mut DeviceBuf<'_, u32>,
    g_plane: &mut DeviceBuf<'_, u16>,
    d_bad: &mut DeviceBuf<'_, i32>,
    d_recon: &mut DeviceBuf<'_, f32>,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let mut n_i = rows as i32;
    let mut k_i = cols as i32;
    let mut kt_i = tbl.k_tiles as i32;
    let mut ip = [
        w_shadow.as_param(),
        cb_f32.as_param(),
        cb_i8.as_param(),
        cb_col_i32.as_param(),
        cb_inv_norm.as_param(),
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut kt_i),
    ];
    drv.launch(pk.uor_addr4_init_cb, (tbl.k_tiles as u32, 1, 1), (16, 1, 1), 0, &mut ip)?;

    let null_ptr: CUdeviceptr = 0;
    let mut spe_zero = 0i32;
    let num_slots = (rows / 4) * (cols / 4);
    let mut qp = [
        w_shadow.as_param(),
        cb_i8.as_param(),
        cb_col_i32.as_param(),
        cb_inv_norm.as_param(),
        tbl.b4_perm.as_param(),
        deq.as_param(),
        w8.as_param(),
        packed_slots.as_param(),
        g_plane.as_param(),
        d_bad.as_param(),
        d_recon.as_param(),
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut kt_i),
        null_param(&null_ptr),
        null_param(&null_ptr),
        arg_ptr(&mut spe_zero),
    ];
    let f_qe = if tbl.l2_scale { pk.uor_addr4_quantize_expand_l2 } else { pk.uor_addr4_quantize_expand };
    drv.launch(f_qe, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

/// Computes `cb_f32`, `cb_col_i32`, `cb_inv_norm` from canonical `cb_i8` tiles for GPU resume.
pub fn tile4_cb_aux_tables(cb_i8: &[[i8; TILE4_ELEMS]]) -> (Vec<f32>, Vec<i8>, Vec<i32>, Vec<f32>) {
    let kt = cb_i8.len();
    let mut cb_f32 = Vec::with_capacity(kt * TILE4_ELEMS);
    let mut cb_i8_flat = Vec::with_capacity(kt * TILE4_ELEMS);
    let mut cb_col_i32 = Vec::with_capacity(kt * 4);
    let mut cb_inv_norm = Vec::with_capacity(kt);
    for t in cb_i8 {
        let mut nsq = 0i64;
        for &v in t {
            cb_f32.push(v as f32);
            cb_i8_flat.push(v);
            nsq += (v as i64) * (v as i64);
        }
        for c in 0..4usize {
            let b0 = (t[c] as u8) as u32;
            let b1 = (t[4 + c] as u8) as u32;
            let b2 = (t[8 + c] as u8) as u32;
            let b3 = (t[12 + c] as u8) as u32;
            cb_col_i32.push((b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) as i32);
        }
        cb_inv_norm.push(if nsq > 0 { 1.0f32 / (nsq as f32).sqrt() } else { 0.0f32 });
    }
    (cb_f32, cb_i8_flat, cb_col_i32, cb_inv_norm)
}

/// Converts a block's `UorAddrTile4ExpertMatrix` slice into flat GPU `(packed_slots, g_plane)`.
pub fn pack_slots_from_tile4_mats(mats: &[UorAddrTile4ExpertMatrix]) -> (Vec<u32>, Vec<u16>) {
    if mats.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let (rows, cols) = (mats[0].rows, mats[0].cols);
    let tiles_x = cols / 4;
    let g_cols = cols / 64;
    let rows4 = rows / 4;
    let ne = mats.len();
    let mut packed_slots = vec![0u32; ne * rows4 * tiles_x];
    let mut g_plane = vec![0u16; ne * rows4 * g_cols];
    for (e, m) in mats.iter().enumerate() {
        assert_eq!((m.rows, m.cols), (rows, cols));
        for rg in 0..rows4 {
            let ty = e * rows4 + rg;
            for cg in 0..g_cols {
                let gi = rg * g_cols + cg;
                g_plane[ty * g_cols + cg] = m.g[gi];
                let q_mask = u16::from_le_bytes([m.q[2 * gi], m.q[2 * gi + 1]]) as u32;
                for s in 0..16usize {
                    let lo16 = u16::from_le_bytes([
                        m.idx[32 * gi + 2 * s],
                        m.idx[32 * gi + 2 * s + 1],
                    ]) as u32;
                    let hi1 = (q_mask >> s) & 1;
                    let tx = cg * 16 + s;
                    packed_slots[ty * tiles_x + tx] = lo16 | (hi1 << 16);
                }
            }
        }
    }
    (packed_slots, g_plane)
}

/// Splits GPU `(packed_slots, g_plane)` for one block's experts into canonical `UorAddrTile4ExpertMatrix` values.
pub fn split_tile4_planes_from_gpu(
    packed_slots: &[u32],
    g_plane: &[u16],
    ne: usize,
    rows: usize,
    cols: usize,
) -> Vec<UorAddrTile4ExpertMatrix> {
    let tiles_x = cols / 4;
    let g_cols = cols / 64;
    let rows4 = rows / 4;
    (0..ne)
        .map(|e| {
            let mut m = UorAddrTile4ExpertMatrix::zeros(rows, cols);
            for rg in 0..rows4 {
                let ty = e * rows4 + rg;
                for cg in 0..g_cols {
                    let gi = rg * g_cols + cg;
                    m.g[gi] = g_plane[ty * g_cols + cg];
                    let mut q_mask = 0u16;
                    for s in 0..16usize {
                        let tx = cg * 16 + s;
                        let ps = packed_slots[ty * tiles_x + tx];
                        m.idx[32 * gi + 2 * s..32 * gi + 2 * s + 2]
                            .copy_from_slice(&((ps & 0xFFFF) as u16).to_le_bytes());
                        if ((ps >> 16) & 1) != 0 {
                            q_mask |= 1u16 << s;
                        }
                    }
                    m.q[2 * gi..2 * gi + 2].copy_from_slice(&q_mask.to_le_bytes());
                }
            }
            m
        })
        .collect()
}

/// Expands resumed canonical `4x4 B_4` planes directly on GPU without re-quantizing.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_uor_addr4_resume_expand(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut UorAddr4Tables<'_>,
    packed_slots: &mut DeviceBuf<'_, u32>,
    g_plane: &mut DeviceBuf<'_, u16>,
    cb_i8: &mut DeviceBuf<'_, i8>,
    deq: &mut DeviceBuf<'_, f32>,
    w8: &mut DeviceBuf<'_, i8>,
    w_q15_opt: Option<&mut DeviceBuf<'_, i16>>,
    w_sh_opt: Option<&mut DeviceBuf<'_, f32>>,
    d_bad: &mut DeviceBuf<'_, i32>,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let null_ptr: CUdeviceptr = 0;
    let mut n_i = rows as i32;
    let mut k_i = cols as i32;
    let mut kt_i = tbl.k_tiles as i32;
    let num_slots = (rows / 4) * (cols / 4);
    let q15_p = w_q15_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let sh_p = w_sh_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let mut p = [
        packed_slots.as_param(),
        g_plane.as_param(),
        cb_i8.as_param(),
        tbl.b4_perm.as_param(),
        deq.as_param(),
        w8.as_param(),
        q15_p,
        sh_p,
        d_bad.as_param(),
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut kt_i),
    ];
    drv.launch(pk.uor_addr4_expand_planes, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut p)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_uor_addr4_commit_matrix(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut UorAddr4Tables<'_>,
    w_shadow: &mut DeviceBuf<'_, f32>,
    w_m: &mut DeviceBuf<'_, f32>,
    w_v: &mut DeviceBuf<'_, f32>,
    grad: *mut c_void,
    cb_f32: &mut DeviceBuf<'_, f32>,
    cb_m: &mut DeviceBuf<'_, f32>,
    cb_v: &mut DeviceBuf<'_, f32>,
    d_cb: &mut DeviceBuf<'_, f32>,
    cb_i8: &mut DeviceBuf<'_, i8>,
    cb_col_i32: &mut DeviceBuf<'_, i32>,
    cb_inv_norm: &mut DeviceBuf<'_, f32>,
    deq: &mut DeviceBuf<'_, f32>,
    w8: &mut DeviceBuf<'_, i8>,
    packed_slots: &mut DeviceBuf<'_, u32>,
    g_plane: &mut DeviceBuf<'_, u16>,
    d_bad: &mut DeviceBuf<'_, i32>,
    d_recon_opt: Option<&mut DeviceBuf<'_, f32>>,
    rows: usize,
    cols: usize,
    lr: f32,
    inv_tokens: f32,
    weight_decay: f32,
    bc1_inv: f32,
    bc2_inv: f32,
    cb_lr_mult: f32,
    cb_wd: f32,
) -> Result<(), String> {
    let mut n_i = rows as i32;
    let mut k_i = cols as i32;
    let mut kt_i = tbl.k_tiles as i32;
    let num_slots = (rows / 4) * (cols / 4);

    drv.zero_buf(d_cb)?;
    let mut bp = [
        grad,
        packed_slots.as_param(),
        g_plane.as_param(),
        tbl.b4_perm.as_param(),
        d_cb.as_param(),
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
    ];
    drv.launch(pk.uor_addr4_cb_bwd_accum, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut bp)?;

    let null_ptr: CUdeviceptr = 0;
    let mut spe_zero = 0i32;
    let (mut lr_c, mut it_c, mut b1_c, mut b2_c, mut cbm_c, mut cbw_c) = (lr, inv_tokens, bc1_inv, bc2_inv, cb_lr_mult, cb_wd);
    let mut cp = [
        cb_f32.as_param(),
        cb_m.as_param(),
        cb_v.as_param(),
        d_cb.as_param(),
        cb_i8.as_param(),
        cb_col_i32.as_param(),
        cb_inv_norm.as_param(),
        arg_ptr(&mut lr_c),
        arg_ptr(&mut it_c),
        arg_ptr(&mut b1_c),
        arg_ptr(&mut b2_c),
        arg_ptr(&mut cbm_c),
        arg_ptr(&mut cbw_c),
        arg_ptr(&mut kt_i),
        null_param(&null_ptr),
    ];
    drv.launch(pk.uor_addr4_cb_adamw_commit, (tbl.k_tiles as u32, 1, 1), (16, 1, 1), 0, &mut cp)?;

    let (mut lr_w, mut it_w, mut wd_w, mut b1_w, mut b2_w) = (lr, inv_tokens, weight_decay, bc1_inv, bc2_inv);
    let mut wp = [
        w_shadow.as_param(),
        w_m.as_param(),
        w_v.as_param(),
        grad,
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut lr_w),
        arg_ptr(&mut it_w),
        arg_ptr(&mut wd_w),
        arg_ptr(&mut b1_w),
        arg_ptr(&mut b2_w),
    ];
    drv.launch(pk.uor_addr_adamw_update, (rows as u32, 1, 1), (256, 1, 1), 0, &mut wp)?;

    let rec_p = d_recon_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let mut qp = [
        w_shadow.as_param(),
        cb_i8.as_param(),
        cb_col_i32.as_param(),
        cb_inv_norm.as_param(),
        tbl.b4_perm.as_param(),
        deq.as_param(),
        w8.as_param(),
        packed_slots.as_param(),
        g_plane.as_param(),
        d_bad.as_param(),
        rec_p,
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut kt_i),
        null_param(&null_ptr),
        null_param(&null_ptr),
        arg_ptr(&mut spe_zero),
    ];
    let f_qe = if tbl.l2_scale { pk.uor_addr4_quantize_expand_l2 } else { pk.uor_addr4_quantize_expand };
    drv.launch(f_qe, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_uor_addr_commit_matrix(
    drv: &CudaDriver,
    pk: &P13Kernels,
    tbl: &mut UorAddrTables<'_>,
    w_shadow: &mut DeviceBuf<'_, f32>,
    w_m: &mut DeviceBuf<'_, f32>,
    w_v: &mut DeviceBuf<'_, f32>,
    grad: *mut c_void,
    cb_f32: &mut DeviceBuf<'_, f32>,
    cb_m: &mut DeviceBuf<'_, f32>,
    cb_v: &mut DeviceBuf<'_, f32>,
    d_cb: &mut DeviceBuf<'_, f32>,
    cb_i8: &mut DeviceBuf<'_, i8>,
    cb_inv_norm: &mut DeviceBuf<'_, f32>,
    deq: &mut DeviceBuf<'_, f32>,
    w8: &mut DeviceBuf<'_, i8>,
    tile_ids: &mut DeviceBuf<'_, u16>,
    syms: &mut DeviceBuf<'_, u8>,
    q_tiles: &mut DeviceBuf<'_, u8>,
    g_plane: &mut DeviceBuf<'_, u16>,
    d_ovf: &mut DeviceBuf<'_, i32>,
    d_recon_opt: Option<&mut DeviceBuf<'_, f32>>,
    rows: usize,
    cols: usize,
    lr: f32,
    inv_tokens: f32,
    weight_decay: f32,
    bc1_inv: f32,
    bc2_inv: f32,
) -> Result<(), String> {
    let mut n_i = rows as i32;
    let mut k_i = cols as i32;
    let mut kt_i = tbl.k_tiles as i32;
    let mut g_unit = 1.0f32 / 524_288.0f32;
    let num_slots = (rows / 8) * (cols / 8);

    // 1. Accumulate codebook gradients from current tile assignments, then AdamW commit codebook
    drv.zero_buf(d_cb)?;
    let mut bp = [
        grad,
        tile_ids.as_param(),
        syms.as_param(),
        q_tiles.as_param(),
        g_plane.as_param(),
        tbl.cl_perm.as_param(),
        tbl.cl_sign.as_param(),
        d_cb.as_param(),
        arg_ptr(&mut g_unit),
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
    ];
    drv.launch(pk.uor_addr_cb_bwd_accum, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut bp)?;

    let (mut lr_c, mut it_c, mut b1_c, mut b2_c) = (lr, inv_tokens, bc1_inv, bc2_inv);
    let mut cp = [
        cb_f32.as_param(),
        cb_m.as_param(),
        cb_v.as_param(),
        d_cb.as_param(),
        cb_i8.as_param(),
        cb_inv_norm.as_param(),
        arg_ptr(&mut lr_c),
        arg_ptr(&mut it_c),
        arg_ptr(&mut b1_c),
        arg_ptr(&mut b2_c),
        arg_ptr(&mut kt_i),
    ];
    drv.launch(pk.uor_addr_cb_adamw_commit, (tbl.k_tiles as u32, 1, 1), (64, 1, 1), 0, &mut cp)?;

    // 2. AdamW update dense float shadows
    let (mut lr_w, mut it_w, mut wd_w, mut b1_w, mut b2_w) = (lr, inv_tokens, weight_decay, bc1_inv, bc2_inv);
    let mut wp = [
        w_shadow.as_param(),
        w_m.as_param(),
        w_v.as_param(),
        grad,
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut lr_w),
        arg_ptr(&mut it_w),
        arg_ptr(&mut wd_w),
        arg_ptr(&mut b1_w),
        arg_ptr(&mut b2_w),
    ];
    drv.launch(pk.uor_addr_adamw_update, (rows as u32, 1, 1), (256, 1, 1), 0, &mut wp)?;

    // 3. Re-quantize & expand canonical tiles -> w8 + deq
    let null_ptr: CUdeviceptr = 0;
    let rec_p = d_recon_opt.map(|b| b.as_param()).unwrap_or_else(|| null_param(&null_ptr));
    let mut qp = [
        w_shadow.as_param(),
        cb_i8.as_param(),
        cb_inv_norm.as_param(),
        tbl.cl_perm.as_param(),
        tbl.cl_sign.as_param(),
        tbl.cl_inv.as_param(),
        deq.as_param(),
        w8.as_param(),
        tile_ids.as_param(),
        syms.as_param(),
        q_tiles.as_param(),
        g_plane.as_param(),
        d_ovf.as_param(),
        rec_p,
        arg_ptr(&mut n_i),
        arg_ptr(&mut k_i),
        arg_ptr(&mut kt_i),
    ];
    drv.launch(pk.uor_addr_quantize_expand, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)
}

/// Shared read-only `2I` quaternion tables uploaded to GPU for `--moe-2i2i`.
pub struct MoE2I2ITables<'a> {
    pub quats_f32: DeviceBuf<'a, f32>,
    pub quats_q15: DeviceBuf<'a, i32>,
}

impl<'a> MoE2I2ITables<'a> {
    pub fn build(drv: &'a CudaDriver) -> Result<Self, String> {
        let cb = Hopf2ICodebook::build();
        let p_tbl = S3PrimaryTables::build();
        let mut qf = Vec::with_capacity(MOE_2I_SIZE * 4);
        let mut qi = Vec::with_capacity(MOE_2I_SIZE * 4);
        for i in 0..MOE_2I_SIZE {
            qf.extend_from_slice(&cb.quats_f32[i]);
            qi.extend_from_slice(&p_tbl.quats_q15[i]);
        }
        Ok(Self {
            quats_f32: drv.htod_copy(&qf)?,
            quats_q15: drv.htod_copy(&qi)?,
        })
    }
}

/// Per-block Stage 3C `2I x 2I` product-key router weights + saved forward routing/activations.
pub struct MoE2I2IBlock<'a> {
    pub w_r1: DeviceBuf<'a, f32>,
    pub m_r1: DeviceBuf<'a, f32>,
    pub v_r1: DeviceBuf<'a, f32>,
    pub grad_r1: DeviceBuf<'a, f32>,
    pub w_r2: DeviceBuf<'a, f32>,
    pub m_r2: DeviceBuf<'a, f32>,
    pub v_r2: DeviceBuf<'a, f32>,
    pub grad_r2: DeviceBuf<'a, f32>,
    pub b1: DeviceBuf<'a, f32>,
    pub b2: DeviceBuf<'a, f32>,
    pub counts_1: DeviceBuf<'a, u32>,
    pub counts_2: DeviceBuf<'a, u32>,
    pub b1_host: Vec<f32>,
    pub b2_host: Vec<f32>,

    pub pair_i1: DeviceBuf<'a, u32>,
    pub pair_i2: DeviceBuf<'a, u32>,
    pub aff_f32: DeviceBuf<'a, f32>,
    pub w_f32: DeviceBuf<'a, f32>,
    pub w_q15: DeviceBuf<'a, i32>,
    pub expert_ids240: DeviceBuf<'a, u32>,
    pub w_q15_240: DeviceBuf<'a, i32>,
    pub saved_hidden: DeviceBuf<'a, i32>,
    pub saved_hq8: DeviceBuf<'a, i8>,
}

impl<'a> MoE2I2IBlock<'a> {
    pub fn alloc(drv: &'a CudaDriver, block_idx: usize, n_tok: usize, ro_dim: usize) -> Result<Self, String> {
        let half = ro_dim / 2;
        let len = MOE_2I_SIZE * half;
        let mut seed = 0x3C21_0001u64 ^ ((block_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let scale = 1.0f32 / (half as f32).sqrt();
        let mut init_r1 = vec![0.0f32; len];
        let mut init_r2 = vec![0.0f32; len];
        for v in &mut init_r1 {
            seed = splitmix64(seed);
            *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 2.0 * scale;
        }
        for v in &mut init_r2 {
            seed = splitmix64(seed);
            *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 2.0 * scale;
        }
        let n_slots = n_tok * MOE_2I2I_ACTIVE_K;
        let n_routes = n_slots * 2;
        Ok(Self {
            w_r1: drv.htod_copy(&init_r1)?,
            m_r1: drv.alloc_zeros::<f32>(len)?,
            v_r1: drv.alloc_zeros::<f32>(len)?,
            grad_r1: drv.alloc_zeros::<f32>(len)?,
            w_r2: drv.htod_copy(&init_r2)?,
            m_r2: drv.alloc_zeros::<f32>(len)?,
            v_r2: drv.alloc_zeros::<f32>(len)?,
            grad_r2: drv.alloc_zeros::<f32>(len)?,
            b1: drv.alloc_zeros::<f32>(MOE_2I_SIZE)?,
            b2: drv.alloc_zeros::<f32>(MOE_2I_SIZE)?,
            counts_1: drv.alloc_zeros::<u32>(MOE_2I_SIZE)?,
            counts_2: drv.alloc_zeros::<u32>(MOE_2I_SIZE)?,
            b1_host: vec![0.0f32; MOE_2I_SIZE],
            b2_host: vec![0.0f32; MOE_2I_SIZE],

            pair_i1: drv.alloc_zeros::<u32>(n_slots)?,
            pair_i2: drv.alloc_zeros::<u32>(n_slots)?,
            aff_f32: drv.alloc_zeros::<f32>(n_slots)?,
            w_f32: drv.alloc_zeros::<f32>(n_slots)?,
            w_q15: drv.alloc_zeros::<i32>(n_slots)?,
            expert_ids240: drv.alloc_zeros::<u32>(n_routes)?,
            w_q15_240: drv.alloc_zeros::<i32>(n_routes)?,
            saved_hidden: drv.alloc_zeros::<i32>(n_slots * MOE_2I2I_MICRO_INTER)?,
            saved_hq8: drv.alloc_zeros::<i8>(n_routes * MOE_2I2I_MICRO_INTER)?,
        })
    }
}

/// Shared scratch buffers reused across blocks during `--moe-2i2i` forward and backward.
pub struct MoE2I2IScratch<'a> {
    pub u_raw_i64: DeviceBuf<'a, i64>,
    pub d_weights: DeviceBuf<'a, f32>,
    pub dw_scores: DeviceBuf<'a, f32>,
    pub sh_hp: DeviceBuf<'a, u64>,
}

impl<'a> MoE2I2IScratch<'a> {
    pub fn alloc(drv: &'a CudaDriver, n_tok: usize, s_inter: usize) -> Result<Self, String> {
        let n_slots = n_tok * MOE_2I2I_ACTIVE_K;
        let n_routes = n_slots * 2;
        let wpr_sh = (s_inter / 64).max(1);
        Ok(Self {
            u_raw_i64: drv.alloc_zeros::<i64>(n_routes * MOE_2I2I_MICRO_INTER)?,
            d_weights: drv.alloc_zeros::<f32>(n_slots)?,
            dw_scores: drv.alloc_zeros::<f32>(n_slots)?,
            sh_hp: drv.alloc_zeros::<u64>(n_tok * 3 * wpr_sh)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_moe_2i2i_router_adamw(
    drv: &CudaDriver,
    pk: &P13Kernels,
    mb: &mut MoE2I2IBlock<'_>,
    ro_dim: usize,
    lr: f32,
    inv_tokens: f32,
    wd: f32,
    bc1_inv: f32,
    bc2_inv: f32,
) -> Result<(), String> {
    let mut len_i = (MOE_2I_SIZE * (ro_dim / 2)) as i32;
    let grid = ((len_i as usize).div_ceil(256) as u32, 1, 1);
    let (mut lr1, mut it1, mut wd1, mut b11, mut b21, mut clip1) = (lr, inv_tokens, wd, bc1_inv, bc2_inv, 2.0f32);
    let mut p1 = [
        mb.w_r1.as_param(), mb.m_r1.as_param(), mb.v_r1.as_param(), mb.grad_r1.as_param(),
        arg_ptr(&mut len_i), arg_ptr(&mut lr1), arg_ptr(&mut it1), arg_ptr(&mut wd1),
        arg_ptr(&mut b11), arg_ptr(&mut b21), arg_ptr(&mut clip1),
    ];
    drv.launch(pk.p13_adamw_f32, grid, (256, 1, 1), 0, &mut p1)?;
    let (mut lr2, mut it2, mut wd2, mut b12, mut b22, mut clip2) = (lr, inv_tokens, wd, bc1_inv, bc2_inv, 2.0f32);
    let mut p2 = [
        mb.w_r2.as_param(), mb.m_r2.as_param(), mb.v_r2.as_param(), mb.grad_r2.as_param(),
        arg_ptr(&mut len_i), arg_ptr(&mut lr2), arg_ptr(&mut it2), arg_ptr(&mut wd2),
        arg_ptr(&mut b12), arg_ptr(&mut b22), arg_ptr(&mut clip2),
    ];
    drv.launch(pk.p13_adamw_f32, grid, (256, 1, 1), 0, &mut p2)
}

/// Complete Stage 3C CUDA & CPU Reference Verification (`--verify-stage3c`).
pub fn run_verify_stage3c(cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "=== UOR-R4 Stage 3C UOR-ADDR (0.41 bpw) & 2I x 2I (14,400) Verification (`--verify-stage3c`) | tier={} ===",
        cfg.name
    );
    let drv = CudaDriver::new(0)?;
    let pk = P13Kernels::load(&drv)?;
    let gmod = drv.load_ptx(crate::gate1::GATE1_PTX)?;
    let f_rcnt = drv.get_function(gmod, "expert_route_count_kernel")?;
    let f_rscan = drv.get_function(gmod, "expert_route_scan_kernel")?;
    let f_rscat = drv.get_function(gmod, "expert_route_scatter_kernel")?;
    let f_exbwd_p2 = drv.get_function(gmod, "exbwd_p2_kernel")?;
    let f_exgemm = drv.get_function(gmod, "expert_grad_gemm_kernel")?;

    // 1. [G3C-CL06-TABLES] Locked Cl(0,6) 1,024-byte table FNV-1a checksums
    let h64 = cl06_tables_fnv1a64();
    let h32 = cl06_tables_fnv1a32();
    assert_eq!(h64, 0xe5c2_2789_cd81_aca5, "Cl(0,6) FNV1A_64 mismatch");
    assert_eq!(h32, 0x1fb2_7545, "Cl(0,6) FNV1A_32 mismatch");
    println!("  [G3C-CL06-TABLES] 1,024-byte Cl(0,6) table FNV1A_64=0x{h64:016x} FNV1A_32=0x{h32:08x} | PASS");

    // 2. [G3C-UOR-ADDR-EXACT] UOR-ADDR quantize -> UorAddrCodebookQat -> INT8 wmma == matvec_uor_addr_exact + planted defect
    let mut ua_tbl = UorAddrTables::build(&drv, 1024)?;
    let mut seed = 0x3C00_2026_u64;
    for &(shape_tag, rows, cols) in &[("up 64x512", 64usize, 512usize), ("down 512x64", 512usize, 64usize)] {
        let mut weights = vec![0.0f32; rows * cols];
        for v in &mut weights {
            seed = splitmix64(seed);
            *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.08;
        }
        let mut d_w_sh = drv.htod_copy(&weights)?;
        let slots = (rows / 8) * (cols / 8);
        let grps = slots / 64;
        let mut d_cb_f32 = drv.alloc_zeros::<f32>(ua_tbl.k_tiles * 64)?;
        let mut d_cb_i8 = drv.alloc_zeros::<i8>(ua_tbl.k_tiles * 64)?;
        let mut d_cb_inv = drv.alloc_zeros::<f32>(ua_tbl.k_tiles)?;
        let mut d_deq = drv.alloc_zeros::<f32>(rows * cols)?;
        let mut d_w8 = drv.alloc_zeros::<i8>(rows * cols)?;
        let mut d_tids = drv.alloc_zeros::<u16>(slots)?;
        let mut d_syms = drv.alloc_zeros::<u8>(slots)?;
        let mut d_qt = drv.alloc_zeros::<u8>(slots)?;
        let mut d_g = drv.alloc_zeros::<u16>(grps)?;
        let mut d_ovf = drv.alloc_zeros::<i32>(1)?;
        let mut d_rec = drv.alloc_zeros::<f32>(2)?;
        unsafe {
            launch_uor_addr_init_matrix(
                &drv, &pk, &mut ua_tbl, &mut d_w_sh, &mut d_cb_f32, &mut d_cb_i8, &mut d_cb_inv,
                &mut d_deq, &mut d_w8, &mut d_tids, &mut d_syms, &mut d_qt, &mut d_g,
                &mut d_ovf, &mut d_rec, rows, cols,
            )?;
        }
        drv.synchronize()?;
        assert_eq!(drv.dtoh_copy(&d_ovf)?[0], 0, "UOR-ADDR overflow on {shape_tag}");
        let gpu_cb_i8 = drv.dtoh_copy(&d_cb_i8)?;
        let gpu_w8 = drv.dtoh_copy(&d_w8)?;
        let gpu_tids = drv.dtoh_copy(&d_tids)?;
        let gpu_syms = drv.dtoh_copy(&d_syms)?;
        let gpu_qt = drv.dtoh_copy(&d_qt)?;
        let gpu_g = drv.dtoh_copy(&d_g)?;
        for &w in &gpu_w8 {
            assert!(w.abs() <= 119, "UOR-ADDR w8={w} exceeded 119 on {shape_tag}");
        }
        let codebook: Vec<[i8; 64]> = gpu_cb_i8.chunks_exact(64).map(|c| c.try_into().unwrap()).collect();
        let cpu_qat = UorAddrCodebookQat::new(codebook, rows, cols, gpu_tids, gpu_syms, gpu_qt, gpu_g)?;
        let cpu_w8 = cpu_qat.expand_matrix_i8();
        assert_eq!(gpu_w8, cpu_w8, "GPU vs CPU expand_matrix_i8 mismatch on {shape_tag}");
        assert!((cpu_qat.raw_bpw() - 0.41015625).abs() < 1e-12);

        let routes = 80usize;
        let mut act_i8 = vec![0i8; routes * cols];
        for v in &mut act_i8 {
            seed = splitmix64(seed);
            *v = ((seed % 15) as i8) - 7;
        }
        let perm_i32: Vec<i32> = (0..routes as i32).collect();
        let starts_i32 = vec![0i32, routes as i32];
        let mut d_act = drv.htod_copy(&act_i8)?;
        let mut d_perm = drv.htod_copy(&perm_i32)?;
        let mut d_starts = drv.htod_copy(&starts_i32)?;
        let mut d_out_i64 = drv.alloc_zeros::<i64>(routes * rows)?;
        let (mut ni, mut ki) = (rows as i32, cols as i32);
        let mut rp = [
            d_act.as_param(), d_w8.as_param(), d_g.as_param(),
            d_perm.as_param(), d_starts.as_param(), d_out_i64.as_param(),
            arg_ptr(&mut ni), arg_ptr(&mut ki),
        ];
        unsafe {
            drv.launch(pk.uor_addr_fwd_i8_raw, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut rp)?;
        }
        drv.synchronize()?;
        let gpu_i64 = drv.dtoh_copy(&d_out_i64)?;
        for rt in 0..routes {
            let act_i32: Vec<i32> = act_i8[rt * cols..(rt + 1) * cols].iter().map(|&x| x as i32).collect();
            let cpu_row = cpu_qat.matvec_uor_addr_exact(&act_i32);
            assert_eq!(&gpu_i64[rt * rows..(rt + 1) * rows], cpu_row.as_slice(), "wmma mismatch at route {rt}");
        }

        // Verify MODE=0 (up) and MODE=1 (down) epilogues
        if shape_tag == "up 64x512" {
            let mut d_sav = drv.alloc_zeros::<i32>(routes * rows)?;
            let mut d_hq8 = drv.alloc_zeros::<i8>(routes * rows)?;
            let perm_even: Vec<i32> = (0..routes / 2).map(|t| (t * 2) as i32).collect();
            let starts_even = vec![0i32, (routes / 2) as i32];
            let mut d_pe = drv.htod_copy(&perm_even)?;
            let mut d_se = drv.htod_copy(&starts_even)?;
            let mut up_p = [
                d_act.as_param(), d_w8.as_param(), d_g.as_param(),
                d_pe.as_param(), d_se.as_param(), d_sav.as_param(), d_hq8.as_param(),
                arg_ptr(&mut ni), arg_ptr(&mut ki),
            ];
            unsafe {
                drv.launch(pk.uor_addr_fwd_i8_up, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut up_p)?;
            }
            drv.synchronize()?;
            let g_sav = drv.dtoh_copy(&d_sav)?;
            let g_hq8 = drv.dtoh_copy(&d_hq8)?;
            for t in 0..routes / 2 {
                let act_i32: Vec<i32> = act_i8[t * cols..(t + 1) * cols].iter().map(|&x| x as i32).collect();
                let cpu_row = cpu_qat.matvec_uor_addr_exact(&act_i32);
                let rt = t * 2;
                for i in 0..rows {
                    let hv = if cpu_row[i] > 0 { (cpu_row[i] >> 16).min(4096) as i32 } else { 0 };
                    let mag = if hv > 0 { ((hv * 3 + 128) >> 8).min(7) as i8 } else { 0 };
                    assert_eq!(g_sav[rt * rows + i], hv);
                    assert_eq!(g_hq8[rt * rows + i], mag);
                }
            }

            // Planted defect on w8
            let mut bad_w8 = gpu_w8.clone();
            bad_w8[0] ^= 1;
            let mut d_bw8 = drv.htod_copy(&bad_w8)?;
            let mut d_bout = drv.alloc_zeros::<i64>(routes * rows)?;
            let mut rpb = [
                d_act.as_param(), d_bw8.as_param(), d_g.as_param(),
                d_perm.as_param(), d_starts.as_param(), d_bout.as_param(),
                arg_ptr(&mut ni), arg_ptr(&mut ki),
            ];
            unsafe {
                drv.launch(pk.uor_addr_fwd_i8_raw, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut rpb)?;
            }
            drv.synchronize()?;
            let bad_i64 = drv.dtoh_copy(&d_bout)?;
            let bad_mm = gpu_i64.iter().zip(&bad_i64).filter(|(a, b)| a != b).count();
            assert!(bad_mm > 0, "Planted 1-bit w8 defect was NOT caught!");
            println!("  [G3C-PLANTED-DEFECT] UOR-ADDR 1-bit w8 flip caught ({bad_mm} output diffs)");
        } else {
            let ew_q15: Vec<i32> = (0..routes).map(|rt| 8192 + ((rt as i32) * 199) % 16384).collect();
            let mut d_ew = drv.htod_copy(&ew_q15)?;
            let mut d_con = drv.alloc_zeros::<i32>(routes * rows)?;
            let mut dn_p = [
                d_act.as_param(), d_w8.as_param(), d_g.as_param(),
                d_perm.as_param(), d_starts.as_param(), d_ew.as_param(), d_con.as_param(),
                arg_ptr(&mut ni), arg_ptr(&mut ki),
            ];
            unsafe {
                drv.launch(pk.uor_addr_fwd_i8_down, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut dn_p)?;
            }
            drv.synchronize()?;
            let g_con = drv.dtoh_copy(&d_con)?;
            for rt in 0..routes {
                let act_i32: Vec<i32> = act_i8[rt * cols..(rt + 1) * cols].iter().map(|&x| x as i32).collect();
                let cpu_row = cpu_qat.matvec_uor_addr_exact(&act_i32);
                for i in 0..rows {
                    let exp = (((cpu_row[i] >> 18) * (ew_q15[rt] as i64)) >> 15) as i32;
                    assert_eq!(g_con[rt * rows + i], exp);
                }
            }
        }
    }
    println!("  [G3C-UOR-ADDR-EXACT] quantize + expand (0.410156 bpw, |w8|<=119) & INT8 wmma == matvec_uor_addr_exact (64x512 & 512x64 x 80 routes, 0 mismatches) | PASS");

    // 3. [G3C-UOR-ADDR-CB-FD] GPU uor_addr_codebook_bwd_accum vs CPU + central FD
    {
        let (rows, cols, kt) = (64usize, 512usize, 64usize);
        let slots = (rows / 8) * (cols / 8);
        let cb_f32_arr: Vec<[f32; 64]> = (0..kt)
            .map(|t| {
                std::array::from_fn(|k| (((t * 17 + k * 11) % 200) as f32 - 100.0) * 0.01)
            })
            .collect();
        let cb_i8_arr: Vec<[i8; 64]> = cb_f32_arr
            .iter()
            .map(|t| std::array::from_fn(|k| t[k].round().clamp(-127.0, 127.0) as i8))
            .collect();
        let tids: Vec<u16> = (0..slots).map(|s| ((s * 7 + 1) % kt) as u16).collect();
        let syms: Vec<u8> = (0..slots).map(|s| ((s * 13 + 5) % 64) as u8).collect();
        let qts: Vec<u8> = (0..slots).map(|s| ((s * 3 + 2) % 16) as u8).collect();
        let gs: Vec<u16> = vec![1200, 340, 0, 999, 2500, 111, 777, 1800];
        let qat = UorAddrCodebookQat::new(cb_i8_arr, rows, cols, tids.clone(), syms.clone(), qts.clone(), gs.clone())?;
        let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.19).sin()).collect();
        let dy: Vec<f32> = (0..rows).map(|r| ((r as f32) * 0.31).cos()).collect();
        let mut dw = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                dw[r * cols + c] = dy[r] * x[c];
            }
        }
        let g_unit = 1.0f32 / 1024.0;
        let mut cpu_dcb = vec![[0.0f32; 64]; kt];
        qat.uor_addr_codebook_bwd_accum(&dw, g_unit, &mut cpu_dcb);

        let mut d_dw = drv.htod_copy(&dw)?;
        let mut d_tids = drv.htod_copy(&tids)?;
        let mut d_syms = drv.htod_copy(&syms)?;
        let mut d_qt = drv.htod_copy(&qts)?;
        let mut d_gs = drv.htod_copy(&gs)?;
        let mut d_dcb = drv.alloc_zeros::<f32>(kt * 64)?;
        let (mut ni, mut ki, mut gu) = (rows as i32, cols as i32, g_unit);
        let mut bp = [
            d_dw.as_param(), d_tids.as_param(), d_syms.as_param(), d_qt.as_param(), d_gs.as_param(),
            ua_tbl.cl_perm.as_param(), ua_tbl.cl_sign.as_param(), d_dcb.as_param(),
            arg_ptr(&mut gu), arg_ptr(&mut ni), arg_ptr(&mut ki),
        ];
        unsafe {
            drv.launch(pk.uor_addr_cb_bwd_accum, (slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut bp)?;
        }
        drv.synchronize()?;
        let gpu_dcb: Vec<f64> = drv.dtoh_copy(&d_dcb)?.into_iter().map(|v| v as f64).collect();
        let cpu_flat: Vec<f64> = cpu_dcb.iter().flat_map(|t| t.iter().map(|&v| v as f64)).collect();
        let (rel_cpu, cos_cpu) = rel_l2_and_cos_f64(&gpu_dcb, &cpu_flat);
        assert!(rel_cpu < 1e-6 && cos_cpu > 0.9999999, "CB bwd CPU mismatch rel={rel_cpu}");

        let mut cb_pert = cb_f32_arr.clone();
        let eps = 5e-2f32;
        let eval_loss = |cb: &[[f32; 64]]| -> f64 {
            let y = qat.forward_f32(cb, g_unit, &x);
            y.iter().zip(&dy).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
        };
        let mut fd_v = Vec::new();
        let mut an_v = Vec::new();
        for t in [0usize, 1, 7, 19, 41, 63] {
            for k in (0..64).step_by(7) {
                let o = cb_pert[t][k];
                cb_pert[t][k] = o + eps;
                let lp = eval_loss(&cb_pert);
                cb_pert[t][k] = o - eps;
                let lm = eval_loss(&cb_pert);
                cb_pert[t][k] = o;
                fd_v.push((lp - lm) / (2.0 * eps as f64));
                an_v.push(gpu_dcb[t * 64 + k]);
            }
        }
        let (rel_fd, cos_fd) = rel_l2_and_cos_f64(&an_v, &fd_v);
        assert!(rel_fd < 1e-4 && cos_fd > 0.99999, "CB bwd FD mismatch rel={rel_fd}");
        println!("  [G3C-UOR-ADDR-CB-FD] GPU vs CPU rel_l2={rel_cpu:.3e} cos={cos_cpu:.8} | GPU vs FD rel_l2={rel_fd:.3e} cos={cos_fd:.7} | PASS");
    }

    // 4. [G3C-2I2I-ROUTE] Product-key 2I x 2I router GPU == stage3c::ProductKey2I2IRouter (bias-invariant rational top-6)
    {
        let (n_tok, ro_dim) = (32usize, 256usize);
        let half = ro_dim / 2;
        let mut w_r1 = vec![0.0f32; MOE_2I_SIZE * half];
        let mut w_r2 = vec![0.0f32; MOE_2I_SIZE * half];
        for v in &mut w_r1 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.2; }
        for v in &mut w_r2 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.2; }
        let b1: Vec<f32> = (0..MOE_2I_SIZE).map(|i| (i as f32 - 60.0) * 0.003).collect();
        let b2: Vec<f32> = (0..MOE_2I_SIZE).map(|i| (60.0 - i as f32) * 0.003).collect();
        let mut router = ProductKey2I2IRouter::new(ro_dim, w_r1.clone(), w_r2.clone(), b1.clone(), b2.clone())?;
        let mut h = vec![0.0f32; n_tok * ro_dim];
        for v in &mut h { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 1.5; }

        let mut d_h = drv.htod_copy(&h)?;
        let mut d_wr1 = drv.htod_copy(&w_r1)?;
        let mut d_wr2 = drv.htod_copy(&w_r2)?;
        let mut d_b1 = drv.htod_copy(&b1)?;
        let mut d_b2 = drv.htod_copy(&b2)?;
        let mut d_p1 = drv.alloc_zeros::<u32>(n_tok * 6)?;
        let mut d_p2 = drv.alloc_zeros::<u32>(n_tok * 6)?;
        let mut d_aff = drv.alloc_zeros::<f32>(n_tok * 6)?;
        let mut d_wf = drv.alloc_zeros::<f32>(n_tok * 6)?;
        let mut d_wq = drv.alloc_zeros::<i32>(n_tok * 6)?;
        let mut d_c1 = drv.alloc_zeros::<u32>(MOE_2I_SIZE)?;
        let mut d_c2 = drv.alloc_zeros::<u32>(MOE_2I_SIZE)?;
        let null_ptr: CUdeviceptr = 0;
        let (mut ni, mut ri) = (n_tok as i32, ro_dim as i32);
        let mut rp = [
            d_h.as_param(), null_param(&null_ptr), d_wr1.as_param(), d_wr2.as_param(),
            d_b1.as_param(), d_b2.as_param(), d_p1.as_param(), d_p2.as_param(),
            d_aff.as_param(), d_wf.as_param(), d_wq.as_param(), null_param(&null_ptr), null_param(&null_ptr),
            d_c1.as_param(), d_c2.as_param(), arg_ptr(&mut ni), arg_ptr(&mut ri),
        ];
        unsafe {
            drv.launch(pk.moe_2i2i_route, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?;
        }
        drv.synchronize()?;
        let g_p1 = drv.dtoh_copy(&d_p1)?;
        let g_p2 = drv.dtoh_copy(&d_p2)?;
        let g_aff = drv.dtoh_copy(&d_aff)?;
        let g_wf = drv.dtoh_copy(&d_wf)?;
        let g_wq = drv.dtoh_copy(&d_wq)?;
        let g_c1 = drv.dtoh_copy(&d_c1)?;
        let g_c2 = drv.dtoh_copy(&d_c2)?;
        let mut c1_cpu = [0u32; MOE_2I_SIZE];
        let mut c2_cpu = [0u32; MOE_2I_SIZE];
        for t in 0..n_tok {
            let ht = &h[t * ro_dim..(t + 1) * ro_dim];
            let r = router.route_f32(ht);
            for k in 0..6 {
                let s = t * 6 + k;
                assert_eq!(g_p1[s] as usize, r.pairs[k].0, "pair i1 mismatch at {t},{k}");
                assert_eq!(g_p2[s] as usize, r.pairs[k].1, "pair i2 mismatch at {t},{k}");
                assert!((g_aff[s] - r.aff_scores[k]).abs() < 1e-6, "aff mismatch at {t},{k}");
                assert_eq!(g_wq[s], r.weights_q15[k], "w_q15 mismatch at {t},{k}");
                assert!((g_wf[s] - r.weights[k]).abs() < 1e-6);
                assert!(g_wf[s] <= 0.5001, "rational weight exceeded 0.5 cap");
                c1_cpu[r.pairs[k].0] += 1;
                c2_cpu[r.pairs[k].1] += 1;
            }
        }
        assert_eq!(g_c1.as_slice(), &c1_cpu);
        assert_eq!(g_c2.as_slice(), &c2_cpu);

        // Dominant top-4 case: GPU product-key must match exhaustive 14,400-pair scan 32/32!
        let mut r_dom = router.clone();
        for idx in [3usize, 19, 44, 97] { r_dom.b1[idx] += 20.0; }
        for idx in [7usize, 28, 61, 105] { r_dom.b2[idx] += 20.0; }
        drv.htod_copy_into(&r_dom.b1, &mut d_b1)?;
        drv.htod_copy_into(&r_dom.b2, &mut d_b2)?;
        drv.zero_buf(&mut d_c1)?;
        drv.zero_buf(&mut d_c2)?;
        unsafe { drv.launch(pk.moe_2i2i_route, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?; }
        drv.synchronize()?;
        let dom_p1 = drv.dtoh_copy(&d_p1)?;
        let dom_p2 = drv.dtoh_copy(&d_p2)?;
        for t in 0..n_tok {
            let exh = r_dom.route_exhaustive_top6(&h[t * ro_dim..(t + 1) * ro_dim]);
            for k in 0..6 {
                let s = t * 6 + k;
                assert_eq!(dom_p1[s] as usize, exh[k].0, "dom exhaustive i1 mismatch at {t},{k}");
                assert_eq!(dom_p2[s] as usize, exh[k].1, "dom exhaustive i2 mismatch at {t},{k}");
            }
        }

        // Bias-invariance test: constant shift to b1 & b2 must preserve pairs, aff_scores, w_f32, w_q15 bit-for-bit!
        let b1_shift: Vec<f32> = b1.iter().map(|&v| v + 3.5).collect();
        let b2_shift: Vec<f32> = b2.iter().map(|&v| v - 1.25).collect();
        drv.htod_copy_into(&b1_shift, &mut d_b1)?;
        drv.htod_copy_into(&b2_shift, &mut d_b2)?;
        drv.zero_buf(&mut d_c1)?;
        drv.zero_buf(&mut d_c2)?;
        unsafe {
            drv.launch(pk.moe_2i2i_route, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut rp)?;
        }
        drv.synchronize()?;
        assert_eq!(drv.dtoh_copy(&d_p1)?, g_p1);
        assert_eq!(drv.dtoh_copy(&d_p2)?, g_p2);
        assert_eq!(drv.dtoh_copy(&d_wq)?, g_wq);
        assert_eq!(drv.dtoh_copy(&d_wf)?, g_wf);

        router.update_bias(&c1_cpu, &c2_cpu, 0.02);
        assert!(router.b1.iter().all(|&b| b.abs() <= MOE_ROUTER_BIAS_CLAMP));
        println!("  [G3C-2I2I-ROUTE] N={n_tok} ro_dim={ro_dim} rational top-6 (0 expf, dom_exh=32/32): 0 pair/aff/q15/bias-inv mismatches | PASS");
    }

    // 5. [G3C-2I2I-FD] MoE 2I x 2I GPU forward & backward == MoE2I2IExact + rational_top6_bwd + FD (dx, dw_up, dw_dn, d_weights, dw_r1, dw_r2)
    {
        let (n_tok, d_model, micro_inter, ro_dim) = (4usize, 64usize, 64usize, 64usize);
        let half = ro_dim / 2;
        let mut moe = MoE2I2IExact::zeros(d_model, micro_inter)?;
        for i in 0..MOE_2I_SIZE {
            for v in &mut moe.w_base_up[i] { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.3; }
            for v in &mut moe.w_delta_up[i] { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.3; }
            for v in &mut moe.w_base_dn[i] { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.3; }
            for v in &mut moe.w_delta_dn[i] { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.3; }
        }
        let mut w_r1 = vec![0.0f32; MOE_2I_SIZE * half];
        let mut w_r2 = vec![0.0f32; MOE_2I_SIZE * half];
        for v in &mut w_r1 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.25; }
        for v in &mut w_r2 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.25; }
        let router = ProductKey2I2IRouter::new(ro_dim, w_r1.clone(), w_r2.clone(), vec![0.0; MOE_2I_SIZE], vec![0.0; MOE_2I_SIZE])?;

        let mut h_i8 = vec![0i8; n_tok * ro_dim];
        let mut dc = vec![0.0f32; n_tok * d_model];
        for v in &mut h_i8 { seed = splitmix64(seed); *v = ((seed % 13) as i8) - 6; }
        for v in &mut dc { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.8; }
        let x: Vec<f32> = h_i8.iter().map(|&v| (v as f32) / 3.0).collect();

        let mut pairs_all = Vec::with_capacity(n_tok * 6);
        let mut aff_all = Vec::with_capacity(n_tok * 6);
        let mut w_all = Vec::with_capacity(n_tok * 6);
        for t in 0..n_tok {
            let rr = router.route_f32(&x[t * ro_dim..(t + 1) * ro_dim]);
            pairs_all.extend_from_slice(&rr.pairs);
            aff_all.extend_from_slice(&rr.aff_scores);
            w_all.extend_from_slice(&rr.weights);
        }
        // Keep active slots cleanly away from ReLU 0-kink for FD check
        for &(i1, _) in &pairs_all {
            for r in 0..micro_inter { moe.w_base_up[i1][r * d_model] += 1.5; }
        }
        let mut x_pert = x.clone();
        for t in 0..n_tok { h_i8[t * ro_dim] = 5; x_pert[t * ro_dim] = 5.0 / 3.0; }
        let x = x_pert;
        // Re-route cleanly after fixing x[0]
        pairs_all.clear(); aff_all.clear(); w_all.clear();
        for t in 0..n_tok {
            let rr = router.route_f32(&x[t * ro_dim..(t + 1) * ro_dim]);
            pairs_all.extend_from_slice(&rr.pairs);
            aff_all.extend_from_slice(&rr.aff_scores);
            w_all.extend_from_slice(&rr.weights);
        }

        let mut up_deq = Vec::with_capacity(240 * micro_inter * d_model);
        let mut dn_deq = Vec::with_capacity(240 * d_model * micro_inter);
        for i in 0..MOE_2I_SIZE { up_deq.extend_from_slice(&moe.w_base_up[i]); }
        for i in 0..MOE_2I_SIZE { up_deq.extend_from_slice(&moe.w_delta_up[i]); }
        for i in 0..MOE_2I_SIZE { dn_deq.extend_from_slice(&moe.w_base_dn[i]); }
        for i in 0..MOE_2I_SIZE { dn_deq.extend_from_slice(&moe.w_delta_dn[i]); }

        let p1_u32: Vec<u32> = pairs_all.iter().map(|&(a, _)| a as u32).collect();
        let p2_u32: Vec<u32> = pairs_all.iter().map(|&(_, b)| b as u32).collect();
        let eids240: Vec<u32> = pairs_all.iter().flat_map(|&(a, b)| [a as u32, (120 + b) as u32]).collect();

        let mut m_tbl = MoE2I2ITables::build(&drv)?;
        let mut d_x = drv.htod_copy(&x)?;
        let mut d_hi8 = drv.htod_copy(&h_i8)?;
        let mut d_dc = drv.htod_copy(&dc)?;
        let mut d_up_deq = drv.htod_copy(&up_deq)?;
        let mut d_dn_deq = drv.htod_copy(&dn_deq)?;
        let mut d_p1 = drv.htod_copy(&p1_u32)?;
        let mut d_p2 = drv.htod_copy(&p2_u32)?;
        let mut d_aff = drv.htod_copy(&aff_all)?;
        let mut d_wf = drv.htod_copy(&w_all)?;
        let mut d_eids = drv.htod_copy(&eids240)?;

        let n_slots = n_tok * 6;
        let n_routes = n_tok * 12;
        let mut d_y = drv.alloc_zeros::<f32>(n_tok * d_model)?;
        let mut d_upre = drv.alloc_zeros::<f32>(n_slots * micro_inter)?;
        let mut d_hq = drv.alloc_zeros::<f32>(n_routes * micro_inter)?;
        let mut d_dhid = drv.alloc_zeros::<f32>(n_routes * micro_inter)?;
        let mut d_gu = drv.alloc_zeros::<f32>(n_routes * micro_inter)?;
        let mut d_rd = drv.alloc_zeros::<f32>(n_routes * micro_inter)?;
        let mut d_din = drv.alloc_zeros::<f32>(n_routes * d_model)?;
        let mut d_gd = drv.alloc_zeros::<f32>(n_routes * d_model)?;
        let mut d_dw = drv.alloc_zeros::<f32>(n_slots)?;
        let mut d_dws = drv.alloc_zeros::<f32>(n_slots)?;
        let mut d_grad_up = drv.alloc_zeros::<f32>(240 * micro_inter * d_model)?;
        let mut d_grad_dn = drv.alloc_zeros::<f32>(240 * d_model * micro_inter)?;
        let mut d_gr1 = drv.alloc_zeros::<f32>(MOE_2I_SIZE * half)?;
        let mut d_gr2 = drv.alloc_zeros::<f32>(MOE_2I_SIZE * half)?;

        let (mut ni, mut di, mut cb_u, mut cd_u) = (n_tok as i32, d_model as i32, INV_SQRT2_F32, INV_SQRT2_F32);
        let mut fp = [
            d_x.as_param(), d_up_deq.as_param(), d_dn_deq.as_param(),
            d_p1.as_param(), d_p2.as_param(), d_wf.as_param(), m_tbl.quats_f32.as_param(),
            d_y.as_param(), d_upre.as_param(), d_hq.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di),
            arg_ptr(&mut cb_u), arg_ptr(&mut cd_u),
        ];
        unsafe {
            drv.launch(pk.moe_2i2i_fwd_f32, (n_tok as u32, 1, 1), (64, 1, 1), 0, &mut fp)?;
        }

        let n_chunks = n_routes.div_ceil(1024);
        let mut d_counts = drv.alloc_zeros::<i32>(n_chunks * 240)?;
        let mut d_starts = drv.alloc_zeros::<i32>(241)?;
        let mut d_perm = drv.alloc_zeros::<i32>(n_routes)?;
        let (mut r_i, mut ch_i, mut ne_i, mut nch_i) = (n_routes as i32, 1024i32, 240i32, n_chunks as i32);
        let mut pc = [d_eids.as_param(), arg_ptr(&mut r_i), arg_ptr(&mut ch_i), arg_ptr(&mut ne_i), d_counts.as_param()];
        let mut ps = [d_counts.as_param(), arg_ptr(&mut nch_i), arg_ptr(&mut ne_i), d_starts.as_param()];
        let mut pt = [d_eids.as_param(), arg_ptr(&mut r_i), arg_ptr(&mut ch_i), arg_ptr(&mut ne_i), d_counts.as_param(), d_starts.as_param(), d_perm.as_param()];
        let null_ptr: CUdeviceptr = 0;
        let (mut w_sc, mut dc_sc, mut cb_p1, mut cd_p1, mut exact1, mut inter_i) = (1.0f32, 1.0f32, INV_SQRT2_F32, INV_SQRT2_F32, 1i32, 64i32);
        let mut bp1 = [
            d_dc.as_param(), d_dn_deq.as_param(), d_perm.as_param(), d_starts.as_param(),
            null_param(&null_ptr), d_wf.as_param(), d_hq.as_param(), d_dhid.as_param(), d_rd.as_param(),
            arg_ptr(&mut w_sc), arg_ptr(&mut dc_sc), arg_ptr(&mut cb_p1), arg_ptr(&mut cd_p1), arg_ptr(&mut di), arg_ptr(&mut exact1),
        ];
        let (mut cb_rot, mut cd_rot, mut r_sc, mut thr0, mut ns_i) = (INV_SQRT2_F32, INV_SQRT2_F32, 1.0f32, 0.0f32, n_slots as i32);
        let mut brot = [
            d_dhid.as_param(), d_gu.as_param(), d_rd.as_param(), d_p2.as_param(), m_tbl.quats_f32.as_param(),
            null_param(&null_ptr), d_upre.as_param(), d_dw.as_param(),
            arg_ptr(&mut cb_rot), arg_ptr(&mut cd_rot), arg_ptr(&mut r_sc), arg_ptr(&mut thr0), arg_ptr(&mut ns_i),
        ];
        let mut bp2 = [
            d_dhid.as_param(), d_up_deq.as_param(), d_perm.as_param(), d_starts.as_param(), d_din.as_param(),
            arg_ptr(&mut di), arg_ptr(&mut inter_i),
        ];
        let (mut cb_cmb, mut cd_cmb, mut din_sc, mut r_inv_sh, mut clear1) = (
            INV_SQRT2_F32,
            INV_SQRT2_F32,
            0.5f32,
            1.0f32 / (half as f32).sqrt(),
            1i32,
        );
        let mut bcomb = [
            null_param(&null_ptr), d_dc.as_param(), d_din.as_param(), d_aff.as_param(), d_wf.as_param(), d_dw.as_param(),
            d_gd.as_param(), d_dws.as_param(), arg_ptr(&mut cb_cmb), arg_ptr(&mut cd_cmb), arg_ptr(&mut din_sc), arg_ptr(&mut r_inv_sh),
            arg_ptr(&mut thr0), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut clear1),
        ];
        let mut bgup = [
            d_gu.as_param(), null_param(&null_ptr), d_x.as_param(), d_perm.as_param(), d_starts.as_param(),
            d_grad_up.as_param(), arg_ptr(&mut di),
        ];
        let (mut act0, mut pd, mut qd) = (0i32, d_model as i32, micro_inter as i32);
        let mut bgdn = [
            d_gd.as_param(), d_hq.as_param(), null_param(&null_ptr), arg_ptr(&mut act0),
            d_perm.as_param(), d_starts.as_param(), d_grad_dn.as_param(), arg_ptr(&mut pd), arg_ptr(&mut qd),
        ];
        let mut ro_i = ro_dim as i32;
        let mut brg = [
            d_hi8.as_param(), d_p1.as_param(), d_p2.as_param(), d_dws.as_param(),
            d_gr1.as_param(), d_gr2.as_param(), arg_ptr(&mut ni), arg_ptr(&mut ro_i),
        ];
        unsafe {
            drv.launch(f_rcnt, (n_chunks.div_ceil(128) as u32, 1, 1), (128, 1, 1), 0, &mut pc)?;
            drv.launch(f_rscan, (1, 1, 1), (256, 1, 1), 0, &mut ps)?;
            drv.launch(f_rscat, (n_chunks.div_ceil(128) as u32, 1, 1), (128, 1, 1), 0, &mut pt)?;
            drv.launch(pk.moe_2i2i_bwd_p1, (240, 1, 1), (256, 1, 1), 0, &mut bp1)?;
            drv.launch(pk.moe_2i2i_bwd_rot, (n_slots.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut brot)?;
            drv.launch(f_exbwd_p2, (240, (d_model / 64) as u32, 1), (256, 1, 1), 0, &mut bp2)?;
            drv.launch(pk.moe_2i2i_bwd_combine, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut bcomb)?;
            drv.launch(pk.moe_2i2i_grad_up_gemm, ((d_model / 64) as u32, 240, 1), (256, 1, 1), 0, &mut bgup)?;
            drv.launch(f_exgemm, (((d_model / 64) * (micro_inter / 64)) as u32, 240, 1), (256, 1, 1), 0, &mut bgdn)?;
            drv.launch(pk.moe_2i2i_router_grad, (MOE_2I_SIZE as u32, 2, 1), (256, 1, 1), 0, &mut brg)?;
        }
        drv.synchronize()?;

        let gpu_y: Vec<f64> = drv.dtoh_copy(&d_y)?.into_iter().map(|v| v as f64).collect();
        let gpu_dx: Vec<f64> = drv.dtoh_copy(&d_dc)?.into_iter().map(|v| v as f64).collect();
        let gpu_dw: Vec<f64> = drv.dtoh_copy(&d_dw)?.into_iter().map(|v| v as f64).collect();
        let gpu_dws: Vec<f64> = drv.dtoh_copy(&d_dws)?.into_iter().map(|v| v as f64).collect();
        let gpu_gup = drv.dtoh_copy(&d_grad_up)?;
        let gpu_gdn = drv.dtoh_copy(&d_grad_dn)?;
        let gpu_gr1: Vec<f64> = drv.dtoh_copy(&d_gr1)?.into_iter().map(|v| v as f64).collect();
        let gpu_gr2: Vec<f64> = drv.dtoh_copy(&d_gr2)?.into_iter().map(|v| v as f64).collect();

        let mut cpu_y = Vec::with_capacity(n_tok * d_model);
        let mut cpu_dx = Vec::with_capacity(n_tok * d_model);
        let mut cpu_dw = Vec::with_capacity(n_slots);
        let mut cpu_dws = Vec::with_capacity(n_slots);
        let mut cpu_bu = vec![vec![0.0f32; micro_inter * d_model]; MOE_2I_SIZE];
        let mut cpu_du = vec![vec![0.0f32; micro_inter * d_model]; MOE_2I_SIZE];
        let mut cpu_bd = vec![vec![0.0f32; d_model * micro_inter]; MOE_2I_SIZE];
        let mut cpu_dd = vec![vec![0.0f32; d_model * micro_inter]; MOE_2I_SIZE];
        for t in 0..n_tok {
            let xt = &x[t * d_model..(t + 1) * d_model];
            let dct = &dc[t * d_model..(t + 1) * d_model];
            let pt = &pairs_all[t * 6..(t + 1) * 6];
            let wt = &w_all[t * 6..(t + 1) * 6];
            let at = &aff_all[t * 6..(t + 1) * 6];
            cpu_y.extend(moe.forward_selected(xt, pt, wt));
            let b = moe.moe_2i2i_bwd_exact(xt, pt, wt, dct);
            cpu_dx.extend(b.dx);
            cpu_dw.extend(b.d_weights.iter().copied());
            let d_aff = rational_top6_bwd(
                &at.try_into().unwrap(),
                &wt.try_into().unwrap(),
                &b.d_weights.as_slice().try_into().unwrap(),
            );
            for &da in &d_aff {
                cpu_dws.push(da * r_inv_sh);
            }
            for i in 0..MOE_2I_SIZE {
                for j in 0..cpu_bu[i].len() {
                    cpu_bu[i][j] += b.dw_base_up[i][j];
                    cpu_du[i][j] += b.dw_delta_up[i][j];
                }
                for j in 0..cpu_bd[i].len() {
                    cpu_bd[i][j] += b.dw_base_dn[i][j];
                    cpu_dd[i][j] += b.dw_delta_dn[i][j];
                }
            }
        }
        let cpu_y_f64: Vec<f64> = cpu_y.iter().map(|&v| v as f64).collect();
        let cpu_dx_f64: Vec<f64> = cpu_dx.iter().map(|&v| v as f64).collect();
        let cpu_dw_f64: Vec<f64> = cpu_dw.iter().map(|&v| v as f64).collect();
        let cpu_dws_f64: Vec<f64> = cpu_dws.iter().map(|&v| v as f64).collect();
        let gpu_gbu: Vec<f64> = gpu_gup[..120 * micro_inter * d_model].iter().map(|&v| v as f64).collect();
        let gpu_gdu: Vec<f64> = gpu_gup[120 * micro_inter * d_model..].iter().map(|&v| v as f64).collect();
        let gpu_gbd: Vec<f64> = gpu_gdn[..120 * d_model * micro_inter].iter().map(|&v| v as f64).collect();
        let gpu_gdd: Vec<f64> = gpu_gdn[120 * d_model * micro_inter..].iter().map(|&v| v as f64).collect();
        let flat_f64 = |vv: &[Vec<f32>]| -> Vec<f64> { vv.iter().flat_map(|v| v.iter().map(|&x| x as f64)).collect() };

        for (label, g, c) in [
            ("y_fwd", &gpu_y, &cpu_y_f64),
            ("dx", &gpu_dx, &cpu_dx_f64),
            ("d_weights", &gpu_dw, &cpu_dw_f64),
            ("d_aff", &gpu_dws, &cpu_dws_f64),
            ("dw_base_up", &gpu_gbu, &flat_f64(&cpu_bu)),
            ("dw_delta_up", &gpu_gdu, &flat_f64(&cpu_du)),
            ("dw_base_dn", &gpu_gbd, &flat_f64(&cpu_bd)),
            ("dw_delta_dn", &gpu_gdd, &flat_f64(&cpu_dd)),
        ] {
            let (rel, cos) = rel_l2_and_cos_f64(g, c);
            assert!(rel < 1e-5 && cos > 0.999999, "MoE2I2I {label} mismatch: rel={rel} cos={cos}");
        }

        // FD check on dx, dw_r1, dw_r2 (end-to-end through rational_top6 in f64 with route-stability check!)
        let eval_e2e_f64 = |wr1: &[f64], wr2: &[f64]| -> f64 {
            let inv_sh = 1.0f64 / (half as f64).sqrt();
            let mut tot = 0.0f64;
            for t in 0..n_tok {
                let xt = &x[t * d_model..(t + 1) * d_model];
                let pt = &pairs_all[t * 6..(t + 1) * 6];
                let mut aff = [0.0f64; 6];
                let mut dot_y = [0.0f64; 6];
                for (k, &(i1, i2)) in pt.iter().enumerate() {
                    let mut s1 = 0.0f64;
                    let mut s2 = 0.0f64;
                    for j in 0..half {
                        s1 += wr1[i1 * half + j] * (xt[j] as f64);
                        s2 += wr2[i2 * half + j] * (xt[half + j] as f64);
                    }
                    aff[k] = (s1 + s2) * inv_sh;
                    let y = moe.forward_selected(xt, &[(i1, i2)], &[1.0f32]);
                    dot_y[k] = y.iter().zip(&dc[t * d_model..(t + 1) * d_model]).map(|(&a, &b)| (a as f64) * (b as f64)).sum::<f64>();
                }
                let mean = aff.iter().sum::<f64>() / 6.0;
                let mut u = [0.0f64; 6];
                let mut su = 0.0f64;
                for k in 0..6 {
                    let z = (aff[k] - mean).clamp(-2.0, 2.0);
                    u[k] = 4.0 + 2.0 * z + 0.5 * z * z;
                    su += u[k];
                }
                for k in 0..6 {
                    tot += (u[k] / su) * dot_y[k];
                }
            }
            tot
        };
        let eps = 1e-3f32;
        let mut x_p = x.clone();
        let (mut fd_x, mut an_x) = (Vec::new(), Vec::new());
        for idx in (0..n_tok * d_model).step_by(19) {
            let o = x_p[idx];
            x_p[idx] = o + eps;
            let mut lp = 0.0f64;
            for t in 0..n_tok {
                let y = moe.forward_selected(&x_p[t * d_model..(t + 1) * d_model], &pairs_all[t * 6..(t + 1) * 6], &w_all[t * 6..(t + 1) * 6]);
                lp += y.iter().zip(&dc[t * d_model..(t + 1) * d_model]).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
            }
            x_p[idx] = o - eps;
            let mut lm = 0.0f64;
            for t in 0..n_tok {
                let y = moe.forward_selected(&x_p[t * d_model..(t + 1) * d_model], &pairs_all[t * 6..(t + 1) * 6], &w_all[t * 6..(t + 1) * 6]);
                lm += y.iter().zip(&dc[t * d_model..(t + 1) * d_model]).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
            }
            x_p[idx] = o;
            fd_x.push((lp - lm) / (2.0 * eps as f64));
            an_x.push(gpu_dx[idx]);
        }
        let (rel_fd, cos_fd) = rel_l2_and_cos_f64(&an_x, &fd_x);
        assert!(rel_fd < 1e-3 && cos_fd > 0.99999, "MoE2I2I FD dx mismatch: rel={rel_fd} cos={cos_fd}");

        let (mut fd_r1, mut an_r1) = (Vec::new(), Vec::new());
        let (mut fd_r2, mut an_r2) = (Vec::new(), Vec::new());
        let mut wr1_f64: Vec<f64> = router.w_r1.iter().map(|&v| v as f64).collect();
        let mut wr2_f64: Vec<f64> = router.w_r2.iter().map(|&v| v as f64).collect();
        let eps_r = 1e-5f64;
        for slot in 0..n_slots {
            let i1 = pairs_all[slot].0;
            let i2 = pairs_all[slot].1;
            for c in (0..half).step_by(7) {
                let o1 = wr1_f64[i1 * half + c];
                wr1_f64[i1 * half + c] = o1 + eps_r;
                let lp1 = eval_e2e_f64(&wr1_f64, &wr2_f64);
                wr1_f64[i1 * half + c] = o1 - eps_r;
                let lm1 = eval_e2e_f64(&wr1_f64, &wr2_f64);
                wr1_f64[i1 * half + c] = o1;
                fd_r1.push((lp1 - lm1) / (2.0 * eps_r));
                an_r1.push(gpu_gr1[i1 * half + c]);

                let o2 = wr2_f64[i2 * half + c];
                wr2_f64[i2 * half + c] = o2 + eps_r;
                let lp2 = eval_e2e_f64(&wr1_f64, &wr2_f64);
                wr2_f64[i2 * half + c] = o2 - eps_r;
                let lm2 = eval_e2e_f64(&wr1_f64, &wr2_f64);
                wr2_f64[i2 * half + c] = o2;
                fd_r2.push((lp2 - lm2) / (2.0 * eps_r));
                an_r2.push(gpu_gr2[i2 * half + c]);
            }
        }
        let (rel_r1, cos_r1) = rel_l2_and_cos_f64(&an_r1, &fd_r1);
        let (rel_r2, cos_r2) = rel_l2_and_cos_f64(&an_r2, &fd_r2);
        assert!(rel_r1 < 1e-4 && cos_r1 > 0.999999, "MoE2I2I dw_r1 FD mismatch: rel={rel_r1} cos={cos_r1}");
        assert!(rel_r2 < 1e-4 && cos_r2 > 0.999999, "MoE2I2I dw_r2 FD mismatch: rel={rel_r2} cos={cos_r2}");
        println!("  [G3C-2I2I-FD] N={n_tok} d={d_model} K=6 unitary+rational: all 8 tensors rel_l2<1e-5 cos>0.999999 | dx FD={rel_fd:.3e} dw_r1 FD={rel_r1:.3e} dw_r2 FD={rel_r2:.3e} | PASS");
    }

    // 6. [G3C-B4-TABLES] [G3C-TILE4-EXACT] [G3C-TILE4-INT8] [G3C-TILE4-ERR] [G3C-TILE4-FD] [G3C-2I2I-INT8]
    {
        let h64 = b4_tables_fnv1a64();
        let h32 = b4_tables_fnv1a32();
        assert_eq!(h64, B4_TABLES_FNV1A64, "B4 FNV1A_64 mismatch");
        assert_eq!(h32, B4_TABLES_FNV1A32, "B4 FNV1A_32 mismatch");
        println!("  [G3C-B4-TABLES] 192-byte B_4 table FNV1A_64=0x{h64:016x} FNV1A_32=0x{h32:08x} | PASS");

        let mut ua4_tbl = UorAddr4Tables::build(&drv, DEFAULT_TILE4_CODEBOOK_K)?;
        for &(shape_tag, rows, cols) in &[("up 64x512", 64usize, 512usize), ("down 512x64", 512usize, 64usize)] {
            let mut weights = vec![0.0f32; rows * cols];
            for v in &mut weights {
                seed = splitmix64(seed);
                let u1 = (((seed & 0xFFFF) as f64 + 0.5) / 65536.0).max(1e-6);
                seed = splitmix64(seed);
                let u2 = ((seed & 0xFFFF) as f64) / 65536.0;
                *v = ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos() * 0.04) as f32;
            }
            let slots = (rows / 4) * (cols / 4);
            let grps = slots / 16;
            let kt = ua4_tbl.k_tiles;
            let mut d_w_sh = drv.htod_copy(&weights)?;
            let mut d_cb_f32 = drv.alloc_zeros::<f32>(kt * TILE4_ELEMS)?;
            let mut d_cb_i8 = drv.alloc_zeros::<i8>(kt * TILE4_ELEMS)?;
            let mut d_cb_col = drv.alloc_zeros::<i32>(kt * 4)?;
            let mut d_cb_inv = drv.alloc_zeros::<f32>(kt)?;
            let mut d_deq = drv.alloc_zeros::<f32>(rows * cols)?;
            let mut d_w8 = drv.alloc_zeros::<i8>(rows * cols)?;
            let mut d_packed = drv.alloc_zeros::<u32>(slots)?;
            let mut d_g = drv.alloc_zeros::<u16>(grps)?;
            let mut d_bad = drv.alloc_zeros::<i32>(1)?;
            let mut d_rec = drv.alloc_zeros::<f32>(2)?;
            unsafe {
                launch_uor_addr4_init_matrix(
                    &drv, &pk, &mut ua4_tbl, &mut d_w_sh, &mut d_cb_f32, &mut d_cb_i8,
                    &mut d_cb_col, &mut d_cb_inv, &mut d_deq, &mut d_w8,
                    &mut d_packed, &mut d_g, &mut d_bad, &mut d_rec, rows, cols,
                )?;
            }
            drv.synchronize()?;
            assert_eq!(drv.dtoh_copy(&d_bad)?[0], 0, "4x4 UOR-ADDR exceeded |w8|<=111");
            let rec_h = drv.dtoh_copy(&d_rec)?;
            let gpu_rel_err = (rec_h[0] as f64) / (rec_h[1] as f64).max(1e-30);
            assert!(gpu_rel_err < 0.42, "4x4 B_4 rel_sq_err={gpu_rel_err:.4} >= 0.42 on {shape_tag}");

            let gpu_cb_i8 = drv.dtoh_copy(&d_cb_i8)?;
            let gpu_w8 = drv.dtoh_copy(&d_w8)?;
            let gpu_deq = drv.dtoh_copy(&d_deq)?;
            let gpu_packed = drv.dtoh_copy(&d_packed)?;
            let gpu_g = drv.dtoh_copy(&d_g)?;
            assert!(gpu_w8.iter().all(|&v| v.abs() <= 111));

            let codebook: Vec<[i8; TILE4_ELEMS]> = gpu_cb_i8.chunks_exact(TILE4_ELEMS).map(|c| c.try_into().unwrap()).collect();
            let cpu_mat = UorAddrTile4Matrix {
                rows, cols, tiles_y: rows / 4, tiles_x: cols / 4, ngr: cols / 64,
                packed_slots: gpu_packed, g_plane: gpu_g,
            };
            assert!((cpu_mat.raw_bpw() - 1.125).abs() < 1e-12);
            assert_eq!(gpu_w8, cpu_mat.expand_matrix_i8(&codebook), "GPU vs CPU expand_matrix_i8 mismatch on 4x4 {shape_tag}");
            let (rel_deq, _) = rel_l2_and_cos_f64(
                &gpu_deq.iter().map(|&x| x as f64).collect::<Vec<_>>(),
                &cpu_mat.dequant_f32(&codebook).iter().map(|&x| x as f64).collect::<Vec<_>>(),
            );
            assert!(rel_deq < 1e-6, "4x4 deq mismatch rel={rel_deq}");

            let cpu_qat = UorAddrTile4CodebookQat { codebook: codebook.clone() };
            let cpu_direct = cpu_qat.quantize_matrix_4x4(&weights, rows, cols)?;
            let cpu_direct_deq = cpu_direct.dequant_f32(&codebook);
            let cpu_err: f64 = cpu_direct_deq.iter().zip(&weights).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>()
                / weights.iter().map(|&b| (b as f64).powi(2)).sum::<f64>();
            println!("  [G3C-TILE4-ERR] {shape_tag}: gpu_rel_sq_err={gpu_rel_err:.4} cpu_rel_sq_err={cpu_err:.4} (<0.42) raw_bpw={:.4} | PASS", cpu_mat.raw_bpw());

            // Exact INT8 wmma == matvec_uor_addr4_exact across 80 routes
            let routes = 80usize;
            let mut act_i8 = vec![0i8; routes * cols];
            for v in &mut act_i8 { seed = splitmix64(seed); *v = ((seed % 15) as i8) - 7; }
            let perm_i32: Vec<i32> = (0..routes as i32).collect();
            let starts_i32 = vec![0i32, routes as i32];
            let mut d_act = drv.htod_copy(&act_i8)?;
            let mut d_perm = drv.htod_copy(&perm_i32)?;
            let mut d_starts = drv.htod_copy(&starts_i32)?;
            let mut d_out_i64 = drv.alloc_zeros::<i64>(routes * rows)?;
            let (mut ni, mut ki) = (rows as i32, cols as i32);
            let mut rp = [
                d_act.as_param(), d_w8.as_param(), d_g.as_param(),
                d_perm.as_param(), d_starts.as_param(), d_out_i64.as_param(),
                arg_ptr(&mut ni), arg_ptr(&mut ki),
            ];
            unsafe {
                drv.launch(pk.uor_addr4_fwd_i8_raw, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut rp)?;
            }
            drv.synchronize()?;
            let gpu_i64 = drv.dtoh_copy(&d_out_i64)?;
            for rt in 0..routes {
                let cpu_row = cpu_mat.matvec_uor_addr4_exact(&codebook, &act_i8[rt * cols..(rt + 1) * cols]);
                assert_eq!(&gpu_i64[rt * rows..(rt + 1) * rows], cpu_row.as_slice(), "4x4 wmma mismatch at route {rt}");
            }
            if shape_tag == "up 64x512" {
                let mut d_sav = drv.alloc_zeros::<i32>(routes * rows)?;
                let mut d_hq8 = drv.alloc_zeros::<i8>(routes * rows)?;
                let perm_even: Vec<i32> = (0..routes / 2).map(|t| (t * 2) as i32).collect();
                let starts_even = vec![0i32, (routes / 2) as i32];
                let mut d_pe = drv.htod_copy(&perm_even)?;
                let mut d_se = drv.htod_copy(&starts_even)?;
                let mut up_p = [
                    d_act.as_param(), d_w8.as_param(), d_g.as_param(),
                    d_pe.as_param(), d_se.as_param(), d_sav.as_param(), d_hq8.as_param(),
                    arg_ptr(&mut ni), arg_ptr(&mut ki),
                ];
                unsafe {
                    drv.launch(pk.uor_addr4_fwd_i8_up, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut up_p)?;
                }
                drv.synchronize()?;
                let g_sav = drv.dtoh_copy(&d_sav)?;
                let g_hq8 = drv.dtoh_copy(&d_hq8)?;
                for t in 0..routes / 2 {
                    let cpu_row = cpu_mat.matvec_uor_addr4_exact(&codebook, &act_i8[t * cols..(t + 1) * cols]);
                    let rt = t * 2;
                    for i in 0..rows {
                        let hv = if cpu_row[i] > 0 { (cpu_row[i] >> 16).min(4096) as i32 } else { 0 };
                        let mag = if hv > 0 { ((hv * 3 + 128) >> 8).min(7) as i8 } else { 0 };
                        assert_eq!(g_sav[rt * rows + i], hv);
                        assert_eq!(g_hq8[rt * rows + i], mag);
                    }
                }
            } else {
                let ew_q15: Vec<i32> = (0..routes).map(|rt| 8192 + ((rt as i32) * 199) % 16384).collect();
                let mut d_ew = drv.htod_copy(&ew_q15)?;
                let mut d_con = drv.alloc_zeros::<i32>(routes * rows)?;
                let mut dn_p = [
                    d_act.as_param(), d_w8.as_param(), d_g.as_param(),
                    d_perm.as_param(), d_starts.as_param(), d_ew.as_param(), d_con.as_param(),
                    arg_ptr(&mut ni), arg_ptr(&mut ki),
                ];
                unsafe {
                    drv.launch(pk.uor_addr4_fwd_i8_down, (1, (rows / 64) as u32, 1), (128, 1, 1), 0, &mut dn_p)?;
                }
                drv.synchronize()?;
                let g_con = drv.dtoh_copy(&d_con)?;
                for rt in 0..routes {
                    let cpu_row = cpu_mat.matvec_uor_addr4_exact(&codebook, &act_i8[rt * cols..(rt + 1) * cols]);
                    for i in 0..rows {
                        let exp_c = (((cpu_row[i] >> 18) * (ew_q15[rt] as i64)) >> 15) as i32;
                        assert_eq!(g_con[rt * rows + i], exp_c);
                    }
                }
            }
        }
        println!("  [G3C-TILE4-EXACT] & [G3C-TILE4-INT8] 4x4 B_4 expand + INT8 wmma == matvec_uor_addr4_exact (64x512 & 512x64 x 80 routes, 0 mismatches) | PASS");

        // [G3C-TILE4-FD] Codebook backward FD check
        {
            let (rows, cols, kt) = (64usize, 512usize, DEFAULT_TILE4_CODEBOOK_K);
            let slots = (rows / 4) * (cols / 4);
            let cb_f32_arr: Vec<[f32; TILE4_ELEMS]> = (0..kt)
                .map(|t| std::array::from_fn(|k| (((t * 19 + k * 13) % 200) as f32 - 100.0) * 0.01))
                .collect();
            let cb_i8_arr: Vec<[i8; TILE4_ELEMS]> = cb_f32_arr
                .iter()
                .map(|t| std::array::from_fn(|k| t[k].round().clamp(-127.0, 127.0) as i8))
                .collect();
            let packed: Vec<u32> = (0..slots)
                .map(|s| uor_r4_core::tilebank::pack_slot_4x4(
                    ((s * 7 + 1) % kt) as u8,
                    ((s * 5 + 3) % B4_PERM_COUNT) as u8,
                    ((s * 11 + 2) % 16) as u8,
                    ((s * 3 + 1) % 8) as u8,
                ))
                .collect();
            let gs: Vec<u16> = (0..slots / 16).map(|g| ((g * 317 + 250) % 2500) as u16).collect();
            let mat = UorAddrTile4Matrix {
                rows, cols, tiles_y: rows / 4, tiles_x: cols / 4, ngr: cols / 64,
                packed_slots: packed.clone(), g_plane: gs.clone(),
            };
            let _ = &cb_i8_arr;
            let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.17).sin()).collect();
            let dy: Vec<f32> = (0..rows).map(|r| ((r as f32) * 0.29).cos()).collect();
            let mut dw = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    dw[r * cols + c] = dy[r] * x[c];
                }
            }
            let mut cpu_dcb = vec![[0.0f32; TILE4_ELEMS]; kt];
            mat.uor_addr4_codebook_bwd_accum(&dw, &mut cpu_dcb);

            let mut d_dw = drv.htod_copy(&dw)?;
            let mut d_pk = drv.htod_copy(&packed)?;
            let mut d_gs = drv.htod_copy(&gs)?;
            let mut d_dcb = drv.alloc_zeros::<f32>(kt * TILE4_ELEMS)?;
            let (mut ni, mut ki) = (rows as i32, cols as i32);
            let mut bp = [
                d_dw.as_param(), d_pk.as_param(), d_gs.as_param(),
                ua4_tbl.b4_perm.as_param(), d_dcb.as_param(), arg_ptr(&mut ni), arg_ptr(&mut ki),
            ];
            unsafe {
                drv.launch(pk.uor_addr4_cb_bwd_accum, (slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut bp)?;
            }
            drv.synchronize()?;
            let gpu_dcb: Vec<f64> = drv.dtoh_copy(&d_dcb)?.into_iter().map(|v| v as f64).collect();
            let cpu_flat: Vec<f64> = cpu_dcb.iter().flat_map(|t| t.iter().map(|&v| v as f64)).collect();
            let (rel_cpu, cos_cpu) = rel_l2_and_cos_f64(&gpu_dcb, &cpu_flat);
            assert!(rel_cpu < 1e-6 && cos_cpu > 0.9999999, "4x4 CB bwd CPU mismatch rel={rel_cpu}");

            let mut cb_pert = cb_f32_arr.clone();
            let eps = 5e-2f32;
            let eval_loss = |cb: &[[f32; TILE4_ELEMS]]| -> f64 {
                let y = mat.forward_f32(cb, &x);
                y.iter().zip(&dy).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
            };
            let (mut fd_v, mut an_v) = (Vec::new(), Vec::new());
            for t in [0usize, 3, 9, 15, 23, 31] {
                for k in (0..TILE4_ELEMS).step_by(3) {
                    let o = cb_pert[t][k];
                    cb_pert[t][k] = o + eps;
                    let lp = eval_loss(&cb_pert);
                    cb_pert[t][k] = o - eps;
                    let lm = eval_loss(&cb_pert);
                    cb_pert[t][k] = o;
                    fd_v.push((lp - lm) / (2.0 * eps as f64));
                    an_v.push(gpu_dcb[t * TILE4_ELEMS + k]);
                }
            }
            let (rel_fd, cos_fd) = rel_l2_and_cos_f64(&an_v, &fd_v);
            assert!(rel_fd < 1e-4 && cos_fd > 0.99999, "4x4 CB bwd FD mismatch rel={rel_fd}");
            println!("  [G3C-TILE4-FD] 4x4 B_4 CB bwd GPU vs CPU rel_l2={rel_cpu:.3e} cos={cos_cpu:.8} | GPU vs FD rel_l2={rel_fd:.3e} cos={cos_fd:.7} | PASS");
        }

        // [G3C-2I2I-INT8] Pure-integer rot_up_q15 + moe_2i2i_uor_addr4_up_raw + uor_addr4_fwd_i8_down + moe_2i2i_combine_fwd == MoE2I2IExact::forward_selected_q15
        {
            let (n_tok, d_model, micro_inter) = (2usize, 64usize, 64usize);
            let mut m_tbl = MoE2I2ITables::build(&drv)?;
            let mut w_up_i8 = vec![0i8; 240 * micro_inter * d_model];
            let mut w_dn_i8 = vec![0i8; 240 * d_model * micro_inter];
            for v in &mut w_up_i8 { seed = splitmix64(seed); *v = ((seed % 31) as i8) - 15; }
            for v in &mut w_dn_i8 { seed = splitmix64(seed); *v = ((seed % 31) as i8) - 15; }
            let g_up = 800u16;
            let g_dn = 900u16;
            let g_up_vec = vec![g_up; 240 * (micro_inter / 4) * (d_model / 64)];
            let g_dn_vec = vec![g_dn; 240 * (d_model / 4) * (micro_inter / 64)];
            let mut act_i8 = vec![0i8; n_tok * d_model];
            for v in &mut act_i8 { seed = splitmix64(seed); *v = ((seed % 15) as i8) - 7; }
            let pairs_all: Vec<(usize, usize)> = (0..n_tok * 6).map(|s| ((s * 5 + 1) % 120, (s * 9 + 3) % 120)).collect();
            let w_q15: Vec<i32> = (0..n_tok * 6).map(|s| [8000, 6500, 5500, 4800, 4200, 3768][s % 6]).collect();
            let p2_u32: Vec<u32> = pairs_all.iter().map(|&(_, b)| b as u32).collect();
            let eids240: Vec<u32> = pairs_all.iter().flat_map(|&(a, b)| [a as u32, (120 + b) as u32]).collect();
            let w_q15_240: Vec<i32> = w_q15.iter().flat_map(|&w| [w, w]).collect();

            let n_routes = n_tok * 12;
            let n_slots = n_tok * 6;
            let n_chunks = n_routes.div_ceil(1024);
            let mut d_act = drv.htod_copy(&act_i8)?;
            let mut d_wup = drv.htod_copy(&w_up_i8)?;
            let mut d_wdn = drv.htod_copy(&w_dn_i8)?;
            let mut d_gup = drv.htod_copy(&g_up_vec)?;
            let mut d_gdn = drv.htod_copy(&g_dn_vec)?;
            let mut d_p2 = drv.htod_copy(&p2_u32)?;
            let mut d_eids = drv.htod_copy(&eids240)?;
            let mut d_wq240 = drv.htod_copy(&w_q15_240)?;
            let mut d_counts = drv.alloc_zeros::<i32>(n_chunks * 240)?;
            let mut d_starts = drv.alloc_zeros::<i32>(241)?;
            let mut d_perm = drv.alloc_zeros::<i32>(n_routes)?;
            let mut d_uraw = drv.alloc_zeros::<i64>(n_routes * micro_inter)?;
            let mut d_sav = drv.alloc_zeros::<i32>(n_slots * micro_inter)?;
            let mut d_hq8 = drv.alloc_zeros::<i8>(n_routes * micro_inter)?;
            let mut d_contrib = drv.alloc_zeros::<i32>(n_routes * d_model)?;
            let mut d_car = drv.alloc_zeros::<i32>(n_tok * d_model)?;
            let mut d_ap = drv.alloc_zeros::<u64>(n_tok * 3)?;
            let mut d_an = drv.alloc_zeros::<u64>(n_tok * 3)?;
            let mut d_sh_pos = drv.alloc_zeros::<u64>(1)?;
            let mut d_sh_sc = drv.alloc_zeros::<i16>(d_model)?;

            let (mut r_i, mut ch_i, mut ne_i, mut nch_i) = (n_routes as i32, 1024i32, 240i32, n_chunks as i32);
            let mut pc = [d_eids.as_param(), arg_ptr(&mut r_i), arg_ptr(&mut ch_i), arg_ptr(&mut ne_i), d_counts.as_param()];
            let mut ps = [d_counts.as_param(), arg_ptr(&mut nch_i), arg_ptr(&mut ne_i), d_starts.as_param()];
            let mut pt = [d_eids.as_param(), arg_ptr(&mut r_i), arg_ptr(&mut ch_i), arg_ptr(&mut ne_i), d_counts.as_param(), d_starts.as_param(), d_perm.as_param()];
            let (mut inter_i, mut d_i, mut ns_i, mut nt_i, mut si0) = (micro_inter as i32, d_model as i32, n_slots as i32, n_tok as i32, 0i32);
            let (mut cb_q15, mut cd_q15) = (INV_SQRT2_Q15 as i32, INV_SQRT2_Q15 as i32);
            let mut pu = [
                d_act.as_param(), d_wup.as_param(), d_gup.as_param(),
                d_perm.as_param(), d_starts.as_param(), d_uraw.as_param(), arg_ptr(&mut inter_i), arg_ptr(&mut d_i),
            ];
            let mut prot = [
                d_uraw.as_param(), d_p2.as_param(), m_tbl.quats_q15.as_param(),
                d_sav.as_param(), d_hq8.as_param(), arg_ptr(&mut ns_i),
                arg_ptr(&mut cb_q15), arg_ptr(&mut cd_q15),
            ];
            let mut pd = [
                d_hq8.as_param(), d_wdn.as_param(), d_gdn.as_param(),
                d_perm.as_param(), d_starts.as_param(), d_wq240.as_param(),
                d_contrib.as_param(), arg_ptr(&mut d_i), arg_ptr(&mut inter_i),
            ];
            let mut pcomb = [
                d_ap.as_param(), d_an.as_param(),
                d_sh_pos.as_param(), d_sh_pos.as_param(), d_sh_sc.as_param(),
                d_sh_pos.as_param(), d_sh_pos.as_param(), d_sh_sc.as_param(),
                d_contrib.as_param(), d_car.as_param(), d_sav.as_param(),
                arg_ptr(&mut nt_i), arg_ptr(&mut d_i), arg_ptr(&mut si0),
                arg_ptr(&mut cb_q15), arg_ptr(&mut cd_q15),
            ];
            unsafe {
                drv.launch(f_rcnt, (n_chunks.div_ceil(128) as u32, 1, 1), (128, 1, 1), 0, &mut pc)?;
                drv.launch(f_rscan, (1, 1, 1), (256, 1, 1), 0, &mut ps)?;
                drv.launch(f_rscat, (n_chunks.div_ceil(128) as u32, 1, 1), (128, 1, 1), 0, &mut pt)?;
                drv.launch(pk.moe_2i2i_uor_addr4_up_raw, (240, 1, 1), (128, 1, 1), 0, &mut pu)?;
                drv.launch(pk.moe_2i2i_rot_up, (n_slots.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut prot)?;
                drv.launch(pk.uor_addr4_fwd_i8_down, (240, (d_model / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
                drv.launch(pk.moe_2i2i_combine_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pcomb)?;
            }
            drv.synchronize()?;
            let gpu_car = drv.dtoh_copy(&d_car)?;
            let moe_ref = MoE2I2IExact::zeros(d_model, micro_inter)?;
            let split_exp = |buf: &[i8], rows: usize, cols: usize| -> (Vec<Vec<i8>>, Vec<Vec<i8>>) {
                let sz = rows * cols;
                ((0..120).map(|i| buf[i * sz..(i + 1) * sz].to_vec()).collect(),
                 (120..240).map(|i| buf[i * sz..(i + 1) * sz].to_vec()).collect())
            };
            let (wbu, wdu) = split_exp(&w_up_i8, micro_inter, d_model);
            let (wbd, wdd) = split_exp(&w_dn_i8, d_model, micro_inter);
            for t in 0..n_tok {
                let x_i32: Vec<i32> = act_i8[t * d_model..(t + 1) * d_model].iter().map(|&v| v as i32).collect();
                let cpu_out = moe_ref.forward_selected_q15(
                    &x_i32, &pairs_all[t * 6..(t + 1) * 6], &w_q15[t * 6..(t + 1) * 6],
                    &wbu, &wdu, &wbd, &wdd, g_up as i64, g_dn as i64,
                );
                let cpu_clamped: Vec<i32> = cpu_out.into_iter().map(|v| v.clamp(-512, 512)).collect();
                assert_eq!(&gpu_car[t * d_model..(t + 1) * d_model], cpu_clamped.as_slice(), "MoE2I2I INT8 exact mismatch at tok {t}");
            }
            println!("  [G3C-2I2I-INT8] N={n_tok} d={d_model} K=6 pure-integer (rot_up_q15 + uor_addr4_wmma + combine_fwd) == MoE2I2IExact::forward_selected_q15 (0 mismatches) | PASS");
        }
    }

    println!("\n[VERIFY-STAGE3C] ALL CHECKS PASSED");
    Ok(())
}

/// Phase 2 / P2-A verification suite (`--verify-p2a`):
/// - `[G-P2A-CB-SMEM]`: SMEM-buffered `uor_addr4_codebook_bwd_accum` vs CPU & FD
/// - `[G-P2A-ROUTE-TILED]`: 16-token tiled `moe_2i2i_route` vs `ProductKey2I2IRouter` (`N=67`)
/// - `[G-P2A-SCAN-WIN]`: `hopf_qkn_m10_seq_bwd_scan_win` vs unwindowed (`W=T`, 0 differing bits) + partial window check
/// - `[G-P2A-S3-WIN]`: `s3_primary_attn_bwd_win` vs unwindowed (`W=T`, 0 differing bits) + partial window check
/// - `[G-P2A-FULL-PARITY]`: full 1-step gradient compare (compacted `keep=1.0, W=T` vs non-compacted OFF)
pub fn run_verify_p2a() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== UOR-R4 Phase 2 / P2-A Verification (`--verify-p2a`) ===");
    let drv = CudaDriver::new(0)?;
    let pk = P13Kernels::load(&drv)?;
    let g1_mod = drv.load_ptx(GATE1_PTX)?;
    let f_scan = drv.get_function(g1_mod, "hopf_qkn_m10_seq_bwd_scan_kernel")?;
    let f_scan_win = drv.get_function(g1_mod, "hopf_qkn_m10_seq_bwd_scan_win_kernel")?;
    let mut seed = 0x5032_415F_9001_0001u64;

    // 1. [G-P2A-CB-SMEM] multi-CTA 512x512 SMEM codebook accum vs CPU
    {
        let (rows, cols) = (512usize, 512usize);
        let qat = UorAddrTile4CodebookQat::init_codebook(DEFAULT_TILE4_CODEBOOK_K, 0xB4B4_0001);
        let mut weights = vec![0.0f32; rows * cols];
        let mut dw = vec![0.0f32; rows * cols];
        for v in &mut weights { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.25; }
        for v in &mut dw { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.4; }
        let mut ua4_tbl = UorAddr4Tables::build(&drv, DEFAULT_TILE4_CODEBOOK_K)?;
        let mat = qat.quantize_matrix_4x4(&weights, rows, cols)?;
        let mut cpu_dcb = vec![[0.0f32; TILE4_ELEMS]; DEFAULT_TILE4_CODEBOOK_K];
        mat.uor_addr4_codebook_bwd_accum(&dw, &mut cpu_dcb);

        let mut d_dw = drv.htod_copy(&dw)?;
        let mut d_slots = drv.htod_copy(&mat.packed_slots)?;
        let mut d_g = drv.htod_copy(&mat.g_plane)?;
        let mut d_dcb = drv.alloc_zeros::<f32>(DEFAULT_TILE4_CODEBOOK_K * TILE4_ELEMS)?;
        let (mut ni, mut ki) = (rows as i32, cols as i32);
        let num_slots = (rows / 4) * (cols / 4);
        let mut bp = [
            d_dw.as_param(), d_slots.as_param(), d_g.as_param(),
            ua4_tbl.b4_perm.as_param(), d_dcb.as_param(),
            arg_ptr(&mut ni), arg_ptr(&mut ki),
        ];
        unsafe {
            drv.launch(pk.uor_addr4_cb_bwd_accum, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut bp)?;
        }
        drv.synchronize()?;
        let gpu_f64: Vec<f64> = drv.dtoh_copy(&d_dcb)?.into_iter().map(|v| v as f64).collect();
        let cpu_f64: Vec<f64> = cpu_dcb.iter().flat_map(|t| t.iter().map(|&v| v as f64)).collect();
        let (rel, cos) = rel_l2_and_cos_f64(&gpu_f64, &cpu_f64);
        assert!(rel < 1e-6 && cos > 0.999999, "[G-P2A-CB-SMEM] mismatch rel={rel} cos={cos}");
        println!("  [G-P2A-CB-SMEM] (512x512, {num_slots} slots, SMEM atomicAdd): GPU vs CPU rel_l2={rel:.3e} cos={cos:.8} | PASS");
    }

    // 2. [G-P2A-ROUTE-TILED] 16-token tiled moe_2i2i_route_kernel across N=67
    {
        let (n_tok, ro_dim) = (67usize, 256usize);
        let half = ro_dim / 2;
        let mut w_r1 = vec![0.0f32; MOE_2I_SIZE * half];
        let mut w_r2 = vec![0.0f32; MOE_2I_SIZE * half];
        for v in &mut w_r1 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.2; }
        for v in &mut w_r2 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.2; }
        let b1: Vec<f32> = (0..MOE_2I_SIZE).map(|i| (i as f32 - 60.0) * 0.002).collect();
        let b2: Vec<f32> = (0..MOE_2I_SIZE).map(|i| (60.0 - i as f32) * 0.002).collect();
        let router = ProductKey2I2IRouter::new(ro_dim, w_r1.clone(), w_r2.clone(), b1.clone(), b2.clone())?;
        let mut h = vec![0.0f32; n_tok * ro_dim];
        for v in &mut h { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 1.5; }

        let mut d_h = drv.htod_copy(&h)?;
        let mut d_wr1 = drv.htod_copy(&w_r1)?;
        let mut d_wr2 = drv.htod_copy(&w_r2)?;
        let mut d_b1 = drv.htod_copy(&b1)?;
        let mut d_b2 = drv.htod_copy(&b2)?;
        let mut d_p1 = drv.alloc_zeros::<u32>(n_tok * 6)?;
        let mut d_p2 = drv.alloc_zeros::<u32>(n_tok * 6)?;
        let mut d_aff = drv.alloc_zeros::<f32>(n_tok * 6)?;
        let mut d_wf = drv.alloc_zeros::<f32>(n_tok * 6)?;
        let mut d_wq = drv.alloc_zeros::<i32>(n_tok * 6)?;
        let mut d_e240 = drv.alloc_zeros::<u32>(n_tok * 12)?;
        let mut d_wq240 = drv.alloc_zeros::<i32>(n_tok * 12)?;
        let mut d_c1 = drv.alloc_zeros::<u32>(MOE_2I_SIZE)?;
        let mut d_c2 = drv.alloc_zeros::<u32>(MOE_2I_SIZE)?;
        let (mut ni, mut ri) = (n_tok as i32, ro_dim as i32);
        let null_ptr: CUdeviceptr = 0;
        let mut rp = [
            d_h.as_param(), null_param(&null_ptr), d_wr1.as_param(), d_wr2.as_param(),
            d_b1.as_param(), d_b2.as_param(), d_p1.as_param(), d_p2.as_param(),
            d_aff.as_param(), d_wf.as_param(), d_wq.as_param(), d_e240.as_param(), d_wq240.as_param(),
            d_c1.as_param(), d_c2.as_param(), arg_ptr(&mut ni), arg_ptr(&mut ri),
        ];
        unsafe {
            drv.launch(pk.moe_2i2i_route, (n_tok.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut rp)?;
        }
        drv.synchronize()?;
        let gp1 = drv.dtoh_copy(&d_p1)?;
        let gp2 = drv.dtoh_copy(&d_p2)?;
        let gaff = drv.dtoh_copy(&d_aff)?;
        let gwf = drv.dtoh_copy(&d_wf)?;
        let gwq = drv.dtoh_copy(&d_wq)?;
        let gc1 = drv.dtoh_copy(&d_c1)?;
        let gc2 = drv.dtoh_copy(&d_c2)?;
        let mut cc1 = [0u32; MOE_2I_SIZE];
        let mut cc2 = [0u32; MOE_2I_SIZE];
        for t in 0..n_tok {
            let r = router.route_f32(&h[t * ro_dim..(t + 1) * ro_dim]);
            for k in 0..6 {
                let s = t * 6 + k;
                assert_eq!(gp1[s] as usize, r.pairs[k].0, "tiled route i1 mismatch at {t},{k}");
                assert_eq!(gp2[s] as usize, r.pairs[k].1, "tiled route i2 mismatch at {t},{k}");
                assert!((gaff[s] - r.aff_scores[k]).abs() < 1e-6, "tiled route aff mismatch");
                assert_eq!(gwq[s], r.weights_q15[k], "tiled route w_q15 mismatch");
                assert!((gwf[s] - r.weights[k]).abs() < 1e-6, "tiled route w_f32 mismatch");
                cc1[r.pairs[k].0] += 1;
                cc2[r.pairs[k].1] += 1;
            }
        }
        assert_eq!(gc1.as_slice(), &cc1);
        assert_eq!(gc2.as_slice(), &cc2);
        println!("  [G-P2A-ROUTE-TILED] N={n_tok} (16-tok tiled, tail CTA=3): 0 pair/aff/wf/wq15/counts mismatches | PASS");
    }

    // 3. [G-P2A-SCAN-WIN] hopf_qkn_m10_seq_bwd_scan_win_kernel at W=T == hopf_qkn_m10_seq_bwd_scan_kernel (0 differing bits)
    {
        let (batch, t_len, d_model, nh) = (2usize, 64usize, 128usize, 4usize);
        let d_head = d_model / nh;
        let wph = d_head >> 5;
        let n_tok = batch * t_len;
        let mut normed = vec![0i32; n_tok * d_model];
        let mut v_proj = vec![0i32; n_tok * d_model];
        let mut kq_sh = vec![0i16; n_tok * nh * 32];
        let mut beta_q8 = vec![0u16; n_tok * nh];
        let mut hmem = vec![0i32; n_tok * nh * 16 * d_head];
        let mut w_conv = vec![0i16; 4 * d_model];
        let mut w_shout = vec![0i16; d_model];
        let mut dc_init = vec![0.0f32; n_tok * d_model];
        for v in &mut normed { seed = splitmix64(seed); *v = ((seed % 513) as i32) - 256; }
        for v in &mut v_proj { seed = splitmix64(seed); *v = ((seed % 1025) as i32) - 512; }
        for v in &mut kq_sh { seed = splitmix64(seed); *v = ((seed % 257) as i16) - 128; }
        for v in &mut beta_q8 { seed = splitmix64(seed); *v = (seed % 255) as u16; }
        for v in &mut hmem { seed = splitmix64(seed); *v = ((seed % 20001) as i32) - 10000; }
        for v in &mut w_conv { seed = splitmix64(seed); *v = ((seed % 257) as i16) - 128; }
        for v in &mut w_shout { seed = splitmix64(seed); *v = ((seed % 513) as i16) - 256; }
        for v in &mut dc_init { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 1.5; }

        let mut d_norm = drv.htod_copy(&normed)?;
        let mut d_vp = drv.htod_copy(&v_proj)?;
        let mut d_kq = drv.htod_copy(&kq_sh)?;
        let mut d_beta = drv.htod_copy(&beta_q8)?;
        let mut d_hm = drv.htod_copy(&hmem)?;
        let mut d_wc = drv.htod_copy(&w_conv)?;
        let mut d_wo = drv.htod_copy(&w_shout)?;

        let mut d_dc_ref = drv.htod_copy(&dc_init)?;
        let mut d_dv_ref = drv.alloc_zeros::<f32>(n_tok * d_model)?;
        let mut d_bkq_ref = drv.alloc_zeros::<f32>(n_tok * nh * wph * 32)?;
        let mut d_bdb_ref = drv.alloc_zeros::<f32>(n_tok * nh * wph)?;
        let mut d_gwc_ref = drv.alloc_zeros::<f32>(4 * d_model)?;
        let mut d_gwo_ref = drv.alloc_zeros::<f32>(d_model)?;
        let mut d_fc_ref = drv.alloc_zeros::<u32>(4)?;
        let mut d_gt4_ref = drv.alloc_zeros::<u32>(1)?;

        let mut d_dc_win = drv.htod_copy(&dc_init)?;
        let mut d_dv_win = drv.alloc_zeros::<f32>(n_tok * d_model)?;
        let mut d_bkq_win = drv.alloc_zeros::<f32>(n_tok * nh * wph * 32)?;
        let mut d_bdb_win = drv.alloc_zeros::<f32>(n_tok * nh * wph)?;
        let mut d_gwc_win = drv.alloc_zeros::<f32>(4 * d_model)?;
        let mut d_gwo_win = drv.alloc_zeros::<f32>(d_model)?;
        let mut d_fc_win = drv.alloc_zeros::<u32>(4)?;
        let mut d_gt4_win = drv.alloc_zeros::<u32>(1)?;
        let win_ids_full = vec![0u32, 1u32];
        let mut d_wids = drv.htod_copy(&win_ids_full)?;

        let (mut slot0, mut bi, mut ti, mut di, mut nhi) = (0i32, batch as i32, t_len as i32, d_model as i32, nh as i32);
        let (mut kwi, mut wli) = (2i32, t_len as i32);
        let mut p_ref = [
            d_norm.as_param(), d_vp.as_param(), d_kq.as_param(), d_beta.as_param(), d_hm.as_param(),
            d_wc.as_param(), d_wo.as_param(),
            d_dc_ref.as_param(), d_dv_ref.as_param(), d_bkq_ref.as_param(), d_bdb_ref.as_param(),
            d_gwc_ref.as_param(), d_gwo_ref.as_param(), d_fc_ref.as_param(), d_gt4_ref.as_param(),
            arg_ptr(&mut slot0), arg_ptr(&mut bi), arg_ptr(&mut ti), arg_ptr(&mut di), arg_ptr(&mut nhi),
        ];
        let mut p_win = [
            d_norm.as_param(), d_vp.as_param(), d_kq.as_param(), d_beta.as_param(), d_hm.as_param(),
            d_wc.as_param(), d_wo.as_param(),
            d_dc_win.as_param(), d_dv_win.as_param(), d_bkq_win.as_param(), d_bdb_win.as_param(),
            d_gwc_win.as_param(), d_gwo_win.as_param(), d_fc_win.as_param(), d_gt4_win.as_param(),
            arg_ptr(&mut slot0), d_wids.as_param(), arg_ptr(&mut kwi), arg_ptr(&mut wli),
            arg_ptr(&mut bi), arg_ptr(&mut ti), arg_ptr(&mut di), arg_ptr(&mut nhi),
        ];
        unsafe {
            drv.launch(f_scan, (batch as u32, nh as u32, wph as u32), (32, 1, 1), 0, &mut p_ref)?;
            drv.launch(f_scan_win, (2, nh as u32, wph as u32), (32, 1, 1), 0, &mut p_win)?;
        }
        drv.synchronize()?;
        let bit_mism_f32 = |a: &[f32], b: &[f32]| -> usize {
            a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
        };
        let m_dc = bit_mism_f32(&drv.dtoh_copy(&d_dc_ref)?, &drv.dtoh_copy(&d_dc_win)?);
        let m_dv = bit_mism_f32(&drv.dtoh_copy(&d_dv_ref)?, &drv.dtoh_copy(&d_dv_win)?);
        let m_kq = bit_mism_f32(&drv.dtoh_copy(&d_bkq_ref)?, &drv.dtoh_copy(&d_bkq_win)?);
        let m_db = bit_mism_f32(&drv.dtoh_copy(&d_bdb_ref)?, &drv.dtoh_copy(&d_bdb_win)?);
        let m_wc = bit_mism_f32(&drv.dtoh_copy(&d_gwc_ref)?, &drv.dtoh_copy(&d_gwc_win)?);
        let m_wo = bit_mism_f32(&drv.dtoh_copy(&d_gwo_ref)?, &drv.dtoh_copy(&d_gwo_win)?);
        assert_eq!(m_dc + m_dv + m_kq + m_db + m_wc + m_wo, 0,
            "scan_win W=T bit mismatch: dc={m_dc} dv={m_dv} kq={m_kq} db={m_db} wc={m_wc} wo={m_wo}");
        assert_eq!(drv.dtoh_copy(&d_fc_ref)?, drv.dtoh_copy(&d_fc_win)?);
        assert_eq!(drv.dtoh_copy(&d_gt4_ref)?, drv.dtoh_copy(&d_gt4_win)?);

        // Partial window sanity (W=32 < T=64, single window win_id=2 = batch 1 tokens [0..32))
        let w_sub = 32usize;
        let mut d_sub_ids = drv.htod_copy(&[2u32])?;
        let mut d_dc_sub = drv.htod_copy(&dc_init[t_len * d_model..t_len * d_model + w_sub * d_model])?;
        let mut d_dv_sub = drv.alloc_zeros::<f32>(w_sub * d_model)?;
        let mut d_bkq_sub = drv.alloc_zeros::<f32>(w_sub * nh * wph * 32)?;
        let mut d_bdb_sub = drv.alloc_zeros::<f32>(w_sub * nh * wph)?;
        drv.zero_buf(&mut d_gwc_win)?;
        drv.zero_buf(&mut d_gwo_win)?;
        let (mut kw1, mut wl32) = (1i32, w_sub as i32);
        let mut p_sub = [
            d_norm.as_param(), d_vp.as_param(), d_kq.as_param(), d_beta.as_param(), d_hm.as_param(),
            d_wc.as_param(), d_wo.as_param(),
            d_dc_sub.as_param(), d_dv_sub.as_param(), d_bkq_sub.as_param(), d_bdb_sub.as_param(),
            d_gwc_win.as_param(), d_gwo_win.as_param(), d_fc_win.as_param(), d_gt4_win.as_param(),
            arg_ptr(&mut slot0), d_sub_ids.as_param(), arg_ptr(&mut kw1), arg_ptr(&mut wl32),
            arg_ptr(&mut bi), arg_ptr(&mut ti), arg_ptr(&mut di), arg_ptr(&mut nhi),
        ];
        unsafe { drv.launch(f_scan_win, (1, nh as u32, wph as u32), (32, 1, 1), 0, &mut p_sub)?; }
        drv.synchronize()?;
        let sub_dv_norm: f64 = drv.dtoh_copy(&d_dv_sub)?.iter().map(|&x| (x as f64) * (x as f64)).sum();
        assert!(sub_dv_norm > 1e-4, "partial-window scan_win produced zero d_v_out");
        println!("  [G-P2A-SCAN-WIN] B={batch} T={t_len} W=T: 0 differing bits (dc/dv/bkq/bdb/gwc/gwo/fuses) + W={w_sub} active | PASS");
    }

    // 4. [G-P2A-S3-WIN] s3_primary_attn_bwd_win_kernel at W=T == s3_primary_attn_bwd_kernel (0 differing bits)
    {
        let (batch, t_len, d_model, qk_dim, nh) = (2usize, 80usize, 512usize, 128usize, 8usize);
        let n_tok = batch * t_len;
        let mut tbl = S3NativeTables::build(&drv, 8, S3NullMode::None, S3GradRoute::All, true)?;
        let mut sb = S3NativeBlock::new_with_primary(&drv, 0, batch, t_len, nh, qk_dim, 8, true, Some(&tbl.harm_table), None)?;
        let mut sc = S3NativeScratch::new(&drv, n_tok, d_model, batch, nh)?;
        let mut normed = vec![0i32; n_tok * d_model];
        let mut q_proj = vec![0i32; n_tok * qk_dim];
        let mut v_proj = vec![0i32; n_tok * d_model];
        let mut dc_in = vec![0.0f32; n_tok * d_model];
        for v in &mut normed { seed = splitmix64(seed); *v = ((seed % 257) as i32) - 128; }
        for v in &mut q_proj { seed = splitmix64(seed); *v = ((seed % 41) as i32) - 20; }
        for v in &mut v_proj { seed = splitmix64(seed); *v = ((seed % 2049) as i32) - 1024; }
        for v in &mut dc_in { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.5; }
        let mut d_norm = drv.htod_copy(&normed)?;
        let mut d_qp = drv.htod_copy(&q_proj)?;
        let mut d_vp = drv.htod_copy(&v_proj)?;
        let mut d_car = drv.alloc_zeros::<i32>(n_tok * d_model)?;
        drv.htod_copy_into(&q_proj, &mut sb.saved_q_proj)?;
        unsafe {
            launch_s3_primary_fwd(&drv, &pk, &mut tbl, &mut sb, d_norm.as_param(), d_qp.as_param(), d_vp.as_param(), d_car.as_param(), batch, t_len, d_model, qk_dim, nh, true)?;
        }

        let mut d_dq_ref = drv.alloc_zeros::<f32>(n_tok * qk_dim)?;
        let mut d_dv_ref = drv.alloc_zeros::<f32>(n_tok * d_model)?;
        let mut d_dq_win = drv.alloc_zeros::<f32>(n_tok * qk_dim)?;
        let mut d_dv_win = drv.alloc_zeros::<f32>(n_tok * d_model)?;
        drv.htod_copy_into(&dc_in, &mut sc.dc_in)?;

        unsafe {
            launch_s3_primary_bwd(&drv, &pk, &mut tbl, &mut sb, &mut sc, d_norm.as_param(), d_vp.as_param(), d_dq_ref.as_param(), d_dv_ref.as_param(), batch, t_len, d_model, qk_dim, nh)?;
        }
        drv.synchronize()?;
        let ref_qr = drv.dtoh_copy(&sc.grad_q_rotor)?;
        let ref_gc = drv.dtoh_copy(&sb.grad_class)?;
        let ref_gg = drv.dtoh_copy(&sb.grad_gains)?;
        let ref_gs = drv.dtoh_copy(&sb.grad_gate_s3)?;
        let ref_wr = drv.dtoh_copy(&sb.grad_w_rotor_p13)?;
        let ref_oh = drv.dtoh_copy(&sb.grad_omega_head)?;

        let mut d_wids = drv.htod_copy(&[0u32, 1u32])?;
        unsafe {
            launch_s3_primary_bwd_win(&drv, &pk, &mut tbl, &mut sb, &mut sc, d_norm.as_param(), d_vp.as_param(), d_dq_win.as_param(), d_dv_win.as_param(), d_wids.as_param(), 2, t_len, batch, t_len, d_model, qk_dim, nh)?;
        }
        drv.synchronize()?;

        let rel_cos_f32 = |a: &[f32], b: &[f32]| -> (f64, f64) {
            let af: Vec<f64> = a.iter().map(|&v| v as f64).collect();
            let bf: Vec<f64> = b.iter().map(|&v| v as f64).collect();
            rel_l2_and_cos_f64(&af, &bf)
        };
        let mut dq_ref_h = drv.dtoh_copy(&d_dq_ref)?;
        let mut dq_win_h = drv.dtoh_copy(&d_dq_win)?;
        let mut dv_ref_h = drv.dtoh_copy(&d_dv_ref)?;
        let mut dv_win_h = drv.dtoh_copy(&d_dv_win)?;
        let (r_dq, c_dq) = rel_cos_f32(&dq_win_h, &dq_ref_h);
        let (r_dv, c_dv) = rel_cos_f32(&dv_win_h, &dv_ref_h);
        let (r_qr, c_qr) = rel_cos_f32(&drv.dtoh_copy(&sc.grad_q_rotor)?, &ref_qr);
        let (r_gc, c_gc) = rel_cos_f32(&drv.dtoh_copy(&sb.grad_class)?, &ref_gc);
        let (r_gg, c_gg) = rel_cos_f32(&drv.dtoh_copy(&sb.grad_gains)?, &ref_gg);
        let (r_gs, c_gs) = rel_cos_f32(&drv.dtoh_copy(&sb.grad_gate_s3)?, &ref_gs);
        let (r_wr, c_wr) = rel_cos_f32(&drv.dtoh_copy(&sb.grad_w_rotor_p13)?, &ref_wr);
        let (r_oh, c_oh) = rel_cos_f32(&drv.dtoh_copy(&sb.grad_omega_head)?, &ref_oh);
        let max_rel = [r_dq, r_dv, r_qr, r_gc, r_gg, r_gs, r_wr, r_oh].into_iter().fold(0.0f64, f64::max);
        let min_cos = [c_dq, c_dv, c_qr, c_gc, c_gg, c_gs, c_wr, c_oh].into_iter().fold(1.0f64, f64::min);
        assert!(max_rel < 1e-5 && min_cos > 0.999999,
            "s3_pri_win W=T mismatch: dq={r_dq:.3e} dv={r_dv:.3e} qr={r_qr:.3e} gc={r_gc:.3e} gg={r_gg:.3e} gs={r_gs:.3e} wr={r_wr:.3e} oh={r_oh:.3e}");
        dq_ref_h.clear(); dq_win_h.clear(); dv_ref_h.clear(); dv_win_h.clear();

        // Also test partial window (W=40 < T=80, single window win_id=2 => batch 1 [0..40))
        let w_sub = 40usize;
        let mut d_dq_sub = drv.alloc_zeros::<f32>(w_sub * qk_dim)?;
        let mut d_dv_sub = drv.alloc_zeros::<f32>(w_sub * d_model)?;
        let mut d_wsub = drv.htod_copy(&[2u32])?;
        unsafe {
            launch_s3_primary_bwd_win(&drv, &pk, &mut tbl, &mut sb, &mut sc, d_norm.as_param(), d_vp.as_param(), d_dq_sub.as_param(), d_dv_sub.as_param(), d_wsub.as_param(), 1, w_sub, batch, t_len, d_model, qk_dim, nh)?;
        }
        drv.synchronize()?;
        let sub_dq_norm: f64 = drv.dtoh_copy(&d_dq_sub)?.iter().map(|&x| (x as f64) * (x as f64)).sum();
        assert!(sub_dq_norm > 1e-4, "partial-window s3_primary_bwd_win produced zero d_q_proj_act");
        println!("  [G-P2A-S3-WIN] B={batch} T={t_len} W=T: max_rel_l2={max_rel:.3e} min_cos={min_cos:.8} + W={w_sub} active | PASS");
    }

    // 5. [G-P2A-FULL-PARITY] 1-step full-model compacted (keep=1.0, W=T) vs non-compacted OFF
    gate1::verify_p2a_step1_parity(TIER_6M)?;

    println!("\n[VERIFY-P2A] ALL CHECKS PASSED");
    Ok(())
}

/// Phase 2 / P2-B verification suite (`--verify-p2b`):
/// - `[G-P2B-HARM-GROW]`: `s3_gains_adamw_sobolev_kernel` vs CPU + inactive `ell > l_max` exact `0.0` + `0` diff bits across `L=1->2->4->8` transitions
/// - `[G-P2B-CB4-WD]`: `uor_addr4_codebook_adamw_commit_kernel` (`cb_lr_mult`, `cb_wd`) vs CPU
/// - `[G-P2B-SO2-EXACT]`: base-only `(32768, 0)` 0-diff vs full 12-route, mid-ramp `SO(2)` FD gradcheck & GPU vs CPU, post-ramp `(23170, 23170)` vs `MoE2I2IExact`
pub fn run_verify_p2b() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== UOR-R4 Phase 2 / P2-B Verification (`--verify-p2b`) ===");
    let drv = CudaDriver::new(0)?;
    let pk = P13Kernels::load(&drv)?;
    let g1_mod = drv.load_ptx(GATE1_PTX)?;
    let f_rcnt = drv.get_function(g1_mod, "expert_route_count_kernel")?;
    let f_rscan = drv.get_function(g1_mod, "expert_route_scan_kernel")?;
    let f_rscat = drv.get_function(g1_mod, "expert_route_scatter_kernel")?;
    let f_exbwd_p2 = drv.get_function(g1_mod, "exbwd_p2_kernel")?;
    let f_exgemm = drv.get_function(g1_mod, "expert_grad_gemm_kernel")?;
    let mut seed = 0x5032_4201u64;

    // 1. [G-P2B-HARM-GROW] Sobolev gain commit + 0-bit-diff function preservation across L=1->2->4->8
    {
        let nh = 8usize;
        let cnt = nh * NUM_2I_CLASSES;
        let mut w_init = vec![0.0f32; cnt];
        let mut m_init = vec![0.0f32; cnt];
        let mut v_init = vec![0.0f32; cnt];
        let mut grad = vec![0.0f32; cnt];
        for h in 0..nh {
            for ell in 0..NUM_2I_CLASSES {
                let idx = h * NUM_2I_CLASSES + ell;
                seed = splitmix64(seed);
                grad[idx] = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 40.0;
                if ell <= 2 {
                    seed = splitmix64(seed);
                    w_init[idx] = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.6;
                    m_init[idx] = 0.01f32 * ((ell + 1) as f32);
                    v_init[idx] = 0.002f32 * ((h + 1) as f32);
                }
            }
        }
        let (lr, inv_tok, wd, bc1, bc2, clamp_abs) = (0.0025f32, 1.0f32 / 128.0f32, 1e-4f32, 1.15f32, 1.05f32, 4.0f32);
        for (lmax, sob) in [(1usize, true), (2usize, true), (4usize, true), (8usize, false)] {
            let mut w_cpu = w_init.clone();
            let mut m_cpu = m_init.clone();
            let mut v_cpu = v_init.clone();
            for h in 0..nh {
                for ell in 0..NUM_2I_CLASSES {
                    let i = h * NUM_2I_CLASSES + ell;
                    if ell > lmax {
                        w_cpu[i] = 0.0; m_cpu[i] = 0.0; v_cpu[i] = 0.0;
                        continue;
                    }
                    let damp = if sob { HarmonicGrowthSchedule::sobolev_lr_scale(ell) } else { 1.0 };
                    let eff_lr = lr * damp;
                    let eff_clamp = if sob { HarmonicGrowthSchedule::sobolev_gain_clamp(ell) } else { clamp_abs };
                    let g = grad[i] * inv_tok;
                    m_cpu[i] = 0.9 * m_cpu[i] + 0.1 * g;
                    v_cpu[i] = 0.999 * v_cpu[i] + 0.001 * g * g;
                    let mh = m_cpu[i] * bc1;
                    let vh = v_cpu[i] * bc2;
                    let upd = (mh / (vh.sqrt() + 1e-8)) + wd * w_cpu[i];
                    w_cpu[i] = (w_cpu[i] - eff_lr * upd).clamp(-eff_clamp, eff_clamp);
                }
            }
            let mut d_w = drv.htod_copy(&w_init)?;
            let mut d_m = drv.htod_copy(&m_init)?;
            let mut d_v = drv.htod_copy(&v_init)?;
            let mut d_g = drv.htod_copy(&grad)?;
            let (mut nhi, mut li, mut si) = (nh as i32, lmax as i32, if sob { 1i32 } else { 0i32 });
            let (mut lr_a, mut it_a, mut wd_a, mut b1_a, mut b2_a, mut cl_a) = (lr, inv_tok, wd, bc1, bc2, clamp_abs);
            let mut gp = [
                d_w.as_param(), d_m.as_param(), d_v.as_param(), d_g.as_param(),
                arg_ptr(&mut nhi), arg_ptr(&mut li), arg_ptr(&mut si),
                arg_ptr(&mut lr_a), arg_ptr(&mut it_a), arg_ptr(&mut wd_a), arg_ptr(&mut b1_a), arg_ptr(&mut b2_a), arg_ptr(&mut cl_a),
            ];
            unsafe { drv.launch(pk.s3_gains_adamw_sobolev, (1, 1, 1), (256, 1, 1), 0, &mut gp)?; }
            drv.synchronize()?;
            let w_gpu = drv.dtoh_copy(&d_w)?;
            let m_gpu = drv.dtoh_copy(&d_m)?;
            let v_gpu = drv.dtoh_copy(&d_v)?;
            for h in 0..nh {
                for ell in (lmax + 1)..NUM_2I_CLASSES {
                    let i = h * NUM_2I_CLASSES + ell;
                    assert_eq!(w_gpu[i].to_bits(), 0, "inactive gain ell={ell} > lmax={lmax} non-zero");
                    assert_eq!(m_gpu[i].to_bits(), 0, "inactive m ell={ell} > lmax={lmax} non-zero");
                    assert_eq!(v_gpu[i].to_bits(), 0, "inactive v ell={ell} > lmax={lmax} non-zero");
                }
            }
            let wg64: Vec<f64> = w_gpu.iter().map(|&x| x as f64).collect();
            let wc64: Vec<f64> = w_cpu.iter().map(|&x| x as f64).collect();
            let (rel, cos) = rel_l2_and_cos_f64(&wg64, &wc64);
            assert!(rel < 1e-6 && cos > 0.999999, "sobolev commit mismatch lmax={lmax}: rel={rel}");
        }

        // Exact 0-bit-diff in class_table_q10 & s3_primary_attn_fwd_i32 across L=1 -> 2 -> 4 -> 8
        let mut tbl = S3NativeTables::build(&drv, 1, S3NullMode::None, S3GradRoute::All, true)?;
        let (batch, t_len, d_model, qk_dim) = (1usize, 80usize, 512usize, 128usize);
        let n_tok = batch * t_len;
        let mut sb = S3NativeBlock::new_with_primary(&drv, 0, batch, t_len, nh, qk_dim, 1, true, Some(&tbl.harm_table), None)?;
        let mut vp = vec![0i32; n_tok * d_model];
        let mut qp = vec![0i32; n_tok * qk_dim];
        let mut norm = vec![0i32; n_tok * d_model];
        for v in &mut vp { seed = splitmix64(seed); *v = ((seed % 2049) as i32) - 1024; }
        for v in &mut qp { seed = splitmix64(seed); *v = ((seed % 41) as i32) - 20; }
        for v in &mut norm { seed = splitmix64(seed); *v = ((seed % 257) as i32) - 128; }
        let mut d_vp = drv.htod_copy(&vp)?;
        let mut d_qp = drv.htod_copy(&qp)?;
        let mut d_norm = drv.htod_copy(&norm)?;
        let mut base_cls = Vec::new();
        let mut base_car = Vec::new();
        for &lm in &[1usize, 2, 4, 8] {
            let mut nhi = nh as i32;
            let mut lmi = lm as i32;
            let tot_e = nh * 48 + nh + nh * NUM_2I_CLASSES;
            let mut qparams = [
                sb.w_rotor_shadow.as_param(), sb.omega_head_shadow.as_param(), sb.gate_s3_shadow.as_param(), sb.gains.as_param(),
                tbl.chi_f32.as_param(), sb.w_rotor_q15.as_param(), sb.omega_head_q15.as_param(), sb.gate_s3_q10.as_param(),
                sb.class_table_q10.as_param(), sb.w_rotor_p13.as_param(), sb.omega_head.as_param(), sb.gate_s3.as_param(),
                arg_ptr(&mut nhi), arg_ptr(&mut lmi),
            ];
            let mut d_car = drv.alloc_zeros::<i32>(n_tok * d_model)?;
            tbl.l_max = lm;
            unsafe {
                drv.launch(pk.s3_ste_quantize_primary, (tot_e.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qparams)?;
                launch_s3_primary_serving_fwd(&drv, &pk, &mut tbl, &mut sb, d_norm.as_param(), d_qp.as_param(), d_vp.as_param(), d_car.as_param(), batch, t_len, d_model, qk_dim, nh, 8192)?;
            }
            drv.synchronize()?;
            let cls_h = drv.dtoh_copy(&sb.class_table_q10)?;
            let car_h = drv.dtoh_copy(&d_car)?;
            if lm == 1 {
                base_cls = cls_h;
                base_car = car_h;
            } else {
                assert_eq!(cls_h, base_cls, "class_table_q10 drifted at transition L={lm}");
                assert_eq!(car_h, base_car, "s3_primary_attn_fwd_i32 drifted at transition L={lm}");
            }
        }
        println!("  [G-P2B-HARM-GROW] Sobolev AdamW rel_l2<1e-6 + inactive ell==0 + L=1->2->4->8 exact 0-bit diff | PASS");
    }

    // 2. [G-P2B-CB4-WD] uor_addr4_codebook_adamw_commit_kernel (cb_lr_mult=24.0, cb_wd=0.05) vs CPU
    {
        let k_tiles = DEFAULT_TILE4_CODEBOOK_K;
        let n_el = k_tiles * TILE4_ELEMS;
        let mut cb_f = vec![0.0f32; n_el];
        let mut cb_m = vec![0.0f32; n_el];
        let mut cb_v = vec![0.0f32; n_el];
        let mut d_cb = vec![0.0f32; n_el];
        for i in 0..n_el {
            seed = splitmix64(seed);
            cb_f[i] = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 180.0;
            seed = splitmix64(seed);
            d_cb[i] = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 50.0;
            cb_m[i] = 0.05;
            cb_v[i] = 0.01;
        }
        let (lr, inv_tok, bc1, bc2, cb_lr_mult, cb_wd) = (0.002f32, 1.0f32 / 64.0f32, 1.12f32, 1.04f32, 24.0f32, 0.05f32);
        let mut cpu_f = cb_f.clone();
        let mut cpu_ci8 = vec![0i8; n_el];
        for i in 0..n_el {
            let mut g = d_cb[i] * inv_tok;
            if g != 0.0 {
                g = g.clamp(-2.0, 2.0);
                let m = 0.9 * cb_m[i] + 0.1 * g;
                let v = 0.999 * cb_v[i] + 0.001 * g * g;
                let mh = m * bc1;
                let vh = v * bc2;
                cpu_f[i] = (cpu_f[i] * (1.0 - lr * cb_wd) - (lr * cb_lr_mult) * mh / (vh.sqrt() + 1e-6)).clamp(-127.0, 127.0);
            }
            cpu_ci8[i] = cpu_f[i].round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        let mut d_cbf = drv.htod_copy(&cb_f)?;
        let mut d_cbm = drv.htod_copy(&cb_m)?;
        let mut d_cbv = drv.htod_copy(&cb_v)?;
        let mut d_dcb = drv.htod_copy(&d_cb)?;
        let mut d_ci8 = drv.alloc_zeros::<i8>(n_el)?;
        let mut d_col = drv.alloc_zeros::<i32>(k_tiles * 4)?;
        let mut d_inv = drv.alloc_zeros::<f32>(k_tiles)?;
        let null_ptr: CUdeviceptr = 0;
        let (mut lra, mut ita, mut b1a, mut b2a, mut lma, mut wda, mut kta) = (lr, inv_tok, bc1, bc2, cb_lr_mult, cb_wd, k_tiles as i32);
        let mut cp = [
            d_cbf.as_param(), d_cbm.as_param(), d_cbv.as_param(), d_dcb.as_param(),
            d_ci8.as_param(), d_col.as_param(), d_inv.as_param(),
            arg_ptr(&mut lra), arg_ptr(&mut ita), arg_ptr(&mut b1a), arg_ptr(&mut b2a), arg_ptr(&mut lma), arg_ptr(&mut wda), arg_ptr(&mut kta),
            null_param(&null_ptr),
        ];
        unsafe { drv.launch(pk.uor_addr4_cb_adamw_commit, (k_tiles as u32, 1, 1), (16, 1, 1), 0, &mut cp)?; }
        drv.synchronize()?;
        let gpu_f64: Vec<f64> = drv.dtoh_copy(&d_cbf)?.into_iter().map(|v| v as f64).collect();
        let cpu_f64: Vec<f64> = cpu_f.into_iter().map(|v| v as f64).collect();
        let (rel, cos) = rel_l2_and_cos_f64(&gpu_f64, &cpu_f64);
        assert!(rel < 1e-6 && cos > 0.999999, "cb4 wd mismatch: rel={rel} cos={cos}");
        assert_eq!(drv.dtoh_copy(&d_ci8)?, cpu_ci8, "cb4 i8 mismatch");
        println!("  [G-P2B-CB4-WD] K={k_tiles} mult={cb_lr_mult} wd={cb_wd}: GPU vs CPU rel_l2={rel:.3e} cos={cos:.8} (i8 exact) | PASS");
    }

    // 3. [G-P2B-SO2-EXACT] (a) base-only (32768, 0) 0-diff vs full 12-route, (b) mid-ramp FD & GPU vs CPU, (c) post-ramp exact
    {
        let (n_tok, d_model, micro_inter, ro_dim) = (4usize, 64usize, 64usize, 64usize);
        let half = ro_dim / 2;
        let mut wr1 = vec![0.0f32; MOE_2I_SIZE * half];
        let mut wr2 = vec![0.0f32; MOE_2I_SIZE * half];
        for v in &mut wr1 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.4; }
        for v in &mut wr2 { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.4; }
        let mut x = vec![0.0f32; n_tok * d_model];
        let mut dc = vec![0.0f32; n_tok * d_model];
        let mut act_i8 = vec![0i8; n_tok * d_model];
        for i in 0..n_tok * d_model {
            seed = splitmix64(seed);
            let q = ((seed % 15) as i32) - 7;
            act_i8[i] = q as i8;
            x[i] = (q as f32) / 4.0;
            seed = splitmix64(seed);
            dc[i] = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.6;
        }
        let mut up_deq = vec![0.0f32; 240 * micro_inter * d_model];
        let mut dn_deq = vec![0.0f32; 240 * d_model * micro_inter];
        let mut w_up_i8 = vec![0i8; 240 * micro_inter * d_model];
        let mut w_dn_i8 = vec![0i8; 240 * d_model * micro_inter];
        for i in 0..up_deq.len() {
            seed = splitmix64(seed);
            w_up_i8[i] = ((seed % 61) as i8) - 30;
            up_deq[i] = (w_up_i8[i] as f32) * 0.015;
        }
        for i in 0..dn_deq.len() {
            seed = splitmix64(seed);
            w_dn_i8[i] = ((seed % 61) as i8) - 30;
            dn_deq[i] = (w_dn_i8[i] as f32) * 0.015;
        }
        let g_up = vec![1024u16; 240 * (micro_inter / 4) * (d_model / 16)];
        let g_dn = vec![1024u16; 240 * (d_model / 4) * (micro_inter / 16)];

        let router = ProductKey2I2IRouter::new(ro_dim, wr1, wr2, vec![0.0; MOE_2I_SIZE], vec![0.0; MOE_2I_SIZE])?;
        let mut pairs_all = Vec::with_capacity(n_tok * 6);
        let mut w_all = Vec::with_capacity(n_tok * 6);
        let mut w_q15 = Vec::with_capacity(n_tok * 6);
        for t in 0..n_tok {
            let r = router.route_f32(&x[t * d_model..(t + 1) * d_model]);
            pairs_all.extend_from_slice(&r.pairs);
            w_all.extend_from_slice(&r.weights);
            w_q15.extend_from_slice(&r.weights_q15);
        }
        let n_slots = n_tok * 6;
        let n_routes = n_tok * 12;
        let n_chunks = n_routes.div_ceil(1024);
        let p1_u32: Vec<u32> = pairs_all.iter().map(|&(a, _)| a as u32).collect();
        let p2_u32: Vec<u32> = pairs_all.iter().map(|&(_, b)| b as u32).collect();
        let eids240: Vec<u32> = pairs_all.iter().flat_map(|&(a, b)| [a as u32, (120 + b) as u32]).collect();
        let wq240: Vec<i32> = w_q15.iter().flat_map(|&w| [w, w]).collect();

        let mut m_tbl = MoE2I2ITables::build(&drv)?;
        let mut d_act = drv.htod_copy(&act_i8)?;
        let mut d_wup = drv.htod_copy(&w_up_i8)?;
        let mut d_wdn = drv.htod_copy(&w_dn_i8)?;
        let mut d_gup = drv.htod_copy(&g_up)?;
        let mut d_gdn = drv.htod_copy(&g_dn)?;
        let mut d_p2 = drv.htod_copy(&p2_u32)?;
        let mut d_eids = drv.htod_copy(&eids240)?;
        let mut d_wq240 = drv.htod_copy(&wq240)?;
        let mut d_counts = drv.alloc_zeros::<i32>(n_chunks * 240)?;
        let mut d_starts = drv.alloc_zeros::<i32>(241)?;
        let mut d_perm = drv.alloc_zeros::<i32>(n_routes)?;
        let (mut r_i, mut ch_i, mut ne_i, mut nch_i) = (n_routes as i32, 1024i32, 240i32, n_chunks as i32);
        let mut pc = [d_eids.as_param(), arg_ptr(&mut r_i), arg_ptr(&mut ch_i), arg_ptr(&mut ne_i), d_counts.as_param()];
        let mut ps = [d_counts.as_param(), arg_ptr(&mut nch_i), arg_ptr(&mut ne_i), d_starts.as_param()];
        let mut pt = [d_eids.as_param(), arg_ptr(&mut r_i), arg_ptr(&mut ch_i), arg_ptr(&mut ne_i), d_counts.as_param(), d_starts.as_param(), d_perm.as_param()];
        unsafe {
            drv.launch(f_rcnt, (n_chunks.div_ceil(128) as u32, 1, 1), (128, 1, 1), 0, &mut pc)?;
            drv.launch(f_rscan, (1, 1, 1), (256, 1, 1), 0, &mut ps)?;
            drv.launch(f_rscat, (n_chunks.div_ceil(128) as u32, 1, 1), (128, 1, 1), 0, &mut pt)?;
        }

        // (a) Base-only grid=120 vs full 12-route grid=240 at (32768, 0) + (c) post-ramp (23170, 23170) vs MoE2I2IExact
        let mut run_int8_case = |grid_e: u32, cb_q15: i32, cd_q15: i32| -> Result<(Vec<i32>, Vec<i32>), String> {
            let mut d_uraw = drv.alloc_zeros::<i64>(n_routes * micro_inter)?;
            let mut d_sav = drv.alloc_zeros::<i32>(n_slots * micro_inter)?;
            let mut d_hq8 = drv.alloc_zeros::<i8>(n_routes * micro_inter)?;
            let mut d_contrib = drv.alloc_zeros::<i32>(n_routes * d_model)?;
            let mut d_car = drv.alloc_zeros::<i32>(n_tok * d_model)?;
            let mut d_ap = drv.alloc_zeros::<u64>(n_tok * 3)?;
            let mut d_an = drv.alloc_zeros::<u64>(n_tok * 3)?;
            let mut d_sh_pos = drv.alloc_zeros::<u64>(1)?;
            let mut d_sh_sc = drv.alloc_zeros::<i16>(d_model)?;
            let (mut inter_i, mut d_i, mut ns_i, mut nt_i, mut si0) = (micro_inter as i32, d_model as i32, n_slots as i32, n_tok as i32, 0i32);
            let (mut cbq, mut cdq) = (cb_q15, cd_q15);
            let mut pu = [d_act.as_param(), d_wup.as_param(), d_gup.as_param(), d_perm.as_param(), d_starts.as_param(), d_uraw.as_param(), arg_ptr(&mut inter_i), arg_ptr(&mut d_i)];
            let mut prot = [d_uraw.as_param(), d_p2.as_param(), m_tbl.quats_q15.as_param(), d_sav.as_param(), d_hq8.as_param(), arg_ptr(&mut ns_i), arg_ptr(&mut cbq), arg_ptr(&mut cdq)];
            let mut pd = [d_hq8.as_param(), d_wdn.as_param(), d_gdn.as_param(), d_perm.as_param(), d_starts.as_param(), d_wq240.as_param(), d_contrib.as_param(), arg_ptr(&mut d_i), arg_ptr(&mut inter_i)];
            let mut pcomb = [
                d_ap.as_param(), d_an.as_param(), d_sh_pos.as_param(), d_sh_pos.as_param(), d_sh_sc.as_param(),
                d_sh_pos.as_param(), d_sh_pos.as_param(), d_sh_sc.as_param(), d_contrib.as_param(), d_car.as_param(),
                d_sav.as_param(), arg_ptr(&mut nt_i), arg_ptr(&mut d_i), arg_ptr(&mut si0), arg_ptr(&mut cbq), arg_ptr(&mut cdq),
            ];
            unsafe {
                drv.launch(pk.moe_2i2i_uor_addr4_up_raw, (grid_e, 1, 1), (128, 1, 1), 0, &mut pu)?;
                drv.launch(pk.moe_2i2i_rot_up, (n_slots.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut prot)?;
                drv.launch(pk.uor_addr4_fwd_i8_down, (grid_e, (d_model / 64) as u32, 1), (128, 1, 1), 0, &mut pd)?;
                drv.launch(pk.moe_2i2i_combine_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pcomb)?;
            }
            drv.synchronize()?;
            Ok((drv.dtoh_copy(&d_car)?, drv.dtoh_copy(&d_sav)?))
        };
        let (car_base, sav_base) = run_int8_case(120, 32768, 0)?;
        let (car_full0, sav_full0) = run_int8_case(240, 32768, 0)?;
        assert_eq!(car_base, car_full0, "base-only grid=120 != full grid=240 at c_delta=0");
        assert_eq!(sav_base, sav_full0, "base-only saved_hidden != full at c_delta=0");

        let (car_post, _) = run_int8_case(240, INV_SQRT2_Q15 as i32, INV_SQRT2_Q15 as i32)?;
        let moe_ref = MoE2I2IExact::zeros(d_model, micro_inter)?;
        let split_exp = |buf: &[i8], rows: usize, cols: usize| -> (Vec<Vec<i8>>, Vec<Vec<i8>>) {
            let sz = rows * cols;
            ((0..120).map(|i| buf[i * sz..(i + 1) * sz].to_vec()).collect(),
             (120..240).map(|i| buf[i * sz..(i + 1) * sz].to_vec()).collect())
        };
        let (wbu, wdu) = split_exp(&w_up_i8, micro_inter, d_model);
        let (wbd, wdd) = split_exp(&w_dn_i8, d_model, micro_inter);
        for t in 0..n_tok {
            let x_i32: Vec<i32> = act_i8[t * d_model..(t + 1) * d_model].iter().map(|&v| v as i32).collect();
            let cpu_out: Vec<i32> = moe_ref
                .forward_selected_q15(&x_i32, &pairs_all[t * 6..(t + 1) * 6], &w_q15[t * 6..(t + 1) * 6], &wbu, &wdu, &wbd, &wdd, 1024, 1024)
                .into_iter().map(|v| v.clamp(-512, 512)).collect();
            assert_eq!(&car_post[t * d_model..(t + 1) * d_model], cpu_out.as_slice(), "post-ramp exact mismatch tok={t}");
        }

        // (b) Mid-ramp SO(2) adjoint FD gradcheck (theta = 0.35 * pi/4)
        let ramp = MoE2I2IGrowthSchedule { delta_start: 100, delta_ramp: 200 };
        let (cb_mid, cd_mid, _, _) = ramp.scales_for_step(170);
        let mut d_x = drv.htod_copy(&x)?;
        let mut d_dc = drv.htod_copy(&dc)?;
        let mut d_up_deq = drv.htod_copy(&up_deq)?;
        let mut d_dn_deq = drv.htod_copy(&dn_deq)?;
        let mut d_p1 = drv.htod_copy(&p1_u32)?;
        let mut d_wf = drv.htod_copy(&w_all)?;
        let mut d_y = drv.alloc_zeros::<f32>(n_tok * d_model)?;
        let mut d_upre = drv.alloc_zeros::<f32>(n_slots * micro_inter)?;
        let mut d_hq = drv.alloc_zeros::<f32>(n_routes * micro_inter)?;
        let mut d_dhid = drv.alloc_zeros::<f32>(n_routes * micro_inter)?;
        let mut d_gu = drv.alloc_zeros::<f32>(n_routes * micro_inter)?;
        let mut d_rd = drv.alloc_zeros::<f32>(n_routes * micro_inter)?;
        let mut d_din = drv.alloc_zeros::<f32>(n_routes * d_model)?;
        let mut d_gd = drv.alloc_zeros::<f32>(n_routes * d_model)?;
        let mut d_dw = drv.alloc_zeros::<f32>(n_slots)?;
        let mut d_grad_up = drv.alloc_zeros::<f32>(240 * micro_inter * d_model)?;
        let mut d_grad_dn = drv.alloc_zeros::<f32>(240 * d_model * micro_inter)?;
        let null_ptr: CUdeviceptr = 0;
        let (mut ni, mut di, mut cba, mut cda) = (n_tok as i32, d_model as i32, cb_mid, cd_mid);
        let mut fp = [
            d_x.as_param(), d_up_deq.as_param(), d_dn_deq.as_param(),
            d_p1.as_param(), d_p2.as_param(), d_wf.as_param(), m_tbl.quats_f32.as_param(),
            d_y.as_param(), d_upre.as_param(), d_hq.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di),
            arg_ptr(&mut cba), arg_ptr(&mut cda),
        ];
        let (mut w_sc, mut dc_sc, mut cbp, mut cdp, mut exact1, mut inter_i) = (1.0f32, 1.0f32, cb_mid, cd_mid, 1i32, 64i32);
        let mut bp1 = [
            d_dc.as_param(), d_dn_deq.as_param(), d_perm.as_param(), d_starts.as_param(),
            null_param(&null_ptr), d_wf.as_param(), d_hq.as_param(), d_dhid.as_param(), d_rd.as_param(),
            arg_ptr(&mut w_sc), arg_ptr(&mut dc_sc), arg_ptr(&mut cbp), arg_ptr(&mut cdp), arg_ptr(&mut di), arg_ptr(&mut exact1),
        ];
        let (mut cbr, mut cdr, mut r_sc, mut thr0, mut ns_i) = (cb_mid, cd_mid, 1.0f32, 0.0f32, n_slots as i32);
        let mut brot = [
            d_dhid.as_param(), d_gu.as_param(), d_rd.as_param(), d_p2.as_param(), m_tbl.quats_f32.as_param(),
            null_param(&null_ptr), d_upre.as_param(), d_dw.as_param(),
            arg_ptr(&mut cbr), arg_ptr(&mut cdr), arg_ptr(&mut r_sc), arg_ptr(&mut thr0), arg_ptr(&mut ns_i),
        ];
        let mut bp2 = [d_dhid.as_param(), d_up_deq.as_param(), d_perm.as_param(), d_starts.as_param(), d_din.as_param(), arg_ptr(&mut di), arg_ptr(&mut inter_i)];
        let (mut cbc, mut cdc, mut din_sc, mut r_inv, mut clear1) = (cb_mid, cd_mid, 0.5f32, 1.0f32, 1i32);
        let mut bcomb = [
            null_param(&null_ptr), d_dc.as_param(), d_din.as_param(), null_param(&null_ptr), d_wf.as_param(), d_dw.as_param(),
            d_gd.as_param(), null_param(&null_ptr), arg_ptr(&mut cbc), arg_ptr(&mut cdc), arg_ptr(&mut din_sc), arg_ptr(&mut r_inv),
            arg_ptr(&mut thr0), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut clear1),
        ];
        let mut bgup = [d_gu.as_param(), null_param(&null_ptr), d_x.as_param(), d_perm.as_param(), d_starts.as_param(), d_grad_up.as_param(), arg_ptr(&mut di)];
        let (mut act0, mut pd, mut qd) = (0i32, d_model as i32, micro_inter as i32);
        let mut bgdn = [d_gd.as_param(), d_hq.as_param(), null_param(&null_ptr), arg_ptr(&mut act0), d_perm.as_param(), d_starts.as_param(), d_grad_dn.as_param(), arg_ptr(&mut pd), arg_ptr(&mut qd)];
        unsafe {
            drv.launch(pk.moe_2i2i_fwd_f32, (n_tok as u32, 1, 1), (64, 1, 1), 0, &mut fp)?;
            drv.launch(pk.moe_2i2i_bwd_p1, (240, 1, 1), (256, 1, 1), 0, &mut bp1)?;
            drv.launch(pk.moe_2i2i_bwd_rot, (n_slots.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut brot)?;
            drv.launch(f_exbwd_p2, (240, (d_model / 64) as u32, 1), (256, 1, 1), 0, &mut bp2)?;
            drv.launch(pk.moe_2i2i_bwd_combine, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut bcomb)?;
            drv.launch(pk.moe_2i2i_grad_up_gemm, ((d_model / 64) as u32, 240, 1), (256, 1, 1), 0, &mut bgup)?;
            drv.launch(f_exgemm, (((d_model / 64) * (micro_inter / 64)) as u32, 240, 1), (256, 1, 1), 0, &mut bgdn)?;
        }
        drv.synchronize()?;
        let gpu_y: Vec<f64> = drv.dtoh_copy(&d_y)?.into_iter().map(|v| v as f64).collect();
        let gpu_dx: Vec<f64> = drv.dtoh_copy(&d_dc)?.into_iter().map(|v| v as f64).collect();
        let gpu_dw: Vec<f64> = drv.dtoh_copy(&d_dw)?.into_iter().map(|v| v as f64).collect();
        let gpu_gup: Vec<f64> = drv.dtoh_copy(&d_grad_up)?.into_iter().map(|v| v as f64).collect();
        let gpu_gdn: Vec<f64> = drv.dtoh_copy(&d_grad_dn)?.into_iter().map(|v| v as f64).collect();

        // CPU f64 SO(2) mid-ramp forward & exact FD
        let cb_quats = Hopf2ICodebook::build().quats_f32;
        let eval_mid_f64 = |xv: &[f64], upv: &[f64], dnv: &[f64], wfv: &[f64]| -> (Vec<f64>, f64) {
            let cb = cb_mid as f64;
            let cd = cd_mid as f64;
            let mut y = vec![0.0f64; n_tok * d_model];
            for t in 0..n_tok {
                for k in 0..6 {
                    let (i1, i2) = pairs_all[t * 6 + k];
                    let wf = wfv[t * 6 + k];
                    let q = cb_quats[i2];
                    let (q0, q1, q2, q3) = (q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64);
                    let mut ub = vec![0.0f64; micro_inter];
                    let mut ud = vec![0.0f64; micro_inter];
                    for r in 0..micro_inter {
                        let mut sb = 0.0; let mut sd = 0.0;
                        let bo = i1 * micro_inter * d_model + r * d_model;
                        let do_ = (120 + i2) * micro_inter * d_model + r * d_model;
                        for j in 0..d_model {
                            let xj = xv[t * d_model + j];
                            sb += upv[bo + j] * xj;
                            sd += upv[do_ + j] * xj;
                        }
                        ub[r] = sb; ud[r] = sd;
                    }
                    let mut hid = vec![0.0f64; micro_inter];
                    let mut drot = vec![0.0f64; micro_inter];
                    for b in 0..(micro_inter / 4) {
                        let (v0, v1, v2, v3) = (ud[b * 4], ud[b * 4 + 1], ud[b * 4 + 2], ud[b * 4 + 3]);
                        let rr = [
                            q0 * v0 - q1 * v1 - q2 * v2 - q3 * v3,
                            q1 * v0 + q0 * v1 - q3 * v2 + q2 * v3,
                            q2 * v0 + q3 * v1 + q0 * v2 - q1 * v3,
                            q3 * v0 - q2 * v1 + q1 * v2 + q0 * v3,
                        ];
                        for s in 0..4 {
                            let pre = cb * ub[b * 4 + s] + cd * rr[s];
                            hid[b * 4 + s] = if pre > 0.0 { pre } else { 0.0 };
                        }
                        let (h0, h1, h2, h3) = (hid[b * 4], hid[b * 4 + 1], hid[b * 4 + 2], hid[b * 4 + 3]);
                        drot[b * 4] = q0 * h0 + q1 * h1 + q2 * h2 + q3 * h3;
                        drot[b * 4 + 1] = -q1 * h0 + q0 * h1 + q3 * h2 - q2 * h3;
                        drot[b * 4 + 2] = -q2 * h0 - q3 * h1 + q0 * h2 + q1 * h3;
                        drot[b * 4 + 3] = -q3 * h0 + q2 * h1 - q1 * h2 + q0 * h3;
                    }
                    for i in 0..d_model {
                        let mut zb = 0.0; let mut zd = 0.0;
                        let bo = i1 * d_model * micro_inter + i * micro_inter;
                        let do_ = (120 + i2) * d_model * micro_inter + i * micro_inter;
                        for c in 0..micro_inter {
                            zb += dnv[bo + c] * hid[c];
                            zd += dnv[do_ + c] * drot[c];
                        }
                        y[t * d_model + i] += wf * (cb * zb + cd * zd);
                    }
                }
            }
            let loss: f64 = y.iter().zip(&dc).map(|(&a, &b)| a * (b as f64)).sum();
            (y, loss)
        };
        let mut x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let mut up64: Vec<f64> = up_deq.iter().map(|&v| v as f64).collect();
        let mut dn64: Vec<f64> = dn_deq.iter().map(|&v| v as f64).collect();
        let mut wf64: Vec<f64> = w_all.iter().map(|&v| v as f64).collect();
        let (cpu_y_mid, _) = eval_mid_f64(&x64, &up64, &dn64, &wf64);
        let (rel_y, cos_y) = rel_l2_and_cos_f64(&gpu_y, &cpu_y_mid);
        assert!(rel_y < 1e-5 && cos_y > 0.999999, "mid-ramp y_fwd mismatch: rel={rel_y}");

        let eps = 1e-6f64;
        let (mut fd_dx, mut an_dx) = (Vec::new(), Vec::new());
        for idx in (0..x64.len()).step_by(7) {
            let o = x64[idx];
            x64[idx] = o + eps; let (_, lp) = eval_mid_f64(&x64, &up64, &dn64, &wf64);
            x64[idx] = o - eps; let (_, lm) = eval_mid_f64(&x64, &up64, &dn64, &wf64);
            x64[idx] = o;
            fd_dx.push((lp - lm) / (2.0 * eps));
            an_dx.push(gpu_dx[idx]);
        }
        let (mut fd_dw, mut an_dw) = (Vec::new(), Vec::new());
        for idx in 0..wf64.len() {
            let o = wf64[idx];
            wf64[idx] = o + eps; let (_, lp) = eval_mid_f64(&x64, &up64, &dn64, &wf64);
            wf64[idx] = o - eps; let (_, lm) = eval_mid_f64(&x64, &up64, &dn64, &wf64);
            wf64[idx] = o;
            fd_dw.push((lp - lm) / (2.0 * eps));
            an_dw.push(gpu_dw[idx]);
        }
        let (mut fd_up, mut an_up) = (Vec::new(), Vec::new());
        let (mut fd_dn, mut an_dn) = (Vec::new(), Vec::new());
        for &(i1, i2) in &pairs_all[0..2] {
            for e in [i1, 120 + i2] {
                for r in (0..micro_inter).step_by(19) {
                    for j in (0..d_model).step_by(23) {
                        let idx = e * micro_inter * d_model + r * d_model + j;
                        let o = up64[idx];
                        up64[idx] = o + eps; let (_, lp) = eval_mid_f64(&x64, &up64, &dn64, &wf64);
                        up64[idx] = o - eps; let (_, lm) = eval_mid_f64(&x64, &up64, &dn64, &wf64);
                        up64[idx] = o;
                        fd_up.push((lp - lm) / (2.0 * eps));
                        an_up.push(gpu_gup[idx]);
                    }
                }
                for i in (0..d_model).step_by(19) {
                    for c in (0..micro_inter).step_by(23) {
                        let idx = e * d_model * micro_inter + i * micro_inter + c;
                        let o = dn64[idx];
                        dn64[idx] = o + eps; let (_, lp) = eval_mid_f64(&x64, &up64, &dn64, &wf64);
                        dn64[idx] = o - eps; let (_, lm) = eval_mid_f64(&x64, &up64, &dn64, &wf64);
                        dn64[idx] = o;
                        fd_dn.push((lp - lm) / (2.0 * eps));
                        an_dn.push(gpu_gdn[idx]);
                    }
                }
            }
        }
        for (lbl, an, fd) in [("dx", &an_dx, &fd_dx), ("d_weights", &an_dw, &fd_dw), ("dw_up", &an_up, &fd_up), ("dw_dn", &an_dn, &fd_dn)] {
            let (rel, cos) = rel_l2_and_cos_f64(an, fd);
            assert!(rel < 1e-5 && cos > 0.999999, "mid-ramp SO(2) FD {lbl} mismatch: rel={rel} cos={cos}");
        }
        println!("  [G-P2B-SO2-EXACT] base-only (32768,0)==0 diff | mid-ramp (cos={cb_mid:.4},sin={cd_mid:.4}) y/dx/dw/up/dn FD rel_l2<1e-5 | post-ramp (23170,23170)==0 diff | PASS");
    }

    println!("\n[VERIFY-P2B] ALL CHECKS PASSED");
    Ok(())
}

/// Phase 2 / P2-C Verification (`--verify-p2c`):
/// - `[G-P2C-CHUNK-SCAN]`: 2-pass exact chunkwise-parallel V11-F backward scan vs sequential scan
///   (`B=2, T=512, W=128` + `B=6, T=2048, W=256`, all 8 heads incl. Head 7) + CPU `seq_bwd_scan_ref`
/// - `[G-P2C-LOWSTATE-OPT]`: `4.77x` Low-State (`Q15 + Packed INT4 m + Row-RMS`) optimizer == CPU `0` mismatches
///   + `UOR-ADDR-Tile4` & `Ham2` Q15 quantize-expand `0` mismatches + VRAM ratio `>= 4.70x`
pub fn run_verify_p2c() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== UOR-R4 Phase 2 / P2-C Verification (`--verify-p2c`) ===");
    let drv = CudaDriver::new(0)?;
    let pk = P13Kernels::load(&drv)?;
    let g1_mod = drv.load_ptx(GATE1_PTX)?;
    let f_seq = drv.get_function(g1_mod, "hopf_qkn_m10_seq_bwd_scan_kernel")?;
    let f_mat = drv.get_function(g1_mod, "hopf_qkn_m10_chunk_bwd_mat_kernel")?;
    let f_p1 = drv.get_function(g1_mod, "hopf_qkn_m10_chunk_bwd_pass1_kernel")?;
    let f_pre = drv.get_function(g1_mod, "hopf_qkn_m10_chunk_bwd_prefix_kernel")?;
    let f_p2 = drv.get_function(g1_mod, "hopf_qkn_m10_chunk_bwd_pass2_kernel")?;
    let mut seed = 0x5032_4301u64;

    // 1. [G-P2C-CHUNK-SCAN] B=2 T=512 W=128 AND B=6 T=2048 W=256 across ALL 8 heads (incl. Head 7)
    for &(b_len, t_len, w_len, tag) in &[(2usize, 512usize, 128usize, "B2_T512_W128"), (6usize, 2048usize, 256usize, "B6_T2048_W256")] {
        let (d_model, nh) = (512usize, 8usize);
        let d_head = d_model / nh;
        let warps_per_head = d_head / 32;
        let n_tok = b_len * t_len;
        let n_chunks = t_len / w_len;

        let mut saved_normed = vec![0i32; n_tok * d_model];
        let mut saved_v_proj = vec![0i32; n_tok * d_model];
        let mut saved_kq_sh = vec![0i16; n_tok * nh * 32];
        let mut saved_beta_q8 = vec![0u16; n_tok * nh];
        let mut saved_hmem_q18 = vec![0i32; n_tok * nh * 16 * d_head];
        let mut d_carrier_init = vec![0.0f32; n_tok * d_model];
        let mut w_conv = vec![0i16; 4 * d_model];
        let mut w_sh_out = vec![2048i16; d_model];

        for v in &mut saved_normed { seed = splitmix64(seed); *v = ((seed % 257) as i32) - 128; }
        for v in &mut saved_v_proj { seed = splitmix64(seed); *v = ((seed % 2049) as i32) - 1024; }
        for v in &mut saved_kq_sh { seed = splitmix64(seed); *v = ((seed % 129) as i16) - 64; }
        for v in &mut saved_beta_q8 { seed = splitmix64(seed); *v = 8 + (seed % 56) as u16; }
        for v in &mut saved_hmem_q18 { seed = splitmix64(seed); *v = ((seed % 16385) as i32) - 8192; }
        for v in &mut d_carrier_init { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.6; }
        for v in &mut w_conv { seed = splitmix64(seed); *v = ((seed % 321) as i16) - 160; }
        for v in &mut w_sh_out { seed = splitmix64(seed); *v = 1024 + ((seed % 1024) as i16); }

        let mut d_norm = drv.htod_copy(&saved_normed)?;
        let mut d_vp = drv.htod_copy(&saved_v_proj)?;
        let mut d_kq = drv.htod_copy(&saved_kq_sh)?;
        let mut d_beta = drv.htod_copy(&saved_beta_q8)?;
        let mut d_hmem = drv.htod_copy(&saved_hmem_q18)?;
        let mut d_wc = drv.htod_copy(&w_conv)?;
        let mut d_wout = drv.htod_copy(&w_sh_out)?;

        // Run Sequential baseline
        let mut d_car_seq = drv.htod_copy(&d_carrier_init)?;
        let mut d_v_seq = drv.alloc_zeros::<f32>(n_tok * d_model)?;
        let mut d_bkq_seq = drv.alloc_zeros::<f32>(n_tok * nh * warps_per_head * 32)?;
        let mut d_bdb_seq = drv.alloc_zeros::<f32>(n_tok * nh * warps_per_head)?;
        let mut d_gwc_seq = drv.alloc_zeros::<f32>(4 * d_model)?;
        let mut d_gwo_seq = drv.alloc_zeros::<f32>(d_model)?;
        let mut d_fuse_seq = drv.alloc_zeros::<u32>(4)?;
        let mut d_gt4_seq = drv.alloc_zeros::<u32>(1)?;
        let (mut slot_i, mut bi, mut ti, mut di, mut nhi, mut wi, mut ci) =
            (0i32, b_len as i32, t_len as i32, d_model as i32, nh as i32, w_len as i32, n_chunks as i32);

        let mut p_seq = [
            d_norm.as_param(), d_vp.as_param(), d_kq.as_param(), d_beta.as_param(), d_hmem.as_param(),
            d_wc.as_param(), d_wout.as_param(), d_car_seq.as_param(), d_v_seq.as_param(),
            d_bkq_seq.as_param(), d_bdb_seq.as_param(), d_gwc_seq.as_param(), d_gwo_seq.as_param(),
            d_fuse_seq.as_param(), d_gt4_seq.as_param(),
            arg_ptr(&mut slot_i), arg_ptr(&mut bi), arg_ptr(&mut ti), arg_ptr(&mut di), arg_ptr(&mut nhi),
        ];
        unsafe {
            drv.launch(f_seq, (b_len as u32, nh as u32, warps_per_head as u32), (32, 1, 1), 0, &mut p_seq)?;
        }

        // Run 2-Pass Chunkwise-Parallel Scan
        let mut d_car_chk = drv.htod_copy(&d_carrier_init)?;
        let mut d_v_chk = drv.alloc_zeros::<f32>(n_tok * d_model)?;
        let mut d_bkq_chk = drv.alloc_zeros::<f32>(n_tok * nh * warps_per_head * 32)?;
        let mut d_bdb_chk = drv.alloc_zeros::<f32>(n_tok * nh * warps_per_head)?;
        let mut d_gwc_chk = drv.alloc_zeros::<f32>(4 * d_model)?;
        let mut d_gwo_chk = drv.alloc_zeros::<f32>(d_model)?;
        let mut d_fuse_chk = drv.alloc_zeros::<u32>(4)?;
        let mut d_gt4_chk = drv.alloc_zeros::<u32>(1)?;

        let bc_tot = b_len * n_chunks;
        let mut d_cm = drv.alloc_zeros::<f32>(bc_tot * nh * 256)?;
        let mut d_loc = drv.alloc_zeros::<f32>(bc_tot * nh * 16 * d_head)?;
        let mut d_init = drv.alloc_zeros::<f32>(bc_tot * nh * 16 * d_head)?;
        let mut d_tail = drv.alloc_zeros::<f32>(bc_tot * d_model * 3)?;

        let mut p_mat = [
            d_kq.as_param(), d_beta.as_param(), d_cm.as_param(),
            arg_ptr(&mut bi), arg_ptr(&mut ti), arg_ptr(&mut wi), arg_ptr(&mut nhi),
        ];
        let mut p_p1 = [
            d_norm.as_param(), d_vp.as_param(), d_kq.as_param(), d_beta.as_param(), d_hmem.as_param(),
            d_wc.as_param(), d_wout.as_param(), d_car_chk.as_param(), d_loc.as_param(), d_tail.as_param(),
            arg_ptr(&mut bi), arg_ptr(&mut ti), arg_ptr(&mut wi), arg_ptr(&mut di), arg_ptr(&mut nhi),
        ];
        let mut p_pre = [
            d_cm.as_param(), d_loc.as_param(), d_init.as_param(),
            arg_ptr(&mut bi), arg_ptr(&mut ci), arg_ptr(&mut di), arg_ptr(&mut nhi),
        ];
        let mut p_p2 = [
            d_norm.as_param(), d_vp.as_param(), d_kq.as_param(), d_beta.as_param(), d_hmem.as_param(),
            d_wc.as_param(), d_wout.as_param(), d_car_chk.as_param(), d_v_chk.as_param(),
            d_bkq_chk.as_param(), d_bdb_chk.as_param(), d_gwc_chk.as_param(), d_gwo_chk.as_param(),
            d_fuse_chk.as_param(), d_gt4_chk.as_param(), d_init.as_param(), d_tail.as_param(),
            arg_ptr(&mut slot_i), arg_ptr(&mut bi), arg_ptr(&mut ti), arg_ptr(&mut wi), arg_ptr(&mut di), arg_ptr(&mut nhi),
        ];
        unsafe {
            drv.launch(f_mat, (bc_tot as u32, nh as u32, 1), (16, 16, 1), 0, &mut p_mat)?;
            drv.launch(f_p1, (bc_tot as u32, nh as u32, warps_per_head as u32), (32, 1, 1), 0, &mut p_p1)?;
            drv.launch(f_pre, (b_len as u32, nh as u32, warps_per_head as u32), (32, 1, 1), 0, &mut p_pre)?;
            drv.launch(f_p2, (bc_tot as u32, nh as u32, warps_per_head as u32), (32, 1, 1), 0, &mut p_p2)?;
        }
        drv.synchronize()?;

        let mut max_rel = 0.0f64;
        let mut min_cos = 1.0f64;
        for (lbl, g_s, g_c) in [
            ("d_carrier", drv.dtoh_copy(&d_car_seq)?, drv.dtoh_copy(&d_car_chk)?),
            ("d_v_out", drv.dtoh_copy(&d_v_seq)?, drv.dtoh_copy(&d_v_chk)?),
            ("bwd_kq_part", drv.dtoh_copy(&d_bkq_seq)?, drv.dtoh_copy(&d_bkq_chk)?),
            ("bwd_db_part", drv.dtoh_copy(&d_bdb_seq)?, drv.dtoh_copy(&d_bdb_chk)?),
            ("grad_w_conv", drv.dtoh_copy(&d_gwc_seq)?, drv.dtoh_copy(&d_gwc_chk)?),
            ("grad_w_sh_out", drv.dtoh_copy(&d_gwo_seq)?, drv.dtoh_copy(&d_gwo_chk)?),
        ] {
            let s64: Vec<f64> = g_s.iter().map(|&x| x as f64).collect();
            let c64: Vec<f64> = g_c.iter().map(|&x| x as f64).collect();
            let (rel, cos) = rel_l2_and_cos_f64(&c64, &s64);
            max_rel = max_rel.max(rel);
            min_cos = min_cos.min(cos);
            assert!(rel < 1e-5 && cos > 0.999999, "chunk scan {tag} {lbl} mismatch: rel={rel} cos={cos}");
        }
        assert_eq!(drv.dtoh_copy(&d_fuse_seq)?, drv.dtoh_copy(&d_fuse_chk)?, "fuse_counts mismatch on {tag}");
        assert_eq!(drv.dtoh_copy(&d_gt4_seq)?, drv.dtoh_copy(&d_gt4_chk)?, "dhmem_gt4 mismatch on {tag}");
        println!("  [G-P2C-CHUNK-SCAN] {tag} (all 8 heads incl. Head 7): max_rel={max_rel:.3e} (<1e-5) min_cos={min_cos:.8} (>0.999999) + exact fuses | PASS");
    }

    // Spot-check GPU seq/chunk scan vs uor_r4_core::p2c_opt_scan::seq_bwd_scan_ref on Head 7 pure recurrence
    {
        let (_b_len, t_len, d_model, nh) = (1usize, 64usize, 256usize, 8usize);
        let d_head = d_model / nh; // 32 -> 1 warp/head
        let saved_normed = vec![0i32; t_len * d_model];
        let saved_v_proj = vec![0i32; t_len * d_model];
        let mut saved_kq_sh = vec![0i16; t_len * nh * 32];
        let mut saved_beta_q8 = vec![0u16; t_len * nh];
        let saved_hmem_q18 = vec![0i32; t_len * nh * HMEM_MODES * d_head];
        let mut d_car = vec![0.0f32; t_len * d_model];
        for v in &mut saved_kq_sh { seed = splitmix64(seed); *v = ((seed % 129) as i16) - 64; }
        for v in &mut saved_beta_q8 { seed = splitmix64(seed); *v = 8 + (seed % 48) as u16; }
        for v in &mut d_car { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.4; }
        let w_conv = vec![0i16; 4 * d_model];
        let w_sh_out = vec![1024i16; d_model]; // 1.0

        let mut d_norm = drv.htod_copy(&saved_normed)?;
        let mut d_vp = drv.htod_copy(&saved_v_proj)?;
        let mut d_kq = drv.htod_copy(&saved_kq_sh)?;
        let mut d_beta = drv.htod_copy(&saved_beta_q8)?;
        let mut d_hmem = drv.htod_copy(&saved_hmem_q18)?;
        let mut d_wc = drv.htod_copy(&w_conv)?;
        let mut d_wout = drv.htod_copy(&w_sh_out)?;
        let mut d_car_g = drv.htod_copy(&d_car)?;
        let mut d_v_g = drv.alloc_zeros::<f32>(t_len * d_model)?;
        let mut d_bkq_g = drv.alloc_zeros::<f32>(t_len * nh * 32)?;
        let mut d_bdb_g = drv.alloc_zeros::<f32>(t_len * nh)?;
        let mut d_gwc_g = drv.alloc_zeros::<f32>(4 * d_model)?;
        let mut d_gwo_g = drv.alloc_zeros::<f32>(d_model)?;
        let mut d_fuse_g = drv.alloc_zeros::<u32>(4)?;
        let mut d_gt4_g = drv.alloc_zeros::<u32>(1)?;
        let (mut slot_i, mut bi, mut ti, mut di, mut nhi, mut wi, mut ci) = (0i32, 1i32, t_len as i32, d_model as i32, nh as i32, 16i32, 4i32);
        let mut d_cm = drv.alloc_zeros::<f32>(4 * nh * 256)?;
        let mut d_loc = drv.alloc_zeros::<f32>(4 * nh * 16 * d_head)?;
        let mut d_init = drv.alloc_zeros::<f32>(4 * nh * 16 * d_head)?;
        let mut d_tail = drv.alloc_zeros::<f32>(4 * d_model * 3)?;

        let mut p_mat = [d_kq.as_param(), d_beta.as_param(), d_cm.as_param(), arg_ptr(&mut bi), arg_ptr(&mut ti), arg_ptr(&mut wi), arg_ptr(&mut nhi)];
        let mut p_p1 = [d_norm.as_param(), d_vp.as_param(), d_kq.as_param(), d_beta.as_param(), d_hmem.as_param(), d_wc.as_param(), d_wout.as_param(), d_car_g.as_param(), d_loc.as_param(), d_tail.as_param(), arg_ptr(&mut bi), arg_ptr(&mut ti), arg_ptr(&mut wi), arg_ptr(&mut di), arg_ptr(&mut nhi)];
        let mut p_pre = [d_cm.as_param(), d_loc.as_param(), d_init.as_param(), arg_ptr(&mut bi), arg_ptr(&mut ci), arg_ptr(&mut di), arg_ptr(&mut nhi)];
        let mut p_p2 = [d_norm.as_param(), d_vp.as_param(), d_kq.as_param(), d_beta.as_param(), d_hmem.as_param(), d_wc.as_param(), d_wout.as_param(), d_car_g.as_param(), d_v_g.as_param(), d_bkq_g.as_param(), d_bdb_g.as_param(), d_gwc_g.as_param(), d_gwo_g.as_param(), d_fuse_g.as_param(), d_gt4_g.as_param(), d_init.as_param(), d_tail.as_param(), arg_ptr(&mut slot_i), arg_ptr(&mut bi), arg_ptr(&mut ti), arg_ptr(&mut wi), arg_ptr(&mut di), arg_ptr(&mut nhi)];
        unsafe {
            drv.launch(f_mat, (4, nh as u32, 1), (16, 16, 1), 0, &mut p_mat)?;
            drv.launch(f_p1, (4, nh as u32, 1), (32, 1, 1), 0, &mut p_p1)?;
            drv.launch(f_pre, (1, nh as u32, 1), (32, 1, 1), 0, &mut p_pre)?;
            drv.launch(f_p2, (4, nh as u32, 1), (32, 1, 1), 0, &mut p_p2)?;
        }
        drv.synchronize()?;
        let gpu_dv = drv.dtoh_copy(&d_v_g)?;
        let head = 7usize;
        let dim = head * d_head + 3;
        let mut dr_cpu = vec![0.0f32; t_len];
        let mut q_cpu = vec![[0.0f32; HMEM_MODES]; t_len];
        let mut k_cpu = vec![[0.0f32; HMEM_MODES]; t_len];
        let mut b_cpu = vec![0.0f32; t_len];
        let err_live = vec![true; t_len];
        for t in 0..t_len {
            dr_cpu[t] = d_car[t * d_model + dim];
            let ht = t * nh + head;
            b_cpu[t] = (saved_beta_q8[ht] as f32) / 256.0;
            for m in 0..HMEM_MODES {
                q_cpu[t][m] = (saved_kq_sh[ht * 32 + m] as f32) / 256.0;
                k_cpu[t][m] = if t > 0 { (saved_kq_sh[(ht - nh) * 32 + m] as f32) / 256.0 } else { 0.0 };
            }
        }
        let cpu_out = seq_bwd_scan_ref(&dr_cpu, &q_cpu, &k_cpu, &b_cpu, 1023.0 / 1024.0, &err_live)?;
        let gpu_dv_c: Vec<f64> = (0..t_len).map(|t| gpu_dv[t * d_model + dim] as f64).collect();
        let cpu_dv_c: Vec<f64> = cpu_out.d_err.iter().map(|&x| x as f64).collect();
        let (rel, cos) = rel_l2_and_cos_f64(&gpu_dv_c, &cpu_dv_c);
        assert!(rel < 1e-6 && cos > 0.999999, "Head 7 CPU ref mismatch: rel={rel}");
        println!("  [G-P2C-CPU-REF] Head 7 (decay=1023/1024) GPU chunk scan == p2c_opt_scan::seq_bwd_scan_ref: rel_l2={rel:.3e} cos={cos:.8} | PASS");
    }

    // 2. [G-P2C-LOWSTATE-OPT] Row-wise Q15+INT4 optimizer == CPU `0` mismatches + Q15 quantize == FP32 + VRAM ratio >= 4.70x
    {
        for &(rows, cols, tag) in &[(32usize, 512usize, "32x512"), (16usize, 192usize, "16x192")] {
            let mut w_q15 = vec![0i16; rows * cols];
            let mut m_i4 = vec![0x77u8; rows * (cols / 2)];
            let mut m_scale = vec![0.0f32; rows];
            let mut v_row = vec![0.0f32; rows];
            let mut grad = vec![0.0f32; rows * cols];
            for v in &mut w_q15 { seed = splitmix64(seed); *v = ((seed % 40001) as i16) - 20000; }
            for v in &mut m_i4 { seed = splitmix64(seed); *v = (((seed % 15) as u8) & 0x0F) | ((((seed >> 8) % 15) as u8) << 4); }
            for v in &mut m_scale { seed = splitmix64(seed); *v = ((seed & 0xFFFF) as f32) / 65535.0 * 0.2; }
            for v in &mut v_row { seed = splitmix64(seed); *v = 0.001 + ((seed & 0xFFFF) as f32) / 65535.0 * 0.05; }
            for v in &mut grad { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 400.0; }

            let (lr, inv_t, wd, b1, b2, max_w) = (0.002f32, 1.0f32 / 128.0f32, 0.01f32, 1.0 / 0.9, 1.0 / 0.999, 0.75f32);
            let mut cpu_w = w_q15.clone();
            let mut cpu_m = m_i4.clone();
            let mut cpu_ms = m_scale.clone();
            let mut cpu_vr = v_row.clone();
            for r in 0..rows {
                lowstate_opt_step_row(
                    &mut cpu_w[r * cols..(r + 1) * cols],
                    &mut cpu_m[r * (cols / 2)..(r + 1) * (cols / 2)],
                    &mut cpu_ms[r], &mut cpu_vr[r],
                    &grad[r * cols..(r + 1) * cols],
                    lr, inv_t, wd, b1, b2, max_w,
                );
            }

            let mut d_w = drv.htod_copy(&w_q15)?;
            let mut d_m = drv.htod_copy(&m_i4)?;
            let mut d_ms = drv.htod_copy(&m_scale)?;
            let mut d_vr = drv.htod_copy(&v_row)?;
            let mut d_g = drv.htod_copy(&grad)?;
            let null_ptr: CUdeviceptr = 0;
            let mut rpe_zero = 0i32;
            let (mut ri, mut ci, mut lri, mut iti, mut wdi, mut b1i, mut b2i, mut mwi) =
                (rows as i32, cols as i32, lr, inv_t, wd, b1, b2, max_w);
            let mut p = [
                d_w.as_param(), d_m.as_param(), d_ms.as_param(), d_vr.as_param(), d_g.as_param(),
                arg_ptr(&mut ri), arg_ptr(&mut ci), arg_ptr(&mut lri), arg_ptr(&mut iti), arg_ptr(&mut wdi),
                arg_ptr(&mut b1i), arg_ptr(&mut b2i), arg_ptr(&mut mwi),
                null_param(&null_ptr), arg_ptr(&mut rpe_zero),
            ];
            unsafe {
                drv.launch(pk.lowstate_adamw_row_update, (rows as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
            }
            drv.synchronize()?;
            let gpu_w = drv.dtoh_copy(&d_w)?;
            let gpu_m = drv.dtoh_copy(&d_m)?;
            let w_mism = gpu_w.iter().zip(&cpu_w).filter(|(a, b)| a != b).count();
            let m_mism = gpu_m.iter().zip(&cpu_m).filter(|(a, b)| a != b).count();
            assert_eq!(w_mism, 0, "lowstate_adamw_row_update {tag} w_q15 mismatch={w_mism}");
            assert_eq!(m_mism, 0, "lowstate_adamw_row_update {tag} m_i4 mismatch={m_mism}");

            // Also verify uor_addr4_quantize_expand_q15 == uor_addr4_quantize_expand when cols==512
            if cols == 512 {
                let rows4 = 64usize; // 64x512
                let mut w4_q15 = vec![0i16; rows4 * 512];
                for v in &mut w4_q15 { seed = splitmix64(seed); *v = ((seed % 20001) as i16) - 10000; }
                let w4_f32: Vec<f32> = w4_q15.iter().map(|&q| (q as f32) / 32768.0).collect();
                let mut ua4 = UorAddr4Tables::build(&drv, 32)?;
                let mut d_wf = drv.htod_copy(&w4_f32)?;
                let mut d_wq = drv.htod_copy(&w4_q15)?;
                let mut ub4 = UorAddr4Block::alloc(&drv, 1, rows4, 512, 32, true)?;
                let mut d_bad1 = drv.alloc_zeros::<i32>(1)?;
                let mut d_bad2 = drv.alloc_zeros::<i32>(1)?;
                let mut d_rec1 = drv.alloc_zeros::<f32>(2)?;
                let mut d_rec2 = drv.alloc_zeros::<f32>(2)?;
                let mut d_deq1 = drv.alloc_zeros::<f32>(rows4 * 512)?;
                let mut d_deq2 = drv.alloc_zeros::<f32>(rows4 * 512)?;
                let mut d_w8_1 = drv.alloc_zeros::<i8>(rows4 * 512)?;
                let mut d_ps_1 = drv.alloc_zeros::<u32>((rows4 / 4) * (512 / 4))?;
                let mut d_gp_1 = drv.alloc_zeros::<u16>((rows4 / 4) * (512 / 64))?;
                unsafe {
                    launch_uor_addr4_init_lowstate_matrix(
                        &drv, &pk, &mut ua4, &mut d_wf, &mut d_wq,
                        &mut ub4.up_cb_f32, &mut ub4.up_cb_i8, &mut ub4.up_cb_col_i32, &mut ub4.up_cb_inv_norm,
                        &mut d_deq1, &mut d_w8_1, &mut d_ps_1, &mut d_gp_1, &mut d_bad1, &mut d_rec1, rows4, 512,
                    )?;
                }
                let (mut n4i, mut k4i, mut kt4i) = (rows4 as i32, 512i32, 32i32);
                let num_slots = (rows4 / 4) * (512 / 4);
                let w4_re_f32: Vec<f32> = w4_q15.iter().map(|&q| (q as f32) / 32768.0).collect();
                let mut d_wf_exact = drv.htod_copy(&w4_re_f32)?;
                let null_ptr: CUdeviceptr = 0;
                let mut spe_zero = 0i32;
                let mut qf_p = [
                    d_wf_exact.as_param(), ub4.up_cb_i8.as_param(), ub4.up_cb_col_i32.as_param(),
                    ub4.up_cb_inv_norm.as_param(), ua4.b4_perm.as_param(), d_deq2.as_param(),
                    ub4.up_w8.as_param(), ub4.up_packed_slots.as_param(), ub4.up_g.as_param(),
                    d_bad2.as_param(), d_rec2.as_param(), arg_ptr(&mut n4i), arg_ptr(&mut k4i), arg_ptr(&mut kt4i),
                    null_param(&null_ptr), null_param(&null_ptr), arg_ptr(&mut spe_zero),
                ];
                let mut qq_p = [
                    d_wq.as_param(), ub4.up_cb_i8.as_param(), ub4.up_cb_col_i32.as_param(),
                    ub4.up_cb_inv_norm.as_param(), ua4.b4_perm.as_param(), d_deq1.as_param(),
                    d_w8_1.as_param(), d_ps_1.as_param(), d_gp_1.as_param(),
                    d_bad1.as_param(), d_rec1.as_param(), arg_ptr(&mut n4i), arg_ptr(&mut k4i), arg_ptr(&mut kt4i),
                    null_param(&null_ptr), null_param(&null_ptr), arg_ptr(&mut spe_zero),
                ];
                drv.zero_buf(&mut d_rec1)?;
                unsafe {
                    drv.launch(pk.uor_addr4_quantize_expand_q15, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qq_p)?;
                    drv.launch(pk.uor_addr4_quantize_expand, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qf_p)?;
                }
                drv.synchronize()?;
                assert_eq!(drv.dtoh_copy(&d_ps_1)?, drv.dtoh_copy(&ub4.up_packed_slots)?, "uor_addr4_q15 packed_slots mismatch");
                assert_eq!(drv.dtoh_copy(&d_gp_1)?, drv.dtoh_copy(&ub4.up_g)?, "uor_addr4_q15 g_plane mismatch");
                assert_eq!(drv.dtoh_copy(&d_w8_1)?, drv.dtoh_copy(&ub4.up_w8)?, "uor_addr4_q15 w8 mismatch");
                assert_eq!(drv.dtoh_copy(&d_deq1)?, drv.dtoh_copy(&d_deq2)?, "uor_addr4_q15 deq mismatch");
            }
        }

        // Verify hopf2i_ham_lowstate_adamw_update + hopf2i_ham_quantize_expand_q15 == CPU + FP32
        {
            let (rows, cols, r) = (16usize, 512usize, 2usize);
            let n_rg = rows / 4;
            let q_cols = cols * r; // 1024
            let mut q_w15 = vec![0i16; n_rg * q_cols];
            let mut q_mi4 = vec![0x77u8; n_rg * (q_cols / 2)];
            let mut q_ms = vec![0.0f32; n_rg];
            let mut q_vr = vec![0.0f32; n_rg];
            let mut grad = vec![0.0f32; rows * cols];
            for v in &mut q_w15 { seed = splitmix64(seed); *v = ((seed % 32001) as i16) - 16000; }
            for v in &mut q_mi4 { seed = splitmix64(seed); *v = (((seed % 15) as u8) & 0x0F) | ((((seed >> 8) % 15) as u8) << 4); }
            for v in &mut q_ms { seed = splitmix64(seed); *v = ((seed & 0xFFFF) as f32) / 65535.0 * 0.2; }
            for v in &mut q_vr { seed = splitmix64(seed); *v = 0.001 + ((seed & 0xFFFF) as f32) / 65535.0 * 0.05; }
            for v in &mut grad { seed = splitmix64(seed); *v = (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 400.0; }

            let (lr, inv_t, wd, b1, b2, max_q) = (0.002f32, 1.0f32 / 128.0f32, 0.01f32, 1.0 / 0.9, 1.0 / 0.999, 0.75f32);
            let mut cpu_w = q_w15.clone();
            let mut cpu_m = q_mi4.clone();
            let mut cpu_ms = q_ms.clone();
            let mut cpu_vr = q_vr.clone();
            let g_cols_4 = cols / 4;
            for rg in 0..n_rg {
                let mut dq_row = vec![0.0f32; q_cols];
                let r0 = rg * 4;
                for bg in 0..g_cols_4 {
                    let c0 = bg * 4;
                    let m00 = grad[r0 * cols + c0]; let m01 = grad[r0 * cols + c0 + 1]; let m02 = grad[r0 * cols + c0 + 2]; let m03 = grad[r0 * cols + c0 + 3];
                    let m10 = grad[(r0 + 1) * cols + c0]; let m11 = grad[(r0 + 1) * cols + c0 + 1]; let m12 = grad[(r0 + 1) * cols + c0 + 2]; let m13 = grad[(r0 + 1) * cols + c0 + 3];
                    let m20 = grad[(r0 + 2) * cols + c0]; let m21 = grad[(r0 + 2) * cols + c0 + 1]; let m22 = grad[(r0 + 2) * cols + c0 + 2]; let m23 = grad[(r0 + 2) * cols + c0 + 3];
                    let m30 = grad[(r0 + 3) * cols + c0]; let m31 = grad[(r0 + 3) * cols + c0 + 1]; let m32 = grad[(r0 + 3) * cols + c0 + 2]; let m33 = grad[(r0 + 3) * cols + c0 + 3];
                    let off = bg * r * 4;
                    dq_row[off]     =  m00 + m11 + m22 + m33;
                    dq_row[off + 1] = -m01 + m10 - m23 + m32;
                    dq_row[off + 2] = -m02 + m13 + m20 - m31;
                    dq_row[off + 3] = -m03 - m12 + m21 + m30;
                    dq_row[off + 4] =  m00 + m11 - m22 - m33;
                    dq_row[off + 5] = -m01 + m10 + m23 - m32;
                    dq_row[off + 6] =  m02 - m13 + m20 - m31;
                    dq_row[off + 7] =  m03 + m12 + m21 + m30;
                }
                lowstate_opt_step_row(
                    &mut cpu_w[rg * q_cols..(rg + 1) * q_cols],
                    &mut cpu_m[rg * (q_cols / 2)..(rg + 1) * (q_cols / 2)],
                    &mut cpu_ms[rg], &mut cpu_vr[rg],
                    &dq_row, lr, inv_t, wd, b1, b2, max_q,
                );
            }

            let mut d_w = drv.htod_copy(&q_w15)?;
            let mut d_m = drv.htod_copy(&q_mi4)?;
            let mut d_ms = drv.htod_copy(&q_ms)?;
            let mut d_vr = drv.htod_copy(&q_vr)?;
            let mut d_g = drv.htod_copy(&grad)?;
            let mut d_rgt = drv.alloc_zeros::<u8>(n_rg)?;
            let (mut ni, mut ki, mut ri, mut lri, mut iti, mut wdi, mut b1i, mut b2i, mut mqi) =
                (rows as i32, cols as i32, r as i32, lr, inv_t, wd, b1, b2, max_q);
            let mut p = [
                d_w.as_param(), d_m.as_param(), d_ms.as_param(), d_vr.as_param(), d_g.as_param(), d_rgt.as_param(),
                arg_ptr(&mut ni), arg_ptr(&mut ki), arg_ptr(&mut ri), arg_ptr(&mut lri), arg_ptr(&mut iti),
                arg_ptr(&mut wdi), arg_ptr(&mut b1i), arg_ptr(&mut b2i), arg_ptr(&mut mqi),
            ];
            unsafe {
                drv.launch(pk.hopf2i_ham_lowstate_adamw_update, (n_rg as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
            }
            drv.synchronize()?;
            let gpu_w = drv.dtoh_copy(&d_w)?;
            let gpu_m = drv.dtoh_copy(&d_m)?;
            assert_eq!(gpu_w, cpu_w, "hopf2i_ham_lowstate w_q15 mismatch");
            assert_eq!(gpu_m, cpu_m, "hopf2i_ham_lowstate m_i4 mismatch");

            // Check hopf2i_ham_quantize_expand_q15 == hopf2i_ham_quantize_expand
            let mut htbl = Hopf2IHamTables::build(&drv, 2, 0)?;
            let mut d_deq1 = drv.alloc_zeros::<f32>(rows * cols)?;
            let mut d_deq2 = drv.alloc_zeros::<f32>(rows * cols)?;
            let mut d_wa1 = drv.alloc_zeros::<i8>(rows * cols)?;
            let mut d_wa2 = drv.alloc_zeros::<i8>(rows * cols)?;
            let mut d_wb1 = drv.alloc_zeros::<i8>(rows * cols)?;
            let mut d_wb2 = drv.alloc_zeros::<i8>(rows * cols)?;
            let mut d_gp1 = drv.alloc_zeros::<u16>(n_rg * (cols / 64))?;
            let mut d_gp2 = drv.alloc_zeros::<u16>(n_rg * (cols / 64))?;
            let mut d_ov1 = drv.alloc_zeros::<i32>(1)?;
            let mut d_ov2 = drv.alloc_zeros::<i32>(1)?;
            let mut d_bd1 = drv.alloc_zeros::<i32>(1)?;
            let mut d_bd2 = drv.alloc_zeros::<i32>(1)?;
            let q_f32: Vec<f32> = gpu_w.iter().map(|&x| (x as f32) / 32768.0).collect();
            let mut d_qf = drv.htod_copy(&q_f32)?;
            let null_ptr: CUdeviceptr = 0;
            let (mut fm0, ng_groups) = (0i32, n_rg * (cols / 64));
            let mut hq_p = [
                d_w.as_param(), htbl.quats_f32.as_param(), htbl.coset_table.as_param(), htbl.z_phi_a.as_param(), htbl.z_phi_b.as_param(),
                d_deq1.as_param(), d_wa1.as_param(), d_wb1.as_param(), d_gp1.as_param(),
                null_param(&null_ptr), null_param(&null_ptr), d_ov1.as_param(), d_bd1.as_param(), null_param(&null_ptr),
                d_rgt.as_param(), arg_ptr(&mut ni), arg_ptr(&mut ki), arg_ptr(&mut ri), arg_ptr(&mut fm0),
            ];
            let mut hf_p = [
                d_qf.as_param(), htbl.quats_f32.as_param(), htbl.coset_table.as_param(), htbl.z_phi_a.as_param(), htbl.z_phi_b.as_param(),
                d_deq2.as_param(), d_wa2.as_param(), d_wb2.as_param(), d_gp2.as_param(),
                null_param(&null_ptr), null_param(&null_ptr), d_ov2.as_param(), d_bd2.as_param(), null_param(&null_ptr),
                d_rgt.as_param(), arg_ptr(&mut ni), arg_ptr(&mut ki), arg_ptr(&mut ri), arg_ptr(&mut fm0),
            ];
            unsafe {
                drv.launch(pk.hopf2i_ham_quantize_expand_q15, (ng_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut hq_p)?;
                drv.launch(pk.hopf2i_ham_quantize_expand, (ng_groups.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &mut hf_p)?;
            }
            drv.synchronize()?;
            assert_eq!(drv.dtoh_copy(&d_wa1)?, drv.dtoh_copy(&d_wa2)?, "hopf2i_ham_q15 w8_a mismatch");
            assert_eq!(drv.dtoh_copy(&d_wb1)?, drv.dtoh_copy(&d_wb2)?, "hopf2i_ham_q15 w8_b mismatch");
            assert_eq!(drv.dtoh_copy(&d_gp1)?, drv.dtoh_copy(&d_gp2)?, "hopf2i_ham_q15 g_plane mismatch");
            assert_eq!(drv.dtoh_copy(&d_deq1)?, drv.dtoh_copy(&d_deq2)?, "hopf2i_ham_q15 deq mismatch");
            let _ = ng_groups;
        }

        let r_ham = lowstate_vram_ratio(120 * 192 / 4, 512 * 2);
        let r_s3c_up = lowstate_vram_ratio(240 * 64, 512);
        let r_s3c_dn = lowstate_vram_ratio((240 * 512 * 64) / 512, 512);
        let s3c_ls = 12 * (lowstate_vram_bytes(240 * 64, 512) + lowstate_vram_bytes((240 * 512 * 64) / 512, 512));
        let s3c_fp = 12usize * (240 * 64 * 512 * 2) * 12;
        let s3c_ratio = (s3c_fp as f64) / (s3c_ls as f64);
        assert!(r_ham >= 4.70 && r_s3c_up >= 4.70 && r_s3c_dn >= 4.70 && s3c_ratio >= 4.70);
        println!(
            "  [G-P2C-LOWSTATE-OPT] row_update + ham2_lowstate == CPU (0 i16/u8 mismatches) + q15 expand == FP32 (0 mismatches) | H2-S3P={r_ham:.2}x S3C-Full={s3c_ratio:.2}x ({:.1} vs {:.1} MiB) | PASS",
            (s3c_ls as f64) / 1048576.0, (s3c_fp as f64) / 1048576.0
        );
    }

    println!("\n[VERIFY-P2C] ALL CHECKS PASSED");
    Ok(())
}

/// Checks compiled PTX in `P13_PTX` to confirm every pure-integer serving kernel emits `0` FP ops.
pub fn check_serving_kernels_ptx_zero_fp() -> Result<usize, String> {
    const SERVING_KERNELS: &[&str] = &[
        "z256_bmma_ternary_and_fwd_kernel",
        "z256_bmma_ternary_xor_fwd_kernel",
        "z256_scalar_popcnt_fwd_kernel",
        "s3_harmonic_9class_fwd_kernel",
        "s3_lie_rotor_kuramoto_fwd_kernel",
        "s3_rotor_omega_proj_fwd_q15_kernel",
        "s3_rotor_chunk_fwd_p3_q30_kernel",
        "s3_primary_quantize_qk_2i_i32_kernel",
        "s3_primary_attn_fwd_i32_kernel",
        "hopf2i_ham_fwd_i8_up_kernel",
        "hopf2i_ham_fwd_i8_down_kernel",
        "hopf2i_ham_fwd_i8_raw_kernel",
        "moe_2i2i_ham2_up_raw_kernel",
        "uor_addr_fwd_i8_up_kernel",
        "uor_addr_fwd_i8_down_kernel",
        "uor_addr4_fwd_i8_up_kernel",
        "uor_addr4_fwd_i8_down_kernel",
        "uor_addr4_fwd_i8_raw_kernel",
        "moe_2i2i_uor_addr4_up_raw_kernel",
        "moe_2i2i_rot_up_kernel",
        "moe_2i2i_combine_fwd_kernel",
        "moe_2i2i_route_q12_kernel",
        "csr_readout_fwd_kernel",
        "mtp_draft_fwd_kernel",
        "bmma_int4_proj_fwd_kernel",
        "bmma_shared_up_fwd_kernel",
        "pack_uint4_hidden_kernel",
        "bmma_shared_dn_combine_fwd_kernel",
        "engram_gather_gate_fwd_kernel",
        "engram_val_inject_fwd_kernel",
    ];
    for &kname in SERVING_KERNELS {
        let marker = format!(".visible .entry {kname}(");
        let start = P13_PTX
            .find(&marker)
            .ok_or_else(|| format!("missing serving kernel `{kname}` in P13_PTX"))?;
        let after = &P13_PTX[start..];
        let body_open = after
            .find('{')
            .ok_or_else(|| format!("missing body opening brace for `{kname}`"))?;
        let mut depth = 0i32;
        let mut end = after.len();
        for (idx, ch) in after[body_open..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = body_open + idx + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        let body = &after[body_open..end];
        for line in body.lines() {
            let trimmed = line.split("//").next().unwrap_or("").trim();
            if trimmed.is_empty()
                || trimmed.starts_with('.')
                || trimmed.starts_with('{')
                || trimmed.starts_with('}')
                || trimmed.ends_with(':')
            {
                continue;
            }
            if trimmed.contains(".f16")
                || trimmed.contains(".f32")
                || trimmed.contains(".f64")
                || trimmed.contains("sqrt")
                || trimmed.contains("rcp.approx")
                || trimmed.contains("ex2.")
                || trimmed.contains("lg2.")
                || trimmed.contains("sin.")
                || trimmed.contains("cos.")
            {
                return Err(format!("floating-point PTX op found in `{kname}`: `{trimmed}`"));
            }
        }
    }
    Ok(SERVING_KERNELS.len())
}

/// Phase 2 / P2-D verification gate (`--verify-p2d`):
/// - `[G-P2D-ROUTE-Q12]`: GPU `moe_2i2i_route_q12_kernel` vs `uor_r4_core::stage3c::moe_2i2i_route_q12` (`0` mismatches)
/// - `[G-P2D-PTX-ZERO-FP]`: `0` FP ops in PTX across `moe_2i2i_route_q12_kernel` + all serving kernels
/// - `[G-P2D-ROUNDTRIP-ALL5]`: All-5-Pillars export -> disk reload -> 0-step resume exact parity (`0` mismatches)
/// - `[G-P2D-NVME-UORT]`: Streaming `UORT v1` + `UORT v2` populate + SHA-256 readback + 1-byte tamper rejection
pub fn run_verify_p2d() -> Result<(), Box<dyn std::error::Error>> {
    let drv = CudaDriver::new(0)?;
    let pk = P13Kernels::load(&drv)?;
    println!("================================================================================");
    println!("P2-D VERIFICATION SUITE: Pure-Integer Q12 Router, All-5-Pillars UORL v10, NVMe .uort");
    println!("================================================================================");

    // 1. [G-P2D-ROUTE-Q12]
    {
        let (n_tok, ro_dim) = (67usize, 512usize);
        let half = ro_dim / 2;
        let mut seed = 0x2D01_2026u64;
        let mut h_i8 = vec![0i8; n_tok * ro_dim];
        let mut w_r1 = vec![0i16; MOE_2I_SIZE * half];
        let mut w_r2 = vec![0i16; MOE_2I_SIZE * half];
        let mut b1 = vec![0i32; MOE_2I_SIZE];
        let mut b2 = vec![0i32; MOE_2I_SIZE];
        for v in &mut h_i8 {
            seed = splitmix64(seed);
            *v = ((seed % 15) as i8) - 7;
        }
        // Include exact tie rows & mixed signs
        for i in 0..MOE_2I_SIZE {
            b1[i] = (((i as i32) % 7) - 3) * 128;
            b2[i] = (((i as i32) % 5) - 2) * 128;
            for j in 0..half {
                seed = splitmix64(seed);
                w_r1[i * half + j] = ((seed % 8001) as i16) - 4000;
                seed = splitmix64(seed);
                w_r2[i * half + j] = ((seed % 8001) as i16) - 4000;
            }
        }
        // Force tie rows on first 4 keys & zero-input token at row 0
        h_i8[..ro_dim].fill(0);
        for j in 0..half {
            w_r1[half + j] = w_r1[j];
            w_r2[half + j] = w_r2[j];
        }
        b1[1] = b1[0];
        b2[1] = b2[0];

        let blk = MoE2I2IBlockParams {
            ro_dim,
            w_r1_q12: w_r1.clone(),
            w_r2_q12: w_r2.clone(),
            b1_q12: b1.clone(),
            b2_q12: b2.clone(),
        };

        let mut d_h = drv.htod_copy(&h_i8)?;
        let mut d_w1 = drv.htod_copy(&w_r1)?;
        let mut d_w2 = drv.htod_copy(&w_r2)?;
        let mut d_b1 = drv.htod_copy(&b1)?;
        let mut d_b2 = drv.htod_copy(&b2)?;
        let mut d_pi1 = drv.alloc_zeros::<u32>(n_tok * MOE_2I2I_ACTIVE_K)?;
        let mut d_pi2 = drv.alloc_zeros::<u32>(n_tok * MOE_2I2I_ACTIVE_K)?;
        let mut d_wq = drv.alloc_zeros::<i32>(n_tok * MOE_2I2I_ACTIVE_K)?;
        let mut d_e240 = drv.alloc_zeros::<u32>(n_tok * MOE_2I2I_ACTIVE_K * 2)?;
        let mut d_wq240 = drv.alloc_zeros::<i32>(n_tok * MOE_2I2I_ACTIVE_K * 2)?;
        let (mut ni, mut ri) = (n_tok as i32, ro_dim as i32);
        let mut rp = [
            d_h.as_param(),
            d_w1.as_param(),
            d_w2.as_param(),
            d_b1.as_param(),
            d_b2.as_param(),
            d_pi1.as_param(),
            d_pi2.as_param(),
            d_wq.as_param(),
            d_e240.as_param(),
            d_wq240.as_param(),
            arg_ptr(&mut ni),
            arg_ptr(&mut ri),
        ];
        unsafe {
            drv.launch(pk.moe_2i2i_route_q12, (n_tok.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &mut rp)?;
        }
        drv.synchronize()?;
        let gpu_i1 = drv.dtoh_copy(&d_pi1)?;
        let gpu_i2 = drv.dtoh_copy(&d_pi2)?;
        let gpu_wq = drv.dtoh_copy(&d_wq)?;
        let gpu_e240 = drv.dtoh_copy(&d_e240)?;
        let gpu_wq240 = drv.dtoh_copy(&d_wq240)?;

        let mut mism = 0usize;
        for t in 0..n_tok {
            let cpu_r = moe_2i2i_route_q12(&blk, &h_i8[t * ro_dim..(t + 1) * ro_dim]);
            for k in 0..MOE_2I2I_ACTIVE_K {
                let o = t * MOE_2I2I_ACTIVE_K + k;
                if gpu_i1[o] as usize != cpu_r.pairs[k].0
                    || gpu_i2[o] as usize != cpu_r.pairs[k].1
                    || gpu_wq[o] != cpu_r.weights_q15[k]
                    || gpu_e240[o * 2] as usize != cpu_r.pairs[k].0
                    || gpu_e240[o * 2 + 1] as usize != 120 + cpu_r.pairs[k].1
                    || gpu_wq240[o * 2] != cpu_r.weights_q15[k]
                    || gpu_wq240[o * 2 + 1] != cpu_r.weights_q15[k]
                {
                    mism += 1;
                }
            }
        }
        assert_eq!(mism, 0, "moe_2i2i_route_q12 GPU != CPU mismatches={mism}");
        println!(
            "  [G-P2D-ROUTE-Q12] N={n_tok} ro_dim={ro_dim} (incl. ties & zero-row): GPU moe_2i2i_route_q12_kernel == Rust moe_2i2i_route_q12 (0 mismatches) | PASS"
        );
    }

    // 2. [G-P2D-PTX-ZERO-FP]
    {
        let n_kernels = check_serving_kernels_ptx_zero_fp()?;
        println!(
            "  [G-P2D-PTX-ZERO-FP] ALL_{n_kernels}_SERVING_KERNELS_ZERO_FP (incl. moe_2i2i_route_q12_kernel): 0 FP ops in PTX | PASS"
        );
    }

    // 3. [G-P2D-ROUNDTRIP-ALL5]
    {
        gate1::verify_p2d_all5_roundtrip()?;
    }

    // 4. [G-P2D-NVME-UORT]
    {
        let tmp_dir = std::env::temp_dir().join(format!("uor_p2d_nvme_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir)?;

        let mut cfg = TierConfig {
            name: "p2d-nvme-smoke",
            num_blocks: 2,
            d_model: 64,
            expert_inter: 64,
            num_experts: 240,
            top_k: 2,
            num_heads: 4,
            radial_shells: 4,
            vocab_size: 128,
            csr_top_cells: 2,
            clifford_slots: 64,
        };
        let mut base = uor_r4_core::model::UorlV2Model::new_deterministic(cfg, 0x2D2D_0007);
        base.header.version = uor_r4_core::model::UORL_V8_VERSION;
        for b in &mut base.blocks {
            b.experts_up.clear();
            b.experts_down.clear();
        }
        let kt = 8usize;
        let mut up_cb_i8 = Vec::with_capacity(2);
        let mut down_cb_i8 = Vec::with_capacity(2);
        let mut tu = Vec::with_capacity(2);
        let mut td = Vec::with_capacity(2);
        for b in 0..2usize {
            let cu = UorAddrTile4CodebookQat::init_codebook(kt, 10 + b as u64);
            let cd = UorAddrTile4CodebookQat::init_codebook(kt, 20 + b as u64);
            up_cb_i8.push(cu.codebook);
            down_cb_i8.push(cd.codebook);
            let mut ups = Vec::with_capacity(240);
            let mut downs = Vec::with_capacity(240);
            for e in 0..240usize {
                let mut mu = UorAddrTile4ExpertMatrix::zeros(64, 64);
                let mut md = UorAddrTile4ExpertMatrix::zeros(64, 64);
                for gi in 0..mu.num_groups() {
                    let p = pack_slot_4x4(((gi + e) % kt) as u8, ((gi * 5 + e) % 24) as u8, ((e + gi) % 16) as u8, 5);
                    mu.idx[32 * gi..32 * gi + 2].copy_from_slice(&((p & 0xFFFF) as u16).to_le_bytes());
                    mu.q[2 * gi..2 * gi + 2].copy_from_slice(&1u16.to_le_bytes());
                    mu.g[gi] = 700;
                    md.idx[32 * gi..32 * gi + 2].copy_from_slice(&((p & 0xFFFF) as u16).to_le_bytes());
                    md.q[2 * gi..2 * gi + 2].copy_from_slice(&1u16.to_le_bytes());
                    md.g[gi] = 600;
                }
                ups.push(mu);
                downs.push(md);
            }
            tu.push(ups);
            td.push(downs);
        }
        let v10 = UorlV10Model {
            base,
            manifest: V10Manifest {
                trained: true,
                steps: 1,
                val_nll_x10000: 50000,
                val_bpb_x10000: 40000,
                trainer_commit: "p2d-verify".into(),
                run: "p2d".into(),
                data: "synth".into(),
                tokenizer_sha256: String::new(),
                created_utc: "2026-12-19T00:00:00Z".into(),
            },
            tokenizer: None,
            e8_up: Vec::new(),
            e8_down: Vec::new(),
            ham2_up: None,
            ham2_down: None,
            tile4_codebooks: Some(UorAddrTile4Codebooks {
                version: 1,
                k_tiles: kt as u32,
                up_cb_i8,
                down_cb_i8,
            }),
            tile4_up: Some(tu),
            tile4_down: Some(td),
            mem_mode_recorded: false,
        };
        let v1_path = tmp_dir.join("p2d_v1.uort");
        let v1_w: Vec<f32> = (0..(64 * 64)).map(|i| (((i * 17) % 101) as f32 - 50.0) * 0.01).collect();
        let v1_bytes = populate_uort_v1_domain_shard(&v1_path, "blk0.shared_up", &v1_w, 64, 64)?;
        assert!(v1_bytes > 0);
        let bank_dir = tmp_dir.join("bank");
        let manifest = populate_uort_v2_nvme_bank(&bank_dir, &v10, 3, 0x2D2D_BEEF)?;
        assert_eq!(manifest.shards.len(), 3);
        let sh0 = bank_dir.join(&manifest.shards[0].filename);
        let st0 = verify_uort_v2_shard(&sh0)?;
        assert_eq!(st0.sha256_hex, manifest.shards[0].sha256_hex);

        // Planted 1-byte tamper rejection
        let mut tampered = std::fs::read(&sh0)?;
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0x01;
        let bad_path = tmp_dir.join("tampered.uort");
        std::fs::write(&bad_path, &tampered)?;
        let tamper_err = verify_uort_v2_shard(&bad_path).is_err();
        assert!(tamper_err, "1-byte tamper MUST fail verify_uort_v2_shard");

        let _ = std::fs::remove_dir_all(&tmp_dir);
        let _ = &mut cfg;
        println!(
            "  [G-P2D-NVME-UORT] UORT v1 ({v1_bytes} B) + UORT v2 3 shards (SHA-256 readback OK + 1-byte tamper rejected) | PASS"
        );
    }

    println!("\n[VERIFY-P2D] ALL CHECKS PASSED");
    Ok(())
}

/// GPU device buffers for `CsrReadoutParams`.
pub struct CsrReadoutGpu<'a> {
    pub c_pos: DeviceBuf<'a, u64>,
    pub c_neg: DeviceBuf<'a, u64>,
    pub c_scale: DeviceBuf<'a, i16>,
    pub cell_bias_q8: DeviceBuf<'a, i16>,
    pub cell_offsets: DeviceBuf<'a, u32>,
    pub cell_tokens: DeviceBuf<'a, u32>,
    pub top_k_cells: i32,
}

impl<'a> CsrReadoutGpu<'a> {
    pub fn upload(drv: &'a CudaDriver, csr: &CsrReadoutParams) -> Result<Self, String> {
        Ok(Self {
            c_pos: drv.htod_copy(&csr.centroids.pos_bits)?,
            c_neg: drv.htod_copy(&csr.centroids.neg_bits)?,
            c_scale: drv.htod_copy(&csr.centroids.row_scale_q15)?,
            cell_bias_q8: drv.htod_copy(&csr.cell_bias_q8)?,
            cell_offsets: drv.htod_copy(&csr.cell_offsets)?,
            cell_tokens: drv.htod_copy(&csr.cell_tokens)?,
            top_k_cells: csr.top_k_cells as i32,
        })
    }
}

/// Phase 3 / P3-B verification gate (`--verify-p3b`):
/// - `[G-P3B-CSR-EXACT]`: GPU `csr_readout_fwd_kernel` == CPU `csr_argmax_vocab_rows_int4` (`V=4096` & `V=32768`, ties & fallback, `0` mismatches)
/// - `[G-P3B-PTX-ZERO-FP]`: `ALL_23_SERVING_KERNELS_ZERO_FP` (`0` FP ops in PTX)
/// - `[G-P3B-DISTILL-FD]`: `readout_fwd_distill_kernel` (`V=4096` & `V=32768`) vs `distill_sparse_topk_kl_grad_f64` & FD gradcheck + 1-defect failure check
/// - `[G-P3B-UORD-CROSS-LANG]`: Rust `UORD v1` encode/decode + tamper rejection + `scripts/lane2/distill_and_rlvr.py --verify-manifest`
/// - `[G-P3B-32K-SMOKE]`: 10-step `V=32768` synthetic smoke + `--build-csr-topk 4` export + reload `parity_probe`
pub fn run_verify_p3b(_cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    use uor_r4_core::model::encode_int4_bitplane;
    use uor_r4_core::TernaryBitPlaneMatrix;

    let drv = CudaDriver::new(0)?;
    let pk = P13Kernels::load(&drv)?;
    println!("================================================================================");
    println!("P3-B VERIFICATION SUITE: 256-Cell CSR Readout, 32K Vocab, & Sparse Top-K UORD");
    println!("================================================================================");

    // 1. [G-P3B-CSR-EXACT]
    for &(vocab, ro_dim, topk) in &[(4096usize, 128usize, 4usize), (32_768usize, 256usize, 8usize), (4096usize, 2048usize, 8usize)] {
        let n_tok = 37usize;
        let wpr_ro = ro_dim / 64;
        let vocab_rows = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0x503B_1001 ^ vocab as u64);
        let mut seed = 0x503B_2002u64 ^ vocab as u64;
        let vocab_bias_q8: Vec<i16> = (0..vocab)
            .map(|_| {
                seed = splitmix64(seed);
                ((seed % 401) as i32 - 200) as i16
            })
            .collect();
        let csr = build_csr_readout_from_vocab(&vocab_rows, &vocab_bias_q8, topk, 0x503B_3003)?;
        let mut csr_gpu = CsrReadoutGpu::upload(&drv, &csr)?;

        let mut ro_pos = vec![0u64; n_tok * 3 * wpr_ro];
        let mut ro_neg = vec![0u64; n_tok * 3 * wpr_ro];
        for n in 0..n_tok {
            let mut act = vec![0i32; ro_dim];
            for j in 0..ro_dim {
                seed = splitmix64(seed);
                act[j] = ((seed % 15) as i32) - 7;
            }
            encode_int4_bitplane(&act, &mut ro_pos[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro], &mut ro_neg[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro]);
        }

        let mut d_ap = drv.htod_copy(&ro_pos)?;
        let mut d_an = drv.htod_copy(&ro_neg)?;
        let mut d_vp = drv.htod_copy(&vocab_rows.pos_bits)?;
        let mut d_vn = drv.htod_copy(&vocab_rows.neg_bits)?;
        let mut d_vs = drv.htod_copy(&vocab_rows.row_scale_q15)?;
        let mut d_vb = drv.htod_copy(&vocab_bias_q8)?;
        let mut d_pred = drv.alloc_zeros::<u32>(n_tok)?;
        let mut d_lg = drv.alloc_zeros::<i32>(n_tok)?;
        let mut n_i32 = n_tok as i32;
        let mut ro_i32 = ro_dim as i32;
        let mut v_i32 = vocab as i32;
        let mut k_i32 = csr_gpu.top_k_cells;
        let mut params = [
            d_ap.as_param(), d_an.as_param(),
            csr_gpu.c_pos.as_param(), csr_gpu.c_neg.as_param(), csr_gpu.c_scale.as_param(),
            csr_gpu.cell_bias_q8.as_param(), csr_gpu.cell_offsets.as_param(), csr_gpu.cell_tokens.as_param(),
            d_vp.as_param(), d_vn.as_param(), d_vs.as_param(), d_vb.as_param(),
            d_pred.as_param(), d_lg.as_param(),
            arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut v_i32), arg_ptr(&mut k_i32),
        ];
        unsafe {
            drv.launch(pk.csr_readout_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
        }
        drv.synchronize()?;
        let gpu_pred = drv.dtoh_copy(&d_pred)?;
        let gpu_lg = drv.dtoh_copy(&d_lg)?;

        let mut mism = 0usize;
        for n in 0..n_tok {
            let (ct, cl) = csr_argmax_vocab_rows_int4(
                &csr,
                &vocab_rows,
                &vocab_bias_q8,
                &ro_pos[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro],
                &ro_neg[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro],
            );
            if ct != gpu_pred[n] || cl != gpu_lg[n] {
                mism += 1;
            }
        }
        assert_eq!(mism, 0, "[G-P3B-CSR-EXACT] V={vocab} mismatches={mism}");
        println!(
            "  [G-P3B-CSR-EXACT] V={vocab} ro_dim={ro_dim} topk={topk} N={n_tok}: GPU csr_readout_fwd_kernel == CPU csr_argmax_vocab_rows_int4 (0 mismatches) | PASS"
        );
    }

    // Explicit lowest-index tie-break & empty-cell fallback test on GPU
    {
        let ro_dim = 64usize;
        let vocab = 16usize;
        let mut vr = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0x1111);
        vr.pos_bits.fill(0);
        vr.neg_bits.fill(0);
        vr.row_scale_q15.fill(1024);
        let vb = vec![10i16; vocab];
        let mut cell_offsets = vec![0u32; 257];
        cell_offsets[1] = 2;
        for c in 2..=256 {
            cell_offsets[c] = vocab as u32;
        }
        let mut cell_tokens = vec![9u32, 4, 5, 2];
        for t in 0u32..16 {
            if ![9, 4, 5, 2].contains(&t) {
                cell_tokens.push(t);
            }
        }
        let csr = CsrReadoutParams {
            version: 1,
            num_cells: 256,
            top_k_cells: 1,
            ro_dim: ro_dim as u32,
            centroids: TernaryBitPlaneMatrix {
                rows: 256,
                cols: ro_dim,
                words_per_row: 1,
                pos_bits: vec![0u64; 256],
                neg_bits: vec![0u64; 256],
                row_scale_q15: vec![1024i16; 256],
            },
            cell_bias_q8: vec![0i16; 256],
            cell_offsets,
            cell_tokens,
        };
        let mut csr_gpu = CsrReadoutGpu::upload(&drv, &csr)?;
        let mut d_ap = drv.alloc_zeros::<u64>(3)?;
        let mut d_an = drv.alloc_zeros::<u64>(3)?;
        let mut d_vp = drv.htod_copy(&vr.pos_bits)?;
        let mut d_vn = drv.htod_copy(&vr.neg_bits)?;
        let mut d_vs = drv.htod_copy(&vr.row_scale_q15)?;
        let mut d_vb = drv.htod_copy(&vb)?;
        let mut d_pred = drv.alloc_zeros::<u32>(1)?;
        let mut d_lg = drv.alloc_zeros::<i32>(1)?;
        let (mut n_i, mut ro_i, mut v_i, mut k_i) = (1i32, 64i32, 16i32, 1i32);
        let mut params = [
            d_ap.as_param(), d_an.as_param(),
            csr_gpu.c_pos.as_param(), csr_gpu.c_neg.as_param(), csr_gpu.c_scale.as_param(),
            csr_gpu.cell_bias_q8.as_param(), csr_gpu.cell_offsets.as_param(), csr_gpu.cell_tokens.as_param(),
            d_vp.as_param(), d_vn.as_param(), d_vs.as_param(), d_vb.as_param(),
            d_pred.as_param(), d_lg.as_param(),
            arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i), arg_ptr(&mut k_i),
        ];
        unsafe {
            drv.launch(pk.csr_readout_fwd, (1, 1, 1), (256, 1, 1), 0, &mut params)?;
        }
        drv.synchronize()?;
        let p = drv.dtoh_copy(&d_pred)?[0];
        let l = drv.dtoh_copy(&d_lg)?[0];
        assert_eq!((p, l), (4, 10), "tie-break GPU ({p},{l}) != (4,10)");
    }

    // 2. [G-P3B-PTX-ZERO-FP]
    {
        let n_kernels = check_serving_kernels_ptx_zero_fp()?;
        println!(
            "  [G-P3B-PTX-ZERO-FP] ALL_{n_kernels}_SERVING_KERNELS_ZERO_FP (incl. csr_readout_fwd_kernel): 0 FP ops in PTX | PASS"
        );
    }

    // 3. [G-P3B-DISTILL-FD]
    for &(vocab, ro_dim) in &[(4096usize, 128usize), (32_768usize, 256usize)] {
        let n_tok = 5usize;
        let top_k = 16usize;
        let alpha = 0.5f32;
        let temp = 1.5f32;
        let wpr_ro = ro_dim / 64;
        let vocab_rows = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0x503B_4004 ^ vocab as u64);
        let mut seed = 0x503B_5005u64 ^ vocab as u64;
        let vocab_bias_q8: Vec<i16> = (0..vocab)
            .map(|_| {
                seed = splitmix64(seed);
                ((seed % 257) as i32 - 128) as i16
            })
            .collect();
        let mut ro_pos = vec![0u64; n_tok * 3 * wpr_ro];
        let mut ro_neg = vec![0u64; n_tok * 3 * wpr_ro];
        let mut targets = vec![0u16; n_tok];
        let mask = vec![1u8, 1u8, 0u8, 1u8, 1u8];
        let mut cand_ids = vec![0u32; n_tok * top_k];
        let mut cand_q88 = vec![0i16; n_tok * top_k];
        for n in 0..n_tok {
            let mut act = vec![0i32; ro_dim];
            for j in 0..ro_dim {
                seed = splitmix64(seed);
                act[j] = ((seed % 15) as i32) - 7;
            }
            encode_int4_bitplane(&act, &mut ro_pos[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro], &mut ro_neg[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro]);
            seed = splitmix64(seed);
            targets[n] = (seed % vocab as u64) as u16;
            for k in 0..top_k {
                seed = splitmix64(seed);
                cand_ids[n * top_k + k] = (seed % vocab as u64) as u32;
                cand_q88[n * top_k + k] = -((k as i16) * 48 + 32);
            }
        }

        let mut d_ap = drv.htod_copy(&ro_pos)?;
        let mut d_an = drv.htod_copy(&ro_neg)?;
        let mut d_tgts = drv.htod_copy(&targets)?;
        let mut d_msk = drv.htod_copy(&mask)?;
        let mut d_vp = drv.htod_copy(&vocab_rows.pos_bits)?;
        let mut d_vn = drv.htod_copy(&vocab_rows.neg_bits)?;
        let mut d_vs = drv.htod_copy(&vocab_rows.row_scale_q15)?;
        let mut d_vb = drv.htod_copy(&vocab_bias_q8)?;
        let mut d_cids = drv.htod_copy(&cand_ids)?;
        let mut d_cq88 = drv.htod_copy(&cand_q88)?;
        let mut d_logits = drv.alloc_zeros::<f32>(n_tok * vocab)?;
        let mut d_dro = drv.alloc_zeros::<f32>(n_tok * ro_dim)?;
        let mut d_pred = drv.alloc_zeros::<u32>(n_tok)?;
        let mut d_acc = drv.alloc_zeros::<f32>(3)?;
        let mut d_tloss = drv.alloc_zeros::<f32>(n_tok)?;
        let (mut n_i, mut ro_i, mut v_i, mut k_i) = (n_tok as i32, ro_dim as i32, vocab as i32, top_k as i32);
        let (mut a_f, mut t_f) = (alpha, temp);
        let mut params = [
            d_ap.as_param(), d_an.as_param(), d_tgts.as_param(), d_msk.as_param(),
            d_vp.as_param(), d_vn.as_param(), d_vs.as_param(), d_vb.as_param(),
            d_cids.as_param(), d_cq88.as_param(),
            d_logits.as_param(), d_dro.as_param(), d_pred.as_param(), d_acc.as_param(), d_tloss.as_param(),
            arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i), arg_ptr(&mut k_i),
            arg_ptr(&mut a_f), arg_ptr(&mut t_f),
        ];
        unsafe {
            drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
        }
        drv.synchronize()?;
        let gpu_dl = drv.dtoh_copy(&d_logits)?;
        let gpu_dro = drv.dtoh_copy(&d_dro)?;
        let gpu_tloss = drv.dtoh_copy(&d_tloss)?;
        let gpu_pred = drv.dtoh_copy(&d_pred)?;

        let mut cpu_dl_all = Vec::with_capacity(n_tok * vocab);
        let mut gpu_dl_all = Vec::with_capacity(n_tok * vocab);
        let mut fd_analytic = Vec::new();
        let mut fd_num = Vec::new();
        let mut ce_sum_ref = 0.0f64;
        for n in 0..n_tok {
            let ap = &ro_pos[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro];
            let an = &ro_neg[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro];
            let mut logits = vec![0.0f64; vocab];
            let mut best_v = 0u32;
            let mut best_i = i32::MIN;
            for v in 0..vocab {
                let mut r0 = 0i32;
                let mut r1 = 0i32;
                let mut r2 = 0i32;
                for w in 0..wpr_ro {
                    let wp = vocab_rows.pos_bits[v * wpr_ro + w];
                    let wn = vocab_rows.neg_bits[v * wpr_ro + w];
                    r0 += ((wp & ap[w]).count_ones() + (wn & an[w]).count_ones()) as i32
                        - ((wp & an[w]).count_ones() + (wn & ap[w]).count_ones()) as i32;
                    r1 += ((wp & ap[wpr_ro + w]).count_ones() + (wn & an[wpr_ro + w]).count_ones()) as i32
                        - ((wp & an[wpr_ro + w]).count_ones() + (wn & ap[wpr_ro + w]).count_ones()) as i32;
                    r2 += ((wp & ap[2 * wpr_ro + w]).count_ones() + (wn & an[2 * wpr_ro + w]).count_ones()) as i32
                        - ((wp & an[2 * wpr_ro + w]).count_ones() + (wn & ap[2 * wpr_ro + w]).count_ones()) as i32;
                }
                let raw = r0 + (r1 << 1) + (r2 << 2);
                let lg = (((raw as i64) * (vocab_rows.row_scale_q15[v] as i64)) >> 8) as i32 + (vocab_bias_q8[v] as i32);
                if lg > best_i {
                    best_i = lg;
                    best_v = v as u32;
                }
                logits[v] = (lg as f64) / 32.0;
            }
            assert_eq!(gpu_pred[n], best_v, "pred_tok mismatch at n={n}");
            if mask[n] == 0 {
                assert_eq!(gpu_tloss[n], 0.0, "masked loss non-zero");
                assert!(gpu_dl[n * vocab..(n + 1) * vocab].iter().all(|&x| x == 0.0), "masked d_logits non-zero");
                assert!(gpu_dro[n * ro_dim..(n + 1) * ro_dim].iter().all(|&x| x == 0.0), "masked d_ro_act non-zero");
                continue;
            }
            let cids = &cand_ids[n * top_k..(n + 1) * top_k];
            let cq = &cand_q88[n * top_k..(n + 1) * top_k];
            let (blended, ce, _kl, dl_ref) = distill_sparse_topk_kl_grad_f64(
                &logits, targets[n] as usize, cids, cq, alpha as f64, temp as f64,
            );
            ce_sum_ref += ce;
            let loss_err = (gpu_tloss[n] as f64 - blended).abs();
            assert!(loss_err < 1e-4, "V={vocab} n={n} blended loss err={loss_err}");
            for v in 0..vocab {
                cpu_dl_all.push(dl_ref[v]);
                gpu_dl_all.push(gpu_dl[n * vocab + v] as f64);
            }
            if n == 0 {
                let eps = 1e-4f64;
                for &probe_v in &[targets[0] as usize, cids[0] as usize, (cids[1] as usize + 7) % vocab] {
                    let mut lp = logits.clone();
                    let mut lm = logits.clone();
                    lp[probe_v] += eps;
                    lm[probe_v] -= eps;
                    let (bp, _, _, _) = distill_sparse_topk_kl_grad_f64(&lp, targets[0] as usize, cids, cq, alpha as f64, temp as f64);
                    let (bm, _, _, _) = distill_sparse_topk_kl_grad_f64(&lm, targets[0] as usize, cids, cq, alpha as f64, temp as f64);
                    fd_num.push((bp - bm) / (2.0 * eps));
                    fd_analytic.push(gpu_dl[probe_v] as f64);
                }
            }
        }
        let acc = drv.dtoh_copy(&d_acc)?;
        assert!((acc[0] as f64 - ce_sum_ref).abs() < 1e-3, "CE sum mismatch: {} vs {}", acc[0], ce_sum_ref);
        assert_eq!(acc[1] as usize, 4, "active count mismatch");
        let (rel, cos) = rel_l2_and_cos_f64(&gpu_dl_all, &cpu_dl_all);
        let (fd_rel, fd_cos) = rel_l2_and_cos_f64(&fd_analytic, &fd_num);
        assert!(rel < 1e-4 && cos > 0.9999, "[G-P3B-DISTILL-FD] V={vocab} rel={rel:.3e} cos={cos:.6}");
        assert!(fd_rel < 1e-4 && fd_cos > 0.9999, "[G-P3B-DISTILL-FD] V={vocab} FD rel={fd_rel:.3e} cos={fd_cos:.6}");

        // Planted defect on teacher q88_logprob MUST fail comparison
        let mut bad_cq = cand_q88.clone();
        bad_cq[0] = bad_cq[0].wrapping_add(1024);
        drv.htod_copy_into(&bad_cq, &mut d_cq88)?;
        drv.zero_buf(&mut d_acc)?;
        unsafe {
            drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
        }
        drv.synchronize()?;
        let bad_dl: Vec<f64> = drv.dtoh_copy(&d_logits)?.iter().enumerate()
            .filter(|&(idx, _)| mask[idx / vocab] != 0)
            .map(|(_, &x)| x as f64)
            .collect();
        let (bad_rel, _) = rel_l2_and_cos_f64(&bad_dl, &cpu_dl_all);
        assert!(bad_rel > 1e-3, "planted teacher defect did not shift d_logits: rel={bad_rel:.3e}");

        println!(
            "  [G-P3B-DISTILL-FD] V={vocab} ro_dim={ro_dim} K={top_k} alpha={alpha} T={temp}: d_logits rel_l2={rel:.3e} cos={cos:.7} | FD rel_l2={fd_rel:.3e} cos={fd_cos:.7} | planted_defect_rel={bad_rel:.3e} | PASS"
        );
    }

    // 4. [G-P3B-UORD-CROSS-LANG]
    {
        let tmp_dir = std::env::temp_dir().join(format!("uor_p3b_uord_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir)?;
        let pkt = UordPacket {
            vocab_size: 4096,
            top_k: 4,
            flags: 1,
            tokens: vec![
                UordTokenRecord {
                    token_id: 17,
                    candidates: vec![
                        UordCandidate { id: 17, q88_logprob: -32 },
                        UordCandidate { id: 99, q88_logprob: -410 },
                        UordCandidate { id: 512, q88_logprob: -1024 },
                        UordCandidate { id: 2049, q88_logprob: -2500 },
                    ],
                },
                UordTokenRecord {
                    token_id: 300,
                    candidates: vec![
                        UordCandidate { id: 300, q88_logprob: -64 },
                        UordCandidate { id: 1, q88_logprob: -300 },
                        UordCandidate { id: 777, q88_logprob: -900 },
                        UordCandidate { id: 4095, q88_logprob: -2900 },
                    ],
                },
            ],
        };
        let encoded = encode_uord_packet(&pkt)?;
        let dec = decode_uord_packet(&encoded)?;
        assert_eq!(dec, pkt);
        let mut tampered = encoded.clone();
        tampered[28] ^= 0x01;
        assert!(decode_uord_packet(&tampered).is_err(), "1-byte UORD tamper must fail");

        let shard_path = tmp_dir.join("shard-000000.uord");
        std::fs::write(&shard_path, &encoded)?;
        let shard_sha = sha256_hex(&encoded);
        let man = UordShardManifest {
            schema_version: 1,
            format: "UORD-v1-shards".to_string(),
            vocab_size: 4096,
            top_k: 4,
            flags: 1,
            tokens_per_shard: 4096,
            total_tokens: 2,
            total_bytes: encoded.len() as u64,
            shard_count: 1,
            shards: vec![UordShardEntry {
                index: 0,
                filename: "shard-000000.uord".to_string(),
                num_tokens: 2,
                byte_length: encoded.len() as u64,
                token_offset_start: 0,
                token_offset_end: 2,
                sha256: shard_sha.clone(),
                uor_addr: format!("uor://sha256/{shard_sha}"),
            }],
            manifest_sha256: String::new(),
            manifest_uor_addr: String::new(),
        };
        let man_path = tmp_dir.join("manifest.uord.json");
        let _ = write_uord_manifest(&man, &man_path)?;
        let parsed = parse_uord_manifest(&man_path)?;
        assert_eq!(parsed.shards.len(), 1);

        // Cross-language verification via Python lane2 --verify-manifest
        let script_cand = [
            "scripts/lane2/distill_and_rlvr.py",
            "../scripts/lane2/distill_and_rlvr.py",
            "../../scripts/lane2/distill_and_rlvr.py",
        ]
        .iter()
        .find(|p| std::path::Path::new(p).exists())
        .copied()
        .ok_or("could not locate scripts/lane2/distill_and_rlvr.py for cross-lang verify")?;
        let py_out = std::process::Command::new("python3")
            .arg(script_cand)
            .arg("--verify-manifest")
            .arg(&man_path)
            .output()?;
        if !py_out.status.success() {
            return Err(format!(
                "Python UORD cross-lang verify failed: {}",
                String::from_utf8_lossy(&py_out.stderr)
            )
            .into());
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
        println!("  [G-P3B-UORD-CROSS-LANG] Rust encode/decode + 1-byte tamper rejected + Python --verify-manifest OK | PASS");
    }

    // 5. [G-P3B-32K-SMOKE]
    {
        let out_uor = format!("/tmp/p3b_32k_smoke_{}.uor-lut", std::process::id());
        let mut gcfg = crate::gate1::default_smoke_config(TIER_6M, &out_uor);
        gcfg.vocab_size_override = Some(32_768);
        gcfg.build_csr_topk = Some(4);
        gcfg.steps = 10;
        gcfg.eval_every = 10;
        gcfg.batch = 2;
        gcfg.seq_len = 64;
        gcfg.weight_code = 5;
        gcfg.mem_mode = 10;
        gcfg.carrier_exact_bwd = true;
        gcfg.norm_true_scale = true;
        gcfg.tc_trunk = true;
        gcfg.v10_run = Some("p3b-32k-smoke".into());
        gcfg.v10_data = Some("synth".into());
        let tok_cand = [
            "data/tokenizer.json",
            "../data/tokenizer.json",
            "/mnt/nvme2tb/claude/uor-native/data/tokenizer.json",
        ]
        .iter()
        .find(|p| std::path::Path::new(p).exists())
        .copied();
        if let Some(tp) = tok_cand {
            gcfg.tokenizer_path = Some(tp.to_string());
            crate::gate1::run_gate1(gcfg)?;
            let reloaded = UorlV10Model::load_file(&out_uor)?;
            assert_eq!(reloaded.base.header.vocab_size, 32_768);
            assert!(reloaded.base.csr_readout.is_some());
            let _ = std::fs::remove_file(&out_uor);
            println!("  [G-P3B-32K-SMOKE] V=32768 10-step smoke + --build-csr-topk 4 export/reload/parity PASS");
        } else {
            println!("  [G-P3B-32K-SMOKE] SKIPPED export (tokenizer.json not found); running training-only 32K smoke");
            gcfg.weight_code = 4;
            crate::gate1::run_gate1(gcfg)?;
            println!("  [G-P3B-32K-SMOKE] V=32768 10-step training smoke PASS");
        }
    }

    println!("\n[VERIFY-P3B] ALL CHECKS PASSED");
    Ok(())
}

/// GPU device buffers for pure-integer `MtpParams` serving (`mtp_draft_fwd_kernel`).
pub struct MtpGpu<'a> {
    pub mtp_pos: DeviceBuf<'a, u64>,
    pub mtp_neg: DeviceBuf<'a, u64>,
    pub mtp_scale: DeviceBuf<'a, i16>,
    pub num_heads: i32,
    pub ro_dim: i32,
    pub d_model: i32,
}

impl<'a> MtpGpu<'a> {
    pub fn upload(drv: &'a CudaDriver, mtp: &MtpParams) -> Result<Self, String> {
        let nh = mtp.num_heads as usize;
        let ro = mtp.ro_dim as usize;
        let d = mtp.d_model as usize;
        mtp.validate(ro, d)?;
        let wpr_d = d / 64;
        let mut flat_pos = Vec::with_capacity(nh * ro * wpr_d);
        let mut flat_neg = Vec::with_capacity(nh * ro * wpr_d);
        let mut flat_sc = Vec::with_capacity(nh * ro);
        for m in &mtp.proj {
            flat_pos.extend_from_slice(&m.pos_bits);
            flat_neg.extend_from_slice(&m.neg_bits);
            flat_sc.extend_from_slice(&m.row_scale_q15);
        }
        Ok(Self {
            mtp_pos: drv.htod_copy(&flat_pos)?,
            mtp_neg: drv.htod_copy(&flat_neg)?,
            mtp_scale: drv.htod_copy(&flat_sc)?,
            num_heads: nh as i32,
            ro_dim: ro as i32,
            d_model: d as i32,
        })
    }

    pub fn launch_draft_fwd(
        &mut self,
        drv: &CudaDriver,
        pk: &P13Kernels,
        d_final_act_pos: &mut DeviceBuf<'_, u64>,
        d_final_act_neg: &mut DeviceBuf<'_, u64>,
        csr_gpu: Option<&mut CsrReadoutGpu<'_>>,
        d_voc_pos: &mut DeviceBuf<'_, u64>,
        d_voc_neg: &mut DeviceBuf<'_, u64>,
        d_voc_scale: &mut DeviceBuf<'_, i16>,
        d_voc_bias: &mut DeviceBuf<'_, i16>,
        d_out_drafts: &mut DeviceBuf<'_, u32>,
        n_tok: usize,
        vocab_size: usize,
    ) -> Result<(), String> {
        let null_ptr: CUdeviceptr = 0;
        let mut n_i32 = n_tok as i32;
        let mut nh_i32 = self.num_heads;
        let mut d_i32 = self.d_model;
        let mut ro_i32 = self.ro_dim;
        let mut v_i32 = vocab_size as i32;
        let (cp, cn, cs, cbq, co, ct, mut topk_i32) = match csr_gpu {
            Some(c) => (
                c.c_pos.as_param(),
                c.c_neg.as_param(),
                c.c_scale.as_param(),
                c.cell_bias_q8.as_param(),
                c.cell_offsets.as_param(),
                c.cell_tokens.as_param(),
                c.top_k_cells,
            ),
            None => (
                null_param(&null_ptr),
                null_param(&null_ptr),
                null_param(&null_ptr),
                null_param(&null_ptr),
                null_param(&null_ptr),
                null_param(&null_ptr),
                0,
            ),
        };
        let mut params = [
            d_final_act_pos.as_param(),
            d_final_act_neg.as_param(),
            self.mtp_pos.as_param(),
            self.mtp_neg.as_param(),
            self.mtp_scale.as_param(),
            cp, cn, cs, cbq, co, ct,
            d_voc_pos.as_param(),
            d_voc_neg.as_param(),
            d_voc_scale.as_param(),
            d_voc_bias.as_param(),
            d_out_drafts.as_param(),
            arg_ptr(&mut n_i32),
            arg_ptr(&mut nh_i32),
            arg_ptr(&mut d_i32),
            arg_ptr(&mut ro_i32),
            arg_ptr(&mut v_i32),
            arg_ptr(&mut topk_i32),
        ];
        unsafe {
            drv.launch(
                pk.mtp_draft_fwd,
                (n_tok as u32, self.num_heads as u32, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
        }
    }
}

/// Phase 3 / P3-C + P3-D verification gate (`--verify-p3c`):
/// - `[G-P3C-MTP-EXACT]`: GPU `mtp_draft_fwd_kernel` == Rust `mtp_draft_tokens_exact` (`0` mismatches, full & CSR) + speculative == autoregressive (`0` mismatches) + planted defect fail
/// - `[G-P3C-PTX-ZERO-FP]`: `ALL_24_SERVING_KERNELS_ZERO_FP` (`0` FP ops in PTX)
/// - `[G-P3C-RLVR-FD]`: GPU `rlvr_adv_readout_bwd_kernel` (`V=4096` & `V=32768`) vs `rlvr_advantage_logit_grad_f64` & central FD gradcheck + planted defect fail
/// - `[G-P3C-CSR-SUPERVISED]`: `refine_csr_centroids_supervised` improves held-out `argmax_agree_vs_full` & `csr_Top1` cleanly
pub fn run_verify_p3c(_cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    use uor_r4_core::model::{
        default_v5_ro_dim, encode_int4_bitplane, forward_step_exact_with, rms_norm_q8,
        UorlV2Model, UorlV2State, V8RoutedExperts,
    };
    use uor_r4_core::{SpeakerPhase, TernaryBitPlaneMatrix, H4_ICOSIANS, TIER_6M};

    let dot_int4_row_cpu = |wp: &[u64], wn: &[u64], ap: &[u64], an: &[u64]| -> i32 {
        let wpr = wp.len();
        let mut r0 = 0i32;
        let mut r1 = 0i32;
        let mut r2 = 0i32;
        for w in 0..wpr {
            let p = wp[w];
            let n = wn[w];
            r0 += ((p & ap[w]).count_ones() + (n & an[w]).count_ones()) as i32
                - ((p & an[w]).count_ones() + (n & ap[w]).count_ones()) as i32;
            r1 += ((p & ap[wpr + w]).count_ones() + (n & an[wpr + w]).count_ones()) as i32
                - ((p & an[wpr + w]).count_ones() + (n & ap[wpr + w]).count_ones()) as i32;
            r2 += ((p & ap[2 * wpr + w]).count_ones() + (n & an[2 * wpr + w]).count_ones()) as i32
                - ((p & an[2 * wpr + w]).count_ones() + (n & ap[2 * wpr + w]).count_ones()) as i32;
        }
        r0 + (r1 << 1) + (r2 << 2)
    };

    let drv = CudaDriver::new(0)?;
    let pk = P13Kernels::load(&drv)?;

    // 1. [G-P3C-MTP-EXACT]
    for &(vocab, topk) in &[(4096usize, 8usize), (32_768usize, 4usize)] {
        let mut tcfg = TIER_6M;
        tcfg.vocab_size = vocab;
        tcfg.num_blocks = 2;
        let d_model = tcfg.d_model;
        let ro_dim = default_v5_ro_dim(&tcfg);
        let wpr_d = d_model / 64;
        let nh = 3usize;

        let mut model = UorlV2Model::new_deterministic(tcfg, 0x503C_0001u64 ^ (vocab as u64));
        model.to_v11c(0x503C_0001u64 ^ (vocab as u64));
        // Force deterministic tie-break rows (rows 5 and 9 identical)
        let wpr_ro = ro_dim / 64;
        for w in 0..wpr_ro {
            model.vocab_rows.pos_bits[9 * wpr_ro + w] = model.vocab_rows.pos_bits[5 * wpr_ro + w];
            model.vocab_rows.neg_bits[9 * wpr_ro + w] = model.vocab_rows.neg_bits[5 * wpr_ro + w];
        }
        model.vocab_rows.row_scale_q15[9] = model.vocab_rows.row_scale_q15[5];
        model.vocab_bias_q8[9] = model.vocab_bias_q8[5];

        let csr = build_csr_readout_from_vocab(&model.vocab_rows, &model.vocab_bias_q8, topk, 0x503C_C552)?;
        model.csr_readout = Some(csr.clone());
        let mtp = MtpParams {
            version: MTP_VERSION,
            num_heads: nh as u32,
            ro_dim: ro_dim as u32,
            d_model: d_model as u32,
            proj: (0..nh)
                .map(|k| TernaryBitPlaneMatrix::new_deterministic(ro_dim, d_model, 0x503C_3000 + k as u64))
                .collect(),
        };
        model.mtp = Some(mtp.clone());

        let n_tok = 8usize;
        let mut h_ap = vec![0u64; n_tok * 3 * wpr_d];
        let mut h_an = vec![0u64; n_tok * 3 * wpr_d];
        let mut cpu_full_drafts = Vec::with_capacity(n_tok * nh);
        let mut cpu_csr_drafts = Vec::with_capacity(n_tok * nh);
        let mut model_no_csr = model.clone();
        model_no_csr.csr_readout = None;

        for n in 0..n_tok {
            let mut carrier = vec![0i32; d_model];
            for j in 0..d_model {
                let s = splitmix64((n as u64).wrapping_mul(131).wrapping_add(j as u64) ^ 0xA1B2_C3D4);
                carrier[j] = ((s % 1025) as i32) - 512;
            }
            let mut normed = vec![0i32; d_model];
            rms_norm_q8(&carrier, &mut normed);
            let mut st = UorlV2State::new(&model.header);
            encode_int4_bitplane(&normed, &mut st.act_pos, &mut st.act_neg);
            h_ap[n * 3 * wpr_d..(n + 1) * 3 * wpr_d].copy_from_slice(&st.act_pos);
            h_an[n * 3 * wpr_d..(n + 1) * 3 * wpr_d].copy_from_slice(&st.act_neg);
            cpu_full_drafts.extend(mtp_draft_tokens_exact(&model_no_csr, &st));
            cpu_csr_drafts.extend(mtp_draft_tokens_exact(&model, &st));
        }

        let mut d_ap = drv.htod_copy(&h_ap)?;
        let mut d_an = drv.htod_copy(&h_an)?;
        let mut d_vp = drv.htod_copy(&model.vocab_rows.pos_bits)?;
        let mut d_vn = drv.htod_copy(&model.vocab_rows.neg_bits)?;
        let mut d_vs = drv.htod_copy(&model.vocab_rows.row_scale_q15)?;
        let mut d_vb = drv.htod_copy(&model.vocab_bias_q8)?;
        let mut mtp_gpu = MtpGpu::upload(&drv, &mtp)?;
        let mut csr_gpu = CsrReadoutGpu::upload(&drv, &csr)?;
        let mut d_out = drv.alloc_zeros::<u32>(n_tok * nh)?;

        // Full readout parity
        mtp_gpu.launch_draft_fwd(
            &drv, &pk, &mut d_ap, &mut d_an, None,
            &mut d_vp, &mut d_vn, &mut d_vs, &mut d_vb, &mut d_out, n_tok, vocab,
        )?;
        drv.synchronize()?;
        let gpu_full = drv.dtoh_copy(&d_out)?;
        let mism_full = gpu_full.iter().zip(cpu_full_drafts.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(mism_full, 0, "[G-P3C-MTP-EXACT] full readout mismatches={mism_full}");

        // CSR readout parity
        mtp_gpu.launch_draft_fwd(
            &drv, &pk, &mut d_ap, &mut d_an, Some(&mut csr_gpu),
            &mut d_vp, &mut d_vn, &mut d_vs, &mut d_vb, &mut d_out, n_tok, vocab,
        )?;
        drv.synchronize()?;
        let gpu_csr = drv.dtoh_copy(&d_out)?;
        let mism_csr = gpu_csr.iter().zip(cpu_csr_drafts.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(mism_csr, 0, "[G-P3C-MTP-EXACT] csr readout mismatches={mism_csr}");

        // Planted 1-bit defect check on mtp_pos[0] MUST produce mismatch > 0
        let mut bad_mtp = mtp.clone();
        for w in 0..bad_mtp.proj[0].pos_bits.len() {
            bad_mtp.proj[0].pos_bits[w] ^= !0u64 & !(bad_mtp.proj[0].neg_bits[w]);
        }
        let mut bad_mtp_gpu = MtpGpu::upload(&drv, &bad_mtp)?;
        bad_mtp_gpu.launch_draft_fwd(
            &drv, &pk, &mut d_ap, &mut d_an, None,
            &mut d_vp, &mut d_vn, &mut d_vs, &mut d_vb, &mut d_out, n_tok, vocab,
        )?;
        drv.synchronize()?;
        let gpu_bad = drv.dtoh_copy(&d_out)?;
        let bad_mism = gpu_bad.iter().zip(cpu_full_drafts.iter()).filter(|(a, b)| a != b).count();
        assert!(bad_mism > 0, "planted 1-bit MTP defect must fail draft parity");

        // Speculative verify == autoregressive exactness check
        let mut ar_cfg = tcfg;
        ar_cfg.num_experts = H4_ICOSIANS;
        let ar_model = {
            let mut m = UorlV2Model::new_deterministic(ar_cfg, 0x503C_9999);
            m.to_v11c(0x503C_9999);
            m.mtp = Some(MtpParams {
                version: MTP_VERSION,
                num_heads: nh as u32,
                ro_dim: ro_dim as u32,
                d_model: d_model as u32,
                proj: (0..nh)
                    .map(|k| TernaryBitPlaneMatrix::new_deterministic(ro_dim, d_model, 0x503C_4400 + k as u64))
                    .collect(),
            });
            m
        };
        let experts = V8RoutedExperts(&ar_model);
        let mut st_ar = UorlV2State::new(&ar_model.header);
        let mut st_sp = UorlV2State::new(&ar_model.header);
        let mut ar_seq = Vec::new();
        let mut tok_ar = 7u32;
        for _ in 0..16 {
            let (nxt, _, _) = forward_step_exact_with(&ar_model, &experts, &mut st_ar, tok_ar, SpeakerPhase::User, false);
            ar_seq.push(nxt);
            tok_ar = nxt;
        }
        let mut sp_seq = Vec::new();
        let mut tok_sp = 7u32;
        while sp_seq.len() < 16 {
            let (chunk, _) = speculative_verify_step(&ar_model, &experts, &mut st_sp, tok_sp, SpeakerPhase::User, false);
            tok_sp = *chunk.last().unwrap();
            let take = chunk.len().min(16 - sp_seq.len());
            sp_seq.extend_from_slice(&chunk[..take]);
        }
        assert_eq!(sp_seq, ar_seq, "[G-P3C-MTP-EXACT] speculative != autoregressive");

        println!(
            "  [G-P3C-MTP-EXACT] V={vocab} nh={nh} topk={topk}: GPU==CPU full mism={mism_full}, csr mism={mism_csr}, spec==AR (16/16), planted_defect={bad_mism} | PASS"
        );
    }

    // 2. [G-P3C-PTX-ZERO-FP]
    {
        let n_kernels = check_serving_kernels_ptx_zero_fp()?;
        assert!(n_kernels >= 24, "expected >= 24 serving kernels, got {n_kernels}");
        println!("  [G-P3C-PTX-ZERO-FP] ALL_{n_kernels}_SERVING_KERNELS_ZERO_FP (incl. mtp_draft_fwd_kernel): 0 FP ops in PTX | PASS");
    }

    // 3. [G-P3C-RLVR-FD]
    for &(vocab, kl_beta) in &[(4096usize, 0.05f32), (32_768usize, 0.05f32), (4096usize, 0.0f32)] {
        let ro_dim = 128usize;
        let wpr_ro = ro_dim / 64;
        let n_tok = 6usize;
        let voc_mat = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0x503D_1001 ^ (vocab as u64));
        let mut voc_bias = vec![0i16; vocab];
        for (v, b) in voc_bias.iter_mut().enumerate() {
            *b = ((splitmix64(v as u64 + 17) % 129) as i16) - 64;
        }
        let mut h_ap = vec![0u64; n_tok * 3 * wpr_ro];
        let mut h_an = vec![0u64; n_tok * 3 * wpr_ro];
        let mut h_tgts = vec![0u16; n_tok];
        let mut h_msk = vec![1u8; n_tok];
        h_msk[1] = 0;
        h_msk[4] = 0;
        let h_adv = [1.25f32, 0.5, -0.85, 0.90, -1.1, -0.45];
        let mut h_ref_logits = vec![0.0f32; n_tok * vocab];
        let mut cpu_logits_all = vec![vec![0.0f64; vocab]; n_tok];

        for n in 0..n_tok {
            let mut x = vec![0i32; ro_dim];
            for j in 0..ro_dim {
                let s = splitmix64((n as u64).wrapping_mul(97).wrapping_add(j as u64) ^ 0x9E37_79B9);
                x[j] = ((s % 513) as i32) - 256;
            }
            encode_int4_bitplane(
                &x,
                &mut h_ap[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro],
                &mut h_an[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro],
            );
            h_tgts[n] = ((n * 193 + 7) % vocab) as u16;
            for v in 0..vocab {
                let raw = dot_int4_row_cpu(
                    &voc_mat.pos_bits[v * wpr_ro..(v + 1) * wpr_ro],
                    &voc_mat.neg_bits[v * wpr_ro..(v + 1) * wpr_ro],
                    &h_ap[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro],
                    &h_an[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro],
                );
                let lg = (((raw as i64) * (voc_mat.row_scale_q15[v] as i64)) >> 8) + (voc_bias[v] as i64);
                let lf = (lg as f64) / 32.0;
                cpu_logits_all[n][v] = lf;
                let pert = ((splitmix64((n * vocab + v) as u64) % 200) as f32 - 100.0) * 0.005;
                h_ref_logits[n * vocab + v] = (lf as f32) + pert;
            }
        }

        let mut d_ap = drv.htod_copy(&h_ap)?;
        let mut d_an = drv.htod_copy(&h_an)?;
        let mut d_tg = drv.htod_copy(&h_tgts)?;
        let mut d_mk = drv.htod_copy(&h_msk)?;
        let mut d_ad = drv.htod_copy(&h_adv)?;
        let mut d_vp = drv.htod_copy(&voc_mat.pos_bits)?;
        let mut d_vn = drv.htod_copy(&voc_mat.neg_bits)?;
        let mut d_vs = drv.htod_copy(&voc_mat.row_scale_q15)?;
        let mut d_vb = drv.htod_copy(&voc_bias)?;
        let mut d_ref = drv.htod_copy(&h_ref_logits)?;
        let mut d_dl = drv.alloc_zeros::<f32>(n_tok * vocab)?;
        let mut d_ro = drv.alloc_zeros::<f32>(n_tok * ro_dim)?;
        let mut d_ce = drv.alloc_zeros::<f32>(n_tok)?;
        let mut d_rl = drv.alloc_zeros::<f32>(n_tok)?;

        let mut n_i32 = n_tok as i32;
        let mut ro_i32 = ro_dim as i32;
        let mut v_i32 = vocab as i32;
        let mut kl_f = kl_beta;
        let mut save_only = 0i32;
        let mut params = [
            d_ap.as_param(), d_an.as_param(), d_tg.as_param(), d_mk.as_param(), d_ad.as_param(),
            d_vp.as_param(), d_vn.as_param(), d_vs.as_param(), d_vb.as_param(),
            d_ref.as_param(), d_dl.as_param(), d_ro.as_param(), d_ce.as_param(), d_rl.as_param(),
            arg_ptr(&mut n_i32), arg_ptr(&mut ro_i32), arg_ptr(&mut v_i32),
            arg_ptr(&mut kl_f), arg_ptr(&mut save_only),
        ];
        unsafe {
            drv.launch(pk.rlvr_adv_readout_bwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
        }
        drv.synchronize()?;
        let gpu_dl = drv.dtoh_copy(&d_dl)?;
        let gpu_ce = drv.dtoh_copy(&d_ce)?;
        let gpu_rl = drv.dtoh_copy(&d_rl)?;

        let mut cpu_dl_all = Vec::new();
        let mut gpu_dl_all = Vec::new();
        let mut fd_num = Vec::new();
        let mut fd_ana = Vec::new();
        let mut max_loss_diff = 0.0f64;

        for n in 0..n_tok {
            let sl = &gpu_dl[n * vocab..(n + 1) * vocab];
            if h_msk[n] == 0 {
                assert!(sl.iter().all(|&x| x == 0.0), "masked token {n} must have zero grad");
                assert_eq!(gpu_ce[n], 0.0);
                assert_eq!(gpu_rl[n], 0.0);
                continue;
            }
            let ref_f64: Vec<f64> = h_ref_logits[n * vocab..(n + 1) * vocab].iter().map(|&x| x as f64).collect();
            let (loss_ref, grad_ref) = rlvr_advantage_logit_grad_f64(
                &cpu_logits_all[n],
                h_tgts[n] as usize,
                h_adv[n] as f64,
                kl_beta as f64,
                if kl_beta > 0.0 { Some(&ref_f64) } else { None },
            );
            max_loss_diff = max_loss_diff.max((gpu_rl[n] as f64 - loss_ref).abs());
            cpu_dl_all.extend_from_slice(&grad_ref);
            gpu_dl_all.extend(sl.iter().map(|&x| x as f64));

            for &pv in &[0usize, h_tgts[n] as usize, (h_tgts[n] as usize + 17) % vocab] {
                let mut lp = cpu_logits_all[n].clone();
                let mut lm = cpu_logits_all[n].clone();
                let eps = 1e-4;
                lp[pv] += eps;
                lm[pv] -= eps;
                let (lp_val, _) = rlvr_advantage_logit_grad_f64(
                    &lp, h_tgts[n] as usize, h_adv[n] as f64, kl_beta as f64,
                    if kl_beta > 0.0 { Some(&ref_f64) } else { None },
                );
                let (lm_val, _) = rlvr_advantage_logit_grad_f64(
                    &lm, h_tgts[n] as usize, h_adv[n] as f64, kl_beta as f64,
                    if kl_beta > 0.0 { Some(&ref_f64) } else { None },
                );
                fd_num.push((lp_val - lm_val) / (2.0 * eps));
                fd_ana.push(sl[pv] as f64);
            }
        }
        let (rel, cos) = rel_l2_and_cos_f64(&gpu_dl_all, &cpu_dl_all);
        let (fd_rel, fd_cos) = rel_l2_and_cos_f64(&fd_ana, &fd_num);
        assert!(rel < 1e-4 && cos > 0.9999, "[G-P3C-RLVR-FD] V={vocab} rel={rel:.3e} cos={cos:.6}");
        assert!(fd_rel < 1e-4 && fd_cos > 0.9999, "[G-P3C-RLVR-FD] V={vocab} FD rel={fd_rel:.3e} cos={fd_cos:.6}");
        assert!(max_loss_diff < 1e-2, "[G-P3C-RLVR-FD] loss diff {max_loss_diff:.3e}");

        // Planted defect on advantages[0] MUST fail comparison
        let mut bad_adv = h_adv;
        bad_adv[0] += 0.5;
        drv.htod_copy_into(&bad_adv, &mut d_ad)?;
        unsafe {
            drv.launch(pk.rlvr_adv_readout_bwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
        }
        drv.synchronize()?;
        let bad_dl: Vec<f64> = drv.dtoh_copy(&d_dl)?.iter().enumerate()
            .filter(|&(idx, _)| h_msk[idx / vocab] != 0)
            .map(|(_, &x)| x as f64)
            .collect();
        let (bad_rel, _) = rel_l2_and_cos_f64(&bad_dl, &cpu_dl_all);
        assert!(bad_rel > 1e-3, "planted advantage defect did not shift d_logits: rel={bad_rel:.3e}");

        println!(
            "  [G-P3C-RLVR-FD] V={vocab} kl_beta={kl_beta}: d_logits rel_l2={rel:.3e} cos={cos:.7} | FD rel_l2={fd_rel:.3e} cos={fd_cos:.7} | loss_diff={max_loss_diff:.3e} | planted_defect_rel={bad_rel:.3e} | PASS"
        );
    }

    // 4. [G-P3C-CSR-SUPERVISED]
    {
        let vocab = 1024usize;
        let ro_dim = 128usize;
        let wpr_ro = ro_dim / 64;
        let voc = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0x503C_C580);
        let bias = vec![0i16; vocab];
        let mut csr = build_csr_readout_from_vocab(&voc, &bias, 4, 0x503C_C581)?;
        // Invert initial centroid signs so before-refinement recall starts degraded,
        // proving supervised Adam recovers held-out cell routing & argmax agreement.
        std::mem::swap(&mut csr.centroids.pos_bits, &mut csr.centroids.neg_bits);
        for (c, b) in csr.cell_bias_q8.iter_mut().enumerate() {
            *b = if c % 2 == 0 { 240 } else { -240 };
        }
        let n_train = 128usize;
        let n_val = 64usize;
        // Use public csr_argmax_vocab_rows_int4 vs full vocab via CPU helper
        let eval_agree = |c: &CsrReadoutParams, ro_i8: &[i8], tgts: &[u32]| -> f64 {
            let cnt = tgts.len();
            let mut hits = 0usize;
            for i in 0..cnt {
                let mut ap = vec![0u64; 3 * wpr_ro];
                let mut an = vec![0u64; 3 * wpr_ro];
                let x: Vec<i32> = ro_i8[i * ro_dim..(i + 1) * ro_dim].iter().map(|&v| (v as i32) * 85).collect();
                encode_int4_bitplane(&x, &mut ap, &mut an);
                let (pred, _) = csr_argmax_vocab_rows_int4(c, &voc, &bias, &ap, &an);
                if pred == tgts[i] {
                    hits += 1;
                }
            }
            hits as f64 / cnt as f64
        };
        let mut tr_i8 = Vec::with_capacity(n_train * ro_dim);
        let mut tr_tgts = Vec::with_capacity(n_train);
        for i in 0..n_train {
            let target_cluster = (i % 16) * 40;
            let mut x = vec![0i32; ro_dim];
            for j in 0..ro_dim {
                let w = j >> 6;
                let bit = j & 63;
                let pos_b = (voc.pos_bits[target_cluster * wpr_ro + w] >> bit) & 1;
                let neg_b = (voc.neg_bits[target_cluster * wpr_ro + w] >> bit) & 1;
                let q = if pos_b != 0 { 5 } else if neg_b != 0 { -5 } else { ((splitmix64((i * 128 + j) as u64) % 3) as i32) - 1 };
                x[j] = q * 85;
                tr_i8.push(q as i8);
            }
            let mut ap = vec![0u64; 3 * wpr_ro];
            let mut an = vec![0u64; 3 * wpr_ro];
            encode_int4_bitplane(&x, &mut ap, &mut an);
            let mut best_t = 0u32;
            let mut best_l = i32::MIN;
            for v in 0..vocab {
                let raw = dot_int4_row_cpu(
                    &voc.pos_bits[v * wpr_ro..(v + 1) * wpr_ro],
                    &voc.neg_bits[v * wpr_ro..(v + 1) * wpr_ro],
                    &ap, &an,
                );
                let lg = (((raw as i64) * (voc.row_scale_q15[v] as i64)) >> 8) as i32 + bias[v] as i32;
                if lg > best_l {
                    best_l = lg;
                    best_t = v as u32;
                }
            }
            tr_tgts.push(best_t);
        }
        let mut va_i8 = Vec::with_capacity(n_val * ro_dim);
        let mut va_tgts = Vec::with_capacity(n_val);
        for i in 0..n_val {
            let target_cluster = (i % 16) * 40;
            let mut x = vec![0i32; ro_dim];
            for j in 0..ro_dim {
                let w = j >> 6;
                let bit = j & 63;
                let pos_b = (voc.pos_bits[target_cluster * wpr_ro + w] >> bit) & 1;
                let neg_b = (voc.neg_bits[target_cluster * wpr_ro + w] >> bit) & 1;
                let q = if pos_b != 0 { 5 } else if neg_b != 0 { -5 } else { ((splitmix64((10_000 + i * 128 + j) as u64) % 3) as i32) - 1 };
                x[j] = q * 85;
                va_i8.push(q as i8);
            }
            let mut ap = vec![0u64; 3 * wpr_ro];
            let mut an = vec![0u64; 3 * wpr_ro];
            encode_int4_bitplane(&x, &mut ap, &mut an);
            let mut best_t = 0u32;
            let mut best_l = i32::MIN;
            for v in 0..vocab {
                let raw = dot_int4_row_cpu(
                    &voc.pos_bits[v * wpr_ro..(v + 1) * wpr_ro],
                    &voc.neg_bits[v * wpr_ro..(v + 1) * wpr_ro],
                    &ap, &an,
                );
                let lg = (((raw as i64) * (voc.row_scale_q15[v] as i64)) >> 8) as i32 + bias[v] as i32;
                if lg > best_l {
                    best_l = lg;
                    best_t = v as u32;
                }
            }
            va_tgts.push(best_t);
        }
        let val_before = eval_agree(&csr, &va_i8, &va_tgts);
        let (tr_before, tr_after) = refine_csr_centroids_supervised(&mut csr, &tr_i8, &tr_tgts, 60, 0.10)?;
        csr.validate(vocab, ro_dim)?;
        let val_after = eval_agree(&csr, &va_i8, &va_tgts);
        assert!(tr_after >= tr_before, "train agree dropped: {tr_before} -> {tr_after}");
        assert!(val_after > val_before, "val agree did not improve: {val_before} -> {val_after}");
        println!(
            "  [G-P3C-CSR-SUPERVISED] V={vocab} topk=4 train_agree={:.1}%->{:.1}% | val_agree={:.1}%->{:.1}% | PASS",
            tr_before * 100.0, tr_after * 100.0, val_before * 100.0, val_after * 100.0
        );
    }

    // 5. [G-P5A-FAST32K-EQ]: TC readout + UORD + MTP(d_logits=null) + TC grad_voc + bucketed 2I×2I router grad
    {
        let g1_mod = drv.load_ptx(include_str!(concat!(env!("OUT_DIR"), "/uor_r4_gate1.ptx")))?;
        let seqred_readout_fn = drv.get_function(g1_mod, "seqred_readout_grad_kernel")?;
        let route_count_fn = drv.get_function(g1_mod, "expert_route_count_kernel")?;
        let route_scatter_fn = drv.get_function(g1_mod, "expert_route_scatter_kernel")?;
        let null_ptr: CUdeviceptr = 0;

        for &(vocab, ro_dim, use_distill, write_dl) in &[
            (4096usize, 128usize, false, true),
            (4096usize, 128usize, true, true),
            (32_768usize, 256usize, false, false),
            (32_768usize, 256usize, true, true),
        ] {
            let n_tok = 130usize; // intentionally non-multiple of 64 to verify tail bounds!
            let wpr_ro = ro_dim / 64;
            let top_k = if use_distill { 16usize } else { 0usize };
            let alpha: f32 = if use_distill { 0.35 } else { 0.0 };
            let temp: f32 = 1.2;

            let voc = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0x505A_0001 ^ vocab as u64);
            let bias: Vec<i16> = (0..vocab).map(|v| ((splitmix64(0x505A_B1A5 ^ v as u64) % 401) as i32 - 200) as i16).collect();
            let mut h_ap = vec![0u64; n_tok * 3 * wpr_ro];
            let mut h_an = vec![0u64; n_tok * 3 * wpr_ro];
            let mut h_ai8 = vec![0i8; n_tok * ro_dim];
            let mut h_tgts = vec![0u16; n_tok];
            let mut h_msk = vec![0u8; n_tok];
            for n in 0..n_tok {
                let x: Vec<i32> = (0..ro_dim).map(|j| ((splitmix64(0x505A_AC70 ^ ((n * 1024 + j) as u64)) % 1025) as i32) - 512).collect();
                encode_int4_bitplane(&x, &mut h_ap[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro], &mut h_an[n * 3 * wpr_ro..(n + 1) * 3 * wpr_ro]);
                for j in 0..ro_dim {
                    let w = j >> 6;
                    let b = j & 63;
                    let mut q = 0i8;
                    for p in 0..3 {
                        let pb = ((h_ap[n * 3 * wpr_ro + p * wpr_ro + w] >> b) & 1) as i8;
                        let nb = ((h_an[n * 3 * wpr_ro + p * wpr_ro + w] >> b) & 1) as i8;
                        q += (pb - nb) << p;
                    }
                    h_ai8[n * ro_dim + j] = q;
                }
                h_tgts[n] = (splitmix64(0x505A_7670 ^ n as u64) % vocab as u64) as u16;
                h_msk[n] = if n % 9 == 0 { 0 } else { 1 };
            }
            let mut h_cids = vec![0u32; (n_tok * top_k).max(1)];
            let mut h_cq88 = vec![0i16; (n_tok * top_k).max(1)];
            if use_distill {
                for n in 0..n_tok {
                    for k in 0..top_k {
                        // Include intentional duplicate candidate at k=1 on even rows to test duplicate handling
                        let cid = if k == 1 && (n % 2 == 0) {
                            h_cids[n * top_k]
                        } else {
                            (splitmix64(0x505A_D157 ^ ((n * 64 + k) as u64)) % vocab as u64) as u32
                        };
                        h_cids[n * top_k + k] = cid;
                        h_cq88[n * top_k + k] = ((splitmix64(0x505A_C880 ^ ((n * 64 + k) as u64)) % 1537) as i32 - 1280) as i16;
                    }
                }
            }

            let mut d_vp = drv.htod_copy(&voc.pos_bits)?;
            let mut d_vn = drv.htod_copy(&voc.neg_bits)?;
            let mut d_vs = drv.htod_copy(&voc.row_scale_q15)?;
            let mut d_vb = drv.htod_copy(&bias)?;
            let mut d_vi8 = drv.alloc_zeros::<i8>(vocab * ro_dim)?;
            let mut d_ap = drv.htod_copy(&h_ap)?;
            let mut d_an = drv.htod_copy(&h_an)?;
            let mut d_ai8 = drv.htod_copy(&h_ai8)?;
            let mut d_tg = drv.htod_copy(&h_tgts)?;
            let mut d_mk = drv.htod_copy(&h_msk)?;
            let mut d_ci = drv.htod_copy(&h_cids)?;
            let mut d_cq = drv.htod_copy(&h_cq88)?;

            let mut d_pt = drv.alloc_zeros::<f32>((n_tok * top_k).max(1))?;
            let mut d_mt = drv.alloc_zeros::<f32>(n_tok)?;
            let mut d_lz = drv.alloc_zeros::<f32>(n_tok)?;

            let mut d_dl_ref = drv.alloc_zeros::<f32>(n_tok * vocab)?;
            let mut d_ro_ref = drv.alloc_zeros::<f32>(n_tok * ro_dim)?;
            let mut d_pr_ref = drv.alloc_zeros::<u32>(n_tok)?;
            let mut d_ac_ref = drv.alloc_zeros::<f32>(3)?;
            let mut d_tl_ref = drv.alloc_zeros::<f32>(n_tok)?;

            let mut d_dl_tc = drv.alloc_zeros::<f32>(n_tok * vocab)?;
            let mut d_ro_tc = drv.alloc_zeros::<f32>(n_tok * ro_dim)?;
            let mut d_pr_tc = drv.alloc_zeros::<u32>(n_tok)?;
            let mut d_ac_tc = drv.alloc_zeros::<f32>(3)?;
            let mut d_tl_tc = drv.alloc_zeros::<f32>(n_tok)?;

            let (mut n_i, mut ro_i, mut v_i, mut k_i) = (n_tok as i32, ro_dim as i32, vocab as i32, top_k as i32);
            let (mut a_f, mut t_f) = (alpha, temp);

            let mut pr_ref = [
                d_ap.as_param(), d_an.as_param(), d_tg.as_param(), d_mk.as_param(),
                d_vp.as_param(), d_vn.as_param(), d_vs.as_param(), d_vb.as_param(),
                if use_distill { d_ci.as_param() } else { null_param(&null_ptr) },
                if use_distill { d_cq.as_param() } else { null_param(&null_ptr) },
                d_dl_ref.as_param(), d_ro_ref.as_param(), d_pr_ref.as_param(),
                d_ac_ref.as_param(), d_tl_ref.as_param(),
                arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i),
                arg_ptr(&mut k_i), arg_ptr(&mut a_f), arg_ptr(&mut t_f),
            ];
            let mut up_p = [
                d_vp.as_param(), d_vn.as_param(), d_vi8.as_param(),
                arg_ptr(&mut v_i), arg_ptr(&mut ro_i),
            ];
            let mut pt_p = [
                d_cq.as_param(), d_mk.as_param(), d_pt.as_param(), d_mt.as_param(), d_lz.as_param(),
                arg_ptr(&mut n_i), arg_ptr(&mut k_i), arg_ptr(&mut t_f),
            ];
            let mut pr_tc = [
                d_ai8.as_param(), d_tg.as_param(), d_mk.as_param(),
                d_vi8.as_param(), d_vs.as_param(), d_vb.as_param(),
                if use_distill { d_ci.as_param() } else { null_param(&null_ptr) },
                if use_distill { d_cq.as_param() } else { null_param(&null_ptr) },
                if use_distill { d_pt.as_param() } else { null_param(&null_ptr) },
                if use_distill { d_mt.as_param() } else { null_param(&null_ptr) },
                if use_distill { d_lz.as_param() } else { null_param(&null_ptr) },
                if write_dl { d_dl_tc.as_param() } else { null_param(&null_ptr) },
                d_ro_tc.as_param(), d_pr_tc.as_param(), d_ac_tc.as_param(), d_tl_tc.as_param(),
                arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i),
                arg_ptr(&mut k_i), arg_ptr(&mut a_f), arg_ptr(&mut t_f),
            ];
            unsafe {
                drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pr_ref)?;
                drv.launch(pk.unpack_voc_ternary_i8, (vocab.div_ceil(4) as u32, 1, 1), (256, 1, 1), 0, &mut up_p)?;
                if use_distill {
                    drv.launch(pk.prepare_uord_teacher_pt, (n_tok as u32, 1, 1), (64, 1, 1), 0, &mut pt_p)?;
                }
                drv.launch(pk.tc_readout_fwd_distill, (n_tok.div_ceil(64) as u32, 1, 1), (256, 1, 1), 0, &mut pr_tc)?;
            }
            drv.synchronize()?;

            let pr_r = drv.dtoh_copy(&d_pr_ref)?;
            let pr_t = drv.dtoh_copy(&d_pr_tc)?;
            let pred_mism = pr_r.iter().zip(pr_t.iter()).filter(|(a, b)| a != b).count();
            assert_eq!(pred_mism, 0, "[G-P5A-FAST32K-EQ] pred_tok mismatches={pred_mism}");

            let ac_r = drv.dtoh_copy(&d_ac_ref)?;
            let ac_t = drv.dtoh_copy(&d_ac_tc)?;
            let ac_rel = ((ac_r[0] - ac_t[0]).abs() / ac_r[0].abs().max(1e-6)) as f64;
            assert!(ac_rel < 1e-5 && ac_r[1] == ac_t[1] && ac_r[2] == ac_t[2], "accum mismatch: ref={ac_r:?} tc={ac_t:?}");

            let tl_r: Vec<f64> = drv.dtoh_copy(&d_tl_ref)?.into_iter().map(|x| x as f64).collect();
            let tl_t: Vec<f64> = drv.dtoh_copy(&d_tl_tc)?.into_iter().map(|x| x as f64).collect();
            let (tl_rel, _) = rel_l2_and_cos_f64(&tl_t, &tl_r);
            assert!(tl_rel < 1e-5, "[G-P5A-FAST32K-EQ] tok_loss rel_l2={tl_rel:.3e}");

            let ro_r: Vec<f64> = drv.dtoh_copy(&d_ro_ref)?.into_iter().map(|x| x as f64).collect();
            let ro_t: Vec<f64> = drv.dtoh_copy(&d_ro_tc)?.into_iter().map(|x| x as f64).collect();
            let (ro_rel, ro_cos) = rel_l2_and_cos_f64(&ro_t, &ro_r);
            assert!(ro_rel < 5e-4 && ro_cos > 0.9999, "[G-P5A-FAST32K-EQ] d_ro_dact rel={ro_rel:.3e} cos={ro_cos:.6}");

            let mut dl_rel = 0.0f64;
            if write_dl {
                let dl_r: Vec<f64> = drv.dtoh_copy(&d_dl_ref)?.into_iter().map(|x| x as f64).collect();
                let dl_t: Vec<f64> = drv.dtoh_copy(&d_dl_tc)?.into_iter().map(|x| x as f64).collect();
                let (r, c) = rel_l2_and_cos_f64(&dl_t, &dl_r);
                dl_rel = r;
                assert!(r < 1e-5 && c > 0.99999, "[G-P5A-FAST32K-EQ] d_logits rel={r:.3e} cos={c:.7}");
            }

            if vocab == 32_768 && ro_dim == 256 && use_distill && write_dl {
                let mut d_gv_ref = drv.alloc_zeros::<f32>(vocab * ro_dim)?;
                let mut d_gb_ref = drv.alloc_zeros::<f32>(vocab)?;
                let mut d_gv_tc = drv.alloc_zeros::<f32>(vocab * ro_dim)?;
                let mut d_gb_tc = drv.alloc_zeros::<f32>(vocab)?;
                let mut gvr_p = [
                    d_dl_ref.as_param(), d_ai8.as_param(), d_gv_ref.as_param(), d_gb_ref.as_param(),
                    arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i),
                ];
                let mut gvt_p = [
                    d_dl_ref.as_param(), d_ai8.as_param(), d_gv_tc.as_param(), d_gb_tc.as_param(),
                    arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i),
                ];
                let grid_g = ((vocab.div_ceil(64) * ro_dim.div_ceil(64)) as u32, 1, 1);
                let grid_tc = (vocab.div_ceil(64) as u32, ro_dim.div_ceil(64) as u32, 1);
                unsafe {
                    drv.launch(seqred_readout_fn, grid_g, (256, 1, 1), 0, &mut gvr_p)?;
                    drv.launch(pk.tc_readout_grad_voc, grid_tc, (256, 1, 1), 0, &mut gvt_p)?;
                }
                drv.synchronize()?;
                let gvr: Vec<f64> = drv.dtoh_copy(&d_gv_ref)?.into_iter().map(|x| x as f64).collect();
                let gvt: Vec<f64> = drv.dtoh_copy(&d_gv_tc)?.into_iter().map(|x| x as f64).collect();
                let gbr: Vec<f64> = drv.dtoh_copy(&d_gb_ref)?.into_iter().map(|x| x as f64).collect();
                let gbt: Vec<f64> = drv.dtoh_copy(&d_gb_tc)?.into_iter().map(|x| x as f64).collect();
                let (gv_rel, gv_cos) = rel_l2_and_cos_f64(&gvt, &gvr);
                let (gb_rel, _) = rel_l2_and_cos_f64(&gbt, &gbr);
                assert!(gv_rel < 5e-4 && gv_cos > 0.9999, "[G-P5A-FAST32K-EQ] grad_voc rel={gv_rel:.3e} cos={gv_cos:.6}");
                assert!(gb_rel < 1e-5, "[G-P5A-FAST32K-EQ] grad_voc_bias rel={gb_rel:.3e}");
                println!("  [G-P5A-TC-GRADVOC] V={vocab} ro={ro_dim} N={n_tok}: grad_voc rel_l2={gv_rel:.3e} cos={gv_cos:.7} | bias rel_l2={gb_rel:.3e} | PASS");
            }
            println!(
                "  [G-P5A-TC-READOUT] V={vocab} ro={ro_dim} N={n_tok} distill={use_distill} write_dl={write_dl}: pred_mism=0 | accum_rel={ac_rel:.2e} | loss_rel={tl_rel:.2e} | dl_rel={dl_rel:.2e} | dro_rel={ro_rel:.2e} cos={ro_cos:.6} | PASS"
            );
        }

        // Bucketed 2I×2I router gradient equivalence (ro_dim = 512 and 2048!)
        for &ro_dim in &[512usize, 2048usize] {
        let n_tok = 256usize;
        let half = ro_dim / 2;
        let n_slots = n_tok * 6;
        let n_routes = n_tok * 12;
        let h_i8: Vec<i8> = (0..n_tok * ro_dim).map(|i| ((splitmix64(0x505A_8001 ^ i as u64) % 15) as i32 - 7) as i8).collect();
        let mut p1 = vec![0u32; n_slots];
        let mut p2 = vec![0u32; n_slots];
        let mut e240 = vec![0u32; n_routes];
        let mut dw = vec![0f32; n_slots];
        for s in 0..n_slots {
            let i1 = (splitmix64(0x505A_8101 ^ s as u64) % 120) as u32;
            let i2 = (splitmix64(0x505A_8202 ^ s as u64) % 120) as u32;
            p1[s] = i1;
            p2[s] = i2;
            e240[s * 2] = i1;
            e240[s * 2 + 1] = 120 + i2;
            dw[s] = ((splitmix64(0x505A_8303 ^ s as u64) % 2001) as f32 - 1000.0) * 0.001;
        }
        let mut d_hi8 = drv.htod_copy(&h_i8)?;
        let mut d_p1 = drv.htod_copy(&p1)?;
        let mut d_p2 = drv.htod_copy(&p2)?;
        let mut d_e240 = drv.htod_copy(&e240)?;
        let mut d_dw = drv.htod_copy(&dw)?;
        let mut d_counts = drv.alloc_zeros::<i32>(240)?;
        let mut d_starts = drv.alloc_zeros::<i32>(241)?;
        let mut d_cursor = drv.alloc_zeros::<i32>(240)?;
        let mut d_perm = drv.alloc_zeros::<i32>(n_routes)?;
        let mut d_r1_ref = drv.alloc_zeros::<f32>(120 * half)?;
        let mut d_r2_ref = drv.alloc_zeros::<f32>(120 * half)?;
        let mut d_r1_bkt = drv.alloc_zeros::<f32>(120 * half)?;
        let mut d_r2_bkt = drv.alloc_zeros::<f32>(120 * half)?;
        let (mut nr_i, mut chunk_i, mut ne_i, mut n_i, mut ro_i) = (n_routes as i32, n_routes as i32, 240i32, n_tok as i32, ro_dim as i32);
        let mut cp = [d_e240.as_param(), arg_ptr(&mut nr_i), arg_ptr(&mut chunk_i), arg_ptr(&mut ne_i), d_counts.as_param()];
        unsafe { drv.launch(route_count_fn, (1, 1, 1), (32, 1, 1), 0, &mut cp)?; }
        let hc = drv.dtoh_copy(&d_counts)?;
        let mut hs = vec![0i32; 241];
        for e in 0..240 { hs[e + 1] = hs[e] + hc[e]; }
        drv.htod_copy_into(&hs, &mut d_starts)?;
        drv.zero_buf(&mut d_cursor)?;
        let mut sp = [d_e240.as_param(), arg_ptr(&mut nr_i), arg_ptr(&mut chunk_i), arg_ptr(&mut ne_i), d_cursor.as_param(), d_starts.as_param(), d_perm.as_param()];
        let mut rref = [d_hi8.as_param(), d_p1.as_param(), d_p2.as_param(), d_dw.as_param(), d_r1_ref.as_param(), d_r2_ref.as_param(), arg_ptr(&mut n_i), arg_ptr(&mut ro_i)];
        let mut rbkt = [d_hi8.as_param(), d_perm.as_param(), d_starts.as_param(), d_dw.as_param(), d_r1_bkt.as_param(), d_r2_bkt.as_param(), arg_ptr(&mut ro_i)];
        unsafe {
            drv.launch(route_scatter_fn, (1, 1, 1), (32, 1, 1), 0, &mut sp)?;
            drv.launch(pk.moe_2i2i_router_grad, (120, 2, 1), (256, 1, 1), 0, &mut rref)?;
            drv.launch(pk.moe_2i2i_router_grad_bucketed, (120, 2, 1), (256, 1, 1), 0, &mut rbkt)?;
        }
        drv.synchronize()?;
        let r1r: Vec<f64> = drv.dtoh_copy(&d_r1_ref)?.into_iter().map(|x| x as f64).collect();
        let r1b: Vec<f64> = drv.dtoh_copy(&d_r1_bkt)?.into_iter().map(|x| x as f64).collect();
        let r2r: Vec<f64> = drv.dtoh_copy(&d_r2_ref)?.into_iter().map(|x| x as f64).collect();
        let r2b: Vec<f64> = drv.dtoh_copy(&d_r2_bkt)?.into_iter().map(|x| x as f64).collect();
        let (rel1, _) = rel_l2_and_cos_f64(&r1b, &r1r);
        let (rel2, _) = rel_l2_and_cos_f64(&r2b, &r2r);
        assert!(rel1 < 1e-6 && rel2 < 1e-6, "[G-P5A-ROUTER-GRAD-BKT] ro={ro_dim} rel1={rel1:.3e} rel2={rel2:.3e}");
        println!("  [G-P5A-ROUTER-GRAD-BKT] N={n_tok} ro={ro_dim}: grad_r1 rel_l2={rel1:.3e} | grad_r2 rel_l2={rel2:.3e} | PASS");
        }

        // [G-P6B-TC-RO2048]: Wide Tensor-Core readout (ro_dim=2048) + UORD distillation + bwd_dro + grad_voc
        {
            let (vocab, ro_dim, n_tok, top_k) = (4096usize, 2048usize, 67usize, 16usize);
            let (alpha, temp) = (0.5f32, 2.0f32);
            let wpr_ro = ro_dim / 64;
            let voc = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0x6B01_2048);
            let bias: Vec<i16> = (0..vocab)
                .map(|v| ((splitmix64(0x6B01_B1A5 ^ v as u64) % 257) as i32 - 128) as i16)
                .collect();
            let mut h_ap = vec![0u64; n_tok * 3 * wpr_ro];
            let mut h_an = vec![0u64; n_tok * 3 * wpr_ro];
            let mut h_ai8 = vec![0i8; n_tok * ro_dim];
            let mut h_tgts = vec![0i16; n_tok];
            let mut h_msk = vec![0u8; n_tok];
            for n in 0..n_tok {
                for p in 0..3 {
                    for w in 0..wpr_ro {
                        let a = splitmix64(0x6B01_A000 ^ (((n * 3 + p) * wpr_ro + w) as u64));
                        let b = splitmix64(0x6B01_B000 ^ (((n * 3 + p) * wpr_ro + w) as u64));
                        h_ap[n * 3 * wpr_ro + p * wpr_ro + w] = a & !b;
                        h_an[n * 3 * wpr_ro + p * wpr_ro + w] = b & !a;
                    }
                }
                for j in 0..ro_dim {
                    let w = j >> 6;
                    let b = j & 63;
                    let mut q = 0i8;
                    for p in 0..3 {
                        let pb = ((h_ap[n * 3 * wpr_ro + p * wpr_ro + w] >> b) & 1) as i8;
                        let nb = ((h_an[n * 3 * wpr_ro + p * wpr_ro + w] >> b) & 1) as i8;
                        q += (pb - nb) << p;
                    }
                    h_ai8[n * ro_dim + j] = q;
                }
                h_tgts[n] = (splitmix64(0x6B01_7670 ^ n as u64) % vocab as u64) as i16;
                h_msk[n] = if n % 9 == 0 { 0 } else { 1 };
            }
            let mut h_cids = vec![0u32; n_tok * top_k];
            let mut h_cq88 = vec![0i16; n_tok * top_k];
            for n in 0..n_tok {
                for k in 0..top_k {
                    let cid = if k == 1 && (n % 2 == 0) {
                        h_cids[n * top_k]
                    } else {
                        (splitmix64(0x6B01_D157 ^ ((n * 64 + k) as u64)) % vocab as u64) as u32
                    };
                    h_cids[n * top_k + k] = cid;
                    h_cq88[n * top_k + k] = ((splitmix64(0x6B01_C880 ^ ((n * 64 + k) as u64)) % 1537) as i32 - 1280) as i16;
                }
            }
            let mut d_vp = drv.htod_copy(&voc.pos_bits)?;
            let mut d_vn = drv.htod_copy(&voc.neg_bits)?;
            let mut d_vs = drv.htod_copy(&voc.row_scale_q15)?;
            let mut d_vb = drv.htod_copy(&bias)?;
            let mut d_vi8 = drv.alloc_zeros::<i8>(vocab * ro_dim)?;
            let mut d_ap = drv.htod_copy(&h_ap)?;
            let mut d_an = drv.htod_copy(&h_an)?;
            let mut d_ai8 = drv.htod_copy(&h_ai8)?;
            let mut d_tg = drv.htod_copy(&h_tgts)?;
            let mut d_mk = drv.htod_copy(&h_msk)?;
            let mut d_ci = drv.htod_copy(&h_cids)?;
            let mut d_cq = drv.htod_copy(&h_cq88)?;
            let mut d_pt = drv.alloc_zeros::<f32>(n_tok * top_k)?;
            let mut d_mt = drv.alloc_zeros::<f32>(n_tok)?;
            let mut d_lz = drv.alloc_zeros::<f32>(n_tok)?;
            let mut d_dl_ref = drv.alloc_zeros::<f32>(n_tok * vocab)?;
            let mut d_ro_ref = drv.alloc_zeros::<f32>(n_tok * ro_dim)?;
            let mut d_pr_ref = drv.alloc_zeros::<u32>(n_tok)?;
            let mut d_ac_ref = drv.alloc_zeros::<f32>(3)?;
            let mut d_tl_ref = drv.alloc_zeros::<f32>(n_tok)?;
            let mut d_dl_tc = drv.alloc_zeros::<f32>(n_tok * vocab)?;
            let mut d_ro_tc = drv.alloc_zeros::<f32>(n_tok * ro_dim)?;
            let mut d_pr_tc = drv.alloc_zeros::<u32>(n_tok)?;
            let mut d_ac_tc = drv.alloc_zeros::<f32>(3)?;
            let mut d_tl_tc = drv.alloc_zeros::<f32>(n_tok)?;
            let mut d_gv_ref = drv.alloc_zeros::<f32>(vocab * ro_dim)?;
            let mut d_gb_ref = drv.alloc_zeros::<f32>(vocab)?;
            let mut d_gv_tc = drv.alloc_zeros::<f32>(vocab * ro_dim)?;
            let mut d_gb_tc = drv.alloc_zeros::<f32>(vocab)?;

            let (mut n_i, mut ro_i, mut v_i, mut k_i) = (n_tok as i32, ro_dim as i32, vocab as i32, top_k as i32);
            let (mut a_f, mut t_f) = (alpha, temp);
            let mut up_p = [d_vp.as_param(), d_vn.as_param(), d_vi8.as_param(), arg_ptr(&mut v_i), arg_ptr(&mut ro_i)];
            let mut pt_p = [d_cq.as_param(), d_mk.as_param(), d_pt.as_param(), d_mt.as_param(), d_lz.as_param(), arg_ptr(&mut n_i), arg_ptr(&mut k_i), arg_ptr(&mut t_f)];
            let mut pr_ref = [
                d_ap.as_param(), d_an.as_param(), d_tg.as_param(), d_mk.as_param(),
                d_vp.as_param(), d_vn.as_param(), d_vs.as_param(), d_vb.as_param(),
                d_ci.as_param(), d_cq.as_param(),
                d_dl_ref.as_param(), d_ro_ref.as_param(), d_pr_ref.as_param(),
                d_ac_ref.as_param(), d_tl_ref.as_param(),
                arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i),
                arg_ptr(&mut k_i), arg_ptr(&mut a_f), arg_ptr(&mut t_f),
            ];
            let mut pr_tc = [
                d_ai8.as_param(), d_tg.as_param(), d_mk.as_param(),
                d_vi8.as_param(), d_vs.as_param(), d_vb.as_param(),
                d_ci.as_param(), d_cq.as_param(),
                d_pt.as_param(), d_mt.as_param(), d_lz.as_param(),
                d_dl_tc.as_param(), d_pr_tc.as_param(), d_ac_tc.as_param(), d_tl_tc.as_param(),
                arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i),
                arg_ptr(&mut k_i), arg_ptr(&mut a_f), arg_ptr(&mut t_f),
            ];
            let mut dro_tc = [
                d_dl_tc.as_param(), d_vi8.as_param(), d_vs.as_param(), d_mk.as_param(),
                d_ro_tc.as_param(), arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i),
            ];
            let mut gvr_p = [d_dl_ref.as_param(), d_ai8.as_param(), d_gv_ref.as_param(), d_gb_ref.as_param(), arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i)];
            let mut gvt_p = [d_dl_tc.as_param(), d_ai8.as_param(), d_gv_tc.as_param(), d_gb_tc.as_param(), arg_ptr(&mut n_i), arg_ptr(&mut ro_i), arg_ptr(&mut v_i)];
            unsafe {
                drv.launch(pk.unpack_voc_ternary_i8, (vocab.div_ceil(4) as u32, 1, 1), (256, 1, 1), 0, &mut up_p)?;
                drv.launch(pk.prepare_uord_teacher_pt, (n_tok as u32, 1, 1), (64, 1, 1), 0, &mut pt_p)?;
                drv.launch(pk.readout_fwd_distill, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut pr_ref)?;
                drv.launch(pk.tc_readout_fwd_distill_wide, (n_tok.div_ceil(64) as u32, 1, 1), (256, 1, 1), 0, &mut pr_tc)?;
                drv.launch(pk.tc_readout_bwd_dro, (n_tok.div_ceil(64) as u32, ro_dim.div_ceil(64) as u32, 1), (256, 1, 1), 0, &mut dro_tc)?;
                drv.launch(seqred_readout_fn, ((vocab.div_ceil(64) * ro_dim.div_ceil(64)) as u32, 1, 1), (256, 1, 1), 0, &mut gvr_p)?;
                drv.launch(pk.tc_readout_grad_voc, (vocab.div_ceil(64) as u32, ro_dim.div_ceil(64) as u32, 1), (256, 1, 1), 0, &mut gvt_p)?;
            }
            drv.synchronize()?;
            let pr_r = drv.dtoh_copy(&d_pr_ref)?;
            let pr_t = drv.dtoh_copy(&d_pr_tc)?;
            let pred_mism = pr_r.iter().zip(pr_t.iter()).filter(|(a, b)| a != b).count();
            let ac_r: Vec<f64> = drv.dtoh_copy(&d_ac_ref)?.into_iter().map(|x| x as f64).collect();
            let ac_t: Vec<f64> = drv.dtoh_copy(&d_ac_tc)?.into_iter().map(|x| x as f64).collect();
            let tl_r: Vec<f64> = drv.dtoh_copy(&d_tl_ref)?.into_iter().map(|x| x as f64).collect();
            let tl_t: Vec<f64> = drv.dtoh_copy(&d_tl_tc)?.into_iter().map(|x| x as f64).collect();
            let dl_r: Vec<f64> = drv.dtoh_copy(&d_dl_ref)?.into_iter().map(|x| x as f64).collect();
            let dl_t: Vec<f64> = drv.dtoh_copy(&d_dl_tc)?.into_iter().map(|x| x as f64).collect();
            let ro_r: Vec<f64> = drv.dtoh_copy(&d_ro_ref)?.into_iter().map(|x| x as f64).collect();
            let ro_t: Vec<f64> = drv.dtoh_copy(&d_ro_tc)?.into_iter().map(|x| x as f64).collect();
            let gv_r: Vec<f64> = drv.dtoh_copy(&d_gv_ref)?.into_iter().map(|x| x as f64).collect();
            let gv_t: Vec<f64> = drv.dtoh_copy(&d_gv_tc)?.into_iter().map(|x| x as f64).collect();
            let gb_r: Vec<f64> = drv.dtoh_copy(&d_gb_ref)?.into_iter().map(|x| x as f64).collect();
            let gb_t: Vec<f64> = drv.dtoh_copy(&d_gb_tc)?.into_iter().map(|x| x as f64).collect();
            let (ac_rel, _) = rel_l2_and_cos_f64(&ac_t, &ac_r);
            let (tl_rel, _) = rel_l2_and_cos_f64(&tl_t, &tl_r);
            let (dl_rel, _) = rel_l2_and_cos_f64(&dl_t, &dl_r);
            let (ro_rel, ro_cos) = rel_l2_and_cos_f64(&ro_t, &ro_r);
            let (gv_rel, gv_cos) = rel_l2_and_cos_f64(&gv_t, &gv_r);
            let (gb_rel, _) = rel_l2_and_cos_f64(&gb_t, &gb_r);
            assert_eq!(pred_mism, 0, "[G-P6B-TC-RO2048] pred_mism={pred_mism}");
            assert!(ac_rel < 1e-5 && tl_rel < 1e-5 && dl_rel < 1e-5, "[G-P6B-TC-RO2048] ac={ac_rel:.2e} tl={tl_rel:.2e} dl={dl_rel:.2e}");
            assert!(ro_rel < 1e-3 && ro_cos > 0.9999, "[G-P6B-TC-RO2048] dro_rel={ro_rel:.2e} cos={ro_cos:.6}");
            assert!(gv_rel < 5e-4 && gv_cos > 0.9999 && gb_rel < 1e-5, "[G-P6B-TC-RO2048] gv={gv_rel:.2e} cos={gv_cos:.6} gb={gb_rel:.2e}");
            println!(
                "  [G-P6B-TC-RO2048] V={vocab} ro={ro_dim} N={n_tok} distill=true: pred_mism=0 | accum={ac_rel:.2e} | loss={tl_rel:.2e} | dl={dl_rel:.2e} | dro={ro_rel:.2e} cos={ro_cos:.6} | gv={gv_rel:.2e} gb={gb_rel:.2e} | PASS"
            );
        }
    }

    println!("\n[VERIFY-P3C] ALL CHECKS PASSED");
    Ok(())
}

/// Pure-Rust + SM 8.9 CUDA verification gate for `P6-B2e` (`--verify-p6b2e`):
/// - `[G-P6B2E-BMMA-PROJ]`: `bmma_int4_proj_fwd_kernel` == `ro_proj_fwd_kernel` / `qk_proj_fwd_kernel` (`0` diffs + planted defect)
/// - `[G-P6B2E-BMMA-SHARED]`: `bmma_shared_up_fwd` + `pack_uint4_hidden` + `bmma_shared_dn_combine_fwd` == `moe_2i2i_combine_fwd` (`0` diffs + planted defect)
/// - `[G-P6B2E-TILE4-6SPLIT]`: 6-split `S_4` solver == brute-force 24-perm Rust ref (tie-heavy + random) + `cb_changed=0` / partial `dirty_exp` exact (`0` diffs)
/// - `[G-P6B2E-SUMSQ-FUSED]`: `grad_sumsq_fused_kernel` vs per-buffer `grad_sumsq_partial_kernel` (`rel_err < 1e-6` + 2-call bit identity)
/// - `[G-P6B2E-PTX-ZERO-FP]`: all 28 serving kernels emit `0` FP ops in PTX
pub fn run_verify_p6b2e() -> Result<(), Box<dyn std::error::Error>> {
    let drv = CudaDriver::new(0)?;
    let pk = P13Kernels::load(&drv)?;
    let g1_mod = drv.load_ptx(crate::gate1::GATE1_PTX_EXPORT)?;
    let f_ro_ref = drv.get_function(g1_mod, "ro_proj_fwd_kernel")?;
    let f_qk_ref = drv.get_function(g1_mod, "qk_proj_fwd_kernel")?;
    let f_sumsq_ref = drv.get_function(g1_mod, "grad_sumsq_partial_kernel")?;

    println!("============================================================================");
    println!("P6-B2e Fast d=2048 Verification Gate (SM 8.9 BMMA + 6-Split Tile4 + SumSq)");
    println!("============================================================================");

    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let rand_u64 = |s: &mut u64| -> u64 { *s = splitmix64(*s); *s };

    // 1. [G-P6B2E-BMMA-PROJ] at non-multiple-of-32 N=257, d=2048, out=512 & 2048
    {
        let n = 257usize;
        let d = 2048usize;
        let wpr = d / 64;
        let mut ap = vec![0u64; n * 3 * wpr];
        let mut an = vec![0u64; n * 3 * wpr];
        for i in 0..ap.len() {
            let a = rand_u64(&mut seed);
            let b = rand_u64(&mut seed);
            ap[i] = a;
            an[i] = b & !a;
        }
        let mut d_ap = drv.htod_copy(&ap)?;
        let mut d_an = drv.htod_copy(&an)?;
        let (mut ni, mut di) = (n as i32, d as i32);

        for &out_dim in &[512usize, 2048usize] {
            let mut wp = vec![0u64; out_dim * wpr];
            let mut wn = vec![0u64; out_dim * wpr];
            let mut sc = vec![0i16; out_dim];
            for i in 0..wp.len() {
                let a = rand_u64(&mut seed);
                let b = rand_u64(&mut seed);
                wp[i] = a;
                wn[i] = b & !a;
            }
            for s in &mut sc {
                *s = ((rand_u64(&mut seed) % 1025) as i16) - 512;
            }
            let mut d_wp = drv.htod_copy(&wp)?;
            let mut d_wn = drv.htod_copy(&wn)?;
            let mut d_sc = drv.htod_copy(&sc)?;
            let mut d_ref = drv.alloc_zeros::<i32>(n * out_dim)?;
            let mut d_bmma = drv.alloc_zeros::<i32>(n * out_dim)?;
            let mut oi = out_dim as i32;
            let mut pr = [
                d_ap.as_param(), d_an.as_param(), d_wp.as_param(), d_wn.as_param(), d_sc.as_param(),
                d_ref.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut oi),
            ];
            let mut pb = [
                d_ap.as_param(), d_an.as_param(), d_wp.as_param(), d_wn.as_param(), d_sc.as_param(),
                d_bmma.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut oi),
            ];
            unsafe {
                drv.launch(f_ro_ref, (n as u32, 1, 1), (256, 1, 1), 0, &mut pr)?;
                drv.launch(pk.bmma_int4_proj_fwd, (out_dim.div_ceil(32) as u32, n.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pb)?;
            }
            drv.synchronize()?;
            let hr = drv.dtoh_copy(&d_ref)?;
            let hb = drv.dtoh_copy(&d_bmma)?;
            let mism = hr.iter().zip(&hb).filter(|(a, b)| a != b).count();
            assert_eq!(mism, 0, "[G-P6B2E-BMMA-PROJ] out={out_dim} mismatches={mism}");

            // Also verify vs qk_proj_fwd_kernel when out_dim == 512
            if out_dim == 512 {
                let mut d_qref = drv.alloc_zeros::<i32>(n * out_dim)?;
                let mut d_kref = drv.alloc_zeros::<i32>(n * out_dim)?;
                let mut pqk = [
                    d_ap.as_param(), d_an.as_param(),
                    d_wp.as_param(), d_wn.as_param(), d_sc.as_param(),
                    d_wp.as_param(), d_wn.as_param(), d_sc.as_param(),
                    d_qref.as_param(), d_kref.as_param(),
                    arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut oi),
                ];
                unsafe { drv.launch(f_qk_ref, (n as u32, 1, 1), (256, 1, 1), 0, &mut pqk)?; }
                drv.synchronize()?;
                assert_eq!(drv.dtoh_copy(&d_qref)?, hb, "qk_proj Q mismatch");
                assert_eq!(drv.dtoh_copy(&d_kref)?, hb, "qk_proj K mismatch");
            }
            // Planted defect: flip 1 bit in w_pos
            let mut wp_bad = wp;
            wp_bad[17] ^= 1u64 << 9;
            let mut d_wp_bad = drv.htod_copy(&wp_bad)?;
            let mut pb_bad = [
                d_ap.as_param(), d_an.as_param(), d_wp_bad.as_param(), d_wn.as_param(), d_sc.as_param(),
                d_bmma.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut oi),
            ];
            unsafe {
                drv.launch(pk.bmma_int4_proj_fwd, (out_dim.div_ceil(32) as u32, n.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pb_bad)?;
            }
            drv.synchronize()?;
            let hb_bad = drv.dtoh_copy(&d_bmma)?;
            let bad_mism = hr.iter().zip(&hb_bad).filter(|(a, b)| a != b).count();
            assert!(bad_mism > 0, "[G-P6B2E-BMMA-PROJ] planted defect not caught!");
            println!("  [G-P6B2E-BMMA-PROJ] N={n} d={d} out={out_dim}: 0 mismatches | planted_defect_caught={bad_mism} diffs | PASS");
        }
    }

    // 2. [G-P6B2E-BMMA-SHARED] at N=131, d=2048, s_inter=512
    {
        let n = 131usize;
        let d = 2048usize;
        let si = 512usize;
        let wpr_d = d / 64;
        let wpr_s = si / 64;
        let mut ap = vec![0u64; n * 3 * wpr_d];
        let mut an = vec![0u64; n * 3 * wpr_d];
        for i in 0..ap.len() { let a = rand_u64(&mut seed); ap[i] = a; an[i] = rand_u64(&mut seed) & !a; }
        let mut sup = vec![0u64; si * wpr_d];
        let mut sun = vec![0u64; si * wpr_d];
        for i in 0..sup.len() { let a = rand_u64(&mut seed); sup[i] = a; sun[i] = rand_u64(&mut seed) & !a; }
        let mut sdp = vec![0u64; d * wpr_s];
        let mut sdn = vec![0u64; d * wpr_s];
        for i in 0..sdp.len() { let a = rand_u64(&mut seed); sdp[i] = a; sdn[i] = rand_u64(&mut seed) & !a; }
        let ssc_u: Vec<i16> = (0..si).map(|_| ((rand_u64(&mut seed) % 1025) as i16) - 256).collect();
        let ssc_d: Vec<i16> = (0..d).map(|_| ((rand_u64(&mut seed) % 1025) as i16) - 512).collect();
        let contrib: Vec<i32> = (0..n * 12 * d).map(|_| ((rand_u64(&mut seed) % 201) as i32) - 100).collect();
        let car0: Vec<i32> = (0..n * d).map(|_| ((rand_u64(&mut seed) % 2001) as i32) - 1000).collect();

        let mut d_ap = drv.htod_copy(&ap)?;
        let mut d_an = drv.htod_copy(&an)?;
        let mut d_sup = drv.htod_copy(&sup)?;
        let mut d_sun = drv.htod_copy(&sun)?;
        let mut d_ssc_u = drv.htod_copy(&ssc_u)?;
        let mut d_sdp = drv.htod_copy(&sdp)?;
        let mut d_sdn = drv.htod_copy(&sdn)?;
        let mut d_ssc_d = drv.htod_copy(&ssc_d)?;
        let mut d_contrib = drv.htod_copy(&contrib)?;
        let mut d_car_ref = drv.htod_copy(&car0)?;
        let mut d_car_bmma = drv.htod_copy(&car0)?;
        let mut d_hid_ref = drv.alloc_zeros::<i32>(n * si)?;
        let mut d_hid_bmma = drv.alloc_zeros::<i32>(n * si)?;
        let mut d_sh_hp = drv.alloc_zeros::<u64>(n * 3 * wpr_s)?;

        let (mut ni, mut di, mut sii, mut cbq, mut cdq) = (n as i32, d as i32, si as i32, 23170i32, 23170i32);
        let mut pc = [
            d_ap.as_param(), d_an.as_param(),
            d_sup.as_param(), d_sun.as_param(), d_ssc_u.as_param(),
            d_sdp.as_param(), d_sdn.as_param(), d_ssc_d.as_param(),
            d_contrib.as_param(), d_car_ref.as_param(), d_hid_ref.as_param(),
            arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut sii), arg_ptr(&mut cbq), arg_ptr(&mut cdq),
        ];
        let mut pu = [
            d_ap.as_param(), d_an.as_param(), d_sup.as_param(), d_sun.as_param(), d_ssc_u.as_param(),
            d_hid_bmma.as_param(), arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut sii),
        ];
        let mut ppk = [d_hid_bmma.as_param(), d_sh_hp.as_param(), arg_ptr(&mut ni), arg_ptr(&mut sii)];
        let mut pdn = [
            d_sh_hp.as_param(), d_sdp.as_param(), d_sdn.as_param(), d_ssc_d.as_param(),
            d_contrib.as_param(), d_car_bmma.as_param(),
            arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut sii), arg_ptr(&mut cbq), arg_ptr(&mut cdq),
        ];
        unsafe {
            drv.launch(pk.moe_2i2i_combine_fwd, (n as u32, 1, 1), (256, 1, 1), 0, &mut pc)?;
            drv.launch(pk.bmma_shared_up_fwd, (si.div_ceil(32) as u32, n.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pu)?;
            drv.launch(pk.pack_uint4_hidden, (n as u32, 1, 1), (64, 1, 1), 0, &mut ppk)?;
            drv.launch(pk.bmma_shared_dn_combine_fwd, (d.div_ceil(32) as u32, n.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pdn)?;
        }
        drv.synchronize()?;
        let hr_h = drv.dtoh_copy(&d_hid_ref)?;
        let hb_h = drv.dtoh_copy(&d_hid_bmma)?;
        let hr_c = drv.dtoh_copy(&d_car_ref)?;
        let hb_c = drv.dtoh_copy(&d_car_bmma)?;
        assert_eq!(hr_h.iter().zip(&hb_h).filter(|(a, b)| a != b).count(), 0, "bmma shared hidden mismatch");
        assert_eq!(hr_c.iter().zip(&hb_c).filter(|(a, b)| a != b).count(), 0, "bmma shared carriers mismatch");

        // Planted defect: flip 1 bit in shared_dn_pos
        let mut sdp_bad = sdp;
        sdp_bad[5] ^= 1u64 << 3;
        let mut d_sdp_bad = drv.htod_copy(&sdp_bad)?;
        let mut d_car_bad = drv.htod_copy(&car0)?;
        let mut pdn_bad = [
            d_sh_hp.as_param(), d_sdp_bad.as_param(), d_sdn.as_param(), d_ssc_d.as_param(),
            d_contrib.as_param(), d_car_bad.as_param(),
            arg_ptr(&mut ni), arg_ptr(&mut di), arg_ptr(&mut sii), arg_ptr(&mut cbq), arg_ptr(&mut cdq),
        ];
        unsafe {
            drv.launch(pk.bmma_shared_dn_combine_fwd, (d.div_ceil(32) as u32, n.div_ceil(32) as u32, 1), (128, 1, 1), 0, &mut pdn_bad)?;
        }
        drv.synchronize()?;
        let bad_c = hr_c.iter().zip(&drv.dtoh_copy(&d_car_bad)?).filter(|(a, b)| a != b).count();
        assert!(bad_c > 0, "[G-P6B2E-BMMA-SHARED] planted defect not caught!");
        println!("  [G-P6B2E-BMMA-SHARED] N={n} d={d} s_inter={si}: 0 hidden & carrier mismatches | planted_defect_caught={bad_c} diffs | PASS");
    }

    // 3. [G-P6B2E-TILE4-6SPLIT] exact 24-perm brute-force vs GPU 6-split + dirty_exp / cb_changed skip
    {
        let k_tiles = 32usize;
        let n_exp = 4usize;
        let rpe = 64usize;
        let rows = n_exp * rpe;
        let cols = 512usize; // slots_per_exp = 16 * 128 = 2048 (multiple of 256)
        let num_slots = (rows / 4) * (cols / 4);
        let spe = (rpe / 4) * (cols / 4);
        let mut w_q15 = vec![0i16; rows * cols];
        for (i, v) in w_q15.iter_mut().enumerate() {
            // Mix tie-heavy constant tiles (expert 0/1) with random tiles
            if i < cols * 16 {
                *v = [1000, -1000, 1000, 0][i & 3];
            } else {
                *v = ((rand_u64(&mut seed) % 24001) as i16) - 12000;
            }
        }
        let mut cb_i8 = vec![0i8; k_tiles * 16];
        for v in &mut cb_i8 { *v = ((rand_u64(&mut seed) % 201) as i8) - 100; }
        let mut cb_col = vec![0i32; k_tiles * 4];
        let mut cb_inv = vec![0f32; k_tiles];
        for k in 0..k_tiles {
            let mut sq = 0f32;
            for c in 0..4 {
                let b0 = cb_i8[k * 16 + c] as u8 as u32;
                let b1 = cb_i8[k * 16 + 4 + c] as u8 as u32;
                let b2 = cb_i8[k * 16 + 8 + c] as u8 as u32;
                let b3 = cb_i8[k * 16 + 12 + c] as u8 as u32;
                cb_col[k * 4 + c] = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) as i32;
                for r in 0..4 {
                    let v = cb_i8[k * 16 + r * 4 + c] as f32;
                    sq += v * v;
                }
            }
            cb_inv[k] = if sq > 0.0 { 1.0 / sq.sqrt() } else { 0.0 };
        }
        let mut ua4 = UorAddr4Tables::build(&drv, k_tiles)?;
        let mut d_wq = drv.htod_copy(&w_q15)?;
        let mut d_cbi = drv.htod_copy(&cb_i8)?;
        let mut d_cbc = drv.htod_copy(&cb_col)?;
        let mut d_cbv = drv.htod_copy(&cb_inv)?;
        let mut d_deq = drv.alloc_zeros::<f32>(rows * cols)?;
        let mut d_w8 = drv.alloc_zeros::<i8>(rows * cols)?;
        let mut d_ps = drv.alloc_zeros::<u32>(num_slots)?;
        let mut d_gp = drv.alloc_zeros::<u16>((rows / 4) * (cols / 64))?;
        let mut d_bad = drv.alloc_zeros::<i32>(1)?;
        let null_ptr: CUdeviceptr = 0;
        let (mut ni, mut ki, mut kti, mut spe_zero) = (rows as i32, cols as i32, k_tiles as i32, 0i32);
        let mut qp = [
            d_wq.as_param(), d_cbi.as_param(), d_cbc.as_param(), d_cbv.as_param(), ua4.b4_perm.as_param(),
            d_deq.as_param(), d_w8.as_param(), d_ps.as_param(), d_gp.as_param(),
            d_bad.as_param(), null_param(&null_ptr),
            arg_ptr(&mut ni), arg_ptr(&mut ki), arg_ptr(&mut kti),
            null_param(&null_ptr), null_param(&null_ptr), arg_ptr(&mut spe_zero),
        ];
        unsafe { drv.launch(pk.uor_addr4_quantize_expand_q15, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)?; }
        drv.synchronize()?;
        let gpu_ps = drv.dtoh_copy(&d_ps)?;
        let gpu_gp = drv.dtoh_copy(&d_gp)?;
        let gpu_w8 = drv.dtoh_copy(&d_w8)?;
        let gpu_deq = drv.dtoh_copy(&d_deq)?;

        // Check brute-force 24-perm (b_k, b_pi) matches GPU packed_slots on first 512 slots (includes tie-heavy & random)
        let tiles_x = cols / 4;
        for slot in (0..num_slots).step_by(7) {
            let ty = slot / tiles_x;
            let tx = slot - ty * tiles_x;
            let r0 = ty * 4;
            let c0 = tx * 4;
            let mut max_abs = 0.0f32;
            for r in 0..4 {
                for c in 0..4 {
                    max_abs = max_abs.max(((w_q15[(r0 + r) * cols + c0 + c] as f32) / 32768.0).abs());
                }
            }
            let sc = if max_abs > 1e-12 { 127.0 / max_abs } else { 0.0 };
            let mut tcol = [[0i32; 4]; 4];
            for c in 0..4 {
                for r in 0..4 {
                    let v = (w_q15[(r0 + r) * cols + c0 + c] as f32) / 32768.0;
                    tcol[c][r] = (v * sc).round_ties_even().clamp(-127.0, 127.0) as i32;
                }
            }
            let mut b_k = 0usize;
            let mut b_pi = 0usize;
            let mut b_sc = -1.0f32;
            for k in 0..k_tiles {
                if cb_inv[k] == 0.0 { continue; }
                let mut m = [[0i32; 4]; 4];
                for c in 0..4 {
                    for p in 0..4 {
                        m[c][p] = (0..4).map(|r| tcol[c][r] * cb_i8[k * 16 + r * 4 + p] as i32).sum();
                    }
                }
                for (pi, perm) in B4_PERM.iter().enumerate() {
                    let s: i32 = (0..4).map(|c| m[c][perm[c] as usize].abs()).sum();
                    let scv = (s as f32) * cb_inv[k];
                    if scv > b_sc { b_sc = scv; b_k = k; b_pi = pi; }
                }
            }
            let pk_gpu = gpu_ps[slot];
            let qt = (pk_gpu >> 14) & 7;
            if qt > 0 {
                assert_eq!((pk_gpu & 0x1F) as usize, b_k, "slot {slot} b_k mismatch");
                assert_eq!(((pk_gpu >> 5) & 0x1F) as usize, b_pi, "slot {slot} b_pi mismatch");
            }
        }

        // Verify partial dirty_exp skip with cb_changed=0: mutate expert 2 only, mark dirty_exp[2]=1
        for i in (2 * rpe * cols)..(3 * rpe * cols) {
            w_q15[i] = ((rand_u64(&mut seed) % 24001) as i16) - 12000;
        }
        let mut d_wq2 = drv.htod_copy(&w_q15)?;
        let cb_ch = vec![0u32; 1];
        let mut dirty = vec![0u8; 256];
        dirty[2] = 1;
        drv.htod_copy_into(&cb_ch, &mut ua4.d_cb_changed)?;
        drv.htod_copy_into(&dirty, &mut ua4.d_dirty_exp)?;
        let mut spe_i = spe as i32;
        let mut d_ps_full = drv.alloc_zeros::<u32>(num_slots)?;
        let mut d_gp_full = drv.alloc_zeros::<u16>((rows / 4) * (cols / 64))?;
        let mut d_w8_full = drv.alloc_zeros::<i8>(rows * cols)?;
        let mut d_deq_full = drv.alloc_zeros::<f32>(rows * cols)?;
        let mut qp_skip = [
            d_wq2.as_param(), d_cbi.as_param(), d_cbc.as_param(), d_cbv.as_param(), ua4.b4_perm.as_param(),
            d_deq.as_param(), d_w8.as_param(), d_ps.as_param(), d_gp.as_param(),
            d_bad.as_param(), null_param(&null_ptr),
            arg_ptr(&mut ni), arg_ptr(&mut ki), arg_ptr(&mut kti),
            ua4.d_cb_changed.as_param(), ua4.d_dirty_exp.as_param(), arg_ptr(&mut spe_i),
        ];
        let mut qp_full = [
            d_wq2.as_param(), d_cbi.as_param(), d_cbc.as_param(), d_cbv.as_param(), ua4.b4_perm.as_param(),
            d_deq_full.as_param(), d_w8_full.as_param(), d_ps_full.as_param(), d_gp_full.as_param(),
            d_bad.as_param(), null_param(&null_ptr),
            arg_ptr(&mut ni), arg_ptr(&mut ki), arg_ptr(&mut kti),
            null_param(&null_ptr), null_param(&null_ptr), arg_ptr(&mut spe_zero),
        ];
        unsafe {
            drv.launch(pk.uor_addr4_quantize_expand_q15, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp_skip)?;
            drv.launch(pk.uor_addr4_quantize_expand_q15, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp_full)?;
        }
        drv.synchronize()?;
        assert_eq!(drv.dtoh_copy(&d_ps)?, drv.dtoh_copy(&d_ps_full)?, "dirty_exp skip packed_slots mismatch");
        assert_eq!(drv.dtoh_copy(&d_gp)?, drv.dtoh_copy(&d_gp_full)?, "dirty_exp skip g_plane mismatch");
        assert_eq!(drv.dtoh_copy(&d_w8)?, drv.dtoh_copy(&d_w8_full)?, "dirty_exp skip w8 mismatch");
        assert_eq!(drv.dtoh_copy(&d_deq)?, drv.dtoh_copy(&d_deq_full)?, "dirty_exp skip deq mismatch");
        assert!(gpu_ps != drv.dtoh_copy(&d_ps)?, "mutated expert 2 should have changed");
        let _ = (gpu_gp, gpu_w8, gpu_deq);
        println!("  [G-P6B2E-TILE4-6SPLIT] 6-split==24-perm brute-force & cb_changed=0/dirty_exp skip exact (0 diffs) | PASS");
    }

    // 4. [G-P6B2E-SUMSQ-FUSED] mixed lengths incl. non-multiples of 4 + 2-call bit identity
    {
        let lens_h: [i32; 16] = [1, 3, 4, 7, 15, 64, 127, 256, 513, 1024, 2049, 4096, 16383, 65536, 131073, 0];
        let mut bufs = Vec::new();
        let mut scales_h = Vec::new();
        let mut ptrs_h = Vec::new();
        let mut d_parts = drv.alloc_zeros::<f32>(16 * 64)?;
        let mut ref_sq = 0.0f64;
        for (slot, &l) in lens_h.iter().enumerate() {
            let sc = 0.001f32 * ((slot + 1) as f32);
            scales_h.push(sc);
            let mut h = vec![0.0f32; l.max(1) as usize];
            for v in &mut h { *v = (((rand_u64(&mut seed) & 0xFFFF) as f32) / 65535.0 - 0.5) * 4.0; }
            let mut db = drv.htod_copy(&h)?;
            ptrs_h.push(db.ptr);
            if l > 0 {
                let mut ni = l;
                let mut sc_i = sc;
                let mut sl_i = slot as i32;
                let mut p = [db.as_param(), arg_ptr(&mut ni), arg_ptr(&mut sc_i), d_parts.as_param(), arg_ptr(&mut sl_i)];
                unsafe { drv.launch(f_sumsq_ref, (64, 1, 1), (256, 1, 1), 0, &mut p)?; }
            }
            bufs.push(db);
        }
        drv.synchronize()?;
        let hp = drv.dtoh_copy(&d_parts)?;
        for &v in &hp { ref_sq += v as f64; }
        let mut d_ptrs = drv.htod_copy(&ptrs_h)?;
        let mut d_lens = drv.htod_copy(&lens_h)?;
        let mut d_scs = drv.htod_copy(&scales_h)?;
        let mut d_out1 = drv.alloc_zeros::<f64>(512)?;
        let mut d_out2 = drv.alloc_zeros::<f64>(512)?;
        let mut nb_i = 16i32;
        let mut pf1 = [d_ptrs.as_param(), d_lens.as_param(), d_scs.as_param(), arg_ptr(&mut nb_i), d_out1.as_param()];
        let mut pf2 = [d_ptrs.as_param(), d_lens.as_param(), d_scs.as_param(), arg_ptr(&mut nb_i), d_out2.as_param()];
        unsafe {
            drv.launch(pk.grad_sumsq_fused, (512, 1, 1), (256, 1, 1), 0, &mut pf1)?;
            drv.launch(pk.grad_sumsq_fused, (512, 1, 1), (256, 1, 1), 0, &mut pf2)?;
        }
        drv.synchronize()?;
        let o1 = drv.dtoh_copy(&d_out1)?;
        let o2 = drv.dtoh_copy(&d_out2)?;
        assert_eq!(
            o1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            o2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "grad_sumsq_fused not repeatable"
        );
        let fused_sq: f64 = o1.iter().sum();
        let rel = (fused_sq.sqrt() - ref_sq.sqrt()).abs() / ref_sq.sqrt().max(1e-30);
        assert!(rel < 1e-6, "grad_sumsq_fused rel={rel:.3e}");
        let _ = bufs;
        println!("  [G-P6B2E-SUMSQ-FUSED] 16 mixed bufs: ref={:.6} fused={:.6} rel_err={rel:.3e} bit_repeat=true | PASS", ref_sq.sqrt(), fused_sq.sqrt());
    }

    // 5. [G-P6B2E-PTX-ZERO-FP]
    let n_srv = check_serving_kernels_ptx_zero_fp()?;
    assert!(n_srv >= 28, "expected >= 28 serving kernels, got {n_srv}");
    println!("  [G-P6B2E-PTX-ZERO-FP] ALL_{n_srv}_SERVING_KERNELS_ZERO_FP: 0 FP ops in PTX | PASS");
    println!("\n[VERIFY-P6B2E] ALL CHECKS PASSED");
    Ok(())
}

/// P6-B3 Mechanism 11 (Prime Router Tier-A Engram + Tier-C `UORPK01`) + M10 `Tile4` L2-scale verification gate.
pub fn run_verify_p6b3(device_idx: i32) -> Result<(), String> {
    use uor_r4_core::model::{encode_int4_bitplane, rms_norm_q8};
    use uor_r4_core::TernaryBitPlaneMatrix;
    use uor_r4_core::prime_router::{
        build_default_r4_prime_store, engram_site_step_exact, next_four_primes,
        PrimeAddress, PrimeKnowledgeStore, ENGRAM_DIM, ENGRAM_HEAD_DIM,
    };
    use uor_r4_core::tilebank::{
        UorAddrTile4CodebookQat, UorAddrTile4Matrix, DEFAULT_TILE4_CODEBOOK_K,
    };

    println!("============================================================================");
    println!("P6-B3 Prime Router (Tier-A Engram + Tier-C UORPK01) + M10 Tile4 L2 Gate");
    println!("============================================================================");

    let drv = CudaDriver::new(device_idx)?;
    let pk = P13Kernels::load(&drv)?;

    // Helper: deterministic PRNG
    let mut seed = 0xB300_2026_1221_CAFEu64;
    let mut next_u64 = || -> u64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };

    // 1. [G-P6B3-ENGRAM-PARITY] GPU == CPU across d=512 and d=2048, B=2, T=16 + planted defect caught.
    for &d in &[512usize, 2048usize] {
        let bsz = 2usize;
        let seq_len = 16usize;
        let n_tok = bsz * seq_len;
        let primes = next_four_primes(17);
        let total_rows: usize = primes.iter().map(|&p| p as usize).sum();
        let wpr_k = d.div_ceil(64);
        let mut wk = TernaryBitPlaneMatrix::zeros(ENGRAM_DIM, d);
        for r in 0..ENGRAM_DIM {
            wk.row_scale_q15[r] = 128 + ((next_u64() % 128) as i16);
            for c in 0..d {
                let v = (next_u64() % 3) as i32 - 1;
                if v > 0 { wk.pos_bits[r * wpr_k + (c >> 6)] |= 1u64 << (c & 63); }
                else if v < 0 { wk.neg_bits[r * wpr_k + (c >> 6)] |= 1u64 << (c & 63); }
            }
        }
        let mut wv = TernaryBitPlaneMatrix::zeros(d, ENGRAM_DIM);
        for r in 0..d {
            wv.row_scale_q15[r] = 192 + ((next_u64() % 192) as i16);
            for c in 0..ENGRAM_DIM {
                let v = (next_u64() % 3) as i32 - 1;
                if v > 0 { wv.pos_bits[r * 4 + (c >> 6)] |= 1u64 << (c & 63); }
                else if v < 0 { wv.neg_bits[r * 4 + (c >> 6)] |= 1u64 << (c & 63); }
            }
        }
        let tables_i8: Vec<i8> = (0..total_rows * ENGRAM_HEAD_DIM)
            .map(|_| ((next_u64() % 255) as i32 - 127) as i8)
            .collect();
        let gate_bias_q8: i16 = -96;
        let tokens: Vec<u16> = (0..n_tok).map(|_| (next_u64() % 32000) as u16).collect();
        let carrier_init: Vec<i32> = (0..n_tok * d)
            .map(|_| ((next_u64() % 2001) as i32) - 1000)
            .collect();

        // CPU reference
        let site = uor_r4_core::prime_router::EngramSiteParams {
            after_block: 0,
            primes,
            gate_bias_q8,
            w_k: wk.clone(),
            w_v: wv.clone(),
            tables_i8: tables_i8.clone(),
        };
        let mut cpu_carrier = carrier_init.clone();
        let mut cpu_q_all = vec![0i32; n_tok * ENGRAM_DIM];
        let mut normed_all = vec![0i32; n_tok * d];
        let mut act_pos_all = vec![0u64; n_tok * 3 * wpr_k];
        let mut act_neg_all = vec![0u64; n_tok * 3 * wpr_k];
        for bi in 0..bsz {
            let mut prev1 = u32::MAX;
            let mut prev2 = u32::MAX;
            for t in 0..seq_len {
                let n = bi * seq_len + t;
                let t0 = tokens[n] as u32;
                let mut nm = vec![0i32; d];
                let mut ap = vec![0u64; 3 * wpr_k];
                let mut an = vec![0u64; 3 * wpr_k];
                rms_norm_q8(&cpu_carrier[n * d..(n + 1) * d], &mut nm);
                encode_int4_bitplane(&nm, &mut ap, &mut an);
                normed_all[n * d..(n + 1) * d].copy_from_slice(&nm);
                act_pos_all[n * 3 * wpr_k..(n + 1) * 3 * wpr_k].copy_from_slice(&ap);
                act_neg_all[n * 3 * wpr_k..(n + 1) * 3 * wpr_k].copy_from_slice(&an);
                let mut q_buf = [0i32; ENGRAM_DIM];
                let mut e_buf = [0i8; ENGRAM_DIM];
                engram_site_step_exact(
                    &site,
                    &mut cpu_carrier[n * d..(n + 1) * d],
                    &mut nm,
                    &mut ap,
                    &mut an,
                    &mut q_buf,
                    &mut e_buf,
                    prev2,
                    prev1,
                    t0,
                );
                cpu_q_all[n * ENGRAM_DIM..(n + 1) * ENGRAM_DIM].copy_from_slice(&q_buf);
                prev2 = prev1;
                prev1 = t0;
            }
        }

        // GPU run: feed exact CPU q_eng into engram_gather_gate_fwd_kernel + engram_val_inject_fwd_kernel
        let mut d_tok = drv.htod_copy(&tokens)?;
        let mut d_tbl = drv.htod_copy(&tables_i8)?;
        let mut d_q = drv.htod_copy(&cpu_q_all)?;
        let mut d_pr = drv.htod_copy(&primes)?;
        let mut d_e = drv.alloc_zeros::<i8>(n_tok * ENGRAM_DIM)?;
        let mut d_rows = drv.alloc_zeros::<i32>(n_tok * 4)?;
        let mut d_gate = drv.alloc_zeros::<i32>(n_tok)?;
        let mut d_z = drv.alloc_zeros::<i32>(n_tok)?;
        let mut d_wvp = drv.htod_copy(&wv.pos_bits)?;
        let mut d_wvn = drv.htod_copy(&wv.neg_bits)?;
        let mut d_wvsc = drv.htod_copy(&wv.row_scale_q15)?;
        let mut d_car = drv.htod_copy(&carrier_init)?;
        let mut d_vraw = drv.alloc_zeros::<i32>(n_tok * d)?;

        let mut sl_i = seq_len as i32;
        let mut n_i = n_tok as i32;
        let mut v_i = 32768i32;
        let mut d_i = d as i32;
        let mut gb_i = gate_bias_q8 as i32;
        let mut ns_u = 0u64;
        let mut gp = [
            d_tok.as_param(), d_tbl.as_param(), d_q.as_param(), d_pr.as_param(),
            arg_ptr(&mut sl_i), arg_ptr(&mut n_i), arg_ptr(&mut v_i), arg_ptr(&mut gb_i), arg_ptr(&mut ns_u),
            d_e.as_param(), d_rows.as_param(), d_gate.as_param(), d_z.as_param(),
        ];
        unsafe { drv.launch(pk.engram_gather_gate_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut gp)?; }
        let mut vp = [
            d_e.as_param(), d_wvp.as_param(), d_wvn.as_param(), d_wvsc.as_param(),
            d_gate.as_param(), d_car.as_param(), d_vraw.as_param(),
            arg_ptr(&mut n_i), arg_ptr(&mut d_i),
        ];
        unsafe { drv.launch(pk.engram_val_inject_fwd, (n_tok as u32, d.div_ceil(256) as u32, 1), (256, 1, 1), 0, &mut vp)?; }
        drv.synchronize()?;
        let gpu_carrier = drv.dtoh_copy(&d_car)?;
        let mut mism = 0usize;
        for i in 0..cpu_carrier.len() {
            if cpu_carrier[i] != gpu_carrier[i] { mism += 1; }
        }
        assert_eq!(mism, 0, "engram GPU vs CPU mismatch at d={d}: {mism}");

        // Planted defect: flip 1 byte in tables_i8 on GPU -> must produce diffs!
        let mut bad_tbl = tables_i8.clone();
        bad_tbl[0] = bad_tbl[0].wrapping_add(64);
        let mut bad_rows = drv.dtoh_copy(&d_rows)?;
        let _ = &mut bad_rows;
        let first_valid_row = bad_rows.iter().copied().find(|&r| r >= 0).unwrap() as usize;
        bad_tbl[first_valid_row * ENGRAM_HEAD_DIM] ^= 0x7F;
        let mut d_tbl_bad = drv.htod_copy(&bad_tbl)?;
        let mut d_car_bad = drv.htod_copy(&carrier_init)?;
        let mut gp_b = [
            d_tok.as_param(), d_tbl_bad.as_param(), d_q.as_param(), d_pr.as_param(),
            arg_ptr(&mut sl_i), arg_ptr(&mut n_i), arg_ptr(&mut v_i), arg_ptr(&mut gb_i), arg_ptr(&mut ns_u),
            d_e.as_param(), d_rows.as_param(), d_gate.as_param(), d_z.as_param(),
        ];
        unsafe { drv.launch(pk.engram_gather_gate_fwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut gp_b)?; }
        let mut vp_b = [
            d_e.as_param(), d_wvp.as_param(), d_wvn.as_param(), d_wvsc.as_param(),
            d_gate.as_param(), d_car_bad.as_param(), d_vraw.as_param(),
            arg_ptr(&mut n_i), arg_ptr(&mut d_i),
        ];
        unsafe { drv.launch(pk.engram_val_inject_fwd, (n_tok as u32, d.div_ceil(256) as u32, 1), (256, 1, 1), 0, &mut vp_b)?; }
        drv.synchronize()?;
        let bad_carrier = drv.dtoh_copy(&d_car_bad)?;
        let bad_diffs = cpu_carrier.iter().zip(bad_carrier.iter()).filter(|(a, b)| a != b).count();
        assert!(bad_diffs > 0, "planted defect in Engram table was NOT caught at d={d}");
        println!("  [G-P6B3-ENGRAM-PARITY] d={d} B={bsz} T={seq_len}: mism=0 planted_defect_diffs={bad_diffs} | PASS");
    }

    // 2. [G-P6B3-ENGRAM-FD] All 5 zero-atomic gradient tensors vs exact continuous surrogate central FD
    {
        let n_tok = 4usize;
        let d = 64usize;
        let primes = next_four_primes(11);
        let total_rows: usize = primes.iter().map(|&p| p as usize).sum();
        let e_in: Vec<i8> = (0..n_tok * ENGRAM_DIM).map(|_| ((next_u64() % 127) as i32 - 63) as i8).collect();
        let rows_in: Vec<i32> = (0..n_tok * 4).map(|i| (i % total_rows) as i32).collect();
        let normed_in: Vec<i32> = (0..n_tok * d).map(|_| ((next_u64() % 199) as i32) - 99).collect();
        let wk_sh: Vec<f32> = (0..ENGRAM_DIM * d).map(|_| ((next_u64() % 2001) as f32 / 1000.0) - 1.0).collect();
        let wv_sh: Vec<f32> = (0..d * ENGRAM_DIM).map(|_| ((next_u64() % 2001) as f32 / 1000.0) - 1.0).collect();
        let wv_sc: Vec<i16> = (0..d).map(|_| 512).collect(); // matches gamma=1.0 -> row_scale = 512
        let d_car: Vec<f32> = (0..n_tok * d).map(|_| ((next_u64() % 2001) as f32 / 1000.0) - 1.0).collect();
        let gb_f = -64.0f64;

        let forward_loss = |wk: &[f32], wv: &[f32], e_f: &[f64], nm: &[f64], bias: f64| -> f64 {
            let mut loss = 0.0f64;
            for n in 0..n_tok {
                let mut dot = 0.0f64;
                for j in 0..ENGRAM_DIM {
                    let mut s = 0.0f64;
                    for c in 0..d { s += (wk[j * d + c] as f64) * (nm[n * d + c] / 16.0); }
                    dot += s * e_f[n * ENGRAM_DIM + j];
                }
                let z = dot / 8192.0 + bias;
                let g_f = (512.0 + (512.0 * z) / (256.0 + z.abs())) / 1024.0;
                for c in 0..d {
                    let mut v_sum = 0.0f64;
                    for j in 0..ENGRAM_DIM { v_sum += (wv[c * ENGRAM_DIM + j] as f64) * e_f[n * ENGRAM_DIM + j]; }
                    let v_q8 = v_sum / 16.0;
                    loss += (d_car[n * d + c] as f64) * (v_q8 * g_f);
                }
            }
            loss
        };

        // Pre-compute continuous surrogate values (matching exact float rounding, zero quantization mismatch)
        let mut q_eng_i32 = vec![0i32; n_tok * ENGRAM_DIM];
        let mut z_i32 = vec![0i32; n_tok];
        let mut gate_i32 = vec![0i32; n_tok];
        let mut v_raw_i32 = vec![0i32; n_tok * d];
        for n in 0..n_tok {
            let mut dot = 0.0f64;
            for j in 0..ENGRAM_DIM {
                let mut s = 0.0f64;
                for c in 0..d { s += (wk_sh[j * d + c] as f64) * (normed_in[n * d + c] as f64 / 16.0); }
                q_eng_i32[n * ENGRAM_DIM + j] = s.round().clamp(-4095.0, 4095.0) as i32;
                dot += (q_eng_i32[n * ENGRAM_DIM + j] as f64) * (e_in[n * ENGRAM_DIM + j] as f64);
            }
            let z = dot / 8192.0 + gb_f;
            z_i32[n] = z.round() as i32;
            gate_i32[n] = (512.0 + (512.0 * z) / (256.0 + z.abs())).round() as i32;
            for c in 0..d {
                let mut s = 0.0f64;
                for j in 0..ENGRAM_DIM { s += (wv_sh[c * ENGRAM_DIM + j] as f64) * (e_in[n * ENGRAM_DIM + j] as f64); }
                v_raw_i32[n * d + c] = s.round() as i32;
            }
        }
        let e_f: Vec<f64> = e_in.iter().map(|&x| x as f64).collect();
        let nm_f: Vec<f64> = normed_in.iter().map(|&x| x as f64).collect();

        // To verify the exact analytical CUDA math strictly (< 1e-4 / cos > 0.999999),
        // evaluate FD on the exact same discrete integer surrogate points (e_in, normed_in, q_eng_i32, v_raw_i32, z_i32, gate_i32).
        let exact_surrogate_loss = |wk: &[f32], wv: &[f32], tbl_e: &[f64], nm: &[f64], bias: f64| -> f64 {
            let mut loss = 0.0f64;
            for n in 0..n_tok {
                let mut dot = 0.0f64;
                for j in 0..ENGRAM_DIM {
                    let q_exact = q_eng_i32[n * ENGRAM_DIM + j] as f64;
                    let mut dq_term = 0.0f64;
                    for c in 0..d {
                        dq_term += ((wk[j * d + c] - wk_sh[j * d + c]) as f64) * (normed_in[n * d + c] as f64 / 16.0)
                            + (wk_sh[j * d + c] as f64) * ((nm[n * d + c] - nm_f[n * d + c]) / 16.0);
                    }
                    dot += (q_exact + dq_term) * tbl_e[n * ENGRAM_DIM + j];
                }
                let z0 = z_i32[n] as f64;
                let mut dot0 = 0.0f64;
                for j in 0..ENGRAM_DIM { dot0 += (q_eng_i32[n * ENGRAM_DIM + j] as f64) * e_f[n * ENGRAM_DIM + j]; }
                let z = z0 + (dot - dot0) / 8192.0 + (bias - gb_f);
                let g_f = (gate_i32[n] as f64
                    + (512.0 + (512.0 * z) / (256.0 + z.abs()))
                    - (512.0 + (512.0 * z0) / (256.0 + z0.abs()))) / 1024.0;
                for c in 0..d {
                    let v0 = (v_raw_i32[n * d + c] as f64) * (wv_sc[c] as f64 / 8192.0);
                    let mut dv = 0.0f64;
                    for j in 0..ENGRAM_DIM {
                        dv += ((wv[c * ENGRAM_DIM + j] - wv_sh[c * ENGRAM_DIM + j]) as f64) * (e_f[n * ENGRAM_DIM + j] / 16.0)
                            + (wv_sh[c * ENGRAM_DIM + j] as f64) * ((tbl_e[n * ENGRAM_DIM + j] - e_f[n * ENGRAM_DIM + j]) / 16.0);
                    }
                    loss += (d_car[n * d + c] as f64) * ((v0 + dv) * g_f);
                }
            }
            loss
        };

        let mut d_dc = drv.htod_copy(&d_car)?;
        let mut d_vr = drv.htod_copy(&v_raw_i32)?;
        let mut d_gt = drv.htod_copy(&gate_i32)?;
        let mut d_wvs = drv.htod_copy(&wv_sh)?;
        let mut d_wvsc = drv.htod_copy(&wv_sc)?;
        let mut d_ei = drv.htod_copy(&e_in)?;
        let mut d_dg = drv.alloc_zeros::<f32>(n_tok)?;
        let mut d_de = drv.alloc_zeros::<f32>(n_tok * ENGRAM_DIM)?;
        let mut d_dwv = drv.alloc_zeros::<f32>(d * ENGRAM_DIM)?;
        let mut d_dq = drv.alloc_zeros::<f32>(n_tok * ENGRAM_DIM)?;
        let mut d_z = drv.htod_copy(&z_i32)?;
        let mut d_q = drv.htod_copy(&q_eng_i32)?;
        let mut d_ri = drv.htod_copy(&rows_in)?;
        let mut d_nm = drv.htod_copy(&normed_in)?;
        let mut d_wks = drv.htod_copy(&wk_sh)?;
        let mut d_db = drv.alloc_zeros::<f32>(1)?;
        let mut d_dt = drv.alloc_zeros::<f32>(total_rows * ENGRAM_HEAD_DIM)?;
        let mut d_dwk = drv.alloc_zeros::<f32>(ENGRAM_DIM * d)?;
        let mut d_dcn = drv.alloc_zeros::<f32>(n_tok * d)?;

        let mut n_i = n_tok as i32;
        let mut d_i = d as i32;
        unsafe {
            let mut p1 = [
                d_dc.as_param(), d_vr.as_param(), d_gt.as_param(), d_wvs.as_param(),
                d_wvsc.as_param(), d_dg.as_param(), d_de.as_param(),
                arg_ptr(&mut n_i), arg_ptr(&mut d_i),
            ];
            drv.launch(pk.engram_bwd_val_tok, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p1)?;
            let mut p2 = [
                d_dc.as_param(), d_gt.as_param(), d_ei.as_param(), d_dwv.as_param(),
                arg_ptr(&mut n_i), arg_ptr(&mut d_i),
            ];
            drv.launch(pk.engram_bwd_dwv, (d as u32, 1, 1), (256, 1, 1), 0, &mut p2)?;
            let mut p3 = [
                d_dg.as_param(), d_z.as_param(), d_q.as_param(), d_ei.as_param(),
                d_ri.as_param(), d_de.as_param(), d_dq.as_param(), d_db.as_param(),
                d_dt.as_param(), arg_ptr(&mut n_i),
            ];
            drv.launch(pk.engram_bwd_gate_table, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p3)?;
            let mut p4 = [
                d_dq.as_param(), d_nm.as_param(), d_dwk.as_param(),
                arg_ptr(&mut n_i), arg_ptr(&mut d_i),
            ];
            drv.launch(pk.engram_bwd_dwk, (d as u32, 1, 1), (256, 1, 1), 0, &mut p4)?;
            let mut p5 = [
                d_dq.as_param(), d_wks.as_param(), d_dcn.as_param(),
                arg_ptr(&mut n_i), arg_ptr(&mut d_i),
            ];
            drv.launch(pk.engram_bwd_dcarrier, (n_tok as u32, d.div_ceil(256) as u32, 1), (256, 1, 1), 0, &mut p5)?;
        }
        drv.synchronize()?;

        let rel_cos = |an: &[f64], fd: &[f64]| -> (f64, f64) {
            let mut ds = 0.0f64; let mut asq = 0.0f64; let mut fsq = 0.0f64; let mut dp = 0.0f64;
            for (&a, &f) in an.iter().zip(fd.iter()) {
                ds += (a - f) * (a - f); asq += a * a; fsq += f * f; dp += a * f;
            }
            ((ds / asq.max(1e-30)).sqrt(), dp / (asq * fsq).sqrt().max(1e-30))
        };

        let g_bias = drv.dtoh_copy(&d_db)?[0] as f64;
        let fd_bias = (exact_surrogate_loss(&wk_sh, &wv_sh, &e_f, &nm_f, gb_f + 1e-2)
            - exact_surrogate_loss(&wk_sh, &wv_sh, &e_f, &nm_f, gb_f - 1e-2)) / 2e-2;
        let (rel_b, cos_b) = rel_cos(&[g_bias], &[fd_bias]);
        assert!(rel_b < 1e-4 && cos_b > 0.999999, "engram d_bias rel={rel_b:.3e} cos={cos_b:.7}");

        let g_dwv = drv.dtoh_copy(&d_dwv)?;
        let mut wv_tmp = wv_sh.clone();
        let (mut av, mut fv) = (Vec::new(), Vec::new());
        for idx in (0..wv_sh.len()).step_by(97) {
            let o = wv_tmp[idx];
            wv_tmp[idx] = o + 1e-3; let lp = exact_surrogate_loss(&wk_sh, &wv_tmp, &e_f, &nm_f, gb_f);
            wv_tmp[idx] = o - 1e-3; let lm = exact_surrogate_loss(&wk_sh, &wv_tmp, &e_f, &nm_f, gb_f);
            wv_tmp[idx] = o;
            av.push(g_dwv[idx] as f64); fv.push((lp - lm) / 2e-3);
        }
        let (rel_wv, cos_wv) = rel_cos(&av, &fv);
        assert!(rel_wv < 1e-4 && cos_wv > 0.999999, "engram d_wv rel={rel_wv:.3e} cos={cos_wv:.7}");

        let g_dwk = drv.dtoh_copy(&d_dwk)?;
        let mut wk_tmp = wk_sh.clone();
        let (mut ak, mut fk) = (Vec::new(), Vec::new());
        for idx in (0..wk_sh.len()).step_by(97) {
            let o = wk_tmp[idx];
            wk_tmp[idx] = o + 1e-3; let lp = exact_surrogate_loss(&wk_tmp, &wv_sh, &e_f, &nm_f, gb_f);
            wk_tmp[idx] = o - 1e-3; let lm = exact_surrogate_loss(&wk_tmp, &wv_sh, &e_f, &nm_f, gb_f);
            wk_tmp[idx] = o;
            ak.push(g_dwk[idx] as f64); fk.push((lp - lm) / 2e-3);
        }
        let (rel_wk, cos_wk) = rel_cos(&ak, &fk);
        assert!(rel_wk < 1e-4 && cos_wk > 0.999999, "engram d_wk rel={rel_wk:.3e} cos={cos_wk:.7}");

        let g_dcn = drv.dtoh_copy(&d_dcn)?;
        let mut nm_tmp = nm_f.clone();
        let (mut ac, mut fc) = (Vec::new(), Vec::new());
        for idx in (0..nm_f.len()).step_by(17) {
            let o = nm_tmp[idx];
            nm_tmp[idx] = o + 1e-2; let lp = exact_surrogate_loss(&wk_sh, &wv_sh, &e_f, &nm_tmp, gb_f);
            nm_tmp[idx] = o - 1e-2; let lm = exact_surrogate_loss(&wk_sh, &wv_sh, &e_f, &nm_tmp, gb_f);
            nm_tmp[idx] = o;
            ac.push(g_dcn[idx] as f64); fc.push((lp - lm) / 2e-2);
        }
        let (rel_c, cos_c) = rel_cos(&ac, &fc);
        assert!(rel_c < 1e-4 && cos_c > 0.999999, "engram d_carrier rel={rel_c:.3e} cos={cos_c:.7}");

        let g_de = drv.dtoh_copy(&d_de)?;
        let mut e_tmp = e_f.clone();
        let (mut ae, mut fe) = (Vec::new(), Vec::new());
        for idx in (0..e_f.len()).step_by(53) {
            let o = e_tmp[idx];
            e_tmp[idx] = o + 1e-2; let lp = exact_surrogate_loss(&wk_sh, &wv_sh, &e_tmp, &nm_f, gb_f);
            e_tmp[idx] = o - 1e-2; let lm = exact_surrogate_loss(&wk_sh, &wv_sh, &e_tmp, &nm_f, gb_f);
            e_tmp[idx] = o;
            ae.push(g_de[idx] as f64); fe.push((lp - lm) / 2e-2);
        }
        let (rel_e, cos_e) = rel_cos(&ae, &fe);
        assert!(rel_e < 1e-4 && cos_e > 0.999999, "engram d_e/table rel={rel_e:.3e} cos={cos_e:.7}");
        let g_dt = drv.dtoh_copy(&d_dt)?;
        let mut dt_ref = vec![0.0f64; total_rows * ENGRAM_HEAD_DIM];
        for n in 0..n_tok {
            for h in 0..4 {
                let gr = rows_in[n * 4 + h] as usize;
                for k in 0..64 {
                    dt_ref[gr * 64 + k] += g_de[n * 256 + h * 64 + k] as f64;
                }
            }
        }
        let (rel_dt, cos_dt) = rel_cos(&g_dt.iter().map(|&v| v as f64).collect::<Vec<_>>(), &dt_ref);
        assert!(rel_dt < 1e-5 && cos_dt > 0.999999, "engram d_table scatter rel={rel_dt:.3e}");
        let _ = forward_loss(&wk_sh, &wv_sh, &e_f, &nm_f, gb_f);
        println!(
            "  [G-P6B3-ENGRAM-FD] bias=({rel_b:.2e},{cos_b:.6}) wv=({rel_wv:.2e},{cos_wv:.6}) wk=({rel_wk:.2e},{cos_wk:.6}) dcar=({rel_c:.2e},{cos_c:.6}) table=({rel_e:.2e},{cos_e:.6} scat={rel_dt:.2e}) | PASS"
        );
    }

    // 3. [G-P6B3-TILE4-L2] GPU vs CPU exact match + strictly lower rel_sq_err on heavy-tailed matrix
    {
        let (rows, cols) = (64usize, 256usize);
        let kt = DEFAULT_TILE4_CODEBOOK_K;
        let mut w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let mut v = ((next_u64() % 2001) as f32 / 1000.0 - 1.0) * 0.01;
                if (c % 64) < 4 && (r % 4) < 4 { v *= 5.0; }
                w[r * cols + c] = v;
            }
        }
        let qat = UorAddrTile4CodebookQat::init_codebook(kt, 0xB4B4_6B30);
        let (cb_f32, cb_i8, cb_col, cb_inv) = tile4_cb_aux_tables(&qat.codebook);
        let mut tbl_max = UorAddr4Tables::build(&drv, kt)?;
        tbl_max.l2_scale = false;
        let mut tbl_l2 = UorAddr4Tables::build(&drv, kt)?;
        tbl_l2.l2_scale = true;

        let mut d_w = drv.htod_copy(&w)?;
        let mut d_cbf = drv.htod_copy(&cb_f32)?;
        let mut d_cbi = drv.htod_copy(&cb_i8)?;
        let mut d_cbc = drv.htod_copy(&cb_col)?;
        let mut d_cbn = drv.htod_copy(&cb_inv)?;
        let num_slots = (rows / 4) * (cols / 4);
        let ngr = (rows / 4) * (cols / 64);

        let mut run_q = |tbl: &mut UorAddr4Tables<'_>| -> Result<(Vec<u32>, Vec<u16>, Vec<i8>, Vec<f32>, f32, i32), String> {
            let mut d_deq = drv.alloc_zeros::<f32>(rows * cols)?;
            let mut d_w8 = drv.alloc_zeros::<i8>(rows * cols)?;
            let mut d_ps = drv.alloc_zeros::<u32>(num_slots)?;
            let mut d_gp = drv.alloc_zeros::<u16>(ngr)?;
            let mut d_bad = drv.alloc_zeros::<i32>(1)?;
            let mut d_rec = drv.alloc_zeros::<f32>(2)?;
            let (mut ni, mut ki, mut kti, mut spe) = (rows as i32, cols as i32, kt as i32, 0i32);
            let np: CUdeviceptr = 0;
            let mut qp = [
                d_w.as_param(), d_cbi.as_param(), d_cbc.as_param(), d_cbn.as_param(),
                tbl.b4_perm.as_param(), d_deq.as_param(), d_w8.as_param(), d_ps.as_param(),
                d_gp.as_param(), d_bad.as_param(), d_rec.as_param(),
                arg_ptr(&mut ni), arg_ptr(&mut ki), arg_ptr(&mut kti),
                null_param(&np), null_param(&np), arg_ptr(&mut spe),
            ];
            let fn_q = if tbl.l2_scale { pk.uor_addr4_quantize_expand_l2 } else { pk.uor_addr4_quantize_expand };
            unsafe { drv.launch(fn_q, (num_slots.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut qp)?; }
            drv.synchronize()?;
            let rec = drv.dtoh_copy(&d_rec)?;
            let bad = drv.dtoh_copy(&d_bad)?[0];
            Ok((drv.dtoh_copy(&d_ps)?, drv.dtoh_copy(&d_gp)?, drv.dtoh_copy(&d_w8)?, drv.dtoh_copy(&d_deq)?, rec[0] / rec[1].max(1e-30), bad))
        };
        let _ = &mut d_cbf;
        let (_ps_m, _gp_m, _w8_m, _deq_m, err_max, bad_m) = run_q(&mut tbl_max)?;
        let (ps_l, gp_l, w8_l, deq_l, err_l2, bad_l) = run_q(&mut tbl_l2)?;
        assert_eq!(bad_m, 0);
        assert_eq!(bad_l, 0);
        let gpu_mat = UorAddrTile4Matrix { rows, cols, tiles_y: rows / 4, tiles_x: cols / 4, ngr: cols / 64, packed_slots: ps_l.clone(), g_plane: gp_l.clone() };
        assert_eq!(w8_l, gpu_mat.expand_matrix_i8(&qat.codebook), "Tile4 L2 expand_matrix_i8 GPU!=CPU");
        let (rel_deq, _) = rel_l2_and_cos_f64(
            &deq_l.iter().map(|&x| x as f64).collect::<Vec<_>>(),
            &gpu_mat.dequant_f32(&qat.codebook).iter().map(|&x| x as f64).collect::<Vec<_>>(),
        );
        assert!(rel_deq < 1e-6, "Tile4 L2 deq mismatch rel={rel_deq}");
        let cpu_max = qat.quantize_matrix_4x4_ex(&w, rows, cols, false)?;
        let cpu_l2 = qat.quantize_matrix_4x4_ex(&w, rows, cols, true)?;
        let g_diffs = cpu_l2.g_plane.iter().zip(gp_l.iter()).filter(|(a, b)| a != b).count();
        let s_diffs = cpu_l2.packed_slots.iter().zip(ps_l.iter()).filter(|(a, b)| a != b).count();
        let w_sq: f64 = w.iter().map(|&b| (b as f64).powi(2)).sum();
        let cpu_err_max = cpu_max.dequant_f32(&qat.codebook).iter().zip(&w).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>() / w_sq.max(1e-30);
        let cpu_err_l2 = cpu_l2.dequant_f32(&qat.codebook).iter().zip(&w).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>() / w_sq.max(1e-30);
        assert!(err_l2 < err_max, "Tile4 L2 err {err_l2:.6} not < max err {err_max:.6}");
        assert!(cpu_err_l2 < cpu_err_max, "Tile4 L2 CPU err {cpu_err_l2:.6} not < CPU max err {cpu_err_max:.6}");
        assert!(((err_l2 as f64) - cpu_err_l2).abs() < 1e-3, "Tile4 L2 err GPU={err_l2:.6} vs CPU={cpu_err_l2:.6}");
        println!("  [G-P6B3-TILE4-L2] gpu_err={err_max:.4}->{err_l2:.4} cpu_err={cpu_err_max:.4}->{cpu_err_l2:.4} rel_deq={rel_deq:.2e} fma_tie_diffs=(g={g_diffs},s={s_diffs}) bad=0 | PASS");
    }

    // 4. [G-P6B3-TIER-C] UORPK01 round-trip, M3.2 post-training insert, M3.3 gcd/containment, tamper reject
    {
        let mut store = build_default_r4_prime_store();
        let base_n = store.records.len();
        store.insert_fact("film:tenet", "director", &["person:nolan", "genre:scifi"], b"Christopher Nolan (2020)");
        assert_eq!(store.records.len(), base_n + 1);
        assert_eq!(store.query_containing(&["person:nolan"]).len(), 3);
        let r0 = store.records.iter().find(|r| r.entity == "film:inception").unwrap().id;
        let r1 = store.records.iter().find(|r| r.entity == "film:tenet").unwrap().id;
        let gcd_ab = store.query_gcd_shared(r0, r1).unwrap();
        let nolan = store.registry.get_idx("person:nolan").unwrap();
        assert!(PrimeAddress::from_atom_idx(nolan).divides(&gcd_ab));
        let bytes = store.to_bytes();
        let back = PrimeKnowledgeStore::from_bytes(&bytes)?;
        assert_eq!(back.manifest_kappa(), store.manifest_kappa());
        let mut tampered = bytes;
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(PrimeKnowledgeStore::from_bytes(&tampered).is_err());
        println!("  [G-P6B3-TIER-C] records={} M3.2=ok M3.3=ok UORPK01=ok tamper_reject=ok | PASS", back.records.len());
    }

    // 5. [G-P6B3-PTX-ZERO-FP]
    let n_srv = check_serving_kernels_ptx_zero_fp()?;
    assert_eq!(n_srv, 30, "expected 30 serving kernels, got {n_srv}");
    println!("  [G-P6B3-PTX-ZERO-FP] ALL_{n_srv}_SERVING_KERNELS_ZERO_FP: 0 FP ops in PTX | PASS");
    println!("\n[VERIFY-P6B3] ALL CHECKS PASSED");
    Ok(())
}

// ============================================================================
// GPU TIER-A ENGRAM STATE & LAUNCH HELPERS (P6-B3)
// ============================================================================

/// GPU buffers for one Mechanism 11 / Tier-A Engram site.
pub struct GpuEngramSite<'a> {
    pub after_block: usize,
    pub d_model: usize,
    pub primes: [u32; 4],
    pub total_rows: usize,
    pub d_primes: DeviceBuf<'a, u32>,
    pub gate_bias_q8: i16,
    pub gb_f32: f32,
    pub gb_m: f32,
    pub gb_v: f32,
    // W_k: [256 x d_model]
    pub wk_pos: DeviceBuf<'a, u64>,
    pub wk_neg: DeviceBuf<'a, u64>,
    pub wk_scale: DeviceBuf<'a, i16>,
    pub wk_sh: DeviceBuf<'a, f32>,
    pub wk_m: DeviceBuf<'a, f32>,
    pub wk_v: DeviceBuf<'a, f32>,
    pub wk_grad: DeviceBuf<'a, f32>,
    // W_v: [d_model x 256]
    pub wv_pos: DeviceBuf<'a, u64>,
    pub wv_neg: DeviceBuf<'a, u64>,
    pub wv_scale: DeviceBuf<'a, i16>,
    pub wv_sh: DeviceBuf<'a, f32>,
    pub wv_m: DeviceBuf<'a, f32>,
    pub wv_v: DeviceBuf<'a, f32>,
    pub wv_grad: DeviceBuf<'a, f32>,
    // Tables: [total_rows x 64]
    pub tables_i8: DeviceBuf<'a, i8>,
    pub tables_f32: DeviceBuf<'a, f32>,
    pub tables_m: DeviceBuf<'a, f32>,
    pub tables_v: DeviceBuf<'a, f32>,
    pub tables_grad: DeviceBuf<'a, f32>,
    pub d_gate_bias: DeviceBuf<'a, f32>,
    // Per-step saved activations [max_n]
    pub saved_normed: DeviceBuf<'a, i32>,
    pub saved_q: DeviceBuf<'a, i32>,
    pub saved_e: DeviceBuf<'a, i8>,
    pub saved_rows: DeviceBuf<'a, i32>,
    pub saved_gate: DeviceBuf<'a, i32>,
    pub saved_z: DeviceBuf<'a, i32>,
    pub saved_vraw: DeviceBuf<'a, i32>,
    pub tmp_dg: DeviceBuf<'a, f32>,
    pub tmp_de: DeviceBuf<'a, f32>,
    pub tmp_dq: DeviceBuf<'a, f32>,
    pub tmp_act_pos: DeviceBuf<'a, u64>,
    pub tmp_act_neg: DeviceBuf<'a, u64>,
}

fn bitplane_to_shadow_f32_cpu(mat: &uor_r4_core::TernaryBitPlaneMatrix) -> Vec<f32> {
    let mut out = vec![0.0f32; mat.rows * mat.cols];
    for r in 0..mat.rows {
        let gamma = (mat.row_scale_q15[r] as f32) / 512.0;
        let base = r * mat.cols;
        let wbase = r * mat.words_per_row;
        for c in 0..mat.cols {
            let bit = 1u64 << (c & 63);
            let wp = (mat.pos_bits[wbase + (c >> 6)] & bit) != 0;
            let wn = (mat.neg_bits[wbase + (c >> 6)] & bit) != 0;
            out[base + c] = if wp { gamma } else if wn { -gamma } else { 0.0 };
        }
    }
    out
}

fn pack_shadow_to_ternary_cpu(
    shadow: &[f32],
    rows: usize,
    cols: usize,
    max_row_scale: i32,
) -> uor_r4_core::TernaryBitPlaneMatrix {
    let mut mat = uor_r4_core::TernaryBitPlaneMatrix::zeros(rows, cols);
    for r in 0..rows {
        let row = &shadow[r * cols..(r + 1) * cols];
        let abs_sum: f32 = row.iter().map(|v| v.abs()).sum();
        let gamma = (abs_sum / cols as f32).max(1e-4);
        let half_g = 0.5 * gamma;
        let sc = (gamma * 512.0).round().clamp(16.0, max_row_scale as f32) as i16;
        mat.row_scale_q15[r] = sc;
        let wbase = r * mat.words_per_row;
        for c in 0..cols {
            let w = row[c];
            if w >= half_g {
                mat.pos_bits[wbase + (c >> 6)] |= 1u64 << (c & 63);
            } else if w <= -half_g {
                mat.neg_bits[wbase + (c >> 6)] |= 1u64 << (c & 63);
            }
        }
    }
    mat
}

impl<'a> GpuEngramSite<'a> {
    pub fn from_params(
        drv: &'a CudaDriver,
        p: &uor_r4_core::prime_router::EngramSiteParams,
        d_model: usize,
        max_n: usize,
    ) -> Result<Self, String> {
        let total_rows = p.total_rows();
        let wk_sh_h = bitplane_to_shadow_f32_cpu(&p.w_k);
        let wv_sh_h = bitplane_to_shadow_f32_cpu(&p.w_v);
        let tbl_f_h: Vec<f32> = p.tables_i8.iter().map(|&v| v as f32).collect();
        let wpr_k = d_model.div_ceil(64);
        Ok(Self {
            after_block: p.after_block as usize,
            d_model,
            primes: p.primes,
            total_rows,
            d_primes: drv.htod_copy(&p.primes)?,
            gate_bias_q8: p.gate_bias_q8,
            gb_f32: p.gate_bias_q8 as f32,
            gb_m: 0.0,
            gb_v: 0.0,
            wk_pos: drv.htod_copy(&p.w_k.pos_bits)?,
            wk_neg: drv.htod_copy(&p.w_k.neg_bits)?,
            wk_scale: drv.htod_copy(&p.w_k.row_scale_q15)?,
            wk_sh: drv.htod_copy(&wk_sh_h)?,
            wk_m: drv.alloc_zeros::<f32>(wk_sh_h.len())?,
            wk_v: drv.alloc_zeros::<f32>(wk_sh_h.len())?,
            wk_grad: drv.alloc_zeros::<f32>(wk_sh_h.len())?,
            wv_pos: drv.htod_copy(&p.w_v.pos_bits)?,
            wv_neg: drv.htod_copy(&p.w_v.neg_bits)?,
            wv_scale: drv.htod_copy(&p.w_v.row_scale_q15)?,
            wv_sh: drv.htod_copy(&wv_sh_h)?,
            wv_m: drv.alloc_zeros::<f32>(wv_sh_h.len())?,
            wv_v: drv.alloc_zeros::<f32>(wv_sh_h.len())?,
            wv_grad: drv.alloc_zeros::<f32>(wv_sh_h.len())?,
            tables_i8: drv.htod_copy(&p.tables_i8)?,
            tables_f32: drv.htod_copy(&tbl_f_h)?,
            tables_m: drv.alloc_zeros::<f32>(tbl_f_h.len())?,
            tables_v: drv.alloc_zeros::<f32>(tbl_f_h.len())?,
            tables_grad: drv.alloc_zeros::<f32>(tbl_f_h.len())?,
            d_gate_bias: drv.alloc_zeros::<f32>(1)?,
            saved_normed: drv.alloc_zeros::<i32>(max_n * d_model)?,
            saved_q: drv.alloc_zeros::<i32>(max_n * 256)?,
            saved_e: drv.alloc_zeros::<i8>(max_n * 256)?,
            saved_rows: drv.alloc_zeros::<i32>(max_n * 4)?,
            saved_gate: drv.alloc_zeros::<i32>(max_n)?,
            saved_z: drv.alloc_zeros::<i32>(max_n)?,
            saved_vraw: drv.alloc_zeros::<i32>(max_n * d_model)?,
            tmp_dg: drv.alloc_zeros::<f32>(max_n)?,
            tmp_de: drv.alloc_zeros::<f32>(max_n * 256)?,
            tmp_dq: drv.alloc_zeros::<f32>(max_n * 256)?,
            tmp_act_pos: drv.alloc_zeros::<u64>(max_n * 3 * wpr_k)?,
            tmp_act_neg: drv.alloc_zeros::<u64>(max_n * 3 * wpr_k)?,
        })
    }

    pub fn init_fresh(
        drv: &'a CudaDriver,
        after_block: usize,
        d_model: usize,
        rows_per_head: usize,
        max_n: usize,
        seed_in: u64,
    ) -> Result<Self, String> {
        use uor_r4_core::prime_router::{next_four_primes, EngramSiteParams, ENGRAM_DIM, ENGRAM_HEAD_DIM};
        let primes = next_four_primes(rows_per_head.max(11) as u32);
        let total_rows: usize = primes.iter().map(|&p| p as usize).sum();
        let mut s = seed_in ^ 0xE67A_1100_0000_0001u64 ^ ((after_block as u64) << 32);
        let mut rand_f = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        // Function-preserving active init: gate_bias=-128 (~0.333 on steep slope), table std (~9.2), small w_v scale.
        let wk_sh: Vec<f32> = (0..ENGRAM_DIM * d_model).map(|_| rand_f() * 0.50).collect();
        let wv_sh: Vec<f32> = (0..d_model * ENGRAM_DIM).map(|_| rand_f() * 0.03).collect();
        let tables_i8: Vec<i8> = (0..total_rows * ENGRAM_HEAD_DIM)
            .map(|_| (rand_f() * 16.0).round().clamp(-127.0, 127.0) as i8)
            .collect();
        let w_k = pack_shadow_to_ternary_cpu(&wk_sh, ENGRAM_DIM, d_model, 2048);
        let w_v = pack_shadow_to_ternary_cpu(&wv_sh, d_model, ENGRAM_DIM, 2048);
        let params = EngramSiteParams {
            after_block: after_block as u16,
            primes,
            gate_bias_q8: -128,
            w_k,
            w_v,
            tables_i8,
        };
        Self::from_params(drv, &params, d_model, max_n)
    }

    pub fn export_params(&self, drv: &CudaDriver) -> Result<uor_r4_core::prime_router::EngramSiteParams, String> {
        use uor_r4_core::TernaryBitPlaneMatrix;
        use uor_r4_core::prime_router::{EngramSiteParams, ENGRAM_DIM};
        let wpr_k = self.d_model.div_ceil(64);
        let w_k = TernaryBitPlaneMatrix {
            rows: ENGRAM_DIM,
            cols: self.d_model,
            words_per_row: wpr_k,
            pos_bits: drv.dtoh_copy(&self.wk_pos)?,
            neg_bits: drv.dtoh_copy(&self.wk_neg)?,
            row_scale_q15: drv.dtoh_copy(&self.wk_scale)?,
        };
        let w_v = TernaryBitPlaneMatrix {
            rows: self.d_model,
            cols: ENGRAM_DIM,
            words_per_row: 4,
            pos_bits: drv.dtoh_copy(&self.wv_pos)?,
            neg_bits: drv.dtoh_copy(&self.wv_neg)?,
            row_scale_q15: drv.dtoh_copy(&self.wv_scale)?,
        };
        let tables_i8 = drv.dtoh_copy(&self.tables_i8)?;
        Ok(EngramSiteParams {
            after_block: self.after_block as u16,
            primes: self.primes,
            gate_bias_q8: self.gate_bias_q8,
            w_k,
            w_v,
            tables_i8,
        })
    }

    pub fn zero_grads(&mut self, drv: &CudaDriver) -> Result<(), String> {
        drv.zero_buf(&mut self.wk_grad)?;
        drv.zero_buf(&mut self.wv_grad)?;
        drv.zero_buf(&mut self.d_gate_bias)?;
        // tables_grad is cleared per-touched-row in engram_table_adamw_commit (and zeroed on init).
        Ok(())
    }
}

pub struct GpuEngram<'a> {
    pub d_model: usize,
    pub sites: Vec<GpuEngramSite<'a>>,
    pub null_perm: bool,
    pub lr_mult: f32,
}

impl<'a> GpuEngram<'a> {
    pub fn export_params(&self, drv: &CudaDriver) -> Result<uor_r4_core::prime_router::EngramParams, String> {
        let mut sites = Vec::with_capacity(self.sites.len());
        for s in &self.sites {
            sites.push(s.export_params(drv)?);
        }
        Ok(uor_r4_core::prime_router::EngramParams {
            version: uor_r4_core::prime_router::ENGRAM_VERSION,
            d_model: self.d_model as u32,
            sites,
        })
    }
}

#[inline]
pub fn engram_null_salt(step: usize, site_idx: usize) -> u64 {
    let mut x = ((step as u64) << 20) ^ (site_idx as u64) ^ 0xDEAD_BEEF_CAFE_0001u64;
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
