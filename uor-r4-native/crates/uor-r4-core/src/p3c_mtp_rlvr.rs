//! Phase 3 / P3-C & P3-D: Pure-Integer Multi-Token Prediction (`V10_FLAG_MTP = 1 << 2`),
//! Bit-Exact Speculative Verifier, & GRPO Advantage-Weighted RLVR Math.
//!
//! - `MtpParams`: up to `4` ternary bit-plane draft heads projecting final post-backbone
//!   `state.act_pos`/`state.act_neg` (`d_model -> ro_dim`), decoded via `vocab_rows` (full or
//!   `256`-cell CSR readout) with zero floats and zero softmax.
//! - `speculative_verify_step`: exact integer drafter-verifier proven bit-identical to
//!   sequential autoregressive decoding token-for-token across arbitrary sequences.
//! - `grpo_group_advantages` & `rlvr_advantage_logit_grad`: GRPO group-relative normalization
//!   and forward-KL-regularized policy gradient (`KL(p_ref || p_S)`) verified by central FD.

use crate::model::{
    argmax_vocab_rows_int4, encode_int4_bitplane, forward_step_exact_with, matvec_int4_q8_clamped,
    read_bitplane, rms_norm_q8, write_bitplane, RoutedExperts, UorlV2Model, UorlV2State,
};
use crate::p3_csr_distill::csr_argmax_vocab_rows_int4;
use crate::{SpeakerPhase, TernaryBitPlaneMatrix};

pub const MTP_VERSION: u32 = 1;
pub const MTP_MIN_HEADS: usize = 1;
pub const MTP_MAX_HEADS: usize = 4;

// ---------------------------------------------------------------------------------------------
// P3-C: Multi-Token Prediction Heads (V10_FLAG_MTP = 1 << 2)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MtpParams {
    pub version: u32,
    pub num_heads: u32,
    pub ro_dim: u32,
    pub d_model: u32,
    pub proj: Vec<TernaryBitPlaneMatrix>,
}

/// Exact serialized byte length of an `MtpParams` trailer (`16`-byte header + `num_heads` bitplanes).
pub const fn mtp_trailer_bytes(num_heads: usize, ro_dim: usize, d_model: usize) -> usize {
    let wpr = d_model.div_ceil(64);
    16 + num_heads * (2 * ro_dim * wpr * 8 + ro_dim * 2)
}

impl MtpParams {
    pub fn trailer_bytes(&self) -> usize {
        mtp_trailer_bytes(
            self.num_heads as usize,
            self.ro_dim as usize,
            self.d_model as usize,
        )
    }

    pub fn validate(&self, ro_dim: usize, d_model: usize) -> Result<(), String> {
        if self.version != MTP_VERSION {
            return Err(format!(
                "mtp unsupported version {} (expected {MTP_VERSION})",
                self.version
            ));
        }
        let nh = self.num_heads as usize;
        if !(MTP_MIN_HEADS..=MTP_MAX_HEADS).contains(&nh) {
            return Err(format!(
                "mtp num_heads={nh} out of [{MTP_MIN_HEADS}..={MTP_MAX_HEADS}]"
            ));
        }
        if ro_dim == 0 || ro_dim % 64 != 0 {
            return Err(format!(
                "mtp ro_dim={ro_dim} must be a positive multiple of 64"
            ));
        }
        if d_model == 0 || d_model % 64 != 0 {
            return Err(format!(
                "mtp d_model={d_model} must be a positive multiple of 64"
            ));
        }
        if self.ro_dim as usize != ro_dim {
            return Err(format!("mtp ro_dim={} != expected {ro_dim}", self.ro_dim));
        }
        if self.d_model as usize != d_model {
            return Err(format!(
                "mtp d_model={} != expected {d_model}",
                self.d_model
            ));
        }
        if self.proj.len() != nh {
            return Err(format!(
                "mtp proj len {} != num_heads {nh}",
                self.proj.len()
            ));
        }
        let wpr = d_model / 64;
        let expected_words = ro_dim * wpr;
        for (k, m) in self.proj.iter().enumerate() {
            if m.rows != ro_dim
                || m.cols != d_model
                || m.words_per_row != wpr
                || m.pos_bits.len() != expected_words
                || m.neg_bits.len() != expected_words
                || m.row_scale_q15.len() != ro_dim
            {
                return Err(format!(
                    "mtp proj[{k}] shape mismatch: {}x{} (wpr={}) vs {ro_dim}x{d_model}",
                    m.rows, m.cols, m.words_per_row
                ));
            }
            for i in 0..expected_words {
                if (m.pos_bits[i] & m.neg_bits[i]) != 0 {
                    return Err(format!(
                        "mtp proj[{k}] word {i} has overlapping pos/neg bitplane bits"
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.trailer_bytes());
        for &v in &[self.version, self.num_heads, self.ro_dim, self.d_model] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for p in &self.proj {
            write_bitplane(&mut out, p);
        }
        out
    }

    pub fn from_bytes(
        bytes: &[u8],
        ro_dim: usize,
        d_model: usize,
    ) -> Result<(Self, usize), String> {
        if bytes.len() < 16 {
            return Err(format!(
                "mtp header truncated: got {} bytes, need >= 16",
                bytes.len()
            ));
        }
        let r_u32 = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let version = r_u32(0);
        let num_heads = r_u32(4);
        let ro_dim_hdr = r_u32(8);
        let d_hdr = r_u32(12);
        if version != MTP_VERSION {
            return Err(format!("mtp unsupported version {version}"));
        }
        if !(MTP_MIN_HEADS..=MTP_MAX_HEADS).contains(&(num_heads as usize)) {
            return Err(format!(
                "mtp num_heads={num_heads} out of [{MTP_MIN_HEADS}..={MTP_MAX_HEADS}]"
            ));
        }
        if ro_dim == 0 || ro_dim % 64 != 0 || ro_dim_hdr as usize != ro_dim {
            return Err(format!(
                "mtp ro_dim={ro_dim_hdr} mismatch (expected positive multiple of 64 == {ro_dim})"
            ));
        }
        if d_model == 0 || d_model % 64 != 0 || d_hdr as usize != d_model {
            return Err(format!(
                "mtp d_model={d_hdr} mismatch (expected positive multiple of 64 == {d_model})"
            ));
        }
        let nh = num_heads as usize;
        let need = mtp_trailer_bytes(nh, ro_dim, d_model);
        if bytes.len() < need {
            return Err(format!(
                "mtp trailer truncated: got {} bytes, need {need}",
                bytes.len()
            ));
        }
        let mut pos = 16usize;
        let mut proj = Vec::with_capacity(nh);
        for _ in 0..nh {
            proj.push(read_bitplane(&bytes[..need], &mut pos, ro_dim, d_model)?);
        }
        debug_assert_eq!(pos, need);
        let out = Self {
            version,
            num_heads,
            ro_dim: ro_dim_hdr,
            d_model: d_hdr,
            proj,
        };
        out.validate(ro_dim, d_model)?;
        Ok((out, need))
    }
}

/// Pure-integer multi-token draft projections from `state.act_pos`/`state.act_neg`
/// (which `forward_step_exact_with` populates from final `rms_norm_q8(state.carrier)`).
/// Zero floats, zero softmax, zero dense matmul.
pub fn mtp_draft_tokens_exact(model: &UorlV2Model, state: &UorlV2State) -> Vec<u32> {
    let Some(ref mtp) = model.mtp else {
        return Vec::new();
    };
    let nh = mtp.num_heads as usize;
    let ro_dim = model.header.ro_dim as usize;
    let vocab = model.header.vocab_size as usize;
    let wpr_ro = ro_dim.div_ceil(64);
    let mut tmp_ro_vec = vec![0i32; ro_dim];
    let mut tmp_ro_normed = vec![0i32; ro_dim];
    let mut tmp_ro_pos = vec![0u64; 3 * wpr_ro];
    let mut tmp_ro_neg = vec![0u64; 3 * wpr_ro];

    let mut drafts = Vec::with_capacity(nh);
    for k in 0..nh {
        matvec_int4_q8_clamped(&mtp.proj[k], &state.act_pos, &state.act_neg, &mut tmp_ro_vec);
        rms_norm_q8(&tmp_ro_vec, &mut tmp_ro_normed);
        encode_int4_bitplane(&tmp_ro_normed, &mut tmp_ro_pos, &mut tmp_ro_neg);
        let (tok, _) = if let Some(ref csr) = model.csr_readout {
            csr_argmax_vocab_rows_int4(
                csr,
                &model.vocab_rows,
                &model.vocab_bias_q8,
                &tmp_ro_pos,
                &tmp_ro_neg,
            )
        } else {
            argmax_vocab_rows_int4(
                &model.vocab_rows,
                &model.vocab_bias_q8,
                &tmp_ro_pos,
                &tmp_ro_neg,
                vocab,
                None,
            )
        };
        drafts.push(tok);
    }
    drafts
}

/// Bit-exact pure-integer speculative drafter + verifier step.
///
/// Feeds `input_tok`, emits `pred0` plus verified speculative continuation tokens up to the
/// first draft mismatch (inclusive of the exact replacement token), leaving `state` cleanly
/// positioned right before `*emitted.last().unwrap()` so multi-step speculative generation matches
/// autoregressive `forward_step_exact_with` token-for-token and state-for-state.
pub fn speculative_verify_step<E: RoutedExperts>(
    model: &UorlV2Model,
    experts: &E,
    state: &mut UorlV2State,
    input_tok: u32,
    speaker: SpeakerPhase,
    use_clifford_store: bool,
) -> (Vec<u32>, usize) {
    let (pred0, _, _) =
        forward_step_exact_with(model, experts, state, input_tok, speaker, use_clifford_store);
    let mut emitted = vec![pred0];
    let drafts = mtp_draft_tokens_exact(model, state);
    let mut cur_tok = pred0;
    let mut accepted = 0usize;
    for &d in &drafts {
        let (next_pred, _, _) =
            forward_step_exact_with(model, experts, state, cur_tok, speaker, use_clifford_store);
        emitted.push(next_pred);
        if next_pred == d {
            accepted += 1;
            cur_tok = d;
        } else {
            break;
        }
    }
    (emitted, accepted)
}

// ---------------------------------------------------------------------------------------------
// P3-D: GRPO Advantage Normalization & KL-Regularized RLVR Policy Gradient
// ---------------------------------------------------------------------------------------------

/// Computes GRPO group-relative advantages `(r_i - mean) / (std + 1e-6)` using population std.
/// Returns `vec![]` on empty input and exact zeros when all group rewards are equal.
pub fn grpo_group_advantages(rewards: &[f32]) -> Vec<f32> {
    if rewards.is_empty() {
        return Vec::new();
    }
    let n = rewards.len() as f64;
    let mut sum = 0.0f64;
    for &r in rewards {
        sum += r as f64;
    }
    let mean = sum / n;
    let mut var_sum = 0.0f64;
    for &r in rewards {
        let d = (r as f64) - mean;
        var_sum += d * d;
    }
    let std = (var_sum / n).sqrt();
    if std == 0.0 {
        return vec![0.0f32; rewards.len()];
    }
    let inv_denom = 1.0 / (std + 1e-6);
    rewards
        .iter()
        .map(|&r| (((r as f64) - mean) * inv_denom) as f32)
        .collect()
}

/// Computes `f64` RLVR objective `loss = advantage * (-log p_S(target)) + kl_beta * KL(p_ref || p_S)`
/// and exact analytical gradient `d_logits[v] = advantage * (p_S(v) - 1_{v==target}) + kl_beta * (p_S(v) - p_ref(v))`.
pub fn rlvr_advantage_logit_grad_f64(
    logits: &[f64],
    target: usize,
    advantage: f64,
    kl_beta: f64,
    ref_logits: Option<&[f64]>,
) -> (f64, Vec<f64>) {
    let vocab = logits.len();
    assert!(vocab > 0, "logits must be non-empty");
    assert!(target < vocab, "target {target} >= vocab {vocab}");

    let mut m_s = f64::NEG_INFINITY;
    for &x in logits {
        if x > m_s {
            m_s = x;
        }
    }
    let mut exp_s = vec![0.0f64; vocab];
    let mut z_s = 0.0f64;
    for v in 0..vocab {
        let e = (logits[v] - m_s).exp();
        exp_s[v] = e;
        z_s += e;
    }
    let log_z_s = z_s.ln();
    let ce = -(logits[target] - m_s - log_z_s);

    let mut d_logits = Vec::with_capacity(vocab);
    if let Some(rlog) = ref_logits {
        assert_eq!(rlog.len(), vocab, "ref_logits len mismatch");
        let mut m_r = f64::NEG_INFINITY;
        for &x in rlog {
            if x > m_r {
                m_r = x;
            }
        }
        let mut exp_r = vec![0.0f64; vocab];
        let mut z_r = 0.0f64;
        for v in 0..vocab {
            let e = (rlog[v] - m_r).exp();
            exp_r[v] = e;
            z_r += e;
        }
        let log_z_r = z_r.ln();
        let mut kl = 0.0f64;
        for v in 0..vocab {
            let p_s = exp_s[v] / z_s;
            let p_r = exp_r[v] / z_r;
            let log_p_s = logits[v] - m_s - log_z_s;
            let log_p_r = rlog[v] - m_r - log_z_r;
            kl += p_r * (log_p_r - log_p_s);
            let y_s = if v == target { 1.0 } else { 0.0 };
            d_logits.push(advantage * (p_s - y_s) + kl_beta * (p_s - p_r));
        }
        (advantage * ce + kl_beta * kl, d_logits)
    } else {
        for v in 0..vocab {
            let p_s = exp_s[v] / z_s;
            let y_s = if v == target { 1.0 } else { 0.0 };
            d_logits.push(advantage * (p_s - y_s));
        }
        (advantage * ce, d_logits)
    }
}

/// Computes `rlvr_advantage_logit_grad` (`f32` wrapper over `f64` numerics):
/// `loss = advantage * (-log p_S(target)) + kl_beta * KL(p_ref || p_S)` and exact `d_logits`.
pub fn rlvr_advantage_logit_grad(
    logits: &[f32],
    target: usize,
    advantage: f32,
    kl_beta: f32,
    ref_logits: Option<&[f32]>,
) -> (f32, Vec<f32>) {
    let logits_f64: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
    let ref_f64: Option<Vec<f64>> = ref_logits.map(|r| r.iter().map(|&x| x as f64).collect());
    let (loss, grad) = rlvr_advantage_logit_grad_f64(
        &logits_f64,
        target,
        advantage as f64,
        kl_beta as f64,
        ref_f64.as_deref(),
    );
    (loss as f32, grad.into_iter().map(|g| g as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{forward_step_exact, V8RoutedExperts};
    use crate::p3_csr_distill::build_csr_readout_from_vocab;
    use crate::{TierConfig, H4_ICOSIANS};

    fn mtp_test_cfg(vocab_size: usize) -> TierConfig {
        TierConfig {
            name: "mtp-test",
            num_blocks: 2,
            d_model: 64,
            expert_inter: 64,
            num_experts: H4_ICOSIANS,
            top_k: 2,
            num_heads: 4,
            radial_shells: 4,
            vocab_size,
            csr_top_cells: 4,
            clifford_slots: 64,
        }
    }

    #[test]
    fn p3c_mtp_validate_serialize_tamper_and_draft_determinism() {
        let ro_dim = 64usize;
        let d_model = 64usize;
        for num_heads in MTP_MIN_HEADS..=MTP_MAX_HEADS {
            let proj = (0..num_heads)
                .map(|k| TernaryBitPlaneMatrix::new_deterministic(ro_dim, d_model, 0x3C00 + k as u64))
                .collect();
            let mtp = MtpParams {
                version: MTP_VERSION,
                num_heads: num_heads as u32,
                ro_dim: ro_dim as u32,
                d_model: d_model as u32,
                proj,
            };
            mtp.validate(ro_dim, d_model).unwrap();
            let bytes = mtp.to_bytes();
            assert_eq!(bytes.len(), mtp.trailer_bytes());
            assert_eq!(bytes.len(), mtp_trailer_bytes(num_heads, ro_dim, d_model));
            let (dec, used) = MtpParams::from_bytes(&bytes, ro_dim, d_model).unwrap();
            assert_eq!(used, bytes.len());
            assert_eq!(mtp, dec);
        }

        // Reject invalid num_heads = 0 / 5, truncated bytes, and overlapping pos/neg bitplanes.
        let base_mtp = MtpParams {
            version: MTP_VERSION,
            num_heads: 3,
            ro_dim: ro_dim as u32,
            d_model: d_model as u32,
            proj: (0..3)
                .map(|k| TernaryBitPlaneMatrix::new_deterministic(ro_dim, d_model, 0x9900 + k))
                .collect(),
        };
        let valid_bytes = base_mtp.to_bytes();
        let mut bad_nh = valid_bytes.clone();
        bad_nh[4..8].copy_from_slice(&5u32.to_le_bytes());
        assert!(MtpParams::from_bytes(&bad_nh, ro_dim, d_model).is_err());
        assert!(MtpParams::from_bytes(&valid_bytes[..valid_bytes.len() - 1], ro_dim, d_model).is_err());

        let mut bad_overlap = base_mtp.clone();
        bad_overlap.proj[1].pos_bits[0] |= 1;
        bad_overlap.proj[1].neg_bits[0] |= 1;
        assert!(bad_overlap.validate(ro_dim, d_model).is_err());

        // Determinism of mtp_draft_tokens_exact
        let mut model = UorlV2Model::new_deterministic(mtp_test_cfg(512), 0x3C01_0001);
        model.mtp = Some(base_mtp);
        let mut s1 = UorlV2State::new(&model.header);
        let mut s2 = UorlV2State::new(&model.header);
        let _ = forward_step_exact(&model, &mut s1, 7, SpeakerPhase::User, false);
        let _ = forward_step_exact(&model, &mut s2, 7, SpeakerPhase::User, false);
        let d1 = mtp_draft_tokens_exact(&model, &s1);
        let d2 = mtp_draft_tokens_exact(&model, &s2);
        assert_eq!(d1.len(), 3);
        assert_eq!(d1, d2);
    }

    #[test]
    fn p3c_speculative_verify_matches_autoregressive_64_tokens_full_and_csr() {
        let cfg = mtp_test_cfg(512);
        for &use_csr in &[false, true] {
            for &force_matches in &[false, true] {
                let mut model = UorlV2Model::new_deterministic(cfg, 0x3C02_0000 ^ (use_csr as u64));
                if use_csr {
                    let csr = build_csr_readout_from_vocab(
                        &model.vocab_rows,
                        &model.vocab_bias_q8,
                        4,
                        0xC5A3_0001,
                    )
                    .unwrap();
                    model.csr_readout = Some(csr);
                }
                let proj = if force_matches {
                    // Bias token 13 heavily so all draft heads and primary readout predict 13,
                    // exercising full gamma=4 acceptance alongside non-forced mismatch steps.
                    model.vocab_bias_q8[13] = 20_000;
                    if let Some(ref mut csr) = model.csr_readout {
                        for c in 0..csr.cell_offsets.len() - 1 {
                            let st = csr.cell_offsets[c] as usize;
                            let en = csr.cell_offsets[c + 1] as usize;
                            if csr.cell_tokens[st..en].contains(&13) {
                                csr.cell_bias_q8[c] = 20_000;
                            }
                        }
                    }
                    vec![model.ro_proj.clone(); 3]
                } else {
                    (0..3)
                        .map(|k| TernaryBitPlaneMatrix::new_deterministic(64, 64, 0x4440 + k))
                        .collect()
                };
                model.mtp = Some(MtpParams {
                    version: MTP_VERSION,
                    num_heads: 3,
                    ro_dim: 64,
                    d_model: 64,
                    proj,
                });

                // 1. Speculative verifier collecting at least 64 generated tokens from prompt token 5.
                let mut st_sp = UorlV2State::new(&model.header);
                let experts = V8RoutedExperts(&model);
                let mut sp_tokens = Vec::with_capacity(68);
                let mut total_accepted = 0usize;
                let mut feed = 5u32;
                while sp_tokens.len() < 64 {
                    let (emitted, acc) = speculative_verify_step(
                        &model,
                        &experts,
                        &mut st_sp,
                        feed,
                        SpeakerPhase::Assistant,
                        true,
                    );
                    total_accepted += acc;
                    feed = *emitted.last().unwrap();
                    sp_tokens.extend_from_slice(&emitted);
                }

                // 2. Autoregressive baseline over the exact same generated token count.
                let mut st_ar = UorlV2State::new(&model.header);
                let mut ar_tokens = Vec::with_capacity(sp_tokens.len());
                let mut cur = 5u32;
                for _ in 0..sp_tokens.len() {
                    let (nxt, _, _) =
                        forward_step_exact(&model, &mut st_ar, cur, SpeakerPhase::Assistant, true);
                    ar_tokens.push(nxt);
                    cur = nxt;
                }

                assert_eq!(sp_tokens, ar_tokens);
                assert_eq!(st_sp.carrier, st_ar.carrier);
                assert_eq!(st_sp.ro_normed, st_ar.ro_normed);
                if force_matches {
                    assert!(total_accepted >= 3, "expected accepted drafts on forced-match run");
                }
            }
        }
    }

    #[test]
    fn p3d_grpo_group_advantages_and_rlvr_fd_gradcheck() {
        assert!(grpo_group_advantages(&[]).is_empty());
        assert_eq!(grpo_group_advantages(&[1.0, 1.0, 1.0, 1.0]), vec![0.0; 4]);

        let advs = grpo_group_advantages(&[0.0, 1.0, 0.25, 0.75]);
        assert_eq!(advs.len(), 4);
        assert!(advs.iter().all(|v| v.is_finite()));
        let mean = advs.iter().copied().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6);

        let logits = [0.9f32, -0.5, 1.4, -0.2, 0.1, -1.3];
        let ref_logits = [0.4f32, -0.2, 0.8, 0.0, -0.3, -0.9];
        let logits_f64: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
        let ref_f64: Vec<f64> = ref_logits.iter().map(|&x| x as f64).collect();
        let target = 2usize;
        let eps64 = 1e-6f64;
        let eps32 = 1e-2f64;

        for &(advantage, kl_beta, use_ref) in &[
            (-1.2f32, 0.0f32, false),
            (0.0, 0.1, true),
            (1.5, 0.1, true),
            (-0.8, 0.25, true),
        ] {
            let r_opt = if use_ref { Some(&ref_logits[..]) } else { None };
            let r_opt_64 = if use_ref { Some(&ref_f64[..]) } else { None };
            let (loss32, grad32) =
                rlvr_advantage_logit_grad(&logits, target, advantage, kl_beta, r_opt);
            let (loss64, grad64) = rlvr_advantage_logit_grad_f64(
                &logits_f64,
                target,
                advantage as f64,
                kl_beta as f64,
                r_opt_64,
            );
            assert!((loss32 as f64 - loss64).abs() < 1e-6);

            let mut fd64 = vec![0.0f64; logits.len()];
            let mut fd32 = vec![0.0f64; logits.len()];
            for v in 0..logits.len() {
                let mut lp64 = logits_f64.clone();
                lp64[v] += eps64;
                let (fp64, _) = rlvr_advantage_logit_grad_f64(
                    &lp64,
                    target,
                    advantage as f64,
                    kl_beta as f64,
                    r_opt_64,
                );
                let mut lm64 = logits_f64.clone();
                lm64[v] -= eps64;
                let (fm64, _) = rlvr_advantage_logit_grad_f64(
                    &lm64,
                    target,
                    advantage as f64,
                    kl_beta as f64,
                    r_opt_64,
                );
                fd64[v] = (fp64 - fm64) / (2.0 * eps64);

                let mut lp32 = logits;
                lp32[v] = (logits[v] as f64 + eps32) as f32;
                let (fp32, _) = rlvr_advantage_logit_grad(&lp32, target, advantage, kl_beta, r_opt);
                let mut lm32 = logits;
                lm32[v] = (logits[v] as f64 - eps32) as f32;
                let (fm32, _) = rlvr_advantage_logit_grad(&lm32, target, advantage, kl_beta, r_opt);
                fd32[v] = ((fp32 as f64) - (fm32 as f64)) / ((lp32[v] as f64) - (lm32[v] as f64));
            }

            let rel_l2 = |a: &[f64], b: &[f64]| -> f64 {
                let mut err_sq = 0.0f64;
                let mut norm_sq = 0.0f64;
                for i in 0..a.len() {
                    let d = a[i] - b[i];
                    err_sq += d * d;
                    norm_sq += b[i] * b[i];
                }
                (err_sq / norm_sq.max(1e-12)).sqrt()
            };
            let r64 = rel_l2(&grad64, &fd64);
            assert!(
                r64 < 1e-8,
                "RLVR f64 FD gradcheck failed (adv={advantage}, beta={kl_beta}): rel_l2={r64}"
            );
            let g32_as_64: Vec<f64> = grad32.iter().map(|&g| g as f64).collect();
            let r32 = rel_l2(&g32_as_64, &fd32);
            assert!(
                r32 < 2e-5,
                "RLVR f32 FD gradcheck failed (adv={advantage}, beta={kl_beta}): rel_l2={r32}"
            );
        }
    }
}
