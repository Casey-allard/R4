//! Offline first-consumer projection of a native block input.
//! This is the integer boundary before temporal mixing and harmonic attention.
//! It does not establish a correspondence with a donor carrier.

use super::CHANNELS;
use crate::{
    model::{encode_int4_bitplane, matvec_int4_q8_clamped, rms_norm_q8, LearnedBlock},
    v10::int4_from_planes,
    TernaryBitPlaneMatrix,
};

const QK: usize = 512;
const WORDS: usize = CHANNELS / 64;

#[derive(Debug)]
pub struct Projection {
    /// Centered native RMS normalization in Q8.
    pub normed: Vec<i32>,
    /// Signed three-plane values in -7..=7.
    pub code: Vec<i32>,
    /// Native Q8 projections after the production clamp.
    pub q: Vec<i32>,
    pub k: Vec<i32>,
    pub v: Vec<i32>,
}

fn check(matrix: &TernaryBitPlaneMatrix, rows: usize) -> Result<(), &'static str> {
    if matrix.rows != rows
        || matrix.cols != CHANNELS
        || matrix.words_per_row != WORDS
        || matrix.pos_bits.len() != rows * WORDS
        || matrix.neg_bits.len() != rows * WORDS
        || matrix.row_scale_q15.len() != rows
    {
        return Err("invalid projection layout");
    }
    Ok(())
}

/// Apply the 2048-wide block's actual Q, K and V matrices to one integer
/// carrier. The caller supplies the carrier at block entry, after any
/// scheduled injection and before the block's first normalization.
pub fn consume(block: &LearnedBlock, h: &[i32]) -> Result<Projection, &'static str> {
    if h.len() != CHANNELS || !h.iter().all(|v| (-32767..=32767).contains(v)) {
        return Err("invalid native input carrier");
    }
    check(&block.w_attn_q, QK)?;
    check(&block.w_attn_k, QK)?;
    check(&block.w_attn_v, CHANNELS)?;

    let mut normed = vec![0; CHANNELS];
    let mut code = vec![0; CHANNELS];
    let mut pos = [0; 3 * WORDS];
    let mut neg = [0; 3 * WORDS];
    rms_norm_q8(h, &mut normed);
    encode_int4_bitplane(&normed, &mut pos, &mut neg);
    int4_from_planes(&pos, &neg, &mut code);
    let project = |matrix: &TernaryBitPlaneMatrix| {
        let mut values = vec![0; matrix.rows];
        matvec_int4_q8_clamped(matrix, &pos, &neg, &mut values);
        values
    };
    Ok(Projection {
        normed,
        code,
        q: project(&block.w_attn_q),
        k: project(&block.w_attn_k),
        v: project(&block.w_attn_v),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block() -> LearnedBlock {
        LearnedBlock {
            w_conv: vec![],
            w_rotor: vec![],
            w_sh_k: vec![],
            w_sh_q: vec![],
            w_sh_out: vec![],
            router_bias: vec![],
            w_attn_q: TernaryBitPlaneMatrix::zeros(QK, CHANNELS),
            w_attn_k: TernaryBitPlaneMatrix::zeros(QK, CHANNELS),
            w_attn_v: TernaryBitPlaneMatrix::zeros(CHANNELS, CHANNELS),
            w_gate: TernaryBitPlaneMatrix::zeros(0, CHANNELS),
            shared_up: TernaryBitPlaneMatrix::zeros(0, CHANNELS),
            shared_down: TernaryBitPlaneMatrix::zeros(CHANNELS, 0),
            experts_up: vec![],
            experts_down: vec![],
        }
    }

    #[test]
    fn centered_codes_signed_shift_and_both_clamps() {
        let mut b = block();
        let h: Vec<i32> = (0..CHANNELS)
            .map(|i| if i % 2 == 0 { 356 } else { -156 })
            .collect();
        b.w_attn_q.pos_bits[..WORDS].fill(0x5555_5555_5555_5555);
        b.w_attn_q.row_scale_q15[0] = 512;
        b.w_attn_k.pos_bits[..WORDS].fill(0xaaaa_aaaa_aaaa_aaaa);
        b.w_attn_k.row_scale_q15[0] = 512;
        b.w_attn_v.neg_bits[0] = 1;
        b.w_attn_v.row_scale_q15[0] = 80;
        let last = CHANNELS - 1;
        b.w_attn_v.neg_bits[last * WORDS + WORDS - 1] = 1 << 63;
        b.w_attn_v.row_scale_q15[last] = 256;

        // Mean 100, floor sqrt(256² + 64) = 256, codes alternating ±3.
        // 1024 terms of ±3 with scale 512 give ±6144 before clipping.
        let p = consume(&b, &h).unwrap();
        for i in 0..CHANNELS {
            let sign = if i % 2 == 0 { 1 } else { -1 };
            assert_eq!(p.normed[i], sign * 256);
            assert_eq!(p.code[i], sign * 3);
        }
        assert_eq!(p.q[0], 4096);
        assert_eq!(p.k[0], -4096);
        assert_eq!(p.v[0], -1); // floor(-240 / 256)
        assert_eq!(p.v[last], 3);
        assert!(p.q[1..]
            .iter()
            .chain(&p.k[1..])
            .chain(&p.v[1..last])
            .all(|&v| v == 0));
    }

    #[test]
    fn fit_uses_real_codes_and_removes_a_shared_response() {
        use super::super::paired::{Boundary, PairedFit};
        let mut b = block();
        for matrix in [&mut b.w_attn_q, &mut b.w_attn_k, &mut b.w_attn_v] {
            matrix.pos_bits[0] = 1;
            matrix.row_scale_q15[0] = 256;
        }
        let a: Vec<_> = (0..CHANNELS)
            .map(|i| if i % 2 == 0 { 256 } else { -256 })
            .collect();
        let z = vec![0; CHANNELS];
        let parent = [&z[..], &z[..]];
        let goal = [&a[..], &z[..]];
        let common = [&a[..], &a[..]];
        let mut fit = PairedFit::new(2).unwrap();
        assert!(fit
            .add(&b, Boundary::User, parent, goal, &[goal, [&a, &z[1..]]])
            .is_err());
        fit.add(&b, Boundary::Assistant, parent, goal, &[goal, common])
            .unwrap();
        assert!(fit.solve(6., 1.).is_err());
        fit.add(&b, Boundary::User, parent, goal, &[goal, common])
            .unwrap();
        let coefficients = fit.solve(6., 1.).unwrap().unwrap();
        assert!((coefficients[0] - 0.5).abs() < 1e-12);
        assert_eq!(coefficients[1], 0.);
        let mut only = PairedFit::new(1).unwrap();
        for boundary in [Boundary::User, Boundary::Assistant] {
            only.add(&b, boundary, parent, goal, &[common]).unwrap();
        }
        assert!(only.solve(1., 1.).unwrap().is_none());
    }

    #[test]
    fn exchanging_fixed_donor_targets_reverses_shared_weight() {
        use super::super::paired::{Boundary, DonorFit, DonorTarget};
        let mut b = block();
        for matrix in [&mut b.w_attn_q, &mut b.w_attn_k, &mut b.w_attn_v] {
            matrix.pos_bits[0] = 1;
            matrix.row_scale_q15[0] = 256;
        }
        let read: Vec<_> = (0..CHANNELS)
            .map(|i| if i % 2 == 0 { 7. } else { 3. })
            .collect();
        let reverse: Vec<_> = read.iter().map(|x| -*x).collect();
        let a = DonorTarget::from_read(&read).unwrap();
        let b_target = DonorTarget::from_read(&reverse).unwrap();
        let z = vec![0; CHANNELS];
        let parent = [&z[..], &z[..]];
        let ordered = [&a.carrier[..], &b_target.carrier[..]];
        let common = [ordered[0]; 2];
        let raw = [&read[..], &reverse[..]];
        for (target, sign) in [(raw, 1.), ([raw[1], raw[0]], -1.)] {
            let mut fit = DonorFit::new(2).unwrap();
            for role in [Boundary::User, Boundary::Assistant] {
                let t = fit
                    .add(&b, role, parent, target, &[ordered, common])
                    .unwrap();
                assert_eq!(t[0].mean, 5. * sign);
            }
            let s = fit.solve(6., 1.).unwrap();
            assert!((s.weights[0] - sign * 0.5).abs() < 1e-12);
            assert_eq!(s.weights[1], 0.);
            assert!(s.gains.iter().all(|g| *g > 0.));
            assert!(s.gap < 1e-10);
        }
    }

    #[test]
    fn reject_malformed_before_projection() {
        let mut b = block();
        let mut h = vec![0; CHANNELS];
        assert!(consume(&b, &h[..CHANNELS - 1]).is_err());
        h[0] = i32::MIN;
        assert!(consume(&b, &h).is_err());
        h[0] = 0;
        b.w_attn_q.words_per_row -= 1;
        assert!(consume(&b, &h).is_err());
        b.w_attn_q.words_per_row += 1;
        b.w_attn_k.neg_bits.pop();
        assert!(consume(&b, &h).is_err());
        b.w_attn_k.neg_bits.push(0);
        b.w_attn_v.row_scale_q15.push(0);
        assert!(consume(&b, &h).is_err());
    }
}
