//! Offline separation and replacement of one shared expert contribution.
//! The caller supplies the combined sum before either residual clamp.

use super::CHANNELS;
use crate::{
    model::{
        encode_int4_bitplane, encode_uint4_bitplane, matvec_int4_relu_q6, matvec_uint4_accum,
        LearnedBlock,
    },
    v10::int4_from_planes,
    TernaryBitPlaneMatrix,
};

const HIDDEN: usize = 512;

#[derive(Debug)]
pub struct Branches {
    /// Unclipped shared DOWN result.
    pub shared: Vec<i32>,
    /// Remaining sum at the same input, before clipping.
    pub routed: Vec<i64>,
}

fn valid(matrix: &TernaryBitPlaneMatrix, rows: usize, cols: usize) -> bool {
    let words = cols / 64;
    matrix.rows == rows
        && matrix.cols == cols
        && matrix.words_per_row == words
        && matrix.pos_bits.len() == rows * words
        && matrix.neg_bits.len() == rows * words
        && matrix.row_scale_q15.len() == rows
        && matrix
            .pos_bits
            .iter()
            .zip(&matrix.neg_bits)
            .all(|(p, n)| p & n == 0)
}

fn valid_normed(n: &[i32]) -> bool {
    n.len() == CHANNELS && n.iter().all(|x| (-2048..=2047).contains(x))
}

/// Recover the original shared response from the saved expert input.
/// Check the code against the production encoding of n before using it.
/// No routing, recurrent state or subsequent block is evaluated.
pub fn split(
    block: &LearnedBlock,
    n: &[i32],
    code: &[i32],
    total: &[i32],
) -> Result<Branches, &'static str> {
    if !valid_normed(n) || code.len() != CHANNELS || total.len() != CHANNELS {
        return Err("invalid expert input or sum");
    }
    let up = &block.shared_up;
    let down = &block.shared_down;
    if !valid(up, HIDDEN, CHANNELS) || !valid(down, CHANNELS, HIDDEN) {
        return Err("invalid shared operator");
    }
    let mut pos = [0; 3 * CHANNELS / 64];
    let mut neg = [0; 3 * CHANNELS / 64];
    encode_int4_bitplane(n, &mut pos, &mut neg);
    let mut decoded = [0; CHANNELS];
    int4_from_planes(&pos, &neg, &mut decoded);
    if decoded.as_slice() != code {
        return Err("inconsistent expert code");
    }

    let mut hidden = [0; HIDDEN];
    matvec_int4_relu_q6(up, &pos, &neg, &mut hidden);
    let mut planes = [0; 3 * HIDDEN / 64];
    encode_uint4_bitplane(&hidden, &mut planes);
    let mut shared = vec![0; CHANNELS];
    matvec_uint4_accum(down, &planes, 0, &mut shared);
    let routed = total
        .iter()
        .zip(&shared)
        .map(|(&o, &s)| i64::from(o) - i64::from(s))
        .collect();
    Ok(Branches { shared, routed })
}

/// Substitute one shared sum at this input. Add before clipping to ±512,
/// then add the normalized carrier and apply the native carrier clamp.
pub fn replace(routed: &[i64], shared: &[i32], normed: &[i32]) -> Result<Vec<i32>, &'static str> {
    if routed.len() != CHANNELS || shared.len() != CHANNELS || !valid_normed(normed) {
        return Err("invalid replacement dimensions or carrier");
    }
    Ok((0..CHANNELS)
        .map(|i| {
            let sum = i128::from(routed[i]) + i128::from(shared[i]);
            (normed[i] + sum.clamp(-512, 512) as i32).clamp(-32767, 32767)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block() -> LearnedBlock {
        let empty = || TernaryBitPlaneMatrix::zeros(0, 0);
        let mut up = TernaryBitPlaneMatrix::zeros(HIDDEN, CHANNELS);
        let mut down = TernaryBitPlaneMatrix::zeros(CHANNELS, HIDDEN);
        up.pos_bits[0] = 1;
        up.neg_bits[CHANNELS / 64] = 1;
        up.row_scale_q15[..2].fill(128);
        down.pos_bits[0] = 1;
        down.neg_bits[HIDDEN / 64] = 1;
        down.row_scale_q15[..2].fill(192);
        LearnedBlock {
            w_conv: vec![],
            w_rotor: vec![],
            w_sh_k: vec![],
            w_sh_q: vec![],
            w_sh_out: vec![],
            router_bias: vec![],
            w_attn_q: empty(),
            w_attn_k: empty(),
            w_attn_v: empty(),
            w_gate: empty(),
            shared_up: up,
            shared_down: down,
            experts_up: vec![],
            experts_down: vec![],
        }
    }

    #[test]
    fn recover_and_replace_once() {
        let mut n = vec![0; CHANNELS];
        let mut code = n.clone();
        let mut total = n.clone();
        n[0] = 256;
        code[0] = 3;
        total[..3].copy_from_slice(&[30, -31, 600]);
        // UP dots 3 and -3 become 6 and 0, too small for a hidden code.
        let mut b = block();
        let small = split(&b, &n, &code, &total).unwrap();
        assert_eq!(small.shared, vec![0; CHANNELS]);
        // UP 3 * 4096 / 64 = 192, hidden code 2. DOWN ±2 * 192 / 256
        // rounds down to 1 and -2. The second hidden row remains zero.
        b.shared_up.row_scale_q15[..2].fill(4096);
        let parts = split(&b, &n, &code, &total).unwrap();
        assert_eq!(&parts.shared[..3], &[1, -2, 0]);
        assert_eq!(&parts.routed[..3], &[29, -29, 600]);
        let original = replace(&parts.routed, &parts.shared, &n).unwrap();
        assert_eq!(&original[..3], &[286, -31, 512]);
        let changed = replace(&parts.routed, &vec![0; CHANNELS], &n).unwrap();
        assert_eq!(&changed[..3], &[285, -29, 512]);
    }

    #[test]
    fn wide_sum_and_malformed_inputs() {
        let zero = vec![0; CHANNELS];
        let mut routed = vec![0; CHANNELS];
        routed[..2].copy_from_slice(&[i64::MAX, i64::MIN]);
        let mut shared = zero.clone();
        shared[..2].copy_from_slice(&[i32::MAX, i32::MIN]);
        assert_eq!(
            &replace(&routed, &shared, &zero).unwrap()[..2],
            &[512, -512]
        );
        let mut b = block();
        assert!(split(&b, &zero, &shared, &zero).is_err());
        assert!(split(&b, &zero, &zero, &zero[..1]).is_err());
        b.shared_up.neg_bits[0] = 1;
        assert!(split(&b, &zero, &zero, &zero).is_err());
        b.shared_up.neg_bits[0] = 0;
        b.shared_down.pos_bits.pop();
        assert!(split(&b, &zero, &zero, &zero).is_err());
    }
}
