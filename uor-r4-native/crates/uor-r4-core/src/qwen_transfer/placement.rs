//! Offline placement connecting a coupled dual fit to a native v10 expert bank.

use super::{coupled::DualFit, physical::nearest};
use crate::{
    tilebank::{decode_tile_4x4, TILE4_Q_DENOM},
    v10::UorAddrTile4ExpertMatrix,
};

const EXPERT_COUNT: usize = 240;
const EXPERT_COLS: usize = 64;
const SLOTS_PER_GROUP: usize = 16;
const MIN_ROWS: usize = 4;
const MAX_ROWS: usize = 2048;
const MAX_CODEBOOK_LEN: usize = 32;

/// Places one expert delta from `fit` onto a detached clone of `parent`.
/// Keeps group gains fixed, skips silent groups and unchanged slices,
/// and restores any group that a proposal would zero out completely.
pub fn place_expert(
    fit: &DualFit,
    index: usize,
    parent: &UorAddrTile4ExpertMatrix,
    codebook: &[[i8; 16]],
) -> Result<UorAddrTile4ExpertMatrix, &'static str> {
    if index >= EXPERT_COUNT {
        return Err("expert index out of range");
    }
    if codebook.is_empty() || codebook.len() > MAX_CODEBOOK_LEN {
        return Err("codebook length must be between 1 and 32");
    }
    if codebook.iter().any(|tile| tile.contains(&i8::MIN)) {
        return Err("codebook contains forbidden value -128");
    }
    validate_matrix_shape(parent)?;
    parent
        .validate_canonical(codebook.len())
        .map_err(|_| "parent matrix is not canonical")?;
    let imp = fit.importance()?;
    if imp.len() != EXPERT_COUNT * EXPERT_COLS {
        return Err("importance length does not match expert bank");
    }
    let start = index * EXPERT_COLS;
    let expert_imp = &imp[start..start + EXPERT_COLS];
    if expert_imp.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err("expert importance must be finite and nonnegative");
    }
    let delta = fit.coefficients(start, EXPERT_COLS)?;
    if delta.len() != EXPERT_COLS
        || delta
            .iter()
            .any(|c| c.len() != parent.rows || c.iter().any(|v| !v.is_finite()))
    {
        return Err("coefficient shape or finiteness mismatch");
    }
    let mut out = parent.clone();
    for j in 0..(parent.rows / 4) {
        let gain = out.g[j];
        if gain == 0 {
            continue;
        }
        let mut touched = false;
        for s in 0..SLOTS_PER_GROUP {
            if !slot_has_delta(&delta, j, s) {
                continue;
            }
            touched = true;
            let orig = parent.slot_u32(j, s);
            let target = build_target(parent, codebook, gain, orig, j, s, &delta)?;
            let slot_imp = [
                expert_imp[4 * s],
                expert_imp[4 * s + 1],
                expert_imp[4 * s + 2],
                expert_imp[4 * s + 3],
            ];
            let choice = nearest(codebook, gain, orig, &target, &slot_imp)?;
            write_slot(&mut out, j, s, choice.word)?;
        }
        if touched && (0..SLOTS_PER_GROUP).all(|s| out.slot_u32(j, s) == 0) {
            out.idx[32 * j..32 * (j + 1)].copy_from_slice(&parent.idx[32 * j..32 * (j + 1)]);
            out.q[2 * j..2 * (j + 1)].copy_from_slice(&parent.q[2 * j..2 * (j + 1)]);
        }
    }
    out.validate_canonical(codebook.len())
        .map_err(|_| "placed matrix is not canonical")?;
    Ok(out)
}

fn validate_matrix_shape(m: &UorAddrTile4ExpertMatrix) -> Result<(), &'static str> {
    if m.cols != EXPERT_COLS || m.rows < MIN_ROWS || m.rows > MAX_ROWS || m.rows % 4 != 0 {
        return Err("invalid expert matrix dimensions");
    }
    let groups = m.rows / 4;
    if m.idx.len() != groups * 32 || m.q.len() != groups * 2 || m.g.len() != groups {
        return Err("expert matrix buffer lengths do not match dimensions");
    }
    Ok(())
}

fn slot_has_delta(delta: &[Vec<f64>], j: usize, s: usize) -> bool {
    (0..4).any(|c| (0..4).any(|r| delta[4 * s + c][4 * j + r] != 0.0))
}

fn build_target(
    parent: &UorAddrTile4ExpertMatrix,
    codebook: &[[i8; 16]],
    gain: u16,
    orig: u32,
    j: usize,
    s: usize,
    delta: &[Vec<f64>],
) -> Result<[f64; 16], &'static str> {
    let mut target = [0.0f64; 16];
    let decoded = if orig == 0 {
        None
    } else {
        let (tid, perm, mask, q) = parent.unpack_slot(j, s);
        Some((q, decode_tile_4x4(&codebook[tid as usize], perm, mask)))
    };
    for r in 0..4 {
        for c in 0..4 {
            let k = 4 * r + c;
            let base = match decoded {
                Some((q, t)) => {
                    i64::from(gain) * i64::from((i32::from(q) * i32::from(t[k])) / TILE4_Q_DENOM)
                }
                None => 0,
            };
            let val = base as f64 + delta[4 * s + c][4 * j + r];
            if !val.is_finite() {
                return Err("target weight overflowed to non-finite value");
            }
            target[k] = val;
        }
    }
    Ok(target)
}

fn write_slot(
    m: &mut UorAddrTile4ExpertMatrix,
    j: usize,
    s: usize,
    word: u32,
) -> Result<(), &'static str> {
    if word >= (1 << 17) {
        return Err("packed slot word exceeds 17 bits");
    }
    let lo = (word as u16).to_le_bytes();
    let off = 32 * j + 2 * s;
    m.idx[off] = lo[0];
    m.idx[off + 1] = lo[1];
    let q_off = 2 * j;
    let mut q_bits = u16::from_le_bytes([m.q[q_off], m.q[q_off + 1]]);
    if (word >> 16) & 1 != 0 {
        q_bits |= 1u16 << s;
    } else {
        q_bits &= !(1u16 << s);
    }
    let q_bytes = q_bits.to_le_bytes();
    m.q[q_off] = q_bytes[0];
    m.q[q_off + 1] = q_bytes[1];
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{tilebank::pack_slot_4x4, v10::tile4_matvec_acc};

    fn diag_cb() -> Vec<[i8; 16]> {
        vec![[8, 0, 0, 0, 0, 8, 0, 0, 0, 0, 8, 0, 0, 0, 0, 8]]
    }

    fn one_hot_fit(expert: usize, out_rows: usize, targets_at: &[(usize, f64)]) -> DualFit {
        let (mut rows, mut targets) = (Vec::with_capacity(4), Vec::with_capacity(4));
        for k in 0..4 {
            let mut x = vec![0.0; EXPERT_COUNT * EXPERT_COLS];
            x[expert * EXPERT_COLS + k] = 1.0;
            let mut y = vec![0.0; out_rows];
            for &(base, val) in targets_at {
                y[base + k] = val;
            }
            rows.push(x);
            targets.push(y);
        }
        DualFit::new(&rows, &targets, 1.0).unwrap()
    }

    #[test]
    fn places_integer_weights_distinct_expert_and_preserves_parent() {
        let cb = diag_cb();
        let mut parent = UorAddrTile4ExpertMatrix::zeros(12, 64);
        parent.g[0] = 1;
        parent.g[1] = 1;
        write_slot(&mut parent, 0, 0, pack_slot_4x4(0, 0, 0, 2)).unwrap();
        write_slot(&mut parent, 1, 1, pack_slot_4x4(0, 0, 0, 3)).unwrap();
        let before = parent.clone();
        let fit = one_hot_fit(7, 12, &[(0, 8.0), (8, 8.0)]);
        let placed = place_expert(&fit, 7, &parent, &cb).unwrap();
        assert_eq!(parent, before);
        assert_eq!(placed.unpack_slot(0, 0).3, 6);
        assert_eq!(placed.slot_u32(1, 1), parent.slot_u32(1, 1));
        assert_eq!(placed.g[2], 0);
        let mut x = vec![0i32; 64];
        for i in 0..8 {
            x[i] = (i + 1) as i32;
        }
        let mut acc = vec![0i64; 12];
        tile4_matvec_acc(&cb, &placed, &x, &mut acc);
        assert_eq!(acc, vec![6, 12, 18, 24, 15, 18, 21, 24, 0, 0, 0, 0]);
        assert_eq!(place_expert(&fit, 0, &parent, &cb).unwrap(), parent);
    }

    #[test]
    fn packs_high_bit_restores_zeroed_group_and_rejects_malformed() {
        let cb = diag_cb();
        let mut m = UorAddrTile4ExpertMatrix::zeros(4, 64);
        write_slot(&mut m, 0, 0, 0x1_2345).unwrap();
        write_slot(&mut m, 0, 15, 0x1_0001).unwrap();
        assert_eq!((m.slot_u32(0, 0), m.slot_u32(0, 15)), (0x1_2345, 0x1_0001));
        assert_eq!(u16::from_le_bytes([m.q[0], m.q[1]]), 0x8001);
        write_slot(&mut m, 0, 0, 7).unwrap();
        assert_eq!(u16::from_le_bytes([m.q[0], m.q[1]]), 0x8000);
        let mut parent = UorAddrTile4ExpertMatrix::zeros(4, 64);
        parent.g[0] = 1;
        write_slot(&mut parent, 0, 0, pack_slot_4x4(0, 0, 0, 2)).unwrap();
        let zero_fit = one_hot_fit(0, 4, &[(0, -4.0)]);
        assert_eq!(place_expert(&zero_fit, 0, &parent, &cb).unwrap(), parent);
        assert!(place_expert(&zero_fit, 240, &parent, &cb).is_err());
        assert!(place_expert(&zero_fit, 0, &parent, &[]).is_err());
        assert!(place_expert(&zero_fit, 0, &parent, &[[0; 16]; 33]).is_err());
        assert!(place_expert(&zero_fit, 0, &parent, &[[-128; 16]]).is_err());
        let mut bad_rows = parent.clone();
        bad_rows.rows = 6;
        assert!(place_expert(&zero_fit, 0, &bad_rows, &cb).is_err());
        let mut bad_cols = parent.clone();
        bad_cols.cols = 32;
        assert!(place_expert(&zero_fit, 0, &bad_cols, &cb).is_err());
        let mut bad_buf = parent.clone();
        bad_buf.idx.pop();
        assert!(place_expert(&zero_fit, 0, &bad_buf, &cb).is_err());
        let wrong_rows = one_hot_fit(0, 8, &[(0, 8.0)]);
        assert!(place_expert(&wrong_rows, 0, &parent, &cb).is_err());
    }
}
