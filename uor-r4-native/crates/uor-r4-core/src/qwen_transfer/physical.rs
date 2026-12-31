//! Offline physical Tile4 DOWN slot fitter for one-pass integer placement.
//!
//! Reconstructs coefficients using physical integer truncation toward zero
//! before gain scaling. Returned choices are valid partial group candidates
//! only. Callers must verify canonical whole-group invariants and reroute
//! after snapping.

use crate::tilebank::{decode_tile_4x4, pack_slot_4x4, B4_PERM, TILE4_Q_DENOM};

/// Best physical Tile4 slot choice and its reconstructed coefficients.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileChoice {
    /// Packed 17-bit slot word in production bit layout.
    pub word: u32,
    /// Reconstructed 4x4 coefficients in integer gain-scaled units.
    pub coefficients: [i32; 16],
    /// Importance-weighted squared error against the target block.
    pub cost: f64,
}

/// Finds the lowest-cost legal Tile4 slot for one 4x4 target block.
///
/// Each element is reconstructed as gain times trunc_toward_zero of q times
/// decoded divided by eight. Ties prefer original first and then the smallest
/// packed word. All-zero importance is allowed and preserves original.
/// Returned choices are valid partial group candidates only and callers must
/// check canonical whole-group constraints and reroute after snapping.
pub fn nearest(
    codebook: &[[i8; 16]],
    gain: u16,
    original: u32,
    target: &[f64; 16],
    importance: &[f64; 4],
) -> Result<TileChoice, &'static str> {
    validate_inputs(codebook, gain, original, target, importance)?;

    let orig_coeffs = reconstruct_word(codebook, gain, original);
    let mut best_word = original;
    let mut best_cost = eval_cost(target, importance, &orig_coeffs);

    if original != 0 {
        let zero_cost = eval_cost(target, importance, &[0; 16]);
        if is_better(zero_cost, 0, best_cost, best_word, original) {
            best_cost = zero_cost;
            best_word = 0;
        }
    }

    let gain_i32 = gain as i32;
    for (tid_idx, tile) in codebook.iter().enumerate() {
        let tid = tid_idx as u8;
        for q in 1u8..=7 {
            let q_i32 = q as i32;
            let mut col_cost = [[0.0_f64; 4]; 4];
            let mut col_sign = [[0u8; 4]; 4];

            for src in 0..4 {
                let mut vals = [0i32; 4];
                for r in 0..4 {
                    vals[r] = gain_i32 * ((q_i32 * tile[4 * r + src] as i32) / TILE4_Q_DENOM);
                }
                for dst in 0..4 {
                    let w = importance[dst];
                    if w == 0.0 {
                        continue;
                    }
                    let mut err_pos = 0.0_f64;
                    let mut err_neg = 0.0_f64;
                    for r in 0..4 {
                        let t = target[4 * r + dst];
                        let dp = t - vals[r] as f64;
                        let dn = t + vals[r] as f64;
                        err_pos += dp * dp;
                        err_neg += dn * dn;
                    }
                    let cp = w * err_pos;
                    let cn = w * err_neg;
                    if cp <= cn {
                        col_cost[src][dst] = cp;
                        col_sign[src][dst] = 0;
                    } else {
                        col_cost[src][dst] = cn;
                        col_sign[src][dst] = 1;
                    }
                }
            }

            for (perm_idx, perm) in B4_PERM.iter().enumerate() {
                let mut cost = 0.0_f64;
                let mut mask = 0u8;
                for dst in 0..4 {
                    let src = perm[dst] as usize;
                    cost += col_cost[src][dst];
                    mask |= col_sign[src][dst] << dst;
                }
                let word = pack_slot_4x4(tid, perm_idx as u8, mask, q);
                if is_better(cost, word, best_cost, best_word, original) {
                    best_cost = cost;
                    best_word = word;
                }
            }
        }
    }

    let coefficients = if best_word == original {
        orig_coeffs
    } else {
        reconstruct_word(codebook, gain, best_word)
    };
    Ok(TileChoice {
        word: best_word,
        coefficients,
        cost: best_cost,
    })
}

fn validate_inputs(
    codebook: &[[i8; 16]],
    gain: u16,
    original: u32,
    target: &[f64; 16],
    importance: &[f64; 4],
) -> Result<(), &'static str> {
    if codebook.is_empty() || codebook.len() > 32 {
        return Err("codebook length must be between 1 and 32");
    }
    if codebook.iter().any(|t| t.contains(&i8::MIN)) {
        return Err("codebook must not contain i8 minimum");
    }
    if gain == 0 || gain > 32767 {
        return Err("gain must be between 1 and 32767");
    }
    if target.iter().any(|v| !v.is_finite()) {
        return Err("target must contain only finite values");
    }
    if importance.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err("importance must be finite and nonnegative");
    }
    let max_coeff = f64::from(gain) * 111.0;
    let mut max_cost = 0.0_f64;
    for col in 0..4 {
        let weight = importance[col];
        if weight == 0.0 {
            continue;
        }
        let mut col_err = 0.0_f64;
        for row in 0..4 {
            let diff = target[row * 4 + col].abs() + max_coeff;
            col_err += diff * diff;
        }
        max_cost += col_err * weight;
    }
    if !max_cost.is_finite() {
        return Err("target cost overflows f64");
    }

    if (original >> 17) != 0 {
        return Err("original has reserved high bits set");
    }
    let tid = (original & 0x1F) as usize;
    let perm = (original >> 5) & 0x1F;
    let q = (original >> 14) & 0x07;
    if q == 0 {
        if original != 0 {
            return Err("zero scale slot must have word zero");
        }
    } else if tid >= codebook.len() {
        return Err("original tile id exceeds codebook length");
    } else if perm >= 24 {
        return Err("original permutation id must be below 24");
    }
    Ok(())
}

fn reconstruct_word(codebook: &[[i8; 16]], gain: u16, word: u32) -> [i32; 16] {
    let q = ((word >> 14) & 0x07) as i32;
    if q == 0 {
        return [0; 16];
    }
    let tid = (word & 0x1F) as usize;
    let perm = ((word >> 5) & 0x1F) as u8;
    let mask = ((word >> 10) & 0x0F) as u8;
    let decoded = decode_tile_4x4(&codebook[tid], perm, mask);
    let g = gain as i32;
    let mut out = [0i32; 16];
    for i in 0..16 {
        out[i] = g * ((q * decoded[i] as i32) / TILE4_Q_DENOM);
    }
    out
}

fn eval_cost(target: &[f64; 16], importance: &[f64; 4], coeffs: &[i32; 16]) -> f64 {
    let mut total = 0.0_f64;
    for c in 0..4 {
        let w = importance[c];
        if w == 0.0 {
            continue;
        }
        let mut col_err = 0.0_f64;
        for r in 0..4 {
            let diff = target[4 * r + c] - coeffs[4 * r + c] as f64;
            col_err += diff * diff;
        }
        total += w * col_err;
    }
    total
}

#[inline]
fn is_better(cost: f64, word: u32, best_cost: f64, best_word: u32, original: u32) -> bool {
    if cost < best_cost {
        return true;
    }
    if cost > best_cost {
        return false;
    }
    if word == original {
        return best_word != original;
    }
    best_word != original && word < best_word
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rejects_cost_overflow_and_allows_zero_importance() {
        let codebook = [[0_i8; 16], [1_i8; 16]];
        let overflow_target = [f64::MAX; 16];
        assert!(nearest(&codebook, 1, 0, &overflow_target, &[1.0; 4]).is_err());
        let zero_choice = nearest(&codebook, 1, 0, &overflow_target, &[0.0; 4]).unwrap();
        assert_eq!(zero_choice.word, 0);
        assert_eq!(zero_choice.cost, 0.0);
    }

    fn brute_nearest(
        cb: &[[i8; 16]],
        gain: u16,
        original: u32,
        target: &[f64; 16],
        imp: &[f64; 4],
    ) -> TileChoice {
        let mut best_w = original;
        let mut best_c = reconstruct_word(cb, gain, original);
        let mut best_cost = eval_cost(target, imp, &best_c);
        let zc = eval_cost(target, imp, &[0; 16]);
        if is_better(zc, 0, best_cost, best_w, original) {
            best_w = 0;
            best_c = [0; 16];
            best_cost = zc;
        }
        for tid in 0..cb.len() as u8 {
            for q in 1u8..=7 {
                for perm in 0u8..24 {
                    for mask in 0u8..16 {
                        let w = pack_slot_4x4(tid, perm, mask, q);
                        let dec = decode_tile_4x4(&cb[tid as usize], perm, mask);
                        let mut c = [0i32; 16];
                        for i in 0..16 {
                            c[i] = (gain as i32) * ((q as i32 * dec[i] as i32) / TILE4_Q_DENOM);
                        }
                        let cost = eval_cost(target, imp, &c);
                        if is_better(cost, w, best_cost, best_w, original) {
                            best_w = w;
                            best_c = c;
                            best_cost = cost;
                        }
                    }
                }
            }
        }
        TileChoice {
            word: best_w,
            coefficients: best_c,
            cost: best_cost,
        }
    }

    #[test]
    fn signed_case_matches_bruteforce() {
        let cb: [[i8; 16]; 3] = [
            [
                -127, 35, -19, 64, 12, -45, 73, -8, 91, 5, -60, 27, -33, 88, 14, -101,
            ],
            [
                17, -92, 40, -11, -55, 29, -83, 62, 7, 110, -24, 48, -71, 13, 99, -6,
            ],
            [
                42, 18, -77, 31, -63, 54, 9, -120, 25, -38, 84, -15, 70, -49, 22, 66,
            ],
        ];
        let gain = 11u16;
        let original = pack_slot_4x4(0, 2, 1, 2);
        let imp = [1.5, 0.5, 2.0, 1.0];
        let planted = reconstruct_word(&cb, gain, pack_slot_4x4(2, 13, 0b1010, 5));
        let mut target = [0.0_f64; 16];
        for i in 0..16 {
            target[i] = planted[i] as f64 + if i % 2 == 0 { 1.25 } else { -0.75 };
        }
        let got = nearest(&cb, gain, original, &target, &imp).unwrap();
        let exp = brute_nearest(&cb, gain, original, &target, &imp);
        assert_eq!(got, exp);
        assert_ne!((got.word >> 10) & 0x0F, 0);
    }

    #[test]
    fn rejects_planted_invalid_inputs() {
        let cb = [[8i8; 16]];
        let target = [0.0; 16];
        let imp = [1.0; 4];
        assert!(nearest(&cb, 1, 1u32 << 17, &target, &imp).is_err());
        assert!(nearest(&cb, 1, 1u32 << 10, &target, &imp).is_err());
        assert!(nearest(&cb, 1, (24u32 << 5) | (1u32 << 14), &target, &imp).is_err());
        assert!(nearest(&cb, 1, pack_slot_4x4(1, 0, 0, 1), &target, &imp).is_err());
        assert!(nearest(&[[i8::MIN; 16]], 1, 0, &target, &imp).is_err());
        assert!(nearest(&cb, 0, 0, &target, &imp).is_err());
        assert!(nearest(&cb, 32768, 0, &target, &imp).is_err());
        assert!(nearest(&cb, 1, 0, &target, &[1.0, -0.1, 1.0, 1.0]).is_err());
        assert!(nearest(&cb, 1, 0, &[f64::NAN; 16], &imp).is_err());
    }

    #[test]
    fn tie_prefers_original_then_smallest_word() {
        let cb = [[8i8; 16], [8i8; 16]];
        let orig_signed = pack_slot_4x4(1, 5, 0b1011, 3);
        let zero_imp = nearest(&cb, 4, orig_signed, &[9.0; 16], &[0.0; 4]).unwrap();
        assert_eq!(zero_imp.word, orig_signed);
        assert_eq!(zero_imp.cost, 0.0);

        let orig_tie = pack_slot_4x4(1, 0, 0, 1);
        let keep = nearest(&cb, 4, orig_tie, &[4.0; 16], &[1.0; 4]).unwrap();
        assert_eq!(keep.word, orig_tie);
        let small = nearest(&cb, 4, 0, &[4.0; 16], &[1.0; 4]).unwrap();
        assert_eq!(small.word, pack_slot_4x4(0, 0, 0, 1));
    }

    #[test]
    fn physical_truncation_precedes_gain() {
        let cb = [[7i8; 16]];
        let pos = nearest(&cb, 8, 0, &[7.0; 16], &[1.0; 4]).unwrap();
        assert_eq!(pos.word, pack_slot_4x4(0, 0, 0, 2));
        assert_eq!(pos.coefficients, [8; 16]);
        assert_eq!(pos.cost, 16.0);

        let neg = nearest(&cb, 8, 0, &[-7.0; 16], &[1.0; 4]).unwrap();
        assert_eq!(neg.word, pack_slot_4x4(0, 0, 0x0F, 2));
        assert_eq!(neg.coefficients, [-8; 16]);
        assert_eq!(neg.cost, 16.0);
    }
}
