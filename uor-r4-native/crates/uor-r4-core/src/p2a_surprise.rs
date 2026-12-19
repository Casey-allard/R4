//! Phase 2 / P2-A: Windowed Surprise Scoring & Deterministic Window Selection.
//!
//! Computes mean active cross-entropy loss per `win_len` sequence window (`DEFAULT_SURPRISE_WINDOW = 512`),
//! selects top-`k_win` windows (`TopSurprise`), matched-count active random null (`RandomNull`),
//! or all windows (`Off`), and tracks exact kept/skipped active-token counts & weighted means.

pub const DEFAULT_SURPRISE_WINDOW: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurpriseSelectMode {
    Off,
    TopSurprise,
    RandomNull,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WindowSelectResult {
    pub win_ids: Vec<u32>,
    pub win_scores: Vec<f32>,
    pub active_bwd_tokens: usize,
    pub total_active_tokens: usize,
    pub mean_kept_loss: f32,
    pub mean_skipped_loss: f32,
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn partial_fisher_yates(slice: &mut [u32], take: usize, rng: &mut u64) {
    let limit = take.min(slice.len());
    for i in 0..limit {
        let rem = slice.len() - i;
        let r = (splitmix64_next(rng) % (rem as u64)) as usize;
        slice.swap(i, i + r);
    }
}

pub fn select_surprise_windows(
    tok_loss: &[f32],
    mask: &[u8],
    batch: usize,
    seq_len: usize,
    win_len: usize,
    keep_frac: f32,
    mode: SurpriseSelectMode,
    seed: u64,
) -> Result<WindowSelectResult, String> {
    if batch == 0 {
        return Err("batch must be > 0".to_string());
    }
    if seq_len == 0 {
        return Err("seq_len must be > 0".to_string());
    }
    if win_len < 64 {
        return Err(format!("win_len ({win_len}) must be >= 64"));
    }
    if seq_len % win_len != 0 {
        return Err(format!(
            "seq_len ({seq_len}) must be divisible by win_len ({win_len})"
        ));
    }
    if !keep_frac.is_finite() || keep_frac <= 0.0 || keep_frac > 1.0 {
        return Err(format!(
            "keep_frac ({keep_frac}) must be finite and in (0.0, 1.0]"
        ));
    }
    let total_tokens = batch
        .checked_mul(seq_len)
        .ok_or_else(|| "batch * seq_len overflow".to_string())?;
    if tok_loss.len() != total_tokens {
        return Err(format!(
            "tok_loss length {} != batch * seq_len ({total_tokens})",
            tok_loss.len()
        ));
    }
    if mask.len() != total_tokens {
        return Err(format!(
            "mask length {} != batch * seq_len ({total_tokens})",
            mask.len()
        ));
    }

    let n_win = batch * (seq_len / win_len);
    let k_win = if mode == SurpriseSelectMode::Off {
        n_win
    } else {
        ((n_win as f32) * keep_frac)
            .ceil()
            .clamp(1.0, n_win as f32) as usize
    };

    let mut sum_loss = vec![0.0f64; n_win];
    let mut cnt = vec![0usize; n_win];
    let mut win_scores = vec![-1.0f32; n_win];
    for w in 0..n_win {
        let start = w * win_len;
        let end = start + win_len;
        let mut s = 0.0f64;
        let mut c = 0usize;
        for n in start..end {
            if mask[n] != 0 {
                s += tok_loss[n] as f64;
                c += 1;
            }
        }
        sum_loss[w] = s;
        cnt[w] = c;
        if c > 0 {
            win_scores[w] = (s / (c as f64)) as f32;
        }
    }

    let mut win_ids: Vec<u32> = if mode == SurpriseSelectMode::Off || k_win == n_win {
        (0..n_win as u32).collect()
    } else {
        match mode {
            SurpriseSelectMode::Off => unreachable!(),
            SurpriseSelectMode::TopSurprise => {
                let mut order: Vec<usize> = (0..n_win).collect();
                order.sort_by(|&a, &b| {
                    win_scores[b]
                        .total_cmp(&win_scores[a])
                        .then_with(|| a.cmp(&b))
                });
                let mut picked: Vec<u32> = order.into_iter().take(k_win).map(|w| w as u32).collect();
                picked.sort_unstable();
                picked
            }
            SurpriseSelectMode::RandomNull => {
                let mut active: Vec<u32> = Vec::with_capacity(n_win);
                let mut inactive: Vec<u32> = Vec::new();
                for (w, &c) in cnt.iter().enumerate() {
                    if c > 0 {
                        active.push(w as u32);
                    } else {
                        inactive.push(w as u32);
                    }
                }
                let mut rng = seed ^ 0xA250_0001_0000_0001;
                let mut picked: Vec<u32> = if active.len() >= k_win {
                    partial_fisher_yates(&mut active, k_win, &mut rng);
                    active[..k_win].to_vec()
                } else {
                    let mut out = active;
                    let need = k_win - out.len();
                    partial_fisher_yates(&mut inactive, need, &mut rng);
                    out.extend_from_slice(&inactive[..need]);
                    out
                };
                picked.sort_unstable();
                picked
            }
        }
    };
    win_ids.sort_unstable();

    let mut kept = vec![false; n_win];
    for &w in &win_ids {
        kept[w as usize] = true;
    }

    let mut kept_loss_sum = 0.0f64;
    let mut kept_cnt = 0usize;
    let mut skip_loss_sum = 0.0f64;
    let mut skip_cnt = 0usize;
    for w in 0..n_win {
        if kept[w] {
            kept_loss_sum += sum_loss[w];
            kept_cnt += cnt[w];
        } else {
            skip_loss_sum += sum_loss[w];
            skip_cnt += cnt[w];
        }
    }

    let active_bwd_tokens = kept_cnt;
    let total_active_tokens = kept_cnt + skip_cnt;
    let mean_kept_loss = if kept_cnt > 0 {
        (kept_loss_sum / (kept_cnt as f64)) as f32
    } else {
        0.0
    };
    let mean_skipped_loss = if skip_cnt > 0 {
        (skip_loss_sum / (skip_cnt as f64)) as f32
    } else {
        0.0
    };

    Ok(WindowSelectResult {
        win_ids,
        win_scores,
        active_bwd_tokens,
        total_active_tokens,
        mean_kept_loss,
        mean_skipped_loss,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn p2a_top_surprise_exact_selection_ties_and_stats() {
        assert_eq!(DEFAULT_SURPRISE_WINDOW, 512);
        // 2 batches x 256 seq_len, win_len=64 -> 8 windows
        let batch = 2;
        let seq_len = 256;
        let win_len = 64;
        let n_win = 8;
        let mut tok_loss = vec![0.0f32; batch * seq_len];
        let mut mask = vec![0u8; batch * seq_len];

        // Window means:
        // w0: 1.0 (32 active)
        // w1: 3.5 (16 active)
        // w2: 2.5 (64 active)  -- tie with w6
        // w3: -1.0 (0 active)
        // w4: 4.0 (8 active)
        // w5: 0.5 (64 active)
        // w6: 2.5 (32 active)  -- tie with w2; w2 wins tie break
        // w7: 1.5 (40 active)
        let specs = [
            (1.0f32, 32usize),
            (3.5, 16),
            (2.5, 64),
            (99.0, 0),
            (4.0, 8),
            (0.5, 64),
            (2.5, 32),
            (1.5, 40),
        ];
        for (w, &(val, c)) in specs.iter().enumerate() {
            for k in 0..c {
                let idx = w * win_len + k;
                mask[idx] = 1;
                tok_loss[idx] = val;
            }
        }

        // keep_frac = 0.375 -> ceil(8 * 0.375) = 3 -> top-3 are w4(4.0), w1(3.5), w2(2.5, lower idx than w6)
        let res = select_surprise_windows(
            &tok_loss,
            &mask,
            batch,
            seq_len,
            win_len,
            0.375,
            SurpriseSelectMode::TopSurprise,
            42,
        )
        .unwrap();

        assert_eq!(res.win_ids, vec![1, 2, 4]);
        assert_eq!(res.win_scores[3], -1.0);
        assert_eq!(res.active_bwd_tokens, 16 + 64 + 8);
        assert_eq!(res.total_active_tokens, 32 + 16 + 64 + 8 + 64 + 32 + 40);
        assert!(res.mean_kept_loss > res.mean_skipped_loss);

        let expected_kept = ((16.0 * 3.5 + 64.0 * 2.5 + 8.0 * 4.0) / 88.0) as f32;
        let expected_skip = ((32.0 * 1.0 + 64.0 * 0.5 + 32.0 * 2.5 + 40.0 * 1.5) / 168.0) as f32;
        assert!((res.mean_kept_loss - expected_kept).abs() < 1e-6);
        assert!((res.mean_skipped_loss - expected_skip).abs() < 1e-6);

        // Verify sorting and zero-mask exclusion under TopSurprise even with keep_frac=7/8
        let res7 = select_surprise_windows(
            &tok_loss,
            &mask,
            batch,
            seq_len,
            win_len,
            0.875,
            SurpriseSelectMode::TopSurprise,
            1,
        )
        .unwrap();
        assert_eq!(res7.win_ids, vec![0, 1, 2, 4, 5, 6, 7]);
        assert!(!res7.win_ids.contains(&3));
        assert_eq!(n_win, res7.win_scores.len());
    }

    #[test]
    fn p2a_random_null_off_and_edge_cases() {
        let batch = 2;
        let seq_len = 512;
        let win_len = 64; // 16 windows
        let n_win = 16;
        let mut tok_loss = vec![1.0f32; batch * seq_len];
        let mut mask = vec![1u8; batch * seq_len];

        // Make windows 2 and 9 completely masked out (inactive)
        for w in [2usize, 9] {
            for k in 0..win_len {
                mask[w * win_len + k] = 0;
                tok_loss[w * win_len + k] = 50.0;
            }
        }

        // RandomNull with k_win = 6 <= 14 active windows must exclude 2 and 9
        let r1a = select_surprise_windows(
            &tok_loss,
            &mask,
            batch,
            seq_len,
            win_len,
            0.375,
            SurpriseSelectMode::RandomNull,
            0xDEAD_BEEF,
        )
        .unwrap();
        let r1b = select_surprise_windows(
            &tok_loss,
            &mask,
            batch,
            seq_len,
            win_len,
            0.375,
            SurpriseSelectMode::RandomNull,
            0xDEAD_BEEF,
        )
        .unwrap();
        let r2 = select_surprise_windows(
            &tok_loss,
            &mask,
            batch,
            seq_len,
            win_len,
            0.375,
            SurpriseSelectMode::RandomNull,
            0xCAFE_BABE,
        )
        .unwrap();

        assert_eq!(r1a.win_ids, r1b.win_ids);
        assert_ne!(r1a.win_ids, r2.win_ids);
        assert_eq!(r1a.win_ids.len(), 6);
        assert!(r1a.win_ids.windows(2).all(|w| w[0] < w[1]));
        let set: HashSet<u32> = r1a.win_ids.iter().copied().collect();
        assert_eq!(set.len(), 6);
        assert!(!set.contains(&2));
        assert!(!set.contains(&9));

        // When k_win > active_windows (15 > 14), active windows are all included and 1 inactive fills slot
        let r_fill = select_surprise_windows(
            &tok_loss,
            &mask,
            batch,
            seq_len,
            win_len,
            15.0 / 16.0,
            SurpriseSelectMode::RandomNull,
            7,
        )
        .unwrap();
        assert_eq!(r_fill.win_ids.len(), 15);
        assert_eq!(r_fill.active_bwd_tokens, 14 * win_len);

        // Off mode and keep_frac == 1.0 return all windows and mean_skipped_loss == 0.0
        let r_off = select_surprise_windows(
            &tok_loss,
            &mask,
            batch,
            seq_len,
            win_len,
            0.25,
            SurpriseSelectMode::Off,
            0,
        )
        .unwrap();
        let r_full = select_surprise_windows(
            &tok_loss,
            &mask,
            batch,
            seq_len,
            win_len,
            1.0,
            SurpriseSelectMode::TopSurprise,
            0,
        )
        .unwrap();
        let all: Vec<u32> = (0..n_win as u32).collect();
        assert_eq!(r_off.win_ids, all);
        assert_eq!(r_full.win_ids, all);
        assert_eq!(r_off.mean_skipped_loss, 0.0);
        assert_eq!(r_full.mean_skipped_loss, 0.0);
        assert_eq!(r_off.active_bwd_tokens, r_off.total_active_tokens);
    }

    #[test]
    fn p2a_rejects_invalid_inputs() {
        let loss = vec![1.0f32; 128];
        let mask = vec![1u8; 128];
        assert!(select_surprise_windows(&loss, &mask, 1, 128, 32, 0.5, SurpriseSelectMode::TopSurprise, 0).is_err());
        assert!(select_surprise_windows(&loss, &mask, 1, 128, 96, 0.5, SurpriseSelectMode::TopSurprise, 0).is_err());
        assert!(select_surprise_windows(&loss, &mask, 1, 128, 64, 0.0, SurpriseSelectMode::TopSurprise, 0).is_err());
        assert!(select_surprise_windows(&loss, &mask, 1, 128, 64, 1.01, SurpriseSelectMode::TopSurprise, 0).is_err());
        assert!(select_surprise_windows(&loss, &mask, 1, 128, 64, f32::NAN, SurpriseSelectMode::TopSurprise, 0).is_err());
        assert!(select_surprise_windows(&loss[..64], &mask, 1, 128, 64, 0.5, SurpriseSelectMode::TopSurprise, 0).is_err());
        assert!(select_surprise_windows(&loss, &mask[..64], 1, 128, 64, 0.5, SurpriseSelectMode::TopSurprise, 0).is_err());
    }
}
