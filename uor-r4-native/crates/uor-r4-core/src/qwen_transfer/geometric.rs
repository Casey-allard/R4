//! Integer transfer operators for projected expert scores and signed lag histories.
//!
//! These operations are independent. Exact ranking assumes certified score
//! bounds. The expert and lag weights are distinct candidate laws, each
//! with its own fixed-point and rounding contract.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Wrapper ordered so that the *worst* entry (lowest score; on tie, largest
/// row index) is maximal, allowing a max-[`BinaryHeap`] to expose the current
/// `K`-th best winner in `O(1)` via [`BinaryHeap::peek`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WorstFirst {
    id: usize,
    score: i32,
}

impl Ord for WorstFirst {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .cmp(&self.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for WorstFirst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Return the largest K scores, preferring the lower row ID on ties.
///
/// The caller must establish closed bounds for every row. A singleton bound
/// provides its exact score. A fetched score outside its interval is an error.
/// Skipped bounds cannot be checked here.
///
/// Scan in optimistic order, by descending upper endpoint then ascending ID.
/// When the next best possible pair cannot replace the worst exact winner,
/// neither can any remaining row. This takes O(n log n) time and O(n + K)
/// space in addition to the callback. All n rows may need exact scores.
pub fn select<const K: usize>(
    bands: &[(i32, i32)],
    mut exact: impl FnMut(usize) -> Result<i32, &'static str>,
) -> Result<[(usize, i32); K], &'static str> {
    if K == 0 {
        return Err("K must be greater than zero");
    }
    if K > bands.len() {
        return Err("K exceeds number of bands");
    }
    for &(lo, hi) in bands {
        if lo > hi {
            return Err("inverted score band");
        }
    }

    let mut order: Vec<usize> = (0..bands.len()).collect();
    order.sort_unstable_by(|&a, &b| bands[b].1.cmp(&bands[a].1).then_with(|| a.cmp(&b)));

    let mut heap: BinaryHeap<WorstFirst> = BinaryHeap::with_capacity(K);

    for id in order {
        let (lo, hi) = bands[id];
        if heap.len() == K {
            let optimistic = WorstFirst { id, score: hi };
            if let Some(&worst) = heap.peek() {
                if optimistic >= worst {
                    break;
                }
            }
        }

        let score = if lo == hi {
            lo
        } else {
            let fetched = exact(id)?;
            if fetched < lo || fetched > hi {
                return Err("exact score outside certified band");
            }
            fetched
        };

        let entry = WorstFirst { id, score };
        if heap.len() < K {
            heap.push(entry);
        } else if let Some(mut worst) = heap.peek_mut() {
            if entry < *worst {
                *worst = entry;
            }
        }
    }

    let mut out = [(0usize, 0i32); K];
    for slot in out.iter_mut().rev() {
        let entry = heap
            .pop()
            .ok_or("internal error: insufficient certified winners")?;
        *slot = (entry.id, entry.score);
    }

    Ok(out)
}

/// Bound a rounded dot product with an integer transform and residual.
///
/// For symmetric H and w = nearest(Hc / 1024) + r, supply c·Hx as
/// `approx_scaled`, upper bounds for the Euclidean norms of r and x,
/// and an upper bound for the L1 norm of x. Component rounding contributes
/// at most half the L1 norm. Cauchy–Schwarz bounds the residual dot.
/// Multiplying by 1024 avoids rounding before applying the source rule
/// `(w·x + 2^23) >> 24`. The radius must fit in i128.
///
/// Endpoints saturate to i32. The caller must ensure the true rounded
/// score fits in i32. Saturation alone cannot certify that precondition.
pub fn interval(
    approx_scaled: i128,
    residual_norm: u64,
    input_norm: u64,
    l1: u64,
) -> Result<(i32, i32), &'static str> {
    const HALF_ROUND: i128 = 1i128 << 33;
    const MIN_I32: i128 = i32::MIN as i128;
    const MAX_I32: i128 = i32::MAX as i128;

    let residual_term = (residual_norm as i128)
        .checked_mul(input_norm as i128)
        .and_then(|prod| prod.checked_mul(1024))
        .ok_or("interval radius overflow")?;
    let l1_term = (l1 as i128)
        .checked_mul(512)
        .ok_or("interval radius overflow")?;
    let rad = residual_term
        .checked_add(l1_term)
        .ok_or("interval radius overflow")?;

    let lo_shifted = approx_scaled.saturating_sub(rad).saturating_add(HALF_ROUND) >> 34;
    let hi_shifted = approx_scaled.saturating_add(rad).saturating_add(HALF_ROUND) >> 34;

    let lo = lo_shifted.clamp(MIN_I32, MAX_I32) as i32;
    let hi = hi_shifted.clamp(MIN_I32, MAX_I32) as i32;
    Ok((lo, hi))
}

#[cfg(test)]
mod bounds_tests {
    use super::{interval, select};

    fn exact_round(raw: i128) -> i32 {
        ((raw + (1i128 << 23)) >> 24) as i32
    }

    fn nearest_div_1024(v: i128) -> i128 {
        (v + 512) >> 10
    }

    fn isqrt_ceil(n: u128) -> u64 {
        if n == 0 {
            return 0;
        }
        let mut lo: u128 = 1;
        let mut hi: u128 = 1u128 << 64;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if mid.saturating_mul(mid) >= n {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo as u64
    }

    fn reference_top_k<const K: usize>(scores: &[i32]) -> [(usize, i32); K] {
        let mut pairs: Vec<(usize, i32)> = scores.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut out = [(0usize, 0i32); K];
        for i in 0..K {
            out[i] = pairs[i];
        }
        out
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
            let span = (hi as i64 - lo as i64 + 1) as u64;
            (lo as i64 + (self.next_u64() % span) as i64) as i32
        }
    }

    #[test]
    fn broad_low_ranked_challenger_beats_initial_k() {
        // Initial top-2 by upper bound are rows 0 and 1, which resolve to 100 and 95.
        // Row 2 has a broad band [-5000, 104] ranked below rows 0 and 1 by upper bound
        // and far below by lower bound, yet resolves to 103 and displaces row 1.
        // Row 3 has upper 100 and id 3 > 0 (worst winner becomes (0, 100)), so it is skipped.
        // Row 4 has upper 99 < 100, so it is also skipped.
        let bands = [
            (98, 110),
            (94, 108),
            (-5000, 104),
            (-1000, 100),
            (-1000, 99),
        ];
        let scores = [100, 95, 103, 99, 98];
        let mut fetched = Vec::new();

        let res = select::<2>(&bands, |id| {
            fetched.push(id);
            Ok(scores[id])
        })
        .expect("selection should succeed");

        assert_eq!(res, [(2, 103), (0, 100)]);
        assert_eq!(fetched, vec![0, 1, 2]);
    }

    #[test]
    fn ties_singletons_and_skipped_rows() {
        // Row 2 has highest upper (55), resolves to 50.
        // Row 0 has upper 50 and id 0 < 2, so it CAN displace (2, 50) -> must be evaluated.
        // Row 1 has singleton (50, 50) -> accepted directly without callback.
        // After row 1, top-2 are [(0, 50), (1, 50)], worst is (1, 50).
        // Row 3 has upper 50 and id 3 > 1 -> cannot displace (1, 50) -> skipped.
        // Row 4 has upper 49 -> skipped.
        let bands = [(40, 50), (50, 50), (45, 55), (0, 50), (-10, 49)];
        let scores = [50, 50, 50, 50, 49];
        let mut fetched = Vec::new();

        let res = select::<2>(&bands, |id| {
            fetched.push(id);
            Ok(scores[id])
        })
        .expect("selection should succeed");

        assert_eq!(res, [(0, 50), (1, 50)]);
        assert_eq!(fetched, vec![2, 0]);
    }

    #[test]
    fn validation_and_callback_mismatch_errors() {
        let mut calls = 0usize;
        assert!(select::<0>(&[(0, 1)], |_| {
            calls += 1;
            Ok(0)
        })
        .is_err());
        assert!(select::<3>(&[(0, 1), (0, 1)], |_| {
            calls += 1;
            Ok(0)
        })
        .is_err());
        // Inverted band at the end must be rejected before any callback invocation.
        assert!(select::<1>(&[(100, 100), (5, 4)], |_| {
            calls += 1;
            Ok(5)
        })
        .is_err());
        assert_eq!(calls, 0);

        // Callback returns value below lower bound.
        assert!(select::<1>(&[(10, 20)], |_| Ok(9)).is_err());
        // Callback returns value above upper bound.
        assert!(select::<1>(&[(10, 20)], |_| Ok(21)).is_err());
        // Callback error is propagated verbatim.
        assert_eq!(
            select::<1>(&[(10, 20)], |_| Err("row fetch failed")),
            Err("row fetch failed")
        );
    }

    #[test]
    fn signed_rounding_boundaries_and_vector_soundness() {
        // Exact boundary checks with rad = 0: interval must match (raw + 2^23) >> 24.
        let boundary_raws: [i128; 10] = [
            0,
            (1i128 << 23) - 1,
            1i128 << 23,
            (1i128 << 24) + (1i128 << 23) - 1,
            (1i128 << 24) + (1i128 << 23),
            -(1i128 << 23),
            -(1i128 << 23) - 1,
            -(1i128 << 24) - (1i128 << 23),
            -(1i128 << 24) - (1i128 << 23) - 1,
            -((1i128 << 24) * 12345) - (1i128 << 23) - 1,
        ];
        for raw in boundary_raws {
            let expected = exact_round(raw);
            let band = interval(raw * 1024, 0, 0, 0).expect("valid zero-radius interval");
            assert_eq!(band, (expected, expected));
        }

        // Straddling positive and negative rounding boundaries with l1 = 1 (rad = 512).
        assert_eq!(interval((1i128 << 33) - 1, 0, 0, 1).unwrap(), (0, 1));
        assert_eq!(interval(-(1i128 << 33), 0, 0, 1).unwrap(), (-1, 0));

        // Concrete integer vector verification: w = nearest(Hc / 1024) + r.
        let mut rng = SplitMix64(0xCAFE_BABE_1234_5678);
        for _ in 0..200 {
            let dim = 16;
            let mut approx_scaled: i128 = 0;
            let mut raw: i128 = 0;
            let mut r_sq: u128 = 0;
            let mut x_sq: u128 = 0;
            let mut x_l1: u64 = 0;

            for _ in 0..dim {
                let hc_i = rng.range_i32(-2_000_000, 2_000_000) as i128;
                let r_i = rng.range_i32(-200, 200) as i128;
                let x_i = rng.range_i32(-50_000, 50_000) as i128;
                let w_i = nearest_div_1024(hc_i) + r_i;

                approx_scaled += hc_i * x_i;
                raw += w_i * x_i;
                r_sq += (r_i * r_i) as u128;
                x_sq += (x_i * x_i) as u128;
                x_l1 += x_i.unsigned_abs() as u64;
            }

            let r_norm = isqrt_ceil(r_sq);
            let x_norm = isqrt_ceil(x_sq);
            let (lo, hi) = interval(approx_scaled, r_norm, x_norm, x_l1).unwrap();
            let exact_score = exact_round(raw);
            assert!(
                lo <= exact_score && exact_score <= hi,
                "score {exact_score} outside [{lo}, {hi}]"
            );
        }
    }

    #[test]
    fn i128_extremes_and_checked_radius() {
        // Radius overflow cases: product, scale by 1024, and sum with 512 * l1.
        assert!(interval(0, u64::MAX, u64::MAX, 0).is_err());
        assert!(interval(0, 1u64 << 59, 1u64 << 58, 0).is_err());
        assert!(interval(0, (1u64 << 59) - 1, 1u64 << 58, 1u64 << 59).is_err());

        // Maximum representable radius with residual_norm = 2^59 - 1, input_norm = 2^58,
        // l1 = 2^59 - 1 gives rad = 2^127 - 512 <= i128::MAX.
        let r_max = (1u64 << 59) - 1;
        let x_max = 1u64 << 58;
        let l1_max = (1u64 << 59) - 1;
        assert_eq!(
            interval(i128::MIN, r_max, x_max, l1_max).unwrap(),
            (i32::MIN, 0)
        );
        assert_eq!(
            interval(i128::MAX, r_max, x_max, l1_max).unwrap(),
            (0, i32::MAX)
        );

        // Zero-radius extremes clamp conservatively to i32 endpoints without overflow.
        assert_eq!(interval(i128::MIN, 0, 0, 0).unwrap(), (i32::MIN, i32::MIN));
        assert_eq!(interval(i128::MAX, 0, 0, 0).unwrap(), (i32::MAX, i32::MAX));

        // Exact i32::MIN and i32::MAX scores round-trip cleanly.
        let min_scaled = (i32::MIN as i128) << 34;
        let max_scaled = (i32::MAX as i128) << 34;
        assert_eq!(interval(min_scaled, 0, 0, 0).unwrap(), (i32::MIN, i32::MIN));
        assert_eq!(interval(max_scaled, 0, 0, 0).unwrap(), (i32::MAX, i32::MAX));
    }

    fn run_generated_full_sort_check<const K: usize>(seed: u64) {
        let mut rng = SplitMix64(seed);
        for case in 0..120 {
            let n = K + (rng.next_u64() as usize % 20);
            let mut scores = Vec::with_capacity(n);
            let mut bands = Vec::with_capacity(n);

            for _ in 0..n {
                let score = match case % 4 {
                    0 => rng.range_i32(-20, 20), // heavy tie density
                    1 => rng.range_i32(-10_000, 10_000),
                    2 => {
                        if rng.next_u64() & 1 == 0 {
                            i32::MIN + rng.range_i32(0, 50)
                        } else {
                            i32::MAX - rng.range_i32(0, 50)
                        }
                    }
                    _ => rng.range_i32(-1_000_000, 1_000_000),
                };

                let (lo, hi) = if rng.next_u64() % 5 == 0 {
                    // Singleton band
                    (score, score)
                } else {
                    let down = rng.range_i32(0, 500);
                    let up = rng.range_i32(0, 500);
                    (score.saturating_sub(down), score.saturating_add(up))
                };
                scores.push(score);
                bands.push((lo, hi));
            }

            let mut visited = vec![false; n];
            let got = select::<K>(&bands, |id| {
                assert!(
                    bands[id].0 != bands[id].1,
                    "singleton band should not invoke callback"
                );
                assert!(!visited[id], "row {id} fetched more than once");
                visited[id] = true;
                Ok(scores[id])
            })
            .expect("generated valid instance must succeed");

            let expected = reference_top_k::<K>(&scores);
            assert_eq!(got, expected, "mismatch on K={K}, case={case}");
        }
    }

    #[test]
    fn generated_independent_full_sort_parity() {
        run_generated_full_sort_check::<1>(0x1001);
        run_generated_full_sort_check::<2>(0x2002);
        run_generated_full_sort_check::<3>(0x3003);
        run_generated_full_sort_check::<5>(0x5005);
        run_generated_full_sort_check::<8>(0x8008);
    }
}

const SPARSE_MAX_LEN: usize = 64;
const SPARSE_ONE_Q20: i32 = 1 << 20;

/// Computes Q24 routing weights from selected unbiased Q20 expert affinities.
///
/// Ranking (top-k selection) is separate from weighting: callers rank experts
/// before calling this function and pass only the selected unbiased scores.
/// Each Q20 score is rounded to Q12 via `(s as i64 + 128) >> 8`, centered by
/// the Q12 mean truncated toward zero, shifted by `>> 4` and clamped to
/// `[-512, 512]`, mapped to `u = (4 << 16) + (z << 9) + ((z * z) >> 1)`, and
/// normalized as `((u << 15) / sum_u) << 9` with no mass redistribution.
pub fn routed_q24(scores: &[i32]) -> Result<Vec<i32>, &'static str> {
    if scores.is_empty() || scores.len() > 8 {
        return Err("routed_q24 requires 1..=8 scores");
    }
    let aff: Vec<i64> = scores.iter().map(|&s| (s as i64 + 128) >> 8).collect();
    let mean = aff.iter().sum::<i64>() / (aff.len() as i64);
    let mut u = Vec::with_capacity(aff.len());
    let mut sum_u = 0i64;
    for a in aff {
        let z = ((a - mean) >> 4).clamp(-512, 512);
        let ui = (4 << 16) + (z << 9) + ((z * z) >> 1);
        sum_u += ui;
        u.push(ui);
    }
    Ok(u.into_iter()
        .map(|ui| (((ui << 15) / sum_u) << 9) as i32)
        .collect())
}

#[cfg(test)]
mod centering {
    use super::routed_q24;

    #[test]
    fn subprecision_neg() {
        assert_eq!(routed_q24(&[-1, 0]).unwrap(), [1 << 23; 2]);
        let w = routed_q24(&[-256, 0]).unwrap();
        assert_eq!(w, vec![16367 << 9, 16400 << 9]);
        assert!(w[0] < w[1] && w[0] + w[1] < (1 << 24));
    }

    #[test]
    fn six_way() {
        assert!(routed_q24(&[]).is_err() && routed_q24(&[0; 9]).is_err());
        let s = [32 << 12, 16 << 12, 0, -16 << 12, -32 << 12, -48 << 12];
        let w = routed_q24(&s).unwrap();
        assert_eq!(w.len(), 6);
        assert!(w.windows(2).all(|p| p[0] > p[1]) && w[5] > 0);
        assert!(w.iter().all(|&x| x & 0x1ff == 0));
        assert!(w.iter().map(|&x| x as i64).sum::<i64>() <= (1 << 24));
    }

    #[test]
    fn independent_q12_truncated_mean() {
        let w = routed_q24(&[-4096, -4096, -4352]).unwrap();
        assert_eq!(w, vec![10929 << 9, 10929 << 9, 10908 << 9]);
        let perturbed = routed_q24(&[-4096 + 127, -4096 - 128, -4352 + 127]).unwrap();
        assert_eq!(w, perturbed);
    }
}

/// Computes exact L2 projection of `1..=64` signed Q20 harmonic attention lag scores
/// onto the nonnegative integer simplex summing to `ONE = 1 << 20` (Q20 units).
///
/// Exactness proof sketch (for integer `total >= 1` and max-centered gaps `g_i = s_max - s_i >= 0`):
/// - Since `sum(w_i) = total` is fixed, minimizing `sum((w_i - s_i)^2)` is invariant under
///   constant shifts of `s`, so it is equivalent to minimizing `sum((w_i + g_i)^2)`.
/// - In the continuous simplex projection `x*_i = max(-g_i - tau, 0)`, the max element (`g = 0`)
///   is active with `x*_max = -tau <= total`, hence `tau >= -total`. Any index with `g_i >= total`
///   satisfies `-g_i <= -total <= tau`, so it is inactive (`w_i = 0`); clamping via
///   `s_max.saturating_sub(s_i) >= total` is exact across all `i128` inputs.
/// - Sorting candidates with `g_i < total` by ascending `g_i`, the active set `A` is the largest
///   prefix of length `k` satisfying `k * g_{k-1} < S_k`, where `S_k = total + sum_{j<k} g_j`.
/// - Let `q = S_k / k` and `r = S_k % k` (`0 <= r < k`). For any `B subset A` with `|B| = r`,
///   setting `w_i = q - g_i + 1_{i in B}` for `i in A` and `0` otherwise gives `w_i >= 0`,
///   `sum(w) = total`, and for any feasible integer perturbation `d` (`sum(d) = 0`),
///   `F(w + d) - F(w) = sum_i (d_i^2 + (2*(w_i + g_i - q) - 1)*d_i)` when `r > 0`
///   (or `sum_i (d_i^2 + 2*(w_i + g_i - q)*d_i)` when `r == 0`), where every summand is `>= 0`
///   and vanishes iff `w + d` only reassigns the `r` unit bonuses within `A`.
/// - Assigning the `r` bonuses to the `r` smallest original lag indices in `A` uniquely yields
///   the exact L2 minimizer with smallest-original-lag tie breaking.
pub fn sparse_q20(scores: &[i128]) -> Result<Vec<i32>, &'static str> {
    sparse_simplex_proj(scores, SPARSE_ONE_Q20)
}

fn sparse_simplex_proj(scores: &[i128], total: i32) -> Result<Vec<i32>, &'static str> {
    let n = scores.len();
    if n == 0 || n > SPARSE_MAX_LEN {
        return Err("sparse_q20 requires 1..=64 scores");
    }
    if total < 0 {
        return Err("simplex total must be nonnegative");
    }
    if total == 0 {
        return Ok(vec![0i32; n]);
    }

    let max_score = scores.iter().copied().max().unwrap();
    let total_i128 = i128::from(total);

    let mut candidates = [(0i64, 0usize); SPARSE_MAX_LEN];
    let mut cand_len = 0usize;
    for (idx, &s) in scores.iter().enumerate() {
        let gap = max_score.saturating_sub(s);
        if gap < total_i128 {
            candidates[cand_len] = (gap as i64, idx);
            cand_len += 1;
        }
    }

    let cands = &mut candidates[..cand_len];
    cands.sort_unstable_by_key(|&(gap, idx)| (gap, idx));

    let mut sum_with_total = i64::from(total);
    let mut active_len = 0usize;
    for (j, &(gap, _)) in cands.iter().enumerate() {
        let k = (j + 1) as i64;
        let next_sum = sum_with_total + gap;
        if k * gap < next_sum {
            sum_with_total = next_sum;
            active_len = j + 1;
        } else {
            break;
        }
    }

    let k = active_len as i64;
    let q = sum_with_total / k;
    let rem = (sum_with_total % k) as usize;

    let active = &mut cands[..active_len];
    active.sort_unstable_by_key(|&(_, idx)| idx);

    let mut out = vec![0i32; n];
    for (rank, &(gap, idx)) in active.iter().enumerate() {
        let bonus = if rank < rem { 1 } else { 0 };
        out[idx] = (q - gap + bonus) as i32;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_simplex_proj(scores: &[i128], total: i32) -> Vec<i32> {
        fn rec(
            idx: usize,
            rem: i32,
            scores: &[i128],
            cur: &mut Vec<i32>,
            best: &mut Option<(i128, Vec<i32>)>,
        ) {
            if idx + 1 == scores.len() {
                cur[idx] = rem;
                let cost: i128 = cur
                    .iter()
                    .zip(scores.iter())
                    .map(|(&w, &s)| {
                        let d = i128::from(w) - s;
                        d * d
                    })
                    .sum();
                let is_better = match best {
                    None => true,
                    Some((best_cost, best_w)) => {
                        cost < *best_cost
                            || (cost == *best_cost && cur.as_slice() > best_w.as_slice())
                    }
                };
                if is_better {
                    *best = Some((cost, cur.clone()));
                }
                return;
            }
            for w in (0..=rem).rev() {
                cur[idx] = w;
                rec(idx + 1, rem - w, scores, cur, best);
            }
        }

        let mut cur = vec![0i32; scores.len()];
        let mut best = None;
        rec(0, total, scores, &mut cur, &mut best);
        best.unwrap().1
    }

    #[test]
    fn length_validation() {
        assert!(routed_q24(&[]).is_err());
        assert!(routed_q24(&[0; 9]).is_err());
        assert!(sparse_q20(&[]).is_err());
        assert!(sparse_q20(&[0; 65]).is_err());
    }

    #[test]
    fn all_equal_cases() {
        assert_eq!(routed_q24(&[123_456]).unwrap(), vec![1 << 24]);
        // n = 3: q15 = floor(32768 / 3) = 10922; dropped remainder (2 Q15 units) preserved.
        assert_eq!(
            routed_q24(&[500_000, 500_000, 500_000]).unwrap(),
            vec![10_922 << 9; 3]
        );
        assert_eq!(
            routed_q24(&[-42, -42, -42, -42]).unwrap(),
            vec![8_192 << 9; 4]
        );

        assert_eq!(sparse_q20(&[0]).unwrap(), vec![SPARSE_ONE_Q20]);
        // 1_048_576 = 3 * 349_525 + 1; tie breaks to smallest original lag (index 0).
        assert_eq!(
            sparse_q20(&[777, 777, 777]).unwrap(),
            vec![349_526, 349_525, 349_525]
        );
        assert_eq!(sparse_q20(&[-10, -10, -10, -10]).unwrap(), vec![262_144; 4]);
    }

    #[test]
    fn saturated_scores() {
        // z = [-512, 512] -> u = [131_072, 655_360], sum_u = 786_432
        // q15 = [5461, 27306] (sum = 32767, 1 Q15 unit dropped).
        assert_eq!(
            routed_q24(&[i32::MIN, i32::MAX]).unwrap(),
            vec![5_461 << 9, 27_306 << 9]
        );
        assert_eq!(routed_q24(&[i32::MAX; 8]).unwrap(), vec![4_096 << 9; 8]);
        assert_eq!(routed_q24(&[i32::MIN; 8]).unwrap(), vec![4_096 << 9; 8]);

        assert_eq!(
            sparse_q20(&[i128::MIN, i128::MAX]).unwrap(),
            vec![0, SPARSE_ONE_Q20]
        );
        assert_eq!(
            sparse_q20(&[i128::MAX, i128::MAX - 10, i128::MIN]).unwrap(),
            vec![524_293, 524_283, 0]
        );
        assert_eq!(
            sparse_q20(&[i128::MIN, i128::MIN + 1, i128::MIN]).unwrap(),
            vec![349_525, 349_526, 349_525]
        );
    }

    #[test]
    fn offset_invariance_on_exact_grid() {
        let base_r = [-4096, 0, 8192, 12288];
        let expected_r = routed_q24(&base_r).unwrap();
        for delta in [-5_120_000, 123_392, 5_120_000] {
            let shifted: Vec<i32> = base_r.iter().map(|&s| s + delta).collect();
            assert_eq!(routed_q24(&shifted).unwrap(), expected_r);
        }

        let base_s = [-400_000i128, 100_000, 350_000, -1_200_000, 350_000];
        let expected_s = sparse_q20(&base_s).unwrap();
        for delta in [
            -10_000_000_000_000_000i128,
            987_654_321,
            10_000_000_000_000_000,
        ] {
            let shifted: Vec<i128> = base_s.iter().map(|&s| s + delta).collect();
            assert_eq!(sparse_q20(&shifted).unwrap(), expected_s);
        }
    }

    #[test]
    fn sparse_clamping_and_tie_break() {
        let one = i128::from(SPARSE_ONE_Q20);
        // Gap == ONE is inactive.
        assert_eq!(sparse_q20(&[one, 0]).unwrap(), vec![SPARSE_ONE_Q20, 0]);
        assert_eq!(sparse_q20(&[0, one]).unwrap(), vec![0, SPARSE_ONE_Q20]);

        // Gap == ONE - 1 ties between [ONE, 0] and [ONE - 1, 1]; smaller lag wins.
        assert_eq!(sparse_q20(&[one - 1, 0]).unwrap(), vec![SPARSE_ONE_Q20, 0]);
        assert_eq!(
            sparse_q20(&[0, one - 1]).unwrap(),
            vec![1, SPARSE_ONE_Q20 - 1]
        );

        // Mixed active and inactive lags.
        let out = sparse_q20(&[0, 1_000_000, 1_500_000, -500_000, 1_200_000]).unwrap();
        assert_eq!(out, vec![0, 116_192, 616_192, 0, 316_192]);
        assert_eq!(out.iter().sum::<i32>(), SPARSE_ONE_Q20);
    }

    #[test]
    fn stage3c_q15_hand_calculation() {
        // Scores in Q20: [+1.0, +0.5, 0.0, -0.5], mean = +0.25.
        // Centered Q8: z = [+192, +64, -64, -192].
        // u (Q16):
        //   u0 = 262_144 + 98_304 + 18_432 = 378_880
        //   u1 = 262_144 + 32_768 +  2_048 = 296_960
        //   u2 = 262_144 - 32_768 +  2_048 = 231_424
        //   u3 = 262_144 - 98_304 + 18_432 = 182_272
        //   sum_u = 1_089_536
        // floor((u_i << 15) / sum_u) = [11_394, 8_931, 6_960, 5_481] (sum = 32_766).
        let scores = [1_048_576, 524_288, 0, -524_288];
        let out = routed_q24(&scores).unwrap();
        let expected_q15 = [11_394, 8_931, 6_960, 5_481];
        assert_eq!(
            out,
            expected_q15.iter().map(|&q| q << 9).collect::<Vec<i32>>()
        );
        assert_eq!(out.iter().map(|&w| w >> 9).sum::<i32>(), 32_766);
    }

    #[test]
    fn sparse_matches_independent_brute_force() {
        let fixed_cases: &[&[i128]] = &[
            &[0],
            &[5, 5],
            &[10, 10, 11],
            &[11, 10, 10],
            &[-3, 0, 2, -3],
            &[0, 1, 2, 3, 4],
            &[4, 4, 2, 0, -5],
            &[-10, -10, -10, -10],
        ];
        for &scores in fixed_cases {
            for total in 0..=8 {
                let got = sparse_simplex_proj(scores, total).unwrap();
                let expected = brute_force_simplex_proj(scores, total);
                assert_eq!(got, expected, "scores={scores:?} total={total}");
                assert_eq!(got.iter().sum::<i32>(), total);
            }
        }

        // Deterministic LCG sweep across small dimensions and totals.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let n = ((state >> 60) as usize % 4) + 1;
            let total = ((state >> 52) as i32 & 7) + 1;
            let mut scores = Vec::with_capacity(n);
            for _ in 0..n {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let v = ((state >> 48) as i128 % 17) - 8;
                scores.push(v);
            }
            let got = sparse_simplex_proj(&scores, total).unwrap();
            let expected = brute_force_simplex_proj(&scores, total);
            assert_eq!(got, expected, "scores={scores:?} total={total}");
        }
    }
}

use crate::qwen_transfer::phase::{Lift, PhasedWindow};

/// Combine 1 to 64 chronological entries using signed phase and radial scores.
/// Uses current-first lag order and rounds the weighted sum once, with ties
/// toward positive infinity. The output gate belongs to the receiving layer.
pub fn mix<const P: usize, const V: usize>(
    window: &PhasedWindow<P, V>,
    query: &Lift<P>,
) -> Result<[i32; V], &'static str> {
    if !(1..=64).contains(&window.len()) {
        return Err("need 1..=64 entries");
    }
    let mut scores = Vec::with_capacity(window.len());
    window.visit(query, |_, score, _| scores.push(score))?;
    let weights = sparse_q20(&scores)?;
    if weights.len() != scores.len() {
        return Err("weight count mismatch");
    }
    let mut acc = [0i128; V];
    let mut idx = 0usize;
    let mut err = None;
    window.visit(query, |_lag, _score, values| {
        if err.is_some() || idx >= weights.len() {
            return;
        }
        let w = i128::from(weights[idx]);
        idx += 1;
        for (slot, &val) in acc.iter_mut().zip(values.iter()) {
            match w
                .checked_mul(i128::from(val))
                .and_then(|p| slot.checked_add(p))
            {
                Some(sum) => *slot = sum,
                None => {
                    err = Some("weighted sum overflow");
                    break;
                }
            }
        }
    })?;
    if let Some(msg) = err {
        return Err(msg);
    }
    if idx != weights.len() {
        return Err("window visit mismatch");
    }
    let mut out = [0i32; V];
    for (dst, &sum) in out.iter_mut().zip(acc.iter()) {
        let rounded = sum.checked_add(1i128 << 19).ok_or("rounding overflow")? >> 20;
        *dst = i32::try_from(rounded).map_err(|_| "mixed value out of i32 range")?;
    }
    Ok(out)
}

#[cfg(test)]
mod mixture {
    use super::*;

    const Q30: i32 = 1 << 30;
    const R: i64 = 1 << 28;

    fn lift(real: i32, imag: i32, radius: i64) -> Lift<1> {
        Lift {
            real: [real << 22],
            imag: [imag << 22],
            fixed: [0],
            radius,
        }
    }

    #[test]
    fn overlong_window_is_rejected() {
        let mut w = PhasedWindow::new([(Q30, 0)], 65).unwrap();
        let key = lift(1, 0, R);
        for i in 0..65 {
            w.push(key, [i]).unwrap();
        }
        assert!(mix(&w, &key).is_err());
    }

    #[test]
    fn empty_and_extrema() {
        let mut w: PhasedWindow<1, 2> = PhasedWindow::new([(Q30, 0)], 4).unwrap();
        let q = lift(1, 0, R);
        assert!(mix(&w, &q).is_err());
        w.push(q, [i32::MAX, i32::MIN]).unwrap();
        assert_eq!(mix(&w, &q).unwrap(), [i32::MAX, i32::MIN]);
        w.push(q, [i32::MAX, i32::MIN]).unwrap();
        assert_eq!(mix(&w, &q).unwrap(), [i32::MAX, i32::MIN]);
    }

    #[test]
    fn mirrored_rotations_flip_sign() {
        let mut pos: PhasedWindow<1, 1> = PhasedWindow::new([(0, Q30)], 4).unwrap();
        let mut neg: PhasedWindow<1, 1> = PhasedWindow::new([(0, -Q30)], 4).unwrap();
        for w in [&mut pos, &mut neg] {
            w.push(lift(1, 0, R), [1000]).unwrap();
            w.push(lift(1, 0, R), [-1000]).unwrap();
        }
        let q = lift(0, 1, R);
        assert_eq!(mix(&pos, &q).unwrap(), [1000]);
        assert_eq!(mix(&neg, &q).unwrap(), [-1000]);
    }

    #[test]
    fn distinct_lags_and_radius() {
        let mut w: PhasedWindow<1, 1> = PhasedWindow::new([(0, Q30)], 4).unwrap();
        for v in [300, 200, 100, 0] {
            w.push(lift(1, 0, R), [v]).unwrap();
        }
        let rs: Vec<i32> = [(1, 0), (0, 1), (-1, 0), (0, -1)]
            .into_iter()
            .map(|(r, i)| mix(&w, &lift(r, i, R)).unwrap()[0])
            .collect();
        assert_eq!(rs, [0, 100, 200, 300]);
        let mut a: PhasedWindow<1, 1> = PhasedWindow::new([(Q30, 0)], 4).unwrap();
        let mut b: PhasedWindow<1, 1> = PhasedWindow::new([(Q30, 0)], 4).unwrap();
        a.push(lift(1, 0, R * 4), [0]).unwrap();
        a.push(lift(1, 0, R), [1000]).unwrap();
        b.push(lift(1, 0, R), [0]).unwrap();
        b.push(lift(1, 0, R * 4), [1000]).unwrap();
        assert_eq!(mix(&a, &lift(1, 0, R)).unwrap(), [875]);
        assert_eq!(mix(&b, &lift(1, 0, R)).unwrap(), [125]);
    }
}
