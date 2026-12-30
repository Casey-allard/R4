//! Offline targets at the exit of a native expert block. No model mutation.
//!
//! The read must already be in an independently justified native frame.
//! This solver cannot establish that correspondence. Its feasible set allows
//! independent adjustments to each coordinate, a relaxation of what shared
//! harmonic weights, selected routes and integer gains can actually produce.

use super::CHANNELS;

const LIMIT: i32 = 512;
const EPS: f64 = 64.0;

/// Keep the original donor read alongside this result. Mean and radius are
/// removed for this particular consumer, not for the rest of the conversion.
pub struct Reachable {
    /// Minimum change to the combined expert output for each rounded exit.
    /// Includes any cost of getting out of saturation.
    pub delta: Vec<i64>,
    pub exit: Vec<i32>,
    /// Correlation before rounding and an upper bound on the possible
    /// improvement in that continuous objective (up to FP64 roundoff).
    pub score: f64,
    pub gap: f64,
}

fn exit(n: i32, o: i32) -> i32 {
    (n + o.clamp(-LIMIT, LIMIT)).clamp(-32767, 32767)
}

fn correction(n: i32, o: i32, want: i32) -> i64 {
    if exit(n, o) == want {
        0
    } else {
        i64::from(want - n) - i64::from(o)
    }
}

/// Return the optimal offset and half the derivative in scale after
/// minimizing over offset. The residual sum is monotone in the offset.
fn profile(y: &[f64], n: &[i32], s: f64) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (&v, &base) in y.iter().zip(n) {
        let t = v - s * f64::from(base);
        lo = lo.min(t);
        hi = hi.max(t);
    }
    let width = s * f64::from(LIMIT);
    let mut b = (lo + hi) * 0.5;
    for _ in 0..52 {
        let mut sum = 0.;
        for (&v, &base) in y.iter().zip(n) {
            let t = v - (b + s * f64::from(base));
            sum += t - t.clamp(-width, width);
        }
        if sum == 0. {
            break;
        }
        if sum > 0. {
            lo = b;
        } else {
            hi = b;
        }
        b = (lo + hi) * 0.5;
    }
    let mut grad = EPS * s * y.len() as f64;
    for (&v, &base) in y.iter().zip(n) {
        let t = v - (b + s * f64::from(base));
        let r = t - t.clamp(-width, width);
        let endpoint = if r > 0. { base + LIMIT } else { base - LIMIT };
        grad -= r * f64::from(endpoint);
    }
    (b, grad)
}

/// Target the direction entering the next centered RMS operation. Supply
/// the normalized expert input n, the *total* expert output o (shared plus
/// routed, before clipping), and the signed donor read in the same frame.
///
/// For centered unit-RMS y and C removing the mean, maximize
/// <y,h> / (||y|| sqrt(||Ch||² + 64 D)) over reachable exits h.
/// For positive alignment this is equivalent to minimizing
/// ||y - b - s h||² + 64 D s² over s >= 0 and scalar b. Substitute u = s h.
/// Each u_i is bounded by s times the exit endpoints, so the problem is
/// convex. At fixed b,s project each coordinate onto its interval.
/// The offset removes the mean. Unit RMS bounds s by 1/sqrt(64).
///
/// The continuous optimum precedes integer rounding and INT4 encoding.
/// Always check the rounded exit with the real consumer before fitting.
pub fn reachable(n: &[i32], o: &[i32], read: &[f64]) -> Result<Reachable, &'static str> {
    if [n.len(), o.len(), read.len()] != [CHANNELS; 3]
        || n.iter().any(|&x| !(-2048..=2047).contains(&x))
    {
        return Err("invalid native expert state");
    }
    if !read.iter().all(|x| x.is_finite()) {
        return Err("nonfinite read");
    }
    let d = CHANNELS as f64;
    let mean = read.iter().sum::<f64>() / d;
    let rms = (read.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d).sqrt();
    if !rms.is_finite() || rms == 0. || read.iter().all(|v| *v == read[0]) {
        return Err("no finite donor direction");
    }
    let mut y: Vec<_> = read.iter().map(|&v| (v - mean) / rms).collect();
    let drift = y.iter().sum::<f64>() / d;
    for v in &mut y {
        *v -= drift;
    }
    let yn = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !yn.is_finite() || yn == 0. {
        return Err("degenerate direction");
    }
    for v in &mut y {
        *v *= d.sqrt() / yn;
    }
    // Native n is in [-2048,2047]. The outer clamp is therefore inactive.
    if profile(&y, n, 0.).1 >= 0. {
        return Err("no positively aligned exit");
    }
    let (mut lo, mut hi) = (0., EPS.sqrt().recip());
    for _ in 0..52 {
        let s = (lo + hi) * 0.5;
        if profile(&y, n, s).1 < 0. {
            lo = s;
        } else {
            hi = s;
        }
    }
    let scale = (lo + hi) * 0.5;
    let b = profile(&y, n, scale).0;
    let h: Vec<_> = y
        .iter()
        .zip(n)
        .map(|(&v, &base)| {
            ((v - b) / scale).clamp(f64::from(base - LIMIT), f64::from(base + LIMIT))
        })
        .collect();
    let avg = h.iter().sum::<f64>() / d;
    let den = EPS * d + h.iter().map(|v| (v - avg).powi(2)).sum::<f64>();
    let dot = y.iter().zip(&h).map(|(a, v)| a * (v - avg)).sum::<f64>();
    let score = dot / (d * den).sqrt();
    // The tangent plane underestimates the stabilized norm everywhere.
    // Maximize its resulting linear score residual over the box, then
    // divide by the smallest possible denominator to bound the score gap.
    let mut gap = 0.;
    let mut rounded = Vec::with_capacity(CHANNELS);
    let mut delta = Vec::with_capacity(CHANNELS);
    for i in 0..CHANNELS {
        let g = y[i] - (dot / den) * (h[i] - avg);
        let end = if g > 0. { n[i] + LIMIT } else { n[i] - LIMIT };
        gap += g * (f64::from(end) - h[i]);
        let want = h[i].round() as i32;
        rounded.push(want);
        delta.push(correction(n[i], o[i], want));
    }
    gap /= d * EPS.sqrt();
    if !score.is_finite() || score <= 0. || !gap.is_finite() || gap > 1e-8 {
        return Err("uncertified directional projection");
    }
    Ok(Reachable {
        delta,
        exit: rounded,
        score,
        gap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn positive_scale_and_offset_leave_the_direction_unchanged() {
        let n = [0; CHANNELS];
        let mut o = [0; CHANNELS];
        o[0] = 2048;
        o[1] = i32::MAX;
        let mut read = [1.; CHANNELS];
        read[1..].iter_mut().step_by(2).for_each(|x| *x = -1.);
        let r = reachable(&n, &o, &read).unwrap();
        let z = reachable(&n, &o, &read.map(|x| 17. + 3. * x)).unwrap();
        assert_eq!(r.exit, z.exit);
        assert_eq!(&r.exit[..2], &[512, -512]);
        assert_eq!(&r.delta[..2], &[0, -512 - i64::from(i32::MAX)]);
        let best = 512. / (512f64.powi(2) + EPS).sqrt();
        assert!((best - r.score).abs() < 1e-12 && r.gap < 1e-10);
    }
    #[test]
    fn nonsymmetric_box_respects_the_actual_total_and_bounds() {
        let n: Vec<_> = (0..CHANNELS)
            .map(|i| (i * 293 % 4096) as i32 - 2048)
            .collect();
        let o: Vec<_> = (0..CHANNELS)
            .map(|i| (i * 19 % 2457) as i32 - 1200)
            .collect();
        let y: Vec<_> = (0..CHANNELS).map(|i| (i * 127 % 83) as f64).collect();
        let r = reachable(&n, &o, &y).unwrap();
        assert!(r.gap < 1e-8);
        for i in 0..CHANNELS {
            let new = i64::from(o[i]) + r.delta[i];
            assert_eq!(exit(n[i], new.try_into().unwrap()), r.exit[i]);
            if r.delta[i] != 0 {
                assert_ne!(
                    exit(n[i], (new - r.delta[i].signum()).try_into().unwrap()),
                    r.exit[i]
                );
            }
        }
        assert!(reachable(&n, &o, &[1.; CHANNELS]).is_err());
        assert!(reachable(&n, &o, &[f64::NAN; CHANNELS]).is_err());
        assert!(reachable(&n, &o[..1], &y).is_err());
        let opposed: Vec<_> = n.iter().map(|&x| -f64::from(x)).collect();
        assert!(reachable(&n, &o, &opposed).is_err());
    }
}
