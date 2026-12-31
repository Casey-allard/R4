//! Offline sparse feature builder and sample-space multioutput ridge solver.
//!
//! Maps six live pair routes into physical coordinate space and fits
//! multioutput ridge weights via Cholesky factorization without building
//! an input-square matrix or full dense weight matrix.

const LIVE_ROUTES: usize = 6;
const SLOTS_PER_ROLE: usize = 120;
const LANE_WIDTH: usize = 64;
const PHYSICAL_DIM: usize = 2 * SLOTS_PER_ROLE * LANE_WIDTH;
const MAX_GAIN: u32 = 32_768;
const MAX_WEIGHT: i32 = 32_768;
const MAX_SAMPLES: usize = 1_024;
const MAX_OUTPUTS: usize = 2_048;
const INV_TWO_POW_48: f64 = 1.0 / ((1_u64 << 48) as f64);

/// Accumulates six live pair routes into 240 by 64 physical coordinates.
///
/// Each route adds `base * w * z / 2^48` to base slot `idx[0]` and
/// `delta * w * z / 2^48` to delta slot `120 + idx[1]`. Slots are never
/// merged before applying route codes. Models local native tick changes
/// for `g * trunc(q * decoded / 8)` edits only with no integer parity claim
/// because production rounds each route before mixing.
pub fn features(
    routes: &[([usize; 2], i32, [i8; 64], [i8; 64])],
    base: u32,
    delta: u32,
) -> Result<Vec<f64>, &'static str> {
    if routes.len() != LIVE_ROUTES {
        return Err("expected exactly six live routes");
    }
    if base > MAX_GAIN || delta > MAX_GAIN {
        return Err("gain out of Q15 range");
    }
    let mut out = vec![0.0_f64; PHYSICAL_DIM];
    for route in routes {
        let ([base_idx, delta_idx], w) = (route.0, route.1);
        if base_idx >= SLOTS_PER_ROLE || delta_idx >= SLOTS_PER_ROLE {
            return Err("route slot index out of range");
        }
        if !(0..=MAX_WEIGHT).contains(&w) {
            return Err("route weight out of range");
        }
        let b_scale = (i64::from(base) * i64::from(w)) as f64 * INV_TWO_POW_48;
        let d_scale = (i64::from(delta) * i64::from(w)) as f64 * INV_TWO_POW_48;
        let (b_off, d_off) = (
            base_idx * LANE_WIDTH,
            (SLOTS_PER_ROLE + delta_idx) * LANE_WIDTH,
        );
        for lane in 0..LANE_WIDTH {
            let (b, d) = (route.2[lane], route.3[lane]);
            if !(0..=7).contains(&b) {
                return Err("base code out of range");
            }
            if !(-7..=7).contains(&d) {
                return Err("delta code out of range");
            }
            out[b_off + lane] += b_scale * f64::from(b);
            out[d_off + lane] += d_scale * f64::from(d);
        }
    }
    Ok(out)
}

/// Dual-space multioutput ridge solver storing sparse inputs and solved duals.
///
/// Solves `(X X^T + ridge I) A = Y` once via Cholesky factorization and exposes
/// tiled rows of `W = X^T A` without building a full coefficient matrix. Callers
/// can stack pair differences against desired minus current contrasts alongside
/// pair means against zero to protect levels, or fit dense anchor maps directly.
#[derive(Debug, Clone)]
pub struct DualFit {
    x_sparse: Vec<Vec<(usize, f64)>>,
    dual: Vec<Vec<f64>>,
    input_dim: usize,
    output_dim: usize,
    ridge: f64,
}

impl DualFit {
    /// Fits `W = X^T (X X^T + ridge I)^-1 Y` in sample space via Cholesky.
    pub fn new(rows: &[Vec<f64>], targets: &[Vec<f64>], ridge: f64) -> Result<Self, &'static str> {
        if !ridge.is_finite() || ridge <= 0.0 {
            return Err("ridge must be finite and positive");
        }
        let n = rows.len();
        if n == 0 || n > MAX_SAMPLES || n != targets.len() {
            return Err("invalid or mismatched sample count");
        }
        let (input_dim, output_dim) = (rows[0].len(), targets[0].len());
        if input_dim == 0 || input_dim > PHYSICAL_DIM {
            return Err("input dimension out of range");
        }
        if output_dim == 0 || output_dim > MAX_OUTPUTS {
            return Err("output dimension out of range");
        }
        let mut x_sparse = Vec::with_capacity(n);
        for row in rows {
            if row.len() != input_dim {
                return Err("ragged input matrix");
            }
            let mut entries = Vec::new();
            for (col, &val) in row.iter().enumerate() {
                if !val.is_finite() {
                    return Err("nonfinite input value");
                }
                if val != 0.0 {
                    entries.push((col, val));
                }
            }
            x_sparse.push(entries);
        }
        for target in targets {
            if target.len() != output_dim {
                return Err("ragged target matrix");
            }
            if !target.iter().all(|v| v.is_finite()) {
                return Err("nonfinite target value");
            }
        }
        let mut gram = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let dot = if x_sparse[i].len() <= x_sparse[j].len() {
                    sparse_dot(&x_sparse[i], &rows[j])
                } else {
                    sparse_dot(&x_sparse[j], &rows[i])
                };
                if !dot.is_finite() {
                    return Err("nonfinite gram inner product");
                }
                gram[i * n + j] = dot;
            }
            gram[i * n + i] += ridge;
            if !gram[i * n + i].is_finite() {
                return Err("nonfinite gram diagonal");
            }
        }
        cholesky_in_place(&mut gram, n)?;
        let dual = cholesky_solve(&gram, targets, n, output_dim)?;
        Ok(Self {
            x_sparse,
            dual,
            input_dim,
            output_dim,
            ridge,
        })
    }

    /// Evaluates `x W` using sparse stored sample rows and solved dual weights.
    pub fn predict(&self, x: &[f64]) -> Result<Vec<f64>, &'static str> {
        if x.len() != self.input_dim {
            return Err("input vector length mismatch");
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err("nonfinite query input");
        }
        let mut out = vec![0.0_f64; self.output_dim];
        for (row, dual_row) in self.x_sparse.iter().zip(self.dual.iter()) {
            let k = sparse_dot(row, x);
            if !k.is_finite() {
                return Err("nonfinite prediction kernel");
            }
            if k != 0.0 {
                for (acc, &a) in out.iter_mut().zip(dual_row.iter()) {
                    *acc += k * a;
                }
            }
        }
        if !out.iter().all(|v| v.is_finite()) {
            return Err("nonfinite prediction output");
        }
        Ok(out)
    }

    /// Returns `count` consecutive input rows of `W = X^T A` starting at `start`.

    pub fn coefficients(&self, start: usize, count: usize) -> Result<Vec<Vec<f64>>, &'static str> {
        if count == 0 {
            return Err("coefficient count must be positive");
        }
        let end = start
            .checked_add(count)
            .filter(|&e| e <= self.input_dim)
            .ok_or("coefficient range out of bounds")?;
        let mut out = vec![vec![0.0_f64; self.output_dim]; count];
        for (row, dual_row) in self.x_sparse.iter().zip(self.dual.iter()) {
            let pos = row.partition_point(|&(c, _)| c < start);
            for &(col, val) in &row[pos..] {
                if col >= end {
                    break;
                }
                let dst = &mut out[col - start];
                for (acc, &a) in dst.iter_mut().zip(dual_row.iter()) {
                    let next = *acc + val * a;
                    if !next.is_finite() {
                        return Err("non-finite coefficient accumulation");
                    }
                    *acc = next;
                }
            }
        }
        Ok(out)
    }

    /// Returns the diagonal of `X^T X + ridge I`.
    pub fn importance(&self) -> Result<Vec<f64>, &'static str> {
        if !self.ridge.is_finite() {
            return Err("non-finite ridge value");
        }
        let mut diag = vec![self.ridge; self.input_dim];
        for row in &self.x_sparse {
            for &(col, val) in row {
                let next = diag[col] + val * val;
                if !next.is_finite() {
                    return Err("non-finite importance accumulation");
                }
                diag[col] = next;
            }
        }
        Ok(diag)
    }
}

fn sparse_dot(lhs: &[(usize, f64)], rhs: &[f64]) -> f64 {
    lhs.iter().fold(0.0_f64, |a, &(c, v)| a + v * rhs[c])
}

fn cholesky_in_place(a: &mut [f64], n: usize) -> Result<(), &'static str> {
    if n == 0 || n.checked_mul(n) != Some(a.len()) {
        return Err("invalid matrix size");
    }
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            if !sum.is_finite() {
                return Err("nonfinite gram entry");
            }
            for k in 0..j {
                sum -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err("gram matrix is not positive definite");
                }
                a[i * n + i] = sum.sqrt();
            } else {
                let val = sum / a[j * n + j];
                if !val.is_finite() {
                    return Err("nonfinite cholesky factor");
                }
                a[i * n + j] = val;
            }
        }
    }
    Ok(())
}

fn cholesky_solve(
    l: &[f64],
    targets: &[Vec<f64>],
    n: usize,
    m: usize,
) -> Result<Vec<Vec<f64>>, &'static str> {
    let mut z = targets.to_vec();
    for i in 0..n {
        let (head, tail) = z.split_at_mut(i);
        let zi = &mut tail[0];
        for (k, zk) in head.iter().enumerate() {
            let lik = l[i * n + k];
            if lik != 0.0 {
                for o in 0..m {
                    zi[o] -= lik * zk[o];
                }
            }
        }
        let d = l[i * n + i];
        for v in zi.iter_mut() {
            *v /= d;
            if !v.is_finite() {
                return Err("nonfinite forward solve");
            }
        }
    }
    for i in (0..n).rev() {
        let (head, tail) = z.split_at_mut(i);
        let zi = &mut tail[0];
        let d = l[i * n + i];
        for v in zi.iter_mut() {
            *v /= d;
            if !v.is_finite() {
                return Err("nonfinite back solve");
            }
        }
        for (k, zk) in head.iter_mut().enumerate() {
            let lik = l[i * n + k];
            if lik != 0.0 {
                for o in 0..m {
                    zk[o] -= lik * zi[o];
                }
            }
        }
    }
    Ok(z)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-12, "left {} right {}", a, b);
    }

    #[test]
    fn overlapping_routes_signed_cancellation() {
        let (mut b0, mut d0, mut b1, mut d1, mut b2, mut b3, mut d3, z) = (
            [0_i8; 64], [0_i8; 64], [0_i8; 64], [0_i8; 64], [0_i8; 64], [0_i8; 64], [0_i8; 64],
            [0_i8; 64],
        );
        b0[0] = 2;
        d0[1] = 6;
        d0[2] = 5;
        b1[0] = 4;
        d1[1] = -3;
        d1[2] = -2;
        b2[0] = 5;
        b3[63] = 7;
        d3[63] = -7;
        let routes = [
            ([3, 5], 8_192, b0, d0),
            ([7, 5], 16_384, b1, d1),
            ([3, 9], 4_096, b2, z),
            ([119, 119], 2_048, b3, d3),
            ([1, 2], 1_536, z, z),
            ([4, 6], 512, z, z),
        ];
        assert_eq!(routes.iter().map(|r| r.1).sum::<i32>(), MAX_WEIGHT);
        let f = features(&routes, 8_192, 4_096).unwrap();
        assert_eq!(f.len(), PHYSICAL_DIM);
        approx(
            f[3 * 64],
            8_192.0 * (8_192.0 * 2.0 + 4_096.0 * 5.0) * INV_TWO_POW_48,
        );
        approx(f[7 * 64], 8_192.0 * 16_384.0 * 4.0 * INV_TWO_POW_48);
        assert_eq!(f[(120 + 5) * 64 + 1], 0.0);
        approx(
            f[(120 + 5) * 64 + 2],
            4_096.0 * (8_192.0 * 5.0 - 16_384.0 * 2.0) * INV_TWO_POW_48,
        );
        approx(f[119 * 64 + 63], 8_192.0 * 2_048.0 * 7.0 * INV_TWO_POW_48);
        approx(f[239 * 64 + 63], -4_096.0 * 2_048.0 * 7.0 * INV_TWO_POW_48);
        assert_eq!(f[0], 0.0);
    }

    #[test]
    fn malformed_inputs_rejected() {
        let ok = [([0, 0], 0, [0_i8; 64], [0_i8; 64]); 6];
        assert!(features(&ok[..5], 1, 1).is_err() && features(&[ok[0]; 7], 1, 1).is_err());
        assert!(features(&ok, 32_769, 1).is_err() && features(&ok, 1, 32_769).is_err());
        let bad = |f: fn(&mut ([usize; 2], i32, [i8; 64], [i8; 64]))| {
            let mut r = ok;
            f(&mut r[0]);
            assert!(features(&r, 1, 1).is_err());
        };
        bad(|r| r.0[0] = 120);
        bad(|r| r.0[1] = 120);
        bad(|r| r.1 = -1);
        bad(|r| r.1 = 32_769);
        bad(|r| r.2[0] = -1);
        bad(|r| r.2[0] = 8);
        bad(|r| r.3[0] = -8);
        bad(|r| r.3[0] = 8);
        assert!(
            DualFit::new(&[], &[], 1.0).is_err()
                && DualFit::new(&[vec![1.0]], &[vec![1.0], vec![2.0]], 1.0).is_err()
        );
        assert!(DualFit::new(&[vec![1.0], vec![1.0, 2.0]], &[vec![1.0], vec![1.0]], 1.0).is_err());
        assert!(DualFit::new(&[vec![1.0], vec![2.0]], &[vec![1.0], vec![1.0, 2.0]], 1.0).is_err());
        assert!(
            DualFit::new(&[vec![]], &[vec![1.0]], 1.0).is_err()
                && DualFit::new(&[vec![1.0]], &[vec![]], 1.0).is_err()
        );
        assert!(
            DualFit::new(&[vec![f64::NAN]], &[vec![1.0]], 1.0).is_err()
                && DualFit::new(&[vec![1.0]], &[vec![f64::INFINITY]], 1.0).is_err()
        );
        assert!(
            DualFit::new(&[vec![1.0]], &[vec![1.0]], 0.0).is_err()
                && DualFit::new(&[vec![1.0]], &[vec![1.0]], -1.0).is_err()
        );
        assert!(
            DualFit::new(&[vec![1.0]], &[vec![1.0]], f64::NAN).is_err()
                && DualFit::new(&[vec![1.0]], &[vec![1.0]], f64::INFINITY).is_err()
        );
        assert!(DualFit::new(&vec![vec![1.0]; 1025], &vec![vec![1.0]; 1025], 1.0).is_err());
        assert!(
            DualFit::new(&[vec![0.0; PHYSICAL_DIM + 1]], &[vec![1.0]], 1.0).is_err()
                && DualFit::new(&[vec![1.0]], &[vec![0.0; MAX_OUTPUTS + 1]], 1.0).is_err()
        );
        let fit = DualFit::new(&[vec![1.0, 2.0]], &[vec![3.0]], 1.0).unwrap();
        assert!(fit.predict(&[1.0]).is_err() && fit.predict(&[1.0, f64::NAN]).is_err());
        assert!(
            fit.coefficients(0, 0).is_err()
                && fit.coefficients(2, 1).is_err()
                && fit.coefficients(usize::MAX, 1).is_err()
        );
    }

    #[test]
    fn analytic_correlated_pair_fit_with_mean_protection() {
        let (xl, xr) = ([2.0, 1.0, 0.0], [0.0, -1.0, 0.0]);
        let x_diff: Vec<f64> = (0..3).map(|i| xl[i] - xr[i]).collect();
        let x_mean: Vec<f64> = (0..3).map(|i| 0.5 * (xl[i] + xr[i])).collect();
        let y_diff = vec![9.0 - 2.0, -11.0 - 3.0];
        let fit = DualFit::new(
            &[x_diff.clone(), x_mean.clone()],
            &[y_diff.clone(), vec![0.0, 0.0]],
            1.0,
        )
        .unwrap();
        let w = fit.coefficients(0, 3).unwrap();
        approx(w[0][0], 1.0);
        approx(w[0][1], -2.0);
        approx(w[1][0], 2.0);
        approx(w[1][1], -4.0);
        assert_eq!(w[2], vec![0.0, 0.0]);
        let (p_diff, p_mean) = (fit.predict(&x_diff).unwrap(), fit.predict(&x_mean).unwrap());
        approx(p_diff[0], 6.0);
        approx(p_diff[1], -12.0);
        approx(p_mean[0], 1.0);
        approx(p_mean[1], -2.0);
        let unguarded = DualFit::new(&[x_diff], &[y_diff], 1.0).unwrap();
        assert!(p_mean[0].abs() < unguarded.predict(&x_mean).unwrap()[0].abs());
        let imp = fit.importance().unwrap();
        approx(imp[0], 6.0);
        approx(imp[1], 5.0);
        approx(imp[2], 1.0);
    }

    #[test]
    fn row_col_indexing_and_tiling() {
        let fit = DualFit::new(
            &[vec![2.0, 0.0, 1.0, 0.0], vec![0.0, 2.0, 0.0, 0.0]],
            &[vec![6.0, -12.0], vec![15.0, 20.0]],
            1.0,
        )
        .unwrap();
        let mid = fit.coefficients(1, 2).unwrap();
        approx(mid[0][0], 6.0);
        approx(mid[0][1], 8.0);
        approx(mid[1][0], 1.0);
        approx(mid[1][1], -2.0);
        assert_eq!(fit.coefficients(3, 1).unwrap(), vec![vec![0.0, 0.0]]);
        let pred = fit.predict(&[1.0, 2.0, 3.0, 9.0]).unwrap();
        approx(pred[0], 17.0);
        approx(pred[1], 6.0);
    }

    #[test]
    fn duplicate_singular_and_invalid_matrix() {
        let fit = DualFit::new(
            &[vec![1.0, 2.0], vec![1.0, 2.0]],
            &[vec![2.0], vec![8.0]],
            2.0,
        )
        .unwrap();
        let w = fit.coefficients(0, 2).unwrap();
        approx(w[0][0], 5.0 / 6.0);
        approx(w[1][0], 5.0 / 3.0);
        let zfit = DualFit::new(
            &[vec![0.0, 0.0], vec![0.0, 0.0]],
            &[vec![1.0], vec![-1.0]],
            0.5,
        )
        .unwrap();
        assert_eq!(zfit.predict(&[3.0, -4.0]).unwrap(), vec![0.0]);
        assert_eq!(zfit.importance().unwrap(), vec![0.5, 0.5]);
        assert!(DualFit::new(&[vec![1e200]], &[vec![1.0]], 1.0).is_err());
        assert!(DualFit::new(&[vec![1.0], vec![1.0]], &[vec![1.0], vec![2.0]], 1e-30).is_err());
        assert!(
            cholesky_in_place(&mut [1.0, 2.0, 2.0, 1.0], 2).is_err()
                && cholesky_in_place(&mut [0.0], 1).is_err()
        );
    }
}
