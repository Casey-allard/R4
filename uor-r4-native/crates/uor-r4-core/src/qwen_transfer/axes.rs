//! Fixed correspondence between paired donor and native directions.

/// Matched orthonormal frames. Column order and orientation must be fixed
/// independently of the observations being fitted. Each frame is formed
/// in that order, with no permutation or sign search.
pub struct Axes {
    qd: Vec<Vec<f64>>,
    qn: Vec<Vec<f64>>,
    donor_dim: usize,
    native_dim: usize,
}
fn dot(a: &[f64], b: &[f64]) -> Result<f64, &'static str> {
    let mut s = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            return Err("nonfinite input");
        }
        s += x * y;
        if !s.is_finite() {
            return Err("nonfinite arithmetic");
        }
    }
    Ok(s)
}
fn norm(v: &[f64]) -> Result<f64, &'static str> {
    if !v.iter().all(|x| x.is_finite()) {
        return Err("nonfinite input");
    }
    let scale = v.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    if scale == 0.0 {
        return Ok(0.0);
    }
    let n = scale * v.iter().map(|x| (x / scale).powi(2)).sum::<f64>().sqrt();
    if n.is_normal() {
        Ok(n)
    } else {
        Err("unusable norm")
    }
}
fn thin_qr(cols: &[Vec<f64>], tol: f64) -> Result<(Vec<Vec<f64>>, usize), &'static str> {
    let dim = cols.first().map_or(0, Vec::len);
    if dim == 0 || cols.len() > dim {
        return Err("invalid dimensions");
    }
    let mut qs: Vec<Vec<f64>> = Vec::with_capacity(cols.len());
    for col in cols {
        if col.len() != dim {
            return Err("mismatched column width");
        }
        let orig = norm(col)?;
        if orig <= 0.0 {
            return Err("zero column");
        }
        let mut v = col.clone();
        for _ in 0..3 {
            for q in &qs {
                let h = dot(&v, q)?;
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= h * qi;
                    if !vi.is_finite() {
                        return Err("nonfinite arithmetic");
                    }
                }
            }
        }
        let res = norm(&v)?;
        // Reorthogonalization cannot make residuals at roundoff scale
        // into reliable new directions. Compare relatively to avoid underflow.
        let floor = tol.max(8.0 * f64::EPSILON * dim as f64);
        if res / orig <= floor {
            return Err("rank degeneracy");
        }
        for vi in &mut v {
            *vi /= res;
            if !vi.is_finite() {
                return Err("nonfinite arithmetic");
            }
        }
        qs.push(v);
    }
    Ok((qs, dim))
}
impl Axes {
    /// Build both frames from corresponding columns. Reject rank loss at
    /// the requested relative tolerance or at the numerical precision floor.
    pub fn new(donor: &[Vec<f64>], native: &[Vec<f64>], tol: f64) -> Result<Self, &'static str> {
        if donor.is_empty() || donor.len() > 64 || donor.len() != native.len() {
            return Err("invalid column count");
        }
        if !tol.is_finite() || tol <= 0.0 || tol >= 1.0 {
            return Err("invalid tolerance");
        }
        let (qd, donor_dim) = thin_qr(donor, tol)?;
        let (qn, native_dim) = thin_qr(native, tol)?;
        Ok(Self {
            qd,
            qn,
            donor_dim,
            native_dim,
        })
    }
    pub(super) fn delta(
        &self,
        donor: &[f64],
        parent: &[f64],
        units: f64,
    ) -> Result<Vec<f64>, &'static str> {
        if !units.is_finite() || units <= 0.0 {
            return Err("invalid units");
        }
        if donor.len() != self.donor_dim || parent.len() != self.native_dim {
            return Err("dimension mismatch");
        }
        if donor.iter().any(|x| !x.is_finite()) || parent.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite input");
        }
        let mut d = vec![0.0; self.native_dim];
        for (qd, qn) in self.qd.iter().zip(&self.qn) {
            let coeff = units * dot(qd, donor)? - dot(qn, parent)?;
            if !coeff.is_finite() {
                return Err("nonfinite arithmetic");
            }
            for (di, &qni) in d.iter_mut().zip(qn) {
                *di += coeff * qni;
                if !di.is_finite() {
                    return Err("nonfinite arithmetic");
                }
            }
        }
        Ok(d)
    }
    /// Transfer donor coordinates using a positive donor-to-native unit factor.
    /// Donor components outside the supplied span are discarded. The native
    /// orthogonal complement is preserved in this target only.
    pub fn target(
        &self,
        donor: &[f64],
        parent: &[f64],
        units: f64,
    ) -> Result<Vec<f64>, &'static str> {
        let d = self.delta(donor, parent, units)?;
        parent
            .iter()
            .zip(d)
            .map(|(&p, di)| {
                let v = p + di;
                if v.is_finite() {
                    Ok(v)
                } else {
                    Err("nonfinite arithmetic")
                }
            })
            .collect()
    }
    /// Return each native coordinate's signed perturbations and desired
    /// displacement. The perturbations can also move outside the target span.
    pub fn residual_rows(
        &self,
        donor: &[f64],
        parent: &[f64],
        changed: &[Vec<f64>],
        units: f64,
    ) -> Result<Vec<(Vec<f64>, f64)>, &'static str> {
        if changed.is_empty() {
            return Err("empty changed");
        }
        for c in changed {
            if c.len() != self.native_dim {
                return Err("changed dimension mismatch");
            }
            if c.iter().any(|x| !x.is_finite()) {
                return Err("nonfinite changed");
            }
        }
        let d = self.delta(donor, parent, units)?;
        let mut rows = Vec::with_capacity(self.native_dim);
        for r in 0..self.native_dim {
            if !(parent[r] + d[r]).is_finite() {
                return Err("nonfinite arithmetic");
            }
            let mut row = Vec::with_capacity(changed.len());
            for c in changed {
                let diff = c[r] - parent[r];
                if !diff.is_finite() {
                    return Err("nonfinite arithmetic");
                }
                row.push(diff);
            }
            rows.push((row, d[r]));
        }
        Ok(rows)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn approx(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-11, "{} != {}", a, b);
    }
    #[test]
    fn rejects_invalid_and_degenerate() {
        let e: &[Vec<f64>] = &[];
        let tiny = f64::from_bits(1);
        assert!(Axes::new(&[vec![tiny]], &[vec![1.0]], 1e-6).is_err());
        let close = [vec![1.0, 0.0], vec![1.0, f64::EPSILON]];
        assert!(Axes::new(&close, &close, tiny).is_err());
        let small = [vec![1e-200, 0.0]];
        assert!(Axes::new(&small, &small, 1e-6).is_ok());
        let (u, v) = (vec![1.0, 2.0], vec![3.0, -1.0]);
        assert!(Axes::new(e, e, 1e-6).is_err());
        assert!(Axes::new(&[vec![]], &[vec![]], 1e-6).is_err());
        assert!(Axes::new(&[u.clone()], &[u.clone(), v.clone()], 1e-6).is_err());
        assert!(Axes::new(&[u.clone(), vec![1.0]], &[u.clone(), v.clone()], 1e-6).is_err());
        assert!(Axes::new(&[vec![0.0, 0.0]], &[u.clone()], 1e-6).is_err());
        assert!(Axes::new(&[u.clone(), u.clone()], &[u.clone(), v.clone()], 1e-6).is_err());
        assert!(Axes::new(
            &[u.clone(), vec![-1.0, -2.0]],
            &[u.clone(), v.clone()],
            1e-6
        )
        .is_err());
        assert!(Axes::new(&[vec![f64::NAN, 1.0]], &[u.clone()], 1e-6).is_err());
        assert!(Axes::new(&[u.clone()], &[u.clone()], 0.0).is_err());
        assert!(Axes::new(&[u.clone()], &[u.clone()], 1.0).is_err());
        assert!(Axes::new(&[u.clone()], &[u.clone()], f64::NAN).is_err());
        let ax = Axes::new(&[u], &[vec![1.0, 0.0, 0.0]], 1e-6).unwrap();
        assert!(ax.target(&[1.0], &[0.0; 3], 1.0).is_err());
        assert!(ax.target(&[1.0, 0.0], &[0.0; 2], 1.0).is_err());
        assert!(ax.target(&[1.0, 0.0], &[0.0; 3], 0.0).is_err());
        assert!(ax.target(&[f64::NAN, 0.0], &[0.0; 3], 1.0).is_err());
        assert!(ax.target(&[f64::MAX, 0.0], &[0.0; 3], 3.0).is_err());
        assert!(ax.residual_rows(&[1.0, 0.0], &[0.0; 3], e, 1.0).is_err());
        assert!(ax
            .residual_rows(&[1.0, 0.0], &[0.0; 3], &[vec![0.0; 2]], 1.0)
            .is_err());
        assert!(ax
            .residual_rows(&[1.0, 0.0], &[0.0; 3], &[vec![f64::NAN, 0.0, 0.0]], 1.0)
            .is_err());
    }
    #[test]
    fn rescale_rotate_complement_sign_and_dims() {
        let (o0, o1) = ([0.6, 0.8, 0.0, 0.0], [0.0, 0.0, 0.8, -0.6]);
        let (e2, e3) = ([-0.8, 0.6, 0.0, 0.0], [0.0, 0.0, 0.6, 0.8]);
        let map = |d: &[f64], s: f64| -> Vec<f64> {
            (0..4).map(|i| s * (d[0] * o0[i] + d[1] * o1[i])).collect()
        };
        let (d0, d1, s) = (vec![1.0, 2.0], vec![-1.0, 3.0], 2.5);
        let ax = Axes::new(&[d0.clone(), d1.clone()], &[map(&d0, s), map(&d1, s)], 1e-6).unwrap();
        let (dx, parent) = ([2.0, -1.0], [1.0, 2.0, 3.0, 4.0]);
        let t = ax.target(&dx, &parent, s).unwrap();
        approx(dot(&t, &o0).unwrap(), s * dx[0]);
        approx(dot(&t, &o1).unwrap(), s * dx[1]);
        approx(dot(&t, &e2).unwrap(), dot(&parent, &e2).unwrap());
        approx(dot(&t, &e3).unwrap(), dot(&parent, &e3).unwrap());
        let ch = vec![vec![1.5, 2.0, 2.5, 4.0], vec![1.0, 3.0, 3.0, 3.5]];
        let rows = ax.residual_rows(&dx, &parent, &ch, s).unwrap();
        assert_eq!(rows.len(), 4);
        for r in 0..4 {
            approx(rows[r].0[0], ch[0][r] - parent[r]);
            approx(rows[r].0[1], ch[1][r] - parent[r]);
            approx(rows[r].1, t[r] - parent[r]);
        }
        let inv = Axes::new(
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
            &[vec![-1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
            1e-6,
        )
        .unwrap();
        let ti = inv.target(&[3.0, 4.0], &[0.0, 0.0, 5.0], 2.0).unwrap();
        approx(ti[0], -6.0);
        approx(ti[1], 8.0);
        approx(ti[2], 5.0);
        let b64: Vec<Vec<f64>> = (0..64)
            .map(|i| {
                let mut r = vec![0.0; 64];
                r[i] = 1.0;
                r
            })
            .collect();
        assert!(Axes::new(&b64, &b64, 1e-6).is_ok());
        let mut b65 = b64;
        b65.push(vec![0.0; 64]);
        assert!(Axes::new(&b65, &b65, 1e-6).is_err());
    }
}
