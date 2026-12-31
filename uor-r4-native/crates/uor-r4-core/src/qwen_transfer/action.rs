use super::axes::Axes;
use super::{Boundary, PairedFit};

/// Native Q, K and V rows in their original integer units.
pub type Native = [Vec<i32>; 3];
/// Corresponding donor rows in the independently fixed donor frames.
pub type Donor = [Vec<f64>; 3];

const DIMS: [usize; 3] = [512, 512, 2048];
const EDGES: [(usize, usize); 4] = [(1, 0), (3, 2), (2, 0), (3, 1)];

impl PairedFit {
    /// Accumulate a quartet in fixed order (--, -+, +-, ++), first by history
    /// and then by instruction. Each direction is one shared perturbation.
    /// Positive unit factors convert donor coordinates into native ticks.
    ///
    /// For each Q/K/V family, contrast moments include four edge differences
    /// and half the signed interaction (+--+). Level moments use the four
    /// individual rows. The solver protects aggregate errors only. It cannot
    /// guarantee preservation of an individual history or a packed result.
    /// Invalid inputs and overflowing moments leave the fit unchanged.
    pub fn add_actions(
        &mut self,
        role: Boundary,
        axes: [&Axes; 3],
        units: [f64; 3],
        parent: &[Native; 4],
        donor: &[Donor; 4],
        changed: &[[Native; 4]],
    ) -> Result<(), &'static str> {
        let w = self.width;
        if w == 0 || w > 64 || self.stats.len() != 12 {
            return Err("invalid fit state");
        }
        if changed.len() != w {
            return Err("changed width mismatch");
        }
        let mut stats = self.stats.clone();
        let mut x = vec![0.0; w];
        let role_base = (role as usize) * 6;
        for k in 0..3 {
            let d = DIMS[k];
            if !units[k].is_finite() || units[k] <= 0.0 {
                return Err("invalid units");
            }
            let mut p: [Vec<f64>; 4] = Default::default();
            let mut res: [Vec<f64>; 4] = Default::default();
            for q in 0..4 {
                if parent[q][k].len() != d || changed.iter().any(|c| c[q][k].len() != d) {
                    return Err("native length mismatch");
                }
                if !donor[q][k].iter().all(|v| v.is_finite()) {
                    return Err("non-finite donor");
                }
                p[q] = parent[q][k].iter().copied().map(f64::from).collect();
                res[q] = axes[k].delta(&donor[q][k], &p[q], units[k])?;
            }
            let dlt = |dir: &[Native; 4], q: usize, i: usize| f64::from(dir[q][k][i]) - p[q][i];
            let (c_bin, l_bin) = (role_base + k * 2, role_base + k * 2 + 1);
            for q in 0..4 {
                for i in 0..d {
                    for (j, dir) in changed.iter().enumerate() {
                        x[j] = dlt(dir, q, i);
                    }
                    stats[l_bin].add(&x, res[q][i]);
                }
            }
            for (hi, lo) in EDGES {
                for i in 0..d {
                    let r = res[hi][i] - res[lo][i];
                    if !r.is_finite() {
                        return Err("non-finite contrast");
                    }
                    for (j, dir) in changed.iter().enumerate() {
                        x[j] = dlt(dir, hi, i) - dlt(dir, lo, i);
                    }
                    stats[c_bin].add(&x, r);
                }
            }
            for i in 0..d {
                let r = 0.5 * (res[0][i] - res[1][i] - res[2][i] + res[3][i]);
                if !r.is_finite() {
                    return Err("non-finite contrast");
                }
                for (j, dir) in changed.iter().enumerate() {
                    x[j] =
                        0.5 * (dlt(dir, 0, i) - dlt(dir, 1, i) - dlt(dir, 2, i) + dlt(dir, 3, i));
                }
                stats[c_bin].add(&x, r);
            }
        }
        if stats
            .iter()
            .any(|m| !m.energy.is_finite() || m.gram.iter().chain(&m.rhs).any(|v| !v.is_finite()))
        {
            return Err("nonfinite action moments");
        }
        self.stats = stats;
        self.seen[role as usize] = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn unit_axes() -> [Axes; 3] {
        std::array::from_fn(|k| {
            let mut e = vec![0.0; DIMS[k]];
            e[0] = 1.0;
            Axes::new(&[vec![1.0]], &[e], 1e-6).unwrap()
        })
    }
    fn quartet(v: [i32; 4], bg: i32) -> [Native; 4] {
        std::array::from_fn(|q| {
            std::array::from_fn(|k| {
                let mut a = vec![0; DIMS[k]];
                a[0] = v[q];
                a[1] = bg;
                a
            })
        })
    }
    fn donor_q(v: [f64; 4]) -> [Donor; 4] {
        std::array::from_fn(|q| std::array::from_fn(|_| vec![v[q]]))
    }
    #[test]
    fn pure_signed_interaction_and_swapped_sign() {
        let axes = unit_axes();
        let ax = [&axes[0], &axes[1], &axes[2]];
        let parent = quartet([0, 0, 0, 0], 10);
        let changed = [quartet([2, -2, -2, 2], 10)];
        let pos = donor_q([6.0, -6.0, -6.0, 6.0]);
        let neg = donor_q([-6.0, 6.0, 6.0, -6.0]);
        let mut fit = PairedFit::new(1).unwrap();
        fit.add_actions(Boundary::User, ax, [1.0; 3], &parent, &pos, &changed)
            .unwrap();
        fit.add_actions(Boundary::Assistant, ax, [1.0; 3], &parent, &neg, &changed)
            .unwrap();
        assert_eq!(fit.seen, [true, true]);
        for k in 0..3 {
            let (uc, ul) = (&fit.stats[k * 2], &fit.stats[k * 2 + 1]);
            let (ac, al) = (&fit.stats[6 + k * 2], &fit.stats[6 + k * 2 + 1]);
            assert!((uc.gram[0] - 80.0).abs() < 1e-9 && (uc.rhs[0] - 240.0).abs() < 1e-9);
            assert!((ul.gram[0] - 16.0).abs() < 1e-9 && (ul.rhs[0] - 48.0).abs() < 1e-9);
            assert!((ac.gram[0] - 80.0).abs() < 1e-9 && (ac.rhs[0] + 240.0).abs() < 1e-9);
            assert!((al.gram[0] - 16.0).abs() < 1e-9 && (al.rhs[0] + 48.0).abs() < 1e-9);
            assert!((uc.energy - 720.0).abs() < 1e-9 && (ac.energy - 720.0).abs() < 1e-9);
        }
        let incompatible = fit.solve_joint(1e-6, 0.5).unwrap();
        assert_eq!(incompatible.weights, vec![0.0]);
        assert_eq!(incompatible.improvement, 0.0);
        for (target, sign) in [(&pos, 1.0), (&neg, -1.0)] {
            let mut compatible = PairedFit::new(1).unwrap();
            for role in [Boundary::User, Boundary::Assistant] {
                compatible
                    .add_actions(role, ax, [1.0; 3], &parent, target, &changed)
                    .unwrap();
            }
            let result = compatible.solve_joint(1e-6, 0.5).unwrap();
            assert!(result.weights[0] * sign > 0.0 && result.weights[0].abs() <= 0.5);
            assert!(result.improvement > 0.0 && result.gains.iter().all(|&v| v > 0.0));
        }
    }
    #[test]
    fn failed_late_width_untouched() {
        let axes = unit_axes();
        let ax = [&axes[0], &axes[1], &axes[2]];
        let parent = quartet([0, 0, 0, 0], 0);
        let donor = donor_q([1.0, -1.0, -1.0, 1.0]);
        let ok = [quartet([1, -1, -1, 1], 0), quartet([2, -2, -2, 2], 0)];
        let mut fit = PairedFit::new(2).unwrap();
        fit.add_actions(Boundary::User, ax, [1.0; 3], &parent, &donor, &ok)
            .unwrap();
        let (seen0, stats0) = (fit.seen, fit.stats.clone());
        let mut bad_c = ok.clone();
        bad_c[1][3][2].pop();
        assert!(fit
            .add_actions(Boundary::Assistant, ax, [1.0; 3], &parent, &donor, &bad_c)
            .is_err());
        let mut bad_d = donor.clone();
        bad_d[3][2].push(0.0);
        assert!(fit
            .add_actions(Boundary::Assistant, ax, [1.0; 3], &parent, &bad_d, &ok)
            .is_err());
        assert!(fit
            .add_actions(Boundary::Assistant, ax, [1.0; 3], &parent, &donor, &ok[..1])
            .is_err());
        let mut overflow = donor.clone();
        // The final value residual is finite but its square is not.
        overflow[3][2][0] = 1e200;
        assert!(fit
            .add_actions(Boundary::Assistant, ax, [1.0; 3], &parent, &overflow, &ok)
            .is_err());
        assert_eq!(fit.seen, seen0);
        for (a, b) in fit.stats.iter().zip(&stats0) {
            assert_eq!((&a.gram, &a.rhs, a.energy), (&b.gram, &b.rhs, b.energy));
        }
    }
}
