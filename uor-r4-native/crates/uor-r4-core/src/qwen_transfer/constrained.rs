//! Offline conversion when the pre-expert state itself changes.
//! Each donor target is fixed before the student is evaluated. Constrain
//! the joint weight proposal using all paired and absolute responses.

use super::{Boundary, Moments, Pair, PairedFit, System};
use crate::model::LearnedBlock;
use crate::qwen_transfer::CHANNELS;

/// Donor-only comparison carrier, independent of the current native exit.
/// Keep offset and radial gain for subsequent conversion. The carrier is
/// for the next centered consumer only. It need not be reachable by the
/// current expert. Its frame still needs independent validation.
pub struct DonorTarget {
    pub carrier: Vec<i32>,
    pub mean: f64,
    pub rms: f64,
}

impl DonorTarget {
    /// Pass the complete learned mixer read in the chosen native frame.
    /// Unit RMS in Q8 gives both histories a common comparison scale.
    pub fn from_read(read: &[f64]) -> Result<Self, &'static str> {
        if read.len() != CHANNELS {
            return Err("invalid donor width");
        }
        let mean = read.iter().sum::<f64>() / CHANNELS as f64;
        let rms = (read.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / CHANNELS as f64).sqrt();
        if !rms.is_finite() || rms <= 0. {
            return Err("invalid centered donor read");
        }
        let carrier = read
            .iter()
            .map(|x| ((x - mean) / rms * 256.).round() as i32)
            .collect();
        Ok(Self { carrier, mean, rms })
    }
}

/// One upstream fit with no student-derived target and no single-ray step.
/// The supplied donor reads must already be in the same chosen frame.
pub struct DonorFit(PairedFit);

impl DonorFit {
    pub fn new(width: usize) -> Result<Self, &'static str> {
        Ok(Self(PairedFit::new(width)?))
    }

    /// Return the targets with their original gain and offset to the caller.
    pub fn add(
        &mut self,
        block: &LearnedBlock,
        boundary: Boundary,
        parent: Pair<'_>,
        donor: [&[f64]; 2],
        perturbed: &[Pair<'_>],
    ) -> Result<[DonorTarget; 2], &'static str> {
        let a = DonorTarget::from_read(donor[0])?;
        let b = DonorTarget::from_read(donor[1])?;
        self.0
            .add(block, boundary, parent, [&a.carrier, &b.carrier], perturbed)?;
        Ok([a, b])
    }

    pub fn solve(&self, ridge: f64, radius: f64) -> Result<JointFit, &'static str> {
        self.0.solve_joint(ridge, radius)
    }
}

/// Improvement is relative to the original weights in the linear response
/// model. The objective sums normalized paired gains minus the ridge cost.
/// Zero coefficients with a large gap mean the search is unresolved.
#[derive(Debug)]
pub struct JointFit {
    pub weights: Vec<f64>,
    pub improvement: f64,
    /// Upper bound on remaining objective improvement up to FP64 error.
    /// A small inversion is reported at the bound consistency tolerance.
    pub gap: f64,
    /// Raw squared error removed in user then assistant order. Each role
    /// has Q, K, V, each with paired difference followed by absolute level.
    pub gains: [f64; 12],
    /// Families that would regress at the unconstrained ridge solution.
    pub violated: [bool; 12],
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Moments {
    // The tangent to x'Gx - 2b'x <= 0 gives a necessary half-space
    // (Gx - b)'w <= x'Gx / 2. If b=0, every feasible w has Gw=0.
    fn support(&self, x: &[f64], curvature: f64) -> (Vec<f64>, f64) {
        let n = x.len();
        let mut a = vec![0.; n];
        for i in 0..n {
            a[i] -= self.rhs[i];
            for j in 0..=i {
                let g = self.gram[i * n + j];
                a[i] += g * x[j];
                if j != i {
                    a[j] += g * x[i];
                }
            }
        }
        let d = if self.rhs.iter().all(|b| *b == 0.) {
            0.
        } else {
            curvature * 0.5
        };
        (a, d)
    }
}

struct Cut {
    normal: Vec<f64>,
    inverse: Vec<f64>,
    limit: f64,
    lambda: f64,
}

impl Cut {
    fn new(sys: &System, a: Vec<f64>, d: f64) -> Result<Self, &'static str> {
        let z = sys.inverse(&a)?;
        let norm = dot(&a, &z).sqrt();
        if !norm.is_finite() || norm <= 0. || !d.is_finite() || d < 0. {
            return Err("unstable response constraint");
        }
        Ok(Self {
            normal: a.iter().map(|x| x / norm).collect(),
            inverse: z.iter().map(|x| x / norm).collect(),
            limit: d / norm,
            lambda: 0.,
        })
    }

    // H is the objective Hessian divided by two. Normals are scaled
    // so a'H^-1 a = 1. This is exact coordinate minimization in the dual.
    fn project(&mut self, x: &mut [f64]) {
        let next = (self.lambda + dot(&self.normal, x) - self.limit).max(0.);
        for (v, z) in x.iter_mut().zip(&self.inverse) {
            *v -= (next - self.lambda) * z;
        }
        self.lambda = next;
    }

    // Parallel supports can trap mass on an older, weaker bound. Optimize
    // an exchange of nonnegative dual weight while holding its sum fixed.
    // For coincident normals the objective along the exchange is linear.
    fn exchange(&mut self, dest: &mut Cut, x: &mut [f64]) {
        let slope = (dot(&dest.normal, x) - dest.limit) - (dot(&self.normal, x) - self.limit);
        if self.lambda == 0. || slope <= 0. {
            return;
        }
        let mut curvature = 0.;
        for j in 0..x.len() {
            curvature += (dest.normal[j] - self.normal[j]) * (dest.inverse[j] - self.inverse[j]);
        }
        let step = if curvature > 0. {
            self.lambda.min(slope / curvature)
        } else {
            self.lambda
        };
        for (j, v) in x.iter_mut().enumerate() {
            *v -= step * (dest.inverse[j] - self.inverse[j]);
        }
        self.lambda -= step;
        dest.lambda += step;
    }
}

impl PairedFit {
    /// Optimize across the full supplied span. No absolute or paired
    /// family may regress. The L1 radius is in original coefficient units.
    /// Each inner iteration uses the accumulated moments only. No replay.
    /// Validate the result after packing and full integer rerouting.
    pub fn solve_joint(&self, ridge: f64, radius: f64) -> Result<JointFit, &'static str> {
        let sys = self.system(ridge, radius)?;
        let mut x = sys.inverse(&sys.b)?;
        let mut cuts = Vec::<Cut>::new();
        let mut best = JointFit {
            weights: vec![0.; self.width],
            improvement: 0.,
            gap: 0.,
            gains: [0.; 12],
            violated: [false; 12],
        };
        let mut upper = dot(&sys.b, &x);
        if !upper.is_finite() || upper < 0. {
            return Err("invalid response bound");
        }

        // Every support contains the full convex feasible set. Exact
        // solution of an individual relaxation is unnecessary for a bound.
        for iteration in 0..96 {
            let old = cuts.len();
            let l1 = x.iter().map(|v| v.abs()).sum::<f64>();
            let mut scale = 1f64;
            if l1 > radius {
                let sign = x
                    .iter()
                    .map(|v| if *v == 0. { 0. } else { v.signum() })
                    .collect();
                cuts.push(Cut::new(&sys, sign, radius)?);
                scale = radius / l1;
            }
            for (i, m) in self.stats.iter().enumerate() {
                let (a, c) = m.along(&x);
                if !a.is_finite() || !c.is_finite() || c < 0. {
                    return Err("invalid quadratic response");
                }
                if c > 2. * a {
                    best.violated[i] |= iteration == 0;
                    let (normal, d) = m.support(&x, c);
                    cuts.push(Cut::new(&sys, normal, d)?);
                    scale = if a > 0. { scale.min(2. * a / c) } else { 0. };
                }
            }
            // Feasible lower bound. Keep the best primal point even when
            // the dual search has not converged by the work limit.
            if scale > 0. {
                if scale < 1. {
                    scale *= 1. - 1e-12;
                }
                let w: Vec<_> = x.iter().map(|v| scale * v).collect();
                let gains = std::array::from_fn(|i| {
                    let (a, c) = self.stats[i].along(&w);
                    2. * a - c
                });
                let gain = self
                    .stats
                    .iter()
                    .enumerate()
                    .step_by(2)
                    .filter(|(_, m)| m.energy > 0.)
                    .map(|(i, m)| gains[i] / m.energy)
                    .sum::<f64>()
                    - ridge * dot(&w, &w);
                if gain > best.improvement
                    && gains.iter().all(|g| g.is_finite() && *g >= 0.)
                    && w.iter().map(|v| v.abs()).sum::<f64>() <= radius
                {
                    best.weights = w;
                    best.improvement = gain;
                    best.gains = gains;
                }
            }
            if upper - best.improvement <= 1e-10 * (1. + upper) {
                break;
            }
            let (active, added) = cuts.split_at_mut(old);
            for dest in added {
                for src in active.iter_mut() {
                    src.exchange(dest, &mut x);
                }
            }
            for _ in 0..16 {
                for cut in &mut cuts {
                    cut.project(&mut x);
                }
            }
            cuts.retain(|c| c.lambda > 0.);
            // For any nonnegative multipliers and cuts a'w <= d,
            // r'H^-1 r + 2 sum(lambda*d) bounds the maximized gain,
            // with r = b - sum(lambda*a). Rebuild to avoid update drift.
            let mut r = sys.b.clone();
            let mut add = 0.;
            for cut in &cuts {
                add += 2. * cut.lambda * cut.limit;
                for (v, a) in r.iter_mut().zip(&cut.normal) {
                    *v -= cut.lambda * a;
                }
            }
            x = sys.inverse(&r)?;
            let bound = dot(&r, &x) + add;
            if !bound.is_finite() || bound < 0. {
                return Err("unstable joint response bound");
            }
            upper = upper.min(bound);
        }
        if best.improvement > upper + 1e-8 * (1. + upper) {
            return Err("inconsistent joint response bounds");
        }
        best.gap = if upper < best.improvement {
            1e-8 * (1. + upper)
        } else {
            upper - best.improvement
        };
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_axes() -> PairedFit {
        let mut fit = PairedFit::new(2).unwrap();
        fit.seen = [true, true];
        for m in fit.stats.iter_mut().step_by(2) {
            m.add(&[1., 0.], 1.);
            m.add(&[0., 1.], 1.);
        }
        fit
    }

    #[test]
    fn fixed_carrier_preserves_sign_and_keeps_gain() {
        let v: Vec<_> = (0..CHANNELS)
            .map(|i| if i % 2 == 0 { 5. } else { -1. })
            .collect();
        let a = DonorTarget::from_read(&v).unwrap();
        let shifted: Vec<_> = v.iter().map(|x| 7. - 4. * x).collect();
        let b = DonorTarget::from_read(&shifted).unwrap();
        assert_eq!((a.mean, a.rms, b.mean, b.rms), (2., 3., -1., 12.));
        assert_eq!(&a.carrier[..2], &[256, -256]);
        assert!(a.carrier.iter().zip(b.carrier).all(|(x, y)| *x == -y));
        assert!(DonorTarget::from_read(&v[1..]).is_err());
        assert!(DonorTarget::from_read(&[0.; CHANNELS]).is_err());
        assert!(DonorTarget::from_read(&[f64::INFINITY; CHANNELS]).is_err());
    }

    #[test]
    fn vetoed_ray_has_a_joint_solution() {
        let mut f = two_axes();
        // Maximize 6(x+y)-6(x²+y²). The protected level requires
        // x²+y² <= 2(y-x), a disk centered at (-1,1).
        f.stats[1].add(&[1., 0.], -1.);
        f.stats[1].add(&[0., 1.], 1.);
        assert!(f.solve(3., 1.).unwrap().is_none());
        let s = f.solve_joint(3., 1.).unwrap();
        let scale = (2.0f64 / 2.5).sqrt();
        let (x, y) = (-1. + 1.5 * scale, 1. - 0.5 * scale);
        let expected = 6. * (x + y - x * x - y * y);
        assert!(s.violated[1]);
        assert!(s.gains.iter().all(|g| *g >= 0.));
        assert!(s.gains.iter().step_by(2).all(|g| *g > 0.));
        assert!(s.improvement <= expected + 1e-11 && expected <= s.improvement + s.gap + 1e-11);
        assert!(s.gap < 1e-6, "{s:?}");
        assert!((s.weights[0] - x).abs() + (s.weights[1] - y).abs() < 1e-4);
    }

    #[test]
    fn l1_constraint_respects_anisotropic_curvature() {
        let mut f = two_axes();
        for m in f.stats.iter_mut().step_by(2) {
            // At ridge 2, H=diag(5,8), b=(3,3). At radius 1/2,
            // 5x=8y with x+y=1/2.
            m.add(&[0., 1.], 0.);
        }
        let s = f.solve_joint(2., 0.5).unwrap();
        assert!(s.weights.iter().map(|v| v.abs()).sum::<f64>() <= 0.5);
        assert!((s.weights[0] - 4. / 13.).abs() < 1e-8 && (s.weights[1] - 2.5 / 13.).abs() < 1e-8);
        assert!(s.gap < 1e-8);
    }

    #[test]
    fn exact_family_can_require_a_null_direction() {
        let mut f = two_axes();
        f.stats[11].add(&[1., 0.], 0.);
        let s = f.solve_joint(1., 1.).unwrap();
        assert_eq!(s.weights, vec![0., 0.75]);
        assert!(s.gap < 1e-9);
        f.stats[11].add(&[0., 1.], 0.);
        let s = f.solve_joint(1., 1.).unwrap();
        assert_eq!(s.weights, vec![0.; 2]);
        assert!(s.gap < 1e-9);
    }

    #[test]
    fn singular_and_missing_inputs() {
        let mut f = PairedFit::new(1).unwrap();
        assert!(f.solve_joint(0.1, 1.).is_err());
        f.seen = [true, true];
        assert!(f.solve_joint(0.1, 1.1).is_err());
        assert!(f.solve_joint(0., 1.).is_err());
        let z = f.solve_joint(0.1, 1.).unwrap();
        assert_eq!((z.improvement, z.gap), (0., 0.));
        f.stats[0].add(&[1.], 1.);
        f.stats[2].add(&[1.], -2.);
        let veto = f.solve_joint(1., 1.).unwrap();
        assert_eq!(veto.improvement, 0.);
        assert!(veto.gap < 1e-9);
    }
}
