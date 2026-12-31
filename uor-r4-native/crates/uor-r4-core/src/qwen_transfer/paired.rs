//! Offline fit of shared weight directions measured at the first native consumer.
//!
//! A pair is two different histories at the same role and causal boundary.
//! Supply parent and perturbed carriers after the expert and residual clamps.
//! Each direction is one fixed signed perturbation across all histories.
//! A fixed donor target in the native frame may be outside the current
//! expert's reachable set.
//! No per-prompt coefficients or activations are retained.

use super::consumer::{consume, Projection};
use crate::model::LearnedBlock;

pub type Pair<'a> = [&'a [i32]; 2];

#[derive(Clone, Copy)]
pub enum Boundary {
    User,
    Assistant,
}

#[derive(Clone)]
struct Moments {
    gram: Vec<f64>,
    rhs: Vec<f64>,
    energy: f64,
}

impl Moments {
    fn add(&mut self, x: &[f64], r: f64) {
        self.energy += r * r;
        for (i, &a) in x.iter().enumerate() {
            self.rhs[i] += a * r;
            for (j, &b) in x[..=i].iter().enumerate() {
                self.gram[i * x.len() + j] += a * b;
            }
        }
    }

    // Change in squared error for step t along w is t²*curvature - 2t*alignment.
    fn along(&self, w: &[f64]) -> (f64, f64) {
        let mut curvature = 0.;
        let mut alignment = 0.;
        for (i, &a) in w.iter().enumerate() {
            alignment += a * self.rhs[i];
            let row = &self.gram[i * w.len()..];
            curvature += a * a * row[i];
            for j in 0..i {
                curvature += 2. * a * w[j] * row[j];
            }
        }
        (alignment, curvature)
    }
}

fn project(block: &LearnedBlock, pair: Pair<'_>) -> Result<[Projection; 2], &'static str> {
    Ok([consume(block, pair[0])?, consume(block, pair[1])?])
}

fn read(p: &Projection, index: usize) -> &[i32] {
    match index {
        0 => &p.q,
        1 => &p.k,
        _ => &p.v,
    }
}

/// One fit over both role boundaries. Memory grows quadratically with the
/// number of independent weight directions and is constant in prompt count.
#[derive(Clone)]
pub struct PairedFit {
    width: usize,
    seen: [bool; 2],
    // Two boundaries × three projections × (difference, absolute level).
    stats: Vec<Moments>,
}

impl PairedFit {
    /// For a compact set of shared directions, up to 64 per solve.
    pub fn new(width: usize) -> Result<Self, &'static str> {
        if !(1..=64).contains(&width) {
            return Err("invalid direction count");
        }
        let empty = Moments {
            gram: vec![0.; width * width],
            rhs: vec![0.; width],
            energy: 0.,
        };
        Ok(Self {
            width,
            seen: [false; 2],
            stats: vec![empty; 12],
        })
    }

    /// One calibration pair. The two target exits and each perturbed pair
    /// must follow the same history order as the original. No partial update
    /// if any exit or matrix is invalid.
    pub fn add(
        &mut self,
        block: &LearnedBlock,
        boundary: Boundary,
        parent: Pair<'_>,
        target: Pair<'_>,
        perturbed: &[Pair<'_>],
    ) -> Result<(), &'static str> {
        if perturbed.len() != self.width {
            return Err("changed direction count");
        }
        let base = project(block, parent)?;
        let goal = project(block, target)?;
        let columns = perturbed
            .iter()
            .map(|pair| project(block, *pair))
            .collect::<Result<Vec<_>, _>>()?;
        let role = boundary as usize;
        let mut a = vec![0.; self.width];
        let mut b = vec![0.; self.width];
        for k in 0..3 {
            let index = role * 6 + 2 * k;
            for j in 0..read(&base[0], k).len() {
                let effect = |p: &[Projection; 2], i: usize| {
                    f64::from(read(&p[i], k)[j]) - f64::from(read(&base[i], k)[j])
                };
                let (r, s) = (effect(&goal, 0), effect(&goal, 1));
                for (i, p) in columns.iter().enumerate() {
                    a[i] = effect(p, 0);
                    b[i] = effect(p, 1);
                }
                self.stats[index + 1].add(&a, r);
                self.stats[index + 1].add(&b, s);
                for i in 0..self.width {
                    a[i] -= b[i];
                }
                self.stats[index].add(&a, r - s);
            }
        }
        self.seen[role] = true;
        Ok(())
    }

    fn system(&self, ridge: f64, radius: f64) -> Result<System, &'static str> {
        if self.seen != [true, true] {
            return Err("missing calibration boundary");
        }
        if !ridge.is_finite() || ridge <= 0. || !radius.is_finite() || radius <= 0. || radius > 1. {
            return Err("invalid ridge or radius");
        }
        let n = self.width;
        let mut l = vec![0.; n * n];
        let mut w = vec![0.; n];
        for m in self.stats.iter().step_by(2) {
            if m.energy == 0. {
                continue;
            }
            for (a, b) in l.iter_mut().zip(&m.gram) {
                *a += b / m.energy;
            }
            for (a, b) in w.iter_mut().zip(&m.rhs) {
                *a += b / m.energy;
            }
        }
        // Lower Cholesky factor of the regularized paired objective.
        for i in 0..n {
            l[i * n + i] += ridge;
            for j in 0..=i {
                let mut v = l[i * n + j];
                for k in 0..j {
                    v -= l[i * n + k] * l[j * n + k];
                }
                if !v.is_finite() || (i == j && v <= 0.) {
                    return Err("unstable response system");
                }
                l[i * n + j] = if i == j { v.sqrt() } else { v / l[j * n + j] };
            }
        }
        Ok(System { l, b: w })
    }

    /// Fit paired differences with equal weight per role and Q/K/V family.
    /// Each family is normalized by its starting squared error. Absolute
    /// levels constrain the step but cannot buy improvement in the objective.
    ///
    /// The result is one signed coefficient per supplied weight direction.
    /// The caller sets a positive ridge and an L1 radius in perturbation units
    /// based on the valid local range. None means no useful step found along
    /// the fitted ray. Secants predict changes only locally. Repack, reroute
    /// and recompute the actual integer responses before accepting any step.
    pub fn solve(&self, ridge: f64, radius: f64) -> Result<Option<Vec<f64>>, &'static str> {
        let system = self.system(ridge, radius)?;
        let mut w = system.inverse(&system.b)?;
        let norm = w.iter().map(|v| v.abs()).sum::<f64>();
        if !norm.is_finite() {
            return Err("nonfinite response coefficients");
        }
        if norm == 0. {
            return Ok(None);
        }
        let mut step = 1f64.min(radius / norm);
        for m in &self.stats {
            let (a, c) = m.along(&w);
            if !a.is_finite() || !c.is_finite() {
                return Err("nonfinite response metric");
            }
            if c < 0. || a < 0. {
                return Ok(None);
            }
            // The per-family minimum is a/c. This also avoids
            // the zero-gain 2a/c step at the far end of the interval.
            if c > 0. {
                step = step.min(a / c);
            }
        }
        if step <= 0. {
            return Ok(None);
        }
        for v in &mut w {
            *v *= step;
        }
        let mut gain = false;
        for (i, m) in self.stats.iter().enumerate() {
            let (a, c) = m.along(&w);
            if !a.is_finite() || !c.is_finite() || c < 0. || c > 2. * a {
                return Ok(None);
            }
            if i % 2 == 0 && c > 0. && c < 2. * a {
                gain = true;
            }
        }
        Ok(gain.then_some(w))
    }
}

struct System {
    l: Vec<f64>,
    b: Vec<f64>,
}

impl System {
    fn inverse(&self, rhs: &[f64]) -> Result<Vec<f64>, &'static str> {
        let mut w = rhs.to_vec();
        let n = w.len();
        for i in 0..n {
            for k in 0..i {
                w[i] -= self.l[i * n + k] * w[k];
            }
            w[i] /= self.l[i * n + i];
        }
        for i in (0..n).rev() {
            for k in i + 1..n {
                w[i] -= self.l[k * n + i] * w[k];
            }
            w[i] /= self.l[i * n + i];
        }
        if !w.iter().all(|x| x.is_finite()) {
            return Err("nonfinite response coefficients");
        }
        Ok(w)
    }
}

#[path = "action.rs"]
pub mod action;
#[path = "axes.rs"]
pub mod axes;
#[path = "receiving.rs"]
pub mod receiving;
#[path = "constrained.rs"]
mod constrained;
#[path = "linked.rs"]
pub mod linked;
pub use constrained::{DonorFit, DonorTarget, JointFit};

#[cfg(test)]
mod tests {
    use super::*;

    fn fit() -> PairedFit {
        let mut fit = PairedFit::new(2).unwrap();
        fit.seen = [true, true];
        // Correlated directions. Each family contributes half its raw Gram.
        for m in fit.stats.iter_mut().step_by(2) {
            m.add(&[1., 1.], 1.);
            m.add(&[0., 1.], -1.);
        }
        fit
    }

    #[test]
    fn joint_solution_preserves_sign_and_radius() {
        let f = fit();
        // (3*[1 1;1 2]+3I)w = (3,0)
        let w = f.solve(3., 1.).unwrap().unwrap();
        assert!((w[0] - 0.6).abs() < 1e-12 && (w[1] + 0.2).abs() < 1e-12);
        let v = f.solve(3., 0.4).unwrap().unwrap();
        assert!((v[0] - 0.3).abs() < 1e-12 && (v[1] + 0.1).abs() < 1e-12);
    }

    #[test]
    fn absolute_level_can_limit_or_block_a_direction() {
        let mut f = fit();
        f.stats[11].add(&[4., 0.], 1.);
        let w = f.solve(3., 1.).unwrap().unwrap();
        assert!((w[0] - 0.25).abs() < 1e-12);
        f.stats[1].add(&[1., 0.], 0.);
        assert!(f.solve(3., 1.).unwrap().is_none());
    }

    #[test]
    fn require_two_boundaries_and_a_well_defined_metric() {
        assert!(PairedFit::new(0).is_err());
        assert!(PairedFit::new(65).is_err());
        let mut f = PairedFit::new(1).unwrap();
        assert!(f.solve(1., 1.).is_err());
        f.seen = [true, true];
        assert!(f.solve(1., 1.).unwrap().is_none());
        assert!(f.solve(0., 1.).is_err());
        assert!(f.solve(f64::NAN, 1.).is_err());
        assert!(f.solve(1., 1.01).is_err());
    }
}
