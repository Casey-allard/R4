//! First receiver projecting learned mixer effects into fused `[Q, K, V, Z]` donor space.
//! Operates before any temporal convolution or recurrence.
//! Callers must bind donor acquisition and the exact row-major
//! `[Q=CHANNELS, K=CHANNELS, V=2*CHANNELS, Z=2*CHANNELS] x CHANNELS` layout.

use super::{mixer::effect::Effect, paired::action::Donor, CHANNELS};

const BLOCK_ROWS: usize = 6;
const APPROX_TOL: f64 = 1e-9;

/// Checked reference to row-major fused `[Q, K, V, Z]` projection weights.
#[derive(Clone, Copy, Debug)]
pub struct Incoming<'a> {
    fused: &'a [f32],
}

/// Projected donor actions (`[Q, K, V]`), preserved gate `Z`, and downstream injection.
#[derive(Clone, Debug, PartialEq)]
pub struct Actions {
    pub actual: Donor,
    pub neutral: Donor,
    pub signed: Donor,
    pub z: Vec<f64>,
    pub z_neutral: Vec<f64>,
    pub injection: [f64; 4],
}

impl<'a> Incoming<'a> {
    /// Validates fused matrix length (`6 * CHANNELS * CHANNELS`) and finiteness once.
    pub fn new(fused: &'a [f32]) -> Result<Self, &'static str> {
        validate_fused(fused, CHANNELS)?;
        Ok(Self { fused })
    }

    /// Projects `effect.actual` and `effect.neutral` in one FP64 pass without altering values.
    pub fn project(&self, effect: &Effect) -> Result<Actions, &'static str> {
        project_dim(self.fused, effect, CHANNELS)
    }
}

fn approx_eq(lhs: f64, rhs: f64) -> bool {
    lhs.is_finite()
        && rhs.is_finite()
        && (lhs - rhs).abs() <= APPROX_TOL * (1.0 + lhs.abs().max(rhs.abs()))
}

fn validate_fused(fused: &[f32], dim: usize) -> Result<(), &'static str> {
    let expected = BLOCK_ROWS
        .checked_mul(dim)
        .and_then(|rows| rows.checked_mul(dim))
        .ok_or("fused size overflow")?;
    if dim == 0 || fused.len() != expected {
        return Err("fused weight length mismatch");
    }
    if !fused.iter().all(|w| w.is_finite()) {
        return Err("fused weights must be finite");
    }
    Ok(())
}

fn project_dim(fused: &[f32], effect: &Effect, dim: usize) -> Result<Actions, &'static str> {
    let expected = BLOCK_ROWS.saturating_mul(dim).saturating_mul(dim);
    if dim == 0 || fused.len() != expected {
        return Err("fused weight length mismatch");
    }
    let (a, n, s) = (&effect.actual, &effect.neutral, &effect.signed);
    if a.mixed.len() != dim || n.mixed.len() != dim || s.mixed.len() != dim {
        return Err("mixed width mismatch");
    }
    for i in 0..dim {
        let (av, nv, sv) = (a.mixed[i], n.mixed[i], s.mixed[i]);
        if !av.is_finite() || !nv.is_finite() || !sv.is_finite() {
            return Err("mixed inputs must be finite");
        }
        if !approx_eq(av - nv, sv) {
            return Err("signed mixed mismatch");
        }
    }
    let (a_inj, n_inj, s_inj) = match (a.injection, n.injection, s.injection) {
        (Some(ai), Some(ni), Some(si)) => (ai, ni, si),
        _ => return Err("injection required for incoming block"),
    };
    if n_inj != [1.0; 4] {
        return Err("neutral injection must equal [1.0; 4]");
    }
    for i in 0..4 {
        let (ai, si) = (a_inj[i], s_inj[i]);
        if !ai.is_finite() || !(0.0..=2.0).contains(&ai) || !si.is_finite() {
            return Err("injection out of range or non-finite");
        }
        if !approx_eq(ai - n_inj[i], si) {
            return Err("signed injection mismatch");
        }
    }
    let (mut qa, mut qn, mut qs) = (
        Vec::with_capacity(dim),
        Vec::with_capacity(dim),
        Vec::with_capacity(dim),
    );
    let (mut ka, mut kn, mut ks) = (
        Vec::with_capacity(dim),
        Vec::with_capacity(dim),
        Vec::with_capacity(dim),
    );
    let (mut va, mut vn, mut vs) = (
        Vec::with_capacity(2 * dim),
        Vec::with_capacity(2 * dim),
        Vec::with_capacity(2 * dim),
    );
    let (mut z, mut z_neutral) = (Vec::with_capacity(2 * dim), Vec::with_capacity(2 * dim));
    for row in 0..(BLOCK_ROWS * dim) {
        let weights = &fused[row * dim..(row + 1) * dim];
        let (mut acc_a, mut acc_n) = (0.0_f64, 0.0_f64);
        for col in 0..dim {
            let w = weights[col] as f64;
            acc_a += w * a.mixed[col];
            acc_n += w * n.mixed[col];
        }
        let acc_s = acc_a - acc_n;
        if !acc_a.is_finite() || !acc_n.is_finite() || !acc_s.is_finite() {
            return Err("non-finite projection output");
        }
        if row < dim {
            qa.push(acc_a);
            qn.push(acc_n);
            qs.push(acc_s);
        } else if row < 2 * dim {
            ka.push(acc_a);
            kn.push(acc_n);
            ks.push(acc_s);
        } else if row < 4 * dim {
            va.push(acc_a);
            vn.push(acc_n);
            vs.push(acc_s);
        } else {
            z.push(acc_a);
            z_neutral.push(acc_n);
        }
    }
    Ok(Actions {
        actual: [qa, ka, va],
        neutral: [qn, kn, vn],
        signed: [qs, ks, vs],
        z,
        z_neutral,
        injection: a_inj,
    })
}

#[cfg(test)]
mod tests {
    use super::super::mixer::Readout;
    use super::*;

    fn sample_fused() -> Vec<f32> {
        (0..12)
            .flat_map(|r| [(r + 1) as f32, -(r as f32 + 0.5)])
            .collect()
    }

    fn sample_effect() -> Effect {
        Effect {
            actual: Readout {
                mixed: vec![2.0, -3.0],
                injection: Some([0.0, 0.5, 1.5, 2.0]),
            },
            neutral: Readout {
                mixed: vec![0.5, 1.0],
                injection: Some([1.0; 4]),
            },
            signed: Readout {
                mixed: vec![1.5, -4.0],
                injection: Some([-1.0, -0.5, 0.5, 1.0]),
            },
        }
    }

    #[test]
    fn projects_offsets_and_subtraction() {
        let fused = sample_fused();
        validate_fused(&fused, 2).unwrap();
        let out = project_dim(&fused, &sample_effect(), 2).unwrap();
        assert_eq!(
            out.actual,
            [
                vec![3.5, 8.5],
                vec![13.5, 18.5],
                vec![23.5, 28.5, 33.5, 38.5]
            ]
        );
        assert_eq!(
            out.neutral,
            [
                vec![0.0, -0.5],
                vec![-1.0, -1.5],
                vec![-2.0, -2.5, -3.0, -3.5]
            ]
        );
        assert_eq!(
            out.signed,
            [
                vec![3.5, 9.0],
                vec![14.5, 20.0],
                vec![25.5, 31.0, 36.5, 42.0]
            ]
        );
        assert_eq!(out.z, vec![43.5, 48.5, 53.5, 58.5]);
        assert_eq!(out.z_neutral, vec![-4.0, -4.5, -5.0, -5.5]);
        assert_eq!(out.injection, [0.0, 0.5, 1.5, 2.0]);
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(Incoming::new(&[]).is_err());
        let mut bad = sample_fused();
        bad[0] = f32::NAN;
        assert!(validate_fused(&bad, 2).is_err());
        let fused = sample_fused();
        let check = |edit: fn(&mut Effect)| {
            let mut e = sample_effect();
            edit(&mut e);
            assert!(project_dim(&fused, &e, 2).is_err());
        };
        check(|e| e.actual.mixed.push(0.0));
        check(|e| e.actual.mixed[0] = f64::NAN);
        check(|e| e.actual.injection = None);
        check(|e| e.actual.injection = Some([2.1, 1.0, 1.0, 1.0]));
        check(|e| e.neutral.injection = Some([0.9, 1.0, 1.0, 1.0]));
        check(|e| e.signed.mixed[0] += 0.1);
        check(|e| e.signed.injection = Some([0.0; 4]));
    }
}
