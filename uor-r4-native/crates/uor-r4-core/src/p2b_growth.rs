//! Phase 2 / P2-B: Function-Preserving Lie / Harmonic & `2I×2I` Delta Growth Schedules.
//!
//! Provides:
//! - `HarmonicGrowthSchedule`: staged `S³` harmonic degree unlocking (`L = 1 -> 2 -> 4 -> 8`)
//!   with exact `0`-bit-diff function preservation when newly unlocked `g_ℓ = 0`, plus Sobolev
//!   per-degree LR damping and gain clamping.
//! - `MoE2I2IGrowthSchedule`: exact `SO(2)` unitary ramp `(c_base = cos θ, c_delta = sin θ)` for
//!   `θ ∈ [0, π/4]` from base-only `(1, 0)` to unitary `(1/√2, 1/√2)`.

use crate::stage3c::{INV_SQRT2_F32, INV_SQRT2_Q15};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HarmonicGrowthSchedule {
    pub steps: [usize; 3], // [s_l2, s_l4, s_l8]; all 0 disables growth
    pub sobolev: bool,
}

impl HarmonicGrowthSchedule {
    pub const fn disabled() -> Self {
        Self {
            steps: [0, 0, 0],
            sobolev: false,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.steps.iter().any(|&s| s > 0)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.is_enabled() {
            return Ok(());
        }
        let [s2, s4, s8] = self.steps;
        if s2 == 0 || s2 >= s4 || s4 >= s8 {
            return Err(format!(
                "enabled harmonic growth steps [{s2}, {s4}, {s8}] must satisfy 0 < s_l2 < s_l4 < s_l8"
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn active_l_max(&self, step: usize, base_l_max: usize) -> usize {
        if !self.is_enabled() {
            return base_l_max;
        }
        let [s2, s4, s8] = self.steps;
        if step < s2 {
            1
        } else if step < s4 {
            2
        } else if step < s8 {
            4
        } else {
            8
        }
    }

    #[inline]
    pub fn sobolev_lr_scale(ell: usize) -> f32 {
        1.0f32 / (1.0f32 + (ell * ell) as f32)
    }

    #[inline]
    pub fn sobolev_gain_clamp(ell: usize) -> f32 {
        4.0f32 / (1.0f32 + (ell * ell) as f32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoE2I2IGrowthSchedule {
    pub delta_start: usize, // 0 disables ramp
    pub delta_ramp: usize,
}

impl MoE2I2IGrowthSchedule {
    pub const fn disabled() -> Self {
        Self {
            delta_start: 0,
            delta_ramp: 0,
        }
    }

    #[inline]
    pub fn scales_for_step(&self, step: usize) -> (f32, f32, i32, i32) {
        let unit_q15 = INV_SQRT2_Q15 as i32;
        if self.delta_start == 0 {
            return (INV_SQRT2_F32, INV_SQRT2_F32, unit_q15, unit_q15);
        }
        if step <= self.delta_start {
            return (1.0f32, 0.0f32, 32_768, 0);
        }
        if self.delta_ramp == 0 || step >= self.delta_start.saturating_add(self.delta_ramp) {
            return (INV_SQRT2_F32, INV_SQRT2_F32, unit_q15, unit_q15);
        }
        let frac = ((step - self.delta_start) as f32) / (self.delta_ramp as f32);
        let theta = frac * std::f32::consts::FRAC_PI_4;
        let c_base = theta.cos();
        let c_delta = theta.sin();
        let q15_b = (c_base * 32_768.0f32).round() as i32;
        let q15_d = (c_delta * 32_768.0f32).round() as i32;
        (c_base, c_delta, q15_b, q15_d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hopf2i::Hopf2IGroupAlgebra;
    use crate::s3_harmonics::{S3HarmonicTable, S3PrimaryBlockParams, NUM_2I_CLASSES};
    use crate::weight_codes::Hopf2ICodebook;

    #[test]
    fn p2b_harmonic_growth_preserves_function_bit_exact_and_sobolev() {
        let sched = HarmonicGrowthSchedule {
            steps: [200, 500, 900],
            sobolev: true,
        };
        assert!(sched.is_enabled());
        assert!(sched.validate().is_ok());

        assert_eq!(sched.active_l_max(0, 8), 1);
        assert_eq!(sched.active_l_max(199, 8), 1);
        assert_eq!(sched.active_l_max(200, 8), 2);
        assert_eq!(sched.active_l_max(499, 8), 2);
        assert_eq!(sched.active_l_max(500, 8), 4);
        assert_eq!(sched.active_l_max(899, 8), 4);
        assert_eq!(sched.active_l_max(900, 8), 8);

        let off = HarmonicGrowthSchedule::disabled();
        assert!(!off.is_enabled());
        assert!(off.validate().is_ok());
        assert_eq!(off.active_l_max(0, 4), 4);
        assert_eq!(off.active_l_max(10_000, 2), 2);

        // Invalid schedules rejected
        for bad in [
            [0, 100, 200],
            [200, 200, 400],
            [300, 200, 400],
            [100, 500, 500],
            [100, 500, 400],
        ] {
            assert!(
                HarmonicGrowthSchedule {
                    steps: bad,
                    sobolev: false
                }
                .validate()
                .is_err(),
                "expected validate err for {bad:?}"
            );
        }

        // Exact 0-bit-diff function preservation across L=1 -> 2 -> 4 -> 8 when newly unlocked gains == 0
        let cb = Hopf2ICodebook::build();
        let alg = Hopf2IGroupAlgebra::build(&cb);
        let tbl = S3HarmonicTable::build(&cb, &alg);
        let mut gains_l1 = [0.0f64; NUM_2I_CLASSES];
        gains_l1[0] = 0.75;
        gains_l1[1] = -0.35;
        let c1 = S3PrimaryBlockParams::quantize_class_table_q10(&tbl, &gains_l1, 1);
        assert_eq!(c1, S3PrimaryBlockParams::quantize_class_table_q10(&tbl, &gains_l1, 2));
        assert_eq!(c1, S3PrimaryBlockParams::quantize_class_table_q10(&tbl, &gains_l1, 4));
        assert_eq!(c1, S3PrimaryBlockParams::quantize_class_table_q10(&tbl, &gains_l1, 8));

        let mut gains_l2 = gains_l1;
        gains_l2[2] = 0.18;
        let c2 = S3PrimaryBlockParams::quantize_class_table_q10(&tbl, &gains_l2, 2);
        assert_eq!(c2, S3PrimaryBlockParams::quantize_class_table_q10(&tbl, &gains_l2, 4));
        assert_eq!(c2, S3PrimaryBlockParams::quantize_class_table_q10(&tbl, &gains_l2, 8));

        let mut gains_l4 = gains_l2;
        gains_l4[3] = -0.12;
        gains_l4[4] = 0.09;
        let c4 = S3PrimaryBlockParams::quantize_class_table_q10(&tbl, &gains_l4, 4);
        assert_eq!(c4, S3PrimaryBlockParams::quantize_class_table_q10(&tbl, &gains_l4, 8));

        // Sobolev strict monotonicity and exact anchor values
        assert_eq!(HarmonicGrowthSchedule::sobolev_lr_scale(0), 1.0);
        assert_eq!(HarmonicGrowthSchedule::sobolev_lr_scale(1), 0.5);
        assert!((HarmonicGrowthSchedule::sobolev_lr_scale(8) - 1.0 / 65.0).abs() < 1e-7);
        for ell in 0..8usize {
            assert!(
                HarmonicGrowthSchedule::sobolev_lr_scale(ell)
                    > HarmonicGrowthSchedule::sobolev_lr_scale(ell + 1)
            );
            assert!(
                HarmonicGrowthSchedule::sobolev_gain_clamp(ell)
                    > HarmonicGrowthSchedule::sobolev_gain_clamp(ell + 1)
            );
            assert!(
                (HarmonicGrowthSchedule::sobolev_gain_clamp(ell)
                    - 4.0 * HarmonicGrowthSchedule::sobolev_lr_scale(ell))
                .abs()
                    < 1e-7
            );
        }
    }

    #[test]
    fn p2b_moe_2i2i_so2_unitary_ramp_and_endpoints() {
        let disabled = MoE2I2IGrowthSchedule::disabled();
        assert_eq!(
            disabled.scales_for_step(0),
            (INV_SQRT2_F32, INV_SQRT2_F32, 23_170, 23_170)
        );
        assert_eq!(
            disabled.scales_for_step(999),
            (INV_SQRT2_F32, INV_SQRT2_F32, 23_170, 23_170)
        );

        let ramp = MoE2I2IGrowthSchedule {
            delta_start: 300,
            delta_ramp: 200,
        };
        for s in [0usize, 150, 300] {
            assert_eq!(ramp.scales_for_step(s), (1.0, 0.0, 32_768, 0));
        }

        let mut prev_delta = 0.0f32;
        for s in 301..500usize {
            let (cb, cd, qb, qd) = ramp.scales_for_step(s);
            let norm2 = cb * cb + cd * cd;
            assert!(
                (norm2 - 1.0).abs() < 1e-6,
                "SO(2) unitarity violated at step {s}: {norm2}"
            );
            assert!(cd > prev_delta && cd < INV_SQRT2_F32);
            assert!(cb > INV_SQRT2_F32 && cb < 1.0);
            assert_eq!(qb, (cb * 32_768.0).round() as i32);
            assert_eq!(qd, (cd * 32_768.0).round() as i32);
            prev_delta = cd;
        }

        for s in [500usize, 501, 2000] {
            assert_eq!(
                ramp.scales_for_step(s),
                (INV_SQRT2_F32, INV_SQRT2_F32, 23_170, 23_170)
            );
        }

        // Immediate step-jump when delta_ramp == 0
        let step_jump = MoE2I2IGrowthSchedule {
            delta_start: 100,
            delta_ramp: 0,
        };
        assert_eq!(step_jump.scales_for_step(100), (1.0, 0.0, 32_768, 0));
        assert_eq!(
            step_jump.scales_for_step(101),
            (INV_SQRT2_F32, INV_SQRT2_F32, 23_170, 23_170)
        );
    }
}
