//! Signed weight action of the four-stream mixer on fixed inputs.
//!
//! Negating the up matrix reverses the read gate logits. Negating only
//! the last four down rows reverses the scatter logits, leaving the SiLU
//! inputs intact. In real arithmetic sigmoid(-t) = 1 - sigmoid(t), so
//! subtracting the neutral read gives half the difference between the
//! original and reversed reads. The calculation below uses FP64.

use super::{Mixer, Readout, Site, CHANNELS, STREAMS};

/// Decomposition of a mixer readout into actual, zero-weight neutral, and
/// signed weight-action components.
pub struct Effect {
    /// Ordinary readout `F(W)` from `Mixer::read`.
    pub actual: Readout,
    /// Zero-weight neutral baseline `F(0)` using the unmodified `gamma` and
    /// per-stream RMS normalization (`0.5` read gate, `1.0` injection center).
    pub neutral: Readout,
    /// Signed weight contribution `F(W) - F(0) = [F(W) - F(-W)] / 2`.
    pub signed: Readout,
}

impl Mixer<'_> {
    /// Read once and subtract the neutral gates without modifying weights.
    /// Uses the same block, shape and finiteness checks as `read`.
    pub fn effect(&self, site: Site, streams: [&[f32]; 4]) -> Result<Effect, &'static str> {
        let actual = self.read(site, streams)?;
        let mut mixed = vec![0.0; CHANNELS];
        for (stream, gamma) in streams.iter().zip(self.gamma.chunks_exact(CHANNELS)) {
            let energy = stream.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            let rms = (energy / CHANNELS as f64 + 1e-6).sqrt();
            for ((acc, &v), &g) in mixed.iter_mut().zip(*stream).zip(gamma) {
                let z = f64::from(g) * f64::from(v) / rms;
                *acc += 0.5 * z / 4.0;
            }
        }
        let signed = Readout {
            mixed: actual
                .mixed
                .iter()
                .zip(&mixed)
                .map(|(a, n)| a - n)
                .collect(),
            injection: actual.injection.map(|v| v.map(|x| x - 1.0)),
        };
        let neutral = Readout {
            mixed,
            injection: actual.injection.map(|_| [1.0; STREAMS]),
        };
        Ok(Effect {
            actual,
            neutral,
            signed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{HEAD, HIDDEN, WORDS};
    use super::*;

    fn check(block: usize) {
        let site = Site {
            block,
            donor: 0,
            native: 1,
            visible_at: 1,
        };
        let mut x = [[0.0f32; CHANNELS]; STREAMS];
        x[0][0] = 1.0;
        x[1][0] = -2.0;
        x[2][1] = 3.0;
        let streams = x.each_ref().map(|s| s.as_slice());
        let mut gamma = vec![1.0; WORDS];
        gamma[CHANNELS] = 0.5;
        let rows = HIDDEN + if block == HEAD { 0 } else { STREAMS };
        let mut down = vec![0.0; rows * WORDS];
        let mut up = vec![0.0; WORDS * HIDDEN];
        down[CHANNELS] = -0.25;
        up[0] = 0.5;
        up[CHANNELS * HIDDEN] = -0.125;
        if block != HEAD {
            down[HIDDEN * WORDS] = 0.25;
            down[(HIDDEN + 1) * WORDS + CHANNELS] = 0.5;
        }
        let mixer = Mixer::new(block, &gamma, &down, &up).unwrap();
        let e = mixer.effect(site, streams).unwrap();
        assert!(e.signed.mixed[0].abs() > 1e-3);
        assert!(mixer.effect(Site { block: 1, ..site }, streams).is_err());
        assert!(mixer
            .effect(site, [&[], streams[1], streams[2], streams[3]])
            .is_err());
        let mut invalid = x;
        invalid[3][1] = f32::NAN;
        assert!(mixer
            .effect(site, invalid.each_ref().map(|s| s.as_slice()))
            .is_err());

        for v in &mut up {
            *v = -*v;
        }
        for v in &mut down[HIDDEN * WORDS..] {
            *v = -*v;
        }
        let reversed = Mixer::new(block, &gamma, &down, &up)
            .unwrap()
            .read(site, streams)
            .unwrap();
        let check = |a: f64, b: f64, n: f64, s: f64| {
            assert!((n - (a + b) / 2.0).abs() < 1e-12);
            assert!((s - (a - b) / 2.0).abs() < 1e-12);
        };
        for j in 0..CHANNELS {
            check(
                e.actual.mixed[j],
                reversed.mixed[j],
                e.neutral.mixed[j],
                e.signed.mixed[j],
            );
        }
        if block == HEAD {
            assert!(e.actual.injection.is_none() && reversed.injection.is_none());
            assert!(e.neutral.injection.is_none() && e.signed.injection.is_none());
        } else {
            let a = e.actual.injection.unwrap();
            let b = reversed.injection.unwrap();
            let n = e.neutral.injection.unwrap();
            let s = e.signed.injection.unwrap();
            assert!(s[0] > 0.0 && s[1] < 0.0);
            for j in 0..STREAMS {
                check(a[j], b[j], n[j], s[j]);
            }
        }
    }

    #[test]
    fn attention_injection_and_head_sign_reversal() {
        check(0);
        check(HEAD);
    }
}
