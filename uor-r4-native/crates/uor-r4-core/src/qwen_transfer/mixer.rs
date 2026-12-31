//! Offline FP64 reference for the donor read following a four-layer group.
//! Inputs are dequantized weights and the four unmodified post-scatter streams.
//! This computes the read before the next attention or final head, without
//! advancing the donor, applying the later scatter, or changing native weights.

use super::{Site, CHANNELS, STREAMS, WORDS};

mod differential;
pub mod effect;

const HIDDEN: usize = 256;
const HEAD: usize = 9;

pub struct Mixer<'a> {
    block: usize,
    gamma: &'a [f32],
    down: &'a [f32],
    up: &'a [f32],
}

#[derive(Debug)]
pub struct Readout {
    /// Gated average in donor coordinates, before any native conversion.
    pub mixed: Vec<f64>,
    /// Four later scatter multipliers. The final head has no scatter.
    pub injection: Option<[f64; 4]>,
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn dot(row: &[f32], x: &[f64]) -> f64 {
    row.iter().zip(x).map(|(&w, &v)| f64::from(w) * v).sum()
}

impl<'a> Mixer<'a> {
    /// For blocks 0–8 supply the next attention mixer at donor layer
    /// 4 * (block + 1). Block 9 uses the final head mixer. Gamma contains
    /// the folded RMS multipliers in stream-major order. Both matrices
    /// are row-major, with the four injection rows last in down.
    pub fn new(
        block: usize,
        gamma: &'a [f32],
        down: &'a [f32],
        up: &'a [f32],
    ) -> Result<Self, &'static str> {
        if block > HEAD {
            return Err("invalid donor group");
        }
        let rows = if block == HEAD {
            HIDDEN
        } else {
            HIDDEN + STREAMS
        };
        if gamma.len() != WORDS || down.len() != rows * WORDS || up.len() != WORDS * HIDDEN {
            return Err("wrong donor mixer dimensions");
        }
        if !gamma.iter().chain(down).chain(up).all(|v| v.is_finite()) {
            return Err("nonfinite donor mixer weight");
        }
        Ok(Self {
            block,
            gamma,
            down,
            up,
        })
    }

    pub fn read(&self, site: Site, streams: [&[f32]; 4]) -> Result<Readout, &'static str> {
        if site.block != self.block {
            return Err("donor mixer does not match group");
        }
        let mut z = Vec::with_capacity(WORDS);
        for (c, stream) in streams.iter().enumerate() {
            if stream.len() != CHANNELS || !stream.iter().all(|v| v.is_finite()) {
                return Err("invalid donor stream");
            }
            let energy = stream.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            let rms = (energy / CHANNELS as f64 + 1e-6).sqrt();
            let gamma = &self.gamma[c * CHANNELS..(c + 1) * CHANNELS];
            z.extend(
                stream
                    .iter()
                    .zip(gamma)
                    .map(|(&v, &g)| f64::from(g) * f64::from(v) / rms),
            );
        }

        let mut rows = self.down.chunks_exact(WORDS);
        let hidden: Vec<f64> = rows
            .by_ref()
            .take(HIDDEN)
            .map(|row| {
                let v = dot(row, &z) / 4.0;
                v * sigmoid(v)
            })
            .collect();
        let injection = if self.block == HEAD {
            None
        } else {
            Some(std::array::from_fn(|c| {
                let start = (HIDDEN + c) * WORDS;
                2.0 * sigmoid(dot(&self.down[start..start + WORDS], &z) / 4.0)
            }))
        };
        let mut mixed = vec![0.0; CHANNELS];
        for (i, row) in self.up.chunks_exact(HIDDEN).enumerate() {
            mixed[i % CHANNELS] += sigmoid(dot(row, &hidden)) * z[i] / 4.0;
        }
        Ok(Readout { mixed, injection })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(block: usize) -> Site {
        Site {
            block,
            donor: 0,
            native: 1,
            visible_at: 1,
        }
    }

    #[test]
    fn asymmetric_streams_use_separate_norms_and_ordered_rows() {
        let mut x = [[0.0f32; CHANNELS]; STREAMS];
        x[0][0] = 1.0;
        x[1][0] = -2.0;
        x[2][1] = 3.0;
        x[3][1] = -4.0;
        let mut gamma = vec![1.0; WORDS];
        gamma[CHANNELS] = 2.0;
        gamma[2 * CHANNELS + 1] = -3.0;
        gamma[3 * CHANNELS + 1] = -4.0;
        let mut down = vec![0.0; (HIDDEN + 4) * WORDS];
        let mut up = vec![0.0; WORDS * HIDDEN];
        down[13 * WORDS + CHANNELS] = 0.25;
        down[27 * WORDS + 2 * CHANNELS + 1] = -0.125;
        up[13] = 0.5;
        up[(3 * CHANNELS + 1) * HIDDEN + 27] = -0.75;
        down[HIDDEN * WORDS] = 0.125;
        down[(HIDDEN + 3) * WORDS + 3 * CHANNELS + 1] = -0.125;
        let mixer = Mixer::new(0, &gamma, &down, &up).unwrap();
        let result = mixer
            .read(site(0), x.each_ref().map(|s| s.as_slice()))
            .unwrap();

        let norm = |a: f64| (a * a / 2048.0 + 1e-6).sqrt();
        let z = [
            1.0 / norm(1.0),
            -4.0 / norm(2.0),
            -9.0 / norm(3.0),
            16.0 / norm(4.0),
        ];
        let s = |v: f64| 1.0 / (1.0 + (-v).exp());
        let a = z[1] / 16.0;
        let b = -z[2] / 32.0;
        let m0 = (z[0] * s(0.5 * a * s(a)) + z[1] / 2.0) / 4.0;
        let m1 = (z[2] / 2.0 + z[3] * s(-0.75 * b * s(b))) / 4.0;
        assert!((result.mixed[0] - m0).abs() < 1e-12);
        assert!((result.mixed[1] - m1).abs() < 1e-12);
        assert!(result.mixed[2..].iter().all(|&v| v == 0.0));
        let injection = result.injection.unwrap();
        assert!((injection[0] - 2.0 * s(z[0] / 32.0)).abs() < 1e-12);
        assert_eq!(injection[1..3], [1.0, 1.0]);
        assert!((injection[3] - 2.0 * s(-z[3] / 32.0)).abs() < 1e-12);
    }

    #[test]
    fn head_and_input_contract() {
        let gamma = vec![1.0; WORDS];
        let down = vec![0.0; HIDDEN * WORDS];
        let mut up = vec![0.0; WORDS * HIDDEN];
        let x = [0.0; CHANNELS];
        let head = Mixer::new(9, &gamma, &down, &up).unwrap();
        let read = head.read(site(9), [&x; 4]).unwrap();
        assert!(read.injection.is_none());
        assert_eq!(read.mixed, vec![0.0; CHANNELS]);
        assert!(head.read(site(8), [&x; 4]).is_err());
        assert!(head.read(site(9), [&x, &x, &x, &x[..1]]).is_err());
        assert!(head
            .read(site(9), [&x, &x, &x, &[f32::NAN; CHANNELS]])
            .is_err());
        assert!(Mixer::new(10, &gamma, &down, &up).is_err());
        assert!(Mixer::new(8, &gamma, &down, &up).is_err());
        assert!(Mixer::new(9, &gamma[..CHANNELS], &down, &up).is_err());
        up[0] = f32::INFINITY;
        assert!(Mixer::new(9, &gamma, &down, &up).is_err());
    }
}
