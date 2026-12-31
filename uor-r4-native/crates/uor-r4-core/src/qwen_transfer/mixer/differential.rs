//! Offline input derivatives of the donor mixer in physical coordinates.
//! The f32 streams specify the evaluation point. Tangents and cotangents
//! use real-valued f64 arithmetic without differentiating storage rounding.

use super::{dot, sigmoid, Mixer, Readout, Site, CHANNELS, HEAD, HIDDEN, STREAMS, WORDS};

struct Terms {
    z: Vec<f64>,
    rms: [f64; STREAMS],
    silu_prime: Vec<f64>,
    gate: Vec<f64>,
    gate_prime: Vec<f64>,
    injection_prime: Option<[f64; STREAMS]>,
}

fn sigmoid_prime(x: f64, s: f64) -> f64 {
    // Avoid cancellation when the positive sigmoid rounds to one.
    s * sigmoid(-x)
}

fn finite(x: &[f64], len: usize) -> bool {
    x.len() == len && x.iter().all(|v| v.is_finite())
}

// Symmetric derivative of x / rms(x). Gamma is applied after this
// operation in the forward derivative and before it in the transpose.
fn rms_direction(x: &[f32], v: &mut [f64], rms: f64) {
    let projection = x
        .iter()
        .zip(v.iter())
        .map(|(&a, &b)| f64::from(a) * b)
        .sum::<f64>()
        / (CHANNELS as f64 * rms * rms);
    for (&a, b) in x.iter().zip(v) {
        *b = (*b - f64::from(a) * projection) / rms;
    }
}

impl Mixer<'_> {
    fn terms(&self, site: Site, streams: [&[f32]; STREAMS]) -> Result<Terms, &'static str> {
        if site.block != self.block {
            return Err("donor mixer does not match group");
        }
        let mut z = Vec::with_capacity(WORDS);
        let mut rms = [0.0; STREAMS];
        for (c, stream) in streams.iter().enumerate() {
            if stream.len() != CHANNELS || !stream.iter().all(|v| v.is_finite()) {
                return Err("invalid donor stream");
            }
            let energy = stream.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            rms[c] = (energy / CHANNELS as f64 + 1e-6).sqrt();
            let gamma = &self.gamma[c * CHANNELS..][..CHANNELS];
            z.extend(
                stream
                    .iter()
                    .zip(gamma)
                    .map(|(&x, &g)| f64::from(g) * f64::from(x) / rms[c]),
            );
        }
        let mut hidden = Vec::with_capacity(HIDDEN);
        let mut silu_prime = Vec::with_capacity(HIDDEN);
        for row in self.down.chunks_exact(WORDS).take(HIDDEN) {
            let x = dot(row, &z) / 4.0;
            let s = sigmoid(x);
            hidden.push(x * s);
            silu_prime.push(s + x * sigmoid_prime(x, s));
        }
        let mut gate = Vec::with_capacity(WORDS);
        let mut gate_prime = Vec::with_capacity(WORDS);
        for row in self.up.chunks_exact(HIDDEN) {
            let x = dot(row, &hidden);
            let s = sigmoid(x);
            gate.push(s);
            gate_prime.push(sigmoid_prime(x, s));
        }
        let injection_prime = (self.block != HEAD).then(|| {
            std::array::from_fn(|c| {
                let row = &self.down[(HIDDEN + c) * WORDS..][..WORDS];
                let x = dot(row, &z) / 4.0;
                2.0 * sigmoid_prime(x, sigmoid(x))
            })
        });
        Ok(Terms {
            z,
            rms,
            silu_prime,
            gate,
            gate_prime,
            injection_prime,
        })
    }

    /// Apply the input Jacobian of [Mixer::read] to four physical stream
    /// directions. The output uses the same mixed and injection layout as
    /// the read. Block nine returns no injection derivative.
    ///
    /// Returns an error for a wrong block, malformed or nonfinite streams
    /// or directions, or a nonfinite derivative.
    pub fn pushforward(
        &self,
        site: Site,
        streams: [&[f32]; 4],
        direction: [&[f64]; 4],
    ) -> Result<Readout, &'static str> {
        if !direction.iter().all(|v| finite(v, CHANNELS)) {
            return Err("invalid donor stream direction");
        }
        let t = self.terms(site, streams)?;
        let mut dz = direction.concat();
        for (c, part) in dz.chunks_exact_mut(CHANNELS).enumerate() {
            rms_direction(streams[c], part, t.rms[c]);
        }
        for (v, &g) in dz.iter_mut().zip(self.gamma) {
            *v *= f64::from(g);
        }
        let dh: Vec<_> = self
            .down
            .chunks_exact(WORDS)
            .zip(&t.silu_prime)
            .map(|(row, &s)| s * dot(row, &dz) / 4.0)
            .collect();
        let mut mixed = vec![0.0; CHANNELS];
        for (i, row) in self.up.chunks_exact(HIDDEN).enumerate() {
            let ds = t.gate_prime[i] * dot(row, &dh);
            mixed[i % CHANNELS] += (t.gate[i] * dz[i] + ds * t.z[i]) / 4.0;
        }
        let injection = t.injection_prime.map(|s| {
            std::array::from_fn(|c| {
                let row = &self.down[(HIDDEN + c) * WORDS..][..WORDS];
                s[c] * dot(row, &dz) / 4.0
            })
        });
        if !finite(&mixed, CHANNELS) || injection.iter().flatten().any(|x| !x.is_finite()) {
            return Err("nonfinite donor mixer derivative");
        }
        Ok(Readout { mixed, injection })
    }

    /// Apply the transpose input Jacobian of [Mixer::read] to a dual in
    /// physical output units. The injection dual pairs with the doubled
    /// scatter multipliers and must be absent exactly for the final head.
    ///
    /// Returns an error for a wrong block, malformed or nonfinite streams
    /// or duals, or a nonfinite derivative.
    pub fn pullback(
        &self,
        site: Site,
        streams: [&[f32]; 4],
        dual: &Readout,
    ) -> Result<[Vec<f64>; 4], &'static str> {
        if !finite(&dual.mixed, CHANNELS)
            || dual.injection.is_some() != (self.block != HEAD)
            || dual.injection.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("invalid donor read dual");
        }
        let t = self.terms(site, streams)?;
        let mut dz = vec![0.0; WORDS];
        let mut dh = vec![0.0; HIDDEN];
        for (i, row) in self.up.chunks_exact(HIDDEN).enumerate() {
            let d = dual.mixed[i % CHANNELS] / 4.0;
            dz[i] = d * t.gate[i];
            let scale = d * t.z[i] * t.gate_prime[i];
            for (out, &w) in dh.iter_mut().zip(row) {
                *out += scale * f64::from(w);
            }
        }
        for (row, (&v, &s)) in self
            .down
            .chunks_exact(WORDS)
            .zip(dh.iter().zip(&t.silu_prime))
        {
            for (out, &w) in dz.iter_mut().zip(row) {
                *out += v * s * f64::from(w) / 4.0;
            }
        }
        if let (Some(d), Some(s)) = (dual.injection, t.injection_prime) {
            for (c, row) in self.down[HIDDEN * WORDS..].chunks_exact(WORDS).enumerate() {
                for (out, &w) in dz.iter_mut().zip(row) {
                    *out += d[c] * s[c] * f64::from(w) / 4.0;
                }
            }
        }
        for (v, &g) in dz.iter_mut().zip(self.gamma) {
            *v *= f64::from(g);
        }
        let out = std::array::from_fn(|c| {
            let mut part = dz[c * CHANNELS..][..CHANNELS].to_vec();
            rms_direction(streams[c], &mut part, t.rms[c]);
            part
        });
        if !out.iter().all(|v| finite(v, CHANNELS)) {
            return Err("nonfinite donor mixer derivative");
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(block: usize) -> Site {
        Site {
            block,
            native: 1,
            visible_at: 1,
            donor: 0,
        }
    }

    fn check(a: f64, b: f64, tolerance: f64) {
        assert!(
            (a - b).abs() <= tolerance * (1.0 + a.abs().max(b.abs())),
            "{a} != {b}"
        );
    }

    #[test]
    fn derivative_and_transpose_match_the_read() {
        let gamma: Vec<f32> = (0..WORDS).map(|i| 0.5 + (i % 7) as f32 / 8.0).collect();
        let mut down = vec![0.0; (HIDDEN + STREAMS) * WORDS];
        let mut up = vec![0.0; WORDS * HIDDEN];
        for c in 0..STREAMS {
            let j = c * CHANNELS;
            down[j + 3] = 0.75;
            down[WORDS + j + 9] = -0.5;
            down[(HIDDEN + c) * WORDS + j + 5] = -1.25;
            up[(j + 17) * HIDDEN] = 1.5;
            up[(j + 3) * HIDDEN + 1] = -1.0;
        }
        let x: [Vec<f32>; 4] = std::array::from_fn(|c| {
            (0..CHANNELS)
                .map(|j| ((j + c) % 5) as f32 * 0.25 - 0.5)
                .collect()
        });
        let dx: [Vec<f64>; 4] = std::array::from_fn(|c| {
            (0..CHANNELS)
                .map(|j| ((j + 3 * c) % 7) as f64 * 0.25 - 0.75)
                .collect()
        });
        let streams = x.each_ref().map(Vec::as_slice);
        let direction = dx.each_ref().map(Vec::as_slice);
        let h = 1.0 / 1024.0;
        for block in [0, HEAD] {
            let rows = if block == HEAD {
                HIDDEN
            } else {
                HIDDEN + STREAMS
            };
            let m = Mixer::new(block, &gamma, &down[..rows * WORDS], &up).unwrap();
            let dual = Readout {
                mixed: (0..CHANNELS).map(|j| (j % 9) as f64 / 4.0 - 1.0).collect(),
                injection: (block != HEAD).then_some([0.75, -0.5, 2.0, -1.0]),
            };
            let push = m.pushforward(site(block), streams, direction).unwrap();
            let pull = m.pullback(site(block), streams, &dual).unwrap();
            let sample = |sign: f64| {
                let point: [Vec<f32>; 4] = std::array::from_fn(|c| {
                    x[c].iter()
                        .zip(&dx[c])
                        .map(|(&v, &d)| (f64::from(v) + sign * h * d) as f32)
                        .collect()
                });
                m.read(site(block), point.each_ref().map(Vec::as_slice))
                    .unwrap()
            };
            let a = sample(1.0);
            let b = sample(-1.0);
            for j in 0..CHANNELS {
                check(push.mixed[j], (a.mixed[j] - b.mixed[j]) / (2.0 * h), 2e-5);
            }
            let mut left: f64 = dual.mixed.iter().zip(&push.mixed).map(|(a, b)| a * b).sum();
            if block == HEAD {
                assert!(push.injection.is_none());
            } else {
                for c in 0..STREAMS {
                    let v = push.injection.unwrap()[c];
                    check(
                        v,
                        (a.injection.unwrap()[c] - b.injection.unwrap()[c]) / (2.0 * h),
                        2e-5,
                    );
                    left += v * dual.injection.unwrap()[c];
                }
            }
            let right: f64 = pull
                .iter()
                .flatten()
                .zip(dx.iter().flatten())
                .map(|(a, b)| a * b)
                .sum();
            check(left, right, 1e-11);
        }
    }

    #[test]
    fn injection_only_and_invalid_inputs() {
        let mut gamma = vec![1.0; WORDS];
        gamma[CHANNELS + 7] = 2.0;
        let mut down = vec![0.0; (HIDDEN + STREAMS) * WORDS];
        down[(HIDDEN + 2) * WORDS + CHANNELS + 7] = -4.0;
        let up = vec![0.0; WORDS * HIDDEN];
        let m = Mixer::new(0, &gamma, &down, &up).unwrap();
        let zero = vec![0.0f32; CHANNELS];
        let x = [zero.as_slice(); 4];
        let mut d = vec![0.0; CHANNELS];
        d[7] = 1.0;
        let v = [&d[..]; 4];
        let mut dual = Readout {
            mixed: vec![0.0; CHANNELS],
            injection: Some([0.0, 0.0, 1.0, 0.0]),
        };
        let pull = m.pullback(site(0), x, &dual).unwrap();
        let push = m.pushforward(site(0), x, v).unwrap();
        // At zero the RMS is .001 and the doubled gate derivative is .5.
        assert_eq!(push.injection.unwrap(), [0.0, 0.0, -1000.0, 0.0]);
        assert_eq!(pull[1][7], -1000.0);
        assert_eq!(pull.iter().flatten().filter(|&&v| v != 0.0).count(), 1);
        assert!(m.pushforward(site(1), x, v).is_err());
        assert!(m.pullback(site(1), x, &dual).is_err());
        assert!(m.pushforward(site(0), x, [&d[1..]; 4]).is_err());
        assert!(m.pullback(site(0), [&zero[1..]; 4], &dual).is_err());
        assert!(m
            .pushforward(site(0), x, [&vec![f64::NAN; CHANNELS]; 4])
            .is_err());
        assert!(m
            .pullback(site(0), [&vec![f32::INFINITY; CHANNELS]; 4], &dual)
            .is_err());
        let head = Mixer::new(HEAD, &gamma, &down[..HIDDEN * WORDS], &up).unwrap();
        assert!(head.pullback(site(HEAD), x, &dual).is_err());
        dual.injection = None;
        assert!(m.pullback(site(0), x, &dual).is_err());
        dual.mixed[0] = f64::NAN;
        assert!(head.pullback(site(HEAD), x, &dual).is_err());
        dual.mixed.pop();
        assert!(head.pullback(site(HEAD), x, &dual).is_err());
    }

    // Mean square 2^-20 is close to epsilon. Radial sensitivity survives
    // here even though normalization nearly cancels it for large inputs.
    #[test]
    fn mixer_rms_radial_gain_and_direction_derivatives() {
        let gamma: Vec<f32> = (0..WORDS)
            .map(|j| if j % 2 == 0 { 0.5 } else { 2.0 })
            .collect();
        let down = vec![1.0_f32 / 1024.0; (HIDDEN + STREAMS) * WORDS];
        let up = vec![1.0_f32 / 32.0; WORDS * HIDDEN];
        let mixer = Mixer::new(0, &gamma, &down, &up).expect("valid mixer");

        let scale = 1.0_f32 / 1024.0;
        let h = 1.0_f32 / 1024.0;
        let x: [Vec<f32>; STREAMS] = std::array::from_fn(|s| {
            (0..CHANNELS)
                .map(|j| {
                    if (j + usize::from(s == 0)) % 2 == 0 {
                        scale
                    } else {
                        -scale
                    }
                })
                .collect()
        });
        let x_plus: [Vec<f32>; STREAMS] =
            std::array::from_fn(|s| x[s].iter().map(|&v| v * (1.0 + h)).collect());
        let x_minus: [Vec<f32>; STREAMS] =
            std::array::from_fn(|s| x[s].iter().map(|&v| v * (1.0 - h)).collect());
        let dx_rad: [Vec<f64>; STREAMS] =
            std::array::from_fn(|s| x[s].iter().map(|&v| f64::from(v)).collect());
        let dx_tan: [Vec<f64>; STREAMS] = std::array::from_fn(|s| {
            x[s].iter()
                .enumerate()
                .map(|(j, &v)| {
                    if j < CHANNELS / 2 {
                        f64::from(v)
                    } else {
                        -f64::from(v)
                    }
                })
                .collect()
        });

        let x_ref = x.each_ref().map(Vec::as_slice);
        let plus = mixer
            .read(site(0), x_plus.each_ref().map(Vec::as_slice))
            .expect("read plus");
        let minus = mixer
            .read(site(0), x_minus.each_ref().map(Vec::as_slice))
            .expect("read minus");
        let pf_rad = mixer
            .pushforward(site(0), x_ref, dx_rad.each_ref().map(Vec::as_slice))
            .expect("radial pushforward");
        let pf_tan = mixer
            .pushforward(site(0), x_ref, dx_tan.each_ref().map(Vec::as_slice))
            .expect("tangential pushforward");

        let denom = 2.0 * f64::from(h);
        for j in 0..CHANNELS {
            check(
                pf_rad.mixed[j],
                (plus.mixed[j] - minus.mixed[j]) / denom,
                1e-4,
            );
        }
        let p_inj = plus.injection.expect("plus injection");
        let m_inj = minus.injection.expect("minus injection");
        let pf_inj = pf_rad.injection.expect("radial injection");
        for s in 0..STREAMS {
            check(pf_inj[s], (p_inj[s] - m_inj[s]) / denom, 1e-4);
        }

        let cot = Readout {
            mixed: (0..CHANNELS)
                .map(|j| if j % 3 == 0 { 1.0 } else { -0.5 })
                .collect(),
            injection: Some([1.0, -0.5, 0.25, -0.25]),
        };
        let pb = mixer.pullback(site(0), x_ref, &cot).expect("pullback");
        let readout_dot = |a: &Readout, b: &Readout| -> f64 {
            let m: f64 = a.mixed.iter().zip(&b.mixed).map(|(u, v)| u * v).sum();
            let i: f64 = a
                .injection
                .unwrap()
                .iter()
                .zip(&b.injection.unwrap())
                .map(|(u, v)| u * v)
                .sum();
            m + i
        };
        let stream_dot = |a: &[Vec<f64>; STREAMS], b: &[Vec<f64>; STREAMS]| -> f64 {
            (0..STREAMS)
                .flat_map(|s| a[s].iter().zip(&b[s]))
                .map(|(u, v)| u * v)
                .sum()
        };
        check(readout_dot(&pf_rad, &cot), stream_dot(&dx_rad, &pb), 1e-10);
        check(readout_dot(&pf_tan, &cot), stream_dot(&dx_tan, &pb), 1e-10);
    }
}
