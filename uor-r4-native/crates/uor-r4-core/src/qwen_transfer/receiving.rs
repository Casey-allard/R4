//! Offline transfer at the inputs to the first receiving layers.
//!
//! Each history ends just before generation. The last content token and
//! the final opening control have independent indices in each tokenizer.
//! Keep the first four donor layers' output separate from the native
//! first-block carrier. A change in those inputs must pass through the
//! same receiving weights before subtraction. Within one input, the
//! learned mixer minus a neutral mixer is a different quantity.
//!
//! This module supplies observations in their own coordinate systems.
//! Training requires an independently established correspondence to
//! express a donor correction in native coordinates.
use crate::model::LearnedBlock;
use crate::qwen_transfer::{
    consumer::{self, Projection},
    incoming::{Actions, Incoming},
    mixer::{effect::Effect, Mixer},
    Site, CHANNELS, STREAMS,
};

/// One model's prefix length and zero-based final visible token.
/// The last token of the prefix is the opening control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub tokens: usize,
    pub last_content: usize,
}

/// Responses before temporal mixing. The donor's Z is a signed preactivation.
pub struct Observation {
    pub donor: Actions,
    pub native: Projection,
}

/// Preserve the donor stream read and scatter gains alongside both projections.
pub struct Observed {
    pub content: Observation,
    pub opening: Observation,
    pub content_mix: Effect,
    pub opening_mix: Effect,
}

/// Observes paired native and donor endpoints at `last_content` and `tokens - 1`.
///
/// Validates independent spans (`0 < last_content < tokens - 1`), exact row-major
/// shapes `[native.tokens, CHANNELS]` and `[donor.tokens, STREAMS, CHANNELS]`,
/// carrier bounds (`-32767..=32767`), and finite donor values before projecting
/// group 0 (`block: 0`) against native block #1. The caller authenticates the
/// byte/token frame, chronological state, absence of future input, and block id.
pub fn observe(
    native: Span,
    donor: Span,
    carrier: &[i32],
    streams: &[f32],
    block: &LearnedBlock,
    mixer: &Mixer<'_>,
    incoming: &Incoming<'_>,
) -> Result<Observed, &'static str> {
    if native.last_content == 0 || native.last_content.saturating_add(1) >= native.tokens {
        return Err("invalid native span");
    }
    if donor.last_content == 0 || donor.last_content.saturating_add(1) >= donor.tokens {
        return Err("invalid donor span");
    }
    let carrier_len = native
        .tokens
        .checked_mul(CHANNELS)
        .ok_or("carrier shape overflow")?;
    if carrier.len() != carrier_len {
        return Err("carrier length mismatch");
    }
    let donor_stride = STREAMS
        .checked_mul(CHANNELS)
        .ok_or("donor stride overflow")?;
    let streams_len = donor
        .tokens
        .checked_mul(donor_stride)
        .ok_or("donor shape overflow")?;
    if streams.len() != streams_len {
        return Err("donor streams length mismatch");
    }
    if !carrier.iter().all(|&v| (-32767..=32767).contains(&v)) {
        return Err("carrier value out of range");
    }
    if !streams.iter().all(|v| v.is_finite()) {
        return Err("non-finite donor stream value");
    }
    let observe_at = |npos: usize, dpos: usize| -> Result<(Observation, Effect), &'static str> {
        let c_start = npos * CHANNELS;
        let native_proj = consumer::consume(block, &carrier[c_start..c_start + CHANNELS])?;
        let d_base = dpos * donor_stride;
        let donor_rows: [&[f32]; STREAMS] = core::array::from_fn(|s| {
            let s_start = d_base + s * CHANNELS;
            &streams[s_start..s_start + CHANNELS]
        });
        let site = Site {
            block: 0,
            native: npos,
            donor: dpos,
            visible_at: npos,
        };
        let effect = mixer.effect(site, donor_rows)?;
        let donor_actions = incoming.project(&effect)?;
        Ok((
            Observation {
                donor: donor_actions,
                native: native_proj,
            },
            effect,
        ))
    };
    let (content, content_mix) = observe_at(native.last_content, donor.last_content)?;
    let (opening, opening_mix) = observe_at(native.tokens - 1, donor.tokens - 1)?;
    Ok(Observed {
        content,
        opening,
        content_mix,
        opening_mix,
    })
}

/// Unnormalized four-cell coefficients. The interaction signs are +, −, −, +.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    Level,
    History,
    Request,
    Interaction,
}

#[derive(Clone, Debug, PartialEq)]
/// Each field stays in its original frame. The signed mixer component is
/// the difference from a neutral mixer at the same input. Native Q, K
/// and V use the original Q8 units, widened before differencing.
pub struct Change {
    pub actual: [Vec<f64>; 3],
    pub neutral: [Vec<f64>; 3],
    pub signed: [Vec<f64>; 3],
    pub gate: Vec<f64>,
    pub gate_neutral: Vec<f64>,
    pub injection: [f64; 4],
    pub native: [Vec<i64>; 3],
}

const GATE_WIDTH: usize = CHANNELS * 2;
const QK_WIDTH: usize = CHANNELS / 4;
const DONOR_WIDTHS: [usize; 3] = [CHANNELS, CHANNELS, GATE_WIDTH];

fn signs(which: Component) -> [i8; 4] {
    match which {
        Component::Level => [1, 1, 1, 1],
        Component::History => [-1, -1, 1, 1],
        Component::Request => [-1, 1, -1, 1],
        Component::Interaction => [1, -1, -1, 1],
    }
}

fn validate(obs: &Observation) -> Result<(), &'static str> {
    for (slot, &width) in DONOR_WIDTHS.iter().enumerate() {
        let actual = &obs.donor.actual[slot];
        let neutral = &obs.donor.neutral[slot];
        let signed = &obs.donor.signed[slot];
        if actual.len() != width || neutral.len() != width || signed.len() != width {
            return Err("malformed donor width");
        }
        for i in 0..width {
            let (a, n, s) = (actual[i], neutral[i], signed[i]);
            if !a.is_finite() || !n.is_finite() || !s.is_finite() {
                return Err("nonfinite donor value");
            }
            let diff = a - n;
            if !diff.is_finite() || s != diff {
                return Err("donor signed mismatch");
            }
        }
    }
    if obs.donor.z.len() != GATE_WIDTH || obs.donor.z_neutral.len() != GATE_WIDTH {
        return Err("malformed donor gate width");
    }
    if obs
        .donor
        .z
        .iter()
        .chain(&obs.donor.z_neutral)
        .any(|x| !x.is_finite())
    {
        return Err("nonfinite Z preactivation");
    }
    if obs
        .donor
        .injection
        .iter()
        .any(|&v| !(0.0..=2.0).contains(&v))
    {
        return Err("donor injection out of range");
    }
    if obs.native.normed.len() != CHANNELS
        || obs.native.code.len() != CHANNELS
        || obs.native.q.len() != QK_WIDTH
        || obs.native.k.len() != QK_WIDTH
        || obs.native.v.len() != CHANNELS
    {
        return Err("malformed native width");
    }
    Ok(())
}

/// Contrast four histories in the order (0,0), (0,1), (1,0), (1,1)
/// for (prior event, request). This is a within-run observation. Use
/// `movement` to isolate an upstream change across two runs.
pub fn change(rows: [&Observation; 4], which: Component) -> Result<Change, &'static str> {
    contrast(rows, None, which)
}

fn contrast(
    rows: [&Observation; 4],
    baseline: Option<[&Observation; 4]>,
    which: Component,
) -> Result<Change, &'static str> {
    for &obs in rows.iter().chain(baseline.iter().flatten()) {
        validate(obs)?;
    }
    let w = signs(which);
    let floats = |pick: fn(&Actions) -> &[f64]| -> Result<Vec<f64>, &'static str> {
        let x = rows.map(|o| pick(&o.donor));
        let b = baseline.map(|v| v.map(|o| pick(&o.donor)));
        let mut out = vec![0.; x[0].len()];
        for i in 0..4 {
            for (j, v) in out.iter_mut().enumerate() {
                let d = x[i][j] - b.map_or(0., |a| a[i][j]);
                *v += f64::from(w[i]) * d;
                if !v.is_finite() {
                    return Err("nonfinite donor contrast");
                }
            }
        }
        Ok(out)
    };
    let ints = |pick: fn(&Projection) -> &[i32]| {
        let x = rows.map(|o| pick(&o.native));
        let b = baseline.map(|v| v.map(|o| pick(&o.native)));
        let mut out = vec![0i64; x[0].len()];
        // Four signed differences of i32 always fit in i64.
        for i in 0..4 {
            for (j, v) in out.iter_mut().enumerate() {
                *v += i64::from(w[i]) * (i64::from(x[i][j]) - b.map_or(0, |a| i64::from(a[i][j])));
            }
        }
        out
    };
    Ok(Change {
        actual: [
            floats(|d| &d.actual[0])?,
            floats(|d| &d.actual[1])?,
            floats(|d| &d.actual[2])?,
        ],
        neutral: [
            floats(|d| &d.neutral[0])?,
            floats(|d| &d.neutral[1])?,
            floats(|d| &d.neutral[2])?,
        ],
        signed: [
            floats(|d| &d.signed[0])?,
            floats(|d| &d.signed[1])?,
            floats(|d| &d.signed[2])?,
        ],
        gate: floats(|d| &d.z)?,
        gate_neutral: floats(|d| &d.z_neutral)?,
        injection: floats(|d| &d.injection)?
            .try_into()
            .map_err(|_| "injection width")?,
        native: [ints(|p| &p.q), ints(|p| &p.k), ints(|p| &p.v)],
    })
}

/// Chronological outputs for one framed history before the two receivers.
#[derive(Clone, Copy)]
pub struct Trajectory<'a> {
    pub carrier: &'a [i32],
    pub streams: &'a [f32],
}

/// The same visible history and framing in both runs. Only the upstream
/// operations may change. The caller is responsible for binding both
/// resets, prompts and weight identities to the captured tensors.
pub struct Replay<'a> {
    pub native: Span,
    pub donor: Span,
    pub reference: Trajectory<'a>,
    pub changed: Trajectory<'a>,
}

/// Two passes through one set of receiving weights.
pub struct Paired {
    pub reference: Observed,
    pub changed: Observed,
}

impl Replay<'_> {
    pub fn project(
        &self,
        block: &LearnedBlock,
        mixer: &Mixer<'_>,
        incoming: &Incoming<'_>,
    ) -> Result<Paired, &'static str> {
        let pass = |t: Trajectory<'_>| {
            observe(
                self.native,
                self.donor,
                t.carrier,
                t.streams,
                block,
                mixer,
                incoming,
            )
        };
        Ok(Paired {
            reference: pass(self.reference)?,
            changed: pass(self.changed)?,
        })
    }
}

/// Accumulated changes in each model's own units. No normalization by
/// the number of histories. Apply the factor of 1/4 only once when
/// reconstructing a cell or using the mean.
pub struct Movement {
    pub content: Change,
    pub opening: Change,
}

/// Contrast the effect of the upstream intervention across the four
/// histories. Never pair an answer with its future length. Keep fixed
/// requests and relative requests in separate calls.
///
/// Subtract within each history first, before summing across histories.
/// This avoids losing a small movement to a large shared offset.
pub fn movement(rows: [&Paired; 4], which: Component) -> Result<Movement, &'static str> {
    let at = |pick: fn(&Observed) -> &Observation| {
        let a = rows.map(|r| pick(&r.changed));
        let b = rows.map(|r| pick(&r.reference));
        contrast(a, Some(b), which)
    };
    Ok(Movement {
        content: at(|o| &o.content)?,
        opening: at(|o| &o.opening)?,
    })
}

use crate::qwen_transfer::paired::axes::Axes;

#[derive(Debug, Clone, PartialEq)]
/// Desired correction and squared norms in the native units of each
/// channel. Unmapped donor directions and orthogonal native changes are
/// reported separately from the attainable correction.
pub struct Target {
    pub residual: [Vec<f64>; 3],
    pub donor_sq: [f64; 3],
    pub mapped_sq: [f64; 3],
    pub native_outside_sq: [f64; 3],
}

fn sq_norm_scaled(values: &[f64], scale: f64) -> Result<f64, &'static str> {
    let mut acc = 0.0_f64;
    for &x in values {
        if !x.is_finite() {
            return Err("non-finite contrast value");
        }
        let v = x * scale;
        let sq = v * v;
        acc += sq;
        if !v.is_finite() || !sq.is_finite() || !acc.is_finite() {
            return Err("contrast norm overflow");
        }
    }
    Ok(acc)
}

impl Change {
    /// Use frames and positive units fixed independently of the history.
    /// Project the full response. A zero residual can mean that the frame
    /// missed all donor energy. Always inspect coverage alongside the fit.
    pub fn target(&self, axes: &[Axes; 3], units: [f64; 3]) -> Result<Target, &'static str> {
        let mut residual: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut donor_sq = [0.0_f64; 3];
        let mut mapped_sq = [0.0_f64; 3];
        let mut native_outside_sq = [0.0_f64; 3];
        for i in 0..3 {
            let unit = units[i];
            if !unit.is_finite() || unit <= 0.0 {
                return Err("units must be finite and positive");
            }
            let donor = &self.actual[i];
            let native = &self.native[i];
            if donor.is_empty()
                || native.is_empty()
                || native.iter().any(|v| v.unsigned_abs() > (1u64 << 53))
            {
                return Err("empty or out-of-range contrast channel");
            }
            let parent: Vec<f64> = native.iter().map(|&v| v as f64).collect();
            let zero_parent = vec![0.0_f64; parent.len()];
            let zero_donor = vec![0.0_f64; donor.len()];
            donor_sq[i] = sq_norm_scaled(donor, unit)?;
            let delta = axes[i].delta(donor, &parent, unit)?;
            let mapped = axes[i].target(donor, &zero_parent, unit)?;
            let outside = axes[i].target(&zero_donor, &parent, unit)?;
            if delta.len() != parent.len()
                || mapped.len() != parent.len()
                || outside.len() != parent.len()
            {
                return Err("target width mismatch");
            }
            mapped_sq[i] = sq_norm_scaled(&mapped, 1.0)?;
            native_outside_sq[i] = sq_norm_scaled(&outside, 1.0)?;
            residual[i] = delta;
        }
        Ok(Target {
            residual,
            donor_sq,
            mapped_sq,
            native_outside_sq,
        })
    }
}

#[cfg(test)]
mod target_tests {
    use super::*;

    fn swap_axes() -> Axes {
        Axes::new(
            &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
            &[vec![0.0, -1.0, 0.0], vec![1.0, 0.0, 0.0]],
            1e-9,
        )
        .unwrap()
    }

    #[test]
    fn signed_swap_missed_donor_and_orthogonal_preservation() {
        let axes = [swap_axes(), swap_axes(), swap_axes()];
        let mut ch = Change {
            actual: [
                vec![3.0, 4.0, 5.0],
                vec![0.0, 0.0, 3.0],
                vec![1.0, 0.0, 0.0],
            ],
            native: [vec![10, 20, 7], vec![1, 2, -4], vec![0, 0, 5]],
            neutral: [vec![99.0; 3], vec![99.0; 3], vec![99.0; 3]],
            signed: [vec![-99.0; 3], vec![-99.0; 3], vec![-99.0; 3]],
            gate: vec![0.0],
            gate_neutral: vec![0.0],
            injection: [0.0; 4],
        };
        let out = ch.target(&axes, [2.0, 2.0, 1.0]).unwrap();
        for (a, b) in out.residual[0].iter().zip([-2.0, -26.0, 0.0]) {
            assert!((a - b).abs() < 1e-9);
        }
        assert!((out.donor_sq[0] - 200.0).abs() < 1e-9);
        assert!((out.mapped_sq[0] - 100.0).abs() < 1e-9);
        assert!((out.native_outside_sq[0] - 49.0).abs() < 1e-9);
        assert!((out.donor_sq[1] - 36.0).abs() < 1e-9 && out.mapped_sq[1].abs() < 1e-9);
        assert!((out.native_outside_sq[1] - 16.0).abs() < 1e-9 && out.residual[1][2].abs() < 1e-9);
        for bad in [
            [0.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
            [f64::NAN, 1.0, 1.0],
            [f64::INFINITY, 1.0, 1.0],
        ] {
            assert!(ch.target(&axes, bad).is_err());
        }
        ch.actual[0][0] = 1e200;
        assert!(ch.target(&axes, [1e200, 1.0, 1.0]).is_err());
    }
}

#[cfg(test)]
fn synthetic_block() -> LearnedBlock {
    use crate::TernaryBitPlaneMatrix as Matrix;
    let mut b = LearnedBlock {
        w_conv: vec![],
        w_rotor: vec![],
        w_sh_k: vec![],
        w_sh_q: vec![],
        w_sh_out: vec![],
        router_bias: vec![],
        w_attn_q: Matrix::zeros(512, CHANNELS),
        w_attn_k: Matrix::zeros(512, CHANNELS),
        w_attn_v: Matrix::zeros(CHANNELS, CHANNELS),
        w_gate: Matrix::zeros(0, CHANNELS),
        shared_up: Matrix::zeros(0, CHANNELS),
        shared_down: Matrix::zeros(CHANNELS, 0),
        experts_up: vec![],
        experts_down: vec![],
    };
    b.w_attn_q.pos_bits[..CHANNELS / 64].fill(0x5555_5555_5555_5555);
    b.w_attn_k.pos_bits[..CHANNELS / 64].fill(0xaaaa_aaaa_aaaa_aaaa);
    b.w_attn_q.row_scale_q15[0] = 512;
    b.w_attn_k.row_scale_q15[0] = 512;
    b
}

#[cfg(test)]
mod endpoint_tests {
    use super::*;

    #[test]
    fn independent_endpoints_and_rejections() {
        let block = super::synthetic_block();
        let gamma = vec![1.0_f32; STREAMS * CHANNELS];
        let (mut down, mut up) = (vec![0.0_f32; (256 + 4) * 8192], vec![0.0_f32; 8192 * 256]);
        down[0] = 0.25;
        up[0] = 0.125;
        let mut fused = vec![0.0_f32; 6 * CHANNELS * CHANNELS];
        for r in [0, 2048, 4096, 8192] {
            fused[r * CHANNELS] = 1.0;
        }
        let (mixer, incoming) = (
            Mixer::new(0, &gamma, &down, &up).unwrap(),
            Incoming::new(&fused).unwrap(),
        );
        let (ns, ds) = (
            Span {
                tokens: 5,
                last_content: 2,
            },
            Span {
                tokens: 4,
                last_content: 1,
            },
        );
        let mut carrier = vec![0_i32; ns.tokens * CHANNELS];
        let o0 = (ns.tokens - 1) * CHANNELS;
        for i in (0..CHANNELS).step_by(2) {
            carrier[o0 + i] = 356;
            carrier[o0 + i + 1] = -156;
        }
        let mut streams = vec![0.0_f32; ds.tokens * STREAMS * CHANNELS];
        let d0 = ds.last_content * STREAMS * CHANNELS;
        streams[d0] = 2.0;
        let carrier_ref = vec![0; carrier.len()];
        let streams_ref = vec![0.; streams.len()];
        let pair = Replay {
            native: ns,
            donor: ds,
            reference: Trajectory {
                carrier: &carrier_ref,
                streams: &streams_ref,
            },
            changed: Trajectory {
                carrier: &carrier,
                streams: &streams,
            },
        }
        .project(&block, &mixer, &incoming)
        .unwrap();
        let obs = &pair.changed;
        let level = movement([&pair; 4], Component::Level).unwrap();
        assert_eq!(
            level.content.actual[0][0],
            4.0 * obs.content.donor.actual[0][0]
        );
        assert_ne!(level.content.actual[0][0], 0.0);
        assert_eq!(level.opening.native[0][0], 16384);
        assert_eq!(level.opening.actual[0][0], 0.0);
        assert_eq!(level.content.native[0][0], 0);
        assert!(obs.content_mix.actual.mixed[0] > 0.0);
        let z_nat = consumer::consume(&block, &carrier[..CHANNELS]).unwrap();
        let nz_nat = consumer::consume(&block, &carrier[o0..o0 + CHANNELS]).unwrap();
        assert_eq!(
            (nz_nat.q[0], nz_nat.k[0], z_nat.q[0], z_nat.k[0]),
            (4096, -4096, 0, 0)
        );
        let dr = &streams[d0..d0 + STREAMS * CHANNELS];
        let ds_c = [
            &dr[..CHANNELS],
            &dr[CHANNELS..2 * CHANNELS],
            &dr[2 * CHANNELS..3 * CHANNELS],
            &dr[3 * CHANNELS..4 * CHANNELS],
        ];
        let nz_don = incoming
            .project(
                &mixer
                    .effect(
                        Site {
                            block: 0,
                            native: ns.last_content,
                            donor: ds.last_content,
                            visible_at: ns.last_content,
                        },
                        ds_c,
                    )
                    .unwrap(),
            )
            .unwrap();
        let z_don = incoming
            .project(
                &mixer
                    .effect(
                        Site {
                            block: 0,
                            native: ns.tokens - 1,
                            donor: ds.tokens - 1,
                            visible_at: ns.tokens - 1,
                        },
                        [&streams[..CHANNELS]; STREAMS],
                    )
                    .unwrap(),
            )
            .unwrap();
        for (observed, expected) in [
            (&obs.content.native, &z_nat),
            (&obs.opening.native, &nz_nat),
        ] {
            assert_eq!(observed.normed, expected.normed);
            assert_eq!(observed.code, expected.code);
            assert_eq!(observed.q, expected.q);
            assert_eq!(observed.k, expected.k);
            assert_eq!(observed.v, expected.v);
        }
        assert_eq!(obs.content.donor, nz_don);
        assert_eq!(obs.opening.donor, z_don);
        assert_ne!(obs.content.donor, obs.opening.donor);
        assert_ne!(obs.opening.native.normed, obs.content.native.normed);
        for bad in [
            Span {
                tokens: 0,
                last_content: 0,
            },
            Span {
                tokens: 2,
                last_content: 1,
            },
            Span {
                tokens: 4,
                last_content: 0,
            },
            Span {
                tokens: 4,
                last_content: 3,
            },
            Span {
                tokens: 4,
                last_content: 4,
            },
            Span {
                tokens: usize::MAX,
                last_content: 1,
            },
        ] {
            assert!(observe(bad, ds, &carrier, &streams, &block, &mixer, &incoming).is_err());
            assert!(observe(ns, bad, &carrier, &streams, &block, &mixer, &incoming).is_err());
        }
        assert!(observe(
            ns,
            ds,
            &carrier[..carrier.len() - 1],
            &streams,
            &block,
            &mixer,
            &incoming
        )
        .is_err());
        assert!(observe(
            ns,
            ds,
            &carrier,
            &streams[..streams.len() - 1],
            &block,
            &mixer,
            &incoming
        )
        .is_err());
        let (mut ec, mut es) = (carrier.clone(), streams.clone());
        ec.push(0);
        es.push(0.0);
        assert!(observe(ns, ds, &ec, &streams, &block, &mixer, &incoming).is_err());
        assert!(observe(ns, ds, &carrier, &es, &block, &mixer, &incoming).is_err());
        carrier[0] = 32768;
        assert!(observe(ns, ds, &carrier, &streams, &block, &mixer, &incoming).is_err());
        carrier[0] = 0;
        streams[0] = f32::NAN;
        assert!(observe(ns, ds, &carrier, &streams, &block, &mixer, &incoming).is_err());
        streams[0] = 0.0;
        streams[2 * STREAMS * CHANNELS] = f32::INFINITY;
        assert!(observe(ns, ds, &carrier, &streams, &block, &mixer, &incoming).is_err());
    }
}

#[cfg(test)]
mod contrast_tests {
    use super::*;

    const W: [[i64; 4]; 4] = [[1, 1, 1, 1], [-1, -1, 1, 1], [-1, 1, -1, 1], [1, -1, -1, 1]];
    const COMPS: [Component; 4] = [
        Component::Level,
        Component::History,
        Component::Request,
        Component::Interaction,
    ];

    fn mk(a: f64, n: f64, z: f64, zn: f64, inj: [f64; 4], qkv: [i32; 3]) -> Observation {
        let mk3 = |b: f64, s: f64| -> [Vec<f64>; 3] {
            [
                (0..CHANNELS).map(|i| b + s * (i % 7) as f64).collect(),
                (0..CHANNELS)
                    .map(|i| b + 1.0 + s * (i % 5) as f64)
                    .collect(),
                (0..CHANNELS * 2)
                    .map(|i| b + 2.0 + s * (i % 9) as f64)
                    .collect(),
            ]
        };
        let (actual, neutral) = (mk3(a, 0.25), mk3(n, 0.125));
        let signed = std::array::from_fn(|p| {
            actual[p]
                .iter()
                .zip(&neutral[p])
                .map(|(x, y)| x - y)
                .collect()
        });
        Observation {
            donor: Actions {
                actual,
                neutral,
                signed,
                injection: inj,
                z: (0..CHANNELS * 2)
                    .map(|i| z + 0.25 * (i % 5) as f64)
                    .collect(),
                z_neutral: (0..CHANNELS * 2)
                    .map(|i| zn + 0.125 * (i % 3) as f64)
                    .collect(),
            },
            native: Projection {
                normed: vec![1; CHANNELS],
                code: vec![2; CHANNELS],
                q: (0..512).map(|i| qkv[0] + (i % 7) as i32).collect(),
                k: (0..512).map(|i| qkv[1] + (i % 5) as i32).collect(),
                v: (0..CHANNELS).map(|i| qkv[2] + (i % 9) as i32).collect(),
            },
        }
    }

    fn base_rows() -> [Observation; 4] {
        [
            mk(1.0, 0.5, 2.0, 1.0, [0.25, 0.5, 0.75, 1.0], [10, -20, 30]),
            mk(2.5, 1.0, 3.5, 1.5, [0.5, 0.25, 1.25, 1.5], [15, -10, 45]),
            mk(4.0, 2.5, 5.0, 3.0, [0.75, 1.0, 0.5, 1.75], [25, 5, -15]),
            mk(9.5, 6.0, 11.5, 7.5, [1.5, 1.75, 1.0, 2.0], [60, 40, 10]),
        ]
    }

    #[test]
    fn lossless_inverse_all_fields() {
        let obs = base_rows();
        let cs = COMPS.map(|c| change([&obs[0], &obs[1], &obs[2], &obs[3]], c).unwrap());
        for c in &cs {
            assert_eq!(
                [c.actual[0].len(), c.actual[1].len(), c.actual[2].len()],
                [CHANNELS, CHANNELS, CHANNELS * 2]
            );
            assert_eq!(
                [c.gate.len(), c.gate_neutral.len()],
                [CHANNELS * 2, CHANNELS * 2]
            );
            assert_eq!(
                [c.native[0].len(), c.native[1].len(), c.native[2].len()],
                [512, 512, CHANNELS]
            );
        }
        for r in 0..4 {
            for p in 0..3 {
                for i in 0..obs[r].donor.actual[p].len() {
                    assert_eq!(
                        (0..4)
                            .map(|k| W[k][r] as f64 * cs[k].actual[p][i])
                            .sum::<f64>(),
                        4.0 * obs[r].donor.actual[p][i]
                    );
                    assert_eq!(
                        (0..4)
                            .map(|k| W[k][r] as f64 * cs[k].neutral[p][i])
                            .sum::<f64>(),
                        4.0 * obs[r].donor.neutral[p][i]
                    );
                    assert_eq!(
                        (0..4)
                            .map(|k| W[k][r] as f64 * cs[k].signed[p][i])
                            .sum::<f64>(),
                        4.0 * obs[r].donor.signed[p][i]
                    );
                }
            }
            for i in 0..CHANNELS * 2 {
                assert_eq!(
                    (0..4).map(|k| W[k][r] as f64 * cs[k].gate[i]).sum::<f64>(),
                    4.0 * obs[r].donor.z[i]
                );
                assert_eq!(
                    (0..4)
                        .map(|k| W[k][r] as f64 * cs[k].gate_neutral[i])
                        .sum::<f64>(),
                    4.0 * obs[r].donor.z_neutral[i]
                );
            }
            for s in 0..STREAMS {
                assert_eq!(
                    (0..4)
                        .map(|k| W[k][r] as f64 * cs[k].injection[s])
                        .sum::<f64>(),
                    4.0 * obs[r].donor.injection[s]
                );
            }
            let src = [&obs[r].native.q, &obs[r].native.k, &obs[r].native.v];
            for p in 0..3 {
                for i in 0..src[p].len() {
                    assert_eq!(
                        (0..4).map(|k| W[k][r] * cs[k].native[p][i]).sum::<i64>(),
                        4 * i64::from(src[p][i])
                    );
                }
            }
        }
    }

    #[test]
    fn pair_order_neutral_interaction_and_fixed_vs_relative() {
        let obs = base_rows();
        let orig = COMPS.map(|c| change([&obs[0], &obs[1], &obs[2], &obs[3]], c).unwrap());
        let swap = COMPS.map(|c| change([&obs[1], &obs[0], &obs[2], &obs[3]], c).unwrap());
        for k in [0, 1] {
            assert_eq!(
                (
                    &orig[k].actual,
                    &orig[k].gate,
                    orig[k].injection,
                    &orig[k].native
                ),
                (
                    &swap[k].actual,
                    &swap[k].gate,
                    swap[k].injection,
                    &swap[k].native
                )
            );
        }
        assert_eq!(
            swap[2].actual[0][0] - orig[2].actual[0][0],
            2.0 * (obs[0].donor.actual[0][0] - obs[1].donor.actual[0][0])
        );
        assert_eq!(
            swap[3].native[0][0] - orig[3].native[0][0],
            2 * i64::from(obs[1].native.q[0] - obs[0].native.q[0])
        );
        let neu = [
            mk(2.5, 1.0, 2.0, 1.0, [0.5; 4], [1, 2, 3]),
            mk(3.0, 1.5, 2.5, 1.5, [0.5; 4], [1, 2, 3]),
            mk(3.5, 2.0, 3.0, 2.0, [0.5; 4], [1, 2, 3]),
            mk(8.0, 6.5, 7.5, 6.5, [0.5; 4], [1, 2, 3]),
        ];
        let nr = [&neu[0], &neu[1], &neu[2], &neu[3]];
        let (lvl, hist, req, inter) = (
            change(nr, COMPS[0]).unwrap(),
            change(nr, COMPS[1]).unwrap(),
            change(nr, COMPS[2]).unwrap(),
            change(nr, COMPS[3]).unwrap(),
        );
        assert_eq!(
            (lvl.signed[0][0], hist.signed[0][0], req.signed[0][0]),
            (6.0, 0.0, 0.0)
        );
        assert!(inter.signed.iter().all(|v| v.iter().all(|&x| x == 0.0)));
        assert_eq!(
            (
                inter.neutral[0][0],
                inter.actual[0][0],
                inter.gate[0],
                inter.gate_neutral[0]
            ),
            (4.0, 4.0, 4.0, 4.0)
        );
        let sh = [
            mk(4.5, 3.0, 4.0, 3.0, [0.75; 4], [8, 9, 10]),
            mk(5.0, 3.5, 4.5, 3.5, [0.75; 4], [8, 9, 10]),
            mk(5.5, 4.0, 5.0, 4.0, [0.75; 4], [8, 9, 10]),
            mk(10.0, 8.5, 9.5, 8.5, [0.75; 4], [8, 9, 10]),
        ];
        let sr = [&sh[0], &sh[1], &sh[2], &sh[3]];
        assert_eq!(
            (
                change(sr, COMPS[0]).unwrap().actual[0][0] - lvl.actual[0][0],
                change(sr, COMPS[0]).unwrap().native[0][0] - lvl.native[0][0]
            ),
            (8.0, 28)
        );
        for c in [
            Component::History,
            Component::Request,
            Component::Interaction,
        ] {
            let (a, b) = (change(nr, c).unwrap(), change(sr, c).unwrap());
            assert_eq!(
                (
                    &a.actual,
                    &a.neutral,
                    &a.signed,
                    &a.gate,
                    a.injection,
                    &a.native
                ),
                (
                    &b.actual,
                    &b.neutral,
                    &b.signed,
                    &b.gate,
                    b.injection,
                    &b.native
                )
            );
        }
    }

    #[test]
    fn malformed_nonfinite_and_extreme_controls() {
        let check_err = |f: fn(&mut [Observation; 4]), c: Component| {
            let mut o = base_rows();
            f(&mut o);
            assert!(change([&o[0], &o[1], &o[2], &o[3]], c).is_err());
        };
        check_err(
            |o| {
                o[3].donor.actual[2].pop();
            },
            Component::Level,
        );
        check_err(
            |o| {
                o[3].donor.signed[2].pop();
            },
            Component::Level,
        );
        check_err(
            |o| {
                o[3].donor.z_neutral.pop();
            },
            Component::Level,
        );
        check_err(
            |o| {
                o[3].native.v.pop();
            },
            Component::Level,
        );
        check_err(
            |o| {
                o[3].donor.z_neutral[CHANNELS * 2 - 1] = f64::NAN;
            },
            Component::Interaction,
        );
        check_err(
            |o| {
                o[2].donor.z[0] = f64::NEG_INFINITY;
            },
            Component::Request,
        );
        check_err(
            |o| {
                o[1].donor.injection[3] = f64::INFINITY;
            },
            Component::History,
        );
        check_err(
            |o| {
                for x in o {
                    x.donor.actual[2][CHANNELS * 2 - 1] = f64::MAX;
                    x.donor.neutral[2][CHANNELS * 2 - 1] = 0.0;
                    x.donor.signed[2][CHANNELS * 2 - 1] = f64::MAX;
                }
            },
            Component::Level,
        );
        check_err(
            |o| {
                for x in o {
                    x.donor.actual[0][0] = f64::MIN;
                    x.donor.neutral[0][0] = 0.0;
                    x.donor.signed[0][0] = f64::MIN;
                }
            },
            Component::Level,
        );
        let mut o = base_rows();
        for x in &mut o {
            x.native.q.fill(i32::MIN);
            x.native.k.fill(i32::MAX);
            x.native.v.fill(i32::MIN);
        }
        let out = change([&o[0], &o[1], &o[2], &o[3]], Component::Level).unwrap();
        assert_eq!(
            (
                out.native[0][0],
                out.native[1][0],
                out.native[2][CHANNELS - 1]
            ),
            (
                4 * i64::from(i32::MIN),
                4 * i64::from(i32::MAX),
                4 * i64::from(i32::MIN)
            )
        );
    }
}

#[cfg(test)]
mod movement_tests {
    use super::*;
    use crate::qwen_transfer::mixer::Readout;
    fn eff() -> Effect {
        let r = || Readout {
            mixed: vec![0.0; CHANNELS],
            injection: None,
        };
        Effect {
            actual: r(),
            neutral: r(),
            signed: r(),
        }
    }
    fn obs(
        a: f64,
        n: f64,
        s: f64,
        z: (f64, f64),
        zn: (f64, f64),
        inj: [f64; 4],
        nat: i32,
    ) -> Observation {
        let tri = |v| [vec![v; CHANNELS], vec![v; CHANNELS], vec![v; CHANNELS * 2]];
        let (mut zv, mut znv) = (vec![0.0; CHANNELS * 2], vec![0.0; CHANNELS * 2]);
        zv[0] = z.0;
        zv[1] = z.1;
        znv[0] = zn.0;
        znv[1] = zn.1;
        Observation {
            donor: Actions {
                actual: tri(a),
                neutral: tri(n),
                signed: tri(s),
                z: zv,
                z_neutral: znv,
                injection: inj,
            },
            native: Projection {
                normed: vec![nat; CHANNELS],
                code: vec![nat; CHANNELS],
                q: vec![nat; 512],
                k: vec![nat; 512],
                v: vec![nat; CHANNELS],
            },
        }
    }
    fn pair(rc: Observation, cc: Observation, ro: Observation, co: Observation) -> Paired {
        Paired {
            reference: Observed {
                content: rc,
                opening: ro,
                content_mix: eff(),
                opening_mix: eff(),
            },
            changed: Observed {
                content: cc,
                opening: co,
                content_mix: eff(),
                opening_mix: eff(),
            },
        }
    }
    #[test]
    fn unchanged_nonzero_signed_interaction_yields_zero() {
        let s = [1.0, -2.0, -3.0, 5.0];
        let p: [Paired; 4] = std::array::from_fn(|i| {
            let mk = || {
                obs(
                    2.0 + s[i],
                    2.0,
                    s[i],
                    (3.0, -1.5),
                    (2.5, -0.5),
                    [0.2, 0.4, 0.8, 1.2],
                    -4 + i as i32,
                )
            };
            pair(mk(), mk(), mk(), mk())
        });
        for w in [
            Component::Level,
            Component::History,
            Component::Request,
            Component::Interaction,
        ] {
            let m = movement([&p[0], &p[1], &p[2], &p[3]], w).unwrap();
            for ch in [&m.content, &m.opening] {
                assert!(ch
                    .actual
                    .iter()
                    .chain(&ch.neutral)
                    .chain(&ch.signed)
                    .flatten()
                    .all(|&x| x == 0.0));
                assert!(ch.gate.iter().chain(&ch.gate_neutral).all(|&x| x == 0.0));
                assert_eq!(ch.injection, [0.0; 4]);
                assert!(ch.native.iter().flatten().all(|&x| x == 0));
            }
        }
    }
    #[test]
    fn zero_signed_and_fixed_input_neutral_both_directions() {
        let (d, nd) = ([1.0, 2.0, 4.0, 8.0], [-12, -5, -9, -16]);
        for sign in [1.0_f64, -1.0] {
            let p: [Paired; 4] = std::array::from_fn(|i| {
                let (b, sd) = (3.0 + i as f64, sign * d[i]);
                let rc = obs(b, b, 0.0, (2.5, -1.5), (2.5, -1.5), [0.5; 4], 10);
                let cc = obs(
                    b + sd,
                    b + sd,
                    0.0,
                    (2.5 + sd, -1.5),
                    (2.5 + sd, -1.5),
                    [0.5; 4],
                    10 + sign as i32 * nd[i],
                );
                let ro = obs(b, b, 0.0, (2.5, -1.5), (2.5, -1.5), [0.5; 4], 10);
                let co = obs(b, b + sd, -sd, (2.5, -1.5), (2.5 + sd, -1.5), [0.5; 4], 10);
                pair(rc, cc, ro, co)
            });
            for (w, exp, nexp) in [
                (Component::Level, 15.0, -42),
                (Component::History, 9.0, -8),
                (Component::Request, 5.0, 0),
                (Component::Interaction, 3.0, -14),
            ] {
                let m = movement([&p[0], &p[1], &p[2], &p[3]], w).unwrap();
                let (e, ne) = (sign * exp, sign as i64 * nexp);
                assert!(m
                    .content
                    .actual
                    .iter()
                    .chain(&m.content.neutral)
                    .all(|v| v[0] == e));
                assert!(
                    m.content.signed.iter().all(|v| v[0] == 0.0)
                        && m.content.native.iter().all(|v| v[0] == ne)
                );
                assert_eq!((m.content.gate[0], m.content.gate_neutral[0]), (e, e));
                assert!(
                    m.opening.actual.iter().all(|v| v[0] == 0.0)
                        && m.opening.neutral.iter().all(|v| v[0] == e)
                        && m.opening.signed.iter().all(|v| v[0] == -e)
                );
                assert_eq!((m.opening.gate[0], m.opening.gate_neutral[0]), (0.0, e));
            }
        }
    }
    #[test]
    fn big_common_offsets_and_z_bounds() {
        let (half, big) = ((1u64 << 51) as f64, (1u64 << 52) as f64);
        assert_eq!((big + 1.0) + big + big + big - (big + big + big + big), 0.0);
        let p: [Paired; 4] = std::array::from_fn(|i| {
            let d = if i == 0 { 1.0 } else { 0.0 };
            let r = || {
                obs(
                    big,
                    half,
                    half,
                    (big, -big),
                    (3.5, -2.5),
                    [0.25, 0.5, 1.0, 1.5],
                    -7,
                )
            };
            let c = || {
                obs(
                    big + d,
                    half + 0.5 * d,
                    half + 0.5 * d,
                    (big + d, -big - d),
                    (3.5 + d, -2.5 - d),
                    [0.25 + 0.25 * d, 0.5, 1.0, 1.5],
                    -7 - 3 * d as i32,
                )
            };
            pair(r(), c(), r(), c())
        });
        let m = movement([&p[0], &p[1], &p[2], &p[3]], Component::Level).unwrap();
        assert!(
            m.content.actual.iter().all(|v| v[0] == 1.0)
                && m.content
                    .neutral
                    .iter()
                    .chain(&m.content.signed)
                    .all(|v| v[0] == 0.5)
        );
        assert_eq!(
            (
                m.content.gate[0],
                m.content.gate[1],
                m.content.gate_neutral[0],
                m.content.gate_neutral[1]
            ),
            (1.0, -1.0, 1.0, -1.0)
        );
        assert_eq!(m.content.injection, [0.25, 0.0, 0.0, 0.0]);
        assert!(m.content.native.iter().all(|v| v[0] == -3));
    }
    #[test]
    fn rejects_malformed_nonfinite_and_overflow() {
        let cases: [fn(&mut [Paired; 4]); 5] = [
            |p| {
                p[0].changed.content.donor.actual[0].pop();
            },
            |p| {
                p[0].changed.opening.native.q.pop();
            },
            |p| {
                p[0].changed.content.donor.z[0] = f64::NAN;
            },
            |p| {
                p[0].changed.content.donor.actual[0][0] = f64::MAX;
                p[0].reference.content.donor.actual[0][0] = -f64::MAX;
            },
            |p| {
                for r in p.iter_mut() {
                    r.changed.content.donor.actual[0][0] = f64::MAX / 2.0;
                    r.reference.content.donor.actual[0][0] = 0.0;
                }
            },
        ];
        for mutate in cases {
            let mut p: [Paired; 4] = std::array::from_fn(|_| {
                let z = || obs(1.0, 1.0, 0.0, (2.5, -1.5), (2.5, -1.5), [0.5; 4], 0);
                pair(z(), z(), z(), z())
            });
            mutate(&mut p);
            // Isolate subtraction and accumulation overflow from a malformed
            // per-input decomposition.
            for pair in &mut p {
                for row in [&mut pair.reference.content, &mut pair.changed.content] {
                    if let Some(v) = row.donor.actual[0].first() {
                        row.donor.signed[0][0] = *v - row.donor.neutral[0][0];
                    }
                }
            }
            assert!(movement([&p[0], &p[1], &p[2], &p[3]], Component::Level).is_err());
        }
    }
}
