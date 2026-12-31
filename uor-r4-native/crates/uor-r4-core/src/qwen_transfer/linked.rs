use super::{
    action::{Donor, Native},
    axes::Axes,
    Boundary, PairedFit,
};
use crate::qwen_transfer::{
    history::History,
    incoming::{Actions, Incoming},
    mixer::Mixer,
    Site,
};

const NATIVE_LENS: [usize; 3] = [512, 512, 2048];
const MAX_WIDTH: usize = 64;

#[derive(Clone, Copy, Debug)]
pub struct Endpoint<'a> {
    pub site: Site,
    pub streams: [&'a [f32]; 4],
}

#[derive(Clone, Copy)]
pub struct Frame<'a> {
    pub axes: [&'a Axes; 3],
    pub units: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Actual,
    Neutral,
    Reversed,
}

fn check_actions(act: &Actions, lens: [usize; 3], source: Source) -> Result<(), &'static str> {
    for l in 0..3 {
        let (a, n) = (&act.actual[l], &act.neutral[l]);
        if a.is_empty() || a.len() != lens[l] || a.len() != n.len() {
            return Err("mismatched donor lane width");
        }
        for (&av, &nv) in a.iter().zip(n.iter()) {
            if !av.is_finite() || !nv.is_finite() {
                return Err("non-finite donor value");
            }
            if matches!(source, Source::Reversed) && !(2.0 * nv - av).is_finite() {
                return Err("non-finite reversed donor value");
            }
        }
    }
    Ok(())
}

impl Source {
    fn target(self, act: &Actions) -> Result<Donor, &'static str> {
        let lens = [
            act.actual[0].len(),
            act.actual[1].len(),
            act.actual[2].len(),
        ];
        check_actions(act, lens, self)?;
        let lane = |l: usize| match self {
            Source::Actual => act.actual[l].clone(),
            Source::Neutral => act.neutral[l].clone(),
            Source::Reversed => act.actual[l]
                .iter()
                .zip(&act.neutral[l])
                .map(|(&a, &n)| 2.0 * n - a)
                .collect(),
        };
        Ok([lane(0), lane(1), lane(2)])
    }
}

fn validate_endpoints(
    histories: &[History<'_>; 4],
    endpoints: &[[Endpoint<'_>; 4]; 2],
) -> Result<(), &'static str> {
    for h in 0..4 {
        let hist = &histories[h];
        if hist.ids.len() < 2 || hist.ids.len() != hist.roles.len() {
            return Err("invalid history length");
        }
        if hist.roles.iter().any(|&r| r > 1) {
            return Err("invalid history role");
        }
        let [u_pos, a_pos] = hist.sites;
        if u_pos >= a_pos || a_pos != hist.ids.len() - 1 {
            return Err("invalid history sites");
        }
        if hist.roles[u_pos] != 0
            || hist.roles[a_pos] != 1
            || hist.roles[u_pos..=a_pos]
                .windows(2)
                .any(|pair| pair == [1, 0])
        {
            return Err("history sites do not match roles");
        }
        for earlier in &histories[..h] {
            let end = earlier.sites[0];
            if earlier.ids[..=end] == hist.ids[..=u_pos]
                && earlier.roles[..=end] == hist.roles[..=u_pos]
            {
                return Err("duplicate first-site causal prefix");
            }
        }
        let (u, a) = (endpoints[0][h].site, endpoints[1][h].site);
        if u.block != 0 || a.block != 0 {
            return Err("endpoint block must be zero");
        }
        if u.native != u.visible_at
            || u.native != u_pos
            || a.native != a.visible_at
            || a.native != a_pos
        {
            return Err("endpoint native site mismatch");
        }
        if u.native >= a.native || u.donor >= a.donor {
            return Err("endpoint sites must strictly increase");
        }
    }
    Ok(())
}

fn project_role(
    mixer: &Mixer<'_>,
    receiver: &Incoming<'_>,
    eps: &[Endpoint<'_>; 4],
) -> Result<[Actions; 4], &'static str> {
    let p = |ep: &Endpoint<'_>| receiver.project(&mixer.effect(ep.site, ep.streams)?);
    Ok([p(&eps[0])?, p(&eps[1])?, p(&eps[2])?, p(&eps[3])?])
}

/// Project four ordered histories at each of two boundaries. The caller
/// establishes the visible byte and role alignment, tokenizer provenance
/// and donor stream identity. User separators may follow the first site,
/// but there is only one switch to Assistant from that site onward.
pub fn project_four(
    mixer: &Mixer<'_>,
    receiver: &Incoming<'_>,
    histories: &[History<'_>; 4],
    endpoints: &[[Endpoint<'_>; 4]; 2],
) -> Result<[[Actions; 4]; 2], &'static str> {
    validate_endpoints(histories, endpoints)?;
    Ok([
        project_role(mixer, receiver, &endpoints[0])?,
        project_role(mixer, receiver, &endpoints[1])?,
    ])
}

fn check_native(n: &Native) -> Result<(), &'static str> {
    if (0..3).all(|l| n[l].len() == NATIVE_LENS[l]) {
        Ok(())
    } else {
        Err("invalid native lane length")
    }
}

impl PairedFit {
    /// Fit both boundaries together in the caller's fixed quartet order.
    /// Supply absolute native responses per shared direction, not deltas.
    /// Either both roles contribute or the fit remains unchanged.
    pub fn add_linked(
        &mut self,
        frames: [Frame<'_>; 2],
        parent: &[[Native; 4]; 2],
        teacher: &[[Actions; 4]; 2],
        changed: &[[[Native; 4]; 2]],
        source: Source,
    ) -> Result<(), &'static str> {
        if !(1..=MAX_WIDTH).contains(&self.width) || changed.len() != self.width {
            return Err("invalid changed width");
        }
        for r in 0..2 {
            if !frames[r].units.iter().all(|u| u.is_finite() && *u > 0.0) {
                return Err("invalid frame units");
            }
            let lens = [
                teacher[r][0].actual[0].len(),
                teacher[r][0].actual[1].len(),
                teacher[r][0].actual[2].len(),
            ];
            for h in 0..4 {
                check_native(&parent[r][h])?;
                check_actions(&teacher[r][h], lens, source)?;
            }
        }
        for item in changed {
            for r in 0..2 {
                for h in 0..4 {
                    check_native(&item[r][h])?;
                }
            }
        }
        let mut next = self.clone();
        for (r, role) in [(0usize, Boundary::User), (1usize, Boundary::Assistant)] {
            let t = &teacher[r];
            let donor = [
                source.target(&t[0])?,
                source.target(&t[1])?,
                source.target(&t[2])?,
                source.target(&t[3])?,
            ];
            let role_changed: Vec<[Native; 4]> = changed.iter().map(|c| c[r].clone()).collect();
            next.add_actions(
                role,
                frames[r].axes,
                frames[r].units,
                &parent[r],
                &donor,
                &role_changed,
            )?;
        }
        *self = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_actions(actual: Donor, neutral: Donor) -> Actions {
        let signed = std::array::from_fn(|k| {
            actual[k]
                .iter()
                .zip(&neutral[k])
                .map(|(a, n)| a - n)
                .collect()
        });
        Actions {
            actual,
            neutral,
            signed,
            z: vec![],
            z_neutral: vec![],
            injection: [1.0; 4],
        }
    }

    #[test]
    fn source_reversal_and_checks() {
        let act = mk_actions(
            [vec![1.0, -2.0], vec![3.0], vec![4.5]],
            [vec![2.5, 0.5], vec![1.0], vec![2.0]],
        );
        assert_eq!(Source::Actual.target(&act).unwrap(), act.actual);
        assert_eq!(Source::Neutral.target(&act).unwrap(), act.neutral);
        assert_eq!(
            Source::Reversed.target(&act).unwrap(),
            [vec![4.0, 3.0], vec![-1.0], vec![-0.5]]
        );
        let bad_w = mk_actions(
            [vec![1.0], vec![1.0], vec![1.0]],
            [vec![1.0, 2.0], vec![1.0], vec![1.0]],
        );
        assert!(Source::Reversed.target(&bad_w).is_err());
        let bad_f = mk_actions(
            [vec![-f64::MAX], vec![0.0], vec![0.0]],
            [vec![f64::MAX], vec![0.0], vec![0.0]],
        );
        assert!(Source::Reversed.target(&bad_f).is_err());
    }

    #[test]
    fn ordered_prefixes_allow_user_separator_and_forbid_second_switch() {
        use crate::qwen_transfer::CHANNELS;
        let ids: [[u16; 10]; 4] =
            std::array::from_fn(|i| [1, 2, 3, 4, 5 + i as u16, 6, 7, 8, 9, 10]);
        let roles = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1];
        let histories = ids.each_ref().map(|row| History {
            ids: row,
            roles: &roles,
            sites: [4, 9],
        });
        let gamma = vec![1.0; 4 * CHANNELS];
        let down = vec![0.0; 260 * 4 * CHANNELS];
        let up = vec![0.0; 4 * CHANNELS * 256];
        let mixer = Mixer::new(0, &gamma, &down, &up).unwrap();
        let mut fused = vec![0.0; 6 * CHANNELS * CHANNELS];
        fused[0] = 1.0;
        let receiver = Incoming::new(&fused).unwrap();
        let mut x = [[0.0f32; CHANNELS]; 8];
        for (i, row) in x.iter_mut().enumerate() {
            row[0] = (i + 1) as f32;
        }
        let endpoints = std::array::from_fn(|r| {
            std::array::from_fn(|h| {
                let n = histories[h].sites[r];
                let streams = [&x[r * 4 + h][..]; 4];
                Endpoint {
                    site: Site {
                        block: 0,
                        native: n,
                        donor: n + 1,
                        visible_at: n,
                    },
                    streams,
                }
            })
        });
        let actions = project_four(&mixer, &receiver, &histories, &endpoints).unwrap();
        for r in 0..2 {
            for h in 0..4 {
                let v = f64::from(x[r * 4 + h][0]);
                let expected = 0.5 * v / (v * v / CHANNELS as f64 + 1e-6).sqrt();
                assert!((actions[r][h].actual[0][0] - expected).abs() < 1e-12);
            }
        }
        let mut invalid = histories;
        invalid[1] = histories[0];
        assert!(validate_endpoints(&invalid, &endpoints).is_err());
        invalid[1] = histories[1];
        invalid[1].roles = &[0, 0, 0, 0, 0, 1, 0, 1, 1, 1];
        assert!(validate_endpoints(&invalid, &endpoints).is_err());
        invalid[1] = histories[1];
        invalid[1].sites[1] = usize::MAX;
        assert!(validate_endpoints(&invalid, &endpoints).is_err());
        let mut bad = endpoints;
        bad[0][0].site.block = 1;
        assert!(validate_endpoints(&histories, &bad).is_err());
        bad = endpoints;
        bad[1][0].site.visible_at = 8;
        assert!(validate_endpoints(&histories, &bad).is_err());
        bad = endpoints;
        bad[1][0].site.donor = bad[0][0].site.donor;
        assert!(validate_endpoints(&histories, &bad).is_err());
    }

    #[test]
    fn both_roles_share_one_signed_solution_and_late_failure_is_atomic() {
        let axis = |k: usize| {
            let mut v = vec![0.0; NATIVE_LENS[k]];
            v[0] = 1.0;
            Axes::new(&[vec![1.0]], &[v], 1e-6).unwrap()
        };
        let axes = [axis(0), axis(1), axis(2)];
        let frame = Frame {
            axes: [&axes[0], &axes[1], &axes[2]],
            units: [1.0; 3],
        };
        let signs = [1, -1, -1, 1];
        let parent: [[Native; 4]; 2] =
            std::array::from_fn(|_| std::array::from_fn(|_| NATIVE_LENS.map(|n| vec![0; n])));
        let changed = [std::array::from_fn(|r| {
            std::array::from_fn(|h| {
                let mut row = parent[r][h].clone();
                for v in &mut row {
                    v[0] = signs[h] * (r as i32 + 1);
                }
                row
            })
        })];
        let teacher = std::array::from_fn(|r| {
            std::array::from_fn(|h| {
                let v = f64::from(signs[h]) * (r as f64 + 1.0) / 4.0;
                mk_actions(
                    std::array::from_fn(|_| vec![v]),
                    std::array::from_fn(|_| vec![0.0]),
                )
            })
        });
        let mut fitted = PairedFit::new(1).unwrap();
        for (source, expected) in [
            (Source::Actual, 0.25),
            (Source::Reversed, -0.25),
            (Source::Neutral, 0.0),
        ] {
            let mut fit = PairedFit::new(1).unwrap();
            fit.add_linked([frame; 2], &parent, &teacher, &changed, source)
                .unwrap();
            let result = fit.solve_joint(1e-6, 0.5).unwrap();
            assert!((result.weights[0] - expected).abs() < 1e-5);
            assert_eq!(result.improvement > 0.0, expected != 0.0);
            if source == Source::Actual {
                fitted = fit;
            }
        }
        let bad = Frame {
            axes: [&axes[0], &axes[1], &axes[0]],
            ..frame
        };
        let before = fitted.stats.clone();
        assert_eq!(
            fitted.add_linked([frame, bad], &parent, &teacher, &changed, Source::Reversed),
            Err("dimension mismatch")
        );
        assert_eq!(fitted.seen, [true, true]);
        for (old, now) in before.iter().zip(&fitted.stats) {
            assert_eq!(old.gram, now.gram);
            assert_eq!(old.rhs, now.rhs);
            assert_eq!(old.energy, now.energy);
        }
    }
}
