//! Signed scores over a bounded history for offline Qwen weight conversion.
//!
//! Stores fixed-point lifted keys and associated value vectors in a ring buffer,
//! precomputing Q30 complex clock phases per lag and evaluating exact signed
//! integer scores. A caller supplies the projected planes and their RMS scales.
//! The same key history can be read by several independently projected queries.
//! The caller owns the weighting rule, output gates and sequence boundaries.

const MAX_PLANES: usize = 512;
const Q30: i64 = 1i64 << 30;
const HALF_Q30: i64 = 1i64 << 29;
const Q60: i64 = 1i64 << 60;
const NORM_TOL: i64 = 1i64 << 32;

/// Lifted geometric representation across `P` harmonic planes.
///
/// Coordinates (`real`, `imag`, `fixed`) are signed Q20 values and `radius` is
/// a strictly positive independent Q28 scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lift<const P: usize> {
    pub real: [i32; P],
    pub imag: [i32; P],
    pub fixed: [i32; P],
    pub radius: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry<const P: usize, const V: usize> {
    key: Lift<P>,
    values: [i32; V],
}

/// Bounded lag window holding one shared key/value ring and precomputed Q30 phases.
///
/// Supports multiple distinct queries against the same retained key history,
/// visiting entries from most recent (`lag = 0`) to oldest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhasedWindow<const P: usize, const V: usize> {
    capacity: usize,
    position: usize,
    phases: Vec<(i32, i32)>,
    entries: Vec<Entry<P, V>>,
}

impl<const P: usize, const V: usize> PhasedWindow<P, V> {
    /// Creates a window with precomputed per-lag Q30 clock phases for all `P` planes.
    ///
    /// Each `(cos, sin)` increment must have component magnitudes `<= 2^30` and
    /// squared norm within `2^32` of `2^60`. Negative clock signs are preserved.
    pub fn new(increments: [(i32, i32); P], capacity: usize) -> Result<Self, &'static str> {
        if P == 0 || P > MAX_PLANES {
            return Err("plane count must be in 1..=512");
        }
        if capacity == 0 {
            return Err("capacity must be positive");
        }
        for &(c, s) in &increments {
            let (c64, s64) = (i64::from(c), i64::from(s));
            if c64.abs() > Q30 || s64.abs() > Q30 {
                return Err("increment component exceeds Q30 unit bound");
            }
            let norm_sq = c64 * c64 + s64 * s64;
            if (norm_sq - Q60).abs() > NORM_TOL {
                return Err("increment squared norm outside tolerance");
            }
        }
        let phase_len = capacity.checked_mul(P).ok_or("capacity overflow")?;
        let mut phases = Vec::new();
        phases
            .try_reserve_exact(phase_len)
            .map_err(|_| "capacity overflow")?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(capacity)
            .map_err(|_| "capacity overflow")?;

        for _ in 0..P {
            phases.push((Q30 as i32, 0));
        }
        for lag in 1..capacity {
            let prev = (lag - 1) * P;
            for (p, &(dc, ds)) in increments.iter().enumerate() {
                let (c, s) = phases[prev + p];
                let (c64, s64) = (i64::from(c), i64::from(s));
                let (dc64, ds64) = (i64::from(dc), i64::from(ds));
                let nc = (c64 * dc64 - s64 * ds64 + HALF_Q30) >> 30;
                let ns = (c64 * ds64 + s64 * dc64 + HALF_Q30) >> 30;
                let c_next = i32::try_from(nc).map_err(|_| "phase overflow")?;
                let s_next = i32::try_from(ns).map_err(|_| "phase overflow")?;
                phases.push((c_next, s_next));
            }
        }

        Ok(Self {
            capacity,
            position: 0,
            phases,
            entries,
        })
    }

    /// Returns the total number of accepted pushes since creation or last reset.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Returns the number of entries currently retained in the window.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no entries are currently retained.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears retained entries and resets the push counter while keeping precomputed phases.
    pub fn reset(&mut self) {
        self.entries.clear();
        self.position = 0;
    }

    /// Pushes a key and its exact value vector, evicting the oldest entry at capacity.
    ///
    /// Leaves the window and position counter unchanged if `key.radius <= 0` or
    /// the position counter would overflow.
    pub fn push(&mut self, key: Lift<P>, values: [i32; V]) -> Result<(), &'static str> {
        if key.radius <= 0 {
            return Err("key radius must be strictly positive");
        }
        let next_pos = self.position.checked_add(1).ok_or("position overflow")?;
        let slot = self.position % self.capacity;
        let entry = Entry { key, values };
        if self.entries.len() < self.capacity {
            self.entries.push(entry);
        } else {
            self.entries[slot] = entry;
        }
        self.position = next_pos;
        Ok(())
    }

    /// Visits all retained entries most recent first (`lag = 0` is current).
    ///
    /// Passes `(lag, score, values)` where `score` is the signed rounded harmonic
    /// inner product scaled by `2^32 / (query.radius * key.radius)`.
    /// This gives a Q20 score with the original factor of 1/16 for a
    /// 256-coordinate source head. The number of projected planes does
    /// not change the source scale. Each rotated dot and the final division
    /// use nearest-integer rounding with ties away from zero.
    pub fn visit(
        &self,
        query: &Lift<P>,
        mut visitor: impl FnMut(usize, i128, &[i32; V]),
    ) -> Result<(), &'static str> {
        if query.radius <= 0 {
            return Err("query radius must be strictly positive");
        }
        if self.entries.is_empty() {
            return Ok(());
        }
        let r_q = i128::from(query.radius);
        let mut slot = (self.position - 1) % self.capacity;
        for lag in 0..self.entries.len() {
            let entry = &self.entries[slot];
            let key = &entry.key;
            let lag_phases = &self.phases[lag * P..(lag + 1) * P];
            let mut total = 0i128;
            for (p, &(c, s)) in lag_phases.iter().enumerate() {
                let (qr, qi) = (i128::from(query.real[p]), i128::from(query.imag[p]));
                let (kr, ki) = (i128::from(key.real[p]), i128::from(key.imag[p]));
                let a = qr * kr + qi * ki;
                let b = qi * kr - qr * ki;
                let rot = div_round_ties_away(a * i128::from(c) + b * i128::from(s), 1i128 << 30);
                let fixed = i128::from(query.fixed[p]) * i128::from(key.fixed[p]);
                total += rot + fixed;
            }
            let denom = r_q * i128::from(key.radius);
            let score = div_round_ties_away(total * (1i128 << 32), denom);
            visitor(lag, score, &entry.values);
            slot = if slot == 0 {
                self.capacity - 1
            } else {
                slot - 1
            };
        }
        Ok(())
    }
}

fn div_round_ties_away(numer: i128, denom: i128) -> i128 {
    let q = numer / denom;
    let r = numer % denom;
    let threshold = (denom >> 1) + (denom & 1);
    if r >= threshold {
        q + 1
    } else if r <= -threshold {
        q - 1
    } else {
        q
    }
}

#[cfg(test)]
mod tests {
    use super::{Lift, PhasedWindow, Q30};

    const UNIT_Q20: i32 = 1 << 20;
    const UNIT_Q28: i64 = 1 << 28;

    fn lift1(real: i32, imag: i32, fixed: i32, radius: i64) -> Lift<1> {
        Lift {
            real: [real],
            imag: [imag],
            fixed: [fixed],
            radius,
        }
    }

    #[test]
    fn signs_positive_and_negative_clock() {
        let mut pos = PhasedWindow::<1, 1>::new([(0, Q30 as i32)], 5).unwrap();
        let mut neg = PhasedWindow::<1, 1>::new([(0, -(Q30 as i32))], 5).unwrap();
        let key = lift1(UNIT_Q20, 0, 0, UNIT_Q28);
        for i in 1..=5 {
            pos.push(key, [i * 10]).unwrap();
            neg.push(key, [i * 10]).unwrap();
        }
        let query = lift1(UNIT_Q20, UNIT_Q20, 0, UNIT_Q28);
        let (mut p_out, mut n_out) = (Vec::new(), Vec::new());
        pos.visit(&query, |lag, score, v| p_out.push((lag, score, v[0])))
            .unwrap();
        neg.visit(&query, |lag, score, v| n_out.push((lag, score, v[0])))
            .unwrap();
        assert_eq!(
            p_out,
            vec![
                (0, 65536, 50),
                (1, 65536, 40),
                (2, -65536, 30),
                (3, -65536, 20),
                (4, 65536, 10)
            ]
        );
        assert_eq!(
            n_out,
            vec![
                (0, 65536, 50),
                (1, -65536, 40),
                (2, -65536, 30),
                (3, 65536, 20),
                (4, 65536, 10)
            ]
        );
    }

    #[test]
    fn distinct_queries_share_keys() {
        let mut win = PhasedWindow::<1, 2>::new([(Q30 as i32, 0)], 4).unwrap();
        win.push(lift1(UNIT_Q20, 0, 0, UNIT_Q28), [1, 2]).unwrap();
        win.push(lift1(0, UNIT_Q20, 0, UNIT_Q28), [3, 4]).unwrap();
        let q1 = lift1(UNIT_Q20, 0, 0, UNIT_Q28);
        let q2 = lift1(0, -UNIT_Q20, 0, UNIT_Q28);
        let (mut r1, mut r2) = (Vec::new(), Vec::new());
        win.visit(&q1, |l, s, v| r1.push((l, s, *v))).unwrap();
        win.visit(&q2, |l, s, v| r2.push((l, s, *v))).unwrap();
        assert_eq!(r1, vec![(0, 0, [3, 4]), (1, 65536, [1, 2])]);
        assert_eq!(r2, vec![(0, -65536, [3, 4]), (1, 0, [1, 2])]);
    }

    #[test]
    fn eviction_after_65_steps() {
        let mut win = PhasedWindow::<1, 1>::new([(Q30 as i32, 0)], 64).unwrap();
        let key = lift1(UNIT_Q20, 0, 0, UNIT_Q28);
        for i in 0..65 {
            win.push(key, [i]).unwrap();
        }
        assert_eq!(win.position(), 65);
        assert_eq!(win.len(), 64);
        assert!(!win.is_empty());
        let mut seen = Vec::new();
        win.visit(&key, |lag, _, v| seen.push((lag, v[0]))).unwrap();
        assert_eq!(seen.len(), 64);
        for (lag, &(got_lag, val)) in seen.iter().enumerate() {
            assert_eq!((got_lag, val), (lag, 64 - lag as i32));
        }
    }

    #[test]
    fn weighted_multi_plane_with_negative_ties() {
        let mut win = PhasedWindow::<2, 1>::new([(Q30 as i32, 1), (0, -(Q30 as i32))], 2).unwrap();
        let k0 = Lift {
            real: [16384, 0],
            imag: [0, 1],
            fixed: [0, 1],
            radius: 1i64 << 32,
        };
        let k1 = Lift {
            real: [0, 0],
            imag: [0, 0],
            fixed: [0, 0],
            radius: 1,
        };
        win.push(k0, [7]).unwrap();
        win.push(k1, [8]).unwrap();
        let q = Lift {
            real: [0, 1],
            imag: [-32768, 0],
            fixed: [0, -3],
            radius: 2,
        };
        let mut out = Vec::new();
        win.visit(&q, |lag, score, v| out.push((lag, score, v[0])))
            .unwrap();
        assert_eq!(out, vec![(0, 0, 8), (1, -2, 7)]);
    }

    #[test]
    fn independent_radius_and_large_scale() {
        let mut win = PhasedWindow::<1, 1>::new([(Q30 as i32, 0)], 2).unwrap();
        win.push(lift1(UNIT_Q20, 0, 0, UNIT_Q28), [1]).unwrap();
        win.push(lift1(UNIT_Q20, 0, 0, UNIT_Q28 * 2), [2]).unwrap();
        let mut s1 = Vec::new();
        win.visit(&lift1(UNIT_Q20, 0, 0, UNIT_Q28), |l, s, _| s1.push((l, s)))
            .unwrap();
        assert_eq!(s1, vec![(0, 32768), (1, 65536)]);
        let mut s2 = Vec::new();
        win.visit(&lift1(UNIT_Q20, 0, 0, UNIT_Q28 * 2), |l, s, _| {
            s2.push((l, s))
        })
        .unwrap();
        assert_eq!(s2, vec![(0, 16384), (1, 32768)]);

        let mut big = PhasedWindow::<1, 1>::new([(Q30 as i32, 0)], 1).unwrap();
        big.push(lift1(UNIT_Q20, 0, 0, i64::MAX), [9]).unwrap();
        let mut big_out = Vec::new();
        big.visit(&lift1(UNIT_Q20, 0, 0, i64::MAX), |l, s, v| {
            big_out.push((l, s, v[0]))
        })
        .unwrap();
        assert_eq!(big_out, vec![(0, 0, 9)]);
    }

    #[test]
    fn split_clone_and_reset() {
        let mut win = PhasedWindow::<1, 1>::new([(Q30 as i32, 0)], 3).unwrap();
        let key = lift1(UNIT_Q20, 0, 0, UNIT_Q28);
        win.push(key, [1]).unwrap();
        let mut split = win.clone();
        win.push(key, [2]).unwrap();
        split.push(key, [3]).unwrap();
        let mut v_split = Vec::new();
        split.visit(&key, |_, _, v| v_split.push(v[0])).unwrap();
        assert_eq!(v_split, vec![3, 1]);

        win.reset();
        assert!(win.is_empty() && win.len() == 0 && win.position() == 0);
        let mut count = 0usize;
        win.visit(&key, |_, _, _| count += 1).unwrap();
        assert_eq!(count, 0);
        win.push(key, [4]).unwrap();
        assert_eq!((win.position(), win.len()), (1, 1));
    }

    #[test]
    fn prior_invalid_key_and_error_guards() {
        assert!(PhasedWindow::<1, 1>::new([(Q30 as i32, 0)], 0).is_err());
        assert!(PhasedWindow::<1, 1>::new([(Q30 as i32, 0)], usize::MAX).is_err());
        assert!(PhasedWindow::<1, 1>::new([(0, 0)], 2).is_err());
        assert!(PhasedWindow::<1, 1>::new([(Q30 as i32 + 1, 0)], 2).is_err());
        assert!(PhasedWindow::<0, 1>::new([], 1).is_err());
        assert!(PhasedWindow::<513, 1>::new([(Q30 as i32, 0); 513], 1).is_err());

        let mut win = PhasedWindow::<1, 1>::new([(Q30 as i32, 0)], 2).unwrap();
        let ok = lift1(UNIT_Q20, 0, 0, UNIT_Q28);
        win.push(ok, [11]).unwrap();
        assert!(win.push(lift1(UNIT_Q20, 0, 0, 0), [99]).is_err());
        assert!(win.push(lift1(UNIT_Q20, 0, 0, -5), [98]).is_err());
        assert_eq!((win.position(), win.len()), (1, 1));
        assert!(win.visit(&lift1(UNIT_Q20, 0, 0, 0), |_, _, _| {}).is_err());

        win.push(ok, [22]).unwrap();
        assert_eq!((win.position(), win.len()), (2, 2));
        let mut vals = Vec::new();
        win.visit(&ok, |l, _, v| vals.push((l, v[0]))).unwrap();
        assert_eq!(vals, vec![(0, 22), (1, 11)]);
    }
}

#[cfg(test)]
mod chronological {
    use super::{Lift, PhasedWindow};

    const ONE: i128 = 1 << 30;
    const CAP: usize = 7;
    const CLOCK: [(i32, i32); 3] = [
        (644245094, -858993459),
        (0, -1073741824),
        (-858993459, -644245094),
    ];

    fn nearest(n: i128, d: i128) -> i128 {
        n.signum() * ((n.abs() + d / 2) / d)
    }

    // Evaluate the rotated key directly, keeping both components wide
    // until the plane's dot product has been formed.
    fn score(q: &Lift<3>, k: &Lift<3>, lag: usize) -> i128 {
        let mut dot = 0;
        for (j, &(c, s)) in CLOCK.iter().enumerate() {
            let (c, s) = (i128::from(c), i128::from(s));
            let (mut x, mut y) = (ONE, 0);
            for _ in 0..lag {
                (x, y) = (
                    (x * c - y * s + ONE / 2) >> 30,
                    (y * c + x * s + ONE / 2) >> 30,
                );
            }
            let (a, b) = (i128::from(k.real[j]), i128::from(k.imag[j]));
            let u = i128::from(q.real[j]) * (x * a - y * b);
            let v = i128::from(q.imag[j]) * (y * a + x * b);
            dot += nearest(u + v, ONE) + i128::from(q.fixed[j]) * i128::from(k.fixed[j]);
        }
        nearest(dot << 32, i128::from(q.radius) * i128::from(k.radius))
    }

    fn sample(t: i32, offset: i32) -> Lift<3> {
        let channel = |s: i32| {
            std::array::from_fn(|j| {
                let v = (11 * t + 7 * j as i32 + 3 * offset + 5 * s) % 19 - 9;
                v * 173_123
            })
        };
        Lift {
            real: channel(0),
            imag: channel(1),
            fixed: channel(2),
            radius: (1 << 28) + i64::from((t + offset) % 5) * (1 << 24),
        }
    }

    #[test]
    fn wraps_match_direct_chronological_keys_and_values() {
        let mut window = PhasedWindow::<3, 4>::new(CLOCK, CAP).unwrap();
        let mut history = Vec::new();
        for t in 0..(3 * CAP + 2) {
            let i = t as i32;
            let key = sample(i, 1);
            let values = [17 * i - 79, 8 - 31 * i, -27, 3 * i - 11];
            history.push((key, values));
            window.push(key, values).unwrap();
            let start = (t + 1).saturating_sub(CAP);
            assert_eq!(window.position(), t + 1);
            assert_eq!(window.len(), t + 1 - start);
            for offset in [3, 4] {
                let query = sample(i, offset);
                let mut seen = 0;
                window
                    .visit(&query, |lag, actual, value| {
                        assert_eq!(lag, seen);
                        let (key, expected) = &history[t - lag];
                        assert_eq!(value, expected);
                        assert_eq!(actual, score(&query, key, lag));
                        seen += 1;
                    })
                    .unwrap();
                assert_eq!(seen, t + 1 - start);
            }
        }
    }
}
