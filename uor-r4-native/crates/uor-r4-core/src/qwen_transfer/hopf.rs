//! Four-coordinate Hopf fibre changes for offline Qwen weight conversion.
//!
//! Write a quaternion as (z0, z1) = (a + ib, c + id). The left action
//! exp(i theta) multiplies both coordinates. In exact arithmetic it preserves
//! the Hopf base (2 z0 conj(z1), |z0|² - |z1|²), radius and pairwise
//! relative quaternions for a common phase. Ternary rounding depends on
//! the basis. Undo that basis change before any learned or temporal action.
//!
//! This is a distinct offline layout. It is incompatible with the native
//! matrix reader. The caller owns the shared phase choice and must check
//! effects on both query-key reads and key-key feedback.
//! The inverse restores coefficients at Q26 precision. Applying this to
//! coefficients and rounding once per projection are different operations.

/// Packed 4-row ternary sign-plane address with a discrete left Hopf phase.
///
/// Each of the four rows stores a `u16` little-endian scale code followed by
/// `d / 8` LSB-first positive and `d / 8` LSB-first negative sign-plane bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedAddress {
    phase: u8,
    planes: Vec<u8>,
}

impl PackedAddress {
    /// Validates and constructs a `PackedAddress` from raw phase and planes.
    pub fn from_bytes(phase: u8, planes: Vec<u8>) -> Result<Self, &'static str> {
        if phase >= 8 {
            return Err("phase must be in 0..8");
        }
        if planes.len() < 16 || planes.len() > 8200 || (planes.len() - 8) % 8 != 0 {
            return Err("invalid planes length for d in 8..=8192 (multiple of 8)");
        }
        let plane_len = (planes.len() - 8) / 8;
        let stride = 2 + 2 * plane_len;
        for r in 0..4 {
            let row = &planes[r * stride..(r + 1) * stride];
            let code = u16::from_le_bytes([row[0], row[1]]);
            let (pos, neg) = row[2..].split_at(plane_len);
            let mut has_sign = false;
            for (&p, &n) in pos.iter().zip(neg.iter()) {
                if (p & n) != 0 {
                    return Err("sign planes must be disjoint");
                }
                has_sign |= (p | n) != 0;
            }
            if (code == 0) == has_sign {
                return Err("row scale code must be zero iff sign planes are empty");
            }
        }
        Ok(Self { phase, planes })
    }

    /// Returns the discrete left Hopf phase index in `0..8`.
    pub fn phase(&self) -> u8 {
        self.phase
    }

    /// Returns the row-interleaved packed scale and sign-plane bytes.
    pub fn planes(&self) -> &[u8] {
        &self.planes
    }

    /// Validates `4 x d` row-major input, applies left phase rotation, and packs.
    /// The phase angle is phase times pi/16. Wide mode allows the whole
    /// unsigned 16-bit range. The ceiling control uses codes up to 256.
    /// A nonzero code S represents a magnitude of 3*S/65536 in both modes.
    pub fn project(x: &[f64], phase: u8, wide: bool) -> Result<Self, &'static str> {
        if phase >= 8 {
            return Err("phase must be in 0..8");
        }
        if x.len() < 32 || x.len() > 4 * 8192 || x.len() % 32 != 0 {
            return Err("input must be 4 x d row-major with d in 8..=8192 (multiple of 8)");
        }
        if x.iter().any(|&v| !v.is_finite() || v.abs() > 1e5) {
            return Err("input values must be finite with |v| <= 1e5");
        }
        let rotated = rotate(x, phase as usize, false);
        let planes = pack(&rotated, wide);
        Self::from_bytes(phase, planes)
    }

    /// Decodes exact Q26 magnitudes and applies the inverse left phase rotation.
    pub fn restore_q26(&self) -> Vec<i32> {
        let d = self.planes.len() - 8;
        let plane_len = d / 8;
        let stride = 2 + 2 * plane_len;
        let mut mags = [0i32; 4];
        for r in 0..4 {
            let off = r * stride;
            mags[r] = u16::from_le_bytes([self.planes[off], self.planes[off + 1]]) as i32 * 3072;
        }
        let mut out = vec![0i32; 4 * d];
        for j in 0..d {
            let (byte, mask) = (j >> 3, 1u8 << (j & 7));
            let mut v = [0i32; 4];
            for r in 0..4 {
                let off = r * stride + 2;
                let p = self.planes[off + byte] & mask != 0;
                let n = self.planes[off + plane_len + byte] & mask != 0;
                v[r] = if p {
                    mags[r]
                } else if n {
                    -mags[r]
                } else {
                    0
                };
            }
            let inv = apply_inverse(v, self.phase as usize);
            for r in 0..4 {
                out[r * d + j] = inv[r];
            }
        }
        out
    }
}

#[cfg(test)]
mod wrapper_tests {
    use super::*;

    fn build_d8(rows: [(u16, u8, u8); 4]) -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        for (code, pos, neg) in rows {
            out.extend_from_slice(&code.to_le_bytes());
            out.push(pos);
            out.push(neg);
        }
        out
    }

    #[test]
    fn validates_inputs_lengths_and_invariants() {
        assert!(PackedAddress::from_bytes(0, vec![0; 16]).is_ok());
        assert!(PackedAddress::from_bytes(7, vec![0; 8200]).is_ok());
        assert!(PackedAddress::from_bytes(8, vec![0; 16]).is_err());
        for bad_len in [0, 8, 15, 17, 20, 8208] {
            assert!(PackedAddress::from_bytes(0, vec![0; bad_len]).is_err());
        }
        assert!(PackedAddress::from_bytes(
            0,
            build_d8([(0, 1, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)])
        )
        .is_err());
        assert!(PackedAddress::from_bytes(
            0,
            build_d8([(1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)])
        )
        .is_err());
        assert!(PackedAddress::from_bytes(
            0,
            build_d8([(1, 0b101, 0b001), (0, 0, 0), (0, 0, 0), (0, 0, 0)])
        )
        .is_err());
        assert!(PackedAddress::project(&[0.0; 32], 8, false).is_err());
        assert!(PackedAddress::project(&[0.0; 16], 0, false).is_err());
        assert!(PackedAddress::project(&[0.0; 36], 0, false).is_err());
        let mut bad = vec![0.0; 32];
        bad[3] = f64::NAN;
        assert!(PackedAddress::project(&bad, 0, false).is_err());
        bad[3] = 1e5 + 1.0;
        assert!(PackedAddress::project(&bad, 0, false).is_err());
    }

    #[test]
    fn planted_signs_u16_max_all_phases_and_left_alignment() {
        let rows = [
            (u16::MAX, 0b0001_0011, 0b1000_0100),
            (12345u16, 0b0100_0101, 0b0010_0010),
            (u16::MAX, 0b0001_0011, 0b1000_0100),
            (12345u16, 0b0100_0101, 0b0010_0010),
        ];
        let planes = build_d8(rows);
        for phase in 0..8u8 {
            let addr = PackedAddress::from_bytes(phase, planes.clone()).unwrap();
            assert_eq!(addr.phase(), phase);
            assert_eq!(addr.planes(), planes.as_slice());
            let got = addr.restore_q26();
            assert_eq!(got.len(), 32);
            let (s, c) = ((phase as f64) * std::f64::consts::PI / 16.0).sin_cos();
            for j in 0..8 {
                let mut v = [0.0f64; 4];
                for r in 0..4 {
                    let m = (rows[r].0 as i32 * 3072) as f64;
                    let bit = 1u8 << j;
                    v[r] = if rows[r].1 & bit != 0 {
                        m
                    } else if rows[r].2 & bit != 0 {
                        -m
                    } else {
                        0.0
                    };
                }
                let exp = [
                    v[0] * c + v[1] * s,
                    -v[0] * s + v[1] * c,
                    v[2] * c + v[3] * s,
                    -v[2] * s + v[3] * c,
                ];
                for r in 0..4 {
                    assert!((got[r * 8 + j] as f64 - exp[r]).abs() <= 1.5);
                }
                assert_eq!(got[j], got[16 + j]);
                assert_eq!(got[8 + j], got[24 + j]);
            }
        }
        let p0 = PackedAddress::from_bytes(0, planes).unwrap().restore_q26();
        assert_eq!(p0[0], u16::MAX as i32 * 3072);
        assert_eq!(p0[7], -(u16::MAX as i32 * 3072));
    }

    #[test]
    fn project_preserves_equal_lengths_and_left_alignment() {
        let d = 16;
        let mut x = vec![0.0; 4 * d];
        for j in 0..d {
            let (a, b) = ((j as f64 - 7.5) * 0.25, ((j % 5) as f64 - 2.0) * 0.4);
            (x[j], x[d + j], x[2 * d + j], x[3 * d + j]) = (a, b, a, b);
        }
        for phase in 0..8u8 {
            let addr = PackedAddress::project(&x, phase, false).unwrap();
            assert_eq!(addr.planes().len(), 8 + d);
            let q = addr.restore_q26();
            assert_eq!(q.len(), x.len());
            assert_eq!(&q[0..d], &q[2 * d..3 * d]);
            assert_eq!(&q[d..2 * d], &q[3 * d..4 * d]);
        }
    }
}

const PHASE_COUNT: usize = 8;
const STEP_UNIT: f64 = 3.0 / 65_536.0;
const MAX_ABS: f64 = 1e6;

fn phase_sincos(index: usize) -> (f64, f64) {
    assert!(index < PHASE_COUNT, "phase index out of range");
    ((index as f64) * std::f64::consts::PI / 16.0).sin_cos()
}

fn q30(index: usize) -> (i32, i32) {
    // Pre-rounded cos and sin for index * pi/16. No trig in the inverse.
    const PHASES: [(i32, i32); 8] = [
        (1073741824, 0),
        (1053110176, 209476638),
        (992008094, 410903207),
        (892783698, 596538995),
        (759250125, 759250125),
        (596538995, 892783698),
        (410903207, 992008094),
        (209476638, 1053110176),
    ];
    PHASES[index]
}

fn rotate(x: &[f64], index: usize, inverse: bool) -> Vec<f64> {
    assert!(x.len() % 4 == 0, "input length must be a multiple of 4");
    for &v in x {
        assert!(v.is_finite() && v.abs() <= MAX_ABS, "invalid input value");
    }
    let (s0, c) = phase_sincos(index);
    let s = if inverse { -s0 } else { s0 };
    let d = x.len() / 4;
    let mut out = vec![0.0; x.len()];
    for j in 0..d {
        let (a, b, e, f) = (x[j], x[d + j], x[2 * d + j], x[3 * d + j]);
        out[j] = a * c - b * s;
        out[d + j] = a * s + b * c;
        out[2 * d + j] = e * c - f * s;
        out[3 * d + j] = e * s + f * c;
    }
    out
}

fn round_q30_sat(num: i128) -> i32 {
    const HALF: i128 = 1i128 << 29;
    let q = if num >= 0 {
        (num + HALF) >> 30
    } else {
        -((-num + HALF) >> 30)
    };
    q.clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

fn apply_inverse(v: [i32; 4], index: usize) -> [i32; 4] {
    let (c, s) = q30(index);
    let (c, s) = (c as i128, s as i128);
    let (a, b, e, f) = (v[0] as i128, v[1] as i128, v[2] as i128, v[3] as i128);
    [
        round_q30_sat(a * c + b * s),
        round_q30_sat(-a * s + b * c),
        round_q30_sat(e * c + f * s),
        round_q30_sat(-e * s + f * c),
    ]
}

fn fit_row(row: &[f64], s_max: u16) -> (u16, Vec<usize>) {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&i, &j| {
        row[j]
            .abs()
            .total_cmp(&row[i].abs())
            .then_with(|| i.cmp(&j))
    });
    let (mut best_s, mut best_k, mut best_diff) = (0u16, 0usize, 0.0f64);
    let mut prefix = 0.0f64;
    for (idx, &col) in order.iter().enumerate() {
        let mag = row[col].abs();
        if mag == 0.0 {
            break;
        }
        prefix += mag;
        let k = idx + 1;
        let s_f = (prefix / ((k as f64) * STEP_UNIT)).clamp(1.0, s_max as f64);
        for s in (s_f.floor() as u16)..=(s_f.ceil() as u16) {
            let delta = (s as f64) * STEP_UNIT;
            let diff = delta * ((k as f64) * delta - 2.0 * prefix);
            if diff < best_diff {
                best_diff = diff;
                best_s = s;
                best_k = k;
            }
        }
    }
    order.truncate(best_k);
    (best_s, order)
}

fn pack(x: &[f64], wide: bool) -> Vec<u8> {
    assert!(
        !x.is_empty() && x.len() % 32 == 0,
        "length must be 4*D with D positive multiple of 8"
    );
    for &v in x {
        assert!(v.is_finite() && v.abs() <= MAX_ABS, "invalid input value");
    }
    let d = x.len() / 4;
    let bpr = d / 8;
    let s_max = if wide { u16::MAX } else { 256 };
    let mut out = Vec::with_capacity(4 * (2 + 2 * bpr));
    for r in 0..4 {
        let row = &x[r * d..(r + 1) * d];
        let (scale, active) = fit_row(row, s_max);
        out.extend_from_slice(&scale.to_le_bytes());
        let (mut pos, mut neg) = (vec![0u8; bpr], vec![0u8; bpr]);
        for col in active {
            if row[col] > 0.0 {
                pos[col >> 3] |= 1u8 << (col & 7);
            } else {
                neg[col >> 3] |= 1u8 << (col & 7);
            }
        }
        out.extend_from_slice(&pos);
        out.extend_from_slice(&neg);
    }
    out
}

#[cfg(test)]
fn unpack(b: &[u8]) -> Vec<f64> {
    assert!(
        b.len() >= 16 && b.len() % 8 == 0,
        "invalid packed byte length"
    );
    let row_bytes = b.len() / 4;
    let bpr = (row_bytes - 2) / 2;
    let d = bpr * 8;
    let mut out = vec![0.0; 4 * d];
    for r in 0..4 {
        let row = &b[r * row_bytes..(r + 1) * row_bytes];
        let scale = u16::from_le_bytes([row[0], row[1]]);
        let (pos, neg) = (&row[2..2 + bpr], &row[2 + bpr..]);
        let mut any = false;
        for k in 0..bpr {
            assert_eq!(pos[k] & neg[k], 0, "overlapping pos/neg planes");
            any |= (pos[k] | neg[k]) != 0;
        }
        assert_eq!(scale == 0, !any, "invalid zero scale convention");
        let step = (scale as f64) * STEP_UNIT;
        for j in 0..d {
            let mask = 1u8 << (j & 7);
            out[r * d + j] = if (pos[j >> 3] & mask) != 0 {
                step
            } else if (neg[j >> 3] & mask) != 0 {
                -step
            } else {
                0.0
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::catch_unwind;

    fn base_and_r2(x: &[f64], d: usize, j: usize) -> [f64; 4] {
        let (a, b, c, e) = (x[j], x[d + j], x[2 * d + j], x[3 * d + j]);
        [
            2.0 * (a * c + b * e),
            2.0 * (b * c - a * e),
            a * a + b * b - c * c - e * e,
            a * a + b * b + c * c + e * e,
        ]
    }
    fn rel_q(x: &[f64], d: usize, i: usize, j: usize) -> [f64; 4] {
        let (a0, b0, c0, d0) = (x[i], x[d + i], x[2 * d + i], x[3 * d + i]);
        let (a1, b1, c1, d1) = (x[j], x[d + j], x[2 * d + j], x[3 * d + j]);
        [
            a0 * a1 + b0 * b1 + c0 * c1 + d0 * d1,
            a0 * b1 - b0 * a1 - c0 * d1 + d0 * c1,
            a0 * c1 + b0 * d1 - c0 * a1 - d0 * b1,
            a0 * d1 - b0 * c1 + c0 * b1 - d0 * a1,
        ]
    }
    #[test]
    fn skew_inverse_and_left_base() {
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let k = rotate(&[1.0, 0.0, 0.0, 1.0], 4, false);
        for (a, b) in k.iter().zip([s2, s2, -s2, s2]) {
            assert!((a - b).abs() < 1e-12);
        }
        let x = [0.3, -1.2, 0.7, 0.5, -0.4, 0.8, -0.6, 0.9];
        let (b0, b1, rq) = (
            base_and_r2(&x, 2, 0),
            base_and_r2(&x, 2, 1),
            rel_q(&x, 2, 0, 1),
        );
        for idx in 0..8 {
            let y = rotate(&x, idx, false);
            let z = rotate(&y, idx, true);
            for (u, v) in x.iter().zip(z.iter()) {
                assert!((u - v).abs() < 1e-12);
            }
            for (u, v) in b0.iter().zip(base_and_r2(&y, 2, 0)) {
                assert!((u - v).abs() < 1e-12);
            }
            for (u, v) in b1.iter().zip(base_and_r2(&y, 2, 1)) {
                assert!((u - v).abs() < 1e-12);
            }
            for (u, v) in rq.iter().zip(rel_q(&y, 2, 0, 1)) {
                assert!((u - v).abs() < 1e-12);
            }
        }
    }
    #[test]
    fn isolated_pole_and_bruteforce() {
        let mut x = [0.0; 32];
        x[3] = 1.0;
        x[16] = 1e-5;
        x[24] = -0.005;
        let pw = pack(&x, true);
        let pc = pack(&x, false);
        assert_eq!(
            u16::from_le_bytes([pw[0], pw[1]]),
            (1.0 / STEP_UNIT).round() as u16
        );
        assert_eq!(u16::from_le_bytes([pc[0], pc[1]]), 256);
        assert_eq!(&pw[4..12], &[0u8; 8]);
        let m = [
            0.003,
            -0.003,
            0.001,
            0.0,
            0.006,
            -0.002,
            0.0001,
            -0.005,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.01,
            -0.009,
            0.008,
            -0.007,
            0.002,
            -0.001,
            0.0005,
            -0.0005,
            STEP_UNIT * 0.5,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let u = unpack(&pack(&m, false));
        for r in 0..4 {
            let (row, rec) = (&m[r * 8..(r + 1) * 8], &u[r * 8..(r + 1) * 8]);
            let got_err: f64 = row.iter().zip(rec).map(|(a, b)| (a - b).powi(2)).sum();
            let got_k = rec.iter().filter(|&&v| v != 0.0).count();
            let (mut best_err, mut best_k) = (row.iter().map(|a| a * a).sum::<f64>(), 0usize);
            for mask in 1u16..256 {
                let k = mask.count_ones() as usize;
                for s in 1u16..=256 {
                    let d = (s as f64) * STEP_UNIT;
                    let err: f64 = (0..8)
                        .map(|j| {
                            if (mask & (1 << j)) != 0 {
                                (row[j].abs() - d).powi(2)
                            } else {
                                row[j] * row[j]
                            }
                        })
                        .sum();
                    if err + 1e-15 < best_err || ((err - best_err).abs() <= 1e-15 && k < best_k) {
                        best_err = err;
                        best_k = k;
                    }
                }
            }
            assert!((got_err - best_err).abs() < 1e-12 && got_k == best_k);
        }
    }
    #[test]
    fn sign_decode_equal_bytes_and_saturation() {
        let mut x = [0.0; 64];
        for r in [0, 1] {
            x[r * 16] = 0.01;
            x[r * 16 + 9] = -0.01;
            x[r * 16 + 15] = 0.01;
        }
        let b = pack(&x, true);
        assert_eq!(b.len(), 24);
        assert_eq!(&b[0..6], &b[6..12]);
        assert_eq!(b[2], 1);
        assert_eq!(b[3], 128);
        assert_eq!(b[5], 2);
        let u = unpack(&b);
        let step = (u16::from_le_bytes([b[0], b[1]]) as f64) * STEP_UNIT;
        assert_eq!((u[0], u[9], u[15], u[1]), (step, -step, step, 0.0));
        assert!(catch_unwind(|| unpack(&b[..12])).is_err());
        let mut bad_ov = b.clone();
        bad_ov[4] = 1;
        assert!(catch_unwind(|| unpack(&bad_ov)).is_err());
        let mut bad_z = b.clone();
        bad_z[0] = 0;
        bad_z[1] = 0;
        assert!(catch_unwind(|| unpack(&bad_z)).is_err());
        assert!(catch_unwind(|| pack(&[2e6; 32], true)).is_err());
        assert!(catch_unwind(|| rotate(&[f64::NAN; 4], 0, false)).is_err());
        assert_eq!(q30(0), (1 << 30, 0));
        assert_eq!(
            apply_inverse([i32::MAX, i32::MAX, i32::MIN, i32::MIN], 4),
            [i32::MAX, 0, i32::MIN, 0]
        );
        for idx in 0..8 {
            let v = [123_456, -654_321, 987_654, -321_098];
            let p = apply_inverse(v, idx);
            let n = apply_inverse([-v[0], -v[1], -v[2], -v[3]], idx);
            assert_eq!(p, [-n[0], -n[1], -n[2], -n[3]]);
        }
    }
}

#[cfg(test)]
mod convention {
    use super::*;

    #[test]
    fn left_fibre_matches_runtime_projection() {
        let n = 1i32 << 29;
        let q = [n, n, n, -n];
        let left_i = [-q[1], q[0], -q[3], q[2]];
        let right_i = [-q[1], q[0], q[3], -q[2]];
        let base = crate::hopf_project_q30(q);
        let left = crate::hopf_project_q30(left_i);
        assert_eq!(base.base_s2, left.base_s2);
        assert_ne!(base.fiber_u1, left.fiber_u1);
        assert_ne!(base.base_s2, crate::hopf_project_q30(right_i).base_s2);
        for index in 0..8 {
            let (c, s) = q30(index);
            let (rs, rc) = (index as f64 * std::f64::consts::PI / 16.).sin_cos();
            assert_eq!(
                (c, s),
                (
                    (rc * 1073741824.).round() as i32,
                    (rs * 1073741824.).round() as i32
                )
            );
        }
    }
}
