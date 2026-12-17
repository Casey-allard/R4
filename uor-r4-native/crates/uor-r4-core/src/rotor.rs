//! Stage 2A: the SU(2) key rotor of `mem_mode` 11 and 12, in exact integers.
//!
//! Every block carries a unit quaternion `q_t = norm(q_{t-1} * dq_t)`, 1 at the start of a sequence, and turns the raw
//! memory keys of token t before their QK-Norm: each head's 16 key values are 4 quaternions and `k'_t = q_t * k_t`. A key
//! written at t and read at s then scores `<k_t, (dq_{t+1} ... dq_s) * k_s>`: only the path between them counts.
//!
//! * mode 11, content rotor: `r_t = (1, 0, 0, 0) + W * x_t` with `W = w_rotor` (`[4][d_model]`, Q10) and `x_t` the
//!   pre-block normed carrier (Q8). In Q18 the 1 is `1 << 22`, so a turn of one radian needs `|W x| ~ 16`.
//! * mode 12, fixed turn: `r_t = w_rotor[0..4]`, the same for every token (the RoPE-style control).
//!
//! `dq_t = r_t / |r_t|`. All roundings are half away from zero, so a zero `W` gives `q_t = 1` and `k'_t = k_t` exactly and
//! nothing drifts. The CUDA `rotor_*` kernels and the browser engine do the same arithmetic bit for bit.

use crate::{isqrt_u64, UnitS3Q30};

pub const MEM_MODE_ROTOR: u8 = 11;
pub const MEM_MODE_ROTOR_FIXED: u8 = 12;
/// The identity part of `r_t` in Q18.
pub const ROTOR_ONE: i64 = 1 << 22;
/// Bound of each component of `r_t`.
pub const ROTOR_R_MAX: i64 = 1 << 30;
const ONE_Q30: i64 = 1 << 30;

/// `a / b` for `b > 0`, rounded half away from zero.
#[inline]
pub fn div_half_away(a: i64, b: i64) -> i64 {
    (a + if a >= 0 { b / 2 } else { -(b / 2) }) / b
}

/// `v / |v|` in Q30 for components within +-2^30; the zero vector maps to 1.
#[inline]
fn unit_q30(v: [i64; 4]) -> UnitS3Q30 {
    let n = isqrt_u64(v.iter().map(|&x| (x * x) as u64).sum()) as i64;
    if n == 0 {
        return [ONE_Q30 as i32, 0, 0, 0];
    }
    v.map(|x| div_half_away(x << 30, n).clamp(-ONE_Q30, ONE_Q30) as i32)
}

/// `r_t` of the content rotor (mode 11) in Q18.
pub fn content_r(normed: &[i32], w_rotor: &[i16]) -> [i64; 4] {
    let d = normed.len();
    let mut r = [ROTOR_ONE, 0, 0, 0];
    for (c, rc) in r.iter_mut().enumerate() {
        let row = &w_rotor[c * d..(c + 1) * d];
        *rc += normed.iter().zip(row).map(|(&x, &w)| x as i64 * w as i64).sum::<i64>();
        *rc = (*rc).clamp(-ROTOR_R_MAX, ROTOR_R_MAX);
    }
    r
}

/// `dq_t` of one token.
pub fn rotor_dq(mem_mode: u8, normed: &[i32], w_rotor: &[i16]) -> UnitS3Q30 {
    if mem_mode == MEM_MODE_ROTOR_FIXED {
        unit_q30([0, 1, 2, 3].map(|i| (w_rotor[i] as i64) << 15))
    } else {
        unit_q30(content_r(normed, w_rotor))
    }
}

/// Hamilton product of two Q30 quaternions (or a Q30 one and an integer one) before the shift by 30.
#[inline]
fn mul_wide(p: UnitS3Q30, q: [i32; 4]) -> [i64; 4] {
    let (a1, b1, c1, d1) = (p[0] as i64, p[1] as i64, p[2] as i64, p[3] as i64);
    let (a2, b2, c2, d2) = (q[0] as i64, q[1] as i64, q[2] as i64, q[3] as i64);
    [
        a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
        a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
        a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
        a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
    ]
}

/// `norm(q * dq)`.
pub fn rotor_advance(q: UnitS3Q30, dq: UnitS3Q30) -> UnitS3Q30 {
    unit_q30(mul_wide(q, dq).map(|x| div_half_away(x, ONE_Q30).clamp(-ONE_Q30, ONE_Q30)))
}

/// Turns raw keys in place, 4 values at a time: `k' = q * k`.
pub fn rotate_keys(q: UnitS3Q30, k: &mut [i32]) {
    for k4 in k.chunks_exact_mut(4) {
        let r = mul_wide(q, [k4[0], k4[1], k4[2], k4[3]]);
        for (o, x) in k4.iter_mut().zip(r) {
            *o = div_half_away(x, ONE_Q30) as i32;
        }
    }
}

/// The angle in degrees by which a unit quaternion turns a key in R^4 (left multiplication), in 0..=180.
pub fn turn_degrees(q: UnitS3Q30) -> f64 {
    let v = (q[1] as f64).hypot(q[2] as f64).hypot(q[3] as f64);
    v.atan2(q[0] as f64).to_degrees()
}

/// Mode 12's weights for one block: a turn of one key period every `8 * 2^block` tokens, in w_rotor[0..2]. The other
/// entries are 0. Init only (floating point).
pub fn fixed_turn_weights(block: usize, d_model: usize) -> Vec<i16> {
    let phi = 2.0 * std::f64::consts::PI / (8u64 << block.min(20)) as f64;
    let mut w = vec![0i16; 4 * d_model];
    w[0] = (32767.0 * phi.cos()).round() as i16;
    w[1] = (32767.0 * phi.sin()).round() as i16;
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> i64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) as i64
        }
        fn within(&mut self, m: i64) -> i32 {
            (self.next().rem_euclid(2 * m + 1) - m) as i32
        }
    }

    fn len_err(q: UnitS3Q30) -> f64 {
        (q.iter().map(|&x| (x as f64 / ONE_Q30 as f64).powi(2)).sum::<f64>().sqrt() - 1.0).abs()
    }

    #[test]
    fn zero_weights_are_exactly_the_identity() {
        let mut rng = Rng(1);
        let mut q = [ONE_Q30 as i32, 0, 0, 0];
        for _ in 0..4096 {
            let x: Vec<i32> = (0..64).map(|_| rng.within(2048)).collect();
            q = rotor_advance(q, rotor_dq(MEM_MODE_ROTOR, &x, &[0; 256]));
        }
        assert_eq!(q, [ONE_Q30 as i32, 0, 0, 0]);
        let k: Vec<i32> = (0..128).map(|_| rng.within(1 << 24)).collect();
        let mut r = k.clone();
        rotate_keys(q, &mut r);
        assert_eq!(r, k);
        // An all-zero fixed turn is the identity too.
        assert_eq!(rotor_dq(MEM_MODE_ROTOR_FIXED, &[], &[0; 4]), q);
    }

    /// Gate G3: the old running product was 10% off after 2,048 tokens.
    #[test]
    fn length_error_stays_below_1e_8_over_16384_tokens() {
        let mut rng = Rng(2);
        for scale in [1i64, 64, 2048, 32767] {
            let w: Vec<i16> = (0..256).map(|_| rng.within(scale) as i16).collect();
            let mut q = [ONE_Q30 as i32, 0, 0, 0];
            let mut worst = 0.0f64;
            for _ in 0..16384 {
                let x: Vec<i32> = (0..64).map(|_| rng.within(2048)).collect();
                q = rotor_advance(q, rotor_dq(MEM_MODE_ROTOR, &x, &w));
                worst = worst.max(len_err(q));
            }
            assert!(worst <= 1e-8, "scale {scale}: {worst:e}");
        }
    }

    /// Gate G4: key matches depend only on the path between two tokens, not on the rotor they start from. In float64 the
    /// change is at rounding level; the integer keys agree to their own resolution.
    #[test]
    fn matches_do_not_depend_on_the_starting_rotor() {
        let mut rng = Rng(3);
        let f = |q: UnitS3Q30| q.map(|x| x as f64 / ONE_Q30 as f64);
        let mul = |p: [f64; 4], q: [f64; 4]| {
            let (a1, b1, c1, d1, a2, b2, c2, d2) = (p[0], p[1], p[2], p[3], q[0], q[1], q[2], q[3]);
            [
                a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
                a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
                a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
                a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
            ]
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let w: Vec<i16> = (0..256).map(|_| rng.within(64) as i16).collect();
        let dqs: Vec<UnitS3Q30> = (0..256)
            .map(|_| rotor_dq(MEM_MODE_ROTOR, &(0..64).map(|_| rng.within(600)).collect::<Vec<_>>(), &w))
            .collect();
        let keys: Vec<[i32; 4]> = (0..256).map(|_| [0; 4].map(|_| rng.within(4000))).collect();
        let start = unit_q30([5 << 20, -(3 << 20), 1 << 21, 7 << 19]);
        let run = |q0: UnitS3Q30| {
            let (mut qi, mut qf) = (q0, f(q0));
            let mut n = dot(&qf, &qf).sqrt();
            let (mut ki, mut kf) = (Vec::new(), Vec::new());
            for (dq, k) in dqs.iter().zip(&keys) {
                qi = rotor_advance(qi, *dq);
                qf = mul(qf.map(|x| x / n), f(*dq));
                n = dot(&qf, &qf).sqrt();
                let mut r = *k;
                rotate_keys(qi, &mut r);
                ki.push(r.map(|x| x as f64));
                kf.push(mul(qf.map(|x| x / n), k.map(|x| x as f64)));
            }
            (ki, kf)
        };
        let (a, b) = (run([ONE_Q30 as i32, 0, 0, 0]), run(start));
        let (mut wi, mut wf, mut moved) = (0.0f64, 0.0f64, 0.0f64);
        for t in 0..256 {
            for s in (0..t).step_by(7) {
                let len = (dot(&a.1[t], &a.1[t]) * dot(&a.1[s], &a.1[s])).sqrt();
                wi = wi.max((dot(&a.0[t], &a.0[s]) - dot(&b.0[t], &b.0[s])).abs() / len);
                wf = wf.max((dot(&a.1[t], &a.1[s]) - dot(&b.1[t], &b.1[s])).abs() / len);
                let raw = dot(&keys[t].map(|x| x as f64), &keys[s].map(|x| x as f64));
                moved = moved.max((dot(&a.1[t], &a.1[s]) - raw).abs() / len);
            }
        }
        assert!(wf < 1e-12, "float {wf:e}");
        assert!(wi < 2e-2, "integer {wi:e}");
        assert!(moved > 0.5, "the rotor must change matches: {moved}");
    }

    #[test]
    fn rotation_keeps_the_key_length_and_rounds_symmetrically() {
        let mut rng = Rng(4);
        for _ in 0..1000 {
            let q = unit_q30([0; 4].map(|_| rng.within(1 << 30) as i64));
            let k = [0; 4].map(|_| rng.within(1 << 20));
            let (mut r, mut n) = (k, k.map(|x| -x));
            rotate_keys(q, &mut r);
            rotate_keys(q, &mut n);
            assert_eq!(r.map(|x| -x), n);
            let len = |v: [i32; 4]| v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            assert!((len(r) - len(k)).abs() < 1.1, "{k:?} -> {r:?}");
        }
        assert_eq!((div_half_away(5, 2), div_half_away(-5, 2), div_half_away(-3, 4)), (3, -3, -1));
        // Both ends of the clamp stay inside i64.
        assert!(len_err(unit_q30([ROTOR_R_MAX, -ROTOR_R_MAX, ROTOR_R_MAX, -ROTOR_R_MAX])) < 1e-8);
    }

    /// The browser test `uorlRotor` checks the same numbers.
    #[test]
    fn golden_vector_shared_with_the_browser() {
        let d = 64;
        let w: Vec<i16> = (0..4 * d as i64).map(|i| ((i * 7919) % 401 - 200) as i16).collect();
        let mut q = [1 << 30, 0, 0, 0];
        let mut k = Vec::new();
        for t in 0..50i64 {
            let x: Vec<i32> = (0..d as i64).map(|i| ((i * 613 + t * 977) % 1201 - 600) as i32).collect();
            q = rotor_advance(q, rotor_dq(MEM_MODE_ROTOR, &x, &w));
            k = (0..8).map(|i| ((i * 3571 + t * 89) % 8191 - 4095) as i32).collect();
            rotate_keys(q, &mut k);
        }
        let f = rotor_advance(q, rotor_dq(MEM_MODE_ROTOR_FIXED, &[], &fixed_turn_weights(1, 8)));
        assert_eq!((q, k, f), ([311149760, -738361857, 625618678, 345731643], vec![2274, 2806, 3081, -804, 2121, 3093, -868, 578], [570016011, -563093379, 710300965, 80010242]));
    }

    #[test]
    fn fixed_turns_have_the_stated_periods() {
        for block in 0..12 {
            let w = fixed_turn_weights(block, 8);
            let step = turn_degrees(rotor_dq(MEM_MODE_ROTOR_FIXED, &[], &w));
            let period = 360.0 / step;
            let want = (8u64 << block) as f64;
            assert!((period / want - 1.0).abs() < 0.05, "block {block}: {period}");
        }
    }
}
