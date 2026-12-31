//! Integer recurrence for offline conversion of projected weights.
//! The current key predicts the old value and writes the correction.
//! A separate current query reads the updated state. This timing differs
//! from the lagged address used in the existing native memory path.
//! The caller supplies projected channels and the activation. This module
//! makes no change to the model format, inference path or trained weights.
use crate::model::{beta_gate_q8_v11e, decay_q18_q10, qk_norm_head_q8_into};

const MEM_LIMIT: i128 = 4_194_304;
const EPS_Q76: u128 = ((1_u128 << 76) + 500_000) / 1_000_000;

/// Memory and three retained input rows for a single recurrent stage.
/// Use one instance per sequence and per stage. Cloning preserves the next
/// step. Start a new sequence with `State::default()`.
#[derive(Clone, PartialEq, Debug)]
pub struct State {
    qk_hist: [[i32; 128]; 3],
    v_hist: [[i32; 512]; 3],
    mem: [[[i32; 4]; 16]; 32],
}

impl Default for State {
    fn default() -> Self {
        Self {
            qk_hist: [[0; 128]; 3],
            v_hist: [[0; 512]; 3],
            mem: [[[0; 4]; 16]; 32],
        }
    }
}

#[inline]
fn rshift_sym(x: i128, shift: u32) -> i128 {
    if shift == 0 {
        return x;
    }
    let half = 1_u128 << (shift - 1);
    let mag = x
        .unsigned_abs()
        .checked_add(half)
        .expect("rshift add overflow")
        >> shift;
    let res = i128::try_from(mag).expect("rshift range overflow");
    if x < 0 {
        -res
    } else {
        res
    }
}

#[inline]
fn div_round_sym(num: i128, den: u128) -> i128 {
    let mag = num.unsigned_abs();
    let q = mag / den;
    let r = mag % den;
    let rounded = q + u128::from(r >= den - r);
    let res = i128::try_from(rounded).expect("div range overflow");
    if num < 0 {
        -res
    } else {
        res
    }
}

#[inline]
fn isqrt_nearest_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let mut x = 1_u128 << ((129 - n.leading_zeros()) >> 1);
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            break;
        }
        x = next;
    }
    if n - x * x > x {
        x + 1
    } else {
        x
    }
}

#[inline]
fn proj_qk_head(
    weights: &[i16],
    taps: &[&[i32; 128]; 4],
    offset: usize,
    act: &impl Fn(i32) -> i32,
) -> [i64; 4] {
    let mut raw = [0_i32; 4];
    for o in 0..4 {
        let mut acc = 0_i128;
        for (t, tap) in taps.iter().enumerate() {
            let w_off = t * 16 + o * 4;
            for i in 0..4 {
                let prod = i128::from(weights[w_off + i]) * i128::from(tap[offset + i]);
                acc = acc.checked_add(prod).expect("qk acc overflow");
            }
        }
        let shifted = i32::try_from(rshift_sym(acc, 15)).expect("qk i32 overflow");
        raw[o] = act(shifted);
    }
    let mut out = [0_i64; 4];
    // Four i32 coordinates fit in the inherited u64 sum of squares
    // except for exactly this tuple, whose norm squared is 2^64.
    assert_ne!(raw, [i32::MIN; 4], "QK squared norm overflow");
    qk_norm_head_q8_into(&raw, &mut out);
    out
}

impl State {
    /// Advance one token using the converted projections and activation.
    ///
    /// Each of 16 address groups supplies separate query and key filters.
    /// Each filter stores four row-major 4×4 Q15 matrices, oldest tap first.
    /// The input contains four query and four key coordinates per group.
    /// Value heads `g` and `g + 16` share an address, with independent state.
    /// `vals` contains four Q20 value taps and a Q20 normalization gain for
    /// each channel. `vz` supplies 512 values followed by 512 output gates.
    /// Both projections use Q20 units. The first 32 controls are write
    /// logits for the integer beta gate, followed by 32 Q10 decay factors.
    /// `act` must preserve the Q20 convention. The result contains 512
    /// channels in Q20 and the number of clamped Q18 state coordinates.
    ///
    /// # Panics
    /// Requires valid converted weights and calibrated integer ranges.
    /// Invalid filter shapes, unrepresentable intermediate values or a
    /// failing activation may panic. Discard the state after a panic.
    pub fn step(
        &mut self,
        addrs: &[(&[i16], &[i16])],
        vals: &[([i32; 4], i32)],
        qk: &[i32; 128],
        vz: &[i32; 1024],
        ctrl: &[i16; 64],
        act: impl Fn(i32) -> i32,
    ) -> ([i32; 512], usize) {
        assert_eq!(addrs.len(), 16);
        assert_eq!(vals.len(), 512);
        let qk_taps = [&self.qk_hist[0], &self.qk_hist[1], &self.qk_hist[2], qk];
        let v_taps: [&[i32]; 4] = [
            &self.v_hist[0],
            &self.v_hist[1],
            &self.v_hist[2],
            &vz[..512],
        ];
        let mut q_heads = [[0_i64; 4]; 16];
        let mut k_heads = [[0_i64; 4]; 16];
        for g in 0..16 {
            let (cq, ck) = addrs[g];
            assert_eq!(cq.len(), 64);
            assert_eq!(ck.len(), 64);
            q_heads[g] = proj_qk_head(cq, &qk_taps, g * 8, &act);
            k_heads[g] = proj_qk_head(ck, &qk_taps, g * 8 + 4, &act);
        }
        let mut out = [0_i32; 512];
        let mut clips = 0_usize;
        for h in 0..32 {
            let g = h % 16;
            let q = q_heads[g];
            let k = k_heads[g];
            let beta = i128::from(beta_gate_q8_v11e(ctrl[h] as i32));
            let decay = ctrl[32 + h] as i64;
            let mut read = [0_i128; 16];
            for d in 0..16 {
                let ch = 16 * h + d;
                let mut v_acc = 0_i128;
                for t in 0..4 {
                    let prod = i128::from(vals[ch].0[t]) * i128::from(v_taps[t][ch]);
                    v_acc = v_acc.checked_add(prod).expect("v acc overflow");
                }
                let v_pre = i32::try_from(rshift_sym(v_acc, 20)).expect("v i32 overflow");
                let v = rshift_sym(i128::from(act(v_pre)), 2);
                let mut dec = [0_i128; 4];
                let mut dot_kd = 0_i128;
                for c in 0..4 {
                    dec[c] = i128::from(decay_q18_q10(self.mem[h][d][c] as i64, decay));
                    let prod = i128::from(k[c])
                        .checked_mul(dec[c])
                        .expect("k*dec overflow");
                    dot_kd = dot_kd.checked_add(prod).expect("dot_kd overflow");
                }
                let err = v.checked_sub(rshift_sym(dot_kd, 8)).expect("err overflow");
                let mut dot_qn = 0_i128;
                for c in 0..4 {
                    let delta = beta
                        .checked_mul(i128::from(k[c]))
                        .and_then(|p| p.checked_mul(err))
                        .expect("update overflow");
                    let next = dec[c]
                        .checked_add(rshift_sym(delta, 16))
                        .expect("next overflow");
                    let clipped = if next > MEM_LIMIT {
                        clips += 1;
                        MEM_LIMIT as i32
                    } else if next < -MEM_LIMIT {
                        clips += 1;
                        -(MEM_LIMIT as i32)
                    } else {
                        next as i32
                    };
                    self.mem[h][d][c] = clipped;
                    let qn = i128::from(q[c])
                        .checked_mul(i128::from(clipped))
                        .expect("q*m overflow");
                    dot_qn = dot_qn.checked_add(qn).expect("dot_qn overflow");
                }
                read[d] = rshift_sym(dot_qn, 8);
            }
            let mut sum_sq = 0_u128;
            for &r in &read {
                let m = r.unsigned_abs();
                sum_sq = sum_sq
                    .checked_add(m.checked_mul(m).expect("r^2 overflow"))
                    .expect("ssq");
            }
            let rad = sum_sq
                .checked_mul(1_u128 << 36)
                .and_then(|s| s.checked_add(EPS_Q76))
                .expect("rms overflow");
            let rms = isqrt_nearest_u128(rad);
            for d in 0..16 {
                let ch = 16 * h + d;
                let gate = i128::from(act(vz[512 + ch]));
                let num = read[d]
                    .checked_mul(i128::from(vals[ch].1))
                    .and_then(|p| p.checked_mul(gate))
                    .expect("out num overflow");
                out[ch] = i32::try_from(div_round_sym(num, rms)).expect("out i32 overflow");
            }
        }
        self.qk_hist[0] = self.qk_hist[1];
        self.qk_hist[1] = self.qk_hist[2];
        self.qk_hist[2] = *qk;
        self.v_hist[0] = self.v_hist[1];
        self.v_hist[1] = self.v_hist[2];
        self.v_hist[2].copy_from_slice(&vz[..512]);
        (out, clips)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tap_eye(tap: usize) -> [i16; 64] {
        let mut w = [0_i16; 64];
        for i in 0..4 {
            w[tap * 16 + i * 4 + i] = 1 << 14;
        }
        w
    }

    #[test]
    fn distinct_q_and_k() {
        let w = tap_eye(3);
        let addrs = [(&w[..], &w[..]); 16];
        let mut vals = [([0_i32; 4], 0_i32); 512];
        vals[0] = ([0, 0, 0, 1 << 20], 1 << 18);
        let mut vz = [0_i32; 1024];
        vz[0] = 1 << 16;
        vz[512] = 1024;
        let ctrl = [0_i16; 64];
        let mut qk_orth = [0_i32; 128];
        qk_orth[0] = 2048;
        qk_orth[5] = 2048;
        let (out_orth, _) = State::default().step(&addrs, &vals, &qk_orth, &vz, &ctrl, |x| x);
        let mut qk_same = [0_i32; 128];
        qk_same[1] = 2048;
        qk_same[5] = 2048;
        let (out_same, _) = State::default().step(&addrs, &vals, &qk_same, &vz, &ctrl, |x| x);
        assert_eq!(out_orth[0], 0);
        assert!(out_same[0] > 0);
    }

    #[test]
    fn first_signal() {
        let w = tap_eye(3);
        let addrs = [(&w[..], &w[..]); 16];
        let mut vals = [([0_i32; 4], 0_i32); 512];
        vals[0] = ([0, 0, 0, 1 << 20], 1 << 18);
        vals[256] = ([0, 0, 0, 1 << 20], 1 << 18);
        let mut qk = [0_i32; 128];
        qk[0] = 2048;
        qk[4] = 2048;
        let mut vz = [0_i32; 1024];
        vz[0] = 1 << 16;
        vz[256] = 1 << 16;
        vz[512] = 1024;
        vz[768] = 1024;
        let (out, clips) = State::default().step(&addrs, &vals, &qk, &vz, &[0; 64], |x| x);
        assert_eq!(clips, 0);
        assert!(out[0] > 0 && out[256] > 0);
        assert_eq!(out[1], 0);
    }

    #[test]
    fn lag_and_reset() {
        let w = tap_eye(2);
        let addrs = [(&w[..], &w[..]); 16];
        let mut vals = [([0_i32; 4], 0_i32); 512];
        vals[0] = ([0, 0, 1 << 20, 0], 1 << 18);
        let mut qk = [0_i32; 128];
        qk[0] = 2048;
        qk[4] = 2048;
        let mut vz_sig = [0_i32; 1024];
        vz_sig[0] = 1 << 16;
        vz_sig[512] = 1024;
        let mut vz_zero = [0_i32; 1024];
        vz_zero[512] = 1024;
        let mut st = State::default();
        let (o0, _) = st.step(&addrs, &vals, &qk, &vz_sig, &[0; 64], |x| x);
        let after_o0 = st.clone();
        let (o1, _) = st.step(&addrs, &vals, &[0; 128], &vz_zero, &[0; 64], |x| x);
        let (o2, _) = st.step(&addrs, &vals, &[0; 128], &vz_zero, &[0; 64], |x| x);
        assert_eq!(o0[0], 0);
        assert!(o1[0] > 0);
        assert_eq!(o2[0], 0);
        let mut reset = State::default();
        let (r0, _) = reset.step(&addrs, &vals, &qk, &vz_sig, &[0; 64], |x| x);
        assert_eq!(r0, o0);
        assert_eq!(reset, after_o0);
    }

    #[test]
    fn populated_memory_predicts_with_this_key() {
        let w = tap_eye(3);
        let addrs = [(&w[..], &w[..]); 16];
        let mut vals = [([0; 4], 0); 512];
        vals[0] = ([0, 0, 0, 1 << 20], 1 << 18);
        let mut ctrl = [0; 64];
        ctrl[32..].fill(1024);
        let mut qk = [0; 128];
        qk[1] = 2048;
        qk[5] = 2048;
        let mut vz = [0; 1024];
        vz[0] = 1 << 16;
        vz[512] = 1024;
        let mut state = State::default();
        let (first, _) = state.step(&addrs, &vals, &qk, &vz, &ctrl, |x| x);
        let saved = state.mem[0][0];
        assert!(first[0] > 0 && saved[1] > 0);
        assert_eq!(saved[0], 0);
        qk[5] = 0;
        qk[4] = 2048;
        vz[0] = 0;
        let (second, _) = state.step(&addrs, &vals, &qk, &vz, &ctrl, |x| x);
        assert_eq!(second[0], first[0]);
        assert_eq!(state.mem[0][0], saved);
    }
}
