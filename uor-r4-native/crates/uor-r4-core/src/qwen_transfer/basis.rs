//! Coordinate change used by scripts/lane2/qwen4_extract_fwht_bundle.cpp.
//! Apply the same orthogonal transform to a donor read and to each row
//! consuming that read. This preserves inner products before quantization.
//! Trained native weights can have moved away from this original basis.

use super::CHANNELS;

pub(super) fn signs() -> [i8; CHANNELS] {
    let mut state = 0x5157_454e_3451_2048u64;
    std::array::from_fn(|_| {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        if (z ^ (z >> 31)) & 1 == 0 {
            -1
        } else {
            1
        }
    })
}

/// Return H diag(signs) x / sqrt(2048) in natural Walsh order. Keep all
/// coordinates, including DC. This does not fit a scale or normalize x.
pub fn to_bundle(x: &[f64]) -> Result<Vec<f64>, &'static str> {
    if x.len() != CHANNELS {
        return Err("expected one donor channel vector");
    }
    let mut y = x.to_vec();
    for (v, s) in y.iter_mut().zip(signs()) {
        *v *= f64::from(s);
    }
    let mut width = 1;
    while width < CHANNELS {
        for chunk in y.chunks_exact_mut(2 * width) {
            let (left, right) = chunk.split_at_mut(width);
            for (a, b) in left.iter_mut().zip(right) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        width *= 2;
    }
    let scale = (CHANNELS as f64).sqrt().recip();
    for v in &mut y {
        *v *= scale;
        if !v.is_finite() {
            return Err("nonfinite bundle coordinate");
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_precedes_transform_and_gain_survives() {
        let mut x = [0.0; CHANNELS];
        x[0] = 3.0;
        x[1] = 4.0;
        x[6] = 12.0;
        let y = to_bundle(&x).unwrap();
        for (i, &v) in y.iter().enumerate() {
            let h = |k: usize| {
                if (i & k).count_ones() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                }
            };
            let expected = -3.0 + 4.0 * h(1) - 12.0 * h(6);
            assert!((v * (CHANNELS as f64).sqrt() - expected).abs() < 1e-13);
        }
        assert!((y.iter().map(|v| v * v).sum::<f64>() - 169.0).abs() < 1e-10);
        assert!(to_bundle(&x[1..]).is_err());
        x[1] = f64::NAN;
        assert!(to_bundle(&x).is_err());
    }
}
