//! Offline row encoding for a signed output projection.
//!
//! The caller supplies a lower Cholesky factor L of the positive definite
//! input Gram matrix and a row quantizer in the same coordinates as W.
//! Both arms are scored on the original W, including quantization error.

use super::CHANNELS;

/// Convert one physical DOWN column to coefficient units for the signed
/// Walsh reader that takes Q12 products, shifts by 18 and emits Q16.
/// With unnormalized Walsh H and signs S, the reader implements
/// d = S H q / 2^(16 + 18 - 12). Inverting H introduces 1 / CHANNELS.
/// This is an offline transform before gain and direction quantization.
pub fn down_coordinates(
    column: &[f32; CHANNELS],
    signs: &[i8; CHANNELS],
    out: &mut [f64; CHANNELS],
) -> Result<(), &'static str> {
    const SCALE: f64 = (1u64 << (16 + 18 - 12)) as f64 / CHANNELS as f64;
    if !column.iter().all(|v| v.is_finite()) || !signs.iter().all(|s| matches!(s, -1 | 1)) {
        return Err("invalid DOWN column or signs");
    }
    for j in 0..CHANNELS {
        out[j] = SCALE * f64::from(column[j]) * f64::from(signs[j]);
    }
    let mut half = 1;
    while half < CHANNELS {
        for chunk in out.chunks_exact_mut(2 * half) {
            let (left, right) = chunk.split_at_mut(half);
            for (a, b) in left.iter_mut().zip(right) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    Ok(())
}

/// Complete packed rows in ascending input order, with their objective value.
pub struct Candidate {
    pub bytes: Vec<u8>,
    pub loss: f64,
    pub feedback: bool,
}

/// Encode row-major W (n × width) under the metric L Lᵀ (n × n).
/// Both arms visit rows from n−1 to zero. The quantizer must be deterministic
/// and write a complete packed row and its decoded values, without committing
/// either arm externally. The caller owns any format-specific validation.
/// The independent encoding wins exact ties.
pub fn encode(
    w: &[f64],
    l: &[f64],
    row_bytes: usize,
    quantize: impl Fn(usize, &[f64], &mut [u8], &mut [f64]) -> Result<(), &'static str>,
) -> Result<Candidate, &'static str> {
    let n = l.len().isqrt();
    if n == 0 || n * n != l.len() || w.is_empty() || w.len() % n != 0 || row_bytes == 0 {
        return Err("invalid projection dimensions");
    }
    let width = w.len() / n;
    let size = n.checked_mul(row_bytes).ok_or("packed length overflow")?;
    if !w.iter().chain(l).all(|v| v.is_finite()) {
        return Err("nonfinite projection input");
    }
    for (i, row) in l.chunks_exact(n).enumerate() {
        if row[i] <= 0.0 || row[i + 1..].iter().any(|&v| v != 0.0) {
            return Err("invalid lower Cholesky factor");
        }
    }

    let arm = |feedback: bool| -> Result<Candidate, &'static str> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| "packed allocation failed")?;
        bytes.resize(size, 0);
        let mut error = vec![0.0; w.len()];
        let mut target = vec![0.0; width];
        for i in (0..n).rev() {
            let original = &w[i * width..][..width];
            target.copy_from_slice(original);
            if feedback {
                for j in i + 1..n {
                    let ratio = l[j * n + i] / l[i * n + i];
                    for (v, &e) in target.iter_mut().zip(&error[j * width..][..width]) {
                        *v += ratio * e;
                    }
                }
            }
            if !target.iter().all(|v| v.is_finite()) {
                return Err("nonfinite quantizer target");
            }
            let row = &mut error[i * width..][..width];
            row.fill(f64::NAN);
            quantize(i, &target, &mut bytes[i * row_bytes..][..row_bytes], row)?;
            // Rebase on W, never on the feedback-adjusted target.
            for (e, &v) in row.iter_mut().zip(original) {
                *e = v - *e;
                if !e.is_finite() {
                    return Err("invalid reconstructed row");
                }
            }
        }

        // Accumulate the squared Frobenius norm of Lᵀ(W-Q).
        let mut loss = 0.0;
        for i in 0..n {
            target.fill(0.0);
            for j in i..n {
                for (v, &e) in target.iter_mut().zip(&error[j * width..][..width]) {
                    *v += l[j * n + i] * e;
                }
            }
            for &v in &target {
                loss += v * v;
            }
        }
        if !loss.is_finite() {
            return Err("nonfinite projection loss");
        }
        Ok(Candidate {
            bytes,
            loss,
            feedback,
        })
    };
    let independent = arm(false)?;
    let coupled = arm(true)?;
    Ok(if coupled.loss < independent.loss {
        coupled
    } else {
        independent
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn down_columns_round_trip_through_the_integer_reader_units() {
        let mut signs = std::array::from_fn(|i| if i % 3 == 0 { -1 } else { 1 });
        let mut d = [0f32; CHANNELS];
        for (j, value) in [(0, 0.5), (53, -0.125), (2047, 0.0625)] {
            d[j] = value;
        }
        let mut q = [0.; CHANNELS];
        down_coordinates(&d, &signs, &mut q).unwrap();
        // Direct parity sums give an independent inverse without another FWHT.
        for j in 0..CHANNELS {
            let sum: i64 = q
                .iter()
                .enumerate()
                .map(|(k, &x)| {
                    if (j & k).count_ones() % 2 == 0 {
                        x as i64
                    } else {
                        -(x as i64)
                    }
                })
                .sum();
            for h in [4096i64, -5120] {
                let actual = (i64::from(signs[j]) * sum * h + (1 << 17)) >> 18;
                let expected = (f64::from(d[j]) * h as f64 * 16.0) as i64;
                assert_eq!(actual, expected);
            }
        }
        signs[1] = 0;
        assert!(down_coordinates(&d, &signs, &mut q).is_err());
    }

    fn nearest(_: usize, x: &[f64], b: &mut [u8], q: &mut [f64]) -> Result<(), &'static str> {
        for ((&v, byte), decoded) in x.iter().zip(b).zip(q) {
            let value = v.round() as i8;
            *byte = value as u8;
            *decoded = f64::from(value);
        }
        Ok(())
    }

    #[test]
    fn descending_feedback_uses_original_error_and_transposed_metric() {
        let w = [0.125, -0.125, 0.25, -0.25, 0.375, -0.375];
        let l = [1., 0., 0., 1., 1., 0., 2., 1., 1.];
        let out = encode(&w, &l, 2, nearest).unwrap();
        // Middle targets ±0.625 snap to ±1. Original errors ∓0.75
        // cancel the last row's contribution at the first row.
        assert!(out.feedback);
        assert_eq!(out.bytes, [0, 0, 1, 255, 0, 0]);
        assert_eq!(
            out.loss,
            2.0 * (0.125_f64.powi(2) + 2.0 * 0.375_f64.powi(2))
        );
    }

    #[test]
    fn independent_wins_when_feedback_is_worse_or_tied() {
        let l = [1., 0., 0., 2.5, 1., 0., 0., 1., 1.];
        let out = encode(&[-0.25, 0.125, 0.4375], &l, 1, nearest).unwrap();
        assert!(!out.feedback);
        assert_eq!(out.bytes, [0, 0, 0]);
        assert_eq!(
            out.loss,
            0.0625_f64.powi(2) + 0.5625_f64.powi(2) + 0.4375_f64.powi(2)
        );
        let tied = encode(&[0.125, 0.375], &[1., 0., 1., 1.], 1, nearest).unwrap();
        assert!(!tied.feedback);
        assert_eq!(tied.bytes, [0, 0]);
        assert_eq!(tied.loss, 0.390625);
    }

    #[test]
    fn malformed_factor_or_incomplete_row_fails() {
        assert!(encode(&[1., 2.], &[1., 1., 0., 1.], 1, nearest).is_err());
        assert!(encode(&[1., 2.], &[1.], 1, |_, _, _, _| Ok(())).is_err());
        assert!(encode(&[1.], &[1.], 1, |_, _, _, _| Err("rejected")).is_err());
    }
}
