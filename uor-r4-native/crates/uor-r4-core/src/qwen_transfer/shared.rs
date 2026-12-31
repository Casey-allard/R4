//! Offline integer reference for one Qwen shared expert. This is a conversion
//! intermediate. It has no model dispatch, streaming format or inference hook.
//!
//! Input and output use the original signed Walsh basis. Factor the rotation
//! outside the operator to retain each learned nonlinearity in its own frame.
//! Keep 512 gate and UP rows paired with the corresponding DOWN columns.
//! The independent scalar gate modulates the whole branch exactly once.

use super::{basis::signs, CHANNELS as D};
const H: usize = 512;
const WIDTH: usize = 32;
const TILE: usize = 4 + WIDTH;
const MATRIX: usize = D * H / WIDTH * TILE;
const LUT: usize = 24 * 256 + 1;
const ONE: i64 = 1 << 30;
const MAGIC: &[u8; 8] = b"R4SHR001";
type R<T> = Result<T, &'static str>;

/// Shared branch, with the same provenance and layer for all four tensors.
/// The caller is responsible for binding these inputs to a source manifest.
/// Supply original little-endian Q8_0 blocks in row-major order, each with
/// an FP16 scale followed by 32 signed mantissas. DOWN has D rows of width H.
/// Gate and UP have H rows of width D. The scalar gate has D FP32 weights.
pub fn compile(branch: &[f32], gate: &[u8], up: &[u8], down: &[u8]) -> R<Vec<u8>> {
    if branch.len() != D
        || [gate, up, down]
            .iter()
            .any(|w| w.len() != D * H / WIDTH * 34)
    {
        return Err("invalid shared tensor length");
    }
    let mut bytes = Vec::with_capacity(SIZE);
    bytes.extend_from_slice(MAGIC);
    // Generate the positive sigmoid table once during conversion.
    for j in 0..LUT {
        let v = (ONE as f64 / (1. + (-(j as f64) / 256.).exp())).round() as i32;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in branch {
        let q = (v as f64 * (1 << 24) as f64).round();
        if !q.is_finite() || q.abs() > i32::MAX as f64 {
            return Err("scalar gate outside Q24");
        }
        bytes.extend_from_slice(&(q as i32).to_le_bytes());
    }
    for matrix in [gate, up, down] {
        for block in matrix.chunks_exact(34) {
            let raw = u16::from_le_bytes([block[0], block[1]]);
            let e = (raw >> 10) & 31;
            let m = i64::from(raw & 1023);
            if e == 31 {
                return Err("nonfinite Q8_0 scale");
            }
            // FP16 to Q24 is exact, including subnormals and negative scales.
            let a = if e == 0 { m } else { (1024 + m) << (e - 1) };
            let q = i32::try_from(a).map_err(|_| "block scale outside Q24")?;
            let signed = if raw >> 15 == 0 { q } else { -q };
            bytes.extend_from_slice(&signed.to_le_bytes());
            bytes.extend_from_slice(&block[2..]);
        }
    }
    Ok(bytes)
}

/// Size in bytes of the fixed-width conversion record, including the LUT.
pub const SIZE: usize = 8 + 4 * (LUT + D) + 3 * MATRIX;
pub struct Shared<'a> {
    table: &'a [u8],
    branch: &'a [u8],
    gate: &'a [u8],
    up: &'a [u8],
    down: &'a [u8],
}

fn word(b: &[u8]) -> i64 {
    i64::from(i32::from_le_bytes(b[..4].try_into().unwrap()))
}
fn rounded(x: i128, bits: u32) -> R<i64> {
    let a = (x.unsigned_abs() + (1u128 << (bits - 1))) >> bits;
    i64::try_from(a)
        .map(|v| if x < 0 { -v } else { v })
        .map_err(|_| "shared value overflow")
}

fn had(x: &mut [i64]) -> R<()> {
    let mut width = 1;
    while width < x.len() {
        for pair in x.chunks_exact_mut(width * 2) {
            let (l, r) = pair.split_at_mut(width);
            for (a, b) in l.iter_mut().zip(r) {
                (*a, *b) = (
                    a.checked_add(*b).ok_or("Walsh sum overflow")?,
                    a.checked_sub(*b).ok_or("Walsh difference overflow")?,
                );
            }
        }
        width *= 2;
    }
    Ok(())
}

// Nearest integer to x / (units * sqrt(D)), ties away from zero.
// Compare against the exact squared half-integer boundary.
fn normalize(x: i64, units: u64) -> R<i64> {
    let a = u128::from(x.unsigned_abs());
    if a >= 1 << 62 {
        return Err("shared transform overflow");
    }
    let d = D as u128 * u128::from(units).pow(2);
    let k = (a * a / d).isqrt();
    let round = u128::from(4 * a * a >= (2 * k + 1).pow(2) * d);
    Ok(x.signum() * (k + round) as i64)
}

// Q20 inputs. Each block of 32 weights has its own signed Q24 scale.
// Even a full-width row with i64 inputs has magnitude below 2^113
// before division (63 + 7 + 31 + 11 bits).
fn linear(row: &[u8], x: &[i64]) -> R<i64> {
    let mut total = 0i128;
    for (block, chunk) in row.chunks_exact(TILE).zip(x.chunks_exact(WIDTH)) {
        let sum: i128 = block[4..]
            .iter()
            .zip(chunk)
            .map(|(&w, &v)| i128::from(w as i8) * i128::from(v))
            .sum();
        total += i128::from(word(block)) * sum;
    }
    rounded(total, 24)
}

impl<'a> Shared<'a> {
    /// Verify the enclosing artifact digest separately before opening.
    pub fn open(bytes: &'a [u8]) -> R<Self> {
        if bytes.len() != SIZE || &bytes[..8] != MAGIC {
            return Err("invalid shared record");
        }
        let (table, rest) = bytes[8..].split_at(LUT * 4);
        let (branch, rest) = rest.split_at(D * 4);
        let (gate, rest) = rest.split_at(MATRIX);
        let (up, down) = rest.split_at(MATRIX);
        let mut last = ONE / 2;
        for v in table.chunks_exact(4).map(word) {
            if v < last || v > ONE {
                return Err("invalid sigmoid table");
            }
            last = v;
        }
        if word(table) != ONE / 2 || last != ONE {
            return Err("invalid sigmoid endpoints");
        }
        Ok(Self {
            table,
            branch,
            gate,
            up,
            down,
        })
    }
    // Q20 in, Q30 out, linear interpolation on the positive half.
    fn sigmoid(&self, v: i64) -> i64 {
        let a = v.unsigned_abs();
        let i = (a >> 12) as usize;
        let p = if a >= 24 << 20 {
            ONE
        } else {
            let left = word(&self.table[4 * i..]);
            let right = word(&self.table[4 * (i + 1)..]);
            left + (((right - left) * (a as i64 & 4095) + 2048) >> 12)
        };
        if v < 0 {
            ONE - p
        } else {
            p
        }
    }
    /// Interpret each archived native code as code / 3. Return signed
    /// Q16 in bundle coordinates before routing, injection or clipping.
    pub fn from_codes(&self, code: &[i32]) -> R<Vec<i64>> {
        self.evaluate(code, 3, -7..=7)
    }
    /// Separate input-scale control using the normalized state before INT4.
    pub fn from_normed(&self, normed: &[i32]) -> R<Vec<i64>> {
        self.evaluate(normed, 256, -2048..=2047)
    }
    fn evaluate(
        &self,
        values: &[i32],
        units: u64,
        range: std::ops::RangeInclusive<i32>,
    ) -> R<Vec<i64>> {
        if values.len() != D || !values.iter().all(|v| range.contains(v)) {
            return Err("invalid shared input");
        }
        let mut x: Vec<_> = values.iter().map(|&v| i64::from(v)).collect();
        had(&mut x)?;
        let signs = signs();
        for (v, &sign) in x.iter_mut().zip(&signs) {
            *v = normalize(*v << 20, units)? * i64::from(sign);
        }
        let mut out = self.apply(&x)?;
        for (v, sign) in out.iter_mut().zip(signs) {
            *v = v
                .checked_mul(i64::from(sign))
                .ok_or("shared sign overflow")?;
        }
        had(&mut out)?;
        for v in &mut out {
            *v = normalize(*v, 16)?;
        }
        Ok(out)
    }
    /// Evaluate a donor FFN mixer read directly in its physical coordinates.
    /// The result is already scalar-gated. Add it to the routed response
    /// before applying the four stream injections. Both sides are Q20.
    pub fn from_donor_q20(&self, mixed: &[i32]) -> R<Vec<i32>> {
        if mixed.len() != D {
            return Err("invalid donor mixer width");
        }
        let x: Vec<_> = mixed.iter().copied().map(i64::from).collect();
        self.apply(&x)?
            .into_iter()
            .map(|v| i32::try_from(v).map_err(|_| "shared Q20 output overflow"))
            .collect()
    }
    fn apply(&self, x: &[i64]) -> R<Vec<i64>> {
        let scalar = rounded(
            self.branch
                .chunks_exact(4)
                .zip(x)
                .map(|(w, &v)| i128::from(word(w)) * i128::from(v))
                .sum(),
            24,
        )?;
        let factor = self.sigmoid(scalar);
        let row_bytes = D / WIDTH * TILE;
        let mut hidden = [0i64; H];
        for (j, h) in hidden.iter_mut().enumerate() {
            let span = j * row_bytes..(j + 1) * row_bytes;
            let g = linear(&self.gate[span.clone()], x)?;
            let u = linear(&self.up[span], x)?;
            let product = i128::from(g) * i128::from(u);
            *h = rounded(
                product
                    .checked_mul(i128::from(self.sigmoid(g)))
                    .ok_or("gate overflow")?,
                50,
            )?;
        }
        let mut out = Vec::with_capacity(D);
        for row in self.down.chunks_exact(H / WIDTH * TILE) {
            let value = linear(row, &hidden)?;
            out.push(rounded(i128::from(value) * i128::from(factor), 30)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn asymmetric_pair_scalar_gate_and_signed_output() {
        let mut branch = [0.; D];
        branch[0] = 1. / 32.;
        let mut gate = vec![0; D * H / WIDTH * 34];
        let mut up = gate.clone();
        let mut down = gate.clone();
        // One active hidden channel, 11. Only output coordinate 1 is written.
        let input = 11 * (D / WIDTH) * 34;
        gate[input..input + 3].copy_from_slice(&[0, 0xa8, 1]); // -1/32
        up[input..input + 3].copy_from_slice(&[0, 0x30, 1]); // 1/8
        let out = H / WIDTH * 34;
        down[out..out + 2].copy_from_slice(&[0, 0x38]); // 1/2
        down[out + 2 + 11] = 1;
        let record = compile(&branch, &gate, &up, &down).unwrap();
        let op = Shared::open(&record).unwrap();
        // Only one physical output. A Walsh transform here would spread
        // this contribution across every stream coordinate.
        assert!(op.from_donor_q20(&[0; D - 1]).is_err());
        for sign in [-1, 1] {
            let mut x = [0; D];
            x[0] = sign * (32 << 20);
            let actual = op.from_donor_q20(&x).unwrap();
            let mut expected = vec![0; D];
            let z = f64::from(sign);
            expected[1] = (-2097152.0 / ((1. + z.exp()) * (1. + (-z).exp()))).round() as i32;
            assert!((actual[1] - expected[1]).abs() <= 1);
            assert!(actual.iter().enumerate().all(|(i, &v)| i == 1 || v == 0));
        }
        let y = op.from_codes(&[3; D]).unwrap();
        assert_eq!(y, op.from_normed(&[256; D]).unwrap());
        let a = (D as f64).sqrt() / 32.;
        let expected = -(a / 16.) / ((1. + (-a).exp()) * (1. + a.exp()));
        for (i, v) in y.iter().enumerate() {
            let sign = if i % 2 == 0 { 1. } else { -1. };
            assert!((*v as f64 / 65536. - sign * expected).abs() < 1.0e-5);
        }
        // Move the gate off channel 11. Neither path may leak across channels.
        gate[input + 2] = 0;
        gate[2] = 1;
        gate[1] = 0xa8;
        let changed = compile(&branch, &gate, &up, &down).unwrap();
        assert_eq!(
            Shared::open(&changed).unwrap().from_codes(&[3; D]).unwrap(),
            vec![0; D]
        );
        assert!(op.from_codes(&[8; D]).is_err());
        assert!(op.from_normed(&[0; 1]).is_err());
        assert!(Shared::open(&record[..SIZE - 1]).is_err());
        gate[1] = 0x7c;
        assert!(compile(&branch, &gate, &up, &down).is_err());
    }
}
