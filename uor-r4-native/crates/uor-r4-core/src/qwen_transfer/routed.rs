//! Offline correction of a packed routed expert response.
//!
//! For output block j, compute A_j M_j + sum_e p_e B_e,j. A is the
//! original signed routed sum, M is a general 4 by 4 linear map, and B
//! supplies one signed direction per expert. The map can change lengths
//! and angles. It is not constrained to be a quaternion rotation.
//! Use the same masses as the original mixture. Add the scalar-gated shared
//! branch separately, then scatter once into the residual streams.
//!
//! This conversion primitive is independent of model dispatch and generation.

use super::CHANNELS as D;

const EXPERTS: usize = 256;
const MATRIX: usize = 4 * D;
const STRIDE: usize = 4 + D;
const MAGIC: &[u8; 8] = b"R4RPR001";
const ONE: i32 = 1 << 24;
pub const SIZE: usize = 8 + 2 * MATRIX + EXPERTS * STRIDE;
type R<T> = Result<T, &'static str>;

/// Eight distinct expert addresses with nonnegative Q24 masses totaling one.
pub type Mixture = [(u8, i32); 8];

/// Pack matrices in block, input, output order. Directions are expert-major
/// with one positive Q24 scale per row. Use identity and zero for an exact
/// pass-through. Inputs and provenance must come from the same donor layer.
pub fn compile(matrices: &[f64], directions: &[f64]) -> R<Vec<u8>> {
    if matrices.len() != MATRIX || directions.len() != EXPERTS * D {
        return Err("invalid routed correction dimensions");
    }
    let mut out = Vec::with_capacity(SIZE);
    out.extend_from_slice(MAGIC);
    for &v in matrices {
        let x = (v * 4096.).round();
        if !(f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&x) {
            return Err("matrix coefficient outside Q12");
        }
        out.extend_from_slice(&(x as i16).to_le_bytes());
    }
    for row in directions.chunks_exact(D) {
        if !row.iter().all(|v| v.is_finite()) {
            return Err("nonfinite direction");
        }
        let peak = row.iter().map(|v| v.abs()).fold(0., f64::max);
        let scale = (peak * f64::from(ONE) / 127.).ceil().max(1.);
        if scale > f64::from(i32::MAX) {
            return Err("direction scale outside Q24");
        }
        out.extend_from_slice(&(scale as i32).to_le_bytes());
        for &v in row {
            let code = (v * f64::from(ONE) / scale).round();
            if !(-127.0..=127.0).contains(&code) {
                return Err("invalid direction mantissa");
            }
            out.push(code as i8 as u8);
        }
    }
    Ok(out)
}

fn gain(row: &[u8]) -> i32 {
    i32::from_le_bytes(row[..4].try_into().unwrap())
}

pub struct Correction<'a> {
    matrices: &'a [u8],
    directions: &'a [u8],
}

impl<'a> Correction<'a> {
    /// Verify the digest of the enclosing artifact separately.
    pub fn open(data: &'a [u8]) -> R<Self> {
        if data.len() != SIZE || &data[..8] != MAGIC {
            return Err("invalid routed correction record");
        }
        let (matrices, directions) = data[8..].split_at(2 * MATRIX);
        if directions
            .chunks_exact(STRIDE)
            .any(|row| gain(row) <= 0 || row[4..].contains(&128))
        {
            return Err("invalid signed direction");
        }
        Ok(Self {
            matrices,
            directions,
        })
    }

    /// Both the input and output use physical donor coordinates in Q20.
    /// An invalid mixture or overflow leaves the caller's input untouched.
    pub fn apply_q20(&self, routed: &[i32], mixture: &Mixture) -> R<Vec<i32>> {
        if routed.len() != D {
            return Err("invalid routed width");
        }
        let mut sums = vec![0i128; D];
        let mut seen = [false; EXPERTS];
        let mut total = 0;
        for &(id, mass) in mixture {
            let e = usize::from(id);
            if seen[e] || !(0..=ONE).contains(&mass) {
                return Err("invalid expert or mass");
            }
            seen[e] = true;
            total += mass;
            let row = &self.directions[e * STRIDE..][..STRIDE];
            let weight = i128::from(mass) * i128::from(gain(row));
            for (sum, &code) in sums.iter_mut().zip(&row[4..]) {
                *sum += weight * i128::from(code as i8);
            }
        }
        if total != ONE {
            return Err("incorrect route mass");
        }
        let mut out = Vec::with_capacity(D);
        for (j, matrix) in self.matrices.chunks_exact(32).enumerate() {
            for k in 0..4 {
                let mut v = 0i64;
                for i in 0..4 {
                    let a = 8 * i + 2 * k;
                    let w = i16::from_le_bytes([matrix[a], matrix[a + 1]]);
                    v += i64::from(routed[4 * j + i]) * i64::from(w);
                }
                // Q32 and Q48 meet before rounding. Half steps go toward
                // positive infinity, as in the following carrier injection.
                let raw = ((i128::from(v) << 16) + sums[4 * j + k] + (1 << 27)) >> 28;
                out.push(i32::try_from(raw).map_err(|_| "routed Q20 overflow")?);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_actions_and_mass_are_composed_before_rounding() {
        let mut matrices = vec![0.; MATRIX];
        for i in 0..D {
            matrices[4 * i + i % 4] = 1.;
        }
        let mut dirs = vec![0.; EXPERTS * D];
        let mut x = vec![0; D];
        x[..4].copy_from_slice(&[-1, 200, -8, 7]);
        let p: Mixture = std::array::from_fn(|i| (i as u8, ONE / 8));
        let record = compile(&matrices, &dirs).unwrap();
        assert_eq!(
            Correction::open(&record)
                .unwrap()
                .apply_q20(&x, &p)
                .unwrap(),
            x
        );
        // -1 * -1/2 minus a quarter tick rounds to zero. Prematurely
        // rounding the matrix product would add a tick to coordinate 1.
        matrices[1] = -0.5;
        dirs[3 * D + 1] = -2. / 1048576.;
        dirs[6 * D + 2] = 8. / 1048576.;
        let mut record = compile(&matrices, &dirs).unwrap();
        let op = Correction::open(&record).unwrap();
        let y = op.apply_q20(&x, &p).unwrap();
        assert_eq!(&y[..4], &[-1, 200, -7, 7]);
        let mut perm = p;
        perm.rotate_left(3);
        assert_eq!(op.apply_q20(&x, &perm).unwrap(), y);
        perm[0] = perm[1];
        assert!(op.apply_q20(&x, &perm).is_err());
        let mut q = p;
        q[0].1 -= 1;
        assert!(op.apply_q20(&x, &q).is_err());
        assert!(op.apply_q20(&x[1..], &p).is_err());
        x[2] = i32::MAX;
        assert!(op.apply_q20(&x, &p).is_err());
        assert!(Correction::open(&record[..SIZE - 1]).is_err());
        record[8 + 2 * MATRIX..][..4].fill(0);
        assert!(Correction::open(&record).is_err());
        dirs[5] = f64::NAN;
        assert!(compile(&matrices, &dirs).is_err());
    }
}
