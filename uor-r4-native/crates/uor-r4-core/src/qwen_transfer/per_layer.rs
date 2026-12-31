//! Offline Qwen transfer of per-layer token history.
//!
//! A sequence is bound to a layout. The caller supplies the authenticated
//! packed rows for that layout and controls sequence resets. Only declared
//! bands are reachable, even when a source tensor has trailing padding.
//! Fetch callbacks can have their own side effects. A failed step preserves
//! the history in this module, so retry with the same source and token.
//! This does not install a table or change inference.

const TABLE: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn scale_lane(neg_scale: bool, mant: u64, shift: i32, code: i8) -> Result<i32, &'static str> {
    let neg = neg_scale ^ (code < 0);
    let num = mant * code.unsigned_abs() as u64;
    let mag = if shift < 0 {
        let r = (-shift) as u32;
        (num + (1u64 << (r - 1))) >> r
    } else {
        num << shift as u32
    };
    let magnitude = i32::try_from(mag).map_err(|_| "i32 overflow")?;
    Ok(if neg { -magnitude } else { magnitude })
}

/// Decode four consecutive IQ4_NL blocks into a signed Q20 row. Each block
/// starts with a binary16 scale and has sixteen low/high nibble pairs.
/// Round ties away from zero and reject non-finite scales and magnitudes
/// of 2^31 or larger. No floating-point conversion is used in the reader.
pub fn decode(raw: &[u8; 72]) -> Result<[i32; 128], &'static str> {
    let mut out = [0i32; 128];
    for b in 0..4 {
        let base = b * 18;
        let bits = u16::from_le_bytes([raw[base], raw[base + 1]]);
        let exp = (bits >> 10) & 0x1f;
        if exp == 0x1f {
            return Err("non-finite scale");
        }
        let neg_scale = bits >> 15 != 0;
        let frac = (bits & 0x03ff) as u64;
        let (mant, shift) = if exp == 0 {
            (frac, -4)
        } else {
            (1024 | frac, exp as i32 - 5)
        };
        let dst = b * 32;
        for j in 0..16 {
            let byte = raw[base + 2 + j];
            out[dst + j] = scale_lane(neg_scale, mant, shift, TABLE[(byte & 0x0f) as usize])?;
            out[dst + j + 16] = scale_lane(neg_scale, mant, shift, TABLE[(byte >> 4) as usize])?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod decode_tests {
    use super::{decode, TABLE};

    fn ref_lane(bits: u16, code: i8) -> Result<i32, &'static str> {
        let exp = (bits >> 10) & 0x1f;
        if exp == 0x1f {
            return Err("non-finite scale");
        }
        let sign = if bits >> 15 != 0 { -1.0_f64 } else { 1.0_f64 };
        let frac = (bits & 0x03ff) as f64;
        let scale = if exp == 0 {
            sign * frac * 2.0_f64.powi(-24)
        } else {
            sign * (1024.0 + frac) * 2.0_f64.powi(exp as i32 - 25)
        };
        let v = (scale * code as f64 * 1_048_576.0_f64).round();
        if v <= i32::MIN as f64 || v > i32::MAX as f64 {
            Err("i32 overflow")
        } else {
            Ok(v as i32)
        }
    }

    fn blk(bits: u16, fill: u8) -> [u8; 72] {
        let mut raw = [0u8; 72];
        raw[0..2].copy_from_slice(&bits.to_le_bytes());
        raw[2..18].fill(fill);
        raw
    }

    #[test]
    fn edge_cases() {
        assert_eq!(decode(&blk(0x0000, 0x0f)).unwrap(), [0; 128]);
        assert_eq!(decode(&blk(0x8000, 0x0f)).unwrap(), [0; 128]);
        let pair = |b| {
            let o = decode(&blk(b, 0x08)).unwrap();
            (o[0], o[16])
        };
        assert_eq!(pair(0x0001), (0, -8));
        assert_eq!(pair(0x8008), (-1, 64));
        assert_eq!(pair(0x0008), (1, -64));
        assert_eq!(pair(0x0400), (64, -8128));
        assert_eq!(pair(0x8400), (-64, 8128));
        assert!(decode(&blk(0xe800, 0x88)).is_err());
        for bad in [0x6800u16, 0x7c00, 0xfc00, 0x7e00, 0xfe01] {
            assert!(decode(&blk(bad, 0x88)).is_err());
        }
    }

    #[test]
    fn multiblock_planted_ordering() {
        let scales = [0x0400u16, 0x8400, 0x0008, 0xbc00];
        let mut raw = [0u8; 72];
        for (b, &s) in scales.iter().enumerate() {
            raw[b * 18..b * 18 + 2].copy_from_slice(&s.to_le_bytes());
            for j in 0..16 {
                raw[b * 18 + 2 + j] = ((((15 - j + b * 3) & 15) << 4) | ((j + b) & 15)) as u8;
            }
        }
        let out = decode(&raw).unwrap();
        for (b, &s) in scales.iter().enumerate() {
            for j in 0..16 {
                assert_eq!(out[b * 32 + j], ref_lane(s, TABLE[(j + b) & 15]).unwrap());
                assert_eq!(
                    out[b * 32 + j + 16],
                    ref_lane(s, TABLE[(15 - j + b * 3) & 15]).unwrap()
                );
            }
        }
    }

    #[test]
    fn all_f16_scales_against_reference() {
        let mut raw = [0u8; 72];
        for j in 0..16 {
            raw[2 + j] = (((15 - j) << 4) | j) as u8;
        }
        for bits in 0u16..=u16::MAX {
            raw[0..2].copy_from_slice(&bits.to_le_bytes());
            let exp: Result<Vec<i32>, _> = (0..32)
                .map(|i| ref_lane(bits, TABLE[if i < 16 { i } else { 31 - i }]))
                .collect();
            match exp {
                Ok(e) => {
                    let out = decode(&raw).unwrap();
                    assert_eq!((&out[..32], &out[32..]), (e.as_slice(), &[0; 96][..]));
                }
                Err(_) => {
                    assert!(decode(&raw).is_err());
                    if let Ok(v) = ref_lane(bits, 1) {
                        assert_eq!(decode(&blk(bits, 0x88)).unwrap()[..32], [v; 32]);
                    }
                }
            }
        }
    }
}

/// Immutable addressing layout for 16-band n-gram table lookups.
///
/// Bands `0..8` address 2-gram hashes (`[id, prev]`) and bands `8..16` address
/// 3-gram hashes (`[id, prev, prev_prev]`). Band offsets are contiguous from `0`
/// and the cumulative row count is bounded by `i32::MAX`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    vocab: u32,
    cutoff: u32,
    multipliers: [u64; 3],
    sizes: [u32; 16],
    offsets: [u32; 16],
}

impl Layout {
    /// Validates layout parameters and computes contiguous band offsets from `0`.
    ///
    /// Fails if `vocab == 0`, `cutoff >= vocab`, any multiplier or band size is
    /// `0`, or the cumulative band row count exceeds `i32::MAX`.
    pub fn new(
        vocab: u32,
        cutoff: u32,
        multipliers: [u64; 3],
        sizes: [u32; 16],
    ) -> Result<Self, &'static str> {
        if vocab == 0 {
            return Err("vocab must be nonzero");
        }
        if cutoff >= vocab {
            return Err("cutoff must be less than vocab");
        }
        for &m in &multipliers {
            if m == 0 {
                return Err("multiplier must be nonzero");
            }
        }
        let mut offsets = [0u32; 16];
        let mut total = 0u64;
        let mut i = 0;
        while i < 16 {
            let size = sizes[i];
            if size == 0 {
                return Err("band size must be nonzero");
            }
            offsets[i] = total as u32;
            total += size as u64;
            if total > i32::MAX as u64 {
                return Err("cumulative band rows exceed i32::MAX");
            }
            i += 1;
        }
        Ok(Self {
            vocab,
            cutoff,
            multipliers,
            sizes,
            offsets,
        })
    }

    /// Starts a fresh transactional [`History`] bound to this layout.
    pub fn start(&self) -> History<'_> {
        History {
            layout: self,
            pos: 0,
            prev: [None; 2],
        }
    }
}

/// Transactional token-history state for sequential 16-band Q20 row gathering.
///
/// Cloning captures a snapshot that can diverge independently. All failures in
/// [`History::gather`] leave `position()` and predecessor history untouched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct History<'a> {
    layout: &'a Layout,
    pos: usize,
    prev: [Option<u32>; 2],
}

impl History<'_> {
    /// Returns the number of successfully committed steps since start or reset.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Resets position and predecessor history to the initial empty state.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.prev = [None; 2];
    }

    /// Gathers and decodes 16 rows in band order into a contiguous Q20 buffer.
    ///
    /// A missing predecessor, a predecessor equal to the boundary token, and
    /// every token older than that boundary are represented by the boundary
    /// ID. Other predecessors retain their IDs. A boundary
    /// in the current position still sees its own predecessors.
    /// Position and history advance only after all 16 rows are addressed, fetched,
    /// and decoded without error.
    pub fn gather(
        &mut self,
        id: u32,
        mut fetch: impl FnMut(u32) -> Result<[u8; 72], &'static str>,
    ) -> Result<[i32; 2048], &'static str> {
        if id >= self.layout.vocab {
            return Err("token id out of vocab range");
        }
        let next_pos = self.pos.checked_add(1).ok_or("history position overflow")?;
        let c = self.layout.cutoff;
        let (p1, p2) = match self.prev[0] {
            Some(v) if v != c => (v, self.prev[1].unwrap_or(c)),
            _ => (c, c),
        };
        let a0 = (id as u64).wrapping_mul(self.layout.multipliers[0]);
        let a1 = (p1 as u64).wrapping_mul(self.layout.multipliers[1]);
        let a2 = (p2 as u64).wrapping_mul(self.layout.multipliers[2]);
        let h2 = a0 ^ a1;
        let h3 = h2 ^ a2;
        let mut rows = [0u32; 16];
        for band in 0..16 {
            let h = if band < 8 { h2 } else { h3 };
            let rel = h % (self.layout.sizes[band] as u64);
            let addr = (self.layout.offsets[band] as u64)
                .checked_add(rel)
                .ok_or("row address overflow")?;
            if addr > i32::MAX as u64 {
                return Err("row address exceeds i32::MAX");
            }
            rows[band] = u32::try_from(addr).map_err(|_| "row address overflow")?;
        }
        let mut out = [0i32; 2048];
        for (band, &row) in rows.iter().enumerate() {
            let raw = fetch(row)?;
            let decoded = decode(&raw)?;
            out[band * 128..(band + 1) * 128].copy_from_slice(&decoded);
        }
        self.pos = next_pos;
        self.prev = [Some(id), self.prev[0]];
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{History, Layout};

    const MULTS: [u64; 3] = [
        0x8000_0000_0000_0001,
        0x0000_0001_0000_0000,
        0x0000_0002_0000_0000,
    ];
    const SIZES: [u32; 16] = [3, 5, 7, 15, 17, 31, 63, 255, 3, 5, 7, 15, 17, 31, 63, 255];

    fn row_with_scale(scale: u16) -> [u8; 72] {
        let mut b = [0x88u8; 72];
        for block in b.chunks_exact_mut(18) {
            block[..2].copy_from_slice(&scale.to_le_bytes());
        }
        b
    }

    fn capture_addrs(h: &mut History<'_>, id: u32) -> [u32; 16] {
        let mut addrs = [0u32; 16];
        let mut n = 0;
        let _ = h
            .gather(id, |r| {
                addrs[n] = r;
                n += 1;
                Ok([0u8; 72])
            })
            .unwrap();
        assert_eq!(n, 16);
        addrs
    }

    #[test]
    fn validates_layout_and_token_bounds() {
        assert!(Layout::new(0, 0, MULTS, SIZES).is_err());
        assert!(Layout::new(10, 10, MULTS, SIZES).is_err());
        assert!(Layout::new(10, 0, [0, 1, 1], SIZES).is_err());
        let mut zero_band = SIZES;
        zero_band[15] = 0;
        assert!(Layout::new(10, 0, MULTS, zero_band).is_err());
        let mut over = [1u32; 16];
        over[0] = i32::MAX as u32;
        assert!(Layout::new(10, 0, MULTS, over).is_err());
        let mut max_ok = [1u32; 16];
        max_ok[0] = (i32::MAX as u32) - 15;
        assert!(Layout::new(10, 0, MULTS, max_ok).is_ok());
        let layout = Layout::new(100, 5, MULTS, SIZES).unwrap();
        let mut h = layout.start();
        assert!(h.gather(100, |_| Ok([0u8; 72])).is_err());
        assert_eq!(h.position(), 0);
    }

    #[test]
    fn known_wrapping_u64_vector_and_row_order() {
        let layout = Layout::new(100, 5, MULTS, SIZES).unwrap();
        let mut h = layout.start();
        let expected = [
            0, 7, 12, 24, 38, 55, 117, 285, 397, 403, 406, 415, 427, 460, 490, 691,
        ];
        let r0 = [0u8; 72];
        let r1 = row_with_scale(0x3c00);
        let r2 = row_with_scale(0x4000);
        let mut seen = [0u32; 16];
        let mut k = 0;
        let out = h
            .gather(11, |r| {
                seen[k] = r;
                let row = match k % 3 {
                    0 => r0,
                    1 => r1,
                    _ => r2,
                };
                k += 1;
                Ok(row)
            })
            .unwrap();
        assert_eq!(seen, expected);
        assert_eq!(h.position(), 1);
        for b in 0..16 {
            let val = match b % 3 {
                0 => 0,
                1 => 1 << 20,
                _ => 2 << 20,
            };
            assert_eq!(&out[b * 128..(b + 1) * 128], &[val; 128]);
        }
    }

    #[test]
    fn offline_gather_synthetic_addresses_exact_cutoff() {
        let synth = |t: [u32; 3]| -> [u32; 16] {
            let p = |id: u32, k: u64| ((id as u128) * (k as u128)) & (u64::MAX as u128);
            let h2 = p(t[0], MULTS[0]) ^ p(t[1], MULTS[1]);
            let h3 = h2 ^ p(t[2], MULTS[2]);
            let (mut out, mut off) = ([0u32; 16], 0u32);
            for b in 0..16 {
                let h = if b < 8 { h2 } else { h3 };
                out[b] = off + (h % (SIZES[b] as u128)) as u32;
                off += SIZES[b];
            }
            out
        };
        let layout = Layout::new(100, 5, MULTS, SIZES).unwrap();
        let mut h = layout.start();
        let mut pos = h.position();
        assert_eq!(pos, 0);
        let seq: &[(u32, [u32; 3])] = &[
            (0, [0, 5, 5]),
            (4, [4, 0, 5]),
            (6, [6, 4, 0]),
            (5, [5, 6, 4]), // token 5 current retains own predecessor history
            (9, [9, 5, 5]), // prev == 5 cuts all history at/older than prev
            (0, [0, 9, 5]),
            (4, [4, 0, 9]), // full history recovered past cutoff
        ];
        let mut cloned = None;
        for (i, &(id, triple)) in seq.iter().enumerate() {
            assert_eq!(capture_addrs(&mut h, id), synth(triple));
            pos += 1;
            assert_eq!(h.position(), pos);
            if i == 2 {
                cloned = Some(h.clone());
            }
        }
        let mut c = cloned.unwrap();
        assert_eq!(c.position(), 3);
        assert_eq!(capture_addrs(&mut c, 7), synth([7, 6, 4]));
        assert_eq!(capture_addrs(&mut c, 5), synth([5, 7, 6]));
        assert_eq!(capture_addrs(&mut c, 2), synth([2, 5, 5]));
        assert_eq!(c.position(), 6);
        h.reset();
        assert_eq!(h.position(), 0);
        assert_eq!(capture_addrs(&mut h, 6), synth([6, 5, 5]));
        assert_eq!(h.position(), 1);
    }

    #[test]
    fn transactional_failure_and_retry_at_last_band() {
        let layout = Layout::new(100, 5, MULTS, SIZES).unwrap();
        let mut h = layout.start();
        let _ = capture_addrs(&mut h, 17);
        let snap = h.clone();
        let mut calls = 0usize;
        let err = h.gather(23, |_| {
            calls += 1;
            if calls == 16 {
                Err("late fetch failed")
            } else {
                Ok([0u8; 72])
            }
        });
        assert_eq!(err, Err("late fetch failed"));
        assert_eq!(h, snap);
        let mut dcalls = 0usize;
        let bad = h.gather(23, |_| {
            dcalls += 1;
            Ok(if dcalls == 16 {
                [0xffu8; 72]
            } else {
                [0u8; 72]
            })
        });
        assert!(bad.is_err());
        assert_eq!(h, snap);
        let mut ovf = h.clone();
        ovf.pos = usize::MAX;
        assert!(ovf.gather(23, |_| Ok([0u8; 72])).is_err());
        assert_eq!(ovf.position(), usize::MAX);
        assert_eq!(
            capture_addrs(&mut h, 23),
            capture_addrs(&mut snap.clone(), 23)
        );
        assert_eq!(h.position(), 2);
    }
}
