//! Exact byte alignment for a single ordinary span beginning at sequence start.
//!
//! Both inputs must describe the same uninterrupted role. The caller must
//! exclude BOS, control tokens, role changes and reset crossings. Decoded
//! bytes alone cannot certify token provenance or a shared role.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Site {
    /// Native block in execution order: lower 0–2, upper 3–6, post 7–9.
    pub block: usize,
    /// Zero-based donor ordinary piece index.
    pub donor: usize,
    /// Native token index with BOS at zero. For an upper block this is the
    /// final input token of the chunk. Its upper storage index is native / 8.
    pub native: usize,
    /// First native token that can receive this block's output. A final upper
    /// note can have no recipient yet, with visible_at beyond the prefix.
    pub visible_at: usize,
}

/// Return shared piece endings in byte order, then block order within each
/// ending. Pieces may split a UTF-8 sequence. Only exact byte matches count.
/// The native context has room for BOS and at most 511 ordinary pieces.
pub fn align(native: &[&[u8]], donor: &[&[u8]]) -> Result<Vec<Site>, &'static str> {
    if native.is_empty() || donor.is_empty() || native.len() >= 512 {
        return Err("invalid transfer span length");
    }
    if native.iter().chain(donor).any(|piece| piece.is_empty()) {
        return Err("empty transfer piece");
    }

    let mut sites = Vec::new();
    let mut i = 0;
    let mut j = 0;
    let mut a = native[0];
    let mut b = donor[0];
    loop {
        let count = a.len().min(b.len());
        if a[..count] != b[..count] {
            return Err("different transfer bytes");
        }
        a = &a[count..];
        b = &b[count..];
        if a.is_empty() && b.is_empty() {
            let n = i + 1;
            for block in 0..10 {
                let upper = (3..7).contains(&block);
                if upper && n % 8 != 7 {
                    continue;
                }
                sites.push(Site {
                    block,
                    donor: j,
                    native: n,
                    visible_at: if upper { n + 1 } else { n },
                });
            }
        }
        if a.is_empty() {
            i += 1;
        }
        if b.is_empty() {
            j += 1;
        }
        if i == native.len() || j == donor.len() {
            return if i == native.len() && j == donor.len() {
                Ok(sites)
            } else {
                Err("different transfer byte lengths")
            };
        }
        if a.is_empty() {
            a = native[i];
        }
        if b.is_empty() {
            b = donor[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_utf8_and_match_only_exact_endings() {
        let sites = align(&[b"\xe2", b"\x82\xac", b"!"], &[b"\xe2\x82", b"\xac!"]).unwrap();
        assert_eq!(sites.len(), 6);
        for (site, block) in sites.iter().zip([0, 1, 2, 7, 8, 9]) {
            assert_eq!(
                *site,
                Site {
                    block,
                    donor: 1,
                    native: 3,
                    visible_at: 3
                }
            );
        }
    }

    #[test]
    fn reject_changed_or_unmatched_terminal_bytes() {
        assert!(align(&[b"ab", b"cd"], &[b"a", b"bce"]).is_err());
        assert!(align(&[b"abc"], &[b"ab"]).is_err());
        assert!(align(&[b"ab"], &[b"abc"]).is_err());
        assert!(align(&[b"ab"], &[b"ab", b"c"]).is_err());
    }

    #[test]
    fn upper_receipt_starts_at_next_chunk() {
        let native = [b"x".as_slice(); 8];
        let sites = align(&native, &[b"xxxxxxx", b"x"]).unwrap();
        assert_eq!(sites.len(), 16);
        for (i, site) in sites[3..7].iter().enumerate() {
            assert_eq!(
                *site,
                Site {
                    block: i + 3,
                    donor: 0,
                    native: 7,
                    visible_at: 8
                }
            );
        }
        assert_eq!(sites[7].visible_at, 7);
        assert_eq!(sites[10].native, 8);
        assert_eq!(align(&native[..7], &[b"xxxxxxx"]).unwrap(), sites[..10]);
        // A shared endpoint at eight cannot substitute for the missing seven.
        assert_eq!(align(&native, &[b"xxxxxxxx"]).unwrap().len(), 6);
    }

    #[test]
    fn reject_empty_inputs_and_enforce_native_limit() {
        assert!(align(&[], &[b"x"]).is_err());
        assert!(align(&[b"x"], &[]).is_err());
        assert!(align(&[b"x", b""], &[b"x"]).is_err());
        assert!(align(&[b"x"], &[b"", b"x"]).is_err());
        let native = [b"x".as_slice(); 512];
        assert!(align(&native, &native).is_err());
        let sites = align(&native[..511], &native[..511]).unwrap();
        assert_eq!(sites.last().unwrap().native, 511);
        assert_eq!(sites[sites.len() - 4].visible_at, 512);
    }
}
