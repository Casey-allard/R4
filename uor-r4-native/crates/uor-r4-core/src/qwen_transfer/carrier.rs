//! Integer composition for offline transfer. Each attention or FFN sublayer
//! reads all four streams before updating any of them. Its own mixer supplies
//! four sigmoid coefficients. The donor doubles each during injection.
use super::{CHANNELS, STREAMS, WORDS};

/// Add a Q20 response to the four Q20 residual streams at one site.
/// For FFNs the response includes both the routed and scalar-gated shared
/// contributions. Coefficients are undoubled Q24 sigmoid values. Returns a
/// fresh carrier, leaving the input intact on rejection or overflow.
pub fn scatter_q20(
    streams: &[i32],
    response: &[i32],
    coefficients: &[i32; STREAMS],
) -> Result<Vec<i32>, &'static str> {
    if streams.len() != WORDS || response.len() != CHANNELS {
        return Err("invalid carrier shape");
    }
    if coefficients.iter().any(|&p| !(0..=1 << 24).contains(&p)) {
        return Err("invalid Q24 injection");
    }
    let mut result = Vec::with_capacity(WORDS);
    for (stream, &p) in streams.chunks_exact(CHANNELS).zip(coefficients) {
        for (&base, &value) in stream.iter().zip(response) {
            // Round to nearest with exact half steps toward positive infinity.
            let delta = (i64::from(value) * i64::from(p) + (1 << 22)) >> 23;
            result
                .push(i32::try_from(i64::from(base) + delta).map_err(|_| "Q20 carrier overflow")?);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_scatter_once_per_read() {
        let carrier: Vec<_> = (0..WORDS as i32).collect();
        let mut v = vec![0; CHANNELS];
        v[..3].copy_from_slice(&[7, -7, -4]);
        let p = [0, 1 << 22, 1 << 23, 1 << 24];
        let x = scatter_q20(&carrier, &v, &p).unwrap();
        for (s, expected) in [[0, 0, 0], [4, -3, -2], [7, -7, -4], [14, -14, -8]]
            .into_iter()
            .enumerate()
        {
            for j in 0..CHANNELS {
                let i = s * CHANNELS + j;
                assert_eq!(x[i] - carrier[i], expected.get(j).copied().unwrap_or(0));
            }
        }
        assert!(scatter_q20(&carrier, &v, &[-1; 4]).is_err());
        assert!(scatter_q20(&carrier, &v, &[1 << 25; 4]).is_err());
        assert!(scatter_q20(&carrier[..CHANNELS], &v, &p).is_err());
        assert!(scatter_q20(&carrier, &v[1..], &p).is_err());
        assert!(scatter_q20(&[i32::MAX; WORDS], &v, &p).is_err());
    }
}
