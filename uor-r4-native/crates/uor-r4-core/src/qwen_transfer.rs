//! Offline alignment of Qwen group outputs to the native 3/4/3 causal clock.
//!
//! Run the donor with its own recurrent state, token-dependent inputs, attention,
//! experts and residual paths. Supply each post-scatter tensor in order, before
//! the final mixer. Keep every token, including at the last layer. This module
//! does not add an inference dependency or equate the two models' coordinates.
//!
//! One capture covers one reset and one ordinary span. The caller must verify
//! tokenizer provenance, control tokens and roles before introducing a span.
//! A completed capture supplies candidate training correspondences. It cannot
//! establish that the native model has room to represent these transitions.

mod basis;
pub mod carrier;
pub mod consumer;
pub mod coupled;
pub mod cutoff;
pub mod feedback;
pub mod geometric;
mod grid;
pub mod history;
pub mod hopf;
pub mod incoming;
pub mod mixer;
pub mod paired;
pub mod per_layer;
pub mod phase;
pub mod physical;
pub mod placement;
pub mod recurrence;
mod reach;
pub mod replace;
pub mod routed;
pub mod shared;
pub use basis::to_bundle;
pub use reach::{reachable, Reachable};
pub use grid::{align, Site};

pub const CHANNELS: usize = 2048;
pub const STREAMS: usize = 4;
const WORDS: usize = CHANNELS * STREAMS;
const EXITS: [&[u8]; 10] = [
    b"l_last-3",
    b"l_last-7",
    b"l_last-11",
    b"l_last-15",
    b"l_last-19",
    b"l_last-23",
    b"l_last-27",
    b"l_last-31",
    b"l_last-35",
    b"l_last-39",
];

/// Exact node names only. A graph view can have an identical shape and a
/// decorated name inherited from its parent.
pub fn group(name: &[u8]) -> Option<usize> {
    EXITS.iter().position(|&k| k == name)
}

/// Collect one sequence from the donor graph. A malformed exit consumes the
/// pending capture, so partial data cannot be finalized after a failed step.
pub struct Capture {
    pieces: usize,
    sites: Vec<Site>,
    layers: Vec<Vec<f32>>,
}

impl Capture {
    /// Excludes the native leading BOS. The donor has no leading control token.
    pub fn new(native: &[&[u8]], donor: &[&[u8]]) -> Result<Self, &'static str> {
        let sites = align(native, donor)?;
        Ok(Self {
            pieces: donor.len(),
            sites,
            layers: Vec::with_capacity(EXITS.len()),
        })
    }

    /// Supply a contiguous FP32 tensor in ggml dimension order, fastest axis
    /// first. The graph adapter is responsible for synchronizing device reads.
    pub fn push(
        mut self,
        name: &[u8],
        shape: [usize; 4],
        values: Vec<f32>,
    ) -> Result<Self, &'static str> {
        if group(name) != Some(self.layers.len()) {
            return Err("unexpected donor exit");
        }
        if shape != [CHANNELS, STREAMS, self.pieces, 1]
            || self.pieces.checked_mul(WORDS) != Some(values.len())
        {
            return Err("incompatible or cropped donor tensor");
        }
        if !values.iter().all(|x| x.is_finite()) {
            return Err("nonfinite donor state");
        }
        self.layers.push(values);
        Ok(self)
    }

    /// Expose the mapped states only when all ten ordered exits were received.
    pub fn finish(self) -> Result<Trajectory, &'static str> {
        if self.layers.len() != EXITS.len() {
            return Err("incomplete donor trajectory");
        }
        Ok(Trajectory {
            sites: self.sites,
            layers: self.layers,
        })
    }
}

/// Each entry preserves all four streams, including their signs and amplitudes.
/// No averaging, normalization, or implicit projection to the student occurs.
pub struct Trajectory {
    sites: Vec<Site>,
    layers: Vec<Vec<f32>>,
}

impl Trajectory {
    /// Iterate in native time order. For delayed sites, use the completed
    /// chunk's source position and respect the first visible position on read.
    pub fn states(&self) -> impl ExactSizeIterator<Item = (Site, [&[f32]; STREAMS])> + '_ {
        self.sites.iter().map(|&site| {
            let base = WORDS * site.donor;
            let row = &self.layers[site.block][base..base + WORDS];
            (
                site,
                std::array::from_fn(|s| &row[s * CHANNELS..(s + 1) * CHANNELS]),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_post_scatter_names_only() {
        for i in 0..41 {
            let name = format!("l_last-{i}");
            assert_eq!(group(name.as_bytes()), (i % 4 == 3).then_some(i / 4));
            for suffix in [" (view)", " (reshaped)", " (copy)", " ", "#1"] {
                assert_eq!(group(format!("{name}{suffix}").as_bytes()), None);
            }
        }
        assert_eq!(group(b"l_last-03"), None);
        assert_eq!(group(b"l_last-\xff"), None);
    }

    #[test]
    fn fail_closed_on_graph_changes() {
        let new = || Capture::new(&[b"x"], &[b"x"]).unwrap();
        let dims = [CHANNELS, STREAMS, 1, 1];
        let row = || vec![0.; WORDS];
        assert!(new().push(EXITS[1], dims, row()).is_err());
        assert!(new()
            .push(EXITS[0], [STREAMS, CHANNELS, 1, 1], row())
            .is_err());
        assert!(new().push(EXITS[0], dims, vec![]).is_err());
        let mut bad = row();
        bad[WORDS - 1] = f32::NAN;
        assert!(new().push(EXITS[0], dims, bad).is_err());
        let once = || new().push(EXITS[0], dims, row()).unwrap();
        assert!(once().finish().is_err());
        assert!(once().push(EXITS[0], dims, row()).is_err());
    }

    #[test]
    fn all_four_streams_follow_the_exact_donor_position() {
        let mut cap = Capture::new(&[b"ab", b"c"], &[b"a", b"b", b"c"]).unwrap();
        for (i, name) in EXITS.into_iter().enumerate() {
            let values = (0..3 * WORDS)
                .map(|j| -((i * 3 * WORDS + j) as f32))
                .collect();
            cap = cap.push(name, [CHANNELS, STREAMS, 3, 1], values).unwrap();
        }
        let t = cap.finish().unwrap();
        assert_eq!(t.states().len(), 12);
        for (site, streams) in t.states() {
            assert_eq!(site.donor, site.native);
            for (s, stream) in streams.into_iter().enumerate() {
                let off = (site.block * 3 + site.donor) * WORDS + s * CHANNELS;
                assert_eq!(stream[0], -(off as f32));
                assert_eq!(stream[CHANNELS - 1], -((off + CHANNELS - 1) as f32));
            }
        }
    }
}
