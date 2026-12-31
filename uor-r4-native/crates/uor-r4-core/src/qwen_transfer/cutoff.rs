//! Offline transfer targets for one integer readout at two candidate widths.
//!
//! At a fixed state with shared rows, an unchanged partition and no recall
//! bonus, the two leading cells are a subset of the leading eight. A token
//! wins both selections iff its home enters the first two and the token beats
//! every rival in the first eight. Once admitted, those eight are precisely
//! its home and the seven best other cells. Scoring that conditional set also
//! supplies a ranking signal when the home missed. It does not change the
//! observed winner. Recompute both rivals when weights or history change.

use crate::{
    model::dot_bitplane_int4_row,
    p3_csr_distill::{CsrReadoutParams, CSR_NUM_CELLS as CELLS},
    TernaryBitPlaneMatrix,
};

#[cfg(test)]
mod tests;

/// Positive debt is the integer shortfall including the smaller-ID tie rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Face {
    pub wanted: u32,
    pub rival: u32,
    pub debt: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Targets {
    /// Cell IDs at the two-cell boundary.
    pub admission: Face,
    /// Token IDs after conditional entry into the wider set.
    pub ranking: Face,
    /// Actual candidate counts at widths two and eight before conditional entry.
    /// These count rows, not cache misses or non-cache bytes.
    pub selected_rows: [usize; 2],
}

pub struct Readout<'a> {
    csr: &'a CsrReadoutParams,
    vocab: &'a TernaryBitPlaneMatrix,
    bias: &'a [i16],
    home: Vec<u8>,
}

impl<'a> Readout<'a> {
    /// Validate the partition and packed matrices once per immutable readout.
    pub fn bind(
        csr: &'a CsrReadoutParams,
        vocab: &'a TernaryBitPlaneMatrix,
        bias: &'a [i16],
    ) -> Result<Self, &'static str> {
        if !(1..=32768).contains(&vocab.rows) || bias.len() != vocab.rows {
            return Err("invalid vocabulary rows or bias");
        }
        if !(64..=2048).contains(&vocab.cols) || vocab.cols % 64 != 0 {
            return Err("unsupported vocabulary width");
        }
        let words = vocab.rows * (vocab.cols / 64);
        if vocab.words_per_row != vocab.cols / 64
            || vocab.row_scale_q15.len() != vocab.rows
            || vocab.pos_bits.len() != words
            || vocab.neg_bits.len() != words
            || vocab
                .pos_bits
                .iter()
                .zip(&vocab.neg_bits)
                .any(|(p, n)| p & n != 0)
        {
            return Err("invalid vocabulary planes");
        }
        if csr.top_k_cells != 8 {
            return Err("expected eight-cell source");
        }
        csr.validate(vocab.rows, vocab.cols)
            .map_err(|_| "invalid CSR partition or centroids")?;
        let mut home = vec![0; vocab.rows];
        for (cell, bounds) in csr.cell_offsets.windows(2).enumerate() {
            for &token in &csr.cell_tokens[bounds[0] as usize..bounds[1] as usize] {
                home[token as usize] = cell as u8;
            }
        }
        Ok(Self {
            csr,
            vocab,
            bias,
            home,
        })
    }

    /// Copy the selector without rebuilding its learned cells or moving tokens.
    pub fn canonical(&self) -> CsrReadoutParams {
        let mut params = self.csr.clone();
        params.top_k_cells = 2;
        params
    }

    /// Reject empty selections where the native decoder would scan all rows.
    /// A conditional comparison needs at least one distinct word rival.
    pub fn targets(&self, pos: &[u64], neg: &[u64], target: u32) -> Result<Targets, &'static str> {
        let home = *self
            .home
            .get(target as usize)
            .ok_or("target out of range")? as usize;
        let words = self.vocab.words_per_row;
        if pos.len() != 3 * words || neg.len() != pos.len() {
            return Err("invalid activation length");
        }
        for i in 0..words {
            let mask = |p: &[u64]| p[i] | p[i + words] | p[i + 2 * words];
            if mask(pos) & mask(neg) != 0 {
                return Err("conflicting activation signs");
            }
        }
        let csr = self.csr;
        let mut cells = std::array::from_fn::<_, CELLS, _>(|id| {
            (
                id,
                score_row(&csr.centroids, id, pos, neg, csr.cell_bias_q8[id]),
            )
        });
        let home_score = cells[home].1;
        cells.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let members = |id: usize| {
            &csr.cell_tokens[csr.cell_offsets[id] as usize..csr.cell_offsets[id + 1] as usize]
        };
        let selected_rows =
            [2, 8].map(|k| cells[..k].iter().map(|&(id, _)| members(id).len()).sum());
        if selected_rows[0] == 0 {
            return Err("dense vocabulary fallback");
        }

        let others = cells.iter().copied().filter(|&(id, _)| id != home);
        let (cutoff, score) = others.clone().nth(1).unwrap();
        let admission = make_face(home as u32, home_score, cutoff as u32, score);
        let candidates = std::iter::once(home).chain(others.take(7).map(|(id, _)| id));
        let token_score =
            |id: u32| score_row(self.vocab, id as usize, pos, neg, self.bias[id as usize]);
        let (rival_score, std::cmp::Reverse(rival)) = candidates
            .flat_map(members)
            .copied()
            .filter(|&id| id != target)
            .map(|id| (token_score(id), std::cmp::Reverse(id)))
            .max()
            .ok_or("no distinct conditional rival")?;
        let ranking = make_face(target, token_score(target), rival, rival_score);
        Ok(Targets {
            admission,
            ranking,
            selected_rows,
        })
    }
}

fn score_row(
    matrix: &TernaryBitPlaneMatrix,
    row: usize,
    pos: &[u64],
    neg: &[u64],
    bias: i16,
) -> i32 {
    let dot = dot_bitplane_int4_row(matrix, row, pos, neg) as i64;
    let scale = matrix.row_scale_q15[row] as i64;
    ((dot * scale) >> 8) as i32 + i32::from(bias)
}

fn make_face(wanted: u32, wanted_score: i32, rival: u32, rival_score: i32) -> Face {
    Face {
        wanted,
        rival,
        debt: i64::from(rival_score) - i64::from(wanted_score) + i64::from(rival < wanted),
    }
}
