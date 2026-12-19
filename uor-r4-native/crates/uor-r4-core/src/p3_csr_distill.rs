//! Phase 3 / P3-B: Pure-Integer Two-Stage `256`-Cell `E8/2I` CSR Readout &
//! `UORD v1` Sparse Top-`K` Teacher Distillation Core.
//!
//! - `CsrReadoutParams`: exact `Z/256Z` bit-plane `256`-centroid Stage-1 router + CSR cell
//!   permutation table (`V10_FLAG_CSR_READOUT = 1 << 3`), zero floats / zero softmax at serving.
//! - `UordPacket` / `encode_uord_packet` / `decode_uord_packet` / `manifest.uord.json`:
//!   byte-exact with `scripts/lane2/distill_and_rlvr.py` (`UORD_MAGIC = 0x554F5244`, v1).
//! - `distill_sparse_topk_kl_grad`: blended student CE + temperature-scaled sparse top-`K` KL
//!   gradient verified against central finite differences.

use crate::model::{dot_bitplane_int4_row, read_bitplane, write_bitplane};
use crate::v10::{sha256, sha256_hex};
use crate::{isqrt_u64, TernaryBitPlaneMatrix};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const CSR_NUM_CELLS: usize = 256;
pub const CSR_READOUT_VERSION: u32 = 1;
pub const CSR_MIN_TOPK: usize = 1;
pub const CSR_MAX_TOPK: usize = 16;

pub const UORD_MAGIC: u32 = 0x554F_5244; // 'UORD'
pub const UORD_VERSION: u32 = 1;
pub const UORD_HEADER_BYTES: usize = 24;

// ---------------------------------------------------------------------------------------------
// Two-Stage 256-Cell E8/2I CSR Readout (Pure Integer Serving)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsrReadoutParams {
    pub version: u32,
    pub num_cells: u32,
    pub top_k_cells: u32,
    pub ro_dim: u32,
    pub centroids: TernaryBitPlaneMatrix,
    pub cell_bias_q8: Vec<i16>,
    pub cell_offsets: Vec<u32>,
    pub cell_tokens: Vec<u32>,
}

/// Exact byte length of a serialized `CsrReadoutParams` trailer given `(vocab_size, ro_dim)`.
pub const fn csr_trailer_bytes(vocab_size: usize, ro_dim: usize) -> usize {
    let wpr = ro_dim.div_ceil(64);
    let bitplane_bytes = 2 * CSR_NUM_CELLS * wpr * 8 + CSR_NUM_CELLS * 2;
    16 + bitplane_bytes + CSR_NUM_CELLS * 2 + (CSR_NUM_CELLS + 1) * 4 + vocab_size * 4
}

impl CsrReadoutParams {
    pub fn trailer_bytes(&self) -> usize {
        csr_trailer_bytes(self.cell_tokens.len(), self.ro_dim as usize)
    }

    pub fn validate(&self, vocab_size: usize, ro_dim: usize) -> Result<(), String> {
        if self.version != CSR_READOUT_VERSION {
            return Err(format!(
                "csr_readout unsupported version {} (expected {CSR_READOUT_VERSION})",
                self.version
            ));
        }
        if self.num_cells as usize != CSR_NUM_CELLS {
            return Err(format!(
                "csr_readout num_cells={} != {CSR_NUM_CELLS}",
                self.num_cells
            ));
        }
        let topk = self.top_k_cells as usize;
        if !(CSR_MIN_TOPK..=CSR_MAX_TOPK).contains(&topk) {
            return Err(format!(
                "csr_readout top_k_cells={topk} out of [{CSR_MIN_TOPK}..={CSR_MAX_TOPK}]"
            ));
        }
        if ro_dim == 0 || ro_dim % 64 != 0 {
            return Err(format!(
                "csr_readout ro_dim={ro_dim} must be a positive multiple of 64"
            ));
        }
        if self.ro_dim as usize != ro_dim {
            return Err(format!(
                "csr_readout ro_dim={} != expected {ro_dim}",
                self.ro_dim
            ));
        }
        let wpr = ro_dim / 64;
        let expected_words = CSR_NUM_CELLS * wpr;
        if self.centroids.rows != CSR_NUM_CELLS
            || self.centroids.cols != ro_dim
            || self.centroids.words_per_row != wpr
            || self.centroids.pos_bits.len() != expected_words
            || self.centroids.neg_bits.len() != expected_words
            || self.centroids.row_scale_q15.len() != CSR_NUM_CELLS
        {
            return Err(format!(
                "csr_readout centroids shape mismatch: {}x{} (wpr={}) vs {CSR_NUM_CELLS}x{ro_dim}",
                self.centroids.rows, self.centroids.cols, self.centroids.words_per_row
            ));
        }
        for i in 0..expected_words {
            if (self.centroids.pos_bits[i] & self.centroids.neg_bits[i]) != 0 {
                return Err(format!(
                    "csr_readout centroids word {i} has overlapping pos/neg bitplane bits"
                ));
            }
        }
        if self.cell_bias_q8.len() != CSR_NUM_CELLS {
            return Err(format!(
                "csr_readout cell_bias_q8 len {} != {CSR_NUM_CELLS}",
                self.cell_bias_q8.len()
            ));
        }
        if self.cell_offsets.len() != CSR_NUM_CELLS + 1 {
            return Err(format!(
                "csr_readout cell_offsets len {} != {}",
                self.cell_offsets.len(),
                CSR_NUM_CELLS + 1
            ));
        }
        if self.cell_offsets[0] != 0 {
            return Err(format!(
                "csr_readout cell_offsets[0]={} != 0",
                self.cell_offsets[0]
            ));
        }
        for c in 0..CSR_NUM_CELLS {
            if self.cell_offsets[c] > self.cell_offsets[c + 1] {
                return Err(format!(
                    "csr_readout cell_offsets not non-decreasing at {c}: {} > {}",
                    self.cell_offsets[c],
                    self.cell_offsets[c + 1]
                ));
            }
        }
        if self.cell_offsets[CSR_NUM_CELLS] as usize != vocab_size {
            return Err(format!(
                "csr_readout cell_offsets[{CSR_NUM_CELLS}]={} != vocab_size {vocab_size}",
                self.cell_offsets[CSR_NUM_CELLS]
            ));
        }
        if self.cell_tokens.len() != vocab_size {
            return Err(format!(
                "csr_readout cell_tokens len {} != vocab_size {vocab_size}",
                self.cell_tokens.len()
            ));
        }
        let mut seen = vec![false; vocab_size];
        for (pos, &tok_u32) in self.cell_tokens.iter().enumerate() {
            let tok = tok_u32 as usize;
            if tok >= vocab_size {
                return Err(format!(
                    "csr_readout cell_tokens[{pos}]={tok} >= vocab_size {vocab_size}"
                ));
            }
            if seen[tok] {
                return Err(format!(
                    "csr_readout duplicate token {tok} at cell_tokens[{pos}]"
                ));
            }
            seen[tok] = true;
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.trailer_bytes());
        for &v in &[self.version, self.num_cells, self.top_k_cells, self.ro_dim] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        write_bitplane(&mut out, &self.centroids);
        for &b in &self.cell_bias_q8 {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for &o in &self.cell_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        for &t in &self.cell_tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8], vocab_size: usize, ro_dim: usize) -> Result<Self, String> {
        let need = csr_trailer_bytes(vocab_size, ro_dim);
        if bytes.len() != need {
            return Err(format!(
                "csr_readout trailer length mismatch: got {}, expected {need}",
                bytes.len()
            ));
        }
        let r_u32 = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let version = r_u32(0);
        let num_cells = r_u32(4);
        let top_k_cells = r_u32(8);
        let ro_dim_hdr = r_u32(12);
        if version != CSR_READOUT_VERSION {
            return Err(format!("csr_readout unsupported version {version}"));
        }
        if num_cells as usize != CSR_NUM_CELLS {
            return Err(format!(
                "csr_readout num_cells={num_cells} != {CSR_NUM_CELLS}"
            ));
        }
        if !(CSR_MIN_TOPK..=CSR_MAX_TOPK).contains(&(top_k_cells as usize)) {
            return Err(format!(
                "csr_readout top_k_cells={top_k_cells} out of [{CSR_MIN_TOPK}..={CSR_MAX_TOPK}]"
            ));
        }
        if ro_dim == 0 || ro_dim % 64 != 0 || ro_dim_hdr as usize != ro_dim {
            return Err(format!(
                "csr_readout ro_dim={ro_dim_hdr} mismatch (expected positive multiple of 64 == {ro_dim})"
            ));
        }
        let mut pos = 16usize;
        let centroids = read_bitplane(bytes, &mut pos, CSR_NUM_CELLS, ro_dim)?;
        let mut cell_bias_q8 = Vec::with_capacity(CSR_NUM_CELLS);
        for _ in 0..CSR_NUM_CELLS {
            cell_bias_q8.push(i16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
            pos += 2;
        }
        let mut cell_offsets = Vec::with_capacity(CSR_NUM_CELLS + 1);
        for _ in 0..=CSR_NUM_CELLS {
            cell_offsets.push(u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let mut cell_tokens = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            cell_tokens.push(u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        debug_assert_eq!(pos, need);
        let out = Self {
            version,
            num_cells,
            top_k_cells,
            ro_dim: ro_dim_hdr,
            centroids,
            cell_bias_q8,
            cell_offsets,
            cell_tokens,
        };
        out.validate(vocab_size, ro_dim)?;
        Ok(out)
    }
}

/// Pure-integer two-stage `256`-cell CSR readout argmax (zero floats, zero softmax).
#[inline]
pub fn csr_argmax_vocab_rows_int4(
    csr: &CsrReadoutParams,
    vocab_rows: &TernaryBitPlaneMatrix,
    vocab_bias_q8: &[i16],
    ro_pos: &[u64],
    ro_neg: &[u64],
) -> (u32, i32) {
    csr_argmax_vocab_rows_int4_with_recall(csr, vocab_rows, vocab_bias_q8, ro_pos, ro_neg, None)
}

/// Two-stage `256`-cell CSR readout argmax with optional Clifford recalled-token +2048 boost.
#[inline]
pub fn csr_argmax_vocab_rows_int4_with_recall(
    csr: &CsrReadoutParams,
    vocab_rows: &TernaryBitPlaneMatrix,
    vocab_bias_q8: &[i16],
    ro_pos: &[u64],
    ro_neg: &[u64],
    recalled_next: Option<u32>,
) -> (u32, i32) {
    let vocab = vocab_rows.rows;
    let mut cell_scores = [(0usize, i32::MIN); CSR_NUM_CELLS];
    for c in 0..CSR_NUM_CELLS {
        let raw = dot_bitplane_int4_row(&csr.centroids, c, ro_pos, ro_neg);
        let sc = (((raw as i64) * (csr.centroids.row_scale_q15[c] as i64)) >> 8) as i32
            + (csr.cell_bias_q8[c] as i32);
        cell_scores[c] = (c, sc);
    }
    let k = (csr.top_k_cells as usize).clamp(CSR_MIN_TOPK, CSR_NUM_CELLS);
    cell_scores.select_nth_unstable_by(k - 1, |a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut best_tok = 0u32;
    let mut best_logit = i32::MIN;
    let mut found = false;
    for &(c, _) in &cell_scores[..k] {
        let start = csr.cell_offsets[c] as usize;
        let end = csr.cell_offsets[c + 1] as usize;
        for &tok in &csr.cell_tokens[start..end] {
            let row = tok as usize;
            let raw = dot_bitplane_int4_row(vocab_rows, row, ro_pos, ro_neg);
            let logit = (((raw as i64) * (vocab_rows.row_scale_q15[row] as i64)) >> 8) as i32
                + (vocab_bias_q8[row] as i32);
            if !found || logit > best_logit || (logit == best_logit && tok < best_tok) {
                best_logit = logit;
                best_tok = tok;
                found = true;
            }
        }
    }

    if !found && vocab > 0 {
        for row in 0..vocab {
            let raw = dot_bitplane_int4_row(vocab_rows, row, ro_pos, ro_neg);
            let logit = (((raw as i64) * (vocab_rows.row_scale_q15[row] as i64)) >> 8) as i32
                + (vocab_bias_q8[row] as i32);
            let tok = row as u32;
            if !found || logit > best_logit || (logit == best_logit && tok < best_tok) {
                best_logit = logit;
                best_tok = tok;
                found = true;
            }
        }
    }

    if let Some(rt_u32) = recalled_next {
        let rt = rt_u32 as usize;
        if rt < vocab {
            let raw = dot_bitplane_int4_row(vocab_rows, rt, ro_pos, ro_neg);
            let base_logit = (((raw as i64) * (vocab_rows.row_scale_q15[rt] as i64)) >> 8) as i32
                + (vocab_bias_q8[rt] as i32);
            let boosted = base_logit.saturating_add(2048);
            if rt_u32 == best_tok || boosted > best_logit || (boosted == best_logit && rt_u32 < best_tok) {
                best_tok = rt_u32;
                best_logit = boosted;
            }
        }
    }

    (best_tok, best_logit)
}

#[inline]
fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic pure-integer ternary k-means clustering over `vocab_rows` into `256` CSR cells.
pub fn build_csr_readout_from_vocab(
    vocab_rows: &TernaryBitPlaneMatrix,
    vocab_bias_q8: &[i16],
    top_k_cells: usize,
    seed: u64,
) -> Result<CsrReadoutParams, String> {
    let vocab = vocab_rows.rows;
    let ro_dim = vocab_rows.cols;
    if vocab == 0 {
        return Err("build_csr_readout_from_vocab requires vocab_size > 0".to_string());
    }
    if ro_dim == 0 || ro_dim % 64 != 0 {
        return Err(format!(
            "build_csr_readout_from_vocab requires ro_dim % 64 == 0, got {ro_dim}"
        ));
    }
    if vocab_bias_q8.len() != vocab {
        return Err(format!(
            "build_csr_readout_from_vocab vocab_bias_q8 len {} != vocab {vocab}",
            vocab_bias_q8.len()
        ));
    }
    if !(CSR_MIN_TOPK..=CSR_MAX_TOPK).contains(&top_k_cells) {
        return Err(format!(
            "build_csr_readout_from_vocab top_k_cells={top_k_cells} out of [{CSR_MIN_TOPK}..={CSR_MAX_TOPK}]"
        ));
    }

    let wpr = ro_dim / 64;
    let mut c_pos = vec![0u64; CSR_NUM_CELLS * wpr];
    let mut c_neg = vec![0u64; CSR_NUM_CELLS * wpr];
    let mut c_inv_norm = vec![1i64; CSR_NUM_CELLS];
    let mut c_active = vec![false; CSR_NUM_CELLS];

    // Scale-weighted deterministic pure-integer k-means++ initialization.
    let mut v_nnz = vec![1u64; vocab];
    let mut v_wt = vec![1u64; vocab];
    for v in 0..vocab {
        let src = v * wpr;
        let mut nnz = 0u64;
        for w in 0..wpr {
            nnz += (vocab_rows.pos_bits[src + w] | vocab_rows.neg_bits[src + w]).count_ones() as u64;
        }
        v_nnz[v] = nnz.max(1);
        v_wt[v] = (vocab_rows.row_scale_q15[v] as i64).unsigned_abs().max(1);
    }

    if vocab < CSR_NUM_CELLS {
        for c in 0..vocab {
            let src = c * wpr;
            let dst = c * wpr;
            c_pos[dst..dst + wpr].copy_from_slice(&vocab_rows.pos_bits[src..src + wpr]);
            c_neg[dst..dst + wpr].copy_from_slice(&vocab_rows.neg_bits[src..src + wpr]);
            c_inv_norm[c] = (isqrt_u64(v_nnz[c] << 12) as i64).max(1);
            c_active[c] = true;
        }
    } else {
        let mut c_nnz = vec![1u64; CSR_NUM_CELLS];
        let mut best_w_dist = vec![u64::MAX; vocab];
        let mut chosen = vec![false; vocab];
        let mut r0 = (splitmix64_mix(seed) as usize) % vocab;
        for c in 0..CSR_NUM_CELLS {
            let r = if c == 0 {
                r0
            } else {
                // Update minimum weighted squared cosine-proxy distance against centroid c - 1.
                let prev = c - 1;
                let p_off = prev * wpr;
                let p_nnz = c_nnz[prev];
                let mut total_w: u128 = 0;
                for v in 0..vocab {
                    if chosen[v] {
                        best_w_dist[v] = 0;
                        continue;
                    }
                    let v_off = v * wpr;
                    let mut agree = 0i32;
                    let mut disagree = 0i32;
                    for w in 0..wpr {
                        let vp = vocab_rows.pos_bits[v_off + w];
                        let vn = vocab_rows.neg_bits[v_off + w];
                        let cp = c_pos[p_off + w];
                        let cn = c_neg[p_off + w];
                        agree += (vp & cp).count_ones() as i32 + (vn & cn).count_ones() as i32;
                        disagree += (vp & cn).count_ones() as i32 + (vn & cp).count_ones() as i32;
                    }
                    let dot = (agree - disagree) as i64;
                    let denom = (isqrt_u64((v_nnz[v] * p_nnz) << 12) as i64).max(1);
                    let cos_q10 = (dot << 16) / denom;
                    let dist_q10 = (1024 - cos_q10).clamp(0, 2048) as u64;
                    let w_d2 = dist_q10 * dist_q10 * v_wt[v];
                    if w_d2 < best_w_dist[v] {
                        best_w_dist[v] = w_d2;
                    }
                    total_w += best_w_dist[v] as u128;
                }
                if total_w == 0 {
                    (0..vocab).find(|&i| !chosen[i]).unwrap_or(0)
                } else {
                    let target =
                        (splitmix64_mix(seed ^ ((c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))) as u128)
                            % total_w;
                    let mut run: u128 = 0;
                    let mut pick = vocab - 1;
                    for v in 0..vocab {
                        run += best_w_dist[v] as u128;
                        if run > target {
                            pick = v;
                            break;
                        }
                    }
                    pick
                }
            };
            r0 = r;
            chosen[r] = true;
            let src = r * wpr;
            let dst = c * wpr;
            c_pos[dst..dst + wpr].copy_from_slice(&vocab_rows.pos_bits[src..src + wpr]);
            c_neg[dst..dst + wpr].copy_from_slice(&vocab_rows.neg_bits[src..src + wpr]);
            c_nnz[c] = v_nnz[r];
            c_inv_norm[c] = (isqrt_u64(v_nnz[r] << 12) as i64).max(1);
            c_active[c] = true;
        }
    }

    let mut assign = vec![0usize; vocab];
    let mut coord_acc = vec![0i64; CSR_NUM_CELLS * ro_dim];
    let mut counts = [0usize; CSR_NUM_CELLS];
    let n_iters = 12usize;

    for iter in 0..n_iters {
        for v in 0..vocab {
            let v_off = v * wpr;
            let mut best_c = 0usize;
            let mut best_sc = i64::MIN;
            for c in 0..CSR_NUM_CELLS {
                if !c_active[c] {
                    continue;
                }
                let c_off = c * wpr;
                let mut agree = 0i32;
                let mut disagree = 0i32;
                for w in 0..wpr {
                    let vp = vocab_rows.pos_bits[v_off + w];
                    let vn = vocab_rows.neg_bits[v_off + w];
                    let cp = c_pos[c_off + w];
                    let cn = c_neg[c_off + w];
                    agree += (vp & cp).count_ones() as i32 + (vn & cn).count_ones() as i32;
                    disagree += (vp & cn).count_ones() as i32 + (vn & cp).count_ones() as i32;
                }
                let dot = (agree - disagree) as i64;
                let sc = (dot << 10) / c_inv_norm[c];
                if sc > best_sc {
                    best_sc = sc;
                    best_c = c;
                }
            }
            assign[v] = best_c;
        }

        if iter + 1 < n_iters {
            coord_acc.fill(0);
            counts.fill(0);
            for v in 0..vocab {
                let c = assign[v];
                counts[c] += 1;
                let wt = (vocab_rows.row_scale_q15[v] as i64).abs().max(1);
                let acc_base = c * ro_dim;
                let v_off = v * wpr;
                for w in 0..wpr {
                    let mut pm = vocab_rows.pos_bits[v_off + w];
                    while pm != 0 {
                        let bit = pm.trailing_zeros() as usize;
                        coord_acc[acc_base + w * 64 + bit] += wt;
                        pm &= pm - 1;
                    }
                    let mut nm = vocab_rows.neg_bits[v_off + w];
                    while nm != 0 {
                        let bit = nm.trailing_zeros() as usize;
                        coord_acc[acc_base + w * 64 + bit] -= wt;
                        nm &= nm - 1;
                    }
                }
            }
            for c in 0..CSR_NUM_CELLS {
                if counts[c] == 0 {
                    c_pos[c * wpr..(c + 1) * wpr].fill(0);
                    c_neg[c * wpr..(c + 1) * wpr].fill(0);
                    c_active[c] = false;
                    c_inv_norm[c] = 1;
                    continue;
                }
                let acc_base = c * ro_dim;
                let mut max_abs = 0i64;
                for j in 0..ro_dim {
                    max_abs = max_abs.max(coord_acc[acc_base + j].abs());
                }
                let thresh = max_abs / 4;
                let mut nnz = 0u64;
                for w in 0..wpr {
                    let mut p_word = 0u64;
                    let mut n_word = 0u64;
                    for bit in 0..64 {
                        let s = coord_acc[acc_base + w * 64 + bit];
                        if s > thresh {
                            p_word |= 1u64 << bit;
                        } else if s < -thresh {
                            n_word |= 1u64 << bit;
                        }
                    }
                    if max_abs > 0 {
                        nnz += (p_word | n_word).count_ones() as u64;
                    }
                    c_pos[c * wpr + w] = p_word;
                    c_neg[c * wpr + w] = n_word;
                }
                c_inv_norm[c] = (isqrt_u64(nnz.max(1) << 12) as i64).max(1);
                c_active[c] = true;
            }
        }
    }

    // Build final CSR cell_offsets / cell_tokens permutation + calibrated centroids.
    counts.fill(0);
    for &c in &assign {
        counts[c] += 1;
    }
    let mut cell_offsets = vec![0u32; CSR_NUM_CELLS + 1];
    for c in 0..CSR_NUM_CELLS {
        cell_offsets[c + 1] = cell_offsets[c] + counts[c] as u32;
    }
    let mut cursor = cell_offsets[..CSR_NUM_CELLS].to_vec();
    let mut cell_tokens = vec![0u32; vocab];
    for v in 0..vocab {
        let c = assign[v];
        let pos = cursor[c] as usize;
        cell_tokens[pos] = v as u32;
        cursor[c] += 1;
    }

    coord_acc.fill(0);
    let mut scale_sum = vec![0i64; CSR_NUM_CELLS];
    let mut bias_sum = vec![0i64; CSR_NUM_CELLS];
    for v in 0..vocab {
        let c = assign[v];
        let sc_v = vocab_rows.row_scale_q15[v] as i64;
        scale_sum[c] += sc_v;
        bias_sum[c] += vocab_bias_q8[v] as i64;
        let wt = sc_v.abs().max(1);
        let acc_base = c * ro_dim;
        let v_off = v * wpr;
        for w in 0..wpr {
            let mut pm = vocab_rows.pos_bits[v_off + w];
            while pm != 0 {
                let bit = pm.trailing_zeros() as usize;
                coord_acc[acc_base + w * 64 + bit] += wt;
                pm &= pm - 1;
            }
            let mut nm = vocab_rows.neg_bits[v_off + w];
            while nm != 0 {
                let bit = nm.trailing_zeros() as usize;
                coord_acc[acc_base + w * 64 + bit] -= wt;
                nm &= nm - 1;
            }
        }
    }

    let mut pos_bits = vec![0u64; CSR_NUM_CELLS * wpr];
    let mut neg_bits = vec![0u64; CSR_NUM_CELLS * wpr];
    let mut row_scale_q15 = vec![0i16; CSR_NUM_CELLS];
    let mut cell_bias_q8 = vec![-16_384i16; CSR_NUM_CELLS];

    for c in 0..CSR_NUM_CELLS {
        let cnt = counts[c];
        if cnt == 0 {
            continue;
        }
        let acc_base = c * ro_dim;
        let mut max_abs = 0i64;
        for j in 0..ro_dim {
            max_abs = max_abs.max(coord_acc[acc_base + j].abs());
        }
        let thresh = max_abs / 4;
        for w in 0..wpr {
            let mut p_word = 0u64;
            let mut n_word = 0u64;
            for bit in 0..64 {
                let s = coord_acc[acc_base + w * 64 + bit];
                if s > thresh {
                    p_word |= 1u64 << bit;
                } else if s < -thresh {
                    n_word |= 1u64 << bit;
                }
            }
            pos_bits[c * wpr + w] = p_word;
            neg_bits[c * wpr + w] = n_word;
        }
        row_scale_q15[c] = (scale_sum[c] / cnt as i64).clamp(-32_768, 32_767) as i16;
        cell_bias_q8[c] = (bias_sum[c] / cnt as i64).clamp(-32_768, 32_767) as i16;
    }

    let out = CsrReadoutParams {
        version: CSR_READOUT_VERSION,
        num_cells: CSR_NUM_CELLS as u32,
        top_k_cells: top_k_cells as u32,
        ro_dim: ro_dim as u32,
        centroids: TernaryBitPlaneMatrix {
            rows: CSR_NUM_CELLS,
            cols: ro_dim,
            words_per_row: wpr,
            pos_bits,
            neg_bits,
            row_scale_q15,
        },
        cell_bias_q8,
        cell_offsets,
        cell_tokens,
    };
    out.validate(vocab, ro_dim)?;
    Ok(out)
}

#[inline]
fn csr_eval_recall_i8(
    csr: &CsrReadoutParams,
    cell_of: &[u16],
    ro_act_i8_samples: &[i8],
    target_toks: &[u32],
) -> f32 {
    let ro_dim = csr.ro_dim as usize;
    let wpr = ro_dim / 64;
    let n = target_toks.len();
    let k = (csr.top_k_cells as usize).clamp(CSR_MIN_TOPK, CSR_NUM_CELLS);

    // Unpack ternary weights once for fast integer dot across evaluation samples.
    let mut tern = vec![0i32; CSR_NUM_CELLS * ro_dim];
    for c in 0..CSR_NUM_CELLS {
        let off = c * wpr;
        let dst = &mut tern[c * ro_dim..(c + 1) * ro_dim];
        for w in 0..wpr {
            let p = csr.centroids.pos_bits[off + w];
            let ng = csr.centroids.neg_bits[off + w];
            for bit in 0..64 {
                if ((p >> bit) & 1) != 0 {
                    dst[w * 64 + bit] = 1;
                } else if ((ng >> bit) & 1) != 0 {
                    dst[w * 64 + bit] = -1;
                }
            }
        }
    }

    let mut hits = 0usize;
    let mut scores = [(0usize, i32::MIN); CSR_NUM_CELLS];
    for (i, &tgt) in target_toks.iter().enumerate() {
        let sample = &ro_act_i8_samples[i * ro_dim..(i + 1) * ro_dim];
        let tgt_cell = cell_of[tgt as usize] as usize;
        for c in 0..CSR_NUM_CELLS {
            let w_row = &tern[c * ro_dim..(c + 1) * ro_dim];
            let mut dot = 0i64;
            for j in 0..ro_dim {
                dot += (w_row[j] as i64) * (sample[j] as i64);
            }
            let sc = ((dot * (csr.centroids.row_scale_q15[c] as i64)) >> 8) as i32
                + (csr.cell_bias_q8[c] as i32);
            scores[c] = (c, sc);
        }
        scores.select_nth_unstable_by(k - 1, |a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if scores[..k].iter().any(|&(c, _)| c == tgt_cell) {
            hits += 1;
        }
    }
    hits as f32 / n as f32
}

/// Supervised cross-entropy refinement of the `256` CSR centroids + `cell_bias_q8` against
/// target-token cell memberships, followed by ternary re-quantization preserving the exact
/// `CsrReadoutParams` wire format. Returns `(recall_before, recall_after)`.
pub fn refine_csr_centroids_supervised(
    csr: &mut CsrReadoutParams,
    ro_act_i8_samples: &[i8],
    target_toks: &[u32],
    steps: usize,
    lr: f32,
) -> Result<(f32, f32), String> {
    let vocab = csr.cell_tokens.len();
    let ro_dim = csr.ro_dim as usize;
    csr.validate(vocab, ro_dim)?;
    let n = target_toks.len();
    if n == 0 {
        return Err("refine_csr_centroids_supervised requires at least 1 sample".to_string());
    }
    if ro_act_i8_samples.len() != n * ro_dim {
        return Err(format!(
            "refine_csr_centroids_supervised samples len {} != {} ({n} * {ro_dim})",
            ro_act_i8_samples.len(),
            n * ro_dim
        ));
    }
    if !(lr > 0.0 && lr.is_finite()) {
        return Err(format!("refine_csr_centroids_supervised invalid lr={lr}"));
    }
    for (i, &tok) in target_toks.iter().enumerate() {
        if (tok as usize) >= vocab {
            return Err(format!(
                "refine_csr_centroids_supervised target_toks[{i}]={tok} >= vocab {vocab}"
            ));
        }
    }

    let mut cell_of = vec![0u16; vocab];
    let mut cell_active = [false; CSR_NUM_CELLS];
    for c in 0..CSR_NUM_CELLS {
        let st = csr.cell_offsets[c] as usize;
        let en = csr.cell_offsets[c + 1] as usize;
        if en > st {
            cell_active[c] = true;
            for &tok in &csr.cell_tokens[st..en] {
                cell_of[tok as usize] = c as u16;
            }
        }
    }

    let recall_before = csr_eval_recall_i8(csr, &cell_of, ro_act_i8_samples, target_toks);
    if steps == 0 {
        return Ok((recall_before, recall_before));
    }

    // Compute sample normalization denominator so softmax operates in O(1) logit range.
    let mut sum_l2 = 0.0f64;
    for i in 0..n {
        let s = &ro_act_i8_samples[i * ro_dim..(i + 1) * ro_dim];
        let mut sq = 0.0f64;
        for &v in s {
            let vf = v as f64;
            sq += vf * vf;
        }
        sum_l2 += sq.sqrt();
    }
    let denom = ((sum_l2 / n as f64) as f32).max(1.0);
    let x_norm: Vec<f32> = ro_act_i8_samples.iter().map(|&v| v as f32 / denom).collect();

    // Initialize continuous W[256][ro_dim] and B[256] from current ternary centroids.
    let wpr = ro_dim / 64;
    let mut w_f32 = vec![0.0f32; CSR_NUM_CELLS * ro_dim];
    let mut b_f32 = vec![0.0f32; CSR_NUM_CELLS];
    let mut active_scale_sum = 0.0f32;
    let mut active_count = 0usize;
    for c in 0..CSR_NUM_CELLS {
        if cell_active[c] {
            active_scale_sum += (csr.centroids.row_scale_q15[c] as f32).abs().max(1.0);
            active_count += 1;
        }
    }
    let mean_sc = (active_scale_sum / active_count.max(1) as f32).max(1.0);
    let inv_norm_w = 1.0 / (ro_dim as f32).sqrt();

    for c in 0..CSR_NUM_CELLS {
        if !cell_active[c] {
            continue;
        }
        let sc = (csr.centroids.row_scale_q15[c] as f32) / mean_sc * inv_norm_w;
        let off = c * wpr;
        let dst = &mut w_f32[c * ro_dim..(c + 1) * ro_dim];
        for w in 0..wpr {
            let p = csr.centroids.pos_bits[off + w];
            let ng = csr.centroids.neg_bits[off + w];
            for bit in 0..64 {
                if ((p >> bit) & 1) != 0 {
                    dst[w * 64 + bit] = sc;
                } else if ((ng >> bit) & 1) != 0 {
                    dst[w * 64 + bit] = -sc;
                }
            }
        }
        b_f32[c] = (csr.cell_bias_q8[c] as f32) / (mean_sc / 8.0 * denom).max(1.0);
    }

    // Adam updates on CE loss over populated CSR cells.
    let mut m_w = vec![0.0f32; CSR_NUM_CELLS * ro_dim];
    let mut v_w = vec![0.0f32; CSR_NUM_CELLS * ro_dim];
    let mut m_b = vec![0.0f32; CSR_NUM_CELLS];
    let mut v_b = vec![0.0f32; CSR_NUM_CELLS];
    let mut g_w = vec![0.0f32; CSR_NUM_CELLS * ro_dim];
    let mut g_b = vec![0.0f32; CSR_NUM_CELLS];
    let mut logits = [0.0f32; CSR_NUM_CELLS];
    let mut probs = [0.0f32; CSR_NUM_CELLS];
    let inv_n = 1.0f32 / n as f32;
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-6f32;

    for step in 1..=steps {
        g_w.fill(0.0);
        g_b.fill(0.0);
        for (i, &tgt) in target_toks.iter().enumerate() {
            let x = &x_norm[i * ro_dim..(i + 1) * ro_dim];
            let tgt_cell = cell_of[tgt as usize] as usize;
            let mut max_l = f32::NEG_INFINITY;
            for c in 0..CSR_NUM_CELLS {
                if !cell_active[c] {
                    logits[c] = f32::NEG_INFINITY;
                    continue;
                }
                let wr = &w_f32[c * ro_dim..(c + 1) * ro_dim];
                let mut acc = b_f32[c];
                for j in 0..ro_dim {
                    acc += wr[j] * x[j];
                }
                logits[c] = acc;
                if acc > max_l {
                    max_l = acc;
                }
            }
            let mut sum_e = 0.0f32;
            for c in 0..CSR_NUM_CELLS {
                if !cell_active[c] {
                    probs[c] = 0.0;
                    continue;
                }
                let e = (logits[c] - max_l).exp();
                probs[c] = e;
                sum_e += e;
            }
            let inv_sum = 1.0 / sum_e.max(1e-20);
            for c in 0..CSR_NUM_CELLS {
                if !cell_active[c] {
                    continue;
                }
                let dl = (probs[c] * inv_sum - if c == tgt_cell { 1.0 } else { 0.0 }) * inv_n;
                g_b[c] += dl;
                let gw_row = &mut g_w[c * ro_dim..(c + 1) * ro_dim];
                for j in 0..ro_dim {
                    gw_row[j] += dl * x[j];
                }
            }
        }

        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        for c in 0..CSR_NUM_CELLS {
            if !cell_active[c] {
                continue;
            }
            m_b[c] = beta1 * m_b[c] + (1.0 - beta1) * g_b[c];
            v_b[c] = beta2 * v_b[c] + (1.0 - beta2) * g_b[c] * g_b[c];
            let mb_hat = m_b[c] / bc1;
            let vb_hat = v_b[c] / bc2;
            b_f32[c] -= lr * mb_hat / (vb_hat.sqrt() + eps);

            let base = c * ro_dim;
            for j in 0..ro_dim {
                let idx = base + j;
                let g = g_w[idx];
                m_w[idx] = beta1 * m_w[idx] + (1.0 - beta1) * g;
                v_w[idx] = beta2 * v_w[idx] + (1.0 - beta2) * g * g;
                let mw_hat = m_w[idx] / bc1;
                let vw_hat = v_w[idx] / bc2;
                w_f32[idx] -= lr * mw_hat / (vw_hat.sqrt() + eps);
            }
        }
    }

    // Re-quantize refined continuous centroids back to ternary bit-planes + calibrated Q15/Q8 scales.
    let mut alphas = vec![0.0f32; CSR_NUM_CELLS];
    let mut max_alpha = 0.0f32;
    let mut new_pos = vec![0u64; CSR_NUM_CELLS * wpr];
    let mut new_neg = vec![0u64; CSR_NUM_CELLS * wpr];

    for c in 0..CSR_NUM_CELLS {
        if !cell_active[c] {
            continue;
        }
        let wr = &w_f32[c * ro_dim..(c + 1) * ro_dim];
        let mut max_abs = 0.0f32;
        for &v in wr {
            max_abs = max_abs.max(v.abs());
        }
        let thresh = 0.25 * max_abs;
        let mut dot_wt = 0.0f32;
        let mut nnz_t = 0.0f32;
        for w in 0..wpr {
            let mut pw = 0u64;
            let mut nw = 0u64;
            for bit in 0..64 {
                let val = wr[w * 64 + bit];
                if max_abs > 0.0 && val > thresh {
                    pw |= 1u64 << bit;
                    dot_wt += val;
                    nnz_t += 1.0;
                } else if max_abs > 0.0 && val < -thresh {
                    nw |= 1u64 << bit;
                    dot_wt -= val;
                    nnz_t += 1.0;
                }
            }
            new_pos[c * wpr + w] = pw;
            new_neg[c * wpr + w] = nw;
        }
        let alpha = if nnz_t > 0.0 { dot_wt / nnz_t } else { 0.0 };
        alphas[c] = alpha.max(0.0);
        max_alpha = max_alpha.max(alphas[c]);
    }

    if max_alpha > 1e-8 {
        let bias_factor = (8.0 * denom) / max_alpha;
        for c in 0..CSR_NUM_CELLS {
            if !cell_active[c] {
                csr.centroids.pos_bits[c * wpr..(c + 1) * wpr].fill(0);
                csr.centroids.neg_bits[c * wpr..(c + 1) * wpr].fill(0);
                csr.centroids.row_scale_q15[c] = 0;
                csr.cell_bias_q8[c] = -16_384;
                continue;
            }
            csr.centroids.pos_bits[c * wpr..(c + 1) * wpr]
                .copy_from_slice(&new_pos[c * wpr..(c + 1) * wpr]);
            csr.centroids.neg_bits[c * wpr..(c + 1) * wpr]
                .copy_from_slice(&new_neg[c * wpr..(c + 1) * wpr]);
            csr.centroids.row_scale_q15[c] =
                ((alphas[c] / max_alpha) * 2048.0).round().clamp(64.0, 32_767.0) as i16;
            csr.cell_bias_q8[c] = (b_f32[c] * bias_factor).round().clamp(-16_000.0, 16_000.0) as i16;
        }
    }

    csr.validate(vocab, ro_dim)?;
    let recall_after = csr_eval_recall_i8(csr, &cell_of, ro_act_i8_samples, target_toks);
    Ok((recall_before, recall_after))
}

// ---------------------------------------------------------------------------------------------
// UORD v1 Binary Teacher Distillation Packet & Manifest (matches scripts/lane2/distill_and_rlvr.py)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UordCandidate {
    pub id: u32,
    pub q88_logprob: i16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UordTokenRecord {
    pub token_id: u32,
    pub candidates: Vec<UordCandidate>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UordPacket {
    pub vocab_size: u32,
    pub top_k: u32,
    pub flags: u32,
    pub tokens: Vec<UordTokenRecord>,
}

pub fn encode_uord_packet(pkt: &UordPacket) -> Result<Vec<u8>, String> {
    if pkt.top_k < 1 || pkt.top_k > 256 {
        return Err(format!("UORD top_k out of range [1..256]: {}", pkt.top_k));
    }
    let top_k = pkt.top_k as usize;
    let num_tokens = pkt.tokens.len();
    let payload_len = UORD_HEADER_BYTES
        .checked_add(
            num_tokens
                .checked_mul(4 + top_k * 6)
                .ok_or_else(|| "UORD packet size overflow".to_string())?,
        )
        .ok_or_else(|| "UORD packet size overflow".to_string())?;
    let mut buf = Vec::with_capacity(payload_len + 32);
    for &hdr in &[
        UORD_MAGIC,
        UORD_VERSION,
        num_tokens as u32,
        pkt.top_k,
        pkt.vocab_size,
        pkt.flags,
    ] {
        buf.extend_from_slice(&hdr.to_le_bytes());
    }
    for (idx, rec) in pkt.tokens.iter().enumerate() {
        if rec.candidates.len() != top_k {
            return Err(format!(
                "UORD token {idx} expected {top_k} candidates, got {}",
                rec.candidates.len()
            ));
        }
        buf.extend_from_slice(&rec.token_id.to_le_bytes());
        for c in &rec.candidates {
            if c.id >= pkt.vocab_size {
                return Err(format!(
                    "UORD token {idx} candidate id {} >= vocab_size {}",
                    c.id, pkt.vocab_size
                ));
            }
            buf.extend_from_slice(&c.id.to_le_bytes());
            buf.extend_from_slice(&c.q88_logprob.to_le_bytes());
        }
    }
    let digest = sha256(&buf);
    buf.extend_from_slice(&digest);
    Ok(buf)
}

pub fn decode_uord_packet(raw: &[u8]) -> Result<UordPacket, String> {
    if raw.len() < UORD_HEADER_BYTES + 32 {
        return Err(format!("Truncated UORD packet: {} bytes", raw.len()));
    }
    let (payload, digest) = raw.split_at(raw.len() - 32);
    let expected = sha256(payload);
    if digest != expected {
        return Err(format!(
            "UORD SHA-256 mismatch: {} != {}",
            sha256_hex(digest),
            sha256_hex(payload)
        ));
    }
    let r_u32 = |off: usize| u32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
    let magic = r_u32(0);
    let version = r_u32(4);
    let num_tokens = r_u32(8) as usize;
    let top_k = r_u32(12);
    let vocab_size = r_u32(16);
    let flags = r_u32(20);
    if magic != UORD_MAGIC || version != UORD_VERSION {
        return Err(format!("Invalid UORD header: {magic:#x} v{version}"));
    }
    if top_k < 1 || top_k > 256 {
        return Err(format!("UORD top_k out of range [1..256]: {top_k}"));
    }
    let expected_len = UORD_HEADER_BYTES
        .checked_add(
            num_tokens
                .checked_mul(4 + (top_k as usize) * 6)
                .ok_or_else(|| "UORD expected_len overflow".to_string())?,
        )
        .ok_or_else(|| "UORD expected_len overflow".to_string())?;
    if payload.len() != expected_len {
        return Err(format!(
            "UORD payload length mismatch: {} != {expected_len}",
            payload.len()
        ));
    }
    let mut cursor = UORD_HEADER_BYTES;
    let mut tokens = Vec::with_capacity(num_tokens);
    for _ in 0..num_tokens {
        let token_id = u32::from_le_bytes(payload[cursor..cursor + 4].try_into().unwrap());
        cursor += 4;
        let mut candidates = Vec::with_capacity(top_k as usize);
        for _ in 0..top_k {
            let id = u32::from_le_bytes(payload[cursor..cursor + 4].try_into().unwrap());
            let q88_logprob = i16::from_le_bytes([payload[cursor + 4], payload[cursor + 5]]);
            cursor += 6;
            if id >= vocab_size {
                return Err(format!(
                    "UORD candidate id {id} exceeds vocab_size {vocab_size}"
                ));
            }
            candidates.push(UordCandidate { id, q88_logprob });
        }
        tokens.push(UordTokenRecord {
            token_id,
            candidates,
        });
    }
    Ok(UordPacket {
        vocab_size,
        top_k,
        flags,
        tokens,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UordShardEntry {
    pub index: usize,
    pub filename: String,
    pub num_tokens: u64,
    pub byte_length: u64,
    pub token_offset_start: u64,
    pub token_offset_end: u64,
    pub sha256: String,
    pub uor_addr: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UordShardManifest {
    pub schema_version: u32,
    pub format: String,
    pub vocab_size: u32,
    pub top_k: u32,
    pub flags: u32,
    pub tokens_per_shard: u32,
    pub total_tokens: u64,
    pub total_bytes: u64,
    pub shard_count: usize,
    pub shards: Vec<UordShardEntry>,
    pub manifest_sha256: String,
    pub manifest_uor_addr: String,
}

fn json_escape_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Computes `sha256` matching Python `json.dumps(manifest_body, sort_keys=True, separators=(",", ":"))`.
pub fn compute_uord_manifest_sha256(m: &UordShardManifest) -> String {
    let mut s = String::new();
    // Alphabetical top-level body keys:
    // flags, format, schemaVersion, shardCount, shards, tokensPerShard, topK, totalBytes, totalTokens, vocabSize
    s.push('{');
    s.push_str(&format!("\"flags\":{},", m.flags));
    s.push_str("\"format\":");
    json_escape_str(&m.format, &mut s);
    s.push_str(&format!(",\"schemaVersion\":{},", m.schema_version));
    s.push_str(&format!("\"shardCount\":{},", m.shards.len()));
    s.push_str("\"shards\":[");
    for (i, sh) in m.shards.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        // Alphabetical shard keys:
        // byteLength, filename, index, numTokens, sha256, tokenOffsetEnd, tokenOffsetStart, uorAddr
        s.push('{');
        s.push_str(&format!("\"byteLength\":{},", sh.byte_length));
        s.push_str("\"filename\":");
        json_escape_str(&sh.filename, &mut s);
        s.push_str(&format!(",\"index\":{},", sh.index));
        s.push_str(&format!("\"numTokens\":{},", sh.num_tokens));
        s.push_str("\"sha256\":");
        json_escape_str(&sh.sha256, &mut s);
        s.push_str(&format!(",\"tokenOffsetEnd\":{},", sh.token_offset_end));
        s.push_str(&format!("\"tokenOffsetStart\":{},", sh.token_offset_start));
        s.push_str("\"uorAddr\":");
        json_escape_str(&sh.uor_addr, &mut s);
        s.push('}');
    }
    s.push(']');
    s.push_str(&format!(",\"tokensPerShard\":{},", m.tokens_per_shard));
    s.push_str(&format!("\"topK\":{},", m.top_k));
    s.push_str(&format!("\"totalBytes\":{},", m.total_bytes));
    s.push_str(&format!("\"totalTokens\":{},", m.total_tokens));
    s.push_str(&format!("\"vocabSize\":{}", m.vocab_size));
    s.push('}');
    sha256_hex(s.as_bytes())
}

pub fn write_uord_manifest(manifest: &UordShardManifest, path: &Path) -> Result<String, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let sha = compute_uord_manifest_sha256(manifest);
    let addr = format!("uor://sha256/{sha}");
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!("  \"flags\": {},\n", manifest.flags));
    s.push_str("  \"format\": ");
    json_escape_str(&manifest.format, &mut s);
    s.push_str(",\n");
    s.push_str("  \"manifestSha256\": ");
    json_escape_str(&sha, &mut s);
    s.push_str(",\n");
    s.push_str("  \"manifestUorAddr\": ");
    json_escape_str(&addr, &mut s);
    s.push_str(",\n");
    s.push_str(&format!("  \"schemaVersion\": {},\n", manifest.schema_version));
    s.push_str(&format!("  \"shardCount\": {},\n", manifest.shards.len()));
    s.push_str("  \"shards\": [\n");
    for (i, sh) in manifest.shards.iter().enumerate() {
        s.push_str("    {\n");
        s.push_str(&format!("      \"byteLength\": {},\n", sh.byte_length));
        s.push_str("      \"filename\": ");
        json_escape_str(&sh.filename, &mut s);
        s.push_str(",\n");
        s.push_str(&format!("      \"index\": {},\n", sh.index));
        s.push_str(&format!("      \"numTokens\": {},\n", sh.num_tokens));
        s.push_str("      \"sha256\": ");
        json_escape_str(&sh.sha256, &mut s);
        s.push_str(",\n");
        s.push_str(&format!("      \"tokenOffsetEnd\": {},\n", sh.token_offset_end));
        s.push_str(&format!("      \"tokenOffsetStart\": {},\n", sh.token_offset_start));
        s.push_str("      \"uorAddr\": ");
        json_escape_str(&sh.uor_addr, &mut s);
        s.push('\n');
        if i + 1 < manifest.shards.len() {
            s.push_str("    },\n");
        } else {
            s.push_str("    }\n");
        }
    }
    s.push_str("  ],\n");
    s.push_str(&format!("  \"tokensPerShard\": {},\n", manifest.tokens_per_shard));
    s.push_str(&format!("  \"topK\": {},\n", manifest.top_k));
    s.push_str(&format!("  \"totalBytes\": {},\n", manifest.total_bytes));
    s.push_str(&format!("  \"totalTokens\": {},\n", manifest.total_tokens));
    s.push_str(&format!("  \"vocabSize\": {}\n", manifest.vocab_size));
    s.push_str("}\n");
    fs::write(path, s.as_bytes()).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    Ok(sha)
}

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn to_canonical_compact(&self, out: &mut String) {
        match self {
            JsonVal::Null => out.push_str("null"),
            JsonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonVal::Int(n) => out.push_str(&n.to_string()),
            JsonVal::Str(s) => json_escape_str(s, out),
            JsonVal::Arr(arr) => {
                out.push('[');
                for (i, v) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.to_canonical_compact(out);
                }
                out.push(']');
            }
            JsonVal::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    json_escape_str(k, out);
                    out.push(':');
                    v.to_canonical_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn as_u64(&self, field: &str) -> Result<u64, String> {
        match self {
            JsonVal::Int(n) if *n >= 0 => Ok(*n as u64),
            _ => Err(format!("UORD manifest field '{field}' expected non-negative integer")),
        }
    }

    fn as_str(&self, field: &str) -> Result<&str, String> {
        match self {
            JsonVal::Str(s) => Ok(s.as_str()),
            _ => Err(format!("UORD manifest field '{field}' expected string")),
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_int().map(JsonVal::Int),
            other => Err(format!("unexpected JSON token {:?} at {}", other, self.pos)),
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        let mut s = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(s);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "unterminated string escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(
                            self.bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| "truncated \\u escape".to_string())?,
                        )
                        .map_err(|_| "invalid utf8 in \\u".to_string())?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| "invalid hex in \\u".to_string())?;
                        let ch = char::from_u32(code)
                            .ok_or_else(|| "invalid unicode scalar in \\u".to_string())?;
                        s.push(ch);
                        self.pos += 4;
                    }
                    other => return Err(format!("unsupported escape \\{}", other as char)),
                }
            } else {
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "invalid utf8 in JSON string".to_string())?;
                let ch = rest.chars().next().unwrap();
                s.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_int(&mut self) -> Result<i64, String> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid int slice".to_string())?;
        s.parse::<i64>()
            .map_err(|e| format!("invalid JSON integer '{s}': {e}"))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => return Err(format!("expected ',' or ']' in array, got {other:?}")),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key '{k}'"));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                other => return Err(format!("expected ',' or '}}' in object, got {other:?}")),
            }
        }
    }
}

pub fn parse_uord_manifest(path: &Path) -> Result<UordShardManifest, String> {
    let raw = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let mut parser = JsonParser {
        bytes: &raw,
        pos: 0,
    };
    let root = parser.parse_val()?;
    if parser.peek().is_some() {
        return Err("trailing characters in manifest JSON".to_string());
    }
    let mut map = match root {
        JsonVal::Obj(m) => m,
        _ => return Err("UORD manifest root must be JSON object".to_string()),
    };

    fn get<'a>(m: &'a BTreeMap<String, JsonVal>, k: &str) -> Result<&'a JsonVal, String> {
        m.get(k)
            .ok_or_else(|| format!("missing field '{k}' in UORD manifest"))
    }

    let schema_version = get(&map, "schemaVersion")?.as_u64("schemaVersion")? as u32;
    let format_str = get(&map, "format")?.as_str("format")?.to_string();
    if schema_version != 1 || format_str != "UORD-v1-shards" {
        return Err(format!(
            "Invalid UORD shard manifest header: schemaVersion={schema_version}, format={format_str}"
        ));
    }
    let vocab_size = get(&map, "vocabSize")?.as_u64("vocabSize")? as u32;
    let top_k = get(&map, "topK")?.as_u64("topK")? as u32;
    let flags = get(&map, "flags")?.as_u64("flags")? as u32;
    let tokens_per_shard = get(&map, "tokensPerShard")?.as_u64("tokensPerShard")? as u32;
    let total_tokens = get(&map, "totalTokens")?.as_u64("totalTokens")?;
    let total_bytes = get(&map, "totalBytes")?.as_u64("totalBytes")?;
    let shard_count = get(&map, "shardCount")?.as_u64("shardCount")? as usize;
    let manifest_sha256 = get(&map, "manifestSha256")?
        .as_str("manifestSha256")?
        .to_string();
    let manifest_uor_addr = match map.get("manifestUorAddr") {
        Some(v) => v.as_str("manifestUorAddr")?.to_string(),
        None => format!("uor://sha256/{manifest_sha256}"),
    };

    let mut shards = Vec::new();
    let shard_arr = match get(&map, "shards")? {
        JsonVal::Arr(a) => a,
        _ => return Err("UORD manifest 'shards' must be array".to_string()),
    };
    if shard_arr.len() != shard_count {
        return Err(format!(
            "UORD manifest shardCount={shard_count} != shards.len()={}",
            shard_arr.len()
        ));
    }
    for (i, item) in shard_arr.iter().enumerate() {
        let sm = match item {
            JsonVal::Obj(o) => o,
            _ => return Err(format!("UORD manifest shards[{i}] must be object")),
        };
        shards.push(UordShardEntry {
            index: get(sm, "index")?.as_u64("index")? as usize,
            filename: get(sm, "filename")?.as_str("filename")?.to_string(),
            num_tokens: get(sm, "numTokens")?.as_u64("numTokens")?,
            byte_length: get(sm, "byteLength")?.as_u64("byteLength")?,
            token_offset_start: get(sm, "tokenOffsetStart")?.as_u64("tokenOffsetStart")?,
            token_offset_end: get(sm, "tokenOffsetEnd")?.as_u64("tokenOffsetEnd")?,
            sha256: get(sm, "sha256")?.as_str("sha256")?.to_string(),
            uor_addr: get(sm, "uorAddr")?.as_str("uorAddr")?.to_string(),
        });
    }

    // Verify SHA-256 identically to Python `compute_manifest_sha256(body)`.
    map.remove("manifestSha256");
    map.remove("manifestUorAddr");
    let mut canonical = String::new();
    JsonVal::Obj(map).to_canonical_compact(&mut canonical);
    let computed = sha256_hex(canonical.as_bytes());
    if computed != manifest_sha256 {
        return Err(format!(
            "UORD manifest SHA-256 mismatch: {manifest_sha256} != {computed}"
        ));
    }

    Ok(UordShardManifest {
        schema_version,
        format: format_str,
        vocab_size,
        top_k,
        flags,
        tokens_per_shard,
        total_tokens,
        total_bytes,
        shard_count,
        shards,
        manifest_sha256,
        manifest_uor_addr,
    })
}

// ---------------------------------------------------------------------------------------------
// Blended CE + Sparse Top-K KL Distillation Loss & Exact Analytical Gradient
// ---------------------------------------------------------------------------------------------

/// Computes `(blended_loss, ce_loss, kl_loss, d_logits)` where:
/// - `ce_loss = -log p_S(target)` (`T = 1`)
/// - `p_T(j) = softmax(cand_q88[j] / (256 * temp))` over the sparse top-`K` teacher support
/// - `kl_loss = sum_j p_T(j) * (log p_T(j) - log p_{S,T}(cand_ids[j]))`
/// - `blended_loss = (1 - alpha) * ce_loss + alpha * temp^2 * kl_loss`
/// - `d_logits[v] = (1 - alpha) * (p_S(v) - 1_{v==target}) + alpha * temp * (p_{S,T}(v) - p_T(v))`
pub fn distill_sparse_topk_kl_grad_f64(
    logits: &[f64],
    target: usize,
    cand_ids: &[u32],
    cand_q88: &[i16],
    alpha: f64,
    temp: f64,
) -> (f64, f64, f64, Vec<f64>) {
    let vocab = logits.len();
    assert!(vocab > 0, "logits must be non-empty");
    assert!(target < vocab, "target {target} >= vocab {vocab}");
    assert_eq!(
        cand_ids.len(),
        cand_q88.len(),
        "cand_ids/cand_q88 length mismatch"
    );
    assert!(!cand_ids.is_empty(), "cand_ids must be non-empty");
    assert!(temp > 0.0 && temp.is_finite(), "temp must be positive finite");

    let mut m1 = f64::NEG_INFINITY;
    for &x in logits {
        if x > m1 {
            m1 = x;
        }
    }
    let m_t = m1 / temp;
    let mut exp1 = vec![0.0f64; vocab];
    let mut exp_t = vec![0.0f64; vocab];
    let mut z1 = 0.0f64;
    let mut z_t = 0.0f64;
    for v in 0..vocab {
        let x = logits[v];
        let e1 = (x - m1).exp();
        let et = (x / temp - m_t).exp();
        exp1[v] = e1;
        exp_t[v] = et;
        z1 += e1;
        z_t += et;
    }
    let log_z1 = z1.ln();
    let log_zt = z_t.ln();
    let ce_loss = -(logits[target] - m1 - log_z1);

    let k = cand_ids.len();
    let mut t_scaled = vec![0.0f64; k];
    let mut mt = f64::NEG_INFINITY;
    for j in 0..k {
        let z = (cand_q88[j] as f64) / (256.0 * temp);
        t_scaled[j] = z;
        if z > mt {
            mt = z;
        }
    }
    let mut t_exp = vec![0.0f64; k];
    let mut z_teacher = 0.0f64;
    for j in 0..k {
        let e = (t_scaled[j] - mt).exp();
        t_exp[j] = e;
        z_teacher += e;
    }
    let log_z_teacher = z_teacher.ln();

    let mut p_t_dense = vec![0.0f64; vocab];
    let mut kl_loss = 0.0f64;
    for j in 0..k {
        let cid = cand_ids[j] as usize;
        assert!(cid < vocab, "candidate id {cid} >= vocab {vocab}");
        let pt = t_exp[j] / z_teacher;
        let log_pt = t_scaled[j] - mt - log_z_teacher;
        let log_p_st = logits[cid] / temp - m_t - log_zt;
        kl_loss += pt * (log_pt - log_p_st);
        p_t_dense[cid] += pt;
    }

    let blended = (1.0 - alpha) * ce_loss + alpha * temp * temp * kl_loss;

    let mut d_logits = Vec::with_capacity(vocab);
    for v in 0..vocab {
        let p_s = exp1[v] / z1;
        let p_st = exp_t[v] / z_t;
        let y_s = if v == target { 1.0 } else { 0.0 };
        d_logits.push((1.0 - alpha) * (p_s - y_s) + alpha * temp * (p_st - p_t_dense[v]));
    }

    (blended, ce_loss, kl_loss, d_logits)
}

pub fn distill_sparse_topk_kl_grad(
    logits: &[f32],
    target: usize,
    cand_ids: &[u32],
    cand_q88: &[i16],
    alpha: f32,
    temp: f32,
) -> (f32, f32, f32, Vec<f32>) {
    let logits_f64: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
    let (blended, ce, kl, grad_f64) = distill_sparse_topk_kl_grad_f64(
        &logits_f64,
        target,
        cand_ids,
        cand_q88,
        alpha as f64,
        temp as f64,
    );
    (
        blended as f32,
        ce as f32,
        kl as f32,
        grad_f64.into_iter().map(|g| g as f32).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::encode_int4_bitplane;

    #[test]
    fn p3_csr_build_validate_serialize_tiebreaks_v4096_and_v32768() {
        for vocab in [4096usize, 32_768usize] {
            let ro_dim = 128usize;
            let vocab_rows = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0x503B_0001 ^ vocab as u64);
            let vocab_bias_q8: Vec<i16> = (0..vocab).map(|i| ((i as i32 * 13) % 511 - 255) as i16).collect();
            let csr = build_csr_readout_from_vocab(&vocab_rows, &vocab_bias_q8, 8, 0xCAFE_BEEF).unwrap();
            csr.validate(vocab, ro_dim).unwrap();
            assert_eq!(csr.trailer_bytes(), csr_trailer_bytes(vocab, ro_dim));

            let bytes = csr.to_bytes();
            assert_eq!(bytes.len(), csr.trailer_bytes());
            let dec = CsrReadoutParams::from_bytes(&bytes, vocab, ro_dim).unwrap();
            assert_eq!(csr, dec);

            // Deterministic argmax check on INT4 encoded activations.
            let act: Vec<i32> = (0..ro_dim).map(|i| ((i as i32 * 3) % 15) - 7).collect();
            let wpr = ro_dim / 64;
            let mut ro_pos = vec![0u64; 3 * wpr];
            let mut ro_neg = vec![0u64; 3 * wpr];
            encode_int4_bitplane(&act, &mut ro_pos, &mut ro_neg);
            let a1 = csr_argmax_vocab_rows_int4(&csr, &vocab_rows, &vocab_bias_q8, &ro_pos, &ro_neg);
            let a2 = csr_argmax_vocab_rows_int4(&dec, &vocab_rows, &vocab_bias_q8, &ro_pos, &ro_neg);
            assert_eq!(a1, a2);
            assert!((a1.0 as usize) < vocab);
        }

        // Exact lowest-index tie-break check across cells and within cells.
        let ro_dim = 64usize;
        let vocab = 16usize;
        let wpr = 1usize;
        let mut vocab_rows = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0x1111);
        vocab_rows.pos_bits.fill(0);
        vocab_rows.neg_bits.fill(0);
        vocab_rows.row_scale_q15.fill(1024);
        let vocab_bias_q8 = vec![10i16; vocab];
        let mut cell_offsets = vec![0u32; CSR_NUM_CELLS + 1];
        // Put tokens 5, 2 into cell 1 and tokens 9, 4 into cell 0 (all tie with logit 10)
        cell_offsets[1] = 2;
        for c in 2..=CSR_NUM_CELLS {
            cell_offsets[c] = vocab as u32;
        }
        let mut cell_tokens = vec![9u32, 4, 5, 2];
        for t in 0u32..16 {
            if ![9, 4, 5, 2].contains(&t) {
                cell_tokens.push(t);
            }
        }
        let csr = CsrReadoutParams {
            version: CSR_READOUT_VERSION,
            num_cells: CSR_NUM_CELLS as u32,
            top_k_cells: 1,
            ro_dim: ro_dim as u32,
            centroids: TernaryBitPlaneMatrix {
                rows: CSR_NUM_CELLS,
                cols: ro_dim,
                words_per_row: wpr,
                pos_bits: vec![0u64; CSR_NUM_CELLS],
                neg_bits: vec![0u64; CSR_NUM_CELLS],
                row_scale_q15: vec![1024i16; CSR_NUM_CELLS],
            },
            cell_bias_q8: vec![0i16; CSR_NUM_CELLS],
            cell_offsets,
            cell_tokens,
        };
        csr.validate(vocab, ro_dim).unwrap();
        let ro_pos = vec![0u64; 3];
        let ro_neg = vec![0u64; 3];
        // Cell 0 ties with all other cells at score 0 -> lowest cell 0 wins -> lowest token inside cell 0 is 4.
        let (tok, logit) = csr_argmax_vocab_rows_int4(&csr, &vocab_rows, &vocab_bias_q8, &ro_pos, &ro_neg);
        assert_eq!((tok, logit), (4, 10));
    }

    #[test]
    fn p3_csr_supervised_centroid_refinement_improves_recall() {
        let vocab = 1024usize;
        let ro_dim = 64usize;
        let vocab_rows = TernaryBitPlaneMatrix::new_deterministic(vocab, ro_dim, 0xA5A5_0001);
        let vocab_bias_q8 = vec![0i16; vocab];
        let mut csr = build_csr_readout_from_vocab(&vocab_rows, &vocab_bias_q8, 4, 0xA5A5_0002).unwrap();

        // Build clustered activation directions aligned with 8 populated target cells shifted
        // differently from raw token embeddings so initial recall is poor and supervised CE wins.
        let mut active_cells = Vec::new();
        for c in 0..CSR_NUM_CELLS {
            if csr.cell_offsets[c + 1] > csr.cell_offsets[c] {
                active_cells.push(c);
                if active_cells.len() == 8 {
                    break;
                }
            }
        }
        assert_eq!(active_cells.len(), 8);

        let mut ro_samples = Vec::with_capacity(256 * ro_dim);
        let mut target_toks = Vec::with_capacity(256);
        for s in 0..256usize {
            let group = s % 8;
            let cell = active_cells[group];
            let st = csr.cell_offsets[cell] as usize;
            let en = csr.cell_offsets[cell + 1] as usize;
            let tok = csr.cell_tokens[st + (s / 8) % (en - st)];
            target_toks.push(tok);
            // Distinct 8-dim orthogonal Walsh-like pattern per cell in INT4 range [-7, 7].
            for j in 0..ro_dim {
                let block = j / 8;
                let base_sign = if block == group { 6i32 } else { -1i32 };
                let jitter = (((s * 7 + j * 13) % 3) as i32) - 1;
                ro_samples.push((base_sign + jitter).clamp(-7, 7) as i8);
            }
        }

        let (before, after) =
            refine_csr_centroids_supervised(&mut csr, &ro_samples, &target_toks, 40, 0.08).unwrap();
        assert!(
            after > before && after >= 0.90,
            "supervised CSR centroid refinement did not improve recall enough: before={before}, after={after}"
        );
        csr.validate(vocab, ro_dim).unwrap();
    }

    #[test]
    fn p3_uord_v1_packet_roundtrip_tamper_and_manifest_sha256() {
        let pkt = UordPacket {
            vocab_size: 4096,
            top_k: 4,
            flags: 3,
            tokens: vec![
                UordTokenRecord {
                    token_id: 42,
                    candidates: vec![
                        UordCandidate { id: 42, q88_logprob: -64 },
                        UordCandidate { id: 7, q88_logprob: -512 },
                        UordCandidate { id: 1000, q88_logprob: -1024 },
                        UordCandidate { id: 4095, q88_logprob: -2048 },
                    ],
                },
                UordTokenRecord {
                    token_id: 314,
                    candidates: vec![
                        UordCandidate { id: 314, q88_logprob: -128 },
                        UordCandidate { id: 0, q88_logprob: -400 },
                        UordCandidate { id: 99, q88_logprob: -900 },
                        UordCandidate { id: 2048, q88_logprob: -3000 },
                    ],
                },
            ],
        };
        let encoded = encode_uord_packet(&pkt).unwrap();
        assert_eq!(encoded.len(), UORD_HEADER_BYTES + 2 * (4 + 4 * 6) + 32);
        let decoded = decode_uord_packet(&encoded).unwrap();
        assert_eq!(pkt, decoded);

        // 1-byte tamper rejected via SHA-256
        let mut tampered = encoded.clone();
        tampered[UORD_HEADER_BYTES + 5] ^= 0x01;
        assert!(decode_uord_packet(&tampered).is_err());

        // Manifest canonical SHA-256 + round-trip
        let tmp_dir = std::env::temp_dir().join(format!("uor_p3b_uord_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let shard_sha = sha256_hex(&encoded);
        let mut man = UordShardManifest {
            schema_version: 1,
            format: "UORD-v1-shards".to_string(),
            vocab_size: 4096,
            top_k: 4,
            flags: 3,
            tokens_per_shard: 4096,
            total_tokens: 2,
            total_bytes: encoded.len() as u64,
            shard_count: 1,
            shards: vec![UordShardEntry {
                index: 0,
                filename: "shard-000000.uord".to_string(),
                num_tokens: 2,
                byte_length: encoded.len() as u64,
                token_offset_start: 0,
                token_offset_end: 2,
                sha256: shard_sha.clone(),
                uor_addr: format!("uor://sha256/{shard_sha}"),
            }],
            manifest_sha256: String::new(),
            manifest_uor_addr: String::new(),
        };
        let man_path = tmp_dir.join("manifest.uord.json");
        let sha = write_uord_manifest(&man, &man_path).unwrap();
        man.manifest_sha256 = sha.clone();
        man.manifest_uor_addr = format!("uor://sha256/{sha}");
        let parsed = parse_uord_manifest(&man_path).unwrap();
        assert_eq!(man, parsed);

        // Tamper manifest -> rejected
        let text = fs::read_to_string(&man_path).unwrap();
        fs::write(&man_path, text.replace("\"topK\": 4", "\"topK\": 5")).unwrap();
        assert!(parse_uord_manifest(&man_path).is_err());
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn p3_distill_sparse_topk_kl_central_fd_gradcheck() {
        let logits = [1.2f32, -0.4, 0.75, -1.1, 0.3, 2.05, -0.8, 0.15];
        let logits_f64: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
        let target = 2usize;
        let cand_q88 = [-120i16, -340, -610, -256];
        let eps_f64 = 1e-6f64;
        let eps_f32 = 1e-2f64;

        for &(check_kl_nonneg, cand_ids) in &[
            (true, [5u32, 0u32, 2u32, 7u32]),
            (false, [5u32, 0u32, 2u32, 5u32]),
        ] {
            for &(alpha, temp) in &[(0.0f32, 1.0f32), (0.5, 1.0), (0.5, 2.0), (1.0, 2.0)] {
                let (loss_f32, ce_f32, kl_f32, grad_f32) =
                    distill_sparse_topk_kl_grad(&logits, target, &cand_ids, &cand_q88, alpha, temp);
                let (loss_f64, ce_f64, kl_f64, grad_f64) = distill_sparse_topk_kl_grad_f64(
                    &logits_f64,
                    target,
                    &cand_ids,
                    &cand_q88,
                    alpha as f64,
                    temp as f64,
                );
                if check_kl_nonneg {
                    assert!(kl_f64 >= -1e-12, "unique candidate support must give kl >= 0, got {kl_f64}");
                }
                assert!((loss_f32 as f64 - loss_f64).abs() < 1e-6);
                assert!((ce_f32 as f64 - ce_f64).abs() < 1e-6);
                assert!((kl_f32 as f64 - kl_f64).abs() < 1e-6);

                let mut fd_f64 = vec![0.0f64; logits.len()];
                let mut fd_f32 = vec![0.0f64; logits.len()];
                for v in 0..logits.len() {
                    let mut lp64 = logits_f64.clone();
                    lp64[v] += eps_f64;
                    let (fp64, _, _, _) = distill_sparse_topk_kl_grad_f64(
                        &lp64,
                        target,
                        &cand_ids,
                        &cand_q88,
                        alpha as f64,
                        temp as f64,
                    );
                    let mut lm64 = logits_f64.clone();
                    lm64[v] -= eps_f64;
                    let (fm64, _, _, _) = distill_sparse_topk_kl_grad_f64(
                        &lm64,
                        target,
                        &cand_ids,
                        &cand_q88,
                        alpha as f64,
                        temp as f64,
                    );
                    fd_f64[v] = (fp64 - fm64) / (2.0 * eps_f64);

                    let mut lp32 = logits;
                    lp32[v] = (logits[v] as f64 + eps_f32) as f32;
                    let (fp32, _, _, _) =
                        distill_sparse_topk_kl_grad(&lp32, target, &cand_ids, &cand_q88, alpha, temp);
                    let mut lm32 = logits;
                    lm32[v] = (logits[v] as f64 - eps_f32) as f32;
                    let (fm32, _, _, _) =
                        distill_sparse_topk_kl_grad(&lm32, target, &cand_ids, &cand_q88, alpha, temp);
                    fd_f32[v] = ((fp32 as f64) - (fm32 as f64)) / (lp32[v] as f64 - lm32[v] as f64);
                }

                let rel_l2 = |a: &[f64], b: &[f64]| -> f64 {
                    let mut err_sq = 0.0f64;
                    let mut norm_sq = 0.0f64;
                    for i in 0..a.len() {
                        let d = a[i] - b[i];
                        err_sq += d * d;
                        norm_sq += b[i] * b[i];
                    }
                    (err_sq / norm_sq.max(1e-12)).sqrt()
                };
                let r64 = rel_l2(&grad_f64, &fd_f64);
                assert!(
                    r64 < 1e-8,
                    "f64 FD gradcheck failed for alpha={alpha}, temp={temp}: rel_l2={r64}"
                );
                let g32_as_64: Vec<f64> = grad_f32.iter().map(|&g| g as f64).collect();
                let r32 = rel_l2(&g32_as_64, &fd_f32);
                assert!(
                    r32 < 2e-5,
                    "f32 FD gradcheck failed for alpha={alpha}, temp={temp}: rel_l2={r32}"
                );
            }
        }
    }
}
