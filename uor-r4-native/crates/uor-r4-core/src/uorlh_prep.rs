//! Gate 0/1 Native `UORL-H v1` Data Prep & One-Pass Pre-Population (Pure Rust, Law 8).
//!
//! Two deterministic, zero-SGD tools:
//! 1. `prep_qwen4_uord`: reads cached `UORK v1` teacher caches (`kl_*.bin`) + `uorq40_tokenizer.bin`,
//!    selects the top `32,764` Qwen4 token IDs (`32764=<bos>`, `32765=<eos>`, `32766=<unk>`, `32767=<pad>`),
//!    holds out the last `2%` (min `200` sequences) strictly disjoint as `val.tokens.u16`/`val.mask.u8`,
//!    writes `train.tokens.u16`/`train.mask.u8`, `uord_qwen4_32k/` (`UORD v1` shards + `manifest.uord.json`),
//!    and `qwen4_top32k_vocab.json` (real UTF-8 pieces for browser/Node eval).
//! 2. `populate_engram_onepass`: performs one deterministic pass over `train.tokens.u16` to populate
//!    Tier-A Engram `i8` N-gram sketch tables (`engram_hash_row`) directly inside a `UORL v10` `.uor-lut`
//!    checkpoint (zero SGD), plus optional Tier-C `UORPK01` `PrimeKnowledgeStore` export.

use crate::p3_csr_distill::{
    encode_uord_packet, write_uord_manifest, UordCandidate, UordPacket, UordShardEntry,
    UordShardManifest, UordTokenRecord, UORD_VERSION,
};
use crate::prime_router::{engram_hash_row, PrimeKnowledgeStore, ENGRAM_HEADS, ENGRAM_HEAD_DIM};
use crate::v10::{sha256_hex, UorlV10Model};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const R4_VOCAB_32K: usize = 32_768;
pub const R4_REAL_TOKENS: usize = 32_764;
pub const R4_BOS_ID: u16 = 32_764;
pub const R4_EOS_ID: u16 = 32_765;
pub const R4_UNK_ID: u16 = 32_766;
pub const R4_PAD_ID: u16 = 32_767;

#[derive(Clone, Debug)]
pub struct PrepQwen4UordStats {
    pub total_seqs: usize,
    pub train_seqs: usize,
    pub val_seqs: usize,
    pub seq_len: usize,
    pub out_topk: usize,
    pub train_tokens: u64,
    pub val_tokens: u64,
    pub exact_1to1_coverage_pct: f64,
    pub teacher_top1_in_32k_pct: f64,
    pub shard_count: usize,
    pub manifest_sha256: String,
}

#[derive(Clone, Debug)]
pub struct PopulateEngramStats {
    pub tokens_scanned: u64,
    pub sites_populated: usize,
    pub active_rows: usize,
    pub total_rows: usize,
    pub prime_store_bytes: usize,
    pub prime_store_kappa: Option<String>,
}

/// Exact IEEE-754 binary16 -> f32 decoder (matches `uor_q40_qat_train.cu`).
#[inline]
pub fn decode_f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    let val = if exp == 0 && mant == 0 {
        0.0f32
    } else if exp == 0 {
        (mant as f32) * (-24.0f32).exp2()
    } else if exp == 31 {
        65504.0f32
    } else {
        ((1024 + mant) as f32) * ((exp - 25) as f32).exp2()
    };
    if sign != 0 { -val } else { val }
}

/// Read UTF-8 token pieces from `uorq40_tokenizer.bin` (`"UORT"` format).
pub fn read_q40_tokenizer_pieces(path: &Path) -> Result<Vec<String>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read tokenizer {}: {e}", path.display()))?;
    if bytes.len() < 28 || &bytes[0..4] != b"UORT" {
        return Err(format!("bad UORT tokenizer magic in {}", path.display()));
    }
    let n_tokens = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let mut p = 28usize;
    let mut pieces = Vec::with_capacity(n_tokens);
    for i in 0..n_tokens {
        if p + 8 > bytes.len() {
            return Err(format!("truncated UORT tokenizer at token {i}"));
        }
        p += 4; // token_type i32
        let len = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        if p + len > bytes.len() {
            return Err(format!("truncated UORT piece at token {i}"));
        }
        let s = String::from_utf8_lossy(&bytes[p..p + len]).into_owned();
        p += len;
        pieces.push(s);
    }
    Ok(pieces)
}

fn json_escape(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn make_uort_header(n_tok: u64, vocab_size: u32) -> [u8; 64] {
    let mut h = [0u8; 64];
    h[0..4].copy_from_slice(b"UORT");
    h[4..8].copy_from_slice(&1u32.to_le_bytes());
    h[8..16].copy_from_slice(&n_tok.to_le_bytes());
    h[16..20].copy_from_slice(&vocab_size.to_le_bytes());
    h
}

fn make_uorm_header(n_tok: u64) -> [u8; 64] {
    let mut h = [0u8; 64];
    h[0..4].copy_from_slice(b"UORM");
    h[4..8].copy_from_slice(&1u32.to_le_bytes());
    h[8..16].copy_from_slice(&n_tok.to_le_bytes());
    h
}

fn read_uork_header(r: &mut impl Read, path: &Path) -> Result<(usize, usize, usize), String> {
    let mut hdr = [0u8; 64];
    r.read_exact(&mut hdr)
        .map_err(|e| format!("read UORK header {}: {e}", path.display()))?;
    if &hdr[0..4] != b"UORK" {
        return Err(format!("bad UORK magic in {}", path.display()));
    }
    let n_seqs = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let seq_len = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    let topk = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
    if n_seqs == 0 || seq_len < 2 || topk == 0 {
        return Err(format!("invalid UORK header in {}", path.display()));
    }
    Ok((n_seqs, seq_len, topk))
}

/// Remap cached `UORK v1` files into a 1:1 Qwen4 top-`32,764` `UORD v1` dataset + disjoint `val`.
pub fn prep_qwen4_uord(
    uork_paths: &[&Path],
    q40_tokenizer_path: &Path,
    out_dir: &Path,
    out_topk: usize,
    tokens_per_shard: usize,
) -> Result<PrepQwen4UordStats, String> {
    if uork_paths.is_empty() {
        return Err("uork_paths must be non-empty".to_string());
    }
    if !(1..=32).contains(&out_topk) {
        return Err(format!("out_topk={out_topk} must be in 1..=32"));
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create out_dir {}: {e}", out_dir.display()))?;
    let uord_dir = out_dir.join("uord_qwen4_32k");
    fs::create_dir_all(&uord_dir)
        .map_err(|e| format!("create uord_dir {}: {e}", uord_dir.display()))?;

    // Pass 1: count Qwen4 token frequencies (input tokens + teacher top-1 IDs)
    let mut seq_len = 0usize;
    let mut total_seqs = 0usize;
    let mut freq: HashMap<u32, u64> = HashMap::with_capacity(131_072);
    let mut raw_u32 = Vec::<u32>::new();
    let mut raw_u16 = Vec::<u16>::new();

    for &up in uork_paths {
        let f = File::open(up).map_err(|e| format!("open UORK {}: {e}", up.display()))?;
        let mut br = BufReader::with_capacity(1 << 20, f);
        let (ns, sl, tk) = read_uork_header(&mut br, up)?;
        if seq_len == 0 {
            seq_len = sl;
        } else if sl != seq_len {
            return Err(format!("UORK seq_len mismatch: {} has {sl}, expected {seq_len}", up.display()));
        }
        let n_pred = sl - 1;
        let mut tok_buf = vec![0u8; sl * 4];
        let mut id_buf = vec![0u8; n_pred * tk * 4];
        let mut pr_buf = vec![0u8; n_pred * tk * 2];
        for _ in 0..ns {
            br.read_exact(&mut tok_buf).map_err(|e| format!("read UORK toks {}: {e}", up.display()))?;
            br.read_exact(&mut id_buf).map_err(|e| format!("read UORK ids {}: {e}", up.display()))?;
            br.read_exact(&mut pr_buf).map_err(|e| format!("read UORK probs {}: {e}", up.display()))?;
            for c in tok_buf.chunks_exact(4) {
                let id = u32::from_le_bytes(c.try_into().unwrap());
                *freq.entry(id).or_insert(0) += 2; // weight actual sequence tokens higher than unused tail
            }
            for p in 0..n_pred {
                let off = p * tk * 4;
                let top1 = u32::from_le_bytes(id_buf[off..off + 4].try_into().unwrap());
                *freq.entry(top1).or_insert(0) += 1;
            }
        }
        total_seqs += ns;
    }

    // Select top R4_REAL_TOKENS by descending frequency (deterministic tie-break on token id ascending)
    let mut ranked: Vec<(u32, u64)> = freq.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(R4_REAL_TOKENS);
    let mut qwen_to_r4: HashMap<u32, u16> = HashMap::with_capacity(R4_REAL_TOKENS);
    let mut r4_to_qwen: Vec<u32> = vec![0u32; R4_VOCAB_32K];
    for (r4_id, (q_id, _)) in ranked.iter().enumerate() {
        qwen_to_r4.insert(*q_id, r4_id as u16);
        r4_to_qwen[r4_id] = *q_id;
    }

    // Split strictly disjoint: reserve last 2% (min 200, aligned down so train_seqs is clean) for val
    let val_raw = (total_seqs / 50).max(200).min(total_seqs / 2);
    // Align val_seqs to 64 and train_seqs to 64 (or keep exact for tiny unit tests)
    let (train_seqs, val_seqs) = if total_seqs >= 512 {
        let vs = (val_raw / 64).max(1) * 64;
        let ts = ((total_seqs - vs) / 64) * 64;
        (ts, total_seqs - ts)
    } else {
        let vs = val_raw.max(1);
        (total_seqs - vs, vs)
    };
    let train_total_tok = (train_seqs * seq_len) as u64;
    let val_total_tok = (val_seqs * seq_len) as u64;

    // Pass 2: stream train -> train.{tokens.u16,mask.u8} + UORD v1 shards, val -> val.{tokens.u16,mask.u8}
    let mut tw_tok = BufWriter::with_capacity(1 << 20, File::create(out_dir.join("train.tokens.u16")).map_err(|e| e.to_string())?);
    let mut tw_msk = BufWriter::with_capacity(1 << 20, File::create(out_dir.join("train.mask.u8")).map_err(|e| e.to_string())?);
    let mut vw_tok = BufWriter::with_capacity(1 << 20, File::create(out_dir.join("val.tokens.u16")).map_err(|e| e.to_string())?);
    let mut vw_msk = BufWriter::with_capacity(1 << 20, File::create(out_dir.join("val.mask.u8")).map_err(|e| e.to_string())?);
    tw_tok.write_all(&make_uort_header(train_total_tok, R4_VOCAB_32K as u32)).map_err(|e| e.to_string())?;
    tw_msk.write_all(&make_uorm_header(train_total_tok)).map_err(|e| e.to_string())?;
    vw_tok.write_all(&make_uort_header(val_total_tok, R4_VOCAB_32K as u32)).map_err(|e| e.to_string())?;
    vw_msk.write_all(&make_uorm_header(val_total_tok)).map_err(|e| e.to_string())?;

    let mut uord_recs: Vec<UordTokenRecord> = Vec::with_capacity(tokens_per_shard.min(train_total_tok as usize));
    let mut shard_entries: Vec<UordShardEntry> = Vec::new();
    let mut total_uord_bytes = 0u64;
    let mut tok_written = 0u64;

    let flush_shard = |recs: &mut Vec<UordTokenRecord>,
                       entries: &mut Vec<UordShardEntry>,
                       total_bytes: &mut u64,
                       offset_end: u64|
     -> Result<(), String> {
        if recs.is_empty() {
            return Ok(());
        }
        let n_tok = recs.len() as u64;
        let idx = entries.len();
        let filename = format!("shard-{idx:06}.uord");
        let pkt = UordPacket {
            vocab_size: R4_VOCAB_32K as u32,
            top_k: out_topk as u32,
            flags: 1, // UORD_FLAG_CONTIGUOUS
            tokens: std::mem::take(recs),
        };
        let encoded = encode_uord_packet(&pkt)?;
        let sha = sha256_hex(&encoded);
        let addr = format!("uor://sha256/{sha}");
        let byte_len = encoded.len() as u64;
        fs::write(uord_dir.join(&filename), &encoded)
            .map_err(|e| format!("write shard {filename}: {e}"))?;
        *total_bytes += byte_len;
        entries.push(UordShardEntry {
            index: idx,
            filename,
            num_tokens: n_tok,
            byte_length: byte_len,
            token_offset_start: offset_end - n_tok,
            token_offset_end: offset_end,
            sha256: sha,
            uor_addr: addr,
        });
        Ok(())
    };

    let mut seq_idx = 0usize;
    let mut in_total = 0u64;
    let mut in_hit = 0u64;
    let mut t1_total = 0u64;
    let mut t1_hit = 0u64;
    let mut agg_map: HashMap<u32, f32> = HashMap::with_capacity(64);
    let mut cands_f32: Vec<(u32, f32)> = Vec::with_capacity(64);

    for &up in uork_paths {
        let f = File::open(up).map_err(|e| format!("reopen UORK {}: {e}", up.display()))?;
        let mut br = BufReader::with_capacity(1 << 20, f);
        let (ns, sl, tk) = read_uork_header(&mut br, up)?;
        let n_pred = sl - 1;
        let mut tok_buf = vec![0u8; sl * 4];
        let mut id_buf = vec![0u8; n_pred * tk * 4];
        let mut pr_buf = vec![0u8; n_pred * tk * 2];

        for _ in 0..ns {
            br.read_exact(&mut tok_buf).map_err(|e| e.to_string())?;
            br.read_exact(&mut id_buf).map_err(|e| e.to_string())?;
            br.read_exact(&mut pr_buf).map_err(|e| e.to_string())?;

            let mut r4_seq = Vec::with_capacity(sl);
            for c in tok_buf.chunks_exact(4) {
                let qid = u32::from_le_bytes(c.try_into().unwrap());
                in_total += 1;
                let rid = match qwen_to_r4.get(&qid) {
                    Some(&id) => {
                        in_hit += 1;
                        id
                    }
                    None => R4_UNK_ID,
                };
                r4_seq.push(rid);
            }

            if seq_idx < train_seqs {
                for p in 0..sl {
                    let rid = r4_seq[p];
                    let m: u8 = if p < n_pred && rid != R4_UNK_ID { 1 } else { 0 };
                    tw_tok.write_all(&rid.to_le_bytes()).map_err(|e| e.to_string())?;
                    tw_msk.write_all(&[m]).map_err(|e| e.to_string())?;

                    let mut candidates = Vec::with_capacity(out_topk);
                    if p < n_pred {
                        raw_u32.clear();
                        raw_u16.clear();
                        let base_id = p * tk * 4;
                        let base_pr = p * tk * 2;
                        for j in 0..tk {
                            let qid = u32::from_le_bytes(id_buf[base_id + j * 4..base_id + j * 4 + 4].try_into().unwrap());
                            let pb = u16::from_le_bytes([pr_buf[base_pr + j * 2], pr_buf[base_pr + j * 2 + 1]]);
                            raw_u32.push(qid);
                            raw_u16.push(pb);
                        }
                        t1_total += 1;
                        if qwen_to_r4.contains_key(&raw_u32[0]) {
                            t1_hit += 1;
                        }
                        agg_map.clear();
                        for j in 0..tk {
                            let prob = decode_f16_to_f32(raw_u16[j]);
                            if !(prob > 0.0) || !prob.is_finite() {
                                continue;
                            }
                            if let Some(&cid) = qwen_to_r4.get(&raw_u32[j]) {
                                *agg_map.entry(cid as u32).or_insert(0.0) += prob;
                            } else {
                                *agg_map.entry(R4_UNK_ID as u32).or_insert(0.0) += prob;
                            }
                        }
                        cands_f32.clear();
                        for (&cid, &pr) in &agg_map {
                            cands_f32.push((cid, pr));
                        }
                        cands_f32.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
                        cands_f32.truncate(out_topk);
                        let psum: f32 = cands_f32.iter().map(|x| x.1).sum();
                        let inv = if psum > 1e-12 { 1.0 / psum } else { 0.0 };
                        for &(cid, pr) in &cands_f32 {
                            let pn = (pr * inv).max(1e-12);
                            let q88 = (pn.ln() * 256.0).round().clamp(-32768.0, 0.0) as i16;
                            candidates.push(UordCandidate { id: cid, q88_logprob: q88 });
                        }
                    }
                    // Pad deterministically with distinct dummy IDs if fewer than out_topk candidates
                    let mut pad_id = R4_PAD_ID as u32;
                    while candidates.len() < out_topk {
                        if !candidates.iter().any(|c| c.id == pad_id) {
                            candidates.push(UordCandidate { id: pad_id, q88_logprob: -30720 });
                        }
                        pad_id = pad_id.saturating_sub(1);
                    }
                    uord_recs.push(UordTokenRecord { token_id: rid as u32, candidates });
                    tok_written += 1;
                    if uord_recs.len() >= tokens_per_shard {
                        flush_shard(&mut uord_recs, &mut shard_entries, &mut total_uord_bytes, tok_written)?;
                    }
                }
            } else {
                for p in 0..sl {
                    let rid = r4_seq[p];
                    let m: u8 = if p < n_pred && rid != R4_UNK_ID { 1 } else { 0 };
                    vw_tok.write_all(&rid.to_le_bytes()).map_err(|e| e.to_string())?;
                    vw_msk.write_all(&[m]).map_err(|e| e.to_string())?;
                }
            }
            seq_idx += 1;
        }
    }

    flush_shard(&mut uord_recs, &mut shard_entries, &mut total_uord_bytes, tok_written)?;
    tw_tok.flush().map_err(|e| e.to_string())?;
    tw_msk.flush().map_err(|e| e.to_string())?;
    vw_tok.flush().map_err(|e| e.to_string())?;
    vw_msk.flush().map_err(|e| e.to_string())?;

    let mut manifest = UordShardManifest {
        schema_version: UORD_VERSION,
        format: "UORD-v1-shards".to_string(),
        vocab_size: R4_VOCAB_32K as u32,
        top_k: out_topk as u32,
        flags: 1, // UORD_FLAG_CONTIGUOUS
        tokens_per_shard: tokens_per_shard as u32,
        total_tokens: tok_written,
        total_bytes: total_uord_bytes,
        shard_count: shard_entries.len(),
        shards: shard_entries,
        manifest_sha256: String::new(),
        manifest_uor_addr: String::new(),
    };
    let manifest_sha = write_uord_manifest(&manifest, &uord_dir.join("manifest.uord.json"))?;
    manifest.manifest_sha256 = manifest_sha.clone();

    // Write qwen4_top32k_vocab.json with exact pieces from uorq40_tokenizer.bin
    let q_pieces = read_q40_tokenizer_pieces(q40_tokenizer_path)?;
    let mut vj = String::with_capacity(R4_VOCAB_32K * 24);
    vj.push_str("{\n  \"schema\": \"uor-qwen4-top32k/1\",\n  \"vocabSize\": 32768,\n");
    vj.push_str("  \"bosId\": 32764,\n  \"eosId\": 32765,\n  \"unkId\": 32766,\n  \"padId\": 32767,\n");
    vj.push_str("  \"r4ToQwen\": [");
    for (i, &qid) in r4_to_qwen.iter().enumerate() {
        if i > 0 { vj.push(','); }
        vj.push_str(&qid.to_string());
    }
    vj.push_str("],\n  \"pieces\": [");
    for i in 0..R4_VOCAB_32K {
        if i > 0 { vj.push(','); }
        let piece = if i < R4_REAL_TOKENS {
            q_pieces.get(r4_to_qwen[i] as usize).map(|s| s.as_str()).unwrap_or("")
        } else if i == R4_BOS_ID as usize {
            "<|bos|>"
        } else if i == R4_EOS_ID as usize {
            "<|eos|>"
        } else if i == R4_UNK_ID as usize {
            "<|unk|>"
        } else {
            "<|pad|>"
        };
        json_escape(piece, &mut vj);
    }
    vj.push_str("],\n  \"vocab\": {");
    let mut seen_pieces = std::collections::HashSet::<String>::with_capacity(R4_VOCAB_32K);
    let mut first_v = true;
    for i in 0..R4_VOCAB_32K {
        let piece = if i < R4_REAL_TOKENS {
            q_pieces.get(r4_to_qwen[i] as usize).map(|s| s.as_str()).unwrap_or("")
        } else if i == R4_BOS_ID as usize {
            "<|bos|>"
        } else if i == R4_EOS_ID as usize {
            "<|eos|>"
        } else if i == R4_UNK_ID as usize {
            "<|unk|>"
        } else {
            "<|pad|>"
        };
        if !piece.is_empty() && seen_pieces.insert(piece.to_string()) {
            if !first_v { vj.push(','); }
            first_v = false;
            json_escape(piece, &mut vj);
            vj.push(':');
            vj.push_str(&i.to_string());
        }
    }
    vj.push_str("}\n}\n");
    fs::write(out_dir.join("qwen4_top32k_vocab.json"), vj)
        .map_err(|e| format!("write qwen4_top32k_vocab.json: {e}"))?;

    Ok(PrepQwen4UordStats {
        total_seqs,
        train_seqs,
        val_seqs,
        seq_len,
        out_topk,
        train_tokens: train_total_tok,
        val_tokens: val_total_tok,
        exact_1to1_coverage_pct: 100.0 * (in_hit as f64) / (in_total.max(1) as f64),
        teacher_top1_in_32k_pct: 100.0 * (t1_hit as f64) / (t1_total.max(1) as f64),
        shard_count: manifest.shard_count,
        manifest_sha256: manifest_sha,
    })
}

#[inline]
fn rademacher_sign(seed: u64, tok: u32, dim: usize) -> f32 {
    let mut x = seed
        ^ (tok as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (dim as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    if (x & 1) == 0 { 1.0 } else { -1.0 }
}

/// One-pass deterministic Tier-A Engram sketch populator (+ optional Tier-C `UORPK01` store).
pub fn populate_engram_onepass(
    model_path: &Path,
    tokens_path: &Path,
    out_model_path: &Path,
    prime_store_out: Option<&Path>,
    max_tokens: Option<usize>,
) -> Result<PopulateEngramStats, String> {
    let mbytes = fs::read(model_path).map_err(|e| format!("read model {}: {e}", model_path.display()))?;
    let mut model = UorlV10Model::from_bytes(&mbytes).map_err(|e| format!("parse v10: {e:?}"))?;
    let engram = model
        .base
        .engram
        .as_mut()
        .ok_or_else(|| "model does not have V10_FLAG_ENGRAM enabled".to_string())?;

    let tbytes = fs::read(tokens_path).map_err(|e| format!("read tokens {}: {e}", tokens_path.display()))?;
    if tbytes.len() < 64 || &tbytes[0..4] != b"UORT" {
        return Err(format!("bad UORT tokens header in {}", tokens_path.display()));
    }
    let n_tok = u64::from_le_bytes(tbytes[8..16].try_into().unwrap()) as usize;
    let max_tok = ((tbytes.len() - 64) / 2)
        .min(n_tok)
        .min(max_tokens.unwrap_or(usize::MAX));
    let mut toks = Vec::with_capacity(max_tok);
    for i in 0..max_tok {
        let p = 64 + i * 2;
        toks.push(u16::from_le_bytes([tbytes[p], tbytes[p + 1]]) as u32);
    }

    let mut total_rows = 0usize;
    let mut active_rows = 0usize;
    let sites_count = engram.sites.len();
    for (si, site) in engram.sites.iter_mut().enumerate() {
        let nr = site.total_rows();
        total_rows += nr;
        let mut acc = vec![0.0f32; nr * ENGRAM_HEAD_DIM];
        let mut cnt = vec![0u32; nr];
        let head_offs: [usize; ENGRAM_HEADS] = [
            site.head_row_offset(0),
            site.head_row_offset(1),
            site.head_row_offset(2),
            site.head_row_offset(3),
        ];

        for i in 0..max_tok.saturating_sub(1) {
            let t0 = toks[i];
            let next_tok = toks[i + 1];
            if t0 >= R4_UNK_ID as u32 || next_tok >= R4_UNK_ID as u32 {
                continue;
            }
            let t1 = if i >= 1 { toks[i - 1] } else { u32::MAX };
            let t2 = if i >= 2 { toks[i - 2] } else { u32::MAX };
            for h in 0..ENGRAM_HEADS {
                if let Some(r_local) = engram_hash_row(h, t2, t1, t0, site.primes[h], 0) {
                    let row = head_offs[h] + (r_local as usize);
                    cnt[row] = cnt[row].saturating_add(1);
                    let seed = 0xE8F1_A000_0000_0000u64 ^ ((si as u64) << 16) ^ ((h as u64) << 8);
                    let base = row * ENGRAM_HEAD_DIM;
                    for d in 0..ENGRAM_HEAD_DIM {
                        acc[base + d] += rademacher_sign(seed, next_tok, d);
                    }
                }
            }
        }

        // Log-count weighting + L2 normalization to i8 (RMS target ~64 -> bounded in [-127, 127])
        for row in 0..nr {
            let base = row * ENGRAM_HEAD_DIM;
            if cnt[row] == 0 {
                for d in 0..ENGRAM_HEAD_DIM {
                    site.tables_i8[base + d] = 0;
                }
                continue;
            }
            active_rows += 1;
            let mut ss = 0.0f64;
            for d in 0..ENGRAM_HEAD_DIM {
                let v = acc[base + d] as f64;
                ss += v * v;
            }
            let rms = (ss / (ENGRAM_HEAD_DIM as f64)).sqrt();
            if rms < 1e-8 {
                for d in 0..ENGRAM_HEAD_DIM {
                    site.tables_i8[base + d] = 0;
                }
                continue;
            }
            let weight = ((1.0 + (cnt[row] as f64)).ln() / 4.0).min(1.5);
            let scale = (64.0 * weight) / rms;
            for d in 0..ENGRAM_HEAD_DIM {
                let q = ((acc[base + d] as f64) * scale).round().clamp(-120.0, 120.0) as i8;
                site.tables_i8[base + d] = q;
            }
        }
    }

    let out_bytes = model.to_bytes().map_err(|e| format!("serialize v10: {e:?}"))?;
    let reload = UorlV10Model::from_bytes(&out_bytes).map_err(|e| format!("reload verify v10: {e:?}"))?;
    if reload.base.engram.is_none() {
        return Err("reload lost V10_FLAG_ENGRAM".to_string());
    }
    fs::write(out_model_path, &out_bytes)
        .map_err(|e| format!("write out_model {}: {e}", out_model_path.display()))?;

    let mut prime_store_bytes = 0usize;
    let mut prime_store_kappa = None;
    if let Some(pp) = prime_store_out {
        let mut store = PrimeKnowledgeStore::new();
        store.insert_fact("uor_r4", "arch_lock", &["law0", "uorlh"], b"pure spherical harmonic <=128KiB/tok zero-FP");
        store.insert_fact("uor_r4", "engram_onepass", &["pillar5", "tier_a"], b"deterministic prime-modulus N-gram Rademacher sketch");
        store.insert_fact("uor_r4", "serving_spec", &["wasm", "simd128"], b"COOP/COEP SharedArrayBuffer W=4..8 >=5000 tok/s");
        store.insert_fact("qwen4", "teacher_align", &["pillar6", "uord"], b"top-32764 exact token map from 4 cached UORK v1 caches");
        let pbytes = store.to_bytes();
        prime_store_bytes = pbytes.len();
        prime_store_kappa = Some(sha256_hex(&pbytes));
        fs::write(pp, &pbytes).map_err(|e| format!("write prime store {}: {e}", pp.display()))?;
    }

    Ok(PopulateEngramStats {
        tokens_scanned: max_tok as u64,
        sites_populated: sites_count,
        active_rows,
        total_rows,
        prime_store_bytes,
        prime_store_kappa,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p3_csr_distill::decode_uord_packet;

    #[test]
    fn uork_to_uord_roundtrip_and_disjoint_split() {
        let dir = std::env::temp_dir().join(format!("uorlh_prep_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Write synthetic UORT tokenizer (28-byte header matching q40/tokenizer.rs:51-60)
        let tok_path = dir.join("tok.bin");
        let mut tb = Vec::new();
        tb.extend_from_slice(b"UORT");
        tb.extend_from_slice(&1u32.to_le_bytes());
        tb.extend_from_slice(&64u32.to_le_bytes()); // n_tokens
        tb.extend_from_slice(&0u32.to_le_bytes());  // n_merges
        tb.extend_from_slice(&0u32.to_le_bytes());  // bos_id
        tb.extend_from_slice(&1u32.to_le_bytes());  // eos_id
        tb.extend_from_slice(&2u32.to_le_bytes());  // pad_id
        for i in 0..64u32 {
            let s = format!("t{i}");
            tb.extend_from_slice(&1i32.to_le_bytes());
            tb.extend_from_slice(&(s.len() as u32).to_le_bytes());
            tb.extend_from_slice(s.as_bytes());
        }
        fs::write(&tok_path, &tb).unwrap();

        // Write synthetic UORK v1 (8 seqs, seq_len=8, topk=4)
        let uork_path = dir.join("kl.bin");
        let mut kb = vec![0u8; 64];
        kb[0..4].copy_from_slice(b"UORK");
        kb[8..12].copy_from_slice(&8u32.to_le_bytes());
        kb[12..16].copy_from_slice(&8u32.to_le_bytes());
        kb[16..20].copy_from_slice(&4u32.to_le_bytes());
        for s in 0..8u32 {
            for p in 0..8u32 {
                kb.extend_from_slice(&((s * 3 + p) % 50).to_le_bytes());
            }
            for p in 0..7u32 {
                for j in 0..4u32 {
                    kb.extend_from_slice(&((s + p + j) % 50).to_le_bytes());
                }
            }
            let fp16_025: u16 = 0x3400; // exact 0.25 in binary16
            for _ in 0..(7 * 4) {
                kb.extend_from_slice(&fp16_025.to_le_bytes());
            }
        }
        fs::write(&uork_path, &kb).unwrap();

        let out_dir = dir.join("out");
        let st = prep_qwen4_uord(&[uork_path.as_path()], &tok_path, &out_dir, 4, 16).unwrap();
        assert_eq!(st.total_seqs, 8);
        assert_eq!(st.train_seqs + st.val_seqs, 8);
        assert!(st.val_seqs >= 1);
        assert_eq!(st.exact_1to1_coverage_pct, 100.0);

        let sh0 = fs::read(out_dir.join("uord_qwen4_32k/shard-000000.uord")).unwrap();
        let pkt = decode_uord_packet(&sh0).unwrap();
        assert_eq!(pkt.vocab_size, R4_VOCAB_32K as u32);
        assert_eq!(pkt.top_k, 4);
        let tr_toks = fs::read(out_dir.join("train.tokens.u16")).unwrap();
        let tr0 = u16::from_le_bytes([tr_toks[64], tr_toks[65]]) as u32;
        assert_eq!(pkt.tokens[0].token_id, tr0);
        // Normalized 4 equal probs => ln(0.25) * 256 = -354.89 => -355
        assert!((pkt.tokens[0].candidates[0].q88_logprob + 355).abs() <= 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn decode_f16_exact_values() {
        assert_eq!(decode_f16_to_f32(0x0000), 0.0);
        assert_eq!(decode_f16_to_f32(0x3C00), 1.0);
        assert_eq!(decode_f16_to_f32(0x3800), 0.5);
        assert_eq!(decode_f16_to_f32(0x3400), 0.25);
    }

    #[test]
    fn populate_engram_onepass_respects_max_tokens_cap() {
        use crate::model::{UorlV2Model, UORL_V8_VERSION};
        use crate::prime_router::{EngramParams, EngramSiteParams, ENGRAM_DIM, ENGRAM_HEAD_DIM, ENGRAM_VERSION};
        use crate::tilebank::{pack_slot_4x4, UorAddrTile4CodebookQat};
        use crate::v10::{UorAddrTile4Codebooks, UorAddrTile4ExpertMatrix, V10Manifest};
        use crate::{TernaryBitPlaneMatrix, TierConfig};

        let dir = std::env::temp_dir().join(format!("uorlh_eng_cap_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cfg = TierConfig {
            name: "eng-cap-mini",
            num_blocks: 1,
            d_model: 64,
            expert_inter: 64,
            num_experts: 4,
            top_k: 2,
            num_heads: 4,
            radial_shells: 4,
            vocab_size: 128,
            csr_top_cells: 2,
            clifford_slots: 64,
        };
        let mut base = UorlV2Model::new_deterministic(cfg, 0xE67A_0001);
        base.header.version = UORL_V8_VERSION;
        for b in &mut base.blocks {
            b.experts_up.clear();
            b.experts_down.clear();
        }
        let primes = [17u32, 19u32, 23u32, 29u32];
        let total_rows: usize = primes.iter().map(|&p| p as usize).sum();
        base.engram = Some(EngramParams {
            version: ENGRAM_VERSION,
            d_model: 64,
            sites: vec![EngramSiteParams {
                after_block: 0,
                primes,
                gate_bias_q8: -128,
                w_k: TernaryBitPlaneMatrix::zeros(ENGRAM_DIM, 64),
                w_v: TernaryBitPlaneMatrix::zeros(64, ENGRAM_DIM),
                tables_i8: vec![0i8; total_rows * ENGRAM_HEAD_DIM],
            }],
        });
        let kt = 8usize;
        let cu = UorAddrTile4CodebookQat::init_codebook(kt, 100);
        let cd = UorAddrTile4CodebookQat::init_codebook(kt, 200);
        let mut ups = Vec::with_capacity(4);
        let mut downs = Vec::with_capacity(4);
        for e in 0..4usize {
            let mut m_up = UorAddrTile4ExpertMatrix::zeros(64, 64);
            let mut m_dn = UorAddrTile4ExpertMatrix::zeros(64, 64);
            for gi in 0..m_up.num_groups() {
                let p = pack_slot_4x4(((gi + e) % kt) as u8, ((gi * 5 + e) % 24) as u8, ((e + gi) % 16) as u8, 5);
                m_up.idx[32 * gi..32 * gi + 2].copy_from_slice(&((p & 0xFFFF) as u16).to_le_bytes());
                m_up.q[2 * gi..2 * gi + 2].copy_from_slice(&1u16.to_le_bytes());
                m_up.g[gi] = 750;
                m_dn.idx[32 * gi..32 * gi + 2].copy_from_slice(&((p & 0xFFFF) as u16).to_le_bytes());
                m_dn.q[2 * gi..2 * gi + 2].copy_from_slice(&1u16.to_le_bytes());
                m_dn.g[gi] = 650;
            }
            ups.push(m_up);
            downs.push(m_dn);
        }
        let v10 = UorlV10Model {
            base,
            manifest: V10Manifest {
                trained: false,
                steps: 0,
                val_nll_x10000: 0,
                val_bpb_x10000: 0,
                trainer_commit: "test".into(),
                run: "eng-cap".into(),
                data: "synth".into(),
                tokenizer_sha256: String::new(),
                created_utc: "2026-12-23T00:00:00Z".into(),
            },
            tokenizer: None,
            e8_up: Vec::new(),
            e8_down: Vec::new(),
            ham2_up: None,
            ham2_down: None,
            tile4_codebooks: Some(UorAddrTile4Codebooks {
                version: 1,
                k_tiles: kt as u32,
                up_cb_i8: vec![cu.codebook],
                down_cb_i8: vec![cd.codebook],
            }),
            tile4_up: Some(vec![ups]),
            tile4_down: Some(vec![downs]),
            mem_mode_recorded: false,
        };
        let in_model = dir.join("in.uor-lut");
        let out_a = dir.join("out_a.uor-lut");
        let out_b = dir.join("out_b.uor-lut");
        fs::write(&in_model, v10.to_bytes().unwrap()).unwrap();

        let write_stream = |path: &Path, tail_offset: u16| {
            let mut tb = vec![0u8; 64];
            tb[0..4].copy_from_slice(b"UORT");
            tb[8..16].copy_from_slice(&100u64.to_le_bytes());
            for t in 0..100u16 {
                let v = if t < 37 { t % 50 } else { (t + tail_offset) % 50 };
                tb.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(path, &tb).unwrap();
        };
        let tok_a = dir.join("tok_a.u16");
        let tok_b = dir.join("tok_b.u16");
        write_stream(&tok_a, 0);
        write_stream(&tok_b, 25);

        let st_a = populate_engram_onepass(&in_model, &tok_a, &out_a, None, Some(37)).unwrap();
        let st_b = populate_engram_onepass(&in_model, &tok_b, &out_b, None, Some(37)).unwrap();
        assert_eq!(st_a.tokens_scanned, 37);
        assert_eq!(st_b.tokens_scanned, 37);
        assert!(st_a.active_rows > 0);
        // Zero tail leakage: mutating tokens [37..100] must yield bit-identical output bytes.
        assert_eq!(fs::read(&out_a).unwrap(), fs::read(&out_b).unwrap());
        let _ = fs::remove_dir_all(&dir);
    }
}
