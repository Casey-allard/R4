//! Builds the 90/10 prose/recall training file for the mixed-curriculum check on V11-F (Studio, 17 Dec; PLAN.md).
//!
//! Output (raw little-endian u16 tokens, raw u8 mask flags; the formats UortDataset::load accepts):
//!   training section  PERIODS periods of 10 chunks of CHUNK tokens: 9 prose chunks, read in order from the start of the
//!                     prose file with their mask, then 1 recall chunk, read in order from the recall stream with its mask
//!   val tail          the last VAL tokens and mask of the prose file, byte for byte (the trainer holds out the last
//!                     min(2,000,000, len / 10) tokens, gate1.rs:1496, so this is exactly the pure-prose control's val)
//! The trainer's batch rows start at scattered offsets (gate1.rs:567) and can cross a chunk boundary, so the mask is 0 on
//! the first token of every chunk (no target spans two chunks), and on the first EP_GUARD tokens of every recall chunk
//! (every kept recall target has its whole episode, at most LMAX tokens long, inside its chunk).
//!
//! Self-checks, all before anything is written; any failure exits 1 and writes nothing:
//!   (a) val tail equals the prose file's last VAL tokens and mask
//!   (b) every prose chunk equals its source range (mask from its second token on), its first mask is 0, and every
//!       source offset is below N - VAL
//!   (c) recall tokens are exactly 10% of the training section
//!   (d) every kept recall target closes a complete episode inside its chunk ([k, v] ... [k, v], k and v absent between),
//!       the guard is all 0, and past the guard the mask equals the recall stream's
//!   (e) the recall stream's source file is N - VAL tokens long and equals the prose file's first N - VAL tokens
//! MIXGEN_PLANT=tail flips one val token, MIXGEN_PLANT=episode sets one guard target; each must fail (a) or (d).
//!
//! Usage: mixgen PROSE.tokens.u16 PROSE.mask.u8 RECALL_DIR RECALL_SRC.tokens.u16 OUT_DIR
use std::fs;

const CHUNK: usize = 20_480;
const PERIODS: usize = 684;
const VAL: usize = 2_000_000;
const LENGTHS: [usize; 5] = [16, 64, 128, 256, 512];
const EP_GUARD: usize = 513;

/// Strips a 64-byte UORT/UORM header (its count at bytes 8..16 must match) or takes the file as raw.
fn body(raw: &[u8], width: usize) -> &[u8] {
    if raw.len() >= 64 && (&raw[0..4] == b"UORT" || &raw[0..4] == b"UORM") {
        let n = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        assert_eq!(n * width, raw.len() - 64, "header count {n} does not match the file length");
        &raw[64..]
    } else {
        raw
    }
}

fn toks(path: &str) -> Vec<u16> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let b = body(&raw, 2);
    assert!(b.len() % 2 == 0, "{path}: odd byte count");
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn mask(path: &str) -> Vec<u8> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    body(&raw, 1).to_vec()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 6 {
        eprintln!("usage: mixgen PROSE.tokens.u16 PROSE.mask.u8 RECALL_DIR RECALL_SRC.tokens.u16 OUT_DIR");
        std::process::exit(2);
    }
    let plant = std::env::var("MIXGEN_PLANT").unwrap_or_default();
    let (pt, pm) = (toks(&a[1]), mask(&a[2]));
    let (rt, rm) = (toks(&format!("{}/train.tokens.u16", a[3])), mask(&format!("{}/train.mask.u8", a[3])));
    let n = pt.len();
    assert_eq!(pm.len(), n, "prose tokens and mask differ in length");
    assert_eq!(rm.len(), rt.len(), "recall tokens and mask differ in length");
    let train = PERIODS * 10 * CHUNK;
    let (prose_need, recall_need) = (PERIODS * 9 * CHUNK, PERIODS * CHUNK);
    assert!(prose_need <= n - VAL, "prose too short: need {prose_need}, have {}", n - VAL);
    assert!(recall_need <= rt.len(), "recall stream too short: need {recall_need}, have {}", rt.len());

    let mut ot = Vec::with_capacity(train + VAL);
    let mut om = Vec::with_capacity(train + VAL);
    let mut prose_src = Vec::new(); // (out offset, source offset)
    let mut recall_src = Vec::new();
    let (mut pp, mut rp) = (0usize, 0usize);
    for _ in 0..PERIODS {
        for c in 0..10 {
            let o = ot.len();
            if c < 9 {
                ot.extend_from_slice(&pt[pp..pp + CHUNK]);
                om.extend_from_slice(&pm[pp..pp + CHUNK]);
                om[o] = 0;
                prose_src.push((o, pp));
                pp += CHUNK;
            } else {
                ot.extend_from_slice(&rt[rp..rp + CHUNK]);
                om.extend_from_slice(&rm[rp..rp + CHUNK]);
                om[o..o + EP_GUARD].fill(0);
                recall_src.push((o, rp));
                rp += CHUNK;
            }
        }
    }
    ot.extend_from_slice(&pt[n - VAL..]);
    om.extend_from_slice(&pm[n - VAL..]);
    match plant.as_str() {
        "" => {}
        "tail" => ot[train + 12_345] ^= 1,
        "episode" => om[recall_src[0].0 + 1] = 1,
        p => panic!("MIXGEN_PLANT={p}: use tail or episode"),
    }

    let mut fail: Vec<String> = Vec::new();
    // (a)
    if ot[train..] != pt[n - VAL..] || om[train..] != pm[n - VAL..] {
        let i = (0..VAL).find(|&i| ot[train + i] != pt[n - VAL + i] || om[train + i] != pm[n - VAL + i]);
        fail.push(format!("(a) val tail differs from the prose file's last {VAL} tokens at val index {i:?}"));
    }
    // (b)
    let mut bad_b = 0usize;
    for &(o, s) in &prose_src {
        if s + CHUNK > n - VAL || ot[o..o + CHUNK] != pt[s..s + CHUNK] || om[o] != 0 || om[o + 1..o + CHUNK] != pm[s + 1..s + CHUNK] {
            bad_b += 1;
        }
    }
    if bad_b > 0 {
        fail.push(format!("(b) {bad_b} prose chunks differ from their source or read the val tail"));
    }
    // (c)
    let recall_tokens = recall_src.len() * CHUNK;
    if recall_tokens * 10 != train || prose_src.len() * CHUNK * 10 != train * 9 {
        fail.push(format!("(c) recall {recall_tokens} of {train} training tokens is not 10%"));
    }
    // (d)
    let (mut kept, mut verified, mut src_targets, mut bad_guard, mut bad_copy, mut by_l) = (0usize, 0usize, 0usize, 0usize, 0usize, [0usize; 5]);
    for &(o, s) in &recall_src {
        src_targets += rm[s..s + CHUNK].iter().filter(|&&m| m != 0).count();
        if om[o..o + EP_GUARD].iter().any(|&m| m != 0) {
            bad_guard += 1;
        }
        if ot[o..o + CHUNK] != rt[s..s + CHUNK] || om[o + EP_GUARD..o + CHUNK] != rm[s + EP_GUARD..s + CHUNK] {
            bad_copy += 1;
        }
        for j in o..o + CHUNK {
            if om[j] == 0 {
                continue;
            }
            kept += 1;
            let (k, v) = (ot[j - 1], ot[j]);
            let hit = LENGTHS.iter().position(|&l| {
                j >= o + l && ot[j - l] == k && ot[j - l + 1] == v && !ot[j - l + 2..j - 1].iter().any(|&x| x == k || x == v)
            });
            if let Some(li) = hit {
                verified += 1;
                by_l[li] += 1;
            }
        }
    }
    if kept != verified || bad_guard > 0 || bad_copy > 0 {
        fail.push(format!("(d) recall targets kept {kept}, verified as whole episodes inside their chunk {verified}; chunks with a nonzero guard {bad_guard}; chunks not equal to the stream past the guard {bad_copy}"));
    }
    // (e)
    let src = toks(&a[4]);
    if src.len() != n - VAL || src[..] != pt[..n - VAL] {
        fail.push(format!("(e) recall source has {} tokens (want {}) or differs from the prose file's start", src.len(), n - VAL));
    }

    let prose_targets = om[..train].iter().filter(|&&m| m != 0).count() - kept;
    let man = format!(
        "mixgen prose={} N={n} recall={} recall_src={} plant={} | train={train} (periods={PERIODS} chunk={CHUNK}, 9 prose + 1 recall) val={VAL} total={} | prose chunks {} (source 0..{pp}) recall chunks {} (stream 0..{rp}) | recall share {:.4} | targets: prose {prose_targets} recall {kept} (stream had {src_targets} in these chunks, {} in the guard) recall_by_L={by_l:?} recall share of targets {:.4}% | checks: {}",
        a[1], a[3], a[4], if plant.is_empty() { "none" } else { &plant }, train + VAL, prose_src.len(), recall_src.len(),
        recall_tokens as f64 / train as f64, src_targets - kept, 100.0 * kept as f64 / (kept + prose_targets) as f64,
        if fail.is_empty() { "PASS (a)-(e)".to_string() } else { format!("FAIL {}", fail.join(" | ")) }
    );
    println!("{man}");
    if !fail.is_empty() {
        std::process::exit(1);
    }
    assert!(plant.is_empty(), "a planted defect passed every check");
    let out = &a[5];
    fs::create_dir_all(out).expect("mkdir out");
    let (tp, mp) = (format!("{out}/train.tokens.u16"), format!("{out}/train.mask.u8"));
    for p in [&tp, &mp] {
        assert!(fs::metadata(p).is_err(), "{p} exists; refusing to overwrite");
    }
    fs::write(&tp, ot.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).expect("write tokens");
    fs::write(&mp, &om).expect("write mask");
    fs::write(format!("{out}/manifest.txt"), format!("{man}\n")).expect("manifest");
}
