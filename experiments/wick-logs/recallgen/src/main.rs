//! Builds a training corpus for the L = 16 / 64 associative-recall capability test (Studio, 14 Dec).
//!
//! The output interleaves two kinds of span until TOTAL tokens are written:
//!   episode  [k, v] + filler (L - 3 corpus tokens) + [k, v]; the loss mask is 1 only on the final v,
//!            so the only supervised target in an episode is the recalled value. This is the exact
//!            shape recallprobe scores ([k, v] + filler + [k] -> v): filler is a corpus span, and k, v
//!            are corpus tokens below VOCAB that are not in the filler, with k != v.
//!   prose    a corpus span of 128..=512 tokens with its own mask, so ordinary next-token loss stays on.
//! Episodes take EPISODE_PCT percent of the tokens (chosen by running share, so the split is exact).
//! Inputs are read-only; outputs are raw little-endian u16 tokens and raw u8 mask flags, the formats
//! UortDataset::load accepts.
//!
//! Usage: recallgen SRC.tokens.u16 SRC.mask.u8 OUT_DIR [TOTAL=30000000] [LENGTHS=16,64] [EPISODE_PCT=75] [SEED=1]
//!
//! `--interleave` (Studio, V11-E) writes overlapping episodes into prose instead; see `interleave` below.
//! Usage: recallgen --interleave SRC.tokens.u16 OUT_DIR TOTAL LENGTHS STRIDE SEED
use std::fs;
use std::io::Write;

const VOCAB: u16 = 4096;

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn read_tokens(path: &str) -> Vec<u16> {
    let tb = fs::read(path).expect("read tokens");
    let tb = if tb.len() >= 64 && &tb[0..4] == b"UORT" { &tb[64..] } else { &tb[..] };
    tb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// Dense multi-lag recall data: the stream is corpus prose (random spans of 128..=512 tokens, mask 0), and every
/// STRIDE tokens one single-fact episode is written into it: [k, v] at p and [k, v] again at p + L - 1, with the loss
/// mask 1 only on the second v (p + L). L is uniform over LENGTHS; p is the first of STRIDE-position + 0..8 whose four
/// slots are in bounds and not used by another episode (none: the position is skipped). k and v are corpus tokens
/// below VOCAB, as in the default mode and in recallprobe, with k != v. Neither appears between the two pairs, and
/// neither is the k or v of any episode that began in the last max(LENGTHS) tokens, so no open episode shares a token.
/// Every episode is checked again on the finished stream.
fn interleave(a: &[String]) {
    assert!(a.len() == 6, "usage: recallgen --interleave SRC.tokens.u16 OUT_DIR TOTAL LENGTHS STRIDE SEED");
    let corpus = read_tokens(&a[0]);
    let (out, n) = (&a[1], corpus.len());
    let total: usize = a[2].parse().expect("TOTAL");
    let lengths: Vec<usize> = a[3].split(',').map(|x| x.parse().expect("LENGTHS")).collect();
    let stride: usize = a[4].parse().expect("STRIDE");
    let mut seed: u64 = a[5].parse().expect("SEED");
    let lmax = *lengths.iter().max().unwrap();
    assert!(lengths.iter().all(|&l| l >= 4) && stride >= 8 && n > 4096);

    let mut toks: Vec<u16> = Vec::with_capacity(total + 512);
    while toks.len() < total {
        let len = 128 + (splitmix(&mut seed) as usize) % 385;
        let off = (splitmix(&mut seed) as usize) % (n - len);
        toks.extend_from_slice(&corpus[off..off + len]);
    }
    toks.truncate(total);
    let mut mask = vec![0u8; total];
    let mut reserved = vec![false; total];
    let mut eps: Vec<(usize, usize, u16, u16)> = Vec::new(); // (p, length index, k, v)
    let (mut candidates, mut skipped, mut first_open) = (0usize, 0usize, 0usize);
    for pos in (0..total).step_by(stride) {
        candidates += 1;
        let li = (splitmix(&mut seed) as usize) % lengths.len();
        let l = lengths[li];
        let free = |p: usize| p + l < total && [p, p + 1, p + l - 1, p + l].iter().all(|&s| !reserved[s]);
        let Some(p) = (pos..pos + 8).find(|&p| free(p)) else {
            skipped += 1;
            continue;
        };
        while first_open < eps.len() && eps[first_open].0 + lmax < p {
            first_open += 1;
        }
        let mut pick = |other: Option<u16>| loop {
            let x = corpus[(splitmix(&mut seed) as usize) % n];
            if x < VOCAB
                && Some(x) != other
                && !toks[p + 2..p + l - 1].contains(&x)
                && !eps[first_open..].iter().any(|e| e.2 == x || e.3 == x)
            {
                break x;
            }
        };
        let k = pick(None);
        let v = pick(Some(k));
        for (s, x) in [(p, k), (p + 1, v), (p + l - 1, k), (p + l, v)] {
            toks[s] = x;
            reserved[s] = true;
        }
        mask[p + l] = 1;
        eps.push((p, li, k, v));
    }

    // The finished stream: each episode intact, its k and v absent in between, and one supervised target each.
    let mut by_l = vec![0usize; lengths.len()];
    for &(p, li, k, v) in &eps {
        let l = lengths[li];
        by_l[li] += 1;
        assert_eq!([toks[p], toks[p + 1], toks[p + l - 1], toks[p + l]], [k, v, k, v], "episode at {p} was overwritten");
        assert!(!toks[p + 2..p + l - 1].iter().any(|&x| x == k || x == v), "episode at {p}: k or v inside the filler");
        assert_eq!(mask[p + l], 1);
    }
    let sup = mask.iter().filter(|&&m| m != 0).count();
    assert_eq!(sup, eps.len());

    fs::create_dir_all(out).expect("mkdir out");
    let (tpath, mpath) = (format!("{out}/train.tokens.u16"), format!("{out}/train.mask.u8"));
    for p in [&tpath, &mpath] {
        assert!(fs::metadata(p).is_err(), "{p} exists; refusing to overwrite");
    }
    fs::write(&tpath, toks.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).expect("write tokens");
    fs::write(&mpath, &mask).expect("write mask");
    let man = format!(
        "recallgen --interleave src={} total={total} lengths={lengths:?} stride={stride} seed_in={} candidates={candidates} skipped={skipped} supervised_targets={sup} targets_by_L={by_l:?} targets_per_12288_tokens={:.1} episodes_verified={}",
        a[0], a[5], sup as f64 * 12288.0 / total as f64, eps.len()
    );
    fs::write(format!("{out}/manifest.txt"), format!("{man}\n")).expect("manifest");
    println!("{man}");
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).is_some_and(|s| s == "--interleave") {
        return interleave(&a[2..]);
    }
    if a.len() < 4 {
        eprintln!("usage: recallgen SRC.tokens.u16 SRC.mask.u8 OUT_DIR [TOTAL=30000000] [LENGTHS=16,64] [EPISODE_PCT=75] [SEED=1]");
        std::process::exit(2);
    }
    let total: usize = a
        .get(4)
        .map(|s| s.parse().expect("TOTAL"))
        .unwrap_or(30_000_000);
    let lengths: Vec<usize> = a
        .get(5)
        .map(|s| s.split(',').map(|x| x.parse().expect("LENGTHS")).collect())
        .unwrap_or(vec![16, 64]);
    let ep_pct: usize = a
        .get(6)
        .map(|s| s.parse().expect("EPISODE_PCT"))
        .unwrap_or(75);
    let mut seed: u64 = a.get(7).map(|s| s.parse().expect("SEED")).unwrap_or(1);
    assert!(lengths.iter().all(|&l| l >= 4), "every length must be >= 4");
    assert!(ep_pct <= 100);

    let tb = fs::read(&a[1]).expect("read tokens");
    let tb = if tb.len() >= 64 && &tb[0..4] == b"UORT" {
        &tb[64..]
    } else {
        &tb[..]
    };
    let corpus: Vec<u16> = tb
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let mb = fs::read(&a[2]).expect("read mask");
    let mb = if mb.len() >= 64 && &mb[0..4] == b"UORM" {
        &mb[64..]
    } else {
        &mb[..]
    };
    assert!(mb.len() >= corpus.len(), "mask shorter than tokens");
    let n = corpus.len();
    assert!(n > 4096, "corpus too small");

    let mut toks: Vec<u16> = Vec::with_capacity(total + 1024);
    let mut mask: Vec<u8> = Vec::with_capacity(total + 1024);
    let (mut ep_tok, mut episodes, mut prose_spans) = (0usize, vec![0usize; lengths.len()], 0usize);
    while toks.len() < total {
        if ep_pct > 0 && ep_tok * 100 <= ep_pct * toks.len() {
            let li = (splitmix(&mut seed) as usize) % lengths.len();
            let flen = lengths[li] - 3;
            let off = (splitmix(&mut seed) as usize) % (n - flen);
            let filler = &corpus[off..off + flen];
            let pick = |s: &mut u64| loop {
                let x = corpus[(splitmix(s) as usize) % n];
                if x < VOCAB && !filler.contains(&x) {
                    break x;
                }
            };
            let k = pick(&mut seed);
            let v = loop {
                let x = pick(&mut seed);
                if x != k {
                    break x;
                }
            };
            toks.extend_from_slice(&[k, v]);
            toks.extend_from_slice(filler);
            toks.extend_from_slice(&[k, v]);
            mask.extend(std::iter::repeat(0u8).take(flen + 3));
            mask.push(1);
            ep_tok += flen + 4;
            episodes[li] += 1;
        } else {
            let len = 128 + (splitmix(&mut seed) as usize) % 385;
            let off = (splitmix(&mut seed) as usize) % (n - len);
            toks.extend_from_slice(&corpus[off..off + len]);
            mask.extend_from_slice(&mb[off..off + len]);
            prose_spans += 1;
        }
    }
    assert_eq!(toks.len(), mask.len());
    fs::create_dir_all(&a[3]).expect("mkdir out");
    let tpath = format!("{}/train.tokens.u16", a[3]);
    let mpath = format!("{}/train.mask.u8", a[3]);
    for p in [&tpath, &mpath] {
        assert!(
            fs::metadata(p).is_err(),
            "{p} exists; refusing to overwrite"
        );
    }
    let mut tb_out = Vec::with_capacity(toks.len() * 2);
    for t in &toks {
        tb_out.extend_from_slice(&t.to_le_bytes());
    }
    fs::write(&tpath, &tb_out).expect("write tokens");
    fs::write(&mpath, &mask).expect("write mask");
    let sup = mask.iter().filter(|&&m| m != 0).count();
    let mut man = fs::File::create(format!("{}/manifest.txt", a[3])).expect("manifest");
    writeln!(
        man,
        "recallgen src={} total={} episode_tokens={} ({:.1}%) episodes_by_L={:?} lengths={:?} prose_spans={} supervised_targets={} seed_in={}",
        a[1],
        toks.len(),
        ep_tok,
        ep_tok as f64 * 100.0 / toks.len() as f64,
        episodes,
        lengths,
        prose_spans,
        sup,
        a.get(7).map(|s| s.as_str()).unwrap_or("1")
    )
    .unwrap();
    println!(
        "{}",
        fs::read_to_string(format!("{}/manifest.txt", a[3]))
            .unwrap()
            .trim()
    );
}
