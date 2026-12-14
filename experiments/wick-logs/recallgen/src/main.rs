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

fn main() {
    let a: Vec<String> = std::env::args().collect();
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
