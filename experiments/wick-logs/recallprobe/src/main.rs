//! Read-only CPU probe: does the neural memory path (w_sh_out / mix_out) give key→value recall?
//!
//! The repo's `run_rung1_recall_suite` cannot answer this. It loads only the v8 model type, and its
//! OFF/ON switch toggles the external exact Clifford store (+2048 on one logit), not w_sh_out.
//! This probe keeps the Clifford store OFF everywhere and compares, on the exact integer v10
//! forward (`UorlV10Model::forward_step`):
//!   M      = the exported model;
//!   M0     = the same model with every block's w_sh_out set to 0 (so mix_out == 0 exactly):
//!            the L-010 no-memory control for this path;
//! on three runs per trial, all in User phase:
//!   shown  = [k, v]  + filler + [k]  under M   (target v);
//!   alt    = [k, v'] + filler + [k]  under M   (v never appears: chance baseline for v);
//!   nomem  = [k, v]  + filler + [k]  under M0.
//! Filler is real corpus text from a random offset, length L-3; k, v, v' are corpus tokens that
//! do not occur in the filler. Rank of v = rows scoring above v, plus rows tied with v at a lower
//! index (the forward's own argmax tie rule). Self-check: the recomputed argmax must equal the
//! token the forward returned, on every run.
//!
//! Usage: recallprobe MODEL.uor-lut TOKENS.u16 [TRIALS=64] [THREADS=16] [LENGTHS=64,512,4096]

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use uor_r4_core::model::dot_bitplane_int4_row;
use uor_r4_core::v10::UorlV10Model;
use uor_r4_core::SpeakerPhase;

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Runs `seq` and returns (pred, rank of target) after the last token.
fn run(m: &UorlV10Model, seq: &[u32], target: u32, mismatch: &AtomicUsize) -> (u32, usize) {
    let mut st = m.new_state();
    let mut pred = 0u32;
    for &t in seq {
        pred = m.forward_step(&mut st, t, SpeakerPhase::User, false).0;
    }
    let b = &m.base;
    let vocab = b.header.vocab_size as usize;
    let logit = |row: usize| -> i32 {
        let raw = dot_bitplane_int4_row(&b.vocab_rows, row, &st.ro_pos, &st.ro_neg);
        (((raw as i64) * (b.vocab_rows.row_scale_q15[row] as i64)) >> 8) as i32
            + b.vocab_bias_q8[row] as i32
    };
    let lt = logit(target as usize);
    let (mut rank, mut best, mut best_row) = (0usize, i32::MIN, 0usize);
    for row in 0..vocab {
        let l = logit(row);
        if l > best {
            best = l;
            best_row = row;
        }
        if l > lt || (l == lt && row < target as usize) {
            rank += 1;
        }
    }
    if best_row as u32 != pred {
        mismatch.fetch_add(1, Ordering::Relaxed);
    }
    (pred, rank)
}

fn median(v: &mut Vec<usize>) -> usize {
    v.sort_unstable();
    v[v.len() / 2]
}

fn main() {
    // `--mem-mode v10|d1|d2` may appear anywhere; a file that records its mode needs none, an older
    // file must be given the mode it was trained with.
    let mut a: Vec<String> = std::env::args().collect();
    let mut requested: Option<u8> = None;
    if let Some(p) = a.iter().position(|s| s == "--mem-mode") {
        requested = Some(match a.get(p + 1).map(|s| s.as_str()) {
            Some("v10") | Some("0") => 0,
            Some("d1") | Some("1") => 1,
            Some("d2") | Some("2") => 2,
            Some("d2_kshift") | Some("s1") | Some("3") => 3,
            Some("d2_kshift_tied") | Some("s2") | Some("4") => 4,
            Some("v11a") | Some("d2_kshift_tied_q18") | Some("5") => 5,
            Some("v11b") | Some("d2_kshift_tied_q18_dk16") | Some("6") => 6,
            Some("v11c") | Some("d2_kshift_tied_q18_dk16_gate") | Some("7") => 7,
            Some("v11d") | Some("d2_kshift_tied_q18_dk16_gate_q10") | Some("8") => 8,
            Some("v11e") | Some("d2_kshift_tied_q18_dk16_gate_q10_l3") | Some("9") => 9,
            Some("v11f") | Some("d2_kshift_tied_q18_dk16_gate_q10_l3_bias") | Some("10") => 10,
            Some("v11rotor") | Some("11") => 11,
            Some("v11turn") | Some("12") => 12,
            other => panic!("--mem-mode takes v10, d1, d2, d2_kshift, d2_kshift_tied, v11a, v11b, v11c, v11d, v11e or v11f (got {other:?})"),
        });
        a.drain(p..p + 2);
    }
    if a.len() < 3 {
        eprintln!("usage: recallprobe MODEL.uor-lut TOKENS.u16 [TRIALS=64] [THREADS=16] [LENGTHS=64,512,4096] [--mem-mode v10|d1|d2|d2_kshift|d2_kshift_tied|v11a|v11b|v11c|v11d|v11e|v11f]");
        std::process::exit(2);
    }
    let raw = fs::read(&a[1]).expect("read model");
    if UorlV10Model::from_bytes(&raw).is_err() {
        // Not v10 (e.g. a v8 smoke export): print only the v row-scale readout, for the flag gate.
        let b = uor_r4_core::model::UorlV2Model::from_bytes(&raw)
            .expect("neither v10 nor v2..v8 model");
        let (s, n) = b.blocks.iter().fold((0i64, 0usize), |(s, n), k| {
            (
                s + k
                    .w_attn_v
                    .row_scale_q15
                    .iter()
                    .map(|&x| x as i64)
                    .sum::<i64>(),
                n + k.w_attn_v.row_scale_q15.len(),
            )
        });
        println!("[RECALLPROBE] non-v10 model: no recall run; mean w_attn_v row scale (Q15/512 = 1.0) = {:.1}", s as f64 / n.max(1) as f64);
        return;
    }
    let trials: usize = a.get(3).map(|s| s.parse().expect("TRIALS")).unwrap_or(64);
    let threads: usize = a.get(4).map(|s| s.parse().expect("THREADS")).unwrap_or(16);
    let lengths: Vec<usize> = a
        .get(5)
        .map(|s| s.split(',').map(|x| x.parse().expect("LENGTHS")).collect())
        .unwrap_or(vec![64, 512, 4096]);
    let tb = fs::read(&a[2]).expect("read tokens");
    let corpus: Vec<u32> = tb
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
        .collect();
    let mut m = UorlV10Model::from_bytes(&raw).expect("v10 model");
    let mem_mode = m.resolve_mem_mode(requested).unwrap_or_else(|e| panic!("--mem-mode: {e}"));
    println!("[RECALLPROBE] mem_mode={mem_mode} (0 = v10 memory, 1 = D1, 2 = D2)");
    let mut m0 = m.clone();
    let mut sh_sum = 0i64;
    for blk in m0.base.blocks.iter_mut() {
        for w in blk.w_sh_out.iter_mut() {
            sh_sum += (*w as i64).abs();
            *w = 0;
        }
    }
    let vocab = m.base.header.vocab_size as usize;
    println!(
        "[RECALLPROBE] model={} vocab={} blocks={} mean|w_sh_out| (Q10)={:.1} trials={} lengths={:?} (User phase, Clifford store OFF)",
        a[1],
        vocab,
        m.base.blocks.len(),
        sh_sum as f64 / m.base.blocks.iter().map(|b| b.w_sh_out.len()).sum::<usize>().max(1) as f64,
        trials,
        lengths
    );
    let (wv_sum, wv_n) = m.base.blocks.iter().fold((0i64, 0usize), |(s, n), b| {
        (
            s + b
                .w_attn_v
                .row_scale_q15
                .iter()
                .map(|&x| x as i64)
                .sum::<i64>(),
            n + b.w_attn_v.row_scale_q15.len(),
        )
    });
    println!(
        "[RECALLPROBE] mean w_attn_v row scale (Q15/512 = 1.0) = {:.1}",
        wv_sum as f64 / wv_n.max(1) as f64
    );
    let mismatch = AtomicUsize::new(0);
    for &len in &lengths {
        let flen = len - 3;
        // per trial: (hitM, hitM0, hitAlt, rank shown, rank alt, rank nomem)
        let mut rows: Vec<(bool, bool, bool, usize, usize, usize)> =
            vec![(false, false, false, 0, 0, 0); trials];
        let chunk = trials.div_ceil(threads);
        std::thread::scope(|sc| {
            for (ci, out) in rows.chunks_mut(chunk).enumerate() {
                let (m, m0, corpus, mismatch) = (&m, &m0, &corpus, &mismatch);
                sc.spawn(move || {
                    for (j, r) in out.iter_mut().enumerate() {
                        let t = ci * chunk + j;
                        let mut s = 0x5EED_0000_0000u64 ^ ((len as u64) << 32) ^ t as u64;
                        let off = (splitmix(&mut s) as usize) % (corpus.len() - flen);
                        let filler = &corpus[off..off + flen];
                        let mut pick = || loop {
                            let x = corpus[(splitmix(&mut s) as usize) % corpus.len()];
                            if (x as usize) < vocab && !filler.contains(&x) {
                                break x;
                            }
                        };
                        let k = pick();
                        let v = loop {
                            let x = pick();
                            if x != k {
                                break x;
                            }
                        };
                        let v2 = loop {
                            let x = pick();
                            if x != k && x != v {
                                break x;
                            }
                        };
                        let mk = |val: u32| -> Vec<u32> {
                            let mut q = vec![k, val];
                            q.extend_from_slice(filler);
                            q.push(k);
                            q
                        };
                        let (ps, rs) = run(m, &mk(v), v, mismatch);
                        let (pa, ra) = run(m, &mk(v2), v, mismatch);
                        let (p0, r0) = run(m0, &mk(v), v, mismatch);
                        *r = (ps == v, p0 == v, pa == v, rs, ra, r0);
                    }
                });
            }
        });
        let n = trials as f64;
        let pct = |f: &dyn Fn(&(bool, bool, bool, usize, usize, usize)) -> bool| {
            rows.iter().filter(|r| f(r)).count() as f64 * 100.0 / n
        };
        let mut rs: Vec<usize> = rows.iter().map(|r| r.3).collect();
        let mut ra: Vec<usize> = rows.iter().map(|r| r.4).collect();
        let mut r0: Vec<usize> = rows.iter().map(|r| r.5).collect();
        let lg = |x: usize| ((x + 1) as f64).log2();
        let dl_alt = rows.iter().map(|r| lg(r.4) - lg(r.3)).sum::<f64>() / n;
        let dl_nomem = rows.iter().map(|r| lg(r.5) - lg(r.3)).sum::<f64>() / n;
        println!(
            "[RECALL L={:5}] hit%: M={:5.1} M0(no mem)={:5.1} alt(v unseen)={:5.1} | median rank of v: shown={} alt={} nomem={} | P(shown<alt)={:.2} P(shown<nomem)={:.2} | mean log2-rank gain vs alt={:+.2} vs nomem={:+.2}",
            len,
            pct(&|r| r.0),
            pct(&|r| r.1),
            pct(&|r| r.2),
            median(&mut rs),
            median(&mut ra),
            median(&mut r0),
            pct(&|r| r.3 < r.4) / 100.0,
            pct(&|r| r.3 < r.5) / 100.0,
            dl_alt,
            dl_nomem
        );
    }
    let mm = mismatch.load(Ordering::Relaxed);
    println!(
        "[RECALLPROBE] self-check: recomputed argmax != forward pred on {} runs (must be 0)",
        mm
    );
    if mm != 0 {
        std::process::exit(1);
    }
}
