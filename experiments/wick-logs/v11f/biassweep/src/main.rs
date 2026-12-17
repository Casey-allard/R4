//! Read-only tools for the V11-F gate-bias sweep (Studio review of PR 22). CPU only, no training, Clifford store OFF.
//!
//! biassweep shift MODEL OUT DELTA HEADS
//!   Writes a copy of MODEL with b_q8[h] = clamp(b_q8[h] + DELTA, +-2048) in every block for the listed heads (e.g. 6,7).
//!   OUT must not exist. DELTA 0 must reproduce MODEL byte for byte, otherwise it fails.
//! biassweep val MODEL TOKENS.u16 MASK.u8 MODE BATCH SEQ THREADS
//!   The trainer's validation pass (gate1.rs run_eval_pass) on the CPU forward: the last min(2M, 10%) tokens, 8 batches of
//!   BATCH rows at the offsets of fill_batch_from_slice, cross-entropy at logit scale 1/32 on the masked targets.
//! biassweep sat MODEL TOKENS.u16 MODE TRIALS THREADS LEN
//!   Mixer saturation on recallprobe's matched trials ([k, v] + filler + [k], same generator). Per head, the mixer output
//!   before its clamp is M = (acc * w_sh_out) >> 10, clamped to +-512: share clipped (|M| > 512), median and max |M|, at the
//!   query token and over all tokens, pooled over the blocks; plus the share of hmem cells at +-HMEM_Q18_MAX.
//!   Self-check: the rebuilt read of the last block must equal the forward's mix_acc on every token.

use std::fs;
use uor_r4_core::model::{dot_bitplane_int4_row, HMEM_Q18_MAX};
use uor_r4_core::v10::UorlV10Model;
use uor_r4_core::SpeakerPhase;

fn load(path: &str, mode: u8) -> UorlV10Model {
    let mut m = UorlV10Model::from_bytes(&fs::read(path).expect("read model")).expect("v10 model");
    m.resolve_mem_mode(Some(mode)).expect("MODE");
    m
}

fn tokens(path: &str) -> Vec<u16> {
    fs::read(path).expect("read tokens").chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn shift(a: &[String]) {
    let (src, out) = (&a[0], &a[1]);
    let delta: i32 = a[2].parse().expect("DELTA");
    let heads: Vec<usize> = a[3].split(',').map(|x| x.parse().expect("HEADS")).collect();
    assert!(!std::path::Path::new(out).exists(), "{out} already exists");
    let raw = fs::read(src).expect("read model");
    let mut m = UorlV10Model::from_bytes(&raw).expect("v10 model");
    let nh = m.base.header.num_heads as usize;
    let mut clamped = 0usize;
    for blk in m.base.blocks.iter_mut() {
        assert!(blk.w_sh_q[nh..].iter().all(|&x| x == 0), "w_sh_q is not a V11-F bias tensor");
        for &h in &heads {
            assert!(h < nh, "head {h}");
            let want = blk.w_sh_q[h] as i32 + delta;
            clamped += usize::from(want.abs() > 2048);
            blk.w_sh_q[h] = want.clamp(-2048, 2048) as i16;
        }
    }
    let bytes = m.to_bytes().expect("serialize");
    if delta == 0 {
        assert!(bytes == raw, "a zero shift does not reproduce the checkpoint");
    }
    let back = UorlV10Model::from_bytes(&bytes).expect("reload");
    let b7: Vec<i16> = back.base.blocks.iter().map(|b| b.w_sh_q[nh - 1]).collect();
    let b6: Vec<i16> = back.base.blocks.iter().map(|b| b.w_sh_q[nh - 2]).collect();
    fs::write(out, &bytes).expect("write");
    println!("[SHIFT] heads {heads:?} delta {delta:+} | {clamped} values clamped at +-2048 | {} of {} bytes differ from the checkpoint | h7 b_q8 {b7:?} | h6 b_q8 {b6:?}", bytes.iter().zip(&raw).filter(|(x, y)| x != y).count(), raw.len());
}

fn val(a: &[String]) {
    let m = load(&a[0], a[3].parse().expect("MODE"));
    let (toks, mask) = (tokens(&a[1]), fs::read(&a[2]).expect("read mask"));
    let (bs, seq, threads): (usize, usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
    assert_eq!(toks.len(), mask.len());
    let val_len = 2_000_000usize.min(toks.len() / 10);
    let (vt, vm) = (&toks[toks.len() - val_len..], &mask[toks.len() - val_len..]);
    let n_batches = 8usize;
    let stride = (vt.len() - (seq + 2)) / n_batches;
    let max_start = vt.len() - (seq + 2);
    let offs: Vec<usize> = (0..n_batches).flat_map(|eb| (0..bs).map(move |b| (eb * stride.max(1) + b * (seq + 1) + b * 104729) % max_start)).collect();
    let mut rows = vec![(0f64, 0usize, 0usize); offs.len()];
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done: Vec<(usize, (f64, usize, usize))> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads.min(offs.len()))
            .map(|_| {
                let (m, offs, next) = (&m, &offs, &next);
                sc.spawn(move || {
                    let mut out = vec![];
                    loop {
                        let r = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if r >= offs.len() {
                            return out;
                        }
                        out.push((r, val_row(m, vt, vm, offs[r], seq)));
                    }
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    for (r, x) in done {
        rows[r] = x;
    }
    let (nll, n, hit) = rows.iter().fold((0f64, 0usize, 0usize), |s, r| (s.0 + r.0, s.1 + r.1, s.2 + r.2));
    println!("[VALCPU] val tokens {val_len} rows {} x {seq} | NLL={:.4} Top1={:.2}% (hits {hit}, n={n})", rows.len(), nll / n as f64, hit as f64 * 100.0 / n as f64);
}

fn val_row(m: &UorlV10Model, vt: &[u16], vm: &[u8], off: usize, seq: usize) -> (f64, usize, usize) {
    let b = &m.base;
    let vocab = b.header.vocab_size as usize;
    let mut st = m.new_state();
    let (mut nll, mut n, mut hit) = (0f64, 0usize, 0usize);
    for t in 0..seq {
        let sp = if vm[off + t] != 0 { SpeakerPhase::Assistant } else { SpeakerPhase::User };
        let pred = m.forward_step(&mut st, vt[off + t] as u32, sp, false).0;
        if vm[off + t + 1] == 0 {
            continue;
        }
        let lg: Vec<i32> = (0..vocab)
            .map(|r| (((dot_bitplane_int4_row(&b.vocab_rows, r, &st.ro_pos, &st.ro_neg) as i64) * (b.vocab_rows.row_scale_q15[r] as i64)) >> 8) as i32 + b.vocab_bias_q8[r] as i32)
            .collect();
        let max = *lg.iter().max().unwrap();
        assert_eq!(lg[pred as usize], max, "the forward's prediction is not the recomputed argmax");
        let e = |l: i32| ((l - max) as f64 / 32.0).exp();
        let tgt = vt[off + t + 1] as usize % vocab;
        let p = e(lg[tgt]) / lg.iter().map(|&l| e(l)).sum::<f64>();
        nll -= p.max(1e-7).ln();
        n += 1;
        hit += usize::from(pred as usize == tgt);
    }
    (nll, n, hit)
}

/// |M| values of one head: at the query token and over all tokens; then hmem cells at the cap and cells in all.
#[derive(Default)]
struct Sat {
    query: Vec<u32>,
    clipped: usize,
    total: usize,
    max: u32,
    cap: usize,
    cells: usize,
}

fn sat(a: &[String]) {
    let m = load(&a[0], a[2].parse().expect("MODE"));
    assert!(m.base.mem_mode >= 5, "sat needs a Q18 tied-key mode");
    let corpus: Vec<u32> = tokens(&a[1]).into_iter().map(|x| x as u32).collect();
    let (trials, threads, len): (usize, usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap());
    let b = &m.base;
    let (d, nh, shm, vocab) = (b.header.d_model as usize, b.header.num_heads as usize, b.header.sh_modes as usize, b.header.vocab_size as usize);
    let (dh, flen, nb) = (d / nh, len - 3, b.blocks.len());
    let chunk = trials.div_ceil(threads);
    let parts: Vec<(Vec<Sat>, usize)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..trials.div_ceil(chunk))
            .map(|ci| {
                let (m, corpus) = (&m, &corpus);
                sc.spawn(move || {
                    let b = &m.base;
                    let mut s: Vec<Sat> = (0..nb * nh).map(|_| Sat::default()).collect();
                    let mut bad = 0usize;
                    for tr in ci * chunk..((ci + 1) * chunk).min(trials) {
                        // recallprobe's trial generator.
                        let mut rng = 0x5EED_0000_0000u64 ^ ((len as u64) << 32) ^ tr as u64;
                        let off = (splitmix(&mut rng) as usize) % (corpus.len() - flen);
                        let filler = &corpus[off..off + flen];
                        let mut pick = || loop {
                            let x = corpus[(splitmix(&mut rng) as usize) % corpus.len()];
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
                        let mut seq = vec![k, v];
                        seq.extend_from_slice(filler);
                        seq.push(k);
                        let mut st = m.new_state();
                        for (t, &tok) in seq.iter().enumerate() {
                            m.forward_step(&mut st, tok, SpeakerPhase::User, false);
                            for (bi, blk) in b.blocks.iter().enumerate() {
                                for h in 0..nh {
                                    if h < nh - 2 && bi + 1 != nb {
                                        continue;
                                    }
                                    // The read key is this token's k_hat, which the step left in prev_k_hat.
                                    let q = &st.prev_k_hat[bi][h * shm..(h + 1) * shm];
                                    let x = &mut s[bi * nh + h];
                                    for c in 0..dh {
                                        let mut acc = 0i64;
                                        for (mm, &qm) in q.iter().enumerate() {
                                            let cell = st.harmonic_mem[bi][(h * shm + mm) * dh + c] as i64;
                                            acc += qm * cell;
                                            x.cap += usize::from(cell.abs() >= HMEM_Q18_MAX);
                                            x.cells += 1;
                                        }
                                        let acc = (acc >> 18) as i32;
                                        if bi + 1 == nb && acc != st.mix_acc[h * dh + c] {
                                            bad += 1;
                                        }
                                        let raw = ((acc as i64 * blk.w_sh_out[h * dh + c] as i64) >> 10).unsigned_abs() as u32;
                                        x.clipped += usize::from(raw > 512);
                                        x.total += 1;
                                        x.max = x.max.max(raw);
                                        if t + 1 == seq.len() {
                                            x.query.push(raw);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (s, bad)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let bad: usize = parts.iter().map(|p| p.1).sum();
    let report = |label: &str, h: usize, blocks: std::ops::Range<usize>| {
        let it = || parts.iter().flat_map(|p| blocks.clone().map(move |bi| &p.0[bi * nh + h]));
        let mut q: Vec<u32> = it().flat_map(|s| s.query.iter().copied()).collect();
        q.sort_unstable();
        let at = |f: f64| q[((q.len() - 1) as f64 * f) as usize];
        let (c, n) = it().fold((0usize, 0usize), |x, s| (x.0 + s.clipped, x.1 + s.total));
        let (cap, cells) = it().fold((0usize, 0usize), |x, s| (x.0 + s.cap, x.1 + s.cells));
        println!(
            "[SAT L={len}] h{h} {label} | query: |M|>512 {:.3}% median {} p99 {} max {} | all tokens: |M|>512 {:.3}% max {} | hmem at cap {:.4}%",
            q.iter().filter(|&&x| x > 512).count() as f64 * 100.0 / q.len() as f64, at(0.5), at(0.99), q[q.len() - 1],
            c as f64 * 100.0 / n as f64, it().map(|s| s.max).max().unwrap(), cap as f64 * 100.0 / cells as f64
        );
    };
    for h in nh - 2..nh {
        report("ALL", h, 0..nb);
        report("b2-b5", h, 2..6);
    }
    println!("[SAT L={len}] self-check: rebuilt last-block read != mix_acc on {bad} channels (must be 0) | {trials} trials");
    if bad != 0 {
        std::process::exit(1);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match (a.first().map(|s| s.as_str()), a.len()) {
        (Some("shift"), 5) => shift(&a[1..]),
        (Some("val"), 8) => val(&a[1..]),
        (Some("sat"), 7) => sat(&a[1..]),
        _ => {
            eprintln!("usage: biassweep shift MODEL OUT DELTA HEADS | val MODEL TOKENS MASK MODE BATCH SEQ THREADS | sat MODEL TOKENS MODE TRIALS THREADS LEN");
            std::process::exit(2);
        }
    }
}
