//! Read-only CPU probe of the v10 memory addressing path (Studio's four checks, 14 Dec).
//!
//! On recallprobe's own episodes (`[k, v] + filler(L-3) + [k]`, same seeds, User phase, Clifford
//! store OFF), it rebuilds every block's per-token key and query on the exact integer v10 forward
//! and reports, per block and head:
//!   1. mean|k_m| (at the key token, the value token, filler, the query token), mean|q_m| at the
//!      query token, and the share saturated (|k| or |q| == 256), over all positions and modes;
//!   2. the component split RMS(ks >> 19) (the S^2 harmonic part) vs RMS(k_in) (the projection
//!      part), and the same for q, over all positions and modes, before the ±256 clamp;
//!   3. the retention of the value-token write (t = 1) at the read (t = L-1):
//!      prod_{t=2}^{L-1} (decay/256) * (256 - |k_t[m]|)/256, as log10; keep = 0 is counted as a wipe
//!      and floored at 1/256 inside the log; median over trials, then median and max over modes;
//!      the decay-only value is printed beside it;
//!   4. cos(k at t = 1, q at t = L-1) with the query token = k (matched) and with a different
//!      query token k' (mismatched), and cos(k at t = 0, q matched), and the mean cos between the
//!      matched query and the filler keys.
//!
//! Self-checks (must be 0, or the numbers are not printed): per block, the hmem update rebuilt
//! from the reconstructed k and v equals the forward's harmonic_mem exactly; the last block's
//! reconstructed k and q equal state.k_proj / state.q_proj.
//!
//! Reconstruction: after a step, conv_hist[b][0..d] holds block b's normed input and
//! s3_states[b] the updated rotor, so k_in / q_in / v_proj and the harmonic basis are exact.
//!
//! Usage: kqprobe MODEL.uor-lut TOKENS.u16 [TRIALS=128] [THREADS=16] [LENGTHS=16,64]

use std::fs;
use uor_r4_core::model::{
    beta_gate_q8, beta_gate_q8_v11e, gate_z_eff, decay_q18, decay_q18_q10, dot_bitplane_int4_row, encode_int4_bitplane, qk_norm_head_q8_into, ASSOC_MODES_MAX, HEAD_DECAY_Q10_V11D,
    HEAD_DECAY_Q8_V6, HMEM_Q18_MAX,
};
use uor_r4_core::v10::UorlV10Model;
use uor_r4_core::{
    rotor,
    eval_spherical_harmonics_l4_q15, hopf_project_q30, SpeakerPhase, TernaryBitPlaneMatrix,
    SPHERICAL_HARMONICS_L4,
};

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn matvec(mat: &TernaryBitPlaneMatrix, pos: &[u64], neg: &[u64], out: &mut [i32]) {
    for (row, o) in out.iter_mut().enumerate().take(mat.rows) {
        let raw = dot_bitplane_int4_row(mat, row, pos, neg);
        *o = ((raw * mat.row_scale_q15[row] as i32) >> 8).clamp(-4096, 4096);
    }
}

/// The decay of head `h` as (numerator, denominator): Q10 (/1024) for V11-D (mode 8), Q8 (/256) otherwise.
fn head_decay(mem_mode: u8, nh: usize, h: usize) -> (i64, i64) {
    let i = if nh <= 4 { (h * 2 + 1) & 7 } else { h & 7 };
    if mem_mode >= 8 { (HEAD_DECAY_Q10_V11D[i], 1024) } else { (HEAD_DECAY_Q8_V6[i], 256) }
}

/// One integer decay step of the mode: V11-D Q18 at /1024, V11-A..C Q18 at /256 (both round half away), else floor Q10.
fn decay_step(mem_mode: u8, x: i64, num: i64) -> i64 {
    match mem_mode {
        8.. => decay_q18_q10(x, num),
        5..=7 => decay_q18(x, num),
        _ => (x * num) >> 8,
    }
}

/// Per token, per block: k, q (clamped), and the pre-clamp parts ks>>19, k_in, qs>>19, q_in, each [h*shm+m].
struct Tok {
    k: Vec<Vec<i64>>,
    q: Vec<Vec<i64>>,
    ksh: Vec<Vec<i64>>,
    kin: Vec<Vec<i64>>,
    qsh: Vec<Vec<i64>>,
    qin: Vec<Vec<i64>>,
    /// Per block: the write strength per head in Q8 (128 in every mode but V11-C).
    beta: Vec<Vec<i64>>,
    /// Write-gate input z per block and head (modes 7 and up) as projected, before the V11-F bias and beta_gate.
    z: Vec<Vec<i64>>,
    /// The 4-bit activations (-7..=7, normed * 3 / 256) that W_q reads, blocks GEOM_BLOCKS only.
    act: Vec<Vec<i8>>,
    /// Per block: the 25 S^2 harmonic basis values this token used.
    sb: Vec<Vec<i64>>,
    /// Per block: the normed block input (positions 0 and 1 only; empty later).
    xin: Vec<Vec<i64>>,
    /// Per block: harmonic_mem after this step (positions 0 and 1 only; empty later).
    hm: Vec<Vec<i32>>,
    /// Stage 2A (modes 11 and 12): per block, this token's turn |dtheta| in degrees and the running turn q_t.
    turn: Vec<(f64, [i32; 4])>,
}

/// Runs `seq`, rebuilding every block's k/q per token; returns them and the self-check mismatch count.
fn trace(m: &UorlV10Model, seq: &[u32]) -> (Vec<Tok>, usize) {
    let b = &m.base;
    let (d, nh, shm) = (
        b.header.d_model as usize,
        b.header.num_heads as usize,
        b.header.sh_modes as usize,
    );
    let (dh, qk) = (d / nh, nh * shm);
    let mut st = m.new_state();
    let mut out = Vec::new();
    let mut bad = 0usize;
    // --mem-mode d2_kshift|d2_kshift_tied: per block, k_hat of the previous token (the write key at this token).
    let mut prevk = vec![vec![0i64; qk]; b.blocks.len()];
    let mut pos = vec![0u64; st.act_pos.len()];
    let mut neg = vec![0u64; st.act_neg.len()];
    let mut sh = [0i16; SPHERICAL_HARMONICS_L4];
    for (pi, &t) in seq.iter().enumerate() {
        let prev = st.harmonic_mem.clone();
        m.forward_step(&mut st, t, SpeakerPhase::User, false);
        let mut tk = Tok {
            k: vec![],
            q: vec![],
            ksh: vec![],
            kin: vec![],
            qsh: vec![],
            qin: vec![],
            beta: vec![],
            z: vec![],
            act: vec![],
            sb: vec![],
            xin: vec![],
            hm: vec![],
            turn: vec![],
        };
        for (bi, blk) in b.blocks.iter().enumerate() {
            let normed = &st.conv_hist[bi][0..d];
            encode_int4_bitplane(normed, &mut pos, &mut neg);
            let (mut kp, mut qp, mut vp) = (vec![0i32; qk], vec![0i32; qk], vec![0i32; d]);
            if b.mem_mode >= 7 && GEOM_BLOCKS.contains(&bi) {
                tk.act.push(normed.iter().map(|&v| (((v.abs() * 3 + 128) >> 8).min(7) * v.signum()) as i8).collect());
            }
            matvec(&blk.w_attn_k, &pos, &neg, &mut kp);
            if b.mem_mode >= rotor::MEM_MODE_ROTOR {
                tk.turn.push((rotor::turn_degrees(rotor::rotor_dq(b.mem_mode, normed, &blk.w_rotor)), st.s3_states[bi]));
                rotor::rotate_keys(st.s3_states[bi], &mut kp);
            }
            matvec(&blk.w_attn_q, &pos, &neg, &mut qp);
            matvec(&blk.w_attn_v, &pos, &neg, &mut vp);
            eval_spherical_harmonics_l4_q15(hopf_project_q30(st.s3_states[bi]).base_s2, &mut sh);
            let (mut k, mut q, mut ksh, mut qsh) = (
                vec![0i64; qk],
                vec![0i64; qk],
                vec![0i64; qk],
                vec![0i64; qk],
            );
            for i in 0..qk {
                let w = i * SPHERICAL_HARMONICS_L4;
                let (mut ks, mut qs) = (0i64, 0i64);
                for j in 0..SPHERICAL_HARMONICS_L4 {
                    ks += blk.w_sh_k[w + j] as i64 * sh[j] as i64;
                    qs += blk.w_sh_q[w + j] as i64 * sh[j] as i64;
                }
                ksh[i] = ks >> 19;
                qsh[i] = qs >> 19;
                k[i] = (ksh[i] + kp[i] as i64).clamp(-256, 256);
                q[i] = (qsh[i] + qp[i] as i64).clamp(-256, 256);
            }
            let qkn = b.mem_mode != 0;
            // V11-C and V11-D (modes 7, 8): W_q has num_heads rows, the write-gate input z per head (qp[..nh]).
            let beta: Vec<i64> = (0..nh).map(|h| match b.mem_mode { 10.. => beta_gate_q8_v11e(gate_z_eff(qp[h], blk.w_sh_q[h])), 9 => beta_gate_q8_v11e(qp[h]), 7..=8 => beta_gate_q8(qp[h]), _ => 128 }).collect();
            if qkn {
                // --mem-mode d1|d2: pure content keys/queries, per-head QK-Norm (no S^2 term).
                for h in 0..nh {
                    // V11-B (mode 6): 16 modes per head; W_q has 0 rows (qp = 0) and the read uses q = k_hat.
                    let (mut kh, mut qh) = ([0i64; ASSOC_MODES_MAX], [0i64; ASSOC_MODES_MAX]);
                    qk_norm_head_q8_into(&kp[h * shm..(h + 1) * shm], &mut kh);
                    qk_norm_head_q8_into(&qp[h * shm..(h + 1) * shm], &mut qh);
                    for mm in 0..shm {
                        let i = h * shm + mm;
                        ksh[i] = 0;
                        qsh[i] = 0;
                        k[i] = kh[mm];
                        q[i] = qh[mm];
                        if b.mem_mode >= 3 {
                            // S1/S2: k is the write key k_hat[t-1]; S2 reads with q = k_hat[t].
                            if b.mem_mode >= 4 {
                                q[i] = kh[mm];
                            }
                            k[i] = prevk[bi][i];
                            prevk[bi][i] = kh[mm];
                            if st.prev_k_hat[bi][i] != kh[mm] {
                                bad += 1;
                            }
                        }
                    }
                }
            }
            // Self-check: rebuild this block's hmem update exactly.
            for h in 0..nh {
                let decay = head_decay(b.mem_mode, nh, h).0 as i32;
                if qkn {
                    // Mode 5 (V11-A): Q18 hmem, round-half-away decay, >> 18 read-back, >> 6 write.
                    let q18 = b.mem_mode >= 5;
                    let sh = if q18 { 18 } else { 10 };
                    for c in 0..dh {
                        let v0 = (vp[h * dh + c] as i64).clamp(-2048, 2048);
                        let dm: Vec<i64> = (0..shm)
                            .map(|mm| {
                                let x = prev[bi][(h * shm + mm) * dh + c] as i64;
                                decay_step(b.mem_mode, x, decay as i64)
                            })
                            .collect();
                        let err = if b.mem_mode >= 2 {
                            let vold: i64 = (0..shm).map(|mm| k[h * shm + mm] * dm[mm]).sum();
                            (v0 - (vold >> sh)).clamp(-2048, 2048)
                        } else {
                            v0
                        };
                        for mm in 0..shm {
                            let next = if q18 {
                                (dm[mm] + ((beta[h] * k[h * shm + mm] * err) >> 6)).clamp(-HMEM_Q18_MAX, HMEM_Q18_MAX)
                            } else {
                                (dm[mm] + ((128 * k[h * shm + mm] * err) >> 14)).clamp(-16384, 16384)
                            };
                            if next != st.harmonic_mem[bi][(h * shm + mm) * dh + c] as i64 {
                                bad += 1;
                            }
                        }
                    }
                    continue;
                }
                for mm in 0..shm {
                    let kv = k[h * shm + mm] as i32;
                    let keep = 256 - kv.abs();
                    let off = (h * shm + mm) * dh;
                    for c in 0..dh {
                        let v0 = vp[h * dh + c].clamp(-2048, 2048);
                        let next = ((((prev[bi][off + c] * decay) >> 8) * keep >> 8)
                            + ((kv * v0) >> 6))
                            .clamp(-16384, 16384);
                        if next != st.harmonic_mem[bi][off + c] {
                            bad += 1;
                        }
                    }
                }
            }
            if bi + 1 == b.blocks.len() {
                // Full q check (harmonic + projection): rebuild the read acc_h[c] = Σ_m (q*next)>>12
                // and compare with mix_acc, which still holds the last block's read after the step.
                for h in 0..nh {
                    for c in 0..dh {
                        let mut acc = 0i64;
                        for mm in 0..shm {
                            let next = st.harmonic_mem[bi][(h * shm + mm) * dh + c];
                            let p = q[h * shm + mm] * next as i64;
                            acc += if qkn { p } else { p >> 12 };
                        }
                        let acc = (if qkn { acc >> (if b.mem_mode >= 5 { 18 } else { 10 }) } else { acc }) as i32;
                        if acc != st.mix_acc[h * dh + c] {
                            bad += 1;
                        }
                    }
                }
                for i in 0..qk {
                    if kp[i] != st.k_proj[i] || qp[i] != st.q_proj[i] {
                        bad += 1;
                    }
                }
            }
            tk.kin.push(kp.iter().map(|&x| x as i64).collect());
            tk.qin.push(qp.iter().map(|&x| x as i64).collect());
            tk.beta.push(beta);
            tk.z.push(if b.mem_mode >= 7 { qp[..nh].iter().map(|&v| v as i64).collect() } else { vec![0; nh] });
            tk.k.push(k);
            tk.q.push(q);
            tk.ksh.push(ksh);
            tk.qsh.push(qsh);
            tk.sb.push(sh.iter().map(|&x| x as i64).collect());
            if pi < 2 {
                tk.xin.push(st.conv_hist[bi][0..d].iter().map(|&x| x as i64).collect());
                tk.hm.push(st.harmonic_mem[bi].clone());
            }
        }
        out.push(tk);
    }
    (out, bad)
}

fn cos(a: &[i64], b: &[i64]) -> Option<f64> {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for i in 0..a.len() {
        ab += (a[i] * b[i]) as f64;
        aa += (a[i] * a[i]) as f64;
        bb += (b[i] * b[i]) as f64;
    }
    if aa == 0.0 || bb == 0.0 {
        None
    } else {
        Some(ab / (aa * bb).sqrt())
    }
}

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Per (block, head) accumulators.
#[derive(Clone, Default)]
struct Acc {
    mk: [f64; 4], // |k| at key, value, filler, query tokens (sum)
    nk: [f64; 4],
    mq: f64, // |q| at the query token (sum)
    nq: f64,
    satk: f64,
    satq: f64,
    nall: f64,
    ssk: f64, // sum squares of ks>>19, k_in, qs>>19, q_in
    sik: f64,
    ssq: f64,
    siq: f64,
    logr: Vec<Vec<f64>>, // [mode][trial] log10 retention
    wipe: Vec<f64>,      // per mode: trials with a keep = 0 in the window
    c: [f64; 4], // cos sums: k1·q matched, k1·q mismatched, k0·q matched, filler k·q matched
    nc: [f64; 4],
}

fn main() {
    // `--mem-mode v10|d1|d2` may appear anywhere; a file that records its mode needs none, an older
    // file must be given the mode it was trained with.
    let mut a: Vec<String> = std::env::args().collect();
    if a.iter().any(|s| s == "--surv-synth") {
        let v11d = a.iter().any(|s| s == "v11d" || s == "8");
        std::process::exit(if v11d { surv_synth_q10() } else { surv_synth() });
    }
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
        eprintln!(
            "usage: kqprobe MODEL.uor-lut TOKENS.u16 [TRIALS=128] [THREADS=16] [LENGTHS=16,64] [--mem-mode v10|d1|d2|d2_kshift|d2_kshift_tied|v11a|v11b|v11c|v11d|v11e|v11f]"
        );
        std::process::exit(2);
    }
    let mut m = UorlV10Model::from_bytes(&fs::read(&a[1]).expect("read model")).expect("v10 model");
    let mem_mode = m.resolve_mem_mode(requested).unwrap_or_else(|e| panic!("--mem-mode: {e}"));
    let trials: usize = a.get(3).map(|s| s.parse().expect("TRIALS")).unwrap_or(128);
    let threads: usize = a.get(4).map(|s| s.parse().expect("THREADS")).unwrap_or(16);
    let lengths: Vec<usize> = a
        .get(5)
        .map(|s| s.split(',').map(|x| x.parse().expect("LENGTHS")).collect())
        .unwrap_or(vec![16, 64]);
    let tb = fs::read(&a[2]).expect("read tokens");
    let corpus: Vec<u32> = tb
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
        .collect();
    let b = &m.base;
    let (nb, nh, shm) = (
        b.blocks.len(),
        b.header.num_heads as usize,
        b.header.sh_modes as usize,
    );
    let vocab = b.header.vocab_size as usize;
    println!(
        "[KQPROBE] model={} blocks={} heads={} modes={} trials={} lengths={:?} mem_mode={}",
        a[1], nb, nh, shm, trials, lengths, mem_mode
    );
    // Pre-flight (Studio 14 Dec): RMS of each causal-conv tap, Q10 -> float (wc1 = the 1-step shift tap).
    let dm = b.header.d_model as usize;
    println!(
        "[GEOM] d_model={} heads={} key modes per head={} d_head={} | hmem per head = modes x d_head = {} i32, per block = {}",
        dm, nh, shm, dm / nh, shm * (dm / nh), nh * shm * (dm / nh)
    );
    for (bi, blk) in b.blocks.iter().enumerate() {
        let rms: Vec<String> = (0..4)
            .map(|tp| {
                let s: f64 = blk.w_conv[tp * dm..(tp + 1) * dm].iter().map(|&w| (w as f64 / 1024.0).powi(2)).sum();
                format!("wc{tp} {:.4}", (s / dm as f64).sqrt())
            })
            .collect();
        println!("[WCONV] b{bi:<2} RMS {}", rms.join(" | "));
    }
    for &len in &lengths {
        let flen = len - 3;
        // Each trial: (matched trace, mismatched query-step k/q per block).
        let mut res: Vec<Option<(Vec<Tok>, Tok, Vec<Vec<i64>>, usize)>> =
            (0..trials).map(|_| None).collect();
        let chunk = trials.div_ceil(threads);
        std::thread::scope(|sc| {
            for (ci, out) in res.chunks_mut(chunk).enumerate() {
                let (m, corpus) = (&m, &corpus);
                sc.spawn(move || {
                    for (j, r) in out.iter_mut().enumerate() {
                        let t = ci * chunk + j;
                        // Same episode draw as recallprobe (seed, filler, k, v).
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
                        let k2 = loop {
                            let x = pick();
                            if x != k && x != v {
                                break x;
                            }
                        };
                        let mut seq = vec![k, v];
                        seq.extend_from_slice(filler);
                        seq.push(k);
                        let (tr, bad1) = trace(m, &seq);
                        *seq.last_mut().unwrap() = k2;
                        let (mut tr2, bad2) = trace(m, &seq);
                        let mis = tr2.pop().unwrap();
                        // Check 1 (Studio addendum): [k2, v] vs [k, v], block inputs at t = 1.
                        let (mut tr3, bad3) = trace(m, &[k2, v]);
                        let carry = tr3.pop().unwrap().xin;
                        *r = Some((tr, mis, carry, bad1 + bad2 + bad3));
                    }
                });
            }
        });
        let bad: usize = res.iter().map(|r| r.as_ref().unwrap().3).sum();
        println!(
            "[KQPROBE L={}] self-check: rebuilt hmem / last-block k,q mismatches = {} (must be 0)",
            len, bad
        );
        if bad != 0 {
            println!("[KQPROBE L={}] self-check FAILED: numbers not printed", len);
            continue;
        }
        let mut acc = vec![vec![Acc::default(); nh]; nb];
        for x in acc.iter_mut().flatten() {
            x.logr = vec![vec![]; shm];
            x.wipe = vec![0.0; shm];
        }
        for r in &res {
            let (tr, mis, _, _) = r.as_ref().unwrap();
            let qmis = &mis.q;
            let last = len - 1;
            for bi in 0..nb {
                for h in 0..nh {
                    let x = &mut acc[bi][h];
                    let (dnum, dden) = head_decay(mem_mode, nh, h);
                    let decay = dnum as f64 / dden as f64;
                    let sl = h * shm..(h + 1) * shm;
                    for (t, tok) in tr.iter().enumerate() {
                        let role = if t == 0 {
                            0
                        } else if t == 1 {
                            1
                        } else if t == last {
                            3
                        } else {
                            2
                        };
                        for i in sl.clone() {
                            x.mk[role] += tok.k[bi][i].abs() as f64;
                            x.nk[role] += 1.0;
                            x.satk += (tok.k[bi][i].abs() == 256) as u8 as f64;
                            x.satq += (tok.q[bi][i].abs() == 256) as u8 as f64;
                            x.nall += 1.0;
                            x.ssk += (tok.ksh[bi][i] * tok.ksh[bi][i]) as f64;
                            x.sik += (tok.kin[bi][i] * tok.kin[bi][i]) as f64;
                            x.ssq += (tok.qsh[bi][i] * tok.qsh[bi][i]) as f64;
                            x.siq += (tok.qin[bi][i] * tok.qin[bi][i]) as f64;
                        }
                    }
                    for i in sl.clone() {
                        x.mq += tr[last].q[bi][i].abs() as f64;
                        x.nq += 1.0;
                    }
                    for mm in 0..shm {
                        let i = h * shm + mm;
                        let (mut lr, mut wiped) = (0f64, false);
                        for tok in tr.iter().take(len).skip(2) {
                            // QKN has no (256 - |k|) erase: D1 is decay-only; D2's delta-rule overwrite depends
                            // on content and is not a per-mode factor, so the column shows decay only there too.
                            let keep = if b.mem_mode != 0 { 256 } else { 256 - tok.k[bi][i].abs() };
                            wiped |= keep == 0;
                            lr += decay.log10() + ((keep.max(1) as f64) / 256.0).log10();
                        }
                        x.logr[mm].push(lr);
                        x.wipe[mm] += wiped as u8 as f64;
                    }
                    let q = &tr[last].q[bi][sl.clone()];
                    let qm = &qmis[bi][sl.clone()];
                    for (ci, c) in [
                        cos(&tr[1].k[bi][sl.clone()], q),
                        cos(&tr[1].k[bi][sl.clone()], qm),
                        cos(&tr[0].k[bi][sl.clone()], q),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        if let Some(c) = c {
                            x.c[ci] += c;
                            x.nc[ci] += 1.0;
                        }
                    }
                    for tok in tr.iter().take(last).skip(2) {
                        if let Some(c) = cos(&tok.k[bi][sl.clone()], q) {
                            x.c[3] += c;
                            x.nc[3] += 1.0;
                        }
                    }
                }
            }
        }
        println!(
            "[KQPROBE L={}] cols: blk head decay | mean|k| key/val/filler/query | mean|q|query | sat% k/q | RMS ks>>19 / k_in | RMS qs>>19 / q_in | log10 retention t=1->{} med/max over modes (decay-only) | wipe% | cos k1·q match / k1·q mismatch / k0·q match / filler k·q",
            len, len - 1
        );
        for bi in 0..nb {
            for h in 0..nh {
                let x = &mut acc[bi][h];
                let (decay, dden) = head_decay(mem_mode, nh, h);
                let mut per_mode: Vec<f64> = x.logr.iter_mut().map(|v| med(v)).collect();
                let mx = per_mode.iter().cloned().fold(f64::MIN, f64::max);
                let md = med(&mut per_mode);
                let wipe = x.wipe.iter().sum::<f64>() * 100.0 / (trials * shm) as f64;
                let c = |i: usize| {
                    if x.nc[i] > 0.0 {
                        x.c[i] / x.nc[i]
                    } else {
                        f64::NAN
                    }
                };
                println!(
                    "[KQ L={:>2}] b{:<2} h{} d{} | k {:6.1} {:6.1} {:6.1} {:6.1} | q {:6.1} | sat {:5.1} {:5.1} | k {:6.1} / {:6.1} | q {:6.1} / {:6.1} | ret {:8.2} / {:8.2} ({:6.2}) | wipe {:5.1} | cos {:+.3} / {:+.3} / {:+.3} / {:+.3}",
                    len, bi, h, decay,
                    x.mk[0] / x.nk[0], x.mk[1] / x.nk[1], x.mk[2] / x.nk[2].max(1.0), x.mk[3] / x.nk[3],
                    x.mq / x.nq,
                    x.satk * 100.0 / x.nall, x.satq * 100.0 / x.nall,
                    (x.ssk / x.nall).sqrt(), (x.sik / x.nall).sqrt(), (x.ssq / x.nall).sqrt(), (x.siq / x.nall).sqrt(),
                    md, mx, (len - 2) as f64 * (decay as f64 / dden as f64).log10(),
                    wipe,
                    c(0), c(1), c(2), c(3)
                );
            }
        }
        separability(&res, len, nb, nh, shm);
        survival(&res, len, nb, nh, shm, dm / nh, mem_mode);
        if mem_mode >= 7 {
            write_gate(&res, len, nb, nh);
            gate_input(&res, len, nb, nh);
            if mem_mode >= 10 {
                gate_bias(&res, len, &m, nh);
            }
            if mem_mode >= rotor::MEM_MODE_ROTOR {
                key_turns(&res, len, nb);
            }
            gate_geometry(&res, len, &m, nh);
        }
    }
}

/// V11-C write-gate diagnostic: beta_q8 (256 = full overwrite, 128 = the V11-B strength) at the fact-value write
/// (t = 1, token v) against the filler tokens (t = 2..L-2), per head and pooled over every block and head.
fn write_gate(res: &[Trial], len: usize, nb: usize, nh: usize) {
    let stat = |v: &mut Vec<i64>| {
        v.sort_unstable();
        let at = |f: f64| v[((v.len() - 1) as f64 * f) as usize];
        (at(0.5), at(0.1), at(0.9))
    };
    let (mut all_v, mut all_f) = (vec![], vec![]);
    println!("[BETA L={len}] beta_q8 at the fact-value write (t=1) vs filler writes (t=2..{}): med / p10 / p90", len - 2);
    for bi in 0..nb {
        for h in 0..nh {
            let (mut fact, mut fill) = (vec![], vec![]);
            for r in res {
                let tr = &r.as_ref().unwrap().0;
                fact.push(tr[1].beta[bi][h]);
                fill.extend(tr[2..len - 1].iter().map(|t| t.beta[bi][h]));
            }
            all_v.extend_from_slice(&fact);
            all_f.extend_from_slice(&fill);
            let (a, b) = (stat(&mut fact), stat(&mut fill));
            println!("[BETA L={len:>3}] b{bi:<2} h{h} | fact {:>3} / {:>3} / {:>3} | filler {:>3} / {:>3} / {:>3} | med gap {:+}", a.0, a.1, a.2, b.0, b.1, b.2, a.0 - b.0);
        }
    }
    let (a, b) = (stat(&mut all_v), stat(&mut all_f));
    println!("[BETA L={len:>3}] ALL    | fact {:>3} / {:>3} / {:>3} | filler {:>3} / {:>3} / {:>3} | med gap {:+}", a.0, a.1, a.2, b.0, b.1, b.2, a.0 - b.0);
}

/// Pre-gate z next to beta at the fact-value write (t = 1) and the filler writes (t = 2..L-2): median [q1, q3] per
/// block and head, then per head pooled over every block and trial.
fn gate_input(res: &[Trial], len: usize, nb: usize, nh: usize) {
    let q = |v: &mut Vec<i64>| {
        v.sort_unstable();
        let at = |f: f64| v[((v.len() - 1) as f64 * f) as usize];
        format!("{} [{}, {}]", at(0.5), at(0.25), at(0.75))
    };
    let col = |bi: usize, h: usize| {
        let mut c: [Vec<i64>; 4] = Default::default();
        for r in res {
            let tr = &r.as_ref().unwrap().0;
            c[0].push(tr[1].z[bi][h]);
            c[2].push(tr[1].beta[bi][h]);
            c[1].extend(tr[2..len - 1].iter().map(|t| t.z[bi][h]));
            c[3].extend(tr[2..len - 1].iter().map(|t| t.beta[bi][h]));
        }
        c
    };
    for h in 0..nh {
        let mut pool: [Vec<i64>; 4] = Default::default();
        for bi in 0..nb {
            let mut c = col(bi, h);
            for (p, x) in pool.iter_mut().zip(&c) {
                p.extend_from_slice(x);
            }
            println!("[Z L={len:>3}] b{bi:<2} h{h} | z fact {} filler {} | beta fact {} filler {}", q(&mut c[0]), q(&mut c[1]), q(&mut c[2]), q(&mut c[3]));
        }
        println!("[Z L={len:>3}] ALL h{h} | z fact {} filler {} | beta fact {} filler {}", q(&mut pool[0]), q(&mut pool[1]), q(&mut pool[2]), q(&mut pool[3]));
    }
}

/// Stage 2A: mean |dtheta| per token on the fact (t = 0, 1) and on the filler (t = 2..L-2), and the turn between the key as
/// written (k_hat[0], stored at t = 1) and as read (t = L-1), median [q1, q3]. That last angle is what costs recall: the
/// matched cosine falls with it. The rotor is per block, so every head of a block sees the same turns.
fn key_turns(res: &[Trial], len: usize, nb: usize) {
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    for bi in 0..nb {
        let (mut fact, mut fill, mut net) = (vec![], vec![], vec![]);
        for r in res {
            let tr = &r.as_ref().unwrap().0;
            fact.extend(tr[..2].iter().map(|t| t.turn[bi].0));
            fill.extend(tr[2..len - 1].iter().map(|t| t.turn[bi].0));
            let (a, b) = (tr[0].turn[bi].1, tr[len - 1].turn[bi].1);
            let dot: f64 = (0..4).map(|i| (a[i] as f64 / (1u64 << 30) as f64) * (b[i] as f64 / (1u64 << 30) as f64)).sum();
            net.push(dot.clamp(-1.0, 1.0).acos().to_degrees());
        }
        net.sort_by(|a, b| a.total_cmp(b));
        let at = |f: f64| net[((net.len() - 1) as f64 * f) as usize];
        println!("[TURN L={len:>3}] b{bi:<2} | deg per token: fact {:.3} filler {:.3} | key written to key read: {:.1} [{:.1}, {:.1}]", mean(&fact), mean(&fill), at(0.5), at(0.25), at(0.75));
    }
}

/// V11-F: the learned bias per block and head, and z_eff = clamp(z + b, +-4096) at the fact and filler writes.
fn gate_bias(res: &[Trial], len: usize, m: &UorlV10Model, nh: usize) {
    let q = |v: &mut Vec<i64>| {
        v.sort_unstable();
        let at = |f: f64| v[((v.len() - 1) as f64 * f) as usize];
        format!("{} [{}, {}]", at(0.5), at(0.25), at(0.75))
    };
    for h in 0..nh {
        let (mut bs, mut pf, mut pg) = (vec![], vec![], vec![]);
        for (bi, blk) in m.base.blocks.iter().enumerate() {
            let b = blk.w_sh_q[h];
            let e = |t: &Tok| gate_z_eff(t.z[bi][h] as i32, b) as i64;
            let mut f: Vec<i64> = res.iter().map(|r| e(&r.as_ref().unwrap().0[1])).collect();
            let mut g: Vec<i64> = res.iter().flat_map(|r| r.as_ref().unwrap().0[2..len - 1].iter().map(e)).collect();
            bs.push(b as i64);
            pf.extend_from_slice(&f);
            pg.extend_from_slice(&g);
            println!("[ZEFF L={len:>3}] b{bi:<2} h{h} | b_q8 {b} | z_eff fact {} filler {}", q(&mut f), q(&mut g));
        }
        println!("[ZEFF L={len:>3}] ALL h{h} | b_q8 {} | z_eff fact {} filler {}", q(&mut bs), q(&mut pf), q(&mut pg));
    }
}

const GEOM_BLOCKS: std::ops::RangeInclusive<usize> = 2..=5;

/// Studio step 1c: z = (scale * sum_j t_j a_j) >> 8 with t_j in {-1, 0, 1} and a = 4-bit x_norm (a = 3 x), so
/// z = w.a with w_j = t_j * scale / 256 and no bias. Per block: cosine of the mean fact input (t = 1) and the mean
/// filler input (t = 2..L-2). Per head: ||w|| and max |w_j| in weight units (scale / 512, as the trainer's shadow), and
/// where z comes from: the part shared by both means, and the part that separates them.
/// `need`: the smallest relative change of w that moves mean z at the fact to 0 with mean z at filler unchanged.
fn gate_geometry(res: &[Trial], len: usize, m: &UorlV10Model, nh: usize) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    for (gi, bi) in GEOM_BLOCKS.enumerate() {
        let w = &m.base.blocks[bi].w_attn_q;
        let d = w.cols;
        let (mut f, mut g, mut n) = (vec![0f64; d], vec![0f64; d], 0f64);
        let (mut zf, mut zg) = (vec![0f64; nh], vec![0f64; nh]);
        for r in res {
            let tr = &r.as_ref().unwrap().0;
            let put = |s: &mut [f64], z: &mut [f64], t: &Tok| {
                s.iter_mut().zip(&t.act[gi]).for_each(|(s, &a)| *s += a as f64);
                z.iter_mut().zip(&t.z[bi]).for_each(|(s, &v)| *s += v as f64);
            };
            put(&mut f, &mut zf, &tr[1]);
            for t in &tr[2..len - 1] {
                put(&mut g, &mut zg, t);
                n += 1.0;
            }
        }
        let nf = res.len() as f64;
        f.iter_mut().chain(zf.iter_mut()).for_each(|x| *x /= nf);
        g.iter_mut().chain(zg.iter_mut()).for_each(|x| *x /= n);
        let (ff, gg, fg) = (dot(&f, &f), dot(&g, &g), dot(&f, &g));
        println!(
            "[GEOM L={len}] b{bi} | mean x_norm: |fact| {:.2} |filler| {:.2} cos {:+.4} | |fact - filler| {:.2}",
            ff.sqrt() / 3.0, gg.sqrt() / 3.0, fg / (ff * gg).sqrt(), (ff + gg - 2.0 * fg).sqrt() / 3.0
        );
        let mid: Vec<f64> = f.iter().zip(&g).map(|(a, b)| 0.5 * (a + b)).collect();
        let dif: Vec<f64> = f.iter().zip(&g).map(|(a, b)| a - b).collect();
        let perp = (ff - fg * fg / gg).sqrt(); // |fact mean| orthogonal to the filler mean
        for h in 0..nh {
            let s = w.row_scale_q15[h] as f64;
            let row: Vec<f64> = (0..d)
                .map(|c| {
                    let at = |b: &[u64]| ((b[h * w.words_per_row + (c >> 6)] >> (c & 63)) & 1) as f64;
                    (at(&w.pos_bits) - at(&w.neg_bits)) * s / 256.0
                })
                .collect();
            let (nn, nnz) = (dot(&row, &row).sqrt(), row.iter().filter(|&&x| x != 0.0).count());
            let (mz, dz) = (dot(&row, &mid), dot(&row, &dif));
            let zfa = dot(&row, &f);
            println!(
                "[GEOM L={len}] b{bi} h{h} | |w| {:.3} max|w| {:.4} (scale {s} of 256) nonzero {nnz}/{d} | mean z fact {:.1} filler {:.1} (w.mean {:.1} / {:.1}) | shared {mz:+.1} separating {:+.1} | cos(w, shared) {:+.4} cos(w, fact - filler) {:+.4} | need {:.3}",
                nn / 2.0, s / 512.0, zf[h], zg[h], zfa, dot(&row, &g), dz,
                mz / nn / dot(&mid, &mid).sqrt(), dz / nn / dot(&dif, &dif).sqrt(), zfa.abs() / perp / nn
            );
        }
    }
}

type Trial = Option<(Vec<Tok>, Tok, Vec<Vec<i64>>, usize)>;

/// Studio addendum (14 Dec): where key identity disappears, over the same trials.
/// Per (block, head), matched minus mismatched query cosine from each part alone: projection (k_in . q_in)
/// and harmonic (ks>>19 . qs>>19), with the key at t = 1 (the induction target, token v) and at t = 0 (the
/// same token k as the query). Per block: the S^2 basis cosine t = 0 vs the query position (matched /
/// mismatched query token) and the 1-step carry, block input at t = 1 for [k, v] vs [k2, v].
fn separability(res: &[Trial], len: usize, nb: usize, nh: usize, shm: usize) {
    let last = len - 1;
    let mut sep = vec![vec![[0f64; 16]; nh]; nb]; // 8 cosine sums, then 8 counts
    let mut bs = vec![[0f64; 8]; nb]; // sb match, sb mismatch, carry cos, carry rel diff; counts at +4
    for r in res {
        let (tr, mis, carry, _) = r.as_ref().unwrap();
        for bi in 0..nb {
            for h in 0..nh {
                let s = h * shm..(h + 1) * shm;
                let cs = [
                    cos(&tr[1].kin[bi][s.clone()], &tr[last].qin[bi][s.clone()]),
                    cos(&tr[1].kin[bi][s.clone()], &mis.qin[bi][s.clone()]),
                    cos(&tr[1].ksh[bi][s.clone()], &tr[last].qsh[bi][s.clone()]),
                    cos(&tr[1].ksh[bi][s.clone()], &mis.qsh[bi][s.clone()]),
                    cos(&tr[0].kin[bi][s.clone()], &tr[last].qin[bi][s.clone()]),
                    cos(&tr[0].kin[bi][s.clone()], &mis.qin[bi][s.clone()]),
                    cos(&tr[0].ksh[bi][s.clone()], &tr[last].qsh[bi][s.clone()]),
                    cos(&tr[0].ksh[bi][s.clone()], &mis.qsh[bi][s.clone()]),
                ];
                for (i, c) in cs.into_iter().enumerate() {
                    if let Some(c) = c {
                        sep[bi][h][i] += c;
                        sep[bi][h][8 + i] += 1.0;
                    }
                }
            }
            for (i, c) in [cos(&tr[0].sb[bi], &tr[last].sb[bi]), cos(&tr[0].sb[bi], &mis.sb[bi])]
                .into_iter()
                .enumerate()
            {
                if let Some(c) = c {
                    bs[bi][i] += c;
                    bs[bi][4 + i] += 1.0;
                }
            }
            let (a, b) = (&tr[1].xin[bi], &carry[bi]);
            if let Some(c) = cos(a, b) {
                bs[bi][2] += c;
                bs[bi][6] += 1.0;
            }
            let dd: f64 = a.iter().zip(b.iter()).map(|(x, y)| ((x - y) * (x - y)) as f64).sum();
            let aa: f64 = a.iter().map(|x| (x * x) as f64).sum();
            if aa > 0.0 {
                bs[bi][3] += (dd / aa).sqrt();
                bs[bi][7] += 1.0;
            }
        }
    }
    let mean = |s: f64, n: f64| if n > 0.0 { s / n } else { f64::NAN };
    println!(
        "[SEP L={}] check 1 (1-step carry): block input at t=1, [k,v] vs [k2,v]: cos and ||x-x'||/||x|| | check 3b: S^2 basis cos t=0 vs query, matched / mismatched / gap",
        len
    );
    for (bi, x) in bs.iter().enumerate() {
        let (sm, smm) = (mean(x[0], x[4]), mean(x[1], x[5]));
        println!(
            "[SEPB L={:>2}] b{:<2} carry cos {:.6} reldiff {:.5} | sb cos {:+.4} / {:+.4} gap {:+.4}",
            len, bi, mean(x[2], x[6]), mean(x[3], x[7]), sm, smm, sm - smm
        );
    }
    println!(
        "[SEP L={}] checks 2 and 3a: matched - mismatched cosine (n = trials with nonzero vectors) | t=1 key: proj (k_in.q_in) gap, harm (ks>>19.qs>>19) gap | t=0 key (same token): proj gap, harm gap",
        len
    );
    for bi in 0..nb {
        for h in 0..nh {
            let x = &sep[bi][h];
            let g = |i: usize| mean(x[i], x[8 + i]) - mean(x[i + 1], x[9 + i]);
            println!(
                "[SEPH L={:>2}] b{:<2} h{} | t=1 proj {:+.4} (m {:+.3}) harm {:+.4} (m {:+.3}, n {}) | t=0 proj {:+.4} (m {:+.3}) harm {:+.4} (m {:+.3})",
                len, bi, h,
                g(0), mean(x[0], x[8]), g(2), mean(x[2], x[10]), x[10],
                g(4), mean(x[4], x[12]), g(6), mean(x[6], x[14])
            );
        }
    }
}

/// Studio 15 Dec, checks 1A (key radius) and 1B (decay vs overwrite), over the same matched traces.
///
/// RNORM: pre-norm key radius r = ||k_in|| per head (k_in = the token's own raw projection, before QK-Norm),
/// over every token, head and trial. The QK-Norm backward scales the key gradient by about 256 / r.
///
/// SURV (mem_mode >= 2 only): the binding write is the t = 1 write (for S1/S2 its key is k_hat[0], the key
/// token's own key; its value is v_proj at t = 1). For S1/S2 the t = 0 write key is 0, so hmem after t = 0
/// must be all zero and hmem after t = 1 is exactly that write (checked; a nonzero t = 0 hmem is counted).
/// Between that write and the read at t = L-1 there are n = L-2 steps, each `dm = (hmem*decay)>>8` then the
/// delta rule, which acts on the stored key direction as (I - 0.5 k_t k_t^T) with unit k_t (hmem holds 2 k v,
/// the read is q.hmem/4). Per head, medians over trials:
///   decay float   (decay/256)^n;
///   decay int     ||y|| / ||x|| with x the exact t = 1 write (every mode and channel) and y = x after n
///                 integer steps y <- (y*decay)>>8 (floor; negative values stop at -1), and the share of
///                 nonzero elements left with |y| <= 1;
///   erase         ||E k1|| / ||k1||, E = prod_{t=2}^{L-1} (I - beta_t k_t k_t^T), the exact write keys / 256 and
///                 write strengths (beta = 0.5 except V11-C) (float, no rounding; the overwrite part alone);
///   read          q.k1 (no erase), q.E k1, their ratio (trials with |q.k1| > 0.05), q = the read query at
///                 t = L-1, all / 256;
///   total         ratio * decay int, per trial.
fn survival(res: &[Trial], len: usize, nb: usize, nh: usize, shm: usize, dh: usize, mem_mode: u8) {
    let last = len - 1;
    let pct = |v: &[f64], f: f64| v[((v.len() - 1) as f64 * f) as usize];
    println!(
        "[RNORM L={}] pre-norm key radius r = ||k_in|| per head, all tokens/heads/trials: min / p5 / p50 / p95 | share r<64, r<256",
        len
    );
    for bi in 0..nb {
        let mut rs: Vec<f64> = vec![];
        for r in res {
            let (tr, _, _, _) = r.as_ref().unwrap();
            for tok in tr {
                for h in 0..nh {
                    let s: i64 = tok.kin[bi][h * shm..(h + 1) * shm].iter().map(|x| x * x).sum();
                    rs.push((s as f64).sqrt());
                }
            }
        }
        rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let share = |t: f64| rs.iter().filter(|&&x| x < t).count() as f64 * 100.0 / rs.len() as f64;
        println!(
            "[RNORM L={:>3}] b{:<2} min {:7.1} p5 {:7.1} p50 {:7.1} p95 {:7.1} | r<64 {:6.2}% r<256 {:6.2}%",
            len, bi, rs[0], pct(&rs, 0.05), pct(&rs, 0.5), pct(&rs, 0.95), share(64.0), share(256.0)
        );
    }
    if mem_mode < 2 {
        return;
    }
    let n = len - 2;
    let mut bad = 0usize;
    let mut rows = vec![];
    for bi in 0..nb {
        for h in 0..nh {
            let (decay, dden) = head_decay(mem_mode, nh, h);
            let sl = h * shm..(h + 1) * shm;
            let hs = h * shm * dh..(h + 1) * shm * dh;
            let (mut di, mut dz, mut en, mut r0, mut r1, mut ra, mut tot) =
                (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            for r in res {
                let (tr, _, _, _) = r.as_ref().unwrap();
                if mem_mode >= 3 && tr[0].hm[bi][hs.clone()].iter().any(|&x| x != 0) {
                    bad += 1;
                }
                let (mut sx, mut sy, mut nz, mut gone) = (0f64, 0f64, 0usize, 0usize);
                // Mode 5 (V11-A): Q18 values and the round-half-away decay; "gone" = |y| <= 1 Q10 step (256).
                let (q18, unit) = (mem_mode >= 5, if mem_mode >= 5 { 256i64 } else { 1 });
                for &x in &tr[1].hm[bi][hs.clone()] {
                    let mut y = x as i64;
                    for _ in 0..n {
                        if y == 0 || (!q18 && y == -1) {
                            break;
                        }
                        y = decay_step(mem_mode, y, decay);
                    }
                    sx += (x as f64) * (x as f64);
                    sy += (y as f64) * (y as f64);
                    if x != 0 {
                        nz += 1;
                        gone += (y.abs() <= unit) as usize;
                    }
                }
                if sx == 0.0 {
                    continue;
                }
                let d_int = (sy / sx).sqrt();
                di.push(d_int);
                dz.push(gone as f64 * 100.0 / nz as f64);
                let k1: Vec<f64> = tr[1].k[bi][sl.clone()].iter().map(|&x| x as f64 / 256.0).collect();
                let n1 = k1.iter().map(|x| x * x).sum::<f64>().sqrt();
                if n1 == 0.0 {
                    continue;
                }
                let mut u = k1.clone();
                for tok in tr.iter().take(last + 1).skip(2) {
                    let kt: Vec<f64> = tok.k[bi][sl.clone()].iter().map(|&x| x as f64 / 256.0).collect();
                    let dot: f64 = kt.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
                    for (ui, ki) in u.iter_mut().zip(kt.iter()) {
                        *ui -= tok.beta[bi][h] as f64 / 256.0 * dot * ki;
                    }
                }
                en.push(u.iter().map(|x| x * x).sum::<f64>().sqrt() / n1);
                let q: Vec<f64> = tr[last].q[bi][sl.clone()].iter().map(|&x| x as f64 / 256.0).collect();
                let a0: f64 = q.iter().zip(k1.iter()).map(|(a, b)| a * b).sum();
                let a1: f64 = q.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
                r0.push(a0);
                r1.push(a1);
                if a0.abs() > 0.05 {
                    ra.push(a1 / a0);
                    tot.push(a1 / a0 * d_int);
                }
            }
            let m = |v: &mut Vec<f64>| if v.is_empty() { f64::NAN } else { med(v) };
            rows.push(format!(
                "[SURV L={:>3}] b{:<2} h{} d{} | decay float {:.4} int {:.4} gone {:5.1}% | erase {:.4} | read q.k1 {:+.3} q.Ek1 {:+.4} ratio {:+.4} (n {}) | total {:+.5}",
                len, bi, h, decay,
                (decay as f64 / dden as f64).powi(n as i32), m(&mut di), m(&mut dz), m(&mut en),
                m(&mut r0), m(&mut r1), m(&mut ra), ra.len(), m(&mut tot)
            ));
        }
    }
    println!(
        "[SURV L={}] binding write t=1 -> read t={} (n={} steps); t=0 hmem nonzero (S1/S2 must be 0): {} | cols: decay float (d/256)^n, decay int ||y||/||x|| on the exact write, share of elements gone (|y|<=1) | erase ||E k1|| | read q.k1, q.E k1, ratio | total ratio*int",
        len, last, n, bad
    );
    for r in rows {
        println!("{r}");
    }
}

/// Studio 15 Dec V11-A gate 5 (`--surv-synth`, no model): one h7 element (decay 254/256) written as
/// x0 = +-60*256 Q10 units = +-60*256*256 at Q18, decayed with `uor_r4_core::model::decay_q18` (round half away
/// from zero, the trainer's and the CPU model's own rule) for n = L - 2 steps. Passes when
///   * every value is antisymmetric: y(-x0) == -y(x0) at every step;
///   * L = 64 (n = 62) lands at ~37*256 Q10 (float 60*256*(254/256)^62 = 9454.6 = 36.93*256), within 0.5*256;
///   * n = 510 keeps y/x0 within 0.018 +- 0.002 of x0 ((254/256)^510 = 0.01831).
/// The floor (>> 8) and truncating (/ 256) rules on the same Q18 values are printed beside it for reference.
fn surv_synth() -> i32 {
    let d = HEAD_DECAY_Q8_V6[7] as i64;
    let x0 = 60 * 256 * 256i64;
    let run = |x: i64, n: usize, f: &dyn Fn(i64) -> i64| -> (i64, bool) {
        let (mut y, mut ok) = (x, true);
        for _ in 0..n {
            y = f(y);
            ok &= y.abs() <= HMEM_Q18_MAX;
        }
        (y, ok)
    };
    let round = |y: i64| decay_q18(y, d);
    let floor = |y: i64| (y * d) >> 8;
    let trunc = |y: i64| (y * d) / 256;
    let mut pass = true;
    println!("[SURV-SYNTH] h7 decay {d}/256, x0 = +-{} Q18 (+-60*256 Q10)", x0);
    for (n, lo, hi) in [(62usize, 36.5f64, 37.5f64), (510usize, 0.016 * 60.0, 0.020 * 60.0)] {
        let (yp, _) = run(x0, n, &round);
        let (ym, _) = run(-x0, n, &round);
        let sym = (0..=n).all(|k| run(x0, k, &round).0 == -run(-x0, k, &round).0);
        let q10 = yp as f64 / 65536.0; // in units of 256 Q10 = 65536 Q18
        let (yf, yt) = (run(x0, n, &floor).0, run(x0, n, &trunc).0);
        let (yfm, ytm) = (run(-x0, n, &floor).0, run(-x0, n, &trunc).0);
        let ok = sym && q10 >= lo && q10 <= hi;
        pass &= ok;
        println!(
            "[SURV-SYNTH] L={:>3} n={n:>3} | round +{yp} / {ym} = {:+.3}*256 Q10, ratio {:.5} (float {:.5}) symmetric {sym} | floor +{yf} / {yfm} ratio {:.5} | trunc +{yt} / {ytm} ratio {:.5} | want [{lo:.2}, {hi:.2}]*256 -> {}",
            n + 2,
            q10,
            yp as f64 / x0 as f64,
            (d as f64 / 256.0).powi(n as i32),
            yf as f64 / x0 as f64,
            yt as f64 / x0 as f64,
            if ok { "PASS" } else { "FAIL" }
        );
    }
    println!("[SURV-SYNTH] RESULT {}", if pass { "PASS" } else { "FAIL" });
    if pass { 0 } else { 1 }
}

/// `--surv-synth --mem-mode v11d` (Studio 15 Dec, V11-D gate 5): one h7 element decayed with the model's own
/// `decay_q18_q10` at 1023/1024 for n = L - 2 steps, from +-60*256 Q18 units and from +-60*256 Q10 units
/// (= +-60*256*256 Q18, the start value of the V11-A check). Passes when y(-x0) == -y(x0) at every step and the
/// ratio y/x0 is within 0.005 of (1023/1024)^n at L = 64 and L = 512.
fn surv_synth_q10() -> i32 {
    let d = HEAD_DECAY_Q10_V11D[7];
    let mut pass = true;
    for x0 in [60 * 256i64, 60 * 256 * 256] {
        let (mut yp, mut ym, mut sym) = (x0, -x0, true);
        for n in 1..=510usize {
            yp = decay_q18_q10(yp, d);
            ym = decay_q18_q10(ym, d);
            sym &= yp == -ym;
            if n == 62 || n == 510 {
                let (ratio, want) = (yp as f64 / x0 as f64, (d as f64 / 1024.0).powi(n as i32));
                let ok = sym && (ratio - want).abs() <= 0.005;
                pass &= ok;
                println!(
                    "[SURV-SYNTH v11d] h7 {d}/1024 x0 = +-{x0} Q18 | L={:>3} n={n:>3} | {yp} / {ym} ratio {ratio:.5} (float {want:.5}, want +-0.005) symmetric at every step: {sym} -> {}",
                    n + 2,
                    if ok { "PASS" } else { "FAIL" }
                );
            }
        }
    }
    println!("[SURV-SYNTH v11d] RESULT {}", if pass { "PASS" } else { "FAIL" });
    if pass { 0 } else { 1 }
}
