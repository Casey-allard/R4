//! Read-only CPU probe of the v8/v10 associative-memory path (mix_out), per block.
//!
//! For each block b it runs the exact integer forward (`UorlV10Model::forward_step`) on a copy of the
//! model whose block list is cut after b, so after every token the state's per-step buffers
//! (`q_proj`, `k_proj`, `v_proj`, `mix_acc`) hold block b's values and `harmonic_mem[b]` its memory.
//! Blocks 0..=b are unchanged, so block b sees exactly the input it sees in the full model.
//! It recomputes k_sh / q_sh (the sh-path part plus the projection, clamped) the way the forward does,
//! and mix_out = clamp((acc * w_sh_out) >> 10, +-512). Nothing is written to the model or any file.
//!
//! Usage: memprobe MODEL.uor-lut TOKENS.u16 [N_TOKENS=64] [OFFSET=0]

use std::fs;
use uor_r4_core::v10::UorlV10Model;
use uor_r4_core::{eval_spherical_harmonics_l4_q15, hopf_project_q30, SpeakerPhase, SPHERICAL_HARMONICS_L4};

#[derive(Default)]
struct Acc {
    s2: f64,
    n: f64,
    max: f64,
}
impl Acc {
    fn add(&mut self, v: f64) {
        self.s2 += v * v;
        self.n += 1.0;
        self.max = self.max.max(v.abs());
    }
    fn rms(&self) -> f64 {
        if self.n > 0.0 { (self.s2 / self.n).sqrt() } else { 0.0 }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: memprobe MODEL.uor-lut TOKENS.u16 [N_TOKENS=64] [OFFSET=0]");
        std::process::exit(2);
    }
    let raw = fs::read(&args[1]).expect("read model");
    let n_tok: usize = args.get(3).map(|s| s.parse().expect("N_TOKENS")).unwrap_or(64);
    let offset: usize = args.get(4).map(|s| s.parse().expect("OFFSET")).unwrap_or(0);
    let tok_bytes = fs::read(&args[2]).expect("read tokens");
    let tokens: Vec<u32> = tok_bytes[offset * 2..(offset + n_tok) * 2]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
        .collect();
    let full = UorlV10Model::from_bytes(&raw).expect("v10 model");
    let h = &full.base.header;
    let (d, nh, shm, nb) = (h.d_model as usize, h.num_heads as usize, (h.sh_modes as usize).max(1), full.base.blocks.len());
    let d_head = d / nh;
    println!(
        "[MEMPROBE] model={} version={} blocks={} d={} heads={} sh_modes={} tokens={} offset={} (User phase, no Clifford store)",
        args[1], h.version, nb, d, nh, shm, n_tok, offset
    );
    println!("[MEMPROBE] chain: wr=(k_sh*v)>>6 -> hmem=clamp(((hmem*decay)>>8)*(256-|k|)>>8 + wr, +-16384) -> acc+=(q_sh*hmem)>>12 -> mix=clamp((acc*w_sh_out)>>10, +-512)");
    for b in 0..nb {
        let mut m = full.clone();
        m.base.blocks.truncate(b + 1);
        let blk = &full.base.blocks[b];
        let mut st = m.new_state();
        let (mut ksh_sh, mut ksh_proj, mut ksh, mut qsh_sh, mut qsh_proj, mut qsh) =
            (Acc::default(), Acc::default(), Acc::default(), Acc::default(), Acc::default(), Acc::default());
        let (mut vproj, mut wr, mut hmem, mut acc, mut mix, mut hm_last) =
            (Acc::default(), Acc::default(), Acc::default(), Acc::default(), Acc::default(), Acc::default());
        let mut sh = [0i16; SPHERICAL_HARMONICS_L4];
        for (t, &tok) in tokens.iter().enumerate() {
            let _ = m.forward_step(&mut st, tok, SpeakerPhase::User, false);
            let hopf = hopf_project_q30(st.s3_states[b]);
            eval_spherical_harmonics_l4_q15(hopf.base_s2, &mut sh);
            let mut k_full = vec![0i64; nh * shm];
            for hm in 0..nh * shm {
                let w_off = hm * SPHERICAL_HARMONICS_L4;
                let (mut ks, mut qs) = (0i64, 0i64);
                for j in 0..SPHERICAL_HARMONICS_L4 {
                    ks += blk.w_sh_k[w_off + j] as i64 * sh[j] as i64;
                    qs += blk.w_sh_q[w_off + j] as i64 * sh[j] as i64;
                }
                let (kp, qp) = (st.k_proj[hm] as i64, st.q_proj[hm] as i64);
                let k = ((ks >> 19) + kp).clamp(-256, 256);
                let q = ((qs >> 19) + qp).clamp(-256, 256);
                k_full[hm] = k;
                ksh_sh.add((ks >> 19) as f64);
                ksh_proj.add(kp as f64);
                ksh.add(k as f64);
                qsh_sh.add((qs >> 19) as f64);
                qsh_proj.add(qp as f64);
                qsh.add(q as f64);
            }
            for c in 0..d {
                let v = (st.v_proj[c] as i64).clamp(-2048, 2048);
                vproj.add(v as f64);
                let head = c / d_head;
                for mm in 0..shm {
                    wr.add(((k_full[head * shm + mm] * v) >> 6) as f64);
                }
                let a = st.mix_acc[c] as i64;
                acc.add(a as f64);
                mix.add(((a * blk.w_sh_out[c] as i64) >> 10).clamp(-512, 512) as f64);
            }
            for &x in &st.harmonic_mem[b] {
                hmem.add(x as f64);
                if t + 1 == tokens.len() {
                    hm_last.add(x as f64);
                }
            }
        }
        let mut wso = Acc::default();
        for &w in &blk.w_sh_out {
            wso.add(w as f64 / 1024.0);
        }
        println!(
            "[MEMPROBE] b{:2} | k_sh rms={:.2} max={:.0} (sh part {:.2}, k_proj {:.2}) | q_sh rms={:.2} max={:.0} (sh part {:.2}, q_proj {:.2}) | v_proj rms={:.1} max={:.0} | write (k*v)>>6 rms={:.1} | hmem rms={:.1} max={:.0} (last token {:.1}) | acc rms={:.2} max={:.0} | w_sh_out gain rms={:.4} max={:.4} | mix_out rms={:.3} max={:.0}",
            b, ksh.rms(), ksh.max, ksh_sh.rms(), ksh_proj.rms(), qsh.rms(), qsh.max, qsh_sh.rms(), qsh_proj.rms(),
            vproj.rms(), vproj.max, wr.rms(), hmem.rms(), hmem.max, hm_last.rms(), acc.rms(), acc.max,
            wso.rms(), wso.max, mix.rms(), mix.max
        );
    }
}
