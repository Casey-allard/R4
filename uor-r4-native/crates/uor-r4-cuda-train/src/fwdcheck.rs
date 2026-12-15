//! Forward determinism check (`--fwd-check`) for the QKN memory kernels, mem_mode 1..=9 (Studio ruling, 15 Dec).
//!
//! The forward pass is integer-only, so on fixed inputs every run must give the same bits. Each mode runs once as
//! the reference and then REPEATS more times. In every second repeat the input rows that the mode never uses are
//! perturbed (q_in for the tied modes 4..=6, the q_in rows past the per-head gate input for modes 7 to 9); modes
//! 1..=3 use all of q_in and are repeated unchanged. A repeat passes only if the output carrier, the saved hmem and
//! the saved keys are bit-identical to the reference, which also makes the loss difference exactly 0.0.
//!
//! It runs at the gradcheck shape and at every training shape: the kernels are only under real contention with many
//! blocks, and the 1 x 32 parity smoke does not see an ordering bug. This is a determinism check, not a correctness
//! check (the GPU == CPU parity smoke covers that).

use crate::cuda_driver::{CUdeviceptr, CudaDriver};
use crate::gate1::GATE1_PTX;
use std::ffi::c_void;
use uor_r4_core::TierConfig;

/// The bar is 10/10. The missing barrier showed in only 4 of 240 repeats, so 10 per case would usually miss it.
const REPEATS: usize = 50;
const SHAPES: [(usize, usize); 4] = [(8, 64), (24, 512), (12, 1024), (6, 2048)];

fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T) as *mut c_void
}

/// SplitMix64, as in gradcheck.rs.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unif(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normals(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n)
            .map(|_| {
                let (u1, u2) = (self.unif(), self.unif());
                (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos() * scale
            })
            .collect()
    }
    fn normals_i32(&mut self, n: usize, scale: f64) -> Vec<i32> {
        self.normals(n, scale).into_iter().map(|x| x as i32).collect()
    }
}

fn n_diff<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

pub fn run_fwd_check(cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    let (d, nh) = (cfg.d_model, cfg.num_heads);
    if d > 512 || d % nh != 0 || nh * 16 > d {
        return Err(format!("fwd check needs d_model <= 512 and num_heads * 16 <= d_model (got d={d}, heads={nh})").into());
    }
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    let mut failed = 0usize;
    for (b, t) in SHAPES {
        let n_tok = b * t;
        let mut rng = Rng(0xF0_0D ^ n_tok as u64);
        let normed_h = rng.normals_i32(n_tok * d, 256.0);
        let v_h = rng.normals_i32(n_tok * d, 300.0);
        let w_conv_h: Vec<i16> = rng.normals(4 * d, 150.0).into_iter().map(|x| x as i16).collect();
        let w_out_h: Vec<i16> = (0..d).map(|_| 300 + (rng.next_u64() % 601) as i16).collect();
        let g: Vec<f64> = rng.normals(n_tok * d, 0.05);
        let mut normed = drv.htod_copy(&normed_h)?;
        let mut v_in = drv.htod_copy(&v_h)?;
        let mut w_conv = drv.htod_copy(&w_conv_h)?;
        let mut w_out = drv.htod_copy(&w_out_h)?;
        for mode in 1i32..=9 {
            let dk = if mode >= 6 { 16usize } else { 8 };
            let qk = nh * dk;
            let func = drv.get_function(
                module,
                match mode {
                    1..=5 => "hopf_qkn_seq_fwd_kernel",
                    6 => "hopf_qkn_seq_fwd_dk16_kernel",
                    7 => "hopf_qkn_seq_fwd_dk16_gate_kernel",
                    8 => "hopf_qkn_seq_fwd_dk16_gate_q10_kernel",
                    _ => "hopf_qkn_seq_fwd_dk16_gate_q10_l3_kernel",
                },
            )?;
            let k_h = rng.normals_i32(n_tok * qk, 60.0);
            let q_h = rng.normals_i32(n_tok * qk, 60.0);
            // First q_in column (per token) that this mode does not read; qk = all columns are read.
            let unused_from = match mode { 1..=3 => qk, 4..=6 => 0, _ => nh };
            let mut q_pert = q_h.clone();
            for row in q_pert.chunks_mut(qk) {
                for x in &mut row[unused_from..] {
                    *x += if rng.next_u64() & 1 == 1 { 32 } else { -32 };
                }
            }
            let mut k_in = drv.htod_copy(&k_h)?;
            let mut q_in = drv.htod_copy(&q_h)?;
            let mut carriers = drv.alloc_zeros::<i32>(n_tok * d)?;
            let mut kq_sh = drv.alloc_zeros::<i16>(n_tok * nh * 2 * dk)?;
            let mut kq_r = drv.alloc_zeros::<f32>(n_tok * nh * 2)?;
            // Modes 1..=4 store int16 and modes 5..=9 int32; either way the buffer is compared as raw 32-bit words.
            let mut hmem = drv.alloc_zeros::<i32>(if mode >= 5 { n_tok * d * dk } else { n_tok * d * dk / 2 })?;
            let mut null: CUdeviceptr = 0;
            let (mut b_i, mut t_i, mut d_i, mut nh_i, mut mm) = (b as i32, t as i32, d as i32, nh as i32, mode);
            let mut reference: Option<(Vec<i32>, Vec<i32>, Vec<i16>)> = None;
            let (mut bad, mut max_c, mut max_h, mut max_k, mut max_l) = (0usize, 0usize, 0usize, 0usize, 0.0f64);
            for rep in 0..=REPEATS {
                let perturbed = rep > 0 && rep % 2 == 0;
                drv.htod_copy_into(if perturbed { &q_pert } else { &q_h }, &mut q_in)?;
                drv.zero_buf(&mut carriers)?;
                drv.zero_buf(&mut hmem)?;
                drv.zero_buf(&mut kq_sh)?;
                let np = arg(&mut null);
                let mut p = [
                    normed.as_param(), carriers.as_param(), q_in.as_param(), k_in.as_param(), v_in.as_param(),
                    w_conv.as_param(), np, np, np, w_out.as_param(), kq_sh.as_param(), np, hmem.as_param(),
                    arg(&mut b_i), arg(&mut t_i), arg(&mut d_i), arg(&mut nh_i), kq_r.as_param(), arg(&mut mm),
                ];
                unsafe { drv.launch(func, (b as u32, 1, 1), (d as u32, 1, 1), 0, &mut p)? };
                drv.synchronize()?;
                let out = (drv.dtoh_copy(&carriers)?, drv.dtoh_copy(&hmem)?, drv.dtoh_copy(&kq_sh)?);
                match &reference {
                    None => {
                        if out.0.iter().all(|&x| x == 0) || out.1.iter().all(|&x| x == 0) {
                            return Err(format!("mode {mode} B={b} T={t}: the reference run wrote no output").into());
                        }
                        reference = Some(out);
                    }
                    Some(r) => {
                        let (c, h, k) = (n_diff(&r.0, &out.0), n_diff(&r.1, &out.1), n_diff(&r.2, &out.2));
                        let l: f64 = r.0.iter().zip(&out.0).zip(&g).map(|((&x, &y), &gi)| gi * (y as f64 - x as f64) / 256.0).sum();
                        bad += usize::from(c + h + k > 0);
                        max_c = max_c.max(c);
                        max_h = max_h.max(h);
                        max_k = max_k.max(k);
                        max_l = max_l.max(l.abs());
                    }
                }
            }
            failed += usize::from(bad > 0);
            println!(
                "[FWDCHECK] mode {mode} B={b} T={t}: {}/{REPEATS} repeats bit-identical | unused q_in perturbed in {} | worst repeat: carrier {max_c} hmem {max_h} keys {max_k} elements differ, |loss diff| {max_l:e}{}",
                REPEATS - bad, if unused_from < qk { REPEATS / 2 } else { 0 }, if bad > 0 { "  <- FAIL" } else { "" }
            );
        }
    }
    println!("[FWDCHECK] RESULT: {failed} of {} mode/shape cases not deterministic", 9 * SHAPES.len());
    if failed > 0 {
        return Err("forward pass is not deterministic".into());
    }
    Ok(())
}
