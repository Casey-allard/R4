//! Forward determinism check (`--fwd-check`) for the QKN memory kernels, mem_mode 1..=10 (Studio ruling, 15 Dec).
//!
//! The forward pass is integer-only, so on fixed inputs every run must give the same bits. Each mode runs once as
//! the reference and then REPEATS more times. In every second repeat the input rows that the mode never uses are
//! perturbed (q_in for the tied modes 4..=6, the q_in rows past the per-head gate input for modes 7 to 10); modes
//! 1..=3 use all of q_in and are repeated unchanged. A repeat passes only if the output carrier, the saved hmem and
//! the saved keys are bit-identical to the reference, which also makes the loss difference exactly 0.0.
//!
//! It runs at the gradcheck shape and at every training shape: the kernels are only under real contention with many
//! blocks, and the 1 x 32 parity smoke does not see an ordering bug. This is a determinism check, not a correctness
//! check (the GPU == CPU parity smoke covers that).

use crate::cuda_driver::{CUdeviceptr, CudaDriver};
use crate::gate1::{qkn_launch_dims, GATE1_PTX};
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

/// V11-F: num_heads random gate biases in +-256.
fn random_bias(rng: &mut Rng, nh: usize) -> Vec<i16> {
    (0..nh).map(|_| (rng.next_u64() % 513) as i16 - 256).collect()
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
        for mode in 1i32..=10 {
            let dk = if mode >= 6 { 16usize } else { 8 };
            let qk = nh * dk;
            let func = drv.get_function(
                module,
                match mode {
                    1..=5 => "hopf_qkn_seq_fwd_kernel",
                    6 => "hopf_qkn_seq_fwd_dk16_kernel",
                    7 => "hopf_qkn_seq_fwd_dk16_gate_kernel",
                    8 => "hopf_qkn_seq_fwd_dk16_gate_q10_kernel",
                    9 => "hopf_qkn_seq_fwd_dk16_gate_q10_l3_kernel",
                    _ => "hopf_qkn_seq_fwd_dk16_gate_q10_l3_bias_kernel",
                },
            )?;
            let k_h = rng.normals_i32(n_tok * qk, 60.0);
            let q_h = rng.normals_i32(n_tok * qk, 60.0);
            let mut bias = drv.htod_copy(&random_bias(&mut rng, nh))?; // V11-F gate bias, read by mode 10 only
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
                let bp = if mode == 10 { bias.as_param() } else { np };
                let mut p = [
                    normed.as_param(), carriers.as_param(), q_in.as_param(), k_in.as_param(), v_in.as_param(),
                    w_conv.as_param(), np, np, bp, w_out.as_param(), kq_sh.as_param(), np, hmem.as_param(),
                    arg(&mut b_i), arg(&mut t_i), arg(&mut d_i), arg(&mut nh_i), kq_r.as_param(), arg(&mut mm),
                ];
                let (grid, block) = qkn_launch_dims(b, d, nh);
                unsafe { drv.launch(func, grid, block, 0, &mut p)? };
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
    println!("[FWDCHECK] RESULT: {failed} of {} mode/shape cases not deterministic", 10 * SHAPES.len());
    if failed > 0 {
        return Err("forward pass is not deterministic".into());
    }
    Ok(())
}

/// FNV-1a over the raw bytes of a host buffer.
fn fnv<T: Copy>(v: &[T]) -> u64 {
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    bytes.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01B3))
}

fn l2(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

/// `--mem-equiv`: hashes of every output of the QKN memory kernels, forward and backward, for modes 1..=10 on fixed
/// inputs. Two builds whose kernels do the same arithmetic print the same `[EQUIV]` lines, so a diff of the two logs
/// is a bit-for-bit comparison at the training shapes (the parity smoke is 1 x 32 only). grad_w_conv and grad_w_sh_out
/// are float atomicAdd sums over the batch, so their last bits depend on block order: they are hashed at B = 1 and
/// given as norms (`~`, compare with a tolerance) at B > 1. `mode 10b0` is V11-F with every bias 0 on mode 9's inputs, so
/// its lines must equal mode 9's; `mode 10` has random biases. `[BIAS]` compares the bias gradient with the sum of the
/// per-token gradients it is built from. The large d_carrier scale makes the +-4 fuses fire.
pub fn run_mem_equiv(cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    let (d, nh) = (cfg.d_model, cfg.num_heads);
    if d > 512 || d % nh != 0 || nh * 16 > d {
        return Err(format!("mem equiv needs d_model <= 512 and num_heads * 16 <= d_model (got d={d}, heads={nh})").into());
    }
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    for (b, t) in [(1usize, 2048usize), (24, 512), (12, 1024), (6, 2048)] {
        let n_tok = b * t;
        let mut rng = Rng(0xE9_01 ^ ((b as u64) << 32) ^ t as u64);
        let mut normed = drv.htod_copy(&rng.normals_i32(n_tok * d, 256.0))?;
        let mut v_in = drv.htod_copy(&rng.normals_i32(n_tok * d, 900.0))?;
        let w_conv_h: Vec<i16> = rng.normals(4 * d, 250.0).into_iter().map(|x| x as i16).collect();
        let w_out_h: Vec<i16> = rng.normals(d, 2048.0).into_iter().map(|x| x.clamp(-16384.0, 16384.0) as i16).collect();
        let mut w_conv = drv.htod_copy(&w_conv_h)?;
        let mut w_out = drv.htod_copy(&w_out_h)?;
        let dcar_unit: Vec<f64> = rng.normals(n_tok * d, 1.0);
        let mut last_kq: (Vec<i32>, Vec<i32>) = Default::default();
        for case in 1i32..=11 {
            let mode = case.min(10);
            let label = if case == 10 { "10b0".to_string() } else { mode.to_string() };
            let dk = if mode >= 6 { 16usize } else { 8 };
            let qk = nh * dk;
            let sfx = match mode { 1..=5 => "", 6 => "_dk16", 7 => "_dk16_gate", 8 => "_dk16_gate_q10", 9 => "_dk16_gate_q10_l3", _ => "_dk16_gate_q10_l3_bias" };
            let fwd = drv.get_function(module, &format!("hopf_qkn_seq_fwd{sfx}_kernel"))?;
            let bwd = drv.get_function(module, &format!("hopf_qkn_seq_bwd{sfx}_kernel"))?;
            if case != 10 {
                let k_h = rng.normals_i32(n_tok * qk, 60.0);
                last_kq = (k_h, rng.normals_i32(n_tok * qk, 120.0));
            }
            let mut k_in = drv.htod_copy(&last_kq.0)?;
            let mut q_in = drv.htod_copy(&last_kq.1)?;
            let mut bias = drv.htod_copy(&if case == 11 { random_bias(&mut rng, nh) } else { vec![0i16; nh] })?;
            let mut carriers = drv.alloc_zeros::<i32>(n_tok * d)?;
            let mut kq_sh = drv.alloc_zeros::<i16>(n_tok * nh * 2 * dk)?;
            let mut kq_r = drv.alloc_zeros::<f32>(n_tok * nh * 2)?;
            let mut hmem = drv.alloc_zeros::<i32>(if mode >= 5 { n_tok * d * dk } else { n_tok * d * dk / 2 })?;
            let mut null: CUdeviceptr = 0;
            let (mut b_i, mut t_i, mut d_i, mut nh_i, mut mm, mut slot) = (b as i32, t as i32, d as i32, nh as i32, mode, 0i32);
            let np = arg(&mut null);
            let (grid, block) = qkn_launch_dims(b, d, nh);
            let bp = if mode == 10 { bias.as_param() } else { np };
            let mut p = [
                normed.as_param(), carriers.as_param(), q_in.as_param(), k_in.as_param(), v_in.as_param(),
                w_conv.as_param(), np, np, bp, w_out.as_param(), kq_sh.as_param(), np, hmem.as_param(),
                arg(&mut b_i), arg(&mut t_i), arg(&mut d_i), arg(&mut nh_i), kq_r.as_param(), arg(&mut mm),
            ];
            unsafe { drv.launch(fwd, grid, block, 0, &mut p)? };
            drv.synchronize()?;
            println!(
                "[EQUIV] fwd mode {label} B={b} T={t}: carrier {:016x} hmem {:016x} keys {:016x} r/z {:016x}",
                fnv(&drv.dtoh_copy(&carriers)?), fnv(&drv.dtoh_copy(&hmem)?), fnv(&drv.dtoh_copy(&kq_sh)?), fnv(&drv.dtoh_copy(&kq_r)?)
            );
            for scale in [0.02f64, 1.0] {
                let dcar_h: Vec<f32> = dcar_unit.iter().map(|&x| (x * scale) as f32).collect();
                let mut dcar = drv.htod_copy(&dcar_h)?;
                let mut dq = drv.alloc_zeros::<f32>(n_tok * qk)?;
                let mut dkk = drv.alloc_zeros::<f32>(n_tok * qk)?;
                let mut dv = drv.alloc_zeros::<f32>(n_tok * d)?;
                let mut gwc = drv.alloc_zeros::<f32>(4 * d)?;
                let mut gwo = drv.alloc_zeros::<f32>(d)?;
                let mut fuse = drv.alloc_zeros::<u32>(4)?;
                let mut gt4 = drv.alloc_zeros::<u32>(1)?;
                let mut gbias = drv.alloc_zeros::<f32>(nh)?;
                let gp = if mode == 10 { gbias.as_param() } else { np };
                let mut p = [
                    normed.as_param(), v_in.as_param(), kq_sh.as_param(), np, hmem.as_param(), w_conv.as_param(),
                    w_out.as_param(), dcar.as_param(), dq.as_param(), dkk.as_param(), dv.as_param(), gwc.as_param(),
                    gwo.as_param(), gp, np, fuse.as_param(), arg(&mut slot), arg(&mut b_i), arg(&mut t_i),
                    arg(&mut d_i), arg(&mut nh_i), kq_r.as_param(), arg(&mut mm), gt4.as_param(),
                ];
                unsafe { drv.launch(bwd, grid, block, 0, &mut p)? };
                drv.synchronize()?;
                let (q, k, v) = (drv.dtoh_copy(&dq)?, drv.dtoh_copy(&dkk)?, drv.dtoh_copy(&dv)?);
                if [&q, &k, &v].iter().any(|x| x.iter().any(|y| !y.is_finite())) || l2(&k) == 0.0 || l2(&v) == 0.0 {
                    return Err(format!("mode {mode} B={b} T={t}: zero or non-finite backward output").into());
                }
                let (c, o) = (drv.dtoh_copy(&gwc)?, drv.dtoh_copy(&gwo)?);
                let g = if b == 1 {
                    format!("w_conv {:016x} w_out {:016x}", fnv(&c), fnv(&o))
                } else {
                    format!("w_conv ~{:.6e} w_out ~{:.6e}", l2(&c), l2(&o))
                };
                println!(
                    "[EQUIV] bwd mode {label} B={b} T={t} scale {scale}: d_carrier {:016x} d_q {:016x} d_k {:016x} d_v {:016x} fuses {:?} {g}",
                    fnv(&drv.dtoh_copy(&dcar)?), fnv(&q), fnv(&k), fnv(&v), drv.dtoh_copy(&fuse)?
                );
                println!("[GT4] bwd mode {label} B={b} T={t} scale {scale}: dhmem past +-4: {}", drv.dtoh_copy(&gt4)?[0]);
                if mode == 10 {
                    let gb = drv.dtoh_copy(&gbias)?;
                    let rel = (0..nh)
                        .map(|h| {
                            let (s, a) = q.iter().skip(h).step_by(qk).fold((0f64, 0f64), |(s, a), &x| (s + x as f64, a + x.abs() as f64));
                            let root = ((d / nh) as f64).sqrt();
                            (gb[h] as f64 - root * s).abs() / (root * a).max(1e-30)
                        })
                        .fold(0.0, f64::max);
                    println!("[BIAS] bwd mode {label} B={b} T={t} scale {scale}: norm {:.6e} | largest relative gap to the per-token sum {rel:.2e}", l2(&gb));
                    if !(rel < 1e-4) || l2(&gb) == 0.0 {
                        return Err(format!("mode {label} B={b} T={t}: bias gradient is not the per-token sum").into());
                    }
                }
            }
        }
    }
    println!("[EQUIV] DONE");
    Ok(())
}
