//! Stage 2A: launches of the key-rotor kernels (`rotor_*` in uor_r4_gate1.cu) for the trainer and the checks, and
//! `--rotor-check`, the bit-for-bit comparison of the forward with `uor_r4_core::rotor`.

use crate::cuda_driver::{CUfunction, CUmodule, CudaDriver, DeviceBuf};
use std::ffi::c_void;
use uor_r4_core::{rotor, TierConfig};

fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T) as *mut c_void
}

pub struct RotorKernels {
    dq: CUfunction,
    scan: CUfunction,
    keys: CUfunction,
    torque: CUfunction,
    bwd_scan: CUfunction,
    bwd_scan_planted: CUfunction,
    bwd_carrier: CUfunction,
    grad: CUfunction,
}

/// One block's rotor state, kept from the forward for the backward and the logs.
pub struct RotorBufs<'a> {
    pub dq: DeviceBuf<'a, i32>,
    pub q: DeviceBuf<'a, i32>,
    pub r_len: DeviceBuf<'a, f32>,
}

impl<'a> RotorBufs<'a> {
    /// Empty (one element each) when `on` is false.
    pub fn new(drv: &'a CudaDriver, n_tok: usize, on: bool) -> Result<Self, String> {
        let n = if on { n_tok } else { 1 };
        Ok(Self { dq: drv.alloc_zeros(n * 4)?, q: drv.alloc_zeros(n * 4)?, r_len: drv.alloc_zeros(n)? })
    }
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub b: usize,
    pub t: usize,
    pub d: usize,
    pub nh: usize,
}

impl RotorKernels {
    pub fn load(drv: &CudaDriver, module: CUmodule) -> Result<Self, String> {
        let f = |n: &str| drv.get_function(module, n);
        Ok(Self {
            dq: f("rotor_dq_kernel")?,
            scan: f("rotor_scan_kernel")?,
            keys: f("rotor_keys_kernel")?,
            torque: f("rotor_torque_kernel")?,
            bwd_scan: f("rotor_bwd_scan_kernel")?,
            bwd_scan_planted: f("rotor_bwd_scan_planted_kernel")?,
            bwd_carrier: f("rotor_bwd_carrier_kernel")?,
            grad: f("rotor_grad_kernel")?,
        })
    }

    /// Turns `k_proj` in place. `normed`, `w_rotor` and `k_proj` are kernel parameters (`DeviceBuf::as_param`).
    /// # Safety
    /// The three parameters must point to live device buffers of the shape `s`.
    pub unsafe fn forward(
        &self, drv: &CudaDriver, mem_mode: i32, normed: *mut c_void, w_rotor: *mut c_void, k_proj: *mut c_void,
        st: &mut RotorBufs<'_>, s: Shape,
    ) -> Result<(), String> {
        let n_tok = s.b * s.t;
        let (mut n, mut b, mut t, mut d, mut qk) = (n_tok as i32, s.b as i32, s.t as i32, s.d as i32, (s.nh * 16) as i32);
        let mut fixed = i32::from(mem_mode == rotor::MEM_MODE_ROTOR_FIXED as i32);
        let mut p = [normed, w_rotor, st.dq.as_param(), st.r_len.as_param(), arg(&mut n), arg(&mut d), arg(&mut fixed)];
        drv.launch(self.dq, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
        let mut p = [st.dq.as_param(), st.q.as_param(), arg(&mut b), arg(&mut t)];
        drv.launch(self.scan, (s.b as u32, 1, 1), (32, 1, 1), 0, &mut p)?;
        let mut p = [st.q.as_param(), k_proj, arg(&mut n), arg(&mut qk)];
        drv.launch(self.keys, (n_tok as u32, 1, 1), (qk as u32, 1, 1), 0, &mut p)
    }

    /// After the memory backward and before the key projection's: turns `d_k` back to the raw keys and, for the content
    /// rotor (mode 11), adds its part to `d_carrier` and writes dL/dW to `grad`.
    /// # Safety
    /// The parameters must point to live device buffers of the shape `s`; `fuse` may be a null device pointer.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn backward(
        &self, drv: &CudaDriver, mem_mode: i32, normed: *mut c_void, w_rotor: *mut c_void, kq_sh: *mut c_void,
        kq_r: *mut c_void, d_k: *mut c_void, d_carrier: *mut c_void, grad: *mut c_void, fuse: *mut c_void, slot: i32,
        dr: &mut DeviceBuf<'_, f32>, st: &mut RotorBufs<'_>, s: Shape, planted: bool,
    ) -> Result<(), String> {
        let n_tok = s.b * s.t;
        let (mut n, mut b, mut t, mut d, mut nh, mut slot) = (n_tok as i32, s.b as i32, s.t as i32, s.d as i32, s.nh as i32, slot);
        let mut p = [d_k, kq_sh, kq_r, st.q.as_param(), dr.as_param(), arg(&mut n), arg(&mut d), arg(&mut nh)];
        drv.launch(self.torque, (n_tok as u32, 1, 1), ((s.nh * 16) as u32, 1, 1), 0, &mut p)?;
        if mem_mode != rotor::MEM_MODE_ROTOR as i32 {
            return Ok(());
        }
        let mut p = [dr.as_param(), st.dq.as_param(), st.q.as_param(), st.r_len.as_param(), arg(&mut b), arg(&mut t)];
        drv.launch(if planted { self.bwd_scan_planted } else { self.bwd_scan }, (s.b as u32, 1, 1), (1, 1, 1), 0, &mut p)?;
        let mut p = [dr.as_param(), w_rotor, d_carrier, fuse, arg(&mut slot), arg(&mut n), arg(&mut d)];
        drv.launch(self.bwd_carrier, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
        let mut p = [dr.as_param(), normed, grad, arg(&mut n), arg(&mut d)];
        drv.launch(self.grad, (s.d as u32, 1, 1), (256, 1, 1), 0, &mut p)
    }
}

/// Mean and largest turn per token (|dq|) and mean size of the running turn (|q|), in degrees.
pub fn turn_stats(dq: &[i32], q: &[i32]) -> (f64, f64, f64) {
    let deg = |v: &[i32]| v.chunks_exact(4).map(|x| rotor::turn_degrees([x[0], x[1], x[2], x[3]])).collect::<Vec<_>>();
    let (a, c) = (deg(dq), deg(q));
    let n = a.len().max(1) as f64;
    (a.iter().sum::<f64>() / n, a.iter().copied().fold(0.0, f64::max), c.iter().sum::<f64>() / n)
}

/// `--rotor-check` (gate G6): dq, q and the turned keys of the GPU kernels against `uor_r4_core::rotor` at every training
/// shape, for zero, random and large content rotors and the fixed turn; then 10 repeats that must give the same bits.
pub fn run_rotor_check(cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    let (d, nh) = (cfg.d_model, cfg.num_heads);
    let qk = nh * 16;
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(crate::gate1::GATE1_PTX)?;
    let k = RotorKernels::load(&drv, module)?;
    let mut seed = 0x2A_0001u64;
    let mut next = move || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as i64
    };
    let mut failed = 0usize;
    for (b, t) in [(8usize, 64usize), (24, 512), (12, 1024), (6, 2048)] {
        let n = b * t;
        let normed: Vec<i32> = (0..n * d).map(|_| ((next().rem_euclid(1025) + next().rem_euclid(1025)) - 1024) as i32).collect();
        let keys: Vec<i32> = (0..n * qk).map(|_| (next().rem_euclid(8193) - 4096) as i32).collect();
        let mut d_normed = drv.htod_copy(&normed)?;
        for (name, mode, scale) in [("zero", 11i32, 0i64), ("random +-64", 11, 64), ("random +-2048", 11, 2048), ("fixed turn", 12, 0)] {
            let w: Vec<i16> = if mode == 12 {
                rotor::fixed_turn_weights(2, d)
            } else {
                (0..4 * d).map(|_| if scale == 0 { 0 } else { (next().rem_euclid(2 * scale + 1) - scale) as i16 }).collect()
            };
            let (mut dq, mut q, mut kr) = (Vec::with_capacity(n * 4), Vec::with_capacity(n * 4), keys.clone());
            for row in 0..b {
                let mut s = [1i32 << 30, 0, 0, 0];
                for tok in row * t..(row + 1) * t {
                    let step = rotor::rotor_dq(mode as u8, &normed[tok * d..(tok + 1) * d], &w);
                    s = rotor::rotor_advance(s, step);
                    dq.extend(step);
                    q.extend(s);
                    rotor::rotate_keys(s, &mut kr[tok * qk..(tok + 1) * qk]);
                }
            }
            let mut d_w = drv.htod_copy(&w)?;
            let mut st = RotorBufs::new(&drv, n, true)?;
            let mut d_k = drv.htod_copy(&keys)?;
            let diff = |a: &[i32], b: &[i32]| a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len());
            let mut worst = (0usize, 0usize, 0usize);
            for _ in 0..10 {
                drv.htod_copy_into(&keys, &mut d_k)?;
                drv.zero_buf(&mut st.dq)?;
                drv.zero_buf(&mut st.q)?;
                unsafe { k.forward(&drv, mode, d_normed.as_param(), d_w.as_param(), d_k.as_param(), &mut st, Shape { b, t, d, nh })? };
                drv.synchronize()?;
                let r = (diff(&dq, &drv.dtoh_copy(&st.dq)?), diff(&q, &drv.dtoh_copy(&st.q)?), diff(&kr, &drv.dtoh_copy(&d_k)?));
                worst = (worst.0.max(r.0), worst.1.max(r.1), worst.2.max(r.2));
            }
            let (mean, max, run) = turn_stats(&dq, &q);
            let turned = diff(&keys, &kr);
            let ok = worst == (0, 0, 0) && (scale == 0 && mode == 11) == (turned == 0);
            failed += usize::from(!ok);
            println!(
                "[ROTORCHECK] {name:<14} B={b} T={t}: GPU against CPU, 10 runs, elements that differ: dq {} of {}, q {} of {}, keys {} of {} | turn per token mean {mean:.3} max {max:.3} deg, running turn mean {run:.1} deg{}",
                worst.0, n * 4, worst.1, n * 4, worst.2, n * qk, if ok { "" } else { "  <- FAIL" }
            );
        }
    }
    println!("[ROTORCHECK] RESULT: {failed} of 16 cases failed");
    if failed > 0 {
        return Err("the rotor kernels differ from the CPU rotor".into());
    }
    Ok(())
}

