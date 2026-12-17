//! P1 gradient check (`--grad-check`): finite differences against the trainer's own CUDA kernels.
//!
//! Builds a 2-block chain of the v8 temporal mixer exactly as the trainer runs it,
//!   [pre-block norm (pack_rms_int4) -> hopf_sh_seq_fwd -> mid-block norm (pack_rms_int4, overwrite)
//!    -> + fixed residual (stands in for the expert add)] x 2,
//! takes L = sum(g * carrier_out / 256) for a fixed random g, and compares directional central finite
//! differences of L with four analytic backwards built from the real kernels:
//!   v19         hopf_sh_seq_bwd_kernel + centered_rmsnorm_bwd_kernel (the shipped v19 path)
//!   v19+norm    hopf_sh_seq_bwd_kernel + centered_rmsnorm_bwd_inscale_kernel (--norm-true-scale)
//!   exact       hopf_sh_seq_bwd_exact_kernel + centered_rmsnorm_bwd_kernel (--carrier-exact-bwd)
//!   exact+norm  both flags
//! in an unsaturated setting and a saturated one (w_conv near its 2.0 cap, as in the v19 control at
//! step 5,000), checking the gradients wrt the input carrier, w_conv, w_sh_out, v, k and q of each block.
//! Also cross-checks hopf_clamp_stats_kernel against a host recount.
//!
//! Not covered, by construction: the rotor -> spherical-harmonic path (w_rotor = 0 here; the trainer has
//! no backward through it), and the int4 straight-through q/k/v projections (q/k/v are fixed inputs here;
//! finite differences cannot check a straight-through estimator). The d_q/d_k outputs carry the v19
//! 1/sqrt(d_head) factor in every arm, so their expected slope is 1/sqrt(d_head), not 1.

use crate::cuda_driver::{CUdeviceptr, CUfunction, CUmodule, CudaDriver, DeviceBuf};
use crate::gate1::{qkn_launch_dims, GATE1_PTX};
use crate::rotor_gpu::{turn_stats, RotorBufs, RotorKernels, Shape};
use std::ffi::c_void;
use uor_r4_core::TierConfig;

const SH_MODES: usize = 8;
const SH_L4: usize = 25;
const ACT_PLANES: usize = 3;
const N_STATS: usize = 6;

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T) as *mut c_void
}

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
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.unif(), self.unif());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    fn range(&mut self, lo: i64, hi_incl: i64) -> i64 {
        lo + (self.next_u64() % ((hi_incl - lo + 1) as u64)) as i64
    }
    fn sign(&mut self) -> i64 {
        if self.next_u64() & 1 == 1 { 1 } else { -1 }
    }
}

#[derive(Clone)]
struct BlockParams {
    w_conv: Vec<i16>,  // [4 * d] Q10
    w_sh_out: Vec<i16>, // [d] Q10
    v_in: Vec<i32>,    // [n_tok * d] Q8
    k_in: Vec<i32>,    // [n_tok * qk] Q8
    q_in: Vec<i32>,    // [n_tok * qk] Q8
    resid: Vec<i32>,   // [n_tok * d] Q8
    gate_bias: Vec<i16>, // [nh] Q8, V11-F only (empty otherwise)
    rotor: Vec<i16>,     // [4 * d] Q10, Stage 2A only (empty otherwise)
}

#[derive(Clone, Copy, PartialEq)]
enum Target {
    Input,
    WConv(usize),
    WShOut(usize),
    V(usize),
    K(usize),
    Q(usize),
    /// V11-C: the write-gate input z (q_in rows 0..num_heads).
    Z(usize),
    /// V11-F: the per-head gate bias.
    GateBias(usize),
    /// Stage 2A: the content-rotor weights.
    Rotor(usize),
}

struct Kern {
    pack: CUfunction,
    hopf_fwd: CUfunction,
    row_rms: CUfunction,
    norm_bwd: CUfunction,
    norm_bwd_inscale: CUfunction,
    hopf_bwd: CUfunction,
    hopf_bwd_exact: CUfunction,
    clamp_stats: CUfunction,
    qkn_fwd: CUfunction,
    qkn_bwd: CUfunction,
    /// V11-C (mem_mode 7) write-gate kernels.
    qkn_gate_fwd: CUfunction,
    qkn_gate_bwd: CUfunction,
    /// V11-D (mem_mode 8): the write-gate kernels with the Q10 decays.
    qkn_gate_q10_fwd: CUfunction,
    qkn_gate_q10_bwd: CUfunction,
    /// V11-E (mem_mode 9): the V11-D kernels with the cubic write gate.
    qkn_gate_l3_fwd: CUfunction,
    qkn_gate_l3_bwd: CUfunction,
    /// V11-F (mem_mode 10): the V11-E kernels with the per-head gate bias.
    qkn_gate_bias_fwd: CUfunction,
    qkn_gate_bias_bwd: CUfunction,
    /// Stage 2A (mem_mode 11): the key rotor in front of the V11-F kernels.
    rotor: RotorKernels,
}

struct Saved<'a> {
    normed: DeviceBuf<'a, i32>,
    exp_normed: DeviceBuf<'a, i32>,
    kq_sh: DeviceBuf<'a, i16>,
    sh_basis: DeviceBuf<'a, i16>,
    hmem: DeviceBuf<'a, i16>,
    /// V11-A (mem_mode 5): Q18 hmem as i32.
    hmem_q18: DeviceBuf<'a, i32>,
    kq_r: DeviceBuf<'a, f32>,
    rms_pre: DeviceBuf<'a, f32>,
    rms_mid: DeviceBuf<'a, f32>,
    w_conv: DeviceBuf<'a, i16>,
    w_sh_out: DeviceBuf<'a, i16>,
    v_in: DeviceBuf<'a, i32>,
    k_in: DeviceBuf<'a, i32>,
    q_in: DeviceBuf<'a, i32>,
    gate_bias: DeviceBuf<'a, i16>,
    w_rotor: DeviceBuf<'a, i16>,
    rot: RotorBufs<'a>,
}

/// Analytic gradients of one arm: wrt input carrier (per unit of c/256) and per block.
struct Analytic {
    d_input: Vec<f32>,
    g_wconv: Vec<Vec<f32>>,
    g_wout: Vec<Vec<f32>>,
    d_v: Vec<Vec<f32>>,
    d_k: Vec<Vec<f32>>,
    d_q: Vec<Vec<f32>>,
    g_bias: Vec<Vec<f32>>,
    g_rotor: Vec<Vec<f32>>,
    gain: Vec<(usize, f64, f64)>,
    fuses: Vec<[u32; 4]>,
}

struct Harness<'a> {
    drv: &'a CudaDriver,
    k: Kern,
    b: usize,
    t: usize,
    d: usize,
    nh: usize,
    n_tok: usize,
    qk: usize,
    carriers: DeviceBuf<'a, i32>,
    act_pos: DeviceBuf<'a, u64>,
    act_neg: DeviceBuf<'a, u64>,
    w_rotor: DeviceBuf<'a, i16>,
    w_sh_kq: DeviceBuf<'a, i16>,
    saved: Vec<Saved<'a>>,
    stats: DeviceBuf<'a, u64>,
    null_ptr: CUdeviceptr,
    /// 0 = v10 mixer kernels; 1|2 = QKN D1|D2 kernels (hopf_qkn_seq_fwd/bwd).
    mem_mode: i32,
    /// Content modes per head: 8, or 16 for the V11-B harness (the *_dk16 QKN kernels).
    shm: usize,
    /// Stage 2A: use the rotor backward with the planted defect.
    planted: bool,
}

fn rms_f32(v: &[f32]) -> f64 {
    (v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (v.len().max(1) as f64)).sqrt()
}

impl<'a> Harness<'a> {
    fn upload(&mut self, blocks: &[BlockParams]) -> Result<(), String> {
        for (bi, bp) in blocks.iter().enumerate() {
            let s = &mut self.saved[bi];
            self.drv.htod_copy_into(&bp.w_conv, &mut s.w_conv)?;
            self.drv.htod_copy_into(&bp.w_sh_out, &mut s.w_sh_out)?;
            self.drv.htod_copy_into(&bp.v_in, &mut s.v_in)?;
            self.drv.htod_copy_into(&bp.k_in, &mut s.k_in)?;
            self.drv.htod_copy_into(&bp.q_in, &mut s.q_in)?;
            self.drv.htod_copy_into(&bp.gate_bias, &mut s.gate_bias)?;
            self.drv.htod_copy_into(&bp.rotor, &mut s.w_rotor)?;
        }
        Ok(())
    }

    /// Runs the 2-block chain on `x0` and returns the final carrier. Fills the saved buffers.
    fn forward(&mut self, x0: &[i32], blocks: &[BlockParams], with_stats: bool) -> Result<Vec<i32>, String> {
        self.upload(blocks)?;
        self.drv.htod_copy_into(x0, &mut self.carriers)?;
        if with_stats {
            self.drv.zero_buf(&mut self.stats)?;
        }
        let mut n_i = self.n_tok as i32;
        let mut d_i = self.d as i32;
        let mut b_i = self.b as i32;
        let mut t_i = self.t as i32;
        let mut nh_i = self.nh as i32;
        let mut ov_no = 0i32;
        let mut ov_yes = 1i32;
        let n_blocks = blocks.len();
        for bi in 0..n_blocks {
            let s = &mut self.saved[bi];
            unsafe {
                let mut p = [self.carriers.as_param(), s.rms_pre.as_param(), arg(&mut n_i), arg(&mut d_i)];
                self.drv.launch(self.k.row_rms, (self.n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
                let nullp = (&self.null_ptr as *const CUdeviceptr) as *mut c_void;
                let mut p = [
                    self.carriers.as_param(), self.act_pos.as_param(), self.act_neg.as_param(), nullp,
                    s.normed.as_param(), arg(&mut ov_no), arg(&mut n_i), arg(&mut d_i),
                ];
                self.drv.launch(self.k.pack, (self.n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
                let mut p = [
                    s.normed.as_param(), self.carriers.as_param(), s.q_in.as_param(), s.k_in.as_param(),
                    s.v_in.as_param(), s.w_conv.as_param(), self.w_rotor.as_param(), self.w_sh_kq.as_param(),
                    if self.mem_mode >= 10 { s.gate_bias.as_param() } else { self.w_sh_kq.as_param() }, s.w_sh_out.as_param(), s.kq_sh.as_param(), s.sh_basis.as_param(),
                    (if self.mem_mode >= 5 { s.hmem_q18.as_param() } else { s.hmem.as_param() }), arg(&mut b_i), arg(&mut t_i), arg(&mut d_i), arg(&mut nh_i),
                ];
                if self.mem_mode == 0 {
                    self.drv.launch(self.k.hopf_fwd, (self.b as u32, 1, 1), (self.d as u32, 1, 1), 0, &mut p)?;
                } else {
                    let mut mm = self.mem_mode.min(10);
                    let mut pq: Vec<*mut c_void> = p.to_vec();
                    if self.mem_mode >= 11 {
                        let shape = Shape { b: self.b, t: self.t, d: self.d, nh: self.nh };
                        self.k.rotor.forward(self.drv, self.mem_mode, s.normed.as_param(), s.w_rotor.as_param(), s.k_in.as_param(), &mut s.rot, shape)?;
                    }
                    pq.push(s.kq_r.as_param());
                    pq.push(arg(&mut mm));
                    let (grid, block) = qkn_launch_dims(self.b, self.d, self.nh);
                    self.drv.launch(match mm { 10 => self.k.qkn_gate_bias_fwd, 9 => self.k.qkn_gate_l3_fwd, 8 => self.k.qkn_gate_q10_fwd, 7 => self.k.qkn_gate_fwd, _ => self.k.qkn_fwd }, grid, block, 0, &mut pq)?;
                }
                if with_stats {
                    let mut slot = bi as i32;
                    let mut read_mode: i32 = match self.mem_mode { 0 => 0, 5 => 2, 6..=12 => 3, _ => 1 };
                    let mut p = [
                        s.normed.as_param(), s.v_in.as_param(), s.kq_sh.as_param(), (if self.mem_mode >= 5 { s.hmem_q18.as_param() } else { s.hmem.as_param() }),
                        s.w_conv.as_param(), s.w_sh_out.as_param(), self.stats.as_param(), arg(&mut slot),
                        arg(&mut b_i), arg(&mut t_i), arg(&mut d_i), arg(&mut nh_i), arg(&mut read_mode),
                    ];
                    self.drv.launch(self.k.clamp_stats, (self.b as u32, 1, 1), (self.d as u32, 1, 1), 0, &mut p)?;
                }
                let mut p = [self.carriers.as_param(), s.rms_mid.as_param(), arg(&mut n_i), arg(&mut d_i)];
                self.drv.launch(self.k.row_rms, (self.n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
                let mut p = [
                    self.carriers.as_param(), self.act_pos.as_param(), self.act_neg.as_param(), nullp,
                    s.exp_normed.as_param(), arg(&mut ov_yes), arg(&mut n_i), arg(&mut d_i),
                ];
                self.drv.launch(self.k.pack, (self.n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
            }
            let mut c = self.drv.dtoh_copy(&self.carriers)?;
            for (ci, r) in c.iter_mut().zip(blocks[bi].resid.iter()) {
                *ci += *r;
            }
            if bi + 1 < n_blocks {
                self.drv.htod_copy_into(&c, &mut self.carriers)?;
            } else {
                return Ok(c);
            }
        }
        Ok(Vec::new())
    }

    fn loss(&mut self, x0: &[i32], blocks: &[BlockParams], g: &[f32]) -> Result<f64, String> {
        let out = self.forward(x0, blocks, false)?;
        Ok(out.iter().zip(g.iter()).map(|(&c, &gi)| (gi as f64) * (c as f64) / 256.0).sum())
    }

    /// Backward of the chain using the saved buffers of the last forward.
    fn backward(&mut self, g: &[f32], exact: bool, true_norm: bool) -> Result<Analytic, String> {
        let drv = self.drv;
        let (n_tok, d, qk) = (self.n_tok, self.d, self.qk);
        let mut dcar = drv.htod_copy(g)?;
        let mut dq = drv.alloc_zeros::<f32>(n_tok * qk)?;
        let mut dk = drv.alloc_zeros::<f32>(n_tok * qk)?;
        let mut dv = drv.alloc_zeros::<f32>(n_tok * d)?;
        let mut gwc = drv.alloc_zeros::<f32>(4 * d)?;
        let mut gwo = drv.alloc_zeros::<f32>(d)?;
        let mut gshq = drv.alloc_zeros::<f32>(qk * SH_L4)?;
        let mut grot = drv.alloc_zeros::<f32>(4 * d)?;
        let mut dr = drv.alloc_zeros::<f32>(n_tok * 4)?;
        let mut gshk = drv.alloc_zeros::<f32>(qk * SH_L4)?;
        let mut fuse = drv.alloc_zeros::<u32>(4 * self.saved.len())?;
        let nb = self.saved.len();
        let mut out = Analytic {
            d_input: Vec::new(),
            g_wconv: vec![Vec::new(); nb],
            g_wout: vec![Vec::new(); nb],
            d_v: vec![Vec::new(); nb],
            d_k: vec![Vec::new(); nb],
            d_q: vec![Vec::new(); nb],
            g_bias: vec![Vec::new(); nb],
            g_rotor: vec![Vec::new(); nb],
            gain: Vec::new(),
            fuses: vec![[0; 4]; nb],
        };
        let mut n_i = n_tok as i32;
        let mut d_i = d as i32;
        let mut b_i = self.b as i32;
        let mut t_i = self.t as i32;
        let mut nh_i = self.nh as i32;
        for bi in (0..nb).rev() {
            let s = &mut self.saved[bi];
            for buf in [&mut gwc, &mut gwo, &mut gshq, &mut gshk] {
                drv.zero_buf(buf)?;
            }
            unsafe {
                if true_norm {
                    let mut p = [s.exp_normed.as_param(), s.rms_mid.as_param(), dcar.as_param(), arg(&mut n_i), arg(&mut d_i)];
                    drv.launch(self.k.norm_bwd_inscale, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
                } else {
                    let mut p = [s.exp_normed.as_param(), dcar.as_param(), arg(&mut n_i), arg(&mut d_i)];
                    drv.launch(self.k.norm_bwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
                }
            }
            let rms_in = rms_f32(&drv.dtoh_copy(&dcar)?);
            unsafe {
                if exact {
                    let mut slot = bi as i32;
                    let mut p = [
                        s.normed.as_param(), s.v_in.as_param(), s.kq_sh.as_param(), s.sh_basis.as_param(),
                        (if self.mem_mode >= 5 { s.hmem_q18.as_param() } else { s.hmem.as_param() }), s.w_conv.as_param(), s.w_sh_out.as_param(), dcar.as_param(),
                        dq.as_param(), dk.as_param(), dv.as_param(), gwc.as_param(), gwo.as_param(),
                        gshq.as_param(), gshk.as_param(), fuse.as_param(), arg(&mut slot),
                        arg(&mut b_i), arg(&mut t_i), arg(&mut d_i), arg(&mut nh_i),
                    ];
                    if self.mem_mode == 0 {
                        drv.launch(self.k.hopf_bwd_exact, (self.b as u32, 1, 1), (d as u32, 1, 1), 0, &mut p)?;
                    } else {
                        let mut mm = self.mem_mode.min(10);
                        let mut pq: Vec<*mut c_void> = p.to_vec();
                        pq.push(s.kq_r.as_param());
                        pq.push(arg(&mut mm));
                        let mut no_gt4: u64 = 0;
                        pq.push(arg(&mut no_gt4));
                        let (grid, block) = qkn_launch_dims(self.b, self.d, self.nh);
                        drv.launch(match mm { 10 => self.k.qkn_gate_bias_bwd, 9 => self.k.qkn_gate_l3_bwd, 8 => self.k.qkn_gate_q10_bwd, 7 => self.k.qkn_gate_bwd, _ => self.k.qkn_bwd }, grid, block, 0, &mut pq)?;
                        if self.mem_mode >= 11 {
                            let shape = Shape { b: self.b, t: self.t, d, nh: self.nh };
                            self.k.rotor.backward(
                                drv, self.mem_mode, s.normed.as_param(), s.w_rotor.as_param(), s.kq_sh.as_param(), s.kq_r.as_param(),
                                dk.as_param(), dcar.as_param(), grot.as_param(), fuse.as_param(), bi as i32, &mut dr, &mut s.rot, shape, self.planted,
                            )?;
                        }
                    }
                } else {
                    let mut p = [
                        s.normed.as_param(), s.v_in.as_param(), s.kq_sh.as_param(), s.sh_basis.as_param(),
                        (if self.mem_mode >= 5 { s.hmem_q18.as_param() } else { s.hmem.as_param() }), s.w_conv.as_param(), s.w_sh_out.as_param(), dcar.as_param(),
                        dq.as_param(), dk.as_param(), dv.as_param(), gwc.as_param(), gwo.as_param(),
                        gshq.as_param(), gshk.as_param(), arg(&mut b_i), arg(&mut t_i), arg(&mut d_i),
                        arg(&mut nh_i),
                    ];
                    drv.launch(self.k.hopf_bwd, (self.b as u32, 1, 1), (d as u32, 1, 1), 0, &mut p)?;
                }
            }
            let rms_out = rms_f32(&drv.dtoh_copy(&dcar)?);
            out.gain.push((bi, rms_in, rms_out));
            out.g_wconv[bi] = drv.dtoh_copy(&gwc)?;
            out.g_wout[bi] = drv.dtoh_copy(&gwo)?;
            out.d_v[bi] = drv.dtoh_copy(&dv)?;
            out.d_k[bi] = drv.dtoh_copy(&dk)?;
            out.d_q[bi] = drv.dtoh_copy(&dq)?;
            out.g_rotor[bi] = drv.dtoh_copy(&grot)?;
            out.g_bias[bi] = drv.dtoh_copy_prefix(&gshq, self.nh)?;
            unsafe {
                if true_norm {
                    let mut p = [s.normed.as_param(), s.rms_pre.as_param(), dcar.as_param(), arg(&mut n_i), arg(&mut d_i)];
                    drv.launch(self.k.norm_bwd_inscale, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
                } else {
                    let mut p = [s.normed.as_param(), dcar.as_param(), arg(&mut n_i), arg(&mut d_i)];
                    drv.launch(self.k.norm_bwd, (n_tok as u32, 1, 1), (256, 1, 1), 0, &mut p)?;
                }
            }
        }
        out.d_input = drv.dtoh_copy(&dcar)?;
        let f = drv.dtoh_copy(&fuse)?;
        for bi in 0..nb {
            out.fuses[bi] = [f[bi * 4], f[bi * 4 + 1], f[bi * 4 + 2], f[bi * 4 + 3]];
        }
        Ok(out)
    }

    /// Host recount of the forward clamps from the saved buffers (cross-check of hopf_clamp_stats_kernel).
    fn host_clamp_counts(&self, bi: usize, bp: &BlockParams) -> Result<[u64; N_STATS], String> {
        let (b, t, d, nh) = (self.b, self.t, self.d, self.nh);
        let s = &self.saved[bi];
        let xn = self.drv.dtoh_copy(&s.normed)?;
        let kq = self.drv.dtoh_copy(&s.kq_sh)?;
        let sm = self.shm;
        let hm: Vec<i64> = if self.mem_mode >= 5 {
            self.drv.dtoh_copy(&s.hmem_q18)?.iter().map(|&x| x as i64).collect()
        } else {
            self.drv.dtoh_copy(&s.hmem)?.iter().map(|&x| x as i64).collect()
        };
        let dh = d / nh;
        let mut c = [0u64; N_STATS];
        for bb in 0..b {
            for dim in 0..d {
                let head = dim / dh;
                for tt in 0..t {
                    let tok = bb * t + tt;
                    let x = |k: usize| -> i64 { if tt >= k { xn[(tok - k) * d + dim] as i64 } else { 0 } };
                    let conv = (0..4).map(|k| x(k) * bp.w_conv[k * d + dim] as i64).sum::<i64>() >> 10;
                    if !(-512..=512).contains(&conv) {
                        c[0] += 1;
                    }
                    let mut acc = 0i64;
                    for m in 0..sm {
                        let q = kq[(tok * nh + head) * 2 * sm + sm + m] as i64;
                        let p = q * hm[(tok * d + dim) * sm + m];
                        acc += if self.mem_mode != 0 { p } else { p >> 12 };
                    }
                    if self.mem_mode != 0 {
                        acc >>= if self.mem_mode >= 5 { 18 } else { 10 };
                    }
                    let mix = (acc * bp.w_sh_out[dim] as i64) >> 10;
                    if !(-512..=512).contains(&mix) {
                        c[1] += 1;
                    }
                    let v = bp.v_in[tok * d + dim];
                    if !(-2048..=2048).contains(&v) {
                        c[2] += 1;
                    }
                    if x(0) >= 2047 || x(0) <= -2048 {
                        c[5] += 1;
                    }
                }
            }
            for tt in 0..t {
                let tok = bb * t + tt;
                for h in 0..nh {
                    for m in 0..sm {
                        if (kq[(tok * nh + h) * 2 * sm + m] as i32).abs() >= 256 {
                            c[3] += 1;
                        }
                        if (kq[(tok * nh + h) * 2 * sm + sm + m] as i32).abs() >= 256 {
                            c[4] += 1;
                        }
                    }
                }
            }
        }
        Ok(c)
    }
}

fn make_blocks(rng: &mut Rng, saturated: bool, n_tok: usize, d: usize, qk: usize) -> Vec<BlockParams> {
    (0..2)
        .map(|_| {
            let mut w_conv = vec![0i16; 4 * d];
            let mut w_sh_out = vec![0i16; d];
            for c in 0..d {
                if saturated {
                    // Resembles the v19 control near step 5,000 (top block w_conv at its 2.0 cap).
                    w_conv[c] = rng.range(900, 2048) as i16;
                    w_conv[d + c] = rng.range(-300, 700) as i16;
                    w_conv[2 * d + c] = rng.range(-300, 500) as i16;
                    w_conv[3 * d + c] = rng.range(-200, 400) as i16;
                    w_sh_out[c] = rng.range(900, 1800) as i16;
                } else {
                    for tp in 0..4 {
                        w_conv[tp * d + c] = (rng.normal() * 150.0) as i16;
                    }
                    w_sh_out[c] = rng.range(300, 900) as i16;
                }
            }
            let (vs, ks) = if saturated { (1400.0, 170.0) } else { (300.0, 60.0) };
            BlockParams {
                w_conv,
                w_sh_out,
                v_in: (0..n_tok * d).map(|_| (rng.normal() * vs) as i32).collect(),
                k_in: (0..n_tok * qk).map(|_| (rng.normal() * ks) as i32).collect(),
                q_in: (0..n_tok * qk).map(|_| (rng.normal() * ks) as i32).collect(),
                resid: (0..n_tok * d).map(|_| (rng.normal() * 120.0) as i32).collect(),
                gate_bias: Vec::new(),
                rotor: Vec::new(),
            }
        })
        .collect()
}

fn perturb(blocks: &[BlockParams], x0: &[i32], target: Target, u: &[i64], scale: i64) -> (Vec<i32>, Vec<BlockParams>) {
    let mut bl = blocks.to_vec();
    let mut x = x0.to_vec();
    let add32 = |v: &mut Vec<i32>| {
        for (a, &du) in v.iter_mut().zip(u.iter()) {
            *a += (du * scale) as i32;
        }
    };
    let add16 = |v: &mut Vec<i16>| {
        for (a, &du) in v.iter_mut().zip(u.iter()) {
            *a = (*a as i64 + du * scale).clamp(-32768, 32767) as i16;
        }
    };
    match target {
        Target::Input => add32(&mut x),
        Target::WConv(b) => add16(&mut bl[b].w_conv),
        Target::WShOut(b) => add16(&mut bl[b].w_sh_out),
        Target::V(b) => add32(&mut bl[b].v_in),
        Target::K(b) => add32(&mut bl[b].k_in),
        Target::Q(b) | Target::Z(b) => add32(&mut bl[b].q_in),
        Target::GateBias(b) => add16(&mut bl[b].gate_bias),
        Target::Rotor(b) => add16(&mut bl[b].rotor),
    }
    (x, bl)
}

fn analytic_dot(a: &Analytic, target: Target, u: &[i64], delta: i64) -> f64 {
    let (g, unit): (&[f32], f64) = match target {
        Target::Input => (&a.d_input, 1.0 / 256.0),
        Target::WConv(b) => (&a.g_wconv[b], 1.0 / 1024.0),
        Target::WShOut(b) => (&a.g_wout[b], 1.0 / 1024.0),
        Target::V(b) => (&a.d_v[b], 1.0 / 256.0),
        Target::K(b) => (&a.d_k[b], 1.0 / 256.0),
        Target::Q(b) | Target::Z(b) => (&a.d_q[b], 1.0 / 256.0),
        Target::GateBias(b) => (&a.g_bias[b], 1.0 / 256.0),
        Target::Rotor(b) => (&a.g_rotor[b], 1.0 / 1024.0),
    };
    g.iter().zip(u.iter()).map(|(&gi, &ui)| (gi as f64) * (ui * delta) as f64 * unit).sum()
}

/// One harness: kernels and buffers for `shm` content modes per head (8: the v10 and QKN D1..V11-A kernels;
/// 16: the V11-B `*_dk16` QKN kernels).
#[allow(clippy::too_many_arguments)]
fn new_harness<'a>(
    drv: &'a CudaDriver,
    module: CUmodule,
    shm: usize,
    b: usize,
    t: usize,
    d: usize,
    nh: usize,
) -> Result<Harness<'a>, String> {
    let n_tok = b * t;
    let qk = nh * shm;
    let dk16 = shm == 16;
    let k = Kern {
        pack: drv.get_function(module, "pack_rms_int4_kernel")?,
        hopf_fwd: drv.get_function(module, "hopf_sh_seq_fwd_kernel")?,
        row_rms: drv.get_function(module, "row_rms_q8_kernel")?,
        norm_bwd: drv.get_function(module, "centered_rmsnorm_bwd_kernel")?,
        norm_bwd_inscale: drv.get_function(module, "centered_rmsnorm_bwd_inscale_kernel")?,
        hopf_bwd: drv.get_function(module, "hopf_sh_seq_bwd_kernel")?,
        hopf_bwd_exact: drv.get_function(module, "hopf_sh_seq_bwd_exact_kernel")?,
        clamp_stats: drv.get_function(module, "hopf_clamp_stats_kernel")?,
        qkn_fwd: drv.get_function(module, if dk16 { "hopf_qkn_seq_fwd_dk16_kernel" } else { "hopf_qkn_seq_fwd_kernel" })?,
        qkn_bwd: drv.get_function(module, if dk16 { "hopf_qkn_seq_bwd_dk16_kernel" } else { "hopf_qkn_seq_bwd_kernel" })?,
        qkn_gate_fwd: drv.get_function(module, "hopf_qkn_seq_fwd_dk16_gate_kernel")?,
        qkn_gate_bwd: drv.get_function(module, "hopf_qkn_seq_bwd_dk16_gate_kernel")?,
        qkn_gate_q10_fwd: drv.get_function(module, "hopf_qkn_seq_fwd_dk16_gate_q10_kernel")?,
        qkn_gate_q10_bwd: drv.get_function(module, "hopf_qkn_seq_bwd_dk16_gate_q10_kernel")?,
        qkn_gate_l3_fwd: drv.get_function(module, "hopf_qkn_seq_fwd_dk16_gate_q10_l3_kernel")?,
        qkn_gate_l3_bwd: drv.get_function(module, "hopf_qkn_seq_bwd_dk16_gate_q10_l3_kernel")?,
        qkn_gate_bias_fwd: drv.get_function(module, "hopf_qkn_seq_fwd_dk16_gate_q10_l3_bias_kernel")?,
        qkn_gate_bias_bwd: drv.get_function(module, "hopf_qkn_seq_bwd_dk16_gate_q10_l3_bias_kernel")?,
        rotor: RotorKernels::load(drv, module)?,
    };
    let mut saved = Vec::new();
    for _ in 0..2 {
        saved.push(Saved {
            normed: drv.alloc_zeros::<i32>(n_tok * d)?,
            exp_normed: drv.alloc_zeros::<i32>(n_tok * d)?,
            kq_sh: drv.alloc_zeros::<i16>(n_tok * nh * 2 * shm)?,
            sh_basis: drv.alloc_zeros::<i16>(n_tok * SH_L4)?,
            hmem: drv.alloc_zeros::<i16>(n_tok * d * shm)?,
            hmem_q18: drv.alloc_zeros::<i32>(n_tok * d * shm)?,
            kq_r: drv.alloc_zeros::<f32>(n_tok * nh * 2)?,
            rms_pre: drv.alloc_zeros::<f32>(n_tok)?,
            rms_mid: drv.alloc_zeros::<f32>(n_tok)?,
            w_conv: drv.alloc_zeros::<i16>(4 * d)?,
            w_sh_out: drv.alloc_zeros::<i16>(d)?,
            v_in: drv.alloc_zeros::<i32>(n_tok * d)?,
            k_in: drv.alloc_zeros::<i32>(n_tok * qk)?,
            q_in: drv.alloc_zeros::<i32>(n_tok * qk)?,
            gate_bias: drv.alloc_zeros::<i16>(nh)?,
            w_rotor: drv.alloc_zeros::<i16>(4 * d)?,
            rot: RotorBufs::new(drv, n_tok, true)?,
        });
    }
    Ok(Harness {
        drv,
        k,
        b,
        t,
        d,
        nh,
        n_tok,
        qk,
        carriers: drv.alloc_zeros::<i32>(n_tok * d)?,
        act_pos: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * (d / 64))?,
        act_neg: drv.alloc_zeros::<u64>(n_tok * ACT_PLANES * (d / 64))?,
        w_rotor: drv.alloc_zeros::<i16>(4 * d)?,
        w_sh_kq: drv.alloc_zeros::<i16>(qk * SH_L4)?,
        saved,
        stats: drv.alloc_zeros::<u64>(2 * N_STATS)?,
        null_ptr: 0,
        mem_mode: 0,
        shm,
        planted: false,
    })
}

pub fn run_grad_check(cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    let (b, t) = (8usize, 64usize);
    let d = cfg.d_model;
    let nh = cfg.num_heads;
    let qk = nh * SH_MODES;
    let n_tok = b * t;
    let n_dirs = 24usize;
    if d % 64 != 0 || d > 512 || (d / nh) % 32 != 0 {
        return Err(format!("grad check needs d_model % 64 == 0, <= 512, d_head % 32 == 0 (got d={d}, heads={nh})").into());
    }
    println!(
        "[GRADCHECK] tier={} d_model={} heads={} d_head={} | chain: 2 x (norm -> mixer -> norm -> + residual) | B={} T={} | {} directions",
        cfg.name, d, nh, d / nh, b, t, n_dirs
    );
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    let mut h = new_harness(&drv, module, SH_MODES, b, t, d, nh)?;

    let arms: [(&str, bool, bool); 4] =
        [("v19", false, false), ("v19+norm", false, true), ("exact", true, false), ("exact+norm", true, true)];
    let mut failures: Vec<String> = Vec::new();
    let mut stats_ok = true;
    let expected_qk = 1.0 / ((d / nh) as f64).sqrt();

    for (scen, saturated) in [("unsaturated", false), ("saturated", true)] {
        let mut rng = Rng(if saturated { 0x5A7 } else { 0x0B5E });
        let blocks = make_blocks(&mut rng, saturated, n_tok, d, qk);
        let x0: Vec<i32> = (0..n_tok * d).map(|_| (rng.normal() * 140.0) as i32).collect();
        let g: Vec<f32> = (0..n_tok * d).map(|_| (rng.normal() * 0.05) as f32).collect();

        h.forward(&x0, &blocks, true)?;
        let st = drv.dtoh_copy(&h.stats)?;
        println!("\n[GRADCHECK] scenario: {scen}");
        let (n_el, n_kq) = ((n_tok * d) as f64, (n_tok * qk) as f64);
        for bi in 0..2 {
            let dev = &st[bi * N_STATS..(bi + 1) * N_STATS];
            let host = h.host_clamp_counts(bi, &blocks[bi])?;
            let same = dev.iter().zip(host.iter()).all(|(a, b)| a == b);
            stats_ok &= same;
            println!(
                "  b{bi} forward clamp saturation: conv {:.1}% | mix {:.1}% | v {:.1}% | k {:.1}% | q {:.1}% | x_norm {:.2}%  (stats kernel vs host recount: {})",
                100.0 * dev[0] as f64 / n_el, 100.0 * dev[1] as f64 / n_el, 100.0 * dev[2] as f64 / n_el,
                100.0 * dev[3] as f64 / n_kq, 100.0 * dev[4] as f64 / n_kq, 100.0 * dev[5] as f64 / n_el,
                if same { "match" } else { "MISMATCH" }
            );
        }
        // Analytic gradients of every arm, from the base forward's saved buffers.
        let mut analytic = Vec::new();
        for &(_, ex, tn) in &arms {
            analytic.push(h.backward(&g, ex, tn)?);
        }
        let mut checks: Vec<(String, Target, i64, usize)> = vec![("input carrier".into(), Target::Input, 8, n_tok * d)];
        for bi in 0..2 {
            checks.push((format!("b{bi} w_conv"), Target::WConv(bi), 8, 4 * d));
            checks.push((format!("b{bi} w_sh_out"), Target::WShOut(bi), 128, d));
            checks.push((format!("b{bi} v"), Target::V(bi), 256, n_tok * d));
            checks.push((format!("b{bi} k"), Target::K(bi), 32, n_tok * qk));
            checks.push((format!("b{bi} q"), Target::Q(bi), 32, n_tok * qk));
        }
        println!("  slope = analytic / finite difference over {n_dirs} random +-1 directions (1.00 = exact; k and q expect {expected_qk:.3} = 1/sqrt(d_head)); correlation in ()");
        println!("  {:<16}{}", "gradient of", arms.iter().map(|a| format!("{:>20}", a.0)).collect::<String>());
        for (label, target, delta, len) in &checks {
            let mut drng = Rng(0xD1C0 ^ (*len as u64));
            let mut fd = Vec::with_capacity(n_dirs);
            let mut dots: Vec<Vec<f64>> = vec![Vec::with_capacity(n_dirs); arms.len()];
            for _ in 0..n_dirs {
                let u: Vec<i64> = (0..*len).map(|_| drng.sign()).collect();
                let (xp, bp) = perturb(&blocks, &x0, *target, &u, *delta);
                let lp = h.loss(&xp, &bp, &g)?;
                let (xm, bm) = perturb(&blocks, &x0, *target, &u, -*delta);
                let lm = h.loss(&xm, &bm, &g)?;
                fd.push((lp - lm) / 2.0);
                for (ai, a) in analytic.iter().enumerate() {
                    dots[ai].push(analytic_dot(a, *target, &u, *delta));
                }
            }
            let ff: f64 = fd.iter().map(|f| f * f).sum();
            let mut cells = String::new();
            for (ai, a) in dots.iter().enumerate() {
                let slope = a.iter().zip(fd.iter()).map(|(x, y)| x * y).sum::<f64>() / ff.max(1e-300);
                let (ma, mf) = (a.iter().sum::<f64>() / n_dirs as f64, fd.iter().sum::<f64>() / n_dirs as f64);
                let cov: f64 = a.iter().zip(fd.iter()).map(|(x, y)| (x - ma) * (y - mf)).sum();
                let va: f64 = a.iter().map(|x| (x - ma) * (x - ma)).sum();
                let vf: f64 = fd.iter().map(|y| (y - mf) * (y - mf)).sum();
                let corr = cov / (va.sqrt() * vf.sqrt()).max(1e-300);
                cells.push_str(&format!("{:>20}", format!("{slope:.3} ({corr:+.2})")));
                if arms[ai].0 == "exact+norm" {
                    let want = if matches!(target, Target::K(_) | Target::Q(_)) { expected_qk } else { 1.0 };
                    if (slope / want - 1.0).abs() > 0.2 || corr < 0.9 {
                        failures.push(format!("{scen} {label}: slope {slope:.3} (want {want:.3}), corr {corr:.2}"));
                    }
                }
            }
            println!("  {:<16}{}", label, cells);
        }
        println!("  carrier-gradient rms into -> out of each mixer backward:");
        for (ai, a) in analytic.iter().enumerate() {
            let parts: Vec<String> = a
                .gain
                .iter()
                .map(|(bi, i, o)| format!("b{bi} {i:.4} -> {o:.4} ({:.2}x)", o / i.max(1e-30)))
                .collect();
            let fz = if arms[ai].1 {
                format!(" | +-4 fuse hits {:?}", a.fuses)
            } else {
                String::new()
            };
            println!("    {:<11} {}{}", arms[ai].0, parts.join("  "), fz);
        }
    }
    // Studio 14 Dec QKN memory A/B: D1 and D2 kernels, exact + true-norm backward (the Arm A flags).
    qkn_section(&mut h, n_tok, d, nh, qk, n_dirs, expected_qk, &mut failures, &mut stats_ok, &[1, 2, 3, 4, 5])?;
    h.mem_mode = 0;
    // V11-B to V11-E: the same checks at d_k = 16 on a 16-mode harness (the *_dk16* kernels).
    let mut h16 = new_harness(&drv, module, 16, b, t, d, nh)?;
    qkn_section(&mut h16, n_tok, d, nh, nh * 16, n_dirs, expected_qk, &mut failures, &mut stats_ok, &[6, 7, 8, 9])?;

    println!();
    println!("[GRADCHECK] clamp-stats kernel vs host recount: {}", if stats_ok { "match" } else { "MISMATCH" });
    if failures.is_empty() {
        println!("[GRADCHECK] RESULT: exact+norm (v10) and QKN D1/D2/S1/S2/V11A/V11B/V11C/V11D/V11E match finite differences on every check (within 20%, corr >= 0.9; V11A also cos >= 0.995 and 0 sign flips; QKN zero heads stay zero, no non-finite gradients).");
    } else {
        println!("[GRADCHECK] RESULT: outside tolerance on {} check(s):", failures.len());
        for f in &failures {
            println!("[GRADCHECK]   {f}");
        }
    }
    Ok(())
}

/// QKN (--mem-mode 1|2) finite-difference checks: three scenarios per mode, the third with small-r keys and
/// queries (r ~ 17 in Q8, so the eps = 1e-3 term is ~10% of r_f^2) plus exactly-zero (k, q) heads at every
/// 5th token. The zero heads are checked separately (forward k_hat = q_hat = 0, finite gradients) and left out
/// of the k/q perturbation directions, where the normalization has no derivative.
#[allow(clippy::too_many_arguments)]
fn qkn_section(
    h: &mut Harness<'_>,
    n_tok: usize,
    d: usize,
    nh: usize,
    qk: usize,
    n_dirs: usize,
    expected_qk: f64,
    failures: &mut Vec<String>,
    stats_ok: &mut bool,
    modes: &[i32],
) -> Result<(), Box<dyn std::error::Error>> {
    let sm = h.shm;
    // 3 = S1 (D2 + write key k_hat[t-1]), 4 = S2 (S1 + tied Q = K): the FD slope on k covers the t -> t-1
    // gradient shift and, for S2, the sum d_q_read(t) + d_k_write(t+1) on k_hat[t].
    // 5 = V11-A (S2 with Q18 hmem and round-half-away decay), also held to Studio's 15 Dec gate: cosine
    // similarity >= 0.995 between the analytic and finite-difference directional derivatives, and no direction
    // where their signs differ. The same two numbers are printed for modes 1-4 as a reference, not enforced.
    // 6 = V11-B (V11-A at d_k = 16; run on the 16-mode harness). Studio 15 Dec rule for V11-A/V11-B: every check
    // inside the slope/corr bar, and per mode no worse than S2 (cos < 0.995 count and lowest cos, summarized below).
    // 7 = V11-C (V11-B + write gate): the same 27 checks plus z_in (q_in rows 0..num_heads), summarized apart so the
    // cos count stays comparable with S2's 27. d_q row h carries the 1/sqrt(d_head) factor, like k.
    // 8 = V11-D (V11-C with the Q10 decays): the same checks as mode 7.
    // 9 = V11-E (V11-D with the cubic write gate): the same checks as mode 7.
    for &mode in modes {
        let mname = ["", "D1", "D2", "S1", "S2", "V11A", "V11B", "V11C", "V11D", "V11E"][mode as usize];
        let (mut cos_miss, mut cos_n, mut cos_min) = (0usize, 0usize, f64::INFINITY);
        let mut cos_only = 0usize; // cos < 0.995 alone, sign flips not counted
        let (mut z_miss, mut z_n, mut z_min) = (0usize, 0usize, f64::INFINITY);
        // z_delta: several beta_q8 steps at the scenario's |z|, small against the gate's 64 + |z| scale.
        for (scen, saturated, small_r, seed, kq_delta, z_delta) in [
            ("unsaturated", false, false, 0x0B5Eu64, 8i64, 16i64),
            ("saturated", true, false, 0x5A7u64, 16i64, 32i64),
            ("small-r", false, true, 0x5EA1u64, 1i64, 8i64),
        ] {
            let mut rng = Rng(seed ^ (mode as u64) << 32);
            let mut blocks = make_blocks(&mut rng, saturated, n_tok, d, qk);
            // zero_group[tok * nh + head]: the (k, q) vector of that head is exactly zero.
            let mut zero_group = vec![false; n_tok * nh];
            if small_r {
                for bp in blocks.iter_mut() {
                    for v in bp.k_in.iter_mut().chain(bp.q_in.iter_mut()) {
                        *v = (rng.normal() * 6.0) as i32;
                    }
                    for tok in (0..n_tok).step_by(5) {
                        for hh in 0..nh {
                            zero_group[tok * nh + hh] = true;
                            for m in 0..sm {
                                bp.k_in[tok * qk + hh * sm + m] = 0;
                                bp.q_in[tok * qk + hh * sm + m] = 0;
                            }
                        }
                    }
                }
            }
            let x0: Vec<i32> = (0..n_tok * d).map(|_| (rng.normal() * 140.0) as i32).collect();
            let g: Vec<f32> = (0..n_tok * d).map(|_| (rng.normal() * 0.05) as f32).collect();
            h.mem_mode = mode;
            h.forward(&x0, &blocks, true)?;
            let st = h.drv.dtoh_copy(&h.stats)?;
            println!("\n[GRADCHECK] QKN {mname} scenario: {scen}");
            for bi in 0..2 {
                let dev = &st[bi * N_STATS..(bi + 1) * N_STATS];
                let host = h.host_clamp_counts(bi, &blocks[bi])?;
                let same = dev.iter().zip(host.iter()).all(|(a, b)| a == b);
                *stats_ok &= same;
                // |k_hat| and |q_hat| per head: mean L2 norm (256 = unit sphere) and the zero-head check.
                let kq = h.drv.dtoh_copy(&h.saved[bi].kq_sh)?;
                let (mut nsum, mut ncnt, mut zero_bad) = (0.0f64, 0usize, 0usize);
                for tok in 0..n_tok {
                    for hh in 0..nh {
                        let base = (tok * nh + hh) * 2 * sm;
                        let kn: f64 = (0..sm).map(|m| (kq[base + m] as f64).powi(2)).sum::<f64>().sqrt();
                        if zero_group[tok * nh + hh] {
                            zero_bad += (0..2 * sm).filter(|&j| kq[base + j] != 0).count();
                        } else {
                            nsum += kn;
                            ncnt += 1;
                        }
                    }
                }
                if zero_bad != 0 {
                    failures.push(format!("QKN {mname} {scen} b{bi}: {zero_bad} nonzero k_hat/q_hat entries in zero heads"));
                }
                println!(
                    "  b{bi} clamps: conv {} mix {} v {} k {} q {} (stats vs host: {}) | mean ||k_hat|| = {:.1} (256 = unit) | zero-head entries != 0: {}",
                    dev[0], dev[1], dev[2], dev[3], dev[4], if same { "match" } else { "MISMATCH" },
                    nsum / ncnt.max(1) as f64, zero_bad
                );
            }
            let analytic = h.backward(&g, true, true)?;
            let nonfinite = analytic
                .d_input
                .iter()
                .chain(analytic.d_k.iter().flatten())
                .chain(analytic.d_q.iter().flatten())
                .chain(analytic.d_v.iter().flatten())
                .filter(|x| !x.is_finite())
                .count();
            if nonfinite != 0 {
                failures.push(format!("QKN {mname} {scen}: {nonfinite} non-finite gradient entries"));
            }
            let mut checks: Vec<(String, Target, i64, usize)> = vec![("input carrier".into(), Target::Input, 8, n_tok * d)];
            for bi in 0..2 {
                checks.push((format!("b{bi} w_conv"), Target::WConv(bi), 8, 4 * d));
                checks.push((format!("b{bi} w_sh_out"), Target::WShOut(bi), 128, d));
                checks.push((format!("b{bi} v"), Target::V(bi), 256, n_tok * d));
                checks.push((format!("b{bi} k"), Target::K(bi), kq_delta, n_tok * qk));
                if mode < 4 {
                    checks.push((format!("b{bi} q"), Target::Q(bi), kq_delta, n_tok * qk));
                }
                if mode >= 7 {
                    checks.push((format!("b{bi} z_in"), Target::Z(bi), z_delta, n_tok * qk));
                }
            }
            for (label, target, delta, len) in &checks {
                let mut drng = Rng(0xD1C0 ^ (*len as u64) ^ ((mode as u64) << 40));
                let (mut fd, mut an) = (Vec::with_capacity(n_dirs), Vec::with_capacity(n_dirs));
                for _ in 0..n_dirs {
                    let mut u: Vec<i64> = (0..*len).map(|_| drng.sign()).collect();
                    if matches!(target, Target::K(_) | Target::Q(_)) {
                        for (i, ui) in u.iter_mut().enumerate() {
                            if zero_group[(i / qk) * nh + (i % qk) / sm] {
                                *ui = 0;
                            }
                        }
                    }
                    if matches!(target, Target::Z(_)) {
                        for (i, ui) in u.iter_mut().enumerate() {
                            if i % qk >= nh {
                                *ui = 0;
                            }
                        }
                    }
                    let (xp, bp) = perturb(&blocks, &x0, *target, &u, *delta);
                    let lp = h.loss(&xp, &bp, &g)?;
                    let (xm, bm) = perturb(&blocks, &x0, *target, &u, -*delta);
                    let lm = h.loss(&xm, &bm, &g)?;
                    fd.push((lp - lm) / 2.0);
                    an.push(analytic_dot(&analytic, *target, &u, *delta));
                }
                let ff: f64 = fd.iter().map(|f| f * f).sum();
                let slope = an.iter().zip(fd.iter()).map(|(x, y)| x * y).sum::<f64>() / ff.max(1e-300);
                let (ma, mf) = (an.iter().sum::<f64>() / n_dirs as f64, fd.iter().sum::<f64>() / n_dirs as f64);
                let cov: f64 = an.iter().zip(fd.iter()).map(|(x, y)| (x - ma) * (y - mf)).sum();
                let va: f64 = an.iter().map(|x| (x - ma) * (x - ma)).sum();
                let vf: f64 = fd.iter().map(|y| (y - mf) * (y - mf)).sum();
                let corr = cov / (va.sqrt() * vf.sqrt()).max(1e-300);
                let want = if matches!(target, Target::K(_) | Target::Q(_) | Target::Z(_)) { expected_qk } else { 1.0 };
                let ok = (slope / want - 1.0).abs() <= 0.2 && corr >= 0.9;
                if !ok {
                    failures.push(format!("QKN {mname} {scen} {label}: slope {slope:.3} (want {want:.3}), corr {corr:.2}"));
                }
                // Cosine of the analytic and FD vectors, and directions with opposite signs. k/q analytic
                // gradients carry the 1/sqrt(d_head) factor, which a cosine ignores.
                let aa: f64 = an.iter().map(|x| x * x).sum();
                let cos = an.iter().zip(fd.iter()).map(|(x, y)| x * y).sum::<f64>() / (aa.sqrt() * ff.sqrt()).max(1e-300);
                let flips = an.iter().zip(fd.iter()).filter(|(x, y)| *x * *y < 0.0).count();
                let v11_ok = cos >= 0.995 && flips == 0;
                if matches!(target, Target::Z(_)) {
                    z_n += 1;
                    z_miss += (!v11_ok) as usize;
                    z_min = z_min.min(cos);
                } else {
                    cos_n += 1;
                    cos_miss += (!v11_ok) as usize;
                    cos_only += (cos < 0.995) as usize;
                    cos_min = cos_min.min(cos);
                }
                if mode == 5 && !v11_ok {
                    failures.push(format!("QKN {mname} {scen} {label}: V11-A gate cos {cos:.4} (want >= 0.995), sign flips {flips} (want 0)"));
                }
                println!(
                    "  {:<16}{:>20}  cos {cos:.4} flips {flips}{}{}",
                    label,
                    format!("{slope:.3} ({corr:+.2})"),
                    if ok { "" } else { "  <- OUTSIDE" },
                    if mode == 5 && !v11_ok { "  <- V11-A GATE" } else { "" }
                );
            }
            if mode >= 4 {
                // Tied Q = K: q_in is unused (V11-C: past its num_heads gate rows), so its analytic gradient and its
                // finite difference are both exactly 0.
                let used = if mode >= 7 { nh } else { 0 };
                let qmax = analytic.d_q.iter().flat_map(|v| v.iter().enumerate()).filter(|(i, _)| i % qk >= used).fold(0.0f32, |a, (_, x)| a.max(x.abs()));
                let mut drng = Rng(0x5E2);
                let u: Vec<i64> = (0..n_tok * qk).map(|i| if i % qk >= used { drng.sign() } else { 0 }).collect();
                let (xp, bpq) = perturb(&blocks, &x0, Target::Q(0), &u, kq_delta.max(8));
                let fdq = h.loss(&xp, &bpq, &g)? - h.loss(&x0, &blocks, &g)?;
                if qmax != 0.0 || fdq != 0.0 {
                    failures.push(format!("QKN {mname} {scen}: tied Q = K but max|d_q| = {qmax}, q-perturbed loss change = {fdq}"));
                }
                println!("  q (tied, unused)  max|d_q| = {qmax} | loss change under a q_in perturbation = {fdq} (both must be 0)");
            }
            let parts: Vec<String> = analytic
                .gain
                .iter()
                .map(|(bi, i, o)| format!("b{bi} {i:.4} -> {o:.4} ({:.2}x)", o / i.max(1e-30)))
                .collect();
            println!("  carrier-gradient rms: {} | +-4 fuse hits {:?} | non-finite {}", parts.join("  "), analytic.fuses, nonfinite);
        }
        println!("[GRADCHECK] QKN {mname} cos/flip summary: {cos_miss}/{cos_n} checks with cos < 0.995 or a sign flip, lowest cos {cos_min:.4}");
        println!("[GRADCHECK] QKN {mname} strict cos summary: {cos_only}/{cos_n} checks with cos < 0.995, lowest cos {cos_min:.4}");
        if z_n > 0 {
            println!("[GRADCHECK] QKN {mname} z_in cos/flip summary: {z_miss}/{z_n} checks with cos < 0.995 or a sign flip, lowest cos {z_min:.4}");
        }
    }
    Ok(())
}

/// Slope, correlation, cosine and sign flips of one check (same definitions as `qkn_section`).
#[derive(Clone, Copy)]
struct FdStats {
    slope: f64,
    corr: f64,
    cos: f64,
    flips: usize,
}

fn fd_stats(an: &[f64], fd: &[f64]) -> FdStats {
    let n = an.len() as f64;
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let (aa, ff, af) = (dot(an, an), dot(fd, fd), dot(an, fd));
    let (ma, mf) = (an.iter().sum::<f64>() / n, fd.iter().sum::<f64>() / n);
    let (va, vf) = (aa - n * ma * ma, ff - n * mf * mf);
    FdStats {
        slope: af / ff.max(1e-300),
        corr: (af - n * ma * mf) / (va.sqrt() * vf.sqrt()).max(1e-300),
        cos: af / (aa.sqrt() * ff.sqrt()).max(1e-300),
        flips: an.iter().zip(fd).filter(|(x, y)| *x * *y < 0.0).count(),
    }
}

/// The V11-E reference arm of `--grad-check-paired`: the same blocks with the gate input z replaced by V11-F's
/// z_eff = clamp(z + b, +-4096), so both arms run the cubic gate at the same operating point.
fn matched_gate_input(blocks: &[BlockParams], nh: usize, qk: usize) -> Vec<BlockParams> {
    let mut bl = blocks.to_vec();
    for bp in bl.iter_mut() {
        for row in bp.q_in.chunks_mut(qk) {
            for (z, &b) in row[..nh].iter_mut().zip(&bp.gate_bias) {
                *z = (*z + b as i32).clamp(-4096, 4096);
            }
        }
    }
    bl
}

/// `--grad-check-paired` (Studio, V11-F gate 4, matched check): V11-F (mode 10) on (z, b) against V11-E (mode 9) on
/// clamp(z + b, +-4096), random biases b in +-256, over 3 shared seeds and 256 shared directions. The two arms do the
/// same arithmetic, so this is an identity check. Scenarios and step sizes are those of `qkn_section`, plus z_in at
/// h = 8, 16 and 32 in every scenario, gated at h = 16 (unsaturated, saturated) and h = 8 (small-r).
/// Bars, each on every seed:
///   identity: every finite-difference loss and every element of d_carrier, d_v, d_k and d_q bit-identical; the w_conv and
///   w_sh_out gradients are float atomicAdd sums over the batch (their last bits depend on block order), so their
///   relative L2 gap must be <= 1e-5; slope and cos gaps 0.0000 on every check, equal counts of cos < 0.995;
///   V11-F slope +-20% and corr >= 0.90 on the 27 base checks and the 6 gated z_in checks;
///   V11-F base checks with cos < 0.995: <= 14 of 27; lowest cos >= 0.919;
///   V11-F gate bias (6 checks, h = 16; 8 and 32 are logged): slope within 0.80..1.20 of finite differences, corr >= 0.95.
/// (At 8e4c494 V11-E ran without the biases, at a different gate input; PR 18 compared V11-C with V11-D, PRs 19 to 21
/// V11-D with V11-E.)
pub fn run_grad_check_paired(cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    const SEEDS: [u64; 3] = [0x11, 0x12, 0x13];
    const N_DIRS: usize = 256;
    const SM: usize = 16;
    let (b, t, d, nh) = (8usize, 64usize, cfg.d_model, cfg.num_heads);
    let (n_tok, qk) = (b * t, nh * SM);
    if d % 64 != 0 || d > 512 || (d / nh) % 32 != 0 {
        return Err(format!("grad check needs d_model % 64 == 0, <= 512, d_head % 32 == 0 (got d={d}, heads={nh})").into());
    }
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    let mut h = new_harness(&drv, module, SM, b, t, d, nh)?;
    let want_qk = 1.0 / ((d / nh) as f64).sqrt();
    let mut failures: Vec<String> = Vec::new();
    // Identity totals: FD losses compared and differing, gradient elements compared and differing, the largest
    // atomicAdd gap, and the largest slope and cos gaps.
    let (mut n_fd, mut d_fd, mut n_el, mut d_el) = (0usize, 0usize, 0usize, 0usize);
    let (mut max_atomic, mut max_slope, mut max_cos) = (0f64, 0f64, 0f64);
    println!("[PAIRED] V11E (mode 9) on clamp(z + b) vs V11F (mode 10) on (z, random gate bias b), B={b} T={t}, {N_DIRS} shared directions, seeds {SEEDS:x?}; k and z_in expect slope {want_qk:.3}, the rest 1.000");
    for seed in SEEDS {
        // Per mode (V11-E, V11-F): base checks with cos < 0.995 and the lowest cos.
        let (mut misses, mut cos_min, mut n_base) = ([0usize; 2], [f64::INFINITY; 2], 0usize);
        for (scen, saturated, small_r, sseed, k_delta) in
            [("unsaturated", false, false, 0x0B5Eu64, 8i64), ("saturated", true, false, 0x5A7, 16), ("small-r", false, true, 0x5EA1, 1)]
        {
            let mut rng = Rng(sseed ^ (seed << 32));
            let mut blocks = make_blocks(&mut rng, saturated, n_tok, d, qk);
            if small_r {
                // As in qkn_section: small keys, and every head exactly zero at every 5th token.
                for bp in blocks.iter_mut() {
                    for v in bp.k_in.iter_mut().chain(bp.q_in.iter_mut()) {
                        *v = (rng.normal() * 6.0) as i32;
                    }
                    for tok in (0..n_tok).step_by(5) {
                        bp.k_in[tok * qk..(tok + 1) * qk].fill(0);
                        bp.q_in[tok * qk..(tok + 1) * qk].fill(0);
                    }
                }
            }
            // Its own generator, so every other input equals the earlier V11-D against V11-E check.
            let mut brng = Rng(0xB1A5 ^ sseed ^ (seed << 32));
            for bp in blocks.iter_mut() {
                bp.gate_bias = (0..nh).map(|_| (brng.next_u64() % 513) as i16 - 256).collect();
            }
            let x0: Vec<i32> = (0..n_tok * d).map(|_| (rng.normal() * 140.0) as i32).collect();
            let g: Vec<f32> = (0..n_tok * d).map(|_| (rng.normal() * 0.05) as f32).collect();
            let mut analytic = Vec::with_capacity(2);
            for mode in [9, 10] {
                h.mem_mode = mode;
                let bl = if mode == 9 { matched_gate_input(&blocks, nh, qk) } else { blocks.clone() };
                h.forward(&x0, &bl, false)?;
                analytic.push(h.backward(&g, true, true)?);
            }
            {
                let (e, f) = (&analytic[0], &analytic[1]);
                let mut same = |a: &[f32], b: &[f32]| {
                    n_el += a.len();
                    d_el += a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                };
                same(&e.d_input, &f.d_input);
                for bi in 0..2 {
                    same(&e.d_v[bi], &f.d_v[bi]);
                    same(&e.d_k[bi], &f.d_k[bi]);
                    same(&e.d_q[bi], &f.d_q[bi]);
                    for (a, b) in [(&e.g_wconv[bi], &f.g_wconv[bi]), (&e.g_wout[bi], &f.g_wout[bi])] {
                        let (num, den) = a.iter().zip(b.iter()).fold((0f64, 0f64), |(n, d), (&x, &y)| (n + ((x - y) as f64).powi(2), d + (x as f64).powi(2)));
                        let rel = (num / den).sqrt();
                        max_atomic = if rel.is_nan() { f64::INFINITY } else { max_atomic.max(rel) };
                    }
                }
            }
            // (label, target, step, length, gated)
            let mut checks: Vec<(String, Target, i64, usize, bool)> = vec![("input carrier".into(), Target::Input, 8, n_tok * d, true)];
            for bi in 0..2 {
                checks.push((format!("b{bi} w_conv"), Target::WConv(bi), 8, 4 * d, true));
                checks.push((format!("b{bi} w_sh_out"), Target::WShOut(bi), 128, d, true));
                checks.push((format!("b{bi} v"), Target::V(bi), 256, n_tok * d, true));
                checks.push((format!("b{bi} k"), Target::K(bi), k_delta, n_tok * qk, true));
                for zh in [8i64, 16, 32] {
                    checks.push((format!("b{bi} z_in h={zh}"), Target::Z(bi), zh, n_tok * qk, zh == if small_r { 8 } else { 16 }));
                }
                for bh in [8i64, 16, 32] {
                    checks.push((format!("b{bi} gate_bias h={bh}"), Target::GateBias(bi), bh, nh, bh == 16));
                }
            }
            println!("\n[PAIRED] seed {seed:#x} scenario: {scen}\n  {:<18} {:>34} | {:>34} | {:>8}", "check", "V11E slope corr cos flips", "V11F slope corr cos flips", "F - E");
            for (label, target, delta, len, gated) in &checks {
                let is_z = matches!(target, Target::Z(_));
                let is_k = matches!(target, Target::K(_));
                let is_b = matches!(target, Target::GateBias(_)); // V11-F only; V11-E has no bias
                let mut drng = Rng(0xD1C0 ^ (*len as u64) ^ (seed << 40));
                let mut fd = [Vec::with_capacity(N_DIRS), Vec::with_capacity(N_DIRS)];
                let mut an = [Vec::with_capacity(N_DIRS), Vec::with_capacity(N_DIRS)];
                for _ in 0..N_DIRS {
                    let mut u: Vec<i64> = (0..*len).map(|_| drng.sign()).collect();
                    for (i, ui) in u.iter_mut().enumerate() {
                        if (is_z && i % qk >= nh) || (is_k && small_r && (i / qk) % 5 == 0) {
                            *ui = 0;
                        }
                    }
                    let (xp, bp) = perturb(&blocks, &x0, *target, &u, *delta);
                    let (xm, bm) = perturb(&blocks, &x0, *target, &u, -*delta);
                    for (mi, mode) in [9, 10].into_iter().enumerate() {
                        if is_b && mode == 9 {
                            continue;
                        }
                        h.mem_mode = mode;
                        let (lp, lm) = if mode == 9 {
                            (h.loss(&xp, &matched_gate_input(&bp, nh, qk), &g)?, h.loss(&xm, &matched_gate_input(&bm, nh, qk), &g)?)
                        } else {
                            (h.loss(&xp, &bp, &g)?, h.loss(&xm, &bm, &g)?)
                        };
                        fd[mi].push((lp - lm) / 2.0);
                        an[mi].push(analytic_dot(&analytic[mi], *target, &u, *delta));
                    }
                }
                let s = [fd_stats(&an[0], &fd[0]), fd_stats(&an[1], &fd[1])];
                let gap = if is_b { 0.0 } else { s[1].slope - s[0].slope };
                if !is_b {
                    n_fd += fd[0].len();
                    d_fd += fd[0].iter().zip(&fd[1]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    let cos_gap = (s[1].cos - s[0].cos).abs();
                    max_slope = if gap.is_nan() { f64::INFINITY } else { max_slope.max(gap.abs()) };
                    max_cos = if cos_gap.is_nan() { f64::INFINITY } else { max_cos.max(cos_gap) };
                }
                let want = if is_z || is_k { want_qk } else { 1.0 };
                let mut bad = Vec::new();
                if *gated && !((s[1].slope / want - 1.0).abs() <= 0.2 && s[1].corr >= if is_b { 0.95 } else { 0.9 }) {
                    bad.push(format!("V11F slope {:.4} (want {want:.3}) corr {:.3}", s[1].slope, s[1].corr));
                }
                if !is_z && !is_b {
                    n_base += 1;
                    for mi in 0..2 {
                        misses[mi] += usize::from(!(s[mi].cos >= 0.995));
                        cos_min[mi] = if s[mi].cos.is_nan() { f64::NEG_INFINITY } else { cos_min[mi].min(s[mi].cos) };
                    }
                }
                let cell = |x: &FdStats| format!("{:.4} {:+.3} {:.4} {:>3}", x.slope, x.corr, x.cos, x.flips);
                println!(
                    "  {label:<18} {:>34} | {:>34} | {gap:+.4}{}{}",
                    if is_b { "no bias".to_string() } else { cell(&s[0]) }, cell(&s[1]), if *gated { "" } else { "  (logged only)" }, if bad.is_empty() { "" } else { "  <- FAIL" }
                );
                failures.extend(bad.into_iter().map(|m| format!("seed {seed:#x} {scen} {label}: {m}")));
            }
        }
        println!(
            "\n[PAIRED] seed {seed:#x} summary: cos < 0.995 on V11E {}/{n_base} V11F {}/{n_base} | lowest cos V11E {:.4} V11F {:.4}",
            misses[0], misses[1], cos_min[0], cos_min[1]
        );
        if misses[1] > 14 || misses[1] != misses[0] {
            failures.push(format!("seed {seed:#x}: V11F cos count {} (bars: 14, V11E {} exactly)", misses[1], misses[0]));
        }
        if !(cos_min[1] >= 0.919 && (cos_min[1] - cos_min[0]).abs() < 5e-5) {
            failures.push(format!("seed {seed:#x}: V11F lowest cos {:.4} (bars: 0.919, V11E {:.4} exactly)", cos_min[1], cos_min[0]));
        }
    }
    println!("[PAIRED] IDENTITY: FD losses differing {d_fd} of {n_fd} | gradient elements differing {d_el} of {n_el} | atomicAdd gradients, largest relative gap {max_atomic:.1e} | largest gap: slope {max_slope:.4} ({max_slope:.1e}) cos {max_cos:.4} ({max_cos:.1e})");
    if d_fd + d_el > 0 || n_fd == 0 || n_el == 0 || !(max_atomic <= 1e-5 && max_slope < 5e-5 && max_cos < 5e-5) {
        failures.push("identity: V11F on (z, b) is not V11E on clamp(z + b)".to_string());
    }
    println!("[PAIRED] RESULT: {} ({} miss(es))", if failures.is_empty() { "PASS" } else { "FAIL" }, failures.len());
    for f in &failures {
        println!("[PAIRED]   {f}");
    }
    Ok(())
}

/// `--grad-check-rotor` (Stage 2A, gate G5): the key rotor's backward against finite differences, with RANDOM rotor weights in
/// +-64. At zero weights a dropped change of frame is invisible, so a check there proves nothing about it. 3 seeds, the 3
/// scenarios of `qkn_section`, 256 directions. Mode 10 (V11-F) on the same inputs is printed next to it for reference.
/// Bars, on every seed. Seeds 0x21-0x23 stopped the first version (`experiments/wick-logs/stage2a/G5-STOP.md`); the steps of
/// w_conv and the gate bias, the small-r rule and the 4-of-4 defect rule are Studio's ruling of 17 Dec, fixed before the
/// first run on seeds 0x24-0x26. Seed 0x25 missed one rotor-weight check at h = 8 only (`G5-STOP2.md`); the either-step rule
/// for the rotor weights and seeds 0x27-0x29 are Studio's second ruling of 17 Dec. Seed 0x27 missed on the block-0 gate bias
/// (`G5-STOP3.md`); Studio's third ruling makes the gate bias logged only, on seeds 0x2A-0x2C, and locks G5 after it:
///   zero rotor: output carrier and every gradient of mode 11 at W = 0 equal mode 10's;
///   random rotor: slope within +-20% and corr >= 0.90 on the carrier, w_conv (h = 32), w_sh_out, v, k and z_in. The gate
///   bias (h = 16 and 8) is logged only: its gradient is the token sum of z's, which z_in checks, and mode 10 misses it too;
///   rotor weights: slope +-20% and corr >= 0.95 at h = 8 or at h = 16, in the unsaturated and saturated scenarios. The small-r keys are
///   integers of size ~6 that the turn rounds again, so finite differences there measure rounding: every small-r check is logged only;
///   planted defect (the change of frame conj(q) S q dropped): it fails the bar at both h = 8 and h = 16 in all 4
///   gated rotor-weight checks on every seed.
/// The counts of cos < 0.995 are logged for both modes and not gated: the extra rounding of the turned keys adds noise.
pub fn run_grad_check_rotor(cfg: TierConfig) -> Result<(), Box<dyn std::error::Error>> {
    const N_DIRS: usize = 256;
    const SM: usize = 16;
    let (b, t, d, nh) = (8usize, 64usize, cfg.d_model, cfg.num_heads);
    let (n_tok, qk) = (b * t, nh * SM);
    let drv = CudaDriver::new(0)?;
    let module = drv.load_ptx(GATE1_PTX)?;
    let mut h = new_harness(&drv, module, SM, b, t, d, nh)?;
    let want_qk = 1.0 / ((d / nh) as f64).sqrt();
    let mut failures: Vec<String> = Vec::new();
    println!("[ROTORGRAD] V11-F (mode 10) | content rotor (mode 11, random weights in +-64) | B={b} T={t}, {N_DIRS} directions; k and z_in expect slope {want_qk:.3}, the rest 1.000");
    for seed in [0x2Au64, 0x2B, 0x2C] {
        let (mut misses, mut cos_min, mut n_base, mut caught) = ([0usize; 2], [f64::INFINITY; 2], 0usize, 0usize);
        for (scen, saturated, small_r, sseed, k_delta) in
            [("unsaturated", false, false, 0x0B5Eu64, 8i64), ("saturated", true, false, 0x5A7, 16), ("small-r", false, true, 0x5EA1, 1)]
        {
            let mut rng = Rng(sseed ^ (seed << 32));
            let mut blocks = make_blocks(&mut rng, saturated, n_tok, d, qk);
            for bp in blocks.iter_mut() {
                if small_r {
                    for v in bp.k_in.iter_mut().chain(bp.q_in.iter_mut()) {
                        *v = (rng.normal() * 6.0) as i32;
                    }
                    for tok in (0..n_tok).step_by(5) {
                        bp.k_in[tok * qk..(tok + 1) * qk].fill(0);
                        bp.q_in[tok * qk..(tok + 1) * qk].fill(0);
                    }
                }
                bp.gate_bias = (0..nh).map(|_| rng.range(-256, 256) as i16).collect();
                bp.rotor = (0..4 * d).map(|_| rng.range(-64, 64) as i16).collect();
            }
            let x0: Vec<i32> = (0..n_tok * d).map(|_| (rng.normal() * 140.0) as i32).collect();
            let g: Vec<f32> = (0..n_tok * d).map(|_| (rng.normal() * 0.05) as f32).collect();

            // Reference, zero rotor, random rotor, random rotor with the planted defect.
            let mut zero = blocks.clone();
            zero.iter_mut().for_each(|b| b.rotor.fill(0));
            h.planted = false;
            h.mem_mode = 10;
            let out10 = h.forward(&x0, &blocks, false)?;
            let a10 = h.backward(&g, true, true)?;
            h.mem_mode = 11;
            let out0 = h.forward(&x0, &zero, false)?;
            let a0 = h.backward(&g, true, true)?;
            let out11 = h.forward(&x0, &blocks, false)?;
            let turns: Vec<String> = h.saved.iter().map(|s| {
                let (mean, max, run) = turn_stats(&drv.dtoh_copy(&s.rot.dq)?, &drv.dtoh_copy(&s.rot.q)?);
                Ok(format!("{mean:.2}/{max:.2}/{run:.1}"))
            }).collect::<Result<_, String>>()?;
            let a11 = h.backward(&g, true, true)?;
            h.planted = true;
            let bad = h.backward(&g, true, true)?;
            h.planted = false;

            let ne = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len());
            let mut d0 = out10.iter().zip(&out0).filter(|(x, y)| x != y).count() + ne(&a10.d_input, &a0.d_input);
            for bi in 0..2 {
                d0 += ne(&a10.d_v[bi], &a0.d_v[bi]) + ne(&a10.d_k[bi], &a0.d_k[bi]) + ne(&a10.d_q[bi], &a0.d_q[bi]);
            }
            let moved = out10.iter().zip(&out11).filter(|(x, y)| x != y).count();
            println!(
                "\n[ROTORGRAD] seed {seed:#x} scenario: {scen} | turn per token mean/max, mean running turn (deg): {} | zero rotor against mode 10: {d0} values differ | random rotor changes {moved} of {} outputs | +-4 fuse hits: mode 10 {:?}, rotor {:?}",
                turns.join(" , "), out10.len(), a10.fuses, a11.fuses
            );
            if d0 != 0 || moved == 0 {
                failures.push(format!("seed {seed:#x} {scen}: zero rotor differs in {d0} values, random rotor moved {moved}"));
            }
            let mut checks: Vec<(String, Target, i64, usize, bool)> = vec![("input carrier".into(), Target::Input, 8, n_tok * d, !small_r)];
            for bi in 0..2 {
                checks.push((format!("b{bi} w_conv"), Target::WConv(bi), 32, 4 * d, !small_r));
                checks.push((format!("b{bi} w_sh_out"), Target::WShOut(bi), 128, d, !small_r));
                checks.push((format!("b{bi} v"), Target::V(bi), 256, n_tok * d, !small_r));
                checks.push((format!("b{bi} k"), Target::K(bi), k_delta, n_tok * qk, !small_r));
                checks.push((format!("b{bi} z_in"), Target::Z(bi), if small_r { 8 } else { 16 }, n_tok * qk, !small_r));
                for bh in [16i64, 8] {
                    checks.push((format!("b{bi} gate_bias h={bh}"), Target::GateBias(bi), bh, nh, false));
                }
                for rh in [4i64, 8, 16] {
                    checks.push((format!("b{bi} w_rotor h={rh}"), Target::Rotor(bi), rh, 4 * d, rh != 4 && !small_r));
                }
            }
            println!("  {:<18} {:>32} | {:>32} | {:>32}", "check", "mode 10 slope corr cos flips", "rotor slope corr cos flips", "planted slope corr cos flips");
            // A gate bias (h = 16, then 8) or rotor-weight (h = 8, then 16) miss at the first step, until the second step is judged.
            let mut first_miss: Option<String> = None;
            let mut planted_first = false; // the planted defect failed the rotor-weight bar at h = 8
            for (label, target, delta, len, gated) in &checks {
                let (is_z, is_k) = (matches!(target, Target::Z(_)), matches!(target, Target::K(_)));
                let (is_b, is_r) = (matches!(target, Target::GateBias(_)), matches!(target, Target::Rotor(_)));
                let mut drng = Rng(0xD1C0 ^ (*len as u64) ^ (seed << 40));
                let (mut fd, mut an) = ([Vec::new(), Vec::new()], [Vec::new(), Vec::new(), Vec::new()]);
                for _ in 0..N_DIRS {
                    let mut u: Vec<i64> = (0..*len).map(|_| drng.sign()).collect();
                    for (i, ui) in u.iter_mut().enumerate() {
                        if (is_z && i % qk >= nh) || (is_k && small_r && (i / qk) % 5 == 0) {
                            *ui = 0;
                        }
                    }
                    let (xp, bp) = perturb(&blocks, &x0, *target, &u, *delta);
                    let (xm, bm) = perturb(&blocks, &x0, *target, &u, -*delta);
                    for (mi, mode) in [10, 11].into_iter().enumerate() {
                        if is_r && mode == 10 {
                            continue;
                        }
                        h.mem_mode = mode;
                        fd[mi].push((h.loss(&xp, &bp, &g)? - h.loss(&xm, &bm, &g)?) / 2.0);
                    }
                    for (ai, a) in [&a10, &a11, &bad].into_iter().enumerate() {
                        if !(is_r && ai == 0) {
                            an[ai].push(analytic_dot(a, *target, &u, *delta));
                        }
                    }
                }
                let s = [fd_stats(&an[0], &fd[0]), fd_stats(&an[1], &fd[1]), fd_stats(&an[2], &fd[1])];
                let want = if is_z || is_k { want_qk } else { 1.0 };
                let min_corr = if is_b || is_r { 0.95 } else { 0.9 };
                let pass = |x: &FdStats| (x.slope / want - 1.0).abs() <= 0.2 && x.corr >= min_corr;
                if !is_z && !is_b && !is_r {
                    n_base += 1;
                    for mi in 0..2 {
                        misses[mi] += usize::from(!(s[mi].cos >= 0.995));
                        cos_min[mi] = cos_min[mi].min(s[mi].cos);
                    }
                }
                if *gated && !pass(&s[1]) {
                    let miss = format!("seed {seed:#x} {scen} {label}: slope {:.4} (want {want:.3}) corr {:.3} (want >= {min_corr})", s[1].slope, s[1].corr);
                    if !is_b && !is_r {
                        failures.push(miss);
                    } else if (is_b && *delta == 16) || (is_r && *delta == 8) {
                        first_miss = Some(miss);
                    } else if let Some(first) = first_miss.take() {
                        failures.push(format!("{first}; and {miss}"));
                    }
                } else if *gated && ((is_b && *delta == 8) || (is_r && *delta == 16)) {
                    first_miss = None;
                }
                if is_r && *gated {
                    if *delta == 8 {
                        planted_first = !pass(&s[2]);
                    } else if planted_first && !pass(&s[2]) {
                        caught += 1;
                    }
                }
                let cell = |x: &FdStats| format!("{:.4} {:+.3} {:.4} {:>3}", x.slope, x.corr, x.cos, x.flips);
                println!(
                    "  {label:<18} {:>32} | {:>32} | {:>32}{}{}{}",
                    if is_r { "no rotor".to_string() } else { cell(&s[0]) }, cell(&s[1]), cell(&s[2]),
                    if *gated { "" } else { "  (logged only)" }, if *gated && !pass(&s[1]) { if is_b || is_r { "  <- misses at this step" } else { "  <- FAIL" } } else { "" },
                    if is_r && *gated && !pass(&s[2]) { "  planted defect fails here" } else { "" }
                );
            }
        }
        println!(
            "\n[ROTORGRAD] seed {seed:#x} summary: cos < 0.995 on mode 10 {}/{n_base}, rotor {}/{n_base} (logged) | lowest cos mode 10 {:.4}, rotor {:.4} (logged) | planted defect caught at both h = 8 and h = 16 by {caught} of 4 gated rotor checks",
            misses[0], misses[1], cos_min[0], cos_min[1]
        );
        if caught != 4 {
            failures.push(format!("seed {seed:#x}: only {caught} of 4 gated rotor checks catch the planted defect"));
        }
    }
    println!("[ROTORGRAD] RESULT: {} ({} miss(es))", if failures.is_empty() { "PASS" } else { "FAIL" }, failures.len());
    for f in &failures {
        println!("[ROTORGRAD]   {f}");
    }
    if failures.is_empty() { Ok(()) } else { Err("rotor gradient check failed".into()) }
}
