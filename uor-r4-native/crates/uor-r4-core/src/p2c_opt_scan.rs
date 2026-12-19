//! Phase 2 / P2-C: 2-Pass Chunkwise-Parallel `V11-F` Backward Scan & `4.77x` Low-State Optimizer.
//!
//! Provides pure-Rust bit-exact references for:
//! 1. `seq_bwd_scan_ref` & `chunk_bwd_scan_ref`: 2-pass parallel chunkwise `dhmem[16]` recurrence
//!    with rank-1 `16×16` chunk transition matrices `M[c] = A_{t0} · ... · A_{t1-1}`.
//! 2. `lowstate_opt_step_row`: `Q15` weights (`2 B/param`) + packed `INT4` momentum (`0.5 B/param`)
//!    + per-row `m_scale` & `v_row` (`8 B/row`) achieving `4.77x` VRAM compression at `cols = 512`.

pub const LOWSTATE_M_MAX: i32 = 7;
pub const LOWSTATE_M_BIAS: u8 = 7;
pub const HMEM_MODES: usize = 16;

#[derive(Clone, Debug, PartialEq)]
pub struct BwdScanOutput {
    pub dh: Vec<[f32; HMEM_MODES]>,
    pub d_err: Vec<f32>,
    pub dhmem_exit: [f32; HMEM_MODES],
}

fn validate_scan_inputs(
    d_read: &[f32],
    q: &[[f32; HMEM_MODES]],
    k: &[[f32; HMEM_MODES]],
    beta: &[f32],
    err_live: &[bool],
) -> Result<usize, String> {
    let t_len = d_read.len();
    if t_len == 0 {
        return Err("scan sequence length T must be > 0".to_string());
    }
    if q.len() != t_len || k.len() != t_len || beta.len() != t_len || err_live.len() != t_len {
        return Err(format!(
            "scan input length mismatch: d_read={t_len}, q={}, k={}, beta={}, err_live={}",
            q.len(),
            k.len(),
            beta.len(),
            err_live.len()
        ));
    }
    Ok(t_len)
}

#[inline]
fn run_chunk_bwd_pass(
    d_read: &[f32],
    q: &[[f32; HMEM_MODES]],
    k: &[[f32; HMEM_MODES]],
    beta: &[f32],
    decay_f: f32,
    err_live: &[bool],
    t_start: usize,
    t_end: usize,
    mut dhmem: [f32; HMEM_MODES],
    dh_out: &mut [[f32; HMEM_MODES]],
    d_err_out: &mut [f32],
) -> [f32; HMEM_MODES] {
    for t in (t_start..t_end).rev() {
        let mut dh = [0.0f32; HMEM_MODES];
        let mut proj = 0.0f32;
        for m in 0..HMEM_MODES {
            let v = dhmem[m] + d_read[t] * q[t][m];
            dh[m] = v;
            proj += k[t][m] * v;
        }
        let d_err = if err_live[t] { beta[t] * proj } else { 0.0 };
        dh_out[t] = dh;
        d_err_out[t] = d_err;
        for m in 0..HMEM_MODES {
            dhmem[m] = decay_f * (dh[m] - d_err * k[t][m]);
        }
    }
    dhmem
}

/// Sequential exact linear `dhmem[16]` backward recurrence from `t = T-1` down to `0`.
pub fn seq_bwd_scan_ref(
    d_read: &[f32],
    q: &[[f32; HMEM_MODES]],
    k: &[[f32; HMEM_MODES]],
    beta: &[f32],
    decay_f: f32,
    err_live: &[bool],
) -> Result<BwdScanOutput, String> {
    let t_len = validate_scan_inputs(d_read, q, k, beta, err_live)?;
    let mut dh = vec![[0.0f32; HMEM_MODES]; t_len];
    let mut d_err = vec![0.0f32; t_len];
    let dhmem_exit = run_chunk_bwd_pass(
        d_read,
        q,
        k,
        beta,
        decay_f,
        err_live,
        0,
        t_len,
        [0.0f32; HMEM_MODES],
        &mut dh,
        &mut d_err,
    );
    Ok(BwdScanOutput {
        dh,
        d_err,
        dhmem_exit,
    })
}

/// 2-Pass chunkwise-parallel `dhmem[16]` backward scan reference (`T % chunk_len == 0`):
/// - Pass 1A: per-chunk `local[c][16]` + exact `16×16` transition matrix `M[c] = A_{t0} · ... · A_{t1-1}`
/// - Pass 1B: sequential `C`-step chunk prefix `carry[c-1] = M[c] @ carry[c] + local[c]`
/// - Pass 2: independent per-chunk backward pass initialized from `carry[c]`.
pub fn chunk_bwd_scan_ref(
    d_read: &[f32],
    q: &[[f32; HMEM_MODES]],
    k: &[[f32; HMEM_MODES]],
    beta: &[f32],
    decay_f: f32,
    err_live: &[bool],
    chunk_len: usize,
) -> Result<BwdScanOutput, String> {
    let t_len = validate_scan_inputs(d_read, q, k, beta, err_live)?;
    if chunk_len == 0 || t_len % chunk_len != 0 {
        return Err(format!(
            "chunk_len ({chunk_len}) must be > 0 and divide T ({t_len})"
        ));
    }
    let n_chunks = t_len / chunk_len;

    // Pass 1A: per chunk independently
    let mut locals = vec![[0.0f32; HMEM_MODES]; n_chunks];
    let mut mats = vec![[[0.0f32; HMEM_MODES]; HMEM_MODES]; n_chunks];
    let mut scratch_dh = vec![[0.0f32; HMEM_MODES]; t_len];
    let mut scratch_err = vec![0.0f32; t_len];

    for c in 0..n_chunks {
        let t_start = c * chunk_len;
        let t_end = t_start + chunk_len;
        locals[c] = run_chunk_bwd_pass(
            d_read,
            q,
            k,
            beta,
            decay_f,
            err_live,
            t_start,
            t_end,
            [0.0f32; HMEM_MODES],
            &mut scratch_dh,
            &mut scratch_err,
        );

        let mut mat = [[0.0f32; HMEM_MODES]; HMEM_MODES];
        for i in 0..HMEM_MODES {
            mat[i][i] = 1.0;
        }
        for t in t_start..t_end {
            let b_eff = if err_live[t] { beta[t] } else { 0.0 };
            for i in 0..HMEM_MODES {
                let mut dot_i = 0.0f32;
                for r in 0..HMEM_MODES {
                    dot_i += mat[i][r] * k[t][r];
                }
                for j in 0..HMEM_MODES {
                    mat[i][j] = decay_f * (mat[i][j] - b_eff * dot_i * k[t][j]);
                }
            }
        }
        mats[c] = mat;
    }

    // Pass 1B: sequential C-step carry propagation from c = C-1 down to 1
    let mut carries = vec![[0.0f32; HMEM_MODES]; n_chunks];
    for c in (1..n_chunks).rev() {
        let mut next = locals[c];
        for i in 0..HMEM_MODES {
            let mut acc = 0.0f32;
            for j in 0..HMEM_MODES {
                acc += mats[c][i][j] * carries[c][j];
            }
            next[i] += acc;
        }
        carries[c - 1] = next;
    }

    // Pass 2: independent per-chunk backward pass from carry[c]
    let mut dh = vec![[0.0f32; HMEM_MODES]; t_len];
    let mut d_err = vec![0.0f32; t_len];
    let mut dhmem_exit = [0.0f32; HMEM_MODES];
    for c in 0..n_chunks {
        let t_start = c * chunk_len;
        let t_end = t_start + chunk_len;
        let exit = run_chunk_bwd_pass(
            d_read,
            q,
            k,
            beta,
            decay_f,
            err_live,
            t_start,
            t_end,
            carries[c],
            &mut dh,
            &mut d_err,
        );
        if c == 0 {
            dhmem_exit = exit;
        }
    }

    Ok(BwdScanOutput {
        dh,
        d_err,
        dhmem_exit,
    })
}

/// Packs two biased signed 4-bit momentum values in `-7..=7` (`0..=14` biased) into one byte:
/// low nibble = even column `m0`, high nibble = odd column `m1`.
#[inline]
pub fn pack_m_i4(m0: i8, m1: i8) -> u8 {
    let u0 = (m0.clamp(-(LOWSTATE_M_MAX as i8), LOWSTATE_M_MAX as i8) + (LOWSTATE_M_BIAS as i8)) as u8;
    let u1 = (m1.clamp(-(LOWSTATE_M_MAX as i8), LOWSTATE_M_MAX as i8) + (LOWSTATE_M_BIAS as i8)) as u8;
    (u0 & 0x0F) | ((u1 & 0x0F) << 4)
}

/// Unpacks one byte into two signed momentum integers `(m0, m1)` in `-7..=7`.
#[inline]
pub fn unpack_m_i4(b: u8) -> (i8, i8) {
    let m0 = (b & 0x0F).min(14) as i8 - (LOWSTATE_M_BIAS as i8);
    let m1 = ((b >> 4) & 0x0F).min(14) as i8 - (LOWSTATE_M_BIAS as i8);
    (m0, m1)
}

/// Low-state optimizer bytes per matrix (`Q15` weights `2B/elem` + packed `INT4` `m` `0.5B/elem` + `8B/row` scalars).
#[inline]
pub fn lowstate_vram_bytes(rows: usize, cols: usize) -> usize {
    rows * cols * 2 + rows * (cols / 2) + rows * 8
}

/// Compression ratio relative to standard `FP32 master (4B) + FP32 m (4B) + FP32 v (4B) = 12B/elem`.
#[inline]
pub fn lowstate_vram_ratio(rows: usize, cols: usize) -> f64 {
    ((rows * cols * 12) as f64) / (lowstate_vram_bytes(rows, cols) as f64)
}

/// Exact row-wise `Q15 + Packed INT4 Momentum + Row-RMS` AdamW update (`beta1=0.9, beta2=0.999, eps=1e-6`).
pub fn lowstate_opt_step_row(
    w_q15: &mut [i16],
    m_i4_packed: &mut [u8],
    m_scale: &mut f32,
    v_row: &mut f32,
    grad: &[f32],
    lr: f32,
    inv_tokens: f32,
    wd: f32,
    bc1_inv: f32,
    bc2_inv: f32,
    max_w: f32,
) {
    let cols = w_q15.len();
    assert_eq!(cols, grad.len(), "grad len {} != w_q15 len {cols}", grad.len());
    assert_eq!(cols % 2, 0, "cols ({cols}) must be even for packed INT4 momentum");
    assert_eq!(m_i4_packed.len(), cols / 2);

    let max_abs_g = grad.iter().fold(0.0f32, |m, &g| m.max(g.abs()));
    if max_abs_g == 0.0 {
        return;
    }

    let mut g_sq_sum = 0.0f32;
    for &g_raw in grad {
        let g_c = (g_raw * inv_tokens).clamp(-2.0, 2.0);
        g_sq_sum += g_c * g_c;
    }
    let v_new = 0.999f32 * (*v_row) + 0.001f32 * (g_sq_sum / (cols as f32));
    *v_row = v_new;
    let rms_inv = 1.0f32 / ((v_new * bc2_inv).sqrt() + 1e-6f32);

    let mut m_new = vec![0.0f32; cols];
    let mut m_max = 0.0f32;
    let old_scale = *m_scale * (1.0f32 / 7.0f32);
    for p in 0..(cols / 2) {
        let (mq0, mq1) = unpack_m_i4(m_i4_packed[p]);
        let c0 = p * 2;
        let c1 = c0 + 1;

        let g0 = (grad[c0] * inv_tokens).clamp(-2.0, 2.0);
        let mn0 = 0.9f32 * ((mq0 as f32) * old_scale) + 0.1f32 * g0;
        m_new[c0] = mn0;
        m_max = m_max.max(mn0.abs());

        let g1 = (grad[c1] * inv_tokens).clamp(-2.0, 2.0);
        let mn1 = 0.9f32 * ((mq1 as f32) * old_scale) + 0.1f32 * g1;
        m_new[c1] = mn1;
        m_max = m_max.max(mn1.abs());
    }
    *m_scale = m_max;

    let inv_m_max_7 = if m_max > 0.0 { 7.0f32 / m_max } else { 0.0 };
    for p in 0..(cols / 2) {
        let c0 = p * 2;
        let c1 = c0 + 1;
        let mq0 = if m_max > 0.0 {
            (m_new[c0] * inv_m_max_7).round().clamp(-7.0, 7.0) as i8
        } else {
            0
        };
        let mq1 = if m_max > 0.0 {
            (m_new[c1] * inv_m_max_7).round().clamp(-7.0, 7.0) as i8
        } else {
            0
        };
        m_i4_packed[p] = pack_m_i4(mq0, mq1);

        for c in [c0, c1] {
            let w_old = (w_q15[c] as f32) * (1.0f32 / 32_768.0f32);
            let w_new = (w_old * (1.0f32 - lr * wd) - lr * (m_new[c] * bc1_inv) * rms_inv)
                .clamp(-max_w, max_w);
            w_q15[c] = (w_new * 32_768.0f32)
                .round()
                .clamp(-32_767.0f32, 32_767.0f32) as i16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((self.0 >> 32) as u32) as f32 / (u32::MAX as f32);
            u * 2.0 - 1.0
        }
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x as f64) - (y as f64);
            num += d * d;
            den += (x as f64) * (x as f64);
        }
        (num / den.max(1e-30)).sqrt()
    }

    #[test]
    fn p2c_chunk_bwd_scan_matches_sequential_exact_heads_0_and_7() {
        let t_len = 64usize;
        let chunk_len = 16usize;
        let mut rng = Lcg(0x2C2C_2026_0007);

        let mut d_read = vec![0.0f32; t_len];
        let mut q = vec![[0.0f32; HMEM_MODES]; t_len];
        let mut k = vec![[0.0f32; HMEM_MODES]; t_len];
        let mut beta = vec![0.0f32; t_len];
        let mut err_live = vec![true; t_len];

        for t in 0..t_len {
            d_read[t] = rng.next_f32() * 0.7;
            beta[t] = 0.1 + 0.35 * (rng.next_f32() * 0.5 + 0.5);
            err_live[t] = t % 9 != 4;
            let mut norm2 = 0.0f32;
            for m in 0..HMEM_MODES {
                let v = rng.next_f32();
                q[t][m] = v;
                norm2 += v * v;
            }
            let inv = 0.9 / norm2.sqrt().max(1e-6);
            for m in 0..HMEM_MODES {
                q[t][m] *= inv;
            }
            if t > 0 {
                k[t] = q[t - 1];
            }
        }

        for (name, decay_f) in [("head0", 512.0f32 / 1024.0), ("head7", 1023.0f32 / 1024.0)] {
            let seq = seq_bwd_scan_ref(&d_read, &q, &k, &beta, decay_f, &err_live).unwrap();
            let chk =
                chunk_bwd_scan_ref(&d_read, &q, &k, &beta, decay_f, &err_live, chunk_len).unwrap();

            let seq_dh_flat: Vec<f32> = seq.dh.iter().flat_map(|r| r.iter().copied()).collect();
            let chk_dh_flat: Vec<f32> = chk.dh.iter().flat_map(|r| r.iter().copied()).collect();
            let r_dh = rel_l2(&seq_dh_flat, &chk_dh_flat);
            let r_err = rel_l2(&seq.d_err, &chk.d_err);
            let r_exit = rel_l2(&seq.dhmem_exit, &chk.dhmem_exit);
            println!(
                "P2C_CHUNK_SCAN_{name} dh_rel_l2={r_dh:.3e} d_err_rel_l2={r_err:.3e} exit_rel_l2={r_exit:.3e}"
            );
            assert!(r_dh < 1e-6, "{name} dh rel_l2={r_dh}");
            assert!(r_err < 1e-6, "{name} d_err rel_l2={r_err}");
            assert!(r_exit < 1e-6, "{name} exit rel_l2={r_exit}");
        }

        assert!(chunk_bwd_scan_ref(&d_read, &q, &k, &beta, 0.5, &err_live, 15).is_err());
        assert!(chunk_bwd_scan_ref(&d_read, &q, &k, &beta, 0.5, &err_live, 0).is_err());
    }

    #[test]
    fn p2c_lowstate_optimizer_nibble_vram_skip_and_quadratic_convergence() {
        // 1. Exact nibble roundtrip across all -7..=7 x -7..=7
        for m0 in -7i8..=7i8 {
            for m1 in -7i8..=7i8 {
                let b = pack_m_i4(m0, m1);
                assert_eq!(unpack_m_i4(b), (m0, m1), "roundtrip failed for ({m0}, {m1})");
            }
        }

        // 2. Exact 4.77x VRAM compression ratio at cols=512 (and >= 4.70 at cols=256)
        let ratio_512 = lowstate_vram_ratio(120, 512);
        let ratio_256 = lowstate_vram_ratio(120, 256);
        println!("P2C_LOWSTATE_VRAM_RATIO cols512={ratio_512:.4}x cols256={ratio_256:.4}x");
        assert!(ratio_512 >= 4.70 && (ratio_512 - 4.770186).abs() < 1e-4);
        assert!(ratio_256 >= 4.70);

        // 3. Zero-grad row skip preserves weight, m, m_scale, v_row bit-for-bit
        let cols = 64usize;
        let mut w_z = vec![1234i16; cols];
        let mut m_z = vec![pack_m_i4(3, -5); cols / 2];
        let mut ms_z = 0.42f32;
        let mut vr_z = 0.11f32;
        let zero_g = vec![0.0f32; cols];
        lowstate_opt_step_row(
            &mut w_z,
            &mut m_z,
            &mut ms_z,
            &mut vr_z,
            &zero_g,
            1e-2,
            1.0,
            0.01,
            1.0,
            1.0,
            0.99,
        );
        assert!(w_z.iter().all(|&w| w == 1234));
        assert!(m_z.iter().all(|&b| b == pack_m_i4(3, -5)));
        assert_eq!(ms_z, 0.42);
        assert_eq!(vr_z, 0.11);

        // 4. Quadratic loss minimization drops > 100x over 120 steps
        let dim = 128usize;
        let target: Vec<f32> = (0..dim)
            .map(|c| (((c as f32) * 0.23).sin() * 0.35).clamp(-0.4, 0.4))
            .collect();
        let mut w_q15 = vec![0i16; dim];
        for c in 0..dim {
            let init = (((c as f32) * 0.41 + 1.0).cos() * 0.25).clamp(-0.4, 0.4);
            w_q15[c] = (init * 32_768.0).round() as i16;
        }
        let mut m_pack = vec![pack_m_i4(0, 0); dim / 2];
        let mut m_scale = 0.0f32;
        let mut v_row = 0.0f32;
        let mut grad = vec![0.0f32; dim];

        let quad_loss = |wq: &[i16]| -> f64 {
            let mut s = 0.0f64;
            for c in 0..dim {
                let d = (wq[c] as f64) / 32_768.0 - (target[c] as f64);
                s += 0.5 * d * d;
            }
            s
        };
        let loss_0 = quad_loss(&w_q15);
        for step in 1..=120usize {
            for c in 0..dim {
                grad[c] = (w_q15[c] as f32) / 32_768.0 - target[c];
            }
            let bc1_inv = 1.0f32 / (1.0f32 - 0.9f32.powi(step as i32));
            let bc2_inv = 1.0f32 / (1.0f32 - 0.999f32.powi(step as i32));
            lowstate_opt_step_row(
                &mut w_q15,
                &mut m_pack,
                &mut m_scale,
                &mut v_row,
                &grad,
                0.02,
                1.0,
                0.0,
                bc1_inv,
                bc2_inv,
                0.99,
            );
        }
        let loss_end = quad_loss(&w_q15);
        let drop = loss_0 / loss_end.max(1e-30);
        println!(
            "P2C_LOWSTATE_QUAD_LOSS init={loss_0:.6e} end={loss_end:.6e} drop={drop:.1}x"
        );
        assert!(drop > 100.0, "quadratic loss drop {drop}x <= 100x");
    }
}
