# carrier-grad-fix (P1): exact temporal-mixer backward, behind off-by-default flags

Branch `carrier-grad-fix` (902e372, from main `c641a6c`), merged into main as `deb3435` on 13 Dec 2026 on
Casey's go-ahead, after the bake-off merge `15f1f78`. The P1 flags stay off by default, and whether to turn
them on for training waits on the gradient check on wick's GPU and the A/B. With no P1 flag the trainer runs
exactly the v19/P0 code: every kernel from `c641a6c` and `a08514d` compiles to the same PTX as before (checked
with NVRTC, see below), and the new kernels only launch when a P1 flag or `--diag-every` asks for them.

## What the v19 backward gets wrong (uor_r4_gate1.cu at c641a6c)

Units, from `hopf_sh_seq_fwd_kernel`: carrier and `x_norm` are Q8 (256 = 1.0); `w_conv`, `w_sh_out` are Q10;
q and k are Q8 clamped to ±256; `hmem` is Q10 (`wr = (kv*v0)>>6 = 1024*k*v`).

| Line (cu unless noted) | v19 | Exact | Verdict |
|---|---|---|---|
| 1423, 1472 `0.25f` (mix) | `(qv*next)>>12 = 64*q*hm`, `mix_out/256 = 0.25*wout*sum(q*hm)` | 0.25 | **v19 is right** |
| 1474 `d_from_conv * 0.5f` | `conv_out/256 = sum_k wc_k * x_{t-k}` | 1.0 | **v19 halves the conv path** |
| 339 conv `±512`, 360 mix `±512` | gradient passes through saturated outputs | 0 where saturated | **v19 is missing the masks** |
| 336 v `±2048` | gradient passes | 0 where `|v_in| > 2048` | missing mask |
| 323-324 k/q `±256` | gradient passes | 0 where saturated | missing mask (not in the original ask) |
| gate1.rs 2260, 2344 (norm bwd) | scale = 256/rms(normed **output**) = 1 | 256/rms(norm **input**) | **v19 drops the norm's 1/rms** |

The last row is the second half of the story. Both norms around the mixer get the normed output as `vecs`
(the input was overwritten), so their backward never divides by the input's RMS. The mid-block norm's input is
`x_norm + conv + mix`, whose RMS grows with `1 + sum(wc)`; the true Jacobian divides that growth back out. The
v19 backward keeps the conv gain (at half strength) and drops the division, so the per-block carrier gain grows
with `w_conv`, and the unmasked conv gradient keeps pushing `w_conv` toward its 2.0 cap. Changing 0.5 to 1.0
alone makes that gain larger, not smaller (see the `exact` column below).

Not changed, and not exact by design: `d_q`/`d_k` carry `1/sqrt(d_head)`; the int4 straight-through
projections back into the carrier use `0.25/sqrt(qk_dim)` (q/k) and `0.5/sqrt(d_model)` (v); there is no
backward through the rotor -> spherical-harmonic path. Also seen, not changed: the forward's per-term floor
`(qv*next)>>12` biases the memory read by about -4 units per channel (-0.06 in q*hm units), which is a
quarter of its RMS when q is small. Changing it breaks bit-parity with `model.rs` and the studio engines.

## Options added

| Flag | Effect |
|---|---|
| `--carrier-exact-bwd` | `hopf_sh_seq_bwd_exact_kernel`: conv factor 1.0; zero derivative where conv/mix ±512, v ±2048, k/q ±256 saturate (recomputed bit-exactly from the saved buffers); `w_sh_out` gradient from the integer read the forward used; the ±4 clamps stay as fuses and are counted. |
| `--norm-true-scale` | `row_rms_q8_kernel` records each block's pre-block and mid-block norm input RMS in the forward; `centered_rmsnorm_bwd_inscale_kernel` scales by 256/rms(input). Block 0's input is the embedding (RMS ~140), so its gradient gets about 1.8x larger. |
| `--grad-check` | `src/gradcheck.rs`: 2-block chain of [norm -> mixer -> norm -> + residual] with the real kernels, unsaturated and saturated settings, directional finite differences vs four arms (v19, v19+norm, exact, exact+norm); cross-checks the clamp-stats kernel against a host recount. Needs no data. |
| `--diag-every N` (existing) | now also prints `[P1 ...]` lines: forward clamp saturation per block, `w_conv` gain per block (`1+sum(wc)` and the v19 `1+0.5*sum(wc)`), the true norm scale 256/rms per block, and with `--carrier-exact-bwd` the ±4 fuse hits. Read-only. |

`run_carrier_ab.sh` (in `uor-r4-native/`) runs the gradient check, stops unless it passes, measures saturation
on the v19 control checkpoint, then runs the 1,000-step A/B: A = v19, B = `--carrier-exact-bwd`,
C = `--carrier-exact-bwd --norm-true-scale`, all on the pair7k Gate 2E settings.

## What was checked here (no GPU in this environment)

- The CUDA file compiles (NVRTC 12.9 to PTX, then `ptxas -arch=sm_89`; there is no `nvcc` driver here, so
  `build.rs` ran through a shim that does the same). All 26 existing kernels give the same PTX as `c641a6c`
  apart from line info and label numbers. New kernels: 64, 64, 22 and 18 registers.
- `cargo build --release -p uor-r4-cuda-train` builds with no new warnings; `cargo test --release`: 27 passed.
- `carrier_fd_ref.py`: a CPU port (integer forward, float backward) of the same chain. Output in
  `carrier_fd_ref.out`. Slope = analytic / finite difference, 24 directions:

| Gradient of | setting | v19 | v19+norm | exact | exact+norm |
|---|---|---|---|---|---|
| input carrier (2 blocks) | unsaturated | 0.55 | 0.90 | 0.61 | **0.995** |
| input carrier (2 blocks) | saturated (w_conv near 2.0) | 1.87 | 0.50 | 3.71 | **1.003** |
| block 0 w_conv | saturated | 5.71 | 0.84 | 7.02 | **1.03** |
| block 1 w_sh_out | saturated | 2.84 (corr 0.54) | 1.13 | 2.60 | **1.04** |

Not checked here: the CUDA kernels themselves on a GPU (`--grad-check` does that on wick), and training
behaviour (the A/B).
