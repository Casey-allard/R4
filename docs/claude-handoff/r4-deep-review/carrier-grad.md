# What drives the v19 carrier gradient into its ±4 clamp (13 Dec 2026)

## Update, 13 Dec evening: Casey's fixed-point check, and the fix on a branch

**Casey is right on both factors.** Checked against `hopf_sh_seq_fwd_kernel` (q/k Q8 clamped to ±256, `hmem` Q10 because `wr = (kv*v0)>>6 = 1024*k*v`, `w_sh_out` and `w_conv` Q10, carrier Q8):

- **0.25 on lines 1423 and 1472 is exact.** `(qv*next)>>12 = 64*q*hm`, so `mix_out/256 = 0.25*wout*sum(q*hm)`. My earlier note called it a hand-set factor; that was wrong (struck through below).
- **0.5 on line 1474 should be 1.0.** `conv_out/256 = sum_k wc_k*x_{t-k}` with no extra scale.
- **Masks:** conv ±512 (line 339) and mix ±512 (line 360) need zero derivative where they saturate, for the carrier path and for the `w_conv` and `w_sh_out` gradients. The v ±2048 clamp (line 336) needs a mask on `d_v`. I also masked the k/q ±256 clamp (lines 323-324), which has the same problem.

**A second gap matters more than the 0.5, and it answers Casey's question about 1+sum(wc).** Both RMS norms around the mixer get the *normed output* as `vecs` in the backward (the input was overwritten), so their scale `256/rms` is about 1 whatever the input RMS was (`gate1.rs` 2260 and 2344). The mid-block norm's input is `x_norm + conv + mix`, whose RMS grows with `1 + sum(wc)`. The true backward divides that growth back out; v19 keeps the conv gain and never divides. So with 0.5 changed to 1.0 and nothing else, the per-block gain grows *faster*. The masks alone do not stop it either, because the unsaturated channels still carry the full gain.

CPU finite-difference reference of the 2-block chain [norm, mixer, norm, residual], integer forward ported from the kernels (`experiments/carrier-grad-fix/carrier_fd_ref.py` on the branch). Slope = analytic / finite difference over 24 random directions; 1.00 is exact:

| Gradient of | Setting | v19 | v19 + true norm scale | exact mixer | exact mixer + true norm scale |
|---|---|---|---|---|---|
| input carrier | unsaturated | 0.55 | 0.90 | 0.61 | **0.995** |
| input carrier | saturated (w_conv near 2.0, ~20% conv/mix clamped) | 1.87 | 0.50 | 3.71 | **1.003** |
| block 0 w_conv | saturated | 5.71 | 0.84 | 7.02 | **1.03** |
| block 1 w_sh_out | saturated | 2.84 | 1.13 | 2.60 | **1.04** |

Gain through each saturated mixer backward: v19 1.73-1.77×, exact mixer 2.23-2.38× (factor 1.0 raises it), and only the norm scale brings the whole block back to about 1. Unsaturated, all arms are about 1.0×.

Other things the reference showed (shown, not changed):

- **Not exact by design, left as v19:** `d_q`/`d_k` carry `1/sqrt(d_head)`; the int4 straight-through projections back into the carrier use `0.25/sqrt(qk_dim)` (q/k) and `0.5/sqrt(d_model)` (v). The gradient check expects `1/sqrt(d_head)` on q and k.
- **Forward floor bias:** each term of `(qv*next)>>12` floors, so the memory read sits about 4 units (0.06 in q·hm) low per channel; in the unsaturated setting that is a quarter of its RMS. Fixing it changes the forward and breaks parity with `model.rs` and the studio, so it is only flagged. The exact backward uses the integer read for the `w_sh_out` gradient.

**Merged to main as deb3435 on Casey's go-ahead (branch `carrier-grad-fix`, commit 902e372, PR #1):** `--carrier-exact-bwd` (new exact mixer kernel), `--norm-true-scale` (records the pre-norm RMS in the forward, new norm backward), `--grad-check` (the same check on the GPU with the real kernels, 4 arms, 2 settings), extra `[P1]` lines on `--diag-every` steps (clamp saturation per block, w_conv gain per block, true norm scales, ±4 fuse hits), and `run_carrier_ab.sh`. All off by default; the 26 existing kernels compile to identical PTX. Built here with NVRTC + ptxas (no nvcc, no GPU); `cargo test` 27/27. Not run on a GPU yet.

The original analysis follows, with corrections marked.

---

Code: Casey-allard/r4 main at c641a6c (merge of wick-p0-diag; the v19 training kernels are the ones wick ran). Logs: `experiments/wick-logs/pair7k/v19_control.log` (paired run, v19 control, B24 L512, clip off, diagnostics every 100 steps). Read-only analysis; nothing run on wick.

## Short answer

The gradient that reaches the top of the stack never grows. It grows on its way down, block by block, and the growth starts small and rises with training. The leading suspect, from the code, is the temporal-mixer backward in `hopf_sh_seq_bwd_kernel`: it passes the gradient through the 4-tap conv (and the memory read-out) as if the forward clamps never fired. It multiplies the carrier gradient per channel by roughly 1 + 0.5·Σ(conv taps), with no saturation mask. The same unmasked gradient keeps pushing `w_conv` up until it sits at its cap. Larger taps mean more backward gain, which pushes the taps up further. Because the conv is per channel, the same channels get amplified in every block and hit ±4 long before the RMS looks large.

This is a strong hypothesis, not a proven cause: the lower blocks' conv weights and the forward clamp saturation are not logged.

## Shown in the logs

Per-block carrier-gradient RMS (`[DIAG] carrier`, gradient arriving at each block's output, top block first):

| Step | RMS at top (b11) | RMS into embedding | Mean per-block gain going down (max) | Gain b0 → embedding | Highest block hitting ±4 | Elements at ±4 |
|---|---|---|---|---|---|---|
| 500 | 0.036 | 0.039 | 1.007 (1.008) | 1.01 | none | 0 |
| 1000 | 0.041 | 0.055 | 1.024 (1.039) | 1.03 | embedding | 2 |
| 3000 | 0.050 | 0.072 | 1.025 (1.063) | 1.09 | embedding | 1 |
| 3600 | 0.055 | 0.082 | 1.025 (1.066) | 1.13 | embedding | 5 |
| 3800 | 0.048 | 0.095 | 1.040 (1.090) | 1.30 | b0 | 22 |
| 4000 | 0.052 | 0.166 | 1.086 (1.331) | 1.32 | b0 | 882 |
| 4200 | 0.050 | 0.243 | 1.138 (1.332) | 1.21 | b2 | 4,636 |
| 4400 | 0.057 | 0.624 | 1.190 (1.316) | 1.66 | b3 | 11,821 |
| 5000 | 0.059 | 1.141 | 1.253 (1.418) | 1.69 | b6 | 58,312 |
| 7000 | 0.052 | 1.455 | 1.385 (2.333) | 1.15 | b8 | 272,093 |

- **The loss side is not the source.** The top-of-stack gradient stays at RMS ~0.05, max ~0.5–0.6, from step 500 to 7,000.
- **The backward gain per block rises steadily with training.** It goes from 1.007 at step 500 to about 1.025 by step 3,000. The jump to 1.09 at step 4,000 and 1.19 at step 4,400 comes before most of the router collapse (block 2 at 38.9% on one expert at step 4,400).
- **Saturation starts at the embedding and climbs one block about every 200 steps.** That is what compounding looks like: the bottom carries the product of every block's gain.
- **Max far above RMS.** At step 3,000 the max at the embedding is 4.0 while the RMS is 0.07 (~55×). A few channels are amplified, not the whole vector.
- **The conv taps grow steadily to the cap** (top block only is logged, `[XRAY]` lines): `b11 max|w_conv|` is 0.33 (step 1,000), 0.62 (2,000), 0.93 (3,000), 1.37 (4,000), then 2.000 (5,000 onward), where 2.000 is the cap (`max_q10 = 2048`, `gate1.rs:2786`). `max|w_sh_out|` goes 0.63, 1.18, 1.23, 1.39, then 1.70. The AdamW ±2 element clamp never fires (diag-4000).
- **The EMA router run also collapses** (`pair7k/ema.log`), so the router-bias rule is not the root cause.

## Shown in the code (r4 c641a6c, `crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu`)

Forward, `hopf_sh_seq_fwd_kernel`:
- `:339` `conv_out = clamp(conv_acc >> 10, -512, 512)`: hard clamp on the 4-tap conv.
- `:360` `mix_out = clamp((acc * w_sh_out) >> 10, -512, 512)`: hard clamp on the memory read-out.
- `:362` `carrier = x_norm + conv_out + mix_out`: the residual restarts from the normalised input each block.

Backward, `hopf_sh_seq_bwd_kernel`:
- `:1402` `gw_c0 += dc * val` (and the lagged taps): the `w_conv` gradient has no mask for the `:339` clamp, so it keeps pushing the taps after the output is pinned. That fits taps that grow to the cap and stay there.
- `:1407` `d_from_conv = dc*wc0 + (lagged dc*wc1..wc3)`, and `:1474` `d_carrier = clamp(dc + 0.5*d_from_conv, ±4)`. The gain on the residual gradient is roughly 1 + 0.5·Σ taps per channel. The exact derivative is 1 + Σ taps where the conv isn't clamped, and exactly 1 where it is. The 0.5 is a fixed hand-tuned factor, and nothing masks saturated positions.
- `:1423`, `:1425`, `:1472`: ~~the read-out path uses another fixed 0.25~~ **[Corrected: the 0.25 is exact, see the update.]** The read-out path has its own ±4 clamp on `dhmem`, and no mask for the `:360` clamp.
- Other hand-set factors feed the same carrier: `:1304` experts (0.25), `:1528` q/k projection (0.25), `:1565` v projection (0.5), each followed by a ±4 clamp.
- `:1036` RMS-norm backward: the scale `256/rms` is computed from the saved *normalised* vector (`saved_normed`, RMS ≈ 256), so it is ≈ 1 everywhere. For blocks 1–11 the carrier enters at RMS ≈ 256 (`carrier_rms` 249–256 in XRAY), so that is about right there. For block 0 the input is the embedding at RMS 132–148, so the code understates that step by about 1.8×. That works against the blow-up, so it's not the cause. The RMS before the mid-block norm is not logged, so whether that norm's backward is also mis-scaled is unknown. **[Update: it is mis-scaled by construction, and that works for the blow-up, not against it. See the update at the top.]**

## Inferred, not shown

- That the lower blocks' `w_conv` grows like b11's: only b11 is logged.
- That the forward conv and read-out clamps are saturating on many positions by step 3,500–4,000: no saturation share is logged.
- That the unmasked conv backward is the main driver, rather than the expert or projection backward terms: these were never isolated.
- How the gradient blow-up leads to router collapse: plausibly, inflated gradients to lower blocks' gates and experts arrive faster than Adam's second-moment estimate adapts. Not measured.

## Cheapest way to confirm (no training-code change, ~1 GPU-hour)

1. **Add read-only logging (same pattern as `--diag-every`), per block:**
   - the share of `conv_out` and `mix_out` positions at ±512;
   - max and mean |`w_conv`| and |`w_sh_out`|;
   - the RMS of the carrier before the mid-block norm;
   - the per-block backward gain.

   Rerun the 4,000-step replica. The prediction: the clamp shares and the lower-block `w_conv` rise ahead of the per-block gain, with the gain highest in the blocks whose taps are largest.
2. **Run a CUDA gradcheck (rule 2) on a 2-block, d=64 model with large `w_conv`.** The prediction: the finite-difference and kernel gradients disagree at saturated positions, and by about 2× elsewhere (the 0.5).

## Fix to test after that (1,000-step A/B, same settings as the ablation)

- **Use the exact derivative at the clamps.**
  - Save one saturation bit per token and channel for `conv_out` and `mix_out`.
  - At saturated positions, give zero gradient to `d_from_conv`, `gw_c*`, `d_acc` and `g_wout`.
  - Use factor 1 instead of 0.5 on `:1474` ~~and 0.25~~ **[Corrected: keep 0.25, it is exact.]**
- **Turn the ±4 clamps into logged fuses.** Keep them, but print the share of elements hitting each one, as amended rule 2 already says. They should read ~0% after the fix.
- ~~**Optionally,**~~ **Use the saved pre-norm RMS in the norm backward** for both norms around the mixer. It costs one float per token per norm. **[Update: not optional; without it factor 1.0 raises the gain.]**
- **Pass criteria:**
  - the per-block gain stays ≤ 1.05 through step 4,000;
  - no element hits ±4;
  - the lower-block `w_conv` stops climbing to the cap;
  - validation is no worse than base 3.709 at step 1,000.

Then rerun to step 7,000.
