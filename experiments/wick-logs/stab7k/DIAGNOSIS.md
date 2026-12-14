# stab7k: where the block 11 → block 5 carrier-gradient gain comes from (read-only, 13 Dec 2026)

Inputs: `e8_fix.log` only. The E8 arm saves no checkpoint, so nothing was measured beyond what the run logged. No GPU was used.

## Split of the hump

The hump is the carrier-gradient RMS at its peak block divided by its RMS at block 11. Two factors are logged per block: the true norm Jacobian scales `256/rms(input)` (`[P1 …] true norm Jacobian scale`), for the pre-norm (before the temporal mixer) and the mid-norm (before the experts). In v5+ blocks the residual is `carrier = mid_norm(x) + experts`, so the mid-norm sits on the main residual path.

| Step | Peak | Hump | Product of mid-norm scales above the peak | Product of pre-norm scales | Rest (per block) | Mid-norm scale at b11 / b8 / b5 / b3 |
|---|---|---|---|---|---|---|
| 1000 | b2 | 1.09× | 0.70 | 0.94 | 1.66× (1.058) | 0.983 / 0.967 / 0.940 / 0.950 |
| 2000 | b6 | 1.57× | 1.17 | 1.01 | 1.32× (1.057) | 1.052 / 1.017 / 0.885 / 0.888 |
| 3000 | b6 | 2.25× | 1.51 | 1.03 | 1.45× (1.077) | 1.128 / 1.070 / 0.868 / 0.845 |
| 4000 | b5 | 3.05× | 1.66 | 1.04 | 1.77× (1.099) | 1.202 / 1.106 / 0.863 / 0.819 |
| 5000 | b5 | 3.71× | 1.91 | 1.06 | 1.84× (1.107) | 1.279 / 1.125 / 0.866 / 0.802 |
| 6000 | b5 | 4.63× | 2.21 | 1.05 | 2.00× (1.122) | 1.291 / 1.156 / 0.874 / 0.795 |
| 7000 | b5 | 5.47× | **2.43** | 1.06 | **2.13× (1.134)** | 1.299 / 1.172 / 0.880 / 0.790 |

## Reading

1. **The largest single driver is the mid-norm in blocks 6–11.** Its input RMS falls below 256 there, to about 197 at b11 by step 7000 (scale 1.299), and it rises above 256 in blocks 1–5 (about 324 at b3, scale 0.790). The norm is scale-invariant, so `256/rms` is a real forward gain as well as a backward one: a smaller pre-norm signal is re-amplified. That one factor accounts for 2.43× of the 5.47× and sets the hump's shape. Gradient grows through b11–b6 and is damped through b5–b1.
2. **Its input is the temporal mixer's output,** `x_norm + conv_out + mix_out`. The pre-norm scale stays near 1.0 (1.00–1.02, except b0), so `x_norm` has RMS ≈ 256. An output RMS of 197 therefore means `conv_out + mix_out` partly cancels `x_norm` in the upper blocks; in the lower blocks they add to it. The per-channel conv gain `1+sum(wc)` averages 0.98–1.05 per block, so the mean conv tap sum alone does not explain the cancellation. It could come from the conv mixing in time against anti-correlated neighbours, or from `mix_out` lining up against `x_norm`. The logs cannot separate the two.
3. **The remaining 2.13× (1.134 per block at step 7000, rising from 1.06)** comes from the paths that are not logged one by one: the conv and mixer Jacobians and the expert residual's own Jacobian `d(experts)/d(normed)`.
4. This is a forward-dynamics effect of the exact backward, not a backward bug. With `--carrier-exact-bwd --norm-true-scale` the backward computes the true derivative of the forward.

## What would pin it down (no format change)

- **Diagnostics only:** log, per block, `rms(conv_out)`, `rms(mix_out)`, `cos(x_norm, conv_out)`, `cos(x_norm, mix_out)` and `rms(experts_out)` / `rms(normed)` on the `--diag-every` steps. These are training diagnostics only; serving is untouched.
- **Fix candidates, to choose after that measurement:**
  - (a) A training-only penalty (D97) on the mid-norm's input shrinking, for example `λ·mean(max(0, 1 − rms_in/256)²)` per block. It acts on the cause and leaves the served forward unchanged.
  - (b) Weight decay on `w_sh_out`, if the cancellation is `mix_out`; or on `w_conv` taps, if it is the conv. This is blunter.
  
  Either can be checked in 2,000 steps, by whether the b11 → b5 product stays near 1 while validation tracks stab7k (2.9643 at step 2000).
- **The next run should keep a checkpoint.** The v10 export does that for the E8 arm.
