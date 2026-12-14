# P2: what cancels `x_norm` in the upper blocks (13 Dec 2026)

Track 2, step 1 of the upper-block gain fix (`../stab7k/DIAGNOSIS.md`). This step only measures; it changes no model state or format.

## Answer

**`conv_out` alone, not `mix_out`.**

- In blocks 8–11, the 4-tap shift-conv output points against `x_norm`: cos −0.23 to −0.39 at step 2000, with RMS 42–66.
- That pulls the mid-norm input below 256, to RMS 239–250.
- In blocks 1–6 the same conv points along `x_norm` (cos +0.28 to +0.61) and pushes the input above 256, to 275–293.
- `mix_out` (the delta-rule memory read) has RMS about 0.9 in every block, about 0.35% of `x_norm`. It cancels nothing, and it also contributes almost nothing.

## Run

`p2run.sh`: e8v10, `--carrier-exact-bwd --norm-true-scale --diag-every 100`, otherwise the stab7k settings (6m tier, batch 24, seq 512, lr 0.002, `--clip-norm 1e30`). It stopped at step 2000 of a 20000-step schedule and took 31 minutes on the RTX 4090.

- **Validation NLL:** 3.2927 at step 1000 and 2.9639 at step 2000. stab7k (e8) had 3.2955 and 2.9643.
- **Mid-norm scales at step 2000:**

  | | b11 | b8 | b5 | b3 |
  |---|---|---|---|---|
  | This run | 1.052 | 1.026 | 0.881 | 0.886 |
  | stab7k (DIAGNOSIS row 2000) | 1.052 | 1.017 | 0.885 | 0.888 |

  This run is the same regime as stab7k.
- **v10 export kept:** `wick:/mnt/nvme2tb/claude/uor-native/runs/p2diag-runs/p2diag2000.uor-lut`, 104,411,136 bytes, sha256 `126486b4ab180edb4982dbe596e76a657af43ded2e72825137b8a96f10849fe4`. GPU==CPU parity and disk-reload parity are both `0x67de4a4d75a4186e`. The file is not committed.
- **Recompute check:** `recompute_mismatch=0` on all 240 block-steps (20 diagnostic steps × 12 blocks).

## Per block at step 2000 (last block first)

| Block | rms conv | rms mix | rms sum | cos(x, conv) | cos(x, mix) | conv share of sum²/x² | mid-norm 256/rms | rms(exp)/rms(normed) |
|---|---|---|---|---|---|---|---|---|
| b11 | 66.4 | 0.9 | 244.5 | **−0.300** | −0.015 | −0.088 | 1.052 | 0.106 |
| b10 | 63.3 | 0.9 | 239.1 | **−0.385** | −0.008 | −0.129 | 1.076 | 0.085 |
| b9 | 55.4 | 0.9 | 240.3 | **−0.389** | −0.000 | −0.121 | 1.070 | 0.071 |
| b8 | 41.6 | 0.9 | 250.3 | **−0.226** | +0.005 | −0.047 | 1.026 | 0.063 |
| b7 | 34.9 | 0.9 | 267.5 | +0.257 | +0.017 | +0.088 | 0.959 | 0.060 |
| b6 | 43.6 | 0.9 | 283.0 | +0.559 | +0.022 | +0.219 | 0.906 | 0.059 |
| b5 | 52.7 | 0.9 | 291.3 | +0.606 | +0.020 | +0.291 | 0.881 | 0.059 |
| b4 | 57.6 | 0.9 | 293.1 | +0.570 | +0.024 | +0.307 | 0.877 | 0.061 |
| b3 | 59.6 | 0.9 | 290.3 | +0.490 | +0.019 | +0.282 | 0.886 | 0.067 |
| b2 | 56.6 | 0.8 | 283.2 | +0.389 | +0.011 | +0.220 | 0.908 | 0.074 |
| b1 | 49.8 | 0.8 | 274.6 | +0.282 | +0.005 | +0.147 | — | 0.083 |
| b0 | 44.8 | 1.0 | 266.1 | +0.130 | −0.004 | +0.076 | — | 0.092 |

x_norm RMS is 256.0–256.5 in every block. The mix share and the conv·mix share are 0.000 in every block.

**Conv share** is `(Σc² + 2Σx·c)/Σx²`. A negative value means conv removes energy from `x_norm` before the mid-norm, and that is what raises the mid-norm Jacobian scale above 1.

## Over training (cos(x_norm, conv_out))

| Step | b11 | b10 | b9 | b8 | b7 | b6 | b5 |
|---|---|---|---|---|---|---|---|
| 500 | +0.411 | +0.402 | +0.387 | +0.369 | +0.354 | +0.333 | +0.307 |
| 1000 | +0.019 | −0.031 | +0.038 | +0.213 | +0.390 | +0.470 | +0.466 |
| 1500 | −0.154 | −0.236 | −0.219 | −0.011 | +0.336 | +0.501 | +0.521 |
| 2000 | −0.300 | −0.385 | −0.389 | −0.226 | +0.257 | +0.559 | +0.606 |

- At step 500 every block's conv points along `x_norm`.
- From step 1000 the top blocks turn against it.
- By step 2000 the cancelling region covers b8–b11, and its lower edge is moving down. At step 7000 stab7k's hump peaked at b5 (DIAGNOSIS).

## Why the earlier conv-gain reading missed it

The existing P1 line reports `1+sum(wc)` per channel, the DC gain of the four taps. At step 2000 its mean is 0.988–1.009 in b8–b10: no net gain.

The cancellation is per token, not DC. The tap sum stays near 0, yet the filter output points against the current token's `x_norm`. That looks like a difference filter with a negative weight on the current token, but this run did not read the individual taps, so that part is inferred.

Only the new direct cosine shows the effect.

## Recommendation: the one-sided D97 mid-norm penalty over targeted decay

This is the lab's reading of the numbers. The fix arm has not been launched.

1. **It targets only the measured cause.** `λ·mean(max(0, 1 − rms_in/256)²)` per block is nonzero only where the mid-norm input falls below 256: b8–b11 at step 2000. In b1–b6 conv raises the input above 256, the penalty is zero there, and their conv stays free.
2. **It follows a moving front.** The cancelling region grew downward from b11 (step 1000) to b8 (step 2000). Decay on a fixed upper-block list would have to guess which blocks to pick. Decay on every block's `w_conv` would also shrink conv in b1–b6.
3. **Conv is the only active temporal path.** mix_out is about 0.35% of `x_norm`, so the 4-tap conv carries almost all temporal context. Weight decay shrinks it by magnitude, whatever its direction. The penalty acts only on the component that cancels, so the conv can rotate away from −x_norm rather than shrink.
4. **The penalty is cheap to compute in the trainer.** `d_rms_mid` is already recorded per row whenever `--norm-true-scale` is on. Its gradient flows into `w_conv` and, through the lagged taps, into earlier tokens' `x_norm`. It is training-only and changes no format, so §3.14 / D97 allows it.

**Expected size.** At step 2000, b10 has rms_in 239.1, so the per-row term is about (1 − 0.934)² ≈ 0.0044 on average. λ must be large enough for that to matter against CE ≈ 3. λ should be set from the measured hump rather than guessed: an initial short sweep of λ ∈ {1, 4, 16} over 2000 steps.

**Suggested pre-registered gate for the fix arm:**
- the hump (peak-block / b11 carrier-gradient RMS) at step 7000 is ≤ 2.0×, against 5.47× in stab7k;
- the step-7000 val NLL is no worse than stab7k's 2.5437 + 0.02.

## Second finding, outside this fix

The delta-rule memory read `mix_out` is almost silent at step 2000 in every block: RMS 0.8–1.0, against an x_norm RMS of 256. Its clamp saturation is 0.00%. Whatever the associative memory stores, it barely reaches the carrier.

This is separate from the gain hump and needs its own look: the `w_sh_out` scale, the `>>12` / `>>10` shifts, and whether hmem fills at all. It bears on recall (rung 1).

## Gates for the diagnostics themselves (`gates.log`)

- **Diagnostics off:** the `--smoke-test` checkpoint sha256 is `8a470c28c5e1a58b…`, equal to main.
- **40-step e8v10 run with diagnostics every 20 steps:** 24 of 24 P2 lines, every one with `recompute_mismatch=0`.
  - That run exited 1 only because of `v10 export needs --v10-run NAME`, a flag I omitted.
- **Planted defect (`p2run.sh`):** changing the P2 kernel's mix accumulator shift from `>>12` to `>>11` gave recompute mismatches of 6,053–15,639 in every block. Restored: the diff is empty, the head is `0d0d4ac`, and the code was rebuilt.
  - The first defect attempt in `p2gates.sh` did not apply (wrong relative path). Its zero-mismatch output is from unmodified code and proves nothing.
