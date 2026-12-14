# stab7k: carrier fix + E8 weight code, 7,000 steps (13 Dec 2026)

Run on wick from the carrier checkout (R4 `b8d8ea0`, trainer equal to `deb3435`) with `run_stab7k.sh`:
`--gate1 --tier 6m … --steps 20000 --stop-at-step 7000 --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --diag-every 100 --carrier-exact-bwd --norm-true-scale --weight-code e8`.
Wall time 22:17:40 → 00:05:21 UTC, exit 0. `e8_fix.log` sha256 `865b987a…dc42f` matches the copy on wick. The E8 arm is training-only and exports no `.uor-lut`. The comparison run is `../pair7k/v19_control.log`: same data, same seed, no flags, ternary/Hopf-LUT experts.

## Verdict: gate (b) passes; gate (a) fails as written

The run did not collapse, but the carrier-gradient amplification behind the v19 collapse is still present and still growing. It is slower and sits higher in the stack.

### Gate (a): no collapse, carrier gain ≤ 1.0, experts healthy, no ±4 runaway

| Check | stab7k | v19 control | Result |
|---|---|---|---|
| Collapse | none; val falls at every eval | val 2.7897 at 4000, then 3.1989 at 5000 | **pass** |
| Experts: H4_alive / route entropy (mean, min block) | 119.8–120.0 / 0.98, ≥ 0.955 at every P0 line from 4000 on | entropy 0.80 by 6900 | **pass** |
| Grad norm (P0 mean, steps 900 → 6900) | 5.4 → 13.2, smooth; 0 clipped | 4.3 → 222.7 | **pass** |
| Per-block carrier gain, end to end (b0/b11)^(1/11), same metric as the A/B | 1.002 at 1000 → 1.025 at 4000 → **1.040 at 7000** | 1.024 → 1.083 → 1.336 | **fail** (> 1.0, rising) |
| Carrier-gradient hump, b11 → peak block | 1.09× at 1000 → 3.05× at 4000 → **5.47× at 7000** (peak b5; 1.33 per block over b11–b5) | 24.2× at 7000 (peak b0) | **fail** (rising) |
| Backward ±4 fuse hits per diagnostic step | 0 through 1200; tens by 3000–4000; hundreds from 4600; **660–1,746 over 6500–7000** (blocks 2–8) | not instrumented | **fail** (rising) |
| Raw d_dcarrier elements > 3.999 at the embedding | 0 / 0 / 8 / 17 / 1 at 3000 / 4000 / 5000 / 6000 / 7000 | 705 / 39,027 / 74,373 at 4000 / 5000 / 7000 | pass, small |

**Reading.** The A/B showed `--norm-true-scale` brings the end-to-end gain under 1 at step 1000 (0.995), and it is still 1.002 here at step 1000. But it climbs 1.002 → 1.040 by step 7000.

In the middle of the stack the gradient grows steadily from block 11 down to block 5, then shrinks toward block 0. At step 7000 the b11 → b5 per-block factor (1.33) equals v19's end-to-end factor at its collapse (1.336), but here it acts over 6 blocks rather than 11 and is damped below block 5.

The growth is steady rather than explosive. v19 went from 2.4× to 6.8× in 500 steps; this hump went from 3.05× to 5.47× over 3,000. That is consistent with a later collapse, not with a fixed mechanism. The fuse hits are a tiny share of elements (≤ about 0.002% of the 6.3M `d_carrier` elements per block per step), but the count rises about tenfold per 2,000 steps.

The forward per-channel conv gain `1+sum(wc)` averages 0.98–1.05 per block at step 7000, with per-channel maxima of 1.77–2.39. Forward conv saturation is ≤ 1.29% (b11).

### Gate (b): val NLL keeps improving past v19's ceiling

| Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 |
|---|---|---|---|---|---|---|---|
| stab7k val NLL | 3.2955 | 2.9643 | 2.8070 | 2.7128 | 2.6406 | 2.5909 | **2.5437** |
| v19 control | 3.3864 | 3.0316 | 2.8675 | **2.7897** | 3.1989 | 3.0318 | 2.9799 |

Val NLL falls at every eval and ends 0.246 below v19's best. **Pass.** Serve Top-1 reaches 46.75%. Reconstruction error of the trained shadow is 0.077–0.078 for the E8 code against 0.226–0.255 for 2-bit (`[BAKEOFF-RECON]`, blocks 0 and 11).

### Log quirk (not a defect in the run)

The `[DONE TRAIN]` line says "20000 steps (245.76M tokens) … 38060 train tok/s". The run stopped at 7000 steps (`next_cursor=86016000` = 7000·24·512), so the actual rate is 86.0M / 6457 s ≈ 13.3k tok/s, matching the `[TRAIN]` lines. The DONE line uses the schedule length, not the stop step.

Nothing was patched or re-run after this result. The optional all-E8 check stays held.
