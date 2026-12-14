# Gain bound and w_sh_out init (13–14 Dec 2026)

This covers Studio's two tracks, the upper-block gain hump and the silent memory path, through to the combined 7k run. All runs were on wick's RTX 4090 at head `45b49c7` (branch `gainbound-wshout`), with a clean diff. The settings are the stab7k ones: 6m tier, e8v10, batch 24, seq 512, lr 0.002, `--clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --diag-every 100`, one GPU job at a time. Corpus runs are not bit-deterministic, so the smoke shas below are the reproducibility gate.

## Verdict

| Run (7k) | peak/b11 ≤ 2.0 | ±4 fuse hits ≈ 0 (70 diag steps) | val ≤ 2.5637 | Result |
|---|---|---|---|---|
| G=1.20, λ=4 | **1.52** | **0** | 2.5929 | val miss +0.029 |
| G=1.35, λ=4 | 2.11 | **1** (one d_v) | 2.5709 | peak and val miss |
| G=1.20, λ=4, w_sh_out Q10 4096 | **1.59** | d_carrier **0**; dhmem bursts to 7,688 at step 6500 (10,718 in total) | **2.5117** | val and peak pass; dhmem not bounded |

For reference, D97 λ=4 at 7k with no bound reached val 2.5573, peak/b11 3.97 and about 392 fuse hits per step. stab7k reached val 2.5437.

**Rung-1 recall:** no export recalls a told pair at 64–4,096 tokens, and that includes the w_sh_out arms. See `../recallprobe/README.md`.

## What changed in `45b49c7`

- **Option 2 gain bound, `--conv-gain-max G`.** After each conv AdamW step, `conv_l1_project_kernel` bounds every channel's transfer taps u = (1+wc₀, wc₁, wc₂, wc₃) to ‖u‖₁ ≤ G on the f32 shadow. It does this by rescaling: when ‖u‖₁ > G, all four taps are multiplied by G/‖u‖₁. This is not the Euclidean projection onto the L1 ball, which would soft-threshold the taps; rescaling shrinks the identity tap and the lag taps by the same fraction. The G=1.20 and G=1.35 results below are results for this rescale. The result is then re-committed to i16 Q10. Because |H(e^{iω})| ≤ ‖u‖₁, this bounds the conv's gain at every frequency. G = 0 means off.
- **D97 +64 epsilon fix (issue #11).** r = isqrt(var+64), and the penalty uses y/256, with the ±4 bound kept.
- **`--w-sh-out-init-q10 N`.** A training-only init for `w_sh_out`. When it is set, `w_sh_out` gets its own commit bound `max_q10_sh_out = 16384`.
- **P1 line** gains ‖u‖₁ mean and max_ch per block.
- **Self-tests** `--conv-bound-selftest` and `--d97-selftest`. memprobe now exits 1 on a failed self-check.

## Gates (`gbgates.sh`, `wick:…/gb-runs/gates.log`)

- **Build and self-tests:** the build passes; `--d97-selftest` and `--conv-bound-selftest` pass with 0 FAIL lines.
- **Smoke tests** (`--gate1 --smoke-test`, synthetic induction corpus) all exit 0 with bit-exact parity. Export sha prefixes:

  | Smoke | sha prefix |
  |---|---|
  | plain | `8a470c28c5e1a58b` |
  | nts | `2606804a8d53beb5` |
  | nts4 | `7af7483debf87346` |
  | g1000 | `8a470c28c5e1a58b` |
  | g105 | `6eee194e1f049a22` |
  | g105l4 | `73b98f88f9198ef2` |
  | wsh8192 | `e6599509a8c3fc11` |

  **g1000 = plain byte for byte**: a bound that never binds changes nothing.
- **Planted defect A** (the D97 kernel from origin/main, with no +64): the D97 self-test fails on row 6, r = 21.55 for a target of 20. The gain self-test also fails, because the old kernel file has no `conv_l1_project_kernel`.
- **Planted defects B+C** (±4 clamp removed, and the rescale drops the −1 on tap 0):
  - the D97 self-test fails on row 7, with 238 gradients above 4;
  - the gain self-test fails on 4 channels (DC gain 1.15, alternating taps, lag-0 +1.0, and u₀ = 0.6 with alternating lags).
- **Restored:** the diff is back to 0 lines at `45b49c7`, and the rebuilt self-tests pass.

## Track 1: gain bound at 2k (`gbrun.sh`)

| Arm | val @2k | peak/b11 @2k | fuse hits |
|---|---|---|---|
| G=1.05, λ=4 | 2.9861 | 1.30 | 0 |
| G=1.20, λ=4 | 2.9718 | 1.12 | 0 |

G=1.20 was taken to 7k on Studio's decision. The 0.0009 miss against the 2k screen was treated as noise.

## Track 1 at 7k

**G=1.20** (`gb7k.sh`, `logs/g120l4-7k.log`)

| Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 |
|---|---|---|---|---|---|---|---|
| val | 3.2883 | 2.9677 | 2.8181 | 2.7383 | 2.6768 | 2.6402 | 2.5929 |
| peak/b11 | 1.00 | 1.12 | 1.20 | 1.29 | 1.33 | 1.44 | 1.52 |

- The bound binds almost everywhere: at 7k, ‖u‖₁ has a mean of about 1.196 against a max_ch of 1.201 in every block.
- cos(x_norm, conv) in b1–b11 is −0.08 to −0.11; p2diag had about −0.5.
- Export: GPU==CPU and disk-reload parity are both `0x0f31944795277383`, with overflow_groups=0. sha256 is `cdfe1738…808fd56f`.

**G=1.35** (`gb135.sh`, `logs/g135l4-7k.log`). Studio's rule for a G=1.20 result that is well under 2.0×, at about 0 fuses, with a slight val miss, was to try G=1.35.

| Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 |
|---|---|---|---|---|---|---|---|
| val | 3.2899 | 2.9661 | 2.8117 | 2.7233 | 2.6603 | 2.6141 | 2.5709 |
| peak/b11 | 1.02 | 1.27 | 1.48 | 1.69 | 1.79 | 1.96 | 2.11 |

- At 7k, ‖u‖₁ means are 1.12 (b4) to 1.32 (b11), and max_ch is 1.352. The bound now binds only some channels.
- Export: parity `0x4af1c1eb462aed1e` (both), with overflow_groups=0. sha256 is `3ef95d1a…1c560cd92f`.

**Reading.** G trades val against peak. Going from 1.20 to 1.35 gained 0.022 of val and cost 0.59 of peak/b11. Drawing a straight line through the two points:
- peak ≤ 2.0 needs G below about 1.32;
- val ≤ 2.5637 needs G of about 1.40.

The two windows do not overlap, so G=1.27 was not run.

## Track 2: w_sh_out init A/B at 2k (p2diag settings, no penalty)

| Arm | val @2k | mix RMS per block | peak/b11 | fuse hits, total over 20 diag steps |
|---|---|---|---|---|
| init 16 (`../p2diag/p2diag2000.log`) | 2.9639 | about 0.9 | 1.59 | d_carrier 32 |
| Q10 1024 | 2.9170 | 5.5–17.8 | 1.64 | d_v 1 |
| Q10 4096 | 2.8876 | 16.7–36.2 | 1.53 | dhmem 303 (steps 1100:131, 1300:6, 1500:62, 1600:2, 1700:5, 1800:49, 1900:30, 2000:18), d_v 6 |
| Q10 8192 | 2.8825 | 32–53 | 1.37 | dhmem 1288, d_v 18 |

Q10 4096 was chosen. It captures 94% of 8192's val gain with dhmem fuses that came in bursts rather than a climb.

## Combined 7k: G=1.20 + λ=4 + w_sh_out Q10 4096 (`gbcombo.sh`, `logs/combo-7k.log`)

Studio's decision on 14 Dec was to skip G=1.27 and combine the two tracks.

**Bars:**
- peak/b11 ≤ 2.0;
- d_carrier fuses ≈ 0, and dhmem bounded. Fallback: if dhmem goes past hundreds per step and is still climbing by step 2k–3k, step down to Q10 2048 or 1024;
- val ≤ 2.5637;
- mix RMS ≥ 10 in every block;
- the rung-1 recall probe on the 7k export.

The run started at 13:00:41 UTC and exited 0 at 14:54:58.

| Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 |
|---|---|---|---|---|---|---|---|
| val | 3.2414 | 2.8967 | 2.7350 | 2.6501 | 2.5861 | 2.5471 | **2.5117** |
| G=1.20 alone | 3.2883 | 2.9677 | 2.8181 | 2.7383 | 2.6768 | 2.6402 | 2.5929 |
| peak/b11 | 1.04 | 1.20 | 1.30 | 1.36 | 1.43 | 1.52 | **1.59** |

| Bar | Result | |
|---|---|---|
| peak/b11 ≤ 2.0 | 1.59 | pass |
| d_carrier ±4 fuses ≈ 0 | 0 over all 70 diag steps; d_qk is also 0 | pass |
| dhmem bounded, not runaway | Bursts that grow, then recover. See the list below. | **not met** |
| val ≤ 2.5637 | 2.5117, below stab7k's 2.5437 | pass |
| mix RMS ≥ 10 in every block | 21.4 (b3) to 53.1 (b11) at 7k | pass |
| rung-1 recall on the 7k export | 0% exact recall at L=8, 64 and 512. At L=4096 one hit, matched by the v-never-shown run. P(shown<alt) at L≥64 is 0.45–0.55 (chance). See `../recallprobe/` | **fail** |

**dhmem.** The fuse hits per diag step, as `step:dhmem/d_v`, for every nonzero step:

`2500:0/1 2600:6/0 2900:4/0 3100:0/1 3200:1/4 3300:8/0 3400:0/1 3600:0/1 3700:7/0 3800:24/1 3900:4/0 4000:0/1 4100:0/1 4200:77/6 4300:15/0 4500:4/0 4600:184/1 4700:5/10 4800:2/1 4900:75/3 5000:611/3 5300:13/8 5400:47/2 5600:10/4 5700:5/2 5800:337/5 5900:9/0 6000:91/4 6100:8/3 6200:197/2 6400:913/4 6500:7688/66 6600:61/13 6700:139/1 6800:22/2 6900:56/2 7000:95/3`

- The total is dhmem 10,718 and d_v 156.
- The fallback rule watched steps 2k–3k, where dhmem stayed in single digits. The bursts came later and grew from tens (4200) to 611 (5000), 913 (6400) and 7,688 (6500). They then fell back to 22–139.
- At step 6500 the hits were spread over b5 (2,907), b2 (1,829), b7 (1,487), b6 (796), b1 (291) and b0 (221).
- The step-6500 train NLL of 2.72 is within ordinary batch noise. Per-batch train NLL over steps 5000–6900 has an SD of 0.224 here, against 0.221 for G=1.20 alone, so there was no loss spike.
- Gradient-norm means run about 0.5 above the G=1.20 run from step 5000 on: 9.09 against 8.51 at 6500.
- During the run, the monitor sampled only the latest diag line every 2 minutes, so it missed the 6500 burst. These numbers come from the full log.

**Conv.** At 7k the bound binds less than in the G=1.20-only run: ‖u‖₁ means are 1.118–1.200 against about 1.196 everywhere. cos(x_norm, conv) is −0.04 to −0.20 in b1–b11 and −0.285 in b0. The read takes part of the context load off the conv.

**Export.** `wick:…/gb-runs/combo-7k.uor-lut`: 104,411,136 bytes, sha256 `f9947e9d…8141daa5`. GPU==CPU and disk-reload parity are both `0x5e78e87a0e8fdf57`, with overflow_groups=0.


## Files

| File | What |
|---|---|
| `gbgates.sh` | Build, self-tests, smoke runs, planted defects A and B+C, restore |
| `gbrun.sh` | The 2k queue: G sweep and w_sh_out A/B |
| `gb7k.sh`, `gb135.sh`, `gbcombo.sh` | The three 7k runs |
| `gbsummary.sh RUN.log STEPS…` | val, peak/b11 over blocks only, fuse totals, ‖u‖₁ / wc stats, P2 conv/mix/cos and below256 per step |
| `logs/` | Every training log |

The `.uor-lut` exports stay on wick in `/mnt/nvme2tb/claude/uor-native/runs/gb-runs/` and are not committed.

The D97 README trend table now counts blocks only. `into_embed` had been counted as a block; that was fixed in `e7749c2`.
