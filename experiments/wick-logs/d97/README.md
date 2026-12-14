# D97 one-sided mid-norm penalty (13 Dec 2026)

This is a training-only fix for the late-block cancellation P2 found: in blocks 8–11 `conv_out` cancels `x_norm`, so the mid-norm input RMS falls below 256.

## What it does

`--mid-norm-penalty λ` (with `--norm-true-scale`) adds, for each block:

P = λ · mean_rows max(0, 1 − r/256)²

where r is the centred RMS of the mid-norm input that the forward already records.

- **Gradient:** −2λ(1 − r/256)·y/d along the row's own unit-RMS direction y (radial). It is added to `d_dcarrier` right after the mid-norm `rmsnorm_bwd_inscale` and keeps the ±4 clamp.
- **One-sided:** rows at or above 256 are untouched.
- **Scope:** training only, with no change to the forward pass or the served format. At λ=0 (or without the flag) training is unchanged.
- **Code:** `d97_midnorm_penalty_bwd_kernel` in `uor_r4_gate1.cu`, the launch and the `[D97 step=…]` diagnostic line in `gate1.rs`, and the `--d97-selftest` flag.

## Gates (wick RTX 4090, `gates.log`, `selftest*.log`, `d97gates.sh`)

| Gate | Result |
|---|---|
| Build at `9796450` | exit 0 |
| `--d97-selftest`: kernel against a central finite difference, 6 rows (RMS 120–300, one with DC 90), λ=4 | PASS: rel. error 5.0e-4 to 2.2e-3 on the five rows below 256; the row at 300 is bit-identical (`changed=0`) |
| Smoke without the flag against main | `8a470c28c5e1a58b` = main |
| Smoke `--norm-true-scale` vs `--norm-true-scale --mid-norm-penalty 0` | both `2606804a8d53beb5` (λ=0 is a no-op) |
| Smoke `--mid-norm-penalty 16` | `2c243b02e9342664` (differs, so the penalty acts) |
| Planted defect: penalty sign flipped in the kernel | self-test FAIL on all 5 rows below 256 (rel. error ≈2.0, dot < 0); the row at 300 still passes |
| Restored (diff 0 lines), rebuilt, self-test | PASS |

## λ sweep: 2,000 steps each (`l1.log`, `l4.log`, `l16.log`, `d97sweep.sh`)

Same settings as p2diag (6m tier, batch 24, seq 512, lr 0.002 on the 20k schedule, `--carrier-exact-bwd --norm-true-scale --weight-code e8v10`, diagnostics every 100 steps), plus the penalty.

**Mid-norm input RMS and cos(x_norm, conv_out), step 2000, blocks 6–11** (P2 line; 256 is the target):

| Arm | b11 | b10 | b9 | b8 | b7 | b6 | val NLL @2000 |
|---|---|---|---|---|---|---|---|
| p2diag (no penalty) | 244.5 / −0.30 | 239.1 / −0.39 | 240.3 / −0.39 | 250.3 / −0.23 | 267.5 / +0.26 | 283.0 / +0.56 | 2.9639 |
| λ=1 | 259.3 / −0.06 | 259.2 / −0.04 | 259.7 / −0.01 | 259.7 / +0.00 | 261.0 / +0.05 | 267.4 / +0.24 | 2.9675 |
| **λ=4** | 263.5 / +0.03 | 263.3 / +0.06 | 262.8 / +0.07 | 261.9 / +0.07 | 262.2 / +0.09 | 266.3 / +0.21 | **2.9609** |
| λ=16 | 266.9 / +0.10 | 266.1 / +0.12 | 265.1 / +0.13 | 263.9 / +0.12 | 263.6 / +0.12 | 265.4 / +0.18 | 2.9663 |

**Rows below 256 at step 2000** (`[D97]` line), b11/b10/b9/b8/b7:

| Arm | Rows below 256 |
|---|---|
| λ=1 | 35 / 35 / 33 / 28 / 17 % |
| λ=4 | 12 / 13 / 13 / 11 / 6.5 % |
| λ=16 | 3.9 / 4.7 / 4.5 / 3.6 / 2.0 % |

**Carrier-gradient RMS, peak / b11, at step 2000:**

| Arm | Ratio |
|---|---|
| p2diag | 1.59 (7.70e-2 at b6 / 4.84e-2) |
| λ=1 | 1.46 |
| λ=4 | 1.45 |
| λ=16 | 1.43 |

±4 fuse hits at step 2000: 0 in blocks 5–11 in every arm, and 0–5 in b3–b4.

**Reading:**
- Every λ removes the cancellation in b8–b11. The mid-norm input RMS goes from 239–250 to 259–267, and cos(x, conv) from about −0.3/−0.4 to about 0.
- Every λ also moves the amplification in b6 (cos +0.56 → about +0.2).
- The penalty's own loss term is tiny (λ·Σhinge² ≤ 6e-4), yet the effect is large. The radial gradient is coherent across a row, and the `w_conv` gains respond to it.
- The val-NLL differences (−0.003 to +0.004 against p2diag) are within what one non-deterministic run can move. None of the arms is worse by a margin that matters.

**Choice: λ=4.** It is the only arm with val NLL below p2diag's 2.9639. Its b6–b11 input RMS (262–266) is close to 256, and its conv is nearly orthogonal to x_norm (cos +0.03 to +0.09). λ=16 already overshoots: every block in b7–b11 has cos ≥ +0.10, so conv is turning back into an amplifier there.

## 7,000-step run at λ=4 (`l4-7k.log`, `d97run7k.sh`)

The pass bar, set by Studio:
- peak/b11 carrier-grad RMS ratio ≤ 2.0× (stab7k: 5.47×);
- ±4 fuse hits near 0;
- val NLL ≤ 2.5637 at step 7000 (stab7k 2.5437 + 0.02).

**Result: FAIL on two of the three bars.** The run finished cleanly at step 7000:
- exit code 0;
- export `l4-7k.uor-lut`, 104,411,136 bytes;
- GPU==CPU parity `0x9310f233156509a4`, which the disk reload reproduces;
- overflow_groups=0;
- trainer commit `9796450`.

The checkpoint stays on wick (`/mnt/nvme2tb/claude/uor-native/runs/d97-runs/l4-7k.uor-lut`) and is not committed. No code was changed after the run, and no further arm was launched.

| Bar | Target | stab7k | D97 λ=4 | Verdict |
|---|---|---|---|---|
| peak/b11 carrier-grad RMS ratio, step 7000 | ≤ 2.0× | 5.47× | **3.97×** (peak b4 0.2135 / b11 0.05375) | **FAIL** |
| ±4 fuse hits, d_carrier, all blocks, per step | near 0 | 851 at 7000, 1,746 at 6500 | **392** at 7000, **1,394** at 6500 | **FAIL** |
| val NLL, step 7000 | ≤ 2.5637 | 2.5437 | **2.5573** | PASS (0.0136 worse than stab7k) |

The peak/b11 ratio over the run, every 1,000 steps, peak taken over blocks b0–b11 only:

| step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 |
|---|---|---|---|---|---|---|---|
| stab7k | 1.09 | 1.57 | 2.25 | 3.05 | 3.71 | 4.63 | 5.47 |
| D97 λ=4 | 1.10 | 1.45 | 1.92 | 2.42 | 2.89 | 3.46 | 3.97 |

Corrected 14 Dec (gainbound PR). The first version of this table took the peak over every field of the diag line, including `into_embed` (the gradient into the embedding, which is not a block). That inflated steps 1000–3000: stab7k read 1.70 / 1.88 and λ=4 read 1.70 / 1.87 / 2.07. From step 3000 (stab7k) and 4000 (λ=4) onward a block is the peak, so those values and the 7k verdict are unchanged.

d_carrier fuse hits per logged step:

| step | 3000 | 4000 | 5000 | 6000 | 6500 | 7000 |
|---|---|---|---|---|---|---|
| stab7k | 33 | 61 | 175 | 545 | 1,746 | 851 |
| D97 λ=4 | 30 | 30 | 105 | 158 | 1,394 | 392 |

At step 7000 the hits are in b3–b7 (205/119/64/3/1). Blocks b8–b11 have 0.

**What D97 did and did not do (step 7000):**
- **Cancellation, b5–b11: fixed and held.** cos(x_norm, conv) is −0.017 to +0.040, against −0.23 to −0.39 in p2diag at step 2000. Mid-norm input RMS is above 256: the norm Jacobian 256/rms has a mean of 0.955–0.985. Rows below 256 are 11–15% in b6–b11.
- **The carrier gradient still grows by about 1.2× per block, from b11 (0.054) to b4 (0.214).** The forward conv carrier gain 1+Σwc is above 1 in every block: mean 1.04–1.21, per-channel max 1.76–2.57. The penalty does not act on that gain. It only pushes rows whose mid-norm input is below 256.
- **Amplification in b1–b4: outside the penalty's reach.** cos(x_norm, conv) is +0.30/+0.51/+0.63/+0.55, and sum²/x² is 1.26–1.52. The mid-norm input there is 290–315 (Jacobian 0.81–0.89), above 256, so the one-sided hinge is zero in exactly the blocks where the gradient peaks and the fuses fire.
- **b2 memory-path backward saturation: present in both runs, lower here.** At step 7000, b2 has 398 dhmem ±4 hits and 3 d_v hits; summed over all logged steps there are 1,791 dhmem hits. stab7k had 276 at step 7000 and 4,227 summed. This was not part of the pass bar.

**Not run; for Studio and Casey to decide.** These are hypotheses only:
1. A two-sided version of the same penalty, λ·(1 − r/256)² with no hinge. It would also pull the b1–b4 overshoot (r ≈ 300) back toward 256. It is the smallest change that reaches the blocks where the gradient now peaks.
2. A bound on the per-channel conv carrier gain 1+Σwc, which is the remaining per-block amplifier.

The P2 diagnostics show that neither the λ sweep nor this run changed the memory path: mix_out RMS is 0.8 in most blocks. That question stays with the separate `memprobe` result.
