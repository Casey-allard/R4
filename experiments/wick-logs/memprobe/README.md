# Memory-path probe of p2diag2000 (13 Dec 2026)

This is a read-only CPU check of why `mix_out` (the delta-rule associative-memory read) has RMS of about 0.9 in every block. It ran on wick's CPU, with nothing on the GPU and nothing written. It is kept separate from the D97 fix arm.

## How it works

`memprobe` (in this folder) runs the exact integer forward (`UorlV10Model::forward_step`) of `p2diag2000.uor-lut`, sha256 `126486b4…`.

- **Isolating each block:** for block b it uses a copy of the model cut after b. After every token, the per-step buffers then hold block b's values.
- **What it recomputes:** k_sh and q_sh (the spherical-harmonic part plus the int4 projection, clamped to ±256) and mix_out, using the forward's own formulas.
- **Input:** 256 real corpus tokens from `clean_direct/train.tokens.u16`, at offsets 0 and 1,000,000. Phase is User, with no Clifford store.

**Exact self-checks, all 24 block-runs:**
- Rebuilding each step's memory update (`hmem`) and read (`acc`) from the recomputed k_sh, q_sh and v_proj matches what the forward wrote: `hmem_rebuild_mismatch=0`, `acc_rebuild_mismatch=0`.
- Each cut copy ends with the same memory as the uncut model: `cut_hmem==full_hmem=true`.

## Per block (offset 0; offset 1,000,000 is within a few percent)

The chain is:

`write = (k_sh·v)>>6` → `hmem = clamp(((hmem·decay)>>8)·(256−|k|)>>8 + write, ±16384)` → `acc += (q_sh·hmem)>>12` → `mix_out = clamp((acc·w_sh_out)>>10, ±512)`

| Block | k_sh rms (of ±256) | q_sh rms | v_proj rms (of ±2048) | write rms | hmem rms (of ±16384) | acc rms / max | w_sh_out gain rms / max | mix_out rms / max |
|---|---|---|---|---|---|---|---|---|
| b0 | 18.1 | 22.1 | 23.6 | 7.8 | 28.1 | 4.08 / 87 | 0.037 / 0.243 | 0.85 / 21 |
| b1 | 17.6 | 17.7 | 23.0 | 6.3 | 20.8 | 3.97 / 10 | 0.033 / 0.099 | 0.83 / 1 |
| b3 | 16.9 | 16.8 | 21.9 | 5.8 | 20.1 | 3.86 / 8 | 0.028 / 0.097 | 0.86 / 1 |
| b5 | 16.1 | 16.5 | 20.4 | 5.2 | 19.8 | 3.89 / 8 | 0.023 / 0.067 | 0.89 / 1 |
| b7 | 15.7 | 15.7 | 19.6 | 4.9 | 19.6 | 3.81 / 8 | 0.021 / 0.071 | 0.92 / 1 |
| b9 | 15.5 | 16.0 | 20.0 | 4.9 | 20.4 | 3.97 / 8 | 0.022 / 0.075 | 0.91 / 1 |
| b11 | 16.1 | 16.0 | 20.7 | 5.3 | 20.1 | 3.89 / 8 | 0.025 / 0.104 | 0.87 / 1 |

Every block is in `memprobe-off0.log` and `memprobe-off1000000.log`.

In k_sh and q_sh, the spherical-harmonic part (RMS about 12) and the int4 projection (about 10) contribute about equally.

## Reading

1. **mix_out is below the integer floor, not just small.** In blocks 1–11, |mix_out| never exceeds 1. acc·w_sh_out is at most about 8 × 0.1 = 0.8 < 1, so `>>10` floors it to 0 or −1. The read carries roughly a sign bit, not a value. The RMS of about 0.9 measures that floor, not memory content.
2. **Every factor sits far below its integer range.**
   - v_proj uses about 1% of its range (20 of 2048).
   - k_sh and q_sh use about 6% (16 of 256).
   - hmem uses about 0.12% (20 of 16384).
   - w_sh_out moved from its init gain of 0.0156 (Q10 16) to 0.020–0.037 in 2,000 steps.
3. **This fits a cold-start saddle in a product of four factors.**
   - The forward contribution has been zero, or ±1, since step 0. At init, w_sh_out is 16/1024, so mix_out floors to 0 or −1 for any |acc| < 64.
   - So the loss barely sees the memory. What gradient there is comes through the float backward, where each factor's gradient is proportional to the product of the others: w_sh_out's to acc (about 4), q/k/v's to w_sh_out (about 0.025).
   - Adam moves the w_sh_out shadow by at most `lr_block` ≈ 7×10⁻⁴ gain per step. A consistent gradient sign would allow up to about 1.4 gain over 2,000 steps; it moved about 0.01. The gradient direction has not been consistent.
   - That is evidence for a saddle, not proof. Whether larger factors would hold a useful signal is not measured here.

## Suggested next step (not run; format unchanged)

A separate 2,000-step A/B on the p2diag settings, with no penalty, adding one training-only init flag:

| Arm | w_sh_out init (Q10) | Gain | Expected mix_out RMS |
|---|---|---|---|
| A | 1024 | 1.0 | about 4 |
| B | 8192 | 8.0 | about 30, near the conv's scale |

The init is the more direct lever: it puts the read above the floor from step 0, so the forward pass, and so the loss, sees the memory. An LR multiplier on w_sh_out alone would mostly scale a random walk, because its gradient sign has not been consistent.

**Gate:**
- mix_out RMS (P2 line) ≥ 10 at step 2000 while |cos(x_norm, mix_out)| stays ≤ 0.5;
- val NLL ≤ 2.9639 + 0.02;
- then the rung-1 synthetic recall check on the exported file, against its no-memory control (L-010).
