# wick P0 / v19 diagnostics: status (13 Dec 2026)

Branch `wick-p0-diag`. Main is not touched.

## Code on this branch vs `main`

| Path | What it is |
|---|---|
| `uor-r4-native/crates/uor-r4-cuda-train/{src/gate1.rs,src/main.rs,cuda/uor_r4_gate1.cu}` | v19 trainer plus P0 options and read-only diagnostics. Applied as one patch to main's v19 files, which were byte-identical to the v19 base. |
| `uor-r4-native/crates/uor-r4-cuda-train/{cuda/uor_r4_gate1.cu,src/gate1.rs,src/main.rs,build.rs}` (bake-off) | `--weight-code ternary\|e8\|hopf`. Adds three new kernels and leaves the ternary kernels unchanged: a forward and a backward for the routed experts that read a dequantized f32 copy of the code, and an AdamW commit that runs the same update and then quantizes each 64-weight group with Studio's `weight_codes_ste.cuh`. Code arms skip the ternary export and parity, and print `[BAKEOFF]` lines. |
| `uor-r4-native/run_p0.sh`, `launch*.sh`, `run_ablate.sh`, `run_pair7k.sh` | The scripts that ran on wick. |
| `uor-r4-native/run_bakeoff.sh` | The 3-arm bake-off script. |
| `experiments/wick-logs/turnstat/turnstat.rs` | A read-only scan of the corpus mask and tokens. |

The P0 options all default to off. With them off, the smoke test is byte-identical to v19: its `.uor-lut` sha256 is `c4390e50…f04d2`. The options:

- **`--turn-aligned`**: batches that start at turn boundaries.
- **`--clip-norm`**: one global gradient-norm clip.
- **`--warmup-frac`**: the warmup length as a fraction of the run.
- **`--router-ema`**: the router bias moves every step from an EMA of expert load. The decay is 0.9 and each step moves the bias by ±0.2, with a ±15% dead band.
- **`--stop-at-step N`**: stop early but keep the full LR schedule.
- **`--diag-every N`**: print per-tensor gradient shares, the carrier-gradient size (with a count at the ±4 clamp, `>3.999`) and router score and bias stats. Read-only.

Build these on wick with nvcc. The branch has not been built on top of Studio's `dabab73`; it was built and run on wick against the v19 base. The only core difference is the `model.rs:587` `wrapping_mul`, which is the same value in release.

## Trained checkpoints

All of these are on wick under `/mnt/nvme2tb/claude/uor-native`; none are on GitHub.

| Checkpoint | Format | What it is |
|---|---|---|
| `runs/gate2d-v18.1/.../uor-hopf-1.5m-gate2d.uor-lut` | UORL **v7**, 1.5m tier | Gate 2D, v18.1. Val NLL 2.7808 at 16k steps. Parity BIT-EXACT. |
| `gate2e-out/uor-hopf-6m-gate2e.uor-lut` | UORL v8, 6m tier | Gate 2E, v19. Best val NLL 2.7862 at step 4000, then collapsed. |
| `pair7k-out/v19_control.uor-lut` | UORL v8, 6m | Paired-run control. Best val NLL 2.7897 at step 4000, then collapsed. |
| `p0-out/uor-hopf-6m-p0.uor-lut` | UORL v8, 6m | P0 16k run. **FAIL**: best val 4.3306, worse than bigram. |
| `diag-out/uor-hopf-6m-diag.uor-lut` | UORL v8, 6m | The 4,000-step measure-only diagnostic run. |

`crates/uor-r4-core/src/v9.rs` on main is **untrained**: no v9 model has been trained on wick. There was no GPU time on v9 or v20.

## Runs and results (logs in this folder)

| Run | Log | Result |
|---|---|---|
| Gate 2E v19, B24 L512, 20k schedule | `gate-runs/gate2e.log` | Best val 2.7862 at step 4000, 3.0690 at 5000, 3.2010 at 6000. Collapse. |
| Gate 2D v18.1 | `gate-runs/gate2d.log` | Val 2.7808 at 16k. Rung 1 PASS. |
| P0, all options, 16k | `p0-16k/p0.log` | **FAIL**: best val 4.33 at step 2000. Grad norm grew about 1000×; one router block collapsed. |
| P0 equivalence smokes | `p0-equiv/*.log`, `smoke_3999.log` | Options off: byte-identical to v19. |
| v19 measure-only, 4000 steps | `diag-4000/diag.log` | Grad norm 5–8. The AdamW ±2 clamp never fired. `down` and `up` hold 70–95% of norm². The carrier gradient reaches 4.0 at the embedding input. |
| P0 ablation: 6 arms, 1000 steps, B24 L256 | `ablation/*.log` | The cause is turn-aligned batching: grad norm 117 (max 430), val 4.127 against base 3.709. EMA router: 3.704, healthy. Clip 1.0: 3.898. |
| Turn-alignment check (CPU) | `turnstat/turnstat_summary.txt` | Turn-aligned rows have 16% fewer active targets (141 against 168): about 1.09× more noise, so masking is not the cause. All rows start with "User:" (tokens 55, 2728, 28). |
| Paired v19 vs `--router-ema`, B24 L512, to step 7000, clip off | `pair7k/` | v19 control: **collapsed** (C1 and C2 both fired). The EMA arm started on its own at 17:04 UTC. The EMA arm ran 17:04 to 18:30 UTC and **also collapsed**. Val 2.7881 (best) at step 4000, 3.0979 at 5000, 3.1403 at 6000 and 3.1110 at 7000; the v19 control was 2.9799 at 7000. Active experts fell to 108.6 at step 5200. The collapse starts at step 4300 (block 1, 35.7%) against 4400 for v19. With EMA, block 0's content range already passes 1024 before the collapse (1165 at step 3500), on fewer than 4% of tokens. In the collapsed block 1, 97–99% of tokens pass 1024 from step 4600. The carrier clamp count again rises first: at the embedding input, 46 at step 3500, 609 at 4000 and 2,556 at 4400. The grad norm peaks at 600 at step 5200. |

### v19 control in the paired run: order of events

1. **Carrier clamp hits first.** At the embedding input, `|g|>3.999` counts 5 at step 3600, 216 at 3900 and 705 at 4000. The grad norm is still 6–9.
2. **Grad norm climbs.** 13 at step 4200, then 57 at 4400.
3. **Router collapses.** At step 4400 block 2 sends 38.9% of tokens to one expert. By step 5000, five blocks are above 40%. The grad norm peaks at 412 at step 5400.
4. **Router saturation comes last.** The content range first passes 1024 only in block 7, from step 6100; by step 7000 that's 98% of its tokens. The first bias at +512 appears at step 6000. Saturation follows the collapse; it doesn't cause it.

## Studio WO-04 contract test against `v19_control.uor-lut` (13 Dec, Studio `dabab73`): FAIL

Inputs and outputs are in `contract/`. `contract-ref/` is the reference tool. It runs the trainer's own CPU `forward_step_exact` with the exact procedure of `runUorlContractSuite`: prompt tokens in the User phase, then pure greedy in the Assistant phase, with the store off.

The val slice is 4,284 held-out tokens. It is not committed because it is corpus data; `contract-ref` regenerates it from the last 8,192 tokens of `train.tokens.u16`.

- **Tokenizer: PASS.** Studio's BPE matches all 4,284 trainer ids, and the round trip is exact.
- **Parity checksum: FAIL.** Studio computes `0x6d8d99e558598fa7`; the header and the trainer's GPU==CPU==disk parity both give `0xa1a7e4159a9e058b`.
- **Greedy: FAIL in 5 of 5 cases.** In every case the first generated token matches; that step still runs in the User phase. In the 4 chat-template cases every later token diverges. In the raw-prompt case the second token, the first in the Assistant phase, also matches, and the divergence starts at the third. Studio then repeats id 223 (a space), and id 15 in the raw-prompt case. Ids for both sides are in `contract-report.txt`.

## Contract re-run on Studio `86d9219` (v7/v8 parity fixes): PASS

Same inputs. `rerun-86d9219/` has the log and report.

- **`v19_control` (v8):** 5 of 5 suite tests pass. The checksum matches `0xa1a7e4159a9e058b`, all 5 greedy prompts match character for character, and the tokenizer matches 4,284 of 4,284 tokens.
- **EMA arm best checkpoint (v8)** and **v18.1 (v7, 1.5m tier):** `contract-ref` built a reference greedy log for each, and the suite passes on both (`ema-report.txt`, `v18.1-report.txt`).

## Rule 4 weight-code bake-off (running on wick)

The arms are v19 ternary, E8 two-level share-half (2.75 bpw) and Hopf 2I one-level (3.00 bpw), each for 1,000 steps with the same settings as the paired run. Only the routed-expert up/down weights change code; they are about 97% of all weights. Every other matrix stays ternary in all arms.

- **Pre-registered rule:** lowest val NLL at step 1000 wins if it leads the next arm by at least 0.02. Otherwise it is a tie.
- **Build check:** the ternary arm must reproduce the paired run's v19 val at step 1000 (3.3864).
- **20-step check:** both code arms ran, at 18k–19k tok/s against about 28k for ternary. On the same weights, the reconstruction error (rel. squared) was 0.120 for E8, 0.102 for Hopf and 0.249 for the v19 ternary rule.

## Not yet done

- The bake-off results.

## Carrier-gradient fix: gradient check and 1,000-step A/B (13 Dec, R4 main b8d8ea0 = deb3435 code)

Logs: `carrier-ab/`. Run on wick from a fresh clone of main.

- **v19 smoke hash with no new flag:** `c4390e50…f04d2`, the same as before. The bake-off and carrier-fix merges leave v19 byte-identical.
- **Gradient check (`gradcheck.log`): one entry outside tolerance.** Saturated block-0 k in the exact+norm arm: slope 0.131 against 0.125 wanted, correlation 0.89 against 0.90 required. Every other exact+norm entry passed. Saturated input carrier: v19 1.739 (corr 0.86), exact+norm 1.021 (corr 1.00). Saturated b0 `w_conv`: v19 6.22, exact+norm 0.95. Studio and Casey judged the k entry to be finite-difference noise: k is stepped by 32 across the `sign(k)`/`|k|` corner and the ±256 clamp. On that call, arms B and C ran.
- **v19 control checkpoint (step 4,000 best-val), 20 steps (`sat_ckpt.log`):**
  - Forward clamps barely saturate: conv 0.2–0.8% per block, mix about 0.
  - The per-channel conv gain `1+sum(wc)` already reaches 1.8–2.1 at its maximum.
  - The true mid-norm scale averages up to 1.19 (range 0.96–1.50), against about 1 in the v19 backward.

| Arm | Flags | Val NLL 250 / 500 / 750 / 1000 | Carrier-gradient RMS b11 → b0 at step 1000 | ±4 hits (all steps) | Fuse hits |
|---|---|---|---|---|---|
| A | none (v19) | 4.5952 / 3.8449 / 3.5470 / 3.3833 | 0.0410 → 0.0532 (1.30×, ~1.024 per block) | embedding: 2 elements at step 1000 | — |
| B | `--carrier-exact-bwd` | 4.5836 / 3.8102 / 3.4937 / **3.3333** | 0.0414 → 0.0657 (1.59×, ~1.043 per block) | 0 | 0 at every step |
| C | `--carrier-exact-bwd --norm-true-scale` | 4.5888 / 3.8137 / 3.5047 / 3.3421 | 0.0415 → 0.0392 (0.94×, ~0.995 per block) | 0 | 0 at every step |

- **Arm A reproduces** the paired run's v19 (3.3864 at step 1000) within the float-atomic spread.
- **B, as predicted, raises the per-block gain** (1.043 against A's 1.024). C brings it below 1.
- **Both fix arms beat A on validation at step 1000:** B by 0.050 and C by 0.041. Top-block `max|w_conv|` at step 1000 was A 0.333, B 0.264 and C 0.236.
- **Speed:** all three arms ran at 18k–28k tok/s.
- **Next:** a 7,000-step run with C's flags and `--weight-code e8` (`runs/stab7k` on wick).

## stab7k: carrier fix + E8, 7,000 steps (13 Dec)

Logs and full tables: `stab7k/README.md`. Flags: `--carrier-exact-bwd --norm-true-scale --weight-code e8`, from the same data and seed as `pair7k/`.

- **Gate (b) passes.** Val NLL falls at every eval: 3.2955 / 2.9643 / 2.8070 / 2.7128 / 2.6406 / 2.5909 / **2.5437** at steps 1000–7000. That ends 0.246 below v19's best (2.7897 at step 4000).
- **Gate (a) fails as written.** There was no collapse: experts stayed healthy (H4_alive ≥ 119.8, route entropy ≥ 0.955) and grad norm rose smoothly from 5.4 to 13.2, against v19's 222.7. But the carrier gradient still amplifies, and the amplification keeps growing:
  - **End-to-end per-block gain:** 1.002 at step 1000, 1.040 at step 7000.
  - **Hump from block 11 to block 5:** 1.09× at step 1000, 5.47× at step 7000.
  - **Backward ±4 fuse hits:** 0 per step before step 1300, 660–1,746 per step over steps 6500–7000.
  
  The mechanism is slower and higher in the stack than in v19, not removed.
- Nothing was patched. The all-E8 check stays held.
- **Diagnosis (logs only, `stab7k/DIAGNOSIS.md`):** the mid-norm in blocks 6–11 has input RMS below 256 (about 197 at b11), so it re-amplifies by up to 1.30 per block. That accounts for 2.43× of the 5.47× hump. The mixer output `x_norm + conv_out + mix_out` partly cancels `x_norm` in the upper blocks. The other 2.13× (1.13 per block) is in unlogged paths (conv/mixer Jacobians, expert residual). Next: per-block conv/mix/expert RMS and cosine diagnostics, then a training-only penalty or targeted decay; no format change.

