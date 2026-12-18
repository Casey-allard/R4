# Stage 2B: `hopf-retained-fibre-test` (#2825) & `hopf2i` vs `e8v10` Bake-Off Report

- **Branch / Binary:** `stage2b-hopf2i` at `8b1c193` (rebased onto B3 `main` `b7f4c7c`, trainer SHA-256 `b3f777341fbbc798`)
- **Dataset / Schedule:** `clean_direct` (`6 x 2048`, `mode 10`, `--steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --lr 0.0020`, `24.58M` tokens per arm)

---

## Pre-Flight Lean R&D Verification

- **`e8v10` zero-regression:** 0-step V11-F resume parity `0xbee16f5a6dd04a4d` (`val_nll=2.3175`); step-1 `--grad-compare` on `clean_direct` `132` B3 lines (`0` exact mismatches) and `243` B2 lines (`0` mismatches).
- **`hopf2i` `--grad-compare` (`6m`, `L1 full`):** `132` B3 lines (`0` exact mismatches).
- **Contract (`WO-04`):** `12/12` pass (`0` skipped) on the `e8v10` control export (`parity=0xb49be340640ac98b`).

---

## 2,000-Step Bake-Off & Retained-Fibre Results

| Arm | Config (`hopf-levels` / `fibre`) | Bitrate | Step-2000 Val NLL | `est_BPB` | `Serve_Top1` | Speed | Recon `rel_sq_err` (`b0 up / b11 down`) | Fuses (`dhmem / d_qk`) |
|---|---|---|---|---|---|---|---|---|
| **`e8v10` (control)** | `UORL v10 E8` 2-level share-half g64 | `2.75 bpw` | **`3.2961`** | `2.561` | `37.05%` | **`47,831 tok/s`** (`513.8s`) | — | `0 / 1` |
| **`hopf2i-l1-full`** | `L=1`, `30 base x 4 fibre = 120 2I` | `3.00 bpw` | `3.3007` | `2.564` | `36.89%` | `40,817 tok/s` (`602.1s`) | `0.0738 / 0.0697` | `0 / 1` |
| **`hopf2i-l1-base`** | `L=1`, `30 x 2 = 60` (`base_only`) | `3.00 bpw` | `3.3055` | `2.568` | `36.72%` | `28,196 tok/s` (`871.6s`) | `0.1694 / 0.1775` | `0 / 2` |
| **`hopf2i-l1-perm`** | `L=1`, `120 S^3` twisted (`permuted`) | `3.00 bpw` | `3.2952` | `2.560` | `36.89%` | `26,932 tok/s` (`912.5s`) | `0.0750 / 0.0731` | `0 / 0` |
| **`hopf2i-l2-full`** | `L=2` share-half, `120 2I` | `4.75 bpw` | **`3.2772`** | **`2.546`** | **`37.37%`** | `40,109 tok/s` (`612.7s`) | `0.0375 / 0.0400` | `0 / 3` |

### Val NLL Trajectory (`250 -> 2000`)

| Step | `e8v10` | `hopf2i-l1-full` | `hopf2i-l1-base` | `hopf2i-l1-perm` | `hopf2i-l2-full` |
|---|---|---|---|---|---|
| `250` | `5.0179` | `5.0186` | `5.0396` | `5.0607` | `5.1175` |
| `500` | `4.2603` | `4.2579` | `4.2686` | `4.2667` | `4.2684` |
| `1000` | `3.7001` | `3.7033` | `3.7096` | `3.7017` | `3.6909` |
| `1500` | `3.4556` | `3.4558` | `3.4635` | `3.4539` | `3.4333` |
| `2000` | `3.2961` | `3.3007` | `3.3055` | `3.2952` | `3.2772` |

---

## Pre-Registered Bars & Findings

1. **Bar 2B-1 (`hopf-retained-fibre-test` #2825): FAIL**
   - `l1-full` vs `l1-base`: `3.3007` vs `3.3055` (`delta = -0.0048`, just short of `<= -0.0050`), matching the factor-of-2 reduction in codebook quantization noise (`rel_sq_err ~0.072` vs `~0.174`).
   - `l1-full` vs `l1-perm`: `3.3007` vs `3.2952` (`delta = +0.0055`, bar `<= -0.0050`), with equal reconstruction error (`0.0738/0.0697` vs `0.0750/0.0731`). **When `hopf2i` is used solely as an un-structured 4D nearest-neighbor weight quantizer, performance tracks codebook packing error (`rel_sq_err`) rather than `S^3 -> S^2 x S^1` fibre alignment.**
2. **Bar 2B-2 (vs `e8v10` control):**
   - `L=1 hopf2i` (`3.00 bpw`, `3.3007`) trails `e8v10` (`2.75 bpw`, `3.2961`) by `+0.0046` at `+0.25 bpw` higher bitrate.
   - `L=2 hopf2i` (`4.75 bpw`, `3.2772`) improves Val NLL by `-0.0189` (`Serve_Top1 37.37%` vs `37.05%`) via halved `rel_sq_err` (`0.038`), at `+2.00 bpw` cost vs `e8v10`.
3. **Bar 2B-3 (Integrity): PASS** — `0` NaN/Inf across all 5 arms, `dhmem = 0` on all 5 arms, `e8v10` parity `0xb49be340640ac98b`, `WO-04` `12/12` (`0` skipped).

---

## Decision & Next Recommendation

- **Keep `stage2b-hopf2i` unmerged as the clean Stage 2B record** (`main` retains `e8v10` at `2.75 bpw`, `47,831 tok/s`, and full `WO-04` v10 browser parity).
- **Proceed to Stage 2C / Stage 3**, where `2I` symmetry and `S^3` harmonics act on **routing, structural group actions, and `UOR-ADDR` canonical tile rotations** (where the `S^3 -> S^2 x S^1` coset structure actually participates in computation), rather than replacing `E8` with a higher-bitrate `hopf2i` weight snap.
