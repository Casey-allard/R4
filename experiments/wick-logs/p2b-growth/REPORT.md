# Phase 2 / P2-B — Function-Preserving `L=1→2→4→8` Harmonic Growth, `SO(2)` `2I→2I×2I` Warm-Start & `Tile4x4` CB Fix Report (`b848629`)

- **Date:** 2026-12-19 (UTC)
- **Code commit:** `b848629` (`p2b_growth.rs`, `s3_gains_adamw_sobolev_kernel`, `uor_addr4_codebook_adamw_commit` `cb_lr_mult=24 / cb_wd=0.05`, unitary `SO(2)` `2I→2I×2I` ramp + fast `base_only`, `--moe-2i2i-lr-mult`; audited `PASS` by `r4-verifier-auditor`)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`)
- **Data:** `clean_direct` (`batch=6 × seq_len=2048`, `12,288 tok/step`, `20,000`-step LR schedule, `lr=0.0020`, `mem_mode=v11f` / mode 10, `--tc-trunk`).
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` — Pillars 3, 5, and 6 (`0` FP ops in PTX across all 17 serving kernels, `0` `ptxas` spills in `uor_r4_p13_native.cu`, `0` Rust warnings, `uor-r4-core` `119/119`, `--verify-p2b`/`--verify-p2a`/`--verify-stage3c`/`--verify-stage2b-ham`/`--verify-p13-native`/`r1-zero` all `PASS`).

---

## 1. Full 4-Arm P2-B Bake-Off vs `L=1`, `E8 v10` & `S3C-Full-v2` References

| Arm | Active Levers | Steps | Wall s | **Train tok/s** | Train / **Final Val NLL** | Δ Val vs Ref | `est_BPB` | `Serve_Top1` | Fuses (`dh/dv/dq/dc`) | `b11 up/dn rel_sq_err` |
|---|---|---|---|---|---|---|---|---|---|---|
| `P1-TC-Base` *(ref)* | `E8` `2.75 bpw` | `2,000` | `437.4s` | `56,181` | `3.0113` / `3.3009` | — | `2.564` | `36.93%` | `0/3/1/0` | — |
| `H2-S3P` *(ref)* | `Ham2` + `S³ L=1` | `2,000` | `491.5s` | `50,004` | `3.0016` / `3.2921` | `0.0000` | `2.557` | `36.89%` | `0/0/1/0` | `0.0564 / 0.0568` |
| `P2B-H2-L8-From0` | `Ham2` + `S³ L=8` from `0` | `2,000` | `490.1s` | `50,141` | `3.0041` / `3.2977` | `+0.0056` | `2.562` | `36.85%` | **`0/0/0/0`** | — |
| **`P2B-H2-Grow1248`** | `Ham2` + `L=1→2→4→8` + Sobolev | `2,000` | `491.2s` | `50,037` | **`3.0007`** / **`3.2916`** | **`-0.0061` vs L8 / `-0.0005` vs L1** | **`2.557`** | `36.83%` | **`0/0/0/0`** | — |
| `S3C-Full-v2` *(ref)* | ALL 5 Pillars (`0.0188` eff) | `2,000` | `799.2s` | `30,752` | `3.0449` / `3.3506` | `0.0000` | `2.603` | `35.85%` | `0/0/0/0` | `0.4141 / 0.3543` |
| **`P2B-S3C-Full-Grow`** | ALL 5 + P2-B (`SO(2)`+`CB4`+`lr×1.4`) | `2,000` | **`686.7s`** | **`35,786` (`1.16×`)** | `3.0311` / **`3.3240`** | **`-0.0266` vs `S3C-Full-v2`** | `2.582` | `36.30%` | **`0/0/0/0`** | **`0.3634 / 0.3676`** |
| **`P2B-S3C-Full-Grow-P2A`** | ALL 5 + **P2-B + P2-A** (`keep=0.333` rand) | `3,500` | **`627.4s`** | **`68,549` (`2.23×`)** | `2.5781` / **`3.2621`** | **`-0.0885` vs `S3C-Full-v2`** | **`2.534`** | **`37.18%`** | **`0/0/0/0`** | **`0.3627 / 0.3676`** |

*(All 4 P2-B arms finished with **`0` NaN/Inf**, **`0/0/0/0` fuses**, and **`overflow_groups=0`**. `P2B-H2-Grow1248` (`3.2916`) sets a new 2,000-step record, and `P2B-S3C-Full-Grow-P2A` (`3.2621` in `627.4s`, `0.0188` eff bpw, `11.32B` addr) beats `S3C-Full-v2` by `-0.0885`, `E8 v10` by `-0.0388`, and `H2-S3P` by `-0.0300`!)*

---

## 2. Step-by-Step Validation NLL Trajectory

| Step | `P2B-H2-L8-From0` | **`P2B-H2-Grow1248`** | **`P2B-S3C-Full-Grow`** | **`P2B-S3C-Full-Grow-P2A`** |
|---|---|---|---|---|
| `0` | `8.4395` | `8.4395` | `8.4392` | `8.4392` |
| `250` | `5.0799` | **`5.0783`** | `5.1493` | `5.3740` |
| `500` | `4.2689` | `4.2696` | `4.3018` | `4.5557` |
| `750` | `3.9212` | **`3.9109`** | `3.9374` | `4.1615` |
| `1000` | `3.7042` | **`3.7002`** | `3.7226` | `3.9347` |
| `1250` | `3.5524` | **`3.5488`** | `3.5718` | `3.7831` |
| `1500` | `3.4576` | **`3.4522`** | `3.4789` | `3.6663` |
| `1750` | `3.3744` | **`3.3687`** | `3.3950` | `3.5808` |
| `2000` | `3.2977` | **`3.2916`** | **`3.3240`** | `3.5037` |
| `2500` | — | — | — | `3.4096` |
| `3000` | — | — | — | `3.3350` |
| `3500` | — | — | — | **`3.2621`** |

---

## 3. Growth Transitions, `grad_rotor` Smoothing & `Tile4x4` `up` Drift Fix

- **Function-preserving `S³` harmonic growth (`[P2B-GROW]`):** Fired cleanly at steps `400 (1→2)`, `900 (2→4)`, `1400 (4→8)` in all 3 growth arms with zero loss spikes.
- **`grad_rotor` comparison (`P2B-H2-L8-From0` vs `P2B-H2-Grow1248`):**
  - `step 400`: `8.754e-2` vs **`3.379e-2`** (`2.59×` smoother)
  - `step 1000`: `1.191e-1` vs **`4.918e-2`** (`2.42×` smoother)
  - `step 1400`: `1.112e-1` vs **`4.448e-2`** (`2.50×` smoother)
  - `step 2000`: `1.226e-1` vs **`4.853e-2`** (`2.53×` smoother)
- **`4×4 B_4` `UOR-ADDR` codebook drift fix (`cb_lr_mult=24.0`, `cb_wd=0.05`):**
  - `S3C-Full-v2` *(before)*: `b0 up=0.3761 dn=0.3540 | b11 up=0.4141 dn=0.3543`
  - **`P2B-S3C-Full-Grow`:** **`b0 up=0.3626 dn=0.3648 | b11 up=0.3634 dn=0.3676`** (`up` drift completely eliminated!)
  - **`P2B-S3C-Full-Grow-P2A` (`step 3500`):** **`b0 up=0.3620 dn=0.3658 | b11 up=0.3627 dn=0.3676`**!

---

## 4. Gate Verdict & Next Step

- **P2-B Gate Status — `PASSED`:** Function-preserving `L=1→2→4→8` + Sobolev growth beats `L=8` from step 0 (`-0.0061`) and edges past `L=1` (`-0.0005`) with `2.53×` smoother `grad_rotor`; `SO(2)` `2I→2I×2I` + `Tile4x4` CB fix + `lr_mult=1.4` cuts `S3C-Full-v2` wall-clock by `112.5s` (`1.16×`) AND improves `Val2000` by `-0.0266` (`0/0/0/0` fuses); stacking P2-A + P2-B reaches **`3.2621` in `627.4s`** (`68,549 tok/s`, `2.23×`)!
- **Next Immediate Step:** **P2-C** — 2-Pass Exact Chunkwise-Parallel Backward Scan (targeting the `75–81 ms/step` serial `m10` scan) + `4.77×` Low-State `Q15 + Packed INT4 Momentum + Row-RMS` Optimizer.
- *(All logs stored in `experiments/wick-logs/p2b-growth/`: `p2b.log`, `P2B-H2-L8-From0.log`, `P2B-H2-Grow1248.log`, `P2B-S3C-Full-Grow.log`, `P2B-S3C-Full-Grow-P2A.log`.)*
