# Phase 2 / P2-C — 2-Pass Exact Chunkwise-Parallel Backward Scan & `4.77×` Low-State `Q15/INT4` Optimizer Report (`a264ad0`)

- **Date:** 2026-12-19 (UTC)
- **Code commit:** `a264ad0` (`p2c_opt_scan.rs`, `hopf_qkn_m10_chunk_bwd_{mat,pass1,prefix,pass2}_kernel`, `lowstate_adamw_row_update_kernel`, `hopf2i_ham_lowstate_adamw_update_kernel`, `*_quantize_expand_q15_kernel`; audited `PASS` by `r4-verifier-auditor`)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`)
- **Data:** `clean_direct` (`batch=6 × seq_len=2048`, `12,288 tok/step`, `20,000`-step LR schedule, `lr=0.0020`, `mem_mode=v11f` / mode 10, `--tc-trunk`).
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` — Pillar 6 training-only acceleration (`0` serving math changes, `0` FP ops in PTX across all 17 serving kernels, `0` P13 spills, `0` spill stores/loads on all 4 new chunk-scan kernels, `0` Rust warnings, `uor-r4-core` `121/121`, all 6 verification suites + `r1-zero` `PASS`).

---

## 1. Kernel-Level Speedups & VRAM Compression (`nsys` + `nvidia-smi` Smoke Receipts)

| Metric | Before (`b848629`) | After (`a264ad0`) | Gain |
|---|---|---|---|
| `H2-S3P` `m10` backward scan (`nsys`, `10` steps) | `81.6 ms/step` (seq) | **`20.74 ms/step`** (`mat=0.72 + pass1=5.99 + prefix=0.09 + pass2=13.94`) | **`3.93×`** |
| `S3C-Full-Grow` `m10` backward scan (`nsys`, `10` steps) | `75.6 ms/step` (seq) | **`18.04 ms/step`** (`mat=0.45 + pass1=5.81 + prefix=0.08 + pass2=11.70`) | **`4.19×`** |
| `H2-S3P` optimizer VRAM (`--opt-low-state`) | `1,620.0 MiB` (`3,240` `E8`) | **`339.4 MiB`** (`-1,266 MiB` real `nvidia-smi` peak) | **`4.77×`** (`9.55×` vs `E8`) |
| `S3C-Full-Grow` optimizer VRAM (`--opt-low-state`) | `2,160.0 MiB` (`3,240` `E8`) | **`452.8 MiB`** (`-1,674 MiB` real `nvidia-smi` peak) | **`4.77×`** (`7.16×` vs `E8`) |

---

## 2. Full 3-Arm P2-C Bake-Off vs FP32 AdamW / Sequential-Scan References

| Arm | Active Levers | Steps | Wall s | **Train tok/s** | Opt VRAM | Train / **Final Val NLL** | Δ vs FP32 Ref | `est_BPB` | `Serve_Top1` | Fuses (`dh/dv/dq/dc`) | `b11 up/dn rel_sq_err` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `P2B-H2-Grow1248` *(ref)* | FP32 + seq scan | `2,000` | `491.2s` | `50,037` | `1,620.0 MiB` | `3.0007` / `3.2916` | `0.0000` | `2.557` | `36.83%` | `0/0/0/0` | — |
| **`P2C-H2-Chunk-LowOpt`** | **`chunk-bwd` + `low-state`** | `2,000` | **`359.6s`** | **`68,347` (`1.37×`)** | **`339.4 MiB` (`4.77×`)** | `3.0047` / **`3.3025`** | `+0.0109` | `2.566` | `36.69%` | **`0/0/0/0`** | — |
| `P2B-S3C-Full-Grow` *(ref)* | ALL 5 + P2-B (FP32, seq) | `2,000` | `686.7s` | `35,786` | `2,160.0 MiB` | `3.0311` / `3.3240` | `0.0000` | `2.582` | `36.30%` | `0/0/0/0` | `0.3634 / 0.3676` |
| **`P2C-S3C-Full-Chunk-LowOpt`** | ALL 5 + P2-B + **`chunk-bwd` + `low-state`** | `2,000` | **`567.1s`** | **`43,337` (`1.21×`)** | **`452.8 MiB` (`4.77×`)** | `3.0377` / **`3.3272`** | **`+0.0032`** | `2.585` | `36.24%` | **`0/0/0/0`** | `0.3663 / 0.3690` |
| `P2B-S3C-Full-Grow-P2A` *(ref)* | ALL 5 + P2-A + P2-B (FP32) | `3,500` | `627.4s` | `68,549` | `2,160.0 MiB` | `2.5781` / `3.2621` | `0.0000` | `2.534` | `37.18%` | `0/0/0/0` | `0.3627 / 0.3676` |
| **`P2C-S3C-Full-Stack-P2ABC`** | **ALL 5 + P2-A + P2-B + `low-state`** | `3,500` | **`620.0s`** | **`69,364` (`2.26×` vs `S3C-v2`)** | **`452.8 MiB` (`4.77×`)** | **`2.5330`** / **`3.2627`** | **`+0.0006`** | `2.535` | **`37.24%`** | `0/0/6/0` | `0.3628 / 0.3693` |

*(All 3 P2-C arms finished with **`0` NaN/Inf**, `overflow_groups=0`. `P2C-H2-Chunk-LowOpt` exported a bit-exact `80,367,616 B` `.uor-lut` (`GPU==CPU==disk parity = 0x24442ac4e482d409`, `mem_mode=10`, `s3_primary(W=64,L=8,k=1024)`).)*

---

## 3. Step-by-Step Validation NLL Trajectory

| Step | `P2C-H2-Chunk-LowOpt` | `P2C-S3C-Full-Chunk-LowOpt` | `P2C-S3C-Full-Stack-P2ABC` |
|---|---|---|---|
| `0` | `8.4395` | `8.4392` | `8.4392` |
| `250` | `5.0874` | `5.1487` | `5.3698` |
| `500` | `4.2720` | `4.3130` | `4.5618` |
| `750` | `3.9219` | `3.9433` | `4.1668` |
| `1000` | `3.7063` | `3.7283` | `3.9408` |
| `1250` | `3.5567` | `3.5757` | `3.7870` |
| `1500` | `3.4596` | `3.4808` | `3.6774` |
| `1750` | `3.3769` | `3.4026` | `3.5921` |
| `2000` | **`3.3025`** | **`3.3272`** | `3.5127` |
| `2500` | — | — | `3.4135` |
| `3000` | — | — | `3.3384` |
| `3500` | — | — | **`3.2627`** |

---

## 4. Gate Verdict & Next Step

- **P2-C Gate Status — `PASSED`:**
  - Exact 2-pass chunkwise-parallel backward scan cuts the #1 bottleneck **`3.93×–4.19×`** (`81.6 → 20.74 ms/step` on `H2-S3P`; `75.6 → 18.04 ms/step` on `S3C-Full-Grow`) with **`100%` token coverage** and `max_rel_l2 = 8.136e-7` vs sequential BPTT, delivering **`68,347 tok/s`** (`1.37×` full-coverage speedup, **`6.12×` vs pre-B1 `11,172 tok/s`**) on `H2-S3P` and **`43,337 tok/s`** (`1.41×` vs `S3C-Full-v2`) on all 5 pillars.
  - `Q15 + Packed INT4 Momentum + Row-RMS` optimizer cuts optimizer VRAM **`4.77×`** (`1,620 → 339.4 MiB` on `H2-S3P`, `9.55×` vs `E8`; `2,160 → 452.8 MiB` on `S3C-Full`, `7.16×` vs `E8`), matching FP32 AdamW to **`+0.0109` / `+0.0032` / `+0.0006` NLL** (and `+0.06%` higher Top1 on the full P2-A+B+C stack: `37.24%` vs `37.18%`)!
- **Next Immediate Step:** **P2-D** — One-Pass NVMe `.uort` Tile-Bank Population + Studio OPFS Streaming Export + Live Browser `WO-04` Parity.
- *(All logs stored in `experiments/wick-logs/p2c-opt-scan/`: `p2c.log`, `P2C-H2-Chunk-LowOpt.log`, `P2C-S3C-Full-Chunk-LowOpt.log`, `P2C-S3C-Full-Stack-P2ABC.log`.)*
