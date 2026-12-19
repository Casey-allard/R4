# Phase 2 / P2-A — Surprise-Gated Sparse Backprop & Hotspot Fixes Report (`aa8028d`)

- **Date:** 2026-12-19 (UTC)
- **Code commit:** `aa8028d` (`p2a_surprise.rs`, SMEM `uor_addr4_codebook_bwd_accum` `21.5×`, 16-tok tiled `moe_2i2i_route` `2.7×`, window-compacted backward; audited `PASS` by `r4-verifier-auditor`)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`)
- **Data:** `clean_direct` (`batch=6 × seq_len=2048`, `12,288 tok/step`, `20,000`-step LR schedule, `lr=0.0020`, `mem_mode=v11f` / mode 10, `--tc-trunk`).
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` — Pillar 6 training-only acceleration (`0` serving math changes, `0` FP ops in PTX across all 17 serving kernels, `0` `ptxas` spills in `uor_r4_p13_native.cu`, `0` Rust warnings, `uor-r4-core` `117/117`, `--verify-p2a`/`--verify-stage3c`/`--verify-stage2b-ham`/`--verify-p13-native`/`r1-zero` all `PASS`).

---

## 1. Exact Hotspot Kernel Fixes (Zero Math Change, Measured via `nsys` on `S3C-Full-v2`)

| Kernel | Before (`1a30558`) | After (`aa8028d`) | Speedup |
|---|---|---|---|
| `uor_addr4_codebook_bwd_accum_kernel` | `29.5 ms/step` | **`1.37 ms/step`** | **`21.5×`** |
| `moe_2i2i_route_kernel` | `28.6 ms/step` | **`10.6 ms/step`** | **`2.70×`** |
| `S3C-Full-v2` full-bwd (`keep=1.0`, 40-step smoke) | `30,752 tok/s` | `33,810 avg / 35,545–36,197 steady tok/s` | `+9.9%..+17.7%` |

---

## 2. Full 4-Arm Equal-Wall-Clock & Null-Control Bake-Off vs Full-Backward Baselines

| Arm | Mode / Keep | Steps | Wall s | **Train tok/s** | Step-2000 Val | **Final Val NLL** | Δ vs Ref (Equal Wall) | `Serve_Top1` | Time to Ref NLL (**Eff. Speedup**) | Fuses (`dh/dv/dq/dc`) |
|---|---|---|---|---|---|---|---|---|---|---|
| `H2-S3P` *(ref)* | full bwd (`1.00`) | `2,000` | `491.5s` | `50,004` | `3.2921` | `3.2921` | `0.0000` | `36.89%` | `491.5s` (`1.00×`) | `0/0/1/0` |
| **`P2A-H2-Keep33-Surprise`** | `top-surprise` (`0.333`) | `3,500` | **`464.7s`** | **`92,552` (`1.85×`)** | `3.5017` | **`3.2393`** | **`-0.0528`** | `37.09%` | `413.9s` (**`1.19×`**) | **`0/0/0/0`** |
| **`P2A-H2-Keep33-Random`** | `random-null` (`0.333`) | `3,500` | **`466.9s`** | **`92,104` (`1.84×`)** | **`3.4851`** | **`3.2344`** | **`-0.0577`** | **`37.79%`** | **`412.8s`** (**`1.19×`**) | **`0/0/0/0`** |
| `S3C-Full-v2` *(ref)* | full bwd (`1.00`) | `2,000` | `799.2s` | `30,752` | `3.3506` | `3.3506` | `0.0000` | `35.85%` | `799.2s` (`1.00×`) | `0/0/0/0` |
| **`P2A-S3C-Keep25-Surprise`** | `top-surprise` (`0.250`) | `4,500` | **`788.2s`** | **`70,153` (`2.28×`)** | `3.6777` | **`3.2930`** | **`-0.0576`** | `36.26%` | `676.6s` (**`1.18×`**) | **`0/0/0/0`** |
| **`P2A-S3C-Keep25-Random`** | `random-null` (`0.250`) | `2,000` | `356.9s` | `68,852` (`2.24×`) | **`3.6048`** | `3.6048` | — | `32.73%` | — | **`0/0/0/0`** |

*(All 4 P2-A arms finished with **`0` NaN/Inf**, **`0/0/0/0` fuses**, and **`overflow_groups=0`**. `P2A-S3C-Keep25-Surprise` at 4,500 steps / `788.2s` reached `Val=3.2930`, beating `E8 v10` `3.3009` with ALL 5 Pillars stacked in `0.0188` effective bpw!)*

---

## 3. Step-by-Step Validation NLL Trajectory

| Step | `H2-Keep33-Surprise` | **`H2-Keep33-Random`** | `S3C-Keep25-Surprise` | **`S3C-Keep25-Random`** |
|---|---|---|---|---|
| `0` | `8.4395` | `8.4395` | `8.4401` | `8.4401` |
| `500` | `4.5338` | **`4.5172`** | `4.7657` | **`4.6710`** |
| `1000` | `3.9533` | **`3.9228`** | `4.1505` | **`4.0490`** |
| `1500` | `3.6740` | **`3.6528`** | `3.8564` | **`3.7698`** |
| `2000` | `3.5017` | **`3.4851`** | `3.6777` | **`3.6048`** |
| `2500` | `3.3943` | **`3.3860`** | `3.5561` | — |
| `3000` | `3.3105` | **`3.3094`** | `3.4650` | — |
| `3500` | `3.2393` | **`3.2344`** | `3.3982` | — |
| `4000` | — | — | `3.3400` | — |
| `4500` | — | — | **`3.2930`** | — |

**Surprise-selection diagnostics (`[P2A]`):**
- `P2A-H2-Keep33-Surprise`: step `1800` `kept=3.6060` vs `skipped=2.9182`; step `3500` `kept=3.3479` vs `skipped=2.4334`.
- `P2A-S3C-Keep25-Surprise`: step `2300` `kept=4.0544` vs `skipped=3.5103`; step `4500` `kept=3.6220` vs `skipped=2.8147`.
- `S3C` `4×4 B_4` `[BAKEOFF-RECON]` (`step=4500` / `2000`):
  - `Keep25-Surprise` (`step=4500`): `b0 up=0.3895 dn=0.3534`, `b11 up=0.4288 dn=0.3565`.
  - `Keep25-Random` (`step=2000`): `b0 up=0.3727 dn=0.3536`, `b11 up=0.4222 dn=0.3530`.

---

## 4. Honest Scientific Findings & Gate Status

1. **P2-A Gate Status — `PARTIAL` (wins equal-wall-clock Val by `-0.058`, misses `≥ 2.5×` time-to-baseline-NLL bar):**
   - **Throughput speedup:** **`1.85×`** (`H2-S3P`: `50.0k → 92.6k tok/s`) and **`2.28×`** (`S3C-Full-v2`: `30.8k → 70.2k tok/s`, **`6.28×` faster than pre-B1 `11,172 tok/s`**).
   - **Equal-wall-clock quality:** **`-0.0577` NLL** on `H2-S3P` (`3.2344` in `466.9s` vs `3.2921` in `491.5s`) and **`-0.0576` NLL** on `S3C-Full-v2` (`3.2930` in `788.2s` vs `3.3506` in `799.2s`).
   - **Real time-to-baseline-NLL speedup:** **`1.19×`** (`H2`: `412.8s` vs `491.5s`) and **`1.18×`** (`S3C-Full-v2`: `676.6s` vs `799.2s`), short of the roadmap's `≥ 2.5×` P2-A bar because skipping `67%–75%` of tokens in backward still pays `100%` of forward time while requiring `~1.55×–1.93×` more steps to reach the same NLL.
2. **Equal-Compute Null Control Result (`RandomNull` BEAT `TopSurprise` on EVERY matched checkpoint!):**
   - `H2@2000`: `Random 3.4851` vs `Surprise 3.5017` (`-0.0166`); `H2@3500`: `Random 3.2344 (37.79%)` vs `Surprise 3.2393 (37.09%)` (`-0.0049`, `+0.70%` Top1).
   - `S3C@2000`: `Random 3.6048 (32.73%)` vs `Surprise 3.6777 (31.15%)` (`-0.0729`, `+1.58%` Top1).
   - **Why:** During early pretraining (`0..3500`), selecting the highest-loss windows biases gradients toward noisy/rare windows while dropping common syntax, whereas **uniform random-window subsampling** is an unbiased gradient estimator that processes `1.84×–2.24×` more fresh tokens/s. *(Top-surprise gating remains available for late-stage/low-loss refinement tests rather than early pretraining.)*
3. **Next Step — P2-B (Function-Preserving `L=1→2→4→8` Harmonic Growth + `2I×2I` LR & `Tile4x4` `up` tightening) → P2-C (Chunkwise Scan + Low-State Optimizer) → P2-D (One-Pass `.uort` OPFS Export):**
   - Because uniform random window subsampling already gives a verified, fuse-free **`1.19×`** real speedup (`1.85–2.28×` tok/s), the next major wall-clock multipliers come from **zero-dropped-token speedups**: P2-B (`L=1→2→4→8` growth + tuned LR / `Tile4x4` `up` fix) and P2-C (`hopf_qkn_m10_seq_bwd_scan` `75–81 ms/step` + `≥ 4×` smaller optimizer VRAM).
   - *(All logs stored in `experiments/wick-logs/p2a-surprise/`: `p2a.log`, `P2A-H2-Keep33-Surprise.log`, `P2A-H2-Keep33-Random.log`, `P2A-S3C-Keep25-Surprise.log`, `P2A-S3C-Keep25-Random.log`.)*
