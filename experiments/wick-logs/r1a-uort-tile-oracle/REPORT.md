# Gate R1-A Report — One-Pass `UOR-ADDR` `8×8` `Cl⁺(0,6)` Canonical Tile Oracle on Real `Qwen4-35B` Experts

## Mandatory 3-Line North-Star Alignment Check (Law 6)
- **Line 1 (Pillars):** Advances **Pillar 1** (`0`-FP pure-integer `Cl⁺(0,6)` `8×8` matvec), **Pillar 2** (`Cl⁺(0,6)` 64-element signed-permutation symmetry group), and **Pillar 5** (sub-1-bit `UOR-ADDR` `.uort` v2 canonical tile codebook rate-distortion limit).
- **Line 2 (`NATIVE` vs `PROXY`):** **`NATIVE`** one-pass compression oracle directly on real `Qwen4-35B-A3B` (`e5_polish512_step256` / `tg0b2_q40_native_bank.bin`) full-rank `r=512` experts (`L08 BW16`, `L33 E8`, `L38 E8`), matched apples-to-apples against `T4-v2`'s `bank-oracle`. **Per Anti-Proxy Law 1, NO North Star pillar (`Pillar 1..6`) is closed, falsified, or downgraded** — this measures *only* **zero-shot** `65,536`-entry `8×8` VQ on isotropic FWHT-rotated pretrained weights (NOT `UOR-ADDR` QAT/learned dictionaries or algebraic `BW16`/`E8` lattices).
- **Line 3 (Next Native Step):** Pivot **Gate R1-B** away from zero-shot `8×8` VQ onto either (a) **native `BW16`/`E8` algebraic lattice banks** (`tg0b2_q40_native_bank.bin`, already `top-8 R²a = +0.9999`, `top-1 R²a = +0.504..+0.552`, `672 MiB < 1 GB`) with layer-wise aligned `S³`+Wigner-D+`V11-F 64×64` core, and/or (b) **codebook-native QAT** forcing experts onto the `UOR-ADDR` manifold.

---

## Executive Findings (`VERIFIED` in `72.1s` on `wick` RTX 4090)

1. **`Cl⁺(0,6)` 64-element symmetry genuinely beats equal-byte `g=0` null by `+62.5% to +71.5%` in `R²a` (`+0.43 to +0.44 dB` `W_SNR_dB`) on ALL 3 layers:**
   - `L08 (BW16)`: `NULL` `0.06 dB` (`top-8 R²a=+0.0307`) → **`Cl⁺(0,6)` `0.50 dB` (`+0.0499`, `+62.5%`)**
   - `L33 (E8)`:   `NULL` `-0.08 dB` (`top-8 R²a=+0.0232`) → **`Cl⁺(0,6)` `0.35 dB` (`+0.0390`, `+68.1%`)**
   - `L38 (E8)`:   `NULL` `-0.13 dB` (`top-8 R²a=+0.0246`) → **`Cl⁺(0,6)` `0.31 dB` (`+0.0422`, `+71.5%`)**
2. **Pure-Integer (`0` FP) `Cl⁺(0,6)` `8×8` MatVec Parity PASS:**
   - `L08 E0`: **`GPU==CPU mism=0/512`**
   - `L38 E0`: **`GPU==CPU mism=0/512`**
3. **Decisive Zero-Shot Shannon-Limit Finding (Saved Days of Wasted Training!):**
   - **Verbatim `TG0-B2` Control** closely matched `T4-v2` (`top-8 cos=+0.9999..+1.0000`, `R²a=+0.9999`, `top-1 R²a=+0.5042..+0.5523`; max `top-1 R²raw` diff vs `T4-v2` `0.0127` on `L33`).
   - **Zero-shot `65,536`-entry `8×8` (`64D`) VQ** on isotropic FWHT-rotated Qwen4 weights hits the `64D` Shannon wall (`16 bits / 64 dims = 0.25 bpw` → max theoretical `SNR ≈ +1.5 dB` 1-pass / `+3.0 dB` 2-pass):
     - `Arm 1` (`0.378 bpw`, 1-pass `Cl06`): **`+0.31 to +0.50 dB`**, `top-8 R²a = +0.0390..+0.0499`
     - `Arm 2` (`0.203 bpw`, `W_base + 50%Sp`): **`+0.20 to +0.22 dB`**, `top-8 R²a = +0.0041..+0.0072`
     - `Arm 3` (`0.753 bpw`, 2-pass `Cl06`): **`+1.07 to +1.18 dB`**, `top-8 R²a = +0.1233..+0.1481`
   - **Implication:** Even at the *same* `~0.75–0.78 bpw`, **analytic `16D` Barnes–Wall (`BW16`)** (`TG0-B2`, `307,200 B/exp`) beats zero-shot `64D` k-means VQ by **`~7×–8×` in `top-8 R²a`** (`+0.9999` vs `+0.1233..+0.1481`) because FWHT-rotated pretrained weights are nearly isotropic i.i.d. Gaussian in `ℝ⁶⁴` (and `kmeans` `avg_cos=0.79` over `196,608` tiles / `65,536` centroids = `3` samples/centroid overfit the sample pool).

---

## 1. Build, Spills & Bug Catch Disclosure
- **Source:** [uor_r1a_uort_tile_oracle.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/uor_r1a_uort_tile_oracle.cu) (Pure CUDA C++17, zero Python, zero edits to frozen files).
- **Build (`r1a_nvcc.log`):** exit `0`, **`0` errors**, **`5` benign unused-variable warnings** in `uor_r1a_uort_tile_oracle.cu` (`#550-D` on `mat`, `rows`, `rows_off`; `#177-D` on `r1a::TILE_R`, `r1a::TILE_C`) plus `2` pre-existing warnings in included `uor_q40_qat_train.cu` (`c`, `xr`); **`0 bytes spill stores, 0 bytes spill loads`** on all `26/26` `r1a::` kernels (`2` static stack frames with `0` spills: `k_extract_tiles_sample` `288 B`, `k_router_topk_sm` `64 B`).
- **First-run bug caught & fixed:** Run 1 passed `__half alpha/beta` into `cublasGemmEx(..., CUBLAS_COMPUTE_32F, ...)` instead of `float alpha/beta`, producing `avg_cos=0.00000`. Fixed to `const float alpha = 1.0f, beta = 0.0f;` and re-ran cleanly (`72.1s`, ended with `=== R1A_ORACLE_DONE (elapsed=72.1s) ===`; stdout printed `R1A_NVCC_RC=0`, `R1A_RUN_RC=0` outside the redirected log files).
- **Exact `bpw` note:** `(49152 * B_per_tile + 384 * 2) * 8 / 3145728` gives `Arm 1 = 0.377 bpw` (labeled `0.378`), `Arm 2 = 0.205 bpw` (labeled `0.203`), `Arm 3 = 0.752 bpw` (labeled `0.753`); `KiB/exp`, MiB, and DRAM columns are exact.
- **Note on `INT-CHECK` & `Arm 3`:** `INT-CHECK` checks `FF = 512` rows on the first active expert per layer (`L08`/`L38`, label printed `"E0"`). `Arm 3` reuses pass-1 `tile_sym[ti]` on pass 2 rather than re-orienting the residual.

---

## 2. Full Rate-Distortion Table (`val n = 4,424`, Real `Qwen4-35B` Post-`hc_ffn_norm`)

### `L08` (`BW16`, `0.781 bpw`)
| Arm | `W_SNR_dB` | `top-8` (`cos / R²raw / R²a`) | `top-1` (`cos / R²raw / R²a`) |
|---|---:|---|---|
| `CONTROL (Verbatim TG0-B2)` | `99.99` | `+0.9999 / +0.9999 / +0.9999` | `+0.7101 / -3.2148 / +0.5042` |
| `Arm 1-Null (0.378b g=0)` | `0.06` | `+0.1753 / -0.2809 / +0.0307` | `+0.1259 / -3.1442 / +0.0158` |
| `Arm 1: 1-pass Cl06 (0.378b)` | **`0.50`** | **`+0.2233 / -0.2224 / +0.0499`** | **`+0.1583 / -3.1539 / +0.0251`** |
| `Arm 2: Base+50%Sp (0.203b)` | `0.22` | `+0.0847 / -0.0394 / +0.0072` | `+0.0591 / -0.5036 / +0.0035` |
| `Arm 3: 2-pass Cl06 (0.753b)` | `1.07` | `+0.3848 / -0.5432 / +0.1481` | `+0.2721 / -8.5507 / +0.0740` |

### `L33` (`E8`, `1.031 bpw`)
| Arm | `W_SNR_dB` | `top-8` (`cos / R²raw / R²a`) | `top-1` (`cos / R²raw / R²a`) |
|---|---:|---|---|
| `CONTROL (Verbatim TG0-B2)` | `99.99` | `+1.0000 / +0.9999 / +0.9999` | `+0.7432 / -2.7568 / +0.5523` |
| `Arm 1-Null (0.378b g=0)` | `-0.08` | `+0.1522 / -0.6100 / +0.0232` | `+0.1155 / -5.1403 / +0.0133` |
| `Arm 1: 1-pass Cl06 (0.378b)` | **`0.35`** | **`+0.1974 / -0.5339 / +0.0390`** | **`+0.1490 / -5.0749 / +0.0222`** |
| `Arm 2: Base+50%Sp (0.203b)` | `0.21` | `+0.0640 / -0.0299 / +0.0041` | `+0.0447 / -0.3222 / +0.0020` |
| `Arm 3: 2-pass Cl06 (0.753b)` | `1.18` | `+0.3512 / -0.7133 / +0.1233` | `+0.2631 / -8.7048 / +0.0692` |

### `L38` (`E8`, `1.031 bpw`)
| Arm | `W_SNR_dB` | `top-8` (`cos / R²raw / R²a`) | `top-1` (`cos / R²raw / R²a`) |
|---|---:|---|---|
| `CONTROL (Verbatim TG0-B2)` | `99.99` | `+1.0000 / +0.9999 / +0.9999` | `+0.7112 / -3.2256 / +0.5058` |
| `Arm 1-Null (0.378b g=0)` | `-0.13` | `+0.1568 / -0.5988 / +0.0246` | `+0.1116 / -5.5918 / +0.0125` |
| `Arm 1: 1-pass Cl06 (0.378b)` | **`0.31`** | **`+0.2055 / -0.5394 / +0.0422`** | **`+0.1452 / -5.7849 / +0.0211`** |
| `Arm 2: Base+50%Sp (0.203b)` | `0.20` | `+0.0815 / -0.0225 / +0.0066` | `+0.0516 / -0.3695 / +0.0027` |
| `Arm 3: 2-pass Cl06 (0.753b)` | `1.13` | `+0.3560 / -0.7258 / +0.1267` | `+0.2493 / -9.8995 / +0.0622` |

---

## 3. Exact Law 0 Serve Budget Table (`R4-v1` `.uort` v2, Engram OFF)
Fixed components: `Emb(2P) = 32.06 MiB` (`1.00 KiB/tok`) | `PQ_M128+2P = 10.64 MiB` (`32.25 KiB/tok`) | `Core(1P) = 30.20 MiB` (L3-hot) | `Codebook(65536×8×8 INT8) = 4.00 MiB` (L3-hot).

| Arm | `KiB/exp` | `8L (6.44B)` | `16L (12.9B)` | `40L (32.2B)` | `8L S=1 KiB/tok` |
|---|---:|---:|---:|---:|---:|
| `TG0-B2 BW16 (ref, 0.781 bpw)` | `300.00` | `676.9 MiB` | `1,276.9 MiB` | `3,076.9 MiB` | `445.75 KiB` |
| `Arm 1: 1-pass Cl06 (0.378 bpw)` | `144.75` | `366.4 MiB` | `655.9 MiB` | `1,524.4 MiB` | `232.28 KiB` |
| `Arm 2: Base+50%Sp (0.203 bpw)` | `78.75` | `234.4 MiB` | `391.9 MiB` | `864.4 MiB` | `141.53 KiB` |
| `Arm 3: 2-pass Cl06 (0.753 bpw)` | `288.75` | `654.4 MiB` | `1,231.9 MiB` | `2,964.4 MiB` | `430.28 KiB` |

*(Note: `Arm 2` adds 1 shared `W_base` expert/layer, `~0.75 MiB/L`. Also note the DRAM formula discrepancy caught here vs the earlier `docs/R4_V1_REAL_MODEL_DECISIONS.md` sketch: a FULL-RANK `r=512` `Qwen4-35B` expert (`3.15M` weights) even at `0.203 bpw` is `78.75 KiB/exp` — running **4** full-rank `r=512` layers at `S=8` (`4 × 78.75 / 8 = 39.4 KiB/tok`) stays well under `128 KiB/tok` (`72.6 KiB/tok` total!), whereas running `S=1` needs either rank-reduced `r ≤ 256` experts OR `CHUNK_S ≥ 4..8`!)*

---

## 4. Checksums
- Local raw logs & report: [sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/r1a-uort-tile-oracle/sha256.txt)
- Remote `wick` binary & logs: [wick_bin_sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/r1a-uort-tile-oracle/wick_bin_sha256.txt)
