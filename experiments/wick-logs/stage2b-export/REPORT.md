# Stage 2B Phase B — `V10_WEIGHT_CODE_HOPF2I_HAM2 = 3` (`2.0625 bpw`) `UORL v10` Export, `WO-04 18/18` Parity & `R3-H2-S3P` Recall Validation (`7feed83`)

- **Date:** 2026-12-19 (UTC)
- **Code commit:** `7feed83` (`V10_WEIGHT_CODE_HOPF2I_HAM2 = 3`, `group_size=256`, `48/16/2 B/grp`, exact `ℤ[φ]` `INT8 wmma` + `hopf2i_ham_resume_expand_kernel` + pure-integer Browser WASM runtime; audited `PASS` by `r4-verifier-auditor`)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`)
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` — full end-to-end pure-integer `GPU == CPU == Browser WASM SIMD128` serving parity (`fp_ops=0` in PTX across all 9 CUDA serving kernels, `0` `ptxas` spills across all 49 entry functions, `0` Rust warnings across all 4 release binaries).

---

## 1. Export Parity, `0`-Step `--resume`, & Live `WO-04 18/18` (`7feed83`)

| Checkpoint | Weight Code & Flags | File Bytes | Δ vs `E8` (`104.7 MB`) | Val NLL | `GPU==CPU==Disk` Parity | `0`-Step Resume | `WO-04` (`0` skip) | Planted Defects |
|---|---|---|---|---|---|---|---|---|
| `r1-zero.uor-lut` | `E8 v10` (`1`), flags-OFF | `104,501,248` | baseline | `2.3175` | `0xbee16f5a6dd04a4d` | — | — | — |
| `h2_flat_40.uor-lut` | `Ham2` (`3`), `tc-trunk` | **`80,171,008`** | **`-23.3%` (`-24.33 MB`)** | `8.1806` | `0x88fd687adb8ed95f` | exact (`8.1806`) | **`18/18`** | both caught |
| `h2_s3p_40.uor-lut` | `Ham2` (`3`) + `S³ L=1` | **`80,367,616`** | **`-23.2%` (`-24.33 MB`)** | `8.1808` | `0xb9c2e9b4d0bb4716` | exact (`8.1808`) | **`18/18`** | both caught |
| **`R3-H2-S3P.uor-lut`** | `Ham2` (`3`) + `S³ L=1` (`2k` recall) | **`80,367,616`** | **`-23.2%` (`-24.33 MB`)** | `5.2754` | `0x1e2dbb8696e62def` | — | **`18/18`** | — |

- **Locked `1,080`-byte `2I` `ℤ[φ]` table checksum:** `FNV1A_64 = 0x4b21d432a518a4bd`, `FNV1A_32 = 0xfb587cdd` (verified identical in Rust, CUDA, and TS/WASM).
- **`R3-H2-S3P.uor-lut` SHA-256 (identical at export, before probes/contract, and after):** `eaa5ad0b034d81fa6628aeefb2f1ac5a64c47c4b8ae7f8e8e662e76ae2a3e2de`.
- **Canonical / V2 checks:** `1,105,920` groups equal `Q(shadow)`, `0` stray, `overflow_groups=0`, block `0` & `11` `deq-vs-plane mismatches up=0 down=0 | non-canonical up=0 down=0`.

---

## 2. 2,000-Step `recall-interleaved-16-512` Comparison (`R3-H2-S3P` vs `R2-P3P-L1-W64` & `R1-TC-Base`)

| Metric (`2,000` steps, `6×2048`, `mode 10`) | `R1-TC-Base` (`10ad4bd`) | `R2-P3P-L1-W64` (`10ad4bd`) | **`R3-H2-S3P` (`7feed83`)** |
|---|---|---|---|
| Weight Code / Size | `E8` `2.75 bpw` (`104.50 MB`) | `E8` `2.75 bpw` + `S³ L=1` (`104.70 MB`) | **`Ham2` `2.0625 bpw` + `S³ L=1` (`80.37 MB`)** |
| Optimizer VRAM | `3,240 MiB` | `3,240 MiB` | **`1,620 MiB` (`-50%`)** |
| Train2000 / Val2000 NLL | `5.0422` / **`5.2201`** | **`5.0381`** / `5.2250` | `5.1237` / `5.2754` |
| `est_BPB` / `Serve_Top1` | **`3.657`** / **`29.34%`** | `3.661` / `28.94%` | `3.696` / `28.33%` |
| Train tok/s / Wall s | **`58,065`** / **`423.2s`** | `48,684` / `504.8s` | **`51,318`** / **`478.9s`** (`+5.4%` vs `R2`) |
| Fuses (`dh/dv/dq/dc`) / NaN | `0/0/0/0` / `0` | `0/0/0/0` / `0` | `0/0/0/0` / `0` |
| `WO-04` / Probe Self-Checks | `16/16` / `0` | `16/16` / `0` | **`18/18` / `0`** |
| **Head-7 `beta_q8` Gap Sum (`b0..b11`, `L=512`)** | `+19` | `+39` (`2.05×`) | **`+44` (`2.32×`!)** |

### `R3-H2-S3P` Validation Trajectory (`0..2000`) & `[S3-P13]`
- **Val NLL:** `0: 8.4475 | 250: 6.8207 | 500: 6.7672 | 750: 6.6015 | 1000: 6.3279 | 1250: 6.0477 | 1500: 5.7748 | 1750: 5.5226 | 2000: 5.2754`.
- **`[S3-P13]` step `1 -> 2000`:** `grad_g 1.703e-3 -> 1.351e-2`, `grad_c 2.670e-3 -> 7.481e-3`, `grad_rotor 1.772e-1 -> 1.522e-1` (`oh 8.460e-2 -> 7.372e-2`, `wrot 1.557e-1 -> 1.331e-1`, `om_blk0 1.088e-2 -> 3.020e-2`), `grad_gate 1.648e-2 -> 2.131e-2`.

---

## 3. `recallprobe` (`128` Trials, `L = 16..512`, `mem_mode = v11f`)

| Length `L` | `R1` Hit% `M` (`alt`) | `R2` Hit% `M` (`alt`) | **`R3-H2-S3P` Hit% `M` (`alt`)** | `R3` Median Rank (`shown`/`alt`/`nomem`) | `R1 / R2 / R3` `P(shown<alt)` | `R1 / R2 / R3` `log2` Gain vs `alt` | `R1 / R2 / R3` `log2` Gain vs `nomem` |
|---|---|---|---|---|---|---|---|
| `16` | **`64.8%`** (`0.0`) | `64.1%` (`0.0`) | `64.1%` (`0.0`) | `0 / 312 / 350` | `0.96 / 0.98 /` **`1.00`** | **`+5.60`** `/ +5.37 / +5.46` | `+5.38 / +5.39 /` **`+5.54`** |
| `64` | `52.3%` (`0.0`) | `51.6%` (`0.0`) | **`53.9%`** (`0.0`) | `0 / 321 / 243` | `0.93 / 0.93 /` **`0.95`** | `+4.95 / +4.94 /` **`+4.99`** | `+4.36 / +4.34 /` **`+4.58`** |
| `128` | `38.3%` (`0.0`) | **`39.8%`** (`0.0`) | `32.0%` (`0.8`) | `8 / 377 / 309` | **`0.91 / 0.91`** `/ 0.88` | `+3.77 /` **`+3.84`** `/ +3.80` | `+3.64 /` **`+3.81`** `/ +3.62` |
| `256` | `16.4%` (`0.0`) | **`18.8%`** (`0.0`) | `18.0%` (`0.0`) | `48 / 237 / 235` | **`0.90`** `/ 0.87 /` **`0.90`** | **`+2.60`** `/ +2.57 / +2.45` | `+2.25 /` **`+2.42`** `/ +2.24` |
| `512` | `3.9%` (`0.0`) | **`4.7%`** (`2.3`) | `3.1%` (`0.0`) | **`218`** `/ 321 / 333` | `0.68 /` **`0.75`** `/ 0.69` | `+0.71 / +0.72 /` **`+0.84`** | `+0.82 / +0.63 /` **`+0.90`** |

*(Honest disclosure: on the short `2,000`-step recall run — 5× shorter than `V11-F`'s `10,000`-step run — `R3-H2-S3P` trailed `R2`/`R1` by `+0.050/+0.055` on overall recall-stream `Val2000 NLL` and dipped on `L=128` hit% (`32.0%`), while leading ALL 3 arms on **`L=64` hit% (`53.9%`)**, **`L=16` `P(shown<alt)` (`1.00`)**, **`L=512` median rank (`218`)**, **`L=512` `log2` rank gains (`+0.84 / +0.90`)**, and **`b0..b11` Head-7 `beta_q8` fact-filler gap sum (`+44`)**.)*

---

## 4. `kqprobe` Head-7 `beta_q8` Fact-Minus-Filler Selectivity Gap (`L=512`)

| Block | `b0` | `b1` | `b2` | `b3` | `b4` | `b5` | `b6` | `b7` | `b8` | `b9` | `b10` | `b11` | **Sum (`b0..b11`)** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `R1-TC-Base` | `-2` | `+2` | `0` | `0` | `+1` | `+2` | `+2` | `+6` | `+1` | `+1` | `+3` | `+3` | **`+19`** |
| `R2-P3P-L1-W64` | `-1` | `+2` | `+2` | `+2` | `+2` | `+5` | `+6` | `+6` | `+3` | `+4` | `+5` | `+3` | **`+39`** (`2.05×`) |
| **`R3-H2-S3P`** | `-2` | `+1` | `+2` | `+1` | `+4` | `+4` | `+5` | **`+7`** | **`+5`** | `+3` | **`+6`** | **`+8`** | **`+44` (`2.32×`)** |

---

## 5. Key Findings & Next Step

1. **Full `UORL v10` `2.0625 bpw` `Ham2` + `--s3-primary` stack is now live, bit-exact, and `-23.2%` smaller (`80.37 MB` vs `104.70 MB` `E8 v10`):** Zero FP ops in PTX across all 9 CUDA serving kernels, `0` `ptxas` spills across all 49 entry functions, `0`-step `--resume` exact, `WO-04 18/18` (`0` skipped), and **`+5.4%` faster** training than `R2-P3P-L1-W64` (`51,318` vs `48,684 tok/s`) at **`-50%` optimizer VRAM**.
2. **CPU/WASM performance observation:** Scalar `ℤ[φ]` `kqprobe` took ~30 min across 5 lengths on CPU; optional follow-ups are SIMD-vectorizing `Ham2` in Rust (`uor-r4-core`) and `v128` WASM (`uorlWasmSimd128Full.ts`).
3. **Next Native Step:** Move directly into **Stage 3C — `UOR-ADDR` `8×8` Canonical Tile Bank (`.uort`) QAT + `2I×2I` Ultra-Sparse MoE (`0.41 bpw` raw)** and **Phase 2 1-day 4090 training levers** (surprise-gated sparse backprop, function-preserving `L=1 → 2 → 4 → 8` harmonic growth, discrete Cayley-hop optimizer, and one-pass NVMe tile-bank population).
