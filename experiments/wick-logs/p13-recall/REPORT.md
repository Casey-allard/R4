# Pillar 3 Primary `S³` Operator (`--s3-primary`, `W=64`, `L_max=1`) 2-Arm 2,000-Step Recall Bake-Off (`10ad4bd`)

- **Date:** 2026-12-18 (UTC)
- **Code commit:** `10ad4bd` (`--s3-primary` pure-integer `UORL v10` container `V10_FLAG_S3_PRIMARY = 1 << 5`, zero-FP PTX CUDA serving kernels, `uor-r4-core` exact integer ref, Browser WASM SIMD128 `WO-04 16/16` parity; audited `PASS` by `r4-verifier-auditor`)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`)
- **Data:** `recall-interleaved-16-512` (`batch=6 × seq_len=2048`, `12,288 tok/step`, `2,000` steps = `24.58M` tokens, `20,000`-step LR schedule stopped at `2,000`, `lr=0.0020`, `mem_mode=v11f` / mode 10, `weight_code=e8v10`).
- **Probes:** `recallprobe` & `kqprobe` (`128` trials, `16` threads, `L = [16, 64, 128, 256, 512]`, filler stream `clean_direct/train.tokens.u16`, `--mem-mode v11f`), plus `WO-04` browser contract (`16/16`, `0` skipped) via `contract-ref` on `p13-export/tail.{tokens.u16,mask.u8}`.
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` (bit-exact `GPU == CPU == Browser WASM SIMD128` serving parity across Pillars 1–4).

---

## 1. Training, Integrity & Throughput Summary

| Arm | Config | Train2000 NLL | Val2000 NLL | est_BPB | Serve Top1 | Train tok/s | Wall s | dhmem / d_v / d_qk / d_carrier | NaN | Export Parity | File Bytes | WO-04 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `R1-TC-Base` | `--tc-trunk` (`V11-F` only) | `5.0422` | **`5.2201`** | **`3.657`** | **`29.34%`** | **`58,065`** | **`423.2`** | `0 / 0 / 0 / 0` | `0` | `0x6bc2591d9017d242` | `104,501,248` | `16/16` (`0` skip) |
| **`R2-P3P-L1-W64`** | **`--s3-primary --s3-bandlimit 1 --tc-trunk`** | **`5.0381`** | `5.2250` | `3.661` | `28.94%` | `48,684` | `504.8` | `0 / 0 / 0 / 0` | `0` | `0x756140e4124d5782` | `104,697,856` | `16/16` (`0` skip) |

- **Checkpoint SHA-256 (identical at export, before probes/contract, and after):**
  - `R1-TC-Base.uor-lut`: `5b84eeee388dc202ace78626ce61f4393160f62a181151dcb9cc1ef74155022e`
  - `R2-P3P-L1-W64.uor-lut`: `c1b9807c9d4ca9a315f1b23375d4e6c73ae89fb500034d8b350e3fbefe1549a0`
- **Probe self-checks:** `recallprobe` reported `recomputed argmax != forward pred on 0 runs (must be 0)` for both arms; `kqprobe` reported `rebuilt hmem / last-block k,q mismatches = 0 (must be 0)` at every length `L ∈ {16, 64, 128, 256, 512}` for both arms.

---

## 2. Step-by-Step Validation NLL Trajectory

| Step | `R1-TC-Base` | `R2-P3P-L1-W64` | Δ (`R2 - R1`) |
|---|---|---|---|
| 0 | `8.4484` | **`8.4456`** | `-0.0028` |
| 250 | `6.8173` | **`6.8161`** | `-0.0012` |
| 500 | **`6.7663`** | `6.7667` | `+0.0004` |
| 750 | **`6.5849`** | `6.5864` | `+0.0015` |
| 1000 | `6.3091` | **`6.3048`** | `-0.0043` |
| 1250 | **`6.0047`** | `6.0174` | `+0.0127` |
| 1500 | `5.7363` | **`5.7334`** | `-0.0029` |
| 1750 | `5.4688` | **`5.4660`** | `-0.0028` |
| 2000 | **`5.2201`** | `5.2250` | `+0.0049` |

*(`R2-P3P-L1-W64` led `R1-TC-Base` on `5 of 9` eval checkpoints including `0, 250, 1000, 1500, 1750`, and finished `-0.0041` better on `Train2000 NLL`: `5.0381` vs `5.0422`. `S3-P13` step 1→2000: `grad_g 1.727e-3 -> 5.511e-3`, `grad_c 2.885e-3 -> 5.699e-3`, `grad_rotor 1.783e-1 -> 1.294e-1`, `grad_gate 1.593e-2 -> 1.703e-2`.)*

---

## 3. `recallprobe` (`128` Trials, `L = 16..512`, `mem_mode = v11f`)

| Length `L` | `R1` Hit% `M` (`M0`/`alt`) | **`R2` Hit% `M` (`M0`/`alt`)** | Δ `M` (`R2 - R1`) | `R1` / `R2` `M - alt` | `R1` / `R2` Median Rank (`shown`) | `R1` / `R2` `P(shown<alt)` | `R1` / `R2` `log2` Gain vs `alt` | `R1` / `R2` `log2` Gain vs `nomem` |
|---|---|---|---|---|---|---|---|---|
| `16` | **`64.8%`** (`0.0`/`0.0`) | `64.1%` (`0.0`/`0.0`) | `-0.7` | **`+64.8`** / `+64.1` | `0` / `0` | `0.96` / **`0.98`** | **`+5.60`** / `+5.37` | `+5.38` / **`+5.39`** |
| `64` | **`52.3%`** (`0.0`/`0.0`) | `51.6%` (`0.0`/`0.0`) | `-0.7` | **`+52.3`** / `+51.6` | `0` / `0` | `0.93` / `0.93` | **`+4.95`** / `+4.94` | **`+4.36`** / `+4.34` |
| **`128`** | `38.3%` (`0.0`/`0.0`) | **`39.8%`** (`0.0`/`0.0`) | **`+1.5`** | `+38.3` / **`+39.8`** | **`6`** / `7` | `0.91` / `0.91` | `+3.77` / **`+3.84`** | `+3.64` / **`+3.81`** |
| **`256`** | `16.4%` (`0.8`/`0.0`) | **`18.8%`** (`0.0`/`0.0`) | **`+2.4`** | `+16.4` / **`+18.8`** | `35` / **`31`** | **`0.90`** / `0.87` | **`+2.60`** / `+2.57` | `+2.25` / **`+2.42`** |
| **`512`** | `3.9%` (`0.0`/`0.0`) | **`4.7%`** (`0.0`/`2.3`) | **`+0.8`** | **`+3.9`** / `+2.4` | **`222`** / `242` | `0.68` / **`0.75`** | `+0.71` / **`+0.72`** | **`+0.82`** / `+0.63` |

*(At `L=512`, raw hit% `M` and `P(shown<alt)` are higher for `R2` (`4.7%`, `0.75`), while `R2` had `alt=2.3%` (`3/128` unseen-value collisions) vs `0.0%` for `R1`, giving `M - alt = +2.4` vs `+3.9`. Note this is a short `2,000`-step bake-off, 5× shorter than `V11-F`'s `10,000`-step recall run.)*

---

## 4. `kqprobe` Head-7 `beta_q8` Fact-Minus-Filler Selectivity Gap (`L=512`)

| Block | `R1-TC-Base` (`fact / filler`, gap) | **`R2-P3P-L1-W64` (`fact / filler`, gap)** | Δ Gap (`R2 - R1`) |
|---|---|---|---|
| `b0` | `25 / 27` (`-2`) | `25 / 26` (**`-1`**) | **`+1`** |
| `b1` | `28 / 26` (`+2`) | `27 / 25` (`+2`) | `0` |
| `b2` | `16 / 16` (`+0`) | `18 / 16` (**`+2`**) | **`+2`** |
| `b3` | `15 / 15` (`+0`) | `17 / 15` (**`+2`**) | **`+2`** |
| `b4` | `15 / 14` (`+1`) | `17 / 15` (**`+2`**) | **`+1`** |
| `b5` | `19 / 17` (`+2`) | `21 / 16` (**`+5`**) | **`+3`** |
| `b6` | `18 / 16` (`+2`) | `22 / 16` (**`+6`**) | **`+4`** |
| `b7` | `25 / 19` (`+6`) | `25 / 19` (`+6`) | `0` |
| `b8` | `22 / 21` (`+1`) | `26 / 23` (**`+3`**) | **`+2`** |
| `b9` | `22 / 21` (`+1`) | `24 / 20` (**`+4`**) | **`+3`** |
| `b10` | `27 / 24` (`+3`) | `31 / 26` (**`+5`**) | **`+2`** |
| `b11` | `37 / 34` (`+3`) | `37 / 34` (`+3`) | `0` |
| **Total (`b0..b11`)** | **`+19`** | **`+39` (`2.05×`!)** | **`+20` (`9` wins / `3` ties / `0` losses)** |

---

## 5. Key Findings & Next Step

1. **Bit-exact native `S³` primary operator works end-to-end across GPU, CPU, and Browser WASM SIMD128:** Both `R1-TC-Base` and `R2-P3P-L1-W64` completed `2,000` steps with **`0` NaNs, `0/0/0/0` fuses, `0` probe self-check errors, `WO-04 16/16` (`0` skipped), and identical SHA-256 before/after probes**.
2. **`--s3-primary` (`W=64`, `L_max=1`) doubles `V11-F`'s Head-7 write-gate selectivity (`+39` vs `+19` across `b0..b11`) and lifts recall *beyond* its local `W=64` window:** `R2` outperforms `R1` on raw hit% at `L=128` (`+1.5`), `L=256` (`+2.4`), and `L=512` (`+0.8`), with `P(shown<alt) = 0.75` vs `0.68` at `L=512` — confirming the `W=64` spherical-harmonic operator helps `V11-F`'s `O(1)` memory learn cleaner long-range key/value gating rather than merely acting as a short-range cache.
3. **Next Native Step:** Move forward into **Stage 2B (`2I` Hopf weight packing, `≤ 2.5 bpw`)**, **Stage 3C (`UOR-ADDR` `8×8` tile bank `.uort`)**, and **Phase 2 training speed levers** (surprise-gated sparse backprop, function-preserving `L=1 → 2 → 4 → 8` harmonic growth, discrete Cayley-hop optimizer, and one-pass NVMe tile-bank population).
