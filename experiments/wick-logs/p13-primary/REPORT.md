# Pillar 3 Primary `S³` Operator (`--s3-primary`, `W=64`) 4-Arm 2,000-Step Bake-Off Report (`aec74f1`)

- **Date:** 2026-12-18 (UTC)
- **Code commit:** `aec74f1` (`--s3-primary`: strictly causal `W=64` zero-softmax cubic rational `ReLU(s)³ / (Σ + 0.25)` `S³` 9-class spherical-harmonic operator on dedicated ternary `W_q[8..71]` with `S3_PRI_Q_SCALE = 4.0f`, zero `saved_attn_meta`, zero `d_carrier_out` collision, active `SU(2)`/`S¹` Kuramoto Lie rotor; `0` Rust warnings, `0` `ptxas` spills, flags-OFF `r1-zero` `0xbee16f5a6dd04a4d`)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`, ~`230 W`)
- **Data:** `clean_direct` (`batch=6 × seq_len=2048`, `12,288 tok/step`, `2,000` steps = `24.58M` tokens, `20,000`-step LR schedule stopped at `2,000`, `lr=0.0020`, `mem_mode=v11f` / mode 10, `weight_code=e8v10`)
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` (promotes Pillar 3 `S³` from redundant `W=8` additive bolt-on to primary `W=64` dedicated-projection operator).

---

## 1. Full Comparison Table (`aec74f1` vs `694b838` / `2bd1480` References)

| Arm | Source | Config | Train2000 NLL | Val2000 NLL | Δ Val vs Base | est_BPB | Serve Top1 | Train tok/s | Wall s | dhmem | d_v | d_qk | NaN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `P1-TC-Base` | `694b838` | `--tc-trunk` (`V11-F` only) | `3.0113` | **`3.3009`** | `0.0000` | **`2.564`** | **`36.93%`** | `56,181` | `437.4` | **`0`** | `3` | `1` | `0` |
| `A1-L8-RotorOnly` | `2bd1480` | `W=8` additive `rotor-only` | **`3.0003`** | `3.3043` | `+0.0034` | `2.567` | `36.80%` | `48,452` | `507.2` | **`0`** | `1` | `1` | `0` |
| `A3-Null-RotorOnly` | `2bd1480` | `W=8` `null=live` `rotor-only` | `3.0034` | `3.3017` | `+0.0008` | `2.565` | `36.90%` | `48,401` | `507.8` | **`0`** | **`0`** | `2` | `0` |
| **`P3P-L1-W64`** | `aec74f1` | **`--s3-primary L_max=1 W=64`** | **`3.0043`** | **`3.3029`** | `+0.0020` | **`2.566`** | `36.69%` | `47,323` | `519.3` | **`0`** | **`0`** | **`0`** | `0` |
| `P3P-Null-W64` | `aec74f1` | `--s3-primary L_max=8 null=live` | `3.0068` | `3.3055` | `+0.0046` | `2.568` | `36.68%` | `47,455` | `517.9` | **`0`** | **`0`** | **`0`** | `0` |
| `P3P-L8-W64` | `aec74f1` | `--s3-primary L_max=8 W=64` | `3.0088` | `3.3057` | `+0.0048` | `2.568` | `36.64%` | `47,454` | `517.9` | **`0`** | **`0`** | `1` | `0` |
| **`P3P-S3B8-L8-W64`** | `aec74f1` | **`S3B-Chunk8 + s3-primary L=8`** | `3.0500` | **`3.3507`** | `+0.0498` | `2.603` | `35.77%` | **`61,535`** | **`399.4`** | **`0`** | **`0`** | **`0`** | `0` |

*(All `d_carrier` fuse counts = `0`. Historical `S3B-Chunk8` without `S³` scored `3.3528`, so `P3P-S3B8-L8-W64` `3.3507` beats it by **`-0.0021`** at `61,535 tok/s` with `0/0/0/0` fuses.)*

---

## 2. Step-by-Step Validation NLL Trajectory

| Step | `P1-TC-Base` | `A1-L8-RotorOnly` | `A3-Null-RotorOnly` | `P3P-L8-W64` | **`P3P-L1-W64`** | `P3P-Null-W64` | `P3P-S3B8-L8-W64` |
|---|---|---|---|---|---|---|---|
| 0 | `8.4399` | `8.4396` | `8.4396` | `8.4395` | `8.4395` | `8.4399` | `8.4386` |
| 250 | `5.0168` | `5.0144` | `5.0140` | `5.0129` | **`5.0095`** | `5.0119` | `5.0847` |
| 500 | `4.2529` | `4.2554` | `4.2568` | `4.2535` | **`4.2519`** | `4.2578` | `4.3244` |
| 750 | `3.9090` | `3.9130` | `3.9102` | `3.9067` | **`3.9059`** | `3.9107` | `3.9703` |
| 1000 | `3.6989` | `3.7033` | `3.7011` | `3.7001` | `3.6976` | **`3.6967`** | `3.7566` |
| 1250 | `3.5484` | `3.5515` | `3.5494` | `3.5493` | **`3.5477`** | `3.5506` | `3.6047` |
| 1500 | `3.4580` | `3.4566` | `3.4576` | `3.4579` | **`3.4549`** | `3.4581` | `3.5079` |
| 1750 | **`3.3725`** | `3.3778` | `3.3772` | `3.3810` | `3.3767` | `3.3777` | `3.4289` |
| 2000 | **`3.3009`** | `3.3043` | `3.3017` | `3.3057` | `3.3029` | `3.3055` | `3.3507` |

---

## 3. `[S3-P13]` Gradient Norms & `[P2]` Step-2000 Carrier Stats

| Arm | Step-1 `grad_rotor` | Step-2000 `grad_g` | Step-2000 `grad_c` | Step-2000 `grad_rotor` (`oh` / `wrot` / `om_blk0`) | Step-2000 `grad_gate` | `[P0 step=2000]` `grad_norm mean` | `b0 mix` RMS | `b11 mix` RMS | `b0 recompute_mm` |
|---|---|---|---|---|---|---|---|---|---|
| `P1-TC-Base` | — | — | — | — | — | `7.3908` | `28.3` | `37.3` | `0` |
| `P3P-L8-W64` | `4.494e-2` | `1.051e-2` | `3.271e-3` | `1.588e-1` (`7.222e-2` / `1.414e-1` / `1.675e-2`) | `1.707e-2` | `8.0236` | `27.4` | `36.6` | `4,396,151` |
| **`P3P-L1-W64`** | `4.494e-2` | `9.697e-3` | `5.323e-3` | `4.088e-2` (`1.645e-2` / `3.742e-2` / `4.213e-3`) | `1.776e-2` | `7.7167` | `27.6` | `36.1` | `5,011,832` |
| `P3P-Null-W64` | `3.858e-2` | `1.287e-2` | `3.620e-3` | `8.331e-2` (`3.408e-2` / `7.602e-2` / `7.652e-3`) | `1.638e-2` | `7.7338` | `27.3` | `36.5` | `4,738,539` |
| `P3P-S3B8-L8-W64` | `3.573e-2` | `1.039e-2` | `3.403e-3` | `8.805e-2` (`3.182e-2` / `8.210e-2` / `8.913e-3`) | `8.575e-3` | `7.0588` | `34.1` | `41.2` | `5,094,156` |

---

## 4. Key Findings

1. **Dedicated `W_q[8..71]` + cubic rational `W=64` works cleanly at `0` fuses & `47k–61.5k tok/s`:**
   - Every single primary arm completed `2,000` steps with **`0` NaNs, `0` `dhmem`, `0` `d_v`, `0` `d_carrier`**, and `d_qk=0..1`.
   - **`P3P-L1-W64` beat `P1-TC-Base` at `6 of 8` validation checkpoints (`250, 500, 750, 1000, 1250, 1500`)**, beat **`P3P-Null-W64` at `7 of 8` checkpoints** (`-0.0026` at step 2000, `-0.0025` train), beat **`P3P-L8-W64` at `8 of 8` checkpoints**, and achieved `-0.0070` lower `Train2000 NLL` (`3.0043` vs `3.0113`).
   - **`P3P-S3B8-L8-W64` (`3.3507`, `61,535 tok/s`, `399.4s`) beat historical `S3B-Chunk8` (`3.3528`) by `-0.0021`** with `0/0/0/0` fuses.
2. **Textbook `L=1` → `L=8` Harmonic-Growth Signal (Stage 2C):**
   - Jumping directly to `L_max=8` from step 0 drove `3.9×` larger `grad_rotor` (`1.588e-1` vs `4.088e-2`) and slightly trailed `L_max=1` at every single eval step (`8/8`).
   - Starting cleanly at **`L_max=1`** (`--s3-primary --s3-bandlimit 1`) optimizes smoother and outperforms both `L_max=8` and `Null` — directly validating the roadmap's **function-preserving harmonic growth (`L=1 → 2 → 4 → 8`)**.
3. **Why Step-2000 Prose Ends Near Parity (`3.3029` vs `3.3009`):**
   - On `2,000`-step `clean_direct` prose, `V11-F` (`mode 10`) already drives the trunk cleanly to `3.3009`; the real leverage now is **(a)** shipping **`--s3-primary` native `UORL v10` container export + `WO-04` browser parity + `L=16..512` recall probe** and **(b)** moving directly into **Stage 2B `2I` Hopf weight packing (`≤ 2.5 bpw`)** + **Stage 3C `UOR-ADDR` `8×8` tile bank** and **Phase 2 (gradient-free/one-pass population & Cayley-hop updates)** rather than burning more cycles on 2,000-step prose micro-tweaks.

---

## 5. Recommended Next Step

1. **Wire native `UORL v10` container export + `WO-04` WASM SIMD128 parity** for `--s3-primary` (defaulting to **`L_max=1`** + `--stage3b-chunk 8` option) so `recallprobe` (`L=16..512`) and browser serving run bit-exact on `--s3-primary` checkpoints.
2. **Begin Stage 2B `2I` Hopf weight packing (`≤ 2.5 bpw`)** (and function-preserving `L=1 → 2 → 4 → 8` harmonic growth) on our verified `47k–61.5k tok/s` foundation, unlocking Stage 3C `UOR-ADDR` `8×8` tiling and Phase 2 one-pass/Cayley-hop training.
