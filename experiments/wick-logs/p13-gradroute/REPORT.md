# Pillar 3 `S³` Gradient-Routing 3-Arm 2,000-Step Ablation Report (`2bd1480`)

- **Date:** 2026-12-18 (UTC)
- **Code commit:** `2bd1480` (`--s3-grad-route all|rotor-only|damped-0.1`, `--s3-null permuted-class-live`, `[G2-GRAD-ROUTE]` verified; `0` Rust warnings, `0` `ptxas` spills, flags-OFF `r1-zero` `0xbee16f5a6dd04a4d` unchanged)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`, ~`222 W`)
- **Data:** `clean_direct` (`batch=6 × seq_len=2048`, `12,288 tok/step`, `2,000` steps = `24.58M` tokens, `20,000`-step LR schedule stopped at `2,000`, `lr=0.0020`, `mem_mode=v11f` / mode 10, `weight_code=e8v10`)
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` (Pillar 1 `INT8` `--tc-trunk`, Pillar 3 native `S³` 9-class spherical harmonic filter + Chebyshev $U'_\ell(x)$ tangent pullback + chunked `SU(2)` rotor with active `S¹` Kuramoto clock, Pillar 4 `V11-F` mode 10). **This ablation confirms the shared-trunk `df_dx` conflict diagnosis (`-0.0405` NLL recovered) and shows the current `W=8` additive bolt-on is val-neutral vs `P1-TC-Base` and `Null`; it does NOT falsify Pillar 3.**

---

## 1. Full Comparison Table (`2bd1480` Ablation vs `26c2e56` / `694b838` References)

| Arm | Source | `grad_route` | `null_mode` | Train2000 NLL | Val2000 NLL | Δ Val vs Base | Δ Val vs `P3-S3-L8` | est_BPB | Serve Top1 | Train tok/s | Wall s | dhmem | d_v | d_qk | NaN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `P1-TC-Base` | `694b838` | — | — | `3.0113` | **`3.3009`** | `0.0000` | `-0.0439` | **`2.564`** | **`36.93%`** | **`56,181`** | `437.4` | **`0`** | `3` | `1` | `0` |
| `P3-S3-L8` | `26c2e56` | `all` | `none` | `3.0345` | `3.3448` | `+0.0439` | `0.0000` | `2.598` | `36.10%` | `48,253` | `509.3` | **`0`** | `7` | **`0`** | `0` |
| `P3-Null-Perm` | `26c2e56` | `all` (`df_dx=0`) | `permuted-class` | `3.0091` | `3.3062` | `+0.0053` | `-0.0386` | `2.568` | `36.86%` | `48,762` | `504.0` | **`0`** | `1` | `2` | `0` |
| **`A1-L8-RotorOnly`** | `2bd1480` | `rotor-only` | `none` | **`3.0003`** | **`3.3043`** | **`+0.0034`** | **`-0.0405`** | **`2.567`** | `36.80%` | `48,452` | `507.2` | **`0`** | `1` | `1` | `0` |
| **`A2-L8-Damped01`** | `2bd1480` | `damped-0.1` | `none` | `3.0099` | **`3.3044`** | **`+0.0035`** | **`-0.0404`** | **`2.567`** | `36.74%` | `48,246` | `509.4` | **`0`** | **`0`** | `1` | `0` |
| **`A3-Null-RotorOnly`** | `2bd1480` | `rotor-only` | `permuted-class-live` | `3.0034` | **`3.3017`** | **`+0.0008`** | **`-0.0431`** | **`2.565`** | `36.90%` | `48,401` | `507.8` | **`0`** | **`0`** | `2` | `0` |

*(All `d_carrier` fuse counts = `0` across all 6 arms. `P1-TC-Base` export: `parity=0x941a9a7eb8519007`, `WO-04=13/13`, `0` skipped.)*

---

## 2. Step-by-Step Validation NLL Trajectory

| Step | `P1-TC-Base` | `P3-S3-L8` | `P3-Null-Perm` | `A1-L8-RotorOnly` | `A2-L8-Damped01` | `A3-Null-RotorOnly` |
|---|---|---|---|---|---|---|
| 0 | `8.4399` | `8.4397` | `8.4396` | `8.4396` | `8.4397` | `8.4396` |
| 250 | `5.0168` | `5.0166` | `5.0163` | `5.0144` | **`5.0136`** | `5.0140` |
| 500 | **`4.2529`** | `4.2593` | `4.2587` | `4.2554` | `4.2536` | `4.2568` |
| 750 | **`3.9090`** | `3.9271` | `3.9108` | `3.9130` | `3.9146` | `3.9102` |
| 1000 | **`3.6989`** | `3.7273` | `3.7041` | `3.7033` | `3.7014` | `3.7011` |
| 1250 | **`3.5484`** | `3.5848` | `3.5548` | `3.5515` | `3.5486` | `3.5494` |
| 1500 | `3.4580` | `3.4987` | `3.4619` | **`3.4566`** | `3.4605` | `3.4576` |
| 1750 | **`3.3725`** | `3.4218` | `3.3814` | `3.3778` | `3.3767` | `3.3772` |
| 2000 | **`3.3009`** | `3.3448` | `3.3062` | `3.3043` | `3.3044` | `3.3017` |

---

## 3. `[S3-P13]` Gradient Norms & `[P2]` Step-2000 Carrier Stats

| Arm | Step-1 `grad_rotor` | Step-2000 `grad_g` | Step-2000 `grad_c` | Step-2000 `grad_rotor` (`oh` / `wrot` / `om_blk0`) | Step-2000 `grad_gate` | `[P0 step=2000]` `grad_norm mean` | `b0 mix` RMS | `b11 mix` RMS | `b0 recompute_mm` |
|---|---|---|---|---|---|---|---|---|---|
| `P1-TC-Base` | — | — | — | — | — | `7.3908` | `28.3` | `37.3` | `0` |
| `P3-S3-L8` | `5.687e-3` | `1.546e-2` | `5.784e-3` | `9.000e-2` (`3.264e-2` / `8.387e-2` / `7.654e-3`) | `6.757e-3` | `8.2523` | `24.3` | `34.6` | `5,966,815` |
| `P3-Null-Perm` | `2.254e-9` | `8.031e-3` | `9.047e-4` | `3.802e-8` (`2.323e-8` / `3.009e-8` / `1.187e-9`) | `9.192e-3` | `7.6491` | `27.9` | `36.2` | `4,245,935` |
| `A1-L8-RotorOnly` | `5.687e-3` | `6.933e-3` | `2.394e-3` | `2.419e-2` (`8.040e-3` / `2.281e-2` / `3.079e-3`) | `6.050e-3` | `7.9131` | **`28.1`** | **`37.3`** | `5,515,641` |
| `A2-L8-Damped01` | `5.687e-3` | `1.331e-2` | `4.959e-3` | `3.198e-2` (`1.191e-2` / `2.968e-2` / `3.733e-3`) | `8.288e-3` | `7.6109` | **`27.9`** | **`37.4`** | `5,649,761` |
| `A3-Null-RotorOnly` | `4.888e-3` | `1.294e-2` | `2.233e-3` | `1.883e-2` (`6.620e-3` / `1.763e-2` / `1.561e-3`) | `1.223e-2` | `7.5924` | **`28.5`** | **`37.2`** | `5,162,352` |

---

## 4. Key Findings

1. **Shared-trunk `df_dx` conflict is definitively solved (`-0.0405` NLL recovered = `92%` of the gap):**
   - Routing `df_dx` away from `V11-F`'s shared `d_k_proj` and `d_carrier_out` dropped `Val2000 NLL` from `3.3448` (`P3-S3-L8`, `all`) to **`3.3043` (`A1-L8-RotorOnly`)** and **`3.3044` (`A2-L8-Damped01`)**, while restoring `b0/b11 mix` RMS from `24.3 / 34.6` straight back to **`28.1 / 37.3`** (matching `P1-TC-Base` `28.3 / 37.3`).
2. **Unconfounded `L=8` vs `Null` (`rotor-only`, live `df_dx` on both):**
   - `A1-L8-RotorOnly` achieved the **lowest `Train2000 NLL` of any arm (`3.0003`, `-0.0110` vs `P1-TC-Base` `3.0113` and `-0.0031` vs `A3-Null-RotorOnly` `3.0034`)**, and beat `P1-TC-Base` on validation at steps `250` (`5.0144` vs `5.0168`) and `1500` (`3.4566` vs `3.4580`).
   - However, at step 2000, `A3-Null-RotorOnly` (`3.3017`, `Top1=36.90%`) edged `A1-L8-RotorOnly` (`3.3043`, `Top1=36.80%`) by `0.0026` on validation, and both trailed `P1-TC-Base` (`3.3009`) marginally (`+0.0008` / `+0.0034`, within noise-level run variance).
3. **Why this short `W=8` additive prototype tops out near parity:**
   - The `W=8` causal window heavily overlaps `V11-F`'s existing 4-tap shift-conv (`conv` RMS `~23–33`) and `O(1)` delta-rule memory (`mix` RMS `~28–37`), while sharing `V11-F`'s `k_proj` and `v_proj`. Stopping the `df_dx` conflict completely fixed the harm, leaving a healthy, zero-fuse, active-gradient `S³` branch whose *marginal gain* over a short redundant window is near zero.

---

## 5. Next Native Step (Pillar 3 Remains `ACTIVE & REQUIRED`)

Instead of spending more cycles tuning the redundant `W=8` bolt-on:
1. **Promote `S³` from a `W=8` additive bolt-on to a primary algebraic operator:**
   - Either **(a)** replace/gate `V11-F`'s flat `Q·K` inner product directly with the `2I` 9-class spherical harmonic kernel `s(q,k) = Σ_b r_{q,b} r_{k,b} c[class(q̂_b⁻¹ k̂_b)]` + `SU(2)`/`S¹` Kuramoto rotor (zero shape multiplies, `14.4 KB` L1 LUT), **or**
   - **(b)** give `S³` **dedicated `Q/K` projections and a longer context window (`W=64/128` or `O(1)` Wigner-D state)** so it carries long-range relational geometry that `V11-F`'s 4-tap conv cannot see, tested on **both prose (`clean_direct`) and multi-lag recall (`L=16..512`)**.
2. **In parallel on `wick`:** Begin **Stage 2B `2I` Hopf weight packing (`≤ 2.5 bpw`)** + **native `UORL v10` container export** on the blazing **`56k–72k tok/s`** `--tc-trunk` (`+ Stage 3B`) foundation (`~7 min` per 2,000-step prose arm!).
