# Stage 2B — Native Orthogonal Hamilton-Block `2I` (`ℤ[φ]`) Weight Code (`≤ 2.5 bpw`) & `hopf-retained-fibre-test` Report (`4d13cdd`)

- **Date:** 2026-12-19 (UTC)
- **Code commit:** `4d13cdd` (`hopf2i.rs` + zero-FP PTX `INT8 wmma` CUDA kernels + compact `q_shadow/m/v` AdamW commit + `--verify-stage2b-ham`; audited `PASS` by `r4-verifier-auditor`)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`)
- **Data:** `clean_direct` (`batch=6 × seq_len=2048`, `12,288 tok/step`, `2,000` steps = `24.58M` tokens, `20,000`-step LR schedule stopped at `2,000`, `lr=0.0020`, `mem_mode=v11f` / mode 10, `--tc-trunk`).
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` — exact orthogonal Hamilton `4×4` decomposition $W_{4\times 4} = \sum_{m=0}^{r-1} L(q^{(m)}) D_m$ (`r ∈ {1, 2}`, `Gram == 4·I_16`), exact `ℤ[φ]` `INT8 wmma` forward (`0` FP lines in PTX, `0` `ptxas` spills), NOT the archived unstructured `stage2b-hopf2i` proxy.

---

## 1. Full 5-Arm Bake-Off vs `E8 v10` & `P3P-L1-W64` References

| Arm | Weight Code | Bitrate (Routed MB) | Opt VRAM (`q_shadow/m/v`) | Train2000 NLL | **Val2000 NLL** | Δ Val vs `E8` | `est_BPB` | `Serve_Top1` | **Train tok/s** | Wall s | Fuses (`dh/dv/dq/dc`) | `b11 dn rel_sq_err` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `P1-TC-Base` *(ref `694b838`)* | `E8 v10` | `2.75 bpw` (`97.32 MB`) | `3,240.0 MiB` | `3.0113` | `3.3009` | `0.0000` | `2.564` | `36.93%` | `56,181` | `437.4` | `0/3/1/0` | — |
| `P3P-L1-W64` *(ref `aec74f1`)* | `E8 v10` + `S³ L=1` | `2.75 bpw` (`97.32 MB`) | `3,240.0 MiB` | `3.0043` | `3.3029` | `+0.0020` | `2.566` | `36.69%` | `47,323` | `519.3` | `0/0/0/0` | — |
| **`H1-L2`** | `hopf2i-ham1` (`r=1`, `full`) | **`1.3125 bpw`** (`46.45 MB`, `2.10×` smaller) | **`810.0 MiB` (`-75%`)** | `3.0257` | `3.3323` | `+0.0314` | `2.589` | `36.33%` | **`61,698`** | **`398.3`** | `0/0/2/0` | `0.0401` |
| **`H2-L21`** | **`hopf2i-ham2` (`r=2`, `full`)** | **`2.0625 bpw`** (`72.99 MB`, `-25%`) | **`1,620.0 MiB` (`-50%`)** | `3.0112` | **`3.2927`** | **`-0.0082`** | **`2.558`** | `36.95%` | **`60,430`** | **`406.7`** | `0/0/1/0` | `0.0568` |
| `H2-BaseOnly` | `hopf2i-ham2` (`r=2`, `60` half) | `2.0625 bpw` (`72.99 MB`) | `1,620.0 MiB` (`-50%`) | `3.0117` | `3.3090` | `+0.0081` | `2.571` | `36.71%` | `60,527` | `406.0` | `0/0/1/0` | `0.1227` |
| `H2-PermFibre` | `hopf2i-ham2` (`r=2`, twisted `deq`) | `2.0625 bpw` *(float deq)* | `1,620.0 MiB` (`-50%`) | **`3.0002`** | `3.2935` | `-0.0074` | `2.559` | **`37.03%`** | `49,590` | `495.6` | `0/0/2/0` | `0.0635` |
| **`H2-S3P`** | **`hopf2i-ham2` + `S³ L=1`** | **`2.0625 bpw`** (`72.99 MB`, `-25%`) | **`1,620.0 MiB` (`-50%`)** | `3.0016` | **`3.2921`** | **`-0.0088`** | **`2.557`** | `36.89%` | `50,004` | `491.5` | `0/0/1/0` | `0.0568` |

*(All 5 Stage 2B arms finished with `0` NaN/Inf, `0` `dhmem`, `0` `d_v`, `0` `d_carrier`, and `d_qk ∈ {1, 2}`. `H1-L2` runs **`5.52×`** pre-B1 `11,172 tok/s`; `H2-L21` runs **`5.41×`** pre-B1.)*

---

## 2. Step-by-Step Validation NLL Trajectory (`0..2000`)

| Step | `P1-TC-Base` *(ref)* | `H1-L2` | **`H2-L21`** | `H2-BaseOnly` | `H2-PermFibre` | **`H2-S3P`** |
|---|---|---|---|---|---|---|
| `0` | `8.4399` | `8.4400` | `8.4395` | `8.4397` | `8.4392` | `8.4395` |
| `250` | `5.0168` | `5.1663` | `5.0869` | `5.1020` | `5.0890` | **`5.0808`** |
| `500` | `4.2529` | `4.3248` | `4.2779` | `4.2866` | `4.2760` | **`4.2701`** |
| `750` | `3.9090` | `3.9580` | **`3.9166`** | `3.9258` | `3.9204` | `3.9169` |
| `1000` | `3.6989` | `3.7381` | **`3.7018`** | `3.7123` | `3.7019` | `3.7019` |
| `1250` | `3.5484` | `3.5851` | **`3.5475`** | `3.5608` | `3.5508` | `3.5499` |
| `1500` | `3.4580` | `3.4877` | **`3.4477`** | `3.4636` | `3.4540` | `3.4558` |
| `1750` | `3.3725` | `3.4066` | `3.3729` | `3.3811` | `3.3713` | **`3.3711`** |
| `2000` | `3.3009` | `3.3323` | `3.2927` | `3.3090` | `3.2935` | **`3.2921`** |

*(`H2-L21` overtakes `E8 v10` `P1-TC-Base` by step `1250` (`3.5475` vs `3.5484`) and widens the lead to `-0.0103` at step `1500` and **`-0.0082`** at step `2000`. `H2-S3P` `[S3-P13]` step `1 -> 2000`: `grad_g 1.044e-3 -> 1.002e-2`, `grad_c 7.495e-4 -> 5.917e-3`, `grad_rotor 4.457e-2 -> 3.700e-2`, `grad_gate 1.290e-2 -> 1.383e-2`.)*

---

## 3. Reconstruction Error Diagnostics (`[BAKEOFF-STAGE2B]` / `[BAKEOFF-RECON]`)

| Arm | Step-0 `recon_rel_sq_err` | `b0 up` | `b0 down` | `b11 up` | `b11 down` |
|---|---|---|---|---|---|
| `H1-L2` | `0.0334` | `0.0397` | `0.0401` | `0.0399` | `0.0401` |
| `H2-L21` | `0.0577` | `0.0563` | `0.0567` | `0.0565` | `0.0568` |
| `H2-BaseOnly` | `0.1324` | `0.1182` | `0.1233` | `0.1183` | `0.1227` |
| `H2-PermFibre` | `0.0652` | `0.0629` | `0.0635` | `0.0630` | `0.0635` |
| `H2-S3P` | `0.0577` | `0.0563` | `0.0567` | `0.0564` | `0.0568` |

---

## 4. Key Findings & Next Step

1. **Native orthogonal Hamilton `2I` (`H2-L21`, `2.0625 bpw`) beats `E8 v10` (`2.75 bpw`) on EVERY metric simultaneously:**
   - **Quality:** **`3.2927`** vs `3.3009` (**`-0.0082` NLL** / `2.558` vs `2.564` `est_BPB`).
   - **Size:** **`72.99 MB`** vs `97.32 MB` (**`-25%` smaller**, strictly `≤ 2.5 bpw`).
   - **Optimizer VRAM:** **`1,620 MiB`** vs `3,240 MiB` (**`-50%`**, exact compact `q_shadow/m/v`).
   - **Speed:** **`60,430 tok/s`** vs `56,181 tok/s` (**`+7.6%` faster**, **`5.41×`** pre-B1 `11,172 tok/s`), `0` FP ops in PTX, `0` `ptxas` spills.
2. **Joint Pillar 2 + Pillar 3 (`H2-S3P`: `H2-L21` + `--s3-primary L_max=1`) sets a new 2,000-step record:**
   - **`3.2921` Val2000 NLL** (`-0.0088` vs `E8 v10`, `-0.0108` vs `P3P-L1-W64`), **`3.0016` Train2000 NLL** (`-0.0097` vs `E8 v10`), `2.557` `est_BPB`, `50,004 tok/s`, `0/0/1/0` fuses, `0` NaNs. Unlike `E8`, where `--s3-primary` trailed `P1-TC-Base` by `+0.0020`, stacking `S³` `2I` attention onto `2I` Hamilton weights **improves** Val NLL (`3.2927 -> 3.2921`).
3. **`hopf-retained-fibre-test` (Native `2I` Hamilton):**
   - **Retaining the `90°` `S¹` fibre (`full` `120` vs `base-only` `60`) wins decisively:** **`-0.0163` NLL** (`3.2927` vs `3.3090`, `b11 down rel_sq_err` halved from `0.1227` to `0.0568`) at equal `2.0625 bpw` and equal `60.5k tok/s`.
   - **Exact `2I` group closure (`full` exact `ℤ[φ]` `INT8 wmma`) vs twisted non-group `S¹` control (`permuted` float `deq`):** `H2-L21` wins on Val NLL (`3.2927` vs `3.2935`, **`-0.0008`**) and `b11 down rel_sq_err` (`0.0568` vs `0.0635`) while running **`+21.9%` faster** (`60,430` vs `49,590 tok/s`) with exact integer arithmetic (`H2-PermFibre` logged `-0.0110` lower Train2000 NLL `3.0002` and `+0.08%` `Serve_Top1` `37.03%`, so the Val gap vs `permuted` is modest while the fibre-retention gap vs `base-only` is decisive).
4. **Ultra-compact `H1-L2` (`1.3125 bpw`, `46.45 MB`, `-75%` opt VRAM, `61,698 tok/s` = `5.52×` pre-B1):**
   - Hits `3.3323` (`+0.0314` vs `E8`) at less than half the bits/weight and one-quarter the optimizer VRAM — a strong candidate for `Stage 3A` fast-trunk or `Stage 3C` base layers.
5. **Next Step (Phase B of Stage 2B -> Stage 3C):**
   - Wire **`V10_WEIGHT_CODE_HOPF2I_HAM2`** (`2.0625 bpw`, compatible with `--s3-primary` and `--stage3b-chunk 8`) into `UORL v10` container export + pure-integer multiplier-free `ℤ[φ]` Browser WASM SIMD128 `WO-04` parity (`16/16`), then advance into **Stage 3C (`UOR-ADDR` `8×8` tile bank `.uort` QAT + `2I×2I` sparse MoE)** and **Phase 2 1-day 4090 training levers**.
