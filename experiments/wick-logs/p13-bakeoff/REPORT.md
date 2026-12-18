# Pillar 1 + Pillar 3 Native 5-Arm 2,000-Step Bake-Off Report (`26c2e56`)

- **Date:** 2026-12-18 (UTC)
- **Code commits:** `694b838` (`P1-TC-Base` run + initial P1/P3 kernels) and `26c2e56` (Q8-real `1/256` backward `vf` fix + forward `[-512, 512]` `delta` clamp + `[G2-ATTN-LIVE]` Q8 `|delta_Q8|` guard)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`, ~`218–226 W`, ~`55°C`, `30%` fan)
- **Data:** `clean_direct` (`batch=6 × seq_len=2048`, `12,288 tok/step`, `2,000` steps = `24.58M` tokens, `20,000`-step LR schedule stopped at `2,000`, `lr=0.0020`, `mem_mode=v11f` / mode 10, `weight_code=e8v10`)
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` (Pillar 1 `SM 8.9` `bmma`/`INT8` `--tc-trunk`, Pillar 3 `S³` 9-class spherical harmonic filter + Chebyshev $U'_\ell(x)$ tangent pullback + chunked `SU(2)` rotor with active `S¹` Kuramoto coupling, Pillar 4 `V11-F` + Stage 3B temporal `R4-on-R4`). **This additive-on-V11-F prototype result does NOT falsify Pillar 3; it isolates an exact shared-trunk `df_dx` gradient conflict to ablate next.**

---

## 1. Clean 5-Arm 2,000-Step Results (`26c2e56`, `REUSE_BASE=1`)

| Arm | Flags | Val2000 NLL | Δ vs Base | est_BPB | Serve Top1 | Train tok/s | Wall s | dhmem | d_v | d_qk | d_carrier | NaN | Extra |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`P1-TC-Base`** | `--tc-trunk` | **`3.3009`** | `0.0000` | **`2.564`** | **`36.93%`** | **`56,181`** | `437.4` | **`0`** | `3` | `1` | `0` | `0` | `parity=0x941a9a7eb8519007`, `WO-04=13/13` (`0` skip) |
| `P3-S3-L8` | `--s3-harmonics-native --s3-bandlimit 8 --tc-trunk` | `3.3448` | `+0.0439` | `2.598` | `36.10%` | `48,253` | `509.3` | **`0`** | `7` | **`0`** | `0` | `0` | `grad_rotor: 5.687e-3 → 9.000e-2` |
| `P3-S3-L1` | `--s3-harmonics-native --s3-bandlimit 1 --tc-trunk` | `3.3417` | `+0.0408` | `2.596` | `36.22%` | `48,301` | `508.8` | **`0`** | `5` | **`0`** | `0` | `0` | `grad_rotor: 5.687e-3 → 8.364e-2` |
| `P3-Null-Perm` | `--s3-harmonics-native --s3-bandlimit 8 --s3-null permuted-class --tc-trunk` | `3.3062` | `+0.0053` | `2.568` | `36.86%` | `48,762` | `504.0` | **`0`** | `1` | `2` | `0` | `0` | `df_dx=0.0f` (`grad_rotor: 2.254e-9 → 3.802e-8`) |
| `P3-S3B8-L8` | `--stage3b-chunk 8 --s3-harmonics-native --s3-bandlimit 8 --tc-trunk` | `3.3906` | `+0.0897` | `2.634` | `35.16%` | **`62,426`** | **`393.7`** | **`0`** | **`0`** | **`0`** | `0` | `0` | `grad_rotor: 4.797e-3 → 1.023e-1` |

*(For reference: pre-B1 `main` ran at `11,172 tok/s` and `val=3.3008`; `P1-TC-Base` is **`5.03×` faster** at identical quality. Historical `S3B-Chunk8` without `S³` scored `3.3528`, so `P3-S3B8-L8` `3.3906` carries an almost identical **`+0.0378`** penalty.)*

---

## 2. Step-by-Step Validation NLL Trajectory

| Step | `P1-TC-Base` | `P3-S3-L8` | `P3-S3-L1` | `P3-Null-Perm` | `P3-S3B8-L8` |
|---|---|---|---|---|---|
| 0 | `8.4399` | `8.4397` | `8.4397` | `8.4396` | `8.4382` |
| 250 | `5.0168` | `5.0166` | `5.0167` | `5.0163` | `5.0859` |
| 500 | `4.2529` | `4.2593` | `4.2620` | `4.2587` | `4.3286` |
| 750 | `3.9090` | `3.9271` | `3.9263` | `3.9108` | `3.9903` |
| 1000 | `3.6989` | `3.7273` | `3.7266` | `3.7041` | `3.7795` |
| 1250 | `3.5484` | `3.5848` | `3.5827` | `3.5548` | `3.6369` |
| 1500 | `3.4580` | `3.4987` | `3.4939` | `3.4619` | `3.5452` |
| 1750 | `3.3725` | `3.4218` | `3.4129` | `3.3814` | `3.4672` |
| 2000 | **`3.3009`** | `3.3448` | `3.3417` | `3.3062` | `3.3906` |

---

## 3. Root-Cause Diagnosis of the `S³` vs `Null` Gap (`+0.0386` NLL)

1. **Both `L=8` and `L=1` start tied with `P1-TC-Base` at step 250 (`5.0166 / 5.0167` vs `5.0168`)**, then diverge monotonically after step 500 as `grad_rotor` grows `~133×` from step 100 (`6.762e-4`, step 1 was `5.687e-3`) to step 2000 (`9.000e-2` in `L8`).
2. **Exact confound & smoking gun:** In `s3_native_attn_bwd_kernel` (`uor_r4_p13_native.cu:2717`), `const float df_dx = (null_mode == 0) ? p13_cheb_u_deriv_sum(x, s_g, limit) : 0.0f;` disables the continuous Chebyshev tangent surrogate `df_dx` in `P3-Null-Perm`.
   - When `df_dx` is **OFF** (`P3-Null-Perm`): `grad_norm=7.6491`, `b0 mix` RMS stays `27.9` (vs Base `28.3`), `b0 recompute_mismatch=4,245,935`, and `Val2000 = 3.3062` (`+0.0053` vs Base).
   - When `df_dx` is **ON** (`P3-S3-L8` and `P3-S3-L1`): `grad_norm` rises to `8.2523 / 8.2049`, `b0 mix` RMS drops to `24.3 / 24.7`, `b0 recompute_mismatch` climbs to `5,966,815 / 5,979,208`, and `Val2000` worsens by **`+0.0386` (`L8`) / `+0.0355` (`L1`)** — and **`P3-S3B8-L8` (`3.3906`) worsens by `+0.0378`** vs historical `S3B-Chunk8` (`3.3528`).
3. **Not higher-degree harmonics:** `L=8` (`3.3448`) and `L=1` (`3.3417`) differ by only `0.0031`, so the `+0.036..+0.039` regression comes from the **shared leading `ℓ=1` `df_dx` surrogate pulling back into `V11-F`'s shared `d_k_proj` and `d_carrier_out` buffers** (or competing with `V11-F`'s `mode 10` key projection).
4. **Also note a pre-existing experimental confound:** Because `null_mode == 1` also zeroed `df_dx`, `P3-Null-Perm` did not isolate `permuted-class` separately from `df_dx=0`. Next ablations must separate those two knobs explicitly.

---

## 4. `[S3-P13]` Gradient Norms & `[P2]` Step-2000 Carrier Stats

| Arm | Step-1 `grad_rotor` | Step-2000 `grad_g` | Step-2000 `grad_c` | Step-2000 `grad_rotor` (`oh` / `wrot` / `om_blk0`) | Step-2000 `grad_gate` | `[P0 step=2000]` `grad_norm mean` | `b0 mix` RMS | `b11 mix` RMS | `b0 recompute_mm` |
|---|---|---|---|---|---|---|---|---|---|
| `P1-TC-Base` | — | — | — | — | — | `7.3908` | `28.3` | `37.3` | `0` |
| `P3-S3-L8` | `5.687e-3` | `1.546e-2` | `5.784e-3` | `9.000e-2` (`3.264e-2` / `8.387e-2` / `7.654e-3`) | `6.757e-3` | `8.2523` | `24.3` | `34.6` | `5,966,815` |
| `P3-S3-L1` | `5.687e-3` | `1.185e-2` | `5.355e-3` | `8.364e-2` (`2.757e-2` / `7.897e-2` / `6.179e-3`) | `7.350e-3` | `8.2049` | `24.7` | `35.7` | `5,979,208` |
| `P3-Null-Perm` | `2.254e-9` | `8.031e-3` | `9.047e-4` | `3.802e-8` (`2.323e-8` / `3.009e-8` / `1.187e-9`) | `9.192e-3` | `7.6491` | `27.9` | `36.2` | `4,245,935` |
| `P3-S3B8-L8` | `4.797e-3` | `1.758e-2` | `6.681e-3` | `1.023e-1` (`3.876e-2` / `9.466e-2` / `1.223e-2`) | `7.671e-3` | `7.2845` | `30.1` | `39.4` | `6,048,297` |

*(Every S3 arm shows `recompute_mismatch > 0` across `b0..b11`, confirming active Q8 forward `S³` deltas throughout training, and `0` `dhmem`/`d_carrier` fuse hits.)*

---

## 5. Run 1 Postmortem (`694b838`, Archived in `run1-vf256-bug/`)

Run 1 finished with `0` NaNs and validated `P1-TC-Base` (`3.3009`, `56,181 tok/s`, `WO-04=13/13`), but all four `S³` arms suffered **`59.8M–120.9M` `dhmem` fuse hits** (`[P0 step=2000] grad_norm mean`: `1502.1215` `P3-Null-Perm`, `8448.6455` `P3-S3B8-L8`, `9499.8772` `P3-S3-L8`, `9593.7998` `P3-S3-L1`; `[DIAG]` peak up to `16419.3243`):

| Run 1 Arm | Val2000 NLL | Train tok/s | dhmem | d_qk | NaN |
|---|---|---|---|---|---|
| `P3-S3-L8` | `4.1078` | `47,962` | `120,921,434` | `3,932,837` | `0` |
| `P3-S3-L1` | `4.1265` | `48,007` | `116,374,799` | `5,289,705` | `0` |
| `P3-Null-Perm` | `4.1250` | `48,329` | `70,420,258` | `435,239` | `0` |
| `P3-S3B8-L8` | `4.1426` | `61,783` | `59,819,790` | `3,791,597` | `0` |

**Root cause:** `s3_native_attn_bwd_kernel` (`uor_r4_p13_native.cu:2651`) loaded `vf` in raw INT32 Q8 units instead of Q8-real (`* (1.0f / 256.0f)`), inflating all `S³` backward gradients by `256×` and saturating `cur_dc` at `±4.0` from `b9` down to `b0`. Fixed and independently audited in `26c2e56` (adding `[-512, 512]` forward `delta` clamp + `[G2-ATTN-LIVE]` `|delta_Q8|` assertion), eliminating `dhmem` from `120.9M` → **`0`** across all 4 clean `S³` arms.

---

## 6. Recommended Next Step (Fast ~25-Min Diagnostic Before Scaling)

1. **Decouple `S³` `df_dx` gradient routing from `V11-F` (`mode 10`) in a 3-arm 2,000-step ablation on `wick` (~24 min total at ~48k tok/s):**
   - **Arm A (`detach_dk_dc`):** Route `df_dx` **only** into `grad_q_rotor` (updating `w_rotor_p13`/`omega_head`), NOT into `V11-F`'s shared `d_k_proj` or `d_carrier_out`.
   - **Arm B (`soft_2i_fwd` or `scale_0.1`):** Keep `df_dx` on `grad_q_rotor` + soft-2I / damped `d_k_proj` to test whether the hard `rel_class_lut` quantization step vs `U'_ell` surrogate causes the `+0.039` conflict.
   - **Arm C (`null_with_dfdx`):** Fix `permuted-class` so it uses an independent unconfounded permutation with the **same** `df_dx` path as `L=8`, so `L=8` vs `Null` is strictly apples-to-apples.
2. **Parallel deliverable (non-blocking):** Wire native `UORL v10` container serialization for `--s3-harmonics-native` once the winning `S³` coupling passes `≤ P1-TC-Base` (`3.3009`) and beats `P3-Null-Perm`, then run `WO-04` browser parity and recall probes before moving to `2I` Hopf weight packing (`≤ 2.5 bpw`).
