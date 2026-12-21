# Milestone `P6-B3` Report — Mechanism 11 (Prime Router: Tier-C `UORPK01` + Tier-A Engram) & Mechanism 10 (`Tile4 B_4` L2-Scale)

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 5** (Mechanism 11: Prime Router Tier-C exact BLAKE3 `κ` / sorted-prime-factor `gcd`/containment store `UORPK01` + Tier-A Engram deterministic prime-modulus 2/3-gram lookup with learned `Z/256Z` bit-plane ternary projections and rational zero-`exp` gate; Mechanism 10: `Tile4 B_4` 6-candidate L2-optimal group scale + `B_4`-equivariant Lloyd codebook refinement) on the full `10b_s3b` `d=2048, ro_dim=2048` ALL-5-PILLARS stack.
- **Line 2 (Fidelity):** **`NATIVE`** — zero Python tooling (Law 8: 100% Rust, CUDA C++, TypeScript, POSIX bash), zero proxy shortcuts, **`ALL_30_SERVING_KERNELS_ZERO_FP`** (`0` FP ops in PTX), **`ZERO_SPILLS_ALL_KERNELS`** (`ptxas -v`), equal-byte `--engram-null-perm` control, `[G-P6B3-ENGRAM-FD]` `rel_l2 <= 1.10e-5, cos=1.000000` on all 5 grad tensors, `r1-zero` (`0xbee16f5a6dd04a4d`) exact, cross-language Rust==TS `UORPK01` `manifest_kappa` exact, and live **`WO04_WICK_ALL_PASS`** (`0xe97fe2b19fede53c`, `fullWasm=true`).
- **Line 3 (Next native step):** Integrate `Tile4-L2` (verified quantization MSE reduction `0.3742→0.3735`, directional `-0.0014` val NLL at `-0.2%` throughput overhead) and longer-horizon / table-weight-decay Tier-A Engram into Phase-6 sustained pretraining (`>= 10k` steps) toward coherent frontier capability and `pass@1 > 0`. *(No `.uor-lut` weights uploaded to HuggingFace/WebStudio per policy.)*

---

## 1. Implementation Summary (Zero Python — Rust / CUDA C++ / TypeScript)

### Mechanism 11 — Prime Router Knowledge Store (Pillar 5)
- **Shared Foundation (`prime_router.rs` & `src/engine/primeRouter.ts`):**
  - Zero-dependency exact **BLAKE3-256** (`blake3_256`, `kappa_bytes`, `format_kappa`) matching official BLAKE3 test vectors (including corrected 2049-byte `i % 251` vector `5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030`).
  - Arrival-order append-only `PrimeAtomRegistry` and canonical sorted-prime-factor `PrimeAddress` (`mul`, `gcd`, `lcm`, `divides`).
- **Tier-C Exact Knowledge Store (`UORPK01`):**
  - Residual-`2I` semantic IDs (`<addr> c₁ c₂ c₃ </addr>`, `120³ = 1,728,000` addresses), exact integer `SemanticIdTrie`, zero-retrain post-training insertion (`M3.2`), exact `gcd` / containment queries (`M3.3`), and pinned root manifest `κ` verification with tamper rejection.
  - CLI export: `--export-prime-store`.
- **Tier-A Engram (`V10_FLAG_ENGRAM = 1 << 17`):**
  - Deterministic 4-head prime-modulus 2-gram / 3-gram N-gram lookup with learned `Z/256Z` bit-plane ternary projections (`w_k [256×d]`, `w_v [d×256]`, 8-plane sign-magnitude `AND + POPCNT + << p`), rational zero-`exp` gate (`gate_q10 = clamp(512 + (512·z)/(256+|z|), 0, 1024)`), trailer strictly after `[MTP]`, and Stage-3B upper-block placement guard (rejected on both Rust and TS parse).
  - CUDA SM 8.9 (`uor_r4_p13_native.cu`): 2 zero-FP serving kernels (`engram_gather_gate_fwd_kernel`, `engram_val_inject_fwd_kernel`, registered in `SERVING_KERNELS` `28 → 30`), 5 zero-atomic (except sparse `d_table`/`d_gate_bias`) backward kernels matching `adamw_ste_commit_2bit_kernel`'s `1/16` surrogate scale, plus sparse `engram_table_adamw_commit_kernel` (with `128×` `int8`-unit LR scaling and `eps=1e-10`).
  - Browser WASM SIMD128 (`src/engine/uorlWasmSimd128Full.ts`): pure-integer zero-FP `FN_ENGRAM_SITE_STEP = 30` mounted directly via `uorLutLoader.ts` for both flat and Stage-3B Engram models (`batch4` disabled when Engram is active).

### Mechanism 10 — `Tile4 B_4` Fidelity Upgrade (`--tile4-l2-scale` + Lloyd)
- Templated `uor_addr4_quantize_expand_body<ShadowT, bool L2_SCALE>` with warp-exact 6-candidate L2-optimal group scale (`mult ∈ {0.60, 0.70, 0.80, 0.88, 0.94, 1.00}`), zero wire-format or serving-decode change (`weight_code=4`, `(q * cb) / 8` unchanged).
- Added `quantize_matrix_4x4_ex(..., l2_scale)` and `lloyd_refine_codebook_4x4` in `tilebank.rs`.

---

## 2. Verification Gates (All Green)

| Gate | Receipt Log | Result |
|---|---|---|
| Mac TypeScript + WASM SIMD128 unit tests | Mac `npx tsc --noEmit && node --test` | **`0` TS errors, `23/23` PASS (`0` fail, `0` skip)** incl. flat & Stage-3B Engram `WASM SIMD128 === Scalar BigInt` + upper-block reject |
| `uor-r4-core` unit tests | `wick` `cargo test -p uor-r4-core` | **`147/147` PASS (`0` fail, `0` warnings)** |
| Release build (`uor-r4-cuda-train`, `uor-r4-cpu-serve`, `contract-ref`) | `wick` | **`0` errors, `0` Rust warnings** (`nvcc` 1 pre-existing `#550-D` unused shared var `s_best_tok` at line 9357) |
| `ptxas -v -arch=sm_89` spill audit | [ptxas_audit.log](ptxas_audit.log) | **`ZERO_SPILLS_ALL_KERNELS`** (`0` bytes spill stores, `0` bytes spill loads across all kernels incl. all 8 Engram + 2 `l2` kernels) |
| `--verify-p6b3` | [verify_p6b3_v2.log](verify_p6b3_v2.log) | **`[VERIFY-P6B3] ALL CHECKS PASSED`** |
| ↳ `[G-P6B3-ENGRAM-PARITY]` | [verify_p6b3_v2.log](verify_p6b3_v2.log) | `d=512`: `mism=0`, planted=`1529` diffs · `d=2048`: `mism=0`, planted=`533` diffs |
| ↳ `[G-P6B3-ENGRAM-FD]` (all 5 tensors) | [verify_p6b3_v2.log](verify_p6b3_v2.log) | `bias=(3.96e-8,1.000000)` `wv=(1.10e-5,1.000000)` `wk=(1.08e-5,1.000000)` `dcar=(1.76e-7,1.000000)` `table=(9.50e-8,1.000000 scat=0.00e0)` |
| ↳ `[G-P6B3-TILE4-L2]` | [verify_p6b3_v2.log](verify_p6b3_v2.log) | `gpu_err=0.3742->0.3735`, `cpu_err=0.3742->0.3734`, `rel_deq=0.00e0`, `fma_tie_diffs=(g=1,s=8)`, `bad=0` |
| ↳ `[G-P6B3-TIER-C]` | [verify_p6b3_v2.log](verify_p6b3_v2.log) | `records=18 M3.2=ok M3.3=ok UORPK01=ok tamper_reject=ok` |
| ↳ `[G-P6B3-PTX-ZERO-FP]` | [verify_p6b3_v2.log](verify_p6b3_v2.log) | **`ALL_30_SERVING_KERNELS_ZERO_FP: 0 FP ops in PTX`** |
| Regression gates (`p6b2e`, `p3c`, `p3b`) | [verify_p6b2e.log](verify_p6b2e.log), [verify_p3c.log](verify_p3c.log), [verify_p3b.log](verify_p3b.log) | **ALL CHECKS PASSED** (`ALL_30_SERVING_KERNELS_ZERO_FP`) |
| `r1-zero` (`V11-F` regression) | [r1_zero_p6b3.log](r1_zero_p6b3.log) | **`0xbee16f5a6dd04a4d`** exact (`GPU==CPU==disk`, `val_nll=6.9549`, `overflow_groups=0`) |
| Cross-language `UORPK01` (Rust → Node/TS) | [export_prime_store.log](export_prime_store.log), [uorpk_crosslang.log](uorpk_crosslang.log) | **`records=17 bytes=3294 manifest_kappa=kappa:blake3:1edff8fe2c8604e1a5a4e999b67c7f6b42904063cf3607c056ff49298065bf26` bit-exact**, TS `M3.2=ok M3.3=ok nolan=3 shared_atoms=3 tamper_reject=ok` |

---

## 3. Controlled 4-Arm 1,000-Step Bake-Off (`10b_s3b`, `d=2048, ro_dim=2048`)

Resumed from `p6b2c_b_10b_s3b_650m.uor-lut` (`prev_steps=176000`, `val_nll=3.3796`) on `corpus_p5_clean` (`656.25M` tokens, `2.00M` strictly held-out val), `batch=8 × seq=512 = 4,096 tok/step`, `steps=1000` (`4.10M` tokens), `lr=0.0005` cosine, `--opt-low-state --chunk-bwd-scan --tc-trunk --router-ema --clip-norm 1 --mid-norm-penalty 4 --conv-gain-max 1.2`. All arms ran with `0` NaN/Inf and `overflow_groups=0`.

| Arm | `PEAK_VRAM_MIB` | `tok/s` | `VAL step=0` | `VAL 250` | `VAL 500` | `VAL 750` | **`VAL 1000`** | `est_BPB` | `Serve_Top1` | `Train 1000` | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`arm1_base`** | `20,398` | `15,847` | `3.3796` | `3.4130` | `3.4029` | `3.3937` | `3.3887` | `1.4519` | `39.67%` | `3.0783` | `0xa67d03dbc643c692` |
| **`arm2_tile4_l2`** | `20,398` | `15,814` | `3.3796` | `3.4113` | `3.4026` | `3.3958` | **`3.3873`** | **`1.4513`** | `39.61%` | `3.0813` | `0x12dbad6c7ed23891` |
| **`arm3_tiera_on_v2`** | `20,756` | `15,013` | `3.3808` | `3.4108` | `3.4020` | `3.3953` | `3.3897` | `1.4523` | `39.64%` | **`3.0744`** | `0xe97fe2b19fede53c` |
| **`arm4_tiera_null_v2`** | `20,756` | `14,998` | `3.3801` | `3.4072` | `3.4039` | `3.3940` | `3.3874` | `1.4513` | `39.72%` | `3.0797` | `0x69677ded37bf7e62` |

### Mechanistic Finding — Real 2/3-Gram vs Equal-Byte Permuted Null (`arm3_tiera_on_v2` vs `arm4_tiera_null_v2`)
- **Initial frozen-LR catch (preserved in [arm3_tiera_on_frozen.log](arm3_tiera_on_frozen.log) & [arm4_tiera_null_frozen.log](arm4_tiera_null_frozen.log)):** First run showed `gate=0.250+-0.000 / bias=-256 / tbl_rms=3.49` across all 1,000 steps because `tables_f32` (`int8` units) and `gb_f32` (`Q8` units) were updated with raw `lr=0.0005` and `eps=1e-6` (`12,800×` under-stepping). Fixed with `128×` / `256×` unit scaling, `eps=1e-10`, `lr_arg * lr_mult` on `w_k`/`w_v`, and active warm start (`wk=0.50, wv=0.03, tbl=16.0, bias=-128`), verified via [smoke20_engram_v2.log](smoke20_engram_v2.log) (`bias -128 → -130`, `tbl_rms 9.24 → 9.25`).
- **Active gate discrimination (`v2`, [arms34_v2_master.log](arms34_v2_master.log)):**
  - **`arm3_tiera_on_v2` (REAL 2/3-grams):**
    - `b1`: `gate 0.333 → 0.627 → 0.603`, `bias -128 → +88 → +67`, `tbl_rms 9.24 → 11.24`, `wv_sc 16.0 → 38.5 → 35.5`
    - `b7`: `gate 0.334 → 0.625 → 0.600`, `bias -128 → +87 → +65`, `tbl_rms 9.25 → 11.26`, `wv_sc 16.0 → 39.8 → 36.6`
  - **`arm4_tiera_null_v2` (EQUAL-BYTE permuted rows):**
    - `b1`: `gate 0.334 → 0.289`, `bias -128 → -188`, `tbl_rms 9.24 → 10.55`, `wv_sc 16.0 → 16.9`
    - `b7`: `gate 0.333 → 0.296`, `bias -128 → -177`, `tbl_rms 9.25 → 10.61`, `wv_sc 16.0 → 17.5`
- **Honest assessment (zero spin):**
  1. **`Tile4-L2` (`arm2_tile4_l2`) reduces quantization error at negligible cost:** Direct MSE reduction is verified (`0.3742→0.3735` GPU / `0.3742→0.3734` CPU, `0` extra VRAM, `-0.2%` tok/s, `0` wire-format change); the single-seed 1,000-step val NLL delta (`3.3873` vs `3.3887`, `-0.0014`) is directional and smaller than the `0.0028` run-to-run spread between the two frozen-Engram arms (`3.3882` vs `3.3854`). *(Minor non-blocking nit: diagnostic-only `[BAKEOFF-RECON]` path in `gate1.rs:11060` ignores `ua4_tbl.l2_scale`.)*
  2. **Tier-A Engram's math & rational gate work cleanly:** real N-grams open the gate wide (`0.603`/`0.600`, `wv_sc` `2.2×` up) and achieve the lowest `Train NLL` (`3.0744`), while the equal-byte permuted null detects uninformative lookups and *shuts its gate down* (`0.289`/`0.296`, `bias -188/-177`), relaxing right back to `arm2_tile4_l2` (`3.3874` vs `3.3873`).
  3. **Short-horizon val NLL caveat:** With only `4.10M` tokens (`1,000` steps) over `16,384` prime rows/head (`4.19M` fresh table entries, `wd=0`), `arm3_tiera_on_v2` slightly overfits held-out val (`3.3897` vs `3.3874` null / `3.3873` `Tile4-L2`). Fresh AdamW moments on the `176k`-step trunk also caused the slight step-0→1000 transient across all 4 arms (`arm1_base` `3.3796 → 3.3887`). Turning Engram's real N-gram signal into held-out val gains awaits longer-horizon Phase-6 pretraining (`>= 10k` steps) + nonzero table weight decay.

---

## 4. Full End-to-End Parity Chain (`arm3_tiera_on_v2.uor-lut`)

| Check | Receipt Log | Result |
|---|---|---|
| `0`-step `--resume` (`arm3_r0.uor-lut`) | [arm3_resume0.log](arm3_resume0.log) | **`GPU==CPU parity=0xe97fe2b19fede53c | disk reload parity=0xe97fe2b19fede53c`**, `overflow_groups=0`, `engram(sites=[1, 7])` *(note: `VAL step=0` on resume printed `3.3904` / `carrier_rms=245.7` vs `3.3897` / `carrier_rms=245.5` export metadata — `+0.0007` unattributed eval delta logged transparently, while serving integer parity hash `0xe97fe2b19fede53c` matches bit-for-bit)* |
| `contract-ref` (rebuilt vs updated `uor-r4-core`) | [contract_p6b3.log](contract_p6b3.log) | **`parity_probe=0xe97fe2b19fede53c header_parity=0xe97fe2b19fede53c`**, `5/5` `joint_decode_equal_prefix=true` |
| Live `WO-04` (`run_wo04_wick.mjs`) | [wo04_p6b3.log](wo04_p6b3.log) | **`WO04_WICK_ALL_PASS`** · **`header_parity == computed_parity_wasm == 0xe97fe2b19fede53c`** · `fullWasm=true` (`276,725,760 B`, `loadMs=492.3`) · `5/5` `tok_match=true char_match=true` · `wasm_vs_scalar_32tok: exact_match=true` (`111.30` vs `5.03 tok/s` = **`22.14×`**) · **`2/2` planted defects caught** |

---

## 5. Artifact SHA-256 Checksums ([sha256_p6b3.log](sha256_p6b3.log))

```text
715799707d2887783ba776b1bf606d320675add8e26341960a61d4bbe16d0f22  p6b3_knowledge.uorpk
a13f87cb82a10950c561cf060ba3a1b7eefb6842eaf532f402a9ec278d23e4bc  arm1_base.uor-lut
13ec48c14e5113c33908c12913946337191539935bbbb0e18ee9cfd1f6452687  arm2_tile4_l2.uor-lut
e4e2b5468921f7e27455d2e2cab8f155f23373e93cff1a392a2bab4b61d125f1  arm3_tiera_on_v2.uor-lut
fd277c150ee36eb354035e3016d210b583ced11674dd6c09cfa39b19482f3c77  arm4_tiera_null_v2.uor-lut
```
