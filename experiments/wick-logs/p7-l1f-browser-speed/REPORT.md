# P7-L1F — Real WASM SIMD128 & Complete 40-Layer Pure-Integer WebGPU Engine

## 3-Line North-Star Alignment Check
- **Line 1:** Advances **Pillars 1, 2, 3, and 4** (zero-FP/zero-softmax bitwise `countOneBits` + WASM SIMD128 `u8x16.popcnt` / `i32x4.dot_i16x8`, `E8_240` / `BW16_4096` algebraic lattice matvecs, `2I` + `S³` 9-class `RatPoly16` attention, Q18 DeltaNet state recurrence).
- **Line 2:** **NATIVE** (pure-integer serving kernels running exact `Z/256Z` / `E8` / `BW16` / `2I` / `S³` equations, zero floating-point ops in WGSL shaders, zero softmax, bit-exact parity).
- **Line 3:** Next native step is **Step 1D** (2-stage CSR readout on `248k` vocab + `γ=4–8` batched speculative verify + optional `COOP/COEP` multi-thread WASM pool), followed by **Option 2** (progressive KL-healed conversion of `UORQ40` into full aligned multi-Lie-group spherical harmonics + `Stage 3A/3B` early exit + `UOR-ADDR` `< 1 GB` hot core).

---

## Verified Results

### 1. Real Zero-Pack WASM SIMD128 (`public/wasm/uor_r4_q40_wasm.wasm`)
- **Artifact:** `337,146 B`, SHA-256 `1a43665472503200d8e787ad0732926635322a890aad78f6cf1fe50047dba1fd`.
- **Changes:**
  - `uor-r4-native/crates/uor-r4-core/src/q40/int_ops.rs`: pre-interleaved `pos_g256`/`neg_g256` bit-planes, `v128_bitselect` + `u8x16_popcnt` + pairwise `extadd` in `dot_int4_bp_g256_row`, `i32x4_dot_i16x8` in `E8_240` (`g512`/`g256`), `i32` inner accumulator in `BW16_4096_G512`, and precomputed `const` LUT arrays in `Q40Luts::build()`.
  - `uor-r4-native/crates/uor-r4-q40-wasm/src/lib.rs`: added `q40_decode_emb_row` for WebGPU-first embedding decode alongside `q40_init_tokenizer_only`.
- **Opcode audit** (`wasm_opcode_audit.log`):
  - `bytes`: `337146`
  - `i8x16_popcnt`: `0 -> 12`
  - `i32x4_dot_i16x8_s`: `0 -> 4`
  - `v128_bitselect`: `80`
  - `i64Pop`: `256 -> 172`
  - `fpOps`: `1249 -> 1033` (init-only `RopeTableQ15::build()`, zero FP in serving hot paths)
- **Measured `wick` Node WASM SIMD128 throughput** (`wasm_simd128_40l.log`):
  - Init: `rc=0 elapsed=488.3ms wasm_bytes=337146`
  - **40L parity (`RatPoly16`, `n_tok=9`):** `0x697710cac50e9e63` **`EXACT_MATCH`**, `elapsed=6.764s` (**`0.79 -> 1.33 tok/s`, `1.68×`**)
  - **Live 62-tok JS chat (`sumEven(arr)`, `stopped_eos=true`, `last_tok=248046`):** `elapsed=73.41s` (**`0.48 -> 0.84 tok/s`, `1.75×`**)
- **Rust unit tests** (`wasm_build.log`): `uor-r4-core` **`158 passed; 0 failed`**. `uor-r4-q40-serve` release clean (7 pre-existing dead-code warnings in `main.rs`).

### 2. Complete 40-Layer Pure-Integer WebGPU Engine (`src/engine/uorQ40WebGpu.ts`)
- **`25` WGSL compute shaders** in `ALL_Q40_WGSL_SHADERS`, all passing `auditQ40WgslZeroFloat` (**zero FP opcodes/types/literals**, including planted-defect rejection tests).
- **Zero buffer aliasing:** 28 distinct pre-allocated activation `GPUBuffer`s (with `STORAGE | COPY_SRC`), unified `kvBuf`, unified `idx_gain_out` in `k_qsa_quant_2i`.
- **Worker & Studio wiring:**
  - `src/engine/uorQ40Worker.ts`: WebGPU-first (`q40_init_tokenizer_only`) with automatic fallback to full-WASM SIMD128 `q40_init`.
  - `src/engine/uorQ40Client.ts`: exposes `backend`, `adapterLabel`, `gpuSlabBytes` on `UorQ40LoadedInfo`.
  - `src/components/ModelsView.tsx`: header updated to `WebGPU + WASM SIMD128`; added `Verify WebGPU` button (`uorq40-webgpu-selftest-btn`) + result banner (`uorq40-webgpu-selftest-result`) + optional `?microParity=1` hook. Chat input bar untouched.
- **TypeScript CI** (`web_ci.log`, Node `v22.23.4`): `tsc --noEmit` **`0` errors**, **`47/47` tests pass (`0` fail)**, `vite build` clean in **`2.32s`**.

### 3. Live Real Apple Silicon Metal WebGPU Verification (`metal_webgpu_verify.log`)
- **Hardware:** `apple · metal-3`
- **Host-verified screenshot:** `/Users/casey.allard/.gemini/antigravity/brain/083be5c1-86e5-4aad-9655-3b2a37ea6e8e/browser_evidence/fb86ad9d-3fad-4033-be79-b4f0b327d566/final_step_78.png`
- **Verbatim banner:**
  `PASS · apple · metal-3 · zeroFloatWgsl=true · maxAbsDiff=0 · 6 families verified · 60.7ms · 4L_EXACT_MATCH hash=0x093efec37767a8ea expect=0x093efec37767a8ea valErr=none (116.2ms)`
- **Errors:** `0` WebGPU validation errors, `0` console errors, `0` uncaught page errors.
- **Fixture:** `uorq40_micro_v3.bin` (`sha256: 7c58a1f6682df05ed993458688d3203c82d6962534c6ef4590fa900fe38b4e11`), tokens `[10, 17, 24, 31, 38, 45, 52, 59]`, mode `ratpoly16`.

---

## Honest Gaps & What Remains
- **Unmeasured on Mac:** Full 40-layer WebGPU `tok/s` on the `4.999 GB` HF model (`caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb`) has not yet been timed in OPFS on Apple Silicon — `P7-L1F` verifies exact parity on all 25 shaders, all 6 flagship kernel families (`maxAbsDiff=0`), and the full 4-layer `WO-04 v3` fixture (`0x093efec37767a8ea`, `valErr=none`).
- **Next Steps:** Step 1D (`2`-stage CSR readout on `248k` vocab + `γ=4–8` batched speculative verify + optional `COOP/COEP` multi-thread WASM pool), then Option 2 (progressive KL-healed conversion of `UORQ40` into full aligned multi-Lie-group spherical harmonics + `Stage 3A/3B` early exit + `UOR-ADDR` `< 1 GB` hot core).
