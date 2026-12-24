# Stage `P7-L1E-HF` Report — HuggingFace Publication & 40-Layer `uor-r4-q40-wasm` (`+simd128` + OPFS) Browser Integration

**Date:** 2026-12-23
**Status:** Complete — **Independently Audited `PASS WITH NITS` (`0` blockers; NIT-1 resolved)** by `r4-verifier-auditor` (Operating Rule 14)
**HuggingFace Repo:** https://huggingface.co/caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb (`commit bedbdf7e8d193a96b1cf886a4d5c787f6fed6bb9`)
**Checkpoint:** `e5_polish512_step256` (from Stage `P7-L1E`, commit `df9c5e74b`)

## 3-Line North-Star Alignment Check
- **Line 1:** Advances Pillars 1–6 (publishes our `< 5.00 GB` pure-integer zero-FP/zero-softmax `40`-layer `UORQ40` package to public HuggingFace and wires bit-exact `40L` `wasm32` `+simd128` + OPFS `FileSystemSyncAccessHandle` serving directly into R4 Studio).
- **Line 2:** `NATIVE` (full 40-layer pure-integer `UORQ40` runtime; `Rust CPU == CUDA SM 8.9 == Browser WASM32 SIMD128` bit-exact `EXACT_MATCH`).
- **Line 3:** Next step after Casey tests the live browser build is optimizing browser WASM throughput (multi-thread `SharedArrayBuffer` / WebGPU) and closing remaining `P7-L1E` gaps (`c10_nothink`, `<|im_end|>` stopping, Python `3/10 → 5/10`).

---

## Verified Receipts

### 1. Public HuggingFace Upload & CORS (`hf_upload_verify.log`)
- Repo: `caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb` (`47` files uploaded: `44` dereferenced/hardlinked `uorq40_*.bin` binaries = exact **`4,998,838,666 B`** / **`947,663,774 B`** hot boot, `0` symlinks + `manifest.uorq40.json` + `sha256.txt` + `README.md`).
- Commit: `bedbdf7e8d193a96b1cf886a4d5c787f6fed6bb9`.
- Cross-origin CORS (`Origin: https://casey-allard.github.io`):
  - `manifest.uorq40.json`: `HTTP/2 307 -> HTTP/2 200`, `content-length: 9347`, `access-control-allow-origin: https://casey-allard.github.io`.
  - `uorq40_hot_core.bin`: `HTTP/2 302 -> HTTP/2 200`, `content-length: 938714368`, `access-control-allow-origin: *`.

### 2. 40-Layer `uor-r4-q40-wasm` (`+simd128`) & 3-Way Parity (`wasm_40l_parity.log`)
- `cargo test --manifest-path uor-r4-native/Cargo.toml -p uor-r4-core --lib`: **`158 passed; 0 failed`** (`11.84s`).
- `cargo build --release -p uor-r4-q40-serve --features cuda`: clean (`8.29s`).
- `RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown -p uor-r4-q40-wasm`: clean (`5.74s`), **`331,053 B`** (`public/wasm/uor_r4_q40_wasm.wasm`).
- `node scripts/lane2/verify_q40_wasm_40l.mjs` (backing `env.host_read_at` with `fs.readSync`, matching OPFS `FileSystemSyncAccessHandle` against `e5_polish512_step256`):
  - `q40_init rc=0 elapsed=488.4ms wasm_bytes=331053` (`ple_hybrid` + `40` `moe_L*.bin` shards stay on disk)
  - **`40L-wasm-parity`**: `mode=RatPoly16 n_tok=9 wasm_fnv1a64=0x697710cac50e9e63 expect=0x697710cac50e9e63 elapsed=11.333s (0.79 tok/s)` — **`EXACT_MATCH 40-LAYER Rust_CPU == CUDA_SM89 == Browser_WASM32_SIMD128`**.
  - **Live chat smoke (`c03_nothink`)**: `n_prompt=33 n_gen=62 stopped_eos=true last_tok=248046 elapsed=130.03s (0.48 tok/s)` — generated exact working JavaScript `function sumEven(arr) { ... return sum; }` and stopped cleanly on `<|im_end|>`.

### 3. Node 22 CI Checks & Studio Build (`node22_ci_checks.log`)
- `node=v22.23.4` (matches `.github/workflows/pages.yml`)
- `npm run lint` (`tsc --noEmit`): **`0` errors**.
- `node --test src/engine/uorQ40Client.test.ts src/engine/uorQ40Wasm.test.ts`: **`11/11 pass`**, `0` fail.
- `./node_modules/.bin/tsx --test src/engine/chatRuntimeLogic.test.ts`: **`30/30 pass`**, `0` fail.
- `VITE_BASE_PATH=/R4/ VITE_STATIC_PAGES=true npm run build`: **`✓ built in 2.61s`**, `dist/wasm/uor_r4_q40_wasm.wasm` = **`331,053 B`**.

## Honest Performance & UX Disclosure
- Single-threaded `wasm32` CPU serving of all 40 layers with synchronous disk reads runs at **`~0.48–0.79 tok/s`** today (vs **`59.61 tok/s`** on RTX 4090 CUDA). It is fully functional and bit-exact in browser for direct testing, while fast browser decoding (`10+ tok/s` → `10,000+ tok/s`) requires multi-thread WASM/WebGPU follow-up work.
- All remaining `P7-L1E` model gaps (`c10_nothink` `<think>` loop, `c04`/`c05`/`c09` missing `<|im_end|>`, `c07_rs_bsearch` branch bug, `Python 3/10`, `val_nll 2.4445` vs `2.3727`) remain unchanged and honestly documented on the HuggingFace model card.
