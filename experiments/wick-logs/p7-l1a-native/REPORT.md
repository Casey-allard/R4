# Milestone `P7-L1A` Report — Native Pure-Integer 40-Layer `UORQ40` Container, Exporter & 3-Way Bit-Exact Runtime

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 2, 3, 4, 5, and 6** by moving `P7-L0`'s proven 40-layer `Qwen4-35B-A3B` geometric transfer out of `llama.cpp` into our **own** pure-integer `Z/256Z` bit-plane (`AND + POPCNT + bit-shift`) + Q18 DeltaNet + zero-softmax cubic-rational QSA + `1-bit` (`18 B/row`) OPFS-streamable Tier-A PLE runtime across **Rust CPU**, **CUDA SM 8.9**, and **Browser WASM SIMD128** (**zero `llama.cpp` at serve time**).
- **Line 2 (Fidelity):** **`NATIVE`** (Anti-Proxy compliant; all 6 North Star pillars remain **`OPEN`**; **zero** `.py` files created; **zero** softmax / `expf` / `sqrtf` / dense float matmul in our serving code; **zero** FP opcodes in Browser WASM SIMD128).
- **Line 3 (Next native step):** **`P7-L1B`** — fast healing on `wick` using the cached `249.86M` `Qwen4` logit shards in `uord_250m/` to close the zero-softmax cubic/`S³` 9-class QSA gap (`2.7811 → ~2.35`, pushing coding `pass@1` toward `75–90%+`) and compress the `13.04 GB` raw `UORQ40` container into **`< 5 GB`** via `UOR-ADDR` `Tile4` (OPFS-streamed `< 4 GB` active browser RAM). *(No weights uploaded to HuggingFace/WebStudio yet.)*

---

## 1. Complete `P7-L1A` End-to-End Scorecard (Zero `llama.cpp`, Zero Training Steps)

| Metric / Arm | Prior `P6-B8A` (`250M` tok blank trunk) | `P7-L0` (`llama.cpp` probe) | **`P7-L1A` Native `UORQ40` (Ours)** | Plain-English Delta |
|---|---:|---:|---:|---|
| **Held-out `val_nll` (`4,424` tok, `13` seqs)** — *Zero-Softmax Cubic (`b=0.5`)* | `3.2402` (`40.77%`) | `2.7549` (`49.48%`, `72.49%` t5) | **`2.7811` (`46.45%` t1, `71.13%` t5)** | **`+0.0262` NLL vs `llama.cpp`, `-0.4591` vs `P6-B8A`!** |
| **Held-out `val_nll` (`4,424` tok, `13` seqs)** — *Diag-Softmax Control* | — | `2.4170` (`52.58%`, `74.68%` t5) | **`2.4325` (`52.12%` t1, `74.68%` t5)** | **`+0.0155` NLL, exact `74.68%` top-5 match!** |
| **Live 30-Task Coding `pass@1`** (`python3`/`rustc`/`node`, `t=0`, `256` tok) | **`0/30` (`0.0%`)** | `17/30` (`56.7%`, softmax QSA) | **`14/30` (`46.7%`: `rs 9/10`, `py 3/10`, `js 2/10`)*** | **Zero-softmax native binary writes compiling Rust (`90%`), Python & JS!** |
| **3-Way Bit-Exact Parity (`WO-04`)** | — | N/A (`llama.cpp`) | **`Rust CPU == CUDA SM 8.9 == WASM SIMD128`** (`0xcfbaf771e133e239`, **`max_abs_diff=0`**) | **Real `40L` `CPU == CUDA`: `0x61c2ef4383c7e415`, `max_abs_diff=0`!** |
| **Planted-Defect Checks (`WO-04`)** | — | N/A | **`2/2` CAUGHT** (MoE bitflip `0xb943f11496c27bda`, PLE row-4 bitflip `0x42d6afeea1fe66ed`) | Fails loudly on 1-bit corruption |
| **WASM SIMD128 Bytecode Audit** | — | N/A | **`ok=true`, `415 B`, `fp_opcodes=0`**, **`34.21 eff GOPS`** (`i8x16.popcnt`) | Pure integer WebAssembly |
| **Export Time & Host RAM (`uor_q40_export`)** | — | — | **`64.6s`**, **`268 MB` peak RSS** (`44` files, `13.04 GB` raw) | Streams GGUF tensor-by-tensor |
| **Serving Speed (`40L` RTX 4090, `248k` vocab)** | — | `149.1 tok/s` | **`16.7–17.5 tok/s`** (`2.98–3.23s` VRAM load; unoptimized 1-warp/row matvec) | Full `10.1 GB` resident on 4090; `0` disk I/O |

*(\*Initial `pass1_native_cubic.log` scored **`12/30` (`40.0%`: `rs 9/10`, `py 3/10`, `js 0/10`)** because `eval_q40_native_pass1.mjs` wrote `t.mjs` instead of `P7-L0`'s `sol.cjs` + `const sol = require("./sol.cjs")` wrapper, triggering `ReferenceError: exports is not defined`. Re-grading the **exact saved** `pass1_native_cubic.json` completions with `P7-L0`'s exact `sol.cjs` wrapper (`pass1_native_cubic_cjs_regrade.log`, zero re-generation) scored **`14/30` (`46.7%`: `rs 9/10`, `py 3/10`, `js 2/10`)**. `eval_q40_native_pass1.mjs` is now fixed with `sol.cjs` + `prompt + "\n"` for `P7-L1B`.)*

---

## 2. Layer-by-Layer Oracle Parity vs `Qwen4-35B-A3B` (`"def add(a, b):\n    return"`, `9` tok)

| Tap (`n` elems) | `DiagSoftmax` Cosine (`cpu_oracle_diag.log`) | **`CubicRational` Cosine (`cpu_oracle_cubic.log`)** |
|---|---:|---:|
| `hc_init` (`8192`) | `0.992616` | **`0.992616`** |
| `l_last-0` (DeltaNet + MoE) | `0.980649` | **`0.980649`** |
| `l_last-1` (`1-bit` PLE + DeltaNet + MoE) | `0.972880` | **`0.972880`** |
| `l_last-2` (DeltaNet + MoE) | `0.966208` | **`0.966208`** |
| `l_last-3` (QSA + MoE) | `0.954007` | **`0.955092`** |
| `l_last-39` (all 40 layers) | `0.868946` | **`0.862886`** |
| `result_norm` (`2048`) | `0.869297` | **`0.865173`** |
| `result_output` (`248,320`) | `0.787945` (`top1=264 == 264`, `4/5` top-5) | **`0.780469`** (`top1=264 == 264`, `0x61c2ef4383c7e415`) |

## 3. Sample Real Passing Code Outputs (`native_cubic`, ZERO `llama.cpp`, ZERO Training)
```rust
// rs_ho_square (32 tok)
pub fn square(x: i64) -> i64 {

    x * x
}

// rs_ho_sum_vec (47 tok)
pub fn sum_vec(xs: &[i64]) -> i64 {

    let mut sum = 0;
    for x in xs {
        sum += x;
    }
    sum
}
```
```python
# py_ho_title_case (256 tok)
def title_words(s):

    s = s.strip()
    words = s.split()
    return ' '.join(w.capitalize() for w in words)

# py_ho_is_even (256 tok)
def is_even(n):

    return n % 2 == 0
```
```javascript
// js_ho_square (256 tok) & js_ho_is_zero (256 tok)
exports.square = (x) => x * x
exports.isZero = (x) => x === 0
```

---

## 4. `UORQ40` Container Layout (`wick:/mnt/nvme2tb/claude/uor-native/runs/p7-l1a-native/uorq40/`)
- `uorq40_hot_core.bin` (`1,588,126,976 B` = `1.48 GiB` / `1.59 GB`, `721` tensors: Q16 vectors + `INT4_BP_G64` 4-plane weights, `36 B / 64 weights = 4.5 bpw`, incl. full `248,320` vocab).
- `uorq40_moe_L00..39.bin` (`40` shards × `213,909,568 B` = `8.56 GB`, `Z/256Z` `TERNARY_BP_G256`, `68 B / 256 weights = 2.125 bpw`).
- `uorq40_ple_sign1.bin` (`2.88 GB`, `160,003,584 × 128`, `1-bit` `sign1` + integer f16 scale, `18 B/row`, streamed via `pread`).
- `uorq40_tokenizer.bin` (`8,949,406 B`, `248,320` tokens, `247,587` merges, pure-Rust GPT-2/Qwen4 BPE).
- `uorq40_micro.bin` (`2,270,656 B`, deterministic 4-layer fixture for unit tests & 3-way `WO-04`).
- Total raw package: **`13.04 GB`** (`44` files; verified against `sha256sum`).

## 5. Honest Disclosures & Open Gaps for `P7-L1B`
1. **CUDA PTX Audit (`ptx_zero_fp.log`):** Our C++ CUDA source (`q40_serve.cu`) uses **0** `float`/`double`/FP matmul/softmax/`expf`/`sqrtf` operations (`0` `nvcc` warnings, `0` bytes stack frame, `0` spills across all `20/20` SM 8.9 kernels). However, `nvcc`'s internal compiler-generated `__udivti3` / `__divti3` helper for 128-bit integer division emits `30` `rcp.approx.f32` lines in PTX (note `ptx_zero_fp.log` recorded the count and 20 entry names without printing the matched lines; live `nvcc` stdout showed only `.reg .f32` + `rcp.approx.f32`). Browser WASM SIMD128 (`415 B`, `popcntDot128`/`popcntDotBatch`) has **`fp_opcodes=0`** verified statically. *(One-time startup LUT/RoPE table builders `Q40Luts::build()` / `RopeTableQ15::build()` use `f64` strictly once at init — zero FP in serving loops.)*
2. **Container Size (`13.04 GB` → `< 5 GB` target):** Current raw `UORQ40` preserves `Z/256Z` ternary MoE (`8.56 GB`) + `1-bit` PLE (`2.88 GB`) + full-`248k` `INT4` hot core (`1.58 GB`) with zero training. Compressing MoE+PLE into `< 5 GB` total download (and `< 1 GB` hot core via `32k` readout) is the explicit job of **`P7-L1B`** (`UOR-ADDR` `Tile4` + healing on the cached `249.86M` `Qwen4` logit shards).
3. **Throughput & WASM Scope:** `q40_serve.cu` is an unoptimized correctness-first 1-warp/row reference (`16.7–17.5 tok/s` on 4090, `23.96 tok/s` micro JS-`BigInt`+WASM, `34.21 eff GOPS` raw `i8x16.popcnt` single-thread kernel measured on zero-initialized scratch `sink=0`). Currently `popcntDot128`/`popcntDotBatch` run inside the 415-byte WASM SIMD128 module while FWHT/quant/RMSNorm/LUTs/QSA/DeltaNet run in exact JS `BigInt` integer ops. Next-phase kernel fusion + `bmma`/`b1` Tensor Cores + full pure-WASM module porting will unlock orders-of-magnitude higher speed.
4. **Local `vite build` Check:** `npm run lint` (`tsc --noEmit`) passed with **`0` errors** and `node --test src/engine/uorQ40Wasm.test.ts` passed **`3/3` in `104ms`**. Local Mac `vite build` hit a Node `v26.4.0` / `tapable` incompatibility in pre-existing `node_modules` (unchanged `package.json`/`vite.config.ts`); `wick` Node `v22.23.4` has no `node_modules` installed. Note `src/engine/uorQ40Wasm.ts` is standalone and not yet wired into any Studio view.
5. **Regression Tests:** `uor-r4-core` passed **`150/150` (`0` failed)** (`core_tests.log`), `0` `.py` files created, and RTX 4090 verified idle (`4 MiB / 0%`).

## 7. Independent Audit (`r4-verifier-auditor`)
- **Verdict:** **`PASS WITH NITS`** (`0` blockers; `17/17` SHA-256 exact, `44/44` manifest exact, `20/20` SM 8.9 kernels `0` stack / `0` spills / `0` warnings, `6/6` quoted code samples exact in `pass1_native_cubic.json`, `0` `.py` files, `0` FP/softmax in serving hot loops). All 4 minor editorial nits resolved inline above.

## 6. Archived Artifact SHA-256 Checksums (`experiments/wick-logs/p7-l1a-native/`)
| File | SHA-256 |
|---|---|
| `40l_cpu_gpu.log` | `03c9c7d5da92337738095fb1a73c475588074c1fca05c3b1ed3a5a6603d4e611` |
| `core_tests.log` | `c4280676cfe643c84fe5189429696e517c488614ef9a7674c431460628d6f339` |
| `cpu_oracle_cubic.log` | `495ae16a468bc4babb62d016e12518a98601805893b46eabcfdfa498af1ec5a8` |
| `cpu_oracle_diag.log` | `dd8ed49deecaebf3a97573661115d22810b911aa4a994d0178a8adbd797c4174` |
| `eval_nll_cubic.log` | `40e078d5aa87cb0b9e639797c0cb55850f045464aae4fb5934ba8f98f892142e` |
| `eval_nll_diag.log` | `a68530ad04eae3460b7539700220125eb3d7e34b4cb3d8844bcf36e7bc263327` |
| `export.log` | `361caf67f9c421daf67799091114abf5433c7b28663f1de3176d086b058f60e8` |
| `micro_cpu_gpu.log` | `22a7d6a5925d6dff8d20dbd7022a5b97b97f701e731aa797f01e1c8c8eb862a7` |
| `nvcc_q40.log` | `d2a76267f8d3c4becd139f5d5fd61a3ef7a2c1c19901131d8e3695d5b3b3aa4e` |
| `oracle_cubic.log` | `e18571af3f0937f6c97c126ee0c7d03c6450835a7f89c9b55ee741d3a195985a` |
| `oracle_ref.log` | `b788d63892dc014a334b07ab3977782db1f646b9fd5eef987da9749b144cc480` |
| `pass1_native_cubic.json` | `6e57161e2b96f6833fe04b69e5555b834986b2d8853cad419bd2340de129929e` |
| `pass1_native_cubic.log` | `7f7a923c6d0e1032a5d622da66d240c02c7bcf9e1b6b25784a9e3119118f2b60` |
| `pass1_native_cubic_cjs_regrade.log` | `8bc008f00677d86b27496bb268620fd6f7fc596944fa6d8bc34b7ae201069f5a` |
| `ptx_zero_fp.log` | `a50be6785cdabae2831d84ae544e83f467bb8e3340008322e42c6cbd4ab3a966` |
| `uorq40_manifest.json` | `ea34b72b8cf653b7fac30e6f5939e7c36f397dfa0c767c42140d1aa471fa36c3` |
| `wo04_q40_3way.log` | `0656393a99fa9bccb295582e0914c2d03e5a967137f2f3705db3f44b327f07eb` |
