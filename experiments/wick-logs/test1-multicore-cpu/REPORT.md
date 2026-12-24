# Test 1 Report: True Single-Stream Intra-Token Multi-Core CPU WASM SIMD128

- **Date:** 2026-12-23
- **Host:** `wick` (`AMD Ryzen 9 9950X 16-Core Processor`, `32` logical CPUs, `loadavg=0.56,1.58,6.95` → `0.60,1.57,6.91`, `Node v22.23.4`)
- **Log:** `bench_test1_final.log` (`sha256: 37ea860a3c30a0b3e104a3b9dd935fa812e64e79e5f2d283791b0550ba973ea7`)
- **Model Under Test:** `P4B-All5-32K-MTP4-CSR.uor-lut` (`67,166,208` B, `12` blocks, `d=512`, `8` heads, `32,768` vocab, `240` experts, `weightCode=4` `UOR-ADDR Tile4 B4`)
- **Note on Scope (Law 0 / Honest Separation):** This proves the **multi-core `COOP/COEP` `SharedArrayBuffer` WASM SIMD128 execution engine** on the existing `67 MB` `P4B` proof checkpoint. It does **NOT** prove `30B`/`500B` frontier quality or that an un-folded `12`-block model stays `≤ 128 KiB/tok` on its slow path. Test 2 addresses the `35B` one-pass tiling + folding quality probe on `wick`.

## Verification Gates

- **Unit Tests (`src/engine/uorMultiCoreSingleStream.test.ts`):** `3/3` PASS (`1279.96 ms`)
  - Zero FP opcodes in both barrier and core WASM modules (`fp_core=0`, `fp_bar=0`)
  - Planted-defect detector catches injected `f32.const`
  - Live shared-memory single-stream multi-core parity (`W=1` vs `W=2` vs `W=4`)
- **Full-Model Bit-Exact Parity:** `exact=true` across ALL `W = 1, 2, 4, 8, 12, 16` vs non-shared single-thread `WasmSimd128FullUorlEngine` (`506.31 tok/s`, `1975.1 µs/tok`, `tokens_head=24,17,24,17,24,17,24,17`).
- **COOP/COEP Headers (`server.ts`):** Sends `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` (matching `public/coi-serviceworker.js`).
- **Parallel MoE Fix (`OP_TILE4_EXPERT_6` + `reduce_moe_6`):** Runs all `6` active `2I×2I` `Tile4 B4` micro-experts in parallel across `W` cores inside a single barrier with deterministic `k=0..5` `i64` merge, raising `FULL` `W=8` from `568.14` → **`1,004.22 tok/s`** and `FAST_S2_CSR4` `W=8` from `3,435.96` → **`5,891.08 raw tok/s`**.

## Exact Measured Results (`bench_test1_final.log`)

### Test 1A: Full 12-Block Single-Stream Scaling (`dram_B = 1,398,784 B`)

| `W` | `exact` | `tok/s` | `µs/tok` | `barrier_µs` | `dense_µs` | `moe_µs` | `csr_µs` | `glue_µs` |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `true` | `491.14` | `2036.1` | `0.00` | `518.6` | `1061.9` | `22.0` | `426.1` |
| 2 | `true` | `763.42` | `1309.9` | `0.09` | `285.0` | `593.3` | `10.6` | `416.7` |
| 4 | `true` | `785.62` | `1272.9` | `0.44` | `250.2` | `544.7` | `21.2` | `451.4` |
| 8 | `true` | **`1,004.22`** | `995.8` | `0.58` | `151.0` | `346.2` | `30.4` | `461.4` |
| 12 | `true` | `910.63` | `1098.1` | `0.78` | `172.9` | `408.6` | `23.7` | `486.9` |
| 16 | `true` | `864.92` | `1156.2` | `1.49` | `202.7` | `483.6` | `11.1` | `454.1` |

*Bottleneck:* Single-threaded `glue_µs` (`416.7–486.9 µs`) is `46%` of total token time at `W=8`. `dense` scales `3.43×` and `moe` scales `3.07×` at `W=8`.

### Test 1B: `Stage 3A` Fast Path (`split_block=2, csr_topk=4`, `dram_fast_B = 257,024 B`)

*Exact byte breakdown:* `l2L3HotCoreBytes=5,088,076`, `s3CayleyLutBytes=14,400`, `routedBytesPerBlock=110,592`, `csrCentroidsBytes=17,920`, `csrStage2AvgBytes=35,840`, `dram_fast_B=257,024` (`80%` early-exit blend: `478,208 B`).

| `W` | `raw_tok/s` | `µs/tok` | `dense_µs` | `moe_µs` | `csr_µs` | `glue_µs` | `ref_mtp123`\* | `ref_mtp214`\* |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `2,764.82` | `361.7` | `92.5` | `184.5` | `14.9` | `68.2` | `3,401` | `5,925` |
| 2 | `3,437.04` | `290.9` | `69.2` | `121.8` | `13.3` | `84.7` | `4,228` | `7,366` |
| 4 | `4,588.08` | `218.0` | `49.6` | `79.0` | `14.8` | `72.9` | `5,643` | `9,832` |
| 8 | **`5,891.08`** | `169.7` | `32.8` | `52.2` | `11.6` | `71.5` | `7,246` | `12,625` |
| 12 | `4,041.98` | `247.4` | `36.6` | `74.6` | `11.5` | `122.2` | `4,972` | `8,662` |
| 16 | `3,258.99` | `306.8` | `93.1` | `83.3` | `11.6` | `116.5` | `4,009` | `6,984` |

### Test 1C: `Stage 3A` `≤ 128 KiB/tok` Fast Path (`split_block=1, csr_topk=2`, `dram_fast_B = 128,512 B ≤ 131,072 B`)

*Exact byte breakdown:* `l2L3HotCoreBytes=5,088,076`, `s3CayleyLutBytes=14,400`, `routedBytesPerBlock=110,592`, `csrCentroidsBytes=17,920`, `csrStage2AvgBytes=17,920`, `dram_fast_B=128,512` (`meets128KiBFast=true`; un-folded `80%` blend `371,814 B`, `meets128KiBAt80=false`).

| `W` | `raw_tok/s` | `µs/tok` | `dense_µs` | `moe_µs` | `csr_µs` | `glue_µs` | `ref_mtp123`\* | `ref_mtp214`\* |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `5,197.80` | `192.4` | `50.1` | `87.9` | `8.8` | `44.5` | `6,393` | `11,139` |
| 2 | `8,404.12` | `119.0` | `29.5` | `48.5` | `5.0` | `35.2` | `10,337` | `18,010` |
| 4 | **`9,682.98`** | `103.3` | `19.5` | `36.2` | `4.1` | `42.4` | `11,910` | `20,751` |
| 8 | `8,800.80` | `113.6` | `18.7` | `31.8` | `5.5` | `55.9` | `10,825` | `18,860` |
| 12 | `7,497.88` | `133.4` | `19.9` | `36.9` | `5.4` | `69.4` | `9,222` | `16,068` |
| 16 | `6,487.02` | `154.2` | `34.9` | `42.2` | `5.9` | `69.8` | `7,979` | `13,902` |

*\*`ref_mtp123` and `ref_mtp214` multiply measured `raw_tok/s` by previously measured `P4-B` (`1.230`) and `P4-A` (`2.143`) AR tokens/cycle ratios for reference only. Raw single-stream `tok/s` without MTP is the primary column.*

## Key Honest Takeaways

1. **Law 0 CPU-only multi-core minimum bound (`≥ 5,000 tok/s`) IS achievable on CPU WASM SIMD128:** **`5,891.08 raw tok/s` (`W=8`, `257 KB/tok`)** and **`9,682.98 raw tok/s` (`W=4`, `128.5 KB/tok`)**, zero FP opcodes, zero MTP, bit-exact across `W=1..16`.
2. **Real intra-token scaling stops at `W=4..8` on this `67 MB` model** because `glue_µs` (`Hopf/V11-F/residual/router` + sync) is still single-threaded (`42–56 µs` at `FAST_S1_CSR2`, `461 µs` at `FULL`).
3. **Budget gap still open on full un-folded depth:** The `12`-block un-folded `P4B` model reads `1,398,784 B/tok` at full depth (`371,814 B/tok` at `80%` early exit under `FAST_S1_CSR2`), so a real `35B` model **must** reduce per-layer active bytes via `UOR-ADDR` tiling + `Cl(0,6)` reuse + `Stage 3A/3B` folding (tested in Test 2).
