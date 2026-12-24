# TG1-B: Pure-Integer `.uorlh2` Export & Zero-FP Multi-Core WASM SIMD128 Serving Receipt

- **Date:** 2026-12-24
- **Architecture:** Law 0 `--uorlh-canonical` (`UORL-H v2`, Engram OFF) — `5` physical `1P` `d=2048` blocks (`bot`, `up0`, `up1`, `top0`, `top1`), `S³ ≅ SU(2)` 9-class `χ₀..χ₈` (`L=8`), `SU(2)` Q15 Lie rotor + `S¹` Kuramoto clock, `O(1)` Q12 `V11-F`, `Stage 3B` (`S=16` causal `c-1`, `Cl⁺(0,6)` 64-frame), `5× 2I×2I` (`72,000` virtual experts, `r_e=32`, `top_k=2`), locked `TG0-A3` (`PQ B=128, K=16, M=128` + `2P` Stage-2), frozen `V32` `2P` embeddings.
- **3-Line North-Star Alignment (Law 6):**
  - Pillars: **Pillars 1–6** (pure-integer `Z/256Z` bit-plane `AND/POPCNT` + `i8x16.swizzle` WASM SIMD128, `0` FP opcodes).
  - Classification: **`NATIVE`** (Law 0 full architecture, Engram OFF).
  - Next native step: **`TG1-C`** (RTX 4090 `BF16/INT8` Tensor Core training speedup `4×–7×` + `INT4`/`INT5` activation STE QAT + trained `Stage 3A` early-exit gate + `MTP-4` serving integration) → **`TG1-D`** (coding-dense Qwen4 distillation + compiler-verified RLVR).

## 1. Exact Package Size, DRAM Budget & Build Hygiene

- **Source checkpoint:** `/mnt/nvme2tb/claude/uor-native/runs/tg1-uorlh-v2/tg1_canonical_4k_best.bin` (`TG1-A` `4,000` steps = `8,141,364` tok, FP32 STE ref: `dense_2P=4.3490`, `pq_hyb=4.6203`, `top1=31.06%`, `top5=48.76%`).
- **Exported `.uorlh2` binary** *(not committed to git)*: `/mnt/nvme2tb/claude/uor-native/runs/tg1-uorlh-v2/tg1b_canonical_4k.uorlh2`
  - **Total size:** **`78,405,520 B` (`74.77 MiB`, `0.0730 GiB << 1.000 GiB`)**
  - **Worst-case non-cache DRAM/tok (`TG1B_FULL`):** `up_S16=16465 + lo=65860 + PQ_M128=33024 + emb=1026` = **`116,375 B` (`113.65 KiB/tok ≤ 128.00 KiB/tok`)**
  - **Stage 3A fast-exit DRAM/tok (`TG1B_STAGE3A_FAST`):** `PQ_M128=33024 + emb=1026` = **`34,050 B` (`33.25 KiB/tok`)**
  - **Table checksums:** `fnv_2i=0x036333726ab24309`, `fnv_cl06=0xb51522f411ed931d`, `fnv_sig=0xe3a00017e4677529`
  - **`b_vocab` range:** `max_abs=12.5692` → stored as `Q10 int16`.
- **CUDA build (`scripts/lane2/uor_tg1_export_pack.cu` → `tg1b_nvcc.log`):**
  - `NVCC_RC=0`, `0` warnings in `uor_tg1_export_pack.cu` (2 pre-existing unused-var warnings from included `uor_q40_qat_train.cu`).
  - **`ALL_K_INT_0_0_0`:** All `28/28` `k_int_*` kernels compiled with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`.
- **WASM SIMD128 module (`scripts/lane2/tg1b_wasm_multicore.mjs`):**
  - `wasm_bytes=9139`, `valid=true`, **`fp_opcodes=0`** (verified by bytecode scanner), `mem_pages=1245`, zero external deps, zero JS `BigInt` in hot loop, exact 1-division `clz64` / `i64.clz` reciprocals replacing `15,872` serial `idivq`/tok.

## 2. Float-vs-Integer Diagnostic & Post-Hoc Quantization Sweep (`n=4,424`)

1. **Fixed-point root cause caught & fixed (`tg1b_diag_layers.log`):**
   - Initial `ReLU²` FFN clamp (`±2,560.0` in Q12) clipped `bot` (`||ref||=54,570.115`) down to `34,307.435` (`cos=0.92848`, `Q12 dense_2P=4.7699`).
   - Raising the `int64`-safe `ReLU²` clamp to `±524,287.0` in Q12 restored near-exact agreement with FP32 STE (`t=47`, post `Stage 3B c=1,2`):
     - `emb`: `cos=0.99983`, `relL2=0.0182`
     - `bot`: `cos=0.99473`, `relL2=0.1075`
     - `up_st`: `cos=0.99680`, `relL2=0.0813`
     - `top1`: `cos=0.99439`, `relL2=0.1107`
     - `hc`: `cos=0.99758`, `relL2=0.0699`
     - `Z`: `cos=0.99721`, `relL2=0.0750`
     - `logits`: `cos=0.99696`, `relL2=0.0783`

2. **Full `val_seqs` evaluation after `clz64` reciprocal optimization (`tg1b_export_eval.log`):**

| Mode | `dense_2P` | `pq_hyb` | `top1` | `top5` | `top1_in_M128` | Δ `dense_2P` vs FP32 STE |
|---|---:|---:|---:|---:|---:|---:|
| FP32 STE ref (`TG1-canonical-4k`) | `4.3490` | `4.6203` | `31.06%` | `48.76%` | — | `0.0000` |
| **`Q12-UNQUANT` (reciprocal)** | **`4.3596`** | — | **`30.99%`** | **`48.92%`** | — | **`+0.0106`** |
| `INT4` (`AP=3, RM=3`, post-hoc) | `4.8969` | `5.1514` | `22.45%` | `43.63%` | `99.48%` | `+0.5479` |
| `INT5` (`AP=4, RM=5`, post-hoc) | `4.7386` | `5.0041` | `24.32%` | `45.48%` | `99.50%` | `+0.3896` |

- **Honest Finding:** Fixed-point integer math matches FP32 STE to **`+0.0106` nats** (`-0.07 pp` top-1). The remaining `+0.39` (`INT5`) / `+0.55` (`INT4`) nat gap is **100% post-hoc activation quantization** because `TG1-A` trained with FP32 trunk activations (not `INT4`/`INT5` activation STE QAT). Closing this gap is assigned to `TG1-C`.

## 3. Bit-Exact Cross-Platform Parity & Planted-Defect Self-Test

Checks all `32` generated tokens (`prompt=[1,17,42,99,7,13,255,19]`, `gen_head=15,15,15,15,8,220,16,15,15,8,198,2`) on exact token ID, exact `Q12` logit, order-independent top-128 FNV-1a hash, `Cl⁺(0,6)` frame IDs, and `2I×2I` expert IDs:

- **`GPU == CPU` (`tg1b_parity_gpu_cpu.log`):** `0/40` mismatches (**`TG1B_PARITY_GPU_CPU_PASS`**).
- **`GPU == CPU == WASM(wick x64, AMD Ryzen 9 9950X)` (`tg1b_selftest.log`):** `W = 1, 2, 4, 8, 12, 15` → **`0/32` mismatches on ALL 6 worker counts**.
- **`GPU == CPU == WASM(Mac ARM64, Apple M1)` (`tg1b_wasm_mac.log`):** `W = 1, 2, 4, 8` → **`0/32` mismatches on ALL 4 worker counts**.
- **Planted-Defect Self-Test (`W=4`, both `wick` and Mac M1):**
  - `DEFECT_A_1P_BITFLIP` (1-bit flip in `blk[0].wq` plane 0): caught **`18/32`** mismatches.
  - `DEFECT_B_CEFF_PERTURB` (`+64` on `blk[0].c_eff[0]`): caught **`32/32`** mismatches.
  - Result: **`SELFTEST PASS`**.

## 4. Single-Stream Intra-Token CPU-Only Serving Benchmarks (Raw Measured)

### A. `wick` — AMD Ryzen 9 9950X 16-Core (`tg1b_wasm_wick.log`, `steps=256, warmup=32`)

> **Contention disclosure:** `loadavg=16.35,9.83,4.95` during the run due to an unrelated external `python3` process using `~1040%` CPU (`~10.4` of `16` physical cores). We did not touch that process. Idle-host `wick` numbers remain to be re-measured once that host job ends.

| `W` | `TG1B_FULL` tok/s | `us/tok` | `emb` | `bot` | `top0` | `moeLo` | `top1` | `up_s16` | `ro` | `TG1B_STAGE3A_FAST` tok/s | `us/tok` | `EST_80_20_FROM_MEASURED` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `328.4` | `3045.5` | `15.1` | `700.2` | `666.6` | `300.9` | `651.5` | `263.3` | `442.1` | `925.2` | `1080.9` | `678.5 tok/s` |
| `2` | `573.4` | `1743.8` | `13.1` | `383.7` | `365.6` | `170.9` | `378.9` | `153.2` | `276.5` | `1642.2` | `608.9` | `1196.3 tok/s` |
| `4` | `996.9` | `1003.1` | `11.5` | `220.5` | `207.0` | `100.0` | `205.9` | `92.2` | `165.3` | `3325.9` | `300.7` | `2266.8 tok/s` |
| **`8`** | **`1322.3`** | **`756.2`** | `11.6` | `154.7` | `151.4` | `79.9` | `144.9` | `82.3` | `130.6` | `3030.9` | `329.9` | `2408.5 tok/s` |
| `12` | `1158.6` | `863.1` | `14.9` | `179.8` | `183.6` | `84.3` | `168.1` | `84.6` | `147.1` | `3320.1` | `301.2` | `2417.9 tok/s` |
| **`15`** | `1164.7` | `858.6` | `14.2` | `194.5` | `173.0` | `80.3` | `164.0` | `85.6` | `146.3` | **`3683.4`** | **`271.5`** | **`2571.3 tok/s`** |

### B. Mac — Apple M1 ARM64 (`tg1b_wasm_mac.log`, `steps=128, warmup=16`, `loadavg=2.06..7.71`)

| `W` | `TG1B_FULL` tok/s | `us/tok` | `TG1B_STAGE3A_FAST` tok/s | `us/tok` | `EST_80_20_FROM_MEASURED` | `bar_us` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `402.8` | `2482.7` | `1243.4` | `804.2` | `877.3 tok/s` | `0.00` |
| **`2`** | **`623.2`** | **`1604.7`** | **`1863.3`** | **`536.7`** | **`1332.8 tok/s`** | `0.30` |
| `4` | `545.4` | `1833.5` | `1532.1` | `652.7` | `1125.0 tok/s` | `0.68` |
| `8` | `14.3` | `70144.8` | `44.6` | `22405.3` | `31.3 tok/s` | `2678.27` |

*(Apple M1 has 4 P-cores + 4 E-cores; `W=8` spin-workers + 1 main thread = 9 threads oversubscribes all 8 cores, driving `bar_us=2678.27 µs`. Best topology is `W=2` P-cores under Node spin-wait.)*

## 5. Honest Open Gaps & Next Steps

1. **Speed vs Law 0 `≥ 5,000 tok/s` CPU floor:** Under heavy external `wick` contention (`~10.4` cores busy), `TG1B_STAGE3A_FAST` reached **`3,683.4 tok/s`** (`271.5 µs`) and `TG1B_FULL` reached **`1,322.3 tok/s`** (`756.2 µs`). Still needs (a) idle-host re-measure on `wick`, (b) trained `Stage 3A` early-exit gate + `MTP-4` speculative serving (`γ=4`), and (c) parallelizing `rmsnorm`/`quant_act_planes` or compacting Lower-R4 fast width (`d=512–1024` fast path) if idle-host `TG1B_STAGE3A_FAST` stays `< 5,000 tok/s`.
2. **Post-hoc activation quantization (`+0.39` to `+0.55` nats):** Fixed-point math is verified exact (`+0.0106` nats); eliminating the remaining gap requires `INT4`/`INT5` activation STE QAT in `TG1-C`.
3. **Browser `COOP/COEP` integration & coding capability (`pass@1`):** `tg1b_wasm_multicore.mjs` proves pure-integer Node `worker_threads` + `SharedArrayBuffer` WASM SIMD128 parity; browser Worker/Studio wiring and coding distillation + RLVR (`TG1-C`/`TG1-D`) remain open.
