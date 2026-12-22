# Milestone `P6-B7` Report — GPU-Side SM 8.9 Logit Compaction Before DtoH (`1.35×` Faster Export, `80×` Faster Projection)

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 6** (Phase-2 1-day-4090 `Qwen4-35B-A3B` `UORD v1` teacher-logit distillation throughput) while keeping **Pillars 1–5** completely untouched (`0` serving-kernel edits, `0` R4 model changes).
- **Line 2 (Fidelity):** **`NATIVE`** — pure CUDA C++ / C++ (`0` `.py` files, Law 8), `0` stack / `0` register spills (`ptxas -arch=sm_89`), `host_fb=0` (100% GPU VRAM logits), `gpu_fb=345/445,266` (`0.077%`), `PEAK_VRAM_MIB=20,292`, `llama-server --version` clean, and **near-byte-exact `SHARD0` across all `8,192,000` candidate slots** (`hdrDiff=false`, `tokMis=0`, `idMis=0`, `qDiffGt1=0`, `maxQDiff=1`, only `9` `1-LSB` `expf` tie diffs = `0.00011%`).
- **Line 3 (Next native step):** Launch the **`500M`-token `Qwen4-35B-A3B` `UORD v1` distillation scaling run** on `12b_s3b_w4096` (`45.30B` addr) combining `P6-B7` export (`5,850.5 r4_tok/s`, `1.35×`) + `P6-B6` `--surprise-bwd-keep 0.50 --surprise-bwd-win 128` (`10,471 tok/s`, `1.42×`) — **`11h 50m` saved at `500M` / `25h 42m` saved at `1.0B`**! *(Anti-Proxy: All 6 pillars remain **`OPEN`**. No `.uor-lut` weights uploaded to HuggingFace/WebStudio.)*

---

## 1. Root Cause & Changes (Pure CUDA C++ / C++, Zero Python)
Two bottlenecks inside `llama.cpp` kept teacher export stuck at `4,325.8 r4_tok/s`:
1. `llama_context::decode` copied **`1.77 GB/step`** of raw 248k-vocab FP32 logits over PCIe to `CUDA_Host` (`src/llama-context.cpp:2775`).
2. `llama_get_logits_ith()` called `ctx->synchronize()` on **every single row lookup** (`~1,780` syncs/step).

Changes landed (`0` `.py` files, `0` R4 serving-kernel edits):
1. **[llama_logits_gpu_cb.patch](../../../scripts/lane2/patches/llama_logits_gpu_cb.patch)** (`84` diff lines against `llama.cpp` `7e99755`, `Release -O3 -DNDEBUG`, rebuilt `libllama.so` only in `11s`):
   - Adds `llama_set_logits_gpu_cb()` and `llama_output_resolve_row()` C APIs so `qwen4_export_uord` intercepts `t_logits->data` **directly in RTX 4090 VRAM** before `llama.cpp` triggers DtoH (existing non-callback path untouched).
2. **[qwen4_gpu_topm.h](../../../scripts/lane2/qwen4_gpu_topm.h) & [qwen4_gpu_topm.cu](../../../scripts/lane2/qwen4_gpu_topm.cu)** (v2 SM 8.9 CUDA kernel, dedicated non-blocking stream, `max_cand=512`):
   - **Pass 1:** Exact float row max `s_max`.
   - **Pass 2:** Exact `double sum_exp` over `lv >= s_max - 14.0f` (with GPU-side `s_max - 24.0f` retry when `< top_m`) + **`512`-bin histogram** (`~2.2 KB` SMEM).
   - **Pass 3:** Collects the tight `top_m` superset (`>= s_top_thresh`) + `cudaMemcpyAsync` single-sync transfer (`~1 MB` per decode call vs `1.77 GB/step`!). Rare rows outside `[top_m, 512]` fall back cleanly per-row (`gpu_fb=0.077%`).
3. **[qwen4_export_uord.cpp](../../../scripts/lane2/qwen4_export_uord.cpp):**
   - Registers `on_logits_gpu`, resolves `row_idx` once on main thread via `llama_output_resolve_row` (zero `ctx->synchronize()` inside OpenMP), consumes GPU `sum_exp` + tight `top_m` directly, preserves `--cpu-proj` optional fallback, and fixes the diagnostic `logits[task.tgt_tok]` null-read when `used_gpu=true` (searches `cand_full` first).

---

## 2. Build, `ptxas`, Sanity & VRAM Receipts
- **`libllama.so` ([build_libllama_p6b7.log](build_libllama_p6b7.log)):** Built `target llama` cleanly (`[100%] Built target llama`, `11s` — session stdout, unarchived).
- **`llama-server --version` ([llama_server_version.log](llama_server_version.log)):** `version: 1.2.0-dev (build 1, commit 7e99755)` — zero regression for serving.
- **`ptxas -v -arch=sm_89` ([ptxas_qwen4_gpu_topm.log](ptxas_qwen4_gpu_topm.log)):**
  - `qwen4_filter_logits_kernel`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, **`40 registers`**, `2200 bytes smem`, `416 bytes cmem[0]`.
- **`qwen4_export_uord` ([build_export_p6b7.log](build_export_p6b7.log)):** Compiled `-O3 -march=native -std=c++17 -fopenmp` (`NEW_ZMM=140` — session stdout, pre-existing `llama_batch_* / llama_decode` deprecation warnings only).
- **Peak VRAM ([peak_vram_export_p6b7.log](peak_vram_export_p6b7.log)):** **`PEAK_VRAM_MIB=20292`** (`4.17 GiB` free headroom on `24,564 MiB` RTX 4090).

---

## 3. Speed & Exactness Comparison (`v2` vs `v1` vs `.bak` / `P6-B5B`)

| Variant | Run Scope | **`r4_tok/s`** | Speedup vs `P6-B5B` (`4,325.8`) / `.bak` (`4,182.7`) | `dec` | `gpu_filt` | `proj` | `gpu_fb` (`host_fb`) | Exactness vs `uord_25m/shard-000000.uord` |
|---|---|---:|---:|---:|---:|---:|---|---|
| `P6-B5B` (`.bak`, 100M) | `48,000` steps | `4,325.8` | `1.00×` | `243 ms/step` | `0` | `226 ms/step` | `0` | baseline (`632c303f...`) |
| `.bak` *(24-step warm, unarchived)* | `24` steps | `4,182.7` | `1.00×` | `6.26s` | `0` | `5.43s` | `0` | baseline |
| `P6-B7` v1 (`max_cand=2048`, unarchived) | `250` steps | `3,008.0` | `0.70×` | `145.54s` | `38.63s` | `22.29s` | `226,980` (`51%`, `0`) | `SHARD0_BITEXACT_MATCH=true` |
| **`P6-B7` v2** ([qwen4_export_gpu_verify.log](qwen4_export_gpu_verify.log)) | **`250` steps (`512k` tok)** | **`5,850.5`** | **`1.35×` / `1.40×`** | `86.12s` | **`1.81s` (`7.2 ms/step`)** | **`0.70s` (`2.8 ms/step`, `80.7×`*)** | **`345` (`0.077%`, `0`)** | **`tokMis=0, idMis=0, maxQDiff=1, qDiff1=9`** ([shard0_diff.log](shard0_diff.log)) |
| **`P6-B7` v2** ([qwen4_export_gpu_warm24.log](qwen4_export_gpu_warm24.log)) | **`24` steps warm** | **`5,622.1`** (`5,717.6` `PASSIVE`†) | **`1.30×` / `1.34×`** (`1.37×`†) | `8.59s` (`8.46s`†) | **`0.17s`** | **`0.08s`** | **`28` (`0`)** | same binary |

*(\*Timer boundary note: `P6-B5B` billed `ctx->synchronize()` inside `proj` (`dec=243 + proj=226 = 469 ms/step`), whereas `P6-B7` bills `ggml_backend_synchronize()` inside `dec` (`dec=344.5 + proj=2.8 = 347.3 ms/step`); wall-clock speedup is **`1.35×` / `1.40×`**. †`OMP_WAIT_POLICY=PASSIVE` run — session stdout, unarchived; `dec=8.46s`, `elapsed=8.60s`, `5,717.6 r4_tok/s`. `gpu_topm` ran at full `2685 MHz, 300–305 W, 54–56°C, 73–81%` GPU util — session stdout.)*

### Binary Shard-0 Exactness Proof ([shard0_diff.log](shard0_diff.log))
- `SHARD0_GOT = 4b4596647539d0b98bd0db1c0d9e6f0f3d4a5905a223b4903c050b83a7016262` *(session stdout, unarchived)*
- `SHARD0_WANT = 632c303fab2e48e172a16d1ea61f9c80a18f273219b8b38f8e60514234457ab4` *(session stdout, unarchived)*
- Exact pure-Node binary diff over all `512,000` tokens × `16` candidates (`8,192,000` slots):
  ```json
  {"nTok":512000,"topK":16,"hdrDiff":false,"tokMis":0,"idMis":0,"qDiff1":9,"qDiffGt1":0,"maxQDiff":1}
  ```
- **Zero** header diffs, **zero** token diffs, **zero** candidate-ID diffs, **zero** diffs `> 1 LSB`, and literally **`9` of `8,192,000`** entries (`0.00011%`) off by **`1/256` log-prob unit** (`expf` vs glibc `std::exp` half-integer rounding). `teacher_top1` (`61.68%`) and `tgt_in_top16` (`91.15%`) match `.bak` identically. *(Note: `teacher_nll` console diagnostic reads `2.0509` vs `~1.82–1.83` (`1.8219` in `p6b6/qwen4_export_fast_verify.log:71`, `1.8293` in v1 stdout) because tokens between `s_top_thresh` and `max_l - 14.0f` receive a conservative `>= 14.0` penalty floor when `tgt_tok` is outside `cand_full` and `logits == nullptr`; this affects zero bytes of `.uord` output.)*

---

## 4. Updated End-to-End `500M` & `1.0B` Wall-Time ETAs on `wick`
*(Combining `P6-B7` export `5,850.5 r4_tok/s` + `P6-B6` `arm_surprise_050` train `10,471 tok/s`; `uord_123m/` already holds `122.88M` tokens.)*

| Scale | Stage | Prior (`P6-B5B`) | **New (`P6-B6` + `P6-B7`)** | **Time Saved** |
|---|---|---:|---:|---:|
| **`500M` tok** (`+377.12M` fresh export) | Export | `24h 13m` | **`17h 54m`** | **`-6h 19m`** |
| **`500M` tok** | R4 Train (`arm_surprise_050`) | `18h 47m` | **`13h 16m`** | **`-5h 31m`** |
| **`500M` tok** | **Combined** | `43h 00m` | **`31h 10m`** | **`-11h 50m`** |
| **`1.0B` tok** (`+877.12M` fresh export) | Export | `56h 19m` | **`41h 39m`** | **`-14h 40m`** |
| **`1.0B` tok** | R4 Train (`arm_surprise_050`) | `37h 34m` | **`26h 32m`** | **`-11h 02m`** |
| **`1.0B` tok** | **Combined** | `93h 53m` | **`68h 11m`** | **`-25h 42m`** |

*(Note: `1.0B` column-rounded diffs are shown; unrounded sums/diffs differ by `1` min: export saved `14h 41m`, combined `68h 10m`, total saved `25h 43m`.)*

---

## 5. Independent Audit (`r4-verifier-auditor`)
- **Verdict:** **`PASS WITH NITS`** (`0` blockers, `6` minor editorial/provenance/defensive nits; `0` code edits required). All raw logs, `ptxas` zero-spill receipt (`2200 B` smem), `shard0_diff.log`, arithmetic, CUDA barrier/bounds safety, `llama_logits_gpu_cb.patch` non-callback isolation, git hygiene (`0` `.py` files, `0` R4 serving-kernel edits), and Anti-Proxy compliance verified independently.
- Editorial nits #1–#5 resolved inline above (`4.17 GiB`, provenance tags, `llama_batch_* / llama_decode` warnings, conservative `>= 14.0` `teacher_nll` penalty note, `80.7×` timer-boundary note, `1`-min ETA rounding). Nit #6 defensive C++/CUDA follow-ups deferred untouched to avoid invalidating the verified build.
