# Milestone `P6-B8A` Report — `250M`-Token Cumulative `Qwen4-35B-A3B` Distillation & Hard Decision Gate Pivot

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 6** (controlled `123M → 250M` scaling check of `100%` `Qwen4-35B-A3B` `UORD v1` distillation on `12b_s3b_w4096`) while preserving **Pillars 1–5** bit-exact (`GPU == CPU == Disk == Browser WASM SIMD128 == Scalar BigInt`).
- **Line 2 (Fidelity):** **`NATIVE`** — all 5 pillars active (`12b_s3b_w4096`: `12` blocks, `d=2048, ro_dim=2048, s_inter=4096`, Stage 3B `(4,4,4)@8`, `S³` 9-class `L_max=8`, `V11-F mode 10`, `2I×2I` MoE = `45.30B` addressable params, `UOR-ADDR Tile4 B_4` `335.5 MB` hot core). **Anti-Proxy Compliance:** All 6 North Star pillars remain **`OPEN`**. This milestone retires **ONLY** (a) from-scratch 12-block blank-trunk token distillation scaling (`500M`/`1B`) and (b) long-horizon `--surprise-bwd-keep 0.50` top-50% backward compaction (which drifted `VAL` worse over `36k` steps).
- **Line 3 (Next native step):** **Hard Pivot to Direct 40-Layer Geometric Weight Transfer (`Stage L0`):** Stop exporting `500M–1B` tokens to teach a blank 12-block trunk from scratch. Run surgical `Stage L0` probes directly on `Qwen4-35B-A3B` (`blk.1` `11 GB` PLE ablation, real `40×256` MoE `Tile4 B_4`/`Ham2` packing eval, and `blk.3` zero-softmax `S³` replacement feasibility). *(No `.uor-lut` weights uploaded to HuggingFace or WebStudio.)*

---

## 1. Pipeline Overview & Artifacts (Zero Python, Zero Serving-Kernel Edits)
- **Stage 1 (`qwen4_export_uord` GPU top-`M`, `P6-B7` binary):** Exported **`126,976,000` fresh non-overlapping `Qwen4-35B-A3B` tokens** (`start-step=60000`, `num-steps=62000`, `248` shards, `12,697,613,888 B`) in **`23,022.67s`** (`6h 23m 43s`) at **`5,515.3 r4_tok/s`** (`qwen_decode_rate=4,847.6 q_tok/s`, `aligned=86.64%`, `teacher_top1=61.31%`, `tgt_in_top16=91.08%`, `gpu_filt=446.51s`, `proj=173.13s`, `gpu_fb=95,511`, **`host_fb=0`**, **`PEAK_VRAM_MIB=20292`**). See [qwen4_uord_127m_summary.log](qwen4_uord_127m_summary.log) and [peak_vram_export.log](peak_vram_export.log).
- **Stage 2 (`merge_uord_manifests.mjs`):** Merged `uord_123m + uord_127m → uord_250m` (`488` shards, **`249,856,000` tokens**, `24,985,627,328 B`, `manifestSha256=05b10f11c7eba2099423f5ebc5d11e37dc37d09d5f63102872bfaf0e5d4b54db`). See [merge_uord_250m.log](merge_uord_250m.log).
- **Stage 3A (Aborted Ablation — Biased `--surprise-bwd-keep 0.50`, `lr=0.0003`):** Stopped past `step 38,000/62,000` (last `VAL` eval at `step 36,000`) after `VAL NLL` climbed near-monotonically from `3.2560 → 3.3077` (`+0.0517`, minor `3.3010 → 3.2990` blip at `24k`), `Serve_Top1` fell `40.32% → 39.40%` (`-0.92 pp`), `voc_sc` dampened `41.1 (step 4k) → 37.6 (step 36k)`, and `grad_norm` rose `8.81 → 10.11`. Archived cleanly as [p6b8a_12b_w4096_250m.surprise050_aborted.log](p6b8a_12b_w4096_250m.surprise050_aborted.log).
- **Stage 3B (Canonical Unbiased Full Backward, `P6-B6` single-GEMM, `lr=0.0002`):** Resumed from `p6b5b_12b_w4096_123m.uor-lut` (`--start-cursor 122880000`, `parity=0xa220beb3ca15c5f0`, `62,000` steps, `126.98M` fresh tok → **`249.86M` cumulative `100%` `Qwen4`-distilled tokens**). Finished in **`16,592.2s`** (`4h 36m 32s`) at **`7,653 train tok/s`** (`267.62 ms/step`, steady `~7,800 tok/s`, **`PEAK_VRAM_MIB=21416`**, **`overflow_groups=0`**, `sat=0.00%`, `CSR 82.13% → 99.61%`, `trainer_commit=c58c1ec74001232299df7d99118bdaf1e2c1cb40`). See [p6b8a_12b_w4096_250m.log](p6b8a_12b_w4096_250m.log) and [peak_vram_train.log](peak_vram_train.log).
  - *(Note: Initial Stage 3 launch exited immediately on CLI validation `--save-every 15500` not dividing `--eval-every 4000`; relaunched with `--save-every 16000 --log-every 1000` saving verified checkpoints at `16k, 32k, 48k` + final `62k`.)*

---

## 2. Aborted Biased `surprise 0.50` vs Canonical Unbiased Full Backward (`n=13,156` Val Slice)

| Step | Unbiased `VAL NLL` | Unbiased `Serve_Top1` | Unbiased `est_BPB` | Aborted `surprise 0.50` `VAL NLL` | Aborted `Serve_Top1` | Unbiased Advantage |
|---:|---:|---:|---:|---:|---:|---:|
| `0` (`123M` start) | `3.2560` | `40.32%` | `1.395` | `3.2560` | `40.32%` | `0.0000` |
| `4,000` | `3.2596` | `40.25%` | `1.397` | `3.2764` | `39.87%` | `-0.0168` |
| `8,000` | `3.2541` | `40.48%` | `1.394` | `3.2793` | `39.69%` | `-0.0252` |
| `12,000` | `3.2530` | `40.27%` | `1.394` | `3.2875` | `39.62%` | `-0.0345` |
| `16,000` | `3.2488` | `40.32%` | `1.392` | `3.2921` | `39.75%` | `-0.0433` |
| `20,000` | `3.2530` | `40.15%` | `1.394` | `3.3010` | `39.37%` | `-0.0480` |
| `24,000` | `3.2467` | `40.46%` | `1.391` | `3.2990` | `39.84%` | `-0.0523` |
| `28,000` | `3.2481` | `40.25%` | `1.392` | `3.3015` | `39.42%` | `-0.0534` |
| `32,000` | `3.2432` | `40.32%` | `1.390` | `3.3038` | `39.42%` | `-0.0606` |
| `36,000` | `3.2434` | `40.48%` | `1.390` | `3.3077` | `39.40%` | `-0.0643` |
| `40,000` | `3.2448` | `40.34%` | `1.390` | — *(aborted)* | — | — |
| `44,000` | `3.2490` | `40.34%` | `1.392` | — | — | — |
| `48,000` | `3.2488` | `40.19%` | `1.392` | — | — | — |
| `52,000` | `3.2411` | `40.42%` | `1.389` | — | — | — |
| `56,000` | **`3.2374`** | `40.44%` | **`1.387`** | — | — | — |
| `60,000` | `3.2414` | `40.48%` | `1.389` | — | — | — |
| **`62,000` (final)** | **`3.2402`** | **`40.77%`** | **`1.3883`** | — | — | — |

**Diagnosis:** Long-horizon top-50% surprise compaction optimizes tail loss `E[L | top 50%]` rather than true `E[L]`, systematically dampening logit sharpness (`voc_sc: 41.1 → 37.6`) and eroding accuracy (note: Stage 3A also ran at `lr=0.0003` vs Stage 3B's `lr=0.0002`, a `1.5×` co-varying factor, though `P6-B5B` fell steeply even at `lr=0.00027→0.00012`). Unbiased full backward eliminated the drift cleanly (`grad_norm 7.86`, `voc_sc 39.5` at step `62k`, `overflow_groups=0`).

---

## 3. `250M` (`P6-B8A`) vs `123M` (`P6-B5B`) & Hard Decision Gate Verdict

| Metric | `P6-B5B` (`122.88M` tok) | **`P6-B8A` (`249.86M` tok)** | Delta |
|---|---:|---:|---:|
| **`VAL NLL` (`n=13,156`)** | `3.2567` *(step-0 reload `3.2560`)* | **`3.2402`** | `-0.0165` (`-0.51%`; `-0.0158` vs reload) |
| **`val_bpb` (export)** | `1.3953` | **`1.3883`** | `-0.0070` |
| **`Serve_Top1`** | `40.50%` | **`40.77%`** | `+0.27 pp` |
| **30-task coding `pass@1` (`py/rs/js`)** | `0/30` | **`0/30`** (`0/10` each) | `0` |
| **Live prose collapse (`pen=0`)** | `4/5` | **`4/5`** | `0` |
| **`WO-04` Bit-Exact Parity** | `0xa220beb3ca15c5f0` (`PASS`) | **`0x7bdd48edfa9336a7` (`PASS`)** | exact |

- **Bit-exact serving receipts ([contract_250m.log](contract_250m.log), [wo04_250m.log](wo04_250m.log)):** `file_bytes=335507456`, `GPU==CPU==disk==WASM SIMD128==Scalar BigInt` parity **`0x7bdd48edfa9336a7`**, `5/5` greedy prompts (`tok_match=true`, `char_match=true`), `wasm_ms=414.72` (**`77.16 tok/s`**) vs `scalar_ms=8817.45` (`3.63 tok/s`) = **`21.26×`**, `2/2` planted defects caught (`embed@1024` padding flip + `token_id+1`).
- **Live greedy outputs ([eval_pass1_p6b8a.log](eval_pass1_p6b8a.log), `41.93s`):**
  - `"The quick brown fox"` → `"es the foxes of the foxes of the foxes of the foxes of foxes in foxes. The foxes of foxes "` (`rep=1, bi=0.198`)
  - `"What is the capital of France?"` → `"\nThe 1990s, the 1990s, the 1990s, the 1990s, the 1990s, the 1990s"` (`rep=2, bi=0.19`)
  - `"Write a short poem about the sea."` → `"\n\n**The 1990s**\n\n**The 1990s**\n\n**The 1990s**\n\n**The 1990s**\n\n**The"` (`rep=2, bi=0.219`)
  - `"In mathematics, a prime number is"` → `" a prime example of a 12-year-year-year-year-year-year-year-year-year-year-year-year-year-"` (`rep=1, bi=0.213`)
- **Decision Gate Verdict — PIVOT:** Doubling `100%` `Qwen4`-distilled tokens from `123M → 250M` yielded only `-0.0165` NLL / `+0.27 pp` Top-1 and zero qualitative gain in English or coding (`pass@1 = 0/30`). We will **NOT** burn multi-day runs exporting `500M` or `1B` tokens to teach a 12-block blank trunk from scratch. Instead, we pivot immediately to **Direct 40-Layer Geometric Weight Transfer (`Stage L0`)** inheriting all `40` real `Qwen4-35B-A3B` layers directly (`30` already-recurrent O(1) DeltaNet layers + `10` sparse-attention layers + `256` MoE experts).

---

## 4. Checksums

### Checkpoints on `wick:/mnt/nvme2tb/claude/uor-native/runs/p6b8a-250m-distill/` ([sha256_p6b8a.log](sha256_p6b8a.log))
- `p6b8a_12b_w4096_250m.uor-lut`: `f2f7e3e76b897b8fe59b017d573870159c538af6477f1af88ad82ab9aa5f221c` (`0x7bdd48edfa9336a7`)
- `p6b8a_12b_w4096_250m.step16000.uor-lut`: `5c067b2622a074bebcb9151807c2c93265251a9d5cb872b4c4a3173c565b411e` (`0x85558097499f5140`)
- `p6b8a_12b_w4096_250m.step32000.uor-lut`: `e406650ee2f74a731e199b9f8417abf6499156b60e405d342430d987f4d72142` (`0x37a992d37c870657`)
- `p6b8a_12b_w4096_250m.step48000.uor-lut`: `5532b10263dfcb626247767bb0134037e8eee4ceea5d65053d4d20085e2fc6d5` (`0x1496ff9bcdce5f2f`)

## 5. Independent Audit (`r4-verifier-auditor`)
- **Verdict:** **`PASS WITH NITS`** (`0` blockers; `10/10` local log SHA-256 exact, `17/17` table rows exact, `WO-04` + both planted defects exact, Anti-Proxy & honest capability disclosures verified). All editorial/precision nits resolved inline above (`step 38,000` stop / near-monotonically, `voc_sc` `step 4k` provenance, `lr=0.0003 vs 0.0002` co-varying factor, `step-0 reload 3.2560` traceability). *(Pre-existing unchanged notes: `contract_250m.log` `re-encode equal=false` matches `P6-B5B`, `[DONE TRAIN]` prints unadvanced `next_cursor=122880000` despite loading non-overlapping `uord_127m`, and remote `.uor-lut` checksums verified via archived `sha256_p6b8a.log`.)*

### Archived Logs (`experiments/wick-logs/p6b8a-250m-distill/`)
- `contract_250m.log`: `79c41392f64dced8eafc1db5d64233e353bf4e975526d396576d0c0bf73b639b`
- `eval_pass1_p6b8a.log`: `f15e6d37a3ccb092e1b5c025e71fca4110c35893bfab3856c6bb765dac092e8d`
- `merge_uord_250m.log`: `3f423f8e3f8e65f0bcf761e9b9ff1b333cf41b22be9925d94669f75c46b3848e`
- `p6b8a_12b_w4096_250m.log`: `66704a4f656bb35061eda3247013428864beee1abd3417ac91bca44ea8cecab6`
- `p6b8a_12b_w4096_250m.surprise050_aborted.log`: `2c3a2b04b114ff812bc5ff1e9cb918ae5baf4a1b3e29ec71a9df6b67b902fd64`
- `peak_vram_export.log`: `ecab12185fcaa10a6116bbe5fe36b1959826d8a72c3242cad96cfd72600cb8fb`
- `peak_vram_train.log`: `4da73ca3e42a444f036de7773b15e26bc3d8368dcff8b249396e9c5fa2ee4b0e`
- `qwen4_uord_127m_summary.log`: `4f7a92cf0c4bf45d7055f79e13045455f2df61807623184fa9f7c4ff12f4b121`
- `sha256_p6b8a.log`: `d04ee8f0015392f422152059207e72bfec5bbd84ffb5ff4d1a0cc7729efd285d`
- `wo04_250m.log`: `940795aa77325a56554b99b762c0918b6e62797ee34707931becbc83fe68a6f9`
