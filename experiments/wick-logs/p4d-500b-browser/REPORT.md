# Milestone `P4-D` Report — `509.61B` `< 5 GB` Multi-Domain `UORT v2` Bank, WASM SIMD128 Push & WebStudio Integration

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 4, and 5** — `Z/256Z` WASM SIMD128 throughput kernels (`4`-row tiled int4/uint4 matvec, `2× ty`-tiled `tile4` matvec, transposed `i64x2` `S³` step, branchless division-free `V11-F` Hopf step, bulk `memory.fill`, in-WASM `greedy_decode_exact_wasm` loop), `45`-domain **`509.61B`** `UORT v2` shard bank (**`1.11 GiB`**, `< 5 GB` total budget, `< 1 GB` hot core), and OPFS multi-domain streaming in WebStudio.
- **Line 2 (Fidelity):** **`NATIVE`** — zero softmax/exp/dense FP matmul in serving, 100% bit-exact `GPU == CPU == Disk == Browser WASM SIMD128` (`exact_match=true` across every `1W` and `W=4/8/16` pool benchmark), real SHA-256 verification on all `45/45` shards + tamper rejection.
- **Line 3 (Next native step):** Phase 4 complete on `main` + live GitHub Pages QA; next is **Phase 5** (multi-billion-token code-heavy `32k+` pretraining, `1,000+ tok/s` single-stream WebGPU `countOneBits` + Stage 3A `φ`-scale early exit, and `1T` `89`-domain `2.20 GiB` scaling).

---

## 1. `45`-Domain `509.61B` `UORT v2` Multi-Domain Shard Bank (`wick:/mnt/nvme2tb/claude/uor-native/runs/p4d-500b-bank/`)

- **Rust population (`populate_45d.log`):**
  - `domains=45/45 verified`, `disk=1139.59 MiB (1,194,949,800 B / 1.11 GiB / 1.195 GB decimal, < 5 GB budget)`.
  - `wall=4.5126s (252.5 MB/s)`, `peak_rss=72.2 MiB`, `eff_bpw=0.018759`, `addressable=509,607,936,000 (509.61B)`.
  - Projected `1T`: `89` domains = **`2.20 GiB`** (`2,363,345,160 B`, still `< 5 GB`!).
- **TypeScript verification (`verify_45d_ts.log`):**
  - `parseAndVerifyUorAddrV2Buffer`: **`45/45 shards PASS`**, `sum_bytes=1,194,949,800 (match_manifest=true)`.
  - `TAMPER_REJECTED`: 1-bit flip on `domain_000.uort` caught immediately (`UORT v2 shard SHA-256 mismatch (expected 32bcaeb2...c9, got 32bcaeb2...c8)`).

---

## 2. Unloaded `wick` WASM SIMD128 Serving Benchmarks (`bench_p4d_wick.log`, `load avg 0.70 → 0.90`)

Every result verified **100% token-for-token identical** (`exact_vs_old=true` / `exact_match=true`) against the pre-`P4-D` baseline (`OLD 1W forwardStep`).

| Model | `OLD 1W` (`forwardStep`) | `NEW 1W` (`greedyDecodeExact`) | `NEW 1W` (`specDefault`) | `Pool W=4` (`16×32`) | `Pool W=8` (`16×32`) | `Pool W=16` (`16×32`) | Exact Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **`P4A-All5-15k-Distill` (`4k`, `35.74 MB`)** | `459.45 tok/s` (`456.27..461.78`) | **`522.06 tok/s`** (`+13.6%`, `521.29..522.36`) | **`520.57 tok/s`** (`acc=45/46`) | **`1,778.78 tok/s`** (`287.84ms`) | **`3,363.09 tok/s`** (`152.24ms`, **`+15.7%` vs `P3-C W=8`**) | **`4,086.86 tok/s`** (`125.28ms`, **`+40.6%` vs `P3-C W=8` peak**) | **`100%` exact** |
| **`P4C-RLVR-Replay-32K` (`32k`, `67.17 MB`)** | `439.85 tok/s` (`434.20..440.82`) | **`518.03 tok/s`** (`+17.8%`, `517.08..518.27`) | **`510.50 tok/s`** (`acc=1/32`) | **`1,732.38 tok/s`** (`295.55ms`) | **`2,924.60 tok/s`** (`175.07ms`) | **`4,285.94 tok/s`** (`119.46ms`, **`+47.5%` vs `P3-C W=8` peak**) | **`100%` exact** |

*(Honest note: full-depth 12-block single-stream CPU WASM SIMD128 reached **`522.06 tok/s`** (`4k`) / **`518.03 tok/s`** (`32k`) — virtually zero slowdown at `8×` larger vocabulary thanks to `256`-cell CSR `topk=8`! Reaching `1,000+ tok/s` on a single stream requires WebGPU `countOneBits` or Stage 3A `φ`-scale early exit in Phase 5. Batched `B=4` CPU speculative verification is intentionally kept opt-in behind `{ preferBatch4?: boolean }` defaulting to `false` after proving slower on 1 thread. Iso-worker `W=8` vs `P3-C W=8` (`2,906.09 tok/s`): `+15.7%` on `4k` (`3,363.09`) and `+0.6%` on `32k` (`2,924.60`); `W=16` reaches `4,086.86` (`4k`) / `4,285.94` (`32k`).)*

---

## 3. Code Changes (`11` Files Under `src/` ONLY)
- `src/engine/uorlWasmSimd128Full.ts`: 4-row tiled int4/uint4 matvec, `2× ty`-tiled `tile4` matvec, transposed `i64x2` `S³` primary step, bulk `memory.fill`, branchless division-free `V11-F` Hopf step, `penaltyPtr` CSR fast path, `greedy_decode_exact_wasm`, `forward_and_draft_full`, opt-in `{ preferBatch4?: boolean }` on `speculativeGenerateExact`.
- `src/engine/uorParallelWasmPool.ts`: routes workers through `greedyDecodeExact` (keeping `filterWorkerExecArgv` for `tsx --test` compatibility).
- `src/engine/uorlV10E8.ts`, `src/engine/uorLutLoader.ts`, `src/engine/uorOpfsStore.ts`: `UORT v2` OPFS bank (`uor-tile-bank-v2` / `uor-manifest-v2`, `v2DomainMeta`, `uortV2Manifest`, `p4ServingMeta`, `parallelPool`).
- `src/components/ModelsView.tsx` & `src/components/OtelObservabilityView.tsx`: multi-domain `509.61B` `UORT v2` bank + `P4` serving/pool telemetry. **Chat input bar untouched** (`git diff --name-only src/components/` lists ONLY these 2 files).
- Tests updated/added: `src/engine/uorOpfsStore.test.ts`, `src/engine/uorlV10E8.test.ts`, `src/engine/agentToolHarness.test.ts` (`22 → 25` tools), `src/engine/speedUpgrades.test.ts` (`22 → 25` tools).

---

## 4. Verification Suite Results
- `git diff --stat uor-r4-native experiments`: **empty** (`0` modified files).
- `scripts/lane2/verify_lane2.sh` `[1/5]` boundary check: flagged only the pre-existing untracked local `uor-r4-native/target/` directory (Dec 17; never staged or modified).
- `[2/5]` `npm run lint` (`tsc --noEmit`): **PASS (`0` errors)**.
- `[3/5]` `npx tsx --test src/engine/*.test.ts`: **PASS (`324 pass / 0 fail / 1 skip`, `4.92s`)**.
- `[4/5]` `python3 scripts/lane2/distill_and_rlvr.py --self-test`: **`LANE2_PYTHON_SELFTEST_OK sha256=023684c7ad6b1584 shards=3 rlvr_tps=68.4 domains=6`**.
- `[5/5]` `npm run build`: **PASS (`824ms`)**.
- Rust/CUDA gates (verified on `wick` in `P4-C` commit `a0d538bf7`): `uor-r4-core` `137/137` pass, **`ALL_24_SERVING_KERNELS_ZERO_FP`**, `r1-zero` exact (`0xbee16f5a6dd04a4d`), live `WO-04` green on `P4A-15k` (`0xa1ef61dced67ed83`), `P4B-32K` (`0x49172b5d7c4c122a`), and `P4C-32K` (`0xea4a7de89e2582da`).

---

## 5. Log Checksums (`experiments/wick-logs/p4d-500b-browser/`)
- `bench_p4d_wick.log`: `afac12c904f550c0572fe31bd993895589fd69b1b82e4989bdfa657a4f91fdb9`
- `populate_45d.log`: `1814bfb045c70820a923762a33cd10a7c3b5f9b936952b25edded2f9ca2f8145`
- `verify_45d_ts.log`: `0633ab4a22653ce5a5d40febaaf68d30b82b9d192fbaae606591a11796945e20`
