# Postmortem — Failed Pivot (`UORQ40` Dense Layout & `P7-L2A` `P4B` Detour)

**Date:** 2026-12-23
**Status:** Preserved honestly on `main` (NOT reverted) and tagged `archive/failed-pivot-p7l2a-stage3a`.
**Preserved Files (9):**
- `uor-r4-native/crates/uor-r4-core/src/{model.rs,stage3.rs,v10.rs,v10/tests.rs}`
- `uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs`
- `src/engine/{uorLutLoader.ts,uorlV10E8.ts,uorlV10E8.test.ts,uorlWasmSimd128Full.ts}`

---

## What Happened (Zero Sugar-Coating)

Two compounding mistakes broke alignment with the canonical R4 architecture:

### Mistake 1 — `UORQ40` (`P7-L0..L1F`) Violated the `≤ 128 KB/tok` & Multi-Core CPU Spec
- `UORQ40` (`e5_polish512_step256`, `4,998,838,666 B`, `21/30` coding `pass@1`, `val_nll=2.4445`) proved that `Qwen4-35B-A3B` capability survives zero-FP, zero-softmax integer arithmetic.
- **However**, it copied Qwen4's **dense 40-layer transformer layout**, reading **`~1,141 MB/token`** (`938.7 MB` hot core + `93 MB` `output.weight` + `109 MB` MoE) — **~9,000× over** the `≤ 128 KB/token` DRAM read budget — and served on **1 single WASM thread** (`0.48 → 0.84` live chat / `0.79 → 1.33 tok/s` 40L parity).
- Worse, `P7-L1F` then spent effort chasing Apple Metal WebGPU instead of enforcing the mandatory **CPU-only multi-core `COOP/COEP` `SharedArrayBuffer` WASM SIMD128 `≥ 5,000 tok/s` minimum bound**.
- **Consequence:** `UORQ40` is **frozen as a reference/teacher artifact only**. No further dense `> 1 MB/tok` serving extensions are permitted.

### Mistake 2 — `P7-L2A` Wired `Stage 3A` Then Attempted to Train It on Abandoned `P4B`
- `P7-L2A` implemented `Stage 3A` (`V10_FLAG_STAGE3A = 1 << 18`) early-exit parameters, serialization, Rust forward gating, and hand-assembled WASM SIMD128 (`FN_STAGE3A_GATE_SCORE = 31`).
- Before being stopped by Casey, the plan was about to fine-tune and benchmark `Stage 3A` on the abandoned **`P4B-All5-32K-MTP4-CSR.uor-lut`** toy checkpoint (`0/30` coding `pass@1`, `val_nll=4.2620`) just to hit a `5k+ tok/s` benchmark number — repeating the exact cycle of shipping toy numbers detached from frontier capability.
- **Consequence:** Zero GPU training steps were run on `P4B`. These 9 files are **not reverted** so the failure stays permanently visible in git history, and the verified `Stage 3A` container/WASM primitives (`V10_FLAG_STAGE3A`, `FN_STAGE3A_GATE_SCORE`) are reused only inside the unified multi-tiered spherical harmonic test harness (**Test 1**).

### Mistake 3 — Single-Thread Framing & Assumed Estimates
- After context compaction, prior replies treated single-threaded CPU WASM (`1W`) as a hard ceiling and used unverified phrasing ("initial calculations assumed...") instead of citing exact tensor formulas, `COOP/COEP` `SharedArrayBuffer` multi-core execution (`lens-serving.md §S6`, `lens-studio.md §S5`), the `~25–128 KB/tok` product-key gather budget (`lens-serving.md §S5`), and one-pass `UOR-ADDR` tiling instead of gradient descent (`uor-r4-complete-roadmap.md §Stage 5 Lever 2`).

---

## Corrective Lock Enforced Going Forward
See `docs/ARCHITECTURE_LOCK.md` (wired as **Law 0** in `AGENTS.md`). Every model, format, and benchmark must enforce:
1. Pure multi-tiered spherical harmonic format with **`≤ 128 KB/tok` exact non-cache DRAM read**.
2. **All-core** `COOP/COEP` `SharedArrayBuffer` WASM SIMD128 single-stream execution (`≥ 5,000 tok/s` floor, `10,000+ tok/s` target, CPU-only).
3. **One-pass tiling instead of gradient** for capacity/knowledge; frozen-bank KL + RLVR healing only on the compact active core.
4. **Zero assumed numbers** — exact tensor formulas or measured hardware receipts only.
