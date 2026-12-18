# UOR-R4 Two-Lane Autonomous Launch Prompts

Use both lanes in parallel without blocking one on the other:
- **Lane 1 (`wick` GPU — Claude):** Owns `uor-r4-native/` and `experiments/` exclusively (zero `src/` edits).
- **Lane 2 (Studio / Offline Data / Codebooks — Antigravity `/goal`):** Owns `src/`, `scripts/lane2/`, and `docs/` exclusively (zero `uor-r4-native/` or `experiments/` edits).

Every change on both lanes must obey `docs/uor-r4-complete-roadmap.md` and pass bit-exact / receipt gates with zero silent degradation.

---

## Prompt 1 — Paste Into Claude on `wick` (Lane 1 Autonomous Master Prompt)

```text
Studio Ruling & Autonomous Lane 1 Plan (Execute End-to-End with Strict Self-Healing Gates):

Strict Lane Boundary:
- You own `uor-r4-native/` and `experiments/` only. NEVER edit `src/`, `scripts/lane2/`, or `package-lock.json`.
- Never relax a passing bar, never skip NaN/Inf/parity checks, and automatically revert any optimization attempt that fails its benchmark or exactness check rather than stacking workarounds.

Phase A — Fix & Merge B2 Immediately (No Extra Diagnosis Round):
1. Fix B2(c)'s commit-split row-skip condition in `uor-r4-native`: do not skip re-quantizing expert rows solely because `grad == 0`. Under AdamW (`m != 0` or weight decay), a row's float shadow still changes when its step gradient is zero; quantize every row whose shadow can update (or run the fast parallel quantize pass across all expert rows, since B2(c) already cut commit from 41 -> 23 ms) so bit-exact parity matches `main`.
2. Updated B2 gates (dropping the invalid 100-step prose repeatability gate where `main` itself diverges past step 20):
   - Keep P0, S1 (13 legacy smokes), S2/X1 (20-step smoke byte-identical), R1 (0-step V11-F resume parity + WO-04 12/12), and step-1 `--grad-compare` (0 differing bits).
   - Replace X2 with 20-step `X2-recall` and 20-step `X2-prose`, both matching `main` weights byte for byte.
   - Run G1, G2 (planted commit defect), C1, and N1 (2,000-step prose run within `main + 0.005` val NLL and ~1.5x+ B1 throughput).
3. Merge B2 into `main`, verify clean `main`, and stop briefly only if any gate hard-fails after the commit-split fix.

Phase B — Lock Stage 1.5 & Switch to Lean R&D Gate Policy:
1. Run the 30-minute Stage 1.5 Two-Stage prose+recall verification on the new B2 binary (`WO-04` 12/12 green) and lock Stage 1.5.
2. Skip B3 micro-tuning on legacy E8.
3. From Stage 2B onward, switch to the **Lean R&D Gate Policy** on feature branches: run core unit tests + step-1 `--grad-compare` (0 mismatches) + active `WO-04` parity (~3 min per R&D loop). Reserve the 13 legacy `S1..V11-D` smoke tests strictly for final milestone merges to `main`.

Phase C — Stage 2B Native Hopf 2I + Cayley Metric on 4090 Tensor Cores (`bmma`/`INT8`):
1. Build Stage 2B on branch `stage2b-hopf-2i` directly for Ada Lovelace (`SM 8.9`, RTX 4090):
   - Forward `Z/256Z` bit-plane products (`2I` Hopf `<= 2.5 bpw` + Cayley integer distance LUT from `0..5` hops) executed via `mma.sync ... b1.b1.s32.xor.popc`/`and.popc` or `INT8 wmma` Tensor Cores (zero float matmuls, zero softmax).
   - Keep backward `dy` in block-scaled INT8 on `INT8` Tensor Cores so gradient fidelity never degrades at scale.
   - Replace the 48-block serial `mode 10` memory scan with a chunkwise-parallel linear scan saturating all 128 SMs, verified numerically against the sequential baseline.
2. Gate Stage 2B against the pre-registered `hopf-retained-fibre-test` (`30 base x 4 fibre` vs base-only and permuted-fibre controls at matched active bytes), `--grad-compare`, and `WO-04` browser parity before merging to `main` (running full milestone merge gates on final merge).

Report concisely after B2 merges, after Stage 1.5 locks, and when Stage 2B passes (or immediately with logs if any hard falsification occurs).
```

---

## Prompt 2 — Paste Into Antigravity (`/goal`) for Lane 2 Wave 2

```text
/goal Execute Lane 2 Wave 2 of UOR-R4 (`docs/uor-r4-complete-roadmap.md`) strictly in parallel with Lane 1 (`wick`). Never touch `uor-r4-native/`, `experiments/`, or `package-lock.json`.

Objectives:
1. Wire `UorAddrTileBank` (`src/engine/uorAddrCodebook.ts`) and 4–8 token batched decode support into `src/engine/uorNativeWorker.ts` and `src/engine/uorOpfsStore.ts` so Stage 3C canonical `8x8` tile packages load and verify seamlessly via OPFS `OpfsChunkPager` with zero main-thread stalls.
2. Upgrade `scripts/lane2/distill_and_rlvr.py` with streaming corpus chunking + deterministic `UORD` v1 shard manifest export and multi-process RLVR Python grading benchmarks.
3. Surface live OPFS chunk-pager cache hits/bytes and `UOR-ADDR` tile deduplication stats cleanly in Studio's telemetry/Settings view without cluttering the chat input bar.
4. Self-healing verification after every edit: run `bash scripts/lane2/verify_lane2.sh` and fix any failure before proceeding. Once green, push `src/` + `scripts/` + `docs/` only to `main`, wait for GitHub Pages deploy success, and run live browser QA verifying 0 console errors and 0 page errors.
```
