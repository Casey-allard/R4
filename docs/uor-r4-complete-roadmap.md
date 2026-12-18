# UOR-R4 Complete Architecture & Scaling Roadmap

> **Status Separation Rule (Operating Rules 1–4):** Every mechanism below is strictly categorized into **Verified & Merged**, **Active on `wick`**, **Closed / Falsified**, or **Planned (Requires Receipt Before Locking)**. No planned target or bandwidth projection is claimed as measured until a receipt-backed ablation passes.

This roadmap aligns our active native work on `wick`, [docs/v11-next-steps-spec.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/docs/v11-next-steps-spec.md), and the master engineering plan in [docs/claude-handoff/r4-plan/plan.html](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/docs/claude-handoff/r4-plan/plan.html) into one continuous path toward **high-capability, `< 1 GB` instant-boot, `500–2,000+ tok/s` browser-native serving**.

---

## Track Continuity: Zero Wasted Work

Everything built and locked on `main` today is the exact foundation required by Stages 2–4:
1. **Zero-softmax integer core & `O(1)` memory (`V11-F`, `mode 10`)** eliminates the multi-GB Transformer KV cache that breaks long-context browser tabs.
2. **Rational cubic write gate** ($\beta_{\text{L3}}(z) = \tfrac{1}{2}(\tfrac{128}{128+|z|})^3$) gives us a proven, integer-exact conditional gating primitive that transfers directly to Stage 3 spatial/temporal `R4-on-R4` routing.
3. **Self-describing UORL v10 E8 + bit-exact browser contract (`WO-04`)** guarantees `GPU == CPU == Browser WASM SIMD128` parity on every checkpoint before scaling up.

---

## Stage 1 — Associative Integer Memory & Bit-Exact Container [**VERIFIED & MERGED**]

- **PRs #16–#23 on `main`:**
  - **V11-F (`mem_mode = 10`):** Cubic rational write gate + per-head learned gate bias + Q10 multi-scale head decay + `d_k = 16` tied `Q=K` + `O(1)` Q18 associative memory (`2.7931` V11-E prose val `−0.1036` below `2.8967` baseline; V11-F recall `+95.3 / +94.5 / +93.0 / +78.9 / +44.5` at `L=16..512`, `0` fuse hits).
  - **UORL v10 (`2.75 bpw` E8 expert packing):** Bit-exact `mem_mode` self-describing header flags (`bits 7..15`, PR #23).
  - **Browser Contract (`WO-04`):** `12/12` checks pass (`0` skipped) proving exact Rust-CPU == Browser WASM SIMD128 parity on `e-f10k.stamped.uor-lut`.
  - **WebStudio Serving & OPFS Prep (`2aaa61636`):** Ported `mem_mode 6..10` (bit-exact `V11-F M10`) into Full WASM SIMD128, moved `.uor-lut` inference/benchmarks off-thread into `uorNativeWorker.ts`, auto-hydrated embedded v10 tokenizers, and added `4 MiB` deduplicated `UOR-ADDR` OPFS SSD chunk storage + LRU hot-RAM pager.
- **Stage 2A SU(2) Key Rotor (`PR #24`) — [**CLOSED UNMERGED**]:**
  - Cleanly falsified per pre-registered bars (`2.7916` vs V11-F `2.7882` prose, `−8.6` recall at `L=512`). Branch `stage2a-rotor` (`1f49806`) archived as permanent record; `main` kept lean without dead `modes 11–12` kernels.

---

## Stage 1.5 — Joint Prose + Recall Baseline (`PR #25`) [**ACTIVE ON `wick`**]

- **Mixed-Curriculum Check (`mixgen`, `90%` prose + `10%` leak-free interleaved recall):**
  - Proves a single `V11-F` (`mode 10`) checkpoint maintains matched `6×2048` pure-prose fluency (`Bar 1`: `M ≤ P + 0.015`) alongside multi-lag associative recall (`Bar 2a/2b/2c`) and full `WO-04` browser parity (`Bar 3`).
- **Gate:** Passes unlock **Stage 2B** immediately on the locked V11-F base. (Post-B2 execution rule: run the ~30-min Stage 1.5 Two-Stage check cleanly, skip B3 micro-tuning on legacy `E8`, and go straight into Stage 2B.)

### Lean R&D Gate Policy [**OPERATING RULE**]
- **R&D Iteration Gate (~3 min, zero quality compromise):** Run Rust/core unit tests + `--grad-compare` (0 mismatches) + active `WO-04` browser contract test on every feature-branch change.
- **Full Milestone Merge Gate:** Reserve the 13 legacy pre-V11 smoke tests (`S1..V11-D`) and full multi-hour endurance checks exclusively for final milestone merges to `main`, eliminating ~1.5-hour gate bloat per R&D loop while keeping strict parity on active architectures.

---

## Stage 2 — Native Hopf Geometry, Harmonics & Lie Growth [**PLANNED — RECEIPT-GATED**]

### 4090 Hardware Acceleration Baseline (Built Directly Into Stage 2B+)
- **Forward `Z/256Z` Bit-Plane Execution (`and.popc` / `xor.popc` & `INT8 wmma`):** Execute discrete `2I` Hopf / `Z/256Z` bit-plane products natively on Ada Lovelace (`SM 8.9`, RTX 4090) 1-bit Binary Tensor Cores (`mma.sync ... b1.b1.s32.xor.popc`/`and.popc`, `~1,320–2,640 TOPS`) and INT8 Tensor Cores (`~660 TOPS`) instead of ~41 TOPS scalar CUDA-core popcnt — zero float matmuls and zero softmax.
- **Fidelity-Preserving Backward Gradients:** Keep backward `dy` in **block-scaled INT8** on `INT8` Tensor Cores (`W^T @ dy`, `dy^T @ x`) so 1-bit/ternary forward speed never introduces 1-bit gradient noise that degrades convergence in later stages.
- **Chunkwise-Parallel Memory Scan:** Replace the 48-block serial `T=2048` recurrence (which leaves ~62% of the 4090's 128 SMs idle) with a chunkwise-parallel scan paired with Stage 2B.

### Stage 2B — Native Hopf `S³ → S² × S¹` Weights (`≤ 2.5 bpw`)
- Replace E8 weight codes in routed projections with native **`2I` orbit Hopf coding** (`30` base points on `S² × 4` fibre phases + log gain; two-level residual), trained via Hopf QAT.
- **Algebraic Tower & Icosian Bridge (`E8 → R⁸ → S⁷ → S³ → S² × S¹`):**
  - Normalizing the 240 roots of `E8 ⊂ R⁸` places them directly on `S⁷`, descending via the octonionic Hopf fibration (`S³ ↪ S⁷ → S⁴`) and the quaternionic Hopf fibration (`S¹ ↪ S³ → S²`).
  - Under the **icosian construction**, $E_8$ splits algebraically into two golden-ratio-scaled copies of the 120 icosians ($2I \subset S^3$) over exact integer golden-ratio arithmetic $\mathbb{Z}[\varphi]$ ($a + b\varphi$, $\varphi^2 = \varphi + 1$):
    $$E_8 \;\cong\; 2I \;\oplus\; \varphi \cdot 2I$$
  - **Continuity Payoff:** Stage 1 `E8` (`2.75 bpw`) and Stage 2B `Hopf 2I` (`≤ 2.5 bpw` gate → `1.0–1.5 bpw` target) share one algebraic tower, enabling direct projection/factorization of trained `E8` tiles into `2I` quaternion pairs for warm-starting and matched rate-distortion ablations.
  - **Cayley Integer Metric & Transform:**
    - **Cayley graph word distance** on the 120-element binary icosahedral group `2I ⊂ S³` (`12` nearest-neighbor generators, diameter `5`) and the 64-element `Cl(0,6)` frame group tracks geodesic angle monotonically in pure integer hops (`0..5` LUTs — zero `acos`, `sqrt`, or floats) for nearest-neighbor quantization, expert routing, and Stage 3C `UOR-ADDR` tile lookup.
    - **Cayley–Dickson doubling** (`R → C → H → O`) generates the `S¹ → S³ → S⁷` Hopf tower, and the **rational Cayley transform** `(1 + u)(1 - u)⁻¹` maps Lie tangent vectors onto `S³` using pure integer ratios (zero `sin`/`cos`/`exp`).
- Pre-registered **`hopf-retained-fibre-test`:** ablate `30 base × 4 fibre` against base-only and permuted-fibre controls at equal active bytes (`WO-04` contract green).

### Stage 2C — Nested `S³` Harmonics, `Cl(0,6)` Holonomy & Structured Lie Growth
- Upgrade from wick's single `L = 4` `S²` level to **3-level nested `S³` (Wigner-D) + `S²` harmonics** paired with genuine **`Cl(0,6)` 64-element frame holonomy** (`Spin(6)` rotor route, ablated against shuffled-frame null).
- Implement **function-preserving Lie growth** in the CUDA trainer:
  - Harmonic degree growth: `L = 1 → 2 → 4`.
  - Expert coset splits: `2T (24) → 2I (120) → 2I × 2I`.
- **Milestone:** Equal or better held-out BPB with **≥ 20% fewer GPU-hours** than full degree from step 0.

---

## Stage 3 — `R4-on-R4` Multi-Scale Routing & Sub-1-Bit `UOR-ADDR` Packing [**PLANNED — RECEIPT-GATED**]

Rather than running uniform fixed loops on every token (which wastes compute on trivial syntax tokens), exploit harmonic self-similarity and `φ`-scaling (`E8 = H4 ⊕ φ·H4`) to stack **R4 on top of R4**:

### Stage 3A — Spatial `φ`-Scale Adaptive Routing
- Gate each token across nested scales using the integer cubic rational gate:
  - **Scale 0 (`H4` / `L=1` fast trunk):** handles predictable grammar/boilerplate (`~70–85%` of tokens) in one pass.
  - **Scale 1 (`+ φ·H4` / `L=2` refinement) & Scale 2 (`+ φ²·H4` / `L=4` deep specialist):** execute conditionally only when lower-scale uncertainty/surprise trips the gate.
- **Ablation bar:** Must beat a flat **equal-FLOP** dense/MoE baseline on held-out BPB and coding/reasoning panels at equal average active compute per token.

### Stage 3B — Temporal `R4-on-R4` (Token-Rate Core + Chunk-Rate Planner)
- **Lower R4 (token rate):** Ultra-lean integer core (`~150M–300M` active weights/token, `O(1)` V11-F memory) generating fast tokens at high cache locality.
- **Upper R4 (chunk/thought rate, 1 step every `8–16` tokens or surprise boundaries):** Larger capacity R4 planner over compressed chunk states, injecting conditioning back into Lower R4 at **`1/8` to `1/16` amortized per-token cost**.
- **Ablation bar:** Must beat flat equal-FLOP and fixed-loop baselines on long-horizon reasoning & code tasks.

### Stage 3C — Sub-1-Bit `UOR-ADDR` Tile Packing & Externalized Knowledge
- **Canonical `UOR-ADDR` Tile Codebook (`~0.4–0.8 bpw`):** Compose specialist experts from a shared `65,536`-entry codebook of canonical `8×8` integer tiles transformed by `Cl(0,6)`/`2I` symmetry + log scale (`4×–6×` smaller than `2.75 bpw` E8, 100% lossless integer decode).
- **Shared Base + `2I`-Rotated Deltas:** Eliminate redundant grammar weights duplicated across MoE experts.
- **`uor-addr` Exact Lookup Store:** Offload raw syntax/API/factual memorization out of neural weights into `O(1)` BLAKE3/UOR-addressed on-disk tables.

---

## Stage 4 — Sub-1 GB Browser Streaming & Cloud Scale Training [**PLANNED — RECEIPT-GATED**]

### 4A — Browser Architecture Bypassing 4 GB RAM & Download Caps
The browser's `2–4 GB` WASM/WebGPU limit is a **RAM/buffer cap**, not a storage limit:
1. **`< 1 GB` Instant Boot Package:** Initial download contains only the shared trunk, router, `V11-F` `O(1)` memory, Upper/Lower core, and general coding tiles (**opens in seconds**).
2. **Lazy `UOR-ADDR` Expert Streaming to Disk (`OPFS` / File System Access API):** Domain-specialist cold expert chunks (`2–10 MB` immutable `UOR-ADDR` blobs) stream on demand into local SSD/OPFS (`FileSystemSyncAccessHandle` in Web Worker), keeping active RAM/VRAM pinned strictly **under 4 GB** while serving **10B–100B+ total capacity** on disk.
3. **Target Bandwidth & Speed (`500–2,000+ tok/s` target regime):**
   - Lower R4 batches `4–8` tokens per WebGPU/Worker round-trip to eliminate JS `mapAsync()` overhead.
   - Multi-threaded WASM SIMD128 (`Cross-Origin-Isolated` COOP/COEP) + WebGPU popcount/lookup kernels reading **~25–100 MB avg/token** against unified/VRAM bandwidth, with zero KV-cache slowdown over long contexts.

### 4B — High-Throughput Training & Intelligence Scaling
1. **Kernel Speedup First (Before Cloud Renting):**
   - Move scalar projections & E8/Hopf experts (`55.6%` of current step time) onto **Tensor Core (`wmma` / `cuBLASLt`)** + optimize the `20 ms` gate-gradient kernel.
   - Convert serial `T=2048` recurrence (`34.4%` of step time) to **chunkwise parallel linear scan**.
   - Add **multi-GPU DDP / all-reduce** so `8× H100/B200` nodes saturate every GPU rather than idling 7 of 8.
2. **Data & Training Economics:**
   - Validate all Stages 1–3 receipts at **`$0/hr` on `wick`** first.
   - Scale intelligence using **teacher logit/state distillation** (`10×–30×` token efficiency vs raw from-scratch) + **verifiable coding RL (RLVR)** against real compilers and unit tests on multi-GPU cloud runs.

---

## Stage 5 — R4 1-Day 4090 Training Architecture (Phase 2) [**PLANNED — RECEIPT-GATED**]

**Goal:** Reinvent training specifically for R4 so that even **1T effective addressable parameters** trains/populates in **≤ 1 day on a single 24 GB RTX 4090 (`wick`)**, rather than inheriting dense Transformer FLOP (`6 · N · D`) and optimizer-state (`16 B/param`) equations.

### Operating Rule: Make It Work Before Making It Fast
- **Phase 1 (Current Track — Geometry First):** Prove `Stage 1.5` (Two-Stage), `Stage 2B` (Hopf `2I` + Cayley metric), and `Stage 2C` (`S³` harmonics + `Cl(0,6)`) under **boring, verified AdamW + backprop** (`B2` on `wick`). Never debug *new geometry* and *new training algorithms* at the same time; Phase 1 locks the exact BPB, recall, and `WO-04` ground-truth baseline.
- **Phase 2 (Training Reinvention):** Once R4's geometry works end to end under AdamW, ablate each training breakthrough below **one at a time** against the locked Phase 1 AdamW baseline on `wick` at equal wall-clock 4090-hours.

### The Five R4 1-Day 4090 Training Levers
1. **Decouple 1T Addressable Capacity from ~50M–150M Active Params (`R4-on-R4` + `UOR-ADDR` Streaming):**
   - Route only ~`0.01%` of capacity per token (`L=1` fast trunk handles predictable syntax/boilerplate; specialist cosets activate sparsely), dropping active compute per token by orders of magnitude while streaming cold domain shards from NVMe SSD so active 4090 VRAM stays `≤ 24 GB`.
2. **One-Pass `UOR-ADDR` Memorization (Zero SGD for Raw Facts):**
   - Populate canonical `UOR-ADDR` codebooks, API/syntax lookup tables, and domain tile banks on NVMe in **a single deterministic pass** (exact `BLAKE3` / Cayley-metric clustering + `V11-F` integer writes) rather than burning trillions of backprop steps memorizing static facts. Reserve gradient updates strictly for the small reasoning/composition/routing core.
3. **Zero-AdamW Discrete Cayley-Hop Optimizer + Chunkwise/Block-Local Updates:**
   - Replace `12–16 B/param` FP32 shadow + AdamW `m, v` tensors and serial `T=2048` global BPTT with **low-bit/integer Cayley-hop transitions on `2I ⊂ S³` / `Cl(0,6)`** paired with **chunkwise-parallel / block-local updates**, freeing 4×–8× VRAM and eliminating sequential scan bubbles.
4. **Function-Preserving Lie & Harmonic Growth (`L = 1 → 2 → 4`, `2T → 2I → 2I×2I`):**
   - Start training on the tiny `L=1` trunk at maximum 4090 throughput, then split cosets and raise harmonic degree in function-preserving steps so ~90% of capacity only runs during the final training phase (**≥ 20% → 3×–5× fewer GPU-hours** than full capacity from step 0).
5. **Surprise-Gated Sparse Backprop + High-Density Distillation:**
   - Gate backward passes with the cubic rational gate so predictable tokens already solved by the `L=1` trunk skip 70–80% of backward work, combined with top-K teacher logit/state distillation (**10×–30×** token efficiency over raw pretraining).

### Phase 2 Gate Progression (Receipt Required Before Locking Each Lever)
- **P2-A:** Surprise-gated sparse backprop achieves matched held-out BPB & recall vs locked AdamW baseline with **≥ 2.5× wall-clock speedup** on `wick`.
- **P2-B:** Function-preserving Lie/harmonic growth (`L=1 → 2 → 4`) beats full-from-step-0 AdamW at equal 4090 GPU-hours.
- **P2-C:** Chunkwise-parallel + discrete Cayley-hop / low-state optimizer replaces FP32 AdamW shadows within target BPB parity and cuts optimizer VRAM by **≥ 4×**.
- **P2-D:** One-pass `UOR-ADDR` NVMe manifold population + core reasoning fine-tuning reaches multi-billion / 1T-addressable domain coverage inside **≤ 24 hours on a single RTX 4090**, verified bit-exact in Studio's OPFS streaming runtime.

---

## Target Timeline to `500B Effective / ~5 GB / 1,000+ tok/s` Browser Model [**PLANNED — ESTIMATES**]

### Why `500B / ~5 GB / 1,000+ tok/s` Is Physically Possible
- **Why ~5 GB instead of 150 GB:** Canonical `65,536 × 8×8` `UOR-ADDR` integer tile codebooks rotated losslessly via `2I ⊂ S³` and `Cl(0,6)` symmetries pack sparse specialist weights at **`~0.08–0.12 bits per effective param`** (`500B × 0.1 bits ≈ 6.25 GB` total, or `< 1 GB` trunk boot + `~4–5 GB` OPFS-resident symmetry bank + external lookup tables).
- **Why 1,000+ tok/s on Apple Silicon WebGPU:** Apple M1 measures **`~36.4 GB/s`** sustained WebGPU storage read bandwidth. Standard 3-plane Qwen-3B reads `~1.8 GB/tok` (`~11–17 tok/s`). With `R4-on-R4` temporal/spatial routing firing a small `~150M` 1-plane/2-bit trunk (`~20–35 MB` active reads/tok) + `L=1` early exit on ~70–85% of syntax tokens + 4–8 token speculative batching, effective decode crosses **`36.4 GB/s ÷ ~25–35 MB ≈ 1,000+ tok/s`** inside the hardware memory wall.

### Milestone Schedule (`PLANNED — ESTIMATES` assuming Lean R&D Gate Policy + `bmma`/`INT8` Tensor Cores)

| Milestone | Scope & Receipt | Best-Case | Realistic |
|---|---|---|---|
| **M0 — B2 Merge + Stage 1.5 Lock** | Fix B2(c) commit-split, merge ~3.1× trainer, run 30-min Two-Stage prose+recall baseline | **1–2 days** | **2–3 days** |
| **M1 — Stage 2B Playable Native Hopf** | `2I` Hopf (`≤ 2.5 bpw`), Cayley metric, `bmma`/`INT8` Tensor Cores, chunkwise scan + ~100M distilled Studio checkpoint | **~2–3 weeks** | **~4–5 weeks** |
| **M2 — Stage 2C + Stage 3A/3B Core** | Nested `S³` harmonics, `Cl(0,6)` holonomy, Lie growth (`L=1→2→4`), `R4-on-R4` routing + P2-A/B/C training speedups on `wick` | **~6–8 weeks** | **~10–14 weeks** |
| **M3 — Stage 3C + One-Pass `UOR-ADDR` (`100B–500B` Pack)** | `~5 GB` symmetry tile codebook + OPFS chunk streaming + distilled/RLVR coding core (`~1B–3B` active, `500B` effective) | **~3.5–5 months** | **~6–9 months** |
