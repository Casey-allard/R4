# UOR-R4 Project Constitution & Non-Negotiable Architecture Rules

Every agent, new conversation, subagent, or automated workflow operating in this repository MUST enforce these rules without exception.

---

## 1. Immutable North Star (NEVER Downgrade)

- **Capability:** Frontier / near-Neon reasoning & coding (`DeepSeek-V4.1-Flash` / Opus-tier reasoning + coding).
- **Scale:** **500B–1T effective addressable parameters** in a **`< 5 GB`** total browser package (**`< 1 GB`** instant hot-core boot).
- **Serving Speed:** **`10,000+ tok/s`** browser-native serving (**`< 4 GB`** active browser RAM, zero softmax, zero dense floating-point matmul, bit-exact integer train = serve: `GPU == CPU == Browser WASM SIMD128`).
- **Training Target (Phase 2):** **≤ 1-day** training/manifold population on a single **24 GB RTX 4090 (`wick`)**.

---

## 2. The 6 Immutable Architectural Pillars (ALL Required; NONE May Replace Another)

1. **Pillar 1 — UOR-Native Bitwise `Z/256Z` Bit-Plane Arithmetic (MatMul & Softmax Replacement):**
   Replace dense floating-point MatMul and Softmax with parallel bitwise `AND`/`XOR` + `POPCNT` + exact power-of-2 bit-shifts over ternary/discrete bit-plane weights and `Z/256Z` activation planes across CPU (`AVX-512 VPOPCNTDQ` / `NEON`), Browser (`WASM SIMD128 i8x16.popcnt` / `relaxed_swizzle` LUT + WebGPU `countOneBits`), and RTX 4090 `SM 8.9` 1-bit Binary Tensor Cores (`mma.sync ... b1.b1.s32.xor.popc`/`and.popc`, `~1,320–2,640 TOPS`) paired with block-scaled `INT8` Tensor Cores (`~660 TOPS`) for backward `dy` fidelity.
2. **Pillar 2 — Unified Algebraic Tower (`E8 ≅ 2I ⊕ φ·2I ⊂ ℝ⁸ → S⁷ → S⁴ → S³ → S² × S¹`) + Cayley Integer Metrics:**
   Cayley–Dickson (`ℝ → ℂ → ℍ → 𝕆`) generates `S¹ ↪ S³ → S²` (twisted `U(1)` bundle, not global product) and `S³ ↪ S⁷ → S⁴`. `E8 = 2I ⊕ φ·2I` over `ℤ[φ]` **ties into and feeds** the spherical-harmonic Lie-group tower — it NEVER replaces it. Use the exact `120×120` `2I` Cayley word-metric hop LUT (`0..5` hops, diameter `5`) and rational Cayley transform `(1+u)(1-u)⁻¹` (zero trig/sqrt/float). Respect the `ℤ[φ]` decay no-go: pure group lanes stay exact; decaying states round fixed-point.
3. **Pillar 3 — Native `S³ ≅ SU(2)` Spherical Harmonics & Trainable Lie Rotor (`2I` 9-Class Character Filter + Wigner-D + `S¹` Kuramoto Clock):**
   Gain–shape 4-blocks `x_b = r_b · u_b` (NEVER drop radial gain `r_b`). Relative rotations `q̂_b⁻¹ k̂_b ∈ 2I` index a learned **9-entry class table `c[0..8]` = band-limited `S³` spherical harmonic character filter `Σ_{ℓ=0}^{8} g_ℓ χ_ℓ`** (`14 KB` L1 Cayley LUT, zero shape multiplies; by McKay correspondence the 9 irreps ARE the affine `E8` Dynkin diagram). Dynamically scale harmonic degree (`ℓ = 1 → 2 → 8` & Wigner-D `D^j_{m,m'}`) up/down for speed. Pair with trainable, `isqrt`-renormalized Lie rotor (`U(1) → SU(2) → Spin(4) → Spin(6) / Cl(0,6)`) whose `S¹` fibre is the Kuramoto clock.
4. **Pillar 4 — `O(1)` Integer Associative Memory (`V11-F`) + `R4-on-R4` Self-Similar Multi-Scale Routing:**
   Zero KV-cache growth via bounded Q18 delta-rule memory + cubic rational surprise gate `β(z)`. Stack R4 on top of R4 via Spatial `φ`-scale early exit (`Stage 3A`) and Temporal chunk-rate Upper R4 (`Stage 3B`, causal `c - 1` shift).
5. **Pillar 5 — Nested `S³`-in-`S³` Ultra-Sparse MoE (`2T → 2I → 2I×2I → 2I³`) + Sub-1-Bit `UOR-ADDR` Packing + Prime Router Knowledge Store:**
   Product-key `2I×2I` (`14,400`) / `2I³` (`1.73M`) micro-experts decouple `500B–1T` capacity from `~5M–150M` active ops/tok. Train experts natively over Shared Base + `2I`-Rotated Deltas + `65,536`-tile Canonical `8×8` `UOR-ADDR` Codebook (`Cl(0,6)`/`2I` symmetries → `0.41 bpw` raw, `~0.08–0.12` effective bpw → `< 5 GB` total, `< 1 GB` hot boot, `< 4 GB` browser RAM via OPFS streaming). Externalize raw world/self-knowledge into Prime Router Tiers A/B/C (Tier-A Engram prime-modulus N-gram tables + Tier-C generative residual-`2I` `<addr> c₁ c₂ c₃ </addr>` BLAKE3 `κ` / sorted-prime-factor exact store).
6. **Pillar 6 — High-Density Intelligence & 1-Day 4090 Training (Phase 2):**
   `32k–50k` vocab w/ two-stage E8/2I CSR readout + strong-to-weak teacher logit distillation (`10×–30×` token efficiency) + compiler-verified RLVR; followed by Phase-2 1-day 4090 levers (surprise-gated sparse backprop, function-preserving Lie/harmonic growth, discrete Cayley-hop / low-state optimizer, chunkwise-parallel scan, one-pass `UOR-ADDR` NVMe population).

---

## 3. The 9 Non-Negotiable Operating Laws

0. **Canonical Architecture Lock (`docs/ARCHITECTURE_LOCK.md`):** Read `docs/ARCHITECTURE_LOCK.md` FIRST before any design, plan, build, or run. Enforces: (a) pure multi-tiered spherical harmonic format with **`≤ 128 KB/tok` exact non-cache DRAM read** (`< 1 GB` @ 30B, `< 5 GB` @ 500B–1T, zero FP/softmax); (b) **all-core** `COOP/COEP` `SharedArrayBuffer` WASM SIMD128 single-stream CPU minimum bound (`≥ 5,000 tok/s` floor, `10,000+ tok/s` target); (c) **one-pass tiling instead of gradient** for capacity/knowledge + frozen-bank KL/RLVR healing only on the compact active core; (d) **mandatory `--uorlh-canonical` trainer preset** (full `S³ L=1→2→4→8 + Sobolev` + multi-tiered `Stage 3B` `R4-on-R4` + `SO(2)` `2I×2I` + `Tile4` + `V11-F` + CSR + `MTP-4`, **Engram OFF**); (e) **hard ban** on extending dense `> 1 MB/tok` formats (`UORQ40` frozen as reference/teacher only), blank-trunk toy pretraining (`P4B`/`P6-B8A`), **Engram-first detours**, **`L=1`-only throttled spherical harmonic runs**, and assumed/hand-waved estimates.
1. **Anti-Proxy / No-Silent-Kill Law:** NO agent may declare any North Star pillar "closed", "falsified", or "ruled out". Only **Casey** can retire a pillar or lower a target. Every experiment MUST declare `NATIVE` vs `PROXY (CANNOT FALSIFY PILLAR)`. A failed proxy or implementation variant retires ONLY that specific variant — the pillar stays `REQUIRED / OPEN`. *(Note: `stage2b-hopf2i` and `stage2c-lie-holonomy` were PROXY variants only and did NOT falsify Pillars 2, 3, or 5.)*
2. **Never Assume, Never Rush, Never Guess, Always Check:** Verify exact file paths, line numbers, git commits, and logs before citing or acting; strictly separate `VERIFIED` from `PLANNED`.
3. **No Name Without the Math Running:** Every named geometric primitive must run its real equations in forward, receive gradient, pass algebraic-law + finite-difference gradcheck, and carry an equal-byte null control.
4. **Bit-Exact Serving & Self-Healing Gates:** Zero softmax/exp/dense-float-matmul at serving; `GPU == CPU == Browser WASM SIMD128` (`WO-04` green). Use Lean R&D Gate (~3 min: core unit tests + step-1 `--grad-compare` + active `WO-04`) on feature branches; reserve the 13 legacy `S1..V11-D` smokes for final milestone merges to `main`. Auto-revert any failed optimization rather than stacking workarounds.
5. **Mac vs. `wick` Execution Discipline:** NEVER run `cargo` or `nvcc` locally on Mac (prevents Mac memory blowups) — run all Rust/CUDA builds, tests, and GPU jobs via `ssh wick` with `export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"`. Check `nvidia-smi` / `pgrep -af uor-r4-cuda-tra` before touching `wick` GPU. Never stage or commit `package-lock.json` or `uor-r4-native/target/`.
6. **Mandatory 3-Line North-Star Alignment Check** before every GPU run or PR:
   - Line 1: Which North Star pillar(s) this advances (`Pillar 1..6`)
   - Line 2: `NATIVE` vs `SCAFFOLD/PROXY (CANNOT FALSIFY PILLAR)`
   - Line 3: Next native step in the `Z/256Z` + `E8 → S⁷ → S⁴ → S³ → S² × S¹` + `UOR-ADDR` stack.
7. **Single-Trunk GitHub Hygiene (Always Push, Keep Clean, Update Docs):**
   - `main` is the single live trunk — NEVER accumulate branch sprawl. Work directly on `main` once verified (or delete any short-lived branch immediately upon merge so `origin` stays `main`-only; preserve unmerged archival experiments as `archive/<name>` git tags, never lingering branches).
   - Always push verified commits to `origin/main` promptly — never leave completed work stranded locally.
   - Always update `docs/uor-r4-complete-roadmap.md` (and `README.md` / `docs/uor-r4-architecture-diagram.md` when milestones shift) in the same commit or immediately after any milestone lands.
   - Never stage or commit `package-lock.json` or `uor-r4-native/target/`.
8. **Zero-Python Engineering Policy (Rust / CUDA / TypeScript Only):**
   - NEVER author new `.py` scripts for R4 tooling, data/rollout builders, verifiers, or `wick` harnesses. Write all native/host tooling in **Rust** (inside `uor-r4-native`), GPU kernels in **CUDA C++**, and browser/Node harnesses in **TypeScript** (with minimal POSIX bash launchers). *(Running `python3` strictly as an external target interpreter inside multi-language coding benchmarks that grade model-generated Python/Rust/JS code is permitted; never use Python for R4's own tooling.)*

---

## 4. Specialist Agent Delegation Roster (`r4-core` plugin)

Delegate specialized work cleanly rather than mixing concerns:
- **`r4-math-architect`**: Pure integer math specs, Rust reference implementations & algebraic-law/FD tests in `uor-r4-core/src/`, and mandatory Anti-Proxy Fidelity Checks before CUDA coding.
- **`r4-wick-kernel-engineer`**: Owns `uor-r4-native/` & `experiments/` exclusively on `wick` (`ssh wick`), RTX 4090 `bmma`/`INT8` Tensor Cores, `S³` 9-class LUT, `2I×2I` MoE, `UOR-ADDR` QAT, chunkwise scan, Lean R&D Gates, and auto-reverts.
- **`r4-browser-serving-engineer`**: Owns `src/` and `scripts/lane2/`, `WO-04` bit-exact browser parity, `WASM SIMD128` (`i8x16.popcnt`/`relaxed_swizzle`) & WebGPU `countOneBits` `Z/256Z` kernels, OPFS `< 4 GB` streaming, `.uort` tile banks, and clean Studio UX.
- **`r4-verifier-auditor`**: Independent verifier (Operating Rule 14: *"No agent certifies its own milestone"*). Audits receipts/logs, Anti-Proxy compliance, planted-defect catches, and `GPU == CPU == Browser` parity.

## Research priorities and resumption

Follow the [active plan](https://github.com/UOR-Foundation/uor-r4/blob/main/PLAN.md) and the architecture lock. After a handoff or context reset, reconcile the latest user direction, goal, current evidence and open work before acting. The latest experiment cannot set the roadmap.

**When something fails, first ask how to fix it.** Verify that the test could detect success. Trace the earliest broken dependency, repair it when the evidence supports a fix, and check the affected behavior and its downstream consequences. If the cause is unknown, identify the evidence that would distinguish repairs. Keep negative conclusions specific to what failed. Avoid replaying unchanged failures.

**Whole-system decisions.** Apply this rule to every change and every agent brief. A local loss cannot retire a mechanism. Trace what depends on the change and weigh downstream gains, regressions, uncertainty and resource costs against the product goal. Separate a provisional checkpoint choice from a claim of architectural advantage. If the tradeoff remains unresolved, preserve the alternative and record what evidence would change the decision. Reuse existing evidence. Only Casey can retire a pillar.

**Outcome.** A geometric model in WebStudio inspects a problem, edits a file, runs an authorized test, repairs a failure, incorporates a correction and stops naturally. Compare independent outcomes with the pinned Qwen reference.

1. **Learn the complete behavior.** Coordinate harmonic attention, phase, 2I routing, expert weights, recurrent state, vocabulary admission and ranking. Require both sides of a matched task through EOS on one packed model using its own outputs. Separate internal learning from strict independent acceptance.
2. **Develop harmonic expert weights in parallel.** Distinguish attention, routing and learned operators. Verify quaternion orientation, phase and Tile4 reconstruction against original and permuted controls at matched cost. Preserve the six pillars and one-pass tiling goal.
3. **Build recovery alongside learning.** Before scaling, compare an interrupted continuation across a shard boundary with an uninterrupted one. Include optimizer state, data order and packed outputs. Establish what existing supervision can teach before replacing data.
4. **Qualify and then optimize.** Distinguish representability, learnability, delivery and generalization. Verify the same changed image on native, M1 WASM SIMD128 and WebStudio. Keep independent tasks outside selection. Measure useful speed and cost after correct behavior.

Assign distinct components in parallel. Keep migration separate. Reuse settled evidence. Skip any check whose outcomes imply the same action. Implement the correction when identified. A failed proxy cannot retire geometry. Preserve compute, data, review and release limits.
