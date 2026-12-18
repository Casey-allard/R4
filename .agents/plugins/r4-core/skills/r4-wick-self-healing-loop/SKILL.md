---
name: r4-wick-self-healing-loop
description: >-
  Self-healing execution runbook for building, testing, profiling, gating, and
  recovering Rust/CUDA experiments on the remote RTX 4090 host `wick` without
  Mac memory blowups or relaxed quality bars.
---

# R4 `wick` Self-Healing R&D Execution Loop

Follow this protocol for every Rust/CUDA change (`uor-r4-native/`) and GPU run (`experiments/`).

## 1. Mandatory Pre-Flight Before Any Command

1. **Zero Local Rust/CUDA on Mac:** NEVER run `cargo` or `nvcc` locally on Mac. Always execute inside `ssh wick`.
2. **Required Remote `PATH`:** Every non-interactive `ssh wick` shell must export:
   ```bash
   export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
   ```
3. **Check GPU & Active Jobs First:**
   ```bash
   ssh wick 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; pgrep -af uor-r4-cuda-tra || echo GPU_IDLE'
   ```
   Never kill or interrupt a running trainer job unless Casey explicitly instructs it.
4. **3-Line North-Star Alignment Check:** State before launching:
   - Which Pillar(s) (`Pillar 1..6`) this run advances.
   - `NATIVE` vs `PROXY (CANNOT FALSIFY PILLAR)`.
   - Exact next native step on success or failure.

## 2. Two-Tier Gate Discipline (Fast R&D, Strict Merges)

- **Tier 1 — Lean R&D Gate (~3 min, run on every feature-branch change):**
  1. `CARGO_TARGET_DIR=$PWD/target cargo test -p uor-r4-core` (all unit, algebraic-law, equivariance, and FD gradcheck tests green).
  2. `CARGO_TARGET_DIR=$PWD/target cargo build --release -p uor-r4-cuda-train` (`0` Rust warnings; verify `ptxas` `0` spills / `0` stack bytes on new CUDA kernels).
  3. Flags-OFF `0`-step `V11-F` resume check (`parity=0xbee16f5a6dd04a4d`, `val=2.3175`) + `--grad-compare` (`0` exact mismatches on unchanged kernels; `< 1e-5` rel-L2 & `cos = 1.000` on new kernels vs FD/reference).
  4. Active `WO-04` browser parity (`node --test src/engine/uorlContract.test.ts` on exported `.uor-lut`, `0` skipped) + **at least 1 planted defect** that MUST fail.
- **Tier 2 — Full Milestone Merge Gate (run ONLY before merging a winning branch to `main`):**
  - Everything in Tier 1 **plus** the 13 legacy `S1..V11-D` smoke tests (`g_legacy_smokes` in `experiments/wick-logs/gates/lib.sh`) and independent verification by `r4-verifier-auditor`.

## 3. Self-Healing Recovery Protocol (Never Relax Bars)

- **If build / `cargo test` / `--grad-compare` / `WO-04` fails:**
  1. Save the failure log path & exact diff.
  2. Do **NOT** raise tolerances, skip `WO-04`, or apply ad-hoc clamps/scaling factors.
  3. If an optimization attempt regresses throughput, leaks spills, produces NaNs/Inf, or breaks parity, immediately `git checkout` / revert the broken kernel commit and isolate the root cause (e.g., summation order, shared-memory bank/alignment, missing renormalization, non-updating AdamW row-skip).
- **If an `PROXY` experiment fails its bar:**
  - Archive the branch unmerged with a receipt-backed `REPORT.md`.
  - Explicitly mark **only that proxy variant** failed — keep the parent North Star pillar `OPEN / REQUIRED`.
- **Git & Receipt Hygiene:**
  - Never stage `package-lock.json` or `uor-r4-native/target/`.
  - Generate summary tables by script from raw `.log` files (`experiments/wick-logs/...`, force-adding `*.log` only for milestone reports).
