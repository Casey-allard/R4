# R4 Core Plugin Rules (Always On)

Reinforces root `R4/AGENTS.md` (which remains canonical):

0. **Architecture Lock (`docs/ARCHITECTURE_LOCK.md`):** Obey Law 0 before any design or code edit — pure multi-tiered spherical harmonic format (`≤ 128 KB/tok` exact non-cache DRAM read, `< 1 GB` @ 30B / `< 5 GB` @ 500B–1T), **all-core** `COOP/COEP` `SharedArrayBuffer` WASM SIMD128 single-stream CPU (`≥ 5,000` / `10,000+ tok/s`), **one-pass tiling instead of gradient** for capacity/knowledge + frozen-bank KL/RLVR only on the compact active core, **NO** extending dense `> 1 MB/tok` formats (`UORQ40` frozen as reference/teacher only), **NO** blank-trunk toy pretraining (`P4B`/`P6-B8A`), and **NO** assumed/hand-waved estimates.
1. **Anti-Proxy / No-Silent-Kill:** Never mark any North Star pillar (`Pillar 1..6`) closed, falsified, or ruled out. Proxy failures (`stage2b-hopf2i`, `stage2c-lie-holonomy`) retire only the tested proxy variant.
2. **Mac vs `wick` Boundary:** Never execute `cargo` or `nvcc` locally on Mac. Always run Rust/CUDA builds, tests, and GPU runs over `ssh wick` (`export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"`).
3. **Scoped Git Hygiene & Single-Trunk Law:** `main` is the single live trunk — never accumulate branch sprawl (preserve unmerged archival runs as `archive/<name>` tags, never lingering branches), always push verified commits to `origin/main`, always update roadmap/docs when milestones land, and never run `git add -A` / `git add .` or stage `package-lock.json` or `uor-r4-native/target/`.
4. **No Self-Certification:** Always invoke `r4-verifier-auditor` before declaring any milestone or gate passed.
5. **Skill Usage:** Read `r4-north-star-architecture` before designing/reviewing any mechanism, and `r4-wick-self-healing-loop` before executing `wick` builds or training runs.
6. **Zero-Python Tooling:** Never author new `.py` scripts for R4 tooling, data/rollout builders, verifiers, or `wick` harnesses — write native/host tooling in **Rust**, GPU kernels in **CUDA C++**, and browser/Node harnesses in **TypeScript** (external `python3` execution is permitted only as a coding-benchmark target language interpreter).
