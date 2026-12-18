# R4 Core Plugin Rules (Always On)

Reinforces root `R4/AGENTS.md` (which remains canonical):

1. **Anti-Proxy / No-Silent-Kill:** Never mark any North Star pillar (`Pillar 1..6`) closed, falsified, or ruled out. Proxy failures (`stage2b-hopf2i`, `stage2c-lie-holonomy`) retire only the tested proxy variant.
2. **Mac vs `wick` Boundary:** Never execute `cargo` or `nvcc` locally on Mac. Always run Rust/CUDA builds, tests, and GPU runs over `ssh wick` (`export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"`).
3. **Scoped Git Hygiene:** Never run `git add -A` / `git add .` or stage `package-lock.json` or `uor-r4-native/target/`.
4. **No Self-Certification:** Always invoke `r4-verifier-auditor` before declaring any milestone or gate passed.
5. **Skill Usage:** Read `r4-north-star-architecture` before designing/reviewing any mechanism, and `r4-wick-self-healing-loop` before executing `wick` builds or training runs.
