# Working notes: review of Casey-allard/R4 (12 Dec 2026)
- Repo resolves as Casey-allard/R4 (public), HEAD 6b741d3. Read-only clone at /home/claude/casey-allard/r4 (session disk, not durable).
- Full write-up: /mnt/project-files/reviews/r4-repo-review-2026-12-12.md
- Verified myself: native model structure, w_rotor untrained, SH memory half-life ~29 tok, Clifford store is fixed bigram cache with +2048 bonus, backward clipping/subsampling, Gate 0 bench uses a different model, measured tok/s, unauth exec route + 0.0.0.0 listen, Tsallis 16 vs 256 mismatch, default chat = hopf-local templates.
- From a sub-agent, spot-checked only: TS test counts (156/159 via bun), KV cache lines in convertedUorR4Model.ts, role-swap benchmark details, bridge hijack.
- Not done: project deps not installed (needs user OK); CUDA crate not built (no nvcc).
- Status: report sent; task shown as ready to mark done.
- 12 Dec evening, serving check (Casey's voice ask relayed): verdict = v5 serving correct (Rust and TS bit-exact, my 300+60 token test, 0 mismatches), not chat-ready: greedy tokenizer, no chat template, resume shrinks row scales ~0.6-0.7 and resets Adam/LR, browser 54 tok/s. Scratch test lives in /home/claude/scratch/parity (session disk). Appended to the review file.
