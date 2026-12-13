# Train_uor_r4_gpu.py on wick — EARLY PART (before 2026-12-08T16:14Z) — session_014aP9YAosKnH6GsSoHw1MDj

- Session created 2026-12-08 05:49Z (runs to 12 Dec; 16:14Z onward is covered by Stage 1, /mnt/project-files/r4-program/stage1/r4.md). Model claude-opus-5-5, effort high. Repo UOR-Foundation/uor-r4; worktree `.claude/worktrees/claude-hopf-rust-trainer`, branch `worktree-claude-hopf-rust-trainer`. Machine: Casey's Mac driving wick (RTX 4090) over ssh; Vast pods for benchmarks.
- Coverage of the early part: 3 pages (15:33–16:14Z) read; 05:49–15:55Z via the 15:54Z compaction summary (itself built on an earlier summary; it lists all user messages). Supplemented by the merged PR's spec `docs/labs/hopf-moe-rust-trainer/PARITY-SPEC.md` (UOR-Foundation/uor-r4@55cbc3b2, merged in 276a8a79b, PR #4632, 8 Dec 16:32Z). PARTIAL-by-paging, summary-complete.

## Casey's asks (verbatim where the summary quotes him)
- Build a Rust trainer that works exactly like his Python `train_uor_r4_gpu.py` (exp-hopf-moe-380m); "fix bugs first"; no wiki; verify gates G1–G4 before the long run.
- "why are we running the python run? of course stop it and run the rust one…"
- "if the runs will be shorter on rented pods and will not cost a fortune, lets do that instead"
- "i asked you if renting vast pods would be faster... ??????????"
- Feedback: do not ask about decisions the agent can make itself.
- "Yes, benchmark H100"; "Yes, speed it up"; "Yes, open the PR"; "Yes, review it".
- Owner answers recorded in PARITY-SPEC (8 Dec): Q1 Studio's `computeHopfRouterQuat(tokenId,pos)` computes `compute_token_hopf_s3` exactly (tok = id & 4095; golden-ratio fractional angles η, ξ1, ξ2; point on S³), "No sequential quaternion scan"; Q2 only inputs to q/k/v and o projections are 6-bit quantised; Q/K/V, RoPE, KV cache, score dots and weighted V sum are FP32; scores then Q15 integer Tsallis-16.

## What was done, in order
1. Audited the reference script against the Studio WebGPU kernels and `.uor-r4.bin` loader Casey supplied; wrote PARITY-SPEC with six reference bugs B1–B6 (table below).
2. New training-only crate `crates/uor-r4-hopf-train` (own workspace, published candle-core 0.9.2 + nvcc PTX; registered as D97 training-only in root `exclude` and `ratchet.rs D97_TRAINING_ONLY_CRATES`).
3. Gates on wick RTX 4090, each with a planted defect that fails it: G4 Studio-exact popcount kernels (bit-equal to CPU `studio.rs`); G3 byte-identical UOR4 v2 exporter (154,415,300 B for full 380M init); G1 forward/backward parity (logits 1.0e-7, grads rel ≤1.3e-5; with B3 a "tie rule" amendment after first fail); G2 50-step AdamW trajectory (worst |Δce| 2.4e-7; B3 run needed a post-hoc amendment); data gate D0–D3 (4M corpus tokens and 400 edge texts equal; exact resume, B5).
4. Live run on wick switched from Python to the Rust trainer (2×1024, grad-accum 16, 30,000 steps, B3 on).
5. H100 benchmark on Vast ("did not" beat wick: ≈3,100 vs 2,670 tok/s; summary) → speed work instead: profiled with nsys (attention kernels 65% of GPU time; `attn_bwd_q` 36%); attention re-done as batched q·kᵀ / p·V products + a Tsallis-16 row kernel with exact backward (8.0 ms vs 24.4 ms per layer fwd+bwd); grouped MoE dispatch with deterministic gather/combine kernels (padding ≤15%); OOM fixes (load-sorted groups; fold /denom into kernels; peak 19.1 GB).
6. Hot-swapped the live wick run at the step-2000 checkpoint to the new binary (10:59:42 local save, restarted 4 s later at step 2001).
7. PR #4632 opened; CI rustfmt fix; six-slice fresh-context review started (one reviewer first got the wrong reference script from ~/Downloads; restarted with wick's copy). Merged 16:32Z (after this slice).

## The six reference bugs (PARITY-SPEC table, quoted)
| id | where | defect | effect |
|---|---|---|---|
| B1 | `extract_record_text` l.680 | D87 donor JSONL keeps replies in `turns[i].{answer,reasoning}`; script reads only `messages` | "Trains on prompts only: 0 assistant turns (checked on shard 0)." |
| B2 | `UorR4Model.forward` l.476 | input lookup reads the float embedding; head and Studio read the ternary one | "Every input token is served from a different vector than it was trained on." |
| B3 | `TernaryLinear.forward` l.242 | activations stay bf16/f32; Studio quantises inputs to 6-bit sign-magnitude per 32-block | "About 40 dB SNR gap between training and serving." (fix optional, `--b3`) |
| B4 | `ste_quantize_z256` vs `pack_ternary_z256_numpy` | training rounds w/scale, exporter rounds w·(1/scale) | boundary weights export as a different ternary value |
| B5 | resume path l.884 | `--resume` restarts the corpus stream at the first file | resumed run repeats data |
| B6 | `HopfSparseMoe.forward` l.350 | `torch.where` per expert forces host syncs (24×16/pass); re-quantised every call | "About 1-2% GPU math use; OOM at 4 x 1024" |

## Results
| metric | value | baseline | source |
|---|---|---|---|
| trainer throughput (4090, 2×1024, B3, TF32) | 4,000–4,180 tok/s bench; 4,291 tok/s live after swap | 2,670 bench / 2,424 live (old Rust) | PARITY-SPEC; transcript 16:01Z |
| remaining 28,000 steps | ≈2.5 days | ≈4.4 days | transcript |
| loss after swap | 3.36 @2001, 3.31 @2010 (pre-swap range 2.68–3.34) | — | transcript |
| H100 | ≈3,100 tok/s (old code 2,630–2,790) | 4090 2,670 | summary / PARITY-SPEC |
| model size | 403M params (survey), exp-hopf-moe-380m | — | Stage 1 uor-r4-code.md |

## Decisions and reasons
- Rust run replaces Python run (Casey). Fix B1, B2, B4, B5 on purpose; B3 behind a flag "A/B before choosing the default". Kept as design choices: loss on every token incl. prompts and tool examples (no response mask), `--mix-studio-tools 0.05`, Tsallis-16 attention and router, top-2 routing with `hopf_bias·q(token,pos)`.
- `--stop-after` left non-saving ("it's a benchmark flag").

## What failed and why
- B1 is the major finding of the period's last week: Casey's Python reference had been training on user prompts only — 0 assistant turns — so any model trained by it could not learn to reply. Stated in PARITY-SPEC; already patched in the wick copy.
- B2/B3/B4 are train/serve mismatches between the float trainer and the integer Studio (a recurring seam; see Stage 1 uor-r4-code.md "Float-train / integer-serve seams").
- Gate amendments were made after first failures (G1 tie rule, G2 B3 rule), each recorded as such; review later found the B3 G2 gate had passed a NaN run (`f64::max` drops NaN) — fixed (PARITY-SPEC review section).
- Inferred: the Hopf element is thin — `hopf_quat` is a fixed golden-ratio hash of (id mod 4096, pos) feeding a router bias (Stage 1 MECH-uor-r4-code-13).

## Right after this slice (context, from git; Stage 1 r4.md owns it)
- claude-536 (16:50–18:02Z by commit times): ORDER "convert Qwen3.6-35B-A3B to a served ternary integer artifact (owner approval 8 Dec)". Stage 0 arm 1: reference CE 0.73 pass, G0 0.517/0.544 vs 0.05 bar FAIL ("Ternary weights carry the error"; int8 0.02; PWL ≤0.05); arm 2 stopped at step 800 (val 0.42 vs 0.05): "ternary rounding of trained weights is the failure"; Hopf weight code (rotation, radius, S² base point, S¹ fibre phase) relative MSE 0.135/0.039/0.011 at 2/3/4 bits/weight vs rotated scalar Lloyd-Max 0.115/0.034/0.0095 (Hopf code slightly worse).

## Mechanisms touched
Hopf-MoE trainer (Stage 1 MECH-uor-r4-code-12), `hopf_quat` S³ token/position hash (MECH-uor-r4-code-13), UOR4 v2 export (MECH-uor-r4-code-14), Tsallis-16 normaliser, ternary STE z256 quantiser, 6-bit activation STE (B3), D97 training-only exemption.
