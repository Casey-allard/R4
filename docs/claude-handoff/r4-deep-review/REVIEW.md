# Update 6: main now holds the bake-off and the carrier fix (13 Dec 2026, 19:16 UTC)

- On Casey's go-ahead: merged `wick-p0-diag` (a08514d) into main as **15f1f78** (no conflicts), then `carrier-grad-fix` (902e372) as **deb3435**; PR #1 shows merged. Only conflicts: the flag/field lists in `gate1.rs` and `main.rs` (both kept). Pushed, no force push.
- Checks on deb3435: P1 flags default off; every kernel from c641a6c and a08514d compiles to the same PTX (NVRTC 12.9 + ptxas sm_89, ignoring line info, labels and stack-frame names); v19 mixer backward unchanged (0.25 at cu:1423 and 1472, 0.5 at 1474); exact kernel has 0.25 at 1605, factor 1.0 at 1668, conv/mix ±512 masks at 1577-1586. `cargo test` 27/27 debug and release. Browser suite 195 pass, 1 skip, 5 fail (the same pre-existing failures; no file under `src/` changed). v8 parity Rust vs Studio: identical over 48 tokens, both phases.
- Not checked here: GPU runs and the v19 smoke-test hash; the wick prompt asks for the hash first.

---

# Update 5: what "just went in" (13 Dec 2026, 19:12 UTC)

- Main has not moved: still c641a6c. The new commit is **a08514d on `wick-p0-diag`** (wick session, 18:43 UTC): the Rule 4 bake-off code (`--weight-code ternary|e8|hopf`, three new kernels using Studio's `weight_codes_ste.cuh`, `run_bakeoff.sh`) and a WO-04 contract re-run.
- **Gap 5 is closed on real checkpoints:** the contract re-run on Studio 86d9219 passes 5 of 5 for v19_control (checksum `0xa1a7e4159a9e058b`, all 5 greedy prompts and 4,284 of 4,284 tokens match), and also for the EMA best checkpoint and v18.1 (v7).
- Bake-off: running on wick; 20-step check gave E8 and Hopf 18k-19k tok/s against ~28k ternary, reconstruction error 0.120 (E8), 0.102 (Hopf), 0.249 (ternary). No 1,000-step results yet.
- `carrier-grad-fix` (902e372) still merges cleanly into main. It does conflict with a08514d in `gate1.rs` and `main.rs`, but only where both add fields and flags at the same spot; a test merge keeping both sides builds, passes `cargo test` 27/27, and leaves every kernel's code unchanged. Nothing pushed.

---

# Update 4: carrier-gradient fix on a branch (13 Dec 2026, ~19:40 UTC)

- Casey's fixed-point reading is right: 0.25 on the read-out (1423, 1472) is exact; 0.5 on 1474 should be 1.0; the conv and mix ±512 clamps and the v ±2048 clamp need masks. A second gap: both norm backwards around the mixer use scale ~1 instead of 256/rms(input), and without that fix factor 1.0 raises the per-block gain. Details and a CPU finite-difference table in `carrier-grad.md` (top section).
- Branch `carrier-grad-fix`, commit 902e372, draft PR #1 (not merged): `--carrier-exact-bwd`, `--norm-true-scale`, `--grad-check`, `[P1]` diagnostics, `run_carrier_ab.sh`. Off by default; existing kernels compile to identical PTX. Built here with NVRTC + ptxas; `cargo test` 27/27; not run on a GPU.
- Prompt for the wick session: `wick-carrier-prompt.md`.

---

# Update 3: merged (13 Dec 2026, ~18:50 UTC)

- Merged `wick-p0-diag` into main with a merge commit: **c641a6c** (parents 86d9219 = Studio's v7/v8 parity fix, and 64e730e = branch tip incl. the EMA arm). No conflicts (the two sides touched different files). Pushed to Casey-allard/r4 main; no force push.
- Tests on the merged tree: Rust core + serve 27/27 (debug and release). Browser suite 195 pass, 1 skip, 5 fail; the same 4 fail on 86d9219 without the merge (two need packages that aren't installed here, two logic tests), and the fifth is a timing threshold (SIMD must beat scalar by 1.2×; it measured 1.18×) that also fails on 86d9219 on a rerun. The merge changes no file under `src/`.
- v8 parity: on a Rust-written v8 file, Studio's v8 forward now matches the Rust trainer token for token over 48 steps, in both speaker phases (was diverging at token 20). Gap 5 is closed for random-weight files; the real-checkpoint contract test still needs rerunning on the M1.
- Carrier-gradient analysis: `carrier-grad.md`.
- Bake-off: no results yet; the wick session is reading the expert kernels to set it up.

---

# Update 2: main dabab73 and branch wick-p0-diag (13 Dec 2026, 13:12 ET)

r4 now has `main` = dabab73 (13:03 ET) and a new branch `wick-p0-diag` = bcdfcf9 (13:12 ET), 3 commits on top of dabab73 (so it would merge cleanly; nothing merged). Checked with `git ls-remote`.

## What is now in r4

- **Wick trainer work: in r4 on `wick-p0-diag`, not on main.** The branch carries the v19 trainer with the P0 options and read-only diagnostics (`gate1.rs` +1,141/−, `main.rs`, `uor_r4_gate1.cu`: `--turn-aligned`, `--clip-norm`, `--warmup-frac`, `--router-ema`, `--stop-at-step`, `--diag-every`), the run scripts (`run_p0.sh`, `launch*.sh`, `run_ablate.sh`, `run_pair7k.sh`), `turnstat.rs`, all logs (Gate 2D/2E, P0 16k, 4,000-step diagnostic, 6-arm ablation, paired run), and `experiments/wick-logs/STATUS.md`. That matches the ~/gate2e-p0 work I saw (ec400ee…24ded28). Its options default to off and the smoke model stays byte-identical to v19 (sha `c4390e50…`). Trained checkpoints stay on wick, not in GitHub.
- **Studio contract test run against a real v19 file (on the branch): FAIL.** Tokenizer: PASS (4,284 ids). Parity checksum: Studio `0x6d8d99e558598fa7` vs trainer `0xa1a7e4159a9e058b`. Greedy: 5 of 5 cases diverge after the first token. This confirms gap 4 on a trained checkpoint. The trainer's own greedy replies are also not English ("Question: ��…", repeated "**Common**").
- **Paired run:** the v19 control collapsed (both pre-registered rules fired). Interim: the EMA-router arm also collapses (val 2.7881 at step 4,000, 3.0979 at 5,000). Order in the control: carrier clamp at the embedding first (from step 3,600), then grad norm, then router collapse; router saturation comes last.
- **main dabab73 (AI Studio):** fixes the contract test's UORT reader (now the real 64-byte header + u16 ids); fixes the `model.rs:587` overflow (debug `cargo test` now 27/27, so the v9 pre-flight script no longer stops at step 1); adds a CUDA Hopf 2I STE quantizer (`hopf2i_ste_quantize_group64`, 3.00 bpw at 1 level, 4.75 at 2) and a Rust test that the 2I quantizer matches exhaustive search.

## Re-run on dabab73

| Check | Result |
|---|---|
| `cargo test` debug, core + serve | 27/27 pass (was 9 failing) |
| `cargo test --release` | 27/27 pass |
| `bun test` weight codes, contract, receipts, v9 engine | 16 pass, 1 skip, 0 fail |
| Branch trainer | Not built here (needs nvcc). Branch changes only trainer files, scripts and logs; core and serve are identical to dabab73. |

## Still missing

- Wick work is on a branch, not main.
- No trainer includes `weight_codes_ste.cuh` (neither main nor the branch): the Hopf quantizer exists on GPU but no training run uses it; no v10 tensor type; v9 still untrained.
- Studio v8 forward still differs from the trainer (now shown on a real checkpoint).
- v19/v8 training still collapses near step 4,000–5,400, with or without the EMA router (interim).
- Cl(0,6) table, v9 speed, 64-token window, 4,096-token vocabulary, nested S³/Lie growth/Cayley–Dickson, header-only same-origin check: unchanged.

## Ranked gaps after dabab73 + wick-p0-diag

1. Hopf code built (Rust, TS, CUDA quantizer) but not wired into any trainer or format; nothing trained in it.
2. v8 training collapses around step 4,000–5,400; the EMA router alone does not stop it (interim); trained replies are not English.
3. Per-token work at the sub-1GB shape is ~50–200× too large for 10k tok/s.
4. The served Cl(0,6) table is not a group.
5. Studio v8 forward fails the contract test on a real checkpoint (parity and greedy).
6. 64-token window, 4,096-token vocabulary.
7. Nested S³ / Lie growth / Cayley–Dickson still stubs or absent.
8. Self-knowledge constant still states untrue facts; API answers with the random v9 package.
9. Header-only same-origin check. (Debug test failures: closed.)

---

# Update: newest push dd958c2 (13 Dec 2026, 12:50 ET)

One new commit since f8a0db3: dd958c2 "feat(core): add UORL v9 package integrity verification and headers" (18 files, +4,424). `git ls-remote` still shows dd958c2 as HEAD at the end of this pass. Wick's P0/diagnostic trainer commits (ec400ee…24ded28) are still not in r4: `gate1.rs` and `uor_r4_gate1.cu` last changed in 7252cc3 (12 Dec), and none of `--stop-at-step`, `--clip-norm`, `--turn-aligned`, `--router-ema`, `--diag-every` appear in r4. Those commits sit in the wick Claude Code session's own local git repo on the M1 (`~/gate2e-p0/uor-r4-native`), which it rsyncs to wick; that repo is separate from AI Studio's.

## What landed

| Area | What dd958c2 adds | Status now |
|---|---|---|
| Hopf weight code | `weight_codes.rs` (Rust) and `geometricWeightCodes.ts`: the 120-element 2I icosian codebook over Z[φ] with the exact 30 × 4 C4 coset split (30 S² base points × 4 fibre phases), a nearest-icosian quantizer and an add-only Z[φ] dot product. Also an E8 240-root lattice code as a rival. ENGINEERING_RULES rule 4 now names the Hopf code instead of bit-plane popcount, and lists v9 as forward-only and untrained. | Primitives built and tested; not wired. Nothing uses `weight_codes.rs` (no caller in v9, format, serving or trainer). The CUDA header `weight_codes_ste.cuh` has E8 quantizers only, no Hopf quantizer, and no trainer file includes it. No v10 tensor type. Nothing trained. |
| Bake-off (TS test, 64 × 256 random matrices) | Weight-reconstruction SQNR: bit-plane 2.25 bpw 7.3 dB; E8 2-level 2.75 bpw 11.1 dB; Hopf 2I 1-level 3.00 bpw 11.6 dB; Hopf 2-level 4.75 bpw 14.0 dB (Gaussian; heavy-tailed similar). | Measured, but on random matrices, not trained weights or model loss. Hopf 1-level costs 3.00 bpw with its gains (the Rust doc says 1.75), so 1 GB holds about 2.7B Hopf-coded weights, not the 3.2B of the sub-1GB tier. |
| Contract test (WO-04) | `uorlContractTest.ts` + tests: SHA-256 manifest check, greedy reply check, tokenizer stream check, and an optional hook for a real checkpoint (`UOR_CONTRACT_MODEL`). | The built-in greedy test compares the studio with its own first run, and the tokenizer test builds its expected stream with the same encoder it checks, so neither can catch a trainer/studio mismatch. The tokenizer check reads UORT as a 16-byte header + u32 ids; wick's real files are a 64-byte header + u16 ids, so it would misread them. The real-checkpoint hook would catch the v8 divergence if given the trainer's greedy log, but its default case has no expected reply and passes trivially. |
| Package integrity | SHA-256 of tokenizer, chat template, stop rule and weights in the v9 manifest; tamper test passes. Manifest now says `trained: false`, `weightEncoding: bitplane-2bit`. | Built and tested. More honest labels. |
| Chat template / stop rule | Native chat lane takes the template and stop sequences from the manifest. | Built (v9 only). |
| Threads | `server.ts` now sends COOP/COEP headers, so SharedArrayBuffer and WASM threads become possible. | Enabler only; the runner is still single-threaded on the page's main thread. |
| Scoreboard (WO-12) | `ScoreboardView` + receipt validator: renders imported `uor-eval-receipt/v1` JSON only, no hard-coded scores. | Built; empty until something writes receipts (no trainer emits them yet). |

## Re-run on dd958c2

| Check | Result |
|---|---|
| `cargo test --release` (core + serve) | 26/26 pass (3 new weight-code tests) |
| `cargo test` debug | 9 of 26 still panic (overflow at `model.rs:587`); the v9 pre-flight script still stops at step 1 |
| `bun test` weight codes, contract, receipts, v9 engine | 15 pass, 1 skip (the real-checkpoint hook), 0 fail |
| Rust v9 vs browser v9, 64 tokens | Still bit-identical |
| Rust v8 vs browser v8 | Still diverges at token 20 (`uorLutLoader.ts` unchanged) |

## Unchanged by dd958c2

The Cl(0,6) table in `v9.rs` and `uorLutWasmEngine.ts` (still not a group); the browser's v8 forward; v9 speed and per-token work; the 64-token window; the 4,096-token vocabulary; routing; the header-only same-origin check; hard-coded zero op counts in traces; the API still serving the random-weight v9 package (now labelled untrained in its manifest).

## Ranked gaps after dd958c2

1. Hopf code is built as primitives but not wired: no v10 tensor type, no Hopf quantizer in the CUDA trainer, no trained weights. (Was: absent.)
2. Per-token work at the sub-1GB shape is still ~50–200× too large for 10k tok/s; at 3.00 bpw the 1 GB budget also shrinks to ~2.7B weights.
3. The served Cl(0,6) table is still not a group.
4. Studio v8 forward still differs from the trainer; the new contract test can't detect this without a trainer greedy log, and its tokenizer check misreads real UORT files.
5. v19 trainer stability (wick), and wick's fixes are not in r4.
6. 64-token window, 4,096-token vocabulary.
7. Nested S³ / Lie growth / Cayley–Dickson still stubs or absent.
8. Self-knowledge and API: manifest labels are now honest; the self-knowledge constant in `v9.rs` still claims bit-planes and 10k tok/s, and the API still answers with the random package.
9. Header-only same-origin check; debug test failures.

---

# Original review (f8a0db3)

# R4 deep review against the mandate (13 Dec 2026)

Reviewed: github.com/Casey-allard/r4 @ f8a0db3 (13 Dec 01:59 ET). Checked again with `git ls-remote` at the end of the review: still f8a0db3. No newer Hopf weight push from AI Studio. Diff since the studio review's 7e5b8b7: two commits, 6a5eaef (UORL v9 forward + WASM runner + C++ maths check) and f8a0db3 (API keys, trace redaction, native chat lane). R4-Laboratories has no newer mirror.
Wick: Claude Code session "Train_uor_r4_gpu.py on wick", newest events 13 Dec 15:42Z.

Review only. Nothing in the repo or on wick was changed. Scripts and logs are in `evidence/`.

## What I ran (this cloud VM: 4 vCPU, no GPU)

| Check | Result |
|---|---|
| `cargo test --release -p uor-r4-core -p uor-r4-cpu-serve` | 23/23 pass |
| Same in debug (what `run_gate2f_v9.sh` runs) | 9 of 23 panic: integer overflow at `model.rs:587` (seed hash multiply). The pre-flight script stops at step 1. |
| `verify_v9_math.cpp` | Passes all 4: gradcheck cos 0.999973, store-off recall 99/100, 32/32 QA overfit with L1→L2→L4. It is a float toy: vocab 64, d 32, dense float weights, its own Cl(0,6) table. |
| `bun test uorLutWasmEngine.test.ts` | 4/4 pass; toy package (161 KB) 8,305 tok/s one thread |
| Rust v9 vs browser v9 (same file, 64 tokens) | Bit-identical (`parity_rust.txt` = `parity_ts.txt`) |
| Rust v8 vs browser v8 (same Rust-written v8 file) | Diverge at token 20 (`parity_v8.ts`, `v8_parity_writer.rs`) |
| Cl(0,6) table as built in `v9.rs` and the browser engine | Not a group (`cl06_check.out`) |
| v9 speed, random weights, native one thread | 6m shape 522–631 tok/s; sub-1GB tier 49 tok/s. v8 at 6m on the same VM: 1,052 tok/s (wick measures v8 6m at 4.6–6k, so this VM is ~4–6× slower than wick). |
| v9 speed, browser engine under Bun, one thread | 6m shape 132 tok/s |

## Mandate, piece by piece

| Piece | Status | Evidence | What would close it |
|---|---|---|---|
| Hopf S³ → S² × S¹ Cl(0,6) weights, natively trained | Missing | All v9 projections (wq, wk, wv, wo, shared, 120 experts, readout) are `TernaryBitPlaneMatrix` {−1,0,+1} + row scale (`v9.rs:661-670`, written at `v9.rs:1251-1262`). ENGINEERING_RULES rule 4 still mandates bit-plane popcount. No Hopf weight code anywhere in Rust, CUDA or TS. Nothing in v9 is trained: the only v9 constructor is `new_deterministic` (`v9.rs:832`); no trainer writes v9; wick has no GPU time on v9 (Gate 2F dropped). | Hopf weight code spec + Hopf QAT in the trainer + a v10 tensor type + lookup kernel; change rule 4 (the Dec 13 decision) |
| Nested S³ with structured Lie growth (S³ groups in a bigger S³) | Stubbed | Three quaternion rotors coupled by fixed blends 0.15 and 0.08 (`v9.rs:454-482`); harmonics are S² harmonics of each base point; the S¹ fibre only scales amplitude 0.75–1.0 (`v9.rs:503-508`); no S³ (Wigner-D) harmonics. "Growth" is a static header mask `max_l` (`v9.rs:492-496`); a growth schedule exists only in the C++ toy. | Subgroup nesting (e.g. 2T ⊂ 2O ⊂ 2I or coset splits), S³ harmonics, and a growth schedule in the trainer |
| Cl(0,6) holonomy | Present but wrong, untrained | `Cl06Group::build` (`v9.rs:106-237`) and `getCl06Table` (`uorLutWasmEngine.ts:532-655`) generate from all seven octonion units and stop the search at 64. The set those generate has 128 elements. 1,872 of 4,096 products fall outside the 64 and are snapped to a "nearest" frame (`v9.rs:183-199`); 63 of 64 table rows are not permutations; associativity fails in 123,760 of 262,144 triples. The C++ check (`verify_v9_math.cpp:102-137`) and `algebra.ts` build the real group from the 15 bivectors, so the proof tests a different table from the one served. Generator choice is `token id mod 15` plus three bits (`v9.rs:1010-1016`), not learned. | Port the bivector construction into v9.rs and the TS engine; add closure, latin-square and associativity tests |
| Cayley–Dickson or SpiralCore attention, Kuramoto clock, extra bit | Partly present, untrained | Kuramoto clock with octave base frequencies and the free bit (sign of cos(θ−ψ)) is real (`v9.rs:325-391`); the bit enters scores as ±2048 (`v9.rs:1091`). ω and coupling start at 0 and are never trained. No Cayley–Dickson read anywhere. Attention is integer sparsemax over a 64-slot window per block (`v9.rs:40`, `1068-1108`). | Trainer support; Cayley–Dickson class read; test the free bit against a shuffled-bit null |
| No matmul, no softmax | Serving: met for float matmul and softmax. Training: not met | Serving uses argmax and integer sparsemax; no float. Integer multiply-accumulates remain in attention dots, rotor and SH projections. The v19 trainer uses softmax cross-entropy. | Decide whether integer MACs are allowed; keep the serving rule absolute |
| Over 10k tok/s in the browser | Contradicted at current shapes | Browser engine at 6m shape: 132 tok/s one thread (Bun). Native v9 sub-1GB tier: 49 tok/s here, roughly 200–300 on a wick-class core. The sub-1GB tier touches ~218M weights per token (~55 MB): dense wq/wk/wv/wo are 134M of that (32 blocks × 4 × 1024²). 10k tok/s at 55 MB per token needs ~550 GB/s. No COOP/COEP headers, so no WASM threads; the runner runs on the page's main thread; the "est 4T" figure is extrapolated. | Cut per-token active weights to a few MB (attention projections into Hopf/lookup code, smaller dense core); move the runner to workers with site isolation; measure on trained weights |
| DeepSeek V4.1 Flash-level capability | Missing | Best trained line is v19 (UORL v8, 6m): val NLL 2.786 at step 4,000, then collapses at ~5,400; Rung 3 chat fails. Context per block is 64 tokens in v9. Vocabulary is 4,096 tokens (1.86 bytes/token); the sub-1GB tier declares 32,768 with no tokenizer to match. | Trainer stability first (wick work), then the scale ladder |
| Under 1 GB from Hugging Face, served immediately | Format present, nothing to serve | v9 single file with embedded tokenizer + manifest round-trips (`v9.rs:1228-1490`); sub-1GB tier file is 804 MB; HF streaming + IndexedDB cache code exists (`uorLutWasmEngine.ts:1987-2140`). No v9 file on HF; newest native file there is gate1-v12 (UORL v4). | A trained file |
| Full self-knowledge | Stubbed, inaccurate | `STUDIO_SELF_KNOWLEDGE_QA` and `is_clean_english_qa` are used only by tests, never by a corpus pipeline. The text says "2-bit ternary bit-planes" and "over 10,000 tokens per second", neither true today. | Self-knowledge corpus with true statements, generated from receipts |

## Other findings

- **Studio cannot run trained v7/v8 files faithfully.** `forwardStepExactUorlV2` parses `wAttnV` and `wGate` (`uorLutLoader.ts:292-324`) but never uses them, has no v7 bounded-shift delta rule (Rust `model.rs:1048-1074`), uses the v5 residual limit 192 (Rust v8: 512), routes by position not the learned router, and applies the odd-mode speaker sign that v8 removed (`uorLutLoader.ts:787` vs `model.rs:1036`). Measured divergence at token 20 on a Rust-written v8 file. The native chat lane also prefills every prompt token as User and encodes with greedy longest-match BPE.
- **Routing regressed in v9.** v8's learned content router is gone; `route_h4_icosian_top2` (`lib.rs:271-308`) picks experts by dominant quaternion axis × 30 + sign bits + frame, mod 120. The comment calls it an icosian projection; it isn't one. Wick's v19 work shows the learned router is where training collapses, so this is a live design question, not just a regression.
- **API serves a random model as "uor-r4-uorl-v9".** `server.ts:345-370` boots `createDeterministicUorlV9Package()` (4 blocks, d 128, random weights) and answers `/api/v1/chat/completions` with it.
- **Telemetry is partly fixed values.** Traces hard-code floatOps, matmulOps, softmaxOps = 0 and split prefill/decode 30/70 (`nativeUorlChat.ts:252-300`, `server.ts:384-386`); tok/s counts prompt tokens.
- **Studio review items:** the public prompt log is closed (prompts now `[redacted]`, route needs access). But "same-origin" access is granted to any client that sends `X-Requested-With: uor-r4-studio` with an Origin matching Host (`server.ts:313-319`); a script can send both, so with `STUDIO_API_KEY` unset the API is open to scripted callers. v7/v8 now parse (closed) but run the wrong maths (open, above).
- **Two code lines.** Wick's P0 and diagnostic trainer commits (ec400ee…24ded28) live in a local repo on the M1 (`~/gate2e-p0`), not in GitHub r4. AI Studio's v9 lives only in GitHub. Neither line trains v9.
- **Wick now:** paired v19 control vs EMA-router run to step 7,000 started 15:40Z, sequential, pre-registered collapse rule; ablation found turn-aligned batches alone cause P0's blow-up (all rows start "U","ser",":"), clip 1.0 costs 0.19 nats, EMA router neutral alone.

## Ranked gaps (what blocks the goal most first)

1. No Hopf-coded weights and no v9 trainer: every v9 mechanism is untrained, and the Hopf-code decision is not in the repo.
2. Per-token work at the sub-1GB shape is ~50–200× too large for 10k tok/s in a browser; dense attention projections dominate.
3. The served Cl(0,6) table is not a group; the passing proof checks a different table.
4. The studio can't reproduce the trainer's v8 output, so the one trained line can't be chatted with faithfully.
5. Trainer stability (v19 collapse at ~5,400) is still open on wick.
6. 64-token attention window, 4,096-token vocabulary, no matching 32k tokenizer.
7. Nested S³ / Lie growth / Cayley–Dickson are stubs or absent.
8. Self-knowledge not in any corpus and states untrue facts; telemetry and API label a random model as the model.
9. Header-only same-origin check; pre-flight script fails in debug.

## Not read or not run

- No GPU here: CUDA trainer not built or run; nothing run on wick.
- Chrome V8 not available; browser speed measured under Bun (JavaScriptCore), which can differ from Chrome.
- Hugging Face file downloads not attempted; listing only.
- Did not read every UI component (App.tsx 5.4k lines, IDE, VM, terminal) in full; reviewed the model, serving, API and loader paths.
