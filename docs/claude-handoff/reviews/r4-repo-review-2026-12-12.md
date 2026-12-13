# Review of Casey-allard/R4 (UOR-R4 Studio), HEAD 6b741d3, 12 Dec 2026

Read only: nothing was pushed, filed or changed on GitHub. `Casey-Allard/r4` resolves to `Casey-allard/R4`.

## 1. What the repo is

- **History:** 31 commits by Casey Allard, from 8 Dec to 12 Dec 2026. The latest is `6b741d3`, "Gate 2B uor-hopf-6m tier and resume support".
- **No README at the root.** `package.json` is still named `react-example`. `metadata.json` describes it as a Google AI Studio applet ("UOR-R4 Studio").
- **Size:** about 85k lines, in three parts:
  - **Studio web app** (React/Vite, `src/`, about 60k lines). It has an Express server (`server.ts`, `server/`) with a PTY terminal, GitHub OAuth, an OpenAI-compatible `/api/v1` API and a browser bridge.
  - **`uor-r4-native/`**, a Rust workspace of about 10k lines with no external crates. It has three crates:
    - `uor-r4-core`: model, formats, math.
    - `uor-r4-cpu-serve`: AVX2/NEON/WASM serving.
    - `uor-r4-cuda-train`: Rust plus hand-written CUDA PTX for SM_89, loaded through libcuda with no cudarc.
  - **Python scripts** (`scripts/`): `qat_gemma4_uor_r4.py` (Gemma-4 ternary QAT and distillation) and `train_uor_r4_gpu.py` (a small ternary transformer).

## 2. Relationship to uor-r4

- **No shared code.** The R4 native workspace depends on no uor-r4 crate. UOR-Foundation/uor-r4 has about 381k lines of Rust in more than 35 workspace crates, with M1 closed and a 44.2M dense ternary core as its current line.
- **What R4 borrows:** vocabulary from uor-r4 (D11, the L-009/L-010 lessons from uor-r4 `docs/MEMORY.md`, Hopf, H4, Cl(0,6)) and the UORL/UORT file formats it defines itself.
- **It is a fresh, parallel line, not a merge.** It runs its own "Gate 0/1/2A/2B" ladder (UORL v1 to v5 within 4 days). It does not carry uor-r4's claim discipline of labelling each result proof, measurement or hypothesis, with a named record behind it.

## 3. Native model as implemented (UORL v5, `crates/uor-r4-core/src/model.rs`)

The per-token recurrent forward is `forward_backbone_exact`, model.rs:800-996. Each block does the following:

1. **Rotor update.** RMSNorm (Q8), then `dq = normalize(W_rotor · x + [4096,0,0,0])`, then `s3 = s3 ⊗ dq`, then a Hopf projection to S² × S¹ (lines 832-857).
2. **Cl(0,6) frame.** It advances by `1 + 2 bits of base_s2` every token (858-859), so it is largely a position clock.
3. **L=4 spherical harmonics.** 25 real SH are evaluated at the S² base point. Per head, 4 learned key and query mode weights are taken over those 25.
4. **Harmonic memory.** Per dimension it holds 4 EMA cells: `mem ← (decay·mem + (256−decay)·k·x)/256`, read out as `Σ q·mem` (862-918). Decays are `HEAD_DECAY_Q8 = [128..250]/256`, so the longest half-life is about 29 tokens. In effect this is linear attention with key dimension 4 and a short horizon.
5. **Shift-conv.** A 4-tap causal shift-conv per dimension.
6. **Experts.** One shared expert plus top-2 of 120 "H4" experts. All are ternary weights × 3-plane INT4 activations, computed with AND+POPCNT. Routing is `route_h4_with_bias` (398-437), built on `route_h4_icosian_top2` (lib.rs:254-295):
   - The expert index is `(dominant_axis·30 + sign_bits ^ shell + cl06_frame) mod 120`.
   - A learned `router_bias` re-ranks 8 candidates spaced 15 apart.
   - It never actually snaps to the 120 icosians.
7. **v5 "hyperspherical residual".** The residual is added to the normalised carrier, not the raw carrier (`base_c = normed`).

**Readout.** A bottleneck `d → ro_dim`, then a full 4096-vocab ternary dot and an argmax (greedy only).

**Clifford object store** (lib.rs:423-528). This is an exact ring buffer of 8192 entries. It binds "previous token of this speaker → current token". On recall it gives a fixed +2048 Q8 logit bonus to whatever followed the current token last time (model.rs:1525-1534). It is not learned, it is a linear scan, and ties are broken by S² dot rather than true recency.

## 4. Build and tests (run here)

- **Rust:** `cargo test --release -p uor-r4-core -p uor-r4-cpu-serve` passes 12/12, all in uor-r4-core. cpu-serve has no tests.
- **CUDA crate:** not built, because there is no nvcc here.
- **Web:** project dependencies were not installed, because installing them needs your OK.
  - With the bun already on the machine: 156 of 159 node:test cases pass.
  - `chatRuntimeLogic.test.ts:353` fails because the prompt has no `<tool_call>`. This is a real regression.
  - `uor_r4.test.ts:1705` fails on SIMD speedup (1.05x against 1.2x). It is a timing test.
  - `latexMarkdown` fails because katex is not installed.
  - With plain `node --test`, 19 of 21 files fail on extensionless imports.
- **Measured on this 4-core box:**
  - Gate 0 bench (`uor-r4-cpu-serve --tier 256k`): 16.4k tok/s on 1 thread, 62.9k tok/s across 4 independent streams.
  - The trained UORL v5 forward on random weights, through my own harness outside the repo: 256k at 2.4–2.7k tok/s, 1.5m at 1.0k tok/s, 6m at 1.6k tok/s, single thread. Turning the store off changes this by less than 10%.

## 5. Ranked gaps, bugs and unverified claims

1. **The Studio server exposes an unauthenticated shell.**
   - `/api/linux/exec`, `/exec-stream` and the PTY WebSocket have no auth. The Origin check only runs when an Origin header is present (server.ts:1590-1616, ptyTerminal.ts:459-480). The server listens on 0.0.0.0 (server.ts:2088), and commits target Cloud Run.
   - The "jail" is a regex denylist plus a `cd` wrapper (terminalShell.ts), which `builtin cd /` or python bypasses.
   - `/api/v1/bridge/stream` is unauthenticated, and the newest client takes over the bridge (server.ts:869-905).
   - `/api/v1` sends `Access-Control-Allow-Origin: *`.
   - If a deployment is live, anyone with its URL may have a shell as the server user.
2. **The 4D geometry is never trained.**
   - `w_rotor` is randomly initialised (model.rs:501) and has no gradient anywhere in the trainer. gate1.rs allocates grads for embed, ro, vocab, experts, conv, sh_out, sh_q and sh_k only.
   - So the S³ state, Hopf base point, SH basis, radial shell and expert routing are a frozen random function of the input plus a position clock. Only `router_bias` moves, through aux-free balancing.
3. **Long-range memory is a hard-coded bigram cache, so Rung 1 passes by construction.**
   - The learned memory's half-life is 29 tokens or less.
   - `run_rung1_recall_suite` (model.rs:1617-1715) tests the exact store, which replays "what followed this token last time for this speaker" with a +8 logit bonus. It uses 4 trials per length.
   - That is the L-009 case ("a reply that looks recalled may be a copy"). The store=OFF control satisfies L-010, but the ON arm measures a lookup table, not the model.
4. **The backward pass is not exact, though it is labelled "Exact BPTT"** (uor_r4_gate1.cu:1253-1352):
   - d_carrier is clipped to ±4.
   - The conv and SH input paths are scaled by 0.5.
   - dhmem is clipped.
   - The w_sh_q/k gradients are accumulated only where `dim % d_head == t % d_head`, a 1/d_head subsample tied to position.
   - These biased gradients may explain part of the training instability notes.
5. **The speed headline is for a different model.**
   - The Gate 0 bench runs `NativeHopfServeModel`: random weights and a two-stage E8 256-cell CSR readout that scores 256 centroids plus 2 cells of candidates instead of all 4096 vocab rows (cpu-serve lib.rs:115-150, 684-690; the full bank is the default, `--compact-bank` allocates 8 cells).
   - The trained v5 path uses a full-vocab readout and runs about 6–10x slower here. The README's 15–40k tok/s and its tier table (no 6m) describe the Gate 0 model.
6. **The Studio's default chat ("4D Hopf Local") is not a neural LM.**
   - It is regex intent routing plus templates plus lexical retrieval plus a trigram count model keyed by a hashed Hopf octant (App.tsx:395, sovereignModel.ts:414-972, d85Trainer.ts).
   - It quotes D11 "tok/s" from a hash-codebook loop as model speed (sovereignModel.ts:913, d11Runtime.ts:887-977).
   - `softmaxOps: 0` and `floatOps: 0` are constants that tests assert (d11Runtime.ts:121; uor_r4.test.ts:254-269).
7. **The only real LM in the Studio is a standard transformer.**
   - It is converted Qwen/Llama/SmolLM2/Gemma-4/BitNet, with a float32 KV cache, Q·K, RoPE and weighted V (convertedUorR4Model.ts:1370-1589).
   - "Softmax-free" there means a q-exponential `(1+d/256)^256`, which is a softmax approximation.
   - QAT trains with `(1+d/16)^16` (qat_gemma4_uor_r4.py:455-531) but the browser serves with ^256, so attention at serve time differs from training.
8. **Stale or unverifiable claims.**
   - The native README documents `--gate1-recall` and `--teacher-logits`, which main.rs does not accept. Native training has no distillation.
   - The "2.104 est_BPB / 48,193 tok/s" Gate 2A.2 result exists only as text in a hard-coded handoff prompt (ModelsView.tsx:133-145). No logs, checkpoints or eval records are in the repo.
   - `@google/genai` is a dependency that nothing imports.
   - The role-swap "attention" benchmark is 4 hand-written cases with a +180 exact-match bonus and a hard-coded legacy score of 0.023 (z256Popcount.ts:320-334, 467-518).

## 6. What is solid

- A clean, dependency-free integer forward pass with bit-exact scalar-vs-unrolled tests.
- Deterministic serialisation (UORL v2–v5 headers).
- Hand-written CUDA kernels with a CPU parity check.
- Honest n-gram baselines (uniform, unigram, bigram BPB) printed beside the model's BPB in training (gate1.rs:942-952, 1928-1932).
- The design (rotor plus short EMA memory plus ternary MoE) is a reasonable small recurrent LM to test. It just isn't yet the geometry-driven model the comments describe.

## 7. Next steps worth considering

- Put auth on, or turn off, the exec/PTY/bridge routes before any public deploy, and bind to localhost by default.
- Make `w_rotor` trainable, with a straight-through or tangent-space gradient through the quaternion normalisation. Alternatively, run an ablation with the rotor replaced by a fixed hash, to see whether the geometry carries any signal.
- Rebuild Rung 1 to measure recall with the store OFF on spans longer than 100 tokens. Report the store as a separate, labelled copy mechanism.
- Remove the clipping, 0.5 factors and subsampling from the SH backward, or document them. Then add a finite-difference gradient check for one block.
- Benchmark the trained v5 path and report that number as the speed result.
- Match the QAT and serving kernel exponent.
- Commit training logs and eval records next to any BPB claim.

---

# Serving check for the weights in training (added 12 Dec 2026, evening)

## Verdict

The serving stack can run the native UORL v5 weights from the Gate 2B trainer correctly. Both serving paths reproduce the training forward pass exactly:
- the Rust CPU server, `uor-r4-cpu-serve --load-uorl`
- the Studio's browser loader (`src/engine/uorLutLoader.ts`)

It is not ready for chat as is. The prompt tokenizer, the missing chat template and the browser speed need fixing first. Separately, `--resume` changes the model it resumes.

## Path from training to serving

- **Trainer:** `uor-r4-cuda-train --gate1` (run_gate2b.sh, tier `uor-hopf-6m`).
  - The GPU kernels hard-code v5 semantics: residual clamp ±192, residual added to the normed carrier.
  - It exports UORL v5 `.uor-lut` (header plus i16/2-bit payload; model.rs:563-650).
  - At export it reloads the file and checks GPU carrier and argmax against `forward_step_exact` on CPU for 32 tokens with alternating speakers and the store off. It bakes the checksum into the header and re-checks it on disk (gate1.rs:590-830, 2027-2069).
- **Rust serving:** `forward_step_exact` / `forward_step_with_rep_penalty` is the same code the trainer verifies against. The store is off in every serve call (cpu-serve main.rs:72, 198, 238).
- **Browser serving:** `parseUorlV2Model` + `forwardStepExactUorlV2` (uorLutLoader.ts:237, 623), reached only from the Models panel (ModelsView.tsx:197-202). It has no Clifford store, so it matches training.
- **Wasm build of cpu-serve:** exports no functions. It only holds the Gate 0 random-weight model, so trained weights have no Wasm path.
- **Gate 0 `NativeHopfServeModel` and D11:** cannot load `.uor-lut` files. They are unrelated to the trained weights.

## Parity test run here

- **Setup:** I built v5 files for the 256k tier (30.4 MB) and the 6m tier (78.7 MB) with every block weight set non-zero (conv, SH k/q/out, rotor, router bias, vocab bias) and serialized them through `save_file` / `load_file`.
- **Inputs:** 300 tokens, with the speaker switching every 37 tokens, plus a 20-token prompt followed by 60 tokens of rep-penalty generation.
- **Result:** the browser loader matched Rust on 300 of 300 greedy predictions and 60 of 60 generated tokens, for both tiers.
- **Rotor norm:** stays bounded at 1.015 to 1.032 over 50,000 tokens, so contexts longer than the 512 used in training do not drift.
- **Speed, single stream on this 4-core box:**

| Tier | Rust | Browser loader |
|---|---:|---:|
| 256k | 2.4k tok/s | 98 tok/s |
| 6m | 1.6k tok/s | 54 tok/s |

  The browser loader is slow because it does its arithmetic in BigInt.

## Mismatches and gaps, ranked

1. **The prompt tokenizer is not the corpus tokenizer.**
   - Both serving paths encode prompts by greedy longest match over vocab strings: `encode_greedy` (model.rs:2146) and `encodeTextGreedyHfBpe` (uorLutLoader.ts:1136).
   - They skip BPE merges and GPT-2 pre-tokenization, so they can emit token sequences the corpus tokenizer never produced.
   - The two paths also fall back differently on an unmatched character: id 0 in the browser, `char % vocab` in Rust.
   - The repo already has a merges-based `ByteLevelBpeTokenizer` (bpeTokenizer.ts:85), used only for converted models.
2. **No chat template at serve time.**
   - Prompts are fed raw as User, and generation starts immediately in the Assistant phase.
   - Training sets the speaker sign from `train.mask.u8` (0 is User, 1 is Assistant).
   - If the corpus wraps turns in role headers, serving has to emit the same headers and the same mask convention. I can't check this, because the corpus isn't in the repo.
3. **`--resume` changes the model.**
   - It rebuilds master weights as ±row_scale and zeroes AdamW moments (gate1.rs:56-70, 979-1090).
   - The commit kernel then re-derives each row's scale as mean|w| over all columns (uor_r4_gate1.cu:1355-1436). That shrinks every updated ternary row's scale to its non-zero fraction: about 0.69 for Gaussian-like weights, 0.61 for Laplace.
   - Rows that receive no gradient keep their old scale.
   - Warmup and the cosine schedule also restart from step 0.
   - I expect a loss jump after each resume. A GPU run would confirm it.
4. **Browser speed.** 54 tok/s for 6m. Possible fixes: give the Wasm build exported load and step functions, or replace BigInt with Int32 and `Math.imul`.
5. **Decoding.** Greedy plus a repetition penalty only, with no sampling option.
6. **Gemma-4 QAT path** (only if those weights are also in use):
   - Training uses `(1+d/16)^16`. The browser CPU kernel (convertedUorR4Model.ts:694-762) and the WebGPU kernel (webGpuTernaryEngine.ts:719-750, which multiplies by 1/256 and squares 8 times) serve `(1+d/256)^256` with a cutoff at d > -16.
   - At d = -8 the training weight is 1.5e-5 and the serving weight is 3.0e-4.
   - The exported manifest carries no field for the exponent.
7. **Coverage of the trainer's own parity check.** It covers only 32 synthetic tokens. Long-sequence saturation of the harmonic memory clamps (±32767) is never checked GPU against CPU.

## Fixes, in order

1. Tokenize prompts with the exact corpus tokenizer, using merges and pre-tokenizer, in both Rust and the browser. Add a test that decodes a validation slice, re-encodes it and compares the ids.
2. Apply the corpus chat template and speaker mask convention in both serving paths.
3. Make resume lossless:
   - Save the float master weights and Adam moments in a sidecar file, or rebuild master weights so that mean|w| is preserved (non-zeros at gamma/nz_frac).
   - Continue the LR schedule from the previous step.
   - Check the loss at step 0 after resume against the exported validation BPB.
4. Ship a fast browser path for trained weights (Wasm exports or an Int32 loader).
5. For the Gemma path, serve with the training exponent and record it in the manifest.
6. Run the GPU-vs-CPU parity check on a real 512-token validation slice too.
