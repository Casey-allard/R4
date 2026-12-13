# UOR-R4 Studio (https://uor-r4.ai.studio/) — review, corrected

Review date: 13 Dec 2026. First pass 03:31–03:40 UTC; correction 03:50–04:05 UTC. Read-and-inspect only: no settings, accounts or repos were changed. The first pass is kept unchanged in `REPORT-first-pass.md`.

Labels: **VERIFIED** = seen in the live page, the deployed bundle, the live API, or code at the cited file:line. **INFERRED** = my reading, not directly measured.

## A. Correction: what the first pass got wrong

The first pass judged R4 by the studio's built-in "4D Hopf Local" lane, which has no trained weights, and drew conclusions about R4 from it. That was the wrong target. The R4 model is the native integer Hopf model:
- you train it with the bundled Rust/CUDA trainer (the "uor-r4-native-gate1.tar.gz" bundle and the Gate prompt in the Models panel);
- a trained interim checkpoint is hosted on Hugging Face (`caseyallard/uor-r4-native-gate1-v12`, UORL v4);
- the studio loads it through **Settings → Models → "Load .uor-lut"**, plus a tokenizer `.json`.

I did not load or run that model in the first pass. Status of each first-pass claim:

| First-pass claim | Status now |
|---|---|
| "R4 local is not a trained model" (headline) | **Wrong as a claim about R4.** True only of the built-in lane, which is not the model you are building |
| Speed badges (106k / 362k / 14k tok/s) don't measure generation | **Built-in lane only.** Says nothing about the native model's speed (§B.3) |
| "0 floats / 0 MatMul / 0 Softmax" is hard-coded and false | **Half wrong.** The tile is hard-coded text, and the claim is false for the Qwen/Gemma lane. For the native R4 forward it holds: integer only, no softmax (§B.2) |
| The studio can't load v7/v8 checkpoints | **Stands** (verified in code). It does load the hosted v4 checkpoint |
| Native weights never reach chat or the API | **Stands** (verified in code) |
| Hopf rotor `w_rotor` has no gradient in pushed code | **Stands for pushed HEAD only.** I framed it as if that meant the geometry fails. That is not established; it is an open empirical question (§B.4) |
| Public prompt log at `/api/v1/traces` | **Stands.** It is a site bug independent of the model |
| Qwen lane's sparsemax will cost Qwen quality | **Wrong.** The served kernel is within a few percent of softmax. The real mismatch is Gemma: trained exponent 16, served exponent 256 (§D.3) |
| Hosted download hangs with no error | **Stands**, now for both hosted files, at ~610 MB in this cloud browser (§D.1) |
| Open API with no auth | **Stands.** A site issue, not about R4 |

## B. The native R4 model, judged on what it does

### B.1 Status of running the hosted model
**Not yet run by me.** Three things block it:
- This sandbox can't reach `huggingface.co`, and no fetch tool I have returns the binary.
- The HF repo has no `tokenizer.json` (its README says to serve with `--tokenizer tokenizer.json`).
- Without a tokenizer the studio turns prompt bytes into token IDs mod vocab (`ModelsView.tsx:195–200`), so a run without one would not be a fair test.

(Dropped: the files won't be attached. The studio's own hosted path serves the `.uor-r4.bin` models instead; see D.)

### B.2 Inference path (VERIFIED in code at `7e5b8b7`)
Native Rust, `uor-r4-core/src/model.rs` `forward_backbone_exact` (line 927). Per token:
1. Q8 embedding lookup.
2. Per block:
   - integer RMSNorm;
   - from v6: ternary INT4 popcount projections for q/k (and v at v8);
   - S³ rotor `dq = normalise(W_rotor·x + [4096,0,0,0])` in Q1.30 with integer `isqrt`, compose into the state quaternion, Hopf to S²×S¹;
   - 25 real L=4 spherical harmonics at the base point;
   - harmonic associative memory (gated delta-rule from v6);
   - 4-tap causal shift-conv;
   - shared expert plus top-2 of 120 H4 experts, as 2-bit ternary weights × 3-plane INT4 activations via AND+POPCNT.
3. Bottleneck → full 4,096-row ternary readout → argmax (`argmax_vocab_rows_int4`), plus the exact Clifford store bonus when enabled.

The forward has **no float operations**: I grepped the forward region and the only non-add/shift op is integer `isqrt`. There is no softmax or exp anywhere. The "0 floats / 0 softmax" claim is true for this path. "0 MatMul" holds in the sense of no dense float GEMM; the ternary popcount matvecs are integer dot products.

The browser loader (`uorLutLoader.ts`) mirrors this graph for v2–v6, using BigInt for the Q30 parts (168 BigInt sites). It is reachable only from the Models panel's 48-token generate button, which runs on the main thread.

Build check here: `uor-r4-core` builds at HEAD and **19/19 tests pass** (4-core sandbox, `target-cpu=native`).

### B.3 Measured quality and speed (your measurements, VERIFIED from the sources named)

Hosted checkpoint `uor-r4-native-gate1-v12` (HF README; 268M-token slice, 2M-token held-out split):

| File | Shape | Held-out BPB | Serve top-1 | Bigram baseline |
|---|---|---|---|---|
| 256k | 6 × 256 | **2.412** | 30.0% | 2.769 BPB, 20.3% |
| 1.5m | 8 × 512 | **2.340** | 31.9% | (same) |

That is about 0.36–0.43 BPB below bigram on held-out data, so the integer Hopf model is learning real structure beyond n-gram statistics. The README itself says these are pre-alpha and "do not hold a conversation".

Native CPU speed, from your wick session (12 Dec):
- v18.1 1.5m (UORL v7): **10.4–10.7k tok/s on 1 thread**, 147–174k tok/s across 32 threads on wick.
- M1: v14 1.5m 4.1k, v15 6m 2.0k, v17 1.5m 3.1k tok/s on 1 thread; 8 threads give 8–17k.
- All files load bit-exactly under the v19 binary.

Gate 2E (v19, UORL v8, 6m) at step 1,000: val NLL 3.385, est. 2.63 BPB, top-1 35.0%, 120/120 experts alive, hmem not saturating. This is on the clean direct-answer data, so it is not comparable with the v12 numbers above. Final QA samples print only after training ends.

In-browser Gate 0 kernel (studio button, measured by me in the cloud browser, LCG-random weights, so speed only): 256k 11.2k tok/s and 1.5m 2.0k tok/s on 1 thread.

### B.4 What this means for the studio (INFERRED unless marked)
- The native model's core claims check out in code: integer-only, popcount, no softmax, bit-exact across devices. Your logs show multi-thousand tok/s on one CPU thread for the 1.5m tier. Held-out BPB clearly beats bigram at 1.5M–6M parameters.
- The studio is the bottleneck, not the model:
  1. It can't load v7/v8, the files you train now (VERIFIED).
  2. A loaded native model never reaches chat or `/api/v1` (VERIFIED).
  3. The browser path is BigInt, which will be far slower than the Rust/WASM kernel (INFERRED; to be measured once I have a file).
  4. The tokenizer isn't shipped with the hosted checkpoint (VERIFIED).
- `w_rotor` getting no gradient (pushed HEAD) means the Hopf coordinates come from a fixed projection, while the memory keys/values, router, experts and readout around it are learned. Whether training the rotor helps is a question your gate ladder can answer with an ablation (rotor trained vs frozen at equal steps). I have no evidence either way and should not have implied it decides anything.

## D. The hosted `.uor-r4.bin` models, through the studio's own Download & Load (added in the redo)

### D.1 What I loaded, and what happened (VERIFIED, live, cloud browser, 13 Dec ~04:00 UTC)
- **Files tried, both via Settings → Models → Hosted Pre-Converted Checkpoints → Download & Load:**
  - `caseyallard/gemma-4-E4B-it-uor-r4-kl` → `gemma4-e4b-uor-r4-kl-recovery.uor-r4.bin` (2,818,639,632 B; the card calls it the flagship and says it auto-loads the 7,772-transition D11 draft table).
  - `caseyallard/Qwen2.5-1.5B-Instruct-uor-r4` → the 970,125,356 B `.uor-r4.bin`.
- **Result:** both downloads ran at 74–85 MB/s, then stopped with no error, Qwen at 608.0 / 925 MB and Gemma at 613.2 / 2,688 MB. Neither moved for over two minutes. I cancelled both. **Neither model reached the point of producing a token, so I have no output or tok/s for either.**
- **Why (INFERRED, not proven):** both stop at the same ~610 MB, which points to this cloud browser's storage or memory ceiling, not to your files. The code makes the stall silent: `uorR4Worker.ts:630–720` writes 16 MB chunks to IndexedDB and on a failed put falls back to holding chunks in memory, and nothing in the app calls `navigator.storage.estimate()` or handles a quota error. On your own machine with normal browser storage this is probably not hit; I can't confirm that from here.
- **Fix worth making either way:** check `navigator.storage.estimate()` against the file size before starting, and surface a put failure or a 30-second no-progress stall as an error instead of a frozen bar.

### D.2 How the studio runs these files (VERIFIED in code at `7e5b8b7`)
- Format: UOR4 v1–v3 header, JSON manifest, bit-plane ternary/INT weights with per-32 block scales (`uorBinaryExport.ts`). Gemma is 1-plane 1.58-bit; Qwen is 3-plane.
- Matvec is popcount over bit planes (WASM SIMD128 or WebGPU `countOneBits`). Activations, norms, RoPE and KV cache are Float32 (FP16 KV on WebGPU). So this lane removes multiplies from the weight side, not floats from the forward.
- Gemma was trained for this format by `scripts/qat_gemma4_uor_r4.py`: 1.58-bit QAT with KL recovery, exported as UOR4 v3.

### D.3 Gemma's attention: trained one way, served another (VERIFIED in code)
- **Trained** (`qat_gemma4_uor_r4.py:455–518`): Tsallis-16, `clamp(1 + (z − zmax)/16, 0, 1)^16`.
- **Served** (CPU `convertedUorR4Model.ts:694–720`, WebGPU `webGpuTernaryEngine.ts:743–754`): `clamp(1 + d/256, 0, 1)^256`, zero at d ≤ −16. The comments and the WGSL constant name call it Tsallis-16, but the code computes exponent 256. Nothing in the manifest selects the kernel; the flag defaults to true.
- **Size of the gap** (weight before normalising, d = score − max):

| d | trained (^16) | served (^256) | exp(d) |
|---|---|---|---|
| −2 | 0.118 | 0.134 | 0.135 |
| −4 | 0.0100 | 0.0177 | 0.0183 |
| −8 | 0.000015 | 0.000295 | 0.000335 |

  At d = −8 the served kernel gives a token about 20× the weight Gemma learned to expect, so its attention is flatter than in training. **INFERRED:** that will cost quality on the very model the QAT was meant to protect. One line fixes it: serve Gemma with `0.0625` and four squarings (exponent 16), or record the kernel in the UOR4 manifest and pick it at load. The earlier r4 repo review on 12 Dec flagged the same mismatch.

### D.4 What the model card says (VERIFIED, HF README)
Pre-release; 6 of 8 hand-read probes pass; "not yet tested live in Studio". That matches what I could do here: the studio path to this file has not been shown to finish in a cloud browser, and I found no session of yours with a live Studio run of it. Your local sessions I searched hold the native R4 gates (wick, v18.1–v19), not Gemma `.bin` results.

## C. First-pass findings (sections 0–6 below), with scope labels

## 0. Which version I looked at

- Deployed bundle: `/assets/index-BXmqHbxP.js` (1,661,776 bytes, sha256 `0620f2b6…5a76`, copy in `extracted/`). **VERIFIED.**
- It matches `Casey-allard/R4` HEAD **`7e5b8b7`** (12 Dec 22:27 −0500, "streamline VM routing"): the bundle loads `/vm/pyodide-worker.mjs` and `/vm/images/linux-6.18.7-snapshot.bin.gz`, which that commit added, and contains the exact strings from `src/engine/sovereignModel.ts` quoted below. **VERIFIED** (string match), so all file:line refs are to HEAD `7e5b8b7`.
- Live training (wick session, last update 12 Dec 23:41): **Gate 2E / v19, UORL v8**, 6m tier, step 1,000 val NLL 3.385, est. 2.63 BPB, serve top-1 35%. **VERIFIED** from that session's own report.
- Container network: this sandbox cannot reach `uor-r4.ai.studio` or `huggingface.co` directly. I used the cloud browser for the UI, Firecrawl to fetch the bundle and the public GET endpoints, and the Hugging Face hub tool for file listings.

## 1. What the studio is, screen by screen (VERIFIED, live UI)

- **Agent view** (default): chat with Agent/Ask modes, model picker, Context, Add Files, Web toggle, rules. Model picker lists exactly one local model: **"4D Hopf Local · Built-in · Browser"**. There is no item called "R4 local"; I take "R4 local" to mean this lane.
- **Files**, **Traces**, **Terminal** (v86 x86 Linux 6.18.7 in the browser, plus MVM RV64 and Pyodide workers).
- **Right panel**: "4D Hopf · Interactive" S³ plot and a "256-Cell CSR Admittance" grid. Before any chat it shows a built-in sample trace (`telemetry.ts:852`), so the "Answer #30 shells. 92%" you see on load is canned, not a live model.
- **Settings**: General (tool policy, open-web toggle, 4D-kept-fibre toggle, panels, custom system prompt), Tools (16 tools), Plugins & MCP, **Models**, GitHub (OAuth sign-in, not tested), **API Harness**.
- **Models panel**:
  - Hosted pre-converted checkpoints (HF): **Gemma-4 E4B-IT KL-recovery** (2,818,639,632 B, "1-plane 1.58-bit + Tsallis-16") and **Qwen2.5-1.5B-Instruct** (970,125,356 B, "3-plane Z/256Z 4-bit"), both from `huggingface.co/caseyallard/…`. Plus a paste-any-HF-URL box.
  - Upload a local `.uor-r4.bin` (UOR4 v1–v3) and a D11 draft `.json`.
  - Convert from raw SafeTensors in the browser: Qwen2.5-1.5B-Instruct, Qwen2.5-Coder-1.5B, SmolLM2-135M.
  - Sampling (temperature 0.35, top-p 0.9), max tokens, thinking budget.
  - "Serving Eval & Lawful Audit": 25K speed check, Hopf fibre recall, and an "UOR-R4 Arithmetic 0/0/0" tile.
  - Native Gate 2C.2 block: tarball download, "Load .uor-lut", "Run Gate 0 CPU Benchmark".
- **API Harness**: `https://uor-r4.ai.studio/api/v1`, hosted model `uor-r4-hopf-local`, "free, zero-auth", endpoints chat/completions, responses, models, traces; saved keyless endpoint profiles (Ollama/LM Studio/vLLM presets).

## 2. The built-in "4D Hopf Local" lane (VERIFIED in code and live) — not the trained R4 model

There are **no downloaded weights** for this lane. It is a hand-written answer composer over a small built-in text corpus plus an online count model.

Per turn, `SovereignUorR4Engine.runSovereignTurn` (`src/engine/sovereignModel.ts`):

1. Runs a "D11 forward pass" over the prompt (`d11Runtime.runD11ForwardPass`) for the Hopf/CSR telemetry. This feeds the panels; it does not choose words.
2. Builds slots from the Clifford store, 6 hard-coded "core shards" (`SOVEREIGN_CORE_SHARDS`, sovereignModel.ts:~110–150: Hopf, Z/256Z popcount, geometric attention, D85/D87, prime-router, Clifford store) and the first 600 characters of each workspace file.
3. Ranks shards by `lexicalOverlapScore` (share of non-stop-words found in the text) × 4.5 plus a small Z/256 term (sovereignModel.ts:~505–520).
4. Regex intents handle tools (shell, files, training, recall).
5. If no tool answered (sovereignModel.ts:~903–960):
   - greeting → template;
   - top shard overlap < 0.14 and file overlap < 0.18 → fixed "I'm not a general LLM" abstention text;
   - otherwise → **pastes the top shard's text verbatim**, optionally the second shard and a matching workspace line, then appends a 36-token "D11 Sovereign Integer Continuation".
6. The continuation is `D85UnifiedIntegerModel.generateAutoregressiveD11` (`d85Trainer.ts:646`): copies up to 64 characters from the best-matching stored snippet, then picks tokens greedily from **bigram + "Hopf trigram" count buckets** (32 rivals each), re-scored with a dot product against a **randomly initialised ternary core** (`ternaryCore.ts:89`, seed 1337) and a repetition penalty, then integer sparsemax, argmax.
7. The reply is then "streamed" in ~20 chunks with an 18 ms `setTimeout` between them.

**What "trained on its own documentation" means:** at boot and on every turn, `distillText` adds counts to those bigram/trigram buckets from (a) the 6 core shards, (b) ~12 hard-coded facts (`d11Runtime.ts:~300–378`), (c) each workspace file's first doc line + first 900 chars (`d11Runtime.ts:396`), and (d) every chat turn, including the engine's own replies (`distillAgentTurn`, `d11Runtime.ts:430`). It is an n-gram count table plus retrieval. No gradient training touches it at serving time, and the ternary core stays at its random seed unless the D85 epoch tool is run.

**Live evidence (cloud browser, 03:33 UTC):**
- Prompt: "Explain how the 4D Hopf fibration is used in UOR-R4 and what the Gate 2C.2 delta-rule memory does."
- Reply: the `core-hopf-4d` shard text word for word, then the `core-geometric-attention` shard word for word, then "Workspace Reference (src/engine/hopf_s3_q30.ts)", then the continuation: *"the U(1) radial fiber phasor [cos(psi), sin(psi)] and unwrapped = * * = 164- = */s: number, = ins + *"*. The first 64 characters are copied; the rest is the count model. The Gate 2C.2 half of the question was not answered at all.
- Prompt: "Write a Python function that reverses a linked list." Reply: "Exact Clifford Recall (0% Crosstalk) [Clifford .agent/rules/uor-r4.md.summary] # UOR-R4 Workspace Engineering Rules (5 lines)". Irrelevant; the abstention path did not fire because the Clifford-recall branch won first.

**What the speed numbers measure (VERIFIED):**

| Number shown | Value seen | What it actually times |
|---|---|---|
| "Traced 1262 tokens on S³ · 106,667 tok/s" | 106,667 | Tokenising and Hopf-stepping text that is already written (`ingestStreamChunkLive`, d11Runtime.ts:450), not generating it |
| "Writing response… 3,306 tok/s" | 3,306–3,525 | Same, over the chunked stream including `setTimeout` gaps |
| "D11 Sovereign Integer Continuation (14,222 tok/s)" | 14,222 | The 36-token count-model loop, counting the copied seed tokens as processed |
| "D11 Draft Kernel" (25K check) | 362,845 tok/s, 2.76 µs/tok | `runThroughputBenchmark` (d11Runtime.ts:887): a 32-dim integer loop over a synthetic token sequence (`tok = tok*7+13`); no model |
| Gate 0 CPU benchmark | 256k: 11,204 tok/s 1-thread; 1.5m: 1,981 tok/s; 2 threads 0.87× / 0.99× | `nativeHopfGate0.ts`: WASM-SIMD popcount forward with **LCG-random weights** (seed 0x554f5234, line 533). Real kernel speed for that shape, but not a trained model, and threads gave no speed-up here |
| "UOR-R4 Arithmetic 0 / 0 / 0 · 0 floats · 0 MatMul · 0 Softmax" | 0/0/0 | **Hard-coded text** in `ModelsView.tsx:~980`; nothing is measured |

So the lane is fast because there is almost nothing to compute: retrieval, a hash-bucket lookup and 36 greedy steps. **INFERRED:** none of these numbers is comparable to tokens/sec of a language model.

Also: `scoreRivalsInteger` multiplies (`sig[d] * vecs[…]`, d85Trainer.ts:~395), so "zero multiplications" is not literally true here; the "0 floats" claim holds only for the scoring arithmetic, not for timing or UI.

## 3. The Qwen / Gemma lane (converted transformers)

- **Source:** `huggingface.co/caseyallard/Qwen2.5-1.5B-Instruct-uor-r4` (one file, 970,125,356 B, no README or model card) and `caseyallard/gemma-4-E4B-it-uor-r4-kl` (2.82 GB `.bin` + 204,160 B draft JSON + README + SHA256SUMS; README says pre-release, 6/8 on hand-read probes, "not yet tested live in Studio"). **VERIFIED** (HF listing).
- **Format:** `.uor-r4.bin` = "UOR4" magic (0x34524f55), version u32 (v1–v3 accepted), manifest length/padded length, JSON manifest (config + tensor table), then bit-plane tensors with per-32-weight float block scales (`uorBinaryExport.ts:17–62`, `ternaryBitPlaneKernel.ts:51`). Downloaded in 16 MB chunks into IndexedDB. **VERIFIED in code.** I could not read the actual header bytes: the sandbox cannot reach HF and the HF tool refuses binary reads.
- **Runtime:** a custom engine, not WebLLM, transformers.js or llama.cpp.
  - `convertedUorR4Model.ts` (4,272 lines) on CPU, using a WASM SIMD128 bit-plane popcount matvec (`ternaryBitPlaneKernel.ts`, `wasmSimdTernaryKernel.ts`).
  - Or `webGpuTernaryEngine.ts` (4,431 lines) when `navigator.gpu` is present.
  - Runs in `/assets/uorR4Worker-mTO-hf4q.js`.
  - Activations, RMSNorm, RoPE, KV cache and block scales are **Float32**. SiLU and sampling use `Math.exp` (convertedUorR4Model.ts:1689, 2259, 2386). **VERIFIED.**
  - **INFERRED:** this is a standard 3-bit/4-bit weight-quantised transformer with a popcount matvec. It does matmuls in the usual sense, so the studio's "0 floats · 0 MatMul · 0 Softmax" labels do not describe this lane.
- **Attention normaliser:** default `useEpanechnikovSparsemax = true` (convertedUorR4Model.ts:2529). **Corrected:** the served kernel is `(1+d/256)^256`, cut to 0 at d ≤ −16, on both CPU (convertedUorR4Model.ts:694–720) and WebGPU (webGpuTernaryEngine.ts:743–754). That is within a few percent of exp(d) over the kept range, so for softmax-trained Qwen it is close to softmax with a hard tail cut. My first-pass "quality risk for Qwen" was overstated. The real mismatch is Gemma's; see D below.
- **Live test:** I started "Download & Load" for Qwen in the cloud browser. It reached 608 / 925 MB at 74.5 MB/s, then **stalled for over 2 minutes with no error**, and I cancelled it. **INFERRED:** most likely this cloud browser's storage quota. Either way the app shows no timeout or error when IndexedDB writes stall. So I have **no measured Qwen tok/s**; the "~25+ tok/s on WebGPU" on the page is the app's own claim.

## 4. Native Hopf model (your training target) vs the studio

- **The studio cannot load your current checkpoints.** The browser loader accepts **UORL v2–v6 only** (`uorLutLoader.ts:160–167`, the error string "expected v2–v6" is in the bundle). Gate 2D writes **UORL v7** (`run_gate2d.sh:4`) and Gate 2E writes **UORL v8** (`run_gate2e.sh:4`); native `model.rs:24–25` defines v7/v8. **VERIFIED.**
- **Even v2–v6 models never reach chat or the API.** "Load .uor-lut" only feeds a 48-token generate button inside the Models panel (`ModelsView.tsx:166, 192–203`). Without a tokenizer JSON, the prompt is raw UTF-8 bytes mod vocab, so it is not a real prompt. The loader is still BigInt-based (168 BigInt sites). **VERIFIED.**
- **The panel text is stale:** it advertises Gate 2C.2 / v17 / UORL v6, "512 slots" and "~40k tok/s 1.5m backbone". Your own v19 report shows 1.5m at about 3–4k tok/s on 1 M1 thread, and the in-browser Gate 0 run gave 1,981 tok/s for the 1.5m shape.
- **`w_rotor` has no gradient** at pushed HEAD `7e5b8b7` (random init `model.rs:557`; forward-only parameter in `gate1.rs` and `uor_r4_gate1.cu:215, 265`). The rest of the block is learned. Whether this limits quality is untested (see §B.4). **VERIFIED in pushed code only.**
- `/api/v1/chat/completions` (server.ts:283, 491) serves the **same 4D Hopf Local composer** to any caller (`/api/v1/health`: `loadedModel: null`, `authRequired: false`). Nothing you load in the browser is reachable through that API. **VERIFIED live.**

**Scope note (added in the correction):** this section described the built-in lane and the loader. It did not load or run a trained native R4 model, so it says nothing about how well the native model works.

## 5. Problems and risks, most important first

1. **Public prompt leak.** Every Studio turn on every lane (4D Hopf Local, converted Qwen/Gemma, external endpoint; App.tsx:3235, 3993, 4356) POSTs a trace to the server (App.tsx:715). `GET /api/v1/traces` returns the latest 30–100 traces to anyone, unauthenticated, with the full prompt text (`provenance.promptText`), per-token pieces of the reply, and attached-file and RAG chunk names (server.ts:433–464, telemetry.ts:64–70). I confirmed this live: my own test prompt was readable at that URL a minute later. Traces sit in server memory until the Cloud Run instance recycles. **VERIFIED.**
2. **The built-in lane's labels overstate what it does.** Labels like "D11 Sovereign Integer Continuation", "Local Weights: N tokens trained", the tok/s badges and the hard-coded "0/0/0" give a much stronger impression than the code supports. Off-topic questions get confident, irrelevant answers (the linked-list test). **VERIFIED.**
3. **The training target cannot be served.** There is no UORL v7/v8 loader, and no route from native weights to chat or the API. The studio is two format versions behind wick. **VERIFIED.**
4. **Speed figures measure the wrong thing.** 106k / 362k / 14k tok/s are tokenise-and-trace or synthetic loops (§2 table). Gate 0 numbers are random-weight kernels with no thread scaling in this browser. **VERIFIED.**
5. **The Qwen lane changes the attention function at inference** (sparsemax instead of softmax by default) on a post-training-quantised model with no model card or eval. Quality impact is not measured. **VERIFIED code; impact INFERRED.**
6. **"0 floats / 0 MatMul / 0 Softmax" claims are false for the Qwen/Gemma lane** (float32 activations, `Math.exp` in SiLU and sampling). **VERIFIED.**
7. **The hosted download can hang silently** (608/925 MB, no error, no timeout). Cause not proven. **VERIFIED symptom.**
8. **Open API surface.** `/api/v1/*` has CORS `*` and no auth, and `/api/net/search` is an unauthenticated proxy. Cloud Run has a $20 hard cap (your note), so the main risk is abuse eating that budget, not cost overrun. **VERIFIED routes; budget risk INFERRED.**
9. **Hopf rotor has no gradient** at pushed HEAD (§4); impact untested. **VERIFIED in pushed code only.**
10. **Repo hygiene:** `package.json` is still `react-example`; three studio codebases diverge (earlier audit). Lower priority.

## 6. What I did not do or could not check

- No Qwen or Gemma tok/s measured (download stalled; the cloud browser has no GPU).
- `.uor-r4.bin` header bytes not read (no network path to HF from the sandbox; the HF tool refuses binaries).
- GitHub OAuth, Plugins & MCP, and the API Harness "Send Test Request" button were not exercised.
- Worker bundles (`uorR4Worker-mTO-hf4q.js`, `nativeHopfGate0Worker-BW7aig8F.js`) were not fetched separately; their source was read from the repo at the matching commit.

## Files in this folder

- `REPORT.md` — this report (corrected).
- `REPORT-first-pass.md` — the first pass, unchanged, for the record.
- `extracted/index.html` — the live page.
- `extracted/index-BXmqHbxP.js.gz` — the deployed main bundle, gzipped.
- `extracted/SHA256SUMS` — checksum of the bundle.
- `extracted/asset-manifest.txt` — every asset, worker, weight URL and `/api` route the bundle references.
