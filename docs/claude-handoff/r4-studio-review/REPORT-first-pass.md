# UOR-R4 Studio (https://uor-r4.ai.studio/) — what it actually serves

Review date: 13 Dec 2026, 03:31–03:40 UTC. Read-and-inspect only: no settings, accounts or repos were changed.

Labels: **VERIFIED** = seen in the live page, the deployed bundle, the live API, or code at the cited file:line. **INFERRED** = my reading, not directly measured.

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

## 2. How "4D Hopf Local" really works (VERIFIED in code and live)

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
- **Attention normaliser:** default `useEpanechnikovSparsemax = true` (convertedUorR4Model.ts:2529). Softmax is only the A/B fallback (line 1575). Qwen2.5 was pre-trained with softmax, and this file has no record of being fine-tuned for sparsemax. **INFERRED risk:** swapping the normaliser at inference on a post-training-quantised Qwen will cost quality. Gemma's README says its QAT used Tsallis-16, which is closer, but still not the same function.
- **Live test:** I started "Download & Load" for Qwen in the cloud browser. It reached 608 / 925 MB at 74.5 MB/s, then **stalled for over 2 minutes with no error**, and I cancelled it. **INFERRED:** most likely this cloud browser's storage quota. Either way the app shows no timeout or error when IndexedDB writes stall. So I have **no measured Qwen tok/s**; the "~25+ tok/s on WebGPU" on the page is the app's own claim.

## 4. Native Hopf model (your training target) vs the studio

- **The studio cannot load your current checkpoints.** The browser loader accepts **UORL v2–v6 only** (`uorLutLoader.ts:160–167`, the error string "expected v2–v6" is in the bundle). Gate 2D writes **UORL v7** (`run_gate2d.sh:4`) and Gate 2E writes **UORL v8** (`run_gate2e.sh:4`); native `model.rs:24–25` defines v7/v8. **VERIFIED.**
- **Even v2–v6 models never reach chat or the API.** "Load .uor-lut" only feeds a 48-token generate button inside the Models panel (`ModelsView.tsx:166, 192–203`). Without a tokenizer JSON, the prompt is raw UTF-8 bytes mod vocab, so it is not a real prompt. The loader is still BigInt-based (168 BigInt sites). **VERIFIED.**
- **The panel text is stale:** it advertises Gate 2C.2 / v17 / UORL v6, "512 slots" and "~40k tok/s 1.5m backbone". Your own v19 report shows 1.5m at about 3–4k tok/s on 1 M1 thread, and the in-browser Gate 0 run gave 1,981 tok/s for the 1.5m shape.
- **Hopf geometry is still not trained** at HEAD `7e5b8b7`: `w_rotor` is random-initialised (`model.rs:557`) and has no gradient buffer in `gate1.rs`; it appears only as a forward parameter (`uor_r4_gate1.cu:215, 265`). The v8 "learned H4 router" and "learned V-projection" are learned, but the S³ rotor that defines the Hopf coordinates is a fixed random projection. **VERIFIED in code.** If the wick run uses an unpushed trainer, this may differ.
- `/api/v1/chat/completions` (server.ts:283, 491) serves the **same 4D Hopf Local composer** to any caller (`/api/v1/health`: `loadedModel: null`, `authRequired: false`). Nothing you load in the browser is reachable through that API. **VERIFIED live.**

**Bottom line (INFERRED from the above):** today the studio's only built-in "model" is retrieval plus an n-gram table. Its real language-model capability comes from the converted Qwen/Gemma lanes or an external endpoint. None of the Hopf-trained native weights are served anywhere in the studio.

## 5. Problems and risks, most important first

1. **Public prompt leak.** Every Studio turn on every lane (4D Hopf Local, converted Qwen/Gemma, external endpoint; App.tsx:3235, 3993, 4356) POSTs a trace to the server (App.tsx:715). `GET /api/v1/traces` returns the latest 30–100 traces to anyone, unauthenticated, with the full prompt text (`provenance.promptText`), per-token pieces of the reply, and attached-file and RAG chunk names (server.ts:433–464, telemetry.ts:64–70). I confirmed this live: my own test prompt was readable at that URL a minute later. Traces sit in server memory until the Cloud Run instance recycles. **VERIFIED.**
2. **The studio presents a retrieval and n-gram composer as a model.** Labels like "D11 Sovereign Integer Continuation", "Local Weights: N tokens trained", the tok/s badges and the hard-coded "0/0/0" give a much stronger impression than the code supports. Off-topic questions get confident, irrelevant answers (the linked-list test). **VERIFIED.**
3. **The training target cannot be served.** There is no UORL v7/v8 loader, and no route from native weights to chat or the API. The studio is two format versions behind wick. **VERIFIED.**
4. **Speed figures measure the wrong thing.** 106k / 362k / 14k tok/s are tokenise-and-trace or synthetic loops (§2 table). Gate 0 numbers are random-weight kernels with no thread scaling in this browser. **VERIFIED.**
5. **The Qwen lane changes the attention function at inference** (sparsemax instead of softmax by default) on a post-training-quantised model with no model card or eval. Quality impact is not measured. **VERIFIED code; impact INFERRED.**
6. **"0 floats / 0 MatMul / 0 Softmax" claims are false for the Qwen/Gemma lane** (float32 activations, `Math.exp` in SiLU and sampling). **VERIFIED.**
7. **The hosted download can hang silently** (608/925 MB, no error, no timeout). Cause not proven. **VERIFIED symptom.**
8. **Open API surface.** `/api/v1/*` has CORS `*` and no auth, and `/api/net/search` is an unauthenticated proxy. Cloud Run has a $20 hard cap (your note), so the main risk is abuse eating that budget, not cost overrun. **VERIFIED routes; budget risk INFERRED.**
9. **Hopf rotor still untrained** at pushed HEAD (§4). **VERIFIED in pushed code only.**
10. **Repo hygiene:** `package.json` is still `react-example`; three studio codebases diverge (earlier audit). Lower priority.

## 6. What I did not do or could not check

- No Qwen or Gemma tok/s measured (download stalled; the cloud browser has no GPU).
- `.uor-r4.bin` header bytes not read (no network path to HF from the sandbox; the HF tool refuses binaries).
- GitHub OAuth, Plugins & MCP, and the API Harness "Send Test Request" button were not exercised.
- Worker bundles (`uorR4Worker-mTO-hf4q.js`, `nativeHopfGate0Worker-BW7aig8F.js`) were not fetched separately; their source was read from the repo at the matching commit.

## Files in this folder

- `REPORT.md` — this report.
- `extracted/index.html` — the live page.
- `extracted/index-BXmqHbxP.js.gz` — the deployed main bundle, gzipped.
- `extracted/SHA256SUMS` — checksum of the bundle.
- `extracted/asset-manifest.txt` — every asset, worker, weight URL and `/api` route the bundle references.
