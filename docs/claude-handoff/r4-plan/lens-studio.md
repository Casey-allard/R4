# Lens: the R4 web studio as a product

Reviewer lens: studio and product. Compared against Google AI Studio, ChatGPT and Claude web, LM Studio, Open WebUI, WebLLM Chat and Hugging Face Chat. Written 13 Dec 2026 from R4 @ `7e5b8b7`, `/mnt/project-files/r4-studio-review/REPORT.md`, the R4 program notes, and a WASM build-and-parity test I ran in `/tmp` (§2.3). I read only public pages and changed nothing live.

Labels: **VERIFIED** means seen in code, a log or my own measurement, with path:line. **INFERRED** means my reasoning.

## 1. Summary

1. The studio is a capable browser IDE: agent tools, VMs, terminal, GitHub, BM25 retrieval, an OpenAI-shaped API. But **the trained R4 model is nowhere in the product path**. Chat and `/api/v1` both serve the retrieval-plus-n-gram "4D Hopf Local" composer. A loaded `.uor-lut` reaches only a 48-token button on the main thread.
2. **Biggest finding, VERIFIED:** `uor-r4-core` has zero dependencies and compiles to `wasm32 + simd128` as-is. I wrote a 25-line export shim and got a **119 KB WASM file (39 KB gzipped)** that loads UORL v4–v8 and runs `forward_step_exact`. On deterministic v8 models of the 256k and 1.5m shapes it is **bit-exact with native x86** over 2,000 tokens (hashes match). It runs at 0.54× the speed of native `target-cpu=native` on the same CPU.
3. So drop the 1,286-line BigInt TypeScript port. It is already semantically stale: it still applies the odd-slot U(1) negation that v19 removed. Ship the Rust core as WASM in the browser **and** in the Node API server. One codebase gives train = serve = browser = API.
4. What blocks native chat is a package, not a kernel. Three pieces are needed: (a) the training tokenizer, which is a longest-match greedy encoder over a 4,096-entry `tokenizer.json`, not HF BPE merges; (b) the exact template `User: …\nAssistant:` + `' '` + answer + `\n\n`; (c) speaker phases User=0 / Assistant=1 per token. All three go in a versioned, SHA-256-bound manifest on Hugging Face.
5. Fix first: the public unauthenticated prompt log at `GET /api/v1/traces` (`server.ts:433`). Next: the open API and search proxy, Gemma served at exponent 256 when it was trained at 16, the silent download stall, and the hard-coded speed and "0 floats" labels.
6. Threads: the site sends no COOP/COEP headers, so `crossOriginIsolated` is false and there is no `SharedArrayBuffer`. That explains why Gate 0 got 0.87×/0.99× from two threads.
7. Speed tension, stated once. Browser WASM ≈ 0.5× native. Native today is 10.4k tok/s (1.5m, 1 thread, Ryzen 9950X) and 5,990 tok/s (6m). Browser single-thread is therefore about 5.6k and 3.2k. Reaching 10k+ in the browser needs about 2× from kernels or real threads (§3).
8. Plan: milestones **S0–S9**, about **48 engineer-days**. In order: trust fixes → WASM core and parity → model package → native chat and API lane → OPFS download → threads → in-studio eval harness → chat-management parity → R4-native differentiators → tools and agent for the native model.
9. The eval harness (S6) is how Casey sees progress. It runs Rung 1/2/3, held-out BPB, subsets of MMLU-Pro, GSM8K, HumanEval and BBH, and blind side-by-side against DeepSeek V4.1 Flash through an API, all as a per-checkpoint scoreboard.
10. Differentiators no rival can copy: live Hopf/S³ telemetry from the real forward (`forward_step_exact` already returns the fibre point), exact UOR object recall, bit-exact replay of any reply from (model sha, seed), O(1)-memory recurrent conversations with instant branch and regenerate, and fully offline use.

## 2. What the evidence says

### 2.1 Gap list (for reconciling with AI Studio's review)

| Element | Status | Evidence |
|---|---|---|
| Browser loader for UORL v7/v8 | **ABSENT** in repo; **BUILT+MEASURED as a prototype** by me (Rust→WASM) | TS rejects >v6 at `src/engine/uorLutLoader.ts:158-168`; Rust accepts v4–v8 at `uor-r4-core/src/model.rs:163-167`; prototype §2.3 |
| Native model in chat | ABSENT | Chat paths 0/1/2 only: endpoint, converted `.uor-r4.bin`, built-in (`App.tsx:2728-2730`); `HarnessTarget` kinds `hopf-local`/`converted-local`/`browser-endpoint` (`App.tsx:398, 1090-1095`) |
| Native model in `/api/v1` | ABSENT | `server.ts:490` always calls `harnessModel.runSovereignTurn` (the composer); `/health` reports `loadedModel: null` (`server.ts:406-412`) |
| Tokenizer shipped with weights | ABSENT | HF `uor-r4-native-gate1-v12` has no `tokenizer.json` (REPORT §B.1); trainer reads `$DATA_DIR/tokenizer.json` on wick (`run_gate2e.sh:25`) |
| Encoder parity, browser vs training | BUILT-UNMEASURED | Training packs with `BpeFastEncoder` longest-match (`model.rs:2364-2420`, `uor-r4-cpu-serve/src/main.rs:833-848`); browser has a TS `encodeTextGreedyHfBpe` (`ModelsView.tsx:195`), never byte-compared |
| Chat template in browser | ABSENT | Models panel sends the raw prompt with no `User: …\nAssistant:` wrapper (`ModelsView.tsx:192-203`) |
| Speaker phase per token | BUILT (TS v6 semantics) / stale for v8 | TS still applies odd-slot `u1Sign` (`uorLutLoader.ts:673, 771`); v19 removed it (`run_gate2e.sh` header, point 4) |
| Streaming | BUILT for the converted lane; **simulated** for the built-in lane | Built-in streams finished text in chunks with an 18 ms `setTimeout` (`sovereignModel.ts:993`); API "streams" 4-word slices of a finished reply (`server.ts:533-538`) |
| Sampling for native | ABSENT in browser (greedy + rep-penalty only) | Rust exposes greedy and rep-penalty (`model.rs:1755-1820`); converted lane has float temperature/top-p (`convertedUorR4Model.ts:2269, 2386`) |
| Stop handling for native | Rust only, checked every 8 tokens | `gate1.rs:2712`, `cpu-serve/main.rs:258` |
| Web Worker for native | ABSENT (main thread) | `ModelsView.tsx:202` calls `generateWithUorlV2Model` synchronously |
| Threads (`SharedArrayBuffer`) | ABSENT | No `Cross-Origin-*` header in `server.ts` or `vite.config.ts` (grep); Gate 0 2-thread 0.87×/0.99× (REPORT §2 table) |
| Storage-quota check, stall detection | ABSENT | No `navigator.storage.estimate`/`persist` anywhere in `src/` (grep); quota error falls back to memory silently (`uorR4Worker.ts:~665`) |
| Checksums on download | ABSENT in R4; DESCRIBED as prior art in uor-r4 | No sha256 or `crypto.subtle` in the worker download (grep); uor-r4 Butterfly V4 binds checkpoint and tokenizer by SHA-256 (`stage1/uor-r4-code.md:142`) |
| Measured telemetry | Partial; several labels hard-coded | `ModelsView.tsx:984, 1186` "0 floats · 0 MatMul · 0 Softmax"; stale "~40k tok/s 1.5m", "512 slots" (`ModelsView.tsx:997`); canned sample trace on load (`telemetry.ts:850-870`) |
| Hopf panel tied to the live model | ABSENT (driven by `d11Runtime`, not by R4 weights) | REPORT §2 step 1; `forward_step_exact` already returns `HopfFiberPointQ30` (`model.rs:1761`) |
| Auth on `/api/v1`, private traces | ABSENT | `authRequired: false` (`server.ts:410`); public GET traces (`server.ts:433-441`); CORS `*` (`server.ts:392`) |
| Open proxy | Present | `POST /api/net/search` (`server.ts:820`), `/api/net/github*` (`server.ts:925, 1019`), no auth or rate limit |
| Gemma attention kernel | Mismatch | Trained ^16 (`scripts/qat_gemma4_uor_r4.py:455-518`); served ^256 (`convertedUorR4Model.ts:694-720`, `webGpuTernaryEngine.ts:743-754`) |
| Conversation management | BUILT-basic | localStorage, capped at 16 sessions (`App.tsx:1039`); no regenerate, edit, branch, search or export (grep found none) |
| Files / RAG | BUILT | BM25 chunk retriever (`localRagRetriever.ts:2, 194`) |
| Tools / agent | BUILT (17 tools) for the endpoint and built-in lanes | `agentToolHarness.ts:87-357`; tool-call grammar (`toolCallGrammar.ts`) |
| Eval harness | Partial / synthetic | "25K speed check" is a synthetic loop (`d11Runtime.ts:887`); "Arithmetic 0/0/0" is hard-coded (`ModelsView.tsx:~980`) |

### 2.2 What the native model gives a product (VERIFIED)
- The forward is pure integer with no exp or softmax (`model.rs:927` onward; REPORT §B.2). Train = serve is bit-exact GPU = CPU = disk (wick Gate 2E log, BRIEF).
- The model is **recurrent**: per-conversation state is a `UorlV2State` (`model.rs:872`) and there is no KV cache. Product consequences (INFERRED):
  - memory per conversation is constant;
  - "regenerate" or "edit and branch" is a state snapshot and restore, not a re-prefill;
  - a 4,096-token prompt costs 4,096 steps (about 0.4 s at 10k tok/s) with no quadratic term.
- `forward_step_exact` returns `(argmax, logit, HopfFiberPointQ30)` (`model.rs:1755-1774`). Live S³/S² telemetry costs nothing.
- Rung 1, exact recall from the Clifford store at 64–4,096 tokens, passes with a 0% store-off control (BRIEF). That gives a real "exact recall" feature to show.
- Trained shapes are small: 6m ≈ 77 MB on disk (`run_gate2e.sh` header), 1.5m smaller. Downloading and holding them in a browser is easy today.

### 2.3 Rust→WASM prototype (VERIFIED, my run, 13 Dec, 4-core Xeon @ 2.1 GHz sandbox)
- `cargo build --release --target wasm32-unknown-unknown -C target-feature=+simd128` on a **copy** of `uor-r4-native` builds `uor-r4-core` and `uor-r4-cpu-serve` cleanly in 9 s. `uor-r4-cpu-serve` already carries a `wasm32 simd128` popcount kernel (`cpu-serve/src/lib.rs:31-80`).
- I added a shim crate exporting `r4_alloc`, `r4_load(bytes)` (→ `UorlV2Model::from_bytes`, `model.rs:664`) and `r4_step(tok, speaker)` (→ `forward_step_exact`). Result: **119,171 B WASM, 38,632 B gzipped**.
- Parity test: a deterministic v8 model (`UorlV2Model::new_deterministic`, seed 0x5eed), 2,000 steps (32 User then Assistant), store on, FNV hash of the emitted tokens:

| Shape (random weights) | File | Native hash | WASM (Node 22) hash | Native tok/s (target-cpu=native) | WASM tok/s |
|---|---|---|---|---|---|
| 256k | 30.6 MB | f530d28c8a347b3c | **f530d28c8a347b3c** | 1,876 | 1,016 (0.54×) |
| 1.5m | 132.6 MB | eae9b2fe565d4d17 | **eae9b2fe565d4d17** | 319 (generic build) | 387 |

- Caveat: these are random full-bank weights on a slow sandbox CPU through the generic `forward_step_exact`. They are not comparable with wick's 10.4k tok/s. Wick's figure comes from `cpu-serve` paths and compacted banks (INFERRED). The measured facts are bit-exact parity and a ≈0.5× WASM/native ratio.

### 2.4 Training-format facts the studio must reproduce (VERIFIED)
- Template: prompt `"User: " + prompt.trim() + "\nAssistant:"` with mask 0, then answer `" " + answer.trim() + "\n\n"` with mask 1 (`cpu-serve/src/main.rs:833-848`).
- Training speaker for input token t is `mask[t] != 0` → Assistant (`gate1.rs:241`). Prompt tokens are fed as User and generated tokens as Assistant (`gate1.rs:2703-2716`).
- **Only User and Assistant appear in training.** `System` and `ToolResponse` exist in the enum (`lib.rs:22-27`) but no corpus row uses them. A system prompt or tool output sent to the native model today is out of distribution (INFERRED). This is the main product dependency on the training lens.
- There is no EOS token. Turn end is `\n\n` and the next turn begins `User:`.

### 2.5 Competitor baseline (INFERRED from public product pages)
- Google AI Studio (https://aistudio.google.com): prompt gallery, system instructions, structured output, function calling, code execution, grounding, token counter, compare mode, "Get code", API keys.
- ChatGPT / Claude web: projects, file and RAG, memory, artifacts/canvas, code interpreter, connectors and tools, voice, branching and edit, share, export.
- LM Studio (https://lmstudio.ai/docs): HF model search and download with quant selection, local OpenAI-compatible server, presets, RAG over files, speculative decoding.
- Open WebUI (https://docs.openwebui.com): multi-user, RAG and knowledge, tools and functions, pipelines, arena with Elo, prompt library, export.
- WebLLM Chat (https://webllm.mlc.ai, https://chat.webllm.ai): WebGPU in-browser models, cached in Cache/IndexedDB, offline after first load, OpenAI-style JS API.
- HF Chat (https://huggingface.co/chat): model switcher, assistants, web search, tools.
- R4 already matches or beats most of them on agent IDE features: VMs, terminal, GitHub, 17 tools. It is far behind on conversation management, model distribution, evaluation and trust.

## 3. Hard constraints from this lens (arithmetic shown)

1. **Browser speed:** WASM ≈ 0.54× native, measured. Projected single-thread browser throughput:
   - 1.5m: 10.4k × 0.54 ≈ **5.6k tok/s**;
   - 6m: 5,990 × 0.54 ≈ **3.2k tok/s**.

   Casey's ">10k tok/s in browser" needs at least 1.8× (1.5m) or 3.1× (6m) more than that. Routes:
   - (a) kernel work in Rust that also helps native: compact expert banks, readout shortlist, simd128 popcount everywhere;
   - (b) real WASM threads for the expert and readout split, which needs COOP/COEP plus a threads build;
   - (c) speculative decoding with a cheap draft. The studio already has D11 draft plumbing (`speculativeHopfDraft.ts`).

   Earliest test: S1 measures the WASM/native ratio on the real v19 file on the same machine.
2. **UI throughput:** 10k tok/s at a 60 Hz display is about 167 tokens per frame. React re-rendering per token cannot keep up. Flush decoded text once per `requestAnimationFrame` from a worker ring buffer, and render markdown incrementally (`incrementalDecoder.ts` exists). There is no `requestAnimationFrame` batching in `App.tsx` today (grep).
3. **Download:** Casey's ceiling is 1 GB. At 100 Mbit/s that takes 80 s; at 25 Mbit/s, 320 s. Today's 6m file is 77 MB: about 6.2 s at 100 Mbit/s. "Served immediately" therefore needs progressive load (small tier first, swap in larger) and a warm start from OPFS. The cloud browser stalled at about 610 MB (REPORT §D.1), so quota must be checked before downloading.
4. **Memory:** wasm32 linear memory is capped at 4 GB. Memory64 now ships in Chromium and Firefox but not everywhere. A model under 1 GB plus state fits wasm32. Plan for ≤2 GB of weights to stay portable to Safari.
5. **Threads:** `SharedArrayBuffer` requires `Cross-Origin-Opener-Policy: same-origin` with `Cross-Origin-Embedder-Policy: require-corp` (or `credentialless`). Rust `wasm32-unknown-unknown` with atomics needs nightly `-Zbuild-std` or `wasm-bindgen-rayon`. Stable Rust cannot do it today (INFERRED from toolchain status; to be confirmed in S5).
6. **API server:** the API runs on Cloud Run with a $20 cap (REPORT §5.8). The same WASM runs in Node (VERIFIED §2.3), so no native addon is needed. One vCPU at about 0.5–1k tok/s for 6m, scaled from my sandbox, can serve a few concurrent streams. A rate limit is required.

## 4. Recommended work: milestones S0–S9

The brief asks for milestones with measures. None of them blocks moving forward: each records a number and triggers a path decision. Effort is engineer-days (ed). Hardware is named per measure. "Wick" means Ryzen 9950X + RTX 4090. "M1" means Casey's Apple M1.

### S0: Trust and correctness hotfixes (2 ed). Do first, ideally today.
- **Prompt leak:**
  - remove the public `GET /api/v1/traces`, or put it behind an owner token;
  - stop POSTing full `provenance.promptText`, reply pieces and file or RAG names (`App.tsx:713-719`, `telemetry.ts:64-70`);
  - keep traces in the browser (IndexedDB); server upload becomes opt-in, with the prompt redacted to a hash;
  - clear the in-memory `serverTraces` on deploy.
- **API and proxy:**
  - per-IP token-bucket rate limit on `/api/v1/*` and `/api/net/*`;
  - optional API key (S3 adds key management);
  - restrict CORS `*` to the chat routes;
  - search and GitHub proxies require a same-origin session cookie.
- **Gemma kernel:** serve exponent 16 (`0.0625`, four squarings) at `convertedUorR4Model.ts:694-720` and `webGpuTernaryEngine.ts:743-754`. Add `attention_kernel: "tsallis16"` to the UOR4 manifest and select the kernel at load; default to exp/softmax for files without the field.
- **Download stall:**
  - call `navigator.storage.estimate()` against file size before starting;
  - surface the quota error instead of the silent memory fallback (`uorR4Worker.ts:~665`);
  - raise a 30 s no-progress error;
  - call `navigator.storage.persist()`.
- **Labels:**
  - delete hard-coded "0 floats · 0 MatMul · 0 Softmax" (`ModelsView.tsx:984, 1186`) and stale "~40k tok/s / 512 slots / Gate 2C.2" text (`ModelsView.tsx:994-1021`);
  - show only measured numbers, each with what it measures;
  - show the startup sample trace as "example", or not at all;
  - rename the built-in lane "Retrieval demo (no trained weights)";
  - the converted lane shows "ternary weights, float activations".
- **Measures:**
  - `curl https://uor-r4.ai.studio/api/v1/traces` from a fresh client returns 401/404;
  - a regression test asserts that no prompt text leaves the browser by default;
  - Gemma kernel unit test: served weight at d = −8 equals 1.5e-5 ±1%;
  - a download into a quota-limited profile fails with a visible error in ≤30 s;
  - `grep -n "0 floats" src/` returns hits only inside the measured-telemetry component.
- **Path decision:** none needed; this is hygiene.

### S1: Rust core as WASM, with a parity harness (4 ed)
- New crate `uor-r4-native/crates/uor-r4-wasm`, placed in the workspace so it merges into uor-r4 with the rest. Exports:
  - `load(bytes) → handle`; `state_new`, `state_clone`, `state_free`;
  - `step(handle, state, tok, speaker) → (argmax, logit, hopf point, expert ids)`;
  - `logits_into(ptr)` (the 4,096 integer logits);
  - `rung1_suite`;
  - `encode(text)` and `decode(ids)`. The core tokenizer loads from a path today (`model.rs:2238`); add a `from_json_str`.
- Use plain `extern "C"` or `wasm-bindgen`. Follow uor-r4's Butterfly V4 export shape: `load/start/stepBatch/reply/cancel/release` (`stage1/uor-r4-code.md:142`).
- Delete the BigInt TS forward (`uorLutLoader.ts`, 1,286 lines, 67 BigInt lines) once parity passes. Keep only header parsing for the UI.
- Parity CI, adopting uor-r4's rule that "the CLI is the independent oracle the Studio is checked against":
  - native vs WASM token hash for 2,000 steps on deterministic v4–v8 models of all three tiers;
  - the same on the real files v12 (v4), v18.1 (v7) and v19 (v8).
- **Measures:**
  - hashes bit-exact (15 synthetic + 3 real);
  - WASM/native single-thread ratio on the v19 6m file, on wick and M1 (native `cpu-serve`, Chrome stable). Today's synthetic figure is 0.54×.
- **Path decision:**
  - ratio <0.4× → profile and add simd128 intrinsics in the Rust hot loops (popcount dot, readout) before anything else;
  - ratio ≥0.7× → threads (S5) become the main lever for 10k.

### S2: The R4 model package (3 ed)
- HF repo layout per release, `caseyallard/uor-r4-native-<gate>-<ver>`:
  - `model.uor-lut`;
  - `tokenizer.json`;
  - `manifest.json`;
  - `SHA256SUMS`;
  - `README.md` with measured metrics;
  - optionally `self.uorobj`, a Clifford-store pack for self-knowledge.
- `manifest.json` fields:
  - `package_version`, `uorl_version`, `tier`;
  - `sha256` of model and tokenizer;
  - `encoder: "longest-match-greedy-v1"`, `vocab_size: 4096`;
  - template `{user:"User: ", assistant:"\nAssistant:", answer_lead:" ", turn_end:"\n\n"}`;
  - `speaker_map {prompt:0, generated:1}`, `stop: ["\n\nUser:", "\nUser:"]`;
  - trainer commit, corpus id, val BPB/top-1, Rung results;
  - `min_runtime` (WASM ABI version).
- A root `index.json` lists packages, so the studio can list "R4 native" releases without hard-coding URLs.
- The studio verifies SHA-256 while streaming. WebCrypto cannot hash incrementally, so put an incremental sha256 in the WASM crate.
- The studio refuses a tokenizer whose hash does not match the manifest.
- **Measures:**
  - browser `encode` of the 2M-token val split's source text reproduces `val.tokens.u16` byte for byte (Chrome, M1);
  - studio greedy replies on the three Rung 3 prompts equal the trainer's `[RUNG 3 QA GREEDY]` lines for the v19 file **character for character** (`gate1.rs:2694-2730`; log in `sources/wick-latest-events.txt`).
- **Path decision:** any byte mismatch means stop and fix the encoder or template before any quality judgement. A drifted template would make every chat-quality reading meaningless.

### S3: Native chat lane and API lane (5 ed)
- Add `HarnessTarget` kind `'r4-native'`. It runs in a dedicated worker holding the WASM instance and per-session states.
- Streaming: the worker posts token ids to the UI in a ring buffer, and the UI flushes per animation frame (§3.2).
- Sampling. Greedy is the default and is bit-exact with the trainer. On top of the integer logits:
  - integer top-k;
  - temperature through a fixed-point exp LUT;
  - top-p on integer cumulative weights;
  - seeded PCG RNG.

  No float enters serving, so (seed, model sha, prompt) replays bit-exact. The trainer's rep-penalty (window 24, q8 48; `cpu-serve/main.rs:221-228`) is an option.
- Stop: check decoded text for `\n\nUser:` / `\nUser:` on every token (today it is every 8) and trim.
- Multi-turn: carry the state across turns. Snapshot it after each turn for regenerate and branch. Measure state size in S3.
- System prompt and self-knowledge:
  - until System-phase data exists in the corpus, a "system prompt" is prepended as User text, and the UI says so;
  - self-knowledge comes from `self.uorobj` loaded into the Clifford store at load time, plus the BM25 RAG block in the prompt;
  - when the corpus adds System and Tool phases (training lens), the manifest declares `speakers_trained: [0,1,2,3]` and the lane switches automatically.
- API:
  - `server.ts` loads the same WASM in Node with the package from HF;
  - `/api/v1/chat/completions` with `model: "uor-r4-native-<ver>"` runs real tokens with true SSE;
  - `/health` reports `loadedModel` and sha;
  - the composer stays under its renamed id.
  - Add "Local API" docs pointing at `uor-r4-cpu-serve` with an OpenAI-compatible HTTP mode (prior art: uor-r4 `openai_loopback`, `stage1/uor-r4-code.md:204`).
- Make the native model the **default** chat model as soon as S3 works. Its model card shows measured BPB, top-1 and Rung status. This is not a quality gate; Casey asked for none.
- **Measures:**
  - time to first token after load ≤50 ms for a 64-token prompt (Chrome, M1);
  - sustained browser tok/s on 1.5m and 6m, logged per turn;
  - API p50 tok/s on Cloud Run, 1 vCPU;
  - zero main-thread long tasks over 50 ms during generation (Chrome Performance panel).
- **Path decision:** browser tok/s below 50% of native on the same machine → reopen S1 profiling before S5.

### S4: Distribution and download (4 ed)
- Replace 16 MB IndexedDB blob chunks with OPFS files written through a worker `FileSystemSyncAccessHandle`.
- Resume with HTTP Range after a failure.
- Hash while streaming.
- Load progressively: fetch and run the smallest tier first (instant answers), then hot-swap to the larger tier when it finishes.
- Cache WASM and manifest with a service worker so the studio works fully offline.
- Show "storage used / available" and an evict button.
- **Measures:**
  - cold start to first token for 6m (77 MB) ≤10 s at 100 Mbit/s;
  - warm start from OPFS ≤1 s (Chrome, M1);
  - resume after a forced network drop at 50% finishes without restarting;
  - an airplane-mode reload of the studio chats with the cached model.
- **Path decision:** if future packages approach 1 GB, add expert-on-demand sharding: download the router and shared trunk first and fetch experts lazily by H4 id. This also suits the prime-router lens.

### S5: Threads (5 ed)
- Serve `COOP: same-origin` and `COEP: credentialless`, falling back to `require-corp`. Check HF downloads (CORS), GitHub OAuth (full redirect, not a popup) and VM assets.
- Build `uor-r4-wasm` with atomics through nightly `-Zbuild-std` or `wasm-bindgen-rayon`.
- Two uses:
  - **batch** parallelism: N workers, each with its own instance, for the eval harness and many chats;
  - **single-stream** split of experts and readout rows over a `SharedArrayBuffer` arena, mirroring native `step_token_multicore` (`cpu-serve/src/lib.rs:482`).
- **Measures:**
  - `crossOriginIsolated === true` on the live site;
  - eval-batch speed-up ≥3× on 4 threads;
  - single-stream speed-up recorded at 2/4/8 threads (M1 and a Ryzen laptop).
- **Path decision:** single-stream speed-up <1.3× (synchronisation cost per token too high) → use threads only for batch, and put speculative decoding (D11 draft table + one native verify per k tokens) on the 10k path instead.

### S6: Eval harness inside the studio (6 ed). This is how progress becomes visible.
- A "Scoreboard" tab. Each row is a package (v12, v18.1, v19, …); each column is a measure. All runs are deterministic and seeded, results go to IndexedDB, and runs export as JSON.
- **Rung 1:** exact recall at 64/512/4,096 tokens, store on vs off. The core already has it (`run_rung1_recall_suite`, `model.rs:1828`).
- **Rung 2:** n-gram and bigram baselines on the same slice.
- **Rung 3:** the three QA probes plus a 50-prompt fixed set, greedy, with replies shown in full. No auto-pass claims; mark "answers the question" by hand or with an LLM judge.
- **Held-out BPB and top-1** on a 64k-token subset of the 2M val split shipped in the package. BPB needs log-softmax over the integer logits; that float runs only in the evaluator, never in serving.
- **Benchmark subsets,** 200 items each, fixed seed:
  - MMLU-Pro (choice log-likelihood);
  - GSM8K (exact match);
  - HumanEval (pass@1, run in the existing Pyodide worker);
  - BBH (exact match).

  Target line: **DeepSeek-V4.1-Flash-Base** = MMLU-Pro 74.1, BBH 86.1, HumanEval 79.4, GSM8K 93.0, MATH 61.1 (https://arxiv.org/pdf/2609.19969, Table 1). It is 552B total parameters with 8B prefill / 16B decode active (same source; https://deepseek.com/en/news/deepseek-v4-1-flash/).
- **Arena:** blind side-by-side of the native model vs any API model through the existing browser-endpoint path (DeepSeek V4.1 Flash with Casey's own key). Local Elo, plus tok/s and cost per reply.
- **Speed panel:** measured tok/s (prefill and decode, 1/N threads), ms per token, and bytes touched per token from `TierConfig::active_bytes_per_token` (`lib.rs:100`). It replaces every static speed label.
- **Measures:**
  - the full scoreboard for one package runs in ≤15 min on an M1 (4 workers);
  - results for v19 match the trainer's val numbers (BPB 2.164 best-checkpoint ±0.01 on the shared subset).
- **Path decision:** this gives the program its single shared readout. If the browser scoreboard and the trainer disagree, the instrument is wrong. The diagnosis found 33 of 64 failures were instrument or process failures (`stage4/concepts/diagnosis.md`).

### S7: Chat-management parity, tranche 1 (10 ed)
Ranked by value to Casey and users:
1. Conversations in IndexedDB, unlimited (today: 16 in localStorage), with search, rename, pin, folders.
2. Edit and regenerate with branches. For native these are cheap state snapshots.
3. Export and import as Markdown and JSON with model sha and seed (replayable).
4. Prompt library and system-prompt presets.
5. Per-model settings presets.
6. File attach to RAG for every lane, including native via the prompt block (BM25 exists).
7. API keys page: create and revoke keys for `/api/v1`, with usage counts.
8. Share link: off by default, read-only snapshot, and an explicit choice.
9. Token and latency meter per message (`ComposerContextMeter.tsx` exists).

Measure: a 25-task UX checklist compared side by side with Open WebUI and AI Studio; ≥20/25 at parity.

### S8: R4-native differentiators (6 ed)
- **Live geometry:** the Hopf panel plots the actual per-token `HopfFiberPointQ30`, the chosen H4 experts, hmem slot occupancy and the Clifford store hits from the running model. Remove `d11Runtime`-driven visuals from native turns.
- **Exact object recall:** a panel listing store hits with content address. Later, the prime-address view from the UOR/prime-router lens: atom primes, composite products, gcd as shared content.
- **Replay and provenance:** every reply carries (package sha, seed, sampler params). "Replay" reproduces it bit for bit in browser or API, which no float stack can promise.
- **Offline / private badge:** shown when no network request left the page during a turn, measured with a fetch interceptor rather than asserted.
- **Measures:** telemetry adds ≤3% to tok/s; replay of 100 stored replies is 100% identical in Chrome, Firefox and Safari.

### S9: Tools and agent mode for the native model (4 ed of studio work; needs training data)
- Studio side:
  - feed tool results as `ToolResponse` phase tokens;
  - constrain tool-call JSON by masking integer logits with the existing grammar (`toolCallGrammar.ts`); argmax over masked integers stays exact.
- Training side: the corpus must contain System and Tool turns in a declared template (training lens).
- Measure: a 30-task tool suite (workspace_read/grep/write, linux_exec in v86) with success rate per package on the scoreboard.
- Multimodal: later, once the text model holds conversations.

**Totals:** S0 2 + S1 4 + S2 3 + S3 5 + S4 4 + S5 5 + S6 6 + S7 10 + S8 6 + S9 4 = **49 engineer-days**. No GPU hours. The critical path S0→S1→S2→S3 is about 14 ed and puts the trained model in chat and the API.

### Repo consolidation note
- There are three divergent studios:
  - R4: React/Vite + Node, this review;
  - uor-r4 `web/studio`: vanilla JS, Butterfly V4 worker, `wasm_bindgen` exports, SHA-bound checkpoint and tokenizer (`stage1/uor-r4-code.md:141-142`);
  - lexlean-r4 `public/`: `app.js` + 12 MB WASM, under "no `fetch(`" gates that forced contortions (`stage1/lexlean-r4.md:291`).
- Recommendation:
  - R4 is the base;
  - take from uor-r4 the SHA-binding protocol and the oracle-parity practice;
  - take nothing from lexlean-r4's gate style;
  - keep `uor-r4-wasm` inside `uor-r4-native/` so Casey's later merge into UOR-Foundation/uor-r4 brings the browser runtime with it;
  - rename `package.json` (`"react-example"`);
  - move VM, terminal and GitHub into a "Workbench" area so the chat path stays lean.

## 5. Decision points

| Result | Changes the path to |
|---|---|
| S1 WASM/native ratio <0.4× | Rust simd128 hot-loop work before S3/S5 |
| S2 template/encoder mismatch found | Fix it, then re-read every Rung 3 result, including v19's. The trainer's own probe uses the same encoder, so this checks the browser only |
| S3 browser tok/s ≥10k on 1.5m (single thread, M1/Ryzen) | Threads only for batch; focus on 6m and larger speed |
| S5 single-stream thread speed-up <1.3× | Speculative decoding with the D11 draft as the 10k route in browser |
| Packages grow past ~300 MB | Expert-on-demand sharding (S4 path) and progressive tiers |
| Corpus adds System and Tool speakers | Turn on true system prompts and S9 agent mode for native |
| Scoreboard disagrees with trainer numbers | Treat as an instrument bug first, not a model result |

## 6. Top risks from this lens, with the cheapest early test

1. **Template or tokenizer drift silently ruins chat quality.** Test: S2 byte-compare of the val split, plus the Rung 3 string equality. About 1 ed.
2. **System, tool and self-knowledge features are untrained for native**, so they look broken. Test: run the three Rung 3 probes with and without a prepended system line and compare against the trainer. 0.5 ed after S3.
3. **The prompt leak keeps exposing users** until S0 ships. Test: one curl. Fix in hours.
4. **WASM threads need nightly Rust or `wasm-bindgen-rayon`, and COOP/COEP may break embeds or OAuth.** Test: 1-day spike on a branch deploy, checking `crossOriginIsolated`, an HF download and the GitHub login.
5. **UI cannot render 10k tok/s and the browser janks.** Test: feed synthetic 20k tok/s into the chat view and measure long tasks. 0.5 ed.
6. **Abuse of the open API burns the $20 Cloud Run cap.** Test: load-test the rate limiter after S0.
7. **Scope creep.** The IDE features (VMs, GitHub) keep getting priority over the model path. Test: the S3 milestone date. If the native model is not default chat within about 3 weeks, re-plan.
8. **Format churn** (7 UORL versions in about 30 h, `stage1/r4.md:37`) breaks loaders. Mitigation: the WASM compiled from the trainer's own core makes every new version loadable on day one. The manifest's `min_runtime` field flags incompatibility.

## 7. Expected disagreements with other lenses
- **Kernels/speed:** may favour hand-written WAT or WebGPU kernels like Gate 0's (`nativeHopfGate0.ts:408`). I say Rust→WASM first for guaranteed parity, then optimise inside Rust. A WebGPU single stream at 10k tok/s gives a 100 µs per-token budget against several dispatches per token, so it is likely latency-bound (INFERRED). Keep WebGPU for batch and eval.
- **Architecture:** new mechanisms (Cayley-Dickson attention, Kuramoto clock, nested S³) will mean UORL v9+. I ask that each version lands in `uor-r4-core` with a serialiser, so the studio inherits it automatically, and that the manifest declares the speaker and template contract.
- **Training/data:** I need System, Tool and self-knowledge turns in the corpus, and the tokenizer published with the weights. The training lens may rank these below scale and token count.
- **Measurement:** may want the scoreboard on wick only. I want the same harness in the browser, because that is where Casey looks and where serving happens.
- **UOR/prime router:** may want the object-store and prime-address UI earlier than S8. I would only reorder if Rung 1 recall is the headline demo.
- **AI Studio's own gap list:** its builder may keep extending the TS loader. I recommend deleting it in favour of WASM, because it already diverges (u1Sign).

## 8. Open questions for Casey (max 5)
1. Is the hosted `/api/v1` meant to be public, or only yours and invited users? This decides between keys-only and a rate-limited free tier.
2. May prompt traces stay on the server at all? My default is browser-only, with opt-in upload.
3. Which `tokenizer.json` on wick (`$DATA_DIR/tokenizer.json`) is canonical, and may it be published next to the weights on HF?
4. May the site send COOP/COEP headers for multi-thread WASM, even if a few embeds or popup flows need changing?
5. Should the VM, terminal and GitHub workbench stay in the main view, or move behind a tab so chat with the native model is the front door?

---
Scratch used: `/tmp/lens-studio-wasm/` (copy of `uor-r4-native` plus the shim, examples and Node script), deleted after this run. The installed `wasm32-unknown-unknown` Rust target was left in place. Nothing in the clones or on any site was modified.
