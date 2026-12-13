# 02 — R4 (HEAD a6b44d5), lexlean-r4, and the three published studios

Mapped 12 Dec 2026, read only. No builds, tests or servers were run in this pass. "VERIFIED" means I read it in code at the cited file:line. "CLAIMED" means a comment, README or commit message says it and I did not confirm it. Comparisons with other studios come from general knowledge and are marked that way.

Repos:
- `Casey-allard/R4` at `a6b44d5` (12 Dec 2026 15:14 −0500), local copy `/home/user/src/r4`.
- `Casey-allard/lexlean-r4`, depth-100 clone, HEAD `fee82f8` (2 Dec 2026), local copy `/home/user/src/a2/lexlean-r4`.

## 1. Summary

- **R4 moved three commits past the v15 review (`6b741d3`), all on 12 Dec:**
  1. **UORL v6 / Gate 2C.2 ("v17").** It adds ternary W_q/W_k projections and an 8-slot gated "delta-rule" memory with the clamp at 16384.
  2. **A client-side WASI + QuickJS shell** over an IndexedDB filesystem. The server PTY/exec shell was **deleted**.
  3. **A browser VM router** with two engines: v86 x86 Linux (Buildroot bzImage) and a prebuilt MVM RV64IMAC wasm.
- **The security headline from the review is fixed.** There is no shell, PTY or bridge on the server any more.
- **The model-side findings mostly still hold:**
  - `w_rotor` is still untrained, so the S³/Hopf/SH geometry and H4 routing are still a frozen random function of the input.
  - Memory reach improved from about 29 to at most about 88 tokens of half-life.
  - The Rung-1 "recall" still exercises the exact Clifford bigram store.
  - Prompts are still greedy-tokenised, there is still no chat template, and resume is still lossy.
  - The browser UORL path still runs in BigInt, and the trained weights are still reachable only from the Models panel, not from chat or the API.
- **The "browser tab serves a local API to other harnesses" feature is not implemented in any of the three codebases.**
  - R4 removed its only route for it, the server relay `/api/v1/bridge/*` (comment at App.tsx:893).
  - Its `/api/v1/*` (OpenAI-compatible) is served by the Node server, and only by the template engine `SovereignUorR4Engine`.
  - lexlean-r4 has OpenAI- and Anthropic-shaped handlers inside its wasm, but they can be called only from JavaScript in the same page.
- **lexlean-r4 is a LexLean (Lean 4 via `.lex.tex`) model-plus-codegen project**, not a lexer.
  - It has 0 `sorry` and 0 axioms.
  - Of its roughly 15.4k theorem proofs, 15,071 are `reflexivity`, 392 `decide` and 1 `congruence`. They are closed evaluations of concrete instances, not general theorems.
  - Its autonomous "engine" marks claims "proved" by `rfl` on hard-coded constants, and "compiles" Q&A strings into a lookup-table `.uorlut`.
  - Its chat default is a Qwen3-0.6B ("holo") lane. Its native LUT model is a retrieval table of training turns.
  - The engine's last commit is 2 Dec, although the cron entry still exists.
- **The three published pages are three different apps.** Details in §7.

## 2. R4 changes since v15 (`git log 6b741d3..HEAD`, 3 commits, 38 files, +8,956/−4,351)

| Commit | What changed (verified) |
|---|---|
| `bdeacd8` UORL v6 | **model.rs:** `UORL_V6_VERSION`, `ASSOC_MODES_V6 = 8`, `HEAD_DECAY_Q8_V6 = [128..254]` (model.rs:34), and `w_attn_q`/`w_attn_k` ternary bit-plane matrices of size (nh·8)×d in the file format and forward (model.rs:893). Delta update at model.rs:987.<br>**CUDA forward and backward** (uor_r4_gate1.cu), **trainer** (`adamw_ste_2bit` for wq/wk, gate1.rs), **v6 loader** in `uorLutLoader.ts`.<br>**`run_gate2c.sh`** (Gate 2C.2, tier 1.5m, 16k steps, batch 32 × seq 512, LR 0.0025).<br>**cpu-serve:** `--peek-corpus` corpus/tag inspector and a v6 parity checksum. |
| `6032c6d` WASI/QuickJS | Adds `wasmBrowserShell.ts` (1,884 lines), `wasmQuickJsRuntime.ts`, `browserIndexedDbFs.ts`. **Deletes** `server/ptyTerminal.ts`, `server/terminalShell.ts` and their test, and about 950 lines of server.ts. |
| `a6b44d5` VM router | Adds `browserVmRouter.ts` (default engine `linux-v86`, line 65), `linuxV86Host.ts`, `mvmHost.ts`, `vmNetworking.ts`. Vendors v86 (`libv86.js`, `v86.wasm`, SeaBIOS/VGABIOS), `buildroot-bzimage.bin` (8.0 MB), and the prebuilt `pkg-mvm/uor_r4_mvm_bg.wasm` (1.3 MB). Its source, "crates/uor-r4-mvm" per mvm-worker.mjs:1, **is not in this repo**. |

## 3. Architecture at HEAD

### 3.1 Native Rust (`uor-r4-native/`: core, cpu-serve, cuda-train)

The per-token recurrent forward is still `forward_backbone_exact` (model.rs:847).

**v6 block (VERIFIED):**
- RMSNorm.
- Rotor `dq = normalize(W_rotor·x + 1)`, `s3 ← s3⊗dq`, Hopf to S²×S¹. W_rotor is random-initialised at model.rs:510.
- 25 real L=4 spherical harmonics at the S² point.
- New in v6, per head and slot m:
  - Projections: `k_m = clamp(SH_k + W_attn_k·x, ±256)` and `q_m` likewise (model.rs:893, 952-953).
  - Update per dimension i and slot m: `mem ← clamp( (λ·mem)(256−|k_m|)/256 + k_m·v_i/16, ±16384 )` (model.rs:987).
  - Readout: `Σ_m q_m·mem/16384`.
- Then shift-conv, the shared expert plus top-2 of 120 ternary experts, the hyperspherical residual, and the bottleneck to the full-vocab readout.

**What the "delta rule" is, mathematically:**
- With `β = |k_m|/256` the update is `mem ← (1−β)·λ·mem + β·(sign k_m·16·v)`. That is a convex combination, so `|mem| ≤ max(λ|mem|, 16|v|)`. The "cannot rail-saturate" claim is correct up to integer rounding, and the clamp is a backstop.
- It is the DeltaNet update `S ← S(I−βkkᵀ)+βvkᵀ` restricted to a **diagonal key basis**: each slot is a fixed orthogonal key e_m, gated by β_m.
- Equivalently it is gated linear attention with a key-dependent forget gate. It is **not** the full projection delta rule, which subtracts S·k along a learned direction.
- Capacity is 8 slots per head. Per block that is 8 heads × 8 slots × d_head 64.

**Horizon (VERIFIED):**
- The slowest decay is 254/256, a half-life of ln2/ln(256/254) ≈ **88 tokens** (the model.rs comment says ~88; `run_gate2c.sh` says ~128, which is wrong).
- Any non-zero key shortens it further, by the factor (1−β).
- Long-range recall beyond about 100 tokens therefore still has no learned path.

**"No matmul" (CLAIMED):**
- The claim holds only in the sense of no dense float GEMM.
- v6 adds two ternary INT4 matvecs per block per token (`matvec_int4_q8_clamped`, model.rs:893), on top of the expert matvecs.
- That is exactly the BitNet-style popcount matmul.

**Tests (CLAIMED, not run here):** two new v6 tests in model.rs.
- A hand-wired 64-token key-value recall with cos > 0.95.
- A 512-token adversarial-DC non-saturation test (`max|hmem| ≤ 8192`).
- Both use manually set weights, so they show the mechanism can store and recall, not that training learns to.

**Trainer (VERIFIED):**
- v6 trains `w_attn_q`/`w_attn_k` (STE AdamW, gate1.rs), plus the earlier set.
- `w_rotor` still has no gradient: it appears in gate1.rs only as a device copy and in the forward kernel at uor_r4_gate1.cu:215/272, with no grad buffer.
- Resume still rebuilds the master weights as ±row_scale shadows (`bitplane_to_shadow_f32`, gate1.rs:56-70).
- `prev_steps` is used only for logging and the header (gate1.rs:1099-1124, 2256, 2333).
- Resume accepts only v6 checkpoints, so a v5 run cannot be resumed into v6 (gate1.rs:1102).

**Serving CLI (VERIFIED):**
- `--load-uorl` with the prompt fed entirely as `SpeakerPhase::User` and greedy longest-match encoding (`dec.encode_greedy`, cpu-serve main.rs:234; model.rs:2219).
- No chat template and no mask flip.
- `--peek-corpus` counts `User:`/`Assistant:`/`<think>` tags (main.rs, new). It is a useful first step towards a correct template.

### 3.2 TypeScript model and engines in the Studio

| Engine | Where it is reachable | What it is |
|---|---|---|
| `4d-hopf-local` (default) | Chat default; server `/api/v1/*` (server.ts:12, 464-510) | `SovereignUorR4Engine`: regex intents, templates, retrieval and a trigram model (unchanged since v15) |
| `converted-local` | Chat | Converted Qwen/Llama/Gemma/BitNet **transformer** (`convertedUorR4Model.ts`, unchanged) |
| `browser-endpoint` | Chat | Any keyless OpenAI-compatible base URL, fetched straight from the browser (App.tsx ~2800, chatRuntimeLogic.ts:314-410). Presets: Ollama :11434, LM Studio :1234, vLLM :8000 (ApiHarnessView.tsx:52-56) |
| Native UORL v2–v6 | **Models panel only** (ModelsView.tsx:166, 202, 48-token generate) | `uorLutLoader.ts` parse and forward, 168 BigInt sites. About 54 tok/s for 6m was measured in the earlier review |

- The trained weights are **not wired into chat or `/api/v1`**.
- I found no API-key support for model endpoints. Bearer headers exist only for MCP servers (App.tsx:550).

### 3.3 Server (`server.ts`, 1,205 lines)

**VERIFIED:**
- **Routes:** GitHub OAuth (88-226), repos, a tarball of `uor-r4-native` (322-382, `execFile tar` with fixed arguments), `/api/v1/{health, models, chat/completions, responses, traces}` with CORS `*` (384-402), `/api/net/search` (a DuckDuckGo/Wikipedia proxy, unauthenticated), `/api/net/github` and `/api/net/github-clone` (repo name regex-validated, uses the caller's OAuth cookie), and a trainer-script download.
- **Listen:** `0.0.0.0` (server.ts:1197).
- **Gone:** exec, PTY, WebSocket and the bridge.

## 4. Studio feature inventory vs the best web studios

The right-hand column is from general knowledge, not measured.

| Capability | R4 at HEAD (verified) | Reference studios (general knowledge) |
|---|---|---|
| **Editor** | `CursorEditor.tsx` is a custom textarea with diff hunks and checkpoints (`diffAndCheckpoints.ts`). No Monaco or CodeMirror (package.json) | StackBlitz/bolt.new, Firebase Studio and Replit use Monaco or CodeMirror with LSP |
| **Agent loop and tools** | 16 tools (agentToolHarness.ts): workspace list/read/write/replace/delete/grep, `linux_exec` (now routed to the browser VM), github clone/fetch/pull/push/status, web_search, artifact_write, task_plan, studio_view. Also MCP servers, skills/plugin marketplace, rules/workflows, local RAG, and a local folder through the File System Access API (localFolderBridge.ts:85) | bolt.new, Lovable, v0 and Replit Agent plan and edit multiple files, run, and self-fix on errors |
| **Runtime and preview** | xterm.js terminal. Options: v86 x86 Linux 6.18.7 with 9p `/workspace` synced to IndexedDB; MVM RV64IMAC (C99 cc, CoW snapshot); a JS shell emulator. Python, git, npm, cargo, curl and apt are **explicit "unavailable" stubs** in the shell (wasmBrowserShell.ts:1858-1871). **No live app-preview iframe found** in R4 (lexlean-r4 has one) | bolt.new and StackBlitz: WebContainers (Node, npm, dev server, preview URL). Replit and Firebase Studio: cloud VMs. v0 and Lovable: hosted preview and deploy |
| **Networking from the VM** | v86 `FetchNetworkAdapter`, so only CORS-permitting hosts; custom relay is opt-in. "Stitch P2P" is `BroadcastChannel` between same-browser tabs only. There is **no `RTCPeerConnection` anywhere**, despite comments (vmNetworking.ts:8, 239-330) | — |
| **Models** | Template engine, converted transformers, any OpenAI-compatible endpoint (keyless), UORL viewer | Google AI Studio and Firebase Studio: Gemini. Others: hosted frontier models |
| **Deploy and hosting** | None found | One-click deploy (Netlify, Vercel, Firebase) is standard |
| **Git** | GitHub OAuth, server-side clone over the REST API, push tools | Standard |

**Largest gaps against "equal to the best":**
- A real package-manager-capable runtime with a dev-server preview, such as WebContainers or a v86 image with node and npm.
- A Monaco/LSP editor.
- Deploy.
- API-key provider profiles.
- A competent default model. The product's own model is not usable in chat yet.

## 5. Local API feature ("the open tab serves an API for other harnesses")

**Status: not implemented** in R4, lexlean-r4 or, from the pages, uor-r4.

- **R4.**
  - `/api/v1/chat/completions` and `/responses` are OpenAI-compatible, including SSE streaming (server.ts:558-689).
  - They are served by the **Node server** using `SovereignUorR4Engine`, not by the browser and not by the trained weights.
  - The earlier tab relay `/api/v1/bridge/stream` was removed (App.tsx:893). That relay was the only mechanism by which an external client could reach a model running in a tab.
- **lexlean-r4.**
  - `dispatch_v1_messages` and `dispatch_v1_chat_completions` exist in wasm (crates/wasm/src/lib.rs:8601-8616; api.rs:1269, 1536).
  - They are called from page JavaScript only (public/app.js:9176-9197).
  - `coi-serviceworker.js` does not intercept `/v1`.
- **Design note.** A page cannot listen on a TCP port. Feasible designs:
  1. A localhost or hosted relay that the tab dials out to by WebSocket, with auth and a pairing token. This is the old bridge done safely.
  2. A browser extension with native messaging to a small local shim.
  3. WebRTC to a CLI peer.
  4. A Service Worker, which serves same-origin callers only, so it does not reach external harnesses.

  Options 1 and 2 are the realistic ones. Each needs an auth and origin story, which the removed bridge lacked.

## 6. Earlier-review findings at HEAD

| # | Finding (v15) | Status at a6b44d5 | Evidence |
|---|---|---|---|
| 1 | Unauthenticated exec/PTY, regex jail, bridge takeover | **Fixed** (deleted) | server.ts has no exec/pty/ws routes; ptyTerminal.ts and terminalShell.ts deleted |
| 1b | Listens on 0.0.0.0; `/api/v1` CORS `*`; unauthenticated | **Still holds** (lower risk now: CPU-only template engine) | server.ts:1197, 390; also an open search proxy, `/api/net/search` (server.ts:818) |
| 2 | `w_rotor` untrained | **Still holds** | model.rs:510 random init; no grad buffer in gate1.rs; .cu:215/272 forward only |
| 3 | SH memory half-life ≤29; Rung 1 tests a bigram store | **Partly**: half-life now ≤88; store and suite unchanged | model.rs:34, 987; store model.rs:811, 1047-1065; suite model.rs:1690 (lengths 64–4096, 4 trials) |
| 4 | "Exact BPTT" not exact | **Partly fixed**: 1/d_head subsample removed (warp-shuffle full head) and gate derivative added; ±4 clips and 0.5/0.25 factors remain | uor_r4_gate1.cu:1369-1371 (gate grad), 1362 and 1394-1395 (clips), 1410 (`0.5f` factors and clip) |
| 5 | Speed headline is Gate 0 random-weight model | **Still holds**: README unchanged; Gate 2C targets "40k tok/s on 32T" (multi-thread) | uor-r4-native/README.md; run_gate2c.sh:9 |
| 6 | Default chat is not a neural LM | **Still holds** | server.ts:12, 464-510; App.tsx engine label `4d-hopf-local` |
| 7 | Only real LM is a converted transformer; QAT/serve exponent mismatch | **Still holds** (files unchanged) | `git diff --stat` shows no change to convertedUorR4Model.ts |
| 8 | Stale README flags; unused `@google/genai` | **Still holds**: README still documents `--gate1-recall` / `--teacher-logits`, which main.rs does not parse; `@google/genai` imported nowhere | package.json:16; grep finds no imports |
| S1 | Greedy prompt tokenizer, no chat template | **Still holds**; `--peek-corpus` added to inspect | cpu-serve main.rs:234; model.rs:2219 |
| S3 | Lossy `--resume` | **Still holds** | gate1.rs:56-70, 1099-1124 |
| S4 | Browser BigInt (54 tok/s at 6m) | **Still holds**; the v6 path adds more BigInt matvecs | uorLutLoader.ts (168 BigInt sites, v6 block ~650+) |
| S– | Wasm cpu-serve exports nothing for trained weights | **Still holds** (no wasm-bindgen exports added) | cpu-serve unchanged apart from main.rs |

## 7. lexlean-r4

**What it is (VERIFIED):**
- "A pure LexLean implementation of UOR-R4, modeled with PrismPM" (README).
- Sources are 183 `.lex.tex` modules in `src/R4` with 331 control files in `tests/lexlean`. Each embeds a JSON "semanticmodule" AST that LexLean compiles to Lean 4 (toolchain v4.32.1) and projects into Rust (`crates/wasm/src/lexlean_generated.rs`, 54.7k lines).
- The README lists 28 slices: configuration, finite geometry, objectives, binders, admission, routes, learning transitions, word ops, BLAKE3/SHA-256, Unicode/BPE tokenizer, JSON, snapshot codec, discrete trunk, durable memory, the browser runtime, the integer LUT stack, and the autonomous engine.

**Proof status (VERIFIED by grep):**

| Proof kind | Count |
|---|---|
| `sorry` | 0 |
| declared axioms (`"axioms":[]` everywhere) | 0 |
| `reflexivity` | 15,071 |
| `decide` | 392 |
| `congruence` | 1 |

- The theorems are closed computations: a function applied to literal arguments equals a literal.
- Example: `RatchetGen87Controls` proves `admitRatchetGen87Slice(87,19,400,0,40,40) = SliceAdmitted` by `rfl`.
- They establish that specific instances evaluate as stated, plus a strong discipline of positive and negative controls and typed failures, which matters for port correctness.
- There are **no universally quantified properties** of the model, such as boundedness for all inputs or a correctness invariant.
- The BLAKE3 work in docs/CONTINUATION.md is a careful multi-round kernel-replay effort. The parts accepted so far are 18/35 vectors and 255/272 controls.

**The "engine" (VERIFIED in the HEAD commit diff):**
- `.github/workflows/engine.yml` (cron `17,47 * * * *`) commits `r4-engine` ticks. Each tick:
  - adds a `RatchetGen<N>` module (an `rfl` guard), which is then inserted as a `debug_assert!` into one existing Rust function;
  - appends a `frontier.toml` claim with a templated prompt and target_reply marked `status="proved"` (proved by `rfl`);
  - rebuilds `bootstrap_v8.uorlut` (40.4 MB) and `public/lexlean_r4_bg.wasm`.
- "Proved" therefore means a constant evaluates. The "self-improvement" adds canned Q&A text to a lookup table.
- The last tick was 2 Dec 2026 (gen-87, tick 375). There have been no commits in 10 days.

**Model (CLAIMED in GAP_ANALYSIS.md, consistent with the code layout):**
- The native `uor-r4.lut-stack/8` follows uor-r4's `uor-r4-serve/src/lut.rs`.
- It runs a 6-layer SpiralCore/FBS integer recurrence with an L1-nearest readout over 4096×256 Q12.
- Generation is driven mostly by `/7` turn memory (exact opening → reply transitions, 220,307 rows) and the `/8` point-key.
- That is **retrieval of training replies**.
- The page's default chat model is `uor-r4.qwen3-0.6b-holo` (public/app.js:344), with a 1.7B option. These are Qwen3 transformers "holo"-packed (lib.rs:44, `UORR4V13`).
- Code and page version labels are `v0.13.0` (app.js:346); Cargo.toml is 0.14.0.

**Links to R4:** shared vocabulary and formats only (UORLUT, Hopf, PointKey). No shared code. It is a sibling port of **uor-r4**, not of Casey-allard/R4.

**Doc oddities:**
- `docs/reports/scaling-500b-self-improvement.md` is a generic 500B dense-transformer and MoE feasibility report (MMLU, HumanEval and similar targets), labelled "Authoritative Reference Architecture".
- It is not about the R4 geometry and should not be cited as R4 evidence.

## 8. Published pages

| URL | Loaded via | Shows | Matches |
|---|---|---|---|
| https://uor-r4.ai.studio/ | Firecrawl render (direct fetch blocked by this sandbox's proxy) | "UOR-R4 Studio — 4D Geometric Integer LLM Workspace". HUD "4D Hopf · S³ → S² × S¹ · Cl(0,6)"; "What shall we build?"; default engine **4D Hopf Local**; button "Load or Upload .uor-r4 Model"; Agent/Ask modes | **Casey-allard/R4** (metadata.json description is identical). The exact deployed commit cannot be determined; the prompt "Run uname -a…" fits both v15 and HEAD |
| https://uor-foundation.github.io/uor-r4/studio/ | Firecrawl raw HTML | "Own Your Ideas" / **"Prism Foundry"** app builder ("Describe your idea. Prism will turn it into a working app"; New app / Apps / Library / Theater). Model chip "UOR-R4 **Qwen3-0.6B WASM**"; prompt "Ask UOR-R4 anything or run /linux /mvm". Links to the mdBook docs at /uor-r4/ (geometry: E8/H4/600-cell, Hopf, golden integers, primes/zeta, SpiralCore, VSA) | **UOR-Foundation/uor-r4** (mapped by the other agent) |
| https://casey-allard.github.io/lexlean-r4/ | WebFetch | "LexLean-R4 Universal Reference Engine" / Studio Chat: explorer, editor (Cmd+K inline edit), "lexlean-sh" RV64IMAC terminal, git/PR panel, GitHub token vault, preview sandbox, Neural HUD (manifold, logit and attention views). Models: Qwen3 0.6B (410 MB auto-download), Qwen3 1.7B (1.1 GB), "UOR-R4 Native Q31 D85" (offline). Labels `uor-r4.lut-stack/8`, `uor.gllm.trace/1`, `wasm-simd128` | **Casey-allard/lexlean-r4** `public/` |

- From static content, none of the three can be shown to run the R4 native-trained UORL weights.
- Two of them default to Qwen3 transformers. The third defaults to the template engine.

## 9. References cited

- **R4 code and docs:** essentially none.
  - The repo's only markdown is `uor-r4-native/README.md`, with no citations.
  - The code links Casey's HF repos `caseyallard/gemma-4-E4B-it-uor-r4-kl` and `caseyallard/Qwen2.5-1.5B-Instruct-uor-r4`, plus `facebookresearch/llama`.
  - BitNet is named 13 times.
  - The v6 "delta rule" cites nothing. Natural citations: DeltaNet (Schlag et al. 2021; Yang et al. 2024), Gated DeltaNet (Yang et al. 2024), GLA (Yang et al. 2023), BitNet b1.58 (Ma et al. 2024).
- **lexlean-r4 docs:**
  - UOR-Foundation repos: uor-r4, PrismPM, LexLean, template, foundry, UORust, calculator-example.
  - afflom repos: rule30, verdant-engine, verdant-resonance, stitch, prism-devrel, vTensor, UORust, me, hologram-live; also Hologram-Technologies/hologram-live.
  - `auser/lean4-prod` (31 mentions).
  - BLAKE3 and its specs.
  - doi 10.1103/RevModPhys.55.601 (Wolfram 1983, statistical mechanics of cellular automata, for Rule 30).
  - A doi 10.1016/1385-7258(72…) (Indagationes Mathematicae, 1972; exact paper not resolved).
  - arXiv 2210.03629 (ReAct, Yao et al.), for the agent loop.

## 10. Gaps and risks

1. **The product's own model is not in the product.** No path runs trained UORL in chat, in `/api/v1` or at speed in the browser. The fix is to give cpu-serve wasm-bindgen exports (`load`, `step`, `generate`), or to replace BigInt with Int32/`Math.imul`. Then wire that engine as a harness target.
2. **The geometry is still untested as a source of signal.** With `w_rotor` frozen, nothing yet shows that S³/Hopf/H4 contributes beyond a hash. The cheapest decisive experiment is to train v6 twice, once with the rotor replaced by a fixed hash, and compare validation BPB.
3. **The v6 memory is short-range and low-capacity:** about 88 tokens of half-life, and 8 diagonal slots per head. The "frontier reasoning" target needs a long-context mechanism measured with the store off.
4. **The serving contract does not match training:** greedy tokenizer, no template, and the mask/speaker convention. Any chat quality judged now is confounded.
5. **The local-API feature needs a new design** (§5), including auth. The deleted bridge is the cautionary example.
6. **There are three divergent studios** (R4 Cursor-style, uor-r4 Prism Foundry, lexlean-r4 LexLean Studio) with different defaults and duplicated VM and agent work. MVM wasm is vendored as a binary into R4 with no source or provenance.
7. **Claim hygiene.** These read as stronger than they are:
   - lexlean-r4's "proved" (`rfl` on constants);
   - "real Linux … outbound internet" (CORS-limited);
   - "WebRTC" (not present);
   - "no matmul" (ternary matvecs);
   - the 500B report.

   For external reviewers (DARPA, collaborators) these are reputational risks.
8. **The exposed server surface is small but real:** 0.0.0.0, CORS `*` on `/api/v1`, and an open search proxy. Bind to localhost by default for local runs.

## 11. Open questions for Casey

1. **Which studio is canonical for the deliverable:** R4 (AI Studio app), uor-r4/studio (Prism Foundry) or lexlean-r4? Should the other two be frozen?
2. **Where is the source for `uor_r4_mvm_bg.wasm`** (mvm-worker.mjs says `crates/uor-r4-mvm`), and which commit was it built from?
3. **Local API:** is a localhost relay or a browser extension acceptable? Must external harnesses reach the tab from another machine, or only from the same host?
4. **Gate 2C.2 results:** is there a v6 checkpoint with validation BPB? Will you commit its training log and eval record next to the claim?
5. **Is training `w_rotor`, or the hash-rotor ablation, on the plan before scaling?**
6. **What exact role-header format does the DeepSeek-V4-Flash distillation corpus use** (the `--peek-corpus` output), so serving can match it?
7. **Is the lexlean-r4 engine intentionally paused** (no ticks since 2 Dec)? Should its "proved" claims be relabelled as "instance-checked"?
