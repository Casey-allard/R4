# R4 programme plan: the web studio first, the model on its own gates

Prepared 12 Dec 2026 from a read-only pass over every repo, page and file in Casey's 12 Dec brief. Nothing was changed anywhere. Detailed evidence, with file:line citations, is in the six notes beside this file (`01`–`06`, indexed in `00-index.md`). "Verified" below means read in code or logs by this pass; "claimed" means stated in docs, READMEs or pages and not reproduced.

## 1. The shape of the plan

Two tracks run in parallel and meet at defined gates.

- **Studio track (the near-term deliverable).** Ship one canonical in-browser studio whose model layer is pluggable from day one: R4-native weights, the existing quantized lane, any remote API, and any local endpoint. The studio's value does not wait on the model's research outcome, and the model gets a real distribution surface the moment it passes its gates.
- **Model track (the multi-year bet).** Keep training the R4 native line, but put every claim on a pre-registered gate with a matched baseline: chat competence, a same-size transformer head-to-head, ablations that show the S³/Hopf geometry is doing work, a scaling curve, and browser tok/s on named weak hardware.

The bridge between them is a single artifact format, a single browser runtime for that format, and a single eval harness that both tracks report into.

## 2. Ecosystem map

| Item | Role | Status (12 Dec) | Connection to studio / model |
|---|---|---|---|
| Casey-allard/R4 (HEAD a6b44d5) | Studio app (React/Vite, Node server) + `uor-r4-native` Rust/CUDA model, gate tarballs designed in AI Studio, trained on wick | Active daily. v17 (UORL v6) in repo; v18.1 (UORL v7) trained on wick today; v19 (UORL v8, Gate 2E) launching | Candidate canonical studio and the live model line |
| UOR-Foundation/uor-r4 (55cbc3b2) | The agent-run research lab: 4,123 commits since 9 Jun, 37-crate workspace, milestones M1–M8, Foundry-based studio | Pre-alpha by its own README; M1 done; M2/M3 in progress | Second studio (Prism Foundry) and several separate model lines; owns `loopback.rs` OpenAI server, object store, D-rules |
| Casey-allard/lexlean-r4 | LexLean (.lex.tex → Lean 4 → Rust/wasm) port of uor-r4 pieces; LexLean Studio page; source of the RV64 MVM wasm and the UORR4V13 Qwen lane | 0 sorry / 0 axiom, but ~15.4k proofs are `rfl`/`decide` on concrete instances; engine idle since 2 Dec | Supplies two binaries the studios ship without their source |
| uor-r4.ai.studio | R4 app ("4D Hopf Local", load .uor-r4) | Live; deployed commit unknown | R4 studio front door |
| uor-foundation.github.io/uor-r4/studio | uor-r4 "Prism Foundry" app builder, default model Qwen3-0.6B WASM | Live | Second front door |
| casey-allard.github.io/lexlean-r4 | LexLean Studio, Qwen3 0.6B/1.7B or "Native Q31 D85" | Live | Third front door |
| uor-framework / uor-addr / prismpm / lexlean | UOR identity, addressing, package manager, literate Lean | Used only by uor-r4 (uor-foundation 0.5.2, uor-addr 0.2.0 pinned); R4 uses none | uor-addr 0.4.0 now addresses safetensors/GGUF/ONNX with BLAKE3 and ships wasm/npm: the natural weight-identity layer |
| uor-matmul | Exact GEMM library with a no-multiply codebook path, wasm SIMD128 kernel, (max,+) selection | v0.1.0, real benchmarks; not used (outside workspace, D25 bans GEMM) | Its table path and tropical selection may be the lawful kernels R4 needs; needs a ruling |
| UORust, prism-devrel | Architecture model / devrel tooling | Not used | Cheap docs and drift checks later |
| afflom/stitch | Signed WebRTC signaling and peer networking; also the origin of R4's vendored v86 assets | Real; ported in uor-r4 (`stitch-network.mjs`); R4's "Stitch P2P" is only BroadcastChannel | Peer-to-peer serving between browsers/devices; not a localhost endpoint |
| tinylabscom/mvm | Native microVM manager (Firecracker/HVF) | Real, native only | Not what the studio runs; SpiralCore drives it natively |
| afflom/VerdantUI | In-browser AI workbench: TS GGUF runtime, WASM SIMD, OPFS weight/KV pagers, COOP/COEP host | Real; owner decision 5 Dec: borrow pieces, not the shell | Best source for OPFS paging and cross-origin isolation |
| afflom/verdant-studio, verdant-engine, containers | Lifecycle/requirements bot; 3D engine template; native MCP workspace server | Peripheral; containers has no licence | Low priority |
| afflom/vTensor, vRAM | GGML backend plugin with parity tests; lossless page dedupe/compression | Float matmul (quarantined); vRAM gains nothing on random data | Not a path to "no memory"; vRAM ideas suit an OPFS pager |
| open-telemetry/opentelemetry-operator | Kubernetes operator | R4 only formats OTel-shaped JSON | Irrelevant unless a hosted tier is planned |
| R4-Laboratories/SpiralCore | ~218k-line Rust exact-reconstruction object transfer (QUIC, TUN, MVM vsock); E8/H4 routing not enabled | Careful reports, WAN/concurrency open, no wasm target | `uor-r4-object-store` crate is a clean candidate for the browser weight cache |
| SpiralCore sites (v69, v8.0 Edge OS, cpu, coupler-osi) | Matthew Wood's E8/Cl(0,6) geometric instrument and edge-OS demos | Math correct; already inside R4 as the FBS projection | Conceptual source for FBS |
| Uploaded v4 Coupler material (Lean + 4 HTML + PDF) | "5 demarcs, 17 faults, fail-closed" edge contract | Lean: 4 theorems, finite checks, true by construction; hardware not built; C11 source not supplied | Not on the studio path |
| Spectral-property PDF | Phys.org item on Aponte et al., *Mathematics* 2026, DOI 10.3390/math14040593 | Trivial in finite dimensions | No bearing on R4 today |
| Casey-allard/shannon | Lean work on the Shannon capacity of C7 (claimed 3.258840066 lower bound) | Not networking; Pages build likely fails on size and Liquid `{{` | Separate project |
| holohub.io | Hologram Technologies' hash-addressed "drop-in HF Hub" built on UOR research | Live | Candidate distribution point for R4 weights |
| Hologram-Technologies/Hologram | Added an R4 kernel trial on 11 Dec: Lean-proved scalar int4/int8 dot reference, SIMD128 differential tests, transformers.js-compatible pipeline | Fresh | Differential kernel testing; but its "R4 runtime" is the HoloV13 Qwen lane |
| UOR-Foundation/foundry | uor-r4's studio base, pinned at ea917b8; upstream 25 commits ahead (FA-96/97 external MCP agents) | Active | Re-sync if uor-r4's studio is chosen |
| UOR-Foundation/mnist, f1, afflom/rule30 | Certified integer CNN (10,000/10,000 match, 132× slower); RH programme; Rule 30 Lean | Honest, careful | mnist is the template for certifying one integer serving path; rule30's claim-file shape is worth copying |
| UOR-ASD-STE100, qortara-logic-plugin, sigmatics | Prose checker app; hosted governance MCP; lossy 96-class byte map | Weak or stale | Skip (sigmatics cannot be a tokenizer) |
| prime-router, AI-Research, Prime-Analysis | History | Key end-to-end result: Hopf routing = permuted routing in a 2-layer LM (164.54 vs 164.41 PPL) | Lesson: geometry must beat a matched random partition where downstream weights cannot adapt around it |

## 3. Where things stand

### 3.1 The model

**Verified (code and logs):**
- R4 v18.1 (Gate 2D.1, UORL v7), trained on wick today: 16,000 steps on a 749M-token cleaned direct-answer corpus, 35.91 MB file. Held-out val NLL 2.781, est. 2.160 bits/byte, top-1 42.35% (bigram 3.117 BPB, 21.01%). Block-7 Hopf delta-rule memory stayed unsaturated (max |hmem| 5,429–6,446, sat 0.00%). GPU == CPU == disk reload bit-exact. Rung 1 synthetic recall 100% at L = 64–4,096.
- It does not answer prompts yet. Rung 3 QA replies are repeated boilerplate; greedy decoding collapses to `[` and spaces.
- Native CPU serving of that file on wick: 10,440–10,713 tok/s on one thread, 147k–174k on 32 threads, bit-exact.
- In R4 HEAD, `w_rotor` (the S³/Hopf/SH routing rotor) is randomly initialised and has no gradient buffer, so the geometric routing is a frozen random function of the input. The v6 memory is gated linear attention with a diagonal key basis, 8 slots per head, slowest decay 254/256 (half-life about 88 tokens, not the ~128 in `run_gate2c.sh`).
- uor-r4's lines (M1 tables, FBS trunk, Butterfly V4, ternary core, D97 MatMul-free LM, Hopf-MoE port) have never been joined; the README says no model holds a useful conversation. The one matched comparison there puts geometry 0.292 bits behind a same-size transformer. The measured blocker is training the read (WQ/WK gradients at zero; blind recall collapses).
- The Rust port of `train_uor_r4_gpu.py` found six defects in the script, including B1 (trained on prompts only, 0 assistant turns) and B3 (~40 dB train/serve activation gap). These apply to that Python script, not to the R4 gate trainer.

**Claimed, not reproduced here:** ~16k tok/s single thread on an M1; distillation from DeepSeek V4 Flash with Qwen/Gemma as second teacher; "frontier-level" trajectory.

### 3.2 The studio

**Verified:** R4's studio has a solid agent harness (16 tools, MCP, skills, rules, checkpoints and diffs, GitHub OAuth, File System Access folders), a client-side WASI + QuickJS shell over IndexedDB (the server PTY/exec routes are gone), and a VM router (v86 x86 Linux by default, MVM RV64IMAC optional). Default chat and `/api/v1` run a CPU template engine, not a trained model. Trained weights are reachable only from the Models panel, through a BigInt loader. The browser path measured 54 tok/s in the earlier review.

**Missing against bolt.new / Lovable / StackBlitz / AI Studio (general knowledge, not measured):** a package-manager-capable runtime with a dev-server preview (WebContainers-class), a Monaco/LSP editor, deploy, provider profiles with API keys, and a competent default model.

**Other facts that bear on shipping:**
- Three different studios are live, and none visibly runs R4-native weights.
- The uor-r4 studio's chat model is UORR4V13, an integer-quantized Qwen3 with a LoRA, under a Studio-only exemption (D90/D91). Hologram's code calls it "R4's runtime".
- The MVM wasm ships as a prebuilt binary whose source is not in either studio repo.
- R4 ships stitch's v86 and Linux image without the GPL/LGPL notices and source that stitch's provenance doc requires.
- R4's server listens on 0.0.0.0 with CORS `*` on `/api/v1` and an open search proxy.
- No COOP/COEP headers, so wasm threads are off.

### 3.3 "The tab serves an API"

Not implemented anywhere. R4's `/api/v1/chat/completions` is served by Node through the template engine, and the tab bridge was removed. uor-r4 has a native OpenAI-compatible loopback server (`uor-r4-integer/src/loopback.rs`, 127.0.0.1, launch token) and a Tauri sidecar. A page cannot listen on a port; a service worker only answers its own page. The workable designs are (a) a small localhost companion that the tab dials into over WebSocket and that forwards HTTP requests to it, (b) Chromium Direct Sockets inside an Isolated Web App, and (c) stitch/WebRTC for tab-to-peer serving. Chrome 142+ shows a Local Network Access prompt when a public site contacts localhost.

### 3.4 The 10,000 tok/s target, as a constraint

Native single-thread 10k tok/s is already met by a 36 MB model on wick. The hard part is size. At 10k tok/s, a laptop with 50–100 GB/s of memory bandwidth can read at most 5–10 MB per token, and an SSD at 2–3 GB/s at most 200–300 KB per token. A 1 GB model at 1.58 bits holds about 5B parameters. So "1 GB, near-zero resident memory, 10k tok/s" requires that well under 1% of the weights be touched per token, with the touched set cache-resident or streamed. That is exactly the "better routing" thesis, and it should be a measured design budget (bytes touched per token) from now on, not an aspiration.

## 4. Studio track: phases to the deliverable

Each phase lists what it needs, what it depends on, the main risk, and how it is measured. Durations are effort estimates for one focused owner plus agents, not commitments.

### S0. Consolidate (about 1–2 weeks)
- **Do:** choose the canonical studio repo and URL; retire or redirect the other two. Show the deployed commit hash in the page footer. Put the MVM and UORR4V13 sources (or pinned source references) in the repo. Add the v86/Linux GPL notices and source offer. Bind the server to 127.0.0.1 by default, scope CORS, and close the open search proxy. Start a claim register (rule30's `frontier.toml` shape) and a negative-results ledger; label `rfl`-only results "instance-checked", and label the Qwen lane as a quantized transformer.
- **Needs:** Casey's decisions Q1 and Q2 (section 8).
- **Depends on:** nothing.
- **Risk:** splitting effort across three studios continues by default.
- **Measure:** one URL; every page shows its commit; licence check passes; no listener on 0.0.0.0 in a port scan.

### S1. R4-native in the tab (about 2–4 weeks)
- **Do:** compile `uor-r4-cpu-serve` (the bit-exact native server) to `wasm32` with SIMD128 and run it in a Web Worker; replace the BigInt loader with a typed-array (Int32) loader; cache weights in OPFS addressed by uor-addr (BLAKE3), reusing SpiralCore's `uor-r4-object-store`; add COOP/COEP (or coi-serviceworker) so threads work; match the serving tokenizer and chat template to the training corpus.
- **Depends on:** S0; a stable artifact format (UORL v7/v8).
- **Risk:** wasm SIMD128 is 128-bit, so wide native kernels lose throughput; Safari threading quirks.
- **Measure:** browser output equals the native parity checksum on fixed prompts (bit-exact); tok/s at 1 thread and N threads in Chrome, Safari and Firefox on three named machines: an M1 MacBook Air, a low-end x86 laptop (to be chosen, e.g. an Intel N100 or Celeron Chromebook) and wick's CPU. Target for v1: within 2× of native single-thread on the same machine.

### S2. Provider layer (about 1–2 weeks, can overlap S1)
- **Do:** model picker with provider profiles (OpenAI, Anthropic, Gemini, OpenRouter, Ollama/LM Studio, any OpenAI-compatible URL), keys kept in the browser only and encrypted at rest; streaming; tool-call translation; per-lane labels (R4-native, quantized transformer, remote).
- **Risk:** CORS on third-party APIs (needs a user-run proxy or the S3 companion for some providers).
- **Measure:** a conformance suite of chat, streaming and tool-call cases passes for each provider.

### S3. "Your tab is the endpoint" (about 2–3 weeks)
- **Do:** extend uor-r4's `loopback.rs` into a signed companion (one small binary per OS) exposing `/v1/chat/completions`, `/v1/responses` and `/v1/models` on 127.0.0.1 with a per-install token and origin pinning; the tab connects over WebSocket and serves as the backend. Offer an Isolated Web App build with Direct Sockets for Chromium users who refuse a binary. Later, stitch/WebRTC for serving between devices.
- **Depends on:** S1 (a real model in the tab) and S2 (the router).
- **Risk:** security (any local process can call the endpoint; the token and origin rules must hold); the Chrome LNA prompt; code signing on macOS and Windows.
- **Measure:** curl, the OpenAI SDK, Cursor, Continue, aider and opencode all complete chat, streaming and tool-call tests against the tab; added latency per request under 5 ms on localhost; an external security review of the auth design.

### S4. Studio parity (about 4–8 weeks)
- **Do:** a WebContainers-class runtime so `npm install` and a dev server work (options: the StackBlitz WebContainers API under its commercial licence, or Node-on-v86 with a 9p workspace, which is slower but owned); a Monaco editor with TypeScript LSP; live preview; one-click deploy (GitHub Pages, Netlify, Vercel via OAuth); re-sync Foundry upstream if uor-r4's studio is chosen (FA-96/97).
- **Risk:** this is where the incumbents are strongest; the studio's agent quality comes mostly from the model, so parity needs frontier remote models until R4 passes G5.
- **Measure:** a fixed suite of about 20 app-building tasks (build, edit, debug, deploy), run with the same base model in R4 Studio, bolt.new, Lovable and Google AI Studio. Report success rate (blind-graded), wall time and cost per task. Parity means within 10% of the best incumbent on success rate with the same model.

### S5. Beta (about 2 weeks)
- **Do:** install path, signed releases, docs, opt-in telemetry, privacy statement, an issue intake.
- **Measure:** a clean-machine install by someone outside the project, on each OS, from the docs alone.

## 5. Model track: gates

The gates are ordered; each one has a pre-registered pass bar and a kill-or-change rule. All are run through one eval harness (section 6).

- **G1. Chat at the current tier (v19 / Gate 2E, 6M).** Pass: a sealed panel of everyday prompts (for example 50 prompts, blind-graded) where at least a stated share of replies is on-topic and correct, against the same panel for a same-size transformer. The Rung 3 output from v18.1 says the read and decode path is the place to look first (tokenizer, template, the 8-slot memory's short reach).
- **G2. Matched head-to-head.** Same parameter count, tokens, corpus and tokenizer: R4 vs a small transformer, a Mamba/RWKV-class recurrent model and a ternary BitNet-style transformer, all trained on wick. Report held-out bits/byte and the G1 panel. Rule: if R4 is more than an agreed margin behind after a fair LR sweep, change the architecture before scaling. uor-r4's 0.292-bit gap is the prior to beat.
- **G3. Does the geometry carry weight?** Ablate the S³/Hopf rotor: trained vs frozen random vs hashed vs identity, at equal parameters. Train `w_rotor` (it has no gradient today). Pass: the trained geometric route beats a matched random partition by more than seed noise, in a setup where downstream weights cannot adapt around it (the AI-Research lesson).
- **G4. Memory reach.** MQAR and needle-in-a-haystack at 1k to 16k tokens. The current half-life of about 88 tokens predicts failure past a few hundred; pass requires recall well beyond that.
- **G5. Scaling curve.** 6M → 25M → 100M → 400M at fixed tokens-per-parameter; fit loss against compute for R4 and the transformer. This is the test of "frontier in under 1 GB": the slope matters more than any single point.
- **G6. Bytes-per-token budget.** Measure bytes of weights touched per token at each tier and project to 1 GB. Pass: a design that stays within the bandwidth budget in section 3.4 on the reference laptop.
- **G7. Reasoning and code.** GSM8K-class and HumanEval-class subsets, after distillation from the teachers, against the G2 baselines at equal size.

## 6. Measurement protocol

- One harness, versioned, with sealed held-out sets that agents cannot read; seeds and LR sweeps reported; every number tied to an artifact hash.
- Hardware matrix named in every report: wick (RTX 4090 and its CPU), an M1 MacBook Air, and one low-end x86 laptop; browsers Chrome, Safari and Firefox at named versions.
- tok/s always states model size, context length, threads, native or browser, and prompt vs decode.
- Claims enter the claim register as proved, instance-checked, measured, or open.

## 7. Top risks

1. **The model does not chat yet and has never faced a matched baseline in the R4 line.** v18.1 sits at 2.16 BPB and fails Rung 3; uor-r4's only matched comparison has geometry behind a same-size transformer, and the history repos show geometric routing tying a random partition. Mitigation: the studio does not depend on the model (pluggable lanes), and G2/G3 run before any further scale-up.
2. **Fragmentation.** Two model programmes with at least six artifact formats, three live studios, three things called SpiralCore, two things called MVM, and binaries shipped without source. Effort and credibility both leak. Mitigation: S0.
3. **Credibility of claims.** A transformer lane inside a "no transformer, no matmul" product, `rfl` instance checks reported as proofs, an unsupported Zenodo headline (19243034), and shannon's README tone. Outside reviewers will read these first. Mitigation: the claim register, honest lane labels, and an erratum where needed.

Also material: the physics of section 3.4 (bytes per token), the browser-local API needing a companion process, GPL compliance for v86, and process load (gate tarballs designed in AI Studio and run by hand through the wick session).

## 8. Open questions only Casey can answer, ranked

1. **Which studio ships, and which model line is canonical?** R4 (uor-r4.ai.studio, AI Studio-designed gates on wick) or uor-r4 (Foundry studio, agent lab)? Everything in S0 hinges on this.
2. **May studio v1 ship with remote models and the labelled quantized lane as defaults** while R4-native is an opt-in lane until it passes G1? Or must the default chat be R4-native?
3. **Is a small signed companion binary acceptable for the local API,** or must it be browser-only (which means Chromium Isolated Web Apps only)?
4. **What exactly is the 10k tok/s target:** model size, context length, prompt or decode, native or browser, and on which named laptop?
5. **Will you accept a matched transformer as the yardstick for G1/G2, with a pre-agreed margin that triggers an architecture change?**
6. **Studio runtime:** is the StackBlitz WebContainers commercial licence acceptable, or should the runtime be owned (Node on v86/MVM)?
7. **Artifact identity and distribution:** BLAKE3 via uor-addr 0.4 as the canonical hash, and HoloHub as the weight host? Has the Hologram team agreed to its R4 kernel trial and drop-in?
8. **Where is the MVM (`crates/uor-r4-mvm`) source of record, and who owns GPL compliance for the vendored v86 and Linux image?**
9. **Does D25's no-GEMM rule ban uor-matmul's no-multiply table path and (max,+) selection?** They may be the lawful kernels you need.
10. **Errata:** re-run INC-0171 correctly or retire it, and issue an erratum for Zenodo 19243034 and the prime-router collision theorem?

## 9. Suggested next three moves

1. Answer Q1–Q3; then S0 can start the same day.
2. Add the G2 baseline transformer to the next wick run, on the v19 corpus and tokenizer, so v19's result has a yardstick.
3. Start S1 (cpu-serve to wasm SIMD128 with a bit-exact browser parity test), since it is the shared bridge for both tracks.
