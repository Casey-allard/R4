# 01 — UOR-R4 (`UOR-Foundation/uor-r4`) repository map

Mapped 12 Dec 2026 from a `--depth 200` clone at `55cbc3b2` (main, 12 Dec 2026 17:03Z, PR #4642) plus a commits-only clone for full history (4,123 commits, 9 Jun to 12 Dec 2026). Read only: nothing built, run, pushed or posted. Issue and PR lists were scraped from the public GitHub pages on 12 Dec 2026.

Labels used here: **VERIFIED IN CODE** (I read the source at the cited file:line), **DOC-CLAIM** (stated in the repo's docs; I did not trace it into code or re-run it), **INFERENCE** (my reading). The repo itself labels every result *proof / measurement / hypothesis* and is unusually candid; most of the hard numbers below are the repo's own measurements, quoted, not reproduced.

---

## 1. Summary

- **What it is.** A very large Rust research monorepo (about 1.8 M lines of Rust across 37 workspace crates, 45,157 files, 1.7 GB checked out; 27,190 files / 1.2 GB under `docs/`, mostly per-task lab records in `docs/loop/` and `docs/labs/`). It is run as a multi-lab "loop": Claude, Codex (incl. an "NCQ" line), Antigravity (Google), DeepSeek and Kimi work under a charter (`CHARTER.md`), one plan (`PLAN.md`), rendered state (`STATE.md`, `HANDOFF.md`), a decision log (`docs/integration/DECISIONS.md`, D1–D97) and a Rust harness (`crates/uor-r4-harness`).
- **Honest status (repo's own words).** Pre-alpha. **1 of 8 milestones complete** (M1, 30 Oct 2026). "No model holds a useful conversation, and no product ships" (`README.md`). The 6 Dec owner goal lock: "a frontier geometric languagemodel that can run locally on a laptop … we need a working model first / then we make it frontier" (`PLAN.md`, `docs/BRIEF.md`).
- **The ladder (6 Dec).** Rung 1 synthetic mechanism tests (copy, induction, MQAR, paraphrased-key recall at 64/512/4,096) → 2 beat count tables on text → 3 coherent answers → 4 recall told facts → 5 scale. Rung 1 is **not passed by its bar**; a coordinator ruling opened rung 2 anyway on a stage-2 integer-dot-read result (`docs/program/OPERATING-MODEL.md` §3). Rung 3: 0 of 8 everyday prompts answered.
- **Several disjoint model lines exist, none joined:** (a) the M1 discrete 19-table model (the only qualified model; next-token ranking, not chat); (b) the float-trained FBS trunk (historical, replies negative); (c) Butterfly V4 / `UORBFY04` pure-integer butterfly trunk with integer sparsemax attention (runs in the Studio, 0/256 told-fact recall); (d) the "backend line" 44.2 M dense ternary core (5.4984 bits, not usable); (e) since D97 (7 Dec), a float-STE-trained **MatMul-free LM** (arXiv 2406.02528) served by an integer XOR/popcount server (TinyStories coherent, chat 0/8); (f) since 8 Dec, a Rust/CUDA port of Casey's own `train_uor_r4_gpu.py` **Hopf-routed ternary MoE** (`exp-hopf-moe-380m`, 403 M params), training-only parity work; (g) an open PR converting **Qwen3.6-35B-A3B** to a ternary integer artifact (#4633).
- **The Studio's chat model is not R4 geometry.** The live web Studio (`/studio/`, Foundry shell) chats via **`UORR4V13` — pure-integer quantized Qwen3-0.6B (default) / Qwen3-1.7B with a Foundry-tools LoRA**, loaded as a prebuilt WASM from `Casey-allard/lexlean-r4`, under a temporary Studio-only charter exemption (D90/D91). The repo's own gap analysis calls it "still a transformer … to be replaced by native M4+" (`docs/program/ARCHITECTURE-GAP-ANALYSIS.md` §2).
- **"Browser serves a local API other harnesses can consume" is not implemented.** What exists is a *native* `uor-chat` OpenAI-compatible loopback server on 127.0.0.1 that the Studio (and other clients) can call (VERIFIED, `crates/uor-r4-integer/src/loopback.rs:31,51,441-489`). The Studio service worker explicitly does not answer `/v1/` (`web/studio/foundry/studio/shell/sw.template.js`, the `separate` regex). A page cannot accept inbound TCP; INFERENCE: this feature needs a native helper, browser extension, or a WebRTC/Stitch peer transport.
- **Speed vs the 10k tok/s claim.** The only ≥10k tok/s number is M1 discrete decode on an Apple M1 (10,876 / 10,566 tok/s, native, ctx ≤ 243, a 19-table lookup model with no told-fact binding). Every model that does more is 1–2 orders slower: Butterfly V4 CPU 652→1,044→1,498 tok/s on a Ryzen desktop core; with attention ~900–1,100 tok/s; the D97 ternary server ~1,014–1,094 tok/s with `target-cpu=native` (309–313 default build); no measured browser tok/s for any attention-bearing model.
- **Biggest unmeasured risk (repo's own words):** "Nothing in the repo yet shows a geometric model of any size that matches a transformer on language modelling" (gap analysis §0). The one matched comparison: geometric stack **0.292 bits behind** a same-core-size transformer (4.7028 vs 4.4106). The registered capability floor — beat the D87 order-10 count model (≤ 1.1345 bits/byte overall) — **has never been run on any geometric model**; a V4 probe (claude-500) put V4 at 1.66× the count reference.

---

## 2. Repo layout

| Path | Files / size | What it holds |
|---|---|---|
| `crates/` | 2,301 / 104 MB | 37 crates (table below) |
| `docs/` | 27,190 / 1.2 GB | `loop/` 23,880 files (per-task ORDER/REPORT/evidence), `labs/` 2,394, `harness/`, `roadmap/items/` (156 items: 114 done, 11 held, 31 ready), curated book (`start/`, `model/`, `mechanisms/` 43 pages, `geometry/`, `research/`, `program/`, `products/`, `transformerless/`, `reference/adr/`) |
| `archive/` | 11,079 / 383 MB | every superseded record byte-identical, indexed by `archive/CATALOG.md` / `catalog.jsonl`; includes GitHub issue/PR JSON exports to 15 Oct (`archive/history/github-archive-2026-10-15/`) |
| `web/studio/` | ~2,600 / 31 MB | Foundry browser Studio (imported from `UOR-Foundation/foundry` @ `ea917b8d`), workers, verifiers, SpiralCore relay |
| `src-tauri/` | 27 | paused Tauri desktop shell (sidecar `uor-chat`) |
| `formal/`, `formal-mathlib/` | 11 / 10 | Lean 4.28 package added 6 Dec (Hamming identity, radius recall; mathlib: bit law, paraphrase information) |
| `projects/` | 624 | side projects incl. `riemann-lean` (Lean + arXiv math feeds), `uor-cuda-inverted-file` |
| `third_party/` | 576 | vendored candle 0.9.2 (patched so CUDA matmul errors), cudarc, float8, uor-addr 0.2.0, arrayref, `helm-d-reference` |
| `conformance/`, `tests/`, `rules/`, `xtask/`, `tools/lab-runner`, `scripts/` | | BDD conformance (`repo-conformance`), rule ratchets, pod tooling |

**Languages:** Rust (1,782 `.rs` files in docs alone plus crates), CUDA (`.cu`, 142 in docs + crates e.g. `uor-r4-discrete/src/discrete.cu`, `uor-r4-hopf-train/src/*.cu`), JS/MJS (Studio), Lean, Python (156, mostly lab scripts), shell/jq for harness.

**Crates (lines of Rust, description from Cargo.toml):**

| Crate | LoC | Role |
|---|---:|---|
| uor-r4-core | 438k | "geometric routing mathematics and integrated transformerless local inference" — historical phases A–C (R4G1, native_geometric, hopf_metric, prime_route_attention, Cayley–Dickson per Furey) |
| uor-r4-training | 405k | offline Rust autodiff + reference eval; geometric_stack (float) |
| uor-r4-integer | 171k | D11 integer serving: `uor-chat` CLI, OpenAI loopback, WASM exports, discrete_d11, stack engine, Butterfly V4 serving |
| uor-r4-discrete | 122k | M1 discrete learner + CUDA (`discrete.cu`), shared geometric vector writer |
| uor-r4-cpu-train | 102k | isolated CPU development trainers (D84) |
| uor-r4-wasm-router | 95k | historical WASM router + an HTTP server with `/v1/chat/completions` (`src/server.rs`) |
| uor-r4-harness | 94k | the multi-lab loop harness |
| uor-r4-float-train | 87k | D37 float training of the geometric stack (FBS) |
| uor-r4-graph-* (format/compiler/runtime/certify/cli), uor-r4-api, uor-r4-proof-model | ~140k | R4G1 graph artifact line (Phase A) |
| uor-r4-native-vector | 33k | Q31 native state (D85) and **Butterfly V4 / UORBFY04** (`butterfly_rotor_v4.rs`, 10,996 lines), `butterfly_kvread.rs`, `butterfly_attn.rs` |
| uor-r4-mvm | 25k | LexLean-derived RV64IMAC Linux-userland emulator for the Studio |
| uor-r4-object-store | 19k | bounded exact ternary byte-object store (D19 durable memory) |
| uor-r4-tokenizer | 5k | byte-level BPE, stable identity |
| uor-r4-simd | 1k | AVX2/NEON/portable 4-bit table GEMV kernels (D10) |
| uor-r4-hopf-train | 4k | **excluded from workspace**; Rust/CUDA trainer for Casey's Hopf-routed ternary MoE |
| uor-r4-ste-train | 1.2k | **excluded**; D97 float straight-through trainer for MatMul-free LM |
| uor-r4-ternary-serve | 0.5k | D97 integer XOR/popcount server (`UORTRN01`) |
| uor-r4-vision, uor-r4-studio-agent, uor-r4-pod-provider, uor-r4-naf, uor-r4-recon-dag, repo-model, repo-conformance, uor-r4-claim-wording, others | small | image patch decomposition, Studio agent event schema, Vast.ai adapter, UOR-NAF interchange, CI gates |

Default workspace members are only wasm-router, core, graph-format, router, proof-model, graph-runtime (`Cargo.toml`), i.e. the default build is the historical line, not the current model lines. Toolchain pinned to Rust 1.97.1. UOR Framework pinned by git rev `51c01382…` (`[patch.crates-io]`).

---

## 3. Architecture as implemented

### 3.1 Version / format names

| Name | Meaning | Where |
|---|---|---|
| `UORLUT01` (`uor-r4.lut-discrete-trunk/1`, `lut-stack/1…7`) | D11 integer table artifact; M1 is a 19-table `lut-discrete-trunk/1` | `crates/uor-r4-integer`, 816 mentions |
| `UORBFY04` v1 | Butterfly V4 pure-integer trunk (flags KV/lookback/copy/advance/4-head/ATTN/session-rows) | `butterfly_rotor_v4.rs:64-126` VERIFIED |
| `UORTRN01` | D97 ternary MatMul-free LM integer artifact | `uor-r4-ternary-serve/src/lib.rs:11` VERIFIED |
| UOR4 v2 `.uor-r4.bin` | Casey's Hopf-MoE export (Studio WebGPU loader) | `uor-r4-hopf-train/src/export.rs`; spec `docs/labs/hopf-moe-rust-trainer/PARITY-SPEC.md` |
| `UORR4V13` | pure-integer quantized Qwen3 (0.6B/1.7B) packs, from `lexlean-r4` | `web/studio/foundry/studio/shell/uor-v13-worker.mjs:1`; D90/D91 |
| `UORR4V15` | 64-basin router format in `lexlean-r4/main` (non-default there) | `docs/loop/tasks/studio-lexlean-mvm-workbench/antigravity-36/REPORT.md:15` |
| `UORQ31V1` | native Q31 lane (lexlean-r4) | same |
| "UORL v5/v6", "Gate 2B/2C" | **not found in this repo** (0 hits). INFERENCE: these are `Casey-allard/R4` or lexlean-r4 terms; "v15/v17" here only appear as lexlean router names and archive text. |

**Latest version in this repo:** the newest model artifacts are UORBFY04 v1 (Studio chat path for native R4), UORTRN01 (7 Dec) and the UOR4 v2 Hopf-MoE exporter (8 Dec). The newest *qualified* artifact is still the M1 `UORLUT01` pair (HF `caseyallard/uor-r4-m1-model`).

### 3.2 Component table (verified vs claimed)

| Component | Implementation | Status |
|---|---|---|
| Tokenizer | Byte-level BPE, 4,096 pieces (3 specials, 256 bytes, 3,837 merges, digits individual); dialogue encoding in `crates/uor-r4-tokenizer/src/dialogue.rs:273-287`. D87 backend corpus uses vocab 8,192; Hopf-MoE uses its own `tokenizer.json` (vocab 49,152 per ce = ln 49152). V4 head caps vocab at 64×64 = 4,096 | VERIFIED (crate); vocab sizes DOC-CLAIM |
| Embedding (M1) | one shared input/carry/output vector table; prime-zeta codebook as construction (4,096 distinct vectors, 0 collisions). Prime-zeta P8 **lost** to quota-matched nulls (claude-112) | DOC-CLAIM (`docs/model/architecture.md`, gap analysis §1.1) |
| Embedding (V4) | separate Q15 i16 `embeddings` and `readout_emb` (untied) | DOC-CLAIM citing V4:469-471 |
| Quaternion / S³ parts | `quat_mul_q15` integer Hamilton product (`butterfly_rotor.rs:708`), used in V4's selective S³ rotor (`butterfly_rotor_v4.rs:2269-2278, 2457-2458`) with gate g(z)=z²/(1+z²); M1 uses discrete quaternion recurrence + `PositionHolonomyV1` + Hamilton gate FF | VERIFIED (quat_mul uses); M1 composition DOC-CLAIM |
| Hopf map S³→S² + kept fibre | `UnitS3Q30::hopf` and `hopf_fiber_point` (`crates/uor-r4-core/src/native_geometric/hopf_metric.rs:135,182,710,767`) decode Q30 to f64, compute h(q), requantise. Telemetry only in the integer runtime; **not in any current model's read**. Mechanism status: kept-fibre map READY, sector routing PARKED (D72). Issue #2825 "Run the Hopf retained-fibre language test" is open and **held** — never run. Docs explicitly note there is no global S³ = S²×S¹ identification | VERIFIED (helpers); language use: none |
| Hopf in the Hopf-MoE line | router logits `router(x) + hopf_bias · q(token,pos)`, where q is a golden-ratio-hashed S³ point `[cos η cos ξ1, cos η sin ξ1, sin η cos ξ2, sin η sin ξ2]` (`uor-r4-hopf-train/src/model.rs:29-30,152-157`; PARITY-SPEC Q1). This is a fixed positional/token S³ feature added to a top-2 MoE router, not a learned fibration | VERIFIED |
| "Attention" replacement | Historical: Route / Flock / Relation hard-selection reads (ACTIVE on the board, "effects not isolated"); M1 uses Flock + orbit-root causal pointer. V4: opt-in KV read, lookback, copy gate, 4-head read, and in-layer attention: ButterflyLinear Wq/Wk/Wv, integer QK-norm, `kv_score` integer dot (`butterfly_kvread.rs:59`), `kv_top_k` k=8 (`:153`), exact integer `kv_sparsemax` (`:175`). Hopf-MoE: RoPE attention with **FP32** Q/K/V and score dots, then Q15 integer Tsallis-16 normalisation (an entmax-style softmax substitute) | VERIFIED |
| FFN / channel mixing | V4: bilinear ReGLU over lifting-Givens butterflies, O(D log D) (`reglu_forward_q15`, `butterfly_rotor_v4.rs:180`); backend line: dense ternary MLP (44.2 M, conflicts with the no-dense-MLP lock unless D94 covers it — gap analysis §1.5); D97: MatMul-free GLU with ternary BitLinear; Hopf-MoE: ternary experts top-2 | VERIFIED (V4, ternary-serve); backend DOC-CLAIM |
| Memory | V4 multi-head product-key memory (top-4/head); exact turn memory (FBS, supplies nearly all facts: 377–441 → 171–211 exact replies when removed); object store crate (READY, host controls only); E8 orbit memory PARKED; address cells ACTIVE | DOC-CLAIM, crates exist |
| Readout | M1 `OuterL1V1` nearest-token; V4 dual coarse/fine 64×64 head with integer dot + two-stage argmax (`head_dot_q15`, `butterfly_rotor_v4.rs:2138`); backend int8 dot with per-row scales (dp4a); ternary-serve popcount lm_head | VERIFIED (V4, ternary-serve) |
| Normalisation | integer RMSNorm with integer isqrt (V4, ternary-serve); M1 `OrbitRootSnapNormV1` | DOC-CLAIM / partially VERIFIED |

Mechanism board (`docs/mechanisms/README.md`): 28 mechanisms, 12 ACTIVE, 5 READY (incl. Hopf kept-fibre, spin-native weights, ternary/XOR), 11 PARKED (incl. E8 orbit memory, Hopf sector routing, VSA, geometric stack, native geometric engine).

### 3.3 Serving rules (CHARTER §3, as amended)

Served model: no softmax, no dense MLP (Hamilton-gate FF allowed), no matmul/GEMM, D11 integer only (integer mul/div allowed since D80/D81). D94 (30 Nov): bounded integer dot products allowed in routing, in-context KV reads and hierarchical heads; tensor-core/MMA banned. D85 (13 Nov): one native integer state, train and serve with identical operators and bit-identical replay. **D97 (7 Dec, owner: "I feel like this is giving up, but sure yes lets do it")**: training may use float math, float matmul, STE ternary quantisation and standard losses; serving keeps every rule (CHARTER §3.14). D28: no neural comparators (yet a matched transformer comparison was run — a recorded policy tension).

---

## 4. Studio and API

**Web Studio** (`web/studio/`, live at `https://uor-foundation.github.io/uor-r4/studio/`; README `web/studio/README.md`):
- Shell: `UOR-Foundation/foundry` browser Studio imported at `ea917b8d`; Monaco editor, model picker, Prism frame, Lean-proved capability gate in the service worker (`foundry/studio/shell/sw.template.js` header), `.holo` published apps via PrismPM validator. 51 upstream binary assets fetched by SHA-256 lock (`foundry-assets.lock.json`), not committed.
- Model sources: (1) **Qwen3 UORR4V13** worker (`shell/uor-v13-worker.mjs`, 1,231 lines) — downloads Stitch 2-of-3 erasure-coded packs, OPFS/IndexedDB cache, self-heal via `v13_stitch_recover_pair`, prebuilt `uor_foundry_v13_wasm` fetched from `raw.githubusercontent.com/Casey-allard/lexlean-r4/0b5b6d30…/pkg/` (lock lines 313-322). **Source of that runtime is not in this repo.** No measured tok/s found in repo (gap analysis: roofline INFERENCE ~70–130 tok/s at 0.6B). (2) Butterfly V4 worker (`web/studio/assets/js/butterfly_v4_worker.js`), SIMD128 and scalar builds picked by probe, parity 128/128 with `uor-chat` (claude-472), short stock replies, 0/256 told facts. Recent PRs #4620/#4634/#4642 (7–12 Dec): 32-bit-lane lifting kernels, MessageChannel yield, prefix cache, prompt batching, Stop. (3) M1 discrete seed-1 top-8 next-token predictor from HF with SHA-256 check. (4) Synthetic seed-5 demo stack. (5) Local `.uorlut/.lut/.d11` files. (6) User-configured OpenAI-compatible API (presets include OpenRouter, Featherless; `custom-api-client.mjs`, keys in localStorage). (7) `exactArithmetic` tool path (labelled "tool, not model generation").
- Agent/IDE: `<tool_call>` loop (`shell/r4-agent-loop.mjs`), RV64IMAC Micro-Linux terminal (`uor-r4-mvm` WASM) and `afflom/stitch` Linux 6.18.7 on v86 (`linux-vm-host.mjs`), browser-native GitHub REST/Git Data with PAT sealed in `core.wasm` ChaCha20-Poly1305 vault (`github-vault.mjs`), MCP (remote Streamable HTTP; native stdio behind host confirmation), Stitch Ed25519 WebRTC peer networking (`stitch-network.mjs`, `stitch.signal/1`), SpiralCore relay (`web/studio/relay/`: Cloudflare Worker + local Node relay, ops `dns_query`, `http_request` with SSRF guard, `web_search`, `git_smart_http`), vRAM store (`vram-store.mjs`).
- Open Studio items: #3500 typed lifecycle shell, #3569 native-style IDE harness ("green placeholder replaced by a reviewed neutral Claude-style shell"), #3572 token timeline / 3D activity view; `studio-lexlean-mvm-workbench`. Automatic Pages deploy disabled (`deploy.yml` `if: false`); publishing is manual via `scripts/studio/build-and-publish.sh`.

**Local API server (VERIFIED):** `uor-chat` native loopback in `crates/uor-r4-integer/src/loopback.rs` binds `127.0.0.1` (`:31,51`) and routes `GET /v1/models`, `GET /v1/capabilities`, `GET /v1/models/{id}`, `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses` (streaming), `POST /v1/images/decompose` (`:441-489`; capability list `openai.rs:489-495`); same-origin bootstrap token, Origin checks, embeddings return 501. The Tauri shell runs it as a sidecar (`src-tauri/src/sidecar.rs`). `crates/uor-r4-wasm-router/src/server.rs` is an older HTTP server with `/v1/chat/completions`. **Not present:** the browser tab itself serving an endpoint to other harnesses.

**Desktop:** `src-tauri/` paused "while the Foundry web workbench is stabilized" (D-direction 22 Nov).

---

## 5. Training

| Line | Trainer | Hardware | State |
|---|---|---|---|
| M1 discrete | exact-move search, 16 legal moves/coordinate, integer rank-margin hinge, commit only if strictly better; BVG-K batched verified coordinates (`uor-r4-discrete`, `discrete.cu`) | GPU (CUDA) | produced M1 |
| FBS float trunk | D37 float training, export to `lut-stack/5` (`uor-r4-float-train`) | wick RTX 4090 | historical |
| Butterfly V4 / Stage 2 | pure-integer lazy-sparse AdamW (β1 7/8, β2 63/64) on Q15 weights, rank-margin over rivals (`butterfly_rotor_v4.rs:4250`) | wick 4090, ~5k tok/s with attention | Stage 2 (10.3 M params, D=512×10, 300 M tokens): probe 624‰ vs 800‰ gate — not met (#4538). NCQ line: WQ/WK gradients zero on all 22,528 coordinates; AdamW moved weights in 48/72 trials, loss in 0/72 |
| Backend ternary core | float AdamW + ternary, 44.2 M params, 941 M-token D87 reasoning corpus | wick | 5.4984 bits at 12,288 steps; bits rise after ~4,096 steps |
| D97 MatMul-free LM | `uor-r4-ste-train` (candle, f32 only): float STE ternary, MLGRU + GLU (arXiv 2406.02528 with rational gates) | wick 4090, ~20.6k tok/s (PyTorch port 28.3k) | 31.5 M params; TinyStories 61.27% next-token, coherent stories; chat corpus 59.75% but 0/8 prompts (claude-534, #4629) |
| Hopf-MoE 380M | `uor-r4-hopf-train` Rust/CUDA port of Casey's `train_uor_r4_gpu.py` with 6 reference bugs fixed (B1 trained on prompts only with 0 assistant turns; B2 float vs ternary embedding mismatch; B3 ~40 dB train/serve activation SNR gap; B4 quantizer mismatch; B5 resume repeats data; B6 perf) | wick 4090 / rented 4090/H100 | Parity gates G1–G4 PASS with planted defects; throughput 2,670 → 4,050–4,180 tok/s; 403 M params; no trained result yet (#4632) |
| Qwen3 UORR4V13 LoRA | Vast.ai LoRA, $2.74 (0.6B) + ≤$3 (1.7B) | rented 5090 | done, Studio default |

Data: D87 donor corpus ~1.01 B DeepSeek V4.1 Flash tokens with reasoning kept (never deleted; not replayable), 940,832,464-token reasoning corpus (433,402 rows); real-text corpus; TinyStories. Pods: Vast.ai only, ≤4 pods, ≤$8/h across labs; D94 freeze on rented pods pending (Gate 0/0b failed); D95 pods-for-exploration proposed/merged 5 Dec (#4510, #4526 "confirm D95 merge"). Single GPU "Wick" (RTX 4090, Ryzen 9 9950X) is the main compute.

---

## 6. Serving and performance

| Measurement | Number | Hardware | Reproducible how | Kind |
|---|---|---|---|---|
| M1 discrete decode | 10,876 / 10,566 tok/s (bar-f median, 192 prefill + 64 decode); older grade 11,026 / 10,573 | Apple M1, native | `cargo run -p uor-r4-integer --features serving-wasm --bin uor-chat -- --discrete seed1.d11 …` (README quick start; model on HF, sha256 pinned) | DOC-CLAIM measurement; script exists |
| M1 client path | ~1,420–1,570 tok/s | — | notebook claude-473…484 | DOC-CLAIM |
| FBS p-s2 | 1,567–1,636 decode, 4,309–4,499 prefill | Apple M1 | claude-358 | DOC-CLAIM |
| Butterfly V4 CPU | 652 → 1,044 (#4516 SIMD dispatch) → 1,498 tok/s (#4521 prepared projections), ctx 512, one core; butterflies ~74% of serve time, KV read ~4.6% | Wick Ryzen 9950X | REPORTs in `docs/loop/tasks/…/claude-496,497` | DOC-CLAIM |
| V4 + attention | 903 vs 1,878 tok/s at ctx 512; 1,111 on M1 | Wick / M1 | claude-485 | DOC-CLAIM |
| V4 in Studio | 613.9 steps/s | browser | claude-472 | DOC-CLAIM; no tok/s after #4634/#4642 recorded in docs |
| D97 ternary server | 1,014–1,094 tok/s with `target-cpu=native`; 309–313 default | Ryzen 9950X, 1 thread, 16 MB file | claude-534 REPORT | DOC-CLAIM; "no laptop and no browser measurement exists" |
| Integer energy | integer serving of a dense model with table-replaced multiplies cost 4.3× more energy than float parent (#1449, Sep) | — | archive | historical |
| Qwen3 in Studio | none measured | — | — | gap |

SIMD: WASM SIMD128 kernels for the stack engine (`crates/uor-r4-integer/src/stack/simd.rs:20-196`, i8x16.swizzle 4-plane, scalar fallback) and V4 SIMD128/scalar bit-identity (`uor-r4-native-vector/src/butterfly_v4_simd_parity.rs`, `examples/wasm_simd_parity.rs`); x86 runtime dispatch baseline/v3/v4. Docs note the stack engine's "SIMD kernels in the WebAssembly build are fixtures, not the hot path" (`docs/products/web-client.md`). **No "SIMD128 → 4096" construct was found in this repo** (grep for SIMD/4096 lane terms: 0 hits). The 4,096 that recurs is the vocab (64×64 head) and the 4,096-token context of rung 1.

---

## 7. Evals

Instruments with scripts in-repo (harness ORDER/REPORT system, sealed panels in `docs/program/panels.md`):

| Eval | Result | Notes |
|---|---|---|
| M1 bars (DEV 14,287 / Fresh V2 14,479 / p-f 15,953 rows, top-1 vs unigram & T2) | 7,002/7,001; 7,215/7,228; 7,850/7,872 vs T2 6,300 / 6,582 / 7,375 | 62.5% of p-f reference replies verbatim in TRAIN; templated conversations |
| D87 count-model reference | order-2 MKN 2.004736 bpb; order-10 1.418136 overall / 1.743746 novel; pass bar for geometry 1.134508 / 1.394996 | never run on a geometric model; V4 at 1.66× reference (claude-500) |
| Matched transformer | 4.4106 ± 0.018 vs geometric stack 4.7028 ± 0.026 bits (0.292 gap, 1.23× top-1) | only same-size comparison; ≤ 12,288 steps |
| Human text (FBS) | 331,698 / 342,250 vs T2 256,660 of 1,460,697 | |
| Told-value recall (FBS) | 314/320/325 of 578; facts come from exact turn memory | |
| M2 blind panel (registered bar 52/128) | best blind 51/128 (claude-469); later 22, 21, 15, 7 | dev scores (56–106) collapse on fresh blind panels — shortcut cues |
| Rung 1 synthetic | stage 2 integer-dot read 98.4–100% pooled (unseen wording pairs incl.), but non-additive probe 82–89% vs 95% bar, ~430 dots/answer at 4,096 vs 64-read limit, XOR/popcount form 39–85%; stage 1: unseen key wordings 0% for every design | closed synthetic inventory |
| Rung 2 pre-test (micro-bits/byte, lower is better) | rows model + copy votes from up to 4,096 back: 1,763,600 vs the 3-token table's 2,222,007; but the 3-token table given the same votes reads 1,733,805 and stays ahead by 29,795; earlier zero-layer rows model 2,298,257 (claude-521) | claude-529 census on tapes, not an in-model build |
| Everyday prompts | 0/8 (rows model, attention trunk, D97 chat1) | |
| M3 serving demo | 0/6 factual replies contained the supplied value | |

All results are DOC-CLAIM measurements from REPORTs; I re-ran nothing. Reproducibility is unusually well documented (sha256-pinned artifacts, planted-defect gates, bit-identical replay claims), but most corpora and runs live on Wick (`/mnt/plexpool/…`), not in the repo, and the M2 panels are sealed off-repo.

---

## 8. Issue track (open, oldest first; 38 open / 607 closed, scraped 12 Dec)

| # | Title | Gist |
|---|---|---|
| 2028 | [Roadmap] UOR-R4 — path to a native conversation and memory alpha | shared board (1,239 comments) |
| 2030 | [M2] Grounded reply from exact memory | in progress (codex); bar 52/128 blind |
| 2031 | [M3] Durable conversation memory | in progress |
| 2032 | [M4] One served model through D11 + CLI | not started (deepseek) |
| 2033 | [M5] Laptop cost (D5) | not started |
| 2034 | [M6] Reasoning and coding on the same native model | not started |
| 2035 | [M7] Distribution: capability API, WASM runtime, Pages Studio | in progress (Studio PRs reference it) |
| 2036 | [M8] Alpha release | not started |
| 2037 | Compute board — shared GPU pods | 2,500 comments |
| 2655 | Lawful GPU comparator for historical S1.4 icosian snap replay | help wanted |
| 2657 | Test D5-b address assignment with co-access and distance | help wanted |
| 2825 | Run the Hopf retained-fibre language test | **held**; never run |
| 2850 | Register a number for the multi-turn reply bar (R14) | eval |
| 2853 | Train the student for grounded replies from exact memory | M2 |
| 2858 | Qualify durable memory on the selected native model | M3 |
| 2859 | Serve the chosen model as UORLUT01 through uor-chat | M4 |
| 2862 | Measure M1-class laptop cost on the accepted served model | M5 |
| 2865 | Qualify reasoning and coding on the served model | M6 |
| 2867 | Library/CLI/browser bit-identity parity harness | M7 |
| 2869 | Independently verify the alpha on consumer hardware | M8 |
| 2870 | Checksummed alpha release package and install path | M8 |
| 2873 | Wire the object store into the model; run durable-memory bars | M3 |
| 2904 | Maintain the loop harness and shared roadmap registration | tooling |
| 3168 | Discrete Clippy drift, PR coverage, K16 timing | tooling |
| 3394 | Make the native writer's admission hold at every seed | mechanism |
| 3407 | Score one model end to end on unseen prompts, with tok/s | integration |
| 3472 | Measure how ability grows with width and data | scale probe (never done; G2) |
| 3500 | Migrate the Studio to a typed lifecycle shell | Studio |
| 3506 | Run and grade the bounded CPU training pilot | CPU program |
| 3569 | Native-style Studio IDE harness and real connection workflows | Studio |
| 3572 | Verified Studio token timeline and optional 3D activity view | Studio |
| 3957 | Preserve RunPod pod cleanup across API migration | ops |
| 3972 | Book page freshness records, staged banner, mdBook 0.5 | docs |
| 4063 | Test the written-state geometric count model against the frozen reference | the D87 count gate |
| 4064 | Connect training and integer serving behind shared stage interfaces | D85 integration |
| 4368 | Cross-reference: one kernel-checked Atlas object ties the Atlas sources (atlas-core) | UOR framework xref |
| 4638 | Owner review: align neutral Foundation governance without changing the R4 charter | governance (new) |
| 4639 | docs: integrate canonical README artwork and reader navigation | docs (new) |

Note: the issue track is milestone/roadmap shaped; the day-to-day research is in PRs and `docs/loop/tasks/*` ORDER/REPORT pairs, not issues. The roadmap item files (`docs/roadmap/items/*.md`) are the canonical work units; `HANDOFF.md` renders the 31 ready items.

## 9. Recent PRs

Open (4): #4640 docs README artwork; **#4633 claude-536: convert Qwen3.6-35B-A3B to a served ternary integer artifact**; #4630 claude-535 Wick recall ladder results (trunk, read, shifted-key read); #4560 claude-505 Q1 table-size scaling (protocol; runs in progress).

Merged, newest first: #4642/#4637/#4635/#4621 Studio Butterfly V4 browser speed, caching, SIMD128 (8–12 Dec); #4632 Hopf-MoE Rust trainer (8 Dec); #4631 integrate the NCQ lab line, plus ~40 `[ncq]` AR-series falsifier PRs merged 8 Dec (AR-002 … AR028k: all negative on reciprocal binding / WQ-WK credit); #4629 claude-534 MatMul-free LM + XOR/popcount server (7 Dec); #4627 D97; #4624/#4622/#4616 READ-MATH and Lean proofs; #4617 operating model v2 (ladder); #4614 long-range read survey; #4612 synthetic read harness stages 1–2; #4538 Path A Stage 2 gate not met; #4521/#4516 V4 CPU serve 652→1,498 tok/s.

---

## 10. External references

**Count:** 457 distinct arXiv IDs are cited across the repo (excluding git patch archives and the `projects/riemann-lean/code/data` arXiv feed dumps, which add raw math listings), plus a handful of DOIs (Zenodo `10.5281/zenodo.18673701`, `.19243034`, `.19068826`; IEEE TASSP 1984; IEEE TIT 2002; Neural Comp 2023; Nature MI 2020; Proc LMS) and classic non-arXiv works (Kanerva 1988 SDM; Plate 1995 HRR; Sahlgren random indexing; Charikar 2002 SimHash; Conway–Sloane/Coxeter in the geometry chapter; Furey). Full machine list with first-cited files is in Appendix A.

**The ones that currently shape decisions** (from `docs/program/READ-SURVEY.md` §Sources, `READ-MATH.md`, `docs/research/reviews/pi-review-2026-11-16/C-external.md`, ADR 0005, and code comments):

| Ref | Where cited | What R4 uses it for |
|---|---|---|
| Zhu et al., Scalable MatMul-free LM, arXiv 2406.02528 | DECISIONS D97, READ-SURVEY, C-external, `uor-r4-ste-train`, `uor-r4-ternary-serve` | The D97 architecture now trained and served (33 files) |
| Ma et al., BitNet b1.58, 2402.17764; BitNet tech report 2504.12285 | READ-SURVEY, codex-4307 COMPLEXITY | ternary weights; train-in-float precedent |
| Arora et al., Zoology 2312.04927; Based 2402.18668 | READ-SURVEY, ADR 0005, claude-146 | MQAR recall as rung-1 test; recall/efficiency trade-off |
| Yang et al., DeltaNet 2406.06484; Gated DeltaNet 2412.06464; DeltaProduct 2502.10297 | READ-SURVEY, ADR 0005 | softmax-free associative recall baselines |
| Jelassi et al., Repeat After Me 2402.01032; Olsson et al., induction heads 2209.11895 | READ-SURVEY, rung 1 | copy/induction tests and limits of fixed-state models |
| Peng et al., RWKV-7 2503.14456; RWKV 2305.13048; Mamba 2312.00752; Mamba-2 2405.21060; RetNet 2307.08621; Hyena 2302.10866; GLA 2312.06635; Katharopoulos 2006.16236 | READ-SURVEY, `core/.../lowbit_attention.rs` | linear/recurrent mixer alternatives |
| Bricken & Pehlevan 2111.05498; Kanerva SDM; Krotov–Hopfield 1606.01164; Ramsauer 2008.02217 | READ-SURVEY, READ-MATH | attention ≈ SDM; capacity bounds for addressed memory |
| Lample et al., Product-key memory 1907.05242; Memory Layers at Scale 2412.09764 | `uor-r4-training/src/stack_memory.rs`, V4 PKM | V4's product-key memory |
| Martins & Astudillo, sparsemax 1602.02068 | READ-SURVEY | V4 integer sparsemax; Lean "sparsemax plateau" queued |
| Liu et al., Infini-gram 2401.17377; Chelba 1B-word 1312.3005 (KN) | C-external, TRUNK-SPEC | count-model floor (the D87 gate) |
| kNN-LM 1911.00172; RETRO 2112.04426; Memorizing Transformers 2203.08913; Engram 2601.07372 | GO-FORWARD-2026-11-16, roadmap one-model-end-to-end | exact/retrieval memory precedents |
| Furey, arXiv 2607.18450 | `uor-r4-core/src/cayley_dickson.rs`, `transformerless/cd_space.rs` (18 files) | Cayley–Dickson / division-algebra code (historical; "never wired into inference", #103/#249) |
| Brehmer et al., GATr 2305.18415; Clifford rotor embeddings 2511.11665; GRAPE 2512.07805; PaTH 2505.16381; IsoQuant 2504.19874 | archive lit reviews | geometric-algebra and rotation precedents; archive notes the quaternion-pair rotation idea "is therefore not a novel contribution" |
| Kleyko HDC/VSA survey 2111.06077; Schlegel VSA comparison 2001.11797; Hrrformer 2305.19534; Plate HRR | READ-SURVEY, geometry/vsa-and-hamming | VSA binding (VSA mechanism PARKED) |
| Su et al., RoFormer 2104.09864 | READ-SURVEY; Hopf-MoE uses RoPE | positional baseline |
| TinyStories 2305.07759; Chinchilla 2203.15556 | claude-201 ASSESSMENT, claude-534 | small-model data sanity; scaling budget |
| GPTQ 2210.17323 | `uor-r4-training/src/lut_export.rs` | export quantisation |
| BiSpikCLM 2605.13859 | C-external | contests "no softmax-free + matmul-free model at 1B" |
| Vaswani 1706.03762 | docs/start/what-is-uor-r4.md | background |

The big historical literature dumps: `archive/integration/review-2026-09-16/05-literature-brief.md` (110 IDs), `archive/research/external-literature-reconnaissance-2026-10.md` (74), `archive/handoff/cloud-20260928/sandbox/reports/lit.md` (75), `archive/research/barrier-assessment-2026-10-05/surveys/literature.md` (51), `archive/integration/geometric-attention-research-2026-09/attention-sources.json` (18), `archive/research/external-2026-10-04-memory-defects-sota.md` (18). READ-SURVEY itself flags several entries as "abstract only" or "from memory, not fetched", and C-external's first pass was entirely "from memory" before a later verification pass.

External repos referenced in-tree: `Casey-allard/lexlean-r4` (38 refs; Qwen3 V13 runtime, router formats), `R4-Laboratories/uor-r4` (24; frame host history), `UOR-Foundation/UOR-Framework` (pinned rev), `UOR-Foundation/foundry`, `UOR-Foundation/PrismPM`, `UOR-Foundation/template`, `afflom/stitch`, `afflom/*` (17 API refs), `drakestapleton/omega-helix` (8), `ggml-org/llama.cpp`, `dyad-sh/dyad`, `tsl0922/ttyd`.

---

## 11. History (from `docs/research/history.md` and `git log`)

Commits per month: Jun 36, Jul 368, Aug 460, Sep 442, **Oct 1,675**, Nov 839, Dec (to 12th) 303.

- **9 Jun 2026** initial commit: a WASM UI integrating `uor-addr`, GitHub Pages.
- **Phase A, 10 Jun–26 Aug — compile a teacher into tables.** Prime router (512-d sparse prime vectors), R4G1 graph compiler and certificates, transformerless engine migrated in (18 Jul), integer stores, E8 codebooks, SmolLM2-360M teacher. Ended: teacher-supplied gains never became self-written text (#948).
- **Phase B, 25 Aug–8 Sep — learned geometric decoder.** Softmax attention reproduced exactly in R4/Spin coordinates (#1002); 7.15 M model continues text, no chat; honesty pass withdrew fabricated scorecards (#1198); project named.
- **Phase C, 8–25 Sep — native learner and exact memory.** Recurrent learner NLL 2.110 vs ordinary 2.085 vs transformer 1.574 (#1389); integer serving shipped, prose 0/5.
- **Phase D, 26 Sep–11 Oct — geometric stack, multi-lab, chat.** Stack at parity with a transformer control (#1437), fixed E8/H4 lost to k-means (#1456), integer serving 4.3× energy (#1449), M2 replies 437/512 dev then 0/128 fresh (#2164). Governance reset.
- **Phase E, 10–15 Oct — lawful operators.** Softmax and matmul banned (#2251, #2263); rank-margin loss, Hamilton gate, SpiralCore/FBS; discrete integer learning on CUDA; K16 runs fail (65/463 vs unigram 1,226).
- **Phase F, 27–29 Oct — in-space trunk and pivot** to route + exact memory; D80/D81 integer mul/div (served token 270 → 4,829 tok/s).
- **Phase G, 30–31 Oct — M1 closes** (antigravity-110 artifact; #2029).
- **Phase H, 1–14 Nov — replies in conversation**; D85 one native state (13 Nov); facts come from exact memory table (claude-376).
- **16 Nov** written-state count-model track; D86/D87 distillation corpus from gpt-oss-20b then DeepSeek V4.1 Flash (1 B tokens, ≤4 pods, $35/h for that run).
- **22–24 Nov** Foundry Studio replaces Preact Studio; D90/D91 Qwen3 UORR4V13 exemption; Stitch Linux, GitHub vault.
- **27–28 Nov** backend line: 44.2 M ternary core, 0.292-bit gap to matched transformer.
- **30 Nov D94** (bounded integer dots; Gate 0; pod freeze); Butterfly V4 / UORBFY04 era; M2 bet portfolio.
- **2–5 Dec** Path A in-trunk integer sparsemax attention (Stage 1 #4477, Stage 2 gate not met #4538); four M2 bets closed at first gate; pivot note.
- **6 Dec** owner frustration ("why the fuck are we spending days training shit that has no chance of working?"), goal lock, ladder, READ-SURVEY, READ-MATH, Lean added.
- **7 Dec D97** float training allowed; MatMul-free LM + XOR/popcount server (TinyStories coherent, chat 0/8).
- **8 Dec** Hopf-MoE Rust trainer; NCQ line merged (≈40 negative falsifiers).
- **8–12 Dec** Studio Butterfly V4 browser speed work. Open: Qwen3.6-35B-A3B → ternary integer conversion.

The arc: June–Oct mechanism exploration under tightening purity rules; Oct–Nov one qualified tiny model plus many negative recall results; Dec a visible drift back toward conventional ML practice (float training, distillation, MoE with FP32 attention, converting a pretrained 35B transformer) to get a working model first.

---

## 12. Gaps and risks I noticed

1. **No working language model in R4 geometry.** Every chat-capable thing in the product path is either a pretrained transformer (Qwen3 V13 in the Studio, Qwen3.6-35B conversion PR) or has scored 0/8 on everyday prompts. The repo says so itself.
2. **The headline numbers in the vision are not supported by any measurement in this repo.** ≥10k tok/s exists only for M1 (a lookup model that cannot bind facts) on an Apple M1, native. The ≥1k models are on a desktop Ryzen with `target-cpu=native`. No browser tok/s for any attention-bearing model; no laptop measurement for D97/Hopf-MoE; no "SIMD128 → 4096" kernel found.
3. **Scaling is unmeasured (G2).** Issue #3472 (ability vs width/data) and #4063 (count-model gate) are open; the one comparison is 0.292 bits behind a transformer at 12k steps; bits rise after ~4k steps (unexplained). V4 is 1.66× the count reference.
4. **Credit assignment to the read is the measured blocker (G1).** WQ/WK gradients zero on all coordinates (NCQ), sparsemax support barrier, coarse-head prior beats a correct read; dev-to-blind collapse on M2 every time.
5. **Line fragmentation (G3).** ≥6 incompatible artifact formats and trainers; D85's "train = serve bit-identical" holds only for a 64-step Q31 contract test and for V4's integer AdamW path; D97 and Hopf-MoE reintroduce a float train / integer serve seam (claude-534: integer server matches float next token 217/220, greedy text identical in 3/16 decodes; Hopf-MoE B3 found a ~40 dB train/serve SNR gap in Casey's script).
6. **Hopf/S³ structure is mostly unused.** The Hopf kept-fibre language test (#2825) is held; the only Hopf element in a live trainer is a fixed hashed S³ router bias in the Hopf-MoE. Docs (correctly) reject S³ = S²×S¹ as a global identification; the vision's "S3 → S2 × S1" phrasing should be stated as a local trivialisation / fibration with a chart.
7. **The Hopf-MoE reference script had a data bug (B1) that trained on prompts only (0 assistant turns)** — any results produced with the unpatched script (possibly in `Casey-allard/R4` or the uor-r4.ai.studio page) should be re-examined.
8. **Studio dependencies on external, unaudited binaries.** The Qwen3 V13 runtime WASM and the Foundry assets are fetched from other repos by hash; their source is not in this repo. The local-API-from-browser feature does not exist.
9. **Process overhead.** 23,880 files of loop records; Oct week of 12–18 had 11% of records as results. The harness, charter and owner-decision machinery are strong on honesty but slow; the 5 labs follow different rules (the ladder binds only the Claude lab, CHARTER §5.1).
10. **Charter/rule tensions.** D28 (no neural comparators) vs the matched transformer run; dense ternary MLP vs no-dense-MLP lock; D90 exemption permanently on the product surface; D97 ("giving up") vs "USE GEOMETRY".
11. **Compute is one 4090.** 1B-param budget estimate (repo INFERENCE) 9–17 days on one 4090 at 10–20k tok/s; integer kernels today ~5k tok/s.
12. **Secrets and PATs in browser** (vault-sealed PAT in `core.wasm`, API keys in localStorage) — reasonable for a dev tool, but the threat model doc (`docs/transformerless/THREAT_MODEL.md`) predates the Foundry Studio.

## 13. Open questions for Casey

1. Is the product priority the **AI web studio** (then the fastest credible path is a strong pluggable-model studio, with the Qwen3/third-party endpoint as default and R4 as an experimental engine), or **a native R4 model** (then the ladder rung 1–2 work is the critical path and the Studio should stop absorbing lab time)?
2. Where do the Hopf-MoE script, its WebGPU Studio kernels and the UOR4 v2 `.uor-r4.bin` loader live (R4 repo? uor-r4.ai.studio?) and were any published results trained with the B1 prompts-only bug?
3. What do "UORL v5/v6", "Gate 2B/2C" and "v15/v17" refer to? They do not appear in this repo.
4. Is D97 (float training + integer serving) the accepted direction, superseding D85's bit-identical native state? And is converting pretrained transformers (Qwen3.6-35B-A3B, #4633) in scope as "R4", or only as a Studio stand-in?
5. "Browser serves an API to other harnesses": acceptable mechanisms? (native helper / `uor-chat` sidecar, browser extension with native messaging, WebRTC/Stitch peer, or a relay). A plain web page cannot listen on a port.
6. Which hardware and harness define the "10,000 tok/s on the worst laptop, single thread" target (model size, context length, prefill vs decode, browser vs native)? Today's only number in that range is M1 discrete on an Apple M1.
7. Should the D87 count-model gate (#4063) and the scaling probe (#3472) be made the next mandatory measurements before more architecture work, as the journal's "more correct track" recommends?
8. Do you want the five-lab loop and its governance kept at current weight, or slimmed for the next phase?

---

## Appendix A — every arXiv ID cited (machine-extracted)

Columns: arXiv id | context snippet from the highest-ranked citing file (curated docs > crates > lab records > archive; snippets are raw text, not verified titles) | number of citing files | first citing files | cited in code. Excludes `*.patch` archives, `third_party/`, and the `projects/riemann-lean/code/data` arXiv feed dumps. 457 rows.

| arXiv | Context | Files | Where | Code |
|---|---|---:|---|---|
| 2406.02528 | e ordinary float math, and keep geometry for the model you run. Every published ternary, matmul-free model that works (MatMul-free LM arXiv 2406.02528 | 33 | docs/integration/DECISIONS.md; docs/program/READ-SURVEY.md | yes |
| 2312.04927 | Read this session, numbers quoted: Arora et al., Zoology, arXiv 2312.04927. Arora et al., Based, 2402.18 | 27 | docs/program/READ-SURVEY.md; docs/reference/adr/0005-predictive-geometric-connection-memory.md |  |
| 2412.06464 | Gated Delta Networks | 18 | docs/reference/adr/0005-predictive-geometric-connection-memory.md; archive/handoff/cloud-20260928/sandbox/reports/arch.md |  |
| 2607.18450 | //! Implementation based on N. Furey (arXiv:2607.18450v1). | 18 | crates/uor-r4-core/src/cayley_dickson.rs; crates/uor-r4-core/src/transformerless/cd_space.rs | yes |
| 2407.00088 | No. Two targeted searches for "XOR-based" ternary weight network and ternary weight network popcount/XNOR bitwise returned no paper that brands a tern | 17 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE.md; archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE2.md |  |
| 1907.05242 | //! al. 2019, "Large Memory Layers with Product Keys", arXiv 1907.05242). | 14 | crates/uor-r4-training/src/stack_memory.rs; archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_SYNTHESIS.md | yes |
| 2402.18668 | Read this session, numbers quoted: Arora et al., Zoology, arXiv 2312.04927. Arora et al., Based, 2402.18668. Yang et al., DeltaNet, 2406. | 14 | docs/program/READ-SURVEY.md; docs/loop/tasks/in-space-trunk-to-text/claude-146/RESEARCH.md |  |
| 1609.07843 | Pointer Sentinel | 12 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2505.16381 | The latest checked [PaTH]( and [GRAPE]( sources support future content-dependent transport and compositional relative actions. Their dense implementat | 12 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/handoff/cloud-20260928/sandbox/reports/math.md |  |
| 2402.01032 | ora et al., Zoology, arXiv 2312.04927. Arora et al., Based, 2402.18668. Yang et al., DeltaNet, 2406.06484. Jelassi et al., Repeat After Me, 2402.01032 | 11 | docs/program/READ-SURVEY.md; docs/loop/tasks/in-space-trunk-to-text/claude-146/RESEARCH.md |  |
| 2209.11895 | 12.04927; Based arXiv:2402.18668; Repeat After Me arXiv:2402.01032; RNNs are not Transformers (Yet) arXiv:2402.18510; induction heads arXiv:2209.11895 | 10 | docs/loop/tasks/in-space-trunk-to-text/claude-146/RESEARCH.md; docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2601.07372 | mory where the memory names a row. That is expected, since the memory moves those rows' readouts. The fear (the assessment §5; Engram arXiv:2601.07372 | 10 | docs/harness/prep/one-model-end-to-end-overturn-2026-10-29.md; docs/roadmap/items/one-model-end-to-end.md |  |
| 2501.00663 | Titans | 9 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/history/github-archive-2026-10-15/json/pulls/1383.json |  |
| 1903.05662 | nd Zaharia, ColBERT, arXiv 2004.12832. Collobert and Weston 2008. Bengio, Léonard and Courville 2013. Hubara et al. 2016. Yin et al., arXiv 1903.05662 | 8 | docs/program/READ-MATH.md; archive/history/github-archive-2026-10-15/json/issues/820.json |  |
| 1911.00172 | - Memory: kNN-LM arXiv:1911.00172; kNN-LM in generation arXiv:2 | 8 | docs/labs/one-model-end-to-end/GO-FORWARD-2026-11-16.md; docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2305.07759 | - Evaluation and scale: RAVEN arXiv:2111.09509; deduplication arXiv:2107.06499; TinyStories arXiv:2305.07759; Chinchilla arXiv:2203.15556. | 8 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md; archive/evidence/language-continuation-review-2026-09-25.json |  |
| 2305.13048 | //! Linear attention (Katharopoulos et al.; RWKV, arXiv:2305.13048; HGRN2, arXiv:2404.07904), wi | 8 | crates/uor-r4-core/src/native_geometric/learner/lowbit_attention.rs; archive/integration/geometric-core-architecture-2026-09-19.md | yes |
| 2311.10217 | 2026-12-04 [ncq] AR-018b expanded actual-native fractal/metrology controls motivated by arXiv:2311.10217: 8 Gutenberg public-domain En | 8 | docs/research/notebook/m4-serving.md; docs/loop/tasks/end-to-end-integration/ncq-001s/ar017/LAW.md |  |
| 2402.17764 | - Multiplication-free and integer: MatMul-free LM arXiv:2406.02528; BitNet b1.58 arXiv:2402.17764; Q-S5 arXiv:2406.09477; Jacob | 8 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md; archive/handoff/cloud-20260928/sandbox/reports/arch.md |  |
| 2606.02993 | Spectral representations for group composition (2026, revised July28) | 8 | archive/integration/consistent-emission-review-2026-09-21.md; archive/integration/deepseek-geometric-computation-step-2026-09-21.md |  |
| 2607.07386 | Cabannes et al. | 8 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE.md; archive/evidence/external-codex-audit-2026-09-28/packet/RESEARCH_DECISION.md |  |
| 1706.03762 | A transformer is the design behind almost every modern language model (background: Vaswani et al., "Attention Is All You Need", 2017, arXiv:1706.03762 | 7 | docs/start/what-is-uor-r4.md; archive/history/github-archive-2026-10-15/json/issues/1043.json |  |
| 2112.04426 |  a row. That is expected, since the memory moves those rows' readouts. The fear (the assessment §5; Engram arXiv:2601.07372 and RETRO arXiv:2112.04426 | 7 | docs/harness/prep/one-model-end-to-end-overturn-2026-10-29.md; docs/roadmap/items/one-model-end-to-end.md |  |
| 2203.15556 | Compute-optimal empirical study | 7 | docs/loop/tasks/end-to-end-integration/codex-4307/COMPLEXITY.md; docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2312.00752 | Selective state spaces | 7 | docs/loop/tasks/end-to-end-integration/codex-4307/COMPLEXITY.md; archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2404.08819 | arXiv:2404.08819 | 7 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2405.21060 | Mamba-2/structured state-space duality | 7 | docs/reference/adr/0005-predictive-geometric-connection-memory.md; archive/integration/language-continuation-direction-2026-09-26.md |  |
| 2406.06484 | Read this session, numbers quoted: Arora et al., Zoology, arXiv 2312.04927. Arora et al., Based, 2402.18668. Yang et al., DeltaNet, 2406.06484. Jelass | 7 | docs/program/READ-SURVEY.md; archive/integration/principal-attention-computer-science-2026-09-24.md |  |
| 2502.10297 | - Further work: DeltaProduct (n_h Householder factors per token) [LITERATURE arXiv 2502.10297, abstract]; PaTH, a data-depe | 7 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE.md; archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE2.md |  |
| 2504.12285 | BitNet technical report | 7 | docs/loop/tasks/end-to-end-integration/codex-4307/COMPLEXITY.md; archive/handoff/cloud-20260928/sandbox/reports/arch.md |  |
| 2504.19874 | uaternion-pair block rotations appeared in March 2026 (IsoQuant). The owner's idea is therefore not a novel contribution. [LITERATURE arXiv 2504.19874 | 7 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2512.07805 | real matmuls. Clifford Algebraic Rotor Embeddings (2025, arXiv:2511.11665) and GRAPE (Group Representational Position Encoding, 2025, arXiv:2512.07805 | 7 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/deepseek-reader-policy-contract-step-2026-09-21.md |  |
| 2111.05498 | et al., RWKV-7, 2503.14456. Zhu et al., MatMul-free LM, 2406.02528. Bricken and Pehlevan, Attention Approximates Sparse Distributed Memory, 2111.05498 | 6 | docs/program/READ-SURVEY.md; docs/loop/tasks/in-space-trunk-to-text/claude-146/RESEARCH.md |  |
| 2203.08913 | kNN-LM (arXiv 1911.00172) · RETRO (2112.04426) · Memorizing Transformers (2203.08913) · Zoology / | 6 | docs/labs/one-model-end-to-end/GO-FORWARD-2026-11-16.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2204.10140 | ours;\n- FBS ternary closure;\n- Kuramoto local coupling.\n\nIt also uses the murmurations paper's finding (He–Lee–Oliver–Pozdnyakov, arXiv:2204.10140 | 6 | archive/history/github-archive-2026-10-15/json/issues/2032.json; archive/history/github-archive-2026-10-15/markdown/2032-m4-one-served-model-the-chosen-model-through-d11-integer-ser.md |  |
| 2210.17323 | //! moments, GPTQ (Frantar et al. 2022, arXiv 2210.17323): the columns of each | 6 | crates/uor-r4-training/src/lut_export.rs; archive/integration/deepseek-head-projection-step-2026-09-20.md | yes |
| 2212.14052 | head of Olsson et al. (arXiv:2209.11895), collapsed into one layer as in token-shift designs (RWKV, arXiv:2305.13048; H3's shift SSM, arXiv:2212.14052 | 6 | archive/research/barrier-assessment-2026-10-05/final-assessment.md; archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md |  |
| 2305.18415 | Geometric Algebra Transformer (Brehmer et al., Qualcomm, NeurIPS 2023, arXiv:2305.18415) : represents inputs as proje | 6 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/principal-attention-computer-science-2026-09-24.md |  |
| 2410.16144 | 2410.16144 | 6 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2412.09764 | Memory Layers at Scale | 6 | docs/loop/tasks/end-to-end-integration/codex-4307/COMPLEXITY.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2505.24722 | HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts | 6 | docs/reference/adr/0005-predictive-geometric-connection-memory.md; crates/uor-r4-training/README.md | yes |
| 2605.27646 | red in March 2026 (IsoQuant). The owner's idea is therefore not a novel contribution. [LITERATURE arXiv 2504.19874, 2502.02617, 2406.03482, 2605.27646 | 6 | archive/handoff/cloud-20260928/sandbox/draft/FINAL_committed.md; archive/handoff/cloud-20260928/sandbox/draft/REVIEW_DRAFT.md |  |
| 2607.02303 | This report inspected primary work on continuous associative energies ([Ramsauer et al.]( learned physical Hamiltonian flow ([Greydanus et al.]( compa | 6 | archive/integration/deepseek-transferable-lexical-step-2026-09-22.md; archive/integration/geometric-attention-mechanism-synthesis-2026-09-20.md |  |
| 2609.16183 | e's full-model gradient is unverified (its core is exact), so 7% is not a mechanism ceiling; one seed, 1500 steps, d∈{32,64} not 288. arXiv 2609.16183 | 6 | archive/prototypes/DELTA-RULE-DESIGN.md; archive/research/barrier-assessment-2026-10-05/completeness-critique.md |  |
| 2006.16236 | Transformers are RNNs | 5 | docs/reference/adr/0005-predictive-geometric-connection-memory.md; archive/integration/geometric-core-architecture-2026-09-19.md |  |
| 2008.02217 | Ramsauer et al. | 5 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/handoff/cloud-20260928/sandbox/reports/physics.md |  |
| 2407.09527 | ernary ops." Sources the lab fetched on 7 Dec: arXiv 2406.02528 (ternary BitLinear layers, matmul replaced by addition and negation); arXiv 2407.09527 | 5 | docs/integration/DECISIONS.md; CHARTER.md |  |
| 2410.10813 | LongMemEval | 5 | archive/integration/consumed-geometric-state-review-2026-09-22.md; archive/integration/deepseek-consumed-geometric-state-step-2026-09-22.md |  |
| 2502.02631 | ParetoQ v2 | 5 | archive/integration/contextual-emission-review-2026-09-21.md; archive/integration/deepseek-consistent-emission-step-2026-09-21.md |  |
| 2503.14456 | 4927. Arora et al., Based, 2402.18668. Yang et al., DeltaNet, 2406.06484. Jelassi et al., Repeat After Me, 2402.01032. Peng et al., RWKV-7, 2503.14456 | 5 | docs/program/READ-SURVEY.md; archive/handoff/cloud-20260928/sandbox/reports/arch.md |  |
| 2512.17351 | ed SO(4) per lane, and a learned W_prev or learned width-4 depthwise causal conv on k. These are the H3 (arXiv:2212.14052) and Canon (arXiv:2512.17351 | 5 | archive/research/barrier-assessment-2026-10-05/completeness-critique.md; archive/research/barrier-assessment-2026-10-05/final-assessment.md |  |
| 2607.10677 | From Self-Attention to Connection Laplacian | 5 | docs/reference/adr/0005-predictive-geometric-connection-memory.md; archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2609.15545 |  with M support). Induction is Carry, then Match, then Copy (Singh et al., arXiv:2404.07129; "The Token Before the Value Is the Key", arXiv:2609.15545 | 5 | archive/research/barrier-assessment-2026-10-05/completeness-critique.md; archive/research/barrier-assessment-2026-10-05/final-assessment.md |  |
| 1511.06464 | ition encoding that beats RoPE [LITERATURE arXiv 2505.16381, abstract]; LRU [LITERATURE arXiv 2303.06349, abstract]; uRNN [LITERATURE arXiv 1511.06464 | 4 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/handoff/cloud-20260928/sandbox/reports/physics.md |  |
| 1711.03953 | Breaking the Softmax Bottleneck | 4 | archive/integration/geometric-computation-review-2026-09-21.md; archive/integration/prefix-pilot-review-2026-09-20.md |  |
| 1806.04418 | al Layers for PDE modeling (Brandstetter et al., ICLR 2023, arXiv:2209.04934) . Quaternion RNNs / QCNNs (Parcollet et al., ICLR 2019, arXiv:1806.04418 | 4 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/language-transport-plan-2026-09-24.md |  |
| 1902.08153 | Learned Step Size Quantization | 4 | archive/integration/contextual-emission-review-2026-09-21.md; archive/integration/deepseek-consistent-emission-step-2026-09-21.md |  |
| 2009.14794 | timation, 1986. Harris 1954. Plate 1995. Krotov and Hopfield, arXiv 1606.01164. Rahimi and Recht 2007. Choromanski et al., Performer, arXiv 2009.14794 | 4 | docs/program/READ-MATH.md; docs/reference/adr/0005-predictive-geometric-connection-memory.md |  |
| 2106.05268 | VSA framework, §§III–IV and VI-A | 4 | archive/integration/geometric-attention-mechanism-synthesis-2026-09-20.md; archive/integration/geometric-attention-research-2026-09/attention-and-learning.md |  |
| 2107.06506 | "Update O2 citation_lock URL to arXiv:2107.06506 (or justify 2108.00890 with e | 4 | projects/riemann-lean/code/a2_infinite_tail_lemma_skeleton.py; projects/riemann-lean/code/build_equation_citation_map.py |  |
| 2210.08277 | Deep Differentiable Logic Gate Networks (Petersen et al., NeurIPS 2022, arXiv:2210.08277) : each neuron is a soft mixt | 4 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2309.16354 | [P3] Lingle, Transformer-VQ , ICLR 2024, arXiv:2309.16354v2, . Quantized keys and cachi | 4 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE.md; archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_SYNTHESIS.md |  |
| 2401.17377 | - (S) longest suffix (an ∞-gram over TRAIN; Liu et al. 2024, arXiv:2401.17377). At each row: | 4 | docs/harness/prep/one-model-end-to-end-protocol-2026-10-29.md; docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2402.04396 | - Relevant precedents. TurboQuant stores the norm separately rather than discarding it, so "preserving the radius" is not itself new [ The E8 lattice  | 4 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2407.04620 | ule updated at test time by gradient steps ("surprise"), scaled beyond 2M tokens in needle tasks [BK] . TTT layers (Sun et al., 2024, arXiv:2407.04620 | 4 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/fourth-lab-geometric-attention-2026-09-26.md |  |
| 2411.12537 | - Expressivity. 2I (verified group of order 120, minimum angle 36°) is non-solvable, so its word problem is NC¹-complete (Barrington). Diagonal/comple | 4 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2506.04761 | ith carry-merge rules (F_{k−1} + F_{k−2} = F_k), each amortised O(1). They are offered only against a matched binary/Fenwick control, arXiv:2506.04761 | 4 | archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md; archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2509.22284 | 2.18668; Repeat After Me arXiv:2402.01032; RNNs are not Transformers (Yet) arXiv:2402.18510; induction heads arXiv:2209.11895; PD-SSM arXiv:2509.22284 | 4 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md; archive/integration/geometric-query-review-2026-09-20.md |  |
| 1111.4452 | Plan–Vershynin §§1.1–1.5 | 3 | archive/integration/geometric-attention-research-2026-09/README.md; archive/integration/geometric-attention-research-2026-09/math-sources.json |  |
| 1308.3432 | straight-through estimator discussion | 3 | archive/history/github-archive-2026-10-15/json/issues/820.json; archive/history/github-archive-2026-10-15/markdown/0820-roadmap-uor-r4-grounded-memory-language-reasoning-coding-eff.md |  |
| 1410.5401 | Neural Turing Machines, §3 | 3 | archive/integration/geometric-attention-research-2026-09/attention-and-learning.md; archive/integration/geometric-attention-research-2026-09/attention-sources.json |  |
| 1503.02531 | Hinton, Vinyals and Dean (2015) | 3 | archive/integration/geometric-address-mechanism-2026-10-01.md; archive/integration/geometric-span-actions-2026-10-01.md |  |
| 1506.05254 | Gradient Estimation Using Stochastic Computation Graphs | 3 | archive/native_geometric_addressed_attention_spec_973.md; archive/native_geometric_addressed_attention_stability_973.md |  |
| 1602.02830 | 1602.02830 | 3 | archive/evidence/quantized-recurrent-result-2026-09-25.json; archive/mechanisms/ternary-xor-arithmetic-2026-10-20.md |  |
| 1612.04426 | //! Grave, Joulin and Usunier (2016, arXiv 1612.04426) mix a model's next-token | 3 | crates/uor-r4-training/src/cache_memory.rs; archive/integration/cold-context-review-2026-09-19.md | yes |
| 1705.08039 | Poincaré embeddings (Nickel & Kiela, NeurIPS 2017, arXiv:1705.08039) : hyperbolic embeddings reco | 3 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 1711.00937 | VQ-VAE | 3 | archive/integration/geometric-attention-research-2026-09/README.md; archive/integration/geometric-attention-research-2026-09/attention-and-learning.md |  |
| 1805.09786 | Hyperbolic Attention Networks | 3 | archive/history/github-archive-2026-10-15/json/issues/820.json; archive/history/github-archive-2026-10-15/markdown/0820-roadmap-uor-r4-grounded-memory-language-reasoning-coding-eff.md |  |
| 1810.02245 | semantic-role span selection | 3 | archive/integration/contextual-text-roles-review-2026-09-22.md; archive/integration/deepseek-structured-argument-binding-step-2026-09-22.md |  |
| 1904.09751 | erature: kNN-LM in generation arXiv:2305.14625; RETRO arXiv:2112.04426; Engram arXiv:2601.07372; RAVEN arXiv:2111.09509; degeneration arXiv:1904.09751 | 3 | docs/roadmap/items/one-model-end-to-end.md; docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 1906.01563 | Greydanus et al. | 3 | archive/integration/hamilton-vector-interpretation-2026-09-23.md; archive/integration/principal-attention-mathematics-2026-09-24.md |  |
| 1906.04393 | Tay et al. quaternion attention, ACL 2019 | 3 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/principal-attention-computer-science-2026-09-24.md |  |
| 1911.04654 | Norm-Explicit Quantization, arXiv:1911.04654v2 Magnitude and directional e | 3 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE.md; archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE2.md |  |
| 2001.04451 | - Hamming and hashing attention: Reformer arXiv:2001.04451; HashAttention arXiv:2412.144 | 3 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md; archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md |  |
| 2104.13478 | Geometric Deep Learning | 3 | docs/reference/adr/0005-predictive-geometric-connection-memory.md; archive/multi_resonance_attention_sieve_audit_973.md |  |
| 2301.10352 | neural networks", Neural Computation 2018 [BK] ). "Capacity Analysis of Vector Symbolic Architectures" (Clarkson, Ubaru & Yang, 2023, arXiv:2301.10352 | 3 | archive/integration/geometric-address-mechanism-2026-10-01.md; archive/integration/principal-attention-computer-science-2026-09-24.md |  |
| 2302.10866 | Hyena (Poli et al., 2023, arXiv:2302.10866) : long implicit convolutions | 3 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2307.08621 | Retentive Network | 3 | docs/reference/adr/0005-predictive-geometric-connection-memory.md; archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2402.19427 | - Recall needs state that grows with content. Associative recall explains 82% of the gap between gated convolutions and attention. Gated convolutions  | 3 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/integration/geometric-stack-cycle4-2026-09-27.md |  |
| 2405.06394 | erarchical and multiscale memory. Infini-attention (arXiv:2404.07143) adds compressive memory beside local attention. Memory Mosaics (arXiv:2405.06394 | 3 | archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md; archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2502.02617 | ir block rotations appeared in March 2026 (IsoQuant). The owner's idea is therefore not a novel contribution. [LITERATURE arXiv 2504.19874, 2502.02617 | 3 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/handoff/cloud-20260928/sandbox/reports/math.md |  |
| 2510.00258 | - Hybrid literature agrees that attention must be forced to do recall (arXiv 2603.08859, 2510.00258, 2609.04434). | 3 | docs/plans/2026-09-29-path-to-chat.md; archive/history/github-archive-2026-10-15/json/issues/820.json |  |
| 2511.11665 | r map: it is a small matrix product, and quaternion layers are weight-shared real matmuls. Clifford Algebraic Rotor Embeddings (2025, arXiv:2511.11665 | 3 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2603.08859 | - Hybrid literature agrees that attention must be forced to do recall (arXiv 2603.08859, 2510.00258, 2609.04434). | 3 | docs/plans/2026-09-29-path-to-chat.md; archive/history/github-archive-2026-10-15/json/issues/820.json |  |
| 2603.15569 | e SSM/attention duality (structured state-space duality) and is 2-8x faster than Mamba-1 kernels [BK] . Mamba-3 (Lahoti et al., 2026, arXiv:2603.15569 | 3 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2605.07755 | "Rethinking State Tracking in Recurrent Models Through Error Control Dynamics" | 3 | archive/integration/frozen-prior-review-2026-09-20.md; archive/integration/ordered-prefix-review-2026-09-20.md |  |
| 2607.07724 |  table. Minkowski-product ranking needs no arcosh; no exponentials. k=1 is the pointer. Arms: k∈{1,7,16,64}, adaptive k at near-ties (arXiv 2607.07724 | 3 | docs/plans/2026-09-29-path-to-chat.md; archive/history/github-archive-2026-10-15/json/issues/1512.json |  |
| 2607.12789 | [P8] van den Dool et al., AVQ-Attention , arXiv:2607.12789v1, . Allocates finer codebook | 3 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE.md; archive/evidence/external-codex-audit-2026-09-28/packet/RESEARCH_DECISION.md |  |
| 2609.04434 | - Hybrid literature agrees that attention must be forced to do recall (arXiv 2603.08859, 2510.00258, 2609.04434). | 3 | docs/plans/2026-09-29-path-to-chat.md; archive/history/github-archive-2026-10-15/json/issues/820.json |  |
| 2609.13144 | Type Diversity | 3 | archive/integration/deepseek-contextual-text-roles-step-2026-09-22.md; archive/integration/deepseek-structured-argument-binding-step-2026-09-22.md |  |
| 2611.09501 | e-means → Codebook trainer. e-means (arXiv 2611.09501) is a mini-batch k-means with | 3 | docs/reference/adr/0007-stage-interfaces-for-end-to-end-integration.md; docs/loop/tasks/one-model-end-to-end/codex-31/REPORT.md |  |
| 1009.5764 | Kurkoski, §§II–III, E8 coding and bounded noise model | 2 | archive/integration/geometric-attention-research-2026-09/math-sources.json; archive/integration/geometric-attention-research-2026-09/mathematical-foundations.md |  |
| 1011.5200 | - Hash buckets. The hash table uses simple tabulation hashing (Pătraşcu–Thorup, arXiv:1011.5200): h(x) = T0[x0] ⊕ T1[x1] ⊕ T2[ | 2 | archive/research/barrier-assessment-2026-10-05/final-assessment.md; archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md |  |
| 1102.0075 | Singer–Wu §§2–3, equations 2.4 and 3.4 | 2 | archive/integration/geometric-attention-research-2026-09/math-sources.json; archive/integration/geometric-attention-research-2026-09/mathematical-foundations.md |  |
| 1503.08895 | End-to-End Memory Networks | 2 | archive/native_geometric_hamming_refinement_973.md; archive/research/external-2026-10-04-memory-defects-sota.md |  |
| 1511.00363 | - BinaryConnect — arXiv 1511.00363 (NOT 1511.9030; that ID resol | 2 | archive/mechanisms/ternary-xor-arithmetic-2026-10-20.md; archive/mechanisms/ternary-xor-evidence-factsheet.md |  |
| 1511.06279 | Neural Programmer-Interpreters | 2 | archive/integration/consumed-geometric-state-review-2026-09-22.md; archive/integration/deepseek-observed-computation-lifecycle-step-2026-09-22.md |  |
| 1603.04805 | Dechant, §§3–4 | 2 | archive/integration/geometric-attention-research-2026-09/math-sources.json; archive/integration/geometric-attention-research-2026-09/mathematical-foundations.md |  |
| 1603.05279 | 1603.05279 | 2 | archive/mechanisms/ternary-xor-arithmetic-2026-10-20.md; archive/mechanisms/ternary-xor-evidence-factsheet.md |  |
| 1605.04711 | HTML §2.1, Tables 2–3 | 2 | archive/mechanisms/ternary-xor-arithmetic-2026-10-20.md; archive/mechanisms/ternary-xor-evidence-factsheet.md |  |
| 1611.01144 | Gumbel-Softmax §§2.2–3 | 2 | archive/integration/geometric-attention-research-2026-09/attention-and-learning.md; archive/integration/geometric-attention-research-2026-09/attention-sources.json |  |
| 1612.01064 | No. Two targeted searches for "XOR-based" ternary weight network and ternary weight network popcount/XNOR bitwise returned no paper that brands a tern | 2 | archive/mechanisms/ternary-xor-arithmetic-2026-10-20.md; archive/mechanisms/ternary-xor-evidence-factsheet.md |  |
| 1702.01373 | Zhao–Song §2.2, theorem 1 and proof | 2 | archive/integration/geometric-attention-research-2026-09/math-sources.json; archive/integration/geometric-attention-research-2026-09/mathematical-foundations.md |  |
| 1902.04615 | arXiv:1902.04615 | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 1912.00853 | source_url_lock : source_url = " | 2 | projects/riemann-lean/code/formal/lean/PrimeRiemannBridgeConcretePackInstantiation.lean; projects/riemann-lean/code/formal/lean/PrimeRiemannBridgeSchlagePuchta2019ImportedInstance.lean |  |
| 1912.13200 | HTML §3.1 | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/mechanisms/ternary-xor-evidence-factsheet.md |  |
| 2001.08361 | arXiv:2001.08361 | 2 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2003.05997 | , Kaiser & Levskaya, "Reformer: The Efficient Transformer", arXiv:2001.04451, which takes argmax over [xR; −xR]. Routing Transformer (arXiv:2003.05997 | 2 | archive/handoff/cloud-20260928/sandbox/lab/reports/exp2.md; archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md |  |
| 2004.10568 | AdaRound | 2 | archive/integration/deepseek-head-projection-step-2026-09-20.md; archive/integration/readout-result-review-2026-09-20.md |  |
| 2005.02996 | Bondarenko–Radchenko–Seip paper, introduction equation 1.1 | 2 | archive/integration/geometric-attention-research-2026-09/math-sources.json; archive/integration/geometric-attention-research-2026-09/mathematical-foundations.md |  |
| 2006.11477 | wav2vec 2.0 | 2 | archive/integration/integrated-attention-a2-plan-2026-09-24.md; archive/integration/integrated-attention-a2-result-2026-09-24.md |  |
| 2102.11174 | 2102.11174 | 2 | archive/integration/takeover-review-2026-09-19.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2104.07012 | 2104.07012 | 2 | docs/loop/tasks/in-space-trunk-to-text/claude-146/RESEARCH.md; docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2104.09864 | RoPE (Su et al., 2021, arXiv:2104.09864) : position n acts on 2-D sub | 2 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2109.08668 | - Primer, arXiv:2109.08668, depthwise conv after the Q/K | 2 | archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md; archive/research/barrier-assessment-2026-10-05/surveys/math.md |  |
| 2111.09509 | SMENT.md), with its outside literature: kNN-LM in generation arXiv:2305.14625; RETRO arXiv:2112.04426; Engram arXiv:2601.07372; RAVEN arXiv:2111.09509 | 2 | docs/roadmap/items/one-model-end-to-end.md; docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2204.10245 | SpaceE | 2 | archive/integration/deepseek-consumed-geometric-state-step-2026-09-22.md; archive/integration/grounded-session-review-2026-09-21.md |  |
| 2207.00729 | ransformers are (roughly) TC0. Merrill & Sabharwal, "The Parallelism Tradeoff: Limitations of Log-Precision Transformers" (TACL 2023, arXiv:2207.00729 | 2 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2209.04934 | n-body, arterial wall-shear-stress and robotics tasks [BK] . Clifford Neural Layers for PDE modeling (Brandstetter et al., ICLR 2023, arXiv:2209.04934 | 2 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2210.10749 | 023) tightens this to first-order logic with majority quantifiers. Liu et al., "Transformers Learn Shortcuts to Automata" (ICLR 2023, arXiv:2210.10749 | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2303.06349 | tract]; PaTH, a data-dependent Householder position encoding that beats RoPE [LITERATURE arXiv 2505.16381, abstract]; LRU [LITERATURE arXiv 2303.06349 | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/research/barrier-assessment-2026-10-05/surveys/active.md |  |
| 2303.09937 | Dixit–Maji–Vatwani, introduction equations 1.1–1.6 | 2 | archive/integration/geometric-attention-research-2026-09/math-sources.json; archive/integration/geometric-attention-research-2026-09/mathematical-foundations.md |  |
| 2305.11141 | arXiv:2305.11141 | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2305.14625 | - [The assessment](../../loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md), with its outside literature: kNN-LM in generation arXiv:2305.14625;  | 2 | docs/roadmap/items/one-model-end-to-end.md; docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2306.08543 | - MiniLLM: reverse-KL, on-policy distillation reduces exposure bias for students from 120M to 13B [ | 2 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2307.06586 | murmurations result | 2 | docs/mechanisms/route-read.md; archive/mechanisms/invariant-addressed-read.md |  |
| 2309.04082 |  change; a head is genuinely hyperbolic only near t ~ 1 . Per-head learnable curvature with an exact Euclidean limit is known (FPS-T, arXiv 2309.04082 | 2 | crates/uor-r4-training/README.md; crates/uor-r4-training/src/kappa_llama.rs | yes |
| 2310.07746 | arXiv 2310.07746 | 2 | archive/history/github-archive-2026-10-15/json/issues/2032.json; archive/history/github-archive-2026-10-15/markdown/2032-m4-one-served-model-the-chosen-model-through-d11-integer-ser.md |  |
| 2310.07923 | 1) gives the programming-language view. Merrill & Sabharwal, "The Expressive Power of Transformers with Chain of Thought" (ICLR 2024, arXiv:2310.07923 | 2 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2310.11453 | t a wall-socket measurement [BK] . The predecessor "BitNet: Scaling 1-bit Transformers for Large Language Models" (Wang et al., 2023, arXiv:2310.11453 | 2 | archive/handoff/cloud-20260928/sandbox/reports/physics.md; archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2401.12973 | 06.02528. Bricken and Pehlevan, Attention Approximates Sparse Distributed Memory, 2111.05498. Akyurek et al., In-Context Language Learning, 2401.12973 | 2 | docs/program/READ-SURVEY.md; archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md |  |
| 2402.14905 | - Evidence against: in MobileLLM, KD slowed training 2.6–3.2× and gave comparable or worse accuracy than label-based training [ | 2 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2404.05405 | Knowledge capacity. Allen-Zhu & Li, "Physics of Language Models Part 3.3" (2024, arXiv:2404.05405): controlled synthetic-biogra | 2 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/integration/review-2026-09-16/09-factcheck.md |  |
| 2404.07904 | //! Linear attention (Katharopoulos et al.; RWKV, arXiv:2305.13048; HGRN2, arXiv:2404.07904), with | 2 | crates/uor-r4-core/src/native_geometric/learner/lowbit_attention.rs; archive/integration/geometric-core-architecture-2026-09-19.md | yes |
| 2405.04517 | xLSTM (Beck et al., 2024, arXiv:2405.04517) and xLSTM Scaling Laws (Beck | 2 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2406.03482 | ations appeared in March 2026 (IsoQuant). The owner's idea is therefore not a novel contribution. [LITERATURE arXiv 2504.19874, 2502.02617, 2406.03482 | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/handoff/cloud-20260928/sandbox/reports/quant.md |  |
| 2406.05981 | ShiftAddLLM (You et al., 2024, arXiv:2406.05981). Post-training reparameteriz | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2406.11235 | arXiv:2406.11235 | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2410.04010 | hierarchies with far fewer dimensions than Euclidean ones [BK] . Hyperbolic LMs: Hyperbolic Fine-Tuning / HypLoRA (Yale et al., 2024, arXiv:2410.04010 | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2410.06205 | 's benefit is relative-position structure and long-range decay, not any particular frequency schedule; "Round and Round We Go" (2024, arXiv:2410.06205 | 2 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2410.10254 | - Cross-architecture conversion: MOHAWK distilled Phi-1.5 into Mamba-2 with 3B tokens, under 1% of the teacher's data [ LoLCATs linearized Llama-3-8B  | 2 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/integration/geometric-chat-direction-2026-10-03.md |  |
| 2411.04732 | ST ~98% with a network of ~50k gates and 1M images/s on CPU [BK] . Convolutional DLGNs / LogicTreeNet (Petersen et al., NeurIPS 2024, arXiv:2411.04732 | 2 | archive/integration/geometric-attention-research-2026-09/README.md; archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2412.04787 | arXiv:2412.04787 | 2 | archive/mechanisms/ternary-xor-arithmetic-2026-10-20.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2502.01770 | - Hamming and hashing attention: Reformer arXiv:2001.04451; HashAttention arXiv:2412.14468; Hamming Attention Distillation arXiv:2502.01770; BiBERT ar | 2 | docs/loop/tasks/in-space-trunk-to-text/claude-146/RESEARCH.md; docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2502.02737 | 1. Use more of the already-distilled data. TinyStories is GPT-3.5/4-generated, and only 30M–150M tokens of it have been used. Add open curated corpora | 2 | archive/handoff/cloud-20260928/sandbox/reports/arch.md; archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2502.05317 | arXiv:2502.05317 | 2 | archive/handoff/cloud-20260928/sandbox/lab/reports/sys2.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2502.11880 | kernels (T-MAC arXiv:2407.00088: 4× / 60–70 % energy; bitnet.cpp arXiv:2502.11880: 6.25× vs FP16); on GPUs, | 2 | archive/handoff/cloud-20260928/sandbox/lab/reports/sys2.md; archive/labs/kimi-direction-2026-10-12/README.md |  |
| 2506.07405 | RiemannFormer | 2 | docs/reference/adr/0005-predictive-geometric-connection-memory.md; archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2508.06097 | Recurrent DLGNs (Bührer, Plesner, Aczel, Wattenhofer, ETH, 2025, arXiv:2508.06097) is the only sequence-to-sequ | 2 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/integration/review-2026-09-16/09-factcheck.md |  |
| 2508.19029 | - Revisiting AR , arXiv:2508.19029 [measured]: recurrent models  | 2 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md; archive/research/barrier-assessment-2026-10-05/synthesis.md |  |
| 2509.25045 | c), "Attention as Binding" (2025, arXiv:2512.14709) reading transformer attention as VSA binding, and "Hyperdimensional Probe" (2025, arXiv:2509.25045 | 2 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2512.14709 | a complete vector-symbolic Lisp (2025, arXiv:2510.17889 and arXiv:2511.08767, with residue arithmetic), "Attention as Binding" (2025, arXiv:2512.14709 | 2 | archive/integration/review-2026-09-16/05-literature-brief.md; archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2512.18634 | 98 at step 400). External evidence says distance-diverse, accuracy-gated curricula raise lock-in from 1/10 to 7/10 seeds (arXiv:2609.16183, 2512.18634 | 2 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md; archive/research/barrier-assessment-2026-10-05/synthesis.md |  |
| 2602.01313 | EverMemBench, March 2026 revision | 2 | archive/integration/deepseek-consumed-geometric-state-step-2026-09-22.md; archive/integration/ordinary-form-binding-review-2026-09-22.md |  |
| 2602.03655 | Sequential Group Composition, ICML 2026, May 29 revision | 2 | archive/integration/deepseek-consumed-geometric-state-step-2026-09-22.md; archive/integration/scoped-memory-review-2026-09-22.md |  |
| 2602.03922 | - Online Vector Quantized Attention, Alonso/Figliolia/Millidge, arXiv2602.03922v3 (May14,2026): learns key an | 2 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE.md; archive/evidence/external-codex-audit-2026-09-28/packet/RESEARCH_DECISION.md |  |
| 2602.14814 | ERATURE arXiv 2507.05238, abstract]; U(d)-subgroup RNNs [LITERATURE arXiv 2602.18417, abstract]; state tracking from code [LITERATURE arXiv 2602.14814 | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/integration/geometric-query-review-2026-09-20.md |  |
| 2603.01959 | Diagonal SSM expressive limits, revised August 2026 | 2 | archive/integration/frozen-prior-review-2026-09-20.md; archive/integration/ordered-prefix-review-2026-09-20.md |  |
| 2603.05168 | orm; BitNet Distillation (2025, arXiv:2510.13998) fine-tunes off-the-shelf FP models (e.g., Qwen) into 1.58-bit; Sparse-BitNet (2026, arXiv:2603.05168 | 2 | archive/integration/prior-learning-review-2026-09-19.md; archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2604.26157 | 2604.26157 | 2 | archive/integration/observed-text-session-review-2026-09-22.md; archive/integration/ordinary-form-binding-review-2026-09-22.md |  |
| 2605.13262 | t them with Gegenbauer (spherical-harmonic) features up to degree L. That gives a linear recurrent state per head. Precedent: GM-Net (arXiv 2605.13262 | 2 | archive/history/github-archive-2026-10-15/json/issues/1515.json; archive/history/github-archive-2026-10-15/markdown/1515-lab-board-codex-geometric-integration-architecture-and-prote.md |  |
| 2605.24920 | Yamauchi et al. | 2 | archive/integration/causal-continuation-research-basis-2026-09-24.md; archive/integration/principal-attention-mathematics-2026-09-24.md |  |
| 2606.18089 | From Reasoning Traces to Reusable Modules, July 5 revision | 2 | archive/integration/deepseek-consumed-geometric-state-step-2026-09-22.md; archive/integration/scoped-memory-review-2026-09-22.md |  |
| 2607.02307 | 2607.02307 | 2 | archive/integration/deepseek-scoped-correction-memory-step-2026-09-22.md; archive/integration/ordinary-form-binding-review-2026-09-22.md |  |
| 2608.24469 | Low-Rank Ternary Adaptation | 2 | archive/integration/contextual-emission-review-2026-09-21.md; archive/integration/deepseek-consistent-emission-step-2026-09-21.md |  |
| 2608.26465 | Structural Identification, August 2026 | 2 | archive/integration/deepseek-shared-transition-continuation-step-2026-09-21.md; archive/integration/derived-state-decoder-review-2026-09-21.md |  |
| 2609.18966 | 6. The Automaton Underneath (arXiv 2609.18966): the additive input path bre | 2 | archive/handoff/cloud-20260928/sandbox/reports/lit.md; archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 1205.1451 | bra is the natural framework for root systems and Coxeter groups , arXiv:1602.06003, and the quaternionic root-system construction in arXiv:1205.1451. | 1 | archive/integration/hamilton-vector-interpretation-2026-09-23.md |  |
| 1205.3548 | Frye and Efthimiou, Spherical Harmonics in p Dimensions | 1 | archive/integration/structural-memory-hopf-direction-2026-09-20.md |  |
| 1206.4128 | Lechtenfeld and Popov, the six-sphere quotient | 1 | archive/integration/structural-memory-hopf-direction-2026-09-20.md |  |
| 1310.4150 | (Kliuchnikov–Bocharov–Svore 2013, arXiv 1310.4150). | 1 | archive/handoff/cloud-20260928/sandbox/draft/theory.md |  |
| 1409.0473 | attention paper | 1 | archive/integration/model-direction-2026-09.md |  |
| 1410.3916 | arXiv:1410.3916 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 1412.6568 | - Losses and decoding: large-margin LM arXiv:1808.08987; vMF loss arXiv:1812.04616; hubness arXiv:1412.6568; degeneration arXiv:1904.09751 | 1 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 1412.6980 | Adam's original algorithm | 1 | archive/integration/learning-contract-review-2026-09-19.md |  |
| 1509.02897 | - Cross-polytope LSH optimality (arXiv:1509.02897) assumes a random rotation an | 1 | archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md |  |
| 1510.03055 | ge-margin LM arXiv:1808.08987; vMF loss arXiv:1812.04616; hubness arXiv:1412.6568; degeneration arXiv:1904.09751; diversity objective arXiv:1510.03055 | 1 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 1511.08198 | tance Metric Learning, NIPS 2012. Wieting, Bansal, Gimpel and Livescu, Towards Universal Paraphrastic Sentence Embeddings, ICLR 2016, arXiv 1511.08198 | 1 | docs/program/READ-MATH.md |  |
| 1511.09030 | verified | 1 | archive/mechanisms/ternary-xor-evidence-factsheet.md |  |
| 1511.9030 | - BinaryConnect — arXiv 1511.00363 (NOT 1511.9030; that ID resolves to an unrela | 1 | archive/mechanisms/ternary-xor-evidence-factsheet.md |  |
| 1601.02569 | Wharton and Koch, Quaternions, Spinors and the Hopf Fibration | 1 | archive/integration/structural-memory-hopf-direction-2026-09-20.md |  |
| 1602.01528 | - Energy: on a CPU core, instruction and data-movement overheads dominate the ALU. Horowitz's 45nm numbers are: int32 add 0.1 pJ, multiply 3.1 pJ, 32K | 1 | archive/handoff/cloud-20260928/sandbox/reports/arch.md |  |
| 1602.02068 | lliamson 1995 and Charikar 2002 (random hyperplane rounding); Indyk and Motwani 1998 (LSH amplification); Martins and Astudillo 2016, arXiv 1602.02068 | 1 | docs/program/READ-MATH.md |  |
| 1602.06003 | /Hamiltonian research lead. Primary context: Dechant, Clifford algebra is the natural framework for root systems and Coxeter groups , arXiv:1602.06003 | 1 | archive/integration/hamilton-vector-interpretation-2026-09-23.md |  |
| 1605.05273 | arXiv:1605.05273 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 1606.01164 | , not fetched: Tsai et al. 2019, arXiv 1908.11775. Silverman, Density Estimation, 1986. Harris 1954. Plate 1995. Krotov and Hopfield, arXiv 1606.01164 | 1 | docs/program/READ-MATH.md |  |
| 1606.06160 | - DoReFa-Net — arXiv 1606.06160. 1-bit weights, 2-bit activat | 1 | archive/mechanisms/ternary-xor-evidence-factsheet.md |  |
| 1611.00035 | Full-Capacity Unitary Recurrent Neural Networks | 1 | archive/integration/geometric-event-native-2026-10-01.md |  |
| 1704.02106 | - Golden gates (Parzanchevski–Sarnak 2017, arXiv 1704.02106): icosahedral group C60 + inv | 1 | archive/handoff/cloud-20260928/sandbox/draft/theory.md |  |
| 1704.04368 | Pointer-Generator Networks | 1 | archive/integration/geometric-attention-mechanism-synthesis-2026-09-20.md |  |
| 1711.01068 | Compositional code learning | 1 | archive/integration/cold-context-review-2026-09-19.md |  |
| 1712.04604 | arXiv:1712.04604 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 1712.05877 |  Multiplication-free and integer: MatMul-free LM arXiv:2406.02528; BitNet b1.58 arXiv:2402.17764; Q-S5 arXiv:2406.09477; Jacob et al. arXiv:1712.05877 | 1 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 1803.00412 | RATURE doi 10.1109/72.377968, metadata/abstract]; sequence-indexing capacity of VSA-style RNNs with orthogonal recurrence [LITERATURE arXiv 1803.00412 | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 1804.01508 | Xiv:2501.19018; RbE arXiv:2407.09162; "Clusters are All You Need" (2026) arXiv:2606.19815. Granmo, O.-C. (2018). The Tsetlin Machine. arXiv:1804.01508 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 1805.04787 | Joint predicate/argument prediction | 1 | archive/integration/contextual-text-roles-review-2026-09-22.md |  |
| 1805.09112 | - Poincaré embeddings [LITERATURE arXiv 1705.08039, abstract] and hyperbolic neural networks [LITERATURE arXiv 1805.09112, abstract] are the foundatio | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 1805.10190 | Coucke et al. 2018, Snips Voice Platform (embedded SLU): < | 1 | archive/research/external-2026-10-04-memory-defects-sota.md |  |
| 1806.03822 | Authors' paper | 1 | docs/loop/tasks/written-state-count-model/codex-4329/archive/ATTRIBUTION.md |  |
| 1806.07789 | arXiv:1806.07789 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 1808.08987 | - Losses and decoding: large-margin LM arXiv:1808.08987; vMF loss arXiv:1812.04616; h | 1 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 1810.10999 | - Evidence: no-forgetting reversible RNNs fail even vanilla-RNN-level PTB language modelling [LITERATURE arXiv 1810.10999]. | 1 | archive/handoff/cloud-20260928/sandbox/reports/physics.md |  |
| 1811.02566 | QLSTM primary paper, Table 1 | 1 | archive/lab-state-20261009/records/research-reviews/20260930-kimi/kimi-review-first-principles.md |  |
| 1812.04616 | - Losses and decoding: large-margin LM arXiv:1808.08987; vMF loss arXiv:1812.04616; hubness arXiv:1412.6568; deg | 1 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 1901.07718 | ity of VSA-style RNNs with orthogonal recurrence [LITERATURE arXiv 1803.00412, abstract]; phasor associative memory, TPAM [LITERATURE arXiv 1901.07718 | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 1901.11196 | accuracy as normal training with all available data." < | 1 | archive/research/external-2026-10-04-memory-defects-sota.md |  |
| 1902.10197 | arXiv:1902.10197 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 1902.10909 | Chen, Zhuo & Wang 2019, BERT for joint intent classification and slot filling: < | 1 | archive/research/external-2026-10-04-memory-defects-sota.md |  |
| 1904.00938 | LUTNet (Wang et al., 2019, arXiv:1904.00938) and LogicNets (Umuroglu et a | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 1905.03151 | Hooker, Mentch and Zhou | 1 | archive/integration/query-read-review-2026-09-20.md |  |
| 1905.05702 | dyk and Motwani 1998 (LSH amplification); Martins and Astudillo 2016, arXiv 1602.02068 (sparsemax); Peters, Niculae and Martins 2019, arXiv 1905.05702 | 1 | docs/program/READ-MATH.md |  |
| 1906.11684 | arXiv:1906.11684 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 1908.10396 | - [scann]( Accelerating Large-Scale Inference with Anisotropic Vector Quantization; task-score distortion rather than plain reconstruction. | 1 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_SYNTHESIS.md |  |
| 1908.11775 | From memory, not fetched: Tsai et al. 2019, arXiv 1908.11775. Silverman, Density Estimatio | 1 | docs/program/READ-MATH.md |  |
| 1911.05076 | inely hyperbolic only near t ~ 1 . Per-head learnable curvature with an exact Euclidean limit is known (FPS-T, arXiv 2309.04082; kappa-GCN, 1911.05076 | 1 | crates/uor-r4-training/README.md | yes |
| 2003.00822 | ar5iv 2003.00822 | 1 | archive/mechanisms/ternary-xor-evidence-factsheet.md |  |
| 2003.11458 | Kleyko, arXiv:2003.11458 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2004.03021 | LUTNet (Wang et al., 2019, arXiv:1904.00938) and LogicNets (Umuroglu et al., FPL 2020, arXiv:2004.03021) : map quantized neurons to K | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2004.12832 |  Recht 2007. Choromanski et al., Performer, arXiv 2009.14794. Kar and Karnick 2012. Pham and Pagh 2013. Khattab and Zaharia, ColBERT, arXiv 2004.12832 | 1 | docs/program/READ-MATH.md |  |
| 2005.10956 | [NagE]( use quaternionic/noncommutative | 1 | archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2006.08381 | DreamCoder | 1 | archive/lab-state-20261009/records/research-reviews/20260930-skrit-bit/assessment.md |  |
| 2010.00951 | - Oscillatory recurrences coRNN [LITERATURE arXiv 2010.00951] and LinOSS [LITERATURE arXiv | 1 | archive/handoff/cloud-20260928/sandbox/reports/physics.md |  |
| 2010.00977 | - Group Equivariant Stand-Alone Self-Attention for Vision, Romero/Cordonnier, ICLR2021: mathematical symmetry in attention is established prior art; i | 1 | archive/evidence/external-codex-audit-2026-09-28/packet/RESEARCH_DECISION.md |  |
| 2010.04838 | Rao-Blackwellized straight-through Gumbel-Softmax | 1 | archive/integration/geometric-attention-session-2026-10-02.md |  |
| 2011.07831 | Learning Associative Inference Using Fast Weight Memory | 1 | archive/integration/read-conditioned-review-2026-09-21.md |  |
| 2012.10885 | LieTransformer | 1 | archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2012.14913 | Geva et al. | 1 | archive/integration/geometric-address-mechanism-2026-10-01.md |  |
| 2101.01321 | - The honest discriminator nobody has built: an integer-only softmax (I-BERT, arXiv:2101.01321 — polynomial | 1 | archive/labs/kimi-direction-2026-10-12/README.md |  |
| 2101.03464 | SPAGAN | 1 | archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2101.03961 | - Cites: arXiv:2101.03961 (Switch Transformers) and arX | 1 | archive/integration/review-2026-09-16/06-external-corpus.md |  |
| 2102.08597 |  PHM layers learn the multiplication rule and include the Hamilton product as a special case, using 1/n of the parameters [LITERATURE arXiv 2102.08597 | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2103.07817 | Dechant's primary paper, section 7 | 1 | archive/labs/spiralcore-attention-assessment-2026-10-14/README.md |  |
| 2104.06901 | are classification-only: sentiment, text classification, word-sense disambiguation, and TM-based word embeddings (Yadav et al., 2021, arXiv:2104.06901 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2105.14103 | 2105.14103 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2105.14202 | convolution layer". Accuracy cost vs a full-precision baseline is not stated in the fetched sections → the delta is UNVERIFIED here ( arXiv:2105.14202 | 1 | archive/mechanisms/ternary-xor-evidence-factsheet.md |  |
| 2106.06981 | ntion, precision, positional encodings, intermediate steps). RASP / "Thinking Like Transformers" (Weiss, Goldberg & Yahav, ICML 2021, arXiv:2106.06981 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2106.16213 | arXiv:2106.16213 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2107.05407 | PonderNet | 1 | archive/integration/grounded-session-review-2026-09-21.md |  |
| 2107.06499 | - Evaluation and scale: RAVEN arXiv:2111.09509; deduplication arXiv:2107.06499; TinyStories arXiv:2305.07759 | 1 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2108.00890 | "Update O2 citation_lock URL to arXiv:2107.06506 (or justify 2108.00890 with equation-level evidence) | 1 | projects/riemann-lean/code/build_equation_citation_map.py |  |
| 2108.05774 | - [HopfE]( and | 1 | archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2108.12409 | age_h is a learned bias per head and distance. It starts at ALiBi slopes 2^(-8(h+1)/6) , from 0.40 to 0.0039 per token ( Literature , arXiv 2108.12409 | 1 | archive/integration/geometric-stack-cycle4-2026-09-27.md |  |
| 2109.02157 | arXiv:2109.02157 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2110.05789 | RepCONC, arXiv:2110.05789v1 Joint representation and qu | 1 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE2.md |  |
| 2111.00396 | 2111.00396 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2111.06077 | 1995) [BK] ; Gayler's "VSA answer Jackendoff's challenges" (2003) coined the term VSA [BK] . Kleyko et al., two-part survey (2021/22, arXiv:2111.06077 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2111.09714 | Verified this session (search excerpts of the papers): Zeng et al., You Only Sample (Almost) Once, ICML 2021, arXiv 2111.09714. Norouzi, Fleet and Sal | 1 | docs/program/READ-MATH.md |  |
| 2112.15424 |  "VSA answer Jackendoff's challenges" (2003) coined the term VSA [BK] . Kleyko et al., two-part survey (2021/22, arXiv:2111.06077 and arXiv:2112.15424 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2201.11227 | Synchromesh | 1 | archive/lab-state-20261009/records/research-reviews/20260930-skrit-bit/assessment.md |  |
| 2202.04805 | ) gives formal bounds for four VSAs (including binary MAP-I); "Understanding HDC for parallel single-pass learning" (Yu et al., 2022, arXiv:2202.04805 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2202.05262 | Primary research supports these distinctions, not this proposed implementation: [ROME]( studies factual associations in model feed-forward computation | 1 | archive/integration/geometric-address-mechanism-2026-10-01.md |  |
| 2202.07646 | arXiv:2202.07646 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2203.04571 | g. Hersche et al., "A Neuro-vector-symbolic Architecture for Solving Raven's Progressive Matrices" (Nature Machine Intelligence 2023, arXiv:2203.04571 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2203.05740 | QDrop, Wei et al., ICLR 2022 | 1 | archive/integration/precision-factorial-review-2026-09-25.md |  |
| 2203.06390 | hashing attention: Reformer arXiv:2001.04451; HashAttention arXiv:2412.14468; Hamming Attention Distillation arXiv:2502.01770; BiBERT arXiv:2203.06390 | 1 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2205.05055 | keep natural in-context repetition (TinyStories names) in the mix, since bursty data is what drives in-context learning (Chan et al., arXiv:2205.05055 | 1 | archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md |  |
| 2205.10662 | [P4] Basu et al., Equivariant Mesh Attention Networks , TMLR 2022, arXiv:2205.10662v2, . Shows meaningful equivar | 1 | archive/evidence/external-codex-audit-2026-09-28/packet/RESEARCH_SYNTHESIS.md |  |
| 2212.01642 | Hopf construction | 1 | docs/loop/tasks/end-to-end-integration/codex-4307/COMPLEXITY.md |  |
| 2212.09410 | 2212.09410 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2301.00709 | ent, text classification, word-sense disambiguation, and TM-based word embeddings (Yadav et al., 2021, arXiv:2104.06901; TM Embedding arXiv:2301.00709 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2301.08243 | I-JEPA | 1 | archive/native_geometric_jepa_research_973.md |  |
| 2302.13939 | - SpikeGPT goes up to 216M parameters [LITERATURE arXiv 2302.13939, abstract]. | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2304.10618 | 2522x better than DiffLogicNet on the native LUT-6 size. Also competitive with XGBoost on tabular data. ULEEN (Susskind et al., 2023, arXiv:2304.10618 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2305.01625 | 2305.01625 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2305.09828 | 6. Initialisation (mimetic, Trockman & Kolter, arXiv:2305.09828). In suffix heads, W_q is ini | 1 | archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md |  |
| 2305.10429 | DoReMi | 1 | archive/integration/dialogue-prefix-learning-plan-2026-09-27.md |  |
| 2305.13300 | - Xie et al. 2024, Adaptive Chameleon or Stubborn Sloth (knowledge conflicts) — < | 1 | archive/research/external-2026-10-04-memory-defects-sota.md |  |
| 2305.16264 | arXiv:2305.16264 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2305.16300 | Landmark Attention , arXiv:2305.16300. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2306.00802 | Birth of a Transformer: A Memory Viewpoint , arXiv:2306.00802. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2306.06446 | ShiftAddViT, NeurIPS 2023 | 1 | archive/lab-state-20261009/records/research-reviews/20260930-kimi/kimi-review-literature-audit.md |  |
| 2306.08370 | arXiv:2306.08370 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2307.03172 | Lost in the Middle | 1 | docs/loop/tasks/written-state-count-model/codex-9/CLOSURE-PLAN.md |  |
| 2307.09288 | 2307.09288 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2307.15002 | arXiv:2307.15002 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2308.16692 | ID correction: QuIP is arXiv:2402.04396 , not 2308.16692 . Any internal note citing 23 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2309.06180 | PagedAttention's primary analysis | 1 | archive/labs/spiralcore-attention-assessment-2026-10-14/README.md |  |
| 2309.07364 | (Correction: the HRR-learning paper is [arXiv:2109.02157]( not 2309.07364 . 2309.07364 is Hodge-Aware C | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2309.08586 | 2309.08586 | 1 | docs/loop/tasks/in-space-trunk-to-text/claude-146/RESEARCH.md |  |
| 2309.09171 | L uses I found predict zeta zeros [LITERATURE arxiv.org/pdf/2312.01507, search excerpt] or link RH to a class of networks [LITERATURE arXiv 2309.09171 | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2309.10668 | arXiv:2309.10668 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2309.17453 | ointer-sentinel mixture [LITERATURE arXiv 1609.07843, abstract]. The learned NoRead slot is a relative of attention sinks [LITERATURE arXiv 2309.17453 | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2310.13257 | arXiv:2310.13257 | 1 | archive/handoff/cloud-20260928/sandbox/lab/exp/train2/td_readme.md |  |
| 2310.16158 | 2310.16158 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2310.18018 | 5. Leakage audits. Sainz et al., "NLP Evaluation in Trouble" (2023, arXiv:2310.18018) argues contamination must be | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2311.00208 | out of distribution. Strobl, Merrill, Weiss, Chiang & Angluin, "What Formal Languages Can Transformers Express? A Survey" (TACL 2024, arXiv:2311.00208 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2311.08252 | REST (arXiv 2311.08252) Mean accepted length 1.96–2. | 1 | archive/handoff/cloud-20260928/sandbox/lab/reports/sys2.md |  |
| 2311.17323 | - RNS appears in hardware arithmetic (Mirage photonic accelerator) [LITERATURE arXiv 2311.17323, abstract]. | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2312.01507 | F6.5: Zeta zeros. The only ML uses I found predict zeta zeros [LITERATURE arxiv.org/pdf/2312.01507, search excerpt] or link RH t | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2312.06635 | 2312.06635 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2312.10523 |  in bits-per-byte (BPB), not token perplexity , so that tokenizer/vocabulary choices do not confound (Paloma, Magnusson et al., 2023, arXiv:2312.10523 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2401.02385 | - TinyLlama is 1.1B trained on 1T tokens [LITERATURE arXiv 2401.02385, abstract]. | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2402.10631 | BitDistiller | 1 | archive/integration/prefix-pilot-review-2026-09-20.md |  |
| 2402.18510 | xed-state models: Zoology arXiv:2312.04927; Based arXiv:2402.18668; Repeat After Me arXiv:2402.01032; RNNs are not Transformers (Yet) arXiv:2402.18510 | 1 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2403.14551 | arXiv:2403.14551 | 1 | archive/handoff/cloud-20260928/sandbox/lab/exp/train2/td_readme.md |  |
| 2404.05892 |  recognize all regular languages, exceeding TC0-bounded transformers under standard conjectures. Predecessors: Eagle/Finch (RWKV-5/6, arXiv:2404.05892 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2404.06654 | External work supplies ways to challenge these measurements. Vary where the relevant occurrence lies, cross retrieval with multi-hop tracing and aggre | 1 | docs/loop/tasks/written-state-count-model/codex-9/CLOSURE-PLAN.md |  |
| 2404.07129 | The barrier as I read it (H, with M support). Induction is Carry, then Match, then Copy (Singh et al., arXiv:2404.07129; "The Token Before the Value  | 1 | archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md |  |
| 2404.07143 | Hierarchical and multiscale memory. Infini-attention (arXiv:2404.07143) adds compressive memory besi | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2405.00332 |  "NLP Evaluation in Trouble" (2023, arXiv:2310.18018) argues contamination must be measured per benchmark; Zhang et al., GSM1k (2024, arXiv:2405.00332 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2405.14436 | ords at the time), with reasoning two orders of magnitude faster than symbolic search. Follow-ups: LARS-VSA for abstract rules (2024, arXiv:2405.14436 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2405.14591 | "Base of RoPE Bounds Context Length" | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2405.16727 | Altabaa and Lafferty, ICML 2025 | 1 | archive/integration/contextual-utility-review-2026-09-21.md |  |
| 2405.18392 | The tune NLL was still falling fast: 2.288→2.214 (quaternion) and 2.264→2.182 (ordinary) between 19.3M and 30M tokens [SOURCE joint-recurrent-result-2 | 1 | archive/handoff/cloud-20260928/sandbox/reports/arch.md |  |
| 2406.07887 | matched 8B hybrid study, 2024 | 1 | archive/integration/principal-attention-computer-science-2026-09-24.md |  |
| 2406.09477 | - Multiplication-free and integer: MatMul-free LM arXiv:2406.02528; BitNet b1.58 arXiv:2402.17764; Q-S5 arXiv:2406.09477; Jacob et al. arXiv:1712.0587 | 1 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2406.10322 | - LieRE learns dense skew-symmetric generators [LITERATURE arXiv 2406.10322, abstract]. | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2406.19146 | arXiv:2406.19146 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2407.01178 | ch from host memory. Fast-weight Product Key Memory (Sakana AI, 2026, arXiv:2601.00671) merges PKM with fast weights. Memory^3 (2024, arXiv:2407.01178 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2407.05483 | Just Read Twice , arXiv:2407.05483. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2407.09162 | rXiv:2104.06901 (AAAI 2021); TM Embedding arXiv:2301.00709; Omni TM-AE arXiv:2505.16386; multi-phase embeddings arXiv:2501.19018; RbE arXiv:2407.09162 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2407.12820 | outing Transformer (arXiv:2003.05997) supplies the commitment-loss clustering. PQ/ADC KV caches are established, for example PQCache (arXiv:2407.12820 | 1 | archive/research/barrier-assessment-2026-10-05/proposals-and-reviews.md |  |
| 2408.00118 | - Gemma-2 2B: distilled 67.7 versus 60.3 from scratch at 500B tokens [ | 1 | archive/handoff/cloud-20260928/sandbox/reports/arch.md |  |
| 2408.03617 | at about 20–33M parameters with about 15–25 tokens per parameter:\n - TinyStories (arXiv 2305.07759);\n - MiniMind, 26M;\n - TinyDialogues (2408.03617 | 1 | archive/history/github-archive-2026-10-15/json/issues/820.json |  |
| 2408.10189 | - Cross-architecture conversion: MOHAWK distilled Phi-1.5 into Mamba-2 with 3B tokens, under 1% of the teacher's data [ LoLCATs linearized Llama-3-8B  | 1 | archive/handoff/cloud-20260928/sandbox/reports/arch.md |  |
| 2408.14332 | e Embeddings, ICLR 2016, arXiv 1511.08198. Sanford, Hsu and Telgarsky, One-layer transformers fail to solve the induction heads task, arXiv 2408.14332 | 1 | docs/program/READ-MATH.md |  |
| 2408.16620 | - The Tsetlin and VSA language models I found are character-level or small sequence models, and none is competitive [LITERATURE arXiv 2408.16620; dl.a | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2409.04431 | attention (arXiv:2409.04431) matches softmax at 1B/7B but | 1 | archive/labs/kimi-direction-2026-10-12/README.md |  |
| 2409.10516 | - Real LLM attention has such a gap: RetrievalAttention measured that indexes built on keys must scan 30–50% ( L , arXiv 2409.10516). | 1 | archive/handoff/cloud-20260928/sandbox/lab/reports/exp2.md |  |
| 2409.19315 | - Analog in-memory attention [LITERATURE arXiv 2409.19315]: 6.1 nJ per token per head a | 1 | archive/handoff/cloud-20260928/sandbox/reports/physics.md |  |
| 2410.03943 | - Oscillatory recurrences coRNN [LITERATURE arXiv 2010.00951] and LinOSS [LITERATURE arXiv 2410.03943]: forced harmonic oscillators | 1 | archive/handoff/cloud-20260928/sandbox/reports/physics.md |  |
| 2410.11112 | Differentiable Weightless Neural Networks (Bacellar et al., ICML 2024, arXiv:2410.11112) : directly trained multi-lay | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2410.13821 | - Kuramoto / AKOrN [LITERATURE arXiv 2410.13821]: synchronisation binding; Su | 1 | archive/handoff/cloud-20260928/sandbox/reports/physics.md |  |
| 2410.16926 | - PVQ [LITERATURE arXiv 2410.16926] uses gain-shape with pyramid | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2411.01030 | - Birdie , arXiv:2411.01030 [measured]: reinforcement-lea | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2411.04975 | SuffixDecoding (arXiv 2411.04975) 6.3–7.8 accepted tokens per  | 1 | archive/handoff/cloud-20260928/sandbox/lab/reports/sys2.md |  |
| 2411.17525 | - HIGGS [LITERATURE arXiv 2411.17525]: | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2412.06538 | th total, not active, parameters [BK] . Corroborating: "Understanding Factual Recall in Transformers via Associative Memories" (2024, arXiv:2412.06538 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2412.14468 | - Hamming and hashing attention: Reformer arXiv:2001.04451; HashAttention arXiv:2412.14468; Hamming Attention Distillati | 1 | docs/loop/tasks/infra-loop-harness/claude-201/ASSESSMENT.md |  |
| 2412.15113 | Attention residual stream on values , arXiv:2412.15113. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2501.12352 | Test-time regression , arXiv:2501.12352. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2501.19018 | ddings (Yadav et al., 2021, arXiv:2104.06901; TM Embedding arXiv:2301.00709; Omni TM-AE arXiv:2505.16386; multi-phase word embeddings arXiv:2501.19018 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2502.00047 | HadamRNN | 1 | archive/integration/takeover-review-2026-09-19.md |  |
| 2502.00527 | - PolarQuant (Wu) [LITERATURE | 1 | archive/handoff/cloud-20260928/sandbox/reports/quant.md |  |
| 2502.08606 | - Distillation beats supervised pretraining when a teacher already exists and student compute is below a size-dependent threshold, which is the M1 reg | 1 | archive/handoff/cloud-20260928/sandbox/reports/arch.md |  |
| 2502.11089 | Native Sparse Attention (NSA) , arXiv:2502.11089, and MoBA , arXiv:2502.13189. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2502.11895 | Continual Quantization-Aware Pre-Training | 1 | archive/integration/prior-learning-review-2026-09-19.md |  |
| 2502.13189 | Native Sparse Attention (NSA) , arXiv:2502.11089, and MoBA , arXiv:2502.13189. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2503.01743 | h thinking/non-thinking modes; the report positions Qwen3-4B as roughly matching Qwen2.5-7B [BK] ). Phi-4-mini 3.8B (Microsoft, 2025, arXiv:2503.01743 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2504.03022 | arly in training and coincides with the emergence of in-context learning. Follow-ups: dual-route (token vs. concept) induction (2025, arXiv:2504.03022 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2504.18415 | BitNet v2 (2025, arXiv:2504.18415) pushes activations to native | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2505.09388 | Models. Qwen3-4B (Qwen3 Technical Report, 2025, arXiv:2505.09388; pretraining on ~36T tokens a | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2505.15105 | Mechanistic evaluation of Transformers and SSMs , arXiv:2505.15105. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2505.16386 | d-sense disambiguation, and TM-based word embeddings (Yadav et al., 2021, arXiv:2104.06901; TM Embedding arXiv:2301.00709; Omni TM-AE arXiv:2505.16386 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2505.21749 | Revisiting Bi-Linear State Transitions, NeurIPS2025 | 1 | archive/integration/relational-session-review-2026-09-21.md |  |
| 2505.23735 | ATLAS, 2025 | 1 | archive/integration/principal-attention-computer-science-2026-09-24.md |  |
| 2505.24832 | arXiv:2505.24832 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2506.03737 | - ComRoPE proves that commuting generators are needed for shift-consistency [LITERATURE arXiv 2506.03737, abstract]. | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2506.06398 | tors), "Alternative positional encoding functions" (2025, arXiv:2512.19323; other periodic bases), a wavelet/Legendre proposal (2025, arXiv:2506.06398 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2506.21734 | Hierarchical Reasoning Model (Wang et al., 2025, arXiv:2506.21734) and its critique. HRM (27M p | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2507.05238 | 464, abstract]; "Transformers learn shortcuts to automata" [LITERATURE arXiv 2210.10749, abstract]; adaptive unitary SSMs [LITERATURE arXiv 2507.05238 | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2507.17787 | ding (2025, arXiv:2509.05218) , HypRAG (2026, arXiv:2602.07739) and a survey, "Hyperbolic Deep Learning for Foundation Models" (2025, arXiv:2507.17787 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2508.01010 | "van der Put Neural Networks for Transparent Ultrametric Representation Learning" | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2508.19740 | Spotlight Attention, arXiv:2508.19740v4 Query/key asymmetry and ran | 1 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE2.md |  |
| 2509.05218 |  HELM: Hyperbolic LLMs via mixture-of-curvature experts (2025, arXiv:2505.24722) , HoPE: hyperbolic rotary positional encoding (2025, arXiv:2509.05218 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2510.02228 | xLSTM (Beck et al., 2024, arXiv:2405.04517) and xLSTM Scaling Laws (Beck et al., 2025, arXiv:2510.02228) : IsoFLOP and parametric fit | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2510.03250 | 29x fewer gates than prior efficient models; FPGA implementations at nanosecond-scale latency. Active 2025-26 line: Light DLGNs (ETH, arXiv:2510.03250 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2510.04871 | Tiny Recursive Model (Jolicoeur-Martineau, Samsung SAIL, 2025, arXiv:2510.04871) : a single 2-layer network,  | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2510.07710 | Hlawka's unconditional version was not retrieved). | 1 | archive/handoff/cloud-20260928/sandbox/reports/math.md |  |
| 2510.13998 | BitNet v2 (2025, arXiv:2504.18415) pushes activations to native 4-bit via a Hadamard transform; BitNet Distillation (2025, arXiv:2510.13998) fine-tune | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2510.16075 | //! formulation (arXiv 2510.16075) poses the per-weight round-u | 1 | xtask/src/qubo_codec.rs | yes |
| 2510.17889 | faster than symbolic search. Follow-ups: LARS-VSA for abstract rules (2024, arXiv:2405.14436), a complete vector-symbolic Lisp (2025, arXiv:2510.17889 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2510.26692 | Kimi Linear, 2025 | 1 | archive/integration/principal-attention-computer-science-2026-09-24.md |  |
| 2511.07885 | 6–2.3× more "intelligence per joule" than an M4 Max on identical models at batch size 1, and batching adds another 12–20× [LITERATURE arXiv 2511.07885 | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2511.08767 | search. Follow-ups: LARS-VSA for abstract rules (2024, arXiv:2405.14436), a complete vector-symbolic Lisp (2025, arXiv:2510.17889 and arXiv:2511.08767 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2511.09803 | Retrieval as a Decision | 1 | archive/integration/relational-learning-review-2026-09-21.md |  |
| 2511.11248 | - Follow-ups: Vec-LUT, arXiv:2512.06443, a vector LUT for parallel tokens with up to 4.2×; and T-MAN, arXiv:2511.11248. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2511.12340 | ient models; FPGA implementations at nanosecond-scale latency. Active 2025-26 line: Light DLGNs (ETH, arXiv:2510.03250), LILogic Net (arXiv:2511.12340 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2511.21513 | IntAttention | 1 | archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2512.06443 | - Follow-ups: Vec-LUT, arXiv:2512.06443, a vector LUT for parallel to | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2512.19323 | raic Positional Encodings (NeurIPS 2024; positions as orthogonal group operators), "Alternative positional encoding functions" (2025, arXiv:2512.19323 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2512.23145 | rics and quality numbers are NOT verified, and distillation from a float softmax teacher would fail §3.1/§3.2 for training. Related papers: 2512.23145 | 1 | docs/research/reviews/pi-review-2026-11-16/C-external.md |  |
| 2512.25060 | Moisescu-Pareja et al., December 2025 representation geometry | 1 | archive/integration/learning-contract-review-2026-09-19.md |  |
| 2601.00671 | query NIAH 84.2 to 97.0). Deterministic addressing allows prefetch from host memory. Fast-weight Product Key Memory (Sakana AI, 2026, arXiv:2601.00671 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2601.10155 | LOOKAT, arXiv:2601.10155v1 Explicit product-quantized  | 1 | archive/evidence/external-codex-audit-2026-09-28/packet/GEOMETRIC_ATTENTION_RESEARCH_NOTE2.md |  |
| 2602.04902 | Momentum Attention , arXiv:2602.04902. Preprint; abstract read. The | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2602.05230 | - [ZeroS]( motivates signed zero-sum contrast. | 1 | archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2602.07400 | surrogates (arXiv:2603.00302), fully trainable connections for LGNs and LUT networks (arXiv:2607.09399), BitLogic training framework (arXiv:2602.07400 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2602.07739 | -of-curvature experts (2025, arXiv:2505.24722) , HoPE: hyperbolic rotary positional encoding (2025, arXiv:2509.05218) , HypRAG (2026, arXiv:2602.07739 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2602.10195 | - Versor , arXiv:2602.10195: conformal-geometric-algebra  | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2602.12078 | 40.3%), ARC-AGI-2 7.8% (5.0%). Follow-ups: Probabilistic TRM (Mila, 2026, arXiv:2605.19943), TRM with Mamba-2/attention hybrid (2026, arXiv:2602.12078 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2602.12204 | Learning to Forget Attention, February 2026 preprint | 1 | archive/integration/contextual-utility-review-2026-09-21.md |  |
| 2602.15029 | .07805) generalize RoPE to rotor/group actions; "Symmetry in language statistics shapes the geometry of model representations" (2026, arXiv:2602.15029 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2602.16849 | He et al., February 2026 modular-addition dynamics | 1 | archive/integration/learning-contract-review-2026-09-19.md |  |
| 2602.18417 | LITERATURE arXiv 2210.10749, abstract]; adaptive unitary SSMs [LITERATURE arXiv 2507.05238, abstract]; U(d)-subgroup RNNs [LITERATURE arXiv 2602.18417 | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2602.20662 | TOM, a ternary read-only-memory accelerator (2026, arXiv:2602.20662); LUT-based accelerator gener | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2603.00302 | ond-scale latency. Active 2025-26 line: Light DLGNs (ETH, arXiv:2510.03250), LILogic Net (arXiv:2511.12340), ternary-gate surrogates (arXiv:2603.00302 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2603.05193 | Transducing Language Models (March2026) | 1 | archive/integration/grounded-lexical-realization-review-2026-09-22.md |  |
| 2603.07670 | - Du 2026, Memory for Autonomous LLM Agents (survey) — < | 1 | archive/research/external-2026-10-04-memory-defects-sota.md |  |
| 2603.08082 | ila, 2026, arXiv:2605.19943), TRM with Mamba-2/attention hybrid (2026, arXiv:2602.12078), Tiny Autoregressive Recursive Models (2026, arXiv:2603.08082 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2603.10145 | Lost in Backpropagation | 1 | archive/integration/read-conditioned-review-2026-09-21.md |  |
| 2603.11021 | 2. LLVQ / Leech (arXiv 2603.11021): shape-gain done properly; b | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2603.15590 | ongest and attributing it to state-tracking/memory-correction dynamics. "Effective Distillation to Hybrid xLSTM Architectures" (2026, arXiv:2603.15590 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2603.24186 | age with Bloom-filter RAM nodes); WiSARD (Aleksander et al., 1984) is the classic RAM-discriminator model [BK] . TsetlinWiSARD (2026, arXiv:2603.24186 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2603.27467 | - TurboAngle [LITERATURE arXiv 2603.27467, abstract] quantizes angles o | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2603.28430 |  2026 (IsoQuant). The owner's idea is therefore not a novel contribution. [LITERATURE arXiv 2504.19874, 2502.02617, 2406.03482, 2605.27646, 2603.28430 | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2603.29129 | arXiv:2603.29129 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2604.05217 | , arXiv:2512.19323; other periodic bases), a wavelet/Legendre proposal (2025, arXiv:2506.06398), and geometric analyses of PEs (2026, arXiv:2604.05217 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2604.06005 | ROTATE paper | 1 | archive/labs/spiralcore-attention-assessment-2026-10-14/README.md |  |
| 2604.07035 | 26 the community is already moving to Qwen3.5-4B (reported MMLU-Pro 79.1 [web]) and Gemma 4 E4B; a controlled 8,400-evaluation study (arXiv:2604.07035 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2604.11321 |  from a float softmax teacher would fail §3.1/§3.2 for training. Related papers: 2512.23145 (a reservoir variant of the MatMul-free LM) and 2604.11321 | 1 | docs/research/reviews/pi-review-2026-11-16/C-external.md |  |
| 2604.20913 | 026, arXiv:2608.03229); VitaLLM mixed-precision edge accelerator (2026, arXiv:2605.00320); FairyFuse fused ternary CPU kernels (2026, arXiv:2604.20913 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2604.21229 | EngramaBench, 2026 | 1 | docs/loop/tasks/written-state-count-model/codex-9/CLOSURE-PLAN.md |  |
| 2604.24827 | anding Factual Recall in Transformers via Associative Memories" (2024, arXiv:2412.06538) and "Incompressible Knowledge Probes" (2026, arXiv:2604.24827 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2604.25183 | TOM, a ternary read-only-memory accelerator (2026, arXiv:2602.20662); LUT-based accelerator generation for 1.58-bit inference (2026, arXiv:2604.25183) | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2605.00320 | LUT inference with signed-digit K/V caches for ternary LLMs (2026, arXiv:2608.03229); VitaLLM mixed-precision edge accelerator (2026, arXiv:2605.00320 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2605.05066 | "The Impossibility Triangle of Long-Context Modeling" , arXiv:2605.05066. Preprint; abstract read. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2605.06946 | Log-linear attention , arXiv:2506.04761, and adaptive decay , arXiv:2605.06946. | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2605.06997 | Echo, May 2026 | 1 | archive/integration/relational-reader-review-2026-09-20.md |  |
| 2605.11478 | [LITERATURE | 1 | archive/handoff/cloud-20260928/sandbox/reports/quant.md |  |
| 2605.13859 | 8. Softmax-free AND matmul-free at 1B, 2025-2026: the survey's "none" is CONTESTED. The abstract of BiSpikCLM (arXiv 2605.13859, Apr 2026) claims "the | 1 | docs/research/reviews/pi-review-2026-11-16/C-external.md |  |
| 2605.19943 | 7.4% (HRM 55.0%), Maze-Hard 85.3% (74.5%), ARC-AGI-1 44.6% (40.3%), ARC-AGI-2 7.8% (5.0%). Follow-ups: Probabilistic TRM (Mila, 2026, arXiv:2605.19943 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2605.20948 | Memory Grafting, May 2026 | 1 | archive/integration/cold-context-review-2026-09-19.md |  |
| 2605.24869 | Lngram, May 2026 | 1 | archive/integration/cold-context-review-2026-09-19.md |  |
| 2606.12059 | Pasqualetti and Guo, Attention by Synchronization in Coupled Oscillator Networks | 1 | archive/labs/spiralcore-native-attention-review-2026-10-14/README.md |  |
| 2606.12364 | rs on cross-entropy per compute, with the advantage growing with context length. "On Subquadratic Architectures" (Hartl et al., 2026, arXiv:2606.12364 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2606.18114 | Ternary Mamba, June 2026 | 1 | archive/integration/prefix-pilot-review-2026-09-20.md |  |
| 2606.19815 | dding arXiv:2301.00709; Omni TM-AE arXiv:2505.16386; multi-phase word embeddings arXiv:2501.19018; "Clusters are all you need", 2026, arXiv:2606.19815 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2606.20547 | Lie-Algebra Attention preprint | 1 | archive/integration/relational-learning-review-2026-09-21.md |  |
| 2606.23044 | - Prime Fourier Embeddings (2026) [LITERATURE arXiv 2606.23044, abstract] encode integers as | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2606.24948 | holographic-memory mechanistic study | 1 | archive/integration/read-conditioned-review-2026-09-21.md |  |
| 2606.24975 | Why Do Accumulated Transformations Extrapolate?, June 2026 | 1 | archive/integration/geometric-query-review-2026-09-20.md |  |
| 2606.26609 |  networks (arXiv:2607.09399), BitLogic training framework (arXiv:2602.07400), FPGN (arXiv:2607.08427), LogicIR for image restoration (arXiv:2606.26609 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2606.26650 | CAT-Q, June 2026 | 1 | archive/integration/prior-learning-review-2026-09-19.md |  |
| 2606.27472 | - Patel 2026, Supersede: Diagnosing and Training the Memory-Update Gap in LLM Agents — < | 1 | archive/research/external-2026-10-04-memory-defects-sota.md |  |
| 2607.01065 | - GSRQ (ICML 2026) [LITERATURE arXiv 2607.01065] applies gain-shape k-means i | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2607.02800 | rning. Follow-ups: dual-route (token vs. concept) induction (2025, arXiv:2504.03022) and "Induction Heads Interpolate N-Grams" (2026, arXiv:2607.02800 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2607.07066 | Multiplication Beyond Groups, July2026 | 1 | archive/integration/scoped-memory-review-2026-09-22.md |  |
| 2607.08427 | 302), fully trainable connections for LGNs and LUT networks (arXiv:2607.09399), BitLogic training framework (arXiv:2602.07400), FPGN (arXiv:2607.08427 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2607.09399 | ), LILogic Net (arXiv:2511.12340), ternary-gate surrogates (arXiv:2603.00302), fully trainable connections for LGNs and LUT networks (arXiv:2607.09399 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2607.10134 |  features. They are novel, but no literature suggests they help, and learned RoPE frequencies beat fixed ladders (LeRoPE) [LITERATURE arXiv 2607.10134 | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2607.20792 | Memoir, July 2026 | 1 | archive/integration/relational-reader-review-2026-09-20.md |  |
| 2607.24425 | Context Is King: How In-Context Specification Shapes Geometry, July2026 | 1 | archive/integration/relational-session-review-2026-09-21.md |  |
| 2608.01283 | Riemannian Attention Mechanisms | 1 | archive/corpus_induced_signed_transport_attention_plan_986.md |  |
| 2608.03229 | eneration for 1.58-bit inference (2026, arXiv:2604.25183); unified LUT inference with signed-digit K/V caches for ternary LLMs (2026, arXiv:2608.03229 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2608.07429 | - Zhou et al. 2026, TEPA: Revoking Stale Memories for Conflict-Robust Language Agents — < | 1 | archive/research/external-2026-10-04-memory-defects-sota.md |  |
| 2608.22354 | d conjectures. Predecessors: Eagle/Finch (RWKV-5/6, arXiv:2404.05892). Instability under extreme context is documented in SANE (2026, arXiv:2608.22354 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2608.27763 | Fast Weight Attention for Continual Learning, August 2026 | 1 | archive/integration/reader-confidence-review-2026-09-21.md |  |
| 2608.28667 | - GreenBench [LITERATURE arXiv 2608.28667] is weak . Its 0.41–0.47 W pa | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2609.10305 | F6.2: RiLM: geodesic decoding under 1M parameters (Sept 2026) [LITERATURE arXiv 2609.10305]. | 1 | archive/handoff/cloud-20260928/sandbox/reports/lit.md |  |
| 2609.16338 | Sparse-BitNet (2026, arXiv:2603.05168) combines N:M sparsity with ternary weights; "Breaking the 1.58-bit Barrier" (Intel, Sept 2026, arXiv:2609.16338 | 1 | archive/integration/review-2026-09-16/05-literature-brief.md |  |
| 2609.22101 | - Ghaffari et al. 2026, Context Poisoning as Extreme-Value Attention Interference — < | 1 | archive/research/external-2026-10-04-memory-defects-sota.md |  |
| 2609.24797 | Complex KDA , arXiv:2609.24797, and "The Automaton Underneat | 1 | archive/research/barrier-assessment-2026-10-05/surveys/literature.md |  |
| 2609.25501 | arXiv:2609.25501 | 1 | archive/research/external-literature-reconnaissance-2026-10.md |  |
| 2609.25802 | - Brösamle 2026, Latest Exact Match Attention — < | 1 | archive/research/external-2026-10-04-memory-defects-sota.md |  |
| 2609.29951 | Tracking States or Tracking Cosets? | 1 | archive/integration/geometric-event-native-2026-10-01.md |  |
| 2609.38021 | - Chanhnourack 2026, Auditable Long-Term Memory (deterministic retrieval chain) — < | 1 | archive/research/external-2026-10-04-memory-defects-sota.md |  |
