# 06 — Project history and outside research: what R4 should keep, pull, or leave

Prepared 2026-12-12. Read-only survey of 11 repositories, shallow-cloned (`--depth 50`) to `/home/user/src/e/`, cross-checked against `Casey-allard/R4` (`/home/user/src/r4`) and `UOR-Foundation/uor-r4` (`/home/user/src/a1/uor-r4`). Every figure below was read from a file in those trees; file paths are given so each can be checked. Nothing was built or run.

Notation: "uor-r4 already has it" means the product repo already records or vendors the item, so the pull is a re-sync or a formalisation, not new work.

---

## 1. Summary table

| Repo | What it is | Evidence quality | Already in uor-r4? | Pull into R4 | When |
|---|---|---|---|---|---|
| Casey-allard/prime-router | Python ancestor (May 2026): S³ session state, prime-factor retrieval, trigram generator plus Ollama Gemma voice | Working code and tests for the API. The research report's maths is uneven: the "collision avoidance theorem" does not follow | Yes: `archive/prime_router_geometric_context_evidence.md`, `archive/local_geometric_attention_969.md` | The context-carrier claim and its falsifier only | Done; close it out |
| Casey-allard/AI-Research | Mar–May 2026 monorepo: `ai-router` (173 staged increments), MUDBench, ramsey | Highest quality of the three. A real kill list with permuted controls and seeds. It records its own negative results | Partly: `archive/native_geometric_direction_review_973.md` re-audits INC-0171 | The negative-results ledger, the K^0.57 angular-occupancy law (as a fact about inputs, not a speedup), the kill-list method. MUDBench later, as an agent eval | Now (ledger) |
| Casey-allard/Prime-Analysis | July 2026 archive: Chebyshev ψ residual and Hilbert-phase program, 37 slide decks, simulations, a copy of the router code | The pipeline docs include proper nulls and report them. Most of the volume is NotebookLM-style summaries. `formal-math-lean/` holds Python, no `.lean` | Indexed: `projects/prime-analysis/INDEX.tsv` | The null results (zeta alignment, transport) into the ledger | Now (ledger) |
| afflom/rule30 | Lean 4 / LexLean formalisation of the Rule 30 Prize Problem 1 | Strong: kernel-checked, axioms limited to `{propext, Quot.sound}`, no choice. Problem 1 stated as **open** | No (2 incidental files) | The claim-register shape (`frontier.toml`), refuted-by-counterexample discipline, the autonomous "engine tick" loop | Later |
| Hologram-Technologies/Hologram | Browser-only AI IDE ("Holo Build"): LexLean-proved kernels, BLAKE3 content addressing. Has an **R4 kernel trial** | Code, CI, dated measurements on one machine. Test run in its README: 810/844 passed, 3 failed | Referenced through Foundry's vendor tree. The R4 trial (Dec 11) is not in uor-r4 | The R4 kernel lift plus SIMD128 differential test, κ-named saved states, the transformers.js drop-in, the Cursor and WebContainers parity method | **Now** |
| UOR-Foundation/foundry | Prism Foundry: the browser Studio that uor-r4's `web/studio/` vendors | Code, gates, performance tables | **Yes**: vendored at `ea917b8` (2026-11-21). Upstream is 25 commits ahead | Re-sync, mainly FA-96/97 (MCP agents through the Prism grant kernel) | Now (evaluate), then rebase |
| UOR-Foundation/mnist | ONNX zoo int8 MNIST CNN as one LexLean model, exported as certified Rust | Strong for correctness: matches onnxruntime on 10,000/10,000 images. Overflow is not proved. **132× slower** than onnxruntime | No | A template for certifying an integer kernel and its requantization. A cheap smoke eval for sign-key or Hamming classifiers | Later |
| UOR-Foundation/f1 | Lean programme toward Spec ℤ ×_{F₁} Spec ℤ with a Hodge-index pairing. States plainly that RH is open | Honest: 770 `.lean` files, no Mathlib, `honesty_audit.sh` restricts axioms. The crux is encoded `none` | Many "F1" string hits, none to this repo | Nothing for the model. Optionally a Lean corpus for a formal-reasoning eval | Not now |
| markrnd87-cmd/UOR-ASD-STE100 | Google AI Studio React app: ASD-STE100 prose auditor for UOR governance files | Weak: 2 commits, 1 day old. A heuristic TypeScript checker with tests. The "LexLean-proved `SteAuditor.holo`" and the Vale package are **template strings in `src/data/prismRepoFiles.ts`**, not files that are checked | No | The Tier-1 rules for `AGENTS.md` and `CHARTER.md` only. **Not** a tokenizer input | Later, small |
| MythologIQ-Labs-LLC/qortara-logic-plugin | Claude Code plugin: five governance skills, hooks, and a **hosted, closed** MCP behind OAuth at `api.qortara.com` | Release tooling and tests. The engine is not in the repo | No (Hologram uses it: `docs/qortara/`) | Nothing. uor-r4 has its own loop and gates | No |
| helixprojectai-code/sigmatics | TypeScript "Atlas Sigil Algebra": 7 generators, a 96-class byte quotient, SGA = Cl₀,₇ ⊗ ℝ[ℤ₄] ⊗ ℝ[ℤ₃] | Test vectors, floating-point TypeScript. Last commit 2025-11-07 | Already judged a non-operational analogy (`archive/integration/geometric-attention-research-2026-09/local-research.md`) | Nothing now. The quotient loses information (below) | No |

---

## 2. History arc: from prime routing to R4

**Stage 0: angular routing (not cloned).** `Casey-allard/angular-routing` is listed in Prime-Analysis's README as the earliest conceptual repo.

**Stage 1: AI-Research / `ai-router` (2026-03-14 to 2026-05-08, 61 commits).** This was a disciplined falsification programme over H⁴ (hyperbolic) and Hopf sector routing on a PPMI-SVD semantic proxy. It had seven kill-list stages (`ai-router/router-research/docs/research/KILL_LIST_TRACKER.md`), each run as screen, then confirm, then finalize across seeds, against column-permuted controls. What survived:
- Hopf-base angular sectors in a 4D subspace (dims 3,65,2,21) separate semantic embeddings from column-permuted ones: rel_diff 31–38% over 4 seeds. Adaptive 100D k-means reached only 3.1% (INC-0143/0144).
- The raw fiber coordinate α = (θ₁+θ₂)/2 adds +20.6 pp. The Levi-Civita transport correction (λ/2)cos(2χ)·δ adds about +2 pp, which is noise (INC-0147). **The mechanism lives in the fiber phase, not in the connection term.**
- The routing footprint follows eff_buckets = 2.957·K^0.572. It is norm-invariant (Δα < 0.015 across L1 to L4) and purely angular. Shells are inaccessible, and forcing them in costs 19% of the Gini ratio (INC-0168/0169). It steepens to α = 0.657 out to K = 5000. The permuted control stays at α ≈ 0.816, so the ratio holds at 2.6–2.8× (INC-0170).
- End-to-end LM test, INC-0171. Setup: 2-layer transformer on PTB, K = 64 experts, 2 seeds, 4000 steps. Results: val PPL baseline 152.26, Hopf 164.54, permuted 164.41. Ratio 1.081, and **Hopf ≈ permuted (Δ 0.13 PPL)**. eff_ratio fell from 2.1× to 1.39× during training as the experts co-adapted. WikiText-2 replication (INC-0173): same 1.081 ratio.
- INC-0172 (a Switch-style auxiliary-loss MoE comparison) was killed as a design flaw.

**Stage 2: prime-router (2026-05-23 to 05-28, 22 commits).** This turned the research into a product demo: a 3,078-line `server.py`. Session state is a unit S³ vector updated by H ← normalize(γH + (1−γ)S). Words get vectors and the corpus gets a prime-factor index. Generation has two engines. The "zero-weight" engine is a **trigram Markov chain steered toward the query state** (`generate_geometric_response`, server.py:964), with **GloVe vectors blended in** (`load_and_apply_glove`, server.py:1432). The other is Ollama `gemma4:e2b`. UOR attestation endpoints were added here, and this is the UOR join point. The research report adds hyperbolic (Poincaré and Möbius) framing, the 6k±1 "Hex-Hive" addressing, and ψ(x)−x projected onto zeta zeros. "Zero-weight" is therefore an overstatement: it carries pretrained GloVe vectors and n-gram statistics, and the fluent text comes from Gemma.

**Stage 3: Prime-Analysis (2026-07-02 to 07-13, 31 commits).** This is the closing archive of the prime-signal line. It also re-hosts the router code (`research/routing-infrastructure/ai-router`) and an early Rust/WASM router (`r4-prime-router-wasm`). uor-r4's note applies: duplicate copies are shared lineage, not replications.

**Stage 4: uor-r4 (Rust, UOR-governed) and R4 (TypeScript Studio, Dec 2026).** uor-r4 has already re-audited the ancestors with source-level care:
- `archive/native_geometric_direction_review_973.md` found that in INC-0171 the **baseline gate never receives a gradient**. `BaselineMoEFFN.forward` uses the gate only through argmax, with no auxiliary loss. The "permuted" arm also only relabels the same partition. So INC-0171 compares three effectively fixed routers. It says nothing either way about geometric versus learned gating.
- `archive/local_geometric_attention_969.md` found that prime-router never implemented least-geodesic selection. Its window router took the maximum projection norm, and the Hopf values were recorded after selection. #969 then built the missing causal S³ path-attention over the 120-root binary icosahedral codebook.

**What carried over:** S³ state normalisation; the Hopf base/fiber split, with the fiber phase as the live coordinate; angular sectors as cheap candidate shortlists; content-derived stored vectors (restored in uor-r4 #245); UOR addressing and attestation; the kill-list and permuted-control discipline; prime-router's metric vocabulary, which is still in R4 (`src/engine/z256Popcount.ts`: σ_q, Λ, deficit angle, carry cascade); and prime-router as a grounding corpus shard (`src/engine/sovereignModel.ts:131`).

**What was abandoned, with stated reasons:**
- Shell and radial routing: inaccessible and harmful (INC-0168).
- The Levi-Civita correction as a source of gain (INC-0147).
- Hash features as routing input: isotropic by construction (INC-0136–0141).
- Learned-MoE comparisons with auxiliary loss (INC-0172).
- Prime-gap and zeta structure as a language feature. Prime-Analysis: zeta-zero alignment of the extracted peaks is no better than uniform random γ (p ≈ 0.62), although the peaks themselves beat phase-randomised noise (p ≈ 0.039). Phase transport fails the circular-shift null. AR(40) dominates; AR+phase gains only ΔAUC +0.0034 at h = 100 (`Prime Phase Spectral Analysis and Prediction Metrics - Table 1.csv`). uor-r4 later stated the principle: "Prime/UOR identity is exact addressing, not semantic distance."
- Ollama or Gemma as the language surface. That decision was later partly reversed for the Studio only: D90 is a temporary exemption for the integer-quantized Qwen3 HoloV13 runtime.

**Results worth keeping as permanent priors:**
1. On semantic inputs, a fixed angular partition concentrates occupancy roughly as K^0.57. This is a property of the inputs' angular non-uniformity, and the AI-Research paper ties it to TurboQuant's observation.
2. **Under backprop, the experts co-adapt to whatever fixed partition they are given, so the geometry of the partition stops mattering for perplexity (INC-0171, with uor-r4's caveat).** This is the single most important prior for R4's training design. If the Hopf structure has to matter, the experiment has to show it beats a random partition **of the same cell statistics** in a setting where the downstream parameters cannot simply adapt around it.
3. eff_buckets is an occupancy entropy, not executed work. No result in this lineage measured wall-clock or energy savings.

---

## 3. Historical repos

### 3.1 Casey-allard/prime-router
- **Files:** `server.py` (3,078 lines), `prime_router_package.py` (zeta-zero seeds, projections), `glove_loader.py`, `cli.py`, `index.html` dashboard, `tests/` (strict V&V, integration, e2e, `vv_test_vectors.json`), and `Prime R4 Router Research Report.md`/`.pdf` (662 lines).
- **Research report, critiqued:** The "Theorem: Deterministic Collision Avoidance" proves only that two primes in the same 6k±1 class differ by a multiple of 6. That does not give orthogonality or the absence of collisions; the conclusion does not follow. The "Macroscopic Stability Shelf" built from eigenvalues of a QR projection onto zeta-zero columns is a descriptive statistic; nothing in the report links it to load stability. I suggest neither be cited from R4 docs. Section 6's ablations (restoration probe 1.0 → 0.30; mod-12 decodability rising to 1.0 at the final step) are real routing-layer measurements. uor-r4 has already recorded them, with scope limits and a falsifier.
- **Cited:** Riemann 1859; Hopf 1931; Shannon 1948; Green–Tao 2008; Maynard 2015; Switch Transformers (Fedus, Zoph, Shazeer 2022); TurboQuant (Google, 2026); GIMPS; Casey's Zenodo DOIs 10.5281/zenodo.19243034, .20045543, .20091456.

### 3.2 Casey-allard/AI-Research
- **Contents:** 1,037 md, 669 py, 388 csv, 93 pdf. `ai-router/router-research/docs/research/` holds 307 files, including `LEARNED_KNOWLEDGE.md`, `MATH_CONTRACT_H4XH4_PHASE_SPECTRAL_20260310.md` and `ANGULAR_MANIFOLD_ROUTING_PAPER.md`. There are 173 increments in `increments/`.
- **Keep:** the method (staged kill list; screen → confirm → finalize; permuted controls; "honest downgrade" verdicts) and the ledger of what failed.
- **Caveat on the paper:** `ANGULAR_MANIFOLD_ROUTING_PAPER.md` (Zenodo 19243034) scopes itself to the toy setting and admits Hopf ≈ permuted. It does not carry uor-r4's later finding that the baseline gate was untrained, so the "replaces learned gating at 8% PPL cost" headline is not supported. An erratum or v2 is warranted (open question 3).
- **MUDBench:** a deterministic CLI multi-agent benchmark. Agents run as stdin/stdout JSON processes, with canonical, validation and experimental scenarios. It is a plausible later eval for the Studio's agent and tool loop, but it is unrelated to the model's maths.
- **ramsey:** φ/Fibonacci recursive colourings against brute force and random baselines. No bearing on R4.

### 3.3 Casey-allard/Prime-Analysis
- **Contents:** 963 MB. 5,846 py, 3,304 md, 873 rs, 761 jpg. Most of the py, md and rs files are copies of AI-Research and router code.
- **Primary docs:**
  - `research/Spectral-Phase Dynamics in Prime Density Modeling_ A Synthesis of Research Outcomes and Validation Rigor.md`, with the nulls listed in section 2.
  - `research/Implementation Specification_ Standardized Prime-Residual Spectral Research Pipeline.md`: 70/30 time-ordered split, causal detrending, rFFT bandpass at 0.002–0.01 cycles/sample.
- **Note:** `research/theoretical-mathematics/formal-math-lean/` contains `a1_*.py` to `a3_*.py` probe and skeleton scripts and **no Lean files**, despite the name.
- **README lineage:** links `Casey-allard/uor-r4` and `Casey-allard/F1`, which are not on the current list. See open question 7.

---

## 4. Research repos

### 4.1 afflom/rule30: Lean/LexLean formalisation of Rule 30 Problem 1
- **Core:** reduces "the centre column is not eventually periodic" through 2-adic Witt and carry coordinates to one open obligation, `Rule30UOR.LeftBand.EightAperiodic`. Sound reductions are proved (e.g. `coupling-law`). Dead routes are recorded `refuted` with decided counterexamples (routes A, B, C; `q-adic-descent`).
- **Evidence:** kernel-checked under `{propext, Quot.sound}`, with no `Classical.choice` in authored surfaces (`scripts/check_no_choice.py`). PDFs carry a provenance manifest (`pdf-manifest.json`). **Problem 1 is stated as unproved.**
- **What R4 can pull:**
  - (a) `frontier.toml`: one claim per entry, with status open, proved or refuted, the Lean name, `depends`, and a note. It is a stricter shape than uor-r4's TOML claim register (issue #273), and the two could be unified.
  - (b) The "engine tick" on GitHub Actions. Each tick runs induction (relations discovered among basis sequences), pruning, and deduction (a fixed portfolio of proof templates, each accepted only by the kernel). Learning is integer strategy weights updated by a bounded Hebbian rule. It is a clean pattern for R4's mechanism search: candidate laws in, kernel- or gate-checked verdicts out, no hosted model in the loop.
  - (c) The `r30` CLI, which doubles as an MCP server.
- **Worth it:** later. It is a governance and method import, not a model component.
- **Cited:** Wolfram Institute Rule 30 Prize Kit (vendored `Rule30PrizeKit/`); LexLean issues and PRs #81, #389, #396, #439.

### 4.2 Hologram-Technologies/Hologram (repository `holospace`; product Hologram, IDE "Holo Build")
- **Core:** an AI IDE that runs entirely in one tab with no backend. The agent edits a LexLean model, not code. Four LexLean kernels whose theorems Lean proves (e.g. HK-71, which allows agent writes only to model files) gate every write and network call. Every object is named by its BLAKE3 hash (κ).
- **Measured:** 67/67 theorems in `check` at the root; shell warm load 74 ms in Chromium; edit to verdict 298 ms in Chromium and 1,139 ms in Firefox, against a 1,000 ms target. The README itself reports 3 failures out of 844 shell tests.
- **R4 kernel trial.** `kernels-trial/` and `.github/workflows/r4-kernel-lift.yml`, all commits dated 2026-12-11, on branch `ubuntu/r4-kernel-lift`:
  - `r4-kernels`: the scalar branches of `dot_i8_group32` and `dot_i4_group32` from `Casey-allard/lexlean-r4` (`crates/wasm/src/holo_geometric_runtime.rs`), written as plain `while` loops with wrapping adds. This lets UORust lift them into LexLean, where the `Proofs.DotI4` theorems are checked. The workflow then tests **R4's SIMD128 kernels against the lifted scalar reference**, a differential test.
  - LexLean production roots: BF16, F16, F32 and F8E4M3 decoders with proofs; an integer square root and RMSNorm; a BF16 GEMV. A fixed-point exp and softmax exist as a model, not yet as a production root. Benchmarks against plain Rust decide between "forward route" and "lift route".
  - `r4-engine`: a C-ABI cdylib over lexlean-r4's `HfRepoHoloStreamCompiler` and `HoloV13Model`. It streams HF safetensors and compiles them to int4/int8, then decodes greedily (lowest id on a tie), so output is a pure function of the bytes.
  - `drop-in/transformers.mjs`: a `@huggingface/transformers`-compatible `pipeline('text-generation')` that resolves models against **holohub.io's HF-style routes**. It caches conversation states by κ(model, prefix tokens), so a shared prefix is not recomputed, and the state store can be a peer or the hub.
- **Charter conflict.** This runtime is the **quantized transformer** path: integer GEMV, SiLU table and SwiGLU, per uor-r4's own inspection in `docs/research/reviews/pi-review-2026-11-16/A2-outside-inventory.md`. Under uor-r4's charter it is banned, except for the D90 Studio-only exemption. Hologram's code comments call it "R4's runtime". That naming will confuse the public "no transformer, no matmul" claim (open question 2).
- **What R4 can pull:**
  1. The differential-test harness: SIMD128 kernels checked against a kernel-proved scalar oracle. Point it at **native** `uor-r4-integer` kernels, not at HoloV13.
  2. The transformers.js-compatible API with κ-addressed prefix-state reuse. This is very close to "the open tab serves an endpoint other harnesses consume", and it is a drop-in surface existing JS tooling already speaks.
  3. 1 MiB BLAKE3-verified weight pieces paged in on first use (cited in `docs/CURSOR-PARITY.md` §1, item 5). This fits "download and host its own weights".
  4. The parity method: `docs/CURSOR-PARITY.md` (a sourced capability map of Cursor, now Grok Build) and `docs/WEBCONTAINERS-PARITY.md` with `bench/run.mjs` (same steps on StackBlitz WebContainers and Holospace in three engines). This is a ready template for showing the Studio is "equal to or more capable than the best webstudios".
- **Worth it:** **now**, as coordination with the Hologram team rather than a fork.
- **Cited:** Cursor docs (accessed 2026-11-30); `@webcontainer/api` 1.6.4; UORust (issue #85, Windows build); LexLean v0.4.6; UOR-Foundation/mcp.

### 4.3 UOR-Foundation/foundry (Prism Foundry)
- **Core:** a prompt → app → Lean-proved rules → content-addressed `.holo` builder, all in the browser.
- **Measured:** `studio/PERFORMANCE.md`. Cold LCP 1,576 → 1,336 ms; JS heap 63 → 37 MB; type-first-prompt INP 320 → 64 ms. One Windows workstation, three-run medians.
- **Status in uor-r4:** already the Studio GUI (`web/studio/foundry/`), "imported from upstream commit `ea917b8`" (`web/studio/README.md:3`), with 51 assets locked by SHA-256.
- **Drift:** 25 upstream commits since then (2026-11-22 to 12-07). The ones that matter to R4:
  - **#275 "MCP agents act on Foundry through the Prism grant kernel" (FA-96, FA-97).** This is the proved permission path for outside harnesses to drive the Studio, the complement to the local-endpoint goal.
  - #256/#270 isolated holospace windows and instant switching by content address.
  - #267/#271/#276 Prism ID (one identity, per-app signing, lock screen).
  - #278 renames the engine to `hologram-compute`. Any uor-r4 references to the old engine name need checking.
- **Pull:** evaluate #275 now (small). Rebase the vendored tree when the Studio next ships (medium: text sources plus the asset lock).

### 4.4 UOR-Foundation/mnist
- **Core:** the ONNX zoo `mnist-12-int8` network (about 6k parameters) as LexLean modules (`src/Mnist/*.lex.tex`).
  - Content-addressed parameter artifacts, decoded inside the kernel.
  - Exact 32-bit fixed-point requantization: `clamp((acc+bias)·M + 2³¹ + Z·2³² quot 2³², 0, 255)` with `M = round(s_in·s_w/s_out·2³²)` per channel.
  - A forward pass on test image 0 proved layer by layer.
  - The contract `IsImage b → IsDigit (MnistNet b)`.
  - A certified, dependency-free Rust bundle that replays offline.
- **Measured:** returns onnxruntime 1.29.0's class on all 10,000 test images (98.92%, 108 errors). Speed: **8.7 ms per image against 66 µs**, about 132× slower, on 2 vCPUs (`docs/evidence/head-to-head.md`). Accumulator non-overflow is **not** a theorem; the `overflow` effect stays declared and checked.
- **What R4 can pull:**
  - (a) The pattern for certifying R4's integer serving path: contract, realisation, evidence, and production root, with exact requantization stated and proved. Use LexLean-generated code as the **oracle**, not the hot path, given the slowdown.
  - (b) A 10k-image integer-classification smoke eval for R4's sign-key and Hamming-kNN components. uor-r4's `docs/program/READ-MATH.md` already cites Norouzi et al.'s MNIST Hamming results.
- **Worth it:** later, once the native integer kernels stabilise.
- **Cited:** ONNX Model Zoo; Intel Neural Compressor; onnxruntime 1.29.0; LexLean #84 and #99.

### 4.5 UOR-Foundation/f1
- **Core:** names, shapes and partly builds the "F₁ square" whose Hodge-index negativity would be RH.
  - v0.20.0 derives ⟨Cₙ,Cₙ⟩ = −2λₙ, so the forced signature is exactly the Li criterion λₙ > 0 for all n. That is RH, which stays open.
  - It proves the certified bound γ₂ ≥ −0.02.
- **Evidence:** 770 `.lean` files, pure Lean 4 without Mathlib, axioms restricted by CI. Every `sorry` hit is in a comment. The crux is encoded `universallyValid := none`.
- **R4 relevance:** none to the model.
  - Possible later use: a choice-free, Mathlib-free Lean corpus for a formal-reasoning eval, if R4 ever claims "frontier reasoning" on proofs.
  - Its `honesty_audit.sh` is a good small pattern for any Lean that uor-r4 ships (`formal/`, `formal-mathlib/`).
- **Cited:** Weil 1948 and 1952 (positivity criterion); Connes 1999; Connes–Consani 2014–2021; Deninger; Bombieri–Lagarias; Li 1997; Voros; Bowen–Lanford (cycle counts); UOR-Framework v0.5.2.

### 4.6 markrnd87-cmd/UOR-ASD-STE100
- **Core:** adapts ASD-STE100 Issue 9 (Jan 2025) into two tiers.
  - Tier 1, blocking, for `AGENTS.md`, `CLAUDE.md`, `CHARTER.md`, `SECURITY.md` and similar: ≤ 20 words per sentence, no semicolons, no passive voice, noun clusters of at most 3, banned synonyms.
  - Tier 2, advisory, for READMEs.
- **Evidence:** about 2k lines of TypeScript. `src/core/steAuditor.ts` is a heuristic sentence, passive and cluster detector, with 128 lines of tests. The LexLean "proved sound" model and the `.vale.ini` exist **only as strings shown by the app** (`src/data/prismRepoFiles.ts:185,264,391`). It is a Gemini-backed AI Studio app.
- **Pull:** a Tier-1 lint on uor-r4's agent-facing files would reduce misread holds; uor-r4's `AGENTS.md` and charter are long and clause-dense. Do not use it for tokenization. The STE dictionary (about 900 words, one meaning each) is a writing standard. It is not a distributional vocabulary, and a model trained on it would not generalise to ordinary text.
- **Worth it:** later, half a day, as a CI advisory first.

### 4.7 MythologIQ-Labs-LLC/qortara-logic-plugin
- **Core:** five governance skills (orient, govern, deliver, assure, improve), subagents and hooks (execution evidence, completion review, write review). The engine is a hosted MCP (`https://api.qortara.com/mcp`) behind OAuth with an email code. The name says "logic", but this is development-process governance, not formal logic.
- **R4 relevance:** uor-r4 already runs its own loop (`docs/loop/tasks/...`), decisions log and gates. Adding a closed, hosted dependency to an open project's governance path is a cost with no clear gain.
- **Worth it:** no. The one fact that matters: Hologram's maintainers record their decisions through it (`Hologram/docs/qortara/governance-actions/`), so joint decisions with that team may arrive in that form.

### 4.8 helixprojectai-code/sigmatics
- **Core:** a sigil grammar over 7 generators (mark, copy, swap, merge, split, quote, evaluate) with 96 classes, C(b) = 24h₂ + 8d₄₅ + low₃. It has a 12,288-slot belt (48 × 256). v0.3 adds SGA = Cl₀,₇ ⊗ ℝ[ℤ₄] ⊗ ℝ[ℤ₃] with a Fano and octonion channel.
- **Check:**
  - The map ignores b0 and **folds (b4,b5) = (1,1) into d = 0** (`packages/core/src/class-system/class.ts:41`, "falls back to 0 per spec"). The spec's formula leaves (1,1) undefined.
  - `docs/byte_to_class_mapping.csv` therefore has 64 classes of size 2 and 32 classes of size 4. The quotient loses information and is not uniform, so it cannot serve as a byte tokenizer, and as a feature it would carry an arbitrary bias toward the (0,0) d-class.
  - The SGA is floating-point TypeScript checked by test vectors, not proofs.
  - The repo has had no commits since 2025-11-07.
- **R4 relevance:**
  - At most notation. R4's unit quaternions are Spin(3) ⊂ Cl⁺; a Clifford library could host the Hopf map q ↦ q·i·q̄ in typed form, but R4 needs exact integer quaternions, which this library does not give.
  - uor-r4 already filed the related Ifá/Sigmatics comparison as "conceptual donor, no operation-preserving map".
- **Worth it:** no.

---

## 5. Recommended pulls into R4, ranked

| # | Pull | Source | Why now or later | Effort |
|---|---|---|---|---|
| 1 | **Negative-results ledger:** add register entries (uor-r4 claim register, issue #273 format) for (a) INC-0171/0173 Hopf ≈ permuted, with uor-r4's untrained-gate qualification; (b) the Levi-Civita term inert (INC-0147); (c) shells harmful (INC-0168); (d) zeta alignment = random γ (p ≈ 0.62); (e) phase transport fails circular-shift null, AR(40) dominant; (f) eff_buckets is not work. Each gets a falsifier that would reopen it | AI-Research, Prime-Analysis | Stops these being re-run or re-claimed. Item (a) bears directly on R4's training design. If S³ structure is to matter, the test must beat a matched random partition where the parameters cannot route around it | S (½–1 day) |
| 2 | **Differential kernel test plus Lean-lifted scalar oracle** for native SIMD128 integer kernels, adopted from `kernels-trial/` and `r4-kernel-lift.yml` | Hologram | Integer serving is the speed claim. A proved scalar reference that the SIMD128 code must match bit for bit is the strongest cheap correctness gate available. uor-r4 already has `web/studio/verify_wasm_simd_parity.mjs` to extend | M (1–2 weeks, incl. UORust lift on Linux) |
| 3 | **transformers.js-compatible local endpoint with κ-prefix state reuse** as the Studio's serving surface, for both HoloV13 (Studio-exempt) and native R4 | Hologram `drop-in/`, holohub.io | This is the "open tab is an API other harnesses consume" goal in a form JS tooling already calls. Coordinate with Hologram so both ship one surface | M |
| 4 | **Foundry re-sync**, starting with FA-96/97 (MCP agents through the Prism grant kernel) | foundry `ea917b8..a2fb25d` | Proved permissions for outside agents, and keeps the vendored Studio from drifting further (25 commits now) | S to evaluate, M to rebase |
| 5 | **Parity benchmarks** on the Cursor-parity and WebContainers-parity templates for the Studio | Hologram `docs/`, `bench/` | Makes "equal or better than the best web studios" a measured, re-runnable claim | M |
| 6 | **Certified integer-kernel pattern** (contract, realisation, evidence, exact requantization, replayable bundle) for one R4 serving root; MNIST as a smoke eval for sign-key and Hamming components | mnist | Correctness evidence for integer serving. Do not put generated code on the hot path (132× slower) | M–L |
| 7 | **Claim-frontier shape and engine-tick loop** for the mechanism search | rule30 | A better register schema and an autonomous, kernel- or gate-judged search loop with integer Hebbian strategy weights | S (schema), M (loop) |
| 8 | **STE Tier-1 lint** (advisory) on `AGENTS.md`, `CHARTER.md`, `SECURITY.md` | UOR-ASD-STE100 | Fewer agent misreadings of holds. Write a small checker; the repo has no tested LexLean or Vale artefact to reuse | S |
| 9 | MUDBench as an agent-loop eval for the Studio's tool-call harness | AI-Research | Useful only once the Studio's agent loop is the focus | M |
| — | Not recommended: f1 (no model relevance; optional Lean eval corpus later), sigmatics (lossy quotient, stale), qortara (closed hosted dependency) | | | — |

---

## 6. References (consolidated)

**Casey's own:**
- Allard, L. C. (2026). *Angular Manifold Routing: Sublinear Compute Reduction via Hopf-Base Sector Discretization*. Zenodo 10.5281/zenodo.19243034.
- Allard, L. C. (2026). *Canonical Explorations in Geometric Routing*. Zenodo 10.5281/zenodo.20045543.
- Allard, L. C. (2026). *Topological Phase Transport and Thermodynamic Stability in Prime Aligned Multi-Agent Routing Manifolds*. Zenodo 10.5281/zenodo.20091456.
- *Prime R4 Router Research Report* (prime-router, 2026-05-24).

**Classical and ML (as cited in the repos):**
- Riemann (1859); Hopf (1931); Shannon (1948).
- Green & Tao (2008); Maynard (2015).
- Fedus, Zoph & Shazeer, *Switch Transformers* (JMLR 2022).
- Google Research, *TurboQuant* (2026).
- Norouzi, Fleet & Salakhutdinov, Hamming-distance metric learning (NIPS 2012; cited in uor-r4 READ-MATH).
- BinaryConnect (arXiv 1511.00363); BinaryNet (arXiv 1602.02830); both in uor-r4's archive.

**f1:**
- Weil (1948; positivity criterion 1952); Connes (1999); Connes–Consani (2014–2021); Deninger.
- Bombieri–Lagarias; Li (1997); Voros; Bowen–Lanford.

**Standards, datasets and tools:**
- ASD-STE100 Issue 9 (Jan 2025).
- ONNX Model Zoo `mnist-12-int8`; Intel Neural Compressor; onnxruntime 1.29.0.
- Wolfram Institute Rule 30 Prize Kit.
- LexLean v0.4.6 and PRs #81, #84, #99, #389, #396, #439.
- UORust (#85); UOR-Framework v0.5.2.
- `@webcontainer/api` 1.6.4; Cursor/Grok Build docs (accessed 2026-11-30 by Hologram).

**Not on your list but linked from these repos:**
- `Casey-allard/angular-routing`, `Casey-allard/F1`, `Casey-allard/lexlean-r4` (source of HoloV13).
- `markrnd87-cmd/NEMESIS-Theory` (Ifá/Sigmatics PDF).
- `UOR-Foundation/template`, `UOR-Foundation/mcp`, holohub.io.

---

## 7. Open questions for Casey

1. **INC-0171.** Do you accept uor-r4's finding that the baseline gate was never trained (argmax only, no auxiliary loss)? If so, should a corrected run (a gate-weighted learned top-1 baseline, and an independently random partition with matched cell sizes) be run once to settle it, or should the result simply be retired?
2. **HoloV13 versus native R4 naming.** Hologram's trial and drop-in present lexlean-r4's `holo_geometric_runtime` (int4/int8 GEMV, SwiGLU) as "R4's runtime". Your public claim is no transformer and no matmul. Should HoloV13 get a distinct public name, with the D90 exemption stated wherever it ships?
3. **Zenodo 19243034.** Issue an erratum or v2 that carries the untrained-gate finding and drops "replaces learned gating at 8% PPL cost"?
4. **Hologram coordination.** Did you agree the R4 kernel trial and the holohub drop-in with the Hologram maintainers? Should the Studio's local endpoint converge on their transformers.js-compatible surface?
5. **Foundry pin.** Rebase the vendored Studio onto current Foundry now (FA-96/97 MCP grants, holospace windows, the `hologram-compute` rename), or freeze until native M2+ lands?
6. **prime-router report.** Withdraw or qualify the "Deterministic Collision Avoidance" theorem and the "Macroscopic Stability Shelf" claims in public material?
7. **Lineage.** Is `Casey-allard/F1` the same work as `UOR-Foundation/f1`? Are `angular-routing` and `Casey-allard/uor-r4` still public, and should they be marked as superseded by `R4` and `UOR-Foundation/uor-r4`?
8. **Studio agent eval.** Do you want MUDBench revived as an eval for the Studio's agent and tool loop, or is that out of scope for the webstudio milestone?
