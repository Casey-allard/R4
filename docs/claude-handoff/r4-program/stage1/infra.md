# Stage 1 — group `infra`: Verdant / afflom infrastructure repos, tinylabscom/mvm, OTel operator

Status: COMPLETE (13 Dec 2026). Author: Stage 1 agent `infra`, 13 Dec 2026.

## 1. Scope and method

Repos (working trees under `/home/user/src/full/wt/`, history from the bare clones `/home/user/src/full/<repo>.git`):

| Repo | HEAD read | First commit | Last commit | Commits (HEAD) | Docs in index |
|---|---|---|---|---|---|
| afflom/verdant-studio | 9feafc2 | 2026-11-23 | 2026-12-08 | 581 | 612 |
| afflom/verdant-engine | 8b0e70a | 2026-11-14 | 2026-11-29 | 290 | 455 |
| afflom/VerdantUI | b1bd7ff | 2026-11-24 | 2026-12-06 | 335 | 28 |
| afflom/vTensor | 280a1a4 | 2026-07-28 | 2026-11-25 | 899 | 162 |
| afflom/vRAM | f3a121d | 2026-11-23 | 2026-11-24 | 53 | 106 |
| afflom/containers | b859324 | 2026-12-08 | 2026-12-09 | 72 | 13 |
| afflom/stitch | 1607d53 | 2026-11-09 | 2026-11-14 | 61 | 80 |
| tinylabscom/mvm | 22a97f5 | 2026-05-07 | 2026-12-08 | 5730 | 397 |
| open-telemetry/opentelemetry-operator | 316b75c (metadata only, no checkout) | — | — | — | — |

Consumers checked for what was actually taken: `UOR-Foundation/uor-r4` @ 55cbc3b (12 Dec) and `Casey-allard/R4` @ 7252cc3 (12 Dec), by recursive grep for every repo name and its key module names, plus `git log --diff-filter=A` on the adopted files and SHA-256 comparison of vendored binaries.

Method: read every root README and every `docs/` file of each repo; read the design/proof documents of vRAM `device/`; read the specification of each repo's `app/src/*.lex.tex` by sampling (head of module, definitions named by the README); for generated Prism package trees (`generated/tensor-*`, vTensor `generated/*`, verdant-studio `app/src` registers) read the `result.json` and lock files plus a sample of packages and scripted counts. No project code was run.

Caution on two name collisions found during the read (both matter for the ledger):
- In verdant-engine's `generated/tensor-quotient/evidence/crate/R4.rust-core.rs` and `certificates/.../R4.lex.tex`, **"R4" means "root 4" of a Prism result** (roots run R0…R26). It has nothing to do with the R4 model.
- R4's eight "vRAM" hits (`webGpuTernaryEngine.ts`, `uorR4Worker.ts`, `uorBinaryExport.ts`) mean **GPU VRAM**, not `afflom/vRAM`. R4 takes nothing from afflom/vRAM.

## 2. Narrative summary

This slice is the **runtime and plumbing substrate** around R4, almost all of it written by Alex Flom (`afflom`, with Claude-authored commits), plus one third-party project (tinylabscom/mvm, author name overwhelmingly "Ari"). None of it is model research in the R4 sense: no repo here trains or proposes a matmul-free, softmax-free geometric language model. Its role in the programme is (a) a parts bin for the browser Studio, (b) a demonstration of the Prism/LexLean "every claim kernel-checked" engineering discipline that uor-r4 later adopted as its governance contract, and (c) the place where UOR content addressing (UOR-ADDR κ) is actually exercised in shipping infrastructure.

The arc, by date: **tinylabscom/mvm** (from 7 May 2026) is a mature native microVM manager (Firecracker / own HVF backend), which from late Aug–Sep 2026 adopted UOR-ADDR for workload addresses and later (Dec) named SpiralCore as its canonical object path. **vTensor** (repo from 28 Jul, real work Nov) is a GGML device-backend plugin for llama.cpp whose only numerics come from Verdant; its claim is byte-exact parity with GGML CPU (27,755/27,755 factory cases), not speed or memory. **stitch** (forked 9 Nov from Syntra Labs) is a browser mesh: SHA-256-committed objects split 2-of-3 with XOR parity, deterministic replayable jobs over UOR ring ops (`uor-foundation 0.5.2`), Ed25519-signed WebRTC signalling over ntfy/BroadcastChannel, a login-free "Prism id", and a v86 Linux 6.18.7 guest. **verdant-engine** (14 Nov) began as a 3D game engine whose every pass is a semiring contraction over `uor-matmul`, then, from ~22 Nov, became the certified float substrate vTensor needs: "tensor-execution", "tensor-encoding" and "tensor-quotient" are LexLean-generated Rust packages of IEEE-754 primitives (binary64 quotient, Arm reference sine/log, GGML quant encoders), each with a kernel-checked *translation-preservation* certificate. **vRAM** (23–24 Nov) is Linux swap / QEMU guest RAM whose cold 4 KiB pages are stored in the cheapest exactly-reconstructing representation; gains are entirely data-dependent (128 MiB of independent random pages costs 129.77 MiB). **verdant-studio** (23 Nov) is not an IDE but a bot-operated "video-game lifecycle management" requirements model. **VerdantUI** (24 Nov) started as a "vTensor Assistant" in-browser GGUF workbench (TS llama.cpp-style runtime, WASM SIMD, OPFS weight/KV pagers, COOP/COEP) and pivoted by 28 Nov into a Prism-governed messaging platform. **containers** (8–9 Dec) is a draft native MCP workspace over κ-addressed blocks, with no licence.

What R4 and uor-r4 actually took is narrow and verifiable. **uor-r4** ran an "approved 5-repo integration plan" (Stage A1–A5, 22–25 Nov): stitch's v86/Linux assets (pinned by URL to stitch `1607d53`), stitch's Prism id (generated from stitch `68a9222`), a Stitch-protocol-aligned `stitch-network.mjs` with real `RTCPeerConnection`, stitch 2-of-3 parity for UORR4V13 weight packs, a pure-integer port of vRAM's page store (used only as an in-wasm fallback for weight packs), the verdant-studio certified planning backend vendored into `core.wasm`, a verdant-engine 3D app template, and an explicit **CHARTER §3 quarantine of vTensor** because it is float, softmax and matmul. It also adopted VerdantUI's `uor/template-contract/2` rules on 5 Dec. **R4** (Casey-allard/R4) took only stitch's five v86/Linux binaries (byte-identical, without the required notice packages) and an "inspired by VerdantUI" comment on its SIMD kernel; its "Stitch P2P" is a same-origin BroadcastChannel stub. **opentelemetry-operator** is referenced by neither codebase; R4 only formats OTLP-shaped JSON.

For the thesis, the slice's lessons are: the "no memory footprint" idea has no support here (vRAM and VerdantUI page and compress, they do not remove memory); "tensor quotient" is IEEE division, unrelated to matmul-free compute or UOR addressing; and the real shared substrate with the UOR ecosystem is **UOR-ADDR κ addressing and the Prism/LexLean proof workflow**, not numerics.

## 3. Mechanism entries

Short repo tags: VT = afflom/vTensor @280a1a4, VE = afflom/verdant-engine @8b0e70a, VR = afflom/vRAM @f3a121d, ST = afflom/stitch @1607d53, VUI = afflom/VerdantUI @b1bd7ff, VS = afflom/verdant-studio @9feafc2, CT = afflom/containers @b859324, MVM = tinylabscom/mvm @22a97f5, U4 = UOR-Foundation/uor-r4 @55cbc3b, R4 = Casey-allard/R4 @7252cc3.

### MECH-infra-01: vTensor — GGML device backend whose only numerics are Verdant
- Aliases / version names: `libvtensor_backend.so`, `vtensor-backend`; checks VT-01…VT-83 (README) and VT-197…VT-217 (BURNDOWN).
- What it is: a native Rust plugin implementing the public GGML backend ABI (device, buffers, transfers, graph admission) for llama.cpp at `9a080f44`. Prism (LexLean) models decide which GGML graphs are admissible and produce the address plans (strides, views, padding, aliasing); every arithmetic step is delegated to `verdant-tensor` primitives. VT-02 checks the compiled plugin's imported GGML symbols against an allowlist so no second kernel implementation hides in glue code.
- Problem it targets: a llama.cpp backend that is "complete" (no operation-support gap) and whose behaviour is formally admitted and byte-checked against GGML CPU.
- Where: VT README.md:1-40, 13-17 (factory claim), BURNDOWN.md; verification/*.json (e.g. `verification/llama-installed-provider.json`, `verification/llama-stories15m-vt58.json`).
- Evidence: 27,755/27,755 GGML factory cases pass; scheduler assigns all 86,647 factory nodes to vTensor as sole provider (README.md:16); installed x86-64 plugin ran GPT-2 (tiny-random Q2_K), Mamba and a six-layer Llama as sole backend with 8-token outputs byte-identical to the GGML CPU plugin (llama-installed-provider.json); quantized stories15M prefill + 2 decode steps, max |Δlogit| < 8e-6 (README.md:126). DOC-CLAIM backed by committed JSON receipts (not re-run here).
- Baseline / control used: the imported GGML CPU backend, Berkeley SoftFloat, OpenVINO reference (see MECH-infra-02).
- Status: live (release acceptance open: 324 packed unary descriptors, 36 ranking descriptors, Verdant release with reference sine, source-budget recovery 12,515→≤10,549 non-Prism lines; BURNDOWN.md "Remaining work").
- Dates: repo 2026-07-28 (template only until Oct); 858 of 899 commits in Nov 2026; last 2026-11-25.
- Why kept / why dropped: in uor-r4 it is **quarantined**: "afflom/vTensor and its underlying verdant-tensor substrate directly violate UOR-R4's foundational invariants … Geometry only … No softmax … No matmul … One persistent native integer state" (U4 docs/integration/vtensor-quarantine-and-wasm-simd.md §2, 25 Nov 2026, antigravity-40). It "MUST NEVER be added to workspace Cargo.toml … or Studio runtime bundles".
- Depends on / feeds: MECH-infra-03/04 (Verdant numerics); VUI re-implements its provider contract in TS (MECH-infra-19).
- What went wrong: nothing in its own terms; it is a parity project. Inferred: it carries no claim about memory or compute reduction, so it cannot support R4's "no matmul / no memory footprint" goals. Its source-budget ratchet is over budget (11,738 vs 10,549 lines at VT-51, README.md:232).
- Open questions: whether Casey wants vTensor as a byte-exact *oracle* for transformer-baseline comparisons in a lab harness (survey suggestion; no such use exists).

### MECH-infra-02: Imported-oracle parity gate (frozen transcripts + SoftFloat/GGML/OpenVINO)
- Aliases: "factory cases", "supplemental cases", "atomic refusals", "frozen transcripts" (VT-40).
- What it is: correctness is established by running the *unchanged* upstream evaluator (GGML CPU, Berkeley SoftFloat, OpenVINO) on Prism-generated fixtures and comparing exact words (NaN by class). Before moving fixture construction into Prism, the existing 70,392 native construction/input cases are frozen and must reproduce identically afterwards. Refusal probes and planted defects ("mutation evidence") prove the gate can fail.
- Problem it targets: proving a reimplementation matches a reference bit-for-bit, including IEEE edge values, strides and aliasing.
- Where: VT README.md:200-240; VT verification/native-oracle-cache.json; VE generated/*/result.json.
- Evidence: 1,213,940 SoftFloat comparisons for F64 add/F32 widen-narrow (VT README.md:21); 1,397,260 GGML comparisons for F32/F16/BF16 storage conversion; 1,023,049,320 output words for outer products (BURNDOWN VT-197). DOC-CLAIM.
- Baseline: the upstream implementations themselves.
- Status: live (method), applies to VT and VE.
- Dates: Oct–Nov 2026.
- Why kept: "Factory coverage alone is insufficient: L2 omitted an in-place constructor, and ADD_REL_POS had no factory cases at all." (VT README.md, Development section).
- Depends on / feeds: MECH-infra-01, -04. Methodologically the closest thing in the slice to uor-r4's "0-diff replay" gates; a candidate pattern for R4 integer-vs-float gap reporting (D73/D97).
- What went wrong: n/a.
- Open questions: none.

### MECH-infra-03: Verdant Tensor semiring substrate over `uor-matmul`
- Aliases: `verdant-tensor` (crate), "pure tensor-logic substrate", "15 unified kernels", `Tensor.lex.tex`.
- What it is: every engine pass is written as a semiring contraction C = A ⊗ B executed by `uor-matmul` with "decode → accumulate without intermediate rounding → encode once". Semirings: exact Laurent (+,×); tropical (max,+) and (min,+) (frustum culling, GJK support argmax, all-pairs shortest paths as a tropical closure, UI box solving); quantized Q15 audio / leaky-integrate-and-fire state rings; and `uor_matmul::codec` "zero-decode" contraction directly over coded weights (`Grid<16>` 16-entry lookup, `Packed<Grid<16>,2>` nibbles, `Runs<Grid<16>,16>` run-length). Accumulators are declared (e.g. accumBits 96, minAccumBits 64 for kernel 0).
- Problem it targets: a 3D engine that needs no browser GPU API, with every numeric pass formally specified.
- Where: VE README.md (substrate table); VE app/src/Tensor.lex.tex:253 (kernel 0 "Exact Laurent 4x4 … via uor-matmul"), :309 (kernel 8 coded zero-decode), :372 (Grid tier); VE Cargo.toml:21 (`uor-matmul` from UOR-Foundation, branch main).
- Evidence: VERIFIED-CODE that the dependency and kernel specs exist; performance and correctness DOC-CLAIM (Lighthouse 100/100, 120 KiB cold-boot budget).
- Baseline: none recorded for speed.
- Status: live in VE; vTensor pins Verdant at `eea54271d9b2` and runs it in float (MECH-infra-04).
- Dates: 2026-11-14/15 (commits c2952b4, 3ae42ed, 4c433f1 "Distill verdant-tensor semiring core").
- Why kept / dropped: n/a in VE. In U4: quarantined with vTensor (MECH-infra-32).
- Depends on / feeds: `uor-matmul` (UOR-Foundation; 240 files in U4 mention uor-matmul — for the uor-r4 group to reconcile). vRAM calls its released `contract_packed_animation_tracks` → `uor_matmul::coded_gemm` (MECH-infra-10).
- What went wrong: inferred: "matmul" here is literal semiring GEMM, so this substrate is the opposite of R4's matmul-free serving rule; only the *zero-decode coded contraction* idea (contract against a codebook without expanding to float) is conceptually close to R4's LUT/ternary serving.
- Open questions: is `uor-matmul`'s coded/zero-decode tier the ancestor of any uor-r4 LUT format (UORLUT01)? Not determinable from this slice.

### MECH-infra-04: Certified scalar primitives — "tensor-execution", "tensor-encoding", "tensor-quotient"
- Aliases: `generated/tensor-execution` (80 roots), `generated/tensor-encoding` (13 roots), `generated/tensor-quotient` (27 roots); `quotient-kernel.lock`; "unified quotient certificate" (VE-80).
- What it is: LexLean specifications of IEEE-754 arithmetic as integer algorithms on bit patterns, exported to `#![no_std]`, `#![forbid(unsafe_code)]` Rust by LexLean 0.4.5 / Lean v4.32.2, each root carrying a kernel-checked **LexLeanPreserve** certificate (axioms {propext, Classical.choice, Quot.sound}; "optimality: not-claimed"). The certificates prove that the generated Rust program preserves the LexLean definition's semantics; numerical agreement with IEEE/GGML is established separately by the oracle gate (MECH-infra-02).
  - **tensor-quotient** = binary64 division and its helpers. `F64Quotient.lex.tex` routes by opcode (`route`: codes <4 legacy, 4 division, 5 count, 14 product, 15–17 modular), normalizes mantissas (52-step `normalizeStep`), and computes the quotient mantissa by long division in base-1024 chunks (`divisionChunk`: r ← (r·f) mod d, q ← q·f + ⌊r·f/d⌋), with sign = (s_a+s_b) mod 2 and explicit ±∞ words. The same scope hosts the Arm binary32 **reference sine** and **reference logarithm** (packages `verdant_reference_sine_*`, `verdant_reference_log_*`), consolidated on 24 Nov ("Consolidate ReferenceLogarithm into the unified quotient scope (VE-80)", VE 69e2322).
  - **tensor-execution** = 80 float primitives used by GGML ops: exp/log/logistic/GELU/erf/softplus/tanh chains, ALiBi-style `head_slope_*`, grouped Q8 dot, bit-packed products, delta-rule (gated delta state update), etc.
  - **tensor-encoding** = 13 GGML quantizer encoders (IQ3 fit/level/scale/score, importance grid, grouped six-bit, affine fields, signed truncation).
- Problem it targets: GGML-parity numerics for vTensor with machine-checked code generation.
- Where: VE app/src/F64Quotient.lex.tex; VE generated/tensor-quotient/result.json; generated packages total 176,980 lines of Rust across 360 certificate `.lex.tex` files (scripted count).
- Evidence: VERIFIED-CODE (certificate status read from result.json, all "kernel-checked"); SoftFloat/GGML agreement DOC-CLAIM via vTensor receipts.
- Baseline: Berkeley SoftFloat, GGML CPU.
- Status: live.
- Dates: 2026-11-22 → 2026-11-25 (softplus 22 Nov; erf/GELU 23 Nov; IQ3 and delta-rule 24 Nov; reference sine 25 Nov).
- Why kept: needed by vTensor (VT README.md:18-24).
- Depends on / feeds: MECH-infra-01.
- What went wrong: n/a. **Answer to the brief's question:** "tensor quotient" is IEEE-754 floating-point division (plus the transcendental reference functions that share its certificate). It is **not** related to R4's matmul-free compute, nor to UOR addressing or quotient spaces such as S³/S¹ → S²; its whole purpose is float parity, which uor-r4's CHARTER §3 forbids in serving.
- Open questions: none.

### MECH-infra-05: `coded_gemm` embedded small LM / intent router (verdant-engine)
- Aliases: `CodedSlmDirector`, "embedded `coded_gemm` language/intent model", `route-intent` CLI.
- What it is: a tiny language/intent model whose weights are sub-byte `Packed<Grid<16>,2>` codes, contracted with `coded_gemm` and used to route natural-language commands ("switch to software 16x16 tile raster") to engine actions.
- Problem it targets: local NL control of the engine inside a 120 KiB cold-boot budget.
- Where: VE README.md (Cybernetics row; CLI `route-intent`); VE crates/verdant-core (module `cybernetics`).
- Evidence: UNVERIFIED (no quality numbers found).
- Baseline: none.
- Status: unknown (shipped in site/CLI; no evaluation).
- Dates: Nov 2026.
- Why kept / dropped: not stated.
- Depends on / feeds: MECH-infra-03.
- What went wrong: inferred: an intent router, not a language model in R4's sense; no evidence of generation quality.
- Open questions: none.

### MECH-infra-06: UORC progressive streaming format (LOD0→LOD4)
- Aliases: `.uorc`, `uorc_decompress`, `pack_progressive_uorc_stream`, `DeltaUorcSnapshot`, `VDNT` snapshots.
- What it is: a progressive asset container: rank r ∈ {0..4}, resolution fraction resNumer/resDenom ∈ {1/8, 2/8, 5/8, 8/8, 16/8}, increasing work units, with LOD3 "lossless source" (bit-exact geometry, SHA-256 chain) and LOD4 a synthesized ultra-HD tier. A Lean-checked monotonicity predicate requires rank+1, strictly increasing resolution and work, and no lossy tier after a lossless one.
- Problem it targets: HD 3D streaming within a mobile cold-boot byte budget.
- Where: VE app/src/Tensor.lex.tex:204-232 (LOD specs), :425/:459 (transition predicates).
- Evidence: VERIFIED-CODE (spec); compression ratios not found.
- Status: live in VE; U4's verdant-3d template keeps `maxLodRank: 3, hdMaxLodRank: 4` constants only.
- Dates: 2026-11-15.
- Depends on / feeds: MECH-infra-35.
- What went wrong: n/a. Not a model-weight format.
- Open questions: does "UORC" relate to any UOR-Foundation codec spec? Not stated in VE.

### MECH-infra-07: `uorust` lift register (frontier)
- Aliases: `frontier.toml`, `uorust/register/1`, "lifted / residue".
- What it is: a register, written by the UORust tool, keyed by the κ of each product-code function, recording whether it is "lifted" to a proved claim or "residue" (with cause). A later projection that decides a lifted κ unlifted is refused (ratchet).
- Where: VE frontier.toml:1-30.
- Evidence: 621 of 1,922 functions lifted; 1,147 residue (arithmetic 21, call 210, form 335, signature 53, statements 23, type 499, width 6), 73 foreign, 81 effect (VERIFIED-CODE, file header). Earlier commits record 578→581→583 lifted (VE d460359, 1d442e9, 0001659, 22–23 Nov).
- Status: live.
- Depends on / feeds: UOR-Foundation/UORust (frameworks group).
- What went wrong: n/a; it is an honesty report (68% of product functions are not lifted).
- Open questions: none.

### MECH-infra-08: vRAM exact page-representation store
- Aliases: "Verdant store", representations Fill / Sparse / Palette (Packed) / Selector / Corrected / Raw (Literal), shared dense bases with sparse XOR residuals, tiled tensor programs.
- What it is: for each cold 4 KiB page p, enumerate candidate encodings r with decode(r) = p byte-for-byte and keep the smallest charged size. Uniform pages fit in the directory entry; sparse = fill + exceptions; palette = 4-bit nibble palette + exceptions; selector = 64×64 byte matrix where each row has a pair of byte values and one shared 64-bit column mask picks the member (128 + 8 bytes); shared bases: fingerprint proposes up to four candidate literal bases, full byte comparison, near matches stored as sparse XOR coordinate lists. High-entropy pages fall back to literal. A Lean theorem `chosen_is_minimum` proves the chooser returns the minimum charged size among {4096, s, p, m, e}.
- Problem it targets: more effective RAM/swap for workloads with redundant pages, without loss.
- Where: VR README.md:128-141; VR device/DESIGN.md, CAPACITY.md, OPTIMIZER.md; VR device/proof/runtime/Laws.lean (`chosen_is_minimum`, `cannot_discard_dirty_without_capture`).
- Evidence (128 MiB written and read back, README.md:136-141): repeated dense literals 128.51 → 1.78 MiB; four edits per recurrence 128.51 → 6.02 MiB; **independent pseudorandom pages 128.51 → 129.77 MiB** (no gain, slight overhead). In the mixed 8 MiB pager corpus (digit images, compressed kernel prefix, zeros) the selector representation matched **zero pages** (CAPACITY.md:42). DOC-CLAIM with committed measurement JSON.
- Baseline: pre-sharing store (commit 0d24329) and ordinary RAM.
- Status: live (packages vram-host 0.6.9, vram-kernel-dkms 0.1.5).
- Dates: repo 2026-11-23/24 (53 commits; version history 0.2.0–0.6.9 described in README predates the repo's own history, so the repo looks like a squashed import — inferred).
- Why kept: "Capacity gains depend on the data and the resident working set. … Both literal and modeled pages consume host RAM." (README.md, NBD section).
- Depends on / feeds: MECH-infra-09/10; ported as MECH-infra-30; VUI's pager cites vRAM commits (MECH-infra-20).
- What went wrong: for the "no memory footprint" goal, the root cause is information-theoretic: quantized model weights are high-entropy, which is exactly the "independent pseudorandom" case where vRAM gains nothing. Inferred.
- Open questions: none.

### MECH-infra-09: vRAM adaptive optimizer (dyadic tile factor search)
- Aliases: "operator tree", "regional credits", node cap.
- What it is: treat a page as a 64×64 matrix; search over the 49 distinct dyadic rectangles, each leaf stored literally, filled, or factored along an axis into equivalence classes of equal rows/columns (dictionary + packed one-hot index, 1–16 classes); cost = actual serialized bytes; publish only on strict decrease after double reconstruction. Cache the winning tree per 64-page region and refit it; after a failed probe skip 15 eligible captures before probing again.
- Where: VR device/OPTIMIZER.md:1-45.
- Evidence (128 distinct pages, OPTIMIZER.md table): factorable input F: 526,456 B at cap 0 → 88,824 B at cap 49 (capture 124.33 µs/page fixed, 81.55 µs adaptive); pseudorandom U: 526,456 B regardless (capture 43.34 µs fixed → 10.66 µs adaptive, i.e. the adaptive policy mainly limits wasted search). DOC-CLAIM.
- Baseline: node cap 0 / fixed policy.
- Status: live.
- Dates: Nov 2026.
- Depends on / feeds: MECH-infra-08, -10.
- What went wrong: n/a; the method explicitly admits "A skipped probe can miss a profitable one-off page."
- Open questions: whether the row/column class factorization is related to any R4 weight-codebook idea (none found).

### MECH-infra-10: Selector reconstruction as an integer contraction (`coded_gemm`) + LexLean word kernel
- What it is: a selector page is the integer product (64×2)·(2×64) with a one-hot right operand; on a fault the backend builds the operand in packed 4-bit form and calls Verdant's `contract_packed_animation_tracks`, which executes `uor_matmul::coded_gemm`, then checks all 4,096 outputs fit in bytes (32 KiB i64 transient buffer). The fast path replaces this with a LexLean-generated word kernel `contractWord(a,b,mask) = a ⊕ ((a ⊕ b) ∧ mask)`, with Lean theorems `contractWord_bit` and `contractWord_oneHot` proving per-bit selection equals the one-hot product.
- Where: VR device/CAPACITY.md:9-13; VR device/proof/runtime/Laws.lean:8-20.
- Evidence: restore cost 33.72 µs → 0.22 µs per 4 KiB page with the word kernel (OPTIMIZER.md:43). VERIFIED-CODE (theorems), timing DOC-CLAIM.
- Status: live (word kernel), matmul path retained for admission checks.
- Why: proved bit identity lets an XOR/AND/mask kernel replace a GEMM.
- Depends on / feeds: MECH-infra-03.
- What went wrong: n/a. Note for the thesis: this is a small, fully proved instance of "replace a one-hot matmul by bitwise selection", the same algebra R4 uses for ternary XOR/popcount serving (D97 reading of §3.3).
- Open questions: none.

### MECH-infra-11: vRAM host integration (DKMS swap, QEMU main-RAM backend, virtual DIMM, NBD swap)
- What it is: Linux kernel resident-swap driver (DKMS) sized from SMBIOS maximum; QEMU memory backend with userfaultfd capture/evict/refault, QMP `x-vram-reclaim`, hot-added virtual DIMM; NBD swap device.
- Where: VR README.md install sections; VR device/DESIGN.md.
- Evidence: 1 PiB logical store with sparse writes under a 64 MiB process limit (README.md:81); 1 GiB unique pseudorandom pages with 64 MiB address-space limit, all 262,144 pages in literal slots on disk (README.md:107); SQLite 80 MiB payload under a 40 MiB cgroup verified (README.md:124); selector capacity under a 32 MiB QEMU cgroup: structured 128 MiB vs ordinary 8/16 MiB, pseudorandom 16 vs 8/16 (CAPACITY.md table). DOC-CLAIM.
- Status: live.
- What went wrong: capacity comes from spilling to disk-backed literal slots or from structure in the data; neither is "no memory". Inferred.
- Depends on / feeds: none outside VR; kernel/QEMU code does not carry into a browser.

### MECH-infra-12: vRAM guest projection (compute on the page where it lives)
- Aliases: VR-28…VR-31, `--projection`, "streamed projection batches".
- What it is: a trusted guest asks the host to compute signed 64-element weight rows · a DIMM page through the packed Verdant matrix kernel and returns 64 sums, avoiding page restoration; batching amortizes publication (wire cost 768R + 4T + 20 bytes vs 788R scalar; Lean proves batching wins for R ≥ 2).
- Where: VR docs/device-verification.md:238-262.
- Evidence: 64 rows on local KVM: 512.615 ms repeated scalar → 24.120 ms batched; **restore once and compute in guest 13.330 ms; resident page 1.157 ms** (device-verification.md:262). DOC-CLAIM.
- Baseline: in-guest computation.
- Status: live but dominated; "The offline model selected restore at each tested width and resident computation wherever the guest owned a copy."
- What went wrong: near-memory compute lost to restore-and-compute at every measured width; the projection route is never chosen by its own selector.
- Depends on / feeds: MECH-infra-08, -03.

### MECH-infra-13: Stitch 2-of-3 XOR parity custody with SHA-256 commitments
- Aliases: `STCH`, "fragments A, B, A⊕B", `stitch-shard` / `stitch-recover`.
- What it is: object o is committed by SHA-256 over a canonical manifest; split into halves A, B and parity P = A ⊕ B; any two distinct compatible fragments reconstruct o, which is re-hashed before acceptance. Placement acknowledgements bind checked bytes to a holder; repair as peers churn.
- Where: ST README.md "Recover an object"; ST docs/prism-model.md.
- Evidence: legacy simulation (not field evidence): with 0 initial nodes remaining, XOR parity retained 24/24 objects at 1.5× storage vs 0/24 for reactive mirror R=3 (ST docs/legacy-benchmarks.md, storage table). DOC-CLAIM, simulation.
- Status: live in ST; adopted by VE (`StitchFragment`, multiplayer custody), VUI (later generalized to `STCH2_RS` 4-of-8, MECH-infra-22) and U4 for UORR4V13 weight packs (MECH-infra-31).
- Dates: upstream Syntra Labs; fork 2026-11-09.
- What went wrong: n/a; the README's nonclaims are explicit ("does not … guarantee survival after every copy is lost").

### MECH-infra-14: Stitch deterministic replayable jobs over UOR ring operations
- What it is: a job checkpoint carries program, input and state; the receiver replays it through model-derived ring operations before continuing, refusing impossible states. Programs are UOR `PrimitiveOp` sequences in Z/2ⁿZ (n ∈ {8,16,32,64,128}); v2 programs track byte width for CONCAT (value = left·2^{|right|} + right) and full-width modular POW.
- Where: ST docs/uor-primitives.md (pins UOR-Framework 0.5.2 at 51c01382; `uor-foundation = "0.5.2"` in Cargo).
- Evidence: legacy simulation: survival-checkpointed UOR trace 480 ring ops, 0 wasted, vs 660/180 for restart (legacy-benchmarks.md). DOC-CLAIM.
- Status: live (scope: pure ring programs only, "not arbitrary Linux VM effects").
- Depends on / feeds: UOR-Framework (frameworks group). Direct evidence that the UOR ring kernel was used as a compute substrate outside R4.
- What went wrong: the UOR pipeline's unary path clamps to u64 (pipeline.rs:5068-5099); stitch deliberately diverges from it (uor-primitives.md).

### MECH-infra-15: Stitch signalling and DataChannel framing (`stitch.signal/1`, `stitch.channel/1`, ntfy framing)
- What it is: canonical-JSON (JCS) signalling messages signed with per-session Ed25519 keys, kinds {announce, hello, ready, offer, answer, ice}, carried over a public ntfy topic (framed `stitch/1` messages ≤ 4,096 B chunks with domain-separated SHA-256 channel and message hashes) or a same-origin BroadcastChannel — "discovery transports, not trusted identity providers". Data over reliable ordered WebRTC DataChannels advertising `stitch.channel/1`; logical envelope ≤ 524,288 B, 65,536-B scheduling quantum, per-channel ≤ 1 MiB buffered, poison-and-close on any framing error.
- Where: ST docs/channel-flow.md, docs/relay-framing.md.
- Evidence: 14 Chromium scenarios incl. "authenticated WebRTC recovery" on one input revision (ST README.md:69). VERIFIED-LOG claim (CI run cited, not re-run). Pre-registered falsification contract: C1 (≥30 live NAT trials) **UNTESTED**, C2 **BLOCKED** (ST CONTRACT.json).
- Status: live in ST; ported (subset) as U4 `stitch-network.mjs` (MECH-infra-31); **not** used by R4 (MECH-infra-33).
- What went wrong: physical NAT/WebRTC qualification never done; U4's port uses `iceServers: []` (no STUN), so only same-host/LAN peers connect (VERIFIED: U4 shell/stitch-network.mjs:281). R4 has no `RTCPeerConnection` in `src/`; its only WebRTC mention is a comment (R4 src/engine/vmNetworking.ts:8).

### MECH-infra-16: Prism id — login-free identity with κ addressing
- What it is: an identity that "comes into being in the browser the first time it is used"; its id is the κ of its genesis record, κ = `sha256:` + hex SHA-256 of **uor-addr canonical JSON** (RFC 8785 shape, NFC-required strings, integer-only, members ordered by UTF-8 bytes). Devices link by an out-of-band ceremony; every authorization decision calls the generated `Stitch.PrismId` model binding; sync over ntfy topics derived from shared secrets.
- Where: ST docs/prism-id.md, docs/prism-id-threat-model.md (objectives O1–O6, STRIDE rows); VE identity/PROTOCOL.md (`prism/identity/4`, copied from stitch); U4 web/studio/foundry/identity/prism-id.mjs (generated from stitch `68a9222`, 2,777 lines; lock `identity/stitch.lock`).
- Evidence: VERIFIED-CODE (generated module and lock present in U4, added 2026-11-22 in U4 d530aa071).
- Status: live; replaced identity/1–3 (passkeys; id.uor.foundation registry) per VE identity/PROTOCOL.md.
- Depends on / feeds: UOR-ADDR (MECH-infra-37); U4 Foundry frame.
- What went wrong: n/a; relies on a commercial relay (ntfy.sh), which VUI's GitHub-removal checklist plans to remove.

### MECH-infra-17: Stitch v86 Linux guest and its vendor provenance
- What it is: v86 (x86 emulator in JS/WASM, revision 1e4f43c9) + SeaBIOS/VGABIOS + a qualified Buildroot Linux 6.18.7 i686 bzImage (8,053,248 B, SHA-256 313a6b54…), 64 MiB RAM, serial console, NE2000 Ethernet bridged over the mesh; 9p workspace.
- Where: ST docs/vendor-provenance.md; ST vendor/{v86,seabios,guest}; ST docs/guest-browser-qualification.md.
- Evidence: VERIFIED-CODE: R4's five files are byte-identical to ST's (libv86.js b80fba71…, v86.wasm abd51298…, seabios.bin 73e3f359…, vgabios.bin a4bc0d80…, buildroot-bzimage.bin 313a6b54…; SHA-256 computed here). U4 pins the same five by raw URL to ST `1607d53` (U4 web/studio/foundry-assets.lock.json assets[53–57]).
- Status: live in ST, U4 (D90: Linux 6.18.7 primary, uor-r4-mvm secondary) and R4 (default engine `linux-v86`).
- Why kept: D90 (22 Nov), Casey verbatim: "Boot real Linux 6.18.7 (afflom/stitch v86 + 9p synced to Studio /workspace + Stitch Ed25519 WebRTC & host-fetch networking), keeping uor-r4-mvm RV64IMAC available as a lightweight secondary mode" (U4 docs/integration/DECISIONS.md D90).
- What went wrong: **licence packaging**. ST says the binaries may be redistributed "only together with" `vendor/v86/`, complete `vendor/seabios/` source and `vendor/guest/SOURCE-NOTICE.md` (vendor-provenance.md "Current disposition"). R4 `public/` contains no notice, licence or source file (VERIFIED: `find` found none). U4 fetches by URL; no `SOURCE-NOTICE` found in U4 either. ST itself has no root LICENSE file (licence stated only in README and package.json "MIT"). Practical limits: i686, single core, 64 MiB.
- Open questions: who owns GPL/LGPL compliance for the deployed Studios.

### MECH-infra-18: Stitch refresh schedulers and pre-registered falsification contract
- What it is: Layer 2 schedulers for liveness refresh (fixed TTL/2, AIMD, Poisson-survival, entropy-hysteresis, budget-paced survival with refresh rate ∝ √λ̂ from a Cauchy–Schwarz argument) and a frozen `CONTRACT.json` (C1–C10 thresholds, claim statuses).
- Where: ST docs/legacy-benchmarks.md; ST CONTRACT.json.
- Evidence (simulation, equal budget 30 refreshes/600 s): budget-paced survival 70.83% availability vs AIMD 69.83%, fixed 66.17%; unpaced Poisson and entropy variants "Refuted by C3". DOC-CLAIM, simulation only.
- Status: historical ("retained for comparison", "not field evidence").
- What went wrong: simulation never followed by field trials (C1 UNTESTED).

### MECH-infra-19: VerdantUI in-browser GGUF runtime and runtime-built WASM SIMD
- Aliases: `llamaRuntime.ts` (6,317 lines), `verdantWasmSimd.ts` (9,361 lines), `vtensorProvider.ts` (2,519 lines, TS re-implementation of the vTensor provider contract, not the Rust crate), `vtensorThreadPool.ts`.
- What it is: a llama.cpp-style host in TypeScript; a WASM module assembled at runtime by a `FuncBuilder` with SIMD128 and Relaxed-SIMD (Q8 dot via `i32x4.relaxed_dot_i8x16_i7x16_add_s`), multi-threaded when cross-origin isolated (MECH-infra-21); DEC-019 also names a 610-tensor SDXS-512 UNet and TAESD on F16/Q8_0 WASM SIMD.
- Where: VUI src/engine/*.ts (file sizes counted here).
- Evidence: **no throughput number**: `MEAS-INFERENCE-THROUGHPUT` is `open` (VUI CONFORMANCE.md:164). UNVERIFIED performance.
- Status: superseded in product focus by the messaging pivot (MECH-infra-22); code still present.
- Why: DEC-005 (25 Nov): "The multi-threaded implementation is required."
- Depends on / feeds: R4 `wasmSimdTernaryKernel.ts` is "Inspired by afflom/VerdantUI (verdantWasmSimd.ts FuncBuilder, Relaxed-SIMD probe, and 6-instruction hsum4Rows transpose)" (R4 src/engine/wasmSimdTernaryKernel.ts:4) — MECH-infra-34. U4: owner 5 Dec, verbatim: "if the underlying pieces of verdant enable a platform where llama.cpp can run qwen3 4b then it's worth looking at what we can steal and incorporate into our own geometric explorations" (U4 docs/decisions/owner-decisions.json `2026-12-05-contract2`).
- What went wrong: float transformer runtime; conflicts with U4 CHARTER §3 for served models. No measured tok/s.

### MECH-infra-20: VerdantUI OPFS "virtual DIMM" weight pager and tiered KV pager
- What it is: `vramWeightPager.ts` (1,594 lines) pages GGUF layer frames, single-row embeddings and row-striped LM-head tiles from an OPFS-backed `VramBackingStore` into a bounded wasm32 arena "with zero intermediate JS copies", aimed at 1B–7B+ models (residency modes `resident-all` | `opfs-paged`); it cites four vRAM commits (live-extent indexing, slot coalescing, batched projections, allocation-free reclaim). `vramKvPager.ts` (1,811 lines) keeps KV hot F32 / warm Q8 / cold Q4; DEC-019 adds 64-token KV page checkpoints. Also `vramCasStore`, `vramSwapPolicy`, `vramUnifiedStore`.
- Where: VUI src/engine/vramWeightPager.ts:1-13.
- Evidence: UNVERIFIED (tests exist; no measured memory or speed found).
- Status: code present; not ported to U4 or R4 (U4 ARCHITECTURE-GAP-ANALYSIS.md:138 lists it as "adoptable under D94").
- What went wrong: inferred: it is storage-heavy/RAM-light paging, which bounds the arena but pays OPFS read bandwidth per token for paged layers; it does not create a "no memory footprint" model.
- Open questions: none.

### MECH-infra-21: Cross-origin isolation and local host scripts
- What it is: VUI `public/coi-serviceworker.js` (its own implementation; COOP same-origin, COEP credentialless/require-corp, also an offline PWA precache) enabling SharedArrayBuffer for wasm threads; `scripts/verdant-host.ts` (Node built-ins only: serves `dist/` with COOP/COEP/CORP, `/_verdant/health|mcp|sync`, OTLP JSONL); `verdant-mcp-server.ts` (stdio MCP); `verdant-webrtc-seeder.ts` (headless Chrome as a native WebRTC peer).
- Where: VUI public/coi-serviceworker.js:1-32; VUI scripts/.
- Evidence: VERIFIED-CODE (headers). No OpenAI-compatible `/v1/chat/completions` exists in VUI (grep found none).
- Status: live in VUI. **Correction to the survey:** U4's `web/studio/coi-serviceworker.js` is upstream "coi-serviceworker v0.1.7 - Guido Zuidhof" (MIT), not VUI's. R4 has none.
- Depends on / feeds: browser-local API options (survey 04-infra).

### MECH-infra-22: VerdantUI product pivot: Prism-governed, mirror-only, messaging platform with STCH2_RS 4-of-8
- What it is: from 25–28 Nov VUI was re-specified by owner decisions (DEC-001…DEC-026) into a client-only (no server, DEC-001), no-WebGPU (DEC-002) app whose every part is a Verdant Prism rendered by "the Observer"; hosted mirror-only with Reed–Solomon `STCH2_RS` 4-of-8 shards, OPFS custody and WebRTC `verdant-kernel-v1` peer exchange (DEC-022); then a messaging platform with the agent as a contact (DEC-025) and Spaces (DEC-026). The GitHub-removal checklist plans to drop GitHub/Gist/ntfy.sh couplings.
- Where: VUI docs/owner-decisions.md; VUI CHANGELOG.md (v0.14.0–v0.15.3); VUI docs/github-removal-checklist.md.
- Evidence: DOC-CLAIM. Release v0.18.35 on 2026-12-06 (VUI b1bd7ff).
- Status: live (VUI's current direction).
- What went wrong: inferred scope drift: a local-AI workbench became a messaging/governance product within four days, which is why U4 treated it only as a parts bin.

### MECH-infra-23: Verdant Studio — bot-operated, citation-admitted requirements model
- What it is: a Prism model of "video-game Lifecycle Management". The repository changes only through an `operate` GitHub workflow (`next`, `admit`, `stage-bindings`, `record-decision`, `agenda`, `publish`, `propose-command`, …) run by the `afflom-verdant-studio[bot]` App; every construct is admitted by `admit : Citation → Decl` with exactly three citation kinds — **Std** (a sha256-pinned standard), **Req** (ISO 29148 stakeholder requirement = an owner decision quoted verbatim) and **Der** (a derivation citing already-admitted constructs, so chains are well-founded and end in Std or Req). `app/src/Catalog` holds 463 LexLean encodings of external standards (e.g. Apple HIG topics, ACES display views).
- Where: VS README.md; VS docs/verdant-studio-plan.md (v4, 23 Nov, "Fatelines project"); VS docs/owner-decisions.md.
- Evidence: VERIFIED (git): 489 of 581 commits by the bot App, 71 Alex Flom, 20 Claude.
- Status: live.
- Why: REQ-AGENT-IDENTITY (23 Nov): "The Verdant Studio workspace needs its own identity that is not mine … The agent must not interact with the workspace except through its API". REQ-ENGINE-RUNTIME-ONLY: "the original verdant-studio model from github.com/afflom/verdant-engine is contrived and just a proof-of-concept".
- Depends on / feeds: MECH-infra-24; VUI DEC-021 rebases onto this discipline.
- What went wrong: n/a; product scope (game lifecycle) is unrelated to R4.

### MECH-infra-24: `verdant_studio` certified planning backend inside uor-r4 `core.wasm`
- What it is: VS's LexLean-generated Rust (`rust-std` profile) vendored verbatim into U4 Studio core and run by an in-memory virtual-FS effect driver (`verdant_driver.rs`, refuses `..`, paths outside `/workspace`, process spawning; ≤250,000 steps, ≤512 KiB VFS), exposed to the agent as the `verdant_plan` tool.
- Where: U4 web/studio/foundry/studio/core/src/verdant_studio.rs (852,859 B, SHA-256 1642b587…), verdant_driver.rs, verdant_provenance.json; U4 shell/r4-agent-loop.mjs:64.
- Evidence: VERIFIED-CODE. The vendored hash equals `verdant_provenance.json` `src/lib.rs`; VS HEAD's `certified/packages/rust-std/verdant_studio/src/lib.rs` is now 699,985 B (SHA-256 6c750424…), so U4 carries an older snapshot.
- Status: live in U4 Studio; absent from R4.
- Dates: U4 6d8ab402e, 2026-11-25 (Stage A2, antigravity-37).
- What went wrong: n/a; inferred: a game-lifecycle planner is an odd fit for a model-programme Studio, kept as a "plan/agenda" tool.

### MECH-infra-25: UOR Containers — native MCP workspace over κ-addressed blocks
- What it is: `./run --address 127.0.0.1 --port 8765` starts a native x86-64 bootstrap that instantiates a "Run" WASM (rendered from `prisms/run.json`) serving the specification at `/` and MCP Streamable HTTP at `/mcp`. Blocks are canonical DAG-CBOR maps {data, next?} with κ = BLAKE3-256 over the encoded map (≤262,144-byte payload) and CIDv1 links; JSON member Prisms use the UOR-ADDR JSON realization's BLAKE3 axis. Signed release channels (keyless signature, proposer attestation, independent IPFS gateway observations), IPFS/IPNI publication, federated block peers, generated Python client. Normative requirements UOR-01…UOR-16.
- Where: CT README.md; CT SPECIFICATION.md (171 KB); CT media/object-space-resolver.md (RES-04, RES-06).
- Evidence: VERIFIED-CODE (spec text); no measurements.
- Status: draft ("Draft workspace revision 3971…"); **no LICENSE file** (VERIFIED).
- Dates: 2026-12-08/09, 72 commits, all "Alex Flom".
- What R4/U4 took: nothing (0 references in either).
- Depends on / feeds: UOR-ADDR (MECH-infra-37).
- What went wrong: unlicensed; not integrated.

### MECH-infra-26: Containers OpenTelemetry Prism
- What it is: authorized `verify_revision` calls are recorded as local OTLP-JSON traces stored as κ blocks; W3C `traceparent` accepted but grants no authority; attributes exclude arguments, credentials, payloads (OTEL-01…OTEL-04).
- Where: CT media/otel.md.
- Evidence: DOC-CLAIM. Status: draft.
- Depends on / feeds: contrast MECH-infra-36.

### MECH-infra-27: tinylabscom/mvm — native microVM manager
- Aliases: `mvmctl`, `mvmd` (proprietary fleet side), SDKs `pip install mvm`, `@runmvm/mvm`, `mvm-client`.
- What it is: each workload runs under its own Linux kernel: Firecracker on Linux/KVM, an in-house HVF backend on macOS 26+ Apple Silicon. Guests have no network device; all traffic goes over vsock to a per-VM host process that enforces default-deny egress and substitutes secret placeholders. Every launch is a signed execution plan recorded in a hash-chained audit log; no SSH. Warm standby pool; a standby claim must reach the guest in < 300 ms or it is refused.
- Where: MVM README.md:1-70; MVM specs/adrs/001, 014, 023.
- Evidence: DOC-CLAIM (claim witnesses in CI; not run here). 5,730 commits, 1,200 tags.
- Status: live (third-party). Used by **SpiralCore** natively (05-spiralcore group). In U4: one smoke script (`projects/spiralcore/wire/tools/wire_interposer_linux_smoke_via_mvm.sh`). In R4: nothing.
- Dates: 2026-05-07 → 2026-12-08. Authorship: "Ari" 5,652 commits, Anna Neyzberg 68, Copilot 7, Zaki Manian 2.
- What went wrong (for the programme): **name collision.** The Studio "MVM" is `uor-r4-mvm`, an RV64IMAC interpreter vendored from `Casey-allard/lexlean-r4` `288e2677` (U4 crates/uor-r4-mvm/README.md "Upstream provenance"); it shares design ideas (vsock-only, `{{MVM_SECRET:…}}` placeholders) but no code with tinylabscom/mvm. R4 ships its build as `public/vm/pkg-mvm/uor_r4_mvm_bg.wasm` (SHA-256 450c15c7…), with no source in R4.

### MECH-infra-28: mvm WebLinux browser backend (ADR-049) and WASI demo
- What it is: ADR-049 (Accepted 2026-08-15) makes a browser-hosted system emulator (QEMU-Wasm class) a first-class backend and local builder; the existing `web/mvm-demo` is a direct-WASI demo "not a Linux kernel or a security boundary"; `web/weblinux-demo` needs COOP/COEP (SharedArrayBuffer).
- Where: MVM specs/adrs/049-weblinux-browser-backend-and-local-builder.md ("Backing: preview, Validation: none").
- Evidence: DOC-CLAIM; validation none.
- Status: proposed/preview.
- What went wrong: none for mvm; for R4 it means there is no real tinylabs MVM that runs in the web Studio.

### MECH-infra-29: mvm UOR-ADDR workload addresses and SpiralCore canonical path
- What it is: `WorkloadAddress` = `sha256:<hex>` of the UOR-ADDR JSON realization (RFC 8785), tested against 12 published UOR-ADDR byte-identity fixtures; ADR-062 §8 "UOR-ADDR and SpiralCore optimize the canonical path": reuse SpiralCore's object core and transport before another QUIC/TLS stack; "UOR-ADDR supplies typed canonical identity, not compression or access rights"; "no codec saving is assumed".
- Where: MVM crates/mvm-core/src/workload_address.rs:4-26, :375-394; MVM specs/adrs/062-workload-actor-lifecycle-and-causal-evidence.md:1045-1075; MVM CHANGELOG.md 0.18.0-rc.1 (2026-09-06: "Pin UOR-ADDR conformance vectors", "UOR Framework integration exploration").
- Evidence: VERIFIED-CODE (address module, fixtures); API introduced 2026-08-27 (MVM 8815f5540); SpiralCore section folded 2026-12-02 (MVM 75cb61cf3).
- Status: live (addresses); SpiralCore integration proposed.
- Depends on / feeds: MECH-infra-37; SpiralCore (05 group: `spiralcore-mvm-*` crates, and SpiralCore branches named `codex/ari-…`).
- What went wrong: n/a.

### MECH-infra-30: uor-r4 pure-integer vRAM page store (`vram_store.rs` / `vram-store.mjs`)
- What it is: a dependency-free, float-free Rust port inside `core.wasm` of vRAM's representations: Fill, periodically folded/shifted **Repeated** (new), Sparse, 64×64 Selector and Corrected, top-16 nibble Packed, content-addressed Shared literal pool and Residual deltas with weak reclamation; each candidate decoded and compared before admission. JS wrapper: 7 representations, chunked >16 MiB transfers, page-aligned blob allocator. It does not port vRAM's tensor-program factor search or kernel/QEMU code.
- Where: U4 web/studio/foundry/studio/core/src/vram_store.rs:1-25 (59,058 B); shell/vram-store.mjs:1-25; used in shell/uor-v13-worker.mjs:315-370.
- Evidence: VERIFIED-CODE. Use: `createVramStore(exports, { maxPages: 262144, maxBackingBytes: 128 MiB })` as a **fallback** home for downloaded UORR4V13 weight packs when caching is unavailable ("Fall back to direct memory map if vRAM store reaches its backing cap").
- Status: live in U4; absent from R4.
- Dates: U4 5c7f71d67, 2026-11-25 (Stage A3, antigravity-38). A SIMD128 vectorization is planned (vtensor-quarantine doc §3.2).
- What went wrong: inferred: weight packs are high-entropy, so this path will mostly store Shared/literal pages (the "independent pages" case, MECH-infra-08); it bounds and deduplicates, it does not shrink a model.

### MECH-infra-31: uor-r4 Stitch adoption: Linux VM host, peer networking, parity-protected weight packs
- What it is: (a) `linux-vm-host.mjs` boots stitch's v86 + Linux 6.18.7, syncs `/workspace` host9p ↔ IndexedDB, bridges ttyS0 to xterm.js and NE2000 frames into Stitch networking; (b) `stitch-network.mjs` implements `stitch.signal/1` (Ed25519 identity, replay-protected signalling, `stitch://` fetch ≤8,192 B, NE2000 relay), opt-in with "Zero external network traffic … on boot"; (c) the UORR4V13 worker "Downloads and verifies Stitch 2-of-3 packs … self-heals damaged shards via `v13_stitch_recover_pair`".
- Where: U4 web/studio/foundry/studio/shell/linux-vm-host.mjs, stitch-network.mjs:1-10, uor-v13-worker.mjs:2-3, :707-757.
- Evidence: VERIFIED-CODE. Added 2026-11-23 (U4 a9d8a35aa, Stage 3, #4194).
- Status: live in U4.
- Why: D90 (above).
- Depends on / feeds: MECH-infra-13, -15, -17. Note: the UORR4V13 lane is the D90/D91 Qwen3 transformer exemption, not the native R4 model.

### MECH-infra-32: uor-r4 vTensor quarantine and pure-integer SIMD128 auditor rule
- What it is: the binding boundary (MECH-infra-01 "Why dropped") plus a plan: browser acceleration only through integer WASM SIMD128; `scripts/audit_zero_matmul_wasm.py` must decode `0xFD` sub-opcodes, allow integer lanes (incl. `i32x4.dot_i16x8_s`), and fail on any `f32x4.*`/`f64x2.*`/relaxed-SIMD float opcode; runtime probe `detectWasmCapabilities()` validates a 64-byte integer-only module.
- Where: U4 docs/integration/vtensor-quarantine-and-wasm-simd.md §2–§3.
- Evidence: DOC + "Status (#4620): done for the uor-r4-integer engine" (SIMD128 + scalar builds, differential suite `web/studio/verify_wasm_simd_parity.mjs`).
- Status: live. D94 (30 Nov) later admits bounded integer dot products in routing/KV/heads; D97 (7 Dec) allows float in training only. Neither readmits vTensor into serving.
- Dates: 2026-11-25 (U4 7d52854e7, antigravity-40).
- What went wrong: n/a; contrast MECH-infra-34 (R4's kernel uses float relaxed FMA).

### MECH-infra-33: R4's vendored VM assets and "Stitch P2P" stub
- What it is: R4 `public/vm/v86/*` and `public/vm/images/buildroot-bzimage.bin` are stitch's files (byte-identical); R4's `vmNetworking.ts` `StitchP2pBridge` uses only `BroadcastChannel('uor-stitch-p2p:<channel>')` (same browser profile); the UI labels it "Stitch Browser Channel (BroadcastChannel LAN)" (R4 src/components/WorkspaceTerminalDrawer.tsx:1047).
- Where: R4 public/vm/; R4 src/engine/vmNetworking.ts; R4 src/engine/browserVmRouter.ts (+ test lines 48-113).
- Evidence: VERIFIED-CODE (hashes computed here). Assets introduced 2026-12-08 (R4 8d15a8f) and VM router 2026-12-12 (R4 a6b44d5).
- Status: live in R4.
- What went wrong: no Ed25519, no WebRTC, no cross-machine reach despite the "Stitch" name; GPL/LGPL notices missing (MECH-infra-17).

### MECH-infra-34: R4 WASM SIMD ternary popcount kernel ("inspired by VerdantUI")
- What it is: `wasmSimdTernaryKernel.ts` computes ternary-weight × 4-bit-activation block dots with `i8x16.popcnt` Horner plane fusion — for each byte, d_a = popcnt(w ∧ x_a) − 2·popcnt(w ∧ x_a ∧ diffSign) ∈ [−8, 8], s = ((d₃·2 + d₂)·2 + d₁)·2 + d₀ ∈ [−120, 120] — then two pairwise extends into i32x4; final scaling uses "Hardware FMA via WebAssembly Relaxed SIMD (`f32x4.relaxed_madd`) … with automatic fallback to standard SIMD128 (`f32x4.mul` + `f32x4.add`)".
- Where: R4 src/engine/wasmSimdTernaryKernel.ts:1-20.
- Evidence: VERIFIED-CODE (header); speed not measured here.
- Status: live in R4.
- What went wrong: inferred: the float lanes would fail U4's zero-matmul/float auditor (MECH-infra-32) if R4 were held to CHARTER §3/§3.6 integer serving. The idea borrowed from VUI is the builder/probe/reduction pattern, not code.
- Open questions: is R4's served path meant to be bound by U4 CHARTER §3.6 (integer-only serving)?

### MECH-infra-35: uor-r4 `verdant-3d` app template
- What it is: a sandboxed WebGL2 + Canvas2D "Orbital Beacon Arena" template adapted from VE `site/prism-bridge-meta.mjs`, `site/scene-renderer.mjs`, `templates/browser-3d-starter/game.mjs`, "under strict CHARTER §3 quarantine (zero external tensor crates, zero external CDN deps)", with VE constants copied (CSM splits, modal bar numerators, tile edge 16, 4,608 walkable polygons).
- Where: U4 web/studio/foundry/studio/shell/verdant-3d-template.mjs:1-25.
- Evidence: VERIFIED-CODE. Added 2026-11-25 (U4 650e86c3b, Stage A4).
- Status: live (Studio app scaffolder).
- What went wrong: n/a; not on the model path.

### MECH-infra-36: OpenTelemetry in the programme (operator not used)
- What it is: R4 `src/engine/telemetry.ts` builds an "OpenTelemetry (W3C TraceContext / OTLP-compatible) + UOR Canonical Addressing Tracer" and `exportTraceToOtlpJson` (line 1004) emits `resourceSpans` with `gen_ai.*` and `uor.runtime.backend` attributes, including Hopf coordinates as span data; U4 has one opt-in loopback collector experiment (`projects/uor-cuda-inverted-file/examples/otel/README.md`, Collector Contrib 0.164.0) and a Studio telemetry panel; CT stores OTLP JSON as κ blocks (MECH-infra-26).
- Where: as above.
- Evidence: VERIFIED-CODE: **zero** references to `opentelemetry-operator` in R4 or U4 (grep). The operator (Kubernetes CRDs for Collectors and auto-instrumentation) is unrelated to anything that runs today.
- Status: R4 formatter live; operator: not referenced.
- What went wrong: n/a; the operator's presence on the repo list has no code-level reason.
- Open questions: is a hosted Kubernetes serving tier planned?

### MECH-infra-37: UOR-ADDR κ as the shared addressing substrate (cross-cutting)
- What it is: one content-identity convention reused across infrastructure, with hash "axes": stitch/Prism id κ = sha256 over uor-addr canonical JSON (MECH-infra-16); containers κ = BLAKE3 axis of the UOR-ADDR JSON realization and BLAKE3-256 over DAG-CBOR blocks (MECH-infra-25); mvm `WorkloadAddress` = sha256 UOR-ADDR JSON realization with 12 published fixtures (MECH-infra-29); LexLean/prism-code artifact identities are `blake3:` κ labels (VE generated/*/result.json); uor-r4 vendors `third_party/uor-addr-0.2.0`.
- Where: as cited.
- Evidence: VERIFIED-CODE in each repo.
- Status: live.
- Why: mvm ADR-062: "UOR-ADDR supplies typed canonical identity, not compression or access rights."
- Depends on / feeds: UOR-Framework / uor-addr (frameworks group); R4 telemetry's "UOR Canonical Addressing".
- What went wrong: two incompatible canonical-JSON forms coexist in stitch (UTF-16 ordering in docs/canonical-json.md vs UTF-8 ordering + NFC in uor-addr κ; ST docs/prism-id.md "Kappa").
- Open questions: is UOR-ADDR the addressing the "prime router" uses for tokens/objects, or only for artifacts? (To reconcile with the uor-r4 and frameworks groups.)

### MECH-infra-38: Prism/LexLean template contract governance (`uor/template-contract/2`, rules R1–R6)
- What it is: every claim is registered in `model/ids.toml` with an honesty level, specified by one Gherkin scenario, and, for `build` claims, proved by named Lean theorems in the same `prism-code check` run; registered failures need replayed refusal vectors; `template.lock` binds policy files by BLAKE3 label; planted defects demonstrate gates can fail.
- Where: VS README.md "UOR Prism template"; VT/VE/VR AGENTS.md, TEMPLATE-CONTRACT.md; U4 AGENTS.md:23 ("Adapted from `uor/template-contract/2` (the `afflom/verdantUI` standard) on 5 Dec 2026 … They do not change CHARTER §3 … where they disagree, CHARTER wins").
- Evidence: VERIFIED-CODE (files present).
- Status: live in all afflom repos; adopted by U4 on 2026-12-05.
- Depends on / feeds: PrismPM / LexLean (frameworks group).
- What went wrong: inferred risk visible in this slice: proofs are of *models and translations* (preservation, admission rules), while numerical, performance and network claims rest on tests and simulations; stitch and vTensor both say so explicitly ("A theorem proves the stated rule about the model. It does not prove the cryptography, the browser, or the platform", ST prism-id-threat-model.md).

## 4. Results table

Evidence classes: DOC-CLAIM = stated in a committed doc with a committed receipt or run link that I did not re-run; VERIFIED-CODE = I checked the file/hash myself; SIM = simulation the source itself labels non-field.

| # | Metric | Value | Baseline / control | Line / repo | Date | Source | Evidence |
|---|---|---|---|---|---|---|---|
| 1 | GGML factory cases passed | 27,755 / 27,755 | GGML CPU backend | vTensor @ llama.cpp 9a080f44 | ≤2026-11-25 | VT README.md:16; verification/ggml-factory-inventory.json | DOC-CLAIM |
| 2 | Factory nodes assigned to vTensor as sole provider | 86,647 / 86,647 | stock GGML scheduler | vTensor | ≤2026-11-25 | VT README.md:16 | DOC-CLAIM |
| 3 | SoftFloat comparisons (F64 add, F32 widen/narrow, count conv.) | 1,213,940 pass | Berkeley SoftFloat | Verdant via vTensor | Nov 2026 | VT README.md:21 | DOC-CLAIM |
| 4 | Storage-conversion comparisons F32/F16/BF16 | 1,397,260 pass | GGML CPU | Verdant | Nov 2026 | VT README.md (Current evidence prose) | DOC-CLAIM |
| 5 | Installed-plugin outputs (GPT-2 Q2_K, Mamba, 6-layer Llama; 8 tokens) | byte-identical | GGML CPU plugin | vTensor f18c4800 | Nov 2026 | VT verification/llama-installed-provider.json | DOC-CLAIM |
| 6 | stories15M max abs logit error (prefill + 2 decode) | < 8×10⁻⁶ | GGML reference top token | vTensor VT-58 | Nov 2026 | VT README.md:126 | DOC-CLAIM |
| 7 | Contract group wall time | 25.55 s (43 passes + VT-02 refusal), "not controlled benchmarks" | none | vTensor | Nov 2026 | VT README.md:212 | DOC-CLAIM |
| 8 | Non-Prism source lines vs ceiling | 11,738 vs 10,549 (VT-51); 12,515 → ≤10,549 still to recover | own ratchet | vTensor | Nov 2026 | VT README.md:232; BURNDOWN.md | DOC-CLAIM |
| 9 | Generated certified roots (all "kernel-checked") | execution 80, quotient 27, encoding 13; 176,980 generated Rust lines | n/a | verdant-engine 8b0e70a | 2026-11-22…25 | VE generated/*/result.json (scripted) | VERIFIED-CODE |
| 10 | Product functions lifted to proved claims | 621 / 1,922 (1,147 residue, 73 foreign, 81 effect) | earlier 578→583 | verdant-engine | 2026-11-29 | VE frontier.toml:7-26 | VERIFIED-CODE |
| 11 | Store size, 128 MiB repeated dense pages | 1.78 MiB | 128.51 MiB pre-sharing store | vRAM 0.2.0 | Nov 2026 | VR README.md:138 | DOC-CLAIM |
| 12 | Store size, 128 MiB pages with 4 edits/recurrence | 6.02 MiB | 128.51 MiB | vRAM 0.2.0 | Nov 2026 | VR README.md:139 | DOC-CLAIM |
| 13 | Store size, 128 MiB independent pseudorandom pages | **129.77 MiB** | 128.51 MiB | vRAM 0.2.0 | Nov 2026 | VR README.md:140 | DOC-CLAIM |
| 14 | Median write time, 128 MiB edited workload | 176.7 → 70.2 ms (6 paired runs); colliding control 43.2 → 45.4 ms | prior version | vRAM 0.4.1 | Nov 2026 | VR README.md:109 | DOC-CLAIM |
| 15 | Logical store under 64 MiB process limit | 1 PiB sparse; 1 GiB fully independent (262,144 literal pages on disk) | n/a | vRAM 0.5.0 | Nov 2026 | VR README.md:81, :107 | DOC-CLAIM |
| 16 | SQLite in-memory DB under 40 MiB cgroup | 20,480 rows / 80 MiB verified, integrity OK | n/a | vRAM NBD service | Nov 2026 | VR README.md:124; measurements/debian-installed.json | DOC-CLAIM |
| 17 | Largest verified guest allocation, 32 MiB QEMU cgroup, 1 MiB hot window | structured 128 MiB; mixed 40; pseudorandom 16 | ordinary RAM 8/16 MiB | vRAM selector backend | Nov 2026 | VR device/CAPACITY.md table | DOC-CLAIM |
| 18 | Selector matches in mixed 8 MiB real corpus | 0 pages | fill/sparse/palette/raw | vRAM selector | Nov 2026 | VR device/CAPACITY.md:42 | DOC-CLAIM |
| 19 | Backing bytes for 128 factorable pages (node cap 0 → 49) | 526,456 → 88,824 B; capture 6.97 → 124.33 µs/page | cap 0 | vRAM optimizer | Nov 2026 | VR device/OPTIMIZER.md table | DOC-CLAIM |
| 20 | Backing bytes for 128 pseudorandom pages | 526,456 B (no change); adaptive capture 10.66 µs vs fixed 43.34 µs | cap 0 | vRAM optimizer | Nov 2026 | VR device/OPTIMIZER.md table | DOC-CLAIM |
| 21 | Selector restore per 4 KiB page | 33.72 µs (store) → 0.22 µs (LexLean word kernel) | previous QEMU backend store | vRAM | Nov 2026 | VR device/OPTIMIZER.md:43 | DOC-CLAIM |
| 22 | 64-row guest projection time | scalar 512.615 ms; batch 24.120 ms; restore+guest 13.330 ms; resident 1.157 ms | in-guest compute | vRAM 0.5.7–0.5.8 | Nov 2026 | VR docs/device-verification.md:262 | DOC-CLAIM |
| 23 | JS tests / Chromium scenarios / Lean modules verified | 419 / 14 / 38 modules (1,910 declaration audits, 124 proof processes) | n/a | stitch input rev 6c393bf | Nov 2026 | ST README.md:67-69 | DOC-CLAIM (CI runs cited) |
| 24 | Object retention after 100% node turnover | XOR 2-of-3: 24/24 at 1.5× storage; mirror R=3: 0/24 at 3× | unreplicated, mirror | stitch legacy | pre-fork | ST docs/legacy-benchmarks.md | SIM |
| 25 | Availability at equal refresh budget (30 / 600 s) | budget-paced survival 70.83%; AIMD 69.83%; fixed 66.17% | fixed TTL/2 | stitch legacy | pre-fork | ST docs/legacy-benchmarks.md | SIM |
| 26 | Live WebRTC NAT trials (C1, ≥30 per class) | UNTESTED; DNS staleness C2 BLOCKED | contract thresholds | stitch | — | ST CONTRACT.json | DOC-CLAIM |
| 27 | Hasher throughput (64 B samples) | UOR-Fnv1a16 ~119,700 ops/s; SHA-256 ~85,700 ops/s | SHA-256 | stitch legacy | pre-fork | ST docs/legacy-benchmarks.md | SIM |
| 28 | VerdantUI decode/prefill tok/s | **open, no number** | — | VerdantUI | — | VUI CONFORMANCE.md:164 | DOC-CLAIM (absence) |
| 29 | mvm warm-claim latency bound | < 300 ms or refused | cold boot | mvm | 2026 | MVM README.md:67 | DOC-CLAIM |
| 30 | uor-r4 vRAM fallback store caps | 262,144 pages (1 GiB logical), 128 MiB backing | direct memory map | uor-r4 Studio | 2026-11-25 | U4 shell/uor-v13-worker.mjs:326 | VERIFIED-CODE |
| 31 | Vendored file identities R4 = stitch | 5/5 SHA-256 identical | stitch vendor-provenance.md table | R4 public/vm | 2026-12-08 | computed here | VERIFIED-CODE |
| 32 | Browser VM limits | v86: 64 MiB RAM, i686, 1 core; uor-r4-mvm: 8 MiB/process, 25 M retired instructions | — | R4/uor-r4 | Nov–Dec 2026 | ST docs/guest-browser-qualification.md; U4 crates/uor-r4-mvm/README.md | DOC-CLAIM |

## 5. Decisions and pivots

| Date | Decision | Owner words / reason (verbatim where available) | Source |
|---|---|---|---|
| 2026-08-15 | mvm ADR-049: a browser-hosted Linux emulator becomes a first-class mvm backend and local builder (supersedes record 024's rejection of Linux-in-WASM). | ADR text; "Backing: preview, Validation: none". | MVM specs/adrs/049-…md |
| 2026-08-27 → 09-06 | mvm adopts UOR-ADDR workload addresses and pins conformance vectors. | CHANGELOG 0.18.0-rc.1: "Pin UOR-ADDR conformance vectors". | MVM 8815f5540; CHANGELOG.md |
| 2026-11-10 | Stitch vendor-provenance reassessment: v86/BIOS/guest redistributable only with notice and source packages. | "These recommendations assume the accompanying directories are actually included … Do not strip them out of a release package." | ST docs/vendor-provenance.md |
| 2026-11-22 | uor-r4 D90: Studio-only exemption; boot stitch's Linux 6.18.7 with Stitch Ed25519 WebRTC; keep uor-r4-mvm secondary. | Casey: "Boot real Linux 6.18.7 (afflom/stitch v86 + 9p synced to Studio /workspace + Stitch Ed25519 WebRTC & host-fetch networking), keeping uor-r4-mvm RV64IMAC available as a lightweight secondary mode". | U4 docs/integration/DECISIONS.md D90 |
| 2026-11-23 | Verdant Studio given its own App identity; repo changes only through its API. | Alex Flom (afflom): "The agent must not interact with the workspace except through its API". | VS docs/owner-decisions.md REQ-AGENT-IDENTITY |
| 2026-11-23 | The verdant-studio model inside verdant-engine is declared a throwaway POC. | "the original verdant-studio model from github.com/afflom/verdant-engine is contrived and just a proof-of-concept … The design was clunky and unrefined, for all its posturing." | VS docs/owner-decisions.md REQ-ENGINE-RUNTIME-ONLY |
| ~2026-11-22/23 | verdant-engine pivots to supplying certified GGML numerics for vTensor (vTensor PRs merged into VE v2.20.0). | Commit: "feat(v2.20.0): merge vTensor PRs #33-#37 (VTK-36..40)". | VE a51262d |
| 2026-11-22 → 25 | uor-r4 "approved 5-repo integration plan" Stage A1–A5: lexlean-r4 sync, verdant-studio backend, vRAM store, verdant-engine 3D template, vTensor quarantine; $0 GPU. | Plan named in the order; owner approval referenced, not quoted in the order. | U4 docs/loop/tasks/studio-lexlean-mvm-workbench/antigravity-36…40 ORDER/REPORT |
| 2026-11-25 | uor-r4 quarantines vTensor and verdant-tensor under CHARTER §3. | "directly violate UOR-R4's foundational invariants … MUST NEVER be added". | U4 docs/integration/vtensor-quarantine-and-wasm-simd.md (7d52854e7) |
| 2026-11-25 | VerdantUI DEC-001 client-only; DEC-002 no WebGPU; DEC-005 multithreading required. | "There will never be a server outside of the VerdantUI client runtime." / "Verdant studio will never make use of WebGPU or any processor API outside of verdant-engine." | VUI docs/owner-decisions.md |
| 2026-11-28 | VerdantUI DEC-021/022: rebase onto verdant-studio's Prism-first discipline; mirror-only distributed hosting with STCH2_RS 4-of-8. | Quoted in VUI docs/owner-decisions.md DEC-021, DEC-022. | VUI |
| 2026-11-28 | VerdantUI DEC-025: messaging platform becomes the primary interface. | "VerdantUI implements a modern messaging platform as its primary interface (replacing the single-bot chat UI …)". | VUI docs/owner-decisions.md |
| 2026-11-30 | uor-r4 D94: bounded integer dot products allowed in routing, KV reads and hierarchical heads; tensor-core/MMA still banned. | Owner directive quoted in D94. | U4 DECISIONS.md D94 |
| 2026-12-02 | mvm folds SpiralCore/UOR-ADDR integration into ADR-062 §8. | "UOR-ADDR supplies typed canonical identity, not compression or access rights." | MVM 75cb61cf3 |
| 2026-12-05 | uor-r4 adopts `uor/template-contract/2` (the VerdantUI standard) as AGENTS rules; VerdantUI is a parts bin, not the shell. | Casey: "c - no dont merge verdantui and uor-r4 completely yet, I was just saying if the underlying pieces of verdant enable a platform where llama.cpp can run qwen3 4b then it's worth looking at what we can steal and incorporate into our own geometric explorations". | U4 docs/decisions/owner-decisions.json `2026-12-05-contract2`; U4 AGENTS.md:23 |
| 2026-12-07 | uor-r4 D97: float allowed in training only; served model keeps all serving rules. | Casey: "I feel like this is giving up, but sure yes lets do it". Effect here: vTensor stays out of serving; a float training-only harness could in principle use a GGML backend, but none does. | U4 DECISIONS.md D97 |

## 6. What went wrong

Stated by sources:
1. **Data-dependent capacity, no gain on high-entropy pages.** vRAM: independent random pages cost 129.77 MiB per 128 MiB; "Both literal and modeled pages consume host RAM" (VR README). The selector representation matched zero pages of a realistic mixed corpus (CAPACITY.md:42).
2. **Near-memory compute lost.** vRAM's guest projection was beaten by restore-and-compute at every width; its own selector never picks it (device-verification.md:262).
3. **Network claims never field-tested.** Stitch C1 (live NAT trials) UNTESTED, C2 BLOCKED; "Native Prism artifact acceptance remains pending … development checkpoint, not a qualified release" (ST README.md:69; CONTRACT.json). The native build failed on `PP5007: application-lean timed out` (ST docs/native-build-diagnosis.md).
4. **vTensor over its own source budget and short of release acceptance** (BURNDOWN "Remaining work"; README.md:232).
5. **Throughput never measured** for VerdantUI's in-browser runtime (`MEAS-INFERENCE-THROUGHPUT` open).

Inferred (marked):
6. *Inferred:* **Licence non-compliance in R4** — five GPL/LGPL/BSD binaries shipped without the notice/source packages stitch makes a condition of redistribution; containers has no licence at all; stitch has no root LICENSE file.
7. *Inferred:* **Name collisions mislead.** "MVM" (tinylabscom native VMM vs lexlean-r4 RV64 interpreter), "Stitch P2P" (R4 BroadcastChannel vs stitch WebRTC), "vRAM" (afflom/vRAM vs GPU VRAM), "R4" (Prism root 4 vs the model), "verdant-studio" (a requirements ledger, not an IDE). The 12 Dec surveys already had to untangle these.
8. *Inferred:* **"No memory footprint" has no mechanism in this slice.** Every memory technique here (vRAM page store, VerdantUI OPFS pager and KV tiers, uor-r4's vram-store fallback) trades RAM for storage bandwidth or exploits redundancy; none reduces the information content of weights. Paged weights still cost per-token read bandwidth.
9. *Inferred:* **Float leaking into an integer-only path.** R4's ternary WASM kernel uses `f32x4.relaxed_madd` / `f32x4.mul` for scaling, which uor-r4's auditor rule classifies as a hard failure for serving modules.
10. *Inferred:* **Scope drift in the parts bin.** VerdantUI changed from a GGUF workbench to a messaging/governance product in four days; verdant-engine changed from a 3D engine to a GGML-parity numerics library in about eight days. Integrators (uor-r4 Stage A) pinned snapshots (verdant-studio lib.rs is now different upstream; stitch assets pinned at 1607d53 while Prism id is pinned at 68a9222), so the Studio carries several unsynchronised upstream revisions.
11. *Inferred:* **Proof scope vs claim scope.** Kernel-checked certificates in VE/VR/ST cover model rules and Rust-translation preservation; numerical, performance, cryptographic and network claims rest on tests/simulations. The sources say this themselves, but a reader of "Lean-certified" badges could over-read them.

## 7. Links to other groups

- **uor-r4 group:** MECH-infra-24, -30, -31, -32, -35 live in U4; U4's `uor-matmul` usage (240 files) and `third_party/uor-addr-0.2.0` should be reconciled with MECH-infra-03 and -37; the UORR4V13 Qwen lane (D90/D91) uses stitch parity packs.
- **R4 / lexlean-r4 / studio group:** MECH-infra-17, -33, -34; `uor-r4-mvm` provenance from lexlean-r4 `288e2677`; three divergent Studios.
- **frameworks group (UOR-Framework, UORust, PrismPM, LexLean, uor-addr, uor-matmul):** stitch pins `uor-foundation 0.5.2` (MECH-infra-14); verdant-engine's uorust frontier (MECH-infra-07); κ addressing (MECH-infra-37); template-contract/2 (MECH-infra-38); prism-code builds of verdant-studio.
- **SpiralCore / networking group:** tinylabscom/mvm is SpiralCore's native VMM (MECH-infra-27/29); SpiralCore has no stitch integration (05 survey), so stitch (browser mesh) and SpiralCore (native object transfer) overlap without a defined boundary.
- **Hologram / history group:** verdant-engine site tokens "Hologram-Warm"; U4 vendor/prism includes `hologram.GitHubIntegration.tsx`; holo archives are prism-code output.
- **afflom/rule30, WASM-GEMM-GNAF** (not in this slice, same author): U4 `projects/wasm-gemm-gnaf/proof/SPEC.md` mentions afflom; verdant-studio's catalog pins Rule 30 / Verdant Resonance via prism-devrel (03 survey).

## 8. Glossary additions

| Term | Definition | First use (source) |
|---|---|---|
| Verdant Tensor | `verdant-tensor` crate: semiring contraction substrate over uor-matmul; later the certified float primitive library behind vTensor | VE README.md (2026-11-14/15) |
| tensor-quotient | Prism package set for certified IEEE binary64 division plus Arm reference sine/log ("unified quotient scope", VE-80) | VE generated/tensor-quotient; VE 69e2322 (2026-11-24) |
| LexLeanPreserve certificate | Kernel-checked proof that a generated Rust program preserves its LexLean definition's semantics | VE generated/*/evidence/certificates |
| κ (kappa) | Content identity label: `sha256:`/`blake3:` over a canonical encoding (uor-addr canonical JSON, DAG-CBOR blocks) | ST docs/prism-id.md; CT media/object-space-resolver.md |
| UOR-ADDR | UOR addressing spec: canonical JSON realization with hash axes (SHA-256, BLAKE3) and published byte-identity fixtures | MVM workload_address.rs (2026-08-27) |
| Prism id | Login-free identity whose id is the κ of its genesis record; `prism/identity/4` | ST docs/prism-id.md; VE identity/PROTOCOL.md |
| STCH / STCH2_RS | Stitch 2-of-3 XOR parity shards; VerdantUI's Reed–Solomon 4-of-8 successor | ST README; VUI DEC-022 |
| stitch.signal/1, stitch.channel/1 | Stitch's signed signalling profile and DataChannel framing protocol | ST docs/channel-flow.md |
| UORC | Verdant's progressive LOD0→LOD4 asset stream | VE app/src/Tensor.lex.tex:204 |
| uorust lift register | Per-function record of which product functions are lifted to proved claims | VE frontier.toml |
| Selector page | vRAM 64×64 page with per-row byte pairs and one shared 64-bit column mask | VR device/CAPACITY.md |
| Guest projection | vRAM host-side packed matrix projection on a guest DIMM page | VR docs/device-verification.md VR-28 |
| Virtual DIMM pager | VerdantUI OPFS-backed weight pager into a wasm32 arena | VUI src/engine/vramWeightPager.ts |
| Std / Req / Der | Verdant Studio's three citation kinds admitting every construct | VS docs/verdant-studio-plan.md |
| operate workflow | GitHub workflow through which verdant-studio is changed by its App bot | VS README.md |
| Run Prism / Run WASM | UOR Containers' executable rendered from its Run model, serving MCP | CT README.md |
| WebLinux | mvm's browser-hosted Linux backend (preview) | MVM ADR-049 |
| uor-r4-mvm | RV64IMAC userland interpreter from lexlean-r4, the Studios' "MVM" | U4 crates/uor-r4-mvm/README.md |
| template-contract/2 | Prism template rules R1–R6 (registered claims, scenarios, kernel-proved build claims) | VS README.md; U4 AGENTS.md:23 |
| Fatelines | Project name on the Verdant Studio plan v4 | VS docs/verdant-studio-plan.md:3 |

## 9. Coverage table (docs-index slice: 1,853 files)

"Read" = read in full or all sections relevant to mechanisms; "skimmed" = headings and key passages; "sampled" = a few files opened, the rest characterized by name/script; "not read" with reason.

| Repo | Folder (files) | Read | Skimmed | Sampled | Not read / reason |
|---|---|---|---|---|---|
| verdant-studio (612) | root docs (10) | README | AGENTS/CLAUDE/CONFORMANCE (names) | — | 7 governance boilerplate (template policy files shared across repos) |
| | docs/ (6) | owner-decisions.md, verdant-studio-plan.md (first sections) | — | — | catalog.md, matrix.md, model.md, README: generated views of registers |
| | app/src (530; 463 Catalog `.lex.tex`) | — | — | names listed; Catalog characterized by script | standard encodings (Apple HIG, ACES…) irrelevant to R4 |
| | authorities, studio, stdlib, certified-*, readers, skills, forge, features (66) | — | certified lib.rs size/hash | — | 66: pinned third-party standards, generated code, agent skills |
| verdant-engine (455) | root docs (9) | README | — | — | CONFORMANCE/ENGINE-VERIFICATION/AGENTS: generated or policy |
| | model/charter.md (1) | — | headings | — | body: product governance, not mechanisms |
| | app/src (72) | F64Quotient (head), Tensor (kernel/LOD specs) | — | file list | 70 other models: names only |
| | generated/tensor-execution (240), tensor-quotient (81), tensor-encoding (39) | result.json ×3, quotient-kernel.lock | 1 certificate (R4.lex.tex) | package list scripted | ~355 near-identical certificate `.lex.tex`; characterized by script (roots, statuses, axioms) |
| | site/docs, identity, frame, templates, tests, features (13) | identity/PROTOCOL.md (first sections) | — | — | site docs: DevRel pages |
| VerdantUI (28) | root (4) | CHANGELOG (head) | CONFORMANCE (grep) | — | AGENTS, VERIFICATION: policy |
| | docs (3), features (2) | owner-decisions.md; github-removal-checklist.md (head) | — | — | product-lifecycle.md, paired-chat-push.md: messaging product |
| | app/src (19 `.lex.tex`) | — | — | — | Prism models of the messaging product |
| vTensor (162) | root (9) | README (first ~300 lines), BURNDOWN (head) | — | — | VERIFICATION/CONFORMANCE/TEMPLATE-*: policy and generated |
| | app/src (46) | — | — | names | GGML op models; behaviour covered via README evidence table |
| | generated/* (106) | — | — | — | certificate trees like VE's; not opened |
| | identity, crates, frame, features (5) | — | — | — | same Prism-id/frame boilerplate as VE |
| vRAM (106) | root (10) | README | — | — | policy files |
| | device/*.md (4), docs (5) | DESIGN, CAPACITY (first 60 lines), OPTIMIZER (first 50) | device-verification.md (sections list + VR-28…31), README | — | brand.md, product-presentation.md, model-facets.md |
| | device/proof (48) | runtime/Laws.lean | — | proof tree listed | certificate bundles |
| | app/src (37) | — | — | names | policy models |
| containers (13) | root (2), media (10), platform (1) | README; media/uor-containers.md (head); otel.md | object-space-resolver.md (grep) | SPECIFICATION.md (grep) | access-control, client, distribution, guest-network, namespace, release-authority, run (spec sections duplicated in SPECIFICATION.md) |
| stitch (80) | root, docs (27), product (1) | README; uor-primitives (first 60 lines); vendor-provenance (first 80); legacy-benchmarks (tables); prism-id; THIRD_PARTY_NOTICES | channel-flow, relay-framing, prism-id-threat-model, guest-browser-qualification, native-build-diagnosis (heads) | — | 15 docs: operator/reader experience, dns-client, recovery, lifecycle, standards, browser-authority, etc. |
| | app/src (39) | — | Fragments.lex.tex | names | Stitch/Product models |
| | docs/evidence (14 txt), tests/browser (1) | — | — | — | run logs |
| tinylabscom/mvm (397) | root (6) | README (first 80 lines) | CHANGELOG (grep UOR) | — | AGENTS/CLAUDE/GEMINI/SECURITY |
| | specs/adrs (18) | — | 049, 057 (heads), 062 §8 | list | 15 ADRs: security posture, builders, mailbox internals |
| | specs/contracts (33) | — | studio-telemetry, host-interface (heads) | list | 31 contracts |
| | .trail/learnings (43) | — | — | names; 1 opened | session notes (ops) |
| | public/src (175), crates/*, examples, nix, xtask, tests, web (122) | — | workload_address.rs (code) | — | product website and per-crate READMEs: native VMM internals irrelevant to R4 |
| opentelemetry-operator | (metadata only) | — | — | — | grep of R4 and U4 for references (none) |

Totals (approx.): read ≈ 40; skimmed ≈ 30; sampled/characterized by script ≈ 1,280 (certificate trees, catalogs, model files by name); not read ≈ 500 (mostly mvm website/crates, policy boilerplate, product-model `.lex.tex`).

## 10. Open questions for Casey

1. Is R4's served path bound by uor-r4 CHARTER §3/§3.6 (integer-only)? If so, R4's `wasmSimdTernaryKernel.ts` float scaling (`f32x4.relaxed_madd`) needs replacing.
2. Who owns GPL/LGPL/BSD notice compliance for the v86 + SeaBIOS + Linux 6.18.7 binaries in R4 `public/vm/` and the uor-r4 Studio deployment?
3. When the canonical studio merges into uor-r4, should the "MVM" name go only to the RV64 interpreter (`uor-r4-mvm`), with tinylabscom/mvm referred to as `mvmctl` (native, for SpiralCore and a desktop heavy sandbox)?
4. Is UOR-ADDR κ meant to be the address the prime router uses for tokens/objects, or only for artifacts and identities as in this slice?
5. Does `uor-matmul`'s coded/zero-decode tier have any lineage relationship to UORLUT01 or R4's ternary format? (240 uor-r4 files mention uor-matmul.)
6. Is any part of the "no memory footprint" goal expected to come from paging (vRAM/VerdantUI OPFS pager), or should the thesis state that memory reduction must come from the model's representation (codebooks, ternary weights, routed tables) and paging only bounds residency?
7. Should vTensor be used as a byte-exact GGML oracle for the float training/evaluation side allowed by D97 (to report the integer–float gap), or stay entirely outside the programme?
8. Why is open-telemetry/opentelemetry-operator on the repo list: is a hosted Kubernetes serving tier planned?
9. afflom/containers has no licence. Is any reuse intended (MCP workspace companion, κ block store)?
10. Where is `verdantui-review/VERDANTUI-STUDY.md` (cited at uor-r4 ARCHITECTURE-GAP-ANALYSIS.md:138)? It is not in uor-r4 at HEAD.
