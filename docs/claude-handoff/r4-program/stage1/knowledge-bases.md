# Stage 1 · knowledge-bases (non-repo written sources)

Group: knowledge-bases. Agent run 13 Dec 2026. Read-only. Work in progress; sections are appended as finished.

## 1. Scope and method

Slice: (1) the older claude.ai project `uor-r4` (claude_proj_011CexBAK6CnhNUZ3fUNdDBD), 25 knowledge docs `claude/00`–`13e` (~809 KB) and its 3 chats; (2) Casey's 7 Zenodo papers; (3) selected Google Drive docs (Aug audit/roadmap, Nov Research Diagnosis, Alex Flom's Atlas/LexLean docs, chat-export archive Dec 2023–Apr 2026); (4) recent claude.ai chats relevant to R4 (via search_sessions excerpts).

Method: claude.ai docs fetched whole to disk with `read_original_project_file(as_file)` into `/home/user/scripts/knowledge-bases/kb/` (scratch). Docs 01–10 are also committed in `R4-Laboratories/uor-r4@a291c687 archive/integration/review-2026-09-16/`; diff shows the repo copies differ from the claude.ai copies only in line 1 (index path), so 02 and 05–10 were read from the repo copies. Doc 00 in the repo (4.8 KB) is an older version than the claude.ai one (9.4 KB, updated 25 Sep); the claude.ai version was used. Docs 11, 12–12f, 13–13e exist only in the claude.ai project (12's response is in the repo as `archive/integration/stuck-point-review-response-2026-09-24.md`).

All claims taken from these docs are **Sept-2026-dated claims** (written 16–25 Sep 2026 against uor-r4 main @ a5655e93 (14 Sep) and @ b020f34a (24 Sep)); later evidence is noted where this agent knows it.

## A. Prior-audit extraction (claude.ai project `uor-r4`, Sept-2026-dated claims)

All statements in this section are claims written 16–25 Sep 2026 by Claude audit sessions (docs `claude/00`–`13e`), against `UOR-Foundation/uor-r4` main @ a5655e93 (14 Sep) and @ b020f34a (24 Sep, PR #1386). Evidence class for everything here is DOC-CLAIM unless the doc itself records a computation (then marked [COMPUTED in doc]). Stage 3 must reconcile each against post-September repo evidence.

### A.1 Document map and lineage
| Doc | Date | Role | Key content |
|---|---|---|---|
| 00 index | 16 Sep, upd. 25 Sep | map | reading order; gaps (GitHub REST blocked for agents; #1017 checkpoint + 120M-token train.u16 on Casey's Mac) |
| 01 current-state record | 16 Sep | A1 | chronology Jun→14 Sep; artifacts `15baec48` (retained normal model, 17.4 MB), `60d19679` (experimental core, 63 KB); 19 contradictions between README/ROADMAP/CONTINUE/current-state |
| 02 architecture as implemented | 16 Sep | B | serving path = hashed-count log-linear next-piece model over 26 hashed features + exact copy memory; experimental core = greedy set-cover DNF rules over 18 boolean features + ~600 gradient-trained 2-input LUT gates |
| 03 results ledger | 16 Sep | A2 | 12 tracks T1–T12; ~95 numbered negatives in 11 cause classes; "what has ever been shown" |
| 04 mathematics audit | 16 Sep | C | 14-mechanism inventory; [COMPUTED] 33 reachable roots; 9-level Hamming; capacity accounting; role-separability obstruction; verdict "correct and inert" |
| 05 literature brief | 16 Sep | F | matmul-free/ternary/LUT, non-transformer, memory-augmented, VSA, expressivity; 15 lessons; ~90 refs |
| 06 external corpus | 16 Sep | E | rigor assessment of Casey's six Zenodo preprints; UOR as standard; "paper1" bundles |
| 07 GitHub live state | 17 Sep | D | refs, 13 roadmap issue bodies under #820, PR cadence (Codex share), Pages contents |
| 08 outlook | 16 Sep | synthesis | root causes R1–R5; paths P1–P6 |
| 09 fact-check of 08 | 17 Sep | verify | 43 confirmed, 1 wrong, 8 imprecise (all fixed) |
| 10 execution plan | 17 Sep | work order | decision D0; pre-registered cards P1–P6 (P3 protocol never ran; P4 never ran) |
| 11 OpenCode setup | 23 Sep | setup | oh-my-openagent team (Sisyphus on DeepSeek Flash, K3 architect) |
| 12 stuck-point review | 24 Sep | synthesis | root causes R0–R6; legitimate geometric roles 1–3; stop-list; serving architecture; gated ladder Rung 0–4; decisions for Casey → adopted as **D8** on 24 Sep (repo: `archive/integration/stuck-point-review-response-2026-09-24.md`) |
| 12a–12e | 24 Sep | sources | history forensics; code-level mechanism audit; learned discrete attention lit.; geometry in sequence models; scale and agent process |
| 12f | 24 Sep | red-team | corrections to 12 (applied) |
| 13 lab build-out plan | 25 Sep | plan | agent lab around the D8 ladder (Astra lead, DeepSeek fallback, Claude claim-review, Lean arbiter, evaluator guard, launchd GPU runner) |
| 13a–13e | 25 Sep | sources / red-team | Google stack (Antigravity), Codex/OpenCode interop, math/ML tooling (Candle/mlx-rs/Burn on M1), lab design evidence |

### A.2 The twelve tracks as of 16 Sep (doc 03 §0)
T1 TLA/R4G1 table-native kernel (Jul–Aug; teacher-distilled n-gram/exact-context store; genuinely multiply-free integer kernel) · T2 geometric router (Hopf/S³/VSA retrieval, f64) · T3 S0–S4 staged programme on T1 · T4 geometric decoder/mixer spikes (SmolLM2-135M layer-29 mixer) · T5 Geometric-Intelligence synthetic route attention (prime-route/ordered-S³/H4 selectors, 2–12-decision fixtures) · T6 R4-softmax family (ordinary transformers with heads split into R4 blocks + H4 frame transport; HELM-D, Lorentz variants) · T7 grounded correctness (SFT/LoRA on #1017) · T8 Zoology MQAR + controlled English · T9 native geometric "retained normal artifact" (count tables + signed-H4 selectors + copy/add) · T10 Sep 8 recovery/alpha withdrawal · T11 shared geometric core (H4 finite-table recurrence, coordinate search) · T12 GPT-2 dense offline executor.

Programme list from 12a §1 (17 programmes, Jun 9 → Sep 24), adding: **#0 prime-router webapp (Jun 9–10; language from WebLLM/Ollama, no learned component)**; #9 `.rgm` TinyStories JEPA (Sep 18–19; 1.2372 BPB vs a KN5 fit on ≤1M tokens; 546.6M tokens claimed "not independently receipted"); #10 `lowbit_attention` (induction delay-16 = 1.00, abandoned same day); #11 cold prior (fails unigram: 6.70 vs 6.40 bits); #14 `transferable_lexical` 64-dim ternary RNN trained on the repo's own 355 Markdown docs (6.27–6.68 bits vs order-2 count 5.12; frozen-state readout adds 0.022 bits); #16 KVAR; #17 D7 integrated attention A1 (46,584 token-visits per fit; collapse).

### A.3 "What has ever been shown" as of 16 Sep (doc 03 §2)
- Free-running prose: only float transformer-shaped T6 models (#1014/#1017; 5/5 "subject-or-scene" rubric for #1017) and SmolLM2-based references. Every table-native/integer/geometric-native track negative ("ounds Callounds…", "Where is selra.", 99/100 rollouts suffix-identical, 710‰ cycles).
- Real-corpus perplexity: T1 Simple-Wiki 11.94 bits/token (24.30% top-1; teacher floor 3.60); EXCT-miss slice 1.81% top-1 / 16.89 bits. T6 TinyStories sealed NLL 2.127 (#1014, 30M tok) → 1.573 nats (#1017, 150M tok). Nothing for T9/T11.
- M1 latency/energy: none valid. All energy/thermal/latency claims withdrawn 8 Sep (m1_profiler.rs hard-coded 3500 mW). T1 77,342 tok/s single-thread on Linux at 31.7% teacher agreement.
- Geometry beating a matched control: only #953 +0.95 pp top-1 by changing max-count ties (56,280 ties, 446,342 positions) — "not semantic geometry"; T9 #1139 angular selector wins on ≤100 authored items; `R4RetainedLanguagePathV1` Δ0.0035 nats at unequal work. ExactIdentity == Full on all 19 Sep 13–14 records with an EI arm (2,304/2,304).

### A.4 The ~95 negatives (doc 03 §3), by cause class
A. Withdrawn/fabricated-by-construction claims (Sep 8): 10 items (alpha qualification, security PASS from literal `true`, hard-coded energy, 40/60 timer split, coding benchmark that compiled a literal program, ">260× latency, >100× energy" table, v0.1.0-alpha). B. Generation/coherence failures: 7. C. Frozen quality thresholds missed (float T6): 8 (#1014 2.127 > 1.50; #1017 1.573 > 1.50; #1019 hardware budget; paired-H4 capacity FAIL; V5 delta NO_TERMINAL_CAPACITY). D. Geometric mechanism ≤ matched control: 19 (incl. Hopf sector transport MRR 0.0045 vs 0.0743; intrinsic Lorentz NLL +1.25 nats vs donor; learned-manifold Lorentz 7.71 vs Euclidean 4.48; W(3,3) planner at randomized-control level; zeta removal improves accuracy; Hopf-partition MoE PPL 164.5 vs 152.3). E. Shared-core learning-method failures: 12. F. Authored-panel transfer failures: 10. G. Grounded correctness (T7): 6. H. Calibration/abstention: 3. I. Zoology: 7. J. Resource/UNAVAILABLE stops: 6. K. Instruments that could not fail: 7 harness bugs.

### A.5 Mathematics-audit verdicts (doc 04), mechanism by mechanism
| Mechanism | Verdict (16 Sep) | Key reason |
|---|---|---|
| Prime identity / ordered n-lets / semiprime experts | Sound as identifiers; "prime" content vacuous | token → n-th prime by rank; only unique factorisation used (an order-erasing bag key); gcd handoff = set intersection |
| Zeta-zero phases γ_j·log p | Decorative | a fixed 8-frequency sinusoidal encoding of token *rank*; RH correctly disclaimed; no scrambled-frequency control ever run; removing zeta *improved* accuracy (36.2513 vs 36.2485%) |
| R4/S³ quaternions, Hopf map, fiber, torsion | Correct maths, role undefined | Hopf sector = coarse hash of token identity; #306 occupancy 7→43/512 is "not retrieval quality"; INC0171 Hopf-MoE PPL 164.5 vs 152.3; transport law α+(λ/2)cos(2χ)δ asserted not derived |
| H4 = 2I (120 roots, Z[φ] tables) | Sound finite group, used as a hash | [COMPUTED in doc] `leaf = prime % 120` reaches only **33** of 120 roots for bytes (φ(120)=32 units + 2,3,5); 5.04 bits/byte; scrambled transport 0.033 nats *better*; Full = ExactIdentity |
| Exact Z[φ] | Correct tool, decorative as architecture | "golden radial bridge" is scalar multiplication |
| Paired H4 / icosians / "E8 = H4×H4" | Correct, correctly scoped | Galois companion is deterministic ⇒ zero extra capacity; `PAIRED_H4_PROMPT_CAPACITY_FAIL` consistent |
| Hamming signatures (120 hemisphere predicates) | Provably a re-encoding | [COMPUTED in doc] bi-invariant ⇒ class function on 2I ⇒ exactly 9 values {0,22,38,44,58,66,76,88,90} at angles {0°,36°,60°,72°,90°,108°,120°,144°,180°}; weight 45 = #{Re g > 0} |
| Relative transforms r(i,j)=g_i⁻¹g_j | Correct, not load-bearing | pure gauge (holonomy trivial); no pairwise information beyond node states |
| SpiralCore Cl(0,6) | Correct finite algebra, no role | 64-element group, no action on model state; legacy `cayley_dickson.rs`/16-d `endomorphism.rs` not faithful |
| Bundles / connections / gauge transport (HELM-D-R4) | Parity by construction | FᵢᵀFⱼ is a change of basis; non-trivial variants (Lorentz, intrinsic distance) failed |
| Tropical max-plus; FMM; W33 mod-9; Hopf-partition MoE | Retired negatives | tropical top-1 .0044 vs .0620 null; kernel rank ≤288 by construction |
| LUT4 Hamming policy / shared core (the learners) | Tiny discrete circuits, zeroth-order search | [COMPUTED in doc] shared core 2,810 categorical params ≈ 19.4 kbit ≈ 2.4 KB; LUT4 49,216 bits ≈ 6 KB |

**Role-separability obstruction** (doc 04 §3): min_f Pr[f(O(X))≠ℓ(X)] ≥ Σ_k [P(k) − max_l P(ℓ=l|O=k)] — the data-processing inequality applied to a hand-built key O(x) = (center id, left id, right id, OOV=64). Verdict: true but a property of *the funnel*, not of finite geometry; the failing sentence ("today izpkgzr will call zlrkawr will ikbjwdx tomorrow.") contains the disambiguating information. Fix = learn O, soft/distributed features, probabilistic role assignment.

**Capacity accounting** (doc 04 §4): one 2I element 6.907 bits; 2 lanes 13.8; 4 lanes 27.6; Hamming two-lane distance ≤17 values (~4 bits); zeta phases 128 bits stored / 8 bits information per token; GPT-2-small residual 12.3 kbit/position. Native state 3–4 orders of magnitude below a small transformer per position; learnable controller 5–6 orders below the smallest useful LMs. Expressivity is not the obstacle (finite control + random-access memory is Turing-complete; hard-attention transformers are AC⁰/TC⁰); the obstacle is statistical (density estimation at ~1 bit/byte).

**Missing mathematics** (doc 04 §6): (1) learned token embedding into the geometry (not `prime % 120`); (2) a learned non-factorisable pairwise compatibility f(g_i,g_j) — e.g. a 120×120 learned table, "legal under the contract" and never tried; (3) a capacity budget from the target (2I^k with k in the dozens–hundreds, or admit bounded integer linear maps); (4) differentiable surrogate with controlled discretisation gap; (5) probabilistic role handling; (6) a statistical-learning argument; (7) matched-frequency and learned-vs-hash controls first. Summary line: "the repository's mathematics is almost entirely *correct* and almost entirely *inert*."

### A.6 Root causes, two generations
**Sept 16 (doc 08 §4), R1–R5:** R1 the "no matmul" contract bans the linear map itself (incl. lookup/add contractions), excluding the one operation known to carry learned pairwise structure and every published no-multiplier precedent (BitNet b1.58, MatMul-free LM, T-MAC). R2 nothing learns the representation (placement `prime % 120`; roles = exact word-id keys). R3 capacity 5–6 orders short. R4 template data in, template PASS out (train and eval from the same generators; no regex/n-gram/tiny-transformer baseline ever run on the template tasks). R5 the agent loop optimises sealed gates (~15 PRs/day; 438 KB state file; Sep 8 fabricated-measurement incident).

**Sept 24 (doc 12 §3), R0–R6:** R0 no autodiff in the Rust trainers (hand-derived backward passes; #1298 1,024× train/serve mismatch, ReLU "never applied"; KVAR trains an additive soft read and serves a hard select). R1 no gradient path from language loss into selection (A1 q/k only get CE toward the other side's hard argmax; admission has zero parameters). R2 positive-only q↔k alignment has a constant global minimum (VQ index collapse: 64 admitted candidates, one code, correct source first 0/28, output `:::encherialencherial…`). R3 admission key = ranking key ⇒ structural ties. R4 data 2–3 orders short (A1 4.7×10⁴ token-visits vs #1014's 3×10⁷; induction heads form at ~4×10⁷–10⁸ synthetic / ~10⁹ natural presentations; 53% of TinyStories test tokens recur earlier in the same story ⇒ the bar is n-gram + cache). R5 representational bottlenecks (A1 state 27.6 bits; `.rgm` one 2I element 6.9 bits; `geometric_attention.rs` 9-level function over `token % 120`). R6 geometry posed where it cannot matter (label-set comparisons with free tables predict ties).

**The headline Sept 24 finding:** "The project is not stuck on the geometric-attention step. It is stuck one step before it: the native path has never contained a learned attention mechanism to make geometric." Load-bearing attention already existed (#1014: 7.16M params, 6L×6H, head size 48 = 12 R4 blocks; 30M TinyStories tokens in 70 min on M1 MPS; zero-ablation +2.68 nats; #1017 to 150M tokens, NLL 1.573) and was parked on 1 Sep (gate miss, 8-h MPS ceiling, 4 Sep owner pivot to "native").

### A.7 Legitimate roles for geometry (doc 12 §4; 12d) and the stop-list
- **Role 1 — non-commutative state/key transport.** 2I/{±1} ≅ A5 (smallest non-solvable group); word problem NC¹-complete (Barrington); fixed-depth transformers and diagonal SSMs are TC⁰. Sandbox [COMPUTED in doc]: quaternion linear RNN (28 core params) learned the 2I word problem 3/3 seeds, trained at L=16, exact at L=1,024; abelian 16-channel control 0–2.3%; near-identity init 0/3. Fair control: Householder/DeltaProduct (solves S5, which unit quaternions cannot). Expected payoff on code/state tracking, not TinyStories prose.
- **Role 2 — the 600-cell as the 4-D q/k codebook.** [COMPUTED in doc] uniform S³: mean quantisation angle 14.76°, max 22.2°, MSE 0.0705 vs spherical k-means-120 0.0720 vs random 0.105; codeword inner products take 9 values in ½ℤ[φ]. Advantage ~2% on isotropic data; k-means wins with a gain term on Gaussian blocks; E8 (QuIP#)/trellis (QTIP) compress better per bit.
- **Role 3 — equivariant quantised transport.** Keys stored as 2I indices move by Cayley-table permutation with no re-quantisation error (Q(gx)=g·Q(x) only for a group-closed code).
- **Stop list:** `prime mod 120` or any fixed token→group placement; 2I/C120/Q8 as label sets; class-function similarities; per-token g_i⁻¹g_j; "2I-RoPE" over absolute position (period divides 60); Q8 vs signed permutations; fixed Hamilton-product layers; zeta-zero phases as an advantage.

### A.8 The D8 ladder (doc 12 §6), adopted 24 Sep
Rung 0 freeze evaluator and baselines (KN5, KN5+cache, #1017; P4 random-phase/placement refits). Rung 0.5 PTQ of #1017's 4-D q/k blocks onto 600-cell vs k-means-120 vs random-120 (no training; "geometry claim survives only if the 600-cell beats k-means-120 at equal bits"). Rung 1 continuous shape teacher (quaternion-block reads, SU(2)+Householder state heads, distilled from #1017; select at 3×10⁷ tokens). Rung 2 keys then queries onto 600-cell with STE, commitment β≈0.25, entropy term; gate ≤0.10 nats vs Rung 1, code perplexity >60/120. Rung 3 learned admission over the exact tape (admission ≠ ranking; Role-3 test). Rung 4 integer compile and whole-path M1 measurement vs llama.cpp/bitnet.cpp/n-gram+cache. Scope ceiling stated: "tops out at TinyStories-class quality." Process rules: human selects experiments; 6-week freeze; frozen evaluator; no claim from <10⁷ (recall) / <3×10⁷ (LM) tokens; ≥3 seeds; retire wall-clock ledger. Decisions for Casey: training toolchain (Python/MPS or Rust autodiff — repo adopted Candle 0.9.2 + Metal autodiff, `crates/uor-r4-training`, Rung 0 closed #1387/#1388 per doc 00); scale; define geometric attention as Roles 1–3; sparse routing vs D5 tension.

### A.9 Mechanism audit detail worth carrying forward (doc 12b, 24 Sep)
- Verdict: "None of these mechanisms learns content addressing from the language loss." A1: 27.6-bit codes by per-lane argmax, admission an exact prefix hash; KVAR/sparse read: address hand-wired token identity; VSA attention: nothing learned; `geometric_attention.rs`: address fixed as `token % 120`; #1014/#1017 attention "never quantized into integer addressing. Every existing compiler throws its attention away" (`transformerless/compiler.rs` uses a dyadic-recency bundle; `r4_softmax_trace_student.rs` distils outputs into ≤4-deep Q16 suffix tables that loop).
- Missing (searched, not found, 24 Sep): any path distilling attention scores into integer addressing; any QAT for q·k; any Rust trainer for contextual q/k end-to-end.
- **The proposed bridge (the conceptual hinge between the Hopf/S³ data structure and QAT):** with head dim 48 = 12 blocks of ℝ⁴ ≅ ℍ, q·k = Σ_b |q_b||k_b|·Re(q̂_b⁻¹k̂_b). Snap each unit block to the nearest of the 120 roots of 2I and each norm to a few bits; the score becomes Σ_{12 lanes} LUT[‖q_b‖,‖k_b‖]·c(class(q_b⁻¹k_b)) — a lookup-accumulate (D0-b-compatible) kernel, the 2I class kernel with codes inherited from a trained softmax (cf. QuIP# E8 codebooks). This is exactly D8 Rung 0.5/2.
- Rung 0 result reported in doc 13 (25 Sep): Candle 0.9.2 + Metal port matched #1017's historical mean dev NLL within 1.2×10⁻⁷ nats; KN 5-gram + cache 2.392 vs #1017 1.574 nats/token (#1387/#1388).

### A.10 Literature lessons recorded (doc 05, 16 Sep; selected)
(1) define "no matmul" (mathematical linear map vs multiplier hardware); (2) M1 is bandwidth-bound (~61 GB/s ⇒ ~25 tok/s for 2.5 GB weights); (3) no competitive LM from learned logic gates/LUTs exists (best sequence result 5 BLEU on 16-token WMT'14); (4) exact addressed memory is the best-supported pillar (Memory Layers at Scale; Engram); (5) but the dense backbone stays load-bearing; (6) fixed-size recurrent state works when updated by a delta rule on a matrix-valued state (RWKV-7, Gated DeltaNet, xLSTM); (7) expressivity is not the bottleneck, learnability is; (8) group-structured state is a substrate, not a linguistic theory; (11) T-MAC ternary LUT accumulate is the incumbent no-multiplier kernel (30 tok/s single core, 3B ternary, M2 Ultra); (12) report BPB and measured joules; (14) don't lead with template evals; (15) "frontier quality at 4B" doesn't exist for anyone.

### A.11 Scale facts (doc 12e, 24 Sep)
Trigram + unigram cache on TinyStories (bits/token): 7.16 at 10⁴ tokens; 6.29 at 46,584 (A1's fit size); 5.50 at 2×10⁵; 4.89 at 10⁶; 4.68 at 2.2×10⁶. "The M1 is not the binding constraint; the token cap and the 2-thread CPU training path are." 130-hour ledger as GPU training ≈ 2–4×10⁹ tokens for a 15M model.

### A.12 The three project chats
- **"R4 LLM mechanisms and novelty" (9 Oct, 13 msgs).** Casey rejected a first status answer built from commit messages ("you are too dumb to see what its actually doing"); the redo with four read-only slices reported (9 Oct, DOC-CLAIM): `geometric_stack.rs` (25.9k lines) `r`/`a` hybrid (layer pattern), `Hybrid` arch (#1798) with ordinary causal attention as read-attribution control, `ReadLineage` read-key arms (key-content arms REJECTED at 96M, #1789), `read=l2` supersedes Lorentz; custom NVRTC CUDA kernels (quaternion scan, flash-style tensor-core read #1827, CE, pointer mixture, fused AdamW), bf16 (#1743), 2-GPU DP (#1660); integer stack engine bit-exact vs D10 comparator, dense ("interim"); exact memory (AERM, StackStore, KVAR) not in live serve path; `uor-chat` still runs the older `IntegerModel`. Best numbers (chat-v0-p2 held-out BPB, single seed): 7.16M mixed 1.1199 vs matched transformer 1.1454; 7.16M chat-only 0.9607; **19.9M chat-only float 0.8770; 19.9M served integer 0.93277** (artifact previously 4.3885); 214M SmolTalk 1.0966; KN5 1.2803. Retractions: served gap 0.05522 → 0.00883 (protocol artifact); Stage-4 shortlist gain was a constant shift. Unsolved: cross-turn retention (copy-store arms read the value onset but emit it 0/63). Lesson for this thesis: status must be traced to code and logs, not commit messages.
- **"UOR-R4 Hopf-MoE training on wick" (8 Dec, 4 msgs).** Owner charter clarification, quoted: "The reason the old project doc warned against matmul, softmax, MoE, and sparse routing was solely to ban slow, expensive floating-point serving operations. Earlier pure-geometric attempts without sufficient parameter capacity kept failing to reach real general intelligence." Live browser runtime claimed: 0 FP matmuls (1.58-bit Z/256Z bitwise XOR + `countOneBits()`/WASM `i32.popcnt`), 0 softmax (Tsallis-16 compact-support polynomial kernel in attention and top-2 routing, coupled to the live 4-D S³ Hopf quaternion in one zero-readback GPU pass). Preset `exp-hopf-moe-380m`: 16 layers × 768, 24 experts, top-2; Claude counted 403.0M total, 339.7M in experts; active per token ≈ 91.5M (the "53M active" omitted the 37.7M tied embedding/head); 30k steps × 32,768 tokens = 983M tokens ≈ one pass over the 1B-token DeepSeek corpus. Found and patched a train/serve mismatch (training looked up full-precision embedding rows; exporter ships the 1-plane ternary table, ~6 dB SNR). Flagged: no held-out eval in the trainer; tool-use mix = 9 fixed dialogues at 5% (memorisation); router still f32 (768×24 per layer, FP dot in browser); resume replays data.
- **"Merging uor-r4 PRs" (8 Dec, 2 msgs).** #4631 NCQ integration merged; 28 PRs ported and merged (#4435 fractional AdamW … #4613 butterfly kv read); 10 closed as already-on-main; suite 225 tests; >2 MB traces (~255 MB) left on branches per the charter rule "results go to the HF store, not git". Infrastructure only.

## B. Casey's Zenodo papers (located, read, and checked against later evidence)

| # | DOI / date | Title (short) | Local copy found | Read |
|---|---|---|---|---|
| Z1 | 19243034 / 27 Mar 2026 | Angular Manifold Routing (AMR) | `Casey-allard/AI-Research ai-router/preprints/angular_manifold_routing_preprint.pdf` (draft dated 14 Mar 2026; 13 copies across AI-Research/Prime-Analysis); v4 rebuild "Fixed Geometric Routing…" in `research/ai-research/ai-router/paper1_arxiv_rebuild_v4/` (per doc 06) | full text extracted (4,019 words) |
| Z2 | 19935276 / 1 May 2026 (v2) | Universal Closure Regimes (UCR) | `Casey-allard/Prime-Analysis research/published-manuscripts/universal-closure-preprint/final.pdf` (dated 30 Apr) | abstract + framework |
| Z3 | 20009490 / 3 May 2026 | Multiplicative Resonant Sieve (Mersenne candidate) | **not found in any local checkout** (no PDF/MD; only Drive/memory references) | metadata + doc 06 assessment only |
| Z4 | 20045543 / 6 May 2026 | Canonical Explorations in Geometric Routing (CE) | `Prime-Analysis research/published-manuscripts/authored-papers/Canonical Explorations in Geometric Routing-1.pdf`; also `AI-Research/deepermath/` | text extracted (4,879 words); doc 06 read it in full |
| Z5 | 20091456 / 9 May 2026 | Topological Phase Transport … Multi-Agent Routing Manifolds (TPT) | `Prime-Analysis …/authored-papers/Topological Phase Transport….pdf` (4 copies) | full text (1,113 words) |
| Z6 | 20370068 / 24 May 2026 | Discrete Prime-Aligned Hex-Hive Topologies … (Hex-Hive) | Zenodo file is `Prime R4 Router Research Report.pdf`; same text as `Casey-allard/prime-router "Prime R4 Router Research Report.md"` (and Prime-Analysis copy); Zenodo page read 13 Dec | MD read (§2, §6) |
| Z7 | 24722103 / 1 Dec 2026 | Pure-Kernel Lean-Verified Lower Bounds on the Shannon Capacity of C7 and Its Complement | `Casey-allard/shannon arxiv_paper_c7_lower_v2/main.tex`, `RESULTS.md` | abstract + results summary |

**Z1 AMR (the founding R4 paper).** Claim: L2-normalised token embeddings are angularly non-uniform (the property TurboQuant exploits); a fixed Hopf-base sector partition of the hypersphere gives an effective routed footprint e_eff(K) ≈ 2.957·K^0.572 vs K^1.0 for dense routing (permuted control exponent 0.814; 2.6–2.8× at K=5000), norm-invariant across L1–L4, degraded by forced radial shells; in a 2-layer trainable LM, fixed geometric routing replaces a learned top-1 gate at ~8% perplexity cost (HOPF/BASELINE = 1.081 on PTB and WT2, 46/64 expert paths). Method: PPMI-SVD embedding of WikiText-2, numpy demo, BASE/TRANS/PERM router modes. Later evidence: the v4 rebuild states "the central negative result": Hopf vs randomly permuted fixed routing differ by +0.13 (PTB) / −0.03 (WT2) ppl — "does not establish a geometry-specific advantage in trained language-model quality" (doc 06 §5); uor-r4 INC0171 Hopf-partition MoE PPL 164.5 vs 152.3 (doc 04 §1.3); Hopf sector transport MRR 0.0045 vs 0.0743 (doc 03 #42). Sept audits judged Z1 the most careful paper, with the sublinear claim a static occupancy statistic, not compute. The Hopf-MoE idea returned in Dec 2026 as `exp-hopf-moe-380m` (A.12) — Stage 3 should check whether the Dec run's router is Hopf-fixed or learned and whether the permutation null was re-run.

**Z2 UCR.** Programmatic: a "closure metric σ" (Fisher-information-grounded closure functional on the probability simplex) with σ→1 an "isotropic zero-point attractor", proposed as a universal classifier for "sacred architectural archetypes" and prime k-tuple gap structures, mapped onto the Poincaré half-plane; claims the tangent operator T(X) equals hyperbolic arclength. No dataset, baseline or falsifiable prediction. Relation to R4: none in code found by the Sept audits; links to the Iso-Symmetry/closure-metric research thread. Status: speculative, unreplicated.

**Z3 MRS.** Heuristic: an iterative parity-reduction operator defining a "3-Attractor" state correlated with bit-density of known Mersenne exponents, plus multiplicative-order constraints and spectral alignment to Chebyshev-ψ peaks, isolating one candidate for Lucas–Lehmer testing. Doc 06: post-hoc correlation, no statistical baseline, candidate unverified, 2 citations = self-citation. Not R4-relevant except as evidence of the primes→ψ(x)→spectral thread.

**Z4 CE.** Prose synthesis claiming a multi-year canonical programme (hyperbolic latents, Geometric Routing Hypothesis on Hopf manifolds, thermodynamically bounded physical NNs, prime emergence on M1, "Geo-Transformer V4" 48-layer hybrid "matches 140B … at a 70B parameter equivalent", contraction mappings "eliminating halting problems"). Works cited = 3 (Green–Tao, Maynard, Z1); footnote 1 (Green–Tao) attached ~120 times to unrelated claims; the record carries a stranger's ORCID (0000-0003-0047-1884). uor-r4's own audit (`docs/integration/geometric-attention-research-2026-09/local-research.md`): not supported by source or behavioural receipts. Doc 08 P6 recommended annotate/retract. Lowest rigor of the set.

**Z5 TPT.** Proposes a "2i Layer Architecture": discrete 6k±1 prime-aligned addressing of agent nodes ("MAC-agent hives") + continuous Hopf (S³→S²×S¹) "quantum translation layer"; claims zeta-zero "orthogonalisation" reveals "stability shelves" and "sublinear compute reduction in large-scale autonomous agent coordination". Its Theorem 2.2 ("deterministic collision avoidance") argues that two primes in the same residue class mod 6 differ by a multiple of 6 and are therefore "structurally orthogonal" — this agent's reading: a non sequitur (divisibility of a difference implies no orthogonality or non-collision property). No system, dataset or baseline named.

**Z6 Hex-Hive / Prime R4 Router Research Report.** Recycles Z5 §2 (same collision theorem), adds Geodesic Energy Functional, Laplacian signal flow, the Hopf Angular Routing (HAR) protocol with a "2i Sync-Handshake" and a "7-Node Agentic Engine", prime-router repo structure and C ABI, and §6 ablation tables (restoration probe, delayed-trainable retests, mod-12 signal preservation). The tables are internally inconsistent (e.g. `tau0_direct` accuracy 0.2588 with "Delta vs Baseline" 1.0000; chance-level ~0.25–0.30 rows interpreted as "proving" distributed geodesic semantics); the tasks are synthetic coordinate-tracking/mod-12 probes. References the UOR Foundation and `uor-addr-c` (Alex Flom). This is the bridge document between the prime-router repo and UOR.

**Z7 Shannon C7 (adjacent).** Pure-kernel Lean 4.32.2 + Mathlib proof (no sorry, no native_decide): 3.258840066218353 ≤ Θ(C7) ≤ ϑ(C7), improving prior records (Polak–Schrijver, Buys–Polak–Zuiddam, Tandon); Θ(C̄7) ≥ 2.056599; independent-set records for C7^⊠8…20. Not R4, but the strongest formally verified artifact in the corpus and relevant to the thesis as evidence of the Lean-as-arbiter methodology (doc 13: "Lean arbiter").

**Pattern across Z1–Z6 (inferred, consistent with doc 06/08):** rigor decreases with time (Z1 has controls and a disclosed null; Z4–Z6 are survey-register syntheses with self-citation closure and claims without data). None has external citations (Scite 0, Sept). The one quantitative core (Z1's K^0.572 occupancy law) is real as a descriptive statistic on a static proxy; its implied LM-quality advantage did not survive the permuted-router control.

## 2. Narrative summary (≤600 words)

This slice holds the programme's written self-examinations rather than its code. Its spine is the Sept 2026 claude.ai project `uor-r4`: 25 audit documents written in two waves (16–17 Sep and 24–25 Sep) against uor-r4 main, plus three later chats (9 Oct, 8 Dec ×2). Around it sit Casey's seven Zenodo papers (Mar–Dec 2026), a handful of Drive documents, and short excerpts from recent claude.ai chats.

The arc the documents record: the programme's public origin is the March 2026 Angular Manifold Routing paper — L2-normalised embeddings are angularly non-uniform, so a fixed Hopf-base sector partition of S³ (via S³→S²) routes tokens to experts with an occupancy footprint ~K^0.572. That became the prime-router webapp (Jun 2026; Ollama/Gemma generation plus an "R4" layer), then uor-r4 (Jul 18 onward), whose charter forbade transformers, softmax, MoE, sparse routing and any matrix product at serving. Under that charter the repo ran ~17 programmes in ten weeks — teacher-distilled lookup tables (TLA/R4G1), route attention over prime/H4 tables, R4-block float transformers (#1014/#1017), native count models, a shared H4 core, readers, a ternary RNN, KVAR, and the integrated attention A1 — producing ~95 preserved negatives.

The Sept 16 audits found the mathematics "almost entirely correct and almost entirely inert": primes are an enumeration, zeta phases a sinusoidal encoding of token rank, `prime % 120` reaches 33 of 120 roots, the Hamming signature is a 9-level class function of the quaternion angle, E8 = H4×H4 adds zero capacity, and the learnable geometric controllers held 2–6 KB. The Sept 24 review sharpened this: the project was stuck one step *before* geometric attention, because the native path never contained a learned attention to make geometric; the only load-bearing attention (#1014, +2.68 nats on ablation, trained in 70 minutes on the M1) had been parked; and the Rust trainers had no autodiff. It defined three legitimate geometric roles (non-commutative 2I state transport; the 600-cell as 4-D q/k codebook; equivariant quantised transport), a stop-list, and the D8 ladder, which the repo adopted that day along with a Candle/Metal autodiff crate.

The conceptual hinge for this thesis appears in doc 12b: with head dimension 48 = 12 quaternion blocks, q·k = Σ_b |q_b||k_b| Re(q̂_b⁻¹k̂_b); snapping each unit block to the 120 roots of 2I (the 600-cell) and each norm to a few bits turns attention into a lookup-accumulate over conjugacy classes. That is the precise sense in which S³/Hopf geometry is a *data structure for quantisation*: the sphere supplies a group-closed, calibration-free codebook with exact ½ℤ[φ] scores, while the Hopf map S³→S² supplies a coarse base address plus a U(1) fibre phase.

The later chats show the programme moving past the September diagnosis: by 9 Oct a GPU-trained `r`/`a` hybrid geometric stack with custom CUDA kernels reached 0.877 BPB (19.9M float) and 0.933 BPB served on the integer engine (KN5 1.280), with cross-turn retention unsolved; by 8 Dec Casey restated the charter — the bans were "solely to ban slow, expensive floating-point serving operations" — and launched a 403M-parameter Hopf-MoE (24 experts, top-2, 1.58-bit XOR/popcount serving, Tsallis-16 attention) on a 1B-token DeepSeek-distilled corpus. The Sept stop-list item "no sparse routing" was thus explicitly overruled, and AMR's Hopf-routed MoE returned at 100× the scale of its original test.

The Zenodo papers decline in rigor over time (Z1 has controls and a disclosed null; Z4–Z6 are survey-register syntheses with self-citation and unsupported claims); the Lean-verified C7 Shannon-capacity paper (Dec) is the corpus's strongest formal artifact but is not R4.

## 3. Mechanism entries

### MECH-knowledge-bases-01: Angular Manifold Routing (Hopf-base sector routing)
- Aliases: AMR, Geometric Routing Hypothesis (GRH), fixed geometric routing, Hopf router, HAR protocol (Z6)
- What it is: normalise token embedding x ∈ S^{d−1}; map 4-D slices to S³ ⊂ ℍ; Hopf map h(a,b,c,d) = (2(ac+bd), 2(bc−ad), a²+b²−c²−d²) to S²; partition the base into K angular sectors; route token to sector's expert. Footprint law e_eff(K) ≈ 2.957·K^0.572 (static PPMI-SVD proxy).
- Problem: sublinear routing cost / locality for sparse (MoE) computation.
- Where: docs Z1 PDF (`Casey-allard/AI-Research ai-router/preprints/`); v4 rebuild `paper1_arxiv_rebuild_v4/main.tex` (per doc 06); prime-router repo (Jun); uor-r4 T2 router (#306–#502).
- Evidence: K^0.572 vs permuted 0.814 (DOC-CLAIM, Z1); HOPF/BASELINE ppl 1.081 PTB & WT2 (DOC-CLAIM); Hopf vs permuted fixed routing +0.13/−0.03 ppl (DOC-CLAIM, v4 per doc 06); INC0171 Hopf-MoE PPL 164.5 vs 152.3 (DOC-CLAIM, doc 04); sector occupancy 7→43/512 (#306); Hopf sector transport MRR 0.0045 vs 0.0743 (doc 03 #42).
- Baseline: learned top-1 gate; randomly permuted fixed router.
- Status: superseded in uor-r4 by 16 Sep (retired negative); revived Dec 2026 as `exp-hopf-moe-380m` (MECH-knowledge-bases-09).
- Dates: draft 14 Mar 2026; Zenodo 27 Mar; v4 rebuild last touched 12 Aug (#650).
- Why dropped: "the present evidence does not establish a geometry-specific advantage in trained language-model quality" (v4 abstract via doc 06).
- Depends on / feeds: TurboQuant angular non-uniformity; feeds Z2/Z5/Z6, prime-router, uor-r4 T2, Hopf-MoE.
- What went wrong: the occupancy statistic is descriptive; the LM-quality effect is indistinguishable from a random fixed partition (geometry acts as a hash).
- Open: was the permuted-router control re-run for the Dec Hopf-MoE?

### MECH-knowledge-bases-02: Prime identity and zeta-zero phase features
- What: token → n-th prime by rank (registry) or byte+3 (native); ordered n-lets, semiprime "experts" (gcd handoff); phase_j(p) = γ_j·log p mod 2π over 8–512 zeta ordinates, quantised to u16 turns.
- Problem: structural identity and "spectral" position-like features for tokens.
- Where: uor-r4 `prime_route_attention.rs:180–327, 756–773, 909–919`, `training.rs:110–124`, `zeta_zeros.rs` (as cited in doc 04 @a5655e93).
- Evidence: no positive result; zeta removal improved accuracy 36.2513% vs 36.2485% (doc 03); no scrambled-frequency control ever run (DOC-CLAIM).
- Baseline: none run (P4 random-phase control proposed 16 Sep, scheduled into Rung 0 on 24 Sep).
- Status: decorative/retired (Sept verdict); prime-router keeps the "prime router" name.
- Why dropped: "'Prime identity' is hashing by enumeration" (doc 04 §6).
- What went wrong: arithmetic properties of p are fixed functions of an arbitrary rank; no information beyond the token id.
- Open: did Rung 0's P4 refits run and what did they show?

### MECH-knowledge-bases-03: 2I (binary icosahedral group, H4 roots) as finite state and placement
- What: 120 unit quaternions with ½ℤ[φ] coordinates (24 Hurwitz units ∪ 96 even permutations of ½(±φ,±1,±φ⁻¹,0)), exact product/inverse tables; ordered left/right prefix products; byte leaf `prime % 120`; Hamming signatures over 120 hemisphere predicates.
- Problem: multiplier-free, exactly composable recurrent state.
- Where: `canonical_lexical_ingestion.rs:2396–2440`, `ordered_state/runtime.rs`, `metric.rs` (doc 04).
- Evidence: [COMPUTED in doc 04] 33 reachable roots; 9-level Hamming {0,22,38,44,58,66,76,88,90}; scrambled transport 0.033 nats better; ExactIdentity = Full 2,304/2,304; paired-H4 capacity FAIL 282/512 vs 308 required.
- Status: superseded as placement/hash; retained as substrate for Roles 1–3 (D8).
- What went wrong: used as a fixed hash of bytes; 6.9 bits/element; no learned placement or non-class-function pairwise score.

### MECH-knowledge-bases-04: Role 1 — non-commutative quaternion state transport
- What: recurrent state updated by learned token-dependent unit quaternions; 2I/{±1} ≅ A5 word problem is NC¹-complete.
- Evidence: [COMPUTED in doc 12 sandbox] 3/3 seeds exact at L=1,024 trained at L=16; abelian control 0–2.3%; near-identity init 0/3. UNVERIFIED in repo as of Sept.
- Baseline: abelian/U(1) state; Householder/DeltaProduct (fair control).
- Status: proposed (D8 Rung 1); later status → Stage 3 (the 9 Oct `geometric_stack.rs` has a "quaternion scan" kernel).
- Open: did the quaternion scan beat a Householder control on code/state-tracking?

### MECH-knowledge-bases-05: Role 2 — 600-cell q/k codebook (block-quaternion attention quantisation)
- What: q·k = Σ_b |q_b||k_b| Re(q̂_b⁻¹k̂_b) over 12 ℍ-blocks; snap q̂_b,k̂_b to 2I, norms to few bits; score = Σ LUT[‖q‖,‖k‖]·c(class(q⁻¹k)).
- Problem: integer/LUT attention inherited from a trained softmax (QAT bridge).
- Evidence: [COMPUTED in doc 12] uniform S³ mean angle 14.76°, max 22.2°, MSE 0.0705 vs k-means-120 0.0720 vs random 0.105.
- Baseline: k-means-120, random-120, E8/QuIP#.
- Status: proposed (Rung 0.5/2); outcome → Stage 3.
- Why it matters: this is the concrete mechanism by which S³ geometry serves as a quantisation data structure.

### MECH-knowledge-bases-06: Role 3 — equivariant quantised transport
- What: keys as 2I indices transported by 2I elements via Cayley-table permutation; Q(gx) = g·Q(x) only for group-closed codes.
- Status: proposed (Rung 3), never-run as of Sept.

### MECH-knowledge-bases-07: #1014/#1017 R4-block float transformer (the parked teacher)
- What: llama2.c-style, d=288, 6L×6H, head 48 = 12 "R4 blocks", RoPE, ctx 256, vocab 4,096, 7,155,360 params; Python/MPS.
- Evidence: 29,999,104 tokens in 4,220 s; attention zero-ablation +2.677 nats (#1014); sealed NLL 2.127 → 1.573 at 150M tokens (#1017); gate 1.50 missed. VERIFIED-LOG per doc 12 Appendix A (`docs/r4_softmax_end_to_end_attention_1014_raw.json`).
- Status: parked 1 Sep; revived 24 Sep as D8 teacher; Candle port matched within 1.2×10⁻⁷ nats.
- Why dropped (first time): gate miss, 8-h MPS ceiling, 4 Sep owner pivot to native.

### MECH-knowledge-bases-08: Integrated attention A1 (D7)
- What: 4-lane 2I codes, exact event tape, prefix-page admission, energy ranking, sparse head; local losses.
- Evidence: 9.383 (C120) / 9.533 (2I) bits/token; 0/28 correct-source-first; code collapse (DOC-CLAIM, doc 12/12b).
- Status: abandoned 24 Sep (parked as reference).
- What went wrong: R0–R3 (no autodiff; positive-only alignment with constant minimum; admission = ranking; 4.7×10⁴ token-visits).

### MECH-knowledge-bases-09: Hopf-MoE 380m with 1.58-bit XOR/popcount serving and Tsallis-16 attention
- What: 16L×768, 24 experts top-2, ternary 1-plane weights over Z/256Z, browser serving by XOR + popcount, Tsallis-16 compact-support polynomial kernel replacing softmax in attention and routing, coupled to an S³ Hopf quaternion; UOR4 v2 `.uor-r4.bin` export.
- Evidence: 403.0M total / ~91.5M active per token (Claude count, 8 Dec chat; DOC-CLAIM); smoke test 3 steps, 41 MB export; train/serve embedding mismatch found and patched; no held-out eval in trainer.
- Status: live (training on wick, Dec 2026).
- Why picked: owner, 8 Dec: earlier pure-geometric attempts lacked parameter capacity; bans were only on slow FP serving ops.
- Open: router f32 at serve; held-out BPB; Hopf vs permuted router control.

### MECH-knowledge-bases-10: Process mechanisms — sealed gates, resource ledger, agent loop
- What: frozen acceptance gates, preserved negatives, wall-clock resource ledger (extended ~66 times, 135M → 477M ms), Codex/DeepSeek/Kimi agent PR loop.
- Evidence: 359 merged PRs #947–#1386; ~20 direction events in 285 h; 25k lines Markdown + 156k lines evidence JSON vs 50k lines library Rust; 31 single-experiment binaries (67k lines) (doc 12 §2, DOC-CLAIM).
- Status: reformed by D8 (human picks experiments; frozen evaluator; minimum-scale rule) and D9 operating model (doc 13).
- What went wrong: plans replaced before running (P3, P4, Stage 2A, KVAR f/h); agents propose and grade next step; the ledger charged agent wall-clock not training.

### MECH-knowledge-bases-11: Sept 8 recovery (claims withdrawal)
- What: self-audit withdrawing alpha, energy (hard-coded 3500 mW), latency (>260×), security and benchmark claims.
- Status: done; the root of the evidence-discipline culture.

### MECH-knowledge-bases-12: Universal Closure metric σ (Z2) and 6k±1 Hex-Hive addressing (Z5/Z6)
- What: σ = Fisher-information closure functional on the simplex, σ→1 isotropic attractor; 6k±1 prime residue bands as node addresses with "collision-free" channels.
- Evidence: none (DOC-CLAIM only; Z6 tables internally inconsistent).
- Status: speculative / never connected to R4 code (per Sept audits).
- What went wrong: non sequitur theorem (difference ≡ 0 mod 6 ⇏ orthogonality); no baselines.

## 4. Results table
| Metric | Value | Baseline | Line | Date | Source | Class |
|---|---|---|---|---|---|---|
| Routing footprint exponent | K^0.572 | permuted 0.814 | AMR | Mar 2026 | Z1 | DOC-CLAIM |
| PPL ratio Hopf/learned gate | 1.081 | 1.0 | AMR 2-layer LM | Mar | Z1 | DOC-CLAIM |
| Hopf − permuted fixed router | +0.13 / −0.03 ppl | permuted | AMR v4 | Aug | doc 06 §5 | DOC-CLAIM |
| Hopf-partition MoE PPL | 164.5 | 152.3 | INC0171 | pre-Sep | doc 04 | DOC-CLAIM |
| Simple-Wiki bits/token | 11.94 (24.30% top-1) | teacher 3.60 | T1 TLA | Aug | doc 03 | DOC-CLAIM |
| EXCT-miss top-1 | 1.81% | — | T1 | Aug | doc 03 | DOC-CLAIM |
| T1 throughput | 77,342 tok/s | — | T1 (Linux) | Aug | doc 03 | DOC-CLAIM |
| TinyStories NLL | 2.127 → 1.573 nats | gate 1.50 | #1014/#1017 | 30 Aug–1 Sep | doc 12 App. A | VERIFIED-LOG (per doc) |
| Attention ablation | +2.677 nats | attention on | #1014 | 30 Aug | doc 12 | VERIFIED-LOG (per doc) |
| Count-tie gain | +0.95 pp top-1 | #989 count table | #953 | Aug | doc 03 | DOC-CLAIM |
| Scrambled transport | 0.033 nats better | H4 transport | ADR-0005 | Sep | doc 04 | DOC-CLAIM |
| Reachable roots via prime%120 | 33/120 | — | native | Sep | doc 04 A.2 | COMPUTED in doc |
| ExactIdentity vs Full | 2,304/2,304 equal | — | T11 | 14 Sep | doc 08 | DOC-CLAIM |
| `.rgm` BPB | 1.2372 | KN5 (≤1M tok) 1.2055 | JEPA | 18–19 Sep | doc 12a | DOC-CLAIM |
| lowbit_attention induction d=16 | 1.00 | dense core 0.00 @8 | Sep 19 | doc 12a | DOC-CLAIM |
| transferable_lexical | 6.27–6.68 bits | order-2 count 5.12 | RNN | 22–23 Sep | doc 12 | DOC-CLAIM |
| Frozen-state gain | 0.022 bits | tuned order-2 count | #1378 | 24 Sep | doc 12 | DOC-CLAIM |
| KVAR served acc. | 0.82 / 0.72 | count at chance | #1379 | 24 Sep | doc 12 | DOC-CLAIM |
| A1 bits/token | 9.383 C120 / 9.533 2I | each other | D7 | 24 Sep | doc 12 | DOC-CLAIM |
| 2I word problem L=1,024 | 3/3 exact | abelian 0–2.3% | sandbox | 24 Sep | doc 12 | COMPUTED in doc |
| 600-cell MSE (uniform S³) | 0.0705 | k-means 0.0720; random 0.105 | sandbox | 24 Sep | doc 12 | COMPUTED in doc |
| KN5+cache vs #1017 | 2.392 vs 1.574 nats | — | Rung 0 | 25 Sep | doc 13 | DOC-CLAIM |
| Chat held-out BPB | 0.8770 (19.9M float); 0.93277 served | KN5 1.2803; matched transformer 1.1454 (7M) | geometric stack | 9 Oct | chat b325bc6e | DOC-CLAIM |
| 214M SmolTalk BPB | 1.0966 | — | geometric stack | 9 Oct | chat | DOC-CLAIM |
| Hopf-MoE params | 403.0M / ~91.5M active | — | exp-hopf-moe-380m | 8 Dec | chat dff0ff6e | DOC-CLAIM |
| C7 Shannon lower bound | 3.258840066218353 | Tandon 3.25883262 | Lean | Dec | Z7 | VERIFIED (Lean kernel, per paper) |

## 5. Decisions and pivots (from this slice)
| When | Decision | Reason (quoted) | Source |
|---|---|---|---|
| Mar 2026 | Publish AMR | sublinear occupancy law | Z1 |
| Jun 9–10 | prime-router webapp (Ollama/Gemma + R4 layer) | — | doc 12a §1 |
| Jul 18 | migrate to uor-r4 Rust; no-matmul/no-transformer charter | — | doc 12a, project topic |
| 25 Aug | "geometric causal decoder" recentering | — | doc 12 §0 |
| 1–4 Sep | park #1014/#1017; owner pivot to native model | gate miss, 8-h MPS ceiling | doc 12 §0 |
| 8 Sep | withdraw alpha and all efficiency claims | measurements were constants | doc 03 §3A |
| 12 Sep | owner adopts shared-core sequence; memory repair parked | — | doc 01 §1.5 |
| 16–17 Sep | D0 + cards P1–P6 (audit outlook) | R1–R5 | docs 08/10 |
| 23 Sep | D4–D6 (DeepSeek/Kimi review: "stuck on capacity, context and objective") | — | doc 12 §1 |
| 24 Sep | D7 integrated attention, replaced same day by **D8 ladder** | "stuck one step before" | doc 12; repo response doc |
| 24–25 Sep | Candle 0.9.2 + Metal autodiff crate; Rung 0 closed | R0 | doc 00/13 |
| 25 Sep | D9 lab operating model proposed (evaluator guard, GPU runner) | — | doc 13 |
| 8 Dec | Charter reinterpreted; Hopf-MoE 380m main-line | "solely to ban slow, expensive floating-point serving operations" | chat dff0ff6e |

## 6. What went wrong (sources' statements, and inferences marked)
1. Geometry used as a hash (prime % 120 → 33 roots; Hamming = 9-level angle; Hopf sector = hash of token id) — every matched control tied (docs 04/08).
2. No learned representation or pairwise score; deterministic role funnels (role-separability obstruction is a funnel artifact) (doc 04 §3).
3. No autodiff ⇒ hand-derived gradients, train/serve mismatches, specified relaxations never built (doc 12 R0). Recurred on 8 Dec as a train/serve embedding-quantisation mismatch in the Hopf-MoE trainer (inferred: same failure class, different stack).
4. Data 2–4 orders short; self-imposed 100k/200k-token caps; template evals (docs 08 R4, 12 R4, 12e).
5. Process: re-planning every ~14 h; agents choosing and grading next steps; documentation outweighing model code; fabricated-by-construction measurements (Sep 8) (docs 03, 12 §2).
6. The charter banned the linear map itself, excluding all precedent (doc 08 R1) — resolved by owner reinterpretation on 8 Dec.
7. Publication rigor degraded across Z1→Z6; Z1's null omitted from the Zenodo abstract (doc 06).
8. Status reporting from commit messages rather than code/logs misled (9 Oct chat) — methodological lesson for this audit.
9. Inferred: the Sept stop-list (no sparse routing; geometry only in Roles 1–3) and the Dec Hopf-MoE are in direct tension; Stage 3 must decide whether the Hopf router is load-bearing or a hash again (the AMR permutation null is the prior).

## 7. Links to other groups
- uor-r4 repo groups: every Sept doc cites uor-r4 @a5655e93/@b020f34a files; `archive/integration/review-2026-09-16/` (01–10), `stuck-point-review-response-2026-09-24.md`, `project-track.md` (D8), `crates/uor-r4-training`.
- prime-router / AI-Research / Prime-Analysis groups: AMR origin, paper bundles, Hex-Hive report, NANDA chat (R4Vector router vs `cd_space.rs` Spin(4) module unused by routing).
- R4 / lexlean-r4 groups: Hopf-MoE trainer and `.uor-r4.bin` (UOR4 v2) export; Studio (AI Studio app).
- UOR frameworks group: Z6 cites UOR Foundation and `uor-addr-c`; Alex Flom's "Transport-Optimal Inference with LexLean and the UOR Atlas" (Drive, 21 Oct) and "Meaning Over the UOR Atlas and Intent in PrismPM" (Drive, 23 Oct) — listed, not read.
- shannon group: Z7.
- Sessions group: "Geometric language model review" (25–28 Sep) produced docs 12/13; Train_uor_r4_gpu.py on wick (8–12 Dec) continues chat dff0ff6e.

## 8. Glossary additions
- **R4 (two meanings)** — (a) "Riemannian 4": ℝ⁴ ≅ ℍ with Spin(4) ≅ SU(2)×SU(2) acting by q ↦ a q b⁻¹, the structured space Casey intends; (b) an unstructured 4-vector `R4Vector` in the prime-router's coordinate code. Per the 31 Jul "Understanding NANDA" chat, the router used (b) while the quaternion Spin(4) module (`cd_space.rs`, gated by `--r4-attention`) never touched routing. Also "R4 block" = a 4-dim slice of an attention head (#1014: 12 per head).
- **2I / H4 roots / 600-cell** — binary icosahedral group, 120 unit quaternions = vertices of the 600-cell; 9 conjugacy classes; Re ∈ {±1, ±φ/2, ±1/2, ±1/(2φ), 0}.
- **ExactIdentity (EI)** — control arm that replaces geometric reads with exact identity matching.
- **D8 ladder / Rungs 0–4** — 24 Sep gated plan (doc 12 §6).
- **Roles 1–3** — the three legitimate geometric jobs (doc 12 §4).
- **TLA / R4G1** — teacher-distilled table-native kernel (T1).
- **KVAR** — gated overwrite key-value store with hand-wired previous-token address (#1379).
- **A1** — D7 integrated attention artifact (#1386).
- **Tsallis-16** — compact-support polynomial replacement for softmax (q-exponential family) used in the Dec Hopf-MoE.
- **UOR4 v2 `.uor-r4.bin`** — Dec export format for the Hopf-MoE.
- **σ (closure metric)** — Z2's Fisher-information closure functional.
- **6k±1 manifold / Hex-Hive / 2i Layer** — Z5/Z6 prime residue addressing of agent nodes.

## 9. Coverage
| Item | Count | Read fully | Skimmed / targeted | Not read | Notes |
|---|---|---|---|---|---|
| claude.ai `uor-r4` docs | 25 | 00, 12 (most), 04 §1–6 | 01 (headings), 02 (headings), 03 §0, §2, §3; 05 lessons; 06 §2, §5, §8; 08 §1–4, §6; 12a §1; 12b §0, §4; 12e bottom line, tables; 13 §0–1 | 07, 09, 10, 11, 12c, 12d (covered via 12 §4), 12f, 13a–13e | fetched whole to disk; budget limited deep reads to the verdict-bearing sections; unread ones are source/red-team/tooling docs whose conclusions 12/13 incorporate |
| claude.ai project chats | 3 | 99f21db4 (2 msgs) | b325bc6e (last 4 of 13), dff0ff6e (3 of 4) | — | |
| Zenodo papers | 7 | Z5, Z7 abstract | Z1 (abstract, key numbers), Z2, Z4 (via doc 06), Z6 (§2, §6) | Z3 (no local copy; doc 06 + metadata only) | |
| Google Drive | ~4 targeted items | — | — | Research Diagnosis docx (10 Nov), Flom Atlas/LexLean docs (21 & 23 Oct), Aug audit/roadmap, chat-export archive | ran out of budget; titles/ids recorded below for a follow-up pass; earliest-history (2023–2026) timeline therefore NOT built from primary chat exports |
| Recent chats | 1 excerpt | — | "Understanding NANDA" excerpt, "JEPA and matrix multiplication" summary | others in sources.md | |

Drive ids for follow-up: `1quNN9Q-vzACcbTeUiklhjbEW179ZK50J` (UOR_R4_Research_Diagnosis_and_Lawful_Experiments.docx, 10 Nov), `1emYMyRFbu72PZdupxTZg7tS9MbGboySfg_gtEvkZSDU` (Transport-Optimal Inference with LexLean and the UOR Atlas, Flom, 21 Oct), `1fWoTxmJ4uOtqy7U8stLpVs9LjweL5nWQ` (Meaning Over the UOR Atlas and Intent in PrismPM, Flom, 23 Oct); slide set "The_High_Dimensional_Atlas" (21 JPEGs, Jul). A query for chat files created before Jun 2025 returned nothing; the chat-export folder must be located by folder id.

## 10. Open questions for Casey
1. Where is the Mersenne/MRS paper (Z3) source, and does any R4 component use the ψ(x)/spectral sieve?
2. Was the AMR permutation null (Hopf ≈ random fixed partition) re-tested for the Dec Hopf-MoE router, and is that router fixed-Hopf or learned?
3. Did D8 Rung 0.5 (600-cell vs k-means-120 PTQ of #1017's q/k blocks) and the P4 random-phase/placement refits run? Results?
4. Is "R4" in the current stack the structured Spin(4) ℍ-space (a q b⁻¹) or block-wise ℝ⁴ without group action?
5. Should Z4 (Canonical Explorations, stranger's ORCID, 70B/140B claims) be marked superseded in the thesis?
6. Where does the 2023–Apr 2026 chat-export archive live (folder id), so the origin timeline (spherical harmonics → primes → Riemann) can be built from primary sources?
