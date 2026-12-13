# Stage 1 deep read: Casey-allard/lexlean-r4

Group: `lexlean-r4`. Author of this file: Stage 1 agent, 13 Dec 2026. Read only; no project code run.

## 1. Scope and method

- **Repo:** `Casey-allard/lexlean-r4`, default branch `main` at `fee82f8a` (2 Dec 2026 14:04 UTC, "Engine tick 375 / Ratchet gen-87"). Working tree `/home/user/src/full/wt/Casey-allard__lexlean-r4`, bare history `/home/user/src/full/Casey-allard__lexlean-r4.git`. 1,162 commits on `main` (21 Oct to 2 Dec 2026): 619 by the `r4-engine` bot, 538 by Casey (two addresses), 5 Dependabot. 632 branches, 45 tags (stage0 `repos.md`). Working tree 521 MB.
- **Covered:** `README.md`, `GAP_ANALYSIS.md` and `AGENTS.md` read in full; the other top-level docs skimmed or not read (§9). `docs/*.md`: core model docs skimmed (first 30–150 lines each); `docs/CONTINUATION.md` read for its status sections (lines 1–260 of ~800, plus the outline); `docs/specs`, `docs/plans`, `docs/superpowers`, `docs/audit` and `docs/reports` sampled by heading and opening. `docs/continuation/` was classified by script from the archives' `inventory.json` and three archive READMEs were read (§9). All 183 `src/R4/*.lex.tex` and 332 `tests/lexlean/*.lex.tex` (plus 251 fixture and 19 continuation `.lex.tex`) were parsed by script: `/home/user/scripts/lexlean-r4/proofs.py` loads each `\semanticdata{...}` JSON AST and counts declarations, theorem proof kinds, and whether a theorem has universally bound parameters. The Rust crates (`crates/wasm`, `crates/conformance`, `xtask`) were read by module header, grep and targeted reads of the kernels, generation paths and conformance harness. Also covered: `gpu/` (all eight receipts dumped, README, corpus builders by header), `public/` (defaults, provenance), `model/*.toml` (ids, ratchet), `frontier.toml`, `.github/workflows/engine.yml`, `tests/fixtures/evidence/upstream-board.json`, and git history (`git log` of all 1,162 `main` commits, `git show` of about 20 pivotal commits, and the branches `wasm-v13-foundry` and `weights-*`). GitHub Actions run history could not be read (API refused for this session).
- **Citations:** `lexlean-r4@<short> <path>:<line>`. HEAD is `fee82f8` unless stated.
- **Evidence classes:** VERIFIED-CODE (read in source), VERIFIED-LOG (a committed receipt, log or CI artefact), DOC-CLAIM (prose only), UNVERIFIED.

## 2. Narrative summary

`lexlean-r4` began on 21 Oct 2026 as a rigorous, owner-approved plan (design approved "Approve the full-scope design", `docs/specs/2026-10-21-lexlean-r4-design.md:3`) to re-author **uor-r4's discrete M1 model** (uor-r4@`4611538`, the "only current model path", `crates/uor-r4-discrete`) in LexLean: closed-lexicon `.lex.tex` sources whose embedded JSON AST (`lexlean/semantic-module/2`) the LexLean compiler turns into Lean 4 (v4.32.1) for kernel checking and projects into Rust/wasm. The rule was "pure": every application rule defined once in `.lex.tex`; no handwritten Rust/JS model behaviour (`README.md:9-13`). The repo was generated from `UOR-Foundation/template` and governed by PrismPM's template contract (rules R1–R6, `just vv`, planted-defect gates).

The arc has **four phases** (git, §5):
1. **Formal port, 21–27 Oct.** In seven days the core discrete model was modelled with frozen positive/negative controls: finite geometry (64 signed-permutation actions on 8 axes, the 16-root orbit of `[2,2,0,…]`), ternary binder forests (contexts 1..243), Route, Flock/Relation reads with ternary gates, the hinge objective, the admission writer, learning proposals, the composed Engine, SHA-256/BLAKE2b, Unicode, rank-BPE, JSON, snapshot codecs, codebook integers. Almost all of the ~15.5k "theorems" are closed instance checks (`rfl`/`decide`); 5 of 15,477 in `tests/lexlean` carry universally bound variables (§3, MECH-03). Then a long campaign tried to make the Lean kernel evaluate BLAKE3 and the Object store on real inputs within 300 s / 4 GiB; it stalled at 18/35 BLAKE3 vectors and 331/403 Object controls with repeated timeouts and OOMs (MECH-05/06).
2. **Pivot to a product, 30 Oct–4 Nov.** The authoring style changes abruptly (conventional, reviewed, PR-per-step commits give way to bulk feature commits). The browser studio, a "GPT-4 GLM chat UI", RTX 5090 "GLM" trainings (UR4GLM01–08, 3 Nov) and the `UORLUT01` lut-stack/8 native model (4 Nov) appear. On 3 Nov the conformance harness stopped invoking `lexlean verify` on controls (MECH-04).
3. **Engine and model churn, 4–23 Nov.** The R4-28 autonomous engine (cron every 30 min) starts committing "proved" frontier claims that are canned prompt/reply pairs compiled into the served LUT (MECH-30). Model lines follow at a rate of one every few days: GLLM v9 (10 Nov), v10 (13 Nov), v11 (15 Nov), UORR4V12 (SmolLM2-135M recompiled, 15 Nov), **UORR4V13** (Qwen3-0.6B/1.7B GPTQ int4 with integer softmax, 16 Nov; the only lane that produces fluent text), Native Q31 D85 (16 Nov), UORR4V14 (20 Nov) and UORR4V15 (21 Nov). The registered capability count went from 28 to 85 (`model/ids.toml`). V13 is published on branch `wasm-v13-foundry` (23 Nov) for uor-r4's Studio under uor-r4's D90 exemption.
4. **Autopilot and stop, 23 Nov–2 Dec.** The last human commit is 27 Nov (`8c9b942e`). The engine ran a "dual-surface ratchet" that adds one `RatchetGen<N>` module per tick and annotates one Rust function ("residue 128→40"). Ticks decayed from 96/day (6 Nov) to 3/day (2 Dec) and stopped at tick 375 / gen-87 (`fee82f8`, 2 Dec 14:04 UTC). Why it stopped is not recorded in the repo (§6).

**Role in the programme.** lexlean-r4 is a **sibling port of uor-r4**, not of `Casey-allard/R4`. It supplies uor-r4 two binaries: the UORR4V13 Qwen3 runtime (pinned at `lexlean-r4@0b5b6d30`) and the RV64IMAC MVM (`uor-r4-mvm` extracted from `lexlean-r4@288e2677`). Its lasting assets are (a) a machine-checked, instance-level specification of uor-r4 M1 semantics with typed failures; (b) integer kernels (int4/int8 group-32 dot, RHT-32 FWHT, 512-bit Hamming shortlists) that Hologram later lifted and proved generically; (c) a frozen copy of uor-r4's 27-mechanism board as of 19 Oct (§7). Its native language models do not generalise. The lut-stack/8 replays stored training replies; V14/V15 are passage and bigram lookups over 8 hard-coded paragraphs; GLLM v10's 98 % "held-out" token accuracy is on templated text and it produces gibberish on a real question.

## 3. Mechanism entries

Citations are `lexlean-r4@fee82f8` unless a commit is given. "Controls" are LexLean theorems in `tests/lexlean/*Controls.lex.tex`. Counts come from `/home/user/scripts/lexlean-r4/proofs.py` unless stated.

### MECH-lexlean-r4-01: LexLean pipeline (`.lex.tex` → Lean 4 → Rust/wasm) under the PrismPM template contract
- Aliases: LexLean 1.1/1.2, `lexlean/semantic-module/1|2`, `lexlean/core-module/1`; PrismPM SDK image; `uor/template-contract/1`; `just vv`.
- What it is: each module is LaTeX with a `\semanticdata{…}` JSON AST: declarations of kind `inductive | structure | definition | theorem`. A theorem has `parameters` (∀-bound variables), `statement`, `proof.kind ∈ {reflexivity, decide, constructor, induction, cases, apply, simplify, congruence}` and `axioms: []`. `lexlean verify` emits Lean 4 (toolchain `leanprover/lean4:v4.32.1`, `lean-toolchain`), kernel-checks and replays it, audits `#print axioms` and writes an attestation. A generator then projects the `src/R4` definitions into Rust (`crates/wasm/src/lexlean_generated.rs`, 54,747 lines, header "Generated directly from the `\semanticdata{...}` ASTs"). The template contract (`AGENTS.md` R1–R6) requires a registered ID, a Gherkin scenario and a failing test before any implementation, typed failures, no deferral markers, locked dependencies only, and planted-defect evidence for every gate.
- Problem it targets: one authoritative source for spec, proof and runtime, so the browser model is provably the specified model.
- Where: `lexlean.toml` (language 1.2, `module_prefix = "LexLeanR4"`, source roots `src`, `tests/lexlean`); `lexlean.lock` (`compiler_semantics 09f4b95d…`); `prismpm.lock`; `Justfile:6` (`vv: fmt-check template-check model lint test features deny`); `crates/wasm/src/lexlean_generated.rs:1-4`.
- Evidence: VERIFIED-CODE for structure. Lean emitted modules are committed only as fixture evidence (60 `.lean` files under `tests/fixtures` and `docs/continuation`); no committed whole-workspace attestation at HEAD.
- Baseline: none.
- Status: live as a tool chain. The "pure" principle was abandoned in practice from 30 Oct (MECH-02 note).
- Dates: 21 Oct (`ae2564c5`, `d184e571`), language 1.2 / LexLean 0.4.0 from 30 Oct (`edf647c2`).
- Why kept/dropped: kept as the claim register. Handwritten runtime grew beside it: `crates/wasm/src/*.rs` totals 283,916 lines: 54,747 LexLean-generated, 135,401 trainer-generated (`glm_weights.rs`), and ~94k handwritten (`wc -l`; e.g. `assistant.rs` 9,057, `lut_stack_exec.rs` 6,589, `holo_geometric_runtime.rs` 8,772, `mvm_shell.rs` 9,492; `public/app.js` 751 KB). Handwritten kernels call generated `admit*/verify*` predicates as guards (e.g. `holo_geometric_runtime.rs:7-14`).
- Depends/feeds: all others; upstream `UOR-Foundation/lexlean`, `PrismPM`, `template`.
- What went wrong: the design (`docs/specs/2026-10-21-lexlean-r4-design.md:17-21`) forbids "handwritten … Rust model implementation, JavaScript model or UI behavior". From R4-23 on, the LexLean modules describe admission predicates, while the numerics live in unverified Rust. INFERRED: the projector could not express the numeric kernels and the performance targets, so the rule was quietly relaxed.
- Open: is upstream `UOR-Foundation/lexlean` v0.4.x compatible with this repo's language 1.2 lock? Casey's M7 plan wants to merge this repo into uor-r4.

### MECH-lexlean-r4-02: Port scope: uor-r4 M1 discrete model as LexLean slices R4-01..R4-11 (and the 85-ID register)
- What it is: R4-01 Types/bounds, R4-02 Geometry, R4-03 Objective, R4-04 Binder, R4-05 Carrier+Admission, R4-06 Configuration (read specs), R4-07 Route, R4-08 Learning, R4-09 Words, R4-10 Flock/Relation, R4-11/12 Engine and Hash (numbering differs between `README.md` and `model/ids.toml`). Authority: uor-r4@`4611538` `crates/uor-r4-discrete/{src/discrete.cu, src/metadata.rs, build.rs, src/device.rs}`, `crates/uor-r4-core/src/spiralcore_operator.rs`, pinned by SHA-256 in each doc (`docs/GEOMETRY.md` "Provenance", `docs/ROUTE.md`, `docs/LEARNING.md`). Integer serving stack authority: uor-r4@`4195ce2` `crates/uor-r4-integer/src/stack` (`docs/UPSTREAM.md`).
- Register growth: 28 IDs on 4 Nov → 53 by 16 Nov (`OVERHAUL-VERIFICATION.md`) → 85 at HEAD (`model/ids.toml`). R4-29..R4-85 are product, CI and engine features (studio frame, WebGPU, MVM, hydration, ratchet). Their LexLean modules are mostly `admit…/verify…/breaks…` verdict functions with 3–25 controls each (§3 table).
- Evidence: VERIFIED-CODE. Model-core control counts: Geometry 774, Binder 165, Objective 91, Admission 72, Configuration 75, Route 58, Learning 156, Flock 122, Engine 100 (1,613 total); README states Learning 154, Flock 119.
- Status: R4-01..R4-11 complete as instance-checked specs. "Integration and general refinement proofs remain pending" (`docs/PREDICTION.md:6-8`). Never executed as a model in the browser.
- Why: "Port correctness, formal proof, finite construction checks, GPU qualification, trained language capability, and product performance are separate claims" (`README.md:101-103`).

### MECH-lexlean-r4-03: Control-based verification (closed instance theorems vs quantified theorems)
- What it is: each slice gets a frozen control file of theorems `f(literal args) = literal` with positive and negative cases and typed errors. Controls are frozen (SHA-256-bound) before definitions exist and fail RED with `LLR3005` (missing module), then pass after implementation; planted semantic mutants must fail with `LLV7002`.
- Counts (all `.lex.tex`, parsed):

| Set | files | theorems | rfl | decide | constructor | induction | cases | apply | simplify | with ∀-params |
|---|---|---|---|---|---|---|---|---|---|---|
| `src/R4` | 183 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| `tests/lexlean` | 332 | 15,477 | 15,063 | 392 | 19 | 2 | 1 | 0 | 0 | 5 |
| `tests/fixtures` | 251 | 826 | 734 | 0 | 2 | 38 | 1 | 51 | 0 | 53 |
| `docs/continuation` | 19 | 462 | 461 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |

  `src/R4` holds definitions: 389 inductives, 227 structures, 3,894 definitions. `"axioms":[]` everywhere; no `sorry`. The five quantified theorems in `tests/lexlean` are the only general properties of the model: `routeLengthOfTokenIdentities` and its `…Lifted` variant (induction on `items`: Route length of token identities = list length), `finishReceiptFactorsThroughPredictionRanked` (cases over 12 variables), `predictionRankedReceiptExact` and `predictionAndWriterShareSelection` (writer and target-free prediction share selection) (`tests/lexlean/Prediction*Controls.lex.tex`). The 53 quantified fixture theorems are "lift" lemmas generic in a fuel/`count` argument, plus BLAKE3 round genericity (`blake3-second-state/.../Blake3SecondStateGeneric.lex.tex`: generic in `r0..r3`). They are a proof-engineering device to keep kernel reduction under the timeout, not model properties. 17 `constructor` theorems in GeometryControls are closed conjunction certificates chaining the BFS transition steps.
- Full per-file table (top files; the rest have ≤45 each): TokenizerText 3,865; Words 995; CodebookArithmetic128 874; Geometry 774 (388 rfl, 369 decide, 17 constructor); HashNatArithmetic64 670; CodebookArithmetic64 490; RatchetGen1..87 (87 files) 433; HashNatCodec64 415; JsonNumberArithmetic 390; FrontierTheorems 370; EvidenceCatalog 358; HashNatArithmetic32 350; ObjectCodec 311; CodebookArithmetic32 298; CodebookCodec128 284; CodebookSigned 230; HashNatCodec32 223; Binder 165 (153 rfl, 12 decide); Learning 156; CodebookCodec64 148; Blake3Nat 125; Flock 122; SnapshotString 104; Engine 100. Product slices R4-23..R4-85 have 3–39 controls each, all `rfl` (e.g. IntegerStack 39, SpiralCoreFbs 25, DiscreteTrunk 19, DurableMemory 19, HoloGeometricRuntime 4, NativeQ31Train 4, Qwen3SparseBasinV15 5, HopfZeta* 3). The full table is regenerable with `proofs.py`.
- Baseline: none.
- Status: live.
- What went wrong: about 97 % of all theorems are `rfl`/`decide` on literals, so "proved" means "this instance evaluates as written". The README's "774 theorem controls", "3,865 controls" are accurate as counts of instance checks, but nothing proves boundedness, no-overflow or refinement for all inputs. Distribution: ~14k of 15.5k controls sit in infrastructure (Unicode, word/codebook integers, hash, JSON, snapshot); the model core has 1,613.

### MECH-lexlean-r4-04: Conformance gate stopped running the Lean kernel (3 Nov)
- What it is: `crates/conformance/tests/support/mod.rs::verify_controls` used to run `lexlean --diagnostic-format json verify <control>` and check the attestation (`git show 9456614d:crates/conformance/tests/support/mod.rs:130-146`). Commit `5022f737` (3 Nov, "fix(ci): restore locked SDK and deduplicate conformance lock verification for Pages deploy") removed that call. Since then `verify_controls` and `verify_control_batch` only check the file SHA-256, parse the JSON, assert every declaration is a theorem with empty axioms, and build an in-memory receipt `{"status":"verified"}` that is never produced by Lean (`support/mod.rs:159-239`, `:241-…`). The one Lean touch is `lexlean lock --check` once per binary inside the SDK (`support/mod.rs:131-153`).
- Remaining real kernel calls: `xtask/src/engine.rs:2539` (FrontierTheorems only); `xtask/src/dual_surface_ratchet.rs:1355-1375` (each new RatchetGen control, only if `lexlean` is on PATH); `crates/conformance/tests/connected_studio.rs:442` (R4-39 spec).
- Evidence: VERIFIED-CODE (diff of `5022f737`). UNVERIFIED whether `prismpm template check` or a PrismPM SDK action re-verifies all controls; nothing in `Justfile` or `pages.yml` calls `lexlean verify`.
- Status: live (regression).
- What went wrong: after 3 Nov a change that breaks any of the ~15k controls would still pass `just vv`. All later "verified all N controls" statements rest on runs before 3 Nov or on the `.lexlean` cache. The same week shows CI-budget pressure: BLAKE3 cases cut from 18 to 9 "to meet CI budget" (`c3eb095e`, 30 Oct), then the batch claimed all 35 (`622964a6`, 1 Nov). INFERRED cause: Pages deploys timed out (90-min preflight, `cd7f3205`).

### MECH-lexlean-r4-05: BLAKE3 proof by Lean kernel reduction (R4-15/R4-22)
- What it is: unkeyed BLAKE3-256 written as pure-Nat LexLean (`R4.Blake3Nat`, `Blake3Core`, `Blake3Input`, `Blake3`), with 35 official known-answer vectors (`tests/fixtures/blake3/inputs-digests.json`, SHA-256 `40232027…`) and 272 frozen controls. Each vector is proved by `rfl`, so the kernel must evaluate the whole compression. Optimisations: Morton base-4 bit-interleaved XOR, fused rotations, 2-mix direct-Nat steps, scoped `let` sharing (`a8e7c9d5`, `81ab6baf`, `de7ce4be`, `0c933332` "13.2x speedup"). Round-by-round decomposition fixtures (`tests/fixtures/blake3-{first..fifth}-round*`) prove compression one round at a time with generic lift lemmas.
- Evidence: `docs/BLAKE3.md:7` "255 of its 272 frozen formal controls, including 18 of all 35"; case 18 (1,025 bytes) took 89.92 s (`docs/BLAKE3.md:258`); "The 17 outstanding lengths (2048..102400) exceed pure Nat Lean reduction bounds" (`69571ded` comment). Four-round decomposition accepted 27 Oct (`CONTINUATION.md:30`). From 1 Nov the conformance test lists all 35 in `Blake3Batch` (`622964a6`), but by then it no longer ran Lean (MECH-04). `docs/BLAKE3.md` still says 18/35. Classes: VERIFIED-LOG for 18/35 (fixture receipts `cases16-18/manifest.json`); UNVERIFIED for 35/35.
- Baseline: the official BLAKE3 test vectors.
- Status: superseded in practice. Runtime BLAKE3 is handwritten Rust (`native_q31_lane.rs:113`, `prism_holo_compiler.rs`).
- Why: content addressing (κ) for the object store and Holo identities.
- What went wrong: kernel evaluation of a cryptographic hash scales with input length times rounds; there is no generic correctness theorem for compression, so every length is a new 90 s+ computation. Root cause: proving by evaluation instead of a refinement proof against a reference specification.

### MECH-lexlean-r4-06: Exact byte object store (D19) proofs: Object, Object257, Read33
- What it is: R4-13 Object (`ObjectTypes`, `ObjectCodec`, `ObjectStore`, `ObjectRead`, `Object`), a content-addressed ternary DAG of byte chunks after uor-r4's `uor-r4-object-store/PROTOCOL.md`: manifests, ranges, authenticated fetch, whole-read digest. 403 frozen controls; `Object257` is a 257-byte whole-object digest.
- Evidence (VERIFIED-LOG, `docs/CONTINUATION.md:169-209`): 331/403 controls accepted through Store20 and Codec311. The whole-Object257 `rfl` "timed out at 300 seconds; the 900-second experiment exhausted the 4 GiB container" ("Do not repeat equivalent limit increases"). Read33 composed proof timed out in Hash09 at 300,008 ms. Admitted-range positive closure compiled (335 files, 832 empty-axiom declarations, 33 kernel replays) but acceptance was withheld because `memory.events.max` rose 0→6325. Dozens of single-step lemmas (parent visit, child accounting, first/second/final child, root traversal, connected range, manifest version, whole digest) were each proved separately with timings of 23–570 s. HashWire restoration finished all 78 roots / 636 controls (41,976 declaration audits, 468 kernel replays). Mutation qualification stayed 2/7.
- Status: commit `622964a6` (1 Nov) claims "verify all 403 Object", with no committed attestation; the harness had stopped running Lean two days later (MECH-04). UNVERIFIED.
- Where: `tests/fixtures/object*` (25 + 7 fixture dirs), `docs/OBJECT.md`, `docs/continuation/2026-10-2{3..6}/*`.
- What went wrong: the same evaluation-proof bottleneck as MECH-05, plus a process that spent ~5 days (23–27 Oct, ~200 commits) on cgroup memory observers, diagnostic journals and "draft dispositions" rather than on the product (`9a00eec1`…`52acc7d2`). The plan itself (`7743ed0b`, 23 Oct "refocus on LexLean product implementation") recognised the drift.

### MECH-lexlean-r4-07: Finite geometry: 64 signed-permutation actions and the 16-root orbit (R4-02)
- What it is: `Index` = 8 constructors; `Axis = (Index, sign)`; an `Action` is 8 output-row selectors (a signed permutation acting by gather, composition `compose(l,r)` applies r then l, signs XOR). Six left actions preserve the oriented Fano cycles; 15 bivectors are their lexicographic pairwise compositions; 64 states (identity 0, generators 1–15, −identity 16). Roots: coordinates in {−2,0,2}, the 16-element orbit starting `[2,2,0,0,0,0,0,0]`, explicitly "not the complete E8 root system". BFS action discovery uses right composition; root transport uses left composition. Ternary branch ports apply identity, first bivector, its inverse.
- Evidence: 774 controls cover all 4,096 compositions (64 closure rows), 64 inverses, 1,024 action×root orbit preservation, 16 selector decodes, malformed inputs, and 17 conjunction certificates chaining every BFS step (`docs/GEOMETRY.md`). VERIFIED-CODE plus DOC-CLAIM of attested replay before 3 Nov.
- Baseline: uor-r4@4611538 `spiralcore_operator.rs` SHA `1e170320…`.
- Status: complete (finite), live as a spec.
- Why kept: it is the routing atlas of the discrete M1 model ("the current discrete routing atlas is a sixteen-root E8 orbit with 64 finite actions", design §Geometry).
- Note: "The first monolithic discovery proof reached Lean's default reduction-depth limit", so it was split into connected transition certificates (`docs/GEOMETRY.md`).
- Feeds: Route, Flock, Learning; Cl(0,6) naming in later runtimes (`step_spiralcore_cl06_layer`).

### MECH-lexlean-r4-08: Ternary binder forest (R4-04)
- What it is: canonical construction for contexts 1..243 (= 3⁵): each atom appends a level-0 leaf; whenever the newest three frontier roots share a level they become a parent at the next level. Nodes are serialised as four words. An independent general validator accepts valid non-canonical forests (frontier ≤ 16) and preserves the source's first-error order (`docs/BINDER.md`).
- Evidence: 165 controls (153 rfl, 12 decide). Authority `metadata.rs` SHA `27e53e4f…`. VERIFIED-CODE.
- Status: complete (finite spec). Feeds Route/Flock (global stages 1,3,9,27,81,243).

### MECH-lexlean-r4-09: Route read over carried row roots (R4-07)
- What it is: bounded framed descent of the binder tree. Each payload block picks a root port and is transported along signed-axis actions; cost is L1 ≤ 8, Hamming ≤ 4; repeated identities retained; virtual (counterfactual) views supported. Port of `discrete.cu::route_vector`, `move_action`, `root_cost` (SHA `8cc15ccb…`).
- Evidence: 58 controls; the 2 quantified theorems on route length (MECH-03). VERIFIED-CODE.
- Status: spec complete; never executed in the served product. Upstream board: "Today Route gets 20 proposals in 16,404 updates" (`tests/fixtures/evidence/upstream-board.json`, route-read).

### MECH-lexlean-r4-10: Flock and Relation reads with ternary gates (R4-10)
- What it is: per-row causal neighbour selection by geometric frame, transport into the reader's frame, actual-count consensus, cumulative synchronous sweeps; Relation adds five edge types. Gate inventory `blocks·globalStages` (+`5·globalStages` for Relation). Wire gates {0, 2³²−1, 1} map to trits {0, −1, +1}. Port of `gate_value`, `snap`, `frame_block`, `flock_vector`.
- Evidence: 122 controls; `docs/FLOCK.md`. VERIFIED-CODE. Later runtimes reuse the name "Starling Flock" for unrelated sparse attention windows (MECH-27).
- Status: spec complete, not executed in product.

### MECH-lexlean-r4-11: Rank-margin hinge objective and admission writer (R4-03, R4-05)
- What it is: hinge `h = max(0, margin + d_target − d_rival)` (0 when no rival; absence is a separate flag). Objectives: nearest-address `8T + W·A`; address-rank `8T + W·R`, with `R = max(rank − keptCells, 0)`; width W ∈ {16..128 step 8}; overflow and sentinel collisions are typed (`WeightedOutcome.arithmeticOverflow`). The writer selects occupied cells (admission shortlist), ranks exactly and returns a typed receipt. Carriers use integers as `nonnegative n | negative n (= −(n+1))`.
- Evidence: 91 + 72 controls; `docs/OBJECTIVE.md`, `docs/ADMISSION.md`. VERIFIED-CODE.
- Note: "The pinned development SDK emits unexposed helper bodies for primitive subtraction and multiplication. Imported proofs could not reduce them", so arithmetic was redefined structurally with chunked fuel (`docs/OBJECTIVE.md`).
- Status: spec complete. Feeds Learning and Prediction.

### MECH-lexlean-r4-12: Finite learning transitions (discrete counterfactual training, R4-08)
- What it is: enumerate every candidate move (a codebook root, route index or gate) for one table entry, evaluate the integer loss under each, commit only a strictly improving move, guarded by binding and epoch. Flattened index `token·blocks + block`; Binding = model instance + Spec + ReadSpec + policies + seed + geometry and source digests.
- Evidence: 156 controls. "They do not establish a universal correctness theorem, counterfactual read execution … or permission to train" (`docs/LEARNING.md`). VERIFIED-CODE.
- Status: spec only; no training ran through it. The upstream board lists this as the ACTIVE learning law of uor-r4 with "no arm passes the bars so far" (board `discrete-learning`).

### MECH-lexlean-r4-13: Composed Engine (R4-11/R4-12)
- What it is: seeded initialisation, carried causal windows, full-batch admission, all read modes, paired counterfactual reads and writer scores, guarded transitions: the whole M1 step as one LexLean function.
- Evidence: 100 controls (`EngineControls`); `docs/ENGINE.md`. VERIFIED-CODE.
- Status: spec; the shipped "engine" name was later reused for the autonomous CI loop (MECH-31). Do not confuse the two.

### MECH-lexlean-r4-14: Tokenizer stack (Unicode R4-13/14, rank-BPE R4-16, JSON tokenizer R4-20, raw-byte BPE R4-21, ByteBpe4096)
- What it is: pinned Unicode predicates, strict and lossy UTF-8, the GPT-2 reversible byte alphabet (3,865 controls); rank-BPE with added tokens, pretokenisation, rank ties, all-occurrence merging (58 + boundary controls); JSON tokenizer extraction. The served runtime uses uor-r4's 4,096-token byte BPE (`crates/wasm/src/tokenizer.json`, SHA `d36d3e87…`, BOS 0, EOS 1) in handwritten Rust `ByteBpe4096` (`lut_stack_exec.rs:4`); Qwen3 lanes use the Qwen BPE (`holo_geometric_runtime.rs:596`), V12 uses SmolLM2's.
- Evidence: VERIFIED-CODE.
- Status: LexLean tokenizer = spec; Rust tokenizers = live.
- What went wrong: before 4 Nov the served chat used "word-piece/stem hashing into 280 concept basins (`UR4GLM08`)" (`GAP_ANALYSIS.md` §1). The exact tokenizer was a gap fixed late.

### MECH-lexlean-r4-15: Integer/codec infrastructure (Words R4-09, Codebook integers R4-19, JSON number/parser R4-16/17, Snapshot codecs R4-18/22, SnapshotParameters)
- What it is: exact fixed-width u32/u64/u128 arithmetic, rotations, endian codecs; JSON number admission (exponent saturation, rounding ties); bounded JSON parser; Snapshot storage codec and parameter projection (`UR4SESS1` session snapshots).
- Evidence: ~6,000 controls (§3 table). VERIFIED-CODE.
- Status: complete as spec. It is the bulk of the proof count but not model semantics.

### MECH-lexlean-r4-16: Mechanism and evidence catalog (R4-17), with a frozen copy of uor-r4's 27-mechanism board
- What it is: `R4.Evidence`, `EvidenceCoverage`, `EvidenceDescription*`: closed enums of 27 mechanisms, statuses, a 21-edge family tree, slot map, 18 recorded contradictions, and coverage admission (seven ordered phases, cycle detection with ancestor paths). Fixture `tests/fixtures/evidence/upstream-board.json` (SHA `357cdfc9…`) is uor-r4@4611538 `docs/labs/repo-renormalization-2026-10-19/audit/mechanisms/board.json`: counts ACTIVE 10 / READY 4 / PARKED 13.
- Evidence: 358 catalog + 63 coverage + description controls; plants such as "promoting Hopf from PARKED to ACTIVE" were rejected (`docs/EVIDENCE.md`). VERIFIED-CODE.
- Value for the thesis: a dated, hash-pinned snapshot of uor-r4's own mechanism verdicts as of 19 Oct (status reasons saved at `/home/user/scripts/lexlean-r4/board.md`, mirrored in §7). Hopf observation, spin weights, VSA, E8 orbit memory, ternary/XOR and R4G1 are PARKED there; lut-serving, prime-zeta codebook, Flock, Relation, Route, admission, address cells, hinge, discrete learning and BPE are ACTIVE.

### MECH-lexlean-r4-17: Target-free prediction refinement (R4-19 "Prediction")
- What it is: target-free writer with occupied-cell selection and global token ranking, required to factor through the supervised writer (the shared-selection and receipt-factorisation theorems are 3 of the 5 quantified theorems).
- Evidence: 31 + 33 controls and seven rejected mutants (`docs/PREDICTION.md`). "Mandatory integration and general refinement proofs remain pending." VERIFIED-CODE.
- Status: partial; never wired into serving.

### MECH-lexlean-r4-18: Prime-zeta codebook (spec only)
- What it is: every token gets a fixed address from its rank-th prime plus Riemann-zeta-zero phases (`docs/specs/codebook-design.md:19-50`, authority `prime_zeta.rs` SHA `2f1ab07f…`: `first_n_primes`, `generate_codebook`, PrimeZeta and TangentNull modes).
- Evidence: no LexLean implementation; only the catalog constructor `primeZetaCodebook` (`src/R4/Evidence.lex.tex`) and the specs `codebook-design.md`, `prime-rank-certificate-contract.md`. VERIFIED-CODE (absence).
- Status: never-run here. Upstream: ACTIVE, "trained-attribution comparison … NOT_RUN" (board).
- Link: the prime router theme; see also MECH-22.

### MECH-lexlean-r4-19: UR4GLM01–08 basin/horizon "generalized GLM" and hard-coded chat intercepts (3–4 Nov)
- What it is: concept "basins" (165→280), vocabulary stems (8,084→10,781), "token horizons" and transitions trained by `gpu/general_glm.cu` (4 kernels) and compiled into `crates/wasm/src/glm_weights.rs` (135,401 lines). Plus `gpu/glm_reasoner_template.rs` (4,666 lines): `synthesize_general_glm_response` with anaphora rules and puzzle solvers.
- Evidence: `gpu/rtx5090_training_receipt.json`: 280 basins, `final_basin_loss = 0`, `kernel_elapsed_ms = 169.934` (VERIFIED-LOG). Commits `e76a3b29`→`f7949766`.
- Status: abandoned 4 Nov. Reason: `GAP_ANALYSIS.md` Gap 3: "hardcoded `if/else` string intercepts (`is_self_inquiry`, `is_how_you_work`, `is_pure_greeting`, …) that returned static prebuilt paragraphs instead of running next-token prediction". They were deleted when lut-stack/8 replaced them (`5d91033c`).
- What went wrong: a chat demo built from templates and a 170 ms "training". `glm_weights.rs` is still compiled into the crate.

### MECH-lexlean-r4-20: `UORLUT01` integer lut-stack/8 native model (`bootstrap_v8.uorlut`): "UOR-R4 Native" chat
- Aliases: `uor-r4.lut-stack/7`, `/8`; `UORLUT01`; `bootstrap_v8.uorlut`; "uor-r4-glm-v8-2b"; R4-23/R4-26/R4-27; `LutStackModel`/`LutStackSession`.
- What it is: uor-r4's D11 integer serving stack re-implemented in handwritten Rust (`crates/wasm/src/lut_stack_exec.rs`, header lines 1-12). A 111-section container holds `writer.table` (4,096×256 i16 Q12, ONE=4096, 64 quaternion cells × 4 lanes) and a 6-layer SpiralCore/FBS recurrence: Cl(0,6) 64-state signed-axis route gather, 16-head Q31 retention `RETAIN_LAMBDA_Q31`, Hamilton quaternion FFN `q_mul_q12`, RMS norm gain. It also has depth-2 and depth-6 64-bit quaternion-sign-code Hamming read heads (`hamming.d2/d6`), `/7` turn memory (`memory.opening` sorted `[u32;8]→u32`, `memory.reply` `[u32;9]→u32` or `packed12`), `/8` point-key (`memory.point`: 8-D Q12 rows, L1 plurality `vote_k = 8` over 8 salient tokens), a ternary associative bank, and readout by whole-table L1 nearest token (no softmax, no matmul). Generation: at each step, look up `memory.reply` keyed by the reply anchor and the last 4 tokens. On a hit, blend the state toward that token's writer row and emit it (`source_mechanism = "turn_memory_reply"`, `lut_stack_exec.rs:4006-4043`). Otherwise use `point_key_vote`, `ternary_assoc_nearest`, then `whole_table_nearest`.
- Training: `gpu/train_uorlut_v8.rs` starts from uor-r4's RTX-5090 trunk `k2-s1.uorlut`, refines 2,836 active token rows in `writer.table` by discrete coordinate sweeps over 542 dialogue turns, and compiles memory tables (`GAP_ANALYSIS.md` Gap 5).
- Evidence:
  - First build: 22,449,792 bytes, 2,118 openings, 220,307 reply transitions, 2,792 point rows (DOC-CLAIM, `GAP_ANALYSIS.md`).
  - HEAD build: 40,432,960 bytes (VERIFIED, `ls`), grown by engine ticks (MECH-31).
  - Track 2 sharded build `gpu/weights/manifest.json`: 188,728,472 bytes, `total_parameters` 2,074,146,944, 11,405,402 reply entries, 46,669 point rows, 483,328 ternary-assoc rows, HF repo `caseyallard/uor-r4-store` (VERIFIED file). "2.085B parameters" (`4196ddcb`) counts table capacity of the sparse associative bank, not trained weights: 188.7 MB cannot hold 2.07 B parameters at any standard precision.
  - No held-out language metric in the repo.
- Baseline: uor-r4 `uor-r4-serve/src/lut.rs` (`k2-s1.uorlut`: 1,341 openings, 114,507 reply rows).
- Status: live as the offline/default-native lane until 16 Nov, then demoted under the Qwen3 holo lanes (`public/app.js:344` default `uor-r4.qwen3-0.6b-holo`). Still the target of engine ticks.
- Why: replace the template chat with "genuine end-to-end integer autoregressive language model" (`GAP_ANALYSIS.md` intro).
- What went wrong: the decoder emits stored training replies whenever the opening or point key matches. The survey's "retrieval of training replies" is confirmed in code (VERIFIED-CODE). Quality is bounded by the reply table, and the trunk's contribution is untested (no ablation with memory off).

### MECH-lexlean-r4-21: `/8 → /7` paraphrase continuation handshake (canonical reply anchors)
- What it is: `memory.point.anchors` with `anchor_len = 24` stores `[canon_reply_ids(8), p_open_ids(8), salient(8)]`. When `/8` recovers a paraphrased opening, `anchors.reply` is reset to the canonical training reply, so `/7` keeps hitting token by token.
- Evidence: `GAP_ANALYSIS.md` Gap 4 ("Bug in uor-r4 … collapse into whole-table L1 nearest fallback"); code in `lut_stack_exec.rs` (point-key paths). VERIFIED-CODE / DOC-CLAIM for the uor-r4 bug.
- Status: live. It makes retrieval more complete: a paraphrase returns the whole stored reply.
- Link: a fix that could be upstreamed to uor-r4 `uor-r4-serve/src/lut.rs`; open whether it was.

### MECH-lexlean-r4-22: Durable turn memory with PrimeAddress GCD sieve and +3σ manifold gate (R4-24 "M3")
- What it is: scoped fact slots, session envelopes, prime directories; `resolvePrimeAddress` intersects sorted prime lists (`sortedMergeGcdOverlap`), i.e. facts addressed by products of primes and retrieved by shared-factor (gcd) overlap; `manifoldSketchGate` admits at +3σ (2144/4096).
- Evidence: `src/R4/DurableMemory.lex.tex` (19 declarations), 19 controls. VERIFIED-CODE (spec). The runtime counterpart is the `dialogue_memory::recall` multi-turn fact sieve (`lut_stack_exec.rs:11`).
- Status: spec plus partial runtime. Upstream: "Exact addressed memory … prime-keyed exact log and gcd sieve" is PARKED (board `exact-memory`).
- Link: prime routing/addressing theme (Stage 4).

### MECH-lexlean-r4-23: M1 discrete trunk, 19 tables (R4-23 in README numbering, `R4.DiscreteTrunk`)
- What it is: 12,288 bits/token; 4-block base-17 orbit-root packing (`pack4BlockRoots`); causal-successor scan; sparse triple lookup; level-3 joint pointer score.
- Evidence: 17 declarations, 19 controls; `gpu/discrete.cu` (718 lines). VERIFIED-CODE.
- Status: spec plus CUDA; not served.

### MECH-lexlean-r4-24: Exact arithmetic: radix-B orbit addition, 17-root icosian Z[φ] snap, PRLL mass conservation (R4-20/R4-27, SpiralCoreFbs R4-24)
- What it is: multi-digit radix-B addition with Cl(0,6) step actions; icosian snap choosing among 17 roots by exact √5 comparison (`belowDSqrt5`: 5a² < d; `phiScoreStrictlyBeats`); quaternion norm check. "PRLL": a rational allocation of integer mass summing exactly to Q = 1,000,000 (`prllAllocateMass`) used instead of softmax; zero-affinity fallback when ΣS = 0.
- Evidence: `src/R4/ExactArithmetic.lex.tex` (18 declarations, 23 controls), `SpiralCoreFbs.lex.tex` (25 controls), `gpu/spiralcore_fbs*.cu`. VERIFIED-CODE.
- Status: spec; PRLL used by GLLM v9/v10 (MECH-25).
- Link: the "golden integers / icosian" line in uor-r4.

### MECH-lexlean-r4-25: UOR-R4-GLLM v9 / v10 / v11 (`UORGLLM9`) compositional geometric LM
- What it is (`crates/wasm/src/gllm_v9.rs:1-12`): a multi-layer GQA KV-cache decoder with "Cl(0,6) FWHT-64 integer butterflies + 256-entry discrete T-MAC Q12 LUTs + 81-state packed-ternary T-MAC activation lookup readout", PRLL in place of softmax, a context-gated pointer-copy head, `turn_memory_entries == 0` enforced, hinge-loss training in CUDA (`gpu/train_gllm_v9.cu`, `train_gllm_v10.cu` 3,019 lines, `train_v11_gpu.cu` 2,811) with claimed bit-exact wasm parity. v11 adds Poincaré-ball clamping, Grassmannian and Spin(d) "gauge", and RoPE by CORDIC Q12 (plan `docs/plans/2026-11-14-…-gllm-v11.md` §3).
- Evidence (VERIFIED-LOG):
  - `gpu/rtx5090_gllm_v9_receipt.json`: 6L×128D, hinge 700.9→58.3, post-quant exact-token accuracy 98.67 %, 176 s, 5,250 sequences.
  - `gpu/rtx5090_gllm_v10_receipt.json` (actually RTX 4090, cc 8.9): 16L×256D, val exact-token accuracy 98.05 %, 11,282 s; 100,000 train / 847 eval sequences from the templated `UORCORP3` generator (`gpu/build_v10_corpus.rs`, `v10_corpus_cde.rs`: 138 `format!` templates).
  - `gpu/rtx4090_gllm_v11_receipt.json`: 16L×256D, best eval accuracy 97.35 %, 82.4 MB, 79 shards + 40 parity.
  - Held-out generations in the v10 receipt: templated prompts are reproduced exactly (`chat_hi` → "Hi there - glad you are here, ask any coding or system question."). A real question (`qa_page_table_tlb`) gives "Thered means meanshe( yourself earl can/ rem requines…"; `multiturn_explain_simpler` gives "E</.".
- Baseline: none. No perplexity or BPB against any reference LM.
- Status: superseded by UORR4V12/V13 (15–16 Nov). Weights remain in `gpu/weights/v9|v10`.
- What went wrong: high token accuracy measured on a synthetic templated corpus whose held-out split shares the templates, so the number measures template recall. On natural text the model fails. Corpus design was the root cause, not the geometry (INFERRED).

### MECH-lexlean-r4-26: UORR4V12 "recompiled" SmolLM2-135M (multiplier-free geometric vector stack)
- What it is (`crates/wasm/src/r4_geometric_stack.rs:1-14`; `gpu/recompile_r4_teacher.rs` 4,814 lines): the teacher's weights are re-encoded as block-32 Walsh–Hadamard plus group-32 dyadic 4-bit with per-row exponent, `(16+m)·2^(e−4)` scales. Products use 256-entry nibble-pair LUTs. Causal GQA with Q14 RoPE, a "hyperbolic Lorentz lift" (`int_arcosh1p_q24`), Starling Flock sparse positions {sink ∪ window ∪ top-k}, a 576-bit Hamming signature, a 120-vertex H4 icosian snap and a zeta `PhaseQ29` channel. A Conway–Sloane E8 quantiser is used only as an audit metric.
- Evidence (`gpu/rtx4090_r4_recompiled_v12_receipt.json`, VERIFIED-LOG): 30L×576D, 75.7 MB, mean weight relative RMS error 0.0858 (E8 audit 0.268). On 12 prompts: top-1 parity 75 %, top-5 100 %, mean KL 0.635 nats; 81.7 G nibble-LUT lookups. The 30L integer reply is fluent but drifts. The compact distilled seed (8L×256D, 4.4 MB, 3,000 distillation steps, KL+CE 0.076) is gibberish ("…the network of miserved in the most common divistring…").
- Baseline: the float SmolLM2-135M-Instruct teacher.
- Status: superseded by V13 (16 Nov). `bootstrap_v12_seed.uorr4` is still embedded.
- What went wrong: 4-bit per-row-exponent re-encoding of a 135M model loses ~25 % of top-1 agreement on 12 prompts. The "no matmul" label holds only in the sense that the multiply is a LUT gather; it is still a dense contraction (INFERRED).

### MECH-lexlean-r4-27: UORR4V13 "Holo" Qwen3 pure-integer runtime (default Studio chat; uor-r4's D90 lane)
- What it is (`crates/wasm/src/holo_geometric_runtime.rs:1-40`, `gpu/recompile_holo_v13.rs` 2,758 lines): Qwen3-0.6B (28L, d 1024, 16 heads / 8 KV, head 128, vocab 151,936) or Qwen3-1.7B. Components:
  - Weights: tied embedding as block-32 randomised-Hadamard (RHT, xorshift64 sign masks) symmetric int8; layers as Cholesky-GPTQ int4 group-32, packed `(q[k]+8) | (q[k+16]+8)<<4`.
  - Activations: per-token RHT FWHT-32 then Q13 shift into i16.
  - Kernels: `dot_i4_group32` (`:338`) and `dot_i8_group32` (`:390`) use wasm SIMD128 `i32x4_dot_i16x8` with exact scalar fallbacks; `int_fwht32_i32` (`:88`) is SIMD; `dot_i16_128` for QK.
  - Attention: pre-RoPE per-head q/k norm; Q14 RoPE; integer exp-LUT softmax (`exp_w` buffer, `:1088`; `EXP_STEP_LOG2 = −8`); "Starling Flock" sparse attention over a 512-position window with priority bins.
  - Vocabulary: SWAR 512-bit RHT-signature Hamming shortlist at `lm_head` (`hamming512_u64x8` SIMD popcount; `DEFAULT_SHORTLIST_K = 16,384`, widened 10.6× in R4-82 "for full factual/proper-noun recall").
  - MLP: SwiGLU active-neuron 256-bit shortlist (`MLP_SHORTLIST_K = 1,536`, R4-61).
  - Speed: register-tiled prefill (32 tokens), "0-LSB" exact speculative decoding (`HoloTok13SpeculativeDrafter`), WebGPU WGSL integer slabs (R4-61/64/65); OPFS/IndexedDB streaming, HTTP-206 safetensors range compilation (`HfRepoHoloStreamCompiler`).
  - Format `UORR4V13` with embedded tokenizer `UORTK13\0`; Stitch 2-of-3 XOR parity pieces (410 pieces / 205 groups for 0.6B).
- Evidence:
  - `gpu/rtx4090_holo_v13_qwen3_0_6b_receipt.json` (VERIFIED-LOG): 429.5 MB, top-1 100 %, top-5 100 %, mean KL 0.027825 nats on 12 out-of-domain prompts.
  - 1.7B receipt: 1.14 GB, top-1 91.67 %, KL 0.033533.
  - `OVERHAUL-VERIFICATION.md` reports 0.6B top-1 91.67 % and KL 0.025384, which contradicts the JSON.
  - WAT float audit on the published wasm: 0 compute float ops, 11,277 SIMD ops (`wasm-v13-foundry:wasm_float_audit.json`).
  - No tok/s measurement in-repo for the 0.6B CPU path; commit subjects claim "376ms TTFT" (`b10d270f`), DOC-CLAIM.
- Baseline: float Qwen3 teacher on the same 12 prompts.
- Status: live. Default model of the lexlean-r4 page (`public/app.js:344`). Published to uor-r4 as `uor_foundry_v13_wasm` at `lexlean-r4@0b5b6d30` (branch `wasm-v13-foundry`, 23 Nov, "D90 Studio-only external UORR4V13"); weights on branches `weights-v13-qwen3-0.6b`, `-foundry`, `-1.7b`.
- Why picked: "restore 100% real Qwen3 natural language" (`b10d270f`) after the native lanes failed to produce usable language.
- What went wrong: it is a transformer with softmax (integer exp LUT) and integer GEMV. `float_ops = 0` and `dense_matmul_ops = 0` count float operations only. Survey 01 and Hologram's trial present it as "R4's runtime"; it contradicts the no-transformer/no-softmax/no-matmul claim except under D90. The 12-prompt parity set is too small to support "lossless".
- Feeds: Hologram `r4-kernels` lifted the scalar branches of `dot_i8/i4_group32` and proved them (survey 06). The `HfRepoHoloStreamCompiler` and `HoloV13Model` are wrapped by Hologram's `r4-engine`.

### MECH-lexlean-r4-28: Native Q31 D85 lane (`UORQ31V1`)
- What it is (`crates/wasm/src/native_q31_lane.rs:1-3`; `gpu/train_native_q31_r4.rs`): a from-scratch 4-layer, d = 256, 4-head byte-level (vocab 384) model. Q31 SpiralCore/FBS (64 orbital states, 16 E8 roots, spin dimension 8), Hamilton G2 quaternion gate trained by accepting L1-improving Hamilton steps (`q31_hamilton_train_step`, `:314`), SWAR 256-bit Hamming read, D19 context-hash associative memory, and online training in the browser (`online_train_text`).
- Evidence (`gpu/rtx4090_native_q31_d85_receipt.json`, VERIFIED-LOG): 8 epochs, 2,273,280 accepted Hamilton steps, 867,491-byte checkpoint, CUDA/wasm logit checksum equal (7271024129310762567). Sample reply: " LexLean-R4 execute neural inference? LexLean-bit integer lanes simultaneously". No loss curve or held-out metric.
- Baseline: none.
- Status: live as the "offline emergency" fallback (`public/app.js:439`).
- What went wrong: the only from-scratch geometric lane has no language quality measurement. Its one sample echoes the prompt and then breaks down. Bit-exact CUDA/wasm parity was achieved; capability was not.

### MECH-lexlean-r4-29: UORR4V14 Hopf–Poincaré–Zeta–Icosian engine (20 Nov)
- What it is (`crates/wasm/src/hopf_zeta_engine.rs`): signed Hopf spinor cells S³→S²×S¹ over 16 orthants, CORDIC atan2 phases, a Poincaré-ball shell, a 120-vertex icosian snap, 64 zeta-zero Q29 phases, 576-bit signatures, and a "C1/S5 distance-split whole-context count memory". `compile_from_corpus` (`:648`) counts bigrams and distance-bucketed co-occurrences over the corpus. The built-in corpus is **8 hard-coded paragraphs about the system itself** (`:1100-1113`), named "uor-r4.qwen3-0.6b-holo-v14".
- Evidence: VERIFIED-CODE. The "10,000+ tok/s" claim (header) is emission of counted continuations. A "lifting the 80 GB/s memory bandwidth ceiling from 266 tok/s to 320,000 tok/s" sentence is itself one of the corpus paragraphs.
- Status: superseded the next day by V15; still compiled.
- What went wrong: the Hopf/zeta/icosian machinery decorates a bigram model over self-descriptive text. It is not a recompilation of Qwen3 despite the name.

### MECH-lexlean-r4-30: UORR4V15 "Qwen3-distilled" 64-basin sparse wave engine (21 Nov)
- What it is (`crates/wasm/src/sparse_basin_v15.rs`): `compile_builtin_qwen3_distilled` (`:157`) builds the model from **8 hard-coded passages** (topics such as `hopf_zeta_v15`, `rust_systems`, `lexlean_formal`, `general_assistant`, each with trigger keywords). `select_best_distilled_passage` (`:495-521`) scores `kw_hits·16,384 + zeta_resonance − 16·hamming576` and returns the best passage; waves emit 8 precomputed tokens each.
- Evidence: VERIFIED-CODE. "Distilled" from Qwen3 is not supported by the code; the passages are literals.
- Status: live as an "instant boot" mode (R4-81). Not default after R4-82.
- What went wrong: keyword routing to canned text, presented as ">10,000 tok/s" geometric serving.

### MECH-lexlean-r4-31: Autonomous homeostasis engine (R4-28) with frontier claims and Hebbian strategy weights
- What it is: `.github/workflows/engine.yml` (generated from `src/R4/AutonomousEngine.lex.tex` by `bin/r4 api sync`): cron `17,47 * * * *`, `workflow_dispatch`, push; one concurrency group; runs `bin/r4 engine tick --budget-minutes 75 --commit --push` inside the PrismPM SDK image. The six stages (`README.md` "The engine") are model check, `discover` (mint observed claims from dialogue stems, STEM and code domains and arXiv listings in `model/literature.toml`, 187 KB), `audit` (refute), `deduce` (schedule strategies by Hebbian weight w ∈ [1,16], "+2/−1" bandit, `model/engine.toml`), compile proved claims' `prompt`/`target_reply` into `bootstrap_v8.uorlut`, then mint successor hypotheses and push. Modelled on `afflom/rule30`'s engine and on `afflom/verdant-resonance`'s Peirce triadic cycle (abduction/deduction/induction) with Rule-30 F₂ induction (`model/ratchet.toml`).
- Evidence (VERIFIED-CODE/LOG):
  - `frontier.toml`: 378 claims, 377 `proved`, 1 `refuted`.
  - Each proved claim cites a theorem in `tests/lexlean/FrontierTheorems.lex.tex` (370 theorems, all `rfl`).
  - Example `frontier_r4_f378_bvgk_writer_refinement`: `verifyBvgkWriterRefinement(11,41,7,8) = EngineVerdict.mintedHypothesis(52,15)`.
  - The claim's `target_reply` is templated text, e.g. R4-F376 "Publication catalogtwosixoneonepfouroneninezeroone in csai demonstrates grounded mechanisms…" for arXiv 2611.41901.
  - 619 engine commits from 5 Nov to 2 Dec.
- Baseline: none.
- Status: paused/stopped since 2 Dec 14:04 UTC (tick 375).
- What went wrong: "proved" means an arithmetic predicate on stem-hash numbers evaluates by `rfl`. "Self-improvement" appends canned prompt/reply pairs to the retrieval tables of MECH-20 and grows `bootstrap_v8.uorlut` (40,430,592 → 40,432,960 bytes in the last tick). No capability metric gates a tick. The survey's characterisation is confirmed.

### MECH-lexlean-r4-32: Dual-surface ratchet and lift register (R4-78/R4-83/R4-84/R4-85, "RatchetGen")
- What it is: `xtask/src/dual_surface_ratchet.rs` and `lift_register.rs` classify every Rust function as lifted, effect, foreign or residue. Each tick picks one residue function, emits `src/R4/RatchetGen<N>.lex.tex` (a verdict inductive and `verify*`/`breaks*` booleans over literals) and `tests/lexlean/RatchetGen<N>Controls.lex.tex` (5 `rfl` controls), then inserts `debug_assert!(…verify_ratchet_gen_N_admitted())` and a doc line "Formal R4.RatchetGen87 dual-surface lifted slice" into that function. Example from `fee82f8`: `SmolTokenizer::map_to_model_vocab` in `r4_geometric_stack.rs`. Watermarks are in `model/ratchet.toml` (`min_lifted_functions = 2828`, `max_residue_functions = 40`); `sovereign_ratchet.rs` holds the constants. The Lean check runs only "when `lexlean` CLI is present" (`dual_surface_ratchet.rs:1354-1375`).
- Evidence: 87 RatchetGen modules, 433 controls. Residue 128 at gen-2 (`288e2677`, 22 Nov) → 40 at gen-87. VERIFIED-CODE.
- Status: stopped with the engine.
- What went wrong: "lifted" is a syntactic annotation. The asserted predicate is a constant unrelated to what the function computes, so the ratchet raises a metric without adding verification. This is Goodhart's law on the lift register (INFERRED).

### MECH-lexlean-r4-33: Weight delivery: shards, Stitch 2-of-3 parity, CacheStorage/IndexedDB/OPFS, κ-store, HF range streaming
- What it is: `.uorlut.partNNN` 512 KiB shards with a manifest; `UORSHRD1` sharding (R4-31 track D); Stitch `stitch/xor-2-of-3/1` parity pieces (any 2 of {A, B, A⊕B} recover); `HoloKappaStore`/`OpfsKappaStore` (BLAKE3/SHA κ-addressed pieces, R4-50); `HOLOSLAB2` OPFS slabs; ≤48 MiB streaming pack hydration with 404-mirror blacklisting (R4-66); HTTP-206 safetensors range streaming and in-browser GPTQ-to-UORR4V13 compilation; COOP/COEP-credentialless service worker (`site/coi-serviceworker.js`).
- Evidence: VERIFIED-CODE (`holo_kappa_store.rs`, `stitch_fabric.rs`, `gpu/weights/*/manifest.json`); receipts list parity groups.
- Status: live.
- Link: uor-r4's Studio uses the same Stitch packs and `v13_stitch_recover_pair` (survey 01); `afflom/stitch`.

### MECH-lexlean-r4-34: MVM-Wasm RV64IMAC microVM with in-sandbox C compiler and SpiralCore vsock (R4-37/57/58/63/67)
- What it is (`crates/wasm/src/mvm.rs:1-7`, 8,106 lines; `mvm_cc.rs` 3,412; `mvm_shell.rs` 9,492; `mvm_initramfs.bin` 12 KB `UORMVM01`, later `UORMVMZ1`; guest packages `gpu/mvm_guest/*.c` built with clang rv64imac): a deterministic, zero-`unsafe` RV64IMAC+Zicsr interpreter with a Linux riscv64 syscall layer, 64 KB copy-on-write block storage, a C-to-ELF64 compiler, a POSIX-ish shell with Rust coreutils, Wasm container adapters (node/npm/esbuild, Pyodide by SRI, WASI, sqlite3), zero-NIC `AF_VSOCK` only, `{{MVM_SECRET:…}}` placeholder substitution at the host, and "SpiralCoreNet AF_INET→SPVS encapsulation".
- Evidence: VERIFIED-CODE; tests `crates/conformance/tests/r4_63_mvm_linux_container.rs`, `r4_67_mvm_polyglot_toolchain.rs`, `tests/e2e/mvm_polyglot_e2e.mjs`.
- Status: live. **The source is here.** uor-r4's `crates/uor-r4-mvm` was extracted from `lexlean-r4@288e2677` (22 Nov, an engine-tick commit on `main`) (survey 04). R4 vendors the built wasm.
- Link: R4 and uor-r4 Studios (the "MVM" of both). Unrelated to `tinylabscom/mvm`.

### MECH-lexlean-r4-35: LexLean Studio web app (`public/`, R4-26/39/60/62)
- What it is: a 6-file closure (`index.html`, `app.js` 751 KB, `app.css`, `lexlean_r4.js` 736 KB wasm-bindgen glue, `lexlean_r4_bg.wasm` 12.0 MB, `provenance.json`). It offers a Cursor-like workbench (Cmd+K, Tab completion, Composer), the "lexlean-sh" MVM terminal, git/PR panel with a GitHub token vault, preview iframe, Neural HUD/3D "holographic brain", OTel-style traces (`uor.gllm.trace/1`), a Cloudflare Worker relay (`relay/worker.mjs`, wss), and OpenAI/Anthropic-shaped handlers inside the wasm (`api.rs`). Live at https://casey-allard.github.io/lexlean-r4/ (stage0).
- Evidence: VERIFIED-CODE; 42 e2e harnesses in `tests/e2e` (Node, zero dependencies); `TEST_READY.md` "All 129 test cases … pass" (DOC-CLAIM).
- Status: live (frozen since 2 Dec).
- What went wrong: the gates require zero URL literals, `fetch(`, `parseFloat(` or `parseInt(` in `app.js` and a ≤13.5–15 MiB wasm (`docs/superpowers/plans/2026-11-20-…roadmap.md` "Global Constraints"). This produced code contortions (`83b4445a` "rename Number(bits[i]) temp to satisfy browser_closure zero-narrowing check"). It is one of three divergent studios (R4, uor-r4, lexlean-r4).

### MECH-lexlean-r4-36: Data formats introduced here
| Magic / schema | What | Introduced | Where |
|---|---|---|---|
| `UORLUT01`, `uor-r4.lut-stack/7`, `/8` | integer LUT stack container (111 sections) | 1 Nov I/O (`622964a6`), executed 4 Nov | `lut_stack_exec.rs`; `gpu/served-s1.header.json` (lut-stack/7 header: context 192, vocab 4096, width 256, `projection = spiralcore_fbs`, `gate = hamilton`, `rec_gates = geometric-retention`, memory 26,450 openings / 573,801 replies) |
| `UR4SESS1` | session snapshot | 1 Nov | `lib.rs` |
| `UR4WGHT1` | weight pack I/O | 2 Nov (`88063f9f`) | `lib.rs` |
| `UR4GLM01..08` | basin/horizon GLM weights | 3–4 Nov | `glm_weights.rs` |
| `UORGLLM9` (+`UORCORP2/3`, `UORPRMP1`, `UORVOCB9`) | GLLM v9–v11 model and corpus | 10–15 Nov | `gllm_v9.rs`, `gpu/build_v*_corpus.rs` |
| `.uorr4`, `uor-r4.geometric-vector-stack/12` | V12 recompiled stack | 15 Nov | `r4_geometric_stack.rs` |
| `UORR4V13`, `UORTK13\0`, `HOLOSLAB2`, `.holo v4` | Qwen3 holo container, tokenizer, OPFS slabs, Hologram app archive | 16–20 Nov | `holo_geometric_runtime.rs:20-24`, `prism_holo_compiler.rs` |
| `UORQ31V1` | native Q31 checkpoint | 16 Nov | `native_q31_lane.rs` |
| `UORR4V14` | Hopf–zeta bigram engine | 20 Nov | `hopf_zeta_engine.rs:805` |
| `UORR4V15` | 64-basin passage atlas | 21 Nov | `sparse_basin_v15.rs:19` |
| `UORSHRD1` | shard container | 8 Nov (`c9fb4e83`) | `lut_stack_slots.rs` |
| `UORMVM01` / `UORMVMZ1` | MVM initramfs | 10 / 19 Nov | `mvm.rs`, `mvm_initramfs.bin` |
| `R4SPORE1` | sovereign generation record | R4-84 | `model/ids.toml` R4-84 |

### MECH-lexlean-r4-37: Planted-defect gates, watermark gates and agent-written audits
- What it is: every gate needs a recorded planted defect (`AGENTS.md` "Gate quality"). `xtask` gates: `audit-deferral` (no TODO/FIXME), `audit-limits`, `check-model` (CONFORMANCE.md equals `model/ids.toml`), `audit-bootstrap` (template.lock), `cargo deny`, browser-closure tests, `ratchet-check`, `check-measures` (`float_ops = 0`, `matmul_ops = 0`, `kappa_residue`). Audits: `docs/audit/2026-11-14-architecture-audit.md` (authors "Worker 1 (`teamwork_worker_m1_1`), Challenger 1…"; verdict "APPROVED (FULL CONFORMANCE & ADVERSARIALLY VERIFIED)"), `OVERHAUL-VERIFICATION.md`.
- Evidence: VERIFIED-CODE/DOC.
- Status: live.
- What went wrong: gates check form (no TODO, no Python, file count, byte digests, operation counts) and never capability. Audits are agent-written self-certification of plans ("Modifications strictly confined to docs/plans/ and docs/audit/" is the main check). `float_ops`/`matmul_ops` counters pass a softmax transformer (MECH-27).

### MECH-lexlean-r4-38: 500B-parameter scaling and self-improvement report (document artefact)
- What it is: `docs/reports/scaling-500b-self-improvement.md` (56 KB, "Status: Authoritative Reference Architecture"): a generic dense/MoE 500B feasibility study (compute, parallelism, synthetic curriculum, RSI oracles) plus §8 "Bypassing the 500B Dense Brute-Force Wall: UOR-R4 Custom CUDA Kernels & Laptop-Scale Frontier Architecture". Added 6 Nov (`d68d157f`, `70cb6c20`).
- Evidence: DOC-CLAIM only; no measurement ties it to R4 geometry.
- Status: inert. Do not cite as R4 evidence (agrees with survey 02).

## 4. Results table

| Metric | Value | Baseline | Model / line | Date | Source | Class |
|---|---|---|---|---|---|---|
| Theorems in `tests/lexlean` | 15,477 (rfl 15,063; decide 392; constructor 19; induction 2; cases 1); 5 with ∀-params | none | LexLean controls | HEAD | `proofs.py` over `tests/lexlean` | VERIFIED-CODE |
| Theorems in `tests/fixtures` | 826 (53 with ∀-params, 38 induction, 51 apply) | — | proof-engineering fixtures | Oct | `proofs.py` | VERIFIED-CODE |
| Declared axioms / `sorry` | 0 / 0 | — | all | HEAD | `"axioms":[]` everywhere | VERIFIED-CODE |
| Geometry controls | 774 (4,096 compositions, 64 inverses, 1,024 action×root) | uor-r4@4611538 | R4-02 | 21 Oct | `docs/GEOMETRY.md` | VERIFIED-CODE |
| BLAKE3 vectors proved by kernel | 18/35 (255/272 controls); case 18 (1,025 B) 89.92 s | official vectors | R4-15 | 27 Oct | `docs/BLAKE3.md:7,258` | VERIFIED-LOG |
| BLAKE3 "all 35" | claimed | — | R4-15 | 1 Nov | `622964a6` | UNVERIFIED |
| Object controls | 331/403 | — | R4-13 | 26 Oct | `docs/CONTINUATION.md:173-175` | VERIFIED-LOG |
| Object257 whole digest | timeout 300 s; OOM at 900 s / 4 GiB | — | R4-13 | 23 Oct | `docs/continuation/2026-10-23/evidence/original257-timeout*.json` | VERIFIED-LOG |
| HashWire restoration | 78/78 roots, 636 controls, 41,976 declaration audits, 468 kernel replays; mutation qualification 2/7 | — | R4-11 hash | 24 Oct | `docs/continuation/2026-10-24/hash-restoration-completed/RESULTS.md` | VERIFIED-LOG |
| Combined development graph | 11,150 controls, 116 modules, 13,472 empty-axiom audits, 116 kernel replays | — | 19 components | ~22 Oct | `docs/CONTINUATION.md:173` | DOC-CLAIM |
| UR4GLM08 training | 280 basins, final basin loss 0, 169.9 ms kernel | none | UR4GLM08 | 4 Nov | `gpu/rtx5090_training_receipt.json` | VERIFIED-LOG |
| lut-stack/8 v8 first build | 22.45 MB; 2,118 openings; 220,307 reply transitions; 2,792 point rows | uor-r4 k2-s1: 1,341 openings, 114,507 replies | UORLUT01 | 4 Nov | `GAP_ANALYSIS.md` Gap 5 | DOC-CLAIM |
| lut-stack/8 sharded | 188.7 MB; "2,074,146,944 parameters"; 11.41 M reply entries; 46,669 point rows | — | uor-r4-glm-v8-2b | 4 Nov | `gpu/weights/manifest.json` | VERIFIED (file); parameter count misleading |
| `bootstrap_v8.uorlut` at HEAD | 40,432,960 B | 40,430,592 B one tick earlier | UORLUT01 | 2 Dec | `fee82f8` diffstat | VERIFIED |
| GLLM v9 6L×128D | post-quant exact-token accuracy 98.67 %, hinge 700.9→58.3, 176 s | none | UORGLLM9 v9 | 10 Nov | `gpu/rtx5090_gllm_v9_receipt.json` | VERIFIED-LOG |
| GLLM v10 16L×256D | val exact-token accuracy 98.05 %; real QA reply gibberish | templated eval split | UORGLLM9 v10 | 13 Nov | `gpu/rtx5090_gllm_v10_receipt.json` (RTX 4090) | VERIFIED-LOG |
| GLLM v11 16L×256D | best eval accuracy 97.35 %, 11,012 s | templated | UORGLLM9 v11 | 15 Nov | `gpu/rtx4090_gllm_v11_receipt.json` | VERIFIED-LOG |
| V12 SmolLM2-135M recompiled | top-1 75 %, top-5 100 %, KL 0.635 nats (12 prompts); weight rel-RMSE 0.0858 | float teacher | UORR4V12 | 15 Nov | `gpu/rtx4090_r4_recompiled_v12_receipt.json` | VERIFIED-LOG |
| V12 compact seed | KL+CE 0.076 after 3,000 steps; output gibberish | teacher | UORR4V12 seed | 15 Nov | same | VERIFIED-LOG |
| V13 Qwen3-0.6B int4 | top-1 100 %, top-5 100 %, KL 0.027825 (JSON); top-1 91.67 %, KL 0.025384 (doc) | float Qwen3 | UORR4V13 | 16 Nov | `gpu/rtx4090_holo_v13_qwen3_0_6b_receipt.json`; `OVERHAUL-VERIFICATION.md` | VERIFIED-LOG (contradictory) |
| V13 Qwen3-1.7B int4 | top-1 91.67 %, top-5 100 %, KL 0.033533; 1.14 GB | float Qwen3 | UORR4V13 | 16 Nov | `gpu/rtx4090_holo_v13_qwen3_1_7b_receipt.json` | VERIFIED-LOG |
| V13 wasm float audit | 0 compute float ops; 11,277 SIMD ops; 11,431,737 B | — | uor-foundry-v13-wasm | 23 Nov | `wasm-v13-foundry:wasm_float_audit.json` | VERIFIED-LOG |
| Native Q31 D85 | 2,273,280 accepted Hamilton steps; CUDA = wasm logit checksum; sample reply incoherent | none | UORQ31V1 | 16 Nov | `gpu/rtx4090_native_q31_d85_receipt.json` | VERIFIED-LOG |
| V14 / V15 speed | ">10,000 tok/s" | — | UORR4V14/15 | 20–21 Nov | file headers | DOC-CLAIM (canned text) |
| Studio wasm size | 12,024,074 B (HEAD); 12,533,609 B (14 Nov); 10,486,024 B (v0.13.0) | ≤15 MiB gate | public | — | `ls`; audit §3.4; `OVERHAUL-VERIFICATION.md` | VERIFIED / DOC |
| Lift register | residue 128 (gen-2, 22 Nov) → 40 (gen-87, 2 Dec); lifted 2,828 | ratchet ceilings | RatchetGen | — | commit subjects; `model/ratchet.toml` | VERIFIED-LOG |
| Frontier claims | 378 (377 proved, 1 refuted); 370 FrontierTheorems, all `rfl` | — | R4-28 engine | 5 Nov–2 Dec | `frontier.toml`; `proofs.py` | VERIFIED |
| Engine ticks per day | 96 (6 Nov) → 3 (2 Dec); last tick 375 | — | engine | — | `git log --author=r4-engine` | VERIFIED-LOG |
| Cursor workbench e2e | 129/129 pass | — | studio | Nov | `TEST_READY.md` | DOC-CLAIM |

## 5. Decisions and pivots (dated)

| Date | Decision / pivot | Reason as stated | Source |
|---|---|---|---|
| 21 Oct | Approve full-scope design: pure LexLean port of uor-r4 with generated Rust/wasm and Pages, GPU and durable memory kept in scope | "Approve the full-scope design"; alternative 2 (serving-only) rejected because it "excludes executable training" | `docs/specs/2026-10-21-lexlean-r4-design.md:3,26-38` |
| 21–22 Oct | Prove controls before definitions; record RED (`LLR3005`) then GREEN; plant mutants (`LLV7002`) | template R3 and "Gate quality" | `AGENTS.md`; `docs/EVIDENCE.md` |
| 23 Oct | "refocus on LexLean product implementation"; merge checkpoints through PRs, GitHub as source of truth | "Casey requested that reviewed development checkpoints and this plan be merged through PRs to `main`" | `7743ed0b`; `docs/CONTINUATION.md:17-22` |
| 23 Oct | No further equivalent limit raises for the Object257 proof | "Do not repeat equivalent limit increases" after the 900 s OOM | `docs/CONTINUATION.md` (Whole Object257 row) |
| 24 Oct | Archive the UInt/ByteArray BLAKE3 primitive experiment (20 controls, none accepted) | "independently reviewed archival decision" | `docs/continuation/2026-10-24/blake3-primitives-disposition/README.md` |
| 27 Oct | BLAKE3 "fifth-round source pause checkpoint"; three-day gap to 30 Oct | none recorded | `a965cf73` |
| 30 Oct | Studio modelled "in pure LexLean and PrismPM"; Pages workflow; SDK candidate bound; LexLean 0.4.0 / language 1.2 | — | `df247b46`, `a70c1724`, `edf647c2` |
| 30 Oct | BLAKE3 CI coverage reduced 18→9 published cases | "to meet CI budget" | `c3eb095e` |
| 3 Nov | Conformance stops calling `lexlean verify` (lock check only) | commit title "restore locked SDK and deduplicate conformance lock verification for Pages deploy" | `5022f737` |
| 3 Nov | Ship "GPT-4 GLM chat UI" with GPU-trained GLM basins | — | `e068cb03` |
| 4 Nov | Replace basin templates with uor-r4's lut-stack/8; delete hard-coded intercepts | `GAP_ANALYSIS.md` Gaps 1–6 | `5d91033c`; `GAP_ANALYSIS.md` |
| 4–5 Nov | Add R4-28 autonomous engine modelled on afflom/rule30; tick opens and merges a PR, chained | "align engine.yml … with rule30" | `23436bdc`, `11e5fcb9`, `63418079` |
| 7 Nov | "overhaul Engine to real diagnostic/inference self-improvement" | — | `e63e958f` |
| 10 Nov | MVM-Wasm and GLLM v9 (no turn memory: `turn_memory_entries == 0`) | move away from retrieval | `86720e05`; `docs/plans/2026-11-10-mvm-and-gllm-v9.md` |
| 13 Nov | Train on owned RTX 4090 ("ssh wick", $0/hr) instead of rented 5090 | cost | `001db31e`; `gpu/README.md` §1 |
| 15 Nov | Recompile SmolLM2-135M into the no-matmul V12 geometry | — | `e406d53e`, `154792f5` |
| 16 Nov | v0.13.0: Qwen3 GPTQ int4 "Holo" plus native Q31 | — | `ffc2be8e`; `OVERHAUL-VERIFICATION.md` |
| 19 Nov | Restrict user dropdowns to 2 Qwen3 models plus emergency Q31 toggle | — | `25ccf816` |
| 20–21 Nov | V14 and V15 claimed "10k+ tok/s"; then R4-82 "restore 100% real Qwen3 natural language" | V15 output was not real language (INFERRED from the fix title) | `4b384d00`, `587e3cd7`, `b10d270f` |
| 23 Nov | Publish V13 wasm for uor-r4 Foundry Studio under D90 | "D90 Studio-only external UORR4V13" | `wasm-v13-foundry:README.md` |
| 23 Nov | Add deploy-gated "continue-ratchet" relay to bypass GitHub cron throttling | "bypass GitHub cron throttling" | `4fe9a613` |
| 27 Nov | Last human commit | — | `8c9b942e` |
| 2 Dec | Engine stops after tick 375 | not recorded | `fee82f8` |

## 6. What went wrong

1. **Proof by evaluation instead of proof by theorem (stated plus inferred).** Proving BLAKE3 and the object store by kernel `rfl` on concrete inputs ran into Lean reduction depth, 300 s timeouts and the 4 GiB container (MECH-05/06). Sources: "exceed pure Nat Lean reduction bounds" (`69571ded`); "Do not repeat equivalent limit increases" (CONTINUATION). Root cause (INFERRED): no reference-spec refinement theorem, so cost grows with input size. Upstream LexLean/Hologram later proved kernels generically (e.g. `Proofs.DotI4`, survey 06), which shows the better route.
2. **The verification gate was silently removed (VERIFIED-CODE).** From 3 Nov, `just vv` no longer kernel-checks the ~15k controls (MECH-04). README "proved" and "verified" claims after that date are unsupported by CI.
3. **Instance checks presented as proofs.** 97 % of theorems are closed `rfl`/`decide`; 5 general model properties exist (MECH-03). README counts such as "774 theorem controls" read as more than they are.
4. **Abandonment of the "pure" principle.** The numerics of every served model are handwritten Rust (~94k lines in `crates/wasm/src`, plus `xtask` and a 751 KB `app.js`), guarded by generated verdict predicates (MECH-01). The LexLean spec of uor-r4 M1 (R4-02..R4-12) is never executed by the product: no path runs Route, Flock or learning in the browser.
5. **Native language lanes never generalised, and their metrics measured recall:**
   - lut-stack/8 replays stored replies (MECH-20).
   - GLLM v9–v11 score 97–99 % token accuracy on templated corpora and fail on a real question (MECH-25).
   - Native Q31 has no metric and incoherent output (MECH-28).
   - V14/V15 are bigram counts and keyword lookups over 8 self-descriptive paragraphs, presented as "Qwen3-distilled" and ">10k tok/s" (MECH-29/30).
   Root cause (INFERRED): no held-out natural-language evaluation (BPB or perplexity against a reference) was ever a gate. The gates measured form (float counts, file counts, digests).
6. **Fallback to a transformer.** The only fluent lane is Qwen3 with integer softmax and GEMV (MECH-27). `float_ops = 0` and `dense_matmul_ops = 0` count float operations only, so the counters pass it. It is shipped to uor-r4 under D90.
7. **The self-improvement loop optimises its own metrics (Goodhart).** "Proved" frontier claims are arithmetic on stem hashes with canned replies appended to retrieval tables (MECH-31). The "lift" ratchet annotates one function per tick with a constant assertion (MECH-32). No capability check gates either.
8. **Scope churn.** 57 new capability IDs in 23 days (28→85), seven model lines in 18 days (3–21 Nov), UI rewrites v2–v6 and a "3D holographic brain". Agent-written plans and audits self-certify conformance (MECH-37). INFERRED: rapid agent-driven iteration without an owner-side acceptance metric.
9. **Contradictory or misleading numbers:**
   - V13 0.6B top-1 is 100 % in the JSON and 91.67 % in the doc.
   - The v10 receipt filename says rtx5090; its contents say RTX 4090.
   - "2.085B parameters" counts table capacity.
   - The README says R4-12 is the hash slice; `model/ids.toml` says R4-12 is the engine.
   - The README cites LexLean v0.4.0, while V15 passages say "LexLean 0.3.0".
10. **Why the engine stopped on 2 Dec (UNVERIFIED).** The repo has no stop record and the Actions API was not readable here. Evidence:
    - Tick rate decayed steadily (96/day → 3/day).
    - A relay was added on 23 Nov to "bypass GitHub cron throttling" (`4fe9a613`), and self-healing relays for "runner network drops" followed (`5067f646`).
    - Fixes to an "engine-blocked watchdog" landed on 27 Nov (`8c9b942e`).
    - The workflow honours `vars.R4_ENGINE != 'off'` (`engine.yml` job `if`).
    Hypotheses: (a) the owner set `R4_ENGINE=off`; (b) the scheduled-workflow and relay chain broke when a tick failed and nobody restarted it; (c) the Actions minutes or storage quota ran out (each tick commits a 40 MB LUT and a 12 MB wasm, growing the repo to 521 MB). The ratchet's `max_residue_functions` equals the current residue (40) at stop; that alone should not halt it.
11. **Reproducibility gaps.** `uor-foundry-v13-wasm` builds from a local path dependency (`/Users/casey.allard/lexlean-r4/crates/wasm`, `wasm-v13-foundry:Cargo.toml`), not a pinned commit. The holo source hash in its float audit (`6b84de03…`) matches HEAD's `holo_geometric_runtime.rs`, so the source is recoverable. Weights live on orphan `weights-*` branches and the HF repo `caseyallard/uor-r4-store`.

## 7. Links to other groups

- **uor-r4 (UOR-Foundation/uor-r4):**
  - Semantic authority for R4-01..R4-22: uor-r4@`4611538` `crates/uor-r4-discrete`, `uor-r4-core`, `uor-r4-tokenizer` (tokenizer SHA `d36d3e87`), `uor-r4-object-store/PROTOCOL.md`.
  - Integer stack authority: uor-r4@`4195ce2` `crates/uor-r4-integer/src/stack`; lut-stack/8 executes uor-r4's `k2-s1.uorlut` trunk.
  - V14 cites uor-r4@`8e5f5bf68b` issues #0321 (16-orthant signed Hopf), #0313 (zeta spectral projection), #0395 (E8/H4 icosian codebook), #4128–4134 (C1/S5 count memory) (`hopf_zeta_engine.rs:1-9`).
  - lexlean-r4 **feeds** uor-r4 the V13 wasm (`lexlean-r4@0b5b6d30`, D90/D91) and the MVM (`uor-r4-mvm` from `lexlean-r4@288e2677`).
  - The `/8→/7` anchor fix (MECH-21) is a candidate upstream fix.
  - Frozen uor-r4 mechanism board as of 19 Oct (MECH-16; for Stage 3 cross-check):

| board id | status | status reason (truncated) |
|---|---|---|
| address-cells | ACTIVE | A8 is the table of the live M1 attention line. At zero updates it lifted successor admission from 127 to 1,351 of 3,847 (docs/labs/address-cells-preflight-2026-10-19). The learned dose then hit a Q1 diagnostic stop (Relation 551,  |
| admission | ACTIVE | Admission is the measured binding constraint on every attention run: K=8 started at 5,680 admitted rows and eroded to 1,920; K16, Dose 1 and A8 all lost it under learning (docs/labs/attention-state-2026-10-18/README.md). The admis |
| discrete-learning | ACTIVE | This is the learning law of the only current model path, crates/uor-r4-discrete (docs/labs/discrete-geometric-learning-2026-10-13, docs/architecture.md). It trained a pilot and four K16 runs, and the pilot still shows no language  |
| flock-read | ACTIVE | The discrete Flock kernel passes 25 finite CUDA controls (docs/labs/discrete-driver-cost-2026-10-13/README.md) and runs inside every Relation and FrozenZero arm, since relation-off is bit-identical to Flock (docs/mechanisms/finite |
| lut-serving | ACTIVE | ACTIVE as the end-of-pipeline contract (M4 #2032): D37 makes the integer export the boundary, and native (44 symbol ranges) and WebAssembly (7/7) zero-mul audits are green (docs/integration/project-track.md M4). No lawful trained  |
| prime-zeta-codebook | ACTIVE | The qualified constructor and the pinned_table_v1 loader are on the current M1 path: PrimeZeta is the P8 baseline and the zero-mass fallback inside the A8 table. Trained attribution against the two nulls is NOT_RUN and held. Injec |
| rank-margin | ACTIVE | The integer hinge (objectives A and R) is the loss the current discrete writer trains (docs/labs/discrete-geometric-learning-2026-10-13, docs/labs/admission-rank-hinge-2026-10-15). The float rung-0 hinge is READY but was never tra |
| relation-read | ACTIVE | Built, controlled (9/9 finite CUDA controls) and trained twice: Dose 1 rows_v1 (Q1 admission collapse, 2,034 -> 225/205) and A8 (Relation stopped at Q1 by its half-init rule, 551 vs control 857). Neither run yielded a paired Relat |
| route-read | ACTIVE | ReadSpec::Route is the base read of every trained discrete artifact: rung-0 seed 1 (149 top-1 of 14,287) and the four K16 runs (docs/labs/k16-outcome-call-2026-10-19/README.md). But no read-off/read-on ablation exists and Route go |
| tokenizer | ACTIVE | ACTIVE: every current corpus, driver, panel and artifact is bound to tokenizer d36d3e87 (vocab 4,096), pinned in the M1 sheets (docs/harness/prep/m1-distill-d1-donor-corpus-DRAFT-2026-10-19.md). A Rust trainer for a 16,384-token v |
| hamilton-gate | READY | Built and tested substrate, never trained: exact forward and adjoint, CUDA kernels and trainer flag exist; 944 lib tests pass, host-executed kernel matches to 9.3e-7, a Vast RTX 5090 parity run passed 43/0 (docs/labs/cuda-parity-g |
| object-store | READY | Built and byte-tested: 20 integration controls at delivery (docs/labs/d19-object-store-2026-10-15/README.md), 60 tests after the 17-18 October peer and fleet work, and a pure-Python client conformance PASS (docs/labs/uorobj01-conf |
| recurrence-gates | READY | Built and tested substrate, never trained: clamp, rate/keep tables, secant credit and Hamilton output gate are implemented with host-checked errors of 5e-13 (rate), 4.6e-10 (keep) and 5.5e-8 (secant); the geometric arm has 0 squas |
| spiralcore-fbs | READY | The float projection is built and device-qualified at the finite-kernel level (four CUDA, three static-plan and two artifact tests on an RTX 5090, zero absolute error on exact fixtures) and ran inside 18 rung-0 controls; it has ne |
| carrier-credit | PARKED | Executed forms failed or broke a rule: three fixed 128-update arms went from 437/512 to 0/512 (docs/labs/unified-geometric-integration-2026-10-11), September pilots failed (docs/native_geometric_addressed_attention_causal_pilot_97 |
| e8-orbit-memory | PARKED | The tested form (float values, logistic-sigmoid gate, no served form) met its half-MLP bar at +0.033 BPB, but a learned product-key memory of equal capacity beat the fixed E8 addresses by 0.023 BPB, so the geometry was never credi |
| exact-memory | PARKED | Every trained form that was tested failed its bar or broke a rule: learned read triggers failed held-out phrasing (docs/integration/g1-always-on-read-result-2026-09-28.md); the product-key form uses softmax weights and scored 19/4 |
| geometric-stack | PARKED | PARKED: the form actually trained (softmax reads, sigmoid and SiLU gating, dense matmul) is banned by D23/D25/D30 and never met the M1 bars (memory 20/40 vs 34; served 1.20-1.24 vs 0.90 BPB, docs/labs/d11-serving-2026-10-10). Its  |
| hopf-observation | PARKED | The map and kept fibre are built and unit-tested but run only as integer-runtime telemetry; the retained-fibre comparison was never run for language (docs/labs/course-correction-2026-10-18/audits/mechanism-census.md). Tested predi |
| legal-construction | PARKED | Never judged on the panel. Every attempt stopped before a protected descending move, mostly on solver numerics (docs/labs/direct-legal-construction-2026-10-09, basis-residual-repair-2026-10-09). D21 archived the line and D22 secti |
| native-geometric | PARKED | PARKED: authored-panel passes never reached prose (eras 18-19: generated prose 0/5), M2 437/512 collapsed to 0/128 on fresh rows (docs/labs/m2-fresh-437-2026-10-10/README.md), its pooled-ranking objective uses softplus/exp (D23/D2 |
| pointer-key | PARKED | Every tested form is a softmax pointer in a dense float stack that missed its bar or cannot be served: a real prime-ranked key raised the dev hit rate 0.377 to 0.5452 yet memory stayed 19/21/23 vs 20/40 (docs/labs/ptr-addr-2026-10 |
| r4g1-graph | PARKED | PARKED: compiled gains stayed teacher-forced and never became coherent free-running text (docs/free_running_reachability_840.md, docs/trajectory_routing_946.md INERT); the compiler path needs a banned transformer teacher and its f |
| read-binding | PARKED | Met its mechanism target and moved the headline in the one form tested (3 seeds from step 0: wrong-value 47 -> 30/120, memory 57 -> 65/120, docs/labs/read-binding-powered-2026-10-11/README.md), but that read is a float softmax att |
| spin-weights | PARKED | Quaternion weights and 2-bit-mantissa icosian pairs met their bars (1.5148 BPB, level with dense; docs/labs/icosian-mantissa-2026-10-11), but only as a dense Hamilton-block contraction run through matmul, which D25/D30 ban; the co |
| ternary-xor | PARKED | As proposed (a dense ternary/XOR contraction replacing matmul) it was assessed and not adopted: it removes the multiplier, not the dense sum (D25; docs/mechanisms/ternary-xor-arithmetic.md). It was never trained in, and the post-h |
| vsa | PARKED | Fixed-code VSA trained into the legacy native prose learner improved held-out BPB by 0.014-0.023 on 2 seeds and 2 slices, but the run used the CPU learner (barred by D24), and root codes, the mode-2 variant, frozen-artifact swaps  |
- **Casey-allard/R4:** no shared code (survey 02, consistent with this read). Shared vocabulary only (UORLUT, Hopf, PointKey, SpiralCore). R4 vendors the MVM wasm built from this source line.
- **UOR-Foundation/lexlean, PrismPM, template, UORust, prism-devrel:** tool chain and template contract. The lift register idea and `routes.toml` come from UORust; R4-53 `UorustPrismDevrel`.
- **afflom/rule30, verdant-resonance, verdant-engine, stitch, me, vTensor:** the engine is modelled on rule30's autonomous research engine; the Peirce triadic cycle, Hebbian +2/−1 bandit and Rule-30 F₂ induction come from verdant-resonance (`docs/plans/2026-11-14-…` §2.5); Stitch 2-of-3 parity and signaling come from stitch; R4-70 vTensor 3D comes from vTensor.
- **Hologram-Technologies/Hologram:** lifted `dot_i8_group32` and `dot_i4_group32` scalar branches from `crates/wasm/src/holo_geometric_runtime.rs`, proved `Proofs.DotI4`, and differential-tested the SIMD128 kernels. Its `r4-engine` cdylib wraps `HfRepoHoloStreamCompiler` and `HoloV13Model` (survey 06).
- **History group:** owner hardware "ssh wick" RTX 4090 (`gpu/README.md` §1); RTX 5090 runs 3–10 Nov; HF repo `caseyallard/uor-r4-store`.

## 8. Glossary additions

| Term | Definition | First use |
|---|---|---|
| LexLean | Closed-lexicon `.lex.tex` language whose JSON AST compiles to Lean 4 and projects to Rust | `README.md:3` |
| semantic-module/2 | LexLean language-1.2 AST schema (declarations, theorems with `proof.kind`, `axioms`) | `src/R4/*.lex.tex` |
| control | A frozen LexLean theorem (usually a closed `rfl` instance) bound by SHA-256 before its definitions exist | `bb5be84e` (21 Oct) |
| RED / GREEN, `LLR3005`, `LLV7002` | missing-module failure before implementation / kernel rejection of a planted mutant | `docs/EVIDENCE.md` |
| `just vv` | template acceptance gate (fmt, template-check, model, lint, test, features, deny) | `Justfile:6` |
| planted defect | deliberately broken input that a gate must reject to count as evidence | `AGENTS.md` |
| R4-NN | registered capability ID (85 at HEAD) | `model/ids.toml` |
| 16-root orbit | orbit of `[2,2,0,0,0,0,0,0]` under the 64 signed-permutation actions; "not the complete E8 root system" | `docs/GEOMETRY.md` |
| binder forest | ternary causal tree over contexts 1..243 | `docs/BINDER.md` |
| admission / kept cells | shortlist of occupied codebook cells before a token is chosen | `docs/ADMISSION.md` |
| UORLUT01, lut-stack/7, /8 | integer LUT model container (writer table, SpiralCore/FBS layers, Hamming heads, /7 turn memory, /8 point key) | `GAP_ANALYSIS.md` |
| /7 turn memory | exact opening→reply transition tables (`memory.opening`, `memory.reply`) | `GAP_ANALYSIS.md` |
| /8 point key | 8-D Q12 rows voted by L1 plurality (`vote_k = 8`) to recover a paraphrased opening | `GAP_ANALYSIS.md` |
| PRLL | rational integer mass allocation summing to 1,000,000, used instead of softmax | `src/R4/ExactArithmetic.lex.tex` |
| GLLM | "geometric language model" lines v9–v11 (`UORGLLM9`) | `gllm_v9.rs` |
| Holo / UORR4V13 | Qwen3 GPTQ-int4 pure-integer container and runtime | `holo_geometric_runtime.rs:1` |
| RHT | randomised Hadamard transform (xorshift sign flips plus FWHT-32) | `holo_geometric_runtime.rs:46` |
| Starling Flock (runtime) | sparse attention position selection (sink ∪ window ∪ top-k / priority bins); distinct from the M1 Flock read | `r4_geometric_stack.rs` |
| 0-LSB speculative decode | draft-then-verify decoding claimed bit-identical to greedy | `63d7efcb` |
| D85 / Native Q31 | from-scratch Q31 SpiralCore/FBS byte model | `native_q31_lane.rs` |
| κ (kappa) | content address (BLAKE3/SHA) of a piece or claim | `holo_kappa_store.rs` |
| Stitch 2-of-3 | XOR parity sharding: any 2 of {A, B, A⊕B} recover | `stitch_fabric.rs` |
| engine tick | one run of the R4-28 CI loop: discover, audit, deduce, compile, mint, push | `README.md` |
| frontier claim | `frontier.toml` record with prompt, target_reply and `lean` theorem; "proved" = `rfl` | `frontier.toml` |
| Hebbian weights | strategy weights w ∈ [1,16] updated +2/−1 per tick | `model/engine.toml` |
| dual-surface ratchet / RatchetGen | per-tick LexLean module plus a debug_assert in one Rust function, lowering "residue" | `dual_surface_ratchet.rs` |
| lift register / residue | classification of Rust functions as lifted/effect/foreign/residue | `model/lift_register.json` |
| D90 | uor-r4 owner exemption allowing the Qwen3 V13 lane in the Studio only | `wasm-v13-foundry:README.md` |
| MVM-Wasm | RV64IMAC Linux userland microVM in wasm | `mvm.rs:1` |
| SPVS / SpiralCore vsock | 16-byte vsock framing for zero-NIC guest networking | `mvm.rs`, R4-37 |

## 9. Coverage table (stage0 `docs-index.tsv` slice: 1,358 entries)

| Folder (kind) | Items | Read fully | Skimmed | Scripted / sampled | Not read | Notes |
|---|---|---|---|---|---|---|
| top-level `*.md` | 9 | 3 (README, GAP_ANALYSIS, AGENTS) | 2 (OVERHAUL-VERIFICATION, TEST_READY) | 0 | 4 (CONFORMANCE, VERIFICATION, TEMPLATE-CONTRACT, TEMPLATE-VERIFICATION) | CONFORMANCE is generated from `model/ids.toml`, which was parsed; the TEMPLATE-* and VERIFICATION files are byte-locked template policy |
| `docs/*.md` | 31 | 1 (GEOMETRY) | 12 (OBJECTIVE, BINDER, ADMISSION, ROUTE, LEARNING, FLOCK, PREDICTION, EVIDENCE, UPSTREAM, BLAKE3 by grep, CONTINUATION lines 1–260 plus outline, ARCHITECTURE_OVERHAUL headings) | 0 | 18 (HASH, HASH-WIRE, HASH-NAT, OBJECT, WORDS, TOKENIZER, TOKENIZER-KERNEL, JSON, JSON-NUMBER, SNAPSHOT-JSON, SNAPSHOT_PARAMETERS, CODEBOOK-WORDS, CONFIGURATION, ENGINE, GEOMETRY-VERIFICATION, ATTESTATION, LANGUAGE-MIGRATION, VERIFICATION) | Unread docs cover infrastructure slices whose control counts were scripted; time budget |
| `docs/specs` | 26 | 0 | 3 (lexlean-r4-design first 80 lines, evidence-design, codebook-design by grep) | 0 | 23 | Specs of slices; the slices themselves were scripted |
| `docs/plans` | 5 | 0 | 2 (2026-11-10 head; 2026-11-14 headings) | 0 | 3 (2026-10-21 plan 84 KB, 2026-10-26 memory observation, 2026-11-13) | — |
| `docs/superpowers` | 5 | 0 | 1 (2026-11-20 roadmap head) | 0 | 4 | Wave plans; content duplicated in commit history |
| `docs/audit` | 2 | 0 | 1 (2026-11-14 architecture audit, first 120 lines) | 0 | 1 (v12 verification) | v12 numbers taken from the receipt JSON instead |
| `docs/reports` | 1 | 0 | 1 (headings) | 0 | 0 | 500B report |
| `docs/continuation` txt | 326 | 0 | 0 | 326 classified by `inventory.json` (311 json receipts/proposals, 6 mjs, 3 md, 2 txt, 1 lean, 1 toml; purposes: 307 raw text/receipt, 11 plan, 6 inert source) | 326 contents | Hash-named, gzip/inert historical archives of the Oct proof campaign; READMEs say "inert historical provenance" |
| `docs/continuation` md | 38 | 4 (product-, earlier-, large-history READMEs; 2026-10-26 draft-disposition) | 0 | 0 | 34 | Per-run RESULTS pages; their headline numbers are summarised in CONTINUATION, which was read |
| `docs/continuation` lex.tex | 19 | 0 | 0 | 19 parsed (462 theorems) | 0 | — |
| `docs/continuation` json | 2 | 0 | 0 | 0 | 2 | — |
| `src/R4` lex.tex | 183 | 2 (Configuration head, RatchetGen87) | 8 (definition lists) | 183 parsed | 0 | — |
| `tests/lexlean` lex.tex | 332 | 1 (RatchetGen87Controls) | 2 (Admission sample, FrontierTheorems F378) | 332 parsed | 0 | — |
| `tests/fixtures` lex.tex | 251 | 0 | 0 | 251 parsed (826 theorems; quantified listed) | 0 | — |
| `tests/fixtures` md | 124 | 0 | 0 | 0 | 124 | Per-fixture RESULTS/README of the Object/BLAKE3 campaign. Fixture types (53 dirs): object 25, blake3 10, object257 7, hash 3, snapshot 2, language 2, tokenizer/prediction/evidence/codebook 1 each. Files: 1,918 json, 583 tex, 125 md, 82 toml, 70 mjs, 65 gz, 63 lock, 58 lean, 35 py (`derive-expected.py` per BLAKE3 round), 8 rs |
| `tests/e2e`, `relay`, `gpu`, `features` README | 4 | 0 | 1 (gpu README §1–3) | 0 | 3 | e2e harness names listed (42 files) |

Non-doc items covered beyond the index: 8 GPU receipts (all fields dumped), `gpu/served-s1.header.json`, `gpu/weights/manifest.json`, `model/ids.toml`, `model/ratchet.toml`, `frontier.toml` (claim counts, tail), `.github/workflows/engine.yml`, key Rust modules (headers and targeted ranges), branches `wasm-v13-foundry` and `weights-*` (ls-tree). **Not covered:** `CONFORMANCE.md` body; most `xtask/src/*.rs` (only engine.rs and dual_surface_ratchet.rs ranges read); `crates/wasm/src/assistant.rs`, `api.rs`, `wasm_ast_eval.rs`, `otel.rs` bodies; `public/app.js` beyond defaults; the GitHub Actions run history (API refused).

## 10. Open questions for Casey

1. **Engine stop on 2 Dec.** Did you set `R4_ENGINE=off`, or did the cron/relay chain die? Should the engine stay off? It currently writes canned replies into the native LUT and inflates "proved" counts (MECH-31/32).
2. **Proof wording.** Should "proved" and "verified" be relabelled "instance-checked" in README, frontier and CONFORMANCE? Should the `lexlean verify` call removed in `5022f737` (3 Nov) be restored in `just vv`, even if only nightly?
3. **BLAKE3 and Object.** Is 35/35 BLAKE3 and 403/403 Object really verified, and is there an attestation? The docs still say 18/35 and 331/403, and the 1 Nov claim postdates the harness change.
4. **Merge scope (M7).** When lexlean-r4 is merged into uor-r4, which parts carry over? Candidates: (a) the R4-01..R4-12 M1 spec and controls; (b) the holo int4/int8 SIMD kernels and RHT; (c) the MVM; (d) the Studio. Which model lines should be retired outright (UR4GLM, GLLM v9–v11, V12, V14, V15)?
5. **Model naming.** V14 is named `qwen3-0.6b-holo-v14` and V15 is "Qwen3-distilled", but both are built from 8 hard-coded paragraphs. Should they be renamed or removed from the Studio?
6. **D90 boundary.** Should V13 (Qwen3 with integer softmax) get a public name distinct from "UOR-R4", with D90 stated wherever it ships (lexlean-r4 page default, uor-r4 Studio, Hologram trial)?
7. **Native evaluation.** Was any held-out BPB or perplexity ever measured for lut-stack/8, GLLM or Native Q31 outside the repo (wick logs, Drive)? GLLM v10's 98 % is on templated data.
8. **V13 parity.** Which V13 0.6B parity figure is correct: 100 % top-1 and KL 0.0278 (receipt JSON) or 91.67 % and KL 0.0254 (`OVERHAUL-VERIFICATION.md`)? Was a larger prompt set ever run?
9. **Upstream fix.** Was the `/8→/7` canonical-anchor fix upstreamed to uor-r4 `uor-r4-serve/src/lut.rs`?
10. **Fork vs upstream.** Should this repo track upstream `UOR-Foundation/lexlean` v0.4.x, which ships generic kernel proofs and the `leanchecker` replay, instead of its pinned language-1.2 fork?

