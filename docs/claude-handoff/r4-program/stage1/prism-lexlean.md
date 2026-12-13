# Stage 1 — prism-lexlean: UOR-Foundation/lexlean, UOR-Foundation/prismpm, UOR-Foundation/foundry

## 1. Scope and method

- Repos and commits: UOR-Foundation/lexlean @8d3ab0a (2026-11-26; tags v0.1.0 2026-08-18 … v0.4.6 2026-12-05); UOR-Foundation/prismpm @df42915 (2026-12-11); UOR-Foundation/foundry @a2fb25d (2026-12-07). Historical source: lexlean@599ec9552 `lean/uor-atlas/` (the handwritten Atlas Lean before migration), extracted read-only to `/home/user/scripts/prism-lexlean/atlas-src/` for reading.
- Method: read READMEs, release status, ADR/proposal summaries and measurement tables; read the handwritten Atlas module headers and the statements of the headline theorems; parsed every Atlas `\coredata` declaration (`atlas_decls.py`); classified every theorem in generated/handwritten Lean with comments stripped (`leancount.py`: closed instance check = no binders and proof `decide`/`rfl`/`of_decide_eq_true`; finite-quantified = binders but proved by `decide`; general = everything else; axioms and `sorry` counted separately); counted `.lex.tex` proof forms by grep; counted native core-module declarations and axiom policies by regex. No project code was run. Generated expected outputs were characterised by listing and size, never read line by line.
- Scripts: `/home/user/scripts/prism-lexlean/{atlas_decls.py, leancount.py}`.

## 2. Narrative summary

These three repos are the UOR Foundation's **verification and application stack**, built mostly from August to December 2026 by humuhumu33, Alex Flom and Claude agents (Claude authored ~1,245 of LexLean's commits). They do not contain the R4 model. They supply the tools R4 uses for proof, packaging and the studio.

**LexLean** (Aug 15 →) is a closed-lexicon LaTeX → Lean 4 compiler. One typed IR yields a readable document and prose-free Lean. `verify` elaborates the Lean under pinned Lean 4.32.2, replays it with `leanchecker`, audits axioms exactly against declared policies, and writes a content-addressed attestation. Authors cannot write axioms, `sorry` or `native_decide`. Language 1.2 added production: named roots are extracted through Lean's compiler front end, lowered to a realization calculus, and printed as Rust. Each root carries a kernel-checked translation-validation certificate (A, B, E), with the printer and rustc outside the chain. The compiler is partly bootstrapped in itself, at a median 25× slowdown. Models, reasoning machines and LM text components (tokenizer, context window, seeded generator) are formal scaffolds over toy integer models. November proposals set out "a verified inference engine written as a LexLean application" and conclude that it must be integer-only: floats are kernel-opaque, and a software float model costs 30–47 ms per operation to verify. Fast SIMD code would be bound to a proved reference through contracts.

The **UOR Atlas** example is the largest proof object (86 modules, 5,519 declarations). It formalises the **E8 root system**: 240 roots, 120 classes, a strongly regular class graph, 3,150 D4 blocks, 1,575 frames and 75,600 48-class AtlasInstances, the W(E8)/±1 action of order 348,364,800 with stabiliser 4,608, a groupoid structure, p-adic localisation and integer spectra. The familiar "96 classes / 12,288 belt" are arithmetic definitions from O = 8, not E8 theorems. The Atlas has **no Hopf or spherical-harmonic content**. Formalisation exposed several false statements in the source document (T48, T57, F8–F11, and the "unique real solution" of S43).

**PrismPM** (Aug 29 →) turns a `.lex.tex` model into Cargo crates, Core-Wasm guests, a portable View and a `.holo` archive, checked against pinned standards oracles and an independent Hologram executor. Its native SDK 0.4.0 is still not production-accepted. Release engineering was a sink: 15 release runs failed over about 190 hours, and the full gate overran GitHub's 6-hour limit. The shippable surface is **prism-code**, which runs the LexLean front end and Lean's kernel as WebAssembly in-process. PrismPM proposal #632 measured the generated int8 dot product at about 0.6 GMAC/s, against about 15 for hand SIMD128. Overflow checks block vectorisation, so the proposal recommends contracted "compiler kernels", which is the same pattern R4/Hologram use.

**Foundry** (Sep 10 →) is the browser AI app builder that uor-r4's studio vendors (at ea917b8). It is a dyad renderer governed by a proved LexLean kernel: FK invariants, a Prism R4 route/weights policy (FA-87), and FA-96/97 MCP tool grants with a local signed WebSocket bridge, merged after the vendor point. Foundry also ran Lean's own C++ kernel in a tab (418 KB gzip, 42–136 ms per project). Most of what Foundry and Prism "prove" are exhaustive checks over small encoded rule tables (Foundry: 312 of 436 theorems are reflexivity vectors).

For R4, the slice gives three things: (1) the proof and attestation machinery and the in-browser kernel, which could verify R4 claims client-side; (2) an independent case that serving must be integer-only, with SIMD kernels bound to lifted scalar references; (3) the studio, its route policy and an external-agent bridge. It gives no evidence about Hopf/SH structure or model quality.


## 3. Mechanism entries

### Part A — UOR-Foundation/lexlean (HEAD 8d3ab0a, 2026-11-26)

### MECH-prism-lexlean-01: LexLean closed-lexicon `.lex.tex` → Lean 4 compiler (the language and its 16-stage `verify`)
- Aliases / version names: LexLean, `LEXLEAN-SPEC-1`; languages 1.0 (prose-proof documents), 1.1 (portable semantic modules), 1.2 (`lexlean/semantic-module/2`, authoring notation, production); releases v0.1.0 (2026-08-18) → v0.4.0 (10-26) → v0.4.6 (12-05); `wasm-snapshot-9ba600d` (11-17).
- What it is: a compiler from a controlled LaTeX dialect (every word/symbol/control declared by a versioned lexicon package, fixed grammar) into one typed IR from which (a) canonical LaTeX and (b) prose-free Lean 4 are generated. `lexlean verify` elaborates the generated Lean under pinned `leanprover/lean4:v4.32.2`, replays every module with `leanchecker`, parses `#print axioms` exactly, compares against each declaration's declared axiom policy (`\noaxioms`, `exact{…}`, `allow{…}`), and writes a content-addressed (BLAKE3 κ) attestation. Generated Lean may not contain `sorry`, `admit`, `axiom`, `native_decide`, `implemented_by`, `extern`, `opaque`, `unsafe`, macros (token audit, `bootstrap/src/TokenAudit.lex.tex`). Authors cannot write axioms (SPEC §4.2).
- Problem it targets: drift between a written claim and the code/proof that is supposed to back it; "evidence, not belief" (README).
- Where: lexlean@8d3ab0a `README.md`, `SPEC.md` (1.03 MB; §16 proof language, §17 IR, §17.13–17.19 production), `model/ids.toml` (519 registered conformance IDs, all level `build`), `crates/lexlean`, `crates/conformance`, `xtask`.
- Evidence: README states all 519 IDs have named tests checked by `just vv` (DOC-CLAIM; gate not run here). Literal example `examples/nat-add-zero` → `theorem add_zero (llv0 : Nat) : Eq (Nat.add llv0 0) llv0 := by rfl` (VERIFIED-CODE, expected output committed). 1,245 of ~2,300 commits authored "Claude", 599 humuhumu33, 420 Alex/Alexander (git log, VERIFIED-LOG).
- Baseline / control: differential oracle `lean4-prod` (MECH-07); none for "readability".
- Status: live (v0.4.x line; 1.0.0 = full SPEC not reached, `release-check` refuses).
- Dates: first commit 2026-08-15; v0.1.0 2026-08-18; last main commit 2026-11-26; v0.4.6 tag 2026-12-05.
- Why kept: the attestation/axiom-audit discipline is the trust anchor for every Prism app (PrismPM consumes it, MECH-14).
- Depends on / feeds: feeds PrismPM (MECH-14..), Foundry in-tab prover (MECH-27), mnist, rule30, Hologram, lexlean-r4 (Casey's fork, not this repo).
- What went wrong: the "canonical LaTeX" of native core modules (Atlas, proof libraries) is a dump of kernel terms with node references (`(@And (@LexLeanCore.node49723) …)`, `expected/build/modules/LexLeanExample/Scales.tex:1290`), i.e. the "readable document" promise holds for language-1.0/1.2 prose modules but not for migrated libraries (VERIFIED-CODE).
- Open questions: none beyond §10.

### MECH-prism-lexlean-02: Exact axiom-policy audit and the "honesty level" register
- Aliases: `#print axioms` exact parse, `model/ledger.toml` levels (`build`, `some-true`), VR-01..VR-25.
- What it is: each declaration carries a policy; the verifier's observed axiom set must equal (`exact`) or be contained in (`allow`) it. External-tool facts are recorded as `some-true` (reproduced from cited authorities, not established). `check`/`build` never claim verification (VR-18).
- Problem it targets: silent dependence on `Classical.choice`/`native_decide`, and overclaiming.
- Where: SPEC §5.3, §18.9; `model/ledger.toml`; `bootstrap/src/AxiomOutput.lex.tex` (the parser itself is a certified LexLean component, BS-01).
- Evidence (VERIFIED-CODE, counted by script `/home/user/scripts/prism-lexlean/atlas_decls.py` and regex over core notation): no author `axiom` in any LexLean source; observed policies are subsets of {Classical.choice, Quot.sound, propext}. E.g. `language/preservation-1.2`: 3,577 declarations `exact{[]}`, 1,786 `{propext}`, 224 `{Quot.sound, propext}`, 4,563 the full classical three.
- Status: live. Why kept: it is the product.
- What went wrong: the Atlas migration CI job "failed" only because a shell assertion counted physical lines (5,521) instead of declaration records (5,519) in the axiom output (`examples/uor-atlas/MIGRATION.md`) — a gate bug, not a proof bug (DOC-CLAIM).

### MECH-prism-lexlean-03: Production pipeline — named-root extraction, realization calculus, canonical Rust backend
- Aliases: production eligibility (PD-*), named-root extraction (NE-*), target calculus (TC-*), Rust backend (RB-*), production export façade `lexlean::api::production` (PX-*), targets `rust-core` / `rust-std`.
- What it is: a language-1.2 module declares production roots; eligibility analysis computes each root's closure, effects and dispositions; Lean's compiler front end extracts the roots (LCNF) into a canonical compiler input; roots are lowered into a closed first-order "realization calculus" with a kernel-checked denotation; a closed checked Rust AST is printed into deterministic packages with provenance. Floats are not in the language (decoded to dyadic rationals only for derivations).
- Problem it targets: turning a proved model into executable code without hand transcription.
- Where: SPEC §17.13–17.16; `compiler/` project (the calculus written in LexLean), `compiler/rust/`, `tests/production-export/helpdesk/`.
- Evidence: VERIFIED-CODE that the pipeline produces committed packages (e.g. `bootstrap/expected/build/production/`, 32 files; `bootstrap/expected/verify/production/compiler-input.json` 29.7 MB). Correctness of the printer and `rustc` is explicitly outside the proved chain (SPEC §17.17, "the printer, export wrappers, and `rustc` are outside it and are measured by the rustc differential").
- Status: live (build level).
- Depends on / feeds: MECH-04, MECH-05; PrismPM generators (MECH-15); mnist certified Rust.

### MECH-prism-lexlean-04: Semantic preservation by translation validation (certificates A, B, E)
- What it is: per production root, a kernel-checked theorem (certificate A) `theorem root (x₁…xₙ) : RunConv P 0 [enc x₁,…] (Rel (fits x₁…xₙ) (enc (r x₁…xₙ)))` relating the lowered calculus program `P` to the source denotation, with an exact overflow predicate `fits` (2⁶⁴ / Int64 range checks generated by fixed rules); certificate B relates each Rust rendering to its calculus program on a *declared* Rust machine; certificate E composes them end to end on that machine. It is translation validation (one theorem per root), not a proof that the lowering is correct for all sources. Certificates are kernel-term data built by the production compiler (no Lean text templates).
- Problem it targets: tie generated code to the proof of the source, root by root.
- Where: SPEC §17.17 (lexlean@8d3ab0a `SPEC.md:5364`); `bootstrap/expected/verify/preserve/LexLeanPreserve/C<semantic-id>/R0…R64` (65 root certificates for the bootstrap project; largest 5.4 MB, `R33.lex.tex`).
- Evidence: VERIFIED-CODE (committed certificates); verification run itself not reproduced here.
- Baseline: rustc differential and the `lean4-prod` oracle (MECH-07).
- Status: live. What went wrong: trusted base still includes printer + rustc; float, arrays, text components are "formal-only" (no production path) as of v0.4 (proposals `verified-arrays.md` D3).
- Relevance to R4: this is the exact template for proving an integer serving kernel and then emitting Rust; it is what lexlean-r4 and Hologram's `r4-kernels` lift claim to use.

### MECH-prism-lexlean-05: Bootstrap — the compiler's own components as certified LexLean ("stage-0 oracle")
- What it is: compiler components (axiom-output parser, primitive scanner, preservation lexer + token audit, calculus checker, Rust crate validator/printer, runtime validator, GNAF validation, structural grammar, authoring-notation lexer, lock/manifest text, κ hash recipes…) re-written as language-1.2 source, compiled by LexLean's own production pipeline to certified Rust packages and differentially tested against the Rust they replace (BS-01..BS-39).
- Problem it targets: self-hosting / reducing the trusted Rust in the compiler.
- Where: `bootstrap/` (34 source docs; `PERFORMANCE.md`), `bootstrap/expected` (236 files, 155.7 MB in docs-index; `expected/verify` 237 MB on disk: `extract/process.json` 39.9 MB, `production/compiler-input.json` 29.7 MB, 327 preservation files).
- Evidence (DOC-CLAIM with committed tables, `bootstrap/PERFORMANCE.md`): certified/Rust time ratio median ≈ 25; examples: `is_closed_lean_name` 0.6×, `sha256` 15×, `check_program` 79×, `parse_audit_output` 714× (growth exponent 1.77), `join_with` 6,152× (growth 1.93), `check_arguments` 1,223×. The lexer was 180,745× slower (680 s vs 3.8 ms on 343 KB) before issue 373 fixed strict-`let` scans (now 29 ms). Budget proposal: certified compiler may be ≤158× slower overall; projection +1.6 h on a 10.2 h gate.
- Status: live, partial (fixed point "practical on the measured components").
- What went wrong: strict `let` evaluation in generated code silently turned linear algorithms quadratic (stated cause, PERFORMANCE.md); sorted-list insertion instead of maps; repeated append. Inferred lesson for R4: LexLean-generated code is an oracle, not a hot path.

### MECH-prism-lexlean-06: GNAF requests and certification (optimality over a declared universe)
- What it is: requests over the calculus fix a complete-system universe (a grammar of systems, never "all programs"), a machine contract accounting every action, and scalar/Pareto orders without weighting; certificates prove a global optimum, an argmin or a complete Pareto frontier from a premise per system; the checker's soundness is proved in `compiler/proofs` (LexLeanCertification.*: 118 named theorems, 4,057 auxiliary/internal theorem records, 184 abbrevs, policies mostly exact classical three, 742 axiom-free).
- Where: SPEC §17.15, §17.18; `compiler/gnaf/`, `compiler/certificates/` (≈70 small JSON cases incl. negative ones such as `lb-premise-weakened.json`), `compiler/proofs/src/*.lex.tex` (13 modules, 6.4 MB).
- Status: live (build). Relevance: the formal shape of "this kernel is optimal among this declared family" claims (e.g. kernel selection in serving).
- Open question: UOR-GNAF §20 is cited as an external authority; not located in this slice.

### MECH-prism-lexlean-07: Differential validation oracle `lean4-prod`
- What it is: an independent generator pinned by commit/hash; corpus of every production root plus one probe per runtime construct; compares acceptance/contract/behaviour/resources, never bytes; planted discrepancies must be detected; an unavailable oracle fails the Linux gate and prints `NOT VALIDATED` elsewhere. Isolated from every identity.
- Where: SPEC §17.19; `oracle/`. Evidence: DOC-CLAIM. Status: live. PrismPM also uses `lean4-prod` named-root export (MECH-15).

### MECH-prism-lexlean-08: Language-1.2 "models" — content-addressed artifacts, contracts, realizations (incl. an integer neural net)
- What it is: declarations `artifact{kappa: blake3:…, schema: int_tensor{element:int8, shape:[12,7]}}`, `contract{postcondition, validators:[sound, complete]}`, `realization{descriptor: neural{architecture: integer_feedforward, layers:[dense, relu, requantize{min 0,max 127,shift 2}, dense], decoder: argmax}}`. Claims are discharged by statement-exact theorems restated against fixed model semantics; runtime refusals are decided in the kernel.
- Problem it targets: making a model's weights and behaviour part of the proved object.
- Where: `examples/models/src/Recognizer.lex.tex` (digit recognizer 7→12→10, int8 weights 84 B + 120 B, int32 biases); `artifacts/*.bin`; `MD-01..MD-13`.
- Evidence (VERIFIED-CODE): `digit_net_exact : DigitNet glyph = Glyphs.digitOf glyph` is proved by `cases` over the finite `Glyph` type with `decide` on each constructor — an exhaustive closed-instance check over a 10-element domain, not a generalisation result. README: "no accuracy or generalization claim about a model is made."
- Status: live (example). Feeds: `std-models`, `helpdesk` example, UOR-Foundation/mnist (10,000/10,000 match vs onnxruntime, 132× slower — survey note 06, not verified here).
- Answer to brief ("any neural/LM models formalised?"): only toy integer MLPs over finite domains plus the LM text-component scaffold (MECH-09). No transformer or language model is formalised in upstream lexlean.

### MECH-prism-lexlean-09: Language-1.2 text components (tokenizer, context window, text generator, classifier)
- What it is: closed declarations: `tokenizer` (`byte_level`/`longest_match`, ids 0..255 bytes + vocabulary from 256, uint32 tokens) with generated kernel-checked laws `roundtrip` (`decode (encode b) = some b`), `text_roundtrip`, `in_range`; `context_window` (capacity ≥1, `refuse`/`keep_last`) with `bounded`, `push_bounded`, `exact`, `suffix`; `text_generator` (greedy first-max, or `sample` via closed `xorshift32` + `proportional`, seed explicit in/out) with `bounded` (≤ `max_tokens`) and `context_bounded`; `text_classifier` over token-count features. LM-09 "no prompt is code": no primitive maps string/bytes to a function/term/source.
- Where: `model/ids.toml:3065-3125` (LM-01..09, LM-13); `crates/conformance/src/cases/language_models.rs`; laws in `language/text-1.2` (59 named theorems, 71 definitions; mostly axiom-free or `{propext}`/`{Quot.sound, propext}`).
- Evidence: VERIFIED-CODE (register + conformance cases mutate the `models` example). Formal-only: no production (Rust) path.
- Relevance to R4: the scaffold a LexLean port of an LM (lexlean-r4) would sit in; proves structural safety (bounded context, deterministic seeded sampling), says nothing about model quality.

### MECH-prism-lexlean-10: Language-1.2 reasoning machines
- What it is: logics, guarded rules, verifiers, forward / search / generate-and-verify reasoners elaborated to ordinary declarations with fixed-template theorems over an axiom-free runtime, six-counter resource ledgers; generate-and-verify checks a model's proposals.
- Where: `examples/reasoning` (39 docs), `std-reasoning` (34 general theorems), RS-01..RS-14. Status: live (examples). Relevance: the "proposal + verifier" pattern R4's agent/router could use; no link found in this slice.

### MECH-prism-lexlean-11: Native closed core modules and lossless migration of a Lean library (the Atlas migration)
- What it is: a "core module" carries declarations and proofs as kernel-term data (typed expression DAG with shared nodes: `\coredata{…}` JSON in language 1.0, or the readable core notation in 1.2) rebuilt with `addDecl`; the one-time migration exported an independently authored Lean library and compared byte for byte; VR-19 forbids a second implementation thereafter.
- Where: `examples/uor-atlas/MIGRATION.md`; SPEC §17.10; preservation/runtime/text/certification libraries migrated the same way (RT-01..04, LM-13).
- Evidence (DOC-CLAIM, cited CI artifacts): migration closed at `f972285`; 5,577 source declaration records (5,519 environment declarations + 58 private implementation records); exhaustive VR-19 comparison passed in 1,019.88 s; GitHub run 32799526580 verified under lean4 v4.32.1, attestation `17b30094…`, 267 normalized verification records. Handwritten source recoverable at lexlean@599ec9552 `lean/uor-atlas/` (67 Lean files, 27,069 lines; extracted read-only to scratch for this audit).
- Status: live. What went wrong: after migration the sources are no longer human-editable or human-readable (all prose comments of the handwritten Lean — which carry the actual mathematical explanation — were dropped; inferred from comparing 599ec9552 with HEAD).

### MECH-prism-lexlean-12: The UOR Atlas formalisation (`examples/uor-atlas`, UOR-ATLAS-FORMAL-001)
- Aliases: "UOR Atlas", AtlasInstance, `Atl`, the "belt" 12288, labels D1–D67, T1–T85, S1–S43, F1–F22, V65–V77, M1–M4, P1–P2, A1.
- What it is (from the handwritten Lean at 599ec9552, VERIFIED-CODE): a kernel-checked formalisation of a document `UOR-ATLAS-FORMAL-001` built on the **E8 root system**, all in 2×-scaled integer coordinates (no `Rat` except where the document asks):
  - Parameters (§1): `D1 n := n>0 ∧ n%8=0`, `D2 := min D1` (`T1: D2 = 8`), `D3 := log₂ O = 3`, stride `D4 = T·O = 24`, scope `D5 = 2^(O−2T) = 4`, classes `D6 = scope·stride = 96`, context `D7 = 2^(O−1) = 128`, **belt `D8 = classes·context = 12288`** (`T3: (24,4,96,128,12288)`), and `T4: 12288 = 96·128 = 48·256` ("an AtlasInstance of 48 classes carries twice the context"). 12288 is therefore a *defined arithmetic product* of the parameters, not a derived invariant of E8.
  - Roots (§2): `D9` = D8 lattice, `D10 = L = D ∪ (D + ½·1)` (the E8 lattice), `D11 = R = {x ∈ L : ⟨x,x⟩ = 2}`; `T5: |R| = 240`; `D12 K = R/±1`, `T6: |K| = 120`; class graph `D13` (|⟨u,v⟩| = 1) strongly regular, `A² = 24J + 4A + 32I`, row sum 56 (i.e. srg(120,56,28,24)).
  - Blocks/frames/instances (§3–6): block `D16` = 12 classes of ℚ-rank 4 (the D4 sub-root-systems); `Frm` = disjoint, mutually non-adjacent block pairs; `Atl` = unions of two disjoint frames that are "tight" (`deg_W(v)=20`), i.e. 48-class sets. Census `T22–T24`: |Blk| = 3150, |Frm| = 1575, |Atl| = 75600, completeness proved by Gram-matrix certificates (`Census*`, `CensusCert*`, `ClosurePair*`), originally out of reach (10⁹ kernel reductions, `Blocks.lean` header) and later closed by orthogonal-quadruple/Parseval enumeration.
  - Group (§5,10,11): `D20` reflections, `D21 Aut = ⟨s_a⟩`, `T28: |Aut| = 348364800` (= |W(E8)|/2), stabiliser `T29: |Aut(W)| = 4608`, Schreier chain; `GroupSeries` gauge quotient, dihedral complement, derived/lower-central series.
  - Category (§7,9): instances form a connected groupoid whose hom-sets are right `Aut(W)`-torsors of size 4608; thin quotient where every object is a zero object; skeleton = one-object category "the Atlas" (`T46`, `T63`).
  - Places (§13) and Functor (§18): localisations `Z_(p)` as genuine subrings, `V69` self-duality of L at every place (unimodular Gram, `T58x det = 1`), restricted product `Addr(L)` (`D38`), localisation as a functor with a signature table that makes the retracted ill-typed naturality `F8–F11` unwritable.
  - Scales (§17): five integer spectra (`D56`, `S32`) of tower operators, `spec(A_X) = 4(spec(M_X) − 1)` (`S37` eigen-shift), top-eigenvalue bound 48/8 = 6 (`S38`), trace system `tr(S_X^k) = 48, 108, 360` with integer-unique solution (3,2,1) (`S43`, see "what went wrong").
- Problem it targets: a machine-checked foundation for the UOR "Atlas" (the 96/48-class, 12288-cell structure used across UOR repos, e.g. uor-matmul's float decoding "into the UOR Atlas", survey 03) and a stress test for LexLean at scale (86 modules, 21.5 MB of source, 5,519 declarations).
- Where: lexlean@8d3ab0a `examples/uor-atlas/src/*.lex.tex` (86 modules), `language/uor/atlas-registers.toml`, `language/uor/atlas/entries/*.toml` (296 label-word entries that only name the declaration, e.g. "Atlas scale forty three label" — no prose); handwritten predecessor lexlean@599ec9552 `lean/uor-atlas/UorAtlas/*.lean`.
- Evidence: counts by script — native source: 3,683 theorem records (of which 3,679 non-internal names; largest modules Scales 413, Group 286, Closure 276, Prelude 258, Census 225, Places 220), 1,087 definitions, 630 abbrevs, 56 inductives; every policy is `allow [Classical.choice, Quot.sound, propext]`; no axioms (VERIFIED-CODE). Handwritten Lean classification (comments stripped, `leancount.py`): 1,403 quantified general theorems, 142 quantified-over-finite-type theorems discharged by `decide`, 215 closed instance checks (`decide`/`rfl`), 140 closed statements with other proofs, 0 `sorry`, 0 `axiom` (VERIFIED-CODE).
- Baseline: none (pure mathematics; standard E8 facts — 240 roots, |W(E8)| = 696,729,600, 3150 D4-subsystems — are reproduced, which is a sanity check).
- Status: live as a LexLean example; no consumer in this slice.
- Dates: example added ≤2026-08-19; migration to native core 2026-08-21 (`3824103e9`); census closure at v0.1.1 (`599ec9552`, 2026-08-21).
- Hopf / spherical harmonics: **none**. `grep -i hopf|sphere|harmonic|quaternion|600-cell` over all 67 handwritten Atlas files returns no hits (VERIFIED-CODE). The Atlas is E8 / Weyl-group / lattice-arithmetic; it has no S³→S² content.
- What went wrong (stated in sources): the register retracts `T48` ("false: an initial object has one endomorphism; 4608 is isotropy in Atl"), `T57` ("false: L_n is closed iff 2|n, integral iff 4|n, even iff 8|n"), `F8–F11` (ill-typed: `Id` and `Loc_v` have different codomains), supersedes `T10`; `S43` as written ("unique **real** solution (3,2,1)") is false — the equations are also satisfied by ≈(3.19096, 0.73238, 1.61259) — so only the integer-uniqueness version is proved (`Scales.lean:4876`). `component_dims` (eigenvalue multiplicities of a generic commutant element) is explicitly not formalised (`Functor.lean` header). Inferred: the source document UOR-ATLAS-FORMAL-001 contained several false or ill-typed statements that only formalisation exposed; the parameter section is numerological (T1 is "the least positive multiple of 8 is 8").
- Open questions: where is UOR-ATLAS-FORMAL-001 itself? Is the R4 "96 classes / 12288" usage (if any) meant to rest on these theorems, given 12288 is definitional?

### MECH-prism-lexlean-13: Proposals toward "a verified inference engine written as a LexLean application" (gaps A, B, C) and kernel-term emission
- What it is: four owner-decision proposals (docs/proposals, 2026-11-12…19):
  - Gap A `verified-arrays.md` (SM-39, implemented): `array{element: intN}` lowered to Lean `Array`, laws `array_index`/`array_length` reduce loops to list induction; acceptance: int8 dot product by index = list recursion for all arrays, axioms exactly `{Quot.sound, propext}`. Formal-only (no Rust).
  - Gap B `external-contracts.md` (proposal): `external` declaration = opaque constant + one generated `<name>.contract` axiom + mandatory witness; prototype: caller of external int8 `dotFast` proved, `#print axioms` = `[propext, Engine.Main.dotFast.contract]`.
  - Gap C `floating-point.md` (proposal): no float type (Lean `Float` is kernel-opaque; `native_decide` banned); a 98-line IEEE binary32 software model on integers; kernel cost ≈ 8–12 ms per float op vs ≈ 0.3 ms per integer multiply-add, compiled ≈ 70× slower than native `Float32`; per float op in a dot product 31–47 ms of verification. Recommendation: **"Build the inference engine on integers only, as the proved reference"**; no error-bound proofs (D10); native SIMD with lane order is "a different function" and must be bound at routine level.
  - `kernel-term-emission.md` (proposal 11-19): emit proofs as kernel terms so a tab needs Lean's 421 KB-gzipped kernel instead of the 66 MB elaborator + 98 MB Init; spike: unchanged 20,000-theorem module 13 ms, an edit 168 ms; FoldLaws.Kernels 1.69 s kernel vs 12.53 s elaboration in wasm; a new weaker status "kernel-judged", never "verified" (D3); Atlas cannot be self-proved in a tab (D9).
  - `verification-memo.md`: content-addressed reuse of verifier results; **rejected 2026-11-13** ("§9.4 stands unchanged"); estimated saving 158 runner-min Atlas + 330 min examples per PR.
- Problem it targets: exactly the R4 problem — certifying an integer inference engine and binding fast hand-written kernels to a proved reference.
- Where: lexlean@8d3ab0a `docs/proposals/*.md`.
- Evidence: measurements are DOC-CLAIM ("evidence from a spike, at no honesty level").
- Status: A live; B, C, emission proposed; memo rejected.
- Relevance to R4: this is the upstream design that justifies R4's integer-only serving and its "SIMD kernel vs lifted scalar reference" differential (Hologram r4-kernels, survey 06); the float proposal is an independent argument for the integer/QAT route.

### Part B — UOR-Foundation/prismpm (HEAD df42915, 2026-12-11)

### MECH-prism-lexlean-14: PrismPM — model-to-application build and verification toolkit (native SDK)
- Aliases: PrismPM, `prismpm` crate, native SDK 0.4.0 ("production-system SDK candidate"), v0.1.0 (systems-modelling prototype), v0.2.0 (portable applications).
- What it is: an application is one authoritative closed `.lex.tex` model + `lexlean.lock`. Pipeline: LexLean snapshot + generated Lean/LaTeX + proofs → Lean checks → `lean4-prod` exports only named verified roots (LCNF) → generic generators emit a Cargo crate, an import-free `hologram:guest/core-wasm@1` guest, an evaluated portable View (HOLOVIEW) + browser adapter, and a binary `.holo` archive. "Prism application behavior is never supplied by handwritten Lean or target-specific application code." `prismpm check|build|verify`; verify also builds the pinned independent Hologram oracle, opens the archive, replays every modelled request directly and through View intents.
- Problem it targets: design/code/evidence drift for whole applications.
- Where: prismpm@df42915 `README.md`, `SPEC.md` (379 KB), `crates/prismpm`, `stdlib/src` (151 `.lex.tex`), `examples/Calculator`, `factory/`.
- Evidence: Calculator fixture `1\tadd\t20\t22 → 1\tok\t42`, 22/22 vectors (README calls these "documented expectations, not a fresh execution receipt"; DOC-CLAIM).
- Baseline: Hologram Live (`hologram-live`) as independent `.holo` executor (oracle).
- Status: live but **not production-accepted**: RELEASE-STATUS (as of 6 Oct 2026, still current text): Browser profile refused (`PP2011`), Foundry acceptance pending, crates.io publication deferred by the owner "until Foundry is published and verified"; PR #48's first full `just vv` passed 15 gates, second invocation cancelled at GitHub's 6-hour limit (run 36331431587).
- Depends on / feeds: MECH-01/03/07; feeds Foundry (MECH-23), template, calculator-example, prism-devrel, UORust, uor-r4's vendored studio (via `prism-code@0.11.1`).
- What went wrong: release acceptance repeatedly failed on infrastructure, not proofs (see MECH-21); ADR-007 records RELEASE-STATUS contradicting itself (lines 130-137 vs 168-175 claimed all six steps closed) and splits Foundry integration into a post-SDK phase (VERIFIED-CODE, `docs/adr/007-foundry-integration.md`).

### MECH-prism-lexlean-15: Proof-coverage reality of Prism models (closed instance checks dominate)
- What it is: classification of what PrismPM/Foundry models actually prove.
- Evidence (VERIFIED-CODE, scripts `leancount.py` and grep over `theorem{ … proof:` blocks):
  - PrismPM `.lex.tex` (598 files, excluding tests): proof forms 260 `linear_arithmetic`, 248 `decide`, 33 `reflexivity`, 9 `apply`, 8 `cases`, 5 `boolean_reflection`.
  - PrismPM generated stdlib Lean (`tests/golden/stdlib/build/lexlean/build/modules`, 60 files): 135 theorems = 100 closed instance checks (`decide`/`rfl` on closed terms), 15 quantified over finite types by `decide`, 16 quantified general, 4 closed with other proofs; 0 `sorry`, 0 axioms; 7,077 defs.
  - Foundry `app/src` (436 theorems): 312 `reflexivity` (closed acceptance vectors), 42 `decide`, 72 `linear_arithmetic` (quantified over finite flag/enum encodings).
- Interpretation: "proved for every input" (Foundry README) is true for the rule tables, whose inputs are small encoded enumerations, and the typical guarantee has the shape `breaksX request = false` for all requests; the majority of theorem *count* are vector checks. Matches survey 02's note that lexlean-r4's "proved" claims are mostly `rfl` on constants.
- Status: descriptive finding.

### MECH-prism-lexlean-16: `prism-code` — portable JS runtime/CLI with LexLean front end and Lean's kernel as WebAssembly
- Aliases: `prism-code` npm 0.11.14 (tags prism-code-v0.9.1..), `create-prism-code`, `@prism-code/*` (spec, verify, testing, lean-prover packages under `sdk/npm`).
- What it is: ESM package (Node 22+ or browser, no required deps) that opens `.holo` archives and browser closures, verifies BLAKE3 identities, dispatches Core-Wasm (fresh guest per request), replays acceptance vectors, and — in-process, no server/container — runs `init/check/build/verify`: LexLean's front end as WASM on an in-memory read-only WASI host ("checks every app and takes its semantic snapshot in under a second") and Lean's kernel as WASM (≈10 MB under `wasm/pinned/`, each file admitted only by its pinned κ). A built holo carries the semantic snapshot, sources and an unsigned record of kernel verdicts; `verify <holo>` re-runs the kernel and reports four separate answers `sealed`, `vectors`, `reproved`, `sources` ("The record is never taken as evidence; only the kernel's answer now is"). Non-rule apps are built "with nothing compiled": one pinned evaluator guest runs the model's program, admitted only if it reproduces the model's examples ("tested, not proved"). `init` writes the canonical `UOR-Foundation/template` (contract 2) and a `prism` agent skill into `.claude/skills/prism`. Local-only refusal telemetry (`gaps.jsonl`, opt-out `PRISM_TELEMETRY=0`).
- Problem it targets: proving/building verified apps in a browser tab without the ~21 GB Docker SDK image.
- Where: prismpm@df42915 `sdk/npm/prism-code/README.md`, `sdk/npm/lean-prover`, `docs/proposals/canonical-serverless-build.md` (PR #713 reverted carrying a verdict across runs: "a stored proof stands in for producing the term, never for judging it"; kernel re-judge 58–163 ms per project in a tab).
- Evidence: DOC-CLAIM (package README, proposal running record); not executed here.
- Status: live (the shippable surface). R4 link: uor-r4's vendored studio shells out to `npx prism-code@0.11.1` (survey 03; 13 releases behind).
- Relevance to R4: the in-browser kernel is the ready-made way to check R4 formal claims client-side; survey 03 notes nothing wires it in.

### MECH-prism-lexlean-17: `.holo` application archive and κ content addressing (ADR-015..019)
- What it is: v4 `.holo` = Hologram archive v4 (`HOLO\x04\x00`) with 71-byte `blake3:` labels and a BLAKE3 footer; ADR-015 added SHA-256 beside every BLAKE3 for OCI/cosign/in-toto; ADR-017 (proposed 11-13) made a holo a raw UORC archive (UOR-Foundation/compression, `UORC-SHA256-CHAIN-v1` seal) named by κ = SHA-256 of canonical bytes ("LexLean #127 moved its own addresses to κ … BLAKE3 survives nowhere"); ADR-019 (11-25) supersedes v5 for writers ("one holo manifest identity"; v5 read as legacy). Meanwhile LexLean README and prism-code still compute BLAKE3 κ-labels.
- Problem it targets: one self-verifying file = app + model + proof + provenance; artifact identity shared with OCI.
- Where: `docs/adr/015..019*.md`; `standards.lock`.
- Status: churned (BLAKE3 → dual → SHA-256 UORC → single manifest identity within ~3 weeks). What went wrong (inferred): identity scheme changed three times in November, so "κ" means BLAKE3 in LexLean/prism-code/Foundry and SHA-256 (uor-addr) in the UOR framework — a cross-repo inconsistency R4 artifacts must pick a side of.
- Relevance to R4: candidate packaging for R4 weights/kernels (Foundry studio already addresses a 131-shard MoE model by κ, MECH-26).

### MECH-prism-lexlean-18: Standards oracles and `standards.lock` (third-party conformance corpora)
- What it is: 47 pinned external authorities (AsyncAPI 3.1, CloudEvents 1.0.2, OCI image/runtime/distribution, OpenAPI 3.2, OSCAL 1.1, OSV DB snapshots, SPDX 3.0.1, in-toto Statement 1.0, SLSA 1.2, Sigstore cosign 3.1.3, OpenTelemetry, JSON Schema 2020-12, ISO 25010/27005/27034/42010/19450, UML 2.5.1, OIDC Core, RFC 7636, Unicode 17, Lean 4.32.2/Lake/leanchecker/`#print axioms`, BLAKE3 vectors) with vendored oracle files under `standards/oracles/` used to validate generated facets (threat models in OSCAL, SBOMs in SPDX, attestations in in-toto, APIs in OpenAPI/AsyncAPI).
- Where: prismpm@df42915 `standards.lock`, `standards/oracles/*` (463 docs in docs-index: 289 SPDX model, 88 OpenID conformance suite, 28 in-toto, 20 CloudEvents Go SDK, 19 OCI image, 16 AsyncAPI, …), `standards/trust`, `standards/corpora`.
- Evidence: VERIFIED-CODE (lock contents listed by script). Status: live. Relevance to R4: none to the model; relevant to studio/app packaging and supply-chain claims only.

### MECH-prism-lexlean-19: Proof predicate, attestation bundle, assurance levels P0–P3 (proposals 263–288)
- What it is: `prism/proof/v1` in-toto Statement in a DSSE envelope whose subject is the shipped Core-Wasm guest and whose predicate names verifier, model, every theorem verdict and the TCB (#266); `prism/verdict/1` levels P0 unverified, P1 provenance, P2 proof checked, P3 proof + replay + world, computed from carried evidence, default policy ≥P2 (#269); plus input lock, provenance, WIT world, capability sets, transparency log, OCI push/pull, `prism dev`.
- Where: `docs/proposals/263..303*.md`. Status: proposed/experimental (M2 v0.5). Relevance to R4: a ready vocabulary for "what does this R4 artifact prove" labelling.

### MECH-prism-lexlean-20: Proposal 632 — guest speed and "compiler kernels under contract"
- What it is: measurement + recommendation: LexLean-generated guest int8 dot product ≈ 0.6 GMAC/s, 22–24× slower than a SIMD128 kernel in the same module, ≈65× slower than native AVX-512. Cause: generated code checks every addition for overflow, which blocks LLVM vectorisation at any opt level (not the missing `+simd128` flag). Variants: checked 0.57–0.65 GMAC/s; wrapping 1.20–1.28 (4.38 with simd128 at O3, autovectoriser VF 4); "proof-aware chunk" (wrapping i32 inside 65,536-term chunks, i64 chunk sums, one final range check) 4.30; hand SIMD128 `i32x4.dot_i16x8_s` 13.6–15.1 GMAC/s (30 GB/s input, n=1M); JS host import ≈ 0.63; native SSE2 5.6. Recommendation: a small registry of generic integer kernels linked in place of a LexLean reference definition, each held to it by a contract the proofs use and an executable equivalence check; no threads (would need imported shared memory, ending the import-free guest).
- Where: prismpm@df42915 `docs/proposals/632-guest-speed.md`, `632-guest-speed/RESULTS.md`, `kernels.rs`, `bench.mjs`.
- Evidence: DOC-CLAIM with committed raw results (`wasm_results*.txt`, `native_results.txt`); Node 22, median of 3.
- Status: proposed (depends on LexLean gap B, MECH-13).
- Relevance to R4: directly the R4 serving question (int8/int4 dot products in wasm-simd128). It independently reproduces the design R4/Hologram use: SIMD kernel bound to a lifted scalar reference by differential test; and the chunk bound (65,536 int8 products fit i32 lanes) is the overflow argument an R4 kernel proof needs.

### MECH-prism-lexlean-21: Prism Factory — release orchestration as a certified model
- What it is: release obligations (proved / must run / refuted / blocked, order) decided by a Prism model checked by Lean and exported to certified Rust; same core on laptop, CI runner and in a browser; GitHub Actions "decides nothing".
- Why: "From 2026-10-31 to 2026-11-10, `release.yml` ran 15 times on `release/v0.4`. None of the runs passed, and together they took about 190 hours." Causes: each fix invalidated whole stages; each of eight V&V parts rebuilt the SDK image, so one Ubuntu-snapshot 5xx failed a part after an hour (run 42828359377 lost four parts).
- Where: prismpm@df42915 `prism-factory/README.md`, `model/src/Factory/Engine.lex.tex`, `PrismPM.lex.tex` (v0.4 release as 10 obligations), `certified/` (11.1 MB evidence/packages).
- Status: live. What went wrong: see "why" (VERIFIED-CODE quote; DOC-CLAIM numbers). Related: `fast-verified-builds.md` — a small app's full `prismpm verify` ≈ 280–284 s of which proofs are ~10%; target <60 s warm.

### MECH-prism-lexlean-22: Testing corpora (golden, fixtures, negative, browser suites)
- What it is: `tests/golden` (175 docs, 14.8 MB: generated LexLean build outputs of the stdlib, compared byte for byte), `tests/fixtures` (140), `tests/negative` (94 refusal fixtures, one diagnostic each), ~20 `tests/browser-*` suites (session journal, custody, P-256, presentation…).
- Where: prismpm@df42915 `tests/*`. Evidence: VERIFIED-CODE (characterised by listing; not read line by line). Status: live.

### Part C — UOR-Foundation/foundry (HEAD a2fb25d, 2026-12-07; uor-r4 vendors ea917b8, 2026-11-21)

### MECH-prism-lexlean-23: Prism Foundry — the browser AI app builder that proves its apps
- Aliases: Prism Foundry, "hologram-forge" (studio README title), "dyad-prism" (first commit b599304, 2026-09-10: "Dyad in any browser as one PrismPM module"), Verdant Studio (uor-r4's name for the vendored tree, survey 03).
- What it is: a serverless browser studio: chat → model writes the app *and its rules* (a LexLean module: choice/answer codes, `Request`, `inBounds`, rules, first-match `judge`, guarantees as `breaks…`/`…Holds` theorems) → preview → prove (Lean's kernel as WASM in the tab, or hosted verifier for stateful apps) → publish as a `.holo`. Product UI is a vendored fork of dyad-sh/dyad's renderer (`studio/vendor/prism`, v1.15.0-beta.1, `src/pro` removed for licence); authority is one LexLean model (`studio/src/{Workspace,Inference,Object,Publish,Forge}.lex.tex`) projected by `lean4-prod` to Rust/wasm32 and shipped as a holo; `shell/host.js` validates every renderer IPC answer against its zod contract.
- Problem it targets: "AI can take you from prompt to production … what it can't tell you is whether the app does what you asked" (README).
- Where: foundry@a2fb25d `README.md`, `studio/README.md`, `app/src/*.lex.tex` (kernel model), `model/ids.toml`, `verification/` (95 docs + browser-result JSONs).
- Evidence: DOC-CLAIM for product behaviour; VERIFIED-CODE for the models. Authors: humuhumu33 438, Alexander/Alex Flom 383, Claude 42 commits.
- Status: live (public at uor-foundation.github.io/foundry). uor-r4's `web/studio/` is this tree at ea917b8; upstream is 22 first-parent merges ahead (holospace windows, Prism ID, App Store, FA-96/97 MCP, FA-98/99 screen lock, `hologram-compute` engine rename).
- What went wrong: claim scope — README says rules are "proved … for every possible input", which is literally true but the inputs are small encoded enumerations (MECH-15); the interpretation of the prompt into rules is explicitly unproved (README "Scope of the claim").

### MECH-prism-lexlean-24: Forge kernel — the proved permission/workflow core (FK-01..FK-09) and the non-Prism line budget
- What it is: a LexLean decision model that gates every studio step and capability: FK-01 never says proved without a proof; FK-02 never publishes an unproved app; FK-03 every edit returns to drafting; FK-04 never proves rules that skipped the check; FK-05 with no grant only Foundry may act; FK-06 with no grant nothing reaches the network; FK-07 a denial always wins; FK-08 preview/published app needs explicit grant; FK-09 preview never fetches without a grant. Kernel page answers e.g. `drafting check` → `checked` after checking bytes, proof attachment and examples. Governance rule: every new handwritten (non-Prism) line must be paid for by deleting at least as many non-Prism lines (e.g. `v2/build-speed/bench` retired 2026-11-30 for the FA-97 adapter; `probe-app/`, `probe-view/`, `compare/` retired for FA-98/99).
- Where: foundry@a2fb25d `app/src/ForgeKernel.lex.tex`, `ForgeKernelProofs.lex.tex`; `verification/mcp-tool-grant.md:82`, `verdant-interop-design.md:89`.
- Status: live. Relevance to R4: the template for a proved capability gate around a local model server.

### MECH-prism-lexlean-25: FA-96 / FA-97 — MCP tool grants through the Prism kernel and the `foundry-mcp-bridge`
- What it is: FA-96 (suite `mcp-tool-grant`): the kernel decides every MCP tool call, grant and revocation: a call proceeds only under a live grant the visitor gave that server for that tool, signed by the key whose full fingerprint the grant names, within the grant's scope and effect class, never to the network offline; only the workspace owner grants, with consent, in a live session; the owner may always revoke. Proved invariants (`app/src/ToolGrantProofs.lex.tex`): `breaksCallOnlyWhenGranted`, `…OnlyWhileGrantLive`, `…OnlySigned`, `…OnlyByBoundKey`, `…OnlyInScope`, `…NeverBeyondGrant`, `…NeverNetworkOffline`, `breaksGrantOnlyByOwner/InLiveSession/WithConsent`, `breaksRevokeNeverRefusedToOwner` all `= false`, plus wire vectors. FA-97 (suite `mcp-agent-bridge`): Studio opened with `#mcp` dials `ws://127.0.0.1:7357` to a stdio MCP server `foundry-mcp-bridge` on the visitor's machine; the bridge offers a P-256 key; the visitor confirms its fingerprint (class 1 edit / class 2 publish); each call must verify as signed, fresh (nonce unseen, ≤1 min) before the kernel decides; every answer is signed by the page's own sealed P-256 key, which the bridge pins. Tools include `list-apps`, `get-app`, ….
- Problem it targets: letting an outside agent harness (e.g. Claude Code) drive the studio with proved permissions.
- Where: foundry@b2fa950 (2026-12-01, PR #275) `model/ids.toml:896-905`, `app/src/ToolGrant*.lex.tex`, `studio/shell/host.js` (adapter), `verification/mcp-agent-bridge.md`, `verification/mcp-tool-grant.md`, `features/suites/mcp-agent-bridge.feature`.
- Evidence: VERIFIED-CODE (model + proofs present). What is proved is the decision function over Boolean facts; signature verification, freshness and key pinning are host JavaScript feeding those facts (inferred from the adapter description) — not proved.
- Status: live upstream; **not in uor-r4** (vendored at ea917b8, before #275).
- Relevance to R4: survey 01 found "browser serves a local API other harnesses can consume" unimplemented because a page cannot accept inbound TCP. FA-97 inverts the direction — the tab is the WebSocket *client* of a local bridge process — which is a working pattern for exposing the R4 studio to external harnesses (inferred applicability).

### MECH-prism-lexlean-26: Studio inference routing, κ object store and "Prism R4" route policy (FA-87)
- What it is: (a) `studio/src/Inference.lex.tex` owns transcript, memo, route table and the OpenAI/OpenRouter wire (fixtures route to `qwen/qwen3.8-flash` on OpenRouter, `studio/model/inference.json`); (b) `Object.lex.tex` owns κ object addressing, pool/stage tables, pack, ladder, loader — e.g. `studio/model/objects/qwen38-flash-next.manifest.json` addresses `Qwen/Qwen3.8-Flash-Next` (512 experts, 131 safetensors shards, each by BLAKE3 κ and SHA-256); (c) `app/src/PrismR4.lex.tex` (added f9c11cf, 2026-11-14, FA-87 "A chat turn is answered only by Foundry's own model in Prism, and Prism R4 refuses every route to another model before the request leaves the tab"): `R4Request = {mode ∈ {compiled, inprism, routed}, engine ∈ {match, mismatch, missing}, weights ∈ {match, mismatch, missing, none}, route ∈ {none, granted, ungranted}, boundary ∈ {allow, hashonly, ask, deny}}` → `r4Judge` ∈ {answer, receipt, ask, refuse} via 11 first-match rules (e.g. engine ≠ match → refuse; weights mismatch → refuse; compiled mode requires weights none and route none; routed requires a granted route); 7 invariants `r4InvNNNHolds` proved by `linear_arithmetic`.
- Problem it targets: guarantee that the studio's chat turn is served by a pinned local engine/weights and never silently routed to a remote model.
- Where: foundry@a2fb25d paths above; `model/ids.toml:836-839`.
- Evidence: VERIFIED-CODE. Status: live upstream (also within the ea917b8 vendor point since it predates 11-21).
- Relevance to R4: this is where "R4" appears inside Foundry: a proved route/weights-identity policy for whichever engine serves the studio (in uor-r4 that engine is the D90/D91-exempt `UORR4V13` quantized Qwen3 from lexlean-r4, survey 01). It checks engine/weights *identity*, not what the engine computes.

### MECH-prism-lexlean-27: In-tab proving — nanoda "kernel-checked", then Lean's own C++ kernel in WASM
- What it is: v2 experiments establishing what a plain browser tab can verify with no server: (1) `serverless-prove`: an independent kernel (nanoda) judges theorems against statements fixed by the spec; status "kernel-checked", never "proved"; "proved" only when Lean's kernel accepted the exact bytes (via attestation) — the spec proves `kernelCheckedNeverReadsProved`, `onlyProvedReadsProved`; 21 planted cases (7 real, 4 spec, 6 bundle, 4 record faults) none accepted; tab and native Lean agree on 14 distinct inputs; desktop whole project 0.46–0.54 s median (0.73 worst), phone emulation 0.73–0.88 s, vs 80–165 s for the SDK image; edited theorem 0.47 s; reflexivity proofs and definition equations emitted without an elaborator (82/82 equations across four corpora), 41 `linear_arithmetic` occurrences still need an (untrusted) elaborator. (2) `in-tab-kernel` Phase 1: Lean 4.32.1's C++ kernel (`src/kernel`, `runtime`, `util` at f054605a) compiled single-threaded with Emscripten 6.0.13; 2.22 MB (418 KB gzip); 777-module import closure (601 Init, 138 Std, 36 Lean), `Environment.replay` → `addDeclCore`; `reduceBool/reduceNat` refuse (no IR interpreter); same verdict as native on 14 inputs; whole project 42–136 ms with library resident. (3) `ELABORATOR.md`: do not put the elaborator in the tab (~360 MB of compiled library before reading a line).
- Where: foundry@a2fb25d `v2/serverless-prove/REPORT.md`, `v2/in-tab-kernel/REPORT.md`, `ELABORATOR*.md`; LexLean `docs/proposals/kernel-term-emission.md` builds on it.
- Evidence: DOC-CLAIM with committed evidence folders; measurements on one desktop + Chromium only ("No Firefox, Safari or phone has run it").
- Status: live (in-tab kernel used by prism-code and Foundry), elaborator-in-tab rejected.
- Relevance to R4: a verified client-side checker for any R4 Lean claims (Hopf map, Hamming sign identity, Cl(0,6) holonomy — survey 03) once expressed in LexLean; the Atlas-size libraries are explicitly not tab-provable (LexLean proposal D9).

### MECH-prism-lexlean-28: Semantic router with integer activation ("R4-compatible adaptation")
- What it is: Foundry's `forge:route` feature router: finite catalog (≤32 feature keys), explicit concept relations, integer activation (exact concept match 1000, declared directed relation 1–1000, direct intent weighted 32001 so context breaks ties but never outweighs one unit of direct intent), dependency-first closure, ties reported, confidence fixed at zero "rather than masquerading as calibrated probability"; an independent `ProposalAdmission` model refuses stale intent, ambiguity, unresolved concepts. The doc states: "This is an explicit-relation, R4-compatible adaptation, not an imported learned R4 implementation or general language claim", citing uor-r4@999cdc0 as prior art ("Its exploratory router does not establish this product's feature relevance").
- Where: foundry@a2fb25d `verification/semantic-routing-model.md`, `app/src/SemanticRouter.lex.tex`, `RoutingProtocol.lex.tex`, `ProposalAdmission.lex.tex` (FA-48).
- Evidence: VERIFIED-CODE (doc + models). Status: live.
- Relevance to R4: the only place in this slice where R4's *routing* idea (not its serving engine) was adopted, and it was adopted as hand-declared integer relations, explicitly disclaiming learned R4 routing.

## 4. Results table

| Metric | Value | Baseline | Line / model | Date | Source | Evidence |
|---|---|---|---|---|---|---|
| Registered conformance IDs with named tests | 519 (all level `build`) | — | LexLean | 2026-11 | lexlean@8d3ab0a `README.md`, `model/ids.toml` | DOC-CLAIM |
| Atlas migration: declaration records | 5,577 (5,519 env + 58 private) | handwritten Lean, byte-identical export | UOR Atlas | 2026-08-21 | `examples/uor-atlas/MIGRATION.md` | DOC-CLAIM |
| Atlas VR-19 exhaustive comparison time | 1,019.88 s | — | UOR Atlas | 2026-08 | same | DOC-CLAIM |
| Atlas native theorems / defs / abbrevs / inductives | 3,683 / 1,087 / 630 / 56 | — | UOR Atlas | HEAD | script `atlas_decls.py` over `src/*.lex.tex` | VERIFIED-CODE |
| Atlas handwritten theorems by class | 1,403 general; 142 finite-quantified `decide`; 215 closed `decide`/`rfl`; 140 closed other; 0 sorry; 0 axiom | — | UOR Atlas | 599ec9552 | script `leancount.py` | VERIFIED-CODE |
| E8 facts formalised | |R|=240, |K|=120, srg(120,56,28,24), |Blk|=3150, |Frm|=1575, |Atl|=75600, |Aut|=348,364,800, |Aut(W)|=4608 | standard E8 / W(E8) values | UOR Atlas | 2026-08 | `Roots.lean`, `Census.lean`, `Group.lean`, `Category.lean` (599ec9552) | VERIFIED-CODE |
| "Belt" | 12288 = 96·128 = 48·256 (defined) | — | UOR Atlas `D8`, `T3`, `T4` | 2026-08 | `Parameters.lean:146-196` | VERIFIED-CODE |
| S43 real-solution counterexample | ≈(3.19096, 0.73238, 1.61259) also solves the trace system | claimed unique (3,2,1) | UOR Atlas | 2026-08 | `Scales.lean:4876` | VERIFIED-CODE |
| Generated-code theorem classes (compiler/stdlib/bootstrap/std-*/examples, excl. Atlas) | compiler 338 closed / 85 finite / 336 general; examples 126 / 96 / 563 (+99 closed-other); bootstrap 3/4/16; std-reasoning 1/0/34 | — | LexLean projects | HEAD | `leancount.py` over `expected/build/modules` | VERIFIED-CODE |
| Native proof libraries (named theorems) | certification 118; runtime 166; preservation 1,115; text 59 | — | LexLean | HEAD | regex over core notation | VERIFIED-CODE |
| Certified/Rust time ratio (bootstrap) | median ≈25; range 0.6–6,152 | stage-0 Rust | LexLean bootstrap | 2026-11 | `bootstrap/PERFORMANCE.md` | DOC-CLAIM |
| Lexer before fix | 680 s on 343 KB (180,745×) → 29 ms | Rust 3.8 ms | LexLean bootstrap | 2026-11 | same | DOC-CLAIM |
| Float software model kernel cost | 8–12 ms per op; integer MAC ≈0.3 ms; compiled 70× slower than `Float32` | native Float32 | LexLean gap C | 2026-11-12 | `docs/proposals/floating-point.md` | DOC-CLAIM |
| Kernel-term emission spike | 20,000-theorem module 13 ms unchanged, 168 ms per edit; FoldLaws kernel 1.69 s vs elaboration 12.53 s (wasm) | full verify | LexLean/Foundry | 2026-11-19 | `docs/proposals/kernel-term-emission.md` | DOC-CLAIM |
| Verification-memo savings (rejected) | ≈158 runner-min Atlas + 330 min examples per PR | full re-proof | LexLean CI | 2026-11-13 | `docs/proposals/verification-memo.md` | DOC-CLAIM |
| Digit recognizer exactness | 10/10 glyphs (exhaustive `decide`) | — | LexLean models example | HEAD | `examples/models/src/Recognizer.lex.tex` | VERIFIED-CODE |
| Calculator acceptance vectors | 22/22, `1 add 20 22 → 42` | — | PrismPM / prism-code | 2026-12 | prismpm `README.md` | DOC-CLAIM ("not a fresh receipt") |
| Prism stdlib generated Lean | 135 theorems: 100 closed, 15 finite, 16 general, 4 closed-other; 0 sorry/axioms | — | PrismPM | HEAD | `tests/golden/stdlib/...` via `leancount.py` | VERIFIED-CODE |
| PrismPM `.lex.tex` proof forms | 260 linear_arithmetic, 248 decide, 33 reflexivity, 22 other | — | PrismPM | HEAD | grep | VERIFIED-CODE |
| Generated guest int8 dot | 0.57–0.65 GMAC/s (checked) | hand SIMD128 13.6–15.1; native AVX-512 ≈65× | PrismPM #632 | 2026-11 | `632-guest-speed/RESULTS.md` | DOC-CLAIM (raw logs committed) |
| "Proof-aware chunk" wasm dot | 4.30 GMAC/s (simd128, O3) | checked 0.6 | PrismPM #632 | 2026-11 | same | DOC-CLAIM |
| release.yml runs on release/v0.4 | 15 runs, 0 passed, ≈190 h | — | PrismPM | 2026-10-31..11-10 | `prism-factory/README.md` | DOC-CLAIM |
| Full `prismpm verify` small app | 280–284 s (proofs ≈10%) | target <60 s | PrismPM | 2026-11-05 | `docs/proposals/fast-verified-builds.md` | DOC-CLAIM |
| SDK Docker image size | ≈21 GB | prism-code ≈10 MB pinned wasm | PrismPM | 2026-11 | `canonical-serverless-build.md`, prism-code README | DOC-CLAIM |
| Tab kernel re-judge per project | 58–163 ms | — | prism-code | 2026-11 | `canonical-serverless-build.md` | DOC-CLAIM |
| Foundry theorems by proof form | 312 reflexivity, 42 decide, 72 linear_arithmetic (436) | — | Foundry app | HEAD | grep `app/src` | VERIFIED-CODE |
| serverless-prove planted faults | 21 tried, 0 accepted; 14/14 verdict agreement | native Lean 4.32.1 | Foundry v2 | 2026-11 | `v2/serverless-prove/REPORT.md` | DOC-CLAIM |
| Tab whole-project check (nanoda) | 0.46–0.54 s desktop; 0.73–0.88 s phone emu | SDK image 80–165 s | Foundry v2 | 2026-11 | same | DOC-CLAIM |
| Lean C++ kernel in wasm | 2.22 MB (418 KB gz); 42–136 ms/project; 14/14 agreement | native kernel | Foundry v2 | 2026-11 | `v2/in-tab-kernel/REPORT.md` | DOC-CLAIM |
| Elaborator-in-tab load | ≈360 MB compiled library | kernel 418 KB | Foundry v2 | 2026-11 | `v2/in-tab-kernel/ELABORATOR.md` | DOC-CLAIM (estimate) |
| First probe holo | 21,079 bytes | — | Foundry v2 | 2026-11-12 | `v2/build-speed/REPORT.md` | DOC-CLAIM |

## 5. Decisions and pivots

| Date | Decision | Reason (quoted) | Source |
|---|---|---|---|
| 2026-08-19 | `S38` loses a label; four labels added to §17.6 | commit "Section 17.6 gains four labels, and `S38` loses the one it was given" | lexlean `9bbe2a9ce` |
| 2026-08-21 | Atlas migrated from handwritten Lean to native core source; migration oracle deleted; VR-19 forbids a second implementation | "With that equivalence established, the migration oracle and its exporter were removed … not release inputs" | `examples/uor-atlas/MIGRATION.md`, `3824103e9` |
| 2026-08 (register) | Retract T48, T57, F8–F11; supersede T10; S43 kept only as integer uniqueness | "false: an initial object has one endomorphism; `4608` is isotropy in `Atl`"; "ill-typed: `Id` and `Loc_v` have different codomains"; S43 "false as literally written" | `language/uor/atlas-registers.toml`; `Scales.lean:4876` (599ec9552) |
| 2026-10-06 (text) | Owner defers first-party crates.io publication until Foundry is published and verified; use an immutable OCI SDK meanwhile | "The owner requires Foundry publication and live verification before those uploads" | prismpm `RELEASE-STATUS.md` |
| ≤2026-10 | ADR-007: Foundry portal integration is a post-SDK milestone | RELEASE-STATUS contradicted itself on step closure | prismpm `docs/adr/007-foundry-integration.md` |
| 2026-11-12 | Inference engine to be built on integers only; no float type; no error-bound proofs | "Build the inference engine on integers only, as the proved reference" | lexlean `docs/proposals/floating-point.md` (recommendation; owner decision pending) |
| 2026-11-12 | Arrays of fixed-width integers adopted (SM-39), formal-only | needed for an inference engine | lexlean `docs/proposals/verified-arrays.md` |
| 2026-11-13 | Verification-result reuse **not adopted** | "§9.4's rule that the gate re-proves everything in every run is what makes a pull request's green mean what Lean checked in that run" | lexlean `docs/proposals/verification-memo.md` |
| 2026-11-13 / 11-25 | Holo v5 = UORC archive named by SHA-256 κ (ADR-017), then superseded for writers by ADR-019 | BLAKE3 + SHA-256 dual digests (ADR-015) doubled every check | prismpm `docs/adr/015..019` |
| 2026-11 | PR #713 reverted "stored proof stands in for the kernel" | "carrying a verdict across runs breaks the rule that 'proved' means the kernel accepted the term now" | prismpm `canonical-serverless-build.md` |
| 2026-11-14 | Prism R4 route policy (FA-87): only Foundry's own model answers; every other route refused in-tab | — | foundry `f9c11cf` |
| 2026-11 | Do not build Lean's elaborator in the tab; keep it outside as an untrusted prover | "The kernel fits a phone; the elaborator, as LexLean uses it today, does not" | foundry `v2/in-tab-kernel/ELABORATOR.md` |
| 2026-11-19 | Proposed new status "kernel-judged" distinct from "verified" | R9 requires elaboration for "verified" | lexlean `kernel-term-emission.md` D3 |
| 2026-11 | Proposal 632: compiler kernels under contract rather than SIMD codegen; no threads | overflow checks block vectorisation; threads end the import-free guest | prismpm `docs/proposals/632-guest-speed.md` |
| 2026-11-21 | uor-r4 vendors Foundry at ea917b8 | — | survey 01/06; foundry `ea917b8` |
| 2026-11-30 / 12-01 | Bench scripts and probe apps retired to stay within the non-Prism line budget; FA-96/97 MCP grant kernel + bridge merged | line budget | foundry `v2/build-speed/REPORT.md`, `b2fa950` |

## 6. What went wrong

1. **The Atlas source document contained false and ill-typed statements** (T48, T57, F8–F11, S43 "unique real solution"), found only by formalisation (stated). Inferred: UOR-ATLAS-FORMAL-001 was not machine-checked when written; any downstream use of "Atlas" numbers should cite the LexLean theorem names, not the document.
2. **12288 / 96 / 48 are definitions, not derived invariants.** `D1–D8` define the parameters by arithmetic on O = 8 (T1 is "the least positive multiple of 8 is 8"); the E8 content (240/120/3150/75600/W(E8)) is real but separate (VERIFIED-CODE; interpretation inferred). There is no Hopf / S³→S² / spherical-harmonic content anywhere in the Atlas.
3. **Readable-document promise breaks at scale:** migrated core modules render as kernel-term dumps; all explanatory prose of the handwritten Atlas was dropped at migration (VERIFIED-CODE; loss inferred).
4. **Generated code is slow and can be silently quadratic:** strict `let` turned the lexer 180,745× slower; median certified/Rust 25×; overflow checks block SIMD, 22–24× slower than wasm SIMD (stated causes). Lesson (inferred): LexLean-generated code must be the oracle and the hot path a contracted kernel — the design R4/Hologram already adopted.
5. **Floats cannot be proved in this stack** (kernel-opaque `Float`, `native_decide` banned); float verification costs 30–47 ms per op (stated). This is an independent reason the programme must serve integers (supports R4's integer/QAT direction).
6. **"Proved for every input" mostly means exhaustive checks over small encodings** (Foundry 312/436 reflexivity; Prism stdlib 100/135 closed instances; digit net by case split) (VERIFIED-CODE). Not wrong, but easy to over-read.
7. **Release engineering failed repeatedly**: 15/15 release runs failed (≈190 h) from image rebuilds and transient 5xx; full gate exceeded GitHub's 6-hour job limit; RELEASE-STATUS contradicted itself (stated). The SDK is still not production-accepted, crates.io deferred.
8. **Identity churn**: BLAKE3 → BLAKE3+SHA-256 → SHA-256 UORC → single-manifest within November; "κ" means BLAKE3 in LexLean/prism-code/Foundry studio and SHA-256 in uor-addr (stated in ADR-017; inconsistency inferred).
9. **Trusted base gaps**: Rust printer and rustc outside the proof chain; MCP signature/freshness checks are host JS feeding Boolean facts to the proved kernel (stated / inferred).
10. **R4 studio drift**: uor-r4 vendors Foundry 22 merges behind (no FA-96/97) and `prism-code@0.11.1` (13 releases behind) (VERIFIED-LOG for Foundry; survey for prism-code).

## 7. Links to other groups

- **uor-r4 (R4-Laboratories / UOR-Foundation)**: `web/studio/` = Foundry@ea917b8 (MECH-23..28); studio shells out to `prism-code@0.11.1` (MECH-16); Foundry's semantic router cites uor-r4@999cdc0 as prior art (MECH-28); FA-87 "Prism R4" route policy governs which engine answers (MECH-26).
- **lexlean-r4 (Casey's fork)**: not this repo; its `.lex.tex` → Lean → `lexlean_generated.rs` pipeline is this compiler (MECH-01/03); LM text components (MECH-09) and models (MECH-08) are the upstream scaffold; gap A/B/C proposals (MECH-13) and #632 (MECH-20) are the upstream design for a verified integer inference engine.
- **Hologram-Technologies/Hologram**: `.holo` format authority (hologram-live), r4-kernels lift (SIMD vs lifted scalar reference = MECH-20 pattern), studio brand kit; Foundry engine renamed `hologram-compute`.
- **uor-matmul / uor-addr / compression**: "UOR Atlas" naming (MECH-12); κ = SHA-256 (uor-addr) and UORC archive (ADR-017).
- **UOR-Foundation/mnist**: certified int8 CNN via LexLean production (MECH-03/08), 132× slower than onnxruntime (survey 06).
- **afflom/rule30, UORust, prism-devrel, template, calculator-example**: consumers of LexLean/PrismPM/prism-code.
- **Sigmatics (96-class quotient)**: same "96 classes" vocabulary as Atlas `D6` — the Atlas defines 96 arithmetically (MECH-12); relation unverified.

## 8. Glossary additions

| Term | Definition | First use (source) |
|---|---|---|
| κ / κ-label | content address of bytes; BLAKE3 (`blake3:<hex>`) in LexLean/prism-code/Foundry, SHA-256 in uor-addr/ADR-017 | lexlean README (RP rows); prismpm ADR-018/017 |
| `.lex.tex` | LexLean source: controlled LaTeX with lexicon-declared vocabulary, optionally embedding `semanticmodule` / `coremodule` data | lexlean README |
| honesty level | per-claim level in `model/ids.toml`/`ledger.toml` (`build`, `some-true`) | lexlean README |
| production root | a language-1.2 definition declared exportable to certified Rust | SPEC §17.13 |
| certificate A / B / E | per-root translation-validation theorems: source→calculus, calculus→declared Rust machine, end-to-end | SPEC §17.17 |
| realization calculus | LexLean's closed first-order target language with kernel-checked denotation | SPEC §17.14 |
| GNAF | request/certificate format for optimality over a declared system universe | SPEC §17.15, §17.18 |
| `lean4-prod` | independent Lean→LCNF/Rust generator used as differential oracle and named-root exporter | SPEC §17.19; prismpm README |
| core module | kernel-term data form of a Lean library inside `.lex.tex` | SPEC §17.10 |
| UOR Atlas | E8-root-system formalisation (UOR-ATLAS-FORMAL-001) with blocks, frames, AtlasInstances, W(E8)/±1 action | lexlean `examples/uor-atlas` |
| block / frame / AtlasInstance (`Blk`/`Frm`/`Atl`) | 12-class rank-4 (D4) subsets of the 120 E8 root classes / disjoint non-adjacent block pairs / tight unions of two frames (48 classes) | Atlas `D16`, `D22` |
| belt | `D8 = classes·context = 96·128 = 12288` | Atlas `Parameters.lean` |
| `.holo` | Prism/Hologram application archive (v4 BLAKE3; v5 UORC; ADR-019 manifest identity) | prismpm README, ADR-016..019 |
| holo/1, HOLOVIEW | Prism profile of the archive; portable View bundle | prismpm README |
| `prism-code` | portable JS runtime/CLI with LexLean front end + Lean kernel in wasm | prismpm `sdk/npm/prism-code` |
| P0–P3 | Prism assurance levels | prismpm proposal 269 |
| compiler kernel | a native/SIMD kernel linked in place of a LexLean reference definition under a contract | prismpm proposal 632 |
| non-Prism line budget | rule that handwritten (non-model) code must delete ≥ as many lines as it adds | foundry `verification/*` |
| Prism R4 (FA-87) | Foundry's proved route/engine/weights policy for chat turns | foundry `app/src/PrismR4.lex.tex` |
| kernel-checked vs proved | in-tab verdict by an independent kernel (nanoda) vs acceptance by Lean's own kernel | foundry `v2/serverless-prove/REPORT.md` |
| FK-01..09 | Forge kernel invariants | foundry README |
| FA-96 / FA-97 | MCP tool-grant kernel / MCP agent bridge | foundry `model/ids.toml` |
| Prism Factory | release-obligation router as a certified model | prismpm `prism-factory/` |

## 9. Coverage table (against stage0 `docs-index.tsv`)

Legend: R = read fully, S = skimmed (headers, summaries, measurement tables), C = characterised by script/listing (counts, declaration names, proof-form classification), N = not read.

**UOR-Foundation/lexlean — 1,480 docs (1,192 `.lex.tex`, 224 `.tex`, 54 `.md`, 10 result JSON)**

| Folder | Docs | R | S | C | N | Notes |
|---|---:|---:|---:|---:|---:|---|
| top-level (README, SPEC, VERIFICATION, CONFORMANCE, CHANGELOG, ERRORS, AGENTS…) | ~10 | 1 (README) | 2 (SPEC §17.17 + section index, CHANGELOG headings) | — | ~7 | SPEC 1.03 MB, VERIFICATION 0.99 MB, CONFORMANCE 0.26 MB: generated/normative registers, sampled only via README capability table |
| tests/negative | 345 | 0 | 0 | 345 | 0 | one-diagnostic refusal fixtures; characterised by directory names (e.g. `native-decide`, `raw-lean-declaration`, `atlas-level-conflation`) |
| bootstrap/expected | 236 | 0 | 0 | 236 | 0 | generated (155.7 MB): modules, maps, coverage, 65 preservation certificates R0–R64, `compiler-input.json`, `process.json`; sizes listed by script |
| examples/uor-atlas (src 86 + expected 86 + 2 md) | 174 | 2 (README, MIGRATION) | 3 rendered modules sampled (Scales.tex S37/S38/S43, CensusComplete.tex T22) | 172 | 0 | all 86 sources parsed by `atlas_decls.py`; handwritten predecessor (67 Lean files at 599ec9552, not in docs-index) read via module headers and targeted sections |
| examples/production-coverage | 157 | 0 | 0 | 157 | 0 | generated production probes; included in theorem classification |
| stdlib/expected | 136 | 0 | 0 | 136 | 0 | generated; classified |
| examples/models | 46 | 2 (README, Recognizer.lex.tex) | 0 | 44 | 0 | |
| examples/reasoning, helpdesk, production, semantic-1.1, small examples | ~170 | 0 | README table | all | 0 | classified via expected Lean |
| compiler/src, compiler/expected, compiler/proofs | 73 | 0 | 1 (library.toml) | 73 | 0 | proof library declaration counts by regex |
| bootstrap/src + bootstrap/*.md | 36 | 1 (README head) | 1 (PERFORMANCE.md tables) | 34 | 0 | |
| language/preservation-1.2, runtime-1.2, rust-runtime-1.2 | 26 | 0 | 0 | 26 | 0 | declaration/policy counts |
| docs/proposals | 5 | 0 | 5 (summary, decision table, measurement sections) | 0 | 0 | |
| tests/* other (fixtures, tooling, packages, preservation-certificates…) | ~40 | 0 | 0 | 0 | ~40 | conformance fixtures; not needed for mechanisms |
| stdlib/src | 10 | 0 | 0 | 10 | 0 | |

**UOR-Foundation/prismpm — 1,454 docs (775 `.md`, 598 `.lex.tex`, 60 `.tex`)**

| Folder | Docs | R | S | C | N | Notes |
|---|---:|---:|---:|---:|---:|---|
| standards/oracles | 463 | 0 | 0 | 463 | 0 | third-party standards (SPDX 289, OpenID suite 88, in-toto 28, CloudEvents 20, OCI 19, AsyncAPI 16, …); characterised via `standards.lock` (47 authorities) |
| tests/golden | 175 | 0 | 0 | 175 | 0 | generated stdlib build goldens; Lean classified |
| stdlib/src | 151 | 0 | 0 | 151 | 0 | proof-form counts |
| tests/fixtures, tests/negative, tests/browser-* | ~280 | 0 | 0 | listing | ~280 | fixture corpora; not read |
| sdk/npm | 116 | 1 (prism-code README head) | 0 | 0 | 115 | package docs/changelogs not needed beyond README |
| docs/proposals | 64 | 0 | 9 (632 + RESULTS, canonical-serverless-build, fast-verified-builds, 266, 269, lovable study, …) | 0 | 55 | titles listed in report; remaining are product/packaging designs |
| docs/adr | 20 | 0 | 3 (007, 017, list) | 17 titles | 0 | |
| docs/site, docs/release | ~40 | 0 | 0 | 0 | ~40 | generated site pages |
| prism-factory | ~20 | 1 (README head) | 0 | 0 | ~19 | |
| top-level (README, RELEASE-STATUS, SPEC, AGENTS, …) | ~20 | 1 (README) | 1 (RELEASE-STATUS first 60 lines) | 0 | ~18 | SPEC 379 KB not read |
| examples, skills, bindings, factory, scripts, others | ~100 | 0 | 0 | 0 | ~100 | not needed for R4-relevant mechanisms |

**UOR-Foundation/foundry — 314 docs (173 `.lex.tex`, 140 `.md`)**

| Folder | Docs | R | S | C | N | Notes |
|---|---:|---:|---:|---:|---:|---|
| verification | 95 | 1 (mcp-agent-bridge head) | 1 (semantic-routing-model) | 95 names listed | ~93 | per-feature evidence notes; titles listed |
| v2/serverless-prove | 59 | 0 | 1 (REPORT) | 0 | 58 | |
| app/src | 49 | 0 | 3 (PrismR4, PrismR4Proofs, ToolGrant/Proofs) | 49 (proof forms) | 0 | |
| v2/hosted-check, reuse, probe-payment, in-tab-*, build-speed, loop, probe | ~70 | 0 | 3 (v2 README, in-tab-kernel REPORT, ELABORATOR head, build-speed head) | 0 | ~67 | |
| studio (README, src, tools, telemetry, shell, experience) | ~30 | 0 | 1 (README) | src listed | ~29 | |
| top-level (README, CONFORMANCE, TEMPLATE-*, AGENTS…) | ~10 | 1 (README) | 0 | 0 | ~9 | |

Approximate totals: of 3,248 slice docs, ~10 read fully, ~35 skimmed, ~2,500 characterised by script, ~700 not read (fixtures, third-party/generated site pages, product proposals unrelated to R4). Generated expected outputs were never read line by line, per the brief.

## 10. Open questions for Casey

1. Where is **UOR-ATLAS-FORMAL-001** (the Atlas source document), and who wrote it? Several of its statements were false (T48, T57, F8–F11, S43). Should the thesis cite the LexLean labels as the authority?
2. Does R4 use "96 classes / 48 / 12288" anywhere in its geometry? In the Atlas these are arithmetic definitions (`D6 = 4·24`, `D8 = 96·128`), not consequences of E8. Is there an intended derivation (e.g. 96 = the sigmatics byte quotient) that was never formalised?
3. The Atlas has no Hopf / S³→S² / spherical-harmonic content. Is there a separate formalisation of the Hopf/SH data structure (in R4's `formal/` or lexlean-r4) that should be linked, or is the E8 Atlas meant to be the bridge (E8 ⊃ 600-cell/H4)?
4. Upstream LexLean's gap A/B/C proposals (Nov 12) and PrismPM #632 describe "a verified inference engine written as a LexLean application". Were these written for lexlean-r4 / R4, and were the owner decisions (float D1, external contracts D2, compiler kernels) ever taken?
5. Foundry's `PrismR4` model (FA-87) only checks engine/weights identity and route grants. Is "Prism R4" intended to become the R4 prime router itself, or only the gate in front of it?
6. Should the R4 studio be rebased onto Foundry ≥ b2fa950 to get FA-96/97? The bridge pattern (tab as WebSocket client of a local `127.0.0.1` bridge) seems to solve the "browser serves a local API to other harnesses" goal that survey 01 found unimplemented.
7. Which κ should R4 artifacts use: BLAKE3 (LexLean, prism-code, Foundry studio) or SHA-256 (uor-addr, ADR-017)?
8. Is the Foundry semantic router (integer activation 1000 / 32001, "R4-compatible adaptation") considered part of the R4 lineage, or an independent product decision?
