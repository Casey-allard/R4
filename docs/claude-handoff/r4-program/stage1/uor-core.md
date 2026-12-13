# Stage 1 — uor-core: the UOR Foundation core repos (identity, addressing, exact kernels, certified models, RH programme)


## 1. Scope and method

Slice (checkouts under `/home/user/src/full/wt/`, histories in the bare `.git` mirrors):

| Repo | HEAD read | Commits (default) | Dates | Role |
|---|---|---|---|---|
| UOR-Foundation/uor-framework (crate `uor-foundation`) | c513e31 (2026-12-11) | 205 | 2026-02-16 → 2026-12-11 | ontology → generated Rust/Lean/JSON-LD; pipeline, enforcement, certificates |
| UOR-Foundation/uor-addr | 4ce8ebb (2026-12-10) | 71 | 2026-05-12 → 2026-12-10 | canonicalize-then-hash κ-labels, incl. GGUF/ONNX/safetensors |
| UOR-Foundation/uor-matmul | e295635 (2026-12-11) | 196 | 2026-07-24 → 2026-12-11 | exact GEMM, codebook table path, (max,+), E8 codec, SIMD128 |
| UOR-Foundation/UORust | ce49d41 (2026-12-09) | 1,539 | 2026-11-11 → 2026-12-09 | Cargo workspace → Prism/LexLean architecture model |
| UOR-Foundation/prism-devrel | dbd4e76 (2026-12-11) | 193 | 2026-11-11 → 2026-12-11 | Prism model of developer relations; app builder |
| UOR-Foundation/mnist | 515f75f (2026-10-14) | 28 | 2026-10-13 → 2026-10-14 | certified integer CNN |
| UOR-Foundation/f1 | f058536 (2026-12-11) | 1,644 | 2026-06-06 → 2026-12-11 | Lean RH / F1-square programme |
| afflom/WASM-GEMM-GNAF | 917306f (2026-08-16) | 17 | 2026-08-11 → 2026-08-16 | Lean-verified WASM GEMM (GNAF) |
| uor.foundation + /llms.txt | fetched 2026-12-13 | — | — | public face |

Method: read READMEs, architecture/spec/conformance docs and decision records in full where they define mechanisms; read the code at the points the docs make claims (verify path, kernels, codecs, certificates); grep-confirmed every R4/uor-r4 usage claim against `UOR-Foundation__uor-r4@55cbc3b24` (and the Casey-allard / R4-Laboratories mirrors, which show the same counts). Lean was audited with a comment- and string-stripping counter (`/home/user/scripts/uor-core/leanaudit.py`): stage0's raw `sorry`/`axiom` grep counts are dominated by comments (e.g. f1: raw 753 `sorry`, 62 `axiom`; stripped: 0 and 0). No project code was built or run; benchmark and test numbers are as recorded by the repos.

## 2. Narrative summary

**What a Universal Object Reference is.** In this slice UOR is three layers. (1) *Identity:* an object is named by a hash of a canonical form of its content, not by location: κ(x) = H(canon_F(x)), printed `blake3:<64 hex>` (uor-addr). (2) *Vocabulary:* an OWL ontology (34 namespaces, 471 classes, 3,559 individuals) over the byte ring Z/2ⁿZ with two involutions, neg and bnot, whose composite is succ (the "critical identity"). It covers addresses, resolvers, partitions, observables, proofs, certificates and traces, and is generated into Rust traits and Lean structures (uor-framework). (3) *Enforcement:* a typed pipeline (`PrismModel::forward = run_route`) that only accepts routes built from the vocabulary. It returns a sealed `Grounded<T>` and a trace that `verify_trace` can replay.

**Arc.** uor-framework (Alex Flom, Feb–May 2026) set the vocabulary and the ADR-018/060 const-generic carrier model (v0.5.2, 23 May). uor-addr (May) put format-canonical addressing on top of it and added model files (GGUF/ONNX, May; safetensors and BLAKE3-as-canonical, 17 Nov). uor-matmul (Ari and Flom, July–August) asked what matrix multiplication becomes when operands are *codes*. Its answer: exact accumulation with no overflow; a codebook table read with no multiply; (max,+) selection with argmax witnesses; an E8 codebook; the same bytes on every ISA, including WASM SIMD128. WASM-GEMM-GNAF (August) tried to *prove* one WASM GEMM optimal and stopped at `WorkloadIncomplete`. mnist (October) certified an int8 CNN end to end: 10,000/10,000 agreement with onnxruntime at 132× the cost. f1 (June–December) is Flom's open 𝔽₁/RH programme: 8,809 choice-free Lean theorems, 0 sorry, crux open. Its characteristic-1 chapter supplies the cleanest mathematics in the slice for "softmax → max": as the inverse temperature β → ∞, log-Σ-exp tends to max. UORust and prism-devrel (November–December, mostly agent-written) turn codebases and docs into Prism models.

**Role in R4.** These repos supply the *floor* uor-r4 adopted by D27. Little of it is load-bearing in R4 today:
- uor-foundation 0.5.2 wraps only the Phase-A transformerless predictor (`tless_uor.rs`) and a retired router, which is feature-gated off. `verify_trace` runs in one test.
- uor-addr 0.2.0 κ-labels the R4G1 graph and TLA artefacts. The weight realizations (safetensors/GGUF, BLAKE3 per-tensor leaves) are unused.
- uor-matmul was formally adopted as R4's "exact matmul owner" (#621/#622, 11–12 Aug 2026). Its tropical route-composition experiment came back NEGATIVE (#626), and the D29 legacy-crate repair (19 Oct) then removed it from the graph. Only a provenance field remains.

**Where it went wrong.** These are gaps between claim and check rather than wrong mathematics:
- `verify_trace` checks trace shape and passes the fingerprint through. It recomputes nothing.
- uor-addr's Lean is "stated, not yet checked by CI".
- 21 of uor-matmul's 24 ledger claims rest on `UorMatMul.lean` and TF1, which cannot be found in any of the 38 checkouts.
- uor-matmul's WASM agreement gate was once a bare `cargo build`.
- The "E8/F4/G2" names on κ composition and the "Euler characteristic = 71" in uor-addr are labels on simple byte operations.
- R4 artefacts live under four hash schemes: BLAKE3, SHA-256, BLAKE2b-96 and FNV-1a.

**What this slice can give R4** (inferred): BLAKE3 skeleton identities for weights, verifiable in the browser through uor-addr-wasm. It also offers a multiply-free ternary/E8 table path and (max,+) selection that fit CHARTER §3.3 as amended by D97. mnist shows the pattern for certifying one integer serving path.

## 3. Mechanism entries

### 3A. uor-framework (crate `uor-foundation`): the UOR vocabulary

### MECH-uor-core-01: The UOR ontology and its generated vocabulary (spec → Rust/Lean/JSON-LD/SHACL)
- Aliases / version names: "UOR Framework", crate `uor-foundation` (tags v1.0.0–v7.0.0 Feb–Mar 2026, then reset to v0.1.0 on 2026-03-17, now v0.5.2 of 2026-05-23); Zenodo DOI 10.5281/zenodo.19068826.
- What it is: a single Rust source of truth (`spec/src/namespaces/`) declares an OWL ontology of **34 namespaces, 471 classes, 948 properties, 3,559 named individuals** (uor-framework@c513e31 CLAUDE.md:217-221). `codegen/` emits 452 Rust traits + 19 enums (generic over `P: Primitives`), `lean-codegen/` emits Lean 4 structures/inductives, and the build emits `public/uor.foundation.jsonld` and `uor.shapes.ttl` (SHACL, 1:1 with classes). Namespaces are layered Kernel (`u`, `schema`, `op`) → Bridge (`query, resolver, partition, observable, homology, cohomology, proof, derivation, trace, cert`) → User (`type, morphism, state`), plus later amendment namespaces (`reduction … conformance`). Conformance reports "546 passed, 0 warnings, 0 failed" at 0.5.2 (CHANGELOG.md:21).
- Problem it targets: give every digital object, transform and verification artefact one shared, machine-checkable name space, so identity, provenance and checking are expressed in the same terms across Rust, Lean and RDF.
- Where: uor-framework@c513e31 `spec/`, `codegen/`, `lean-codegen/`, `foundation/src/{enforcement.rs (22,835 lines), pipeline.rs (9,552 lines)}`, `lean4/UOR/`; docs `docs/content/overview.md`, `docs/content/architecture.md`.
- Evidence: counts VERIFIED-CODE (CLAUDE.md is generated-count text; counts in `spec/src/counts.rs`). Lean audit (comment-stripped): 28 files, 39,121 code lines, **0 theorem/lemma, 11 `example`**, 3,556 `def`, 481 `structure`, 527 `instance`, 0 `sorry`, 0 `axiom`, 0 `admit`, 11 `decide` (VERIFIED-CODE, leanaudit.py). The Lean side is a typed vocabulary whose deciders reduce by `decide`, not a theorem library.
- Baseline / control: none (a vocabulary).
- Status: live (crate pinned by uor-r4 at 51c0138 = v0.5.2).
- Dates: first commit 2026-02-16; v0.5.2 2026-05-23; later commits (Nov–Dec 2026) are docs/governance/artwork only.
- Why kept: uor-r4 D27 "Rust first, and the uor-foundation ecosystem as the shared floor" (uor-r4@55cbc3b DECISIONS.md D27; CHARTER §3.11).
- Depends on / feeds: MECH-02..06; uor-addr (MECH-07..10) builds its pipeline on it via `uor-prism` 0.4; Prism/PrismPM/LexLean (other groups).
- What went wrong: (a) the overview's claim that the critical identity makes "any computable function on R_n … expressible in terms of neg, bnot" (docs/content/concepts/critical-identity.md, "Significance" 3) is false as stated: ⟨neg, bnot⟩ generates only the dihedral group D_{2ⁿ} of affine maps x ↦ ±x + c (inferred, elementary). (b) Version-numbering reset (v7.0.0 → v0.1.0) and the public site still advertising 0.3.1 make provenance hard to read (inferred; site fetched 2026-12-13 still lists "the uor-foundation v0.3.1 Rust crate" in its blog list).
- Open questions: is the ontology (471 classes) expected to be consumed by R4 beyond the pipeline/enforcement surface? Nothing in uor-r4 uses the JSON-LD/SHACL outputs.

### MECH-uor-core-02: The ring substrate Z/(2ⁿ)Z, the two involutions and the critical identity
- Aliases: Witt level n (W8 = byte ring Z/256Z, W16, W24, W32), `op:criticalIdentity`, `CriticalIdentityProof`, dihedral group D_{2ⁿ}.
- What it is: objects live in R_n = Z/2ⁿZ. Two involutions: `neg(x) = −x mod 2ⁿ` (ring reflection) and `bnot(x) = (2ⁿ−1) − x` (hypercube reflection). Their composite is the successor: neg(bnot(x)) = −(2ⁿ−1−x) = x+1 = succ(x). ⟨neg, bnot⟩ ≅ D_{2ⁿ}. Three metrics: ring d_R, Hamming d_H, and an "incompatibility" metric d_Δ measuring their gap; "curvature" observables measure ring-vs-Hamming isometry failure. Content addresses map ring elements to Braille glyphs (6-bit chunks, U+2800 block); XOR/AND/OR/bnot lift to address space, addition does not (identities AA_2…AA_5, AM_2: d_addr = d_H).
- Problem it targets: one algebraic carrier for "bytes as objects", where the carry-free (Boolean) and carry-dependent (ring) structures are both explicit.
- Where: docs `docs/content/concepts/{ring,critical-identity,addressing,observables}.md`; individuals in `spec/src/namespaces/op.rs`.
- Evidence: proof is elementary and correct (VERIFIED by inspection). The "named algebraic identities" are ontology individuals with `lhs/rhs/forAll`; "those with `universallyValid = true` are derivable from axioms; the remainder are verifiable by exhaustive enumeration at Q0" (overview.md) — DOC-CLAIM; no Lean theorem proves them (MECH-01 audit).
- Baseline: none.
- Status: live (as vocabulary).
- Why it matters for R4: this is the UOR origin of the project's habit of pairing a ring view with a Hamming/hypercube view; R4's ternary/Hamming substrate (uor-r4 D32) and its "Hamming sign identity" sit in the same conceptual family, but no R4 code calls the UOR ring operations (grep: no `uor_foundation::…::neg/bnot` use in uor-r4 crates).
- What went wrong: see MECH-01(a) overclaim on universality.

### MECH-uor-core-03: The resolution pipeline (PRISM) and `PrismModel` / `run_route`
- Aliases: PRISM = "Polymorphic Resolution and Isometric Symmetry Machine" (docs/content/guides/implementing-prism.md); "Define → Resolve → Certify" (website/content/concepts/prism.md); ψ-pipeline; catamorphism over `Term` (wiki ADR-019, ADR-022).
- What it is: type → query → resolver (dihedral factorization, canonical form, evaluation; iterative refinement until `FreeRank` closes) → partition of R_n into {irreducible, reducible, units, exterior} → observables → certificate → trace. In code, an application declares a `Route` (a const `TermArena` of foundation terms) with the `prism_model!`/`axis!` SDK macros; `PrismModel<'a,H,B,A,INLINE_BYTES,FP_MAX,R,C>::forward` is exactly `run_route::<H,B,A,Self>(input)`, which builds a `Validated<CompileUnit, FinalPhase>`, runs 6 preflight checks (budget solvency, feasibility, package coherence, dispatch coverage, timing) and 7 reduction stages, and returns a sealed `Grounded<Output>`. `FoundationClosed` makes it a compile error to escape the vocabulary. ADR-018/060 thread every capacity (`INLINE_BYTES`, `FP_MAX`, `TR_MAX`) through `HostBounds`.
- Problem it targets: make "this output was produced by a declared, closed route over a typed input" a type-level fact, with a replayable trace.
- Where: uor-framework@c513e31 `foundation/src/pipeline.rs:3432-3520` (trait + run_route docs); CHANGELOG 0.5.0–0.5.2.
- Evidence: VERIFIED-CODE (trait bounds, docs). Inhabitance deciders: 2-SAT (Aspvall–Plass–Tarjan), Horn-SAT (unit propagation), residual catch-all returns an impossibility witness (docs/content/concepts/inhabitance-verdict.md) — the docs explicitly refuse the unrestricted polynomial claim ("would be equivalent to P = NP and is not adopted").
- Status: live in the crate. **In R4:** used by uor-r4's `uor-r4-wasm-router/src/tless_uor.rs` (built by default: `UorTlessModel: PrismModel`, wrapping the Phase-A transformerless prediction path "window → bundle → signature → graded code → deepest-populated-class argmax") and `server.rs`; the `uor-r4-router` `R4Axis` PrismModel (640-byte input, 28-byte output) lives in `src/lib.rs`, which its own header calls "Historical engine on retired core APIs; does not build against the current core (#2345); preserved as evidence … compiled only under the non-default `legacy-engine` feature" (uor-r4@55cbc3b crates/uor-r4-router/src/lib.rs:1-8). VERIFIED-CODE.
- Why kept / dropped: kept as D27's "shared floor"; the router engine that used it was retired with the core API change (#2345).
- Depends on / feeds: MECH-04, MECH-05; uor-r4 Phase-A transformerless engine (uor-r4 group).
- What went wrong: the survey note (03-uor-frameworks.md) called this "the certified routing layer of the served artifact"; on code reading it wraps only the retired/legacy router and the Phase-A transformerless predictor, not the current model lines (inferred from feature gates; confirm with the uor-r4 group).

### MECH-uor-core-04: `Grounded<T>` sealed wrapper and the `Certify<I>` verdict trait
- What it is: `Grounded<'a,T,INLINE_BYTES,FP_MAX=32,Tag=T>` can only be minted by the pipeline or `uor_ground!` (sealed `GroundedShape` supertrait, private fields). It carries a `Validated<GroundingCertificate>`, a static `BindingsTable` (O(log n) lookup), the Witt level, a `unit_address: u128` = **FNV-1a** hash of the compile unit (memoisation only), and the content fingerprint/derivation/trace, all `FP_MAX`-indexed. `Certify<I>` (four façades: TowerCompleteness/IncrementalCompleteness → `LiftChainCertificate`; GroundingAware → `GroundingCertificate`; Inhabitance → `InhabitanceCertificate`) returns `Result<Validated<Cert>, Witness>`; forged outcomes are "structurally impossible" because the certificate/witness types are sealed.
- Problem it targets: make an un-certified value unrepresentable in the type system.
- Where: docs `docs/content/concepts/{grounded-wrapper,certify-trait}.md`; code `foundation/src/enforcement.rs`.
- Evidence: VERIFIED-CODE (doc + struct). Note the guarantee is *type-level provenance inside one Rust program*; it is not a cryptographic attestation across machines.
- Status: live. R4 uses `Grounded` only through MECH-03's tless path.
- What went wrong: nothing observed; the limit (sealing ≠ cross-process proof) is not always stated where downstream docs say "certificate".

### MECH-uor-core-05: Trace replay and `verify_trace` (structural validation + fingerprint passthrough)
- Aliases: `uor_foundation_verify::verify_trace`, `enforcement::replay::certify_from_trace`, TC-05 "replay equivalence".
- What it is: `verify_trace(&trace)` checks only (i) non-empty, (ii) strictly increasing step indices, (iii) contiguity (`max_step+1 == len`), (iv) no zero `ContentAddress` target; it then **copies the trace's stored `ContentFingerprint` and Witt level into a fresh `Certified<GroundingCertificate>`**. "The verifier never invokes a hash function: the fingerprint is *data carried by the Trace*" (uor-framework@c513e31 uor-foundation-verify/src/lib.rs, doc comment; foundation/src/enforcement.rs:19640-19689).
- Problem it targets: a `no_std`, hash-agnostic round-trip `verify_trace(&g.derivation().replay()).certificate() == g.certificate()`.
- Evidence: VERIFIED-CODE. Consequence (inferred, but direct from the code): a replayed certificate proves trace *well-formedness* and fingerprint *equality by construction*; it does not recompute the route, re-hash the input, or detect a forged trace that carries a chosen fingerprint.
- Status: live. **In R4:** `verify_trace` is a dev-dependency of `uor-r4-wasm-router` and is called in exactly one test (crates/uor-r4-wasm-router/src/tless_uor.rs:1882, `.expect("replay verifies")`). Not in any serving path. VERIFIED-CODE.
- What went wrong: "certificate replay" language in R4 planning (survey 03, 00-plan) overstates what is checked. For R4 artefact verification, the real check must be a recomputation (re-hash with uor-addr, re-run the integer forward pass) — inferred recommendation.

### MECH-uor-core-06: Homology / cohomology / sheaf / ψ-pipeline layer (theory-deferred)
- Aliases: Amendments 21–22 (Čech nerve, Betti numbers), Amendment 25 (completeness via IT_7d: χ(N(C)) = n and all β_k = 0), ψ_5 (dualise chain complex) and ψ_6 (compute cohomology), `cohomology:{Sheaf, Stalk, Section, RestrictionMap, CochainComplex, CohomologyGroup, GluingObstruction}`, `deRhamDuality`, `localGlobalPrinciple`.
- What it is: the docs model constraint sets as a Čech nerve; non-trivial β₁ signals cyclic constraint dependencies; H¹ of a constraint sheaf classifies gluing obstructions (local satisfiability that fails globally); iterative refinement is read as "killing cohomology classes".
- Problem it targets: diagnose when resolution will stall.
- Where: docs `docs/content/concepts/{homology,cohomology,sheaf-semantics,homotopy-nerve,quantum-spectral-sequence}.md`, `docs/theory_deferred.md`.
- Evidence: **No computable implementation.** `docs/theory_deferred.md` lists 20 classes "orphan by design": all 7 cohomology classes ("no no_std-fittable chain-complex arithmetic"; "no computable-sheaf formalism"), `monoidal:MonoidalProduct`, `operad:OperadComposition`, 5 `parallel:*`, 6 `stream:*`. A conformance check (`rust/theory_deferred_register`) only verifies the register is complete. VERIFIED-CODE/DOC.
- Status: proposed / never-run (in code). The same vocabulary appears as trivial constants downstream: uor-addr's Lean `euler_char_is_seventy_one : eulerChar = 71 := by decide` — the "Euler characteristic" is the κ-label byte count, and `betti_higher_vanish` is `rfl` (uor-addr@4ce8ebb uor-addr-lean/UorAddr/AlgebraicClosure.lean:46-63).
- Why it matters: R4's holonomy / sheaf / gluing language (Hopf fibration, Cl(0,6) holonomy) has no executable counterpart in the UOR floor; any such claim in R4 must be carried by R4's own maths (inferred).
- What went wrong: topological vocabulary used as labels on counts (inferred from the uor-addr example) risks reading as substantive mathematics.

### 3B. uor-addr: canonicalize-then-hash identity

### MECH-uor-core-07: κ-labels — format-canonical content addresses with pluggable σ-axis hash
- Aliases: "κ-label", "kappa label", `<algorithm>:<lowercase-hex>`, ψ-pipeline (ψ₉ folds the canonical carrier through the hash), σ-axis, `AddressOutcome`.
- What it is: κ(x) = H(canon_F(x)) where canon_F is a published canonical form for format F and H is one of five prism hashers: blake3 (32 B, label 71 B), sha256 (71 B), sha3-256 (73 B), keccak256 (74 B), sha512 (135 B) (uor-addr@4ce8ebb crates/uor-addr/src/hash.rs:1-40). Realizations: JSON (RFC 8785 JCS + in-crate Unicode NFC), CBOR (RFC 8949 §4.2 deterministic), canonical S-expressions (Rivest 1997), XML-C14N 1.1 subset, ASN.1 DER, UOR ring elements (Amendment 43 §2: 4-byte header `UR` + Witt level + reserved, then the datum LE), code-module AST (CCMAS, UOR-native), schema.org Photograph/Article and in-toto Statement v1 (admission predicates over JSON, same label as JSON), storage/signature cost-model variants (ADR-048/049 `TypedCommitment`, same label). Each `address()` runs a `PrismModel` (MECH-03), so it also returns a replayable TC-05 witness. Bindings: C ABI (`uor-addr-c`, Cortex-M4 no-alloc build), WASM Component Model (`uor-addr-wasm`), npm `@uor-foundation/uor-addr`, PyPI `uor-addr`; "the same 71-byte κ-label byte-for-byte" across all.
- Problem it targets: give *equivalent* data the same identity regardless of serialisation, and *distinct* data distinct identities with the hash's collision bound.
- Evidence: README records 361 tests across 22 binaries, 19,074 NFC vectors × 5 identities from UCD 15.1.0, 20 examples (DOC-CLAIM; not rerun). `#![forbid(unsafe_code)]`; ring/sexp/asn1/codemodule are `no_alloc` (DOC-CLAIM, verified by their own thumbv7em build).
- Status: live; v0.4.0 (2026-11-17) on crates.io/npm/PyPI.
- Dates: first commit 2026-05-12; v0.1.0 2026-05-20; v0.2.0 2026-05-24 (composition, prism 0.4); v0.3.0 2026-11-17 (safetensors); v0.4.0 2026-11-17 (BLAKE3 canonical).
- Depends on / feeds: MECH-03/05 via `uor-prism` 0.4.0 (which pulls uor-foundation 0.5.2 from crates.io — the reason uor-r4 needs a `[patch.crates-io]` to keep one type identity, uor-r4@55cbc3b Cargo.toml:53-70, #618).
- **In R4:** uor-r4 uses **v0.2.0** in two copies: git pin `165b51e` (graph-format; router behind `legacy-engine`) and vendored `third_party/uor-addr-0.2.0` (json only) for `uor-r4-core`. Calls are `json::address_blake3` and `cbor::address_blake3` (≈28 sites, κ/CID identity of R4G1 graphs and the TLA transformerless artefact) plus a few `json::address` (which in 0.2.0 was SHA-256). Casey-allard/R4 has none (its `kappaDigest` is a label string, survey 03). VERIFIED-CODE.
- What went wrong: (a) **Lean not checked**: "The Lean package has no default target, so CI's bare `lake build` builds nothing, and `lake build UorAddr` currently fails in `HexEncoding.lean` and `NfcIdempotence.lean`; these theorems are stated, not yet checked by CI" (uor-addr@4ce8ebb VERIFICATION.md:253-256). (b) Doc drift: `cbor/mod.rs` still says SHA-256 is the default σ-projection after 0.4.0 made BLAKE3 canonical; docs/realizations.md still lists "CBOR deterministic encoding" as not yet realized.

### MECH-uor-core-08: BLAKE3 as canonical hash (0.4.0) and the R4 identity-scheme split
- What it is: commit 6d84385 (2026-11-17) "Make BLAKE3 the canonical hash (0.4.0)": every `address()` now mints `blake3:`; `address_sha256` selects SHA-256 explicitly; GGUF/safetensors/ONNX leaves move to BLAKE3 (canonical forms 3/2/4), so "a tensor's leaf is the BLAKE3 of its own bytes, so it equals the tensor's blake3: address and the root a Bao outboard proves ranges against. Labels under the old forms are reproduced with uor-addr 0.3.0." Reason quoted: "The UOR foundation ontology names blake3 the primary u:digestAlgorithm, and Prism, PrismPM, Hologram and the hub all address content as blake3:<64hex>. uor-addr was the exception."
- Problem it targets: one hash across the UOR/Hologram stack, and Bao-verifiable ranged reads of individual tensors.
- Evidence: VERIFIED-LOG (commit message, uor-addr.git 6d84385).
- Status: live.
- **R4 relevance — the identity map is not one scheme** (VERIFIED-CODE unless noted):
  - uor-addr ≥0.4: BLAKE3 over format-canonical form (this mechanism).
  - uor-addr 0.2.0 as used by uor-r4: `address_blake3` = BLAKE3(JCS or CBOR-det) — compatible in algorithm, but `address()` = SHA-256 in 0.2.0, and canonical forms changed across ADR-060/061 (survey 03 "upgrade hazard").
  - uor-matmul weight manifests: `uor-addr-1` = "JCS-RFC8785 + NFC then SHA-256 over the canonical manifest" (uor-matmul@e295635 model/authorities.toml, authority UOR-ADDR-1) — SHA-256, not BLAKE3.
  - uor-r4-object-store (UOROBJ01): "scale || BLAKE2b-96 || payload", BLAKE2b configured for 12 output bytes (uor-r4@55cbc3b crates/uor-r4-object-store/src/record.rs:3; tests/showcase.rs:220-222). **No BLAKE2b exists anywhere in uor-addr.**
  - uor-foundation `Grounded.unit_address`: FNV-1a (memoisation only).
- What went wrong: four hash identities for "the same" artefact family (BLAKE3 κ, SHA-256 manifest κ, BLAKE2b-96 object ids, FNV-1a unit address). A weight file cannot today be checked end-to-end from object store to κ-label without re-hashing (inferred). Survey 05's open question "which one is canonical for R4 artifacts?" stands; the upstream answer is BLAKE3.

### MECH-uor-core-09: Model-weight realizations — GGUF v3, ONNX IR, safetensors as a flat Merkle skeleton (ADR-060)
- What it is: no canonical form exists in the GGUF/ONNX/safetensors specs, so uor-addr defines one: a **flat Merkle skeleton** — header + metadata KVs sorted by key bytes + tensor infos sorted by name bytes with recomputed canonical offsets, with every variable-length leaf (tensor data, array payloads, long strings) replaced by its 32-byte streamed BLAKE3 digest; κ = H(skeleton). Skeleton size scales with tensor/KV counts, never with model size; tensor bytes stream through the hash with bounded memory. ONNX: opsets sorted by (domain, version), nodes in Kahn-topological order with lexicographic `(name, op_type, domain, outputs…, canonical_node_digest)` tie-break (fixes for empty-name ties, 2026-06-20). safetensors: invariant to header key order, JSON whitespace/escapes, header padding and buffer tensor order. A tensor has the same leaf in GGUF and safetensors if the bytes match.
- Problem it targets: identity of model weights independent of container layout; per-tensor verification from a ranged read of any copy.
- Where: uor-addr@4ce8ebb crates/uor-addr/src/{gguf,onnx,safetensors}/mod.rs (module docs); commits 40b5b3a (GGUF v3 + ONNX IR v13, 2026-05-22), df6d97a (V&V against real external models + streaming), a8cc098 (safetensors, 2026-11-17).
- Evidence: VERIFIED-CODE (docs/structure); tests against real models DOC-CLAIM. Lean statements `wire_format_round_trip` (GGUF), `topological_canonical_unique`, `external_data_dereference_total` (ONNX) are stated but not CI-checked (MECH-07a).
- Status: live (0.4.0). **Not used by R4**: uor-r4 addresses R4G1 graphs via JSON/CBOR only; its served weights (`.uor-lut`, ternary/integer packs) have no κ-label path; the studio's "download and host" flow has no κ check (survey 03 gap 2, consistent with grep).
- Why it matters for R4 (inferred): this is the ready-made answer to "identity of weights/artifacts" — a safetensors/GGUF export of R4 weights gets a BLAKE3 skeleton κ and per-tensor Bao-checkable leaves, usable in browser via `uor-addr-wasm`/npm.

### MECH-uor-core-10: κ-label composition — "five categorical operations on the Atlas image inside E₈" (ADR-061)
- What it is: operations that mint a κ-label for a composite of operand κ-labels, named after the exceptional Lie groups: CS-G2 commutative product = lex-min-first concatenation; CS-F4 ± mirror = bitwise-complement lex-min; CS-E6 2-class 8:1 partition = `first_byte mod 9` degree tag; CS-E7 S₄-orbit (24 elements) = quarter-permutation lex-min; CS-E8 identity = identity on canonical bytes. Same σ-axis for operands and result (CA-3). (uor-addr@4ce8ebb crates/uor-addr/src/composition/mod.rs.)
- Problem it targets: content-address compositions (bundles, manifests) order-invariantly.
- Evidence: VERIFIED-CODE. The byte disciplines are simple symmetric normal forms (sorting, complement, a mod-9 tag); the group names refer to the UOR "Atlas inside E₈" framing (ADR-059/061 on the framework wiki, not in the slice) and are not computed with any Lie-theoretic structure (inferred).
- Status: live (since v0.2.0, 2026-05-24); not used by R4 (uor-r4 #625 decided "if r4 ever wants uor-addr composition on κ it calls uor-addr directly at our pinned rev").
- What went wrong: naming risk — "E8/F4/G2" here are labels for byte-level equivalence relations, unrelated to R4's E8 = H4 ⊕ φH4 lattice geometry (inferred; worth stating plainly in the thesis to avoid conflation).

### 3C. uor-matmul: exact accumulation over coded operands

### MECH-uor-core-11: "Decode the code, accumulate exactly, encode once" — exact GEMM with unreachable overflow
- Aliases: uor-matmul v0.1.0; "one answer, many factorizations"; six hard constraints C1–C6; CD-* byte-identity gates.
- What it is: a weight tier is a codec d : Code → Alphabet(B); C = Σ_p a_ip · d(c_pj) is accumulated exactly in an accumulator whose width is a compile-time function of the element type and the *declared* `MAX_K_BITS` (i8 → i128 (79 worst-case bits), i16/i32 → i128, i64 → `Limbs<3>` (192 bits)), then encoded once (`Wrapping` reproduces any w-bit classical accumulator byte-for-byte because Z → Z/2ʷ is a ring homomorphism; `Saturating` gives the mathematical value). The only errors are `Nonconformant` and `OutputAliasesItself`. Facade: `slice::gemm{,_ex}`, `gemm_float{,_ex}`, `raw::{s,d}gemm` (matrixmultiply-signature), strided `MatView`, `gemm_auto`; the unoptimised reference traversal `uor_matmul_gemm::gemm` (R6) is kept callable. Kernels: portable, AVX2, AVX-512 VNNI, NEON(+dotprod), **WASM SIMD128** (`i32x4_dot_i16x8` pairs two k-steps per i32 lane; uor-matmul@e295635 crates/uor-matmul-kernels/src/isa/wasm.rs, 1,382 lines). One level of sub-cubic (Strassen-type) recursion on integers returns the naive bytes (CD-21).
- Problem it targets: deterministic, substrate-independent, overflow-free integer (and float) products — the arithmetic an integer-served model needs to be reproducible across hosts and wasm.
- Where: README.md, ARCHITECTURE.md, ANALYSIS.md, MEASUREMENT-LOG.md, VERIFICATION.md, `model/*.toml` (single source of constants/claims), `crates/uor-matmul-{core,codec,kernels,gemm}`.
- Evidence (all `open` in the repo's own ledger; DOC-CLAIM here, not rerun): pre-Atlas integer sweep on a 2-core AVX2 runner — i8 n=1024 **37.7 Gmac/s vs matrixmultiply f32 43.3** (1.1× behind); i32 n=1024 29.1 vs ndarray 0.21 (139×) and nalgebra 4.58 (6.3×); i8 1024×1024×1 37.5 vs ndarray 3.24; latency at n=1 22.5 ns (i8) vs ndarray 60 ns (M4 Max). Sub-cubic recursion at 4096³: +56% over its lane, fitted exponent 2.87 ± 0.01. "Collapse" traversal (charges per distinct row of A): 715 Gmac/s at 4096×512×512 with one distinct row (structured data; 17.8× own packed, 1350× ndarray). README.md "Performance".
- Baseline: matrixmultiply, ndarray, nalgebra (named oracles; integer oracles "have no integer BLAS").
- Status: live library; **not in R4's shipped graph** (below).
- Dates: initial commit 2026-07-24 (devcontainer "Categorical X"); 133 commits in July, 55 in August; Nov–Dec only CI/governance/docs. v0.1.0 tag.
- **In R4:** uor-r4 #622 (Casey, 2026-08-11) "uor-matmul is matrix multiplication reverse-engineered *for* the transformerless architecture … it is the library this project wants to use for the mechanisms that need it"; #621 one-owner decision "uor-matmul owns exact matmul/accumulation for r4; prism-tensor not adopted". Actual use: dev-dependency `uor-matmul-core@b13c984` of `uor-r4-graph-cli` for tropical parity (#627), and the teacher harness `uor-r4-model-source` ("Llama/shared projections use the pinned exact `uor-matmul` owner"), both later **removed from the workspace by D29** (legacy-crate repair 19 Oct 2026; uor-r4@55cbc3b Cargo.toml:84-87; crates/uor-r4-graph-cli/Cargo.toml:39-40). Survives only as a provenance field `uor_matmul: UorMatmulProvenance` in `uor-r4-wasm-router/src/release_bundle_packager.rs:84`. VERIFIED-CODE + VERIFIED-LOG.
- Why dropped (in R4): CHARTER §3.3 / D25 / D30 "No dense matrix multiplication or GEMM anywhere … including wrappers and hand loops"; D29 "No banned mechanism in any compiled or loaded module". Since D97 (owner, 7 Dec 2026) training-only modules may use float matmul — which reopens a lawful *training-side* role for an exact, deterministic GEMM (inferred; no decision record yet).
- What went wrong: the repo's own adversarial review found 8 defects reachable from public API, "six of the eight were invisible to a gate that claimed the ground" — incl. NEON i16 reading wrong rows, the tabulated driver leaving 896/1024 cells wrong, `gemm_float` dividing by zero at k=0, and **"`CB-05` — 'the two wasm configurations agree' — was asserted by a `cargo build`"**: the CI job ran neither the kernels nor the driver crate, so no SIMD128 line was executed (ANALYSIS.md §"What an adversarial review found", ~l.1099-1160). All fixed with planted-defect checks. Root cause (stated): gates that compiled rather than ran.

### MECH-uor-core-12: Tabulated codebook path — the product as a table read (no multiply in the column loop)
- What it is: for codebook-coded weights w[p][j] ∈ Code (block size Bk), build T[i][p][c] = Σ_{t<Bk} A[i, p·Bk+t]·decode(c, t) once per row/block, then C[i][j] = Σ_p T[i][p][index_of(w[p][j])]. The column loop is **one table read + one add per codeword** (covering Bk weights), with no multiply — asserted by an operation census and by reading the emitted instructions (CU-06). Exact only because accumulation is exact ("Tabulation is available only to an exact library": a float T[c] would carry rounding reused n times). Density: one 256-bit add covers 8·Bk products — 64 products/instruction at `Book<256,8>` vs 32 for `vpdpbusd`. Index residency: E8 at 0.125 bytes per decoded weight; `Book` (16-wide) at 0.0625. Column/row "collapse" degeneracy traversals charge per distinct row/column.
- Problem it targets: inference on quantised (codebook / VQ / ternary) weights at the cost of indexing rather than multiplying — the "decode-shaped" m=1 case of LLM serving.
- Evidence (DOC-CLAIM, `open`): `Book<256,8>`, one AVX2 core (EPYC 7763, no VNNI), table vs own packed AVX2 on *already decoded* weights, Gmac/s: 64×1024×4096 **63.9 vs 24.9 (2.6×)**; 64×1024×16384 57.3 vs 24.0; 64×4096×4096 48.9 vs 14.4 (3.4×); 256×1024×4096 52.0 vs 33.6 (1.6×); 17×1032×1021 31.0 vs 13.8; **1×1024×4096 8.4 vs 1.1 (7.2×)**; break-even losses e.g. 1000×512×512 39.0 vs 39.8. E8 codebook census: 16× fewer multiplies, 5.3× fewer operations than dense at n=4096. Committed run: benchmark-reports/31519209588/{REPORT.md,REPORT.pdf,index.html} with raw Criterion estimates.
- Baseline: the library's own packed AVX2 tile path over pre-decoded weights.
- Status: live; not used by R4.
- R4 relevance (inferred): the T-table build multiplies activations by decoded code entries; for Sign/Ternary codecs those products are ±a (add/sub) and for the E8 table (entries in {0, ±16, ±32}, below) they are shifts — so a ternary/E8 table path could be multiply-free end to end, which is the shape CHARTER §3.3 (D97 reading: "a served layer with weights in {-1,0,1}, run as XOR/popcount or integer add and subtract with no multiply-accumulate GEMM, is not a matmul") permits. No decision record covers it (open question).

### MECH-uor-core-13: (max,+) tropical semiring with argmax witnesses (`Trop<E>`, `gemm_selected`)
- What it is: the semiring is carried by the element type: `Trop<E>` = E ∪ {−∞}, ⊗ = widening integer add, ⊕ = max (one compare). The accumulator has **no depth term** (Trop<i8>: 10 bits at any k, CA-04) because max does not grow with the reduction. −∞ is both pad and mask (CK-17); the absorbing law performs no arithmetic (CT-08). `Trop` is deliberately not `IntegerElement` (excludes sub-cubic recursion and `beta·C`) and not `Kernelized`, so it runs only on the reference traversal and packed (max,+) sequences (CB-13), not through `gemm_auto`. `gemm_selected` writes the argmax index beside the value with the smallest-index tie-break (D-6), byte-identical across two mechanisms (CD-24/25). README framing: "where a transformer's selection lives once the softmax is gone."
- Problem it targets: exact, squash-free selection/top-1 and shortest/longest-path composition with a proof-carrying witness.
- Evidence: VERIFIED-CODE (README + uor-r4 #622 source audit of `uor-matmul-core/src/tropical.rs`: "`⊗` = `Trop::mac`: `acc.offer(x as i128 + y as i128)` … `⊕` … one comparison … No multiply, divide, remainder, or float anywhere on the path").
- **Measured in R4 — NEGATIVE** (uor-r4 #626, run 2026-08-12, pre-registered; harness PR #627, max-plus fold parity-pinned to `uor_matmul_core::dot_tropical_ref`): tropical multi-hop route composition over the compiled forward-transition graph, 500k fixture, 5,000 held-out: NULL (root) 8.5701 bits/token, top-1 0.0620 (reproduces #457 floor 8.5635/0.0620); 1-hop tropical 14.5113 / 0.0044; 2-hop 14.5171 / 0.0044; deranged 16.9093 / 0.0044. Gate (+0.02 top-1, bits not worse) failed; "1H−NULL = −0.0576 top-1 / +5.94 bits — the E_f seat carries no route-composable token signal at ANY hop count on this cover"; transition graph "dominated by region self-transitions". Registered `tropical-route-dormant`. VERIFIED-LOG (archive/history/github-archive-2026-10-15/markdown/0626-*.md).
- Status: live in uor-matmul; in R4 **abandoned (dormant)** as a routing mechanism; kernel reimplemented in R4 runtime source (route (a): "so the P-4 scan keeps full authority"; uor-matmul dev-dep only).
- What went wrong: the mechanism worked (witnesses at every position) but the signal it composed did not exist: the deployed scorer's transition offset was token-independent and argmax-neutral (stated in crates/uor-r4-graph-cli/tests/tropical_2hop_626.rs:1-20). Root cause: the compiled transition graph, not the semiring.

### MECH-uor-core-14: E8 lattice codebook (256 × 8 × i8) and κ-manifest weight identity
- What it is: `E8_I8: [[i8; 8]; 256]`, 2,048 bytes of flash-resident data: E8 scaled by 32 (integer coordinates ±32, half-integer coset ±16), sorted by norm, truncated to the 256 shortest; code 0 = origin so zero-padded code streams decode to zero. Self-test `e8_is_the_lattice_it_claims` re-derives the lattice property. Explicitly **not** a quality claim (N3: "measured per (model, codebook) and reported `open`"). **Shell census (computed here from the source table): 1 origin + 240 norm-2 roots + 15 of the 2,160 norm-4 vectors** — i.e. the table is the full root shell plus 15 vectors chosen by sort order from the next shell, so it is not Weyl-group invariant (VERIFIED-CODE by script; symmetry consequence inferred). κ-manifest (`codec/src/kappa.rs`): an artefact's identity is the κ of its canonical manifest (bulk arrays by digest), so a tier transcode is a visibly different artefact with a provably identical decoded stream (CL-MM01 + CK-05); κ computed by `uor-addr-1` = JCS + NFC + **SHA-256**.
- Problem it targets: a canonical, verified 1-byte-per-8-weights codebook (0.125 B/weight) and identity that survives re-encoding.
- R4 relation: uor-r4's #395 E8-256 store measured **recall@10 0.634 vs sign 0.541 at matched 288 bits** (quoted in #622). #622 item 3 (2026-08-12): "no table swap (nearest-point quantizer vs static codebook — different objects); standing decision recorded: any future static E8-256 store adopts `uor_matmul_codec::e8` as canonical, with a κ re-pin record." R4's later geometry fixes E8 = H4 ⊕ φH4 (CHARTER §3.1) — a different coordinate realisation from this D8 ∪ (D8+½) table (inferred; the uor-r4/geometry group should reconcile).
- Status: live in uor-matmul; not used by R4.
- Open questions: why 15 norm-4 vectors rather than a symmetric 256 (e.g. 240 roots + 16 chosen by orbit)? Has any per-model codebook quality been measured (N3 says open)?

### MECH-uor-core-15: Floats as codes — the pure-UOR float "Atlas" path (NAF Laurent words, correctly rounded)
- What it is: an IEEE value is a code naming a dyadic rational; it is decoded into the unique non-adjacent-form Laurent word in Z[X,X⁻¹]/(X−2), sign read as the "Atlas modality involution", accumulated in a complete accumulator spanning the full product exponent range, and rounded once. Results are the correctly-rounded value of the exact sum: schedule-, tile- and substrate-independent, therefore deliberately **not** bit-identical to BLAS/matrixmultiply (N1). The optimised embedding projects into balanced signed octets (the signed-i8 lookup alphabet) and contracts equal-grade Laurent diagonals by lookup and addition.
- Evidence: DOC-CLAIM. Historical pure-UOR f32 Atlas route (2026-08-06): 0.0160 ± 0.0099 Gproduct/s on the few-grades 32³ case vs 0.0003 for the exact reference and **8.609 ± 1.775 for matrixmultiply** (≈540× slower); f64 0.0062 vs 6.242. Current one-frame implementation: f32 one-grade 1.089 ± 0.313 µs; full finite range 221.9 ± 23.9 µs; f64 full range 554.3 ± 63.8 µs (CG-21, `open`). A fitted route selector (CG-16) was **rejected**: two same-key holdouts gave opposite outcomes (0.1821 ± 0.0397 vs 2.9348 ± 0.3215 table/decline), and CS-10 forbids value-inspection routing.
- Status: live but slow; superseded designs "float placement" and "placement bridge" are recorded as historical (ANALYSIS.md §1642, §1732).
- R4 relevance: none at serve time (R4 serving is integer). The "UOR Atlas" here is a float-encoding device; its relation to the UTQC "Atlas" and to TF1 is by citation only (MECH-16).

### MECH-uor-core-16: Honesty ledger (`some-true` / `build` / `open`) and the external authorities TF1, UorMatMul.lean, UTQC
- What it is: every claim carries one level — `some-true` (reproduced from an authority, "**Not established here**"), `build` (constructed and validated against an oracle; "not a proof"), `open` (measured, "never asserted"); `CONFORMANCE.md` is generated from `model/ledger.toml`; meta-gate CM-03 fails the build if a `some-true` claim names an authority without a row in `model/authorities.toml`. The same three-level discipline appears in UOR-Atlas-UTQC, uor-r4 (`model/ledger.toml`, "cd-space-dormant pattern") and is adopted by the "UTQC method" constraint C2.
- Evidence: `model/ledger.toml` has **24 rows: 21 `some-true`, 3 `open`, 0 `build`** (VERIFIED-CODE by count). The `some-true` authorities:
  - **UorMatMul.lean** (CL-MM01 codec invariance, CL-MM02 `scalar_eq_block`, CL-MM03 `transcode_decode`, CL-MM04 bound theorems with W8A8 = (B,cap)=(127, 2³¹−1)) — "upstream", `checksum = "none"`. **NOT FOUND**: no file named UorMatMul* exists in any of the 38 checkouts under /home/user/src/full/wt (find/grep 2026-12-13); not in the UOR-Atlas-UTQC tree as rendered by GitHub (WebFetch 2026-12-13).
  - **TF1 "Formalization of the Transformer over the UOR Atlas"** (clauses A4, D1, D6, S3, S17, S20, G5 here; uor-r4 issues cite D-1, D-4, S-9…S-13, S-20, e.g. "the spectral operator M gives a canonical 4-block decomposition of the carrier — global (dim 1), modality (T−1), context (O−1), interaction ((T−1)(O−1))", uor-r4 #458) — **document NOT FOUND** in any checkout or in UTQC; cited by clause ID in uor-r4 issues #457/#458/#462/#464 and in `crates/uor-r4-graph-certify/tests/estimation_ladder.rs`.
  - **UOR Atlas: UTQC** = github.com/afflom/UOR-Atlas-UTQC ("A parametric, BDD-driven, V&V-gated realization of the Holospaces Universal Topological Quantum Computer"; crates tqc-model/-core/-atlas/-mtc/-algorithms/-compiler/-substrate/-vv/-conformance; density refuted on the 2-dim SU(2) block, established on PU(22) and PU(576), the latter "partly on cited classical lemmas"; dedup metrics "engineering measurements, not a proven quantum advantage"; it cites "the F1 Lean formalization of the UOR Atlas" as an external oracle) — FOUND (public, WebFetch stored copy 2026-10-23), not in the slice or checkouts; GitHub API access is not enabled for this session. uor-r4 #625 decided "port the discipline, not the crates" (atlas v0.1.3 = upstream HEAD 2026-07-19).
  - UOR-R4-OPKERNEL: uor-matmul cites uor-r4's own `crates/uor-r4-core/src/transformerless/runtime.rs` `OpKernel` ("there is no multiplication method and no multiplication field") as the authority for CU-06 — **circular provenance**: uor-r4 cites uor-matmul as the exact-arithmetic owner and uor-matmul cites uor-r4 as the no-multiply authority.
- Status: live discipline.
- What went wrong: the 21 "proved upstream" claims rest on artefacts that cannot be located; a reader cannot discharge them. The ledger honestly says "Not established here", but downstream summaries (survey notes) read them as proved (inferred).

### 3D. Certified models and Lean programmes

### MECH-uor-core-17: Certified integer CNN — MNIST as one LexLean model (mnist)
- What it is: the ONNX Model Zoo `mnist-12-int8.onnx` (uint8 activations, zero point 0, int8 weights, int32 biases, ~6,000 parameters) written once in LexLean (`src/Mnist/*.lex.tex`, language 1.2); parameters are SHA-256-content-addressed artefacts whose decoded values the kernel ties to their bytes; requantisation is exact integer arithmetic clamp((acc + bias)·M + 2³¹ + Z·2³² quot 2³², 0, 255), M = round(s_in·s_w/s_out·2³²) per channel; every loop is a `list_fold` (no indexing, no recursion); the root admits only `allocation` and `overflow` effects. `lexlean production build` emits a dependency-free safe Rust crate `run(Bytes) -> R<Result<u64,(bool,bool)>>` plus attestation and certificates A (source→calculus), B (calculus→crate), E (composition); `verify-artifact` replays without source, Lean or network.
- Problem it targets: a served integer model whose deployed bytes are provably the specified computation.
- Evidence: kernel-checked forward pass **on test image 0 only** (all layers, `classifyRows image0 = 7`) and the universal contract `IsImage b → IsDigit (MnistNet b)` (postcondition y ≤ 9 — weak, follows from argmax over 10 codes). "Not established, and said so: that the accumulators never overflow is not a theorem." Lean audit (stripped): 3 files, 199 theorems, 0 sorry/axiom; 29,374 `rfl` (decided image-0 computation). Measured (MN-05, gated): returns onnxruntime 1.29.0 int8's class on **10,000/10,000** test images (98.92%, 108 errors); output codes identical on 99.95% (5 images differ by 1 code, fixed-point vs float32 requantisation). Time: **8.7 ms/image vs 66 µs onnxruntime int8 (≈132×)**, fp32 ORT 61 µs. Rendering study: certified crate 27.8 ms → 4.8 ms after five mechanical rewrites (clone/Rc/closure overhead; checked arithmetic only 5–8% of instructions); arithmetic floor 0.74 ms; scalar loop ~1 ms. (mnist@515f75f README.md; docs/evidence/head-to-head.md; docs/evidence/rendering.md.) VERIFIED-CODE for structure; numbers DOC-CLAIM (gated by cargo test per README).
- Baseline: onnxruntime 1.29.0 CPU EP, one thread, fp32 and int8.
- Status: live (2026-10-13/14, 28 commits; 15 open issues; waits on LexLean #84/#99 and PrismPM reconciliation).
- R4 relevance: the template for certifying one integer serving path (survey 00-plan); R4 does not use it. It shows the cost structure: certification is cheap in arithmetic, expensive in rendering, and per-input forward-pass proofs do not scale beyond one image.
- What went wrong: certificate B "exhausted the pinned Lean's default heartbeats twice, each time blaming a valid certificate" (README "Gates"); LexLean pin is a PR head (#99), not a release.

### MECH-uor-core-18: f1 — the 𝔽₁-square intersection-theory programme toward RH (Lean, choice-free)
- Aliases: "F1Square", `UOR.Bridge.F1Square`, `F1SquareStatus`, T1–T5 verification ladder, Li criterion λₙ > 0, "the crux".
- What it is: an explicitly **open** research programme (author Alex Flom, 1,640 of 1,644 commits; v0.2.0→v0.21.0 Jun–Aug 2026): build Spec ℤ ×_{𝔽₁} Spec ℤ with an intersection pairing satisfying a Hodge index theorem, whose negative-definiteness is RH (by analogy with Weil's proof over function fields). The Lean proof layer (no Mathlib, no `sorry`, `#print axioms` gate allowing only {propext, Quot.sound}) builds: the function-field Hodge mechanism, the characteristic-1 (max-plus) base, Bowen–Lanford cycle counts, exact ℚ, a from-scratch `ring` tactic, Bishop constructive ℝ and ℂ, Cauchy completeness, e/exp/log/sin/cos, ζ(s) for integer s ≥ 2 as an exact-bounded object, γ₂ ≥ −0.02, the Hodge-index dictionary ⟨Cₙ,Cₙ⟩ = −2λₙ, and v0.21.0 "the UOR Atlas formalized as facets of one {T,O}-object" which "localizes the crux to the prime–archimedean coupling sign"; post-v0.21 proves α(2) < 0 (the archimedean multiplier is pointwise indefinite — the obstruction to single-place positivity).
- Characteristic-1 content-address (docs/characteristic_1_constructions.md §1–§5): for a weighted digraph W over ℝ_max = (ℝ∪{−∞}, max, +), the Kleene star W* = I ⊕ W ⊕ W^{⊗2} ⊕ … is idempotent; **tropical content address κ(W) = sorted multiset of finite off-diagonal entries of W***, permutation-invariant (R3); cycle-mean spectrum = tropical eigenvalues (Karp); primitive cycles = "tropical primes" with Bowen–Lanford Euler product 1/det(I − tB) (R5); **zero-temperature bridge lim_{β→∞} (1/β) log ρ(e^{βW}) = max cycle mean** (R7: −2.462 at β=1, −2.5000 from β=5); headline: κ and the spectrum are independent, decidably (R9–R11).
- Evidence: Lean audit (stripped): **773 files, 185,666 code lines, 8,809 `theorem`, 39 `example`, 0 `sorry`, 0 `axiom` declarations, 0 `admit`, 0 `native_decide`; 14,959 `decide`, 5,372 `omega`** (VERIFIED-CODE, leanaudit.py; stage0's raw 753 `sorry`/62 `axiom` are comment hits like "no `sorry`" and "axiom-clean"). The crux is encoded `universallyValid := none` and never asserted. Unproved inputs appear as named hypotheses/"honest interfaces" (Bombieri–Lagarias, Weil explicit formula, `HilbertPolyaSpec` "STATED EQUATIONS ONLY"), not axioms — so a theorem count includes conditional results and finite decided checks (`LiPositive = ⋀ all finite truncations, so no decide is a proof`).
- Problem it targets: RH (not an R4 problem). UOR relevance: the "UOR Atlas" and tropical κ appear here; UTQC cites "the F1 Lean formalization of the UOR Atlas" as an oracle.
- Status: live/open; README says v0.22.0 is "the final planned release … pursued to exhaustion until the crux closes or the work is published."
- R4 relevance (inferred): (1) R7 is the exact mathematical statement behind "replace softmax by max": log-Σ-exp at inverse temperature β → max as β → ∞, i.e. R4's no-softmax selection and uor-matmul's (max,+) are the β = ∞ limit of the softmax transformer; (2) f1 is a *different* RH effort from Casey's own topological-proof thread (memory: areas/riemann-topological-proof) — do not conflate.
- What went wrong: nothing hidden; the programme states the crux open. Theorem counts overstate progress toward RH if read raw (inferred).

### MECH-uor-core-19: WASM-GEMM-GNAF — Lean mechanisation targeting global optimality of a committed WASM GEMM binary (UOR-GNAF)
- Aliases: UOR-GNAF = "UOR Global Non-Adjacent Form" v1 draft 0.2 (2026-08-11, `authority/UOR-GNAF-v1-draft.2.md`, 677 KB, SHA-256 5c34…200a); claim WGG-GO-1.
- What it is: accumulate typed content, operations, warrants and cost facts into an exact versioned state space, and extract a transformation "certified as globally optimal over a complete declared universe when the required existence and coverage obligations are discharged". Here: a WebAssembly Core (wg-3.0, vendored, 374 files) GEMM binary, cost = weight-one sum over **36 charged coordinates** (`SPEC.md` §9), "**not a claim about physical latency on any engine or processor**".
- Evidence: CONFORMANCE.md "297 Lean modules, 183,053 lines, 6,561 proved theorems" (DOC); my audit: 299 files, 7,427 `theorem` decls, 0 sorry/axiom/admit decls (VERIFIED-CODE). Proved: finite-argmin existence under explicit nonemptiness/decidability, `coordinate_le_score`, `encode_decode_roundtrip` for amended-Core modules, `costed_run_iff_plain_run`, Atlas closure lemmas. **Terminal answer `WorkloadIncomplete`**: release-universe coverage (UV-001/LB-001), nonemptiness (GO-006), byte identification (GO-007), full Core closure (WS-001), all four arithmetic modes (BI-002, only modular-u32 covered) are open; `just vv` intentionally fails. Three declarations reach `Classical.choice` and are "uncredited". (afflom/WASM-GEMM-GNAF@917306f README.md.)
- Status: never closed (17 commits, 2026-08-11…16, then dormant).
- R4 relevance: none in code; uor-r4's source audit lists it as a scoped external reference that "explicitly reports `WorkloadIncomplete`" (uor-r4 archive/integration/uor-source-audit.md:81). Shows the cost of proving optimality of even one GEMM kernel.

### MECH-uor-core-20: UORust — Cargo workspace → source-linked Prism/LexLean model ("route, admit, or refuse")
- What it is: a CLI reading Cargo metadata, lockfile, source syntax and (dev) MIR; routes each Rust fact through `model/routes.toml` (shared by the Rust router and `app/src/Routes.lex.tex`; e.g. `UR-R12 error-enum → LexLean.inductive → behavior`) into a multi-facet Prism project (architecture, design, feature, behavior, security, quality, release); unsupported facts are refused visibly; `uorust check` detects drift; `frontier.toml` is a lift register keyed by "the κ of its question (crate path and normalized tokens)".
- Evidence: self-applied honesty report: **569 of 2,230 product functions lifted; 1,166 residue, 232 foreign, 263 effect** (UORust@ce49d41 frontier.toml header); lift-verdicts: 63 `proved`, 39 `refused`. 1,539 commits in four weeks (Claude 899, Kevin Knapp 401, bot 209); 62 plan/audit files in docs/plans (remediation plans audited up to v13). v0.4.0 tagged; Windows release broken (#85); Lean 4.32.1 projection pin incompatible with prism-code 0.11.x's 4.32.2 (#84). DOC/VERIFIED-CODE.
- Status: live tooling; **not used by R4**.
- R4 relevance (inferred): would give uor-r4's 37-crate workspace a drift-checked architecture model and a mechanical record of `unsafe`/FFI/banned forms; complements uor-r4's grep ratchets (D23/D25).

### MECH-uor-core-21: prism-devrel — coverage-checked developer documentation as a Prism model
- What it is: extension facet `Foundation.DevRel.V1` declares a pinned subject model, learning resources (Diátaxis types, journey stages) and covers; Lean checks `catalogCovered` (every facet record covered, DR-01) and refusal of uncovered records/undeclared resources (DR-02). Subjects: UORust, Rule 30, Verdant Resonance, Foundry, itself. Publishes Pages, `llms.txt`/`llms-full.txt`, and a "one prompt → whole Prism app" builder (DMN 1.5 tables, XACML 3.0, UML 2.5.1 state machines). `examples/utqc-row-honesty.prompt.json` is one example app.
- Evidence: DOC-CLAIM ("registered obligations, not a new execution result", README). 193 commits Nov–Dec 2026 (Claude 99, bot 71).
- Status: live; not used by R4.

### 3E. Public face

### MECH-uor-core-22: uor.foundation and /llms.txt (fetched 2026-12-13)
- What it is: "UOR gives each digital object an identity computed from its content. Prism is the open SDK for building formally verified, self-verifying AI applications on it." Entry: `npx prism-code@latest init`; `prism-code` CLI with Lean and LexLean as WebAssembly (local checks); optional hosted lexlean MCP verifier at mcp.uor.foundation (uploads `src/`; drafts unlisted not private); local mode via a ~5.5 GB SDK image; agent "Q" at q.uor.foundation/ask; Prism SDK v0.4. Blog list: Prism SDK v0.4, LexLean v0.4, serialization-invariant integrity (with MIT Project NANDA), "the uor-foundation v0.3.1 Rust crate", GitHub removal statement. Home page: "Build, ship and run self-verifying AI applications that just work. From edge to cloud, and beyond."
- Evidence: VERIFIED (WebFetch of https://uor.foundation/ and /llms.txt, 2026-12-13).
- R4 relevance: the site names no R4, model inference, matmul, Atlas or E8; the crate version it advertises (0.3.1) is three minor versions behind the 0.5.2 R4 pins.

## 4. Results table

| # | Metric | Value | Baseline | Line / object | Date | Source | Evidence |
|---|---|---|---|---|---|---|---|
| R1 | Conformance checks | 546 passed, 0 warn, 0 failed | — | uor-foundation 0.5.2 | 2026-05-23 | uor-framework CHANGELOG.md:21 | DOC-CLAIM |
| R2 | Lean decls (stripped) | 0 theorem, 11 example, 3,556 def, 481 structure; 0 sorry/axiom | — | uor-framework lean4/ | 2026-12-13 | leanaudit.py | VERIFIED-CODE |
| R3 | Tests | 361 passed / 22 binaries; 19,074 NFC vectors × 5 | — | uor-addr | recorded baseline | uor-addr README | DOC-CLAIM |
| R4 | Lean decls (stripped) | 69 theorem, 1 axiom (`nfc_is_idempotent`), 0 sorry; **not built by CI, `lake build UorAddr` fails in 2 files** | — | uor-addr-lean | 2026-12-10 | VERIFICATION.md:253-256; leanaudit.py | VERIFIED-CODE |
| R5 | Table vs packed, Gmac/s | 63.9 vs 24.9 (2.6×) at 64×1024×4096; 8.4 vs 1.1 (7.2×) at 1×1024×4096; 48.9 vs 14.4 at 64×4096×4096; 39.0 vs 39.8 at 1000×512×512 | own packed AVX2 on pre-decoded weights | uor-matmul `Book<256,8>`, EPYC 7763 1 core | 2026 (run 31519209588) | README; benchmark-reports/31519209588 | DOC-CLAIM (`open`) |
| R6 | Integer GEMM, Gmac/s | i8 n=1024 37.7; i32 29.1 | matrixmultiply f32 43.3; ndarray 0.21; nalgebra 4.58 | uor-matmul pre-Atlas | 2026-07/08 | README "Performance" | DOC-CLAIM (`open`) |
| R7 | Latency n=1 | 22.5 ns (i8) | ndarray 60 ns (M4 Max) | uor-matmul | 2026 | README | DOC-CLAIM |
| R8 | Collapse traversal | 715 Gmac/s at 4096×512×512, 1 distinct row (17.8× own packed, 1350× ndarray); 4% cost when no repeats | own packed; ndarray | uor-matmul structured data | 2026 | README | DOC-CLAIM |
| R9 | Sub-cubic recursion | +56% at 4096³; exponent 2.87 ± 0.01 | own lane | uor-matmul integers | 2026 | README | DOC-CLAIM |
| R10 | E8 table census | 16× fewer multiplies, 5.3× fewer ops at n=4096; 0.125 B/weight | dense traversal | uor-matmul E8 codec | 2026 | README | DOC-CLAIM |
| R11 | f32 pure-UOR Atlas route | 0.0160 ± 0.0099 Gproduct/s (32³) | matrixmultiply 8.609 ± 1.775; exact ref 0.0003 | uor-matmul (historical) | 2026-08-06 | README | DOC-CLAIM |
| R12 | f32/f64 current | f32 one-grade 1.089 ± 0.313 µs; full range 221.9 ± 23.9 µs; f64 554.3 ± 63.8 µs | — | uor-matmul CG-21 | 2026 | README / MEASUREMENT-LOG | DOC-CLAIM |
| R13 | Route-selector fit CG-16 | rejected: same-key holdouts 0.1821 ± 0.0397 vs 2.9348 ± 0.3215 | value-blind default | uor-matmul | 2026 | README | DOC-CLAIM |
| R14 | Adversarial review | 8 defects reachable from public API; 6 invisible to gates (e.g. 896/1024 cells wrong; 246/250 selections None) | — | uor-matmul | 2026-07/08 | ANALYSIS.md ~l.1099 | DOC-CLAIM |
| R15 | Honesty ledger | 24 rows: 21 some-true, 3 open, 0 build | — | uor-matmul model/ledger.toml | 2026-12-13 | count | VERIFIED-CODE |
| R16 | E8 codebook shells | 1 + 240 (norm 2) + 15 (norm 4), scale ×32 | full shells 1/240/2160 | uor-matmul e8.rs | 2026-12-13 | script over source | VERIFIED-CODE |
| R17 | Tropical 1H/2H routing | bits/token 14.5113 / 14.5171, top-1 0.0044 / 0.0044 → NEGATIVE | NULL root 8.5701 / 0.0620; deranged 16.9093 | uor-r4 #626 (uor-matmul semantics) | 2026-08-12 | uor-r4 archive …/0626-*.md | VERIFIED-LOG |
| R18 | E8-256 store vs sign | recall@10 0.634 vs 0.541 at 288 bits | sign codes | uor-r4 #395 (quoted in #622) | 2026-08 | uor-r4 archive …/0622-*.md | DOC-CLAIM (secondary) |
| R19 | MNIST agreement | 10,000/10,000 class match with ORT int8; 98.92% acc (108 errors); codes identical 99.95% | ORT 1.29.0 int8 98.92%, fp32 98.90% | mnist LexLean package | 2026-10 | head-to-head.md | DOC-CLAIM (gated MN-05) |
| R20 | MNIST latency | 8.7 ms/image (7.7 ms after LexLean #87) | ORT int8 66 µs; fp32 61 µs | mnist | 2026-10 | head-to-head.md; rendering.md | DOC-CLAIM |
| R21 | MNIST rendering | 27.8 → 4.8 ms after 5 rewrites; arithmetic floor 0.74 ms; checked arithmetic 5–8% of instrs | certified crate | mnist | 2026-10 | rendering.md | DOC-CLAIM |
| R22 | f1 Lean (stripped) | 773 files, 185,666 lines, 8,809 theorem, 0 sorry/axiom/native_decide | — | f1 | 2026-12-13 | leanaudit.py | VERIFIED-CODE |
| R23 | f1 constants | γ₂ ≥ −0.02; α(2) < 0; zero-temp limit −2.462 (β=1) → −2.5000 (β≥5) | — | f1 | 2026-07/08 | README; characteristic_1_constructions.md | DOC-CLAIM (Lean-checked per repo) |
| R24 | GNAF Lean | 297 modules, 183,053 lines, 6,561 proved theorems (doc); 7,427 theorem decls (stripped); terminal `WorkloadIncomplete` | — | WASM-GEMM-GNAF | 2026-08-16 | CONFORMANCE.md; README | VERIFIED-CODE/DOC |
| R25 | UORust lift | 569/2,230 product functions lifted; 1,166 residue, 232 foreign, 263 effect; verdicts 63 proved / 39 refused | — | UORust self-model | 2026-12-09 | frontier.toml; lift-verdicts.toml | VERIFIED-CODE |

## 5. Decisions and pivots

| Date | Decision | Reason (quoted) | Source |
|---|---|---|---|
| 2026-03-17 | uor-framework version reset v7.0.0 → v0.1.0 | none recorded in the slice | uor-framework.git tags |
| 2026-05-22/23 | ADR-060 source-polymorphic carriers; ADR-018 fingerprint width `FP_MAX` threaded everywhere (0.5.0–0.5.2) | "foundation 0.5.1 pinned the entire resolver/pipeline tower to `Hasher<32>` … a `Sha512Hasher: Hasher<64>` … could not be selected at all" | CHANGELOG.md 0.5.2 |
| 2026-05-23 | uor-framework relicensed Apache-2.0 → MIT at 51c0138 (the commit uor-r4 pins) | — | survey 03; Cargo.toml pin |
| 2026-08-11 | uor-matmul is R4's library "for the mechanisms that need it" (Casey) | "uor-matmul is matrix multiplication reverse-engineered *for* the transformerless architecture" | uor-r4 #622 |
| 2026-08-12 | One owner for exact matmul: uor-matmul; prism-tensor not adopted | "no_std/zero-alloc, the codec-tier system … κ-manifest artifact identity, and the tropical semiring path" | uor-r4 #621 via #622 comment |
| 2026-08-12 | Tropical kernel implemented in R4 runtime source; uor-matmul dev-dep only | "so the P-4 scan keeps full authority" | uor-r4 #622 item 1 |
| 2026-08-12 | No E8 table swap; any future static E8-256 store adopts `uor_matmul_codec::e8` | "nearest-point quantizer vs static codebook — different objects" | uor-r4 #622 item 3 |
| 2026-08-12 | Tropical multi-hop routing → dormant | pre-registered gate failed (R17) | uor-r4 #626 |
| 2026-07/08 | Port UTQC's discipline, not its crates | "tqc-substrate … drags holospaces + six hologram-* git dependencies" | uor-r4 #625 |
| 2026-10-19 | D29 legacy-crate repair removes uor-r4-model-source and the uor-matmul family from the workspace | D29 "No banned mechanism in any compiled or loaded module" | uor-r4 Cargo.toml:84-87; DECISIONS.md D29 |
| 2026-11-17 | uor-addr: BLAKE3 is canonical (0.4.0); safetensors realization (0.3.0) | "uor-addr was the exception" | uor-addr.git 6d84385, a8cc098 |
| 2026-12-07 | D97: training-only code may use float matmul; served ternary {-1,0,1} XOR/popcount layers are not matmul | "published ternary language models train this way" | uor-r4 CHARTER §3.3, §3.14 |
| D27 (date in uor-r4) | Rust first, uor-foundation ecosystem as shared floor | — | uor-r4 DECISIONS.md D27 |

## 6. What went wrong

1. **Verification that does not verify (stated in code, consequence inferred).** `verify_trace` validates trace shape and copies the stored fingerprint into a certificate. It never hashes or recomputes. R4-side prose about "certified routing" and "certificate replay" overstates this, and R4 runs it in only one test (MECH-05).
2. **Proofs cited but absent.** uor-matmul's 21 `some-true` claims rest on `UorMatMul.lean` and TF1; neither is in any checkout. TF1 is cited by clause IDs in uor-r4 issues, but the document was never located. UTQC exists (afflom/UOR-Atlas-UTQC) but is outside the checkouts. Provenance is also circular: uor-matmul cites uor-r4's `OpKernel` as its no-multiply authority (MECH-16).
3. **Lean stated but not built.** uor-addr's 69 theorems are not CI-checked, and `lake build UorAddr` fails (MECH-07). Most of them are formatting facts about the label, not facts about hashing or canonicalisation.
4. **Gates that compiled instead of ran.** uor-matmul's WASM agreement gate CB-05 was a `cargo build`. Six of eight API-reachable defects were invisible to gates that claimed to cover them. The repo states the root cause and fixed it with planted-defect checks (MECH-11).
5. **Mechanism fine, signal absent.** Tropical route composition worked and kept witnesses at every position. But the compiled transition graph carried no token signal: it was dominated by self-transitions, and the deployed transition term was argmax-neutral. The result was 5.94 bits worse than the unigram floor (MECH-13). Root cause per the source: the compiled graph, not the semiring.
6. **Identity fragmentation (inferred).** The same artefact family is identified four ways: BLAKE3 κ (uor-addr ≥0.4, and 0.2.0 `address_blake3`), SHA-256 manifest κ (uor-matmul's `uor-addr-1`), BLAKE2b-96 (UOROBJ01 object store) and FNV-1a (Grounded unit address). uor-r4 is pinned to uor-addr 0.2.0. Upgrading changes the API and possibly the labels (MECH-08).
7. **Vocabulary inflation (inferred).**
   - "Universal computation" from the dihedral group is false as stated (MECH-01).
   - Cohomology and sheaf classes have no computable implementation (MECH-06).
   - "Euler characteristic = 71" counts label bytes.
   - E6/E7/E8/F4/G2 κ-composition operations are simple byte normal forms (MECH-10).
   - Each is honestly marked somewhere, but the names invite readers to treat them as substantive mathematics.
8. **Exact but slow.** Certified MNIST runs 132× slower than ORT; the cause is rendering, not arithmetic. The pure-UOR f32 path ran about 540× slower than matrixmultiply (R11). Exactness and certification have so far been bought with performance.
9. **Adopted, then excluded.** uor-matmul was R4's declared exact-arithmetic owner on 12 Aug and was out of the graph by 19 Oct under D29. No decision record covers whether its multiply-free table path or (max,+) is lawful under CHARTER §3.3, and D97 has since changed the ground (open question).

## 7. Links to other groups

- **uor-r4 group:** `tless_uor.rs` PrismModel (MECH-03); uor-addr 0.2.0 κ for R4G1/TLA (MECH-07); tropical #626 (MECH-13); E8-256 store #395 (MECH-14); model-source teacher and D29 (MECH-11); `OpKernel` cited by uor-matmul (MECH-16); UOROBJ01 BLAKE2b-96 (MECH-08); CHARTER §3.3/D94/D97.
- **SpiralCore / networking group:** object store identity versus uor-addr BLAKE3 (MECH-08). SpiralCore's E8/H4 geometry is not uor-matmul's D8∪(D8+½) table (MECH-14).
- **lexlean / prismpm / foundry group:** mnist depends on LexLean language 1.2 (pin at #99 head) and PrismPM; UORust and prism-devrel are Prism models; `prism-code` WASM verifier (MECH-22).
- **Hologram group:** BLAKE3 everywhere "Prism, PrismPM, Hologram and the hub" (MECH-08); UTQC's `tqc-substrate` uses holospaces/hologram (MECH-16).
- **afflom infra group (verdant-engine, VerdantUI):** survey 04 says verdant-engine builds on uor-matmul semirings (exact Laurent, tropical, Q15). That is the live downstream consumer of MECH-11..15.
- **Geometry / Hopf concepts (Stage 4):** f1's zero-temperature bridge (MECH-18) is the formal link from softmax attention to max/argmax selection. It sits alongside uor-matmul's (max,+) witnesses (MECH-13) and R4's no-squash rule.

## 8. Glossary additions

| Term | Definition | First use (source) |
|---|---|---|
| κ-label | `<alg>:<lowercase hex>` hash of a format-canonical form; 71 bytes for blake3/sha256 | uor-addr README / hash.rs |
| σ-axis | the selected hash function of a κ-label (sha256, blake3, sha3-256, keccak256, sha512) | uor-addr src/hash.rs |
| ψ-pipeline / ψ₉ | uor-addr's resolver chain; ψ₉ folds the canonical carrier through the σ-axis | uor-addr ARCHITECTURE.md |
| Witt level (W8, W16 …) | the n in Z/2ⁿZ; W8 = byte ring | uor-framework overview.md |
| critical identity | neg(bnot(x)) = succ(x) | uor-framework concepts/critical-identity.md |
| PRISM | Polymorphic Resolution and Isometric Symmetry Machine; Define → Resolve → Certify | uor-framework guides/implementing-prism.md |
| `Grounded<T>` | sealed wrapper only the pipeline can mint; carries certificate, bindings, fingerprint, trace | concepts/grounded-wrapper.md |
| HostBounds | trait carrying every capacity bound (INLINE_BYTES, FP_MAX, TR_MAX) per ADR-018/060 | uor-foundation-verify lib.rs |
| theory-deferred (Path-4) | ontology classes with no computable impl by design | docs/theory_deferred.md |
| flat Merkle skeleton | ADR-060 canonical form of GGUF/ONNX/safetensors with BLAKE3 leaves per tensor | uor-addr gguf/mod.rs |
| CS-G2…CS-E8 | κ-label composition operations named after exceptional groups | uor-addr composition/mod.rs |
| honesty ledger: some-true / build / open | cited-not-established / built-and-oracle-checked / measured-never-asserted | uor-matmul README |
| table path / tabulation | T[i][p][c] partial sums, C = Σ table reads; no multiply in column loop | uor-matmul README |
| `Trop<E>` / TropAcc | (max,+) element type and accumulator; argmax witness via `gemm_selected` | uor-matmul README |
| UOR Atlas (uor-matmul sense) | NAF Laurent-word encoding of IEEE floats in Z[X,X⁻¹]/(X−2) | uor-matmul README "Floats are codes" |
| UTQC | Universal Topological Quantum Computer (Holospaces); afflom/UOR-Atlas-UTQC | uor-matmul authorities.toml |
| TF1 | "Formalization of the Transformer over the UOR Atlas" (not located) | uor-matmul authorities.toml |
| UOR-GNAF | UOR Global Non-Adjacent Form: certified-optimal extraction over a sealed universe | WASM-GEMM-GNAF authority/ |
| `WorkloadIncomplete` | GNAF's required answer when the argmin proof is not closed | WASM-GEMM-GNAF README |
| tropical content address κ(W) (f1 sense) | sorted multiset of finite off-diagonal entries of the Kleene star W* | f1 docs/characteristic_1_constructions.md §1 |
| zero-temperature bridge | lim_{β→∞} (1/β) log ρ(e^{βW}) = max cycle mean | same, §4 (R7) |
| lift register / frontier | UORust's per-function record of what lifted to LexLean | UORust frontier.toml |

## 9. Coverage table (docs-index.tsv slice: 404 files)

| Repo / folder | Indexed | Read fully | Skimmed | Sampled | Not read | Notes |
|---|---|---|---|---|---|---|
| uor-framework root (README, CHANGELOG, CLAUDE, AGENTS, governance) | 13 | 1 (README) | 3 (CHANGELOG headings + 0.5.2 entry; CLAUDE counts; theory_deferred) | — | 9 | governance/boilerplate files (CODE_OF_CONDUCT, SECURITY, MAINTAINERS…) not read: no mechanism content |
| uor-framework docs/content/concepts + guides | 44 | 12 (overview, content-addressing, addressing, canonical-form, grounded-wrapper, certify-trait, critical-identity, inhabitance, evaluation, cohomology, sheaf-semantics, implementing-prism, observables) | — | — | 31 | remaining concept pages are generated-vocabulary explanations of the same ontology; sampled set covers every layer named in the brief |
| uor-framework docs/orphan-closure, conformance/standards, website/content, crate READMEs | 43 | 2 (theory_deferred, website prism.md) | — | — | 41 | orphan-closure = codegen classification plans; standards = W3C/RDF conformance notes; website = duplicates of concepts |
| uor-addr | 24 | 2 (README, docs/realizations.md) | 2 (VERIFICATION.md §2.6/§Lean; module docs of hash/gguf/onnx/safetensors/cbor/composition — code docs) | — | 20 | ARCHITECTURE/CONFORMANCE/STANDARDS/ANALYSIS not read in full (time); binding READMEs not read |
| uor-matmul | 23 | 2 (README, model/authorities.toml) | 2 (ANALYSIS.md headings + adversarial-review section; MEASUREMENT-LOG headings) | — | 19 | ARCHITECTURE, CONFORMANCE (generated from ledger, counted instead), VERIFICATION, VALIDATION, REPORT.{md,html,pdf} not read (numbers taken from README, which cites them) |
| UORust | 155 | 0 | 2 (README to Architecture; frontier.toml header) | 1 (docs/plans listing) | 152 | 62 docs/plans are agent remediation plans/audits; 30 vendored crate docs under crates/uorust; 6 prism-factory/certified (5.3 MB generated); app/src .lex.tex model — not mechanism-bearing for R4 |
| prism-devrel | 54 | 0 | 1 (README head) | — | 53 | 26 app/src .lex.tex (2.2 MB model source); builder assets; low R4 relevance |
| mnist | 20 | 3 (README, head-to-head, rendering) | — | — | 17 | 11 .lex.tex model sources (Image0 1.3 MB is the decided forward pass); template contract files |
| f1 | 17 | 1 (README) | 1 (characteristic_1_constructions.md §0–§4) | 2 (outlines of f1_square_intersection_theory.md, missing_object_over_Q.md) | 13 | CHANGELOG 657 KB and ROADMAP 47 KB not read; governance files |
| WASM-GEMM-GNAF | 10 | 1 (README) | 1 (UOR-GNAF authority abstract + outline) | 1 (CONFORMANCE inventory line) | 7 | SPEC.md 190 KB, CERTIFICATION.md 22 KB not read in full |
| uor.foundation, /llms.txt | 2 pages | 2 | — | — | — | WebFetch 2026-12-13; /llms-full.txt not fetched |
| **Total** | **404 (+2 web)** | **≈26** | **≈15** | **≈5** | **≈358** | Lean corpora (uor-framework, uor-addr, mnist, f1, GNAF) were audited entirely by script; R4 usage claims were checked by grep over uor-r4 crates and manifests rather than via docs |

## 10. Open questions for Casey

1. **TF1, `UorMatMul.lean`, UTQC.** uor-matmul's 21 `some-true` claims and uor-r4 issues #457–#464 cite TF1 by clause. Where is the TF1 document, and does `UorMatMul.lean` exist (private repo, Drive, unwritten)? Should the thesis treat these claims as unproved?
2. **uor-matmul under D97.** Is a ternary/Sign or E8 table path (table read + add; table build by add/sub/shift only) a lawful *served* kernel under CHARTER §3.3's D97 reading? Is uor-matmul's exact GEMM wanted for *training-only* code, where D97 now allows float matmul?
3. **Canonical artefact identity.** Should R4 adopt uor-addr ≥0.4 BLAKE3 (with safetensors/GGUF skeletons and per-tensor Bao leaves) as the one identity for weights, retiring BLAKE2b-96 (UOROBJ01) and SHA-256 (`uor-addr-1`) labels? May existing R4G1/TLA κ-labels be re-pinned?
4. **What "certified" means for R4.** Given that `verify_trace` does not recompute, should R4's certificate story rest on recomputation (re-hash plus integer forward-pass replay, mnist-style) rather than on UOR trace replay?
5. **E8 realisations.** uor-matmul's codebook is D8 ∪ (D8+½) scaled by 32 (240 roots plus 15 norm-4 vectors). R4's geometry fixes E8 = H4 ⊕ φH4. Which is canonical for R4 codebooks, and why 15 extra vectors rather than an orbit?
6. **Authorship and ownership.** None of the slice repos has commits from you; they are Alex Flom's, Ari's and Kevin Knapp's (UORust/prism-devrel mostly agent-written). Should the thesis present them as the UOR Foundation's floor, distinct from your R4 research line?
7. **f1 versus your RH work.** Is f1 (Flom's 𝔽₁-square programme) related to your topological-RH thread, or kept separate?
8. **UORust over uor-r4.** Should UORust be run (read-only) over uor-r4 to get a drift-checked architecture model for the thesis?
