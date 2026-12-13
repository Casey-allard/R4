# Chapter: The UOR ecosystem, from first principles, and R4's place in it

*Stage 4 concept chapter `uor-ecosystem`. Primary inputs: Stage 3 `ledger-ecosystem.md` (cited as [L-ECOSYSTEM-NN], its results rows as [E-n] and its re-checks as [C-n]), `ledger-routing.md` ([L-ROUTING-NN]), Stage 1 `uor-core`, `prism-lexlean`, `infra`, `spiralcore`, `hologram-research`, `r4`, `uor-r4-code` ([MECH-…]). Repository heads: Casey-allard/R4 @7252cc3, UOR-Foundation/uor-r4 @55cbc3b24, Casey-allard/lexlean-r4 @fee82f8a. Lines marked "checked 13 Dec" were re-opened in the checkouts for this chapter. Figure data: `/mnt/project-files/r4-program/stage4/data/uor-ecosystem-*.csv`.*

## Reading guide

R4 is the product line of a larger system. Around it sit roughly twenty repositories from the UOR Foundation, Alex Flom's `afflom` infrastructure repos and Hologram Technologies. Together they are meant to supply four things a browser-native model needs and cannot supply for itself: a name for every object that does not depend on where it is stored, a way to check claims about those objects without trusting their author, arithmetic that gives the same bytes on every machine, and a way to move and run objects without a central server.

This chapter explains each layer from first principles, says what works, and states from manifests what R4 actually uses. The short answer: in code, UOR gives R4 a naming convention (κ-labels) and a proof discipline (honesty levels, kernel-checked claims, planted-defect gates). It does not yet give R4 its arithmetic, its routing, its weight identity or its distribution. Each of those was adopted or proposed, and then dropped, pinned at an old version, or left unwired [L-ECOSYSTEM §3].

## 1. The problem the ecosystem addresses

Casey's product goal is a model that runs in a browser tab on consumer hardware, with integer serving and no dependence on a server [MECH-r4-23; owner framing, Dec 2026]. That goal moves several responsibilities from the operator of a data centre to the page itself:

1. **Identity.** The page must know which bytes it is running; a URL names a location, not content.
2. **Verification.** A reader must be able to check "this output came from these weights by this computation" without trusting the builder.
3. **Reproducible arithmetic.** If the same computation gives different bytes on x86, ARM and WebAssembly, neither identity of outputs nor verification by recomputation is possible.
4. **Distribution and execution.** Weights and tools must arrive, survive missing pieces, and run in a sandbox, without a central service.

UOR, "Universal Object Reference", is the UOR Foundation's answer to the first two and part of the other two. It began independently of Casey: Alex Flom's first commit to `uor-framework` is dated 16 February 2026 [L-ECOSYSTEM §3.2]. The first UOR code in Casey's repositories arrived on 23 May 2026, as a pull request from `afflom` into `prime-router` adding UOR attestation, multihash and canonical JSON [L-ECOSYSTEM §3.2; L-ROUTING-16]. On 9–10 June the Python prime router was rebuilt in Rust as `uor-r4`, with the commit messages "Integrate official uor-addr" and "Rebase project under official UOR framework and Prism model standards" [L-ECOSYSTEM §3.2]. On 13 October decision D27 made "the uor-foundation ecosystem the shared floor" [L-ECOSYSTEM-01; uor-r4 `docs/integration/DECISIONS.md:152`].

## 2. First principles

### 2.1 The byte ring and its two involutions

UOR's vocabulary is built over the ring R_n = ℤ/2ⁿℤ (for bytes, n = 8). Two maps are distinguished:

- neg(x) = −x mod 2ⁿ, the additive inverse;
- bnot(x) = 2ⁿ − 1 − x, which on the binary representation is the bitwise complement (XOR with all ones).

Both are involutions. Their composite is the successor: neg(bnot(x)) = −(2ⁿ − 1 − x) = x + 1 − 2ⁿ ≡ x + 1. UOR calls this the *critical identity* [L-ECOSYSTEM-02].

The strongest correct reading is geometric. Draw the 2ⁿ residues on a circle. neg is the reflection through the axis that passes through 0 and 2ⁿ⁻¹; bnot is the reflection through the axis that passes between 2ⁿ⁻¹ − 1 and 2ⁿ⁻¹. Two reflections whose axes meet at half a step compose to a rotation by one step. The group they generate is therefore the dihedral group of the 2ⁿ-gon, of order 2ⁿ⁺¹, whose elements are exactly the affine maps x ↦ ±x + c. The Stage 3 re-check enumerated this for n = 8: the critical identity holds on all 256 elements and the generated group has order 512 [C12].

The identity ties two structures on the same bytes together: the additive one carries, the Boolean one (bnot, XOR, AND, OR on the hypercube {0,1}ⁿ) does not, and a carry-free complement followed by negation is the carrying successor. Hence UOR's three metrics: ring distance, Hamming distance and their gap [L-ECOSYSTEM-02].

Two claims need correcting. UOR documentation states that "any computable function on R_n is expressible in neg, bnot" [uor-framework `docs/content/concepts/critical-identity.md`]. The group closure shows otherwise: compositions of neg and bnot give 512 affine maps, not all 256²⁵⁶ functions [L-ECOSYSTEM-02, verdict contradicted]. And no R4, uor-r4 or lexlean-r4 code calls a UOR ring operation; the ring is used in stitch's replayable jobs and in hologram-compute's Q0 tables [L-ECOSYSTEM-02]. The link to R4 is conceptual: the habit of pairing a ring view with a Hamming view reappears in R4's ternary XOR/popcount serving, but it was rebuilt, not imported. Figure F4 draws the dihedral picture.

### 2.2 Content addressing: κ(x) = H(canon_F(x))

A universal object reference names an object by what it is. For a format F, choose a published canonical form canon_F that maps every equivalent serialisation to the same bytes (RFC 8785 JSON with Unicode NFC, deterministic CBOR, a Merkle skeleton of a GGUF file, and so on). Hash those bytes with a collision-resistant function H and print the result with its algorithm name. This is the κ-label of `uor-addr` [L-ECOSYSTEM-05]:

- `blake3:` or `sha256:` followed by 64 hex digits (71 bytes); `sha3-256:` (73), `keccak256:` (74), `sha512:` (135). The lengths were re-derived by arithmetic [C10].
- Two properties carry the weight. Equal content gives an equal name whatever the serialisation or host, because canon_F absorbs the differences. Unequal content gives unequal names up to the collision bound of H.
- `uor-addr` implements realizations from JSON and CBOR to ASN.1 and three model formats, with C, WebAssembly, npm and PyPI bindings [L-ECOSYSTEM-05].

For model weights the canonical form is a **flat Merkle skeleton**: the header and metadata key–value pairs sorted by key, tensor descriptors sorted by name with recomputed canonical offsets, and every variable-length leaf replaced by its streamed 32-byte BLAKE3 hash; κ is the hash of that skeleton [L-ECOSYSTEM-07]. The skeleton grows with the number of tensors, not the size of the model. A tensor whose bytes are equal has the same leaf in GGUF and safetensors, and since `uor-addr` 0.4.0 (17 November 2026) each leaf is itself a `blake3:` address and a Bao root, so a browser can verify a ranged read of one tensor without downloading the file [L-ECOSYSTEM-07; C7]. Figure F5 draws it.

The idea is sound and is the one UOR idea that every infrastructure repository shares [L-ECOSYSTEM-05, lesson]. The practice is fragmented. Across the artefacts R4's lines touch, at least five naming functions coexist [L-ECOSYSTEM-06; C20]:

| Scheme | Construction | Who mints it |
|---|---|---|
| BLAKE3 κ | blake3 over a uor-addr canonical form | uor-addr ≥0.4, LexLean, prism-code, Foundry, Containers, Hologram/holohub, lexlean-r4's κ store |
| SHA-256, in three framings | plain bytes; domain tag ‖ length ‖ bytes; canonical-JSON manifest | `UORLUT01` file check, SpiralCore object-v1, stitch Prism id, mvm workload address, uor-matmul manifests |
| BLAKE2b-96 | node ids in a ternary Merkle tree | the `UOROBJ01` object store |
| FNV-1a | 64-bit hash of a compile unit | `Grounded.unit_address` (memoisation only) |
| FNV/Murmur 64-bit | `"kappa:" + canonicalHex64(seed, parts)` | Casey-allard/R4 `src/engine/telemetry.ts:122-136` |

The last row matters most for R4. Its `kappaDigest`, and the `uor://r4/…` labels its fact store mints, are 64-bit non-cryptographic hashes of text, not uor-addr κ-labels [L-ECOSYSTEM-06; L-ROUTING-28]. In R4 today "κ" is a display label.

### 2.3 What "verified" means: four different things

The ecosystem uses the words "certificate", "certified" and "proved" for four different guarantees. Keeping them apart is the main conceptual task of this chapter.

**(i) Type-level provenance.** `uor-foundation`'s PRISM pipeline lets an application declare a `Route`, a constant arena of vocabulary terms. `PrismModel::forward` is exactly `run_route`: six preflight checks, seven reduction stages, and a sealed `Grounded<Output>` carrying a certificate and a trace [L-ECOSYSTEM-03; uor-framework `foundation/src/pipeline.rs:3432-3520`]. Inside one Rust program a `Grounded` value can only come from the route; it is provenance within a process, not an attestation across machines [L-ECOSYSTEM-03].

**(ii) Replay certificates.** `uor_foundation_verify::verify_trace(&trace)` checks that the trace is non-empty, that step indices are strictly increasing and contiguous, and that no target address is zero; then it copies the trace's stored fingerprint and Witt level into a fresh certificate. Its source says so: "The verifier does not invoke any hash function; it copies the fingerprint through unchanged" [L-ECOSYSTEM-04; C1]. The Stage 3 re-check found that `Trace::try_from_events` is public and accepts a caller-chosen fingerprint, and that the doc-hidden but public `__test_helpers::trace_event` constructs events. A downstream crate can therefore build a well-formed trace with any fingerprint and `verify_trace` will certify it [C3]. The documentation's "forged outcomes are structurally impossible" holds for the sealed `Certify` façades, not for certificates obtained through `verify_trace` [L-ECOSYSTEM §6 X2]. Figure F6 draws both lanes.

**(iii) Kernel-checked proof with translation validation.** LexLean compiles a closed-lexicon LaTeX source into Lean 4 with no author-written axioms, `sorry` or `native_decide`, checks it with Lean's kernel under a pinned toolchain, and extracts named definitions through Lean's compiler front end into Rust. Each extracted root carries kernel-checked translation-validation certificates (A, B, E); the printer and `rustc` are outside the chain [L-ECOSYSTEM-14]. prism-code runs LexLean's front end and Lean's kernel as WebAssembly inside a page, so a reader's browser can re-judge a proof in tens to hundreds of milliseconds per project [L-ECOSYSTEM-14; L-ECOSYSTEM-16]. This is the strongest form of verification in the ecosystem. Its limit is cost when used by evaluation: lexlean-r4 proved BLAKE3 in pure Lean naturals for 18 of 35 test vectors, the 1,025-byte case taking 89.92 s, and its conformance gate stopped running the Lean kernel on 3 November 2026 [E7; L-ECOSYSTEM-14]. Certified MNIST agrees with onnxruntime on 10,000 of 10,000 images, but the kernel-checked forward pass covers image 0 only, at about 132× the runtime cost [E5; L-ECOSYSTEM-17].

**(iv) Honesty ledgers.** Every claim carries one level: `some-true` (reproduced from an authority, "not established here"), `build` (constructed and checked against an oracle, "not a proof"), or `open` (measured, never asserted) [L-ECOSYSTEM-13]. uor-r4 adopted this discipline, and on 5 December 2026 `uor/template-contract/2`, which adds a scenario per claim, named Lean theorems for `build` claims and planted defects [L-ECOSYSTEM-30]. The ledger fails only where its authority column points at files nobody can open: 21 of uor-matmul's 24 claims are `some-true` against `UorMatMul.lean` and "TF1", neither of which exists in any of the 38 checkouts [E6; L-ECOSYSTEM-13].

The lesson the Stage 3 ledger draws is the right one: verification must recompute. A certificate that copies a fingerprint is bookkeeping; a check that re-hashes the input with uor-addr or re-runs the integer forward pass is evidence [L-ECOSYSTEM-04, lesson].

## 3. The layers, one by one

Each layer below is described in four parts: its purpose, what exists and works, what R4 uses (from the dependency census in [L-ECOSYSTEM §3.3], which reads manifests, vendored directories and provenance files, not prose), and the gap between vision and code. "R4" here means the three codebases that will be merged: Casey-allard/R4 (the new Studio and native trainer), UOR-Foundation/uor-r4, and Casey-allard/lexlean-r4. Figure F1 places every component on one map; Figure F2 gives the matrix.

### 3.1 Vocabulary: uor-framework

**Purpose.** One machine-checkable name space for objects, transforms and verification artefacts across Rust, Lean and RDF.

**What exists.** An OWL ontology of 34 namespaces, 471 classes and 3,559 individuals, layered Kernel → Bridge (resolvers, partitions, proofs, traces, certificates) → User, generated into 452 Rust traits, Lean 4 structures, JSON-LD and SHACL; crate `uor-foundation` 0.5.2 [L-ECOSYSTEM-01]. The generated Lean has no theorems, and about twenty topological classes have no computable implementation [L-ECOSYSTEM-01].

**What R4 uses.** uor-r4 pins `uor-foundation` at git revision 51c0138 and uses only the pipeline surface (`PrismModel`, `Grounded`, `verify_trace`) in two crates: the historical router, behind a non-default `legacy-engine` feature, and the Phase-A transformerless predictor `tless_uor.rs` [L-ECOSYSTEM-03; MECH-uor-r4-code-23]. lexlean-r4 names the ontology in 14 code files without a manifest entry. Casey-allard/R4 has no reference to the crate [L-ECOSYSTEM §3.3].

**Gap.** D27 called the ecosystem "the shared floor". In code the floor is the pipeline types, used on paths that were later retired. No current model line (M1, the lut-stack, Butterfly V4, D97 ternary, Hopf-MoE, Q31, or R4 native) mints a `Grounded` value [L-ECOSYSTEM-03, verdict partly]. An ontology is a contract about names; none of its algebra reached a model [L-ECOSYSTEM-01, lesson].

### 3.2 Identity: uor-addr and κ

**Purpose.** Equivalent data receives one identity across serialisations, hosts and languages (§2.2).

**What exists and works.** uor-addr 0.4.0: BLAKE3 canonical, GGUF/ONNX/safetensors realizations with per-tensor Bao leaves, cross-language bindings, 361 reported tests [L-ECOSYSTEM-05, DOC-CLAIM]. tinylabs' `mvm` independently pins twelve published fixtures [L-ECOSYSTEM-05]. The Lean statements are "stated, not yet checked by CI"; `lake build UorAddr` fails [C8].

**What R4 uses.** uor-r4 uses uor-addr **0.2.0** twice, as a git pin and as a vendored copy, for roughly 28 call sites that label R4G1 graphs and transformerless (TLA) artefacts [C4; L-ECOSYSTEM-05]. It also publishes κ pins for operators to an R4-Laboratories registry [MECH-uor-r4-code-23]. lexlean-r4 runs its own BLAKE3/SHA-256 κ store. Casey-allard/R4 uses none; its `kappaDigest` is the 64-bit hash of §2.2.

**Gap.** The ready-made answer to "what is the identity of a weight file?" shipped on 17 November, after uor-r4 had frozen its pin at 0.2.0; Casey-allard/R4, created on 8 December, did not adopt it either [L-ECOSYSTEM-07]. No served R4 weight format (`.uor-lut`, `UORLUT01`, ternary packs, V13 packs) has a κ skeleton; they are checked by SHA-256 or Stitch manifests [L-ECOSYSTEM-07]. Exporting R4 weights once as safetensors or GGUF would give each tensor a κ and a per-tensor proof at no research cost; the Stage 3 ledger calls this "the cheapest real UOR adoption available" [L-ECOSYSTEM-07, lesson].

### 3.3 Certificates and verification: PRISM, LexLean, PrismPM, prism-code

**Purpose.** Make "these deployed bytes are this specified computation, and this output came from that computation" checkable by a reader.

**What exists and works.** The four guarantees of §2.3, of which LexLean's translation validation and prism-code's in-browser kernel are shippable; PrismPM's native SDK is not production-accepted [L-ECOSYSTEM-14]. Two measured facts matter for any integer engine. PrismPM's generated int8 dot product runs at about 0.6 GMAC/s against about 15 for hand-written SIMD128, because overflow checks block vectorisation [E8]. And LexLean's November proposals conclude that a verified inference engine must be integer-only (a software float model costs 30–47 ms per operation to verify), with fast SIMD kernels bound by contract to a small proved scalar reference [L-ECOSYSTEM-14].

**What R4 uses.** lexlean-r4 is built on the LexLean/PrismPM toolchain; it ported the M1 model into LexLean in October and November 2026, mostly proving model slices by closed instance checks (`decide`/`rfl` on fixtures) [L-ECOSYSTEM-14]. The uor-r4 Studio shells out to `npx prism-code@0.11.1` and vendors PrismPM's `.holo` code verbatim [L-ECOSYSTEM §3.3]. `verify_trace` is a dev-dependency of uor-r4 called in one test [C2]. Casey-allard/R4 uses none of it.

**Gap.** "Certified routing layer of the served artefact" was the survey's description of PRISM in R4 [L-ECOSYSTEM §6 X1]; in code it wraps the retired router and a historical predictor, and its replay certificate recomputes nothing [L-ECOSYSTEM-03; L-ECOSYSTEM-04]. lexlean-r4's conformance list later showed 35 of 35 BLAKE3 vectors as proved, but the last run of the Lean kernel shows 18 of 35 [L-ECOSYSTEM §6 X8]. The proof stack works where it proves small things about integer code; it fails where it evaluates whole hashes or whole forward passes inside the kernel [L-ECOSYSTEM-14, lesson].

### 3.4 Exact kernels: uor-matmul, mnist, WASM-GEMM-GNAF

**Purpose.** Arithmetic whose result does not depend on the machine: no overflow, no rounding, the same bytes on every instruction set.

**What exists and works.** uor-matmul (July–August 2026) asks what matrix multiplication becomes when operands are codes. Its answer has three parts [L-ECOSYSTEM-09…12]:

1. *Exact accumulation.* C = Σ_p a_ip·d(c_pj) is accumulated in a register whose width is a compile-time function of element type and declared maximum depth (i8 → i128; i64 → three limbs), then encoded once. Wrapping output is correct for any w-bit target because ℤ → ℤ/2ʷℤ is a ring homomorphism; saturating output gives the true value. Reported throughput for i8 at n = 1,024 is 37.7 Gmac/s against 43.3 for f32 `matrixmultiply` [E3, DOC-CLAIM, ledger level `open`].
2. *The table path.* For codebook weights, precompute T[i][p][c] = Σ_t A[i, p·B+t]·decode(c, t) once per block; then each output is one table read and one add per codeword, with no multiply in the column loop. Reported speed-ups over its own packed path are 7.2× for 1×1024×4096 and 2.6× for 64×1024×4096 [E4]. For ternary codebooks the table entries are ±a; for its E8 table they are {0, ±16, ±32}, which are shifts, so the path can be multiply-free end to end (inferred in [L-ECOSYSTEM-10]).
3. *(max,+) selection.* A tropical semiring with ⊗ = widening integer add and ⊕ = max, which writes the argmax index as a witness. Flom's f1 programme states the limit that connects it to softmax: as inverse temperature β → ∞, (1/β)·log Σ exp(βx) → max x; its R7 example gives −2.462 at β = 1 and −2.5000 from β = 5 [L-ECOSYSTEM-11; L-ECOSYSTEM-18].

An adversarial review found eight API-reachable defects, six invisible to its gates [L-ECOSYSTEM-09]. Its E8 codebook keeps the origin, the 240 roots and the first 15 of 2,160 norm-4 vectors by sort order; those 15 are not closed under negation, so the lattice's symmetry is lost [C11]. mnist certifies one int8 CNN (§2.3); WASM-GEMM-GNAF tried to prove a WASM GEMM optimal and stopped at `WorkloadIncomplete` [L-ECOSYSTEM-17].

**What R4 uses.** Nothing today. uor-matmul was declared R4's "exact matmul/accumulation owner" on 12 August (#621/#622). The same day, a pre-registered test of tropical route composition came back negative: 14.51 bits per token and top-1 0.0044 against a unigram baseline of 8.57 bits and 0.0620 [E1; Figure F7 inset]. On 19 October the D29 repair removed uor-matmul from the workspace under the charter's ban on "dense matrix multiplication or GEMM anywhere … including wrappers"; only a provenance field survives [C5; L-ECOSYSTEM-09].

**Gap.** A library written for the transformerless architecture was banned by that architecture's charter two months later, because the ban named a mechanism ("matmul") rather than what a layer computes [L-ECOSYSTEM-09, lesson]. The tropical result is a statement about the transition graph it was given (dominated by self-transitions), not about the semiring [L-ECOSYSTEM-11]. R4's current serving kernel, ternary bit-planes with AND/popcount [MECH-r4-02], is the same algebra as the table path, rebuilt rather than imported [L-ECOSYSTEM-10]. D97 (7 December) allows float GEMM in training-only code, which reopens a lawful role for an exact integer GEMM as a training-side or teacher-side reference; no decision record says so [L-ECOSYSTEM-09].

### 3.5 Mathematics: the UOR Atlas and f1

**Purpose.** A machine-checked foundation for structures that recur across UOR repositories, chiefly the "96 classes" and the "12288 belt".

**What exists and works.** The UOR Atlas is LexLean's largest proof object: 86 modules and 5,519 declarations, with 0 axioms [L-ECOSYSTEM-15]. It formalises the E8 root system in integer coordinates scaled by 2: 240 roots; 120 classes under x ~ −x; a class graph that is strongly regular with parameters (120, 56, 28, 24); 3,150 D4 blocks; 1,575 frames; 75,600 "AtlasInstances" of 48 classes each; an automorphism group of order 348,364,800 = |W(E8)|/2 with stabiliser 4,608. The Stage 3 re-check reproduced the counts and the orbit–stabiliser identity 75,600 × 4,608 = 348,364,800 [C13; C14]. Formalisation also found false statements in the source document (T48, T57, F8–F11, S43) [L-ECOSYSTEM-15]. f1, Flom's 𝔽₁ programme toward the Riemann hypothesis, has 8,809 theorems and an open crux [L-ECOSYSTEM-18].

**What R4 uses.** No code in R4, uor-r4 or lexlean-r4 uses the Atlas; uor-r4 mentions it in 13 documents [L-ECOSYSTEM-15].

**Gap.** Two clarifications matter for this thesis. First, 12288 = 96·128 = 48·256 and 96 = 4·24 are defined from the parameters (O = 8, T = 3, stride 24, context 128); they are not E8 invariants [L-ECOSYSTEM-15, verdict contradicted for the folklore]. Second, the Atlas has no Hopf or spherical-harmonic content. R4's geometry, S³ → S² Hopf structure, spherical-harmonic memories and H4/600-cell constructions, is a different object, treated in other chapters [L-ECOSYSTEM-15; MECH-r4-04; MECH-r4-05]. The same holds for the "E8" in three places: uor-matmul's D8 ∪ (D8 + ½) table, R4's E8 = H4 ⊕ φH4, and uor-addr's "CS-E8" composition label, which is the identity map on bytes [L-ECOSYSTEM-08; L-ECOSYSTEM-29]. Figure F8 shows the Atlas census beside the codebook shells.

### 3.6 Studio base and policy: Foundry

**Purpose.** A serverless browser app builder in which every capability is gated by a proved policy: chat → a model writes the app and its LexLean rules → the rules are proved in the tab → the app is published as a `.holo` archive [L-ECOSYSTEM-16].

**What exists and works.** The Forge kernel (never report "proved" without a proof; denial wins; no network without a grant). FA-96/97 (1 December): every MCP tool call needs a live, signed, scoped grant. FA-87 (14 November), "Prism R4": a decision function over a request {mode ∈ {compiled, inprism, routed}, engine, weights, route, boundary} that returns one of answer, receipt, ask or refuse by eleven first-match rules, with seven invariants proved [L-ROUTING-33; uor-r4 `web/studio/foundry/studio/tools/foundry-model/r4/PrismR4.lex.tex:9-13, 335`, checked 13 Dec]. What is proved is the decision over Boolean facts; signature checks are host JavaScript, and 312 of Foundry's 436 theorems are reflexivity vectors over small encoded tables [L-ECOSYSTEM-16].

**What R4 uses.** uor-r4's `web/studio/` is Foundry vendored at commit ea917b8, 22 merges behind, before FA-96/97 [L-ECOSYSTEM-16]. Its core links `uor-hologram` 0.12.1 [C18]. Casey-allard/R4 has its own React/Vite and Bun Studio with none of it [MECH-r4-23]. lexlean-r4 mentions Foundry in documents.

**Gap.** The "R4" in "Prism R4" is a route policy, not the R4 model [L-ECOSYSTEM-16]. Casey has said the R4 Studio is the one that will ship [owner framing, 13 Dec]. The parts of Foundry worth carrying into it are the Forge kernel and the FA-96/97 grants; the renderer fork is not [L-ECOSYSTEM-16, lesson].

### 3.7 Execution and networking: stitch, the two MVMs, SpiralCore, the object store, Containers

**Purpose.** Run tools in a sandbox inside the page, and move objects between peers so that a missing piece does not stop a load.

**What exists and works.**

- *stitch* (afflom, forked 9 November) has four separable parts [L-ECOSYSTEM-22]: (a) 2-of-3 XOR custody — an object committed by SHA-256 is split into A, B and P = A ⊕ B, any two reconstruct the third, which is re-hashed before acceptance (24 of 24 objects kept at 1.5× storage versus 0 of 24 for triple mirroring, in simulation [E12]); (b) Ed25519-signed WebRTC signalling, whose own contract of at least 30 live NAT trials is untested; (c) a v86 emulator booting Linux 6.18.7 in 64 MiB; (d) a login-free Prism id.
- *Two unrelated "MVMs"* [L-ECOSYSTEM-24]. tinylabscom/mvm is a native microVM manager (Firecracker on Linux, an HVF backend on macOS) with vsock-only egress, default-deny and uor-addr workload addresses; it never runs in a browser. `uor-r4-mvm` is a deterministic, zero-`unsafe` RV64IMAC interpreter with a Linux syscall layer, a C99 compiler, a POSIX shell, a 64 KB copy-on-write file system, 8 MiB of guest RAM and a 25-million-instruction budget, written in lexlean-r4 and vendored into uor-r4 at lexlean-r4 commit 288e2677 [C19].
- *SpiralCore, the transfer library* (R4-Laboratories), exported from uor-r4 on 26 October and grown to about 157,000 lines of Rust in a month: SHA-256 object identity, a ten-codec registry, carriers over QUIC, a TUN tunnel and MVM vsock mailboxes [L-ECOSYSTEM-25]. On a shaped 80 ms / 10 Mbit/s link it moved 33.9 MB in 31.0 s against 58.1 MB in 49.9 s for prepared zstd [E13]. Its README says E8 geometry is "not automatically enabled routing" in the packet gateway; WAN qualification is open [L-ECOSYSTEM-25].
- *UOROBJ01*, uor-r4's exact byte object store (32-byte atoms in a ternary tree, BLAKE2b-96 node ids, range reads authenticated against a pinned manifest, a peer protocol), has 138 tests and an independent review recommending a prototype [L-ECOSYSTEM-25; L-ROUTING-31].
- *UOR Containers* (afflom, 8–9 December) is a draft specification of an MCP workspace over κ-addressed DAG-CBOR blocks, with no measurements and no licence [L-ECOSYSTEM-23].

**What R4 uses.** Both Studios ship the stitch v86/Linux guest; R4's five binaries are byte-identical to stitch's [C15]. uor-r4 heals missing pieces of its Qwen3 weight packs with stitch 2-of-3 parity (`uor-v13-worker.mjs:707-757`, checked 13 Dec), and its WebRTC port uses `iceServers: []`, so it reaches only the same LAN or host [C16]. R4's "Stitch P2P" is a BroadcastChannel bridge without Ed25519, reaching only tabs of the same browser profile [C17; `src/engine/vmNetworking.ts:239-327`, checked 13 Dec]. Both Studios run the RV64 sandbox (R4 as a built binary without source) [L-ECOSYSTEM-24]. UOROBJ01 is wired into no model (issue #2873); its only consumer is the paused Tauri shell [MECH-uor-r4-code-21]. Nothing uses SpiralCore-the-library or Containers.

**Gap.** Casey's framing assigns networking and decentralised networking to SpiralCore and Stitch [owner framing, Dec 2026]. No R4 product has a path that crosses a NAT. The custody code is sound and in use for one Studio lane; the networking half needs STUN/TURN and field trials before any peer-to-peer claim [L-ECOSYSTEM-22, lesson]. The most reusable distribution piece for R4 weights is UOROBJ01, after a hash decision and a wasm32/OPFS backend [L-ECOSYSTEM-25, lesson].

### 3.8 Memory and tensors: vRAM, VerdantUI pagers, verdant-engine, vTensor

**Purpose.** Reduce the memory a model needs in a page, and provide byte-exact numerics.

**What exists and works.** vRAM stores each cold 4 KiB page in the smallest exactly reconstructing representation (fill, sparse, palette, selector, shared bases with XOR residuals, literal), with a Lean theorem that the chosen representation is minimal [L-ECOSYSTEM-21]. Its gains are entirely data-dependent: 128 MiB of repeated literals becomes 1.78 MiB, while 128.51 MiB of independent pseudorandom pages becomes 129.77 MiB [E10]. VerdantUI pages GGUF layers and KV caches from the browser's private file system, unmeasured. verdant-engine became a certified IEEE-754 substrate; its "tensor-quotient" is binary64 division, not a quotient space [L-ECOSYSTEM-20]. vTensor, a GGML backend for llama.cpp, claims byte-exact parity with GGML's CPU path (27,755 of 27,755 cases) [E9].

**What R4 uses.** uor-r4 ports vRAM's page representations into `core.wasm` as a fallback store for weight packs, capped at 128 MiB (`uor-v13-worker.mjs:315-370`, checked 13 Dec), and on 25 November quarantined vTensor and Verdant numerics as float, softmax and GEMM that "MUST NEVER be added" [L-ECOSYSTEM-20]. R4 uses none; its "vRAM" hits are GPU VRAM [L-ECOSYSTEM §6 X14].

**Gap.** The goal of "almost no memory footprint" cannot come from a page store: quantised weights are high-entropy (the pseudorandom case), so paging trades RAM for storage bandwidth [L-ECOSYSTEM-21]. Savings must come from the model's own representation, fewer bits per parameter, which is where R4's ternary and Hopf/SH structure lives (other chapters). vTensor is useful only as a parity oracle for transformer baselines [L-ECOSYSTEM-20, lesson].

### 3.9 Distribution: Hologram, holohub and hologram-compute

**Purpose.** Hologram Technologies builds a content-addressed compute engine, a browser-only verified IDE, and holohub.io, "a drop-in Hugging Face Hub whose every decision is proved in Lean" [L-ECOSYSTEM-26].

**What exists and works.** Two measurements matter to R4. First, hologram-compute's golden tests show the hash of an f32 matrix product differing between x86/NEON and WebAssembly (fused multiply-add versus none), while i8, i4 and E8-codebook paths give identical hashes on AVX2, NEON and wasm [E16, VERIFIED-CODE]. Second, keeping the KV state of a prompt prefix under its κ and reloading it cut the time to first token from 59.3 s to 1.29 s in Chromium on a prefix of about 1,500 tokens, the largest measured latency win in the ecosystem [E15; L-ROUTING-31]. holohub's request decision function is proved on 109 of 109 examples; transport is not [L-ECOSYSTEM-26].

**What R4 uses.** uor-r4's Studio core depends on `uor-hologram` 0.12.1 [C18]; no R4 weights are on holohub. In reverse, on 11–13 December Hologram wrapped lexlean-r4's quantised Qwen3 runtime as an "r4-engine", lifted 0 of 2 R4 kernels with its tooling, and replaced it with its own LexLean engine [L-ECOSYSTEM-26].

**Gap.** Hologram's code still calls a quantised transformer "R4's runtime", which contradicts uor-r4's charter (R4 is not a transformer; the Qwen3 lane is a Studio-only exemption under D90/D91) [L-ECOSYSTEM §6 X9]. The useful export is the measured golden: integer arithmetic is the only route to cross-machine bit-exact identity of outputs [L-ECOSYSTEM-26, lesson].

## 4. What the dependency matrix says

The matrix has a simple shape (Figure F2) [L-ECOSYSTEM §3.3]:

- **Casey-allard/R4 has no real UOR dependency.** Its UOR content is binaries copied from stitch and lexlean-r4, and words in comments. It has no licence file, yet redistributes BSD, LGPL and GPL binaries without the required notices [L-ECOSYSTEM-28; package name still "react-example", checked 13 Dec].
- **uor-r4 is the only consumer of UOR crates**, and the live ones serve its historical router and graph formats, not its current model lines. Its Studio is the densest point of real integration: vendored Foundry, `uor-hologram`, prism-code, stitch parity, the vRAM port and the RV64 sandbox.
- **lexlean-r4's real dependency is the LexLean/PrismPM toolchain**, and it is the origin of two pieces others vendor (the RV64 sandbox and the Qwen3 Studio runtime).

Figure F7 shows how this happened over time: adoption in May–August, the rule freeze of October, the November integration sprint, and the December clean repository that started with none of it.

## 5. R4's place: product, router of addresses, and integer arithmetic

**R4 as the product.** Casey's role assignment is plain: R4 is the product, MVM is the sandbox in the web studio, SpiralCore and Stitch are the networking layers [owner framing, Dec 2026]. The evidence above adds one qualification: the product today is two Studios with different integration depth, and the one Casey intends to ship has the least.

**R4 as a prime router.** Of the programme's many meanings of "router" [ledger-routing §9], two survive scrutiny, and both are ecosystem roles. The first is exact: address a multiset of atoms by a product of primes, so that gcd is the shared part, divisibility is containment and lcm is union; its limit is width (a 128-bit product holds about eight primes near the 4,096th prime), solved by carrying the factor list [L-ROUTING-13]. The second is the product-level router: Foundry's Prism R4 policy, which decides which engine and which weights may answer a request [L-ROUTING-33]. The routing ledger's summary is the right statement of R4's place: "every address the model had to learn failed and every address that was given worked", so R4's defensible routing role is as a router of addresses — requests to engines, keys to exact memories, names to verified objects — with the learned model doing language [ledger-routing §9]. That role is precisely what UOR's identity and policy layers are for.

**Why the data structure and the quantisation matter to UOR.** A κ-label of an output means something only if the same weights and prompt produce the same bytes on every machine. hologram-compute measured that integer paths have this property and f32 paths do not [E16]. R4's native line already has it: its integer forward pass is bit-exact across an RTX 4090, a Ryzen x86 CPU and an Apple M1, with parity checked by hashing traces at every gate [MECH-r4-13]. Integer serving, which R4 reaches through ternary weights and fixed integer Hopf/spherical-harmonic transforms (other chapters), is therefore not only a speed and size choice. It is the precondition for content-addressed outputs, for receipts that a reader can check by recomputation, and for proofs about small scalar references that LexLean can actually discharge [L-ECOSYSTEM-14]. This is the strongest argument connecting the geometric, quantised model to the UOR ecosystem, and it is supported by measurement.

**How a request flows.** Figure F3 draws four lanes; the table summarises them.

| Lane | Path | Status |
|---|---|---|
| A. R4 Studio, in-tab chat | React Studio → agent tool harness → one of several in-browser engines (`.uor-lut` integer runner, D11 "sovereign" engine, WebGPU/WASM ternary) → tools in v86 Linux or the RV64 sandbox → files in IndexedDB; traces labelled with the 64-bit `kappaDigest` | real; distribution is a same-profile stub [MECH-r4-23; C17; C20] |
| B. R4 external API | harness → Bun/Node `/api/v1/chat/completions` → `runSovereignTurn` (D11 forward pass) with shell, web and GitHub tools disabled → JSON whose audit block sets `zero_floats`, `zero_matmul`, `zero_softmax` to the literal `true` | real, served by Node, not by the tab; the audit flags are labels, not checks [server.ts:466-556, checked 13 Dec; C22] |
| C. uor-r4 Studio | Foundry chat → Prism R4 decision (answer/receipt/ask/refuse) → V13 worker fetches Qwen3 packs with SHA-256 per piece → Stitch 2-of-3 heals missing pieces → vRAM-port store or memory → prism-code re-judges proofs in the tab | real and vendored; the model is the Studio-only Qwen3 exemption [MECH-uor-r4-code-31; L-ECOSYSTEM-16, -21, -22] |
| D. Intended canonical Studio | tab or local harness (via a native loopback companion) → Forge kernel and grant check → Prism route policy picks engine and weights → weights resolved by BLAKE3 skeleton κ with per-tensor Bao checks, from UOROBJ01, Stitch packs or holohub → bit-exact integer forward pass → receipt of κ(model), κ(prompt), κ(output) and a replayable trace, checked by recomputation → tools in a sandbox under grants | each part exists somewhere; none is assembled [L-ECOSYSTEM-07, -16, -25, -27] |

Lane D synthesises the ledgers' recommendations; no repository contains it. A page cannot listen on a port, so the local API needs a native companion (uor-r4's `loopback.rs` already serves `/v1/chat/completions` on 127.0.0.1) [L-ECOSYSTEM-27]; and the receipt must name its recomputation, or it repeats the `verify_trace` problem.

## 6. Vision against code, by layer

| Layer | Vision | Code today (for R4) | Verdict |
|---|---|---|---|
| Vocabulary | the shared floor (D27) | pipeline types on retired paths | partly |
| Identity | every weight, graph and receipt κ-addressed | uor-addr 0.2.0 for graphs in uor-r4; R4 uses a 64-bit label; five schemes | partly |
| Verification | certified routing, replayable certificates, proved model slices | one test of a passthrough certificate; LexLean slices by instance checks; Lean gate off since 3 Nov | mostly unsupported; discipline adopted |
| Kernels | exact integer arithmetic owner | removed by D29; table path rebuilt independently | dropped |
| Atlas | foundation for 96/12288 structure | correct E8 formalisation, no consumer | unconnected |
| Studio shell | proved capability gate | vendored snapshot without FA-96/97 in uor-r4; none in R4 | partly |
| Execution | sandboxed agentic Studio | v86 and RV64 sandbox in both Studios | supported |
| Networking | cross-device serving | LAN-only WebRTC (uor-r4), same-profile stub (R4) | unsupported |
| Memory | "almost no memory footprint" | page store as fallback; entropy limit measured | contradicted for weights |
| Distribution | κ-verified peer delivery | 2-of-3 healing for one lane; object store unwired; no hub hosting | partly |

## Key takeaways

- UOR's real gift to R4 is a naming convention (κ = H(canon(x))) and a proof discipline (honesty levels, kernel-checked claims, planted defects). Both transfer; uor-r4 adopted both [L-ECOSYSTEM §8].
- "Verified" means four different things in the ecosystem. Only kernel-checked proof and recomputation are evidence; `verify_trace` copies a fingerprint and can certify a caller-built trace [C1; C3].
- Casey-allard/R4, the Studio Casey intends to ship, has no real UOR dependency; uor-r4 holds nearly all real integration, mostly on historical paths [L-ECOSYSTEM §3.3].
- The cheapest real adoption is identity: export R4 weights as safetensors or GGUF and adopt uor-addr 0.4's BLAKE3 skeleton with per-tensor Bao leaves; replace `kappaDigest` with a real κ [L-ECOSYSTEM-06, -07].
- Integer serving is what makes UOR identity and verification possible at all: integer paths are bit-exact across ISAs, f32 paths are not, and R4's native forward pass is bit-exact across GPU, x86 and ARM [E16; MECH-r4-13].
- R4's defensible "prime router" role is a router of addresses (engines, memories, verified objects), which is the role the UOR identity and policy layers support [ledger-routing §9; L-ROUTING-13, -33].
- Memory and networking promises are not met by the infrastructure: page stores cannot compress high-entropy weights, and no product path has crossed a NAT [E10; C16; C17].
- Before the merge: one glossary (R4, MVM, Stitch P2P, vRAM, SpiralCore, κ, Atlas and E8 each name several objects), one hash, a licence, and a rule that every "certified" claim names its recomputation [L-ECOSYSTEM-28, -29].

## Open questions for Casey

1. Is BLAKE3 over a uor-addr canonical form the identity for all R4 artefacts, including `.uor-lut` weights (needing their own realization) and `UOROBJ01` (now BLAKE2b-96)? Should uor-r4 move to uor-addr 0.4 before the merge?
2. Does D97 readmit uor-matmul for training or teacher code, and is a ternary or E8 table path admissible as served code?
3. Is the PRISM pipeline retired for R4? Should Alex Flom be told that `Trace::try_from_events` lets a caller certify any fingerprint?
4. Where are TF1 and `UorMatMul.lean`, which 21 uor-matmul claims and several uor-r4 issues cite?
5. Which Foundry parts move into the R4 Studio (Forge kernel, FA-96/97, FA-87, `uor-hologram`), and is a signed native companion acceptable for the local `/v1` API?
6. Is the UOR Atlas meant to have a role in R4, and which theorem would R4 cite?
7. Should R4 weights be hosted on holohub, and should Hologram stop calling its quantised Qwen runtime "R4"?
8. What licence will R4 carry, and who packages the v86/SeaBIOS/Linux notices?

## Figure specifications

All data files are in `/mnt/project-files/r4-program/stage4/data/`. Shared legend for dependency status, used in F1–F3: **REAL** (in a manifest or an invoked toolchain on a built path) solid dark line / fill `#1f6f3f`; **VENDORED** (copied or ported source or binary) double line / fill `#6aa86f`; **ORIGIN** (the component was written in this repo and vendored elsewhere) fill `#2b5c8a`; **REMOVED** (was real, now out of the build) red line `#c0392b` with a cross; **DOC** (named in docs or comments only) dotted grey `#9a9a9a`; **none** no line / white. Consumer colours: Casey-allard/R4 orange `#e67e22`, uor-r4 blue `#2e86c1`, lexlean-r4 purple `#8e44ad`.

### F1. The layered UOR ecosystem and what R4 really touches

- **Purpose.** One picture of every layer, every component, and the three kinds of link (real, vendored, doc-only) to the three R4 codebases.
- **Type.** Layered architecture diagram, landscape, 1600 × 1100 px.
- **Elements.** Seven horizontal bands, bottom to top, each 130 px high with its name at the left edge: L0 Vocabulary; L1 Identity; L2 Verification; L3 Kernels; L4 Distribution and memory; L5 Execution; L6 Products and tooling. A narrow side band on the right of L3 labelled "Mathematics (side)" holds UOR Atlas / UTQC / TF1 and f1. One rounded box per component, placed in its band (use the `layer` column of `uor-ecosystem-f1f2-depmatrix.csv`; 28 rows; box text = `component`, small grey second line = `owner`). On the far right, three vertical pillars spanning all bands, titled at the top "Casey-allard/R4 @7252cc3", "uor-r4 @55cbc3b24", "lexlean-r4 @fee82f8a", in the consumer colours. From each component box draw one edge to each pillar according to the columns `R4`, `uor_r4`, `lexlean_r4` using the shared legend (no edge for `none`; `REAL-node` and `REAL-native` drawn as REAL with a small tag "Node" or "native"). Draw one extra dashed arrow from the lexlean-r4 pillar back to the Hologram box, labelled "consumed by Hologram (11–13 Dec)".
- **Callouts (max 4).** (1) On the R4 pillar: "no UOR crate in any manifest; 3 vendored binaries/wasm". (2) On the uor-matmul box: "adopted 12 Aug, removed by D29 19 Oct". (3) On uor-addr: "uor-r4 pins 0.2.0; upstream 0.4.0 (BLAKE3, safetensors) since 17 Nov". (4) On the Atlas box: "correct E8 formalisation; no code consumer".
- **Caption.** "The UOR ecosystem as R4 sees it. Edges show what the three R4 codebases actually depend on, read from manifests, vendored directories and provenance files. uor-r4 holds nearly all real integration; Casey-allard/R4, the Studio intended to ship, has no UOR crate dependency. Sources: [L-ECOSYSTEM §3.1, §3.3]."

### F2. Dependency matrix

- **Purpose.** Show at a glance how empty R4's column is and where integration lives.
- **Type.** Heat-matrix (table with coloured cells), portrait, 900 × 1300 px.
- **Elements.** Rows = the 28 components of `uor-ecosystem-f1f2-depmatrix.csv`, grouped by `layer` with a thin separator and the layer name as a row-group label on the left. Three columns: R4, uor-r4, lexlean-r4. Cell fill by status (shared legend). Cell text: a 1–3 word extract from `note` (designer may use: uor-framework "rev 51c0138" in uor-r4; uor-addr "0.2.0 ×2"; verify_trace "1 test"; uor-matmul "removed D29"; Foundry "ea917b8"; stitch "5 bins" in R4, "2-of-3 packs" in uor-r4, "re-impl." in lexlean-r4; vRAM "port, fallback"; UOROBJ01 "unwired"; RV64 MVM "built wasm" in R4, "crate" in uor-r4, "origin" in lexlean-r4; loopback "Node" in R4, "native" in uor-r4).
- **Summary row at the bottom** (counts computed from the CSV): R4 — REAL 1 (Node API only), VENDORED 3, DOC 1, none 23. uor-r4 — REAL 9 (incl. native loopback), VENDORED 8, ORIGIN 1, REMOVED 1, DOC 6, none 3. lexlean-r4 — REAL 2, VENDORED 1, ORIGIN 1, DOC 10, none 14.
- **Caption.** "Who depends on what. 23 of 28 ecosystem components have no reference at all in Casey-allard/R4. Source: [L-ECOSYSTEM §3.3], depmatrix census of 13 Dec 2026."

### F3. How a request flows in the Studios, today and as intended

- **Purpose.** Show what happens to one chat request in each existing Studio and in the intended canonical Studio, and which hops are real, vendored, label-only or proposed.
- **Type.** Swimlane flow diagram, landscape, 1800 × 1000 px.
- **Elements.** Four horizontal lanes, titled at left: "A. R4 Studio (in-tab chat)", "B. R4 external API (/api/v1)", "C. uor-r4 Studio (Foundry fork)", "D. Intended canonical Studio (synthesis)". In each lane, boxes left to right from `uor-ecosystem-f3-request-flow.csv` (`lane`, `step`, `hop`; 6, 3, 6 and 7 steps). Box fill by `layer` (Products light grey, Verification green tint, Identity yellow tint, Distribution/Memory teal tint, Execution brown tint, Model white with heavy border, Routing pink tint). Box border by `status`: REAL solid; VENDORED double; "REAL (stub)", "REAL (non-crypto)" and "LABEL ONLY" solid with a red corner tag reading "stub", "64-bit label" or "literal flags"; PROPOSED dashed; "PROPOSED (exists upstream)" and "PROPOSED (parts exist)" dashed with a small green dot. Arrows between consecutive boxes.
- **Annotations.** Lane B, above box 1: "served by Bun/Node, not by the tab (server.ts:560)". Lane B box 3: "`zero_floats: true` etc. are literals, not measurements (server.ts:544-555)". Lane C box 2: "proved decision: answer / receipt / ask / refuse". Lane C box 4: "Stitch 2-of-3: any two of A, B, A⊕B rebuild the third". Lane D box 1: "a web page cannot listen on a port → native companion". Lane D box 5: "integer path = same bytes on x86, ARM, wasm [E16; MECH-r4-13]". Lane D box 6: "receipt must name its recomputation".
- **Caption.** "One request, four paths. Lanes A–C are as built on 12 Dec 2026; lane D assembles parts that exist in separate repositories and is not implemented anywhere. Sources: [MECH-r4-23; MECH-uor-r4-code-31; L-ECOSYSTEM-16, -21, -22, -27; R4 server.ts:466-556; uor-r4 uor-v13-worker.mjs:315-370, 707-757]."

### F4. The critical identity is a dihedral group

- **Purpose.** Make the ring structure and the correct size of what neg and bnot generate visible.
- **Type.** Geometric diagram, 1200 × 700 px, two panels.
- **Left panel.** A circle with 16 equally spaced points labelled 0–15 clockwise from the top (ℤ/16, the n = 4 case drawn for legibility). Axis of neg: a straight line through 0 and 8, labelled "neg(x) = −x". Axis of bnot: a straight line through the midpoints of the arcs 7–8 and 15–0, labelled "bnot(x) = 15 − x = x XOR 1111". Worked example with arrows: 3 → bnot → 12 → neg → 4, labelled "neg∘bnot = succ". Small curved arrow around the centre labelled "rotation by one step = product of two reflections whose axes meet at π/16".
- **Right panel.** Top: a 4-cube (or a 3-cube for legibility) with bnot drawn as the antipodal map (each vertex joined by a faint line to its complement), titled "the Boolean view: no carries". Bottom: a box reading "⟨neg, bnot⟩ = D_{2ⁿ}: the 2ⁿ⁺¹ affine maps x ↦ ±x + c. n = 4: 32 maps; n = 8: 512 maps (enumerated, [C12]). Not 'all functions' (256²⁵⁶ for n = 8)."
- **Caption.** "Two reflections of the byte ring generate the dihedral group, whose elements are the affine maps x ↦ ±x + c. The identity neg∘bnot = succ links the Boolean and additive views of the same bytes; it is not a basis for arbitrary computation. Sources: [L-ECOSYSTEM-02; C12]."

### F5. One weight file, many names, and the one name it should have

- **Purpose.** Show the identity fragmentation and the uor-addr flat Merkle skeleton that would resolve it.
- **Type.** Two-panel diagram, 1600 × 800 px.
- **Left panel ("today").** A box in the centre labelled "R4 weight artefact (pack / .uor-lut / UORLUT01)". Seven arrows out to name tags, one per row of `uor-ecosystem-f5-hash-schemes.csv`; each tag shows `scheme`, a one-line `construction`, label length, and a tick or cross for `cryptographic`; under each tag in small grey text the main `minted_by` repos. Colour the non-cryptographic tags (FNV-1a, FNV/Murmur 64-bit) red, the SHA-256 tags in three shades of one colour to show "same function, three framings".
- **Right panel ("proposed").** A safetensors file drawn as a header block (JSON) followed by four tensor blobs of different widths labelled `embed`, `layer0.w`, `layer0.b`, `head`. Arrows replace each blob by a 32-byte BLAKE3 leaf ("leaf = blake3:… = Bao root"). The header keys are shown sorted and the tensor descriptors sorted by name with recomputed offsets; together they form the "flat skeleton", which is hashed to "κ = blake3:<64 hex> (71 bytes)". A side inset: a ranged read of `layer0.w` bytes 4096–8191 verified by a Bao proof against its leaf, labelled "verify one tensor without downloading the file". A green dashed arrow from the left panel's centre box to κ, labelled "export once as safetensors/GGUF → uor-addr 0.4".
- **Caption.** "Five naming functions coexist across R4 artefacts; R4's own 'kappaDigest' is a 64-bit non-cryptographic hash. uor-addr 0.4 (17 Nov 2026) gives weight files a container-independent BLAKE3 identity with per-tensor Bao leaves. Sources: [L-ECOSYSTEM-05, -06, -07; C7; C20]."

### F6. What `verify_trace` checks, and what it does not

- **Purpose.** Separate structural checking from recomputation, and show the forged-trace lane.
- **Type.** Three-lane pipeline diagram, 1600 × 900 px.
- **Lane 1 "honest path".** input → `run_route` (box text: "6 preflight checks, 7 reduction stages") → `Grounded<Output>` (fields listed: certificate, bindings, Witt level, unit_address (FNV-1a), trace, **fingerprint computed by the hasher**) → `derivation().replay()` → `verify_trace` box containing four green check rows ("non-empty", "step indices strictly increasing", "indices contiguous", "no zero target address") and one red row ("copy stored fingerprint and Witt level — no hash invoked") → `Certified<GroundingCertificate>`.
- **Lane 2 "caller-built trace".** "caller chooses fingerprint F*" → `__test_helpers::trace_event` (tag: "pub fn in a pub, doc-hidden module") → `Trace::try_from_events(events, witt_bits, F*)` (tag: "pub") → the same `verify_trace` box (draw it shared between lanes 1 and 2) → `Certified` carrying F*, with a red stamp "certificate issued".
- **Lane 3 "recomputation (recommended)".** input bytes → re-hash with uor-addr → compare with κ in receipt; weights + prompt → re-run integer forward pass → compare output bytes; both feed a box "evidence".
- **Source labels.** Under the verify box: "uor-framework foundation/src/enforcement.rs:19640-19689"; under lane 2: "enforcement.rs:19404-19440, :7436, :21060+"; under lane 1 left: "uor-r4 calls verify_trace once, in a test (tless_uor.rs:1882)".
- **Caption.** "`verify_trace` certifies the shape of a trace and passes its fingerprint through; public constructors let a caller certify any fingerprint. Verification that counts recomputes. Sources: [L-ECOSYSTEM-04; C1–C3]."

### F7. Adoption and loss over time

- **Purpose.** Show when each ecosystem piece entered and left R4's codebases.
- **Type.** Swimlane timeline with an inset bar chart, landscape, 1800 × 800 px.
- **Main chart.** x-axis 1 Feb – 15 Dec 2026, monthly ticks. Four lanes (`lane` column of `uor-ecosystem-f7-timeline.csv`): UOR-Foundation, Casey/R4, afflom/R4-Labs, Hologram. One glyph per row at `date`, by `kind`: release = grey circle; adopt = green up-triangle; drop = red down-triangle; decision = black diamond; negative = red cross. Short labels from `event` (truncate to ~40 characters; full text in a hover or footnote). Draw a horizontal bracket in the Casey/R4 lane from 10 Jun to 15 Dec labelled "uor-r4 pinned at uor-addr 0.2.0", with a vertical dashed line at 17 Nov from the UOR-Foundation lane labelled "0.4.0: BLAKE3 + safetensors". Shade 12 Oct – 7 Dec lightly and label "training-side bans (D25–D97)".
- **Inset (top right).** Bar chart from `uor-ecosystem-f7b-tropical.csv`: three bars of `bits_per_token` (NULL 8.57; 1-hop 14.51; 2-hop 14.52), lower is better, with `top1` printed on each bar (0.0620; 0.0044; 0.0044). Title "#626 tropical route composition, 12 Aug: negative".
- **Caption.** "UOR pieces entered R4's codebases between May and November 2026 and most left or froze: uor-matmul was adopted and removed within ten weeks, uor-addr stayed frozen at 0.2.0 while the version R4 needed shipped, and the clean R4 repository of December started with none of it. Sources: [L-ECOSYSTEM §3.2, -09, -11; E1]."

### F8. E8 in the ecosystem: the Atlas and the codebook

- **Purpose.** Give the Atlas's verified numbers, show the codebook's broken symmetry, and separate three different "E8"s.
- **Type.** Three-panel figure, 1600 × 700 px.
- **Panel A "UOR Atlas census"** (rows with `panel = Atlas` in `uor-ecosystem-f8-e8.csv`). A vertical chain of boxes: 240 roots → 120 classes (annotate "srg(120, 56, 28, 24)") → 3,150 D4 blocks → 1,575 frames → 75,600 AtlasInstances (48 classes each). Beside the last box: "|Aut| = 348,364,800 = |W(E8)|/2; stabiliser 4,608; 75,600 × 4,608 = |Aut|". A separate grey box: "12288 = 96 × 128 = 48 × 256 — defined from O = 8, T = 3; not an E8 invariant". Small footer: "86 modules, 5,519 declarations, 0 axioms".
- **Panel B "codebook shells"** (rows `codebook-true`, `codebook-uor-matmul`). Grouped bars on a log y-axis for norms 0, 2, 4: true E8 shell sizes 1, 240, 2,160 (outlined) and uor-matmul kept 1, 240, 15 (filled). Annotate the norm-4 bar: "15 of 2,160 kept by sort order; not closed under x ↦ −x".
- **Panel C "three E8s".** Three small cards: "uor-matmul: D8 ∪ (D8 + ½·1), scaled by 32, 256 codewords"; "R4: E8 = H4 ⊕ φH4 (charter §3.1)"; "uor-addr CS-E8: identity map on bytes (a label)". A footer line: "No recorded map between the first two."
- **Caption.** "The UOR Atlas is a correct, kernel-checked formalisation of the E8 root system, with no Hopf or spherical-harmonic content and no R4 consumer; the uor-matmul E8 codebook breaks the lattice's symmetry in its last 15 codewords; and 'E8' names three different objects. Sources: [L-ECOSYSTEM-08, -12, -15, -29; C11, C13, C14]."
