# 03 — UOR Foundation frameworks used by R4

Scope: the seven UOR-Foundation framework repositories R4 builds on, plus the uor.foundation site. For each one this records what it is, how mature it is, and how R4 actually uses it. Real code dependencies are kept apart from references that appear only in docs or concepts.

Method: shallow clones (`--depth 50`, LFS skipped) into `/home/user/src/b/` on 2026-12-12. Usage was checked by grepping manifests, lockfiles and `use` paths in `/home/user/src/r4` (Casey-allard/R4) and `/home/user/src/a1/uor-r4` (UOR-Foundation/uor-r4, HEAD 2026-12-12 17:03 UTC). No builds or tests were run, so test, CI and benchmark statements are what the repositories themselves record. The GitHub API was not reachable from this session, so stars, issue counts and full commit totals are missing. "Commits" below means commits reachable in the shallow clone, which is a lower bound.

---

## Summary table

| Repo | Role for R4 | Status / maturity | Used by R4 how | Last activity |
|---|---|---|---|---|
| **uor-matmul** | Exact integer/float/tropical GEMM library with codebook "table read" kernels (incl. wasm SIMD128) | v0.1.0 (1 tag); Rust; ~26 MB; CI + fuzz + miri + scaling workflows; BDD conformance ledger (24 rows: 21 `some-true`, 3 `open`); committed Criterion benchmark run | **Not a live dependency.** Only `crates/uor-r4-model-source` (outside the workspace) depends on it, pinned at `b13c984` (2026-08-11). The crate was removed from the graph by D29, and CHARTER §3.3 (D25) bans GEMM. The pin survives as a provenance string, `UOR_MATMUL_REVISION`, in `uor-r4-wasm-router/src/release_bundle_packager.rs`. | 2026-12-11 |
| **uor-framework** (crate `uor-foundation`) | UOR ontology → generated Rust traits, Lean 4 structures, JSON-LD/SHACL; resolver pipeline, certificates, traces | v0.5.2 (55 tags); Rust + generated Lean (~39k Lean lines, 0 `sorry`, mostly generated structures, 11 theorem/example decls); CI + release; DOI 10.5281/zenodo.19068826 | **Real code dependency.** `uor-foundation`, `-sdk` and `-verify` 0.5.2 are pinned via git at `51c0138` (2026-05-23, 16 commits behind HEAD) and used by `uor-r4-router` and `uor-r4-wasm-router`. Paths used: `pipeline::{PrismModel, run_route, FoundationClosed, NullResolverTuple, EmptyCommitment}`, `enforcement::{Term, Grounded}`, `ViolationKind`, `HostBounds`, `DefaultHostTypes`, `uor_foundation_sdk::axis`, `uor_foundation_verify::verify_trace`. The workspace `[patch.crates-io]` forces one type identity across uor-addr, uor-prism and R4 (#618). | 2026-12-11 |
| **uor-addr** | Canonicalize-then-hash content addressing (κ-labels `blake3:<64hex>`) for JSON/CBOR/XML/ASN.1/S-expr plus **GGUF/ONNX/safetensors** model weights; C, WASM and npm/PyPI bindings | v0.4.0 (published on crates.io, npm and PyPI); Rust; 361 tests recorded; `forbid(unsafe)`, `no_std`; Lean companion (22 files, 0 `sorry`, 1 axiom `nfc_is_idempotent`, 70 theorems) | **Real code dependency, on an old version.** v0.2.0 is used in two forms: a git pin at `165b51e` (2026-06-20, 22 commits behind) for `uor-r4-graph-format` and `uor-r4-router`, and a vendored `third_party/uor-addr-0.2.0` (json only) for `uor-r4-core`. Calls are `uor_addr::json::address_blake` (16), `uor_addr::cbor::address_blake` (9) and `json::address` (3), used for R4G1 graph and artifact κ/CID identities. uor-addr also pulls in `uor-prism{,-crypto,-fhe,-numerics,-tensor}` 0.4.0 from crates.io. | 2026-12-10 |
| **UORust** | Projects a Cargo workspace into a source-linked Prism/LexLean model with a "route, admit, or refuse" contract and a proof-frontier register | v0.4.0 (5 tags, binary releases + install scripts); Rust; 23 workflows; very active (merge 2026-12-09) | **Not used.** Neither R4 repo mentions it. | 2026-12-09 |
| **prismpm** (PrismPM + `prism-code`) | Builds and verifies Prism apps from `.lex.tex` models into Cargo crates, Core-Wasm, browser View and `.holo` archives; `prism-code` is a portable JS runtime/CLI/MCP server with LexLean and the Lean kernel compiled to WASM | Native SDK 0.4.0 is **not production-accepted** (RELEASE-STATUS.md: Browser profile PP2011 closed, Foundry acceptance pending, crates.io publication deferred). `prism-code` is at 0.11.14. 59 tags, 40+ workflows. Lean: 64 files, 0 `sorry`, 0 axioms, 135 theorems, 626 `.lex.tex` | **Indirect, through the vendored studio.** `web/studio/foundry` (Verdant Studio / Foundry vendor tree) shells out to `prism-code@0.11.1`, 13 releases behind. No R4 Rust crate depends on PrismPM. | 2026-12-11 |
| **lexlean** | Closed-lexicon LaTeX → Lean 4 compiler: one IR produces a readable document and a prose-free Lean module; pinned `lean4:v4.32.2`, `leanchecker` replay, exact `#print axioms` audit, content-addressed attestation | v0.4.4 (15 tags); Rust; ~1.1 GB repo (mostly golden JSON/TeX); 188 Rust test files; 593 Lean files / ~76k lines with 0 real `sorry` (the only hit is the forbidden-token list) and 0 axioms; ~1,749 theorem declarations | **Not used directly.** uor-r4's "LexLean" work comes from Casey's fork **lexlean-r4**: `uor-r4-mvm/src/lexlean_admission.rs` is extracted from `Casey-allard/lexlean-r4@288e2677`, and the roadmap item `studio-lexlean-mvm-workbench` (M7) is a LexLean-style IDE. uor-r4's `formal/` uses Mathlib, not LexLean. | 2026-11-26 |
| **prism-devrel** | A Prism model of developer relations: Lean-checked coverage of every facet record of a pinned subject by learning resources (Diátaxis); one-prompt app builder; llms.txt | No tags; 71 commits; JS builder + Rust crates + 37 `.lex.tex`; Pages site | **Not used.** uor-r4 mentions it only inside the vendored studio tree (6 files). | 2026-12-11 |
| **uor.foundation** (site) | Public face: Prism SDK v0.4, LexLean v0.4, `prism-code`, hosted verifier `mcp.uor.foundation`, agent "Q" | The site says "uor-foundation v0.3.1 is live on crates.io", but the repo is at **0.5.2**, so the site is stale | Conceptual only. It names no R4, inference or matmul work. | Fetched 2026-12-12 (cached copy dated 2026-12-10) |

The original R4 repository (Casey-allard/R4: Vite/React studio + `uor-r4-native` Rust crates) has **no code dependency on any of the seven repos**. Its `package.json` and three native `Cargo.toml` files list none of them, and grep finds no `uor-addr`, `uor-matmul`, `lexlean` or `prismpm` strings. `kappaDigest` in `src/engine/d11Runtime.ts` is a label string (`kappa:live…`) that copies the κ-label naming but is not computed by uor-addr.

---

## Per-repo sections

### 1. UOR-Foundation/uor-matmul

**What it is.** A `no_std`, zero-allocation Rust GEMM library built on one rule: *decode the code, accumulate exactly, encode once*. A weight tier is a codec `d: Code → Alphabet(B)`, the product is `Σ a_i · d(c_i)` accumulated exactly, and the result is encoded once. The six hard constraints are: C1 no_std/no heap/wasm+embedded; C2 docs-as-code and BDD with a three-level honesty ledger; C3 scaling exponents with CIs; C4 fully parametric; C5 "one answer, many factorizations", no fallback; C6 never errors on valid input.

**Language, size, activity.** Rust, about 26 MB, workspace v0.1.0, one tag, last commit 2026-12-11 (docs/artwork). Workflows: `ci`, `fuzz`, `miri`, `release`, `scaling`.

**Key concepts and APIs.**
- Accumulator width is a compile-time function of the element type, so overflow cannot occur (i8→i128, i64→`Limbs<3>`). The only errors are `Nonconformant` and `OutputAliasesItself`.
- Facade: `slice::gemm`, `slice::gemm_ex` (BLAS-style alpha/beta/ld), `gemm_float{,_ex}`, `raw::sgemm`/`dgemm` (same signatures as `matrixmultiply`), strided `MatView`, `Triple`, auto-selecting `gemm_auto`, and the reference traversal `uor_matmul_gemm::gemm` (R6).
- **Floats as codes.** IEEE values are decoded exactly into the "UOR Atlas" as non-adjacent Laurent words in `Z[X,X⁻¹]/(X−2)`, accumulated in a complete accumulator, and rounded once. Results are correctly rounded and do not depend on schedule or substrate, so they are deliberately not bit-identical to BLAS.
- **Tropical `(max,+)` semiring** through the element type `Trop<E>`. The README frames it as "where a transformer's selection lives once the softmax is gone". `gemm_selected` returns argmax witnesses (smallest-index tie-break). It runs only on the reference traversal and the packed `(max,+)` sequences (`CB-13`), not through `gemm_auto`.
- **Tabulated codebook path.** `T[i][p][c] = Σ_t A[i,p·Bk+t]·decode(c,t)`, then `C[i][j] = Σ_p T[i][p][index_of(w[p][j])]`. The inner loop is one table read and one add per codeword, with **no multiply** (asserted by `CU-06` instruction census). Codecs include an **E8 lattice codebook** (`uor-matmul-codec/src/e8.rs`, a 2 KB table) and κ-label manifests for weight artifacts (`codec/src/kappa.rs`, which uses `uor-addr-1`).
- **Kernels.** Portable, AVX2, AVX-512 VNNI, NEON, NEON dotprod and **wasm SIMD128** (`uor-matmul-kernels/src/isa/wasm.rs`).

**Benchmarks.** These are real, committed numbers: `benchmark-reports/31519209588/{REPORT.md,index.html,REPORT.pdf}` with raw Criterion estimates.
- Table path, `Book<256,8>`, on one AVX2 core (EPYC 7763), compared with its own packed AVX2 path on pre-decoded weights: 1.6×–7.2× faster. Examples: 63.9 vs 24.9 Gmac/s at 64×1024×4096, and 8.4 vs 1.1 at 1×1024×4096 (the decode-shaped case). All are tagged `open`.
- Integer sweep (pre-Atlas): i8 37.7 Gmac/s at n=1024, 1.1× behind `matrixmultiply` f32; i32 is 139× ahead of ndarray and 6.3× ahead of nalgebra; latency 22.5 ns at n=1.

**Maturity.** High for a 0.1 library: oracles with checksums, a planted-defect gate per verification axis, Cortex-M parity under qemu, fuzz and miri. The proofs live upstream. All 21 `some-true` claims cite authorities not present in this repo: `UorMatMul.lean` (CL-MM01..04), **TF1 "Formalization of the Transformer over the UOR Atlas"**, and **"UOR Atlas: Universal Transform Quantum Computing"**. It also cites `UOR-R4-OPKERNEL` (uor-r4 `transformerless/runtime.rs`), so it already treats R4 as an authority.

**What R4 uses.** Nothing at runtime. uor-r4 CHARTER §3.3 says: "No dense matrix multiplication or GEMM anywhere … including wrappers and hand loops". D94 allows bounded integer dots in routing, KV reads and hierarchical heads, and D97 allows ternary XOR/popcount layers. The `uor-r4-model-source` crate (teacher harness) still names `uor-matmul@b13c984` but is outside the workspace (D29). The release-bundle packager records the revision for provenance.

**What R4 could pull in.**
- (a) The **wasm SIMD128 integer kernels and the tabulated "no multiply" codebook path**, as a reference for R4's own SIMD128 popcount/LUT serving, without adopting GEMM.
- (b) `Trop<E>` `(max,+)` with argmax witnesses, as an exact, squash-free top-k/selection primitive that fits the no-softmax rule.
- (c) The E8 codebook and κ-manifest pattern for weight-tier identity. R4 already has a "256-cell E8 prime-zeta readout".
- (d) The honesty-ledger and benchmark-report discipline.

Whether (a) and (b) count as "GEMM" under D25 is a policy question for Casey (see Open questions).

### 2. UOR-Foundation/uor-framework (crate `uor-foundation`)

**What it is.** It implements the UOR ontology: content-addressed object spaces over the ring `Z/(2ⁿ)Z` (Witt level n=8 is the byte ring) with two involutions, `neg` and `bnot`, generating the dihedral group `D_{2ⁿ}`. The "critical identity" is `neg(bnot(x)) = succ(x)`. Namespaces span kernel (Element, Ring, Operation), bridge (Query, Resolver, Partition, Observable, Proof, Derivation, Trace, Certificate, Homology, Cohomology) and user (Type, Morphism, State). The resolution pipeline runs type → query → resolver (dihedral factorization, iterative refinement until FreeRank closes) → partition (irreducible/reducible/units/exterior) → observables → certificate → trace.

**Language, size, activity.** Rust (635 `.rs`), generated Lean 4 (28 files, ~39k lines) and docs. 25 MB, v0.5.2, 55 tags, last commit 2026-12-11. `ci` and `release` workflows. Zenodo DOI. MIT license (relicensed from Apache-2.0 at commit `51c0138`, which is exactly the commit uor-r4 pins).

**Crates and binaries.** `uor-foundation` (traits; `pipeline.rs` alone is 9.5k lines), `uor-foundation-sdk`, `uor-foundation-verify`, `uor-codegen`, `cargo-uor`, and `uor-build`/`uor-conformance`/`uor-docs`/`uor-website`/`uor-crate`/`uor-lean` binaries. Outputs: `public/uor.foundation.jsonld` and `uor.shapes.ttl`.

**Lean.** 0 `sorry`; the one "axiom" hit is a comment. The Lean is mostly generated structures and enums. The pipeline deciders reduce by `decide`, and there are only about 11 theorem/example declarations. This is a typed vocabulary, not a library of deep theorems. `docs/theory_deferred.md` lists classes that are orphaned by design (cohomology `Sheaf`/`CochainComplex`, monoidal/operad composition, parallel products) and have no computable implementation.

**What R4 uses (real code).** `uor-r4-router` and `uor-r4-wasm-router` build `PrismModel` routes with `run_route`, `Term`/`Grounded` enforcement, `HostBounds`, and `verify_trace` for certificate replay. This is the "certified routing" layer of the served artifact.

**Gaps.** The pin is 16 commits behind HEAD; the commits after it are docs, artwork and the evaluator route, with code-identical 0.5.2 per #618. The site still advertises 0.3.1. The deferred cohomology layer is where R4's holonomy and sheaf-like routing ideas would need theory work. It is not available as code.

### 3. UOR-Foundation/uor-addr

**What it is.** Format-specific canonicalization followed by hashing, producing a 71-byte ASCII κ-label (`blake3:<64hex>` by default; sha256, sha3-256, keccak256 and sha512 are other axes). Realizations:
- JSON (RFC 8785 JCS), CBOR, S-expressions, XML-C14N 1.1 (subset), ASN.1 DER, ring elements (UOR Amendment 43), code-module AST (CCMAS);
- schema.org Photograph/Article and in-toto Statement v1;
- **GGUF, ONNX, safetensors**, as a flat Merkle skeleton under ADR-060;
- κ-label composition (ADR-061) and storage and signature cost models.

**Language, size, activity.** Rust, 15 MB, v0.4.0 (2026-11-17: "Make BLAKE3 the canonical hash"), 9 tags, last commit 2026-12-10. Published on crates.io (`uor-addr`, `uor-addr-c`, `uor-addr-wasm`), npm (`@uor-foundation/uor-addr`) and PyPI. The repo records 361 tests, 19,074 NFC vectors and 20 examples, including a **content-addressed GGUF/ONNX model registry + provenance**. Lean companion: 0 `sorry`, one stated axiom (NFC idempotence), 70 theorems.

**What R4 uses (real code).** κ/CID identity for R4G1 graphs and artifacts (`uor-r4-graph-format/src/{r4g1.rs,cbor_address.rs}`, `uor-r4-core`, `uor-r4-router`). There are two copies of 0.2.0, a git pin and a vendored json-only copy, which `[patch]` reconciles. blake3 is capped below 1.6 by `uor-prism-crypto`, which forces a vendored `arrayref` (#868).

**What R4 could pull in.**
- The **safetensors/GGUF/ONNX realizations** for addressing R4's own weight files (`.uor-lut`, R4G1 bundles) and any third-party models the studio loads.
- `uor-addr-wasm` or npm for in-browser verification of downloaded weights before the studio serves them.
- κ-label composition for bundle manifests.

**Upgrade hazard.** The 0.4.0 API has no `address_blake`; `address()` is now BLAKE3 by default, and the canonical forms changed across ADR-060/061. Upgrading means renaming the 28 call sites and confirming, with golden vectors, that existing R4 κ-labels and CIDs come out unchanged or are deliberately re-pinned.

### 4. UOR-Foundation/UORust

**What it is.** A CLI that reads Cargo metadata, the lockfile, source syntax and, in development, MIR, and emits a Prism project with architecture, design, feature, behavior, security, quality and release facets. Its contract is "route, admit, or refuse". `routes.toml` is shared between the Rust router and the LexLean model (`app/src/Routes.lex.tex`), and `frontier.toml`/`lift-verdicts.toml` measure which functions lift to LexLean definitions. `uorust check` detects drift.

**Language, size, activity.** Rust (351 `.rs`), 64 `.lex.tex`, 189 MB, v0.4.0, release binaries plus install.sh, install.ps1 and a Homebrew formula. 23 workflows. Very active: 295 commits reachable since 2026-11-18, last merge 2026-12-09.

**What R4 uses.** Nothing.

**What R4 could pull in.** Running `uorust project` on the uor-r4 workspace (37 crates) would give a source-linked architecture model and a drift check. It would also mechanically record where `unsafe`, CUDA FFI and banned forms live. That complements R4's own CHARTER ratchets (D23/D25), which are grep- and harness-based today. Prism-DevRel already uses UORust as its tutorial subject.

### 5. UOR-Foundation/prismpm (PrismPM, `prism-code`)

**What it is.** A build and verify toolchain:
- an authoritative `.lex.tex` model and lock go through a LexLean snapshot, Lean proofs, `lean4-prod` named-root export and generic generators;
- outputs are a Cargo crate, an import-free `hologram:guest/core-wasm@1` guest, an evaluated View (HOLOVIEW plus browser adapter), and a Hologram v4 `.holo` archive;
- `hologram-live` is the `.holo` format authority.

`prism-code` (npm, 0.11.14) is the portable ESM runtime/CLI for Node 22+ or the browser. It loads `.holo` apps, dispatches Core-Wasm, replays acceptance vectors, and runs an MCP server (`prism-code mcp`). Per the site, LexLean and the Lean kernel ship as WebAssembly, about 10 MB pinned.

**Language, size, activity.** Polyglot (Java, Go, mjs, Rust, TeX); 432 MB; 59 tags; 40+ workflows; last commit 2026-12-11. Lean: 64 files, 0 `sorry`, 0 axioms, 135 theorems; 626 `.lex.tex`.

**Maturity.** By its own account the native SDK v0.4.0 is not production-accepted. The Browser application profile (PP2011) is closed, Foundry acceptance is pending, and crates.io publication is deferred. `prism-code` is the shippable surface.

**What R4 uses.** The vendored studio (`web/studio/foundry/studio/core/src/verdant_studio.rs`) invokes `npx prism-code@0.11.1` to build Prism apps from the studio. That makes it a **studio-feature dependency, not a model dependency**. The vendored `studio/vendor/prism` is a different project: a fork of dyad-sh/dyad ("prism" 1.15.0-beta.1, a local AI app builder) that only shares the name.

**What R4 could pull in.**
- The in-browser **Lean kernel + LexLean WASM verifier**, to check R4 formal claims client-side in the studio.
- The `.holo` packaging and `core-wasm@1` guest contract as a sealed, content-addressed carrier for the R4 serving engine. A pure, effect-free guest matches R4's "integer serving" design.
- `prism-code mcp` as a reference for exposing the studio's local API to other harnesses.

### 6. UOR-Foundation/lexlean

**What it is.** A closed-lexicon controlled-language compiler. Every word, symbol and control comes from a versioned glossary package. One typed IR produces both the canonical LaTeX and a prose-free Lean 4 module. `lexlean verify` builds under pinned `leanprover/lean4:v4.32.2`, replays with `leanchecker`, parses `#print axioms` exactly, and writes a content-addressed attestation. Generated Lean bans `sorry`, `admit`, `axiom`, `native_decide`, `implemented_by`, `extern`, macros and so on (the token list in `bootstrap/.../TokenAudit.lean`). Commands: `init`/`lock`/`check`/`build`/`verify`. There is a container image (~4 GB) and per-host binaries. Examples include a native **UOR Atlas** source graph (`examples/uor-atlas`) and an MNIST model link.

**Language, size, activity.** Rust (881 `.rs`), 593 Lean files / ~76k lines, 1,415 `.tex`, 5,437 golden JSON; 1.1 GB; v0.4.4; 15 tags; last commit 2026-11-26. `ci`, `reproducibility` and `release` workflows.

**Lean audit.** 0 `sorry` (the only textual hit is the forbidden-token list), 0 `axiom` declarations, ~1,749 theorem declarations. These are mostly stdlib and std-reasoning lemmas plus examples (Peano, lists, induction, propositional logic), not R4 mathematics. `1.0.0` is reserved for full SPEC conformance, and `cargo xtask release-check` lists what is still unmet.

**What R4 uses.** Nothing from this upstream repo. R4 consumes Casey's fork lexlean-r4: the MVM admission state machines and the `R4.Objective.hinge`/integer training ideas cited in roadmap plans. The R4 formal proofs (`formal/`, `formal-mathlib/`) are plain Lean plus Mathlib.

**Gap.** Upstream lexlean may have diverged from lexlean-r4; the other agent's mapping should confirm. Moving R4's formal claims (Hopf map, Theorem 4.1 Hamming sign identity, Cl(0,6) holonomy) into `.lex.tex` would give attested axiom sets and readable papers from one source. But LexLean's stdlib does not obviously cover Mathlib-level geometry, and that is unverified.

### 7. UOR-Foundation/prism-devrel

**What it is.** A Prism model whose subjects are other Prism projects pinned to commits: UORust, Rule 30, Verdant Resonance, Foundry and itself. Lean checks `catalogCovered` (every facet record of a subject has a learning resource, DR-01) and refusal of uncovered or undeclared records (DR-02). It publishes Diátaxis pages, a record explorer, `llms.txt` and `llms-full.txt`, and a "one prompt → whole Prism app" builder with 33 verified example apps. Builder patterns are DMN 1.5 decision tables, XACML 3.0 policies and UML 2.5.1 state machines, with invariants proved by one-step induction.

**Language, size, activity.** JS builder, Rust crates and 37 `.lex.tex`; 22 MB; no tags; 71 commits since 2026-11-14; last commit 2026-12-11.

**What R4 uses.** Nothing.

**What R4 could pull in.** An **R4 case study**, if uor-r4 gained a Prism projection through UORust, would give reviewers and contributors generated, coverage-checked docs. The `llms.txt` pattern also suits the studio's own docs for agents. This is low priority for the studio deliverable.

### 8. uor.foundation (site)

- Tagline: "build, ship and run self-verifying AI applications … from edge to cloud".
- Entry points for agents: `/llms.txt`, `/agents.md`, `/q.md`, `/llms-full.txt`.
- Products: Prism SDK v0.4, `prism-code` ("no account needed", LexLean and Lean kernel in WASM), lexlean MCP hosted verifier (`mcp.uor.foundation`), Q agent (`q.uor.foundation`), `uor-foundation` crate (stated as v0.3.1, which is stale).
- Blog topics include "Serialization-invariant integrity" (with MIT Project NANDA, accepted at IEEE TPS ISA 2026), NANDA object internet, sustainable on-device AI (Kampala), a "universal data fingerprint" (256-bit), and a statement on GitHub removing and later restoring the Foundation's repos.
- No mention of R4, uor-matmul, model inference or Hologram.

---

## Integration gaps

1. **Stale pins.**
   - `uor-foundation` `51c0138` (May 2026) vs v0.5.2 HEAD (December): low risk.
   - `uor-addr` 0.2.0 (June 2026, two copies) vs 0.4.0: an API break (`address_blake` is gone) and possible κ-label changes.
   - `prism-code@0.11.1` in the studio vs 0.11.14.
   - `uor-matmul` `b13c984` provenance pin vs HEAD (15 commits later).
2. **Model-weight identity is not using the upstream realizations.** uor-addr 0.4.0 ships safetensors/GGUF/ONNX addressing and a model-registry example, while R4 addresses R4G1 graphs via JSON/CBOR only. The studio's "download and host your own API" flow has no κ check on weights yet.
3. **The browser-side verifier is unused.** `prism-code` already ships LexLean and the Lean kernel as WASM. The studio could verify R4's formal claims and app certificates locally, but nothing wires this in.
4. **uor-matmul vs the CHARTER.** The repo with the most relevant SIMD128, LUT and `(max,+)` engineering is excluded by the no-GEMM rule. Its tabulated "no multiply" codebook path and tropical selection may be compatible in spirit (D94/D97 already carve out integer dots and ternary popcount), but no decision record covers them.
5. **Proof provenance is circular and partly missing.** uor-matmul's `some-true` claims cite `UorMatMul.lean`, TF1 and "UOR Atlas: UTQC" as "upstream", none of which are in these seven repos. uor-matmul also cites uor-r4's `OpKernel` as an authority. Neither the ownership nor the location of TF1 and UorMatMul.lean was found.
6. **Theory-deferred layers.** uor-framework's cohomology, sheaf and operad classes have no computable implementation, but R4's holonomy and routing language leans on that kind of structure.
7. **UORust and Prism-DevRel are unused tooling.** They are cheap ways to get a drift-checked architecture model and generated docs for a 37-crate workspace whose docs are heavily hand-maintained (STATE, STATUS, HANDOFF, PLAN and ROADMAP all at the root).
8. **R4 (Casey-allard/R4) is disconnected.** The original R4 studio and `uor-r4-native` take no UOR framework dependency at all; only uor-r4 does. If R4 is still the shipping web studio, its identity labels (`kappaDigest`) are imitations, not uor-addr κ-labels.
9. **Naming collision.** "prism" means three things: the UOR Prism SDK, the `uor-prism*` crates, and a dyad fork vendored in the studio. Planning documents should disambiguate.

## References (cited by these repos)

- **UOR:** UOR Framework Zenodo DOI 10.5281/zenodo.19068826; UOR Framework wiki (Amendments 21–22, 43; ADR-048/049/060/061); TF1 "Formalization of the Transformer over the UOR Atlas" (upstream, not located); `UorMatMul.lean` (CL-MM01..04, not located); "UOR Atlas: Universal Transform Quantum Computing" (not located).
- **Standards:** IEEE Std 754-2019 §3.4 and §6; Intel Intrinsics Guide (`_mm512_dpbusd_epi32`, `_mm512_dpwssd_epi32`); RFC 8259 and RFC 8785 (JCS); Rivest 1997 canonical S-expressions; W3C XML-C14N 1.1; ITU-T X.690 DER; schema.org Photograph and Article; in-toto Statement v1; Unicode UCD 15.1.0 NormalizationTest; GGUF, ONNX, safetensors.
- **Comparators named in uor-matmul:** `matrixmultiply`, faer, BLIS, ndarray, nalgebra, Strassen/Winograd (excluded for `Trop`).
- **prismpm:** SCAI v0.1 specification (arXiv:2210.05813), adapted for a provenance predicate; Hologram Live (`.holo` format authority); `leanprover/lean4:v4.32.2`.
- **prism-devrel:** Diátaxis; Lewko and Parton, *Developer Relations* (Apress, 2021); OMG DMN 1.5; OASIS XACML 3.0; OMG UML 2.5.1; ISO/IEC 25010.
- **uor.foundation blog:** "Serialization-invariant integrity" (MIT Project NANDA; IEEE TPS ISA 2026).

## Open questions for Casey

1. **uor-matmul under D25.** Does the tabulated codebook path (table read + add, no multiply, `CU-06`) or the tropical `(max,+)` selection with argmax witnesses count as banned "GEMM"? If not, should either be admitted as a serving or selection primitive, or used as the SIMD128 reference for `uor-r4-ternary-serve` / `uor-r4-wasm-router`?
2. **Where are TF1, `UorMatMul.lean` and "UOR Atlas: UTQC"?** uor-matmul treats them as upstream authorities. Are they in a private repo, in lexlean-r4, or not yet written? Should R4 cite them?
3. **uor-addr upgrade.** Should uor-r4 move to 0.4.0? If so, may existing R4G1 and artifact κ-labels be re-pinned, or must they stay byte-identical? Should weight files be addressed with the safetensors realization?
4. **Studio dependency.** Is `prism-code` meant to be a first-class dependency of the R4 web studio, for building and verifying apps and running the in-browser Lean kernel, or only part of the vendored Verdant/Foundry tree? Should it be bumped from 0.11.1?
5. **LexLean upstream vs lexlean-r4.** Is lexlean-r4 a long-lived fork, or should R4 formal work target upstream LexLean v0.4.x so attestations are portable?
6. **Casey-allard/R4 vs uor-r4.** Which repo carries the shipping studio? Only uor-r4 integrates the UOR frameworks today.
7. **UORust.** Should UORust be run over uor-r4 to produce a Prism model and drift check, and is a Prism-DevRel case study for R4 wanted?
8. **Site freshness.** uor.foundation still says `uor-foundation` 0.3.1. Who owns updating it, and should R4 or the studio appear there?
