# Stage 3 ledger — theme ECOSYSTEM (UOR ecosystem and infrastructure as they relate to R4)

Status: COMPLETE (13 Dec 2026). Ids `L-ECOSYSTEM-NN`. Author: Stage 3 agent `ecosystem`.

## 1. Scope

**In scope:** what UOR is from first principles, and every UOR-ecosystem or infrastructure component that R4 (Casey-allard/R4 @7252cc3), uor-r4 (UOR-Foundation/uor-r4 @55cbc3b24) or lexlean-r4 (Casey-allard/lexlean-r4 @fee82f8a) uses, vendors, cites, or was meant to use. Identity (κ-labels, hashes, weight addressing), verification (PRISM pipeline, `Grounded`, `verify_trace`, LexLean/PrismPM/prism-code, honesty ledgers), kernels (uor-matmul, Verdant, vTensor), the Atlas (E8 formalisation), the Studio shell (Foundry), distribution (Stitch, SpiralCore, Hologram/holohub, Containers, vRAM), execution (MVM, v86), the browser-local API, licences and name collisions.

**Out of scope here** (other Stage 3 themes): model lines, training, geometry of the trunk (Hopf/SH/H4/E8 as model structure), prime/zeta routing as a language mechanism. They are cited only where an ecosystem component touches them.

**Method.**
1. Enumerated Stage 1 entries by `grep -n '^### MECH' stage1/*.md` (533 entries) and keyword grep for ecosystem terms. 112 source entries were assigned to this theme (crosswalk, §2). Main sources: `uor-core` (22), `infra` (38), `prism-lexlean` (28), `spiralcore` (15 of 35), `hologram-research` (14 of 26), plus single entries from `uor-r4-code`, `lexlean-r4`, `r4`, `uor-r4-gapfill`, `early-routing`, `prime-analysis`, `r4labs-fork`, `uor-r4-archive`. Stage 2 period notes were used for dates.
2. Re-verified 22 load-bearing claims in the checkouts under `/home/user/src/full/wt/` (§5 and the RECHECK lines in each entry). Analysis scripts in `/home/user/scripts/stage3-ecosystem/` (python -I): `depmatrix.sh` (reference census), `e8census.py` (E8 codebook shells), `ring_e8.py` (dihedral group on Z/256 and the E8 class graph).
3. Built the dependency matrix (§3.3) from manifests (`Cargo.toml`, `package.json`), vendored directories and provenance files, not from prose.

Evidence classes as in PIPELINE.md. RECHECKED-OK / RECHECKED-DIFFERS mark my own re-checks (13 Dec 2026).

## 2. Crosswalk table (canonical id → source MECH ids)

| Canonical | Name | Source entries |
|---|---|---|
| L-ECOSYSTEM-01 | UOR ontology and generated vocabulary | uor-core-01, uor-core-06 |
| L-ECOSYSTEM-02 | Ring Z/2ⁿZ, neg/bnot, critical identity | uor-core-02, hologram-research-19, infra-14 |
| L-ECOSYSTEM-03 | PRISM pipeline: `PrismModel` / `run_route` / `Grounded` / `Certify` | uor-core-03, uor-core-04, uor-r4-code-23, uor-r4-archive-03 |
| L-ECOSYSTEM-04 | Certificates and `verify_trace` | uor-core-05, uor-r4-code-23 |
| L-ECOSYSTEM-05 | κ-labels (uor-addr / UOR-ADDR) as the shared identity convention | uor-core-07, infra-16, infra-29, infra-37, early-routing-21, prime-analysis-31, uor-r4-code-23 (κ pins / kappa-registry) |
| L-ECOSYSTEM-06 | The identity map: hash-scheme fragmentation | uor-core-08, spiralcore-13, spiralcore-14, uor-r4-code-21, lexlean-r4-05, prism-lexlean-17, hologram-research-18; new: R4 `canonicalHex64` |
| L-ECOSYSTEM-07 | Weight-file addressing (GGUF/ONNX/safetensors flat Merkle skeleton) and κ weight streaming | uor-core-09, hologram-research-08, prism-lexlean-26(b), lexlean-r4-33, uor-r4-gapfill-04 |
| L-ECOSYSTEM-08 | κ-composition "CS-G2…CS-E8" | uor-core-10 |
| L-ECOSYSTEM-09 | uor-matmul exact GEMM ("decode, accumulate exactly, encode once") | uor-core-11, uor-r4-archive-10, infra-03 |
| L-ECOSYSTEM-10 | Codebook table path / zero-decode contraction / one-hot-as-bitwise | uor-core-12, infra-03, infra-10 |
| L-ECOSYSTEM-11 | (max,+) tropical selection and the zero-temperature bridge | uor-core-13, uor-core-18 (R7) |
| L-ECOSYSTEM-12 | E8 lattice codebook (uor-matmul) and κ-manifest identity | uor-core-14, hologram-research-16, uor-r4-code-06 (contrast) |
| L-ECOSYSTEM-13 | Honesty ledgers and the missing authorities (TF1, UorMatMul.lean, UTQC) | uor-core-16, infra-38, uor-r4-gapfill-18, hologram-research-22 |
| L-ECOSYSTEM-14 | LexLean / PrismPM / prism-code proof and packaging stack | prism-lexlean-01…05, -08, -13, -14, -15, -16, -19…22, lexlean-r4-01, -03, -04, -05, infra-38 |
| L-ECOSYSTEM-15 | The UOR Atlas (E8 formalisation; 12288/96/48) and the other "Atlases" | prism-lexlean-11, prism-lexlean-12, uor-core-15, uor-core-18 (v0.21 Atlas facets) |
| L-ECOSYSTEM-16 | Foundry Studio shell: Forge kernel, FA-96/97 MCP grants, FA-87 Prism R4 route policy, semantic router | prism-lexlean-23…28, uor-r4-code-31 |
| L-ECOSYSTEM-17 | Certifying one kernel or model: mnist CNN and WASM-GEMM-GNAF | uor-core-17, uor-core-19 |
| L-ECOSYSTEM-18 | f1 — 𝔽₁/RH programme (Flom) | uor-core-18 |
| L-ECOSYSTEM-19 | UORust, prism-devrel, uor.foundation (tooling and public face) | uor-core-20, -21, -22, infra-07 |
| L-ECOSYSTEM-20 | Verdant numerics (verdant-engine substrate, tensor-execution/-encoding/-quotient) and vTensor, with the uor-r4 quarantine | infra-01…05, infra-32 |
| L-ECOSYSTEM-21 | vRAM, VerdantUI OPFS pagers and uor-r4 `vram_store` | infra-08…12, infra-20, infra-30 |
| L-ECOSYSTEM-22 | Stitch: 2-of-3 XOR custody, signed WebRTC, v86 guest, Prism id, and their adoption | infra-13…18, infra-31, infra-33, lexlean-r4-33 |
| L-ECOSYSTEM-23 | UOR Containers (κ-block MCP workspace) and OpenTelemetry | infra-25, infra-26, infra-36 |
| L-ECOSYSTEM-24 | MVM: tinylabscom/mvm vs the RV64IMAC `uor-r4-mvm` | infra-27…29, uor-r4-code-30, lexlean-r4-34, spiralcore-22, spiralcore-23 |
| L-ECOSYSTEM-25 | SpiralCore transfer library: object-v1, UOROBJ01 store, codecs, carriers | spiralcore-13…27, uor-r4-code-21 |
| L-ECOSYSTEM-26 | Hologram, holohub.io, hologram-compute (and the Studio's `uor-hologram` dependency) | hologram-research-04…08, -17…21 |
| L-ECOSYSTEM-27 | Browser-local API (tab serves `/v1/*` to other harnesses) | survey 00-plan §3, 01, 02, 04; uor-r4-code-22 |
| L-ECOSYSTEM-28 | Licensing gaps | infra-17, infra-25, uor-core decisions table; new: uor-matmul LICENSE/Cargo mismatch, R4 has no licence |
| L-ECOSYSTEM-29 | Name collisions (R4, MVM, Stitch P2P, vRAM, SpiralCore, κ, Atlas, E8) | infra §1, infra-27, infra-33, hologram-research-04, spiralcore §2, uor-core-10/-15 |
| L-ECOSYSTEM-30 | Verdant Studio, VerdantUI pivot, `uor/template-contract/2` governance | infra-19, infra-22…24, infra-38 |

Not assigned here (other themes): the trunk geometry entries (spiralcore-01…12, 28–35), model lines (uor-r4-code-01…20, 24–29), prime/zeta codebooks (uor-r4-labs-12, uor-r4-loop-28), training infrastructure (uor-r4-gapfill-05…17).

## 3. The UOR ecosystem in one page

**What UOR is, from first principles.** A Universal Object Reference names a digital object by what it *is*, not where it *lives*. Three layers make that precise:

1. **Identity.** κ(x) = H(canon_F(x)): pick a published canonical form for format F (RFC 8785 JSON, deterministic CBOR, a Merkle skeleton of a GGUF file…), hash it, print `blake3:<64 hex>` (71 bytes). Equal content ⇒ equal name, whatever the serialisation or host; unequal content ⇒ unequal name up to the hash's collision bound. This is uor-addr.
2. **Vocabulary.** An OWL ontology (34 namespaces, 471 classes, 3,559 individuals) over the byte ring R_n = Z/2ⁿZ with two involutions, neg(x) = −x and bnot(x) = 2ⁿ−1−x, whose composite is succ (neg∘bnot = x+1). It names addresses, resolvers, partitions, observables, proofs, certificates and traces, and is generated into Rust traits and Lean structures. This is uor-framework (crate `uor-foundation`).
3. **Enforcement.** A typed pipeline, `PrismModel::forward = run_route`, accepts only routes built from the vocabulary and returns a sealed `Grounded<T>` plus a replayable trace. On top sit the proof tools (LexLean: LaTeX → Lean 4 → Rust with translation-validation certificates; PrismPM/prism-code: model → crates, Core-Wasm, `.holo` archive, Lean's kernel in WASM) and an application shell (Foundry Studio).

**What each component was supposed to do for R4, and what it does today.**

| Role for R4 | Component(s) | Intended | Actual today |
|---|---|---|---|
| Identity of artefacts and weights | uor-addr κ, flat Merkle skeleton | Every weight file, graph and receipt named by a BLAKE3 κ verifiable in the browser | uor-r4 pins uor-addr **0.2.0** (pre-BLAKE3-canonical, pre-safetensors) for R4G1/TLA graphs only; served weights have no κ path. R4's "kappaDigest" is a 64-bit FNV/Murmur-style label. Five hash schemes coexist (L-06). |
| Verification | PRISM pipeline, `Grounded`, `verify_trace`, LexLean | Certified routing; replayable certificates; kernel-checked model slices | `PrismModel` wraps only the retired router (feature-gated) and the Phase-A transformerless predictor; `verify_trace` runs in **one test** and recomputes nothing; it will also certify a caller-built trace with any fingerprint (L-04, new). lexlean-r4 proves model slices mostly by closed instance checks; its conformance gate stopped running Lean on 3 Nov. |
| Kernels | uor-matmul (exact GEMM, table path, (max,+), E8), Verdant, vTensor | "The library this project wants" (Casey, 11 Aug) for exact arithmetic | Adopted 12 Aug, tropical routing NEGATIVE 12 Aug, removed from the graph by D29 on 19 Oct; only a provenance field survives. Verdant/vTensor quarantined (float, softmax, matmul) on 25 Nov. |
| Distribution | Stitch 2-of-3, SpiralCore object-v1 / UOROBJ01, Hologram/holohub, Containers, vRAM | Parity-protected, κ-verified weight delivery peer to peer | uor-r4 Studio: Stitch 2-of-3 packs for the D90 Qwen3 lane, vRAM port as a cache fallback, LAN-only WebRTC (`iceServers: []`). R4: none (BroadcastChannel "Stitch P2P" stub). UOROBJ01 store built but wired to no model. |
| Execution | v86 + Linux 6.18.7 (stitch), RV64 `uor-r4-mvm`, tinylabscom/mvm | A real sandbox for the agentic Studio | Both Studios ship v86 + the stitch Linux image; uor-r4 also ships the RV64 interpreter from lexlean-r4. tinylabscom/mvm (Firecracker/HVF) is used only by SpiralCore, never in a browser. |
| Studio shell and policy | Foundry (Forge kernel, FA-87, FA-96/97), PrismPM `.holo`, `uor-hologram` | Proved capability gate; "Prism R4" refuses routes to other models | uor-r4 vendors Foundry at ea917b8 (before FA-96/97); its Studio core links `uor-hologram` 0.12.1. R4 has its own React/Bun Studio with none of it. |
| Networking | Stitch signalling, SpiralCore QUIC/TUN/vsock | Cross-device serving | No WAN path in any R4 product; SpiralCore's measured gains are single-host or shaped-link. |
| Local API | uor-r4 `loopback.rs` | A tab that serves `/v1/chat/completions` to other harnesses | Not implemented anywhere; a page cannot listen on a port. uor-r4 has a native loopback server; R4's `/api/v1/*` runs in Node. |

**The one-sentence answer.** In code, UOR gives R4 a *naming convention* (κ) and a *proof discipline* (honesty levels, kernel-checked claims, planted-defect gates). It does not yet give R4 its arithmetic, its routing, its weight identity or its distribution: each was adopted or proposed and then dropped, pinned at an old version, or left unwired.

### 3.1 Layered map (real code links vs aspirations)

```
 Layer 6  Products        R4 Studio (React/Bun)        uor-r4 Studio (Foundry fork)        lexlean-r4 Studio
                               │ v86 bins (copied)           │ vendored ea917b8 ═══ Foundry
                               │                             │ links uor-hologram 0.12.1 ═══ Hologram
 Layer 5  Execution       v86+Linux 6.18.7 (stitch) ═══ R4, uor-r4     uor-r4-mvm (RV64) ═══ from lexlean-r4
                          tinylabscom/mvm ═══ SpiralCore only     ┄┄ uor-r4 (one smoke script)
 Layer 4  Distribution    Stitch 2-of-3 ═══ uor-r4 (V13 packs), lexlean-r4      ┄┄ R4 (BroadcastChannel stub)
                          vRAM ═══ uor-r4 (ported)    VerdantUI OPFS pager ┄┄ (adoptable, not ported)
                          SpiralCore object-v1 ┄┄ R4/uor-r4   UOROBJ01 store ═══ uor-r4 (unwired)
                          Hologram/holohub ┄┄ R4 weights (none hosted)   Containers ┄┄ (0 refs)
 Layer 3  Kernels         uor-matmul ═X═ uor-r4 (removed D29)   Verdant/vTensor ═X═ (quarantined)
 Layer 2  Verification    LexLean ═══ lexlean-r4 (toolchain)   prism-code ═══ uor-r4 Studio (npx)
                          uor-foundation PRISM/Grounded ═══ uor-r4 (legacy router, tless)  verify_trace ─ 1 test
 Layer 1  Identity        uor-addr 0.2.0 ═══ uor-r4 (graphs)   uor-addr 0.4 ┄┄ (weights: aspiration)
 Layer 0  Vocabulary      uor-framework ontology, ring Z/2ⁿZ ┄┄ R4 (no ring ops called)
 Side     Mathematics     UOR Atlas (E8 in LexLean) ┄┄   f1 (RH) ┄┄   UTQC/TF1 (cited, TF1 not found)

 ═══ real code dependency or vendored copy     ═X═ was real, now removed or banned     ┄┄ doc mention / aspiration only
```

### 3.2 Timeline of the UOR ↔ R4 join

| Date | Event | Source |
|---|---|---|
| 2026-02-16 | uor-framework first commit (Flom), independent of Casey | s2-origin |
| 2026-05-12 / 20 | uor-addr first commit / v0.1.0 | uor-core-07 |
| 2026-05-23 | First UOR code in Casey's repos: PR #1 from afflom into prime-router (UOR attestation, multihash, JCS); uor-framework relicensed Apache-2.0 → MIT at 51c0138, the rev uor-r4 still pins | early-routing-21; uor-core §5 |
| 2026-06-09 / 10 | uor-r4 created: "Integrate official uor-addr"; "Rebase project under official UOR framework and Prism model standards" | s2-origin |
| 2026-08-11 / 12 | uor-matmul declared R4's exact-matmul owner (#621/#622); tropical routing NEGATIVE (#626); "port the discipline, not the crates" for UTQC (#625) | uor-core §5 |
| 2026-10-13 | D27 "Rust first, and the uor-foundation ecosystem as the shared floor" | DECISIONS.md:152; s2-sep-oct |
| 2026-10-19 | D29 legacy-crate repair removes uor-matmul and model-source from the workspace | Cargo.toml:84-87 |
| 2026-10-26 / 28 | SpiralCore exported from uor-r4; UOROBJ01 store extracted | spiralcore-14 |
| 2026-11-17 | uor-addr 0.3.0 (safetensors) and 0.4.0 (BLAKE3 canonical); uor-r4 stays on 0.2.0 | uor-core-08 |
| 2026-11-22…25 | D90 (Linux 6.18.7 via stitch v86), uor-r4 "5-repo integration" A1–A5 (stitch, vRAM port, verdant-studio backend, verdant-3d), vTensor quarantine | infra-24, -30…-35 |
| 2026-12-05 | uor-r4 adopts `uor/template-contract/2` | infra-38 |
| 2026-12-08 / 12 | R4 copies stitch v86 binaries; adds BroadcastChannel "Stitch P2P" and VM router | infra-33 |
| 2026-12-11 / 12 | Hologram wraps lexlean-r4's HoloV13 Qwen runtime as "r4-engine", then supersedes it with its own LexLean engine | hologram-research-04 |

### 3.3 Dependency matrix (component × R4 / uor-r4 / lexlean-r4)

Census by `depmatrix.sh` over tracked files (manifests, vendored dirs, code, docs) plus provenance files read by hand. Heads: R4 @7252cc3, uor-r4 @55cbc3b24, lexlean-r4 @fee82f8a. Legend: **REAL** = in a manifest or invoked toolchain on a built path; **VENDORED** = copied or ported source/binary in-tree; **REMOVED** = was REAL, now out of the build; **DOC** = named in docs/comments only; **none** = zero references.

| Component | R4 (Casey-allard/R4) | uor-r4 | lexlean-r4 |
|---|---|---|---|
| uor-framework / `uor-foundation` 0.5.2 | none (6 files say "UOR-Foundation/uor-r4", the repo, not the crate) | **REAL**: git rev 51c0138 in root `[patch.crates-io]`, `uor-r4-wasm-router`, `uor-r4-router` (legacy-engine feature) | DOC (14 code files name it; no manifest entry) |
| `uor-foundation-verify` | none | **REAL** dev-dep, called in 1 test (`tless_uor.rs:1882`) | none |
| uor-addr | none | **REAL** 0.2.0 git 165b51e (`uor-r4-graph-format`; router behind legacy-engine) + **VENDORED** `third_party/uor-addr-0.2.0` (`uor-r4-core`) | DOC (6 code mentions) |
| uor-prism 0.4 | none | REAL (transitive via uor-addr 0.2.0) | none |
| uor-matmul | none | **REMOVED** by D29 (19 Oct): manifest survives in excluded `uor-r4-model-source`; provenance field in `release_bundle_packager.rs:84` | none |
| LexLean | none | VENDORED (`uor-r4-mvm/src/lexlean_admission.rs`; Foundry `.lex.tex` models) | **REAL** (the whole toolchain: `.lex.tex` → Lean → Rust/wasm) |
| PrismPM | none | VENDORED (Studio core `core/src/holo/` "verbatim from the pinned commit") | REAL (template contract, 116 docs) |
| prism-code | none | REAL tool (Studio shells out to `npx prism-code@0.11.1`) | DOC |
| Foundry | none | **VENDORED** (`web/studio/` = foundry @ea917b8, incl. `PrismR4.lex.tex`) | DOC |
| UORust | none | none | DOC (lift-register idea, 11 code mentions) |
| prism-devrel / mnist / f1 / GNAF | none | DOC only (prism-devrel 6, f1 2, GNAF in archive audit, mnist 0) | DOC (prism-devrel 6) / none |
| UOR Atlas / UTQC / TF1 | none | DOC (13 docs; TF1 clause ids in issues and `estimation_ladder.rs`) | none |
| verdant-studio | none | **VENDORED** (`verdant_studio.rs` 852,859 B in `core.wasm`) | none |
| verdant-engine | none | VENDORED-adapted (`verdant-3d-template.mjs` constants) | DOC (3) |
| VerdantUI | DOC ("inspired by" comment in `wasmSimdTernaryKernel.ts`) | DOC + governance (`uor/template-contract/2` adopted 5 Dec) | none |
| vTensor | none | DOC (quarantine: "MUST NEVER be added") | DOC/re-implemented idea (R4-70 "Zero-Float vTensor Certified Storage Planner" in LexLean) |
| afflom/vRAM | none (8 "vRAM" hits are GPU VRAM) | VENDORED-ported (`vram_store.rs`, `vram-store.mjs`) | none |
| afflom/containers | none | none | none |
| afflom/stitch | **VENDORED** 5 binaries (v86, SeaBIOS, VGABIOS, Linux bzImage), byte-identical; "Stitch P2P" is a BroadcastChannel stub | **VENDORED** (Prism id generated from stitch 68a9222; v86 assets pinned by URL to 1607d53; `stitch-network.mjs` port; 2-of-3 packs) | VENDORED-reimplemented (`stitch_fabric.rs`, `stitch/xor-2-of-3/1`) |
| tinylabscom/mvm | none | DOC (one smoke script under `projects/spiralcore/wire/`) | DOC (1) |
| RV64 `uor-r4-mvm` | VENDORED (built `public/vm/pkg-mvm/uor_r4_mvm_bg.wasm`, no source) | **REAL** workspace crate, vendored from lexlean-r4 @288e2677 | **ORIGIN** (`crates/wasm/src/mvm*.rs`) |
| SpiralCore (transfer library) | none (7 code hits are the v63 geometry convention and an MVM "SpiralCore" vsock name) | ORIGIN of the export (26 Oct); no dependency on R4-Laboratories/SpiralCore | DOC (naming: "SpiralCoreNet" vsock) |
| Hologram (`uor-hologram`) | none | **REAL** `uor-hologram` 0.12.1 git 2bda6a9 in Studio core (built separately, excluded from workspace) | DOC (HoloV13 naming); Hologram builds lexlean-r4's runtime (reverse dependency) |
| holohub.io / hologram-compute | none | none | none |
| kappa-registry (R4-Laboratories) | none | REAL tool (`xtask/src/kappa.rs` publishes κ pins) | none |

Reading: R4 has **no** real UOR dependency at all; its UOR content is binaries copied from stitch and lexlean-r4 and words in comments. uor-r4 is the only consumer of UOR crates, and the live ones serve its historical router and graph formats, not its current model lines. lexlean-r4's real dependency is the LexLean/PrismPM toolchain.

## 4. Canonical entries

Shared schema per PIPELINE.md plus Claims vs evidence, Lineage, Lesson. Repo tags: UF = uor-framework @c513e31; UA = uor-addr @4ce8ebb; UM = uor-matmul @e295635; U4 = UOR-Foundation/uor-r4 @55cbc3b24; R4 = Casey-allard/R4 @7252cc3; LR = lexlean-r4 @fee82f8a; LL = lexlean @8d3ab0a; FD = foundry @a2fb25d; ST = stitch @1607d53; SC = SpiralCore @eae2160e.

### L-ECOSYSTEM-01: UOR ontology and generated vocabulary
- Aliases / version names: "UOR Framework", crate `uor-foundation` (tags v1–v7 Feb–Mar 2026, reset to v0.1.0 on 17 Mar, now v0.5.2 of 23 May); Zenodo 10.5281/zenodo.19068826; theory-deferred register.
- What it is: one Rust source (`spec/src/namespaces/`) declares an OWL ontology (34 namespaces, 471 classes, 948 properties, 3,559 individuals) layered Kernel (`u`, `schema`, `op`) → Bridge (`query, resolver, partition, observable, homology, cohomology, proof, derivation, trace, cert`) → User (`type, morphism, state`); codegen emits 452 Rust traits + 19 enums, Lean 4 structures, JSON-LD and SHACL.
- Problem it targets: one machine-checkable name space for objects, transforms and verification artefacts across Rust, Lean and RDF.
- Where: UF `spec/`, `codegen/`, `lean-codegen/`, `foundation/src/{enforcement.rs, pipeline.rs}`; `docs/theory_deferred.md`.
- Evidence: counts VERIFIED-CODE (uor-core). Lean side: 28 files, 39,121 lines, 0 theorems, 11 `example`, 0 sorry (VERIFIED-CODE). Cohomology/sheaf/operad/stream classes (20) have no computable implementation ("orphan by design", VERIFIED-DOC).
- Baseline / control: none (a vocabulary).
- Status: live; consumed by uor-r4 only through the pipeline surface (L-03). Nothing in U4, R4 or LR uses the JSON-LD/SHACL outputs.
- Dates: 2026-02-16 first commit; v0.5.2 2026-05-23; Nov–Dec commits are docs/artwork.
- Why kept: D27 (13 Oct 2026) "Rust first, and the uor-foundation ecosystem as the shared floor" (U4 docs/integration/DECISIONS.md:152).
- Depends on / feeds: L-02, L-03, L-05 (uor-addr builds on it via `uor-prism`).
- What went wrong: vocabulary inflation: topological classes without computation; downstream constants named "Euler characteristic" (L-05).
- Claims vs evidence: (1) "the critical identity makes any computable function … expressible in neg, bnot" (UF docs/content/concepts/critical-identity.md) — **contradicted** (L-02 recheck: the generated group is the 512-element dihedral group of affine maps). (2) "546 conformance checks pass" (CHANGELOG 0.5.2) — supported as a DOC-CLAIM (checks are register completeness and shape, not theorems). (3) The ontology is "the shared floor" for R4 (D27) — **partly**: only `PrismModel`/`Grounded`/`verify_trace` types are used, by retired or historical code.
- Lineage: independent Flom project (Feb 2026) → joined Casey's work via prime-router PR #1 (23 May) → uor-r4 "Rebase under official UOR framework" (10 Jun) → D27 (13 Oct). Public site still advertises v0.3.1.
- Lesson: an ontology is a contract about names, not a computation; R4 adopted the name space but none of its algebra reached a model.
- Open questions: is R4 expected to consume the ontology beyond the pipeline types?

### L-ECOSYSTEM-02: The ring Z/2ⁿZ, the involutions neg/bnot and the critical identity
- Aliases: Witt level n (W8 = Z/256), `op:criticalIdentity`, D_{2ⁿ}, Q0 tables, `ByteRing`.
- What it is: R_n = Z/2ⁿZ with neg(x) = −x mod 2ⁿ and bnot(x) = 2ⁿ−1−x; neg(bnot(x)) = x+1. Three metrics: ring d_R, Hamming d_H, and their gap d_Δ; XOR/AND/OR lift to Braille address space, addition does not.
- Problem it targets: one carrier with both carry-free (Boolean) and carry-dependent (ring) structure explicit.
- Where: UF `docs/content/concepts/{ring,critical-identity,addressing}.md`; uses: stitch `docs/uor-primitives.md` (UOR `PrimitiveOp` programs over Z/2ⁿZ, n ∈ {8…128}); hologram-compute first commit `a66fb259` (`ByteRing`, Q0 tables).
- Evidence: RECHECKED-OK (`ring_e8.py`): neg∘bnot = succ on all 256 elements; ⟨neg, bnot⟩ has order 512 and every element is x ↦ ±x + c. Stitch: replayable ring-op jobs, simulation only (480 ops, 0 wasted vs 660/180 restart; DOC-CLAIM).
- Baseline: none.
- Status: live as vocabulary and in stitch/hologram-compute; **no R4, uor-r4 or lexlean-r4 code calls UOR ring operations** (grep).
- Dates: Feb–May 2026.
- Why it matters: it is the origin of the programme's habit of pairing a ring view with a Hamming/hypercube view (R4's ternary/XOR-popcount serving, the "Hamming sign identity"), but the link is conceptual.
- Depends on / feeds: L-01; stitch jobs (L-22); hologram-compute (L-26).
- What went wrong: universality overclaim (L-01).
- Claims vs evidence: "any computable function on R_n is expressible in neg, bnot" — **contradicted** (affine maps only). "Named identities verifiable by exhaustive enumeration at Q0" — untested in Lean (no theorems), plausible.
- Lineage: UOR byte-ring (Feb) → stitch replay programs (Nov) and hologram-compute Q0 tables (Mar); no R4 descendant.
- Lesson: the critical identity is a neat fact about two reflections; it is not a basis for computation, and R4 should not cite it as one.
- Open questions: none.

### L-ECOSYSTEM-03: PRISM pipeline — `PrismModel` / `run_route` / `Grounded<T>` / `Certify<I>`
- Aliases: PRISM ("Polymorphic Resolution and Isometric Symmetry Machine"), Define → Resolve → Certify, ψ-pipeline, `prism_model!`/`axis!`, `FoundationClosed`, `HostBounds` (ADR-018/060).
- What it is: an application declares a `Route` (const `TermArena` of foundation terms); `PrismModel::forward` is exactly `run_route::<H,B,A,Self>(input)`: build `Validated<CompileUnit>`, run 6 preflight checks and 7 reduction stages, return a sealed `Grounded<Output>` carrying a `GroundingCertificate`, bindings, Witt level, an FNV-1a `unit_address` (memoisation) and a trace. `Certify<I>` façades return `Result<Validated<Cert>, Witness>`; inhabitance deciders are 2-SAT and Horn-SAT with an impossibility-witness catch-all.
- Problem it targets: make "this output came from a declared, closed route over a typed input" a type-level fact.
- Where: UF `foundation/src/pipeline.rs:3432-3520`, `enforcement.rs`; U4 `crates/uor-r4-wasm-router/src/tless_uor.rs` (`UorTlessModel: PrismModel`, default build), `crates/uor-r4-router/src/lib.rs` (`R4Axis`, legacy-engine only).
- Evidence: VERIFIED-CODE. RECHECKED-OK: `uor-r4-router` Cargo `legacy-engine = ["dep:uor-addr"]`, description "historical UorR4Router engine is preserved behind the non-default legacy-engine feature".
- Baseline: none.
- Status: live in the crate; in R4 lines: **historical**. No current model line (M1, stack, Butterfly V4, D97 ternary, Hopf-MoE, Q31) mints a `Grounded` value (uor-r4-code-23).
- Dates: crate v0.5.0–0.5.2 May 2026; U4 router retired with the core API change (#2345, Oct).
- Why kept / dropped: kept as D27's floor; the router engine using it was retired, not the pipeline.
- Depends on / feeds: L-01, L-04; TLA transformerless predictor (archive).
- What went wrong: survey 03 called it "the certified routing layer of the served artifact"; it wraps only the retired router and the Phase-A transformerless predictor.
- Claims vs evidence: "certified routing layer of the served artefact" (survey 03, 00-plan) — **contradicted** for the current product. "`Grounded` cannot be forged" (concepts/grounded-wrapper.md) — **partly**: true for `Grounded` inside one Rust program; it is type-level provenance, not a cross-machine attestation.
- Lineage: prime-router UOR attestation endpoint (May, L-05) → uor-r4 `UorR4Router` PrismModel (Jun–Sep) → retired (#2345, Oct); `tless_uor.rs` survives in the default build as a historical engine.
- Lesson: a type-level guarantee helps only on the path that ships; R4 adopted it on the path that was later retired.
- Open questions: should any current line (e.g. the M1 discrete server) be wrapped as a `PrismModel`, or is the pipeline formally retired for R4?

### L-ECOSYSTEM-04: Certificates and `verify_trace`
- Aliases: `uor_foundation_verify::verify_trace`, `enforcement::replay::certify_from_trace`, TC-05 replay equivalence, "certificate replay".
- What it is: `verify_trace(&trace)` = `certify_from_trace(trace)`: checks non-empty, strictly increasing and contiguous step indices, no zero `ContentAddress` target, then copies the trace's stored `ContentFingerprint` and Witt level into a fresh `Certified<GroundingCertificate>`. "The verifier does not invoke any hash function; it copies the fingerprint through unchanged."
- Problem it targets: a `no_std`, hash-agnostic round trip `verify_trace(&g.derivation().replay()).certificate() == g.certificate()`.
- Where: UF `uor-foundation-verify/src/lib.rs`; `foundation/src/enforcement.rs:19640-19689` (certify_from_trace), `:19404-19440` (`Trace::try_from_events`), `:7436` (`ContentFingerprint::from_buffer`), `:21060+` (`#[doc(hidden)] pub mod __test_helpers`); U4 `crates/uor-r4-wasm-router/src/tless_uor.rs:1882`.
- Evidence: RECHECKED-OK (body read; passthrough comment verbatim). RECHECKED-OK: the only call in U4 crates is the test at `tless_uor.rs:1882`. **New (RECHECKED-DIFFERS from the "forged outcomes are structurally impossible" framing):** `Trace::try_from_events(events, witt_level_bits, content_fingerprint)` is `pub` and accepts a caller-chosen fingerprint; `ContentFingerprint::from_buffer` is `pub const`; `TraceEvent::new` is `pub(crate)` but `__test_helpers::trace_event` is a `pub fn` in a `pub` (doc-hidden) module. A downstream crate can therefore build a well-formed trace carrying any fingerprint, and `verify_trace` will return a certificate for it.
- Baseline: none.
- Status: live in the crate; in U4 a dev-dependency exercised by one test; in R4 and LR: none.
- Dates: v0.2.2 "T5 fingerprint passthrough" (crate history); U4 test added in the TLA era (Aug–Sep 2026).
- Why kept: D27 floor.
- Depends on / feeds: L-03.
- What went wrong: the word "certificate" travelled further than the check. A replayed certificate proves trace well-formedness and fingerprint equality *by construction*; it does not recompute the route, re-hash the input, or detect a forged trace.
- Claims vs evidence: "certificate replay" / "certified routing" in R4 planning (survey 03, 00-plan) — **unsupported** (nothing is recomputed; not on a serving path). Certify-trait docs "forged outcomes are structurally impossible" — **contradicted for `GroundingCertificate` via `verify_trace`** (public constructors above; the claim holds for the sealed `Certify` façades' own outputs).
- Lineage: TLA/R4G1 certificate story (Aug–Sep) → one test survives; later R4 verification moved to recomputation gates (0-diff replay, SHA-256 of `UORLUT01`, uor-r4-gapfill-04).
- Lesson: verification must recompute (re-hash with uor-addr, re-run the integer forward pass); a passthrough certificate is bookkeeping.
- Open questions: is the public `try_from_events` with an arbitrary fingerprint intended (it documents itself as the downstream constructor)?

### L-ECOSYSTEM-05: κ-labels (uor-addr / UOR-ADDR) as the shared identity convention
- Aliases: κ-label, kappa, `<alg>:<hex>`, σ-axis, ψ₉, UOR-ADDR JSON realization, "UOR digest", multihash identity, `WorkloadAddress`, Prism id, κ pins / Kappa Distribution registry.
- What it is: κ(x) = H(canon_F(x)); five σ-axes: blake3 and sha256 (71-byte labels), sha3-256 (73), keccak256 (74), sha512 (135). Realizations: JSON (RFC 8785 + NFC), deterministic CBOR, canonical S-expressions, XML-C14N subset, ASN.1 DER, UOR ring elements, code-module AST, schema.org/in-toto admission predicates, GGUF/ONNX/safetensors (L-07). Each `address()` runs a `PrismModel` and returns a TC-05 witness. Bindings: C ABI (Cortex-M4 no-alloc), WASM component, npm, PyPI.
- Problem it targets: equivalent data → one identity across serialisations, hosts and languages.
- Where: UA `crates/uor-addr/src/hash.rs:1-40`; uses: stitch Prism id (sha256 over uor-addr canonical JSON), mvm `crates/mvm-core/src/workload_address.rs:3-4` (`sha256(JCS(NFC(workload_ir)))`), Containers (BLAKE3 axis), LexLean/prism-code/Foundry (`blake3:`), prime-router `/api/uor/attest` (May), U4 `third_party/uor-addr-0.2.0` and git pin, U4 `xtask/src/kappa.rs` (κ pins to R4-Laboratories/kappa-registry).
- Evidence: label lengths RECHECKED-OK by arithmetic (`blake3:`/`sha256:` 7 + 64 = 71; `sha3-256:` 9 + 64 = 73; `keccak256:` 10 + 64 = 74; `sha512:` 7 + 128 = 135). mvm address RECHECKED-OK. uor-addr tests (361 across 22 binaries; 19,074 NFC vectors × 5) DOC-CLAIM. Lean: RECHECKED-OK that `VERIFICATION.md:253-256` says `lake build UorAddr` fails and the theorems are "stated, not yet checked by CI".
- Baseline: none.
- Status: live (v0.4.0, 17 Nov). In U4: v0.2.0, ≈28 call sites (`json::address_blake3`, `cbor::address_blake3`) for R4G1 graphs and TLA artefacts. In R4: none. In LR: its own BLAKE3/SHA κ store (L-06).
- Dates: first commit 2026-05-12; v0.2.0 2026-05-24; v0.3.0/0.4.0 2026-11-17.
- Why kept: mvm ADR-062: "UOR-ADDR supplies typed canonical identity, not compression or access rights."
- Depends on / feeds: L-03 (via uor-prism); L-06, L-07, L-22, L-23, L-24, L-26.
- What went wrong: Lean stated but not built; two incompatible canonical-JSON orderings inside stitch (UTF-16 in `docs/canonical-json.md` vs UTF-8 + NFC for κ); `cbor/mod.rs` doc still says SHA-256 is the default after 0.4.0.
- Claims vs evidence: "the same 71-byte κ-label byte-for-byte across bindings" — supported (DOC-CLAIM with vectors; mvm independently pins 12 published fixtures, VERIFIED-CODE). "uor-addr Lean proofs" — **unsupported** (do not build). "R4 artefacts are κ-addressed" (survey framing) — **partly**: graphs and TLA artefacts in U4 only.
- Lineage: prime-router multihash attestation (23 May, PR from afflom) → uor-addr v0.1 (20 May) → uor-r4 "Integrate official uor-addr" (9 Jun) → BLAKE3 canonical (17 Nov); U4 frozen at 0.2.0.
- Lesson: κ is the one UOR idea every infrastructure repo really shares; R4 should adopt it at the current version for weights and receipts, or stop using the word.
- Open questions: upgrade U4 to uor-addr 0.4 (API and label changes) or keep 0.2.0 frozen?

### L-ECOSYSTEM-06: The identity map — hash-scheme fragmentation across R4 artefacts
- Aliases: "four hash schemes in R4 artifacts" (uor-core), "which one is canonical?" (survey 05).
- What it is: the same artefact family is named by different functions:
  1. **BLAKE3 κ** — uor-addr ≥0.4 (all realizations), uor-addr 0.2.0 `address_blake3` (U4 graphs), LexLean/prism-code/Foundry, Containers, Hologram/holohub, LR `HoloKappaStore`.
  2. **SHA-256** — uor-addr 0.2.0 `address()`; uor-matmul `uor-addr-1` manifests (JCS + NFC + SHA-256); stitch Prism id; mvm `WorkloadAddress`; SpiralCore object-v1 (SHA-256 of "spiralcore.object.bytes.v1\0" ‖ len ‖ bytes); `UORLUT01` whole-file check; `.holo` per ADR-017 (UORC SHA-256 chain); LR `holo_kappa_store.rs:14` (`sha2::Sha256`).
  3. **BLAKE2b-96** — UOROBJ01 object store node ids (U4 `crates/uor-r4-object-store/src/record.rs:3` "scale ‖ BLAKE2b-96 ‖ payload"). No BLAKE2b exists in uor-addr.
  4. **FNV-1a** — uor-foundation `Grounded.unit_address` (memoisation only).
  5. **(new) 64-bit FNV/Murmur-style dual hash** — R4's `kappaDigest = "kappa:" + canonicalHex64(seed, parts)` (R4 `src/engine/telemetry.ts:122-136, 504`): offset basis 0x811c9dc5, FNV prime 0x01000193 and Murmur constants; not cryptographic and not uor-addr.
- Problem it targets: none; it is the absence of one decision.
- Where: as listed.
- Evidence: RECHECKED-OK for 2 (LR sha2 import, uor-matmul authorities), 3 (record.rs:3), 5 (telemetry.ts read). BLAKE3-canonical commit RECHECKED-OK: UA `6d84385` 2026-11-17 "Make BLAKE3 the canonical hash (0.4.0)", reason "Prism, PrismPM, Hologram and the hub all address content as blake3:<64hex>. uor-addr was the exception."
- Baseline: none.
- Status: live (unresolved).
- Dates: Nov 2026 churn: `.holo` BLAKE3 → dual BLAKE3+SHA-256 (ADR-015) → SHA-256 UORC (ADR-017, 13 Nov) → single manifest identity (ADR-019, 25 Nov) while uor-addr moved to BLAKE3 (17 Nov).
- Why kept / dropped: never decided for R4.
- Depends on / feeds: L-05, L-07, L-22, L-25, L-26.
- What went wrong: a weight file cannot be checked end-to-end from object store to κ-label without re-hashing under another function; R4's "κ" is a display label.
- Claims vs evidence: "four hash schemes in R4 artefacts" (uor-core) — **RECHECKED-DIFFERS**: five, counting R4's non-cryptographic `kappaDigest`; SHA-256 itself appears in three incompatible framings (plain bytes, domain-separated with length, canonical-JSON manifest). "κ means BLAKE3" (uor-addr 0.4 commit) vs "BLAKE3 survives nowhere" (PrismPM ADR-017) — **contradiction**, see §6.
- Lineage: multihash pluralism (prime-router, May) → per-repo choices (Aug–Nov) → uor-addr BLAKE3 canonical (17 Nov); R4 lines never converged.
- Lesson: pick BLAKE3 over a uor-addr canonical form, with Bao-verifiable per-tensor leaves, and make every other id a cache key derived from it.
- Open questions: is BLAKE3 the answer for R4 (upstream's answer), and should UOROBJ01 move off BLAKE2b-96?

### L-ECOSYSTEM-07: Weight-file addressing (flat Merkle skeleton) and κ-addressed weight streaming
- Aliases: ADR-060 realizations (GGUF v3, ONNX IR, safetensors), "flat Merkle skeleton", κ block lists, `kappa-tree.mjs`, Qwen manifest with BLAKE3 + SHA-256 per shard.
- What it is: canonical form = header + metadata KVs sorted by key + tensor infos sorted by name with recomputed canonical offsets, every variable-length leaf replaced by its streamed 32-byte BLAKE3; κ = H(skeleton). Skeleton size scales with tensor count, not model size. A tensor has the same leaf in GGUF and safetensors when bytes match, and (since 0.4.0) the leaf is its own `blake3:` address and Bao root, so ranged reads verify per tensor.
- Problem it targets: weight identity independent of container layout; per-tensor verification from any copy.
- Where: UA `crates/uor-addr/src/{gguf,onnx,safetensors}/mod.rs`; Hologram `kernels-trial/tools/browser/blocks.js`, `shell/kappa-tree.mjs`; FD `studio/model/objects/qwen38-flash-next.manifest.json`; LR `holo_kappa_store.rs`, `stitch_fabric.rs`.
- Evidence: VERIFIED-CODE (structure); tests against real models DOC-CLAIM; Lean statements not CI-checked. Hologram streams Qwen3-0.6B through holohub κ block lists (VERIFIED-CODE, throughput UNVERIFIED).
- Baseline: none.
- Status: live upstream; **not used by R4 or U4 served weights** (`.uor-lut`, `UORLUT01`, ternary packs, V13 packs have SHA-256 or Stitch manifests, no κ skeleton).
- Dates: GGUF/ONNX 2026-05-22; safetensors 2026-11-17.
- Why kept: n/a (never adopted).
- Depends on / feeds: L-05, L-06, L-22, L-26.
- What went wrong: the ready-made answer to "identity of weights" arrived (17 Nov) after U4 froze its uor-addr pin; the Studio "download and host" flow has no κ check.
- Claims vs evidence: "per-tensor Bao-checkable leaves" — supported in design (DOC/VERIFIED-CODE), untested in any R4 path.
- Lineage: uor-addr model realizations (May) → BLAKE3 leaves (Nov) → Hologram/holohub κ block streaming (Dec); R4 weight delivery went the Stitch/SHA-256 way instead (lexlean-r4 R4-31/50/66).
- Lesson: export R4 weights once as safetensors/GGUF and they get a κ and per-tensor proofs for free; this is the cheapest real UOR adoption available.
- Open questions: should the native `UORLUT01` format get its own uor-addr realization?

### L-ECOSYSTEM-08: κ-composition "CS-G2 … CS-E8"
- What it is: composite κ-labels via byte normal forms named after exceptional groups: G2 = lex-min-first concatenation; F4 = bitwise-complement lex-min; E6 = `first_byte mod 9` tag; E7 = S₄ quarter-permutation lex-min (24 elements); E8 = identity.
- Problem it targets: order-invariant addresses for bundles and manifests.
- Where: UA `crates/uor-addr/src/composition/mod.rs` (since v0.2.0).
- Evidence: VERIFIED-CODE (uor-core). No Lie-theoretic structure is computed.
- Status: live; not used by R4/U4 (U4 #625: call uor-addr directly if ever needed).
- Claims vs evidence: "five categorical operations on the Atlas image inside E₈" (ADR-061) — **unsupported** as mathematics (the operations are sorting, complement and a mod-9 tag).
- Lineage: ADR-059/061 "Atlas inside E8" framing → uor-addr v0.2.0; no R4 descendant.
- Lesson: keep R4's E8 (H4 ⊕ φH4 lattice geometry) verbally separate from these labels.
- Depends on / feeds / dates / what went wrong: L-05; 2026-05-24; naming risk only.
- Open questions: none.

### L-ECOSYSTEM-09: uor-matmul exact GEMM ("decode the code, accumulate exactly, encode once")
- Aliases: uor-matmul v0.1.0, C1–C6, CD-* byte-identity gates, "matrix multiplication reverse-engineered for the transformerless architecture" (Casey, #622).
- What it is: C = Σ_p a_ip · d(c_pj) accumulated in an accumulator whose width is a compile-time function of element type and declared `MAX_K_BITS` (i8 → i128, i64 → `Limbs<3>`), then encoded once (`Wrapping` reproduces any w-bit accumulator because Z → Z/2ʷ is a ring homomorphism; `Saturating` gives the true value). Kernels: portable, AVX2, AVX-512 VNNI, NEON, WASM SIMD128.
- Problem it targets: deterministic, substrate-independent, overflow-free products.
- Where: UM README, ARCHITECTURE.md, ANALYSIS.md, `crates/uor-matmul-{core,codec,kernels,gemm}`; U4 `crates/uor-r4-model-source/Cargo.toml:29-32` (excluded), `release_bundle_packager.rs:84`.
- Evidence: i8 n=1024 37.7 vs matrixmultiply f32 43.3 Gmac/s; i32 29.1 vs ndarray 0.21 (DOC-CLAIM, ledger level `open`). Adversarial review: 8 API-reachable defects, 6 invisible to gates; "CB-05 — the two wasm configurations agree — was asserted by a cargo build" (DOC, ANALYSIS.md). RECHECKED-OK: D29 removal comment at U4 Cargo.toml:84-87 and graph-cli Cargo.toml:39-40 ("uor-matmul is excluded under D29").
- Baseline: matrixmultiply, ndarray, nalgebra.
- Status: live library; **REMOVED** from U4's graph (19 Oct).
- Dates: 2026-07-24 initial; adopted by U4 11–12 Aug; removed 19 Oct.
- Why dropped: CHARTER §3.3 / D25 / D30 "No dense matrix multiplication or GEMM anywhere … including wrappers"; D29 "No banned mechanism in any compiled or loaded module". D97 (7 Dec) allows float matmul in training-only code, which reopens a lawful training-side role (no decision record).
- Depends on / feeds: L-10, L-11, L-12; Verdant (L-20) is its live downstream consumer.
- What went wrong: a library built *for* the transformerless architecture was banned by that architecture's own charter two months later, because the charter defined "no matmul" by mechanism name rather than by what a layer computes.
- Claims vs evidence: "uor-matmul owns exact matmul/accumulation for r4" (#621, 12 Aug) — **superseded** (D29). "The two wasm configurations agree" (CB-05) — was **unsupported** until fixed with planted-defect checks.
- Lineage: uor-matmul (Jul) → U4 adoption #621/#622 (Aug) → tropical NEGATIVE #626 (Aug) → D29 removal (Oct) → Verdant uses it (Nov).
- Lesson: an exact integer GEMM is the right training-side and teacher-side tool; banning it by name cost R4 its deterministic reference arithmetic.
- Open questions: does D97 readmit uor-matmul for training/teacher code?

### L-ECOSYSTEM-10: Codebook table path, zero-decode contraction and one-hot-as-bitwise
- Aliases: tabulation, `Book<256,8>`, column/row "collapse", Verdant `Grid<16>` zero-decode, vRAM `contractWord`.
- What it is: for codebook weights, T[i][p][c] = Σ_t A[i, p·Bk+t]·decode(c,t) once per block; then C[i][j] = Σ_p T[i][p][index(w[p][j])] — one table read + one add per codeword, no multiply in the column loop; exact only because accumulation is exact. Verdant contracts directly over packed codes; vRAM replaces a one-hot (64×2)·(2×64) product by `a ⊕ ((a ⊕ b) ∧ mask)` with Lean theorems `contractWord_bit`, `contractWord_oneHot`.
- Problem it targets: inference on VQ/ternary weights at the cost of indexing.
- Where: UM README "table path"; VE `app/src/Tensor.lex.tex:309,372`; VR `device/proof/runtime/Laws.lean:8-20`.
- Evidence: `Book<256,8>` vs own packed AVX2 on pre-decoded weights: 64×1024×4096 63.9 vs 24.9 Gmac/s (2.6×); 1×1024×4096 8.4 vs 1.1 (7.2×) (DOC-CLAIM, `open`). vRAM word kernel 33.72 → 0.22 µs/page (DOC-CLAIM; theorems VERIFIED-CODE).
- Baseline: own packed path; vRAM coded_gemm path.
- Status: live upstream; not used by R4/U4.
- Dates: Jul–Aug (UM); Nov (VE, VR).
- Depends on / feeds: L-09; R4's ternary XOR/popcount serving is the same algebra (D97 reading of §3.3).
- What went wrong: no decision record says whether a ternary/E8 table path is lawful under CHARTER §3.3 (for Sign/Ternary codecs the T-table entries are ±a; for the E8 table, entries {0, ±16, ±32} are shifts, so the path can be multiply-free end to end — inferred).
- Claims vs evidence: "no multiply in the column loop" — supported (operation census + emitted-instruction read, DOC). "Multiply-free end to end for ternary/E8" — untested in R4.
- Lineage: UM tabulation (Aug) → Verdant zero-decode (Nov) → vRAM proved bitwise selection (Nov); parallel, independent R4 lines (D10 4-bit LUT GEMV, D97 popcount).
- Lesson: the R4 serving kernel and the UOR table path are the same idea; R4 rebuilt it instead of importing it.
- Open questions: is a ternary/E8 table path admissible as served code under §3.3 + D94 + D97?

### L-ECOSYSTEM-11: (max,+) tropical selection and the zero-temperature bridge
- Aliases: `Trop<E>`, `gemm_selected`, argmax witness, `tropical-route-dormant`, f1 R7.
- What it is: semiring with ⊗ = widening integer add, ⊕ = max; accumulator has no depth term; `gemm_selected` writes the argmax index with smallest-index ties. f1's characteristic-1 chapter states the limit lim_{β→∞} (1/β) log ρ(e^{βW}) = max cycle mean (R7: −2.462 at β=1, −2.5000 from β=5); equivalently log-Σ-exp at inverse temperature β tends to max.
- Problem it targets: exact squash-free selection with a witness — "where a transformer's selection lives once the softmax is gone".
- Where: UM `uor-matmul-core/src/tropical.rs`; f1 `docs/characteristic_1_constructions.md` §4; U4 `crates/uor-r4-graph-cli/tests/tropical_2hop_626.rs` (not built).
- Evidence: U4 #626 (12 Aug, pre-registered): NULL 8.5701 bits/token, top-1 0.0620; 1-hop tropical 14.5113 / 0.0044; 2-hop 14.5171 / 0.0044 (VERIFIED-LOG, archive markdown). Gate failed: "the E_f seat carries no route-composable token signal at ANY hop count".
- Baseline: unigram NULL.
- Status: live in UM; **abandoned (dormant)** as R4 routing.
- Dates: 2026-08-12.
- Depends on / feeds: L-09; R4's no-softmax selection (other themes).
- What went wrong: the semiring worked; the compiled transition graph it composed was dominated by self-transitions and its transition term was argmax-neutral (stated in the test header).
- Claims vs evidence: "tropical route composition improves next-token prediction" — **contradicted** (−0.0576 top-1, +5.94 bits). "softmax → max is the β→∞ limit" — supported (standard; f1 states it formally).
- Lineage: UM (Jul) → U4 #626 (Aug) → dormant; the idea resurfaces as R4's hard-selection reads.
- Lesson: R4's no-softmax rule is the β = ∞ end of a continuum; the thesis should present it that way and test the signal before the semiring.
- Open questions: none.

### L-ECOSYSTEM-12: E8 lattice codebook (uor-matmul) and κ-manifest identity
- What it is: `E8_I8: [[i8; 8]; 256]` (2,048 B): E8 scaled by 32, sorted by norm, truncated to 256, code 0 = origin. κ-manifest: artefact identity = κ of its canonical manifest (bulk arrays by digest), computed by `uor-addr-1` (JCS + NFC + SHA-256).
- Problem it targets: a verified 1-byte-per-8-weights codebook (0.125 B/weight) and identity that survives re-encoding.
- Where: UM `crates/uor-matmul-codec/src/e8.rs:31`, `codec/src/kappa.rs`; Hologram `e8cb` tier (hologram-research-16).
- Evidence: RECHECKED-OK (`e8census.py`): 256 distinct vectors, all in E8; shell census 1 (origin) + 240 (norm 2) + 15 (norm 4, of 2,160). New: the 15 norm-4 vectors are not closed under negation, so the codebook is not symmetric under x ↦ −x (15 is odd), let alone Weyl-invariant. U4 #395 E8-256 store recall@10 0.634 vs sign 0.541 at 288 bits (quoted in #622).
- Baseline: sign codes at matched bits.
- Status: live in UM; not used by U4/R4 (standing decision #622: any future static E8-256 store adopts `uor_matmul_codec::e8`).
- Dates: Jul–Aug 2026.
- Depends on / feeds: L-09, L-10.
- What went wrong: two E8 coordinate realizations coexist: UM's D8 ∪ (D8+½·1) and R4's E8 = H4 ⊕ φH4 (CHARTER §3.1); no map between them is recorded.
- Claims vs evidence: "E8 is the lattice it claims" (self-test) — supported. "A canonical E8 codebook" — **partly**: canonical as bytes, but the truncation to 15 norm-4 vectors by sort order breaks the lattice's symmetry.
- Lineage: UM e8 table → Hologram e8cb tier; R4's own E8 lines (orbit memory, E8P codecs) are separate (other themes).
- Lesson: a symmetric 256-codeword choice (e.g. 240 roots + 16 chosen by orbit) would keep the group action that makes E8 worth using.
- Open questions: why 15 norm-4 vectors by sort order?

### L-ECOSYSTEM-13: Honesty ledgers and the missing authorities (TF1, UorMatMul.lean, UTQC)
- Aliases: `some-true` / `build` / `open`, CONFORMANCE.md from `model/ledger.toml`, meta-gate CM-03, R1–R6 conformance register (U4), `frontier.toml` claim registers.
- What it is: every claim carries one level: `some-true` (reproduced from an authority, "Not established here"), `build` (constructed and oracle-checked, "not a proof"), `open` (measured, never asserted). Adopted by U4 (`model/ledger.toml`), LR, Verdant and Hologram/rule30 registers.
- Where: UM `model/ledger.toml`, `model/authorities.toml`; U4 `model/ledger.toml`; infra-38.
- Evidence: UM ledger 24 rows: 21 `some-true`, 3 `open`, 0 `build` (VERIFIED-CODE). Authorities: **UorMatMul.lean** (checksum "none") — not found in any of 38 checkouts; **TF1** "Formalization of the Transformer over the UOR Atlas" — not found anywhere, though U4 issues #457/#458/#462/#464 and `crates/uor-r4-graph-certify/tests/estimation_ladder.rs` cite its clause ids; **UTQC** (afflom/UOR-Atlas-UTQC) exists publicly, outside the checkouts. Circular provenance: UM cites U4's `OpKernel` as its no-multiply authority while U4 cited UM as exact-arithmetic owner.
- Status: live discipline.
- Dates: Jul 2026 (UM) → U4 adoption (#625, "port the discipline, not the crates") → template-contract/2 (5 Dec).
- Depends on / feeds: L-14, L-30.
- What went wrong: 21 of 24 "proved upstream" claims cannot be discharged by a reader; summaries read them as proved.
- Claims vs evidence: UM's 21 `some-true` rows — **untested** (authorities missing). The ledger itself — honest (it says "Not established here").
- Lineage: UTQC discipline → uor-matmul → uor-r4 R1–R6 → template-contract/2.
- Lesson: the honesty ledger is the most transferable thing UOR gave R4; it fails when the authority column points at files nobody can open.
- Open questions: where are TF1 and UorMatMul.lean?

### L-ECOSYSTEM-14: LexLean / PrismPM / prism-code — the proof and packaging stack
- Aliases: `.lex.tex`, closed lexicon, 16-stage `verify`, axiom policy audit, certificates A/B/E (translation validation), `lean4-prod`, PrismPM, `.holo`, prism-code (Lean kernel as WASM), `uor/template-contract/2`.
- What it is: LaTeX → Lean 4 compiler with no author-written axioms, `sorry` or `native_decide`; named roots extracted through Lean's compiler front end, lowered to a realization calculus and printed as Rust, each root with kernel-checked translation-validation certificates (printer and rustc outside the chain). PrismPM turns a model into crates, Core-Wasm guests, a View and a `.holo`; prism-code runs LexLean's front end and Lean's kernel in WASM in-process.
- Problem it targets: deployed bytes provably equal the specified computation.
- Where: LL; prismpm @df42915; LR (whole repo); U4 Studio (`npx prism-code@0.11.1`).
- Evidence: LexLean bootstrap at median 25× slowdown; PrismPM proposal #632: generated int8 dot ≈0.6 GMAC/s vs ≈15 for hand SIMD128 (overflow checks block vectorisation); in-tab kernel re-judge 58–163 ms per project; 15 release runs failed over ≈190 h (DOC-CLAIM). LR: proofs mostly closed instance checks (`decide`/`rfl` on fixtures); conformance gate stopped running the Lean kernel on 3 Nov (lexlean-r4-04, VERIFIED-LOG); BLAKE3 in pure Nat proved 18/35 vectors, case 18 (1,025 B) 89.92 s (lexlean-r4-05).
- Baseline: hand SIMD128; Lean native.
- Status: live (prism-code shippable; PrismPM SDK not production-accepted).
- Dates: LexLean 15 Aug; PrismPM 29 Aug; LR 21 Oct.
- Depends on / feeds: L-15, L-16, L-17, L-30; LR model slices (other themes).
- What went wrong: proving by evaluation (BLAKE3, forward passes on one input) does not scale; the gate that ran Lean was turned off in LR; proofs dominate on small enumerations.
- Claims vs evidence: "every claim kernel-checked" (template contract) — **partly**: true of models and translations; numerics, performance and network claims rest on tests. LR "35/35 BLAKE3 vectors proved" — **unsupported** (18/35 VERIFIED-LOG; the 35/35 list was added after Lean stopped running). "Serving must be integer-only for verification" (LexLean proposals) — supported (floats kernel-opaque; software float 30–47 ms/op to verify).
- Lineage: LexLean (Aug) → PrismPM (Aug) → Foundry (Sep) → lexlean-r4 port of M1 (Oct) → Hologram's LexLean Qwen engine (Dec).
- Lesson: bind fast integer kernels to small proved scalar references by contract; do not try to evaluate whole models or hashes in the kernel.
- Open questions: should LR's Lean gate be restored before the merge into uor-r4?

### L-ECOSYSTEM-15: The UOR Atlas (E8 formalisation; 12288/96/48) and the other "Atlases"
- Aliases: UOR-ATLAS-FORMAL-001, AtlasInstance, `Atl`, the "belt" 12288, 96 classes, 48-class instances; also "UOR Atlas" in uor-matmul (float NAF path), UTQC, f1 v0.21 ("the UOR Atlas formalized as facets of one {T,O}-object"), TF1.
- What it is: a kernel-checked formalisation (86 LexLean modules, 5,519 declarations) built on the E8 root system in 2×-scaled integer coordinates: 240 roots, 120 classes R/±1, class graph srg(120,56,28,24), 3,150 D4 blocks, 1,575 frames, 75,600 48-class AtlasInstances, |Aut| = 348,364,800 = |W(E8)|/2, stabiliser 4,608, groupoid, p-adic places, integer spectra. Parameters: O = 8, T = 3, stride 24, scope 4, **classes 96 = 4·24, context 128, belt 12288 = 96·128 = 48·256**.
- Problem it targets: a machine-checked foundation for the 96/48-class, 12288-cell structure used across UOR repos.
- Where: LL `examples/uor-atlas/src/*.lex.tex`; handwritten predecessor lexlean@599ec9552 `lean/uor-atlas/`.
- Evidence: RECHECKED-OK (`ring_e8.py`): 240 roots, 120 classes, degree 56, λ = 28, μ = 24 (so A² = 32I + 4A + 24J as the formalisation states); 12288 = 96·128 = 48·256; 348,364,800 / 75,600 = 4,608 exactly (orbit–stabiliser consistent with one Aut-orbit of instances). Counts 3,683 theorem records, 0 axioms (VERIFIED-CODE, prism-lexlean). Formalisation retracted T48, T57, F8–F11 and the "unique real solution" of S43 (a second real solution ≈ (3.19096, 0.73238, 1.61259)).
- Baseline: none.
- Status: live as a LexLean example; **no consumer in R4, U4 or LR** (U4 has 13 doc mentions; R4 0; LR 0).
- Dates: Oct 2026 (handwritten) → migration closed at LL `f972285`.
- Depends on / feeds: L-14; uor-matmul float path and UTQC by name only.
- What went wrong: "12288" and "96" are defined arithmetic products of the parameters, not E8 invariants; the Atlas has no Hopf or spherical-harmonic content; post-migration sources dropped the explanatory prose.
- Claims vs evidence: "12288/96/48 are E8 structure" (folklore across UOR repos) — **contradicted** (definitions from O = 8). "Atlas = E8 root geometry with W(E8)/±1 action" — supported. "The Atlas is R4's data structure" — **unsupported** (no code link; R4's geometry is H4/600-cell/Hopf, other themes).
- Lineage: UOR-ATLAS-FORMAL-001 document → handwritten Lean (Oct) → LexLean migration; the same word names four unrelated objects (§7 collisions).
- Lesson: formalisation found false statements in the source document; R4 claims about "the Atlas" should cite a theorem id, not the word.
- Open questions: what is R4's intended use of the Atlas, if any?

### L-ECOSYSTEM-16: Foundry Studio shell — Forge kernel, FA-96/97 MCP grants, FA-87 "Prism R4" route policy, semantic router
- Aliases: Prism Foundry, dyad renderer fork, `ForgeKernel.lex.tex` (FK-01…FK-09), `ToolGrant*.lex.tex`, `foundry-mcp-bridge`, `PrismR4.lex.tex`, `forge:route`.
- What it is: a serverless browser app builder: chat → model writes the app and its LexLean rules → prove in-tab (Lean kernel as WASM) → publish `.holo`. Forge kernel gates every step (never "proved" without proof; denial wins; no network without grant). FA-96/97: every MCP tool call proceeds only under a live, signed, scoped grant. FA-87 (f9c11cf, 14 Nov): "A chat turn is answered only by Foundry's own model in Prism, and Prism R4 refuses every route to another model before the request leaves the tab" (modes compiled/inprism/routed × engine/weights match). Semantic router: integer activation (exact match 1000, direct intent 32001), confidence fixed at zero.
- Problem it targets: a proved capability gate around a local model and its tools.
- Where: FD `app/src/*.lex.tex`, `verification/`; U4 `web/studio/` = FD @ea917b8 (RECHECKED-OK: `web/studio/foundry/studio/tools/foundry-model/r4/PrismR4.lex.tex` and `PrismR4Proofs.lex.tex` present).
- Evidence: models VERIFIED-CODE; 312 of 436 Foundry theorems are reflexivity vectors (prism-lexlean-15); in-tab kernel 0.46–0.54 s per project on one desktop Chromium (DOC-CLAIM). What is proved is the decision function over Boolean facts; signature checks are host JavaScript.
- Status: live upstream; U4 vendors a snapshot 22 merges behind, **without FA-96/97**; R4 none.
- Dates: Foundry 10 Sep; FA-87 14 Nov; FA-96/97 1 Dec (PR #275); U4 vendor point ea917b8.
- Depends on / feeds: L-14, L-26 (`uor-hologram`), L-22 (Prism id).
- What went wrong: the "R4" in "Prism R4" is a route policy, not the R4 model; the semantic router says itself it is "an explicit-relation, R4-compatible adaptation, not an imported learned R4 implementation".
- Claims vs evidence: "rules proved for every possible input" — **partly** (inputs are small encoded enumerations; prompt-to-rules is unproved, README says so). "Studio inference is governed by Prism R4" — supported for Foundry's own fixtures (OpenRouter `qwen/qwen3.8-flash`); U4's native R4 workers sit beside it, not under it.
- Lineage: Foundry (Sep) → U4 Studio import → R4's separate React Studio (Dec); owner intent: R4 Studio is the canonical one (Casey, 13 Dec).
- Lesson: the Forge kernel and FA-96/97 are the parts worth carrying into the canonical R4 Studio; the renderer fork is not.
- Open questions: when R4 and lexlean-r4 merge into uor-r4, does the Foundry shell stay or does the R4 Studio replace it?

### L-ECOSYSTEM-17: Certifying one kernel or model — mnist certified CNN and WASM-GEMM-GNAF
- What it is: mnist: ONNX `mnist-12-int8` written once in LexLean, emitted as safe Rust with certificates A/B/E; requantisation clamp((acc+bias)·M + 2³¹ + Z·2³² quot 2³², 0, 255). GNAF: Lean mechanisation aiming to certify a committed WASM GEMM binary globally optimal over 36 charged coordinates.
- Where: UOR-Foundation/mnist @515f75f; afflom/WASM-GEMM-GNAF @917306f.
- Evidence: mnist 10,000/10,000 agreement with onnxruntime int8 class (98.92%); 8.7 ms vs 66 µs per image (≈132×); kernel-checked forward pass on image 0 only; "accumulators never overflow is not a theorem" (DOC-CLAIM, gated). GNAF: terminal answer `WorkloadIncomplete`; 7,427 theorem decls, 0 sorry (VERIFIED-CODE).
- Status: mnist live (waits on LexLean #99); GNAF dormant since 16 Aug. Neither used by R4/U4/LR.
- Claims vs evidence: "deployed bytes are provably the computation" — supported for structure; per-input proofs do not scale. "Global optimality" — **untested** (`WorkloadIncomplete`).
- Lineage: GNAF (Aug) → mnist (Oct) → LexLean proposals for an integer inference engine (Nov) → Hologram LexLean Qwen (Dec).
- Lesson: certification cost sits in rendering and coverage, not arithmetic; certify one integer serving path, not a model's every output.
- Depends on / feeds / dates / what went wrong / open questions: L-14; Aug–Oct 2026; cost (132×), incompleteness; none.

### L-ECOSYSTEM-18: f1 — the 𝔽₁-square programme toward RH (Flom)
- What it is: Lean (no Mathlib, choice-free) construction toward a Hodge-index theorem on Spec ℤ ×_{𝔽₁} Spec ℤ; characteristic-1 (max-plus) chapter gives tropical κ(W) (sorted off-diagonal multiset of W*) and the zero-temperature bridge (L-11).
- Where: UOR-Foundation/f1 @f058536.
- Evidence: 773 files, 8,809 theorems, 0 sorry, 0 axiom (stripped audit, VERIFIED-CODE); crux encoded `universallyValid := none`.
- Status: open programme; no R4 code link (U4 2 doc mentions).
- Claims vs evidence: theorem count as RH progress — **unsupported** reading (includes conditional and finite decided checks); the programme itself says the crux is open.
- Lineage: shared RH interest with Casey (f1 from 6 Jun); distinct from Casey's own topological RH thread.
- Lesson: f1's useful export to R4 is one theorem shape (softmax → max as β → ∞), not the programme.
- Depends on / feeds / dates / what went wrong / open questions: L-11, L-15; Jun–Dec 2026; none; none.

### L-ECOSYSTEM-19: UORust, prism-devrel and uor.foundation (tooling and public face)
- What it is: UORust maps a Cargo workspace to a drift-checked Prism/LexLean model ("route, admit, or refuse") with a κ-keyed lift register; prism-devrel is coverage-checked developer docs as a Prism model; uor.foundation is the public site ("identity computed from content"; `npx prism-code@latest init`).
- Evidence: UORust self-report 569 of 2,230 functions lifted; verdant-engine register 621 of 1,922 lifted (VERIFIED-CODE). Site (fetched 13 Dec) names no R4, inference, matmul, Atlas or E8, and advertises crate v0.3.1.
- Status: live; not used by R4/U4; LR borrows the lift-register idea (R4-78/83/84/85).
- Claims vs evidence: UORust "honest frontier" — supported (most code is residue, said plainly).
- Lesson: a UORust model of uor-r4's 37-crate workspace would give mechanical, drift-checked evidence for the CHARTER bans that grep ratchets give today.
- Lineage / dates / depends: Nov–Dec 2026, mostly agent-written; L-14.
- What went wrong / open questions: Lean pin incompatibility (4.32.1 vs 4.32.2); none.

### L-ECOSYSTEM-20: Verdant numerics and vTensor, with the uor-r4 quarantine
- Aliases: `verdant-tensor`, "15 unified kernels", tensor-execution (80 roots) / tensor-encoding (13) / tensor-quotient (27), `libvtensor_backend.so`, `coded_gemm` intent router.
- What it is: verdant-engine writes every pass as a semiring contraction over uor-matmul (exact Laurent, tropical, Q15, zero-decode coded); its LexLean-generated IEEE-754 primitives carry LexLeanPreserve certificates. "tensor-quotient" = binary64 division by base-1024 long division plus Arm reference sine/log. vTensor is a GGML device backend for llama.cpp whose only numerics are Verdant; claim = byte-exact parity with GGML CPU.
- Where: VE @8b0e70a `app/src/{Tensor,F64Quotient}.lex.tex`, `generated/*`; VT @280a1a4; U4 `docs/integration/vtensor-quarantine-and-wasm-simd.md` (RECHECKED-OK: file present).
- Evidence: 27,755/27,755 GGML factory cases; 1,213,940 SoftFloat comparisons (DOC-CLAIM with receipts). 176,980 generated Rust lines across 360 certificates (scripted, infra).
- Status: live in afflom repos; **quarantined** in U4 (25 Nov): "directly violate UOR-R4's foundational invariants … MUST NEVER be added to workspace Cargo.toml … or Studio runtime bundles". LR re-implements the idea as R4-70 "Zero-Float vTensor Certified Storage Planner".
- Why dropped: float, softmax and GEMM (CHARTER §3).
- Depends on / feeds: L-09, L-10.
- What went wrong: nothing in its own terms; the survey's hope that "tensor quotient" related to quotient spaces (S³/S¹ → S²) or matmul-free compute is wrong — it is IEEE division.
- Claims vs evidence: "tensor quotient relates to R4's Hopf quotient" (survey lead) — **contradicted**. "vTensor reduces memory/compute" — **unsupported** (it claims parity only).
- Lineage: verdant-engine 3D engine (14 Nov) → certified float substrate (22–25 Nov) → vTensor; U4 quarantine (25 Nov); integer WASM SIMD128 auditor rule as the replacement.
- Lesson: a byte-exact float oracle is a lab instrument (transformer-baseline comparisons), never a serving substrate for R4.
- Open questions: use vTensor as a parity oracle for the matched-transformer baseline?

### L-ECOSYSTEM-21: vRAM, VerdantUI OPFS pagers and uor-r4 `vram_store`
- What it is: vRAM stores each cold 4 KiB page in the smallest exactly-reconstructing representation (Fill, Sparse, Palette, Selector, Corrected, shared bases + XOR residuals, literal), Lean `chosen_is_minimum`; adaptive dyadic tile factor search; Linux DKMS swap, QEMU backend, virtual DIMM, NBD. VerdantUI pages GGUF layers and tiered KV (F32/Q8/Q4) from OPFS into a bounded wasm32 arena. U4 ports vRAM's representations into `core.wasm` as a fallback home for V13 weight packs.
- Where: VR @f3a121d; VUI `src/engine/vramWeightPager.ts`, `vramKvPager.ts`; U4 `web/studio/foundry/studio/core/src/vram_store.rs`, `shell/vram-store.mjs`, `shell/uor-v13-worker.mjs:315-370`.
- Evidence: 128 MiB repeated literals → 1.78 MiB; **independent pseudorandom pages 128.51 → 129.77 MiB**; selector matched zero pages in the mixed corpus; guest projection lost to restore-and-compute at every width (DOC-CLAIM with JSON). VUI pager: no measurements.
- Status: vRAM live; VUI pager present, not ported; U4 port live as fallback; R4 none (its "vRAM" = GPU VRAM).
- Claims vs evidence: "no memory footprint" (programme goal) — **contradicted**: quantised weights are high-entropy (the pseudorandom case); paging bounds RAM by paying storage bandwidth.
- Lineage: vRAM (23–24 Nov) → VUI pager (cites four vRAM commits) → U4 port (25 Nov).
- Lesson: memory savings for weights must come from the model's representation (fewer bits), not from a page store.
- Depends on / feeds / dates / what went wrong / open questions: L-10, L-22; Nov 2026; information-theoretic limit; none.

### L-ECOSYSTEM-22: Stitch — 2-of-3 XOR custody, signed WebRTC signalling, v86 Linux guest, Prism id — and their adoption
- What it is: objects committed by SHA-256 over a canonical manifest, split A, B, P = A ⊕ B (any two reconstruct, re-hashed before acceptance); deterministic ring-op jobs (L-02); `stitch.signal/1` JCS messages signed with per-session Ed25519 over ntfy or BroadcastChannel, data over WebRTC DataChannels; v86 + SeaBIOS + Buildroot Linux 6.18.7 i686 (64 MiB, 9p workspace); Prism id = κ (sha256 over uor-addr canonical JSON) of a genesis record.
- Where: ST; U4 `shell/linux-vm-host.mjs`, `stitch-network.mjs`, `uor-v13-worker.mjs:707-757`, `foundry/identity/prism-id.mjs` (from ST 68a9222); R4 `public/vm/`, `src/engine/vmNetworking.ts`; LR `stitch_fabric.rs`.
- Evidence: RECHECKED-OK: R4's `libv86.js` (b80fba71…), `v86.wasm` (abd51298…) and `buildroot-bzimage.bin` (313a6b54…) are byte-identical to ST's. RECHECKED-OK: U4 `stitch-network.mjs:281` `new RTCPeerConnection({ iceServers: [] })` (no STUN, LAN/same-host only). RECHECKED-OK: R4 `vmNetworking.ts` is BroadcastChannel plus local DataChannels with `iceServers: []`; no Ed25519. ST simulation: XOR parity kept 24/24 objects at 1.5× storage vs 0/24 for mirror R=3 (DOC, simulation); falsification contract C1 (≥30 live NAT trials) UNTESTED.
- Status: live in ST; U4 uses it for the D90 Qwen3 lane and the Linux VM; R4 ships the VM binaries and a same-profile stub; LR re-implements 2-of-3.
- Dates: fork 9 Nov; U4 adoption 22–25 Nov (D90: Casey, "Boot real Linux 6.18.7 (afflom/stitch v86 + 9p …)"); R4 8 and 12 Dec.
- Depends on / feeds: L-05, L-24, L-28.
- What went wrong: no field NAT trial; R4's "Stitch P2P" has no cross-machine reach; licence notices missing (L-28).
- Claims vs evidence: R4 "Peer-to-peer virtual Ethernet … across browser tabs" — supported only within one browser profile. "Stitch survives churn" — simulation only.
- Lineage: Syntra Labs → afflom/stitch (Nov) → VE, VUI (generalised to STCH2_RS 4-of-8), U4, LR, R4.
- Lesson: 2-of-3 XOR is a cheap, correct custody code for weight packs; the networking half needs STUN/TURN and field trials before any "P2P" claim.
- Open questions: who owns the GPL/LGPL compliance for the shipped v86/Linux binaries?

### L-ECOSYSTEM-23: UOR Containers (κ-block MCP workspace) and OpenTelemetry
- What it is: a native bootstrap serving the spec at `/` and MCP Streamable HTTP at `/mcp` on 127.0.0.1:8765; blocks are DAG-CBOR {data, next?} with κ = BLAKE3-256, CIDv1 links, ≤262,144-byte payloads; signed release channels, IPFS/IPNI; OTel Prism stores OTLP-JSON traces as κ blocks.
- Where: afflom/containers @b859324 (SPECIFICATION.md, media/otel.md); Hologram uses the block format for KV state and weight chains (hologram-research-06/08).
- Evidence: spec only; no measurements. RECHECKED-OK: **no LICENSE file**. 0 references in R4, U4, LR. R4 formats OTLP-shaped JSON itself (`telemetry.ts`); opentelemetry-operator referenced by none.
- Status: draft (8–9 Dec).
- Claims vs evidence: "companion MCP + κ store for R4" (survey idea) — untested.
- Lesson: the block format is already Hologram's weight and KV transport; R4 can adopt the format without the workspace.
- Lineage / depends / dates / what went wrong / open questions: Dec 2026; L-05, L-26; unlicensed; licence intent?

### L-ECOSYSTEM-24: MVM — tinylabscom/mvm vs the RV64IMAC `uor-r4-mvm`
- What it is: two unrelated things share the name. **tinylabscom/mvm**: native microVM manager (Firecracker on Linux/KVM, own HVF backend on macOS), guests without network devices, vsock-only egress with default-deny, signed execution plans, UOR-ADDR `WorkloadAddress`; ADR-049 WebLinux browser backend is "preview, Validation: none". **uor-r4-mvm**: a deterministic zero-`unsafe` RV64IMAC+Zicsr interpreter with a Linux syscall layer, C99 → RV64 compiler, POSIX shell, 64 KB CoW FS, `AF_VSOCK` "SpiralCore" zero-NIC switch, 8 MiB RAM, 25 M instruction budget.
- Where: tinylabscom/mvm @22a97f5; LR `crates/wasm/src/mvm*.rs` (origin); U4 `crates/uor-r4-mvm` (RECHECKED-OK: README "Vendored and upgraded from `Casey-allard/lexlean-r4` commit `288e2677` under MIT OR Apache-2.0"); R4 `public/vm/pkg-mvm/uor_r4_mvm_bg.wasm` (built binary, no source).
- Evidence: VERIFIED-CODE; SpiralCore runs on real tinylabs MVM (2,049 durable mailbox transfers in one session; VERIFIED-LOG, L-25).
- Status: tinylabs live (third party, "Ari"); uor-r4-mvm live in U4 Studio (secondary to v86 per D90) and R4.
- Claims vs evidence: "the Studio runs MVM" — true only of the RV64 interpreter; no tinylabs MVM runs in any browser Studio. Shared design ideas (vsock-only, `{{MVM_SECRET:…}}` placeholders) but no shared code.
- Lineage: tinylabs mvm (May) → SpiralCore carriers (Oct–Nov) and Casey-allard/mvm fork; lexlean-r4 RV64 MVM (Nov, R4-37/57/58/63/67) → U4 (22 Nov) → R4 (Dec).
- Lesson: name the browser interpreter something else before the merge.
- Depends on / feeds / dates / what went wrong / open questions: L-22, L-25, L-29; May–Dec 2026; collision; rename?

### L-ECOSYSTEM-25: SpiralCore transfer library — object-v1, UOROBJ01 store, codecs and carriers
- What it is: a lossless object-transfer stack exported from uor-r4 (26 Oct) and grown to ≈157 k lines of Rust in a month: ObjectId = SHA-256("spiralcore.object.bytes.v1\0" ‖ len ‖ bytes); `SCMOBJ01` frames ≤65,536 B; 10-codec registry (raw, zstd, ternary DAG, SparseV1 COPY/LITERAL, RuntimeV1 ternary/Kuramoto/CA replay with exact residual, schema, dictionary…); exhaustive byte-first selector; carriers: mutual-TLS QUIC, Linux TUN L3 tunnel, MVM mailbox (vsock 5257) and FlowMux (vsock 5253). UOROBJ01: 32-byte atoms in a ternary tree, BLAKE2b-96 node ids, self-certifying records, peer protocol kinds 20–25.
- Where: SC `docs/specs/spiralcore-v1.md`, `crates/spiralcore-*`, `crates/uor-r4-object-store/`; U4 `crates/uor-r4-object-store` (origin).
- Evidence (VERIFIED-LOG): shaped 80 ms / 10 Mbit/s: Combined 33,946,691 captured IP bytes, 31.0 s vs prepared whole zstd 58,149,609 B, 49.9 s; SparseV1 16 MiB with 32-byte edit → 600 HTTP-body bytes; RuntimeV1 wins only on data it generated ("do not establish universal compression"); 2,049 durable mailbox transfers. UOROBJ01: 138 tests in U4, **wired into no model** (README: "No model integration … follows"; open #2873).
- Status: live library; WAN on current source, concurrency, release, FIPS open.
- Claims vs evidence: "SpiralCore routes packets by E8 geometry" — **contradicted** (its README: geometry is "not automatically enabled routing mechanisms in the packet gateway"; the uor-r4 wire prototype was plain zlib). "Move fewer bytes" — supported on warm/structured data, loses CPU on unrelated data.
- Lineage: uor-r4 spiralcore-wire (Oct, zlib) → SpiralCore export → MVM carriers → custody work (Nov, no new performance evidence after ≈12 Nov).
- Lesson: the reusable piece for R4 is UOROBJ01 (exact range reads over shards) after a hash decision (L-06) and a wasm32/OPFS backend.
- Depends on / feeds / dates / what went wrong / open questions: L-06, L-24; Oct–Nov 2026; scope drift into custody; adopt UOROBJ01 for weight shards?

### L-ECOSYSTEM-26: Hologram, holohub.io, hologram-compute — and the Studio's `uor-hologram` dependency
- What it is: Hologram-Technologies' stack: `uor-hologram` crate (`.holo` archive, holospaces); hologram-compute (UOR byte-ring Q0 tables, κ-memo execution, W8A8 integer GEMV as the only machine-independent κ path); Hologram's in-tab engines (wllama Q path; "r4-engine" wrapping lexlean-r4's HoloV13 Qwen runtime behind a C ABI, then its own LexLean Qwen3/Q8_0 engine `hologram.engine/1`); holohub.io, "a drop-in Hugging Face Hub whose every decision is proved in Lean"; HF org HOLOGRAMTECH (17 κ re-packaged third-party low-bit models).
- Where: U4 `web/studio/foundry/studio/core/Cargo.toml:26` (RECHECKED-OK: `hologram = { package = "uor-hologram", version = "0.12.1", git = …/Hologram-Technologies/hologram, rev = "2bda6a9a…" }`, with PrismPM's `.holo` archive code "verbatim from the pinned commit"); Hologram `kernels-trial/`, `engine/app`; holohub.io (scrape 12–13 Dec).
- Evidence: f32 matmul hash differs x86/NEON vs wasm, i8/i4/e8cb identical on all (hologram-compute goldens, VERIFIED-CODE); κ-kept KV state: first token 46× sooner in Chromium (59.3 → 1.29 s) on a ≈1,500-token prefix (VERIFIED-LOG, wllama path); `q-ternary-bonsai-1.7b` 85–114 tok/s on an iGPU via WebGPU (card, DOC-CLAIM). No R4 weights hosted on holohub.
- Status: live; U4 Studio core links `uor-hologram`; R4 none; LR is consumed *by* Hologram (reverse dependency).
- Claims vs evidence: Hologram calls the quantised Qwen transformer "R4's runtime" — **contradicted** by uor-r4's charter ("not a transformer … no softmax … no matmul") and D90's Studio-only exemption; D91's `dense_matmul_ops == 0` holds only as "no float GEMM" (integer GEMVs remain). "Every hub decision proved" — supported for the 3-byte decision function (109/109 examples), not for transport.
- Lineage: hologram-compute (Mar, Ari) → `.holo` v4/κ-memo (Jul) → PrismPM/Foundry dependency → HOLOGRAMTECH (Jul–Nov) → r4-engine (11 Dec) → superseded by Hologram's own engine (12 Dec).
- Lesson: integer W8A8 is the only path to cross-machine bit-exact κ identity of outputs; that is an argument for R4's integer serving that the thesis can cite with a measured golden.
- Depends on / feeds / dates / what went wrong / open questions: L-05, L-07, L-16, L-23; Mar–Dec 2026; naming; host R4 weights on holohub?

### L-ECOSYSTEM-27: Browser-local API (a tab serving `/v1/*` to other harnesses)
- What it is: the goal that while the Studio tab is open, Cursor/Claude Code/curl can call `http://127.0.0.1:<port>/v1/chat/completions` served by the model in the tab.
- Where: U4 `crates/uor-r4-integer/src/loopback.rs:31` (RECHECKED-OK: binds 127.0.0.1; routes `/v1/models`, `/v1/chat/completions`, `/v1/responses`); R4 `server.ts:381-382` (RECHECKED-OK: `/api/v1/chat/completions`, `/api/v1/responses` served by Bun/Node, template engine); VUI `scripts/verdant-host.ts` (no `/v1/chat/completions`); Containers `/mcp`.
- Evidence: not implemented in any codebase (survey 01/02/04, consistent with rechecks). A page cannot listen on a port; a service worker intercepts only same-origin fetches.
- Status: proposed. Survey recommendation: a localhost companion (extend `loopback.rs`) with a WebSocket back-channel from the tab, or Chromium Isolated Web Apps.
- Claims vs evidence: "R4 Studio serves a local OpenAI API" — **partly**: R4's endpoint is real but served by Node, not the tab's model.
- Lineage: uor-r4 `uor-chat --serve` (native) → Tauri sidecar (paused) → R4 Node endpoint.
- Lesson: the local API needs a native process; decide that before building more tab-side machinery.
- Depends on / feeds / dates / what went wrong / open questions: L-23 (MCP alternative); Nov–Dec 2026; none; companion binary acceptable (00-plan Q3)?

### L-ECOSYSTEM-28: Licensing gaps
- What it is: the licence state of every component R4 touches (RECHECKED-OK, LICENSE files and manifest fields read 13 Dec):
  - **Casey-allard/R4: no LICENSE file and no `license` in package.json** (package name still "react-example"), yet it redistributes five stitch binaries (v86 BSD-2, SeaBIOS/VGABIOS LGPL, Linux GPL-2.0) and lexlean-r4's built RV64 wasm (MIT OR Apache-2.0) without notices or source.
  - afflom/stitch: no root LICENSE (MIT only in README/package.json/Cargo); its vendor-provenance says the binaries may be redistributed "only together with" `vendor/v86/`, SeaBIOS source and `SOURCE-NOTICE.md`. U4 fetches them by URL; no notice found in U4 either.
  - afflom/containers: no licence at all. VerdantUI: no LICENSE file (Apache-2.0 in package.json).
  - **New: uor-matmul's LICENSE is MIT (Copyright Alex Flom, single initial commit fd4ac65) while its workspace `Cargo.toml:12` declares `license = "Apache-2.0"`** (all crates inherit it).
  - uor-framework relicensed Apache-2.0 → MIT at 51c0138 (the rev U4 pins); uor-addr Apache-2.0; LexLean/PrismPM/Foundry/UORust/lexlean-r4/Hologram MIT OR Apache-2.0; uor-r4 and SpiralCore MIT; tinylabs mvm Apache-2.0.
- Problem it targets: redistribution rights for the merged canonical repo.
- Status: open.
- Claims vs evidence: R4 is "open source" (implied by public repo) — **unsupported** without a licence.
- Lesson: settle R4's licence and the GPL/LGPL notice packaging before the merge into uor-r4 (MIT), or the merge imports the problem.
- Lineage / depends / dates / what went wrong / open questions: Nov–Dec 2026 vendoring; L-22, L-24; packaging skipped; who owns compliance?

### L-ECOSYSTEM-29: Name collisions
- What it is: one word, several objects (VERIFIED in the sources cited):
  - **R4**: the model/programme; ℝ⁴ (origin); `R4-Laboratories` org; "Prism R4" (Foundry FA-87 route policy); "R4" = root 4 of a Prism result in verdant-engine `generated/tensor-quotient/…/R4.rust-core.rs`; Hologram's "r4-engine" = a quantised Qwen transformer.
  - **MVM**: tinylabscom/mvm (Firecracker/HVF) vs RV64 `uor-r4-mvm` (L-24).
  - **Stitch P2P**: afflom/stitch signed WebRTC vs R4's BroadcastChannel stub (L-22).
  - **vRAM**: afflom/vRAM vs GPU VRAM (R4's 8 hits) vs VerdantUI `vram*` pagers vs U4 `vram_store` port.
  - **SpiralCore**: Wood's geometric instrument (v63–v69, v8.0), the R4-Laboratories transfer library, the v4 Coupler uploads, the RV64 MVM "SpiralCore" vsock switch, and a token in R4's codebook list.
  - **κ**: uor-addr κ-label (BLAKE3/SHA-256), R4 `kappaDigest` (64-bit non-crypto), f1 tropical κ(W), `.holo` κ (SHA-256 UORC per ADR-017), Kappa Distribution registry pins.
  - **Atlas**: E8 formalisation (L-15), uor-matmul float NAF path, UTQC, f1 v0.21 facets.
  - **E8**: uor-matmul D8 ∪ (D8+½) table, R4's H4 ⊕ φH4, uor-addr CS-E8 byte identity.
- Lesson: before the merge, publish a glossary that gives each object one name; several Stage 1 survey errors came from these collisions.
- Status / lineage / dates: live; accumulated Jun–Dec 2026.
- Claims vs evidence: survey statements "R4 uses vRAM", "Studio runs MVM", "SpiralCore routing" — **contradicted** once the collision is resolved.
- Depends on / feeds / what went wrong / open questions: all entries; naming drift; canonical names?

### L-ECOSYSTEM-30: Verdant Studio, the VerdantUI pivot and `uor/template-contract/2`
- What it is: verdant-studio is a bot-operated, citation-admitted requirements model ("video-game lifecycle management"); its LexLean-generated planner is vendored into U4 `core.wasm` as the agent's `verdant_plan` tool (852,859 B snapshot, older than VS HEAD). VerdantUI pivoted in four days from an in-browser GGUF workbench to a Prism-governed messaging platform. `uor/template-contract/2`: every claim in `model/ids.toml` with an honesty level, one Gherkin scenario, named Lean theorems for `build` claims, replayed refusal vectors, planted defects; adopted by U4 on 5 Dec ("where they disagree, CHARTER wins").
- Where: VS @9feafc2; VUI @b1bd7ff; U4 `web/studio/foundry/studio/core/src/verdant_studio.rs`, `AGENTS.md:23`.
- Evidence: VERIFIED-CODE (infra-23/24/38). VUI `MEAS-INFERENCE-THROUGHPUT` open (no tok/s).
- Status: live.
- Claims vs evidence: "template contract makes every claim kernel-checked" — **partly** (L-14).
- Lineage: Verdant repos (Nov) → U4 Stage A2 (25 Nov) → contract adoption (5 Dec).
- Lesson: keep the contract, drop the game-lifecycle planner from a model Studio.
- Depends on / feeds / dates / what went wrong / open questions: L-13, L-14; Nov–Dec 2026; scope drift; keep `verdant_plan`?

## 5. Results table (reconciled) and re-checks

| # | Metric | Value | Baseline | Object | Date | Source | Evidence |
|---|---|---|---|---|---|---|---|
| E1 | Tropical route composition | 14.5113 bits/tok, top-1 0.0044 (1-hop); 14.5171 / 0.0044 (2-hop) | NULL 8.5701 / 0.0620 | U4 #626 | 2026-08-12 | archive 0626-*.md | VERIFIED-LOG |
| E2 | E8-256 store recall@10 | 0.634 | sign 0.541 at 288 bits | U4 #395 | Aug 2026 | #622 quote | DOC-CLAIM |
| E3 | uor-matmul i8 GEMM n=1024 | 37.7 Gmac/s | matrixmultiply f32 43.3 | UM | Jul–Aug | README | DOC-CLAIM (`open`) |
| E4 | Table path 1×1024×4096 | 8.4 Gmac/s | own packed 1.1 (7.2×) | UM `Book<256,8>` | Aug | REPORT 31519209588 | DOC-CLAIM (`open`) |
| E5 | Certified MNIST | 10,000/10,000 class agreement; 8.7 ms/img | ORT int8 66 µs (≈132×) | mnist | 2026-10-14 | README, evidence/ | DOC-CLAIM (gated) |
| E6 | uor-matmul ledger | 21 some-true / 0 build / 3 open of 24 | — | UM | Dec | model/ledger.toml | VERIFIED-CODE |
| E7 | LR BLAKE3-in-Lean | 18/35 vectors; 1,025 B case 89.92 s | — | lexlean-r4 | Oct–Nov | docs/BLAKE3.md | VERIFIED-LOG (18/35) |
| E8 | PrismPM generated int8 dot | ≈0.6 GMAC/s | hand SIMD128 ≈15 | prismpm #632 | Nov | proposal | DOC-CLAIM |
| E9 | vTensor parity | 27,755/27,755 GGML factory cases | GGML CPU | VT | Nov | README | DOC-CLAIM (receipts) |
| E10 | vRAM, pseudorandom pages | 128.51 → 129.77 MiB | ordinary RAM | VR | Nov | README:136-141 | DOC-CLAIM |
| E11 | vRAM word kernel restore | 33.72 → 0.22 µs/page | coded_gemm path | VR | Nov | OPTIMIZER.md:43 | DOC-CLAIM |
| E12 | Stitch XOR parity survival | 24/24 objects at 1.5× | mirror R=3: 0/24 | ST | sim. | legacy-benchmarks.md | DOC-CLAIM (simulation) |
| E13 | SpiralCore Combined vs zstd (shaped) | 33.9 MB, 31.0 s | 58.1 MB, 49.9 s | SC | 2026-11-02 | cpu-conscious-results | VERIFIED-LOG |
| E14 | SpiralCore durable mailbox | 2,049 transfers, median 1.764 s | first trial stopped at 1,480 | SC on tinylabs MVM | Nov | checkpoint JSON | VERIFIED-LOG |
| E15 | κ-kept KV state, first token | 59.3 → 1.29 s (46×) Chromium | cold prefill | Hologram wllama | 2026-12-05 | Q-COMPUTE.md | VERIFIED-LOG |
| E16 | Cross-ISA bit-exactness | i8/i4/e8cb hash identical on AVX2/NEON/wasm; f32 differs | f32 FMA vs no-FMA | hologram-compute | Jul | numerics/w8a8.md | VERIFIED-CODE |
| E17 | UOROBJ01 range verify | 20 checks, 4,425 B, ≈0.6 s cross-machine | — | SC/U4 object store | Oct | PROTOCOL.md | DOC-CLAIM |
| E18 | Atlas census | 240/120/3,150/1,575/75,600; |Aut| 348,364,800; stabiliser 4,608 | — | LL uor-atlas | Oct | Lean sources | VERIFIED-CODE; arithmetic RECHECKED-OK |

**Re-checks (22, all 13 Dec 2026):**

| # | Claim | Where | Verdict |
|---|---|---|---|
| C1 | `verify_trace` copies the fingerprint and recomputes nothing | UF enforcement.rs:19640-19689 | RECHECKED-OK |
| C2 | `verify_trace` is called once in U4 crates (a test) | U4 tless_uor.rs:1882 | RECHECKED-OK |
| C3 | Forged certificates are "structurally impossible" | UF try_from_events (pub, caller fingerprint), from_buffer (pub), `__test_helpers::trace_event` (pub) | RECHECKED-DIFFERS (forgeable through public / doc-hidden API) |
| C4 | U4 uses uor-addr 0.2.0 twice (git 165b51e + vendored) | U4 Cargo manifests | RECHECKED-OK |
| C5 | uor-matmul removed from U4 by D29 | U4 Cargo.toml:84-87; graph-cli Cargo.toml:39-40 | RECHECKED-OK |
| C6 | UOROBJ01 uses BLAKE2b-96 | U4 object-store record.rs:3 | RECHECKED-OK |
| C7 | uor-addr BLAKE3 canonical on 17 Nov | UA 6d84385 | RECHECKED-OK |
| C8 | uor-addr Lean not CI-checked | UA VERIFICATION.md:253-256 | RECHECKED-OK |
| C9 | "Euler characteristic = 71" is a label byte count | UA AlgebraicClosure.lean:44-63 | RECHECKED-OK |
| C10 | κ label lengths 71/73/74/135 | arithmetic | RECHECKED-OK |
| C11 | E8 codebook = 1 + 240 + 15 | UM e8.rs:31 via e8census.py | RECHECKED-OK (+ not negation-closed) |
| C12 | neg∘bnot = succ; ⟨neg,bnot⟩ dihedral | ring_e8.py | RECHECKED-OK (order 512, affine) |
| C13 | E8 class graph srg(120,56,28,24) | ring_e8.py | RECHECKED-OK |
| C14 | 12288 = 96·128 = 48·256; |Aut|/|Atl| = 4,608 | arithmetic | RECHECKED-OK |
| C15 | R4 v86/Linux binaries = stitch's | sha256 | RECHECKED-OK |
| C16 | U4 WebRTC has no ICE servers | stitch-network.mjs:281 | RECHECKED-OK |
| C17 | R4 "Stitch P2P" = BroadcastChannel, no Ed25519 | R4 vmNetworking.ts:8,239 | RECHECKED-OK |
| C18 | U4 Studio core links `uor-hologram` 0.12.1 | core/Cargo.toml:26 | RECHECKED-OK (not in Stage 1 matrices) |
| C19 | uor-r4-mvm vendored from lexlean-r4 @288e2677 | U4 crates/uor-r4-mvm/README.md:20 | RECHECKED-OK |
| C20 | "Four hash schemes" in R4 artefacts | R4 telemetry.ts:122-136 | RECHECKED-DIFFERS (five: R4 `kappaDigest` is a 64-bit FNV/Murmur-style label) |
| C21 | Licences | LICENSE files and manifests | RECHECKED-OK; new: uor-matmul MIT file vs Apache-2.0 manifest; R4 unlicensed |
| C22 | Local API not served by the tab | U4 loopback.rs:31; R4 server.ts:381 | RECHECKED-OK |

## 6. Contradictions

| # | Source A | Source B | Which is right |
|---|---|---|---|
| X1 | Survey 03 / 00-plan: PRISM is "the certified routing layer of the served artifact" | Code: wraps only the legacy router and TLA predictor; `verify_trace` in one test | B (code) |
| X2 | Certify-trait docs: forged outcomes "structurally impossible" | `Trace::try_from_events` takes any fingerprint; verify passes it through | B for `verify_trace` certificates; A holds for sealed `Certify` façade outputs |
| X3 | uor-addr 0.4.0 (17 Nov): "Prism, PrismPM, Hologram and the hub all address content as blake3" | PrismPM ADR-017 (13 Nov): `.holo` named by SHA-256 UORC; "BLAKE3 survives nowhere" | Both were true of their repo on their date; ADR-019 (25 Nov) then moved to a single manifest identity. No single scheme today. |
| X4 | uor-core: "four hash schemes" | This ledger: five (R4 `kappaDigest`) | This ledger (C20) |
| X5 | uor-r4 #621 (12 Aug): uor-matmul "owns exact matmul for r4" | D29 (19 Oct): removed from the graph | B is current; A was never formally revoked by a decision naming uor-matmul |
| X6 | UOR docs: critical identity gives universal expressivity | Group closure: 512 affine maps | B |
| X7 | uor-matmul LICENSE: MIT | uor-matmul Cargo.toml: Apache-2.0 | Unresolved; the LICENSE file governs the files, crates.io metadata says otherwise |
| X8 | lexlean-r4 conformance lists 35/35 BLAKE3 vectors (from 1 Nov) | docs/BLAKE3.md: 18/35; Lean stopped running 3 Nov | B (18/35 is the last kernel-run evidence) |
| X9 | Hologram: quantised Qwen = "R4's runtime" | uor-r4 CHARTER: R4 is not a transformer; D90 Studio-only exemption | B |
| X10 | D91: `dense_matmul_ops == 0` for UORR4V13 | Runtime: every linear layer is an integer GEMV | Both, under the reading "no float GEMM"; the label is misleading |
| X11 | Survey 04: U4's `coi-serviceworker.js` from VerdantUI | File header: upstream Guido Zuidhof v0.1.7 | B (infra-21) |
| X12 | uor.foundation advertises crate v0.3.1 | U4 pins v0.5.2 rev 51c0138 | B is what R4 uses; the site is stale |
| X13 | Atlas folklore: 12288/96 are E8 invariants | Formalisation: defined products from O = 8 | B |
| X14 | Survey: "R4 uses vRAM" (8 hits) | Hits are GPU VRAM | B |

## 7. Figure specs (for the thesis)

1. **F-ECO-1 Layered ecosystem map.** Seven horizontal bands (Vocabulary, Identity, Verification, Kernels, Distribution, Execution, Products) as in §3.1; one box per component; edges in three styles (solid = real dependency/vendored, red-crossed = removed/banned, dotted = doc only). Colour R4, uor-r4, lexlean-r4 columns. Data: §3.3 matrix.
2. **F-ECO-2 Dependency heat-matrix.** Rows = 28 components, columns = R4 / uor-r4 / lexlean-r4; cell colour by REAL / VENDORED / REMOVED / DOC / none, cell text = reference counts from `depmatrix.sh`. Point: R4's column is almost empty.
3. **F-ECO-3 The identity map.** One artefact (a weight pack) in the centre; five arrows to its five names (BLAKE3 κ, SHA-256 in three framings, BLAKE2b-96, FNV-1a, R4 kappaDigest) with the repo that mints each; a sixth arrow (dashed, green) to the proposed single BLAKE3 skeleton κ with Bao leaves. Data: L-06.
4. **F-ECO-4 Flat Merkle skeleton.** Draw a safetensors file: header JSON + tensor blobs; arrows replace each blob by a 32-byte BLAKE3 leaf; sorted skeleton hashed to κ; side panel: a ranged read verified against one leaf by Bao. Data: uor-addr safetensors/mod.rs docs.
5. **F-ECO-5 What `verify_trace` checks.** Pipeline diagram: route → `Grounded` (fingerprint computed by hasher) → trace → `verify_trace`; mark the four structural checks in green and the fingerprint passthrough in red; a second lane shows a hand-built trace with a chosen fingerprint passing the same checks. Data: enforcement.rs lines in L-04.
6. **F-ECO-6 Dihedral group of the critical identity.** The 256-cycle of Z/256 drawn as a circle; neg as reflection through 0, bnot as reflection through the edge 127|128; their product as a one-step rotation; caption: the group is D₂₅₆ (512 affine maps), not "all functions". Data: ring_e8.py.
7. **F-ECO-7 uor-matmul in R4: adopted and banned.** Timeline 24 Jul → 11/12 Aug (adoption #621/#622) → 12 Aug (#626 NEGATIVE bar chart: NULL 8.57 vs 1-hop 14.51 vs 2-hop 14.52 bits/token) → 19 Oct (D29 removal) → 7 Dec (D97 reopens training-side use). Data: L-09, L-11.
8. **F-ECO-8 Table path vs multiply.** Two small grids: dense GEMV (k multiplies per output) vs table path (one table read + add per codeword of 8 weights); bar chart of E4 and the 2.6×–7.2× speedups by shape. Data: uor-matmul REPORT 31519209588.
9. **F-ECO-9 softmax → max.** Plot log-Σ-exp_β(x)/β for β = 1, 2, 5, ∞ on a 3-logit example, converging to max; annotate f1 R7 values (−2.462 at β=1, −2.500 from β=5). Data: f1 docs/characteristic_1_constructions.md §4.
10. **F-ECO-10 The UOR Atlas census.** Nested diagram 240 roots → 120 classes → 3,150 D4 blocks → 1,575 frames → 75,600 instances (48 classes each), with |Aut| = 348,364,800 and stabiliser 4,608 (75,600 × 4,608 = |Aut|); a side box "12288 = 96·128 = 48·256: defined from O = 8, not derived". Data: L-15.
11. **F-ECO-11 E8 codebook shells.** Radial histogram of the 256 uor-matmul codewords by norm (1 / 240 / 15) beside the true E8 shells (1 / 240 / 2,160); highlight that 15 of 2,160 norm-4 vectors were kept by sort order. Data: e8census.py.
12. **F-ECO-12 Stitch 2-of-3.** Object split into A, B, A⊕B on three peers; any two arrows reconstruct; bar chart E12 (24/24 vs 0/24) labelled "simulation". Add a "reach" strip: ST (signed WebRTC, needs STUN), U4 (`iceServers: []`, LAN), R4 (BroadcastChannel, one profile).
13. **F-ECO-13 vRAM entropy limit.** Bar chart E10 cases: repeated literals 1.78 MiB, edited 6.02 MiB, pseudorandom 129.77 MiB vs 128.51 baseline; overlay "quantised weights live here". Data: vRAM README.
14. **F-ECO-14 Name-collision chart.** For each word (R4, MVM, Stitch P2P, vRAM, SpiralCore, κ, Atlas, E8) a fan of its meanings with repo badges. Data: L-29.
15. **F-ECO-15 Join timeline.** Swimlanes Flom/UOR, Casey/R4, afflom infra, Hologram, Feb–Dec 2026, with the events of §3.2.

## 8. Lessons summary (≤400 words)

UOR's real gift to R4 is a discipline and a naming convention, not a substrate. Every repo in the ecosystem shares κ = H(canon(x)) and the honesty ledger (`some-true` / `build` / `open`, planted-defect gates). Those transfer cleanly; uor-r4 adopted both.

Almost everything else was adopted and then lost at a seam:
- **Arithmetic.** uor-matmul was made R4's exact-arithmetic owner on 12 Aug. D29 removed it on 19 Oct, because the charter banned "matmul" by name. The table path and (max,+) selection are the same algebra as R4's ternary popcount serving, but R4 rebuilt them instead. D97 now permits float matmul in training, which reopens a role for an exact reference GEMM.
- **Verification.** "Certificates" never recompute. `verify_trace` copies a fingerprint, runs in one test, and certifies a caller-built trace with any fingerprint. The `PrismModel` binding wraps only retired engines. lexlean-r4's Lean gate stopped running on 3 Nov. Proof by evaluation (whole hashes, single-image forward passes) does not scale; bind fast kernels to small proved scalar references instead.
- **Identity.** Five hash schemes name R4 artefacts, and R4's own "κ" is a 64-bit non-cryptographic label. uor-r4 froze uor-addr at 0.2.0 one week before upstream shipped the answer: BLAKE3 skeleton identities for safetensors/GGUF, with per-tensor Bao leaves verifiable in a browser. Adopting that is the cheapest real UOR integration available.
- **Distribution.** Stitch 2-of-3 parity is sound and is used for one Studio lane. The "P2P" networking has never crossed a NAT. R4's version is a same-profile BroadcastChannel stub. vRAM and OPFS pagers cannot remove the memory cost of high-entropy quantised weights.
- **Mathematics.** The Atlas is a correct E8 formalisation. Its 12288/96 are definitions, it has no Hopf or spherical-harmonic content, and no R4 code uses it. The E8/F4/G2 names on κ composition are labels on byte operations.

Two process lessons:
1. **Names drift faster than code.** R4, MVM, Stitch, vRAM, SpiralCore, κ and Atlas each mean several unrelated things, and most Stage 1 survey errors came from that.
2. **Licences were skipped while vendoring.** R4 has no licence and ships GPL/LGPL binaries without notices. uor-matmul's licence file and manifest disagree.

Before the merge into uor-r4: one glossary, one hash, a licence, and a rule that every "certified" claim names the recomputation that checks it.

## 9. Coverage

- Stage 1 entries enumerated: 533; assigned to this theme: 112 (§2). Read in full: uor-core (all 22 entries, sections 1–8), infra (all 38), prism-lexlean entries 11–17 and 23–28 plus the narrative (others by heading and summary), spiralcore entries 13–27 plus narrative, hologram-research entries 04, 06–08, 17–21; single entries from uor-r4-code (21, 23, 30, 31), r4 (23), lexlean-r4 (05, 33, 34), uor-r4-gapfill (04), early-routing (21 + narrative), prime-analysis (31), r4labs-fork (25). Skimmed by heading: prism-lexlean 01–10, 18–22; hologram-research 01–03, 05, 09–16, 22–26.
- Stage 2: s2-origin, s2-sep-oct, s2-oct-nov, s2-nov-dec, s2-aug-sep-cowork grepped for ecosystem events (dates in §3.2). Session notes not read individually.
- Survey notes: 00-plan, 01, 02, 03, 04, 05 grepped for API, licence and ecosystem leads.
- Checkouts: rechecks in §5 (22). Reference census over R4, uor-r4 and lexlean-r4 by `depmatrix.sh` (all tracked files). LICENSE files and manifest licence fields read for all 38 checkouts.
- Not done: building or running any project code; GitHub API (UTQC, TF1 search beyond checkouts); per-file reading of the 8,608 SpiralCore network docs (relied on the spiralcore group's census).

## 10. Open questions for Casey

1. **Canonical hash.** Is BLAKE3 over a uor-addr canonical form (upstream's answer) the identity for all R4 artefacts? If so, should UOROBJ01 move off BLAKE2b-96 and R4's `kappaDigest` become a real κ?
2. **uor-addr upgrade.** Should uor-r4 move from 0.2.0 to 0.4 before the merge? The API and label changes affect R4G1/TLA artefacts.
3. **uor-matmul.** Does D97 readmit uor-matmul (exact GEMM, table path, (max,+)) for training or teacher code? Is a ternary/E8 table path admissible as served code under §3.3 + D94?
4. **PRISM certificates.** Should any current model line be wrapped as a `PrismModel`, or is the pipeline retired for R4? Should Flom be told that `Trace::try_from_events` lets a caller certify any fingerprint?
5. **TF1 and UorMatMul.lean.** Where are they? 21 uor-matmul claims and several uor-r4 issues cite them.
6. **The Atlas.** What role, if any, should the UOR Atlas (E8 formalisation) play in R4? No code uses it today.
7. **Studio shell.** When R4 and lexlean-r4 merge into uor-r4, does the R4 React Studio replace the Foundry fork? Which Foundry parts move with it (Forge kernel, FA-96/97 MCP grants, FA-87 route policy, `uor-hologram`)?
8. **Licences.**
   - What licence will R4 carry?
   - Who packages the GPL/LGPL notices and sources for the v86/SeaBIOS/Linux binaries?
   - Should uor-matmul fix its MIT vs Apache-2.0 mismatch?
   - Can afflom/containers be licensed before any reuse?
9. **Local API.** Is a small signed companion binary acceptable for the local `/v1` API, or must it be browser-only (Chromium Isolated Web Apps)?
10. **Names.** May the thesis rename the colliding objects? For example: "RV64 sandbox" for `uor-r4-mvm`, "SpiralCore-geometry" vs "SpiralCore-transfer", "Prism route policy" for FA-87.
11. **Hologram.** Should R4 weights be hosted on holohub as κ block lists? Should Hologram stop calling the quantised Qwen runtime "R4"?
