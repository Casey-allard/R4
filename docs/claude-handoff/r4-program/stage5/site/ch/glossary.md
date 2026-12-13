# Appendix: glossary and name collisions


Merged from the "Glossary additions" section of every Stage 1 file (`stage1/*.md`, 19 files with a glossary; 348 entries → 326 distinct terms). Columns: term, definition, first use (as the Stage 1 file gave it), and the Stage 1 file(s) it came from. Where several files define the same term, their definitions are kept side by side with the file in brackets.

Markers: **⚑** the term is (or contains) a word with several meanings in the programme — read §1 before using it; **◆** defined by several Stage 1 files (usually consistent, check the brackets).

<a id="name-collisions"></a>

## 1. Name collisions (one word, several objects)

The thesis should give each object one name. The proposed canonical name is a suggestion for Casey to confirm (see `questions.md`). Sources: L-ECOSYSTEM-29, L-GEOMETRY-25, L-PROCESS-23, the Stage 1 glossaries, `contradictions.md`.

| word | meanings found (where) | proposed canonical names |
|---|---|---|
| **R4** | (1) ℝ⁴ ≅ ℂ² prime embedding, "spinning top" (Prime-Analysis, 16 Feb 2026); (2) "Riemannian 4" / R⁴ tangent space, ℝ⁴ ≅ ℍ with Spin(4) ≅ SU(2)×SU(2) (10 Apr–May; knowledge-bases); (3) the unstructured `R4Vector` in the prime router; (4) the product "R4 Prime Router — Evolving Hypersphere Brain World Model" (23 May); (5) the repo UOR-Foundation/uor-r4 and its mirrors in R4-Laboratories and Casey-allard; (6) the clean repo Casey-allard/R4 and its UORL native line (11 Dec); (7) the GitHub org R4-Laboratories; (8) "R4 block" in the #1014/#1017 R4-softmax transformer; (9) R4G1 graph-compiler format; (10) "Prism R4" = Foundry FA-87 route policy; (11) R4-NN capability ids in lexlean-r4; (12) "R4" = root 4 of a Prism result in verdant-engine generated files; (13) Hologram's "r4-engine" / "R4's runtime" = a quantised Qwen transformer | ℝ⁴ (math); **uor-r4** (programme repo); **R4 (clean repo)** / **UORL** (native model); **Prism route policy** (FA-87); "Hologram Qwen runtime" (not R4) |
| **MVM** | (1) tinylabscom/mvm, Firecracker/HVF microVM by a third party ("Ari"); (2) `uor-r4-mvm` / MVM-Wasm, an RV64IMAC userland interpreter vendored from lexlean-r4 into the Studios | **tinylabs MVM**; **RV64 sandbox** |
| **SpiralCore** | (1) Wood's exact octonion / Cl(0,6) / E8 geometric instrument (v63–v69, v8.0; "v63 convention in R4"); (2) the R4-Laboratories Rust lossless object-transfer library (object-v1, UOROBJ01); (3) SpiralCore v4 Coupler uploads (Dec, five-demarc edge contract); (4) the RV64 MVM "SpiralCore" vsock switch (SPVS); (5) a token in R4's codebook list; (6) "SpiralCore signed axes" table in uor-r4 | **SpiralCore-geometry**; **SpiralCore-transfer**; SPVS |
| **Stitch P2P** | (1) afflom/stitch: 2-of-3 XOR custody, signed WebRTC signalling (`stitch.signal/1`); (2) uor-r4's port with no ICE servers (LAN only); (3) R4's "Stitch P2P" = a BroadcastChannel stub in one browser profile, no Ed25519 | **Stitch** (afflom); "BroadcastChannel stub" (R4) |
| **vRAM** | (1) afflom/vRAM compressed paged memory; (2) GPU VRAM (all 8 hits in R4); (3) VerdantUI OPFS `vram*` pagers; (4) uor-r4 `vram_store` port | **vRAM (afflom)**; GPU memory |
| **κ (kappa)** | (1) uor-addr κ-label `<alg>:<hex>` over a canonical form, BLAKE3 canonical since 17 Nov (SHA-256 earlier and in ADR-017); (2) `.holo` κ = SHA-256 UORC (PrismPM ADR-017); (3) R4 `kappaDigest`, a 64-bit non-cryptographic label; (4) f1 tropical content address κ(W) = sorted multiset of the Kleene star; (5) Kappa Distribution registry pins; (6) uor-r4 κ pins (BLAKE3) | **κ-label** (uor-addr, BLAKE3) only; rename (3) "R4 label hash", (4) "tropical κ(W)" |
| **E8 (realisations)** | (1) icosian E8 = 2I ∪ φ2I = H4 ⊕ φH4 (uor-r4 CHARTER §3.1, R4); (2) D8 ∪ (D8+½) coset E8 (SpiralCore, Cl(0,6), Atlas); (3) uor-matmul `E8_I8` codebook = origin + 240 roots + 15 of 2,160 norm-4 points (not Weyl-invariant); (4) hologram-compute `e8cb` 1-bit/weight VQ tier; (5) R4 "E8 CSR cell readout"; (6) wasm-chat "E8 snap"; (7) uor-addr CS-E8, a κ-composition op named after the group; (8) "E8 = 15 orthogonal frames of 16 roots" (SpiralCore) | **E8-icosian**; **E8-D8**; "uor-matmul 256-codebook"; CS-E8 is not E8. The map between (1) and (2) that carries the actions is not established |
| **"proved"** | (1) LexLean "proved" = closed-instance controls discharged by `rfl` / `decide` (~15k); (2) lexlean-r4 frontier: 377 of 378 claims "proved" by rfl; (3) lexlean-r4 conformance "verified" after 3 Nov without running Lean (5022f737); (4) Foundry "kernel-checked" (independent nanoda kernel) vs "proved" (Lean's kernel); (5) "Prism R4 (FA-87) proved route policy"; (6) uor-matmul "some-true" ledger rows citing an absent UorMatMul.lean / TF1; (7) uor-addr Lean: 69 theorems, 1 axiom, `lake build` fails; (8) Hologram engine "exact by proof"; (9) uor-r4 `formal/` READ-MATH lemmas (quantified, no sorry) | Use **checked instance**, **kernel-checked theorem**, **cited, unbuilt**; reserve "proved" for (9)-type quantified theorems that build |
| **Atlas** | (1) UOR Atlas = E8 root-system formalisation in LexLean (12288/96/48); (2) uor-matmul "UOR Atlas" = NAF Laurent-word encoding of IEEE floats; (3) UTQC; (4) f1 v0.21 Atlas facets; (5) M1 "routing atlas" (Cl(0,6) frames) | **UOR Atlas (E8)**; "NAF float encoding" |
| **FBS** | (1) Fractal Block Structure v3.0 spec (external author, centered bilateral extension); (2) SpiralCore BinderPlan, the ternary binder tree of 8-D integer atoms; (3) uor-r4 `stack_fbs_gather` projection; (4) the float trunk stack exported to D11 (`fbs-snapshot`) | **FBS spec**; **binder tree**; **FBS trunk** |
| **D8 / D11** | D8 = the 24 Sep reference ladder (Rungs 0–4) and also the D8 root lattice inside E8; D11 = the integer serving contract (UORLUT01) and also R4's "D11 draft" distilled transition table for speculative decoding | write "decision D8" / "lattice D₈"; "D11 serving" / "R4 draft table" |
| **Rung / Gate** | D8 ladder Rungs 0–4 (Sep); uor-r4 OPERATING-MODEL v2 rung ladder (6 Dec); R4 Rungs 1–3 (recall / beat n-gram / answer); Gate 0 series (uor-r4 KV read, Nov–Dec) vs R4 Gates 0→2E | prefix with the repo: "R4 Rung 3", "uor-r4 Gate 0c" |
| **Studio** | Google AI Studio (author of R4's code); the uor-r4 Studio (Foundry fork, Qwen3 lane under D90); the R4 React Studio; Foundry Studio shell | **AI Studio** (author); **uor-r4 Studio**; **R4 Studio** |
| **Hopf (as used)** | the Hopf map S³ → S² (math); "Hopf phase bias" = golden-ratio-hashed S³ point in the Hopf-MoE router (not the Hopf map of a learned state); "Hopf sectors" = bins of (χ,δ,α) on four raw coordinates; "S³ → S²×S¹" phrasing (topologically wrong globally) | "Hopf map"; "hashed S³ bias"; "Hopf-coordinate bins" |

## 2. Merged glossary (alphabetical)

| term | definition | first use | source (stage1 file) |
|---|---|---|---|
| 0-block control (`--diag-bigram`) / frozen-blocks control | diagnostic runs (v5/v9). |  | r4 |
| 0-LSB speculative decode | draft-then-verify decoding claimed bit-identical to greedy | `63d7efcb` | lexlean-r4 |
| 16-root orbit | orbit of `[2,2,0,0,0,0,0,0]` under the 64 signed-permutation actions; "not the complete E8 root system" | `docs/GEOMETRY.md` | lexlean-r4 |
| 19-table trunk | `lut-discrete-trunk/1` = 4 base + 3 dense + 12 sparse sections. |  | uor-r4-code |
| 2I / C120 / H4 | binary icosahedral group (120 unit quaternions = 600-cell vertices), its abelian cyclic comparator, the H4 Coxeter frame; "signed H4" selectors. |  | uor-r4-archive |
| 2I / H4 roots / 600-cell | binary icosahedral group, 120 unit quaternions = vertices of the 600-cell; 9 conjugacy classes; Re ∈ {±1, ±φ/2, ±1/2, ±1/(2φ), 0}. |  | knowledge-bases |
| 2I group-index lane | lane whose state is an element of the 120-element binary icosahedral group, updated by table | FINAL §8.4 | uor-r4-gapfill |
| 3/8 Resonance Hashing Law | Name in `r4-prime-router-wasm` for its constant pair α₄ = 1/2π, α₅ = 2π | `src/lib.rs:11` | prime-analysis |
| 6k±1 manifold / Hex-Hive / 2i Layer | Z5/Z6 prime residue addressing of agent nodes. |  | knowledge-bases |
| /7 turn memory | exact opening→reply transition tables (`memory.opening`, `memory.reply`) | `GAP_ANALYSIS.md` | lexlean-r4 |
| /8 point key | 8-D Q12 rows voted by L1 plurality (`vote_k = 8`) to recover a paraphrased opening | `GAP_ANALYSIS.md` | lexlean-r4 |
| A1 | D7 integrated attention artifact | #1386 | knowledge-bases |
| A5 word problem | tracking a product of A5 generators; NC¹-complete; separates 2I lanes from diagonal SSMs | FINAL §0 | uor-r4-gapfill |
| ACTIVE / READY / PARKED | mechanism statuses with no terminal state (CHARTER §4.1, D22). |  | uor-r4-core-docs |
| Admission | the K-nearest-cell filter of the shared writer; top-1 ≤ N_adm | admission.md | uor-r4-core-docs |
| admission / kept cells | shortlist of occupied codebook cells before a token is chosen | `docs/ADMISSION.md` | lexlean-r4 |
| advertisement (cell) | a memory cell's published centroid used to route queries | `lab/reports/exp2.md` | uor-r4-gapfill |
| AIM | Arithmetic Invariant Mapping: W = Π concept primes, shared meaning = gcd | `UOR at Layer2.pdf` | prime-analysis |
| amortized per repeat | (offline + Q·online)/Q | INC-0051 | early-routing-gapfill |
| AMR | Angular Manifold Routing | preprint 2026-03-14 | early-routing |
| Anchor orbit | 16-root orbit of (1,1,0⁶) under the 64-group; an orthogonal frame | `uor-r4-discrete/build.rs:232` | spiralcore |
| arena | lineage registry of evaluated configurations (5 rows) | `docs/harness/arena.json` | uor-r4-gapfill |
| (b, φ, r) | base phase mod 35, CRT fiber phase, wheel depth | same | early-routing |
| B1–B6 / G1–G4 | Hopf-MoE reference bugs and parity gates (PARITY-SPEC). |  | uor-r4-labs |
| (b64L) | the one-model recipe (batch 64, long) | claude-301 | uor-r4-loop |
| base_gap, R_min, R_full | routing key / stored state / fallback state | `prime_transport_vs_angular_hopf_head_to_head.md` | early-routing |
| belt | `D8 = classes·context = 96·128 = 12288` | Atlas `Parameters.lean` | prism-lexlean |
| binder forest | ternary causal tree over contexts 1..243 | `docs/BINDER.md` | lexlean-r4 |
| ⚑ BinderPlan / FBS | the ordered base-3 (ternary) tree of 8-D integer atoms built by SpiralCore; FBS = the project's name for it | spiralcore-fbs.md | uor-r4-core-docs |
| Bivector B_ij | L_iL_j, signed permutation, B² = −I | `spiralcore_operator.rs:351` | spiralcore |
| blind sealed panel | panel drawn by a blind fresh-context agent and opened once | claude-469 | uor-r4-loop |
| block / frame / AtlasInstance (`Blk`/`Frm`/`Atl`) | 12-class rank-4 (D4) subsets of the 120 E8 root classes / disjoint non-adjacent block pairs / tight unions of two frames (48 classes) | Atlas `D16`, `D22` | prism-lexlean |
| bridge | Hand-written fast Rust that answers a generated LexLean function only when it can show the same integers, else declines | `kernels-trial/bridge/*`, `fdaaf498` | hologram-research |
| cancel probe | first step of a unit; result classed `instrument` or `mechanism` | README step 5 | uor-r4-loop |
| cand_frac | fraction of the bank scored per query | INC-0048 | early-routing-gapfill |
| carrier | the residual-stream integer vector. **hmem**: per-block SH/associative memory state. **[XRAY]**: per-eval internal-statistics print. |  | r4 |
| Cell | (root of first block, root of last block) over the 16-root E8 orbit, 256 cells. |  | uor-r4-core-docs |
| certificate A / B / E | per-root translation-validation theorems: source→calculus, calculus→declared Rust machine, end-to-end | SPEC §17.17 | prism-lexlean |
| Chebyshev residual | f(x) = ψ(x) − x, ψ incl. prime powers | `AWM/Protocol.md` | prime-analysis |
| Circular-shift null | Rotate the feature series against the target to keep autocorrelation | HISTORY 2026-02-23 | prime-analysis |
| ≡₉₆, class-sigil (h₂,d,ℓ), belt | Sigmatics' byte quotient, its triple coordinates, 48×256 address space | sigmatics spec §1–4 | hologram-research |
| Coarse/fine election | two-level hierarchical output: 64 coarse cells then 64 tokens within a cell. |  | r4labs-fork |
| Combined | exhaustive byte-first codec selection | SC `docs/network/optimization-ledger.md` | spiralcore |
| compiler kernel | a native/SIMD kernel linked in place of a LexLean reference definition under a contract | prismpm proposal 632 | prism-lexlean |
| compute board #2037 | GitHub issue receiving one log line per pod event; "not a communication channel" | compute.md | uor-r4-gapfill |
| context rows | computed-address rows added to the trunk | claude-508, 520–523 | uor-r4-loop |
| control | A frozen LexLean theorem (usually a closed `rfl` instance) bound by SHA-256 before its definitions exist | `bb5be84e` (21 Oct) | lexlean-r4 |
| coordinator | Dec relay role that approved units on the owner's behalf | claude-5xx ORDERs | uor-r4-loop |
| core module | kernel-term data form of a Lean library inside `.lex.tex` | SPEC §17.10 | prism-lexlean |
| CPX8 | 8 secondary complex keys on the second H⁴ factor | INC-0071 | early-routing-gapfill |
| critical identity | neg(bnot(x)) = succ(x) | uor-framework concepts/critical-identity.md | uor-core |
| ⚑ CS-G2…CS-E8 | κ-label composition operations named after exceptional groups | uor-addr composition/mod.rs | uor-core |
| CTRL-nnnn | seed-major fairness control re-run | CTRL-0001 (5 Mar) | early-routing-gapfill |
| D-numbers (D0–D39) | owner/council decisions in DEC. |  | uor-r4-archive |
| ⚑ D11 / `UORLUT01` | the integer serving artifact format (lookup tables, no float) | m1-* (Oct) | uor-r4-loop |
| ⚑ D11 / UORLUT01 / lut-stack/5 | the integer serving contract, its container, and the unsnapped export schema. |  | uor-r4-core-docs |
| ⚑ D11 draft | distilled transition table for speculative decoding. |  | r4 |
| D22 configuration negative | a loss that closes only the exact tested configuration. |  | uor-r4-labs |
| D5-a / D5-b | residency vs sparsity forms of the terminal serving invariant (D38). |  | uor-r4-archive |
| D68 hold | decision-review hold on a registered item. |  | uor-r4-labs |
| ⚑ D8 ladder / Rungs 0–4 | 24 Sep gated plan (doc 12 §6). |  | knowledge-bases |
| ⚑ D84 / D94 | CPU research authority / bounded-dot-product rescope with freeze. |  | r4labs-fork |
| ⚑ D85 / Native Q31 | from-scratch Q31 SpiralCore/FBS byte model | `native_q31_lane.rs` | lexlean-r4 |
| ⚑ D87 corpus | 1B-token DeepSeek V4.1 Flash donor corpus | claude-400–405 | uor-r4-loop |
| D90 | uor-r4 owner exemption allowing the Qwen3 V13 lane in the Studio only | `wasm-v13-foundry:README.md` | lexlean-r4 |
| D97 training-only crate | excluded crate whitelisted from ratchets if nothing depends on it | `ratchet.rs:26-31` | uor-r4-code |
| De-stickied target | sign(R_{t+h} − R_t) or TRAIN top-decile exceedance | `AWM/Protocol.md` §4 | prime-analysis |
| Demarc | boundary in the v4 coupler contract (five of them) | upload PDF | spiralcore |
| dual-surface ratchet / RatchetGen | per-tick LexLean module plus a debug_assert in one Rust function, lowering "residue" | `dual_surface_ratchet.rs` | lexlean-r4 |
| e8cb | E8 lattice-codebook VQ weight tier, 1 bit/weight | HC `quant_tier.rs:21` | hologram-research |
| eff_buckets, eff_b | exp(entropy of bucket occupancy) | INC-0160 | early-routing |
| eff_ratio | PERM/ORIG eff_buckets (proxy) or K/eff_b ("vs dense", LM) | INC-0161/0171 | early-routing |
| ◆ engine tick | (hologram-research) One deterministic cycle of rule30's research engine **/** (lexlean-r4) one run of the R4-28 CI loop: discover, audit, deduce, compile, mint, push | rule30 `tools/r30/engine.py` / `README.md` | hologram-research, lexlean-r4 |
| ExactIdentity (EI) | control arm that replaces geometric reads with exact identity matching. |  | knowledge-bases |
| EXCT | exact-context precedence lane in the T1 scorer. |  | uor-r4-archive |
| Export gap | served-integer minus float score (D37/D73). |  | uor-r4-core-docs |
| FA-96 / FA-97 | MCP tool-grant kernel / MCP agent bridge | foundry `model/ids.toml` | prism-lexlean |
| Fano cycles (v63) | (124)(235)(346)(457)(561)(672)(713) | `spiralcore_operator.rs:39` | spiralcore |
| Fatelines | Project name on the Verdant Studio plan v4 | VS docs/verdant-studio-plan.md:3 | infra |
| ⚑ FBS | (spiralcore) the project's ternary binder tree ("Atomic Ternary FBS") **/** (uor-r4-code) Fractal Block Structure, used here as ordered ternary context + signed-axis transport): in code, the projection `stack_fbs_gather` — gather 8 lanes of an atom and flip signs by code bit 3 **/** (uor-r4-loop) the float trunk stack exported to D11 (Flock/block structure); `fbs-snapshot`, `fbs-export` | SC `docs/mechanisms/spiralcore-fbs.md` / `stack/session.rs:4041` / fbs-cost-profile/claude-157 | spiralcore, uor-r4-code, uor-r4-loop |
| fiber balance β | (ρ₁−ρ₂)/(ρ₁+ρ₂), drives shell multiplier | INC-0138 | early-routing-gapfill |
| Fibonacci dimensionality split | Claimed base/dimension resets at Fibonacci primes 2, 3, 5, 13 | M-CPPV docs | prime-analysis |
| final_static | reuse final chart's route for all EMA steps | INC-0043 | early-routing-gapfill |
| Fingerprint lock | SHA1 of x_kept, u_bp, θ_mod, R that every worker must match before reporting | HISTORY 2026-02-22 | prime-analysis |
| FIT / PRE-RUN / GO | non-author test-fitness stamp, pre-run review, run release | README; D67 | uor-r4-loop |
| FK-01..09 | Forge kernel invariants | foundry README | prism-lexlean |
| flat Merkle skeleton | ADR-060 canonical form of GGUF/ONNX/safetensors with BLAKE3 leaves per tensor | uor-addr gguf/mod.rs | uor-core |
| Frame (E8) | orbit of 16 roots = 8 orthogonal antipodal pairs; E8 = 15 frames | this report (MECH-02) | spiralcore |
| frontier claim | `frontier.toml` record with prompt, target_reply and `lean` theorem; "proved" = `rfl` | `frontier.toml` | lexlean-r4 |
| frontier.toml | rule30's claim register | rule30 README | hologram-research |
| gain–shape | factorisation x = r·u, r = | x | uor-r4-gapfill |
| Gate 0 | the D94 10-pair overfit and fact-switch test, bar 20/20. |  | uor-r4-core-docs |
| Gate 0 … 0n | D94's staged tests of the in-context read | claude-457–475 | uor-r4-loop |
| Gate 0/1/2A–2E | native-line verification ladder (§3 MECH-r4-12). **Rung 1/2/3**: recall / beat n-gram baselines / answer prompts. |  | r4 |
| Gate0c / Gate0d P, M, W, Q | Gate 0c Pool A (train, 1,652 dialogues) / Pool B (64 held-out templated facts); Gate 0d splits: P new prose templates, M novel single-word (multi-token) values, W multiword values, Q multi-token in new prose (claude-458…462). |  | r4labs-fork |
| GCM-L | phase-2 plan: SmolLM2-135M converted to a κ-Lorentz hybrid | `lab/reports/arch2.md` | uor-r4-gapfill |
| Genesis Seal / Fair Witness | MAC-derived initial identity elevated to content identity; OTel-broadcast merge record | same | prime-analysis |
| GLLM | "geometric language model" lines v9–v11 (`UORGLLM9`) | `gllm_v9.rs` | lexlean-r4 |
| GNAF | request/certificate format for optimality over a declared system universe | SPEC §17.15, §17.18 | prism-lexlean |
| golden gates | prime-norm icosian rotation words (Parzanchevski–Sarnak) | FINAL §6.4 | uor-r4-gapfill |
| golden radial bridge | R_φ(z) = φ·E(z), direction-preserving radial shell map, Fibonacci step in ℤ[φ] | pipeline-map / ADR-0003 §5 | uor-r4-gapfill |
| `Grounded<T>` | sealed wrapper only the pipeline can mint; carries certificate, bindings, fingerprint, trace | concepts/grounded-wrapper.md | uor-core |
| Guest projection | vRAM host-side packed matrix projection on a guest DIMM page | VR docs/device-verification.md VR-28 | infra |
| HAR | Hopf Angular Routing: sector from Hopf base (χ, δ) and fibre phase α of a 4-coordinate chart | `R/The Mathematical Architecture of the R4 Prime Router….md` | prime-analysis |
| health gate | route-health thresholds incl. runtime_ratio_vs_r0 ≤ 1.15 | kickoff 5 Mar | early-routing-gapfill |
| Hebbian weights | strategy weights w ∈ [1,16] updated +2/−1 per tick | `model/engine.toml` | lexlean-r4 |
| Hex-Hive topology | Addresses on primes p ≡ ±1 (mod 6) as two "orthogonal" bands | `Prime R4 Router Research Report.md` §2 | prime-analysis |
| Hex-Hive, 6k±1 manifold | prime residue-class addressing of agents | PR report 2026-05-24 | early-routing |
| History / BFS action | ordered bivector sequence between roots; composed action | `spiralcore_fbs.rs` | spiralcore |
| HK-nn | Numbered rule of Hologram's agent kernel (e.g. HK-71 agent writes only the model; HK-37 memo word) | H@main README | hologram-research |
| ◆ `.holo` | (hologram-research) Content-addressed archive: compiled graph (HC v4, BLAKE3 footer) or self-verifying Prism app; also Hologram's HF model objects **/** (prism-lexlean) Prism/Hologram application archive (v4 BLAKE3; v5 UORC; ADR-019 manifest identity) | HC README; H@main README / prismpm README, ADR-016..019 | hologram-research, prism-lexlean |
| Holo / UORR4V13 | Qwen3 GPTQ-int4 pure-integer container and runtime | `holo_geometric_runtime.rs:1` | lexlean-r4 |
| ⚑ Holo Build / Holospace / Hologram | Browser IDE / old repo-product name / product | H@main `README.md:8-14` | hologram-research |
| holo/1, HOLOVIEW | Prism profile of the archive; portable View bundle | prismpm README | prism-lexlean |
| ⚑ `hologram.engine/1` | Hologram's on-device generation service contract | H@trial `engine/README.md` | hologram-research |
| HoloV13 / HoloTok13 / UORTK13 | lexlean-r4's integer Qwen3 model type / tokenizer type / its byte format | `kernels-trial/r4-engine/src/lib.rs:12,85` | hologram-research |
| honesty ledger: some-true / build / open | cited-not-established / built-and-oracle-checked / measured-never-asserted | uor-matmul README | uor-core |
| honesty level | per-claim level in `model/ids.toml`/`ledger.toml` (`build`, `some-true`) | lexlean README | prism-lexlean |
| Honesty pass | the 2026-09-08 withdrawal | #1198 | uor-r4-archive |
| Hopf phase bias | learned E×4 matrix on a golden-ratio-hashed S³ point added to MoE router logits. |  | uor-r4-code |
| HOPF_BASE / HOPF_TRANS | sectors on (χ,δ) / on (χ,δ,α̃) with transport | INC-0062/0145 | early-routing |
| HostBounds | trait carrying every capacity bound (INLINE_BYTES, FP_MAX, TR_MAX) per ADR-018/060 | uor-foundation-verify lib.rs | uor-core |
| HQMQ | MIT/IBM 2026 quaternion KV quantizer (arXiv 2605.27646), prior art for the founding idea | FINAL §2.1 | uor-r4-gapfill |
| hub kernel | holohub's Lean-proved decision procedure for a file request | holohub.io/app | hologram-research |
| H⁴×H⁴, product field | routing factor × discrete complex field | INC-0055; MATH_CONTRACT | early-routing |
| I1–I5 | serving efficiency invariants (sparse access, bytes/token, bounded candidates, no multiplier…). |  | uor-r4-archive |
| Icosian / icosian-mantissa | weights as products of icosian (2I over Z[φ]) table entries plus a small power-of-two mantissa. |  | uor-r4-archive |
| Icosian snap (S1.4) | nearest of 120 unit icosians (2I) by `A+Bφ` scores | `stack/kernels.rs:1095` | uor-r4-code |
| Instrument that could not fail | harness that passes by construction (RESEARCH). |  | uor-r4-archive |
| internal / visible split, delayed visibility | futures diverge / compressed-state count rises | same | early-routing |
| Isotropic closure σ_Q | 1 − Σ(p_i − 1/n)²/(1 − 1/n) | `iso_symmetry_preprint.md` §2.1 | prime-analysis |
| `just vv` | template acceptance gate (fmt, template-check, model, lint, test, features, deny) | `Justfile:6` | lexlean-r4 |
| K1 source provider | The open Lean term that would close the RH bridge non-circularly | `FML/output/full_repo_closure_audit_2026-02-25_postw73_recheck.md` | prime-analysis |
| Kept fibre | retaining the S¹ phase lost by the Hopf map | hopf-observation.md | uor-r4-core-docs |
| ⚑ kernel-checked vs proved | in-tab verdict by an independent kernel (nanoda) vs acceptance by Lean's own kernel | foundry `v2/serverless-prove/REPORT.md` | prism-lexlean |
| Keyless relay | host forwards sealed MVM envelopes without message keys | SC `README.md` | spiralcore |
| kill list | seven ordered falsification stages (MECH-07) | `KILL_LIST_TRACKER.md` | early-routing |
| Kuramoto Time | logical clock (level, epoch, phase bin, coherence) from an oscillator order parameter | SC `projects/spiralcore/warm-cache/KURAMOTO_TIME.md` | spiralcore |
| ◆ kv-ptr / kv-ptr-adv | (r4labs-fork) UORBFY04 model with integer pointer/copy readout / with advancing copy cursor (claude-459 / claude-463). **/** (uor-r4-loop) KV read with pointer copy / advancing copy | claude-459/463 | r4labs-fork, uor-r4-loop |
| KVAR | gated overwrite key-value store with hand-wired previous-token address | #1379 | knowledge-bases |
| L-NNN lesson | a durable mistake record with trigger phrases, paths and a guard | `docs/harness/mistakes/` | uor-r4-gapfill |
| Label stickiness | Persistence of R across overlapping windows that lets trivial predictors score | `AWM/PROJECT_HANDOFF.md` | prime-analysis |
| Labs | autonomous agent teams (Claude, Codex, DeepSeek/OpenCode, Anti-Gravity, Kimi PM) with boards #1511–#1515. |  | uor-r4-archive |
| Leader / stateless worker | One chat holds trajectory state; workers recompute from scratch and print JSON | `AWM/Protocol.md` §10 | prime-analysis |
| `lean4-prod` | independent Lean→LCNF/Rust generator used as differential oracle and named-root exporter | SPEC §17.19; prismpm README | prism-lexlean |
| lease / takeover / reap | GPU reservation by lab+session; reuse only after expiry; deletion of idle unleased pods | compute.md | uor-r4-gapfill |
| Levi-Civita phase transport | α_t = α + ½λ cos(2χ) δ | same | prime-analysis |
| `.lex.tex` | LexLean source: controlled LaTeX with lexicon-declared vocabulary, optionally embedding `semanticmodule` / `coremodule` data | lexlean README | prism-lexlean |
| LexLean | Closed-lexicon `.lex.tex` language whose JSON AST compiles to Lean 4 and projects to Rust | `README.md:3` | lexlean-r4 |
| LexLeanPreserve certificate | Kernel-checked proof that a generated Rust program preserves its LexLean definition's semantics | VE generated/*/evidence/certificates | infra |
| lift register / frontier | UORust's per-function record of what lifted to LexLean | UORust frontier.toml | uor-core |
| lift register / residue | classification of Rust functions as lifted/effect/foreign/residue | `model/lift_register.json` | lexlean-r4 |
| Lifting Givens | 3-shear reversible rotation with β=−2t/(1+t²) | `butterfly_rotor.rs:205` | uor-r4-code |
| lower / upper bank | T=2500 / T=40000 anchors | INC-0094–0134 | early-routing-gapfill |
| M-CPPV | Multi-Dimensional Complex Polar Prime Visualization: r = 1/gap, θ = 2πp/φ | `R/Technical Specification_ M-CPPV….md` | prime-analysis |
| M1–M8 | milestones (STATE.md): language base; grounded reply; durable memory; one served model; laptop cost; reasoning and coding; distribution; alpha. |  | uor-r4-core-docs |
| `m2-fresh256` | M2 two-fact recall panel (256 rows, 128 pairs); a dev panel since claude-468 | claude-326 | uor-r4-loop |
| Macroscopic Stability Shelf Λ | −log(1−σ_Q) | Zenodo 20091456 | early-routing |
| Mailbox / FlowMux | MVM vsock services on ports 5257 / 5253 | SC `README.md` | spiralcore |
| Mirror note | CURRENT_DIRECTION demoted to non-canonical | 12–13 Mar | early-routing-gapfill |
| MRS / 3-Attractor | Multiplicative Resonant Sieve; parity-reduction orbit ending at 3 used to rank Mersenne exponents | Mersenne preprint | prime-analysis |
| MUDBench | multi-agent text-world LLM agent benchmark | PROJECT_CHARTER v0.1 | early-routing-gapfill |
| ⚑ MVM-Wasm | RV64IMAC Linux userland microVM in wasm | `mvm.rs:1` | lexlean-r4 |
| native concentration | post-hoc name for top-1 routing without aux loss | commit 0599a30, 2026-03-26 | early-routing |
| NCQ | native credit/qualification research series (prefix of PRs and branches; "ncq" lab tag), 30 Nov–2 Dec; first R4L appearance `ncq/sc-006b6`. |  | r4labs-fork |
| NCQ-001 | Codex method-lock line (S21–S29) | ncq-001o…s | uor-r4-loop |
| non-Prism line budget | rule that handwritten (non-model) code must delete ≥ as many lines as it adds | foundry `verification/*` | prism-lexlean |
| object-v1 / SCMOBJ01 | SpiralCore transfer frame and object identity | SC `docs/specs/spiralcore-v1.md` | spiralcore |
| OMEE | abbreviation used here for `docs/labs/one-model-end-to-end/`. |  | uor-r4-labs |
| operate workflow | GitHub workflow through which verdant-studio is changed by its App bot | VS README.md | infra |
| Orbit roots | 16 vectors ±2e_i±2e_j | `discrete_d11.rs:570` | uor-r4-code |
| ORDER / REPORT | one unit's written order and its account, in `docs/loop/tasks/<item>/<lab>-<n>/` | README | uor-r4-loop |
| p-f, Fresh V2, DEV | held-out-phrasing panel, fresh-values panel, development panel (14,287 rows). |  | uor-r4-core-docs |
| P0–P3 | Prism assurance levels | prismpm proposal 269 | prism-lexlean |
| P_succ | admission rate of the A8 address-cell writer | m7-studio-connect-wasm-engine/antigravity-21 | uor-r4-loop |
| P_succ / admission | count of rows whose target token's writer cell is among the reader's admitted candidates (reachability) — L/attention-rows-q1-diagnosis-2026-10-18. |  | uor-r4-labs |
| pair rows | i16 rows addressed by the product of two tokens' primes | claude-370/384 | uor-r4-loop |
| Path A | in-trunk integer sparsemax attention | claude-485 | uor-r4-loop |
| phase4d, phase4_dims | polar sectoring on four chosen coordinates | INC-0001/0002 | early-routing |
| Pick read | exact XOR + popcount hard read | claude-408 | uor-r4-loop |
| planted defect | deliberately broken input that a gate must reject to count as evidence | `AGENTS.md` | lexlean-r4 |
| planted fault / break | a declared edit that must turn a gate red for the gate to count | harness README | uor-r4-gapfill |
| pmax, rel_diff | mean max-sector probability; | ORIG−PERM | early-routing |
| Presence counts | D29's rule that banned code may not be compiled or loaded even if never run. |  | uor-r4-core-docs |
| prime transport | primorial-wheel admissibility system (MECH-13) | `prime_transport_canonical_framework.md` | early-routing |
| PRISM | Polymorphic Resolution and Isometric Symmetry Machine; Define → Resolve → Certify | uor-framework guides/implementing-prism.md | uor-core |
| Prism Factory | release-obligation router as a certified model | prismpm `prism-factory/` | prism-lexlean |
| Prism id | Login-free identity whose id is the κ of its genesis record; `prism/identity/4` | ST docs/prism-id.md; VE identity/PROTOCOL.md | infra |
| ⚑ Prism R4 (FA-87) | Foundry's proved route/engine/weights policy for chat turns | foundry `app/src/PrismR4.lex.tex` | prism-lexlean |
| Prism, prism-code | UOR app toolchain (`check/build/verify/run`) running LexLean and Lean's kernel as wasm | H@main README | hologram-research |
| `prism-code` | portable JS runtime/CLI with LexLean front end + Lean kernel in wasm | prismpm `sdk/npm/prism-code` | prism-lexlean |
| PRLL | rational integer mass allocation summing to 1,000,000, used instead of softmax | `src/R4/ExactArithmetic.lex.tex` | lexlean-r4 |
| Probe addressing | readout partition addressed by probes for O(1) serving. |  | r4labs-fork |
| Probes | number of best cells visited by the served reader. |  | uor-r4-labs |
| ◆ production root | (hologram-research) A LexLean definition exported to generated Rust (`rust-std`) **/** (prism-lexlean) a language-1.2 definition declared exportable to certified Rust | trial commits `ed5be181` ff. / SPEC §17.13 | hologram-research, prism-lexlean |
| Psumbook | Per-centroid partial-sum table for LUT-GEMM | HC `fca55217` | hologram-research |
| Publish (2026-12-01) | the squash + ancestor-merge return of R4L work to UOR. |  | r4labs-fork |
| Q | Hologram's own agent ("on-device brain of the Hologram web OS") | H@main docs; HF cards | hologram-research |
| Q / T | query repeats / bank size in route names | INC-0076–0087 | early-routing-gapfill |
| Q0 / Q1 quantum level | Byte (256) / 16-bit (65,536) domain at which a function is tabulated | HC `lut-ring.mdx` | hologram-research |
| Q15/Q18/Q48 | fixed-point scales (score mass out of 32,768; credit; served prior score). |  | r4labs-fork |
| Q1_STOP_FOR_DIAGNOSIS | registered stop when admission falls below 500 or ½ of init by batch 4,096. |  | uor-r4-labs |
| Q31 native state | D85 fixed-point one-state representation | codex-1…17 | uor-r4-loop |
| QIMC | Quantum Information Merge Conflict (Casey's framework), used as framing | Mersenne preprint; `README_1.md` | prime-analysis |
| QIMC prime | identity hashed to a prime index | PR `server.py:404` | early-routing |
| QM2 | icosian-pair direction + 2-bit-mantissa scale quaternion weight. |  | uor-r4-labs |
| R (prime-window residual) | (P − E)/√E over [x, x e^Δ), Δ = 0.01 | `AWM/Protocol.md` §4 | prime-analysis |
| R0 / R5 / R5B / R5A | k-means route / phase4d route variants | INC-0001–0011 | early-routing |
| R1–R5 | ROADMAP §0 serving rules, made sole contract by D11. |  | uor-r4-archive |
| ⚑ R4 (two meanings) | (knowledge-bases) (a) "Riemannian 4": ℝ⁴ ≅ ℍ with Spin(4) ≅ SU(2)×SU(2) acting by q ↦ a q b⁻¹, the structured space Casey intends; (b) an unstructured 4-vector `R4Vector` in the prime-router's coordinate code. Per the 31 Jul "Understanding NANDA" chat, the router used (b) while the quaternion Spin(4) module (`cd_space.rs`, gated by `--r4-attention`) never touched routing. Also "R4 block" = a 4-dim slice of an attention head **/** (prime-analysis) ℂ² ≅ ℝ⁴ embedding of n via residue phases (spinning top); later "R⁴ tangent space" | #1014: 12 per head / `FML/output/conjecture_r4_candidate.md` (2026-02-16) | knowledge-bases, prime-analysis |
| ⚑ R4-NN | registered capability ID (85 at HEAD) | `model/ids.toml` | lexlean-r4 |
| R4G1 | the graph-compiler artifact/runtime format | ADR-0001 normative scorer; retired from wasm by #2345 | uor-r4-archive |
| Rank code / rank bits | mean log2(rank+2) of the target in the model's ordering (BLOCKERS); log2(rank+1) in PROBE-scaling. |  | uor-r4-labs |
| Rattling agents / RII | Entropy-biased walkers on modular grids; Resonance Interference Index | `Structured_Rattling….pdf` (Jul 2025) | prime-analysis |
| reader A / C | standalone M2 question readers (`UORRDR05` conjunction) | claude-443–451 | uor-r4-loop |
| Reader line | separate M2 answer readers (conjunction reader A/C, span reader codex-4422), dropped by D92/D93. |  | r4labs-fork |
| (Σ₇, sep)-realisation | weighted structure used in recursive C₇ independent-set products | SH `arxiv_paper_c7_lower_v2/main.tex` | spiralcore |
| realization calculus | LexLean's closed first-order target language with kernel-checked denotation | SPEC §17.14 | prism-lexlean |
| receipt | one JSON ledger line proving a skill was used or a role dispatched | `docs/harness/README.md` | uor-r4-gapfill |
| RED / GREEN, `LLR3005`, `LLV7002` | missing-module failure before implementation / kernel rejection of a planted mutant | `docs/EVIDENCE.md` | lexlean-r4 |
| rel_diff | (pmax_ORIG − pmax_PERM)/pmax_PERM | INC-0142 | early-routing-gapfill |
| Replay digest | sha256 over a full self-fed panel replay; the parity gate. |  | r4labs-fork |
| RHT | randomised Hadamard transform (xorshift sign flips plus FWHT-32) | `holo_geometric_runtime.rs:46` | lexlean-r4 |
| Rivals / two-term | hinge over k nearest wrong tokens; tail (k=256) + w·head (nearest rival). |  | uor-r4-labs |
| `role_swapped` / `no_memory` / `nokv` | controls: the pair mate's question, no memory, no KV read | claude-457/468 | uor-r4-loop |
| Roles 1–3 | the three legitimate geometric jobs (doc 12 §4). |  | knowledge-bases |
| Route read / flock read | integer reads walking the ternary tree / transporting kept payloads | SC `docs/geometry/spiralcore.md` | spiralcore |
| RR-nnn | research-run id paired with INC file (commits) | c4f4449 | early-routing-gapfill |
| RR-nnn / INC-nnnn | research-run branch id / increment record (one decision per file) | AIR `docs/research/INCREMENTS.md`, 2026-03-06 | early-routing |
| Rule 1+2 | T1/R4G1 scoring rule (exact context, then graph chain, then root prior). |  | uor-r4-archive |
| Run Prism / Run WASM | UOR Containers' executable rendered from its Run model, serving MCP | CT README.md | infra |
| ⚑ Rung 1–5 | the OPERATING-MODEL v2 ladder | 6 Dec | uor-r4-core-docs |
| RuntimeV1 | ternary/Kuramoto/CA replay codec with exact residual | SC `docs/specs/2026-10-30-shared-runtime-design.md` | spiralcore |
| scale window | one of 16 zeta-basis "experts" in prime-router | PR `server.py:602` | early-routing |
| screen / confirm / finalize | 1 / 2 / 4-seed stages of a run | INC-0001 | early-routing |
| Secant surrogate | root-edge credit for hard selection | same | spiralcore |
| Selector page | vRAM 64×64 page with per-row byte pairs and one shared 64-bit column mask | VR device/CAPACITY.md | infra |
| SEM_ORIG / SEM_COL_PERM | PPMI-SVD embeddings / column-shuffled copy | INC-0142 | early-routing |
| semantic-module/2 | LexLean language-1.2 AST schema (declarations, theorems with `proof.kind`, `axioms`) | `src/R4/*.lex.tex` | lexlean-r4 |
| Served vs dense | top-1 through the 256-cell/512-candidate reader vs exact full-vocabulary nearest. |  | uor-r4-labs |
| some-true / build / open | conformance claim levels (authority / built here / measured) | CONFORMANCE.md | uor-r4-gapfill |
| SPH | Single Prime Hypothesis: "primality is an emergent property of the type declaration" (UOR) | `R/The R4 Prime Router_….md` §3 | prime-analysis |
| spin_H, σ_H | H-step admissibility word; compressed state (b, spin_H) | same | early-routing |
| Spinning-top observables | precession ½(Δφ₁+Δφ₂), nutation ½(Δφ₁−Δφ₂), wobble Δnutation | `FML/conjecture_r4_candidate.py` | prime-analysis |
| ⚑ SpiralCore (geometry) | (spiralcore) Wood's exact octonion/Cl(0,6)/E8 instrument; v63 convention in R4 **/** (spiralcore) R4-Laboratories Rust lossless object-transfer library | SC `docs/geometry/spiralcore.md` / SC `README.md` | spiralcore |
| ⚑ SpiralCore signed axes | the 512-byte `AXES` table = 64 signed permutations of 8 coordinates | `discrete_d11.rs:378`, accessor `spiralcore_signed_axes` `:1897` | uor-r4-code |
| ⚑ SpiralCore v4 Coupler | Dec 2026 five-demarc fail-closed edge contract | uploads | spiralcore |
| split transport, eps_high | per-harmonic blending; ε=1 freezes higher harmonics | train-free probe 2026-04-09 | early-routing |
| ⚑ SPVS / SpiralCore vsock | 16-byte vsock framing for zero-NIC guest networking | `mvm.rs`, R4-37 | lexlean-r4 |
| stack contract | generated record of one model composition (source, artifact, probes, non-claims) | `docs/model/STACK-CONTRACT.md` | uor-r4-gapfill |
| Stage T | the discrete trunk training stage that produced the M1 lineage. |  | uor-r4-core-docs |
| Starling Flock (runtime) | sparse attention position selection (sink ∪ window ∪ top-k / priority bins); distinct from the M1 Flock read | `r4_geometric_stack.rs` | lexlean-r4 |
| Starling Flock attention | lexlean-r4's 128-bit-signature sparse attention selection (`k_sig128`) | lexlean-r4 `holo_geometric_runtime.rs:3` | hologram-research |
| Starling read | softmax-free sparse attention over ~7 geometric neighbours. |  | uor-r4-archive |
| STCH / STCH2_RS | Stitch 2-of-3 XOR parity shards; VerdantUI's Reed–Solomon 4-of-8 successor | ST README; VUI DEC-022 | infra |
| Std / Req / Der | Verdant Studio's three citation kinds admitting every construct | VS docs/verdant-studio-plan.md | infra |
| Stereographic gate | g(z)=z²/(1+z²), the project's sigmoid substitute | V4, D97 `rgate`, ste-train | uor-r4-code |
| ⚑ Stitch 2-of-3 | XOR parity sharding: any 2 of {A, B, A⊕B} recover | `stitch_fabric.rs` | lexlean-r4 |
| ⚑ stitch.signal/1, stitch.channel/1 | Stitch's signed signalling profile and DataChannel framing protocol | ST docs/channel-flow.md | infra |
| ⚑ Studio | Google AI Studio / Gemini instance that authored R4's code and gate bundles (12-08 onward). |  | r4 |
| Symmetry invariant τ | (Δ_v − 2Δ_h)/(Δ_v + 2Δ_h) | same §2.2 | prime-analysis |
| ◆ T2 | (uor-r4-core-docs) the bigram successor count table control (6,300/14,287 on DEV). **/** (uor-r4-labs) query-token bigram count table baseline. **/** (uor-r4-loop) bigram (successor) count table baseline | claude-201 | uor-r4-core-docs, uor-r4-labs, uor-r4-loop |
| T_b, T_x, T_y, T_c, T_z′, T_r* | operator algebra v25 | `prime_transport_router_design_synthesis_v1.md` | early-routing |
| table path / tabulation | T[i][p][c] partial sums, C = Σ table reads; no multiply in column loop | uor-matmul README | uor-core |
| TAU002, SBI030, SBI080 | event-gate τ=0.02; score-bias λ=0.30, 0.80 | INC-0128–0132 | early-routing-gapfill |
| template-contract/2 | Prism template rules R1–R6 (registered claims, scenarios, kernel-proved build claims) | VS README.md; U4 AGENTS.md:23 | infra |
| tensor-quotient | Prism package set for certified IEEE binary64 division plus Arm reference sine/log ("unified quotient scope", VE-80) | VE generated/tensor-quotient; VE 69e2322 (2026-11-24) | infra |
| TEST FITNESS | non-author review verdict on a pre-registration (FIT/NOT_FIT) | prep sheets | uor-r4-gapfill |
| TEST FITNESS: FIT / NOT_FIT | fresh-context reviewer verdict on a pre-registration sheet. |  | uor-r4-labs |
| TF1 | "Formalization of the Transformer over the UOR Atlas" (not located) | uor-matmul authorities.toml | uor-core |
| theory-deferred (Path-4) | ontology classes with no computable impl by design | docs/theory_deferred.md | uor-core |
| Tier I / Tier II (shannon) | pure-kernel Lean proof / independently replayed exact witness | SH `README.md` | spiralcore |
| TLA / R4G1 | teacher-distilled table-native kernel (T1). |  | knowledge-bases |
| TLA3…TLA8 | eras of the transformerless lookup artifact format | re-pins after format changes; #291–#340, #637 | uor-r4-archive |
| translated retrieval | routed kNN retrieval harness vs dense exact | INC-0048 (6 Mar) | early-routing-gapfill |
| Transport T(i) | wrap_to_π(θ_{i+h} − θ_i)/2π | HISTORY 2026-02-23 | prime-analysis |
| trivial carrier | answer preserved in an initial component; no computation | carrier probe 2026-04-09 | early-routing |
| `Trop<E>` / TropAcc | (max,+) element type and accumulator; argmax witness via `gemm_selected` | uor-matmul README | uor-core |
| ⚑ tropical content address κ(W) (f1 sense) | sorted multiset of finite off-diagonal entries of the Kleene star W* | f1 docs/characteristic_1_constructions.md §1 | uor-core |
| ◆ Tsallis-16 | (knowledge-bases) compact-support polynomial replacement for softmax (q-exponential family) used in the Dec Hopf-MoE. **/** (r4) softmax replacement w ∝ clamp(1+(z−z_max)/16,0,1)^16. **/** (uor-r4-code) `relu(1+(s−max)/16)^16` normaliser (Hopf-MoE). **/** (uor-r4-labs) Q15 integer entmax-like normaliser in Hopf-MoE (v ← clamp(32768+round(2048d)), squared 4×). |  | knowledge-bases, r4, uor-r4-code, uor-r4-labs |
| Two-term objective | tail hinge over k rivals plus w × head-margin term. |  | r4labs-fork |
| ⚑ UOR Atlas | (prism-lexlean) E8-root-system formalisation (UOR-ATLAS-FORMAL-001) with blocks, frames, AtlasInstances, W(E8)/±1 action **/** (uor-core) NAF Laurent-word encoding of IEEE floats in Z[X,X⁻¹]/(X−2) | lexlean `examples/uor-atlas` / uor-matmul README "Floats are codes" | prism-lexlean, uor-core |
| UOR-ADDR | UOR addressing spec: canonical JSON realization with hash axes (SHA-256, BLAKE3) and published byte-identity fixtures | MVM workload_address.rs (2026-08-27) | infra |
| UOR-GNAF | UOR Global Non-Adjacent Form: certified-optimal extraction over a sealed universe | WASM-GEMM-GNAF authority/ | uor-core |
| uor-hopf-256k / 1.5m / 6m | native tiers (names ≈ sparse parameter scale). |  | r4 |
| `uor-pod` | the shared GPU pod CLI (lease, run, reap, ledger, #2037 log) | `docs/labs/compute.md` (5 Oct) | uor-r4-gapfill |
| ⚑ uor-r4-mvm | RV64IMAC userland interpreter from lexlean-r4, the Studios' "MVM" | U4 crates/uor-r4-mvm/README.md | infra |
| ⚑ UOR4 v2 `.uor-r4.bin` | Dec export format for the Hopf-MoE. |  | knowledge-bases |
| `UORBFY01`–`04` | Butterfly V4 (reversible butterfly-rotor integer trunk) | antigravity-2…8 | uor-r4-loop |
| UORBFY04 / Butterfly V4 | lifting-Givens butterfly + S³ rotor trunk checkpoint format. |  | uor-r4-core-docs |
| UORC | Verdant's progressive LOD0→LOD4 asset stream | VE app/src/Tensor.lex.tex:204 | infra |
| UORKV01 | Byte layout of a saved R4 KV state (`k_i16,k_scales,k_sig128,v_i16,v_scales` per layer) | `kernels-trial/r4-engine/src/state.rs:7-10` | hologram-research |
| UORL / .uor-lut | native integer model format v2–v8. **UOR4 / .uor-r4.bin**: converted ternary checkpoint format v1–v3. **UORT/UORM**: token/mask file headers (64-byte UORT v1). |  | r4 |
| UORLUT01 / lut-discrete-trunk/1 | M1's 19-table integer artifact. |  | uor-r4-labs |
| UORLUT01, lut-stack/7, /8 | integer LUT model container (writer table, SpiralCore/FBS layers, Hamming heads, /7 turn memory, /8 point key) | `GAP_ANALYSIS.md` | lexlean-r4 |
| UORMEM01 | durable memory envelope wrapping history and a UR4SESS1 snapshot in the object store | desktop-client.md | uor-r4-gapfill |
| UOROBJ01 | ternary 32-byte content-addressed object manifest/store | SC `crates/uor-r4-object-store/PROTOCOL.md` | spiralcore |
| UORR4V13 | pure-integer quantized Qwen3 runtime format (Studio). |  | uor-r4-core-docs |
| UORTRN01 / UORBFY04 / UOROBJ01 / UOR4 v2 / UR4SESS1-3 / UORMEM01 / UORMVM01 / R4G1 / TLA7 | artifact magics (see MECH entries). |  | uor-r4-code |
| uorust lift register | Per-function record of which product functions are lifted to proved claims | VE frontier.toml | infra |
| UTQC | Universal Topological Quantum Computer (Holospaces); afflom/UOR-Atlas-UTQC | uor-matmul authorities.toml | uor-core |
| Verdant Tensor | `verdant-tensor` crate: semiring contraction substrate over uor-matmul; later the certified float primitive library behind vTensor | VE README.md (2026-11-14/15) | infra |
| Virtual DIMM pager | VerdantUI OPFS-backed weight pager into a wasm32 arena | VUI src/engine/vramWeightPager.ts | infra |
| Voronoi / sheet objective | training through the served reader's candidates. |  | uor-r4-labs |
| W(3,3) | Symplectic generalised quadrangle over 𝔽₃ (40 points/40 lines) used as "topological component" | W(3,3)-R4 briefing | prime-analysis |
| W8A8 / W4A8 omajor | 8/4-bit weights, 8-bit activations, output-major decode GEMV | HC `docs/numerics/w8a8.md` | hologram-research |
| W_r, L_r, n(j)=5+6j | wheel, orbit length, transport orbit | same | early-routing |
| Warm object | object the scoped receiver has verified and acknowledged | SC `README.md` | spiralcore |
| WebLinux | mvm's browser-hosted Linux backend (preview) | MVM ADR-049 | infra |
| ◆ wick | (r4) Casey's Linux box, Ryzen 9 9950X (32 threads, AVX-512) + RTX 4090; /mnt/nvme2tb SSD, /mnt/plexpool ZFS. **/** (uor-r4-core-docs) the owner's RTX 4090 workstation. **/** (uor-r4-gapfill) the owner's Ryzen 9 9950X + RTX 4090 workstation, ZFS `plexpool` **/** (uor-r4-loop) the owner's RTX 4090 host (`/mnt/plexpool`) | PLAN 15 Nov / many | r4, uor-r4-core-docs, uor-r4-gapfill, uor-r4-loop |
| Witt level (W8, W16 …) | the n in Z/2ⁿZ; W8 = byte ring | uor-framework overview.md | uor-core |
| `WorkloadIncomplete` | GNAF's required answer when the argmin proof is not closed | WASM-GEMM-GNAF README | uor-core |
| Writer arrays | `coarse_centroids` and `readout_emb`. |  | r4labs-fork |
| zero-temperature bridge | lim_{β→∞} (1/β) log ρ(e^{βW}) = max cycle mean | same, §4 (R7) | uor-core |
| zero-weight engine | prime-router trigram + geometric steering mode | PR README 2026-05-23 | early-routing |
| Zeta exception | §3.8 float allowance for zeta-zero phases. |  | uor-r4-core-docs |
| Zeta-uniqueness | Hypothesis that residual peaks align specifically with ζ zeros | Synthesis §2 | prime-analysis |
| Γ (truncation) | Number of zeta zeros kept in an explicit-formula reconstruction | Synthesis §2 | prime-analysis |
| ⚑ κ (kappa) | (hologram-research) Content address, BLAKE3 (σ-axis derivation via `uor-addr`); "the only identity in the system" **/** (infra) Content identity label: `sha256:`/`blake3:` over a canonical encoding (uor-addr canonical JSON, DAG-CBOR blocks) **/** (lexlean-r4) content address (BLAKE3/SHA) of a piece or claim **/** (prism-lexlean) content address of bytes; BLAKE3 (`blake3:<hex>`) in LexLean/prism-code/Foundry, SHA-256 in uor-addr/ADR-017 **/** (uor-core) `<alg>:<lowercase hex>` hash of a format-canonical form; 71 bytes for blake3/sha256 **/** (uor-r4-archive) BLAKE3 content address of an artifact/record (`blake3:<hex>`); used for pinning | HC `README.md:23-26` / ST docs/prism-id.md; CT media/object-space-resolver.md / `holo_kappa_store.rs` / lexlean README (RP rows); prismpm ADR-018/017 / uor-addr README / hash.rs / first: R4G1 region objects #263 | hologram-research, infra, lexlean-r4, prism-lexlean, uor-core, uor-r4-archive |
| λ (transport) | weight of the (λ/2)cos2χ·δ connection term | INC-0063 | early-routing |
| Λ, regime ladder | Λ = −ln(1 − σ); thresholds k_m ≈ 0.90148 e^{2m} | `universal-closure-preprint/document.tex` | prime-analysis |
| σ (closure metric) | Z2's Fisher-information closure functional. |  | knowledge-bases |
| σ-axis | the selected hash function of a κ-label (sha256, blake3, sha3-256, keccak256, sha512) | uor-addr src/hash.rs | uor-core |
| σ_Q, σ_KL (closure) | quadratic / KL distance of a distribution from uniform, rescaled | PR `prime_router_package.py:117-128` | early-routing |
| χ (η), δ, α | Hopf latitude, relative phase (base longitude), common fiber phase | MATH_CONTRACT 2026-03-10 | early-routing |
| ψ-pipeline / ψ₉ | uor-addr's resolver chain; ψ₉ folds the canonical carrier through the σ-axis | uor-addr ARCHITECTURE.md | uor-core |

## 3. Stage 2–3 terms used across the integration files

| term | definition | source |
|---|---|---|
| E0…E17 | the 18 eras of the programme, Nov 2023 → Dec 2026 (E6–E17 are the uor-r4 phases) | stage2/timeline.md §1 |
| L-THEME-NN | canonical Stage 3 mechanism id (ROUTING, READ, GEOMETRY, MODELS, PROCESS, ECOSYSTEM) | stage3/ledger.md |
| given vs learned address | a read whose key is supplied (token id, prime, hash, position) vs one learned from loss; every given read passed its fair test, no learned read without a softmax-family gradient did | ledger-read §4 |
| fair test | learned mechanism vs matched control or ablation on data it was not tuned on | ledger-read §4 |
| C4 comparator | the 27–28 Nov matched-transformer yardstick (gap 0.25–0.35 bits, flat in budget) | ledger-process L-PROCESS-11 |
| READ-MATH / Prop 5.1 | uor-r4's 6 Dec read theory; Prop 5.1: sparsemax/entmax/top-k give zero score gradient at a sharp pick | ledger-read L-READ-21 |
| RECHECKED-OK / RECHECKED-DIFFERS | Stage 3 re-verification marks against code or run records | stage3/BRIEF.md |
