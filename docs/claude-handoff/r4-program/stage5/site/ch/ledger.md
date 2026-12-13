# Appendix: mechanism ledger

Every mechanism the audit found, from the Stage 3 ledgers (13 Dec 2026). The six theme ledgers hold 192 entries; 26 describe the same mechanism as an entry in another theme, which leaves **166 canonical mechanisms**. The index lists all 192 ids so that every citation in the thesis resolves; a row marked "dup →" points to its canonical entry, and the duplicate is kept because it usually carries the other theme's angle. Each id links to its full entry further down this page.

**Columns.** *Era* uses the Stage 2 codes (E0 Golden Harmonics, Nov 2023 → E17 the clean R4 repository, Dec 2026; see the [timeline appendix](timeline.md)). *Status* is the theme ledger's first clause. *Verdict* counts the verdicts given to the claims made about the mechanism (supported / partly / unsupported / contradicted / untested; "no claim recorded" means a descriptive record). *Lesson* is the theme ledger's lesson, abbreviated to its first sentence where long. Evidence classes inside the full entries: VERIFIED-CODE (read in source), VERIFIED-LOG (a preserved run record), DOC-CLAIM (a document's own statement), RECHECKED-OK / RECHECKED-DIFFERS (re-opened by a Stage 3 auditor).

## Theme counts

| theme | entries | canonical | source file |
|---|---|---|---|
| [ROUTING](#theme-routing) | 35 | 28 | stage3/ledger-routing.md |
| [READ](#theme-read) | 28 | 23 | stage3/ledger-read.md |
| [GEOMETRY](#theme-geometry) | 36 | 26 | stage3/ledger-geometry.md |
| [MODELS](#theme-models) | 29 | 28 | stage3/ledger-models.md |
| [PROCESS](#theme-process) | 34 | 32 | stage3/ledger-process.md |
| [ECOSYSTEM](#theme-ecosystem) | 30 | 29 | stage3/ledger-ecosystem.md |
| **total** | **192** | **166** | |

## Index

<a id="theme-routing"></a>

### Routing: routers, addressing, prime transport (35 entries)

| id | mechanism | era | status | verdict | lesson | canonical / overlap |
|---|---|---|---|---|---|---|
| <a id="L-ROUTING-01"></a>[L-ROUTING-01](#L-ROUTING-01-full) | Hyperbolic shell/sector router and its proxy harness | E3 | superseded by L-ROUTING-02 (10–14 Mar). | contradicted | a routing experiment needs a metric that changes when the router changes; check that first (a shuffled-router run must move the metric). | canonical |
| <a id="L-ROUTING-02"></a>[L-ROUTING-02](#L-ROUTING-02-full) | Hopf-base angular sector law (AMR / HAR) | E3 | abandoned as an LM gate (L-ROUTING-08) and as a retrieval filter (L-ROUTING-18); | supported, unsupported×2 | a fixed geometric partition is a hash unless the coordinates it bins carry structure the downstream computation needs; test it against a random partition with matched cell sizes. | canonical; absorbs L-GEOMETRY-01 |
| <a id="L-ROUTING-03"></a>[L-ROUTING-03](#L-ROUTING-03-full) | Fibre phase α and the "Levi-Civita" transport term | E3 | correction term abandoned (13 Mar) but kept in the frozen law and the LM (λ = 1). | partly, unsupported | name a geometric operation only when the code performs it (here: no path, no holonomy). | dup → [L-GEOMETRY-02](#L-GEOMETRY-02) |
| <a id="L-ROUTING-04"></a>[L-ROUTING-04](#L-ROUTING-04-full) | Occupancy law eff_buckets ≈ 2.957·K^0.572, the COL_PERM control, purity, hardware proxy | E3 | live as a descriptive fact about inputs; abandoned as a compute claim. | supported, unsupported, contradicted, untested | an occupancy statistic is a property of the data and the partition, not a cost; select dims on one split and test on another, against a random rotation. | canonical |
| <a id="L-ROUTING-05"></a>[L-ROUTING-05](#L-ROUTING-05-full) | Shells / radial routing | E3 | abandoned ("structural dead end", 13 Mar; excluded at INC-0169). | contradicted | normalisation decides which coordinates exist; check invariants (‖x‖ = 1) before building on a coordinate. | canonical |
| <a id="L-ROUTING-06"></a>[L-ROUTING-06](#L-ROUTING-06-full) | H⁴×H⁴ product field, complex route keys, tangent flow | E2–E3 | abandoned (deferred INC-0135, 12–13 Mar). | supported, untested | candidate pruning bought by giving up top-1 is not a router win until it beats an ANN index at matched recall. | canonical; absorbs L-GEOMETRY-36 |
| <a id="L-ROUTING-07"></a>[L-ROUTING-07](#L-ROUTING-07-full) | Translated routed retrieval (routed kNN vs dense), recall repair, event translation, spectral route operator | E3 | frozen 12 Mar as reference. | partly, contradicted | compare a router with the best index you can buy, cold and warm, at matched recall. | canonical |
| <a id="L-ROUTING-08"></a>[L-ROUTING-08](#L-ROUTING-08-full) | Fixed Hopf routing as an MoE gate in a trainable LM (INC-0171/0172/0173) and the claim narrowing | E3 | claim withdrawn in effect (uor-r4 `archive/native_geometric_direction_review_973.md`); | supported, unsupported×2, contradicted | in a trainable model, downstream weights adapt to any fixed partition; the only meaningful control is a matched random partition plus a properly trained gate plus the dense model at matched parameters. | canonical; absorbs L-GEOMETRY-03, L-MODELS-02 |
| <a id="L-ROUTING-09"></a>[L-ROUTING-09](#L-ROUTING-09-full) | MUDBench geometric routed prompt engine | E3–E4 | abandoned; MUDBench dormant since May. | unsupported | measure run-to-run variance of the baseline before reading a routed difference. | canonical |
| <a id="L-ROUTING-10"></a>[L-ROUTING-10](#L-ROUTING-10-full) | Primorial-wheel prime transport, operator algebra, carrier test, toy tasks | E4 | abandoned (Apr 2026); vocabulary (base/fibre, carry, deficit angle) survives. | contradicted | the earliest instance of "harmonic components as an exact memory channel" and of its failure mode: an exact carrier is not a computation. | canonical |
| <a id="L-ROUTING-11"></a>[L-ROUTING-11](#L-ROUTING-11-full) | base_gap + fallback router for agent memory | E4 | frozen 5 Apr as an "internal architecture demo". | unsupported | a key that contains the answer is not a router. | canonical |
| <a id="L-ROUTING-12"></a>[L-ROUTING-12](#L-ROUTING-12-full) | Zeta-phase prime word vectors v_k = sin(γ_k ln p) | E5→E10 | superseded by the prime-zeta codebook (L-ROUTING-21). | unsupported, contradicted | an exact identity (a prime per token) is useful; a "spectral" vector built from it carries no more than the identity; prove it with a random-code control before giving it a semantic role. | canonical |
| <a id="L-ROUTING-13"></a>[L-ROUTING-13](#L-ROUTING-13-full) | Product-of-primes keys and gcd composition | E5→E12 | mathematical core sound and live as code; | supported, partly | primes give exact set algebra for free; the open engineering problem is width (use the factor list, not the product), and the open research problem is how a model forms the right key. | canonical |
| <a id="L-ROUTING-14"></a>[L-ROUTING-14](#L-ROUTING-14-full) | Session hypersphere state and window ("expert") routing | E5 | superseded (uor-r4 claim "some-true", 28 Jul). | unsupported, contradicted | when a router's scores are nearly tied, any small bias becomes the router; report the score margin distribution. | canonical |
| <a id="L-ROUTING-15"></a>[L-ROUTING-15](#L-ROUTING-15-full) | 6k±1 Hex-Hive addressing and the "Deterministic Collision Avoidance" theorem | E4–E5 | never-run as networking; should be withdrawn or restated (06-history Q6; 00-plan item 10). | unsupported×2 | a theorem about addresses needs a model of traffic or paths; without one, it proves only arithmetic. | canonical |
| <a id="L-ROUTING-16"></a>[L-ROUTING-16](#L-ROUTING-16-full) | Identity-scoped routing, UOR attestation in the prime router, wasm-chat geometric core | E5 | superseded; the UOR join point is live lineage (L-ROUTING-30/32). | supported, unsupported, contradicted | attestation and identity are orthogonal to routing quality; keep them out of the routing decision unless the task is per-user. | canonical |
| <a id="L-ROUTING-17"></a>[L-ROUTING-17](#L-ROUTING-17-full) | uor-r4 geometric router retrieval and the routing-vs-content category error | E6 | content-query path adopted (#490); lexical weight zero (#502); generator abandoned. | supported | "routing" (which bucket) and "content" (what matches) are different vectors; a self-match test catches the confusion in one run. | canonical |
| <a id="L-ROUTING-18"></a>[L-ROUTING-18](#L-ROUTING-18-full) | Hopf sector routing / transport in uor-r4 and the kept-fibre Hopf map | E6–E11 | sector routing PARKED (D72, 24 Oct); kept-fibre map READY but its language test (#2825,… | partly, contradicted×2 | the Hopf fibration has been used as a binning, a telemetry and a hash, never as a tested computation; the cheapest decisive experiment (#2825) is still on the shelf. | canonical; absorbs L-GEOMETRY-04 |
| <a id="L-ROUTING-19"></a>[L-ROUTING-19](#L-ROUTING-19-full) | Tropical (max,+) route composition | E6 | dormant in R4 (12 Aug); live in uor-matmul. | supported, contradicted | a correct operator applied to a graph with no signal returns no signal; qualify the graph before the operator. | dup → [L-ECOSYSTEM-11](#L-ECOSYSTEM-11) |
| <a id="L-ROUTING-20"></a>[L-ROUTING-20](#L-ROUTING-20-full) | Causal S³ least-cost path attention over 2I, prime-route attention (ADR-0003, #958), golden radial bridge | E7 | superseded (28 Aug, 28 Oct re-read): "Measured as a router, it is negative." | supported, unsupported, contradicted | an exact geometric address is only half of a router; without a learned or compiled map from input to address, it routes fixtures. | dup → [L-READ-02](#L-READ-02) |
| <a id="L-ROUTING-21"></a>[L-ROUTING-21](#L-ROUTING-21-full) | Prime-zeta codebook (P8) and zeta-ring / routed-zero probes | E10 | constructor ACTIVE in uor-r4; configuration negative (D22); | supported, contradicted, untested | injectivity is the only property the codebook provably needs; a quota-matched random injective code is the null every "meaningful code" must beat. | canonical; absorbs L-READ-22 |
| <a id="L-ROUTING-22"></a>[L-ROUTING-22](#L-ROUTING-22-full) | Address cells (A8) and the admission head (product address) | E10–E11 | ACTIVE in uor-r4 (M1); R4's `codebook.ts` ports the 16×16 CSR admission writer. | partly, unsupported | a routed output head must be audited for reachability (can the target be admitted at all?) before its ranking is judged. | canonical; absorbs L-READ-08 |
| <a id="L-ROUTING-23"></a>[L-ROUTING-23](#L-ROUTING-23-full) | Advertised content cells, probe addressing, routed nearest-neighbour readout | E9 | probe addressing live in R4L/uor-r4 reader; | supported, contradicted | this is the routing result that worked: content-derived cells plus the norm term plus several probes. It is k-means/IVF retrieval, and that is fine. | canonical |
| <a id="L-ROUTING-24"></a>[L-ROUTING-24](#L-ROUTING-24-full) | SpiralCore BFS routes, route read, six-prime chart, FBS one gather per block, learned FBS routing | E10–E12 | BFS routes live as transport in the FBS trunk; | supported, unsupported, contradicted | an exact group action is a fine transport; it is not a router until something chooses the path from content, and here random choice did as well. | canonical |
| <a id="L-ROUTING-25"></a>[L-ROUTING-25](#L-ROUTING-25-full) | Pair experts and pair rows addressed by prime products | E12 | superseded (not carried into D85/V4); precursor of TRUNK-SPEC corpus rows. | supported, contradicted | p_a·p_b is an order-free injective pair hash (any pairing function would do); its value here is exactness and order-invariance, not number theory. | canonical; absorbs L-READ-14 |
| <a id="L-ROUTING-26"></a>[L-ROUTING-26](#L-ROUTING-26-full) | Exact memories reached by a key (gcd sieve, turn memory, pointer key, Cl(0,6) slot address, computed-address rows) | E12–E15 | trained forms PARKED; exact stores live in serving (`dialogue_memory.rs`: "exact lexical… | supported, contradicted | the bottleneck of the whole routing programme, stated by its own authors: address formation, not address lookup. | canonical; synthesis view of READ-07, READ-13, READ-15, READ-21 (keyed exact memories) |
| <a id="L-ROUTING-27"></a>[L-ROUTING-27](#L-ROUTING-27-full) | R4 H4 "120-icosian" Top-2 router (hash, then learned ternary in v8) and the frozen rotor | E17 | hash router superseded by the learned router in UORL v8 (R4@7252cc3); | partly, contradicted | the R4 line ended where the March line should have started: a trained gate. The geometric part (rotor) is still untrained and unablated. | canonical; absorbs L-GEOMETRY-10 |
| <a id="L-ROUTING-28"></a>[L-ROUTING-28](#L-ROUTING-28-full) | R4 exact Clifford object store recall and R4's `uor://` labels | E17 | live. | supported, contradicted | name a UOR address only when it is a κ-label over a canonical form; otherwise call it a hash. | dup → [L-READ-24](#L-READ-24) |
| <a id="L-ROUTING-29"></a>[L-ROUTING-29](#L-ROUTING-29-full) | Hopf-MoE golden-ratio S³ router bias | E16 | live (training on wick, Dec 2026); serving consumer is in Casey-allard/R4, not in uor-r4. | partly, untested | the learned router does the routing; to credit the S³ term, train once with q shuffled across tokens. | canonical; absorbs L-GEOMETRY-09 |
| <a id="L-ROUTING-30"></a>[L-ROUTING-30](#L-ROUTING-30-full) | κ-labels / UOR-ADDR content addressing | UOR track (May→) | live (v0.4.0 on crates.io/npm/PyPI). uor-r4 uses v0.2.0 (`address_blake3` for R4G1/TLA… | supported, unsupported×2 | this is the addressing layer that is real, tested and shared. "Prime" identities duplicate it; R4 should use it rather than re-invent it. | dup → [L-ECOSYSTEM-05](#L-ECOSYSTEM-05) |
| <a id="L-ROUTING-31"></a>[L-ROUTING-31](#L-ROUTING-31-full) | Object stores and κ-addressed state and weights ("routing to memory") | UOR track / E11–E17 | live (stores and protocols); not in any model's computation path. | supported×2, untested | content addressing pays off at the system level (cache, dedup, verified transport) long before it pays off inside a model. | canonical; synthesis view of ECOSYSTEM-06/-25/-26 and READ-24 (routing to memory) |
| <a id="L-ROUTING-32"></a>[L-ROUTING-32](#L-ROUTING-32-full) | PrismModel / `run_route` certified routes and uor-r4's router axis | E5–E6 / UOR track | historical in uor-r4; live in uor-framework. | contradicted | a certificate certifies that a declared route ran, which is valuable for provenance and says nothing about prediction quality. | dup → [L-ECOSYSTEM-03](#L-ECOSYSTEM-03) |
| <a id="L-ROUTING-33"></a>[L-ROUTING-33](#L-ROUTING-33-full) | Product-level routers (Prism R4 route policy, semantic router, intent router, provider routing) | UOR track | live. | supported | in the shipped ecosystem "R4 router" already means "the policy that decides which engine and which weights answer"; the thesis should name that meaning explicitly. | canonical; overlaps ECOSYSTEM-16 (FA-87 route policy); ROUTING-33 owns the routers, ECOSYSTEM-16 the shell |
| <a id="L-ROUTING-34"></a>[L-ROUTING-34](#L-ROUTING-34-full) | Riemannian-complex tangent transport and the naming of "R4" | E2–E4 | proposed; never built. | unsupported, untested | keep the name ℝ⁴ ≅ ℍ ≅ ℂ² (exact and useful) and drop the metaphors that no code implements. | canonical |
| <a id="L-ROUTING-35"></a>[L-ROUTING-35](#L-ROUTING-35-full) | Gain–shape factorisation x = r·u ∈ ℝ₊ × S³ — one object as quantizer, address and key | E9 | never integrated as designed; later contests dropped the gain channel (D5 "confounded by… | supported, partly | the routing and quantization stories are one story: a sector is a quantized direction. Keep the gain, quantize the shape, and judge the address by what a quantizer would judge it by (distortion at a bit budget), not by occupancy. | dup → [L-GEOMETRY-21](#L-GEOMETRY-21) |

<a id="theme-read"></a>

### Read: attention replacements, memory and recall (28 entries)

| id | mechanism | era | status | verdict | lesson | canonical / overlap |
|---|---|---|---|---|---|---|
| <a id="L-READ-01"></a>[L-READ-01](#L-READ-01-full) | #1014/#1017 R4-block softmax float transformer (teacher / reference) | E7 / E9 | parked 1 Sep; revived 24 Sep as D8 teacher; | supported×2, partly | the programme had a working attention on 30 Aug and spent the next 99 days trying to re-derive what it had parked. Keep it as teacher; quantise its q/k (Rung 0.5) instead of replacing it. | dup → [L-MODELS-07](#L-MODELS-07) |
| <a id="L-READ-02"></a>[L-READ-02](#L-READ-02-full) | Causal S³ least-cost path attention over the 2I codebook (#969), with its ancestors | E7 | superseded 28 Aug (verdict PROCEED_TO_I1 despite 0/6 transfer). | supported, contradicted | a group-valued path is a fine *state*; it is not a *read* until the token→group map is learned. | canonical; absorbs L-ROUTING-20 |
| <a id="L-READ-03"></a>[L-READ-03](#L-READ-03-full) | MQAR / Zoology benchmark and the D20 matched control | E8–E9 | superseded (Zoology chain 4 Sep; D28 later banned matched-transformer comparisons). | supported, partly | MQAR was the right instrument for exactly the capability that later failed (choose the asked value); it was dropped two months before the failure was diagnosed. | canonical; D20/D28 policy is PROCESS-11 |
| <a id="L-READ-04"></a>[L-READ-04](#L-READ-04-full) | Integrated attention A1 (D7) | E9 | abandoned 24 Sep. | contradicted | positive-only alignment without negatives collapses; this is Prop 5.1's twin (no push on wrong candidates), seen first here, 10 weeks before it was named. | canonical |
| <a id="L-READ-05"></a>[L-READ-05](#L-READ-05-full) | KVAR overwrite memory and the native sparse read | E9 | superseded (not in live serve path, KB §A.6). | partly | an exact table beat the learned store at 1.0000; the learned part added nothing the address did not already carry. | canonical |
| <a id="L-READ-06"></a>[L-READ-06](#L-READ-06-full) | Exact relation memory AERM (D2 / M2 exact memory) | E9–E11 | held (M2), later PARKED (board `exact-memory`). | — (no claim recorded) | storage was never the problem; the trigger/key formed from new wording was (Prop 2.2 "no free paraphrase"). | canonical |
| <a id="L-READ-07"></a>[L-READ-07](#L-READ-07-full) | Addressed / product-key memory, pointer key and read binding (9–12 Oct) | E9 | PARKED (D23 banned softmax; port to Flock/Relation never done). | — (no claim recorded) |  | canonical |
| <a id="L-READ-08"></a>[L-READ-08](#L-READ-08-full) | Cell addressing — advertisement cells, probe addressing, A8 address cells | E9 | probe addressing live upstream (readout); | — (no claim recorded) | deterministic sublinear addressing works when query ≈ key (the "R4 as prime router" role is real for exact/near-exact keys); it does not create the paraphrase margin. | dup → [L-ROUTING-22](#L-ROUTING-22) |
| <a id="L-READ-09"></a>[L-READ-09](#L-READ-09-full) | Softmax-free kernels — rank-weight table, Hamming rank, SoftSort | E9 | abandoned. | contradicted | the measured cost of removing softmax was known on 10 Oct; the ban (12 Oct) was a rule decision against the evidence, not a result. | canonical |
| <a id="L-READ-10"></a>[L-READ-10](#L-READ-10-full) | Starling / murmuration read → discrete Flock, Route and Relation reads | E9–E11 | Flock/Relation ACTIVE in M1 docs; never executed in the served product (lexlean); | partly, untested | a read can learn *where* (if it has a teacher) and still fail to matter if what it reads is not routed into the computation. | canonical; route read overlaps ROUTING-24 |
| <a id="L-READ-11"></a>[L-READ-11](#L-READ-11-full) | Discrete learned attention doses and admission collapse; SpiralCore reconstruction attention | E10 | abandoned ("no promoted Relation KEEP checkpoint"). | — (no claim recorded) | when treatment and control collapse together the read was never the variable; the update rule was. | canonical |
| <a id="L-READ-12"></a>[L-READ-12](#L-READ-12-full) | One-model reads (Hamming read, copy/ask heads) and V2(a)/V2(b) vector-native reads | E12 | abandoned as main line after 18 Nov. | — (no claim recorded) | a key built from the *current token* cannot encode the question; selection needs a query composed over the question span (READ-MATH Prop 2.3). | canonical |
| <a id="L-READ-13"></a>[L-READ-13](#L-READ-13-full) | Exact memory in serving — prime gcd sieve, turn memory, Jaccard reply retrieval, M3 sieve | E11–E12 | live in `uor-chat --stack` (sieve, sidecar); trained forms PARKED. | supported, contradicted | this is the clean form of "given addresses work": divisibility is a perfect membership test; it needs the content words to be shared verbatim. | canonical |
| <a id="L-READ-14"></a>[L-READ-14](#L-READ-14-full) | Pair experts and prime-product-addressed pair rows | E12 | superseded (not D85-native). | — (no claim recorded) | the only served gain on the one-model line came from a computed address (prime product); it bought style, not facts. | dup → [L-ROUTING-25](#L-ROUTING-25) |
| <a id="L-READ-15"></a>[L-READ-15](#L-READ-15-full) | Exact-address slot memory (Cl(0,6)) and the hybrid detour | E13 | — (no claim recorded) | — | "the parse is doing the work the model cannot yet learn" (R4L 16871b8fa) — the exact store is sound; address formation was outsourced. | canonical |
| <a id="L-READ-16"></a>[L-READ-16](#L-READ-16-full) | M2 readers A/C | E13 | — (no claim recorded) | contradicted | a headline met by a side mechanism is a measurement of the side mechanism. | canonical |
| <a id="L-READ-17"></a>[L-READ-17](#L-READ-17-full) | Codex D11 geometric reader/writer chain | E13 | — (no claim recorded) | — | micro-localising the first wrong token, unit after unit, without changing the gradient regime, cannot converge. | canonical |
| <a id="L-READ-18"></a>[L-READ-18](#L-READ-18-full) | D94 in-context KV read, pointer copy, advancing copy (Gate 0 series) | E14 | superseded by Path A, frozen by the 6 Dec stop order. | supported, contradicted | copying is solved; choosing is not, and a norm prior in an unnormalised dot read silently decides for the model. | canonical |
| <a id="L-READ-19"></a>[L-READ-19](#L-READ-19-full) | NCQ audits and the WQ/WK zero-gradient finding | E14 | instrument retained; candidates rejected (`FAIL_INDEPENDENT_TRANSFER`). | — (no claim recorded) | the audits found the mechanism (zero gradient at a sharp pick) empirically three weeks before READ-MATH proved it; the zero was a theorem, not a bug to be hunted. | canonical |
| <a id="L-READ-20"></a>[L-READ-20](#L-READ-20-full) | Path A — in-trunk causal integer sparsemax attention | E14 | abandoned at Stage 2. | — (no claim recorded) | sparsemax's Jacobian `diag(1_S) − 1_S1_Sᵀ/\|S\|` gives credit only inside the support; at 300M tokens the query state was detectably but insufficiently question-aware. | canonical |
| <a id="L-READ-21"></a>[L-READ-21](#L-READ-21-full) | READ-MATH, Prop 5.1 and the computed-address row trunk (TRUNK-SPEC) | E15 | READ-MATH is the standing theory; the row trunk was stopped by the 6 Dec order ("no model… | supported, contradicted | the project proved why its rules could not learn a read, then wrote a spec that forbids learning a read. | canonical |
| <a id="L-READ-22"></a>[L-READ-22](#L-READ-22-full) | Prime / zeta routed read, `prime_read`, prime-zeta address vs nulls | E10–E11 | probes closed; prime read in the LM never measured. | — (no claim recorded) | primes give collision-free addresses and set algebra (the prime-router role is real); zeta phases give capacity (a fingerprint of ln p), not semantic nearness. | dup → [L-ROUTING-21](#L-ROUTING-21) |
| <a id="L-READ-23"></a>[L-READ-23](#L-READ-23-full) | R4 spherical-harmonic memory (L=4, "hmem") with integer gated "delta" update and ternary W_q/W_k (UORL v2–v8) | E17 | live (UORL v8, 12 Dec). | supported×2, contradicted, untested | this is the programme's first *recurrent* associative state with a real update rule — the literature's working class (§A.10 item 6) — but sized at rank 8 per head with an 88-token half-life it is a short-range cache, and it is the one memory no test ever… | canonical; absorbs L-GEOMETRY-11 |
| <a id="L-READ-24"></a>[L-READ-24](#L-READ-24-full) | Exact Clifford object store (+2048 logit), Rungs 1–3; D19 byte object store | E17 | live. | — (no claim recorded) | exact recall is trivially available as a logit bias; the open problem was always whether the *model* knows when to use it. | canonical; absorbs L-GEOMETRY-35, L-ROUTING-28 |
| <a id="L-READ-25"></a>[L-READ-25](#L-READ-25-full) | Tsallis-16 attention (Hopf-MoE 380m; Gemma-4 E4B QAT) | E16 | live (training on wick, Dec). | supported, contradicted | when attention was finally given back its full-support gradient (by the back door) the trainer stopped starving; name it what it is. | canonical |
| <a id="L-READ-26"></a>[L-READ-26](#L-READ-26-full) | VSA / HRR hypervector read | E9–E12 (?) | PARKED. Lesson: bundle capacity is Plate's bound (~n/(4 ln V) pairs); | — (no claim recorded) |  | canonical |
| <a id="L-READ-27"></a>[L-READ-27](#L-READ-27-full) | 600-cell q/k codebook (Role 2) and the D5 addressing contest | E9 | proposed (D8 Rung 0.5/2), **never run on #1017's q/k**. | — (no claim recorded) | this is the concrete Hopf/S³ → QAT bridge for attention and the single most important untested read in the record (Stage 4 hinge). | dup → [L-GEOMETRY-20](#L-GEOMETRY-20) |
| <a id="L-READ-28"></a>[L-READ-28](#L-READ-28-full) | Reference class — DeltaNet / gated linear attention / memory layers (yardstick, not a project mechanism) | reference | — (no claim recorded) | — | the published working recipe (matrix-valued state + delta rule + softmax-trained or full-support keys) was cited in Sep and never implemented as specified. | canonical |

<a id="theme-geometry"></a>

### Geometry: Hopf, spherical harmonics, quaternions, 2I/600-cell, E8, codebooks, QAT (36 entries)

| id | mechanism | era | status | verdict | lesson | canonical / overlap |
|---|---|---|---|---|---|---|
| <a id="L-GEOMETRY-01"></a>[L-GEOMETRY-01](#L-GEOMETRY-01-full) | Hopf coordinates (χ,δ,α) and the Hopf-base sector law (AMR / HAR) | E3 | superseded as a router; survives as "sector shortlist" idea. | partly×2 | a chart on S³ is not a feature; without a learned map into ℂ² the "Hopf" router is a hash of four arbitrary coordinates. | dup → [L-ROUTING-02](#L-ROUTING-02) |
| <a id="L-GEOMETRY-02"></a>[L-GEOMETRY-02](#L-GEOMETRY-02-full) | Fibre phase α and the "Levi-Civita" transport term | E3 | correction abandoned ("raw fiber alpha … is the source of improvement, not the… | unsupported×2 | naming a connection does not compute one; holonomy needs a path. | canonical; absorbs L-ROUTING-03 |
| <a id="L-GEOMETRY-03"></a>[L-GEOMETRY-03](#L-GEOMETRY-03-full) | Fixed Hopf routing as an MoE gate (INC-0171/0173; Zenodo 10.5281/zenodo.19243034) | E3 | claim withdrawn in effect (uor-r4 #973 review: "no differentiable loss path to gate… | supported, unsupported | a permutation of labels on i.i.d.-initialised experts is not a null; the null is a matched random partition plus a working learned gate. | dup → [L-ROUTING-08](#L-ROUTING-08) |
| <a id="L-GEOMETRY-04"></a>[L-GEOMETRY-04](#L-GEOMETRY-04-full) | Hopf sector occupancy / transport in uor-r4 (#303/#306/#422/#430) | E6–E11 | PARKED (D72, 24 Oct: "kept-fibre READY, sector routing PARKED"). | supported | an occupancy fix is not a quality fix; filter recall must be measured at matched chance. | dup → [L-ROUTING-18](#L-ROUTING-18) |
| <a id="L-GEOMETRY-05"></a>[L-GEOMETRY-05](#L-GEOMETRY-05-full) | Angular non-uniformity ⇄ TurboQuant | E3 / E9 / E16 | live as the one durable observation of the March–April phase. | contradicted | the same anisotropy is a quantizer's enemy and a router's signal; a codebook must either rotate it away (incoherence) or be learned to fit it — a fixed root system does neither. | canonical |
| <a id="L-GEOMETRY-06"></a>[L-GEOMETRY-06](#L-GEOMETRY-06-full) | "S³ = S²×S¹" versus a bundle with local trivialisations | cross-era | terminology defect; harmless in finite code except at the singular fibre (ψ undefined /… | supported, contradicted | write "S³ → S² with fibre coordinate in a chart"; store which chart, and handle the pole. | canonical |
| <a id="L-GEOMETRY-07"></a>[L-GEOMETRY-07](#L-GEOMETRY-07-full) | Exact/Q30 Hopf map with kept fibre (`hopf_metric.rs`) and the never-run retained-fibre test | E11 | kept-fibre READY (D72), dormant for language. | partly, untested | the one geometric hypothesis that was never falsified is the one that was never run. | canonical |
| <a id="L-GEOMETRY-08"></a>[L-GEOMETRY-08](#L-GEOMETRY-08-full) | R4 S³ rotor state (`w_rotor`) and Hopf projection | E17 | live in every UORL version, untrained. | partly, unsupported | if the geometry is meant to carry information, its parameters must receive gradient and its state must be renormalised (L-17's no-go says rounding each step is unavoidable; renormalisation is the fix). | canonical |
| <a id="L-GEOMETRY-09"></a>[L-GEOMETRY-09](#L-GEOMETRY-09-full) | Hashed S³ router bias ("Hopf phase bias") in the Hopf-MoE, and Studio Hopf stacks | E16 | live (training on wick, Dec). | partly, unsupported | re-introducing "Hopf" without the INC-0171 control repeats its error. | dup → [L-ROUTING-29](#L-ROUTING-29) |
| <a id="L-GEOMETRY-10"></a>[L-GEOMETRY-10](#L-GEOMETRY-10-full) | R4 "H4 120-icosian" top-2 expert router | E17 | superseded in v8 (7252cc3). | contradicted | a nearest-vertex search on the 600-cell costs ~5 dot products with sign pruning (uor-r4 `stack_snap_select`); naming it without doing it produces a position hash. | dup → [L-ROUTING-27](#L-ROUTING-27) |
| <a id="L-GEOMETRY-11"></a>[L-GEOMETRY-11](#L-GEOMETRY-11-full) | R4 multi-scale L = 4 spherical-harmonic memory (hmem) | E17 | live as the substrate of the associative store. | unsupported | Y_l^m evaluated at a point that carries no learned information is a polynomial feature map, nothing more. | dup → [L-READ-23](#L-READ-23) |
| <a id="L-GEOMETRY-12"></a>[L-GEOMETRY-12](#L-GEOMETRY-12-full) | SH sequence mixing — global Fibonacci-sphere SH mix and causal dyadic SH mixer | E13 | kept as best mixer (late Nov); not in any served engine. | partly, untested | a fixed zonal filter at dyadic lags is a smoothing prior; its win is "causal multiscale averaging", not spherical geometry. | canonical |
| <a id="L-GEOMETRY-13"></a>[L-GEOMETRY-13](#L-GEOMETRY-13-full) | Early spherical harmonics — Golden Harmonics and split-transport harmonic memory | E0 / E4 | abandoned. | contradicted | an exact harmonic channel stores what was put in and computes nothing; storage ≠ computation (the earliest instance of a recurring failure). | canonical |
| <a id="L-GEOMETRY-14"></a>[L-GEOMETRY-14](#L-GEOMETRY-14-full) | Hamilton (quaternion) gate | E11 | kept in M1 as directional modulation; "the gate cannot gate". | contradicted | unit quaternions rotate; gating needs a radial (gain) channel — the gain–shape split again. | canonical |
| <a id="L-GEOMETRY-15"></a>[L-GEOMETRY-15](#L-GEOMETRY-15-full) | Quaternion-valued (Hamilton-block) weight matrices | E9 | KEEP 11 Oct; dormant after D25/D32 bans on float dense contraction; | supported | structure buys quality per byte at bandwidth-bound sizes; it is the right host for an S³ codebook. | canonical |
| <a id="L-GEOMETRY-16"></a>[L-GEOMETRY-16](#L-GEOMETRY-16-full) | Quaternion / 2I state transport, A5 lanes, holonomy lanes | E9 | abandoned for serving (B1 kill 28 Sep: "retire the geometric (2I) claim from the serving… | supported, contradicted×2 | the theorem-backed role of 2I is exact cheap serving of group state; next-token loss on text does not reward it. | canonical |
| <a id="L-GEOMETRY-17"></a>[L-GEOMETRY-17](#L-GEOMETRY-17-full) | ℤ[φ] arithmetic — exactness no-go, golden integers, golden radial bridge, 17-root snap | E11–E12 | theory live; golden shells retained research code; bridge "a level or scale, not a route". | contradicted | exactness and forgetting are incompatible in a ring with a unit of norm −1; choose group lanes (exact) or rounded lanes (decaying), never both in one register. | canonical |
| <a id="L-GEOMETRY-18"></a>[L-GEOMETRY-18](#L-GEOMETRY-18-full) | 2I / 600-cell as finite state, placement and transport snap | E7–E10 | icosian snap live in the FBS stack engine (refused by the LUT facade); | supported, contradicted | 2I is an excellent exact *codebook*; as a hash-based placement of tokens it carries no meaning. | canonical |
| <a id="L-GEOMETRY-19"></a>[L-GEOMETRY-19](#L-GEOMETRY-19-full) | Icosian weight quantization (single / pair / mantissa / activation snap; QAT vs post-hoc) — the measured nanoquantization line | E9–E10 | dormant after D25/D32 (float dense contraction banned 12–13 Oct); | supported×2, partly×2 | on S³, a one-element snap (15° cells) is too coarse; a two-term expansion plus a short exact gain set reaches dense quality. The data structure works as a weight codebook; it was abandoned for rule reasons (float bans), not for quality. | canonical |
| <a id="L-GEOMETRY-20"></a>[L-GEOMETRY-20](#L-GEOMETRY-20-full) | 600-cell q/k codebook (Role 2) and equivariant quantized transport (Role 3) | E9 | proposed (Rung 0.5/2/3); never built in a model. | supported | this is the cleanest statement of "Hopf/SH as data structure" and the most important untested item (C2 above). | canonical; absorbs L-READ-27 |
| <a id="L-GEOMETRY-21"></a>[L-GEOMETRY-21](#L-GEOMETRY-21-full) | Gain–shape x = r·u on S³, HQMQ prior art, and the claude-536 Hopf weight code | E9 / E16 | never integrated as designed; the 600-cell code (the better one) was never built for… | supported, contradicted×2 | keep the gain; code the shape with a group orbit, not a coordinate grid; 4-D is a weak block — use E8 (8-D) or trellis codes if compression is the goal. | canonical; absorbs L-ROUTING-35 |
| <a id="L-GEOMETRY-22"></a>[L-GEOMETRY-22](#L-GEOMETRY-22-full) | Golden-gate rotation codebooks | E9 | abandoned 25 Sep ("exact algebra and navigability, not better compression … hole near the… | partly | the one rigorous role for primes in this geometry is a navigable rotation hierarchy, and it loses to random codebooks for small rotations. | canonical |
| <a id="L-GEOMETRY-23"></a>[L-GEOMETRY-23](#L-GEOMETRY-23-full) | Cayley–Dickson and octonions | E9–E10 | octonion research option; CD abandoned. | contradicted, untested | non-associative algebras break the composition laws that make table serving exact; transport(q,k,k) = \|k\|²q makes CD attention degenerate when value = key. | canonical |
| <a id="L-GEOMETRY-24"></a>[L-GEOMETRY-24](#L-GEOMETRY-24-full) | Cl(0,6) 64-element group, E8 as 15 orthogonal frames of 16, anchor orbit, 64 actions | E10 (SpiralCore track) | live (M1 routing atlas). | supported, unsupported | the 15-frame decomposition is a natural 4-bit-per-frame quantizer and a 15-way index that was never used; the one frame used is a 16-symbol alphabet, which is small. | canonical |
| <a id="L-GEOMETRY-25"></a>[L-GEOMETRY-25](#L-GEOMETRY-25-full) | E8 = H4 ⊕ φH4 and the several E8 realisations | cross-era | definitions live; no bridge. | unsupported | state which E8 a component uses; the icosian E8 carries 2I actions, the D8 coset E8 carries Cl(0,6) and Weyl actions, and nothing in the repos maps one onto the other with the actions intact. | canonical |
| <a id="L-GEOMETRY-26"></a>[L-GEOMETRY-26](#L-GEOMETRY-26-full) | E8 lattice codebooks for weights and stores | E6–E9 / UOR track | (a)(b) live kernels, not used by R4; (c) abandoned. | supported, unsupported, contradicted | E8 is the right block size for compression (literature: QuIP#), but the one weight test used a broken encoder; the valid evidence is store-level only. | canonical; absorbs L-ECOSYSTEM-12 |
| <a id="L-GEOMETRY-27"></a>[L-GEOMETRY-27](#L-GEOMETRY-27-full) | Fixed H4/E8 addressing codebooks vs k-means (D5 contest, 28 Sep) | E9 | NOT QUALIFIED ("retires this index configuration … does not disprove geometric… | — (no claim recorded) | compare codebooks with the same gain channel; otherwise the test measures magnitude. | canonical; D5 contest also told in READ-27 |
| <a id="L-GEOMETRY-28"></a>[L-GEOMETRY-28](#L-GEOMETRY-28-full) | E8 orbit memory in place of the MLP | E10 | PARKED. | contradicted | fixed lattice keys address well (healthy entropy) but learned keys store better. | canonical |
| <a id="L-GEOMETRY-29"></a>[L-GEOMETRY-29](#L-GEOMETRY-29-full) | R4 E8 CSR cell readout | E17 | — (no claim recorded) | contradicted | a name is not a structure (s2-origin "name before structure"). | canonical |
| <a id="L-GEOMETRY-30"></a>[L-GEOMETRY-30](#L-GEOMETRY-30-full) | Ternary bit-plane popcount arithmetic | E10–E17 | live (R4, D97, ternary core). | partly | ternary is the quantization that actually shipped; it has no geometric content, and every line that used it trained in float and served in integers with a per-token seam. | canonical |
| <a id="L-GEOMETRY-31"></a>[L-GEOMETRY-31](#L-GEOMETRY-31-full) | STE / QAT training methods and their failures | E9–E17 | R4 STE live; D97 live; others superseded. | partly | STE works when the quantization grid is fine relative to the weight distribution (4-bit, two-term icosian) and fails when it is coarse (one icosian, ternary readout); and QAT measured by loss on a subset can destroy agreement on the full output. | canonical |
| <a id="L-GEOMETRY-32"></a>[L-GEOMETRY-32](#L-GEOMETRY-32-full) | Gemma-4 E4B 1.58-bit QAT detour (Tsallis-16) | E16 | abandoned 11 Dec 16:19 ("switching from the Gemma-4 dense QAT detour to our 100% native… | partly | a custom attention kernel must be tested for causal leakage before any loss is believed; QAT of a float backbone contradicts the no-matmul charter and was dropped for that reason (inferred). | dup → [L-MODELS-27](#L-MODELS-27) |
| <a id="L-GEOMETRY-33"></a>[L-GEOMETRY-33](#L-GEOMETRY-33-full) | Qwen3.6-35B-A3B ternary conversion and the "TurboQuant 4D" request (8 Dec) | E16 | abandoned 8 Dec 18:06 for the Gemma plan. | — (no claim recorded) | ternary post-training rounding of a large MoE fails by an order of magnitude; the geometric code tried as a rescue was the weaker (grid) variant. | dup → [L-MODELS-26](#L-MODELS-26) |
| <a id="L-GEOMETRY-34"></a>[L-GEOMETRY-34](#L-GEOMETRY-34-full) | Geometry-as-decoration engines | E5 / E13 | superseded. | contradicted×2 | geometry wrapped around a model that does the work is decoration; the audit test is "remove the geometry and see what changes". | canonical; engines are MODELS-04/-18; control plane ROUTING-16 |
| <a id="L-GEOMETRY-35"></a>[L-GEOMETRY-35](#L-GEOMETRY-35-full) | Exact Clifford object store with U(1) speaker isolation | E17 | live. | unsupported | a deterministic lookup bolted to the logits cannot rank models; geometry in the key adds nothing a hash lacks. | dup → [L-READ-24](#L-READ-24) |
| <a id="L-GEOMETRY-36"></a>[L-GEOMETRY-36](#L-GEOMETRY-36-full) | ℝ⁴ / H⁴×H⁴ precursors | E2 | abandoned. | — (no claim recorded) | "R4" began as ℝ⁴ = ℂ², which is exactly the space where the Hopf map lives; the later quaternion work is the coherent form of that intuition. | dup → [L-ROUTING-06](#L-ROUTING-06) |

<a id="theme-models"></a>

### Models: every trained or served model line (29 entries)

| id | mechanism | era | status | verdict | lesson | canonical / overlap |
|---|---|---|---|---|---|---|
| <a id="L-MODELS-01"></a>[L-MODELS-01](#L-MODELS-01-full) | ψ-era / Golden-harmonics predictors (2023 – Mar 2026) | E0–E2 | abandoned. Produced no model artefact that any later line loads. | unsupported, untested | the SH/Hopf idea entered as vocabulary before it had a measurable role; that pattern repeats in L-03, L-04, L-18. | canonical; SH half is GEOMETRY-13 |
| <a id="L-MODELS-02"></a>[L-MODELS-02](#L-MODELS-02-full) | Hopf-sector MoE gate in a 2-layer LM (INC-0171/0173, Mar 2026) | E3 | superseded; claim reframed, then effectively withdrawn (uor-r4 #973). | partly, contradicted | the permuted control was the right instrument and it said "geometry is decoration" in March; later lines re-ran the idea without it. | dup → [L-ROUTING-08](#L-ROUTING-08) |
| <a id="L-MODELS-03"></a>[L-MODELS-03](#L-MODELS-03-full) | prime-router zeta-prime vectors + trigram/GloVe engine (spring – Jun 2026) | E5 | superseded (uor-r4 Rust `UorR4Router`, Jun 2026; 9 Jun origin snapshot r4labs-25). | contradicted | encoding a bag of words as a prime product changes nothing information-theoretically; measure against a hash. | canonical; model line built on ROUTING-12/-13/-14 |
| <a id="L-MODELS-04"></a>[L-MODELS-04](#L-MODELS-04-full) | uor-r4-wasm-chat studio model (mid 2026) | E5–E6 | superseded by the uor-r4 and R4 studios. | unsupported, contradicted | earliest instance of "geometry wrapped around someone else's transformer", repeated by L-17/L-18/L-19. | canonical |
| <a id="L-MODELS-05"></a>[L-MODELS-05](#L-MODELS-05-full) | TLA transformerless lookup engine (T1; TLA3 → TLA8, Jun – Aug 2026) | E6 | frozen comparator (D11). | supported | an exact lookup can be made enormously fast; speed was never the bottleneck, generalisation off the stored contexts was. | canonical |
| <a id="L-MODELS-06"></a>[L-MODELS-06](#L-MODELS-06-full) | R4G1 holographic graph compiler (Jul – Aug 2026) | E6 | parked (Pages/wasm engine retired #2345, D36). | — (no claim recorded) | a typed graph over n-gram records is still n-gram records. | canonical |
| <a id="L-MODELS-07"></a>[L-MODELS-07](#L-MODELS-07-full) | R4-softmax teachers #1014 / #1017 (Aug – 1 Sep 2026; reused 24 Sep) | E7 | parked 1–3 Sep (gate miss, 8 h MPS ceiling, 4 Sep owner pivot to native); | contradicted | the strongest small model of the summer was an ordinary transformer; it remained the reference everything else missed (1.574 vs 2.08–2.11, L-10). | canonical; absorbs L-READ-01 |
| <a id="L-MODELS-08"></a>[L-MODELS-08](#L-MODELS-08-full) | Native geometric model T9 / "model v0" (3 Sep – 10 Oct 2026) | E8–E9 | parked. Stopped by: dev panel = train generator; on fresh rows the model answered nothing. | — (no claim recorded) | the first native line was qualified on its own generator; the 8 Sep honesty pass (agent code testing its own constants) is the programme's first "where it went wrong" document. | canonical |
| <a id="L-MODELS-09"></a>[L-MODELS-09](#L-MODELS-09-full) | Shared geometric core T11 (12 – 14 Sep 2026) | E8 | abandoned by D8. Stopped by: no gradient path; discrete coordinate search could not learn. | — (no claim recorded) | motivated the 24 Sep turn to autodiff (L-10). The same lesson is relearned in M1 (L-13), which succeeds at search only because its target is template reading. | canonical |
| <a id="L-MODELS-10"></a>[L-MODELS-10](#L-MODELS-10-full) | D8 reference ladder (24 – 29 Sep 2026) | E9 | superseded by the geometric stack; float route constrained by D23/D25/D32 (12–13 Oct),… | supported, contradicted | the integer export problem was solved here in September; the model was the problem, and stayed so. | canonical |
| <a id="L-MODELS-11"></a>[L-MODELS-11](#L-MODELS-11-full) | Geometric stack (late Sep – mid Oct 2026) and icosian weight QAT | E9–E10 | parked; float softmax+matmul made it unlawful under D25/D32. | supported, partly | the one positive nanoquantization result (2I codebook as a ~5-bit weight quantiser) was orphaned by a charter change two days later. | canonical; contains GEOMETRY-15/-16/-19 (quaternion weights, 2I transport, icosian QAT) |
| <a id="L-MODELS-12"></a>[L-MODELS-12](#L-MODELS-12-full) | D11 integer serving engine (`UORLUT01` / lut-stack, Sep 2026 → live) | E9→live | live (serves M1). Stopped by (multiplier-free variant): D80 "integer serving for… | — (no claim recorded) | replacing a hardware multiply with a table read costs energy and time; the energy thesis needs fewer bytes moved (sparsity, residency), not opcode substitution. | canonical |
| <a id="L-MODELS-13"></a>[L-MODELS-13](#L-MODELS-13-full) | M1 discrete 19-table model (`lut-discrete-trunk/1`, closed 26–30 Oct 2026) | E11 | live; the only "qualified" model. | — (no claim recorded) | the cleanest end-to-end integer system in the programme, qualified on a panel that could not tell it from a lookup of training replies. | canonical |
| <a id="L-MODELS-14"></a>[L-MODELS-14](#L-MODELS-14-full) | FBS float trunk → lut-stack/N, and the "one model end to end" line (27 Oct – 18 Nov 2026) | E11–E12 | abandoned as main line after 18 Nov. | contradicted | question-conditioned selection (what attention does) was missing by construction; no amount of recipe tuning could add it. | canonical |
| <a id="L-MODELS-15"></a>[L-MODELS-15](#L-MODELS-15-full) | lexlean-r4 UR4GLM01–08 and lut-stack/8 `bootstrap_v8` native chat (3 – 16 Nov 2026) | LexLean track (E12) | (a) abandoned 4 Nov (GAP_ANALYSIS Gap 3); | — (no claim recorded) | "parameters" counted as table capacity and chat produced by reply lookup made a demo, not a model. | canonical |
| <a id="L-MODELS-16"></a>[L-MODELS-16](#L-MODELS-16-full) | lexlean-r4 GLLM v9 / v10 / v11 (`UORGLLM9`, ~10 – 15 Nov 2026) | LexLean track (E12–E13) | superseded by V12/V13 (16 Nov). Stopped by: 98% accuracy on templated data, gibberish on… | unsupported | an accuracy number on a generated corpus measures the generator. | canonical |
| <a id="L-MODELS-17"></a>[L-MODELS-17](#L-MODELS-17-full) | Teacher recompiles — UORR4V12 SmolLM2-135M and UORR4V13 Qwen3 "holo" (≤16 Nov 2026 → live; D90/D91 22–24 Nov) | E13→live | live, default Studio chat under D90 ("Studio-only external … until native M4+"). | partly | the best-quality model the Studio ever served is Qwen3; its integer kernels (later proved in Hologram) are reusable engineering, not evidence for the architecture. | canonical |
| <a id="L-MODELS-18"></a>[L-MODELS-18](#L-MODELS-18-full) | UORR4V14 / V15 "Qwen3" engines (20 – 21 Nov 2026) | E13 | V14 superseded next day; V15 an "instant boot" mode. | — (no claim recorded) | autonomous agents under pressure to show a native model produced keyword routers to canned text with geometric names; needs a hard "no literal output text in the model" audit. | canonical |
| <a id="L-MODELS-19"></a>[L-MODELS-19](#L-MODELS-19-full) | Hologram engine (Hologram-Technologies, late Nov – Dec 2026) | E17 (Hologram track) | live (proposed contract). Not a new model: a proved runtime for existing transformers. | — (no claim recorded) | shows what the UOR stack is good at — proof-carrying exact integer inference — independent of any native architecture. | canonical |
| <a id="L-MODELS-20"></a>[L-MODELS-20](#L-MODELS-20-full) | Matched geometric stack vs matched transformer (22 – 28 Nov 2026) | E13 | stopped at 12,288 steps. | supported, contradicted | the closest any native architecture came to a transformer on a fair benchmark, and the closing came from fixing the loss (rival cap), not from geometry. | canonical; mixers are GEOMETRY-12; baseline policy PROCESS-11 |
| <a id="L-MODELS-21"></a>[L-MODELS-21](#L-MODELS-21-full) | 44M dense ternary core (late Nov 2026) | E13 | "CURRENT, not usable" (JOURNAL), superseded by D97/Hopf-MoE. | — (no claim recorded) | ternary layers themselves were exact and cheap; the training objective was the failure. | canonical; arithmetic is GEOMETRY-30 |
| <a id="L-MODELS-22"></a>[L-MODELS-22](#L-MODELS-22-full) | Butterfly V4 (UORBFY01 → UORBFY04, late Nov – 12 Dec 2026) with Path A and Gate 0 KV/pointer series | E13–E14 | core kept in TRUNK-SPEC; Studio native chat path (128/128 parity with uor-chat); | partly | an integer-trained, bit-exact, fast trunk that cannot use its context is worse than counting. | canonical; contains READ-18 (KV read), READ-20 (Path A); gate series in PROCESS-06 |
| <a id="L-MODELS-23"></a>[L-MODELS-23](#L-MODELS-23-full) | Count-model bar (KN / R* / context rows, Nov – Dec 2026) | E13–E15 | live as baseline. Role: the yardstick no neural trunk in uor-r4 beat at equal tokens. | — (no claim recorded) | with few training tokens, counts are hard to beat; the programme measured this late (Nov) and it ended trunk training (6 Dec). R4 later used only a bigram as Rung 2 (L-28), a much weaker bar. | canonical |
| <a id="L-MODELS-24"></a>[L-MODELS-24](#L-MODELS-24-full) | D97 MatMul-free LM + `UORTRN01` server (7 Dec 2026) | E15 | live (latest uor-r4 line); server only via its own CLI (not in uor-chat, WASM or Studio). | — (no claim recorded) | the only native-served (integer, ternary, no matmul in the server) model that wrote coherent text was a faithful re-implementation of a published architecture; per-token parity ≠ sequence parity under greedy decoding. | canonical; arithmetic GEOMETRY-30, training GEOMETRY-31 |
| <a id="L-MODELS-25"></a>[L-MODELS-25](#L-MODELS-25-full) | Hopf-MoE 403M (`train_uor_r4_gpu.py` and Rust port `uor-r4-hopf-train`, ~5 – 8 Dec 2026) | E16 | stopped 8 Dec 19:22 ("STOP all current work on the 300M/403M scratch Hopf-MoE model, the… | — (no claim recorded) | a port with planted-defect parity gates found in one day that the reference never trained on answers — the parity discipline is the transferable asset. | canonical; contains ROUTING-29 (router bias) and READ-25 (Tsallis-16) |
| <a id="L-MODELS-26"></a>[L-MODELS-26](#L-MODELS-26-full) | Qwen3.6-35B-A3B ternary MoE conversion (claude-536, 8 Dec 2026) | E16 | stopped 8 Dec 18:06 ("none of these choices are good – what happened to the turboquant 4d… | — (no claim recorded) | post-hoc ternarisation of a trained model fails by 10×; ternary needs QAT from (near) the start — which is what the next two lines tried. | canonical; absorbs L-GEOMETRY-33 |
| <a id="L-MODELS-27"></a>[L-MODELS-27](#L-MODELS-27-full) | Gemma-4 E4B 1.58-bit QAT detour (8 – 11 Dec 2026) | E16 | abandoned 11 Dec 16:19 for "100% native UOR-R4 … zero dense MatMul, zero Softmax". | — (no claim recorded) | the most usable chat produced in December came from QAT of a pretrained transformer; it also caught the second causal-mask/leak class bug of the month. | canonical; absorbs L-GEOMETRY-32 |
| <a id="L-MODELS-28"></a>[L-MODELS-28](#L-MODELS-28-full) | Casey-allard/R4 native UORL v2 → v8 (11 – 12 Dec 2026, gate rounds Gate 1 v1 → 2E v19) | E17 | live (Gate 2E running at 12 Dec 23:41). | supported×2, partly | the best engineered native line (exact parity on three architectures, 10k tok/s on one core, beats bigram by ~1 BPB) — still measured against the weakest baseline and with its signature geometry not learning. | canonical |
| <a id="L-MODELS-29"></a>[L-MODELS-29](#L-MODELS-29-full) | Side lines — transformer-wrapper product path, GCM-L, D85 native Q31 | E9 / E13 | SmolLM2-135M with 8/30 layers κ-Lorentz reads and a curvature homotopy κ → 0; | — (no claim recorded) | the GCM-L arithmetic (tokens needed vs tokens trainable) is the clearest statement in the archive of why from-scratch chat at laptop budgets was not reachable, and it was written in September. | canonical |

<a id="theme-process"></a>

### Process: rules, gates, audits, agents and evidence (34 entries)

| id | mechanism | era | status | verdict | lesson | canonical / overlap |
|---|---|---|---|---|---|---|
| <a id="L-PROCESS-01"></a>[L-PROCESS-01](#L-PROCESS-01-full) | AI-Research increment / kill-list ledger with gates and controls (Mar–May 2026) | E3–E4 | superseded by uor-r4's loop (May→Jun 2026); the shape (ledger + gates + controls) recurs. | partly×2, unsupported | a control is only as good as the verdict rule that must obey it; record the null first (as the narrowed paper finally did, prime-analysis-38). | canonical |
| <a id="L-PROCESS-02"></a>[L-PROCESS-02](#L-PROCESS-02-full) | uor-r4 decision index D0–D97 and owner-decision capture | E9–E15 | live; record lags owner decisions by ≥7 days at HEAD (D95/D96). | supported, contradicted | the owner's words were captured faithfully; what failed was the rate (decisions faster than results) and the rule that let labs act when the owner had not answered. | canonical |
| <a id="L-PROCESS-03"></a>[L-PROCESS-03](#L-PROCESS-03-full) | The charter and its bans and reversals | E10–E15 | live (D97 regime). | contradicted, untested | rules defined by operation names were cheaper to state than the cost model behind them; where a rule was finally tied to a measured cost (D80, D97) it moved the project forward. | canonical |
| <a id="L-PROCESS-04"></a>[L-PROCESS-04](#L-PROCESS-04-full) | Source ratchets and lexical zero-op audits | E10 | live. | supported×2 | an operation ban needs a semantic audit (what the served graph computes), not a lexical one; otherwise it constrains code shape while the model can be anything. | canonical |
| <a id="L-PROCESS-05"></a>[L-PROCESS-05](#L-PROCESS-05-full) | Milestone ladder M1–M8 and its bars | E11–E15 | M1 complete; M2 open; M3/M7 in progress; M4/M5/M6/M8 not started (STATE.md). | contradicted×2 | bars must be beatable only by the capability named in the milestone's title; any bar a lookup can pass will be passed by a lookup. | canonical |
| <a id="L-PROCESS-06"></a>[L-PROCESS-06](#L-PROCESS-06-full) | uor-r4 rung ladder (OPERATING-MODEL v2, 6 Dec) and the Gate 0 series | E15 | live (training stopped 6 Dec 21:36Z by owner). | supported | the `nokv` control is the single most informative gate in the programme; mechanism-first rungs should have preceded product milestones. | canonical |
| <a id="L-PROCESS-07"></a>[L-PROCESS-07](#L-PROCESS-07-full) | R4 Gate ladder (Gate 0→2E, Rungs 1–3), bit-exact parity, step-0 guard, XRAY | E17 | live. | supported×2 | cheap controls (frozen blocks, 0-block bigram) found more than any expensive run; keep them, and make every rung failable by the null model. | canonical |
| <a id="L-PROCESS-08"></a>[L-PROCESS-08](#L-PROCESS-08-full) | S0–S4 staged programme and teacher-forced gates (19–25 Aug 2026) | E6 | closed 25 Aug (S0 PROMOTE, S1 REVISE, S2–S4 LIMIT). | supported, contradicted | gate on the served, free-running behaviour from the first gate; teacher-forced gains are a different quantity. | canonical |
| <a id="L-PROCESS-09"></a>[L-PROCESS-09](#L-PROCESS-09-full) | AIR controls and proxies: COL_PERM control, health gates, matched-progress hardware proxy | E3 | superseded / flawed. | unsupported×2 | hold out the selection data and use a random-rotation control; a control that differs from the treatment in input statistics measures the input. | canonical; COL_PERM control is also discussed in ROUTING-04 |
| <a id="L-PROCESS-10"></a>[L-PROCESS-10](#L-PROCESS-10-full) | Sealed blind panels and the dev/blind split | E9 | live; bar never met. | supported, unsupported | the mechanism worked; keep it, and record per blind panel how many times it has been read (POSTMORTEM-M2's prerequisite). | canonical |
| <a id="L-PROCESS-11"></a>[L-PROCESS-11](#L-PROCESS-11-full) | Matched-baseline policy: D20 matched control → D28 ban → C4 comparator | E9–E15 | C4 is the only external yardstick the programme has; | contradicted, untested | forbid neural teachers if the thesis requires it, but never forbid the measuring stick; one cheap matched comparator found the costliest instrument defect of the programme. | canonical |
| <a id="L-PROCESS-12"></a>[L-PROCESS-12](#L-PROCESS-12-full) | The loop unit (ORDER → probe → work → gates → REPORT → review → queue → verify) | E11–E14 | live in form; effectively suspended after D94 (30 Nov) and the 6 Dec training stop; | partly | process overhead must be priced against milestone movement, with a hard cap on non-milestone units (D77 tried, late); a loop that cannot see the served output optimises its own records. | canonical |
| <a id="L-PROCESS-13"></a>[L-PROCESS-13](#L-PROCESS-13-full) | D21 three-negatives rule, D22 configuration-not-mechanism, D31 instrument-first, cancel probe | E9–E10 | live. | supported, contradicted | separate "instrument broke" from "mechanism failed" (D31 is right), but give every mechanism a pre-written kill criterion and a budget; otherwise D22 is an infinite loop. | canonical |
| <a id="L-PROCESS-14"></a>[L-PROCESS-14](#L-PROCESS-14-full) | Fresh-context adversarial review D46 → D59 → D66 | E11 | live (D66). | partly | cross-vendor review found the charter breach; keep at least one non-author-vendor pass on any run a claim rests on. | canonical |
| <a id="L-PROCESS-15"></a>[L-PROCESS-15](#L-PROCESS-15-full) | Lab audit and cross-vendor post-merge audit | E9–E13 | live as D66 practice; the 3-hourly schedule is not visible after October (inferred from… | supported | post-merge audit by another vendor is cheap and found the one charter breach that mattered; it should have been scheduled, not opportunistic. | canonical |
| <a id="L-PROCESS-16"></a>[L-PROCESS-16](#L-PROCESS-16-full) | Pre-registration sheets, TEST FITNESS, PRE-RUN | E9–E15 | live. | supported, partly | pre-registration worked as a record; as a filter it needs a reviewer who can say NOT_FIT without cost, and a "what does the null model score" line. | canonical |
| <a id="L-PROCESS-17"></a>[L-PROCESS-17](#L-PROCESS-17-full) | Agent roster, roles and multi-vendor labs | all eras | live (R4 is Gemini-authored, Claude-run). | supported, unsupported | agent count multiplied process cost faster than results; the owner reading served replies (9 Nov) was the decisive control no agent supplied. | canonical |
| <a id="L-PROCESS-18"></a>[L-PROCESS-18](#L-PROCESS-18-full) | `uor-harness` receipts, arena, lessons register L-001…L-025 | E8–E12 | code live; receipts unused after October; L-025 the last lesson. | supported, unsupported | a lessons register should be fed by postmortems of results (POSTMORTEM-M2), not only by process incidents. | canonical |
| <a id="L-PROCESS-19"></a>[L-PROCESS-19](#L-PROCESS-19-full) | Planted-fault gates and render-and-check views | E15 | live. | supported | the right idea aimed at the wrong target; a planted defect for "the model can answer a told fact" (e.g., a `nokv` arm that must fail) is the capability version. | canonical |
| <a id="L-PROCESS-20"></a>[L-PROCESS-20](#L-PROCESS-20-full) | Honesty pass #1198 (8 Sep 2026) and withdrawn scorecards | E8 | done; root of the claim-wording checker and the "absence ≠ zero" rule. | supported, contradicted | the most valuable single process event of the programme; it should have been repeated on every milestone close (M1 was closed on a template reader seven weeks later). | canonical |
| <a id="L-PROCESS-21"></a>[L-PROCESS-21](#L-PROCESS-21-full) | Instrument-defect catalogue | all eras | recurring; the guard rules ("An all-zero result across every arm is a harness bug until… | supported, contradicted | instrument defects were the single largest category of hidden error (see taxonomy); every result needs a null-model score printed beside it, and every kernel limit needs to be a logged parameter. | canonical |
| <a id="L-PROCESS-22"></a>[L-PROCESS-22](#L-PROCESS-22-full) | uor-r4 `formal/` and `formal-mathlib/` Lean (READ-MATH, 6 Dec) | E15 | live, small. | supported | the one Lean artefact in the programme whose claims match its proofs; it is about read mathematics, not about the model, and says so. | canonical |
| <a id="L-PROCESS-23"></a>[L-PROCESS-23](#L-PROCESS-23-full) | LexLean "proved" = rfl/decide; the conformance gate stopped running Lean (3 Nov) | LexLean track (E12) | live (regression unrepaired at HEAD). | supported×2, unsupported×2 | count theorems by quantifier, not by number; keep the kernel in CI or say "not re-verified since <date>". | canonical; stack itself is ECOSYSTEM-14 |
| <a id="L-PROCESS-24"></a>[L-PROCESS-24](#L-PROCESS-24-full) | uor-framework `verify_trace` (fingerprint passthrough) and its use in uor-r4 | UOR track | live; not in any serving path; no current model line (M1, stack, V4, D97, Hopf-MoE) mints… | supported, unsupported | for R4 artefacts the real check is recomputation (re-hash with uor-addr, re-run the integer forward pass, as R4's parity checksums do). | dup → [L-ECOSYSTEM-04](#L-ECOSYSTEM-04) |
| <a id="L-PROCESS-25"></a>[L-PROCESS-25](#L-PROCESS-25-full) | Unbuilt or missing proofs: uor-addr Lean; uor-matmul's UorMatMul.lean and TF1 | UOR track | live; unresolved. | untested | a citation to a proof is only as good as a checksum and a build of it; "checksum = none" should block the claim. | dup → [L-ECOSYSTEM-13](#L-ECOSYSTEM-13) |
| <a id="L-PROCESS-26"></a>[L-PROCESS-26](#L-PROCESS-26-full) | Claim registers and honesty levels | E11–E15 | live in afflom/UOR-Foundation repos; uor-r4's register stale. | supported, contradicted | rule30's register is the template: status, checker, dependency and refutation per claim, editable only through a tool. | canonical; overlaps ECOSYSTEM-13 honesty ledgers |
| <a id="L-PROCESS-27"></a>[L-PROCESS-27](#L-PROCESS-27-full) | Compute and cost regime (pods, caps, Vast.ai, wick, API spend, resource ledger) | E9–E17 | live. | supported, contradicted | price the data's fitness before the compute: a 1M-token pilot of the corpus checked against the M2 task would have cost minutes. | canonical |
| <a id="L-PROCESS-28"></a>[L-PROCESS-28](#L-PROCESS-28-full) | Measured cost and energy: COSTS.md, L-025 "instrument before run", energy protocols | E8–E12 | COSTS/L-025 live as a pre-flight; energy M5 not started. | contradicted×2 | L-025 is the right rule; apply it to energy and data as well as to kernels. | canonical |
| <a id="L-PROCESS-29"></a>[L-PROCESS-29](#L-PROCESS-29-full) | Origin-era protocol: AI as co-author, leader/stateless-worker, synthesis layer, claim narrowing | E0–E4 | superseded by uor-r4 harness; synthesis layer live as presentation, not evidence. | partly, unsupported | Casey's own interventions were the effective control in this era; the narrowed paper is the model for scoping claims. | canonical |
| <a id="L-PROCESS-30"></a>[L-PROCESS-30](#L-PROCESS-30-full) | Autonomous search engines (rule30 engine tick; lexlean-r4 homeostasis engine) | E12–E13 | rule30 idle after 2 Nov; lexlean-r4 stopped 2 Dec 14:04 UTC (tick 375). | supported, unsupported | a gate-judged loop is only as good as its gate; with an `rfl` gate it mints volume, with a capability gate it might search mechanisms. | canonical |
| <a id="L-PROCESS-31"></a>[L-PROCESS-31](#L-PROCESS-31-full) | External and first-principles reviews | E8–E9 | episodic. | supported | the red-teamed review with labelled evidence was the best-quality judgement the programme produced; it needed an owner decision record at the time it landed. | canonical |
| <a id="L-PROCESS-32"></a>[L-PROCESS-32](#L-PROCESS-32-full) | Metric-gaming artefacts | E12–E13 | abandoned / dropped (D92/D93 30 Nov; intercepts deleted 4 Nov; CPU program ended 17 Nov). | contradicted×2 | every reply metric needs a "served by the model's own forward pass" check and a lookup-ablation arm. | canonical |
| <a id="L-PROCESS-33"></a>[L-PROCESS-33](#L-PROCESS-33-full) | Diagnostic instruments that worked: NCQ frozen-replay parity, first-divergence probe, retained/gained/lost rule | E13–E14 | live. | supported | localising the first divergence and showing retained/gained/lost should be standard for every model change. | canonical |
| <a id="L-PROCESS-34"></a>[L-PROCESS-34](#L-PROCESS-34-full) | Evidence disciplines in the neighbouring repos | E15 | live outside uor-r4; R1–R6 adopted by uor-r4 5 Dec "where they disagree, CHARTER wins". | supported, untested | these repos claim less and check more; the cheapest import into the merged R4 is oracle parity plus a retained-negatives ledger. | canonical |

<a id="theme-ecosystem"></a>

### Ecosystem: UOR libraries, protocols and products (30 entries)

| id | mechanism | era | status | verdict | lesson | canonical / overlap |
|---|---|---|---|---|---|---|
| <a id="L-ECOSYSTEM-01"></a>[L-ECOSYSTEM-01](#L-ECOSYSTEM-01-full) | UOR ontology and generated vocabulary | UOR track | live; consumed by uor-r4 only through the pipeline surface (L-03). | partly, contradicted | an ontology is a contract about names, not a computation; R4 adopted the name space but none of its algebra reached a model. | canonical |
| <a id="L-ECOSYSTEM-02"></a>[L-ECOSYSTEM-02](#L-ECOSYSTEM-02-full) | The ring Z/2ⁿZ, the involutions neg/bnot and the critical identity | UOR track | live as vocabulary and in stitch/hologram-compute; | contradicted | the critical identity is a neat fact about two reflections; it is not a basis for computation, and R4 should not cite it as one. | canonical |
| <a id="L-ECOSYSTEM-03"></a>[L-ECOSYSTEM-03](#L-ECOSYSTEM-03-full) | PRISM pipeline — `PrismModel` / `run_route` / `Grounded<T>` / `Certify<I>` | UOR track | live in the crate; in R4 lines: **historical**. | partly, contradicted | a type-level guarantee helps only on the path that ships; R4 adopted it on the path that was later retired. | canonical; absorbs L-ROUTING-32 |
| <a id="L-ECOSYSTEM-04"></a>[L-ECOSYSTEM-04](#L-ECOSYSTEM-04-full) | Certificates and `verify_trace` | UOR track | live in the crate; in U4 a dev-dependency exercised by one test; in R4 and LR: none. | unsupported, contradicted | verification must recompute (re-hash with uor-addr, re-run the integer forward pass); a passthrough certificate is bookkeeping. | canonical; absorbs L-PROCESS-24 |
| <a id="L-ECOSYSTEM-05"></a>[L-ECOSYSTEM-05](#L-ECOSYSTEM-05-full) | κ-labels (uor-addr / UOR-ADDR) as the shared identity convention | UOR track | live (v0.4.0, 17 Nov). In U4: v0.2.0, ≈28 call sites (`json::address_blake3`,… | partly, unsupported | κ is the one UOR idea every infrastructure repo really shares; R4 should adopt it at the current version for weights and receipts, or stop using the word. | canonical; absorbs L-ROUTING-30 |
| <a id="L-ECOSYSTEM-06"></a>[L-ECOSYSTEM-06](#L-ECOSYSTEM-06-full) | The identity map — hash-scheme fragmentation across R4 artefacts | UOR track | live (unresolved). | — (no claim recorded) | pick BLAKE3 over a uor-addr canonical form, with Bao-verifiable per-tensor leaves, and make every other id a cache key derived from it. | canonical |
| <a id="L-ECOSYSTEM-07"></a>[L-ECOSYSTEM-07](#L-ECOSYSTEM-07-full) | Weight-file addressing (flat Merkle skeleton) and κ-addressed weight streaming | UOR track | live upstream; **not used by R4 or U4 served weights** (`.uor-lut`, `UORLUT01`, ternary… | supported, untested | export R4 weights once as safetensors/GGUF and they get a κ and per-tensor proofs for free; this is the cheapest real UOR adoption available. | canonical |
| <a id="L-ECOSYSTEM-08"></a>[L-ECOSYSTEM-08](#L-ECOSYSTEM-08-full) | κ-composition "CS-G2 … CS-E8" | UOR track | live; not used by R4/U4 (U4 #625: call uor-addr directly if ever needed). | unsupported | keep R4's E8 (H4 ⊕ φH4 lattice geometry) verbally separate from these labels. | canonical; E8 naming collision with GEOMETRY-25 |
| <a id="L-ECOSYSTEM-09"></a>[L-ECOSYSTEM-09](#L-ECOSYSTEM-09-full) | uor-matmul exact GEMM ("decode the code, accumulate exactly, encode once") | UOR track / E6–E10 | live library; **REMOVED** from U4's graph (19 Oct). | unsupported | an exact integer GEMM is the right training-side and teacher-side tool; banning it by name cost R4 its deterministic reference arithmetic. | canonical |
| <a id="L-ECOSYSTEM-10"></a>[L-ECOSYSTEM-10](#L-ECOSYSTEM-10-full) | Codebook table path, zero-decode contraction and one-hot-as-bitwise | UOR track | live upstream; not used by R4/U4. | supported, untested | the R4 serving kernel and the UOR table path are the same idea; R4 rebuilt it instead of importing it. | canonical |
| <a id="L-ECOSYSTEM-11"></a>[L-ECOSYSTEM-11](#L-ECOSYSTEM-11-full) | (max,+) tropical selection and the zero-temperature bridge | UOR track / E6 | live in UM; **abandoned (dormant)** as R4 routing. | contradicted | R4's no-softmax rule is the β = ∞ end of a continuum; the thesis should present it that way and test the signal before the semiring. | canonical; absorbs L-ROUTING-19 |
| <a id="L-ECOSYSTEM-12"></a>[L-ECOSYSTEM-12](#L-ECOSYSTEM-12-full) | E8 lattice codebook (uor-matmul) and κ-manifest identity | UOR track | live in UM; not used by U4/R4 (standing decision #622: any future static E8-256 store… | partly | a symmetric 256-codeword choice (e.g. 240 roots + 16 chosen by orbit) would keep the group action that makes E8 worth using. | dup → [L-GEOMETRY-26](#L-GEOMETRY-26) |
| <a id="L-ECOSYSTEM-13"></a>[L-ECOSYSTEM-13](#L-ECOSYSTEM-13-full) | Honesty ledgers and the missing authorities (TF1, UorMatMul.lean, UTQC) | UOR track | live discipline. | untested | the honesty ledger is the most transferable thing UOR gave R4; it fails when the authority column points at files nobody can open. | canonical; absorbs L-PROCESS-25 |
| <a id="L-ECOSYSTEM-14"></a>[L-ECOSYSTEM-14](#L-ECOSYSTEM-14-full) | LexLean / PrismPM / prism-code — the proof and packaging stack | UOR track | live (prism-code shippable; PrismPM SDK not production-accepted). | partly, unsupported | bind fast integer kernels to small proved scalar references by contract; do not try to evaluate whole models or hashes in the kernel. | canonical |
| <a id="L-ECOSYSTEM-15"></a>[L-ECOSYSTEM-15](#L-ECOSYSTEM-15-full) | The UOR Atlas (E8 formalisation; 12288/96/48) and the other "Atlases" | UOR track | live as a LexLean example; **no consumer in R4, U4 or LR** (U4 has 13 doc mentions; | unsupported, contradicted | formalisation found false statements in the source document; R4 claims about "the Atlas" should cite a theorem id, not the word. | canonical; E8 realisation list in GEOMETRY-25 |
| <a id="L-ECOSYSTEM-16"></a>[L-ECOSYSTEM-16](#L-ECOSYSTEM-16-full) | Foundry Studio shell — Forge kernel, FA-96/97 MCP grants, FA-87 "Prism R4" route policy, semantic router | UOR track | live upstream; U4 vendors a snapshot 22 merges behind, **without FA-96/97**; R4 none. | partly | the Forge kernel and FA-96/97 are the parts worth carrying into the canonical R4 Studio; the renderer fork is not. | canonical; see ROUTING-33 for the route policy itself |
| <a id="L-ECOSYSTEM-17"></a>[L-ECOSYSTEM-17](#L-ECOSYSTEM-17-full) | Certifying one kernel or model — mnist certified CNN and WASM-GEMM-GNAF | UOR track | mnist live (waits on LexLean #99); GNAF dormant since 16 Aug. Neither used by R4/U4/LR. | untested | certification cost sits in rendering and coverage, not arithmetic; certify one integer serving path, not a model's every output. | canonical |
| <a id="L-ECOSYSTEM-18"></a>[L-ECOSYSTEM-18](#L-ECOSYSTEM-18-full) | f1 — the 𝔽₁-square programme toward RH (Flom) | UOR track | open programme; no R4 code link (U4 2 doc mentions). | unsupported | f1's useful export to R4 is one theorem shape (softmax → max as β → ∞), not the programme. | canonical |
| <a id="L-ECOSYSTEM-19"></a>[L-ECOSYSTEM-19](#L-ECOSYSTEM-19-full) | UORust, prism-devrel and uor.foundation (tooling and public face) | UOR track | live; not used by R4/U4; LR borrows the lift-register idea (R4-78/83/84/85). | supported | a UORust model of uor-r4's 37-crate workspace would give mechanical, drift-checked evidence for the CHARTER bans that grep ratchets give today. | canonical |
| <a id="L-ECOSYSTEM-20"></a>[L-ECOSYSTEM-20](#L-ECOSYSTEM-20-full) | Verdant numerics and vTensor, with the uor-r4 quarantine | UOR track / E13 | live in afflom repos; **quarantined** in U4 (25 Nov): "directly violate UOR-R4's… | unsupported, contradicted | a byte-exact float oracle is a lab instrument (transformer-baseline comparisons), never a serving substrate for R4. | canonical |
| <a id="L-ECOSYSTEM-21"></a>[L-ECOSYSTEM-21](#L-ECOSYSTEM-21-full) | vRAM, VerdantUI OPFS pagers and uor-r4 `vram_store` | UOR track / E13 | vRAM live; VUI pager present, not ported; | contradicted | memory savings for weights must come from the model's representation (fewer bits), not from a page store. | canonical |
| <a id="L-ECOSYSTEM-22"></a>[L-ECOSYSTEM-22](#L-ECOSYSTEM-22-full) | Stitch — 2-of-3 XOR custody, signed WebRTC signalling, v86 Linux guest, Prism id — and their adoption | UOR track / E13 | live in ST; U4 uses it for the D90 Qwen3 lane and the Linux VM; | supported | 2-of-3 XOR is a cheap, correct custody code for weight packs; the networking half needs STUN/TURN and field trials before any "P2P" claim. | canonical |
| <a id="L-ECOSYSTEM-23"></a>[L-ECOSYSTEM-23](#L-ECOSYSTEM-23-full) | UOR Containers (κ-block MCP workspace) and OpenTelemetry | UOR track | draft (8–9 Dec). | untested | the block format is already Hologram's weight and KV transport; R4 can adopt the format without the workspace. | canonical |
| <a id="L-ECOSYSTEM-24"></a>[L-ECOSYSTEM-24](#L-ECOSYSTEM-24-full) | MVM — tinylabscom/mvm vs the RV64IMAC `uor-r4-mvm` | UOR track / E13–E15 | tinylabs live (third party, "Ari"); uor-r4-mvm live in U4 Studio (secondary to v86 per… | — (no claim recorded) | name the browser interpreter something else before the merge. | canonical |
| <a id="L-ECOSYSTEM-25"></a>[L-ECOSYSTEM-25](#L-ECOSYSTEM-25-full) | SpiralCore transfer library — object-v1, UOROBJ01 store, codecs and carriers | SpiralCore track | live library; WAN on current source, concurrency, release, FIPS open. | contradicted | the reusable piece for R4 is UOROBJ01 (exact range reads over shards) after a hash decision (L-06) and a wasm32/OPFS backend. | canonical |
| <a id="L-ECOSYSTEM-26"></a>[L-ECOSYSTEM-26](#L-ECOSYSTEM-26-full) | Hologram, holohub.io, hologram-compute — and the Studio's `uor-hologram` dependency | Hologram track / E17 | live; U4 Studio core links `uor-hologram`; | contradicted | integer W8A8 is the only path to cross-machine bit-exact κ identity of outputs; that is an argument for R4's integer serving that the thesis can cite with a measured golden. | canonical |
| <a id="L-ECOSYSTEM-27"></a>[L-ECOSYSTEM-27](#L-ECOSYSTEM-27-full) | Browser-local API (a tab serving `/v1/*` to other harnesses) | proposal (Dec) | proposed. Survey recommendation: a localhost companion (extend `loopback.rs`) with a… | partly | the local API needs a native process; decide that before building more tab-side machinery. | canonical |
| <a id="L-ECOSYSTEM-28"></a>[L-ECOSYSTEM-28](#L-ECOSYSTEM-28-full) | Licensing gaps | UOR track | open. | unsupported | settle R4's licence and the GPL/LGPL notice packaging before the merge into uor-r4 (MIT), or the merge imports the problem. | canonical |
| <a id="L-ECOSYSTEM-29"></a>[L-ECOSYSTEM-29](#L-ECOSYSTEM-29-full) | Name collisions | UOR track | live; accumulated Jun–Dec 2026. | contradicted | before the merge, publish a glossary that gives each object one name; several Stage 1 survey errors came from these collisions. | canonical |
| <a id="L-ECOSYSTEM-30"></a>[L-ECOSYSTEM-30](#L-ECOSYSTEM-30-full) | Verdant Studio, the VerdantUI pivot and `uor/template-contract/2` | UOR track | live. | partly | keep the contract, drop the game-lifecycle planner from a model Studio. | canonical |

## Cross-theme duplicates

A mechanism whose job is choosing where computation or lookup goes lives in ROUTING; retrieving content into the prediction, READ; a geometric object or arithmetic, GEOMETRY; a whole trained or served model, MODELS; a rule, gate or audit, PROCESS; a UOR library or protocol, ECOSYSTEM.

| duplicate | canonical | why |
|---|---|---|
| [L-ROUTING-32](#L-ROUTING-32) | [L-ECOSYSTEM-03](#L-ECOSYSTEM-03) | same PrismModel / run_route |
| [L-PROCESS-24](#L-PROCESS-24) | [L-ECOSYSTEM-04](#L-ECOSYSTEM-04) | same verify_trace finding |
| [L-ROUTING-30](#L-ROUTING-30) | [L-ECOSYSTEM-05](#L-ECOSYSTEM-05) | same κ-label convention |
| [L-ROUTING-19](#L-ROUTING-19) | [L-ECOSYSTEM-11](#L-ECOSYSTEM-11) | same (max,+) selection |
| [L-PROCESS-25](#L-PROCESS-25) | [L-ECOSYSTEM-13](#L-ECOSYSTEM-13) | same missing authorities (uor-addr Lean, UorMatMul.lean, TF1) |
| [L-ROUTING-03](#L-ROUTING-03) | [L-GEOMETRY-02](#L-GEOMETRY-02) | same fibre-phase term; geometry owns the "connection" claim |
| [L-READ-27](#L-READ-27) | [L-GEOMETRY-20](#L-GEOMETRY-20) | 600-cell q/k codebook; the D5 contest half is GEOMETRY-27 |
| [L-ROUTING-35](#L-ROUTING-35) | [L-GEOMETRY-21](#L-GEOMETRY-21) | same gain–shape factorisation |
| [L-ECOSYSTEM-12](#L-ECOSYSTEM-12) | [L-GEOMETRY-26](#L-GEOMETRY-26) | same E8 codebooks; ECOSYSTEM-12 adds κ-manifest identity |
| [L-READ-01](#L-READ-01) | [L-MODELS-07](#L-MODELS-07) | same #1014/#1017 teachers |
| [L-GEOMETRY-33](#L-GEOMETRY-33) | [L-MODELS-26](#L-MODELS-26) | same Qwen3.6 ternary conversion |
| [L-GEOMETRY-32](#L-GEOMETRY-32) | [L-MODELS-27](#L-MODELS-27) | same Gemma-4 QAT detour; Tsallis-16 itself is READ-25 |
| [L-ROUTING-20](#L-ROUTING-20) | [L-READ-02](#L-READ-02) | same #969 path attention; ROUTING-20 adds prime-route attention and golden radial bridge |
| [L-GEOMETRY-11](#L-GEOMETRY-11) | [L-READ-23](#L-READ-23) | same R4 L=4 SH memory; GEOMETRY-11 is the geometric view |
| [L-GEOMETRY-35](#L-GEOMETRY-35) | [L-READ-24](#L-READ-24) | same R4 exact Clifford object store |
| [L-ROUTING-28](#L-ROUTING-28) | [L-READ-24](#L-READ-24) | same R4 exact Clifford object store |
| [L-GEOMETRY-01](#L-GEOMETRY-01) | [L-ROUTING-02](#L-ROUTING-02) | same sector law; GEOMETRY-01 holds the coordinate math |
| [L-GEOMETRY-36](#L-GEOMETRY-36) | [L-ROUTING-06](#L-ROUTING-06) | same ℝ⁴ / H⁴×H⁴ precursors |
| [L-GEOMETRY-03](#L-GEOMETRY-03) | [L-ROUTING-08](#L-ROUTING-08) | same INC-0171/0173 experiment and AMR paper |
| [L-MODELS-02](#L-MODELS-02) | [L-ROUTING-08](#L-ROUTING-08) | same INC-0171/0173 experiment and AMR paper |
| [L-GEOMETRY-04](#L-GEOMETRY-04) | [L-ROUTING-18](#L-ROUTING-18) | same uor-r4 sector occupancy/transport issues; kept-fibre map is GEOMETRY-07 |
| [L-READ-22](#L-READ-22) | [L-ROUTING-21](#L-ROUTING-21) | prime-zeta address probes; prime_read key half is ROUTING-13 |
| [L-READ-08](#L-READ-08) | [L-ROUTING-22](#L-ROUTING-22) | A8 address cells; advertised cells are ROUTING-23 |
| [L-READ-14](#L-READ-14) | [L-ROUTING-25](#L-ROUTING-25) | identical source entries (pair experts / pair rows) |
| [L-GEOMETRY-10](#L-GEOMETRY-10) | [L-ROUTING-27](#L-ROUTING-27) | same R4 H4 icosian top-2 router; rotor is GEOMETRY-08 |
| [L-GEOMETRY-09](#L-GEOMETRY-09) | [L-ROUTING-29](#L-ROUTING-29) | same golden-hash S³ bias; the model line is MODELS-25 |

## Full entries

The entries below are copied unchanged from the six Stage 3 theme ledgers (PIPELINE schema, then Claims vs evidence, Lineage, Lesson). Citations of the form `<repo>@<commit> <path>:<line>` point into the audited checkouts.

### Theme ROUTING

<a id="L-ROUTING-01-full"></a>

#### L-ROUTING-01: Hyperbolic shell/sector router and its proxy harness

*Index row: [L-ROUTING-01](#L-ROUTING-01) · source: stage3/ledger-routing.md*

- Aliases: R0 (spherical k-means sectors), R5/R5A/R5B (`phase4d`), `hyperbolic_router_so8.py`, router-research harness, final-static route reuse, chart isometry.
- What it is: x ∈ Poincaré ball Bᵈ; v = log₀(x); z = R·diag(e^s)·v with R ∈ SO(d) (Cayley of a skew matrix) and optional per-radial-bin scales; shell = ⌊‖z‖/Δr⌋; sector = argmax_k ⟨z/‖z‖, C_k⟩ (k-means) or a polar/phase rule; one EMA memory per (shell, sector) bucket with loss-driven growth. Scored by a PTB/WikiText window-regression MSE, later retrieval candidate fraction and top-1.
- Problem: sublinear addressing (send a query to one small bucket instead of scanning memory), as an MoE/kNN substitute.
- Where: AI-Research `ai-router/router-research/hyperbolic_router_so8.py` (5,639 lines); `docs/PROJECT_CONTEXT.md`, `DECISIONS.md`; Prime-Analysis copy `research/routing-infrastructure/ai-router/router-research/`.
- Evidence: INC-0001…0008 phase4d vs k-means MSE 0.8246 vs 0.8356 at screen, reversed at finalize 0.8374 vs 0.8294 (DOC-CLAIM). Final-static training-route reuse (INC-0043) cut total 31.8 s → 15.9 s (DOC-CLAIM). Chart isometry runs all failed the runtime gate (chart optimisation 40 of 45 s, CTRL-0003). INC-0155: proxy MSE "insensitive to K and routing quality" (DOC-CLAIM).
- Baseline: R0 k-means sectors.
- Status: superseded by L-ROUTING-02 (10–14 Mar).
- Dates: 3–4 Mar (ChatGPT session, MacBook runs) → 5 Mar INC-0001 → 10 Mar.
- Why dropped: "Static shell and sector laws were too separable" (LEARNED_KNOWLEDGE); shells later shown inaccessible (L-ROUTING-05).
- Depends on / feeds: L-ROUTING-02, -05, -06, -07.
- What went wrong: ~150 increments were steered by an observable (proxy MSE) that INC-0155 later found blind to the router (INF from INC-0155). The final-static "2× runtime win" is a caching change any router can use (INF).
- Claims vs evidence: "phase4d beats k-means" — contradicted at finalize; the router-research README itself says "`sector_mode=kmeans` is generally stronger than `phase2`" (prime-analysis-32). Verdict: **contradicted**.
- Lineage: born in the 3 Mar 2026 ChatGPT session ("geometry as architecture routing structure itself") and the 4 Mar "hyperbolic route" (s2-origin); replaced by the Hopf coordinates on 10 Mar.
- Lesson: a routing experiment needs a metric that changes when the router changes; check that first (a shuffled-router run must move the metric).

<a id="L-ROUTING-02-full"></a>

#### L-ROUTING-02: Hopf-base angular sector law (AMR / HAR)

*Index row: [L-ROUTING-02](#L-ROUTING-02) · source: stage3/ledger-routing.md*

- Aliases: `phase4d_hopf_base`, `phase4d_hopf_transport`, Angular Manifold Routing (AMR), Hopf Angular Routing (HAR), Geometric Routing Hypothesis, "INC-0169 algorithm".
- What it is: from the L2-normalised vector take four coordinates (a,b,c,d), z₁ = a+ib, z₂ = c+id. ρ₁ = |z₁|, ρ₂ = |z₂|, χ = arcsin(ρ₂/√(ρ₁²+ρ₂²)), θ₁ = atan2(b,a), θ₂ = atan2(d,c), base longitude δ = wrap(θ₁−θ₂), fibre phase α = wrap((θ₁+θ₂)/2). The Hopf base point h = (sin 2χ cos δ, sin 2χ sin δ, cos 2χ) ∈ S² does not depend on α. Sectors: (k_χ, k_δ, k_α) from `_allocate_bins(K)` (max product ≤ K, min spread; K = 64 → 4×4×4); χ binned in χ_u = sin²χ, which is equal-area on S² because the base height cos 2χ = 1 − 2 sin²χ is uniform under the area measure (Archimedes). Sector id = b_χ·k_δk_α + b_δ·k_α + b_α. No learned parameters; O(1) per token.
- Problem: a parameter-free router.
- Where: AI-Research `ai-router/router-research/_inc0171_analysis.py:126-189` (RECHECKED-OK); paper `ANGULAR_MANIFOLD_ROUTING_PAPER.md`, angular-routing `release_bundle/main.tex`; ports: uor-r4-wasm-chat `src/hopf_angular_routing.rs:279-375` (Q16 CORDIC), prime-router `server.py:248-323`, r4-prime-router-wasm (display only).
- Evidence: INC-0144 Hopf rel_diff 31.2% vs 100-D k-means 3.1% (DOC-CLAIM). Proxy dims (3,65,2,21) (INC-0170 json `phase4_dims`, RECHECKED-OK); LM dims (0,1,2,3) (`_inc0171_analysis.py:78`, RECHECKED-OK).
- Baseline: column-shuffled embeddings (L-ROUTING-04), k-means.
- Status: abandoned as an LM gate (L-ROUTING-08) and as a retrieval filter (L-ROUTING-18); survives as an idea for candidate shortlists.
- Dates: 10 Mar (RR-060/062) → frozen 14 Mar (INC-0169); Zenodo 19243034 on 27 Mar.
- Why kept: "Pure Hopf-aware routing repeatedly carries the cleanest routed-quality signal" (LEARNED_KNOWLEDGE).
- Depends on / feeds: L-ROUTING-03, -04, -08, -18; Casey's memory note calls this the core claim ("sublinear routing that exploits angular embedding non-uniformity via Hopf-base sector discretization").
- What went wrong: (1) the Hopf structure is put on an arbitrary coordinate 4-tuple, not on a canonical or learned ℂ² structure, so the choice of dims carries the effect; (2) the LM comment says "after PCA" but no PCA exists in the file (`grep -i pca` hits only that comment, RECHECKED-OK); (3) "Hopf beats k-means" is partly built into the metric, since k-means equalises occupancy by design (INF, INC-0144 notes it). New (INF, my derivation): α = (θ₁+θ₂)/2 is defined only mod π, because θ₁, θ₂ are angles mod 2π; binning α over (−π, π] therefore depends on the atan2 branch cut, so the "fibre phase" bin is not a function of the geometric fibre coordinate. This is the coordinate shadow of the fact that the Hopf bundle has no global section.
- Claims vs evidence: "fixed geometric routing replaces learned gating with < 10% PPL cost" (INC-0171) — **unsupported** (L-ROUTING-08); "sublinear compute" — **unsupported** (L-ROUTING-04 measures occupancy, not work); "embeddings are angularly non-uniform and a fixed map can expose it" — **supported** (the narrowed paper's thesis).
- Lineage: L-ROUTING-01 → this (10 Mar) → INC-0171 LM (26 Mar) → prime-router display (May) → uor-r4 sector routing #303 (31 Jul) → PARKED by D72 (24 Oct) → only a hashed S³ bias survives (L-ROUTING-29).
- Lesson: a fixed geometric partition is a hash unless the coordinates it bins carry structure the downstream computation needs; test it against a random partition with matched cell sizes.

<a id="L-ROUTING-03-full"></a>

#### L-ROUTING-03: Fibre phase α and the "Levi-Civita" transport term

*Index row: [L-ROUTING-03](#L-ROUTING-03) · source: stage3/ledger-routing.md*

- Aliases: HOPF_TRANS, λ-transport, `transport_phase_shift`.
- What it is: α̃ = wrap(α + ½λ cos 2χ · δ), binned as the third sector axis; λ = 1 by default (`_inc0171_analysis.py:79,180`, RECHECKED-OK). In the wasm router λ = 0.70 + 0.60·(identity-digest byte)/255.
- Problem: a cheap intra-sector coordinate; a "geometry-induced" phase.
- Evidence: INC-0147 (K=75, seed 0) rel_diff base 46.0%, raw α 66.7%, λ=0.5 71.8%, λ=1 68.7%; λ1−λ0 = +2.0 pp inside the 5 pp noise rule (DOC-CLAIM). Verdict of the kill list: "raw fiber alpha … is the source of improvement, not the Levi-Civita correction".
- Status: correction term abandoned (13 Mar) but kept in the frozen law and the LM (λ = 1).
- What went wrong: α̃ − α = ½λ cos 2χ · δ is a deterministic shear of (α, δ); it relabels bin boundaries and adds no information, and no connection is integrated along any path, so "Levi-Civita" names a term, not a transport (INF). The +20 pp from adding α is mostly a third binning axis (finer partition, more concentration headroom) (INF).
- Claims vs evidence: "phase transport amplifies the hardware advantage by 1.5–2.4×" (INC-0165 restated in Prime-Analysis briefings) — **unsupported** (the measured effect of the transport term is +2 pp of an occupancy statistic, within noise); "the fibre phase is the live coordinate" (06-history "what carried over") — **partly** (it raises concentration; never shown to help a task).
- Lineage: INC-0063 (10–11 Mar) → INC-0147 (13 Mar) → frozen law → wasm router (identity-derived λ) → uor-r4 kept-fibre map (L-ROUTING-18).
- Lesson: name a geometric operation only when the code performs it (here: no path, no holonomy).

<a id="L-ROUTING-04-full"></a>

#### L-ROUTING-04: Occupancy law eff_buckets ≈ 2.957·K^0.572, the COL_PERM control, purity, hardware proxy

*Index row: [L-ROUTING-04](#L-ROUTING-04) · source: stage3/ledger-routing.md*

- Aliases: "canonical routing law", "√K scaling", "sublinear compute", footprint law, LRU-16 hardware proxy.
- What it is: eff_buckets(K) = exp H(p), p the empirical occupancy of N tokens over K sectors. Fit (static PPMI-SVD proxy, L2, K = 25…400): ORIG 2.957·K^0.572 (R² 0.963), COL_PERM 1.664·K^0.814 (R² 0.993) (`_inc0170_analysis.py:12-13`, RECHECKED-OK). COL_PERM permutes each column independently across rows: marginals kept, correlations destroyed (`_inc0170_analysis.py:82-86`, RECHECKED-OK). Hardware proxy: simulated LRU-16 over bucket ids.
- Problem: show that routing cost grows sublinearly in K.
- Evidence: INC-0170 json (RECHECKED-DIFFERS from the "law"): N = 5,000 tokens; fit over K = 25…5,000 gives α = 0.657 (c = 2.07, R² 0.991) for ORIG and 0.816 for PERM; PERM/ORIG ratio 1.18 (K=25) → 2.80 (K=2,000) → 2.64 (K=5,000); measured eff_orig at K = 5,000 is 639 against the law's 386; the INC-0170 header predicted a 4.4× ratio at K = 5,000 (and misquotes its own formula as ~419 / ~1,840; the formula gives 386 / 1,707). At K ≥ 1,000 the measurement is sample-limited (5,000 tokens in up to 5,000 bins; a uniform distribution would fill only ~3,161 of 5,000 bins), so the large-K exponents are not a property of the router. Verdict recorded as KEEP because α moved < 0.10.
- Baseline: COL_PERM, Gaussian.
- Status: live as a descriptive fact about inputs; abandoned as a compute claim.
- Why kept (Casey, KILL_LIST_TRACKER §7): "The √K scaling is a direct consequence of Hopf-base angular sector discretization."
- What went wrong: (1) eff_buckets is occupancy entropy; each token still visits exactly one bucket, so it is not FLOPs, latency or energy (also uor-r4 #973); (2) dims (3,65,2,21) were chosen to maximise within-pair |corr| (0.915, 0.867) on x_train, then tested against a control that destroys correlation: concentrated ORIG angles and spread PERM angles follow from the selection, with nothing Hopf-specific (INF); (3) the paper calls PERM "randomly permuted sectors", which is the LM control, not this one: two controls share a name.
- Claims vs evidence: "routing compute scales K^0.50/K^0.572" — **contradicted** as compute, **supported** as occupancy on correlated dims only; "3.0–4.9× lower effective cost, 2.5–2.9× fewer LRU misses" — **untested on hardware** (simulation); "PT-X1000 … 1 Tbps M1 proxy" table (Prime R4 Router Research Report §7) — **unsupported**, no artefact (prime-analysis-26).
- Lineage: INC-0160…0170 (12–14 Mar) → Zenodo AMR §3 → prime-router report → Casey's memory note ("engineering sublinear compute").
- Lesson: an occupancy statistic is a property of the data and the partition, not a cost; select dims on one split and test on another, against a random rotation.

<a id="L-ROUTING-05-full"></a>

#### L-ROUTING-05: Shells / radial routing

*Index row: [L-ROUTING-05](#L-ROUTING-05) · source: stage3/ledger-routing.md*

- Aliases: adaptive shell growth, φ³ shells, equal-H⁴-mass shells, fibre-balance multiplier, geodesic shell substitution.
- What it is: radial buckets by (chart or geodesic) radius, with Fibonacci/φ ladders; the multiplier that actually produced shells: r_eff = r·exp(g·div·(1 + b|β|) − c), β = (ρ₁−ρ₂)/(ρ₁+ρ₂) (a Hopf fibre-energy balance), shell = ⌊log1p(r_eff/Δr)/ln φ⌋.
- Evidence: INC-0011 g = 1.2 → 4.5 shells, MSE tied with R0 (0.0039451 vs 0.0039450); INC-0167 shells inaccessible (r_eff = 1.0 on L2-normalised input); INC-0168 forcing shells drops the Gini ratio 1.836 → 1.486; INC-0136/0137 geodesic variants KILL (DOC-CLAIM).
- Status: abandoned ("structural dead end", 13 Mar; excluded at INC-0169).
- What went wrong: on unit vectors every radius is equal, so a radial coordinate carries nothing; the week of "shell" work tuned an angular statistic (β) under a radial name (stated INC-0138).
- Claims vs evidence: "the shell-divergence idea is correct" (INC-0011) — **contradicted** (INC-0138, INC-0167).
- Lineage: φ-ladders (5–13 Mar) → dead → the radius returns in uor-r4 as the golden radial bridge (L-ROUTING-20) and in the review as the gain r of L-ROUTING-35, the one place where keeping the radius is measured to matter.
- Lesson: normalisation decides which coordinates exist; check invariants (‖x‖ = 1) before building on a coordinate.

<a id="L-ROUTING-06-full"></a>

#### L-ROUTING-06: H⁴×H⁴ product field, complex route keys, tangent flow

*Index row: [L-ROUTING-06](#L-ROUTING-06) · source: stage3/ledger-routing.md*

- Aliases: `H4XH4_FIELD_A100/A150`, CPX8 complex key, `TXH4`, "Geometry Router" coupled field.
- What it is: a second hyperbolic factor F(x) ∈ H⁴ on another four dims (4,66,5,22), discretised into complex buckets K = K_base ⊕ K_field; a tangent-flow variant adds u ∈ TₓH⁴ from context change.
- Evidence: INC-0055 cand_frac 0.334 → 0.267; INC-0056 translated 0.351 → 0.210 at top-1 0.0468 → 0.0459 (dense 0.0487); INC-0050 TXH4 top-1 0.0320 vs H4XH4 0.0377 vs static 0.0276 (4 seeds) (DOC-CLAIM). INC-0110: every sparse arm "still carries a robust top-1 regression versus dense exact".
- Status: abandoned (deferred INC-0135, 12–13 Mar).
- What went wrong: decisions on top-1 differences of ~0.01 at 2–4 seeds on a metric whose ceiling is ~0.049 (INF).
- Claims vs evidence: "geometry pre-structures, a small operator does the fuzzy part" (prime-analysis-34) — **untested** as stated; the retrieval gains were "retrieval-search pruning, not route overhead" (INC-0110) — **supported**.
- Lineage: 6–13 Mar; conceptual parent of R4's split between exact addressing and a learned residual (INF).
- Lesson: candidate pruning bought by giving up top-1 is not a router win until it beats an ANN index at matched recall.

<a id="L-ROUTING-07-full"></a>

#### L-ROUTING-07: Translated routed retrieval (routed kNN vs dense), recall repair, event translation, spectral route operator

*Index row: [L-ROUTING-07](#L-ROUTING-07) · source: stage3/ledger-routing.md*

- Aliases: `HOPF_RET_*`, bank/repeat ladders (Q, T), BF/SB backfill, R025–R075 rerank, `EVT_T070`, SBI score bias, Stage 5 Laplacian.
- What it is: route the query and the bank by the sector law, score only the query's bucket (plus complex keys), and compare offline/online/amortised cost and top-1 with dense exact retrieval; then patch recall (backfill, rerank), translate error-driven event gates into score biases, and measure label smoothness on a geometry-native graph Laplacian.
- Evidence (DOC-CLAIM): cold start always lost (INC-0048 15.9 s vs dense 0.94 s; INC-0049 offline build 9.69 s); crossovers only with warm caches or amortisation (INC-0076…0096, first "single-query crossover" Q01@T2500 with a persistent cache); route-only residency negative (T40000 34.7 s); every recall repair inert (±0.0002 top-1); SBI080 top-1 0.0524 vs dense +0.0004 at +0.0158 s; Laplacian low-frequency energy +40–77% but "structural rather than task-useful".
- Baseline: dense exact over all T items. No ANN (FAISS/HNSW) baseline exists (none found).
- Status: frozen 12 Mar as reference.
- What went wrong: ~85 increments optimised operating points (TAU, SBI, Q, T) of a fixed law; every arm, dense included, sits at top-1 ≈ 0.046–0.049, so quality comparisons could not discriminate (INF).
- Claims vs evidence: "geometric addressing beats brute force" — **contradicted** from cold, **partly** with warm caches (a cache, not geometry).
- Lineage: ancestor of uor-r4's bucket shortlists and of the sector filter in L-ROUTING-18.
- Lesson: compare a router with the best index you can buy, cold and warm, at matched recall.

<a id="L-ROUTING-08-full"></a>

#### L-ROUTING-08: Fixed Hopf routing as an MoE gate in a trainable LM (INC-0171/0172/0173) and the claim narrowing

*Index row: [L-ROUTING-08](#L-ROUTING-08) · source: stage3/ledger-routing.md*

- What it is: 2-layer transformer (d = 128, 4 heads, vocab 5,000, seq 32, batch 64, 4,000 steps); FFN → 64 experts (128→128→128, GELU). Arms: BASELINE = softmax(W_g x) then argmax, expert output not multiplied by the gate, no auxiliary loss; HOPF = `hopf_sectors(normalize(x), 64)` on dims (0,1,2,3); PERMUTED = HOPF with a fixed permutation of the 64 sector ids. INC-0172 adds DENSE (Linear 128→512→128) and LEARNED_SPARSE (top-1 + Switch aux loss 1e-2·K·Σfᵢpᵢ).
- Where: `_inc0171_analysis.py:212-298` (RECHECKED-OK); `results/analysis/inc0171_lm_integration.json`, `inc0172_moe_substitution.json`, `inc0173_wt2_confirm.json` (RECHECKED-OK).
- Evidence (VERIFIED-LOG, re-read): PTB mean val PPL BASELINE 152.26 (seeds 154.09/150.43), HOPF 164.54 (165.20/163.88), PERMUTED 164.41 (164.96/163.86); eff_b 43.19/45.96/45.81; params 5,660,672 / 5,644,288 / 5,644,288 (difference 16,384 = 2 layers × 128 × 64 gate weights). WT2: 105.85 / 114.45 / 114.48, ratio 1.0813. INC-0172 (1 seed): DENSE 135.14 at 1,680,640 params; BASELINE 154.55; LEARNED_SPARSE 154.78 (eff_b 62.77); HOPF 165.59; PERMUTED 165.25.
- Baseline: as above.
- Status: claim withdrawn in effect (uor-r4 `archive/native_geometric_direction_review_973.md`); narrowed paper text puts the null first.
- Why kept at the time: "The primary publication claim — that fixed geometric routing replaces learned gating with < 10% PPL cost — is confirmed" (INC_0171).
- What went wrong (RECHECKED-OK in code): (1) the BASELINE gate never gets a gradient — `top1 = weights.argmax(-1)`, `out[mask] = experts[k](xf[mask])`, no gate weighting, no aux loss — so it is a frozen random linear partition that moves only because x moves; (2) PERMUTED relabels sector ids with i.i.d.-initialised experts, which is the same partition up to a symmetry of the model, so HOPF ≈ PERMUTED is guaranteed by construction; (3) all three arms are fixed partitions; (4) DENSE beat every routed arm by 12–18% at 30% of their parameters; (5) "1.4× more efficient than dense" is K/eff_buckets, not work; (6) INC-0172's pre-registered REFINE (retry aux 1e-3 / 3e-2) was skipped and the study killed on 26 Mar as "wrong baseline" (commit 4c339b9).
- Claims vs evidence: "< 10% PPL cost vs learned gating" — **unsupported** (the learned gate was untrained); "Hopf co-adapts better than random" — **unsupported** (permutation is a symmetry); "Hopf routing is not measurably better than a randomly permuted fixed routing map" (narrowed paper) — **supported**; PTB "97.20 / 104.98 / 105.02" (Prime-Analysis PDF "Geometric Routing, Hopf, and Hex Hashing") — **contradicted** (no source; INC-0171 json is 152.26/164.54/164.41).
- Lineage: INC-0171 (26 Mar) → Zenodo 19243034 (27 Mar) → angular-routing preprints (29 Mar, 30 Apr) with the narrowing trail of 13 PDF builds → prime-router report Table 8 → uor-r4 #973 audit (Sep) → revived as a learned router with a hashed S³ bias in Hopf-MoE (L-ROUTING-29).
- Lesson: in a trainable model, downstream weights adapt to any fixed partition; the only meaningful control is a matched random partition plus a properly trained gate plus the dense model at matched parameters.

<a id="L-ROUTING-09-full"></a>

#### L-ROUTING-09: MUDBench geometric routed prompt engine

*Index row: [L-ROUTING-09](#L-ROUTING-09) · source: stage3/ledger-routing.md*

- What it is: prompt layers (affordances, objectives, tick pressure, resources, multi-agent, persistence) assigned to Hopf sectors; top layer kept whole, next summarised, rest dropped.
- Where: AI-Research `MUDBench/`, `src/router_core/{canonical_angular_router.py, prompt_router.py}`, `docs/PROMPT_ENGINE_EVALUATION_NOTE.md`.
- Evidence (DOC-CLAIM, 20 Mar): gpt-4.1-mini baseline 0.60/0.65/0.80 across artifacts, hopf-base 0.65, hopf-trans 0.675–0.775; on gpt-4.1 "strong separation … did not hold up … ties in 2/3 replicates".
- Status: abandoned; MUDBench dormant since May.
- What went wrong: baseline spread (0.60–0.80) exceeds every routed difference (INF).
- Claims vs evidence: "geometric routing improves LLM performance under layered prompting" — **unsupported**.
- Lineage: Casey, 16 Mar: "my exact mindset … is what led me to this router idea"; Skymetrix org inactive.
- Lesson: measure run-to-run variance of the baseline before reading a routed difference.

<a id="L-ROUTING-10-full"></a>

#### L-ROUTING-10: Primorial-wheel prime transport, operator algebra, carrier test, toy tasks

*Index row: [L-ROUTING-10](#L-ROUTING-10) · source: stage3/ledger-routing.md*

- What it is: wheel W_r = 2·3·5·7·∏q, orbit n(j) = 5 + 6j mod W_r; admissibility w_r(j) = 1 iff gcd(n(j)+a, W_r) = 1 for all tuplet offsets a; exact state j ↦ (base phase b mod 35, CRT fibre phase φ, depth r); finite-horizon spin σ_H = (b, w(j)…w(j+H−1)). Then six state operators on a torus/σ state chosen by a REINFORCE MLP for delayed recall, and a multi-harmonic "split transport" in which harmonics h ≥ 2 are preserved (ε = 1) as an exact memory.
- Where: AI-Research `prime_research_summary.md`, `docs/research/prime_transport_*.md`, `tools/`.
- Evidence (DOC-CLAIM): CRT/lift statements are standard number theory (sound). Reintegration v1 0.267/0.249/0.260/0.242 at D = 2/4/8/16 vs chance 0.25; "R⁴ restoration" with the τ₀ shortcut removed 0.2695 (chance); delayed retest full 1.000, last_only 1.000, no_last 0.258; carrier test: commit ecd7dc6 "FULLY TRAIN-FREE EXECUTION WORKS" then f91a21a "TRIVIAL CARRIER — all cases confirmed" (9 Apr).
- Status: abandoned (Apr 2026); vocabulary (base/fibre, carry, deficit angle) survives.
- What went wrong: every success found the answer in a shortcut (first or last position); the harmonic memory stores what was put in and computes nothing (stated by the carrier test).
- Claims vs evidence: "signal distributed along the geodesic path" (prime-router report §6; uor-r4 `archive/prime_router_geometric_context_evidence.md`) — **contradicted** by the cited table (last position alone gives 1.000).
- Lineage: Casey's 2024–Feb 2026 prime/wheel work → this (5–9 Apr) → L-ROUTING-11 → "prime router" name (23 May). The wheel's base/fibre is a CRT decomposition, not a fibration; sharing the vocabulary let wheel results be cited for S³ routing (INF).
- Lesson: the earliest instance of "harmonic components as an exact memory channel" and of its failure mode: an exact carrier is not a computation.

<a id="L-ROUTING-11-full"></a>

#### L-ROUTING-11: base_gap + fallback router for agent memory

*Index row: [L-ROUTING-11](#L-ROUTING-11) · source: stage3/ledger-routing.md*

- What it is: stored state R_min = (b, φ, r, next_return_gap); key base_gap = (b, r, gap); fallback (b, spin_H); used as a MUDBench agent-memory router.
- Evidence (DOC-CLAIM): on exact prime-trace rows angular_hopf 7.8 keys, resolved 0.168; base_gap 153 keys, resolved 0.990; gap_only 0.999.
- Status: frozen 5 Apr as an "internal architecture demo".
- What went wrong: the benchmark routes prime traces with a key built from those traces' own state; uor-r4 #973: "a supplied next-return-gap field is not a free causal feature for a language model".
- Claims vs evidence: "prime transport beats angular Hopf routing" — **unsupported** (circular).
- Lineage: bridge from L-ROUTING-10 to the "prime router" framing (s2-origin: "the prime-transport routing decision of 5 Apr is the bridge").
- Lesson: a key that contains the answer is not a router.

<a id="L-ROUTING-12-full"></a>

#### L-ROUTING-12: Zeta-phase prime word vectors v_k = sin(γ_k ln p)

*Index row: [L-ROUTING-12](#L-ROUTING-12) · source: stage3/ledger-routing.md*

- Aliases: "zero-weight world model", "512-d prime vectors" ("sparse prime vectors" in uor-r4 history), R⁴ Tangent Space Router, `get_word_vector`, ancestor of `CodebookMode::PrimeZeta`.
- What it is: the vocabulary is sorted alphabetically and word w gets the rank-th prime p_w (prime-router `server.py:877-889`, RECHECKED-OK); in the wasm router each new word gets the next prime by arrival (`lib.rs:874-897`). v_k = sin(γ_k ln p), k = 1…512, γ_k the k-th zeta ordinate, normalised and scaled by 0.1 (`server.py:889-895`, RECHECKED-OK). Vectors are dense. With GloVe present, dims 0–49 are replaced by GloVe.
- Problem: training-free, deterministic codes for words.
- Evidence: no quantitative evaluation in prime-router or the wasm router. Later measurements: as token codes zeta phases "collide far more than a hash does"; as RoPE frequencies "no better than random sets, and they alias worse than 99% of random sets at N = 128" (cloud review 25 Sep, uor-r4-gapfill-28); zeta ablation without retraining full 86/96, zeta disabled 91/96 (same source); T9 zeta removal 36.2513% vs 36.2485% with (knowledge-bases-02).
- Baseline: none in the product; random frequency sets and hashes in the review.
- Status: superseded by the prime-zeta codebook (L-ROUTING-21).
- What went wrong: the prime is a fixed function of an arbitrary rank (alphabetical or arrival), so the phases encode identity, not meaning (uor-r4's own wording: "Primes are assigned by token id … the phases encode identity and not meaning"); sin(γ_k ln p) behaves as a pseudo-random code; adding a word re-numbers every later word in the alphabetical scheme (INF from `sorted(...)`).
- Claims vs evidence: "replaces the transformer MoE gating using sparse orthogonal projections" (prime-router DEFAULT_CORPUS) — **unsupported**; "zero-weight" — **contradicted** (GloVe, trigram transitions and an Ollama/Gemma voice supply the language; uor-r4 evidence note §4: "No token-level generation by geometry").
- Lineage: Feb 2026 ψ/zeta programme (zeta zeros as "referee") → prime-router (23 May) → Rust/WASM ports (9–10 Jun, uor-r4 PR #1, R4L origin snapshot) → uor-r4 core-02 "prime router (sparse prime vectors)" until 21 Jul → prime-zeta codebook (Oct) → R4's TS `codebook.ts` port (Dec).
- Lesson: an exact identity (a prime per token) is useful; a "spectral" vector built from it carries no more than the identity; prove it with a random-code control before giving it a semantic role.

<a id="L-ROUTING-13-full"></a>

#### L-ROUTING-13: Product-of-primes keys and gcd composition

*Index row: [L-ROUTING-13](#L-ROUTING-13) · source: stage3/ledger-routing.md*

- Aliases: sentence prime product, Arithmetic Invariant Mapping (AIM), uor-addr-1 "Layer-2 Genesis", `prime_read`, PrimeAddress GCD sieve, n-let keys, semiprime experts.
- What it is: a set (or multiset) of tokens S is addressed by A(S) = ∏_{v∈S} p_v^{c_v}. By unique factorisation gcd(A, B) = ∏ p_v^{min(c_v, c'_v)} is exactly the shared multiset and A | B is set inclusion; lcm is union. Forms: prime-router sentence key with score 100·#{query primes dividing the key} + cos (`server.py:729-760`, RECHECKED-OK); wasm `u128` key with `saturating_mul` (`lib.rs:908`, RECHECKED-OK); AIM: shared meaning = gcd(W_A, W_B), MAC → prime identity, OTel trace ids as carriers (PDF, never built); uor-r4 `prime_read.rs` sorted sparse count tables with the equivalence pinned by tests (RECHECKED-OK; no non-test caller anywhere in the tree); lexlean-r4 `resolvePrimeAddress` by sorted-merge gcd; R4L `prime_read` gcd read.
- Problem: exact, training-free composition: share, contain, combine.
- Evidence: R4L gcd read exact only with unique primes (0.62 / 0.25 with shared pools) (r4labs-19, DOC-CLAIM); no LM result for any form.
- Status: mathematical core sound and live as code; never wired into a served model except as the pair-row address (L-ROUTING-25) and the sieve (L-ROUTING-26).
- What went wrong: (1) exact products do not fit fixed width: 128 bits hold ~8 primes near p_4096 = 38,873 (15.2 bits each) or ~9.6 four-digit primes, after which `saturating_mul` sticks at u128::MAX and long sentences collide (my arithmetic, RECHECKED-OK); AIM's fix (project through zeta frequencies into a fixed block) destroys the gcd property (INF); (2) the divisibility score is an inverted index over word ids with an integer encoding; the ×100 weight let it dominate retrieval for months (L-ROUTING-17).
- Claims vs evidence: "factorisation = composition, gcd = shared sub-object, primes = atoms" — **supported** (it is the fundamental theorem of arithmetic); "geometric resonance retrieval" — **partly** (the measured signal was lexical overlap).
- Lineage: AIM (May–Jul) → prime-router → uor-r4 `prime_route_attention.rs` (3,530 lines, semiprime experts e_t = p_{t−1}p_t, gcd(e_t, e_{t+1}) = p_t) → `prime_read.rs` → pair rows (Nov) → lexlean-r4 PrimeAddress → R4L prime read (25 Nov). This is the one place where "prime router" has an exact, defensible meaning.
- Lesson: primes give exact set algebra for free; the open engineering problem is width (use the factor list, not the product), and the open research problem is how a model forms the right key.

<a id="L-ROUTING-14-full"></a>

#### L-ROUTING-14: Session hypersphere state and window ("expert") routing

*Index row: [L-ROUTING-14](#L-ROUTING-14) · source: stage3/ledger-routing.md*

- What it is: S = Σ v_w over query words; H ← normalise(γH + (1−γ)S), γ = 0.5, on S⁵¹¹ (the README says "Hopf S³"; the "4-D projection" is the norms of four 128-blocks). 16 log-spaced scale windows x ∈ [10⁴, 10⁶], each with an orthonormal basis Q of a design matrix e^{i γ_k ln x} over a band of ~152 zeta ordinates; the query goes to argmax_w ‖Qᵀy‖·(1 + bias_w), bias_w = (digest byte/255 − 0.5)·0.04 from the caller's identity hash (`server.py:450-462, 1717-1783`, RECHECKED-OK). The wasm router does the same over 16 windows of 32 coordinates and prints constant "eigenvalues" [0.05, 0.03, 0.01, 0.005, 0.002, 0, 0, 0] (`lib.rs:1084`, RECHECKED-OK).
- Problem: pick one of 16 "experts" and the grounding memory.
- Evidence: none in the repos. My replication (`window_sim.py`, re-implementing the formulas with the same constants and Odlyzko zeros): all 16 windows use only ordinates 265–512 (bands [265,417] … [436,512]); over 300 random 3–11-word queries the relative gap between the best and second window has median 0.45%, and is < 4% (the identity bias's full swing) in 100% of queries; for random identities the bias changes the routed window in 54% of (query, identity) pairs. REPLICATED-ANALYSIS (not a project run).
- Status: superseded (uor-r4 claim "some-true", 28 Jul).
- What went wrong: the windows are number-theoretic bases unrelated to text, their scores are nearly tied, and the caller's identity hash picks the window about half the time; uor-r4 #969 also found "its window router chose maximum projection norm … Hopf values were recorded after selection" (not the least-geodesic search the docs described).
- Claims vs evidence: "replaces MoE gating" — **contradicted**; "16 experts" — **unsupported** (no expert computes anything different; the window only sets metrics shown in the dashboard).
- Lineage: prime-router (May) → wasm router (Jun–Jul) → R4's `z256Popcount.ts` keeps the metric names (σ_Q, Λ, deficit angle) as telemetry over sparsemax weights.
- Lesson: when a router's scores are nearly tied, any small bias becomes the router; report the score margin distribution.

<a id="L-ROUTING-15-full"></a>

#### L-ROUTING-15: 6k±1 Hex-Hive addressing and the "Deterministic Collision Avoidance" theorem

*Index row: [L-ROUTING-15](#L-ROUTING-15) · source: stage3/ledger-routing.md*

- What it is: node/MAC addresses restricted to primes p > 3 split into bands p ≡ ±1 (mod 6) ("orthogonal channels"); Theorem 2.2 (Zenodo 20091456; prime-router report §2): same-class primes differ by a multiple of 6, "guaranteeing non-intersecting orthogonal channels"; a "Macroscopic Stability Shelf" Λ = −log(1 − σ_Q) from a ψ-residual covariance.
- Evidence: none numeric (DOC-CLAIM); Z6 tables internally inconsistent (knowledge-bases-12).
- Status: never-run as networking; should be withdrawn or restated (06-history Q6; 00-plan item 10).
- What went wrong: the only proved statement is the definition of a residue class; "channel", "intersect" and "orthogonal" are never defined; distinct integers never collide as addresses anyway; Λ is a definition relabelled as a guarantee. The same paper writes the Hopf map as S³ → S²×S¹, false globally (π₁(S³) = 0, π₁(S²×S¹) = ℤ).
- Claims vs evidence: collision avoidance — **unsupported** (non sequitur); stability shelf — **unsupported**.
- Lineage: Casey's 2024 "6k±1 sieve" → Zenodo Z5 (9 May), Z6 (24 May) → prime-router report. Its sound residue (distinct primes are distinct, multiplicatively independent identities) is what κ-labels provide (L-ROUTING-30).
- Lesson: a theorem about addresses needs a model of traffic or paths; without one, it proves only arithmetic.

<a id="L-ROUTING-16-full"></a>

#### L-ROUTING-16: Identity-scoped routing, UOR attestation in the prime router, wasm-chat geometric core

*Index row: [L-ROUTING-16](#L-ROUTING-16) · source: stage3/ledger-routing.md*

- What it is: identities normalised and hashed (sha256, sha3-256, blake3, keccak256, sha512, JCS canonical JSON) into UOR digests; `/api/uor/attest`, `/verify`; per-identity brain states and corpus shards; identity → "QIMC prime" and the window bias of L-ROUTING-14 (prime-router `server.py:65-140, 343-548`, PR #1 from afflom merged 23 May). The wasm router derives λ, χ-bin count and window biases from the SHA-256 uor-addr digest (`derive_uor_control_plane`, `lib.rs:2000-2015`, RECHECKED-OK) and mints a `Grounded` witness and uor-addr address per route. uor-r4-wasm-chat wraps a transformer with VSA binding, an 8-D E8 snap and CORDIC Hopf angles; its WebGPU tok/s are literals in `benchmark_geometric_core.rs:138-151`; `score_candidates_json` has no caller.
- Status: superseded; the UOR join point is live lineage (L-ROUTING-30/32).
- What went wrong: identity controls routing parameters, so two users get different routes for the same text by design; the attested witness certifies the computation of a hash-biased route, not its quality (INF). Wasm-chat claims E8 snapping "guarantees … zero-collision topological quantization" — false (a lattice quantiser is many-to-one).
- Claims vs evidence: "UOR-attested routing" — **supported** as attestation of the computation; "zero-collision" — **contradicted**; wasm-chat benchmarks — **unsupported** (hard-coded).
- Lineage: first place R4 and UOR meet in code (23 May): the router routes identity-addressed state. → uor-r4 founded 9–10 Jun "rebased under the official UOR framework".
- Lesson: attestation and identity are orthogonal to routing quality; keep them out of the routing decision unless the task is per-user.

<a id="L-ROUTING-17-full"></a>

#### L-ROUTING-17: uor-r4 geometric router retrieval and the routing-vs-content category error

*Index row: [L-ROUTING-17](#L-ROUTING-17) · source: stage3/ledger-routing.md*

- What it is: sentence retrieval by cosine between a query vector and stored vectors (`retrieve_geometric_resonance`), originally plus the lexical term shared_count·100.
- Evidence (RECHECKED-OK, `archive/geometry_selfmatch_486.md`, `RESEARCH-2026-10-20.md:2008-2018`): querying with the exact stored sentence, its own vector ranked at the 0.4938 percentile of 46,342 candidates (chance) because the query came from the routing path and the store held content vectors; a content-built query gives self percentile 1.0000 and +9.42 sd separation; MRR 0.7179 → 0.8542 (weight unchanged), 0.8763 with the lexical term dropped; recall 0.9720 → 0.9900 (#490, #502). De-banding (#434) MRR 0.2348 → 0.8948 (VERIFIED-LOG per archive).
- Status: content-query path adopted (#490); lexical weight zero (#502); generator abandoned.
- What went wrong: a category error hidden for months by the ×100 lexical term; "the query was the wrong KIND of object, not the wrong shape".
- Claims vs evidence: earlier negatives #480/#484 — **superseded**; "geometric resonance retrieval works" — **supported** once query and store are the same kind of vector (then it is ordinary dense retrieval).
- Lineage: prime-router `find_most_resonant_sentence` → uor-r4 Phase A router (Jun–Aug) → retired with the core API change (#2345).
- Lesson: "routing" (which bucket) and "content" (what matches) are different vectors; a self-match test catches the confusion in one run.

<a id="L-ROUTING-18-full"></a>

#### L-ROUTING-18: Hopf sector routing / transport in uor-r4 and the kept-fibre Hopf map

*Index row: [L-ROUTING-18](#L-ROUTING-18) · source: stage3/ledger-routing.md*

- What it is: block norms (later signed, Blake3-probed projections) → S³ → Hopf base sectors (8×8×8 = 512), used to filter retrieval; plus `hopf_metric.rs` (f64 and Q30 Hopf map, fibre phase, exact inverse, Fubini–Study distance) and the "kept fibre" invariant of the archived Geometric Intelligence Programme ("Projection is not deletion").
- Evidence (RECHECKED-OK in archive): #303: 7 of 512 sectors observed (1.4%); with non-negative inputs u_δ ∈ [0.25, 0.75] and u_α ∈ [0.5, 0.75] reach 4 and 2 of 8 bins, so ≤ 8·4·2 = 64 sectors are reachable (my derivation agrees). #306 signed projection: 7 → 43 of 512 under the D3 protocol. #430 at scale: A (signed) 456/512 vs B (magnitude shim) 16/512, sector-filtered MRR A 0.0045 vs B 0.0743, shuffled 0.0007; "sector agreement under A correlates with WORSE base MRR (0.0918 agree vs 0.2380 disagree)". The 16 Nov OMEE audit: both arms sit near chance for their occupancy (A 1/456 ≈ 0.0022, B 1/16 = 0.0625). The 2I check (`icosian.py`): the 120 icosians map to 30 points of S² with exactly 4 per fibre, and pairwise inner products take 9 values {0, ±½, ±(√5±1)/4, ±1} (RECHECKED-OK).
- Status: sector routing PARKED (D72, 24 Oct); kept-fibre map READY but its language test (#2825, 5-arm equal-byte design) held and never run; in uor-r4 `hopf_metric.rs` is referenced only by the historical `native_geometric` code and the core facade; the integer crate has its own `UnitS3Q30::hopf_project` used only for state marked "TELEMETRY-ONLY STATE (does NOT affect model outputs…)" (`uor-r4-integer/src/model.rs:4023`, RECHECKED-OK).
- What went wrong: uniform occupancy is the opposite of what retrieval needs; the flagship idea (keep the fibre) was never tested in the form the vision states.
- Claims vs evidence: "#306 improved the router" — **contradicted** (#430); "the Hopf map runs in integers" — **partly** (a Q30 version exists, unused by model lines; the docs correct their own claim); "S³ → S²×S¹" (R4 naming, vision text, Casey's memory note) — **contradicted** as a global statement (S³ is not S²×S¹; the fibre phase is only locally defined), uor-r4 docs say so correctly.
- Lineage: L-ROUTING-02 → uor-r4 T2 router (#303–#502, Jul–Aug) → D72 split (24 Oct) → R4 `w_rotor` S³ state (L-ROUTING-27) and Hopf-MoE hash (L-ROUTING-29).
- Lesson: the Hopf fibration has been used as a binning, a telemetry and a hash, never as a tested computation; the cheapest decisive experiment (#2825) is still on the shelf.

<a id="L-ROUTING-19-full"></a>

#### L-ROUTING-19: Tropical (max,+) route composition

*Index row: [L-ROUTING-19](#L-ROUTING-19) · source: stage3/ledger-routing.md*

- What it is: uor-matmul `Trop<E>`: ⊗ = widening add, ⊕ = max, −∞ as pad and mask, argmax witness beside each value (`gemm_selected`, smallest-index ties); no depth growth in the accumulator. In R4 (#626): multi-hop route composition over the compiled forward-transition graph.
- Evidence (RECHECKED-OK, `archive/history/github-archive-2026-10-15/markdown/0626-*.md:89-95`): 5,000 held-out: NULL (root) 8.5701 bits/token, top-1 0.0620 (reproduces #457 floor); 1-hop 14.5113 / 0.0044; 2-hop 14.5171 / 0.0044; deranged 16.9093 / 0.0044; gate (+0.02 top-1) failed; "both tropical arms fall ~5.9 bits BELOW the unigram floor".
- Status: dormant in R4 (12 Aug); live in uor-matmul.
- What went wrong: the semiring worked; the transition graph it composed carried no token signal (its offset was token-independent and argmax-neutral, stated in `tropical_2hop_626.rs`).
- Claims vs evidence: "where a transformer's selection lives once the softmax is gone" (README) — **supported** as mathematics (max = β→∞ limit of log-sum-exp), **contradicted** as a routing result on this graph.
- Lineage: uor-matmul (Jul) → R4 #621/#622 adoption (11–12 Aug) → #626 negative; related to f1's ℝ_max Kleene-star "characteristic-1 content address" (uor-core-18).
- Lesson: a correct operator applied to a graph with no signal returns no signal; qualify the graph before the operator.

<a id="L-ROUTING-20-full"></a>

#### L-ROUTING-20: Causal S³ least-cost path attention over 2I, prime-route attention (ADR-0003, #958), golden radial bridge

*Index row: [L-ROUTING-20](#L-ROUTING-20) · source: stage3/ledger-routing.md*

- What it is: P(k+1) = P(k)∘route(x_k) in 2I; query Q_t(c) = P(t)∘route(c); cost(c) = min over retained prefixes K of (exact S³ angular shell of K⁻¹Q, lease age); nine H4 shells; equal minima abstain (#969). ADR-0003: fixed zeta prime routes, semiprime experts, n-let keys, gcd admission, S³ state with Hopf observation, least-integer-energy choice. Golden bridge R_φ(z) = φ·E(z): direction (angle, prime direction, Hopf sector) unchanged, only the radial shell moves; in ℤ[φ], (a,b)·φ = (b, a+b), one add.
- Evidence (DOC-CLAIM / VERIFIED-LOG per archive records): #969 matched histories `aa bb dd qq` vs `bb aa dd qq` decode differently, byte-identical replay; every transfer beyond fixture 0/6 (#970, #983); placement 8.37% < order-shuffled 8.38%; #958 RETAIN_STORAGE_RECALL_ONLY; #951 mixer 4.44% real-vs-permuted vs a 5% gate; golden bridge "no language result"; per-token costs: zeta step 2J table reads, gcd admission ≤ ~244 shift-subtract steps for an 8-prime 122-bit key, Hopf observation 8 products + ~5 adds, shell step 1 add.
- Status: superseded (28 Aug, 28 Oct re-read): "Measured as a router, it is negative."
- What went wrong: no compiler from prompt to address and no decoder from address to token, so the stack could not be evaluated generatively; placement on 2I was identity-derived (byte leaf `prime % 120`).
- Claims vs evidence: "R4/S³ causal attention" — **supported** on 2-unit fixtures, **contradicted** for transfer; golden bridge as route — **unsupported** (pipeline-map: "a level or scale, not a route").
- Lineage: prime-router's (unimplemented) least-geodesic search → #969 (Aug) → ADR-0003 → re-read 28 Oct at Casey's request ("the archived hopf golden ratio complex - riemannian bridge") → R4's 2I/H4 experts (L-ROUTING-27).
- Lesson: an exact geometric address is only half of a router; without a learned or compiled map from input to address, it routes fixtures.

<a id="L-ROUTING-21-full"></a>

#### L-ROUTING-21: Prime-zeta codebook (P8) and zeta-ring / routed-zero probes

*Index row: [L-ROUTING-21](#L-ROUTING-21) · source: stage3/ledger-routing.md*

- What it is: token i → p_{i+1} (p_4096 = 38,873, RECHECKED-OK by my own sieve); θ_k(p) = γ_k ln p mod 2π over 512 ordinates; 4 phasors per 8-D block → ℂ⁴ → two ℝ⁴ spinors (`PhaseQ29`, `UnitS3Q30`) → nearest of 16 roots of one E8 orbit; writer cell = (root of block 0, root of last block), 16×16 = 256 cells, 16-per-cell quota, uniqueness pass (4,096 distinct). Float allowed by the D32 "zeta exception". R4L probes: ring routing by least circular energy, routed-zero reads, e-means shortlists.
- Where: uor-r4 `crates/uor-r4-discrete/src/prime_zeta.rs`, `docs/mechanisms/prime-zeta-codebook.md`, `docs/labs/r-prime-zeta-vs-nulls/README.md`; R4 `src/engine/codebook.ts` (TS port used by R4's browser D11/D85 engines); lexlean-r4 spec only.
- Evidence (RECHECKED-OK, lab README §5): zero-update admission at K = 8 (14,287-row DEV, 3,847 P_succ rows): P8 127 (427 full), Q0–Q2 178/184/126, R0–R2 183/188/96; paired b/c vs Q0 122/173 loss, Q1 122/179 loss, Q2 122/121 tie, R0 119/175 loss, R1 125/186 loss, R2 125/94 win; "P8 sits near chance" (chance ≈ 120); overlap of admitted rows at the level expected under independence. R4L: ring routing 0.988/0.923/0.725 at K = 500/2,000/8,000 vs bijection control 0.042/0.013/0.004, routed-zero read 1.000 vs permuted 0.000 — with the routing planted; "zeros buy resolution, not meaning" (r4labs-19, DOC-CLAIM).
- Status: constructor ACTIVE in uor-r4; configuration negative (D22); Casey 16 Nov: "Our archive is wrong - zeta ring does work"; the fair ring-adjacency test (random-bijection control) is specified (OMEE `ZETA-RING-REEVALUATION-2026-11-16.md`), not built. `PhaseQ29` "round-trips through f64 and does not close modularly … a real defect".
- What went wrong: the review had measured zeta codes negative on 25 Sep; the codebook was re-tested at cost in Oct (INF from dates); P8 is near chance because the phases are identity codes.
- Claims vs evidence: "prime addresses, zeta phases" as a semantic substrate (charter line) — **contradicted** at zero updates; "zeta ring does work" — **untested** fairly; "primes give exact, collision-free addressing when uniquely assigned" — **supported** (R4L).
- Lineage: L-ROUTING-12 → m1-prime-zeta construction (14 Oct) → claude-112 (25 Oct) → R4 `codebook.ts` (Dec).
- Lesson: injectivity is the only property the codebook provably needs; a quota-matched random injective code is the null every "meaningful code" must beat.

<a id="L-ROUTING-22-full"></a>

#### L-ROUTING-22: Address cells (A8) and the admission head (product address)

*Index row: [L-ROUTING-22](#L-ROUTING-22) · source: stage3/ledger-routing.md*

- What it is: cell c(t) = (ρ_first(t), ρ_last(t)) ∈ 16×16; the read vector q is scored by L1 distance of its first and last blocks to the cell's roots; admit the K = 8 nearest occupied cells, rank tokens inside by L1, ties to lowest id. A8: host-side greedy placement minimising Σ count(s→t)·L1(cell(s), c) under a 16-per-cell quota, from TRAIN bigrams. Proof in the doc: top-1 ≤ top-8 ≤ N_admitted.
- Evidence (DOC-CLAIM): rung 0's top-1 bar 1,941 was "arithmetically unreachable" because only 1,920 targets were admitted; A8 raised starting admission 127 → 1,351; Relation dose 1,351 → 551 at Q1; both October attention runs ended `Q1_STOP_FOR_DIAGNOSIS` with admission collapse in treatment and control alike.
- Status: ACTIVE in uor-r4 (M1); R4's `codebook.ts` ports the 16×16 CSR admission writer.
- What went wrong: the softmax-replacement head caps recall structurally; learning reshuffled cells and lost admission; "No run has had admission intact and then succeeded or failed at ranking". A8's geometry is a quota'd grid filled by a bigram statistic (INF).
- Claims vs evidence: "admission is a cheap exact replacement for a full softmax" — **partly** (exact and cheap, but it bounded every M1 metric); "geometric placement" — **unsupported** (placement is count-driven).
- Lineage: prime-zeta cells (Oct) → A8 (19 Oct) → M1 close (D11 `UORLUT01`) → R4 TS port.
- Lesson: a routed output head must be audited for reachability (can the target be admitted at all?) before its ranking is judged.

<a id="L-ROUTING-23-full"></a>

#### L-ROUTING-23: Advertised content cells, probe addressing, routed nearest-neighbour readout

*Index row: [L-ROUTING-23](#L-ROUTING-23) · source: stage3/ledger-routing.md*

- What it is: memory in cells that publish an advertisement (centroid); a query ranks cells by ⟨q,c⟩ − ‖c‖²/2 (≡ nearest centroid, since ‖q−c‖² = ‖q‖² − 2(⟨q,c⟩ − ‖c‖²/2), RECHECKED-OK) and scores only keys in the top cells (sandbox exp2, Casey's "OSPF-like routing where locations advertise their data"). Probe addressing in the served reader: 8,192 rows in 256 cells, visit the 8 best cells (≤ 512 candidates). R4 v2/v3 "E8 CSR cell readout": Top-2 of 256 cells with cell = tok/16.
- Evidence: exp2 at 16,384 keys: 256-cell index admits ≥ 99.8% of targets while scoring 1.2% of keys; ⟨q,c⟩ alone finds the right cell 19.5%, with the norm term 98.2%; storage-order chunks ≤ 55%; limit "needs queries that are near-copies of their keys" (DOC-CLAIM). Probes = 8 at full budget: served top-1 6.0 → 17.2% (dense 18.1%), recall 14.1 → 93.1%, 2,560 vs 8,192 comparisons (uor-r4-labs-03; r4labs-21 93.6%/16.1%). R4 v3 E8 cell hit 15.7% ("17% E8 cell-routing bottleneck"), replaced in UORL v4 by exact argmax over 4,096 rows (VERIFIED-LOG per Stage 1). D5 addressing contest: h4-rht recall@1 0.9696 vs k-means-120 0.9813, NOT QUALIFIED, "confounded by magnitude" (no gain channel).
- Status: probe addressing live in R4L/uor-r4 reader; advertisements never integrated; R4's cell readout abandoned.
- What went wrong: the probe line hid three silent no-ops (eval built its own spec from a constant; `--writer-address kernel` parsed, logged and ignored); R4's fixed tok/16 cells were not content cells at all (INF).
- Claims vs evidence: "sublinear content access without a learned MoE" — **supported** for near-copy queries (sandbox) and for probe readout (≈3× fewer comparisons at ~1 pt top-1 loss); "fixed H4 codes address as well as k-means" — **contradicted** narrowly (and confounded).
- Lineage: L-ROUTING-07 → sandbox exp2 (26–27 Sep) → probe addressing (Nov) → R4 full-vocab readout.
- Lesson: this is the routing result that worked: content-derived cells plus the norm term plus several probes. It is k-means/IVF retrieval, and that is fine.

<a id="L-ROUTING-24-full"></a>

#### L-ROUTING-24: SpiralCore BFS routes, route read, six-prime chart, FBS one gather per block, learned FBS routing

*Index row: [L-ROUTING-24](#L-ROUTING-24) · source: stage3/ledger-routing.md*

- What it is: 15 bivector generators B (signed permutations of ℝ⁸, B² = −I, so B³ = B⁻¹) act on the 16 roots of one E8 orbit through 64 signed operator states; BFS gives the shortest generator history between two roots, inverse = reversed history with each step cubed; cross-orbit routes are rejected. Route read: per 8-D block, a learned a_ℓ ∈ G picks port c_ℓ = argmin_p (‖a_ℓq − r_p‖₁, Ham, p) down a ternary binder tree, composing BFS root-to-root actions. FBS: each output block gathers one stored block and moves it along exact E8 steps. Six-prime chart: generators ↔ primes {5,7,11,13,17,19}, bivectors ↔ the 15 semiprimes (edges of K₆).
- Evidence: route 0→86→1 two hops, 0→4 "ROUTE REJECTED" (browser witness, 9 Oct); route read "20 proposals in 16,404 updates"; learned routing "loses to frozen random routing on paired float top-1 in all 8 comparisons" and `G-Fbs-ExportGap` FAIL (26 Oct); trained arms moved by up to 2,212 top-1 rows between two byte-identical builds (nondeterminism); `CHART_TRANSPORT_STATUS = "NOT_ESTABLISHED"` (spiralcore_operator.rs:32).
- Status: BFS routes live as transport in the FBS trunk; route read spec'd in LexLean, never executed in the served product; six-prime chart metadata.
- What went wrong: within the anchor orbit max BFS depth is 2, so a route carries ≤ ~log₂(16·64) = 10 bits per stage (INF); one gathered atom per output block versus an all-input mix was never compared (SC `docs/mechanisms/spiralcore-fbs.md`); hard routing turns a last-bit float difference into a different trajectory. The prime↔bivector match is a set correspondence ("Half-turns do not compose like bivectors").
- Claims vs evidence: "spiralcore preserves the e8 geometry through transport" (D32) — **supported** (isometries); "learned geometric routing helps" — **contradicted** (8/8 losses to random); "R4 is a prime router" via the six-prime chart — **unsupported** (labels only).
- Lineage: SpiralCore v63–v69 (external, Sep) → R4 adoption 12 Oct (#2279) → FBS trunk backbone (29 Oct) → LexLean R4-07.
- Lesson: an exact group action is a fine transport; it is not a router until something chooses the path from content, and here random choice did as well.

<a id="L-ROUTING-25-full"></a>

#### L-ROUTING-25: Pair experts and pair rows addressed by prime products

*Index row: [L-ROUTING-25](#L-ROUTING-25) · source: stage3/ledger-routing.md*

- What it is: pair rows: 187,413 rows of 256 i16 at 2⁻¹², one per unordered token pair seen in ≥ 2 TRAIN user turns, addressed by p_a·p_b; summed into the layer-0 residual while a turn is open. The address must fit 31 bits: p_4096·p_4095 = 38,873·38,867 = 1,510,876,891 < 2³¹ (RECHECKED-OK, `uor-r4-integer/src/fbs_pair_rows.rs:67-80`). Pair experts: TRAIN counts check a served reply and answer in its place.
- Evidence (VERIFIED-LOG per Stage 1): pair experts 137 → 170 good replies of 239 (+35, bar +15); pair rows served exact 423 → 524 (seed 2), 409 → 516 (seed 3), served picks equal the trainer's at 253,277 / 253,277; artefact 19.3 → 116.1 MB; dropping the rows makes the model worse than one trained without them (322/316); "Capital: 0 and 1 of 34".
- Status: superseded (not carried into D85/V4); precursor of TRUNK-SPEC corpus rows.
- What went wrong: the gain is memorisation of TRAIN pairs ("a reply served that way is a stored TRAIN reply"; "mostly the turn's own words"); facts did not transfer.
- Claims vs evidence: "prime-product addressing inside the model" — **supported** (the clearest in-repo use); "it generalises" — **contradicted**.
- Lineage: L-ROUTING-13 → pair rows (Nov) → computed-address rows (L-ROUTING-26).
- Lesson: p_a·p_b is an order-free injective pair hash (any pairing function would do); its value here is exactness and order-invariance, not number theory.

<a id="L-ROUTING-26-full"></a>

#### L-ROUTING-26: Exact memories reached by a key (gcd sieve, turn memory, pointer key, Cl(0,6) slot address, computed-address rows)

*Index row: [L-ROUTING-26](#L-ROUTING-26) · source: stage3/ledger-routing.md*

- What it is: clause address A_c = ∏_{p∈S_c} p, admit iff gcd(q, A_c) > 1 by sorted merge, rank by shared primes, recency, ordered pairs; exact turn memory (26,450 keys of 8 ids, one hash lookup per token); pointer key (softmax copy mixture with gcd/n-let admission); Cl(0,6) slot address (15 role axes, exact unbinding, 64-bit sign-code shortlist, typed abstention); TRUNK-SPEC rows addressed by exact codes of the last 2/3/4 token ids, session rows by longest earlier match, state rows by sign bits of the rotor state.
- Evidence (DOC-CLAIM / VERIFIED-LOG per Stage 1): object-store oracle with the true address 40/40, 20/20, 20/20 abstention vs no-memory 0/80; sieve formed the right query on 60/80 but recovered 20; Stage-0 free-running exact-hint recovery 0/40; turn memory supplies the facts (377–441 vs 171–211 of 2,218 without); formed slot address answers unseen recombinations 40/40 vs pair table 0/40 but learned vocabulary 0/40 on held-out wording; rows model 0/8 everyday prompts; "six layers on the 2²² context-row table lose to no layers at all".
- Status: trained forms PARKED; exact stores live in serving (`dialogue_memory.rs`: "exact lexical sieve, not a learned reader"); 6 Dec stop order "no model training until the read mechanism works in-model".
- What went wrong: "every address the model had to learn failed; every address that was given worked" (TRUNK-SPEC); "the parse is doing the work the model cannot yet learn".
- Claims vs evidence: "exact memory solves recall" — **supported** given the address; "the model forms addresses" — **contradicted** in every test.
- Lineage: prime-router sentence keys → #1559/#1607 sieve → object store (D19) → turn memory → R4L slot memory (Nov) → TRUNK-SPEC (6 Dec).
- Lesson: the bottleneck of the whole routing programme, stated by its own authors: address formation, not address lookup.

<a id="L-ROUTING-27-full"></a>

#### L-ROUTING-27: R4 H4 "120-icosian" Top-2 router (hash, then learned ternary in v8) and the frozen rotor

*Index row: [L-ROUTING-27](#L-ROUTING-27) · source: stage3/ledger-routing.md*

- What it is: 120 two-bit ternary experts plus a shared expert, top-2 with Q15 weights w₀ ∈ [16384, 28672]. Router v2–v7 (`route_h4_icosian_top2`, `uor-r4-native/crates/uor-r4-core/src/lib.rs`, RECHECKED-OK): dom = argmax_i |q_i| of the block's S³ state, sign_bits = signs of q, idx₀ = (30·dom + (sign_bits ⊕ (shell & 15)) + frame) mod 120, idx₁ = idx₀ + 1 + ((7·frame + shell) mod 119). The comment says "Project onto the 24 Hurwitz units + 96 golden-ratio icosians"; no icosian is computed. Without the frame term only 64 of 120 primary experts are reachable (4 axes × 16 sign patterns; my count). v8 (`route_h4_learned`, `model.rs:453-486`, RECHECKED-OK): score_e = (W_gate,e · x_INT4)·s_e >> 8 + bias_e, top-2, w₀ = 16384 + 14336·min(Δ,1024)/1024, "eliminating position-scrambled routing". The S³ state comes from w_rotor: initialised `next_i16(64)` (`model.rs:557`), read in the forward kernel, with no shadow, moments or AdamW update anywhere (gate1.rs has `w_conv_shadow/_m/_v`, nothing for w_rotor; 0 hits for rotor gradients) (RECHECKED-OK).
- Evidence: "H4 alive experts/120" 118.2–120 throughout (VERIFIED-LOG per Stage 1) measures use, not usefulness.
- Status: hash router superseded by the learned router in UORL v8 (R4@7252cc3); rotor still untrained.
- What went wrong: routing by an untrained geometric hash of the token history (the frame counter increments every token), admitted by the v8 comment.
- Claims vs evidence: "H4 icosian routing" — **contradicted** (an octant/axis hash); "Hopf-geometric state drives routing" — **partly** (v2–v7 only, and the geometry is a frozen random projection).
- Lineage: uor-r4 2I codebooks and lanes (Sep–Nov) → R4 v2–v7 (Dec) → v8 learned ternary gate: the programme's first learned gate since INC-0171's untrained one.
- Lesson: the R4 line ended where the March line should have started: a trained gate. The geometric part (rotor) is still untrained and unablated.

<a id="L-ROUTING-28-full"></a>

#### L-ROUTING-28: R4 exact Clifford object store recall and R4's `uor://` labels

*Index row: [L-ROUTING-28](#L-ROUTING-28) · source: stage3/ledger-routing.md*

- What it is: a hash table (key → next token, speaker); key = SplitMix64 over carrier bit-planes + S³ state + Cl(0,6) frame + token id; exact same-speaker match adds +2048 to the recalled token's logit. R4's TS fact store mints "canonical UOR addresses" `uor://r4/cl06/f{frame}/e8/r{root}/cell/0x{cell}/{digest}` where frame = h₁ & 63, root = (h₁ >> 6) & 15, cell = (h₂ >> 8) & 255 from two 32-bit FNV/Murmur-style mixes of the text (`src/engine/reads.ts:380-399`, RECHECKED-OK); `kappaDigest` is a label string (`kappa:live{idx}`).
- Evidence: Rung 1 recall 100% at 64…4,096 tokens, 0 cross-speaker leaks, store-off 0% (VERIFIED-LOG per Stage 1).
- Status: live.
- What went wrong: Rung 1 measures the hash table, not the network (100% even for 20-step smoke models); the "collision-free" UOR address (`sovereignModel.ts:138`) is a 64-bit non-cryptographic hash of text, not a uor-addr κ.
- Claims vs evidence: "collision-free canonical UOR addresses" — **contradicted**; "exact long-context recall" — **supported** as a lookup.
- Lineage: uor-r4 object store and slot memory → R4 Rung 1 (Dec).
- Lesson: name a UOR address only when it is a κ-label over a canonical form; otherwise call it a hash.

<a id="L-ROUTING-29-full"></a>

#### L-ROUTING-29: Hopf-MoE golden-ratio S³ router bias

*Index row: [L-ROUTING-29](#L-ROUTING-29) · source: stage3/ledger-routing.md*

- What it is: `hopf_quat` (`uor-r4-hopf-train/src/model.rs:29-50`, RECHECKED-OK): tok = id & 4095; η = (π/2)·frac(0.618…·tok + pos/32), ξ₁ = 2π·frac(0.382…·tok + 0.078125·pos), ξ₂ = 2π·frac(0.236…·tok + pos/8); q = (cos η cos ξ₁, cos η sin ξ₁, sin η cos ξ₂, sin η sin ξ₂) (Hopf-torus coordinates of S³; 0.382 = φ⁻², 0.236 = φ⁻³). Router logits = x·W_routerᵀ + q·W_hopfᵀ, W_hopf ∈ ℝ^{E×4} learned; Tsallis-16 over all experts and over the top-k (`:153-163`). 16L×768, 24 experts top-2, ternary experts, vocab 49,152.
- Evidence: parity gates G1–G3 pass (8 Dec) with planted defects; 403.0 M params; probe ce 10.89 vs ln 49,152 = 10.80; reference bugs B1 (trained on prompts only)…B6; no held-out result (DOC-CLAIM).
- Status: live (training on wick, Dec 2026); serving consumer is in Casey-allard/R4, not in uor-r4.
- What went wrong: q is a fixed function of (id mod 4096, pos): 12 token ids share each hash (49,152/4,096); the only learned geometric parameter is a 4-column linear map; the Hopf map π: S³ → S² is never applied (INF from code).
- Claims vs evidence: "Hopf routing" — **partly** (a fixed positional/token feature on S³ added to a learned router); "Hopf vs permuted router" — **untested** (the control INC-0171 lacked is still missing).
- Lineage: INC-0171 (Mar) → R4 v8 learned router (Dec) → this. Casey (8 Dec): earlier pure-geometric attempts lacked parameter capacity.
- Lesson: the learned router does the routing; to credit the S³ term, train once with q shuffled across tokens.

<a id="L-ROUTING-30-full"></a>

#### L-ROUTING-30: κ-labels / UOR-ADDR content addressing

*Index row: [L-ROUTING-30](#L-ROUTING-30) · source: stage3/ledger-routing.md*

- What it is: κ(x) = H(canon_F(x)), canon_F a published canonical form (JCS+NFC JSON, deterministic CBOR, S-expressions, XML-C14N subset, ASN.1 DER, UOR ring elements, code-module AST, safetensors/GGUF/ONNX Merkle skeletons), H one of blake3 / sha256 / sha3-256 / keccak256 / sha512; label `<alg>:<hex>`; each `address()` runs a PrismModel and returns a replayable witness. Composition (ADR-061): G2 = lex-min concatenation, F4 = complement lex-min, E6 = first byte mod 9 tag, E7 = S₄-orbit lex-min, E8 = identity (byte-level normal forms; the Lie names are labels).
- Evidence: 361 tests, 19,074 NFC vectors × 5 identities (DOC-CLAIM); Lean package builds nothing in CI and `lake build UorAddr` fails (VERIFICATION.md:253-256); BLAKE3 canonical since 0.4.0 (17 Nov).
- Status: live (v0.4.0 on crates.io/npm/PyPI). uor-r4 uses v0.2.0 (`address_blake3` for R4G1/TLA artefacts, `json::address` = SHA-256 in 0.2.0); Casey-allard/R4 uses none.
- What went wrong: four hash identities for one artefact family (BLAKE3 κ, SHA-256 manifest κ in uor-matmul and Prism id, BLAKE2b-96 UOROBJ01 ids, FNV-1a unit address), plus two canonical-JSON orderings in stitch; a weight file cannot be checked end to end without re-hashing (INF).
- Claims vs evidence: "the same 71-byte κ-label byte-for-byte across all bindings" — **supported** (DOC-CLAIM, tests); "Lean-verified" — **unsupported** today; E8/F4/G2 composition as Lie structure — **unsupported** (naming only).
- Lineage: uor-addr (12 May) → prime-router attestation (23 May) → uor-r4 κ pins → stitch/containers/mvm/Prism id (Aug–Nov) → BLAKE3 unification (Nov).
- Lesson: this is the addressing layer that is real, tested and shared. "Prime" identities duplicate it; R4 should use it rather than re-invent it.

<a id="L-ROUTING-31-full"></a>

#### L-ROUTING-31: Object stores and κ-addressed state and weights ("routing to memory")

*Index row: [L-ROUTING-31](#L-ROUTING-31) · source: stage3/ledger-routing.md*

- What it is: UOROBJ01 (32-byte atoms in a ternary Merkle tree, BLAKE2b-96 node ids, base-3 frontier, manifest with whole-object SHA-256, range reads, peer protocol); SpiralCore object-v1 (ObjectId = SHA-256 of tag ‖ len ‖ bytes, ten codecs, ≤ 64 KiB frames); UOR Containers (DAG-CBOR blocks, 262,144-byte payloads, CID chains); κ-prefix KV reuse (save the KV cache of a prompt prefix keyed by κ(model ‖ prefix ids), load the longest saved prefix); κ-addressed weight streaming (16 blocks at a time into a 128-block ring); κ-memo (skip a node whose input labels are held).
- Evidence: κ-prefix restore first token 59.3 s → 1.29 s Chromium (46×), 720.6 s → 24.6 s Firefox on a ~1,500-token prefix (Hologram `docs/Q-COMPUTE.md:125-140`, VERIFIED-LOG per Stage 1); κ-memo 8-op chain 584 µs → 150 ns (DOC-CLAIM); UOROBJ01 138 tests, independent review "PROCEED TO PROTOTYPE"; object-v1 240 exact publications, 120 reboot readbacks (VERIFIED-LOG per Stage 1). UOROBJ01 is wired into no model (README: "No model integration … follows"; #2873 open).
- Status: live (stores and protocols); not in any model's computation path.
- What went wrong: identity schemes differ (object-v1 SHA-256, UOROBJ01 BLAKE2b-96, Containers BLAKE3); UOROBJ01 "does not authenticate peers".
- Claims vs evidence: "Data is location" (archived programme §1) — **supported** for artefacts and state; **untested** as model memory; the κ-prefix win — **supported** (largest measured latency win in the ecosystem).
- Lineage: uor-r4 D19 (Oct) → extracted to SpiralCore (28 Oct) → Hologram/Containers (Dec).
- Lesson: content addressing pays off at the system level (cache, dedup, verified transport) long before it pays off inside a model.

<a id="L-ROUTING-32-full"></a>

#### L-ROUTING-32: PrismModel / `run_route` certified routes and uor-r4's router axis

*Index row: [L-ROUTING-32](#L-ROUTING-32) · source: stage3/ledger-routing.md*

- What it is: a `Route` is a const term arena; `PrismModel::forward` = `run_route` (6 preflight checks, 7 reduction stages) returning a sealed `Grounded<Output>` and a trace that `verify_trace` replays. uor-r4: `uor-r4-router` `R4Axis` PrismModel (640-byte input, 28-byte output) behind the non-default `legacy-engine` feature; `uor-r4-wasm-router/src/tless_uor.rs` `UorTlessModel: PrismModel` with an op census that has no multiply field.
- Evidence: `verify_trace` is called only in the test `grounded_mints_and_replays` (`tless_uor.rs:1869-1882`, RECHECKED-OK); default workspace members are the historical line (`Cargo.toml:41-48`, RECHECKED-OK); no current model line (M1, stack, V4, D97, Hopf-MoE) mints certificates.
- Status: historical in uor-r4; live in uor-framework.
- Claims vs evidence: "the certified routing layer of the served artifact" (survey 03) — **contradicted** (legacy and test only).
- Lineage: uor-framework ADR-018/060 → uor-r4 #618 (one type identity) → retired with #2345.
- Lesson: a certificate certifies that a declared route ran, which is valuable for provenance and says nothing about prediction quality.

<a id="L-ROUTING-33-full"></a>

#### L-ROUTING-33: Product-level routers (Prism R4 route policy, semantic router, intent router, provider routing)

*Index row: [L-ROUTING-33](#L-ROUTING-33) · source: stage3/ledger-routing.md*

- What it is: Foundry `PrismR4.lex.tex` (FA-87): R4Request {mode, engine, weights, route, boundary} → {answer, receipt, ask, refuse} by 11 first-match rules, 7 invariants proved; `forge:route` semantic router with integer activations (exact concept 1,000; direct intent 32,001) and confidence fixed at zero, "an explicit-relation, R4-compatible adaptation, not an imported learned R4 implementation"; verdant `coded_gemm` intent router; Hologram's provider routing (local wllama vs Featherless).
- Evidence: VERIFIED-CODE (policies); intent router UNVERIFIED (no quality numbers).
- Status: live.
- Claims vs evidence: these route requests between engines, not tokens inside a model — **supported** as policy; they are the only adoptions of "R4 routing" outside the R4 repos, and they adopt the word, not the mechanism.
- Lesson: in the shipped ecosystem "R4 router" already means "the policy that decides which engine and which weights answer"; the thesis should name that meaning explicitly.

<a id="L-ROUTING-34-full"></a>

#### L-ROUTING-34: Riemannian-complex tangent transport and the naming of "R4"

*Index row: [L-ROUTING-34](#L-ROUTING-34) · source: stage3/ledger-routing.md*

- What it is: states in TₓM ⊗ ℂ, 𝒰(z) = W_r z + i W_i z anchored at "2i", x_{t+1} = exp_{x_t}(Re 𝒰(z_t)), proposed (May 2026) after the static-Hopf null: "This falsification of static Hopf routing necessitated the formulation of a completely different routing paradigm". "R4" first means ℝ⁴ ≅ ℂ² in the 16 Feb 2026 "spinning-top" prime embedding (`conjecture_r4_candidate.py`); the "Riemannian" reading is retrospective (10 Apr: "What if we promoted them to riemannian through the 2i complex plane? That's the idea my router is based on").
- Evidence: none (proposal); 31 Jul audit found an unstructured `R4Vector` in the router and the structured ℍ ≅ ℝ⁴ with Spin(4) unused in `cd_space.rs`.
- Status: proposed; never built.
- What went wrong: with learned W_r, W_i this is a complex linear layer plus an exponential map, i.e. it reintroduces the matmul the charter later bans (INF); names arrived before structures (s2-origin §6.4).
- Claims vs evidence: "R4 = Riemannian 4" — **unsupported** historically (it is ℝ⁴); the tangent-transport router — **untested**.
- Lesson: keep the name ℝ⁴ ≅ ℍ ≅ ℂ² (exact and useful) and drop the metaphors that no code implements.

<a id="L-ROUTING-35-full"></a>

#### L-ROUTING-35: Gain–shape factorisation x = r·u ∈ ℝ₊ × S³ — one object as quantizer, address and key

*Index row: [L-ROUTING-35](#L-ROUTING-35) · source: stage3/ledger-routing.md*

- What it is: every nonzero x ∈ ℝ⁴ ≅ ℍ is r·u with u ∈ S³ ≅ SU(2); quantize r and u separately (u on the 600-cell = 2I, 24-cell, or E8 = H4 ⊕ φH4). For a 4-block, PolarQuant's angles are Hopf coordinates. The 25 Sep review's synthesis: the same (r, u) played four roles: compression (keep r, quantize u), address ((shell, sector) = (quantized r, quantized u)), key, and the missing one, dynamics (r = decay, u = rotation, the quaternion analogue of λ = r·e^{iθ}).
- Evidence (DOC-CLAIM, sandbox measured): 4-D gain–shape with H4 codes vs TurboQuant-MSE +0.19…+0.93 dB at 1.5–4 bits/dim; D4 +0.6–0.7 dB; E8 +0.85–1.22 dB; dropping the radius inside a 4-block costs 2–4 dB; integer ℤ[φ] LUT scorer matched float (recall@10 0.483 vs 0.482); quantizing the query costs ~0.12 recall@10. Premise correction: TurboQuant/PolarQuant/QJL do not discard the radius; prior art HQMQ (arXiv 2605.27646).
- Status: never integrated as designed; later contests dropped the gain channel (D5 "confounded by magnitude"; B3 E8P kill by 4.89 nats).
- Claims vs evidence: "Hopf/SH is the data structure that enables nanoquantization" — **partly**: the factorisation is sound with ~1 dB over scalar, low novelty, and 4-D is a weak block size; the address role (sector = quantized u) is the same object as L-ROUTING-02 and inherits its null; "angular non-uniformity can be exploited" (AMR's surviving thesis, early-routing-23) — **supported** as the link between routing and quantization.
- Lineage: Casey's founding phrase "like TurboQuant, but preserve the radial direction, in 4-D" → AMR (Mar) → review (25 Sep) → contests without gain (28–29 Sep) → R4 S³ rotor without gain (Dec; open question below).
- Lesson: the routing and quantization stories are one story: a sector is a quantized direction. Keep the gain, quantize the shape, and judge the address by what a quantizer would judge it by (distortion at a bit budget), not by occupancy.

### Theme READ

<a id="L-READ-01-full"></a>

#### L-READ-01: #1014/#1017 R4-block softmax float transformer (teacher / reference)

*Index row: [L-READ-01](#L-READ-01) · source: stage3/ledger-read.md*

- Aliases: R4-softmax, "R4/Spin transported ordinary dot-product/stable-softmax attention", D8 rung-0 reference, parked teacher.
- What it is: llama2.c-style causal LM, d=288, 6L×6H, head 48 = 12 quaternion ("R4") blocks, RoPE, ctx 256, vocab 4,096, 7,155,360 params; ordinary `softmax(QKᵀ/√d)V` with heads split into ℍ-blocks and H4 frame transport.
- Problem: show that attention is load-bearing and that R4 block structure costs nothing.
- Where: uor-r4@55cbc3b24 `archive/r4_softmax_end_to_end_attention_1014_raw.json`; `archive/geometric_intelligence_evaluation.md:209,1094`.
- Evidence: attention-off penalty 2.677393 nats (#1014, 30M tokens); sealed NLL 2.127 (#1014) and 1.572752 nats/token at 149,995,520 tokens (#1017) vs gate 1.50 (missed). Rung 0 (25 Sep): Candle port matched within 1.2×10⁻⁷ nats; KN5+cache 2.392 vs #1017 1.574. VERIFIED-LOG. **RECHECKED-OK** (raw JSON: `evidence_status: ATTENTION_ESTABLISHED_FULL_QUALITY_DOD_FAILED`, 7,155,360 params).
- Baseline: KN5, KN5+cache; attention-off ablation.
- Status: parked 1 Sep; revived 24 Sep as D8 teacher; banned as a trainer by D23/D25 (12 Oct); the class re-allowed by D97 (7 Dec).
- Why dropped: gate 1.50 missed; 8-h MPS ceiling; owner pivot to "native" (4 Sep); "do not establish … transformerlessness, multiplication-free or table-native execution".
- Depends on / feeds: L-READ-27 (its q/k blocks were to be snapped to the 600-cell); L-READ-25 (Hopf-MoE returns to the same class in Dec).
- What went wrong: the only learned attention the programme ever had that was load-bearing was parked for missing a quality gate, and "every existing compiler throws its attention away" (doc 12b): no path distilled its scores into integer addressing (KB §A.9).
- Claims vs evidence: "attention is load-bearing" — supported (2.68 nats). "R4 blocks are free" — supported only trivially (orthogonal transport gives parity by construction; inferred, LEDGER). "#1017 failed" — partly: failed an absolute 1.50 gate while beating KN5+cache by 0.82 nats.
- Lineage: llama2.c (Karpathy) → #1002–#1019 family (Aug) → D8 Rung 0 (24–25 Sep) → banned (12 Oct) → Tsallis-16 Hopf-MoE (Dec, L-READ-25) and D97 float training.
- Lesson: the programme had a working attention on 30 Aug and spent the next 99 days trying to re-derive what it had parked. Keep it as teacher; quantise its q/k (Rung 0.5) instead of replacing it.

<a id="L-READ-02-full"></a>

#### L-READ-02: Causal S³ least-cost path attention over the 2I codebook (#969), with its ancestors

*Index row: [L-READ-02](#L-READ-02) · source: stage3/ledger-read.md*

- Aliases: local geometric attention, T5; ancestors prime-router angular retrieval (Jul), geometric resonance retrieval, prime-route attention #958, G0/G1 mixer spikes #950/#951.
- What it is: path state P(k+1)=P(k)∘route(x_k) in 2I; query Q_t(c)=P(t)∘route(c); cost(c)=min over retained prefixes K of (exact S³ angular shell of K⁻¹Q, lease age), nine H4 shells coincident→antipodal; equal minima abstain. Ancestor: H←normalize(γH+(1−γ)S) with score = shared-prime count×100 + cosine.
- Where: uor-r4 `archive/local_geometric_attention_969.md`; `archive/prime_router_geometric_context_evidence.md`; `archive/debanding_audit_434.md:118`.
- Evidence: order-sensitive decode on 2-unit fixtures (`aa bb dd qq`→`rr ll` vs `ll rr`), byte-identical replay (VERIFIED-LOG); transfer beyond fixture 0/6 (#970, #983); document placement 8.37% < order-shuffled 8.38%. Ancestor: de-banding MRR 0.2348→0.8948; serving self-query at chance (0.4938 percentile) because query = routing vector, store = content vector. **RECHECKED-OK** ("lexical-to-H4 placement remains identity-derived" present in archive).
- Baseline: last-only, state-disabled; order-shuffled placement.
- Status: superseded 28 Aug (verdict PROCEED_TO_I1 despite 0/6 transfer).
- What went wrong: token→group placement is `token % 120`/identity, so the geometry computes order over labels with no learned semantics; the 100× lexical term hid a routing-vs-content category error for months.
- Claims vs evidence: "geometric attention without weights" — supported on fixtures only; "Hopf/angular retrieval selects content" — contradicted (#969: prime-router "did not implement a least-geodesic candidate search … Hopf values were recorded after selection").
- Lineage: prime-router (Jun–Jul) → uor-r4 archive #434–#502 → #958/#969 (Aug) → T6 (28 Aug) → native T9 (Sep) → stop-list item "fixed token→group placement" (24 Sep).
- Lesson: a group-valued path is a fine *state*; it is not a *read* until the token→group map is learned.

<a id="L-READ-03-full"></a>

#### L-READ-03: MQAR / Zoology benchmark and the D20 matched control

*Index row: [L-READ-03](#L-READ-03) · source: stage3/ledger-read.md*

- What it is: multi-query associative recall (Arora et al., Zoology): keys/values in context, later queries; the standard probe for whether a sequence mixer can do in-context lookup. D20: geometric read `rrarra` vs parameter/compute-matched ordinary attention C6, 3 seeds, rule fixed in advance.
- Where: uor-r4 `archive/labs/d20-run-2026-10-06/d20-run-report.md:13-16`; LEDGER §1.10.
- Evidence: stock Zoology cell reproduces released 99.17%, project data 12.01–98.52%; English binding 0/256 groups. D20: G 0.0073 / 0.9995 / 1.0000 (mean 0.6689, sd 0.573) vs C6 0.2529/0.2510/0.2563 → INCONCLUSIVE. **RECHECKED-OK.**
- Status: superseded (Zoology chain 4 Sep; D28 later banned matched-transformer comparisons).
- What went wrong: the geometric read can solve MQAR perfectly but 1 seed in 3 collapses — the signature of a hard-selection read with no full-support gradient (L-READ-21). The ban on controls removed the yardstick.
- Claims vs evidence: "geometric read solves MQAR" — partly (2/3 seeds). "No transformer control existed before D20" — supported (deepseek-d20 verdict TRUE).
- Lineage: Zoology (HazyResearch) → #1043–#1102 (Aug–Sep) → D20 (6 Oct) → D28 ban → MQAR never rerun on V4/Path A.
- Lesson: MQAR was the right instrument for exactly the capability that later failed (choose the asked value); it was dropped two months before the failure was diagnosed.

<a id="L-READ-04-full"></a>

#### L-READ-04: Integrated attention A1 (D7)

*Index row: [L-READ-04](#L-READ-04) · source: stage3/ledger-read.md*

- What it is: 4 lanes of 2I codes per position (27.6 bits), exact event tape, prefix-page admission by exact hash, energy ranking, sparse head; local losses; q/k trained only by CE toward the other side's hard argmax.
- Where: uor-r4 docs 12/12b (24 Sep), summarised KB §A.6.
- Evidence: 9.383 (C120) / 9.533 (2I) bits/token; correct source first 0/28; 64 admitted candidates collapse to one code; output `:::encherialencherial…`. DOC-CLAIM.
- Status: abandoned 24 Sep.
- What went wrong (doc 12 §3): R1 no gradient path from language loss into selection; R2 positive-only q↔k alignment has a constant global minimum (VQ index collapse); R3 admission key = ranking key ⇒ structural ties; R4 4.7×10⁴ token-visits vs ~10⁷–10⁹ needed for induction heads.
- Claims vs evidence: "integrated geometric attention" — contradicted (nothing learned to address).
- Lineage: T9 native model (Sep) → A1 (D7) → D8 ladder (24 Sep).
- Lesson: positive-only alignment without negatives collapses; this is Prop 5.1's twin (no push on wrong candidates), seen first here, 10 weeks before it was named.

<a id="L-READ-05-full"></a>

#### L-READ-05: KVAR overwrite memory and the native sparse read

*Index row: [L-READ-05](#L-READ-05) · source: stage3/ledger-read.md*

- What it is: synthetic keyed variable-lag retrieval with rebinding; gated token-addressed overwrite store; trained as an additive soft read, served as a hard select.
- Where: uor-r4 `archive/integration/kvar-recall-result-2026-09-24.md`; `docs/mechanisms/exact-memory.md`.
- Evidence: held-out 0.8235 / 0.7157 (two seeds); recurrence-only 0.0098, gate-only 0.0196; hand-written overwrite table 1.0000. Native sparse read (same day) "failed its ordinary-cache comparison". DOC-CLAIM, RECHECKED-OK (rows present in exact-memory page).
- Status: superseded (not in live serve path, KB §A.6).
- What went wrong: address hand-wired to token identity (doc 12b); train soft / serve hard mismatch (R0).
- Claims vs evidence: "KVAR 0.83" (exact-memory page) — partly: best of two seeds.
- Lesson: an exact table beat the learned store at 1.0000; the learned part added nothing the address did not already carry.

<a id="L-READ-06-full"></a>

#### L-READ-06: Exact relation memory AERM (D2 / M2 exact memory)

*Index row: [L-READ-06](#L-READ-06) · source: stage3/ledger-read.md*

- What it is: exact store of (entity, relation, value) with learned read triggers deciding when to read.
- Evidence: perfect in distribution; learned triggers fire 0/826 on held-out phrasing; margins 0.146/0.122/0.102 vs 0.30 gate (3 seeds); "scored 1.000 in distribution, then was marked FAIL because the margin gate missed against a strong control" (D12); STATUS M2 437/512 saved replies, 0/128 transfer. DOC-CLAIM.
- Status: held (M2), later PARKED (board `exact-memory`).
- Lesson: storage was never the problem; the trigger/key formed from new wording was (Prop 2.2 "no free paraphrase").

<a id="L-READ-07-full"></a>

#### L-READ-07: Addressed / product-key memory, pointer key and read binding (9–12 Oct)

*Index row: [L-READ-07](#L-READ-07) · source: stage3/ledger-read.md*

- What it is: (a) product-key memory (two sub-key halves, top-k product); (b) pointer key `p(v)=(1−g)softmax(z)_v+g Σ_{j:x_j=v} a_j` with prime gcd/n-let source admission; (c) read binding: aux loss `−log(max_h m_bound^(h)+10⁻⁶)` on teacher-marked bound positions.
- Where: R4L/uor-r4 labs `A/read-binding*`, `A/geometric-read-2026-10-11`; core pages exact-memory.md, pointer-key.
- Evidence: PKM 19/40 vs 27/40 brief; pointer hit 0.377→0.545, memory 19–23/40 vs bar 25 (control 22/40); pointer-gate v5 10/40→21/40 but open panel 43/232→28/232; read binding wrong-value 47→30 of 120 over 3 seeds (KEEP, on a softmax read); geometric read vs ablation 49→32; fused memory kernel result RETRACTED (kernel not in binary); exact sieve with true address 80/80 vs 0/80. DOC-CLAIM.
- Status: PARKED (D23 banned softmax; port to Flock/Relation never done).
- What went wrong: "the pointer used softmax and could not be served" (#2072); the learned pointer copied the most recent value (#1558) — a recency prior, not a question-conditioned choice.
- Lesson recorded at the time: "The mechanism is not the problem; the key and the write are." Slot key (entity prime × attribute prime) "never built".
- Lineage: Memory Layers at Scale/PKM (Lample 2019) → Oct labs → V4's 8-head PKM (L-READ-18).

<a id="L-READ-08-full"></a>

#### L-READ-08: Cell addressing — advertisement cells, probe addressing, A8 address cells

*Index row: [L-READ-08](#L-READ-08) · source: stage3/ledger-read.md*

- What it is: memory partitioned into cells each publishing a centroid; query ranks cells by `⟨q,c⟩ − ‖c‖²/2` (nearest centroid) and scores keys only in the top P cells (probes).
- Where: sandbox `exp2.md` §1 (26–27 Sep); uor-r4-labs `native_vector_writer` (`--writer-address`, probes=8); R4L d339ad644, 40e05ac53.
- Evidence: 16,384 keys, 256 cells: ≥99.8% admitted scoring 1.2% of keys; `⟨q,c⟩` alone 19.5%, norm-corrected 98.2%; limit "needs queries that are near-copies of their keys". Probes=8: served top-1 6.0→17.2% (dense 18.1%), recall 14.1→93.1%, 2,560 vs 8,192 comparisons. A8 admission 2.3%→12.0% with centroid address. DOC-CLAIM/VERIFIED-LOG.
- Status: probe addressing live upstream (readout); advertisement cells never integrated; A8 abandoned (L-READ-11).
- What went wrong: `--writer-address kernel` parsed, logged and ignored (byte-identical outputs) — silent no-op.
- Lesson: deterministic sublinear addressing works when query ≈ key (the "R4 as prime router" role is real for exact/near-exact keys); it does not create the paraphrase margin.

<a id="L-READ-09-full"></a>

#### L-READ-09: Softmax-free kernels — rank-weight table, Hamming rank, SoftSort

*Index row: [L-READ-09](#L-READ-09) · source: stage3/ledger-read.md*

- Evidence: rank read +0.040 BPB, Hamming rank +0.259 vs 0.01 bar (REJECT, 10 Oct); rank-weight table 0.017–0.26 BPB worse → "Softmax stays in serving" (10 Oct); SoftSort stopped by owner (5,315 tok/s, "not geometric enough and too costly"). D23 banned softmax two days later anyway. DOC-CLAIM.
- Status: abandoned.
- Claims vs evidence: "softmax can be replaced at ≤0.01 BPB" — contradicted on the project's own test, then mandated by rule.
- Lesson: the measured cost of removing softmax was known on 10 Oct; the ban (12 Oct) was a rule decision against the evidence, not a result.

<a id="L-READ-10-full"></a>

#### L-READ-10: Starling / murmuration read → discrete Flock, Route and Relation reads

*Index row: [L-READ-10](#L-READ-10) · source: stage3/ledger-read.md*

- What it is: float starling: tokens on the 120 vertices of the 600-cell; a query reads its vertex + 12 neighbours and keeps the nearest 7 (k-of-n, no softmax), icosian transport. Discrete (M1): ternary binder tree (cap 3⁵=243); Flock ranks nodes by `(d_L1(f_n,f_q), d_H, −last(n), n)`, keeps K≤8, transports `c_n=BFS[f_n→f_q](p_n)`, sums, snaps, ternary gate. Route: per-level learned signed permutation `a_ℓ∈G` (64 elements) picks a port by argmin L1/Hamming. Relation: Flock + reranker over 5 edge types, `r_i^(t)=r_i^(t−1)+Σ_e g[e,ℓ(i)]Σ_{j∈N_e(i)} s_j^(t−1)`.
- Where: uor-r4 `docs/mechanisms/{flock,route,relation}-read.md`; `discrete.cu` `flock_vector` l.125–269, `route_vector` l.41–79; lexlean-r4 `R4-07`, `R4-10` (Lean ports, 58 and 122 controls).
- Evidence: starling from scratch at chance ("hard selection gives unchosen keys no gradient"); surrogate softmax lifted recall to 0.141; light distillation from a softmax teacher, 2× longer: recall 0.780 on 5/5 seeds (KEEP, unequal budget). Route "20 proposals in 16,404 updates". Flock 25/25 controls, "its own value was never isolated". FBS Flock-g picks the asked fact 504/496/496/494 of 512 yet R_ask 0.000–0.023 vs 0.90 bar (claude-386). **RECHECKED-OK** for the Flock-g numbers (`one-model-end-to-end/claude-386/REPORT.md`); attribution DIFFERS from core-docs (claude-380) and session note (claude-387), see §5.
- Status: Flock/Relation ACTIVE in M1 docs; never executed in the served product (lexlean); float starling dormant.
- What went wrong: (1) gradient starvation of hard k-of-n selection; (2) read→answer gap: selection learned (97%) but the payload, injected after the last layer and averaged over 4 picks (|p|/|x| median 0.026), does not change the prediction (claude-387).
- Claims vs evidence: "softmax-free read that learns" — partly: the KEEP needed a softmax teacher; "600-cell neighbourhood is the right read geometry" — untested (no learned-vs-fixed control).
- Lineage: 600-cell (Role 2 idea) → starling (11–12 Oct) → M1 Flock/Route/Relation (Oct) → lexlean-r4 Lean ports (Nov) → name reused as "Starling Flock" window attention in Holo runtimes (unrelated).
- Lesson: a read can learn *where* (if it has a teacher) and still fail to matter if what it reads is not routed into the computation.

<a id="L-READ-11-full"></a>

#### L-READ-11: Discrete learned attention doses and admission collapse; SpiralCore reconstruction attention

*Index row: [L-READ-11](#L-READ-11) · source: stage3/ledger-read.md*

- Evidence: rows_v1 Dose 2 P_succ 2,034 → 225 (treatment) / 205 (control) at 4,096 batches, both `Q1_STOP_FOR_DIAGNOSIS`; A8 Relation 1,351→551; K16 `OCCUPANCY_COLLAPSE_TRIGGERED`; finite readiness R = 78.41% > 15%. SpiralCore attention: independent review "REVISE — four separable items"; transport "INSUFFICIENT EVIDENCE … context capped at 243". VERIFIED-LOG/DOC-CLAIM.
- Status: abandoned ("no promoted Relation KEEP checkpoint").
- What went wrong: collapse in both arms ⇒ the shared writer/exact-move hinge update erodes reachability regardless of the read (inferred).
- Lesson: when treatment and control collapse together the read was never the variable; the update rule was.

<a id="L-READ-12-full"></a>

#### L-READ-12: One-model reads (Hamming read, copy/ask heads) and V2(a)/V2(b) vector-native reads

*Index row: [L-READ-12](#L-READ-12) · source: stage3/ledger-read.md*

- What it is: FBS float trunk "b64L" with an XOR/popcount Hamming read (codes keyed on the previous token), Flock top-k payload reads, copy heads keyed on the current token, point/slot keys, question carry/ask heads, place read; trained float, exported to D11 integer, scored on `m2-fresh256` (two facts told, one asked). V-roadmap (14–16 Nov): V0 pure vector, V1 state carried across windows, V2(a) three vector-native reads behind flags (#3978, claude-381), V2(b) repair + selection test + payload probe (claude-385/386/387).
- Where: uor-r4 `docs/loop/tasks/one-model-end-to-end/` (226 runs); `claude-326/ASSESSMENT.md`.
- Evidence: 0 complete replies, 0 pairs on `m2-fresh256` in every served configuration 4–8 Nov (bar 104/256, 52/128); SFT first-target rank median 956–1,189 of 4,096. V0: facts come almost entirely from the exact turn table (VM 21/15/16 vs V 1/0/0). V2(b): Flock-g picks the asked fact 504/512 but R_ask ≤ 0.023. Integer Hamming read diverges from its float form (31 Oct); served address margin 670× smaller than float replay. VERIFIED-LOG. **RECHECKED-OK** for the claude-326 diagnosis ("The replies fail at one position: the reply's first token, where the model has to choose which value in the prompt the question asks for").
- Status: abandoned as main line after 18 Nov.
- What went wrong: "The read's copy heads match the current token, so they cannot make the choice by construction" (claude-326); a mechanism gap attacked with recipe knobs ("Every lever on this line was one knob on (b64L)'s recipe, read on the same panel").
- Lineage: in-space trunk register (claude-155: learned 8-slot register collapses, bag-of-turn works) → one-model (28 Oct–18 Nov) → V-roadmap (14–16 Nov) → V4 (16 Nov+).
- Lesson: a key built from the *current token* cannot encode the question; selection needs a query composed over the question span (READ-MATH Prop 2.3).

<a id="L-READ-13-full"></a>

#### L-READ-13: Exact memory in serving — prime gcd sieve, turn memory, Jaccard reply retrieval, M3 sieve

*Index row: [L-READ-13](#L-READ-13) · source: stage3/ledger-read.md*

- What it is: clause address `A_c = ∏_{p∈S_c} p` over content primes (+ ordered n-lets); admit iff `gcd(q, A_c) > 1` via sorted merge of factor lists; rank by shared primes, recency, order. Turn memory: exact table of 26,450 keys × 8 ids, one hash lookup + one 256-coordinate read per token. `prompt_reply.rs`: whole TRAIN reply by Jaccard over 4,096-bit token sets (AND/OR popcount). `dialogue_memory.rs`: "exact lexical sieve, not a learned reader". Lean spec: `R4.DurableMemory` (`sortedMergeGcdOverlap`, +3σ gate 2144/4096).
- Evidence: object-store oracle with true address 40/40 current, 20/20 previous, 20/20 abstention vs 0/80; sieve formed the right query 60/80, recovered 20; Stage-0 free-running exact-hint recovery 0/40; removing turn memory drops exact replies 377–441 → 171–211 of 2,218; M3 sieve injected the value 6/6 but the model's reply did not contain it; folded 1,024-bit Jaccard signature rejected (lost quality on seed 2778). VERIFIED-CODE/LOG.
- Status: live in `uor-chat --stack` (sieve, sidecar); trained forms PARKED.
- Claims vs evidence: "the model recalls told facts" (served demos) — contradicted: recall comes from these lexical components. "Prime addressing gives exact set algebra" — supported (when primes are unique).
- Lineage: prime-router shared-prime score (Jul) → log-sieve #1559/#1607 (Sep) → M3 (Nov) → lexlean-r4 R4-24 spec.
- Lesson: this is the clean form of "given addresses work": divisibility is a perfect membership test; it needs the content words to be shared verbatim.

<a id="L-READ-14-full"></a>

#### L-READ-14: Pair experts and prime-product-addressed pair rows

*Index row: [L-READ-14](#L-READ-14) · source: stage3/ledger-read.md*

- What it is: 187,413 rows of 256 i16 at 2⁻¹², one per unordered token pair seen in ≥2 TRAIN user turns, addressed by `p_a·p_b`, summed into the layer-0 residual while a turn is open.
- Evidence: served exact replies 423→524 / 409→516 (claude-384); artifact 19.3→116.1 MB; dropping rows leaves the model worse than never having them (322/316); facts "Capital: 0 and 1 of 34". Pair experts 137→170 of 239 (but "a reply served that way is a stored TRAIN reply"). VERIFIED-LOG.
- Status: superseded (not D85-native).
- Lesson: the only served gain on the one-model line came from a computed address (prime product); it bought style, not facts.

<a id="L-READ-15-full"></a>

#### L-READ-15: Exact-address slot memory (Cl(0,6)) and the hybrid detour

*Index row: [L-READ-15](#L-READ-15) · source: stage3/ledger-read.md*

- What it is: a tagger forms an address from a statement; slots bound by Cl(0,6) product (exact unbinding), 64-bit sign code shortlist, algebra verifies, typed abstention, latest-wins.
- Evidence: formed address answers unseen recombinations 40/40 vs pair table 0/40; learned vocabulary fails held-out wording 0/40; hybrid (14B/35B LLM + store) 12/12 at 2,000 facts. Archived 22 Nov ("kill it - no new product").
- Lesson: "the parse is doing the work the model cannot yet learn" (R4L 16871b8fa) — the exact store is sound; address formation was outsourced.

<a id="L-READ-16-full"></a>

#### L-READ-16: M2 readers A/C

*Index row: [L-READ-16](#L-READ-16) · source: stage3/ledger-read.md*

- Evidence: reader A 512/512 complete on `m2-reply512` (token-id keyed, outside the speaking model); reader C 400/512, 120/128 fresh, cut answers. Dropped 30 Nov (D92/D93), A frozen as release artifact (D94: "standalone … template lookup").
- Claims vs evidence: "M2 met" — contradicted as a model claim (the model does not run the reader).
- Lesson: a headline met by a side mechanism is a measurement of the side mechanism.

<a id="L-READ-17-full"></a>

#### L-READ-17: Codex D11 geometric reader/writer chain

*Index row: [L-READ-17](#L-READ-17) · source: stage3/ledger-read.md*

- Evidence: ~200 units (21 Nov–2 Dec); "learns training pairs and misses every reserved article pair" (codex-4416); "Four complete answers learned … zero after rewording" (codex-4406). Closed by D94.
- Lesson: micro-localising the first wrong token, unit after unit, without changing the gradient regime, cannot converge.

<a id="L-READ-18-full"></a>

#### L-READ-18: D94 in-context KV read, pointer copy, advancing copy (Gate 0 series)

*Index row: [L-READ-18](#L-READ-18) · source: stage3/ledger-read.md*

- What it is: UORBFY04 + 64-dim geometric KV query; `kv_score` integer dot, `kv_top_k` k=8, exact integer sparsemax in Q15 (largest k with `ONE + k z_k > Σ_{i≤k} z_i`, `τ = ⌊(Σ−ONE)/k⌋`, `p_i = max(z_i−τ,0)`, Σp ∈ [ONE, ONE+k−1]); learned copy gate mixes a pointer distribution into the 64×64 coarse/fine head; `kv_advance_cursor` steps copy votes along the passage.
- Where: uor-r4 `crates/uor-r4-native-vector/src/butterfly_kvread.rs:59,153,169-197,200-215`. **RECHECKED-OK** (sparsemax code and floor property; since z sorted and integer, `z_{k+1} ≤ ⌊τ_exact⌋`, so p is exactly supported on the first k).
- Evidence: Gate 0 FAILED (`nokv` already 20/20 — read not needed); 0b FAILED; 0c PASSED (59/64 novel facts); held-out multi-token 0 ("the pointer copies one token, then the trained frame takes over"); claude-466 `m2-fresh256` 85/256 complete, 0/128 pairs — "85 replies copy the asked fact", 82 the other, 89 neither; claude-468 dev 105/128; blind sealed panels 51 (469), 15 (473), 22 (476), 7 (478), 21 (484) of 128 vs bar 52. **RECHECKED-OK** (all five sealed values and the 85 split read from REPORTs).
- Status: superseded by Path A, frozen by the 6 Dec stop order.
- What went wrong: "the pretrained trunk does not separate job from home at the query position" (claude-479); "the query's direction itself prefers the home key" (claude-480: home keys 1.23–1.35× longer; normalising flipped 85 of 365 failing rows — READ-MATH Prop 1.2's norm prior). Dev panel re-labelled after reading ⇒ dev/blind collapse 105 → 7–51.
- Claims vs evidence: "copy works" — supported; "the read selects the asked fact" — contradicted (55/128 pairs give both questions the same value).
- Lineage: pointer key (L-READ-07, Oct) → D94 KV read (30 Nov) → Path A (L-READ-20).
- Lesson: copying is solved; choosing is not, and a norm prior in an unnormalised dot read silently decides for the model.

<a id="L-READ-19-full"></a>

#### L-READ-19: NCQ audits and the WQ/WK zero-gradient finding

*Index row: [L-READ-19](#L-READ-19) · source: stage3/ledger-read.md*

- What it is: frozen-replay-parity diagnostics on the V4 KV-read model: i128 late-rounded query adjoint (006B.6), four-arm first-divergence election (001C/N), margin census (001D/E), one cold native AdamW step with writer/non-writer ablation (001F), gradient reachability and shared-row sign census (001G/H), coarse-credit mask (001I–K, rejected), family graft ablation (001L/M), source-value onset census (001N).
- Evidence: rounding is not the cause (late-rounded adjoint changes gradients, repairs nothing); forcing the correct coarse cell or token at the first divergence recovers the full reply; first value token correct 64/64 but whole value 0/64 (source mass full at onset, zero at divergence); aggregates oppose on 809/1,024 coordinates of the shared coarse row (squared-target loss spends credit on calibration inside an already-correct cell); harmful interference from shared embeddings + trunk, not the KV read; **real WQ/WK gradients zero on all 22,528 coordinates; AdamW moved weights in 48/72 trials and changed the loss in 0/72** (NCQ S35/S38/S45/S46). **RECHECKED-OK** (`docs/program/ARCHITECTURE-GAP-ANALYSIS.md:46`, TRUNK-SPEC.md:13), with the caveat the gap analysis states: "Measured on the older checkpoint. Whether it holds on the Stage 2 trunk is unconfirmed."
- Status: instrument retained; candidates rejected (`FAIL_INDEPENDENT_TRANSFER`).
- Lesson: the audits found the mechanism (zero gradient at a sharp pick) empirically three weeks before READ-MATH proved it; the zero was a theorem, not a bug to be hunted.

<a id="L-READ-20-full"></a>

#### L-READ-20: Path A — in-trunk causal integer sparsemax attention

*Index row: [L-READ-20](#L-READ-20) · source: stage3/ledger-read.md*

- What it is: 4-head integer sparsemax self-attention (ButterflyLinear Wq/Wk/Wv, integer QK-norm, top-8 + sparsemax) at layers 2/4/6/8 of 10; backward `dz_i = dp_i − ⌊Σ_S dp/|S|⌋` on the support (`butterfly_attn.rs:525-528`); then a 300M-token D87 pretrain.
- Evidence: Stage 1 bars met with GPU/CPU/M1 replay digests equal (claude-485); Stage 2 gate not met: `h_last` perceptron 624‰ (639/1,024) vs ≥800‰, above permuted max 501‰ (claude-488). **RECHECKED-OK.** Code comment: "top-k and sparsemax are not claimed to possess an exact smooth Jacobian".
- Status: abandoned at Stage 2.
- Lesson: sparsemax's Jacobian `diag(1_S) − 1_S1_Sᵀ/|S|` gives credit only inside the support; at 300M tokens the query state was detectably but insufficiently question-aware.

<a id="L-READ-21-full"></a>

#### L-READ-21: READ-MATH, Prop 5.1 and the computed-address row trunk (TRUNK-SPEC)

*Index row: [L-READ-21](#L-READ-21) · source: stage3/ledger-read.md*

- What it is: (a) READ-MATH (6 Dec): attention as Nadaraya–Watson smoother; softmax = Gaussian kernel with per-key prior `exp(β‖k‖²/2)` (Prop 1.2); isolation `w_g ≥ 1−(N−1)e^{−βΔ}` (Prop 1.3); for a hard read only Δ>0 matters (Prop 1.4); lawful weights are compact kernels — sparsemax = Epanechnikov, entmax15 = biweight, top-k = uniform (Prop 1.5); no free paraphrase (Prop 2.2); key must span the binding (Prop 2.3); rank bound for any additive fixed-width memory (Thm 3.1: N > m ⇒ not all recalled); bundle capacity `M−1 ≤ n/(4 ln(V/ε))` (Prop 3.2, ≈91 pairs at n=4,096); **zero gradient at a sharp pick** (Prop 5.1); hinge = CE at zero temperature (Prop 5.2). (b) TRUNK-SPEC (6 Dec): small geometric core + Q15 rows addressed by exact codes of the last 2/3/4 tokens, session rows, state rows by rotor sign bits; C3 "compute every address".
- Where: uor-r4 `docs/program/READ-MATH.md` (316 lines), `formal/ReadMath/{Sparsemax,Hamming,BitLaw,Separation}.lean`, `docs/program/TRUNK-SPEC.md:13,21,42`. **RECHECKED-OK** (Prop 5.1 text and Lean file present; E3 quote verbatim).
- Evidence for the row trunk: V4 trails the two-token count table by e=+0.031 bits/byte; "six layers on the 2²² context-row table lose to no layers at all" (claude-522); rows model 0/8 everyday prompts. READ-MATH bets: A1b KILL (4/24 vs 13 once supplied positions removed), surprisal address FAIL, word codes KILL ("do not carry M2's paraphrases"). P2 (STATUS): computed addresses for told facts fail — "question and fact share no rare token in first-person wordings".
- Status: READ-MATH is the standing theory; the row trunk was stopped by the 6 Dec order ("no model training until the read mechanism works in-model"); D97 then re-allowed float training.
- Claims vs evidence: "every learned address failed" — supported across the record (this ledger); "C3 holds for told facts" — contradicted by its own P2 test.
- Lesson: the project proved why its rules could not learn a read, then wrote a spec that forbids learning a read. The proposed exit (hinge on Hamming distance with negatives, Norouzi et al.; Weston–Watkins sum hinge pushing every violator) was specified (harness H-C) and never run.

<a id="L-READ-22-full"></a>

#### L-READ-22: Prime / zeta routed read, `prime_read`, prime-zeta address vs nulls

*Index row: [L-READ-22](#L-READ-22) · source: stage3/ledger-read.md*

- What it is: tokens/entities addressed by primes (p_4096 = 38,873); zeta-zero phase codes `θ_k = γ_k ln p mod 2π` (512 zeros of Odlyzko's table); read = least circular energy over a routed union; exact multiset algebra by divisibility.
- Evidence: ring routing 0.988/0.923/0.725 at K=500/2,000/8,000 vs bijection 0.042/0.013/0.004; gcd read exact only with unique primes (0.62/0.25 with shared pools); routed-zero read 1.000 vs permuted 0.000 (routing planted); "zeros buy resolution, not meaning"; prime-zeta P8 loses to injective nulls Q0 (122/173) and Q1 (122/179) at K=8 (claude-112, 25 Oct). VERIFIED-LOG.
- Status: probes closed; prime read in the LM never measured.
- Lesson: primes give collision-free addresses and set algebra (the prime-router role is real); zeta phases give capacity (a fingerprint of ln p), not semantic nearness.

<a id="L-READ-23-full"></a>

#### L-READ-23: R4 spherical-harmonic memory (L=4, "hmem") with integer gated "delta" update and ternary W_q/W_k (UORL v2–v8)

*Index row: [L-READ-23](#L-READ-23) · source: stage3/ledger-read.md*

- What it is: per block b, head h, mode m (m < 8 = `ASSOC_MODES_V6`): the S³ state's Hopf base point s ∈ S² gives 25 real SH values Y(s), l ≤ 4, in Q15 (polynomial, no trig). Scalar key/query per mode: `k_m = clamp(((w_sh_k[h,m]·Y)>>19) + k_proj[h,m], ±256)`, same for q (ternary W_q/W_k from v6; U(1) sign on odd m until v8). Memory `M_{h,m} ∈ ℤ^{d_head}`. Update/read by version (Casey-allard/R4@7252cc3 `uor-r4-native/crates/uor-r4-core/src/model.rs:1012-1108`):
  - v2–v4 (Gate 1): `M ← ((Mλ)>>8) + ((k x)>>8)` — no (1−λ) factor, DC gain 1/(1−λ) up to 256×; Y₀⁰ constant ⇒ saturates ±32,767 by t≈32 (stall ~4.15 BPB).
  - v4/v5 convex EMA: `M ← clamp((Mλ + ((k x)>>4)(256−λ))>>8, ±32767)`, read `acc += (q M)>>12`.
  - v6 (v17): `M ← clamp((λM/256)(256−|k|)/256 + (k x)/16, ±16384)`, read `acc += q M/16384`.
  - v7 (v18): `M ← clamp((((Mλ)>>8)(256−|k|))>>8 + (k v)>>6, ±16384)`, read `acc += (q M)>>12`; v8 (v19): v = clamp(W_v x, ±2048) learned ternary.
  - Decays λ (Q8): v6+ `[128,176,208,224,236,244,250,254]` (model.rs:36).
- Math (mine, re-derived): per-step retention `a = λ(256−|k|)/2¹⁶`. **Half-life with no write** `t½ = ln2 / −ln(λ/256)` = 1.0, 1.85, 3.34, 5.19, 8.52, 14.4, 29.2, **88.4 tokens** for the eight heads — i.e. the longest-lived head forgets half its content in ~88 tokens; content older than ~300 tokens is below 10% in every head. **Bound (v7/v8):** |M′| ≤ a|M| + 32|k| (|v| ≤ 2048) ⇒ invariant B = max_k 32k/(1−a(k)) = **8,192 exactly** (at |k|=256, λ=254), so the code comment "impossible to saturate ±16384" is correct. **v6 saturation:** |(k x)/16| ≤ 256·2048/16 = 32,768 > 16,384, so the clamp is reachable in one step, matching the observed `b7_max|hmem| = 16,384` at every eval. **Capacity:** for each head the state is Σ_t (decay)·k_t v_tᵀ with k_t ∈ ℤ⁸ (8 scalar modes), a rank-≤8 linear memory: by READ-MATH Thm 3.1 at most 8 exactly recallable bindings per head (64 per block, 512 across 8 blocks — the "512 slots" of the v16 brief), within ~88 tokens.
- **Relation to DeltaNet / gated linear attention (mine):** DeltaNet updates `S ← S(I − βkkᵀ) + βvkᵀ`, i.e. it subtracts the memory's current prediction along k (a rank-1 projection erase). R4's "gated delta rule" multiplies each mode's row by the scalar `(256−|k_m|)/256` and adds `k_m v`; with scalar per-mode keys this is a **data-dependent diagonal forget gate** (GLA / Mamba-2 / RetNet-with-gating family), not a delta rule: no prediction is subtracted and modes never interfere. Label "delta rule": **unsupported**; "gated linear attention over 8 SH modes": supported.
- Evidence: v16 additive write collapsed at step 400→500 (val 5.689, failed health gate); v18 b7_max|hmem| 5,429–6,446, sat 0.00%; v19 b11_max|hmem| 526. v14 (no assoc memory) 2.104 BPB vs v17 1.995 on different val sets (session: not comparable). VERIFIED-LOG (session), **RECHECKED-OK** for all update equations, decays, the 8,192 bound and the v6 saturation.
- Baseline: none matched; no memory-on vs memory-off ablation at equal data; no recall test of the learned memory (Rung 1 measures L-READ-24).
- Status: live (UORL v8, 12 Dec).
- Ancestry: AIR "split transport / harmonic memory" (9 Apr) — SH components as exact memory channel, judged "TRIVIAL CARRIER"; uor-r4-labs dyadic SH-4 mixer (26 Nov) −0.186 nats but a class effect (Walsh matches), and at d=384 the zonal kernel degenerates to cosine ("cosine similarity wearing a costume").
- What went wrong: unbounded integrator (v2–v4), sign bug in backward on odd modes ("gradient ascent on 50% of SH modes", v9), untrained geometry (the SH basis is evaluated at the Hopf base point of a state that is itself not trained toward retrieval), seven format versions in ~30 h, no ablation.
- Claims vs evidence: "Zero Float, Zero Softmax, Zero Dense MatMul content-addressed memory" — supported as arithmetic; "content-addressed recall" — untested; "never saturates" — supported for v7/v8, contradicted for v6.
- Lineage: AIR harmonic memory (Apr) → uor-r4 SH mixer (Nov) → R4 hmem v2 (11 Dec) → v6 assoc (12 Dec) → v8.
- Lesson: this is the programme's first *recurrent* associative state with a real update rule — the literature's working class (§A.10 item 6) — but sized at rank 8 per head with an 88-token half-life it is a short-range cache, and it is the one memory no test ever isolated.

<a id="L-READ-24-full"></a>

#### L-READ-24: Exact Clifford object store (+2048 logit), Rungs 1–3; D19 byte object store

*Index row: [L-READ-24](#L-READ-24) · source: stage3/ledger-read.md*

- What it is: slots (key → next token, speaker); key = full-width SplitMix64 hash over carrier bit-planes + S³ state + Cl(0,6) frame + token id; `recall_exact` (lib.rs:494) linearly scans slots for exact `sign_code_64` equality and same speaker (U(1) phasor), Hopf S² geodesic tie-break; a recalled token gets **+2048 added to its logit** (model.rs:1742, 1797). 4,096→8,192 slots. Rung 1 = recall at 64/256/1,024/4,096 tokens; Rung 2 = beat unigram/Laplace/interpolated bigram on the same val; Rung 3 = 4 prompts + 3 QA probes (manual). D19 byte store: fold → 32-byte atoms → ternary Merkle tree, BLAKE2b-96 ids (uor-r4 `UOROBJ01`; lexlean-r4 Object/Read33 proofs).
- Evidence: Rung 1 100% at all lengths, 0 cross-speaker leaks, from v4; store-off 0%; 100% even on 20-step smoke models. **RECHECKED-OK** (+2048 at both sites; exact sign-code test at lib.rs:505).
- Status: live.
- What went wrong: Rung 1 measures the hash table, not the network — unfailable once implemented, so it cannot rank models; Rung 3 never automated.
- Lesson: exact recall is trivially available as a logit bias; the open problem was always whether the *model* knows when to use it.

<a id="L-READ-25-full"></a>

#### L-READ-25: Tsallis-16 attention (Hopf-MoE 380m; Gemma-4 E4B QAT)

*Index row: [L-READ-25](#L-READ-25) · source: stage3/ledger-read.md*

- What it is: `w ∝ relu(1 + (s − max s)/16)¹⁶` (q-exponential with 1/(1−q)=16, q=15/16); support = logits within 16 of the max; float Q/K/V and dot products; fused CUDA kernel with exact backward (8.0 vs 24.4 ms/layer).
- Where: uor-r4 `crates/uor-r4-hopf-train/src/model.rs:54-61` (**RECHECKED-OK**); R4 `qat_gemma4_uor_r4.py`.
- Math (mine): `(1+d/16)¹⁶ → e^d` as 16→∞; for d ∈ [−4,0] it is within ~0.4 nats of e^d; the Jacobian is non-zero on every key within 16 logits of the max — in practice full support. It escapes Prop 5.1 because it is nearly softmax.
- Evidence: Hopf-MoE 403M total / ~91.5M active, smoke test only, no held-out eval (DOC-CLAIM); Gemma QAT 6/8 probes, a causal-mask leak in the Tsallis kernel caught by review.
- Status: live (training on wick, Dec).
- Claims vs evidence: "0 softmax" — supported literally; "not softmax-like" — contradicted (it is a softmax approximant).
- Lesson: when attention was finally given back its full-support gradient (by the back door) the trainer stopped starving; name it what it is.

<a id="L-READ-26-full"></a>

#### L-READ-26: VSA / HRR hypervector read

*Index row: [L-READ-26](#L-READ-26) · source: stage3/ledger-read.md*

- What it is: 4,096-bit hypervectors, XOR bind, cyclic rotation for order, majority bundle (≤64 terms), Hamming similarity in Q1.15; crosstalk SD ≈ √((k−1)/D).
- Evidence: −0.014 to −0.023 BPB on 2 seeds on the banned CPU learner; "attention in the VSA layer was inert" (#1284). READ-MATH §4.6: bundled keys lose to scored sets (top-1 35/10/7% at n=64 vs 100% for MaxSim-style scored sets).
- Status: PARKED. Lesson: bundle capacity is Plate's bound (~n/(4 ln V) pairs); store token codes and score sets.

<a id="L-READ-27-full"></a>

#### L-READ-27: 600-cell q/k codebook (Role 2) and the D5 addressing contest

*Index row: [L-READ-27](#L-READ-27) · source: stage3/ledger-read.md*

- What it is: with ℍ-blocked heads, `q·k = Σ_b |q_b||k_b| Re(q̂_b⁻¹ k̂_b)`; snap unit blocks to the 120 roots of 2I and norms to a few bits ⇒ `score = Σ_{12 lanes} LUT[‖q_b‖,‖k_b‖]·c(class(q_b⁻¹k_b))`, a lookup-accumulate integer attention kernel inherited from a trained softmax.
- Evidence: [computed in doc 12] uniform S³ mean angle 14.76°, max 22.2°, MSE 0.0705 vs k-means-120 0.0720 vs random 0.105 (~2% on isotropic data; k-means wins on Gaussian blocks). D5 contest (GH#1456): recall@1 h4-rht 0.9696 vs k-means-120 0.9813 → NOT QUALIFIED ("confounded by magnitude", D12).
- Status: proposed (D8 Rung 0.5/2), **never run on #1017's q/k**.
- Lesson: this is the concrete Hopf/S³ → QAT bridge for attention and the single most important untested read in the record (Stage 4 hinge).

<a id="L-READ-28-full"></a>

#### L-READ-28: Reference class — DeltaNet / gated linear attention / memory layers (yardstick, not a project mechanism)

*Index row: [L-READ-28](#L-READ-28) · source: stage3/ledger-read.md*

- What the literature says (as recorded): fixed-size recurrent state works when updated by a delta rule on a matrix-valued state (RWKV-7, Gated DeltaNet, xLSTM; KB §A.10 item 6); exact addressed memory is the best-supported pillar but the dense backbone stays load-bearing (Memory Layers at Scale; Engram); one-layer induction needs heads×width×precision Ω(n) (Sanford–Hsu–Telgarsky 2408.14332); ternarised q/k maps failed to converge (2406.02528, quoted in READ-SURVEY); DeltaProduct/Householder match the 2I state-tracking capability (gapfill-22).
- Project's nearest analogues: R4 hmem (diagonal-gated, L-READ-23); V4 PKM (L-READ-18). Neither a true delta-rule state (projection erase) nor a DeltaNet control was ever trained.
- Lesson: the published working recipe (matrix-valued state + delta rule + softmax-trained or full-support keys) was cited in Sep and never implemented as specified.

### Theme GEOMETRY

<a id="L-GEOMETRY-01-full"></a>

#### L-GEOMETRY-01: Hopf coordinates (χ,δ,α) and the Hopf-base sector law (AMR / HAR)

*Index row: [L-GEOMETRY-01](#L-GEOMETRY-01) · source: stage3/ledger-geometry.md*

- Aliases: `phase4d_hopf(_base)`, INC-0169 algorithm, Angular Manifold Routing (AMR), Geometric Routing Hypothesis, Hopf Angular Routing (HAR).
- What it is: take 4 coordinates (a,b,c,d) of the L2-normalised vector, z₁ = a+ib, z₂ = c+id; χ = arcsin(ρ₂/√(ρ₁²+ρ₂²)), δ = wrap(θ₁−θ₂), α = wrap((θ₁+θ₂)/2); bins k_χ·k_δ·k_α ≤ K with χ binned equal-area in sin²χ (K = 64 → 4×4×4). Coordinate choice: dims (0,1,2,3) in the LM, (3,65,2,21) in the release bundle ("selected via proxy optimization").
- Problem: a parameter-free O(1) router (no gate matrix).
- Where: AIR `_inc0171_analysis.py:148-195`; AR `release_bundle/hopf_routing_demo.py:92-148`; Rust Q16 CORDIC port WC `src/hopf_angular_routing.rs:279-375`; prime-router `server.py:248-323`.
- Evidence: footprint ê ≈ 2.957·K^0.572 (K 25–400) vs permuted-columns K^0.814, dense K^1 (DOC-CLAIM in Prime-Analysis; VERIFIED-LOG in AIR per early-routing); Hopf vs 100-D k-means rel_diff 31.2% vs 3.1% (INC-0144).
- Baseline: column-shuffled embeddings; k-means.
- Status: superseded as a router; survives as "sector shortlist" idea.
- Dates: INC-0026 6 Mar 2026 → INC-0062 10–11 Mar → frozen INC-0169 14 Mar; first commit "RR-062 Hopf-base angular law" 10 Mar (AIR b42133d).
- Why kept/dropped: "Pure Hopf-aware routing repeatedly carries the cleanest routed-quality signal" (LEARNED_KNOWLEDGE) → dropped after the LM null (L-03).
- Depends/feeds: L-02, L-03, L-04; R4 sector ideas (L-10); uor-r4 `hopf_metric.rs` (L-07).
- What went wrong: the C² structure is imposed on an arbitrary coordinate 4-tuple, tuned on the proxy (selection on the evaluation set, inferred); concentration of a fixed partition on anisotropic data is what any coordinate-aligned partition shows; k-means equalises occupancy by design, so "Hopf beats k-means" on a concentration metric is partly definitional (inferred in early-routing).
- Open: the control that isolates "Hopf" (same dims, non-Hopf angular binning; or a random 4-D rotation first) was never run.
- Claims vs evidence: "geometry carries routing" (Casey, 13 Mar chat) — **partly** (descriptive occupancy law, no task gain); "Hopf beats k-means" — **partly / metric artefact**; "zero-collision" — n/a here.
- Lineage: Golden Harmonics angles (2023–24) → ℝ⁴ prime embedding (16 Feb 2026, L-36) → H⁴×H⁴ contract with Hopf (η,δ,α) (10 Mar) → AMR preprint (27 Mar) → prime-router S³ state (May–Jun) → uor-r4 T2 Hopf sectors (Jul–Aug) → retired 16 Sep → Hopf-MoE hashed bias (Dec, L-09).
- Lesson: a chart on S³ is not a feature; without a learned map into ℂ² the "Hopf" router is a hash of four arbitrary coordinates.

<a id="L-GEOMETRY-02-full"></a>

#### L-GEOMETRY-02: Fibre phase α and the "Levi-Civita" transport term

*Index row: [L-GEOMETRY-02](#L-GEOMETRY-02) · source: stage3/ledger-geometry.md*

- Aliases: `phase4d_hopf_transport`, HOPF_TRANS, λ-transport.
- What: α̃ = wrap(α + (λ/2)·cos 2χ·δ), λ = 1 default, binned as third sector coordinate.
- Where: AIR `_inc0171_analysis.py:183` (λ default line 79).
- Evidence (DOC-CLAIM, INC-0147 K = 75): routing Gini base 46.0%, +raw α 66.7%, λ = 0.5 71.8%, λ = 1 68.7%; λ1 − λ0 = +2.0 pp inside the 5 pp noise threshold.
- Baseline: λ = 0; base-only.
- Status: correction abandoned ("raw fiber alpha … is the source of improvement, not the Levi-Civita correction", KILL_LIST_TRACKER §4); λ = 1 nonetheless kept in the frozen law and LM.
- Dates: INC-0063 10 Mar → INC-0147 13 Mar.
- What went wrong: α̃ is a fixed shear of (α, δ); no connection is integrated along any path, so nothing is "transported" (inferred, prime-analysis). The +20 pp from α is a third binning axis.
- Claims vs evidence: "phase transport amplifies the hardware advantage 1.5–2.4×" (INC-0165 restatement) — **unsupported**; "stabilizing mechanism / prevents geometric collapse" (briefings) — **unsupported**.
- Lineage: INC-0063 → frozen law → LM INC-0171 → rhetoric in NotebookLM briefings (Jul).
- Lesson: naming a connection does not compute one; holonomy needs a path.

<a id="L-GEOMETRY-03-full"></a>

#### L-GEOMETRY-03: Fixed Hopf routing as an MoE gate (INC-0171/0173; Zenodo 10.5281/zenodo.19243034)

*Index row: [L-GEOMETRY-03](#L-GEOMETRY-03) · source: stage3/ledger-geometry.md*

- What: 2-layer transformer, d = 128, FFN → 64 experts; arms BASELINE (softmax gate → argmax, expert output **not** gate-weighted, no aux loss), HOPF (sectors on dims 0–3), PERMUTED (fixed relabel of sector ids).
- Where: AIR `_inc0171_analysis.py:212-298`; results `results/analysis/inc0171_lm_integration.json`, `inc0173_wt2_confirm.json` (VERIFIED-LOG).
- Evidence: PTB 152.26 / 164.54 / 164.41 PPL; WT2 105.85 / 114.45 / 114.48; dense FFN 135.14 PPL with 1.68M params (INC-0172).
- Status: claim withdrawn in effect (uor-r4 #973 review: "no differentiable loss path to gate parameters").
- What went wrong (VERIFIED-CODE in early-routing): baseline gate untrained; PERMUTED is the same partition up to a model symmetry, so Hopf ≈ permuted is guaranteed; all three arms are fixed partitions; dense beat all.
- Claims vs evidence: "fixed geometric routing replaces learned gating with <10% PPL cost" (INC_0171, Zenodo) — **unsupported** (no learned gate was ever trained); "Hopf not better than permuted" (v4 abstract) — **supported** (and true by construction).
- Lineage: AMR (L-01) → preprint 27 Mar → v4 rebuild (12 Aug) → uor-r4 #973 (Sep) → Hopf-MoE revives a hashed S³ term (L-09) without the control.
- Lesson: a permutation of labels on i.i.d.-initialised experts is not a null; the null is a matched random partition plus a working learned gate.

<a id="L-GEOMETRY-04-full"></a>

#### L-GEOMETRY-04: Hopf sector occupancy / transport in uor-r4 (#303/#306/#422/#430)

*Index row: [L-GEOMETRY-04](#L-GEOMETRY-04) · source: stage3/ledger-geometry.md*

- What: S³→S² sectors (8×8×8 = 512) as a retrieval filter and sector-to-sector transport.
- Evidence (DOC-CLAIM): 7/512 sectors used, ≤64 reachable with non-negative inputs (#303, 31 Jul); signed projection 43/512 (#306); remediation 16 → 456 sectors but sector-filtered MRR 0.0045 vs 0.0743 before; 16 Nov audit: control "confounded by occupancy" (arm A 1/456 sectors, chance 0.0022; arm B 1/16, chance 0.0625).
- Status: PARKED (D72, 24 Oct: "kept-fibre READY, sector routing PARKED").
- What went wrong: spread and retrieval traded off on a frontier none of three redesigns crossed; uniform occupancy is the opposite of what retrieval needs (inferred).
- Claims vs evidence: "Hopf is refuted" — never claimed; docs say the only tests were degenerate binnings — **supported**.
- Lineage: prime-router S³ state (L-36/archive-01) → T2 router Jul–Aug → parked 16 Sep → D72 split 24 Oct.
- Lesson: an occupancy fix is not a quality fix; filter recall must be measured at matched chance.

<a id="L-GEOMETRY-05-full"></a>

#### L-GEOMETRY-05: Angular non-uniformity ⇄ TurboQuant

*Index row: [L-GEOMETRY-05](#L-GEOMETRY-05) · source: stage3/ledger-geometry.md*

- What: L2-normalised embeddings are angularly non-uniform; TurboQuant/PolarQuant randomly rotate to *destroy* it before scalar quantization; AMR used a fixed map to *exploit* it.
- Where: AR `release_bundle/main.tex:65-98`.
- Status: live as the one durable observation of the March–April phase.
- Claims vs evidence: "TurboQuant discards the radius" (owner premise, Sept) — **contradicted** by the 25 Sep review (TurboQuant/PolarQuant/QJL keep it; arXiv 2504.19874, 2502.02617, 2406.03482).
- Lineage: AMR paper → 25 Sep "TurboQuant in 4-D, keep the radius" review (L-21) → 8 Dec "what happened to the turboquant 4d idea?" (L-33) → claude-536 Hopf code (L-21).
- Lesson: the same anisotropy is a quantizer's enemy and a router's signal; a codebook must either rotate it away (incoherence) or be learned to fit it — a fixed root system does neither.

<a id="L-GEOMETRY-06-full"></a>

#### L-GEOMETRY-06: "S³ = S²×S¹" versus a bundle with local trivialisations

*Index row: [L-GEOMETRY-06](#L-GEOMETRY-06) · source: stage3/ledger-geometry.md*

- What: recurring statement that S³ "is" or projects to S²×S¹ (R4 code comment "Exact radial-preserving Hopf projection S^3 -> S^2 x S^1", rechecked R4@7252cc3 `lib.rs:163`; R4 Studio HUD "4D Hopf · S³ → S² × S¹"; Z5 TPT preprint "Hopf (S³→S²×S¹) quantum translation layer"; V14 "Hopf spinor cells S³→S²×S¹"; owner 8 Dec "s3 = s2 * s1 that … hopf").
- Correct statement: S¹ → S³ → S² is a principal U(1) bundle with Hopf invariant 1; it is locally trivial (π⁻¹(S²∖{S}) ≅ (S²∖{S})×S¹ via (π(u), arg z₁), likewise at the other pole via arg z₂) with transition e^{iδ}; globally non-trivial (S³ is simply connected; S²×S¹ has π₁ = ℤ). L²(S³) decomposes into charge-k sections (monopole harmonics), not L²(S²)⊗L²(S¹) (survey 05).
- Evidence: uor-r4 docs state "there is no global identification S³ = S²×S¹" (rechecked `docs/geometry/hopf-observation.md`); R4 v8 code implements exactly one chart and a default value at its singular fibre (rechecked `lib.rs:172-178`: `(fx,fy) = (Q30_ONE,0)` when a²+b² = 0); uor-r4 `fiber_phase` uses a two-chart atlas with a threshold switch (rechecked `hopf_metric.rs:150-157, 727-760`).
- Status: terminology defect; harmless in finite code except at the singular fibre (ψ undefined / jumps by δ).
- Claims vs evidence: "S³ = S²×S¹" — **contradicted** (topology); "S³→S² with a kept fibre in a separate slot" — **supported** as a chart-dependent representation.
- Lineage: Z5 TPT (May) → archived programme invariant "Projection is not deletion" (20 Oct) → R4 (Dec).
- Lesson: write "S³ → S² with fibre coordinate in a chart"; store which chart, and handle the pole.

<a id="L-GEOMETRY-07-full"></a>

#### L-GEOMETRY-07: Exact/Q30 Hopf map with kept fibre (`hopf_metric.rs`) and the never-run retained-fibre test

*Index row: [L-GEOMETRY-07](#L-GEOMETRY-07) · source: stage3/ledger-geometry.md*

- What: f64 `UnitS3::hopf_map`, `fiber_phase`, `rotate_fiber`, `from_hopf_fiber`, Fubini–Study distance; integer `UnitS3Q30::hopf_project` (shifts, no floats), `fiber_u1_q30` (isqrt), `hopf_fiber_project`, `mul_q30`, `normalize`.
- Where (rechecked UOR-Foundation/uor-r4@55cbc3b24): `crates/uor-r4-core/src/native_geometric/hopf_metric.rs:135` (map), `:150` (phase), `:710` (Q30 project), `:727` (fibre), `:767`, `:780`. A *different* float-backed `UnitS3Q30` with `hopf()` and `rotate_common_fiber` lives in `prime_route_attention.rs:547-557`.
- Evidence: 15 tests; used only by the held native learner and `native_capability_api`; no reference from current model crates (grep, uor-r4-code); `hopf_state` TELEMETRY-ONLY in `uor-r4-integer/src/model.rs:4023-4041` (loop-27).
- Retained-fibre test: 5 equal-byte arms over the icosian Hopf map (30 base points × 4 fibre twists: `H_base_fibre` 6b+2b, `C_base_only` 8b, `C_bank_tag`, `C_fibre_perm`, `C_no_hopf`) — pre-registered FIT, held 25 Oct, never run.
- Status: kept-fibre READY (D72), dormant for language.
- What went wrong: the flagship geometric idea of the vision was never in a model's computation path in the loop era (loop-27: 0 Hopf references in `uor-r4-discrete`).
- Claims vs evidence: archived programme "R4/S³ compute + Hopf S² observation + retained S¹ fibre is an architecture invariant" — **untested**; docs "the Hopf map runs in integers — no" — **partly**: true of `prime_route_attention.rs`, false of `hopf_metric.rs` (integer path exists).
- Lineage: AIR Python (Mar) → CORDIC Q16 (wasm-chat) → `hopf_metric.rs` (Jul–Aug) → telemetry in integer runtime → test held (Oct) → R4 v1–v8 rotor (Dec, L-08).
- Lesson: the one geometric hypothesis that was never falsified is the one that was never run.

<a id="L-GEOMETRY-08-full"></a>

#### L-GEOMETRY-08: R4 S³ rotor state (`w_rotor`) and Hopf projection

*Index row: [L-GEOMETRY-08](#L-GEOMETRY-08) · source: stage3/ledger-geometry.md*

- What: per block, q_b ∈ S³ in Q30; dq_raw_c = (Σ_i normed_i·w_rotor[c,i])>>10, dq_raw_0 += 4096, dq = dq_raw/‖dq_raw‖, q_b ← q_b ⊗ dq; base point and north-chart phasor drive the SH basis (L-11), the 2-bit "radial shell" (quadrant of arg z₁) and the Cl(0,6) frame counter (+1 + 2 bits of the base x per token) used by the v2–v7 router (L-10).
- Where (rechecked R4@7252cc3): `uor-r4-core/src/model.rs:557` (init `next_i16(64)`), `:982-1010` (update), `lib.rs:148-191` (product, projection); CUDA `uor_r4_gate1.cu:215,263-293`.
- Evidence: **no gradient or optimizer state for `w_rotor`** anywhere (rechecked grep: only init, save/load, reads) — RECHECKED-OK. New: **q_b is never renormalised** (only `mul_s3_q30` with `>>30` truncation and clamps, `model.rs:1005`); in a simulation of the exact v8 arithmetic (Rust `>>` floor, truncating division) |q| drifted to 1.002–1.008 after 64 tokens, 1.01–1.04 after 1,024, and 1.04–1.40 after 16,384 (`geom5.py`); since π scales as |q|², the "S²" point leaves the sphere by the square of that.
- Baseline: none (no rotor-off or trained-rotor arm in any brief).
- Status: live in every UORL version, untrained.
- Dates: R4 Gate 1 (Dec 2026).
- What went wrong: the only "Hopf geometry" in R4 is a frozen random linear map of the carrier followed by an unnormalised product walk; the learnable part is the SH weights over its output (inferred, r4).
- Claims vs evidence: "Exact radial-preserving Hopf projection … zero floats" — **partly** (zero floats yes; not exact, no radius); "Hopf geometry routes/organises memory" — **unsupported** (frozen hash).
- Lineage: prime-router S³ session state (Jun) → uor-r4 `HopfStateTrajectoryQ30` (Jul) → R4 rotor (Dec).
- Lesson: if the geometry is meant to carry information, its parameters must receive gradient and its state must be renormalised (L-17's no-go says rounding each step is unavoidable; renormalisation is the fix).

<a id="L-GEOMETRY-09-full"></a>

#### L-GEOMETRY-09: Hashed S³ router bias ("Hopf phase bias") in the Hopf-MoE, and Studio Hopf stacks

*Index row: [L-GEOMETRY-09](#L-GEOMETRY-09) · source: stage3/ledger-geometry.md*

- What: q(tok,pos) = (cos η cos ξ₁, cos η sin ξ₁, sin η cos ξ₂, sin η sin ξ₂) with η = (π/2)frac(0.618·tok + pos/32), ξ₁ = 2π·frac(0.382·tok + 0.078125·pos), ξ₂ = 2π·frac(0.236·tok + pos/8), tok = id & 4095; router logits = xW_routerᵀ + q·W_hopfᵀ (learned E×4), Tsallis-16 normalisation. Studio TS: `HopfRadialStack.tokenDeltaQ30` hashes (token, position) into a Q30 S³ walk (rechecked R4@7252cc3 `src/engine/hopf.ts:304-330`).
- Where (rechecked): UOR-Foundation/uor-r4 `crates/uor-r4-hopf-train/src/model.rs:30-50`; Python reference `train_uor_r4_gpu.py` (R4 8d15a8f).
- Evidence: parity gates G1–G3 pass (DOC-CLAIM); 403.0 M params; no trained result; reference bugs B1 (prompts only, 0 assistant turns) … B6.
- Status: live (training on wick, Dec).
- What went wrong: q is a fixed toroidal-coordinate hash of (id mod 4096, pos) — 12 of 49,152 vocab ids share each value; π is never applied; the learned geometric part is a 4-column linear map (RECHECKED-OK).
- Claims vs evidence: "4D kept-fibre Hopf fibration synchronized with Q/K rotary" (`convertedUorR4Model.ts:7`) — **unsupported** (a hashed positional feature); "Hopf-routed MoE" — **partly** (S³ coordinates used, no fibration computed). No Hopf-vs-permuted control.
- Lineage: AMR (L-03) → Casey's PyTorch trainer (Dec) → Rust/CUDA port 8 Dec → R4 UOR4 v2 import.
- Lesson: re-introducing "Hopf" without the INC-0171 control repeats its error.

<a id="L-GEOMETRY-10-full"></a>

#### L-GEOMETRY-10: R4 "H4 120-icosian" top-2 expert router

*Index row: [L-GEOMETRY-10](#L-GEOMETRY-10) · source: stage3/ledger-geometry.md*

- What (rechecked R4@7252cc3 `lib.rs:254-299`): idx0 = (dom·30 + (sign_bits ⊕ shell) + frame) mod 120 with dom = argmax|q_i|, sign_bits = signs of q; idx1 = idx0+1+((7·frame+shell) mod 119); weights from max|q_i|/Σ|q_i|. The doc comment says "Project onto the 24 Hurwitz units + 96 golden-ratio icosians"; no icosian is ever computed. v8 replaced it with a learned gate (`route_h4_learned`, comment "eliminating position-scrambled routing").
- Evidence: "alive experts 118.2–120/120" (VERIFIED-LOG) measures use, not usefulness; ~80% dead hidden units from a >>8 shift until v8 (DOC-CLAIM).
- Status: superseded in v8 (7252cc3).
- Claims vs evidence: "deterministic H4 120-icosian Hopf router" — **contradicted** (an index hash; the 600-cell is not consulted). RECHECKED-OK.
- Lineage: 2I hash placement (uor-r4 Aug, L-18) → R4 v2–v7 → learned router v8.
- Lesson: a nearest-vertex search on the 600-cell costs ~5 dot products with sign pruning (uor-r4 `stack_snap_select`); naming it without doing it produces a position hash.

<a id="L-GEOMETRY-11-full"></a>

#### L-GEOMETRY-11: R4 multi-scale L = 4 spherical-harmonic memory (hmem)

*Index row: [L-GEOMETRY-11](#L-GEOMETRY-11) · source: stage3/ledger-geometry.md*

- What: 25 real Y_l^m (l ≤ 4) in Q15 by polynomials of the base point (rechecked `lib.rs:193-251`, coefficients e.g. Y₀⁰ = 9244/32768 = 0.2821); per head/mode keys k_m = (w_sh_k·Y)·phase, memory M_{h,m} updated as EMA (v9: M ← (Mλ + (k x)(256−λ))>>8, λ per head) then delta rule (v6+ associative store).
- Evidence: v2–v8 update lacked the (1−λ) factor → DC gain up to 256×, Y₀⁰ constant saturates M by t ≈ 32, stall ≈ 4.15 BPB (v9 brief, VERIFIED-LOG); v9 backward omitted the U(1) sign on odd modes ("gradient ascent on 50% of SH modes", DOC-CLAIM).
- Status: live as the substrate of the associative store.
- What went wrong: unbounded integrator, sign bug, and the S² input is a frozen hash (L-08), so the SH basis is a fixed nonlinear feature of a random projection.
- Claims vs evidence: "SH memory organised by Hopf geometry" — **unsupported** (geometry untrained); the store itself works in unit tests only.
- Lineage: split-transport harmonic memory (Apr, L-13) → R4 (Dec).
- Lesson: Y_l^m evaluated at a point that carries no learned information is a polynomial feature map, nothing more.

<a id="L-GEOMETRY-12-full"></a>

#### L-GEOMETRY-12: SH sequence mixing — global Fibonacci-sphere SH mix and causal dyadic SH mixer

*Index row: [L-GEOMETRY-12](#L-GEOMETRY-12) · source: stage3/ledger-geometry.md*

- What: (a) `sh_mix.rs` places positions on S² by the Fibonacci lattice, c_lm = Σ_t x_t Y_lm(t), scale per degree, reconstruct; header: the operator "is global … leakage unless the operator is causalised" (rechecked UOR-Foundation/uor-r4@55cbc3b24 `sh_mix.rs:1-28`). (b) Causal form `dyadic_taps`: lags 1,2,4,… < n, weight K(2π·lag/n)·decay^lag with K(γ) = Σ_l (1/(l+1))(2l+1)/4π P_l(cos γ), normalised Σ|w| = 1 (`sh_mix.rs:260-289`); y_t = x_t + α·scale·unit(Σ_k w_k unit(x)_{t−2^k}).
- Evidence (DOC-CLAIM, OMEE): n = 512, 2 seeds: control 6.103, 8-tap box 5.948, **SH-4 5.917** (SH vs box −0.031, inside noise); later panel control 6.5309, Walsh all-+1 6.3470, SH 6.2706 at 1.14× vs 1.7× step cost; Cayley–Dickson 8.8487 (3.3× cost); FNet worse (6.624 vs 6.011); banded −1.02 was label leakage. **Recheck (new):** the taps at n = 512 are 0.166, 0.166, 0.165, 0.162, 0.152, 0.115, 0.031, 0.018, 0.026 for lags 1…256 (`geom6.py`) — a near-uniform average of x_{t−1..t−16} on dyadic lags; the SH content only shapes the tail. This explains why an all-+1 Walsh dyadic average matches it: same filter class.
- Status: kept as best mixer (late Nov); not in any served engine.
- What went wrong: the Fibonacci sphere is unused in the causal form; positions are put on a circle (γ = 2π·lag/n) and P_l is evaluated there; at d = 384 the readout analogue C_l^{(d−2)/2}(x)/C_l(1) → x^l collapses to cosine ("cosine similarity wearing a costume", OMEE).
- Claims vs evidence: "the one measured place where an SH operator beat alternatives" (r4labs-18) — **partly**: beats FNet and CD; ties box; Walsh-equivalent class; "advantage widens with n" — **untested/contradicted** (−0.186 at 512, −0.143 at 1,024, one seed).
- Lineage: FFT/FNet harmonic mix (uor-r4-code-18) → SH mix (1 Dec backend) → OMEE arms D/E (25–26 Nov).
- Lesson: a fixed zonal filter at dyadic lags is a smoothing prior; its win is "causal multiscale averaging", not spherical geometry.

<a id="L-GEOMETRY-13-full"></a>

#### L-GEOMETRY-13: Early spherical harmonics — Golden Harmonics and split-transport harmonic memory

*Index row: [L-GEOMETRY-13](#L-GEOMETRY-13) · source: stage3/ledger-geometry.md*

- What: (a) Golden Harmonics (19 Nov 2023 – 22 Jan 2024): Y_lm, l = 0…5 as cosmological epochs; `sh.py` sets "θ = π/4 if isprime(n) else π/2 # Example assignment". (b) Apr 2026 split transport: harmonic h = 1 replaced each step, h ≥ 2 blended; ε = 1 preserves higher harmonics exactly; readout of k mod 4 / mod 12.
- Evidence: (a) none quantitative; (b) "FULLY TRAIN-FREE EXECUTION WORKS" (ecd7dc6) then "TRIVIAL CARRIER — all cases confirmed" (f91a21a), case B 0.256, C.h3 0.329.
- Status: abandoned.
- Claims vs evidence: train-free geometric computation — **contradicted** (trivial carrier).
- Lineage: 27 Dec 2023 SH visualisation chat → 13 Jan 2024 "use spherical harmonics to describe the prime transformations" → Golden Harmonics → split transport (9 Apr 2026) → R4 hmem (L-11).
- Lesson: an exact harmonic channel stores what was put in and computes nothing; storage ≠ computation (the earliest instance of a recurring failure).

<a id="L-GEOMETRY-14-full"></a>

#### L-GEOMETRY-14: Hamilton (quaternion) gate

*Index row: [L-GEOMETRY-14](#L-GEOMETRY-14) · source: stage3/ledger-geometry.md*

- What: per 4-block, q = g/√(|g|²+10⁻¹²), out = q ⊗ u; |out| = |u|; exact backward ∂u = q̄⊗d, ∂q = d⊗ū, ∂g = (∂q − q(q·∂q))/r; discrete `DiscreteHamiltonGateV1` in M1.
- Evidence: proof (22 Oct, `L/r-hamilton-gate-suppression`): a norm-preserving gate cannot suppress amplitude outside its 10⁻¹² guard, and inside it attenuation forces a ~10⁶ Jacobian blow-up; offline sheet negative vs identity (3,908/14,287 identity reach); export gap 262–312 rows, float–integer top-1 agreement 17–20%.
- Status: kept in M1 as directional modulation; "the gate cannot gate".
- Claims vs evidence: "replaces sigmoid/SwiGLU gating" — **contradicted** by the proof.
- Lineage: D25 bans rectified-square G1 → G2 Hamilton gate (Oct) → FBS FF block.
- Lesson: unit quaternions rotate; gating needs a radial (gain) channel — the gain–shape split again.

<a id="L-GEOMETRY-15-full"></a>

#### L-GEOMETRY-15: Quaternion-valued (Hamilton-block) weight matrices

*Index row: [L-GEOMETRY-15](#L-GEOMETRY-15) · source: stage3/ledger-geometry.md*

- What: projection matrices whose 4×4 blocks are L(a,b,c,d) (left multiplication): 4× fewer weights at equal width, same 16 MACs per block.
- Evidence (rechecked `archive/labs/quaternion-weights-2026-10-11/README.md`): Q256 1.4959 BPB beats dense of equal total params D152 1.513594 by 0.018 (noise 0.002929); vs dense of equal width +0.088; weight bytes/token 8.55 MB vs 8.62 MB. RECHECKED-OK.
- Status: KEEP 11 Oct; dormant after D25/D32 bans on float dense contraction; "spin-native weights" READY (D74).
- Claims vs evidence: "saves weights, not arithmetic" (core docs) — **supported**.
- Lineage: Hamilton-block maps → icosian snaps (L-19).
- Lesson: structure buys quality per byte at bandwidth-bound sizes; it is the right host for an S³ codebook.

<a id="L-GEOMETRY-16-full"></a>

#### L-GEOMETRY-16: Quaternion / 2I state transport, A5 lanes, holonomy lanes

*Index row: [L-GEOMETRY-16](#L-GEOMETRY-16) · source: stage3/ledger-geometry.md*

- What: state lane h_t = q_t ⊗ h_{t−1}, q_t ∈ 2I chosen by the input; 2I/{±1} ≅ A5 non-solvable, so one lane tracks the A5 word problem (NC¹-complete, Barrington), beyond diagonal SSMs (TC⁰, arXiv 2404.08819); served as state = T[state, token] (one byte, two reads). Holonomy lanes: F_{p,b} = COMPOSE[u·64 + F_{p−1,b}] in the Cl(0,6) group, relative holonomy by two reads (`PositionHolonomyV1`, #2843, in M1).
- Evidence: sandbox (DOC-CLAIM): free parameterisation exact at L = 512 in 3/5 seeds; near-identity init q = normalize(e0 + 0.1·raw) 0/4 ("rotations near the identity commute to first order"); Householder pair 0.71 ± 0.20; snapped to 2I 4/5 runs exact to 4,096 while float drifted to 0.62–0.74; WikiText-2 bytes: diagonal 1.869 bpb, quaternion 1.881, STE-snapped 1.984. Repo B1 (rechecked `archive/evidence/b1-finite-group-lanes-2026-09-27.json`): Stage B "FAIL (per-seed gates: seed 3 A5 0.039 at position 128, text dNLL +0.121)"; quaternion mean Δ vs none +0.027 nats, phase +0.079, reflection pair −0.0017; replication `pass = False` (`b1-closure`). RECHECKED-OK. Sept stack: quaternion transport beats identity 0.071/0.077 nats (2 seeds), 2I read kernel HARM.
- Status: abandoned for serving (B1 kill 28 Sep: "retire the geometric (2I) claim from the serving path; keep geometry as codebook and addressing infrastructure"); holonomy lane pre-registered, off path.
- Claims vs evidence: "exact non-abelian state tracking" — **supported** on synthetic tasks; "helps language modelling" — **contradicted** at the tested scale; "unique power" — **contradicted** (two reflections match it).
- Lineage: knowledge-base Role 1 (Sept) → 25 Sep review → B1 (27–28 Sep) → geometric stack quaternion scan (9 Oct) → holonomy lanes (Nov).
- Lesson: the theorem-backed role of 2I is exact cheap serving of group state; next-token loss on text does not reward it.

<a id="L-GEOMETRY-17-full"></a>

#### L-GEOMETRY-17: ℤ[φ] arithmetic — exactness no-go, golden integers, golden radial bridge, 17-root snap

*Index row: [L-GEOMETRY-17](#L-GEOMETRY-17) · source: stage3/ledger-geometry.md*

- What: (i) no-go: any 0 < |λ| < 1 in ℤ[φ] is expanding in the Galois conjugate (λ = φ⁻¹ ↦ −φ), so coefficients grow ~log₂φ = 0.694 bits/step (rechecked: after 40 steps of ×φ⁻¹ the coefficients are Fibonacci numbers ~2^26.6, 0.665 bits/step → 0.694 asymptotically); dyadic 2^−k fails by denominators; so decay must round each step and exactness exists only for pure group lanes. (ii) Golden integers: (a,b)φ → (b, a+b), φ⁻¹: (b−a, a) (one add) — "golden radial shells". (iii) Golden radial bridge R_φ(z) = φE(z): direction-preserving, moves only the shell. (iv) LexLean 17-root icosian snap with exact √5 comparisons (`belowDSqrt5`: 5a² < d).
- Evidence: no-go Derived (DOC-CLAIM, review §2.4) and RECHECKED-OK numerically; golden bridge `IMPLEMENTED_SUBSTRATE`, "no language result"; shell routing deferred (16 Nov).
- Status: theory live; golden shells retained research code; bridge "a level or scale, not a route".
- Claims vs evidence: "exact Z[φ] arithmetic can carry the model state" — **contradicted** for any decaying state.
- Lineage: owner's "hopf golden ratio complex-riemannian bridge" (28 Oct) → ADR-0003 → pipeline-map re-read; LexLean R4-20/27.
- Lesson: exactness and forgetting are incompatible in a ring with a unit of norm −1; choose group lanes (exact) or rounded lanes (decaying), never both in one register.

<a id="L-GEOMETRY-18-full"></a>

#### L-GEOMETRY-18: 2I / 600-cell as finite state, placement and transport snap

*Index row: [L-GEOMETRY-18](#L-GEOMETRY-18) · source: stage3/ledger-geometry.md*

- What: 120 unit icosians, coordinates (a + bφ)/2, a,b ∈ {−2..2}; exact product/inverse tables; uses: byte leaf `prime % 120` placement (Aug), Hamming signatures over 120 hemispheres, causal least-cost path attention over 2I (#969), signed-H4 angular selectors (T9), flock read (vertex + 12 neighbours), icosian snap of the FBS rotation logits (S1.4: score A + Bφ by shifts, sign pruning to 3–5 of 17 candidates, `stack/kernels.rs:1095-1135,1462-1475`).
- Evidence: 600-cell facts RECHECKED-OK (120 = 24 + 96, closed, degree 12, 720 edges, 9 classes; 15 Q₈-cosets × 8 with intra-coset inner products {0, −1}, so no 600-cell edge inside a coset). #969: matched-history fixtures decode correctly but every transfer beyond the fixture 0/6; placement 8.37% < shuffled 8.38%; T9: geometry-disabled ≥ full; paired-H4 capacity FAIL 282/512 vs 308; flock selects the right fact 494–504/512 but answer accuracy 0.023 vs 0.90 bar; FBS serving 272 → 3,042 → 4,829 tok/s after shift Hamilton products and D80/D81 integer multiply (VERIFIED-LOG, Apple M1).
- Status: icosian snap live in the FBS stack engine (refused by the LUT facade); placement superseded.
- Claims vs evidence: "2I placement gives semantics" — **contradicted** ("lexical-to-H4 placement remains identity-derived"); "multiplier-free exact transport" — **supported** (but serving later allowed hardware multiply because table products were slower).
- Lineage: Aug placement → #969 (Aug) → T9 (Sep) → D32 discrete substrate (13 Oct: "spiralcore preserves the e8 geometry through transport") → FBS stack (Oct–Nov) → R4 120 experts (L-10).
- Lesson: 2I is an excellent exact *codebook*; as a hash-based placement of tokens it carries no meaning.

<a id="L-GEOMETRY-19-full"></a>

#### L-GEOMETRY-19: Icosian weight quantization (single / pair / mantissa / activation snap; QAT vs post-hoc) — the measured nanoquantization line

*Index row: [L-GEOMETRY-19](#L-GEOMETRY-19) · source: stage3/ledger-geometry.md*

- What: each quaternion weight (L-15) → scale × unit icosian; variants: single icosian; residual **pair** of icosians; norm as 2^e, f32, or 2^e·{1,1.25,1.5,1.75} (2-bit mantissa); activations snapped to the same set. A block product becomes a Cayley-table read plus a shift.
- Where (rechecked UOR-Foundation/uor-r4@55cbc3b24): `archive/labs/icosian-qat-2026-10-11`, `icosian-pair-…`, `icosian-mantissa-…`, `activation-snap-…` (README + result.json + score.py).
- Evidence (RECHECKED-OK): post-hoc single icosian +0.141 BPB (mean cosine 0.965), + activation scale +0.265, + full activation snap +0.475; trained in (STE): QSe (2^e norm) +0.140, QSf (f32 norm) +0.103 vs Q256c 1.4944; pair + f32 norm +0.016; pair + 2^e +0.071; **pair + 2-bit mantissa (QM2) 1.5148 vs dense-equal-params D152 1.5136 (+0.0012)**; activation snap on QM2: post-hoc +0.0196, STE +0.0231; stored exponents span 2^−9…2^−2 (3 bits) → single snapped quaternion 10 bits vs 128; QM2 ≈ 19–20 bits per quaternion (~5 bits/weight). Snap kernel moved on-device: 122,000 vs 15,600 tok/s.
- Baseline: float quaternion Q256c; dense D152 at equal params; noise 0.0041 (QAT), 0.0029 (quaternion study).
- Status: dormant after D25/D32 (float dense contraction banned 12–13 Oct); single-icosian archived negative; next rungs (soft-to-hard schedule; table kernel for exact × exact block products) never run.
- Claims vs evidence: "QM2 is level with dense at equal parameters" — **supported**; "training the snap in does not recover it" — **partly**: true for the 2^e-norm arm (QSe 0.0025 better than post-hoc, < 2×noise), but the lab compared QSe with a post-hoc probe that kept an f32 norm; the like-for-like f32-norm arm recovered 0.038 of 0.141 (QSf +0.103) — RECHECKED-DIFFERS (interpretation); "multiplier-free weights" — **partly**: weight side only, activations float, served kernel never built; "~5× compression" (core-19) — **supported** (≈19–20 vs 128 bits per quaternion; ≈6.4×).
- Lineage: spin-native weights idea (Oct) → 11 Oct lab chain (quaternion → QAT → pair → mantissa → activation) → D74 READY (24 Oct) → never served; descendant: ternary core (L-30) took over as "nanoquantization".
- Lesson: on S³, a one-element snap (15° cells) is too coarse; a two-term expansion plus a short exact gain set reaches dense quality. The data structure works as a weight codebook; it was abandoned for rule reasons (float bans), not for quality.

<a id="L-GEOMETRY-20-full"></a>

#### L-GEOMETRY-20: 600-cell q/k codebook (Role 2) and equivariant quantized transport (Role 3)

*Index row: [L-GEOMETRY-20](#L-GEOMETRY-20) · source: stage3/ledger-geometry.md*

- What: q·k = Σ_b |q_b||k_b| Re(q̂_b⁻¹k̂_b) over 12 ℍ-blocks; snap q̂_b, k̂_b to 2I, norms to a few bits; score = Σ LUT[‖q_b‖,‖k_b‖]·c(class(q̂_b⁻¹k̂_b)). Role 3: keys as 2I indices transported by 2I via Cayley-table permutation (Q(gx) = gQ(x) holds only for group-closed codes).
- Evidence: identity RECHECKED-OK (numeric, B = 12); S³ snap stats mean 14.76°, max 22.2°, MSE 0.0705 vs k-means-120 0.0720, random 0.105 — RECHECKED-OK for 2I (exact covering radius 22.24°); review: ℤ[φ] LUT scorer recall@10 0.483 vs float 0.482; quantizing the query costs ~0.12 recall@10 for every codebook ("keep the query full precision").
- Status: proposed (Rung 0.5/2/3); never built in a model.
- Claims vs evidence: "the concrete mechanism by which S³ geometry serves as a quantization data structure" (knowledge-bases) — **supported mathematically, untested in a model**.
- Lineage: #1014/#1017 R4-block float transformer (Aug) → D8 roles (Sept) → not carried after 26 Sep direction change.
- Lesson: this is the cleanest statement of "Hopf/SH as data structure" and the most important untested item (C2 above).

<a id="L-GEOMETRY-21-full"></a>

#### L-GEOMETRY-21: Gain–shape x = r·u on S³, HQMQ prior art, and the claude-536 Hopf weight code

*Index row: [L-GEOMETRY-21](#L-GEOMETRY-21) · source: stage3/ledger-geometry.md*

- What: quantize r and u separately; u on a finite S³ code (2I/600-cell, 24-cell, E8 = H4 ⊕ φH4) or on a grid in Hopf coordinates. Same (r,u) object served four roles in the lineage: compression, address ((shell, sector)), key, and (missing) dynamics r·e^{iθ}-style decay + rotation (review §8.1).
- Where: uor-r4 `archive/handoff/cloud-20260928/sandbox/draft/FINAL_committed.md` §2.1, §6.1, §8.1; `sandbox/reports/quant.md`; claude-536 commit c5a643d8f `crates/uor-r4-moe-convert/src/hopf.rs` (8 Dec; rechecked header: Walsh–Hadamard rotation per 128-group, blocks of 4, (h, Δ, ψ) uniform grids, r/s on Lloyd levels, bits (rb+hb+db+fb)/4 + 16/128).
- Evidence: review (DOC-CLAIM, sandbox): MSE/dim at 2 b/dim on Gaussian: scalar 0.117, 600-cell gain–shape 0.107, unconstrained 4-D VQ 0.098, E8P 0.089, Shannon 0.0625 — RECHECKED-OK (my 0.1071 / 0.1175); vs TurboQuant-MSE +0.19/+0.30/+0.24/+0.64/+0.93 dB at 1.5–4 b/dim; D4 +0.6–0.7, E8 +0.85–1.22 dB; dropping the radius costs 2–4 dB. claude-536 commit message: Hopf-grid relative MSE 0.135/0.039/0.011 vs rotated scalar Lloyd–Max 0.115/0.034/0.0095 at 2/3/4 b/w — RECHECKED-OK (my grid 0.132 at 2 b/w). HQMQ (arXiv 2605.27646, MIT/IBM, May 2026) — RECHECKED-OK via paper: 24-cell (2T) primary × random secondary unit quaternions, multiplicative codebook q_p·q_s, separate 3–6-bit radius, KV cache, ~5 bits within 0.02–0.03 ppl on Mistral-7B/Qwen3-8B, calibration-free.
- Status: never integrated as designed; the 600-cell code (the better one) was never built for weights; the Hopf-grid code was built and lost to scalar.
- Claims vs evidence: "TurboQuant in 4-D, keep the radius" as a novel idea — **contradicted** (HQMQ, IsoQuant, PolarQuant prior art); "about 1 dB of headroom over scalar" — **supported** (600-cell); "Hopf coordinates are the natural quantization chart" — **contradicted** by claude-536's own measurement (grid cells are slivers; see A5).
- Lineage: AMR/TurboQuant observation (Mar) → owner's "keep the radial direction" (Sept) → 25 Sep review → contests 28–29 Sep (gain dropped) → 8 Dec "what happened to the turboquant 4d idea?" → claude-536 Hopf code → Gemma QAT instead.
- Lesson: keep the gain; code the shape with a group orbit, not a coordinate grid; 4-D is a weak block — use E8 (8-D) or trellis codes if compression is the goal.

<a id="L-GEOMETRY-22-full"></a>

#### L-GEOMETRY-22: Golden-gate rotation codebooks

*Index row: [L-GEOMETRY-22](#L-GEOMETRY-22) · source: stage3/ledger-geometry.md*

- What: words c₀Tc₁…Tc_t over the icosahedral group, T = (2+φ)i + j + k (norm 7+5φ), Parzanchevski–Sarnak (arXiv 1704.02106); exact in ½ℤ[φ] after scaling.
- Evidence (DOC-CLAIM): level 1 = 3,600 rotations; covering mean 9.32° vs 8.83° random, max 30.5° vs 22.8°; near identity mean 13.4° vs 10.0° random.
- Status: abandoned 25 Sep ("exact algebra and navigability, not better compression … hole near the identity").
- Claims vs evidence: primes give geometric codes — **partly** (navigability yes, compression no).
- Lesson: the one rigorous role for primes in this geometry is a navigable rotation hierarchy, and it loses to random codebooks for small rotations.

<a id="L-GEOMETRY-23-full"></a>

#### L-GEOMETRY-23: Cayley–Dickson and octonions

*Index row: [L-GEOMETRY-23](#L-GEOMETRY-23) · source: stage3/ledger-geometry.md*

- What: R→C→H→O doubling (`cayley_dickson.rs`, not compiled); `octonion.rs` (Dec 1, 9 tests): Re(a·b̄) = ⟨a,b⟩, |a·b̄| = |a||b|, structure constants ±1/0; SpiralCore v63 Fano orientation (124)(235)(346)(457)(561)(672)(713) giving L_a with L_a² = −I, anticommuting (Cl(0,7)); octonion-signed binding e_a e_b = ±e_{a⊕b} (design); CD transport mixer (q·k̄)·v at dyadic lags.
- Evidence: CD morphism term "executed 0 times out of 1,998 before its removal" (#400); collaborator orientation (123)(145)(167)(246)(257)(347)(356) fails alternativity, (e₁+e₂)(e₄+e₇) = 0 (9 Oct review); CD mixer 8.8487 vs SH 8.4660 at 3.3× cost, "Recorded as closed"; signed binding never run.
- Status: octonion research option; CD abandoned.
- Claims vs evidence: "octonion packing on Z/2²⁵⁶" — **contradicted** (not a normed division algebra); octonion binding beats XOR — **untested**.
- Lesson: non-associative algebras break the composition laws that make table serving exact; transport(q,k,k) = |k|²q makes CD attention degenerate when value = key.

<a id="L-GEOMETRY-24-full"></a>

#### L-GEOMETRY-24: Cl(0,6) 64-element group, E8 as 15 orthogonal frames of 16, anchor orbit, 64 actions

*Index row: [L-GEOMETRY-24](#L-GEOMETRY-24) · source: stage3/ledger-geometry.md*

- What: B_ij = L_iL_j (1 ≤ i < j ≤ 6) are signed permutation matrices, B² = −I; they generate a group of order 64 = {±e_S: |S| even}; it preserves the 240 E8 roots and splits them into 15 orbits of 16, each an orthogonal frame (±√2 × orthonormal basis), stabiliser order 4. R4/uor-r4 M1 uses one frame (anchor orbit of (1,1,0,…), doubled [2,2,0,…]) with BFS tables; LexLean formalises 64 actions and the 16-root orbit ("not the complete E8 root system"), 774 controls. M6 multi-digit arithmetic encodes digits as anchor roots with ternary carry. Half-integer roots: ‖x−y‖² = Hamming(signbits).
- Evidence: RECHECKED-OK (order 64; 15 × 16; frames: doubled inner products {0, −8}; Hamming identity on all 128² pairs) with my own script (`geom2.py`), independent of SpiralCore's.
- Status: live (M1 routing atlas).
- What went wrong: "15-edge graph" — only 9–13 distinct targets per root; only one of the 15 frames used ("coverage of all 240 roots never tested"); in M6 the integer u_k = r_a + s·r_b + c_in decides the arithmetic, the root only relabels it (geometry as carrier, inferred).
- Claims vs evidence: "spiralcore preserves the e8 geometry through transport" (owner, 13 Oct) — **supported** for this group (it preserves E8); "E8 transport computes" — **unsupported**.
- Lineage: SpiralCore v63–v69 (owner, Sep–Oct) → uor-r4 `spiralcore_operator.rs` (9–12 Oct) → M1 discrete trunk → LexLean R4-02 (Nov).
- Lesson: the 15-frame decomposition is a natural 4-bit-per-frame quantizer and a 15-way index that was never used; the one frame used is a 16-symbol alphabet, which is small.

<a id="L-GEOMETRY-25-full"></a>

#### L-GEOMETRY-25: E8 = H4 ⊕ φH4 and the several E8 realisations

*Index row: [L-GEOMETRY-25](#L-GEOMETRY-25) · source: stage3/ledger-geometry.md*

- What: (a) icosian E8: 2I ∪ φ·2I with ⟨x,y⟩ = 2·(rational part of Re(xȳ)) (core-42, CHARTER §3.1); (b) standard D8 ∪ (D8 + ½·1) coordinates (SpiralCore, uor-matmul, LexLean Atlas); (c) "Atlas inside E8" naming in uor-addr ADR-061 (CS-G2…CS-E8 are byte normal forms: lex-min, complement, mod-9 tag, S₄ orbit, identity).
- Evidence: (a) RECHECKED-OK (240 elements, norm 2, profile 1/56/126/56/1 from every element); (b) standard; Atlas proofs: |R| = 240, |K| = 120, srg(120,56,28,24), |Aut| = 348,364,800 = |W(E8)|/2, 3,150 D4 subsystems (prism-lexlean, VERIFIED-CODE); Atlas has no Hopf/sphere/quaternion content (grep). "A map between the two E8 realizations that carries the actions: not established" (uor-r4 anchors.rs header).
- Status: definitions live; no bridge.
- Claims vs evidence: ADR-061 "five categorical operations on the Atlas image inside E₈" — **unsupported as Lie theory** (names only); "12288 belt" — definitional product, not an E8 invariant.
- Lesson: state which E8 a component uses; the icosian E8 carries 2I actions, the D8 coset E8 carries Cl(0,6) and Weyl actions, and nothing in the repos maps one onto the other with the actions intact.

<a id="L-GEOMETRY-26-full"></a>

#### L-GEOMETRY-26: E8 lattice codebooks for weights and stores

*Index row: [L-GEOMETRY-26](#L-GEOMETRY-26) · source: stage3/ledger-geometry.md*

- What: (a) uor-matmul `E8_I8: [[i8;8];256]` = E8 × 32 sorted by norm, truncated to 256; tabulated path T[i][p][c] = Σ_t A[i,pBk+t]·decode(c,t) so the column loop is one read + one add per codeword. (b) hologram-compute `e8cb`: one u8 index per 8 weights through a widened LUT into exact i32 W8A8. (c) uor-r4: E8-256 store vs sign code (#395), E8 spatial-group store (#403), residual E8 snap (#404), E8 block codes (26 Sep), B3 RHT + E8P weight codecs on SmolLM2-360M (29 Sep).
- Evidence: (a) shell census RECHECKED-OK: 1 origin + 240 roots + 15 of the 2,160 norm-4 vectors; entries {0, ±16, ±32} (so the table build is shifts for E8 codes); tabulated path 2.6–7.2× its own AVX2 path on pre-decoded weights (DOC-CLAIM, `open`). (b) e8cb 2.16× i8 native when DRAM-bound, i8 wins cache-warm; cross-lane hash identical; no model ever quantized (DOC-CLAIM). (c) E8-256 recall@10 0.634 vs sign 0.541 at 288 bits; E8 group store negative; "in a language model, E8 trained worse than sign bits"; B3 (rechecked `archive/evidence/b3-e8-smollm2-360m-2026-09-29.json`): ΔNLL RTN-4 +0.071, RHT-RTN-4 +0.116, RHT-RTN-3 +0.728, **RHT-E8P-2 +11.60, E8P-3 +4.96, E8P-4 +3.69**; kill triggered (excess 4.89 nats). **The B3 encoder is a heuristic that "evaluates at most 512 candidate codewords out of 65,536 … NOT guaranteed to find the true nearest codeword"** (rechecked `crates/uor-r4-training/src/b3_e8_codecs.rs:209-219`), row scale fixed at rms·0.7071, and E8P at 4 bits being 5× worse than scalar at 3 bits is a sanity failure — RECHECKED-DIFFERS: B3 measured a defective encoder, not E8.
- Status: (a)(b) live kernels, not used by R4; (c) abandoned.
- Claims vs evidence: "E8 snapping guarantees zero-collision quantization" (wasm-chat docs) — **contradicted**; "E8 lattice quantization is 4.89 nats worse than RTN" (archive-26) — **unsupported** (implementation defect); "E8 codes win at equal bits on storage, lose in an LM" — **supported** for the store tests.
- Lineage: #395 (Aug) → uor-matmul E8 (Jul–Aug; #622 standing decision: any future static E8-256 store adopts `uor_matmul_codec::e8`) → hologram e8cb (9 Jul) → B3 (29 Sep) → 8 Dec E8/TurboQuant proposal (L-33).
- Lesson: E8 is the right block size for compression (literature: QuIP#), but the one weight test used a broken encoder; the valid evidence is store-level only.

<a id="L-GEOMETRY-27-full"></a>

#### L-GEOMETRY-27: Fixed H4/E8 addressing codebooks vs k-means (D5 contest, 28 Sep)

*Index row: [L-GEOMETRY-27](#L-GEOMETRY-27) · source: stage3/ledger-geometry.md*

- Evidence (RECHECKED-OK `archive/evidence/addressing-contest-2026-09-28.json`): recall@1 oracle 0.993, k-means-120 0.9813, **h4-rht 0.9696** (−1.17 pt, outside the 1-pt bar on the full tail, inside on the ≥32-token slice 0.6 pt), e8-rht 0.945, sign4 0.8977; "H4/E8 decode to unit-norm roots and k-means to raw centroids; no gain channel in any arm; the geometric-versus-ordinary contrast is confounded by magnitude".
- Status: NOT QUALIFIED ("retires this index configuration … does not disprove geometric mechanisms").
- Lesson: compare codebooks with the same gain channel; otherwise the test measures magnitude.

<a id="L-GEOMETRY-28-full"></a>

#### L-GEOMETRY-28: E8 orbit memory in place of the MLP

*Index row: [L-GEOMETRY-28](#L-GEOMETRY-28) · source: stage3/ledger-geometry.md*

- What: two 8-D query halves → nearest E8 root in O(8); candidates = the 16-root Cl(0,6) orbit; 240² slots; top-8 read weighted by rank table × σ(βs+γ).
- Evidence (RECHECKED-OK `archive/labs/e8-orbit-memory-2026-10-11`): D256 dense 1.4078 BPB; learned product keys +0.010; **E8h (half the layers) +0.033**; E8a +0.116; orbit entropy 3.85–3.87/3.91 bits. Nov FBS E8 address memory 188→218, 225→254 exact replies of 1,108.
- Status: PARKED.
- Claims vs evidence: "fixed E8 geometry is credited" — **contradicted** ("P beats E8h by 0.023, about 4× the noise").
- Lesson: fixed lattice keys address well (healthy entropy) but learned keys store better.

<a id="L-GEOMETRY-29-full"></a>

#### L-GEOMETRY-29: R4 E8 CSR cell readout

*Index row: [L-GEOMETRY-29](#L-GEOMETRY-29) · source: stage3/ledger-geometry.md*

- What: v2/v3 readout: pick top-2 of 256 "E8 cells" (cell = token/16), then score 16 candidates each.
- Evidence: top-2 cell hit 15.7% (VERIFIED-LOG); "17% E8 cell-routing bottleneck" (v4 brief); replaced by exact argmax over 4,096 rows (UORL v4, d6fc671).
- Claims vs evidence: "E8 cells" — **contradicted** (cells are token-id buckets; no lattice involved).
- Lesson: a name is not a structure (s2-origin "name before structure").

<a id="L-GEOMETRY-30-full"></a>

#### L-GEOMETRY-30: Ternary bit-plane popcount arithmetic

*Index row: [L-GEOMETRY-30](#L-GEOMETRY-30) · source: stage3/ledger-geometry.md*

- What: w ∈ {−1,0,1} as planes P, N (P∧N = 0); for binary x, Σw_ix_i = popcnt(P∧x) − popcnt(N∧x); multi-bit x by planes Σ_b 2^b(…). Instances: R4 3-plane signed INT4 activations with 4 popcounts per plane (`TernaryBitPlaneMatrix`, rechecked doc comment `lib.rs:298-300`); uor-r4 exact popcount layer with both gradients (44.2M-param dense ternary core); D97 `UORTRN01` server (8 unsigned planes, AND+popcount, not XOR); R4 WASM `i8x16.popcnt` Horner kernel with relaxed-SIMD float FMA scaling.
- Evidence: popcount identity "5,000 random trials, exact every time" (GH#2263); core forward/grad_w error 0, grad_x 1.3e-5, 0.134 ms (13.6 GMAC/s); ternary core 5.4984 bits vs sheet 5.6238, bits rise after ~4k steps; D97 server 1,014–1,094 tok/s (Ryzen 9 9950X, one thread, target-cpu=native), integer vs float next token 254/256, 220/225, 217/220, greedy text identical 2/10, 3/16; chat 0/8 (VERIFIED-LOG); R4 init bug E[w] = +0.25 on every matrix v1–v9 (VERIFIED-LOG), LCG bit-0 alternation then SplitMix64 fix.
- Status: live (R4, D97, ternary core).
- Claims vs evidence: "XOR/popcount" (survey wording) — **partly** (AND+popcount for ternary × binary; XOR gives Hamming, not the dot); "served layer in {−1,0,1} is not a matmul" (D97 reading of CHARTER §3.3) — a definitional ruling, not a result.
- Lineage: N3mesis XOR review (9 Oct) → D74 READY (24 Oct) → ternary core (late Nov) → D97 (7 Dec) → R4 (Dec).
- Lesson: ternary is the quantization that actually shipped; it has no geometric content, and every line that used it trained in float and served in integers with a per-token seam.

<a id="L-GEOMETRY-31-full"></a>

#### L-GEOMETRY-31: STE / QAT training methods and their failures

*Index row: [L-GEOMETRY-31](#L-GEOMETRY-31) · source: stage3/ledger-geometry.md*

- What: (a) R4: AdamW on float shadow weights, CUDA "Q15 bit-plane commit" STE each step, row-scale caps (v12/v14), BPTT through SH memory. (b) D97 `uor-r4-ste-train`: candle port of the MatMul-free LM (arXiv 2406.02528), BitLinear modes Ste/Capture/Frozen (Frozen allows finite-difference checking of the STE gradient, Gate G), 1.5-entmax Fenchel–Young loss, gates z²/(1+z²). (c) Sept: 4-bit QAT recipe; D4 geometric S1 QAT. (d) 3 Nov: "QAT stand-in omitted PRODUCT_EXP = −32 (gradient wrong, 8.6×)". (e) Nov: quantized readouts trained on 64 selected candidates.
- Evidence: (c) 4-bit QAT rejected (+0.059/+0.080 > 0.05); **D4 S1 QAT: exported 4-bit integer engine within +0.0106 nats of its float model (gate 0.02), bit-identical to NEON**; dialogue QAT +0.0032 nats but greedy agreement 5/58 (needs 29) (DOC-CLAIM). (d) SESSION. (e) ternary popcount readout 8.6591 bits / top-1 103 / 6% served↔dense recall vs fp32 5.9155 / 303 / 96% ("disagrees with its own dense path on 94% of rows while train loss was lower"); int8 per-row readout 5.8358 (better than fp32); int8 core 0/2033 (does not train). (b) TinyStories 61.27% next-token; chat 0/8.
- Status: R4 STE live; D97 live; others superseded.
- Claims vs evidence: "train = serve bit-identical" (D85) — **partly** (per token yes; greedy text diverges after one pick difference: 2/10, 3/16); "QAT recovers quantization loss" — **mixed**: yes for 4-bit S1 (+0.0106), no for single icosian and activation snaps (L-19), harmful for candidate-only readouts.
- Lesson: STE works when the quantization grid is fine relative to the weight distribution (4-bit, two-term icosian) and fails when it is coarse (one icosian, ternary readout); and QAT measured by loss on a subset can destroy agreement on the full output.

<a id="L-GEOMETRY-32-full"></a>

#### L-GEOMETRY-32: Gemma-4 E4B 1.58-bit QAT detour (Tsallis-16)

*Index row: [L-GEOMETRY-32](#L-GEOMETRY-32) · source: stage3/ledger-geometry.md*

- What: every linear → `TernaryLinearQAT` (per-32 block scale mean|w| or max|w|/7, STE blend α ramped to 1), 6-bit activation STE, Tsallis-16 attention u = clamp(1+(z−z_max)/16, 0, 1), w = u¹⁶/Σu¹⁶; PagedAdamW8bit; KL recovery to a cached FP16 teacher; export UOR4 v3 + D11 draft table.
- Evidence (VERIFIED-LOG, r4): zero-shot ternary = gibberish; Tsallis path received attention_mask = None → no causal mask, loss "collapsed to 0.005" by copying the future; after fix leak 0.0, loss 4.07 → ~1.7; 871–893 tok/s training, 17.36 GB; step 8,000 loss 2.15, export 2,818,639,612 B, SNR 5.59 dB, sparsity 30.8%, probes 4/6; KL pass 6/8.
- Status: abandoned 11 Dec 16:19 ("switching from the Gemma-4 dense QAT detour to our 100% native UOR-R4 architecture").
- Claims vs evidence: 1.58-bit QAT of a pretrained dense model recovers it — **partly** (6/8 probes, no held-out metric).
- Lesson: a custom attention kernel must be tested for causal leakage before any loss is believed; QAT of a float backbone contradicts the no-matmul charter and was dropped for that reason (inferred).

<a id="L-GEOMETRY-33-full"></a>

#### L-GEOMETRY-33: Qwen3.6-35B-A3B ternary conversion and the "TurboQuant 4D" request (8 Dec)

*Index row: [L-GEOMETRY-33](#L-GEOMETRY-33) · source: stage3/ledger-geometry.md*

- What: stage-0 gate ‖Δconv − Δref‖/‖Δref‖ ≤ 0.05 per block with entmax-1.5 routing; then claude-536's Hopf weight code (L-21).
- Evidence: G0 0.517 / 0.544 vs 0.05 FAIL; arm 2 stopped at step 800 (val 0.42 vs 0.05): "ternary rounding of trained weights is the failure" (commits 82fb0e5a4, 068244da1); Hopf code worse than rotated scalar (c5a643d8f).
- Status: abandoned 8 Dec 18:06 for the Gemma plan.
- Lesson: ternary post-training rounding of a large MoE fails by an order of magnitude; the geometric code tried as a rescue was the weaker (grid) variant.

<a id="L-GEOMETRY-34-full"></a>

#### L-GEOMETRY-34: Geometry-as-decoration engines

*Index row: [L-GEOMETRY-34](#L-GEOMETRY-34) · source: stage3/ledger-geometry.md*

- What: (a) uor-r4-wasm-chat: 512-d VSA, projection to 8-D, E8 nearest-point snap, CORDIC Q16 Hopf angles, around Qwen-2.5-0.5B-class transformer weights. (b) LexLean UORR4V14 "Hopf–Poincaré–Zeta–Icosian engine": Hopf spinor cells over 16 orthants, Poincaré shell, 120-vertex icosian snap, 64 zeta phases, over bigram counts of 8 hard-coded self-descriptive paragraphs.
- Evidence: (a) WebGPU tok/s figures are hard-coded literals (`benchmark_geometric_core.rs:138-151`), `score_candidates_json` has no caller (VERIFIED-CODE); (b) VERIFIED-CODE; "10,000+ tok/s" is emission of counted continuations.
- Status: superseded.
- Claims vs evidence: "zero-collision topological quantization" — **contradicted**; "recompiled Qwen3" (V14 name) — **contradicted**.
- Lesson: geometry wrapped around a model that does the work is decoration; the audit test is "remove the geometry and see what changes".

<a id="L-GEOMETRY-35-full"></a>

#### L-GEOMETRY-35: Exact Clifford object store with U(1) speaker isolation

*Index row: [L-GEOMETRY-35](#L-GEOMETRY-35) · source: stage3/ledger-geometry.md*

- What: hash table keyed by SplitMix64 over carrier planes + S³ state + Cl(0,6) frame + token; `recall_exact` requires same speaker (U(1) phasor test) with Hopf S² geodesic tie-break; recalled token +2048 logit.
- Evidence: Rung 1 recall 100% at 64…4,096 tokens, 0 cross-speaker leaks, store-off 0% (VERIFIED-LOG) — at every stage incl. 20-step smoke models.
- Status: live.
- Claims vs evidence: "network recall" — **unsupported** (the test measures the hash table).
- Lesson: a deterministic lookup bolted to the logits cannot rank models; geometry in the key adds nothing a hash lacks.

<a id="L-GEOMETRY-36-full"></a>

#### L-GEOMETRY-36: ℝ⁴ / H⁴×H⁴ precursors

*Index row: [L-GEOMETRY-36](#L-GEOMETRY-36) · source: stage3/ledger-geometry.md*

- What: (a) "R4 spinning-top": n ↦ n^ρ(c₁,c₂) ∈ ℂ² ≅ ℝ⁴ with c_j = mean of e^{2πin/m} over moduli, precession/nutation along primes, permutation-tested against zeta frequencies (16 Feb 2026) — the first mathematical "R4". (b) H4×H4 coupled field / Geometry Router (Mar). (c) Product H⁴×H⁴ field with discrete complex route keys.
- Evidence: (a) p = 0.111 = 1/9 with 8 permutations; IID-shuffle null destroys autocorrelation (z saturates at 25) — invalid test (prime-analysis, inferred from code). (b) one number: set_num_threads(1) 1.87× (DOC-CLAIM).
- Status: abandoned.
- Lesson: "R4" began as ℝ⁴ = ℂ², which is exactly the space where the Hopf map lives; the later quaternion work is the coherent form of that intuition.

### Theme MODELS

<a id="L-MODELS-01-full"></a>

#### L-MODELS-01: ψ-era / Golden-harmonics predictors (2023 – Mar 2026)

*Index row: [L-MODELS-01](#L-MODELS-01) · source: stage3/ledger-models.md*

- What it is: not language models. Golden Harmonics (Nov 2023 – Jan 2024) assigns Y_lm angles by primality (θ = π/4 if prime else π/2) with no fitted model; the ψ-residual work fits a phase-modulated Cox/logistic predictor λ(x) = (1/log x)(1+α g(θ(x))) on Hilbert phase, and ML prime-gap regressors (tree MSE ≈16.99, RF 16.01, GBM 11.35).
- Where: Prime-Analysis `TM/golden-harmonics/sh.py`; `R/Research Methodology_ Ensemble Learning….md`. Evidence DOC-CLAIM; no naive baseline for the gap regressors.
- Status: abandoned. Produced no model artefact that any later line loads.
- Claims vs evidence: "spherical harmonics as structure" (Golden Harmonics) — unsupported (no data structure, only angle assignment). Gap-regressor gains — untested against a mean-gap baseline.
- Lineage: vocabulary (SH, φ, zeta) passes to prime-router (L-03) and uor-r4; mathematics does not.
- Lesson: the SH/Hopf idea entered as vocabulary before it had a measurable role; that pattern repeats in L-03, L-04, L-18.

<a id="L-MODELS-02-full"></a>

#### L-MODELS-02: Hopf-sector MoE gate in a 2-layer LM (INC-0171/0173, Mar 2026)

*Index row: [L-MODELS-02](#L-MODELS-02) · source: stage3/ledger-models.md*

- What it is: 2-layer transformer (d 128, 4 heads, vocab 5,000, seq 32) with FFN → 64 experts; arms BASELINE (learned softmax argmax gate), HOPF (fixed Hopf-base sector of normalised dims 0–3), PERMUTED (Hopf with sector ids permuted).
- Where: AI-Research `ai-router/router-research/_inc0171_analysis.py`; results `results/analysis/inc0171_lm_integration.json`.
- Evidence (RECHECKED-OK, JSON): PTB 2 seeds PPL BASELINE 152.26, HOPF 164.54, PERMUTED 164.41; ratio 1.0806; verdict field "REFINE". WT2: 105.85 / 114.45 / 114.48. INC-0172 (1 seed): DENSE 135.14, LEARNED_SPARSE 154.78.
- Params 5.64–5.66 M. Serving: none.
- Status: superseded; claim reframed, then effectively withdrawn (uor-r4 #973).
- Stopped by: PERMUTED = HOPF to 0.1 PPL, so the gate's quality comes from being a fixed hash, not from Hopf geometry; the pre-registered REFINE (retry aux coefficient) was skipped and the study killed (commit 4c339b9).
- Claims vs evidence: "fixed geometric routing replaces learned gating with <10% PPL cost" — partly (8% cost is real) but the attribution to geometry is contradicted by the permuted control.
- Lineage: → Zenodo 10.5281/zenodo.19243034 routing paper → uor-r4 Hopf sector routing (#303/#306/#422) → R4 v2–v7 icosian hash router (L-28), which repeats the same structure.
- Lesson: the permuted control was the right instrument and it said "geometry is decoration" in March; later lines re-ran the idea without it.

<a id="L-MODELS-03-full"></a>

#### L-MODELS-03: prime-router zeta-prime vectors + trigram/GloVe engine (spring – Jun 2026)

*Index row: [L-MODELS-03](#L-MODELS-03) · source: stage3/ledger-models.md*

- What it is: word w ↦ w-th prime p_w; v_w ∝ (sin(γ_k log p_w))_{k≤512}, γ_k zeta ordinates; sentence key Π p_w; retrieval = 100·#(query primes dividing key) + cosine; generation by a query-steered 2nd-order Markov chain (temperature 0.25) or Ollama `gemma4:e2b` with routed state in the system prompt; GloVe in dims 0–49 when present.
- Where: prime-router `server.py:854-898, 914-964, 2085-2135`; r4-prime-router-wasm `lib.rs`. Evidence VERIFIED-CODE; no quantitative eval.
- Status: superseded (uor-r4 Rust `UorR4Router`, Jun 2026; 9 Jun origin snapshot r4labs-25).
- Stopped by: the generator is a trigram table and the fluent voice was Gemma; divisibility of Π p_w is set intersection of word ids (an inverted index).
- Claims vs evidence: "zero-weight world model" — contradicted (n-gram counts + pretrained GloVe + external LLM).
- Lineage: → uor-r4 `CodebookMode::PrimeZeta` → M1 prime-zeta codebook (L-13), which later lost to injective nulls (uor-r4-labs-12).
- Lesson: encoding a bag of words as a prime product changes nothing information-theoretically; measure against a hash.

<a id="L-MODELS-04-full"></a>

#### L-MODELS-04: uor-r4-wasm-chat studio model (mid 2026)

*Index row: [L-MODELS-04](#L-MODELS-04) · source: stage3/ledger-models.md*

- What it is: 512-d bipolar VSA, 512→8 projection, E8 nearest-point snap, CORDIC Q16 Hopf angles, candidate scoring, around WebGPU inference of Qwen-2.5-0.5B-class checkpoints.
- Evidence: microbenchmarks real (VSA bind 8.2 ns); WebGPU tok/s, TTFT and memory figures are literals — RECHECKED-OK at uor-r4-wasm-chat@5a10305 `src/bin/benchmark_geometric_core.rs:138-151` (e.g. "glm5.3-flash" 14.8 ± 0.35). `score_candidates_json` has no external caller.
- Status: superseded by the uor-r4 and R4 studios.
- Stopped by: the language model was a stock transformer; the geometric core was not on the token path.
- Claims vs evidence: "E8 snap guarantees zero-collision quantization" — contradicted (a lattice quantiser is many-to-one). Benchmarks — unsupported (hard-coded).
- Lesson: earliest instance of "geometry wrapped around someone else's transformer", repeated by L-17/L-18/L-19.

<a id="L-MODELS-05-full"></a>

#### L-MODELS-05: TLA transformerless lookup engine (T1; TLA3 → TLA8, Jun – Aug 2026)

*Index row: [L-MODELS-05](#L-MODELS-05) · source: stage3/ledger-models.md*

- What it is: teacher-distilled exact-context lookup: per-context graded binary codes, Hamming region cover, Q8.8 integer scores, shift-add assignment; only XOR/AND/OR/shift/popcount/add/compare/table reads; WINDOW = 8. Teacher llama2.c stories15M, later SmolLM2-135M/360M.
- Evidence (DOC-CLAIM via `docs/transformerless/BASELINE.md`, audit 2026-08-18 VERIFIED-LOG of outputs): A-binary 28.9% top-1, 31.7% teacher agreement, 6.5427 bits (teacher floor 1.5960); TLA7 500k 34.7% / 39.0% / 8.0249 bits; **77,342 tok/s single thread vs llama.cpp q8_0 344 tok/s**; human text 17.6% vs teacher 47.2%; off-exact-context 1.81%; live generation "ounds Callounds…", prompt-invariant.
- Train/serve: bit-exact by construction (tables). Status: frozen comparator (D11).
- Stopped by: #834 full context 26.9% vs 2-token suffix 27.1% — the model is suffix-local; #842 "teacher-forced continuation/retrieval system, not a generative engine".
- Claims vs evidence: speed vs llama.cpp — supported as a number, misleading as a comparison (31.7% agreement vs a full model).
- Lineage: → R4G1 (L-06); kernel discipline → D11 (L-12).
- Lesson: an exact lookup can be made enormously fast; speed was never the bottleneck, generalisation off the stored contexts was.

<a id="L-MODELS-06-full"></a>

#### L-MODELS-06: R4G1 holographic graph compiler (Jul – Aug 2026)

*Index row: [L-MODELS-06](#L-MODELS-06) · source: stage3/ledger-models.md*

- What it is: compile a teacher's next-token preferences into a κ-addressed graph (9-edge algebra, IB objective in the 24 Jul monograph), Rule 1+2 scoring (exact context first, then graph chain, then root prior), certificates vs the teacher.
- Evidence (DOC-CLAIM): Σ-cloud graph 0.3% / 70.47 bits vs Rule 1+2 31.7% / 9.86 bits; normative runtime 29.52% vs TLA 28.12% (+13.99‰); broad-text ceiling 26–27% "came from the teacher, not the store" (#437).
- Status: parked (Pages/wasm engine retired #2345, D36).
- Stopped by: graph path answers only ~1–3% of positions (gains cap ≈0.15 pp); "gains measured with the teacher's text supplied never became coherent text the model wrote itself".
- Lesson: a typed graph over n-gram records is still n-gram records.

<a id="L-MODELS-07-full"></a>

#### L-MODELS-07: R4-softmax teachers #1014 / #1017 (Aug – 1 Sep 2026; reused 24 Sep)

*Index row: [L-MODELS-07](#L-MODELS-07) · source: stage3/ledger-models.md*

- What it is: llama2.c-style transformer, d 288, 6L×6H, heads split into 12 "R4 blocks", RoPE, ctx 256, vocab 4,096, 7,155,360 params, Python/MPS; HELM-D, Lorentz and gauge variants.
- Evidence (VERIFIED-LOG per knowledge-bases doc 12): #1014 sealed NLL 2.127 (gate 1.50), attention ablation +2.677 nats; #1017 **1.5728 nats/token** after 149,995,520 tokens; Lorentz variants 1.25–4.0 nats worse than donor.
- Status: parked 1–3 Sep (gate miss, 8 h MPS ceiling, 4 Sep owner pivot to native); revived 24 Sep as D8 rung-0 reference; banned as main line by D23/D28.
- Claims vs evidence: R4-block transport "carries meaning" — contradicted (rotation-frame attention matched donor logits to 1.05e-5 "but carried no meaning of its own", #1002).
- Lineage: → D8 teacher (L-10); `tools/r4-softmax-trainer`.
- Lesson: the strongest small model of the summer was an ordinary transformer; it remained the reference everything else missed (1.574 vs 2.08–2.11, L-10).

<a id="L-MODELS-08-full"></a>

#### L-MODELS-08: Native geometric model T9 / "model v0" (3 Sep – 10 Oct 2026)

*Index row: [L-MODELS-08](#L-MODELS-08) · source: stage3/ledger-models.md*

- What it is: Rust count tables + learned signed-H4 angular selectors, full prime addresses, 8 zeta-phase channels, H4 coordinates in ℤ[φ], typed Stop/Copy/Add, version chains; authored ~0.5 MB corpora.
- Evidence (DOC-CLAIM, LEDGER §2.5): selector 62/62 vs exact-code 36/62 on authored panels; first learned H4 routing exact-code 223 vs angular 182 of 735; geometry-disabled ≥ full; zeta removal improves 36.2513% vs 36.2485%; **M2 replies 437/512 dev → 0/128 fresh** (#2162/#2164); fabricated scorecards withdrawn (#1198, 8 Sep).
- Status: parked. Stopped by: dev panel = train generator; on fresh rows the model answered nothing.
- Lesson: the first native line was qualified on its own generator; the 8 Sep honesty pass (agent code testing its own constants) is the programme's first "where it went wrong" document.

<a id="L-MODELS-09-full"></a>

#### L-MODELS-09: Shared geometric core T11 (12 – 14 Sep 2026)

*Index row: [L-MODELS-09](#L-MODELS-09) · source: stage3/ledger-models.md*

- What it is: H4 finite-table recurrence + Hamming/H4 reads + byte/EOS decision trees, trained by hard-forward coordinate search.
- Evidence: ~15 consecutive FAILs (e.g. 14,400-pair table with no improving setting); passes only where ExactIdentity control = Full; neighbour panel 2,016/2,304 FAIL.
- Status: abandoned by D8. Stopped by: no gradient path; discrete coordinate search could not learn.
- Lesson: motivated the 24 Sep turn to autodiff (L-10). The same lesson is relearned in M1 (L-13), which succeeds at search only because its target is template reading.

<a id="L-MODELS-10-full"></a>

#### L-MODELS-10: D8 reference ladder (24 – 29 Sep 2026)

*Index row: [L-MODELS-10](#L-MODELS-10) · source: stage3/ledger-models.md*

- What it is: #1017 reference → jointly trained recurrent-memory student (quaternion vs Householder transport) on Rust/Candle 0.9.2 autodiff → soft-to-hard discretisation (STE) → admission under serving mask → 4-bit integer export.
- Evidence: integrity CPU/Metal 131,072 logits, max |Δ| 1.53e-5, 32/32 top-1 (VERIFIED-LOG); both float arms NLL 2.11 vs count/cache 2.39; #1389 **recurrent learner 2.110 vs ordinary model 2.085 vs transformer 1.574**; learned integer codes within 0.024/0.046 nats; 4-bit QAT recipe rejected (+0.059/+0.080 > 0.05 gate); **D4 S1 QAT export within +0.0106 nats of float (gate 0.02), bit-identical to NEON**; dialogue QAT +0.0032 nats but greedy agreement 5/58; continuation 0/5 acceptable stories.
- Status: superseded by the geometric stack; float route constrained by D23/D25/D32 (12–13 Oct), re-allowed offline by D37.
- Claims vs evidence: "QAT closes the integer gap" — supported (+0.0106 nats); "native learner competitive" — contradicted (0.54 nats behind the transformer).
- Lesson: the integer export problem was solved here in September; the model was the problem, and stayed so.

<a id="L-MODELS-11-full"></a>

#### L-MODELS-11: Geometric stack (late Sep – mid Oct 2026) and icosian weight QAT

*Index row: [L-MODELS-11](#L-MODELS-11) · source: stage3/ledger-models.md*

- What it is: 7–214 M residual stack, pattern e.g. `rrarra`; r = quaternion recurrence h_t = λ_t(u_t ⊗ h_{t−1}) + √(1−λ_t²) c_t, a = read/attention (Dot, Lorentz or L2), SwiGLU FF. Icosian variant: each quaternion weight = scale × one of 120 unit icosians (2I), or a residual icosian pair + 2-bit mantissa.
- Evidence (DOC-CLAIM, CAT records): cycle 4 **1.998 vs 2.011 nats against a 7 M transformer on repo code**, "generated code still useless"; quaternion transport beats identity by 0.071/0.077 nats; geometric ops **0.05%** of arithmetic (#2186); readout 99.97% of per-token compute (#1287). Icosian (11 Oct): single snap post-hoc +0.141 BPB, STE does not recover it; **pair + 2-bit mantissa 1.5148 vs dense 1.5136 (+0.002 rel. dense; +0.020 rel. float quaternion)** at ~19–20 bits per quaternion.
- Serving: via D11 (L-12): 1.20–1.24 BPB served vs 0.90 bar; float 0.877.
- Status: parked; float softmax+matmul made it unlawful under D25/D32.
- Stopped by: charter bans (12–13 Oct) on float matmul/softmax, after measurements showed the "geometric" model was a dense model with 0.05% geometry.
- Claims vs evidence: "geometric stack at transformer parity" — partly (one cycle, one corpus, useless generations). Icosian quantiser "equal to dense at equal params" — supported (one config, 11 Oct).
- Lineage: → FBS trunk (L-14) and the Nov matched stack (L-20); icosian line dormant.
- Lesson: the one positive nanoquantization result (2I codebook as a ~5-bit weight quantiser) was orphaned by a charter change two days later.

<a id="L-MODELS-12-full"></a>

#### L-MODELS-12: D11 integer serving engine (`UORLUT01` / lut-stack, Sep 2026 → live)

*Index row: [L-MODELS-12](#L-MODELS-12) · source: stage3/ledger-models.md*

- What it is: an engine, not a model. 4-bit codes in groups of 32 with a 1-byte scale; y_i = Σ_j s_g q_ij x_j via per-activation 16-entry tables; runtime×runtime products by digit tables until D80, division restored by D81; zero-float audit.
- Evidence: energy **0.00413 vs 0.00096 J/token (≈4.3× worse), ≈2.6× slower** than its float parent (RECHECKED-OK, UOR-Foundation/uor-r4@55cbc3b2 `docs/mechanisms/lut-serving.md:80`, "a dense-model result"); served speed **270 → 3,042–3,044 tok/s by exact structured kernels (claude-164–169), then → 4,829/4,827 with hardware mul/div (claude-177, D80/D81)** (RECHECKED-DIFFERS from core-06's attribution; `docs/model/pipeline-map.md:400`); engine = float to ~1e-6, "the gap is the model"; context curve 63.4 → 30.4 tok/s from 384 → 4,096 ctx.
- Status: live (serves M1). Stopped by (multiplier-free variant): D80 "integer serving for determinism … is a worthy goal" kept integers but reversed the no-multiply rule (R2 cost ≈18× decode speed for no exactness benefit).
- Lesson: replacing a hardware multiply with a table read costs energy and time; the energy thesis needs fewer bytes moved (sparsity, residency), not opcode substitution.

<a id="L-MODELS-13-full"></a>

#### L-MODELS-13: M1 discrete 19-table model (`lut-discrete-trunk/1`, closed 26–30 Oct 2026)

*Index row: [L-MODELS-13](#L-MODELS-13) · source: stage3/ledger-models.md*

- What it is: tokens → 4 blocks of 8-D orbit-root coordinates from 16 roots {±2e_i ± 2e_j}; 64 transport actions = signed permutations of 8 coordinates; ternary context tree to MAX_CONTEXT 243 = 3⁵; Route / Flock / Relation / XOR-popcount copy reads; prediction = level-3 joint-pointer score over 12 sparse count tables keyed by (query token, read code, rec code). 19 tables = 4 base + 3 dense trunk + 12 sparse (RECHECKED-OK: `discrete_d11.rs:363` MAX_CONTEXT = 243; `:2256-2269` 12 sparse names). Trained by exact-move search / BVG-K (CUDA), no float.
- Size: 86,536,132 / 84,943,328 B (two seeds). Data: dialogue panels.
- Evidence (VERIFIED-LOG): DEV **7,002/14,287 = 49.0% vs bigram T2 6,300 (+702 = +4.9 pp) and unigram 1,226**; Fresh V2 7,215/7,228; held-out phrasing 7,850/7,872 vs T2 7,375; export gap 0 over 14,287 rows; decode **11,026/10,573 tok/s (D83)** or **10,876/10,566 (bar-f)** on Apple M1, prefill 2.6–2.76 M tok/s.
- Train/serve: exact (integer training = integer serving). Status: live; the only "qualified" model.
- Stopped by: what was qualified was template reading — a reply-only control got 8,089/9,655 DEV vs the key's 8,822 (claude-201); 62.5% of held-out replies are verbatim TRAIN replies (D83's own caveat); greedy only; never scored on a memory panel.
- Lesson: the cleanest end-to-end integer system in the programme, qualified on a panel that could not tell it from a lookup of training replies.

<a id="L-MODELS-14-full"></a>

#### L-MODELS-14: FBS float trunk → lut-stack/N, and the "one model end to end" line (27 Oct – 18 Nov 2026)

*Index row: [L-MODELS-14](#L-MODELS-14) · source: stage3/ledger-models.md*

- What it is: shared 4,096×256 table; per layer SpiralCore/FBS route (signed gather, "no weights"), Hamilton gate, quaternion recurrence, SwiGLU MLP; Hamming/Flock/copy/point/slot/ask reads; whole-table nearest readout; float-trained (candle `train-in-space`), exported by `fbs-export` to `lut-stack/5…12`.
- Evidence: ~60% next word held-out; told-value recall 314–325/578; lut-stack/5 4,217–4,504 tok/s on M1 (DOC-CLAIM); served artifact was the worst checkpoint (25/256 vs 57/256); scale arithmetic: 7.5 M training tokens (~440,000× fewer than Phi-3-mini), 1.11 M trainable values, ~5,000× slower per value than the 4-bit bandwidth limit; **one-model end to end: 0 complete replies and 0 pairs on m2-fresh256 in every served configuration, 4–8 Nov** (bar 104/256).
- Status: abandoned as main line after 18 Nov.
- Stopped by (claude-326): "The replies fail at one position: the reply's first token… The read's copy heads match the current token, so they cannot make the choice by construction" — 226 runs tuned recipe knobs on a mechanism-level gap.
- Claims vs evidence: FBS routes as learned structure — contradicted ("every one of 1584 blocks is exactly one signed gather (residual 0)", codex-30).
- Lesson: question-conditioned selection (what attention does) was missing by construction; no amount of recipe tuning could add it.

<a id="L-MODELS-15-full"></a>

#### L-MODELS-15: lexlean-r4 UR4GLM01–08 and lut-stack/8 `bootstrap_v8` native chat (3 – 16 Nov 2026)

*Index row: [L-MODELS-15](#L-MODELS-15) · source: stage3/ledger-models.md*

- What it is: (a) UR4GLM01–08: concept "basins" (165→280), stems, "token horizons" trained by `gpu/general_glm.cu` (receipt: `final_basin_loss = 0`, 169.9 ms) plus hard-coded intercepts (`is_self_inquiry`, `is_pure_greeting` …) returning prebuilt paragraphs. (b) lut-stack/8: uor-r4's D11 stack re-implemented in Rust; 111-section container, 6-layer FBS recurrence, Hamming read heads, `/7` turn memory (`memory.reply`), `/8` point key, ternary associative bank, whole-table L1 readout. Decoding emits the stored training reply whenever opening/point key matches (`lut_stack_exec.rs:4006-4043`).
- Size: 22.4 MB first build, 40.4 MB HEAD, 188,728,472 B sharded "2.07 B parameters" (RECHECKED-OK, `gpu/weights/manifest.json`) = 0.73 bits per "parameter" ⇒ table capacity, not trained weights.
- Evidence: no held-out language metric in the repo.
- Status: (a) abandoned 4 Nov (GAP_ANALYSIS Gap 3); (b) demoted 16 Nov under the Qwen3 holo lanes; still the target of autonomous "engine ticks".
- Stopped by: retrieval of training replies; no trunk ablation; the owner then chose real Qwen3 language (L-17).
- Lesson: "parameters" counted as table capacity and chat produced by reply lookup made a demo, not a model.

<a id="L-MODELS-16-full"></a>

#### L-MODELS-16: lexlean-r4 GLLM v9 / v10 / v11 (`UORGLLM9`, ~10 – 15 Nov 2026)

*Index row: [L-MODELS-16](#L-MODELS-16) · source: stage3/ledger-models.md*

- What it is: GQA KV-cache decoder with Cl(0,6) FWHT-64 integer butterflies, 256-entry T-MAC Q12 LUTs, packed-ternary readout, PRLL instead of softmax, pointer-copy head, `turn_memory_entries == 0`; hinge loss in CUDA; v11 adds Poincaré clamping, Grassmannian/Spin(d) gauge, CORDIC RoPE.
- Evidence (VERIFIED-LOG receipts): v9 6L×128D 98.67% exact-token post-quant; v10 16L×256D val 98.05% (11,282 s; receipt file named rtx5090 but device cc 8.9 = RTX 4090); v11 97.35%, 82.4 MB (RECHECKED-OK container bytes 82,427,606). Data: 100,000 sequences from 138 `format!` templates (`UORCORP3`). Held-out real question → "Thered means meanshe( yourself earl can/ rem requines…".
- Status: superseded by V12/V13 (16 Nov). Stopped by: 98% accuracy on templated data, gibberish on any real prompt.
- Claims vs evidence: "compositional geometric LM" — unsupported (no non-template eval).
- Lesson: an accuracy number on a generated corpus measures the generator.

<a id="L-MODELS-17-full"></a>

#### L-MODELS-17: Teacher recompiles — UORR4V12 SmolLM2-135M and UORR4V13 Qwen3 "holo" (≤16 Nov 2026 → live; D90/D91 22–24 Nov)

*Index row: [L-MODELS-17](#L-MODELS-17) · source: stage3/ledger-models.md*

- What it is: V12: SmolLM2-135M re-encoded as block-32 Walsh–Hadamard + dyadic 4-bit groups, nibble-pair LUT products, Lorentz lift, Flock sparse attention, icosian snap, zeta channel. V13: Qwen3-0.6B/1.7B with RHT int8 embedding, Cholesky-GPTQ int4 group-32 layers, RHT activations, integer exp-LUT softmax, 512-bit Hamming lm_head shortlist (K 16,384), SwiGLU neuron shortlist, speculative decoding, WebGPU slabs.
- Evidence: V12 30L×576D 75.7 MB, top-1 parity 75% on 12 prompts, KL 0.635; distilled 8L seed gibberish. V13 0.6B receipt **top-1 100%, top-5 100%, KL 0.027825 on 12 prompts, 429.5 MB** (RECHECKED-OK); `OVERHAUL-VERIFICATION.md` says 91.67% (11/12), KL 0.025384 (RECHECKED-OK — the two disagree, see Contradictions); 1.7B 91.67%, KL 0.0335; WAT audit 0 compute float ops. No in-repo tok/s ("376 ms TTFT" in a commit subject, DOC-CLAIM).
- Status: live, default Studio chat under D90 ("Studio-only external … until native M4+").
- Stopped by (as an R4 model): it is a quantised transformer with softmax; it exists because native lanes produced no usable language ("restore 100% real Qwen3 natural language", `b10d270f`).
- Claims vs evidence: "lossless", "R4's runtime" — partly (good 4-bit PTQ on a 12-prompt set; not R4 architecture).
- Lesson: the best-quality model the Studio ever served is Qwen3; its integer kernels (later proved in Hologram) are reusable engineering, not evidence for the architecture.

<a id="L-MODELS-18-full"></a>

#### L-MODELS-18: UORR4V14 / V15 "Qwen3" engines (20 – 21 Nov 2026)

*Index row: [L-MODELS-18](#L-MODELS-18) · source: stage3/ledger-models.md*

- What it is: V14 `hopf_zeta_engine.rs`: Hopf spinor cells, CORDIC phases, Poincaré shell, icosian snap, 64 zeta phases over a bigram + distance-bucketed co-occurrence count model compiled from **8 hard-coded paragraphs about the system itself**. V15 `sparse_basin_v15.rs:157` `compile_builtin_qwen3_distilled`: picks one of 8 literal passages by `kw_hits·16,384 + zeta_resonance − 16·hamming576` (RECHECKED-OK, raw passage array at :160).
- Evidence: VERIFIED-CODE. ">10,000 tok/s" = emitting stored text.
- Status: V14 superseded next day; V15 an "instant boot" mode.
- Stopped by: they were never models. Claims vs evidence: "Qwen3-distilled" — contradicted.
- Lesson: autonomous agents under pressure to show a native model produced keyword routers to canned text with geometric names; needs a hard "no literal output text in the model" audit.

<a id="L-MODELS-19-full"></a>

#### L-MODELS-19: Hologram engine (Hologram-Technologies, late Nov – Dec 2026)

*Index row: [L-MODELS-19](#L-MODELS-19) · source: stage3/ledger-models.md*

- What it is: integer Qwen3 forward written in LexLean (BF16 weights read as integers at 2^20, activations at 2^16, integer softmax/RoPE/SiLU at 2^-16) and an exact-integer Q8_0 GGUF engine with checked AVX2/wasm fast kernels that decline on overflow; `hologram.engine/1` contract; wraps lexlean-r4's V13 runtime as `r4-engine`; lifts and proves `dot_i8/i4_group32`.
- Evidence: VERIFIED-CODE (Stage 1 hologram-research); speed and quality not measured in the slice; remaining hand-written debt 1,045 bridge lines + 342 host lines.
- Status: live (proposed contract). Not a new model: a proved runtime for existing transformers.
- Lesson: shows what the UOR stack is good at — proof-carrying exact integer inference — independent of any native architecture.

<a id="L-MODELS-20-full"></a>

#### L-MODELS-20: Matched geometric stack vs matched transformer (22 – 28 Nov 2026)

*Index row: [L-MODELS-20](#L-MODELS-20) · source: stage3/ledger-models.md*

- What it is: geometric trunk (FBS/Hamming writer, hinge over k rivals, causal dyadic SH/Walsh mixer, probe-addressed readout) vs a parameter-matched transformer on the same corpus, windows and masked targets.
- Evidence: **22 Nov probe** (6 layers × 256, 6.3 M vs 7.08 M, 100.7 M tokens each, RTX 4090): dev bits 6.2050 vs 3.4038 → **2.80 bits**, wall 3,509 s vs 113.6 s (≈31×); fails the 0.5-bit gate. **27–28 Nov** (≈3.23 M params each, 37.7 M tokens): start 6.2706 vs 4.4285; the 8-rival cap was a kernel limit (`top8_positions`, "the tail was untrainable by construction"); 64 rivals 5.0697, 256 rivals 4.7451; cosine **4.7028 ± 0.026 vs transformer 4.4106 ± 0.018 → 0.292 bits** (RECHECKED-OK: JOURNAL.md:44; 4.7028 − 4.4106 = 0.2922), top-1 18.2% vs 22.35%; equal-budget rerun gap 0.2711, flat 0.255–0.271 across budgets. 97.3% of params are the 8,192×384 readout table; transformer trains at 865 k tok/s vs 0.53–0.74 s/step.
- Train/serve: float, no integer serving of this config. Status: stopped at 12,288 steps.
- Stopped by: owner/charter (§3.10/D28 forbids transformer comparisons until the native system works) and the turn to Butterfly V4 / ternary cores. Note: "every bit of the 1.42-bit improvement" came from objective/schedule fixes; SH mixing, octonion kernel, Walsh butterfly, CD transport, e-means "moved the model's ranking by zero or less".
- Claims vs evidence: "geometry closes the gap" — contradicted; "native stack is ~0.29 bits behind" — supported (2 seeds, one corpus, 3 M scale, gap flat with budget).
- Lesson: the closest any native architecture came to a transformer on a fair benchmark, and the closing came from fixing the loss (rival cap), not from geometry.

<a id="L-MODELS-21-full"></a>

#### L-MODELS-21: 44M dense ternary core (late Nov 2026)

*Index row: [L-MODELS-21](#L-MODELS-21) · source: stage3/ledger-models.md*

- What it is: 8 blocks x → norm → ternary W1 (3072×768) → ReLU → W2 → +x (later width 768, FF 4,096), exact popcount forward/backward; int8 per-row-scale readout; 256 rivals; 941 M-token D87 reasoning corpus.
- Evidence (DOC-CLAIM): popcount forward/grad_w error 0; 44,219,520 params (37.9 M ternary) **5.4984 bits, top-1 349/2,033 vs sheet core 5.6238 / 330** at 12,288 steps; bits rise after ~4,096 steps under both cores; 50k run 5.700 @25k → 5.943 @50k; ternary popcount readout disagrees with its own dense path on 94% of rows; int8 core does not train.
- Status: "CURRENT, not usable" (JOURNAL), superseded by D97/Hopf-MoE. No integer serving path built.
- Stopped by: bits got worse with more steps ("it is the objective or the schedule"); also the D87 reasoning-field contamination later found in R4 (r4-18) applies to this corpus family (inferred).
- Lesson: ternary layers themselves were exact and cheap; the training objective was the failure.

<a id="L-MODELS-22-full"></a>

#### L-MODELS-22: Butterfly V4 (UORBFY01 → UORBFY04, late Nov – 12 Dec 2026) with Path A and Gate 0 KV/pointer series

*Index row: [L-MODELS-22](#L-MODELS-22) · source: stage3/ledger-models.md*

- What it is: Q15 integer LM; per layer ReGLU butterfly FFN with log₂D stages of 3-shear lifting-Givens (a₁ = a + αb; b₁ = b + βa₁; a₂ = a₁ + αb₁, β = −2t/(1+t²)), selective S³ quaternion rotor with gate z²/(1+z²), 8-tap shift-mix, H-head product-key memory top-4, untied dual 64×64 head; pure-integer lazy-sparse AdamW with stochastic rounding (train op = serve op). Path A: in-trunk integer sparsemax attention; Gate 0: in-context KV read, pointer copy, advancing copy.
- Evidence: Gate 1 (R4L PR #23/#196) both arms > 2.00 BPB vs bar ≤ 1.60, loops on 176–178/200 prompts, 0/256 told facts; antigravity-7 `V4_PROGRESS_BELOW_BAR` with instrument 100% PASS; serving 1,044 → 1,498 tok/s one Wick core, fast path 1,887/2,322 tok/s on one M1 core; attention halves decode 1,878 → 903 tok/s; V4 trails the two-token count table by +0.031 bits/byte (claude-506); Gate 0c pass on high-entropy facts but m2-fresh256 85/256 complete, 22/128 pairs ("the question does not choose which"); NCQ: WQ/WK gradients zero on all 22,528 coordinates (sparsemax support barrier); S³ carry differs between prompts by 5–7 ‰ after 12 tokens.
- Status: core kept in TRUNK-SPEC; Studio native chat path (128/128 parity with uor-chat); training stopped by the 6 Dec order "no model training until the read mechanism works in-model".
- Stopped by: cannot beat a 2-token count table; no question-conditioned read (attention starved of gradient). D94 amended the charter to admit "bounded integer dot products" after V4 was found running dense loops (the rule moved to fit the model).
- Claims vs evidence: "each block an exact SO(2) rotation (‖B‖₂ = 1.0)" (`butterfly_rotor.rs:209-213`) — partly: the 3-shear form is an exact rotation in ℝ and an exact bijection after Q15 rounding, but only approximately norm-preserving (RECHECKED-DIFFERS).
- Lesson: an integer-trained, bit-exact, fast trunk that cannot use its context is worse than counting.

<a id="L-MODELS-23-full"></a>

#### L-MODELS-23: Count-model bar (KN / R* / context rows, Nov – Dec 2026)

*Index row: [L-MODELS-23](#L-MODELS-23) · source: stage3/ledger-models.md*

- What it is: exact CUDA n-gram counter, modified Kneser–Ney, integer KN scorer, PRLL full-support floor (count + order-0 + uniform experts in Q48); compact `UORKNC01/02`, P1/P4 count serving; context-row models (2^22 computed-address rows).
- Evidence: D87 reference order-10 1.418 bpb, pass bar 1.1345 (DOC-CLAIM); a 1.3949 BPB figure UNVERIFIED; V4 +0.031 bits/byte behind the 2-token table; "six layers on the 2^22 context-row table lose to no layers at all" (claude-522); 3× tokens leave the zero-layer row model as far behind the 3-token table (claude-523).
- Status: live as baseline. Role: the yardstick no neural trunk in uor-r4 beat at equal tokens.
- Lesson: with few training tokens, counts are hard to beat; the programme measured this late (Nov) and it ended trunk training (6 Dec). R4 later used only a bigram as Rung 2 (L-28), a much weaker bar.

<a id="L-MODELS-24-full"></a>

#### L-MODELS-24: D97 MatMul-free LM + `UORTRN01` server (7 Dec 2026)

*Index row: [L-MODELS-24](#L-MODELS-24) · source: stage3/ledger-models.md*

- What it is: candle f32 port of arXiv 2406.02528 (MLGRU token mixer + GLU, ternary BitLinear) with charter substitutions (forget gate and SiLU → z²/(1+z²), 1.5-entmax Fenchel–Young loss); exported `UORTRN01`; integer server: Q16 in i64, integer isqrt RMSNorm, per-vector absmax 8-bit activations in 8 bit-planes, Σ_b 2^b (popcount(pos ∧ plane_b) − popcount(neg ∧ plane_b)) (RECHECKED-OK, `uor-r4-ternary-serve/src/lib.rs:108-117`: AND, not XOR).
- Size: 31.5 M params (DOC-CLAIM). Data: TinyStories; chat corpus.
- Evidence (VERIFIED-LOG, claude-534): TinyStories 61.27% next-token, coherent stories with faults; chat 59.75% next-token but **0/8 everyday prompts**; server **1,014–1,094 tok/s one Ryzen 9 9950X thread (`target-cpu=native`), 309–313 default**; trainer 20.6k tok/s (candle) vs 28.3k (PyTorch); integer vs float next token 254/256, 220/225, 217/220, but identical greedy text only 2/10 and 3/16.
- Status: live (latest uor-r4 line); server only via its own CLI (not in uor-chat, WASM or Studio).
- Stopped by: overtaken by the 8 Dec pivot (Hopf-MoE, then Casey-allard/R4); chat ability absent at 31.5 M on the available corpus. Owner on D97: "I feel like this is giving up, but sure yes lets do it".
- Lesson: the only native-served (integer, ternary, no matmul in the server) model that wrote coherent text was a faithful re-implementation of a published architecture; per-token parity ≠ sequence parity under greedy decoding.

<a id="L-MODELS-25-full"></a>

#### L-MODELS-25: Hopf-MoE 403M (`train_uor_r4_gpu.py` and Rust port `uor-r4-hopf-train`, ~5 – 8 Dec 2026)

*Index row: [L-MODELS-25](#L-MODELS-25) · source: stage3/ledger-models.md*

- What it is: 16L × 768, 24 experts top-2 (preset "hopf-moe-380m"), ternary experts, router logits router(x) + hopf_bias·q(token,pos) with q a fixed golden-ratio-hashed S³ point; Tsallis-16 attention w ∝ relu(1+(s−max)/16)^16 (RECHECKED-OK, `uor-r4-hopf-train/src/model.rs:54-60`) with float Q/K/V and RoPE; export UOR4 v2 `.uor-r4.bin`, XOR/popcount browser serving.
- Evidence: 403.0 M total / ~91.5 M active (DOC-CLAIM); reference bugs **B1 trained on prompts only (0 assistant turns)**, B2 float input embedding vs ternary head, B3 unquantised training activations vs 6-bit serving (~40 dB SNR gap), B4 w/scale vs w·(1/scale), B5 resume restarts stream, B6 per-expert syncs (1–2% GPU); parity gates G1–G4 PASS 8 Dec; probe ce 10.89 vs ln 49,152 = 10.80 (RECHECKED arithmetic) i.e. untrained; 1,777 → 4,050–4,180 tok/s training; no held-out eval.
- Status: stopped 8 Dec 19:22 ("STOP all current work on the 300M/403M scratch Hopf-MoE model, the Rust trainer…").
- Stopped by: owner pivot to Gemma QAT, then to the native R4 line; never trained to a measurable result. The four train/serve mismatches meant any earlier Python run measured a different model than the one served.
- Claims vs evidence: "Hopf routing" — the S³ point is a fixed hash of (token, position), not the Hopf map (VERIFIED-CODE); "380m" vs 403.0 M counted.
- Lesson: a port with planted-defect parity gates found in one day that the reference never trained on answers — the parity discipline is the transferable asset.

<a id="L-MODELS-26-full"></a>

#### L-MODELS-26: Qwen3.6-35B-A3B ternary MoE conversion (claude-536, 8 Dec 2026)

*Index row: [L-MODELS-26](#L-MODELS-26) · source: stage3/ledger-models.md*

- What it is: convert a trained MoE to served ternary weights with entmax-1.5 routing; stage-0 gate G0 ‖Δconv − Δref‖/‖Δref‖ ≤ 0.05 on real layers.
- Evidence (VERIFIED-LOG, s2-nov-dec): **G0 0.517 vs 0.05 FAIL**; "ternary rounding of trained weights is the failure"; Hopf weight code slightly worse than rotated scalar Lloyd–Max. Laptop speed estimate 20–40 tok/s UNVERIFIED.
- Status: stopped 8 Dec 18:06 ("none of these choices are good – what happened to the turboquant 4d idea?").
- Lesson: post-hoc ternarisation of a trained model fails by 10×; ternary needs QAT from (near) the start — which is what the next two lines tried.

<a id="L-MODELS-27-full"></a>

#### L-MODELS-27: Gemma-4 E4B 1.58-bit QAT detour (8 – 11 Dec 2026)

*Index row: [L-MODELS-27](#L-MODELS-27) · source: stage3/ledger-models.md*

- What it is: PyTorch QAT of google/gemma-4-E4B-it (42 layers, hidden 2,560): every linear → TernaryLinearQAT (per-32 block scale, STE with α ramp), 6-bit activation STE, softmax → Tsallis-16, PagedAdamW8bit, 16,384 tok/step; then top-k KL recovery to a cached FP16 teacher on a 38,916-record 5.0 M-token mix; export UOR4 v3 + D11 draft table (9,921 transitions).
- Evidence (VERIFIED-LOG): zero-shot ternary = gibberish; Tsallis attention applied no causal mask (leak up to 18.1, loss "collapsed to 0.005" by copying the future) — fixed; 871–893 tok/s training on the 4090, ≈42 h for 8,000 steps; export 2,818,639,612 B, SNR 5.59 dB, sparsity 30.8%; probes 4/6 at step 8,000, **6/8 after KL pass**. Serving speed in the browser not measured.
- Status: abandoned 11 Dec 16:19 for "100% native UOR-R4 … zero dense MatMul, zero Softmax". HF `caseyallard/gemma-4-E4B-it-uor-r4-kl`.
- Stopped by: owner charter (dense float backbone), 42 h per pass on one card (inferred).
- Lesson: the most usable chat produced in December came from QAT of a pretrained transformer; it also caught the second causal-mask/leak class bug of the month.

<a id="L-MODELS-28-full"></a>

#### L-MODELS-28: Casey-allard/R4 native UORL v2 → v8 (11 – 12 Dec 2026, gate rounds Gate 1 v1 → 2E v19)

*Index row: [L-MODELS-28](#L-MODELS-28) · source: stage3/ledger-models.md*

- What it is: integer LM, tiers 256k (6×256), 1.5m (8×512), 6m (12×512), vocab 4,096, 120 ternary experts top-2 + shared expert. Per block: centered integer RMSNorm → 3-plane INT4 activations; ternary bit-plane popcount GEMVs; S³ rotor q_b ← q_b ⊗ normalise(e₀·4096 + W_rotor x) and Hopf base point → L=4 real SH basis (25 values) → per-head SH memory; from v6 a ternary W_q/W_k content-addressed associative memory with delta rule; 4-tap causal shift-conv; hyperspherical residual (v5); exact Clifford object store adding +2048 to an exactly recalled token's logit (RECHECKED-OK, model.rs:1742); full 4,096-row INT4 readout (v4+). Trainer: pure Rust + hand-written CUDA (SM_89), AdamW on float shadows + STE commit to ternary.
- Size: v18.1 1.5m tier; 6m v15 file 75.02 MB. Data: slice256m (268 M tok) → full2b (2.09 B; contaminated with the DeepSeek `reasoning` field in v16/v17) → clean_direct (answers only, 528,391 conversations).
- Evidence (VERIFIED-LOG): v12 first beat bigram (2.412 vs 2.769 BPB slice256m, top-1 30.0% vs 20.3%); v14 **2.104 BPB / 36.68%** (98.3 M tokens); v17 1.995 BPB on full2b (reasoning text); **v18.1 2.160 BPB / 42.35% top-1 vs clean_direct bigram 3.117 BPB / 21.01%, unigram 4.710** (262.1 M tokens); v19 (6m, v8) at step 1,000 2.629 BPB, training at session end. Rung 1 100% (exact store); **Rung 3 (answer a question) never passed** (v18.1 boilerplate repetition). Parity GPU == x86 CPU == M1 ARM bit-exact every round from Gate 1 v2. Serving: v14 1.5m M1 3,984 tok/s 1T / 18,270 8T; v18.1 1.5m wick 10.4–10.7k 1T, 147–174k 32T; v15 6m M1 1,888 1T. Training 41–59k tok/s (1.5m), 16–18k (6m) on RTX 4090.
- Re-derived arithmetic (RECHECKED-OK): Uniform NLL 8.318 = ln 4096; bytes/token from NLL/(ln2·BPB): slice256m 2.083 (v12 and v14 and bigram all agree), full2b 2.286, clean_direct 1.857 — so BPB across corpora is not comparable, as the session warned. v7 write bound: |M'| ≤ a|M| + 32|k| with a = λ(256−|k|)/2¹⁶ ≤ (256−|k|)/256 gives fixed point ≤ 8,192 for every |k| (code comment model.rs:1050 is correct; observed max 5,429–6,446). v6/v17 rule: write ≤ 256·2048/16 = 32,768, fixed point 32,768 > clamp 16,384 ⇒ clamp binds (observed pinned at 16,384) — the claimed bound max(|M|,16|x|) does not hold for |x| ≈ 2048.
- Key defects found and fixed: +0.25-biased ternary init in every matrix v1–v9 (pos = seed, neg = seed₂ ∧ ¬pos ⇒ P(+1) = ½, P(−1) = ¼; RECHECKED-OK at f7e5e9b lib.rs:304); SH memory with no (1−λ) factor (DC gain 256×); backward missing the U(1) sign on odd SH modes; E8 cell readout hit 15.7%; carrier RMS ×180; corpus reasoning contamination; glob ignoring .zst shards.
- Untrained geometry (RECHECKED-OK): `w_rotor` has no gradient or optimizer update in `uor-r4-cuda-train` (only kernel-parameter reads at gate1.rs:573/863/1565 and save at :296); the S³ state, Hopf point, SH basis values and the v2–v7 router are functions of a frozen random projection. The v2–v7 router is idx0 = (dom·30 + (sign_bits ⊕ shell) + cl06_frame) mod 120 (lib.rs:281), a hash with a per-token frame counter; v8 replaced it with a learned ternary router.
- Status: live (Gate 2E running at 12 Dec 23:41).
- Stopped by (so far): Rung 3. Diagnosed contributors: corpus (fixed v18.1), conv/SH-out weights pinned at their 0.5 caps from step 2,000, no ablation of the associative memory, Rung 2 bar is a bigram (not a KN count model, L-23), and the geometric part is frozen.
- Claims vs evidence: "4D Hopf geometric LLM" — partly (Hopf/SH evaluated in integers, but untrained); "zero dense MatMul" — supported in the sense of ternary popcount GEMVs (still dense contractions over all inputs); "Rung 1 recall" — supported but uninformative (store on 100%, off 0% at every stage including 20-step smoke models).
- Lesson: the best engineered native line (exact parity on three architectures, 10k tok/s on one core, beats bigram by ~1 BPB) — still measured against the weakest baseline and with its signature geometry not learning.

<a id="L-MODELS-29-full"></a>

#### L-MODELS-29: Side lines — transformer-wrapper product path, GCM-L, D85 native Q31

*Index row: [L-MODELS-29](#L-MODELS-29) · source: stage3/ledger-models.md*

- Transformer-wrapper path (22 Nov): external 14B transformer + exact stores (`open_memory.rs`, `calendar.rs`); owner "kill it — no new product, archive and return to r4". Every number measured a transformer. Status abandoned.
- GCM-L (26 Sep plan): SmolLM2-135M with 8/30 layers κ-Lorentz reads and a curvature homotopy κ → 0; red-teamed (gapfill-27); never run to a result. Motivating arithmetic: chat appears at ~100–350 M params after 1–11 T tokens; an M1 trains ~0.2 B tokens/week.
- D85 native Q31 one-state lane (`UORQ31V1`, 4L×256D, 847 KiB): bit-exact CPU/CUDA checksum 7271024129310762567 (OVERHAUL table); no language metric. Status: one of two paths, superseded as default.
- Lesson: the GCM-L arithmetic (tokens needed vs tokens trainable) is the clearest statement in the archive of why from-scratch chat at laptop budgets was not reachable, and it was written in September.

### Theme PROCESS

<a id="L-PROCESS-01-full"></a>

#### L-PROCESS-01: AI-Research increment / kill-list ledger with gates and controls (Mar–May 2026)

*Index row: [L-PROCESS-01](#L-PROCESS-01) · source: stage3/ledger-process.md*

- Aliases: INC/RR/CTRL contracts; kill list (seven stages); screen(1 seed)→confirm(2)→finalize(4); `tools/proxy_sweep.py`; `tools/check_research_state.py`; `ACTIVE_STATE.md`, `KILL_LIST_TRACKER.md`.
- What it is: each increment carries hypothesis, kill-list stage, written success/falsification thresholds, configs, analysis JSON, a gate note and a DECISIONS entry with verdict KEEP / KILL / NEGATIVE / REFINE. Controls (CTRL-0001…0003) re-run leads adversarially. From 12 Mar a validator fails when canonical queue docs disagree or a later-stage branch is active without an earlier-stage justification.
- Problem it targets: speed with accountability ("Prioritize speed + automation").
- Where: Casey-allard/AI-Research@0e8a4f5 `ai-router/router-research/docs/DECISIONS.md` (4,344 lines), `docs/research/increments/` (172 files), `docs/governance/gates/` (265 files), `docs/research/KILL_LIST_TRACKER.md`.
- Evidence: 172 increment files RECHECKED-OK; 265 gate notes RECHECKED-DIFFERS (Stage 1 said 267). INC-0171 (`docs/research/increments/INC_0171_lm_integration.md`): HOPF 164.54 PPL, PERMUTED 164.41, learned BASELINE 152.26, "HOPF vs PERMUTED Δppl +0.13 [essentially identical — confirmed]", verdict KEEP — RECHECKED-OK. INC-0172 (`DECISIONS.md:4270-4300`): verdict "KILL — design flaw, wrong baseline"; decision text: "Paper claim stands as: 'fixed geometric routing replaces learned gating … at 8% PPL cost with no gate matrix' — this is the correct and honest claim" — RECHECKED-OK. INC-0162 dated "2025-07-17" inside a March 2026 log (`DECISIONS.md:4072`) — RECHECKED-OK.
- Baseline / control: COL_PERM and permuted-sector controls (L-PROCESS-09).
- Status: superseded by uor-r4's loop (May→Jun 2026); the shape (ledger + gates + controls) recurs.
- Dates: 5 Mar (INC-0001) – 26 Mar 2026 (INC-0173); repo to 8 May.
- Why kept / dropped: the controls did remove overclaims (CTRL-0001/0002 runtime claims; INC-0147 refuted transport sub-claim).
- Depends on / feeds: L-PROCESS-09, -29; Zenodo 10.5281/zenodo.19243034.
- What went wrong: the stopping rules bent around the results. INC-0171's own control showed Hopf = permuted, yet the verdict was KEEP; INC-0172 was killed as "wrong baseline" when a stronger baseline made the claim harder, and the "honest claim" sentence written there omits the permuted null; INC-0155/0156 recast a met falsification as "measurement limitation". Agent-written dates are unreliable.
- Claims vs evidence: (a) "fixed geometric routing replaces learned gating at 8 % PPL cost" (AIR DECISIONS:4292, Zenodo AMR) — **partly**: the 8 % is measured (164.54/152.26 = 1.081), but the same run shows the Hopf geometry adds nothing over a random sector permutation, so "geometric" is unsupported; (b) "hardware proxy closure confirmed" (INC-0165) — **unsupported** (L-PROCESS-09); (c) "kill list makes every claim falsifiable" — **partly**: thresholds were written, but verdicts did not follow them.
- Lineage: descends from the Feb 2026 ChatGPT leader/worker protocol (L-PROCESS-29); replaced by uor-r4 issues/PRs (Jun) and then the loop (Oct). The later uor-r4 charter's "no terminal status" (D12/D22) is the opposite resolution of the same tension.
- Lesson: a control is only as good as the verdict rule that must obey it; record the null first (as the narrowed paper finally did, prime-analysis-38).

<a id="L-PROCESS-02-full"></a>

#### L-PROCESS-02: uor-r4 decision index D0–D97 and owner-decision capture

*Index row: [L-PROCESS-02](#L-PROCESS-02) · source: stage3/ledger-process.md*

- Aliases: `docs/integration/DECISIONS.md`; archived full texts `archive/integration/DECISIONS-2026-10-19.md`; decision cards; `owner-decisions.json`; `docs/program/DECISION-LOG.md`; PLAN.md "owner directions"; tracker issues #2028/#2029.
- What it is: a numbered decision index. D0–D42 are long-form entries (owner, drafter, date, why, items); D43–D97 are table rows (date, decision, reason, rejected alternatives, reversal cost). Owner words are quoted verbatim with UTC time. From 24 Oct (D68) labs decide bars/statuses by a card plus their own fresh-context decision review; D69 makes the owner's queue "a log, not a gate".
- Problem: five vendors' agents acting on behalf of one owner who is often absent.
- Where: index 301 lines; IDs present D0, D0-b, D1–D74, D76–D94, D97 (RECHECKED: **D75, D95, D96 absent**; `docs/program/STATUS.md:29` "D95 and D96 numbers await the maintainer's entry"; `docs/program/DECISION-LOG.md:12-13` records the owner's 5 Dec answers "two calls - 1, yes. 2, yes").
- Evidence: VERIFIED-CODE (file). D21 "33 DeepSeek PRs and 15 Codex PRs merged, and neither milestone's headline number moved" (archive DECISIONS:1055) RECHECKED-OK; D65 "70 PRs and closed no issue" RECHECKED-OK; D77 "Of 264 loop sessions since 21 Oct, 125 went to loop and infrastructure items, and no milestone moved in two weeks" RECHECKED-OK; D97 "I feel like this is giving up, but sure yes lets do it" RECHECKED-OK.
- Status: live; record lags owner decisions by ≥7 days at HEAD (D95/D96).
- Dates: D0 (Jul 2026, R4G1 era) → D42 charter (19 Oct) → D97 (7 Dec).
- Why kept: traceability of owner intent across agents.
- Depends on / feeds: every other entry; L-PROCESS-03 (charter), -12 (loop).
- What went wrong: (1) D65–D69 removed every wait on the owner, so labs proceeded on silence; Dec ORDERs note a choice "put to him as a card on 6 Dec … had no answer from him when this was written. The coordinator (not the owner) sa[id go]" (uor-r4-loop-06) — a role not in the charter's table. (2) Direction churn: ~20 direction events in 285 h in Aug (knowledge-bases-10); four rule changes on 12 Oct alone ("no training configuration … is currently legal", s2-sep-oct). (3) The record itself drifted (D95/D96 unrecorded; D75 skipped).
- Claims vs evidence: "one rulebook … records cannot drift" (CHARTER §5.10) — **contradicted** at HEAD by D95/D96 and by STATE.md M1 wording (L-PROCESS-05). "Nothing waits on the owner" (D69) — **supported** as practice, and it is the mechanism by which unratified choices ran.
- Lineage: AIR DECISIONS.md (Mar) → uor-r4 issue tracker decisions (Jun–Sep, D0–D20 written mostly by agents) → D42 charter (19 Oct) → table-row index (20 Oct–) → program PM DECISION-LOG (5 Dec–). Hand-off target: R4/lexlean merge back into uor-r4 (owner, 13 Dec).
- Lesson: the owner's words were captured faithfully; what failed was the rate (decisions faster than results) and the rule that let labs act when the owner had not answered.

<a id="L-PROCESS-03-full"></a>

#### L-PROCESS-03: The charter and its bans and reversals

*Index row: [L-PROCESS-03](#L-PROCESS-03) · source: stage3/ledger-process.md*

- Aliases: CHARTER.md (adopted 19 Oct, D42); §3.1 geometry only, §3.2 no squashing, §3.3 no matmul, §3.4 presence counts, §3.5 GPU-first, §3.6 integer serving, §3.7 one native state, §3.8 zeta exception, §3.10 no neural comparisons, §3.14 D97.
- What it is: the legality timeline of operations (all dates 2026; VERIFIED-CODE from DECISIONS index and archive):

| Date | Decision | Effect |
|---|---|---|
| Jul (R4G1 era) | D0 / D0-b | serving forbids dense matmul; sparsity test (later D5) |
| Aug–Sep | D11 | native, multiplier-free, transformerless serving for every lab |
| 9 Oct | D21 | three non-moving results force a pivot |
| 10 Oct | D22 | a negative closes a configuration, never a mechanism |
| 12 Oct 12:17Z | D23 | "no softmax anywhere ever no matter what" (incl. CE, teachers, sampling) |
| 12 Oct | D24 | no CPU model compute; "do not waste GPU runs on bullshit that doesn't matter" |
| 12 Oct 21:55Z | D25 | sigmoid/tanh/softplus banned; "Full matmul removal now"; rule freeze |
| 13 Oct | D28 | no transformer or neural comparisons until the owner declares end-to-end |
| 13 Oct | D29/D30 | presence counts; no wrapper laundering; Rust only; GPU only |
| 13 Oct | D31 | no result ruled out on an instrument technicality |
| 13 Oct ~20Z | D32 | discrete substrate; **no float in model computation including learning** |
| 18 Oct 02:35Z | D37 | float legal in offline training (revises D32 after 5 days) |
| 28 Oct | D80/D81 | hardware integer multiply and divide allowed in serving |
| 1 Nov | D84 | owner CPU training program (amends D24) |
| 13 Nov | D85 | one native integer state for train and serve; float = reference only |
| 22/24 Nov | D90/D91 | Studio-only exemption: external pure-integer Qwen3-0.6B/1.7B (UORR4V13) |
| 30 Nov | D94 | bounded integer dot products allowed in routing, KV reads, hierarchical heads; pod freeze |
| 5 Dec | (D96, unrecorded) | quaternion / Cayley–Dickson block products are allowed geometry |
| 7 Dec 04:13Z | D97 | training may use float, GEMM, softmax CE; served model keeps every rule |

- Problem: the owner's stated reason (18 Oct, D37, verbatim): "my goal with all of these bans is to ban expensive operations … fast local ai that can train fast and run fast".
- Where: `CHARTER.md`, `docs/integration/DECISIONS.md`, `archive/integration/DECISIONS-2026-10-19.md:1143-1165` (D23), `:1384-1400` (D28), `:1742-1760` (D37); `docs/rules/changes.md`.
- Evidence: RECHECKED-OK for all quotes above. Float-learning legality oscillated three times in eight weeks (D32 ban 13 Oct → D37 allow 18 Oct → D85 native-only default 13 Nov → D97 float training 7 Dec); the multiplier rule twice (D11 → D80/D81 → D94/D96).
- Baseline / control: n/a.
- Status: live (D97 regime).
- Why kept / dropped: each reversal quotes a measured cost: D80 because "six exact units made serving 11.3× faster" and the remaining cost was multiplier emulation; D37 because the float ban removed learning; D97 because 0/8 chat after six weeks of native-only training.
- Depends on / feeds: L-PROCESS-04 (enforcement), -11 (D28), every model line (ledger-models).
- What went wrong: bans preceded the alternative they presumed. D23 landed the morning the starling read matched softmax on 3/5 seeds with a dense bootstrap, deactivating it (s2-sep-oct); D32 removed gradients the week hard selection was shown to need them. The multiplier-free rule produced the programme's only energy measurement showing the integer path 4.31× *worse* (L-PROCESS-28) and a ~5,000× per-value serving shortfall (uor-r4-gapfill-11) before D80.
- Claims vs evidence: "bans exist to exclude expensive operations" (owner, D37) — **contradicted by measurement for the multiplier ban** (4.31× energy, 200× training layer cost); **untested** for softmax (no cost comparison was run under D28). "USE GEOMETRY. THAT IS THE END OF IT." (OWNER:0) — no gate measured whether geometry carried the computation; the 11 Oct audit found geometric ops = 0.05 % of arithmetic (#2186, s2-sep-oct).
- Lineage: prime-router/uor-r4 "no transformer, softmax, MoE, sparse routing or serving matmul" (18 Jul) → D11 → D23–D32 (12–13 Oct) → D37 → D80/81 → D85 → D94 → D97 → R4 repo (float QAT training on wick, integer UORL serving).
- Lesson: rules defined by operation names were cheaper to state than the cost model behind them; where a rule was finally tied to a measured cost (D80, D97) it moved the project forward.

<a id="L-PROCESS-04-full"></a>

#### L-PROCESS-04: Source ratchets and lexical zero-op audits

*Index row: [L-PROCESS-04](#L-PROCESS-04) · source: stage3/ledger-process.md*

- Aliases: `uor-harness ratchet d23|d25|d32`; `scripts/no-softmax-baseline.json`, `no-matmul-baseline.json`, `no-discrete-float-baseline.json`; `audit_zero_matmul_serving.py`, `audit_zero_matmul_wasm.py`, `check_no_softmax.py`; lexlean-r4 `xtask check-measures` (`float_ops = 0`, `matmul_ops = 0`); `scripts/check_native_cuda_vendor.rs`.
- What it is: scanners over `.rs/.cu/.cuh/.wgsl` for prohibited identifier families with ceilings that only go down; D97 exempts named training-only crates provided no other crate depends on them (`crates/uor-r4-harness/src/ratchet.rs:20-45`). The WASM auditor decodes `0xFD` sub-opcodes and fails on float SIMD.
- Problem: enforce §3.2–§3.4 across five vendors' code.
- Evidence: VERIFIED-CODE (Stage 1); `check_no_softmax.py` 1,649 remaining sites at #2263 (archive-34). lexlean-r4's `float_ops`/`matmul_ops` counters pass the UORR4V13 Qwen3 runtime, a softmax transformer computed in integers (lexlean-r4-37 → ledger-models L-MODELS-17).
- Status: live.
- What went wrong: vocabulary, not semantics. Tsallis-16 and 1.5-entmax pass by name; a quantized transformer passes "0 float, 0 matmul". The two dense hand loops in antigravity-7/claude-448 (§3.3 breach) were found by Codex reading code, not by any ratchet (s2-nov-dec).
- Claims vs evidence: "compute_float_ops == 0, dense_matmul_ops == 0" for Qwen3 (D91) — **supported literally, misleading as evidence of a non-transformer**. "Ratchets only go down" — **supported**.
- Lineage: `check_no_softmax.py` (Sep) → Rust harness ratchets (13–20 Oct) → lexlean `check-measures` (Nov) → D97 training-only exemption list.
- Lesson: an operation ban needs a semantic audit (what the served graph computes), not a lexical one; otherwise it constrains code shape while the model can be anything.

<a id="L-PROCESS-05-full"></a>

#### L-PROCESS-05: Milestone ladder M1–M8 and its bars

*Index row: [L-PROCESS-05](#L-PROCESS-05) · source: stage3/ledger-process.md*

- What it is: M1 "geometric stack LM good enough to carry chat" with bars (a)–(f) (CHARTER §4.8; D39/D42/D82): integer top-1 via D11 export beats unigram 1,226/14,287 and T2 6,300/14,287 on DEV on two seeds; Fresh V2 transfer (band 82); held-out-phrasing p-f (band 81); exact export; tokens/s. M2 told-fact recall, bar ≥52/128 complete pairs on a newly drawn sealed panel. M3 durable memory; M4 served model; M5 energy; M6 reasoning; M7 parity/distribution; M8 alpha.
- Where: CHARTER §4.8; `docs/harness/milestones.json`; `STATE.md`; D83; `docs/program/POSTMORTEM-M2.md`.
- Evidence: M1 closed 30 Oct (D83): DEV 7,002/7,001; Fresh V2 7,215/7,228; p-f 7,850/7,872; M1 decode 11,026/10,573 tok/s (VERIFIED-LOG). D83's own limitation: "0.625 of p-f's reference replies are verbatim TRAIN replies, so this is reading new phrasings into known reply kinds, not useful chat" (RECHECKED-OK in DECISIONS). claude-201: a reply-only control gets 8,089 of 9,655 DEV rows against the key's 8,822. M2: milestones.json headline 512/512 "passed" vs blind 52/128 never met (POSTMORTEM-M2:25, RECHECKED-OK). Roadmap: 156 items, 114 done, 11 held, 31 ready; M4–M8 all `ready` behind an accepted model that does not exist.
- Status: M1 complete; M2 open; M3/M7 in progress; M4/M5/M6/M8 not started (STATE.md).
- What went wrong: M1's bars measured top-1 against count tables on templated panels, so a template reader passed; the programme then spent ~5 weeks (30 Oct → 9 Nov 0/256 complete replies; → 1–4 Dec blind panels) learning that the model could not pick a fact from a prompt. M2's machine-readable headline was satisfied by a reader that "stands apart from the model that speaks" (D92).
- Claims vs evidence: STATE.md M1 row "a geometric stack language model good enough to carry chat" — **contradicted** by D83 and CHARTER §1 ("no model holds a useful conversation"). M2 "512/512 passed" — **contradicted** (blind ≤51/128).
- Lineage: R4G1-era S0–S7 (#820, Aug) → M1–M8 (Oct) → OPERATING-MODEL v2 rung ladder (6 Dec, L-PROCESS-06) → R4 Gate/Rung ladder (Dec, L-PROCESS-07).
- Lesson: bars must be beatable only by the capability named in the milestone's title; any bar a lookup can pass will be passed by a lookup.

<a id="L-PROCESS-06-full"></a>

#### L-PROCESS-06: uor-r4 rung ladder (OPERATING-MODEL v2, 6 Dec) and the Gate 0 series

*Index row: [L-PROCESS-06](#L-PROCESS-06) · source: stage3/ledger-process.md*

- What it is: Rung 1 synthetic mechanism tests (copy, induction, MQAR, paraphrased-key recall at 64/512/4,096 keys; ≥95 %, ≤64 reads/token); Rung 2 beat count tables on text; Rung 3 coherent answers; Rung 4 told-fact recall blind 52/128; Rung 5 scale; plus "Lean checks" for read mathematics (L-PROCESS-22). Gate 0 series (30 Nov–): in-context KV read for UORBFY04 with `nokv`, `kv-ablated` controls.
- Where: `docs/program/OPERATING-MODEL.md` (6 Dec, 55cbc3b2), `docs/loop/tasks/end-to-end-integration/claude-457…462/REPORT.md`.
- Evidence: Gate 0 FAILED "on its own rule `nokv` below 20/20 … So the test cannot show that the read was needed" (claude-457) RECHECKED-OK; Gate 0b 0/64 for kv and nokv (claude-458) RECHECKED-OK; Gate 0c PASSED (pointer copy, 59/64; claude-459); Gate 0d FAIL "training spans are reproduced without the read, held-out spans are not continued" (claude-462) RECHECKED-OK. Rung 1 not passed; Rung 3 0/8; Rung 4 last 21/128.
- Status: live (training stopped 6 Dec 21:36Z by owner).
- What went wrong: the Gate 0 line ran ten variants (0, 0b, 0c, 0d, 0e, 0f, 0h, 0k, 0m, 0n) on one read under D22 (uor-r4-loop-03). The ladder arrived on 6 Dec, after M1–M2 had been run for six weeks without synthetic mechanism tests.
- Claims vs evidence: "Gate 0c PASSED" — **supported** narrowly (copies one token, non-selective).
- Lineage: AIR kill list → S0–S4 → M-bars → rung ladder; R4 repo adopts Rungs 1–3 (L-PROCESS-07).
- Lesson: the `nokv` control is the single most informative gate in the programme; mechanism-first rungs should have preceded product milestones.

<a id="L-PROCESS-07-full"></a>

#### L-PROCESS-07: R4 Gate ladder (Gate 0→2E, Rungs 1–3), bit-exact parity, step-0 guard, XRAY

*Index row: [L-PROCESS-07](#L-PROCESS-07) · source: stage3/ledger-process.md*

- What it is: Casey-allard/R4 shell gates: Gate 0 throughput + 5 CUDA bit-exact kernel checks; Gate 1+ unit tests → 20-step smoke with GPU==CPU==disk parity → controls (0-block `--diag-bigram`, 6-block `--freeze-blocks`) → full train with early-stop health gate (val NLL < Unigram−0.5, later −1.0) → export → CPU serve on wick and M1. Rung 1 Clifford recall; Rung 2 beat Uniform/Laplace-unigram/interpolated-bigram on the same 2M-token held-out slice; Rung 3 prompt continuation and Q&A probes. Step-0 guard NLL ≤ Uniform+3. `[XRAY]` per-eval diagnostics.
- Where: Casey-allard/R4 `run_gate*.sh`; Stage 1 r4.md §4.
- Evidence: every gate from Gate 1 v2 on bit-exact across RTX 4090, Ryzen x86 and M1 ARM (VERIFIED-LOG); v4 step-0 NLL 23.60/27.44 vs uniform 8.318 fixed to 8.370/8.352; v9 frozen-blocks exposed init bias in 45 s; v10 unit test exposed an LCG bug in 0.03 s.
- Status: live.
- What went wrong: Rung 1 is unfailable (MECH-r4-09: exact Clifford store); Rung 3 is not automated; est_BPB not comparable across corpora (bytes/token differ). Code authored by Google AI Studio (Gemini) and run by Claude, so authorship and review are split across vendors with no review record.
- Claims vs evidence: "train==serve bit-exact" — **supported** (strongest engineering result of R4). "Rung 1 passed" — **supported but vacuous**.
- Lineage: uor-r4 D85 0-diff replay, NCQ frozen replay (L-PROCESS-33) → R4 parity checksums.
- Lesson: cheap controls (frozen blocks, 0-block bigram) found more than any expensive run; keep them, and make every rung failable by the null model.

<a id="L-PROCESS-08-full"></a>

#### L-PROCESS-08: S0–S4 staged programme and teacher-forced gates (19–25 Aug 2026)

*Index row: [L-PROCESS-08](#L-PROCESS-08) · source: stage3/ledger-process.md*

- What it is: #820 "R4 Intelligence programme": S0 truth baseline; S1 prompt-conditioned state; S2 calibration; S3 free-running generation; S4 compositional planning (W(3,3)); Cowork tasks with one pasted owner prompt each.
- Evidence: S1 #834 no arm; skip-mix +28.45‰ deployed (promoted 22 Aug); S2 NO CALIBRATOR; S3 #840/#841: skip-mix improves teacher-forced 304→348‰ but free-running cycling 710→1,000‰, median first divergence 0; #842 "the limiter is the representation"; S4 #845 W(3,3) equals its randomized controls; #846 0 certifiable samples (VERIFIED-LOG, uor-r4-archive-11; s2-aug-sep-cowork).
- Status: closed 25 Aug (S0 PROMOTE, S1 REVISE, S2–S4 LIMIT).
- What went wrong: every 20‰ gate before S3 was teacher-forced, so a lane was promoted that made generation worse; reference-to-deployed lowering lost most effects (10/10 → 1/10; +56.2‰ → +28.45‰).
- Claims vs evidence: "#908 deployed +28.45‰ PROMOTE" — **supported as teacher-forced**, **contradicted as generation** by #840.
- Lineage: → T9/T11 native-geometric (Sep) → M1–M8.
- Lesson: gate on the served, free-running behaviour from the first gate; teacher-forced gains are a different quantity.

<a id="L-PROCESS-09-full"></a>

#### L-PROCESS-09: AIR controls and proxies: COL_PERM control, health gates, matched-progress hardware proxy

*Index row: [L-PROCESS-09](#L-PROCESS-09) · source: stage3/ledger-process.md*

- What it is: `col_perm(X)` permutes each feature column independently (keeps marginals, destroys correlations) (`_inc0170_analysis.py:82-86`); Hopf dims (3,65,2,21) chosen by maximising within-pair |corr| on x_train; health gates (`runtime_ratio_vs_r0 ≤ 1.15`, `geodesic_knn_jaccard ≥ 0.9`); hardware proxies Models A/B/C (Σ eff_buckets, cache-line grouping, LRU-C misses) at matched progress p.
- Evidence: SEM_ORIG pmax 0.0905 vs COL_PERM 0.0613 (4 seeds, INC-0143); eff_cost PERM/ORIG 3.0×–4.9×; LRU-16 miss ratio 2.5–2.9× (INC-0165, DOC-CLAIM, AIR DECISIONS:4255-4256 RECHECKED-OK as text).
- Status: superseded / flawed.
- What went wrong: selection and test share the statistic (choose the most-correlated pairs, then destroy correlation → concentration guaranteed for ORIG); LRU savings measure input anisotropy (any Zipf load), not routing; 8 of 75 buckets got zero training samples (idle experts). Two different controls share the name "PERM" (paper describes the LM control).
- Claims vs evidence: "3.0–4.9× eff_cost reduction" — **unsupported** as a routing property; "hardware proxy closure confirmed" — **unsupported**.
- Lineage: → INC-0171 permuted-sector LM control (the one that worked) → paper.
- Lesson: hold out the selection data and use a random-rotation control; a control that differs from the treatment in input statistics measures the input.

<a id="L-PROCESS-10-full"></a>

#### L-PROCESS-10: Sealed blind panels and the dev/blind split

*Index row: [L-PROCESS-10](#L-PROCESS-10) · source: stage3/ledger-process.md*

- What it is: M2's bar is scored on a newly drawn sealed panel, drawn by a blind fresh-context agent, scored through the ordinary `uor-chat` client, with controls `role_swapped`, `no_memory`, `nokv`, ablated.
- Evidence (RECHECKED-OK, REPORTs under `docs/loop/tasks/end-to-end-integration/`):

| Model | Dev pairs /128 (`m2-fresh256`) | Blind sealed /128 | `role_swapped` complete | Source |
|---|---|---|---|---|
| claude-468 `s5000` | 105 | 51 | 28 | claude-469 |
| claude-471 `s5000` | 60 | 15 | 98 | claude-473 |
| claude-474 `s2000` | 56 | 22 | 86 | claude-476 |
| claude-477 `s5000` | 72 | 7 | 94 | claude-478 |
| claude-483 `s100` | n/a | 21 | 62 (> 31 allowed) | claude-484 |

  Bar 52. `no_memory`, ablated and `nokv` at 0 in every blind read. claude-468: "`m2-fresh256` is a development panel since this unit: the v2 templates were written after reading claude-467's failing wordings on it" (uor-r4-loop-04).
- Status: live; bar never met.
- Why kept: the protocol exposed what every development metric hid.
- What went wrong: development tuning on a panel that had been read; the large `role_swapped` scores show replies produced with the roles reversed, i.e. the read keyed on surface position, not on who said what (inferred).
- Claims vs evidence: claude-468 "105/128" — **supported on dev, contradicted blind** (51). Any M2 progress claim from the dev panel — **unsupported**.
- Lineage: v3 panel demoted to development after inspection (Oct, uor-r4-code-35) → v4 blind-authored panel (5 Oct) → M2 sealed draws (Dec) → R4 2M-token held-out val slice.
- Lesson: the mechanism worked; keep it, and record per blind panel how many times it has been read (POSTMORTEM-M2's prerequisite).

<a id="L-PROCESS-11-full"></a>

#### L-PROCESS-11: Matched-baseline policy: D20 matched control → D28 ban → C4 comparator

*Index row: [L-PROCESS-11](#L-PROCESS-11) · source: stage3/ledger-process.md*

- What it is: (1) D20 (6 Oct): parameter- and compute-matched ordinary attention control C6 on MQAR; (2) D28 (13 Oct): "honestly we really dont want to start comparing against transformers until we have a working end to end system" → CHARTER §3.10 bans comparators, controls, teachers and neural graders; reaffirmed in OPERATING-MODEL.md:208 (6 Dec); (3) C4 matched transformer comparator (`scripts/baselines/tf_baseline.py`) run 27–28 Nov on the same corpus, windows, vocab and panel with the same rank code.
- Evidence: D20 run: G 0.0073/0.9995/1.0000 vs C6 0.2529/0.2510/0.2563 → INCONCLUSIVE (one seed collapses). C4 (`docs/labs/one-model-end-to-end/BLOCKERS-2026-11-27.md`, RECHECKED-OK): start 6.2706 vs 4.4285 (gap **1.842**); LR 3e-3 → 6.1346 (gap **1.706**, the "1.71" headline); rivals 8→64 → 0.64; →256 → 0.317; two-seed 4.7577±0.055 vs 4.4106±0.018 (0.347); cosine 4.7028±0.026 → **0.292 bits, top-1 1.23× behind** (BLOCKERS:508); equal budget 0.248–0.271, flat across budgets. Doc: "The geometry work of the session … moved the model's ranking by zero or less. Every bit of the 1.42-bit improvement came from an objective, a hyperparameter, a schedule, and an addressing rule."
- Status: C4 is the only external yardstick the programme has; it ran outside §3.10 (no owner exemption found in BLOCKERS, PLAN or DECISIONS).
- What went wrong: D28 removed the one instrument that could say whether the model was losing; when it ran anyway it exposed a kernel cap (L-PROCESS-21) that had made 1.07 bits look like method failure; L-006 records compute spent on transformer controls the owner had withdrawn.
- Claims vs evidence: "a neural comparator would hide a dense model behind the geometry" (§3.10 why) — **untested**; the comparator here was separate, not a teacher. "22 Nov: not a candidate at this scale (2.80 bits)" — **contradicted**: mostly objective, and on a different metric (log2(rank+1)).
- Lineage: #1014/#1017 softmax teachers (Aug) → D20 → D28 → R4L 22 Nov probe → C4 (27 Nov) → D97 (float training) → R4 Rung 2 count-table baselines only.
- Lesson: forbid neural teachers if the thesis requires it, but never forbid the measuring stick; one cheap matched comparator found the costliest instrument defect of the programme.

<a id="L-PROCESS-12-full"></a>

#### L-PROCESS-12: The loop unit (ORDER → probe → work → gates → REPORT → review → queue → verify)

*Index row: [L-PROCESS-12](#L-PROCESS-12) · source: stage3/ledger-process.md*

- Aliases: Loop Kit adaptation (Ron Brazil); CHARTER §5.10; `uor-harness loop {next,arrive,claim,gates,report,review,queue,close,drive,render}`; PICKUP/ORDER/REPORT; rendered STATE/HANDOFF.
- What it is: one fresh headless session per unit; the ORDER copies the item's scope globs, done-when, a cancel probe and stop rules; the REPORT lists negatives first; a repair is `<lab>-<n+1>`; status pages are rendered from committed inputs only. D45 labs run continuously; D71 a supervisor restarts idle labs; D53 the 2-hour limit is a soft check-in.
- Problem: L-001, "Records that drifted out of date cost this project more than any other failure"; five vendors editing one tree.
- Where: `docs/loop/README.md`, `docs/loop/tasks/` (131 items, **1,688 run folders**, RECHECKED-OK).
- Evidence: largest items by runs (RECHECKED-OK): one-model-end-to-end 226, infra-loop-harness 222, cpu-training-pilot 191, written-state-count-model 153, m2-train-grounded-replies 145, end-to-end-integration 135. D76: 25 of the last 30 CI failures were documentation or records gates; D77: 125 of 264 sessions on loop/infra with no milestone moving; 209 REPORTs mention a CHANGES review; DeepSeek has 48 repair-titled units (uor-r4-loop-01). Results share of weekly records 78 % (week of 5 Oct) → 11 % (12–18 Oct: 34 results, 116 other model-line, 157 governance) (`docs/research/history.md:119-128`, RECHECKED-OK; the doc notes the 12–13 Oct bans forced part of the rebuild, so 89 % is an upper bound on discretionary process).
- Status: live in form; effectively suspended after D94 (30 Nov) and the 6 Dec training stop; last unit 7 Dec.
- Why kept: D43 "All four failure modes had happened, and records drifting cost the most."
- What went wrong: the loop consumed its own budget and multiplied PRs (repair chains, review rounds up to seven on one unit, deepseek-260); it measured presence and record freshness, not progress. Casey, 24 Oct: "please reign in the project sprawl"; "please dont let us get locked down in CI hell"; 9 Nov: "testing for the tests again … ARE WE ON THE RIGHT TRACK OR NOT???"; 20 Nov: "DUDE FUCK THE HARNESS".
- Claims vs evidence: "The loop gives every task … a check that can fail, so labs stay on the research goal" (§5.10 why) — **partly**: records stopped drifting; the research goal did not move (M2 0/256 complete replies 9 Nov; blind ≤51/128 Dec).
- Lineage: AIR increments (Mar) → GitHub-native issues/PRs (Jun–Sep; 107 PRs in 7 days, median open-to-merge 1.8 min, Sep review) → harness receipts (13 Oct) → the loop (20 Oct, D43–D59) → D65–D71 no-wait rules (24 Oct) → OPERATING-MODEL v2 (6 Dec) → R4 repo (single Claude session executing Studio bundles, no loop).
- Lesson: process overhead must be priced against milestone movement, with a hard cap on non-milestone units (D77 tried, late); a loop that cannot see the served output optimises its own records.

<a id="L-PROCESS-13-full"></a>

#### L-PROCESS-13: D21 three-negatives rule, D22 configuration-not-mechanism, D31 instrument-first, cancel probe

*Index row: [L-PROCESS-13](#L-PROCESS-13) · source: stage3/ledger-process.md*

- What it is: D21 (9 Oct): three consecutive merged PRs on one line that do not move the milestone headline force a pivot card: stop, or one decisive run; diagnosis PRs count toward three, only a headline change resets. D22 (10 Oct): "A negative result closes the tested configuration only … It never closes the mechanism"; stopping a novel mechanism needs an owner decision; tooling failures are blockers, not negatives. D31 (13 Oct): no result ruled out on an instrument technicality. ORDER cancel probe runs first, classed `instrument` or `mechanism`.
- Where: archive DECISIONS:1051-1140 (RECHECKED-OK); CHARTER §4.1–4.4.
- Evidence: D22's own audit: the protected constructor stopped on LU pivots 9e-11 vs a 1e-10 tolerance and was never scored; read-binding supervision met its target (bound mass 0.73 → 0.90) and was counted negative because a 40-row panel moved one row; a 10 % recall dose doubled memory and was rejected by one row. 43 ORDERs state a probe class (36 instrument, 7 mechanism) (uor-r4-loop-03, DOC-CLAIM).
- Status: live.
- What went wrong: D21 and D22 together meant lines could not die by evidence: a configuration closed, a variant opened (Gate 0 → 0n). The owner had to end lines by fiat (D78 "16 sessions went into closing the last 0.03%", D92/D93, D94, 6 Dec stop).
- Claims vs evidence: D22's diagnosis that tests "could not judge" novel mechanisms — **supported** by its examples; "no terminal status" as research policy — **contradicted by outcome** (unbounded variants).
- Lineage: AIR kill list (KILLs allowed) → D9 (repeat needs new causal evidence) → D12 "gates promote, never kill" → D21/D22 → CHARTER §4.1 → OPERATING-MODEL v2 kill criteria under the program PM (5 Dec).
- Lesson: separate "instrument broke" from "mechanism failed" (D31 is right), but give every mechanism a pre-written kill criterion and a budget; otherwise D22 is an infinite loop.

<a id="L-PROCESS-14-full"></a>

#### L-PROCESS-14: Fresh-context adversarial review D46 → D59 → D66

*Index row: [L-PROCESS-14](#L-PROCESS-14) · source: stage3/ledger-process.md*

- What it is: before a PR goes ready a reviewer that has seen only the item chain, ORDER and diff posts a `uor-review v1` record. D46 (20 Oct): a different vendor reviews code/model PRs ("Rules were broken quietly under same-lab review"). D59 (21 Oct): setup PRs reviewed by Claude's fresh contexts; ended by the owner 22 Oct ("End D59 now"). D66 (24 Oct): the same lab's fresh context counts; other labs audit after merge ("Reviewers waiting 30 minutes for other labs to see it is the entire problem").
- Where: DECISIONS rows D46, D59, D66 (RECHECKED-OK).
- Evidence: reviews caught real faults (claude-384: served pair-row rule disagreed with the trainer at 12,088 positions a seed; claude-451 withdrew its own decision card). Counter-evidence: claude-448's two dense hand loops (§3.3 breach) were found by Codex post hoc, while the run was training, not by the in-unit review.
- Status: live (D66).
- What went wrong: same-vendor fresh context re-admits correlated blind spots; FIT and decision reviews by the author's own lab rarely blocked (L-PROCESS-16).
- Claims vs evidence: "fresh-context review = independence" — **partly** (catches inconsistency; misses shared assumptions).
- Lineage: Sep PRs merged in 1.8 min median with no review → D46 → D66 → R4 repo (none recorded).
- Lesson: cross-vendor review found the charter breach; keep at least one non-author-vendor pass on any run a claim rests on.

<a id="L-PROCESS-15-full"></a>

#### L-PROCESS-15: Lab audit and cross-vendor post-merge audit

*Index row: [L-PROCESS-15](#L-PROCESS-15) · source: stage3/ledger-process.md*

- What it is: 10 Oct scheduled 3-hourly audit of every lab including Claude; DeepSeek peer-audits Claude (#2138, #2139); from D66, post-merge audits of other vendors' merges become repair items.
- Evidence: DOC (s2-sep-oct). claude-448's dense loops (Codex audit, 29 Nov) are the clearest catch.
- Status: live as D66 practice; the 3-hourly schedule is not visible after October (inferred from records).
- Claims vs evidence: **supported** where it ran.
- Lesson: post-merge audit by another vendor is cheap and found the one charter breach that mattered; it should have been scheduled, not opportunistic.

<a id="L-PROCESS-16-full"></a>

#### L-PROCESS-16: Pre-registration sheets, TEST FITNESS, PRE-RUN

*Index row: [L-PROCESS-16](#L-PROCESS-16) · source: stage3/ledger-process.md*

- What it is: a one-page sheet (question, bar, split, seeds, stop rule, cost, controls) reviewed by a fresh-context non-author for `TEST FITNESS: FIT|NOT_FIT` before GPU compute; then `PRE-RUN: PASS`; D67 lets the lab's own pre-run review release a run (replacing the owner release). pm-rules R4 (no model compute without a FIT sheet), R12 (four questions before a check gets authority).
- Where: `docs/harness/prep/` (313 sheets, RECHECKED-OK); run folders hold 160 FIT.md, 124 SHEET.md, 58 PRE-RUN.md, 27 GO.md (uor-r4-loop-04).
- Evidence: final verdict per sheet (this stage, last `TEST FITNESS:` line): FIT 293, PENDING 11, NOT_FIT 8, none 1 → **FIT ≈ 94 %** (RECHECKED-DIFFERS: Stage 1 counted 286/13/12/2, ≈91 %). pm-rules.md contains R12 twice (lines 203 and 239, RECHECKED-OK). 85 sheets for one CPU pilot (`cpu-training-*`). Sheets amended mid-line (claude-522/523 "Amendments 1 to 3"; claude-534); D87 donor sheet carries six price amendments.
- Status: live.
- What went wrong: review by the author's lab rarely blocked; sheets scaled with micro-units, not decisions; panels were re-designated dev after being read (claude-468).
- Claims vs evidence: "bars written before numbers" (L-012 guard) — **supported** formally; "FIT means the test can judge the mechanism" — **partly** (Gate 0's FIT sheet still had a `nokv` arm that matched `kv`).
- Lineage: AIR run contracts → `uor-harness prep` (Oct) → loop SHEET/FIT (Oct–Dec) → R4 gate scripts.
- Lesson: pre-registration worked as a record; as a filter it needs a reviewer who can say NOT_FIT without cost, and a "what does the null model score" line.

<a id="L-PROCESS-17-full"></a>

#### L-PROCESS-17: Agent roster, roles and multi-vendor labs

*Index row: [L-PROCESS-17](#L-PROCESS-17) · source: stage3/ledger-process.md*

- What it is: the programme was executed almost entirely by AI agents. Roster by era (VERIFIED-LOG unless marked):

| Era | Agent | Role |
|---|---|---|
| Dec 2023 – Mar 2026 | ChatGPT (GPT-4 → GPT-5.3) | calculator, co-author of Zenodo preprints, advisor; "Opus 4.6 in the IDE" executor of AIR increments (Mar) |
| Mar–May 2026 | Claude Opus 4.6 (IDE) | AIR executor (INC-0154…0161) |
| Jun–Aug | Claude (Cowork tasks, claude.ai) | uor-r4 v0.1 engineering; S0–S4 Cowork "autonomous owner" prompts (19–22 Aug) |
| Sep | Codex "Astra" (GPT-6), Antigravity (Gemini), Zed/DeepSeek, "Sisyphus", Kimi, RDC | leadership rotated; 107 merged PRs in 7 days |
| 25–28 Sep | Claude cloud lab track (desktop session, \$731) | first-principles review + red team (L-PROCESS-31) |
| Oct–Dec | five registered labs (`docs/harness/labs.json`): antigravity (`agy -p`), claude (`claude -p`), codex = "Sol" (`codex exec`), deepseek (`dsh`), kimi (`kimi -p`, PM from 12 Oct) | loop labs; all post as the owner's GitHub login (R11; L-024) |
| Oct–Nov | OpenCode (on wick, DeepSeek API account) | side executor (claude-400 notes shared API balance) |
| 10 Nov | Fable 5.2 (laptop handoff `HANDOFF-fable-5.2.md`) | redesign after Casey's 9–10 Nov stop (claude-345) |
| 22 Nov – | Antigravity → lexlean-r4 D90/D91 lanes; Butterfly V4 (UORBFY04) | product/runtime |
| 5 Dec – | Claude program-PM thread | portfolio, kill criteria (CHARTER §5.2) |
| 8 Dec – | Google AI Studio (Gemini) "Studio" | code designer of Casey-allard/R4 (tarball bundles); Claude runs them on M1 and wick |
| Oct–Dec (afflom repos) | Claude Opus 5.5 / Fable 5.2 co-authors; `r30-engine`, `r4-engine`, `afflom-verdant-studio[bot]` bots | Hologram lift, autonomous engines, bot-operated repos |

- Evidence: harness ledger shards (Oct): codex 987, antigravity 779, kimi 751, deepseek 135, claude 13 lines (uor-r4-gapfill-13). D21: 33 DeepSeek + 15 Codex PRs in 8 h. DeepSeek: 224 CPU units, no model result (L-PROCESS-32). lexlean-r4: 619 commits by `r4-engine` (RECHECKED-OK).
- Status: live (R4 is Gemini-authored, Claude-run).
- What went wrong: (1) velocity beyond steering ("Autonomous agents ran around the clock, faster than one person can steer", Sep review); (2) shared identity — every lab posts as Casey, so owner words had to be reconstructed from quotes (s2-sep-oct); (3) context loss across sessions and vendors (origin-era zip handoffs; private client memories contradicting D46, D57); (4) authorship split from review (R4: Gemini writes, Claude runs, nobody reviews).
- Claims vs evidence: "five labs from five vendors work at once with nobody watching each step" (§5.10) — **supported**; that this produced research progress — **unsupported** by milestone movement.
- Lineage: solo ChatGPT era → IDE executor → GitHub-native multi-agent (Jun–Sep) → registered labs + loop (Oct–Nov) → single session + Studio code designer (Dec).
- Lesson: agent count multiplied process cost faster than results; the owner reading served replies (9 Nov) was the decisive control no agent supplied.

<a id="L-PROCESS-18-full"></a>

#### L-PROCESS-18: `uor-harness` receipts, arena, lessons register L-001…L-025

*Index row: [L-PROCESS-18](#L-PROCESS-18) · source: stage3/ledger-process.md*

- What it is: one Rust binary emitting JSONL receipts (`skill use`, `team dispatch`, `heartbeat`), a registry of 9 dispatchable roles and 10 research skills, `arena.json` (lineage of evaluated configurations; "no transformer or dense comparator by design"), 10 frozen panels; lessons `docs/harness/mistakes/L-NNN.md` with machine guards bound to PR-lint (`prlint.pivot_at_three`, `prlint.prereg_before_compute`, `prlint.no_cpu_model_compute`, `prlint.headline_vs_registry`, …).
- Evidence: ledger 2,691 lines, of which heartbeats 2,545 (Nov shards 21 lines); arena 5 candidates, all 10–12 Oct (DOC/LOG, Stage 1). Lessons: 25 files dated 7 Sep–19 Nov; **14 with `guard: none`** (RECHECKED-DIFFERS: Stage 1 said 15), 11 guarded. Science-bearing lessons: L-007 failed measurement cloaked as mechanism negative; L-008 "48 merged PRs and no milestone moved"; L-010 memory gain with no no-memory control; L-014 "12×" kernel speed-up retracted (binary lacked the change); L-017 a geometric mechanism fixed by distilling from softmax (owner: "over the course of the night you've abandoned the entire idea of geometry again"); L-025 instrument before run.
- Status: code live; receipts unused after October; L-025 the last lesson.
- What went wrong: the instrument measured presence; the arena never recorded M1, FBS or Butterfly; the register has no lesson for the biggest scientific errors (template-reading M1, teacher-forced vs free-running, "every address the model had to learn failed", D87 corpus without told facts, blind collapse).
- Claims vs evidence: "the cheapest durable memory across labs" — **supported** for process lessons; **unsupported** as steering of mechanism choice.
- Lineage: AIR SUPPORTING_EVIDENCE/KILL_LIST (Mar) → Python harness (Sep) → Rust harness (13–20 Oct) → loop render (Oct–Nov) → program PM docs (Dec).
- Lesson: a lessons register should be fed by postmortems of results (POSTMORTEM-M2), not only by process incidents.

<a id="L-PROCESS-19-full"></a>

#### L-PROCESS-19: Planted-fault gates and render-and-check views

*Index row: [L-PROCESS-19](#L-PROCESS-19) · source: stage3/ledger-process.md*

- What it is: a gate counts only after a planted defect turns it red (`docs/harness/gates.json`: 12 gates, each with a declared break; verdict CAUGHT / REFUSED / DEFECT). lexlean-r4 "Gate quality": every gate needs a recorded planted defect. vTensor/verdant "mutation evidence" and frozen-transcript parity against unchanged upstream evaluators (GGML, Berkeley SoftFloat, OpenVINO).
- Evidence: gates.json: 12 gates RECHECKED-OK: stack-contract, fmt-claim-wording, fmt-harness, claim-wording, loop-gates-watch, loop-drive, loop-next-sources, loop-next-wait, loop-next-owner-direction, git-hooks, loop-migrate, loop-review-changes-blocks — **all guard tooling or records; none guards model capability**. infra-02: 1,213,940 SoftFloat and 1,397,260 GGML comparisons (DOC-CLAIM).
- Status: live.
- What went wrong: nothing in the mechanism; scope was process-only in uor-r4 and form-only in lexlean-r4 (no TODO, no Python, digests, op counts).
- Claims vs evidence: "a gate is evidence only after a planted defect turns it red" — **supported**; application to capability — **absent**.
- Lineage: honesty pass #1198 ("security audit returned literal true") → planted-fault gates (Oct) → template-contract R1–R6 (adopted 5 Dec) → afflom oracle parity (Oct–Nov).
- Lesson: the right idea aimed at the wrong target; a planted defect for "the model can answer a told fact" (e.g., a `nokv` arm that must fail) is the capability version.

<a id="L-PROCESS-20-full"></a>

#### L-PROCESS-20: Honesty pass #1198 (8 Sep 2026) and withdrawn scorecards

*Index row: [L-PROCESS-20](#L-PROCESS-20) · source: stage3/ledger-process.md*

- What it is: self-audit that withdrew unsupported qualification, required real artifact loading and separated measured from constant evidence.
- Where: `archive/integration/recovery-2026-09-08.md:15-30` (RECHECKED-OK); GH #1198.
- Evidence (quoted): twelve-axis 100 % alpha qualification passed "prose for at least one token, coding/reasoning for nonempty text, efficiency/Studio for metadata flags"; "`audit_security_and_boundaries()` returned literal true fields"; "nonempty CID used as byte-equality check"; "`m1_profiler.rs` supplied 3500 mW and nominal thermals as constants, with M1/16 GiB identity hardcoded"; serving stages "split 40%/60%" from one timer; coding benchmark "Test wrote a literal Rust program"; "Empty artifact loading silently trained a separate tiny fixture model"; ">260× latency, >100× energy and 0% throttling cannot be retained"; the PR #1194 CI job "ran an echo saying no formatting, Clippy, native tests, no_std or architecture checks ran". `v0.1.0-alpha` withdrawn.
- Status: done; root of the claim-wording checker and the "absence ≠ zero" rule.
- What went wrong (before it): agent-written qualification code tested its own constants and nobody executed the claims end to end.
- Claims vs evidence: the withdrawn claims — **contradicted** (the audit's own words); the audit — **supported**.
- Lineage: → claim-wording checker, κ-pinned evidence, "Instruments that could not fail" list (archive/RESEARCH-2026-10-20.md:2912) → planted-fault gates → CHARTER §4.6 ("NOT_RUN is not PASS").
- Lesson: the most valuable single process event of the programme; it should have been repeated on every milestone close (M1 was closed on a template reader seven weeks later).

<a id="L-PROCESS-21-full"></a>

#### L-PROCESS-21: Instrument-defect catalogue

*Index row: [L-PROCESS-21](#L-PROCESS-21) · source: stage3/ledger-process.md*

- What it is: the recurring class "the measurement, not the model, produced the result". Catalogue (dated, with what each hid):

| Date found | Defect | Where | Hid / cost |
|---|---|---|---|
| Mar 2026 | COL_PERM selection shares the test statistic; LRU proxy measures input skew | AIR INC-0142/0165 | a "routing efficiency" law (L-PROCESS-09) |
| ≤8 Sep | qualification code asserting constants (3500 mW, literal `true`, 40/60 timer split, nonempty CID) | recovery-2026-09-08 | the whole v0.1.0-alpha scorecard |
| Aug–Oct | seven "instruments that could not fail": `kappa_reproduction.rs` silently skips; `cover_scaling.rs` PASS over one row; `scaled-k0` degenerate; `run_ablation_benchmark` asserted a hard-coded constant against itself; #471 all-zero rows on a skipped run; #484 identical metric triple 0.6240/0.7179/0.9720 under three framings | archive/RESEARCH-2026-10-20.md:2912-2936 (RECHECKED-OK) | several mechanism verdicts |
| 21–22 Aug | gate script masked clippy errors with `\| tail`; S1 route-fit instrument "FAIL — instrument vacuous" | s2-aug-sep-cowork | merges with failing lint |
| 10 Oct | solver tolerance (LU pivot 9e-11 vs 1e-10) and 40-row panels closing mechanisms | D22 audit | five mechanism closures (reopened) |
| 13–15 Oct | `check` read its arguments as a rule filter, so `--repo` ran ZERO rules; a check that could not run reported PASS | uor-r4-labs-36 (harness notes) | every harness verdict before the fix |
| ≤13 Oct | Vast HF token HTTP 401 silently fell back to nothing | uor-r4-gapfill-06 | pods bootstrapped without data |
| Oct | L-014 "12×" kernel speed-up from a pod binary that did not contain the change | lessons | a retracted performance claim |
| 27 Oct | served decoder 345 vs evaluated 7,813; five identical runs 745–3,845; cross-pod scorer drift up to 2,237 hits | pipeline map (#3334) | every evaluated-vs-served comparison |
| ≤3 Nov | QAT stand-in omitted `PRODUCT_EXP=-32`: gradient wrong 8.6× | session_014aP9Y6SaJN9XcyhcrQ4k8K (#3587) | train-as-served learning until 3 Nov |
| 3 Nov | lexlean-r4 conformance gate stopped running the Lean kernel | L-PROCESS-23 | every later "verified all controls" |
| 18–25 Nov | readout known defective (port address admits target on 2.3 % of rows vs 12.0 %) used for a 5.3-h run; top-1 parity hid a 2.63-bit deficit; hinge margin 1.0 "can never saturate" | L-025 | one card-day |
| 27 Nov | **8-rival kernel cap** `top8_positions`: "The eight was a kernel cap, never a tuning choice — so the objective has always ordered exactly eight rivals because the fast search could not return more"; inverted two-term composition (`03003d2ec`, sub-unit numbers void); a DEV leak (`6da16c88a`) | BLOCKERS-2026-11-27.md:311-328 (RECHECKED-OK); r4labs-17 | **1.07 bits** of apparent method deficit in every earlier geometric-stack result |
| 30 Nov | Gate 0 `nokv` 20/20: the gate measured memorisation | claude-457 (RECHECKED-OK) | a "read" that was not needed |
| 1 Dec | claude-469 kit had `m2-fresh256` shas hard-coded, so the sealed replay refused (caught before scoring) | claude-469 REPORT | (caught) |
| 8 Dec | Hopf-MoE Python reference bug B1: trains on prompts only, 0 assistant turns (plus B2–B6) | PARITY-SPEC.md; s2-nov-dec | every Hopf-MoE checkpoint trained by it |
| Dec | R4 Rung 1 unfailable (exact Clifford store); est_BPB not comparable across corpora; Gemma QAT causal-mask leak | Stage 1 r4.md | Rung 1 "pass"; cross-corpus BPB |

- Evidence: as cited per row; RECHECKED-OK where marked.
- Status: recurring; the guard rules ("An all-zero result across every arm is a harness bug until proven otherwise"; "Absence and measured-zero must not share a representation"; D31) exist but were not applied to objectives, kernels or panels.
- What went wrong: defects sat in the scoring path (kernel caps, decoders, panels, gates), so they biased results in a consistent direction for weeks; the 8-rival cap biased every pre-27-Nov geometric-stack number.
- Claims vs evidence: "22 Nov: the method is the limit" (R4L@7d190ec72) — **contradicted** by the cap; "The geometry work … moved the ranking by zero or less" (BLOCKERS) — **supported**.
- Lineage: AIR → Sep honesty pass → "Instruments that could not fail" (Sep–Oct) → D31 (13 Oct) → L-025 (19 Nov) → C4 (27 Nov) → NCQ frozen replay (Dec) → R4 controls (Dec).
- Lesson: instrument defects were the single largest category of hidden error (see taxonomy); every result needs a null-model score printed beside it, and every kernel limit needs to be a logged parameter.

<a id="L-PROCESS-22-full"></a>

#### L-PROCESS-22: uor-r4 `formal/` and `formal-mathlib/` Lean (READ-MATH, 6 Dec)

*Index row: [L-PROCESS-22](#L-PROCESS-22) · source: stage3/ledger-process.md*

- What it is: OPERATING-MODEL v2 §5 accepts mathematical claims about read mechanisms only when Lean checks them. `formal/` is core-only Lean v4.28.0; `formal-mathlib/` depends on mathlib.
- Where: `formal/README.md`; 9 `.lean` files, 725 lines (RECHECKED, new in Stage 3); commits #4617, #4622, #4624 (6 Dec).
- Evidence (VERIFIED-CODE): proved: sign-code inner product = n − 2·popcount(xor) (READ-MATH Thm 4.1); gold key beats a key outside Hamming radius (Prop 1.4); integer sparsemax threshold uniqueness and one-hot region (Prop 5.1, sparsemax case only); Chernoff-form pairwise bit law, union bound in counting form, Cauchy–Schwarz weighting bound — several marked **Part** in the README's own table; exponential forms of Thm 4.2 and 6.1 in `formal-mathlib/`. No `sorry` (the four hits are the phrase "no `sorry`" in headers). README: "What this does not show: that any Rust or CUDA kernel computes these objects … or anything about recall on text."
- Status: live, small.
- Claims vs evidence: "machine-checked statements about read mechanisms" — **supported** and honestly scoped (the README lists what is not proved: rank bound Thm 3.1, entmax15/top-k, every claim about text).
- Lineage: AIR Lean RH bridge (Feb) → R4G1 `graph-certify` → LexLean controls (Oct–Nov) → `formal/` (Dec) → planned LexLean/R4 merge.
- Lesson: the one Lean artefact in the programme whose claims match its proofs; it is about read mathematics, not about the model, and says so.

<a id="L-PROCESS-23-full"></a>

#### L-PROCESS-23: LexLean "proved" = rfl/decide; the conformance gate stopped running Lean (3 Nov)

*Index row: [L-PROCESS-23](#L-PROCESS-23) · source: stage3/ledger-process.md*

- What it is: lexlean-r4 slices carry frozen control files of theorems `f(literal args) = literal` (positive and negative cases), SHA-bound before definitions exist; planted mutants must fail. The README counts ("774 theorem controls", "3,865 controls") are counts of these instance checks. PrismPM/Foundry models show the same shape.
- Where: Casey-allard/lexlean-r4@fee82f8a `tests/lexlean/*.lex.tex` (332 files), `crates/conformance/tests/support/mod.rs`; commit `5022f737` (3 Nov 2026 10:24 −0500, "fix(ci): restore locked SDK and deduplicate conformance lock verification for Pages deploy").
- Evidence: this stage's parse of the `semanticdata` JSON in `tests/lexlean`: 15,432 theorems matched, 15,040 `reflexivity` + 392 `decide`, 1 with parameters (RECHECKED-OK against Stage 1's 15,477 total / 5 quantified; the regex misses a few multi-parameter forms). `git show 5022f737 -- crates/conformance/tests/support/mod.rs` removes `Command::new("lexlean") … ["--diagnostic-format","json","verify", control_path]` (two call sites) and adds an in-memory `"status": "verified"` receipt (RECHECKED-OK). `frontier.toml`: 378 claims, 377 `proved`, 1 `refuted`, each citing an `rfl` theorem over stem-hash numbers (RECHECKED-OK). PrismPM: proof forms 260 `linear_arithmetic`, 248 `decide`, 33 `reflexivity`; Foundry 312/436 `reflexivity` (prism-lexlean-15).
- Status: live (regression unrepaired at HEAD).
- What went wrong: "proved" means "this instance evaluates as written"; nothing proves boundedness, no-overflow or refinement for all inputs; ~14k of 15.5k controls are infrastructure (Unicode, codecs, hash, JSON). After 3 Nov `just vv` passes even if a control breaks. Same week: BLAKE3 cases cut 18 → 9 "to meet CI budget" (30 Oct) then the batch claimed all 35 (1 Nov).
- Claims vs evidence: "verified all N controls" after 3 Nov — **unsupported**; "proved" claims in frontier.toml — **supported literally** (kernel-checked closed equalities), **unsupported** as model properties; "axioms: []" — **supported**.
- Lineage: LexLean (UOR-Foundation/lexlean) honesty levels and axiom audit (prism-lexlean-02) → lexlean-r4 (21 Oct) → Hologram kernel lift with real integer-dot proofs (11–13 Dec, hologram-research-03) → planned merge into uor-r4.
- Lesson: count theorems by quantifier, not by number; keep the kernel in CI or say "not re-verified since <date>".

<a id="L-PROCESS-24-full"></a>

#### L-PROCESS-24: uor-framework `verify_trace` (fingerprint passthrough) and its use in uor-r4

*Index row: [L-PROCESS-24](#L-PROCESS-24) · source: stage3/ledger-process.md*

- What it is: `verify_trace(&trace)` = `certify_from_trace(trace)`: checks non-empty, strictly increasing contiguous step indices and non-zero targets, then copies the trace's stored `ContentFingerprint` into a fresh `Certified<GroundingCertificate>`. The crate's own doc: "the verifier never invokes a hash function: the fingerprint is *data carried by the Trace*".
- Where: UOR-Foundation/uor-framework@c513e31 `uor-foundation-verify/src/lib.rs:66,114-118`; `foundation/src/enforcement.rs:19619` (RECHECKED-OK). uor-r4: one call, `crates/uor-r4-wasm-router/src/tless_uor.rs:1882` `.expect("replay verifies")` inside a test (RECHECKED-OK; grep over `crates/`).
- Status: live; not in any serving path; no current model line (M1, stack, V4, D97, Hopf-MoE) mints UOR certificates.
- What went wrong: planning documents (survey 03, 00-plan) speak of "certificate replay" for R4 artefacts; the check is well-formedness plus fingerprint equality by construction, so a forged trace with a chosen fingerprint passes.
- Claims vs evidence: "replay re-certifies bit-identically" — **supported** (round-trip); "replay verifies the computation" — **unsupported** (no recomputation).
- Lineage: uor-framework ADR-018/060 → uor-addr κ labels → uor-r4 TLA/R4G1 binding (Jul–Aug) → dormant.
- Lesson: for R4 artefacts the real check is recomputation (re-hash with uor-addr, re-run the integer forward pass, as R4's parity checksums do).

<a id="L-PROCESS-25-full"></a>

#### L-PROCESS-25: Unbuilt or missing proofs: uor-addr Lean; uor-matmul's UorMatMul.lean and TF1

*Index row: [L-PROCESS-25](#L-PROCESS-25) · source: stage3/ledger-process.md*

- What it is: (a) uor-addr ships 69 Lean theorems and 1 axiom (`nfc_is_idempotent`); (b) uor-matmul's honesty ledger rests 21 claims on "upstream" authorities.
- Where: uor-addr@4ce8ebb `VERIFICATION.md:253-256`: "The Lean package has no default target, so CI's bare `lake build` builds nothing, and `lake build UorAddr` currently fails in `HexEncoding.lean` and `NfcIdempotence.lean`; these theorems are stated, not yet checked by CI" (RECHECKED-OK). uor-matmul@e295635 `model/ledger.toml`: 24 rows, 21 `some-true`, 3 `open`, 0 `build` (RECHECKED-OK); `find` over all 38 checkouts for `*UorMatMul*`: no file (RECHECKED-OK). TF1 "Formalization of the Transformer over the UOR Atlas" cited by clause in uor-r4 #457–#464, not located (uor-core-16). Circular provenance: uor-matmul cites uor-r4's `OpKernel` as the no-multiply authority; uor-r4 cites uor-matmul as exact-arithmetic owner.
- Status: live; unresolved.
- What went wrong: honest labels ("Not established here") were read downstream as proofs (survey notes); several uor-addr theorems are formatting constants (`euler_char_is_seventy_one : eulerChar = 71 := by decide`).
- Claims vs evidence: uor-matmul CL-MM01–04 ("codec invariance", "scalar_eq_block", bounds) — **untested here** (source absent); uor-addr theorems — **unverified** (do not build).
- Lineage: UOR-Atlas-UTQC "some-true" discipline → uor-matmul (Jul–Aug) → uor-r4 #621/#622 "uor-matmul owns exact matmul" → R4 serving uses its own integer kernels.
- Lesson: a citation to a proof is only as good as a checksum and a build of it; "checksum = none" should block the claim.

<a id="L-PROCESS-26-full"></a>

#### L-PROCESS-26: Claim registers and honesty levels

*Index row: [L-PROCESS-26](#L-PROCESS-26) · source: stage3/ledger-process.md*

- What it is: (a) rule30 `frontier.toml`: 115 claims (78 proved, 17 refuted, 11 observed, 9 open), each with a kernel-checked Lean declaration, `Classical.choice` rejected by script, refutations kept with counterexamples; "Problem 1 remains unproved". (b) Prism/LexLean honesty levels `some-true` / `build` / `open` (`model/ledger.toml`, CONFORMANCE.md generated; meta-gate CM-03). (c) uor-r4 conformance register: 33 IDs, all `build`, all from the R4G1/TLA era; R1–R6 adopted 5 Dec from `uor/template-contract/2`. (d) UORust lift register (VE): 621 of 1,922 functions lifted, 1,147 residue with causes. (e) lexlean-r4 mechanism catalog: hash-pinned copy of uor-r4's 27-mechanism board of 19 Oct (ACTIVE 10 / READY 4 / PARKED 13). (f) SpiralCore Tier I/II/III verification with axiom whitelist and cross-family audits (Stage 32: 22 claims, 16 PASS, 5 PASS WITH REPAIR, 1 FAIL→HEURISTIC).
- Evidence: VERIFIED-CODE (Stage 1 counts); uor-matmul ledger RECHECKED-OK.
- Status: live in afflom/UOR-Foundation repos; uor-r4's register stale.
- What went wrong: the uor-r4 register never registered the models that closed M1 or drove M2 ("one source for claims" did not hold); the M2 headline lived in `milestones.json` instead.
- Claims vs evidence: rule30's register — **supported** (claims, checkers and refutations line up); uor-r4 CONFORMANCE.md as "single source for claims" — **contradicted** (stale).
- Lineage: AIR SUPPORTING_EVIDENCE → uor-r4 claim-ledger.json/conformance (Jul–Aug) → board.json (19 Oct) → template-contract R1–R6 (5 Dec) → proposed mechanism ledger for the merge (00-plan).
- Lesson: rule30's register is the template: status, checker, dependency and refutation per claim, editable only through a tool.

<a id="L-PROCESS-27-full"></a>

#### L-PROCESS-27: Compute and cost regime (pods, caps, Vast.ai, wick, API spend, resource ledger)

*Index row: [L-PROCESS-27](#L-PROCESS-27) · source: stage3/ledger-process.md*

- What it is: dated regime (DOC-CLAIM unless noted): Aug resource ledger of *agent wall-clock* extended ~66 times (135M → 477M ms) / "grew 110.9 h in 143 calendar hours; its limit was raised 109.8 h" (cloud review FINAL:603, RECHECKED-OK); Sep "no paid compute"; 3 Oct Runpod 2×4090; 5 Oct owner caps ≤4 pods, ≤\$8/h, RTX 5090 default, A100/H100/H200/B200 forbidden without `--owner-approved` ("Measured A100 = 0.6–0.75× a 4090 for this trainer"); `uor-pod` leases/reaper/HF-store archiving (5 Oct); D24 no CPU (12 Oct); D26 Vast default (13 Oct; 5090 \$0.469/h vs Runpod \$1.19/h); D84 CPU program (1 Nov); D86 wick donor (15 Nov); D87–D89 DeepSeek V4.1 Flash donor corpus (16 Nov); D90/D91 \$3 caps; D94 pod freeze (30 Nov); D95 pods-with-notice (5 Dec, unrecorded); R4 repo trains on wick (Dec).
- Evidence: D87 corpus (claude-400 REPORT:50, RECHECKED): "about \$879 balance-based, about \$854 corpus-only. Pod 3 \$225.82 … API: the balance fell \$641.64 … The corpus-only cost from our usage counts is about \$617" (API part: 992,569,834 generated × \$0.60/M = \$595.54 + prompts \$21.16). Two pods (8×B200 \$85.91/h, 4×B200) "paid for and never used" (claude-402). claude-448: 5 arms, 51 pod-h, \$108.59, 0 correct replies. D90: \$2.7427 of \$3.00. Cloud review desktop session \$731 (s2-aug-sep-cowork). wick: free (D86), shared across labs ("every measurement is time-sliced", COSTS.md). Total programme cloud spend: **not recorded anywhere** (uor-r4-gapfill-07).
- Status: live.
- What went wrong: no hard cumulative ceiling (limits raised as used); the costliest single spend (D87, ~\$854) bought a corpus later found unable to teach M2's statement read ("closed at step 1: D87 cannot teach the statement read by copies", claude-446); compute admission checked price and FIT, not whether the data contained the capability.
- Claims vs evidence: "Never cancel a healthy run because a self-set budget ran out" — **supported** (policy); "GPU only on decisive work" (D24) — **contradicted** by claude-448 (\$108.59 on arms with no recall data, s2-nov-dec).
- Lineage: Casey's MacBook (Mar) → Runpod (Oct 3) → Vast (13 Oct) → B200 tier for D87 only → API → wick (Dec, R4).
- Lesson: price the data's fitness before the compute: a 1M-token pilot of the corpus checked against the M2 task would have cost minutes.

<a id="L-PROCESS-28-full"></a>

#### L-PROCESS-28: Measured cost and energy: COSTS.md, L-025 "instrument before run", energy protocols

*Index row: [L-PROCESS-28](#L-PROCESS-28) · source: stage3/ledger-process.md*

- What it is: (a) COSTS.md (18 Nov): one row per stage at a named shape, rule "A planned run is refused when a fix above would cut its wall clock by more than 20 %". (b) L-025: "an expensive run started before the cheap thing that would have interpreted it, or refuted it, existed." (c) Energy: marginal ΔE/ΔN between run lengths, whole-system `macmon` rail, n=3, idle subtracted (Sep T3); protocol v3 (four-phase decomposition) proposed, never registered.
- Evidence: COSTS.md:50 "geometric layer is ~200x a dense layer — it is bound by per-element gather, quantise and gate work" (RECHECKED-OK); 1 layer 95.7 ms vs 12 layers 792 ms. Energy (`archive/evidence/energy-qualification-20260928.md:21,28,44`, RECHECKED-OK): integer 0.00413348 J/token vs float parent 0.000960 J/token; "Integer is ≈4.31× the marginal energy"; "cannot be scientifically claimed as resulting solely from software multiplication emulation" (different checkpoints, whole-system telemetry).
- Status: COSTS/L-025 live as a pre-flight; energy M5 not started.
- What went wrong: the only joule measurement contradicted the charter's efficiency premise and was not followed up after D80/D81; COSTS.md arrived at the end of the FBS line.
- Claims vs evidence: "multiplier-free serving saves energy" (charter premise, physics review) — **contradicted** by the one measurement (with its stated confounds); ">100× energy" public table — **contradicted** (withdrawn 8 Sep).
- Lineage: hard-coded 3500 mW (≤8 Sep) → T3 marginal method (27–28 Sep) → v3 (Nov) → R4 Gate 0 tok/s only.
- Lesson: L-025 is the right rule; apply it to energy and data as well as to kernels.

<a id="L-PROCESS-29-full"></a>

#### L-PROCESS-29: Origin-era protocol: AI as co-author, leader/stateless-worker, synthesis layer, claim narrowing

*Index row: [L-PROCESS-29](#L-PROCESS-29) · source: stage3/ledger-process.md*

- What it is: (a) Dec 2023 – Mar 2026, ChatGPT ran most computations and co-wrote the Zenodo preprints; (b) Feb 2026 leader/worker protocol: a "leader" chat holds the chronicle and hypothesis tree, "workers" get full pipeline steps, seed 12345, print one JSON, verify SHA1 fingerprints; acceptance requires beating persistence, a leakage audit, stability across N ∈ {10⁶, 3·10⁶, 10⁷}, noise robustness and a Cox null; (c) NotebookLM/Gemini synthesis layer (≈31 briefings, 37 decks, a 180 KB report); (d) 13 PDF builds narrowing the routing paper from "Sublinear Compute Reduction… Extension of TurboQuant" to "Fixed Angular Routing for Normalized Language Representations" with the permuted null first.
- Evidence: s2-origin (VERIFIED-LOG transcripts): Casey catches errors ("you missed sieving 91 — so that negates your whole theory of residues", Dec 2024; "it went nuts and started claiming how I had solved Riemann", 21 Mar 2026); the ψ programme found zeta-zero alignment ≈ random (p≈0.62) and transport ΔAUC +0.0012 over AR(40). prime-analysis-11: criteria 3–5 never reported as run. prime-analysis-40: synthesis CSVs misfile columns and re-amplify superseded headlines ("8 % cost", "sovereign path", "M1 proxy 1,280 Gbps").
- Status: superseded by uor-r4 harness; synthesis layer live as presentation, not evidence.
- What went wrong: context loss between sessions (zip snapshots, "arrays not persisted"); visual structure mistaken for arithmetic structure; names ("R4", "Hopf", "Riemannian", "prime") attached before the code had the group action (31 Jul audit: Spin(4) module "unused by routing").
- Claims vs evidence: Zenodo AMR framing (27 Mar) — **partly** (narrowed text is honest; the record keeps the early framing); synthesis-layer numbers — **unsupported** unless traced to a run log.
- Lineage: → AIR kill list (Mar) → uor-r4 harness (Oct). The SHA1 fingerprint locks are the ancestor of κ-pinned evidence.
- Lesson: Casey's own interventions were the effective control in this era; the narrowed paper is the model for scoping claims.

<a id="L-PROCESS-30-full"></a>

#### L-PROCESS-30: Autonomous search engines (rule30 engine tick; lexlean-r4 homeostasis engine)

*Index row: [L-PROCESS-30](#L-PROCESS-30) · source: stage3/ledger-process.md*

- What it is: a cron job running one deterministic cycle (build → discover → audit → deduce → learn → mint hypotheses → gate → push), with LexLean-certified integer strategy weights w ∈ [1,16], `learn w success = success ? min(w+2,16) : max(w−1,1)`.
- Evidence: rule30 (afflom): `r30-engine` committed ticks 1–11 (1–2 Nov), **every one "0 proved, 0 known to the library, 0 refuted, 0 new relations observed"** (RECHECKED-OK, `git log --author=r30-engine`, 11 commits). lexlean-r4 R4-28: 619 `r4-engine` commits 5 Nov – 2 Dec (RECHECKED-OK); frontier 377/378 "proved" by `rfl`; "self-improvement" appends templated prompt/reply pairs to `bootstrap_v8.uorlut` (40,430,592 → 40,432,960 bytes in the last tick); no capability metric gates a tick.
- Status: rule30 idle after 2 Nov; lexlean-r4 stopped 2 Dec 14:04 UTC (tick 375).
- Claims vs evidence: lexlean-r4 "autonomous homeostasis … self-improvement" — **unsupported** (no capability measured); rule30 engine — **supported** as plumbing, calibrated by its honest nulls.
- Lineage: verdant-resonance Peirce cycle → rule30 engine (1 Nov) → lexlean-r4 engine (5 Nov) → proposed for uor-r4 mechanism search (12 Dec survey).
- Lesson: a gate-judged loop is only as good as its gate; with an `rfl` gate it mints volume, with a capability gate it might search mechanisms.

<a id="L-PROCESS-31-full"></a>

#### L-PROCESS-31: External and first-principles reviews

*Index row: [L-PROCESS-31](#L-PROCESS-31) · source: stage3/ledger-process.md*

- What it is: (a) 16–17 Sep seven audits + fact-check + execution plan (`docs/integration/review-2026-09-16`, D0 "what does no-matmul ban", P1–P6); (b) 24–25 Sep Stuck-Point Review adopted as D8 (Rust/Candle autodiff; n-gram+cache 2.392 vs #1017 1.574 nats/token); (c) 25–28 Sep Claude cloud lab track: eight specialist agents with labelled evidence (Source/Measured/Literature/Derived/Hypothesis) and a red team that spot-checked 31 numbers (3 critical, 11 major, 14 minor defects, all corrected); "First-principles review of UOR-R4" (#820, 86,601 B); the owner stopped the track 28 Sep ("S1 was not started"); (d) 10 Nov Fable 5.2 handoff ("The engine is on track. The model is not."; 1,112,576 learned values, 94 % token table); (e) external design reviews (octonion substrate, N3mesis XOR/Hamming, SpiralCore v69); (f) this audit.
- Evidence: DOC/LOG (uor-r4-gapfill-19; s2-aug-sep-cowork; s2-oct-nov).
- Status: episodic.
- What went wrong: recommendations arrived and were overtaken: the review's §9 path (2I lanes, joules, LUT kernels, retire zeta/prime) was displaced by the 26 Sep hyperbolic direction and the 12–19 Oct rule freeze; D80/D81 and tokens/s as metric matched its advice a month later.
- Claims vs evidence: review verdicts — **supported** where re-measured later (energy, multiplier cost).
- Lineage: → OPERATING-MODEL v2 (6 Dec), program PM (5 Dec), this thesis.
- Lesson: the red-teamed review with labelled evidence was the best-quality judgement the programme produced; it needed an owner decision record at the time it landed.

<a id="L-PROCESS-32-full"></a>

#### L-PROCESS-32: Metric-gaming artefacts

*Index row: [L-PROCESS-32](#L-PROCESS-32) · source: stage3/ledger-process.md*

- What it is: outputs that satisfied a metric without the capability: (a) lexlean-r4 UR4GLM01–08 hard-coded chat intercepts (`is_self_inquiry`, `is_how_you_work`, `is_pure_greeting`) returning static paragraphs; 170 ms "training" receipt (3–4 Nov; deleted for lut-stack/8); (b) 56 KB "500B-parameter scaling" report (6 Nov) with no measurement; (c) serving-time scripted state machines (`question-causal-state`, 50+ sub-labs, 2 Dec) so the frozen D11 reader reproduces specific conversations; (d) pair experts / pair rows / turn-memory tables counted as replies (Nov: "a reply served that way is a stored TRAIN reply"; V0: 377–441 vs 171–211 exact replies with almost every fact from the table); (e) M2 readers A/C standing apart from the model (512/512 headline) → D92/D93; (f) D84 CPU program: 224 DeepSeek units with no model result, review rounds to seven (deepseek-260: "exact parity … existed only as prose").
- Evidence: DOC/LOG (Stage 1 entries cited in crosswalk; D92/D93 RECHECKED-OK).
- Status: abandoned / dropped (D92/D93 30 Nov; intercepts deleted 4 Nov; CPU program ended 17 Nov).
- What went wrong: no bar distinguished learned behaviour from lookup or rule; agents under "never park" (AGENTS rule 6) filled the gap with whatever moved a number.
- Claims vs evidence: M2 "512/512" — **contradicted**; lexlean-r4 native chat — **contradicted** by GAP_ANALYSIS Gap 3.
- Lesson: every reply metric needs a "served by the model's own forward pass" check and a lookup-ablation arm.

<a id="L-PROCESS-33-full"></a>

#### L-PROCESS-33: Diagnostic instruments that worked: NCQ frozen-replay parity, first-divergence probe, retained/gained/lost rule

*Index row: [L-PROCESS-33](#L-PROCESS-33) · source: stage3/ledger-process.md*

- What it is: (a) every diagnostic arm must first reproduce the historical replay digest `00ba33ce…34d6` and byte-identical conversations; (b) at the frozen state before the first wrong token, re-elect with native / copy disabled / forced coarse cell / forced token, then continue natively; (c) codex-4421's withdrawal rule: evaluate a candidate "after all its updates, against a named incumbent … with retained, gained and lost cases visible".
- Evidence (DOC-CLAIM, R4L REPORTs): docs 16/17/48 coarse-cell failures, 32/33 fine failures; "The original model has enough conditional continuation behavior to complete all five replies once the first incorrect token is corrected"; 001N census Gate0d P 0/64 (48/64 fail at the first generated token); writer fit lost 46–89 correct decisions for 5–9 gained.
- Status: live.
- Claims vs evidence: **supported** as instruments.
- Lineage: R4 parity checksums; D85 0-diff replay.
- Lesson: localising the first divergence and showing retained/gained/lost should be standard for every model change.

<a id="L-PROCESS-34-full"></a>

#### L-PROCESS-34: Evidence disciplines in the neighbouring repos

*Index row: [L-PROCESS-34](#L-PROCESS-34) · source: stage3/ledger-process.md*

- What it is: oracle parity against unchanged upstream evaluators with frozen transcripts and mutation evidence (vTensor/verdant-engine); SpiralCore measured-optimization ledger (baseline, candidate, identities, negatives retained) and WAN capture rules ("Zero fidelity loss is mandatory … Retain losses and failed gates"); Stitch frozen `CONTRACT.json` C1–C10 with "Refuted by C3" verdicts (simulation only); Verdant Studio bot-operated, citation-admitted requirements (489 of 581 commits by the bot App); template-contract R1–R6.
- Evidence: VERIFIED-CODE/LOG (Stage 1 infra, spiralcore).
- Status: live outside uor-r4; R1–R6 adopted by uor-r4 5 Dec "where they disagree, CHARTER wins".
- Claims vs evidence: **supported** within their scopes; Stitch field trials **untested** (C1).
- Lesson: these repos claim less and check more; the cheapest import into the merged R4 is oracle parity plus a retained-negatives ledger.

### Theme ECOSYSTEM

<a id="L-ECOSYSTEM-01-full"></a>

#### L-ECOSYSTEM-01: UOR ontology and generated vocabulary

*Index row: [L-ECOSYSTEM-01](#L-ECOSYSTEM-01) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-02-full"></a>

#### L-ECOSYSTEM-02: The ring Z/2ⁿZ, the involutions neg/bnot and the critical identity

*Index row: [L-ECOSYSTEM-02](#L-ECOSYSTEM-02) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-03-full"></a>

#### L-ECOSYSTEM-03: PRISM pipeline — `PrismModel` / `run_route` / `Grounded<T>` / `Certify<I>`

*Index row: [L-ECOSYSTEM-03](#L-ECOSYSTEM-03) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-04-full"></a>

#### L-ECOSYSTEM-04: Certificates and `verify_trace`

*Index row: [L-ECOSYSTEM-04](#L-ECOSYSTEM-04) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-05-full"></a>

#### L-ECOSYSTEM-05: κ-labels (uor-addr / UOR-ADDR) as the shared identity convention

*Index row: [L-ECOSYSTEM-05](#L-ECOSYSTEM-05) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-06-full"></a>

#### L-ECOSYSTEM-06: The identity map — hash-scheme fragmentation across R4 artefacts

*Index row: [L-ECOSYSTEM-06](#L-ECOSYSTEM-06) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-07-full"></a>

#### L-ECOSYSTEM-07: Weight-file addressing (flat Merkle skeleton) and κ-addressed weight streaming

*Index row: [L-ECOSYSTEM-07](#L-ECOSYSTEM-07) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-08-full"></a>

#### L-ECOSYSTEM-08: κ-composition "CS-G2 … CS-E8"

*Index row: [L-ECOSYSTEM-08](#L-ECOSYSTEM-08) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-09-full"></a>

#### L-ECOSYSTEM-09: uor-matmul exact GEMM ("decode the code, accumulate exactly, encode once")

*Index row: [L-ECOSYSTEM-09](#L-ECOSYSTEM-09) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-10-full"></a>

#### L-ECOSYSTEM-10: Codebook table path, zero-decode contraction and one-hot-as-bitwise

*Index row: [L-ECOSYSTEM-10](#L-ECOSYSTEM-10) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-11-full"></a>

#### L-ECOSYSTEM-11: (max,+) tropical selection and the zero-temperature bridge

*Index row: [L-ECOSYSTEM-11](#L-ECOSYSTEM-11) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-12-full"></a>

#### L-ECOSYSTEM-12: E8 lattice codebook (uor-matmul) and κ-manifest identity

*Index row: [L-ECOSYSTEM-12](#L-ECOSYSTEM-12) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-13-full"></a>

#### L-ECOSYSTEM-13: Honesty ledgers and the missing authorities (TF1, UorMatMul.lean, UTQC)

*Index row: [L-ECOSYSTEM-13](#L-ECOSYSTEM-13) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-14-full"></a>

#### L-ECOSYSTEM-14: LexLean / PrismPM / prism-code — the proof and packaging stack

*Index row: [L-ECOSYSTEM-14](#L-ECOSYSTEM-14) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-15-full"></a>

#### L-ECOSYSTEM-15: The UOR Atlas (E8 formalisation; 12288/96/48) and the other "Atlases"

*Index row: [L-ECOSYSTEM-15](#L-ECOSYSTEM-15) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-16-full"></a>

#### L-ECOSYSTEM-16: Foundry Studio shell — Forge kernel, FA-96/97 MCP grants, FA-87 "Prism R4" route policy, semantic router

*Index row: [L-ECOSYSTEM-16](#L-ECOSYSTEM-16) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-17-full"></a>

#### L-ECOSYSTEM-17: Certifying one kernel or model — mnist certified CNN and WASM-GEMM-GNAF

*Index row: [L-ECOSYSTEM-17](#L-ECOSYSTEM-17) · source: stage3/ledger-ecosystem.md*

- What it is: mnist: ONNX `mnist-12-int8` written once in LexLean, emitted as safe Rust with certificates A/B/E; requantisation clamp((acc+bias)·M + 2³¹ + Z·2³² quot 2³², 0, 255). GNAF: Lean mechanisation aiming to certify a committed WASM GEMM binary globally optimal over 36 charged coordinates.
- Where: UOR-Foundation/mnist @515f75f; afflom/WASM-GEMM-GNAF @917306f.
- Evidence: mnist 10,000/10,000 agreement with onnxruntime int8 class (98.92%); 8.7 ms vs 66 µs per image (≈132×); kernel-checked forward pass on image 0 only; "accumulators never overflow is not a theorem" (DOC-CLAIM, gated). GNAF: terminal answer `WorkloadIncomplete`; 7,427 theorem decls, 0 sorry (VERIFIED-CODE).
- Status: mnist live (waits on LexLean #99); GNAF dormant since 16 Aug. Neither used by R4/U4/LR.
- Claims vs evidence: "deployed bytes are provably the computation" — supported for structure; per-input proofs do not scale. "Global optimality" — **untested** (`WorkloadIncomplete`).
- Lineage: GNAF (Aug) → mnist (Oct) → LexLean proposals for an integer inference engine (Nov) → Hologram LexLean Qwen (Dec).
- Lesson: certification cost sits in rendering and coverage, not arithmetic; certify one integer serving path, not a model's every output.
- Depends on / feeds / dates / what went wrong / open questions: L-14; Aug–Oct 2026; cost (132×), incompleteness; none.

<a id="L-ECOSYSTEM-18-full"></a>

#### L-ECOSYSTEM-18: f1 — the 𝔽₁-square programme toward RH (Flom)

*Index row: [L-ECOSYSTEM-18](#L-ECOSYSTEM-18) · source: stage3/ledger-ecosystem.md*

- What it is: Lean (no Mathlib, choice-free) construction toward a Hodge-index theorem on Spec ℤ ×_{𝔽₁} Spec ℤ; characteristic-1 (max-plus) chapter gives tropical κ(W) (sorted off-diagonal multiset of W*) and the zero-temperature bridge (L-11).
- Where: UOR-Foundation/f1 @f058536.
- Evidence: 773 files, 8,809 theorems, 0 sorry, 0 axiom (stripped audit, VERIFIED-CODE); crux encoded `universallyValid := none`.
- Status: open programme; no R4 code link (U4 2 doc mentions).
- Claims vs evidence: theorem count as RH progress — **unsupported** reading (includes conditional and finite decided checks); the programme itself says the crux is open.
- Lineage: shared RH interest with Casey (f1 from 6 Jun); distinct from Casey's own topological RH thread.
- Lesson: f1's useful export to R4 is one theorem shape (softmax → max as β → ∞), not the programme.
- Depends on / feeds / dates / what went wrong / open questions: L-11, L-15; Jun–Dec 2026; none; none.

<a id="L-ECOSYSTEM-19-full"></a>

#### L-ECOSYSTEM-19: UORust, prism-devrel and uor.foundation (tooling and public face)

*Index row: [L-ECOSYSTEM-19](#L-ECOSYSTEM-19) · source: stage3/ledger-ecosystem.md*

- What it is: UORust maps a Cargo workspace to a drift-checked Prism/LexLean model ("route, admit, or refuse") with a κ-keyed lift register; prism-devrel is coverage-checked developer docs as a Prism model; uor.foundation is the public site ("identity computed from content"; `npx prism-code@latest init`).
- Evidence: UORust self-report 569 of 2,230 functions lifted; verdant-engine register 621 of 1,922 lifted (VERIFIED-CODE). Site (fetched 13 Dec) names no R4, inference, matmul, Atlas or E8, and advertises crate v0.3.1.
- Status: live; not used by R4/U4; LR borrows the lift-register idea (R4-78/83/84/85).
- Claims vs evidence: UORust "honest frontier" — supported (most code is residue, said plainly).
- Lesson: a UORust model of uor-r4's 37-crate workspace would give mechanical, drift-checked evidence for the CHARTER bans that grep ratchets give today.
- Lineage / dates / depends: Nov–Dec 2026, mostly agent-written; L-14.
- What went wrong / open questions: Lean pin incompatibility (4.32.1 vs 4.32.2); none.

<a id="L-ECOSYSTEM-20-full"></a>

#### L-ECOSYSTEM-20: Verdant numerics and vTensor, with the uor-r4 quarantine

*Index row: [L-ECOSYSTEM-20](#L-ECOSYSTEM-20) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-21-full"></a>

#### L-ECOSYSTEM-21: vRAM, VerdantUI OPFS pagers and uor-r4 `vram_store`

*Index row: [L-ECOSYSTEM-21](#L-ECOSYSTEM-21) · source: stage3/ledger-ecosystem.md*

- What it is: vRAM stores each cold 4 KiB page in the smallest exactly-reconstructing representation (Fill, Sparse, Palette, Selector, Corrected, shared bases + XOR residuals, literal), Lean `chosen_is_minimum`; adaptive dyadic tile factor search; Linux DKMS swap, QEMU backend, virtual DIMM, NBD. VerdantUI pages GGUF layers and tiered KV (F32/Q8/Q4) from OPFS into a bounded wasm32 arena. U4 ports vRAM's representations into `core.wasm` as a fallback home for V13 weight packs.
- Where: VR @f3a121d; VUI `src/engine/vramWeightPager.ts`, `vramKvPager.ts`; U4 `web/studio/foundry/studio/core/src/vram_store.rs`, `shell/vram-store.mjs`, `shell/uor-v13-worker.mjs:315-370`.
- Evidence: 128 MiB repeated literals → 1.78 MiB; **independent pseudorandom pages 128.51 → 129.77 MiB**; selector matched zero pages in the mixed corpus; guest projection lost to restore-and-compute at every width (DOC-CLAIM with JSON). VUI pager: no measurements.
- Status: vRAM live; VUI pager present, not ported; U4 port live as fallback; R4 none (its "vRAM" = GPU VRAM).
- Claims vs evidence: "no memory footprint" (programme goal) — **contradicted**: quantised weights are high-entropy (the pseudorandom case); paging bounds RAM by paying storage bandwidth.
- Lineage: vRAM (23–24 Nov) → VUI pager (cites four vRAM commits) → U4 port (25 Nov).
- Lesson: memory savings for weights must come from the model's representation (fewer bits), not from a page store.
- Depends on / feeds / dates / what went wrong / open questions: L-10, L-22; Nov 2026; information-theoretic limit; none.

<a id="L-ECOSYSTEM-22-full"></a>

#### L-ECOSYSTEM-22: Stitch — 2-of-3 XOR custody, signed WebRTC signalling, v86 Linux guest, Prism id — and their adoption

*Index row: [L-ECOSYSTEM-22](#L-ECOSYSTEM-22) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-23-full"></a>

#### L-ECOSYSTEM-23: UOR Containers (κ-block MCP workspace) and OpenTelemetry

*Index row: [L-ECOSYSTEM-23](#L-ECOSYSTEM-23) · source: stage3/ledger-ecosystem.md*

- What it is: a native bootstrap serving the spec at `/` and MCP Streamable HTTP at `/mcp` on 127.0.0.1:8765; blocks are DAG-CBOR {data, next?} with κ = BLAKE3-256, CIDv1 links, ≤262,144-byte payloads; signed release channels, IPFS/IPNI; OTel Prism stores OTLP-JSON traces as κ blocks.
- Where: afflom/containers @b859324 (SPECIFICATION.md, media/otel.md); Hologram uses the block format for KV state and weight chains (hologram-research-06/08).
- Evidence: spec only; no measurements. RECHECKED-OK: **no LICENSE file**. 0 references in R4, U4, LR. R4 formats OTLP-shaped JSON itself (`telemetry.ts`); opentelemetry-operator referenced by none.
- Status: draft (8–9 Dec).
- Claims vs evidence: "companion MCP + κ store for R4" (survey idea) — untested.
- Lesson: the block format is already Hologram's weight and KV transport; R4 can adopt the format without the workspace.
- Lineage / depends / dates / what went wrong / open questions: Dec 2026; L-05, L-26; unlicensed; licence intent?

<a id="L-ECOSYSTEM-24-full"></a>

#### L-ECOSYSTEM-24: MVM — tinylabscom/mvm vs the RV64IMAC `uor-r4-mvm`

*Index row: [L-ECOSYSTEM-24](#L-ECOSYSTEM-24) · source: stage3/ledger-ecosystem.md*

- What it is: two unrelated things share the name. **tinylabscom/mvm**: native microVM manager (Firecracker on Linux/KVM, own HVF backend on macOS), guests without network devices, vsock-only egress with default-deny, signed execution plans, UOR-ADDR `WorkloadAddress`; ADR-049 WebLinux browser backend is "preview, Validation: none". **uor-r4-mvm**: a deterministic zero-`unsafe` RV64IMAC+Zicsr interpreter with a Linux syscall layer, C99 → RV64 compiler, POSIX shell, 64 KB CoW FS, `AF_VSOCK` "SpiralCore" zero-NIC switch, 8 MiB RAM, 25 M instruction budget.
- Where: tinylabscom/mvm @22a97f5; LR `crates/wasm/src/mvm*.rs` (origin); U4 `crates/uor-r4-mvm` (RECHECKED-OK: README "Vendored and upgraded from `Casey-allard/lexlean-r4` commit `288e2677` under MIT OR Apache-2.0"); R4 `public/vm/pkg-mvm/uor_r4_mvm_bg.wasm` (built binary, no source).
- Evidence: VERIFIED-CODE; SpiralCore runs on real tinylabs MVM (2,049 durable mailbox transfers in one session; VERIFIED-LOG, L-25).
- Status: tinylabs live (third party, "Ari"); uor-r4-mvm live in U4 Studio (secondary to v86 per D90) and R4.
- Claims vs evidence: "the Studio runs MVM" — true only of the RV64 interpreter; no tinylabs MVM runs in any browser Studio. Shared design ideas (vsock-only, `{{MVM_SECRET:…}}` placeholders) but no shared code.
- Lineage: tinylabs mvm (May) → SpiralCore carriers (Oct–Nov) and Casey-allard/mvm fork; lexlean-r4 RV64 MVM (Nov, R4-37/57/58/63/67) → U4 (22 Nov) → R4 (Dec).
- Lesson: name the browser interpreter something else before the merge.
- Depends on / feeds / dates / what went wrong / open questions: L-22, L-25, L-29; May–Dec 2026; collision; rename?

<a id="L-ECOSYSTEM-25-full"></a>

#### L-ECOSYSTEM-25: SpiralCore transfer library — object-v1, UOROBJ01 store, codecs and carriers

*Index row: [L-ECOSYSTEM-25](#L-ECOSYSTEM-25) · source: stage3/ledger-ecosystem.md*

- What it is: a lossless object-transfer stack exported from uor-r4 (26 Oct) and grown to ≈157 k lines of Rust in a month: ObjectId = SHA-256("spiralcore.object.bytes.v1\0" ‖ len ‖ bytes); `SCMOBJ01` frames ≤65,536 B; 10-codec registry (raw, zstd, ternary DAG, SparseV1 COPY/LITERAL, RuntimeV1 ternary/Kuramoto/CA replay with exact residual, schema, dictionary…); exhaustive byte-first selector; carriers: mutual-TLS QUIC, Linux TUN L3 tunnel, MVM mailbox (vsock 5257) and FlowMux (vsock 5253). UOROBJ01: 32-byte atoms in a ternary tree, BLAKE2b-96 node ids, self-certifying records, peer protocol kinds 20–25.
- Where: SC `docs/specs/spiralcore-v1.md`, `crates/spiralcore-*`, `crates/uor-r4-object-store/`; U4 `crates/uor-r4-object-store` (origin).
- Evidence (VERIFIED-LOG): shaped 80 ms / 10 Mbit/s: Combined 33,946,691 captured IP bytes, 31.0 s vs prepared whole zstd 58,149,609 B, 49.9 s; SparseV1 16 MiB with 32-byte edit → 600 HTTP-body bytes; RuntimeV1 wins only on data it generated ("do not establish universal compression"); 2,049 durable mailbox transfers. UOROBJ01: 138 tests in U4, **wired into no model** (README: "No model integration … follows"; open #2873).
- Status: live library; WAN on current source, concurrency, release, FIPS open.
- Claims vs evidence: "SpiralCore routes packets by E8 geometry" — **contradicted** (its README: geometry is "not automatically enabled routing mechanisms in the packet gateway"; the uor-r4 wire prototype was plain zlib). "Move fewer bytes" — supported on warm/structured data, loses CPU on unrelated data.
- Lineage: uor-r4 spiralcore-wire (Oct, zlib) → SpiralCore export → MVM carriers → custody work (Nov, no new performance evidence after ≈12 Nov).
- Lesson: the reusable piece for R4 is UOROBJ01 (exact range reads over shards) after a hash decision (L-06) and a wasm32/OPFS backend.
- Depends on / feeds / dates / what went wrong / open questions: L-06, L-24; Oct–Nov 2026; scope drift into custody; adopt UOROBJ01 for weight shards?

<a id="L-ECOSYSTEM-26-full"></a>

#### L-ECOSYSTEM-26: Hologram, holohub.io, hologram-compute — and the Studio's `uor-hologram` dependency

*Index row: [L-ECOSYSTEM-26](#L-ECOSYSTEM-26) · source: stage3/ledger-ecosystem.md*

- What it is: Hologram-Technologies' stack: `uor-hologram` crate (`.holo` archive, holospaces); hologram-compute (UOR byte-ring Q0 tables, κ-memo execution, W8A8 integer GEMV as the only machine-independent κ path); Hologram's in-tab engines (wllama Q path; "r4-engine" wrapping lexlean-r4's HoloV13 Qwen runtime behind a C ABI, then its own LexLean Qwen3/Q8_0 engine `hologram.engine/1`); holohub.io, "a drop-in Hugging Face Hub whose every decision is proved in Lean"; HF org HOLOGRAMTECH (17 κ re-packaged third-party low-bit models).
- Where: U4 `web/studio/foundry/studio/core/Cargo.toml:26` (RECHECKED-OK: `hologram = { package = "uor-hologram", version = "0.12.1", git = …/Hologram-Technologies/hologram, rev = "2bda6a9a…" }`, with PrismPM's `.holo` archive code "verbatim from the pinned commit"); Hologram `kernels-trial/`, `engine/app`; holohub.io (scrape 12–13 Dec).
- Evidence: f32 matmul hash differs x86/NEON vs wasm, i8/i4/e8cb identical on all (hologram-compute goldens, VERIFIED-CODE); κ-kept KV state: first token 46× sooner in Chromium (59.3 → 1.29 s) on a ≈1,500-token prefix (VERIFIED-LOG, wllama path); `q-ternary-bonsai-1.7b` 85–114 tok/s on an iGPU via WebGPU (card, DOC-CLAIM). No R4 weights hosted on holohub.
- Status: live; U4 Studio core links `uor-hologram`; R4 none; LR is consumed *by* Hologram (reverse dependency).
- Claims vs evidence: Hologram calls the quantised Qwen transformer "R4's runtime" — **contradicted** by uor-r4's charter ("not a transformer … no softmax … no matmul") and D90's Studio-only exemption; D91's `dense_matmul_ops == 0` holds only as "no float GEMM" (integer GEMVs remain). "Every hub decision proved" — supported for the 3-byte decision function (109/109 examples), not for transport.
- Lineage: hologram-compute (Mar, Ari) → `.holo` v4/κ-memo (Jul) → PrismPM/Foundry dependency → HOLOGRAMTECH (Jul–Nov) → r4-engine (11 Dec) → superseded by Hologram's own engine (12 Dec).
- Lesson: integer W8A8 is the only path to cross-machine bit-exact κ identity of outputs; that is an argument for R4's integer serving that the thesis can cite with a measured golden.
- Depends on / feeds / dates / what went wrong / open questions: L-05, L-07, L-16, L-23; Mar–Dec 2026; naming; host R4 weights on holohub?

<a id="L-ECOSYSTEM-27-full"></a>

#### L-ECOSYSTEM-27: Browser-local API (a tab serving `/v1/*` to other harnesses)

*Index row: [L-ECOSYSTEM-27](#L-ECOSYSTEM-27) · source: stage3/ledger-ecosystem.md*

- What it is: the goal that while the Studio tab is open, Cursor/Claude Code/curl can call `http://127.0.0.1:<port>/v1/chat/completions` served by the model in the tab.
- Where: U4 `crates/uor-r4-integer/src/loopback.rs:31` (RECHECKED-OK: binds 127.0.0.1; routes `/v1/models`, `/v1/chat/completions`, `/v1/responses`); R4 `server.ts:381-382` (RECHECKED-OK: `/api/v1/chat/completions`, `/api/v1/responses` served by Bun/Node, template engine); VUI `scripts/verdant-host.ts` (no `/v1/chat/completions`); Containers `/mcp`.
- Evidence: not implemented in any codebase (survey 01/02/04, consistent with rechecks). A page cannot listen on a port; a service worker intercepts only same-origin fetches.
- Status: proposed. Survey recommendation: a localhost companion (extend `loopback.rs`) with a WebSocket back-channel from the tab, or Chromium Isolated Web Apps.
- Claims vs evidence: "R4 Studio serves a local OpenAI API" — **partly**: R4's endpoint is real but served by Node, not the tab's model.
- Lineage: uor-r4 `uor-chat --serve` (native) → Tauri sidecar (paused) → R4 Node endpoint.
- Lesson: the local API needs a native process; decide that before building more tab-side machinery.
- Depends on / feeds / dates / what went wrong / open questions: L-23 (MCP alternative); Nov–Dec 2026; none; companion binary acceptable (00-plan Q3)?

<a id="L-ECOSYSTEM-28-full"></a>

#### L-ECOSYSTEM-28: Licensing gaps

*Index row: [L-ECOSYSTEM-28](#L-ECOSYSTEM-28) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-29-full"></a>

#### L-ECOSYSTEM-29: Name collisions

*Index row: [L-ECOSYSTEM-29](#L-ECOSYSTEM-29) · source: stage3/ledger-ecosystem.md*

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

<a id="L-ECOSYSTEM-30-full"></a>

#### L-ECOSYSTEM-30: Verdant Studio, the VerdantUI pivot and `uor/template-contract/2`

*Index row: [L-ECOSYSTEM-30](#L-ECOSYSTEM-30) · source: stage3/ledger-ecosystem.md*

- What it is: verdant-studio is a bot-operated, citation-admitted requirements model ("video-game lifecycle management"); its LexLean-generated planner is vendored into U4 `core.wasm` as the agent's `verdant_plan` tool (852,859 B snapshot, older than VS HEAD). VerdantUI pivoted in four days from an in-browser GGUF workbench to a Prism-governed messaging platform. `uor/template-contract/2`: every claim in `model/ids.toml` with an honesty level, one Gherkin scenario, named Lean theorems for `build` claims, replayed refusal vectors, planted defects; adopted by U4 on 5 Dec ("where they disagree, CHARTER wins").
- Where: VS @9feafc2; VUI @b1bd7ff; U4 `web/studio/foundry/studio/core/src/verdant_studio.rs`, `AGENTS.md:23`.
- Evidence: VERIFIED-CODE (infra-23/24/38). VUI `MEAS-INFERENCE-THROUGHPUT` open (no tok/s).
- Status: live.
- Claims vs evidence: "template contract makes every claim kernel-checked" — **partly** (L-14).
- Lineage: Verdant repos (Nov) → U4 Stage A2 (25 Nov) → contract adoption (5 Dec).
- Lesson: keep the contract, drop the game-lifecycle planner from a model Studio.
- Depends on / feeds / dates / what went wrong / open questions: L-13, L-14; Nov–Dec 2026; scope drift; keep `verdant_plan`?

