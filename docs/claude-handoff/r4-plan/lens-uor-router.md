# Lens: the UOR ecosystem and R4 as a prime router, and how routing carries the capacity problem

Reviewer lens 5 of 6, written 13 Dec 2026. Labels: **VERIFIED** means I saw it in code, a log or a file (path:line). **INFERRED** means my own reasoning or arithmetic. Clone heads: Casey-allard/r4 @ 7e5b8b7, UOR-Foundation/uor-r4 @ 55cbc3b2. Thesis citations use the pipeline's ids ([L-ROUTING-nn] = `/mnt/project-files/r4-program/stage3/ledger-routing.md`).

## 1. Summary

1. "Prime router" has an exact meaning that works. Primes are atoms, products are composites, and gcd, divisibility and lcm give shared content, containment and union. With the address supplied it has never failed: object store 80/80 against 0/80 with no memory, slot address 40/40, R4's Rung 1 at 100% with the store on and 0% off, and κ-prefix restore 46× faster to first token. Every address the model had to *form* has failed [L-ROUTING-26].
2. R4's live store is an exact in-context bigram cache: key = SplitMix64(token id, speaker), lookup by linear scan, and a recall adds +2048 to that token's logit. It is never on during training, validation BPB or the Rung 3 QA probes. So the trained model has never used memory (VERIFIED, §2).
3. The capacity tension, stated once with numbers: DeepSeek V4 Flash has 284B total and 13B active parameters. At the measured ceiling of about 2 bits of knowledge per parameter, a <1 GB package cannot hold that knowledge inside weights. Single-thread 10k tok/s holds today only at about 1.5M parameters (10.4–10.7k tok/s measured). The route through it: a small, fast integer reasoning core, plus knowledge in exact, content-addressed stores, fetched by address.
4. That route is the prime router used as architecture, not as a metaphor. It has three tiers. **A**, a deterministic n-gram memory with prime-modulus tables (the Engram design, which DeepSeek itself uses for knowledge). **B**, a learned product-key memory trained with a softmax-family signal and served as integer top-k. **C**, an exact κ/prime-addressed fact and object store whose address the model emits as constrained "semantic-ID" tokens, trained with cross-entropy.
5. Tier C's address is the part that answers "find where everything was wrong". It turns "learn a hard address" (no gradient, diagnosis §3.1) into "generate a short code" (dense gradient). Its hierarchical codes can be residual icosian (600-cell) levels: S3 inside S3, Casey's nested-S3 picture. That reuses the one geometric code that matched dense quality (QM2, 1.5148 vs 1.5136 BPB).
6. Beyond language, R4 is the router of *addresses* in UOR: κ-verified weight shards over HF and OPFS, κ-addressed state snapshots (fixed size for a recurrent model), receipts κ(model, prompt, output) that bit-exact integer serving makes checkable, request routing to engines, gcd/divisibility queries, and capability grants as divisibility.
7. First milestones: a failable Rung 1; a synthetic test of address formation (MQAR); a Tier-A memory on the 6m model at equal active compute (the direct test of "4× params gave no BPB"); then generative addressing into a fact store, measured on held-out wording and on facts inserted after training. A shard and self-knowledge package closes the loop with the studio.

## 2. What the evidence says from this lens

### 2.1 Status of each element in my lens (for reconciliation with AI Studio's gap list)

| Element | Status | Evidence |
|---|---|---|
| Prime products as exact multiset algebra (gcd/lcm/divides) | BUILT+MEASURED (uor-r4); ABSENT in R4 | `uor-r4/crates/uor-r4-core/src/prime_read.rs:1-10` (sorted sparse counts, gcd = elementwise min, tests pin equivalence); `uor-r4-object-store/src/address_read.rs` header (`PrimeAddress`, sorted-merge gcd sieve, versioned reads) VERIFIED. R4 native crates have no prime code (grep, VERIFIED). |
| Object store with true address | BUILT+MEASURED | 80/80 vs 0/80 no-memory; sieve formed 60/80 queries but recovered 20 [L-ROUTING-26, DOC-CLAIM]; `address_oracle.rs` header keeps "store correctness / oracle assistance / address formation / generation" as separate quantities (VERIFIED). |
| Pair rows addressed by p_a·p_b | BUILT+MEASURED, superseded | +101/+107 exact replies of 2,218; facts 0–1 of 34 (memorisation) [L-ROUTING-25]. |
| R4 Clifford store / Rung 1 | BUILT+MEASURED, but tests the hash table | Key `splitmix64((tid<<8) ^ speaker ^ const)` `uor-r4-core/src/model.rs:922-924`; write prev→cur and recall `model.rs:1184-1206`; +2048 logit override `model.rs:1736-1747`; Rung 1 is 4 trials per length × 4 lengths (n = 16) `model.rs:1828-1925`; wick log "L=4096: OFF=0% -> ON=100%" (`sources/wick-latest-events.txt:53`). All VERIFIED. |
| Store used in training / validation / Rung 3 | ABSENT | Every `forward_step_exact` / `forward_step_with_rep_penalty` call in `uor-r4-cuda-train/src/gate1.rs` (l.1014, 2554, 2624–2748) and `uor-r4-cpu-serve/src/main.rs` (l.84–250) passes `use_clifford_store = false` (VERIFIED). |
| Store scaling | BUILT, O(N) | `ExactCliffordObjectStore::recall_exact` / `query_best` loop over every slot (`uor-r4-core/src/lib.rs:445-520`), ring buffer of 8,192 (`model.rs:889`) (VERIFIED). |
| A second store path in cpu-serve | BUILT, questionable | `uor-r4-cpu-serve/src/lib.rs:667-683` adds `recalled_tag & 255` (a token id's low byte) into `carrier[0]`. INFERRED: this is noise injection into one dimension, not a meaningful read. |
| `uor://r4/...` and `kappa:` labels | BUILT, mislabelled | 64-bit FNV/Murmur-style text hashes, `src/engine/reads.ts:380-399`, `telemetry.ts:504` (VERIFIED); `sovereignModel.ts:138` claims "collision-free canonical UOR addresses" (VERIFIED text; claim contradicted [L-ROUTING-28]). |
| κ-labels (uor-addr BLAKE3, Merkle skeleton, Bao ranges) | BUILT+MEASURED elsewhere; ABSENT in R4 | [L-ROUTING-30; uor-ecosystem §2.2]; R4 imports no uor-addr (VERIFIED by grep of the manifests per uor-ecosystem §4). |
| κ-prefix KV restore | BUILT+MEASURED (Hologram) | 59.3 s → 1.29 s Chromium, 720.6 s → 24.6 s Firefox on a ~1,500-token prefix [L-ROUTING-31]; not in R4. |
| UOROBJ01 object store | BUILT (138 tests), wired into no model | [L-ROUTING-31]; issue #2873. |
| Learned address formation into an exact store | DESCRIBED-ONLY / failed | Every learned hard address failed [L-ROUTING-26; diagnosis §3.1: zero Q/K gradient on 22,528 coordinates]; the margin-loss and teacher route (G7) was never run. |
| Fixed geometry (Hopf sectors, zeta windows, prime-zeta cells) as a router of meaning | BUILT+MEASURED, null | Ties a permuted, random or hash control every time [prime-router.md §4]. |
| Learned expert gate (R4 v8) | BUILT+MEASURED | `route_h4_learned`; experts 119 → 94/120 collapse at step ~5,700, then recovered (BRIEF baseline; wick log). |
| Local API, request routing to engines | BUILT (Node `/api/v1`, uor-r4 `loopback.rs`, Foundry Prism R4 policy) | [L-ROUTING-33; uor-ecosystem §5 lanes B–D]. |
| Self-knowledge shard | ABSENT | No such artefact found in R4 or the HF checkpoint (INFERRED from the studio review: tokenizer.json not even shipped). |

### 2.2 What the record says, condensed

- **VERIFIED [L-ROUTING-13, -26; diagnosis §4.1].** Exactness works whenever something hands over the key. The bottleneck named by the programme itself is "address formation, not address lookup".
- **VERIFIED (code above).** R4's Rung 1 is an exact per-speaker token-transition cache, a "continuous cache" in the sense of Grave et al. (https://arxiv.org/abs/1612.04426), with a fixed override weight. It passes for any backbone, including 20-step smoke models [L-ROUTING-28]. It says nothing about whether R4 can learn to use memory, and R4 has never been asked to: memory is off in every quality measurement.
- **VERIFIED [diagnosis §3.1].** No read whose address was learned through a hard selector, without a softmax-family gradient, ever passed. The fix was written down (margin loss with negatives, or a softmax teacher distilled into an integer read) and never run.
- **VERIFIED (BRIEF, wick).** 1.5m → 6m parameters gave 2.160 → 2.164 BPB at a third of the corpus, with router instability. INFERRED: this is the strongest argument in the record for adding capacity through memory, which is cheap per token, rather than through dense or expert parameters, which cost compute per token. It is also a data-and-training question that other lenses own.
- **External, VERIFIED from the papers.** Memory-as-sparsity is now mainstream and is exactly the prime-router shape.
  - DeepSeek's **Engram** (https://arxiv.org/abs/2601.07372) adds O(1) N-gram lookup as "a new axis of sparsity". Its key is the suffix of normalised token ids. Each order has K hash heads into tables of **prime size**, gated by σ(RMSNorm(h)·RMSNorm(k)/√d). It optimises with ~20–25% of the sparse parameter budget in memory, reports +3.4 MMLU, +5.0 BBH and NIAH 84.2 → 97.0 at equal parameters and FLOPs, and offloads a 100B-parameter table to host memory at <3% overhead *because addressing is deterministic and can be prefetched* (https://arxiv.org/html/2601.07372v1).
  - **Memory Layers at Scale** (https://arxiv.org/abs/2412.09764): product-key memory up to 128B memory parameters beats dense models with >2× the compute, and beats MoE at matched compute and parameters, most strongly on factual tasks.
  - **PEER** (https://arxiv.org/abs/2407.04153): product-key routing over a million tiny experts.
  - **Product-key memory** (Lample et al., https://arxiv.org/abs/1907.05242).
  - **RETRO** (https://arxiv.org/abs/2112.04426): retrieval from 2T tokens lets a 7.5B model match much larger ones.
  - **kNN-LM** (https://arxiv.org/abs/1911.00172).
  - Generative retrieval, where the model *emits* the document or item address: **DSI** (https://arxiv.org/abs/2202.06991) and **TIGER** semantic IDs from RQ-VAE residual codes (https://arxiv.org/abs/2305.05065).
- **External, VERIFIED abstract.** Physics of LMs 3.3 (https://arxiv.org/abs/2404.05405): models "can and only can store 2 bits of knowledge per parameter, even when quantized to int8". My recollection of the body (INFERRED, check it) is about 0.7 bit/param at int4. Ternary is unmeasured.

## 3. Hard constraints and bounds from this lens (arithmetic shown)

**C1. Knowledge per byte (INFERRED arithmetic from the VERIFIED 2 bits/param).**
- DeepSeek V4 Flash: 284B total, 13B active (https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/). Its upper-bound knowledge is 284e9 × 2 bits = 568 Gbit ≈ 71 GB.
- A 1 GB package of ternary weights is 8e9 / 1.58 ≈ 5.1B parameters. Even at the full 2 bits/param that is ≤ 10.1 Gbit ≈ 1.27 GB of knowledge, and at int4-like density (~0.7 bit/param) about 0.44 GB.
- So a <1 GB set of learned weights holds ≤ 2% of Flash's knowledge ceiling. No weight geometry, Hopf or otherwise, changes a bound measured on information content.
- An exact entropy-coded store holds about 1 bit of information per stored bit: 4–6× denser per byte than learned weights, and exact. It is still bounded by bytes: a Wikidata-scale fact set (~1.5B statements) at ~8–16 bytes per fact is 12–24 GB.
- Conclusion: "full knowledge in <1 GB, served immediately" is achievable only as **full capability plus full self-knowledge plus a hot knowledge shard in the first <1 GB, with the long tail of world knowledge in κ-addressed shards fetched from HF on demand and cached in OPFS**. State it this way and the target is honest and buildable.

**C2. Compute per token at 10k tok/s on one thread (VERIFIED measurements, INFERRED rates).**
- 1.5m parameters serve at 10.4–10.7k tok/s on one 9950X thread; 6m serves at ~5,990. That is about 1.5e6 × 1.05e4 ≈ 1.6e10 parameter-ops/s, roughly the current single-thread throughput of the popcount kernels.
- So at 10k tok/s the active per-token compute budget is about **1.5–2M parameter-ops**, in native code. Browser WASM SIMD128 typically runs about 0.5–0.8× native (INFERRED, to be measured by the kernels lens).
- Any memory read must cost ≪ 1M ops per token:
  - Tier A (hash plus fetch K rows plus one gate dot of length d): ~d × K ops ≈ 256 × 16 = 4k. **Free.**
  - Tier B product keys with √N = 1,024 sub-keys of dimension 64, two halves, ternary popcount: 2 × 1,024 × 64 ≈ 131k ops per head. Affordable for 1–2 heads.
  - Tier C runs once per fact query (address generation of ~4–8 tokens, then one lookup), not per token.

**C3. Memory bandwidth and latency (INFERRED, standard hardware figures).**
- Single-core DRAM throughput is about 20–40 GB/s. At 10k tok/s that is 2–4 MB per token of streamed bytes, so the hot core should sit in L2/L3 (9950X: 1 MB L2 per core, 32 MB L3 per CCD).
- A Tier-A/B read of 16 rows × 256 B ≈ 4 KB per token is 40 MB/s, trivial in bandwidth. 16 random DRAM misses at ~100 ns are 1.6 µs of the 100 µs/token budget: fine.
- OPFS or disk random 4 KB reads (~50–200 µs each) are too slow *per token*. So cold shards must be fetched per *query or prefix*, not per token. Deterministic addresses (Tier A, Tier C after address generation) can be prefetched: this is Engram's argument and it holds here.

**C4. Exact products do not fit machine words (VERIFIED [L-ROUTING-13]).**
- p₄₀₉₆ = 38,873 (15.25 bits). A u128 holds 8 such primes; R4's tokenizer vocabulary is 4,096.
- For a 50k-token vocabulary (p₅₀₀₀₀ ≈ 611,953, ~19.2 bits), 6 primes fill 128 bits.
- Design rule: store the **sorted factor list** as the canonical form, compute gcd and containment by merge, and use the product only as a name. Hash that canonical form with uor-addr BLAKE3 when a fixed-width label is needed.

**C5. Gradient (VERIFIED [diagnosis §3.1]).** Argmax, top-1 and sparsemax beyond the margin give zero gradient to the scorer. Every learned address must be trained with a softmax-family loss (CE, sampled softmax, Gumbel or STE) or a margin/hinge loss over negatives, and made sharp only at serving. Training-time softmax is a training rule, not a serving rule (D97 precedent). Serving stays integer top-k with no exp.

**C6. Bit-exact serving.** Retrieval must not break train = serve parity. Integer gate, integer top-k, deterministic tie-break, and a κ-pinned store version in every receipt. The store is part of the model identity: κ(model) = κ(core ‖ store manifest).

## 4. Recommended work: phases with milestones (measures, never blocks)

Each milestone has a number, a dataset, hardware, a path-decision trigger and a rough cost. None stops forward work; each only decides which branch carries effort next. Hardware: wick (RTX 4090 + Ryzen 9950X) unless stated. Engineer-days assume the Rust+CUDA trainer (`uor-r4-cuda-train`), where every new mechanism needs a hand-written backward pass.

### Phase 0: make the router honest and measurable (≈ 3–5 engineer-days, ~0 GPU-h)

- **M0.1 Failable Rung 1.**
  - Raise to ≥ 512 trials per length.
  - Add overwrite, capacity-eviction and distractor-key cases.
  - Add the arm that matters: **address formed by the model** (the store keyed by a learned query, not by the token id), next to the true-address arm and store-off.
  - Report three numbers per length: store-off, true-address and formed-address recall.
  - Measure: true-address 100%, store-off ≈ chance, formed-address recorded (expected near 0 today). Decision: none; this is the instrument.
- **M0.2 Store in the quality loop.**
  - Run validation BPB, top-1 and the Rung 3 probes with the store on as well as off, on v18.1 1.5m and v19 6m.
  - Measure: ΔBPB with the cache on vs off on clean_direct val (2M tokens).
  - Decision: if the +2048 override hurts BPB (likely on non-repeating text, INFERRED), replace it with a learned, integer-quantised mixing gate (Phase 1).
- **M0.3 Real κ.**
  - Replace the `uor://r4/…` and `kappa:` text hashes (`reads.ts:380-399`, `telemetry.ts:504`) with uor-addr v0.4 BLAKE3 κ over canonical forms (wasm binding exists [L-ROUTING-30]).
  - Compute κ(weights) as the BLAKE3 Merkle skeleton of the `.uor-lut` file: one leaf per tensor.
  - Measure: the κ of the HF checkpoint equals the κ computed in the browser after download (byte-exact). Rename anything still a hash "hash".
- **M0.4 Prime-atom registry.**
  - Write one append-only, κ-pinned registry mapping atoms (token ids, entity ids, relation ids, capability ids) to primes in arrival order, never alphabetical [L-ROUTING-13: alphabetical assignment changes every key when a word is added].
  - Port `prime_read.rs` and `PrimeAddress` from uor-r4 into R4's core crate as `uor-r4-address`. This is the first real UOR dependency of R4, and it smooths the later merge.

### Phase 1: learn to form an address, on a synthetic instrument (≈ 5–8 engineer-days, ≤ 20 GPU-h)

- **M1.1 MQAR address formation** (multi-query associative recall: https://arxiv.org/abs/2312.04927, the instrument dropped under D28).
  - Setup: R4 1.5m backbone plus one memory-read head. The address is a learned query projection. Training gets a softmax over the top-k candidate scores (k = 32), plus a hinge margin of δ = 1 against the best negative. Serving uses integer argmax or top-2 with Q15 weights. Train float with STE, then QAT in the serving arithmetic; final parity checked as today.
  - Measure: recall@1 on held-out MQAR at 64 / 256 key–value pairs, context 512–4,096.
  - Comparison arms (same bytes): store-off; hard-argmax training without the softmax signal (the old failure, which should reproduce ≈ 0); true-address oracle.
  - Target milestone: ≥ 90% at 64 pairs, ≥ 70% at 256.
  - Decision: if softmax-signal training reaches the target and hard training does not, constraint C5 is confirmed inside R4 and every later address head uses it. If both fail, the read head lacks capacity: switch to a softmax-teacher distillation (train a float attention teacher on the same task, distil scores into the integer head).
  - Cost: ~1–2 GPU-h per arm.
- **M1.2 The R4 harmonic memory (G8), same instrument.** Run the existing gated-delta memory ablated vs on, on MQAR. This tells whether R4's built-in memory, with its half-life ≤ 88 tokens per diagnosis §4.5, does associative recall at all. It decides whether the harmonic memory is kept, retuned or replaced by the Tier-B head.

### Phase 2: Tier A, capacity through deterministic prime-addressed memory (≈ 8–12 engineer-days, ~60–150 GPU-h)

This is the cheapest capacity a 10k-tok/s core can buy, and it directly answers the 1.5m → 6m null.

- **Design (Engram transplanted into R4's integer world).**
  - Normalise token ids (Engram's surjective map), then form 2- and 3-gram suffixes. Each n-gram's canonical name is its **ordered** prime code: Π p_{x_i}^{(i)} with a separate prime registry per position, or the sorted factor list with position tags. This keeps order, which plain products lose.
  - K = 4–8 hash heads into tables of **prime size** M (the address is a residue: the prime router in its literal form).
  - Values stored ternary or INT4. Integer gate: popcount dot of normalised h with a projected key, through a clamp-sigmoid LUT. Inject into the carrier after block 1 and a middle block (Engram uses layers 2 and 15).
  - Table sizes swept from 16 MB to 512 MB, so they fit the <1 GB package with room for the core.
- **Gradient.** Addresses are given (deterministic). Only values, gate and key projection learn, which is exactly the regime where the record says memory always works. Rows hit too rarely get decayed. Collisions are averaged by the multi-head design.
- **M2.1** Held-out BPB and top-1 on clean_direct val, 6m core + Tier A at equal active compute (within 5% tok/s of the 6m core), trained on ≥ 750M tokens (one full pass of clean_direct). Report both data amounts.
  - Comparison arms: 6m with no memory (2.164 BPB baseline); 24m dense or expert parameters at the same total bytes (does memory beat parameters per byte?); Tier A with **permuted rows** (shuffled table: tests that content, not extra noise channels, helps); modified Kneser–Ney at equal tokens (G6, the permanent measuring stick).
  - Target milestone: ≥ 0.10 BPB better than the 6m baseline, and better than the parameter-matched expert arm, with tok/s ≥ 5,700 on one thread (6m class) and ≥ 10k at the 1.5m core.
  - Decision: if Tier A beats extra experts per byte, put the package budget into memory tables (Engram's ~20–25% rule as the starting split, then sweep). If it doesn't, the bottleneck is training data or optimisation, not capacity: hand that to the training lens and keep memory only for facts (Tier C).
- **M2.2 Browser fetch path.** Tier-A rows read from a memory-mapped ArrayBuffer (OPFS file, then a SharedArrayBuffer under COOP/COEP, a pattern already in VerdantUI per `04-infra.md:18,62`). Measure tok/s in Chromium WASM with tables of 64 / 256 / 512 MB on a mid-range laptop and a phone. Target: ≤ 10% tok/s loss vs no memory.

### Phase 3: Tier C, the model forms the exact address (≈ 15–25 engineer-days, ~100–300 GPU-h)

The thesis-level milestone: the strong sense of "prime router".

- **Store.**
  - A fact and object store of entities, relations and values, plus documents, tool schemas and R4's own docs. Each entity, relation and object is an atom (prime) in the registry.
  - A fact (e, r) → value is stored under the composite name (p_e, p_r), sorted factor list, so gcd queries ("what do e1 and e2 share?") and containment queries are exact.
  - Every object's bytes are κ-addressed (BLAKE3) and the store manifest is κ-pinned.
  - Source data candidates: a Wikidata subset aligned with T-REx / PopQA entities, licence-checked.
- **Address formation by generation (DSI/TIGER pattern).**
  - Each atom gets a short **semantic ID**: a hierarchical code of L levels. Build it by residual quantisation of a content embedding on the **600-cell (120 icosians) per level**: level 1 picks a unit icosian, level 2 quantises the residual, and so on. With L = 3 that is 120³ = 1.73M addresses; with L = 4, 207M.
  - This is literally "S3 groups inside S3 groups": a quantised direction per level (gain–shape, [L-ROUTING-35]). It reuses the icosian-pair code that matched dense quality (QM2 1.5148 vs 1.5136 BPB [diagnosis §4.4]).
  - The model is trained with ordinary cross-entropy to emit `<addr> c1 c2 c3 </addr>` tokens: a dense gradient, no hard-selection problem. Decoding is constrained to valid prefixes with a trie (exact, integer). The store returns the value bytes, which are copied into context, or a pointer read biases the logits.
  - Gradient flows through address *generation*, and the lookup stays bit-exact.
- **M3.1 Address recall.** Recall@1 / @8 of the correct atom for questions about stored facts, on a **sealed** panel of 500 questions with held-out wording, 1.5m–6m core, and the store at 1M facts.
  - Arms: store-off (expected at the parametric baseline, near 0 for a 6m core); true-address oracle (expected ≈ 100%); generated address.
  - Target milestone: ≥ 80% recall@1 with generated addresses.
- **M3.2 Post-training insertion (the decisive test that the address is formed, not memorised).**
  - Insert 1,000 new facts about *new* entities after training: new atoms and semantic IDs computed from their descriptions by the same quantiser, no weight updates.
  - Measure: exact-match answers on a sealed panel about them.
  - Target: ≥ 70% EM, against ≈ 0% store-off.
  - Decision: if M3.1 passes and M3.2 fails, the model memorised the ID table. Then make IDs content-derived (computed from the description by the quantiser at insert time) and retrain the address head to map query content to code, not to recall a list.
- **M3.3 Composition through primes.** gcd and containment queries ("which of these films share a director?") answered by an exact merge over factor lists after the model emits the operands. Measure exact-match on a 200-question sealed panel. This is the one capability hashes cannot give and products can.
- **Cost.** Store build ~3 engineer-days. Trie decoding, quantiser and training: the remainder. ~2–4 GPU-days on the 4090 for the 6m core.

### Phase 4: self-knowledge, packaging and UOR serving (≈ 10–15 engineer-days, minimal GPU)

- **M4.1 Self-knowledge shard.**
  - A κ-addressed object set: R4's architecture docs, model card, tokenizer.json (currently not shipped with the HF checkpoint), the studio API and `/v1` schema, the tool schemas, the κ manifest of its own weights and store, and its own measured scores.
  - Atoms are registered, and the Phase-3 address head is fine-tuned on questions about them.
  - Measure: sealed 200-question panel about R4 itself. Target ≥ 90% EM with the store on, store-off reported.
- **M4.2 Package.**
  - Core (≤ 50 MB at the 6m–100m scale), Tier-A tables (≤ 512 MB), self-knowledge shard plus a hot fact shard (≤ 300 MB), all under 1 GB, each file κ-named.
  - Cold fact shards sit in the same HF repo, fetched by κ with Bao/BLAKE3 range verification (uor-addr ≥ 0.4 makes each tensor or shard leaf a Bao root [uor-ecosystem §2.2]), cached in OPFS with a storage-quota check (the studio review found hosted downloads stall silently with no quota check).
  - Measures: cold start to first token with the <1 GB core over a 100 Mbit/s link (target: download ≤ 90 s, first token ≤ 2 s after load); cold-shard fetch p50/p95 for one fact (target p95 ≤ 1.5 s on that link); fully offline after warm-up for every cached shard.
- **M4.3 κ-addressed state restore.**
  - R4 is recurrent: harmonic memory, conv taps and store contents form a *fixed-size* state, so a snapshot keyed by κ(model ‖ prefix ids) is constant size whatever the prefix length (INFERRED; the KV-cache version measured 46× [L-ROUTING-31]).
  - Measure: time to first token on a 1,500-token system prompt plus self-knowledge preamble, cold vs restored, in Chromium. Target ≥ 20×.
- **M4.4 Receipts.**
  - Every `/v1` response carries κ(model + store manifest), κ(prompt), κ(output) and the trace hash. A verifier re-runs the integer forward pass in a second engine (CPU native or WASM) and must reproduce the bytes.
  - This replaces today's hard-coded `zero_floats: true` audit labels [uor-ecosystem §5 lane B]. Measure: 100/100 receipts reproduce across the 4090, Ryzen CPU and the browser WASM build.

### Phase 5: scale against the Flash target (open-ended; cost owned by the training lens)

- Grow the core within the C2 budget (active ≤ ~2M parameter-ops per token at 10k tok/s single-thread native; larger cores use threads). Grow Tier A to the package limit, and Tier C to tens of GB of HF-hosted shards.
- Measure the knowledge benchmarks with the store on and off: SimpleQA, PopQA, MMLU-Pro knowledge subsets. Reasoning (GSM8K, ARC-C, BBH) is reported separately, because the store helps knowledge, not multi-step reasoning.
- Targets: DeepSeek V4 Flash's published scores (fill from the official model card; the Artificial Analysis Intelligence Index v4.3.2 total is 34.3 per https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/).
- Expect knowledge to be reachable through the store long before reasoning is reachable through the core (INFERRED).

## 5. Decision points

1. **M1.1 softmax-signal vs hard training.**
   - If softmax-signal training learns addresses and hard training does not: adopt "softmax-family at training, integer top-k at serving" for every address head, and write it into the R4 rules with a reversal criterion.
   - If neither learns: go to teacher distillation, and before Phase 3 test whether the backbone state carries the key at all (linear probe of key identity from the carrier).
2. **M2.1 memory vs parameters per byte.**
   - If Tier A wins: the <1 GB budget goes mainly to memory tables and the core stays small and fast. This is the strongest route to 10k tok/s with growing knowledge.
   - If parameters win: memory stays for facts only, and the 4× null is a data or optimisation problem (send it to the training lens).
3. **M3.2 post-training insertion.**
   - Pass: the prime router is real in the strong sense. R4 forms exact addresses, and knowledge becomes updatable without retraining, which is the UOR "data is location" claim made true for model memory.
   - Fail with M3.1 pass: switch to content-computed semantic IDs.
   - Fail both: fall back to Tier B (product keys) for soft facts, and keep Tier C as a tool the studio calls through an explicit parser (the "given address" lane).
4. **Icosian vs RQ-VAE scalar codes for semantic IDs** (run inside Phase 3 as two equal-bit arms). If icosian levels match or beat scalar residual codes at equal bits, the nested-S3 structure earns its place as the address geometry. If not, keep the prime and κ layer and drop the geometric quantiser for IDs. This is a fair, failable test of Casey's nested-S3 idea where it has the best chance (quantised directions, judged by recall at a bit budget).
5. **M2.2 / M4.2 browser numbers.** If OPFS-mapped tables cost > 10% tok/s, keep Tier A in RAM-resident pages only and size it to device memory, tiered by device.

## 6. Top risks from this lens, each with the cheapest early test

| Risk | Cheapest early test |
|---|---|
| Address formation still fails inside R4's integer backbone, even with a softmax signal | M1.1 MQAR at 64 pairs on the 1.5m tier: ~1 GPU-h per arm, run first. |
| The store is ignored: the gate learns to close and the core memorises instead | Log gate values; run every quality number with the store on, off and with permuted rows. A permuted-rows table must lose. |
| Tier A only adds unspecific capacity, so "geometry/primes" get credit for parameter count | The permuted-rows arm and the parameter-matched expert arm in M2.1. |
| The prime registry drifts and old keys break | Append-only registry with a κ pin; a test that re-derives every stored key from the registry and the canonical form (M0.4). |
| Fact store too big for the package or too slow to fetch | Measure entropy-coded bytes per fact on a 1M-fact Wikidata sample (1 day, no GPU), plus an OPFS random-read benchmark in Chromium (1 day). |
| Retrieval breaks bit-exact parity | Integer gate and tie-break from day one; the existing GPU = CPU = disk parity check extended to store-on runs. |
| Rung 1-style "100%" headlines mislead again | M0.1: formed-address arm, n ≥ 512, recorded beside the true-address arm in every log line. |
| Licence or PII exposure in the fact and self-knowledge shards | Licence audit before any HF upload; no prompt logs in shards (the studio's public `/api/v1/traces` is a live example of this risk). |

## 7. Disagreements I expect with other lenses

- **Architecture lens.** It may put capacity into nested-S3 / spherical-harmonic weight structure and Cayley-Dickson attention. My view: those can raise quality per parameter, but they cannot beat C1's bits-per-parameter bound on knowledge. Knowledge at Flash level must live in addressed stores. Geometry earns its keep here as the *address code* (icosian semantic IDs, gain–shape) and as weight quantisation, where it has measured value, not as a fixed router of meaning (every such test tied a random control).
- **Training/data lens.** It will argue the 4× null is data and undertraining (1/3 epoch, few assistant turns). I agree it is partly that. M2.1 is designed to separate the two, by comparing memory vs parameters at equal tokens.
- **Kernels/speed lens.** It may count only dense core ops. My lens adds per-token memory reads (cheap) and per-query cold fetches (latency, not throughput). Tier C's address generation adds ~4–8 tokens per fact query, which the speed target must absorb.
- **Studio/product lens.** It may want the retrieval lane (today's "4D Hopf Local" n-gram plus RAG chat) kept as the default. I agree with the earlier criticism that it is not the trained model. My proposal is different in kind: memory *inside* the model's forward pass, trained end to end, with store-on and store-off always reported.
- **Measurement/risk lens.** It will want G1 (kept-fibre), G3 (trained rotor) and G5 (shuffled S3) first. I agree they are cheap. I rank M1.1 and M2.1 equal or higher, because they decide where the <1 GB budget goes.

## 8. Open questions for Casey (max 5)

1. Is the meaning you intend for "prime router" (a) exact prime identities with gcd composition for memory and objects, used inside the model as its knowledge store, (b) routing of compute by geometry, or (c) R4 as the router of requests, weights and objects across UOR? I propose (a) plus (c) as the line, with geometry as the address code.
2. Will you accept "full knowledge" meaning full capability plus full self-knowledge plus a hot fact shard in the <1 GB download, with the long tail fetched by κ from HF on demand (C1)?
3. Should Tier C's semantic IDs be icosian (nested 600-cell levels), with a scalar-code arm as the fair control (decision point 4)?
4. Which fact source is acceptable for the first store (Wikidata subset, your own docs, curated domain corpora), and are you happy for R4 to adopt uor-addr BLAKE3 κ now, as its first real UOR dependency ahead of the merge?
5. Should training-time softmax and cross-entropy be explicitly allowed for address heads (the D97 precedent), with serving staying integer, exp-free top-k?

## Sources

Local:
- `/mnt/project-files/r4-program/stage4/concepts/{prime-router,uor-ecosystem,diagnosis}.md`
- `/mnt/project-files/r4-program/stage3/ledger-routing.md` (L-ROUTING-13, -23 to -35)
- `/mnt/project-files/r4-program/04-infra.md`
- `/mnt/project-files/r4-plan/sources/wick-latest-events.txt`

Code:
- `/home/claude/casey-allard/r4/uor-r4-native/crates/uor-r4-core/src/{model.rs,lib.rs}`
- `/home/claude/casey-allard/r4/uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs`
- `/home/claude/casey-allard/r4/uor-r4-native/crates/uor-r4-cpu-serve/src/{lib.rs,main.rs}`
- `/home/claude/casey-allard/r4/src/engine/{reads.ts,telemetry.ts,sovereignModel.ts}`
- `/home/claude/uor-foundation/uor-r4/crates/uor-r4-core/src/prime_read.rs`
- `/home/claude/uor-foundation/uor-r4/crates/uor-r4-object-store/src/{address_read.rs,address_oracle.rs}`

Web:
- https://arxiv.org/abs/2601.07372
- https://arxiv.org/html/2601.07372v1
- https://arxiv.org/abs/2412.09764
- https://arxiv.org/abs/2407.04153
- https://arxiv.org/abs/1907.05242
- https://arxiv.org/abs/2112.04426
- https://arxiv.org/abs/1911.00172
- https://arxiv.org/abs/2202.06991
- https://arxiv.org/abs/2305.05065
- https://arxiv.org/abs/2404.05405
- https://arxiv.org/abs/1612.04426
- https://arxiv.org/abs/2312.04927
- https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/
- https://thenewstack.io/deepseek-v4-flash-open-weights/
