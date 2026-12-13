# Appendix: results table

Every quantitative result the audit reconciled: **179 rows** from `stage3/results.csv` (13 Dec 2026), grouped by era in programme order, with the parallel tracks last. Each row gives the metric with its unit, the baseline it was compared with (name and value, same unit unless the baseline cell says otherwise), which direction is better, the hardware, the evidence class and whether a Stage 3 auditor re-opened the source. Chapters cite rows as [R-NNN].

Evidence classes: VERIFIED-LOG 90, DOC-CLAIM 65, VERIFIED-CODE 19, DOC-CLAIM (circular) 1, DOC-CLAIM (simulation) 1, RECHECKED (arithmetic) 1, REPLICATED-ANALYSIS 1, RECHECKED (sim) 1. Re-checks: no 108, RECHECKED-OK 68, RECHECKED-DIFFERS 3.

Era codes: E0 Golden Harmonics (Nov 2023–Jan 2024) · E1 prime-pattern search · E2 ψ/zeta and Lean RH · E3 angular/Hopf routing (Mar 2026) · E4 prime transport · E5 prime router and UOR join · E6 uor-r4 Phase A, teacher compiled into tables · E7 geometric causal decoder · E8 native T9/T11 and labs · E9 D-ladder and learned geometric stack · E10 rule freeze · E11 charter, loop, M1 · E12 one model end to end · E13 M2 readers, count model · E14 Butterfly V4 and Gate 0 · E15 goal lock, TRUNK-SPEC · E16 Hopf-MoE and conversion detours · E17 the clean R4 repository (11–12 Dec).

**Eras:** [E1–E2](#results-e1-e2) (1) · [E3](#results-e3) (15) · [E4](#results-e4) (2) · [E5](#results-e5) (1) · [E6](#results-e6) (12) · [E7](#results-e7) (4) · [E8–E9](#results-e8-e9) (1) · [E9](#results-e9) (39) · [E9–E11](#results-e9-e11) (1) · [E10](#results-e10) (6) · [E11](#results-e11) (10) · [E11–E13](#results-e11-e13) (1) · [E11–E15](#results-e11-e15) (1) · [E12](#results-e12) (9) · [E13](#results-e13) (18) · [E13–E15](#results-e13-e15) (1) · [E14](#results-e14) (11) · [E15](#results-e15) (6) · [E16](#results-e16) (6) · [E17](#results-e17) (12) · [UOR track](#results-uor-track) (13) · [Hologram track](#results-hologram-track) (3) · [LexLean track](#results-lexlean-track) (4) · [SpiralCore track](#results-spiralcore-track) (2)

<a id="results-e1-e2"></a>

## E1–E2 (1 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-001"></a>R-001 | 2024–2026 | ψ / Golden-harmonics predictors · [L-MODELS-01](ledger.md#L-MODELS-01) | prime-gap MSE, gradient-boosted regressor | **11.35** MSE | none (no naive baseline) | lower | unknown | DOC-CLAIM | ledger-models results row 01 (Prime-Analysis) (ledger-models.md results) |

<a id="results-e3"></a>

## E3 (15 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-003"></a>R-003 | 2026-03 | AIR 2-layer MoE LM (INC-0173) · [L-ROUTING-08](ledger.md#L-ROUTING-08) fixed Hopf gate | WikiText-2 val perplexity, Hopf gate (2 seeds) | **114.45** PPL | "learned" gate: 105.85 | lower | MacBook | VERIFIED-LOG; RECHECKED-OK | AI-Research results/analysis/inc0173_wt2_confirm.json (ledger-routing.md §6) |
| <a id="R-004"></a>R-004 | 2026-03 | AIR 2-layer MoE LM (INC-0173) · [L-ROUTING-08](ledger.md#L-ROUTING-08) fixed Hopf gate | WikiText-2 val perplexity, permuted control (2 seeds) | **114.48** PPL | Hopf gate: 114.45 | lower | MacBook | VERIFIED-LOG; RECHECKED-OK | AI-Research results/analysis/inc0173_wt2_confirm.json (ledger-routing.md §6) |
| <a id="R-005"></a>R-005 | 2026-03 | AIR 2-layer MoE LM (INC-0172) · [L-ROUTING-08](ledger.md#L-ROUTING-08) fixed Hopf gate | PTB val perplexity, Hopf gate (1 seed) | **165.59** PPL | learned sparse gate: 154.78 | lower | MacBook | VERIFIED-LOG; RECHECKED-OK | AI-Research results/analysis/inc0172_moe_substitution.json (ledger-routing.md §6) |
| <a id="R-006"></a>R-006 | 2026-03 | AIR 2-layer MoE LM (INC-0172) · dense FFN baseline | PTB val perplexity, dense model at 30% params | **135.14** PPL | Hopf gate: 165.59 | lower | MacBook | VERIFIED-LOG; RECHECKED-OK | AI-Research results/analysis/inc0172_moe_substitution.json (ledger-routing.md §6) |
| <a id="R-007"></a>R-007 | 2026-03 | proxy harness · [L-ROUTING-02](ledger.md#L-ROUTING-02) Hopf sector law | routing concentration rel_diff, Hopf sectors | **31.2** % | k-means 100-D: 3.1 | n/a (metric artefact) | MacBook | DOC-CLAIM | AI-Research INC-0144 (ledger-routing.md §6) |
| <a id="R-008"></a>R-008 | 2026-03 | AI-Research process · [L-PROCESS-01](ledger.md#L-PROCESS-01) | increments recorded (INC-0001…0173) | **172** count | — | n/a | — | VERIFIED-CODE; RECHECKED-OK | AI-Research docs/research/increments (gate notes 265) (ledger-process.md results) |
| <a id="R-009"></a>R-009 | 2026-03-06 | proxy harness · [L-ROUTING-07](ledger.md#L-ROUTING-07) routed retrieval | cold query latency, routed kNN | **15.9** s | dense exact: 0.94 | lower | MacBook | DOC-CLAIM | AI-Research INC-0048 (ledger-routing.md §6) |
| <a id="R-010"></a>R-010 | 2026-03-13 | proxy harness · [L-GEOMETRY-02](ledger.md#L-GEOMETRY-02) fibre-phase transport term | rel_diff gain λ=1 vs λ=0 | **2.0** pp | noise rule: 5.0 | higher | MacBook | DOC-CLAIM | AI-Research INC-0147 (ledger-routing.md §6) |
| <a id="R-011"></a>R-011 | 2026-03-13 | proxy harness · [L-GEOMETRY-02](ledger.md#L-GEOMETRY-02) transport term | routing Gini, λ=1 (λ=0 66.7%; base 46.0%) | **68.7** % | λ=0 (raw α): 66.7 | n/a (descriptive) | MacBook | DOC-CLAIM | AI-Research KILL_LIST_TRACKER (INC-0147) (ledger-geometry.md results) |
| <a id="R-012"></a>R-012 | 2026-03-14 | proxy harness · [L-ROUTING-04](ledger.md#L-ROUTING-04) occupancy law | eff_buckets exponent b in eff ≈ a·K^b (K 25–400) | **0.572** exponent | COL_PERM column-permuted control: 0.814 | n/a (descriptive) | MacBook | VERIFIED-LOG; RECHECKED-OK | AI-Research results inc0170_large_k.json (ledger-routing.md §6) |
| <a id="R-013"></a>R-013 | 2026-03-14 | proxy harness · [L-ROUTING-04](ledger.md#L-ROUTING-04) occupancy law | eff_buckets exponent (K 25–5,000) | **0.657** exponent | COL_PERM: 0.816 | n/a (descriptive) | MacBook | VERIFIED-LOG; RECHECKED-OK | AI-Research results inc0170_large_k.json (ledger-routing.md §6) |
| <a id="R-014"></a>R-014 | 2026-03-14 | proxy harness · [L-ROUTING-04](ledger.md#L-ROUTING-04) occupancy law | PERM/ORIG eff-bucket ratio at K=5,000 | **2.64** ratio | header prediction: 4.4 | n/a (descriptive) | MacBook | VERIFIED-LOG; RECHECKED-OK | AI-Research results inc0170_large_k.json (ledger-routing.md §6) |
| <a id="R-015"></a>R-015 | 2026-03-20 | MUDBench prompt engine · [L-ROUTING-09](ledger.md#L-ROUTING-09) | routed-prompt score, hopf-trans (range low end) | **0.675** score | baseline (range low end): 0.60 | higher | unknown | DOC-CLAIM | AI-Research PROMPT_ENGINE_EVALUATION_NOTE (ledger-routing.md §6) |
| <a id="R-016"></a>R-016 | 2026-03-26 | AIR 2-layer MoE LM (INC-0171) · [L-ROUTING-08](ledger.md#L-ROUTING-08) fixed Hopf gate | PTB val perplexity, Hopf gate (2 seeds) | **164.54** PPL | "learned" softmax gate (untrained): 152.26 | lower | MacBook | VERIFIED-LOG; RECHECKED-OK | AI-Research results/analysis/inc0171_lm_integration.json (ledger-routing.md §6) |
| <a id="R-017"></a>R-017 | 2026-03-26 | AIR 2-layer MoE LM (INC-0171) · [L-ROUTING-08](ledger.md#L-ROUTING-08) fixed Hopf gate | PTB val perplexity, permuted-sector control (2 seeds) | **164.41** PPL | Hopf gate: 164.54 | lower | MacBook | VERIFIED-LOG; RECHECKED-OK | AI-Research results/analysis/inc0171_lm_integration.json (ledger-routing.md §6) |

<a id="results-e4"></a>

## E4 (2 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-018"></a>R-018 | 2026-04 | prime transport toy tasks · [L-ROUTING-10](ledger.md#L-ROUTING-10) | delayed retest accuracy, no_last arm | **0.258** fraction | chance: 0.25 | higher | unknown | DOC-CLAIM | AI-Research prime-transport notes (last_only arm 1.000) (ledger-routing.md §6) |
| <a id="R-019"></a>R-019 | 2026-04-05 | agent-memory router · [L-ROUTING-11](ledger.md#L-ROUTING-11) base_gap router | resolved rate | **0.990** fraction | angular Hopf router: 0.168 | higher | unknown | DOC-CLAIM (circular) | AI-Research head-to-head note 5 Apr (ledger-routing.md §6) |

<a id="results-e5"></a>

## E5 (1 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-178"></a>R-178 | 2026-12-13 | prime router (replication) · [L-ROUTING-14](ledger.md#L-ROUTING-14) window routing | share of (query, identity) pairs whose window choice flips with identity bias | **54** % | — | n/a | scripted replication | REPLICATED-ANALYSIS; RECHECKED-OK | stage3 window_sim.py (ledger-routing §5) (ledger-routing.md §6) |

<a id="results-e6"></a>

## E6 (12 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-020"></a>R-020 | 2026-07 | TLA T1 table engine · [L-MODELS-05](ledger.md#L-MODELS-05) | teacher top-1 agreement | **31.7** % | teacher: 100 | higher | CPU | VERIFIED-LOG | ledger-models row 05 (uor-r4 TLA reports) (ledger-models.md results) |
| <a id="R-021"></a>R-021 | 2026-07 | TLA T1 table engine · [L-MODELS-05](ledger.md#L-MODELS-05) | cross-entropy | **6.54** bits/token | teacher: 1.60 | lower | CPU | VERIFIED-LOG | ledger-models row 05 (ledger-models.md results) |
| <a id="R-022"></a>R-022 | 2026-07 | TLA T1 table engine · [L-MODELS-05](ledger.md#L-MODELS-05) | decode throughput, 1 thread | **77342** tok/s | llama.cpp q8_0: 344 | higher | CPU 1 thread | VERIFIED-LOG | ledger-models row 05 (ledger-models.md results) |
| <a id="R-025"></a>R-025 | 2026-07-31 | uor-r4 Hopf sectors · [L-ROUTING-18](ledger.md#L-ROUTING-18) | Hopf sectors occupied (D3 protocol, signed projection) | **43** of 512 | before signed projection: 7 | higher | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 #303/#306/#430 (ledger-routing.md §6) |
| <a id="R-026"></a>R-026 | 2026-08 | uor-r4 geometric router · [L-ROUTING-17](ledger.md#L-ROUTING-17) | self-match percentile, routing query | **0.4938** percentile (0–1) | content query: 1.0000 | higher | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 geometry_selfmatch_486.md (ledger-routing.md §6) |
| <a id="R-027"></a>R-027 | 2026-08 | uor-r4 geometric router · [L-ROUTING-17](ledger.md#L-ROUTING-17) | retrieval MRR, content query, lexical off | **0.8763** MRR | routing query: 0.7179 | higher | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 RESEARCH-2026-10-20.md (ledger-routing.md §6) |
| <a id="R-028"></a>R-028 | 2026-08 | uor-r4 Hopf sectors · [L-ROUTING-18](ledger.md#L-ROUTING-18) | Hopf sectors occupied (scale run) | **16** of 512 | shim projection: 456 | higher | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 #430 (ledger-routing.md §6) |
| <a id="R-029"></a>R-029 | 2026-08 | uor-r4 Hopf sectors · [L-ROUTING-18](ledger.md#L-ROUTING-18) | sector-filtered retrieval MRR (signed) | **0.0045** MRR | shim 0.0743; shuffled 0.0007; chance 0.0022: 0.0743 | higher | unknown | VERIFIED-LOG | uor-r4 #430; OMEE 16 Nov (ledger-routing.md §6) |
| <a id="R-030"></a>R-030 | 2026-08 | E8-256 store · [L-GEOMETRY-26](ledger.md#L-GEOMETRY-26) | recall@10 | **0.634** fraction | sign code at 288 bits: 0.541 | higher | unknown | DOC-CLAIM | uor-r4 #395 (quoted in #622) (ledger-geometry.md results) |
| <a id="R-031"></a>R-031 | 2026-08 | R4G1 graph compiler · [L-MODELS-06](ledger.md#L-MODELS-06) | teacher agreement | **29.52** % | TLA: 28.12 | higher | CPU | VERIFIED-LOG | ledger-models row 06 (ledger-models.md results) |
| <a id="R-033"></a>R-033 | 2026-08-12 | uor-r4 router · [L-ECOSYSTEM-11](ledger.md#L-ECOSYSTEM-11) tropical (max,+) composition | route-composition cross-entropy | **14.51** bits/token | NULL: 8.57 | lower | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 #626 (ledger-routing.md §6) |
| <a id="R-034"></a>R-034 | 2026-08-12 | uor-r4 router · [L-ECOSYSTEM-11](ledger.md#L-ECOSYSTEM-11) tropical (max,+) composition | top-1 accuracy | **0.44** % | NULL: 6.20 | higher | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 #626 (ledger-routing.md §6) |

<a id="results-e7"></a>

## E7 (4 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-035"></a>R-035 | 2026-08-28 | #969 S³ path attention · [L-READ-02](ledger.md#L-READ-02) | transfer cases passed beyond fixture | **0** of 6 | — | higher | unknown | DOC-CLAIM | uor-r4 local_geometric_attention_969.md (ledger-routing.md §6) |
| <a id="R-036"></a>R-036 | 2026-08-28 | #969 S³ path attention · [L-READ-02](ledger.md#L-READ-02) | placement accuracy | **8.37** % | order-shuffled: 8.38 | higher | unknown | DOC-CLAIM | uor-r4 local_geometric_attention_969.md (ledger-routing.md §6) |
| <a id="R-037"></a>R-037 | 2026-08-30 | #1014 R4-softmax transformer · [L-READ-01](ledger.md#L-READ-01) softmax attention | NLL penalty when attention is ablated | **2.677** nats/token | attention on: 0 | higher (load-bearing) | Apple MPS | VERIFIED-LOG; RECHECKED-OK | uor-r4 archive/r4_softmax_end_to_end_attention_1014_raw.json (ledger-read.md §4) |
| <a id="R-038"></a>R-038 | 2026-09 | #1017 R4-softmax transformer · [L-MODELS-07](ledger.md#L-MODELS-07) | validation NLL | **1.573** nats/token | KN5+cache: 2.392 | lower | Apple MPS | VERIFIED-LOG | uor-r4 CAT ref-baselines (gate 1.50 missed) (ledger-read.md §4) |

<a id="results-e8-e9"></a>

## E8–E9 (1 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-067"></a>R-067 | 2026-10 | T9 / model v0 · [L-MODELS-08](ledger.md#L-MODELS-08) | M2 replies on fresh panel | **0** of 128 | dev panel (= generator): 437 | higher | unknown | VERIFIED-LOG | ledger-models row 08 (uor-r4 STATUS) (ledger-models.md results) |

<a id="results-e9"></a>

## E9 (39 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-039"></a>R-039 | 2026-09 | quantizer study · [L-GEOMETRY-20](ledger.md#L-GEOMETRY-20) 600-cell codebook | quantisation MSE | **0.0705** MSE | k-means-120 0.0720; random 0.105: 0.0720 | lower | CPU | DOC-CLAIM | claude.ai doc 12 (knowledge-bases §A.7) (ledger-read.md §4) |
| <a id="R-040"></a>R-040 | 2026-09 | quantizer study · [L-GEOMETRY-18](ledger.md#L-GEOMETRY-18) 2I snap | mean angular snap error, uniform S³ (max 22.24°) | **14.76** degrees | — | lower | CPU | DOC-CLAIM; RECHECKED-OK | claude.ai doc 12 (knowledge-bases); recomputed geom.py (ledger-geometry.md results) |
| <a id="R-041"></a>R-041 | 2026-09 | D4 geometric S1 · [L-GEOMETRY-31](ledger.md#L-GEOMETRY-31) 4-bit QAT | NLL gap vs float | **0.0106** nats/token | gate: 0.02 | lower | unknown | DOC-CLAIM | uor-r4 archive/integration (ledger-geometry.md results) |
| <a id="R-042"></a>R-042 | 2026-09-24 | A1 integrated attention · [L-READ-04](ledger.md#L-READ-04) | correct source ranked first | **0** of 28 | — | higher | unknown | DOC-CLAIM | claude.ai doc 12 (via knowledge-bases) (ledger-read.md §4) |
| <a id="R-043"></a>R-043 | 2026-09-24 | KVAR memory · [L-READ-05](ledger.md#L-READ-05) | held-out accuracy (better seed; other 0.7157) | **0.8235** fraction | exact table: 1.0000 | higher | unknown | DOC-CLAIM | uor-r4 kvar-recall-result; docs/mechanisms/exact-memory.md (ledger-read.md §4) |
| <a id="R-044"></a>R-044 | 2026-09-25 | prime router review · [L-ROUTING-12](ledger.md#L-ROUTING-12) zeta-phase vectors | task score with zeta ablated | **91** of 96 | full system: 86 | higher | unknown | DOC-CLAIM | cloud review 25 Sep (ledger-routing.md §6) |
| <a id="R-045"></a>R-045 | 2026-09-25 | quantizer study · [L-GEOMETRY-21](ledger.md#L-GEOMETRY-21) gain–shape | SNR gain vs TurboQuant-MSE (high end, 1.5–4 bits/dim) | **0.93** dB | TurboQuant-MSE: 0 | higher | CPU | DOC-CLAIM | cloud review quant.md (low end +0.19 dB; radius drop −2…−4 dB) (ledger-routing.md §6) |
| <a id="R-046"></a>R-046 | 2026-09-25 | quantizer study · [L-GEOMETRY-21](ledger.md#L-GEOMETRY-21) gain–shape 600-cell | MSE per dim at 2 bits/dim, Gaussian source | **0.107** MSE/dim | scalar Lloyd–Max: 0.1175 | lower | CPU | DOC-CLAIM; RECHECKED-OK | cloud review FINAL §6.1; geom3.py (ledger-geometry.md results) |
| <a id="R-047"></a>R-047 | 2026-09-25 | quantizer study · E8P lattice (reference) | MSE per dim at 2 bits/dim | **0.089** MSE/dim | Shannon bound: 0.0625 | lower | CPU | DOC-CLAIM; RECHECKED-OK | cloud review FINAL §6.1 (ledger-geometry.md results) |
| <a id="R-048"></a>R-048 | 2026-09-25 | quantizer study · [L-GEOMETRY-26](ledger.md#L-GEOMETRY-26) E8 vs TurboQuant | SNR gain vs TurboQuant-MSE (high end; low 0.85) | **1.22** dB | TurboQuant-MSE: 0 | higher | CPU | DOC-CLAIM | cloud review quant.md (ledger-geometry.md results) |
| <a id="R-049"></a>R-049 | 2026-09-25 | review sandbox · [L-GEOMETRY-17](ledger.md#L-GEOMETRY-17) ℤ[φ] LUT scorer | recall@10 | **0.483** fraction | float scorer: 0.482 | higher | CPU | DOC-CLAIM | cloud review FINAL (ledger-geometry.md results) |
| <a id="R-050"></a>R-050 | 2026-09-25 | review sandbox · [L-GEOMETRY-16](ledger.md#L-GEOMETRY-16) 2I state tracking | A5 runs exact to L=4,096 | **4** of 5 | float (accuracy 0.62–0.74) | higher | CPU | DOC-CLAIM | cloud review statetrack.md (ledger-geometry.md results) |
| <a id="R-051"></a>R-051 | 2026-09-26 | sandbox · [L-ROUTING-23](ledger.md#L-ROUTING-23) advertised cells | targets found scoring 1.2% of keys | **99.8** % | storage-order ≤ 55%; ⟨q,c⟩ alone 19.5%: 55 | higher | sandbox | DOC-CLAIM | sandbox exp2 (ledger-routing.md §6) |
| <a id="R-052"></a>R-052 | 2026-09-28 | D5 addressing contest · [L-GEOMETRY-27](ledger.md#L-GEOMETRY-27) | addressing score, h4-rht codebook | **0.9696** score | k-means-120: 0.9813 | higher | unknown | DOC-CLAIM | uor-r4 addressing-contest-2026-09-28.json (ledger-routing.md §6) |
| <a id="R-053"></a>R-053 | 2026-09-28 | AERM · [L-READ-06](ledger.md#L-READ-06) | held-out trigger fires | **0** of 826 | margin 0.30 | higher | unknown | DOC-CLAIM | uor-r4 d2-aerm-probe (ledger-read.md §4) |
| <a id="R-054"></a>R-054 | 2026-09-28 | B1 Stage B LM · [L-GEOMETRY-16](ledger.md#L-GEOMETRY-16) A5 lanes | text NLL change with lanes | **0.121** nats/token | lane-free: 0 | lower | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 b1-finite-group-lanes json (worse by +0.121) (ledger-geometry.md results) |
| <a id="R-055"></a>R-055 | 2026-09-28 | geometric stack · [L-GEOMETRY-16](ledger.md#L-GEOMETRY-16) quaternion transport | NLL change vs identity transport | **-0.077** nats/token | identity transport: 0 | lower | unknown | DOC-CLAIM | uor-r4 archive/integration (−0.071/−0.077) (ledger-geometry.md results) |
| <a id="R-056"></a>R-056 | 2026-09-28 | D5 contest · [L-GEOMETRY-27](ledger.md#L-GEOMETRY-27) E8-rht codebook | recall@1 | **0.945** fraction | k-means-120: 0.9813 | higher | unknown | DOC-CLAIM; RECHECKED-OK | uor-r4 addressing-contest-2026-09-28.json (ledger-geometry.md results) |
| <a id="R-057"></a>R-057 | 2026-09-28 | D11 integer serving · [L-PROCESS-28](ledger.md#L-PROCESS-28) | energy per token, integer vs float (different checkpoints) | **4.31** × worse | float: 1 | lower | Apple M1 whole-system rail | VERIFIED-LOG; RECHECKED-OK | uor-r4 energy-qualification-20260928.md (0.004133 vs 0.000960 J) (ledger-process.md results) |
| <a id="R-058"></a>R-058 | 2026-09-28 | cloud lab track · [L-PROCESS-27](ledger.md#L-PROCESS-27) | agent wall-clock added to resource ledger in 143 calendar hours | **110.9** h | limit raised: 109.8 | lower | cloud | VERIFIED-LOG; RECHECKED-OK | cloud FINAL:603 (ledger-process.md results) |
| <a id="R-059"></a>R-059 | 2026-09-28 | cloud review · [L-PROCESS-31](ledger.md#L-PROCESS-31) | red-team numbers checked (3 critical, 11 major, 14 minor errors) | **31** count | — | n/a | — | DOC-CLAIM | uor-r4-gapfill-19 (ledger-process.md results) |
| <a id="R-060"></a>R-060 | 2026-09-29 | B3 SmolLM2-360M · [L-GEOMETRY-26](ledger.md#L-GEOMETRY-26) E8P weight codec (heuristic encoder) | ΔNLL, 3-bit E8P | **4.96** nats/token | RHT-RTN-3: 0.728 | lower | GPU | VERIFIED-LOG; RECHECKED-OK | uor-r4 b3 json (2-bit +11.60, 4-bit +3.69; RTN-4 +0.071) (ledger-geometry.md results) |
| <a id="R-061"></a>R-061 | 2026-09-29 | D8 reference ladder · [L-MODELS-10](ledger.md#L-MODELS-10) | validation NLL, recurrent student | **2.110** nats/token | 7 M transformer: 1.574 | lower | Apple M1 | VERIFIED-LOG | ledger-models row 10 (ledger-models.md results) |
| <a id="R-062"></a>R-062 | 2026-09-29 | D8 reference ladder · [L-MODELS-10](ledger.md#L-MODELS-10) | integer decode latency (NEON bit-identical) | **5.4** ms/token | — | lower | Apple M1 NEON | VERIFIED-LOG | ledger-models row 10 (ledger-models.md results) |
| <a id="R-065"></a>R-065 | 2026-10 | pointer key · [L-READ-07](ledger.md#L-READ-07) | memory items recalled (range 19–23) | **23** of 40 | control 22; bar 25: 22 | higher | unknown | DOC-CLAIM | uor-r4 labs (pointer key) (ledger-read.md §4) |
| <a id="R-068"></a>R-068 | 2026-10 | geometric stack · [L-MODELS-11](ledger.md#L-MODELS-11) | validation NLL | **1.998** nats/token | 7 M transformer: 2.011 | lower | GPU | VERIFIED-LOG | ledger-models row 11 (ledger-models.md results) |
| <a id="R-069"></a>R-069 | 2026-10 | geometric stack served via D11 · [L-MODELS-11](ledger.md#L-MODELS-11) | served BPB (upper 1.24) | **1.20** bits/byte | float model: 0.877 | lower | Apple M1 | VERIFIED-LOG | ledger-models row 11 (ledger-models.md results) |
| <a id="R-070"></a>R-070 | 2026-10 | D11 integer serving · [L-MODELS-12](ledger.md#L-MODELS-12) | serving energy per token | **0.00413** J/token | float baseline: 0.00096 | lower | Apple M1 | VERIFIED-LOG; RECHECKED-OK | uor-r4 lut-serving.md:80 (ledger-models.md results) |
| <a id="R-075"></a>R-075 | 2026-10-06 | D20 geometric MQAR · [L-READ-03](ledger.md#L-READ-03) | MQAR accuracy, seed 1 of 3 (others 0.9995, 1.0000) | **0.0073** fraction | C6 control: 0.253 | higher | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 archive/labs/d20-run…/report:13 (ledger-read.md §4) |
| <a id="R-076"></a>R-076 | 2026-10-10 | softmax-free read · [L-READ-09](ledger.md#L-READ-09) rank-weight table | ΔBPB vs softmax read | **0.040** bits/byte | bar: 0.01 | lower | unknown | DOC-CLAIM | uor-r4 labs A/softmax-free-read (ledger-read.md §4) |
| <a id="R-077"></a>R-077 | 2026-10-10 | softmax-free read · [L-READ-09](ledger.md#L-READ-09) Hamming rank | ΔBPB vs softmax read | **0.259** bits/byte | bar: 0.01 | lower | unknown | DOC-CLAIM | uor-r4 labs A/softmax-free-read (ledger-read.md §4) |
| <a id="R-078"></a>R-078 | 2026-10-10 | uor-r4 process · [L-PROCESS-13](ledger.md#L-PROCESS-13) D21 | PRs merged in 8 h without headline movement | **48** count | M1 43/232, M2 8/512 unchanged | lower | — | VERIFIED-CODE; RECHECKED-OK | uor-r4 archive DECISIONS:1055 (D21) (ledger-process.md results) |
| <a id="R-079"></a>R-079 | 2026-10-11 | read binding · [L-READ-07](ledger.md#L-READ-07) | wrong-value reads | **30** of 120 | own ablation: 47 | lower | unknown | DOC-CLAIM | uor-r4 labs A/read-binding (ledger-read.md §4) |
| <a id="R-080"></a>R-080 | 2026-10-11 | geometric stack · [L-GEOMETRY-15](ledger.md#L-GEOMETRY-15) quaternion weights Q256 | validation BPB | **1.4959** bits/byte | dense D152 (equal params): 1.5136 | lower | unknown | DOC-CLAIM; RECHECKED-OK | uor-r4 lab README (quaternion weights) (ledger-geometry.md results) |
| <a id="R-081"></a>R-081 | 2026-10-11 | geometric stack · [L-GEOMETRY-19](ledger.md#L-GEOMETRY-19) icosian single snap, post-hoc | BPB increase vs float quaternion Q256c | **0.141** bits/byte | Q256c: 1.4944 | lower | unknown | DOC-CLAIM; RECHECKED-OK | uor-r4 labs icosian-qat (ledger-geometry.md results) |
| <a id="R-082"></a>R-082 | 2026-10-11 | geometric stack · [L-GEOMETRY-19](ledger.md#L-GEOMETRY-19) icosian single snap, QAT f32 norm | BPB increase vs Q256c | **0.103** bits/byte | Q256c: 1.4944 | lower | unknown | DOC-CLAIM; RECHECKED-OK | uor-r4 labs icosian-qat (2^e norm arm +0.140) (ledger-geometry.md results) |
| <a id="R-083"></a>R-083 | 2026-10-11 | geometric stack · [L-GEOMETRY-19](ledger.md#L-GEOMETRY-19) icosian pair + 2-bit mantissa | validation BPB | **1.5148** bits/byte | dense D152: 1.5136 | lower | unknown | DOC-CLAIM; RECHECKED-OK | uor-r4 labs icosian-mantissa (ledger-geometry.md results) |
| <a id="R-084"></a>R-084 | 2026-10-11 | geometric stack · [L-GEOMETRY-19](ledger.md#L-GEOMETRY-19) activation snap (STE) | BPB increase vs QM2g | **0.0231** bits/byte | QM2g 1.5148 (post-hoc +0.0196): 1.5148 | lower | unknown | DOC-CLAIM; RECHECKED-OK | uor-r4 labs activation-snap (ledger-geometry.md results) |
| <a id="R-085"></a>R-085 | 2026-10-11 | geometric stack · [L-GEOMETRY-28](ledger.md#L-GEOMETRY-28) E8 orbit memory (E8h) | BPB increase vs D256 | **0.033** bits/byte | D256 1.4078; product keys +0.010: 1.4078 | lower | unknown | DOC-CLAIM; RECHECKED-OK | uor-r4 labs e8-orbit-memory (E8a +0.116) (ledger-geometry.md results) |

<a id="results-e9-e11"></a>

## E9–E11 (1 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-071"></a>R-071 | 2026-10 | D11 integer serving · [L-MODELS-12](ledger.md#L-MODELS-12) | throughput after integer kernels (before D80/D81 mul/div) | **3042** tok/s | before: 270 | higher | Apple M1 | VERIFIED-LOG; RECHECKED-OK | uor-r4 pipeline-map.md:400 (ledger-models.md results) |

<a id="results-e10"></a>

## E10 (6 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-086"></a>R-086 | 2026-10-12 | starling read (light distill) · [L-READ-10](ledger.md#L-READ-10) | recall (5/5 seeds) | **0.780** fraction | softmax read at ~69 candidates | higher | unknown | DOC-CLAIM | uor-r4 labs A/starling-* (ledger-read.md §4) |
| <a id="R-087"></a>R-087 | 2026-10-13 | discrete trunk under the rule freeze (K16) · [L-READ-11](ledger.md#L-READ-11) discrete learned doses | DEV top-1, best arm (earlier arm 65) | **463** of 14,287 | M1 bigram T2 (later): 6300 | higher | unknown | DOC-CLAIM | stage2/timeline.md §5 #13 (uor-r4-core-docs; uor-r4-archive) (stage2/timeline.md §5) |
| <a id="R-090"></a>R-090 | 2026-10-18 | uor-r4 process · [L-PROCESS-03](ledger.md#L-PROCESS-03) | results share of weekly records (34/307, 12–18 Oct) | **11** % | week of 5 Oct: 78 | higher | — | VERIFIED-CODE; RECHECKED-OK | uor-r4 docs/research/history.md:119-128 (ledger-process.md results) |
| <a id="R-093"></a>R-093 | 2026-10-25 | prime-zeta codebook P8 · [L-ROUTING-21](ledger.md#L-ROUTING-21) | admitted targets (chance ≈ 120) | **127** count | quota null (mean of 178/184/126): 163 | higher | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 r-prime-zeta-vs-nulls/README.md (random nulls 183/188/96) (ledger-routing.md §6) |
| <a id="R-094"></a>R-094 | 2026-10-25 | prime-zeta P8 · [L-ROUTING-21](ledger.md#L-ROUTING-21) | b/c paired wins vs injective null (first null) | **122** of 295 discordant (122/173) | null wins: 173 | higher | unknown | VERIFIED-LOG | uor-r4 loop claude-112 (ledger-read.md §4) |
| <a id="R-097"></a>R-097 | 2026-10-26 | SpiralCore FBS · [L-ROUTING-24](ledger.md#L-ROUTING-24) learned FBS routing | wins vs frozen random routing | **0** of 8 | frozen random routing: 8 | higher | CPU | DOC-CLAIM | uor-r4 spiralcore-fbs-offline-float-sheet (ledger-routing.md §6) |

<a id="results-e11"></a>

## E11 (10 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-063"></a>R-063 | 2026-10 | M1 admission head · [L-ROUTING-22](ledger.md#L-ROUTING-22) | targets admitted | **1920** count | bar: 1941 | higher | unknown | DOC-CLAIM | uor-r4 docs/mechanisms/admission.md (ledger-routing.md §6) |
| <a id="R-064"></a>R-064 | 2026-10 | exact memory · [L-ROUTING-26](ledger.md#L-ROUTING-26) | exact recall with true address | **80** of 80 | no memory 0/80; sieve 20/80: 0 | higher | unknown | DOC-CLAIM | uor-r4 OMEE GO-FORWARD (ledger-routing.md §6) |
| <a id="R-066"></a>R-066 | 2026-10 | FBS serving · [L-MODELS-12](ledger.md#L-MODELS-12) integer serving | serve throughput after D80/D81 | **4829** tok/s | before (272): 272 | higher | Apple M1 | VERIFIED-LOG | uor-r4 loop claude-163/169/177 (272 → 3,042 → 4,829) (ledger-geometry.md results) |
| <a id="R-072"></a>R-072 | 2026-10 | uor-r4 harness · [L-PROCESS-19](ledger.md#L-PROCESS-19) | planted-fault gates that test capability | **0** of 12 | — | higher | — | VERIFIED-CODE; RECHECKED-OK | uor-r4 docs/harness/gates.json (ledger-process.md results) |
| <a id="R-091"></a>R-091 | 2026-10-22 | FBS trunk · [L-GEOMETRY-14](ledger.md#L-GEOMETRY-14) Hamilton gate | top-1 float/int agreement (upper end of 17–20%) | **20** % | identity gate | higher | unknown | DOC-CLAIM | uor-r4 lab sheet (ledger-geometry.md results) |
| <a id="R-092"></a>R-092 | 2026-10-24 | uor-r4 process · [L-PROCESS-02](ledger.md#L-PROCESS-02) D65 | merged PRs closing no issue in 24 h | **70** count | — | lower | — | VERIFIED-CODE; RECHECKED-OK | uor-r4 DECISIONS D65 (ledger-process.md results) |
| <a id="R-095"></a>R-095 | 2026-10-25 | uor-r4 process · [L-PROCESS-02](ledger.md#L-PROCESS-02) D76 | CI failures that were records gates | **25** of 30 | — | lower | — | VERIFIED-CODE; RECHECKED-OK | uor-r4 DECISIONS D76 (ledger-process.md results) |
| <a id="R-096"></a>R-096 | 2026-10-25 | uor-r4 process · [L-PROCESS-12](ledger.md#L-PROCESS-12) D77 | loop sessions spent on loop/infra items | **125** of 264 | — | lower | — | VERIFIED-CODE; RECHECKED-OK | uor-r4 DECISIONS D77 (ledger-process.md results) |
| <a id="R-098"></a>R-098 | 2026-10-30 | M1 discrete 19-table model · [L-MODELS-13](ledger.md#L-MODELS-13) | DEV top-1 | **49.0** % | bigram: 44.1 | higher | Apple M1 | VERIFIED-LOG | ledger-models row 13 (DEV 7,002/14,287 vs T2 6,300) (ledger-models.md results) |
| <a id="R-099"></a>R-099 | 2026-10-30 | M1 discrete 19-table model · [L-MODELS-13](ledger.md#L-MODELS-13) | decode throughput | **11026** tok/s | — | higher | Apple M1 | VERIFIED-LOG | ledger-models row 13 (10,573 second config) (ledger-models.md results) |

<a id="results-e11-e13"></a>

## E11–E13 (1 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-114"></a>R-114 | 2026-11 | uor-r4 harness · [L-PROCESS-16](ledger.md#L-PROCESS-16) | pre-registration sheets judged FIT (last verdict) | **293** of 313 | PENDING 11, NOT_FIT 8 | n/a | — | VERIFIED-CODE; RECHECKED-DIFFERS | uor-r4 docs/harness/prep/ (Stage 1 said 286) (ledger-process.md results) |

<a id="results-e11-e15"></a>

## E11–E15 (1 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-160"></a>R-160 | 2026-12-07 | uor-r4 loop · [L-PROCESS-12](ledger.md#L-PROCESS-12) | loop run folders (20 Oct – 7 Dec; 131 items) | **1688** count | — | n/a | — | VERIFIED-CODE; RECHECKED-OK | uor-r4 docs/loop/tasks/ (ledger-process.md results) |

<a id="results-e12"></a>

## E12 (9 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-103"></a>R-103 | 2026-11 | one-model line · [L-ROUTING-25](ledger.md#L-ROUTING-25) pair rows | exact answers with pair rows (run A) | **524** of 2,218 | without rows: 423 | higher | unknown | VERIFIED-LOG | uor-r4 loop claude-370/384 (run B 409 → 516) (ledger-routing.md §6) |
| <a id="R-111"></a>R-111 | 2026-11 | FBS trunk / one model · [L-MODELS-14](ledger.md#L-MODELS-14) | complete replies on m2-fresh256 | **0** of 256 | bar: 104 | higher | Apple M1 | VERIFIED-LOG | ledger-models row 14 (ledger-models.md results) |
| <a id="R-112"></a>R-112 | 2026-11 | FBS trunk / one model · [L-MODELS-14](ledger.md#L-MODELS-14) | serve throughput (upper of 4,217–4,504) | **4504** tok/s | — | higher | Apple M1 | VERIFIED-LOG | ledger-models row 14 (ledger-models.md results) |
| <a id="R-123"></a>R-123 | 2026-11-08 | one-model reads · [L-READ-12](ledger.md#L-READ-12) | m2-fresh256 completions | **0** of 256 | bar: 104 | higher | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 loop claude-326 (ledger-read.md §4) |
| <a id="R-124"></a>R-124 | 2026-11-14 | turn memory · [L-READ-13](ledger.md#L-READ-13) | exact replies after removing turn memory (upper end) | **211** of 2,218 | with turn memory (upper end): 441 | higher | unknown | VERIFIED-LOG | session 014aP9Y7y (range 377–441 → 171–211) (ledger-read.md §4) |
| <a id="R-125"></a>R-125 | 2026-11-15 | Flock-g (V2b) · [L-READ-10](ledger.md#L-READ-10) | asked fact selected | **504** of 512 | — | higher | unknown | VERIFIED-LOG | uor-r4 docs/loop/tasks/one-model-end-to-end/claude-386/REPORT.md (ledger-read.md §4) |
| <a id="R-126"></a>R-126 | 2026-11-15 | Flock-g (V2b) · [L-READ-10](ledger.md#L-READ-10) | answer payload ratio R_ask | **0.023** ratio | bar: 0.90 | higher | unknown | VERIFIED-LOG | uor-r4 claude-386 REPORT.md (ledger-read.md §4) |
| <a id="R-129"></a>R-129 | 2026-11-18 | geometric layer training · [L-PROCESS-28](ledger.md#L-PROCESS-28) | training cost per geometric layer | **63** ms | dense 512→512 matmul: 0.3 | lower | CPU | VERIFIED-LOG; RECHECKED-OK | uor-r4 COSTS.md:50 (~200×) (ledger-process.md results) |
| <a id="R-130"></a>R-130 | 2026-11-19 | uor-r4 harness · [L-PROCESS-18](ledger.md#L-PROCESS-18) | lessons with guard: none | **14** of 25 | — | lower | — | VERIFIED-CODE; RECHECKED-DIFFERS | uor-r4 docs/harness/mistakes/ (Stage 1 said 15) (ledger-process.md results) |

<a id="results-e13"></a>

## E13 (18 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-100"></a>R-100 | 2026-11 | R4L zeta ring probe · [L-ROUTING-21](ledger.md#L-ROUTING-21) | routing accuracy, planted, K=500 | **0.988** fraction | bijection: 0.042 | higher | unknown | DOC-CLAIM | R4-Laboratories/uor-r4 commits (r4labs-19) (ledger-routing.md §6) |
| <a id="R-101"></a>R-101 | 2026-11 | R4L zeta ring probe · [L-ROUTING-21](ledger.md#L-ROUTING-21) | routing accuracy, planted, K=8,000 | **0.725** fraction | bijection: 0.004 | higher | unknown | DOC-CLAIM | R4-Laboratories/uor-r4 commits (r4labs-19) (ledger-routing.md §6) |
| <a id="R-102"></a>R-102 | 2026-11 | probe readout · [L-ROUTING-23](ledger.md#L-ROUTING-23) probe addressing | served top-1 | **17.2** % | dense readout: 18.1 | higher | unknown | DOC-CLAIM | uor-r4-labs-03; r4labs-21 (recall 93.1%, 2,560 vs 8,192 comparisons) (ledger-routing.md §6) |
| <a id="R-104"></a>R-104 | 2026-11 | R4L slot memory · [L-READ-15](ledger.md#L-READ-15) | held-out recombination, learned vocab | **0** of 40 | formed slots 40/40: 40 | higher | unknown | DOC-CLAIM | R4-Laboratories 78129b8c4 (ledger-routing.md §6) |
| <a id="R-105"></a>R-105 | 2026-11 | reader A · [L-READ-16](ledger.md#L-READ-16) | M2 completions (token-id keyed reader) | **512** of 512 | bar | higher | unknown | DOC-CLAIM | uor-r4 milestones.json (not a model read) (ledger-read.md §4) |
| <a id="R-108"></a>R-108 | 2026-11 | OMEE · [L-GEOMETRY-12](ledger.md#L-GEOMETRY-12) SH mixer vs Walsh | validation cross-entropy, SH | **6.2706** bits/token | Walsh 6.3470 / 6.3230; control 6.5309: 6.3230 | lower | unknown | DOC-CLAIM | R4-Laboratories (r4labs-18) (ledger-geometry.md results) |
| <a id="R-109"></a>R-109 | 2026-11 | 44M ternary core · [L-MODELS-21](ledger.md#L-MODELS-21) | validation cross-entropy | **5.4984** bits/token | sheet core: 5.6238 | lower | unknown | DOC-CLAIM | uor-r4 OMEE (top-1 349/2,033 vs 330) (ledger-geometry.md results) |
| <a id="R-110"></a>R-110 | 2026-11 | R4L ternary popcount readout · [L-GEOMETRY-30](ledger.md#L-GEOMETRY-30) | served cross-entropy | **8.6591** bits/token | fp32 readout: 5.9155 | lower | unknown | DOC-CLAIM | R4-Laboratories 88c5e8c99 (served↔dense agreement 6% vs 96%) (ledger-geometry.md results) |
| <a id="R-127"></a>R-127 | 2026-11-16 | UORR4V13 Qwen3 recompile · [L-MODELS-17](ledger.md#L-MODELS-17) | top-1 parity on 12 prompts (OVERHAUL says 91.67%) | **100** % | float teacher: 100 | higher | unknown | VERIFIED-LOG; RECHECKED-OK | lexlean-r4@fee82f8a receipt JSON (KL 0.027825) (ledger-models.md results) |
| <a id="R-128"></a>R-128 | 2026-11-16 | D87 donor corpus · [L-PROCESS-27](ledger.md#L-PROCESS-27) | corpus cost (API \$617 + pods \$237) | **854** USD | projected on pods: 1270 | lower | Runpod + DeepSeek API | VERIFIED-LOG; RECHECKED-DIFFERS | uor-r4 loop claude-400 REPORT:50 (Stage 1 said ~\$617) (ledger-process.md results) |
| <a id="R-131"></a>R-131 | 2026-11-22 | D90 Studio LoRA · [L-PROCESS-27](ledger.md#L-PROCESS-27) | training spend vs \$3.00 cap | **2.7427** USD | cap: 3.00 | lower | cloud GPU | VERIFIED-CODE | uor-r4 D90/D91 (ledger-process.md results) |
| <a id="R-132"></a>R-132 | 2026-11-26 | OMEE · [L-GEOMETRY-12](ledger.md#L-GEOMETRY-12) causal dyadic SH mixer | validation cross-entropy | **5.917** bits/token | control 6.103; box 5.948: 6.103 | lower | unknown | DOC-CLAIM | uor-r4 ARM-E (OMEE) (ledger-geometry.md results) |
| <a id="R-133"></a>R-133 | 2026-11-27 | C4 matched comparator · [L-PROCESS-11](ledger.md#L-PROCESS-11) | rank-code gap at start | **1.842** bits/token | matched transformer 4.4285: 0 | lower | GPU | VERIFIED-LOG; RECHECKED-OK | uor-r4 BLOCKERS-2026-11-27.md (6.2706 − 4.4285) (ledger-process.md results) |
| <a id="R-134"></a>R-134 | 2026-11-27 | C4 matched comparator · [L-PROCESS-11](ledger.md#L-PROCESS-11) | rank-code gap after LR sweep | **1.706** bits/token | matched transformer: 0 | lower | GPU | VERIFIED-LOG; RECHECKED-OK | uor-r4 BLOCKERS-2026-11-27.md (ledger-process.md results) |
| <a id="R-135"></a>R-135 | 2026-11-27 | C4 matched comparator · [L-PROCESS-21](ledger.md#L-PROCESS-21) 8-rival cap | bits recovered lifting rival cap 8 → 256 | **1.07** bits/token | — | higher | GPU | VERIFIED-LOG; RECHECKED-OK | uor-r4 BLOCKERS:516 (ledger-process.md results) |
| <a id="R-136"></a>R-136 | 2026-11-28 | matched geometric stack · [L-MODELS-20](ledger.md#L-MODELS-20) | validation cross-entropy | **4.7028** bits/token | matched transformer: 4.4106 | lower | GPU | VERIFIED-LOG; RECHECKED-OK | uor-r4 JOURNAL.md:44 (gap 0.292; 22 Nov gap 2.80) (ledger-models.md results) |
| <a id="R-137"></a>R-137 | 2026-11-28 | matched geometric stack · [L-MODELS-20](ledger.md#L-MODELS-20) | training speed relative to transformer | **31** × slower | matched transformer: 1 | lower | GPU | VERIFIED-LOG | ledger-models row 20 (ledger-models.md results) |
| <a id="R-138"></a>R-138 | 2026-11-28 | C4 matched comparator · [L-PROCESS-11](ledger.md#L-PROCESS-11) | rank-code gap, final (cosine, 2 seeds) | **0.292** bits/token | matched transformer 4.4106: 0 | lower | GPU | VERIFIED-LOG; RECHECKED-OK | uor-r4 BLOCKERS-2026-11-27.md (linear 0.347; equal budget 0.248–0.271) (ledger-process.md results) |

<a id="results-e13-e15"></a>

## E13–E15 (1 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-146"></a>R-146 | 2026-12 | count model (modified KN, order 10) · [L-MODELS-23](ledger.md#L-MODELS-23) | BPB | **1.418** bits/byte | bar: 1.1345 | lower | CPU | VERIFIED-LOG | ledger-models row 23 (ledger-models.md results) |

<a id="results-e14"></a>

## E14 (11 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-106"></a>R-106 | 2026-11 | Butterfly V4 · [L-READ-19](ledger.md#L-READ-19) NCQ audit | non-zero WQ/WK gradient coordinates | **0** of 22,528 | — | higher | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 ARCHITECTURE-GAP-ANALYSIS.md:46 (loss moves 0/72) (ledger-read.md §4) |
| <a id="R-107"></a>R-107 | 2026-11 | first-reply-token probe · [L-READ-12](ledger.md#L-READ-12) | first token copies asked fact | **85** of 256 | other fact 82; neither 89: 82 | higher | M1 laptop | VERIFIED-LOG; RECHECKED-OK | uor-r4 loop claude-466 (ledger-read.md §4) |
| <a id="R-139"></a>R-139 | 2026-11-29 | Butterfly V4 arms · [L-PROCESS-27](ledger.md#L-PROCESS-27) | cost of claude-448 arms (51 pod-h, 0 correct replies) | **108.59** USD | — | lower | Runpod | VERIFIED-LOG | s2-nov-dec (ledger-process.md results) |
| <a id="R-140"></a>R-140 | 2026-11-30 | Gate 0c pointer copy · [L-READ-18](ledger.md#L-READ-18) | novel facts copied | **59** of 64 | no-KV: 0 | higher | M1 laptop | VERIFIED-LOG | uor-r4 loop claude-459 (ledger-read.md §4) |
| <a id="R-141"></a>R-141 | 2026-11-30 | Gate 0 KV read · [L-PROCESS-06](ledger.md#L-PROCESS-06) | Gate 0 no-KV control correct (kv also 20/20) | **20** of 20 | rule: nokv < 20: 19 | lower (control must fail) | M1 laptop | VERIFIED-LOG; RECHECKED-OK | uor-r4 loop claude-457 (ledger-process.md results) |
| <a id="R-144"></a>R-144 | 2026-12 | Butterfly V4 · [L-MODELS-22](ledger.md#L-MODELS-22) | validation BPB (> 2.00) | **2.00** bits/byte | bar: 1.60 | lower | wick | VERIFIED-LOG | ledger-models row 22 (lower bound reported) (ledger-models.md results) |
| <a id="R-145"></a>R-145 | 2026-12 | Butterfly V4 · [L-MODELS-22](ledger.md#L-MODELS-22) | serve throughput, 1 core | **1498** tok/s | — | higher | wick 1 core (M1 1 core 2,322) | VERIFIED-LOG | ledger-models row 22 (ledger-models.md results) |
| <a id="R-147"></a>R-147 | 2026-12-01 | D94 KV read · [L-READ-18](ledger.md#L-READ-18) | sealed pairs correct, first sealed panel | **51** of 128 | bar 52; dev panel 105: 52 | higher | M1 laptop | VERIFIED-LOG; RECHECKED-OK | uor-r4 loop claude-469 (later sealed: 15, 22, 7, 21 in claude-473/476/478/484) (ledger-read.md §4) |
| <a id="R-150"></a>R-150 | 2026-12-03 | Path A · [L-READ-20](ledger.md#L-READ-20) | h_last probe accuracy | **624** ‰ | gate 800‰; permutation max 501‰: 800 | higher | unknown | VERIFIED-LOG; RECHECKED-OK | uor-r4 loop claude-488 (639/1,024) (ledger-read.md §4) |
| <a id="R-151"></a>R-151 | 2026-12-04 | D94 KV read · [L-READ-18](ledger.md#L-READ-18) | sealed pairs correct, last sealed panel | **21** of 128 | bar: 52 | higher | M1 laptop | VERIFIED-LOG; RECHECKED-OK | uor-r4 loop claude-484 (ledger-read.md §4) |
| <a id="R-152"></a>R-152 | 2026-12-04 | M2 · [L-PROCESS-10](ledger.md#L-PROCESS-10) | milestones.json M2 headline | **512** of 512 | registered blind bar 52/128; blind best 51/128: 52 | higher | — | VERIFIED-CODE; RECHECKED-OK | uor-r4 POSTMORTEM-M2:25 (ledger-process.md results) |

<a id="results-e15"></a>

## E15 (6 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-154"></a>R-154 | 2026-12-06 | context rows · [L-READ-21](ledger.md#L-READ-21) row trunk | BPB gap, V4 vs two-token count table | **0.031** bits/byte | two-token table: 0 | lower | unknown | VERIFIED-LOG | uor-r4 loop claude-506 (ledger-read.md §4) |
| <a id="R-155"></a>R-155 | 2026-12-06 | uor-r4 formal · [L-PROCESS-22](ledger.md#L-PROCESS-22) | Lean lines in formal/ + formal-mathlib/ (9 files, no sorry) | **725** lines | — | n/a | — | VERIFIED-CODE; RECHECKED-OK | uor-r4 formal/README.md (ledger-process.md results) |
| <a id="R-156"></a>R-156 | 2026-12-07 | D97 MatMul-free LM · [L-MODELS-24](ledger.md#L-MODELS-24) UORTRN01 server | integer serve throughput (upper end of 1,014–1,094) | **1094** tok/s | — | higher | unknown | VERIFIED-LOG | uor-r4 loop claude-534 (ledger-geometry.md results) |
| <a id="R-157"></a>R-157 | 2026-12-07 | D97 MatMul-free LM · [L-MODELS-24](ledger.md#L-MODELS-24) | chat prompts answered correctly | **0** of 8 | float trainer greedy match 2/10, 3/16 | higher | unknown | VERIFIED-LOG | uor-r4 loop claude-534 (ledger-geometry.md results) |
| <a id="R-158"></a>R-158 | 2026-12-07 | D97 MatMul-free LM · [L-MODELS-24](ledger.md#L-MODELS-24) | next-token top-1 (TinyStories) | **61.27** % | — | higher | GPU train / Ryzen 9950X serve | VERIFIED-LOG | ledger-models row 24 (claude-534) (ledger-models.md results) |
| <a id="R-159"></a>R-159 | 2026-12-07 | D97 MatMul-free LM · [L-MODELS-24](ledger.md#L-MODELS-24) | per-token train/serve agreement (low end 217–254) | **217** of 256 | — | higher | Ryzen 9950X | VERIFIED-LOG | ledger-models row 24 (ledger-models.md results) |

<a id="results-e16"></a>

## E16 (6 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-161"></a>R-161 | 2026-12-08 | Hopf-MoE 403M · [L-MODELS-25](ledger.md#L-MODELS-25) | cross-entropy at step 2 | **10.89** nats/token | ln 49,152 (uniform): 10.80 | lower | GPU | DOC-CLAIM | uor-r4 PARITY-SPEC (ledger-routing.md §6) |
| <a id="R-162"></a>R-162 | 2026-12-08 | claude-536 Hopf weight code · [L-GEOMETRY-21](ledger.md#L-GEOMETRY-21) Hopf-coordinate grid | MSE per dim at 2 bits/dim (upper end 0.135) | **0.132** MSE/dim | scalar Lloyd–Max: 0.1175 | lower | CPU | VERIFIED-LOG; RECHECKED-OK | uor-r4 commit c5a643d8f (ledger-geometry.md results) |
| <a id="R-163"></a>R-163 | 2026-12-08 | Qwen3.6-35B-A3B ternary · [L-MODELS-26](ledger.md#L-MODELS-26) | G0 error metric (second value 0.544) | **0.517** fraction | bar: 0.05 | lower | GPU | VERIFIED-LOG | uor-r4 commit 82fb0e5a4 (claude-536) (ledger-geometry.md results) |
| <a id="R-164"></a>R-164 | 2026-12-08 | Hopf-MoE 403M · [L-MODELS-25](ledger.md#L-MODELS-25) | training throughput (upper of 4,050–4,180) | **4180** tok/s | — | higher | GPU | VERIFIED-LOG | ledger-models row 25 (ledger-models.md results) |
| <a id="R-166"></a>R-166 | 2026-12-11 | Gemma-4 E4B ternary QAT · [L-MODELS-27](ledger.md#L-MODELS-27) | training loss at step 8,000 | **2.15** nats/token | — | lower | GPU (wick) | VERIFIED-LOG | R4 session (SNR 5.59 dB; probes 4/6; KL 6/8) (ledger-geometry.md results) |
| <a id="R-167"></a>R-167 | 2026-12-11 | Gemma-4 E4B ternary QAT · [L-MODELS-27](ledger.md#L-MODELS-27) | export SNR | **5.59** dB | — | higher | GPU (wick) | VERIFIED-LOG | R4 session (probes 6/8) (ledger-models.md results) |

<a id="results-e17"></a>

## E17 (12 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-142"></a>R-142 | 2026-12 | R4 UORL · [L-ROUTING-27](ledger.md#L-ROUTING-27) H4 icosian router | experts alive | **118.2** of 120 | — | higher | RTX GPU (wick) | VERIFIED-LOG | R4 XRAY logs (range 118.2–120) (ledger-routing.md §6) |
| <a id="R-143"></a>R-143 | 2026-12 | R4 UORL · [L-READ-24](ledger.md#L-READ-24) Clifford object store | Rung 1 recall to 4,096 tokens | **100** % | store off: 0 | higher | RTX GPU (wick) | VERIFIED-LOG | R4 gate logs (ledger-routing.md §6) |
| <a id="R-168"></a>R-168 | 2026-12-11 | R4 UORL v12 · [L-MODELS-28](ledger.md#L-MODELS-28) | validation BPB (slice256m) | **2.412** bits/byte | bigram: 2.769 | lower | RTX GPU (wick) | VERIFIED-LOG | R4 gate logs (top-1 30.0% vs 20.3%) (ledger-models.md results) |
| <a id="R-170"></a>R-170 | 2026-12-12 | R4 hmem v7 · [L-READ-23](ledger.md#L-READ-23) | max \|M\| observed (bound 8,192) | **6446** int units | clamp: 16384 | n/a (arithmetic) | RTX GPU (wick) | VERIFIED-LOG; RECHECKED-OK | R4 model.rs:1050 + session log (range 5,429–6,446) (ledger-read.md §4) |
| <a id="R-171"></a>R-171 | 2026-12-12 | R4 UORL v14 · [L-MODELS-28](ledger.md#L-MODELS-28) | validation BPB (98.3 M tokens) | **2.104** bits/byte | — | lower | RTX GPU (wick) | VERIFIED-LOG | R4 gate logs (top-1 36.68%) (ledger-models.md results) |
| <a id="R-172"></a>R-172 | 2026-12-12 | R4 UORL v18.1 · [L-MODELS-28](ledger.md#L-MODELS-28) | validation BPB, clean_direct | **2.160** bits/byte | bigram (unigram 4.710): 3.117 | lower | RTX GPU (wick) | VERIFIED-LOG | R4 gate logs (ledger-models.md results) |
| <a id="R-173"></a>R-173 | 2026-12-12 | R4 UORL v18.1 · [L-MODELS-28](ledger.md#L-MODELS-28) | next-token top-1, clean_direct | **42.35** % | bigram: 21.01 | higher | RTX GPU (wick) | VERIFIED-LOG | R4 gate logs (ledger-models.md results) |
| <a id="R-174"></a>R-174 | 2026-12-12 | R4 UORL v19 (6m tier) · [L-MODELS-28](ledger.md#L-MODELS-28) | validation BPB at step 1,000 | **2.629** bits/byte | — | lower | RTX GPU (wick) | VERIFIED-LOG | R4 session (ledger-models.md results) |
| <a id="R-175"></a>R-175 | 2026-12-12 | R4 UORL 1.5m · [L-MODELS-28](ledger.md#L-MODELS-28) | serve throughput, 1 thread (v18.1, upper of 10.4–10.7k) | **10700** tok/s | — | higher | Ryzen 9950X 1T (32T 147–174k) | VERIFIED-LOG | R4 session (ledger-models.md results) |
| <a id="R-176"></a>R-176 | 2026-12-12 | R4 UORL v14 1.5m · [L-MODELS-28](ledger.md#L-MODELS-28) | serve throughput, 1 thread | **3984** tok/s | — | higher | Apple M1 1T (8T 18,270) | VERIFIED-LOG | R4 session (ledger-models.md results) |
| <a id="R-177"></a>R-177 | 2026-12-12 | R4 UORL · [L-MODELS-28](ledger.md#L-MODELS-28) | uniform NLL check ln 4096 | **8.318** nats/token | — | n/a | computed | RECHECKED (arithmetic); RECHECKED-OK | ledger-models L-28 re-derivation (bytes/token 2.083 / 2.286 / 1.857) (ledger-models.md results) |
| <a id="R-179"></a>R-179 | 2026-12-13 | R4 v8 rotor (simulation) · [L-GEOMETRY-08](ledger.md#L-GEOMETRY-08) | \|q\| drift after 16,384 tokens (1.01–1.04 at 1,024) | **1.40** norm | unit norm: 1.00 | lower | scripted simulation | RECHECKED (sim); RECHECKED-OK | stage3 geom5.py (ledger-geometry.md results) |

<a id="results-uor-track"></a>

## UOR track (13 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-002"></a>R-002 | 2026 | uor-matmul · [L-ECOSYSTEM-10](ledger.md#L-ECOSYSTEM-10) tabulated codebook GEMV | throughput m=1 | **8.4** Gmac/s | own AVX2 on decoded weights: 1.1 | higher | x86 AVX2 | DOC-CLAIM | uor-matmul benchmark-reports (ledger-geometry.md results) |
| <a id="R-032"></a>R-032 | 2026-08 | uor-matmul · [L-ECOSYSTEM-09](ledger.md#L-ECOSYSTEM-09) exact i8 GEMM | throughput, n=1024 | **37.7** Gmac/s | matrixmultiply f32: 43.3 | higher | x86 | DOC-CLAIM | uor-matmul README (ledger-ecosystem.md §5) |
| <a id="R-073"></a>R-073 | 2026-10 | UOROBJ01 object store · [L-ECOSYSTEM-25](ledger.md#L-ECOSYSTEM-25) | cross-machine range verify time (20 checks, 4,425 B) | **0.6** s | — | lower | two machines | DOC-CLAIM | SpiralCore / uor-r4 object-store PROTOCOL.md (ledger-ecosystem.md §5) |
| <a id="R-074"></a>R-074 | 2026-10 | UOR Atlas (LexLean) · [L-ECOSYSTEM-15](ledger.md#L-ECOSYSTEM-15) | \|Aut\| of the Atlas structure (stabiliser 4,608) | **348364800** count | — | n/a | — | VERIFIED-CODE; RECHECKED-OK | lexlean uor-atlas Lean sources (ledger-ecosystem.md §5) |
| <a id="R-088"></a>R-088 | 2026-10-14 | certified MNIST CNN · [L-ECOSYSTEM-17](ledger.md#L-ECOSYSTEM-17) | class agreement | **10000** of 10,000 | — | higher | CPU | DOC-CLAIM | UOR mnist README, evidence/ (ledger-ecosystem.md §5) |
| <a id="R-089"></a>R-089 | 2026-10-14 | certified MNIST CNN · [L-ECOSYSTEM-17](ledger.md#L-ECOSYSTEM-17) | inference latency per image | **8.7** ms | ORT int8: 0.066 | lower | CPU | DOC-CLAIM | UOR mnist README (≈132× slower) (ledger-ecosystem.md §5) |
| <a id="R-116"></a>R-116 | 2026-11 | PrismPM generated code · [L-ECOSYSTEM-14](ledger.md#L-ECOSYSTEM-14) | int8 dot throughput | **0.6** Gmac/s | hand SIMD128: 15 | higher | wasm | DOC-CLAIM | prismpm #632 proposal (ledger-ecosystem.md §5) |
| <a id="R-117"></a>R-117 | 2026-11 | vTensor · [L-ECOSYSTEM-20](ledger.md#L-ECOSYSTEM-20) | GGML factory parity cases passed | **27755** of 27,755 | GGML CPU | higher | CPU | DOC-CLAIM | afflom vTensor README (receipts) (ledger-ecosystem.md §5) |
| <a id="R-118"></a>R-118 | 2026-11 | vRAM · [L-ECOSYSTEM-21](ledger.md#L-ECOSYSTEM-21) | memory for 128.51 MiB pseudorandom pages | **129.77** MiB | ordinary RAM: 128.51 | lower | browser | DOC-CLAIM | afflom vRAM README:136-141 (ledger-ecosystem.md §5) |
| <a id="R-119"></a>R-119 | 2026-11 | vRAM · [L-ECOSYSTEM-21](ledger.md#L-ECOSYSTEM-21) | page restore time, word kernel | **0.22** µs/page | coded_gemm path: 33.72 | lower | browser | DOC-CLAIM | afflom vRAM OPTIMIZER.md:43 (ledger-ecosystem.md §5) |
| <a id="R-120"></a>R-120 | 2026-11 | Stitch · [L-ECOSYSTEM-22](ledger.md#L-ECOSYSTEM-22) 2-of-3 XOR parity | objects surviving at 1.5× storage (simulation) | **24** of 24 | mirror R=3: 0 | higher | simulation | DOC-CLAIM (simulation) | stitch legacy-benchmarks.md (ledger-ecosystem.md §5) |
| <a id="R-165"></a>R-165 | 2026-12-10 | uor-addr · [L-PROCESS-25](ledger.md#L-PROCESS-25) | Lean theorems (1 axiom; lake build fails in 2 files) | **69** count | — | n/a | — | VERIFIED-CODE; RECHECKED-OK | uor-addr VERIFICATION.md:253-256 (ledger-process.md results) |
| <a id="R-169"></a>R-169 | 2026-12-11 | uor-matmul · [L-ECOSYSTEM-13](ledger.md#L-ECOSYSTEM-13) | ledger rows marked some-true (3 open, 0 build; UorMatMul.lean absent) | **21** of 24 | — | n/a | — | VERIFIED-CODE; RECHECKED-OK | uor-matmul model/ledger.toml (ledger-process.md results) |

<a id="results-hologram-track"></a>

## Hologram track (3 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-023"></a>R-023 | 2026-07 | hologram-compute · [L-ECOSYSTEM-26](ledger.md#L-ECOSYSTEM-26) cross-ISA numerics | i8/i4/e8cb result hash identical on AVX2/NEON/wasm (f32 differs) | **1** boolean | f32 FMA vs no-FMA: 0 | higher | AVX2 / NEON / wasm | VERIFIED-CODE | hologram-compute numerics/w8a8.md (ledger-ecosystem.md §5) |
| <a id="R-024"></a>R-024 | 2026-07-09 | hologram-compute e8cb kernel · [L-GEOMETRY-26](ledger.md#L-GEOMETRY-26) | speed vs i8 kernel (native, DRAM-bound) | **2.16** × faster | i8 kernel: 1 | higher | native CPU (wasm 1.39×) | DOC-CLAIM | hologram-compute commit b3bd4394 (ledger-geometry.md results) |
| <a id="R-153"></a>R-153 | 2026-12-05 | Hologram wllama · [L-ROUTING-31](ledger.md#L-ROUTING-31) κ-kept KV state | first-token latency | **1.29** s | cold prefill: 59.3 | lower | browser (Chromium) | VERIFIED-LOG | Hologram Q-COMPUTE.md (46×; Firefox 29×) (ledger-ecosystem.md §5) |

<a id="results-lexlean-track"></a>

## LexLean track (4 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-113"></a>R-113 | 2026-11 | GLLM v9–v11 · [L-MODELS-16](ledger.md#L-MODELS-16) | exact-token match on own templates | **98** % | — | higher | unknown | DOC-CLAIM | ledger-models row 16 (gibberish on real prompts) (ledger-models.md results) |
| <a id="R-115"></a>R-115 | 2026-11 | lexlean-r4 BLAKE3-in-Lean · [L-ECOSYSTEM-14](ledger.md#L-ECOSYSTEM-14) | BLAKE3 test vectors passed in the Lean kernel | **18** of 35 | conformance listing: 35 | higher | CPU | VERIFIED-LOG | lexlean-r4 docs/BLAKE3.md (1,025-byte case 89.92 s) (ledger-ecosystem.md §5) |
| <a id="R-148"></a>R-148 | 2026-12-02 | LexLean controls · [L-PROCESS-23](ledger.md#L-PROCESS-23) | controls closed by rfl or decide (15,040 rfl + 392 decide) | **15432** of 15,432 parsed (1 parametrised) | — | n/a | — | VERIFIED-CODE; RECHECKED-OK | lexlean tests/lexlean (parse script) (ledger-process.md results) |
| <a id="R-149"></a>R-149 | 2026-12-02 | lexlean-r4 engine · [L-PROCESS-30](ledger.md#L-PROCESS-30) | frontier claims proved by rfl | **377** of 378 | — | n/a | — | VERIFIED-CODE; RECHECKED-OK | lexlean-r4 frontier.toml (619 engine commits) (ledger-process.md results) |

<a id="results-spiralcore-track"></a>

## SpiralCore track (2 results)

| id | date | model line · mechanism | metric | value | baseline | better | hardware | evidence | source |
|---|---|---|---|---|---|---|---|---|---|
| <a id="R-121"></a>R-121 | 2026-11 | SpiralCore on tinylabs MVM · [L-ECOSYSTEM-25](ledger.md#L-ECOSYSTEM-25) durable mailbox | median transfer time (2,049 transfers) | **1.764** s | — | lower | MVM network | VERIFIED-LOG | SpiralCore checkpoint JSON (ledger-ecosystem.md §5) |
| <a id="R-122"></a>R-122 | 2026-11-02 | SpiralCore transfer · [L-ECOSYSTEM-25](ledger.md#L-ECOSYSTEM-25) Combined codec | compressed size, shaped corpus | **33.9** MB | zstd: 58.1 | lower | CPU | VERIFIED-LOG | SpiralCore cpu-conscious-results (31.0 s vs 49.9 s) (ledger-ecosystem.md §5) |

