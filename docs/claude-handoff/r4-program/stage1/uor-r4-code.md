# Stage 1 — uor-r4-code: UOR-Foundation/uor-r4 code (crates, xtask, src-tauri, web, tools, scripts, tests, third_party, data)

Status: COMPLETE (13 Dec 2026).

## 1. Scope and method
- Repo: UOR-Foundation/uor-r4, working tree at `55cbc3b24` (main, 2026-12-12 17:03Z, PR #4642). Cited as `uor-r4@55cbc3b2 <path>:<line>`.
- Slice: `crates/` (36 crate dirs), `xtask/`, `src-tauri/`, `web/` (summarised), `tools/`, `scripts/`, `tests/`, `third_party/`, root `Cargo.toml`, `data/`. `docs/` not re-read except crate READMEs (other groups).
- Method: read-only. Per-crate line and `#[test]` counts by script (grep of `#[test]`/`#[tokio::test]`, includes tests in src/ and tests/); read every crate README in the slice; traced each named mechanism into source with grep + targeted reads; dependency graph from each crate's Cargo.toml path deps. No code built or run.
- Test counts below are `#[test]`/`#[tokio::test]` attribute counts per crate directory (static; not a pass count). Nothing was run, so "tested" means "has tests", not "tests pass".
- Reading depth: crate READMEs in slice read (fully or the parts on mechanisms); Rust read at the cited ranges; ~1.9 M lines of Rust were NOT read line by line (see Coverage).

## 1a. Workspace and crate inventory (root `Cargo.toml`)

Workspace members: 37 (35 crates incl. 2 nested runtime crates under `uor-r4-discrete/`, plus `xtask`, `tools/lab-runner`). Default members (what a bare `cargo build` builds) are only the *historical* R4G1/router line: `uor-r4-wasm-router, uor-r4-core, uor-r4-graph-format, uor-r4-router, uor-r4-proof-model, uor-r4-graph-runtime` (`Cargo.toml:41-48`).
Excluded: `uor-r4-ste-train` (D97 trainer), `uor-r4-hopf-train` (Hopf-MoE trainer), `src-tauri`, all vendored `third_party/*`, `graph-format/fuzz`, a docs lab instrument, `web/studio/foundry/studio/core` (`Cargo.toml:49`). `crates/uor-r4-model-source` is in neither list (orphan; its `uor-matmul` dep removed by D29 "legacy-crate repair", comment `Cargo.toml:77-80`).
`[patch.crates-io]` pins `uor-foundation`/`-sdk` to UOR-Framework git rev `51c01382` so that `uor-addr`/`uor-prism` and r4 share one type identity for `verify_trace` (#618); vendors candle-core/nn/kernels 0.9.2, cudarc 0.19.10, float8 0.6.1, arrayref 0.3.9 (#868, yanked upstream; vendored so cargo-deny clears and κ/CID bytes stay identical).

Crate dirs as library builds are *facades*: since D29 (13 Oct) `uor-r4-core`'s lib is `src/native_support.rs` (`Cargo.toml:8-9`) and `uor-r4-integer`'s lib is `src/native_geometry.rs` (`Cargo.toml:9-10`); the historical executors compile only under explicit features (`integer-runtime` for core; `serving-wasm` for integer, which `include!`s `serving_root.rs`, `native_geometry.rs:21-22`). `historical-runtime` is a `compile_error!` (`native_geometry.rs:9-12`). So "in workspace" ≠ "compiled by default": most model code compiles only under feature flags.

| Crate | WS | Rust LoC | #[test] | Role (verified) |
|---|---|---:|---:|---|
| uor-r4-core | IN (default) | 438,106 | 1,802 | facade lib `native_support.rs`: `answer_oracle, harmonic_mix, octonion, prime_read, sh_mix, prime_route_attention, spiralcore_operator, zeta_zeros` + (feature `integer-runtime`) `native_geometric` {hopf_metric, learner, vsa} and `transformerless`; huge preserved-but-uncompiled historical tree (TLA3–7, R4G1 converter, HELM-D, DCGA, GGDR, Furey modules) |
| uor-r4-training | IN | 404,820 | 1,799 | offline autodiff/eval; geometric_stack (float), stack_export → `UORLUT01 lut-stack`, E8 codecs (B3), e8_memory, spiralcore_fbs, ngram `R4KN5` |
| uor-r4-integer | IN | 171,498 | 1,222 | D11 integer serving: `uor-chat` (5,397-line CLI), `loopback.rs`/`openai.rs` OpenAI server, `discrete_d11` (M1), `stack/` (lut-stack engine, icosian snap), `butterfly_v4_chat`, WASM exports, session codecs `UR4SESS1/2/3` |
| uor-r4-discrete (+count-runtime, reader-runtime) | IN | 122,685 | 729 | M1 discrete learner + CUDA, kn_ceiling count models (`UORKNC01/02`, `UORS3T01`, `UORS4P01`…), prime_zeta |
| uor-r4-cpu-train | IN | 102,393 | 721 | CPU trainers (D84) writing `UORLUT01`, discrete_route, served_forward |
| uor-r4-wasm-router | IN (default) | 95,345 | 502 | historical WASM router + `server.rs` `/v1/chat/completions` |
| uor-r4-harness | IN | 94,226 | 1,196 | multi-lab loop harness (ratchets, status, GitHub cards) |
| uor-r4-float-train | IN | 86,580 | 730 | D37 float training (candle) of FBS geometric stack; `train-in-space`; harmonic_mix/SH mix; e8_address |
| uor-r4-graph-certify / -compiler / -cli / -format / -runtime | IN | 47k/40k/23k/16k/7k | 255/329/157/197/53 | R4G1 teacher-compiled graph artifact line (Phase A) |
| uor-r4-api / -workbench / -proof-model | IN | 45k/10k/2k | 255/65/28 | API over R4G1 line |
| uor-r4-native-vector | IN | 33,080 | 252 | Q31 native state (D85); Butterfly V1/V3/V4 (`UORBFY01/03/04`), kvread, attn, lookback, context/session rows |
| uor-r4-model-source | **orphan** | 31,872 | 222 | teacher oracles (HF llama adapters), exact_probe |
| uor-r4-mvm | IN | 24,563 | 29 | RV64IMAC emulator (`UORMVM01`, `UORCOW01`) |
| uor-r4-object-store | IN | 18,864 | 138 | exact byte-object store `UOROBJ01`, `UORBND01`, `UORMEM01` |
| uor-r4-router | IN (default) | 10,305 | 43 | geometric router w/ uor-foundation(-sdk), uor-addr |
| uor-r4-tokenizer | IN | 5,167 | 27 | byte-level BPE + dialogue protocols |
| uor-r4-hopf-train | **EXCL** | 3,952 (+CUDA) | 15 | Rust/CUDA port of Casey's `train_uor_r4_gpu.py` Hopf-MoE; exports UOR4 v2 `.uor-r4.bin` |
| uor-r4-studio-agent | IN | 3,073 | 23 | Studio agent event schema |
| repo-model / repo-conformance | IN | 2,929/849 | 23/43 | BDD conformance |
| uor-r4-lut | IN | 1,585 | 7 | D10 frozen LUT comparator (UOR-PATCH vendored) |
| uor-r4-ste-train | **EXCL** | 1,181 | 3 | D97 float-STE MatMul-free LM trainer (candle) |
| uor-r4-naf / -recon-dag / -claim-wording / -pod-provider / -vision / -simd / -source-interface | IN | 1.1k/1.0k/0.5k/0.9k/1.0k/1.1k/0.4k | 6/13/13/8/9/7/0 | NAF interchange, recon DAG, claim-wording lint, Vast.ai adapter, image patches `R4IMG001`, AVX2/NEON 4-bit GEMV, source traits |
| uor-r4-ternary-serve | IN | 451 | 3 | D97 integer server `UORTRN01` (AND+popcount bit planes) |
| xtask / tools/lab-runner | IN | — | — | repo tasks (depends on harness, integer); lab runner |

### Crate dependency graph (path/git deps; `d*`=target-specific; dev-deps marked)
```
uor-r4-tokenizer, -source-interface, -native-vector, -vision, -simd, -lut, -mvm, -naf, -recon-dag,
-claim-wording, -studio-agent, -pod-provider, -ternary-serve, repo-model, count-runtime, reader-runtime : leaves
uor-r4-integer      -> tokenizer, native-vector?, vision?, count-runtime?, reader-runtime?   (? = optional, via features)
uor-r4-core         -> tokenizer, source-interface, uor-addr(vendored 0.2.0), integer? (feature integer-runtime)
uor-r4-router       -> core, uor-addr, uor-foundation(git), uor-foundation-sdk(git)
uor-r4-graph-format -> uor-addr(git)
uor-r4-graph-compiler -> core, graph-format, router
uor-r4-graph-runtime  -> core, graph-compiler, graph-format
uor-r4-graph-certify  -> core, graph-compiler, graph-format, graph-runtime
uor-r4-graph-cli / -api / -proof-model -> core + graph-* (+source-interface for cli)
uor-r4-workbench    -> api
uor-r4-wasm-router  -> core, api, graph-format, graph-runtime, proof-model, router, uor-foundation, -sdk, -verify (git); d*: graph-certify, graph-compiler
uor-r4-cpu-train    -> core, discrete, integer[fbs-synthetic,serving-wasm], tokenizer
uor-r4-discrete     -> core, integer, native-vector (build: core); dev: cpu-train, integer
uor-r4-float-train  -> core, cpu-train, integer, native-vector, tokenizer
uor-r4-training     -> core, cpu-train, integer, tokenizer
uor-r4-object-store -> discrete, tokenizer, m1-d11-artifact-scorer-instrument (a docs/labs crate!)
uor-r4-harness      -> claim-wording;   repo-conformance -> repo-model;   xtask -> repo-model, harness, integer
EXCLUDED: hopf-train -> (none; candle/cudarc via crates.io+patch); ste-train -> tokenizer; src-tauri -> integer, object-store, studio-agent
ORPHAN:   model-source -> api, source-interface, uor-matmul (d*)
```
Observation: the three newest model lines (Butterfly V4 in native-vector, D97 ternary-serve, Hopf-MoE trainer) share **no code** with each other, and `ternary-serve`/`hopf-train` depend on no other r4 crate.

## 2. Narrative summary

The uor-r4 code base is a 1.9 M-line Rust monorepo that has been re-scoped many times without deleting code: since owner decision D29 (13 Oct 2026) the two biggest crates (`uor-r4-core`, `uor-r4-integer`) compile as *facades* (`native_support.rs`, `native_geometry.rs`) and every historical executor survives in-tree behind features or `compile_error!` guards. The result is three strata. (i) **Historical stratum (Jul–Sep 2026)**: a teacher-compiled, multiplication-free "transformerless" engine (TLA3–TLA7 → R4G1 graph containers), a floating geometric router with Hopf/prime/zeta state, HELM-D softmax-in-R4-frames references, and a UOR-Framework binding (`PrismModel`, `verify_trace`) — still the *default* workspace build. (ii) **D11 integer-serving stratum (Sep–Nov)**: the M1 discrete 19-table model (the only qualified artifact) and the float-trained FBS geometric stack exported as `UORLUT01 lut-stack/N`, both served by `uor-chat` and by WASM exports in the Studio, with every multiply replaced by tables (D10/D11) until D80/D81 re-admitted integer multiply. (iii) **Late stratum (Nov–Dec)**: Butterfly V4 (`UORBFY04`), a pure-integer trunk that *trains* in integers (Q15 AdamW) and serves bit-identically native/WASM with lifting-Givens butterflies, an integer S³ selective rotor, PKM memory and exact integer sparsemax attention; the D97 MatMul-free LM (float-STE trained in an excluded candle crate, served by a 451-line AND+popcount bit-plane server); and the Hopf-routed ternary MoE trainer (Rust/CUDA port of Casey's PyTorch script, also excluded).

The code shows a consistent engineering style — sealed artifacts with SHA-256/κ pins, bit-identity parity tests, explicit refusal paths, source ratchets that count `softmax`/`matmul` identifiers (`uor-r4-harness/src/ratchet.rs`) — and a consistent modelling problem: each line that does more than count n-grams is served without the geometric mechanism being load-bearing. The Hopf map exists in exact Q30 integer form (`hopf_metric.rs:710`) but no current model line reads it; the Hopf-MoE line uses a *fixed golden-ratio hash* of (token mod 4096, position) to a point on S³ (`hopf-train/src/model.rs:30-50`) multiplied by a learned E×4 bias into router logits; the M1 model's "geometry" is a 64-element signed-permutation group acting on 8-D blocks drawn from 16 D8-type roots (`discrete_d11.rs:378,570`), with prediction coming from 12 sparse count tables; the FBS stack's projections turned out to be *exactly* one Cl(0,6) signed gather per block (residual 0 on all 1,584 blocks, codex-30, commit f8c65907) — weightless permutation+sign. Facts in conversation are recalled by deterministic lexical machinery (`stack/dialogue_memory.rs` sieve, prompt-reply Jaccard sidecar, exact turn memory), not by learned reads.

Two seams recur. **Train/serve seam**: the root workspace patches candle so CUDA matmul and float CPU kernels error (`third_party/candle-core-0.9.2/UOR-PATCH.md`), so every float trainer that needs matmul (ste-train, hopf-train) lives in its *own* workspace resolving published candle (`uor-r4-ste-train/Cargo.toml:22-25`, `uor-r4-hopf-train/Cargo.toml:25-28`) and the ratchet whitelists them on condition nothing depends on them. Integer serving then re-implements the float model in fixed point (Q16 for D97, Q15 for V4, Q30/Q31 elsewhere) with its own quantizers, which is where documented mismatches live (Hopf-MoE B2–B4; D97 activation absmax rounding mirrored by hand, `ternary-serve/src/lib.rs:83-86`). **Spec/claim seam**: crate headers describe richer geometry than the served path uses (e.g. `butterfly_rotor.rs:209-215` claims exact SO(2) with `||B||=1` while the rounded lifting step is reversible but only approximately orthogonal).

Role in the programme: this is the executable record of almost every model idea R4 tried after June 2026; the Studio (`web/studio`) is the live shell, but its default chat model (UORR4V13 quantized Qwen3) is a prebuilt WASM fetched from `Casey-allard/lexlean-r4` (`web/studio/foundry-assets.lock.json:316,322`), whose source is not here.

## 3. Mechanism entries
Conventions: path prefix `uor-r4@55cbc3b2` omitted below (all paths are in that tree). "Tests" = `#[test]` count in the named file(s). "Served" = reachable from a serving binary/WASM export in this repo. Commit dates are of the file's first appearance in history (may be a move).

### MECH-uor-r4-code-01: Byte-level BPE tokenizer + literal-role dialogue protocol
- Aliases: `uor-r4-tokenizer`, `ByteBpeTokenizer`, `DialogueProtocol::literal_roles_v1/v2` (protocol 1/2), `d36d3e87` 4,096-vocab pin, `7d1d0ce2…` 8k pin.
- What it is: HF `tokenizer.json` byte-level BPE with real merge-rank application ("the adjacent pair with the LOWEST merge rank merges first", `crates/uor-r4-tokenizer/src/lib.rs:580`; merges loaded `:212-214`); stable identity = SHA-256/address of tokenizer bytes (`lib.rs:410`). Digit census (`lib.rs:60-76`): the pinned 4,096 vocab uses `Digits(individual_digits=true)` (10 single-digit pieces, 0 multi-digit). Dialogue protocol renders `System:/User:/Assistant:` literal roles, BOS=0/EOS=1 (`dialogue.rs:107-129, 273`).
- Problem: one identity for train/serve; refuse mismatched tokenizer.
- Evidence: VERIFIED-CODE; tests 5 (lib) + 12 (dialogue); `train-bpe` bin.
- Status: live. In WS, used by every served path (M1, stack, V4, D97 ste-train). Hopf-MoE uses its own 49,152-vocab tokenizer.json passed through to the export manifest (`hopf-train/src/export.rs:1-6`), not this crate.
- Notes: unlike Casey-allard/R4's greedy-longest-match serving encoder (review 12 Dec), this crate applies merges correctly. README: two incompatible 4,096 tokenizers on main (different BOS/EOS), so cross-lab panels are sealed as text (`crates/uor-r4-tokenizer/README.md`).

### MECH-uor-r4-code-02: UORLUT01 container (D11 integer table artifact family)
- Aliases: `UORLUT01`; schemas `uor-r4.lut-discrete/1`, `lut-discrete-trunk/1` (M1), `-trunk-s2/1,2`, `lut-discrete-role-copy/1`, `-all-starts/1`, `-requested-occurrence/1..3`, `-paired-copy/1,2` (`crates/uor-r4-integer/src/discrete_d11.rs:76-101`); `uor-r4.lut-stack/1…12` (FBS stack; `/12` carries the 48-byte Q31 state, `crates/uor-r4-lut/README.md`).
- What it is: 8-byte magic + JSON header (≤64 MiB, `MAX_HEADER`, `discrete_d11.rs:362`) + 64-byte-aligned named sections (U32/I32/U8), hashed while read (`HashingReader`, `:2271`). Writers in cpu-train (`memory_train.rs:1272`, `discrete_route.rs:6194…`), float-train/training `stack_export`, core `addressed_attention/circuit.rs:291`.
- Problem: one sealed, multiplier-free deployable format for D11 serving.
- Evidence: VERIFIED-CODE (816 mentions per survey; magic checks in ≥10 files). Status: live (M1 + stack served).
- Sidecars bound by artifact SHA: content-readout `uor-r4.stack-content-readout/1`, prompt-reply `uor-r4.stack-prompt-reply-readout/1` (README integer). Session snapshots `UR4SESS1/2/3` (`crates/uor-r4-integer/src/session_codec.rs:47-52`), durable scope `UORMEM01` (`:365`).

### MECH-uor-r4-code-03: M1 discrete 19-table model (`lut-discrete-trunk/1`) and its integer server
- Aliases: M1, "discrete SpiralCore/FBS + post-rotation trunk", seed1/seed2 `.d11`, HF `caseyallard/uor-r4-m1-model`.
- What it is (served form, `crates/uor-r4-integer/src/discrete_d11.rs`): tokens map to 4 blocks of 8-D integer "orbit-root" coordinates (`token_blocks`, `:1557`) drawn from 16 roots `ROOTS` = {±2e_i±2e_j} on paired axes (a 16-element subset of the D8/E8 root shell, `:570-587`); 64 transport actions are **signed permutations** of the 8 coordinates (`AXES[512]`, bit 3 = sign flip, `action()` `:1590-1600`) — the "gather + sign flip" FBS projection; a ternary context tree of `stages` with span 3,9,27,… up to `MAX_CONTEXT = 243 = 3^5` (`expected_stages` `:1575-1585`); per-[block][stage] route action ids and level-gate trits ∈{-1,0,1} (`:1561-1565`); reads Route / Flock{kept≤8} / Relation{kept,sweeps≤5, 5 edge types} / hard copy by XOR+popcount (`DiscreteReadMode`, `:627-645`). The **19 tables** = 4 base sections (`discrete.table`, `.cells`, `.routes`, `.gates`, `:2874-2880`) + 3 dense trunk sections (`step_candidates` 64, `norm_candidates` 4, `unigram`, `:2840-2842`) + **12 sparse count tables** (`read/rec/read_rec/rec_shuf/…/query_rec_unit`, `SPARSE_TRUNK_TABLE_NAMES` `:2256-2269`; struct `DiscreteTrunkTables` `:1294-1314`). Prediction = level-3 joint-pointer score over sparse counts keyed by (query token, read code, rec code) (`level3_joint_pointer_score` `:1325`). Greedy only ("the discrete path serves greedy IntegerDiscreteModel predictions only", `bin/uor-chat.rs:3389-3392`). Operator/composition identities pinned as κ: `OPERATOR_KAPPA blake3:a0ea3a10…`, `COMPOSITION_KAPPA blake3:f2986c8e…` (`:621-624`).
- Trainer: `uor-r4-discrete` (CUDA `src/discrete.cu`, exact-move search; BVG-K block rule "`|S_t| = 1` iff that coordinate is eligible and its move strictly improves", `src/bvgk_qualification.rs:253`). Trained (discrete search), not float.
- Problem: a qualified next-token model that is integer end to end and fast.
- Evidence: VERIFIED-CODE (structure). Bars DOC-CLAIM (integer README): DEV 7,002/7,001, Fresh V2 7,215/7,228, p-f 7,850/7,872 (two seeds) vs T2; Apple M1 decode 10,876/10,566 tok/s (bar-f). README caveat: "p-f has 62.5% verbatim TRAIN reference replies, so M1 is not useful-chat qualification".
- Baseline: T2 (3-token count table), unigram.
- Status: live (only qualified model). Served: `uor-chat --discrete` (native), WASM `loadDiscrete/predictDiscrete/replyDiscrete` (`wasm_bindgen_exports.rs`), Studio `assets/js/uor_model_worker.js:615`. Tests: 17 in `discrete_d11.rs` (+ integer/tests).
- What went wrong (inferred): with 12 of 19 tables being sparse n-gram-style counts keyed by geometric codes, the model is a geometrically-keyed count model; `state_transport_knockout` (`:1566-1569`) exists precisely to test whether transport matters. Prime-zeta codebook construction lost to quota-matched nulls (survey; claude-112) — DOC-CLAIM.

### MECH-uor-r4-code-04: FBS geometric stack (float-trained) → `lut-stack/N` multiplier-free integer engine
- Aliases: FBS trunk, "geometric stack", D37 float training, `IntegerStackModel`, `StackChat`, `lut-stack/5,6,7,…12`, p-s2.
- What it is: per layer a temporal mixer then a **SwiGLU MLP**, both pre-norm residual (`crates/uor-r4-integer/src/stack/mod.rs:1-40`). Mixer = quaternion transport recurrence per 4-channel lane `h_t = λ_t (u_t ⊗ h_{t-1}) + sqrt(1-λ_t²) c_t` with Hamilton product, decay from an exp table, width-4 causal conv; read heads scored by `<q,k>/sqrt d` (Dot), Lorentz hyperboloid distance, or L2, plus age bias and a NoRead slot. Arithmetic: 4-bit weights via 16-entry nibble product tables, group scale `(16+m)2^(e-4)` by shifts; runtime×runtime products from radix-16 digit tables; exact long division; digit-by-digit sqrt; exp/sigmoid/SiLU/GELU by tables (`mod.rs:24-40`). FBS projection = `stack_fbs_gather`: "a gather and a sign: no weights" (`stack/session.rs:4041-4062`). Writer = L1 distance to 16 roots scoring 256 cells (`stack_native_writer`, `session.rs:4071-4078`).
- Trained: float (candle) in `uor-r4-float-train` (`train-in-space`, flags list `src/bin/train-in-space.rs:1-4`), exported by `fbs-export` (`src/fbs_export.rs`, 22 tests; `fit_routes_k` `:190`).
- Evidence: VERIFIED-CODE. DOC-CLAIM: lut-stack/5 4,217–4,320 tok/s, 4,491/4,504 after integer sqrt on M1 (integer README); codex-30 commit f8c65907: "on arm r's master every one of 1584 blocks is exactly one signed gather (residual 0), so post-hoc k buys nothing"; codex-33: served artifact was the worst checkpoint (25/256 vs dev-best 57/256), recipe overfits from 0.54 epochs.
- Status: superseded as main line (historical per survey) but still served: `uor-chat --stack … [--serve]`, WASM `loadStack/step/prefillStack`. Tests: kernels 26, session 7, plus `stack/tests`.
- Seam: float trunk → integer engine equality is "an empirical criterion" checked by `stack_d11_oracle` tests (`mod.rs:8-11`), not by construction. The dense SwiGLU MLP conflicts with the later "no dense MLP" serving rule (D94 survey note).

### MECH-uor-r4-code-05: Icosian transport snap (S1.4) — 120 unit icosians of 2I
- What it is: snap a raw rotation-logit quaternion to the nearest of the 120 unit icosians (600-cell vertices / binary icosahedral group 2I), coordinates `(a+bφ)/2` with a,b∈{-2..2}; score `A + Bφ` by shifts only (`small_mul`, `crates/uor-r4-integer/src/stack/kernels.rs:1095-1135`); sign-pattern pruning scores only 3–5 of 17 candidates (`stack_snap_select`, `:1462-1475`); closure under coordinate sign flips tested (`:2408`). Root set pinned by `ICOSIAN_ROOTS_SHA256` (`stack/mod.rs:160-165`).
- Problem: discrete H4 rotations in the recurrence (exact, multiplier-free).
- Evidence: VERIFIED-CODE. Status: live inside the stack engine (snapped artifacts); the `uor-r4-lut` facade refuses snapped artifacts (`crates/uor-r4-lut/README.md`). Open issue #2655 "Lawful GPU comparator for historical S1.4 icosian snap replay" (survey).
- Related: `native_geometric/lattice_table.rs:1-20` "2-level hierarchical lattice tables (120^3 + 480^2)", a 120³ i8 H4 root-trigram table (1.728 MB) — 0 tests; **not compiled** (not listed in `native_geometric/native_support.rs`, which compiles only hopf_metric, learner, mmap_corpus, vsa) — dormant. `uor-r4-training/src/geometric_stack.rs`, `native_starling_spec.rs`, `addressing_arms.rs` reference 600-cell (not traced).

### MECH-uor-r4-code-06: E8 codebooks (QuIP#-style E8P weight codecs; E8 address memory)
- What it is: (a) `uor-r4-training/src/b3_e8_codecs.rs` (Sep 30): Conway–Sloane fast E8 nearest-point decoding (`e8_nearest` `:59`), approximate QuIP# E8P codebook encoder, randomized Hadamard incoherence, 2/3/4-bit-per-weight codecs for converting SmolLM2 MLP layers ("Track B"), with RTN controls (`:1-20`; `E8_CODEWORDS = 241` `:17`). (b) `uor-r4-training/src/clause_probe.rs:926-1000` `e8_quantize/e8_roots`; (c) `uor-r4-float-train/src/e8_address.rs:707` E8 address memory (`--address-memory e8|sign|collapse|token`); (d) `uor-r4-integer` `codec::E8Codebook`.
- Evidence: VERIFIED-CODE (exists; 9 tests in b3). Results not traced here. Status: abandoned/parked (E8 orbit memory PARKED on the mechanism board per survey); Track B (teacher conversion) is historical.

### MECH-uor-r4-code-07: Butterfly V4 (`UORBFY04`) pure-integer trunk — model
- Aliases: Butterfly V4, V4, `ButterflyV4Model/Prepared/FastSession`; predecessors `UORBFY01` (`butterfly_rotor.rs:42`), `UORBFY03` (`butterfly_rotor_v3.rs:33`).
- What it is (`crates/uor-r4-native-vector/src/butterfly_rotor_v4.rs:1-17`): Q15 integer LM. Per layer: (1) shared-input bilinear **ReGLU butterfly FFN** `ReGLU(u,g)=round_q15(relu(u)·g)` (`:180`); every linear map is `log2 D` stages of reversible **3-shear lifting-Givens** pairs `a1=a+α b; b1=b+β a1; a2=a1+α b1` with `β(t) = -2t/(1+t²)` (`butterfly_rotor.rs:205-226`) — O(D log D); (2) **selective non-abelian S³ quaternion rotor** with gate `g(z)=z²/(1+z²)` (stereographic circle coordinate, `:9, 157-164`), integer Hamilton products `quat_mul_q15` (`butterfly_rotor.rs:708`; uses `v4:2269-2278, 2457-2465`); (3) 8-tap causal depthwise shift-mix (`SHIFT_MIX_TAPS_V4`, `:166`); (4) H-head sparse product-key memory, top-4/head (≤16 heads, `:172`); (5) untied readout embeddings; (6) dual residual coarse/fine `head_proj` into 64+64 candidates (64×64 = 4,096 vocab head, `butterfly_kvread.rs:306`). Header flags: KV=1, LOOKBACK=2, COPY=4, ADVANCE=8, KV_HEADS4=16, ATTN=32, SESSION_ROWS=64; block2 CONTEXT_ROWS (`:64-99`); version 1 (`:126`).
- Trainer: in the same file — pure-integer **lazy-sparse AdamW** β1=7/8, β2=63/64, splitmix64 stochastic rounding (`:16, 1485-1670`); exact integer backward (e.g. `reglu_backward_q15` `:189`, `sparsemax_backward` `butterfly_attn.rs:528`). Integer-trained, so train op = serve op (D85).
- Evidence: VERIFIED-CODE; 81 tests in v4 file, 16 in v1 file, SIMD parity module (`butterfly_v4_simd_parity.rs`, feature `wasm-simd-parity`). DOC-CLAIM numbers (survey/REPORTs): CPU 652→1,044→1,498 tok/s (Ryzen, ctx 512); with attention ~903 vs 1,878; Studio 613.9 steps/s; Stage 2 probe 624‰ vs 800‰ gate (#4538); 0/256 told facts; NCQ: WQ/WK gradients zero on all 22,528 coordinates.
- Status: live (Studio native-R4 chat path; most active file, 31 commits 1–12 Dec).
- Spec/claim gap (inferred): `butterfly_rotor.rs:209-213` states each block is "an exact SO(2) rotation (||B||_2 == 1.0)"; after Q15 rounding of the three shears the map is exactly invertible but only approximately orthogonal.

### MECH-uor-r4-code-08: Integer sparsemax attention and in-context KV read (V4)
- What it is: `kv_score` integer dot (`crates/uor-r4-native-vector/src/butterfly_kvread.rs:59`), `kv_top_k` k=8 with lower-index tie-break (`:153`), **exact integer sparsemax** in Q15: largest k with `ONE + k z_k > Σ_{i≤k} z_i`, `τ = floor((Σ−ONE)/k)`, `p_i = max(z_i−τ,0)` so Σp ∈ [ONE, ONE+k−1] (`:169-197`); `kv_combine` and gated residual add (`:200-215`). In-layer causal multi-head self-attention with ButterflyLinear Wq/Wk/Wv, integer QK-norm, top-8 + sparsemax on layers 2,4,6,8 of a 10-layer trunk (`butterfly_attn.rs:1-15, 659`); backward `dz_i = dp_i − floor(Σ_S dp/|S|)` (`:525-528`).
- Problem: replace softmax attention under CHARTER §3.2 / D94 (bounded integer dots allowed).
- Evidence: VERIFIED-CODE; tests 17 + 9. Code comment admits "top-k and sparsemax are not claimed to possess an exact smooth Jacobian" (`kvread.rs:1789`). Status: live (opt-in flags in UORBFY04).

### MECH-uor-r4-code-09: Butterfly V4 serving path (native CLI + WASM + Studio worker)
- What it is: `uor-chat --butterfly-v4` (`crates/uor-r4-integer/src/bin/uor-chat-butterfly-v4.rs:538`, feature `butterfly-v4-client`), and `butterfly_v4_chat::ChatModel` for the Studio (`crates/uor-r4-integer/src/butterfly_v4_chat.rs:1-10, 103`): checkpoint + tokenizer bound by SHA-256 (`:20-51`), vocab ≤4,096, BOS=0/EOS=1, dialogue protocol 2, greedy `ButterflyV4Prepared::step_greedy` until EOS/BOS/cap (≤1,024 output, ≤32,768 prompt tokens, `:20-25`). The CLI "keeps its own copy of the loop on purpose: it is the independent oracle the Studio is checked against" (`:8-10`). WASM exports `loadButterflyV4/startButterflyV4/stepButterflyV4Batch/replyButterflyV4/cancelButterflyV4/releaseButterflyV4` (`wasm_bindgen_exports.rs:166-201`); worker `web/studio/assets/js/butterfly_v4_worker.js:26,38,102`.
- Evidence: VERIFIED-CODE; tests 7 (`butterfly_v4_chat.rs:525,552`). DOC-CLAIM: parity 128/128 with uor-chat (claude-472). Status: live. No sampling (greedy only).

### MECH-uor-r4-code-10: D97 float-STE trainer for the MatMul-free LM (`uor-r4-ste-train`)
- What it is: candle f32 port of arXiv 2406.02528 (MLGRU token mixer + GLU, ternary BitLinear) mirroring the off-repo PyTorch `mmf_port.py` tensor-for-tensor (`crates/uor-r4-ste-train/src/model.rs:1-9`). Substitutions for CHARTER §3.2: forget gate and SiLU replaced by `z²/(1+z²)`, layer lower bounds `p²/Σp²`, loss = **1.5-entmax Fenchel–Young** (`entmax15_loss` `:318`, `entmax15_root` `:301`). BitLinear modes Ste / Capture / Frozen (`:15-24`) — Frozen adds stored quantization residuals so finite differences can check the STE gradient (Gate G). Recurrence Naive or log-depth Scan (`:27-33`). Exports `UORTRN01` (`src/export.rs:64`).
- Evidence: VERIFIED-CODE; 3 tests; `parity` subcommand = Gate G, `port-loss` = Gate F (`src/main.rs:1-6`). DOC-CLAIM (survey/claude-534): 31.5 M params, ~20.6k tok/s on 4090, TinyStories 61.27% next-token, coherent stories, chat corpus 59.75% but 0/8 prompts.
- Status: live (training-only, EXCLUDED from workspace; own Cargo workspace resolving published candle 0.9.2 because the root patch makes matmul error, `Cargo.toml:22-25`). D97 (7 Dec) owner: "I feel like this is giving up, but sure yes lets do it" (survey quote).

### MECH-uor-r4-code-11: D97 integer server `UORTRN01` (AND+popcount bit-plane ternary inference)
- What it is (`crates/uor-r4-ternary-serve/src/lib.rs:1-14`): all values Q16 in i64. Per ternary layer: RMSNorm (integer isqrt, `:24-47`), then per-vector absmax 8-bit activation quantization `a = round(127 v/m)` mirrored from the trainer's `round` (`:80-86`), offset to unsigned and split into **8 bit planes**; each output row stores a `+1` mask and a `-1` mask (u64 words) and computes `Σ_b 2^b (popcount(pos & plane_b) − popcount(neg & plane_b))` + per-row offset (`:108-117`), scaled by `m·scale_q32`. Gate `rgate(z) = z²/(1+z²)` (`:49-50`), rational swish (`:56`). Greedy `decode` with optional no-repeat-3 (`:287-294`). Row-parallel threads give identical integers (`:92-101`). Note: it is AND+popcount, not XOR+popcount (survey wording).
- Evidence: VERIFIED-CODE; 3 tests (isqrt, gate, plane-sum = signed sum `:327-353`). DOC-CLAIM: 1,014–1,094 tok/s with `target-cpu=native`, 309–313 default (claude-534); "no laptop and no browser measurement exists".
- Status: live but **only via its own CLI** (`src/main.rs`); not wired into `uor-chat`, the loopback server, WASM exports or the Studio (no reference outside its crate, ste-train export and the harness ratchet list, `crates/uor-r4-harness/src/ratchet.rs:1101`).
- Seam: activation quantizer is re-implemented by hand on the integer side; bit-identity to the float model is by mirroring, verified only by the trainer's export/decode tests (not traced).

### MECH-uor-r4-code-12: Hopf-MoE trainer (`uor-r4-hopf-train`), port of `train_uor_r4_gpu.py`
- What it is: Rust/candle/CUDA (`attn.cu`, `kernels.cu`, `moe.cu`) port of Casey's PyTorch `UorR4Model` "with B2 (ternary embedding lookup tied with the head), B4 (one quantizer) and optional B3 (6-bit activation STE)" (`crates/uor-r4-hopf-train/src/model.rs:1-3`). Attention: RoPE (`:142-151`) with GQA and **Tsallis-16** normaliser `w ∝ relu(1+(s−max)/16)^16` (`tsallis16` `:54-61`; `tsallis_attn` `ops.rs:153`, fused CUDA `ops.rs:282`) — float Q/K/V and dot products. FFN: ternary experts, top-k routing (`moe` `:153-170`). Presets in `config.rs:29-40`.
- Evidence: VERIFIED-CODE; 15 tests incl. `tests/g4_popcount.rs` (G4: CUDA popcount kernels reproduce "the Studio's arithmetic (CPU reference `studio.rs`)" bit for bit; planted defect = wrong plane shift). DOC-CLAIM: parity gates G1–G4 pass, 403 M params, 2,670→4,050–4,180 tok/s, no trained result yet (#4632); bugs B1–B6 fixed vs reference (B1 trained on prompts only).
- Status: live (training-only, EXCLUDED; own workspace, `Cargo.toml:25-28`). Serving is **not in this repo**: the "Studio" it matches is Casey-allard/R4's; no UOR4 loader exists under `web/studio` (grep for `.uor-r4.bin`/`0x34524F55` found none).

### MECH-uor-r4-code-13: S³ hashed router bias ("Hopf phase bias")
- What it is: `hopf_quat` (`crates/uor-r4-hopf-train/src/model.rs:30-50`) maps (token, position) to a point on S³ by golden-ratio fractional hashing: `tok = id & 4095`; `η = (π/2)·frac(0.618…·tok + pos/32)`, `ξ1 = 2π·frac(0.382…·tok + 0.078125·pos)`, `ξ2 = 2π·frac(0.236…·tok + pos/8)`; `q = (cos η cos ξ1, cos η sin ξ1, sin η cos ξ2, sin η sin ξ2)` — Hopf (toroidal) coordinates. Router logits = `x·W_routerᵀ + q·W_hopfᵀ` with learned `moe.hopf_phase_bias` ∈ R^{E×4} (`:156-157`); then Tsallis-16 over all experts and over the top-k (`:158-163`).
- Evidence: VERIFIED-CODE. Status: live in trainer.
- What went wrong (inferred): q is a fixed, non-learned function of (id mod 4096, pos); with the Hopf-MoE vocab of 49,152 (survey: ce = ln 49152; DOC-CLAIM), 12 token ids share each hash; the only learned geometric parameter is a 4-column linear map, so "Hopf routing" here is a positional/token hash feature, not a fibration the model computes on its own state. The Hopf *map* π: S³→S² is never applied.

### MECH-uor-r4-code-14: UOR4 v2 `.uor-r4.bin` export (Hopf-MoE artifact)
- What it is: 16-byte header `<IIII` (magic `0x34524F55` "UOR4", version 1 dense / 2 MoE, manifest length, padded length), JSON manifest `{config, tokenizerJson, tensors}`, 4-byte-aligned payloads; ternary scale fix B4 `scale = max(mean|w|,1e-6), q = rint(w/scale)` (`crates/uor-r4-hopf-train/src/export.rs:1-6`); per-tensor SNR / zero-fraction stats (`:13-30`). Byte-identical to the Python exporter (gate G3).
- Evidence: VERIFIED-CODE. Status: live (exporter only; consumer is outside this repo).

### MECH-uor-r4-code-15: Hopf map S³→S² with retained fibre (`hopf_metric.rs`)
- What it is: f64 `UnitS3::hopf_map` x=2(ac+bd), y=2(bc−ad), z=a²+b²−c²−d² (`crates/uor-r4-core/src/native_geometric/hopf_metric.rs:130-146`), fibre phase `atan2` (`:150-157`), fibre rotation leaving π(q) invariant (`:161-180`), `hopf_fiber_point` (`:182`), exact inverse from (base, phase) (`:189`), Fubini–Study / great-circle distances (`:352-360`), `nearest_root` (`:377`); **exact integer Q30 version** `UnitS3Q30::hopf_project` with shifts (`:705-723`), `fiber_u1_q30` by integer sqrt (`:727`), `hopf_fiber_project` (`:767`), `mul_q30` (`:780`).
- Evidence: VERIFIED-CODE; 15 tests in file + `tests/s3_norm_preservation_test.rs` etc. Compiled only under core feature `integer-runtime` (`native_support.rs:13-15`).
- Status: dormant for language. Used by historical `native_geometric` (learner/runtime/vsa/jepa) and `uor-r4-api/src/native_capability_api.rs:24`; **no reference from integer, native-vector, discrete, float-train or hopf-train** (grep). Mechanism board: kept-fibre map READY, sector routing PARKED (D72); #2825 retained-fibre language test held, never run (survey). Answer to brief's question "telemetry only?": in this repo it is neither telemetry nor model — it is unused by every current model line.

### MECH-uor-r4-code-16: Cayley–Dickson / octonion scoring algebra
- What it is: `cayley_dickson.rs` (83 lines, Jul 23, 0 tests): R→C→H→O doubling; **not compiled** (absent from `native_support.rs`). Its successor `octonion.rs` (Dec 1, 9 tests, compiled): "Re(a·conj b) = <a,b> … |a·conj b| = |a||b| … Im = orientation"; all structure constants ±1/0 so "the product is adds and sign flips … exact on Z/256Z"; warns octonions are non-associative and sedenions have zero divisors (`crates/uor-r4-core/src/octonion.rs:1-22`); `code8` (`:110`). Used by float-train `harmonic_mix.rs:363,620` (octonion transport) and native_vector_writer hypercube cell = sign pattern of first 8 lanes (`native_vector_writer.rs:83,255`).
- Provenance: survey links Cayley–Dickson to the Furey plan (`docs/r4_furey_quantum_geometric_plan.md`, dated deferral; core README "Dormant Furey-plan substrate modules"). Status: octonion = research (float-train option); cayley_dickson = abandoned. Only external reference: orphan `uor-r4-model-source/src/exact_probe.rs`.

### MECH-uor-r4-code-17: Spherical-harmonic sequence mixing (SH mix) and Gegenbauer zonal writer
- What it is: `crates/uor-r4-core/src/sh_mix.rs:1-12` — place positions on S² by a Fibonacci equal-area lattice (`points`, `:16-28`), evaluate real `Y_lm` by associated-Legendre recurrences (no matrix, `basis` `:33-45`), `c_lm = Σ_t x_t Y_lm(t)`, scale per degree `g_l`, reconstruct; cost O(n(l_max+1)²). The header states the operator is **global, hence leaks the future for next-token training unless causalised**, "and the test below records the fact rather than hiding it". Causal form: `dyadic_taps` (lags 1,2,4,…) used by float-train `harmonic_mix.rs:445-457` (`--harmonic-sh`, thread-local switch `:15-25`); `the_causal_sh_mix_is_the_weighted_sum_of_past_positions` test (`:764`). Zonal/Gegenbauer `gegenbauer(l, α, 1)` normalisation used by the writer so "both sides of the model rank by one piece of geometry" (`float-train/src/native_vector_writer.rs:165-185`).
- Problem: O(n) / O(n log n) token mixing without a score matrix or softmax.
- Evidence: VERIFIED-CODE; 11 tests (sh_mix) + 13 (float-train harmonic_mix). Results: not traced here (backend line, f8c65907, 1 Dec). Status: research option in float-train; not in any served engine.
- Relevance to thesis: this is the only place in uor-r4 where spherical harmonics are an operator; it acts on *positions on S²*, not on a Hopf base point of the model state.

### MECH-uor-r4-code-18: Harmonic (FFT/FNet-style) mixing
- What it is: radix-2 Cooley–Tukey with one learned complex gain per frequency (`crates/uor-r4-core/src/harmonic_mix.rs:1-14`); float-train autograd version composed from tensor ops (`float-train/src/harmonic_mix.rs:1-10`), banded-delta and causal-conv variants (`HARMONIC_BAND`, `HARMONIC_TAPS`). Header claims "the served form is the same butterflies in fixed point" — no integer serving implementation found in integer/native-vector (inferred from grep). Status: research. Tests 6 + 13.

### MECH-uor-r4-code-19: Prime-addressed exact set algebra (`prime_read`) and zeta-zero tables
- What it is: token v ↦ prime p_{v+1}; a window = Π p^count; `gcd` of two windows = elementwise `min` of counts, i.e. exact shared multiset (`crates/uor-r4-core/src/prime_read.rs:1-12`); `first_primes(4096)` ends at 38,873. `zeta_zeros.rs`: imaginary parts of the first 512 non-trivial zeta zeros from Odlyzko (`:1-12`), used by `uor-r4-discrete/src/prime_zeta.rs` (offline codebook: C⁴ per block → R⁴+R⁴, Q30), float-train `vector_reads.rs`, historical router.
- Evidence: VERIFIED-CODE; 7 tests. Status: prime_read research (no non-test caller found); prime-zeta codebook lost to nulls (DOC-CLAIM, survey claude-112). This is the "prime router" ancestry in this repo (with `prime_route_attention.rs`, 3,530 lines, historical canonical prime/semiprime routes, compiled in core facade).

### MECH-uor-r4-code-20: Deterministic recall machinery in serving (memory sieve, prompt-reply sidecar, content readout)
- What it is: (a) `stack/dialogue_memory.rs:1-6` "exact lexical sieve, not a learned reader": searches prior user turns, ranks clauses by shared normalised content atoms + recency, extracts a bounded value; `--memory`, `--memory-sieve`, REPL `/memory` (integer README). (b) `stack/prompt_reply.rs`: returns a whole training reply by exact prompt-token-set **Jaccard** via AND/OR popcount over 4,096-bit sets; 1,024-bit folded signature "lost retrieval quality on fresh seed 2778 and is rejected" (integer README). (c) content-readout sidecar: modulo-256 nearest-example table overriding fallback within a Hamming radius.
- Evidence: VERIFIED-CODE; tests 8 + 8. Status: live in `uor-chat --stack` and loopback.
- What went wrong: told-fact recall in served demos comes from these exact/lexical components (survey: removing exact turn memory drops 377–441 → 171–211 exact replies) — the learned model does not bind facts.

### MECH-uor-r4-code-21: Exact byte object store (`UOROBJ01`, D19)
- What it is: ordered 32-byte ternary reconstruction DAG; content-addressed records (BLAKE2b-96 node IDs), manifests `UOROBJ01` (`crates/uor-r4-object-store/src/manifest.rs:3`), token-occurrence bindings `UORBND01` (`bindings.rs:9`), durable consumer `UORMEM01` + `UR4SESS1` (`durable_consumer.rs:30-36`); `range` authenticates visited records against a pinned manifest; `rebuild` verifies whole SHA-256 (README). Peer exchange (`peer.rs`), manifold sketch, address oracle/read.
- Evidence: VERIFIED-CODE; 138 tests. Status: READY, **not wired into any model** ("No model integration, attention change or training permission follows", README); used only by the paused Tauri shell (`src-tauri/src/lib.rs:32`, `agent_data.rs:15`). Open #2873 "Wire the object store into the model" (survey).
- Oddity: depends on `m1-d11-artifact-scorer-instrument`, a crate under `docs/labs/` that the workspace excludes.

### MECH-uor-r4-code-22: Native OpenAI-compatible loopback server (`uor-chat --serve`)
- What it is: `crates/uor-r4-integer/src/loopback.rs` binds only `127.0.0.1` (`:31,51`; CLI refuses others, `bin/uor-chat.rs:4697-4703`); routes `GET /v1/models`, `/v1/capabilities`, `/v1/models/uor-chat`, `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/images/decompose` (`:441-489`); SSE streaming, exact usage and `uor` timing metrics, temperature 0 only, one choice (integer README). Serves only `--stack` artifacts (lut-stack), not M1, V4 or D97.
- Evidence: VERIFIED-CODE; tests in `crates/uor-r4-integer/tests/openai_loopback.rs` (0 in-file). Status: live (native only). The browser Studio does not serve `/v1/` (survey: service worker excludes it).
- Older twin: `crates/uor-r4-wasm-router/src/server.rs:16610-17388` `/v1/models`, `/v1/chat/completions`, `/v1/responses` over the historical router.

### MECH-uor-r4-code-23: UOR-Framework binding: router axis, PrismModel, `verify_trace`
- What it is: `uor-r4-router` defines a custom axis with `uor_foundation_sdk::axis!` and implements `PrismModel` (`crates/uor-r4-router/src/lib.rs:1312, 3428-3478`). `uor-r4-wasm-router/src/tless_uor.rs:1-20` binds the TLA transformerless runtime: artifact → uor-addr κ content label (CBOR, blake3), `TlessAxis` witness (window → bundle → signature → graded code → argmax) with an op census that has *no multiply field* ("its absence is the claim"), and `UorTlessModel: PrismModel` minting a `Grounded` certificate. `uor_foundation_verify::verify_trace` replays the derivation and re-certifies bit-identically (`tless_uor.rs:1870-1888`). Workspace patch keeps one type identity across uor-addr / uor-prism / r4 (`Cargo.toml:8-23` comment, #618).
- Evidence: VERIFIED-CODE; **verify_trace is called only in a test** (`grounded_mints_and_replays`). Router 43 tests; wasm-router 502.
- Status: historical (TLA/R4G1 era), still the default workspace build. No current model line (M1, stack, V4, D97, Hopf-MoE) mints UOR certificates; M1 carries κ labels for operators (`discrete_d11.rs:621-624`), and `xtask/src/kappa.rs:1-12` publishes κ pins to a Kappa Distribution `/v2/` registry (R4-Laboratories/kappa-registry) as a "second witness".

### MECH-uor-r4-code-24: Teacher-compiled transformerless engine (TLA3–TLA7) and R4G1 graph line
- What it is: compiler from a pinned HF teacher (stories15M) into multiplication-free table artifacts; runtime uses only XOR/AND/OR/shift/popcount/add/compare/table reads, WINDOW=8, allocation-free (core README "Historical TLA/R4G1 runtime contract"); containers `TLA3..TLA7` (`crates/uor-r4-core/src/transformerless/compiler.rs:2128-2226`), `R4CS` code sidecar, tagged tokenizer `R4T\xffTOK1`; R4G1 graph container (`crates/uor-r4-graph-format/src/header.rs:22`, Jul 21) with compiler/runtime/certify/cli/api/proof-model crates; `ScoreQ` Q16.16 log-domain scores.
- Evidence: VERIFIED-CODE (magics, contracts); tests: graph-* ~990, api 255, core many. README: "not the current route-native intelligence architecture and is not evidence of transformerless chat".
- Status: superseded (Phase A). Why dropped (README): teacher compilation established artifact/runtime/kernel discipline but not transformerless language; replaced by native learning lines. HELM-D-R4 softmax-in-R4/Spin-frames reference "PASS" but "transformer-compatible and f32/multiply/alloc/source-weight backed" (core README).

### MECH-uor-r4-code-25: Native Q31 state (D85) — one state for train and serve
- What it is: dependency-free Q31 geometric state + Hamilton operator shared by training and serving (`crates/uor-r4-native-vector/README.md:1-15`); integer side restores the exact 48-byte state and applies the same typed transition (`crates/uor-r4-integer/src/stack/q31_serving.rs:1-6`); `/12` stacks carry `q31.state`. Read dumps `UORQ31RD` (`native-vector/src/read_dump.rs:9`).
- Evidence: VERIFIED-CODE; DOC-CLAIM CPU/CUDA equal after every step in a 64-step contract (codex-5). Status: live principle; Butterfly V4 is its fullest realisation (Q15 not Q31).

### MECH-uor-r4-code-26: D10 4-bit table GEMV kernels and LUT facade (`uor-r4-simd`, `uor-r4-lut`)
- What it is: weight = 4-bit offset nibble q∈[-8,7] with per-row/group scale `(16+m)2^(e+de−4)`; activation split x = 256 xh + xl; per-column 16-entry tables A[u]=q·xh, B[u]=q·xl as byte planes, read by `vpshufb`/`tbl`; "No multiplier touches a learned weight or scale" (`crates/uor-r4-simd/src/lib.rs:1-25`); AVX2/NEON must match portable bit for bit. The only crate D10 allows `unsafe`. `uor-r4-lut` is now a metadata-only facade under D29 (README).
- Evidence: VERIFIED-CODE; tests 7 + 7. Status: superseded by D80/D81 (integer multiply allowed, 28 Oct). Survey: the docs say WASM stack SIMD kernels are fixtures, not hot path.

### MECH-uor-r4-code-27: Source ratchets (D23 NormExp / D25 Matmul / D32 DiscreteFloat) and serving audits
- What it is: harness scans `.rs/.cu/.cuh/.wgsl` for prohibited identifier families (`soft`+`max` assembled to avoid self-count, squashing/activation/rotary families) with zero-site ceilings for float-train, and exempts `D97_TRAINING_ONLY_CRATES = [ste-train, hopf-train]` "on the condition that no other crate of the repository depends on them" (test `no_crate_depends_on_a_d97_training_only_module`) (`crates/uor-r4-harness/src/ratchet.rs:20-45`). Baselines `scripts/no-matmul-baseline.json`, `no-softmax-baseline.json`, `no-discrete-float-baseline.json`; audits `scripts/audit_zero_matmul_serving.py`, `audit_zero_matmul_wasm.py`, `check_no_matmul.py`, `check_no_softmax.py`, `serving_multiplier_check.py`; `xtask stack_audit.rs` cross-representation audit of a stack contract.
- Evidence: VERIFIED-CODE. Status: live.
- What went wrong (inferred): the ratchet is lexical — it enforces vocabulary, not semantics (e.g. Tsallis-16 and 1.5-entmax are softmax-family normalisers that pass by name; Butterfly V4's sparsemax is legitimately non-exponential). It constrains code shape more than it tests whether geometry carries the computation.

### MECH-uor-r4-code-28: Vendored candle/cudarc/float8 vendor boundary (D24/D29/D30)
- What it is: candle-core 0.9.2 patched so `CudaDevice` holds no BLAS handle; dense CUDA contractions, conv fallbacks, quantized matrix/MoE forwards and runtime UG compilation return errors; kernel admission refuses prohibited squash/contraction names (`third_party/candle-core-0.9.2/UOR-PATCH.md`); candle-nn excludes normalized exponentials, squashing, dense contraction (`…/candle-nn-0.9.2/UOR-PATCH.md`); candle-kernels compiles only 9 AOT PTX modules, no NVRTC/MoE/BLAS; cudarc loads prebuilt PTX/CUBIN; float8 drops cublas/cublaslt/nvrtc features; arrayref 0.3.9 vendored for a yanked crate (#868); uor-addr 0.2.0 at rev `165b51e3` (NFC + JSON canonicaliser + blake3 κ label) (`third_party/uor-addr-0.2.0/UPSTREAM.md`); `helm-d-reference` (HELM-D attention seam reference).
- Status: live. Consequence: float trainers must escape the workspace (MECH-10, -12) and the matched transformer baseline lives in Python under `scripts/baselines/` "because the vendored Candle has exp, softmax, log_softmax, sigmoid and silu deliberately disabled" (`scripts/baselines/README.md`).

### MECH-uor-r4-code-29: Count-model references and count-mixer ceiling (`kn_ceiling`, P1/P4 count serving)
- What it is: raw count tables at every order give each target several experts (KN, ML mass per seen order, uniform base); a bucketed linear mix fit by integer EM, masses Q48, weights Q32 (`crates/uor-r4-discrete/src/kn_ceiling.rs:1-9`, claude-433); compact formats `UORKNC01/02`, state `UORS3T01`, `UORS4P01`, `UORS6B01`, `UORP5S10`; served via `uor-r4-count-runtime` behind integer features `p1-count-serving`, `p4-only-client` (`uor-chat-p4.rs`); `R4KN5` n-gram (`uor-r4-training/src/ngram.rs:49`).
- Role: the D87 reference the geometric models must beat (order-10 1.418 bpb overall; pass bar 1.1345) — DOC-CLAIM survey. Status: live as control/baseline and as P1/P4 serving add-ons to M1.

### MECH-uor-r4-code-30: RV64IMAC MicroVM for the Studio (`uor-r4-mvm`)
- What it is: deterministic zero-`unsafe` RV64IMAC Linux-userland emulator, C99→RV64 ELF compiler, POSIX/jq shell, 64 KB CoW FS (`UORCOW01`), `virtio-vsock` "SpiralCore" zero-NIC switch; 8 MiB guest RAM, 25 M instruction budget, `AF_VSOCK` only (`crates/uor-r4-mvm/README.md`); images `UORMVM01/UORMVMZ1` (`src/mvm.rs:1240-1248`). Vendored from `Casey-allard/lexlean-r4@288e2677` (mvm.rs 331,436 B etc., SHA-256 pinned), model/transformer/tokenizer modules excluded.
- Evidence: VERIFIED-CODE; 29 tests. Status: live (Studio terminal, `web/studio/foundry/studio/shell/mvm-worker.mjs`). Not a model mechanism.

### MECH-uor-r4-code-31: Web Studio (Foundry shell) and its model sources
- What it is (summarised, not every UI file read): `web/studio` (31 MB) = UOR-Foundation/foundry browser Studio import; workers `assets/js/uor_model_worker.js` (M1 discrete + stack via `loadDiscrete/predictDiscrete/loadStack/step`, lines 3-5, 615, 672), `assets/js/butterfly_v4_worker.js` (V4), `foundry/studio/shell/uor-v13-worker.mjs` (Qwen3 UORR4V13), `shell/mvm-worker.mjs`; relay `web/studio/relay/` (Cloudflare Worker + local Node). Lex/TeX specifications (`FoundrySpecification.lex.tex` 133 KB, `PrismR4.lex.tex`, `PrismR4Proofs.lex.tex`, `identity/PROTOCOL.md`) belong to Foundry/Prism (other group).
- Key fact: the default chat model `UORR4V13` WASM is fetched from `raw.githubusercontent.com/Casey-allard/lexlean-r4/0b5b6d30…/pkg/uor_foundry_v13_wasm{.js,_bg.wasm}` (`web/studio/foundry-assets.lock.json:316,322`) — source not in this repo; it is a quantized transformer (D90/D91 Studio-only exemption, survey). No D97 or Hopf-MoE model is loadable in this Studio.
- Status: live (manual publish `scripts/studio/build-and-publish.sh`; Pages deploy disabled per survey).

### MECH-uor-r4-code-32: Desktop shell (`src-tauri`, paused)
- What it is: Tauri app linking `uor_r4_integer` (`serving-wasm`) and `uor_r4_object_store` directly (`src-tauri/src/lib.rs:3,32`), durable object memory per identity scope, sidecar `uor-chat` (`sidecar.rs`), MCP, terminal, agent server (`agent_server.rs`, `mcp.rs`). EXCLUDED from workspace. Status: paused (survey: 22 Nov direction). Only consumer of the object store.

### MECH-uor-r4-code-33: Loop harness, lab runner, knowledge index (infrastructure)
- What it is: `uor-r4-harness` (94k LoC, 1,196 tests: ratchets, status delivery, GitHub cards), `tools/lab-runner` (sessions, ownership, supervised jobs; "does not … infer scientific success from an exit code", README), `tools/uor-knowledge` (SQLite FTS5 MCP tools `search_knowledge/get_source/related_sources/knowledge_status`), `xtask` (docs catalog/links, GNAF conformance/firewall, κ registry, roadmap sync, stack audit, `qubo_codec.rs`), `uor-r4-claim-wording` (claim-language lint), `repo-model/-conformance` (BDD), `uor-r4-pod-provider` (Vast.ai), `scripts/pod/*` (bf16 parity gates). Status: live infra (other groups cover process docs).

### MECH-uor-r4-code-34: Historical Python trainers (`tools/r4-softmax-trainer`) and matched transformer baseline (`scripts/baselines`)
- What it is: preserved dense Python reference package (zoology control under Apache-2.0 NOTICE) — "not the accepted main model" (README); `scripts/baselines` = matched transformer comparator with its own softmax ("the only thing that says whether 6.27 bits is behind, level or ahead"). DOC-CLAIM result (survey): transformer 4.4106 ± 0.018 vs geometric stack 4.7028 ± 0.026 bits (0.292 gap).
- Status: historical / control.

### MECH-uor-r4-code-35: Evaluation panels and e2e suite (`data/panels`, `tests/e2e`)
- What it is: `data/panels` conversational v2–v5 (a/b splits, checks, swaps, `MANIFEST.sha256`; README §"Held-out memory panel conversational-v4*" authored blind 2026-10-05; v3 demoted to development after inspection); `data/tokenizers` (gpt2-124m, smollm2-135m/360m-instruct, t5-base fixtures). `tests/e2e/reports/e2e_results.json`: suite `uor-r4-geometric-chatbot-e2e`, 2026-09-27, 170/170 passed (VERIFIED file content) — a historical functional suite, not a quality bar.
- Status: v4/v5 live panels; e2e historical.

### MECH-uor-r4-code-36: Orphaned/peripheral crates
- `uor-r4-model-source` (31.9k LoC, 222 tests): teacher oracles (`HuggingFaceLlamaOracle`), `exact_probe.rs` (only external user of cayley_dickson); in neither members nor exclude; dep `uor-matmul` gone — likely does not build (inferred). `uor-r4-vision` (`R4IMG001` patch decomposition, `/v1/images/decompose`). `uor-r4-naf` (UOR-NAF interchange), `uor-r4-recon-dag`, `uor-r4-studio-agent` (event schema), `uor-r4-source-interface` (traits, 0 tests). `uor-r4-graph-format/fuzz` excluded.

## 3b. Live serving paths, token in → token out (every servable model line in this repo)

**A. M1 discrete (`lut-discrete-trunk/1`)** — native `uor-chat --discrete seed1.d11` or Studio `uor_model_worker.js`.
1. Text → `ByteBpeTokenizer::encode` (merges) bound to artifact tokenizer SHA (`discrete_d11.rs:4358` `bind_text_tokenizer`); dialogue protocol for messages.
2. Load: `IntegerDiscreteModel::load/from_bytes` (`discrete_d11.rs:2669, 3056`) checks magic `UORLUT01`, schema, 19 sections, roots ∈ 16-root orbit (`:2558`), route ids <64, gate trits (`:2536-2539`).
3. Per position: token → 4 × 8-D root blocks; ternary-tree stages (span 3^k ≤ 243) apply route action (signed permutation `AXES`) gated by trits; read (Route/Flock/Relation/copy by XOR+popcount) gives read/rec codes.
4. Score: trunk joint-pointer over 12 sparse count tables + unigram fallback (`level3_joint_pointer_score` `:1325`); optional P1/P4 count add-ons (`p1-count-serving`, `bin/uor-chat.rs:3394-3450`).
5. Greedy argmax only (temperature must be 0, `bin/uor-chat.rs:3387-3392`) → token id → `decode`. WASM: `predictDiscrete` (top-8) / `replyDiscrete` (`wasm_bindgen_exports.rs:130,144`).
Integer only; trained by discrete exact search; no float seam.

**B. FBS geometric stack (`lut-stack/N`)** — `uor-chat --stack model.lut --tokenizer t.json [--serve 127.0.0.1:PORT]` or Studio `loadStack/step`.
1. Messages → literal-role protocol v2 encode (`StackChat`), optional `System: Memory:` turn from `--memory`/sieve (`stack/dialogue_memory.rs`).
2. Prompt-reply sidecar hit → emit stored training reply + EOS (Jaccard popcount) — *bypasses the model*.
3. Else per token `serve_step` (`stack/session.rs:3414`): embedding → per layer RMSNorm(gain by shifts) → FBS gather+sign projections (`:4046`) → quaternion transport recurrence (Hamilton, exp-table decay, optional icosian snap `kernels.rs:1462`) → read heads (Dot/Lorentz/L2 + age bias + NoRead) → SwiGLU MLP with table activations (`:4030-4039`) → native writer (L1 to 16 roots → 256 cells → nearest token row, `:4071`) or point fallback; content-readout sidecar may override within Hamming radius.
4. `stack_argmax(next_token_scores())` (`kernels.rs:1735`, `session.rs:3314`), greedy only; stop rules from float stack; over-context turn refused.
5. Loopback wraps the same path in OpenAI JSON/SSE (`loopback.rs:441-489`).
Seam: float-trained (float-train) → exported 4-bit/tables (fbs-export) → engine equality checked empirically (`stack_d11_oracle`).

**C. Butterfly V4 (`UORBFY04`)** — `uor-chat --butterfly-v4` or Studio `butterfly_v4_worker.js` → WASM `loadButterflyV4/startButterflyV4/stepButterflyV4Batch`.
1. Checkpoint + tokenizer SHA-256 pins checked; vocab ≤ 4,096; BOS 0 / EOS 1 (`butterfly_v4_chat.rs:20-51`).
2. Messages JSON → `encode_discrete_messages_with_source` with dialogue protocol 2 → `<|bos|> … Assistant:` (`:81-94`).
3. Per token `ButterflyV4Prepared::step_greedy` (`butterfly_rotor_v4.rs:7044`): Q15 embedding → per layer: integer RMSNorm → shift-mix (8 taps) → selective S³ rotor (stereographic gate, Hamilton products) → ReGLU butterfly FFN (lifting-Givens stages) → PKM top-4/head → [flags: KV read top-8 + integer sparsemax, lookback, copy gate, attention on layers 2/4/6/8, context/session rows] → coarse 64 + fine 64 head dots → two-stage argmax.
4. Greedy until EOS/BOS/cap (≤1,024). No sampling.
Integer-trained (Q15 AdamW), so no float seam; native/WASM SIMD128/scalar bit-identity tested.

**D. D97 MatMul-free LM (`UORTRN01`)** — only `uor-r4-ternary-serve` CLI (`src/main.rs`).
1. Token ids (from ste-train's tokenizer; the CLI takes ids/prefixes, five claude-532 openings).
2. `Model::step` (`lib.rs:236-285`): Q16 embedding row (i32, *not ternary*) → per layer: RMSNorm → i/f/g ternary projections (AND+popcount bit planes) → MLGRU `h = f·h + rswish(i)(1−f)` with rational gate and lower bound → g_norm·rswish(h) → o_proj → residual → RMSNorm → GLU gate/up (ternary) → rswish·up → down (ternary) → residual → final norm → ternary `lm_head`.
3. `decode_with` greedy, optional no-repeat-3, EOS stop (`:287-320`).
Seam: float STE training (excluded crate, real matmul) → `UORTRN01` export → hand-mirrored absmax activation quantizer (`:80-86`).

**E. Hopf-MoE (UOR4 v2)** — **no serving path in this repo** (trainer + exporter only; consumer in Casey-allard/R4).
**F. UORR4V13 Qwen3** — served in the Studio from a prebuilt external WASM (lexlean-r4); no source here.
**G. Historical**: R4G1/TLA runtime (wasm-router `server.rs` `/v1/*`, `uor-r4-api`), recurrent `--bundle` path (`uor-r4-integer generate`), Butterfly V3 (`uor-chat --butterfly-v3`). Not current.

## 4. Results table (quantitative results encountered in this slice)

| Metric | Value | Baseline | Line | Date | Source | Class |
|---|---|---|---|---|---|---|
| M1 top-1 DEV / Fresh V2 / p-f (2 seeds) | 7,002/7,001; 7,215/7,228; 7,850/7,872 of 14,287/14,479/15,953 rows | T2 6,300 / 6,582 / 7,375 (survey) | M1 | ≤31 Oct | `crates/uor-r4-integer/README.md` "Status through 31 Oct" | DOC-CLAIM |
| M1 decode speed (bar-f) | 10,876 / 10,566 tok/s | — | M1, Apple M1 | Oct | same | DOC-CLAIM |
| p-f verbatim TRAIN replies | 62.5% | — | M1 eval caveat | Oct | same | DOC-CLAIM |
| teacher-forced reply openings (claude-217) | 17.4% / 13.7% / 18.6% vs ~80% later tokens | — | M1 | Oct | same | DOC-CLAIM |
| lut-stack/5 serve speed | 4,217–4,320 → 4,491/4,504 tok/s (int sqrt) | — | FBS, M1 laptop | Oct | integer README (claude-182/186) | DOC-CLAIM |
| packed coefficient payload | 6,702,340 → 847,876 bytes; peak RSS −13.04…−16.83% | unpacked | recurrent bundle | 27 Sep | integer README | DOC-CLAIM |
| prompt-reply folded 1,024-bit signature | lost retrieval quality on fresh seed 2778 → rejected | exact 4,096-bit | stack sidecar | Nov | integer README | DOC-CLAIM |
| FBS projections as one signed gather | 1,584/1,584 blocks, residual 0 | k=2,4 fits | FBS arm r | 1 Dec | commit f8c65907 msg (codex-30) | DOC-CLAIM |
| served FBS arm vs dev-best | 25/256 vs 57/256 (56/256 at 4,096 steps); overfit from 0.54 epochs at 8.13 M tokens, dev loss min 2.247 | — | FBS copy recipe | 1 Dec | commit f8c65907 msg (codex-33) | DOC-CLAIM |
| value-present panel arms | copy 25/256, asks+carry 19/256, arm Q 3/256; exact 0 | — | FBS | 1 Dec | commit f8c65907 msg (codex-32) | DOC-CLAIM |
| e2e functional suite | 170/170 | — | historical chatbot | 27 Sep | `tests/e2e/reports/e2e_results.json` | VERIFIED (file) |
| V4 CPU decode | 652 → 1,044 → 1,498 tok/s, ctx 512 | — | V4, Ryzen 9950X | Dec | survey (claude-496/497) | DOC-CLAIM |
| D97 server | 1,014–1,094 tok/s native; 309–313 default | — | D97 | 7 Dec | survey (claude-534) | DOC-CLAIM |
| D97 quality | TinyStories 61.27% next-token; chat 59.75%, 0/8 prompts | — | D97 | 7 Dec | survey | DOC-CLAIM |
| Hopf-MoE trainer | 2,670 → 4,050–4,180 tok/s; 403 M params; no trained result | — | Hopf-MoE | 8 Dec | survey (#4632) | DOC-CLAIM |
| Matched transformer gap | 4.4106 ± 0.018 vs 4.7028 ± 0.026 bits | transformer | geometric stack | Nov | survey; `scripts/baselines/README.md` context | DOC-CLAIM |
Only the e2e line was checked against a file in this slice; all model numbers come from crate READMEs, a commit message, or the 12 Dec survey and should be verified by the docs groups.

## 5. Decisions and pivots visible in code (dates from code comments / commits)

| Decision | Date | What the code shows | Source |
|---|---|---|---|
| D10 | Sep | 4-bit table GEMV, only `uor-r4-simd` may use `unsafe` | `crates/uor-r4-simd/src/lib.rs:1-8` |
| D11 | Sep | multiplier-free integer serving of `UORLUT01` | `crates/uor-r4-integer/src/stack/mod.rs:1-3` |
| D19 | 15 Oct | object store prototype; "No model integration … follows" | `crates/uor-r4-object-store/README.md` |
| D23/D25/D32 | Oct | lexical ratchets on softmax/matmul/discrete-float | `crates/uor-r4-harness/src/ratchet.rs:20-40` |
| D24/D29/D30 | 13 Oct | vendor boundary; core/integer/lut become facades; historical code preserved, uncompiled | `native_support.rs:1-7`, `native_geometry.rs:1-22`, `third_party/*/UOR-PATCH.md` |
| D37 | Oct | float training allowed for FBS stack in float-train (scanned, zero softmax/matmul sites) | `ratchet.rs:20-25` |
| D80/D81 | 28 Oct | hardware integer multiply/divide allowed in serving | integer README |
| D84 | Oct | CPU dev trainers isolated in `uor-r4-cpu-train` | cpu-train README |
| D85 | 13 Nov | one native integer state, bit-identical train/serve | native-vector README; `butterfly_rotor_v4.rs:6` |
| D94 | 30 Nov | bounded integer dots allowed in routing/KV reads (V4 kvread "claude-457, D94") | `butterfly_kvread.rs:1` |
| D97 | 7 Dec | float/STE training allowed in excluded crates; serving rules unchanged | `ratchet.rs:26-31`; `ste-train/Cargo.toml:22-25` |
| #618 | — | single type identity for uor-foundation across uor-addr/prism/r4 | `Cargo.toml:8-23` |
| #868 | — | vendor yanked arrayref 0.3.9 so κ/CID bytes stay identical | `Cargo.toml:25-37` |
| D90/D91 | Nov | Studio-only exemption to serve a quantized transformer (UORR4V13) | lock file `:316,322` (survey for D-number) |

## 6. What went wrong (code-level)

1. **Geometry not load-bearing in served lines.** M1: 12/19 tables are sparse counts; the transport is a 64-element signed-permutation group on 16 roots (`discrete_d11.rs:378,570,2256`). FBS: learned projections collapsed to exactly one signed gather per block (codex-30). Hopf-MoE: S³ point is a fixed hash, Hopf map unused (`hopf-train/src/model.rs:30-50`). `hopf_metric.rs` exact Q30 Hopf projection unused by every current line. SH mixing exists only as a float-train option. (Stated by sources for FBS; inferred for the others.)
2. **Recall by lookup, not by model.** Served "memory" = lexical sieve, Jaccard reply retrieval, content-readout nearest example, exact turn memory (MECH-20). Learned binding fails (V4 0/256 told facts; M3 0/6 — DOC-CLAIM).
3. **Disjoint lines, no shared core.** V4, D97 and Hopf-MoE share no crate; only M1 and stack share the loopback/tokenizer/UORLUT01 stack. Each new line restarts training, format, server and parity work (dependency graph §1a).
4. **Float-train / integer-serve seams.** Stack: equality is empirical (`stack/mod.rs:8-11`). D97: quantizer hand-mirrored (`ternary-serve/src/lib.rs:80-86`). Hopf-MoE: B2–B4 train/serve mismatches had to be found and fixed in the reference (model.rs header). Only Butterfly V4 removes the seam by training in integers — and V4 is the line with the zero-gradient attention defect (NCQ, DOC-CLAIM).
5. **The rules pushed real work outside the build.** Vendored candle errors on matmul, so float trainers and the transformer baseline live outside the workspace (MECH-28), escaping the ratchets by a whitelist; the default workspace build is the oldest (historical) line.
6. **Lexical enforcement.** Ratchets count identifiers; softmax-family normalisers (Tsallis-16, 1.5-entmax) pass by name; "multiplier-free" was achieved by table-replacing multiplies until D80/D81 (survey: 4.3× energy vs float parent, #1449) (inferred + DOC-CLAIM).
7. **Claim drift in headers.** e.g. exact-SO(2) claim for rounded lifting Givens (`butterfly_rotor.rs:209-213`); SH-mix header honestly records the non-causal leakage; harmonic mix claims a fixed-point served form not found.
8. **Overfit/selection errors.** The served FBS artifact was the most overfit checkpoint (codex-33).
9. **Tokenizer fragmentation.** Two incompatible 4,096 vocabs on main, an 8k pin, and the Hopf-MoE 49,152 vocab; V4 head caps vocab at 4,096 (tokenizer README; `butterfly_v4_chat.rs:26`).

## 7. Links to other groups
- **Casey-allard/R4**: Hopf-MoE trainer ports R4's `train_uor_r4_gpu.py`; G4 parity is against R4's Studio CPU arithmetic (`hopf-train/tests/g4_popcount.rs:1-3`); UOR4 v2 consumer (WebGPU loader) is in R4; R4's tokenizer bug (greedy) contrasts with this crate.
- **Casey-allard/lexlean-r4**: UORR4V13 prebuilt WASM (Studio default model); `uor-r4-mvm` vendored from `lexlean-r4@288e2677`.
- **UOR-Foundation/UOR-Framework** (`uor-foundation`, `-sdk`, `-verify` @51c01382), **uor-addr** (0.2.0 @165b51e3), **uor-prism**: router axis, PrismModel, κ labels, verify_trace.
- **UOR-Foundation/foundry**: Studio shell import (`web/studio`), Prism/Lex specs.
- **R4-Laboratories/kappa-registry**: `xtask/src/kappa.rs`.
- **arXiv 2406.02528 / ridgerchu/matmulfreellm**: D97 architecture. **QuIP# E8P**: B3 codecs. **Odlyzko zeros1**: zeta table. **Furey** (division-algebra programme): Cayley–Dickson/octonion modules.
- **afflom/stitch**: Studio Linux VM / peer transport (survey).

## 8. Glossary additions
- **FBS** (Fractal Block Structure, used here as ordered ternary context + signed-axis transport): in code, the projection `stack_fbs_gather` — gather 8 lanes of an atom and flip signs by code bit 3 (`stack/session.rs:4041`).
- **SpiralCore signed axes**: the 512-byte `AXES` table = 64 signed permutations of 8 coordinates (`discrete_d11.rs:378`, accessor `spiralcore_signed_axes` `:1897`).
- **Orbit roots**: 16 vectors ±2e_i±2e_j (`discrete_d11.rs:570`).
- **19-table trunk**: `lut-discrete-trunk/1` = 4 base + 3 dense + 12 sparse sections.
- **Icosian snap (S1.4)**: nearest of 120 unit icosians (2I) by `A+Bφ` scores (`stack/kernels.rs:1095`).
- **Lifting Givens**: 3-shear reversible rotation with β=−2t/(1+t²) (`butterfly_rotor.rs:205`).
- **Stereographic gate**: g(z)=z²/(1+z²), the project's sigmoid substitute (V4, D97 `rgate`, ste-train).
- **Tsallis-16**: `relu(1+(s−max)/16)^16` normaliser (Hopf-MoE).
- **Hopf phase bias**: learned E×4 matrix on a golden-ratio-hashed S³ point added to MoE router logits.
- **UORTRN01 / UORBFY04 / UOROBJ01 / UOR4 v2 / UR4SESS1-3 / UORMEM01 / UORMVM01 / R4G1 / TLA7**: artifact magics (see MECH entries).
- **D97 training-only crate**: excluded crate whitelisted from ratchets if nothing depends on it (`ratchet.rs:26-31`).

## 9. Coverage

Docs-index slice for this group (72 files under crates/xtask/src-tauri/web/tools/scripts/tests/third_party/data):

| Folder | Files | Read fully | Skimmed | Not read | Reason |
|---|---:|---:|---:|---:|---|
| crates/*/README.md (+object-store PROTOCOL, fixtures README, lut UOR-PATCH) | 27 | 8 (core, integer, discrete, tokenizer, mvm, object-store, lut, native-vector) | 9 (router, cpu-train, wasm-router, + headers of others) | 10 (api, claim-wording, float-train, graph-compiler/format, harness, pod-provider, proof-model, training (43 KB), vision, object-store PROTOCOL/fixtures, wasm-router openai profile) | time; historical/peripheral lines; code read instead |
| third_party/* (README, UOR-PATCH, UPSTREAM) | 15 | 0 | 8 (all UOR-PATCH + UPSTREAM, first 8 lines) | 7 (upstream READMEs) | upstream boilerplate |
| tools/* | 7 | 0 | 3 (lab-runner, uor-knowledge, r4-softmax-trainer heads) | 4 (licenses/NOTICEs, 60 KB softmax-trainer README body) | historical |
| web/** (README, relay, Lex/TeX specs) | 23 | 0 | 2 (lock file lines, worker headers) | 21 (Foundry/Prism Lex specs, identity protocol, relay README) | Foundry/Prism group; brief says summarise |
| data/panels/README.md | 1 | 0 | 1 | 0 | |
| scripts/baselines/README.md | 1 | 0 | 1 | 0 | |
| tests/e2e/reports/e2e_results.json | 1 | summary fields | — | records | historical suite |

Code: per-crate LoC/test counts for all 36 crate dirs (script); Cargo.toml for all crates (script `/home/user/scripts/uor-r4-code/deps.py`); read at cited ranges: discrete_d11.rs, stack/{mod,kernels,session,dialogue_memory}.rs, butterfly_rotor{,_v4}.rs, butterfly_{kvread,attn}.rs, butterfly_v4_chat.rs, wasm_bindgen_exports.rs, uor-chat{,-entry}.rs, loopback.rs, ternary-serve lib, ste-train model/main, hopf-train model/export/config/ops/tests, hopf_metric.rs, octonion.rs, cayley_dickson.rs, sh_mix.rs, harmonic_mix.rs (core + float-train), prime_read.rs, zeta_zeros.rs, b3_e8_codecs.rs head, lattice_table.rs head, tokenizer lib/dialogue, router lib (UOR uses), wasm-router tless_uor.rs, harness ratchet.rs, xtask file list + kappa/stack_audit heads, simd lib head, src-tauri imports. NOT read: uor-r4-training (405k) and uor-r4-core historical tree (438k) beyond greps; graph-* crates; harness beyond ratchet; cpu-train/float-train bodies beyond cited lines; web/studio JS beyond worker headers; scripts/*.py bodies; CUDA kernels (`discrete.cu`, `hopf-train/*.cu`) not read.

## 10. Open questions for Casey
1. Which artifact is the "R4 studio" model you intend to merge back: the Hopf-MoE UOR4 v2 (no server here), Butterfly V4, or D97? The three share no code.
2. Hopf-MoE: the S³ feature hashes `token & 4095` with a 49,152 vocab (12 ids per hash) and never applies π: S³→S². Intended, or a carry-over from a 4,096-vocab design?
3. Is the exact Q30 Hopf projection in `hopf_metric.rs` (Sep) meant to return as the data structure (base point on S² + fibre phase) for routing/memory? Nothing current consumes it.
4. Spherical harmonics appear only as SH sequence mixing on a Fibonacci lattice of positions (`sh_mix.rs`, 1 Dec). Is that the "SH as data structure" you mean, or SH expansion of the Hopf base point of the state?
5. Was any SH-mix / harmonic-mix float-train run recorded (results not found in code)?
6. The FBS projection collapsed to one signed gather per block — do you regard that as success (weightless) or as the failure (no learned capacity)?
7. Should `uor-r4-model-source` (orphan, 32k LoC) and `cayley_dickson.rs` be treated as abandoned?
8. Is the object store (READY, 138 tests, unused by any model) still the intended durable memory for R4 as prime router?
