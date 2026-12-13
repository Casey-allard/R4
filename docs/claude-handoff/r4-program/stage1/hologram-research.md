# Stage 1 — hologram-research (Hologram, hologram-compute, rule30, sigmatics, qortara-logic-plugin, UOR-ASD-STE100, holohub.io, HF HOLOGRAMTECH)

Status: complete (13 Dec 2026). 26 mechanism entries.

## 1. Scope and method

Slice: six repositories plus two non-repo sources.

| Source | Commit read (default branch) | Also read | Docs in index |
| --- | --- | --- | --- |
| Hologram-Technologies/Hologram (repo still named `holospace`; product "Hologram", IDE "Holo Build") | main `4a2a3656` (2026-12-13 00:44Z) | branch `ubuntu/r4-kernel-lift` head `63520448` (2026-12-13 00:58Z), which holds the whole R4 trial and `engine/app` | 702 |
| Hologram-Technologies/hologram-compute | main `ce754f7a` (2026-12-12) | | 216 |
| afflom/rule30 | main `cf8b9926` (2026-11-16) | | 196 |
| helixprojectai-code/sigmatics | main `2a17c22c` (2025-11-07) | | 11 |
| MythologIQ-Labs-LLC/qortara-logic-plugin | main `dff5191e` (2026-12-08) | | 60 |
| markrnd87-cmd/UOR-ASD-STE100 | main `4fb58e3b` (2026-12-11) | | 2 |
| holohub.io | live page, 13 Dec 2026 | | — |
| Hugging Face org HOLOGRAMTECH | hub listing, 13 Dec 2026 | | — |

Method: working trees under `/home/user/src/full/wt/`, history from the bare repos (`git log --all`, `git show <branch>:<path>`). For the R4 trial the main evidence is the 91 commit messages on `ubuntu/r4-kernel-lift` (they carry the measured numbers, because CI logs were not reachable: `gh run list` answered 403 for this session) plus the code and workflow at the branch head. No project code was run. Citations are `<repo>@<commit> <path>:<line>`; `H@trial` = Hologram@63520448 (branch `ubuntu/r4-kernel-lift`), `H@main` = Hologram@4a2a3656, `HC` = hologram-compute@ce754f7a.

People (git author names only): Hologram is written by **humuhumu33** (3,171 commits, with "Claude Opus 5.5" / "Claude Fable 5.2" co-author trailers on ~2,700 of them). hologram-compute: humuhumu33 (725), **Ari** (662), the `kernel-modelled` bot (395), **Alex Flom / Alexander Flom** (273). rule30: **Alexander Flom / Alex Flom** (176) and an `r30-engine` bot (11). sigmatics: **Alex Flom** (12) plus Claude and Copilot agents. qortara: **Kevin Knapp** (114). UOR-ASD-STE100: **Mark Rond** (2). No commit in this slice is by Casey; the slice's only code that is Casey's is the lexlean-r4 runtime the Hologram trial pulls in at a pinned commit.

## 2. Narrative summary

This slice is the **sister-company and collaborator periphery** of the programme, not Casey's own model line. Its centre of gravity is Hologram Technologies (humuhumu33, Ari, Alex Flom), which builds three things on the same UOR substrate Casey uses: a content-addressed compute engine (**hologram-compute**, Mar–Dec 2026), a browser-only verified IDE / web OS (**Hologram**, 20 Nov–13 Dec 2026), and a hub (**holohub.io**, a "drop-in Hugging Face Hub" whose request kernel is a Lean-proved LexLean model). Its shared doctrine is the same as R4's serving doctrine: identity is κ = BLAKE3 (via `uor-addr`), integer arithmetic is the only path whose bytes (and therefore κ) are identical across x86/NEON/wasm (`HC docs/numerics/w8a8.md:186-217`), finite-domain functions become lookup tables, and every rule is a LexLean model proved by Lean's kernel.

The point of contact with R4 is a **two-day trial** (11–13 Dec 2026, branch `ubuntu/r4-kernel-lift`, 91 commits, all by humuhumu33 with Claude Opus 5.5 / Fable 5.2 co-authors). It began (11 Dec 00:30Z) as "lift **R4's** scalar integer kernels into LexLean with UORust; test R4's SIMD128 kernels against them", pulling `Casey-allard/lexlean-r4@fee82f8a crates/wasm/src/holo_geometric_runtime.rs` — the `HoloV13Model` / `HoloTok13` (`UORTK13`) runtime, i.e. the **integer-quantized Qwen3 transformer** that uor-r4 admits only under the Studio-only D90/D91 exemption as `UORR4V13`. Within the same day the trial measured that UORust could lift **0 of 2** R4 kernels, **0 of 4** tokenizer functions and **1 of 29** wrapper functions, wrote its own Qwen3 forward pass in LexLean (BF16 → Q20 weights, Q16 activations, integer exp/softmax/SiLU/RoPE/RMSNorm), and by 12 Dec moved to an **exact-integer Q8_0 GGUF engine** checked token-for-token against llama.cpp. At 12 Dec 23:31Z the model was renamed **"Hologram's engine" (`engine/app`, contract `hologram.engine/1`)**. So the trial's net outcome for R4 is: Hologram *evaluated* Casey's HoloV13 runtime, kept the ideas (float-free wasm audit, integer config reading, κ-prefix state reuse, transformers.js surface, greedy deterministic decoding) and **replaced the runtime with its own proved model**. Hologram's code still calls the pinned lexlean-r4 crate "R4's runtime" / "R4's integer engine", which is the naming conflict with uor-r4's charter (§3.2 no squashing functions, §3.3 no matmul): the thing named "R4" there is a softmax/SiLU integer GEMV transformer.

hologram-compute supplies the "lookup-table inference" story: LUT materialization of every f16/bf16 activation over all 65,536 inputs and of `dequant→activation` over ≤256 quantized values (~27–28×, bit-identical); an early (Mar 2026) **Psumbook LUT-GEMM** with k-means Q4/Q8 codebooks that was parked on a migration branch; a 16-entry swizzle **i4 LUT-tier** W4A8 GEMV (Jul 2026); and an **E8-lattice codebook** VQ tier at 1 bit/weight (Jul 2026, 2.16× i8 when DRAM-bound, slower when cache-warm). Hologram's own Q-COMPUTE study (5 Dec) judged it had no GGUF→tokens path and kept wllama for the in-tab model. The HOLOGRAMTECH Hugging Face org is Hologram's model shelf: 17 re-packaged third-party models (BitNet b1.58, Bonsai 1-bit and ternary, Falcon-E, TriLM, OLMoE, Qwen) as κ-addressed `.holo` objects for its agent "Q"; none is an R4 or UOR-trained model.

The rest of the slice is Alex Flom's and outside collaborators' adjacent work: **rule30** (Oct–Nov 2026) is a Lean/LexLean attack on Wolfram's Rule 30 Problem 1 that keeps a disciplined claim register (`frontier.toml`, refuted routes with decided counterexamples) and an autonomous "engine tick" proof-search loop; **sigmatics** (Oct–Nov 2025) is a TypeScript "Atlas Sigil Algebra" with a 96-class quotient of bytes; **qortara-logic-plugin** is a closed, hosted governance MCP; **UOR-ASD-STE100** is a one-day prose-rule checker app. Their value to the thesis is method (claim register, gate-judged loop) and negative results (why a 96-class quotient cannot be a tokenizer).

## 3. Mechanism entries

### A. The R4 kernel trial in Hologram (11–13 Dec 2026)

### MECH-hologram-research-01: R4 kernel lift with UORust (scalar `dot_i8_group32` / `dot_i4_group32`)
- Aliases / version names: "lift R4's scalar integer kernels into LexLean with UORust"; job `lift` in `r4-kernel-lift.yml`.
- What it is: the two scalar inner kernels of lexlean-r4's runtime, copied as `no_std` while-loop Rust: $d_8(w,a)=\sum_{k<32} w_k a_k$ with $w\in\mathbb{Z}_{8}^{32}$ (i8), $a\in$ i16$^{32}$, accumulated in i32 with wrapping adds; $d_4$ the same over 16 bytes packed `packed[k] = (q[k]+8) | ((q[k+16]+8)<<4)`, i.e. $q\in[-8,7]$ with low nibble = element $k$, high nibble = element $k+16$. UORust v0.4.0 (`uorust project/check`, then `uorust mir/prove` with LexLean 0.4.0) was to translate them into LexLean definitions with proved translation verdicts.
- Problem it targets: a machine-checked scalar reference for R4's integer serving kernels, without hand-writing the LexLean.
- Where: H@trial `kernels-trial/r4-kernels/src/lib.rs:1-35` (same at H@main); workflow `.github/workflows/r4-kernel-lift.yml` job `lift`; source of truth `Casey-allard/lexlean-r4 crates/wasm/src/holo_geometric_runtime.rs:338,390`.
- Evidence: commit `6e20fec0` (11 Dec 20:31Z): "UORust v0.4.0 lifted neither dot kernel (it stops at .wrapping_add and at &), and the proving step had been failing on a flag it does not take, hidden by continue-on-error." Commit `730eed39`: "0 of 2 kernels, 0 of 4 tokenizer functions and 1 of 29 wrapper functions lifted". DOC-CLAIM (commit messages; CI logs not reachable).
- Baseline / control: none (a capability measurement).
- Status: abandoned as a route; replaced by hand-written LexLean models (MECH-03, -09).
- Dates: introduced `ac893f8c` 2026-12-11 00:30Z; last touched `53ab34b3` 2026-12-11 21:42Z.
- Why dropped: UORust's lifter could not handle wrapping arithmetic or references; the MIR path's failure was masked by `continue-on-error: true` (workflow `lift` step "Lift through MIR").
- Depends on / feeds: UORust (UOR-Foundation/UORust v0.4.0), LexLean 0.4.0/0.4.6; feeds MECH-02, -03.
- What went wrong: a gate that cannot fail (`continue-on-error`) hid that the prove step never ran for about 20 hours of commits (00:36Z → 20:31Z). Root cause as stated.
- Open questions: has UORust since gained `wrapping_*` support? (UORust group.)

### MECH-hologram-research-02: SIMD128 differential test against the scalar reference
- What it is: a wasm module exporting R4's own SIMD128 bodies (`i16x8_extend_{low,high}_i8x16`, `i32x4_dot_i16x8`, nibble unpack by `v128_and`/`u8x16_shr`/`i8x16_sub(…,8)`) beside the scalar kernels; a Node harness fills a fixed slot from xorshift32 (seed `0x9e3779b9`) plus two edge cases (all −128/32767 and all 127/−32768) and requires `scalar == simd` for both kernels on N cases (CI: 1,000,000 cases → 2,000,000 comparisons), then times each at 2,000,000 calls to report mega-MAC/s.
- Problem it targets: bit-exactness of the hand-vectorised serving kernel against its scalar meaning.
- Where: H@main and H@trial `kernels-trial/r4-kernels-wasm/src/lib.rs`, `kernels-trial/harness/differential.mjs:1-48`; job `lift` step "Differential test, SIMD against scalar".
- Evidence: the harness exits non-zero on any mismatch (VERIFIED-CODE). The run's result (mismatch count, MAC/s) is not in any commit message or file read: UNVERIFIED. Note the i32 accumulator: worst case $|d_8|\le 32\cdot128\cdot32768=2^{27}$, so wrapping never fires and wrap-equivalence is exact by construction (inferred).
- Baseline / control: scalar kernel.
- Status: live on the trial branch (not on main's CI).
- Dates: `ac893f8c` 2026-12-11.
- Why kept: cheap, strongest available correctness gate for SIMD integer kernels; recommended for uor-r4 in the 12 Dec survey (06-history §ranked pull 2).
- Depends on / feeds: MECH-01, -03; uor-r4 `web/studio/verify_wasm*` (per 06-history, unverified here).
- What went wrong: nothing observed; the proof side it was paired with (MECH-01) never produced a lifted reference, so the "proved scalar oracle" is the hand-written LexLean of MECH-03, which is not formally linked to the Rust.
- Open questions: run results.

### MECH-hologram-research-03: LexLean proofs of the integer dot (`Kernel.DotI4`, `Kernel.DotI8`, `Kernel.DotBytes`, `Kernel.Pick`)
- What it is: LexLean (Lean-checked) definitions over `Nat`: `nibLo b = b mod 16`, `nibHi b = b div 16`, `dot ws xs = Σ w·x`, `dotAcc`; theorems `unpack_rebuilds_byte` ($\text{lo}+16\,\text{hi}=b$), `low_nibble_fits`, `high_nibble_fits` ($b<256\Rightarrow$ hi$<16$), `accumulator_is_the_dot` ($\text{dotAcc}\,ws\,acc\,xs = acc+\text{dot}\,ws\,xs$, by induction), each with declared axioms `{propext, Quot.sound}`. `DotI8` restates the i8 dot over two's-complement bit patterns wrapping at $2^{32}$ "as the lift holds them" (`c567922a`). `Kernel.Pick`: greedy argmax, highest score then lowest id; general theorem "best score is the list's max" (`a51ba7ed`).
- Problem it targets: a proved meaning for the serving kernels and the decoding rule.
- Where: H@main `kernels-trial/lexlean-dot/src/Kernel/DotI4.lex.tex`, `src/Proofs/DotI4.lex.tex:1-60`; on H@trial moved to `engine/app/src/…` (`ef26181b`).
- Evidence: CI job `dot-i4` runs `lexlean verify` with LexLean 0.4.6 pinned by checksum (VERIFIED-CODE for the job; verdict UNVERIFIED — no log). Several commits record LexLean verify refusals that were fixed (`504f8fdd`, `107e783f`, `e0a3070d`: LLV7005 "an Int comparison rests on propext").
- Baseline / control: plain Rust, by test (`tools/dot_bench.rs`, `dot_bytes_bench.rs`).
- Status: live (in `engine/app`).
- Dates: `05cf59d2` 2026-12-11 00:37Z onward.
- Why kept: it is the only formal statement in the trial; it is what "Lean-proved scalar int4/int8 dot reference" means.
- What went wrong / caveat (inferred): what is proved is the arithmetic identity over ℕ and the nibble decomposition; **no theorem relates the LexLean `dot` to the Rust `dot_i4_group32` or to the SIMD body**. That link is by generated-code test and the differential test. The "Lean-proved kernel" phrase in the 12 Dec survey overstates this.
- Open questions: none beyond MECH-01.

### MECH-hologram-research-04: `r4-engine` — lexlean-r4's HoloV13 runtime behind a C ABI, audited float-free
- Aliases: "R4's runtime", "R4's integer engine", `HoloV13Model`, `HoloTok13` (`UORTK13` bytes), `HfRepoHoloStreamCompiler`; uor-r4 calls the same artefact `UORR4V13` (D90/D91).
- What it is: a `cdylib` wrapping `lexlean_r4_wasm::holo_geometric_runtime` at pinned commit `fee82f8a21c344ca4a2acf71e99a4ab606e4aa04`. Exports `begin(config.json, UORTK13 tokenizer)`, `tensor(name,dtype,shape,bytes)` per safetensors tensor (BF16/F16/F32 decoded by integer bit operations into Q24 and compiled in-stream to int4/int8), `finish`, `encode/decode`, `prefill`, `step`, `save_state/load_state`, `kappa`. Decoding: argmax, lowest id on ties, so "a reply is a pure function of the model's bytes and the prompt's tokens". The runtime itself (read in lexlean-r4 for this entry only): integer Qwen3 with per-head q/k norm, SiLU table (`SILU_STEP_LOG2=-8`), SwiGLU with a 256-bit Hamming active-neuron shortlist (`R4-61`), a 512-bit RHT Hamming vocabulary shortlist, 128-bit "Starling Flock" sparse attention selection with a softmax-exponential buffer (`holo_geometric_runtime.rs:1-41,1071-1090`).
- Float audit: build for wasm32+simd128; keep only the 15 exports (`tools/keep-exports.mjs`); `wasm-opt --remove-unused-module-elements`; replace unreachable serde_json/float-printing/`js_sys::Float*Array` bodies by traps (`tools/trap-out.mjs`); re-emit so unused float types vanish; `tools/float-free.mjs` exits 1 on any f32/f64 instruction or type. The patch `r4-patches/apply.sh` moves R4's two observer hooks (`emit_holo_trace_frame`, `emit_holo_stream_delta`, the only float producers) under a new `cfg(observatory)` and adds `from_parts` so no JSON is parsed in-engine.
- Problem it targets: a deterministic, integer-only, device-independent text generator in a browser tab.
- Where: H@main/H@trial `kernels-trial/r4-engine/src/lib.rs:1-230`, `r4-patches/apply.sh`, `tools/float-free.mjs`, workflow job `engine` (`R4_COMMIT` env, `git sparse-checkout set crates/wasm`).
- Evidence: VERIFIED-CODE (pipeline exists and fails closed). Float-free verdict of the final module: UNVERIFIED (no log); the commit sequence `0f737e6b`→`5887f83f` (11 Dec 00:36Z–07:53Z) is a chase of remaining float types, ending with typed-float-array closure shims trapped.
- Baseline / control: none for quality; float count = 0 is the gate.
- Status: still built on the trial branch (jobs `engine`, `lift-engine`, `tiny-e2e`, `real-e2e`), but **superseded as Hologram's canonical engine by MECH-09/-10/-11** (12 Dec).
- Dates: 2026-12-11 00:36Z → present on branch.
- Why superseded: not stated in one sentence; inferred from the sequence: (a) UORust could not lift it (MECH-01), so it could never be a proved model; (b) the real-model run on it "was still in its engine step after 45 minutes with nothing logged" (`9f72618e`, 11 Dec 14:33Z); (c) eight hours later the trial wrote its own forward pass in LexLean (`0afde5af`).
- Depends on / feeds: lexlean-r4 (Casey); feeds MECH-06, -07.
- What went wrong: (1) **Naming.** Hologram's code calls the quantized-Qwen transformer "R4's runtime"; uor-r4's charter defines R4 as "not a transformer… no softmax… no matmul" (`uor-r4 CHARTER.md:9,27,28`) and quarantines this runtime to `web/studio/` (D90, `docs/integration/DECISIONS.md:294`). D91's labels `dense_matmul_ops == 0` and `compute_float_ops == 0` (`DECISIONS.md:295`) describe a model whose every linear layer is an integer GEMV of $\mathbb{Z}$-valued dots (this entry); "no dense matmul" holds only as "no float GEMM". (2) The runtime carries floats in its observer hooks, which a "pure-integer" claim did not cover until the trial cfg'd them off.
- Open questions: did Casey agree to the R4 name on the trial? (also asked in 06-history.)

### MECH-hologram-research-05: Integer reading of `config.json` (`Config.Digits::fixedPoint`)
- What it is: top-level JSON numbers read as text; decimals mapped to fixed point by $\operatorname{round}(m\,2^p/10^k)=\lfloor(m\,2^p+10^k/2)/10^k\rfloor$, "which is also R4's own rule"; proved example "1e-6 in Q48 is 281474977, R4's own constant" (`7a457cef`). Tokenizer.json compiled once per model by a separate converter (`r4-tokenizer`) to UORTK13.
- Problem: remove the last float (serde_json number parsing) from the engine.
- Where: H@main `kernels-trial/r4-engine/src/config.rs:1-80`; `lexlean-dot/src/Config/Digits*.lex.tex`.
- Evidence: VERIFIED-CODE; theorem in `DigitsProofs` (verdict UNVERIFIED).
- Status: live. Dates: 2026-12-11 00:58Z.
- Why kept: a JSON parser in a "no float" engine is a float source; this is the cheapest fix.
- Depends on / feeds: MECH-04.

### MECH-hologram-research-06: κ-prefix conversation-state reuse (UORKV01 → UOR Containers block chain)
- What it is: after prefill of all prompt tokens but the last, save the KV cache; key it by κ(model ‖ prefix token ids); a later prompt loads the longest saved head that is a prefix and prefills only the rest. First layout `UORKV01\0` (lexlean-r4's `HoloPrefixKvCache`: per layer `k_i16, k_scales, k_sig128, v_i16, v_scales`; the 128-bit `k_sig128` are R4's Starling-Flock key signatures); every integer written by `State.Bytes::littleEndian v k` with proved round trip (`decode16 (encode16 vs) = wrap16 vs`, `ac140c31`). From `829a90e5` (11 Dec 12:28Z) a state is cut into UOR Containers blocks (DAG-CBOR head, 262,144-byte payloads, next links) named by the CID of the first block; a tampered byte must make the state refused and the reply unchanged. On `engine/app`, `State.Saved` / `Quant.Resume.extended` write the state in LexLean and continue from it; CI checks that feeding a prompt in two pieces gives the same bytes as all at once (`54399c8d`).
- Problem: amortise the stable system prompt (the agent's rules) across turns, reloads and peers.
- Where: H@main `kernels-trial/r4-engine/src/state.rs:1-80`, `drop-in/transformers.mjs` (`env.states`, `keyOf`); H@trial `engine/app/src/State/Saved.lex.tex`, `Quant/Resume.lex.tex`.
- Evidence: in Hologram's separate in-tab path (wllama, Q-COMPUTE 5 Dec), restoring a κ-kept state made the first token **46× sooner in Chromium (59.3 s → 1.29 s) and 29× in Firefox (720.6 s → 24.6 s)** on a ~1,500-token prefix (`H@main docs/Q-COMPUTE.md:125-140`), VERIFIED-LOG (dated table in repo). For the R4 engine itself: tiny-e2e checks reuse occurs (VERIFIED-CODE), no timing.
- Status: live. Dates: 2026-12-11 07:37Z (R4 engine); 2026-12-05 (wllama path).
- Why kept: largest measured latency win in the slice; security by re-hash plus the memo kernel word (HK-37).
- Depends on / feeds: UOR Containers (afflom/containers), `uor-addr`; MECH-07, -11.
- Open questions: the R4 state includes signatures; restoring under a different runtime build is refused only if the build's label is in the key (it is in the wllama path; the R4 drop-in keys by model id only — inferred risk).

### MECH-hologram-research-07: transformers.js-compatible drop-in over the integer engine, resolving against holohub.io
- What it is: `env`, `pipeline('text-generation', model)`, `AutoTokenizer.from_pretrained`, `TextStreamer` with the call shapes of `@huggingface/transformers`; model ids resolve against `env.remoteHost = https://holohub.io/` with HF routes (`{model}/resolve/{revision}/config.json|tokenizer.json|model.safetensors[.index.json]`); each safetensors tensor is streamed into the engine as it arrives (no ONNX export). Qwen chat template hand-ported (not a Jinja interpreter).
- Evidence: tokenizer fidelity held to `vectors/tokenizer.json` (260 encode, 534 decode, 131 chat rows answered by `@huggingface/tokenizers` and `@huggingface/jinja`, made by "the UORJ session"): **76/82 plain chat rows and 38/49 rows with switches equal** after `fe87b4f5` (rest are tool rows), DOC-CLAIM. On `engine/app` the tokenizer and template became LexLean (`Text.Utf8/Kinds/Split/Bpe/Chat`, `f2042fcb`), held to HF tokenizers in CI.
- Where: H@main `kernels-trial/drop-in/transformers.mjs:1-200`; H@trial same path (16,055 bytes) and `engine/README.md`.
- Status: live (the documented surface of `hologram.engine/1`).
- Dates: 2026-12-11 00:37Z; LexLean tokenizer 2026-12-12 23:38Z.
- Why kept: makes "the open tab is an API" a surface JS tooling already calls; recommended for the uor-r4 Studio in 06-history.
- Depends on / feeds: MECH-04/-11, holohub.io (MECH-20).

### MECH-hologram-research-08: κ-addressed weight streaming (holohub HF routes + Containers blocks + iroh)
- What it is: weights cut into UOR Containers block chains with a κ block list (`shell/kappa-tree.mjs`); in the tab a loader worker fetches 16 blocks at a time, checks CID, next link and size, and hands them to the engine through a shared ring of **128 blocks (32 MB)**, so the page never holds the whole file; ranges are fetched through holohub's resolve URL against a block list holohub pins at `holohub.io/ipfs/` (`c21f722b`). Loader decisions (concurrency, retries, offsets, order) became a LexLean model `Load.Plan.choice` built as `loader.wasm` (`448d00ef`); engine programs themselves are κ objects under a manifest `{kind:"hologram.engine-programs/1", model, programs}` (`d9ccd31d`). iroh probe: a block's BLAKE3 is the iroh-blobs hash unchanged; blocks carried between two endpoints by hash alone.
- Where: H@trial `kernels-trial/tools/browser/{blocks.js,programs.mjs,worker.js}`, `drop-in/holohub-e2e.mjs`, `iroh-probe/src/main.rs`, `engine/app/src/Load/Plan.lex.tex`, `src/Block/Wire*.lex.tex` (one theorem states a block header published in afflom/containers, "bytes and BLAKE3 name compared by hand", `68a0740d`).
- Evidence: VERIFIED-CODE; throughput UNVERIFIED.
- Status: live. Dates: 2026-12-11 12:02Z → 2026-12-12 23:12Z.
- Why kept: device-side verification of untrusted hosts is HoloHub's whole proposition ("Trust the file, not the host").
- Depends on / feeds: MECH-20; relevant to R4 weight distribution (open question in 05-spiralcore and 00-plan).
- Open questions: three hash identities coexist across the programme (HoloHub BLAKE3, Hologram HF objects SHA-256 manifests, UOROBJ01 BLAKE2b-12); see stage 3.

### MECH-hologram-research-09: Hologram's own integer Qwen3 forward pass in LexLean (BF16 path)
- What it is: `Kernel.Norm` (floor integer sqrt by bits; RMSNorm, division toward zero), `Kernel.Softmax` (MECH-12), `Kernel.Activation` (sigmoid, SiLU at $2^{-16}$), `Kernel.Attention` (scaled dot-product, one query), `Kernel.Rope` (integer sine/cosine by range reduction + short series), `Kernel.Layer` (RMSNorm → attention → residual → gated SiLU MLP → residual), `Model.Forward` (embedding, GQA multi-head with per-head norms, RoPE base $10^6$, final norm, argmax), `Model.Cached` (KV cache, one position per new token), `Model.Choice` (score only allowed answer tokens, return index and shares at $2^{16}$). Weights read from BF16 bytes as integers at scale $2^{20}$, activations at $2^{16}$; the matrix product is the exact $\mathbb{Z}$ sum divided by $2^{20}$ toward zero. LexLean renders each production root to Rust (`rust-std`).
- Evidence (all DOC-CLAIM, commit messages): SiLU max error **20.62 units of $2^{-16}$** over $[-12,12]$ (`b2ec23c5`); RoPE at 16 fractional bits drifted to **0.17 by position 4096**, at 30 bits **within 0.00012 of f64 up to position 131,071** (`f57a0264`); "the unpatched generate ran once on 39aed763 (**6 of 6 tokens equal, 628 s**)" vs PyTorch greedy on Qwen3-0.6B real weights (workflow H@trial `.github/workflows/r4-kernel-lift.yml:499`). A hand-written exact fast product (bridge, "written by the inference-router session") answers only where it is shown to give the same integers.
- Baseline / control: PyTorch float model, same prompt, leading-token agreement.
- Status: superseded for serving by the Q8_0 line (MECH-10); kept in `engine/app` as `Model.*`.
- Dates: 2026-12-11 20:18Z → 23:08Z.
- Why it exists: UORust could not lift R4's runtime (MECH-01); writing the model directly in LexLean gives a proved meaning plus generated Rust.
- What went wrong: 628 s for 6 tokens from generated list-based Rust; the speed comes only from hand-written bridges that are "checked against the LexLean model by test only" (`fdaaf498`).
- Depends on / feeds: MECH-03, -10, -12.

### MECH-hologram-research-10: Exact-integer Q8_0 GGUF engine (`Kernel.BlockDot`, `Quant.Forward/Cached/Batch/Resume`) with checked fast kernels
- What it is: llama.cpp's Q8_0 blocks as integers: per block of 32, exact $\sum$ signed byte × input, times the block's f16 scale read exactly as an integer (value × $2^{24}$), divided once per row (`60bfe76f`). Norm gains read from f32 by integer steps. A Rust bridge (`bridge/q8.rs`, `fast.rs`) computes the same sums on the file's undecoded bytes (AVX2; wasm `i32x4.dot_i16x8`), and for each hot list function (`toInt, addVectors, multiplyEach, siluEach, attend, rope, prepHeads, headsOutC`) gives a kernel that performs the same checked integer operations and **declines on any overflow**, so the generated code answers instead. Batched prompt reading (`Quant.Batch`), heads in parallel with rayon (sequential on wasm), wide 64-bit lane block sums, threads via wasm32-wasip1-threads (any thread count gives the same integers).
- Evidence (DOC-CLAIM): gate = tokens equal to llama.cpp's **64 tokens** for "The capital of France is" on Qwen3-0.6B-Q8_0, fixed reference from an AMD EPYC 9V74 runner (`tools/q8_expect.txt`) "since llama.cpp's float result changes with the processor" (`7747c26d`); after fixing an odd-offset scale read "all **600 random products agree**" (`0c24bc2b`); wasmtime in-tab build "to the same 24 tokens at **3.2 tokens a second in one thread**" (`1ff07655`); a 16-bit-planes exact product gave the same 64 tokens but ran at **0.6 vs 3.7 billion multiply-adds/s** for hologram-compute's wide kernel, so it was removed (`4ab4d88c`); random equality tests 3000/600/300/200/400 rounds per kernel passed locally.
- Baseline / control: llama.cpp `llama-simple` (float) on the same file; this is a token-equality gate, i.e. it measures *agreement with a float engine*, not quality.
- Status: live; canonical (MECH-11).
- Dates: 2026-12-12 09:07Z → 2026-12-13 00:50Z.
- Why kept: exact integer semantics give device-independent tokens; Q8_0 files are what users have.
- What went wrong (stated): GGML type id for Q8_0 is 8 not 7 (`0f70cce8`); odd-offset scale read (`7c4cca70`); Node 22's WASI host crashed (Node 24 and Chromium ran) (`effc08b6`). Inferred: equality with a float engine is a moving target across CPUs, hence the frozen EPYC reference.
- Depends on / feeds: MECH-17 (hologram-compute `gemv_i32_i64_omajor`, HC PR 246 merged as `ce754f7a`), MECH-11.

### MECH-hologram-research-11: `engine/app` — "Hologram's engine" and the `hologram.engine/1` contract
- What it is: the LexLean project (module prefix `HologramEngine`) holding MECH-03/-06/-08/-09/-10/-12 and the LexLean tokenizer; service `models()` / `generate({model, revision, messages|prompt, max_new_tokens, onToken, signal})` → `{tokens, prompt_tokens, completion_tokens, finish}`; greedy integer decoding "so any device can recompute a reply and compare"; called by apps only under a capability-gate grant and by Q through the inference router as the on-device provider. Remaining hand-written debt listed as **1,045 lines of bridge** and **342 lines of tab host**, each tagged with the LexLean capability that would remove it.
- Where: H@trial `engine/README.md` (3,479 bytes), `engine/app/production/request.json`.
- Status: live (proposed contract; "serving the contract to Q and apps is the next step").
- Dates: `ef26181b` 2026-12-12 23:31Z.
- Why: "the model becomes engine/app, Hologram's canonical engine model". From here on the word R4 disappears from the commit subjects.
- Depends on / feeds: Hologram inference router, holohub.io.
- Open questions for Casey: does uor-r4's Studio want to serve through `hologram.engine/1` (it would then serve a Qwen transformer, D90-only), or does native R4 need its own contract with the same shape?

### MECH-hologram-research-12: Integer exponential and softmax at $2^{-16}$
- What it is: $e^{-t}$ for $t\ge0$ at scale $2^{16}$: write $t=n\ln2+r$ with $\ln 2 \approx 45426/65536$, evaluate a 6-term nested Taylor series $1-\frac{r}{1}(1-\frac{r}{2}(\dots))$ by integer division, then halve $n$ times (fuel 18); softmax subtracts the max and normalises. Proved examples by `reflexivity`: $e^{0}=65536$, $e^{-\ln2}=32768$, $e^{-1}=24109$ (true $24109.3$), $e^{-30.5}\to0$.
- Where: H@trial `engine/app/src/Kernel/Softmax.lex.tex:1-60`, `SoftmaxProofs.lex.tex:1-40`.
- Status: live in Hologram's engine.
- Relevance: this is exactly the "normalized exponential" uor-r4's charter §3.2 bans everywhere; lexlean-r4's runtime also keeps a softmax-exponential buffer (`holo_geometric_runtime.rs:1088`). Any claim that the Studio's Qwen path is "R4" contradicts the charter in substance, not only in name.

### MECH-hologram-research-13: In-tab local model (wllama, Qwen2.5-Coder-0.5B Q4_0) and Q's provider routing
- What it is: Hologram's tab-completion model is a pinned GGUF on wllama 4.0.0; remote agent models via Featherless (Qwen3-Coder-Next, GLM-5.3-Flash). Q-COMPUTE (5 Dec) decided "Keep wllama for the local model": hologram-compute "has fast decode kernels but no way to go from a GGUF file to tokens".
- Evidence: 8-token completion p50 **75 ms Chrome WebGPU, 95 ms Chromium 4 threads** (`H@main agent/BRIEF.md:40`); κ-prefix restore numbers in MECH-06; Featherless first text 2.1–2.8 s (`docs/AGENTS-INSIDE.md:679`). VERIFIED-LOG (dated tables), single machine.
- Status: live (until `hologram.engine/1` is wired).
- Why: an engine without a graph, tokenizer and sampler is weeks away from tokens (Q-COMPUTE §1).
- Depends on / feeds: MECH-06, -14…-18.

### B. hologram-compute (Mar–Dec 2026): lookup tables, integer decode, κ-memo

### MECH-hologram-research-14: LUT materialization over finite quantum domains
- Aliases: "compute once, look up forever"; Prism quantum levels Q0 (byte, 256) / Q1 (16-bit, 65,536); "LUT ring".
- What it is: a pure function $f:D\to C$ with $|D|$ small is replaced by its table, built from the reference implementation so the table is bit-identical. f16/bf16 transcendentals (sigmoid, tanh, GELU, SiLU, exp, erf): `[u16; 65536]`, 128 KB, L2-resident. Byte activations: `[u8;256]`. Fused `Dequantize → activation`: $g(q)=\text{act}((q-z)\cdot s)$ depends only on the quantized code $q$, so it densifies to ≤256 entries (16 for i4) "keyed on realized information content rather than storage width". f32 is not tabled (4 GB).
- Where: HC `README.md:111-126`; `crates/hologram-compute/src/cpu/lut.rs`; `site/src/content/docs/reference/lut-ring.mdx`.
- Evidence: **bf16 GELU over 1M elements ≈712 µs vs ≈20 ms computed (~28×)**, dequant+activation **~27×**, both bit-identical (README; lut-ring.mdx). DOC-CLAIM (benches exist: `lut_activation`, `dequant_activation`).
- Baseline: computed `widen → transcendental → narrow`.
- Status: live. Dates: first commit `a66fb259` 2026-03-05 (21 activation tables, Q0); Q1 tables `fca55217` 2026-03-05.
- Why kept: exact and large; it is the honest form of "LUT inference" — **it covers activations only, not matmul or attention** (Hologram's own reading, `H@main docs/Q-COMPUTE.md` table row "Finite functions as tables").
- Depends on / feeds: UOR byte-ring identity (MECH-19). Relation to R4: R4's `.uorlut` / UORLUT01 serving and M1's "19-table integer lookup" base (uor-r4 `docs/program/ARCHITECTURE-GAP-ANALYSIS.md:13`) are a *different* use of tables (the model itself is tables); hologram-compute's tables are a speed path for a conventional graph (inferred contrast; for stage 4).

### MECH-hologram-research-15: Psumbook LUT-GEMM with k-means Q4/Q8 codebooks (parked) → i4 LUT-tier W4A8 GEMV (landed)
- What it is: (Mar 2026) weights k-means-quantized to 16 or 256 centroids; per activation, a "psumbook" of partial sums per centroid so a dot becomes lookups and adds (`MatMulLut4/8` tape kernels, `WeightCache`); later the migration branch grew "orbit compression, psumbook, fiber-ordered radix… dihedral MAC compression, non-uniform codebooks" (~2,900 lines). (Jul 2026) only the piece the decode bandwidth budget needed landed on main: `matmul_i4_pc_omajor`, packed-i4 W4A8 GEMV where the weight "multiply" is an in-register 16-entry table lookup (`i8x16_swizzle` on wasm, `vqtbl1q_s8` on NEON), then the same exact i8 dot pipeline.
- Where: HC `specs/plans/008-enum-dispatch-lut-gemm.md`; `specs/plans/077-decode-residual-browser.md:216-270`; commits `fca55217` (Ari, 2026-03-05), `a5d0b8e0` (2026-03-20), `fc6738eb` (Alex Flom, 2026-07-07).
- Evidence: W4A8 streams 5.9–7.2 GB/s of int4 bytes; at the DRAM-saturated 7B shape with 3 workers + main, **W4A8 1,434 µs vs W8A8 1,551 µs** while resident weights halve (plan 077, DOC-CLAIM). Earlier: Conv2dLut4 was the bottleneck needing a native Q4 LUT-GEMM Metal kernel (`fc6691ab`, 2026-04-15).
- Status: Psumbook/orbit LUT-GEMM **superseded/parked** ("remains available on the migration branch as a future sprint"); i4 LUT tier live.
- Why dropped: "in an architecture main no longer has… Rather than port that whole surface, we landed the piece the decode residual actually names" (plan 077). Inferred: once decode is memory-bound, what matters is bytes streamed, and a bit-exact integer dot beats a codebook-sum when the codebook is uniform.
- Depends on / feeds: MECH-16, -17; hologram-ai (separate repo, not in slice).

### MECH-hologram-research-16: E8-lattice codebook VQ tier (`e8cb`, 1 bit/weight)
- What it is: each 8-D weight subvector is one `u8` index into a ≤256-entry codebook of E8 lattice points ("QuIP#-style"), so 8 weights per byte; indices expand through a codebook LUT pre-widened to i16 into the same exact-i32 W8A8 dot (`cvtepi8→madd` / `i32x4_dot_i16x8`); `group_dim = 8` "because E8 is an 8-dimensional lattice and one index names one lattice point (definitional, not a knob)". The shipped codebook is a fixed backend table `E8_CODEBOOK`; "a real per-model learned codebook would flow as a constant operand".
- Where: HC `crates/hologram-compute/src/quant_tier.rs:16-40,171-180`; `crates/hologram-types/src/dtype_id.rs:69-74` (`E8CB=11`, `E8CB_MAX_ENTRIES=256`); commit `b3bd4394` (Alex Flom, 2026-07-09).
- Evidence: "VQ wins only when memory-bound — large model streamed from DRAM: **e8cb 2.16× i8 native, 1.39× wasm**; when weights stay cache-warm it is gather-compute-bound and i8 wins" (commit body). Cross-lane hash `787ccdc1…` identical for i8/i4/e8cb on AVX2/NEON/wasm (`docs/numerics/w8a8.md:205-207`). DOC-CLAIM. No model was quantized to e8cb in anything read: no accuracy number exists.
- Status: live as a kernel tier; never-run on a real model (as far as read).
- Why kept: "The 8× smaller weights are the browser memory/download lever regardless."
- Relevance (for stage 4): this is the one place in the ecosystem where E8 geometry is used as a *weight data structure for quantization*; R4's charter names E8/H4/icosian rotations. It is post-training VQ, not QAT.
- Open questions: who chose the 256 points (240 roots + 16?), and did Casey's line consider E8 VQ for R4 weights?

### MECH-hologram-research-17: Integer W8A8 as the only machine-independent κ path (cross-lane bit-exactness)
- What it is: integer addition is associative and commutative, so any tiling, thread partition or lane order gives the same integer; f32 with FMA (x86/NEON) vs no FMA (wasm SIMD128) gives different bytes. Golden outputs pinned and checked on AVX2, NEON (qemu) and three wasm tiers. Exact wide kernel `gemv_i32_i64_omajor` (HC PR 246) used by Hologram's engine.
- Evidence: `m=3 k=64 n=24`: f32 matmul hash `daefa683…` (x86, NEON) vs `975651da…` (wasm); i8/i4/e8cb `787ccdc1…` on all (HC `docs/numerics/w8a8.md:205-217`). VERIFIED-CODE (goldens in tests), DOC-CLAIM for the table.
- Status: live. Dates: 2026-07-09/12.
- Why kept: "A consumer whose V&V is byte-exact across native and browser must run the integer path. That is the practical reason W8A8 exists, beyond bandwidth." This is the strongest written argument in the ecosystem for R4's D97 rule (train in float, serve in integers).
- Depends on / feeds: MECH-10, -16; uor-r4 D11/D97.

### MECH-hologram-research-18: κ-memo / content-addressed execution and the `.holo` archive
- What it is: every value carries a UOR-ADDR κ label; a node is labelled from its op and input labels and skipped when held; a whole graph's outputs are kept by input labels (LRU 1,024). `.holo` v4 archive checked by a BLAKE3 footer. Later (Jul 2026 "consolidation", `specs/refactor/`, `specs/holospaces/`) extended to a portable substrate (KappaStore, container runtime, κ-XOR Kademlia DHT, deterministic emulators); Nov–Dec 2026 work is mostly LexLean-modelled Linux kernel units (crc16, crc32c, vsock) in a lockstep harness (`vv/kernel/README.md`), not ML.
- Evidence: memo hit **8-op chain 584 µs cold → 150 ns** (`BENCHMARKS.md:8-13` as cited by Q-COMPUTE); decode GEMV 1×896×4864 in **263 µs (16.6 GB/s)** single-thread wasm; pool 4.06× (`BENCHMARKS.md:106-113,564-582`); DOC-CLAIM. No end-to-end tokens/s anywhere in hologram-compute (Q-COMPUTE).
- Status: live.
- Depends on / feeds: `uor-addr`, uor-foundation; MECH-06/-08.

### MECH-hologram-research-19: UOR byte-ring (ℤ/256) primitives as compute ops; UOR-observable compression plan
- What it is: the first hologram-compute commit implements uor-foundation's `Ring`, `Datum`, `Address` traits for bytes: `ByteRing` (ℤ/256ℤ), involutions Neg/Bnot, Q0 unary tables "stratum, curvature, domain, rank", Q0 arithmetic tables (add, sub, mul, pow, gf2_mul, gf3_mul). Plan 006 proposed lossless compression from UOR observables (stratum partitions, ring-differential coding in ℤ/256, orbit-torus blocking, rANS), motivated by the Landauer limit.
- Where: HC commit `a66fb259` (Ari, 2026-03-05); `specs/plans/006-uor-compression-implementation.md`.
- Evidence: 108 tests at first commit (commit body). The compression crate "exists but is empty" at plan time; no result read. DOC-CLAIM.
- Status: Q0 tables live inside LUT path; compression plan never-run (as far as read).
- Relevance: this is the same byte-level UOR algebra (stratum = popcount classes, involutions) that sigmatics' 96-class map quotients (MECH-24). It is the ecosystem's "data structure" at byte level; it is **not** the Hopf/S³→S² structure of R4.

### C. Distribution and models

### MECH-hologram-research-20: holohub.io hub kernel
- What it is: "A drop-in Hugging Face Hub whose every decision is proved in Lean"; the page's app is `holo://hub-kernel` from `Hologram-Technologies/hub`: "Decides how a decentralized model hub answers one file request, and whether bytes a source sent may be delivered. Send the 104-byte facts of a resolve request or the 81-byte expected and observed digest and size; it answers three bytes: the answer code, the source slot (4 for none) and the ETag kind." Claims "Never hands a tool bytes that do not match, and never tells a missing repository from a private one"; "109 of 109 examples give their proved answers in your browser"; app label `blake3:536fe964…c0f3`.
- Where: https://holohub.io/ and /app/ (Firecrawl scrape 13 Dec 2026, cache of 12 Dec 23:23Z); Hologram's i18n study `H@main docs/HOLOHUB-WORDS.md` (≈860 site sentences; translations admitted by a LexLean `words/app` kernel).
- Evidence: page text (DOC-CLAIM). Used live by the trial: Qwen3-0.6B (BF16 1.5 GB and Q8_0 GGUF) fetched through holohub with HF routes; holohub pins κ block lists for `Qwen/Qwen3-0.6B` (not yet the GGUF repo) (`c21f722b`, workflow line 699).
- Status: live. No R4 weights hosted (none seen).
- Relevance: the candidate distribution channel for R4 weights flagged in 00-plan and 05-spiralcore. Constraint found: it serves HF-shaped repos; a custom format (UORLUT01 / UOROBJ01) would have to be laid out as HF files.

### MECH-hologram-research-21: Hugging Face org HOLOGRAMTECH — κ-object re-packagings of third-party low-bit models
- What it is: 17 models, 4 static Spaces (`hologram`, `q`, `q-live`, `bonsai-kappa-stream`), 0 datasets (listing 13 Dec 2026). Models: `q-bitnet-2b` (+`-b3`), `q-falcon-e-1b/3b`, `q-trilm-3.9b`, `q-dream-7b`, `q-qwen-coder-7b`, `q-olmoe-1b-7b`, `q-bonsai-8b`, `q-bonsai-8b-speaking`, `q-bonsai-27b`, `q-ternary-bonsai-1.7b`, `q-qwen2.5-1.5b-instruct` (+`-q4`), `q-voice`, `q-pocket-tts`, `holo-messenger-shell`. Dates 3 Jul–16 Nov 2026. Each is a base model "re-encoded into Hologram's content-addressed `.holo` format so they stream, one verified block at a time, into Q", e.g. BitNet b1.58 2B4T as "t2 · 1.58-bit ternary · 0.69 GB", manifest of SHA-256-named gzip blocks, identity `did:holo:sha256:fcf8…5412`.
- Evidence: `q-ternary-bonsai-1.7b` card: ternary {−1,0,+1} with one scale per 128 weights, sign plane + nonzero plane; "Nothing is re-quantized"; **85–114 tokens/s** on a Radeon 8050S iGPU in Chromium WebGPU, 0.31–0.45 s TTFT with cached system-prompt state, "Four of five outputs byte-identical to llama.cpp's WebGPU build" (card, DOC-CLAIM). `q-bitnet-2b` 4.0K downloads.
- Status: live; Hologram's Q engine (WebGPU, separate from the integer `engine/app`).
- Relation to R4/UOR: **none of these is an R4 or UOR-trained model**; they are Microsoft/Prism-ML/TII/Qwen weights. They show the low-bit (1-bit, 1.58-bit) serving targets the Hologram side runs today, which is the comparison class for R4's ternary/QAT ambitions. Whoami for this session is `caseyallard`, not a HOLOGRAMTECH member (stage 0).
- Open questions: confirm the org belongs to Hologram Technologies (the cards link gethologram.ai and github.com/Hologram-Technologies, so very likely).

### D. Adjacent research and governance repos

### MECH-hologram-research-22: Claim register `frontier.toml` (rule30)
- What it is: a TOML register of every claim with `id`, `status ∈ {open, proved, refuted, observed}`, `statement`, `lean` (the kernel-checked declaration), `lexeme` (LexLean glossary entry), `since`, `note`, `depends` (a DAG rooted at `problem1`). Refuted routes are kept with the decided counterexample or measurement (e.g. `q-adic-descent`: "qOrder(E_t) is distributed like a random polynomial…"; `front-slack-descent`: "Increases on most steps of every class"). Edited only through `bin/r30 frontier`; the axiom set `{propext, Quot.sound}` is enforced on every authored theorem, `Classical.choice` rejected by script.
- Where: rule30@cf8b9926 `frontier.toml` (115 claims: **78 proved, 17 refuted, 11 observed, 9 open**), `rule30-lexlean/STRATEGY.md` (3,187 lines), `scripts/check_no_choice.py`.
- Evidence: VERIFIED-CODE (counts by script over the file). Headline honesty: "Problem 1 remains unproved" (README:9); the one remaining obligation is `Rule30UOR.LeftBand.EightAperiodic` (claim `aperiodic-compensation`), stated equivalent to Problem 1.
- Status: live. Dates: `problem1` since 2026-10-25; repo 2026-10-27 → 2026-11-16.
- Why it matters to R4: uor-r4 records mechanisms as prose cards and decisions; this register makes every claim's status, its checker and its dependency explicit and machine-editable, and keeps refutations as first-class rows. 00-plan and 06-history recommend it for uor-r4's mechanism ledger.
- Depends on / feeds: LexLean, Wolfram Institute Rule 30 Prize Kit (vendored `Rule30PrizeKit/`, choice-using proofs reproved constructively in `Rule30UOR.KitConstructive`); UOR-Framework ring invariants (STRATEGY §"UOR-Framework invariants applied (2026-10-24)": ring ℤ/2ⁿ, involutions neg/bnot, `succ = neg ∘ bnot`, Witt carry algebra).
- What went wrong: nothing in the register; the mathematics stalls at one open equivalence.

### MECH-hologram-research-23: The rule30 "engine tick" — gate-judged autonomous proof search with integer strategy weights
- What it is: a GitHub Actions job every 30 minutes runs one deterministic cycle: `base → build → induction (sequences, discover: new relations become observed claims) → pruning (audit) → deduction (deduce.py within budget) → learning → hypotheses (certified root mint) → gate (pre-commit gate, push only if origin/main is still the base; never force)`. Budget "homeostasis": the gate's share reserved first; a cut stage is a lower bound, not a duration; an idle tick commits nothing and settles the commit. Learning is a LexLean certified root: per (strategy, family) weight $w\in[1,16]$, start 8, `learn w success = success ? min(w+2,16) : max(w−1,1)`; `learnAll` folds outcomes; theorems `learnAllFixture`, `learnAllFixtureBounded` (`rule30-api/src/Engine.lex.tex:524-562,817-827`).
- Where: rule30@cf8b9926 `tools/r30/engine.py:1-60` (docstring), `.github/workflows/engine.yml`, `rule30-api/model/engine.toml` (ledger), `rule30-api/model/hypotheses.toml`.
- Evidence: ledger has 102 attempts (outcomes: 75 ok, 62 failed, 36 proved, 11 committed, 4 known, counting all outcome fields). The bot `r30-engine` committed **ticks 1–11 (1–2 Nov 2026), every one "0 proved, 0 known to the library, 0 refuted, 0 new relations observed"**, ticks 2–11 minting 12–16 hypotheses each (git log `--author=r30-engine`). VERIFIED-LOG (commit subjects).
- Baseline / control: none.
- Status: built and ran; no tick after 2 Nov appears in history (inferred: switched off or idle-settled).
- Dates: introduced 2026-11-01 (Alexander Flom, three commits).
- Why kept/dropped: not stated. Inferred: the loop is sound plumbing (bounded integer bandit over strategies, gate as judge) but found nothing on a problem whose frontier is one hard equivalence.
- Relevance: this is the template the 12 Dec survey proposed for uor-r4's mechanism search ("autonomous, kernel- or gate-judged search loop with integer Hebbian strategy weights"). The negative result (11 empty ticks) is the honest calibration: such a loop is useful for breadth on many cheap, gateable hypotheses, not for one deep open claim.

### MECH-hologram-research-24: Sigmatics' 96-class byte quotient (≡₉₆) — why it cannot be a tokenizer
- What it is: `C(b) = 24·h₂ + 8·d₄₅ + low₃` with $h_2=(b_7,b_6)\in\{0..3\}$, $d_{45}\in\{0,1,2\}$ from $(b_4,b_5)\in\{00,10,01\}$, $low_3=(b_3,b_2,b_1)$; **$b_0$ is ignored and $(b_4,b_5)=(1,1)$ is merged into $d_{45}=0$** (verified: byte `0x30` → class 0, same as `0x00`, in `docs/byte_to_class_mapping.csv`). Transforms R (quarter-turn on $h_2$), $T_k$ (twist on $\ell$), M (mirror $d$: 1↔2) act as class permutations. "Belt" addressing $256\lambda+b$, 48 pages = 12,288 slots. SGA = Cl₀,₇ ⊗ ℝ[ℤ₄] ⊗ ℝ[ℤ₃] (per 06-history; not re-read).
- Where: sigmatics@2a17c22c `docs/atlas_sigil_algebra_formal_specification_v_1.md:9-17,50-56`; `docs/byte_to_class_mapping.csv`.
- Evidence (computed here from the CSV): 96 classes; **64 classes of 2 bytes and 32 classes of 4 bytes**. For uniform bytes the class carries $64\cdot\frac{2}{256}\log_2 128 + 32\cdot\frac{4}{256}\log_2 64 = 3.5+3 = 6.5$ bits, so **1.5 bits per byte are destroyed**. VERIFIED-CODE.
- Why it cannot be a tokenizer: a tokenizer must be injective on the byte stream (decode∘encode = id); $C$ is 2- or 4-to-1, and `rep(i)` returns a fixed representative ($b_0=0$), so e.g. every odd byte decodes to the even byte below it and every `0b..11....` byte decodes to `0b..00....`. Any text model over classes cannot reproduce its input. It also does not shorten sequences (one class per byte), so it gives no compression either.
- Status: stale (last commit 2025-11-07, Alex Flom). uor-r4 already filed it: "conceptual donor… Equal cardin[ality]…" (`uor-r4 archive/integration/geometric-attention-research-2026-09/local-research.md:17`).
- Depends on / feeds: same byte-ring/involution vocabulary as MECH-19 and rule30's UOR-Framework invariants; "Atlas" is also the name of a planned hologram-compute backend ("Atlas ISA", HC `specs/adrs/043-…:33`) and of `afflom/UOR-Atlas-UTQC` (HC BDD design doc). Not used by any model line read.

### MECH-hologram-research-25: Qortara Logic governance plugin (closed hosted MCP)
- What it is: a Claude Code plugin with five skills (`qortara-orient, -govern, -deliver, -assure, -improve`), subagents and hooks; the engine is a hosted MCP at `https://api.qortara.com/mcp` behind OAuth with an email code at `auth.qortara.com`; "The public plugin contains no local Qortara engine".
- Where: qortara-logic-plugin@dff5191e `README.md:1-80`, `skills/`, `references/` (14 files).
- Evidence: release tooling and tests only; engine not inspectable. DOC-CLAIM.
- Relevance: Hologram records maintainer decisions with it (`H@main docs/qortara/governance-actions/`, first 2026-11-26). Nothing in R4 depends on it. No UOR or Hologram mention inside the plugin.
- Status: live product; author Kevin Knapp. Not recommended (closed dependency).

### MECH-hologram-research-26: UOR-ASD-STE100 prose auditor
- What it is: a Google AI Studio React/TypeScript app adapting ASD-STE100 Issue 9 (Jan 2025) as Tier 1 (procedural: `AGENTS.md`, `CHARTER.md`, `SECURITY.md`…) and Tier 2 rules, plus a "Unified UOR Technical Dictionary" naming `uor-r4` among four target repos. Motivation (README §1): agents misread passive, synonym-laden governance prose and "skip verification holds".
- Where: UOR-ASD-STE100@4fb58e3b `README.md`, `src/core/*`, `src/data/prismRepoFiles.ts`.
- Evidence: 2 commits on 2026-12-11 by Mark Rond. The claimed "`SteAuditor.holo` modeled in LexLean 1.2 and proved sound" and the Vale package exist only as template strings in `src/data/prismRepoFiles.ts` (confirmed: `SteAuditor` appears there as data). DOC-CLAIM, unbacked.
- Status: proposed. Relevance: an advisory Tier-1 lint on uor-r4's holds is cheap; nothing here is reusable code.

## 4. Results table

| # | Metric | Value | Baseline | Model / line | Date | Source | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | UORust lift coverage of R4 runtime | 0/2 kernels, 0/4 tokenizer fns, 1/29 wrapper fns | — | lexlean-r4@fee82f8a via UORust v0.4.0 | 2026-12-11 | H@trial commits `730eed39`, `6e20fec0` | DOC-CLAIM |
| R2 | SIMD128 vs scalar dot mismatches | not recorded (gate: 0 on 2,000,000 comparisons) | scalar | R4 `dot_i{4,8}_group32` | 2026-12-11 | `kernels-trial/harness/differential.mjs` | UNVERIFIED |
| R3 | Real-model run on R4 engine | still in engine step after 45 min, no log | — | Qwen3-0.6B BF16 via R4 runtime | 2026-12-11 | `9f72618e` | DOC-CLAIM |
| R4 | SiLU max error | 20.62 × 2⁻¹⁶ on [−12,12] | f64 | LexLean `Kernel.Activation` | 2026-12-11 | `b2ec23c5` | DOC-CLAIM |
| R5 | RoPE error | 0.17 at pos 4096 (16 frac bits) → ≤0.00012 to pos 131,071 (30 bits) | f64 | LexLean `Kernel.Rope` | 2026-12-11 | `f57a0264` | DOC-CLAIM |
| R6 | Greedy tokens equal, generated LexLean Rust | 6/6 tokens, 628 s | PyTorch float greedy | `Model.Cached` BF16, Qwen3-0.6B | 2026-12-11 (`39aed763`) | workflow H@trial line 499 | DOC-CLAIM |
| R7 | Exact product throughput | 16-bit planes 0.6 vs wide kernel 3.7 ×10⁹ MAC/s (same 64 tokens) | each other | Hologram engine bridge / HC PR 246 | 2026-12-12 | `4ab4d88c` | DOC-CLAIM |
| R8 | Random product equality after scale fix | 600/600 | generated LexLean code | Q8_0 bridge | 2026-12-12 | `0c24bc2b` | DOC-CLAIM |
| R9 | In-tab wasm decode speed | 3.2 tok/s, 1 thread, wasmtime, same 24 tokens | llama.cpp tokens | Q8_0 engine | 2026-12-12 | `1ff07655` | DOC-CLAIM |
| R10 | Q8_0 token gate | 64 tokens equal to fixed llama.cpp reference (EPYC 9V74) | llama.cpp float | Q8_0 engine | 2026-12-12 | `7747c26d`, `tools/q8_expect.txt` | DOC-CLAIM (gate defined; pass not seen) |
| R11 | Tokenizer/template fidelity (JS drop-in) | 76/82 plain chat rows, 38/49 rows with switches | HF tokenizers + jinja | drop-in tokenizer | 2026-12-11 | `fe87b4f5` | DOC-CLAIM |
| R12 | κ-restored KV first token | Chromium 59.3 s → 1.29 s (46×); Firefox 720.6 s → 24.6 s (29×) | cold prefill | wllama Qwen2.5-Coder-0.5B Q4_0 | 2026-12-05 | `H@main docs/Q-COMPUTE.md:125-140` | VERIFIED-LOG (repo table) |
| R13 | Tab completion p50 (8 tokens) | 75 ms Chrome WebGPU; 95 ms Chromium 4 threads | — | same | ≤2026-12-05 | `agent/BRIEF.md:40` | VERIFIED-LOG |
| R14 | Shell latency / edit-to-verdict | 74 ms returning (Chromium); edit→Lean verdict 298 ms Chromium, 1,139 ms Firefox | target 1,000 ms | Hologram shell | 2026-11-21 / 12-03 | `H@main README.md` Measured | VERIFIED-LOG |
| R15 | Shell tests | 844: 810 pass, 31 skip, 3 fail | — | `shell/` | 2026-12-03 @`8d53f20` | `H@main README.md` | VERIFIED-LOG |
| R16 | LUT activation | bf16 GELU 1M elems ≈712 µs vs ≈20 ms (~28×), bit-identical | computed | HC LUT | 2026 | HC `lut-ring.mdx`, README:118 | DOC-CLAIM |
| R17 | Dequant→activation LUT | ~27× | unfused | HC | 2026 | HC README:123 | DOC-CLAIM |
| R18 | E8-codebook GEMV vs i8 | 2.16× native, 1.39× wasm (DRAM-bound); slower cache-warm | i8 W8A8 | HC `e8cb` | 2026-07-09 | HC `b3bd4394` | DOC-CLAIM |
| R19 | Cross-lane output hash | f32: x86=NEON≠wasm; i8/i4/e8cb identical `787ccdc1…` on all | — | HC W8A8 | 2026-07 | HC `docs/numerics/w8a8.md:205-207` | VERIFIED-CODE (goldens) |
| R20 | W4A8 vs W8A8 at 7B shape, 3 workers+main | 1,434 µs vs 1,551 µs; half resident bytes | W8A8 | HC i4 LUT tier | 2026-07-07 | HC plan 077 | DOC-CLAIM |
| R21 | int8 decode GEMV wasm 1 thread | 1×896×4864 in 263 µs (16.6 GB/s); pool 4.06× on 1×1536×8960 | serial | HC | ≤2026-05 | HC `BENCHMARKS.md:106-113,564-582` (via Q-COMPUTE) | DOC-CLAIM |
| R22 | κ-memo hit | 8-op chain 584 µs → 150 ns | cold | HC | ≤2026-05 | HC `BENCHMARKS.md:8-13` | DOC-CLAIM |
| R23 | Ternary Bonsai 1.7B in browser | 85–114 tok/s; TTFT 0.31–0.45 s (cached state); 4/5 outputs byte-identical to llama.cpp WebGPU | llama.cpp WebGPU | HOLOGRAMTECH `q-ternary-bonsai-1.7b` (Radeon 8050S) | ≤2026-11-14 | HF card | DOC-CLAIM |
| R24 | rule30 claim register | 115 claims: 78 proved, 17 refuted, 11 observed, 9 open | — | rule30 | 2026-11-16 | `frontier.toml` | VERIFIED-CODE |
| R25 | rule30 engine ticks | ticks 1–11: 0 proved, 0 refuted, 0 new relations; 12–16 hypotheses minted per tick (2–11) | — | r30 engine | 2026-11-01/02 | git log `--author=r30-engine` | VERIFIED-LOG |
| R26 | Sigmatics information loss | 256 → 96 classes (64×2, 32×4 bytes); 6.5 bits kept, 1.5 bits/byte lost | identity | ≡₉₆ | 2025-10 | computed from `byte_to_class_mapping.csv` | VERIFIED-CODE |
| R27 | holohub hub kernel examples | 109/109 give proved answers in browser | — | `holo://hub-kernel` | 2026-12-12 cache | holohub.io/app | DOC-CLAIM |

## 5. Decisions and pivots

| Date (UTC) | Decision / pivot | Owner | Reason (quoted) | Source |
| --- | --- | --- | --- | --- |
| 2026-03-05 | hologram-compute starts as a LUT engine over the UOR byte ring; LUT-GEMM (Psumbook, k-means Q4/Q8) for inference | Ari | "core LUT engine… ByteRing (Z/256Z) implementing uor-foundation Ring trait"; "LUT-GEMM for AI model inference" | HC `a66fb259`, `fca55217` |
| 2026-03-22 | Model architecture, tokenizer, sampler assigned to a separate `hologram-ai`; hologram is "an O(1) compute acceleration runtime" | (spec) | "hologram → hologram-ai Handoff Spec… supersedes ADR-0001" | HC `specs/docs/hologram-ai-handoff.md:1-12` |
| 2026-07-07 | Do not port the full orbit/psumbook LUT-GEMM; land only the i4 swizzle tier | Alex Flom | "Rather than port that whole surface, we landed the piece the decode residual actually names" | HC plan 077:216-270 |
| 2026-07-09 | Add E8-codebook VQ tier; keep despite losing when cache-warm | Alex Flom | "The 8× smaller weights are the browser memory/download lever regardless." | HC `b3bd4394` |
| 2026-07-09/12 | Integer path is the only κ-stable path across lanes | (doc) | "A consumer whose V&V is byte-exact across native and browser must run the integer path." | HC `docs/numerics/w8a8.md:216` |
| 2026-11-01 | rule30 runs its own research on Actions (engine tick) | Alexander Flom | "The engine: afflom/rule30 does its own research on GitHub Actions" | rule30 git log |
| 2026-12-05 | Keep wllama for Hologram's local model; do not adopt hologram-compute as LLM engine | Hologram (Q-COMPUTE study) | "hologram-compute… has fast decode kernels but no way to go from a GGUF file to tokens… Swapping engines would take weeks and promises no speedup." | `H@main docs/Q-COMPUTE.md:9-12` |
| 2026-12-11 00:30 | Trial: lift R4's scalar kernels and test R4's SIMD128 against them; trial branch only | humuhumu33 | "Trial branch only; nothing is wired into Hologram." | `ac893f8c` |
| 2026-12-11 00:58 | Engine parses no JSON so it has no floats | humuhumu33 | "the engine reads no JSON, so it has no floats" | `7a457cef` |
| 2026-12-11 12:28 | Saved state named by Containers CID, not BLAKE3 of raw bytes | humuhumu33 | "The drop-in no longer names a state by BLAKE3 over its raw bytes." | `829a90e5` |
| 2026-12-11 20:31 | UORust route measured as failing (MECH-01) | humuhumu33 | "UORust v0.4.0 lifted neither dot kernel… hidden by continue-on-error" | `6e20fec0` |
| 2026-12-11 22:11 | Write the whole Qwen3 forward pass in LexLean instead of lifting R4 | humuhumu33 | "the whole forward pass in LexLean, and a job that runs it on Qwen3-0.6B's real weights" | `0afde5af` |
| 2026-12-12 09:07 | Move to llama.cpp's Q8_0 arithmetic, exact in integers, gated against llama.cpp tokens | humuhumu33 | "the arithmetic of llama.cpp's Q8_0 blocks written in LexLean and exact in integers" | `60bfe76f`; workflow `q8-e2e` |
| 2026-12-12 09:25 | Drop the 16-bit planes product | humuhumu33 | "ran at 0.6 billion multiply-adds a second against the wide kernel's 3.7: the compiler did not vectorise it" | `4ab4d88c` |
| 2026-12-12 16:10 | Freeze llama.cpp reference tokens from one CPU | humuhumu33 | "since llama.cpp's float result changes with the processor" | `7747c26d` |
| 2026-12-12 23:31 | The trial's model becomes "Hologram's canonical engine model" (`engine/app`, `hologram.engine/1`) | humuhumu33 | "The LexLean model moves from kernels-trial/lexlean-dot to engine/app… renamed hologram-engine" | `ef26181b` |
| (uor-r4) 2026-11-22 / 11-24 | D90/D91: the same lexlean-r4 runtime is allowed only in `web/studio/` as a temporary exemption | Casey (recorded by antigravity-21) | "Temporary Studio-only… exemption authorizing SHA-locked external UORR4V13 pure-integer quantized Qwen/Qwen3-0.6B runtime… Strict §3 quarantine stays unchanged on crates/**" | uor-r4 `docs/integration/DECISIONS.md:294-295` |

## 6. What went wrong

1. **The word "R4" names two opposite things.** In uor-r4 it is a charter-bound non-transformer (no softmax, no matmul, `CHARTER.md:9,27-28`). In Hologram's trial it is the Studio-exempt Qwen3 GEMV transformer (`kernels-trial/r4-engine/src/lib.rs:3` "The runtime is R4's (`holo_geometric_runtime`…)"). The external world (Hologram, its CI, its job names `r4-kernel-lift`, `r4-engine`) now associates "R4" with an integer-quantized Qwen. Root cause (inferred): D90 put the runtime in Casey's `lexlean-r4` repo under R4-numbered tracks (`R4-51`, `R4-61`) with no separate public name.
2. **"Pure-integer" ≠ "no matmul/no softmax".** D91 certifies `dense_matmul_ops == 0`; the runtime's linear layers are integer GEMVs and its attention keeps a softmax-exponential buffer (`holo_geometric_runtime.rs:1088`). The counter measures float GEMM, not the charter's ban. Inferred: the metric was chosen so the exemption could be stated as compliant.
3. **The proof chain stops at arithmetic.** "Lean-proved scalar int4/int8 dot reference" means nibble lemmas and an accumulator lemma over ℕ (MECH-03). No theorem connects them to the Rust or SIMD code; that link is a test. Hologram is explicit ("Hand-written host code; its claim to equal the model's product is the tests below", bridge `exact.rs`), the 12 Dec survey was not.
4. **A gate that could not fail.** UORust's MIR prove step ran under `continue-on-error: true` and failed on an unsupported flag for ~20 hours of trial commits before anyone noticed (MECH-01).
5. **Integer correctness measured against a float engine.** The Q8_0 gate is equality with llama.cpp tokens, which "changes with the processor"; the fix was to freeze one CPU's output. Equality with a float reference measures agreement, not quality; for R4 (which has no float teacher at serve time) the analogous gate must be a proved/deterministic reference, not a float model.
6. **Speed comes from unproved code.** Generated LexLean Rust: 6 tokens in 628 s; all usable speed (3.2 tok/s wasm) comes from 1,045 lines of hand-written bridge that "declines on any overflow" and is tested, not proved (MECH-10/-11). The proved-model ↔ fast-kernel gap is the same one uor-r4 faces with LexLean.
7. **LUT-GEMM did not survive the move to memory-bound decode.** Psumbook/orbit LUT-GEMM (Mar) was parked; uniform i4/i8 integer dots won once bandwidth was the limit; E8 VQ wins only when DRAM-bound and has no accuracy result (MECH-15/-16). Inferred lesson for R4's `.uorlut` serving: tables pay when the *function* has a small domain (activations, R4's lookup language base), not as a GEMM substitute.
8. **hologram-compute never reached tokens.** No graph, tokenizer, sampler or generate loop in the repo; Hologram's own team declined it as an engine (Q-COMPUTE, 5 Dec) and later used only its exact wide GEMV.
9. **An autonomous search loop with nothing to find.** rule30's engine ran 11 ticks with zero results (MECH-23).
10. **A lossy quotient presented as a symbol system.** Sigmatics' ≡₉₆ drops b₀ and merges (b₄,b₅)=(1,1); 1.5 bits/byte lost, so it can be neither tokenizer nor codec (MECH-24).
11. **Claims without artefacts.** UOR-ASD-STE100's "LexLean-proved `SteAuditor.holo`" is a template string (MECH-26).

## 7. Links to other groups

- **lexlean-r4 (Casey)**: source of MECH-04 (`holo_geometric_runtime.rs`, `HoloV13Model`, `HoloTok13`/UORTK13, `HoloPrefixKvCache` with `k_sig128` Starling-Flock signatures, SwiGLU 256-bit Hamming shortlist R4-61, 512-bit RHT vocab shortlist R4-51/R4-82). The lexlean-r4 group should confirm softmax use and the R4-51…R4-82 track meaning.
- **uor-r4**: D90/D91 (Studio exemption), D11/D97 (integer serving, float training), `web/studio/` Foundry vendor tree (`web/studio/foundry/studio/vendor/hologram-brand-kit`, `…/prism`), `docs/hologram_r4_formal_monograph.md` (2026-07-24, "Hologram / R⁴ Formal Monograph", historical R4G1 graph programme — the name "Hologram" was in R4's own lineage before this slice's company work; for stage 2 timeline). Ranked pulls: differential kernel test (MECH-02), κ-prefix reuse + transformers.js surface (MECH-06/-07), claim register and tick loop (MECH-22/-23), STE lint (MECH-26).
- **UOR-Foundation frameworks** (`uor-addr`, uor-foundation Ring/Datum/Address, UOR Containers/afflom/containers, LexLean 0.4.x, UORust v0.4.0, prismpm/prism-code 0.11.14): consumed everywhere here (MECH-06/-08/-14/-18/-19, -01).
- **SpiralCore / networking group**: holohub.io as weight channel; three hash identities (holohub BLAKE3; HOLOGRAMTECH HF objects SHA-256 manifests `did:holo:sha256:`; UOROBJ01 BLAKE2b-12; SpiralCore SHA-256).
- **afflom repos**: `afflom/vTensor` (GGML backend whose planning is modelled in LexLean; a trial job runs it beside llama.cpp, `671ea7be`), `afflom/containers`, `afflom/UOR-Atlas-UTQC` (BDD reference for HC conformance), `afflom/stitch` (in D90).
- **History/research group**: rule30's UOR-Framework invariants (ring ℤ/2ⁿ, neg/bnot involutions, Witt carries) and sigmatics' byte classes are the same byte-algebra vocabulary as hologram-compute's Q0 tables — a "UOR byte algebra" strand distinct from R4's Hopf/spherical-harmonic strand (for stage 4).
- **Quantization/QAT concept (stage 4)**: comparison class for R4 nanoquantization = HOLOGRAMTECH's BitNet b1.58 / Ternary Bonsai (QAT-trained ternary by their authors), hologram-compute's post-training i4/i8/E8-VQ tiers, and Hologram's exact Q8_0. None of these is QAT done by this ecosystem.

## 8. Glossary additions

| Term | Definition | First use (this slice) |
| --- | --- | --- |
| κ (kappa) | Content address, BLAKE3 (σ-axis derivation via `uor-addr`); "the only identity in the system" | HC `README.md:23-26` |
| `.holo` | Content-addressed archive: compiled graph (HC v4, BLAKE3 footer) or self-verifying Prism app; also Hologram's HF model objects | HC README; H@main README |
| Holo Build / Holospace / Hologram | Browser IDE / old repo-product name / product | H@main `README.md:8-14` |
| Prism, prism-code | UOR app toolchain (`check/build/verify/run`) running LexLean and Lean's kernel as wasm | H@main README |
| HK-nn | Numbered rule of Hologram's agent kernel (e.g. HK-71 agent writes only the model; HK-37 memo word) | H@main README |
| HoloV13 / HoloTok13 / UORTK13 | lexlean-r4's integer Qwen3 model type / tokenizer type / its byte format | `kernels-trial/r4-engine/src/lib.rs:12,85` |
| UORKV01 | Byte layout of a saved R4 KV state (`k_i16,k_scales,k_sig128,v_i16,v_scales` per layer) | `kernels-trial/r4-engine/src/state.rs:7-10` |
| Starling Flock attention | lexlean-r4's 128-bit-signature sparse attention selection (`k_sig128`) | lexlean-r4 `holo_geometric_runtime.rs:3` |
| production root | A LexLean definition exported to generated Rust (`rust-std`) | trial commits `ed5be181` ff. |
| bridge | Hand-written fast Rust that answers a generated LexLean function only when it can show the same integers, else declines | `kernels-trial/bridge/*`, `fdaaf498` |
| `hologram.engine/1` | Hologram's on-device generation service contract | H@trial `engine/README.md` |
| Q | Hologram's own agent ("on-device brain of the Hologram web OS") | H@main docs; HF cards |
| Q0 / Q1 quantum level | Byte (256) / 16-bit (65,536) domain at which a function is tabulated | HC `lut-ring.mdx` |
| Psumbook | Per-centroid partial-sum table for LUT-GEMM | HC `fca55217` |
| e8cb | E8 lattice-codebook VQ weight tier, 1 bit/weight | HC `quant_tier.rs:21` |
| W8A8 / W4A8 omajor | 8/4-bit weights, 8-bit activations, output-major decode GEMV | HC `docs/numerics/w8a8.md` |
| frontier.toml | rule30's claim register | rule30 README |
| engine tick | One deterministic cycle of rule30's research engine | rule30 `tools/r30/engine.py` |
| ≡₉₆, class-sigil (h₂,d,ℓ), belt | Sigmatics' byte quotient, its triple coordinates, 48×256 address space | sigmatics spec §1–4 |
| hub kernel | holohub's Lean-proved decision procedure for a file request | holohub.io/app |

## 9. Coverage

Slice size 1,187 indexed docs (Hologram 702, hologram-compute 216, rule30 196, qortara 60, sigmatics 11, STE100 2). The R4-relevant content of Hologram is mostly *code and commit messages*, not indexed docs; the 91 trial commit bodies were read in full and the trial code read at both main and branch head.

| Repo / folder | Indexed | Read fully | Skimmed / grep-sampled | Not read | Reason for not read |
| --- | --- | --- | --- | --- | --- |
| Hologram (root) | 13 | 1 (README) | 2 (AGENTS, cursor prompts by grep) | 10 | template/governance boilerplate |
| Hologram kernels-trial (+ branch-only `engine/`, bridge, tools, workflow) | 25 (+~120 unindexed) | 8 (DotI4, Proofs.DotI4, Softmax, SoftmaxProofs head, lexlean.toml, r4-kernels, r4-kernels-wasm, differential.mjs) + r4-engine lib/config/state, transformers.mjs, engine/README, bridge compute/exact, workflow (849 lines, scanned) | 17 (rest via 91 commit bodies) | 0 | — |
| Hologram docs/ | 67 | 1 (Q-COMPUTE §1–2, §5.1) | 4 (HOLOHUB-WORDS, STRUCTURAL-ADDRESS, AGENTS-INSIDE, CURSOR-PARITY by grep) | 62 | IDE/product docs (Cursor parity, Kubernetes, speech, Tauri, GitHub apps); grep for qwen/bitnet/R4/holohub/engine found no other model content |
| Hologram feature apps (agent, app, hub, runtime, names, net, ui, voice, way, words, work, fleet, home, skill, shell, plugins, dashboard, deploy, mcp, payments, bench, desktop-tauri, features, tools) | 524 | 0 | ~12 by grep (agent/BRIEF, agent/model/ids.toml, hub dashboard Page.lex.tex, ui AiSettings) | ~512 | Prism app models and READMEs of IDE features; grepped for model/R4/holohub terms only |
| Hologram */.agents, */.claude | 100 | 0 | 100 checked by md5: 10 unique files × 10 identical copies | — | Prism skill references, duplicated |
| hologram-compute root | 5 | 0 | README (LUT, matmul, quant sections fully) | 4 | CONFORMANCE/VERIFICATION/CHANGELOG/BENCHMARKS (numbers taken via Q-COMPUTE's citations) |
| hologram-compute specs/plans | 41 | 1 (077 §5 item 6) | 2 (008, 006) + titles of all | 38 | engine-internal sprint plans |
| hologram-compute specs/adrs, docs, specs/docs | 41 | 1 (docs/numerics/w8a8.md relevant §) | 4 (ADR-043, hologram-ai-handoff, transformer-benchmark-spec, lut-ring.mdx) | 36 | architecture ADRs unrelated to quantization |
| hologram-compute specs/holospaces, refactor, archived-sprints, prompts, SPRINT | 77 | 0 | titles only | 77 | arc42 substrate/container specs; no ML content (Nov–Dec work is LexLean Linux units) |
| hologram-compute crates, sdk, site, spaces, vv, api, features, .github | 52 | 0 | vv/kernel README head; code read for quant_tier.rs, dtype_id.rs | ~50 | per-crate READMEs |
| rule30 | 196 | 1 (README head) | frontier.toml (scripted counts + head), STRATEGY.md (outline, §§Pipeline–UOR invariants), engine.py docstring, Engine.lex.tex learn rules, engine.toml (scripted) | ~190 | 162 `rule30-api/src/*.lex.tex` (LexLean API modules) and paper/kit TeX mirrors: mathematics of Rule 30, outside the model programme |
| sigmatics | 11 | 1 (formal spec §1–4) | README, CSV (scripted) | 9 | field guide, posters, parser test vectors |
| qortara-logic-plugin | 60 | 0 | README, skill/reference names | 59 | closed-engine product docs |
| UOR-ASD-STE100 | 2 | 0 | README §1–2, `prismRepoFiles.ts` grep | 1 | — |
| holohub.io | — | home + /app (scrape) | — | — | — |
| HF HOLOGRAMTECH | 17 models, 4 spaces | 2 cards (q-ternary-bonsai-1.7b, q-bitnet-2b) | 4 repo details; full listing | 13 cards | names/tags show base models; no R4/UOR content expected |

Not reached: CI run logs of `r4-kernel-lift.yml` (GitHub API 403 for this session), so every trial result is a commit-message claim except where code makes the claim true by construction.

## 10. Open questions for Casey

1. **Name.** Hologram's code and CI call lexlean-r4's HoloV13/UORR4V13 runtime "R4's runtime". Should the Studio-exempt Qwen path get its own public name (e.g. keep "UORR4V13" or "HoloV13" and never "R4"), and should Hologram be asked to rename `r4-engine` / `r4-kernel-lift`?
2. **Agreement.** Was the 11 Dec trial agreed with you, and do you know that by 12 Dec 23:31Z Hologram replaced your runtime with its own LexLean Q8_0 engine (`engine/app`)? Is convergence (one `hologram.engine/1` surface for both) wanted?
3. **D91's counters.** `dense_matmul_ops == 0` holds for float GEMM only; the runtime does integer GEMV and keeps a softmax exponential. Should D90/D91 be re-worded so they do not read as charter-compliant?
4. **E8 VQ.** hologram-compute has a 1-bit/weight E8-lattice codebook tier (Alex Flom, Jul 2026) with no accuracy result. Did the R4 line ever consider E8/H4 lattice codebooks as the quantization grid for QAT, given the charter's E8/H4/icosian vocabulary?
5. **Distribution.** HoloHub serves HF-shaped repos and pins κ block lists. Is R4's weight format (UORLUT01 / `.uorlut`) meant to be published there, and which hash (BLAKE3 κ vs UOROBJ01 BLAKE2b-12) is canonical?
6. **HOLOGRAMTECH.** Is it Hologram Technologies' org (cards link gethologram.ai), and is its BitNet/Ternary-Bonsai serving the intended comparison class for R4's nanoquantization claims?
7. **rule30's loop.** Its engine ran 11 empty ticks (1–2 Nov). Do you still want that loop shape for R4's mechanism search, knowing it found nothing on a single deep claim?
8. **"Hologram / R⁴ Formal Monograph" (uor-r4, 24 Jul 2026).** Was "Hologram" a name in R4's own lineage (R4G1 graph programme) before Hologram Technologies' products, and how do the two relate historically?
