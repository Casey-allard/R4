# Stage 1 — uor-r4-labs: the experiment reports (`docs/labs/`, `archive/labs/`)

Group: **uor-r4-labs**. Repo `UOR-Foundation/uor-r4` @ `55cbc3b24` (main, 12 Dec 2026 17:03Z). Agent: Stage 1, 13 Dec 2026. Read only.

## 1. Scope and method

- **Slice.** Everything under `docs/labs/` (230 top-level entries, 2,394 files, 46 MB) and `archive/labs/` (374 entries, 1,466 files). The docs-index slice for these two trees is 1,215 doc files (817 `.md`, the rest `.txt`/`.log`/`.json` evidence, plus PDFs none). Non-doc files (1,251 `.json`, 265 `.rs`, 105 `.py`, 97 `.sh`, 89 `.jq`, etc.) are lab instruments and evidence; they were grepped and opened where a README cites a number from them.
- **Dates.** Folder-name dates are the experiment dates. `archive/labs/` files all carry a first-commit date of 20 Oct 2026 (the reorganisation that moved them; `d7b39d6a9`), so for them the folder date is authoritative. Undated folders were dated from their README text or `docs-index.tsv` first-commit.
- **Script-generated table.** `/home/user/scripts/uor-r4-labs/inventory.py` (run with `python3 -I`) walks both trees and writes:
  - `/home/user/scripts/uor-r4-labs/out/labs.tsv` — one row per lab unit (604 rows: folder or top-level `.md`): folder date, first commit, file count, bytes, main README, title, extracted question, extracted headline result, verdict-word counts (PASS/FAIL/negative/withdrawn/KEEP/PARKED/NOT_FIT/…), first 12 numeric metric snippets.
  - `/home/user/scripts/uor-r4-labs/out/md-files.tsv` — the same per `.md` file (817 rows).
  The extraction is heuristic (regex on `## Question`/`**Result**` lines); it is a finding aid, not evidence. Every number quoted below was read in the source file.
- **Reading.** Read in full: every top-level report/plan/blocker file in `docs/labs/one-model-end-to-end/` (the Oct 29 – Nov 27 end-to-end line, holding the transformer, count-model and ternary comparisons), `archive/labs/one-model-end-to-end-out-of-charter-2026-11-22/` (the retired transformer path), `hopf-moe-rust-trainer/PARITY-SPEC.md`, `hopf-retained-fibre-test`, `course-correction-2026-10-18` (D39 audits), the M1 qualification chain (`m1-*`), every `r-*` research lab, the D20 matched-control records, and the archive's model-quality experiment series (E8 orbit memory, icosian / quaternion weights and QAT, activation snap, starling read, read-binding, pointer/numeric, v4/v5 panels, M2 Oct-10 cycle, VSA, octonion/XOR/SpiralCore reviews, context-curve, tokens/s). Sampled: the Oct-13–15 harness/tooling port notes (D30, ~110 one-page notes) and object-store notes (~25) by title + first paragraph; K16/attention dose custody records by README only; CPU-training-pilot evidence folders by README + `REPORT`/grade JSON.
- **Not in this slice.** The NCQ lab, Butterfly V4 / Stage 2, D97 MatMul-free LM, the M2 blind-panel post-mortem and Rung 1/2 records live in `docs/loop/tasks/`, `docs/research/` and `docs/program/` (other groups). Where a lab here cites them, I link; I list their paths in §7.

## 2. Narrative summary

`docs/labs/` + `archive/labs/` are the lab notebooks of the uor-r4 "loop": one folder per experiment, instrument, custody record or tooling port, each with a README that states question, pre-registered bar, arms, numbers and a verdict in the repo's own vocabulary (KEEP / row-N decision / configuration negative under D22 / NOT_FIT / held under D68 / Q1_STOP_FOR_DIAGNOSIS). The folders date from **6 Oct to 8 Dec 2026** and fall into five eras:

1. **Float geometric stack with softmax at runtime (6–12 Oct, archive).** A float-trained "geometric stack" (Hamilton/quaternion recurrence + reads, served under D11 at 0.886838 BPB with a softmax read) is probed with memory and read mechanisms: D20 matched MQAR control (inconclusive, geometric arm bimodal 0.007/0.9995/1.000 vs control 0.253), numeric pointer/copy traces, v5 panel (10/40 vs ≥34), read binding (powered KEEP, wrong-value 49→32 of 120), product-key / E8 orbit memory (+0.033 BPB for half-MLP replacement; learned keys beat fixed E8 roots), **quaternion-valued weights (KEEP, −0.018 BPB vs dense at equal parameters) and the icosian quantisation line** (single-icosian snap +0.141; icosian pair + 2-bit mantissa ≈ dense at ~19–20 bits/quaternion weight; activation snap post-hoc +0.0196, STE-trained worse), starling/murmuration sparse read (chance from scratch → 0.780 recall with distillation), softmax-free rank reads (REJECT, +0.040/+0.259 BPB). This is the era closest to "Hopf/SH as data structure enabling nanoquantization": the icosian (binary icosahedral group 2I ⊂ S³) weight codebook is the one place in this slice where a geometric codebook was measured as a quantiser.
2. **Rule tightening and the discrete substrate (12–19 Oct).** D23 (no softmax anywhere), D25 (no matmul), D28 (no transformer comparisons), D29/D30/D32 (banned ops cannot exist in compiled modules; discrete integer substrate; float ban) turn the line into a pure-integer discrete learner. ~110 archive notes are the Python→Rust harness port (D30) and ~25 the D19 exact object store. The attention/admission doses (rows_v1, K16, A8) all stop at the registered admission-collapse gate (P_succ 2,034 → 225/205); none produces a KEEP. D37 (18 Oct) re-legalises float in offline training.
3. **M1 research items and M1 close (22–30 Oct).** ~40 `r-*`/`m1-*` items, each a pre-registered single-question test on the discrete writer. Most end as configuration negatives (prime-zeta codebook loses to quota-matched nulls; carrier credit tie/loss; learned SpiralCore/FBS routing loses to frozen random routing 8/8; Hamilton gate proved unable to suppress amplitude; recurrence gates "mixed", with abelian/identity controls competitive). **M1 closes 26 Oct** (19-table `UORLUT01` discrete trunk, DEV top-1 7,002/14,287 vs bigram T2 6,300; ~10.9k tok/s decode on an M1 laptop) plus bar (f) held-out phrasing 30 Oct.
4. **One model end to end (29 Oct – 28 Nov).** The `one-model-end-to-end` folder (191 files) is the chat/memory push and then the model-quality reckoning: CPU training pilot (4–9 Nov, stop/copy gates), go-forward plan and zeta-ring re-audit (16 Nov), **the one-day scaling probe (22 Nov: no-matmul stack 2.80 rank-bits worse and 31× slower than a matched transformer at ~6.3 M)**, the owner's retirement of a transformer-wrapper "product path" (22 Nov), "every recipe lever closed" (25 Nov), FNet/Hyena-style mixing negatives, causal dyadic SH mixing (−0.186 at n=512), and the 27–28 Nov BLOCKERS session that closes the matched-transformer gap **1.71 → 0.292 rank-bits** almost entirely by fixing the objective (rival-count kernel cap 8→256: −1.07), LR (−0.14) and schedule (−0.055), with "the geometry work of the session … moved the model's ranking by zero or less". It ends with the exact popcount ternary layer and a 44 M dense ternary core (5.4984, bits rising after ~4k steps).
5. **Dec tail.** `question-causal-state` (2 Dec, Codex: hand-built serving-time cursor/pointer policies on the D11 model for one scripted conversation), `d5b-coaccess-assignment` (4 Dec, host instrument), `hopf-moe-rust-trainer` (8 Dec: parity spec for porting Casey's `train_uor_r4_gpu.py` Hopf-routed ternary MoE to Rust/CUDA, six reference bugs B1–B6, gates G1–G3 PASS with planted defects).

Role in the programme: these are the primary measured record of what was wrong. The strongest single lesson in the slice, stated by the labs themselves, is that **measured gaps were repeatedly instrument/objective defects, not geometry** (rival cap of 8 from a `top8_positions` kernel; a dense metric reported for a served 512-candidate reader; CLI knobs that never reached the eval spec; a tokenizer path that discarded 69 % of the donor's generated tokens; silently-ignored flags), and that geometric operators, when matched, moved results by ≤0.2 bits or not at all.

## 3. Mechanism entries

Citation shorthand: `L/` = `docs/labs/`, `A/` = `archive/labs/`, all at uor-r4@55cbc3b24. "OMEE" = `L/one-model-end-to-end/`. Evidence classes as PIPELINE; almost everything here is DOC-CLAIM (a lab's own measured report, numbers quoted, not re-run). Where a README cites a hashed artifact/grade file in the same folder I mark it VERIFIED-LOG only if I opened that file.

### MECH-uor-r4-labs-01: Matched-transformer comparator (rank-code bits), and the 1.71 → 0.292 gap
- Aliases: C4 comparator; `scripts/baselines/tf_baseline.py`; "standing against the matched transformer".
- What it is: a separate Python/uv transformer (tied head, w64/l1, 98,688 core / 3,244,416 total params) trained on the identical corpus, 512-token windows, 8,192 vocab, 12,288 steps × 6 × 512 tokens (37.7 M tokens), scored on the same 50,403-row panel by the same rank code `mean log2(rank+2)`, against the geometric stack (86,400 core / 3,232,512 total; 97.3 % of parameters are the 8,192×384 readout table).
- Problem: the project had no standing against any standard model ("Nothing else can say whether we are losing, or where").
- Where: docs OMEE `BLOCKERS-2026-11-27.md` §"The matched transformer comparator (C4)" → §"Final: cosine closes to 0.29 bits".
- Evidence (DOC-CLAIM): start 6.2706 vs 4.4285 (≈1.8 bits); after LR 1e-3→3e-3: 6.1346; rivals 8→64: 5.0697; →256: 4.7451; two-term `tail + 1/8 head`, head margin 0.1: 4.7577±0.055 (2 seeds); cosine: **4.7028±0.026 vs transformer 4.4106±0.018 → gap 0.292 bits, dense top-1 18.2 % vs 22.35 % (1.23×)**. Equal-budget re-run with current config: 4.6768 vs 4.4285 (0.2483) and vs cosine-annealed transformer 4.4057 → **0.2711**; gap flat across budgets (0.255 at 4,096; 0.271 at 12,288). Transformer runs 865 k tok/s vs ~0.53–0.74 s/step for ours.
- Baseline: the transformer itself (2 seeds); noise floor 0.02–0.05.
- Status: live as the last standing number in this slice (28 Nov).
- Why: "The session's arc: 1.71 bits behind -> 0.292 … The geometry work of the session -- SH mixing, the octonion kernel, the Walsh butterfly, CD transport, e-means -- moved the model's ranking by zero or less. Every bit of the 1.42-bit improvement came from an objective, a hyperparameter, a schedule, and an addressing rule."
- Depends on: MECH-02, -03, -04, -05. Policy tension with D28 (no transformer comparisons).
- What went wrong: the 1.71 headline was mostly an objective artefact (MECH-02). Residual gap is "diffuse … one rank level sharper almost everywhere" plus 1 % exact ties at the top from the compressed L1 score range.
- Open: the metric is rank-code bits, **not** bits/byte or cross-entropy; it is not comparable to the D87 count-model bar (≤1.1345 bits/byte) or to PROBE-scaling's `mean log2(rank+1)` (MECH-06). Only 3.2 M-parameter scale; scaling unknown.

### MECH-uor-r4-labs-02: Rival-margin hinge objective and the `top8_positions` kernel cap
- Aliases: `SHEET_RIVALS = 8`; `--rivals`; `--tail-weight`, `--head-margin`; "two-term objective"; `PointObjective::Nearest`.
- What it is: loss = mean over k rivals of hinge(m − (s(q,v_target) − s(q,v_rival))) with s = −mean|q−v| (L1 to one prototype per token); two-term = tail(256 rivals) + w·hinge(nearest rival), w=1/8.
- Problem: ranking quality of the readout.
- Where: OMEE `BLOCKERS-2026-11-27.md` §"Why the rival count was eight", §"The tail was the gap".
- Evidence: rivals 8→64: −1.065 bits; 64→256: −0.32; k=64 vs 256 at 4,096 steps: +0.257 worse bits, +1.2 pts top-1 (head/tail trade). Margin 0.02→0.002 lowers rank-1 16.3→14.1 %. Dense-rival hinge refused: "the dense rival hinge found 8192 scores inside the margin", i.e. all scores lie within 0.02.
- Baseline: same model with k=8.
- Status: live (k=256 + 1/8 head).
- Why kept: "The eight was a **kernel cap**, never a tuning choice -- so the objective has always ordered exactly eight rivals because the fast search could not return more."
- What went wrong: every pre-27-Nov geometric-stack result in this line was trained with an objective blind past rank 8; compressed score range (≈0.02 span over 8,192 tokens) → 489 rows (1 %) exact ties at the top. Bits rise after ~4k steps on the 941 M corpus under both cores (MECH-08) — suspected objective/schedule.

### MECH-uor-r4-labs-03: Served reader = e-means/identity cells + probe addressing (O(1)-in-vocab readout)
- Aliases: `native_vector_writer`, `--writer-cells identity|geometric|all`, `--writer-address ports|centroids|kernel`, `--objective voronoi|sheet`, probes=8.
- What it is: 8,192 table rows partitioned into 256 cells (identity `id mod 256`, or e-means geometric partition); a query addresses cells by score to cell centroid/representatives, then ranks ≤512 candidates by the same L1 score. Probes = visit the 8 best cells.
- Problem: dense 8,192-way scan at serving; and train/serve mismatch (trained dense, served 512-candidate).
- Evidence: served top-1 907 (ports) / 762 (centroids) / 381 (SH kernel at d=8) vs dense 5,503; voronoi objective vs nearest at 2,048 steps: 8.4911 vs 9.0512 dense bits, recall 29.6 % vs 9.7 %; **probes=8 at full budget: served top-1 6.0 → 17.2 % (dense 18.1 %), recall 14.1 → 93.1 %, 2,560 comparisons/row vs 8,192**.
- Status: live.
- What went wrong: A1–A4 blockers — the headline metric was dense while serving was the 512-candidate index; eval built its own `WriterSpec` from a constant so `--kept-cells 64` gave identical numbers to 16; `--writer-address kernel` was parsed, logged in config.json, and ignored (byte-identical 5.0618 output: "the documented silent-no-op failure mode again … cost 50 minutes of card time").

### MECH-uor-r4-labs-04: Causal dyadic spherical-harmonic time mixer (zonal kernel, lags 2^k)
- Aliases: `--harmonic-sh 4`, `sh_mix::zonal_normalised`, arm C `sh4`, "dyadic SH-4".
- What it is: y_t = x_t + α·scale_t·unit(Σ_{k: 2^k<n} w_k·unit(x)_{t−2^k}), w_k ∝ K(γ_k)·e^{−lag/n}, K(γ)=Σ_l g_l (2l+1)/(4π) P_l(cos γ) (addition theorem = Σ_m Y_lm(s)Y_lm(t)), γ = 2π·lag/n, fixed gains g_l = 1/(l+1), l_max 4, α 0.1, Σ|w|=1. O(n log n), no matmul (cumsum rejected because candle's cumsum is a triangular matmul). Readout analogue: Gegenbauer C_l^{(d−2)/2}(u·v), C_l^{(1/2)} = P_l, so the mixer is the d=3 case.
- Problem: long-range context mixing without attention/n².
- Where: OMEE `ARM-E-spherical-harmonic-2026-11-26.md`; tests `the_zonal_kernel_is_the_addition_theorem`, `the_spherical_harmonic_mix_never_reads_ahead`.
- Evidence: n=512, 37.7 M tokens, 2 seeds: control 6.103, 8-tap box 5.948 (−0.156), **SH-4 5.917 (−0.186)**, SH vs box −0.031 (inside noise). Same panel later: control 6.5309, Walsh-9 6.3470, SH-4 6.2706 (1.14× step cost vs Walsh 1.7×). Gain constant with n (−0.186 at 512, −0.143 at 1024, one seed). At d=384 the kernel degenerates: C_l(x)/C_l(1) → x^l with x≈0, degrees ≥2 contribute ≈0.0025 ("cosine similarity wearing a costume").
- Status: live as the kept mixer; "advantage widens with n" to be withdrawn if flat at n=2048.
- What went wrong: the effect is a class effect of causal dyadic mixing (Walsh all-+1 matches it), not specifically SH; it does not touch the readout, which remained the bottleneck; and the 0.18 gain vanishes in the overall arc (MECH-01 quote).

### MECH-uor-r4-labs-05: Other mixers tested in the end-to-end line (negatives)
- FNet-style global Fourier mix (`fnet_delta`): D1 raw spectrum 8.72 vs control 6.011; D2 normalised α 0.1: 6.624 (+0.61 worse, 2 seeds). D3 learned banded (Hyena-shaped) "−1.02 bits" was **label leakage** (global transform reads t+k; caught by `the_banded_mix_is_not_causal`). Causal 8-tap box: −0.455 at 2,048 steps decays to +0.04 at 8,192 (n=192). OMEE `ARM-D-fnet-negative-2026-11-25.md`.
- Causal Walsh–Hadamard butterfly (partner t−2^k when bit k set): alternating ±1 +0.066 (high-pass, loses); all +1 −0.878 at 2,048, endpoint 6.3470 vs 6.5309 (−0.184, 2 seeds); equivalent to SH at endpoint, faster convergence.
- Cayley–Dickson transport (`transport(q,k,k)=|k|²q` by alternativity, so value must differ from key): −0.203 at 2,048 for 3.3× cost; "Recorded as closed".
- Width / depth / steps / negatives: LEVERS-closed 25 Nov: width 256→384 −0.197 (2 seeds, capped by 24 GB), depth 6→8 +0.067, steps 8k→16k −0.12 plateau; width 384→512 at equal steps −0.006 (a wash; "the prediction was wrong").
- Evidence class DOC-CLAIM. Lesson stated: "Auxiliary operators accelerate early training and converge to the same plateau. Width changes the plateau itself."

### MECH-uor-r4-labs-06: One-day scaling probe (22 Nov) — no-matmul stack vs transformer at ~6.3 M
- What: geometric trunk (6 layers, width 256, MLP 384, vocab 8,192, ctx 512, `--objective nearest`, no memory) vs a 7,084,544-param transformer, 100,663,296 tokens each, RTX 4090, 2,473 windows / 368,891 targets.
- Evidence: **dev bits (mean log2(rank+1)) 6.2050 vs 3.4038 → 2.80 bits; wall 3,509 s vs 113.6 s → ~31×**. Pre-registered rule: >0.5 bits ⇒ not competitive. "The first gate fails." OMEE `PROBE-scaling-2026-11-22.md`.
- Status: superseded as a number by MECH-01 (the objective at that time had the 8-rival cap, MECH-02) — inferred: most of the 2.80 is the same objective defect, not architecture.
- Why it mattered: led to the probe's "honest paths" (open-weight model + exact memory) and then to the owner closing that transformer-wrapper path (MECH-07).
- Contradiction: metric uses log2(rank+1); BLOCKERS uses log2(rank+2); not directly comparable.

### MECH-uor-r4-labs-07: Transformer-wrapper "product path" (retired 22 Nov)
- What: an assistant whose language layer was an external 14B transformer, with two exact stores (`open_memory.rs` (entity, relation, value) store; `calendar.rs`), Python orchestration (`general_agent.py`, `hybrid_chat.py`).
- Where: `A/one-model-end-to-end-out-of-charter-2026-11-22/README.md` (branch `codex/read-binding-hinge`, `02e9e3f57`…`bcd2e08b2`, unmerged).
- Status: abandoned. Owner: **"kill it — no new product, archive and return to r4."** Reason: CHARTER line 1 ("is not a transformer"), §3.3 no matmul incl. wrappers, §2.10 no neural comparisons, D11.
- Kept lawful: slot memory and the nine-attribute `/18` artifact with v5 gate 45/64, 24/24 abstentions.
- "Every number in those notes measures a transformer wrapper. None of them is an R4 result."

### MECH-uor-r4-labs-08: Exact popcount ternary layer and the 44 M dense ternary core
- What: ternary weights and activations as two bitplanes; w·x = popc(w⁺∧x⁺)+popc(w⁻∧x⁻)−popc(w⁺∧x⁻)−popc(w⁻∧x⁺). Core = 8 blocks x→norm→W1(3072×768)→ReLU→W2→+x (later width 768, dense-mlp 4096); quantiser threshold = ½·mean|w| (BNN default, untuned).
- Where: OMEE `TERNARY-CORE-PLAN.md`, `HANDOFF-BACKEND.md`, BLOCKERS §"The ternary layer works".
- Evidence: forward and grad_w error 0, grad_x 1.3e-5 at K=M=768, batch 3,072; forward 0.134 ms (13.6 GMAC/s); naive grads 2.18/3.29 ms. 44,219,520 params (37,928,064 ternary core) at 12,288 steps on the reasoning corpus: **5.4984 bits, top-1 349/2,033 vs sheet core 5.6238/330**. Bits trajectory 5.5231→5.4015→5.4984 (dense), 5.4745→5.5002→5.6238 (sheet); 50k run 5.700@25k→5.943@50k.
- Status: superseded in the repo by D97 / Hopf-MoE lines (outside slice).
- What went wrong: "nothing is falling with more steps, in either core … it is the objective or the schedule." Also conflicts with the no-dense-MLP lock (noted by other docs).

### MECH-uor-r4-labs-09: D87 reasoning corpus (tokens-8k-reasoning) and the reasoning-drop bug
- What: 433,402 rows, 940,832,464 tokens (833,446,491 response), vocab 8,192, each assistant turn = reasoning + blank line + answer; built from 225 DeepSeek donor shards (1,014,570,727 donor tokens; ~$545–1,090 list).
- Evidence: earlier corpus kept answers only (385,284,895 tokens, 31 % of donor generated tokens) because `prepare-chat-jsonl` chose `answer` whenever non-empty: "Two weeks of work ran on the wrong corpus". Also the raw shards were wrongly declared lost (search pattern `*.jsonl` vs `*.jsonl.zst`). OMEE BLOCKERS §"The corpus was never 385M", `HANDOFF-BACKEND.md` (sha256 pins).
- Status: live dataset (HF private `caseyallard/uor-r4-corpus-8k-reasoning`).
- Same class of bug as Hopf-MoE B1 (MECH-10): the reference trainer read only `messages` → 0 assistant turns.

### MECH-uor-r4-labs-10: Hopf-routed ternary MoE, Rust/CUDA parity port (`exp-hopf-moe-380m`)
- What: port of Casey's `train_uor_r4_gpu.py`. Top-2 MoE with ternary experts; router logits `router(x) + hopf_bias·q(token,pos)` with q a fixed golden-ratio-hashed S³ point [cos η cos ξ1, cos η sin ξ1, sin η cos ξ2, sin η sin ξ2], η = π/2·frac(tok·0.618…+pos·0.03125), ξ1 = 2π·frac(tok·0.382…+pos·0.078125), ξ2 = 2π·frac(tok·0.236…+pos·0.125), tok = id & 4095; Tsallis-16 normalisation (entmax-like, Q15 integer at serving) for attention and router; RoPE; FP32 Q/K/V; 6-bit per-32-block activation quantisation at serving; export UOR4 v2, tied head.
- Where: `L/hopf-moe-rust-trainer/PARITY-SPEC.md`, `parity_ref.py`; crate `uor-r4-hopf-train` (excluded from workspace).
- Evidence: **reference bugs B1** prompts only, 0 assistant turns; **B2** float embedding at input vs ternary at head (Studio uses ternary for both); **B3** activations unquantised in training vs 6-bit at serving, ~40 dB SNR gap; **B4** training rounds w/scale, exporter w·(1/scale); **B5** resume restarts the corpus stream; **B6** per-expert `torch.where` syncs, 1–2 % GPU use. Gates G1 (forward/grad parity: logits 1e-7, grads rel 1.3e-5), G2 (training trajectory: |Δce| 2.4e-7), G3 (byte-identical export, 154,415,300 B at full size) PASS on 8 Dec, each with planted defects that fail (DOC-CLAIM). Probe: 403.0 M params, 1,777–1,855 tok/s, ce 10.89 (ln 49152 = 10.80), OOM at step 3 on a shared card. Speed: fused attention 65 % of GPU time; batched rewrite 24.4 → 8.0 ms.
- Status: training-only parity work; no trained result in this slice.
- Notes: the "Hopf" here is a fixed positional/token feature on S³ added to router logits, not a learned fibration and not the S³→S² map. G1/G2 needed post-hoc tie-rule amendments under B3 (recorded as amendments); a fresh-context review found G2 had passed a NaN run (`f64::max` drops NaN) — fixed.

### MECH-uor-r4-labs-11: M1 discrete 19-table trunk (`UORLUT01`, `lut-discrete-trunk/1`)
- What: discrete integer learner: Flock read (FrozenZeroV1) + DiscreteHamiltonGateV1 + DiscreteQuaternionRecurrenceV1 + 4-block O₁₆⁴ orbit-root causal pointer + post-rotation `OuterL1V1` nearest readout; exported as 19 tables; trained by exact-move search / BVG-K batched coordinates.
- Where: `L/m1-close-saved-model/README.md`, `m1-heldout-phrasing-transfer`, `m1-fresh-panel-transfer`, `m1-trunk-assembly-and-training`, `m1-bvg-k-stage-t-training`, `m1-export-gap-and-toks`.
- Evidence: **CLOSED_PASS 26 Oct** on two CUDA builds; DEV top-1 **7,002/14,287 (49.0 %) vs unigram 1,226 and bigram T2 6,300 (+702)**; Fresh V2 bar (e) PASS both seeds; held-out phrasing bar (f) 7,850/7,872; laptop decode 11,026/10,573 tok/s, prefill 2.6–2.76 M tok/s; artifacts 86,536,132 / 84,943,328 B; 0 export gap over 14,287 rows. 4-table form failed bar (d); the 19-table form fixed it.
- Status: live as the only qualified model; does not converse ("next-token ranking, not chat"); never scored on a memory panel (OMEE GO-FORWARD).
- Baseline: count tables (unigram, query-token bigram). Note the margin over a bigram is 5 % of rows.

### MECH-uor-r4-labs-12: Prime-zeta codebook (P8) vs injective nulls
- What: token → 4-block orbit-root vector placed by zeta phases θ_k(p)=γ_k ln p with a 16-per-cell quota and interior-block uniqueness (4,096/4,096 distinct). Nulls: Q0–Q2 quota-only injective (seeded Fisher–Yates, zero primes/zeros), R0–R2 random injective (no quota).
- Where: `L/r-prime-zeta-vs-nulls/README.md` §5, `grade.json` sha256 14cc2c62…; crate `uor-r4-discrete/src/prime_zeta.rs`.
- Evidence (claude-112, 25 Oct; ~$0.33 pod): P8 P_succ 127, Full 427, top-1 38, top-8 95; Q1 49/133, Q2 52/158; R0 24/72. **"Configuration negative (loss) … P8 wins against none of Q0–Q2 and loses to two of them."** Proof in §2: every injective codebook has the identical alias ceiling (14,287), so only crowding and reach separate them.
- Status: abandoned for this configuration (D22: configuration, not mechanism). Owner later (16 Nov) said "Our archive is wrong - zeta ring does work"; OMEE `ZETA-RING-REEVALUATION` audits the archive negatives (several judged invalid/confounded) and specifies a fair ring-adjacency test with a random-bijection control — **specified, not built**.

### MECH-uor-r4-labs-13: Injective codebook initialisation / aliasing (W0 census)
- What: D39 item 3 — new lineages start from an injective token→vector codebook; W0 stored-checkpoint census.
- Evidence: non-injectivity confirmed (16 distinct vectors at checkpoint 0, 264 at Q4) but alias ceilings 1,986–8,948 DEV rows; "token coverage, not the bar, is aliasing's real cost" (`L/course-correction-2026-10-18/README.md`, `alias-census-REPORT.md`). Injective attention pre-flight then FAILED B3_init so the run was not dispatched (`L/injective-preflight-and-c2-qualify-2026-10-19`).
- Status: adopted as initialiser; attention test never run.

### MECH-uor-r4-labs-14: Discrete learned attention doses (Relation / rows_v1 / K16 redirect / A8 address cells) and the admission-collapse gate
- What: trained-in `ReadSpec::Relation` (LearnV1) vs `FrozenZeroV1` control on a copy-successor panel; K16-A vs K16-R cell-rank redirect; A8 address-structured injective cells; Q1 stop rule (P_succ < 500 or < ½ init).
- Evidence: rows_v1 Dose 2: P_succ 2,034 → 225 treatment / 205 control at 4,096 batches, both arms `Q1_STOP_FOR_DIAGNOSIS` (`L/attention-rows-q1-diagnosis-2026-10-18`); original Dose 1 owner-stopped at 904/1,065 batches; K16 four-role: `OCCUPANCY_COLLAPSE_TRIGGERED`, no KEEP; A8 Relation 1,351 → 551 at Q1 (`L/a8-dose-2026-10-19`); A8 full-dose rerun `STOP_FOR_DIAGNOSIS` (consecutive rejections; FrozenZero passed Q1 with DEV top-1 871/14,287) (`L/m1-a8-full-dose-rerun`); finite qualification readiness `REPLAN_BEFORE_TRAINING` (R = 78.41 % > 15 %).
- Status: abandoned; "Both October discrete attention runs ended in `Q1_STOP_FOR_DIAGNOSIS`, leaving no promoted Relation KEEP checkpoint" (`L/m4-flock-coupling-prereg`).
- What went wrong (stated): admission collapse in **both** arms, i.e. the shared writer/combine pathway, not the treatment; inferred: the update rule (exact-move search on a hinge) erodes reachability regardless of the read.

### MECH-uor-r4-labs-15: Carrier credit by hard selection (8 arms)
- `L/carrier-credit-hard-selection/README.md` (25 Oct, #2819, claude-110): "Configuration negative (D22): credit and selection are both tie or loss." Graded `grade.json`. Abandoned (configuration).

### MECH-uor-r4-labs-16: SpiralCore / FBS learned routing (offline float sheet)
- What: learned nearest-root routing over SpiralCore BFS / Atomic Ternary FBS atoms, float-trained (D37), exported to integer.
- Evidence: "Learned routing loses to frozen random routing on paired float top-1 in all 8 comparisons" (2 arms × 2 seeds × 2 builds); `G-Fbs-ExportGap` FAIL on top-1. Noted cause: device-atomic backward order flips nearest-root choices and hard routing turns a last-bit difference into a different trajectory (`L/spiralcore-fbs-offline-float-sheet/README.md`, 26 Oct).
- Status: abandoned configuration. Earlier reviews: SpiralCore native attention "INSUFFICIENT EVIDENCE for any change" (`A/spiralcore-attention-independent-review-2026-10-14`).

### MECH-uor-r4-labs-17: Hamilton (quaternion) gate
- What: unit gate q ∈ S³ applied as q ⊗ u per 4-block (G2); G1 rectified-square gate withdrawn by owner (D25).
- Evidence: **proof**: "A norm-preserving Hamilton gate cannot suppress a 4-block's amplitude outside its 10⁻¹² division-by-zero guard core, and inside that core any amplitude attenuation is algebraically locked to a ~10⁶ backward Jacobian blow-up" (`L/r-hamilton-gate-suppression`, 22 Oct). Offline float sheet: `NO_INTRINSIC_AMPLITUDE_SUPPRESSION_DIRECTIONAL_MODULATION_ONLY`; negative vs `IdentityGate_Control` (identity reached 3,908/14,287 and 3,041/14,287 at 256 steps); export gap 262–312 rows, float-vs-integer top-1 agreement 17–20 %; integer evaluator 14.2–14.3 k tok/s (`L/hamilton-gate-offline-float-sheet`).
- Status: kept in M1 as a directional modulation; the "gate" cannot gate.

### MECH-uor-r4-labs-18: Geometric recurrence gates (six-recurrence fit)
- `L/recurrence-gates-six-recurrence-fit/README.md` (25 Oct): instruments 4/4 PASS; outcome "mixed": abelian U(1) control 2,805/1,921 (Build A) and identity-transport control 2,570/2,222–3,183/2,307 D11 top-1 — controls competitive with geometric transports. Status: no geometric credit established (DOC-CLAIM).

### MECH-uor-r4-labs-19: Quaternion-valued weight matrices (Hamilton-block maps)
- What: projection matrices whose blocks are quaternions (4× fewer weights at equal width).
- Evidence: Q256 beats dense at equal total parameters (D152) by 0.018 BPB (6× noise 0.0029); vs dense of equal width costs 0.088 BPB; Q256c 1.4944 BPB (`A/quaternion-weights-2026-10-11`). KEEP (row 2), 11 Oct.
- Status: dormant after D25/D30/D32 (float dense contraction form); spin-native weights listed READY on the mechanism board (other group).

### MECH-uor-r4-labs-20: Icosian weight quantisation (2I codebook; QAT vs post-hoc) — the nanoquantization line
- What: each quaternion weight → scale × one of the 120 unit icosians (binary icosahedral group 2I ⊂ S³), so a block product is a Cayley-table read plus a shift. Variants: single icosian; residual icosian **pair** (direction = product/sum of two icosians); norm as power of two vs f32 vs 1–2-bit mantissa; activation snap onto the same set.
- Where: `A/icosian-qat-2026-10-11`, `A/icosian-pair-2026-10-11`, `A/icosian-mantissa-2026-10-11`, `A/activation-snap-2026-10-11` (all 11 Oct).
- Evidence (BPB vs float quaternion T/Q256c ≈1.494–1.496): single icosian post-hoc snap **+0.141** (mean cosine 0.965), + activation scale +0.265, + full activation snap +0.475; **training the snap in (STE) does not recover it**. Pair + f32 norm +0.016; pair + power-of-two norm +0.071; **pair + 2-bit mantissa (QM2) 1.5148 = +0.020, level with dense D152 1.5136**; QM1 +0.037. "Every quaternion weight … about 19–20 bits against 128 for f32; quality equal to a dense model with the same number of parameters." Activations: post-hoc snap +0.0196, STE-trained snap +0.0231 (worse, ~2× noise). "fully exact quaternion maps at +0.021 against dense at equal parameters."
- Baseline: float quaternion (Q256c) and dense at equal parameters (D152).
- Status: dormant (float dense contraction banned by D25/D32 shortly after); coarse single-icosian snaps archived-negative (D22). Next steps (soft-to-hard schedule; table kernel for exact×exact block products) not run in this slice.
- Why it matters for the thesis: the only measured evidence in the slice that an S³ group codebook works as a weight quantiser at ~5 bits per real weight; and a recorded negative that **STE/QAT underperformed post-hoc snapping** in two independent arms.

### MECH-uor-r4-labs-21: E8 orbit memory in place of the MLP
- What: per head, decode each 8-d query half to the nearest E8 root in O(8), candidates = the 16-root orbit under SpiralCore's 64-element Cl(0,6) group (240 roots = 15 orbits × 16), top-k of 240² value slots, read weighted by rank table × σ(β·s+γ).
- Evidence: D256 dense 1.4078 BPB; learned product-key control P 1.4175 (+0.010); **E8h (half the layers) 1.4406 (+0.033)**; E8a (all) 1.5237 (+0.116). Routing healthy (orbit entropy 3.85–3.87 of 3.91 bits). "The E8 geometry is not credited. P beats E8h by 0.023, about 4× the noise." (`A/e8-orbit-memory-2026-10-11`). A sigmoid-free GPU iteration was pre-registered 25 Oct and blocked by scope (`L/e8-orbit-memory-sigmoid-free-iteration`).
- Status: parked.

### MECH-uor-r4-labs-22: Addressed / product-key memory, pointers and the numeric-value failure (9–11 Oct)
- Evidence: v5 declared acceptance 10/40 vs ≥34 ("EXECUTED, and it MISSES"); v4 panel 31/40 reproduced, 9 misses two mechanisms; numeric addressability: value has an ordered home, pointer split READER 10 / EMITTER 2, pointer attends the sentence frame not the slot; content-route pointer hit rate 0.377 → 0.54, memory 19–23/40 vs bar 25 (matched control 22/40); pointer-gate fine-tune v5 10/40 → 21/40 but open reply panel 43/232 → 28/232 (control 22/232); product-key memory 19/40 vs 27/40 brief; addressed read wrong-value 47→34 of 120 but 1.65× slower tokens/s; fused memory kernel result **RETRACTED** same hour (kernel not in the binary). Exact-memory sieve with the true address 80/80 vs 0/80 without (OMEE GO-FORWARD).
- Status: superseded by D19 object store / FBS turn memory (other groups). Lesson recorded: "The mechanism is not the problem; the key and the write are." Slot-address key (entity prime × attribute prime) "never built".

### MECH-uor-r4-labs-23: Read binding (supervised value binding on the read)
- Evidence: bound mass 0.73 → 0.90 with frozen panel flat (10 Oct); powered 3 seeds: wrong-value failures −17 over 120, memory 57 → 65; geometric read vs its own ablation: wrong-value 49 → 32 of 120, memory 48 → 59, ahead on all three seeds; budget lever exhausted at 16k steps (`A/read-binding*-2026-10-1x`, `A/geometric-read-2026-10-11`). Phase binding variant: +2.0 M params, 13.4× step time, memory 17/20 vs keeper 19/24 — worse.
- Status: KEEP then dormant (D30/D32 substrate change).

### MECH-uor-r4-labs-24: Starling / murmuration sparse read
- What: sparse k-of-n content read (selection by geometric neighbourhood, kept 7), the softmax-free attention candidate.
- Evidence: rung 1 from scratch at chance; rung 2 addresses learn but readout ignores them; rung 3 content gate does not lift recall; vs softmax read at equal budget behind at 512, fails at 1,536 (fixed store evicts); persistent base-3 tree (HoloBox/FBS) fixes retention, recall flat; distillation from a dense teacher: from step 0 stops learning, mid-way lifts; **light distillation, 2× longer: recall 0.780 on 5/5 seeds (KEEP, provisional)**; one seed reaches softmax-level recall at ~69 candidates/query (11–12 Oct, `A/starling-*`).
- Status: float form dormant; discrete `ReadSpec::Flock` became the M1 read. Note the KEEP needed a softmax teacher/surrogate during training.

### MECH-uor-r4-labs-25: Softmax-free reads (rank table, Hamming rank) and SoftSort
- Evidence: rank read +0.040 BPB, Hamming-rank +0.259 vs a 0.01 bar → REJECT (`A/softmax-free-read-2026-10-10`); SoftSort arm stopped by owner before decisive pair (too slow: 5,315 tok/s) (`A/softsort-s-2026-10-11`). D23 then banned softmax anyway (12 Oct).

### MECH-uor-r4-labs-26: D20 matched ordinary control on MQAR
- What: geometric read `rrarra` vs parameter- and compute-matched ordinary attention control (C6), 3 seeds.
- Evidence: the MQAR bench had "no transformer control" (`L/deepseek-d20-matched-control-2026-10-06.md`: VERDICT TRUE). Run: G 0.0073 / 0.9995 / 1.0000 (mean 0.6689, sd 0.573) vs C6 0.2529 / 0.2510 / 0.2563 → **INCONCLUSIVE** by the pre-fixed rule (`A/d20-run-2026-10-06/d20-run-report.md`).
- Lesson: the geometric read can solve MQAR perfectly but trains unreliably (1 of 3 seeds collapses); later D28 banned such comparisons.

### MECH-uor-r4-labs-27: VSA binding
- Evidence: DeepSeek's four VSA negatives reviewed: two did not involve hypervectors; the other two swapped codes into a trained artifact without retraining (`A/vsa-review-2026-10-09`). Retrained native VSA term improves held-out BPB 0.014–0.023; engram table carries most exact memory (removal +0.19–0.20 BPB) (`A/vsa-native-test-2026-10-09`, KEEP). Later `L/r-vsa-hamming-binding` (25 Oct) held, never executed.

### MECH-uor-r4-labs-28: Hopf retained-fibre language test, Hopf sector routing, zeta ring
- Hopf retained fibre (S³→S² observation with explicit fibre): **pre-registered FIT, held, never run** (`L/hopf-retained-fibre-test`, #2825, 25 Oct); census calls it "CONDITIONAL; never tested for language".
- Hopf sector routing (archive, cited): MRR 0.0045 vs 0.0743; 7 then 43 of 512 sectors occupied; the 16 Nov audit rules the control "confounded by occupancy" (arm A keeps 1/456 sectors, chance 0.0022; arm B 1/16, chance 0.0625).
- Zeta/C2 ring: four distinct objects (UOR ring Z/2ⁿ; `PhaseQ29` — "round-trips through f64 and does not close modularly … a real defect"; `UnitS3Q30` with `rotate_common_fiber` = the diagonal U(1) on (z1,z2); routed zeros `γ_k(ln p_to − ln p_from)` binned to 16 bits). Fair ring test specified, not built (OMEE `ZETA-RING-REEVALUATION-2026-11-16.md`).
- Status: never fairly tested for language in this slice.

### MECH-uor-r4-labs-29: D11 integer serving gap (M1 "criterion 2") and the metric pivot to tokens/s
- Evidence: float 0.877 BPB, served 0.933; serving path 0.004–0.009, engine ~1e-6, rest is quantisation (`A/chat-served-gap-attribution-2026-10-09`); measured on the line's artifacts: **1.20138 / 1.24402 / 1.24233 BPB vs ≤0.90 target** (`A/d11-serving-2026-10-10`). Context curve on the D11 path 63.41 tok/s @384 → 56.19 @1,024 → 30.43 @4,096 (`A/context-curve-2026-10-11`). Owner then made generated tokens/s the headline with panel acceptance as gate and BPB "a diagnostic, not a bar" (`A/tokens-per-second-2026-10-11`).
- Lesson (inferred): the switch from BPB to panel+tok/s is why no bits-per-byte number exists for most later models; it reappears only as rank-code bits in Nov.

### MECH-uor-r4-labs-30: CPU training pilot (4–9 Nov, DeepSeek) — stop/copy/termination gates
- What: ~30 small CPU labs fitting geometric stop/termination/copy gates (256-bit sign-signature, eight Hamming prototypes per class; longest-first copy selection; termination oracle; BOS gain; ask-offset solver; carry-hold audit).
- Evidence: most folders are evidence + resource ledgers; several "stopped at the registered preflight"; copy-key-reply contains a REJECT/negative; copy termination oracle analysed sealed traces with oracle BOS. Sampled (see §9).
- Status: development research under D84 (CPU cannot replace a GPU bar). Inferred role: hand-engineering reply termination/copy for the discrete model's chat.

### MECH-uor-r4-labs-31: Serving-time scripted state machines (`question-causal-state`, 2 Dec, Codex)
- What: 50+ sub-labs of patches to `uor-r4-discrete` adding authenticated cursors, "home" handoffs, selective retry and form selection so the frozen D11 reader reproduces specific ordinary conversations ("job is … home"), 48-token ceiling, Wick runs.
- Status: diagnostic; inferred: rule-based serving policy rather than learned behaviour — a sign that the model could not carry the conversation itself. Sampled 4/53 READMEs.

### MECH-uor-r4-labs-32: Row-parallel exact counterfactual and BVG-K batched coordinates (training-speed infrastructure)
- Evidence: rows_v1 parity PASS, negative gate FAIL as required, **56–57× faster proposals**, identical losses (`L/counterfactual-rows-parity-2026-10-18`); BVG-K Stage C2 8/8 controls PASS (`L/m1-bvg-k-block-apply-c2`); baseline-reuse series 16–17 Oct (archive, many custody/blocker records). Bucketed CUDA writer 56× vs full scan at V=4,096 (`L/r-vocab-4096-vs-16384`: 47.9 k vs 23.0 k tok/s at 16,384; full scan 855 vs 219).
- Status: live infra for the discrete learner.

### MECH-uor-r4-labs-33: Integer read forms (Hamming nearest readout, point key)
- `L/integer-nearest-readout` (31 Oct): "the Hamming read's integer form diverges from its float D11 form, while the trunk agrees at both seeds. This configuration of the integer read is negative." `point-key-integer`, `integer-retention-rates` FIT/PASS records. Pattern: float→integer export gap recurs (also MECH-16, -17; OMEE GO-FORWARD: served address margin 670× smaller than float replay, 714,606 vs 479,134,037).

### MECH-uor-r4-labs-34: Exact legal-construction solve (protected/legal set construction)
- Exact host LP/simplex on a dense-ish guard matrix (median 1,033 non-zeros/row; 380×1,920) never finished: "a tooling/solver blocker, not a mechanism negative" (`L/legal-construction-exact-solve`, 23 Oct). Earlier 9 Oct archive series (legal basis diagnosis, coupled residual, donor residual attribution, pair copy bound: "Legal Generate pair changes cannot beat frozen Copy at the first error"). Dormant.

### MECH-uor-r4-labs-35: Serving-side memory sieve (M3)
- `L/m3-qualify-memory` (2 Nov): deterministic sieve extracted and injected the expected value in 6/6 conversations ("Memory: Pickle."), but the model's reply did **not** contain the value in the cases shown (stops at eos). Tool-layer memory works; the model does not use it.

### MECH-uor-r4-labs-36: Lab protocol, harness and pre-registration machinery (infrastructure)
- Pre-registration sheets with `TEST FITNESS: FIT/NOT_FIT` fresh-context review; D22 ("a negative closes the configuration, never the mechanism"); D21 three-negatives pivot rule; D31 instrument defects are not mechanism negatives; D68 decision review holding ~10 items; ratchets d23/d25/d32 counting softmax/matmul/float sites; the Rust `uor-harness` (D30 port, ~110 notes 13–15 Oct, incl. "A check that cannot run no longer reports as a pass", "`check` read its arguments as a rule filter, so `--repo` ran ZERO rules"); D19 exact object store + `UOROBJ01` peer protocol (~25 notes 17 Oct); pod tooling (Runpod → Vast.ai D26). Evidence DOC-CLAIM. Inferred cost: much of Oct 13–19 went to process/custody records rather than model quality (≈60 % of archive folders are tooling/custody).

### MECH-uor-r4-labs-37: External-design reviews (octonion substrate, N3mesis XOR/Hamming, SpiralCore v69)
- XOR/popcount identities "valid under a fixed-width Boolean encoding" but do not establish R4/H4/icosian composition, semantic distance or Fano routing (`A/nemesis-xor-review-2026-10-09`); octonion packing claim "ahead of the code" (`A/octonion-substrate-review-2026-10-09`); SpiralCore attention "INSUFFICIENT EVIDENCE". These are the earliest in-slice checks of the XOR/popcount idea later realised exactly as MECH-08.

## 4. Results table

All DOC-CLAIM (lab's own reported measurement) unless marked. "rank bits" = mean log2(rank+2) (BLOCKERS) or log2(rank+1) (PROBE); BPB = bits per byte on the line's held-out chat stream.

| Metric | Value | Baseline / control | Model / line | Date | Source |
|---|---|---|---|---|---|
| MQAR in-class accuracy | G 0.0073/0.9995/1.0000 | C6 matched attention 0.2529/0.2510/0.2563 | geometric read `rrarra` | 6 Oct | A/d20-run-2026-10-06/d20-run-report.md |
| served BPB vs float | 0.933 vs 0.877 | target ≤0.90 | float geometric stack (softmax read) | 9 Oct | A/chat-served-gap-attribution-2026-10-09 |
| served BPB (line artifacts) | 1.20138 / 1.24402 / 1.24233 | ≤0.90 | D11 engine | 10 Oct | A/d11-serving-2026-10-10 |
| v5 memory panel | 10/40 | declared ≥34 | v5 | 9 Oct | A/v5-declared-acceptance-2026-10-09 |
| pointer hit rate | 0.377 → 0.54; memory 19–23/40 | bar 25/40; unrouted control 20/40 | content-route pointer | 10 Oct | A/ptr-addr-2026-10-10 |
| softmax-free read BPB | rank +0.040, Hamming-rank +0.259 | bar 0.01 vs softmax read | flock reads | 10 Oct | A/softmax-free-read-2026-10-10 |
| E8 half-MLP BPB | 1.4406 (+0.033) | dense 1.4078; learned PK 1.4175 | E8 orbit memory | 11 Oct | A/e8-orbit-memory-2026-10-11 |
| quaternion weights BPB | −0.018 vs dense equal params | D152 dense | Q256 | 11 Oct | A/quaternion-weights-2026-10-11 |
| icosian single snap | +0.141 (STE does not recover) | float quaternion 1.4959 | icosian QAT | 11 Oct | A/icosian-qat-2026-10-11 |
| icosian pair + 2-bit mantissa | 1.5148 (+0.020) ≈ dense 1.5136 | Q256c 1.4944 | QM2 (~19–20 bits/quaternion) | 11 Oct | A/icosian-mantissa-2026-10-11 |
| activation snap | post-hoc +0.0196; STE +0.0231 | QM2g 1.5148 | exact quaternion maps | 11 Oct | A/activation-snap-2026-10-11 |
| geometric read wrong-value | 49 → 32 of 120; memory 48 → 59 | own ablation | read binding | 11 Oct | A/geometric-read-2026-10-11 |
| phase binding | 13.4× step time, memory −2/−4 | keeper | phase binding | 11 Oct | A/phase-binding-2026-10-11 |
| D11 tok/s vs context | 63.41 / 56.19 / 30.43 | ctx 384/1,024/4,096 | D11 product path | 11 Oct | A/context-curve-2026-10-11 |
| starling recall | 0.780, 5/5 seeds | softmax read | starling + light distillation | 12 Oct | A/starling-recall-2026-10-12 |
| rows_v1 admission | P_succ 2,034 → 225 / 205 | FrozenZero control | discrete Relation dose | 18 Oct | L/attention-rows-q1-diagnosis-2026-10-18 |
| rows proposals speed | 56–57× | lanes path | counterfactual rows_v1 | 18 Oct | L/counterfactual-rows-parity-2026-10-18 |
| A8 Relation admission | 1,351 → 551 at Q1 | ½-init rule | A8 address cells | 19 Oct | L/a8-dose-2026-10-19 |
| prime-zeta top-1/top-8 | 38/95 | Q2 null 52/158; R0 24/72 | P8 codebook | 25 Oct | L/r-prime-zeta-vs-nulls §5 |
| learned vs frozen routing | loses 8/8 | frozen random routing | SpiralCore/FBS float sheet | 26 Oct | L/spiralcore-fbs-offline-float-sheet |
| identity gate top-1 | 3,908 & 3,041 /14,287 | Hamilton_Active (lost) | Hamilton gate | 25 Oct | L/hamilton-gate-offline-float-sheet |
| M1 DEV top-1 | 7,002/14,287 (49.0 %) | bigram T2 6,300; unigram 1,226 | M1 19-table trunk | 26 Oct | L/m1-close-saved-model |
| M1 decode tok/s | 11,026 / 10,573 | Apple M1 laptop | M1 | 26 Oct | L/m1-close-saved-model |
| M1 bar (f) top-1 | 7,850 / 7,872 | held-out phrasing panel | M1 | 30 Oct | L/m1-heldout-phrasing-transfer |
| vocab 4,096 vs 16,384 writer tok/s | 47,904 vs 22,977 (bucketed) | full scan 855 vs 219 | discrete writer | 26 Oct | L/r-vocab-4096-vs-16384 |
| asked-fact read | 224→440/512, 329→455/512 | read retrained on served stream | FBS artifact | ~16 Nov | OMEE GO-FORWARD §1 |
| served vs float address margin | 714,606 vs 479,134,037 (670×) | float replay | FBS read | ~16 Nov | OMEE GO-FORWARD §1 |
| scaling probe rank bits | 6.2050 vs 3.4038 (2.80); 3,509 s vs 113.6 s | 7.08 M transformer | geometric stack 6.3 M | 22 Nov | OMEE PROBE-scaling-2026-11-22.md |
| width 256→384 | −0.197 (2 seeds) | 6.208 → 6.011 | geometric stack | 25 Nov | OMEE LEVERS-closed |
| depth 6→8 | +0.067 | 6 layers | geometric stack | 25 Nov | OMEE LEVERS-closed |
| FNet mix (normalised) | 6.624 (+0.61) | no mixing 6.011 | geometric stack | 25 Nov | OMEE ARM-D |
| causal SH-4 mix, n=512 | 5.917 (−0.186) | control 6.103; box-8 5.948 | geometric stack | 26 Nov | OMEE ARM-E |
| Walsh-9 all +1 | 6.3470 (−0.184) | control 6.5309 | geometric stack | 27 Nov | OMEE BLOCKERS |
| CD transport | −0.203 at 2,048, 3.3× cost | control 9.0512 | geometric stack | 27 Nov | OMEE BLOCKERS |
| rivals 8 → 256 | 6.1346 → 4.7451 | same model | two-term objective line | 27 Nov | OMEE BLOCKERS |
| **matched transformer gap** | **4.7028±0.026 vs 4.4106±0.018 = 0.292 bits; top-1 18.2 vs 22.35 %** | transformer w64/l1 | geometric stack 3.2 M | 28 Nov | OMEE BLOCKERS |
| equal-budget gap | 0.2711 (4.6768 vs cosine tf 4.4057); 0.255 @4,096 | transformer cosine | same | 28 Nov | OMEE BLOCKERS |
| probe addressing | served top-1 6.0 → 17.2 %, recall 93.1 % | dense head 18.1 % | served reader | 28 Nov | OMEE BLOCKERS |
| exact ties at top-1 | 489 rows (1 %) | transformer ~0 | geometric stack | 28 Nov | OMEE BLOCKERS |
| step time | 0.738 → 0.531 s/step (own gather kernel) | candle index_select | geometric trainer | 28 Nov | OMEE BLOCKERS |
| ternary layer exactness | fwd/grad_w 0 error; 13.6 GMAC/s fwd | CPU reference | popcount ternary | ~28 Nov | OMEE BLOCKERS |
| 44 M dense ternary core | 5.4984 bits, top-1 349/2,033 | sheet core 5.6238/330 | backend line | ~28 Nov | OMEE HANDOFF-BACKEND |
| bits vs steps | rising after ~4k (5.700@25k → 5.943@50k) | — | both cores | ~28 Nov | OMEE BLOCKERS |
| corpus tokens | 940,832,464 (was 385,284,895) | donor 1,014,570,727 | D87 reasoning corpus | ~28 Nov | OMEE HANDOFF-BACKEND |
| Hopf-MoE parity | G1 logits 1e-7, grads rel 1.3e-5; G2 |Δce| 2.4e-7; G3 byte-identical | PyTorch reference | Rust/CUDA port | 8 Dec | L/hopf-moe-rust-trainer/PARITY-SPEC.md |
| Hopf-MoE probe | 1,777–1,855 tok/s, ce 10.89, OOM step 3 | ln 49152 = 10.80 | 403 M | 8 Dec | same |

## 5. Decisions and pivots (as recorded in this slice)

| Date | Decision | Reason quoted | Source |
|---|---|---|---|
| 19 Sep–5 Oct | D0–D20 (serving contract; D11 native multiplier-free transformerless serving 27 Sep; D12 "gates promote, never kill"; D19 grounded conversation/durable memory first 1 Oct; D20 geometry-first 5 Oct) | timeline table | L/course-correction-2026-10-18/audits/mechanism-census.md:10-28 |
| 9–10 Oct | D21 three-negatives pivot; D22 a negative closes a configuration, never a mechanism | owner asked whether labs "had gone down rabbit holes" | A/lab-pivot-2026-10-09 |
| 11 Oct | tokens/s becomes headline; BPB a diagnostic | owner: "I'm not sure BPB against standard transformers is the correct metric … tokens/s is the best" | A/tokens-per-second-2026-10-11 |
| 12 Oct | D23 no softmax anywhere; D24 no CPU model compute; D25 no matmul, G1 withdrawn | — | A/no-softmax-2026-10-12, A/no-matmul-interlock-2026-10-13 |
| 13 Oct | D26 Vast.ai; D27 Rust-first; D28 no transformer comparisons; D29 banned ops cannot exist in compiled modules; D30 substrate rules; D31 instrument defects ≠ mechanism negatives; D32 discrete substrate, float ban | — | census timeline |
| 18 Oct | D37 float legal in offline training only; D39 M1 definition-of-done, G-Cap gate, injective initialiser, W1–W4 sequence | owner: "I agree with all of your decisions please proceed with them" | L/course-correction-2026-10-18/README.md |
| 19 Oct | D41 one-time offline donor corpus exception (distill-d1) | — | L/d41-offline-donor-2026-10-19 |
| ~22–25 Oct | D68 decision review holds ~10 pre-registered items (Hopf retained fibre, native geometric hinge, read binding, VSA…) | pending M1 Stage T | item READMEs |
| 22 Oct | lawful likelihood for BPB: owner "Yes, a linear ratio (Recommended)" | — | L/m4-lawful-likelihood-bpb |
| 26 Oct | M1 closed (CLOSED_PASS) | five bars | L/m1-close-saved-model |
| 16 Nov | owner directives: "zeta angular router and hopf router should be reexplored regardless"; "Our archive is wrong - zeta ring does work, gcd is very fast"; archive negatives to be audited | — | OMEE ZETA-RING-REEVALUATION, GO-FORWARD §2b |
| 22 Nov | transformer-wrapper product path retired: "kill it — no new product, archive and return to r4." | charter §1, §3.3, §2.10, D11 | A/one-model-end-to-end-out-of-charter-2026-11-22 |
| 25 Nov | "Every recipe lever is now closed"; hardware (32–48 GB card) recommended first | width the only replicated lever | OMEE LEVERS-closed |
| 27 Nov | C4 matched transformer comparator built (in tension with D28) | "Nothing else can say whether we are losing, or where." | OMEE BLOCKERS §Order |
| 8 Dec | owner answers Hopf-MoE parity Q1/Q2 (Studio Hopf quaternion formula; which tensors are 6-bit) | — | L/hopf-moe-rust-trainer/PARITY-SPEC.md:30-33 |

## 6. What went wrong

Stated by the sources:
1. **Objective blind past rank 8 for the whole geometric-stack line** because the fast rival search kernel returned at most 8 (`top8_positions`): −1.07 bits once lifted. The 1.8-bit "architecture gap" was "mostly an objective that could not see past rank eight" (OMEE BLOCKERS).
2. **Untuned LR** (1e-3 everywhere, never swept): −0.14 bits.
3. **Dense metric reported for a sparse served reader** (A1–A4), CLI knobs not reaching the eval spec, flags parsed and ignored (`--writer-address kernel`: byte-identical output), panel pinned at 192 in ≥9 sites, an eval path that OOM'd a 32 GB card — repeated "silent no-op" class.
4. **Wrong corpus for two weeks**: reasoning dropped by the tokenizer prep (31 % of donor generated tokens kept). The same class in Casey's reference Hopf-MoE trainer (B1: 0 assistant turns) plus train/serve mismatches B2–B4.
5. **Leakage**: global transforms (FNet band D3, apparent −1.02 bits) read future tokens; caught by a causality test.
6. **Admission collapse in both arms** of every discrete attention dose (Oct): a shared writer/combine problem, not the treatment.
7. **Float→integer export gaps** (Hamilton gate 262–312 rows; FBS top-1 gap; served address margin 670× smaller; integer Hamming read diverges).
8. **Confounded controls in archive negatives** (Hopf sector routing occupancy; prime pointer n=40; mixer 9 positions) — per the 16 Nov audit.
9. **Bits rising after ~4k steps** on the 941 M corpus in both cores (unresolved objective/schedule defect).
10. **Retracted result**: fused memory kernel numbers came from a binary without the kernel (11 Oct).

Inferred (mine):
- I1. Geometry was never the binding constraint in any matched test in this slice: geometric operators either lost to learned/identity/random controls (E8 vs learned PK; prime-zeta vs nulls; learned vs frozen routing; Hamilton vs identity gate; recurrence gates vs abelian/identity) or gave ≤0.2-bit class effects (dyadic mixing). The positive geometric results are representational *compression* (quaternion/icosian weights at dense quality) rather than modelling power.
- I2. The early-Oct float stack had working capabilities (softmax read, 0.877 BPB, quaternion/icosian weights) that the 12–13 Oct rule set (D23/D25/D32) removed wholesale; the discrete learner that replaced it reached only a bigram+5 % next-token model (M1). The ban preceded any matched demonstration that the replacements worked.
- I3. Metric churn (BPB → panel + tok/s → rank-code bits; log2(rank+1) vs log2(rank+2)) means results across eras are not commensurable; the D87 count-model bar (bits/byte) is never measured in this slice.
- I4. Process load: ≈176 of 374 archive folders are harness/tooling/object-store notes and 54 are custody/qualification records for runs that then stopped at a gate.
- I5. Compute: the 97.3 % readout-table / 2.7 % core split (86 k core params) explains why mixers moved little; the ternary core addressed capacity but hit the rising-bits defect.

## 7. Links to other groups
- `docs/loop/tasks/<item>/<lab-N>/REPORT.md` hold the task REPORTs that many labs here summarise (e.g. claude-112, claude-110, deepseek-140, codex-21/22/26, claude-345/386/387/390) — loop group.
- NCQ lab, Butterfly V4/Stage 2, D97 MatMul-free LM (claude-534), M2 post-mortem, Rung 1/2: `docs/research/ncq-lab-integration-index.md`, `docs/program/POSTMORTEM-M2.md`, `docs/program/ARCHITECTURE-GAP-ANALYSIS.md`, `docs/program/OPERATING-MODEL.md`, `docs/cards/butterfly-v4.md` — program/research group. The 0.292 gap (MECH-01) is the "one matched comparison" the gap analysis cites.
- Decisions D0–D97: `docs/integration/DECISIONS.md`, `archive/integration/DECISIONS-2026-10-19.md` — integration group.
- Crates: `uor-r4-discrete` (M1, prime_zeta, coverage_census), `uor-r4-training` (geometric_stack, e8_memory, native_vector_writer, sh_mix, ternary_dense), `uor-r4-float-train` (FBS), `uor-r4-integer` (D11, loopback), `uor-r4-hopf-train`, `uor-r4-core` (`prime_route_attention.rs` PhaseQ29/UnitS3Q30, `hopf_metric.rs`) — crates group.
- Casey's `train_uor_r4_gpu.py` (Hopf-MoE) originates in Casey-allard/R4 or lexlean-r4 — R4/LexLean group; icosian/2I and SpiralCore/FBS/E8 constructions originate in the SpiralCore/FBS and frameworks repos.
- HF: `caseyallard/uor-r4-m1-model`, `caseyallard/uor-r4-corpus-8k-reasoning` (private) — sources.

## 8. Glossary additions
- **P_succ / admission**: count of rows whose target token's writer cell is among the reader's admitted candidates (reachability) — L/attention-rows-q1-diagnosis-2026-10-18.
- **Q1_STOP_FOR_DIAGNOSIS**: registered stop when admission falls below 500 or ½ of init by batch 4,096.
- **D22 configuration negative**: a loss that closes only the exact tested configuration.
- **TEST FITNESS: FIT / NOT_FIT**: fresh-context reviewer verdict on a pre-registration sheet.
- **D68 hold**: decision-review hold on a registered item.
- **Rank code / rank bits**: mean log2(rank+2) of the target in the model's ordering (BLOCKERS); log2(rank+1) in PROBE-scaling.
- **Rivals / two-term**: hinge over k nearest wrong tokens; tail (k=256) + w·head (nearest rival).
- **Served vs dense**: top-1 through the 256-cell/512-candidate reader vs exact full-vocabulary nearest.
- **Probes**: number of best cells visited by the served reader.
- **Voronoi / sheet objective**: training through the served reader's candidates.
- **UORLUT01 / lut-discrete-trunk/1**: M1's 19-table integer artifact.
- **T2**: query-token bigram count table baseline.
- **QM2**: icosian-pair direction + 2-bit-mantissa scale quaternion weight.
- **Tsallis-16**: Q15 integer entmax-like normaliser in Hopf-MoE (v ← clamp(32768+round(2048d)), squared 4×).
- **B1–B6 / G1–G4**: Hopf-MoE reference bugs and parity gates (PARITY-SPEC).
- **OMEE**: abbreviation used here for `docs/labs/one-model-end-to-end/`.

## 9. Coverage

Docs-index slice: 1,215 doc files (`docs/labs` + `archive/labs`). Every lab unit (604) and every `.md` (817) passed through the inventory script (title/question/result/verdict/metrics extracted). Reading depth by class:

| Class | Units | Read fully | Skimmed (README head + result/verdict lines) | Sampled / scripted only | Reason |
|---|---:|---:|---:|---:|---|
| docs/labs: one-model-end-to-end top-level reports (34 md) | 1 | BLOCKERS, ARM-D, ARM-E, LEVERS, TERNARY-CORE-PLAN, PROBE-scaling, HANDOFF-BACKEND (7) | ZETA-RING §1-3, GO-FORWARD §1/§4 (2) | 25 other md by title + script extraction; 150+ json/evidence files not opened | time; result-bearing files prioritised |
| docs/labs: M1 chain + r-* research items (~45) | 45 | r-prime-zeta §5, m1-close verdict block, hopf-moe PARITY-SPEC | ~40 by headline/verdict lines | instrument code not read | pre-registration boilerplate repetitive |
| docs/labs: attention/K16/A8/admission custody, consumer verifiers, configs, runbooks (~45) | 45 | 0 | README verdict lines for ~12 | rest by title | custody/process records |
| docs/labs: cpu-training-pilot (30 folders, 1,000+ files) | 30 | 0 | README first lines for 10 | evidence JSON/ledgers not opened; 17 folders hold only resource-ledger.json | near-identical evidence |
| docs/labs: question-causal-state (373 files, 53 md) | 1 | 0 | 4 READMEs | 49 md by title | scripted serving patches |
| docs/labs: docs-sync/front-door/wording/spiralcore-wire/object-store/pod/hygiene one-pagers (~70) | 70 | 0 | 0 | title only | documentation maintenance, no measurements |
| docs/labs: course-correction (9 md) | 1 | README | mechanism-census timeline + sections C/D | other 4 audits by title | — |
| docs/labs: top-level protocol/process md (14) | 14 | 0 | README.md head | titles | process |
| archive/labs: model/mechanism experiments (144) | 144 | d20-run-report (verdict sections), e8-orbit-memory, icosian-pair, icosian-mantissa, activation-snap result sections, one-model-end-to-end-out-of-charter README | ~40 by Result/Decision lines (quaternion, icosian-qat, starling-*, read-binding-*, ptr-addr, softmax-free, vsa-*, spiralcore reviews, context-curve, tokens-per-second, d11-serving, chat-served-gap, lab-pivot, softsort) | ~100 by title (titles state results) | titles in this tree are result sentences |
| archive/labs: K16/attention/admission/counterfactual custody (54) | 54 | 0 | 0 | title only | custody; outcomes summarised in docs/labs records |
| archive/labs: harness/tooling/object-store/D30 port (176) | 176 | 0 | 0 | title only | infrastructure; no model measurements |

Scripted outputs (for Stage 2/3 reuse): `/home/user/scripts/uor-r4-labs/out/labs.tsv` (604 units, with folder date, verdict-word counts and metric snippets) and `md-files.tsv` (817 md).

## 10. Dated sequence of lab units (experiments only; tooling/docs-sync excluded)

Date = folder date, else first commit. Title truncated to 110 chars. Tree: L = docs/labs, A = archive/labs.

| Date | Tree | Folder | Title (headline) |
|---|---|---|---|
| 2026-10-06 | A | `d20-run-2026-10-06` | D20 §2 — the geometric read vs an ordinary parameter-matched control |
| 2026-10-09 | A | `answer-span-supervision-2026-10-09` | Answer-span supervision: the training lever's target population is empty on the recorded corpus — October 9 |
| 2026-10-09 | A | `basis-residual-repair-2026-10-09` | Saved-basis residual-qualified numerical repair — October 9 |
| 2026-10-09 | A | `bounded-pair-credit-2026-10-09` | Bounded credit for existing Generate pairs — October 9 |
| 2026-10-09 | A | `bounded-pair-run-2026-10-09` | Bounded original-parent pair learning — 9 October 2026 |
| 2026-10-09 | A | `chat-served-gap-attribution-2026-10-09` | Criterion 2: the served-BPB gap is quantisation, not protocol — and the residual is the model — October 9 |
| 2026-10-09 | A | `consolidation-2026-10-09` | Owner-directed main consolidation, 9 October 2026 |
| 2026-10-09 | A | `coupled-residual-mechanism-2026-10-09` | Coupled residual mechanism diagnosis — 9 October 2026 |
| 2026-10-09 | A | `criterion2-protocol-pin-2026-10-09` | Criterion 2's protocol, pinned: the published float/served pair is a cross-window-count comparison — October 9 |
| 2026-10-09 | A | `direct-legal-construction-2026-10-09` | Direct joint legal-set construction — 9 October 2026 |
| 2026-10-09 | A | `discrete-feedback-attribution-2026-10-09` | Saved discrete-feedback formation attribution — 9 October 2026 |
| 2026-10-09 | A | `donor-residual-attribution-2026-10-09` | Corrected donor constructor: residual attribution — 9 October 2026 |
| 2026-10-09 | A | `early-query-causal-2026-10-09` | Earliest-query intervention on the retained native parent |
| 2026-10-09 | A | `full-donor-run-2026-10-09` | Original-parent complete donor utility run — 9 October 2026 |
| 2026-10-09 | A | `inference-path-fix-result-2026-10-09` | The inference-path change: the pointer moves (0 → 3 of 13) and the pre-declared condition FAILS |
| 2026-10-09 | A | `input-access-trace-2026-10-09` | User-input access in the native bank path |
| 2026-10-09 | A | `lab-pivot-2026-10-09` | Lab review and pivot (9 October 2026, claude, owner decision D21) |
| 2026-10-09 | A | `legal-basis-diagnosis-2026-10-09` | Exact legal-constructor basis diagnosis — 9 October 2026 |
| 2026-10-09 | A | `nemesis-xor-review-2026-10-09` | R4 XOR/Hamming document: expert mathematical and implementation review |
| 2026-10-09 | A | `numeric-addressability-plan-2026-10-09` | Plan: making a numeric value addressable (Options A and B, costed, with the test and its falsifier) |
| 2026-10-09 | A | `numeric-addressability-probe-2026-10-09` | The untrained addressability probe: the value DOES have an ordered home — addressability is refuted at the sto |
| 2026-10-09 | A | `numeric-pointer-split-2026-10-09` | The pointer split: READER 10, EMITTER 2 — and the full two-digit run is never selected |
| 2026-10-09 | A | `numeric-pointer-trace-2026-10-09` | The pointer trace is BUILT and BROKEN: its positive control fails, so no row is classified |
| 2026-10-09 | A | `numeric-reader-vs-emitter-2026-10-09` | The reader-versus-emitter split: the memory-read instrument cannot run on this artifact, and the pointer trace |
| 2026-10-09 | A | `numeric-trace-reproduction-2026-10-09` | The missing control is FIXED: 13 of 13 byte for byte — and the split is still VOID |
| 2026-10-09 | A | `occurrence-joint-credit-2026-10-09` | Complete donor utility for coupled episode learning — 9 October 2026 |
| 2026-10-09 | A | `octonion-substrate-review-2026-10-09` | Octonion substrate proposal: source and arithmetic review |
| 2026-10-09 | A | `open-reply-panel-2026-10-09` | The open reply panel's 189 failures are diffuse: 43/232 reproduced per category, no dominant mechanism, Phase  |
| 2026-10-09 | A | `pair-copy-bound-2026-10-09` | Legal Generate pair changes cannot beat frozen Copy at the first error — 9 October 2026 |
| 2026-10-09 | A | `pair-proposal-attribution-2026-10-09` | Pair proposal attribution at the earliest remaining error — 9 October 2026 |
| 2026-10-09 | A | `panel-freeze-2026-10-09` | Frozen acceptance panel `conversational-v5*` for #2029 criterion 1 — 2026-10-09 |
| 2026-10-09 | A | `pcopy-accessor-handover-2026-10-09` | The accessor is bounded, and here is exactly where it goes — not completed |
| 2026-10-09 | A | `pcopy-mass-read-2026-10-09` | The copy mass, read on the public path: the gate validates 166/166, the frame carries the mass, and the digits |
| 2026-10-09 | A | `pcopy-posread-2026-10-09` | The word control survives the per-position read — and three of its rows were inflated by up to 14× |
| 2026-10-09 | A | `pcopy-read-attempt-2026-10-09` | Step 1 cannot be read from outside the crate: the mixture row is PRIVATE, and the smallest addition is named |
| 2026-10-09 | A | `pointer-positional-read-2026-10-09` | The positional read: answer (b) — the value's position is KEPT and the attention never lands on it |
| 2026-10-09 | A | `pointer-selected-ids-decode-2026-10-09` | Decoding what the pointer attends: the sentence FRAME, never the varying slot |
| 2026-10-09 | A | `pointer-target-change-plan-2026-10-09` | Plan: the pointer target change (the first step in this line that costs money) |
| 2026-10-09 | A | `prefix-vector-run-2026-10-09` | Original-parent coordinated Prefix run — 9 October 2026 |
| 2026-10-09 | A | `prefix-vector-transaction-2026-10-09` | Coordinated Prefix transactions — 9 October 2026 |
| 2026-10-09 | A | `protected-discrete-feedback-2026-10-09` | Protected discrete feedback from saved native credit — 9 October 2026 |
| 2026-10-09 | A | `protected-joint-construction-2026-10-09` | Protected joint Prefix/Generate construction |
| 2026-10-09 | A | `protected-margin-credit-2026-10-09` | Shared native pooled-margin credit |
| 2026-10-09 | A | `quantized-protection-attribution-2026-10-09` | Saved quantized-protection attribution |
| 2026-10-09 | A | `reader-side-fix-plan-2026-10-09` | Plan: a reader-side fix for the two-token run (reader 10, emitter 2) |
| 2026-10-09 | A | `residual-pool-competition-2026-10-09` | Earliest corrected-donor residual: saved pooled competition — 9 October 2026 |
| 2026-10-09 | A | `saved-pair-incidence-2026-10-09` | Saved ordered-pair incidence and protected sharing — October 9 |
| 2026-10-09 | A | `span-extraction-2026-10-09` | Span extraction on the pointer panel — October 9 |
| 2026-10-09 | A | `spiralcore-live-review-2026-10-09` | Hosted SpiralCore v69: exact E8 actions and the native learning boundary |
| 2026-10-09 | A | `token-identity-stop-open-population-2026-10-09` | Token-identity copy stop: the open population is empty, and why |
| 2026-10-09 | A | `v4-memory-panel-reproduction-2026-10-09` | v4 memory panel: 31/40 reproduced from the artifact, the 9 misses are two mechanisms, no bounded lever — Octob |
| 2026-10-09 | A | `v5-declared-acceptance-2026-10-09` | The v5 declared acceptance run: EXECUTED, and it MISSES — 10 of 40 against a declared ≥ 34 |
| 2026-10-09 | A | `v5-numeric-diagnosis-2026-10-09` | Why the numeric memory rows fail: the value is not delivered, and it is not confusion |
| 2026-10-09 | A | `vsa-native-test-2026-10-09` | Native VSA retraining test: result (9 October 2026) |
| 2026-10-09 | A | `vsa-review-2026-10-09` | Independent review: DeepSeek's VSA negatives (issue #820, 8 Oct 2026) |
| 2026-10-10 | A | `addressed-memory-2026-10-10` | Product-key memory trained into the M1 stack at the anchor's own steps: 19/40 on both seeds against the brief' |
| 2026-10-10 | A | `binding-dense-2026-10-10` | Binding-dense mixture: doubling the binding families at the same recall dose makes the memory panel worse (20/ |
| 2026-10-10 | A | `d11-serving-2026-10-10` | Criterion 2, measured for the first time on this line's artifacts: the D11 engine is bit-exact and the charted |
| 2026-10-10 | A | `d22-constructor-2026-10-10` | D22 constructor — owner-requested session transfer |
| 2026-10-10 | A | `m2-bank-transfer-interrupted-2026-10-10` | Bank-mixture cycle interrupted by D22 — 10 October 2026 |
| 2026-10-10 | A | `m2-bottleneck-2026-10-10` | Episode-bottleneck learning improves complete replies |
| 2026-10-10 | A | `m2-bottleneck-resume-2026-10-10` | Bottleneck continuation retains a small complete-reply gain |
| 2026-10-10 | A | `m2-cross-145-2026-10-10` | Cross-state continuation from the saved 145-reply model |
| 2026-10-10 | A | `m2-cross-resume-2026-10-10` | Cross-state continuation from the saved 22-reply model |
| 2026-10-10 | A | `m2-cross-state-2026-10-10` | Cross-state continuation improves saved complete replies |
| 2026-10-10 | A | `m2-fresh-437-2026-10-10` | Saved437 fails fresh memory-bank qualification |
| 2026-10-10 | A | `m2-joint-reply-2026-10-10` | Joint Context and prototype complete-reply qualification |
| 2026-10-10 | A | `m2-pooled-rank-2026-10-10` | Native pooled-token ranking clears the development threshold |
| 2026-10-10 | A | `m2-prototype-reply-2026-10-10` | Prototype-enabled complete-reply qualification |
| 2026-10-10 | A | `m2-reply-gradient-2026-10-10` | Ordinary complete-reply gradient learning from the accepted native model |
| 2026-10-10 | A | `m2-stratified-reply-2026-10-10` | Stratified complete-reply fitting qualification |
| 2026-10-10 | A | `mixture-dose-2026-10-10` | The mixture dose: a 10 % recall share doubles the memory half at no measurable reply cost, while abstention ne |
| 2026-10-10 | A | `pointer-gate-finetune-2026-10-10` | Moved |
| 2026-10-10 | A | `pointer-identity-2026-10-10` | Token-identity pointer: the term reaches the failure mode (wrong-value 17 → 12) and still leaves memory at 19/ |
| 2026-10-10 | A | `ptr-addr-2026-10-10` | The exact content-route pointer: the address key raises the pointer's hit rate 0.377 → 0.54 at no likelihood c |
| 2026-10-10 | A | `read-binding-2026-10-10` | Read-binding supervision reaches its own objective (bound mass 0.73 → 0.90) and leaves the frozen panel flat — |
| 2026-10-10 | A | `softmax-free-read-2026-10-10` | Softmax-free reads for the served stack: rank-table and Hamming-rank flock reads — October 10 |
| 2026-10-10 | L | `pointer-gate-finetune-2026-10-10` | The pointer-gate fine-tune moves v5 memory 10/40 → 21/40 and costs the open reply panel 43/232 → 28/232 (match |
| 2026-10-11 | A | `activation-snap-2026-10-11` | Exact activations: a post-hoc snap costs +0.020 BPB on exact-weight models, and training it in does not help ( |
| 2026-10-11 | A | `addressed-read-2026-10-11` | Exact addressed memory at the read: the product-key address replaces the search, the wrong-value rate falls 47 |
| 2026-10-11 | A | `addressed-read-lean-2026-10-11` | The lean addressed read: the same failure-mode gain at a fraction of the state — and the price the last cycle  |
| 2026-10-11 | A | `answer-path-2026-10-11` | Which path produces the answer: the read does, the copy head does not — a causal attribution in four serving-t |
| 2026-10-11 | A | `context-curve-2026-10-11` | The context curve: served tokens/s at 384 / 1,024 / 4,096 on the D11 product path — and the O(n) prize is boun |
| 2026-10-11 | A | `e8-orbit-memory-2026-10-11` | E8 orbit memory in place of the MLP, rung 1: half the MLPs go within the bar, but learned keys beat fixed E8 a |
| 2026-10-11 | A | `fused-memory-kernel-2026-10-11` | RETRACTED (2026-10-11, the same hour): the kernel was never in the binary that produced these numbers |
| 2026-10-11 | A | `geometric-read-2026-10-11` | The geometric read against its own ablation: ahead on every seed, aggregate wrong-value 49 → 32 of 120 |
| 2026-10-11 | A | `head-ablation-2026-10-11` | The head ablation: silencing the supervised read layer removes the answers, not just their accuracy |
| 2026-10-11 | A | `icosian-mantissa-2026-10-11` | Exact multiplier-free weights at dense quality: residual icosian pairs with a 2-bit-mantissa norm (11 October  |
| 2026-10-11 | A | `icosian-pair-2026-10-11` | Residual icosian pairs: the pair fixes the direction (+0.016 BPB with an f32 norm); the power-of-two norm is t |
| 2026-10-11 | A | `icosian-qat-2026-10-11` | Icosian weights: a post-hoc snap costs +0.141 BPB, and training the snap in does not recover it (11 October 20 |
| 2026-10-11 | A | `native-bound-content-2026-10-11` | Native Bound Content Connection (11 October 2026) |
| 2026-10-11 | A | `phase-binding-2026-10-11` | Phase binding: the geometric route to exact binding costs 2 M parameters and 13.4× the training time, and read |
| 2026-10-11 | A | `quaternion-weights-2026-10-11` | Quaternion-valued projection matrices — October 11 |
| 2026-10-11 | A | `read-binding-16k-2026-10-11` | Read binding at 16,000 steps: the mechanism holds, and the budget lever is exhausted |
| 2026-10-11 | A | `read-binding-margin-2026-10-11` | The competing-mass margin: the read separates twice as sharply and the answers do not move |
| 2026-10-11 | A | `read-binding-powered-2026-10-11` | Read binding, powered: three seeds against matched controls — the failure mode the read produces falls 17 rows |
| 2026-10-11 | A | `read-binding-scaled-2026-10-11` | Read binding at 8,000 steps: the mechanism's advantage doubles and the paired test turns significant — wrong-v |
| 2026-10-11 | A | `softsort-s-2026-10-11` | Arm S (SoftSort rank-consistent training): stopped by owner direction — October 11 |
| 2026-10-11 | A | `starling-anneal-2026-10-11` | Starling read, rung 2: the addresses learn, but the readout does not use them (11 October 2026) |
| 2026-10-11 | A | `starling-content-2026-10-11` | Starling read, rung 3: a content gate on the kept 7 does not lift recall; the value path is suspect (11 Octobe |
| 2026-10-11 | A | `starling-pivot-2026-10-11` | Starling read pivot: selection works and the value path works; the read does not learn to pick the source by c |
| 2026-10-11 | A | `starling-read-2026-10-11` | Starling read, rung 1: recall at chance when trained from scratch — October 11 |
| 2026-10-11 | A | `tokens-per-second-2026-10-11` | The metric the product needs: measured tokens/s, GPU on a pod — and the addressed read loses 1.65× there |
| 2026-10-11 | A | `unified-geometric-integration-2026-10-11` | Unified geometric integration (11 October 2026) |
| 2026-10-11 | A | `whole-path-learning-2026-10-11` | Whole-Path Geometric Learning Design (11 October 2026) |
| 2026-10-12 | A | `copy-span-oracle-2026-10-12` | The copy-span oracle: the forced-copy oracle's attention half, implemented |
| 2026-10-12 | A | `d23-learning-law-design-2026-10-12` | The D23 replacement learning law: geometric replacements for softmax, built for GPU |
| 2026-10-12 | A | `gate-ops-2026-10-12` | OP1 (G2 only) — the Hamilton rotation gate, implemented (2026-10-12; owner amendment 2026-10-13) |
| 2026-10-12 | A | `instruction-reconciliation-2026-10-12` | Current instructions, operator sequence and tracker reconciliation |
| 2026-10-12 | A | `margin-objective-2026-10-12` | The rank-margin objective: D23's first softmax-free training objective, with its CUDA kernel |
| 2026-10-12 | A | `no-cpu-gpu-only-2026-10-12` | No CPU model compute, no non-decisive GPU work, and the softmax ratchet (12 October 2026) |
| 2026-10-12 | A | `no-softmax-2026-10-12` | Absolute No-Softmax Owner Direction |
| 2026-10-12 | A | `operator-phase-2026-10-12` | The operator phase: geometric replacements for the gate, projections and head |
| 2026-10-12 | A | `owner-ruling-and-storage-2026-10-12` | The owner's arithmetic ruling, and moving the lab data out of every checkout |
| 2026-10-12 | A | `softmax-census-2026-10-12` | The D23 softmax census: where normalized exponentials actually live, and the checker for compliance claims |
| 2026-10-12 | A | `spiralcore-fbs-projection-2026-10-12` | SpiralCore BFS plus retained Atomic Ternary FBS projection |
| 2026-10-12 | A | `starling-bootstrap-2026-10-12` | Why starling learning is a lottery, and a dense bootstrap that removes it (12 October 2026) |
| 2026-10-12 | A | `starling-context-2026-10-12` | Starling read against the softmax read at equal budget: behind at 512, fails at 1536 because a fixed store evi |
| 2026-10-12 | A | `starling-distill-2026-10-12` | Starling selector distillation from a dense content teacher: from step 0 it stops learning; started half-way i |
| 2026-10-12 | A | `starling-distill-sweep-2026-10-12` | Starling distillation weight and start sweep: a heavier KL raises the hit rate but breaks the readout; a light |
| 2026-10-12 | A | `starling-readout-2026-10-12` | Starling readout self-distillation with the tree: one seed reaches softmax-level recall at about 69 candidates |
| 2026-10-12 | A | `starling-recall-2026-10-12` | Starling read, light distillation trained twice as long: recall 0.780, stable on 5 of 5 seeds (KEEP, provision |
| 2026-10-12 | A | `starling-surrogate-2026-10-12` | Starling read with a training-only softmax surrogate: content selection is learned, recall lifts off chance un |
| 2026-10-12 | A | `starling-tree-2026-10-12` | Starling read with a persistent base-3 tree (HoloBox/FBS): retention fixed, recall flat across distance at 6–3 |
| 2026-10-12 | A | `whole-path-implementation-2026-10-12` | Bound Whole-Path Source Implementation (12 October 2026) |
| 2026-10-12 | A | `whole-path-recovery-2026-10-12` | Whole-Path CUDA, Replay And Episode Credit (12 October 2026) |
| 2026-10-13 | A | `count-reference-2026-10-13` | Native rung-0 masked TRAIN count-reference repair |
| 2026-10-13 | A | `discrete-driver-cost-2026-10-13` | Discrete driver and measured enumeration cost |
| 2026-10-13 | A | `discrete-flock-writer-integration-2026-10-13` | Discrete flock and shared vector writer integration |
| 2026-10-13 | A | `discrete-geometric-learning-2026-10-13` | Discrete SpiralCore/FBS context, shared vector writer and learning proposals |
| 2026-10-13 | A | `discrete-murmuration-read-2026-10-13` | Discrete murmuration read: a SpiralCore-transported flock on the shared integer carrier (design) — 13 October  |
| 2026-10-13 | A | `geometric-head-shared-writer-2026-10-13` | Geometric product head and shared native vector writer |
| 2026-10-13 | A | `hamilton-linear-2026-10-13` | OP2 — the fused Hamilton projection, implemented (2026-10-13) |
| 2026-10-13 | A | `m1-deterministic-reply-grader-2026-10-13` | M1 Deterministic Reply Grader & Diagnostic Re-Score (D28 / D31 / R14) — 13 October 2026 |
| 2026-10-13 | A | `murmuration-design-2026-10-13` | The murmuration read: design from SpiralCore's source and the murmurations paper (2026-10-13) |
| 2026-10-13 | A | `recurrence-geometric-gates-2026-10-13` | The geometric recurrence gates: dependency 3 of the rung-0 sheet (2026-10-13) |
| 2026-10-13 | A | `rung0-complete-path-2026-10-13` | Native rung-0 complete learning/output path repair |
| 2026-10-13 | A | `s1-s2-float-preservation-2026-10-13` | S1/S2 floating-point qualification — preserved, inactive |
| 2026-10-13 | A | `starling-rung0b-source-2026-10-13` | Rung 0b source: the lawful native starling / murmuration read (2026-10-13) |
| 2026-10-14 | A | `a2-pilot-2026-10-14` | A2 seed-1 diagnostic pilot |
| 2026-10-14 | A | `a2-pilot-diagnosis-2026-10-14` | A2 pilot diagnosis and completion admission — 14 October 2026 |
| 2026-10-14 | A | `completion-quarter-runbook-2026-10-14` | Completion quarter scoring runbook — 14 October 2026 |
| 2026-10-14 | A | `completion-scoring-readiness-2026-10-14` | Completion scoring readiness — 14 October 2026 |
| 2026-10-14 | A | `discrete-admission-2026-10-14` | Discrete pilot admission and reporting |
| 2026-10-14 | A | `dispatch-divergences-2026-10-14` | Three rules that were registered and never ran |
| 2026-10-14 | A | `f9-reply-grader-and-prime-zeta-complex-routing-2026-10-14` | F9 Deterministic Reply Grader Number-Boundary Fix & Prime-Zeta Complex Routing Pre-Registration |
| 2026-10-14 | A | `finite-relational-head-design-2026-10-14` | Prime-Zeta Mechanism Doc Correction and Finite Relational Head Design Card — 2026-10-14 |
| 2026-10-14 | A | `prime-zeta-construction-2026-10-14` | Prime-Zeta Complex Routing Construction Qualification — 2026-10-14 |
| 2026-10-14 | A | `recon-dag-reader-2026-10-14` | The DAG reader: an on-demand backend, and two claims that are not the same claim |
| 2026-10-14 | A | `rung0-completion-release-2026-10-14` | Rung-0 completion — owner release plan (D4 gate, per seed) |
| 2026-10-14 | A | `seed2-baseline-authentication-2026-10-14` | Seed-2 checkpoint-zero authentication — 14 October 2026 |
| 2026-10-14 | A | `spiralcore-attention-assessment-2026-10-14` | SpiralCore, Cantor–Abraxas and the proposed attention head |
| 2026-10-14 | A | `spiralcore-attention-independent-review-2026-10-14` | Independent adversarial review: SpiralCore reconstruction-native attention |
| 2026-10-14 | A | `spiralcore-native-attention-review-2026-10-14` | SpiralCore as a native reconstruction and attention substrate |
| 2026-10-14 | L | `rung0-pilot-release-2026-10-14` | Rung-0 pilot — owner release plan (D4 gate) |
| 2026-10-15 | A | `admission-rank-fixture-runner-2026-10-15` | Standalone `C-R1..C-R6` GPU Fixture Runner (`uor-r4.admission-rank-fixture-runner/1`) |
| 2026-10-15 | A | `admission-rank-hinge-2026-10-15` | D-R admission-rank objective — source and fixture scaffolding |
| 2026-10-15 | A | `admission-rank-qualification-runbook-2026-10-15` | D-R Qualification Runbook — Step-0 CUDA Build/Clippy Gate, `C-R1..C-R6`, `G-Pre` (`K=16` Checkpoint-0 Ceiling) |
| 2026-10-15 | A | `admission-redirect-packet-2026-10-15` | Admission redirect D-Packet — historical data/configuration binding |
| 2026-10-15 | A | `fresh-scoring-eval-2026-10-15` | Fresh-scoring eval-only path — source delivery, NOT_RUN |
| 2026-10-15 | A | `k16-admission-validators-2026-10-15` | K16 redirect admission validators — source-only |
| 2026-10-15 | A | `k16-timing-2026-10-15` | Moved |
| 2026-10-15 | A | `readspec-relation-m1-construction-2026-10-15` | Stage M1 `ReadSpec::Relation` Source Slice (`crates/uor-r4-discrete`) — 2026-10-15 |
| 2026-10-15 | A | `relation-subpanel-audit-2026-10-15` | Stage M2 relation sub-panel, schedule, and zero-trit attribution receipt tooling — 15 October 2026 |
| 2026-10-15 | A | `route-learning-slot-2026-10-15` | Route learning-slot receipt tooling — 15 October 2026 |
| 2026-10-15 | A | `rung0-stage-a-sweep-2026-10-15` | Stage-A K-sweep — G-A FAIL, eval-time widening closed (2026-10-15) |
| 2026-10-15 | A | `stage-a-admission-instrument-2026-10-15` | Stage-A admission instrument — D-A (2026-10-15) |
| 2026-10-15 | L | `k16-timing-2026-10-15` | K16 synchronized 100-batch timing instrument (2026-10-15) |
| 2026-10-16 | A | `counterfactual-baseline-reuse-2026-10-16` | Exact counterfactual baseline reuse — design, 16 October 2026 |
| 2026-10-16 | A | `counterfactual-baseline-reuse-implementation-2026-10-16` | Exact GPU baseline reuse — implementation, 16 October 2026 |
| 2026-10-16 | A | `counterfactual-controls-2026-10-16` | Counterfactual U/D finite controls — 16 October 2026 |
| 2026-10-16 | A | `counterfactual-controls-pass-2026-10-16` | Counterfactual finite-control pass — 16 October 2026 |
| 2026-10-16 | A | `counterfactual-controls-run-2026-10-16` | Counterfactual finite-control execution — 16 October 2026 |
| 2026-10-16 | A | `counterfactual-decomposition-2026-10-16` | Counterfactual-kernel decomposition — design only |
| 2026-10-16 | A | `counterfactual-decomposition-run-2026-10-16` | Counterfactual decomposition result — 16 October 2026 |
| 2026-10-16 | A | `counterfactual-execution-readiness-2026-10-16` | Counterfactual execution readiness — 16 October 2026 |
| 2026-10-16 | A | `counterfactual-image-binding-2026-10-16` | Counterfactual compiled-image/resource binding — 16 October 2026 |
| 2026-10-16 | A | `counterfactual-instrument-2026-10-16` | Counterfactual decomposition instrument — source delivery |
| 2026-10-16 | A | `counterfactual-reuse-resource-refusal-2026-10-16` | Preserve baseline-reuse resource refusals — 16 October 2026 |
| 2026-10-16 | A | `k16-qualification-2026-10-16` | K16 qualification attempt — step-0 CUDA build blocker |
| 2026-10-16 | A | `k16-qualification-restart-2026-10-16` | K16 qualification restart — G-Pre/C-R6 receipt-interface blocker |
| 2026-10-16 | A | `k16-qualification-restart4-2026-10-16` | K16 qualification restart 4 — mandatory fixture clippy gate halted |
| 2026-10-16 | A | `k16-qualification-restart5-2026-10-16` | K16 qualification restart 5 — G-Pre/C-R pass, timing sample-count blocker |
| 2026-10-16 | A | `propose-subphase-diagnostic-2026-10-16` | Proposal sub-phase diagnostic — source-only instrumentation |
| 2026-10-16 | A | `propose-subphase-diagnostic-run-2026-10-16` | Checkpoint-0 propose sub-phase diagnostic — sealed execution |
| 2026-10-17 | A | `attention-cell-reference-scorer-2026-10-17` | Lab Record — Standalone Rust Same-Cell Reference Scorer (`attention-cell-reference-scorer`) (2026-10-17) |
| 2026-10-17 | A | `attention-hash-domains-2026-10-17` | Attention artifact hash domains — 17 October 2026 |
| 2026-10-17 | A | `attention-preflight-2026-10-17` | Attention preflight: Battery3 completion and retained Battery2 stop — 17 October 2026 |
| 2026-10-17 | A | `attention-unit2b-runner-2026-10-17` | Learned copy-successor link: Unit2b runner follow-up — 17 October 2026 |
| 2026-10-17 | A | `counterfactual-baseline-reuse-controls-2026-10-17` | Baseline-reuse finite admission — 17 October 2026 |
| 2026-10-17 | A | `counterfactual-baseline-reuse-driver-595-2026-10-17` | Baseline-reuse finite environment qualification — 17 October 2026 |
| 2026-10-17 | A | `counterfactual-baseline-reuse-finite-pass-2026-10-17` | Baseline-reuse finite controls — 17 October 2026 |
| 2026-10-17 | A | `counterfactual-baseline-reuse-timing-startup-2026-10-17` | Baseline-reuse timing startup — 17 October 2026 |
| 2026-10-17 | A | `counterfactual-baseline-reuse-timing-uuid-blocker-2026-10-17` | Baseline-reuse timing UUID blocker — 17 October 2026 |
| 2026-10-17 | A | `host-diagnostics-2026-10-17` | Host diagnostics 2026-10-17 — Stage-A K-sweep re-score and D34 successor tables (kimi/pm1) |
| 2026-10-17 | A | `native-relation-learning-path-2026-10-17` | Native Relation learning path — 17 October 2026 |
| 2026-10-18 | A | `d37-offline-float-2026-10-18` | Moved |
| 2026-10-18 | A | `k16-inactive-archive-2026-10-18` | Moved |
| 2026-10-18 | A | `k16-rows-qualification-2026-10-18` | Moved |
| 2026-10-18 | A | `optimization-path-2026-10-18` | Moved |
| 2026-10-18 | L | `a1-completion-docs-2026-10-18` | A1 completion synced to canonical docs; the #2700 claim corrected — 2026-10-18 |
| 2026-10-18 | L | `a2-r2-docs-2026-10-18` | A2 completion and R2 start synced to canonical docs — 2026-10-18 |
| 2026-10-18 | L | `attention-dose1-dispatch-2026-10-18` | PM Dose 1 dispatch record — 18 October 2026 |
| 2026-10-18 | L | `attention-dose1-packet-2026-10-18` | Dose 1 selected packet and fresh-source seal — 18 October 2026 |
| 2026-10-18 | L | `attention-dose1-strategic-stop-2026-10-18` | Dose 1 strategic stop and preserved partials — 18 October 2026 |
| 2026-10-18 | L | `attention-rows-q1-diagnosis-2026-10-18` | Paired rows_v1 Q1 diagnostic stop and sealed custody — 18 October 2026 |
| 2026-10-18 | L | `attention-state-2026-10-18` | State of attention — 18 October 2026 |
| 2026-10-18 | L | `bvgk-c2-block-apply-2026-10-18` | BVG-K Stage C2: block apply and schedule — 2026-10-18 |
| 2026-10-18 | L | `bvgk-rowsk-scoring-2026-10-18` | BVG-K Stage C, piece 1: K-coordinate row-parallel scoring — 2026-10-18 |
| 2026-10-18 | L | `c1-sheet-shape-repair-2026-10-18` | C1 sheet-shape repair — 2026-10-18 |
| 2026-10-18 | L | `core-geometry-docs-2026-10-18` | Core README and geometry front-door corrections — 2026-10-18 |
| 2026-10-18 | L | `counterfactual-rows-parity-2026-10-18` | Row-parallel exact counterfactual — GPU parity and timing, 18 October 2026 |
| 2026-10-18 | L | `course-correction-2026-10-18` | Course correction — owner-directed programme review and D39 (2026-10-18) |
| 2026-10-18 | L | `coverage-census-2026-10-18` | Coverage census instrument (D39 item 2) — 2026-10-18 |
| 2026-10-18 | L | `d37-offline-float-2026-10-18` | D37: offline-training float allowance, 2026-10-18 |
| 2026-10-18 | L | `driver-rows-path-2026-10-18` | Training driver: opt-in row-parallel counterfactual path, 18 October 2026 |
| 2026-10-18 | L | `injective-codebook-init-2026-10-18` | Injective codebook initialization for new lineages (D39 item 3) — 2026-10-18 |
| 2026-10-18 | L | `k16-four-role-execution-2026-10-18` | K16 four-role execution and final custody — 18 October 2026 |
| 2026-10-18 | L | `k16-inactive-archive-2026-10-18` | K16 count-hardening source retained inactive — 18 October 2026 |
| 2026-10-18 | L | `k16-rows-qualification-2026-10-18` | K16 rows qualification — 18 October 2026 |
| 2026-10-18 | L | `k16-rows-timing-source-2026-10-18` | K16 rows timing source and release integration — 18 October 2026 |
| 2026-10-18 | L | `optimization-path-2026-10-18` | Optimization path record — 2026-10-18 |
| 2026-10-18 | L | `r1-completion-docs-2026-10-18` | R1 completion synced to canonical docs; A2 started — 2026-10-18 |
| 2026-10-18 | L | `rows-v1-consumer-config-schema-2026-10-18` | Typed `rows_v1` `DriverConfigRecord` Schema Compatibility in `attention_reference.rs` — 2026-10-18 (`antigravi |
| 2026-10-18 | L | `wasm-serving-runtime-2026-10-18` | WebAssembly D11 Integer Serving Runtime and Audit Gate (#1172, PR #2654) |
| 2026-10-19 | L | `a8-dose-2026-10-19` | A8 address-cells learned-attention dose — Relation arm Q1 diagnostic stop (2026-10-19) |
| 2026-10-19 | L | `a8-dose-runbook-2026-10-19` | A8 address-cells learned-attention dose: staged runbook for owner release (2026-10-19) |
| 2026-10-19 | L | `a8-runbook-controls-erratum-2026-10-19` | A8 runbook inherited-controls erratum 2026-10-19 |
| 2026-10-19 | L | `a8-training-configs-2026-10-19` | A8 address-cells learning sheet: FIT, registered in source, configs staged (2026-10-19) |
| 2026-10-19 | L | `address-cells-codebook-2026-10-19` | Address-structured injective codebook: constructor and exporter (source piece (a)) — 2026-10-19 |
| 2026-10-19 | L | `address-cells-consumer-verifier-2026-10-19` | Address-Structured Injective Cells (`A8` / `S8` / `P8` / `P16` / `A16`) Pre-Flight & `A8` Learning-Dose Consum |
| 2026-10-19 | L | `address-cells-preflight-2026-10-19` | Address-structured injective cells — zero-update pre-flight receipt (2026-10-19) |
| 2026-10-19 | L | `address-cells-preflight-configs-2026-10-19` | Address-structured cells pre-flight: staged arm configs — 2026-10-19 |
| 2026-10-19 | L | `admission-anchor-controller-2026-10-19` | Admission-preserving A8 controller and finite source qualification |
| 2026-10-19 | L | `admission-preserving-2026-10-19` | Admission-preserving A8 acceptance-rule DRAFT  2026-10-19 |
| 2026-10-19 | L | `admission-preserving-qualification-2026-10-19` | Admission-preserving dose — finite qualification binding (2026-10-19) |
| 2026-10-19 | L | `c2-injective-consumer-verifiers-2026-10-19` | W3 BVG-K Stage C2 and Injective-Attention Pre-Flight Consumer Verifiers — 2026-10-19 |
| 2026-10-19 | L | `d41-offline-donor-2026-10-19` | D41 — one-time offline donor corpus exception (2026-10-19) |
| 2026-10-19 | L | `distill-d1-consumer-verifier-2026-10-19` | Distill-D1 Donor Corpus Host-Only Consumer Verifier (October 19, 2026) |
| 2026-10-19 | L | `injective-attention-runbook-2026-10-19` | Injective-codebook learned-attention test: staged runbook for owner release — 2026-10-19 |
| 2026-10-19 | L | `injective-preflight-and-c2-qualify-2026-10-19` | Dispatch 6257564516: BVG-K C2 qualification PASS; injective attention pre-flight fails B3_init, so the run is  |
| 2026-10-19 | L | `injective-runbook-contract-fix-2026-10-19` | Injective runbook: complete Codex's seven-item contract — 2026-10-19 |
| 2026-10-19 | L | `k16-outcome-call-2026-10-19` | K16-A vs K16-R redirect: registered two-seed outcome call — 2026-10-19 |
| 2026-10-19 | L | `rows-scratch-reuse-2026-10-19` | Row counterfactual scratch reuse — source implementation |
| 2026-10-19 | L | `staget-bvc-consumer-verifier-2026-10-19` | BVG-K Stage T Learning-Law, Per-Family `BlockCursor`/`BlockReceipt` Schedule & `decode-bench` Consumer Verifie |
| 2026-10-19 | L | `w2-k16-consumer-verifiers-2026-10-19` | W2 Read-Code Capacity Consumer Verifier v5.1 & K16 Rows-Redirect Consumer Verifier — 19 October 2026 |
| 2026-10-20 | L | `spiralcore-warm-cache-network-2026-10-20` | SpiralCore warm-cache network — side exploration |
| 2026-10-22 | L | `infra-desktop-client-tauri` | Lab Record: Native Desktop Backend (`src-tauri/`), Loopback Studio Host, and Durable Object-Store Sessions (`# |
| 2026-10-22 | L | `infra-k16-normal-close-accounting` | K16 normal close and final resource accounting — 22 October 2026 |
| 2026-10-22 | L | `m1-a8-erosion-diagnosis` | A8 reach erosion: host placement census, controls, Q1 to Q5 |
| 2026-10-22 | L | `m1-a8-registration-and-runbook-staging` | Admission-Preserving A8 Finite Qualification & Audited-Dose Staged Runbook (`#2832`) |
| 2026-10-22 | L | `m1-address-as-read` | m1-address-as-read (#2833) — Object-store address-as-read consumer and oracle pre-registration |
| 2026-10-22 | L | `m1-bvg-k-block-apply-c2` | C2 qualification and the Stage T registration state (item #2835) |
| 2026-10-22 | L | `m1-normalization-mechanism` | M1 Lawful Normalization Mechanism (`OrbitRootSnapNormV1`, `#2842`) |
| 2026-10-22 | L | `m1-position-mechanism` | M1 position mechanism: prefix-holonomy transport on the discrete 64-frame / 16-root orbit |
| 2026-10-22 | L | `m2-fresh-heldout-panel` | M2 Fresh Held-Out Reply Panel (`m2-fresh256`, `#2849`) |
| 2026-10-22 | L | `m2-reply-grading-instrument-r14` | M2 Deterministic Reply-Grading Instrument — R14 Abstention-as-Discrimination Closure (`#2852`, `#2029`) |
| 2026-10-22 | L | `m3-legacy-chatsession-persistence` | m3-legacy-chatsession-persistence (#2854, folds #1476) |
| 2026-10-22 | L | `m3-nonrelation-prose-panel` | Lab Record: `m3-nonrelation-prose-panel` (`#2856`, `antigravity-10`) |
| 2026-10-22 | L | `m3-policy-precedence-and-sieve-tests` | Policy precedence and store-miss vs log-sieve tests (antigravity-7) |
| 2026-10-22 | L | `m4-flock-coupling-prereg` | Lab Record: `m4-flock-coupling-prereg` — Flock Coupling (`FlockCoupled`) Design, Literal Re-Derivation, and Pr |
| 2026-10-22 | L | `m4-lawful-likelihood-bpb` | A lawful likelihood for bits-per-byte scoring — design note and registration (`deepseek-8` → `deepseek-59` → ` |
| 2026-10-22 | L | `m6-causal-ablation-instrument` | M6 Causal Intermediate-State Ablation Instrument (`m6-causal-ablation-instrument` #2863) |
| 2026-10-22 | L | `m6-exact-arithmetic-mechanism` | M6 Exact Arithmetic on the Geometric Path (`m6-exact-arithmetic-mechanism` #2864) |
| 2026-10-22 | L | `m6-reasoning-panel-freeze` | M6 Reasoning and Coding Panel & Oracles (`m6-reasoning-panel-freeze` #2866) |
| 2026-10-22 | L | `m7-parity-library-cli-browser` | M7 Three-Host Bit-Identity & Session-Snapshot Parity Harness (`m7-parity-library-cli-browser`, Issue `#2867`) |
| 2026-10-22 | L | `m7-studio-connect-wasm-engine` | Studio Web Worker Connection to `uor-r4-integer` (`serving-wasm`) (`m7-studio-connect-wasm-engine`, Issue `#28 |
| 2026-10-22 | L | `number-aware-tokenizer` | Number-Aware Byte-Level BPE Pre-Tokenization (`number-aware-tokenizer`, `#2872`) |
| 2026-10-22 | L | `r-hamilton-gate-suppression` | r-hamilton-gate-suppression (#2879) — Analytic proof and finite f32 check of Hamilton gate suppression |
| 2026-10-23 | L | `legal-construction-exact-solve` | Legal-construction exact solve — lab record (#2828) |
| 2026-10-23 | L | `m1-address-key-full-vector` | `m1-address-key-full-vector` — Full-Vector / Interior-Block Address Metric and Finite CPU Controls |
| 2026-10-23 | L | `m1-faster-writer` | Bucketed CUDA writer: CSR root-pair index qualification (`m1-faster-writer`) |
| 2026-10-23 | L | `m2-pin-train-mask-sheet` | Lab Record: `m2-pin-train-mask-sheet` (`#2851`, `deepseek-42`) |
| 2026-10-23 | L | `m3-memory-turn-discriminator-gate` | Lab Note: M3 Memory-Turn Discriminator and Margin Gate (`#2855`) |
| 2026-10-23 | L | `m5-laptop-full-path-measurement` | M5 Laptop Full-Path Cost and Energy Measurement (`m5-laptop-full-path-measurement`) |
| 2026-10-23 | L | `m7-studio-self-host-page-assets` | Studio page-load assets and stack-bound tokenizer (`m7-studio-self-host-page-assets`) |
| 2026-10-23 | L | `r-lawful-pointer-forced-copy-oracle` | Lawful Integer Pointer and Forced-Copy Span Oracle (`r-lawful-pointer-forced-copy-oracle`) |
| 2026-10-23 | L | `r-prime-zeta-vs-nulls` | Prime-zeta codebook vs random-injective and quota-only-injective nulls at zero updates (`r-prime-zeta-vs-nulls |
| 2026-10-23 | L | `r-read-off-vs-read-on` | `r-read-off-vs-read-on` — Route & Flock Read-Off vs Read-On Comparison (`antigravity-45`..`antigravity-86`) |
| 2026-10-25 | L | `carrier-credit-hard-selection` | Carrier credit by hard selection: eight arms on the live discrete learner (#2819) |
| 2026-10-25 | L | `d41-driver-math-pilot` | D41 Item 3 — Driver Math Optimization Reconciliation & ~1M-Token Donor Pilot Staging (`#2821`) |
| 2026-10-25 | L | `e8-orbit-memory-sigmoid-free-iteration` | E8 Orbit Memory Sigmoid-Free GPU Iteration — Design, Audit, and Pre-Registration Record (`#2822`) |
| 2026-10-25 | L | `float-training-module` | D37 Offline Float Training Module (`crates/uor-r4-float-train`) |
| 2026-10-25 | L | `hamilton-gate-offline-float-sheet` | Lab Record: `hamilton-gate-offline-float-sheet` (`#2824`) |
| 2026-10-25 | L | `hopf-retained-fibre-test` | Hopf Retained-Fibre Language Test (`hopf-retained-fibre-test`, `#2825`) |
| 2026-10-25 | L | `m1-a8-finite-cuda-qualification` | A8 Admission-Anchor Controller Finite CUDA Qualification and Restoration (`#2830`) |
| 2026-10-25 | L | `m1-a8-full-dose-rerun` | A8 Admission-Preserving Full-Dose Rerun (`#2831`) |
| 2026-10-25 | L | `m1-w2-capacity-capture` | W2 read-code capacity capture: H_mixed |
| 2026-10-25 | L | `m1-w2-code-utilization` | W2 code-utilization diagnostic: QA A1a, QB B2, QC C1 |
| 2026-10-25 | L | `native-geometric-reregister-hinge` | Native Geometric Engine Re-Registration with Rank-Margin Hinge (`native-geometric-reregister-hinge`, `#2871`) |
| 2026-10-25 | L | `r-finite-relational-head` | Finite Relational Head Two-Seed Stage T & Stage 3 Trunk Evaluation (`r-finite-relational-head`, `#2877`) |
| 2026-10-25 | L | `r-full-epoch-revisit-schedules` | Full-Epoch and Frequent-Token Revisit Schedules (`r-full-epoch-revisit-schedules`, `#2878`) |
| 2026-10-25 | L | `r-rank-objective-keeps-cells` | Occupancy-Preserving Rank Objective (`r-rank-objective-keeps-cells`, `#2883`) |
| 2026-10-25 | L | `r-ranking-with-admission-intact` | Ranking With Admission Intact (`r-ranking-with-admission-intact`, `#2884`) |
| 2026-10-25 | L | `r-secant-surrogate-descent` | Lab Record: `r-secant-surrogate-descent` (`#2886`) — Secant Surrogate Descent for Recurrence Gates and SpiralC |
| 2026-10-25 | L | `r-vsa-hamming-binding` | Lab Record: Discrete Hamming Binding (VSA) on the Current Writer (`r-vsa-hamming-binding`) |
| 2026-10-25 | L | `read-binding-on-lawful-read` | `read-binding-on-lawful-read` — Discrete Read-Binding Supervision on Lawful `Flock` and `Relation` Reads (`#28 |
| 2026-10-25 | L | `recurrence-gates-six-recurrence-fit` | Six-Recurrence Fit for Geometric Recurrence Gates: Dyadic Tables, Transport Attribution, Tokens/s, and D11 Int |
| 2026-10-26 | L | `m1-bvg-k-stage-t-training` | M1 BVG-K Stage T Batched-Coordinate Training (`m1-bvg-k-stage-t-training`, `#2836`) |
| 2026-10-26 | L | `m1-close-saved-model` | M1 Close Saved Model (`m1-close-saved-model`, `#2837` / `#2841` / `#2029`) |
| 2026-10-26 | L | `m1-fresh-panel-transfer` | M1 Fresh Panel Transfer — Scoring-Path Gate, Pre-Registration, Seal Verification, and Two-Seed Fresh V2 Evalua |
| 2026-10-26 | L | `m1-trunk-assembly-and-training` | Stage 3 Trunk Assembly and Training (`m1-trunk-assembly-and-training`, `#2844`) |
| 2026-10-26 | L | `m1-w4-float-credit-sheet` | M1 Stage 2 (W4): Conditional Offline Float-Credit Writer Sheet & D68 Hold Record (`m1-w4-float-credit-sheet`,  |
| 2026-10-26 | L | `m1-wider-code-carrier` | `m1-wider-code-carrier` — Wider Code Carrier ($B = 6, 8$ Blocks): Finite CUDA Qualification and Zero-Training  |
| 2026-10-26 | L | `m1-within-cell-writer` | Within-Cell Token Selection: Stage T Error Decomposition, Finite CUDA Qualification, and Zero-Update `B0` (`m1 |
| 2026-10-26 | L | `r-vocab-4096-vs-16384` | `r-vocab-4096-vs-16384` — Matched 4,096 vs 16,384 Tokenizer Piece Comparison (`#2887`) |
| 2026-10-26 | L | `spiralcore-fbs-offline-float-sheet` | Lab record: `spiralcore-fbs-offline-float-sheet` (`#2891`) |
| 2026-10-29 | L | `one-model-end-to-end` | one-model-end-to-end: the census, the held-out-phrasing panel and the overturn check (claude-202, claude-204,  |
| 2026-10-30 | L | `m1-heldout-phrasing-transfer` | M1 bar (f): the held-out-phrasing panel |
| 2026-10-31 | L | `integer-nearest-readout` | Lab record: integer-nearest-readout |
| 2026-10-31 | L | `integer-retention-rates` | Lab record: integer-retention-rates |
| 2026-10-31 | L | `point-key-integer` | Lab record: point-key-integer |
| 2026-11-01 | L | `uor-cuda-inverted-file` | Standalone UOR inverted-file CUDA package — host verification |
| 2026-11-01 | L | `uor-telemetry` | Opt-in standalone CUDA telemetry |
| 2026-11-02 | L | `m3-qualify-memory` | Automatic serving-side memory smoke |
| 2026-11-04 | L | `cpu-training-pilot-admission-headroom-2026-11-04` |  |
| 2026-11-04 | L | `cpu-training-pilot-bos-gain-2026-11-04` |  |
| 2026-11-04 | L | `cpu-training-pilot-content-code-2026-11-04` |  |
| 2026-11-04 | L | `cpu-training-pilot-content-gate-2026-11-04` | Attempt 1: superseded instrument evidence |
| 2026-11-04 | L | `cpu-training-pilot-content-readout-2026-11-04` |  |
| 2026-11-04 | L | `cpu-training-pilot-content-serving-2026-11-04` | REPORT: content-readout serving sidecar, deepseek-140 |
| 2026-11-04 | L | `cpu-training-pilot-content-stop-2026-11-04` |  |
| 2026-11-04 | L | `cpu-training-pilot-continuation-horizon-2026-11-04` | Attempt 1: stopped at the registered preflight |
| 2026-11-04 | L | `cpu-training-pilot-generated-prefix-2026-11-04` |  |
| 2026-11-04 | L | `cpu-training-pilot-phase-termination-2026-11-04` | Attempt 1: stopped at the registered preflight |
| 2026-11-04 | L | `cpu-training-pilot-point-prototypes-2026-11-04` |  |
| 2026-11-04 | L | `cpu-training-pilot-query-admission-2026-11-04` |  |
| 2026-11-04 | L | `cpu-training-pilot-stop-density-2026-11-04` | Attempt 1: stopped at registered preflight |
| 2026-11-04 | L | `cpu-training-pilot-stop-signature-2026-11-04` |  |
| 2026-11-04 | L | `cpu-training-pilot-trajectory-density-2026-11-04` | Attempt 1: stopped at the registered preflight |
| 2026-11-04 | L | `cpu-training-pilot-trajectory-readout-2026-11-04` | Attempt 2: corrected-source reproduction |
| 2026-11-05 | L | `cpu-training-pilot-copy-generated-stop-2026-11-05` | Generated-trajectory copy stop gate |
| 2026-11-05 | L | `cpu-training-pilot-copy-key-depth-2026-11-05` | CPU hierarchical copy-key depth screen |
| 2026-11-05 | L | `cpu-training-pilot-copy-key-reply-2026-11-05` | CPU longest-first copy selection in complete replies |
| 2026-11-05 | L | `cpu-training-pilot-copy-termination-oracle-2026-11-05` | Copy termination-oracle ceiling |
| 2026-11-05 | L | `scale-probe` | scale-probe instrument |
| 2026-11-06 | L | `cpu-training-pilot-readout-refit-2026-11-06` |  |
| 2026-11-08 | L | `cpu-training-pilot-ask-head-oracle-2026-11-08` |  |
| 2026-11-08 | L | `cpu-training-pilot-first-reply-hamming-trace-2026-11-08` |  |
| 2026-11-08 | L | `cpu-training-pilot-first-reply-hamming-weight-2026-11-08` |  |
| 2026-11-08 | L | `cpu-training-pilot-forced-copy-2026-11-08` |  |
| 2026-11-09 | L | `cpu-training-pilot-ask-offset-audit-2026-11-09` |  |
| 2026-11-09 | L | `cpu-training-pilot-ask-offset-solver-2026-11-09` |  |
| 2026-11-09 | L | `cpu-training-pilot-carry-hold-audit-2026-11-09` |  |
| 2026-11-09 | L | `cpu-training-pilot-carry-hold-grouped-2026-11-09` |  |
| 2026-11-09 | L | `cpu-training-pilot-real-ask-regression-2026-11-09` |  |
| 2026-12-02 | L | `question-causal-state` | Requested role at the opening read |
| 2026-12-05 | L | `d5b-coaccess-assignment` | D5-b address assignment: measured co-access and distance on the public M1 writer — 2026-12-04 |
| 2026-11-16 (git) | L | `d87-split-audit` | instrument only (D87 split audit; report in docs/loop) |
| 2026-11-17 (git) | L | `kn-reference` | instrument only: native count model (KN-style) replay/score — the count-model reference |
| 2026-10-25 (git) | L | `m1-d11-artifact-scorer` | instrument only: D11 artifact scorer (span/value/completion rollouts) |
| 2026-11-16 (git) | L | `m2-donor-corpus` | instrument only: donor corpus prompts |
| 2026-11-16 (git) | L | `m2-student-corpus-ingest` | instrument only |

Undated rows above were dated by `git log` first commit (marked "(git)"); `cpu-training-pilot-*` rows with empty titles hold only evidence/ledgers (titles live in `docs/loop/tasks/cpu-training-pilot/`).

## 11. Open questions for Casey
1. **Metric of record.** The slice uses BPB (Oct), panel + tok/s (from 11 Oct), rank-code bits log2(rank+1) (22 Nov) and log2(rank+2) (27 Nov). Which one should the thesis treat as canonical, and was the D87 count-model bar (≤1.1345 bits/byte) ever run against any geometric model? (Not in this slice.)
2. **The 12–13 Oct rule set** (D23 no softmax, D25 no matmul, D32 discrete/float ban) removed the float stack that had 0.877 BPB, quaternion/icosian weights at dense quality and a 0.780-recall starling read. Was that a deliberate trade (charter purity over quality), and should the thesis present the icosian-pair + 2-bit mantissa result (≈20 bits per quaternion weight at dense quality) as the main evidence for "S³ structure enables nanoquantization"?
3. **QAT vs post-hoc**: two independent arms found STE-trained snapping worse than post-hoc snapping (icosian weights; activations). Does the later R4 / Hopf-MoE QAT rely on a different scheme (6-bit per-32-block, ternary STE) that you consider to have overcome this, and is there a measured comparison?
4. **"Our archive is wrong — zeta ring does work" (16 Nov).** The fair ring-adjacency test (random-bijection control) was specified and not built in this slice. Was it run elsewhere (R4 / lexlean-r4)?
5. **Hopf retained-fibre language test (#2825)** was pre-registered FIT and held. Was it ever run, and is the Hopf-MoE router's fixed golden-ratio S³ hash the intended realisation of "Hopf routing", or a placeholder?
6. **Rising bits after ~4k steps** in both cores on the 941 M reasoning corpus: was the cause found (objective, schedule, or the reasoning corpus itself)?
7. **D28 vs C4**: the matched transformer comparator was built despite D28. Do you want the thesis to treat the 0.292-bit gap at 3.2 M parameters as the reference standing for the native geometric line?
8. **`question-causal-state` (2 Dec)**: should these scripted serving policies be presented as a mechanism or as evidence that the discrete model could not converse unaided?
