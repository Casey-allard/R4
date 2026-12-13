# Lens: training pipeline, data, distillation and scale (13 Dec 2026)

Reviewer lens 2 of 6. Evidence labels: VERIFIED = seen in code, log or file (path:line or log line); INFERRED = my reasoning. Code paths are relative to `/home/claude/casey-allard/r4/uor-r4-native/crates/` (R4 @ 7e5b8b7). "Events" = `/mnt/project-files/r4-plan/sources/wick-latest-events.txt`.

## 1. Summary

1. **Gate 2E did not show "4x params gives no gain". It showed "about 2x params learns about 5x faster, then destabilises".** The 6m model reached 2.164 BPB at step 4,000, which is 49.2M tokens. The 1.5m model needed 262M tokens to reach 2.160. The 6m run then got worse: val rose at step 5,000, before the experts collapsed (VERIFIED, events). This is an optimisation failure that can be fixed, not a capacity ceiling.
2. **"6m" is not the parameter count.** By the tier configs it is about 296M total and about 15.3M active params; 1.5m (as run in 2D) is about 133M total and 7.1M active (INFERRED from `uor-r4-core/src/lib.rs:84-97` and `model.rs:74-90`; the 79.9 MB file agrees with 296M at 2 bits). Each of the 120 experts per block saw only about 4.1M tokens.
3. **Rung 3 failed for data and objective reasons that do not depend on the architecture:**
   - Sequences are cut at random offsets across conversation boundaries, so the recurrent state is almost never fresh at `User:` in training, though it always is at eval.
   - Answers average about 1,300 tokens against a 512-token window, so most answer tokens are trained without their question in view.
   - The batch is tiny (12,288 tokens, about 205 tokens per expert per step).
   - The vocabulary is 4,096 tokens at 1.86 bytes per token.
   - Loss masking is correct: loss is on answers only.
4. The earlier reading "205 `Assistant:` turns in 747M tokens" was wrong. It is 205 per 262k tokens, about 584k turns in the corpus, and the run saw about 192k answer starts (VERIFIED arithmetic).
5. **The trainer runs at about 1.8% of the 4090's bf16 peak.** The memory backward launches one thread block per sequence, 24 blocks on a 128-SM GPU (VERIFIED, `cuda/uor_r4_gate1.cu`). Trainer throughput, not GPU count, is the binding cost for every later milestone.
6. **The main route is distillation into the native student, with float shadow weights and integer serving (D97).** In this programme only a teacher-distilled QAT model ever answered: Gemma-4 E4B QAT+KL, 6/8 probes. Teacher data is already in hand: 747M tokens of DeepSeek answers.
7. **The target is concrete.** DeepSeek-V4.1-Flash is 552B total, 8B active at prefill and 16B at decode, trained on 45T tokens. Base model: MMLU-Pro 74.1, GSM8K 93.0, MATH 61.1. A 1 GB package at about 2 bits/weight holds at most about 4B weights, which bounds stored knowledge near 1 GB. So knowledge has to come from an addressed store and reasoning from test-time compute, which 10k tok/s makes cheap.
8. The plan is seven milestones (M0-M6), each with numbers, datasets, hardware and cost. None of them blocks; each one picks the next branch.

## 2. What the evidence says

### 2.1 Gate 2E from the data and objective side

| Question | Finding | Label |
|---|---|---|
| Is loss computed on prompts? | No. The packer writes mask 0 on `User: …\nAssistant:` and mask 1 on ` answer\n\n` (`uor-r4-cpu-serve/src/main.rs:832-851`). The trainer uses `mask[off+t+1]` as the target mask and normalises by active tokens (`uor-r4-cuda-train/src/gate1.rs:239-240`, `:1486`, `inv_tok_arg`). The old uor-r4 Hopf-MoE Rust trainer kept "loss on every token incl. prompts" (stage2 session_014aP9YAosKnH6GsSoHw1MDj, Decisions); R4 native fixed this. | VERIFIED |
| What is the corpus? | It is 100% chat, from DeepSeek API answers at low reasoning effort with reasoning stripped: 528,391 conversations, 563,781 turns, of which 35,390 are multi-turn (stage1/r4.md MECH-r4-18). It has 747.1M train tokens and 2M val tokens (events). Conversations are shuffled before encoding (`main.rs:797-806`), so val is i.i.d. with train. | VERIFIED |
| What share of tokens are answers? | About 1,325 tokens per turn (747M / 563,781). Prompts are short, so answers are about 85-95% of tokens. The packer prints `mask1=` but that value is not in the events. | INFERRED |
| How many answer starts did training see? | 205 `Assistant:` per 262,144 tokens (events line 78) × 245.8M tokens seen ≈ 192k. | VERIFIED arithmetic |
| Are sequences aligned to conversations? | No. `fill_batch_from_slice` takes 24 windows at `cursor + b·(seq+1) + b·104729` (`gate1.rs:218-244`), so windows start mid-conversation and run across conversation boundaries. | VERIFIED |
| Is the recurrent state reset at a new conversation? | No reset is visible in the batch path. The state is carried across the boundary inside a 512 window. At Rung 3 eval the state is fresh (`UorlV2State::new`, `gate1.rs:2700-2705`). So eval asks the model to start from a state it has almost never seen at `User:`. | INFERRED (no reset found; worth a 1-line check) |
| Does each answer token have its question in view? | With answers about 1,300 tokens long and a 512-token window, I estimate only about 15-25% of answer tokens have their prompt inside the window. The memory half-life is ≤ 88 tokens (diagnosis §4.5), so even in-window prompts fade. Most of the gradient trains an unconditional "DeepSeek answer style" LM, which matches the output: the same ` Question:` opener regardless of prompt, then a mix of scripts. | INFERRED |
| Does the eval template match training? | Yes. Probes are `User: …\nAssistant:` (`gate1.rs:2692-2696`). Prompt tokens are fed with `SpeakerPhase::User` and generated tokens with `Assistant`, which is consistent with `out_spk = mask[off+t]`. Both encodings use the same greedy longest-match encoder (`model.rs:2357-2361` calls `BpeFastEncoder`). Note: this is not HF BPE (no merges, no pre-tokenisation regex), so any HF-tokenizer path in the Studio would mismatch. | VERIFIED |
| Does the corpus contain the capability? | Unknown. No one has grepped `clean_direct` for short factual Q&A ("capital of"). Free-run samples drift into Arabic, Russian, Vietnamese and LaTeX `\boxed{}` (events), which suggests a math-heavy, multilingual mix with few one-line factual answers. | INFERRED (G7 / constraint 7 never applied) |
| What does the tokenizer cost? | The vocab is forced to 4,096 or fewer by the kernel (`gate1.rs:1071-1072`). The code measures 1.857 bytes/token on val (NLL 2.786 nats = 4.019 bits/token, divided by 2.164 BPB). So a 512-token window is about 950 bytes. Effects: (a) context halves compared with a 32k vocab (about 3.5-4 bytes/token); (b) bytes per second at serving halve at the same tok/s; (c) logit distillation from any open teacher (49k-262k vocab) needs a cross-tokenizer loss. The tier table still lists 32,768 for 256k and 1.5m (`lib.rs:65,79`). | VERIFIED (numbers) / INFERRED (effects) |
| What does the earlier PARITY-SPEC history show? | B1: the Python trainer read only `messages`, so it trained on prompts with 0 assistant turns. B2-B4 were train/serve seams, including a ~40 dB activation SNR gap. The Qwen3.6-35B post-hoc ternary conversion failed G0 at 0.517 against a 0.05 bar: ternary rounding of trained weights breaks them, so ternary must be trained in (QAT/KD), not rounded (session file; diagnosis §3.5). | VERIFIED |

**Verdict on Rung 3 (INFERRED).** The failure has four stacked causes, roughly in order of size:
1. A boundary and state mismatch between training and eval.
2. Prompt-answer distance much larger than the effective context, so the model learns style rather than how to answer.
3. A model near n-gram quality. 2.16 BPB is about where a strong KN model sits, and no KN number exists on this corpus yet (G6).
4. A corpus not chosen for short answers.

Any one of these can produce the ` Question:` + gibberish output. None of them says the Hopf/SH design cannot learn.

### 2.2 Stability (VERIFIED from events unless marked)

- **Val curve:** 2.629 BPB at step 1k, 2.358 at 2k, 2.230 at 3k, **2.164 at 4k**, then 2.384 at 5k, 2.487 at 6k, 2.298 at 10k and 2.255 at 20k.
- **The drop came before the expert collapse.** At step 5,000 val was already +0.28 nats while H4_alive was 118.8. Experts then collapsed to 94/120 at 5,700. So the router collapse is a symptom of an earlier divergence, not its cause (INFERRED).
- **LR was still near peak.** At step 4,000 the LR was 1.83e-3 of a 2e-3 peak: cosine schedule, warmup only `steps/20` clamped to 150 steps, i.e. 0.75% (`gate1.rs:1476,1771-1779`). The block LR is 0.35× with a 200-step ramp (`:1781-1786`).
- **Router balancing** runs every 20 steps from one step's hit counts: ±4 against a target of 205 hits with a ±15% band, bias clamped to ±512 (`gate1.rs:2357-2372`). It moves at most 0.2 units/step and reacts to noise from a single step.
- **Router gradient** flows only through the top-1 vs top-2 gate difference (`cuda/uor_r4_gate1.cu:1308-1336`). There is no z-loss and no sequence-wise aux loss (grep for clip/z_loss/aux found nothing in gate1.rs).
- **Clipping:** the gradient is clamped per element at ±4 in the carrier backward (`uor_r4_gate1.cu`, around line 1302). I found no global-norm clip.
- **Caps:** `w_conv` and `w_sh_out` reached the raised cap of 2.000 (w_conv 1.942 by step 5k). Raising the cap fourfold only delayed pinning. Pinned weights mean the parameterisation is wrong (INFERRED).
- **Train-NLL logs are single-step values** from 24 sequences, swinging from 2.49 to 3.85 within 300 steps. That is too noisy to see a spike against noise.

### 2.3 Throughput

- **Measured:** 16.5k tok/s while training 15.3M active params, about 6·15.3M·16.5k = 1.5 TFLOP/s. That is about 1.8% of the 4090's ~82.6 TFLOPS (bf16 with fp32 accumulation, dense) (INFERRED from VERIFIED numbers).
- **Cause:** `hopf_sh_seq_bwd_kernel` launches `grid=(B)` with `block=(d_model)` (`uor_r4_gate1.cu:1338-1341`), so B=24 means 24 SMs busy at most. The router-gradient kernel loops serially over all N tokens per expert.
- **Effect:** batch size caps both stability and speed. Fix both together.

### 2.4 Status of the training elements (for reconciling with AI Studio's gap list)

| Element | Status | Where |
|---|---|---|
| Integer train = serve, bit-exact GPU/CPU/disk | BUILT+MEASURED | events `[FULL-MODEL PARITY]` |
| Answer-only loss mask | BUILT+MEASURED | main.rs:832-851, gate1.rs:239 |
| Conversation-aligned packing + state reset | ABSENT | gate1.rs:218-244 |
| Native ternary QAT (STE shadow weights, AdamW) | BUILT+MEASURED | gate1.rs:1771-1800 |
| Learned content router + aux-loss-free bias | BUILT+MEASURED, unstable | gate1.rs:2357; uor_r4_gate1.cu:1308 |
| Router z-loss / seq-wise balance loss / global grad clip / spike rollback | ABSENT | grep |
| Trained S³ rotor (`w_rotor`) | DESCRIBED-ONLY (no gradient) | brief; stage1 r4.md §6.5 |
| Teacher logit distillation | DESCRIBED-ONLY in native. README `--teacher-logits` (README.md) is not in the `run_gate2e.sh` path. It was BUILT+MEASURED in the Gemma QAT detour (6/8 probes) | README; stage1 MECH-r4-19 |
| Sequence-level distillation data (DeepSeek answers) | BUILT+MEASURED (747M tok) | MECH-r4-18 |
| KN / matched-transformer baselines | ABSENT (bigram only) | diagnosis §3.9, G6 |
| Pretraining corpus (web/edu text) | ABSENT for native 2E (chat only) | run_gate2e.sh |
| SFT → preference/RL stages | ABSENT | — |
| Self-knowledge data | ABSENT | — |
| Vocab > 4,096 | ABSENT (kernel limit) | gate1.rs:1071 |
| Cayley-Dickson / SpiralCore / Kuramoto attention in the trainer | ABSENT in R4 native (architecture lens) | model.rs |

## 3. Hard constraints and bounds (arithmetic shown)

**C1. Knowledge per byte.** Allen-Zhu & Li report about 2 bits of knowledge per parameter, holding at int8 (https://arxiv.org/abs/2404.05405). From my reading of the full paper, not re-fetched here: it reaches 2 bits only with about 1,000 exposures per fact, about 1 bit at 100 exposures, and about 0.7 bits at int4. A ternary or 2-bit weight cannot store more than its own bits, so a 1 GB file holds at most 8 Gbit, about 1 GB of facts, and realistically 0.3-0.7 GB.
- DeepSeek-V4.1-Flash is 552B params (https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash). Even at 0.5 bit/param that is about 34 GB of knowledge capacity, roughly 50-100× more than 1 GB.
- **Route:** put skills and reasoning in the weights, and knowledge in a prime-addressed object store (the UOR Clifford store, which already passes exact recall at 64-4,096 tokens) that is fetched lazily. Train the model to form the address (constraint 1: margin or softmax-family signal) and to use retrieved text.
- **Earliest test:** M4 below, retrieval-augmented TriviaQA with and without the store.

**C2. What a 4B model reaches.** Qwen3-4B-Base, trained on 36T tokens with strong-to-weak logit distillation, scores MMLU 73.0, MMLU-Pro 50.6, GSM8K 87.8, MATH 54.1 (https://arxiv.org/html/2505.09388v1). V4.1-Flash base scores MMLU-Pro 74.1, GSM8K 93.0, MATH 61.1. The gap is small on reasoning (−5 to −7 points) and large on knowledge (−23.5 MMLU-Pro). That is consistent with C1: about 4B weights in 1 GB can approach Flash on math and reasoning given distillation plus test-time compute, but not on closed-book knowledge.

**C3. Bandwidth at 10k tok/s on one thread.** Active bytes per token × 10,000 must fit in one core's sustainable bandwidth: about 20-40 GB/s from DRAM, with more from L2/L3 if the working set fits.

| Active params | Bytes per token at 1.58 bits | Bandwidth at 10k tok/s |
|---|---|---|
| 17M | 3.4 MB | 34 GB/s |
| 100M | 19.8 MB | 198 GB/s |
| 1B | 198 MB | 2 TB/s |

So 10k tok/s single-thread allows about 15-40M active params per token, which is today's 6m. A Flash-class model at 10k tok/s therefore needs very sparse activation (hundreds of experts, about 1% active), caching and reuse, and speculative decoding with a 15-30M drafter verifying k tokens per heavy pass. Training consequence: the training lens must produce a **pair**, a fast native drafter and a sparse heavy verifier, trained together with distillation. The kernel lens owns the serving numbers.

**C4. Compute.** C = 6·N_active·D. I assume H100 SXM bf16 989 TFLOPS dense at 40% MFU (about 400 TF effective) and the 4090 at about 82.6 TF at 35% (about 29 TF). H100 rental at about $2-3/h is an assumption; I use $2.5/h.

| Milestone model | N_act | D (tokens) | FLOPs | 4090 at 35% | 4090 at today's R4 speed | H100 at 40% |
|---|---|---|---|---|---|---|
| Rung 3 chat | 30M | 3B | 5.4e17 | 5 h | 99 h | <1 h |
| SmolLM2-135M class | 135M | 100B | 8.1e19 | 778 h | 14,854 h | 57 h ($140) |
| Instruction-follow | 500M | 500B | 1.5e21 | 14,400 h | 275k h | 1,053 h ($2.6k) |
| 1 GB package (4B total, ~0.6B act) | 600M | 2T | 7.2e21 | 69k h | 1.3M h | 5,056 h ($13k) |
| Dense 4B, Qwen3-like (reference) | 4B | 4T | 9.6e22 | — | — | 67k h ($169k) |

Teacher-logit caching costs 2·N_teacher·D: an 8B teacher over 100B tokens is about 1,100 H100-h, and a 32B teacher about 4,500 H100-h. Top-16 logits take about 64 GB per 1B tokens (u16 id + fp16 value). Conclusions: the 4090 is enough through Rung 3 and SmolLM-class only if trainer MFU rises about 20×. Instruction-following and later need rented H100s or a cluster, in the low thousands to tens of thousands of dollars, not hundreds of thousands, **because** the target is about 0.5B active, not 13B.

**C5. Chinchilla and over-training.** Chinchilla-optimal is about 20 tokens per param (https://arxiv.org/abs/2203.15556). Small deployed models train far past it: SmolLM2-135M on about 2T tokens (≈15,000 tokens per param, https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), and BitNet b1.58 2B on 4T (https://huggingface.co/microsoft/bitnet-b1.58-2B-4T). For an inference-bound product, over-train. Gate 2E's 6m was at 16 tokens per active param and 0.83 tokens per total param. MoE experts need about 20+ tokens per **expert** param per epoch, so 120 experts × 197k params × 20 ≈ 470M tokens routed to each block's experts, which is about 28B corpus tokens at top-2. At small scale, cut the expert count (16-32) or accept that most experts are starved.

## 4. Recommended work: phases with milestones

Milestones measure and branch; they never stop the march. Costs are wall-clock on wick's RTX 4090 unless stated. The "if missed" line says which branch to take.

### Phase A: instruments and data fitness (M0), about 3 engineer-days, under 2 GPU-hours

1. **KN5 baseline** (modified Kneser-Ney, KenLM or a Rust port) on clean_direct train 246M and 747M tokens, scored on the same 2M val in BPB with the same 1.857 bytes/token. Measure on CPU.
2. **Parameter-matched small transformer** (dense, about 15M params, and a 15M-active MoE variant) in PyTorch on the same 246M tokens with the same tokenizer, mask and 512 context. This is a measuring stick, not a teacher (constraint 6). At about 300-500k tok/s on the 4090 it takes under 30 min.
3. **Capability grep and sample audit** of clean_direct: count short factual Q&A, answer-length histogram, language and script mix, the share of answers starting with "Question:", and the presence of "capital of France".
4. **Conversation-aligned packing:** each training row starts at `User:`, with explicit state reset (or a BOS token that zeroes hmem) at each conversation start. Add a matched eval flag. Also log the train loss as an EMA, the H4_alive EMA, the fraction of weights at the cap, and the global gradient norm.
5. **Sealed Rung 3 panel:** 200 held-out prompts (100 one-line factual, 50 everyday instructions, 50 short explanations), scored by exact match plus an LLM judge, with the read count recorded (constraint 5).

**M0 measure:** KN5 BPB and transformer BPB recorded at 246M tokens; transformer Rung 3 score on the panel recorded.

**Branch:**
- If the transformer also fails Rung 3 (under 10% on the panel) at about 2.1 BPB, the problem is data and scale. Go to Phase C data first.
- If the transformer passes at 1.5 BPB or better, R4's deficit is the read/memory. Hand to the architecture lens with this number, and run the memory ablation (G8) before scaling.

### Phase B: make training stable and fast (M1), about 5-8 engineer-days, about 20 GPU-hours

Changes, ordered from most to least impact (INFERRED):

1. **Batch 24 → 128-256 sequences**, gradient accumulation if memory needs it. Target about 0.25-0.5M tokens per step for MoE. This also fills the 128 SMs in the seq-scan kernels.
2. **LR schedule:** peak 1e-3 (sweep {6e-4, 1e-3, 1.5e-3} on 2k-step pilots). Warmup 2% (about 400 steps). Use WSD (warmup-stable-decay) so any stable checkpoint can be decayed and kept. Optionally use BitNet's two-stage LR and weight-decay drop (https://arxiv.org/abs/2504.12285).
3. **Global-norm gradient clip** at 1.0 on the shadow weights.
4. **Router:**
   - Update the bias every step from EMA hit counts with speed γ ≈ 1e-3 relative to the logit scale, as in DeepSeek-V3 aux-loss-free (https://arxiv.org/abs/2412.19437).
   - Add DeepSeek-V3's tiny sequence-wise balance loss (α ≈ 1e-4) and a router z-loss of 1e-3 (ST-MoE, https://arxiv.org/abs/2202.08906).
   - Keep the shared expert.
   - At the 6m tier, consider 32 experts until the token budget is over 20B (C5).
5. **Readout z-loss** of 1e-4 (PaLM practice) to stop logit drift with the ternary readout.
6. **Caps → reparameterisation:** make `w_conv` and `w_sh_out` an unconstrained shadow scalar mapped through a bounded function (e.g. 2·tanh), or a learned log-gain, so there is no zero-gradient pinning. Log the share of weights at the bound.
7. **Spike guard:** if the EMA loss rises more than 0.15 nats over 200 steps, roll back to the last checkpoint and skip about 500 batches (PaLM-style). Keep an EMA of shadow weights for export.
8. **Throughput:** batch the scan over (B × heads) blocks, use a chunked-parallel delta rule (GatedDeltaNet-style chunked form, https://arxiv.org/abs/2412.06464), and do a segmented reduction in the router gradient. Measure: at least 150k tok/s on 6m (9×) as a first step and 300k (18×) as the target. Owned jointly with the kernel lens.

**M1 measure** (6m, 4090, clean_direct with aligned packing, 1B tokens, about 1-17 h depending on throughput):
- Val BPB non-increasing after step 2k (no rise above 0.03 nats).
- H4_alive at least 115/120 throughout.
- Fewer than 1% of gains at their bound.
- Final val BPB at least 0.15 below Gate 2D.1's 2.160, and below KN5 at equal tokens.

**If missed:** if instability persists with batch 256 and lr 6e-4, the cause is in the integer forward (STE bit-flip thrash, memory). Run a frozen-router arm and a no-memory arm to isolate it (2 × 2 h).

### Phase C: curriculum and distillation (M2 = Rung 3), about 10 engineer-days, 20-60 GPU-hours on the 4090 after Phase B speed-up

**Tokenizer decision first.** Lift the vocab limit to 32k-50k by using the two-stage E8-cell CSR readout that exists in v2/v3 history (stage1 r4.md MECH-r4 readout). Adopt a teacher-compatible tokenizer:
- SmolLM2's 49,152-token BPE allows exact logit KD from SmolLM2-1.7B-Instruct.
- Otherwise use a 32k BPE trained on the new mix plus a cross-tokenizer KD loss (ULD, https://arxiv.org/abs/2402.12030).

This doubles bytes per token (about 1.86 to about 3.5-4), doubling effective context and bytes/s served at the same tok/s.

**Curriculum (tokens for a 15-30M-active student):**
1. **Language base, 2-3B tokens:** TinyStories (https://huggingface.co/datasets/roneneldan/TinyStories; models under 10M params write fluent stories, https://arxiv.org/abs/2305.07759) plus FineWeb-Edu at high scores (https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) plus Cosmopedia-style synthetic textbooks.
2. **Chat SFT, 0.3-0.5B tokens, aligned packing, loss on answers only:** smol-smoltalk (https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), UltraChat-200k (https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), OpenHermes-2.5 (https://huggingface.co/datasets/teknium/OpenHermes-2.5), Magpie-style self-generated instructions (https://arxiv.org/abs/2406.08464), and clean_direct filtered to answers of 256 tokens or fewer.
3. **Self-knowledge, about 1-3% of SFT tokens:** teacher-generated Q&A about R4/UOR (what it is, its tiers, the prime-router role, the Studio, its limits). Generate at least 10 paraphrases per fact (knowledge augmentation, Physics of LMs 3.1, https://arxiv.org/abs/2309.14316) and aim for at least 100-1,000 exposures per fact. Full docs go into the object store for retrieval rather than into the weights.
4. **Distillation objective:** CE on the target plus α·KL(teacher top-k ‖ student) with α ramped from 0.5 to 0.9 and temperature 1-2.
   - Teacher logits come from SmolLM2-1.7B-Instruct or Qwen3-1.7B/4B, cached at top-16: about 64 GB per 1B tokens; the 8B-teacher cost over 3B tokens is about 35 H100-h, or about 2-4 days on the 4090 with a 1.7B teacher.
   - Sequence-level KD (teacher-written answers) is already in hand from DeepSeek. Llama 3.2 1B/3B and Qwen3 small models were built this way; Qwen3 reports strong-to-weak distillation at about 1/10 of the GPU hours (https://arxiv.org/html/2505.09388v1).

**M2 measure** (sealed Rung 3 panel, CPU serve, bit-exact file):
- At least 60% factual exact match and at least 50% judge-acceptable on instructions, greedy decoding.
- Plus BPB on FineWeb-Edu val within 10% of the matched transformer at equal tokens.
- Cost: about 3B tokens, about 5 h at 35% MFU or 50-100 h at today's speed.

**If missed:**
- If the matched transformer passes and R4 does not, hand to the architecture lens: memory rank and half-life, read with a softmax-family training signal (constraint 1).
- If KD does not beat CE by at least 0.05 BPB at equal tokens, drop logit caching and use sequence KD only.

### Phase D: SmolLM-class (M3), H100 pod or several 4090s; about 60-100 H100-h

- **Model:** about 135-150M active, 0.5-1B total, 32-64 experts.
- **Data:** 100B tokens of FineWeb-Edu + DCLM + Stack-edu + synthetic, then SFT on SmolTalk, then DPO on UltraFeedback (https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized). Integer DPO is possible because the reference model is frozen and the loss runs on shadow weights.
- **M3 measure** against SmolLM2-135M (https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct): HellaSwag ≥ 40, ARC-avg ≥ 37, MMLU-cloze ≥ 29, IFEval ≥ 25, MT-Bench ≥ 18 (SmolLM2's scale), evaluated with lm-eval-harness on the integer CPU server. Plus single-thread CPU tok/s logged.
- **If missed by more than 3 points at equal tokens:** the architecture is the gap. Freeze scale-up; run G1-G5 geometry controls (trained rotor, shuffled S³) to decide which geometric parts to keep.

### Phase E: instruction following and the drafter/verifier pair (M4), about 1,000-1,500 H100-h ($2.5-4k)

- **Model:** a 0.5B-active, about 4B-total sparse verifier (about 1 GB at 2 bits), plus a distilled 15-30M drafter from Phase C sharing its tokenizer.
- **Data:** 500B tokens, with logit KD from Qwen3-8B on about 100B of them (about 1,100 H100-h to cache, or fewer tokens). Reasoning traces from OpenThoughts/OpenR1-class data in a separate "think" channel; this time keep the reasoning field, tagged, for the thinking mode.
- **Retrieval:** prime-addressed store lookup during SFT.
- **M4 measure**, compared with BitNet b1.58 2B4T and LLaMA-3.2-1B (https://huggingface.co/microsoft/bitnet-b1.58-2B-4T):
  - MMLU ≥ 45, GSM8K ≥ 40, ARC-C ≥ 40, HellaSwag ≥ 60, IFEval ≥ 50, MT-Bench ≥ 5.5.
  - Retrieval-augmented TriviaQA at least 20 points above closed-book.
  - Drafter acceptance ≥ 0.6 at k=4.

### Phase F: 1 GB package (M5) and Flash target (M6)

- **M5** (about 5,000 H100-h, about $13k): ≤ 1.0 GB total on Hugging Face including the tokenizer and the self-knowledge store index. Target near Qwen3-4B-Base: MMLU ≥ 65, MMLU-Pro ≥ 45, GSM8K ≥ 80, MATH ≥ 45.
- **M6** (scale TBD from M5's slope): V4.1-Flash base parity, MMLU-Pro 74.1, GSM8K 93.0, MATH 61.1, HumanEval 79.4, BBH 86.1. Instruct targets: GPQA-Diamond 90.9, HLE 36.8. Reach them with (a) an object store for knowledge (closed-book MMLU-Pro is bounded by C1) and (b) test-time compute: thinking traces at 10k tok/s make 10-50× more reasoning tokens per second affordable than for a 16B-active model. Measure the accuracy-vs-thinking-tokens curve on GSM8K, MATH and GPQA.
- Also track V4-Flash (284B / 13B active, MMLU-Pro 83.0 non-think, LiveCodeBench 55.2, SWE-Verified 73.7; https://docs.api.nvidia.com/nim/reference/deepseek-ai-deepseek-v4-flash). Sources disagree on its pretraining tokens: ">10T" per NVIDIA vs 32T per https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/.

## 5. Decision points

| Result | Changes the path to |
|---|---|
| M0: transformer fails Rung 3 too | Data and scale first; no architecture changes until M2 data passes on the transformer |
| M0: transformer ≤ 1.5 BPB and answers | Architecture lens fixes memory/read before any scale run |
| M1: stable curve keeps falling with tokens | Spend on tokens (747M full epoch, then 3B) before params |
| M1: unstable even at batch 256, lr 6e-4 | Isolate the integer forward: frozen-router, no-memory and frozen-rotor arms |
| M2: KD ≥ 0.05 BPB over CE | Logit KD becomes default; budget teacher caching in every later phase |
| M2/M3: R4 within 3% of matched transformer at equal tokens | Scale R4 natively; geometry stays |
| Trainer cannot exceed about 10% MFU after 2 weeks | Build a float fake-quant shadow trainer (D97 permits float training) that simulates the integer forward, with a bit-exact integer re-verification at export; or rent H100s with the current trainer |
| M4: retrieval adds ≥ 20 points on TriviaQA | Commit the knowledge-in-store design for M5/M6; shrink the weights' knowledge share |

## 6. Top risks and the cheapest early test

1. **Rung 3 fails again after scale-up because of packing.** Test: retrain the current 6m for 2k steps with aligned packing and state reset; compare panel scores (2 h).
2. **The geometric forward has a capacity ceiling** (rank-8 memory, half-life ≤ 88). Test: matched transformer and memory-off arm at 246M tokens (M0, under 1 h).
3. **Instability is in the integer STE, not the schedule.** Test: three 2k-step LR pilots plus a frozen-router arm (6 h).
4. **A cross-tokenizer KD loses most of its gain.** Test: 200M-token KD vs CE pilot with a SmolLM2 tokenizer (same vocab) vs ULD (4 h each after speed-up).
5. **Trainer throughput stays near 16k tok/s,** making M3+ impossible on wick. Test: profile one step with nsys, then batch 128 and record tok/s (1 day).
6. **Knowledge capacity caps the 1 GB model's closed-book scores** (C1). Test: M4 closed-book vs store-augmented TriviaQA.
7. **Data licence/provenance:** the DeepSeek API outputs and teacher logits come under each provider's terms. Check before any public HF release.

## 7. Disagreements I expect

- **Architecture:** I will ask for float shadow + KD + softmax-family training signals on reads (D97) and for 32k-50k vocab. A purist all-integer-native or geometry-first plan may resist both. I also rate 2E's failure as mainly data and optimisation, not proof that the geometry needs reworking.
- **Kernels/speed:** a larger vocab and the drafter/verifier pair change readout and serving cost; the 10k tok/s figure should be reported in bytes/s too. My trainer-MFU target overlaps their work.
- **Studio/product:** the tokenizer must ship inside the weight package, and the Studio's HF-tokenizer path must equal the trainer's greedy encoder or the encoder must become real BPE.
- **UOR/prime router:** I put knowledge in the store and require the model to learn address formation with a gradient. That lens may want the router to stay exact and given.
- **Measurement:** milestones here are non-blocking; that lens may want hard kill gates. I keep kill criteria as branch triggers.

## 8. Open questions for Casey (max 5)

1. May the student adopt a teacher-compatible tokenizer (e.g. SmolLM2's 49k or a 32k BPE) instead of the 4,096 byte-BPE? This decides whether logit distillation is direct or cross-tokenizer.
2. Which teacher licences are acceptable for distillation into a public HF model: Qwen3 (Apache-2.0), SmolLM2, Gemma, DeepSeek outputs?
3. Is the "0.5B active / about 4B total in 1 GB, with knowledge in the UOR store" split acceptable as the M5 design, given C1?
4. Budget: may Phase E/F rent H100s, about $3-15k, under the D94/D95 pod policy, or must everything run on wick?
5. Is "zero Python" a training rule or a serving rule? A float fake-quant trainer (D97) is the fastest route to 30%+ MFU if the Rust trainer cannot be batched quickly.
