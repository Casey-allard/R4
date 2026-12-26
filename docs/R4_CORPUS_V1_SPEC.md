# `R4-Corpus-v1`: Frontier Intelligence Curriculum & Recurring Audit Spec

> **Status:** Locked 2026-12-24 at Casey's explicit mandate: *"make sure the material that you are training the model on is relevant to the eventual intelligence capabilities we want the model to have — it may mean carefully designing a custom corpus... keep revisiting if we are doing the same thing throughout the training."*
> **Rule:** NO multi-hour training run (`≥ 50M` tokens) may loop on toy snippet shards (`uord_multilang`) or uncurated web crawl. Every training milestone must draw from `R4-Corpus-v1` (or its audited successor) and pass the **Recurring Mid-Training Corpus Audit Gate** below before scaling to the next token block.

---

## 1. The 6-Pillar Capability Mix (`R4-Corpus-v1`)

All tokens are packed with the locked `qwen4_prefix32k` (`32,768`-token) byte-level BPE tokenizer (`<|bos|>=32764`, `<|eos|>=32765`).

| Pillar | Target Share | `50M` Block Target | Material & Verified Sources | Target Capability |
|---|---:|---:|---|---|
| **A. Coding, Debugging & Repo Edits** | **30%** | `15.0M` tok | Multi-language (`Python`, `TS/JS`, `Rust`, `C++/CUDA`, `SQL`, `Bash`): `OpenCodeInstruct`, `Magicoder OSS-Instruct`, unified diffs, compiler-error → root-cause → fix loops, test-writing | Real software engineering, multi-language syntax, iterative debugging |
| **B. Deep Reasoning, Math & Formal Logic** | **20%** | `10.0M` tok | Answer-verified `<think>...</think>` → final answer traces (`NuminaMath-CoT`, `OpenMathReasoning`, deterministic algorithmic/logic/complexity proofs) | Multi-step deductive reasoning instead of surface pattern matching |
| **C. Agentic Tool-Use & Planning** | **20%** | `10.0M` tok | Multi-turn JSON-schema-validated tool calls (`<tool_call>...</tool_call>`, `<tool_response>...</tool_response>`, error recovery, asking vs. refusing): `Hermes-Function-Calling-v1`, `xLAM-60k` / `Glaive`, `Muse-1.5` synthetic trajectories | Reliable multi-step tool execution and recovery |
| **D. Clean Multi-Turn Chat & Instruction Following** | **15%** | `7.5M` tok | Clean instruction-following & constraint-adherence dialogues (`OpenHermes-2.5` / `Tulu-3` / `deepseek_clean_chat`, zero filler/slop) | Coherent conversation, formatting, instruction fidelity |
| **E. High-Density STEM & CS Textbooks** | **10%** | `5.0M` tok | Filtered `Cosmopedia-v2` (CS/math/science/engineering only) + `FineWeb-Edu` (`score ≥ 4` only) | High information density per token |
| **F. Long-Context State & Recall** | **5%** | `2.5M` tok | Multi-hop variable-state tracking, cross-file symbol lookup, and key-value needle recall across `512 → 2048 → 8192` token windows | Directly exercises `V11-F 64×64` associative memory & `Stage 3B` Upper-R4 |

---

## 2. 3-Phase Curriculum Ordering (Not Random Shuffling)

1. **Phase 1 — Foundation (`60%` of total token budget):** Heavy Pillars A, B, E, F + clean D, distilled via top-16 teacher logprobs (`UORD`, `Qwen4-35B-A3B`) for `10×–30×` token efficiency per step.
2. **Phase 2 — Capability Mid-Training (`30%` of total token budget):** Heavy Pillar C (multi-turn tool-use + error recovery), Pillar A (diffs + compiler-error repair), Pillar B (`<think>` verified reasoning), and Pillar D (strict instruction adherence), with exact turn/format structure.
3. **Phase 3 — Compiler-Verified Agentic RLVR (`10%` compute):** Live `python3` / `rustc` / `node` + VFS sandbox execution grading via GRPO on the compact active core (`Muse-1.5` synthetic prompts + held-out harnesses).

---

## 3. Data Hygiene & Zero-Python Build Contract (Law 8)

- All corpus builders, deduplicators, JSON-schema validators, and contamination auditors are written in **TypeScript/Node ESM or Rust** — zero `.py` tooling scripts.
- **Deduplication:** Exact SHA-256 document-level dedup across train and all 6 val sets.
- **Structural Validation:**
  - Pillar B: verify non-empty reasoning + explicit final answer marker (`####`, `\boxed{}`, or `Answer:`).
  - Pillar C: `JSON.parse()` validate every `<tool_call>` block (`name` + `arguments` object). Drop malformed records immediately.
  - Pillar F: deterministically verify every gold recall answer matches the generated state trace before emitting.
- **Contamination Audit:** Both pre-write text filtering AND post-write decoded token-stream audit against all 30 tasks in `heldout_tasks_p5_32k.jsonl` — MUST report **`0` leaks**.
- **6 Disjoint Held-Out Validation Sets (`≥ 100K` tokens each):** `val_code.u16`, `val_reason.u16`, `val_agent.u16`, `val_chat.u16`, `val_stem.u16`, `val_recall.u16`.

---

## 4. Mandatory Recurring Mid-Training Corpus Audit Gate

At **every** training milestone (**`50M` → `250M` → `1B` → `2B–5B`**), training MUST pause for a recorded corpus audit before launching the next block:

1. **6-Pillar Held-Out NLL & Top-1 Table:** Evaluate the checkpoint across all 6 disjoint val files (`val_code`, `val_reason`, `val_agent`, `val_chat`, `val_stem`, `val_recall`). Flag any pillar whose NLL improvement lags the median by `> 25%`.
2. **Repetition / Epoch Check:** Confirm effective epochs per pillar stay **`< 1.1×`** on unique corpora (flag any pillar that looped, e.g., Rust/JS shortages).
3. **Live Qualitative Capability Probes:** Sample real greedy outputs on (a) multi-language function/debug prompt, (b) multi-step math/logic prompt, (c) JSON `<tool_call>` prompt, (d) multi-turn chat instruction, (e) long-context variable recall — not loss numbers alone!
4. **Curriculum Re-Weighting Decision:** Record explicit pillar % adjustments (or fresh `Muse-1.5`/`Qwen4` synthetic data targets) in `REPORT.md` before starting the next token block.

---

## 5. Historical Note: Retired Toy/Draft Shards (Audit Findings, 2026-12-24)

- `uord_multilang` (`11.88M` tokens): `34%` Python, `22%` Rust, `22%` JS/TS, `22%` Cosmopedia — useful ONLY for architecture smoke tests (Stage-1A Wigner-D vs null ablation); **retired from `≥ 50M` runs** due to `4×` looping and zero reasoning, tool-use, chat, or long-context recall data.
- `corpus_p5_clean` (`656M` tokens): `46.3%` general web/textbook prose (`fineweb-edu` `29.1%` + `cosmopedia-v2` `17.2%`), `28.5%` `deepseek_clean_chat`, `25.2%` standalone code (`opencode` `18.4%` + `magicoder` `6.8%`), `0.00%` `teacher_seed` (`12K` tok) — lacks tool-calling, diffs/debugging, verified `<think>` math/logic, and long-context state tracking.

---

## 6. `R4-Corpus-v2` Build, Second Audit & `R4-Corpus-v3` Re-Weighting (2026-12-25)

- **Built (`scripts/lane2/build_r4_corpus_v2.mjs`, zero Python):** `50,000,000` exact tokens (`sha256=adaeadb4ca760b89894ebde9756706226483eeca92ed15c6473849ba24ac5c41`), **`post_write_leaks=0`**, **`wraps=0` on ALL 6 pillars**; distilled via `Qwen4-35B-A3B` (`98` shards, `49,999,872` tok, `aligned=88.11%`, `host_fb=0`, `teacher_nll=1.6804`, `teacher_top1=69.85%`, `tgt_in_top16=95.10%`).
  - Applied all 5 Stage-1 audit fixes: `code` (`30%`, `50/50` bare/chat), `reason` (`20%`, stem-deduped `MetaMathQA` + `cot_alpaca_gpt4`), `agent` (`15%`, strict `JSON.parse` `<tool_call>`), `chat` (`15%`, cleaned `OpenHermes-2.5`), `stem` (`15%`, pure `CamelAI` + `Platypus`, **zero unfiltered fallback**), `recall` (`5%`, `12` templates, `5` KV/state formats, `180–1,536`-tok allowed / `350–1,200`-tok target).
- **Second Recurring 6-Pillar Audit (Stage-2A `R4-v2`, `68.05 MiB`, `123.25 KiB/tok`, median `d2P = 2.5225`):**
  - `recall`: `0.8027` (`-68.2%`, live `recall_512` still `hit=false` at `972` tok) | `stem`: `1.9325` (`-23.4%`, fixed from Stage-1 `4.2970`!) | `code`: `2.4146` (`-4.3%`) | `agent`: `2.6304` (`+4.3%`) | **`reason`: `3.2252` (`+27.9% FLAG`)** | **`chat`: `3.5185` (`+39.5% FLAG`)**.
- **`R4-Corpus-v3` Re-Weighting Decision (before `250M → 2B–5B` scale-up):**
  - Raise **`Chat` (`15% → 20%`)** and **`Reason` (`20% → 25%`)** (cleaner multi-turn chat + verified math/logic CoT); trim **`STEM` (`15% → 10%`)** (already at `1.9325`); keep **`Code` `30%`** (`50/50` bare/chat), **`Agent` `10%`** (enforce exact schema + tool-name adherence), **`Recall` `5%`** (exact-copy reinforcement for `V11-F 64×64`).

---

## 7. `R4-Corpus-v3` Build, Third Audit & `R4-Corpus-v4` Re-Weighting (2026-12-26)

- **Built (`scripts/lane2/build_r4_corpus_v3.mjs`, zero Python):** `104,000,000` exact tokens (`sha256=c83f51468c2ebfe584d36e59a4c8d2ff6cd3cd8ea85fd1492d983ce94f55ff74`), **`post_write_leaks=0`**, **`wraps=0` on ALL 6 pillars** (`121,460` MetaMathQA duplicate stems dropped, `25,737` `agent` invalid drops incl. 4-check strict `<tool_call>` validator). Distilled via `Qwen4-35B-A3B` (`196` shards, `99,999,744` tok, `5h 44m 42.0s`, `4,835.1 r4_tok/s`, `host_fb=0`, `aligned=88.70%`, `teacher_nll=1.6180`, `teacher_top1=71.42%`, `tgt_in_top16=95.21%`).
- **Third Recurring 6-Pillar Audit (Stage-2B `R4-v2B`, `89.43 MiB`, `123.25 KiB/tok`, `v3` median `d2P = 2.0480`):**
  - `recall`: `0.7990` (`-61.0%`, live `recall_512` still `hit=false` @ `972` tok) | `stem`: `1.8731` (`-8.5%`) | `code`: `1.9581` (`-4.4%`, `code_bare` solved `sum_even` logic!) | `agent`: `2.1380` (`+4.4%`, live prompt drifted to `<|user|>`) | **`chat`: `2.4099` (`+17.7% OK` — FLAG eliminated!)** | **`reason`: `2.7568` (`+34.6% FLAG`)**.
- **`R4-Corpus-v4` Re-Weighting Decision (Stage-2C):**
  - Raise **`Reason` (`25% → 30%`)** (diverse verified algorithmic/logic CoT beyond MetaMathQA) and **`Agent` (`10% → 15%`)** (reinforce short-prompt `<tool_call>...</tool_call>` closure); keep **`Code` `30%`** (heavy Rust/JS alongside Python), **`Chat` `15%`**, **`STEM` `5%`**, **`Recall` `5%`** (`768–1024`-tok exact-copy distance).
