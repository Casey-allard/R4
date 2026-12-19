# Phase 4 / P4-A Report — Full-Horizon All-5-Pillars + `UORD v1` Distillation Core (`4,096`-vocab)

**Status:** **`VERIFIED & PASSED`** (Independently audited by `r4-verifier-auditor`: **`VERDICT: PASS WITH NITS`** — all nits remediated below)
**Branch / Base Commit:** `main` (`7bf76f1df`)
**Execution Host:** `wick` (`RTX 4090`, `24,564 MiB` VRAM, `Node v22.23.4`)

## 3-Line North-Star Alignment Check
- **Pillars advanced:** **Pillars 1, 2, 3, 4, 5, and 6** — full-horizon (`15,000` + `3,000` steps) All-5-Pillars training (`Tile4x4 B_4` `1.125 bpw` / `0.0187` eff bpw + `2I×2I` `14,400` micro-experts = `11.32B` addressable + `S³` Primary `L=1→2→4→8` Sobolev harmonic growth + `V11-F mode 10` 2-pass exact chunkwise scan + `Q15/INT4` low-state optimizer `452.8 MiB` + `γ=4` MTP + Supervised `256`-cell CSR `topk=8` + `UORD v1` teacher distillation from `e-p.uor-lut`).
- **Mode:** **`NATIVE`** — zero floating-point ops in serving (**`ALL_24_SERVING_KERNELS_ZERO_FP`**), zero softmax at serving, `0` `ptxas` spills, pure-integer `GPU == CPU == Disk == Browser WASM SIMD128 == Scalar BigInt == Speculative`.
- **Next native step:** **`P4-B`** — real `32,768`-vocab prose+code corpus (`corpus32k`, `1.077B` tokens, `3.6469 B/tok`), `Ham2-32K` teacher + `UORD v1` distillation + `All5-32K-MTP4-CSR`.

---

## 1. Teacher Selection & `UORD v1` Lockstep Export

Evaluated candidate `4,096`-vocab teachers on strictly held-out `clean_direct` Val NLL (`2,000,000` disjoint tokens):
- `e-f10k.stamped.uor-lut`: trained on `recall-interleaved-16-512` → `clean_direct` 0-step Val NLL **`7.2858`** (rejected as prose teacher).
- `P2C-H2-Chunk-LowOpt.uor-lut`: `clean_direct` 0-step Val NLL `3.3025` (`Serve_Top1=36.69%`).
- **`e-p.uor-lut` (SELECTED):** `/mnt/nvme2tb/claude/uor-native/runs/mixcur-runs/e-p.uor-lut` (`mem_mode=10`, `E8 v10`, `10,000` steps) → **`clean_direct` 0-step Val NLL `2.7498` (`est_BPB=2.136`, `Serve_Top1=45.09%`)**.

Exported `150` lockstep `UORD v1` shards (`top_k=16`, `1,228,800` tok/shard) over `clean_direct` ([export_uord_4k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/export_uord_4k.log)):
- **`184,320,000` tokens** (`17,578.13 MiB`, `18,432,008,400 B`), `1,942.8s` (`94,872 tok/s`).
- Python `--verify-manifest`: **`{"valid": true, "shardCount": 150, "totalTokens": 184320000}`** (`manifestSha256=f53fa3aad88a925881cb203373d7d255a568fef031e87368e08acb433b246888`).

---

## 2. Training Runs & Headline Results (Strictly Beats `3.2621` / `37.24%` Record)

| Checkpoint | Steps / Corpus | Size | Peak VRAM | Speed | `clean_direct` Val NLL | `est_BPB` | `Serve_Top1` | Parity | `NaN` / `ovf` / Fuses |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Prior Best (`P2B-S3C-Full-Grow-P2A`) | `3,500` / `clean_direct` | `~35.6 MB` | — | `68,549 tok/s` | `3.2621` | `2.534` | `37.18%` | — | `0 / 0 / 0` |
| Prior Best (`P2C-S3C-Full-Stack-P2ABC`) | `3,500` / `clean_direct` | `~35.6 MB` | `452.8 MiB` opt | `69,364 tok/s` | `3.2627` | `2.535` | `37.24%` | — | `0 / 0 / 6/0` |
| **`P4A-All5-15k-Distill.uor-lut`** *(Primary)* | `15,000` / `clean_direct` + `UORD` | **`35,741,696 B`** | **`11,530 MiB`** *(nvidia-smi)* | **`54,889 tok/s`** (`3,358.1s`) | **`2.8111` (`-0.4510`)** | **`2.1838`** | **`44.04%` (`+6.80 pp`)** | **`0xa1ef61dced67ed83`** | **`0 / 0 / 0`** (`clipped=0/500`) |
| **`P4A-All5-18k-Frontier.uor-lut`** *(Recall)* | `+3,000` / `mixcur-phaselock-v2-106k` | **`35,741,696 B`** | **`11,316 MiB`** *(nvidia-smi)* | **`43,959 tok/s`** (`838.6s`) | **`3.0254` (`-0.2367`)** *(mixcur `3.0251`)* | **`2.3501`** | **`41.92%` (`+4.68 pp`)** | **`0x60c59bf71e3ab07a`** | **`0 / 0 / 0`** (`clipped=0/500`) |

- **`P4A-All5-15k-Distill` monotonic curve** ([p4a_15k_distill.summary.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/p4a_15k_distill.summary.log)):
  `8.4392 (0) → 3.7617 (1k) → 3.3574 (2k, L:1→2) → 3.2067 (3k) → 3.0937 (4k) → 3.0276 (5k, L:2→4) → 2.9785 (6k) → 2.9405 (7k) → 2.9065 (8k) → 2.8812 (9k, L:4→8) → 2.8758 (10k) → 2.8492 (11k) → 2.8350 (12k) → 2.8241 (13k) → 2.8133 (14k) → 2.8111 (15k)`.
  - At `step=10,000` (`--diag-every 10000`), ALL 12 blocks reported **`dhmem=0 d_v=0 d_qk=0 d_carrier=0`**.
  - `H4_alive = 238.4/240`, `route_entropy mean=0.9752`, `deq-vs-plane mismatches = 0` on blocks 0 & 11.
  - Within **`0.0613` NLL** of the `E8 v10` teacher (`2.7498`, `104.5 MB`) at **`2.92×` smaller file size (`35,741,696 B` vs `104,501,248 B`) and `0.0187` effective bpw (`11.32B` addressable)!**
- **`P4A-All5-18k-Frontier` (`mixcur` Phase 2, [p4a_18k_polish.summary.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/p4a_18k_polish.summary.log), [val_clean_direct_18k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/val_clean_direct_18k.log)):**
  - *Honest Trade-off Disclosure:* Phase 2 resumed with fresh AdamW moments, `--uor-addr4-cb-lr-mult 24`, no `UORD` distillation, and `mixcur-phaselock-v2-106k` recall tokens, pushing `b11_v/g_sc` from `128 → 2048` (transient `TRAIN NLL=7.3843` batch spike at step 1000 while Val NLL improved monotonically `3.1086 → 3.0251`) and shifting `clean_direct` Val NLL from `2.8105 → 3.0254` (`+0.2149` vs `15k-Distill`, still **`-0.2367` below `3.2621`**) in exchange for dramatic associative recall specialization (Section 4). Keep `P4A-All5-15k-Distill` as the primary prose/MTP core and `P4A-All5-18k-Frontier` as the recall-polished companion.

---

## 3. Supervised `256`-Cell CSR Recall & `γ=4` MTP Benchmarks

- **`CSR-SUPERVISED` (in-run training summary, `V=4,096`, `topk=8`):**
  - `15k-Distill`: **`80.81% → 99.63%` (`+18.82%`)**
  - `18k-Frontier`: **`80.00% → 98.88%` (`+18.87%`)**
- **Held-out `--eval-csr-recall` (`12,288` tokens, `6,728` active, [csr_recall_15k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/csr_recall_15k.log), [csr_recall_18k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/csr_recall_18k.log)):**
  - `15k-Distill`: `topk=4` agree **`78.45%`** (`3.01×`, `29.82M tok/s`) | `topk=8` agree **`88.85%`** (`1.99×`, `19.72M tok/s`, `42.21%` vs `44.53%` full Top1).
  - `18k-Frontier`: `topk=4` agree **`82.24%`** (`3.02×`, `31.54M tok/s`) | `topk=8` agree **`90.49%`** (`1.93×`, `20.20M tok/s`, `41.63%` vs `43.15%` full Top1).
- **`--eval-mtp` (`γ=4`, `9,259` held-out tokens):**
  - `15k-Distill`: `primary_Top1=44.13% | k1=23.26% k2=17.26% k3=15.15% |` **`tf_mean_accept=0.348 (1.348 tok/cycle)`** | AR `192/192` exact (`0` mismatches, `70` cycles): **`ar_mean_accept=1.143 (2.143 tok/cycle)`** *(vs `P3C` `1.195` TF / `1.654` AR)*.
  - `18k-Frontier`: `primary_Top1=37.51% | k1=18.56% k2=13.47% k3=11.90% |` **`tf_mean_accept=0.287 (1.287 tok/cycle)`** | AR `192/192` exact (`0` mismatches, `71` cycles): **`ar_mean_accept=1.070 (2.070 tok/cycle)`**.

---

## 4. Associative Recall & Gate Probes (`recallprobe` + `kqprobe`)

- **`recallprobe` (`64` trials, `L=16..512`, [recallprobe_15k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/recallprobe_15k.log), [recallprobe_18k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/recallprobe_18k.log)):**
  - `15k-Distill` *(pure-prose trained)*: `L=16` hit=`7.8%` (`P(shown<alt)=0.95`, `+1.69 log2`), `L=64` `P=0.97` (`+1.37`), `L=128` `P=0.84` (`+0.95`), `L=256` `P=0.88` (`+0.43`), `L=512` `hit=1.6%` (`P=0.69`, `+0.17`).
  - `18k-Frontier` *(`mixcur` polish)*: **`L=16` hit=`17.2%` vs `M0=3.1%` / `alt=1.6%` (`P=0.95`, `+2.92 log2`!)**, **`L=64` hit=`7.8%` vs `0.0%` (`P=0.98`, `+2.04 log2`)**, `L=128` hit=`3.1%` (`P=0.84`, `+1.13`), `L=256` `P=0.67` (`+0.29`), `L=512` `hit=1.6%` (`P=0.53`, `+0.01`).
  - *Honest Caveat:* `recallprobe`'s internal `self-check` reported `130` (`15k`) and `214` (`18k`) diffs because `self-check` recomputes **full-vocab** argmax whereas `UorlV10Model::forward_step` runs the active **`CSR topk=8`** readout (`~89–90%` agreement with full).
- **`kqprobe` Head-7 `beta_q8` fact-filler median gap sum (`b0..b11`, [kqprobe_15k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/kqprobe_15k.log), [kqprobe_18k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/kqprobe_18k.log)):**
  - `15k-Distill` `L=16`: **`+14`** (`[1,2,0,1,1,1,1,2,2,1,2,0]`), `L=64`: **`+23`** (`[1,0,2,0,1,2,3,3,2,1,3,5]`).
  - `18k-Frontier`: **`L=16` = `+58`** (`4.14×` vs `15k` `L=16`, `[4,5,5,4,5,6,5,6,6,0,6,6]`, `11W/1T/0L`); **`L=64` = `+85`** (`3.70×` vs `15k` `L=64`, `[1,4,5,5,9,8,10,9,8,5,9,12]`, `12W/0T/0L`).
  - *Honest Caveat:* `recallprobe` at `L=512` ties `alt` (`1.6%` vs `1.6%`) with negative `log2` rank gain vs `nomem` (`-0.33` for `15k`, `-0.20` for `18k`); prior `R3-H2-S3P`'s `+44` gap sum was measured at `L=512` (not directly comparable to `L=64`).

---

## 5. Live `wick` `WO-04` Bit-Exact Parity ([wo04-p4a-wick.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/wo04-p4a-wick.log))

| Checkpoint | Parity (`GPU==CPU==Disk==WASM==BigInt`) | `WO-04` | WASM vs Scalar (32 tok) | `spec === AR` (64 tok) | Planted Defects |
|---|---|---:|---:|---:|---:|
| **`P4A-All5-15k-Distill`** | **`0xa1ef61dced67ed83`** exact | **`5/5`** | `exact=true`, `264.64 tok/s`* (`35.13×`) | `exact=true` (`11/37` acc) | **`2/2`** (`mtp.num_heads@9098380`, `tok+1`) |
| **`P4A-All5-18k-Frontier`** | **`0x60c59bf71e3ab07a`** exact | **`5/5`** | `exact=true`, `262.77 tok/s`* (`35.39×`) | `exact=true` (`2/33` acc) | **`2/2`** (`mtp.num_heads@9098380`, `tok+1`) |

*\*Honest Load Caveat: `load average: 26.88` on `wick` during `wo04-p4a-wick.log` because 16-thread `recallprobe_18k` ran concurrently on CPU. Clean unloaded single-stream and pooled `tok/s` benchmarks are executed in `P4-D`.*

---

## 6. SHA-256 Receipts (`wick:/mnt/nvme2tb/claude/uor-native/runs/p4a-frontier-core/`)

- `P4A-All5-15k-Distill.uor-lut` (`35,741,696 B`): `adbc16b803ec50a7b5dc7568e813826fc399df4e2484c76cb0ecb3e5a541c3b3`
- `P4A-All5-18k-Frontier.uor-lut` (`35,741,696 B`): `85049689561024bf05d316794414d5b75d52b1f781f39209d86f0b02fabccfe9`
- `wo04-p4a-wick.log`: `be83abac98f1ccc571c931e5ac8b2ec244694c1b0b9823e766a24d56233d6a24`
- `p4a_15k_distill.log` (full on `wick`): `1091ec6ddb743f06e992c3486f12e1473f2ad91ef9195fe88efdc67c5a34f7dd`
- `p4a_18k_polish.log` (full on `wick`): `5e910f5db0d151bac2363ebdb722a381831e7d464f38a953e235b55a99894cd3`
- `export_uord_4k.log`: `20523a9156f56521a0f8ee2aa7164952ccb34f7760cf2b2cd2909d031ee825d8`
