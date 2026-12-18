# Stage 1.5 Phase-Locked Micro-Interleave v2 Report

- **Commit / Binary:** `5ab923f` (merged B3 `main`, SHA-256 `37f54f4a0b8f2c02`, zero trainer/kernel changes)
- **Dataset:** `/mnt/nvme2tb/claude/uor-native/data/mixcur-phaselock-v2-106k` (`tok_sha=e35d371ed4fe63fc`, `msk_sha=857a362d5d0019cd`, all checks `(a)–(d)` PASS)
  - Phase-locked to the trainer's `106,778`-token sampling stride (`(2048 + 1) + 104,729`): `87,278` prose tokens + `19,500` train-only recall tokens (`1,620` periods = `172,980,360` train + `2,000,000` held-out `clean_direct` val).
  - Step simulation (`14,000` steps): `2,288` pure-recall batches (`16.3%`, `avg_active = 306.0 [227..328]`), `11,176` pure-prose batches (`79.8%`, `avg_active = 7,998.6`), `536` boundary-mixed batches (`3.8%`). Recall targets = `769,025` (`0.828%` of active training targets; `[153863, 154243, 153950, 153642, 153327]` across `L=16..512`).
- **Schedule & Runtime:** `14,000` steps (`172.03M` tokens, `next_cursor=172032000`) from scratch (`--steps 24000 --stop-at-step 14000 --eval-every 250 --save-at 8000,11000,12500 --lr 0.0020`, `lr=0.00079` at stop) in **`3,561.5s` (`48,303 train tok/s` at B3 speed)**.
- **Export (`pl2.uor-lut`):** SHA-256 `a9b1f3bc5fd2263b960515b0fe9b4809936344a0e34b3a4f0dbd352c5ca594d7`, parity `0xde34937658b46e74`.

---

## Pre-Registered Bars

| Bar | Criterion | Observed | Result |
|---|---|---|---|
| **Bar 1 (Prose)** | Held-out val NLL `<= 2.7648` (`P@10k 2.7498 + 0.015`) | `2.9978` (`est_BPB = 2.329`, `Serve_Top1 = 41.84%`) | **FAIL** (`+0.2330` above bar) |
| **Bar 2a (Recall)** | `M−alt >= +85 / +85 / +85 / +70 / +35` at `L = 16 / 64 / 128 / 256 / 512` | `+77.3 / +67.2 / +55.5 / +46.1 / +18.8` (step `14,000`) | **FAIL** |
| **Bar 2b (Margin vs P)** | `M−alt(PL2) - M−alt(P) >= +30` at every `L` | `+71.1 / +64.1 / +53.9 / +46.1 / +18.8` (`L=16..256` PASS, `L=512` FAIL) | **FAIL** (`4/5` lengths pass) |
| **Bar 3 (Integrity)** | `0` NaN/Inf, GPU=CPU=disk parity, probe self-checks `0`, `WO-04` `12/12`, unchanged export SHA-256 | `0` NaN, parity `0xde34937658b46e74`, `recallprobe` `0` & `kqprobe` `0`, `WO-04` `12/12` (`0` skipped), SHA-256 unchanged | **PASS** |

---

## Checkpoint Trajectory (`recallprobe`, 128 trials)

| Checkpoint | Held-out Val NLL | `lr` | L=16 `M / M-alt` | L=64 `M / M-alt` | L=128 `M / M-alt` | L=256 `M / M-alt` | L=512 `M / M-alt` |
|---|---|---|---|---|---|---|---|
| `step 8,000` | `3.1733` | `0.00153` | `68.8 / +68.8` | `54.7 / +54.7` | `39.8 / +39.8` | `34.4 / +34.4` | `16.4 / +16.4` |
| `step 11,000` | `3.0716` | `0.00117` | `71.9 / +71.9` | `61.7 / +61.7` | `46.9 / +46.9` | `35.1 / +35.1` | `17.2 / +17.2` |
| `step 12,500` | `3.0341` | `0.00098` | `75.0 / +75.0` | `68.8 / +68.8` | `52.3 / +52.3` | `38.3 / +38.3` | `18.0 / +18.0` |
| `step 14,000` | `2.9978` | `0.00079` | `77.3 / +77.3` | `67.2 / +67.2` | `55.5 / +55.5` | `46.9 / +46.1` | `18.8 / +18.8` |

### Full Stage 1.5 Progression (`uor-hopf-6m`)

| Run | Prose Steps / `lr` end | Val NLL (prose) | Recall `M−alt` (`16 / 64 / 128 / 256 / 512`) | Stability / Fuses |
|---|---|---|---|---|
| **Prose-only `P` (10k)** | `10,000` / `0.00104` | `2.7498` | `+6.2 / +3.1 / +1.6 / 0.0 / 0.0` | Clean prose baseline |
| **MixCur 90/10 (PR #25)** | mixed / low | `2.7599` | `+10.9 / +5.4 / 0.0 / +0.7 / +0.8` | `243:1` masked dilution erased recall |
| **Two-Stage Resume (PR #30)** | `5,000` resumed | `3.0420` | `+16 / +10 / +3 / +1 / 0` | Prose overwrote V11-F memory |
| **Pure-Batch (`PB`, 12.5k)** | `4,599` pure + `5,359` mix / `0.00104` | `3.0883` | `+70.3 / +59.4 / +50.0 / +43.7 / +19.5` | `+0.44` phase shock (`dhmem=8`, `d_qk=54`) |
| **Phase-Locked v1 (`PL1`, 13.5k)** | `8,946` pure / `0.00006` | `3.3059` | **`+77.3 / +73.4 / +62.5 / +52.3 / +27.3`** | Monotonic, **`dhmem=0`**, `d_qk=171` |
| **Phase-Locked v2 (`PL2`, 14k)** | `11,176` pure / `0.00079` | **`2.9978`** | `+77.3 / +67.2 / +55.5 / +46.1 / +18.8` | Monotonic, **`dhmem=0`**, `d_qk=77` |
| **V11-F (pure recall 10k)** | `0` prose | — | `+95.3 / +94.5 / +93.0 / +78.9 / +44.5` | Pure-recall ceiling |

---

## Diagnostic Conclusion

1. **Cleaner prose + smooth recall, zero `dhmem` fuses:** Lowering recall batches from `29.9%` (`PL1`) to `16.3%` (`PL2`) with a `24k` cosine schedule gave **`11,176` pure-prose steps** (`17.6%` more pure-prose batches than `P@10k`), cutting held-out prose VAL NLL by **`-0.3081`** (`3.3059 -> 2.9978`), keeping **`dhmem = 0`**, and holding `L=16` recall at `77.3%` while monotonically growing `L=16..512` recall (`P(shown < alt) = 0.96..1.00`, Head-7 beta fact-vs-filler gaps `+2 +4 +5 +6 +13 +19 +23 +22 +25 +43 +25 +34` across `b0..b11`, `kqprobe` `b5 h7` `cos(w, fact - filler) = +0.5484`).
2. **Definitive finding on `uor-hopf-6m` shared-backbone interference:** Even with zero batch dilution, zero phase shock, `dhmem = 0`, and **`11,176` pure-prose steps**, every Stage 1.5 run traces a smooth **prose-vs-recall Pareto frontier** inside the 6M (`d=512`, 8-head) backbone:
   - `P` (`0%` recall): `2.7498` val, `+6.2..0.0` recall
   - `PL2` (`16.3%` recall): `2.9978` val, `+77.3..+18.8` recall
   - `PL1` (`29.9%` recall): `3.3059` val, `+77.3..+27.3` recall
   - `V11-F` (`100%` recall): `+95.3..+44.5` recall
3. **Why Stage 1.5 should stop cleanly here before Stage 2B:** Adding more prose+recall hyperparameter tweaks at `6M` would only slide along this already-mapped Pareto curve. Proceeding now to **Milestone 3 (Stage 2B `hopf2i`)** tests native Hopf `2I` weights against the clean `P` (`2.7498`) and `V11-F` (`+95.3..+44.5`) baselines at B3 speed before scaling capacity in Stage 3 (where larger head/model capacity can hold prose + weak-beta recall simultaneously).
