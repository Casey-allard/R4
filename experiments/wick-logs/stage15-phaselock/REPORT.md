# Stage 1.5 Phase-Locked Micro-Interleave Report

- **Commit / Binary:** `a47bb73a7` / `561beeb` (merged B2 trainer `58317b401f663970`, zero trainer/kernel changes)
- **Dataset:** `/mnt/nvme2tb/claude/uor-native/data/mixcur-phaselock-106k` (`tok_sha=3edbb748367a5867`, `msk_sha=d4c95df89c61d426`, all checks `(a)–(d)` PASS)
  - Phase-locked to the trainer's `106,778`-token sampling stride (`(2048 + 1) + 104,729`): `72,778` prose tokens + `34,000` train-only recall tokens (`1,560` periods = `166,573,680` train + `2,000,000` held-out `clean_direct` val).
  - Step simulation (`13,500` steps): `4,034` pure-recall batches (`29.9%`, `avg_active = 306.7 [220..329]`), `8,946` pure-prose batches (`66.3%`, `avg_active = 8,007.6`), `520` boundary-mixed batches (`3.9%`). Recall targets = `1,305,658` (`1.734%` of active training targets; `[261176, 261441, 261031, 261187, 260823]` across `L=16..512`).
- **Schedule & Runtime:** `13,500` steps (`165.89M` tokens, `next_cursor=165888000`) from scratch (`--steps 13500 --eval-every 250 --save-at 6000,10000,12000 --lr 0.0020`, `lr=0.00006` at step `13,500`) in **`4,906.4s` (`33,811 train tok/s`)**.
- **Export (`pl.uor-lut`):** SHA-256 `eda4a61cd5a09bb93fcfd7c3189ac915638a54e6dd67e96e47f8c27a28e184ae`, parity `0xe17b575a95ce3369`.

---

## Pre-Registered Bars

| Bar | Criterion | Observed | Result |
|---|---|---|---|
| **Bar 1 (Prose)** | Held-out val NLL `<= 2.7648` (`P@10k 2.7498 + 0.015`) | `3.3059` (`est_BPB = 2.568`, `Serve_Top1 = 38.29%`; best `3.2964` at step `13,000`) | **FAIL** (`+0.5411` above bar) |
| **Bar 2a (Recall)** | `M−alt >= +85 / +85 / +85 / +70 / +35` at `L = 16 / 64 / 128 / 256 / 512` | `+77.3 / +73.4 / +62.5 / +52.3 / +27.3` (step `13,500`) | **FAIL** (`-7.7` to `-22.5` below bars) |
| **Bar 2b (Margin vs P)** | `M−alt(PL) - M−alt(P) >= +30` at every `L` | `+71.1 / +70.3 / +60.9 / +52.3 / +27.3` (`L=16..256` PASS, `L=512` FAIL) | **FAIL** (`4/5` lengths pass) |
| **Bar 3 (Integrity)** | `0` NaN/Inf, GPU=CPU=disk parity, probe self-checks `0`, `WO-04` `12/12`, unchanged export SHA-256 | `0` NaN, parity `0xe17b575a95ce3369`, `recallprobe` `0` & `kqprobe` `0`, `WO-04` `12/12` (`0` skipped), SHA-256 unchanged | **PASS** |

---

## Checkpoint Trajectory (`recallprobe`, 128 trials)

| Checkpoint | Held-out Val NLL | `lr` | L=16 `M / M-alt` | L=64 `M / M-alt` | L=128 `M / M-alt` | L=256 `M / M-alt` | L=512 `M / M-alt` |
|---|---|---|---|---|---|---|---|
| `step 6,000` | `3.5070` | `0.00122` | `68.0 / +68.0` | `64.1 / +64.1` | `46.9 / +46.9` | `37.5 / +37.5` | `18.8 / +18.8` |
| `step 10,000` | `3.3365` | `0.00037` | `74.2 / +74.2` | `73.4 / +73.4` | `57.0 / +57.0` | `47.7 / +46.9` | `25.0 / +25.0` |
| `step 12,000` | `3.3055` | `0.00012` | `76.6 / +76.6` | `71.9 / +71.9` | `59.4 / +59.4` | `47.7 / +47.7` | `26.6 / +26.6` |
| `step 13,500` | `3.3059` | `0.00006` | `77.3 / +77.3` | `73.4 / +73.4` | `62.5 / +62.5` | `52.3 / +52.3` | `27.3 / +27.3` |

### Comparison Across All Stage 1.5 Attempts (`uor-hopf-6m`)

| Run | Val NLL (prose) | Recall `M−alt` (`16 / 64 / 128 / 256 / 512`) | Stability / Fuses |
|---|---|---|---|
| **Prose-only `P` (10k)** | `2.7498` | `+6.2 / +3.1 / +1.6 / 0.0 / 0.0` | Clean prose baseline |
| **MixCur 90/10 (PR #25)** | `2.7599` | `+10.9 / +5.4 / 0.0 / +0.7 / +0.8` | `243:1` masked dilution erased recall |
| **Two-Stage Resume (PR #30)** | `3.0420` | `+16 / +10 / +3 / +1 / 0` | Prose overwrote V11-F memory |
| **Pure-Batch (`PB`, 12.5k)** | `3.0883` | `+70.3 / +59.4 / +50.0 / +43.7 / +19.5` | `+0.44` phase shock every 200 steps (`dhmem=8`, `d_qk=54`) |
| **Phase-Locked (`PL`, this run)** | `3.3059` | **`+77.3 / +73.4 / +62.5 / +52.3 / +27.3`** | Monotonic smooth decay, **`dhmem=0`** (`d_qk=171` across 32 log steps) |
| **V11-F (pure recall 10k)** | — | `+95.3 / +94.5 / +93.0 / +78.9 / +44.5` | Pure-recall ceiling |

---

## Diagnostic Summary

1. **Phase-locking completely eliminated the multi-step phase shock and `dhmem` saturation:**
   - Held-out prose VAL dropped monotonically from `8.4399 -> 3.8732 -> 3.5813 -> 3.5070 -> 3.4229 -> 3.3365 -> 3.3055 -> 3.2964` (`step 13,000`) -> `3.3059`, with **zero** `+0.44` recall-block oscillations.
   - `dhmem` fuse hits dropped from `8` (`PB`) to **`0`**, and recall grew steadily all the way to the end without the `-10..-19%` prose-overwrite regression seen between `step 11,750` and `12,500` in `PB`.
   - `L=512` `recallprobe` achieved **`+27.3%`** (`P(shown < alt) = 0.94..1.00` across `L=16..512`, Head-7 beta fact-vs-filler median gaps `+2 +2 +4 +7 +10 +23 +18 +17 +20 +26 +18 +31` across `b0..b11`, `kqprobe` `b5 h7` `cos(w, fact - filler) = +0.5529`) — **the highest combined post-prose recall score yet** at `L=64..512`.
2. **Why Bar 1 (`3.3059` vs `2.7648`) stalled (`+0.54` gap):**
   - **Under-allocated prose compute + premature cosine decay:** Setting `CHUNK_RECALL=34,000` gave recall `29.9%` of batches (`4,034` steps), leaving prose only `8,946` steps (`113.5M` prose tokens vs `122.9M` in `P` and `~10.9M` prose tokens lost to boundary/recall batches). Crucially, running `--steps 13500` decayed `lr` rapidly into the tail (`0.00122` at step `6k` -> `0.00037` at `10k` -> `0.00012` at `12k` -> `0.00006` at `13.5k`), starving prose optimization once recall had stabilized.
3. **Structural takeaway for `uor-hopf-6m`:**
   - Every Stage 1.5 variant (`MixCur`, `Two-Stage`, `Pure-Batch`, `Phase-Locked`) shows a hard capacity/gradient tug-of-war inside the shared `6M`-param (`d=512`, `v10` delta-rule) backbone between low-loss prose prediction and weak-beta (`~22` vs `~228`) long-horizon associative retention (`1.734%` targets). With `PB` proving zero-dilution associative binding and `PL` proving smooth monotonic convergence (`dhmem=0`), **Phase-Lock + higher prose budget/slower cosine schedule (or Stage 2B Hopf `2I` / larger capacity)** is the clean path forward.
