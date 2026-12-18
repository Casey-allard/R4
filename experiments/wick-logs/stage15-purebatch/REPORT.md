# Stage 1.5 Pure-Batch Curriculum Report

- **Commit / Binary:** `561beeb` (merged B2 trainer `58317b401f663970`, zero trainer/kernel changes)
- **Dataset:** `/mnt/nvme2tb/claude/uor-native/data/mixcur-purebatch-200` (`tok_sha=0ae3bc3332907315`, `msk_sha=8d4e5728a24fd279`, all checks `(a)–(d)` PASS)
  - Period `200` steps: `1,425,408` prose tokens (`116` steps) + `1,032,192` train-only recall tokens (`84` steps), `63` periods (`154,828,800` train + `2,000,000` held-out `clean_direct` val).
  - Step simulation (`12,500` steps): `2,542` pure-recall batches (`20.3%`, `avg_active = 307.0 [285..325]`), `4,599` pure-prose (`avg_active = 7,995.9`), `5,359` boundary-mixed.
- **Schedule & Runtime:** `12,500` steps (`153.60M` tokens) from scratch (`--steps 25000 --stop-at-step 12500 --lr 0.0020`, `lr=0.00104` at stop) in **`4,543.4s` (`33,807 train tok/s`)**.
- **Export (`pb.uor-lut`):** SHA-256 `452bce52e0f99cb98e1ee283816415912b5a2ae87dda99b8633e59dd1ebaee85`, parity `0x9d892ec717814bd5`.

---

## Pre-Registered Bars

| Bar | Criterion | Observed | Result |
|---|---|---|---|
| **Bar 1 (Prose)** | Step-12,500 held-out val NLL `<= 2.7648` (`P@10k 2.7498 + 0.015`) | `3.0883` (`est_BPB = 2.399`, `Serve_Top1 = 40.68%`) | **FAIL** (`+0.3235` above bar) |
| **Bar 2a (Recall)** | `M−alt >= +85 / +85 / +85 / +70 / +35` at `L = 16 / 64 / 128 / 256 / 512` | `+70.3 / +59.4 / +50.0 / +43.7 / +19.5` (step `12,500`); `+79.7 / +78.1 / +60.2 / +54.7 / +18.0` (step `11,750`) | **FAIL** |
| **Bar 2b (Margin vs P)** | `M−alt(PB) - M−alt(P) >= +30` at every `L` | `+64.1 / +56.3 / +48.4 / +43.7 / +19.5` (`L=16..256` PASS, `L=512` FAIL) | **FAIL** (`4/5` lengths pass) |
| **Bar 3 (Integrity)** | `0` NaN/Inf, GPU=CPU=disk parity, probe self-checks `0`, `WO-04` `12/12`, unchanged export SHA-256 | `0` NaN, parity `0x9d892ec717814bd5`, probes `0` mismatches, `WO-04` `12/12` (`0` skipped), SHA-256 unchanged | **PASS** |

---

## Checkpoint Trajectory (`recallprobe`, 128 trials)

| Checkpoint | Phase End | Held-out Val NLL | L=16 `M / M-alt` | L=64 `M / M-alt` | L=128 `M / M-alt` | L=256 `M / M-alt` | L=512 `M / M-alt` |
|---|---|---|---|---|---|---|---|
| `step 5,000` | prose end | `3.4824` | `55.5 / +55.5` | `46.1 / +44.5` | `32.8 / +32.0` | `21.1 / +21.1` | `4.7 / +4.7` |
| `step 10,000` | prose end | `3.2320` | `74.2 / +74.2` | `64.8 / +64.8` | `46.9 / +46.9` | `43.8 / +43.0` | `18.0 / +18.0` |
| `step 11,750` | **recall end** | `3.5413` | `80.5 / +79.7` | `78.1 / +78.1` | `60.2 / +60.2` | `55.5 / +54.7` | `18.8 / +18.0` |
| `step 12,500` | **prose end** | `3.0883` | `70.3 / +70.3` | `59.4 / +59.4` | `50.0 / +50.0` | `44.5 / +43.7` | `19.5 / +19.5` |

### Comparison Across Stage 1.5 Attempts

- **Prose-only `P` (10k steps):** Val `2.7498`, Recall `M−alt = +6.2 / +3.1 / +1.6 / 0.0 / 0.0`.
- **MixCur 90/10 (PR #25):** Val `2.7599`, Recall `M−alt = +10.9 / +5.4 / 0.0 / +0.7 / +0.8`.
- **Two-Stage Resume (PR #30):** Val `3.0420`, Recall `M−alt = +16 / +10 / +3 / +1 / 0`.
- **Pure-Batch Curriculum (`PB`, this run):** Val `3.0883`, Recall `M−alt = +70.3 / +59.4 / +50.0 / +43.7 / +19.5` (and `+79.7 / +78.1 / +60.2 / +54.7 / +18.0` at `step 11,750`), with `P(shown < alt) = 1.00 / 1.00 / 0.99 / 0.98 / 0.95` and Head-7 beta fact-vs-filler median gaps `+1 +4 +5 +7 +12 +16 +14 +14 +19 +28 +16 +26` across `b0..b11` (`kqprobe` `b5 h7` `cos(w, fact - filler) = +0.5817`).

---

## Diagnostic Summary

1. **Pure-batch elimination of the `243:1` masked-target dilution worked dramatically on associative binding:** Recall jumped from `~0–16%` (PR #25 / PR #30) to **`70–80%` at `L=16..64`** and **`+43.7..+64.1` over prose-only `P` at `L=16..256`**, opening Head-7 selectivity across all 12 blocks (`P(shown < alt) = 0.95..1.00` even at `L=512`).
2. **Why Bar 1 (prose `2.7648`) missed:**
   - The run used `--steps 25000 --stop-at-step 12500`, so the cosine schedule was still at `lr = 0.00104` (`52%` of peak) rather than annealed near zero like arm `P` at step `10,000`.
   - Every `84`-step pure-recall block pushed held-out prose VAL NLL up by `~+0.44` (`3.1079 -> 3.5413` at `step 11,750`), leaving only `116` prose steps before the next recall block.
3. **Why Bar 2a (`+85/+85/+85/+70/+35`) missed:**
   - Alternating `116`-step prose blocks at `lr = 0.0011` partially overwrote recall (`step 11,750` `80.5 / 78.1 / 60.2 / 55.5` dropped `-10` to `-19` pts by `step 12,500` `70.3 / 59.4 / 50.0 / 44.5`).
   - Meanwhile, with `4,599` prose batches (`8,000` active targets/step) vs `2,542` recall batches (`307` active targets/step), long-horizon `L=512` recall still only received `324,978` targets (~`10×` fewer than `V11-F`).
4. **Fuses reported in `pb.log`:** `dhmem = 8`, `d_qk = 54`.
