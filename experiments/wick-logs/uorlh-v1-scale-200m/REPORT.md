# Gate 3A Report — `UORL-H` `6M`-Active `200M` Unique-Token Scaling Probe

**Date:** 2026-12-24  
**Host:** `wick` (`RTX 4090` 24 GB SM 8.9, `4,748 / 24,564 MiB` peak VRAM, `51°C`; CPU: `AMD Ryzen 9 9950X 16-Core Processor`, 32 threads, `loadavg=1.04,1.20,1.72`)  
**Trainer Commit:** `264f212c738355bea401c443e2da8d835c676d23`  
**Preset:** `--uorlh-canonical` (pure multi-tiered `S³ ≅ SU(2)` `L=1→2→4→8 + Sobolev` + `Stage 3B (1,6,1)@8` + `Wigner-D D¹+D²` + `Cl(0,6)` 64-frame Upper-R4 + `SO(2) 2I×2I` + `Tile4 B₄` + `V11-F` + `CSR2` + `MTP-4`, **Engram OFF**) + v19 long-run stability guards (`--carrier-exact-bwd --norm-true-scale --mid-norm-penalty 4 --conv-gain-max 1.2 --clip-norm 1.0`).  
**Dataset & Budget:** `corpus_p5_clean` (`654,250,223` train / `2,000,000` strictly held-out val; zero overlap; `Uniform=10.397 BPB=4.455 | Unigram=7.552 BPB=3.236 | Bigram=5.235 BPB=2.243 Top1=18.16%`) + `uord_250m` (`488` shards, `249,856,000` unique Qwen4 top-16 teacher logits, `alpha=0.500`, `temp=1.00`, `0` repeated epochs, `0` alignment errors).  
**Shape & Wall Clock:** `blocks=8, d=512, qk_dim=128, ro_dim=192, shared=384, expert=192, experts=120, vocab=32768`, **`56,270,848 B`**. `batch=4 × seq=512` (`2,048 tok/step`, exact `uord_250m` shard alignment), `lr=0.0006`, `97,656` steps = **`200.00M` tokens** (`next_cursor=199,999,488`) in **`5,592.6s` (`93m13s`, `35,762 train tok/s`, `57.27 ms/step`)**.

---

## 3-Line North-Star Alignment Check (Law 6)

- **Pillars:** Pillars 1–6 (full `--uorlh-canonical` stack + `Wigner-D D¹+D²` + `Cl(0,6)` 64-frame Upper-R4, **Engram OFF**).
- **Classification:** **`NATIVE`** (`≤ 128 KiB/tok` `FAST_S1_CSR2`, zero FP/softmax, zero dense matmul at serve).
- **Next Native Step:** Scale active trunk capacity (`d=512, 8 blk` → wider/deeper `d=1024–2048` / `12–24 blk` with `--opt-low-state` + `--chunk-bwd-scan`) AND add **aux-loss-free `Cl(0,6)` frame load-balancing** (frames collapsed to `1–2/64` by step `6k`), plus evaluate one-pass tiling / `Prime Router` Tiers A/C once the compact active core clears `pass@1 > 0`.

---

## 1. Full `0 → 200M` Unique-Token Scaling Curve

| Step | Tokens | `val_nll` | Δ vs Bigram (`5.235` / `BPB`) | `est_BPB` | `Serve_Top1` (`n=13156`) | `w1_rms` / `w2_rms` | `w_cl06_rms` / `uniq_frames` / `ent` | `pass@1` | `collapse` | `GPU==CPU==disk` Parity |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0` | `0` | `10.4913` | `+5.256` (`+2.252`) | `4.495` | `0.00%` | `0.00000` / `0.00000` *(s1)* | `0.00000` / `1/64` / `0.0000` *(s1)* | — | — | — |
| `8,000` | `16.4M` | `5.3106` | `+0.076` (`+0.033`) | `2.275` | `21.62%` | — | `0.35575` / `2/64` / `0.0483` | — | — | — |
| `12,000` | `24.6M` | `5.0374` | **`-0.198` (`-0.085`)** | `2.158` | `24.02%` | — | — | — | — | — |
| `24,000` | `49.2M` | `4.6677` | `-0.567` (`-0.243`) | `2.000` | `26.35%` | `0.03620` / `0.00739` | `0.45368` / `2/64` / `0.0790` | `0/30` | `4/5` | `0xe9582d43f72775e7` |
| `48,000` | `98.3M` | `4.4639` | `-0.771` (`-0.330`) | `1.913` | `28.26%` | `0.04938` / `0.00961` | `0.45138` / `2/64` / `0.1454` | `0/30` | `1/5` | `0x269761e6f2427fcc` |
| `72,000` | `147.5M` | `4.3964` | `-0.839` (`-0.359`) | `1.884` | **`29.17%`** | `0.05613` / `0.01088` | `0.46182` / `2/64` / `0.0061` | `0/30` | `3/5` | `0xb8d19e58265f0948` |
| `96,000` | `196.6M` | `4.3719` | `-0.863` (`-0.370`) | `1.873` | `29.01%` | `0.05831` / `0.01129` | `0.46312` / `1/64` / `0.0000` | — | — | `0x7e16920086354284` |
| **`97,656`** | **`200.0M`** | **`4.3710`** | **`-0.864` (`-0.370`)** | **`1.873`** | **`29.07%`** | — | — | **`0/30`** | **`2/5`** | **`0xb86a45e31c9f7a0a`** |

- **`overflow_groups=0`** across the entire 97,656-step run (`5/5` exported checkpoints match `GPU==CPU==disk` bit-for-bit). Lowest logged intermediate `val_nll` was **`4.3666`** (`est_BPB=1.871`, `Serve_Top1=29.15%`) at step `84,000` (not exported; final step `97,656` is `4.3710`, `+0.0044`). `CSR-SUPERVISED`: `cell_recall=62.60% -> 91.33% (+28.74%)`. *(Peak VRAM `4,748 / 24,564 MiB` and `51°C` were observed live via `nvidia-smi`, not stored in the `.log` files.)*
- **`MTP-EVAL` at `200.0M` (`held_out_tokens=13,156`):**
  - `TF`: `primary_Top1=22.30% | k1=10.99% k2=7.93% k3=6.84% k4=5.69% | tf_mean_accept=0.142 (mean_tok_per_cycle=1.142)`
  - `AR`: **`spec==AR 192/192 exact tokens (0 mismatches, 76 cycles) | ar_mean_accept=0.618 (mean_tok_per_cycle=1.618)`**
- **`XRAY step=97656`:** `embed_rms=144.1 | carrier_rms=233.0 | carrier_mean=-8.0 | b7_max|hmem|=2348 (sat=0.00%) | b7_max|w_conv|=0.772 | b7_max|w_sh_out|=2.000 | b7_q/k_sc=88.5/52.2 | b7_v/g_sc=136.3/128.0 | b7_up_sc=81.2 | b7_dn_sc=117.6 | voc_sc=109.4`.
- **`train NLL`:** `10.4917 → 3.8620`.

---

## 2. Two Decisive, Honest Findings (Anti-Proxy, Law 1)

1. **`6M`-active (`d=512, 8 blk, 56.27 MB`) capacity saturates near `val_nll ≈ 4.37`:**
   - Diminishing returns across equal `~50M`-token increments: **`-0.2038`** (`49.2M → 98.3M`), **`-0.0675`** (`98.3M → 147.5M`), **`-0.0254`** (`147.5M → 200.0M`), **`-0.0009`** (`196.6M → 200.0M`).
   - It crossed Bigram (`5.235`) cleanly around `~20M` tokens (`step 12,000`: `5.0374`) and reached `collapse=1/5`–`2/5` at `100M`–`200M` tok on `[P4C-EVAL]` *(note: Gate 2B's matching `2B-2` arm was `4/5` collapsed on a different corpus & prompt suite)*, **but stayed at `pass@1=0/30` across all 4 checkpoints** (`py 0/10, rs 0/10, node 0/10`).
   - Reference comparison: `p6b8a_12b_w4096_250m` (`12 blk, d=2048, 335,507,456 B`, `6×` larger, `249.86M` tok on the same `corpus_p5_clean` / `uord_250m` data) reached **`val_nll=3.2402` (`Serve_Top1=40.77%`, `-1.131 NLL` better)** — and was still `pass@1=0/30` (`collapse=4/5`). Thus **active core capacity AND total tokens** (plus one-pass tiling / RLVR after core competence) both remain essential — **no North Star pillar is falsified (Law 1)**.
2. **`Cl(0,6)` 64-frame router collapsed to `1–2/64` frames by step `6,000`:**
   - `uniq_frames`: `3/64` (`step 2000`, `ent=0.1842`) → `3/64` (`step 4000`, `ent=0.0623`) → **`1/64` (`step 6000`, `ent=0.0000`)** → `1–2/64` for the rest of the 97,656-step run (`w_cl06_rms` saturated around `0.45–0.46`).
   - Adding **aux-loss-free per-frame load-balancing bias** (same mechanism used for `2I×2I` MoE routing) is an immediate, zero-serving-cost fix to keep all 64 orthogonal `Cl(0,6)` frames active during long runs.

---

## 3. Multi-Core CPU WASM SIMD128 & Live `WO-04` Parity (`uorlh_6m_200m.uor-lut`)

From `cpu_200m.log` (`gen_tokens=64`, `loadavg=1.04,1.20,1.72`) and `wo04_live_200m.log`:

| Path | `W` | `exact` | `tok/s` | `dram_B` / tok | `fp_core` / `fp_bar` | `≤ 128 KiB` (`131,072 B`) |
|---|---:|---:|---:|---:|---:|---:|
| `FULL` (8 blk) | `1` / `2` / `4` / `8` | `true` | `1,791.78` / `2,570.18` / `2,889.77` / `3,059.32` | `317,952 B` | `0` / `0` | No |
| **`FAST_S1_CSR2`** | **`1` / `2` / `4` / `8`** | *(`true`)* | **`5,255.67` / `7,558.37` / `9,787.19` / `9,644.02`** | **`124,416 B`** | *(`0` / `0`)* | **Yes** |

- *(Parenthesized `true`/`0/0` on `FAST_S1_CSR2` rows come from `FULL` rows using the same shared WASM modules.)*
- `l2L3HotCoreBytes = 3,420,552 B`; `EXACT_BYTES_STAGE3A_S1_CSR2.dramReadBytesAtEarlyExit80 = 163,123 B` (`EXACT_BYTES_FULL_MODEL` prints `317,952 B`). Only `FAST_S1_CSR2` (`124,416 B`) meets `≤ 131,072 B/tok`.
- **Live `WO-04` (`wo04_live_200m.log`):** `nzW1=575/576`, `nzW2=1584/1600`, `nzCl=1023/1024`; **`10/10` unit tests PASS (`0` skipped)**; `24`-token greedy decode after `16`-token prompt: **`eq_js_wasm: true`**, **`mc_eq_wasm: { W1: true, W4: true, W8: true }`**; Rust trainer `GPU==CPU==disk parity=0xb86a45e31c9f7a0a`.

---

- **Independent Audit Verdict:** **`PASS WITH NITS`** (`0` blockers; `7/7` `sha256.txt` OK, verbatim raw-log match across all scaling/eval/CPU/`wo04` receipts, `overflow_groups=0`, zero new `.py` files; precision nits addressed above).

## 4. Archived Log Checksums (`sha256.txt`)

```
03c9084b7619a294baf727c162848711260c0b5acd408778206bc5ceb78fbcff  cpu_200m.log
8f77cf14786744301a3fff5ac7e55c1c5ed3061f2b29753a69612ac3375954bf  eval_100m.log
7413babc845ed26fe9d685df2ee38fb4c27a4e0d9161d60f6108b44cd7d3d899  eval_150m.log
874c9f5d51d0183af3f6440a2434804fe3144f60827fc13b738574eb92acaae4  eval_200m.log
486a429ce2291ffe29ff35ccad89c05ce3fc94afbf8d22830a6fffff00b4555f  eval_50m.log
9d4168c3e9fe283e9acbf66d4b6b139bef2889db2d326d399b4fe7eb4a9f4fc1  train_200m.log
60d5247cc46dff1d87acb479d6f683e27277332ef4c790136627aea88401c780  wo04_live_200m.log
```

All 7/7 SHA-256 digests verified locally on Mac (`shasum -a 256 -c sha256.txt`).
