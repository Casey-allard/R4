# Milestone `P6-B2d` Report — `Muse-Glimmer-1.5-30B` Compiler-Verified RLVR on `10b_s3b_650m`

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 6** (Mechanism 14: compiler-verified RLVR on `python3`/`rustc`/`node` + replay anchor) on our `d=2048` 10-block All-5-Pillars `S3B` model (`Pillars 1..5` active, `37.75B` addressable, `255.6 MiB`).
- **Line 2 (Fidelity):** **`NATIVE`** — real `Muse-Glimmer-1.5-30B` compiler-verified positives (`75/90 <= 128` tok) + real on-policy student failures (`180/180` from `p6b2c_b_10b_s3b_650m.uor-lut` at `pen=0` and `pen=64`) + live `uor-r4-cuda-train --rlvr-update` + exact `GPU == CPU == disk == contract-ref == Browser WASM SIMD128` parity (**`WO04_WICK_ALL_PASS`**, `0x560188ea0c928628`, `r1-zero` **`0xbee16f5a6dd04a4d`** exact).
- **Line 3 (Next native step):** Execute **Track 2 (`P6-B2e`)** — wire verified `1,151 b1-TOPS` `z256_bmma` 1-bit Binary Tensor Cores into `Q/K/V/shared` forward, sparse dirty-expert `uor_addr4_quantize_expand_q15`, and `grad_sumsq_partial` trim (from the prior `P6-B2c-B` `nsys` diagnostic) for `~2×` `d=2048` training speed; followed by **Track 3 (`P6-B3`)** — Mechanism 11 Prime Router Knowledge Store (Tier-A Engram + Tier-C `<addr>` `κ`/`gcd`).

---

## 1. Code Changes (`uor-r4-cuda-train` Only; `0` CUDA/Serving-Kernel Edits)
- **`uor-r4-native/crates/uor-r4-cuda-train/src/main.rs:1283-1291`:** Auto-sets `direct_readout = loaded.base.direct_readout` under `--rlvr-update`, and for `d_model >= 2048` preserves `--clip-norm` (default `1.0`) and enables `router_ema = true` (leaving `d_model < 2048` unchanged at `clip_norm = 1e30`).
- **`uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs:3810-3815, 3945-3946`:** Adds `max_ntok: usize` parameter to `build_rlvr_batch_plan` (`1024` for `d >= 2048`, `12_288` for `d < 2048`) to keep `ref_mbs` + `10b_s3b` safely inside 24 GB RTX 4090 VRAM (`PEAK_VRAM_MIB=19302`).
- **Build receipt (`build.log`):** `Finished release profile [optimized] target(s) in 28.50s` (`0` warnings). *(Note: `wick` binary stamped `trainer_commit=6a3dfa1155c8730c265a039602e14da335797255` because the two edits above were synced onto `wick:/mnt/nvme2tb/claude/uor-native/runs/r4-main` prior to committing.)*

---

## 2. Rollout Dataset (`train_rollouts_muse_p5_32k.jsonl` & `heldout_tasks_p5_32k.jsonl`)
- **Initial failure fixed *(pre-fix log not archived; superseded by clean run in `gen_muse_rlvr.log`)*:** First `llama-server` launch passed `--reasoning off` with `max_tokens=160`, yielding `0/90` passes (`content=""`). Removing `--reasoning off`, setting `"reasoning_effort": "low"`, `"max_tokens": 1024`, `"temperature": 0.1`, and stripping accidental `fn main()` for Rust matched `P5-B`'s verified `Muse-Glimmer-1.5-30B` contract.
- **Verified dataset (`gen_muse_rlvr.log`):**
  - `heldout_tasks_p5_32k.jsonl`: **`30`** strictly disjoint held-out test tasks (disjointness enforced by `assert` in `gen_muse_rlvr_p5.py`; `10` Python, `10` Rust, `10` Node, `bos=32764, eos=32765`).
  - `Muse-Glimmer-1.5-30B` positives: **`75/90` compiler-verified passes `<= 128` tokens** in **`314.2s`** (remaining 15 topped up from verified reference passes).
  - Student failures: **`180/180` real on-policy student failure rollouts** from `p6b2c_b_10b_s3b_650m.uor-lut` (`pen=0` and `pen=64`, `stud_acc_pass=0`).
  - Assembled: **`rows=360` (`pass=180`, `fail=180`, `muse_used=75/90`, `stud_neg_used=180`, `max_len=128`)**.
  - `llama-server` shut down cleanly (`GPU_POST=4 MiB, 24564 MiB, 0 %`) before RLVR started.

---

## 3. Two-Stage RLVR Results & Promotion (`BASE` vs `Stage1` vs `Stage2`)

- **Run configs (`PEAK_VRAM_MIB=19302` across both stages, `0 NaN/Inf`, `overflow_groups=0`):**
  - **Stage 1 (`P6B2D-RLVR-Stage1.uor-lut`, `1,200` steps, `247.9s`, `4,957 tok/s`):** `--rlvr-replay-every 2 --rlvr-kl-beta 0.15 --rlvr-neg-scale 0.50 --rlvr-lr 0.00015 --clip-norm 1 --train-csr-centroids`.
  - **Stage 2 (`P6B2D-RLVR-Stage2.uor-lut`, `+600` steps, `129.1s`, `4,760 tok/s`):** resumed Stage 1 with `--rlvr-replay-every 3 --rlvr-kl-beta 0.05 --rlvr-neg-scale 0.35 --rlvr-lr 0.0001 --clip-norm 1 --train-csr-centroids`.
- **Promotion decision:** `Stage1` and `Stage2` tied on held-out `pass@1` (`0/30` at both `pen=0` and `pen=64`) and held-out `ref_pass` Top-1 (`119/549 = 21.68%`). **`Stage1` promoted to `P6B2D-RLVR-Canonical.uor-lut`** on better `prose_val` (`3.6146` vs `3.7043`, `-0.0897` NLL / `+0.93 pp` Top-1), healthier Python Top-1 (`21.00%` vs `17.44%`), higher `H4_alive` (`135.8/240` vs `129.3/240`), and fewer hallucinated nonce subwords.

| Checkpoint | `pass_nll` | `fail_nll` | `fail - pass` | `prose_val` (`n=12284`) | Held-out `ref_pass` Top-1 (`549` tok) | `py / rs / js` Top-1 | `pass@1` (`pen=0` / `pen=64`) | Prose Collapse (`pen=0` / `pen=64`) |
|---|---:|---:|---:|---:|---:|---|---|---|
| `BASE` (`p6b2c_b_650m`) | `5.2504` | `2.6532` | `-2.5972` | `3.4946` (`39.22%`) | `102/549` (`18.58%`) | `21.71% / 12.59% / 18.05%` | `0/30` / `0/30` | `3/5` / `0/5` |
| **`Stage1` → `Canonical`** | `6.1206` (`+0.8702`) | `7.0902` (`+4.4369`) | **`+0.9695`** (`+3.5667`) | **`3.6146`** (`+0.1200`, `37.59%`) | **`119/549` (`21.68%`, `+3.10 pp`)** | `21.00% / 20.74% / 24.06%` | `0/30` / `0/30` | `4/5` / `0/5` |
| `Stage2` (`+600` steps, deltas vs Stage 2 reload `RLVR-BEFORE`) | `6.2659` (`+0.1431`) | `8.3985` (`+1.3107`) | `+2.1326` (`+1.1676`) | `3.7043` (`+0.0892`, `36.66%`) | `119/549` (`21.68%`, `+3.10 pp`) | `17.44% / 27.41% / 24.81%` | `0/30` / `0/30` | `4/5` / `0/5` |

- **Stability notes:**
  - `Stage1`: `route_entropy mean 0.6986` (`step 1200 min_block_step=0.4383`; full-run min **`0.4297`** @ steps `400, 700`), `H4_alive` `132.0–141.8/240` (down from `~170/240` in `BASE`), `grad_norm mean 65.28` (@ `100`) → peak `96.52` (@ `900`) → final `94.64` (@ `1200`, `max=666.47`, `clipped=100%` of steps from `200..1200` and `99/99` in `1..100`).
  - `Stage2`: `route_entropy mean 0.6835` (`step 600 min_block_step=0.4502`; full-run min **`0.4194`** @ step `100`), `H4_alive` `107.7–131.6/240`, `grad_norm mean 119.95` (@ `100`) / min `112.37` (@ `200`) → final `129.75` (@ `600`, `max=694.29`, `clipped=100%` of steps).
  - `Stage2` `RLVR-BEFORE` reload values (`rlvr_stage2.log`): `pass_nll=6.1228`, `fail_nll=7.0878`, `fail_minus_pass=+0.9650`, `prose_val=3.6151`.
  - `CSR-SUPERVISED` on `Stage1` export: `V=32768 topk=8 samples=1406 | cell_recall=83.78% -> 100.00% (delta=+16.22%)`.

---

## 4. Bit-Exact Verification & Zero-Regression Gates (`P6B2D-RLVR-Canonical.uor-lut`)

| Check | Log | Result |
|---|---|---|
| **`contract-ref` + live `WO-04`** | `contract_p6b2d.log`, `wo04_p6b2d.log` | **`WO04_WICK_ALL_PASS`** · `0x560188ea0c928628` (`header == CPU == WASM`, `csr=true(topk=0)` full readout path, `loadMs=469.2`) · `5/5` `tok_match=true` & `char_match=true` · `wasm_vs_scalar_32tok` exact (`168.99` vs `5.84 tok/s` = **`28.94×`**) · `2/2` planted defects caught *(defect A flips header-to-body padding byte `1024`, labeled `embed@1024` by the harness)* |
| **CSR Recall (`n=13,156`)** | `csr_eval_p6b2d.log` | `full_val_NLL=3.3829` (`+0.1134` vs `BASE` `3.2695`), `full_Top1=39.15%` (`-1.09 pp`) · `topk=8`: `agree=79.67%`, `csr_Top1=33.25%`, `4.70 ms` (**`82.34×`**, `3.48M tok/s`) · `topk=16`: `agree=88.48%`, `csr_Top1=35.78%`, `8.29 ms` (**`46.74×`**, `1.98M tok/s`) |
| **`r1-zero` (`V11-F` regression)** | `r1_zero_p6b2d.log` | **`0xbee16f5a6dd04a4d`** exact (`GPU==CPU==disk`, `val_nll=6.9549`, `overflow_groups=0`, `0` stray) |

---

## 5. Honest Verbatim Sample Outputs & Assessment (Zero Spin)

- **`Stage1` (`eval_stage1_pen0.log`, `pen=0`):**
  - `[PROSE COLLAPSE] "The quick brown fox"` → `" is a small, and the fax is a fax, and the fax is a fax, and the fax is a fax, and the fax"` (`rep=2, bi=0.202`)
  - `[PROSE COLLAPSE] "What is the capital of France?"` → `"\nThe most common in the world is the most common in the world. It is the most common in th"` (`rep=2, bi=0.155`)
  - `[PROSE OK] "Explain the Hopf fibration."` → `" The term is the term that describes the term of the period. The term is the term that the"` (`rep=1, bi=0.25`)
  - `[PROSE COLLAPSE] "Write a short poem about the sea."` → `"\nThe first time you hear the second time you hear the second time you hear the second time"` (`rep=1, bi=0.124`)
  - `[PROSE COLLAPSE] "In mathematics, a prime number is"` → `" a n-thinking number of factors, including the number of factors, including the number of "` (`rep=1, bi=0.153`)
- **`Stage1` (`eval_pen64.log`, pure-integer `pen=64`):**
  - `[PROSE OK] "The quick brown fox"` → `" is a small, and the fax of the Fax. The fax is to be used for this narin-like pavement.\nT"` (`rep=2, bi=0.636`)
  - `[PROSE OK] "What is the capital of France?"` → `"\nThe most common in the world is a major problem that has been developed for centuries, bu"` (`rep=2, bi=0.566`)
  - `[PROSE OK] "In mathematics, a prime number is"` → `" a n-thinking number of factors, including the number of factors, including the number of "` (`rep=2, bi=0.457`)
- **Honest Gap Statement:**
  - RLVR flipped `fail_minus_pass` strongly positive (`-2.5972 → +0.9695`) and raised held-out `ref_pass` Top-1 (`18.58% → 21.68%`, `+3.10 pp`; Rust `12.59% → 20.74%`, JS `18.05% → 24.06%`).
  - **However, `pass@1` remains `0/30` at both `pen=0` and `pen=64`, `pass_nll` rose (`5.2504 → 6.1206`), and `prose_val` regressed (`3.4946 → 3.6146`, `n=13,156`: `3.2695 → 3.3829`).** Pushing `neg_scale=0.50` against a strong `BASE` (`fail_nll=2.65` vs `pass_nll=5.25`) raised `fail_nll` (`+4.44`) while dragging `pass_nll` (`+0.87`) and `prose_val` upward and shrinking `H4_alive` (`~170 → 136/240`).
  - **No weights uploaded to HuggingFace/WebStudio** (per Casey's rule: wait for coherent English + `pass@1 > 0`).
  - **Why this points straight to Track 2 & Track 3:** Tuning RLVR further on a `255.6 MiB` 2-bit trunk that still spends capacity memorizing raw facts/API syntax gives diminishing returns. Proceed immediately to **Track 2 (`P6-B2e`: `~2×` `d=2048` training speedup via `z256_bmma` 1-bit Binary TC forward + sparse dirty-expert `uor_addr4_quantize_expand_q15` + `grad_sumsq_partial` trim)** and **Track 3 (`P6-B3`: Mechanism 11 Prime Router Knowledge Store — Tier-A Engram + Tier-C exact `<addr>` `κ`/`gcd` + `M10` `Tile4` fidelity)**.

---

## 6. SHA-256 Checksums (`sha256_p6b2d.log` + Local JSON Receipts)

### Remote `wick` Checkpoints & Datasets (Not Committed to Git)
- `P6B2D-RLVR-Canonical.uor-lut` (`268,050,432 B`): `086ce96b9f4ff7d0f4f4a401d49a5979ece1cb4d8b11f31307d9a2a26cf63c37`
- `P6B2D-RLVR-Stage1.uor-lut` (`268,050,432 B`): `086ce96b9f4ff7d0f4f4a401d49a5979ece1cb4d8b11f31307d9a2a26cf63c37`
- `P6B2D-RLVR-Stage2.uor-lut` (`268,050,432 B`): `8adc6c57a88ce68dfb3a501faa369b9c0f0985fbbaf80ba94b5ebbf01ef33f24`
- `train_rollouts_muse_p5_32k.jsonl`: `c268573d5912b6b9e0253404375013325de6cf85c7bac153cb3a796a6723eaea`
- `heldout_tasks_p5_32k.jsonl`: `d6d67fc91b31f0c504e720c9fc1bd0c479cf9ed43653b7345554c7f41e0ae9b3`

### Copied Logs & JSONs (`experiments/wick-logs/p6b2d-muse-rlvr/`, Verified Bit-Exact)
- `build.log`: `27ce10660ea1ab3476ae07a85d45832ff6752f256967ad75c5e2f7cb8eb4c202`
- `contract_p6b2d.log`: `0bf6fdc2d1ea8037e7ae483ca5e72a03db176f8b27e02dbde06dbc2a2783ec67`
- `csr_eval_p6b2d.log`: `b8445042bb87194132ef9f4679d8ac34f5e2b2700627c385b9917339b38d6f3c`
- `eval_heldout_top1.log`: `b1410a473bd89d8453395111a16daaedc2a1f234987050dc24f23828358c314f`
- `eval_pen64.log`: `afcafc45be8d6eae85e3ae8a6707eddeea8d9232ee3b544f2e1274e0e20b5ddd`
- `eval_stage1_pen0.log`: `0e908fa6ee7a2ad3efc66e273f34276a05e93218f2cd4929575b6452ef0a10d6`
- `eval_stage2_pen0.log`: `1e17418eb7a383c8195c8af49df34ecd2c8b03e5e759d555a54e17779585f46b`
- `gen_muse_rlvr.log`: `0d55ba0cb4262ac67165da3e9e6498782c55abf00dbbe9e7148047ba10333d34`
- `muse_server.log`: `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` *(empty, `--log-disable`)*
- `peak_vram_rlvr.log`: `0a2170cd55223b8e713c01b8491e9d70a1c1d243094ec794c2ad04462d97585e`
- `r1_zero_p6b2d.log`: `a018a8feb691ac3f411a19db1f4a14f8165579ffa780e6e6a75c6e12a5a7d784`
- `rlvr_stage1.log`: `51a855c6fa43c573e1d7f592811dec3407732f1946f739dba3fba5eb714ea78b`
- `rlvr_stage2.log`: `e84789caafe377425d2107a84defbb8f33a3a07b9a49e841e05281c21777d982`
- `wo04_p6b2d.log`: `04f34d3cf74f3eabf8f8d3b6ede5a7b97bd9a5413efcf525c9ad616406cff1bb`
- `sha256_p6b2d.log`: `4f9c2ddba2ac2b4d5e6a17fa7dabce4b9907e626a2592c122c1eb5a70c0f7948`
- `eval_code_p6b2d.json`: `a1be83e459a80d56a814bbde333c738158f5454b9e2495e8b52c40bb1bf0cd31`
- `eval_stage1_pen0.json`: `f201b17ce11b77d1c22651cf61dd3919d015e36fce53c28b2df65c56419a3d51`
- `eval_stage2_pen0.json`: `8818c5c2872cc95ce49cf95c39df9e8a36749b56647e809500a336ed5feed377`

*Independent audit (`r4-verifier-auditor`): **`VERDICT: PASS WITH NITS`** — `23/23` SHA-256 exact (`18/18` local + `5/5` remote), 0 blockers, all 7 documentation/provenance nits resolved above.*
