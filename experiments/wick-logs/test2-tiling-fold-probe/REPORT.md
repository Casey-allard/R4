# Test 2 Report: One-Pass Post-Hoc `UOR-ADDR` Tiling + `Cl(0,6)` Sharing + `256`-Cell CSR + `Stage 3A/3B` Folding Probe

## Mandatory 3-Line North-Star Alignment Check (Law 1 / Law 6)

- **Line 1 (Pillars):** Evaluates Pillars 2, 3, 4, 5, and 6 — testing post-hoc one-pass projection and folding of `Qwen4-35B-A3B` (`e5_polish512_step256`, `4.999 GB`) toward the Law 0 `< 1.00 GB` total / `≤ 128 KiB/tok` active DRAM budget.
- **Line 2 (Classification):** **`PROXY (POST-HOC PROJECTION OF UNCONSTRAINED FLOAT TRANSFORMER — CANNOT FALSIFY PILLARS 1..6)`**. This probe retires **only** naive post-hoc sub-0.5-bpw `L=64/256` vector quantization, cross-layer `ℤ₂⁶` XOR-permutation sharing, and un-trained `Stage 3A/3B` folding of `Qwen4-35B-A3B`. All 6 North Star pillars remain `REQUIRED / OPEN`.
- **Line 3 (Next Native Step):** Distill `Qwen4-35B-A3B` / `Muse-Glimmer-1.5` logits + one-pass `Prime Router` (`Tier-A` Engram + `Tier-C` exact store) directly into a **native** `≤ 128 KiB/tok` `UORL-H` multi-tiered spherical harmonic student trained natively with shared tiling, `Cl(0,6)` frame reuse, `Stage 3A/3B` hierarchy, and 2-stage CSR readout from step 0.

---

## Receipt Header

- **Date:** 2026-12-23
- **Host / GPU:** `wick` (`NVIDIA GeForce RTX 4090`, `24,564 MiB` VRAM, idle `4 MiB / 0%` at start and after stop)
- **Probe Source (Pure CUDA C++17, zero Python — Law 8):** [uor_t2_tile_fold_probe.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/uor_t2_tile_fold_probe.cu)
- **Build Receipt:** `nvcc_build.log` (`0` errors, **`0` bytes spill stores / `0` bytes spill loads** across all 19 new `k_t2_*` kernels)
- **Frozen Source Checkpoint (read-only, untouched):** `/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256` (`4,998,838,666 B`: `hot=938,714,368 B`, `moe=3,498,052,096 B`, `vocab=186,466,624 B`, `ple=366,656,172 B`, `tok=8,949,406 B`)
- **Exact Disjoint Validation Dataset:** `/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16` (`val_offset=654250223`, `n_eval=4096`, `seq_len=512` → `13` sequences, `4,424` predicted tokens)
- **Raw Log:** `t2_probes.log` (`sha256: eb5c7e77d9e6c19430635104cbb4bfd848605a0187f5b1139d1a94a950f39a45`; full manifest in `sha256.txt`)
- **Bug Caught Before Running:** Initial `T2-0` run aborted at `val_nll=3.3349` (threshold `±0.10`), immediately catching a 64× under-allocation of `d_qg`/`d_kg` (`MAX_S * N_HEAD` instead of `MAX_S * N_HEAD * HEAD_DIM / 4`). Fixing those buffers locked `T2-0` to `2.4415` (`Δ = -0.0030` vs reference `2.4445`).

---

## Stop Decision (Mandatory Re-Plan Gate Triggered)

Stopped after `T2-2a M3` (canceled `M2` `C=4096` and skipped `T2-4` 1-hour healing) because the mandatory Re-Plan Gate (`zero-shot val_nll > 6.0` / no gain over zero-MoE null control) tripped decisively:
- `T2-2b` trunk compression: `val_nll = 12.0774–13.3019`, `rel_mse = 0.6927–0.9809` (`top1 ≤ 0.11%`).
- `T2-3b/c` un-trained `Stage 3B/3A` folding: `val_nll = 8.4749–12.5116`, `exit_agree = 0.07%–1.54%`.
- `T2-2a` `M3` (`377.62 MB`, `0.078 bpw`): `rel_mse = 0.9395`, `val_nll = 5.3783` vs zero-MoE null control `M0-nomoe` `val_nll = 5.3813` (essentially zero gain over deleting routed MoE completely).

Spending GPU hours running `T2-4` healing on a `val_nll=12–13` broken post-hoc projection would have violated Law 0/4 and wasted compute.

---

## Exact Measured Results (`t2_probes.log`)

### `T2-0`: Baseline Verification (`e5_polish512_step256`, `4,998,838,666 B`)

| Metric | Measured (`uor_t2_tile_fold_probe`) | Frozen Reference (`e5_step256_nll.log`) |
|---|---:|---:|
| `val_nll` | **`2.4415`** | `2.4445` |
| `top1` | **`52.33%`** | `52.08%` |
| `top5` | **`74.23%`** | `74.16%` |
| `n_pred` | `4,424` | `4,424` |
| `wall_s` | `15.65s` | `75.84s` |

### `T2-1`: One-Pass `256`-Cell CSR Readout (`248,320` vocab, zero SGD)

| `ro_dim` | `topk` | `cell_recall` | `avg_cands` | `masked_top1` | `masked_top5` | `hit_nll` | `val_nll_f30` | `csr_store` | `csr_active_B` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048` | `4` | `66.48%` | `2,448` | `41.57%` | `56.60%` | `1.5464` | `17.0034` | `263.49 MB` | `2,854,368` (`2,787.5 KiB`) |
| `2048` | `8` | `71.07%` | `3,831` | `43.60%` | `59.65%` | `1.6322` | `15.0720` | `263.49 MB` | `4,315,872` (`4,214.7 KiB`) |
| `2048` | `16` | `74.98%` | `6,319` | `45.23%` | `62.39%` | `1.6944` | `13.3831` | `263.49 MB` | `6,942,144` (`6,779.4 KiB`) |
| `2048` | `32` | `80.54%` | `11,673` | `47.22%` | `65.48%` | `1.8217` | `10.9308` | `263.49 MB` | `12,595,968` (`12,300.8 KiB`) |
| `512` (FWHT slice) | `4` | `35.17%` | `1,293` | `11.98%` | `19.62%` | `4.2762` | `26.8356` | `66.62 MB` | `408,672` (`399.1 KiB`) |
| `512` (FWHT slice) | `8` | `44.10%` | `2,376` | `13.45%` | `22.69%` | `4.6538` | `24.2597` | `66.62 MB` | `694,584` (`678.3 KiB`) |
| `512` (FWHT slice) | `16` | `53.89%` | `4,734` | `14.83%` | `25.05%` | `5.1649` | `21.3929` | `66.62 MB` | `1,317,096` (`1,286.2 KiB`) |
| `512` (FWHT slice) | `32` | `63.16%` | `10,269` | `15.53%` | `26.45%` | `5.7534` | `18.7419` | `66.62 MB` | `2,778,600` (`2,713.5 KiB`) |
| `256` (FWHT slice) | `4` | `5.72%` | `1,348` | `1.40%` | `2.46%` | `5.4416` | `36.3606` | `33.81 MB` | `211,728` (`206.8 KiB`) |
| `256` (FWHT slice) | `8` | `9.63%` | `3,143` | `1.97%` | `3.71%` | `6.1279` | `35.8842` | `33.81 MB` | `448,668` (`438.2 KiB`) |
| `256` (FWHT slice) | `16` | `15.17%` | `7,575` | `2.62%` | `4.91%` | `6.9633` | `34.9066` | `33.81 MB` | `1,033,560` (`1,009.3 KiB`) |
| `256` (FWHT slice) | `32` | `23.42%` | `18,591` | `3.14%` | `6.46%` | `7.8331` | `33.0597` | `33.81 MB` | `2,487,672` (`2,429.4 KiB`) |

### `T2-3`: Baseline Folding Sensitivity (Zero Training)

| Probe | Config | `val_nll` | `top1` | `top5` | Extra |
|---|---|---:|---:|---:|---|
| `T2-3a` | `moe_topk=8` | `2.4429` | `52.15%` | `74.14%` | `active_moe_B = 129.76 MB` |
| `T2-3a` | `moe_topk=4` | **`2.6838`** | `49.77%` | `71.47%` | `active_moe_B = 64.88 MB` (`+0.24 NLL` only) |
| `T2-3a` | `moe_topk=2` | `3.2323` | `43.47%` | `65.33%` | `active_moe_B = 32.44 MB` |
| `T2-3a` | `moe_topk=1` | `5.1228` | `23.55%` | `43.11%` | `active_moe_B = 16.22 MB` |
| `T2-3b` | `k_low=4, S=4` | `8.5318` | `3.77%` | `12.82%` | causal `c-1` chunk-pooled Upper-R4 |
| `T2-3b` | `k_low=4, S=8` | `8.5572` | `3.96%` | `10.83%` | causal `c-1` chunk-pooled Upper-R4 |
| `T2-3b` | `k_low=8, S=4` | `8.4884` | `3.89%` | `13.02%` | causal `c-1` chunk-pooled Upper-R4 |
| `T2-3b` | `k_low=8, S=8` | `8.5007` | `4.00%` | `11.03%` | causal `c-1` chunk-pooled Upper-R4 |
| `T2-3b` | `k_low=12, S=4` | `8.4749` | `3.87%` | `13.00%` | causal `c-1` chunk-pooled Upper-R4 |
| `T2-3b` | `k_low=12, S=8` | `8.4849` | `4.02%` | `11.17%` | causal `c-1` chunk-pooled Upper-R4 |
| `T2-3c` | `k_low=4` exit | `12.5116` | `0.07%` | `0.14%` | `exit_agree = 0.07%` |
| `T2-3c` | `k_low=8` exit | `11.4051` | `0.50%` | `1.58%` | `exit_agree = 0.59%` |
| `T2-3c` | `k_low=12` exit | `11.2932` | `0.57%` | `2.12%` | `exit_agree = 0.72%` |
| `T2-3c` | `k_low=20` exit | `10.8548` | `1.47%` | `4.05%` | `exit_agree = 1.54%` |

### `T2-2b`: Trunk Compression (Zero SGD, MoE Unmodified)

| Variant | `trunk_B` | `rel_mse` | `val_nll` | `top1` | `top5` |
|---|---:|---:|---:|---:|---:|
| Cross-layer `Cl(0,6)` `ℤ₂⁶` `group=2` | `519.10 MB` | `0.9802` | `12.9125` | `0.00%` | `0.07%` |
| Cross-layer `Cl(0,6)` `ℤ₂⁶` `group=4` | `325.34 MB` | `0.9806` | `12.1808` | `0.05%` | `0.23%` |
| Cross-layer `Cl(0,6)` `ℤ₂⁶` `group=5` | `267.37 MB` | `0.9809` | `12.0774` | `0.00%` | `0.00%` |
| Intra-layer `UOR-ADDR` `L=64, C=1024, g=5b` | `159.79 MB` | `0.7194` | `12.6565` | `0.05%` | `0.16%` |
| Intra-layer `UOR-ADDR` `L=64, C=4096, g=5b` | `166.37 MB` | `0.6927` | `13.3019` | `0.11%` | `0.70%` |

### `T2-2a`: MoE Compression (Zero SGD, Trunk Unmodified)

| Variant | `moe_B` | `rel_mse` | `val_nll` | `top1` | `top5` |
|---|---:|---:|---:|---:|---:|
| **`M0-nomoe`** (null control: delete routed MoE) | `0` | — | **`5.3813`** | `24.46%` | `39.72%` |
| **`M4-baseonly`** (per-layer mean expert `B_l`) | `62.9 MB` | — | `5.3786` | `24.41%` | `39.65%` |
| **`M3-L256-C512`** (`20b/256 elem = 0.078 bpw`) | `377.62 MB` | `0.9395` | `5.3783` | `24.30%` | `39.78%` |

*`M2` (`L=256, C=4096`) and `T2-4` healing were intentionally aborted after `M3` tied `M0-nomoe` and `T2-2b` hit `val_nll=12.08–13.30`.*

---

## Honest Scientific Conclusions

1. **The single biggest surprise:** Deleting all `3.50 GB` of routed MoE (`M0-nomoe`) leaves `val_nll = 5.3813` (`top5 = 39.72%`), because the trunk + shared experts already carry half the top-5 mass — and `M3` (`377.6 MB` naive `L=256` VQ) gives zero measurable improvement over `M0-nomoe` (`Δ = -0.0030 NLL`).
2. **Pretrained `Qwen4-35B` weight matrices cannot be post-hoc compressed to `0.08–0.34 bpw` via naive `L=64/256` VQ or `ℤ₂⁶` XOR-permutation sharing:** Different layers are nearly orthogonal (`rel_mse = 0.980–0.981`) and `64`-dim blocks carry high intrinsic entropy (`rel_mse = 0.693–0.719`).
3. **What DID work cleanly:** `moe_topk=8 → 4` loses only `+0.24 NLL` (`2.4429 → 2.6838`, `top1=49.77%`) while cutting active MoE reads in half (`129.8 → 64.9 MB`).
4. **Why Test 1 + Test 2 together tell one crisp truth:** The **CPU-only multi-core WASM SIMD128 engine** hits **`5,891–9,683 raw tok/s`** when the model *actually lives* at `≤ 128–257 KiB/tok` (Test 1), but you **cannot** force-compress an unconstrained `40`-layer `2048×12288` dense-trunk + `248k`-readout pretrained transformer into `< 1 GB` / `≤ 128 KiB/tok` via naive post-hoc VQ/XOR-perm without losing coherence.
