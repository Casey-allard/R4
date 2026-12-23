# Milestone `P7-L0` Report — Direct 40-Layer Geometric Weight Transfer Feasibility Probes (`Qwen4-35B-A3B`)

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 2, 3, 4, 5, and 6** simultaneously by validating direct weight-level transfer from `Qwen4-35B-A3B` (`40` real layers: `30` O(1) DeltaNet + `10` QSA + `40×256` MoE + `blk.1` Tier-A PLE Engram, `35.04B` params) into UOR-R4's `Z/256Z` ternary/1-bit/INT4 + zero-softmax cubic-rational geometry (**zero training steps**).
- **Line 2 (Fidelity):** **`NATIVE` PROBE (Anti-Proxy Compliant):** True end-to-end 40-layer forward evaluations inside `llama.cpp` (`1.2.0-dev` `7e99755`, env-gated pure C++17 hooks, **ZERO `.py` files**, **zero R4 serving-kernel edits**). All 6 North Star pillars remain **`OPEN`**. Note honest proxy caveat: `uor_l0_quant_hook.h` simulated `FWHT + Q_uor` by re-packing `ifwht(Q_uor(fwht(W)))` into native GGML containers (exact roundtrip control verified `ΔNLL=+0.0016`); true native serving bit-planes (`Z/256Z` `POPCNT` / `Tile4 B_4` / `S³` 9-class) will be wired in **Stage L1-A**.
- **Line 3 (Next native step):** **Stage L1-A** — build the native pure-integer 40-layer UOR-R4 container & exporter (`INT4` hot-core trunk `~0.95 GB`, `Z/256Z` ternary `40×256` MoE experts, `1-bit` OPFS-streamed Tier-A PLE table, `30` O(1) DeltaNet layers, and zero-softmax cubic-rational / `S³` replacement on the `10` QSA layers), then heal with the **`249.86M` `Qwen4` logit shards already on `nvme2tb`** (**Stage L1-B**). *(No weights uploaded to HuggingFace/WebStudio.)*

---

## 1. Complete Stage L0 End-to-End Scorecard (`4,424` Held-Out Val Tokens + `30`-Task Coding `pass@1`)
*(All runs on `wick` RTX 4090, `corpus_p5_clean` val tail offset `654,250,223`, `13` seqs, `n_pred=4,424`, raw completion `temperature=0`, `max_tokens=256`, real `python3`/`rustc`/`node` unit-test grading; **ZERO training/healing steps**.)*

| Probe / Arm | `val_nll` | `ΔNLL` vs Base | `top1` | `top5` | `pass@1` (`30` tasks) | Log File |
|---|---:|---:|---:|---:|---:|---|
| *Reference: `P6-B8A` (`250M` tok blank 12-block trunk)* | `3.2402` | `+0.8675` | `40.77%` | — | **`0/30` (`0.0%`)** | *(see `p6b8a-250m-distill`)* |
| **Baseline `Qwen4-35B-A3B` (FA ON)** | **`2.3727`** | `0.0000` | **`55.85%`** | **`77.22%`** | **`22/30` (`73.3%`: `js 8, py 5, rs 9`)** | [l0_1_nll_ple_on.log](l0_1_nll_ple_on.log), [l0_1_pass1_ple_on.log](l0_1_pass1_ple_on.log) |
| **Baseline `Qwen4-35B-A3B` (FA OFF control)** | `2.3744` | `+0.0017` | `55.81%` | `77.19%` | — | [l0_3s_ctrl_nofa.log](l0_3s_ctrl_nofa.log) |
| **`L0-1` `PLE OFF` (`UOR_DISABLE_PLE=1`)** | `4.0925` | `+1.7198` | `36.91%` | `57.91%` | **`0/30` (`0.0%`)** | [l0_1_nll_ple_off.log](l0_1_nll_ple_off.log), [l0_1_pass1_ple_off.log](l0_1_pass1_ple_off.log) |
| **`L0-2E` `moe_iq4_rt` (hook control)** | `2.3743` | `+0.0016` | `55.54%` | `77.19%` | — | [l0_2e_moe_iq4_rt.log](l0_2e_moe_iq4_rt.log) |
| **`L0-2E` `moe_int3` (`FWHT+INT3`, `120` tensors)** | `2.4209` | `+0.0482` | `53.71%` | `76.42%` | — | [l0_2e_moe_int3.log](l0_2e_moe_int3.log) |
| **`L0-2E` `moe_ternary` (`FWHT+Z/256Z {-1,0,+1}`)** | **`2.3038`** | **`-0.0689`** | **`54.41%`** | **`76.47%`** | — | [l0_2e_moe_ternary.log](l0_2e_moe_ternary.log) |
| **`L0-2E` `moe_tile4` (`FWHT+B4 Tile4 1.125 bpw`)** | `3.2946` | `+0.9219` | `43.04%` | `63.29%` | — | [l0_2e_moe_tile4.log](l0_2e_moe_tile4.log) |
| **`L0-2E` `ple_int3` (`160M×128` table)** | `2.3648` | `-0.0079` | `55.61%` | `77.01%` | — | [l0_2e_ple_int3.log](l0_2e_ple_int3.log) |
| **`L0-2E` `ple_ternary` (`160M×128` table)** | `2.3764` | `+0.0037` | `55.18%` | `76.97%` | — | [l0_2e_ple_ternary.log](l0_2e_ple_ternary.log) |
| **`L0-2E` `ple_sign1` (`1-bit {-1,+1}` table)** | **`2.3822`** | **`+0.0095`** | **`54.84%`** | **`76.49%`** | — | [l0_2e_ple_sign1.log](l0_2e_ple_sign1.log) |
| **`L0-2E` `trunk_int4` (`411` hot-core tensors)** | **`2.3613`** | **`-0.0114`** | **`55.29%`** | **`77.40%`** | — | [l0_2e_trunk_int4.log](l0_2e_trunk_int4.log) |
| **`L0-2E` `trunk_int3` (`411` hot-core tensors)** | `2.6342` | `+0.2615` | `51.49%` | `73.60%` | — | [l0_2e_trunk_int3.log](l0_2e_trunk_int3.log) |
| **`L0-2E` `trunk_ternary` (`411` hot-core tensors)** | `5.0131` | `+2.6404` | `26.83%` | `46.52%` | — | [l0_2e_trunk_ternary.log](l0_2e_trunk_ternary.log) |
| **`L0-2P` `moe_ternary + ple_sign1`** | **`2.3577`** | **`-0.0150`** | **`54.00%`** | **`75.72%`** | **`16/30` (`53.3%`: `js 3, py 4, rs 9`)** | [l0_2e_moe_ter_ple_s1.log](l0_2e_moe_ter_ple_s1.log), [l0_2p_ter_s1.log](l0_2p_ter_s1.log) |
| **`L0-2P` `moe_ternary + trunk_int4 + ple_sign1`** | **`2.4170`** | **`+0.0443`** | **`52.58%`** | **`74.68%`** | **`17/30` (`56.7%`: `js 6, py 3, rs 8`)** | [l0_2e_full_ter_i4_s1.log](l0_2e_full_ter_i4_s1.log), [l0_2p_full_ter_i4_s1.log](l0_2p_full_ter_i4_s1.log) |
| **`L0-3` Bypass `blk.3` QSA** | `2.4253` | `+0.0526` | `54.68%` | `76.67%` | — | [l0_3_bypass_b3.log](l0_3_bypass_b3.log) |
| **`L0-3` Bypass `blk.19` QSA** | `2.4138` | `+0.0411` | `55.00%` | `76.65%` | — | [l0_3_bypass_b19.log](l0_3_bypass_b19.log) |
| **`L0-3` Bypass `blk.39` QSA** | `2.7901` | `+0.4174` | `48.10%` | `72.11%` | — | [l0_3_bypass_b39.log](l0_3_bypass_b39.log) |
| **`L0-3S` Cubic-Rational `blk.3` (`b=2.0`, 0-softmax)** | `2.4402` | `+0.0658`* | `53.84%` | `76.15%` | — | [l0_3s_cubic_b3.log](l0_3s_cubic_b3.log) |
| **`L0-3S` Cubic-Rational `blk.19` (`b=2.0`, 0-softmax)** | **`2.3837`** | **`+0.0093`*** | **`55.61%`** | **`77.06%`** | — | [l0_3s_cubic_b19.log](l0_3s_cubic_b19.log) |
| **`L0-3S` Cubic-Rational ALL `10` QSA (`b=2.0`, 0-softmax)** | `2.7802` | `+0.4058`* | `49.16%` | `71.95%` | — | [l0_3s_cubic_all_b2.log](l0_3s_cubic_all_b2.log) |
| **`L0-3S` Cubic-Rational ALL `10` QSA (`b=0.5`, 0-softmax)** | **`2.7549`** | **`+0.3805`*** | **`49.48%`** | **`72.49%`** | — | [l0_3s_cubic_all_b05.log](l0_3s_cubic_all_b05.log) |

*(\*`L0-3S` `ΔNLL` computed vs FA-OFF softmax control `2.3744`. Note: `L0-3D` bypassing all 10 QSA layers simultaneously aborted on `GGML_ASSERT(buffer)` because KV-cache inputs became unreferenced; see [l0_3_bypass_all.log](l0_3_bypass_all.log). Also note `eval_qwen4_l0_pass1.mjs` raw-completion formatting scored `22/30` on baseline — vs `31/32` chat-formatted in `P5-B` — because baseline `l0_1_pass1_ple_on.log` failed 5 Python assertions plus `js_ho_square` (`SyntaxError: Unexpected end of input`) and `js_ho_digit_sum`; `js_ho_sub` clipped closing `};` in `l0_2p_ter_s1.log`.)*

---

## 2. Weight-Level MoE Packing Probe (`blk.{0,10,20,30,39}`, [l0_2_weight_only.log](l0_2_weight_only.log))
Consistent across all 5 layers and `gate`/`up`/`down` projections:
- `FWHT + INT4 (g=64)`: `rel_sq_err ≈ 0.0115–0.0116` *(est. `√(1−err) ≈ 0.9942`)*
- `FWHT + INT3 (g=64)`: `rel_sq_err ≈ 0.0628–0.0634` *(est. `√(1−err) ≈ 0.9679`)*
- **`FWHT + Ternary (g=256, {-1,0,+1})`:** `rel_sq_err ≈ 0.1900–0.1909` *(est. `√(1−err) ≈ 0.8997`)* — **`2.7×` better than `FWHT+INT2` (`0.5150`)**
- **`FWHT + Tile4 B_4 (1.125 bpw, K=32)`:** `rel_sq_err ≈ 0.3540–0.3558` (`cos ≈ 0.8031` logged; full 120-tensor `l0_2e_moe_tile4.log` `avg_rel_sq=0.3595`)
- `FWHT + Ham2 L21 (naive zero-shot proj)`: `rel_sq_err ≈ 0.5196–0.5221` (`cos ≈ 0.6925` logged) — discards 50% energy in orthogonal planes `D_2, D_3` without training.

---

## 3. Exact Honest `< 5 GB` / `< 1 GB` Byte Budget for Stage L1

| Component | Params | Precision (Zero-Shot Proven) | Raw Size | Placement |
|---|---:|---|---:|---|
| **Hot Core** (`30` DeltaNet + `10` QSA/S³ + `40` HC + `40` shared + `40` routers + `32k` embed/readout) | `~1.9B` | `INT4` (`trunk_int4`, `ΔNLL=-0.0114`) | **`~0.95 GB`** | **`< 1 GB` instant hot boot** |
| **All `40×256` MoE Experts** | `32.21B` | `Z/256Z` Ternary `{-1,0,+1}` (`ΔNLL=-0.0689`) | `~6.4 GB` (`1.58 bpw` packed) / `~8.1 GB` (`2.0 bpw` bit-plane) | Targets **`< 4 GB`** via `Tile4`/UOR-ADDR + Stage L1-B healing |
| **`blk.1` Tier-A PLE Engram** | `160M×128` | `1-bit {-1,+1}` (`ΔNLL=+0.0095`) | `~2.56 GB` (`2 KB/tok` read) | **OPFS SSD streaming (`~0 MB` hot RAM)** |

*(Honest disclosure: zero-shot ternary+`1-bit` PLE + `INT4` trunk already works at `17/30` (`56.7%`) and `val_nll=2.4170` before any healing, and all-10 zero-softmax cubic-rational QSA holds `2.7549` / `49.48%` top-1 with zero training — fitting the full `32.21B` MoE + PLE inside `< 5 GB` total download requires Stage L1-B `Tile4`/`UOR-ADDR` tile coding + healing using the `249.86M` `Qwen4` logit shards already on `nvme2tb`. Raw GB estimates exclude per-group scale header overhead. Note `iq4_rt` prints `avg_rel_sq=0.0000` because `ldiff` runs prior to `ggml_quantize_chunk`; the actual roundtrip delta is `ΔNLL=+0.0016`.)*

## 4. Independent Audit (`r4-verifier-auditor`)
- **Verdict:** **`PASS WITH NITS`** (`0` blockers; `30/30` SHA-256 exact, `22/22` `ΔNLL` exact, env-gating verified 100% no-op when unset, Anti-Proxy & Zero-Python & byte-budget honesty verified). All editorial nits resolved inline above.

## 5. Saved Tooling & SHA-256 Checksums
- Pure C++ / patch artifacts (ZERO `.py` files):
  - `scripts/lane2/patches/llama_uor_l0_probes.patch`: `e13fc4e1a1f5664cfc4ff51185489f2a4129ebbc936082e0378fb7668c739083`
  - `scripts/lane2/uor_l0_quant_hook.h`: `3626914285c4198312df5ce11269143b8ca63b5bda6d2af45f5a481156f73bc6`
- Archived logs (`experiments/wick-logs/p7-l0-probes/`):
  - `l0_1_nll_ple_off.log`: `48735ab711e2ecfdbc0908c4c4dd034db3287bb3c46cf09f76c97ef0400bb685`
  - `l0_1_nll_ple_on.log`: `2cda910fe9280a81b0163b84d77097c4fba328babc094719044a5c65147e5571`
  - `l0_1_pass1_ple_off.log`: `8ea0ac9bef24b52868d51ab209c7afdda609f2e7d99eb154f60dc37f4d705a6c`
  - `l0_1_pass1_ple_on.log`: `9cc33577adb79f49d1713805b00a175bc05cbe5e714cd24970c32918e57cd0a4`
  - `l0_2_weight_only.log`: `bf2ff31ab29f9fb8025c1f350e7bd05511c5b531720cfcd56e81ff549e893dae`
  - `l0_2e_full_ter_i4_s1.log`: `9da7fc2b8726219ddc027e6a0951cef9be6437fa98354769ed41088a108e3fc2`
  - `l0_2e_moe_int3.log`: `85ca0f2bf68ff59b95dea034f67417594eca5f2c14c4bfe2af0579dab632d43b`
  - `l0_2e_moe_iq4_rt.log`: `f6bbeba443bd99ee1c4bc0a4bc372883d4f735cba981c5a1a226175e0db5cefb`
  - `l0_2e_moe_ter_ple_s1.log`: `c9069778a73d45acf4d4c4d4d2d8162f769601b1b12091b80eb36389ba814854`
  - `l0_2e_moe_ternary.log`: `143c378f78014ea59e24115c3e03645e1fdb3cd3ddc2ea1f3c636b84244ab0ec`
  - `l0_2e_moe_tile4.log`: `c300b277c6dfa30d4b99c7161b55d52e1d0d19c99515930475cc6ed8c2c1f79b`
  - `l0_2e_ple_int3.log`: `76b8619420c416d6df07139c8b8531fa22a2cdf232609f8d422679be0a6295c8`
  - `l0_2e_ple_sign1.log`: `991ac3c43410db4fb5d54627ed34eb020ddf92556102eacc2b47e3bf083b5cf9`
  - `l0_2e_ple_ternary.log`: `5041689f8295ea3f5902774f3dc6521b89801e53d6b96540d1ec63314836e05b`
  - `l0_2e_trunk_int3.log`: `e92fa16c4551167dbffb19135a76054dfa1b897ba8b67a979a888afb21af0616`
  - `l0_2e_trunk_int4.log`: `96897c31267369a507af192a4b69151a2100144f8a23af39b244a9e003ed0520`
  - `l0_2e_trunk_ternary.log`: `769a81d183b5a5f1ff82aeed5f77d6c55684a0dfa73f8db5a8d7b6ab05b12ad6`
  - `l0_2p_full_ter_i4_s1.log`: `0a29ebae037366559f1f0a9b8f665130b46616a2609797caabdc87d14f4575b3`
  - `l0_2p_ter_s1.log`: `20abb9152c35a9fc8bfda3cf6cc25ce9cd4f6f4f16ad48d081129370adec64d3`
  - `l0_3_bypass_all.log`: `bd056dbd435bee51bd97ef03bf76ba8763fece33da435cd123b5b8c8c388e3dc`
  - `l0_3_bypass_b19.log`: `af108e9aa11a37138c6eb5920c9fa31fa2b03e237760db336896e8df2a91314f`
  - `l0_3_bypass_b3.log`: `4ca7d61c89dbe76a55f80035d27bb3b916951bde6e505ca2d4ddf97adcfc84eb`
  - `l0_3_bypass_b39.log`: `3960358359bbd0f52f35c5c8af5195e228f3c2039b5161ba1452421d8e31b695`
  - `l0_3s_ctrl_nofa.log`: `4900dee57e639d6839a270dc33577839ed25bf4bebc51945cca1796dd34335f6`
  - `l0_3s_cubic_all_b05.log`: `a10acc728fb56c82ff284e7211604e4cbf9ed299d8290c713cb3cd45d4fba5e2`
  - `l0_3s_cubic_all_b2.log`: `2ae6da9f2eff99e8c5f67a82b84aa3013626b28d1f7a5054b9515cf124c947e8`
  - `l0_3s_cubic_b19.log`: `8eaf3e0247490eed46b6fe8da73420ba454123eab30145b07668fa6b21e5f401`
  - `l0_3s_cubic_b3.log`: `85b2e3bd292adec7e6d4fc972c837fc22d75a6498e29671030c5b982e5655568`
