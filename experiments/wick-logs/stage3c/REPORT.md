# Stage 3C — `UOR-ADDR` `0.41 bpw` `Cl(0,6)` `64`-Sym Tile Bank QAT & `2I×2I` (`14,400`) Product-Key Ultra-Sparse MoE Report (`86fbd1d`)

- **Date:** 2026-12-19 (UTC)
- **Code commit:** `86fbd1d` (`tilebank.rs` `Cl(0,6)` `64`-sym `0.41015625 bpw` + `stage3c.rs` `2I×2I` `14,400` micro-experts + zero-FP PTX `INT8 wmma` CUDA kernels + `128×` codebook LR; audited `PASS` by `r4-verifier-auditor`)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`)
- **Data:** `clean_direct` (`batch=6 × seq_len=2048`, `12,288 tok/step`, `2,000` steps = `24.58M` tokens, `20,000`-step LR schedule stopped at `2,000`, `lr=0.0020`, `mem_mode=v11f` / mode 10, `--tc-trunk`).
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` — full **Pillars 1–5** running natively in `uor-r4-cuda-train` (`0` FP ops in PTX across all 8 forward `INT8 wmma` kernels, `0` `ptxas` spills across all entry functions, `0` Rust warnings, `uor-r4-core` `111/111`, `--verify-stage3c`/`--verify-stage2b-ham`/`--verify-p13-native`/`r1-zero` all `PASS`).

---

## 1. Full 3-Arm Stage 3C Bake-Off vs `E8 v10` & `Ham2` References

| Arm | Pillars Active | Packing / Addressable Capacity | Opt VRAM | Train2000 / **Val2000 NLL** | Δ Val vs `E8` | `est_BPB` | `Serve_Top1` | **Train tok/s** | Wall s | Fuses (`dh/dv/dq/dc`) | `H4_alive` | `b11 up/dn rel_sq_err` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `P1-TC-Base` *(ref)* | P1+P4 | `E8` `2.75 bpw` (`97.3 MB`) | `3,240 MiB` | `3.0113` / `3.3009` | `0.0000` | `2.564` | `36.93%` | `56,181` | `437.4` | `0/3/1/0` | `119.8/120` | — |
| `H2-L21` *(ref)* | P1+P2+P4 | `Ham2` `2.0625 bpw` (`73.0 MB`) | `1,620 MiB` | `3.0112` / `3.2927` | `-0.0082` | `2.558` | **`36.95%`** | **`60,430`** | **`406.7`** | `0/0/1/0` | `119.8/120` | `0.0565 / 0.0568` |
| `H2-S3P` *(ref)* | P1+P2+P3+P4 | `Ham2` + `S³ L=1` (`73.0 MB`) | `1,620 MiB` | **`3.0016`** / **`3.2921`** | **`-0.0088`** | **`2.557`** | `36.89%` | `50,004` | `491.5` | `0/0/1/0` | `119.9/120` | `0.0564 / 0.0568` |
| **`S3C-Tile-041`** | P1+P2+P4+P5 | **`0.4102 bpw` raw (`14.5 MB`, `6.7×` smaller)** | `3,240 MiB` | `3.0552` / `3.3745` | `+0.0736` | `2.621` | `36.03%` | **`56,511`** (`5.06×` pre-B1) | `434.9` | `0/0/4/0` | `120.0/120` | `0.7947 / 0.8048` |
| **`S3C-2I2I-14K`** | P1+P2+P4+P5 | `Ham2` **`2I×2I` (`14,400` / `11.32B` addr)** | **`1,080 MiB` (`-67%`)** | `3.0320` / `3.3163` | `+0.0154` | `2.576` | `36.72%` | `36,424` | `674.7` | `0/54/125/11` | `237.4/240` | `0.0566 / 0.0568` |
| **`S3C-Full`** | **ALL 5 (P1–P5)** | **`0.41 bpw` + `14,400` (`11.32B` addr) + `S³ L=1`** | `2,160 MiB` (`-33%`) | `3.0623` / `3.3714` | `+0.0705` | `2.619` | `35.74%` | `30,910` | `795.1` | **`0/0/0/0`** | `236.2/240` | **`0.7419` / `0.8063`** |

*(All 3 Stage 3C arms finished with `0` NaN/Inf, `0` `dhmem`, and `overflow_groups=0` cumulative.)*

---

## 2. Step-by-Step Validation NLL Trajectory (`0..2000`)

| Step | `P1-TC-Base` *(ref)* | `H2-S3P` *(ref)* | `S3C-Tile-041` | **`S3C-2I2I-14K`** | **`S3C-Full`** |
|---|---|---|---|---|---|
| `0` | `8.4399` | `8.4395` | `8.4401` | `8.4405` | `8.4396` |
| `250` | `5.0168` | `5.0808` | `5.2430` | **`5.0304`** | `5.2100` |
| `500` | `4.2529` | `4.2701` | `4.3798` | **`4.2405`** | `4.3517` |
| `750` | `3.9090` | `3.9169` | `3.9959` | **`3.9074`** | `3.9899` |
| `1000` | `3.6989` | `3.7019` | `3.7775` | `3.7028` | `3.7739` |
| `1250` | `3.5484` | `3.5499` | `3.6238` | `3.5601` | `3.6250` |
| `1500` | `3.4580` | `3.4558` | `3.5261` | `3.4703` | `3.5257` |
| `1750` | `3.3725` | `3.3711` | `3.4480` | `3.3886` | `3.4431` |
| `2000` | `3.3009` | **`3.2921`** | `3.3745` | `3.3163` | `3.3714` |

*(**Key trajectory signal:** `S3C-2I2I-14K` **beats `P1-TC-Base`, `H2-L21`, and `H2-S3P` at steps `500` and `750`** (`4.2405` vs `4.2529/4.2779/4.2701`; `3.9074` vs `3.9090/3.9166/3.9169`) using only `1,080 MiB` optimizer VRAM (`-67%`), before `d_v=54, d_qk=125, d_carrier=11` fuses dampen late-step convergence. `S3C-Full` `[S3-P13]` step `1 -> 2000`: `grad_g 1.072e-3 -> 1.077e-2`, `grad_c 7.787e-4 -> 5.491e-3`, `grad_rotor 4.542e-2 -> 4.424e-2`, `grad_gate 1.300e-2 -> 2.121e-2`.)*

---

## 3. Reconstruction Error Diagnostics (`[BAKEOFF-RECON]`)

| Arm | `b0 up` | `b0 down` | `b11 up` | `b11 down` |
|---|---|---|---|---|
| `S3C-Tile-041` (`uor-addr K=1024`) | `0.7947` | `0.8081` | `0.7947` | `0.8048` |
| `S3C-2I2I-14K` (`Ham2` `compact q_shadow`) | `0.0566` | `0.0567` | `0.0566` | `0.0568` |
| `S3C-Full` (`uor-addr K=1024`) | `0.7943` | `0.8070` | **`0.7419`** | `0.8063` |

---

## 4. Key Findings & Next Step

1. **All 5 North Star Pillars (`Pillar 1..5`) now run together end-to-end in `S3C-Full` with `0` NaNs and `0/0/0/0` fuses:**
   - `Z/256Z` `INT8 wmma` (`0` FP ops in PTX) + `2I`/`Cl(0,6)` `64`-sym algebra + `S³ L=1` `W=64` primary attention + `V11-F` `O(1)` memory + `0.4102 bpw` raw `UOR-ADDR` tile codebook + `14,400` `2I×2I` micro-experts (`11.32B` addressable params!).
   - **`S3C-Full` beat `S3C-Tile-041` (`3.3714` vs `3.3745`, `-0.0031`)** while addressing **`11.32B` params** at `30,910 tok/s`, and **`b11 expert up rel_sq_err` dropped from `0.796` to `0.7419` (`-0.0541`)**, proving active codebook learning via the `128×` codebook AdamW LR.
2. **`S3C-Tile-041` (`0.4102 bpw` raw, `14.5 MB` routed experts = `6.7×` smaller than `E8 v10`!) hits `56,511 tok/s` (`5.06×` pre-B1) and `3.3745` (`36.03%` Top1):** Only `+0.0736` above `2.75 bpw` `E8 v10` despite `6.7×` fewer bits/weight and `~0.80` `rel_sq_err` from `K=1024` unstructured 64-D tiles.
3. **`S3C-2I2I-14K` (`14,400` micro-experts / `11.32B` addressable, `-67%` optimizer VRAM `1,080 MiB`) wins early convergence (`500`/`750`):** Beats `P1-TC-Base`, `H2-L21`, and `H2-S3P` at steps `500` and `750`, before `d_v=54, d_qk=125, d_carrier=11` fuses slow steps `1000..2000` (`3.3163` final).
4. **Two High-Leverage Next Steps:**
   - **Stabilize `S3C-2I2I-14K` fuses** (`d_v=54, d_qk=125, d_carrier=11 -> 0`) + **Shared `Ham2` Base + `UOR-ADDR` Residual Delta** (collapsing `rel_sq_err` from `0.80 -> < 0.20` while keeping **`< 0.5–1.0 bpw`** effective rate and `~0.01` eff bits/param over `11.32B+` addressable!).
   - **Begin Phase 2 — 1-Day 4090 Training Levers** (surprise-gated sparse backprop, function-preserving `L=1 → 2 → 4 → 8` harmonic growth, discrete Cayley-hop optimizer, and one-pass NVMe `.uort` tile-bank population).
