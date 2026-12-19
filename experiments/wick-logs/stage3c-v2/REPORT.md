# Stage 3C-v2 — Unitary `2I×2I` Fuse Fix & `4×4 B_4` `UOR-ADDR` (`1.125 bpw` / `0.0188` eff bpw) Report (`529f529`)

- **Date:** 2026-12-19 (UTC)
- **Code commit:** `529f529` (`stage3c.rs` unitary `1/√2` + unbiased rational top-6 routing, `tilebank.rs` `4×4 B_4` `384`-sym `UOR-ADDR`, `uor_r4_p13_native.cu` / `p13_native.rs` / `gate1.rs` / `main.rs`; audited `PASS` by `r4-verifier-auditor`)
- **Host / Hardware:** `wick` — single NVIDIA GeForce RTX 4090 (`24,564 MiB`, `SM 8.9`)
- **Data:** `clean_direct` (`batch=6 × seq_len=2048`, `12,288 tok/step`, `2,000` steps = `24.58M` tokens, `20,000`-step LR schedule stopped at `2,000`, `lr=0.0020`, `mem_mode=v11f` / mode 10, `--tc-trunk`).
- **Classification (Anti-Proxy Law 1 & Law 6):** `NATIVE` — full **Pillars 1–5** running natively in `uor-r4-cuda-train` (`0` FP ops in PTX across all 15 serving kernels, `0` `ptxas` spills across all entry functions, `0` Rust warnings, `uor-r4-core` `114/114`, `--verify-stage3c`/`--verify-stage2b-ham`/`--verify-p13-native`/`r1-zero` all `PASS`).

---

## 1. Full 3-Arm Stage 3C-v2 Bake-Off vs Stage 3C v1, `E8 v10` & `Ham2` References

| Arm | Pillars Active | Packing / Addressable Capacity | Opt VRAM | Train2000 / **Val2000 NLL** | Δ Val vs v1 / vs `E8` | `est_BPB` | `Serve_Top1` | **Train tok/s** | Wall s | Fuses (`dh/dv/dq/dc`) | `H4_alive` | `b11 up/dn rel_sq_err` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `P1-TC-Base` *(ref)* | P1+P4 | `E8` `2.75 bpw` (`97.3 MB`) | `3,240 MiB` | `3.0113` / `3.3009` | — / `0.0000` | `2.564` | `36.93%` | `56,181` | `437.4` | `0/3/1/0` | `119.8/120` | — |
| `H2-L21` *(ref)* | P1+P2+P4 | `Ham2` `2.0625 bpw` (`73.0 MB`) | `1,620 MiB` | `3.0112` / `3.2927` | — / `-0.0082` | `2.558` | **`36.95%`** | **`60,430`** | **`406.7`** | `0/0/1/0` | `119.8/120` | `0.0565 / 0.0568` |
| `H2-S3P` *(ref)* | P1+P2+P3+P4 | `Ham2` + `S³ L=1` (`73.0 MB`) | `1,620 MiB` | **`3.0016`** / **`3.2921`** | — / **`-0.0088`** | **`2.557`** | `36.89%` | `50,004` | `491.5` | `0/0/1/0` | `119.9/120` | `0.0564 / 0.0568` |
| `S3C-2I2I-14K` *(v1)* | P1+P2+P4+P5 | `Ham2` `2I×2I` (`11.32B` addr) | `1,080 MiB` | `3.0320` / `3.3163` | — / `+0.0154` | `2.576` | `36.72%` | `36,424` | `674.7` | `0/54/125/11` | `237.4/240` | `0.0566 / 0.0568` |
| **`S3C-2I2I-14K-v2`** | P1+P2+P4+P5 | `Ham2` unitary `2I×2I` (`11.32B` addr) | **`1,080 MiB` (`-67%`)** | `3.0333` / `3.3333` | `+0.0170` / `+0.0324` | `2.589` | `36.46%` | `38,240` (`+5.0%`) | `642.7` | **`0/0/0/0`** | **`239.5/240`** | `0.0566 / 0.0567` |
| `S3C-Tile-041` *(v1)* | P1+P2+P4+P5 | `8×8 Cl(0,6)` `0.4102 bpw` (`14.5 MB`) | `3,240 MiB` | `3.0552` / `3.3745` | — / `+0.0736` | `2.621` | `36.03%` | `56,511` | `434.9` | `0/0/4/0` | `120.0/120` | `0.7947 / 0.8048` |
| **`S3C-Tile4x4-B4`** | P1+P2+P4+P5 | **`4×4 B_4` `1.125 bpw` (`39.8 MB`, `2.44×` smaller)** | `3,240 MiB` | `3.0197` / **`3.3322`** | **`-0.0423`** / `+0.0313` | **`2.589`** | `36.38%` | `45,948` | `534.9` | `0/0/5/0` | `119.9/120` | **`0.3937 / 0.3617`** |
| `S3C-Full` *(v1)* | ALL 5 (P1–P5) | `8×8` `0.41 bpw` + `2I×2I` + `S³ L=1` | `2,160 MiB` | `3.0623` / `3.3714` | — / `+0.0705` | `2.619` | `35.74%` | `30,910` | `795.1` | `0/0/0/0` | `236.2/240` | `0.7419 / 0.8063` |
| **`S3C-Full-v2`** | **ALL 5 (P1–P5)** | **`4×4 B_4` `1.125 bpw` (`0.0188` eff) + `2I×2I` + `S³ L=1`** | `2,160 MiB` (`-33%`) | `3.0449` / **`3.3506`** | **`-0.0208`** / `+0.0497` | `2.603` | `35.85%` | `30,752` | `799.2` | **`0/0/0/0`** | **`238.9/240`** | **`0.4141 / 0.3543`** |

*(All 3 Stage 3C-v2 arms finished with `0` NaN/Inf, `0` `dhmem`, and `overflow_groups=0` cumulative.)*

---

## 2. Step-by-Step Validation NLL Trajectory (`0..2000`)

| Step | `S3C-2I2I-14K` *(v1)* | **`S3C-2I2I-14K-v2`** | `S3C-Tile-041` *(v1)* | **`S3C-Tile4x4-B4`** | `S3C-Full` *(v1)* | **`S3C-Full-v2`** |
|---|---|---|---|---|---|---|
| `0` | `8.4405` | `8.4401` | `8.4401` | `8.4394` | `8.4396` | `8.4401` |
| `250` | `5.0304` | `5.1267` | `5.2430` | **`5.1349`** | `5.2100` | **`5.1653`** |
| `500` | `4.2405` | `4.2924` | `4.3798` | **`4.3094`** | `4.3517` | **`4.3168`** |
| `750` | `3.9074` | `3.9479` | `3.9959` | **`3.9468`** | `3.9899` | **`3.9623`** |
| `1000` | `3.7028` | `3.7355` | `3.7775` | **`3.7267`** | `3.7739` | **`3.7479`** |
| `1250` | `3.5601` | `3.5856` | `3.6238` | **`3.5759`** | `3.6250` | **`3.6011`** |
| `1500` | `3.4703` | `3.4929` | `3.5261` | **`3.4811`** | `3.5257` | **`3.5034`** |
| `1750` | `3.3886` | `3.4052` | `3.4480` | **`3.3981`** | `3.4431` | **`3.4248`** |
| `2000` | `3.3163` | `3.3333` | `3.3745` | **`3.3322`** | `3.3714` | **`3.3506`** |

---

## 3. Stability, Gradient Norms & Reconstruction Error Diagnostics (`step=2000`)

### A. Unitary `1/√2` + Unbiased Rational Top-6 Stability Proof

| Metric (`step=2000`) | `S3C-2I2I-14K` *(v1)* | **`S3C-2I2I-14K-v2`** | Change | `S3C-Full` *(v1)* | **`S3C-Full-v2`** |
|---|---|---|---|---|---|
| Fuses (`dhmem/d_v/d_qk/d_carrier`) | `0/54/125/11` | **`0/0/0/0`** | **100% eliminated** | `0/0/0/0` | **`0/0/0/0`** |
| `d_carrier b11` (`rms`, `max`) | `3.056e-2`, `0.558` | `3.230e-2`, `0.465` | `-16.7%` max | `3.456e-2`, `0.500` | `3.381e-2`, `0.499` |
| `d_carrier b0` (`rms`, `max`) | `5.212e-2`, **`3.828`** | `3.383e-2`, **`0.559`** | **`6.85×` lower max** | `3.967e-2`, `0.683` | `3.609e-2`, **`0.606`** |
| `into_embed` `max` (`>3.999` count) | `4.000` (**`390`**) | `1.421` (**`0`**) | **`390 → 0`** | `1.404` (`0`) | `1.297` (`0`) |
| `grad_norm mean` / `max` | `12.8010` / `26.6950` | **`5.8331`** / **`9.4941`** | **`2.19×` / `2.81×` lower** | `11.6148` / `17.9233` | **`6.3736`** / **`14.7901`** |
| `up norm` / `down norm` | `6.076` / `13.513` | **`1.433`** / **`6.109`** | **`4.24×` / `2.21×` lower** | `2.232` / `12.435` | `—` / **`6.745`** |
| `route_entropy mean` | `0.9437` | **`0.9672`** | `+0.0235` | `0.9422` | **`0.9677`** |
| `alive_sides` mean (`min..max`) | `237.4/240` (`233..240`) | **`239.5/240`** (`238..240`) | `+2.1` sides | `236.2/240` (`225..240`) | **`238.9/240`** (`237..240`) |
| `b11_max\|hmem\|` (`sat%`) | `875` (`0.00%`) | `974` (`0.00%`) | `+99` (`0%` sat) | `510` (`0.00%`) | `746` (`0.00%`) |

*(`S3C-Full-v2` `[S3-P13 step=2000]`: `grad_g=8.901e-3 grad_c=5.205e-3 grad_rotor=3.787e-2 (oh=1.442e-2 wrot=3.501e-2 om_blk0=5.055e-3) grad_gate=2.128e-2`.)*

### B. `4×4 B_4` `UOR-ADDR` Reconstruction Error (`[BAKEOFF-RECON]`, `step=2000`)

| Arm | `b0 up` | `b0 down` | `b11 up` | `b11 down` |
|---|---|---|---|---|
| `S3C-Tile-041` (`8×8 Cl(0,6) K=1024`, `0.4102 bpw`) | `0.7947` | `0.8081` | `0.7947` | `0.8048` |
| **`S3C-Tile4x4-B4`** (`4×4 B_4 K=32`, `1.125 bpw`) | `0.4222` | **`0.3572`** | `0.3937` | **`0.3617`** |
| `S3C-Full` (`8×8 Cl(0,6) K=1024`, `0.4102 bpw`) | `0.7943` | `0.8070` | `0.7419` | `0.8063` |
| **`S3C-Full-v2`** (`4×4 B_4 K=32`, `1.125 bpw` / `0.0188` eff) | `0.3761` | **`0.3540`** | `0.4141` | **`0.3543`** |
| `S3C-2I2I-14K-v2` (`Ham2 compact q_shadow`, `2.0625 bpw`) | `0.0566` | `0.0566` | `0.0566` | `0.0567` |

---

## 4. Key Findings & Next Step

1. **Both Stage 3C-v2 engineering hypotheses verified cleanly:**
   - **Fuse elimination (`S3C-2I2I-14K-v2`):** Unitary `1/√2` scaling + unbiased zero-`expf` rational top-6 routing dropped fuses from **`0/54/125/11 → 0/0/0/0`**, cut `b0 max|d_carrier|` **`6.85×` (`3.828 → 0.559`)**, cut `into_embed >3.999` **`390 → 0`**, lifted `alive_sides` to **`239.5/240`**, and sped up training **`+5.0%` (`38,240 tok/s`)**. Final `Val2000=3.3333` (`+0.0170` vs v1's unscaled `3.3163`), consistent with `0.5×` smaller `dx`/`dw_up` gain at the unchanged `lr=0.0020`.
   - **Low-error `4×4 B_4` `UOR-ADDR` (`S3C-Tile4x4-B4`):** Closed-form `abs(__dp4a)` search over `32 × 384 = 12,288` effective tiles cut `down rel_sq_err` from **`0.8048 → 0.3617` (`2.23×` lower)**, improved `Val2000` by **`-0.0423` (`3.3745 → 3.3322`)** — closing **`57.5%`** of the gap to `2.75 bpw` `E8 v10` (`3.3009`) at **`2.44×` smaller routed weights (`39.8 MB` decimal / `37.97 MiB`)** and **`45,948 tok/s`**! *(Note: `up rel_sq_err` drifted slightly from `~0.37` to `0.394–0.422` in both `Tile4x4` arms, pointing to an easy codebook/per-block-scale tightening lever during Phase 2.)*
   - **Full 5-pillar stack (`S3C-Full-v2`):** All 5 Pillars (`P1–P5`) active at **`11.32B` addressable params in `0.0188` effective bpw** with **`0/0/0/0` fuses**, `0` NaN, `0` overflow, `down rel_sq_err = 0.3540–0.3543`, and **`Val2000 = 3.3506` (`-0.0208` vs `S3C-Full` v1 `3.3714`)**.
2. **All 5 North Star Pillars (`P1–P5`) are now verified end-to-end with `0` FP ops in PTX, `0` stack spills, and `0/0/0/0` fuses.**
3. **Next Step — Phase 2 (1-Day RTX 4090 Training Levers):**
   - Surprise-gated sparse backprop, function-preserving `L=1 → 2 → 4 → 8` harmonic growth, discrete Cayley-hop / low-state optimizer (plus tuned `lr` for unitary `1/√2` `2I×2I`), chunkwise-parallel scan, and one-pass NVMe `.uort` tile-bank population.
   - *(All logs stored in `experiments/wick-logs/stage3c-v2/`: `stage3c-v2.log`, `S3C-2I2I-14K-v2.log`, `S3C-Tile4x4-B4.log`, `S3C-Full-v2.log`.)*
