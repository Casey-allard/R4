# Gate 2C Report — `Cl(0,6)` Isolation & Shuffled-$B_8$ Equal-Compute Null Control

**Date:** 2026-12-24  
**Host:** `wick` (`RTX 4090` 24 GB SM 8.9; CPU: `AMD Ryzen 9 9950X 16-Core Processor`, 32 threads, `loadavg=2.03,1.96,2.00 → 2.59,2.07,2.04`)  
**Trainer Commit:** `02950bff871e3f24dab6caf866637e943665c0d4` (`origin/main` + `--stage3b-cl06-null shuf` in `main.rs`/`gate1.rs`)  
**Preset:** `--uorlh-canonical` (pure multi-tiered `S³ ≅ SU(2)` `L=1→2→4→8 + Sobolev` + `Stage 3B (1,6,1)@8` + `SO(2) 2I×2I` + `Tile4 B₄` + `V11-F` + `CSR2` + `MTP-4`, **Engram OFF**, **Wigner-D OFF**)  
**Budget:** `3,000` steps × `batch=16 × seq=256` = **`12.29M` tokens** (`5,559,092` train / `617,676` strictly held-out val; zero overlap; Qwen4 top-32k `UORD v1`, `alpha=0.500`, `temp=1.00`, `lr=0.0008`, `clip_norm=1.0`).

---

## 3-Line North-Star Alignment Check (Law 6)

- **Pillars:** Pillars 2/4 (`Cl(0,6)` 64-frame orthogonal gauge around Upper-R4 `Stage 3B` blocks `1..6`).
- **Classification:** **`NATIVE`** (`2C-1`) vs **equal-parameter, equal-compute $B_8 \setminus \mathrm{Cl}^+(0,6)$ signed-permutation null (`2C-2`, seed `0x434C_3036_5348_5546`)** with identity at frame `0`, `31` distinct non-involution inverse pairs `(g, g⁻¹)`, and `1` involution outside `Cl+(0,6)`.
- **Next Native Step:** Move past `12.29M`-token micro-ablations to the **`50M–200M` token scaling probe** (`13–52 min` on `wick`) under `--uorlh-canonical --stage3b-layout 1,6,1 --stage3b-stride 8 --stage3b-cl06` (and compare 24-block capacity / one-pass tiling).

---

## 1. Complete Gate 2A + 2B + 2C Comparison Table (`3,000` steps, `12.29M` tok)

| Arm | `val_nll` | Δ vs `SH-2` | `est_BPB` | `Serve_Top1` | `MTP-TF` (`tok/cyc`) | `MTP-AR` (`tok/cyc`) | Train `tok/s` (`wall`) | `uniq_frames` / `frame_ent` | `avg_bi_uniq` / `collapsed` | `pass@1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SH-2` (Gate 2A, 9-class) | `5.7585` | — | `2.185` | `20.70%` | `20.42%` (`1.123`) | `1.538` | `64,584` (`190.3s`) | — | `0.319` / `5/5` | `0/30` |
| `2B-1` (`+Wigner-D`) | `5.7518` | `-0.0067` | `2.182` | `20.75%` | `20.42%` (`1.120`) | `1.233` | `64,468` (`190.6s`) | — | `0.328` / `5/5` | `0/30` |
| `2B-2` (`+Wigner-D + Cl(0,6)`) | **`5.6785`** | **`-0.0800`** | **`2.154`** | **`21.42%`** | `20.71%` (`1.126`) | `1.378` | `66,588` (`184.5s`) | `17/64` / `0.4650` | `0.234` / `4/5` | `0/30` |
| `2B-3` (`perm + fixed`) | `5.7505` | `-0.0080` | `2.182` | `20.76%` | `20.50%` (`1.116`) | `1.439` | `64,611` (`190.2s`) | `1/64` / `0.0000` | `0.328` / `5/5` | `0/30` |
| **`2C-1` (`Cl(0,6)`-only)** | **`5.6811`** | **`-0.0774`** | **`2.155`** | **`21.42%`** | **`20.89%` (`1.129`)** | `1.369` | **`66,895` (`183.7s`)** | `25/64` / `0.5183` | `0.247` / `5/5` | `0/30` |
| **`2C-2` (`B_8 \ Cl+(0,6)` shuf)** | `5.6826` | `-0.0759` | `2.156` | `21.39%` | `20.53%` (`1.127`) | `1.365` | `66,820` (`183.9s`) | `24/64` / `0.6176` | `0.128` / `5/5` | `0/30` |

### Key Raw Diagnostics at `step=3000`
- **`2C-1` (`56,266,752 B`):** `grad_cl06_frame=3.416e-4`, `w_cl06_rms=0.18555`, `frame_ent=0.5183`, `uniq_frames=25/64` (`33/64` at step 1000), `overflow_groups=0`, `GPU==CPU==disk parity=0xdab768edf0d21068`, `MTP-AR 192/192 exact (84 cycles)`, `nzCl=1013/1024`.
- **`2C-2` (`56,266,752 B`):** `grad_cl06_frame=4.518e-4`, `w_cl06_rms=0.20997`, `frame_ent=0.6176`, `uniq_frames=24/64` (`31/64` at step 1000), `overflow_groups=0`, `GPU==CPU==disk parity=0x49856a0859a949c9` (`[STAGE3B-CL06-NULL] parity check uses canonical Cl06Group`), `MTP-AR 192/192 exact (85 cycles)` *(note: `run_eval_mtp` reloads `.uor-lut` from disk with `null_mode = 0`, so `2C-2`'s `MTP-EVAL TF`/`AR` also used canonical `Cl06Group` — see caveat #4 below)*.

### Honest Scientific Findings (Anti-Proxy, Law 1)
1. **Orthogonal signed-permutation frame conjugation (`T_f · UpperR4 · T_f⁻¹`) is a large, real win:** Both `2C-1` (`-0.0774 NLL`) and `2C-2` (`-0.0759 NLL`) crushed `SH-2` (`5.7585`) and `2B-3` (`fixed` frame 0: `5.7505`) with zero extra non-cache DRAM bytes/tok and faster training (`~66.9k` vs `~64.6k tok/s`).
2. **Subgroup specificity (`Cl+(0,6)` vs random $B_8 \setminus \mathrm{Cl}^+(0,6)$) is small at `12.29M` tokens:** `2C-1` edged out `2C-2` by **`-0.0015 NLL`** (`5.6811` vs `5.6826`), `+0.03%` `Serve_Top1`, `+0.36%` `MTP-TF`, lower entropy (`0.5183` vs `0.6176`), lower weight RMS (`0.18555` vs `0.20997`), and higher `avg_bi_uniq` (`0.247` vs `0.128` — *note caveated below*). Thus almost all of the `-0.0774 NLL` gain comes from **content-routed orthogonal conjugation around Upper-R4**, not from the specific `Cl+(0,6)` subgroup structure alone at `12.29M` tok. (`Cl+(0,6)` remains preferred because it is a closed 64-element group, enabling exact 64-frame weight/tile sharing later.)
3. **Wigner-D residual on top of `Cl(0,6)`:** `2B-2 - 2C-1 = -0.0026 NLL` (`5.6785` vs `5.6811`), consistent with `2B-1 - SH-2 = -0.0067 NLL`. No North Star pillar is falsified (Law 1).
4. **Honest caveat on `2C-2` post-export evals (`eval_2c2_cl06_shuf.log` and `MTP-EVAL`):** Because `.uor-lut` stores only `w_frame_q8` (not the shuffled `B_8` table), both TS/WASM `eval_uorlh_gate1.mjs` AND `run_eval_mtp` (which reloads `.uor-lut` from disk with `null_mode = 0` inside `build_v10_forward_kernels`) evaluated `2c2_cl06_shuf.uor-lut` under canonical `Cl06Group`. All core training/val metrics (`val_nll=5.6826`, `Serve_Top1=21.39%`, `tok/s`, `uniq_frames`, `frame_ent`, `grad_cl06_frame`) ran strictly on live `null=shuf` tables.
5. **Honest capability gap:** All arms remain **`pass@1=0/30`**, `collapsed=4/5..5/5`, and `+1.246 NLL` above Bigram (`4.435`) at 6M-active / `12.29M` tokens.

---

## 2. Multi-Core CPU WASM SIMD128 & Live `WO-04` Parity (`2c1_cl06_only.uor-lut`)

From `cpu_2c1_cl06_only.log` (`gen_tokens=64`) and `wo04_live_2c1.log`:

| Path | `W` | `exact` | `tok/s` | `dram_B` / tok | `fp_core` / `fp_bar` | `≤ 128 KiB` (`131,072 B`) |
|---|---:|---:|---:|---:|---:|---:|
| `FULL` (8 blk) | `1` / `2` / `4` / `8` | `true` | `1,763.48` / `2,724.72` / `2,894.42` / `3,333.57` | `317,952 B` | `0` / `0` | No |
| **`FAST_S1_CSR2`** | **`1` / `2` / `4` / `8`** | *(`true`)* | **`5,307.40` / `7,877.03` / `8,087.72` / `10,422.82`** | **`124,416 B`** | *(`0` / `0`)* | **Yes** |

- *(Parenthesized `true`/`0/0` on `FAST_S1_CSR2` rows come from `FULL` rows using the same shared WASM modules.)*
- `l2L3HotCoreBytes = 3,406,344 B` (`+2,112 B` vs `SH-2` `3,404,232 B`, `wignerDGroupTableBytes = 0`).
- **Live `2c1_cl06_only.uor-lut` (`wo04_live_2c1.log`):** `wignerD: false, stage3bCl06: true, nzCl: 1013/1024`, **`10/10` unit tests PASS (`0` skipped)**, **`eq_js_wasm: true`**, **`mc_eq_wasm: { W1: true, W4: true, W8: true }`** on 24 decoded tokens after 16-token prompt; Rust `GPU==CPU==disk parity=0xdab768edf0d21068`.

---

- **Independent Audit Verdict:** **`PASS WITH NITS`** (0 blockers; verified `6/6` `sha256.txt`, verbatim raw-log match, equal-compute `B_8\Cl+(0,6)` math, `10/10` live `wo04_live_2c1.log` tests, zero `.py` files; Nit #1 on `run_eval_mtp` canonical reload fixed above).

## 3. Archived Log Checksums (`sha256.txt`)

```
71c2f6bc0e366473735c41b43777fd091f475d5b1820b45ace7c7f39997ade4a  2c1_cl06_only.log
dd0006d86814002e9492fbfeb0a626dbdecf84df41b074c69a4ca35628347a85  2c2_cl06_shuf.log
9190d8639d75eedd56d08f1c23646e234f411fe9a509f43cde7c274bdfea7f1b  cpu_2c1_cl06_only.log
c6960f4b0461999c69e41b8c3e8267a8ad2c08b8edac500efbf37e27e98edb57  eval_2c1_cl06_only.log
e41460af75cd2bd8f7e77256ae1f1d8e77e790e2567db77fa59b7a095021df7e  eval_2c2_cl06_shuf.log
bb8d0e582c8c2192c4412a657ed6b9eb0f7dcb17a8f95f988d26219f1eac386a  wo04_live_2c1.log
```

All 6/6 SHA-256 digests verified locally on Mac (`shasum -a 256 -c sha256.txt`).
