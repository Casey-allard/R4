# TG1-C (Phase C) — All-Core Pure-Integer `SharedArrayBuffer` WASM SIMD128 Engine + Bit-Exact `MTP-4` Verifier

**Status:** `VERIFIED — AUDITED PASS WITH NITS` (0 blockers; independent `r4-verifier-auditor` audit `27ce4185-414e-4353-8099-c38d3fa76154`)  
**Engine:** [`scripts/lane2/tg1b_wasm_multicore.mjs`](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/tg1b_wasm_multicore.mjs) (`16,687 B` WASM, `valid=true`, **`fp_opcodes=0`**, zero external dependencies, zero JS `BigInt` in decode loop, zero Python — Law 8)

## 3-Line North-Star Alignment Check
- **Pillars advanced:** `Pillar 1` (`Z/256Z` bit-plane `i8x16.popcnt` / `i8x16.swizzle` SIMD128), `Pillar 3` (`S³` 9-class + Kuramoto rotor), `Pillar 4` (`V11-F` `O(1)` memory + `Stage 3A/3B` `R4-on-R4`), `Pillar 5` (`2I×2I` sparse MoE), `Pillar 6` (`MTP-4` heads & pure-integer serving).
- **Classification:** `NATIVE` (100% pure-integer `.uorlh2` serving engine, Engram OFF, zero softmax/FP/dense matmul).
- **Next native step:** Wire the audited multi-core `SharedArrayBuffer` WASM engine into live WebStudio (`COOP/COEP`), then launch Phase B2 (`T9`: expand pure-`S³` sparse capacity toward `~800 MiB < 1.000 GiB` with non-abelian Wigner-D `D^j_{m,m'}` and clean coding RLVR/distillation).

---

## 1. Key Engineering Changes (`TG1-B` → `TG1-C`)
1. **Plane-inverted `AP=4` SIMD128 kernels:** `matvec_1p_batch`, `matvec_2p_batch`, and `stage2_2p_batch` load each 16-byte weight chunk once across all 4 activation planes (`4×` fewer weight loads).
2. **Inner-loop unrolling & SIMD128 vector add:** 2× unrolled `pq_scan_tiles_topm` (`32` iters × `2` vectors) and `i32x4.add` fast path in `vec_add`.
3. **Zero-idle main thread & zero-GC dispatch:** Main thread executes slice `wid=0` (`W` total threads = Main + `W-1` workers); eliminated per-call `Int32Array` allocation in `CMD_PQ_S2`.
4. **Dual-CCD barrier false-sharing fix:** Padded `OFF_DONE` completion array to 64-byte stride (`wid * 16` `Int32`), cutting barrier latency to **`0.24–1.36 us`** at `W=4..14` on Ryzen 9 9950X and **`0.25–0.26 us`** on Mac M1.
5. **Serial bottleneck elimination (branchless pure integer):**
   - Branchless `quant_act_planes` (`f8Body`): `select` clamp + arithmetic sign-mask split + branchless bit-plane packing.
   - Hoisted `i32` inner 4-MAC in `pq_lut_build_i8` (`f18`) with branchless abs/max/round/clamp.
   - Branchless `emb_gather_2p` (`f12`) and `rmsnorm_q12` (`f7`) clamp.
   - Moved `merge_heaps` (`f22`) into WASM (zero JS heap-merge overhead).
6. **100% bit-exact `MTP-4` (`γ=4`) batched speculative verifier (`--spec`):**
   - Header assertion verifying `n_mtp=3`, `mtp_r=512`, and `p === hdr.offMisc` (`off_misc - off_mtps = 1,600,512 B`).
   - Non-overlapping Batch-4 & rollback arena in `[2 MiB .. 4 MiB)` (`B4_MEM_USED=1,555,648 B` = `1519.2 KiB < 2048 KiB`).
   - Added zero-FP WASM kernels: `matvec_1p_bN` (`f23`), `matvec_2p_bN` (`f24`), `pq_scan_tiles_bN` (`f25`, streaming `2 MiB` `pqCodes` once per batch with per-token state at `hp+2080..2095`), `relu2_q12` (`f26`), `mtp_res_hc` (`f27`), and `pool_inj_nomut` (`f28`).
   - Exact `O(1)` rollback of `R_blk`, `v11S`, and ring slots `(pos0+b)&63` (`POOL` mutated only after acceptance; never crosses `CHUNK_S=16` boundary inside a batch).

---

## 2. Law 0 Budget, Integrity & Bit-Exact Parity Receipts
- **Model files (both `78,405,520 B` = `74.77 MiB = 0.0730 GiB << 1.000 GiB`, `act_planes=4`, `rms_mult=5`, Engram OFF):**
  - `t7_tiled_int5.uorlh2`: `EXACT_DRAM_FULL_B=116375` (`113.65 KiB/tok <= 128.00 KiB`) | `EXACT_DRAM_STAGE3A_FAST_B=34050` (`33.25 KiB/tok`)
  - `t6_250m_tiled_int5.uorlh2`: identical architecture & byte budget.
- **WASM verification:** `wasm_bytes=16687 valid=true fp_opcodes=0 mem_pages=1277`.
- **Table checksums (all logs):** `2i=0x036333726ab24309 cl06=0xb51522f411ed931d sig=0xe3a00017e4677529`.
- **Golden parity (`0/32` mismatches across token ID, Q12 logit, top-128 FNV-1a, `Cl⁺(0,6)` frames, `2I×2I` experts):**
  - `tg1c_t7_g1_wick.log`: `W=1,4,8,10,12,14,16` → **`0/32` at all `W`**.
  - `tg1c_t6_g1_wick.log`: `W=1,4,8,10,12,14,16` → **`0/32` at all `W`**.
  - `tg1c_t7_spec_wick.log` / `tg1c_t6_spec_wick.log`: `W=1,4,8,12,16` → **`0/32` at all `W`**.
  - `tg1c_t7_mac_m1.log`: `W=1,2,4` → **`0/32` at all `W`**.
- **Planted-defect self-test (`W=4`):**
  - `tg1c_t7_g1_wick.log`: `DEFECT_A_1P_BITFLIP` **`32/32`**, `DEFECT_B_CEFF_PERTURB` **`32/32`** → **`SELFTEST PASS`**.
  - `tg1c_t7_mac_m1.log`: `DEFECT_A_1P_BITFLIP` **`32/32`**, `DEFECT_B_CEFF_PERTURB` **`32/32`** → **`SELFTEST PASS`**.
- **`MTP-4` speculative === greedy AR (`SPEC_EQ_AR`, 64 tokens across `S3_WIN=64` & 4× `CHUNK_S=16` boundaries):**
  - `tg1c_t7_spec_wick.log` (`W=1,4,8,12,16`): `FULL` **`0/64`** (`avg_acc=1.524`, `64/42`), `STAGE3A_FAST` **`0/64`** (`avg_acc=1.306`, `64/49`).
  - `tg1c_t6_spec_wick.log` (`W=1,4,8,12,16`): `FULL` **`0/64`** (`avg_acc=2.065`, `64/31`), `STAGE3A_FAST` **`0/64`** (`avg_acc=1.391`, `64/46`).
  - `tg1c_t7_mac_m1.log` (`W=1,2,4`): `FULL` **`0/64`** (`avg_acc=1.524`, `64/42`), `STAGE3A_FAST` **`0/64`** (`avg_acc=1.306`, `64/49`).

---

## 3. Verified Single-Stream CPU-Only `γ=1` Throughput (Zero Speculation)

**Baseline `TG1-B` (from `docs/uor-r4-complete-roadmap.md`):**
- `wick` (contended `loadavg=16.35`): `TG1B_FULL = 1,322.3 tok/s` (`W=8`), `TG1B_STAGE3A_FAST = 3,683.4 tok/s` (`W=15`), `EST_80_20 = 2,571.3 tok/s`.
- Mac M1 (`W=2`): `TG1B_FULL = 623.2 tok/s`, `TG1B_STAGE3A_FAST = 1,863.3 tok/s`, `EST_80_20 = 1,332.8 tok/s`.

### `t7_tiled_int5.uorlh2` on idle `wick` (`AMD Ryzen 9 9950X 16-Core`, `steps=256, warmup=32`, `tg1c_t7_g1_wick.log`, `loadavg=1.17,1.26,3.28 → 2.03,1.44,3.33`, GPU `4 MiB`)

| W | `FULL_G1` tok/s (us) | `STAGE3A_G1` tok/s (us) | `EST_80_20` tok/s (us) | `bar_us` | `STAGE3A` breakdown (emb/bot/ro us) |
|---:|---:|---:|---:|---:|---|
| 1 | 381.7 (2620.0) | 1118.0 (894.4) | 806.7 (1239.5) | 0.00 | 2.2 / 576.2 / 315.3 |
| 4 | 1179.1 (848.1) | 3420.8 (292.3) | 2478.4 (403.5) | 0.88 | 2.4 / 176.2 / 113.6 |
| 8 | **1719.8 (581.4)** | 4929.2 (202.9) | 3589.5 (278.6) | 0.68 | 2.4 / 118.6 / 81.6 |
| 10 | 1691.5 (591.2) | 4262.3 (234.6) | 3268.7 (305.9) | 1.36 | 2.5 / 144.3 / 87.6 |
| **12** | 1655.5 (604.0) | **5466.5 (182.9)** | **3743.2 (267.2)** | 1.09 | **2.8 / 105.4 / 74.4** |
| 14 | 1582.3 (632.0) | **5439.4 (183.8)** | 3656.7 (273.5) | 1.15 | 2.9 / 105.7 / 74.9 |
| 16 | 1531.4 (653.0) | 4756.3 (210.2) | 3346.7 (298.8) | 1.19 | 2.9 / 120.2 / 86.8 |

> **Law 0 CPU-Only Floor Cleared at `γ=1` Zero Speculation:** **`5,466.5 tok/s`** (`W=12`, `+48.4%` vs `TG1-B` contended `3,683.4 tok/s`), with `5,439.4 tok/s` at `W=14`.

### `t6_250m_tiled_int5.uorlh2` on `wick` (`steps=256, warmup=32`, `tg1c_t6_g1_wick.log`, `loadavg=2.59,1.56,3.36 → 2.78,1.62,3.37`)

| W | `FULL_G1` tok/s (us) | `STAGE3A_G1` tok/s (us) | `EST_80_20` tok/s (us) | `bar_us` | `STAGE3A` breakdown (emb/bot/ro us) |
|---:|---:|---:|---:|---:|---|
| 1 | 384.3 (2602.1) | 1104.0 (905.8) | 803.2 (1245.0) | 0.00 | 2.4 / 572.9 / 329.9 |
| 4 | 1076.3 (929.1) | 3242.4 (308.4) | 2311.9 (432.5) | 1.14 | 2.5 / 187.3 / 118.3 |
| 8 | 1654.9 (604.3) | 4845.5 (206.4) | 3497.1 (286.0) | 0.67 | 2.7 / 118.2 / 85.2 |
| 10 | 1728.3 (578.6) | 5107.0 (195.8) | 3671.5 (272.4) | 0.88 | 2.7 / 112.0 / 80.8 |
| 12 | **1759.5 (568.4)** | 5206.9 (192.1) | 3740.9 (267.3) | 1.01 | 2.8 / 110.6 / 78.3 |
| **14** | 1752.5 (570.6) | **5268.2 (189.8)** | **3759.7 (266.0)** | 1.29 | **2.9 / 108.8 / 77.8** |
| 16 | 1619.5 (617.5) | 4995.9 (200.2) | 3525.8 (283.6) | 3.16 | 2.6 / 114.8 / 82.5 |

### `t7_tiled_int5.uorlh2` on Mac M1 (`Apple M1` 4P+4E, `steps=256, warmup=32`, `tg1c_t7_mac_m1.log`, `loadavg=1.92,2.23,2.42 → 1.92,2.22,2.41`)

| W | `FULL_G1` tok/s (us) | `STAGE3A_G1` tok/s (us) | `EST_80_20` tok/s (us) | `bar_us` | `STAGE3A` breakdown (emb/bot/ro us) |
|---:|---:|---:|---:|---:|---|
| 1 | 413.2 (2420.2) | 1254.5 (797.2) | 891.5 (1121.8) | 0.00 | 3.0 / 488.6 / 304.6 |
| 2 | 708.7 (1411.0) | 2083.9 (479.9) | 1501.3 (666.1) | 0.26 | 3.0 / 281.2 / 195.1 |
| **4** | **1124.9 (888.9)** | **3165.5 (315.9)** | **2322.8 (430.5)** | 0.25 | **3.1 / 177.7 / 134.8** |

> Mac M1 `W=4` speedups vs `TG1-B` best `W=2`: `FULL` **`+80.5%`** (`623.2 → 1124.9`), `STAGE3A_FAST` **`+69.9%`** (`1863.3 → 3165.5`), `EST_80_20` **`+74.3%`** (`1332.8 → 2322.8`).

---

## 4. Honest Measured `MTP-4` (`γ=4`) Speculative Results (`--spec`, `steps=128` on `wick`, `steps=256` on Mac M1)

All speculative runs matched `γ=1` greedy AR **`0/64`** across all tested `W`. Note: `VERIFY_CEILING_ACC4` measures pure 4-token batch verification (`4 / verify_4tok_us`, excluding drafting) and is NOT an end-to-end speculative tok/s claim.

| Log / Model | W | `FULL_G1` tok/s | `FULL_MTP4` tok/s (`avg_acc`, draft/verify/rb us) | `STAGE3A_G1` tok/s | `STAGE3A_MTP4` tok/s (`avg_acc`, draft/verify/rb us) | `VERIFY_CEILING_ACC4` (us/4tok) |
|---|---:|---:|---|---:|---|---|
| `tg1c_t7_spec_wick.log` | 1 | 376.5 | 164.3 (`1.707`, 1335.1/8373.8/420.2) | 1109.4 | 315.6 (`1.580`, 1332.0/3563.9/4.1) | 1122.5 (3563.5) |
| `tg1c_t7_spec_wick.log` | 4 | 1170.5 | 503.1 (`1.707`, 475.4/2672.6/155.3) | 3205.6 | 933.8 (`1.580`, 472.4/1182.0/2.6) | 3267.5 (1224.2) |
| `tg1c_t7_spec_wick.log` | 8 | 1376.5 | 755.5 (`1.707`, 331.4/1766.3/101.2) | 4427.4 | 1166.8 (`1.580`, 386.3/939.3/3.4) | 5069.0 (789.1) |
| `tg1c_t7_spec_wick.log` | 12 | 1837.6 | 840.3 (`1.707`, 286.3/1589.8/101.0) | 4858.4 | 1360.1 (`1.580`, 323.9/811.0/4.2) | 4348.9 (919.8) |
| `tg1c_t7_spec_wick.log` | 16 | 1613.5 | 721.3 (`1.707`, 341.9/1863.2/101.6) | 3396.1 | 1145.6 (`1.580`, 410.7/936.8/5.3) | 5030.2 (795.2) |
| `tg1c_t6_spec_wick.log` | 1 | 385.3 | 249.5 (`2.723`, 1330.8/8530.8/646.5) | 1102.5 | 306.9 (`1.524`, 1323.0/3551.5/3.5) | 1117.8 (3578.6) |
| `tg1c_t6_spec_wick.log` | 4 | 1132.6 | 764.2 (`2.723`, 481.2/2713.3/232.0) | 3254.7 | 877.6 (`1.524`, 476.6/1209.3/3.0) | 3321.2 (1204.4) |
| `tg1c_t6_spec_wick.log` | 8 | 1612.0 | 1132.6 (`2.723`, 326.2/1816.4/168.2) | 4390.7 | 1316.4 (`1.524`, 331.2/796.8/3.1) | 4095.8 (976.6) |
| `tg1c_t6_spec_wick.log` | 12 | 1794.3 | 1303.7 (`2.723`, 279.0/1592.1/135.6) | 4687.9 | 1485.2 (`1.524`, 289.5/706.6/4.8) | 3990.3 (1002.4) |
| `tg1c_t6_spec_wick.log` | 16 | 1492.2 | 921.0 (`2.723`, 437.1/2223.6/187.3) | 3156.3 | 1069.0 (`1.524`, 406.9/981.7/6.2) | 3882.0 (1030.4) |
| `tg1c_t7_mac_m1.log` | 4 | 1124.9 | 595.5 (`2.151`, 531.3/2806.5/218.5) | 3165.5 | 1230.1 (`2.207`, 506.1/1241.9/3.6) | 3188.0 (1254.7) |

**Engineering diagnosis (why `γ=1` currently beats `MTP-4` on this `74.77 MiB` model):**
1. **Heavy draft overhead:** Each draft round runs `3` full `MTP_A+B` projections (`MTP_R=512`, `~6M` binary params) plus `3` full `P_ro + PQ_S1 + PQ_S2` readouts (`279.0–323.9 us` on `wick W=12`, `506.1–531.3 us` on Mac M1 `W=4`) — more expensive than an entire `STAGE3A_G1` token (`182.9 us` on `wick`, `315.9 us` on M1).
2. **Compute-bound verification (L3-resident model):** On `74.77 MiB` models that fit inside Ryzen 9950X L3 cache, `matvec_1p_bN` / `pq_scan_tiles_bN` are `popcnt`/`swizzle` ALU-bound rather than DRAM-bandwidth-bound, so batch-4 verify gives `~1.0–1.15×` reuse instead of `3–4×`.
3. **Training mismatch on `STAGE3A_FAST`:** Existing `MTP-4` heads were trained on `blk[4]` (`FULL`), not `blk[0]` (`STAGE3A_FAST`), lowering `STAGE3A` `avg_acc` vs `T6 FULL` (`2.723`).
4. **Conclusion:** Serve `γ=1` as the default fast path (`5,466.5 tok/s` `STAGE3A_FAST`, `1,655.5–1,837.6 tok/s` `FULL` across the 4 `wick W=12` runs), and retain the verified-exact `MTP-4` batch-4 verifier (`--spec`) for DRAM-streaming `~800 MiB–4.5 GB` Phase B2 models and/or ultra-cheap draft heads (1-head / prompt n-gram / `Stage 3A`-trained heads).
5. **Non-blocking audit nits deferred to next script edit (preserving exact audited SHA-256 `4ec9c24e...` matching all 5 raw logs):** stale `OFF_STATE` size comment (`1,189,120 B` actual), unused `mergeSc`/`mergeTk` JS arrays, `TG1-B v2` banner label, and future-proofing `countFpOpcodes` for `0xfd 0x0c/0x0d/0x54..0x5d`.

---

## 5. Reproduction Commands
```bash
# Mac M1 (local)
node scripts/lane2/tg1b_wasm_multicore.mjs <t7_tiled_int5.uorlh2> \
  --parity <t7_golden_int5.json> --self-test --spec --workers 1,2,4 --steps 256 --warmup 32

# wick (AMD Ryzen 9 9950X 16-Core)
node /mnt/nvme2tb/claude/uor-native/runs/t7-codechat/tg1b_wasm_multicore.mjs \
  /mnt/nvme2tb/claude/uor-native/runs/t7-codechat/t7_tiled_int5.uorlh2 \
  --parity /mnt/nvme2tb/claude/uor-native/runs/t7-codechat/t7_golden_int5.json \
  --self-test --workers 1,4,8,10,12,14,16 --steps 256 --warmup 32
```

## 6. Remote Model & Script SHA-256 (`tg1c_remote_sha256.txt`)
- `tg1b_wasm_multicore.mjs`: `4ec9c24e879be77b42b0eaad1711abc8952b00831127ea7cc0158d35456eda18`
- `t7_tiled_int5.uorlh2`: `db3cbba40d84e68fa42c7edc021dbee70da11fb84d9da8c291c7b31b21611432`
- `t7_golden_int5.json`: `7406d181c3e4c968c93c77522d60d32d99edbad467cbfe45e834b942ef223e51`
- `t6_250m_tiled_int5.uorlh2`: `101f259f04553541799fe6e70589f92a6d4fc07571ee5c7e28d11a4090842bbe`
- `t6_250m_golden_int5.json`: `b22cddf7745bfa22acf3f19e6a4b6590933ee4047229e920b2495c669e2d1d3c`
