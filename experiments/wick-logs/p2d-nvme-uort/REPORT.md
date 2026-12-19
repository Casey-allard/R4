# Phase 2 / P2-D Report — All-5-Pillars `UORL v10` Export, One-Pass NVMe `.uort` Population, & Live Browser `WO-04` Bit-Exact Parity

**Status:** **`VERIFIED & PASSED`** (Independently audited by `r4-verifier-auditor`: **`VERDICT: PASS`**)
**Branch / Base Commit:** `main` (base `9109e19b5`)
**Execution Host:** `wick` (`RTX 4090`, `24,564 MiB` VRAM, NVMe SSD, `Node v22.23.4`) — GPU left idle (`0%`, `4 MiB / 24,564 MiB`).

## 3-Line North-Star Alignment Check
- **Pillars advanced:** **Pillars 1, 2, 3, 4, 5, and 6** — completes the 4th and final Phase 2 milestone (**P2-D**) on top of verified P2-A (`13defbc`), P2-B (`9abc3ae`), and P2-C (`9109e19`).
- **Mode:** **`NATIVE`** — zero floating-point ops in serving (`ALL_22_SERVING_KERNELS_ZERO_FP`), zero softmax, zero proxies; pure integer `GPU == CPU == Disk == 0-step Resume == Browser WASM SIMD128 == Scalar BigInt`.
- **Next native step:** Phase 3 (`32k–50k` vocab two-stage E8/2I CSR readout + strong-to-weak teacher logit distillation + compiler-verified RLVR + `500B–1T` addressable browser-native run inside `< 5 GB` / `≤ 1 day` on `wick`).

---

## 1. Key Deliverables Verified

1. **All-5-Pillars `UORL v10` Container (`weight_code=4`, `V10_FLAG_MOE_2I2I = 1 << 4`):**
   - Exact 3-plane `4×4 B_4` `UOR-ADDR` layout (`"uor-addr-tile4-b4-g256"`, `expert_bpw=1.125`, `group_size=256`, **`36 B/group`** = `32 B` `idx` + `2 B` `q` + `2 B` `g`).
   - Exact trailer order `[core_body][stage3b?][s3_primary?][tile4_codebooks?][moe_2i2i?]` (100% backward-compatible when flags/code 4 are OFF).
   - Pure-integer zero-FP `moe_2i2i_route_q12` router across **Rust** (`stage3c.rs`), **CUDA** (`moe_2i2i_route_q12_kernel`), **TypeScript BigInt** (`uorlV10E8.ts`), and **hand-assembled WASM** (`uorlWasmSimd128Full.ts`).
   - Locked table checksums verified identically across Rust, CUDA, and TypeScript:
     - `B4_TABLES_FNV1A64 = 0x2328c7354f4e4285`
     - `B4_TABLES_FNV1A32 = 0x93c9ad25`
     - `MOE_QUATS_Q15_FNV1A32 = 0x3926a7ed`
2. **One-Pass `O(1)`-RAM Streaming NVMe `.uort` Populator (`p2d_nvme_bank.rs` & `--populate-uort`):**
   - Streams `UORT v2` (`40 B` LE header + `B_4` codebooks + `36 B/group` planes + incremental `32 B` SHA-256) and WebStudio-compatible `UORT v1` (`8×8` canonical tile bank) directly to NVMe in `O(1)` RAM (`72.2 MiB` peak RSS).
   - Verified in WebStudio's `OpfsChunkPager` (`src/engine/uorAddrCodebook.ts`) with full SHA-256 and tamper checks.
3. **Hand-Assembled Pure-Integer WASM Serving (`src/engine/uorlWasmSimd128Full.ts`):**
   - Added `FN_TILE4_MATVEC_ACC` and `FN_MOE_2I2I_STEP` (zero floats) matching scalar `BigInt` and CUDA/Rust bit-for-bit across `Tile4`, `MoE 2I×2I (240 experts)`, `S³ Primary L=8`, and `V11-F mode 10`.

---

## 2. Build, PTX Zero-FP, & Verification Gates (`wick`)

- `nvcc -cubin -O3 --use_fast_math --ptxas-options=-v -arch=sm_89`: **`0` warnings, `0` bytes stack frame, `0` spills** across all entry functions.
- `cargo build --release -p uor-r4-cuda-train` & `contract-ref`: **`0` warnings**.
- `cargo test -p uor-r4-core`: **`126 passed; 0 failed; 0 ignored`** (`0` warnings).
- `tsc --noEmit`: **`0` errors**; `vite build`: **`PASS` (`696ms`)**; Python self-test: **`PASS`**.
- Targeted TS suite (`uorlV10E8.test.ts`, `uorLutLoader.test.ts`, `uorlContract.test.ts`, `uorAddrCodebook.test.ts`): **`39 pass / 0 fail / 1 skip`** (optional `UOR_CONTRACT_MODEL` env hook).

| Gate | Log | Result |
|---|---|---|
| `--verify-p2d` | [verify-p2d.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/verify-p2d.log) | **`ALL CHECKS PASSED`** (`ROUTE-Q12` `0` mismatches, **`ALL_22_SERVING_KERNELS_ZERO_FP`**, `ROUNDTRIP-ALL5` `0xab59a9d3ed0c2a05`, `NVME-UORT` v1+v2+tamper) |
| `--verify-p2c` | [verify-p2c.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/verify-p2c.log) | **`ALL CHECKS PASSED`** |
| `--verify-p2b` | [verify-p2b.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/verify-p2b.log) | **`ALL CHECKS PASSED`** |
| `--verify-p2a` | [verify-p2a.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/verify-p2a.log) | **`ALL CHECKS PASSED`** |
| `--verify-stage3c` | [verify-stage3c.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/verify-stage3c.log) | **`ALL CHECKS PASSED`** |
| `--verify-stage2b-ham` | [verify-stage2b-ham.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/verify-stage2b-ham.log) | **`ALL CHECKS PASSED`** |
| `--verify-p13-native` | [verify-p13-native.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/verify-p13-native.log) | **`ALL CHECKS PASSED`** |
| `r1-zero` (`E8 v10` 0-step resume) | [r1-zero.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/r1-zero.log) | **`PASS`** (`parity=0xbee16f5a6dd04a4d`, `val_nll=2.3175`, `104,501,248` B) |

---

## 3. All-5-Pillars Export (`P2D-S3C-Full-P2ABC.uor-lut`) & `0`-Step Resume

Trained `2,000` steps on `clean_direct` with ALL 5 Pillars (`weight_code=7` `4×4 B_4`, `2I×2I` `14,400` micro-experts = **`11.32B` addressable**, `S³ Primary L=1→2→4→8`, `V11-F mode 10`) stacked with **P2-A/B/C** (`452.8 MiB` opt VRAM = **`4.77×`** cut vs FP32 AdamW). See [P2D-S3C-Full-P2ABC.tail.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/P2D-S3C-Full-P2ABC.tail.log) *(tail-30 excerpt of `wick`'s `241,572 B` full log)* and [resume0.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/resume0.log).

- **File size:** **`35,606,528` B (`33.96 MiB`)** — **`2.94×` smaller** than `E8 v10` (`104.50 MB`) and **`2.26×` smaller** than `Ham2` (`80.37 MB`).
- **SHA-256:** `a3be14d2ebd14f095187eda4a72fb3e7bdfd082d65727ac59b198e5b011cdbfe`
- **Speed & Stability:** **`69,490 train tok/s`** (`176.83 ms/step`, `353.7s`), `train 8.4393 → 3.1500`, `val 8.4392 → 3.5155` (`est_BPB=2.731`, `Serve_Top1=34.07%`), **`0` NaN**, **`0/0/0/0` fuses**, `overflow_groups=0`, `0` deq-vs-plane mismatches.
- **Bit-exact parity:** `GPU == CPU == Disk Reload == 0-step Resume == Browser WASM SIMD128 == Scalar BigInt` = **`0x64f407199d1e7482`**.
- **Honest Caveat (Resume `val_nll`):** `resume0.log` reports `val_nll=3.5167` vs `3.5155` (`+0.0012`) because training/eval uses FP32 router weights (`w_r1/w_r2/b1/b2`), export quantizes them to pure-integer `Q12` (`round(v * 4096)`) for zero-FP serving (`0x64f407199d1e7482`), and `--resume` reloads those `Q12` values as `v / 4096.0`.

---

## 4. Live `wick` `WO-04` Parity & WASM Decode Speed ([wo04-live-wick.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/wo04-live-wick.log))

`wo04-live-wick.log` SHA-256: `c2a5df3d5c148b1c1311943d8f0164f51d36c16267ac8340864e00b009c7d624`

| Artifact | Size | Parity / Checksum | `WO-04` Prompts | WASM Decode | Scalar `BigInt` | Speedup | Planted Defects |
|---|---:|---|---:|---:|---:|---:|---:|
| `P2C-H2-Chunk-LowOpt.uor-lut` (`Ham2 + S³ L=8 + mode 10`) | `80,367,616 B` | **`0x24442ac4e482d409`** exact | **`5/5`** char+tok | **`438.05 tok/s`** | `42.28 tok/s` | **`10.36×`** | **`2/2`** caught (`@33793`, `tok+1`) |
| `P2D-S3C-Full-P2ABC.uor-lut` (**ALL 5 Pillars**, `11.32B` addr) | `35,606,528 B` | **`0x64f407199d1e7482`** exact | **`5/5`** char+tok | **`53.93 tok/s`** | `9.59 tok/s` | **`5.62×`** | **`2/2`** caught (`@7565144`, `tok+1`) |
| `p2d-domain0.uort` (`UORT v1`, `8×8`) | `212,050 B` | `OpfsChunkPager` + `SHA-256` OK | — | `3,072` tiles (`8.6250 bpw`)* | — | — | **`1/1`** tamper caught |
| `domain_000.uort` (`UORT v2`, `4×4 B_4`) | `26,554,440 B` | `OpfsChunkPager` + `SHA-256` OK | — | `nb=12 d=512 inter=64 k=32 ne=240` | — | — | **`1/1`** tamper caught |

*\*Honest Caveat (`UORT v1` vs `v2`):** `p2d-domain0.uort` (`UORT v1`) encodes a single un-deduplicated dense `8×8` matrix (`dedupRatio=1.00×`, `effBpw=8.6250`) to prove WebStudio `UORT v1` container compatibility, whereas `nvme-bank-10d/` (`UORT v2`, `4×4 B_4` + `2I×2I`) achieves **`0.018759` effective bpw** across `113.25B` addressable params.*

---

## 5. One-Pass NVMe `.uort` Population Benchmark ([populate_uort.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/populate_uort.log) & [manifest.uort-bank.json](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/manifest.uort-bank.json))

| Metric | Measured (`10` Domains) | Projected `500B` | Projected `1T` |
|---|---:|---:|---:|
| **Domains** | `10 / 10` SHA-256 verified | `45` | `89` |
| **Addressable Params** | **`113,246,208,000` (`113.25B`)** | `~509.6B` | `~1.01T` |
| **Total Disk Size** | **`265,544,400 B` (`253.24 MiB`)** | **`1.11 GiB`** | **`2.20 GiB`** |
| **Effective bpw** | **`0.018759`** | `0.018759` | `0.018759` |
| **Write Wall Time / Rate** | **`0.8716s` (`290.5 MB/s`)** *(total proc `1.63s`)* | `~3.9s` | `~7.8s` |
| **Peak RSS** | **`73,892 KB` (`72.2 MiB`)** (`O(1)` streaming) | `~72 MiB` | `~72 MiB` |

*(Note: Projections scale the measured `O(1)`-RAM single-pass NVMe `UORT v2` writer throughput and per-domain shard size; real frontier intelligence quality at `500B–1T` requires Phase 3's `32k–50k` vocab, teacher distillation, and compiler-verified RLVR.)*
