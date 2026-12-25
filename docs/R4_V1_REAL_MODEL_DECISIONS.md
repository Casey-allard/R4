# UOR-R4 v1 Real Model Decisions (`30B < 1 GB` → `500B–1T < 5 GB`)

> **Status:** Locked architectural & execution decision record (2026-12-24).
> Obeys Law 0 ([ARCHITECTURE_LOCK.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/docs/ARCHITECTURE_LOCK.md)) — pure multi-tiered spherical harmonics, `0` FP opcodes, `0` softmax, bit-exact `GPU == CPU == Browser WASM SIMD128`, `≤ 128 KiB/tok` non-cache DRAM read, and all-core `COOP/COEP` `SharedArrayBuffer` serving.
> Strictly separates **`VERIFIED`** hardware measurements from **`PLANNED`** targets/estimates.

---

## 1. Verified Baseline (`T7` / `T8` Engine Proof & 4 Intelligence Ceilings)

### `VERIFIED` Serving Proof (`c47dee997` + `029139a`)
- **Artifact:** `t7_tiled_int5.uorlh2` (`78,405,520 B` = `74.77 MiB`, live at [`caseyallard/uor-r4-t7-s3-uorlh2`](https://huggingface.co/caseyallard/uor-r4-t7-s3-uorlh2), SHA-256 `db3cbba40d84e68fa42c7edc021dbee70da11fb84d9da8c291c7b31b21611432`).
- **Arithmetic & Parity:** `fp_opcodes = 0`, zero softmax, `PARITY 0/32`, `SPEC_EQ_AR 0/64` (`GPU == CPU == Browser TS WASM SIMD128`).
- **Exact DRAM Read:** `116,375 B` (`113.65 KiB/tok` Full) / `34,050 B` (`33.25 KiB/tok` Stage 3A Fast).
- **Measured CPU-Only Speed:**
  - `wick` (Ryzen 9 9950X, `W=12`): **`5,466.5 tok/s`** (`STAGE3A_G1`, clears Law 0 `≥ 5,000 tok/s` floor), `1,719.8 tok/s` (`FULL_G1`, `W=8`).
  - Mac M1 CLI (`W=4`): **`3,165.5 tok/s`** (`STAGE3A_G1`), `1,124.9 tok/s` (`FULL_G1`).
  - Live WebStudio Browser (`029139a`, user-reported on Apple Silicon): **`700–1,000 tok/s`** (up from `~300 tok/s` before `Stage 3A Fast` + `Atomics` sleep/wake + smart `W` sizing).

### `VERIFIED` 4 Root-Cause Ceilings in `T7` / `T8`
1. **Tiny real neural weight budget (`~30 MiB`):** Out of `74.77 MiB`, `42.7 MiB` was embedding + readout — leaving only `~30 MiB` (`~3%` of `< 1 GB`) for actual neural weights.
2. **Short memory & symmetric attention:** `S3_WIN = 64`, `HD = 32` (`V11-F` `32×32` state), `χ₀..χ₈` only (no non-abelian Wigner-D `D^j_{m,m'}` directional binding), causing variable/operator confusion (`sub → a + b`).
3. **Random-init SGD via final-logit loss only:** Backpropping a single top-16 final-logit KL loss through 10–18 random layers on `200M–450M` tokens hit a ceiling (`CODE d2P=2.3539`, `PROSE d2P=3.4894`, **`pass@1=0/30`**).
4. **Zero one-pass tiling:** Teacher `30B` pretrained expert weights were never tiled into `.uort` v2 codebooks.

---

## 2. Locked `R4-v1` Architecture (`30B`-Class · `< 1 GB` · `≤ 128 KiB/tok`) [`PLANNED`]

### Key Decision 1 — Tokenizer: Keep `qwen4_prefix32k` (`32,764` Vocab)
| Criterion | Qwen4 Native (`248,044`) | `qwen4_prefix32k` (`32,764`) — **LOCKED** |
|---|---|---|
| Alignment to `Qwen4-35B-A3B` | Exact native IDs (`0.7884 BPB`) | **Exact 1:1 prefix** (`token_embd[0..32763]` & `output[0..32763]`, zero projection loss) |
| Embedding table (`D=2048`, `2P`) | `~243 MiB` (`7.6×` larger) | **`32.06 MiB`** |
| `TG0-A3 PQ` readout | `~81 MiB` (`7.6×` slower Stage-1 scan) | **`10.64 MiB`** (`32.25 KiB/tok` DRAM) |
| Tradeoff | Blows `~324 MiB` of `< 1 GB` + `7.6×` CPU scan | `~15%` more tokens on rare identifiers (`aligned=84.14%`) |

### Key Decision 2 — Compact L3-Cache-Resident Active Core (`~30.2 MiB`)
- **Width:** `D = 2048` (`512` `S³` 4-blocks = `256` `E8` 8-blocks — exact 1:1 match to `Qwen4-35B-A3B`).
- **Multi-Tiered `R4-on-R4` Depth (`8` physical blocks → `24–32` effective layers, zero extra weight bytes):**
  - `4` Lower-R4 (`Stage 3A`, token-rate) blocks with cubic surprise early-exit gate.
  - `4` Upper-R4 (`Stage 3B`, `CHUNK_S = 8`) blocks reused across `8–16` `Cl⁺(0,6)` 64-frame orthogonal gauge permutations.
- **Upgraded Pure-`S³` Attention & Memory:**
  - `S³` 9-class `χ₀..χ₈` (`L = 1 → 2 → 4 → 8 + Sobolev`) **+ Wigner-D `D^j_{m,m'}`** (directional binding).
  - **`R_ATTN = 1024`** (`16` heads × **`HD = 64`**) → `4×` larger `V11-F` **`64×64`** Q18 delta-rule associative state per head + **`S3_WIN = 128..256`** scratchpad window (`0 B` extra weight DRAM).
  - Trainable `isqrt`-renormalized `SU(2)` Lie rotor + `S¹` Kuramoto clock.
  - `MTP-4` heads retained (`SPEC_EQ_AR 0/64` verified in `TG1-C`); Engram **OFF** per Law 0.

### Key Decision 3 — Sub-1-Bit `UOR-ADDR` `.uort` v2 `2I×2I` Sparse Bank (`~679 MiB`, `30.2B` Addressable Params)
- Shared **`65,536`-entry `8×8` `INT8` canonical codebook (`4.00 MiB`, L3-resident)** with the **64-element `Cl(0,6)` symmetry group** (`3 B` per `64` weights = `0.375 bpw` raw, `~0.19 bpw` at `50%` Shared-Base + `2I`-Rotated Delta sparsity).
- `4` Upper-R4 `2I×2I` banks (`14,400` experts each, `r_e = 64`, `K = 2`, `CHUNK_S = 8`): **`337.5 MiB`** (`15.1B` params) · **`6.0 KiB/tok`** DRAM.
- `4` Lower-R4 `2I×2I` banks (`14,400` experts each, `r_e = 64`, `K = 1`, `S = 1`): **`337.5 MiB`** (`15.1B` params) · **`24.0 KiB/tok`** DRAM.

### Exact Formula Budget (`R4-v1` · `30B`-Class)

| Component | Package Size | Non-Cache DRAM Read / Tok |
|---|---:|---:|
| Embeddings (`32K × 2048`, `2P`) | `32.06 MiB` | `1.00 KiB/tok` |
| Readout (`TG0-A3 PQ B=128 K=16 M=128 + 2P`) | `10.64 MiB` | `32.25 KiB/tok` |
| Active Core (`8` phys blocks `R_ATTN=1024, S_INTER=1024` + `Cl(0,6)` + `MTP-4`) | `~30.2 MiB` | `0 KiB` *(L3-resident)* |
| `UOR-ADDR` `65,536` `8×8` Codebook (`INT8`) | `4.00 MiB` | `0 KiB` *(L3-resident)* |
| `8×` Tiled `2I×2I` `.uort` v2 Banks (`30.2B` params @ `50%` delta sparsity) | `675.0 MiB` | `30.00 KiB/tok` |
| **TOTAL (`R4-v1`)** | **`~752 MiB` (`0.73 GiB < 1.00 GiB`)** | **`63.25 KiB/tok` (`≤ 128 KiB`)** |

*(Even at `100%` dense tiles and `K=2` on Lower-R4, DRAM stays `93–123 KiB/tok ≤ 128 KiB/tok`.)*

---

## 3. Dual-Teacher One-Pass Population & Training Pipeline [`VERIFIED` Specs on `wick`]

Inspected directly from GGUF headers on `wick` (`/mnt/nvme2tb/claude/uor-native/teachers/`):

| Teacher | Verified GGUF Specs | Locked Role |
|---|---|---|
| **`Qwen4-35B-A3B`** (`UD-IQ4_XS`) | Sparse MoE · `40L` · **`d = 2048`** · `256` experts/layer (`inter = 512`) | **Structural 1:1 donor:** one-pass `.uort` v2 tiled expert bank + layer-wise hidden states + UORD top-K logits |
| **`Muse-Glimmer-1.5-30B`** (`Q4_K`, `15 GB`) | Dense 30B · `52L` · **`d = 6656`** · `FFN = 19968` · `27 MB` tokenizer | **Capability & RLVR teacher:** cannot 1:1 tile into `d=2048` without lossy projection; drives superior coding/reasoning synthetic trajectories & compiler-verified GRPO on the compact `~30 MiB` active core |

### 4-Stage Execution Ladder (Strict Gate Discipline)

| Stage | Scope | Pass / Stop Gate | `1× RTX 4090` (`wick`) Wall Clock |
|---|---|---|---|
| **Gate R1 — Decisive 1-Hr Proof** | Build one-pass `.uort` v2 tiler (`Qwen4-35B` `256` experts → `65,536`-tile `Cl(0,6)` bank) + layer-wise `S³`+Wigner-D+`V11-F 64×64` attention transfer probe | **Must** crush `T8` (`2.35 / 3.49`) AND break **`0/30` coding `pass@1`** before multi-hour scaling | `~3–4 hrs` eng + **`~1 hr` GPU** |
| **Stage R2 — Full One-Pass Tiling + Teacher Shards** | Tile all `40` layers (zero SGD) + export `50M–100M` aligned hidden-state / UORD tokens (verified rate: `3,897 tok/s` on `wick`) | Exact `.uort` v2 size `< 1 GB`, DRAM `≤ 128 KiB/tok`, `0` contamination leaks | `~30–60 min` tiling + **`~3.5–7 hrs` export** |
| **Stage R3 — Attention Transfer + Frozen-Bank KL Heal** | Freeze `~675 MiB` `.uort` v2 bank (`0` AdamW states on 30B!). Train ONLY `~30 MiB` core: Pass 2 layer-wise MSE/cos (`50M–100M` tok) → Pass 3 top-K KL (`300M–500M` tok) | Monotonic `val_nll` drop + coherent multi-turn chat | `~2–4 hrs` (P2) + **`~10–16 hrs` (P3)** |
| **Stage R4 — Muse-1.5 RLVR + Bit-Exact Export & Audit** | Compiler-verified `python3`/`rustc`/`node` GRPO via Muse 1.5 trajectories → `.uorlh2` + `.uort` v2 export → `GPU == CPU == Browser` `0` mismatch + `≥ 5,000 tok/s` CPU-only audit → HF + WebStudio | Independent `r4-verifier-auditor` `PASS` | **`~4–8 hrs`** GPU + export/audit |

**Total `1× 4090` calendar time:** **`~1 day`** to Gate R1 proof; **`~3–5 days`** end-to-end to shippable coherent `< 1 GB` 30B-class `R4-v1`.

---

## 4. Multi-GPU Scaling (`1× 4090` vs `8× 4090` vs `8× H100`) [`PLANNED` Estimates]

| Phase | `1× 4090` (`wick`, free) | `8× 4090` | `8× H100` (80 GB) | Why |
|---|---|---|---|---|
| Engineering & Gate R1 proof | `~4–5 hrs` | `~4–5 hrs` (`~1×`) | `~4–5 hrs` (`~1×`) | Bound by coding, gradchecks & debugging — GPUs don't speed up engineering |
| One-pass `.uort` v2 tiling (Stage R2a) | `~30–60 min` | `~8–12 min` (`~5×`) | `~5–8 min` (`~8×`) | Embarrassingly parallel across 40 layers (bound by NVMe read) |
| Teacher hidden/UORD export (Stage R2b, `100M` tok) | `~7 hrs` | `~55 min` (`~7.5×`) | `~20–30 min` (`~15–20×`) | Embarrassingly parallel data shards — **biggest multi-GPU win** |
| Layer-wise transfer + KL heal (Stage R3) | `~12–20 hrs` | `~2–3 hrs` (`~6.5×`) | `~1–1.5 hrs` (`~12–15×`) | Data-parallel over the tiny `~30 MiB` active core (minimal all-reduce!) |
| Muse-1.5 RLVR rollouts + GRPO (Stage R4) | `~4–8 hrs` | `~40–70 min` (`~7×`) | `~20–35 min` (`~15×`) | Parallel rollout generation + unit-test grading |
| **Total GPU compute (`R2–R4`, `100M→500M` tok)** | **`~24–36 hrs`** | **`~3.5–5 hrs`** | **`~1.5–2.5 hrs`** | **Rule: prove Gate R1 on free `wick` FIRST; rent multi-GPU only for `R2–R4` and `500B–1T`!** |

---

## 5. Horizon Roadmap to `500B–1T` Effective (`< 5 GB` · `10,000+ tok/s` Browser) [`PLANNED`]

Begins **only after** `R4-v1` (30B `< 1 GB`) achieves coherent chat, strong coding `pass@1`, and `≥ 5,000 tok/s` CPU-only serving. Same exact format — zero architecture rewrite:

1. **`.uort` v2 Scale-Out (`2I×2I` → `2I³`):** Expand product-key micro-experts from `14,400` → `1.73M` across OPFS-streamed shards (`~4.2 GB` total on disk, `< 1 GB` hot boot, `< 4 GB` active browser RAM), preserving the **same `≤ 128 KiB/tok` DRAM read** and core latency.
2. **Multi-Teacher One-Pass Population + Optional `UORPK01` Tier-A/C:** Merge `Qwen4-35B-A3B` + `Muse-Glimmer-1.5-30B` + frontier coding/math specialists via one-pass tiling (zero SGD for capacity), and attach Prime Router `UORPK01` only as a late optional exact-fact store.
3. **Activate `MTP-4` (`γ = 4..8`) Speculative Verification:** Already audited `SPEC_EQ_AR 0/64` in `TG1-C`; turns beneficial once DRAM-streaming `.uort` v2 (`~800 MiB–4.2 GB`) lets batch-4 verify amortize shard reads toward **`10,000+ tok/s`**.
4. **Phase-2 1-Day Training Levers:** `bmma` 1-bit forward / block-scaled `INT8` backward Tensor Cores, chunkwise-parallel `V11-F` scan, low-state `Q15+INT4` optimizer, and cubic surprise-gated sparse backprop.
5. **Where multi-GPU really pays off:** Multi-teacher UORD export (`~15–20×`), large `500B–1T` RLVR rollouts (`~15×`), and frozen-bank healing across billions of tokens (`~12–15×`).
