# `.uor-lut` v10: E8 routed experts (draft for Studio review)

Status: **draft, nothing implemented.** Written 13 Dec 2026 from the code on R4 main `5a61ae6`. The routed-expert weight code is E8 two-level share-half, picked on the Rule 4 bake-off: val NLL 3.3410 against 3.3863 for the v19 2-bit Hopf LUT code at step 1000 (`experiments/wick-logs/bakeoff/`). The 7,000-step stability run with the carrier fix (`runs/stab7k`) decides whether v10 is frozen. Sections 1–7 are normative. §8 lists trainer changes required before any v10 export; §9–10 are not normative. A fresh-context review against the code found 3 gaps that could make implementations produce different bits (an undefined sentinel, out-of-range indexes, no reader-side scale limit), a divide-by-zero in R1, and wording errors; all are fixed in this draft.

Sources read for this draft:
- `uor-r4-native/crates/uor-r4-cuda-train/cuda/weight_codes_ste.cuh`: `e8_find_nearest_root`, `e8_decode_root_float`, `e8_ste_quantize_group64`.
- `uor-r4-core/src/model.rs`: `UorlV2Header`, the v8 tensor order, `matvec_int4_relu_q6`, `matvec_uint4_accum`.
- `gate1.rs`: the parity probe.

## 1. What changes and what does not

- **Unchanged from v8:** every tensor except the routed experts keeps the v8 Hopf LUT bit-plane format (`pos_bits`, `neg_bits`, `row_scale_q15`) or its v8 i16 layout. That covers the embedding, conv, rotor, SH, `w_sh_out`, router bias, `w_attn_q/k/v`, `w_gate`, the shared expert, `ro_proj`, `vocab_rows` and `vocab_bias`. The forward of all of these is unchanged.
- **Changed:**
  - `experts_up[e]` (rows `expert_inter`, cols `d_model`) and `experts_down[e]` (rows `d_model`, cols `expert_inter`) of every block move out of the block records into one E8 expert section (§4).
  - Their forward is the integer rule in §5.
- **Required shapes:** `d_model % 64 == 0` and `expert_inter % 64 == 0`. The 6m tier has 512 and 192.

## 2. File layout

| Offset | Size | Content |
|---|---|---|
| 0 | 64 | v8 `UorlV2Header`, unchanged field for field, with `version = 10`. v8 loaders reject the file on the version check. |
| 64 | 64 | v10 extension header (§3) |
| 128 | `manifest_bytes` | Provenance manifest, UTF-8 JSON (§6) |
| … | `tokenizer_bytes` | Optional embedded tokenizer JSON (§6); 0 bytes if absent |
| pad to 4096 | | Zero bytes |
| `body_offset` | `body_bytes` | The v8 body in v8 order, with the `experts_up`/`experts_down` loop of each block left out |
| pad to 4096 | | Zero bytes |
| `expert_offset` | `expert_bytes` | E8 expert section (§4) |

All integers are little-endian. Readers must reject a file whose offsets are not 4096-aligned, overlap, or run past the end.

## 3. v10 extension header (64 bytes at offset 64)

| Bytes | Type | Field | Value / meaning |
|---|---|---|---|
| 0..4 | u32 | `ext_bytes` | 64 |
| 4..8 | u32 | `weight_code` | 1 = E8 two-level share-half, group 64. No other value is defined. |
| 8..12 | u32 | `group_size` | 64 |
| 12..16 | u32 | `gscale_shift` | 17 (§5.2). Readers reject any other value. |
| 16..20 | u32 | `flags` | bit 0 `trained`, bit 1 `tokenizer_embedded`, bit 7 `mem_mode` recorded, bits 8..15 `mem_mode`; other bits 0 |
| 20..24 | u32 | `val_nll_x10000` | Best validation NLL × 10,000, rounded; 0 if untrained |
| 24..28 | u32 | `manifest_bytes` | |
| 28..32 | u32 | `tokenizer_bytes` | 0 if absent |
| 32..40 | u64 | `body_offset` | |
| 40..48 | u64 | `body_bytes` | |
| 48..56 | u64 | `expert_offset` | |
| 56..64 | u64 | `expert_bytes` | |

The v8 header fields `train_steps` and `val_bpb_x1000` keep their meaning. `parity_checksum` is the 32-token probe of §7, started from seed **`0x554F_524C_000A_0000`**.

## 4. E8 expert section

### 4.1 Groups and blocks

A matrix row is cut along its columns, the contraction dimension, into groups of 64. Group `g` of row `r` covers columns `64g .. 64g+63`, and block `k` (0..7) of that group covers columns `64g+8k .. 64g+8k+7`. Each group stores:

| Item | Bits | Meaning |
|---|---|---|
| `idx1[8]` | 8 × 8 | Level-1 root index per block, 0..240 |
| `idx2[8]` | 8 × 8 | Level-2 root index per block, 0..240 |
| `q1[8]` | 8 × 4 | Block gain, 0..15 |
| `G` | 16 | Group scale, u16, at most 32,767 |

That is 176 bits per 64 weights, exactly **2.75 bpw**.

**Canonical form (writers must emit it; readers must reject anything else):**
- every index byte is ≤ 240;
- if `q1[k] = 0` or `idx1[k] = 240`, then `q1[k] = 0`, `idx1[k] = 240` and `idx2[k] = 240` (a zero block has exactly one encoding);
- `G ≤ 32,767`; `G = 0` **if and only if** all 8 blocks of the group are zero blocks. An all-zero group therefore has one encoding (`G = 0`, every block zero), and readers reject `G > 0` with 8 zero blocks as well as `G = 0` with any nonzero block;
- all padding bytes are zero.

With these rules every implementation decodes a block from the §5.2 formula alone. No implementation special-cases the sentinel, and no table read goes out of bounds.

### 4.2 Planes

The section has three planes in this order: I, then Q, then G. Each plane starts on a 4096-byte boundary measured from the file start, with zero padding between planes. The next plane starts at `align4096(end of previous plane)`, where `align4096(x) = (x + 4095) & ~4095`. A plane that already ends on a boundary therefore gets 0 pad bytes, not 4096. For the 6m tier, I is 70,778,880 B (17,280 pages), Q is 17,694,720 B (4,320 pages) and G is 8,847,360 B (2,160 pages), all with 0 pad bytes. The same rule applies to every "pad to 4096" in §2. Inside a plane, matrices come in v8 order:
- for block `0..num_blocks`
  - for expert `0..num_experts`
    - `up`, then `down`.

Within each matrix the order is row-major, then group.

| Plane | Bytes per group | Layout of one group |
|---|---|---|
| I | 16 | `idx1[0..8]`, then `idx2[0..8]`: one 16-byte v128 tile |
| Q | 4 | Byte `k>>1` holds `q1[k]`, low nibble for even `k` |
| G | 2 | `G` as u16 LE |

`expert_bytes` = `22 × total_groups` + the two inter-plane pads (each `align4096(x) − x`). It does not include padding after the G plane. The file ends at `expert_offset + expert_bytes`, and readers reject trailing bytes. With the plane base 16-aligned, every I tile is 16-byte aligned. Q and G entries are naturally aligned. WASM `v128.load` treats alignment as a hint, so loads that span groups are legal.

## 5. The code and the integer forward

### 5.1 Canonical E8 roots

Roots are stored doubled, as integers: `R[i] = 2·root_i`, with entries in {−2, −1, 0, 1, 2}.

- **Index 0..111, type A** (±1, ±1, 0⁶):
  - The pair `(i, j)` with `i < j` comes in lexicographic order: `pair = Σ_{a<i}(7−a) + (j−i−1)`.
  - `idx = 4·pair + s`, where bit 1 of `s` means coordinate `i` is negative and bit 0 means coordinate `j` is negative.
  - `R[idx][i] = ±2`, `R[idx][j] = ±2`, every other entry 0.
- **Index 112..239, type B** (±½)⁸ with an even number of minus signs:
  - `m = idx − 112` (7 bits). Coordinate `k` (0..6) is −1 if bit `k` of `m` is set, else +1.
  - Coordinate 7 is −1 if `popcount(m)` is odd.
- **Index 240** is the zero sentinel: `R[240] = 0`. Level 1 uses it for a zero block (§4.1). Level 2 uses it whenever no second root is applied, including when the share-half test rejects it (§8, R1).
- **Encoder tie rules** (from `e8_find_nearest_root`): type A wins when `dot_a ≥ dot_b`. The top-2 search keeps the lower coordinate index on equal magnitudes. For type B with an odd count of negatives, the sign of the smallest-magnitude coordinate (lowest index on ties) is flipped. The decoder does not depend on these rules. Two encoders that break ties differently still produce valid files, but different files.

This matches `e8_encode_type_a` and `e8_decode_root_float` in `weight_codes_ste.cuh` exactly. The table is 241 × 8 i8 = 1,928 bytes and is built in code, not stored in the file.

### 5.2 The integer weight

For block `k` of a group, the weight on column `c = 64g + 8k + j` is defined through an integer:

```
v[j] = 2·R[idx1[k]][j] + R[idx2[k]][j]   (v ∈ [−6, 6])
W̃[c] = q1[k] · v[j]                      (W̃ ∈ [−90, 90], fits i8)
w[c]  = G · W̃[c] · 2^−19                 (real value; never computed in serving)
```

Here `2^−19` = `2^−gscale_shift` (scale) × `1/4` (doubled roots, and share-half's `g2 = g1/2`). In the STE's own terms this is `w = g1·r1 + (g1/2)·r2` with `g1 = q1·G·2^−17`.

### 5.3 Forward (normative, the same on CUDA, Rust and WASM)

Inputs are unchanged from v8:
- **up:** `a[c]`, the signed INT4 value of the three activation bit-planes, `Σ_p 2^p (pos_p − neg_p)` ∈ [−7, 7];
- **down:** `h[c]`, the 3-bit hidden magnitude `min(7, (hv·3+128)>>8)` ∈ [0, 7].

```
D_g  = Σ_{c in group g} x[c] · W̃[c]     i32, exact; |D_g| ≤ 64·7·90 = 40,320
acc  = Σ_g G_g · D_g                     i64, exact
up:    hidden[r] = acc > 0 ? min(acc >> 16, 4096) : 0
down:  scaled = acc >> 18;  out[i] += (scaled · w_q15) >> 15      (i64 product, as v8)
```

`>>` is an arithmetic shift, which is floor for negative values, as in v8. The two shifts come from v8's units: `up = floor(8·Σ a·w)` and `down = floor(2·Σ h·w)`, with `w = G·W̃·2^−19`. Everything downstream of `hidden` and `out` is v8: the uint4 bit-plane encode, `res_lim`, and the carrier clamp.

**Why this is bit-exact everywhere:** every operation before the final shift is exact integer arithmetic, and integer addition is associative. Any order of summation, whether warp reduction, SIMD lanes or a scalar loop, gives identical bits. The only things to pin are the shift amounts and the i64 width of `acc`.
- **Per-group product:** `G ≤ 32,767` is reader-enforced (§4.1). So `|G·D_g| ≤ 32,767·40,320 ≈ 1.32·10⁹ < 2³¹`, and each product fits i32.
- **Sum:** `|acc| ≤ (cols/64)·1.32·10⁹`, which is already 1.06·10¹⁰ for the 6m up matrix (8 groups). `acc` is therefore i64 in every implementation.

### 5.4 Why `gscale_shift = 17` is safe

- **Max weight:** the trainer clamps each shadow weight to `|w| ≤ max_w = min(4, max_row_scale/256)` (`uor_r4_gate1.cu` ~2585). It passes `max_row_scale` = 256 for up and 192 for down (`gate1.rs:2297–2298`), so `max_w` is 1.0 and 0.75. A tier that raised `max_row_scale` above 256 would break this bound. The exporter check and the reader limit below catch that case; they do not silently overflow.
- **Max block gain:** the least-squares gain onto a root (`‖r‖² = 2`) is `dot/2`. For type B, `dot = ½·Σ|w| ≤ 4·max_w`, so the gain is at most `2·max_w`. Type A's bound is smaller.
- **Max scale:** `g_scale = max_gain/15 ≤ 2/15`, so `G = round(g_scale·2^17) ≤ 17,476` < 32,767.
- **Precision:** for the gains seen in the 6m runs (`g_scale` about 0.005–0.03), `G` is about 650–3,900. One step of G is then at most 1/650 ≈ 0.15% of g_scale, and the rounding error at most half that (≈ 0.077%). Both are far below the 4-bit block-gain step of 1/15.
- **Exporter check:** the exporter must fail, not saturate, if any `G` > 32,767.

## 6. Provenance

- **`flags.trained`** is 1 only when the file was written by the trainer from trained weights, with `train_steps > 0` and `val_nll_x10000 > 0`. Deterministic or random-init packages use 0. Studio shows "untrained" for 0.
- **Manifest** (UTF-8 JSON, keys in this order, no trailing whitespace):

```json
{"format":"uorl","version":10,"trained":true,"steps":7000,"val_nll":2.7012,"val_bpb":2.0213,
 "weight_code":"e8-2level-sharehalf-g64","expert_bpw":2.75,"other_tensors":"uorl-v8-hopf-lut",
 "trainer":"uor-r4-cuda-train","trainer_commit":"<40-hex>","run":"stab7k","data":"clean_direct",
 "tokenizer_sha256":"<64-hex of the tokenizer JSON bytes>","created_utc":"2026-12-13T23:59:59Z"}
```

  The numbers above are placeholders.
- **Number format:** integers have no decimal point. `val_nll` is written with exactly 4 decimals and must equal `val_nll_x10000/10000`. `val_bpb` is written with exactly 4 decimals. `expert_bpw` is written as `2.75`. There are no exponents.
- **Consistency rules:**
  - `steps` must equal the header's `train_steps`.
  - `round(val_nll·10000)` must equal `val_nll_x10000` in the extension header.
  - `round(val_bpb·1000)` must equal the v8 header's `val_bpb_x1000`.
  - `trained` must equal `flags.trained`.
  - A loader that finds a mismatch rejects the file.
- **`mem_mode` (flags bits 7..15):** the memory mode the file was trained with (9 = V11-E, 10 = V11-F). Writers always set bit 7. A file with bit 7 clear predates it: its mode is unknown, bits 8..15 must be 0, and the reader must be told the mode. A reader rejects a mode it does not know, a mode that does not fit the stored tensors, and a caller mode that differs from the recorded one. Modes 7 to 10 have the same tensor shapes, so nothing else in the file tells them apart. `stamp_mem_mode` (an example in `uor-r4-core`) records the mode in an old file: it changes bytes 80 and 81 only.
- **Embedded tokenizer (optional):** with `flags.tokenizer_embedded`, the `tokenizer_bytes` after the manifest are the exact `tokenizer.json`. Its sha256 must equal `tokenizer_sha256`.
- **`tokenizer_sha256` is required for every trained file** (`flags.trained = 1`), whether or not the tokenizer is embedded. With `flags.tokenizer_embedded = 0`, Studio uses it to verify an externally loaded `tokenizer.json`, and rejects a tokenizer whose sha256 does not match.

## 7. Parity probe

Same procedure as v8 (`gate1.rs` `verify_full_model_gpu_cpu_parity`): the 32-token probe, with `checksum = checksum·6364136223846793005 + pred` (wrapping) starting from `0x554F_524C_000A_0000`. The v8 seed is hard-coded at two sites in `gate1.rs` (~1269 in the parity check and ~3533 in the disk re-check); a v10 path must change both. A v10 file is valid only if all three agree with `parity_checksum`: the trainer's GPU forward, the Rust CPU forward on the file just written, and the Studio WASM forward. That also requires the 48-token Studio check and WO-04 5/5.

## 8. Trainer changes needed before any v10 export (not optional)

The bake-off arms (`--weight-code e8`) cannot be exported as they are.

- **R1, quantizer.** In `e8_ste_quantize_group64`, compute `G = (int)lrintf(g_scale·131072.0f)` first, with round-half-to-even (`lrintf` under the default rounding mode); any non-CUDA exporter must round the same way. **If `G == 0`, every block of the group is a zero block** (`q1 = 0`, `idx1 = idx2 = 240`). This avoids dividing by `g_scale' = 0`. Then use `g_scale' = G/131072` for `q1 = clamp(lrintf(raw_g1/g_scale'), 0, 15)` and for the share-half test `dot2·g2 − g2² > 0` with `g2 = q1·g_scale'/2`. When that test fails, `idx2 = 240`.
  - **Per-block canonicalization:** when `G > 0` and a block rounds to `q1[k] == 0`, that block is written as `idx1[k] = 240, idx2[k] = 240` (§4.1). If every block of the group rounds to 0, the group is written with `G = 0`, which keeps the `G = 0` iff all-zero rule.
  - **Scale guard:** during training the kernel clamps `G ≤ 32,767` and counts every group whose raw `G` exceeded it. The exporter fails if that count is nonzero (§5.4). Under the current `max_row_scale` (256 up, 192 down), raw `G ≤ 17,476`, so the count should stay 0.
  - The dequantized weight is then `G·W̃·2^−19`, which is exact in f32: `|G·W̃| ≤ 32,767·90 ≈ 2.95·10⁶ < 2^24`.
  - **Where it lands:** a new `e8_ste_quantize_group64_v10` helper, leaving `e8_ste_quantize_group64` (the bake-off and stab7k quantizer) byte-unchanged so those runs stay reproducible. Changing `weight_codes_ste.cuh` is Studio's call. It is Studio's file and is copied unchanged into the trainer.
- **R2, forward.** `h4_routed_experts_fwd_deq_kernel` today sums `a·w` in f32 and takes `floor(acc·8)`, which can differ by 1 from §5.3 at a floor boundary. For train = serve parity it must use §5.3: an i32 dot per group and an i64 cross-group sum with the shifts. The backward can stay f32, since it is training-only (D97).
- **R3, export and parity.** The code arms skip export and parity today, on purpose. v10 needs a writer for §2–§6 and the three-way parity of §7.

## 9. Gates before v10 is frozen (each must be able to fail)

| Gate | Check | Planted defect that must fail it |
|---|---|---|
| V1 | `stab7k` (carrier fix + E8, 7,000 steps). (a) no collapse through step 7,000, per-block carrier gain ≤ 1.0, experts healthy, no ±4 runaway; (b) val keeps improving below v19's 2.7897. **Result (13 Dec):** (b) passes, at 2.5437. (a) fails: there was no collapse and experts stayed healthy, but the gain rose 1.002 → 1.040 and the ±4 fuse hits rose 0 → ~1,000 per step. See `experiments/wick-logs/stab7k/README.md`. | n/a (training result) |
| V2 | Decode: the Rust decode of every group, `G·W̃·2^−19`, equals the trainer's f32 deq buffer bit for bit | Change one `idx2` in the file |
| V3 | Round trip: load, then write, gives byte-identical output | Flip one Q nibble order |
| V4 | Three-way parity (§7), plus the 48-token Studio check and WO-04 5/5 | Use `>> 17` for up |
| V5 | Size: `expert_bytes` = `22 × groups` + pads | n/a |
| V6 | Integer-sum order independence: WASM SIMD (i32x4.dot_i16x8_s) equals the scalar Rust loop on every expert of the checkpoint | Accumulate `acc` in i32 |
| V7 | Canonical-form reader checks (§4.1) | A file with `idx1 = 240, q1 = 5, idx2 = 0`, one with an index byte of 241, and one with `G = 40,000` must each be rejected |
| V8 | R1 zero-scale group | A group with `max_g = 1e-6` must encode as 8 zero blocks, with no NaN or garbage |

## 10. Notes for Studio

- **Size against v8.** E8 costs more bits per expert weight than v8: 2.75 bpw against v8's 2 bit-planes plus an i16 row scale, about 2.06 bpw averaged over the 512-column up and 192-column down matrices. For the 6m tier, the expert section grows from 72.8 MB to 97.3 MB (283,115,520 weights), so the whole file grows by about 31%, from 79.9 MB to about 104.4 MB. The bake-off bought 0.045 NLL for that. It is 8.3% smaller than the Hopf 2I alternative (3.00 bpw).
- **WASM decode, suggested and not normative.** Per block:
  - load 8 bytes of `R[idx1]` and 8 of `R[idx2]` from the 1,928-byte table;
  - compute `v = 2·r1 + r2` with `i8x16.add`;
  - widen to i16x8 and multiply by the splatted `q1`;
  - `i32x4.dot_i16x8_s` with the i16 activations.
  
  That is 8 dots per group; then multiply `G·D_g` in i64. Only the top-2 experts are decoded per token per block, so decoding on the fly costs little. Expanding all W̃ to i8 at load time would cost about 283 MB for the 6m tier.
- **Open choices, each with a recommendation:**
  - **Fixed `gscale_shift = 17` or a per-tensor shift:** fixed. It needs no global reduction in the trainer, and §5.4 proves the bound.
  - **Planes across the whole section, or per matrix:** whole section. It saves about 9% padding against 4096-aligning each matrix.
  - **The other 3% of weights:** stay on the v8 Hopf LUT, as Studio asked. The all-E8 check waits for the `stab7k` result.

### Studio review (13 Dec 2026)

Studio reviewed this spec line by line against `uorLutLoader.ts`, `geometricWeightCodes.ts` and `weight_codes_ste.cuh`. The verdict was "approved to freeze once stab7k clears V1", with four edits, now folded in:
- the §4.1 `G = 0` if-and-only-if rule;
- the §8 R1 per-block canonicalization, scale guard and `_v10` helper;
- the §4.2 `align4096` rule;
- the §6 `val_bpb` consistency rule and the required `tokenizer_sha256`.

Studio's decisions on the open choices: the +31% size trade-off is accepted (about 344 MB at 1B MoE parameters); `gscale_shift = 17` is fixed; I/Q/G planes are aligned to 4096 over the whole section; the other 3% of weights stay on v8 Hopf LUT.

