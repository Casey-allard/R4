# UOR-R4 V11 → Stage 2 Engineering Backlog & Decision Spec

**Status as of 2026-12-15 (PRs #16–#19 open on `Casey-allard/R4`)**
- **V11-A..D:** All passed & signed off (`V11-D` 16/64 recall val `0.9156`, `L=16 +99.2`, `L=64 +96.9`, prose `2.8082`, `0/0` fuses, bit-exact `GPU == CPU == disk`, Clifford store OFF).
- **V11-E (`mem_mode = 9`, PR #19):** Cubic rational write gate $\beta_{\text{L3}}(z) = \tfrac{1}{2}\left(\tfrac{128}{128+|z|}\right)^3$ (for $z<0$, mirrored for $z>0$) + Q10 multi-scale head decay `[512, 704, 832, 928, 976, 1008, 1020, 1023]`, $d_k = 16$, tied $Q=K$, Q18 `hmem`.
  - Prose 2k val: **`2.7931`** (`−0.1036` below baseline `2.8967`, zero added parameters, zero softmax/exp/sigmoid).
  - Multi-lag interleaved 4k (`6×2048`): `L=128 +68.0`, `L=256 +44.5`, `L=512 +13.3` (`h7` `beta_q8 = 27/8`, `L=512` erase `0.370`, `0/0` fuses).
  - Active job on `wick`: **V11-E 10k** (`recall-interleaved-16-512`, `--batch 6 --seq-len 2048`, `--steps 20000 --stop-at-step 10000 --eval-every 250`).

---

## 1. Saved GPU Accelerator: `(batch, num_heads)` CUDA Grid Parallelization

**Why (2.5×–4× long-context speedup, zero math change):**
- Currently in `uor_r4_gate1.cu`, `hopf_qkn_seq_fwd_body` and `hopf_qkn_seq_bwd_body` launch with `grid = (B, 1, 1)` and `block = (d_model, 1, 1)` (`512` threads). At `--batch 6 --seq-len 2048`, only **6 CUDA blocks** are active on a 128-SM RTX 4090 (~95% of SMs sit idle).
- **Zero cross-head dependency:** Inside both kernels, every head `h` owns completely disjoint channels (`dim = h * d_head + c`), disjoint `k_in`/`q_in` (`[h*DK..(h+1)*DK]`), disjoint `hmem`, disjoint `w_conv[dim]`/`w_sh_out[dim]`/`carriers[dim]`, and disjoint `grad_w_conv[dim]`/`grad_w_sh_out[dim]`/`d_k_out`/`d_q_out`/`d_v_out` outputs.

**Exact Kernel & Launcher Spec:**
1. Launch `grid = (B, num_heads, 1)` (`48` blocks at `6×2048`, `192` blocks at `24×512`) and `block = (d_head, 1, 1)` (`64` threads = `2` warps per block).
2. Inside the kernel:
   - `int b = blockIdx.x;`
   - `int h = blockIdx.y;`
   - `int c = threadIdx.x;` (`0..d_head-1`, early return if `b >= B || h >= num_heads || c >= d_head`)
   - `int dim = h * d_head + c;`
   - Shrink shared memory **8×** per block (`sh_k[DK]`, `sh_q[DK]`, `sh_dq[2*DK]`, `sh_dk[2*DK]`, `sh_gq[DK]`, `sh_gk[DK]`, `sh_gt[DK]`, `sh_pend[DK]`, `sh_db[2]`), and index shared arrays with `c` (`0 <= c < DK`) instead of global `total_modes` (`dim < DK`).
   - Loop warps in backward over `warps_per_head = d_head >> 5` (`2` warps instead of `16` warps).
3. **Mandatory Verification Before Using:**
   - Dedicated single-variable commit & gate run:
     - G1: All 48 legacy v10 kernels untouched; `--fwd-check` 50 repeats `0` diffs across `24×512`, `12×1024`, `6×2048`.
     - G2: Bit-exact `GPU == CPU == disk` parity across modes 1–9 matching PR #19 hashes.
     - G3: `--grad-check-paired` identical to pre-refactor clean run.
     - G4: 60-step timing check confirming `6×2048` 4k projected time drops from `67.6 min` toward `≤ 30 min` (10k `≤ 75 min`) at unchanged VRAM `≤ 21504 MiB`.

---

## 2. Decision Branch A — If `V11-E 10k` Reaches `L=512 ≥ +50` (Lock V11 & Enter Stage 2 Hopf Geometry)

1. **Confirm Matched 10k Control:** Verify the conditional `V11-D 10k` control (`>= +40` trigger already armed in `v11e10k.sh`).
2. **Freeze Official UORL v11 Container & Merge:**
   - Serialize `mem_mode` explicitly in the `.uor-lut` header/extension header so checkpoints are self-describing (eliminate filename/manifest heuristics).
   - Merge stacked PRs `#16` → `#17` → `#18` → `#19`.
   - Run `node --test src/engine/uorlContract.test.ts` with `UOR_CONTRACT_MODEL` pointing at a real V11 `.uor-lut` checkpoint to verify bit-exact Train == Serve == Browser parity.
3. **Mixed-Curriculum Check (`90%` Prose + `10%` Interleaved Recall):**
   - Validate that a single model trained on `90% clean_direct + 10% recall-interleaved-16-512` retains sub-`2.79` prose NLL AND `>= 90%` pure-neural associative recall across `L=16..512` (since prose-only training does not open the write gate on long lags).
4. **Stage 2 — Genuine Hopf Geometry (strictly one causal variable per run, on the `(B, num_heads)` accelerator):**
   - **2A (Positional Geometry):** Unfreeze & renormalize `w_rotor` as a trainable 4-D `SU(2)` holonomy (`q_t = norm(q_{t-1} * dq_t)`), stopping the frozen random walk drift. Ablate against frozen `w_rotor` and RoPE.
   - **2B (Pre-registered `hopf-retained-fibre-test` #2825):** 30 `S²` base points × 4 `S¹` fibre phases vs base-only vs permuted-fibre at equal active bytes.
   - **2C (2I Scoring + Stage 3 Hyperspheres-as-Experts MoE):** Test 2I 9-class `SU(2)` character LUT scoring (L1-resident ~14 KB LUT) and differentiable `S³` / 2I (30 base × 4 fibre) + nested `E8 = H4 + phi*H4` expert routing gated by the Charter-legal `L3` cubic rational gate, ablated against v8 dense `w_gate` and random partition.

---

## 3. Decision Branch B — If `V11-E 10k` Plateaus Below `L=512 +50` (V11-F Surprise-Conditioned Write Gate)

**Why V11-E might stall below `+50` even at 10k steps:**
- Currently $z = w_\beta \cdot x_{\text{norm}}$ must predict whether a token is a fact *before* reading the prediction error $\text{err}_c = v_{0,c} - (\hat{k}_t \cdot \text{dm}_c)$.
- On random-KV recall (or surprising prose entities), `x_norm` alone looks nearly indistinguishable between a filler token and a key-value token at write time (`k_hat[t-1]`), forcing `h7` to stay conservatively closed (`beta_fact = 27`, `beta_fill = 8`).

**Exact Charter-Legal V11-F Design (`mem_mode = 10`, `--mem-mode v11f`):**
- **Surprise Signal (pure integer, zero exp/sigmoid/sqrt):**
  Inside the memory kernel after computing $\text{err}_c \in [-2048, 2048]$ for each head `h` (using head-level warp reduction over $c \in [0, d_{\text{head}})$):
  $$\text{err\_mag}_h = \frac{1}{d_{\text{head}}} \sum_{c=0}^{d_{\text{head}}-1} |\text{err}_c| \quad (\text{exact right-shift } \gg 6 \text{ for } d_{\text{head}} = 64)$$
  Shift the cubic gate input linearly with surprise (one learned scalar/vector bias already in `w_attn_q`, or 1 learned scale `alpha_err` per head, initialized to open on surprise):
  $$z_{\text{eff}} = z_{\text{proj}} + \text{clamp}\!\left(\text{err\_mag}_h - \tau_h, -256, 256\right)$$
  (Note: because $\text{err}_c$ uses `k_hat[t-1]` and `dm`, wait — **check causality cleanly:** at step `t`, `beta` scales the write `beta * k_hat[t-1] * err`. Conditioning `z_eff` on head-mean `|err_c|` directly measures how predictable the current value is from existing memory — if memory already knows it or it matches an already-learned subspace, `|err|` is small; when a brand-new associative binding arrives, `|err|` spikes cleanly and opens the gate for that head!)
- **Execution Order:**
  1. Ship the `(B, num_heads)` CUDA grid speedup FIRST (cuts 10k wait time from ~3.2 hours to ~1 hour).
  2. Inspect V11-E 10k's `h7` `beta_fact` vs `beta_fill`:
     - If `beta_fact` stayed `< 50` (gate failed to open on facts): run **V11-F (`z_eff` surprise-conditioned gate)**.
     - If `beta_fact >= 80` and `beta_fill <= 10` yet `L=512` still saturates due to capacity across 5 interleaved lags: widen `d_k` from `16 → 32` (`4×` base state = 64 KB/block, still fits well under 21 GB VRAM).
