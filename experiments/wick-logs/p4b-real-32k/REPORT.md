# Milestone `P4-B` Report — Real `32,768`-Vocab Prose+Code Corpus & Frontier `32k` Training

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 6** (real `32,768`-vocab two-stage `256`-cell CSR readout + `UORD v1` strong-to-weak teacher distillation) alongside **Pillars 1–5** (All-5-Pillars `tile4` `B_4`, `2I×2I` `11.32B` addressable MoE, `S³` `L=1→2→4→8` Sobolev harmonic growth, `V11-F` 2-pass exact chunkwise scan, `Q15/INT4` low-state optimizer, `γ=4` MTP).
- **Line 2 (Fidelity):** **`NATIVE`** — real `32,768`-vocab byte-level BPE tokenizer and real `1.077B`-token prose + multi-language code (`Python`, `Rust`, `JS/TS`) corpus (zero `synth:32768` proxy), real GPU training, real held-out CSR recall, real completions, and live `WO-04` `GPU == CPU == Disk == Browser WASM SIMD128` parity.
- **Line 3 (Next native step):** **`P4-C`** — replay-anchored multi-language compiler-verified RLVR (`python3`, `rustc`, `node`) on `P4B-All5-32K-MTP4-CSR.uor-lut`.

---

## 1. Real `32,768`-Vocab Corpus & Tokenizer (`corpus32k/`)

Built by [build_corpus32k.py](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4b-real-32k/build_corpus32k.py) on `wick:/mnt/nvme2tb/claude/uor-native/data/corpus32k/` (`seed=202604`, `code_repeat=3`, RLVR files excluded):

- **Sources:** `447,928` `gemma4` docs + `6,607` local `Python`/`Rust`/`JS`/`TS` docs (`train_docs=513,537`, `val_docs=1,164`).
- **Tokens:** **`1,077,373,961` total** (`1,075,115,950` train, `958,465,720` active; **`2,258,011` strictly disjoint whole-doc val**, `1,981,185` active). Trainer `--val-tokens 2000000` sits strictly inside the `2,258,011` disjoint val tail (zero train/val overlap).
- **Compression:** `bytes_per_token=3.6469` (`3,929,088,344` raw bytes).
- **Train Language Mix:** `prose=836,662,810 (77.82%)`, `code_py=155,286,534 (14.44%)`, `code_js=42,765,801 (3.98%)`, `code_rs=40,400,805 (3.76%)`.
- **Artifacts (exact SHA-256):**
  - `train.tokens.u16`: `2,154,747,986 B` | `sha256=bba2eb43dd2a739f8813e2c850449dafbeb11bf2b1090f01d1e9e7ce21b7269e`
  - `train.mask.u8`: `1,077,374,025 B` | `sha256=2aed1622ce7d8c3922901f2accef82496651003d5324016f86faf51eb6adee67`
  - `tokenizer32k.json`: `2,316,530 B` | `sha256=caae9928d2fe46fdbc048a4e145e28f25f1989d90de51c28c75a96036db59e05` (TypeScript `ByteLevelBpeTokenizer` round-trip verified)
  - `manifest.txt`: `727 B` | `sha256=edb0aa4091db8d8e1e560ab3cdcacb78220825db09fac8edaab71f1dd3556eb6`

---

## 2. Models & `UORD v1` Distillation Receipt

| Artifact | Size | Weight Code | Steps / Tokens | Train Speed | Peak/Opt Mem | Val NLL | `est_BPB` | `Serve_Top1` | Parity |
|---|---:|---|---:|---:|---|---:|---:|---:|---|
| `P4B-Teacher-Ham2-32K.uor-lut` | `111,677,440 B` (`106.5 MiB`) | `ham2` | `6,000` (`73.73M` tok) | `55,509 tok/s` (`1,328.2s`) | `339.4 MiB` low-state (`4.77×`) | `4.3731` | `2.0444` | `30.58%` | `0xaef120736901b387` |
| **`P4B-All5-32K-MTP4-CSR.uor-lut`** | **`67,166,208 B` (`64.1 MiB`, `1.66×` smaller)** | **`tile4` (`B_4`, `0.0187` eff bpw)** | **`8,000` (`98.30M` tok)** | **`22,838 tok/s` (`4,304.5s`)** | **`452.8 MiB` low-state (`4.77×`)** | **`4.2620`** | **`1.9925`** | **`31.19%`** | **`0x49172b5d7c4c122a`** |

- **`P4B-Teacher-Ham2-32K.uor-lut`**: `sha256=8303416b64bf9c67132ac169bb4ddbee4f7952b9afaef405120f42c1cc76ad01`, `trainer_commit=7bf76f1dfd93c712b3226ab2b5099e2f4f296373`, `mem_mode=10`, `s3_primary(W=64,L=8,k=1024)`, `H4_alive=120.0/120`, `overflow_groups=0`, `1,105,920` groups equal `Q(shadow)`, `0` deq mismatches (blocks `0` and `11`).
- **`uord-32k/`**: Exported from `P4B-Teacher-Ham2-32K.uor-lut` — `80` shards, `98,304,000` tokens, `top_k=16`, `9,375.00 MiB` (`9,830,404,480 B`), `814.5s` (`120,686 tok/s`). Canonical `manifestSha256=d754e5811bd3a38f1c1d58d7c368694400c34954bd9527df09165db7baeb2e26` (raw `manifest.uord.json` file `sha256=3d7567c09797c175d8811d8b064399feb12f5ba58274e20f2954fc9965ce7028`).
- **`P4B-All5-32K-MTP4-CSR.uor-lut`**: `sha256=7f6e709c1230af7bbc18e0fe5412f6fb24c708e0d1354553fd4201c35a09de35`, `trainer_commit=fa596417b19291b6b7cd717cef8aee1b5225ecc0`, `mem_mode=10`, `s3_primary(W=64,L=8,k=1024)`, `moe_2i2i(cb=23170,cd=23170, 14,400 micro-experts, 240 physical, 11.32B addressable)`, `csr_readout(cells=256,topk=8)`, `mtp(gamma=4, num_heads=3)`, `UORD` `alpha=0.350, temp=1.00`, `SO(2)` delta ramp `501→1000`, `L_max: 1→2(1000)→4(3000)→8(5500)`, `H4_alive=240.0/240`, `overflow_groups=0`, `737,280` groups equal `Q(shadow)`, `0` deq mismatches (blocks `0` and `11`).
- **Student vs. Teacher Delta:** **`-0.1111` Val NLL**, **`-0.0519` `est_BPB`** (breaks **`2.0 BPB`** at `1.9925`!), **`+0.61 pp` `Serve_Top1`** (`31.19%` vs `30.58%`, peak `31.28%` at step `7000`), **`1.66×` smaller** (`67.17 MB` vs `111.68 MB`).

---

## 3. Held-Out Evaluation (`CSR`, `MTP`, Completions, Live `WO-04`)

### Real `32k` Two-Stage `256`-Cell CSR Readout (`csr_recall_32k.log`)
- Base (`12,288` tokens, `10,678` active, `V=32,768`, trailer `149,524 B`): `full_val_NLL=4.5418`, `full_Top1=28.09%`, `full_readout_time=15.72ms` (`0.78M tok/s`).
- `topk=4`: `argmax_agree=81.50%`, `csr_Top1=23.56%`, `0.44ms` (`27.67M tok/s`, **`35.39×`** readout speedup).
- `topk=8`: `argmax_agree=90.57%`, `csr_Top1=25.66%`, `0.73ms` (`16.89M tok/s`, **`21.60×`** readout speedup).
- `topk=16`: `argmax_agree=97.27%`, `csr_Top1=27.39%`, `1.32ms` (`9.32M tok/s`, **`11.92×`** readout speedup).
- Supervised CSR during export (`4,096` samples, `topk=8`): `cell_recall=94.56% → 99.58%` (`+5.03%`).

### MTP `γ=4` (`p4b_all5_32k.summary.log`)
- `[MTP-EVAL TF]` (`14,253` held-out tokens): `primary_Top1=23.81%`, `k1=12.38%`, `k2=9.35%`, `k3=8.07%`, `tf_mean_accept=0.148` (**`1.148 tok/cycle`**).
- `[MTP-EVAL AR]`: `spec==AR 192/192 exact tokens (0 mismatches, 87 cycles)`, `ar_mean_accept=0.230` (**`1.230 tok/cycle`**).

### Verbatim Prose & Code Completions (`completions_32k.log`)
Zero garbled UTF-8; real English + `<|thought>\n` chat framing learned from `77.82%` `gemma4` prose. Bare zero-shot prompts exhibit repetition loops (directly motivating `P4-C` replay-anchored compiler-verified RLVR):
- **PROSE:** `User: Explain why prime numbers are important in cryptography.` → `Assistant: <|thought>\nWe need answer. Need parse: "What is a single line of the same line of the same line...`
- **PYTHON:** `def binary_search(arr, target):` → `- **C/2/3/3/3/3/3/...`
- **RUST:** `pub fn sum_squares(xs: &[i64]) -> i64 {` → `\nNeed maybe mention "1:1" -> "1" -> "1"...`
- **JS/TS:** `export function uniqueItems(arr) {` → `\nNeed maybe mention "the function body" maybe "the function body"...`

*(Note: in `contract_p4b_32k.log`, all 5 greedy cases have `joint_decode_equal_prefix=true` and `parity_probe=0x49172b5d7c4c122a == header_parity`. The informational `val slice` re-encode check on the Ukrainian Unicode snippet returned `equal=false first_diff=Some(51) reenc_len=232` vs `233` tokens strictly because `contract-ref` calls `BpeFastEncoder::encode_greedy` (longest-match without BPE merge ranks); independent HF `tokenizers` verification round-trips the slice `233/233` exactly (`exact_eq=True, first_diff=None`), confirming zero bug in `tokenizer32k.json` or `corpus32k`. Also note the trainer's `est_BPB` uses a conservative fixed `~3.086 B/tok` denominator relative to `corpus32k`'s measured `3.6469 B/tok`.)*

### Live `WO-04` (`GPU == CPU == Disk == Browser WASM SIMD128`, `wo04-p4b-wick.log`)
- `parsed: v10 vocab=32768 blocks=12 d=512 inter=64 experts=240 heads=8 memMode=10 s3p=true moe2i2i=true tile4Cb=true csr=true mtp=true(heads=3) fullWasm=true loadMs=177.8`
- `header_parity=0x49172b5d7c4c122a == computed_parity_wasm=0x49172b5d7c4c122a` (`match=true`, `wasm_tok_s=452`, `2210.6 us/tok`).
- `wo04_contract: passed=true v2ParityOk=true trained=true contractMs=1779.1` — **`5/5` prompts PASS** (`tok_match=true char_match=true`).
- `wasm_vs_scalar_32tok: exact_match=true` (`72.73ms` = **`439.99 tok/s`** vs `3554.10ms` = `9.00 tok/s`, **`48.87×`** speedup).
- `speculative_vs_autoregressive_64tok: exact_match=true accepted=21 total_drafted=42 heads=3`.
- **Planted Defects (`2/2` caught):**
  - `A` (1-byte flip `mtp.num_heads@40522892`): `caught=true` (`parse_error:mtp trailer length mismatch: got 99856, expected 66576`).
  - `B` (`token_id+1`): `caught=true` (`Greedy token ID mismatch for prompt "The quick brown fox"`).
- Final sentinel: **`WO04_WICK_ALL_PASS`**.

---

## 4. Log Checksums (`experiments/wick-logs/p4b-real-32k/`)
- `completions_32k.log`: `5eafaf44a224b7436d07617a2ace8971041214849c98863233c88fc18721d3e1`
- `contract_p4b_32k.log`: `2cbd6dc394da9b985e79c6d44769327e36c76d5c4afd9f44084843ced295612e`
- `csr_recall_32k.log`: `bf59e1a11d5b668040809877c59be3558deb164d2c44a16d6765c23515b498b0`
- `export_uord_32k.log`: `9cd8c7b6969dae44981ba0904c91c58a27f4b14cb9c37692b4da4473fb935356`
- `p4b_all5_32k.log`: `a0ea617c1000af28e665ce3c8b85a20e72a35f88354e58194768a492c1053720`
- `p4b_all5_32k.summary.log`: `90ccf1b569399fdbf3c770b863057ae430e3b8847629f544a5506360278f597b`
- `p4b_teacher_ham2_32k.log`: `8727e4535a6c4ecbf9188a6af460b551953dc6f600aa1df31a5d662930dd73ac`
- `p4b_teacher_ham2_32k.summary.log`: `5e1cddba53bee72346e7a687d4fffac28aef1b0ea9ea5d594da12ecbd316bede`
- `wo04-p4b-wick.log`: `8c5548456ee762eea8a2dad78df1380b1eee5963edae5f3ba80ce9171d951652`
