#!/usr/bin/env bash
set -euo pipefail

# UOR-R4 Native Gate 2E (v19, UORL v8 Learned Content-Addressed H4 Router + Learned V-Projection + 6m Tier) Runner
# Pure Rust + CUDA SM_89, Zero Python/PyTorch!
# Fixes ALL 5 Gate 2D.1 (v18.1) Rung 3 QA root causes:
#   1. Learned content-addressed 2-bit ternary H4 MoE router (w_gate [num_experts x d] + DeepSeek-V3 aux-loss-free
#      router_bias ±4 clamped [-512, 512]): replaces fixed cyclic position routing so experts specialize by semantic content.
#   2. Learned 2-bit ternary Value projection (w_attn_v [d x d]) in the 8-slot Gated Delta-Rule associative memory:
#      v0 = v_proj.clamp(-2048, 2048), wr = (kv * v0) >> 6 (0.00% hmem saturation).
#   3. Un-strangled temporal mixer & residual clamps: max_q10 raised 512 (0.500) -> 2048 (2.000) for w_conv and w_sh_out;
#      residual clamps raised ±192 -> ±512 on conv_out, mix_out, and routed expert delta.
#   4. Removed u1_sign odd-slot negation in hmem (preserves User->Assistant associative recall without sign inversion;
#      Rung 1 U(1) privacy remains 100% exact via ExactCliffordObjectStore) + fixed SpeakerPhase off-by-one alignment.
#   5. Scaled to uor-hopf-6m (12 blocks, d=512, shared=384, expert=192, ro_dim=256, 120 learned-routed H4 experts,
#      ~290M total 2-bit params, ~77 MB on disk) on the already-packed clean direct-answer corpus (~6.94 GB / 24 GB VRAM).
#   6. 100% bit-exact backwards compatibility with v12/v13 (v4), v14/v15 (v5), v17 (v6), and v18.1 (v7) `.uor-lut` files.

TIER="${TIER:-6m}"
DATA_DIR="${DATA_DIR:-/mnt/nvme2tb/claude/uor-native/data}"
RAW_CORPUS_DIR="${RAW_CORPUS_DIR:-/mnt/plexpool/uor-r4-corpus/m2-donor-corpus-2026-11-16}"
CLEAN_DIR="${CLEAN_DIR:-$DATA_DIR/clean_direct}"
TOKENS_PATH="${TOKENS_PATH:-$CLEAN_DIR/train.tokens.u16}"
MASK_PATH="${MASK_PATH:-$CLEAN_DIR/train.mask.u8}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$DATA_DIR/tokenizer.json}"
FORCE_REPACK="${FORCE_REPACK:-0}"

STEPS_6M="${STEPS_6M:-20000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
SEQ_LEN="${SEQ_LEN:-512}"
LR_6M="${LR_6M:-0.0020}"
RESUME_PATH="${RESUME_PATH:-}"
START_CURSOR="${START_CURSOR:-0}"
MAX_TOKENS="${MAX_TOKENS:-}"

OUT_DIR="${OUT_DIR:-./gate2e-out}"
mkdir -p "$OUT_DIR"

echo "========================================================================"
echo "UOR-R4 NATIVE GATE 2E (v19, UORL v8) — Learned H4 Router + Learned V-Proj + 6m"
echo "Backbone:     uor-hopf-$TIER (6m = 12B d=512 nh=8 assoc_slots=8x8=64/blk s=384 e=192 ro=256 120 experts)"
echo "Host:         $(hostname) | $(uname -m) | $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Raw corpus:   $RAW_CORPUS_DIR (STRICTLY READ-ONLY)"
echo "Clean dir:    $CLEAN_DIR"
echo "Tokens:       $TOKENS_PATH"
echo "Mask:         $MASK_PATH"
echo "Tokenizer:    $TOKENIZER_PATH"
echo "Steps/Seq:    $STEPS_6M steps x (batch=$BATCH_SIZE x seq=$SEQ_LEN) | LR=$LR_6M | eval_every=$EVAL_EVERY"
echo "Resume:       ${RESUME_PATH:-<fresh>} | start_cursor=$START_CURSOR | max_tokens=${MAX_TOKENS:-full}"
echo "Out dir:      $OUT_DIR"
echo "========================================================================"

if [[ ! -f "$TOKENIZER_PATH" ]]; then
  echo "ERROR: Missing tokenizer.json at $TOKENIZER_PATH" >&2
  exit 2
fi

if ! command -v nvcc >/dev/null 2>&1; then
  for p in /usr/local/cuda/bin /usr/local/cuda-13.1/bin /usr/local/cuda-13/bin /usr/local/cuda-12/bin; do
    if [[ -x "$p/nvcc" ]]; then
      export PATH="$p:$PATH"
      break
    fi
  done
fi
if ! command -v cargo >/dev/null 2>&1 && [[ -x "$HOME/.cargo/bin/cargo" ]]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found. Run run_gate2e.sh on wick (RTX 4090)." >&2
  exit 2
fi

echo ""
echo "[1/6] Building pure-Rust + CUDA SM_89 release binaries & running 19/19 core unit tests..."
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}" cargo build --release -p uor-r4-core -p uor-r4-cpu-serve -p uor-r4-cuda-train
cargo test --release -p uor-r4-core

TRAIN_BIN="./target/release/uor-r4-cuda-train"
SERVE_BIN="./target/release/uor-r4-cpu-serve"

echo ""
if [[ "$FORCE_REPACK" == "1" || ! -f "$TOKENS_PATH" || ! -f "$MASK_PATH" ]]; then
  echo "[2/6] INSPECTING & PACKING CLEAN DIRECT-ANSWER CORPUS (Pure Rust, Read-Only Source -> SSD)"
  "$SERVE_BIN" --inspect-raw-corpus "$RAW_CORPUS_DIR"
  "$SERVE_BIN" \
    --pack-clean-corpus "$RAW_CORPUS_DIR" \
    --tokenizer "$TOKENIZER_PATH" \
    --out-dir "$CLEAN_DIR"
else
  echo "[2/6] Reusing existing clean direct-answer corpus at $CLEAN_DIR (set FORCE_REPACK=1 to rebuild)"
fi

if [[ ! -f "$TOKENS_PATH" || ! -f "$MASK_PATH" ]]; then
  echo "ERROR: Clean UORT/UORM files missing ($TOKENS_PATH / $MASK_PATH)" >&2
  exit 2
fi

echo ""
echo "[3/6] VERIFYING CLEAN CORPUS FORMAT (--peek-corpus, Must Show User:/Assistant: & 0 <think>)"
"$SERVE_BIN" \
  --peek-corpus "$TOKENS_PATH" \
  --mask "$MASK_PATH" \
  --tokenizer "$TOKENIZER_PATH"

echo ""
echo "[4/6] FAST SMOKE-TEST (20 steps + full-model GPU==CPU parity + L-009/L-010 Rung 1) — 256k, 1.5m AND 6m (UORL v8)"
"$TRAIN_BIN" --smoke-test --tier 256k --out "$OUT_DIR/smoke-256k.uor-lut"
"$TRAIN_BIN" --smoke-test --tier 1.5m --out "$OUT_DIR/smoke-1.5m.uor-lut"
"$TRAIN_BIN" --smoke-test --tier 6m   --out "$OUT_DIR/smoke-6m.uor-lut"
rm -f "$OUT_DIR/smoke-256k.uor-lut" "$OUT_DIR/smoke-1.5m.uor-lut" "$OUT_DIR/smoke-6m.uor-lut"
echo "[OK] All 3 tiers (256k, 1.5m, 6m) UORL v8 smoke-tests passed with 0 NaNs, BIT-EXACT GPU==CPU parity, and L-009/L-010 Rung 1!"

OUT_MODEL="$OUT_DIR/uor-hopf-${TIER}-gate2e.uor-lut"

echo ""
echo "[5/6] GATE 2E TRAINING — uor-hopf-$TIER UORL v8 Learned H4 Router + Learned V-Proj ($STEPS_6M steps, eval_every=$EVAL_EVERY, batch=$BATCH_SIZE, seq=$SEQ_LEN)"
EXTRA_ARGS=()
if [[ -n "$RESUME_PATH" ]]; then
  EXTRA_ARGS+=(--resume "$RESUME_PATH")
fi
if [[ "$START_CURSOR" != "0" ]]; then
  EXTRA_ARGS+=(--start-cursor "$START_CURSOR")
fi
if [[ -n "$MAX_TOKENS" ]]; then
  EXTRA_ARGS+=(--max-tokens "$MAX_TOKENS")
fi

"$TRAIN_BIN" --gate1 \
  --tier "$TIER" \
  --tokens-path "$TOKENS_PATH" \
  --mask-path "$MASK_PATH" \
  --tokenizer "$TOKENIZER_PATH" \
  --steps "$STEPS_6M" \
  --eval-every "$EVAL_EVERY" \
  --batch "$BATCH_SIZE" \
  --seq-len "$SEQ_LEN" \
  --lr "$LR_6M" \
  "${EXTRA_ARGS[@]}" \
  --out "$OUT_MODEL"

echo ""
echo "[6/6] TRAINED-MODEL CPU SERVE VERIFICATION (Zero GPU, Parity + Speed + Rung 1 + 3 QA Prompts + SHA256)"
"$SERVE_BIN" \
  --load-uorl "$OUT_MODEL" \
  --tokenizer "$TOKENIZER_PATH" \
  --tokens 2048 \
  --gen-tokens 128 \
  --prompt "User: What is the capital of France?
Assistant:"
"$SERVE_BIN" \
  --load-uorl "$OUT_MODEL" \
  --tokenizer "$TOKENIZER_PATH" \
  --tokens 256 \
  --gen-tokens 128 \
  --prompt "User: Write a short Python function to reverse a string.
Assistant:"
"$SERVE_BIN" \
  --load-uorl "$OUT_MODEL" \
  --tokenizer "$TOKENIZER_PATH" \
  --tokens 256 \
  --gen-tokens 128 \
  --prompt "User: Explain why the sky is blue in two sentences.
Assistant:"

echo ""
ls -lh "$OUT_DIR"/*.uor-lut
sha256sum "$OUT_DIR"/*.uor-lut

echo ""
echo "========================================================================"
echo "GATE 2E (v19, UORL v8 — Learned H4 Router + Learned V-Proj + 6m) COMPLETE!"
echo "Copy $OUT_MODEL back to your Apple M1 laptop to verify local CPU & Studio serving."
echo "========================================================================"
