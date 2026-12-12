#!/usr/bin/env bash
set -euo pipefail

# UOR-R4 Native Gate 2C.2 (v17, UORL v6 Gated Delta-Rule) Runner (Pure Rust + CUDA SM_89, Zero Python/PyTorch)
# Upgrades the sequence mixer to Integer Gated Delta-Rule (Erase-Before-Write) Hopf Associative Memory:
# - 2-bit ternary POPCNT W_q and W_k projections (8 associative slots/head x 8 heads = 64/block = 512 slots)
# - Strict convex contraction update ((decayed*(256-|k|))/256 + (k*val)/16) — mathematically impossible to rail-saturate!
# - Extended multi-scale decays up to 254/256 (~128-token half-life) with analytically exact Delta-Rule BPTT
# - Targets the fast 8-block uor-hopf-1.5m backbone to stay near ~40,000+ tok/s on 32T CPU!
# - 100% backwards-compatible with v12/v13/v14/v15 (.uor-lut UORL v4 & v5) files.

DATA_DIR="${DATA_DIR:-/mnt/nvme2tb/claude/uor-native/data}"
TOKENS_PATH="${TOKENS_PATH:-$DATA_DIR/full2b/train.tokens.u16}"
MASK_PATH="${MASK_PATH:-$DATA_DIR/full2b/train.mask.u8}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$DATA_DIR/tokenizer.json}"

STEPS_1_5M="${STEPS_1_5M:-16000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEQ_LEN="${SEQ_LEN:-512}"
LR_1_5M="${LR_1_5M:-0.0025}"
RESUME_PATH="${RESUME_PATH:-}"
START_CURSOR="${START_CURSOR:-0}"
MAX_TOKENS="${MAX_TOKENS:-}"

OUT_DIR="${OUT_DIR:-./gate2c-out}"
mkdir -p "$OUT_DIR"

echo "========================================================================"
echo "UOR-R4 NATIVE GATE 2C.2 (v17, UORL v6) — Gated Delta-Rule Hopf Associative Memory"
echo "Backbone:     uor-hopf-1.5m (8B d=512 nh=8 assoc_slots=8x8=64/blk s=128 e=128 ro=192)"
echo "Host:         $(hostname) | $(uname -m) | $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Tokens:       $TOKENS_PATH"
echo "Mask:         $MASK_PATH"
echo "Tokenizer:    $TOKENIZER_PATH"
echo "Steps/Seq:    $STEPS_1_5M steps x (batch=$BATCH_SIZE x seq=$SEQ_LEN) | LR=$LR_1_5M | eval_every=$EVAL_EVERY"
echo "Resume:       ${RESUME_PATH:-<fresh>} | start_cursor=$START_CURSOR | max_tokens=${MAX_TOKENS:-full}"
echo "Out dir:      $OUT_DIR"
echo "========================================================================"

if [[ ! -f "$TOKENS_PATH" ]]; then
  echo "ERROR: Missing UORT tokens file at $TOKENS_PATH" >&2
  exit 2
fi
if [[ ! -f "$MASK_PATH" ]]; then
  echo "ERROR: Missing UORT response mask at $MASK_PATH" >&2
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
  echo "ERROR: nvcc not found. Run run_gate2c.sh on wick (RTX 4090)." >&2
  exit 2
fi

echo ""
echo "[1/5] Building pure-Rust + CUDA SM_89 release binaries & running 14/14 core unit tests..."
cargo build --release -p uor-r4-core -p uor-r4-cpu-serve -p uor-r4-cuda-train
cargo test --release -p uor-r4-core

TRAIN_BIN="./target/release/uor-r4-cuda-train"
SERVE_BIN="./target/release/uor-r4-cpu-serve"

echo ""
echo "[2/5] CORPUS FORMAT & <think> RATIO INSPECTION (--peek-corpus, Pure Rust)"
"$SERVE_BIN" \
  --peek-corpus "$TOKENS_PATH" \
  --mask "$MASK_PATH" \
  --tokenizer "$TOKENIZER_PATH"

echo ""
echo "[3/5] FAST SMOKE-TEST (20 steps + full-model GPU==CPU parity + L-009/L-010 Rung 1) — 256k AND 1.5m (UORL v6)"
"$TRAIN_BIN" --smoke-test --tier 256k --out "$OUT_DIR/smoke-256k.uor-lut"
"$TRAIN_BIN" --smoke-test --tier 1.5m --out "$OUT_DIR/smoke-1.5m.uor-lut"
rm -f "$OUT_DIR/smoke-256k.uor-lut" "$OUT_DIR/smoke-1.5m.uor-lut"
echo "[OK] Both 256k and 1.5m UORL v6 smoke-tests passed with 0 NaNs, BIT-EXACT GPU==CPU parity, and L-009/L-010 Rung 1!"

echo ""
echo "[4/5] GATE 2C.2 TRAINING — uor-hopf-1.5m UORL v6 Delta-Rule ($STEPS_1_5M steps, eval_every=$EVAL_EVERY, batch=$BATCH_SIZE, seq=$SEQ_LEN)"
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
  --tier 1.5m \
  --tokens-path "$TOKENS_PATH" \
  --mask-path "$MASK_PATH" \
  --tokenizer "$TOKENIZER_PATH" \
  --steps "$STEPS_1_5M" \
  --eval-every "$EVAL_EVERY" \
  --batch "$BATCH_SIZE" \
  --seq-len "$SEQ_LEN" \
  --lr "$LR_1_5M" \
  "${EXTRA_ARGS[@]}" \
  --out "$OUT_DIR/uor-hopf-1.5m-gate2c.uor-lut"

echo ""
echo "[5/5] TRAINED-MODEL CPU SERVE VERIFICATION (Zero GPU, 40k tok/s Target + Parity + Rung 1 + Prompt + SHA256)"
"$SERVE_BIN" \
  --load-uorl "$OUT_DIR/uor-hopf-1.5m-gate2c.uor-lut" \
  --tokenizer "$TOKENIZER_PATH" \
  --tokens 2048 \
  --gen-tokens 128 \
  --prompt "User: What is the capital of France?
Assistant:"

echo ""
ls -lh "$OUT_DIR"/*.uor-lut
sha256sum "$OUT_DIR"/*.uor-lut

echo ""
echo "========================================================================"
echo "GATE 2C.2 (v17, UORL v6 — Gated Delta-Rule Hopf Associative Memory) COMPLETE!"
echo "Copy $OUT_DIR/uor-hopf-1.5m-gate2c.uor-lut back to your Apple M1 laptop to verify local CPU & Studio serving."
echo "========================================================================"
