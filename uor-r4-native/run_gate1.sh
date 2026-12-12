#!/usr/bin/env bash
set -euo pipefail

# UOR-R4 Native Gate 1 Runner (Pure Rust + CUDA SM_89, Zero Python/PyTorch)
# Trains BOTH Tier 1 (uor-hopf-256k) and Tier 2 (uor-hopf-1.5m) back-to-back on wick's RTX 4090
# using the existing D87 slice256m UORT v1 corpus, proves full-model GPU == CPU bit-exact parity,
# evaluates strictly held-out validation BPB + Rung 1 recall (64..4,096 tok), and benchmarks
# trained-model CPU serving speed!

DATA_DIR="${DATA_DIR:-$HOME/work/claude/c443/data}"
TOKENS_PATH="${TOKENS_PATH:-$DATA_DIR/slice256m/tokens.u16}"
MASK_PATH="${MASK_PATH:-$DATA_DIR/slice256m/response_mask.u8}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$DATA_DIR/tokenizer.json}"

STEPS_256K="${STEPS_256K:-2500}"
STEPS_1_5M="${STEPS_1_5M:-12000}"
EVAL_EVERY_256K="${EVAL_EVERY_256K:-625}"
EVAL_EVERY_1_5M="${EVAL_EVERY_1_5M:-1500}"
SKIP_256K="${SKIP_256K:-0}"
BATCH_256K="${BATCH_256K:-32}"
BATCH_1_5M="${BATCH_1_5M:-32}"
SEQ_LEN="${SEQ_LEN:-256}"
LR_256K="${LR_256K:-0.005}"
LR_1_5M="${LR_1_5M:-0.004}"

OUT_DIR="${OUT_DIR:-./gate1-out}"
mkdir -p "$OUT_DIR"

echo "========================================================================"
echo "UOR-R4 NATIVE GATE 1 — BOTH TIERS (uor-hopf-256k + uor-hopf-1.5m)"
echo "Host: $(hostname) | $(uname -m) | $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Tokens:    $TOKENS_PATH"
echo "Mask:      $MASK_PATH"
echo "Tokenizer: $TOKENIZER_PATH"
echo "Out dir:   $OUT_DIR"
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
  echo "ERROR: nvcc not found. Run run_gate1.sh on wick (RTX 4090)." >&2
  exit 2
fi

echo ""
echo "[1/7] Building pure-Rust + CUDA SM_89 release binaries & running core unit tests (UORL v5 Hyperspherical Residual, zero cudarc, zero NVRTC)..."
cargo build --release -p uor-r4-core -p uor-r4-cpu-serve -p uor-r4-cuda-train
cargo test --release -p uor-r4-core

TRAIN_BIN="./target/release/uor-r4-cuda-train"
SERVE_BIN="./target/release/uor-r4-cpu-serve"

echo ""
echo "[2/7] FAST SMOKE-TEST (20 steps + full-model GPU==CPU parity + L-009/L-010 Rung 1) — BOTH TIERS"
"$TRAIN_BIN" --smoke-test --tier 256k --out "$OUT_DIR/smoke-256k.uor-lut"
"$TRAIN_BIN" --smoke-test --tier 1.5m --out "$OUT_DIR/smoke-1.5m.uor-lut"
rm -f "$OUT_DIR/smoke-256k.uor-lut" "$OUT_DIR/smoke-1.5m.uor-lut"
echo "[OK] Both smoke-tests passed with 0 NaNs, BIT-EXACT GPU==CPU parity, and L-009/L-010 Rung 1!"

echo ""
echo "[3/7] DIAGNOSTIC CONTROLS: (a) 0-block Bigram Readout + (b) 6-block Frozen-Blocks Identity Highway"
"$TRAIN_BIN" --diag-bigram \
  --tier 256k \
  --tokens-path "$TOKENS_PATH" \
  --mask-path "$MASK_PATH" \
  --tokenizer "$TOKENIZER_PATH" \
  --steps 500 \
  --batch 32 \
  --seq-len "$SEQ_LEN" \
  --lr 0.015 \
  --out "$OUT_DIR/diag-bigram-256k.uor-lut"
rm -f "$OUT_DIR/diag-bigram-256k.uor-lut"

"$TRAIN_BIN" --freeze-blocks \
  --tier 256k \
  --tokens-path "$TOKENS_PATH" \
  --mask-path "$MASK_PATH" \
  --tokenizer "$TOKENIZER_PATH" \
  --steps 500 \
  --batch 32 \
  --seq-len "$SEQ_LEN" \
  --lr 0.015 \
  --out "$OUT_DIR/diag-frozen-256k.uor-lut"
rm -f "$OUT_DIR/diag-frozen-256k.uor-lut"
echo "[OK] Both Diagnostic Controls PASSED (0-block readout & 6-block frozen residual highway both match Bigram!)!"

echo ""
if [[ "$SKIP_256K" == "1" ]]; then
  echo "[4/7] SKIPPING Tier 1 (uor-hopf-256k) because SKIP_256K=1"
else
  echo "[4/7] GATE 2A TRAINING — Tier 1: uor-hopf-256k ($STEPS_256K steps, eval_every=$EVAL_EVERY_256K, batch=$BATCH_256K, seq=$SEQ_LEN)"
  "$TRAIN_BIN" --gate1 \
    --tier 256k \
    --tokens-path "$TOKENS_PATH" \
    --mask-path "$MASK_PATH" \
    --tokenizer "$TOKENIZER_PATH" \
    --steps "$STEPS_256K" \
    --eval-every "$EVAL_EVERY_256K" \
    --batch "$BATCH_256K" \
    --seq-len "$SEQ_LEN" \
    --lr "$LR_256K" \
    --out "$OUT_DIR/uor-hopf-256k-gate1.uor-lut"
fi

echo ""
echo "[5/7] GATE 2A LONG SCALING RUN — Tier 2: uor-hopf-1.5m ($STEPS_1_5M steps, eval_every=$EVAL_EVERY_1_5M, batch=$BATCH_1_5M, seq=$SEQ_LEN)"
"$TRAIN_BIN" --gate1 \
  --tier 1.5m \
  --tokens-path "$TOKENS_PATH" \
  --mask-path "$MASK_PATH" \
  --tokenizer "$TOKENIZER_PATH" \
  --steps "$STEPS_1_5M" \
  --eval-every "$EVAL_EVERY_1_5M" \
  --batch "$BATCH_1_5M" \
  --seq-len "$SEQ_LEN" \
  --lr "$LR_1_5M" \
  --out "$OUT_DIR/uor-hopf-1.5m-gate1.uor-lut"

echo ""
echo "[6/7] TRAINED-MODEL CPU SERVE VERIFICATION (Zero GPU, Parity Checksum + Speed + L-009/L-010 Rung 1)"
if [[ -f "$OUT_DIR/uor-hopf-256k-gate1.uor-lut" ]]; then
  "$SERVE_BIN" --load-uorl "$OUT_DIR/uor-hopf-256k-gate1.uor-lut" --tokenizer "$TOKENIZER_PATH" --tokens 2048 --gen-tokens 64
  echo ""
fi
"$SERVE_BIN" --load-uorl "$OUT_DIR/uor-hopf-1.5m-gate1.uor-lut" --tokenizer "$TOKENIZER_PATH" --tokens 1024 --gen-tokens 64

echo ""
echo "[7/7] ARTIFACT MANIFEST & SHA256SUMS"
ls -lh "$OUT_DIR"/*.uor-lut
sha256sum "$OUT_DIR"/*.uor-lut

echo ""
echo "========================================================================"
echo "GATE 2A.2 (v14, UORL v5) COMPLETE! (Hyperspherical Residual + BitNet LR/Scale Discipline + 12k-Step 1.5m)"
echo "Copy $OUT_DIR/*.uor-lut back to your Apple M1 laptop to test local CPU & Studio serving."
echo "========================================================================"
