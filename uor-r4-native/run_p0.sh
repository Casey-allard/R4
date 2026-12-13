#!/usr/bin/env bash
set -euo pipefail
# P0 (v19 / UORL v8, tier 6m): training-loop fixes only, architecture unchanged.
#   --turn-aligned     rows start at turn starts ("User: ..."), global shuffle, fresh state per row;
#                      turns whose prompt leaves < 16 answer targets in the window are skipped
#   --clip-norm 1.0    global gradient-norm clip over every committed parameter group
#   --warmup-frac 0.02 linear LR warmup over 2% of steps (then cosine to 3%, as v19)
#   --router-ema       router bias updated every step from an EMA of expert load
# Best checkpoint is chosen on the turn-aligned held-out NLL.
DATA_DIR="${DATA_DIR:-/mnt/nvme2tb/claude/uor-native/data}"
CLEAN_DIR="$DATA_DIR/clean_direct"
TOKENIZER_PATH="$DATA_DIR/tokenizer.json"
STEPS="${STEPS:-16000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
SEQ_LEN="${SEQ_LEN:-256}"
LR="${LR:-0.0020}"
OUT_DIR="${OUT_DIR:-/mnt/nvme2tb/claude/uor-native/p0-out}"
mkdir -p "$OUT_DIR"
TRAIN_BIN="./target/release/uor-r4-cuda-train"
SERVE_BIN="./target/release/uor-r4-cpu-serve"
OUT_MODEL="$OUT_DIR/uor-hopf-6m-p0.uor-lut"
echo "P0 run | host=$(hostname) | $(date -u +%Y-%m-%dT%H:%M:%SZ) | steps=$STEPS B=$BATCH_SIZE L=$SEQ_LEN lr=$LR eval_every=$EVAL_EVERY"
"$TRAIN_BIN" --gate1 --tier 6m \
  --tokens-path "$CLEAN_DIR/train.tokens.u16" --mask-path "$CLEAN_DIR/train.mask.u8" --tokenizer "$TOKENIZER_PATH" \
  --steps "$STEPS" --eval-every "$EVAL_EVERY" --batch "$BATCH_SIZE" --seq-len "$SEQ_LEN" --lr "$LR" \
  --turn-aligned --clip-norm 1.0 --warmup-frac 0.02 --router-ema \
  --out "$OUT_MODEL"
echo ""
echo "CPU SERVE VERIFICATION (parity, speed, Rung 1, replies)"
"$SERVE_BIN" --load-uorl "$OUT_MODEL" --tokenizer "$TOKENIZER_PATH" --tokens 2048 --gen-tokens 128 --prompt "User: What is the capital of France?
Assistant:"
"$SERVE_BIN" --load-uorl "$OUT_MODEL" --tokenizer "$TOKENIZER_PATH" --tokens 256 --gen-tokens 128 --prompt "User: Write a short Python function to reverse a string.
Assistant:"
"$SERVE_BIN" --load-uorl "$OUT_MODEL" --tokenizer "$TOKENIZER_PATH" --tokens 256 --gen-tokens 128 --prompt "User: Explain why the sky is blue in two sentences.
Assistant:"
ls -l "$OUT_MODEL"
sha256sum "$OUT_MODEL"
echo "P0 COMPLETE"
