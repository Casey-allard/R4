#!/usr/bin/env bash
set -euo pipefail

# UOR-R4 Native Gate 2B (v15) Runner (Pure Rust + CUDA SM_89, Zero Python/PyTorch)
# Trains Tier 3 (`uor-hopf-6m`: 12 blocks, d=512, shared_inter=384, expert_inter=192,
# 120 H4 experts, ro_dim=256, ~291M sparse 2-bit params / ~78 MB `.uor-lut`) on the full
# 2.09B-token UORT v1 corpus at seq_len=512 with `--resume` multi-stage continuation!

DATA_DIR="${DATA_DIR:-$HOME/work/claude/c443/data}"
TOKENS_PATH="${TOKENS_PATH:-$DATA_DIR/src/train.tokens.u16}"
MASK_PATH="${MASK_PATH:-$DATA_DIR/src/train.mask.u8}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$DATA_DIR/tokenizer.json}"

STEPS_6M="${STEPS_6M:-16000}"
EVAL_EVERY_6M="${EVAL_EVERY_6M:-2000}"
BATCH_6M="${BATCH_6M:-32}"
SEQ_LEN="${SEQ_LEN:-512}"
LR_6M="${LR_6M:-0.0035}"
RESUME_PATH="${RESUME_PATH:-}"
START_CURSOR="${START_CURSOR:-0}"
MAX_TOKENS="${MAX_TOKENS:-}"

OUT_DIR="${OUT_DIR:-./gate2b-out}"
mkdir -p "$OUT_DIR"

echo "========================================================================"
echo "UOR-R4 NATIVE GATE 2B (v15) — Tier 3 (uor-hopf-6m, 12B d=512 s=384 e=192 ro=256)"
echo "Host: $(hostname) | $(uname -m) | $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Tokens:       $TOKENS_PATH"
echo "Mask:         $MASK_PATH"
echo "Tokenizer:    $TOKENIZER_PATH"
echo "Steps/Seq:    $STEPS_6M steps x (batch=$BATCH_6M x seq=$SEQ_LEN) | LR=$LR_6M | eval_every=$EVAL_EVERY_6M"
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
  echo "ERROR: nvcc not found. Run run_gate2b.sh on wick (RTX 4090)." >&2
  exit 2
fi

echo ""
echo "[1/5] Building pure-Rust + CUDA SM_89 release binaries & running 12/12 core unit tests..."
cargo build --release -p uor-r4-core -p uor-r4-cpu-serve -p uor-r4-cuda-train
cargo test --release -p uor-r4-core

TRAIN_BIN="./target/release/uor-r4-cuda-train"
SERVE_BIN="./target/release/uor-r4-cpu-serve"

echo ""
echo "[2/5] FAST SMOKE-TEST (20 steps + full-model GPU==CPU parity + L-009/L-010 Rung 1) — 1.5m AND 6m"
"$TRAIN_BIN" --smoke-test --tier 1.5m --out "$OUT_DIR/smoke-1.5m.uor-lut"
"$TRAIN_BIN" --smoke-test --tier 6m --out "$OUT_DIR/smoke-6m.uor-lut"
rm -f "$OUT_DIR/smoke-1.5m.uor-lut" "$OUT_DIR/smoke-6m.uor-lut"
echo "[OK] Both 1.5m and 6m smoke-tests passed with 0 NaNs, BIT-EXACT GPU==CPU parity, and L-009/L-010 Rung 1!"

echo ""
echo "[3/5] GATE 2B TRAINING — Tier 3: uor-hopf-6m ($STEPS_6M steps, eval_every=$EVAL_EVERY_6M, batch=$BATCH_6M, seq=$SEQ_LEN)"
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
  --tier 6m \
  --tokens-path "$TOKENS_PATH" \
  --mask-path "$MASK_PATH" \
  --tokenizer "$TOKENIZER_PATH" \
  --steps "$STEPS_6M" \
  --eval-every "$EVAL_EVERY_6M" \
  --batch "$BATCH_6M" \
  --seq-len "$SEQ_LEN" \
  --lr "$LR_6M" \
  "${EXTRA_ARGS[@]}" \
  --out "$OUT_DIR/uor-hopf-6m-gate2b.uor-lut"

echo ""
echo "[4/5] TRAINED-MODEL CPU SERVE VERIFICATION (Zero GPU, Parity + Speed + L-009/L-010 Rung 1 + Interactive Prompt)"
"$SERVE_BIN" \
  --load-uorl "$OUT_DIR/uor-hopf-6m-gate2b.uor-lut" \
  --tokenizer "$TOKENIZER_PATH" \
  --tokens 1024 \
  --gen-tokens 64 \
  --prompt "User: What is the capital of France?
Assistant:"

echo ""
echo "[5/5] ARTIFACT MANIFEST & SHA256SUMS"
ls -lh "$OUT_DIR"/*.uor-lut
sha256sum "$OUT_DIR"/*.uor-lut

echo ""
echo "========================================================================"
echo "GATE 2B (v15, UORL v5 — uor-hopf-6m on 2.09B Stream) COMPLETE!"
echo "Copy $OUT_DIR/uor-hopf-6m-gate2b.uor-lut back to your Apple M1 laptop to test local CPU & Studio serving."
echo "========================================================================"
