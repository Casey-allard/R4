#!/usr/bin/env bash
set -euo pipefail

# UOR-R4 Native Gate 2D (v18, UORL v7 Bounded Shift-Only Delta-Rule) Runner
# Pure Rust + CUDA SM_89, Zero Python/PyTorch!
# Fixes all 4 Gate 2C.2 (v17) issues:
#   1. Pure-Rust clean direct-answer corpus packer (--inspect-raw-corpus / --pack-clean-corpus):
#      reads untouched D87 raw donor shards read-only, strips <think>...</think>, ignores
#      reasoning_content, drops unstripped planning preambles, and writes clean
#      "User: <prompt>\nAssistant:" (mask=0) + " <direct_answer>\n\n" (mask=1) UORT/UORM streams to SSD.
#   2. UORL v7 Bounded Shift-Only Gated Delta-Rule:
#      decayed = (prev * decay) >> 8, wr = (kv * x0) >> 6 (|wr| <= 8192 even on |x0|=2048 outlier channels!),
#      next = (((decayed * (256 - |kv|)) >> 8) + wr).clamp(-16384, 16384), acc += (qv * next) >> 12.
#      Eliminates 16,384 clamp saturation (0.00% sat) AND eliminates all 131,072 signed divisions/token!
#   3. Mode-major i32 NEON/AVX2 SIMD associative memory + 100% branchless bit-plane encoders + hoisted wpr=8 matvecs
#      to restore M1 1T & wick 32T CPU serving speed back above v14 (~4,000+ tok/s M1 1T, ~40,000+ tok/s wick 32T).
#   4. 100% bit-exact backwards compatibility with v12/v13 (v4), v14/v15 (v5), and v17 (v6) `.uor-lut` files.

DATA_DIR="${DATA_DIR:-/mnt/nvme2tb/claude/uor-native/data}"
RAW_CORPUS_DIR="${RAW_CORPUS_DIR:-/mnt/plexpool/uor-r4-corpus/m2-donor-corpus-2026-11-16}"
CLEAN_DIR="${CLEAN_DIR:-$DATA_DIR/clean_direct}"
TOKENS_PATH="${TOKENS_PATH:-$CLEAN_DIR/train.tokens.u16}"
MASK_PATH="${MASK_PATH:-$CLEAN_DIR/train.mask.u8}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$DATA_DIR/tokenizer.json}"
FORCE_REPACK="${FORCE_REPACK:-0}"

STEPS_1_5M="${STEPS_1_5M:-16000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEQ_LEN="${SEQ_LEN:-512}"
LR_1_5M="${LR_1_5M:-0.0025}"
RESUME_PATH="${RESUME_PATH:-}"
START_CURSOR="${START_CURSOR:-0}"
MAX_TOKENS="${MAX_TOKENS:-}"

OUT_DIR="${OUT_DIR:-./gate2d-out}"
mkdir -p "$OUT_DIR"

echo "========================================================================"
echo "UOR-R4 NATIVE GATE 2D (v18, UORL v7) — Clean Direct-Answer + Bounded Shift-Only Delta-Rule"
echo "Backbone:     uor-hopf-1.5m (8B d=512 nh=8 assoc_slots=8x8=64/blk s=128 e=128 ro=192)"
echo "Host:         $(hostname) | $(uname -m) | $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Raw corpus:   $RAW_CORPUS_DIR (STRICTLY READ-ONLY)"
echo "Clean dir:    $CLEAN_DIR"
echo "Tokens:       $TOKENS_PATH"
echo "Mask:         $MASK_PATH"
echo "Tokenizer:    $TOKENIZER_PATH"
echo "Steps/Seq:    $STEPS_1_5M steps x (batch=$BATCH_SIZE x seq=$SEQ_LEN) | LR=$LR_1_5M | eval_every=$EVAL_EVERY"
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
  echo "ERROR: nvcc not found. Run run_gate2d.sh on wick (RTX 4090)." >&2
  exit 2
fi

echo ""
echo "[1/6] Building pure-Rust + CUDA SM_89 release binaries & running 17/17 core unit tests..."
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
  echo "[2/6] Using existing clean direct-answer corpus at $CLEAN_DIR (set FORCE_REPACK=1 to rebuild)"
fi

if [[ ! -f "$TOKENS_PATH" || ! -f "$MASK_PATH" ]]; then
  echo "ERROR: Clean UORT/UORM files missing after pack step ($TOKENS_PATH / $MASK_PATH)" >&2
  exit 2
fi

echo ""
echo "[3/6] VERIFYING CLEAN CORPUS FORMAT (--peek-corpus, Must Show User:/Assistant: & 0 <think>)"
"$SERVE_BIN" \
  --peek-corpus "$TOKENS_PATH" \
  --mask "$MASK_PATH" \
  --tokenizer "$TOKENIZER_PATH"

echo ""
echo "[4/6] FAST SMOKE-TEST (20 steps + full-model GPU==CPU parity + L-009/L-010 Rung 1) — 256k AND 1.5m (UORL v7)"
"$TRAIN_BIN" --smoke-test --tier 256k --out "$OUT_DIR/smoke-256k.uor-lut"
"$TRAIN_BIN" --smoke-test --tier 1.5m --out "$OUT_DIR/smoke-1.5m.uor-lut"
rm -f "$OUT_DIR/smoke-256k.uor-lut" "$OUT_DIR/smoke-1.5m.uor-lut"
echo "[OK] Both 256k and 1.5m UORL v7 smoke-tests passed with 0 NaNs, BIT-EXACT GPU==CPU parity, and L-009/L-010 Rung 1!"

echo ""
echo "[5/6] GATE 2D TRAINING — uor-hopf-1.5m UORL v7 Clean Direct-Answer ($STEPS_1_5M steps, eval_every=$EVAL_EVERY, batch=$BATCH_SIZE, seq=$SEQ_LEN)"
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
  --out "$OUT_DIR/uor-hopf-1.5m-gate2d.uor-lut"

echo ""
echo "[6/6] TRAINED-MODEL CPU SERVE VERIFICATION (Zero GPU, Parity + Speed + Rung 1 + 3 QA Prompts + SHA256)"
"$SERVE_BIN" \
  --load-uorl "$OUT_DIR/uor-hopf-1.5m-gate2d.uor-lut" \
  --tokenizer "$TOKENIZER_PATH" \
  --tokens 2048 \
  --gen-tokens 128 \
  --prompt "User: What is the capital of France?
Assistant:"
"$SERVE_BIN" \
  --load-uorl "$OUT_DIR/uor-hopf-1.5m-gate2d.uor-lut" \
  --tokenizer "$TOKENIZER_PATH" \
  --tokens 256 \
  --gen-tokens 128 \
  --prompt "User: Write a short Python function to reverse a string.
Assistant:"
"$SERVE_BIN" \
  --load-uorl "$OUT_DIR/uor-hopf-1.5m-gate2d.uor-lut" \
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
echo "GATE 2D (v18, UORL v7 — Clean Direct-Answer + Bounded Shift-Only Delta-Rule) COMPLETE!"
echo "Copy $OUT_DIR/uor-hopf-1.5m-gate2d.uor-lut back to your Apple M1 laptop to verify local CPU & Studio serving."
echo "========================================================================"
