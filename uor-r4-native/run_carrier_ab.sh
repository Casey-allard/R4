#!/usr/bin/env bash
# carrier-grad-fix (P1): gradient check, then clamp saturation on the v19 control checkpoint, then a
# 1,000-step A/B on the Gate 2E / pair7k settings. Every P1 option is off by default; arm A is the v19
# control and should reproduce the first 1,000 steps of pair7k/v19_control.log.
#
#   0. build                     cargo build --release (needs nvcc)
#   1. gradcheck.log             --grad-check: finite differences vs the backward kernels, 2-block chain.
#                                STOPS here unless the exact+norm arm matches (RESULT line).
#   2. sat_ckpt.log              v19 control checkpoint, 20 warmup steps, [P1] saturation and w_conv lines.
#   3. A_v19.log                 no P1 flags
#      B_exact.log               --carrier-exact-bwd
#      C_exact_norm.log          --carrier-exact-bwd --norm-true-scale
#
# Usage: bash run_carrier_ab.sh            (from the uor-r4-native folder of a carrier-grad-fix checkout)
set -uo pipefail
D=${D:-/mnt/nvme2tb/claude/uor-native/data}
O=${O:-/mnt/nvme2tb/claude/uor-native/carrier-ab-out}
CKPT=${CKPT:-/mnt/nvme2tb/claude/uor-native/pair7k-out/v19_control.uor-lut}
BIN=./target/release/uor-r4-cuda-train
mkdir -p "$O"

echo "=== build $(date -u +%H:%M:%S) commit $(git rev-parse --short HEAD)" | tee -a "$O/summary.log"
if ! cargo build --release -p uor-r4-cuda-train > "$O/build.log" 2>&1; then
  echo "=== BUILD FAILED (see build.log); stopping" | tee -a "$O/summary.log"; exit 1
fi

echo "=== gradcheck start $(date -u +%H:%M:%S)" | tee -a "$O/summary.log"
$BIN --grad-check --tier 6m > "$O/gradcheck.log" 2>&1
rc=$?
grep -E '^\[GRADCHECK\] (RESULT|clamp-stats)' "$O/gradcheck.log" | tee -a "$O/summary.log"
if [ $rc -ne 0 ] || ! grep -q 'RESULT: exact+norm matches finite differences' "$O/gradcheck.log"; then
  echo "=== gradcheck did not pass (exit=$rc); stopping before any training" | tee -a "$O/summary.log"; exit 1
fi

COMMON=(--gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8
        --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30)

if [ -f "$CKPT" ]; then
  echo "=== sat_ckpt start $(date -u +%H:%M:%S) ckpt=$CKPT" | tee -a "$O/summary.log"
  $BIN "${COMMON[@]}" --resume "$CKPT" --steps 20000 --stop-at-step 20 --eval-every 100000 --diag-every 20 \
      --out "$O/sat_ckpt.uor-lut" > "$O/sat_ckpt.log" 2>&1
  echo "=== sat_ckpt exit=$? end $(date -u +%H:%M:%S)" | tee -a "$O/summary.log"
else
  echo "=== sat_ckpt skipped: $CKPT not found" | tee -a "$O/summary.log"
fi

run() { local name=$1; shift
  echo "=== ARM $name start $(date -u +%H:%M:%S) flags: $*" | tee -a "$O/summary.log"
  $BIN "${COMMON[@]}" --steps 20000 --stop-at-step 1000 --eval-every 250 --diag-every 100 "$@" \
      --out "$O/$name.uor-lut" > "$O/$name.log" 2>&1
  echo "=== ARM $name exit=$? end $(date -u +%H:%M:%S)" | tee -a "$O/summary.log"
}
run A_v19
run B_exact --carrier-exact-bwd
run C_exact_norm --carrier-exact-bwd --norm-true-scale
echo AB_DONE | tee -a "$O/summary.log"
