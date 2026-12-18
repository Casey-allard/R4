#!/usr/bin/env bash
# Pillar 3 Primary S3 Operator (W=64, dedicated W_q[8..71], cubic rational) 4-Arm 2,000-Step Bake-Off on wick
#   1. P3P-L8-W64      : --s3-primary --s3-bandlimit 8 --tc-trunk
#   2. P3P-L1-W64      : --s3-primary --s3-bandlimit 1 --tc-trunk
#   3. P3P-Null-W64    : --s3-primary --s3-bandlimit 8 --s3-null permuted-class-live --tc-trunk
#   4. P3P-S3B8-L8-W64 : --stage3b-chunk 8 --s3-primary --s3-bandlimit 8 --tc-trunk
set -uo pipefail
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W="$R/r4-main"
WL="$W/experiments/wick-logs"
O="$R/p13-primary"
GATE_DIR="$O"
mkdir -p "$O"
GATE_LOG="$O/primary.log"

. "$WL/gates/lib.sh"
GATE_W="$W"
GATE_TOKENIZER="$D/tokenizer.json"
T="$W/uor-r4-native/target/release/uor-r4-cuda-train"
CD="$D/clean_direct"

VBASE="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

p3p_say() { echo "$1" | tee -a "$GATE_LOG"; }
p3p_stop() { echo "STOPPED: $1" | tee -a "$GATE_LOG"; echo "P13_PRIMARY_STOPPED $(date -u +%FT%TZ)" >> "$GATE_LOG"; exit 1; }

nan_count() {
  local f=$1
  grep -iEc '([= :,(])(nan|inf|-inf)([ ,;)\]]|$)' "$f" || true
}

HEAD_SHORT=$(git -C "$W" rev-parse --short=7 HEAD)
p3p_say "=== $(date -u +%FT%TZ) P13 Primary S3 (W=64) 4-Arm Bake-Off start | head=$HEAD_SHORT"
if [ -n "${EXPECTED_HEAD:-}" ]; then
  [ "$HEAD_SHORT" = "$EXPECTED_HEAD" ] || p3p_stop "Expected HEAD=$EXPECTED_HEAD, got $HEAD_SHORT"
fi
pgrep -x uor-r4-cuda-tra > /dev/null && p3p_stop "Another trainer is already running"

COMMIT_TS=$(git -C "$W" show -s --format=%ct HEAD)
BIN_TS=0
if [ -x "$T" ]; then
  BIN_TS=$(stat -c %Y "$T" 2>/dev/null || echo 0)
fi
if [ ! -x "$T" ] || [ "$BIN_TS" -lt "$COMMIT_TS" ]; then
  p3p_say "[BUILD] Rebuilding uor-r4-cuda-train at $HEAD_SHORT (bin_ts=$BIN_TS < commit_ts=$COMMIT_TS)"
  (cd "$W/uor-r4-native" && CARGO_TARGET_DIR="$W/uor-r4-native/target" cargo build --release -p uor-r4-cuda-train) >> "$GATE_LOG" 2>&1 || p3p_stop "cargo build failed"
fi

for f in "$T" "$CD/train.tokens.u16" "$CD/train.mask.u8" "$D/tokenizer.json"; do
  [ -s "$f" ] || p3p_stop "Missing required file: $f"
done

run_arm() {
  local name=$1; shift
  local extra="$*"
  local log="$O/${name}.log"
  local out="$O/${name}.uor-lut"
  p3p_say "--- $(date -u +%FT%TZ) Launching arm $name ($extra)"
  rm -f "$log" "$out"
  G_WATCH_SECS=30 g_train "$name" "$log" -- bash -c "cd '$O' && exec '$T' $VBASE $extra --tokens-path '$CD/train.tokens.u16' --mask-path '$CD/train.mask.u8' --v10-run 'p13pri-$name' --v10-data clean_direct --out '$out'" || p3p_stop "arm $name failed"
  grep -qE "^\[DONE TRAIN\] 2000 steps " "$log" || p3p_stop "arm $name missing DONE TRAIN 2000 steps"
  local nans
  nans=$(nan_count "$log")
  [ "$nans" -eq 0 ] || p3p_stop "arm $name hit $nans NaN/Inf line(s)"
  local dh
  dh=$(g_fuse "$log" dhmem)
  [ "$dh" -le 1000 ] || p3p_stop "arm $name hit dhmem=$dh (> 1000)"
  local s3line
  s3line=$(grep '^\[S3-P13' "$log" | tail -1 || true)
  p3p_say "  arm $name DONE: NaN=0 dhmem=$dh | $(grep '^\[DONE TRAIN\]' "$log" | tail -1) | $(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)"
  [ -n "$s3line" ] && p3p_say "  arm $name S3-P13: $s3line"
}

run_arm P3P-L8-W64      "--s3-primary --s3-bandlimit 8 --tc-trunk"
run_arm P3P-L1-W64      "--s3-primary --s3-bandlimit 1 --tc-trunk"
run_arm P3P-Null-W64    "--s3-primary --s3-bandlimit 8 --s3-null permuted-class-live --tc-trunk"
run_arm P3P-S3B8-L8-W64 "--stage3b-chunk 8 --s3-primary --s3-bandlimit 8 --tc-trunk"

p3p_say "=== $(date -u +%FT%TZ) Summary Table"
p3p_say "| Arm | Val2000 NLL | BPB | Train tok/s | Wall s | dhmem | d_v | d_qk | NaN | S3-P13 step=2000 |"
p3p_say "|---|---|---|---|---|---|---|---|---|---|"
for name in P3P-L8-W64 P3P-L1-W64 P3P-Null-W64 P3P-S3B8-L8-W64; do
  log="$O/${name}.log"
  val_line=$(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)
  done_line=$(grep '^\[DONE TRAIN\]' "$log" | tail -1)
  vnll=$(echo "$val_line" | grep -oE 'NLL=[0-9.]+' | cut -d= -f2)
  vbpb=$(echo "$val_line" | grep -oE 'est_BPB=[0-9.]+' | cut -d= -f2)
  wall=$(echo "$done_line" | grep -oE 'in [0-9.]+s' | awk '{print $2}' | tr -d 's')
  tps=$(echo "$done_line" | grep -oE '\([0-9]+ train tok/s\)' | grep -oE '[0-9]+')
  dh=$(g_fuse "$log" dhmem)
  dv=$(g_fuse "$log" d_v)
  dq=$(g_fuse "$log" d_qk)
  nans=$(nan_count "$log")
  s3line=$(grep '^\[S3-P13' "$log" | tail -1 || true)
  p3p_say "| $name | $vnll | $vbpb | $tps | $wall | $dh | $dv | $dq | $nans | $s3line |"
done
p3p_say "P13_PRIMARY_DONE $(date -u +%FT%TZ)"
