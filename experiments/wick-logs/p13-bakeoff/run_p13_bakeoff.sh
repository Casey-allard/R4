#!/usr/bin/env bash
# Pillar 1 + Pillar 3 Native 5-Arm 2,000-Step Bake-Off on wick (commit 26c2e56 on main)
# Supports REUSE_BASE=1 to reuse verified P1-TC-Base.{log,uor-lut,sha256} and rerun the 4 S3 arms.
#   1. P1-TC-Base   : --tc-trunk (export v10 + parity + WO-04)
#   2. P3-S3-L8     : --s3-harmonics-native --s3-bandlimit 8 --tc-trunk
#   3. P3-S3-L1     : --s3-harmonics-native --s3-bandlimit 1 --tc-trunk
#   4. P3-Null-Perm : --s3-harmonics-native --s3-bandlimit 8 --s3-null permuted-class --tc-trunk
#   5. P3-S3B8-L8   : --stage3b-chunk 8 --s3-harmonics-native --s3-bandlimit 8 --tc-trunk
set -uo pipefail
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W="$R/r4-main"
WL="$W/experiments/wick-logs"
O="$R/p13-bakeoff"
GATE_DIR="$O"
mkdir -p "$O"
GATE_LOG="$O/bakeoff.log"

. "$WL/gates/lib.sh"
GATE_W="$W"
GATE_TOKENIZER="$D/tokenizer.json"
GATE_CR="$WL/contract/contract-ref/target/release/contract-ref"
T="$W/uor-r4-native/target/release/uor-r4-cuda-train"
CD="$D/clean_direct"

VBASE="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

p13_say() { echo "$1" | tee -a "$GATE_LOG"; }
p13_stop() { echo "STOPPED: $1" | tee -a "$GATE_LOG"; echo "P13_BAKEOFF_STOPPED $(date -u +%FT%TZ)" >> "$GATE_LOG"; exit 1; }

nan_count() {
  local f=$1
  grep -iEc '([= :,(])(nan|inf|-inf)([ ,;)\]]|$)' "$f" || true
}

HEAD_SHORT=$(git -C "$W" rev-parse --short=7 HEAD)
p13_say "=== $(date -u +%FT%TZ) P13 5-Arm Bake-Off start | head=$HEAD_SHORT | REUSE_BASE=${REUSE_BASE:-0}"
[ "$HEAD_SHORT" = "26c2e56" ] || p13_stop "Expected HEAD=26c2e56, got $HEAD_SHORT"
pgrep -x uor-r4-cuda-tra > /dev/null && p13_stop "Another trainer is already running"

# Build trainer if missing or older than commit 694b838
COMMIT_TS=$(git -C "$W" show -s --format=%ct HEAD)
BIN_TS=0
if [ -x "$T" ]; then
  BIN_TS=$(stat -c %Y "$T" 2>/dev/null || echo 0)
fi
if [ ! -x "$T" ] || [ "$BIN_TS" -lt "$COMMIT_TS" ]; then
  p13_say "[BUILD] Rebuilding uor-r4-cuda-train at $HEAD_SHORT (bin_ts=$BIN_TS < commit_ts=$COMMIT_TS)"
  (cd "$W/uor-r4-native" && CARGO_TARGET_DIR="$W/uor-r4-native/target" cargo build --release -p uor-r4-cuda-train) >> "$GATE_LOG" 2>&1 || p13_stop "cargo build failed"
fi

for f in "$T" "$GATE_CR" "$CD/train.tokens.u16" "$CD/train.mask.u8" "$D/tokenizer.json"; do
  [ -s "$f" ] || p13_stop "Missing required file: $f"
done

# Headerless raw tail slices for contract-ref (deterministic parity check on P1-TC-Base)
if [ ! -s "$O/cd_raw.tokens.u16" ] || [ ! -s "$O/cd_raw.mask.u8" ]; then
  dd if="$CD/train.tokens.u16" of="$O/cd_raw.tokens.u16" bs=64 skip=1 status=none
  dd if="$CD/train.mask.u8" of="$O/cd_raw.mask.u8" bs=64 skip=1 status=none
fi

run_arm() {
  local name=$1 export_v10=$2; shift 2
  local extra="$*"
  local log="$O/${name}.log"
  local out="$O/${name}.uor-lut"
  p13_say "--- $(date -u +%FT%TZ) Launching arm $name ($extra)"
  rm -f "$log" "$out" "$O/${name}.sha256"
  G_WATCH_SECS=30 g_train "$name" "$log" -- bash -c "cd '$O' && exec '$T' $VBASE $extra --tokens-path '$CD/train.tokens.u16' --mask-path '$CD/train.mask.u8' --v10-run 'p13-$name' --v10-data clean_direct --out '$out'" || p13_stop "arm $name failed"
  grep -qE "^\[DONE TRAIN\] 2000 steps " "$log" || p13_stop "arm $name missing DONE TRAIN 2000 steps"
  local nans
  nans=$(nan_count "$log")
  [ "$nans" -eq 0 ] || p13_stop "arm $name hit $nans NaN/Inf line(s)"
  if [ "$export_v10" = "yes" ]; then
    local p
    p=$(g_parity "$log") || p13_stop "arm $name parity failed"
    sha256sum "$out" > "$O/${name}.sha256"
    g_contract_ref "$name" "$out" "$O/cd_raw.tokens.u16" "$O/cd_raw.mask.u8" || p13_stop "arm $name contract-ref failed"
    g_contract "$name" "$out" "$O/cref-${name}/greedy_log.json" || p13_stop "arm $name WO-04 failed"
    sha256sum -c --status "$O/${name}.sha256" || p13_stop "arm $name export mutated"
    p13_say "  arm $name DONE: parity=$p | NaN=0 | $(grep '^\[DONE TRAIN\]' "$log" | tail -1) | $(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)"
  else
    local s3line
    s3line=$(grep '^\[S3-P13\]' "$log" | tail -1 || true)
    p13_say "  arm $name DONE: NaN=0 | $(grep '^\[DONE TRAIN\]' "$log" | tail -1) | $(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)"
    [ -n "$s3line" ] && p13_say "  arm $name S3-P13: $s3line"
  fi
}

if [ "${REUSE_BASE:-0}" = "1" ] && [ -s "$O/P1-TC-Base.log" ] && [ -s "$O/P1-TC-Base.sha256" ] && grep -qE "^\[DONE TRAIN\] 2000 steps " "$O/P1-TC-Base.log"; then
  p_reuse=$(g_parity "$O/P1-TC-Base.log") || p13_stop "reused P1-TC-Base parity failed"
  p13_say "--- $(date -u +%FT%TZ) Reusing verified P1-TC-Base (parity=$p_reuse | $(grep -E '^\[VAL +step= *2000/' "$O/P1-TC-Base.log" | tail -1))"
else
  run_arm P1-TC-Base   yes "--tc-trunk"
fi
run_arm P3-S3-L8     no  "--s3-harmonics-native --s3-bandlimit 8 --tc-trunk"
run_arm P3-S3-L1     no  "--s3-harmonics-native --s3-bandlimit 1 --tc-trunk"
run_arm P3-Null-Perm no  "--s3-harmonics-native --s3-bandlimit 8 --s3-null permuted-class --tc-trunk"
run_arm P3-S3B8-L8   no  "--stage3b-chunk 8 --s3-harmonics-native --s3-bandlimit 8 --tc-trunk"

p13_say "=== $(date -u +%FT%TZ) Summary Table"
p13_say "| Arm | Val2000 NLL | BPB | Train tok/s | Wall s | dhmem | d_qk | NaN | Extra |"
p13_say "|---|---|---|---|---|---|---|---|---|"
for name in P1-TC-Base P3-S3-L8 P3-S3-L1 P3-Null-Perm P3-S3B8-L8; do
  log="$O/${name}.log"
  val_line=$(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)
  done_line=$(grep '^\[DONE TRAIN\]' "$log" | tail -1)
  vnll=$(echo "$val_line" | grep -oE 'NLL=[0-9.]+' | cut -d= -f2)
  vbpb=$(echo "$val_line" | grep -oE 'est_BPB=[0-9.]+' | cut -d= -f2)
  wall=$(echo "$done_line" | grep -oE 'in [0-9.]+s' | awk '{print $2}' | tr -d 's')
  tps=$(echo "$done_line" | grep -oE '\([0-9]+ train tok/s\)' | grep -oE '[0-9]+')
  dh=$(g_fuse "$log" dhmem)
  dq=$(g_fuse "$log" d_qk)
  nans=$(nan_count "$log")
  extra=""
  if [ -s "$O/${name}.sha256" ]; then
    wo_line=$(grep -E 'pass' "$O/contract-${name}.log" 2>/dev/null | tail -1 || true)
    extra="WO-04=pass parity=$(g_parity "$log") $wo_line"
  elif grep -q '^\[S3-P13\]' "$log"; then
    extra=$(grep '^\[S3-P13\]' "$log" | tail -1)
  fi
  p13_say "| $name | $vnll | $vbpb | $tps | $wall | $dh | $dq | $nans | $extra |"
done
p13_say "P13_BAKEOFF_DONE $(date -u +%FT%TZ)"
