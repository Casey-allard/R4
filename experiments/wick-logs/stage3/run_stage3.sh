#!/usr/bin/env bash
# Stage 3 (R4-on-R4) 7-Arm Bake-Off on wick:
#   F12       : 12 flat blocks (12.0 active blocks/tok, reference; exports v10 + WO-04)
#   F8        : 8 flat blocks  (8.0 active blocks/tok, equal-FLOP control; exports v10 + WO-04)
#   F9        : 9 flat blocks  (9.0 active blocks/tok, equal-FLOP control; exports v10 + WO-04)
#   S3A-Gate  : 6 trunk + 6 causal-gated @ p=0.333333 (8.0 avg active blocks/tok)
#   S3A-Rand  : 6 trunk + 6 random @ p=0.333333       (8.0 avg active blocks/tok)
#   S3B-Chunk4: (3,6,3) stride=4                      (7.5 avg active blocks/tok)
#   S3B-Chunk8: (4,4,4) stride=8                      (8.5 avg active blocks/tok)
set -uo pipefail
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W="$R/stage3"
WL="$W/experiments/wick-logs"
GATE_DIR="$R/stage3-runs"
mkdir -p "$GATE_DIR"
GATE_LOG="$GATE_DIR/stage3.log"
O="$GATE_DIR"

. "$WL/gates/lib.sh"
GATE_W="$W"
GATE_TOKENIZER="$D/tokenizer.json"
GATE_CR="$WL/contract/contract-ref/target/release/contract-ref"
T="$W/uor-r4-native/target/release/uor-r4-cuda-train"
CD="$D/clean_direct"

VBASE="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

s3_say() { echo "$1" | tee -a "$GATE_LOG"; }
s3_stop() { echo "STOPPED: $1" | tee -a "$GATE_LOG"; echo "STAGE3_STOPPED" >> "$GATE_LOG"; exit 1; }

s3_say "=== $(date -u +%FT%TZ) Stage 3 Bake-Off start | head=$(git -C "$W" rev-parse --short=7 HEAD)"
pgrep -x uor-r4-cuda-tra > /dev/null && s3_stop "Another trainer is already running"

for f in "$T" "$GATE_CR" "$CD/train.tokens.u16" "$CD/train.mask.u8" "$D/tokenizer.json"; do
  [ -s "$f" ] || s3_stop "Missing required file: $f"
done

# Headerless raw tail slices for contract-ref (deterministic parity check on F12/F8/F9)
if [ ! -s "$O/cd_raw.tokens.u16" ] || [ ! -s "$O/cd_raw.mask.u8" ]; then
  dd if="$CD/train.tokens.u16" of="$O/cd_raw.tokens.u16" bs=64 skip=1 status=none
  dd if="$CD/train.mask.u8" of="$O/cd_raw.mask.u8" bs=64 skip=1 status=none
fi

run_arm() {
  local name=$1 export_v10=$2; shift 2
  local extra="$*"
  local log="$O/${name}.log"
  local out="$O/${name}.uor-lut"
  s3_say "--- $(date -u +%FT%TZ) Launching arm $name ($extra)"
  rm -f "$log" "$out"
  G_WATCH_SECS=30 g_train "$name" "$log" -- bash -c "cd '$O' && exec '$T' $VBASE $extra --tokens-path '$CD/train.tokens.u16' --mask-path '$CD/train.mask.u8' --v10-run 'stage3-$name' --v10-data clean_direct --out '$out'" || s3_stop "arm $name failed"
  grep -qE "^\[DONE TRAIN\] 2000 steps " "$log" || s3_stop "arm $name missing DONE TRAIN 2000 steps"
  if [ "$export_v10" = "yes" ]; then
    local p
    p=$(g_parity "$log") || s3_stop "arm $name parity failed"
    sha256sum "$out" > "$O/${name}.sha256"
    g_contract_ref "$name" "$out" "$O/cd_raw.tokens.u16" "$O/cd_raw.mask.u8" || s3_stop "arm $name contract-ref failed"
    g_contract "$name" "$out" "$O/cref-${name}/greedy_log.json" || s3_stop "arm $name WO-04 failed"
    sha256sum -c --status "$O/${name}.sha256" || s3_stop "arm $name export mutated"
    s3_say "  arm $name DONE: parity=$p | $(grep 'DONE TRAIN' "$log") | $(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)"
  else
    s3_say "  arm $name DONE: $(grep 'DONE TRAIN' "$log") | $(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)"
  fi
}

run_arm F12      yes ""
run_arm F8       yes "--num-blocks 8"
run_arm F9       yes "--num-blocks 9"
run_arm S3A-Gate no  "--stage3a-split-block 6 --stage3a-target-frac 0.333333 --stage3a-mode gate"
run_arm S3A-Rand no  "--stage3a-split-block 6 --stage3a-target-frac 0.333333 --stage3a-mode random"
run_arm S3B-Chunk4 no "--stage3b-layout 3,6,3 --stage3b-stride 4"
run_arm S3B-Chunk8 no "--stage3b-layout 4,4,4 --stage3b-stride 8"

s3_say "=== $(date -u +%FT%TZ) Summary Table"
s3_say "| Arm | Val2000 NLL | BPB | Train tok/s | Wall s | dhmem | d_qk | Extra |"
for name in F12 F8 F9 S3A-Gate S3A-Rand S3B-Chunk4 S3B-Chunk8; do
  log="$O/${name}.log"
  val_line=$(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)
  done_line=$(grep '^\[DONE TRAIN\]' "$log" | tail -1)
  vnll=$(echo "$val_line" | grep -oE 'NLL=[0-9.]+' | cut -d= -f2)
  vbpb=$(echo "$val_line" | grep -oE 'est_BPB=[0-9.]+' | cut -d= -f2)
  wall=$(echo "$done_line" | grep -oE 'in [0-9.]+s' | awk '{print $2}' | tr -d 's')
  tps=$(echo "$done_line" | grep -oE '\([0-9]+ train tok/s\)' | grep -oE '[0-9]+')
  dh=$(g_fuse "$log" dhmem)
  dq=$(g_fuse "$log" d_qk)
  extra=""
  if [ -s "$O/${name}.sha256" ]; then
    extra="WO-04=12/12 parity=$(g_parity "$log")"
  elif grep -q '^\[STAGE3A-VAL' "$log"; then
    extra=$(grep '^\[STAGE3A-VAL' "$log" | tail -1)
  elif grep -q '^\[STAGE3B' "$log"; then
    extra=$(grep '^\[STAGE3B' "$log" | tail -1)
  fi
  s3_say "| $name | $vnll | $vbpb | $tps | $wall | $dh | $dq | $extra |"
done
s3_say "STAGE3_DONE $(date -u +%FT%TZ)"
