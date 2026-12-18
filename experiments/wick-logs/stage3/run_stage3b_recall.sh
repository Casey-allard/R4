#!/usr/bin/env bash
# Stage 3B Recall + Joint PL2 Validation on wick:
#   Part 1 (recall-interleaved-16-512, VBASE 2,000 steps): R-F9, R-S3B8, R-F12
#   Part 2 (mixcur-phaselock-v2-106k PL2, VBASE 2,000 steps): PL2-F9, PL2-S3B8
set -uo pipefail
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W="$R/stage3"
WL="$W/experiments/wick-logs"
GATE_DIR="$R/stage3-recall-runs"
mkdir -p "$GATE_DIR"
GATE_LOG="$GATE_DIR/recall.log"
O="$GATE_DIR"

. "$WL/gates/lib.sh"
GATE_W="$W"
GATE_TOKENIZER="$D/tokenizer.json"
GATE_CR="$WL/contract/contract-ref/target/release/contract-ref"
GATE_RP="$WL/recallprobe/target/release/recallprobe"
T="$W/uor-r4-native/target/release/uor-r4-cuda-train"
CD="$D/clean_direct"
RI="$D/recall-interleaved-16-512"
PL2="$D/mixcur-phaselock-v2-106k"

VBASE="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

s3r_say() { echo "$1" | tee -a "$GATE_LOG"; }
s3r_stop() { echo "STOPPED: $1" | tee -a "$GATE_LOG"; echo "STAGE3B_RECALL_STOPPED" >> "$GATE_LOG"; exit 1; }

s3r_say "=== $(date -u +%FT%TZ) Stage 3B Recall + PL2 Validation start | head=$(git -C "$W" rev-parse --short=7 HEAD)"
pgrep -x uor-r4-cuda-tra > /dev/null && s3r_stop "Another trainer is already running"

for f in "$T" "$GATE_CR" "$GATE_RP" "$CD/train.tokens.u16" "$CD/train.mask.u8" "$RI/train.tokens.u16" "$RI/train.mask.u8" "$PL2/train.tokens.u16" "$PL2/train.mask.u8" "$D/tokenizer.json"; do
  [ -s "$f" ] || s3r_stop "Missing required file: $f"
done

if [ ! -s "$O/cd_raw.tokens.u16" ] || [ ! -s "$O/cd_raw.mask.u8" ]; then
  dd if="$CD/train.tokens.u16" of="$O/cd_raw.tokens.u16" bs=64 skip=1 status=none
  dd if="$CD/train.mask.u8" of="$O/cd_raw.mask.u8" bs=64 skip=1 status=none
fi

run_arm() {
  local name=$1 data_dir=$2 data_name=$3 planted=$4; shift 4
  local extra="$*"
  local log="$O/${name}.log"
  local out="$O/${name}.uor-lut"
  s3r_say "--- $(date -u +%FT%TZ) Launching arm $name ($data_name | $extra)"
  rm -f "$log" "$out"
  G_WATCH_SECS=30 g_train "$name" "$log" -- bash -c "cd '$O' && exec '$T' $VBASE $extra --tokens-path '$data_dir/train.tokens.u16' --mask-path '$data_dir/train.mask.u8' --v10-run 'stage3b-$name' --v10-data '$data_name' --out '$out'" || s3r_stop "arm $name failed"
  grep -qE "^\[DONE TRAIN\] 2000 steps " "$log" || s3r_stop "arm $name missing DONE TRAIN 2000 steps"
  local dh
  dh=$(g_fuse "$log" dhmem)
  [ "$dh" = 0 ] || s3r_stop "arm $name dhmem=$dh > 0"
  local p
  p=$(g_parity "$log") || s3r_stop "arm $name parity failed"
  sha256sum "$out" > "$O/${name}.sha256"
  g_contract_ref "$name" "$out" "$O/cd_raw.tokens.u16" "$O/cd_raw.mask.u8" || s3r_stop "arm $name contract-ref failed"
  g_contract "$name" "$out" "$O/cref-${name}/greedy_log.json" || s3r_stop "arm $name WO-04 failed"
  if [ "$planted" = "yes" ]; then
    g_contract_planted "$name" "$out" "$O/cref-${name}/greedy_log.json" || s3r_stop "arm $name planted defects failed"
  fi
  sha256sum -c --status "$O/${name}.sha256" || s3r_stop "arm $name export mutated"
  g_recallprobe "$name" "$out" "$O/cd_raw.tokens.u16" v11f || s3r_stop "arm $name recallprobe failed"
  s3r_say "  arm $name DONE: parity=$p | $(grep 'DONE TRAIN' "$log") | $(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)"
  grep '^\[RECALL ' "$O/probe-${name}.log" | tee -a "$GATE_LOG"
}

run_arm R-F9     "$RI"  "recall-interleaved-16-512" no  "--num-blocks 9"
run_arm R-S3B8   "$RI"  "recall-interleaved-16-512" yes "--stage3b-layout 4,4,4 --stage3b-stride 8"

# Guard: pause for diagnosis if R-S3B8 collapses across L=16..128 (< 20% M-alt)
r_s3b_collapse=$(awk '/^\[RECALL L= *(16|64|128)\]/ {
  m = $0; sub(/.*M= */, "", m); sub(/ .*/, "", m);
  a = $0; sub(/.*alt\(v unseen\)= */, "", a); sub(/ .*/, "", a);
  if ((m - a) >= 20.0) ok++
} END { print (ok == 0 ? 1 : 0) }' "$O/probe-R-S3B8.log")
if [ "$r_s3b_collapse" = 1 ]; then
  s3r_stop "R-S3B8 collapsed (<20% M-alt across L=16..128) on recall-interleaved-16-512; pausing for diagnosis"
fi

run_arm R-F12    "$RI"  "recall-interleaved-16-512" no  ""
run_arm PL2-F9   "$PL2" "mixcur-phaselock-v2-106k"  no  "--num-blocks 9"
run_arm PL2-S3B8 "$PL2" "mixcur-phaselock-v2-106k"  yes "--stage3b-layout 4,4,4 --stage3b-stride 8"

s3r_say "=== $(date -u +%FT%TZ) Summary Table"
s3r_say "| Arm | Dataset | Val2000 NLL | BPB | Train tok/s | Wall s | dhmem | d_qk | Recall M-alt (16/64/128/256/512) | Parity |"
for item in "R-F9:recall" "R-S3B8:recall" "R-F12:recall" "PL2-F9:PL2" "PL2-S3B8:PL2"; do
  name=${item%%:*}; ds=${item#*:}
  log="$O/${name}.log"
  val_line=$(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)
  done_line=$(grep '^\[DONE TRAIN\]' "$log" | tail -1)
  vnll=$(echo "$val_line" | grep -oE 'NLL=[0-9.]+' | cut -d= -f2)
  vbpb=$(echo "$val_line" | grep -oE 'est_BPB=[0-9.]+' | cut -d= -f2)
  wall=$(echo "$done_line" | grep -oE 'in [0-9.]+s' | awk '{print $2}' | tr -d 's')
  tps=$(echo "$done_line" | grep -oE '\([0-9]+ train tok/s\)' | grep -oE '[0-9]+')
  dh=$(g_fuse "$log" dhmem)
  dq=$(g_fuse "$log" d_qk)
  p=$(g_parity "$log")
  rec=$(awk '/^\[RECALL L=/ {
    m = $0; sub(/.*M= */, "", m); sub(/ .*/, "", m);
    a = $0; sub(/.*alt\(v unseen\)= */, "", a); sub(/ .*/, "", a);
    printf "%s%.1f", (n++ ? " / " : ""), (m - a)
  }' "$O/probe-${name}.log")
  s3r_say "| $name | $ds | $vnll | $vbpb | $tps | $wall | $dh | $dq | $rec | $p |"
done
s3r_say "STAGE3B_RECALL_DONE $(date -u +%FT%TZ)"
