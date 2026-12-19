#!/usr/bin/env bash
# Stage 3C: UOR-ADDR 0.41 bpw Cl(0,6) 64-sym Tile Bank QAT & 2Ix2I 14,400 Product-Key MoE
# 3-Arm 2,000-Step Bake-Off on wick (commit 86fbd1d)
# 3-Line North-Star Alignment:
#   Line 1: Advances Pillar 5 (0.41 bpw raw UOR-ADDR + 14,400 2Ix2I = 11.32B addressable), Pillars 1-4
#   Line 2: NATIVE (exact Cl(0,6) 64-sym INT8 wmma + 2I Hamilton rotated deltas, 0 FP ops in PTX)
#   Line 3: Next native step is Phase 2 (1-day 4090 training levers) & Stage 3C .uort OPFS streaming
set -euo pipefail
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W="$R/r4-main"
WL="$W/experiments/wick-logs"
O="$R/stage3c"
GATE_DIR="$O"
mkdir -p "$O"
GATE_LOG="$O/stage3c.log"
rm -f "$GATE_LOG"

. "$WL/gates/lib.sh"
T="$W/uor-r4-native/target/release/uor-r4-cuda-train"
CD="$D/clean_direct"

VBASE="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

nan_count() {
  grep -iEc '([= :,(])(nan|inf|-inf)([ ,;)\]]|$)' "$1" || true
}

HEAD_SHORT=$(git -C "$W" rev-parse --short=7 HEAD)
g_say "=== $(date -u +%FT%TZ) Stage 3C 3-Arm Bake-Off start | head=$HEAD_SHORT"
[ "$HEAD_SHORT" = "86fbd1d" ] || g_stop "Expected HEAD=86fbd1d, got $HEAD_SHORT"
pgrep -x uor-r4-cuda-tra > /dev/null && g_stop "Another trainer is already running"

run_arm() {
  local name=$1; shift
  local extra="$*"
  local log="$O/${name}.log"
  local out="$O/${name}.uor-lut"
  g_say "--- $(date -u +%FT%TZ) Launching arm $name ($extra)"
  rm -f "$log" "$out"
  G_WATCH_SECS=30 g_train "$name" "$log" -- bash -c "cd '$O' && exec '$T' $VBASE $extra --tokens-path '$CD/train.tokens.u16' --mask-path '$CD/train.mask.u8' --v10-run 's3c-$name' --v10-data clean_direct --out '$out'" || g_stop "arm $name failed"
  grep -qE "^\[DONE TRAIN\] 2000 steps " "$log" || g_stop "arm $name missing DONE TRAIN 2000 steps"
  local nans dh dv dq dc
  nans=$(nan_count "$log")
  [ "$nans" -eq 0 ] || g_stop "arm $name hit $nans NaN/Inf line(s)"
  dh=$(g_fuse "$log" dhmem)
  dv=$(g_fuse "$log" d_v)
  dq=$(g_fuse "$log" d_qk)
  dc=$(g_fuse "$log" d_carrier)
  [ "$dh" -le 1000 ] || g_stop "arm $name hit dhmem=$dh (> 1000)"
  g_say "  arm $name DONE: NaN=0 fuses(dhmem=$dh,d_v=$dv,d_qk=$dq,d_carrier=$dc)"
  g_say "  $(grep '^\[DONE TRAIN\]' "$log" | tail -1)"
  g_say "  $(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)"
  grep -E '^\[(BAKEOFF-STAGE2B|BAKEOFF-RECON|STAGE3C)' "$log" | tail -n 6 | while read -r l; do g_say "  $l"; done || true
}

run_arm S3C-Tile-041 "--weight-code uor-addr --tc-trunk"
run_arm S3C-2I2I-14K "--weight-code hopf2i-ham2 --moe-2i2i --tc-trunk"
run_arm S3C-Full     "--weight-code uor-addr --moe-2i2i --s3-primary --s3-bandlimit 1 --tc-trunk"

g_say "=== $(date -u +%FT%TZ) STAGE3C_DONE ==="
