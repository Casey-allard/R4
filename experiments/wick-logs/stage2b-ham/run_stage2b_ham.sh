#!/usr/bin/env bash
# Stage 2B Native Orthogonal Hamilton-Block 2I (Z[phi]) Weight Code
# 5-Arm 2,000-Step Bake-Off & hopf-retained-fibre-test on wick (commit 4d13cdd)
# 3-Line North-Star Alignment:
#   Line 1: Advances Pillar 2 (2I Z[phi] Hamilton), Pillar 1 (INT8 wmma zero-FP), Pillar 3 (--s3-primary), Pillar 5 (1.3125/2.0625 bpw)
#   Line 2: NATIVE (orthogonal Gram==4*I Hamilton 4x4 L(q)D_m, bit-exact Z[phi] integer forward)
#   Line 3: Next native step is UORL v10 + WO-04 WASM SIMD128 export for winner + Stage 3C UOR-ADDR 8x8 tile banks
set -euo pipefail
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W="$R/r4-main"
WL="$W/experiments/wick-logs"
O="$R/stage2b-ham"
GATE_DIR="$O"
mkdir -p "$O"
GATE_LOG="$O/stage2b-ham.log"
rm -f "$GATE_LOG"

. "$WL/gates/lib.sh"
T="$W/uor-r4-native/target/release/uor-r4-cuda-train"
CD="$D/clean_direct"

VBASE="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

nan_count() {
  grep -iEc '([= :,(])(nan|inf|-inf)([ ,;)\]]|$)' "$1" || true
}

HEAD_SHORT=$(git -C "$W" rev-parse --short=7 HEAD)
g_say "=== $(date -u +%FT%TZ) Stage 2B Hamilton-2I 5-Arm Bake-Off start | head=$HEAD_SHORT"
[ "$HEAD_SHORT" = "4d13cdd" ] || g_stop "Expected HEAD=4d13cdd, got $HEAD_SHORT"
pgrep -x uor-r4-cuda-tra > /dev/null && g_stop "Another trainer is already running"

for f in "$T" "$CD/train.tokens.u16" "$CD/train.mask.u8" "$D/tokenizer.json"; do
  [ -s "$f" ] || g_stop "Missing required file: $f"
done

run_arm() {
  local name=$1; shift
  local extra="$*"
  local log="$O/${name}.log"
  local out="$O/${name}.uor-lut"
  g_say "--- $(date -u +%FT%TZ) Launching arm $name ($extra)"
  rm -f "$log" "$out"
  G_WATCH_SECS=30 g_train "$name" "$log" -- bash -c "cd '$O' && exec '$T' $VBASE $extra --tokens-path '$CD/train.tokens.u16' --mask-path '$CD/train.mask.u8' --v10-run 's2bham-$name' --v10-data clean_direct --out '$out'" || g_stop "arm $name failed"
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
  g_say "  $(grep '^\[BAKEOFF-STAGE2B\]' "$log" | head -1 || true)"
  g_say "  $(grep '^\[BAKEOFF-RECON\]' "$log" | tail -1 || true)"
}

run_arm H1-L2        "--weight-code hopf2i-ham1 --hopf-fibre-mode full --tc-trunk"
run_arm H2-L21       "--weight-code hopf2i-ham2 --hopf-fibre-mode full --tc-trunk"
run_arm H2-BaseOnly  "--weight-code hopf2i-ham2 --hopf-fibre-mode base-only --tc-trunk"
run_arm H2-PermFibre "--weight-code hopf2i-ham2 --hopf-fibre-mode permuted --tc-trunk"
run_arm H2-S3P       "--weight-code hopf2i-ham2 --hopf-fibre-mode full --s3-primary --s3-bandlimit 1 --tc-trunk"

g_say "=== $(date -u +%FT%TZ) STAGE2B_HAM_DONE ==="
