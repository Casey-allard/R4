#!/usr/bin/env bash
# Pillar 3 Primary S3 Operator (W=64, L_max=1) vs P1-TC-Base
# 2-Arm 2,000-Step recall-interleaved-16-512 Bake-Off on wick (commit 10ad4bd)
# 3-Line North-Star Alignment:
#   Line 1: Advances Pillar 1 (tc-trunk), Pillar 2 (2I/S3), Pillar 3 (S3 9-class + Lie rotor), Pillar 4 (V11-F O(1) mem)
#   Line 2: NATIVE (pure-integer GPU==CPU==Browser WASM SIMD128 export parity)
#   Line 3: Next native step is Stage 2B 2I Hopf weight packing + Stage 3C UOR-ADDR 8x8 tile banks
set -euo pipefail
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W="$R/r4-main"
WL="$W/experiments/wick-logs"
O="$R/p13-recall"
GATE_DIR="$O"
mkdir -p "$O"
GATE_LOG="$O/recall.log"
rm -f "$GATE_LOG"

. "$WL/gates/lib.sh"
GATE_W="$W"
GATE_TOKENIZER="$D/tokenizer.json"
GATE_CR="$WL/contract/contract-ref/target/release/contract-ref"
GATE_RP="$WL/recallprobe/target/release/recallprobe"
GATE_KQ="$WL/kqprobe/target/release/kqprobe"
T="$W/uor-r4-native/target/release/uor-r4-cuda-train"
CD="$D/clean_direct"
REC="$D/recall-interleaved-16-512"
TAIL_TOK="$R/p13-export/tail.tokens.u16"
TAIL_MSK="$R/p13-export/tail.mask.u8"

VBASE="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

nan_count() {
  grep -iEc '([= :,(])(nan|inf|-inf)([ ,;)\]]|$)' "$1" || true
}

HEAD_SHORT=$(git -C "$W" rev-parse --short=7 HEAD)
g_say "=== $(date -u +%FT%TZ) P13 Recall 2-Arm Bake-Off start | head=$HEAD_SHORT"
[ "$HEAD_SHORT" = "10ad4bd" ] || g_stop "Expected HEAD=10ad4bd, got $HEAD_SHORT"
pgrep -x uor-r4-cuda-tra > /dev/null && g_stop "Another trainer is already running"

for f in "$T" "$GATE_CR" "$GATE_RP" "$GATE_KQ" "$REC/train.tokens.u16" "$REC/train.mask.u8" "$CD/train.tokens.u16" "$TAIL_TOK" "$TAIL_MSK" "$D/tokenizer.json"; do
  [ -s "$f" ] || g_stop "Missing required file: $f"
done

run_arm() {
  local name=$1; shift
  local extra="$*"
  local log="$O/${name}.log"
  local out="$O/${name}.uor-lut"
  g_say "--- $(date -u +%FT%TZ) Launching arm $name ($extra)"
  rm -f "$log" "$out"
  G_WATCH_SECS=30 g_train "$name" "$log" -- bash -c "cd '$O' && exec '$T' $VBASE $extra --tokens-path '$REC/train.tokens.u16' --mask-path '$REC/train.mask.u8' --v10-run 'p13rec-$name' --v10-data recall-interleaved-16-512 --out '$out'" || g_stop "arm $name failed"
  grep -qE "^\[DONE TRAIN\] 2000 steps " "$log" || g_stop "arm $name missing DONE TRAIN 2000 steps"
  local nans dh dv dq dc par sha0 sha1
  nans=$(nan_count "$log")
  [ "$nans" -eq 0 ] || g_stop "arm $name hit $nans NaN/Inf line(s)"
  dh=$(g_fuse "$log" dhmem)
  dv=$(g_fuse "$log" d_v)
  dq=$(g_fuse "$log" d_qk)
  dc=$(g_fuse "$log" d_carrier)
  [ "$dh" -le 1000 ] || g_stop "arm $name hit dhmem=$dh (> 1000)"
  par=$(g_parity "$log")
  [ "$par" != "FAIL" ] || g_stop "arm $name parity check FAILED"
  sha0=$(sha256sum "$out" | awk '{print $1}')
  g_say "  arm $name TRAIN OK: par=$par sha256=$sha0 NaN=0 fuses(dhmem=$dh,d_v=$dv,d_qk=$dq,d_carrier=$dc)"
  g_say "  $(grep '^\[DONE TRAIN\]' "$log" | tail -1)"
  g_say "  $(grep -E '^\[VAL +step= *2000/' "$log" | tail -1)"

  # Probes & WO-04 browser contract
  g_recallprobe "$name" "$out" "$CD/train.tokens.u16" v11f || g_stop "recallprobe $name failed"
  g_kqprobe "$name" "$out" "$CD/train.tokens.u16" v11f || g_stop "kqprobe $name failed"
  g_contract_ref "$name" "$out" "$TAIL_TOK" "$TAIL_MSK" || g_stop "contract-ref $name failed"
  g_contract "$name" "$out" "$O/cref-$name/greedy_log.json" || g_stop "WO-04 contract $name failed"
  sha1=$(sha256sum "$out" | awk '{print $1}')
  [ "$sha0" = "$sha1" ] || g_stop "arm $name SHA-256 drifted during probes/contract ($sha0 != $sha1)"
  g_say "  arm $name INTEGRITY OK: sha256 unchanged ($sha1)"
}

run_arm R1-TC-Base    "--tc-trunk"
run_arm R2-P3P-L1-W64 "--s3-primary --s3-bandlimit 1 --tc-trunk"

g_say "=== $(date -u +%FT%TZ) P13_RECALL_DONE ==="
