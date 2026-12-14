#!/usr/bin/env bash
# Studio 14 Dec: QK-Norm memory A/B, D1 (pure decay) vs D2 (rank-1 delta), beta_q8 = 128, 2,000 steps on
# recall-synth-16-64-p100 with Arm A's flags + --mem-mode. Gates passed 14 Dec (qk-runs/gates.log, defect.log).
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/qk-runs; S=$O/runs.log; W=$R/qk
stop() { echo "STOPPED: $1" >> $S; echo QKRUN_STOPPED >> $S; exit 1; }
[ "$(git -C $W rev-parse --short HEAD)" = "9cc5480" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
[ "$(sha256sum $T | cut -c1-16)" = "e49e3bf10e2705ee" ] || stop "trainer binary changed"
RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
KQ=$W/experiments/wick-logs/kqprobe/target/release/kqprobe
( cd $W/experiments/wick-logs/recallprobe && cargo build -q --release ) > $O/build-rp.log 2>&1 || stop "build recallprobe"
echo "=== $(date -u +%FT%TZ) head 9cc5480 trainer e49e3bf10e2705ee" >> $S
SD=$D/recall-synth-16-64-p100
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --w-sh-out-init-q10 4096"
run() { # name mem-mode
  echo "=== $1 start $(date -u +%H:%M:%S)" >> $S
  (cd $O && $T $B --mem-mode $2 --tokens-path $SD/train.tokens.u16 --mask-path $SD/train.mask.u8 --stop-at-step 2000 --eval-every 250 --v10-run qkn-$1 --v10-data recall-synth-16-64-p100 --out $O/$1.uor-lut > $O/$1.log 2>&1)
  echo "=== $1 exit=$? end $(date -u +%H:%M:%S)" >> $S
  grep -E "^\[VAL|V10-EXPORT|^Error|^\[WCONV" $O/$1.log | cut -c1-200 >> $S
  if [ -e $O/$1.uor-lut ]; then
    ( sha256sum $O/$1.uor-lut; $RP $O/$1.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64,512 --mem-mode $2; echo "exit=$?" ) > $O/probe-$1.log 2>&1
    grep -E "RECALL L=" $O/probe-$1.log | cut -c1-110 >> $S
    ( sha256sum $O/$1.uor-lut; $KQ $O/$1.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64 --mem-mode $2; echo "exit=$?" ) > $O/kq-$1.log 2>&1
    grep -E "self-check|^exit" $O/kq-$1.log >> $S
  fi
}
run d1 d1
run d2 d2
echo QKRUN_DONE >> $S
