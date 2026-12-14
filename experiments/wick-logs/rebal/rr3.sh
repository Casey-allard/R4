#!/usr/bin/env bash
# Studio 14 Dec, third round: rerun the two 100%-recall arms to 2,000 steps with --eval-every 250 (approved by
# Studio/Casey: the trainer's early-stop gate fires only when step >= 500 && step == eval_every, a bar calibrated
# for prose). Waits for rr2.sh (arm C + its probe) to end, reuses the 54c95ab binary, then probes both exports.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/rr3-runs; mkdir -p $O; S=$O/runs.log; W=$R/rr
stop() { echo "STOPPED: $1" >> $S; echo RR3_STOPPED >> $S; exit 1; }
until grep -qE 'RR2_DONE|RR2_STOPPED' $R/rr2-runs/runs.log; do sleep 30; done
echo "rr2 ended: $(grep -E 'RR2_DONE|RR2_STOPPED' $R/rr2-runs/runs.log) $(date -u +%H:%M:%S)" >> $S
[ "$(git -C $W rev-parse --short HEAD)" = "54c95ab" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
cd $W/uor-r4-native
T=./target/release/uor-r4-cuda-train
RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
echo "binary sha $(sha256sum $T | cut -c1-16) head 54c95ab" >> $S
SD=$D/recall-synth-16-64-p100
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"
run() { # name extra-flags
  echo "=== $1 start $(date -u +%H:%M:%S)" >> $S
  $T $B $2 --tokens-path $SD/train.tokens.u16 --mask-path $SD/train.mask.u8 --stop-at-step 2000 --eval-every 250 --v10-run rr3-$1 --v10-data recall-synth-16-64-p100 --out $O/$1.uor-lut > $O/$1.log 2>&1
  echo "=== $1 exit=$? end $(date -u +%H:%M:%S)" >> $S
  grep -E "^\[VAL|V10-EXPORT|^Error" $O/$1.log | cut -c1-200 >> $S
  [ -e $O/$1.uor-lut ] && ( sha256sum $O/$1.uor-lut; $RP $O/$1.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64,512; echo "exit=$?" ) > $O/probe-$1.log 2>&1
  grep -E "RECALL L=" $O/probe-$1.log 2>/dev/null | cut -c1-110 >> $S
}
run recallA-plain "--w-sh-out-init-q10 4096"
run recallB-wv4 "--w-sh-out-init-q10 1024 --wv-scale-mult 4"
echo RR3_DONE >> $S
