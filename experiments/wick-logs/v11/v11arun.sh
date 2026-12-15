#!/usr/bin/env bash
# V11-A runs (Studio 15 Dec), --mem-mode v11a, --steps 20000 --stop-at-step 2000, w_sh_out Q10 2048, P2/S2 flags otherwise:
#   v11a-prose   clean_direct, eval every 1000      bar: val <= 2.907, dhmem fuse <= 10, bit-exact parity
#   v11a-recall  recall-synth-16-64-p100, eval 250   bar: val <= 4.40, L=16 M-alt >= +60, dhmem fuse <= 2
# then recallprobe (L=16,64[,512]) and kqprobe (L=16,64) on each export, --mem-mode v11a.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/v11-runs; S=$O/runs-a.log; W=$R/v11
HEAD=$1; TSHA=$2
stop() { echo "STOPPED: $1" >> $S; echo V11A_STOPPED >> $S; exit 1; }
[ "$(git -C $W rev-parse --short HEAD)" = "$HEAD" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
[ "$(sha256sum $T | cut -c1-16)" = "$TSHA" ] || stop "trainer binary changed"
RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
KQ=$W/experiments/wick-logs/kqprobe/target/release/kqprobe
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --w-sh-out-init-q10 2048 --mem-mode v11a"
fuse() { grep "fuse hits this step" $1 | grep -oE "dhmem=[0-9]+" | cut -d= -f2 | awk '{s+=$1} END{print s+0}'; }
run() { # name data eval lengths
  echo "=== $1 start $(date -u +%H:%M:%S)" >> $S
  (cd $O && $T $B --tokens-path $D/$2/train.tokens.u16 --mask-path $D/$2/train.mask.u8 --stop-at-step 2000 --eval-every $3 --v10-run v11-$1 --v10-data $2 --out $O/$1.uor-lut > $O/$1.log 2>&1)
  echo "=== $1 exit=$? end $(date -u +%H:%M:%S) dhmem-fuse-total=$(fuse $O/$1.log)" >> $S
  grep -E "^\[VAL|V10-EXPORT|BIT-EXACT|PARITY FAILURE|^Error" $O/$1.log | cut -c1-200 >> $S
  [ -e $O/$1.uor-lut ] || { echo "$1 did not export" >> $S; return; }
  ( sha256sum $O/$1.uor-lut; $RP $O/$1.uor-lut $D/clean_direct/train.tokens.u16 128 16 $4 --mem-mode v11a; echo "exit=$?" ) > $O/probe-$1.log 2>&1
  grep -E "RECALL L=|self-check|^exit" $O/probe-$1.log | cut -c1-140 >> $S
  ( sha256sum $O/$1.uor-lut; $KQ $O/$1.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64 --mem-mode v11a; echo "exit=$?" ) > $O/kq-$1.log 2>&1
  grep -E "self-check|t=0 hmem|^exit" $O/kq-$1.log >> $S
}
echo "=== $(date -u +%FT%TZ) head $HEAD trainer $TSHA" >> $S
run prose clean_direct 1000 16,64
run recall recall-synth-16-64-p100 250 16,64,512
echo V11A_DONE >> $S
