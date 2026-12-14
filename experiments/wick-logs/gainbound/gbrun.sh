#!/usr/bin/env bash
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/gb-runs; S=$O/runs.log; W=$R/gb
cd $W
[ "$(git diff | wc -l)" = "0" ] || { echo "NOT CLEAN, not running" >> $S; exit 1; }
echo "head $(git rev-parse --short HEAD)" >> $S
# memprobe: rebuilt with the exit-on-failed-check fix, re-run on the same input as its committed log
( cd experiments/wick-logs/memprobe && CARGO_TARGET_DIR=$W/experiments/wick-logs/memprobe/target cargo build --release > $O/memprobe-build.log 2>&1; echo "memprobe-build exit=$?" >> $S
  ./target/release/memprobe $R/p2diag-runs/p2diag2000.uor-lut $D/clean_direct/train.tokens.u16 256 0 > $O/memprobe-off0.log 2>&1; echo "memprobe exit=$? diff-vs-committed-log lines=$(diff $O/memprobe-off0.log $W/experiments/wick-logs/memprobe/memprobe-off0.log | wc -l)" >> $S )
cd $W/uor-r4-native
T=./target/release/uor-r4-cuda-train
ARGS="--gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8 --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --stop-at-step 2000 --eval-every 1000 --diag-every 100"
for a in "g105l4:--mid-norm-penalty 4 --conv-gain-max 1.05" "g120l4:--mid-norm-penalty 4 --conv-gain-max 1.20" "wsh1024:--w-sh-out-init-q10 1024" "wsh4096:--w-sh-out-init-q10 4096" "wsh8192:--w-sh-out-init-q10 8192"; do
  n=${a%%:*}; f=${a#*:}
  echo "=== $n start $(date -u +%H:%M:%S) flags: $f" >> $S
  $T $ARGS $f --v10-run gb-$n --v10-data clean_direct --out $O/$n.uor-lut > $O/$n.log 2>&1
  echo "=== $n exit=$? end $(date -u +%H:%M:%S)" >> $S
  grep -E "^\[VAL|V10-EXPORT" $O/$n.log | cut -c1-170 >> $S
  echo "$n DONE" >> $S
done
echo RUNS_DONE >> $S
