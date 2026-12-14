#!/usr/bin/env bash
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/d97-runs; S=$O/sweep.log; W=$R/d97
cd $W/uor-r4-native
[ "$(git diff | wc -l)" = "0" ] || { echo "NOT CLEAN, not running" >> $S; exit 1; }
echo "head $(git rev-parse --short HEAD)" >> $S
ARGS="--gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8 --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --stop-at-step 2000 --eval-every 1000 --diag-every 100"
for L in 1 4 16; do
  echo "=== l$L start $(date -u +%H:%M:%S)" >> $S
  ./target/release/uor-r4-cuda-train $ARGS --mid-norm-penalty $L --v10-run d97-l$L --v10-data clean_direct --out $O/l$L.uor-lut > $O/l$L.log 2>&1
  echo "=== l$L exit=$? end $(date -u +%H:%M:%S)" >> $S
  grep -E "^\[VAL|V10-EXPORT" $O/l$L.log | cut -c1-160 >> $S
done
echo SWEEP_DONE >> $S
