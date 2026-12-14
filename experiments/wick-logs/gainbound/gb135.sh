#!/usr/bin/env bash
# 7k run of the G_max=1.35 + D97 λ=4 arm; starts after the G=1.20 7k (Studio rule: bars 1+2 pass, val slight miss → 1.35) (one GPU job at a time).
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/gb-runs; S=$O/runs.log; W=$R/gb
grep -q RUN7K_DONE $S || { echo "1.20 run not done" >> $S; exit 1; }
cd $W/uor-r4-native
[ "$(git diff | wc -l)" = "0" ] || { echo "NOT CLEAN, not running 7k" >> $S; exit 1; }
echo "=== g135l4-7k start $(date -u +%H:%M:%S) head $(git rev-parse --short HEAD)" >> $S
./target/release/uor-r4-cuda-train --gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8 --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --stop-at-step 7000 --eval-every 1000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.35 --v10-run gb-g135l4-7k --v10-data clean_direct --out $O/g135l4-7k.uor-lut > $O/g135l4-7k.log 2>&1
echo "=== g135l4-7k exit=$? end $(date -u +%H:%M:%S)" >> $S
grep -E "^\[VAL|V10-EXPORT" $O/g135l4-7k.log | cut -c1-170 >> $S
echo RUN135_DONE >> $S
