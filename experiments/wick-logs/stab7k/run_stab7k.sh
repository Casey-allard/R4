#!/usr/bin/env bash
# 7,000-step stability run: carrier fix (exact mixer bwd + true norm scale) + E8 routed-expert code.
# Settings identical to pair7k (v19_control / ema). Owner/Studio green light 13 Dec.
set -uo pipefail
cd /mnt/nvme2tb/claude/uor-native/runs/carrier-grad-fix/uor-r4-native
D=/mnt/nvme2tb/claude/uor-native/data; O=/mnt/nvme2tb/claude/uor-native/runs/stab7k
echo "=== start $(date -u +%H:%M:%S) commit $(git rev-parse --short HEAD)" | tee -a $O/summary.log
./target/release/uor-r4-cuda-train --gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8 \
  --tokenizer $D/tokenizer.json --steps 20000 --stop-at-step 7000 --eval-every 1000 --batch 24 --seq-len 512 --lr 0.0020 \
  --clip-norm 1e30 --diag-every 100 --carrier-exact-bwd --norm-true-scale --weight-code e8 --out $O/e8_fix.uor-lut > $O/e8_fix.log 2>&1
echo "=== exit=$? end $(date -u +%H:%M:%S)" | tee -a $O/summary.log
grep -E "^\[VAL" $O/e8_fix.log | tee -a $O/summary.log
echo STAB_DONE | tee -a $O/summary.log
