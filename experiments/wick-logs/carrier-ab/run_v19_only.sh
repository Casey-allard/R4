#!/usr/bin/env bash
# Steps 2 and 3A of run_carrier_ab.sh only (no P1 fix flag): gradcheck missed on 1 check, so B/C are held.
set -uo pipefail
cd /mnt/nvme2tb/claude/uor-native/runs/carrier-grad-fix/uor-r4-native
D=/mnt/nvme2tb/claude/uor-native/data; O=/mnt/nvme2tb/claude/uor-native/carrier-ab-out
CKPT=/mnt/nvme2tb/claude/uor-native/pair7k-out/v19_control.uor-lut; BIN=./target/release/uor-r4-cuda-train
COMMON=(--gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8
        --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30)
echo "=== sat_ckpt start $(date -u +%H:%M:%S)" | tee -a $O/summary.log
$BIN "${COMMON[@]}" --resume "$CKPT" --steps 20000 --stop-at-step 20 --eval-every 100000 --diag-every 20 --out $O/sat_ckpt.uor-lut > $O/sat_ckpt.log 2>&1
echo "=== sat_ckpt exit=$? end $(date -u +%H:%M:%S)" | tee -a $O/summary.log
echo "=== ARM A_v19 start $(date -u +%H:%M:%S)" | tee -a $O/summary.log
$BIN "${COMMON[@]}" --steps 20000 --stop-at-step 1000 --eval-every 250 --diag-every 100 --out $O/A_v19.uor-lut > $O/A_v19.log 2>&1
echo "=== ARM A_v19 exit=$? end $(date -u +%H:%M:%S)" | tee -a $O/summary.log
echo V19_ONLY_DONE | tee -a $O/summary.log
