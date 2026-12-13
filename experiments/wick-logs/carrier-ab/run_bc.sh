#!/usr/bin/env bash
# Arms B and C of run_carrier_ab.sh, started after run_v19_only.sh finishes (owner green light 13 Dec).
set -uo pipefail
O=/mnt/nvme2tb/claude/uor-native/carrier-ab-out
until grep -q V19_ONLY_DONE $O/summary.log; do sleep 20; done
cd /mnt/nvme2tb/claude/uor-native/runs/carrier-grad-fix/uor-r4-native
D=/mnt/nvme2tb/claude/uor-native/data; BIN=./target/release/uor-r4-cuda-train
COMMON=(--gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8
        --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30)
run() { local name=$1; shift
  echo "=== ARM $name start $(date -u +%H:%M:%S) flags: $*" | tee -a $O/summary.log
  $BIN "${COMMON[@]}" --steps 20000 --stop-at-step 1000 --eval-every 250 --diag-every 100 "$@" --out $O/$name.uor-lut > $O/$name.log 2>&1
  echo "=== ARM $name exit=$? end $(date -u +%H:%M:%S)" | tee -a $O/summary.log
}
run B_exact --carrier-exact-bwd
run C_exact_norm --carrier-exact-bwd --norm-true-scale
echo AB_DONE | tee -a $O/summary.log
