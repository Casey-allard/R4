#!/usr/bin/env bash
# Rule 4 weight-code bake-off, 1000 steps, settings identical to the paired step-7000 run (pair7k).
# Arms in order: ternary (v19; must reproduce pair7k v19_control val@1000 = 3.3864), e8, hopf.
# Only the routed-expert up/down weights change code; every other matrix stays ternary.
# Pre-registered: lowest val NLL at step 1000 wins if it leads the next arm by >= 0.02; else a tie.
set -uo pipefail
R=/mnt/nvme2tb/claude/uor-native/runs/bakeoff/uor-r4-native
D=/mnt/nvme2tb/claude/uor-native/data
O=/mnt/nvme2tb/claude/uor-native/runs/bakeoff/out
mkdir -p "$O"; cd "$R"
COMMON=(--gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8
        --tokenizer $D/tokenizer.json --steps 20000 --stop-at-step 1000 --eval-every 1000
        --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --diag-every 100)
for arm in ternary e8 hopf; do
  echo "=== ARM $arm start $(date -u +%H:%M:%S)" | tee -a "$O/summary.log"
  ./target/release/uor-r4-cuda-train "${COMMON[@]}" --weight-code $arm --out "$O/$arm.uor-lut" > "$O/$arm.log" 2>&1
  echo "=== ARM $arm exit=$? end $(date -u +%H:%M:%S)" | tee -a "$O/summary.log"
  grep -E "^\[VAL   step= *1000" "$O/$arm.log" | tee -a "$O/summary.log"
done
echo BAKEOFF_DONE | tee -a "$O/summary.log"
