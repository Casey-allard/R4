#!/usr/bin/env bash
# Paired v19 control vs --router-ema, Gate 2E settings, stopped at step 7000, measure-only clip.
# Run in sequence. The EMA arm starts only if the v19 arm meets the pre-registered collapse rule:
#   C1: val NLL at any of steps 5000/6000/7000 >= (best val at an earlier eval) + 0.10
#   C2: H4_alive < 110/120 on any TRAIN line after step 4000
# Gate 2E met both (val 2.786 -> 3.069 at 5000; H4_alive 99.8 at 5600).
set -uo pipefail
R=/mnt/nvme2tb/claude/uor-native/runs/gate2e-v19-p0/uor-r4-native
D=/mnt/nvme2tb/claude/uor-native/data
O=/mnt/nvme2tb/claude/uor-native/pair7k-out
mkdir -p "$O"; cd "$R"
COMMON=(--gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8
        --tokenizer $D/tokenizer.json --steps 20000 --stop-at-step 7000 --eval-every 1000
        --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --diag-every 100)
run() { local name=$1; shift
  echo "=== ARM $name start $(date -u +%H:%M:%S) flags: $*" | tee -a "$O/summary.log"
  ./target/release/uor-r4-cuda-train "${COMMON[@]}" "$@" --out "$O/$name.uor-lut" > "$O/$name.log" 2>&1
  echo "=== ARM $name exit=$? end $(date -u +%H:%M:%S)" | tee -a "$O/summary.log"
}
run v19_control
C1=$(grep -E '^\[VAL   step=' "$O/v19_control.log" | sed -E 's/.*step= *([0-9]+)\/[0-9]+\] NLL=([0-9.]+).*/\1 \2/' |
     awk 'BEGIN{b=1e9;hit=0} {if ($1>=5000 && $2>=b+0.10) hit=1; if ($2<b) b=$2} END{print hit}')
C2=$(grep -E '^\[TRAIN step=' "$O/v19_control.log" | sed -E 's/.*step= *([0-9]+)\/.*H4_alive=([0-9.]+)\/.*/\1 \2/' |
     awk '{if ($1>4000 && $2<110) hit=1} END{print hit+0}')
echo "=== RULE v19_control C1(val+0.10)=$C1 C2(alive<110)=$C2" | tee -a "$O/summary.log"
if [ "$C1" = 1 ] || [ "$C2" = 1 ]; then
  echo "=== v19 COLLAPSED: starting EMA arm" | tee -a "$O/summary.log"
  run ema --router-ema
else
  echo "=== v19 DID NOT COLLAPSE by 7000: EMA arm not started" | tee -a "$O/summary.log"
fi
echo PAIR_DONE | tee -a "$O/summary.log"
