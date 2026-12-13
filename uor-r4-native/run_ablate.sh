#!/usr/bin/env bash
# P0 one-at-a-time ablation. Every arm: P0's own base settings (B=24 L=256 lr 0.002,
# LR schedule for 16000 steps), stopped at step 1000, val at 1000, per-tensor diag every 500.
# Arms without the clip use --clip-norm 1e30 (measure only; the norm is computed, never applied).
set -uo pipefail
R=/mnt/nvme2tb/claude/uor-native/runs/gate2e-v19-p0/uor-r4-native
D=/mnt/nvme2tb/claude/uor-native/data
O=/mnt/nvme2tb/claude/uor-native/ablate-out
mkdir -p "$O"
cd "$R"
COMMON=(--gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8
        --tokenizer $D/tokenizer.json --steps 16000 --stop-at-step 1000 --eval-every 1000
        --batch 24 --seq-len 256 --lr 0.0020 --diag-every 500)
run() { local name=$1; shift
  echo "=== ARM $name start $(date -u +%H:%M:%S) flags: $*" | tee -a "$O/summary.log"
  ./target/release/uor-r4-cuda-train "${COMMON[@]}" "$@" --out "$O/$name.uor-lut" > "$O/$name.log" 2>&1
  echo "=== ARM $name exit=$? end $(date -u +%H:%M:%S)" | tee -a "$O/summary.log"
}
run a0_base      --clip-norm 1e30
run a1_turn      --clip-norm 1e30 --turn-aligned
run a2_ema       --clip-norm 1e30 --router-ema
run a3_warmup    --clip-norm 1e30 --warmup-frac 0.02
run a4_clip      --clip-norm 1.0
run a5_all_p0    --clip-norm 1.0 --turn-aligned --warmup-frac 0.02 --router-ema
echo ABLATE_DONE | tee -a "$O/summary.log"
