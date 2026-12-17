#!/usr/bin/env bash
# Per-kernel profile of the trainer at 6 x 2048, mode 10 (Studio ruling 17 Dec: profile before any speed work). Read-only:
# no source change, no checkpoint kept. Usage: profile.sh TRAINER_BINARY
# For each dataset, two nsys runs stop at 30 and at 90 steps; the per-kernel difference is 60 steady-state training steps
# (startup, data load, the step-0 val pass and the final export appear in both and cancel; no diag step falls in 31..90,
# and --eval-every 1000 puts no val pass there). Datasets: clean_direct (prose, ~65% of positions carry loss) and
# recall-interleaved-16-512 (V11-F's recall run, ~2.5%).
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/trainspeed-runs; mkdir -p $O; T=$1; S=$O/profile.log
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --mem-mode v11f --batch 6 --seq-len 2048 --w-sh-out-init-q10 2048 --eval-every 1000"
pgrep -x uor-r4-cuda-tra > /dev/null && { echo "a trainer is running" | tee -a $S; exit 1; }
echo "=== $(date -u +%FT%TZ) trainer $(sha256sum $T | cut -c1-16) | $(nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv,noheader)" | tee -a $S
for data in clean_direct recall-interleaved-16-512; do for s in 30 90; do n=p-$data-$s
  t0=$(date +%s.%N)
  (cd $O && nsys profile -o $O/$n --force-overwrite true --trace=cuda --sample=none --cpuctxsw=none \
     $T $B --tokens-path $D/$data/train.tokens.u16 --mask-path $D/$data/train.mask.u8 --stop-at-step $s \
     --v10-run profile-$n --v10-data $data --out $O/$n.uor-lut > $O/$n.log 2>&1); e=$?
  t1=$(date +%s.%N)
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv --force-export true -o $O/$n $O/$n.nsys-rep > /dev/null 2>&1
  echo "$n exit=$e wall=$(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.1f", b - a}')s $(grep -m1 -oE 'BIT-EXACT|GPU==CPU parity=0x[0-9a-f]{16}' $O/$n.log | head -1)" | tee -a $S
  rm -f $O/$n.uor-lut
done; done
echo "PROFILE_DONE $(date -u +%FT%TZ)" | tee -a $S
