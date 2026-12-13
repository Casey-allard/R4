#!/usr/bin/env bash
cd /mnt/nvme2tb/claude/uor-native/runs/gate2e-v19-p0/uor-r4-native
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
echo "DIAG run | $(date -u +%Y-%m-%dT%H:%M:%SZ) | v19 rule, Gate 2E settings, measure-only"
./target/release/uor-r4-cuda-train --gate1 --tier 6m   --tokens-path /mnt/nvme2tb/claude/uor-native/data/clean_direct/train.tokens.u16 --mask-path /mnt/nvme2tb/claude/uor-native/data/clean_direct/train.mask.u8 --tokenizer /mnt/nvme2tb/claude/uor-native/data/tokenizer.json   --steps 20000 --stop-at-step 4000 --eval-every 1000 --batch 24 --seq-len 512 --lr 0.0020   --clip-norm 1e30 --diag-every 500   --out /mnt/nvme2tb/claude/uor-native/diag-out/uor-hopf-6m-diag.uor-lut 2>&1 | tee /mnt/nvme2tb/claude/uor-native/diag-out/diag.log
echo "EXIT=${PIPESTATUS[0]}" | tee -a /mnt/nvme2tb/claude/uor-native/diag-out/diag.log
