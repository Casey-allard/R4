#!/usr/bin/env bash
cd /mnt/nvme2tb/claude/uor-native/runs/gate2e-v19-p0/uor-r4-native
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
./run_p0.sh 2>&1 | tee /mnt/nvme2tb/claude/uor-native/runs/gate2e-v19-p0/uor-r4-native/p0.log
echo "EXIT=${PIPESTATUS[0]}" | tee -a /mnt/nvme2tb/claude/uor-native/runs/gate2e-v19-p0/uor-r4-native/p0.log
