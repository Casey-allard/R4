#!/usr/bin/env bash
for f in /mnt/nvme2tb/claude/uor-native/runs/p2diag-runs/p2diag2000 /mnt/nvme2tb/claude/uor-native/runs/gb-runs/wsh1024 /mnt/nvme2tb/claude/uor-native/runs/gb-runs/wsh4096 /mnt/nvme2tb/claude/uor-native/runs/gb-runs/wsh8192 /mnt/nvme2tb/claude/uor-native/runs/gb-runs/g120l4-7k; do
  n=$(basename $f); sha256sum $f.uor-lut > /mnt/nvme2tb/claude/uor-native/runs/gb-runs/recall-$n.log
  nice -n 10 /mnt/nvme2tb/claude/uor-native/runs/gb/experiments/wick-logs/recallprobe/target/release/recallprobe $f.uor-lut /mnt/nvme2tb/claude/uor-native/data/clean_direct/train.tokens.u16 64 16 8,64,512,4096 >> /mnt/nvme2tb/claude/uor-native/runs/gb-runs/recall-$n.log 2>&1; echo "exit=$?" >> /mnt/nvme2tb/claude/uor-native/runs/gb-runs/recall-$n.log
done
echo RECALL2K_DONE >> /mnt/nvme2tb/claude/uor-native/runs/gb-runs/recall-g120l4-7k.log
