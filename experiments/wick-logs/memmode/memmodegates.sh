#!/usr/bin/env bash
# GPU gate for the recorded mem_mode (flags bits 7..=15). Usage: memmodegates.sh HEAD
#   1 PTX unchanged from merged main (worktree v12 at eb7a3b2): the same file hash
#   2 a 20-step mode 10 export: GPU == CPU == disk, with the disk reload taking its mode from the file
#   3 the two real checkpoints stamped (V11-E = 9, V11-F = 10): two bytes change, the parity hash is reproduced
#   4 recallprobe on stamped V11-F with no --mem-mode equals V11-F's own probe log; on the unstamped file it refuses
# Any failure stops the script; nothing is repaired. The original checkpoints are only read.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; W=$R/memmode; O=$R/memmode-runs; mkdir -p $O; S=$O/gates.log
stop() { echo "STOPPED: $1" | tee -a $S; exit 1; }
b16() { sha256sum $1 | cut -c1-16; }
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$1" ] && [ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree is not a clean $1"
pgrep -x uor-r4-cuda-tra > /dev/null && stop "a trainer is running"
(cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train && cargo build -q --release -p uor-r4-core --example stamp_mem_mode) > $O/build.log 2>&1 || stop build
(cd $W/experiments/wick-logs/recallprobe && cargo build -q --release) >> $O/build.log 2>&1 || stop "build recallprobe"
T=$W/uor-r4-native/target/release/uor-r4-cuda-train; ST=$W/uor-r4-native/target/release/examples/stamp_mem_mode; RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
echo "=== $(date -u +%FT%TZ) head $1 trainer $(b16 $T)" | tee -a $S
ptx() { find $1/uor-r4-native/target/release/build -name uor_r4_gate1.ptx -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2; }
cmp -s "$(ptx $R/v12)" "$(ptx $W)" || stop "1: PTX changed"; echo "1 PTX identical to merged main" | tee -a $S
RD=recall-interleaved-16-512; rm -f $O/e-x20.uor-lut
(cd $O && $T --gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 \
  --mem-mode v11f --batch 6 --seq-len 2048 --w-sh-out-init-q10 2048 --tokens-path $D/$RD/train.tokens.u16 --mask-path $D/$RD/train.mask.u8 --stop-at-step 20 --eval-every 1000 --v10-run v11f-memmode-gate --v10-data $RD --out $O/e-x20.uor-lut > $O/e-x20.log 2>&1) || stop "2: trainer"
l=$(grep '^\[V10-EXPORT\]' $O/e-x20.log); echo "2 $(cut -d'|' -f4- <<< "$l")" | tee -a $S
g=$(grep -oE 'CPU parity=0x[0-9a-f]{16}' <<< "$l" | cut -d= -f2); r=$(grep -oE 'reload parity=0x[0-9a-f]{16}' <<< "$l" | cut -d= -f2)
[ -n "$g" ] && [ "$g" = "$r" ] && grep -q 'mem_mode=10 (from the file)' <<< "$l" || stop "2: parity or mode"
[ "$(od -An -tx1 -j80 -N4 $O/e-x20.uor-lut | tr -d ' ')" = 810a0000 ] || stop "2: flags bytes $(od -An -tx1 -j80 -N4 $O/e-x20.uor-lut)"
for c in "v11dh16-runs/e-dh16 9" "v11f-runs/e-f10k 10"; do set -- $c; o=$O/$(basename $1).stamped.uor-lut; h=$(b16 $R/$1.uor-lut); rm -f $o
  $ST $R/$1.uor-lut $2 $o > $O/stamp.log 2>&1 || stop "3: stamp $1: $(tail -1 $O/stamp.log)"
  [ "$(b16 $R/$1.uor-lut)" = $h ] || stop "3: the original changed"; echo "3 original $h, stamped $(b16 $o) | $(sed 's/.*: mem_mode/mem_mode/' $O/stamp.log)" | tee -a $S; done
p() { $RP $1 $D/clean_direct/train.tokens.u16 128 16 16,64,128,256,512 "${@:2}" 2>&1; }
p $O/e-f10k.stamped.uor-lut > $O/probe-stamped.log || stop "4: probe on the stamped file"
n=$(grep -c . $O/probe-stamped.log); d=$(diff <(grep -vE 'uor-lut|^exit' $R/v11f-runs/probe-e-f10k.log) <(grep -v uor-lut $O/probe-stamped.log) | grep -c '^[<>]')
[ "$n" -gt 5 ] && [ "$d" = 0 ] || stop "4: $d of $n probe lines differ from V11-F's log"
p $R/v11f-runs/e-f10k.uor-lut > $O/probe-old-nomode.log && stop "4: an unrecorded file was served without a mode"
grep -q MemModeUnknown $O/probe-old-nomode.log || stop "4: wrong refusal"
p $O/e-f10k.stamped.uor-lut --mem-mode v11e > $O/probe-conflict.log && stop "4: a conflicting mode was accepted"
grep -q 'recorded: 10, requested: 9' $O/probe-conflict.log || stop "4: wrong conflict error"
echo "4 recallprobe without --mem-mode on stamped V11-F: $n lines, 0 differ from its own log; unrecorded and conflicting modes are refused" | tee -a $S
echo "MEMMODE_GATES_DONE $(date -u +%FT%TZ)" | tee -a $S
