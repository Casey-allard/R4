#!/usr/bin/env bash
# Experiment A: V11-E 10k with the dhmem fuse at +-16 (Studio ruling on PRs 19 and 20). Usage: a10k.sh HEAD TRAINER_SHA16
# Same data, flags and probes as PR 19's e-recall10k; only the trainer differs (PR 20's grid + the +-16 fuse). Functions come
# from v11e10k.sh unchanged. Stops only on a crash, a NaN or infinite loss or gradient norm, a parity failure or a probe self-check.
# Nothing follows this run: no control, no prose run.
set -uo pipefail
V11E10K_LIB=1
R=/mnt/nvme2tb/claude/uor-native/runs
. $R/v11-runs/v11e10k.sh "$1" "$2"
W=$R/v11dh16; O=$R/v11dh16-runs; S=$O/runs-a10k.log
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
KQ=$R/v11diag/experiments/wick-logs/kqprobe/target/release/kqprobe   # PR 19's kqprobe plus the [Z] and [GEOM] lines
echo "=== $(date -u +%FT%TZ) Experiment A, head $HEAD trainer $TSHA" >> $S
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$HEAD" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
[ "$(sha256sum $T | cut -c1-16)" = "$TSHA" ] || stop "trainer binary changed"
grep -q '^DH16_DONE' $O/gates-dh16.log || stop "gates did not pass"
[ "$(sha256sum $RP | cut -c1-16) $(sha256sum $KQ | cut -c1-16)" = "466800aefd6b5110 b6d345961f1407ce" ] || stop "probe binary changed"
[ "$(sha256sum $D/$RD/train.tokens.u16 | cut -c1-16) $(sha256sum $D/$RD/train.mask.u8 | cut -c1-16)" = "a09e569907ecfa0b 2fe9b95f08dc2ab3" ] || stop "$RD changed since G5"
pgrep -x uor-r4-cuda-tra > /dev/null && stop "a trainer is running"
[ ! -e $O/e-dh16.uor-lut ] && [ ! -e $O/e-dh16.log ] || stop "e-dh16 already exists"
MM=v11e
train dh16 $RD 2048 10000 250 "$SH"
probes dh16 16,64,128,256,512 16,64,512 128
judge dh16
echo "dh16 dhmem past +-4, not clipped: $(grep 'dhmem past +-4 this step' $O/e-dh16.log | grep -oE 'gt4=[0-9]+' | cut -d= -f2 | awk '{s+=$1} END{print s+0}')" >> $S
grep -E '^\[Z .*ALL h[567]' $O/kq-e-dh16.log >> $S
echo "A10K_DONE $(date -u +%FT%TZ)" >> $S
