#!/usr/bin/env bash
# V11-F 10k: the per-head gate bias against PR 21's matched V11-E +-16 run. Usage: v11f10k.sh HEAD TRAINER_SHA16
# PR 21's data, flags and probes with --mem-mode v11f. Functions come from v11e10k.sh; isnan also reads grad_norm.
# Stops only on a crash, a NaN or infinite loss or grad_norm, a parity failure or a probe self-check failure.
# Nothing follows this run: no control, no prose run, no V11-G.
set -uo pipefail
V11E10K_LIB=1
R=/mnt/nvme2tb/claude/uor-native/runs
. $R/v11-runs/v11e10k.sh "$1" "$2"
W=$R/v11f; O=$R/v11f-runs; S=$O/runs-f10k.log
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
KQ=$W/experiments/wick-logs/kqprobe/target/release/kqprobe; RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
# One grep per pattern: with pipefail, "grep | grep -q" can fail on a match (the first grep dies of SIGPIPE).
isnan() { grep -qiE '^\[(TRAIN|VAL|DONE TRAIN|V10-EXPORT).*nll[= ]*(nan|-?inf)' $1 || grep -qiE 'grad_norm[^|]*=[ ]*[-+]?(nan|inf)' $1; }
echo "=== $(date -u +%FT%TZ) V11-F 10k, head $HEAD trainer $TSHA" >> $S
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$HEAD" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
[ "$(sha256sum $T | cut -c1-16)" = "$TSHA" ] || stop "trainer binary changed"
grep -q "^V11F_GATES_DONE .* trainer $TSHA kqprobe $(sha256sum $KQ | cut -c1-16) recallprobe $(sha256sum $RP | cut -c1-16)$" $O/gates-f2.log || stop "gates did not pass with these binaries"
[ "$(sha256sum $D/$RD/train.tokens.u16 | cut -c1-16) $(sha256sum $D/$RD/train.mask.u8 | cut -c1-16)" = "a09e569907ecfa0b 2fe9b95f08dc2ab3" ] || stop "$RD changed since PR 21"
X=$R/v11dh16-runs/e-dh16.log
isnan $X && stop "the abort guard fires on PR 21's finite log"
for v in 'mean=NaN max=3.7' 'mean=inf max=inf' 'mean=3.2 max=inf' 'mean=-inf max=1.0'; do
  sed -E "s/grad_norm mean=[^ ]+ max=[^ ]+/grad_norm $v/" $X > $O/guard.tmp; isnan $O/guard.tmp || stop "the abort guard misses $v"; done
for v in nan inf -inf; do sed -E "/^\[VAL   step=5000/s/NLL=[0-9.]+/NLL=$v/" $X > $O/guard.tmp; isnan $O/guard.tmp || stop "the abort guard misses NLL=$v"; done
L=$(grep -n grad_norm $X | tail -1 | cut -d: -f1); sed -E "${L}s/grad_norm mean=[^ ]+/grad_norm mean=NaN/" $X > $O/guard.tmp; isnan $O/guard.tmp || stop "the abort guard misses one late NaN"; rm -f $O/guard.tmp
echo "abort guard: quiet on PR 21's log, fires on 8 planted NaN or infinite values" >> $S
pgrep -x uor-r4-cuda-tra > /dev/null && stop "a trainer is running"
[ ! -e $O/e-f10k.uor-lut ] && [ ! -e $O/e-f10k.log ] || stop "e-f10k already exists"
MM=v11f
train f10k $RD 2048 10000 250 "$SH"
probes f10k 16,64,128,256,512 16,64,512 128
judge f10k
grep -E '^\[(Z|ZEFF) .*ALL h[567]' $O/kq-e-f10k.log >> $S
echo "F10K_DONE $(date -u +%FT%TZ)" >> $S
