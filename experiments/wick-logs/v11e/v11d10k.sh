#!/usr/bin/env bash
# Matched V11-D 10k control (Studio review of PR 19 at 4710a92). Usage: v11d10k.sh HEAD TRAINER_SHA16
# Same binary, data, flags and probes as e-recall10k; only --mem-mode differs (v11d). Functions come from v11e10k.sh unchanged.
set -uo pipefail
V11E10K_LIB=1
. "$(dirname "$0")/v11e10k.sh" "$1" "$2"
S=$O/runs-d10k.log
echo "=== $(date -u +%FT%TZ) V11-D 10k control, head $HEAD trainer $TSHA" >> $S
[ "$(git -C $W rev-parse --short HEAD)" = "$HEAD" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
[ "$(sha256sum $T | cut -c1-16)" = "$TSHA" ] || stop "trainer binary changed"
[ "$(sha256sum $RP | cut -c1-16) $(sha256sum $KQ | cut -c1-16)" = "466800aefd6b5110 edc697556ea67fd5" ] || stop "probe binary changed"
[ "$(sha256sum $D/$RD/train.tokens.u16 | cut -c1-16) $(sha256sum $D/$RD/train.mask.u8 | cut -c1-16)" = "a09e569907ecfa0b 2fe9b95f08dc2ab3" ] || stop "$RD changed since G5"
[ "$(sha256sum $O/e-recall10k.uor-lut | cut -c1-16)" = "cec68c850b0305ea" ] || stop "V11-E 10k checkpoint changed"
[ ! -e $O/e-ctl10k.uor-lut ] && [ ! -e $O/e-ctl10k.log ] || stop "e-ctl10k already exists"
MM=v11d
train ctl10k $RD 2048 10000 250 "$SH"
probes ctl10k 16,64,128,256,512 16,64,512 128
judge ctl10k
echo "D10K_DONE $(date -u +%FT%TZ)" >> $S
