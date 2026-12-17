#!/usr/bin/env bash
# Gate-bias sweep on the V11-F 10k checkpoint (Studio review of PR 22). No training, CPU only, Clifford store off.
# Usage: biassweep.sh HEAD. The zero-shift point must match PR 22's logs line by line before any shifted point runs.
# Shifted models are temporary copies, deleted after their point; the checkpoint is hashed before and after.
set -uo pipefail
HEAD=$1; N=/mnt/nvme2tb/claude/uor-native; R=$N/runs; D=$N/data; W=$R/v11f; P=$R/v11f-runs; O=$R/v11f-sweep; S=$O/sweep.log
CK=$P/e-f10k.uor-lut; SHA=c94d9b2356bf0f63194f4e80316c93b49f648a908eedb8054fa5dc1d0520fb8f
L=$W/experiments/wick-logs; KQ=$L/kqprobe/target/release/kqprobe; RP=$L/recallprobe/target/release/recallprobe; BS=$L/v11f/biassweep/target/release/biassweep
C=$D/clean_direct/train.tokens.u16; V=$D/recall-interleaved-16-512
mkdir -p $O; cd $O || exit 1
stop() { echo "STOP $(date -u +%FT%TZ): $*" >> $S; exit 1; }
ck() { [ "$(sha256sum $CK | cut -d' ' -f1)" = "$SHA" ] || stop "checkpoint hash"; }
# Results only: no hash line, no model path.
res() { grep -vE "^[0-9a-f]{64}  " "$1" | sed -E 's/model=[^ ]+/model=X/'; }
echo "=== $(date -u +%FT%TZ) bias sweep, head $HEAD" >> $S
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$HEAD" ] && [ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree not clean at $HEAD"
[ "$(git -C $W diff f67b7a5 HEAD -- uor-r4-native experiments/wick-logs/kqprobe experiments/wick-logs/recallprobe | wc -l)" = 0 ] || stop "model or probe source differs from the gated commit"
[ "$(sha256sum $KQ | cut -c1-16) $(sha256sum $RP | cut -c1-16)" = "3555ed7e1ea1e449 cc3fea937b74030f" ] || stop "probe binaries changed since the gates"
[ "$(sha256sum $V/train.tokens.u16 | cut -c1-16) $(sha256sum $V/train.mask.u8 | cut -c1-16)" = "a09e569907ecfa0b 2fe9b95f08dc2ab3" ] || stop "validation data changed"
ck
(cd $L/v11f/biassweep && ~/.cargo/bin/cargo build --release) > build.log 2>&1 || stop "build"
echo "biassweep $(sha256sum $BS | cut -c1-16)" >> $S
point() { # name delta heads
  local m=$O/tmp-$1.uor-lut a=$SECONDS
  $BS shift $CK $m $2 $3 > shift-$1.log 2>&1 || stop "$1 shift: $(tail -1 shift-$1.log)"
  cat shift-$1.log >> $S
  ( sha256sum $m; $RP $m $C 128 16 16,64,128,256,512 --mem-mode v11f; echo "exit=$?" ) > probe-e-$1.log 2>&1
  ( sha256sum $m; $KQ $m $C 128 16 16,64,512 --mem-mode v11f; echo "exit=$?" ) > kq-e-$1.log 2>&1
  ( $BS val $m $V/train.tokens.u16 $V/train.mask.u8 10 6 2048 20; echo "exit=$?" ) > val-$1.log 2>&1
  ( $BS sat $m $C 10 128 16 512; echo "exit=$?" ) > sat-$1.log 2>&1
  rm -f $m
  for f in probe-e kq-e val sat; do grep -q '^exit=0' $f-$1.log || stop "$1 $f failed"; done
  grep -q "forward pred on 0 runs" probe-e-$1.log && [ "$(grep -c 'mismatches = 0 ' kq-e-$1.log)" = 3 ] || stop "$1 probe self-check"
  grep -E "^\[RECALL L=" probe-e-$1.log | cut -c1-120 >> $S
  grep -hE "^\[VALCPU|^\[SAT" val-$1.log sat-$1.log >> $S
  echo "--- $1 done in $((SECONDS-a)) s" >> $S
}
point d0 0 7
for f in probe-e kq-e; do
  n=$(diff <(res $P/$f-f10k.log) <(res $f-d0.log) | grep -c '^[<>]')
  echo "anchor $f: $n of $(res $f-d0.log | wc -l) lines differ from PR 22" >> $S; [ $n = 0 ] || stop "anchor $f"
done
grep -q "NLL=2.3175 Top1=67.99% .*n=2471)" val-d0.log || stop "anchor val: $(head -1 val-d0.log)"
echo "anchor val: NLL 2.3175, Top1 67.99%, n 2471, as in PR 22" >> $S
point h7m40 -40 7; point h7p40 40 7; point h7p80 80 7; point h7p126 126 7; point h7p160 160 7
point h67p40 40 6,7; point h67p80 80 6,7; point h67p126 126 6,7
ck; echo "checkpoint unchanged; temporary copies left: $(ls tmp-* 2>/dev/null | wc -l)" >> $S
echo "SWEEP_DONE $(date -u +%FT%TZ)" >> $S
