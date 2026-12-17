#!/usr/bin/env bash
# V11-E Runs 2 and 3 (Studio ruling after Run 1, 15 Dec). Usage: v11erun23.sh HEAD TRAINER_SHA16
# Studio waived Run 1's dhmem fuse miss (17 against a bar of 10); Run 1 is not repeated. Helpers are those of v11erun.sh.
# Run 2 ctl      v11d recall-interleaved-16-512, 6 x 2048, stop 4000, eval 250, Q10 2048 (control, no score bars)
# Run 3 recall   v11e, the same as Run 2   bars: M-alt L=16 >= +95, 64 >= +85, 128 >= +75, 256 >= +60, 512 >= +50;
#                L=512 h7 median erase >= 0.20; dhmem and d_qk fuses <= 10. All of these are judged in the report.
# Only a trainer or probe crash, a NaN loss, a parity failure or a probe self-check failure stops.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/v11-runs; S=$O/runs-e.log; W=$R/v11e
HEAD=$1; TSHA=$2; RD=recall-interleaved-16-512
stop() { echo "STOPPED: $1" >> $S; echo RUN23_STOPPED >> $S; exit 1; }
echo "=== $(date -u +%FT%TZ) Runs 2 and 3, head $HEAD trainer $TSHA" >> $S
[ "$(git -C $W rev-parse --short HEAD)" = "$HEAD" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
[ "$(sha256sum $T | cut -c1-16)" = "$TSHA" ] || stop "trainer binary changed"
RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
KQ=$W/experiments/wick-logs/kqprobe/target/release/kqprobe
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"
SH="--batch 6 --seq-len 2048"
fuse() { grep "fuse hits this step" $1 | grep -oE "$2=[0-9]+" | cut -d= -f2 | awk '{s+=$1} END{print s+0}'; } # log counter (logged steps only)
parity() { # both hashes on the V10-EXPORT line (GPU==CPU, disk reload) present and equal
  local l g r; l=$(grep "^\[V10-EXPORT\]" $O/e-$1.log | tail -1)
  g=$(grep -oE "GPU==CPU parity=0x[0-9a-f]{16}" <<< "$l" | cut -d= -f4); r=$(grep -oE "disk reload parity=0x[0-9a-f]{16}" <<< "$l" | cut -d= -f2)
  [ -n "$g" ] && [ "$g" = "$r" ] && ! grep -qE "PARITY FAILURE|panicked|^Error" $O/e-$1.log; }
train() { # name data q10 stop eval shape
  echo "=== $1 ($MM, Q10 $3, stop $4, $6, $2) start $(date -u +%H:%M:%S)" >> $S
  (cd $O && $T $B --mem-mode $MM $6 --w-sh-out-init-q10 $3 --tokens-path $D/$2/train.tokens.u16 --mask-path $D/$2/train.mask.u8 --stop-at-step $4 --eval-every $5 --v10-run $MM-$1 --v10-data $2 --out $O/e-$1.uor-lut > $O/e-$1.log 2>&1)
  local e=$?; echo "=== $1 exit=$e end $(date -u +%H:%M:%S) dhmem-fuse-total=$(fuse $O/e-$1.log dhmem) d_qk-fuse-total=$(fuse $O/e-$1.log d_qk)" >> $S
  grep -E "^\[VAL|V10-EXPORT|BIT-EXACT|PARITY FAILURE|^Error|panicked" $O/e-$1.log | cut -c1-230 >> $S
  [ $e = 0 ] || stop "$1 trainer exit $e"; parity $1 || stop "$1 parity"
}
probes() { # name rp_lengths kq_lengths trials
  [ -e $O/e-$1.uor-lut ] || stop "$1 did not export"
  ( sha256sum $O/e-$1.uor-lut; $RP $O/e-$1.uor-lut $D/clean_direct/train.tokens.u16 $4 16 $2 --mem-mode $MM; echo "exit=$?" ) > $O/probe-e-$1.log 2>&1
  grep -E "RECALL L=|self-check|panicked|^exit" $O/probe-e-$1.log | cut -c1-140 >> $S
  ( sha256sum $O/e-$1.uor-lut; $KQ $O/e-$1.uor-lut $D/clean_direct/train.tokens.u16 $4 16 $3 --mem-mode $MM; echo "exit=$?" ) > $O/kq-e-$1.log 2>&1
  grep -E "self-check|t=0 hmem|BETA L= *[0-9]+\] ALL|panicked|^exit" $O/kq-e-$1.log | cut -c1-200 >> $S
  local n; n=$(tr ',' '\n' <<< "$3" | wc -l)
  [ "$(grep -c 'mismatches = 0 ' $O/kq-e-$1.log)" = "$n" ] || stop "$1 kqprobe self-check"
  grep -q "forward pred on 0 runs" $O/probe-e-$1.log || stop "$1 recallprobe self-check"
  [ "$(grep -c '^exit=0' $O/kq-e-$1.log)$(grep -c '^exit=0' $O/probe-e-$1.log)" = 11 ] || stop "$1 probe exit"
}
nan() { ! grep -E "^\[(TRAIN|VAL|DONE TRAIN|V10-EXPORT)" $O/e-$1.log | grep -qiE "(NLL|nll)[= ]*(nan|-?inf)" || stop "$1 NaN or infinite loss"; }
grep -q '^=== prose exit=0 .* dhmem-fuse-total=17 d_qk-fuse-total=3$' $S && [ "$(grep '^STOPPED' $S)" = "STOPPED: prose fuse count over 10" ] && grep -q '^G5_PASS' $S && grep -qF "chosen recall shape: $SH" $S && grep -q '^chosen Q10 2048 ' $S || stop "runs-e.log does not hold G5_PASS at this shape and Q10 with exactly the waived Run 1 miss"
echo "WAIVED by Studio: Run 1 dhmem fuse total 17 (bar 10)" >> $S
[ "$(sha256sum $D/$RD/train.tokens.u16 | cut -c1-16) $(sha256sum $D/$RD/train.mask.u8 | cut -c1-16)" = "a09e569907ecfa0b 2fe9b95f08dc2ab3" ] || stop "$RD changed since G5"
for n in ctl recall; do [ ! -e $O/e-$n.uor-lut ] && [ ! -e $O/e-$n.log ] || stop "e-$n already exists"; done
MM=v11d
train ctl $RD 2048 4000 250 "$SH"; nan ctl
probes ctl 16,64,128,256,512 16,64,512 128
echo "RUN2_DONE $(date -u +%FT%TZ)" >> $S
MM=v11e
train recall $RD 2048 4000 250 "$SH"; nan recall
probes recall 16,64,128,256,512 16,64,512 128
for c in dhmem d_qk; do n=$(fuse $O/e-recall.log $c); echo "Run 3 $c fuse total $n (bar 10, judged in the report): $([ "$n" -le 10 ] && echo pass || echo MISS)" >> $S; done
echo "V11E_DONE $(date -u +%FT%TZ)" >> $S
