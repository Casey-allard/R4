#!/usr/bin/env bash
# V11-E 10k convergence test (Studio review of PR 19, 15 Dec). Usage: v11e10k.sh HEAD TRAINER_SHA16
# Same binary and flags as Runs 2 and 3, including --eval-every 250; only --stop-at-step changes (4000 -> 10000).
# The first launch used --eval-every 500, which arms the first-eval early stop at gate1.rs:3788; Studio approved 250 (logs: *-stop500.log).
# Step 1 recall10k  v11e   bars, judged in the report: M-alt L=16 >= +95, 64 >= +85, 128 >= +75, 256 >= +60, 512 >= +50; dhmem and d_qk fuses <= 10
# Step 2 ctl10k     v11d   only if Step 1 reaches L=512 M-alt >= +40; otherwise the script ends after Step 1
# Only a trainer or probe crash, a NaN loss, a parity failure or a probe self-check failure stops. A NaN loss ends training within about 30 s.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/v11-runs; S=$O/runs-e10k.log; W=$R/v11e
HEAD=$1; TSHA=$2; RD=recall-interleaved-16-512
stop() { echo "STOPPED: $1" >> $S; echo E10K_STOPPED >> $S; exit 1; }
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
KQ=$W/experiments/wick-logs/kqprobe/target/release/kqprobe
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"
SH="--batch 6 --seq-len 2048"
fuse() { grep "fuse hits this step" $1 | grep -oE "$2=[0-9]+" | cut -d= -f2 | awk '{s+=$1} END{print s+0}'; } # log counter (logged steps only)
parity() { # both hashes on the V10-EXPORT line (GPU==CPU, disk reload) present and equal
  local l g r; l=$(grep "^\[V10-EXPORT\]" $O/e-$1.log | tail -1)
  g=$(grep -oE "GPU==CPU parity=0x[0-9a-f]{16}" <<< "$l" | cut -d= -f4); r=$(grep -oE "disk reload parity=0x[0-9a-f]{16}" <<< "$l" | cut -d= -f2)
  [ -n "$g" ] && [ "$g" = "$r" ] && ! grep -qE "PARITY FAILURE|panicked|^Error" $O/e-$1.log; }
isnan() { grep -E "^\[(TRAIN|VAL|DONE TRAIN|V10-EXPORT)" $1 | grep -qiE "(NLL|nll)[= ]*(nan|-?inf)"; }
malt() { # probe log, length -> M minus alt, in points
  grep -E "^\[RECALL L= *$2\]" $1 | sed -E 's/.*M= *([0-9.]+) M0.*alt\(v unseen\)= *([0-9.]+) .*/\1 \2/' | awk '{printf "%.1f", $1-$2}'; }
train() { # name data q10 stop eval shape
  echo "=== $1 ($MM, Q10 $3, stop $4, eval $5, $6, $2) start $(date -u +%H:%M:%S)" >> $S
  (cd $O && exec $T $B --mem-mode $MM $6 --w-sh-out-init-q10 $3 --tokens-path $D/$2/train.tokens.u16 --mask-path $D/$2/train.mask.u8 --stop-at-step $4 --eval-every $5 --v10-run $MM-$1 --v10-data $2 --out $O/e-$1.uor-lut > $O/e-$1.log 2>&1) &
  local p=$! e
  while kill -0 $p 2>/dev/null; do
    if isnan $O/e-$1.log; then kill $p; wait $p; stop "$1 NaN or infinite loss"; fi
    sleep 30
  done
  wait $p; e=$?
  echo "=== $1 exit=$e end $(date -u +%H:%M:%S) dhmem-fuse-total=$(fuse $O/e-$1.log dhmem) d_qk-fuse-total=$(fuse $O/e-$1.log d_qk)" >> $S
  grep -E "^\[VAL|DONE TRAIN|V10-EXPORT|BIT-EXACT|PARITY FAILURE|^Error|panicked" $O/e-$1.log | cut -c1-230 >> $S
  [ $e = 0 ] || stop "$1 trainer exit $e"; isnan $O/e-$1.log && stop "$1 NaN or infinite loss"; parity $1 || stop "$1 parity"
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
judge() { # name: fuse totals and M-alt, for the report
  local c n L
  for c in dhmem d_qk; do n=$(fuse $O/e-$1.log $c); echo "$1 $c fuse total $n (bar 10, judged in the report)" >> $S; done
  for L in 16 64 128 256 512; do echo "$1 M-alt L=$L: $(malt $O/probe-e-$1.log $L)" >> $S; done
}
[ "${V11E10K_LIB:-}" = 1 ] && return 0 # sourced by the dry check
echo "=== $(date -u +%FT%TZ) V11-E 10k test, head $HEAD trainer $TSHA" >> $S
[ "$(git -C $W rev-parse --short HEAD)" = "$HEAD" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
[ "$(sha256sum $T | cut -c1-16)" = "$TSHA" ] || stop "trainer binary changed"
grep -q '^V11E_DONE' $O/runs-e.log || stop "runs-e.log does not end in V11E_DONE"
[ "$(sha256sum $D/$RD/train.tokens.u16 | cut -c1-16) $(sha256sum $D/$RD/train.mask.u8 | cut -c1-16)" = "a09e569907ecfa0b 2fe9b95f08dc2ab3" ] || stop "$RD changed since G5"
for n in recall10k ctl10k; do [ ! -e $O/e-$n.uor-lut ] && [ ! -e $O/e-$n.log ] || stop "e-$n already exists"; done
MM=v11e
train recall10k $RD 2048 10000 250 "$SH"
probes recall10k 16,64,128,256,512 16,64,512 128
judge recall10k
echo "STEP1_DONE $(date -u +%FT%TZ)" >> $S
m=$(malt $O/probe-e-recall10k.log 512)
[[ "$m" =~ ^-?[0-9]+\.[0-9]$ ]] || stop "cannot read L=512 M-alt ('$m')"
if awk -v m="$m" 'BEGIN{exit !(m >= 40)}'; then
  echo "L=512 M-alt $m >= +40: starting the matched V11-D 10k control" >> $S
  MM=v11d
  train ctl10k $RD 2048 10000 250 "$SH"
  probes ctl10k 16,64,128,256,512 16,64,512 128
  judge ctl10k
  echo "STEP2_DONE $(date -u +%FT%TZ)" >> $S
else
  echo "L=512 M-alt $m < +40: no control, per the ruling" >> $S
fi
echo "E10K_DONE $(date -u +%FT%TZ)" >> $S
