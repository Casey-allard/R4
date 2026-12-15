#!/usr/bin/env bash
# V11-D on V11-C's own recall setup (Studio 15 Dec, PR 18 review). One run; only --mem-mode differs from rfc-recall.
# recall-synth-16-64-p100, 24 x 512, Q10 2048, --steps 20000, stop 4000, eval 250; probes at 16,64,512, store OFF, 128 trials.
# Parity, probe self-checks or fuses > 10 stop. Scores are only reported: M-alt L=16 >= +95, L=64 >= +90,
# h7 beta gap >= +50 (read at L=64; V11-C itself has +46 at L=16). Usage: v11d1664.sh HEAD TRAINER_SHA16
# Setup and functions below are copied unchanged from v11drun.sh; only the summary file name differs.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/v11-runs; S=$O/runs-d1664.log; W=$R/v11d
HEAD=$1; TSHA=$2; RD=recall-synth-16-64-128-256-512-p100
stop() { echo "STOPPED: $1" >> $S; echo D1664_STOPPED >> $S; exit 1; }
echo "=== $(date -u +%FT%TZ) head $HEAD trainer $TSHA" >> $S
[ "$(git -C $W rev-parse --short HEAD)" = "$HEAD" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
[ "$(sha256sum $T | cut -c1-16)" = "$TSHA" ] || stop "trainer binary changed"
RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
KQ=$W/experiments/wick-logs/kqprobe/target/release/kqprobe
RG=$W/experiments/wick-logs/recallgen/target/release/recallgen
C=$R/gb-runs/combo-7k.log
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"
MM=v11d
P24="--batch 24 --seq-len 512"; P12="--batch 12 --seq-len 1024"
fuse() { grep "fuse hits this step" $1 | grep -oE "$2=[0-9]+" | cut -d= -f2 | awk '{s+=$1} END{print s+0}'; } # log counter (logged steps only)
mix100() { grep "^\[P2    step=  100\]" $1 | sed -E 's/.* (b[0-9]+) rms x_norm=[0-9.]+ conv=[0-9.]+ mix=([0-9.]+).*/\1 \2/' | sort -V; }
parity() {
  local l g r; l=$(grep "^\[V10-EXPORT\]" $O/d-$1.log | tail -1)
  g=$(grep -oE "GPU==CPU parity=0x[0-9a-f]{16}" <<< "$l" | cut -d= -f4); r=$(grep -oE "disk reload parity=0x[0-9a-f]{16}" <<< "$l" | cut -d= -f2)
  [ -n "$g" ] && [ "$g" = "$r" ] && ! grep -qE "PARITY FAILURE|panicked|^Error" $O/d-$1.log; }
train() { # name data q10 stop eval shape
  echo "=== $1 ($MM, Q10 $3, stop $4, $6, $2) start $(date -u +%H:%M:%S)" >> $S
  (cd $O && $T $B --mem-mode $MM $6 --w-sh-out-init-q10 $3 --tokens-path $D/$2/train.tokens.u16 --mask-path $D/$2/train.mask.u8 --stop-at-step $4 --eval-every $5 --v10-run $MM-$1 --v10-data $2 --out $O/d-$1.uor-lut > $O/d-$1.log 2>&1)
  local e=$?; echo "=== $1 exit=$e end $(date -u +%H:%M:%S) dhmem-fuse-total=$(fuse $O/d-$1.log dhmem) d_qk-fuse-total=$(fuse $O/d-$1.log d_qk)" >> $S
  grep -E "^\[VAL|V10-EXPORT|BIT-EXACT|PARITY FAILURE|^Error|panicked" $O/d-$1.log | cut -c1-200 >> $S
  [ $e = 0 ] || stop "$1 trainer exit $e"; parity $1 || stop "$1 parity"
}
vram() { # name data shape : 10 steps, polling the trainer's own memory every 0.5 s
  rm -f $O/d-$1.uor-lut
  ( cd $O && exec $T $B --mem-mode $MM $3 --w-sh-out-init-q10 2048 --tokens-path $D/$2/train.tokens.u16 --mask-path $D/$2/train.mask.u8 --stop-at-step 10 --eval-every 1000 --v10-run $MM-$1 --v10-data $2 --out $O/d-$1.uor-lut > $O/d-$1.log 2>&1 ) &
  local P=$! PK=0 m
  while kill -0 $P 2>/dev/null; do
    m=0; while IFS=", " read -r gp gm; do grep -qa d-$1.uor-lut /proc/$gp/cmdline 2>/dev/null && m=$gm; done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
    [ -n "$m" ] && [ "$m" -gt "$PK" ] && PK=$m; sleep 0.5
  done
  wait $P; local e=$?; echo "=== $1 ($3) exit=$e peak trainer VRAM ${PK} MiB (bar 21504 MiB)" >> $S
  grep -E "V10-EXPORT|PARITY FAILURE|^Error|panicked" $O/d-$1.log | cut -c1-200 >> $S
  [ "$PK" -gt 0 ] || stop "VRAM poll never saw the trainer process ($1)"
  [ "$PK" -le 21504 ] || stop "$1 peak VRAM ${PK} MiB > 21504 MiB"
  [ $e = 0 ] || stop "$1 trainer exit $e"; parity $1 || stop "$1 parity"
}
probes() { # name rp_lengths kq_lengths trials
  [ -e $O/d-$1.uor-lut ] || stop "$1 did not export"
  ( sha256sum $O/d-$1.uor-lut; $RP $O/d-$1.uor-lut $D/clean_direct/train.tokens.u16 $4 16 $2 --mem-mode $MM; echo "exit=$?" ) > $O/probe-d-$1.log 2>&1
  grep -E "RECALL L=|self-check|panicked|^exit" $O/probe-d-$1.log | cut -c1-140 >> $S
  ( sha256sum $O/d-$1.uor-lut; $KQ $O/d-$1.uor-lut $D/clean_direct/train.tokens.u16 $4 16 $3 --mem-mode $MM; echo "exit=$?" ) > $O/kq-d-$1.log 2>&1
  grep -E "self-check|t=0 hmem|BETA L= *[0-9]+\] ALL|panicked|^exit" $O/kq-d-$1.log | cut -c1-200 >> $S
  local n; n=$(tr ',' '\n' <<< "$3" | wc -l)
  [ "$(grep -c 'mismatches = 0 ' $O/kq-d-$1.log)" = "$n" ] || stop "$1 kqprobe self-check"
  grep -q "forward pred on 0 runs" $O/probe-d-$1.log || stop "$1 recallprobe self-check"
  [ "$(grep -c '^exit=0' $O/kq-d-$1.log)$(grep -c '^exit=0' $O/probe-d-$1.log)" = 11 ] || stop "$1 probe exit"
}
fusebar() { [ "$(fuse $O/d-$1.log dhmem)" -le 10 ] && [ "$(fuse $O/d-$1.log d_qk)" -le 10 ] || stop "$1 fuse count over 10"; }
(cd $D/recall-synth-16-64-p100 && cat manifest.txt && sha256sum train.tokens.u16 train.mask.u8) >> $S
nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/gpu memory in use before the run: /' >> $S
MM=v11d
train recall1664 recall-synth-16-64-p100 2048 4000 250 "$P24"
probes recall1664 16,64,512 16,64,512 128
fusebar recall1664
echo "D1664_DONE $(date -u +%FT%TZ)" >> $S
