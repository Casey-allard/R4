#!/usr/bin/env bash
# V11-D G5 + both arms (Studio 15 Dec), one barrier-fixed binary, --steps 20000. Usage: v11drun.sh HEAD TRAINER_SHA16
# G5  synth      kqprobe --surv-synth --mem-mode v11d
#     data       recall-synth-16-64-128-256-512-p100 with recallgen (30M tokens, seed 1)
#     vram       10 steps at --batch 24 --seq-len 512; peak trainer VRAM <= 21504 MiB; probe self-checks at 16,64,512 = 0
#     vram1024   10 steps at --batch 12 --seq-len 1024 on the recall data; the same VRAM bar, parity bit-exact
#     cal2048/cal1024  100-step prose smokes, the V11-C two-rule Q10 choice; stop if the rules disagree
# Arm 1  race-free V11-C anchor (--mem-mode v11c, PR 17 flags, Q10 2048): rfc-prose = clean_direct 24 x 512 stop 2000;
#        rfc-recall = recall-synth-16-64-p100 24 x 512 stop 4000. No score bars; parity, fuse and self-check failures stop.
# Arm 2  V11-D:
# Run 1 prose    clean_direct, 24 x 512, stop 2000, eval 1000   bar: val <= 2.840 (target 2.830), dhmem and d_qk fuse <= 10, parity
#                (a val miss is reported and Run 2 still runs; parity, fuse or self-check failures stop)
# Run 2 recall   16..512 data, 12 x 1024, stop 4000, eval 250   bars: M-alt L=16 >= +95, L=64 >= +85, L=512 >= +50;
#                L=512 h7 median erase >= 0.20; dhmem and d_qk fuse <= 10, parity, self-checks 0
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/v11-runs; S=$O/runs-d.log; W=$R/v11d
HEAD=$1; TSHA=$2; RD=recall-synth-16-64-128-256-512-p100
stop() { echo "STOPPED: $1" >> $S; echo V11D_STOPPED >> $S; exit 1; }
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
# A trainer run reports parity on its V10-EXPORT line (GPU==CPU and disk reload; it exits with an error on a mismatch).
# BIT-EXACT is printed only by --smoke-test.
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
echo "--- G5 synthetic decay" >> $S
$KQ --surv-synth --mem-mode v11d >> $S 2>&1 || stop "G5 synthetic decay"
echo "--- G5 recall data" >> $S
if [ ! -e $D/$RD/manifest.txt ]; then
  $RG $D/clean_direct/train.tokens.u16 $D/clean_direct/train.mask.u8 $D/$RD 30000000 16,64,128,256,512 100 1 > $O/recallgen-d.log 2>&1 || stop "recallgen"
fi
cat $D/$RD/manifest.txt >> $S; (cd $D/$RD && sha256sum train.tokens.u16 train.mask.u8) >> $S
nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/gpu memory in use before vram smokes: /' >> $S
echo "--- G5 VRAM smokes" >> $S
vram vram clean_direct "$P24"
probes vram 16,64,512 16,64,512 16
vram vram1024 $RD "$P12"
echo "--- G5 calibration" >> $S
train cal2048 clean_direct 2048 100 1000 "$P24"
train cal1024 clean_direct 1024 100 1000 "$P24"
mix100 $C > $O/d-mix100-combo.txt; mix100 $O/d-cal2048.log > $O/d-mix100-2048.txt; mix100 $O/d-cal1024.log > $O/d-mix100-1024.txt
for f in combo 2048 1024; do echo "mix100 $f: $(awk '{printf "%s=%s ", $1, $2}' $O/d-mix100-$f.txt)" >> $S; [ "$(wc -l < $O/d-mix100-$f.txt)" = 12 ] || stop "step-100 mix RMS lines missing ($f)"; done
score() { paste $O/d-mix100-combo.txt $O/d-mix100-$1.txt | awk '{l=log($4/$2); if(l<0)l=-l; s+=l; b=($4<17.5)?17.5-$4:(($4>39.9)?$4-39.9:0); t+=b} END{printf "%.4f %.3f", s/NR, t/NR}'; }
read L2 B2 <<< "$(score 2048)"; read L1 B1 <<< "$(score 1024)"
echo "choice: Q10 2048 mean|ln ratio to combo@100|=$L2 band distance=$B2 | Q10 1024 $L1 $B1" >> $S
R1=$(awk -v a=$L2 -v b=$L1 'BEGIN{print (a<=b)?2048:1024}'); R2=$(awk -v a=$B2 -v b=$B1 'BEGIN{print (a<=b)?2048:1024}')
[ "$R1" = "$R2" ] || stop "calibration rules disagree (ratio rule $R1, band rule $R2)"
QC=$R1; echo "chosen Q10 $QC (both rules)" >> $S; echo "G5_PASS $(date -u +%FT%TZ)" >> $S
MM=v11c
train rfc-prose clean_direct 2048 2000 1000 "$P24"
probes rfc-prose 16,64,512 16,64,512 128
fusebar rfc-prose
train rfc-recall recall-synth-16-64-p100 2048 4000 250 "$P24"
probes rfc-recall 16,64,512 16,64,512 128
fusebar rfc-recall
echo "ARM1_DONE $(date -u +%FT%TZ)" >> $S
MM=v11d
train prose clean_direct $QC 2000 1000 "$P24"
probes prose 16,64,512 16,64,512 128
fusebar prose
echo "PROSE_DONE" >> $S
train recall $RD $QC 4000 250 "$P12"
probes recall 16,64,128,256,512 16,64,512 128
fusebar recall
echo V11D_DONE >> $S
