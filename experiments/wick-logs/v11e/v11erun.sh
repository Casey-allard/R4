#!/usr/bin/env bash
# V11-E G5 + three runs (Studio 15 Dec), one binary, --steps 20000. Usage: v11erun.sh HEAD TRAINER_SHA16
# G5  data       recallgen's default mode still reproduces recall-synth-16-64-p100; then recall-interleaved-16-512
#                (--interleave, 30M tokens, stride 40, seed 1)
#     vram       10 steps of v11e at 24 x 512 (prose), 6 x 2048 and 12 x 1024 (interleaved); peak VRAM <= 21504 MiB at the
#                first two. 60-step repeats give the step time; projected 4k wall = 4000 steps + 17 x the whole 10-step time
#                (an upper bound for each validation pass).
#     shape      6 x 2048 if its VRAM <= 21504 MiB and its projected 4k wall <= 120 min, else 12 x 1024
#     probes     self-checks 0 at 16,64,512 on the mode 9 export
#     cal        100-step prose smokes at Q10 2048 and 1024, the two-rule choice; stop if the rules disagree
# Run 1 prose    v11e clean_direct 24 x 512 stop 2000   bars: val <= 2.820 (target 2.808), fuses <= 10
# Run 2 ctl      v11d recall-interleaved-16-512, chosen shape, stop 4000, Q10 2048 (control, no score bars)
# Run 3 recall   v11e, the same as Run 2   bars: M-alt L=16 >= +95, 64 >= +85, 128 >= +75, 256 >= +60, 512 >= +50;
#                L=512 h7 median erase >= 0.20; fuses <= 10
# Parity, probe self-check or exit failures stop, as does a fuse count over 10 in Runs 1 and 3. Score misses are reported.
# Runs 2 and 3 must differ only in --mem-mode, so a calibrated Q10 other than 2048 fails G5 (Studio resume ruling, 15 Dec).
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/v11-runs; S=$O/runs-e.log; W=$R/v11e
HEAD=$1; TSHA=$2; RD=recall-interleaved-16-512
stop() { echo "STOPPED: $1" >> $S; echo V11E_STOPPED >> $S; exit 1; }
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
MM=v11e
P24="--batch 24 --seq-len 512"; P12="--batch 12 --seq-len 1024"; P6="--batch 6 --seq-len 2048"
fuse() { grep "fuse hits this step" $1 | grep -oE "$2=[0-9]+" | cut -d= -f2 | awk '{s+=$1} END{print s+0}'; } # log counter (logged steps only)
mix100() { grep "^\[P2    step=  100\]" $1 | sed -E 's/.* (b[0-9]+) rms x_norm=[0-9.]+ conv=[0-9.]+ mix=([0-9.]+).*/\1 \2/' | sort -V; }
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
secs() { grep "^\[DONE TRAIN\]" $O/e-$1.log | grep -oE " in [0-9.]+s" | grep -oE "[0-9.]+"; }
vram() { # name data shape steps : short run, polling the trainer's own memory every 0.5 s; sets PK (MiB)
  rm -f $O/e-$1.uor-lut
  ( cd $O && exec $T $B --mem-mode $MM $3 --w-sh-out-init-q10 2048 --tokens-path $D/$2/train.tokens.u16 --mask-path $D/$2/train.mask.u8 --stop-at-step $4 --eval-every 1000 --v10-run $MM-$1 --v10-data $2 --out $O/e-$1.uor-lut > $O/e-$1.log 2>&1 ) &
  local P=$! m; PK=0
  while kill -0 $P 2>/dev/null; do
    m=0; while IFS=", " read -r gp gm; do grep -qa e-$1.uor-lut /proc/$gp/cmdline 2>/dev/null && m=$gm; done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
    [ -n "$m" ] && [ "$m" -gt "$PK" ] && PK=$m; sleep 0.5
  done
  wait $P; local e=$?; echo "=== $1 ($3, $4 steps) exit=$e peak trainer VRAM ${PK} MiB (bar 21504 MiB) | train time $(secs $1) s" >> $S
  grep -E "V10-EXPORT|PARITY FAILURE|^Error|panicked" $O/e-$1.log | cut -c1-230 >> $S
  [ "$PK" -gt 0 ] || stop "VRAM poll never saw the trainer process ($1)"
  [ $e = 0 ] || stop "$1 trainer exit $e"; parity $1 || stop "$1 parity"
}
wall() { awk -v a="$(secs $1)" -v b="$(secs $2)" 'BEGIN{if(a<=0||b<=a)print 99999; else printf "%.1f", (4000*(b-a)/50 + 17*a)/60}'; }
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
fusebar() { [ "$(fuse $O/e-$1.log dhmem)" -le 10 ] && [ "$(fuse $O/e-$1.log d_qk)" -le 10 ] || stop "$1 fuse count over 10"; }
echo "--- G5 recall data" >> $S
L=$O/recallgen-legacy-e; rm -rf $L
$RG $D/clean_direct/train.tokens.u16 $D/clean_direct/train.mask.u8 $L 30000000 16,64 100 1 > $O/recallgen-e.log 2>&1 || stop "recallgen default mode"
for f in train.tokens.u16 train.mask.u8; do cmp -s $L/$f $D/recall-synth-16-64-p100/$f || stop "recallgen default mode no longer reproduces recall-synth-16-64-p100/$f"; done
rm -rf $L; echo "recallgen default mode reproduces recall-synth-16-64-p100 byte for byte" >> $S
if [ ! -e $D/$RD/manifest.txt ]; then
  $RG --interleave $D/clean_direct/train.tokens.u16 $D/$RD 30000000 16,64,128,256,512 40 1 >> $O/recallgen-e.log 2>&1 || stop "recallgen --interleave"
fi
cat $D/$RD/manifest.txt >> $S; (cd $D/$RD && sha256sum train.tokens.u16 train.mask.u8) >> $S
nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/gpu memory in use before vram smokes: /' >> $S
echo "--- G5 VRAM and timing smokes" >> $S
vram vram clean_direct "$P24" 10; [ "$PK" -le 21504 ] || stop "24x512 peak VRAM ${PK} MiB > 21504 MiB"
vram vram2048 $RD "$P6" 10; V6=$PK; vram t2048 $RD "$P6" 60
vram vram1024 $RD "$P12" 10; V12=$PK; vram t1024 $RD "$P12" 60
W6=$(wall vram2048 t2048); W12=$(wall vram1024 t1024)
echo "projected 4k wall: 6x2048 $W6 min (VRAM $V6 MiB) | 12x1024 $W12 min (VRAM $V12 MiB)" >> $S
if [ "$V6" -le 21504 ] && awk -v w=$W6 'BEGIN{exit !(w<=120)}'; then SH="$P6"; else SH="$P12"; [ "$V12" -le 21504 ] || stop "12x1024 peak VRAM ${V12} MiB > 21504 MiB"; fi
echo "chosen recall shape: $SH" >> $S
echo "--- G5 probe self-checks" >> $S
probes vram 16,64,512 16,64,512 16
echo "--- G5 calibration" >> $S
train cal2048 clean_direct 2048 100 1000 "$P24"
train cal1024 clean_direct 1024 100 1000 "$P24"
mix100 $C > $O/e-mix100-combo.txt; mix100 $O/e-cal2048.log > $O/e-mix100-2048.txt; mix100 $O/e-cal1024.log > $O/e-mix100-1024.txt
for f in combo 2048 1024; do echo "mix100 $f: $(awk '{printf "%s=%s ", $1, $2}' $O/e-mix100-$f.txt)" >> $S; [ "$(wc -l < $O/e-mix100-$f.txt)" = 12 ] || stop "step-100 mix RMS lines missing ($f)"; done
score() { paste $O/e-mix100-combo.txt $O/e-mix100-$1.txt | awk '{l=log($4/$2); if(l<0)l=-l; s+=l; b=($4<17.5)?17.5-$4:(($4>39.9)?$4-39.9:0); t+=b} END{printf "%.4f %.3f", s/NR, t/NR}'; }
read L2 B2 <<< "$(score 2048)"; read L1 B1 <<< "$(score 1024)"
echo "choice: Q10 2048 mean|ln ratio to combo@100|=$L2 band distance=$B2 | Q10 1024 $L1 $B1" >> $S
R1=$(awk -v a=$L2 -v b=$L1 'BEGIN{print (a<=b)?2048:1024}'); R2=$(awk -v a=$B2 -v b=$B1 'BEGIN{print (a<=b)?2048:1024}')
[ "$R1" = "$R2" ] || stop "calibration rules disagree (ratio rule $R1, band rule $R2)"
QC=$R1; echo "chosen Q10 $QC (both rules)" >> $S
[ "$QC" = 2048 ] || stop "calibrated Q10 is $QC, not 2048 (G5 condition in the resume ruling: Runs 2 and 3 stay single-variable)"
echo "G5_PASS $(date -u +%FT%TZ)" >> $S
train prose clean_direct $QC 2000 1000 "$P24"
probes prose 16,64,512 16,64,512 128
fusebar prose
echo "RUN1_DONE $(date -u +%FT%TZ)" >> $S
MM=v11d
train ctl $RD 2048 4000 250 "$SH"
probes ctl 16,64,128,256,512 16,64,512 128
echo "RUN2_DONE $(date -u +%FT%TZ)" >> $S
MM=v11e
train recall $RD $QC 4000 250 "$SH"
probes recall 16,64,128,256,512 16,64,512 128
fusebar recall
echo "V11E_DONE $(date -u +%FT%TZ)" >> $S
