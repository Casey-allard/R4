#!/usr/bin/env bash
# V11-C runs (Studio 15 Dec), --mem-mode v11c (V11-B + learned per-head write gate), --steps 20000, V11-B flags otherwise:
#   vram       10-step prose run at full shape; peak VRAM of the trainer process (bar: report if > 21 GB, before the 4k run);
#              kqprobe + recallprobe self-checks on its export (mismatches must be 0)
#   cal2048/cal1024  100-step prose smokes; pick the Q10 whose step-100 mix RMS is closest to the combined run's
#              (mean |ln ratio| over b0..b11) and also closer to the 17.5..39.9 band; if the two rules disagree, stop
#   prose      clean_direct, stop 2000, eval 1000      bar: val <= 2.865, dhmem and d_qk fuse <= 10, parity
#   recall     recall-synth-16-64-p100, stop 4000, eval 250   bar: L=16 M-alt >= +95, L=64 M-alt >= +65,
#              kqprobe SURV L=64 median erase >= 0.40, dhmem and d_qk fuse <= 10
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/v11-runs; S=$O/runs-c.log; W=$R/v11c
HEAD=$1; TSHA=$2
stop() { echo "STOPPED: $1" >> $S; echo V11C_STOPPED >> $S; exit 1; }
[ "$(git -C $W rev-parse --short HEAD)" = "$HEAD" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
[ "$(sha256sum $T | cut -c1-16)" = "$TSHA" ] || stop "trainer binary changed"
RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
KQ=$W/experiments/wick-logs/kqprobe/target/release/kqprobe
C=$R/gb-runs/combo-7k.log
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --mem-mode v11c"
fuse() { grep "fuse hits this step" $1 | grep -oE "$2=[0-9]+" | cut -d= -f2 | awk '{s+=$1} END{print s+0}'; } # log counter (logged steps only)
mix100() { grep "^\[P2    step=  100\]" $1 | sed -E 's/.* (b[0-9]+) rms x_norm=[0-9.]+ conv=[0-9.]+ mix=([0-9.]+).*/\1 \2/' | sort -V; }
train() { # name data q10 stop eval
  echo "=== $1 (Q10 $3, stop $4) start $(date -u +%H:%M:%S)" >> $S
  (cd $O && $T $B --w-sh-out-init-q10 $3 --tokens-path $D/$2/train.tokens.u16 --mask-path $D/$2/train.mask.u8 --stop-at-step $4 --eval-every $5 --v10-run v11c-$1 --v10-data $2 --out $O/c-$1.uor-lut > $O/c-$1.log 2>&1)
  echo "=== $1 exit=$? end $(date -u +%H:%M:%S) dhmem-fuse-total=$(fuse $O/c-$1.log dhmem) d_qk-fuse-total=$(fuse $O/c-$1.log d_qk)" >> $S
  grep -E "^\[VAL|V10-EXPORT|BIT-EXACT|PARITY FAILURE|^Error|panicked" $O/c-$1.log | cut -c1-200 >> $S
}
probes() { # name lengths kq_trials rp_trials
  [ -e $O/c-$1.uor-lut ] || { echo "$1 did not export" >> $S; return 1; }
  ( sha256sum $O/c-$1.uor-lut; $RP $O/c-$1.uor-lut $D/clean_direct/train.tokens.u16 $4 16 $2 --mem-mode v11c; echo "exit=$?" ) > $O/probe-c-$1.log 2>&1
  grep -E "RECALL L=|self-check|panicked|^exit" $O/probe-c-$1.log | cut -c1-140 >> $S
  ( sha256sum $O/c-$1.uor-lut; $KQ $O/c-$1.uor-lut $D/clean_direct/train.tokens.u16 $3 16 16,64 --mem-mode v11c; echo "exit=$?" ) > $O/kq-c-$1.log 2>&1
  grep -E "self-check|t=0 hmem|SURV|BETA L= *[0-9]+\] ALL|panicked|^exit" $O/kq-c-$1.log | cut -c1-200 >> $S
}
echo "=== $(date -u +%FT%TZ) head $HEAD trainer $TSHA" >> $S
nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/gpu memory in use before vram smoke: /' >> $S
# VRAM smoke: poll the trainer's own memory every 0.5 s
( cd $O && $T $B --w-sh-out-init-q10 2048 --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8 --stop-at-step 10 --eval-every 1000 --v10-run v11c-vram --v10-data clean_direct --out $O/c-vram.uor-lut > $O/c-vram.log 2>&1 ) &
P=$!; PK=0
while kill -0 $P 2>/dev/null; do
  m=0; while IFS=", " read -r gp gm; do grep -qa c-vram.uor-lut /proc/$gp/cmdline 2>/dev/null && m=$gm; done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
  [ -n "$m" ] && [ "$m" -gt "$PK" ] && PK=$m; sleep 0.5
done
wait $P; E=$?; [ "$PK" -gt 0 ] || stop "VRAM poll never saw the trainer process"; echo "=== vram exit=$E peak trainer VRAM ${PK} MiB (bar 21504 MiB)" >> $S
grep -E "BIT-EXACT|PARITY FAILURE|^Error|panicked" $O/c-vram.log | cut -c1-200 >> $S
probes vram 16,64 16 16 || stop "vram smoke did not export"
grep -q "mismatches = 0" $O/kq-c-vram.log || stop "kqprobe self-check not clean on the vram export"
grep -qE "mismatches = [1-9]|self-check FAILED|panicked" $O/kq-c-vram.log $O/probe-c-vram.log && stop "probe self-check failed"
BIG=0; [ "$PK" -gt 21504 ] && BIG=1
train cal2048 clean_direct 2048 100 1000
train cal1024 clean_direct 1024 100 1000
mix100 $C > $O/c-mix100-combo.txt; mix100 $O/c-cal2048.log > $O/c-mix100-2048.txt; mix100 $O/c-cal1024.log > $O/c-mix100-1024.txt
for f in combo 2048 1024; do echo "mix100 $f: $(awk '{printf "%s=%s ", $1, $2}' $O/c-mix100-$f.txt)" >> $S; done
[ "$(wc -l < $O/c-mix100-combo.txt)" = "12" ] && [ "$(wc -l < $O/c-mix100-2048.txt)" = "12" ] && [ "$(wc -l < $O/c-mix100-1024.txt)" = "12" ] || stop "step-100 mix RMS lines missing"
score() { paste $O/c-mix100-combo.txt $O/c-mix100-$1.txt | awk '{l=log($4/$2); if(l<0)l=-l; s+=l; b=($4<17.5)?17.5-$4:(($4>39.9)?$4-39.9:0); t+=b} END{printf "%.4f %.3f", s/NR, t/NR}'; }
read L2 B2 <<< "$(score 2048)"; read L1 B1 <<< "$(score 1024)"
echo "choice: Q10 2048 mean|ln ratio to combo@100|=$L2 band distance=$B2 | Q10 1024 $L1 $B1" >> $S
R1=$(awk -v a=$L2 -v b=$L1 'BEGIN{print (a<=b)?2048:1024}'); R2=$(awk -v a=$B2 -v b=$B1 'BEGIN{print (a<=b)?2048:1024}')
[ "$R1" = "$R2" ] || stop "calibration rules disagree (ratio rule $R1, band rule $R2)"
QC=$R1; echo "chosen Q10 $QC (both rules)" >> $S
train prose clean_direct $QC 2000 1000
probes prose 16,64 128 128
[ "$BIG" = "1" ] && stop "peak VRAM ${PK} MiB > 21 GB: reporting before the 4k recall run"
train recall recall-synth-16-64-p100 $QC 4000 250
probes recall 16,64,512 128 128
echo V11C_DONE >> $S
