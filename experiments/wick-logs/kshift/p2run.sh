#!/usr/bin/env bash
# Studio 15 Dec, step 2: P2, the gain-matched prose run for S2 (--mem-mode d2_kshift_tied), same gated binary, no code change.
#   init1      1-step prose export (P1 flags), for the step-0 key-radius check (kqprobe RNORM).
#   cal2048    100-step prose smoke, P1 flags with --w-sh-out-init-q10 2048.
#   cal1024    100-step prose smoke, P1 flags with --w-sh-out-init-q10 1024.
#   choice     the Q10 whose step-100 mix RMS is closest to the combined run's own step-100 mix RMS
#              (mean over b0..b11 of |ln(mix / mix_combo)|); it must also be the one closer to the 17.5..39.9 band
#              (mean distance of the 12 block values to the band). If the two rules disagree, stop and report.
#   p2         2,000 prose steps, P1 flags with the chosen Q10; then recallprobe L=16,64 and kqprobe L=16,64.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/ks-runs; S=$O/runs3.log; W=$R/qk
stop() { echo "STOPPED: $1" >> $S; echo P2_STOPPED >> $S; exit 1; }
[ "$(git -C $W rev-parse --short HEAD)" = "f21f510" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
[ "$(sha256sum $T | cut -c1-16)" = "6aa92a1932448f3c" ] || stop "trainer binary changed"
RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
KQ=$R/probe15/target/release/kqprobe
C=$R/gb-runs/combo-7k.log
PD="--tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8 --v10-data clean_direct"
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --mem-mode d2_kshift_tied"
mix100() { grep "^\[P2    step=  100\]" $1 | sed -E 's/.* (b[0-9]+) rms x_norm=[0-9.]+ conv=[0-9.]+ mix=([0-9.]+).*/\1 \2/' | sort -V; }
run() { # name q10 stop eval
  echo "=== $1 (Q10 $2, stop $3) start $(date -u +%H:%M:%S)" >> $S
  (cd $O && $T $B --w-sh-out-init-q10 $2 $PD --stop-at-step $3 --eval-every $4 --v10-run ks-$1 --out $O/$1.uor-lut > $O/$1.log 2>&1)
  echo "=== $1 exit=$? end $(date -u +%H:%M:%S)" >> $S
  grep -E "^\[VAL|V10-EXPORT|^Error" $O/$1.log | cut -c1-200 >> $S
  [ -e $O/$1.uor-lut ] || stop "$1 did not export"
}
echo "=== $(date -u +%FT%TZ) head f21f510 trainer 6aa92a1932448f3c kqprobe $(sha256sum $KQ | cut -c1-16)" >> $S
run init1 4096 1 1000
run cal2048 2048 100 1000
run cal1024 1024 100 1000
mix100 $C > $O/mix100-combo.txt; mix100 $O/cal2048.log > $O/mix100-2048.txt; mix100 $O/cal1024.log > $O/mix100-1024.txt
for f in combo 2048 1024; do echo "mix100 $f: $(awk '{printf "%s=%s ", $1, $2}' $O/mix100-$f.txt)" >> $S; done
[ "$(wc -l < $O/mix100-combo.txt)" = "12" ] && [ "$(wc -l < $O/mix100-2048.txt)" = "12" ] && [ "$(wc -l < $O/mix100-1024.txt)" = "12" ] || stop "step-100 mix RMS lines missing"
score() { paste $O/mix100-combo.txt $O/mix100-$1.txt | awk '{l=log($4/$2); if(l<0)l=-l; s+=l; b=($4<17.5)?17.5-$4:(($4>39.9)?$4-39.9:0); t+=b} END{printf "%.4f %.3f", s/NR, t/NR}'; }
read L2 B2 <<< "$(score 2048)"; read L1 B1 <<< "$(score 1024)"
echo "choice: Q10 2048 mean|ln ratio to combo@100|=$L2 band distance=$B2 | Q10 1024 $L1 $B1" >> $S
R1=$(awk -v a=$L2 -v b=$L1 'BEGIN{print (a<=b)?2048:1024}'); R2=$(awk -v a=$B2 -v b=$B1 'BEGIN{print (a<=b)?2048:1024}')
[ "$R1" = "$R2" ] || stop "calibration rules disagree (ratio picks $R1, band picks $R2)"
Q=$R1; echo "chosen Q10 $Q" >> $S
run p2 $Q 2000 1000
( sha256sum $O/p2.uor-lut; $RP $O/p2.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64 --mem-mode d2_kshift_tied; echo "exit=$?" ) > $O/probe-p2.log 2>&1
grep -E "RECALL L=|self-check" $O/probe-p2.log | cut -c1-120 >> $S
( sha256sum $O/p2.uor-lut; $KQ $O/p2.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64 --mem-mode d2_kshift_tied; echo "exit=$?" ) > $O/kq-p2.log 2>&1
grep -E "self-check|t=0 hmem|^exit" $O/kq-p2.log >> $S
echo P2_DONE >> $S
