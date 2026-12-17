#!/usr/bin/env bash
# V11-F gates after the G4 stop (Studio ruling: matched paired check, then continue). Usage: v11fresume.sh HEAD
#   G1-G3 passed at 8e4c494 (gates-f.log). Only the paired check harness changed since, so first:
#   kernels: all 52 byte-identical to the PTX built at 8e4c494; the v11e and v11f smokes give the same files
#   G4 matched --grad-check-paired must PASS: V11-F on (z, b) identical to V11-E on clamp(z + b, +-4096)
#      planted defect B: no sqrt(d_head) in the bias gradient -> all 18 gated bias checks must fail and nothing else;
#      restore, rebuilt binary equals this script's first build
#   G5 100 steps of mode 10 at 6 x 2048: peak VRAM <= 21504 MiB; probes with 0 self-check mismatches; the new probes
#      reproduce PR 21's probe logs on its checkpoint
# Then exec v11f10k.sh, the single 10k run. Any failure stops the script; nothing is repaired.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; P=$R/v11dh16-runs; O=$R/v11f-runs; mkdir -p $O; S=$O/gates-f2.log; W=$R/v11f
K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu; M=$W/uor-r4-native/crates/uor-r4-core/src/model.rs
T=$W/uor-r4-native/target/release/uor-r4-cuda-train; WL=$W/experiments/wick-logs
stop() { echo "STOPPED: $1" >> $S; git -C $W checkout -- $K $M; echo V11F_STOPPED >> $S; exit 1; }
b16() { sha256sum $1 2>/dev/null | cut -c1-16; }
build() { (cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1 || stop "build $1"; }
clean() { [ "$(git -C $W diff | wc -l)" = 0 ] || stop "git diff not empty ($1)"; }
sm() { rm -f $O/smoke-$1.uor-lut; (cd $O && $T --gate1 --smoke-test $2 --out $O/smoke-$1.uor-lut > $O/smoke-$1.log 2>&1); }
plant() { perl -0pi -e "$2" $1; local n; n=$(git -C $W diff -U0 | grep -E '^[-+][^-+]' | tee -a $S | wc -l); [ "$n" = 2 ] || stop "defect not planted ($n lines)"; }
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$1" ] || stop "head is not $1"; clean start
pgrep -x uor-r4-cuda-tra > /dev/null && stop "a trainer is running"
[ "$(b16 $R/v11dh16/uor-r4-native/target/release/uor-r4-cuda-train)" = 6d240ea5b1d28761 ] || stop "PR 21 trainer"
build start; NB=$(b16 $T)
for p in kqprobe recallprobe; do (cd $WL/$p && cargo build -q --release) >> $O/build.log 2>&1 || stop "build $p"; done
KQ=$WL/kqprobe/target/release/kqprobe; RP=$WL/recallprobe/target/release/recallprobe
echo "=== $(date -u +%FT%TZ) head $1 trainer $NB kqprobe $(b16 $KQ) recallprobe $(b16 $RP)" >> $S
echo "--- G1 PTX" >> $S
ptx() { find $R/$1/uor-r4-native/target/release/build -name uor_r4_gate1.ptx -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2; }
grep -q '^STOPPED: G4 paired gradcheck' $O/gates-f.log || stop "gates-f.log does not end in the ruled G4 stop"
ch=$(git -C $W diff --name-only 8e4c494 HEAD | grep -v '^experiments/wick-logs/v11f/' | tr '\n' ' '); echo "  files changed since 8e4c494 outside wick-logs/v11f: $ch" >> $S
[ "$ch" = "uor-r4-native/crates/uor-r4-cuda-train/src/gradcheck.rs " ] || stop "more than the paired check harness changed"
rm -rf $O/k_now; mkdir $O/k_now; awk -v d=$O/k_now '/^\.visible \.entry|^\.entry/ {n=$0; sub(/.*\.entry /,"",n); sub(/\(.*/,"",n); f=d"/"n} f{print > f} /^}/{if(f){close(f); f=""}}' $(ptx v11f)
echo "  kernels: $(ls $O/k_now | wc -l) built, $(diff -rq $O/k_v11f $O/k_now | wc -l) differ from 8e4c494" >> $S
[ "$(ls $O/k_now | wc -l)" = 52 ] && [ "$(ls $O/k_v11f | wc -l)" = 52 ] && diff -rq $O/k_v11f $O/k_now > /dev/null || stop "kernels changed"
Q="--carrier-exact-bwd --norm-true-scale"; FS=e94d4c628e879a7b
for a in "v11e:0e5dd7d72513ee51" "v11f:$FS"; do n=${a%%:*}; sm $n "$Q --mem-mode $n"; e=$?; got=$(b16 $O/smoke-$n.uor-lut); echo "  smoke $n exit=$e $(grep -m1 -o BIT-EXACT $O/smoke-$n.log) file $got" >> $S
  [ $e = 0 ] && grep -q BIT-EXACT $O/smoke-$n.log && [ "$got" = "${a#*:}" ] || stop "smoke $n"; done
echo "--- G4 matched paired gradcheck" >> $S
$T --grad-check-paired --tier 6m > $O/gradcheck-matched.log 2>&1; e=$?
fcol() { grep -E '^  (input|b[01]) ' $1 | awk -F'|' '{v=$2; gsub(/ +/," ",v); print v}'; }
echo "  exit=$e | V11-F column: $(fcol $O/gradcheck-matched.log | wc -l) checks, $(diff <(fcol $O/gradcheck-paired.log) <(fcol $O/gradcheck-matched.log) | grep -c '^>') differ from 8e4c494's log" >> $S
grep -E '^\[PAIRED\] (seed .* summary|IDENTITY|RESULT)|^\[PAIRED\]   ' $O/gradcheck-matched.log | sed 's/^/  /' >> $S
gb=$(grep 'gate_bias h=16' $O/gradcheck-matched.log); echo "  gate bias: $(wc -l <<< "$gb") gated checks, $(grep -c FAIL <<< "$gb") fail" >> $S
[ $e = 0 ] && grep -q '^\[PAIRED\] RESULT: PASS' $O/gradcheck-matched.log && grep -qE 'IDENTITY: FD losses differing 0 of [1-9][0-9]* \| gradient elements differing 0 of [1-9]' $O/gradcheck-matched.log && [ "$(wc -l <<< "$gb")" = 18 ] || stop "G4 matched paired gradcheck"
$T --grad-check --tier 6m > $O/gradcheck-single.log 2>&1; echo "  single exit=$? | $(grep RESULT $O/gradcheck-single.log | head -1) | lines changed from PR 21: $(diff $P/gradcheck-single.log $O/gradcheck-single.log | grep -c '^>')" >> $S
echo "--- G4 planted defect B: the bias gradient without sqrt(d_head)" >> $S
plant $K 's/sqrtf\(static_cast<float>\(d_head\)\) \* fminf\(fmaxf\(dz/fminf(fmaxf(dz/'
build defB; $T --grad-check-paired --tier 6m > $O/gradcheck-defB.log 2>&1
n=$(grep 'gate_bias h=16' $O/gradcheck-defB.log | grep -c FAIL); m=$(grep -E '^\[PAIRED\]   ' $O/gradcheck-defB.log | grep -vc gate_bias)
echo "  $(grep RESULT $O/gradcheck-defB.log) | gated bias checks failing $n of 18, other misses $m | $(grep -m1 'gate_bias h=16' $O/gradcheck-defB.log | tr -s ' ')" >> $S
git -C $W checkout -- $K; clean G4; build after-G4
[ "$n" = 18 ] && [ "$m" = 0 ] || stop "G4 defect B was not caught cleanly"
[ "$(b16 $T)" = "$NB" ] || stop "G4 clean rebuild is $(b16 $T), not $NB"
sm v11f-final "$Q --mem-mode v11f"; [ "$(b16 $O/smoke-v11f-final.uor-lut)" = "$FS" ] || stop "G4 final smoke differs"
echo "  restored: git diff empty, rebuilt binary $(b16 $T) and smoke $FS equal G2's" >> $S
echo "--- G5 VRAM and probes" >> $S
V11E10K_LIB=1; . $R/v11-runs/v11e10k.sh $1 $NB
O=$R/v11f-runs; W=$R/v11f; S=$O/gates-f2.log; T=$W/uor-r4-native/target/release/uor-r4-cuda-train; KQ=$WL/kqprobe/target/release/kqprobe; RP=$WL/recallprobe/target/release/recallprobe
stop() { echo "STOPPED: $1" >> $S; echo V11F_STOPPED >> $S; exit 1; }
MM=v11f; rm -f $O/e-g5.uor-lut $O/peak $O/peak.done
( while [ ! -e $O/peak.done ] && kill -0 $$ 2>/dev/null; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | while IFS=", " read -r gp gm; do grep -qa e-g5.uor-lut /proc/$gp/cmdline 2>/dev/null && echo $gm >> $O/peak; done; sleep 0.5; done ) &
train g5 $RD 2048 100 1000 "$SH"; touch $O/peak.done; wait; PK=$(sort -n $O/peak 2>/dev/null | tail -1); rm -f $O/peak.done
echo "  peak trainer VRAM at 6 x 2048: ${PK:-none} MiB (bar 21504; PR 21 about 13022) | $(grep '^\[GATEBIAS step=  100\]' $O/e-g5.log | cut -c1-300)" >> $S
[ -n "$PK" ] && [ "$PK" -le 21504 ] || stop "G5 VRAM"
probes g5 16,64,512 16,64,512 16
[ "$(grep -c '^\[ZEFF L=512\] ALL' $O/kq-e-g5.log)" = 8 ] || stop "G5 no ZEFF lines"
cp $P/e-dh16.uor-lut $O/e-ref21.uor-lut; MM=v11e; probes ref21 16,64,128,256,512 16,64,512 128
for a in probe kq; do f=$(diff <(grep -v uor-lut $P/$a-e-dh16.log) <(grep -v uor-lut $O/$a-e-ref21.log) | grep -c '^[<>]'); echo "  new $a on PR 21's checkpoint: $f lines differ from PR 21's log ($(wc -l < $O/$a-e-ref21.log) lines)" >> $S; [ "$f" = 0 ] || stop "G5 $a changed on V11-E"; done
rm -f $O/e-ref21.uor-lut
echo "V11F_GATES_DONE $(date -u +%FT%TZ) trainer $NB kqprobe $(b16 $KQ) recallprobe $(b16 $RP)" >> $S
exec bash $O/v11f10k.sh $1 $NB
