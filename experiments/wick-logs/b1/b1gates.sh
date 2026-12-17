#!/usr/bin/env bash
# B1 gates (Studio rulings 17 Dec on PR 26 and PR 27): the routed-expert weight gradients as a deterministic grouped GEMM
# (no atomicAdd, same 5e-4 mask), and the resumed-export overflow count restricted to groups this run trained.
# Usage: b1gates.sh HEAD (short, 7 characters). Stops at the first failure. Main's trainer is built from origin/main.
#   P0  clean worktree at HEAD on top of origin/main; build B1, main, contract-ref, ovfcraft; gates/selftest.sh passes
#   S1  the 13 legacy mode smokes keep main's reference files (B1 changes no weight-code-0 path)
#   S2  fresh e8v10 smoke on B1: every exported group equals Q(shadow), 0 stray, GPU == CPU == disk
#   R1  0-step resume of V11-F on B1: parity 0xbee16f5a6dd04a4d, val NLL 2.3175, weights equal the file, WO-04 12/12, 0 skipped
#   G1  --grad-compare at step 1 (the old atomicAdd kernel and B1 on the same inputs, every block): V11-F weights on a prose batch
#       and on a recall batch, and a fresh smoke-shape model: grad_up and grad_down rel L2 <= 1e-5 and cosine >= 0.999999,
#       d_carrier and d_gate_diff bit-identical
#   G2  planted defect, must fail G1's bar: the GEMM drops each expert's last partial tile of routes (one line of the .cu).
#       Reported, not required: a second build without the 5e-4 mask on the grad_down rows
#   O1  overflow fix: a copy of V11-F whose block-5 up group 0 of all 120 experts re-quantizes past raw G 32767 (ovfcraft).
#       0-step resume: main refuses the export; B1 exports it with all 120 exempt as untrained, weights equal the crafted file,
#       parity reproduced
#   O2  1 training step from the crafted file: B1 exports (training clamps the touched shadows, so they no longer overflow)
#   O2b planted: every up shadow uploaded 1 ulp from its decoded value (one line of the resume); the 0-step export of the
#       crafted file must refuse with all 120 overflows counted. R1 also runs main's trainer (commit = origin/main checked in
#       R1, C1 and N1) and requires its parity, step-0 VAL line and weights to equal B1's. G1 checks its own parser rejects
#       NaN, inf and missing fields. C1 also reports the step-20 train NLL (no bar)
#   C1  20 fresh e8v10 smokes on main and 20 on B1: every B1 step-20 val NLL within max(main's 20-run spread, 0.002) of
#       main's 20-run mean
#   N1  2,000 steps of arm P's prose run (PR 25: --steps 20000 --stop-at-step 2000, clean_direct) on main and on B1:
#       B1 val NLL at step 2000 <= main's + 0.005; no NaN; parity; tok/s reported (arm P's logged step-2000 val is 3.3004)
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data
G=$1; W=$R/b1; WM=$R/b1-main; WL=$W/experiments/wick-logs; GATE_DIR=$R/b1-runs/gates-$G; mkdir -p "$GATE_DIR"; GATE_LOG=$GATE_DIR/b1.log
. "$WL/gates/lib.sh"
GATE_W=$W; GATE_TOKENIZER=$D/tokenizer.json; GATE_CR=$WL/contract/contract-ref/target/release/contract-ref
T=$W/uor-r4-native/target/release/uor-r4-cuda-train; TM=$WM/uor-r4-native/target/release/uor-r4-cuda-train; O=$GATE_DIR
OC=$WL/b1/ovfcraft/target/release/ovfcraft
CK=$R/memmode-runs/e-f10k.stamped.uor-lut; WANT=0xbee16f5a6dd04a4d; RI=$D/recall-interleaved-16-512; CD=$D/clean_direct
V0="--lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --mem-mode v11f"
V="--tokenizer $D/tokenizer.json $V0"; SH6="--batch 6 --seq-len 2048 --eval-every 250"
B="--gate1 --tier 6m $V $SH6"
SM="--gate1 --smoke-test $V"
planes() { grep "^\[V10-PLANES\] $2 " "$1" | tail -1 | grep -oE "[0-9]+ equal Q\(shadow\), [0-9]+ keep the resumed file's planes, [0-9]+ stray.*"; }
gc_check() { # LOG NBLOCKS -> one summary line; fails unless NBLOCKS compare lines all meet the G1 bar. Each line must carry
  # exactly 2 rel_l2=, 2 cos= and 2 mismatches= fields, every value a finite unsigned number (NaN, inf or a sign fail the line).
  awk -v want=$2 '/^\[GRAD-COMPARE\]/ { n++; nr = 0; nc = 0; nm = 0
      for (i = 1; i <= NF; i++) {
        if ($i ~ /^rel_l2=/) { nr++; s = substr($i, 8); if (s !~ /^[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?$/) badv++; v = s + 0; if (v > rel) rel = v }
        if ($i ~ /^cos=/) { nc++; s = substr($i, 5); if (s !~ /^[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?$/) badv++; c = s + 0; if (!seen) { minc = c; seen = 1 } if (c < minc) minc = c }
        if ($i ~ /^mismatches=/) { nm++; s = substr($i, 12); if (s !~ /^[0-9]+\/[0-9]+$/) badv++; split(s, a, "/"); mm += a[1] } }
      if (nr != 2 || nc != 2 || nm != 2) badf++ }
    END { printf "%d blocks, worst rel_l2 %.3e, lowest cosine %.9f, d_carrier + d_gate_diff bit mismatches %d, malformed lines %d, non-finite values %d", n, rel, minc, mm, badf, badv
          exit !(n == want && seen && rel <= 1e-5 && minc >= 0.999999 && mm == 0 && badf == 0 && badv == 0) }' "$1"; }
weights_equal_but_val() { # A B: g_v10_weights_equal that also ignores bytes 84-87, the header's recorded val NLL (a 0-step export
  # records the val NLL measured on its weights; a file written by ovfcraft carries its source file's)
  local ma mb hi
  ma=$(od -An -t u4 -j 88 -N 4 "$1" | tr -d ' '); mb=$(od -An -t u4 -j 88 -N 4 "$2" | tr -d ' ')
  [ -n "$ma" ] && [ -n "$mb" ] && [ "$ma" -le 4096 ] && [ "$mb" -le 4096 ] || return 1
  [ "$(stat -c %s "$1")" = "$(stat -c %s "$2")" ] || return 1
  hi=$((128 + (ma > mb ? ma : mb)))
  [ "$(cmp -l "$1" "$2" 2>&1 | awk -v hi=$hi '{o = $1 - 1; if (!((o >= 84 && o < 92) || (o >= 128 && o < hi))) n++} END {print n + 0}')" = 0 ]; }
gc_lines() { grep -c '^\[GRAD-COMPARE\]' "$1"; }
val_at() { grep -E "^\[VAL +step= *$2/" "$1" | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2; }

# ---------- P0
g_say "=== $(date -u +%FT%TZ) B1 gates, head $G"
git -C $W fetch -q origin || g_stop "P0 fetch"
OM=$(git -C $W rev-parse origin/main)
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$G" ] && [ "$(git -C $W status --porcelain --untracked-files=no | wc -l)" = 0 ] || g_stop "P0 worktree is not a clean $G"
[ "$(git -C $W merge-base HEAD origin/main)" = "$OM" ] || g_stop "P0 $G is not on top of origin/main"
git -C $WM checkout -q --detach $OM && [ "$(git -C $WM status --porcelain --untracked-files=no | wc -l)" = 0 ] || g_stop "P0 main worktree"
pgrep -x uor-r4-cuda-tra > /dev/null && g_stop "P0 a trainer is running"
(cd $W/uor-r4-native && CARGO_TARGET_DIR=$W/uor-r4-native/target cargo build -q --release -p uor-r4-cuda-train) > $O/build.log 2>&1 || g_stop "P0 build B1"
(cd $WM/uor-r4-native && CARGO_TARGET_DIR=$WM/uor-r4-native/target cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1 || g_stop "P0 build main"
for p in contract/contract-ref b1/ovfcraft; do (cd $WL/$p && cargo build -q --release) >> $O/build.log 2>&1 || g_stop "P0 build $p"; done
bash $WL/gates/selftest.sh $O/selftest > $O/selftest.out 2>&1 && grep -q SELFTEST_PASS $O/selftest.out || g_stop "P0 gate selftest: $(tail -3 $O/selftest.out | tr '\n' ' ')"
g_say "P0 pass: B1 $(g_b16 $T) | main $(git -C $WM rev-parse --short=7 HEAD) $(g_b16 $TM) | selftest $(grep -c '^ok' $O/selftest.out) cases ok, $(grep -c '^BAD' $O/selftest.out) bad"

# ---------- S1
g_legacy_smokes $T $O $R/rotor-runs/g0ref || g_stop "S1 legacy smokes"
g_say "S1 pass: 13 legacy smokes keep main's reference files"

# ---------- S2
(cd $O && $T $SM --v10-run s2 --v10-data smoke --out $O/s2.uor-lut > $O/s2.log 2>&1) || g_stop "S2 smoke exit $?"
p=$(g_parity $O/s2.log) || g_stop "S2 parity"; pl=$(planes $O/s2.log $O/s2.uor-lut)
grep -qE " 0 keep the resumed file's planes, 0 stray, overflow_groups=0$" <<< "$pl" || g_stop "S2 planes [$pl]"
g_say "S2 pass: fresh e8v10 smoke parity $p | $pl"

# ---------- R1
r1() { # NAME TRAINER STEPS FILE [extra] -> a resume on the recall data
  (cd $O && $2 $B --steps $3 --resume $4 --tokens-path $RI/train.tokens.u16 --mask-path $RI/train.mask.u8 --v10-run $1 \
     --v10-data recall-interleaved-16-512 ${5:-} --out $O/$1.uor-lut > $O/$1.log 2>&1); }
r1 r1-zero $T 0 $CK || g_stop "R1 exit $?"
p=$(g_parity $O/r1-zero.log) || g_stop "R1 parity"; [ "$p" = "$WANT" ] || g_stop "R1 parity $p, want $WANT"
grep -qE "^\[VAL step= +0\] NLL=2\.3175 " $O/r1-zero.log || g_stop "R1 step-0 val NLL $(grep -m1 -oE '^\[VAL step= +0\] NLL=[0-9.]+' $O/r1-zero.log)"
grep -q "trainer_commit=$(git -C $W rev-parse HEAD) " $O/r1-zero.log || g_stop "R1 the export was not written by a trainer built from HEAD"
g_v10_weights_equal $CK $O/r1-zero.uor-lut || g_stop "R1 bytes outside the manifest differ from V11-F"
r1 r1-zero-main $TM 0 $CK || g_stop "R1 main exit $?"
grep -q "trainer_commit=$OM " $O/r1-zero-main.log || g_stop "R1 main's export was not written by a trainer built from origin/main"
[ "$(g_parity $O/r1-zero-main.log)" = "$p" ] || g_stop "R1 main parity $(g_parity $O/r1-zero-main.log), B1 $p"
[ "$(grep -m1 -E '^\[VAL step= +0\]' $O/r1-zero-main.log)" = "$(grep -m1 -E '^\[VAL step= +0\]' $O/r1-zero.log)" ] || g_stop "R1 main and B1 step-0 VAL lines differ"
g_v10_weights_equal $O/r1-zero-main.uor-lut $O/r1-zero.uor-lut || g_stop "R1 main's and B1's 0-step exports differ outside the manifest"
g_contract_ref r1 $O/r1-zero.uor-lut $O/selftest/fx/tail.tokens.u16 $O/selftest/fx/tail.mask.u8 || g_stop "R1 contract-ref"
g_contract r1 $O/r1-zero.uor-lut $O/cref-r1/greedy_log.json || g_stop "R1 contract"
g_say "R1 pass: parity $p, val NLL 2.3175, weights equal V11-F, WO-04 passes; main's trainer ($(git -C $WM rev-parse --short=7 HEAD)) gives the same parity, step-0 VAL line and weights | $(planes $O/r1-zero.log $O/r1-zero.uor-lut)"

# ---------- G1
gc() { # NAME TRAINER DATA -> one step of --grad-compare on V11-F
  (cd $O && $2 $B --steps 1 --grad-compare --resume $CK --tokens-path $D/$3/train.tokens.u16 --mask-path $D/$3/train.mask.u8 \
     --v10-run $1 --v10-data $3 --out $O/$1.uor-lut > $O/$1.log 2>&1); }
for ds in clean_direct recall-interleaved-16-512; do
  gc g1-$ds $T $ds || g_stop "G1 $ds exit $?"
  s=$(gc_check $O/g1-$ds.log 12) || g_stop "G1 $ds: $s"
  g_say "G1 pass ($ds, V11-F): $s"
done
(cd $O && $T $SM --steps 1 --grad-compare --v10-run g1-smoke --v10-data smoke --out $O/g1-smoke.uor-lut > $O/g1-smoke.log 2>&1) || g_stop "G1 smoke exit $?"
s=$(gc_check $O/g1-smoke.log 6) || g_stop "G1 smoke shape: $s"
g_say "G1 pass (fresh smoke shape d=256 inter=64): $s"
# The parser must reject a non-finite value or a missing field (copies of the prose log with one line edited).
L=$O/g1-clean_direct.log
for bad in 's/rel_l2=[^ ]*/rel_l2=inf/' 's/cos=[^ ]*/cos=NaN/' 's/ cos=[^ ]*//' 's/mismatches=[^ ]*/mismatches=x/'; do
  sed "0,/^\[GRAD-COMPARE\]/{/^\[GRAD-COMPARE\]/$bad;}" $L > $O/gc-bad.log
  [ "$(cmp -s $L $O/gc-bad.log; echo $?)" = 1 ] || g_stop "G1 parser check: the edit [$bad] changed nothing"
  ! gc_check $O/gc-bad.log 12 > /dev/null || g_stop "G1 parser accepted a log edited with [$bad]"
done
g_say "G1 parser check: rel_l2=inf, cos=NaN, a missing cos= and a malformed mismatches= are each rejected"

# ---------- G2
plant() { # NAME PERL-EDIT REQUIRED -> builds a planted B1 in a throwaway worktree and runs G1's prose compare on it
  local pw=$R/b1-plant-$1 cu=uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu e s n
  git -C $W worktree remove --force $pw 2>/dev/null; git -C $W worktree add -q --detach $pw HEAD || g_stop "G2 plant $1 worktree"
  perl -0pi -e "$2" $pw/$cu
  [ "$(git -C $pw diff --stat | tail -1 | grep -oE '[0-9]+ (file|insertion|deletion)' | tr '\n' ' ')" = "1 file 1 insertion 1 deletion " ] || g_stop "G2 plant $1 did not change exactly one line"
  (cd $pw/uor-r4-native && CARGO_TARGET_DIR=$R/b1-plant-target cargo build -q --release -p uor-r4-cuda-train) > $O/plant-$1.build.log 2>&1 || g_stop "G2 plant $1 build"
  gc g2-$1 $R/b1-plant-target/release/uor-r4-cuda-train clean_direct; e=$?
  git -C $W worktree remove --force $pw
  n=$(gc_lines $O/g2-$1.log); s=$(gc_check $O/g2-$1.log 12)
  if [ $e = 0 ] && [ "$n" = 12 ] && ! gc_check $O/g2-$1.log 12 > /dev/null; then g_say "G2 plant $1 caught: $s"
  elif [ "$3" = required ]; then g_stop "G2 plant $1 was not caught: exit $e, $s"
  else g_say "G2 plant $1 (reported only) NOT caught: exit $e, $s"; fi; }
plant lasttile 's/for \(int m0 = s0; m0 < s1; m0 \+= 16\) \{/for (int m0 = s0; m0 + 16 <= s1; m0 += 16) {/' required
plant nomask 's/gd_rows\[m \* d_model \+ i\] = \(fabsf\(g\) > 5e-4f\) \? g : 0\.0f;/gd_rows[m * d_model + i] = g;/' reported
rm -rf $R/b1-plant-target

# ---------- O1
$OC $CK $O/ovf-craft.uor-lut 5 > $O/ovfcraft.log 2>&1 || g_stop "O1 ovfcraft: $(tail -1 $O/ovfcraft.log)"
pc=$(grep -oE 'parity 0x[0-9a-f]{16}' $O/ovfcraft.log | cut -d' ' -f2)
r1 o1-main $TM 0 $O/ovf-craft.uor-lut; e=$?
[ $e != 0 ] && grep -q "V10 EXPORT REFUSED: 120 groups have raw G > 32767" $O/o1-main.log || g_stop "O1 main did not refuse the crafted file (exit $e)"
r1 o1-b1 $T 0 $O/ovf-craft.uor-lut || g_stop "O1 B1 exit $?: $(grep -m1 -E 'REFUSED|^Error' $O/o1-b1.log)"
p=$(g_parity $O/o1-b1.log) || g_stop "O1 parity"; [ "$p" = "$pc" ] || g_stop "O1 parity $p, crafted file $pc"
! weights_equal_but_val $CK $O/ovf-craft.uor-lut || g_stop "O1 the weight comparison cannot tell the crafted file from V11-F"
weights_equal_but_val $O/ovf-craft.uor-lut $O/o1-b1.uor-lut || g_stop "O1 B1's export differs from the crafted file outside the manifest and the val NLL field"
pl=$(planes $O/o1-b1.log $O/o1-b1.uor-lut); grep -qE "overflow_groups=0 \(120 raw-G overflows on groups this run never trained" <<< "$pl" || g_stop "O1 planes [$pl]"
g_say "O1 pass: main refuses ($(grep -m1 -oE 'V10 EXPORT REFUSED: [0-9]+ groups' $O/o1-main.log)); B1 exports the crafted file unchanged, parity $p | $pl"

# ---------- O2
(cd $O && $T $B --steps 1 --eval-every 1 --resume $O/ovf-craft.uor-lut --tokens-path $RI/train.tokens.u16 --mask-path $RI/train.mask.u8 \
   --v10-run o2 --v10-data recall-interleaved-16-512 --out $O/o2.uor-lut > $O/o2.log 2>&1) || g_stop "O2 exit $?: $(grep -m1 -E 'REFUSED|^Error' $O/o2.log)"
g_parity $O/o2.log > /dev/null || g_stop "O2 parity"; pl=$(planes $O/o2.log $O/o2.uor-lut)
u=$(grep -oE '\(([0-9]+) raw-G overflows on groups this run never trained' <<< "$pl" | grep -oE '[0-9]+' | head -1); u=${u:-0}
[ "$u" -lt 120 ] || g_stop "O2 all 120 crafted groups were exempt after a training step [$pl]"
g_say "O2 pass: 1 step from the crafted file exports ($u of the 120 crafted groups untrained and exempt; training clamps the shadows of the others, which then do not overflow) | $pl"

# ---------- O2b
# Planted: every up-matrix shadow is uploaded 1 ulp away from its decoded value (one line of the resume). The 0-step export of
# the crafted file must then count all 120 crafted overflows as trained and refuse.
pw=$R/b1-plant-ulp; rs=uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs
git -C $W worktree remove --force $pw 2>/dev/null; git -C $W worktree add -q --detach $pw HEAD || g_stop "O2b worktree"
perl -0pi -e 's/drv\.htod_copy_into\(&deq, &mut gb\.up_shadow\)\?;/drv.htod_copy_into(&deq.iter().map(|x| f32::from_bits(x.to_bits() ^ 1)).collect::<Vec<f32>>(), &mut gb.up_shadow)?;/' $pw/$rs
[ "$(git -C $pw diff --stat | tail -1 | grep -oE '[0-9]+ (file|insertion|deletion)' | tr '\n' ' ')" = "1 file 1 insertion 1 deletion " ] || g_stop "O2b plant did not change exactly one line"
(cd $pw/uor-r4-native && CARGO_TARGET_DIR=$R/b1-plant-target cargo build -q --release -p uor-r4-cuda-train) > $O/plant-ulp.build.log 2>&1 || g_stop "O2b plant build"
r1 o2b $R/b1-plant-target/release/uor-r4-cuda-train 0 $O/ovf-craft.uor-lut; e=$?
git -C $W worktree remove --force $pw; rm -rf $R/b1-plant-target
[ $e != 0 ] && grep -q "V10 EXPORT REFUSED: 120 exported groups have raw G > 32767" $O/o2b.log || g_stop "O2b the 1-ulp plant was not refused (exit $e): $(grep -m1 -E 'V10-PLANES|REFUSED|^Error' $O/o2b.log | cut -c1-200)"
g_say "O2b plant caught: $(grep -m1 -oE 'V10 EXPORT REFUSED: [0-9]+ exported groups' $O/o2b.log) (shadows 1 ulp from the file's decoded weights count as trained)"

# ---------- C1
rm -f $O/c1-main.vals $O/c1-b1.vals $O/c1-main.train $O/c1-b1.train
for b in main:$TM:$OM b1:$T:$(git -C $W rev-parse HEAD); do n=${b%%:*}; t=${b#*:}; c=${t#*:}; t=${t%%:*}
  for i in $(seq -w 1 20); do
    (cd $O && $t $SM --v10-run c1-$n-$i --v10-data smoke --out $O/c1-$n-$i.uor-lut > $O/c1-$n-$i.log 2>&1) || g_stop "C1 $n smoke $i exit $?"
    g_parity $O/c1-$n-$i.log > /dev/null || g_stop "C1 $n smoke $i parity"
    grep -q "trainer_commit=$c " $O/c1-$n-$i.log || g_stop "C1 $n smoke $i was not exported by a trainer built from $c"
    val_at $O/c1-$n-$i.log 20 >> $O/c1-$n.vals
    grep -E "^\[TRAIN +step= *20/20\]" $O/c1-$n-$i.log | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2 >> $O/c1-$n.train
  done
  [ "$(wc -l < $O/c1-$n.vals)" = 20 ] && [ "$(wc -l < $O/c1-$n.train)" = 20 ] || g_stop "C1 $n: $(wc -l < $O/c1-$n.vals) val and $(wc -l < $O/c1-$n.train) train step-20 NLLs, want 20 each"
done
for n in main b1; do g_say "C1 $n step-20 train NLL (reported, no bar): $(awk '{s += $1; if (NR == 1 || $1 < lo) lo = $1; if (NR == 1 || $1 > hi) hi = $1} END {printf "mean %.5f range %.4f-%.4f spread %.4f", s / NR, lo, hi, hi - lo}' $O/c1-$n.train)"; done
s=$(awk 'NR == FNR { m += $1; if (NR == 1 || $1 < lo) lo = $1; if (NR == 1 || $1 > hi) hi = $1; nm++; next }
  { b[++nb] = $1; mb += $1 }
  END { mean = m / nm; tol = (hi - lo > 0.002) ? hi - lo : 0.002; bad = 0
        for (i = 1; i <= nb; i++) { d = b[i] - mean; if (d < 0) d = -d; if (d > tol) bad++ }
        printf "main mean %.5f spread %.4f (range %.4f-%.4f) tolerance %.4f | B1 mean %.5f, %d of %d B1 runs outside", mean, hi - lo, lo, hi, tol, mb / nb, bad, nb
        exit bad != 0 }' $O/c1-main.vals $O/c1-b1.vals) || g_stop "C1 smoke losses: $s"
g_say "C1 pass (step-20 val NLL, 20 smokes each): $s"

# ---------- N1
n1() { # NAME TRAINER
  G_WATCH_SECS=30 g_train n1-$1 $O/n1-$1.log -- bash -c "cd $O && exec $2 --gate1 --tier 6m $V --steps 20000 --batch 6 --seq-len 2048 \
    --w-sh-out-init-q10 2048 --tokens-path $CD/train.tokens.u16 --mask-path $CD/train.mask.u8 --stop-at-step 2000 --eval-every 250 \
    --v10-run n1-$1 --v10-data clean_direct --out $O/n1-$1.uor-lut" || g_stop "N1 $1 run"
  grep -qE "^\[DONE TRAIN\] 2000 steps " $O/n1-$1.log || g_stop "N1 $1 DONE TRAIN: $(grep 'DONE TRAIN' $O/n1-$1.log | cut -c1-120)"
  g_parity $O/n1-$1.log > /dev/null || g_stop "N1 $1 parity"
  grep -q "trainer_commit=$3 " $O/n1-$1.log || g_stop "N1 $1 was not exported by a trainer built from $3"; }
n1 main $TM $OM; n1 b1 $T $(git -C $W rev-parse HEAD)
vm=$(val_at $O/n1-main.log 2000); vb=$(val_at $O/n1-b1.log 2000)
[ -n "$vm" ] && [ -n "$vb" ] || g_stop "N1 step-2000 val NLL missing (main [$vm], B1 [$vb])"
awk -v m=$vm -v b=$vb 'BEGIN { exit !(b <= m + 0.005) }' || g_stop "N1 B1 val NLL $vb > main $vm + 0.005"
tm=$(grep 'DONE TRAIN' $O/n1-main.log | grep -oE '[0-9]+ train tok/s'); tb=$(grep 'DONE TRAIN' $O/n1-b1.log | grep -oE '[0-9]+ train tok/s')
g_say "N1 pass: step-2000 val NLL B1 $vb vs main $vm (bar $(awk -v m=$vm 'BEGIN{printf "%.4f", m + 0.005}'); arm P logged 3.3004) | main $tm, B1 $tb | dhmem main $(g_fuse $O/n1-main.log dhmem) B1 $(g_fuse $O/n1-b1.log dhmem)"
for s in 250 500 1000 1500 2000; do g_say "N1 val step $s: main $(val_at $O/n1-main.log $s) | B1 $(val_at $O/n1-b1.log $s)"; done
g_say "B1_GATES_PASS $(date -u +%FT%TZ) trainer $(g_b16 $T)"
