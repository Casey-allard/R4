#!/usr/bin/env bash
# B2 gates (Studio ruling 17 Dec on PR 28): tiled weight gradients, the v10 routed-expert forward on INT8 tensor cores, and a
# faster optimizer commit, each keeping the old kernel's per-output summation order and expressions, so every touched tensor
# is meant to be bit-identical to main. Usage: b2gates.sh HEAD (short, 7 characters). Stops at the first failure.
# Main's trainer is built from origin/main (9077a34 when written).
#   P0  clean worktree at HEAD on top of origin/main; build B2, main, contract-ref; gates/selftest.sh passes
#   S1  the 13 legacy mode smokes keep main's reference files
#   S2  fresh e8v10 smoke on B2: every exported group equals Q(shadow), 0 stray, GPU == CPU == disk
#   X1  the same smoke on main: same parity, same step-20 VAL line, exported weights byte-identical to S2's
#   R1  0-step resume of V11-F on B2 and main: parity 0xbee16f5a6dd04a4d, val NLL 2.3175, weights equal the file and each
#       other, WO-04 12/12 on B2's export
#   X2  on prose (clean_direct) and on recall (recall-interleaved-16-512), from V11-F:
#       (a) 20 steps of B2 with --grad-compare-steps 20: at every step, every replaced kernel against its old kernel on that
#           step's inputs, 243 lines per step, all 0 differing bits (the exactness of the whole 20-step trajectory);
#       (b) 10 steps on main twice and on B2: main's two runs must be byte-identical (else main's own float-atomicAdd trunk
#           gradients made it unrepeatable and the gate stops as an instrument fault), and B2's export, parity and VAL line
#           must equal main's. Main itself is not repeatable at 17-20 recall steps or 50 prose steps (b2-runs/bisect)
#   G1  --grad-compare at step 1 on V11-F prose, V11-F recall and a fresh smoke: B1's 12/12/6 lines still meet B1's bar, and
#       every B2 line (3 + 20 per block: the new kernels against the old ones on the same inputs) has 0 bit mismatches.
#       B2's bar is stricter than the ruling's (rel L2 <= 1e-5, cosine >= 0.999999 on every touched gradient tensor): 0
#       differing bits gives rel L2 0 and cosine 1. The parser must reject an edited line and a missing line
#   G2  planted defects (one line of the .cu each, built in a throwaway worktree), each must fail G1's B2 check on prose:
#       the INT8 forward skips each expert's last partial 64-route tile; the tiled weight gradients drop negative terms;
#       the split commit quantizes only rows the update left untouched
#   C1  20 fresh e8v10 smokes on main and 20 on B2: every B2 step-20 val NLL within max(main's 20-run spread, 0.002) of
#       main's 20-run mean; how many B2 exports are byte-identical to main's first is reported
#   N1  2,000 steps of arm P's prose run (PR 25) on main and on B2: B2 val NLL at step 2000 <= main's + 0.005; no NaN;
#       parity; B2 tok/s >= 1.5x main's (B1); tok/s for both; whether the step-2000 weights are byte-identical is reported
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data
G=$1; W=$R/b2; WM=$R/b2-main; WL=$W/experiments/wick-logs; GATE_DIR=$R/b2-runs/gates-$G; mkdir -p "$GATE_DIR"; GATE_LOG=$GATE_DIR/b2.log
. "$WL/gates/lib.sh"
GATE_W=$W; GATE_TOKENIZER=$D/tokenizer.json; GATE_CR=$WL/contract/contract-ref/target/release/contract-ref
T=$W/uor-r4-native/target/release/uor-r4-cuda-train; TM=$WM/uor-r4-native/target/release/uor-r4-cuda-train; O=$GATE_DIR
CK=$R/memmode-runs/e-f10k.stamped.uor-lut; WANT=0xbee16f5a6dd04a4d; RI=$D/recall-interleaved-16-512; CD=$D/clean_direct
V0="--lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --mem-mode v11f"
V="--tokenizer $D/tokenizer.json $V0"; SH6="--batch 6 --seq-len 2048 --eval-every 250"
B="--gate1 --tier 6m $V $SH6"
SM="--gate1 --smoke-test $V"
planes() { grep "^\[V10-PLANES\] $2 " "$1" | tail -1 | grep -oE "[0-9]+ equal Q\(shadow\), [0-9]+ keep the resumed file's planes, [0-9]+ stray.*"; }
gc_check() { # LOG NBLOCKS -> B1's G1 check (unchanged from b1gates.sh)
  awk -v want=$2 '/^\[GRAD-COMPARE\]/ { n++; nr = 0; nc = 0; nm = 0
      for (i = 1; i <= NF; i++) {
        if ($i ~ /^rel_l2=/) { nr++; s = substr($i, 8); if (s !~ /^[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?$/) badv++; v = s + 0; if (v > rel) rel = v }
        if ($i ~ /^cos=/) { nc++; s = substr($i, 5); if (s !~ /^[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?$/) badv++; c = s + 0; if (!seen) { minc = c; seen = 1 } if (c < minc) minc = c }
        if ($i ~ /^mismatches=/) { nm++; s = substr($i, 12); if (s !~ /^[0-9]+\/[0-9]+$/) badv++; split(s, a, "/"); mm += a[1] } }
      if (nr != 2 || nc != 2 || nm != 2) badf++ }
    END { printf "%d blocks, worst rel_l2 %.3e, lowest cosine %.9f, d_carrier + d_gate_diff bit mismatches %d, malformed lines %d, non-finite values %d", n, rel, minc, mm, badf, badv
          exit !(n == want && seen && rel <= 1e-5 && minc >= 0.999999 && mm == 0 && badf == 0 && badv == 0) }' "$1"; }
b2_check() { # LOG NBLOCKS -> fails unless the log has exactly 3 + 20 * NBLOCKS B2 compare lines over 23 named outputs, each
  # with exactly one bit_mismatches=0/N field (N a positive integer)
  awk -v want=$((3 + 20 * $2)) '/^\[GRAD-COMPARE-B2\] step=1 / { n++; f = 0
      if (!($4 in seen)) { seen[$4] = 1; names++ }
      for (i = 1; i <= NF; i++) if ($i ~ /^bit_mismatches=/) { f++; s = substr($i, 16)
        if (s !~ /^[0-9]+\/[1-9][0-9]*$/) bad++; split(s, a, "/"); mm += a[1]; tot += a[2] }
      if (f != 1) bad++ }
    END { printf "%d B2 compare lines over %d named outputs, %.0f values compared, %d differing, malformed %d", n, names, tot, mm, bad
          exit !(n == want && names == 23 && mm == 0 && bad == 0) }' "$1"; }
val_at() { grep -E "^\[VAL +step= *$2/" "$1" | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2; }
val_line() { grep -E "^\[VAL +step= *$2/" "$1" | tail -1; }
commit_of() { grep -q "trainer_commit=$2 " "$1"; }

# ---------- P0
g_say "=== $(date -u +%FT%TZ) B2 gates, head $G"
git -C $W fetch -q origin || g_stop "P0 fetch"
OM=$(git -C $W rev-parse origin/main); HB=$(git -C $W rev-parse HEAD)
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$G" ] && [ "$(git -C $W status --porcelain --untracked-files=no | wc -l)" = 0 ] || g_stop "P0 worktree is not a clean $G"
[ "$(git -C $W merge-base HEAD origin/main)" = "$OM" ] || g_stop "P0 $G is not on top of origin/main"
git -C $WM checkout -q --detach $OM && [ "$(git -C $WM status --porcelain --untracked-files=no | wc -l)" = 0 ] || g_stop "P0 main worktree"
pgrep -x uor-r4-cuda-tra > /dev/null && g_stop "P0 a trainer is running"
(cd $W/uor-r4-native && CARGO_TARGET_DIR=$W/uor-r4-native/target cargo build -q --release -p uor-r4-cuda-train) > $O/build.log 2>&1 || g_stop "P0 build B2"
(cd $WM/uor-r4-native && CARGO_TARGET_DIR=$WM/uor-r4-native/target cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1 || g_stop "P0 build main"
(cd $WL/contract/contract-ref && cargo build -q --release) >> $O/build.log 2>&1 || g_stop "P0 build contract-ref"
bash $WL/gates/selftest.sh $O/selftest > $O/selftest.out 2>&1 && grep -q SELFTEST_PASS $O/selftest.out || g_stop "P0 gate selftest: $(tail -3 $O/selftest.out | tr '\n' ' ')"
g_say "P0 pass: B2 $(g_b16 $T) | main $(git -C $WM rev-parse --short=7 HEAD) $(g_b16 $TM) | selftest $(grep -c '^ok' $O/selftest.out) cases ok, $(grep -c '^BAD' $O/selftest.out) bad"

# ---------- S1
g_legacy_smokes $T $O $R/rotor-runs/g0ref || g_stop "S1 legacy smokes"
g_say "S1 pass: 13 legacy smokes keep main's reference files"

# ---------- S2 + X1
for n in s2:$T x1:$TM; do k=${n%%:*}; t=${n#*:}
  (cd $O && $t $SM --v10-run $k --v10-data smoke --out $O/$k.uor-lut > $O/$k.log 2>&1) || g_stop "S2/X1 $k smoke exit $?"
done
p=$(g_parity $O/s2.log) || g_stop "S2 parity"; pl=$(planes $O/s2.log $O/s2.uor-lut)
grep -qE " 0 keep the resumed file's planes, 0 stray, overflow_groups=0$" <<< "$pl" || g_stop "S2 planes [$pl]"
g_say "S2 pass: fresh e8v10 smoke parity $p | $pl"
commit_of $O/s2.log $HB && commit_of $O/x1.log $OM || g_stop "X1 the smoke exports were not written by trainers built from HEAD and origin/main"
[ "$(g_parity $O/x1.log)" = "$p" ] || g_stop "X1 main parity $(g_parity $O/x1.log), B2 $p"
[ -n "$(val_line $O/s2.log 20)" ] && [ "$(val_line $O/x1.log 20)" = "$(val_line $O/s2.log 20)" ] || g_stop "X1 step-20 VAL lines differ: main [$(val_line $O/x1.log 20)] B2 [$(val_line $O/s2.log 20)]"
g_v10_weights_equal $O/x1.uor-lut $O/s2.uor-lut || g_stop "X1 main's and B2's smoke exports differ outside the manifest"
g_say "X1 pass: main's smoke gives the same parity and step-20 VAL line, and byte-identical weights"

# ---------- R1
r1() { # NAME TRAINER STEPS FILE DATA-DIR DATA-NAME [extra] -> a run resumed from FILE
  (cd $O && $2 $B --steps $3 --resume $4 --tokens-path $5/train.tokens.u16 --mask-path $5/train.mask.u8 --v10-run $1 \
     --v10-data $6 ${7:-} --out $O/$1.uor-lut > $O/$1.log 2>&1); }
r1 r1-zero $T 0 $CK $RI recall-interleaved-16-512 || g_stop "R1 exit $?"
p=$(g_parity $O/r1-zero.log) || g_stop "R1 parity"; [ "$p" = "$WANT" ] || g_stop "R1 parity $p, want $WANT"
grep -qE "^\[VAL step= +0\] NLL=2\.3175 " $O/r1-zero.log || g_stop "R1 step-0 val NLL $(grep -m1 -oE '^\[VAL step= +0\] NLL=[0-9.]+' $O/r1-zero.log)"
commit_of $O/r1-zero.log $HB || g_stop "R1 the export was not written by a trainer built from HEAD"
g_v10_weights_equal $CK $O/r1-zero.uor-lut || g_stop "R1 bytes outside the manifest differ from V11-F"
r1 r1-zero-main $TM 0 $CK $RI recall-interleaved-16-512 || g_stop "R1 main exit $?"
commit_of $O/r1-zero-main.log $OM || g_stop "R1 main's export was not written by a trainer built from origin/main"
[ "$(g_parity $O/r1-zero-main.log)" = "$p" ] || g_stop "R1 main parity $(g_parity $O/r1-zero-main.log), B2 $p"
[ "$(grep -m1 -E '^\[VAL step= +0\]' $O/r1-zero-main.log)" = "$(grep -m1 -E '^\[VAL step= +0\]' $O/r1-zero.log)" ] || g_stop "R1 main and B2 step-0 VAL lines differ"
g_v10_weights_equal $O/r1-zero-main.uor-lut $O/r1-zero.uor-lut || g_stop "R1 main's and B2's 0-step exports differ outside the manifest"
g_contract_ref r1 $O/r1-zero.uor-lut $O/selftest/fx/tail.tokens.u16 $O/selftest/fx/tail.mask.u8 || g_stop "R1 contract-ref"
g_contract r1 $O/r1-zero.uor-lut $O/cref-r1/greedy_log.json || g_stop "R1 contract"
g_say "R1 pass: parity $p, val NLL 2.3175, weights equal V11-F, WO-04 passes; main's trainer gives the same parity, step-0 VAL line and weights"

# ---------- X2
x2_check() { # LOG STEPS -> every step 1..STEPS has exactly 243 B2 lines, all with bit_mismatches=0/N
  awk -v want=$2 '/^\[GRAD-COMPARE-B2\] step=[0-9]+ / { split($2, a, "="); c[a[2]]++; n++; f = 0
      for (i = 1; i <= NF; i++) if ($i ~ /^bit_mismatches=/) { f++; s = substr($i, 16)
        if (s !~ /^[0-9]+\/[1-9][0-9]*$/) bad++; split(s, b, "/"); mm += b[1]; tot += b[2] }
      if (f != 1) bad++ }
    END { ok = 1; for (t = 1; t <= want; t++) if (c[t] != 243) ok = 0
          printf "%d B2 compare lines over %d steps, %.0f values compared, %d differing, malformed %d", n, want, tot, mm, bad
          exit !(ok && n == 243 * want && mm == 0 && bad == 0) }' "$1"; }
for ds in clean_direct:$CD recall-interleaved-16-512:$RI; do dn=${ds%%:*}; dd=${ds#*:}
  r1 x2c-$dn $T 20 $CK $dd $dn "--eval-every 10 --grad-compare-steps 20" || g_stop "X2 compare run $dn exit $?"
  s=$(x2_check $O/x2c-$dn.log 20) || g_stop "X2 $dn per-step compare: $s"
  for k in m1:$TM:$OM m2:$TM:$OM b2:$T:$HB; do n=${k%%:*}; t=${k#*:}; c=${t#*:}; t=${t%%:*}
    r1 x2-$n-$dn $t 10 $CK $dd $dn "--eval-every 10" || g_stop "X2 $n $dn exit $?"
    commit_of $O/x2-$n-$dn.log $c || g_stop "X2 $n $dn was not exported by a trainer built from $c"
  done
  g_v10_weights_equal $O/x2-m1-$dn.uor-lut $O/x2-m2-$dn.uor-lut || g_stop "X2 $dn INSTRUMENT: main's own two 10-step runs differ, so no B2 comparison is possible"
  [ -n "$(val_line $O/x2-b2-$dn.log 10)" ] && [ "$(val_line $O/x2-b2-$dn.log 10)" = "$(val_line $O/x2-m1-$dn.log 10)" ] || g_stop "X2 $dn step-10 VAL lines differ: main [$(val_line $O/x2-m1-$dn.log 10)] B2 [$(val_line $O/x2-b2-$dn.log 10)]"
  px=$(g_parity $O/x2-b2-$dn.log) || g_stop "X2 $dn B2 parity"
  [ "$px" = "$(g_parity $O/x2-m1-$dn.log)" ] || g_stop "X2 $dn parity differs"
  g_v10_weights_equal $O/x2-m1-$dn.uor-lut $O/x2-b2-$dn.uor-lut || g_stop "X2 $dn: after 10 steps main's and B2's exports differ outside the manifest"
  g_say "X2 pass ($dn): $s | 10 steps: main twice and B2 byte-identical, parity $px, step-10 val $(val_at $O/x2-b2-$dn.log 10)"
done

# ---------- G1
gc() { # NAME TRAINER DATA -> one step of --grad-compare on V11-F
  (cd $O && $2 $B --steps 1 --grad-compare --resume $CK --tokens-path $D/$3/train.tokens.u16 --mask-path $D/$3/train.mask.u8 \
     --v10-run $1 --v10-data $3 --out $O/$1.uor-lut > $O/$1.log 2>&1); }
for ds in clean_direct recall-interleaved-16-512; do
  gc g1-$ds $T $ds || g_stop "G1 $ds exit $?"
  s=$(gc_check $O/g1-$ds.log 12) || g_stop "G1 $ds B1 lines: $s"
  s2=$(b2_check $O/g1-$ds.log 12) || g_stop "G1 $ds: $s2"
  g_say "G1 pass ($ds, V11-F): $s2 | B1: $s"
done
(cd $O && $T $SM --steps 1 --grad-compare --v10-run g1-smoke --v10-data smoke --out $O/g1-smoke.uor-lut > $O/g1-smoke.log 2>&1) || g_stop "G1 smoke exit $?"
s=$(gc_check $O/g1-smoke.log 6) || g_stop "G1 smoke B1 lines: $s"
s2=$(b2_check $O/g1-smoke.log 6) || g_stop "G1 smoke shape: $s2"
g_say "G1 pass (fresh smoke shape d=256 inter=64): $s2 | B1: $s"
L=$O/g1-clean_direct.log
for bad in 's/bit_mismatches=0\//bit_mismatches=1\//' 's/bit_mismatches=0\/[0-9]*/bit_mismatches=0\/0/' 's/ bit_mismatches=[^ ]*//' 'd'; do
  sed "0,/^\[GRAD-COMPARE-B2\] step=1 /{/^\[GRAD-COMPARE-B2\] step=1 /$bad;}" $L > $O/gc-bad.log
  [ "$(cmp -s $L $O/gc-bad.log; echo $?)" = 1 ] || g_stop "G1 parser check: the edit [$bad] changed nothing"
  ! b2_check $O/gc-bad.log 12 > /dev/null || g_stop "G1 parser accepted a log edited with [$bad]"
done
g_say "G1 parser check: a 1-bit mismatch, an empty count, a missing field and a missing line are each rejected"

# ---------- G2
plant() { # NAME PERL-EDIT -> builds a planted B2 in a throwaway worktree; G1's prose check on it must fail
  local pw=$R/b2-plant-$1 cu=uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu e s n
  git -C $W worktree remove --force $pw 2>/dev/null; git -C $W worktree add -q --detach $pw HEAD || g_stop "G2 plant $1 worktree"
  perl -0pi -e "$2" $pw/$cu
  [ "$(git -C $pw diff --stat | tail -1 | grep -oE '[0-9]+ (file|insertion|deletion)' | tr '\n' ' ')" = "1 file 1 insertion 1 deletion " ] || g_stop "G2 plant $1 did not change exactly one line"
  (cd $pw/uor-r4-native && CARGO_TARGET_DIR=$R/b2-plant-target cargo build -q --release -p uor-r4-cuda-train) > $O/plant-$1.build.log 2>&1 || g_stop "G2 plant $1 build"
  gc g2-$1 $R/b2-plant-target/release/uor-r4-cuda-train clean_direct; e=$?
  git -C $W worktree remove --force $pw
  n=$(grep -c '^\[GRAD-COMPARE-B2\] step=1 ' $O/g2-$1.log); s=$(b2_check $O/g2-$1.log 12)
  [ $e = 0 ] && [ "$n" = 243 ] && ! b2_check $O/g2-$1.log 12 > /dev/null || g_stop "G2 plant $1 was not caught: exit $e, $s"
  g_say "G2 plant $1 caught: $s | first: $(grep '^\[GRAD-COMPARE-B2\] step=1 ' $O/g2-$1.log | grep -v 'bit_mismatches=0/' | head -1 | cut -c1-110)"; }
plant fwdtile 's/(for \(int mt = s0; )mt < s1(; mt \+= 64\) \{\n        int64_t tot\[32\];)/${1}mt + 64 <= s1$2/'
plant redsign 's/if \(ar\[a\] != 0\.0f\) acc\[a\]\[b\] \+= ar\[a\] \* br\[b\];/if (ar[a] > 0.0f) acc[a][b] += ar[a] * br[b];/'
plant commitrows 's/if \(row_touched != nullptr && row_touched\[r\] == 0\) return;/if (row_touched != nullptr \&\& row_touched[r] == 1) return;/'
rm -rf $R/b2-plant-target

# ---------- C1
rm -f $O/c1-main.vals $O/c1-b2.vals $O/c1-main.train $O/c1-b2.train
for b in main:$TM:$OM b2:$T:$HB; do n=${b%%:*}; t=${b#*:}; c=${t#*:}; t=${t%%:*}
  for i in $(seq -w 1 20); do
    (cd $O && $t $SM --v10-run c1-$n-$i --v10-data smoke --out $O/c1-$n-$i.uor-lut > $O/c1-$n-$i.log 2>&1) || g_stop "C1 $n smoke $i exit $?"
    g_parity $O/c1-$n-$i.log > /dev/null || g_stop "C1 $n smoke $i parity"
    commit_of $O/c1-$n-$i.log $c || g_stop "C1 $n smoke $i was not exported by a trainer built from $c"
    val_at $O/c1-$n-$i.log 20 >> $O/c1-$n.vals
    grep -E "^\[TRAIN +step= *20/20\]" $O/c1-$n-$i.log | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2 >> $O/c1-$n.train
  done
  [ "$(wc -l < $O/c1-$n.vals)" = 20 ] && [ "$(wc -l < $O/c1-$n.train)" = 20 ] || g_stop "C1 $n: $(wc -l < $O/c1-$n.vals) val and $(wc -l < $O/c1-$n.train) train step-20 NLLs, want 20 each"
done
for n in main b2; do g_say "C1 $n step-20 train NLL (reported, no bar): $(awk '{s += $1; if (NR == 1 || $1 < lo) lo = $1; if (NR == 1 || $1 > hi) hi = $1} END {printf "mean %.5f range %.4f-%.4f spread %.4f", s / NR, lo, hi, hi - lo}' $O/c1-$n.train)"; done
s=$(awk 'NR == FNR { m += $1; if (NR == 1 || $1 < lo) lo = $1; if (NR == 1 || $1 > hi) hi = $1; nm++; next }
  { b[++nb] = $1; mb += $1 }
  END { mean = m / nm; tol = (hi - lo > 0.002) ? hi - lo : 0.002; bad = 0
        for (i = 1; i <= nb; i++) { d = b[i] - mean; if (d < 0) d = -d; if (d > tol) bad++ }
        printf "main mean %.5f spread %.4f (range %.4f-%.4f) tolerance %.4f | B2 mean %.5f, %d of %d B2 runs outside", mean, hi - lo, lo, hi, tol, mb / nb, bad, nb
        exit bad != 0 }' $O/c1-main.vals $O/c1-b2.vals) || g_stop "C1 smoke losses: $s"
eq=0; for i in $(seq -w 1 20); do g_v10_weights_equal $O/c1-main-01.uor-lut $O/c1-b2-$i.uor-lut && eq=$((eq + 1)); done
g_say "C1 pass (step-20 val NLL, 20 smokes each): $s | $eq of 20 B2 exports byte-identical to main's first (outside the manifest)"

# ---------- N1
n1() { # NAME TRAINER COMMIT
  G_WATCH_SECS=30 g_train n1-$1 $O/n1-$1.log -- bash -c "cd $O && exec $2 --gate1 --tier 6m $V --steps 20000 --batch 6 --seq-len 2048 \
    --w-sh-out-init-q10 2048 --tokens-path $CD/train.tokens.u16 --mask-path $CD/train.mask.u8 --stop-at-step 2000 --eval-every 250 \
    --v10-run n1-$1 --v10-data clean_direct --out $O/n1-$1.uor-lut" || g_stop "N1 $1 run"
  grep -qE "^\[DONE TRAIN\] 2000 steps " $O/n1-$1.log || g_stop "N1 $1 DONE TRAIN: $(grep 'DONE TRAIN' $O/n1-$1.log | cut -c1-120)"
  g_parity $O/n1-$1.log > /dev/null || g_stop "N1 $1 parity"
  commit_of $O/n1-$1.log $3 || g_stop "N1 $1 was not exported by a trainer built from $3"; }
n1 main $TM $OM; n1 b2 $T $HB
vm=$(val_at $O/n1-main.log 2000); vb=$(val_at $O/n1-b2.log 2000)
[ -n "$vm" ] && [ -n "$vb" ] || g_stop "N1 step-2000 val NLL missing (main [$vm], B2 [$vb])"
awk -v m=$vm -v b=$vb 'BEGIN { exit !(b <= m + 0.005) }' || g_stop "N1 B2 val NLL $vb > main $vm + 0.005"
tm=$(grep 'DONE TRAIN' $O/n1-main.log | grep -oE '[0-9]+ train tok/s'); tb=$(grep 'DONE TRAIN' $O/n1-b2.log | grep -oE '[0-9]+ train tok/s')
[ -n "$tm" ] && [ -n "$tb" ] || g_stop "N1 tok/s missing (main [$tm], B2 [$tb])"
sp=$(awk -v m="${tm%% *}" -v b="${tb%% *}" 'BEGIN { printf "%.2f", b / m; exit !(b >= 1.5 * m) }') || g_stop "N1 speed: B2 $tb is $sp x main's $tm, bar 1.5x"
if g_v10_weights_equal $O/n1-main.uor-lut $O/n1-b2.uor-lut; then we="byte-identical"; else we="NOT byte-identical"; fi
g_say "N1 pass: step-2000 val NLL B2 $vb vs main $vm (bar $(awk -v m=$vm 'BEGIN{printf "%.4f", m + 0.005}')) | main $tm, B2 $tb (${sp}x, bar 1.5x) | step-2000 weights $we | dhmem main $(g_fuse $O/n1-main.log dhmem) B2 $(g_fuse $O/n1-b2.log dhmem)"
for s in 250 500 1000 1500 2000; do g_say "N1 val step $s: main $(val_at $O/n1-main.log $s) | B2 $(val_at $O/n1-b2.log $s)"; done
g_say "B2_GATES_PASS $(date -u +%FT%TZ) trainer $(g_b16 $T)"
