#!/usr/bin/env bash
# B3 gates: bit-exact coalesced mode-10 memory scan kernels + dual-stream weight-gradient overlap.
# Usage: b3gates.sh HEAD (short, 7 characters). Stops at the first failure.
#   P0  clean worktree at HEAD on top of origin/main; builds B3, main, contract-ref; gates/selftest.sh passes
#   S1  13 legacy mode smokes keep main's reference files
#   S2  fresh e8v10 smoke on B3: 0 stray, overflow_groups=0, GPU == CPU == disk
#   R1  0-step resume of V11-F: parity 0xbee16f5a6dd04a4d, val NLL 2.3175, weights = file, WO-04 12/12
#   G1  --grad-compare at step 1 on V11-F prose, V11-F recall, and fresh smoke:
#       - B3: 132 lines (6m) / 66 lines (smoke); 0 bit mismatches on fwd_* & non-atomic bwd_*;
#         atomic trunk grads (bwd_grad_w_*) rel_l2 <= 1e-6, cos >= 0.9999999
#       - B2: 243 lines (6m) / 123 lines (smoke), 0 bit mismatches
#       - B1: 12 lines (6m) / 6 lines (smoke), rel_l2 <= 1e-5, cos >= 0.999999, 0 mismatches
#       - Parser rejects mutated/missing lines
#   G2  two planted defects (throwaway worktrees), each must fail G1 on prose
#   X2  --grad-compare-steps 10 on V11-F prose and recall: every step 1..10 exact
#   N1  2,000-step prose run (6 x 2048, mode 10, e8v10) on main (B2) and B3:
#       val NLL(B3) <= val NLL(main) + 0.005, >= 1.35x B2 tok/s, WO-04 12/12 on B3 export
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data
G=$1; W=$R/b3; WM=$R/b3-main; WL=$W/experiments/wick-logs; GATE_DIR=$R/b3-runs/gates-$G; mkdir -p "$GATE_DIR"; GATE_LOG=$GATE_DIR/b3.log
. "$WL/gates/lib.sh"
GATE_W=$W; GATE_TOKENIZER=$D/tokenizer.json; GATE_CR=$WL/contract/contract-ref/target/release/contract-ref
T=$W/uor-r4-native/target/release/uor-r4-cuda-train; TM=$WM/uor-r4-native/target/release/uor-r4-cuda-train; O=$GATE_DIR
CK=$R/memmode-runs/e-f10k.stamped.uor-lut; WANT=0xbee16f5a6dd04a4d; RI=$D/recall-interleaved-16-512; CD=$D/clean_direct
V0="--lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --mem-mode v11f"
V="--tokenizer $D/tokenizer.json $V0"; SH6="--batch 6 --seq-len 2048 --eval-every 250"
B="--gate1 --tier 6m $V $SH6"
SM="--gate1 --smoke-test $V"

gc_check() { # LOG NBLOCKS -> B1 check
  awk -v want=$2 '/^\[GRAD-COMPARE\]/ { n++; nr = 0; nc = 0; nm = 0
      for (i = 1; i <= NF; i++) {
        if ($i ~ /^rel_l2=/) { nr++; s = substr($i, 8); if (s !~ /^[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?$/) badv++; v = s + 0; if (v > rel) rel = v }
        if ($i ~ /^cos=/) { nc++; s = substr($i, 5); if (s !~ /^[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?$/) badv++; c = s + 0; if (!seen) { minc = c; seen = 1 } if (c < minc) minc = c }
        if ($i ~ /^mismatches=/) { nm++; s = substr($i, 12); if (s !~ /^[0-9]+\/[0-9]+$/) badv++; split(s, a, "/"); mm += a[1] } }
      if (nr != 2 || nc != 2 || nm != 2) badf++ }
    END { printf "%d B1 blocks, worst rel_l2 %.3e, lowest cos %.9f, mm %d, malformed %d, nonfin %d", n, rel, minc, mm, badf, badv
          exit !(n == want && seen && rel <= 1e-5 && minc >= 0.999999 && mm == 0 && badf == 0 && badv == 0) }' "$1"; }

b2_check() { # LOG NBLOCKS [STEPS] -> B2 check across STEPS (default 1)
  local steps=${3:-1}
  awk -v want=$(( (3 + 20 * $2) * steps )) -v steps=$steps '/^\[GRAD-COMPARE-B2\] step=[0-9]+ / {
      split($2, st, "="); cs[st[2]]++; n++; f = 0
      for (i = 1; i <= NF; i++) if ($i ~ /^bit_mismatches=/) { f++; s = substr($i, 16)
        if (s !~ /^[0-9]+\/[1-9][0-9]*$/) bad++; split(s, a, "/"); mm += a[1]; tot += a[2] }
      if (f != 1) bad++ }
    END { ok = 1; for (t = 1; t <= steps; t++) if (cs[t] != want / steps) ok = 0
          printf "%d B2 lines (%d steps), %.0f values, %d differing, malformed %d", n, steps, tot, mm, bad
          exit !(ok && n == want && mm == 0 && bad == 0) }' "$1"; }

b3_check() { # LOG NBLOCKS [STEPS] -> B3 check across STEPS (default 1)
  local steps=${3:-1}
  awk -v want=$(( 11 * $2 * steps )) -v per_step=$(( 11 * $2 )) -v steps=$steps '/^\[GRAD-COMPARE-B3\] step=[0-9]+ / {
      split($2, st, "="); cs[st[2]]++; n++; f = 0; relf = 0; cosf = 0; is_atm = ($4 ~ /^bwd_grad_w_/)
      for (i = 1; i <= NF; i++) {
        if ($i ~ /^bit_mismatches=/) { f++; s = substr($i, 16)
          if (s !~ /^[0-9]+\/[1-9][0-9]*$/) bad++; split(s, a, "/")
          if (!is_atm) mm += a[1]
          tot += a[2]
        }
        if ($i ~ /^rel_l2=/) { relf++; s = substr($i, 8); if (s !~ /^[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?$/) bad++; v = s + 0; if (is_atm && v > atm_rel) atm_rel = v }
        if ($i ~ /^cos=/) { cosf++; s = substr($i, 5); if (s !~ /^[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?$/) bad++; c = s + 0; if (is_atm) { if (!seen_c) { min_c = c; seen_c = 1 } if (c < min_c) min_c = c } }
      }
      if (f != 1) bad++
      if (is_atm && (relf != 1 || cosf != 1)) bad++
    }
    END { ok = 1; for (t = 1; t <= steps; t++) if (cs[t] != per_step) ok = 0
          printf "%d B3 lines (%d steps), %.0f exact vals, %d exact mismatches, worst atomic rel_l2 %.3e cos %.9f, malformed %d",
            n, steps, tot, mm, atm_rel, (seen_c ? min_c : 0), bad
          exit !(ok && n == want && mm == 0 && seen_c && atm_rel <= 1e-6 && min_c >= 0.9999999 && bad == 0) }' "$1"; }

val_at() { grep -E "^\[VAL +step= *$2/" "$1" | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2; }
commit_of() { grep -q "trainer_commit=$2 " "$1"; }
planes() { grep "^\[V10-PLANES\] $2 " "$1" | tail -1 | grep -oE "[0-9]+ equal Q\(shadow\), [0-9]+ keep the resumed file's planes, [0-9]+ stray.*"; }

# ---------- P0
g_say "=== $(date -u +%FT%TZ) B3 gates, head $G"
git -C $W fetch -q origin || g_stop "P0 fetch"
OM=$(git -C $W rev-parse origin/main); HB=$(git -C $W rev-parse HEAD)
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$G" ] && [ "$(git -C $W status --porcelain --untracked-files=no | wc -l)" = 0 ] || g_stop "P0 worktree is not a clean $G"
[ "$(git -C $W merge-base HEAD origin/main)" = "$OM" ] || g_stop "P0 $G is not on top of origin/main"
git -C $W worktree remove --force $WM 2>/dev/null || true
git -C $W worktree add -q --detach $WM $OM || g_stop "P0 main worktree"
pgrep -x uor-r4-cuda-tra > /dev/null && g_stop "P0 a trainer is running"
(cd $W/uor-r4-native && CARGO_TARGET_DIR=$W/uor-r4-native/target cargo build -q --release -p uor-r4-cuda-train) > $O/build.log 2>&1 || g_stop "P0 build B3"
(cd $WM/uor-r4-native && CARGO_TARGET_DIR=$WM/uor-r4-native/target cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1 || g_stop "P0 build main"
(cd $WL/contract/contract-ref && cargo build -q --release) >> $O/build.log 2>&1 || g_stop "P0 build contract-ref"
bash $WL/gates/selftest.sh $O/selftest > $O/selftest.out 2>&1 && grep -q SELFTEST_PASS $O/selftest.out || g_stop "P0 selftest"
g_say "P0 pass: B3 $(g_b16 $T) | main $(git -C $WM rev-parse --short=7 HEAD) $(g_b16 $TM) | selftest pass"

# ---------- S1
g_legacy_smokes $T $O $R/rotor-runs/g0ref || g_stop "S1 legacy smokes"
g_say "S1 pass: 13 legacy smokes keep main's reference files"

# ---------- S2
(cd $O && $T $SM --v10-run s2 --v10-data smoke --out $O/s2.uor-lut > $O/s2.log 2>&1) || g_stop "S2 smoke exit $?"
p=$(g_parity $O/s2.log) || g_stop "S2 parity"; pl=$(planes $O/s2.log $O/s2.uor-lut)
grep -qE " 0 keep the resumed file's planes, 0 stray, overflow_groups=0$" <<< "$pl" || g_stop "S2 planes [$pl]"
commit_of $O/s2.log $HB || g_stop "S2 commit check"
(cd $O && $TM $SM --v10-run x1 --v10-data smoke --out $O/x1.uor-lut > $O/x1.log 2>&1) || g_stop "X1 main smoke exit $?"
vs2=$(val_at $O/s2.log 20); vx1=$(val_at $O/x1.log 20)
awk -v a=$vs2 -v b=$vx1 'BEGIN { d = a - b; if (d < 0) d = -d; exit !(d <= 0.002) }' || g_stop "X1 smoke val20 B3=$vs2 vs main=$vx1 (> 0.002)"
g_say "S2/X1 pass: fresh e8v10 smoke parity $p | val20 B3=$vs2 main=$vx1 | $pl"

# ---------- R1
r1() {
  (cd $O && $2 $B --steps $3 --resume $4 --tokens-path $5/train.tokens.u16 --mask-path $5/train.mask.u8 --v10-run $1 \
     --v10-data $6 ${7:-} --out $O/$1.uor-lut > $O/$1.log 2>&1); }
r1 r1-zero $T 0 $CK $RI recall-interleaved-16-512 || g_stop "R1 exit $?"
p=$(g_parity $O/r1-zero.log) || g_stop "R1 parity"; [ "$p" = "$WANT" ] || g_stop "R1 parity $p, want $WANT"
grep -qE "^\[VAL step= +0\] NLL=2\.3175 " $O/r1-zero.log || g_stop "R1 step-0 val NLL"
commit_of $O/r1-zero.log $HB || g_stop "R1 commit"
g_v10_weights_equal $CK $O/r1-zero.uor-lut || g_stop "R1 bytes differ from V11-F"
g_contract_ref r1 $O/r1-zero.uor-lut $O/selftest/fx/tail.tokens.u16 $O/selftest/fx/tail.mask.u8 || g_stop "R1 contract-ref"
g_contract r1 $O/r1-zero.uor-lut $O/cref-r1/greedy_log.json || g_stop "R1 contract"
g_say "R1 pass: parity $p, val NLL 2.3175, weights equal V11-F, WO-04 12/12"

# ---------- G1
gc() {
  (cd $O && $2 $B --steps 1 --grad-compare --resume $CK --tokens-path $D/$3/train.tokens.u16 --mask-path $D/$3/train.mask.u8 \
     --v10-run $1 --v10-data $3 --out $O/$1.uor-lut > $O/$1.log 2>&1); }
for ds in clean_direct recall-interleaved-16-512; do
  gc g1-$ds $T $ds || g_stop "G1 $ds exit $?"
  s1=$(gc_check $O/g1-$ds.log 12) || g_stop "G1 $ds B1: $s1"
  s2=$(b2_check $O/g1-$ds.log 12 1) || g_stop "G1 $ds B2: $s2"
  s3=$(b3_check $O/g1-$ds.log 12 1) || g_stop "G1 $ds B3: $s3"
  g_say "G1 pass ($ds, V11-F): $s3 | $s2 | $s1"
done
(cd $O && $T $SM --steps 1 --grad-compare --v10-run g1-smoke --v10-data smoke --out $O/g1-smoke.uor-lut > $O/g1-smoke.log 2>&1) || g_stop "G1 smoke exit $?"
s1=$(gc_check $O/g1-smoke.log 6) || g_stop "G1 smoke B1: $s1"
s2=$(b2_check $O/g1-smoke.log 6 1) || g_stop "G1 smoke B2: $s2"
s3=$(b3_check $O/g1-smoke.log 6 1) || g_stop "G1 smoke B3: $s3"
g_say "G1 pass (smoke d=256): $s3 | $s2 | $s1"

L=$O/g1-clean_direct.log
for bad in 's/bit_mismatches=0\//bit_mismatches=1\//' 's/bit_mismatches=0\/[0-9]*/bit_mismatches=0\/0/' 's/ bit_mismatches=[^ ]*//' 'd'; do
  sed "0,/^\[GRAD-COMPARE-B3\] step=1 /{/^\[GRAD-COMPARE-B3\] step=1 /$bad;}" $L > $O/gc-bad.log
  [ "$(cmp -s $L $O/gc-bad.log; echo $?)" = 1 ] || g_stop "G1 B3 parser edit [$bad] changed nothing"
  ! b3_check $O/gc-bad.log 12 1 > /dev/null || g_stop "G1 B3 parser accepted [$bad]"
done
g_say "G1 parser check: mutated and missing B3 lines rejected"

# ---------- G2
plant() {
  local pw=$R/b3-plant-$1 cu=uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu e s n
  git -C $W worktree remove --force $pw 2>/dev/null || true
  git -C $W worktree add -q --detach $pw HEAD || g_stop "G2 plant $1 worktree"
  perl -0pi -e "$2" $pw/$cu
  [ "$(git -C $pw diff --stat | tail -1 | grep -oE '[0-9]+ (file|insertion|deletion)' | tr '\n' ' ')" = "1 file 1 insertion 1 deletion " ] || g_stop "G2 plant $1 did not change 1 line"
  (cd $pw/uor-r4-native && CARGO_TARGET_DIR=$R/b3-plant-target cargo build -q --release -p uor-r4-cuda-train) > $O/plant-$1.build.log 2>&1 || g_stop "G2 plant $1 build"
  gc g2-$1 $R/b3-plant-target/release/uor-r4-cuda-train clean_direct; e=$?
  git -C $W worktree remove --force $pw
  n=$(grep -c '^\[GRAD-COMPARE-B3\] step=1 ' $O/g2-$1.log); s=$(b3_check $O/g2-$1.log 12 1)
  [ $e = 0 ] && [ "$n" = 132 ] && ! b3_check $O/g2-$1.log 12 1 > /dev/null || g_stop "G2 plant $1 was not caught: exit $e, $s"
  g_say "G2 plant $1 caught: $s | first: $(grep '^\[GRAD-COMPARE-B3\] step=1 ' $O/g2-$1.log | grep -v 'bit_mismatches=0/' | head -1 | cut -c1-110)"; }
plant prevk 's/static_cast<int64_t>\(dm\[m\]\) \+ \(\(beta_err \* static_cast<int64_t>\(prev_k\[m\]\)\) >> 6\),/static_cast<int64_t>(dm[m]) + ((beta_err * static_cast<int64_t>(kcur)) >> 6),/'
plant droppend 's/const float gt_own = __fadd_rn\(pend_own, gq_own\);/const float gt_own = __fadd_rn(0.0f, gq_own);/'
rm -rf $R/b3-plant-target

# ---------- X2
for ds in clean_direct:$CD recall-interleaved-16-512:$RI; do dn=${ds%%:*}; dd=${ds#*:}
  r1 x2c-$dn $T 10 $CK $dd $dn "--eval-every 10 --grad-compare-steps 10" || g_stop "X2 compare $dn exit $?"
  s1=$(gc_check $O/x2c-$dn.log 120) || g_stop "X2 $dn B1: $s1"
  s2=$(b2_check $O/x2c-$dn.log 12 10) || g_stop "X2 $dn B2: $s2"
  s3=$(b3_check $O/x2c-$dn.log 12 10) || g_stop "X2 $dn B3: $s3"
  g_say "X2 pass ($dn, 10 steps): $s3 | $s2 | $s1"
done

# ---------- N1
n1() {
  G_WATCH_SECS=30 g_train n1-$1 $O/n1-$1.log -- bash -c "cd $O && exec $2 --gate1 --tier 6m $V --steps 20000 --batch 6 --seq-len 2048 \
    --w-sh-out-init-q10 2048 --tokens-path $CD/train.tokens.u16 --mask-path $CD/train.mask.u8 --stop-at-step 2000 --eval-every 250 \
    --v10-run n1-$1 --v10-data clean_direct --out $O/n1-$1.uor-lut" || g_stop "N1 $1 run"
  grep -qE "^\[DONE TRAIN\] 2000 steps " $O/n1-$1.log || g_stop "N1 $1 DONE TRAIN"
  g_parity $O/n1-$1.log > /dev/null || g_stop "N1 $1 parity"
  commit_of $O/n1-$1.log $3 || g_stop "N1 $1 commit"; }
n1 main $TM $OM; n1 b3 $T $HB
vm=$(val_at $O/n1-main.log 2000); vb=$(val_at $O/n1-b3.log 2000)
[ -n "$vm" ] && [ -n "$vb" ] || g_stop "N1 step-2000 val missing"
awk -v m=$vm -v b=$vb 'BEGIN { exit !(b <= m + 0.005) }' || g_stop "N1 B3 val NLL $vb > main $vm + 0.005"
tm=$(grep 'DONE TRAIN' $O/n1-main.log | grep -oE '[0-9]+ train tok/s'); tb=$(grep 'DONE TRAIN' $O/n1-b3.log | grep -oE '[0-9]+ train tok/s')
sp=$(awk -v m="${tm%% *}" -v b="${tb%% *}" 'BEGIN { printf "%.2f", b / m; exit !(b >= 1.35 * m) }') || g_stop "N1 speed: B3 $tb is $sp x main $tm (< 1.35x)"
g_contract_ref n1-b3 $O/n1-b3.uor-lut $O/selftest/fx/tail.tokens.u16 $O/selftest/fx/tail.mask.u8 || g_stop "N1 contract-ref"
g_contract n1-b3 $O/n1-b3.uor-lut $O/cref-n1-b3/greedy_log.json || g_stop "N1 contract"
g_say "N1 pass: step-2000 val NLL B3 $vb vs main $vm (bar $(awk -v m=$vm 'BEGIN{printf "%.4f", m + 0.005}')) | main $tm, B3 $tb (${sp}x) | WO-04 12/12 | dhmem main $(g_fuse $O/n1-main.log dhmem) B3 $(g_fuse $O/n1-b3.log dhmem)"
for s in 250 500 1000 1500 2000; do g_say "N1 val step $s: main $(val_at $O/n1-main.log $s) | B3 $(val_at $O/n1-b3.log $s)"; done
g_say "B3_GATES_PASS $(date -u +%FT%TZ) trainer $(g_b16 $T)"
