#!/usr/bin/env bash
# Part 2 gates (Studio ruling 17 Dec on PR 26): v10 resume for modes 7-10, --save-every/--save-at save points, DONE TRAIN tok/s over
# completed steps, and the shared gate library. Usage: part2gates.sh HEAD (short, 7 characters). Stops at the first failure.
#   P0  clean worktree at HEAD; build the trainer, probes and contract-ref; gates/selftest.sh passes
#   S1  the 13 legacy mode smokes keep main's reference files (G0 rule, gates/lib.sh g_smoke_check)
#   S2  fresh e8v10 smoke: every exported group equals Q(shadow) (0 stray), GPU == CPU == disk
#   R1  0-step resume of V11-F (e-f10k, stamped): parity 0xbee16f5a6dd04a4d, val NLL 2.3175, every byte outside the manifest equal
#       to the file, WO-04 browser contract passes with 0 skipped
#   R2  planted defects, each must fail: --mem-mode v11e on the mode-10 file (refused), another tokenizer (refused), a build that
#       re-initializes the memory rows (to_v11c) on resume (parity differs), a build that re-quantizes the decoded experts at
#       start instead of keeping the file's planes (parity differs)
#   R3  save points on a fresh e8v10 smoke: --save-at 10 of 20 and the final file both pass parity with 0 stray groups; a 0-step
#       resume of the step-10 file reproduces its parity and weights; a save step that is not a multiple of --eval-every is refused
#   R4  250 steps of a real-shape resume (6 x 2048, mode 10, --steps 5000 --stop-at-step 250, 90/10 data, save at 250): no NaN,
#       DONE TRAIN reports 250 steps, the step-250 save equals the final file, 0 stray groups (the file-group count is reported),
#       WO-04 passes on it, and a 0-step resume of it reproduces its parity
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data
G=$1; W=$R/resume; WL=$W/experiments/wick-logs; GATE_DIR=$R/resume-runs/gates-$G; mkdir -p "$GATE_DIR"; GATE_LOG=$GATE_DIR/part2.log
. "$WL/gates/lib.sh"
GATE_W=$W; GATE_TOKENIZER=$D/tokenizer.json; GATE_CR=$WL/contract/contract-ref/target/release/contract-ref
GATE_RP=$WL/recallprobe/target/release/recallprobe; GATE_KQ=$WL/kqprobe/target/release/kqprobe
T=$W/uor-r4-native/target/release/uor-r4-cuda-train; O=$GATE_DIR
CK=$R/memmode-runs/e-f10k.stamped.uor-lut; WANT=0xbee16f5a6dd04a4d; RI=$D/recall-interleaved-16-512; MX=$D/mixcur-90-10
V0="--lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --mem-mode v11f"
V="--tokenizer $D/tokenizer.json $V0"; SH6="--batch 6 --seq-len 2048 --eval-every 250"
B="--gate1 --tier 6m $V $SH6"
SM="--gate1 --smoke-test $V"
planes() { grep "^\[V10-PLANES\] $2 " "$1" | tail -1 | grep -oE "[0-9]+ equal Q\(shadow\), [0-9]+ keep the resumed file's planes, [0-9]+ stray"; }

# ---------- P0
g_say "=== $(date -u +%FT%TZ) Part 2 gates, head $G"
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$G" ] && [ "$(git -C $W status --porcelain --untracked-files=no | wc -l)" = 0 ] || g_stop "P0 worktree is not a clean $G"
pgrep -x uor-r4-cuda-tra > /dev/null && g_stop "P0 a trainer is running"
(cd $W/uor-r4-native && CARGO_TARGET_DIR=$W/uor-r4-native/target cargo build -q --release -p uor-r4-cuda-train) > $O/build.log 2>&1 || g_stop "P0 build trainer"
for p in kqprobe recallprobe contract/contract-ref; do (cd $WL/$p && cargo build -q --release) >> $O/build.log 2>&1 || g_stop "P0 build $p"; done
bash $WL/gates/selftest.sh $O/selftest > $O/selftest.out 2>&1 && grep -q SELFTEST_PASS $O/selftest.out || g_stop "P0 gate selftest: $(tail -3 $O/selftest.out | tr '\n' ' ')"
g_say "P0 pass: trainer $(g_b16 $T) | selftest $(grep -c '^ok' $O/selftest.out) cases ok, $(grep -c '^BAD' $O/selftest.out) bad"

# ---------- S1
g_legacy_smokes $T $O $R/rotor-runs/g0ref || g_stop "S1 legacy smokes"
g_say "S1 pass: 13 legacy smokes keep main's reference files"

# ---------- S2
(cd $O && $T $SM --v10-run s2 --v10-data smoke --out $O/s2.uor-lut > $O/s2.log 2>&1) || g_stop "S2 smoke exit $?"
p=$(g_parity $O/s2.log) || g_stop "S2 parity"; pl=$(planes $O/s2.log $O/s2.uor-lut)
grep -qE " 0 keep the resumed file's planes, 0 stray$" <<< "$pl" || g_stop "S2 planes [$pl]"
g_say "S2 pass: fresh e8v10 smoke parity $p | $pl"

# ---------- R1
r1() { # NAME TRAINER [extra] -> runs a 0-step resume of V11-F on its own data
  (cd $O && $2 $B --steps 0 --resume $CK --tokens-path $RI/train.tokens.u16 --mask-path $RI/train.mask.u8 --v10-run $1 \
     --v10-data recall-interleaved-16-512 ${3:-} --out $O/$1.uor-lut > $O/$1.log 2>&1); }
r1 r1-zero $T || g_stop "R1 exit $?"
p=$(g_parity $O/r1-zero.log) || g_stop "R1 parity"; [ "$p" = "$WANT" ] || g_stop "R1 parity $p, want $WANT"
grep -qE "^\[VAL step= +0\] NLL=2\.3175 " $O/r1-zero.log || g_stop "R1 step-0 val NLL $(grep -m1 -oE '^\[VAL step= +0\] NLL=[0-9.]+' $O/r1-zero.log)"
grep -q "trainer_commit=$(git -C $W rev-parse HEAD) " $O/r1-zero.log || g_stop "R1 the export was not written by a trainer built from HEAD"
g_v10_weights_equal $CK $O/r1-zero.uor-lut || g_stop "R1 bytes outside the manifest differ from V11-F"
g_contract_ref r1 $O/r1-zero.uor-lut $O/selftest/fx/tail.tokens.u16 $O/selftest/fx/tail.mask.u8 || g_stop "R1 contract-ref"
g_contract r1 $O/r1-zero.uor-lut $O/cref-r1/greedy_log.json || g_stop "R1 contract"
g_say "R1 pass: parity $p, val NLL 2.3175, weights equal V11-F | $(planes $O/r1-zero.log $O/r1-zero.uor-lut)"

# ---------- R2
r1 r2-mode $T "--mem-mode v11e"; e=$?
[ $e != 0 ] && grep -q "records mem_mode 10" $O/r2-mode.log || g_stop "R2 --mem-mode v11e on a mode-10 file was not refused (exit $e)"
g_say "R2 refused: $(grep -m1 -oE 'RESUME: .{0,160}' $O/r2-mode.log)"
cp $D/tokenizer.json $O/tok-other.json; echo " " >> $O/tok-other.json
(cd $O && $T --steps 0 --resume $CK --tokens-path $RI/train.tokens.u16 --mask-path $RI/train.mask.u8 --v10-run r2-tok --v10-data x \
   --out $O/r2-tok.uor-lut --gate1 --tier 6m --tokenizer $O/tok-other.json $V0 $SH6 > $O/r2-tok.log 2>&1); e=$?
[ $e != 0 ] && grep -q "was trained with tokenizer sha256" $O/r2-tok.log || g_stop "R2 another tokenizer was not refused (exit $e)"
g_say "R2 refused: another tokenizer ($(grep -m1 -oE 'was trained with tokenizer sha256 [0-9a-f]{12}' $O/r2-tok.log)...)"
plant() { # NAME PERL-EDIT CHECK-STRING -> builds a planted trainer in a throwaway worktree and runs R1 on it
  local pw=$R/resume-plant-$1
  git -C $W worktree remove --force $pw 2>/dev/null; git -C $W worktree add -q --detach $pw HEAD || g_stop "R2 plant $1 worktree"
  perl -0pi -e "$2" $pw/uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs
  [ "$(git -C $pw diff --stat | tail -1 | grep -oE '[0-9]+ (file|insertion|deletion)' | tr '\n' ' ')" = "1 file 1 insertion 1 deletion " ] || g_stop "R2 plant $1 did not change exactly one line"
  (cd $pw/uor-r4-native && CARGO_TARGET_DIR=$R/resume-plant-target cargo build -q --release -p uor-r4-cuda-train) > $O/plant-$1.build.log 2>&1 || g_stop "R2 plant $1 build"
  r1 r2-$1 $R/resume-plant-target/release/uor-r4-cuda-train; local e=$? q
  q=$(g_parity $O/r2-$1.log)
  git -C $W worktree remove --force $pw
  [ $e = 0 ] && [ "$q" != FAIL ] && [ "$q" != "$WANT" ] || g_stop "R2 plant $1 was not caught: exit $e parity $q"
  g_say "R2 plant $1 caught: parity $q != $WANT | step-0 $(grep -m1 -oE '^\[VAL step= +0\] NLL=[0-9.]+' $O/r2-$1.log | sed 's/.*NLL/val NLL/') | $(planes $O/r2-$1.log $O/r2-$1.uor-lut)"; }
plant reinit 's/if gcfg\.mem_mode >= 7 && !v10_resume \{/if gcfg.mem_mode >= 7 {/'
plant requant 's/\} else if gcfg\.weight_code != 0 \{\n        \/\/ Bake-off: quantize/} if gcfg.weight_code != 0 {\n        \/\/ Bake-off: quantize/'
rm -rf $R/resume-plant-target

# ---------- R3
(cd $O && $T $SM --save-at 10 --v10-run r3 --v10-data smoke --out $O/r3.uor-lut > $O/r3.log 2>&1) || g_stop "R3 smoke exit $?"
[ "$(grep -c '^\[V10-EXPORT\]' $O/r3.log)" = 2 ] && [ -s $O/r3.step10.uor-lut ] || g_stop "R3 expected 2 exports"
for f in r3.step10 r3; do pl=$(planes $O/r3.log $O/$f.uor-lut); grep -qE " 0 stray$" <<< "$pl" || g_stop "R3 $f planes [$pl]"; done
p10=$(grep "^\[V10-EXPORT\] $O/r3.step10.uor-lut " $O/r3.log | grep -oE "disk reload parity=0x[0-9a-f]{16}" | grep -oE "0x[0-9a-f]{16}")
grep -q "^\[V10-EXPORT\] $O/r3.step10.uor-lut .*steps=10 " $O/r3.log && g_parity $O/r3.log > /dev/null || g_stop "R3 step-10 export"
(cd $O && $T $SM --steps 0 --resume $O/r3.step10.uor-lut --v10-run r3r --v10-data smoke --out $O/r3r.uor-lut > $O/r3r.log 2>&1) || g_stop "R3 resume of the step-10 file exit $?"
q=$(g_parity $O/r3r.log); [ "$q" = "$p10" ] && g_v10_weights_equal $O/r3.step10.uor-lut $O/r3r.uor-lut || g_stop "R3 resume of the step-10 file: parity $q, saved $p10"
(cd $O && $T $SM --save-at 15 --v10-run r3x --v10-data smoke --out $O/r3x.uor-lut > $O/r3x.log 2>&1); e=$?
[ $e != 0 ] && grep -q "multiples of --eval-every" $O/r3x.log || g_stop "R3 a save step off the eval grid was not refused (exit $e)"
(cd $O && $T $SM --stop-at-step 10 --save-at 20 --v10-run r3y --v10-data smoke --out $O/r3y.uor-lut > $O/r3y.log 2>&1); e=$?
[ $e != 0 ] && grep -q "the last step this run completes" $O/r3y.log || g_stop "R3 a save step past --stop-at-step was not refused (exit $e)"
(cd $O && $T $SM --stop-at-step 10 --save-every 10 --v10-run r3z --v10-data smoke --out $O/r3z.uor-lut > $O/r3z.log 2>&1) || g_stop "R3 --save-every 10 with --stop-at-step 10 exit $?"
[ "$(grep -c '^\[V10-EXPORT\]' $O/r3z.log)" = 2 ] && [ -s $O/r3z.step10.uor-lut ] || g_stop "R3 --save-every 10 with --stop-at-step 10: expected the step-10 save and the final file"
g_say "R3 pass: save at 10 of 20, parity $p10 reproduced by its 0-step resume | final $(planes $O/r3.log $O/r3.uor-lut) | --save-at 15 and --save-at 20 past --stop-at-step 10 refused; --save-every 10 stops at --stop-at-step 10"

# ---------- R4
G_WATCH_SECS=20 g_train r4 $O/r4.log -- bash -c "cd $O && exec $T $B --steps 5000 --stop-at-step 250 --save-at 250 --resume $CK --tokens-path $MX/train.tokens.u16 --mask-path $MX/train.mask.u8 --v10-run r4 --v10-data mixcur-90-10 --out $O/r4.uor-lut" || g_stop "R4 run"
grep -qE "^\[DONE TRAIN\] 250 steps " $O/r4.log || g_stop "R4 DONE TRAIN: $(grep 'DONE TRAIN' $O/r4.log | cut -c1-120)"
p=$(g_parity $O/r4.log) || g_stop "R4 parity"; g_v10_weights_equal $O/r4.step250.uor-lut $O/r4.uor-lut || g_stop "R4 the step-250 save differs from the final file"
pl=$(planes $O/r4.log $O/r4.uor-lut); grep -qE " 0 stray$" <<< "$pl" || g_stop "R4 planes [$pl]"
g_contract_ref r4 $O/r4.uor-lut $O/selftest/fx/tail.tokens.u16 $O/selftest/fx/tail.mask.u8 || g_stop "R4 contract-ref"
g_contract r4 $O/r4.uor-lut $O/cref-r4/greedy_log.json || g_stop "R4 contract"
(cd $O && $T $B --steps 0 --resume $O/r4.uor-lut --tokens-path $MX/train.tokens.u16 --mask-path $MX/train.mask.u8 --v10-run r4r --v10-data mixcur-90-10 --out $O/r4r.uor-lut > $O/r4r.log 2>&1) || g_stop "R4 0-step resume exit $?"
q=$(g_parity $O/r4r.log); [ "$q" = "$p" ] && g_v10_weights_equal $O/r4.uor-lut $O/r4r.uor-lut || g_stop "R4 0-step resume parity $q, want $p"
tps=$(grep 'DONE TRAIN' $O/r4.log | grep -oE '[0-9]+ train tok/s'); vl=$(grep -E '^\[VAL step= +(0|250)\]' $O/r4.log | grep -oE 'NLL=[0-9.]+' | tr '\n' ' ')
g_say "R4 pass: 250 steps, $tps, val $vl | parity $p (0-step resume reproduces it) | $pl | dhmem=$(g_fuse $O/r4.log dhmem) d_qk=$(g_fuse $O/r4.log d_qk)"
g_say "PART2_GATES_PASS $(date -u +%FT%TZ) trainer $(g_b16 $T)"
