#!/usr/bin/env bash
# Resume after the G4 stop. Studio waived one recorded miss of the paired check (15 Dec): seed 0x11, V11-E cos count 12
# against V11-D 10 + 1. This runs the rest of G4 from v11egates.sh unchanged (planted defect B, restore, clean rebuild,
# smoke), then exec v11erun.sh (G5, Runs 1-3). Usage: v11eresume.sh HEAD TRAINER_SHA16 SMOKE_SHA16
# The clean paired check is not repeated: its log must hold exactly the waived miss and nothing else.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; O=$R/v11-runs; S=$O/gates-e.log; W=$R/v11e; BIN=$2; SMOKE=$3
TB=$W/uor-r4-native/target/release/uor-r4-cuda-train
K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
Q="--carrier-exact-bwd --norm-true-scale"
stop() { echo "STOPPED: $1" >> $S; git -C $W checkout -- $K; echo RESUME_STOPPED >> $S; exit 1; }
bsha() { sha256sum $TB | cut -c1-16; }
build() { (cd $W/uor-r4-native && nice -n 10 cargo build -q --release -p uor-r4-cuda-train) >> $O/build-e.log 2>&1; local e=$?; echo "build-$1 exit=$e binary $(bsha)" >> $S; [ $e = 0 ] || stop "build $1"; }
echo "=== $(date -u +%FT%TZ) resume at planted defect B, head $(git -C $W rev-parse --short HEAD) diff $(git -C $W diff | wc -l) binary $(bsha)" >> $S
[ "$(git -C $W rev-parse --short HEAD)" = "$1" ] && [ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree is not a clean $1"
[ "$(bsha)" = "$BIN" ] || stop "trainer binary is not $BIN"
[ "$(sha256sum $O/smokee-v11e-1.uor-lut | cut -c1-16)" = "$SMOKE" ] || stop "G2 smoke is not $SMOKE"
P=$O/gradcheck-e-paired.log
[ "$(grep -c '^\[PAIRED\]   ' $P)" = 1 ] && grep -qF '[PAIRED]   seed 0x11: V11E cos count 12 (bars: 14, V11D 10 + 1)' $P && grep -qF 'RESULT: FAIL (1 miss(es))' $P || stop "the clean paired log does not hold exactly the waived miss"
echo "WAIVED by Studio: $(grep '^\[PAIRED\]   ' $P)" >> $S
echo "--- G4 planted defect B: mode 9 backward = the V11-D gate derivative 256*32/(64+|z|)^2" >> $S
perl -0pi -e 's/\(384\.0f \* r \* r \* r \/ den\)/(256.0f * 32.0f \/ ((den - 64.0f) * (den - 64.0f)))/' $K
n=$(git -C $W diff | grep -cE '^[-+][^-+]'); echo "planted: $n changed lines" >> $S; git -C $W diff -U0 | grep -E '^[-+][^-+]' >> $S; [ $n = 2 ] || stop "defect not planted"
build defB; [ "$(bsha)" != "$BIN" ] || stop "defect build equals the clean binary"
$TB --grad-check-paired --tier 6m > $O/gradcheck-e-defB.log 2>&1; e=$?; echo "paired-defB exit=$e | $(grep RESULT $O/gradcheck-e-defB.log)" >> $S
[ $e = 0 ] || stop "defect B paired check exit $e"
grep '^\[PAIRED\]   ' $O/gradcheck-e-defB.log >> $S
z=$(grep '^\[PAIRED\]   ' $O/gradcheck-e-defB.log | grep -c "z_in h="); echo "defect B: $z of 18 gated z_in checks fail that pass on clean code (bar 6)" >> $S
[ "$z" -ge 6 ] || stop "G4 defect B was not caught sharply"
git -C $W checkout -- $K; [ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree not clean after G4"
build final; [ "$(bsha)" = "$BIN" ] || stop "final rebuild is not the G2 binary $BIN"
rm -f $O/smokee-v11e-final.uor-lut; (cd $O && $TB --gate1 --smoke-test $Q --mem-mode v11e --out $O/smokee-v11e-final.uor-lut > $O/smokee-v11e-final.log 2>&1); e=$?
f=$(sha256sum $O/smokee-v11e-final.uor-lut | cut -c1-16); echo "smoke-v11e-final exit=$e sha=$f | $(grep -m1 BIT-EXACT $O/smokee-v11e-final.log | grep -oE 'BIT-EXACT|checksum=0x[0-9a-f]*' | tr '\n' ' ')" >> $S
[ $e = 0 ] && grep -q BIT-EXACT $O/smokee-v11e-final.log && [ "$f" = "$SMOKE" ] || stop "final smoke differs from the G2 smoke"
echo "GATES_PASS (one waived miss) $(date -u +%FT%TZ) binary $BIN smoke $f" >> $S
exec bash $O/v11erun.sh $1 $BIN
