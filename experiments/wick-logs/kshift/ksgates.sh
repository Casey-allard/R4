#!/usr/bin/env bash
# S1/S2 gates (Studio 14 Dec): default smokes == main, D1/D2 smokes unchanged, S1/S2 parity, gradcheck, two planted defects.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; O=$R/ks-runs; mkdir -p $O; S=$O/gates.log; W=$R/qk
TB=$W/uor-r4-native/target/release/uor-r4-cuda-train
TM=$R/mainc4a/uor-r4-native/target/release/uor-r4-cuda-train
M=$W/uor-r4-native/crates/uor-r4-core/src/model.rs; K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
build() { (cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1; echo "build-$1 exit=$? binary $(sha256sum $TB | cut -c1-16)" >> $S; }
sm() { # name flags -> sha and parity line
  (cd $O && $1 --gate1 --smoke-test $3 --out $O/smoke-$2.uor-lut > $O/smoke-$2.log 2>&1); local e=$?
  echo "smoke-$2 exit=$e sha=$(sha256sum $O/smoke-$2.uor-lut 2>/dev/null | cut -c1-16) | $(grep -m1 -oE 'BIT-EXACT|FULL-MODEL PARITY FAILURE[^"]*' $O/smoke-$2.log) $(grep -m1 BIT-EXACT $O/smoke-$2.log | grep -o 'checksum=0x[0-9a-f]*')" >> $S; }
echo "=== $(date -u +%FT%TZ) branch $(git -C $W rev-parse --short HEAD) main $(git -C $R/mainc4a rev-parse --short HEAD) diff $(git -C $W diff | wc -l)" >> $S
build start
for a in "plain:" "nts:--norm-true-scale" "exact:--carrier-exact-bwd --norm-true-scale"; do
  n=${a%%:*}; f=${a#*:}; sm $TM $n-main "$f"; sm $TB $n-br "$f"
done
Q="--carrier-exact-bwd --norm-true-scale"
sm $TB d1 "$Q --mem-mode d1"; sm $TB d2 "$Q --mem-mode d2"
echo "(D1/D2 before this branch: 41ef18ef987e16c8 / 4e006dd14270e343)" >> $S
for r in 1 2; do sm $TB s1-$r "$Q --mem-mode d2_kshift"; sm $TB s2-$r "$Q --mem-mode d2_kshift_tied"; done
$TB --grad-check --tier 6m > $O/gradcheck.log 2>&1; echo "gradcheck exit=$? | $(grep RESULT $O/gradcheck.log)" >> $S
grep -A12 'outside tolerance' $O/gradcheck.log >> $S
echo "--- planted defect A (parity): CPU write key = k_hat[t] (lag removed)" >> $S
perl -0pi -e 's/                    k_sh\.copy_from_slice\(prev\);\n//' $M; echo "diff lines $(git -C $W diff | grep -c '^[-+] ')" >> $S
build defA; sm $TB defA-s1 "$Q --mem-mode d2_kshift"; sm $TB defA-s2 "$Q --mem-mode d2_kshift_tied"
git -C $W checkout -- $M; echo "restored A: diff $(git -C $W diff | wc -l)" >> $S
echo "--- planted defect B (gradient): k_hat[t] gets the unshifted write gradient sh_gk instead of sh_pend" >> $S
perl -0pi -e 's/sh_gt\[dim\] = sh_pend\[dim\] \+/sh_gt[dim] = sh_gk[dim] +/' $K; echo "diff lines $(git -C $W diff | grep -c '^[-+] ')" >> $S
build defB; $TB --grad-check --tier 6m > $O/gradcheck-defB.log 2>&1; echo "gradcheck-defB exit=$? | $(grep RESULT $O/gradcheck-defB.log)" >> $S
grep -A20 'outside tolerance' $O/gradcheck-defB.log | grep -E "S1|S2" | head -12 >> $S
git -C $W checkout -- $K; echo "restored B: diff $(git -C $W diff | wc -l)" >> $S
build final
sm $TB s1-final "$Q --mem-mode d2_kshift"; sm $TB s2-final "$Q --mem-mode d2_kshift_tied"
echo "=== done $(date -u +%FT%TZ)" >> $S
