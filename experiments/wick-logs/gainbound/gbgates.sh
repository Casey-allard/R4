#!/usr/bin/env bash
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; O=$R/gb-runs; mkdir -p $O; S=$O/gates.log; W=$R/gb
cd $R/v10-cuda && git fetch -q origin gainbound-wshout main && git worktree add -q --detach $W origin/gainbound-wshout && echo "worktree $(git -C $W rev-parse --short HEAD)" >> $S
cd $W/uor-r4-native
K=crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
build() { CARGO_TARGET_DIR=$W/uor-r4-native/target cargo build --release -p uor-r4-cuda-train > $O/build-$1.log 2>&1; echo "build-$1 exit=$?" >> $S; }
T=./target/release/uor-r4-cuda-train
st() { $T --d97-selftest > $O/d97st-$1.log 2>&1; echo "d97-selftest-$1 exit=$? $(grep -c FAIL $O/d97st-$1.log) FAIL lines: $(grep FAIL $O/d97st-$1.log | cut -c1-60 | tr '\n' ';')" >> $S
       $T --conv-bound-selftest > $O/gainst-$1.log 2>&1; echo "gain-selftest-$1 exit=$? $(grep -c FAIL $O/gainst-$1.log) FAIL lines: $(grep FAIL $O/gainst-$1.log | cut -c1-60 | tr '\n' ';')" >> $S; }
build ok
st ok
for a in "plain:" "nts:--norm-true-scale" "nts4:--norm-true-scale --mid-norm-penalty 4" "g1000:--conv-gain-max 1000" "g105:--conv-gain-max 1.05" "g105l4:--norm-true-scale --mid-norm-penalty 4 --conv-gain-max 1.05" "wsh8192:--w-sh-out-init-q10 8192"; do
  n=${a%%:*}; f=${a#*:}
  $T --gate1 --smoke-test $f --out $O/smoke-$n.uor-lut > $O/smoke-$n.log 2>&1; echo "smoke-$n exit=$? sha=$(sha256sum $O/smoke-$n.uor-lut | cut -c1-16) | $(grep -m1 '^\[GAIN\]' $O/smoke-$n.log | cut -c1-80)" >> $S
done
echo "--- planted defect A: D97 kernel from origin/main (re-measured direction, no +64)" >> $S
git checkout origin/main -- $K; echo "diff lines vs HEAD $(git diff HEAD | grep -c '^[-+] ')" >> $S
build defA
st defA
git checkout HEAD -- $K
echo "--- planted defect B+C: D97 +-4 clamp removed; projection drops the -1 on tap 0" >> $S
perl -0pi -e 's/g_ptr\[i\] = fminf\(fmaxf\(g_ptr\[i\] - yi_scaled, -4\.0f\), 4\.0f\);/g_ptr[i] = g_ptr[i] - yi_scaled;/ or die "B"' $K; echo "perl B exit=$?" >> $S
perl -0pi -e 's/\(s \* u\[0\] - 1\.0f\)/(s * u[0])/ or die "C"' $K; echo "perl C exit=$? diff lines $(git diff | grep -c '^[-+] ')" >> $S
build defBC
st defBC
git checkout HEAD -- $K && echo "restored: diff lines $(git diff | wc -l) head $(git rev-parse --short HEAD)" >> $S
build final
st final
echo GATES_DONE >> $S
