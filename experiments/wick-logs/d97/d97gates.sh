#!/usr/bin/env bash
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; O=$R/d97-runs; mkdir -p $O; S=$O/gates.log; W=$R/d97
cd $R/v10-cuda && git fetch -q origin d97-midnorm-penalty && git worktree add -q --detach $W origin/d97-midnorm-penalty && echo "worktree $(git -C $W rev-parse --short HEAD)" >> $S
cd $W/uor-r4-native
K=crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
build() { CARGO_TARGET_DIR=$W/uor-r4-native/target cargo build --release -p uor-r4-cuda-train > $O/build-$1.log 2>&1; echo "build-$1 exit=$?" >> $S; }
T=./target/release/uor-r4-cuda-train
build ok
$T --d97-selftest > $O/selftest.log 2>&1; echo "selftest exit=$? $(tail -1 $O/selftest.log)" >> $S
for a in "plain:" "nts:--norm-true-scale" "nts0:--norm-true-scale --mid-norm-penalty 0" "nts16:--norm-true-scale --mid-norm-penalty 16"; do
  n=${a%%:*}; f=${a#*:}
  $T --gate1 --smoke-test $f --out $O/smoke-$n.uor-lut > $O/smoke-$n.log 2>&1; echo "smoke-$n exit=$? sha=$(sha256sum $O/smoke-$n.uor-lut | cut -c1-16)" >> $S
done
echo "--- planted defect: penalty sign flipped in the kernel" >> $S
perl -0pi -e 's/g_ptr\[i\] - yi_scaled/g_ptr[i] + yi_scaled/ or die "no match"' $K; echo "perl exit=$? diff lines $(git diff | grep -c '^[-+] ')" >> $S
build defect
$T --d97-selftest > $O/selftest-defect.log 2>&1; echo "selftest-defect exit=$? $(tail -1 $O/selftest-defect.log)" >> $S
git checkout -- $K && echo "restored: diff lines $(git diff | wc -l) head $(git rev-parse --short HEAD)" >> $S
build final
$T --d97-selftest > $O/selftest-final.log 2>&1; echo "selftest-final exit=$? $(tail -1 $O/selftest-final.log)" >> $S
echo GATES_DONE >> $S
