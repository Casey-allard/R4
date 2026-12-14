#!/usr/bin/env bash
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/p2diag-runs; mkdir -p $O; S=$O/gates.log
W=$R/p2diag
cd $R/v10-cuda && git fetch -q origin p2-mix-diag && git worktree add -q --detach $W origin/p2-mix-diag && echo "worktree $(git -C $W rev-parse --short HEAD)" >> $S
cd $W/uor-r4-native
build() { CARGO_TARGET_DIR=$W/uor-r4-native/target cargo build --release -p uor-r4-cuda-train > $O/build-$1.log 2>&1; echo "build-$1 exit=$?" >> $S; }
ARGS="--gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8 --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale"
build ok
./target/release/uor-r4-cuda-train --gate1 --smoke-test --out $O/smoke.uor-lut > $O/smoke.log 2>&1; echo "smoke exit=$? sha=$(sha256sum $O/smoke.uor-lut | cut -c1-16) (main 8a470c28c5e1a58b)" >> $S
./target/release/uor-r4-cuda-train $ARGS --steps 20000 --stop-at-step 40 --eval-every 40 --diag-every 20 --weight-code e8v10 --out $O/diag40.uor-lut > $O/diag40.log 2>&1; echo "diag40 exit=$?" >> $S
grep -c "^\[P2" $O/diag40.log >> $S; grep "^\[P2" $O/diag40.log | grep -o "recompute_mismatch=[0-9]*" | sort | uniq -c >> $S
# planted defect: swap conv taps 1 and 2 in the P2 kernel only
K=cuda/uor_r4_gate1.cu
perl -0pi -e 's/(int64_t c = \(x \* wc0_i \+ h1 \* )wc1_i( \+ h2 \* )wc2_i/${1}wc2_i${2}wc1_i/ or die' $K && git diff --stat >> $S
build defect
./target/release/uor-r4-cuda-train $ARGS --steps 20000 --stop-at-step 20 --eval-every 20 --diag-every 20 --weight-code e8v10 --out $O/defect.uor-lut > $O/defect.log 2>&1; echo "defect exit=$?" >> $S
grep "^\[P2" $O/defect.log | grep -o "b[0-9]* .*recompute_mismatch=[0-9]*" | sed -E 's/ rms.*recompute/ recompute/' >> $S
git checkout -- $K && echo "restored diff lines: $(git diff | wc -l)" >> $S
build restored
echo GATES_DONE >> $S
