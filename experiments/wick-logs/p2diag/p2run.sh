#!/usr/bin/env bash
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/p2diag-runs; S=$O/gates.log; W=$R/p2diag
cd $W/uor-r4-native
build() { CARGO_TARGET_DIR=$W/uor-r4-native/target cargo build --release -p uor-r4-cuda-train > $O/build-$1.log 2>&1; echo "build-$1 exit=$?" >> $S; }
ARGS="--gate1 --tier 6m --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8 --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale"
K=crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
echo "--- defect 2: P2 kernel mix acc >>12 -> >>11" >> $S
perl -0pi -e 's/(acc \+= \(static_cast<int64_t>\(kq\[SH_MODES \+ mm\]\) \* static_cast<int64_t>\(hm_ptr\[mm\]\)\) >> )12;/${1}11;/ or die "no match"' $K; echo "perl exit=$? diff lines $(git diff | grep -c '^[-+] ')" >> $S
build defect2
./target/release/uor-r4-cuda-train $ARGS --steps 20000 --stop-at-step 40 --eval-every 40 --diag-every 20 --weight-code e8v10 --v10-run defect2 --v10-data clean_direct --out $O/defect2.uor-lut > $O/defect2.log 2>&1; echo "defect2 exit=$?" >> $S
grep "^\[P2" $O/defect2.log | sed -E 's/^\[P2 +step= *([0-9]+)\] (b[0-9]+) .*recompute_mismatch=([0-9]+)/s\1 \2 mismatch=\3/' | tr '\n' ' ' >> $S; echo >> $S
git checkout -- $K && echo "restored: diff lines $(git diff | wc -l) head $(git rev-parse --short HEAD)" >> $S
build final
[ "$(git diff | wc -l)" = "0" ] || { echo "NOT CLEAN, not running" >> $S; exit 1; }
echo "=== p2diag2000 start $(date -u +%H:%M:%S)" >> $S
./target/release/uor-r4-cuda-train $ARGS --steps 20000 --stop-at-step 2000 --eval-every 1000 --diag-every 100 --weight-code e8v10 --v10-run p2diag2000 --v10-data clean_direct --out $O/p2diag2000.uor-lut > $O/p2diag2000.log 2>&1
echo "=== p2diag2000 exit=$? end $(date -u +%H:%M:%S)" >> $S
grep -E "^\[VAL|V10-EXPORT|STOP" $O/p2diag2000.log | cut -c1-200 >> $S
echo RUN_DONE >> $S
