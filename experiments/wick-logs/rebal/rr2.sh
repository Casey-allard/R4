#!/usr/bin/env bash
# Studio 14 Dec, second round: Adam-invariance fix for --wv-scale-mult (v commit lr x M, wd / M), then three 2k arms:
#   A 100%-recall, plain (Q10 4096, M=1); B 100%-recall, M=4 + Q10 1024; C prose re-screen, M=4 + Q10 1024.
# Gates first; any gate failure stops the script before a GPU run (no patching). One GPU job at a time.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/rr2-runs; mkdir -p $O; S=$O/runs.log; W=$R/rr
stop() { echo "STOPPED: $1" >> $S; echo RR2_STOPPED >> $S; exit 1; }
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree $W not clean"
git -C $W fetch -q origin rebal-recall && git -C $W checkout -q --detach origin/rebal-recall || stop "checkout"
echo "worktree head $(git -C $W rev-parse --short HEAD) $(date -u +%H:%M:%S)" >> $S
cd $W/uor-r4-native
K=crates/uor-r4-cuda-train/src/gate1.rs
T=./target/release/uor-r4-cuda-train
build() { CARGO_TARGET_DIR=$W/uor-r4-native/target cargo build --release -p uor-r4-cuda-train > $O/build-$1.log 2>&1; local e=$?; echo "build-$1 exit=$e" >> $S; [ $e = 0 ] || stop "build-$1"; }
RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
RG=$W/experiments/wick-logs/recallgen/target/release/recallgen
( cd $W/experiments/wick-logs/recallprobe && cargo build -q --release ) > $O/build-rp.log 2>&1 || stop "build recallprobe"
( cd $W/experiments/wick-logs/recallgen && cargo build -q --release ) > $O/build-rg.log 2>&1 || stop "build recallgen"
wvmean() { $RP $1 $D/clean_direct/train.tokens.u16 1 1 8 2>&1 | grep -oE 'row scale \(Q15/512 = 1.0\) = [0-9.]+' | grep -oE '[0-9.]+$'; }
sha() { sha256sum $1 | cut -c1-16; }
smoke() { $T --gate1 --smoke-test $2 --out $O/smoke-$1.uor-lut > $O/smoke-$1.log 2>&1; local e=$?; echo "smoke-$1 exit=$e sha=$(sha $O/smoke-$1.uor-lut) wv_mean=$(wvmean $O/smoke-$1.uor-lut) | $(grep -m1 '^\[GAIN\]' $O/smoke-$1.log | grep -oE 'wv_scale_mult=[0-9]+ \(.*\)')" >> $S; [ $e = 0 ] || stop "smoke-$1"; }
# The pre-fix M=4 smoke (f79fa80) gave one of these two shas (one byte of 8.9 MB flips run to run).
old4() { case "$(sha $1)" in e1508598ff4c00d3|f4fbb14d56c4d410) return 0;; *) return 1;; esac; }
if ! grep -q GATES_PASS $S; then
build ok
smoke plain ""
smoke wv1 "--wv-scale-mult 1"
smoke wv4 "--wv-scale-mult 4"
P=$(sha $O/smoke-plain.uor-lut)
[ "$P" = "8a470c28c5e1a58b" ] || stop "G1 plain smoke sha $P != 8a470c28c5e1a58b (PR 12 table)"
[ "$(sha $O/smoke-wv1.uor-lut)" = "$P" ] || stop "G2 wv1 != plain"
awk -v a=$(wvmean $O/smoke-wv4.uor-lut) -v b=$(wvmean $O/smoke-plain.uor-lut) 'BEGIN{exit !(a >= 3.5*b)}' || stop "G4 wv4 mean scale not >= 3.5x plain"
old4 $O/smoke-wv4.uor-lut && stop "G5 wv4 smoke equals a pre-fix sha: the lr/wd change is not live"
grep -q 'v commit lr x4 and wd /4' $O/smoke-wv4.log || stop "G5 GAIN line does not show lr x4 / wd /4"
echo "G1 G2 G4 G5 pass" >> $S
echo "--- planted defect: v commit gets the shared lr and wd again" >> $S
perl -0pi -e 's/lr_block_arg \* gcfg\.wv_scale_mult as f32;/lr_block_arg;/; s/wd_arg \/ gcfg\.wv_scale_mult as f32;/wd_arg;/' $K && [ "$(git diff | grep -c '^+ ')" = "2" ] || stop "perl defect"
build def
smoke wv4def "--wv-scale-mult 4"
old4 $O/smoke-wv4def.uor-lut && echo "G5 fails on the defect (pre-fix sha reproduced, as it must)" >> $S || stop "G5 defect did not reproduce a pre-fix sha"
git checkout -- $K && [ "$(git diff | wc -l)" = "0" ] || stop "restore"
build final
smoke wv4again "--wv-scale-mult 4"
old4 $O/smoke-wv4again.uor-lut && stop "restored build gives a pre-fix sha"
echo "GATES_PASS restored head $(git rev-parse --short HEAD)" >> $S
fi
SD=$D/recall-synth-16-64-p100
[ -e $SD/train.tokens.u16 ] || $RG $D/clean_direct/train.tokens.u16 $D/clean_direct/train.mask.u8 $SD 30000000 16,64 100 1 >> $S 2>&1 || stop "recallgen"
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"
run() { # name data-dir data-name eval-every extra-flags
  echo "=== $1 start $(date -u +%H:%M:%S)" >> $S
  $T $B $5 --tokens-path $2/train.tokens.u16 --mask-path $2/train.mask.u8 --stop-at-step 2000 --eval-every $4 --v10-run rr2-$1 --v10-data $3 --out $O/$1.uor-lut > $O/$1.log 2>&1
  echo "=== $1 exit=$? end $(date -u +%H:%M:%S)" >> $S
  grep -E "^\[VAL|V10-EXPORT" $O/$1.log | cut -c1-200 >> $S
}
run recallA-plain $SD recall-synth-16-64-p100 500 "--w-sh-out-init-q10 4096"
run recallB-wv4 $SD recall-synth-16-64-p100 500 "--w-sh-out-init-q10 1024 --wv-scale-mult 4"
run screenC-wv4 $D/clean_direct clean_direct 1000 "--w-sh-out-init-q10 1024 --wv-scale-mult 4"
for m in recallA-plain recallB-wv4; do
  ( sha256sum $O/$m.uor-lut; $RP $O/$m.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64,512; echo "exit=$?" ) > $O/probe-$m.log 2>&1
done
( sha256sum $O/screenC-wv4.uor-lut; $RP $O/screenC-wv4.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64; echo "exit=$?" ) > $O/probe-screenC-wv4.log 2>&1
echo RR2_DONE >> $S
