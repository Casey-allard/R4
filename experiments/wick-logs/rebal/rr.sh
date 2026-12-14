#!/usr/bin/env bash
# Studio 14 Dec (after PR 12): (1) 2k screen of the rebalanced memory gain, (2) L=16/64 recall capability run.
# Gates first; any gate failure stops the script before a GPU run (no patching). One GPU job at a time.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/rr-runs; mkdir -p $O; S=$O/runs.log; W=$R/rr
stop() { echo "STOPPED: $1" >> $S; echo RR_STOPPED >> $S; exit 1; }
if [ ! -d $W ]; then cd $R/v10-cuda && git fetch -q origin rebal-recall && git worktree add -q --detach $W origin/rebal-recall || stop "worktree"; fi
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
smoke() { $T --gate1 --smoke-test $2 --out $O/smoke-$1.uor-lut > $O/smoke-$1.log 2>&1; local e=$?; local sh=$(sha256sum $O/smoke-$1.uor-lut | cut -c1-16); echo "smoke-$1 exit=$e sha=$sh wv_mean=$(wvmean $O/smoke-$1.uor-lut) | $(grep -m1 '^\[GAIN\]' $O/smoke-$1.log | grep -oE 'wv_scale_mult=[0-9]+ \(.*\)')" >> $S; [ $e = 0 ] || stop "smoke-$1"; }
if ! grep -q GATES_PASS $S; then
build ok
smoke plain ""
smoke wv1 "--wv-scale-mult 1"
smoke wv4 "--wv-scale-mult 4"
P=$(sha256sum $O/smoke-plain.uor-lut | cut -c1-16)
[ "$P" = "8a470c28c5e1a58b" ] || stop "G1 plain smoke sha $P != 8a470c28c5e1a58b (PR 12 table)"
[ "$(sha256sum $O/smoke-wv1.uor-lut | cut -c1-16)" = "$P" ] || stop "G2 wv1 != plain"
[ "$(sha256sum $O/smoke-wv4.uor-lut | cut -c1-16)" != "$P" ] || stop "G3 wv4 == plain"
awk -v a=$(wvmean $O/smoke-wv4.uor-lut) -v b=$(wvmean $O/smoke-plain.uor-lut) 'BEGIN{exit !(a >= 3.5*b)}' || stop "G4 wv4 mean scale not >= 3.5x plain"
echo "G1-G4 pass" >> $S
echo "--- planted defect: the init row-scale multiply is skipped" >> $S
perl -0pi -e 's/    if gcfg\.wv_scale_mult > 1 \{\n        let cap/    if false && gcfg.wv_scale_mult > 1 {\n        let cap/ or die' $K || stop "perl defect"
build def
smoke wv4def "--wv-scale-mult 4"
awk -v a=$(wvmean $O/smoke-wv4def.uor-lut) -v b=$(wvmean $O/smoke-plain.uor-lut) 'BEGIN{exit (a >= 3.5*b)}' && echo "G4 fails on the defect (as it must)" >> $S || stop "G4 did not fail on the defect"
git checkout -- $K && [ "$(git diff | wc -l)" = "0" ] || stop "restore"
build final
smoke wv4again "--wv-scale-mult 4"
# The M=4 smoke is not bit-stable run to run (one byte of 8.9 MB flips; losses identical), so the
# restore check is on the source: a clean diff at the tested head.
[ "$(git diff | wc -l)" = "0" ] || stop "restore: diff not clean"
echo "GATES_PASS restored head $(git rev-parse --short HEAD)" >> $S
fi
F="--gate1 --tier 6m --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --w-sh-out-init-q10 1024 --wv-scale-mult 4"
echo "=== screen-2k start $(date -u +%H:%M:%S)" >> $S
$T $F --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8 --stop-at-step 2000 --eval-every 1000 --v10-run rr-screen-2k --v10-data clean_direct --out $O/screen-2k.uor-lut > $O/screen-2k.log 2>&1
echo "=== screen-2k exit=$? end $(date -u +%H:%M:%S)" >> $S
grep -E "^\[VAL|V10-EXPORT" $O/screen-2k.log | cut -c1-200 >> $S
SD=$D/recall-synth-16-64
[ -e $SD/train.tokens.u16 ] || $RG $D/clean_direct/train.tokens.u16 $D/clean_direct/train.mask.u8 $SD 30000000 16,64 75 1 >> $S 2>&1 || stop "recallgen"
echo "=== recall-2k start $(date -u +%H:%M:%S)" >> $S
$T $F --tokens-path $SD/train.tokens.u16 --mask-path $SD/train.mask.u8 --stop-at-step 2000 --eval-every 500 --v10-run rr-recall-2k --v10-data recall-synth-16-64 --out $O/recall-2k.uor-lut > $O/recall-2k.log 2>&1
echo "=== recall-2k exit=$? end $(date -u +%H:%M:%S)" >> $S
grep -E "^\[VAL|V10-EXPORT" $O/recall-2k.log | cut -c1-200 >> $S
for m in recall-2k screen-2k; do
  ( sha256sum $O/$m.uor-lut; $RP $O/$m.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64,512; echo "exit=$?" ) > $O/probe-$m.log 2>&1
done
( sha256sum $R/gb-runs/combo-7k.uor-lut; $RP $R/gb-runs/combo-7k.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64; echo "exit=$?" ) > $O/probe-combo-7k-L16-64.log 2>&1
echo RR_DONE >> $S
