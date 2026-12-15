#!/usr/bin/env bash
# Studio 14 Dec, zero-code-change validation of S2 (--mem-mode d2_kshift_tied) on the gated binary:
#   P1    prose 2k screen: the combined-run flags exactly (gbcombo.sh: clean_direct, eval every 1000, w_sh_out Q10 4096), + S2.
#   s2-4k recall: the S2 2k recall flags exactly, fresh run, --stop-at-step 4000 (same 20k LR schedule as the 2k run).
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/ks-runs; S=$O/runs2.log; W=$R/qk
stop() { echo "STOPPED: $1" >> $S; echo KS2_STOPPED >> $S; exit 1; }
[ "$(git -C $W rev-parse --short HEAD)" = "f21f510" ] || stop "worktree head moved"
[ "$(git -C $W diff | wc -l)" = "0" ] || stop "worktree not clean"
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
[ "$(sha256sum $T | cut -c1-16)" = "6aa92a1932448f3c" ] || stop "trainer binary changed"
RP=$W/experiments/wick-logs/recallprobe/target/release/recallprobe
KQ=$W/experiments/wick-logs/kqprobe/target/release/kqprobe
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --batch 24 --seq-len 512 --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --w-sh-out-init-q10 4096 --mem-mode d2_kshift_tied"
probe() { # name lengths-for-recall
  ( sha256sum $O/$1.uor-lut; $RP $O/$1.uor-lut $D/clean_direct/train.tokens.u16 128 16 $2 --mem-mode d2_kshift_tied; echo "exit=$?" ) > $O/probe-$1.log 2>&1
  grep -E "RECALL L=|self-check" $O/probe-$1.log | cut -c1-120 >> $S
  ( sha256sum $O/$1.uor-lut; $KQ $O/$1.uor-lut $D/clean_direct/train.tokens.u16 128 16 16,64 --mem-mode d2_kshift_tied; echo "exit=$?" ) > $O/kq-$1.log 2>&1
  grep -E "self-check|^exit" $O/kq-$1.log >> $S
}
echo "=== $(date -u +%FT%TZ) head f21f510 trainer 6aa92a1932448f3c" >> $S
echo "=== p1 start $(date -u +%H:%M:%S)" >> $S
(cd $O && $T $B --tokens-path $D/clean_direct/train.tokens.u16 --mask-path $D/clean_direct/train.mask.u8 --stop-at-step 2000 --eval-every 1000 --v10-run ks-p1 --v10-data clean_direct --out $O/p1.uor-lut > $O/p1.log 2>&1)
echo "=== p1 exit=$? end $(date -u +%H:%M:%S)" >> $S
grep -E "^\[VAL|V10-EXPORT|^Error" $O/p1.log | cut -c1-200 >> $S
[ -e $O/p1.uor-lut ] && probe p1 16,64
SD=$D/recall-synth-16-64-p100
echo "=== s2-4k start $(date -u +%H:%M:%S)" >> $S
(cd $O && $T $B --tokens-path $SD/train.tokens.u16 --mask-path $SD/train.mask.u8 --stop-at-step 4000 --eval-every 250 --v10-run ks-s2-4k --v10-data recall-synth-16-64-p100 --out $O/s2-4k.uor-lut > $O/s2-4k.log 2>&1)
echo "=== s2-4k exit=$? end $(date -u +%H:%M:%S)" >> $S
grep -E "^\[VAL|V10-EXPORT|^Error" $O/s2-4k.log | cut -c1-200 >> $S
[ -e $O/s2-4k.uor-lut ] && probe s2-4k 16,64,512
echo KS2_DONE >> $S
