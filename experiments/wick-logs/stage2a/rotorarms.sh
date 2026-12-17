#!/usr/bin/env bash
# Stage 2A arms (Studio ruling, 16 Dec). Usage: rotorarms.sh HEAD TRAINER_SHA16
#   prose, clean_direct 24 x 512, V11-E's recipe, stop 2000, eval every 1000, in this order:
#     a0r1  V11-F, no rotor      a1  content rotor, zero init, trained     a2  content rotor, random +-64, frozen
#     a3    fixed turn per token, key period 8 * 2^block tokens            a0r2  V11-F again (run-to-run noise)
#   recall, recall-interleaved-16-512 6 x 2048, stop 10000, eval every 250: a1 always; a2 and a3 only if they beat A0 on prose.
#   A0's recall is V11-F's saved run: M-alt +95.3 / +94.5 / +93.0 / +78.9 / +44.5 at L = 16 / 64 / 128 / 256 / 512.
# Bars, fixed before the first run. A0 = mean of a0r1 and a0r2, m = max(0.010, 2 x |a0r1 - a0r2|), val NLL at step 2000:
#   1 a1 <= A0 - m    2 a1 <= a2 - m and a1 <= a3 - m
#   3 a1 recall M-alt >= +85 at L = 16, 64, 128; >= +70 at 256; >= +35 at 512    4 0 fuse hits, parity passes
# Stops only on a crash, a NaN or infinite loss or gradient, a parity failure or a probe self-check failure.
set -uo pipefail
R=/mnt/nvme2tb/claude/uor-native/runs; V11E10K_LIB=1; . $R/v11-runs/v11e10k.sh "$1" "$2"
W=$R/rotor; O=$R/rotor-runs; S=$O/arms.log; WL=$W/experiments/wick-logs
T=$W/uor-r4-native/target/release/uor-r4-cuda-train; KQ=$WL/kqprobe/target/release/kqprobe; RP=$WL/recallprobe/target/release/recallprobe
stop() { echo "STOPPED: $1" >> $S; echo ARMS_STOPPED >> $S; exit 1; }
isnan() { grep -qiE '^\[(TRAIN|VAL|DONE TRAIN|V10-EXPORT).*nll[= ]*(nan|-?inf)' $1 || grep -qiE 'grad_norm[^|]*=[ ]*[-+]?(nan|inf)' $1 || grep -q 'Non-finite' $1; }
echo "=== $(date -u +%FT%TZ) Stage 2A arms, head $HEAD trainer $TSHA" >> $S
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$HEAD" ] && [ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree is not a clean $HEAD"
[ "$(sha256sum $T | cut -c1-16)" = "$TSHA" ] || stop "trainer binary changed"
grep -q "^ROTOR_GATES_DONE .* trainer $TSHA kqprobe $(sha256sum $KQ | cut -c1-16) recallprobe $(sha256sum $RP | cut -c1-16)$" $O/gates.log || stop "the gates did not pass with these binaries"
[ "$(sha256sum $D/$RD/train.tokens.u16 | cut -c1-16) $(sha256sum $D/$RD/train.mask.u8 | cut -c1-16)" = "a09e569907ecfa0b 2fe9b95f08dc2ab3" ] || stop "$RD changed"
pgrep -x uor-r4-cuda-tra > /dev/null && stop "a trainer is running"
for n in a0r1 a1 a2 a3 a0r2 a1-recall a2-recall a3-recall; do [ ! -e $O/e-$n.log ] || stop "e-$n already exists"; done
P24="--batch 24 --seq-len 512"
val() { grep -E '^\[VAL +step=2000/' $O/e-$1.log | grep -oE 'NLL=[0-9.]+' | head -1 | cut -d= -f2; }
fuses() { grep 'fuse hits this step' $O/e-$1.log | grep -oE '(dhmem|d_v|d_qk|d_carrier|dc)=[0-9]+' | awk -F= '{s+=$2} END{print s+0}'; }
prose() { MM=$2; train $1 clean_direct 2048 2000 1000 "$P24 ${3:-}"; local v; v=$(val $1); [ -n "$v" ] || stop "$1 has no val line"
  echo "$1 val NLL $v | all fuse hits on logged steps $(fuses $1) | $(grep -E '^\[ROTOR step= *2000' $O/e-$1.log | cut -c1-900)" >> $S; }
recall() { MM=$2; train $1-recall $RD 2048 10000 250 "$SH ${3:-}"; probes $1-recall 16,64,128,256,512 16,64,512 128; judge $1-recall
  echo "$1-recall all fuse hits on logged steps $(fuses $1-recall)" >> $S; grep -E '^\[TURN' $O/kq-e-$1-recall.log >> $S; }
prose a0r1 v11f; prose a1 v11rotor; prose a2 v11rotor --rotor-frozen; prose a3 v11turn; prose a0r2 v11f
read -r A0 m <<< "$(awk -v a=$(val a0r1) -v b=$(val a0r2) 'BEGIN{g=a-b; if(g<0)g=-g; m=2*g; if(m<0.010)m=0.010; printf "%.5f %.5f", (a+b)/2, m}')"
beats() { awk -v x="$1" -v y="$2" -v m=$m 'BEGIN{exit !(x <= y - m)}'; }
echo "A0 $A0 margin $m | bar 1 (a1 beats A0): $(beats $(val a1) $A0 && echo PASS || echo FAIL) | bar 2 (a1 beats a2): $(beats $(val a1) $(val a2) && echo PASS || echo FAIL) (a1 beats a3): $(beats $(val a1) $(val a3) && echo PASS || echo FAIL)" >> $S
echo "PROSE_DONE $(date -u +%FT%TZ)" >> $S
recall a1 v11rotor
for x in "a2 v11rotor --rotor-frozen" "a3 v11turn"; do set -- $x
  if beats $(val $1) $A0; then recall "$@"; else echo "$1 does not beat A0 on prose by $m: no recall run" >> $S; fi; done
echo "ARMS_DONE $(date -u +%FT%TZ)" >> $S
