#!/usr/bin/env bash
# Stage 1.5 Two-Stage check (Studio ruling 18 Dec: "run the 30-minute Stage 1.5 Two-Stage prose+recall verification on
# the merged B2 binary"). Stage one is V11-F (e-f10k, pure recall, mode 10); stage two resumes it on the 90/10
# prose+recall file (mixcur-90-10) for 5,000 steps of a --steps 5000 schedule (the schedule part2gates.sh R4 used), then
# runs PR 25's probes and the browser contract on the export. Usage: two-stage.sh HEAD (7 characters). Bars, fixed here
# before the run:
#   bar 1  prose: val NLL at step 5000 <= arm P's step-5000 val 2.9495 + 0.015 = 2.9645 (Studio's Two-Stage bar)
#   bar 2a recall (recallprobe, 128 trials): M-alt >= +85 / +85 / +85 / +70 / +35 at L = 16 / 64 / 128 / 256 / 512 (PR 25)
#   bar 2b recall vs the prose-only arm P (PR 25's probe-e-p.log): M-alt(two-stage) - M-alt(P) >= +30 at every L
#   bar 3  no NaN or infinite loss; GPU == CPU == disk parity; probe self-checks 0; WO-04 browser contract 12/12, 0 skipped,
#          with the export's sha256 unchanged across the contract run
# Reported, no bar: V11-F's own M-alt (+95.3 / +94.5 / +93.0 / +78.9 / +44.5), kqprobe head-7 BETA gaps at L = 512, fuses,
# the val trajectory, tok/s. Known before the run: one resumed step from e-f10k takes recall val 2.3175 -> ~5.0 (the
# resume shock, unresolved), and e-f10k's prose val is 7.2858, so bar 1 asks it to learn prose from near-uniform.
# Nothing in Rust or CUDA is repaired; any failure stops the script.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data
G=$1; W=$R/b2; WL=$W/experiments/wick-logs; GATE_DIR=$R/stage15-runs/ts-$G; mkdir -p "$GATE_DIR"; GATE_LOG=$GATE_DIR/two-stage.log
. "$WL/gates/lib.sh"
GATE_W=$W; GATE_TOKENIZER=$D/tokenizer.json; GATE_CR=$WL/contract/contract-ref/target/release/contract-ref; O=$GATE_DIR
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
MW=$R/mixcur/experiments/wick-logs; RP=$MW/recallprobe/target/release/recallprobe; KQ=$MW/kqprobe/target/release/kqprobe
PP=$R/mixcur-runs/probe-e-p.log
CK=$R/memmode-runs/e-f10k.stamped.uor-lut; MX=$D/mixcur-90-10; CD=$D/clean_direct; LS=16,64,128,256,512
V="--tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --mem-mode v11f"

g_say "=== $(date -u +%FT%TZ) Stage 1.5 Two-Stage, head $G"
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$G" ] && [ "$(git -C $W status --porcelain --untracked-files=no | wc -l)" = 0 ] || g_stop "S0 worktree is not a clean $G"
pgrep -x uor-r4-cuda-tra > /dev/null && g_stop "S0 a trainer is running"
(cd $W/uor-r4-native && CARGO_TARGET_DIR=$W/uor-r4-native/target cargo build -q --release -p uor-r4-cuda-train) > $O/build.log 2>&1 || g_stop "S0 build"
(cd $WL/contract/contract-ref && cargo build -q --release) >> $O/build.log 2>&1 || g_stop "S0 build contract-ref"
for f in $RP $KQ $PP $CK $MX/train.tokens.u16 $MX/train.mask.u8 $CD/train.tokens.u16; do [ -s $f ] || g_stop "S0 missing $f"; done
g_say "S0 pass: trainer $(g_b16 $T) recallprobe $(g_b16 $RP) kqprobe $(g_b16 $KQ) | resume file $(g_b16 $CK)"

G_WATCH_SECS=30 g_train ts $O/ts.log -- bash -c "cd $O && exec $T --gate1 --tier 6m $V --batch 6 --seq-len 2048 --steps 5000 --eval-every 250 \
  --resume $CK --tokens-path $MX/train.tokens.u16 --mask-path $MX/train.mask.u8 --v10-run two-stage --v10-data mixcur-90-10 --out $O/ts.uor-lut" || g_stop "train"
grep -qE "^\[DONE TRAIN\] 5000 steps " $O/ts.log || g_stop "DONE TRAIN: $(grep 'DONE TRAIN' $O/ts.log | cut -c1-120)"
p=$(g_parity $O/ts.log) || g_stop "parity"
sha256sum $O/ts.uor-lut > $O/ts.export.sha256
g_say "train pass: parity $p | $(grep 'DONE TRAIN' $O/ts.log | cut -c1-200)"

( sha256sum $O/ts.uor-lut; $RP $O/ts.uor-lut $CD/train.tokens.u16 128 16 $LS --mem-mode v11f; echo "exit=$?" ) > $O/probe-ts.log 2>&1
( sha256sum $O/ts.uor-lut; $KQ $O/ts.uor-lut $CD/train.tokens.u16 128 16 $LS --mem-mode v11f; echo "exit=$?" ) > $O/kq-ts.log 2>&1
grep -q "forward pred on 0 runs" $O/probe-ts.log || g_stop "recallprobe self-check"
[ "$(grep -c 'mismatches = 0 ' $O/kq-ts.log)" = 5 ] || g_stop "kqprobe self-check"
[ "$(grep -c '^exit=0' $O/probe-ts.log)$(grep -c '^exit=0' $O/kq-ts.log)" = 11 ] || g_stop "probe exit"
sha256sum -c --status $O/ts.export.sha256 || g_stop "export changed before the contract run"
g_contract_ref ts $O/ts.uor-lut $MX/train.tokens.u16 $MX/train.mask.u8 || g_stop "contract-ref"
g_contract ts $O/ts.uor-lut $O/cref-ts/greedy_log.json || g_stop "browser contract"
sha256sum -c --status $O/ts.export.sha256 || g_stop "export changed during the contract run"

val() { grep -E "^\[VAL +step= *$1/" $O/ts.log | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2; }
rec() { grep -E "^\[RECALL L= *$2\]" $1 | sed -E 's/.*M= *([0-9.]+) M0\(no mem\)= *([0-9.]+) alt\(v unseen\)= *([0-9.]+) .*/\1 \2 \3/'; }
malt() { rec $1 $2 | awk '{printf "%.1f", $1 - $3}'; }
V5=$(val 5000); [ -n "$V5" ] || g_stop "step-5000 val missing"
b1=$(awk -v v=$V5 'BEGIN{print (v <= 2.9645) ? "PASS" : "FAIL"}')
g_say "=== RESULT $(date -u +%FT%TZ)"
g_say "bar 1 prose: two-stage step-5000 val $V5 vs bar 2.9645 (P@5000 2.9495 + 0.015): $b1"
g_say "val trajectory: $(for s in 0 250 500 1000 2000 3000 4000 5000; do printf '%s:%s ' $s "$(grep -E "^\[VAL +step= *$s(/|\])" $O/ts.log | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2)"; done)"
g_say "| L | two-stage M / M0 / alt / M-alt | P M-alt | V11-F M-alt | 2a bar | 2a | 2b (>= +30 over P) |"
b2a=PASS; b2b=PASS; i=0
for L in 16 64 128 256 512; do i=$((i + 1)); case $L in 256) th=70;; 512) th=35;; *) th=85;; esac; vf=$(echo "95.3 94.5 93.0 78.9 44.5" | cut -d' ' -f$i)
  read -r m1 m2 m3 <<< "$(rec $O/probe-ts.log $L)"; [ -n "$m3" ] || g_stop "recall line L=$L missing"
  a=$(malt $O/probe-ts.log $L); ap=$(malt $PP $L); d=$(awk -v a=$a -v b=$ap 'BEGIN{printf "%+.1f", a - b}')
  r2a=$(awk -v a=$a -v t=$th 'BEGIN{print (a >= t) ? "PASS" : "FAIL"}'); r2b=$(awk -v d=$d 'BEGIN{print (d >= 30) ? "PASS" : "FAIL"}')
  [ $r2a = PASS ] || b2a=FAIL; [ $r2b = PASS ] || b2b=FAIL
  g_say "| $L | $m1 / $m2 / $m3 / $a | $ap | +$vf | >= +$th | $r2a | $d $r2b |"; done
g_say "bar 2a: $b2a | bar 2b: $b2b"
g_say "bar 3: no NaN, parity $p, probe self-checks 0, WO-04 contract pass, sha256 $(cut -c1-16 $O/ts.export.sha256) unchanged: PASS"
g_say "h7 BETA med gap at L=512, b0..b11: $(grep -E "^\[BETA L=512\] b[0-9]+ +h7 " $O/kq-ts.log | grep -oE 'med gap [-+][0-9]+' | awk '{printf "%s ", $3}')"
g_say "fuses (reported): dhmem $(g_fuse $O/ts.log dhmem) d_qk $(g_fuse $O/ts.log d_qk)"
g_say "STAGE15_DONE $(date -u +%FT%TZ)"
