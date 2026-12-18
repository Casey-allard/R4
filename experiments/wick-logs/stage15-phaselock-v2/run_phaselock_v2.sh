#!/usr/bin/env bash
# Stage 1.5 Phase-Locked Micro-Interleave v2 (`P = 106,778` tokens = exact batch row stride)
# Lower recall share (~16.3%, CHUNK_RECALL=19,500) + slower P-matched cosine (`--steps 24000 --stop-at-step 14000`)
# on merged B3 binary (`5ab923f`).
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W=$R/r4-main
WL=$W/experiments/wick-logs
MW=$R/mixcur/experiments/wick-logs
GATE_DIR=$R/stage15-phaselock-v2-runs
mkdir -p "$GATE_DIR"
GATE_LOG=$GATE_DIR/phaselock_v2.log
O=$GATE_DIR

. "$WL/gates/lib.sh"
GATE_W=$W
GATE_TOKENIZER=$D/tokenizer.json
GATE_CR=$WL/contract/contract-ref/target/release/contract-ref

T=$W/uor-r4-native/target/release/uor-r4-cuda-train
RP=$MW/recallprobe/target/release/recallprobe
KQ=$MW/kqprobe/target/release/kqprobe
PP=$R/mixcur-runs/probe-e-p.log
CD=$D/clean_direct
RC66=$D/recall-interleaved-16-512-66m-trainonly
PL=$D/mixcur-phaselock-v2-106k
LS=16,64,128,256,512

V="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 24000 --stop-at-step 14000 --eval-every 250 --save-at 8000,11000,12500 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

pl_say() { echo "$1" | tee -a "$GATE_LOG"; }
pl_stop() { echo "STOPPED: $1" | tee -a "$GATE_LOG"; echo PHASELOCK_V2_STOPPED >> "$GATE_LOG"; exit 1; }

pl_say "=== $(date -u +%FT%TZ) Stage 1.5 Phase-Locked v2 start"
pgrep -x uor-r4-cuda-tra > /dev/null && pl_stop "Another trainer is already running"

for f in "$T" "$RP" "$KQ" "$GATE_CR" "$PP" "$CD/train.tokens.u16" "$RC66/train.tokens.u16"; do
  [ -s "$f" ] || pl_stop "Missing required file: $f"
done

if [ ! -s "$PL/train.tokens.u16" ] || [ ! -s "$PL/train.mask.u8" ]; then
  pl_say "Building phase-locked v2 106k-period dataset ($PL)..."
  python3 "$R/stage15-phaselock-v2/build_phaselock_v2.py" \
    --prose-tokens "$CD/train.tokens.u16" \
    --prose-mask "$CD/train.mask.u8" \
    --recall-dir "$RC66" \
    --out-dir "$PL" \
    --sim-steps 14000 > "$O/build_phaselock_v2.log" 2>&1 || pl_stop "build_phaselock_v2 failed: $(tail -5 "$O/build_phaselock_v2.log")"
fi
grep -q "checks: PASS (a)-(d)" "$PL/manifest.txt" || pl_stop "phaselock-v2 manifest missing PASS"
pl_say "Dataset: $(cat "$PL/manifest.txt")"
pl_say "Binaries: trainer $(g_b16 "$T") | recallprobe $(g_b16 "$RP") | kqprobe $(g_b16 "$KQ")"

# Train from scratch on merged B3 binary with 24k cosine truncated cleanly at 14k
G_WATCH_SECS=30 g_train pl2 "$O/pl2.log" -- bash -c "cd '$O' && exec '$T' $V --tokens-path '$PL/train.tokens.u16' --mask-path '$PL/train.mask.u8' --v10-run v11f-phaselock-v2 --v10-data mixcur-phaselock-v2-106k --out '$O/pl2.uor-lut'" || pl_stop "train failed"

grep -qE "^\[DONE TRAIN\] 14000 steps " "$O/pl2.log" || pl_stop "DONE TRAIN line missing: $(grep 'DONE TRAIN' "$O/pl2.log" | cut -c1-120)"
p=$(g_parity "$O/pl2.log") || pl_stop "parity check failed"
sha256sum "$O/pl2.uor-lut" > "$O/pl2.export.sha256"
pl_say "Train pass: parity $p | $(grep 'DONE TRAIN' "$O/pl2.log" | cut -c1-200)"

# Probes on final step-14000 export
( sha256sum "$O/pl2.uor-lut"; "$RP" "$O/pl2.uor-lut" "$CD/train.tokens.u16" 128 16 "$LS" --mem-mode v11f; echo "exit=$?" ) > "$O/probe-pl2.log" 2>&1
( sha256sum "$O/pl2.uor-lut"; "$KQ" "$O/pl2.uor-lut" "$CD/train.tokens.u16" 128 16 "$LS" --mem-mode v11f; echo "exit=$?" ) > "$O/kq-pl2.log" 2>&1
grep -q "forward pred on 0 runs" "$O/probe-pl2.log" || pl_stop "recallprobe self-check failed"
[ "$(grep -c 'mismatches = 0 ' "$O/kq-pl2.log")" = 5 ] || pl_stop "kqprobe self-check failed"
[ "$(grep -c '^exit=0' "$O/probe-pl2.log")$(grep -c '^exit=0' "$O/kq-pl2.log")" = 11 ] || pl_stop "probe exit nonzero"

# Probes on intermediate save points
for sstep in 8000 11000 12500; do
  sfile="$O/pl2.step${sstep}.uor-lut"
  if [ -s "$sfile" ]; then
    ( sha256sum "$sfile"; "$RP" "$sfile" "$CD/train.tokens.u16" 128 16 "$LS" --mem-mode v11f; echo "exit=$?" ) > "$O/probe-pl2-s${sstep}.log" 2>&1
  fi
done

sha256sum -c --status "$O/pl2.export.sha256" || pl_stop "export changed before contract"
g_contract_ref pl2 "$O/pl2.uor-lut" "$PL/train.tokens.u16" "$PL/train.mask.u8" || pl_stop "contract-ref failed"
g_contract pl2 "$O/pl2.uor-lut" "$O/cref-pl2/greedy_log.json" || pl_stop "WO-04 browser contract failed"
sha256sum -c --status "$O/pl2.export.sha256" || pl_stop "export changed during contract"

val() { grep -E "^\[VAL +step= *$1(/|\])" "$O/pl2.log" | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2; }
rec() { grep -E "^\[RECALL L= *$2\]" "$1" | sed -E 's/.*M= *([0-9.]+) M0\(no mem\)= *([0-9.]+) alt\(v unseen\)= *([0-9.]+) .*/\1 \2 \3/'; }
malt() { rec "$1" "$2" | awk '{printf "%.1f", $1 - $3}'; }

VEND=$(val 14000); [ -n "$VEND" ] || pl_stop "step-14000 val missing"
b1=$(awk -v v="$VEND" 'BEGIN{print (v <= 2.7648) ? "PASS" : "FAIL"}')
pl_say "=== RESULT $(date -u +%FT%TZ)"
pl_say "bar 1 prose: step-14000 val $VEND vs bar 2.7648 (P@10000 2.7498 + 0.015): $b1"
pl_say "val trajectory: $(for s in 0 2500 5000 8000 10000 11000 12500 14000; do printf '%s:%s ' "$s" "$(val "$s")"; done)"
pl_say "| L | PL2: M / M0 / alt / M-alt | P M-alt | V11-F M-alt | 2a bar | 2a | 2b (>= +30 over P) |"
b2a=PASS; b2b=PASS; i=0
for L in 16 64 128 256 512; do
  i=$((i + 1))
  case $L in 256) th=70;; 512) th=35;; *) th=85;; esac
  vf=$(echo "95.3 94.5 93.0 78.9 44.5" | cut -d' ' -f$i)
  read -r m1 m2 m3 <<< "$(rec "$O/probe-pl2.log" "$L")"
  [ -n "$m3" ] || pl_stop "recall line L=$L missing"
  a=$(malt "$O/probe-pl2.log" "$L")
  ap=$(malt "$PP" "$L")
  d=$(awk -v a="$a" -v b="$ap" 'BEGIN{printf "%+.1f", a - b}')
  r2a=$(awk -v a="$a" -v t="$th" 'BEGIN{print (a >= t) ? "PASS" : "FAIL"}')
  r2b=$(awk -v d="$d" 'BEGIN{print (d >= 30) ? "PASS" : "FAIL"}')
  [ "$r2a" = PASS ] || b2a=FAIL
  [ "$r2b" = PASS ] || b2b=FAIL
  pl_say "| $L | $m1 / $m2 / $m3 / $a | $ap | +$vf | >= +$th | $r2a | $d $r2b |"
done
for sstep in 8000 11000 12500; do
  if [ -s "$O/probe-pl2-s${sstep}.log" ]; then
    pl_say "step-${sstep} M-alt: $(for L in 16 64 128 256 512; do printf 'L%s:%s ' "$L" "$(malt "$O/probe-pl2-s${sstep}.log" "$L")"; done)"
  fi
done
pl_say "bar 2a: $b2a | bar 2b: $b2b"
pl_say "bar 3: no NaN, parity $p, probe self-checks 0, WO-04 contract pass, sha256 $(cut -c1-16 "$O/pl2.export.sha256") unchanged: PASS"
pl_say "h7 BETA med gap at L=512, b0..b11: $(grep -E "^\[BETA L=512\] b[0-9]+ +h7 " "$O/kq-pl2.log" | grep -oE 'med gap [-+][0-9]+' | awk '{printf "%s ", $3}')"
pl_say "fuses (reported): dhmem $(g_fuse "$O/pl2.log" dhmem) d_qk $(g_fuse "$O/pl2.log" d_qk)"
pl_say "PHASELOCK_V2_DONE $(date -u +%FT%TZ)"
