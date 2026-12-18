#!/usr/bin/env bash
# Option 1: Pure-Batch Interleaved Curriculum on merged B2 (561beeb) on wick.
# Zero trainer or CUDA kernel changes. Eliminates both resume shock and the 243:1
# masked-target / inv_tok_arg gradient dilution from MixCur 90/10 & Stage 1.5 Two-Stage.
#
# Pre-registered bars (PR #25 bars at matched 10k-prose equivalent):
#   Bar 1  Prose: step-12500 val NLL <= 2.7498 + 0.015 = 2.7648 (held-out clean_direct 2M val)
#   Bar 2a Recall (recallprobe 128 trials): M-alt >= +85 / +85 / +85 / +70 / +35 at L = 16 / 64 / 128 / 256 / 512
#   Bar 2b Recall vs prose-only P: M-alt(PB) - M-alt(P) >= +30 at every L
#   Bar 3  Integrity: 0 NaN/Inf, GPU==CPU==disk parity, probe self-checks 0, WO-04 12/12 (0 skipped),
#          export SHA-256 unchanged across browser contract.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W=$R/r4-main
WL=$W/experiments/wick-logs
MW=$R/mixcur/experiments/wick-logs
GATE_DIR=$R/stage15-purebatch-runs
mkdir -p "$GATE_DIR"
GATE_LOG=$GATE_DIR/purebatch.log
O=$GATE_DIR

. "$WL/gates/lib.sh"
GATE_W=$W
GATE_TOKENIZER=$D/tokenizer.json
GATE_CR=$WL/contract/contract-ref/target/release/contract-ref

T=$W/uor-r4-native/target/release/uor-r4-cuda-train
RG=$MW/recallgen/target/release/recallgen
RP=$MW/recallprobe/target/release/recallprobe
KQ=$MW/kqprobe/target/release/kqprobe
PP=$R/mixcur-runs/probe-e-p.log
CD=$D/clean_direct
TO=$D/clean_direct_trainonly
RC66=$D/recall-interleaved-16-512-66m-trainonly
PB=$D/mixcur-purebatch-200
LS=16,64,128,256,512

V="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 25000 --stop-at-step 12500 --eval-every 250 --save-at 5000,10000,11750 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

pb_say() { echo "$1" | tee -a "$GATE_LOG"; }
pb_stop() { echo "STOPPED: $1" | tee -a "$GATE_LOG"; echo PUREBATCH_STOPPED >> "$GATE_LOG"; exit 1; }

pb_say "=== $(date -u +%FT%TZ) Stage 1.5 Pure-Batch Curriculum start"
pgrep -x uor-r4-cuda-tra > /dev/null && pb_stop "Another trainer is already running"

(cd "$W/uor-r4-native" && CARGO_TARGET_DIR="$W/uor-r4-native/target" cargo build -q --release -p uor-r4-cuda-train) > "$O/build.log" 2>&1 || pb_stop "Build trainer"
(cd "$WL/contract/contract-ref" && cargo build -q --release) >> "$O/build.log" 2>&1 || pb_stop "Build contract-ref"
for f in "$T" "$RG" "$RP" "$KQ" "$GATE_CR" "$PP" "$CD/train.tokens.u16" "$TO/train.tokens.u16"; do
  [ -s "$f" ] || pb_stop "Missing required file: $f"
done

if [ ! -s "$RC66/train.tokens.u16" ] || [ ! -s "$RC66/train.mask.u8" ]; then
  pb_say "Generating 66M train-only recall stream..."
  mkdir -p "$RC66"
  "$RG" --interleave "$TO/train.tokens.u16" "$RC66" 66000000 "$LS" 40 1 > "$O/recallgen66.log" 2>&1 || pb_stop "recallgen 66M"
  grep -q "episodes_verified=" "$O/recallgen66.log" || pb_stop "recallgen verify line missing"
fi
pb_say "recall stream ready: $(cat "$O/recallgen66.log" 2>/dev/null || ls -lh "$RC66/train.tokens.u16")"

if [ ! -s "$PB/train.tokens.u16" ] || [ ! -s "$PB/train.mask.u8" ]; then
  pb_say "Building pure-batch 200-step dataset ($PB)..."
  python3 "$R/stage15-purebatch/build_purebatch.py" \
    --prose-tokens "$CD/train.tokens.u16" \
    --prose-mask "$CD/train.mask.u8" \
    --recall-dir "$RC66" \
    --out-dir "$PB" \
    --sim-steps 12500 > "$O/build_purebatch.log" 2>&1 || pb_stop "build_purebatch failed: $(tail -5 "$O/build_purebatch.log")"
fi
grep -q "checks: PASS (a)-(d)" "$PB/manifest.txt" || pb_stop "purebatch manifest missing PASS"
pb_say "Dataset: $(cat "$PB/manifest.txt")"
pb_say "Binaries: trainer $(g_b16 "$T") | recallprobe $(g_b16 "$RP") | kqprobe $(g_b16 "$KQ")"

# Train from scratch on B2 binary (no --resume)
G_WATCH_SECS=30 g_train pb "$O/pb.log" -- bash -c "cd '$O' && exec '$T' $V --tokens-path '$PB/train.tokens.u16' --mask-path '$PB/train.mask.u8' --v10-run v11f-purebatch --v10-data mixcur-purebatch-200 --out '$O/pb.uor-lut'" || pb_stop "train failed"

grep -qE "^\[DONE TRAIN\] 12500 steps " "$O/pb.log" || pb_stop "DONE TRAIN line missing: $(grep 'DONE TRAIN' "$O/pb.log" | cut -c1-120)"
p=$(g_parity "$O/pb.log") || pb_stop "parity check failed"
sha256sum "$O/pb.uor-lut" > "$O/pb.export.sha256"
pb_say "Train pass: parity $p | $(grep 'DONE TRAIN' "$O/pb.log" | cut -c1-200)"

# Probes on final step-12500 export
( sha256sum "$O/pb.uor-lut"; "$RP" "$O/pb.uor-lut" "$CD/train.tokens.u16" 128 16 "$LS" --mem-mode v11f; echo "exit=$?" ) > "$O/probe-pb.log" 2>&1
( sha256sum "$O/pb.uor-lut"; "$KQ" "$O/pb.uor-lut" "$CD/train.tokens.u16" 128 16 "$LS" --mem-mode v11f; echo "exit=$?" ) > "$O/kq-pb.log" 2>&1
grep -q "forward pred on 0 runs" "$O/probe-pb.log" || pb_stop "recallprobe self-check failed"
[ "$(grep -c 'mismatches = 0 ' "$O/kq-pb.log")" = 5 ] || pb_stop "kqprobe self-check failed"
[ "$(grep -c '^exit=0' "$O/probe-pb.log")$(grep -c '^exit=0' "$O/kq-pb.log")" = 11 ] || pb_stop "probe exit nonzero"

# Optional probes on intermediate save points (11750 = pure-recall phase end)
for sstep in 5000 10000 11750; do
  sfile="$O/pb.step${sstep}.uor-lut"
  if [ -s "$sfile" ]; then
    ( sha256sum "$sfile"; "$RP" "$sfile" "$CD/train.tokens.u16" 128 16 "$LS" --mem-mode v11f; echo "exit=$?" ) > "$O/probe-pb-s${sstep}.log" 2>&1
  fi
done

sha256sum -c --status "$O/pb.export.sha256" || pb_stop "export changed before contract"
g_contract_ref pb "$O/pb.uor-lut" "$PB/train.tokens.u16" "$PB/train.mask.u8" || pb_stop "contract-ref failed"
g_contract pb "$O/pb.uor-lut" "$O/cref-pb/greedy_log.json" || pb_stop "WO-04 browser contract failed"
sha256sum -c --status "$O/pb.export.sha256" || pb_stop "export changed during contract"

val() { grep -E "^\[VAL +step= *$1(/|\])" "$O/pb.log" | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2; }
rec() { grep -E "^\[RECALL L= *$2\]" "$1" | sed -E 's/.*M= *([0-9.]+) M0\(no mem\)= *([0-9.]+) alt\(v unseen\)= *([0-9.]+) .*/\1 \2 \3/'; }
malt() { rec "$1" "$2" | awk '{printf "%.1f", $1 - $3}'; }

V125=$(val 12500); [ -n "$V125" ] || pb_stop "step-12500 val missing"
b1=$(awk -v v="$V125" 'BEGIN{print (v <= 2.7648) ? "PASS" : "FAIL"}')
pb_say "=== RESULT $(date -u +%FT%TZ)"
pb_say "bar 1 prose: step-12500 val $V125 vs bar 2.7648 (P@10000 2.7498 + 0.015): $b1"
pb_say "val trajectory: $(for s in 0 2500 5000 7500 10000 11750 12500; do printf '%s:%s ' "$s" "$(val "$s")"; done)"
pb_say "| L | PB: M / M0 / alt / M-alt | P M-alt | V11-F M-alt | 2a bar | 2a | 2b (>= +30 over P) |"
b2a=PASS; b2b=PASS; i=0
for L in 16 64 128 256 512; do
  i=$((i + 1))
  case $L in 256) th=70;; 512) th=35;; *) th=85;; esac
  vf=$(echo "95.3 94.5 93.0 78.9 44.5" | cut -d' ' -f$i)
  read -r m1 m2 m3 <<< "$(rec "$O/probe-pb.log" "$L")"
  [ -n "$m3" ] || pb_stop "recall line L=$L missing"
  a=$(malt "$O/probe-pb.log" "$L")
  ap=$(malt "$PP" "$L")
  d=$(awk -v a="$a" -v b="$ap" 'BEGIN{printf "%+.1f", a - b}')
  r2a=$(awk -v a="$a" -v t="$th" 'BEGIN{print (a >= t) ? "PASS" : "FAIL"}')
  r2b=$(awk -v d="$d" 'BEGIN{print (d >= 30) ? "PASS" : "FAIL"}')
  [ "$r2a" = PASS ] || b2a=FAIL
  [ "$r2b" = PASS ] || b2b=FAIL
  pb_say "| $L | $m1 / $m2 / $m3 / $a | $ap | +$vf | >= +$th | $r2a | $d $r2b |"
done
if [ -s "$O/probe-pb-s11750.log" ]; then
  pb_say "step-11750 (pure-recall end) M-alt: $(for L in 16 64 128 256 512; do printf 'L%s:%s ' "$L" "$(malt "$O/probe-pb-s11750.log" "$L")"; done)"
fi
pb_say "bar 2a: $b2a | bar 2b: $b2b"
pb_say "bar 3: no NaN, parity $p, probe self-checks 0, WO-04 contract pass, sha256 $(cut -c1-16 "$O/pb.export.sha256") unchanged: PASS"
pb_say "h7 BETA med gap at L=512, b0..b11: $(grep -E "^\[BETA L=512\] b[0-9]+ +h7 " "$O/kq-pb.log" | grep -oE 'med gap [-+][0-9]+' | awk '{printf "%s ", $3}')"
pb_say "fuses (reported): dhmem $(g_fuse "$O/pb.log" dhmem) d_qk $(g_fuse "$O/pb.log" d_qk)"
pb_say "PUREBATCH_DONE $(date -u +%FT%TZ)"
