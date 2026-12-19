#!/usr/bin/env bash
# Stage 2B Phase B: 2,000-step R3-H2-S3P recall validation (recall-interleaved-16-512)
# Compares R3-H2-S3P (2.0625 bpw Ham2 + S3 L=1, 80.37 MB) vs R2-P3P-L1-W64 (104.7 MB) & R1-TC-Base (104.5 MB)
set -euo pipefail
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W="$R/r4-main"
WL="$W/experiments/wick-logs"
O="$R/stage2b-export"
GATE_DIR="$O"
mkdir -p "$O"
GATE_LOG="$O/r3-h2-s3p-summary.log"
rm -f "$GATE_LOG"

. "$WL/gates/lib.sh"
GATE_W="$W"
GATE_TOKENIZER="$D/tokenizer.json"
GATE_CR="$WL/contract/contract-ref/target/release/contract-ref"
GATE_RP="$WL/recallprobe/target/release/recallprobe"
GATE_KQ="$WL/kqprobe/target/release/kqprobe"
T="$W/uor-r4-native/target/release/uor-r4-cuda-train"
CD="$D/clean_direct"
REC="$D/recall-interleaved-16-512"
TAIL_TOK="$R/p13-export/tail.tokens.u16"
TAIL_MSK="$R/p13-export/tail.mask.u8"

VBASE="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

nan_count() {
  grep -iEc '([= :,(])(nan|inf|-inf)([ ,;)\]]|$)' "$1" || true
}

HEAD_SHORT=$(git -C "$W" rev-parse --short=7 HEAD)
g_say "=== $(date -u +%FT%TZ) R3-H2-S3P Recall Validation start | head=$HEAD_SHORT"
[ "$HEAD_SHORT" = "7feed83" ] || g_stop "Expected HEAD=7feed83, got $HEAD_SHORT"
pgrep -x uor-r4-cuda-tra > /dev/null && g_stop "Another trainer is already running"

NAME="R3-H2-S3P"
LOG="$O/${NAME}.log"
OUT="$O/${NAME}.uor-lut"
rm -f "$LOG" "$OUT"

G_WATCH_SECS=30 g_train "$NAME" "$LOG" -- bash -c "cd '$O' && exec '$T' $VBASE --weight-code hopf2i-ham2 --s3-primary --s3-bandlimit 1 --tc-trunk --tokens-path '$REC/train.tokens.u16' --mask-path '$REC/train.mask.u8' --v10-run 's2b-R3-H2-S3P' --v10-data recall-interleaved-16-512 --out '$OUT'" || g_stop "arm $NAME failed"

grep -qE "^\[DONE TRAIN\] 2000 steps " "$LOG" || g_stop "missing DONE TRAIN 2000 steps"
nans=$(nan_count "$LOG")
[ "$nans" -eq 0 ] || g_stop "hit $nans NaN/Inf line(s)"
dh=$(g_fuse "$LOG" dhmem)
dv=$(g_fuse "$LOG" d_v)
dq=$(g_fuse "$LOG" d_qk)
dc=$(g_fuse "$LOG" d_carrier)
[ "$dh" -le 1000 ] || g_stop "hit dhmem=$dh (> 1000)"
par=$(g_parity "$LOG")
[ "$par" != "FAIL" ] || g_stop "parity check FAILED"
sha0=$(sha256sum "$OUT" | awk '{print $1}')
sz=$(stat -c %s "$OUT")
g_say "  TRAIN OK: bytes=$sz par=$par sha256=$sha0 NaN=0 fuses(dhmem=$dh,d_v=$dv,d_qk=$dq,d_carrier=$dc)"
g_say "  $(grep '^\[DONE TRAIN\]' "$LOG" | tail -1)"
g_say "  $(grep -E '^\[VAL +step= *2000/' "$LOG" | tail -1)"

g_recallprobe "$NAME" "$OUT" "$CD/train.tokens.u16" v11f || g_stop "recallprobe failed"
g_kqprobe "$NAME" "$OUT" "$CD/train.tokens.u16" v11f || g_stop "kqprobe failed"
g_contract_ref "$NAME" "$OUT" "$TAIL_TOK" "$TAIL_MSK" || g_stop "contract-ref failed"
g_contract "$NAME" "$OUT" "$O/cref-$NAME/greedy_log.json" || g_stop "WO-04 contract failed"
sha1=$(sha256sum "$OUT" | awk '{print $1}')
[ "$sha0" = "$sha1" ] || g_stop "SHA-256 drifted during probes/contract ($sha0 != $sha1)"
g_say "  INTEGRITY OK: sha256 unchanged ($sha1)"
g_say "=== $(date -u +%FT%TZ) R3_H2_S3P_DONE ==="
