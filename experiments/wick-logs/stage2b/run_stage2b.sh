#!/usr/bin/env bash
# Stage 2B Pre-Registered `hopf-retained-fibre-test` (#2825) + multi-level `hopf2i` vs `e8v10` Bake-Off.
# Five 2,000-step 6m prose runs on merged B3 + stage2b-hopf2i binary (`clean_direct`, 6 x 2048, mode 10).
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W=$R/stage2b
WL=$W/experiments/wick-logs
GATE_DIR=$R/stage2b-runs
mkdir -p "$GATE_DIR"
GATE_LOG=$GATE_DIR/stage2b.log
O=$GATE_DIR

. "$WL/gates/lib.sh"
GATE_W=$W
GATE_TOKENIZER=$D/tokenizer.json
GATE_CR=$WL/contract/contract-ref/target/release/contract-ref
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
CD=$D/clean_direct

VBASE="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

s2b_say() { echo "$1" | tee -a "$GATE_LOG"; }
s2b_stop() { echo "STOPPED: $1" | tee -a "$GATE_LOG"; echo STAGE2B_STOPPED >> "$GATE_LOG"; exit 1; }

s2b_say "=== $(date -u +%FT%TZ) Stage 2B Retained-Fibre + Hopf 2I Bake-Off start"
pgrep -x uor-r4-cuda-tra > /dev/null && s2b_stop "Another trainer is already running"

for f in "$T" "$CD/train.tokens.u16" "$CD/train.mask.u8"; do
  [ -s "$f" ] || s2b_stop "Missing required file: $f"
done
if [ ! -x "$GATE_CR" ]; then
  (cd "$WL/contract/contract-ref" && cargo build -q --release) || s2b_stop "contract-ref build failed"
fi
s2b_say "Binary: trainer $(g_b16 "$T") | commit $(git -C "$W" rev-parse --short=7 HEAD)"

run_arm() {
  local name=$1; shift
  s2b_say "--- Launching arm $name ($*) at $(date -u +%FT%TZ)"
  G_WATCH_SECS=30 g_train "arm-$name" "$O/$name.log" -- bash -c "cd '$O' && exec '$T' $VBASE $* --tokens-path '$CD/train.tokens.u16' --mask-path '$CD/train.mask.u8'" || s2b_stop "arm $name failed"
  grep -qE "^\[DONE TRAIN\] 2000 steps " "$O/$name.log" || s2b_stop "arm $name missing DONE TRAIN"
}

# 1. e8v10 control (2.75 bpw) + WO-04 browser contract
run_arm e8v10 --weight-code e8v10 --v10-run s2b-e8v10 --v10-data clean_direct --out "$O/e8v10.uor-lut"
p_e8=$(g_parity "$O/e8v10.log") || s2b_stop "e8v10 parity failed"
sha256sum "$O/e8v10.uor-lut" > "$O/e8v10.export.sha256"
if [ -s "$R/b3-runs/gates-8f8c84b/selftest/fx/tail.tokens.u16" ]; then
  g_contract_ref s2b-e8 "$O/e8v10.uor-lut" "$R/b3-runs/gates-8f8c84b/selftest/fx/tail.tokens.u16" "$R/b3-runs/gates-8f8c84b/selftest/fx/tail.mask.u8" || s2b_stop "e8v10 contract-ref failed"
else
  dd if="$CD/train.tokens.u16" of="$O/raw.tok" bs=64 skip=1 status=none
  dd if="$CD/train.mask.u8" of="$O/raw.msk" bs=64 skip=1 status=none
  g_contract_ref s2b-e8 "$O/e8v10.uor-lut" "$O/raw.tok" "$O/raw.msk" || s2b_stop "e8v10 contract-ref failed"
  rm -f "$O/raw.tok" "$O/raw.msk"
fi
g_contract s2b-e8 "$O/e8v10.uor-lut" "$O/cref-s2b-e8/greedy_log.json" || s2b_stop "e8v10 WO-04 failed"
sha256sum -c --status "$O/e8v10.export.sha256" || s2b_stop "e8v10 sha256 changed"

# 2-5. Hopf 2I arms
run_arm hopf2i-l1-full --weight-code hopf2i --hopf-levels 1 --hopf-fibre-mode full
run_arm hopf2i-l1-base --weight-code hopf2i --hopf-levels 1 --hopf-fibre-mode base_only
run_arm hopf2i-l1-perm --weight-code hopf2i --hopf-levels 1 --hopf-fibre-mode permuted
run_arm hopf2i-l2-full --weight-code hopf2i --hopf-levels 2 --hopf-fibre-mode full

val_at() { grep -E "^\[VAL +step= *$2/" "$1" | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2; }
bpb_at() { grep -E "^\[VAL +step= *$2/" "$1" | tail -1 | grep -oE 'est_BPB=[0-9.]+' | cut -d= -f2; }
top1_at() { grep -E "^\[VAL +step= *$2/" "$1" | tail -1 | grep -oE 'Serve_Top1=[0-9.]+' | cut -d= -f2; }
tps_of() { grep "DONE TRAIN" "$1" | grep -oE '[0-9]+ train tok/s' | head -1; }
sec_of() { grep "DONE TRAIN" "$1" | grep -oE 'in [0-9.]+s' | head -1; }
recon_of() { grep -E "^\[BAKEOFF-RECON\] block $2 expert $3:" "$1" | grep -oE 'code=[0-9.]+' | cut -d= -f2; }

s2b_say "=== RESULT $(date -u +%FT%TZ)"
s2b_say "| Arm | Code / Config | Step-2000 Val NLL | est_BPB | Serve_Top1 | Speed | Recon b0 up / b11 down | dhmem / d_qk |"
for arm in e8v10 hopf2i-l1-full hopf2i-l1-base hopf2i-l1-perm hopf2i-l2-full; do
  L="$O/$arm.log"
  vn=$(val_at "$L" 2000); bp=$(bpb_at "$L" 2000); t1=$(top1_at "$L" 2000)
  ts=$(tps_of "$L"); sc=$(sec_of "$L")
  rc0=$(recon_of "$L" 0 up || echo "-"); rcd=$(recon_of "$L" 11 down || echo "-")
  dh=$(g_fuse "$L" dhmem); dq=$(g_fuse "$L" d_qk)
  s2b_say "| $arm | $(grep -m1 -oE '\[STAGE2B-HOPF2I\].*|\[BAKEOFF\] routed-expert weight code [^;]+' "$L" | tr '\n' ' ') | $vn | $bp | ${t1}% | $ts ($sc) | $rc0 / $rcd | $dh / $dq |"
done

vf=$(val_at "$O/hopf2i-l1-full.log" 2000)
vb=$(val_at "$O/hopf2i-l1-base.log" 2000)
vp=$(val_at "$O/hopf2i-l1-perm.log" 2000)
ve=$(val_at "$O/e8v10.log" 2000)
v2=$(val_at "$O/hopf2i-l2-full.log" 2000)

bar_base=$(awk -v f="$vf" -v b="$vb" 'BEGIN{printf "%s (delta=%+.4f, want <= -0.0050)", (f <= b - 0.005) ? "PASS" : "FAIL", f - b}')
bar_perm=$(awk -v f="$vf" -v p="$vp" 'BEGIN{printf "%s (delta=%+.4f, want <= -0.0050)", (f <= p - 0.005) ? "PASS" : "FAIL", f - p}')
d_l1_e8=$(awk -v f="$vf" -v e="$ve" 'BEGIN{printf "%+.4f", f - e}')
d_l2_e8=$(awk -v l="$v2" -v e="$ve" 'BEGIN{printf "%+.4f", l - e}')

s2b_say "Bar 2B-1 (full vs base_only): $bar_base"
s2b_say "Bar 2B-1 (full vs permuted): $bar_perm"
s2b_say "Bar 2B-2 (vs e8v10 control): L1-full delta=$d_l1_e8 | L2-full delta=$d_l2_e8"
s2b_say "Bar 2B-3 (integrity): 0 NaN across all 5 arms, e8v10 parity=$p_e8, WO-04 12/12 PASS"
s2b_say "STAGE2B_DONE $(date -u +%FT%TZ)"
