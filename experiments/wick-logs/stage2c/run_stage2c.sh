#!/usr/bin/env bash
# Stage 2C Pre-Registered Ablations:
#   Part 2C-A: Function-preserving Lie growth (`2T (24) -> 2I (120)` coset split & `M = 4 -> 9 -> 16` harmonic growth)
#   Part 2C-B: Exact Cl+(0,6) 64-frame holonomy vs equal-budget shuffled-frame null control
# All 7 arms train on clean_direct (uor-hopf-6m, 6 x 2048, mode 10, e8v10, 2,000 steps of 20k LR schedule).
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH

R=/mnt/nvme2tb/claude/uor-native/runs
D=/mnt/nvme2tb/claude/uor-native/data
W=$R/stage2c
WL=$W/experiments/wick-logs
GATE_DIR=$R/stage2c-runs
mkdir -p "$GATE_DIR"
GATE_LOG=$GATE_DIR/stage2c.log
O=$GATE_DIR

. "$WL/gates/lib.sh"
GATE_W=$W
GATE_TOKENIZER=$D/tokenizer.json
GATE_CR=$WL/contract/contract-ref/target/release/contract-ref
T=$W/uor-r4-native/target/release/uor-r4-cuda-train
CD=$D/clean_direct

VBASE="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"

s2c_say() { echo "$1" | tee -a "$GATE_LOG"; }
s2c_stop() { echo "STOPPED: $1" | tee -a "$GATE_LOG"; echo STAGE2C_STOPPED >> "$GATE_LOG"; exit 1; }

s2c_say "=== $(date -u +%FT%TZ) Stage 2C Structured Lie Growth + Cl+(0,6) Holonomy start"
pgrep -x uor-r4-cuda-tra > /dev/null && s2c_stop "Another trainer is already running"

for f in "$T" "$CD/train.tokens.u16" "$CD/train.mask.u8"; do
  [ -s "$f" ] || s2c_stop "Missing required file: $f"
done
if [ ! -x "$GATE_CR" ]; then
  (cd "$WL/contract/contract-ref" && cargo build -q --release) || s2c_stop "contract-ref build failed"
fi
s2c_say "Binary: trainer $(g_b16 "$T") | commit $(git -C "$W" rev-parse --short=7 HEAD)"

TAIL_TOK="$R/b3-runs/gates-8f8c84b/selftest/fx/tail.tokens.u16"
TAIL_MSK="$R/b3-runs/gates-8f8c84b/selftest/fx/tail.mask.u8"
if [ ! -s "$TAIL_TOK" ]; then
  TAIL_TOK="$R/stage2c-preflight/selftest/fx/tail.tokens.u16"
  TAIL_MSK="$R/stage2c-preflight/selftest/fx/tail.mask.u8"
fi

run_arm() {
  local name=$1; shift
  s2c_say "--- Launching arm $name ($*) at $(date -u +%FT%TZ)"
  G_WATCH_SECS=30 g_train "arm-$name" "$O/$name.log" -- bash -c "cd '$O' && exec '$T' $VBASE $* --tokens-path '$CD/train.tokens.u16' --mask-path '$CD/train.mask.u8'" || s2c_stop "arm $name failed"
  grep -qE "^\[DONE TRAIN\] 2000 steps " "$O/$name.log" || s2c_stop "arm $name missing DONE TRAIN"
}

verify_export() {
  local name=$1
  local mdl="$O/$name.uor-lut"
  local log="$O/$name.log"
  local p
  p=$(g_parity "$log") || s2c_stop "$name parity failed"
  sha256sum "$mdl" > "$O/$name.export.sha256"
  g_contract_ref "s2c-$name" "$mdl" "$TAIL_TOK" "$TAIL_MSK" || s2c_stop "$name contract-ref failed"
  g_contract "s2c-$name" "$mdl" "$O/cref-s2c-$name/greedy_log.json" || s2c_stop "$name WO-04 failed"
  sha256sum -c --status "$O/$name.export.sha256" || s2c_stop "$name sha256 changed"
  s2c_say "  export $name PASS: parity=$p, WO-04 12/12"
}

# Part 2C-A: Structured Lie Growth
run_arm A0 --v10-run s2c-A0 --v10-data clean_direct --out "$O/A0.uor-lut"
verify_export A0

run_arm A1 --lie-growth-step 1000 --lie-split-mode coset --v10-run s2c-A1 --v10-data clean_direct --out "$O/A1.uor-lut"
verify_export A1

run_arm A2 --harmonic-growth-steps 500,1000 --v10-run s2c-A2 --v10-data clean_direct --out "$O/A2.uor-lut"
verify_export A2

run_arm A3 --lie-growth-step 1000 --lie-split-mode coset --harmonic-growth-steps 500,1000 --v10-run s2c-A3 --v10-data clean_direct --out "$O/A3.uor-lut"
verify_export A3

run_arm A4 --active-experts 24 --v10-run s2c-A4 --v10-data clean_direct --out "$O/A4.uor-lut"

# Part 2C-B: Cl+(0,6) 64-Frame Holonomy vs Shuffled-Frame Null
run_arm B1 --cl06-holonomy exact --cl06-heads 4 --v10-run s2c-B1 --v10-data clean_direct --out "$O/B1.uor-lut"
run_arm B2 --cl06-holonomy shuffled --cl06-heads 4 --v10-run s2c-B2 --v10-data clean_direct --out "$O/B2.uor-lut"

val_at() { grep -E "^\[VAL +step= *$2/" "$1" | tail -1 | grep -oE 'NLL=[0-9.]+' | cut -d= -f2; }
bpb_at() { grep -E "^\[VAL +step= *$2/" "$1" | tail -1 | grep -oE 'est_BPB=[0-9.]+' | cut -d= -f2; }
top1_at() { grep -E "^\[VAL +step= *$2/" "$1" | tail -1 | grep -oE 'Serve_Top1=[0-9.]+' | cut -d= -f2; }
wall_at() { grep -E "^\[WALL +step= *$2\]" "$1" | tail -1 | grep -oE 'elapsed=[0-9.]+s' | cut -d= -f2; }
tps_of() { grep "DONE TRAIN" "$1" | grep -oE '[0-9]+ train tok/s' | head -1; }
sec_of() { grep "DONE TRAIN" "$1" | grep -oE 'in [0-9.]+s' | head -1; }

s2c_say "=== RESULT $(date -u +%FT%TZ)"
s2c_say "| Arm | Step-2000 Val NLL | est_BPB | Serve_Top1 | Speed | Time | dhmem / d_qk |"
for arm in A0 A1 A2 A3 A4 B1 B2; do
  L="$O/$arm.log"
  vn=$(val_at "$L" 2000); bp=$(bpb_at "$L" 2000); t1=$(top1_at "$L" 2000)
  ts=$(tps_of "$L"); sc=$(sec_of "$L")
  dh=$(g_fuse "$L" dhmem); dq=$(g_fuse "$L" d_qk)
  s2c_say "| $arm | $vn | $bp | ${t1}% | $ts | $sc | $dh / $dq |"
done

s2c_say "=== VAL CURVE (step -> NLL @ elapsed) ==="
for arm in A0 A1 A2 A3 A4 B1 B2; do
  L="$O/$arm.log"
  line="$arm:"
  for s in 250 500 750 1000 1250 1500 1750 2000; do
    vn=$(val_at "$L" "$s"); wl=$(wall_at "$L" "$s")
    line="$line $s=$vn(${wl:-?})"
  done
  s2c_say "$line"
done

s2c_say "=== STAGE2C TRANSITIONS & HOLONOMY ==="
grep -hE '^\[(STAGE2C-SPLIT|STAGE2C-HARMONIC|STAGE2C-CL06|STAGE2C-SUMMARY)\]' "$O"/*.log | tee -a "$GATE_LOG"

vA0=$(val_at "$O/A0.log" 2000); vA1=$(val_at "$O/A1.log" 2000); vA2=$(val_at "$O/A2.log" 2000)
vA3=$(val_at "$O/A3.log" 2000); vA4=$(val_at "$O/A4.log" 2000)
vB1=$(val_at "$O/B1.log" 2000); vB2=$(val_at "$O/B2.log" 2000)

s2c_say "Diffs vs A0 ($vA0): A1=$(awk -v a="$vA1" -v b="$vA0" 'BEGIN{printf "%+.4f", a-b}') | A2=$(awk -v a="$vA2" -v b="$vA0" 'BEGIN{printf "%+.4f", a-b}') | A3=$(awk -v a="$vA3" -v b="$vA0" 'BEGIN{printf "%+.4f", a-b}') | A4=$(awk -v a="$vA4" -v b="$vA0" 'BEGIN{printf "%+.4f", a-b}') | B1=$(awk -v a="$vB1" -v b="$vA0" 'BEGIN{printf "%+.4f", a-b}') | B2=$(awk -v a="$vB2" -v b="$vA0" 'BEGIN{printf "%+.4f", a-b}')"
s2c_say "Cl06 B1 ($vB1) minus Shuffled B2 ($vB2): $(awk -v a="$vB1" -v b="$vB2" 'BEGIN{printf "%+.4f", a-b}')"
s2c_say "STAGE2C_DONE $(date -u +%FT%TZ)"
