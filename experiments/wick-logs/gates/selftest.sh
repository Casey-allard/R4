#!/usr/bin/env bash
# Self-test of gates/lib.sh on wick: every check runs on a known-good input (must pass) and on planted-bad inputs (must fail).
# Usage: selftest.sh OUTDIR. Fixtures: main's legacy smoke references (rotor-runs/g0ref), V11-F's stamped checkpoint and a
# 0-step resume of it (resume-runs/r1-zero), V11-F's data tail for the browser contract. Prints SELFTEST_PASS or SELFTEST_FAIL.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data
GATE_DIR=$1; mkdir -p "$GATE_DIR"; GATE_LOG=$GATE_DIR/selftest.log; : > "$GATE_LOG"
. "$(dirname "$0")/lib.sh"
GATE_W=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); GATE_TOKENIZER=$D/tokenizer.json
GATE_CR=$GATE_W/experiments/wick-logs/contract/contract-ref/target/release/contract-ref
GATE_RP=$GATE_W/experiments/wick-logs/recallprobe/target/release/recallprobe; GATE_KQ=$GATE_W/experiments/wick-logs/kqprobe/target/release/kqprobe
X=$GATE_DIR/fx; rm -rf "$X"; mkdir -p "$X"; bad=0
expect() { # pass|fail DESC CMD...
  local want=$1 d=$2 got; shift 2
  if "$@" > "$X/last.out" 2>&1; then got=pass; else got=fail; fi
  if [ "$got" = "$want" ]; then echo "ok   $want  $d" | tee -a "$GATE_LOG"; else echo "BAD  wanted $want, got $got: $d | $(tail -c 300 "$X/last.out" | tr '\n' ' ')" | tee -a "$GATE_LOG"; bad=$((bad + 1)); fi
}
flip() { # FILE OFFSET DELTA -> a copy with one byte changed by DELTA (mod 256)
  local o; o=$(od -An -t u1 -j "$2" -N 1 "$1" | tr -d ' ')
  printf "$(printf '\\%03o' $(( (o + $3) & 255 )))" | dd of="$1" bs=1 seek="$2" conv=notrunc status=none
}

echo "=== $(date -u +%FT%TZ) gates selftest, lib $(g_b16 "$(dirname "$0")/lib.sh")" | tee -a "$GATE_LOG"
# g_smoke_check on main's plain smoke reference
RL=$R/rotor-runs/g0ref/plain-8a470c28c5e1a58b.log; RF=$R/rotor-runs/g0ref/plain-8a470c28c5e1a58b.uor-lut
cp "$RF" "$X/s.uor-lut"; cp "$RL" "$X/s.log"
expect pass "smoke: the reference itself" g_smoke_check t "$X/s.log" "$X/s.uor-lut" "$RL" "$RF"
cp "$RF" "$X/s1.uor-lut"; flip "$X/s1.uor-lut" 4000 1
expect pass "smoke: 1 body byte +1 (G0 rule allows <= 2)" g_smoke_check t "$X/s.log" "$X/s1.uor-lut" "$RL" "$RF"
cp "$RF" "$X/s2.uor-lut"; flip "$X/s2.uor-lut" 4000 3
expect fail "smoke: 1 body byte +3" g_smoke_check t "$X/s.log" "$X/s2.uor-lut" "$RL" "$RF"
cp "$RF" "$X/s3.uor-lut"; flip "$X/s3.uor-lut" 60 1
expect fail "smoke: 1 header byte +1" g_smoke_check t "$X/s.log" "$X/s3.uor-lut" "$RL" "$RF"
cp "$RF" "$X/s4.uor-lut"; flip "$X/s4.uor-lut" 4000 1; flip "$X/s4.uor-lut" 5000 1
expect fail "smoke: 2 body bytes +1" g_smoke_check t "$X/s.log" "$X/s4.uor-lut" "$RL" "$RF"
sed -E '/DONE TRAIN/ s/(val NLL [0-9.]+ -> [0-9]\.)[0-9]/\19/' "$RL" > "$X/s5.log"
expect fail "smoke: post-training val NLL changed in the log" g_smoke_check t "$X/s5.log" "$X/s.uor-lut" "$RL" "$RF"
grep -v BIT-EXACT "$RL" > "$X/s6.log"
expect fail "smoke: no BIT-EXACT line" g_smoke_check t "$X/s6.log" "$X/s.uor-lut" "$RL" "$RF"
expect fail "legacy smokes: a trainer that always fails" g_legacy_smokes /bin/false "$X" "$R/rotor-runs/g0ref"
# A fake trainer that exits 0 and writes main's plain smoke log and file with one body byte off by 3: every smoke must fail.
printf '#!/usr/bin/env bash\nout=""; while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done\ncp %s "$out"; o=$(od -An -t u1 -j 4000 -N 1 "$out" | tr -d " ")\nprintf "$(printf "\\\\%%03o" $(( (o + 3) & 255 )))" | dd of="$out" bs=1 seek=4000 conv=notrunc status=none; cat %s\n' "$RF" "$RL" > "$X/faketrainer"; chmod +x "$X/faketrainer"
expect fail "legacy smokes: a trainer whose files differ by 3 in one byte" g_legacy_smokes "$X/faketrainer" "$X" "$R/rotor-runs/g0ref"
cp "$RF" "$X/s7.uor-lut"; chmod 000 "$X/s7.uor-lut"
expect fail "smoke: an unreadable file (cmp error)" g_smoke_check t "$X/s.log" "$X/s.uor-lut" "$RL" "$X/s7.uor-lut"
chmod 644 "$X/s7.uor-lut"

# g_isnan / g_train
printf '[VAL step= 250] NLL=2.1 | BPT=3\n' > "$X/n1.log"; printf '[VAL step= 250] NLL=nan | BPT=nan\n' > "$X/n2.log"
printf '[P0 step=1] grad_norm mean=inf max=inf\n' > "$X/n3.log"
expect fail "isnan: finite log" g_isnan "$X/n1.log"
expect pass "isnan: NaN val NLL" g_isnan "$X/n2.log"
expect pass "isnan: infinite grad_norm" g_isnan "$X/n3.log"
expect pass "train: a command that ends with exit 0" env G_WATCH_SECS=1 bash -c ". $(dirname "$0")/lib.sh; g_train ok $X/t1.log -- bash -c 'echo [VAL step= 10] NLL=2.0; sleep 2'"
expect fail "train: a command that exits 3" env G_WATCH_SECS=1 bash -c ". $(dirname "$0")/lib.sh; g_train e3 $X/t2.log -- bash -c 'exit 3'"
t0=$(date +%s)
expect fail "train: NaN mid-run is caught and the command stopped" env G_WATCH_SECS=1 bash -c ". $(dirname "$0")/lib.sh; g_train nan $X/t3.log -- bash -c 'echo [VAL step= 10] NLL=2.0; sleep 2; echo [VAL step= 20] NLL=nan; sleep 120'"
expect pass "train: the NaN stop took under 20 s, not the command's 120 s" test $(( $(date +%s) - t0 )) -lt 20

# g_parity / g_fuse
P='[V10-EXPORT] x | 1 bytes | steps=1 | GPU==CPU parity=0x00000000000000aa | disk reload parity=0x00000000000000aa | overflow_groups=0'
echo "$P" > "$X/p1.log"; echo "${P/disk reload parity=0x00000000000000aa/disk reload parity=0x00000000000000ab}" > "$X/p2.log"
{ echo "$P"; echo "V10 DISK RELOAD PARITY MISMATCH: disk=0x1 vs gpu=0x2"; } > "$X/p3.log"; echo "[DONE TRAIN] 0 steps" > "$X/p4.log"
expect pass "parity: GPU == disk" g_parity "$X/p1.log"
expect fail "parity: GPU != disk" g_parity "$X/p2.log"
expect fail "parity: a mismatch line in the log" g_parity "$X/p3.log"
expect fail "parity: no export line" g_parity "$X/p4.log"
printf '[FUSE] fuse hits this step: dhmem=3 d_qk=4\n[FUSE] fuse hits this step: dhmem=5 d_qk=0\n' > "$X/f.log"
expect pass "fuse: dhmem sums to 8" test "$(g_fuse "$X/f.log" dhmem)" = 8
expect fail "fuse: d_qk does not sum to 8" test "$(g_fuse "$X/f.log" d_qk)" = 8

# g_v10_weights_equal on V11-F and its 0-step resume
A=$R/memmode-runs/e-f10k.stamped.uor-lut; B=$R/resume-runs/r1-zero.uor-lut
expect pass "v10 weights: V11-F vs its 0-step resume (manifests differ)" g_v10_weights_equal "$A" "$B"
cp "$B" "$X/w1.uor-lut"; flip "$X/w1.uor-lut" $(( $(stat -c %s "$B") - 4096 )) 1
expect fail "v10 weights: one byte of the last expert section" g_v10_weights_equal "$A" "$X/w1.uor-lut"
cp "$B" "$X/w2.uor-lut"; flip "$X/w2.uor-lut" 48 1
expect fail "v10 weights: one byte of the stored parity" g_v10_weights_equal "$A" "$X/w2.uor-lut"
head -c $(( $(stat -c %s "$B") - 64 )) "$B" > "$X/w3.uor-lut"
expect fail "v10 weights: a truncated file" g_v10_weights_equal "$A" "$X/w3.uor-lut"
cp "$B" "$X/w4.uor-lut"; flip "$X/w4.uor-lut" 91 255
expect fail "v10 weights: a corrupt manifest length (byte 91) cannot hide the file" g_v10_weights_equal "$A" "$X/w4.uor-lut"
cp "$B" "$X/w5.uor-lut"; flip "$X/w5.uor-lut" 100 1
expect fail "v10 weights: one header byte in 92..127" g_v10_weights_equal "$A" "$X/w5.uor-lut"
ML=$(od -An -t u4 -j 88 -N 4 "$A" | tr -d " "); cp "$B" "$X/w6.uor-lut"; flip "$X/w6.uor-lut" $((128 + ML)) 1
expect fail "v10 weights: the first byte past the larger manifest" g_v10_weights_equal "$A" "$X/w6.uor-lut"
rm -f "$X"/w*.uor-lut

# g_probe_ok
printf 'x\n[KQPROBE L=16] self-check: rebuilt hmem / last-block k,q mismatches = 0 (must be 0)\nexit=0\n' > "$X/q1.log"
sed 's/= 0 (must/= 3 (must/' "$X/q1.log" > "$X/q2.log"; sed 's/exit=0/exit=1/' "$X/q1.log" > "$X/q3.log"; grep -v self-check "$X/q1.log" > "$X/q4.log"
printf '[RECALLPROBE] self-check: recomputed argmax != forward pred on 0 runs (must be 0)\nexit=0\n' > "$X/q5.log"
expect pass "probe: self-check 0 and exit 0" g_probe_ok "$X/q1.log"
expect pass "probe: recallprobe self-check format" g_probe_ok "$X/q5.log"
expect fail "probe: self-check 3" g_probe_ok "$X/q2.log"
expect fail "probe: exit 1" g_probe_ok "$X/q3.log"
expect fail "probe: no self-check line" g_probe_ok "$X/q4.log"

# g_contract / g_contract_planted on V11-F (the WO-04 browser contract)
T0=$X/tail.tokens.u16; M0=$X/tail.mask.u8
dd if=$D/recall-interleaved-16-512/train.tokens.u16 of="$T0" bs=1M iflag=count_bytes count=$((2 * 200000)) status=none
dd if=$D/recall-interleaved-16-512/train.mask.u8 of="$M0" bs=1M iflag=count_bytes count=200000 status=none
expect pass "contract-ref: greedy reference for V11-F" g_contract_ref st "$A" "$T0" "$M0"
expect pass "contract: V11-F passes WO-04 with 0 skipped" g_contract st "$A" "$GATE_DIR/cref-st/greedy_log.json"
expect pass "contract: both planted defects caught" g_contract_planted st "$A" "$GATE_DIR/cref-st/greedy_log.json"
cp "$A" "$X/c1.uor-lut"; flip "$X/c1.uor-lut" 48 1
expect fail "contract: a flipped parity byte fails" g_contract st-flip "$X/c1.uor-lut" "$GATE_DIR/cref-st/greedy_log.json"
grep -v expectedTokenIds "$GATE_DIR/cref-st/greedy_log.json" > "$X/nogreedy.json"
expect fail "contract planted: a greedy reference without expectedTokenIds (defect b cannot be planted)" g_contract_planted st-noid "$A" "$X/nogreedy.json"
expect fail "contract-ref: a missing model" g_contract_ref st-missing "$X/none.uor-lut" "$T0" "$M0"
rm -f "$X/c1.uor-lut"

if [ $bad = 0 ]; then echo "SELFTEST_PASS $(date -u +%FT%TZ)" | tee -a "$GATE_LOG"; else echo "SELFTEST_FAIL $bad case(s)" | tee -a "$GATE_LOG"; exit 1; fi
