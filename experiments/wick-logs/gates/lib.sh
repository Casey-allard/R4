#!/usr/bin/env bash
# Shared gate library for trainer PRs on wick (Studio ruling 17 Dec: one tested runner instead of one-off scripts).
# Source it, then set GATE_LOG (the unit's log). Every check returns 0 on pass and 1 on fail and prints one verdict line;
# the caller decides to stop with g_stop. selftest.sh runs every check on a known-good and a planted-bad input.
#
#   g_say MSG | g_stop MSG              log a line / log STOPPED and exit 1
#   g_b16 FILE                          first 16 hex of sha256
#   g_smoke_check NAME LOG FILE REFLOG REFFILE
#                                       legacy smoke vs main's reference (G0 rule, G0-STOP2.md): exit line BIT-EXACT, parity checksum,
#                                       train NLL start/end and post-training val NLL equal; same size, bytes 0..127 equal; the rest equal
#                                       or 1 byte differing by at most 2
#   g_legacy_smokes TRAINER OUTDIR REFDIR
#                                       runs the 13 mode smokes (plain .. v11f) and g_smoke_check on each; returns 1 if any fails
#   g_isnan LOG                         0 when the log shows a NaN or infinite loss or gradient
#   g_train NAME LOG -- CMD...          runs CMD (stdout+stderr to LOG) and kills only its own pid on NaN; returns CMD's status, or 1 on NaN
#   g_parity LOG                        last [V10-EXPORT]: GPU==CPU parity equals disk reload parity, no failure line; prints the parity
#   g_fuse LOG KEY                      sum of KEY=N over "fuse hits this step" lines
#   g_v10_weights_equal A B             two v10 files are equal outside the manifest (bytes 128..128+manifest) and its length (88..91)
#   g_contract NAME MODEL GREEDY        WO-04 browser contract (node) on MODEL with a greedy reference JSON; log $GATE_DIR/contract-NAME.log
#   g_contract_ref NAME MODEL TOK MASK  contract-ref greedy reference from a headerless token/mask tail -> $GATE_DIR/cref-NAME/greedy_log.json
#   g_contract_planted NAME MODEL GREEDY
#                                       the contract must fail on (a) a flipped bit of the stored parity (byte 48) and (b) the first
#                                       expected token id raised by 1; returns 1 if either is not caught
#   g_recallprobe NAME MODEL TOKENS MODE / g_kqprobe ...
#                                       probes at L = 16..512 (128 trials) -> $GATE_DIR/probe-NAME.log / kq-NAME.log; pass = exit 0 and
#                                       every self-check line reports 0
# Needs: GATE_LOG, GATE_DIR; for the contract and probes also GATE_W (repo worktree), GATE_TOKENIZER, GATE_CR (contract-ref),
# GATE_RP (recallprobe), GATE_KQ (kqprobe).

g_say() { echo "$1" | tee -a "${GATE_LOG:-/dev/null}"; }
g_stop() { echo "STOPPED: $1" | tee -a "${GATE_LOG:-/dev/null}"; echo GATES_STOPPED >> "${GATE_LOG:-/dev/null}"; exit 1; }
g_b16() { sha256sum "$1" 2>/dev/null | cut -c1-16; }

g_key() {
  echo "$(grep -m1 -o BIT-EXACT "$1") $(grep -m1 -oE 'checksum=0x[0-9a-f]+' "$1") $(grep 'DONE TRAIN' "$1" | grep -oE 'train NLL [0-9.]+ -> [0-9.]+') val-after $(grep 'DONE TRAIN' "$1" | grep -oE 'val NLL [0-9.]+ -> [0-9.]+' | sed 's/.*-> //')"
}

g_smoke_check() { # NAME LOG FILE REFLOG REFFILE
  local n=$1 l=$2 f=$3 rl=$4 rf=$5 k kr dl nd off o1 o2 b1 b2 dd
  k=$(g_key "$l"); kr=$(g_key "$rl")
  if [ ! -s "$f" ] || ! grep -q BIT-EXACT "$l"; then g_say "  smoke $n FAIL: no file or no BIT-EXACT line"; return 1; fi
  if [ "$k" != "$kr" ] || [ "$(wc -w <<< "$k")" != 9 ]; then g_say "  smoke $n FAIL: [$k] is not the reference [$kr]"; return 1; fi
  if [ "$(stat -c %s "$f")" != "$(stat -c %s "$rf")" ]; then g_say "  smoke $n FAIL: size $(stat -c %s "$f"), reference $(stat -c %s "$rf")"; return 1; fi
  # The status comes from cmp -s (0 same, 1 different, 2 error): GNU cmp -l on wick exits 0 even when bytes differ.
  cmp -s "$rf" "$f"; local c=$?
  dl=$(cmp -l "$rf" "$f" 2>&1); nd=$(grep -c . <<< "$dl")
  if [ $c = 2 ]; then g_say "  smoke $n FAIL: cmp error: $dl"; return 1; fi
  if [ $c = 0 ]; then g_say "  smoke $n pass: the reference file $(g_b16 "$f") | $k"; return 0; fi
  if [ "$nd" = 1 ]; then
    read -r off o1 o2 <<< "$dl"; b1=$((8#$o1)); b2=$((8#$o2)); dd=$((b1 > b2 ? b1 - b2 : b2 - b1))
    if [ $((off - 1)) -ge 128 ] && [ $dd -le 2 ]; then
      g_say "  smoke $n pass: 1 byte differs, offset $((off - 1)), reference $b1, this run $b2 | $k"; return 0; fi
    g_say "  smoke $n FAIL: byte $((off - 1)) differs in the header or by more than 2 ($b1, $b2)"; return 1
  fi
  g_say "  smoke $n FAIL: $nd bytes differ from the reference file"; return 1
}

G_SMOKES=("plain:8a470c28c5e1a58b:" "nts:2606804a8d53beb5:--norm-true-scale" "exact:f4a721de55c5fd92:Q" "d1:41ef18ef987e16c8:Q --mem-mode d1"
  "d2:4e006dd14270e343:Q --mem-mode d2" "s1:404712997d015117:Q --mem-mode d2_kshift" "s2:dfe23955fc145b89:Q --mem-mode d2_kshift_tied"
  "v11a:962beeadb3273d1f:Q --mem-mode v11a" "v11b:69f975eaf053c086:Q --mem-mode v11b" "v11c:7b79e2c57a5f98d4:Q --mem-mode v11c"
  "v11d:cdec8cb106ae8cb1:Q --mem-mode v11d" "v11e:0e5dd7d72513ee51:Q --mem-mode v11e" "v11f:e94d4c628e879a7b:Q --mem-mode v11f")

g_legacy_smokes() { # TRAINER OUTDIR REFDIR
  local t=$1 o=$2 ref=$3 a n r want f fails=0
  for a in "${G_SMOKES[@]}"; do
    n=${a%%:*}; r=${a#*:}; want=${r%%:*}; f=${r#*:}; f=${f/Q/--carrier-exact-bwd --norm-true-scale}
    if [ "$(g_b16 "$ref/$n-$want.uor-lut")" != "$want" ] || [ ! -s "$ref/$n-$want.log" ]; then g_say "  smoke $n FAIL: reference missing or changed"; fails=$((fails + 1)); continue; fi
    rm -f "$o/smoke-$n.uor-lut"
    # shellcheck disable=SC2086
    (cd "$o" && "$t" --gate1 --smoke-test $f --out "$o/smoke-$n.uor-lut" > "$o/smoke-$n.log" 2>&1) || { g_say "  smoke $n FAIL: exit $?"; fails=$((fails + 1)); continue; }
    g_smoke_check "$n" "$o/smoke-$n.log" "$o/smoke-$n.uor-lut" "$ref/$n-$want.log" "$ref/$n-$want.uor-lut" || fails=$((fails + 1))
  done
  [ $fails = 0 ]
}

g_isnan() {
  grep -qiE '^\[(TRAIN|VAL|DONE TRAIN|V10-EXPORT).*nll[= ]*(nan|-?inf)' "$1" || grep -qiE 'grad_norm[^|]*=[ ]*[-+]?(nan|inf)' "$1" || grep -q 'Non-finite' "$1"
}

g_train() { # NAME LOG -- CMD...
  local n=$1 l=$2 p e; shift 3
  "$@" > "$l" 2>&1 &
  p=$!
  while kill -0 $p 2>/dev/null; do
    if g_isnan "$l"; then kill $p; wait $p 2>/dev/null; g_say "  train $n FAIL: NaN or infinite loss, pid $p stopped"; return 1; fi
    sleep "${G_WATCH_SECS:-30}"
  done
  wait $p; e=$?
  if g_isnan "$l"; then g_say "  train $n FAIL: NaN or infinite loss"; return 1; fi
  [ $e = 0 ] || g_say "  train $n FAIL: exit $e"
  return $e
}

g_parity() { # LOG -> prints the parity
  local l g r
  l=$(grep "^\[V10-EXPORT\]" "$1" | tail -1)
  g=$(grep -oE "GPU==CPU parity=0x[0-9a-f]{16}" <<< "$l" | grep -oE "0x[0-9a-f]{16}")
  r=$(grep -oE "disk reload parity=0x[0-9a-f]{16}" <<< "$l" | grep -oE "0x[0-9a-f]{16}")
  if [ -z "$g" ] || [ "$g" != "$r" ] || grep -qE "PARITY FAILURE|PARITY MISMATCH|panicked|^Error" "$1"; then echo "FAIL"; return 1; fi
  echo "$g"
}

g_fuse() { grep "fuse hits this step" "$1" | grep -oE "$2=[0-9]+" | cut -d= -f2 | awk '{s += $1} END {print s + 0}'; }

g_v10_weights_equal() { # A B
  local ma mb hi
  ma=$(od -An -t u4 -j 88 -N 4 "$1" | tr -d ' '); mb=$(od -An -t u4 -j 88 -N 4 "$2" | tr -d ' ')
  [ -n "$ma" ] && [ -n "$mb" ] && [ "$ma" -le 4096 ] && [ "$mb" -le 4096 ] || return 1  # a manifest is ~450 bytes; a corrupt length must not hide the file
  [ "$(stat -c %s "$1")" = "$(stat -c %s "$2")" ] || return 1
  hi=$((128 + (ma > mb ? ma : mb)))
  # The manifest is zero-padded to the next section, so a shorter manifest moves nothing else.
  [ "$(cmp -l "$1" "$2" 2>&1 | awk -v hi=$hi '{o = $1 - 1; if (!((o >= 88 && o < 92) || (o >= 128 && o < hi))) n++} END {print n + 0}')" = 0 ] &&
    [ "$(stat -c %s "$1")" = "$(stat -c %s "$2")" ]
}

g_contract() { # NAME MODEL GREEDY
  (cd "$GATE_W" && UOR_CONTRACT_MODEL=$2 UOR_CONTRACT_TOKENIZER=$GATE_TOKENIZER UOR_CONTRACT_GREEDY_LOG=$3 \
     node --test --test-reporter=tap src/engine/uorlContract.test.ts src/engine/uorlV10E8.test.ts) > "$GATE_DIR/contract-$1.log" 2>&1
  local e=$? c="$GATE_DIR/contract-$1.log"
  local s="$(grep -E '^# (tests|pass|fail|skipped)' "$c" | tr '\n' ' ')"
  if [ $e = 0 ] && grep -qE '^# fail 0$' "$c" && grep -qE '^# skipped 0$' "$c" && grep -qE '^ok [0-9]+ - WO-04' "$c"; then
    g_say "  contract $1 pass: $s"; return 0; fi
  g_say "  contract $1 FAIL: exit $e $s"; return 1
}

g_contract_ref() { # NAME MODEL TOK MASK
  rm -rf "$GATE_DIR/cref-$1"; mkdir -p "$GATE_DIR/cref-$1"
  "$GATE_CR" "$2" "$GATE_TOKENIZER" "$3" "$4" "$GATE_DIR/cref-$1" > "$GATE_DIR/cref-$1/contract-ref.log" 2>&1 && [ -s "$GATE_DIR/cref-$1/greedy_log.json" ]
}

g_contract_planted() { # NAME MODEL GREEDY
  local n=$1 ob caught=0 pf=$GATE_DIR/planted-$1-parity.uor-lut gj=$GATE_DIR/planted-$1-greedy.json
  cp "$2" "$pf"; ob=$(od -An -t u1 -j 48 -N 1 "$pf" | tr -d ' ')
  printf "$(printf '\\%03o' $((ob ^ 1)))" | dd of="$pf" bs=1 seek=48 conv=notrunc status=none
  if [ "$(cmp -l "$2" "$pf" | wc -l)" = 1 ] && ! g_contract "$n-planted-parity" "$pf" "$3" > /dev/null; then caught=$((caught + 1)); fi
  rm -f "$pf"
  perl -pe 'if (!$d && s/("expectedTokenIds": \[)(\d+)/$1.($2+1)/e) { $d = 1 }' "$3" > "$gj"
  if [ "$(diff "$3" "$gj" | grep -c '^>')" = 1 ] && ! g_contract "$n-planted-greedy" "$2" "$gj" > /dev/null; then caught=$((caught + 1)); fi
  if [ $caught = 2 ]; then g_say "  contract $n planted defects: both caught (parity byte 48, greedy id +1)"; return 0; fi
  g_say "  contract $n planted defects FAIL: $caught of 2 caught"; return 1
}

g_probe_ok() { # LOG
  grep -q '^exit=0$' "$1" && grep -q 'self-check' "$1" && ! grep 'self-check' "$1" | grep -qvE '(= 0|on 0 runs) \(must be 0\)'
}
g_recallprobe() { # NAME MODEL TOKENS MODE
  ( sha256sum "$2"; "$GATE_RP" "$2" "$3" 128 16 16,64,128,256,512 --mem-mode "$4"; echo "exit=$?" ) > "$GATE_DIR/probe-$1.log" 2>&1
  if g_probe_ok "$GATE_DIR/probe-$1.log"; then g_say "  recallprobe $1 pass"; return 0; fi
  g_say "  recallprobe $1 FAIL"; return 1
}
g_kqprobe() { # NAME MODEL TOKENS MODE
  ( sha256sum "$2"; "$GATE_KQ" "$2" "$3" 128 16 16,64,128,256,512 --mem-mode "$4"; echo "exit=$?" ) > "$GATE_DIR/kq-$1.log" 2>&1
  if g_probe_ok "$GATE_DIR/kq-$1.log"; then g_say "  kqprobe $1 pass"; return 0; fi
  g_say "  kqprobe $1 FAIL"; return 1
}
