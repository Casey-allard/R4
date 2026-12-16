#!/usr/bin/env bash
# Side guard for a10k.sh: its isnan() reads only the loss, so this also stops the run on a NaN or infinite grad_norm.
# Usage: gnormguard.sh LOG TRAINER_PID | gnormguard.sh --test LOG
# It signals only the PID given, and only while that PID is the trainer writing e-dh16. a10k.sh then records the non-zero exit and stops.
set -uo pipefail
bad() { grep -E 'grad_norm' "$1" | grep -qiE 'grad_norm[^|]*=[ ]*[-+]?(nan|inf)'; }
if [ "$1" = --test ]; then
  t=$(mktemp -p "$(dirname "$2")" gng.XXXX); r=0
  bad "$2" && { echo "FAIL: fires on the real log"; r=1; }
  for v in 'mean=NaN max=3.7' 'mean=inf max=inf' 'mean=3.2 max=inf' 'mean=-inf max=1.0'; do
    sed -E "s/grad_norm mean=[^ ]+ max=[^ ]+/grad_norm $v/" "$2" > "$t"; bad "$t" || { echo "FAIL: misses $v"; r=1; }; done
  rm -f "$t"; [ $r = 0 ] && echo "guard test ok: quiet on the real log, fires on 4 planted lines"; exit $r
fi
G=$(dirname "$1")/gnormguard.log
mine() { tr '\0' ' ' < /proc/$2/cmdline 2>/dev/null | grep -q -- "--out $(dirname "$1")/e-dh16.uor-lut"; }
mine "$1" "$2" || { echo "PID $2 is not the e-dh16 trainer" >> "$G"; exit 1; }
echo "$(date -u +%FT%TZ) watching PID $2" >> "$G"
while mine "$1" "$2"; do
  if bad "$1"; then echo "$(date -u +%FT%TZ) non-finite grad_norm: $(grep grad_norm "$1" | grep -iE 'nan|inf' | head -1 | cut -c1-250)" >> "$G"; mine "$1" "$2" && kill "$2"; exit 0; fi
  sleep 30
done
echo "$(date -u +%FT%TZ) trainer ended, grad_norm stayed finite: $(bad "$1" && echo NO || echo yes)" >> "$G"
