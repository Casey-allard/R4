#!/usr/bin/env bash
# Summarise kqprobe logs: for the slow heads h5/h6/h7, the median over the 12 blocks of each per-block value.
#   decay/gone/erase/total from the [SURV] lines, beta fact/filler medians from the [BETA] lines. Usage: kqsum.sh DIR NAME...
set -uo pipefail
cd "$1"; shift
med() { sort -g | awk '{a[NR]=$1} END{if(NR%2)printf "%g",a[(NR+1)/2]; else printf "%g",(a[NR/2]+a[NR/2+1])/2}'; }
pick() { sed -E "s/$1/\\1/" <<< "$X" | med; }
for f in "$@"; do for L in 16 64 512; do
  o="$f L=$L"
  for h in h5 h6 h7; do
    X=$(grep -E "^\[SURV L= *$L\] b[0-9]+ +$h " kq-d-$f.log)
    o="$o | $h decay $(pick '.* int ([0-9.]+) gone.*') gone% $(pick '.*gone +([0-9.]+)%.*') erase $(pick '.*erase ([0-9.-]+) .*') total $(pick '.*total \+?([0-9.-]+).*')"
    X=$(grep -E "^\[BETA L= *$L\] b[0-9]+ +$h " kq-d-$f.log)
    o="$o beta $(pick '.*fact +([0-9]+).*')/$(pick '.*filler +([0-9]+).*')"
  done
  X=$(grep -E "^\[SURV L= *$L\] b" kq-d-$f.log); echo "$o | all heads erase $(pick '.*erase ([0-9.-]+) .*')"
done; done
