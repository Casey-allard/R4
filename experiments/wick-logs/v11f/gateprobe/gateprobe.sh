#!/usr/bin/env bash
# Per-token gate overrides and dead-zone cutoffs on h7 of the V11-F 10k checkpoint (Studio review of the bias sweep).
# No training, CPU only, Clifford store off. Usage: gateprobe.sh HEAD
# The overrides live in a patched COPY of the core and probes under $O/src (gateprobe.patch); the repository's model,
# trainer and kernels are not changed. Stops unless (1) no override matches PR 22's logs and (2) a +80 shift through the
# new code matches the bias sweep's h7 +80 point.
set -uo pipefail
HEAD=$1; N=/mnt/nvme2tb/claude/uor-native; R=$N/runs; D=$N/data; W=$R/v11f; P=$R/v11f-runs; SW=$R/v11f-sweep; O=$R/v11f-gateprobe; S=$O/gateprobe.log
CK=$P/e-f10k.uor-lut; SHA=c94d9b2356bf0f63194f4e80316c93b49f648a908eedb8054fa5dc1d0520fb8f
C=$D/clean_direct/train.tokens.u16; V=$D/recall-interleaved-16-512
[ -e $O ] && { echo "$O exists"; exit 1; }
mkdir -p $O/src; cd $O || exit 1
stop() { echo "STOP $(date -u +%FT%TZ): $*" >> $S; exit 1; }
ck() { [ "$(sha256sum $CK | cut -d' ' -f1)" = "$SHA" ] || stop "checkpoint hash"; }
res() { grep -vE "^[0-9a-f]{64}  " "$1" | sed -E 's/model=[^ ]+/model=X/'; }
echo "=== $(date -u +%FT%TZ) gate probe, head $HEAD" >> $S
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$HEAD" ] && [ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree not clean at $HEAD"
[ "$(git -C $W diff f67b7a5 HEAD -- uor-r4-native experiments/wick-logs/kqprobe experiments/wick-logs/recallprobe | wc -l)" = 0 ] || stop "model or probe source differs from the gated commit"
[ "$(sha256sum $V/train.tokens.u16 | cut -c1-16) $(sha256sum $V/train.mask.u8 | cut -c1-16)" = "a09e569907ecfa0b 2fe9b95f08dc2ab3" ] || stop "validation data changed"
ck
X=experiments/wick-logs
git -C $W archive HEAD uor-r4-native/crates/uor-r4-core $X/kqprobe $X/recallprobe $X/v11f/biassweep | tar x -C src || stop "copy"
(cd src && patch -p1 --fuzz=0 < $W/$X/v11f/gateprobe/gateprobe.patch) > build.log 2>&1 || stop "patch"
for p in kqprobe recallprobe v11f/biassweep; do (cd src/$X/$p && CARGO_TARGET_DIR=$O/target ~/.cargo/bin/cargo build --release) >> build.log 2>&1 || stop "build $p"; done
B=$O/target/release; echo "binaries $(sha256sum $B/kqprobe $B/recallprobe $B/biassweep | cut -c1-16 | paste -sd' ')" >> $S
point() { # name rule val(1|0) kq_lengths
  local a=$SECONDS; export GATE_PROBE=$2
  ( sha256sum $CK; $B/recallprobe $CK $C 128 16 16,64,128,256,512 --mem-mode v11f; echo "exit=$?" ) > probe-e-$1.log 2> hits-$1.txt
  ( sha256sum $CK; $B/kqprobe $CK $C 128 16 $4 --mem-mode v11f; echo "exit=$?" ) > kq-e-$1.log 2> cut-$1.txt
  ( $B/biassweep sat $CK $C 10 128 16 512; echo "exit=$?" ) > sat-$1.log 2>&1
  [ $3 = 0 ] || ( $B/biassweep val $CK $V/train.tokens.u16 $V/train.mask.u8 10 6 2048 20; echo "exit=$?" ) > val-$1.log 2>&1
  for f in probe-e kq-e sat; do grep -q '^exit=0' $f-$1.log || stop "$1 $f failed"; done
  [ $3 = 0 ] || grep -q '^exit=0' val-$1.log || stop "$1 val failed"
  grep -q "forward pred on 0 runs" probe-e-$1.log && [ "$(grep -c 'mismatches = 0 ' kq-e-$1.log)" = $(tr ',' '\n' <<< $4 | wc -l) ] || stop "$1 probe self-check"
  echo "## $1: GATE_PROBE=$2" >> $S
  grep -E "^\[RECALL L=" probe-e-$1.log | cut -c1-120 >> $S
  grep -hE "^\[Z L=512\] ALL h7" kq-e-$1.log >> $S; grep -hE "^\[CUT L=512\] ALL" cut-$1.txt >> $S
  grep -hE "^\[SAT L=512\] h7 ALL" sat-$1.log >> $S; [ $3 = 0 ] || grep -E "^\[VALC" val-$1.log >> $S
  echo "--- $1 done in $((SECONDS-a)) s" >> $S
}
same() { local n; n=$(diff "$2" "$3" | grep -c '^[<>]'); echo "anchor $1: $n of $(wc -l < "$3") lines differ" >> $S; [ $n = 0 ] && [ -s "$3" ] || stop "anchor $1"; }
point none none 1 16,64,512
for f in probe-e kq-e; do res $P/$f-f10k.log > ref.tmp; res $f-none.log > new.tmp; same "no override, $f vs PR 22" ref.tmp new.tmp; done
grep '^\[VALCPU' $SW/val-d0.log > ref.tmp; grep '^\[VALCPU' val-none.log > new.tmp; same "no override, val vs PR 22" ref.tmp new.tmp
grep '^\[SAT' $SW/sat-d0.log > ref.tmp; grep '^\[SAT' sat-none.log > new.tmp; same "no override, saturation vs the bias sweep" ref.tmp new.tmp
point shift80 cut=-4096,shift=80 1 512
res $SW/probe-e-h7p80.log > ref.tmp; res probe-e-shift80.log > new.tmp; same "+80 shift, recallprobe vs the bias sweep" ref.tmp new.tmp
for t in SURV BETA; do grep "^\[$t L=512\]" $SW/kq-e-h7p80.log > ref.tmp; grep "^\[$t L=512\]" kq-e-shift80.log > new.tmp; same "+80 shift, kqprobe $t vs the bias sweep" ref.tmp new.tmp; done
grep '^\[VALCPU' $SW/val-h7p80.log > ref.tmp; grep '^\[VALCPU' val-shift80.log > new.tmp; same "+80 shift, val vs the bias sweep" ref.tmp new.tmp
rm -f ref.tmp new.tmp; echo "ANCHORS_OK" >> $S
point foff filler_off 0 512
point fact64 fact=64 0 512; point fact128 fact=128 0 512
point foff64 filler_off,fact=64 0 512; point foff128 filler_off,fact=128 0 512
point cut180 cut=-180 1 512; point cut200 cut=-200 1 512; point cut220 cut=-220 1 512
point cut200s80 cut=-200,shift=80 1 512
ck; echo "checkpoint unchanged" >> $S
echo "GATEPROBE_DONE $(date -u +%FT%TZ)" >> $S
