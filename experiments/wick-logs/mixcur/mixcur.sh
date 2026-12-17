#!/usr/bin/env bash
# Mixed-curriculum check on V11-F (mode 10). Plan: PLAN.md, approved by Studio on 17 Dec with two additions (C3 runs the WO-04
# live-checkpoint test with 0 skipped; the final table puts M and P side by side). Usage: mixcur.sh HEAD (short, 7 characters)
#   C0 clean worktree at HEAD, uor-r4-native unchanged since PR 23 (7681436); build the trainer, probes, recallgen, mixgen, contract-ref
#   C1 the mode-10 smoke equals main's reference by the Stage 2A G0 rule (rotor-runs/g0ref)
#   C2 recall stream regenerated from clean_direct minus its val tail (recallgen unchanged: 16,64,128,256,512, stride 40, seed 1);
#      mixgen planted defects fail (tail -> check (a), episode -> check (d)); the clean build passes (a)-(e)
#   C3 browser contract on V11-F's stamped checkpoint: WO-04 runs (0 skipped) and passes; a flipped bit of the stored parity (byte 48)
#      and one raised expected token id in a copy of the greedy reference each make it fail (C3-STOP2.md); each arm's export sha256
#      must equal the file's sha256 before and after its browser contract run
#   then arm M (mixcur-90-10, --steps 22000, stop 11000), arm P (clean_direct, --steps 20000, stop 10000), 6 x 2048, V11-F's flags;
#   recallprobe (128 trials) and kqprobe at L = 16, 64, 128, 256, 512 and the browser contract on both exports; bars judged at the end.
# Any gate failure, crash, NaN or infinite loss, parity failure, probe self-check failure or contract failure stops the script.
# Nothing in Rust or CUDA is repaired.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data
G=$1; W=$R/mixcur; O=$R/mixcur-runs; mkdir -p $O; S=$O/mixcur.log; WL=$W/experiments/wick-logs
T=$W/uor-r4-native/target/release/uor-r4-cuda-train; KQ=$WL/kqprobe/target/release/kqprobe; RP=$WL/recallprobe/target/release/recallprobe
RG=$WL/recallgen/target/release/recallgen; MG=$WL/mixgen/target/release/mixgen; CR=$WL/contract/contract-ref/target/release/contract-ref
CD=$D/clean_direct; TO=$D/clean_direct_trainonly; RC=$D/recall-interleaved-16-512-trainonly; MX=$D/mixcur-90-10; VAL=2000000
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20"
SH="--batch 6 --seq-len 2048"; Q="--carrier-exact-bwd --norm-true-scale"; LS=16,64,128,256,512
stop() { echo "STOPPED: $1" | tee -a $S; echo MIXCUR_STOPPED >> $S; exit 1; }
say() { echo "$1" | tee -a $S; }
b16() { sha256sum $1 2>/dev/null | cut -c1-16; }

# ---------- C0
say "=== $(date -u +%FT%TZ) mixed-curriculum check, head $G"
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$G" ] && [ "$(git -C $W status --porcelain --untracked-files=no | wc -l)" = 0 ] || stop "C0 worktree is not a clean $G"
[ "$(git -C $W diff 7681436 HEAD -- uor-r4-native | wc -l)" = 0 ] || stop "C0 uor-r4-native differs from PR 23 (7681436)"
pgrep -x uor-r4-cuda-tra > /dev/null && stop "C0 a trainer is running"
(cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) > $O/build.log 2>&1 || stop "C0 build trainer"
for p in kqprobe recallprobe recallgen mixgen contract/contract-ref; do (cd $WL/$p && cargo build -q --release) >> $O/build.log 2>&1 || stop "C0 build $p"; done
say "C0 pass: uor-r4-native = 7681436 | trainer $(b16 $T) kqprobe $(b16 $KQ) recallprobe $(b16 $RP) recallgen $(b16 $RG) mixgen $(b16 $MG) contract-ref $(b16 $CR)"

# ---------- C1 (Stage 2A G0 rule, G0-STOP2.md)
REF=$R/rotor-runs/g0ref; want=e94d4c628e879a7b; rf=$REF/v11f-$want.uor-lut; rl=$REF/v11f-$want.log
key() { echo "$(grep -m1 -o BIT-EXACT $1) $(grep -m1 -oE 'checksum=0x[0-9a-f]+' $1) $(grep 'DONE TRAIN' $1 | grep -oE 'train NLL [0-9.]+ -> [0-9.]+') val-after $(grep 'DONE TRAIN' $1 | grep -oE 'val NLL [0-9.]+ -> [0-9.]+' | sed 's/.*-> //')"; }
[ "$(b16 $rf)" = "$want" ] && [ -s $rl ] || stop "C1 reference is missing or changed"
rm -f $O/smoke-v11f.uor-lut; (cd $O && $T --gate1 --smoke-test $Q --mem-mode v11f --out $O/smoke-v11f.uor-lut > $O/smoke-v11f.log 2>&1); e=$?
k=$(key $O/smoke-v11f.log); kr=$(key $rl); got=$(b16 $O/smoke-v11f.uor-lut)
[ $e = 0 ] && grep -q BIT-EXACT $O/smoke-v11f.log && [ -n "$got" ] || stop "C1 smoke exit=$e"
[ "$k" = "$kr" ] && [ "$(wc -w <<< "$k")" = 9 ] || stop "C1 smoke [$k] is not the reference [$kr]"
[ "$(stat -c %s $O/smoke-v11f.uor-lut)" = "$(stat -c %s $rf)" ] || stop "C1 file size differs"
dl=$(cmp -l $rf $O/smoke-v11f.uor-lut); nd=$(grep -c . <<< "$dl")
if [ "$got" = "$want" ]; then say "C1 pass: smoke v11f BIT-EXACT, the reference file $got | $k"
elif [ "$nd" = 1 ]; then read -r off o1 o2 <<< "$dl"; b1=$((8#$o1)); b2=$((8#$o2)); dd=$((b1 > b2 ? b1 - b2 : b2 - b1))
  [ $((off - 1)) -ge 128 ] && [ $dd -le 2 ] || stop "C1 the byte at offset $((off - 1)) differs in the header or by more than 2 ($b1, $b2)"
  say "C1 pass: smoke v11f BIT-EXACT, 1 byte differs from the reference, offset $((off - 1)), reference $b1, this run $b2 | $k"
else stop "C1 $nd bytes differ from the reference file"; fi

# ---------- C2
N=$(od -An -t u8 -j 8 -N 8 $CD/train.tokens.u16 | tr -d ' ')
[ "$N" = 749085238 ] && [ "$(od -An -t u8 -j 8 -N 8 $CD/train.mask.u8 | tr -d ' ')" = "$N" ] || stop "C2 clean_direct header count $N"
if [ ! -e $TO/train.tokens.u16 ]; then mkdir -p $TO && dd if=$CD/train.tokens.u16 of=$TO/train.tokens.u16 bs=4M iflag=skip_bytes,count_bytes skip=64 count=$((2 * (N - VAL))) status=none || stop "C2 train-only copy"; fi
[ "$(stat -c %s $TO/train.tokens.u16)" = $((2 * (N - VAL))) ] || stop "C2 train-only copy has the wrong size"
if [ ! -e $RC/manifest.txt ]; then $RG --interleave $TO/train.tokens.u16 $RC 16000000 $LS 40 1 > $O/recallgen.log 2>&1 || stop "C2 recallgen"; fi
say "C2 recall stream: $(cut -c1-400 $RC/manifest.txt)"
for p in tail:a episode:d; do n=${p%%:*}; c=${p#*:}; rm -rf $O/plant-$n
  MIXGEN_PLANT=$n $MG $CD/train.tokens.u16 $CD/train.mask.u8 $RC $TO/train.tokens.u16 $O/plant-$n > $O/mixgen-plant-$n.log 2>&1; e=$?
  [ $e = 1 ] && grep -q "checks: FAIL ($c)" $O/mixgen-plant-$n.log && [ ! -e $O/plant-$n ] || stop "C2 planted defect $n was not caught by check ($c) (exit $e)"
  say "C2 planted defect $n: exit 1, $(grep -oE "checks: FAIL \($c\)[^|]*" $O/mixgen-plant-$n.log | cut -c1-200)"; done
if [ ! -e $MX/manifest.txt ]; then $MG $CD/train.tokens.u16 $CD/train.mask.u8 $RC $TO/train.tokens.u16 $MX > $O/mixgen.log 2>&1 || stop "C2 mixgen: $(grep -oE 'checks: .*' $O/mixgen.log)"; fi
grep -q "checks: PASS (a)-(e)" $MX/manifest.txt || stop "C2 manifest does not pass"
[ "$(stat -c %s $MX/train.tokens.u16)" = 284166400 ] && [ "$(stat -c %s $MX/train.mask.u8)" = 142083200 ] || stop "C2 mixed file sizes"
cmp -s <(tail -c $((2 * VAL)) $CD/train.tokens.u16) <(tail -c $((2 * VAL)) $MX/train.tokens.u16) && cmp -s <(tail -c $VAL $CD/train.mask.u8) <(tail -c $VAL $MX/train.mask.u8) || stop "C2 val tail differs from clean_direct"
say "C2 pass: $(cut -c1-900 $MX/manifest.txt) | tokens $(b16 $MX/train.tokens.u16) mask $(b16 $MX/train.mask.u8)"

# ---------- C3 browser contract (WO-04 live-checkpoint hook)
NT=""; (cd $W && node --test --test-reporter=tap src/engine/uorlContract.test.ts > $O/c3-probe.log 2>&1); grep -q "ERR_UNKNOWN_FILE_EXTENSION" $O/c3-probe.log && NT="npx --yes tsx"
contract() { # name checkpoint -> greedy reference from contract-ref, then the node tests
  rm -rf $O/cref-$1; mkdir -p $O/cref-$1
  $CR $2 $D/tokenizer.json $MX/train.tokens.u16 $MX/train.mask.u8 $O/cref-$1 > $O/cref-$1/contract-ref.log 2>&1 || return 2
  (cd $W && UOR_CONTRACT_MODEL=$2 UOR_CONTRACT_TOKENIZER=$D/tokenizer.json UOR_CONTRACT_GREEDY_LOG=$O/cref-$1/greedy_log.json \
     ${NT:-node} --test --test-reporter=tap src/engine/uorlContract.test.ts src/engine/uorlV10E8.test.ts) > $O/contract-$1.log 2>&1; }
cpass() { grep -qE '^# fail 0$' $O/contract-$1.log && grep -qE '^# skipped 0$' $O/contract-$1.log && grep -qE '^ok [0-9]+ - WO-04' $O/contract-$1.log; }
csum() { echo "$(grep -E '^# (tests|pass|fail|skipped)' $O/contract-$1.log | tr '\n' ' ')| $(grep -E 'WO-04' $O/contract-$1.log | head -1 | cut -c1-120)"; }
CK=$R/memmode-runs/e-f10k.stamped.uor-lut; [ -s $CK ] || stop "C3 V11-F stamped checkpoint missing"
contract c3 $CK; e=$?; [ $e = 0 ] && cpass c3 || stop "C3 contract on V11-F exit=$e: $(csum c3)"
say "C3 V11-F stamped checkpoint $(b16 $CK): runner ${NT:-node} | $(csum c3) | $(head -1 $O/cref-c3/contract-ref.log | cut -c1-160)"
# Planted defects (Studio ruling 17 Dec, C3-STOP2.md): each targets a check WO-04 makes on a v10 file and must make it fail.
wfail() { # name model greedy-json
  (cd $W && UOR_CONTRACT_MODEL=$2 UOR_CONTRACT_TOKENIZER=$D/tokenizer.json UOR_CONTRACT_GREEDY_LOG=$3 \
     ${NT:-node} --test --test-reporter=tap src/engine/uorlContract.test.ts src/engine/uorlV10E8.test.ts) > $O/contract-$1.log 2>&1; local e=$?
  [ $e != 0 ] && grep -qE '^not ok [0-9]+ - WO-04' $O/contract-$1.log || stop "C3 planted defect $1 was not caught (exit $e)"
  say "C3 planted defect $1 fails: exit $e, $(grep -m1 -oE 'Real checkpoint contract test failed: [^;]{0,160}' $O/contract-$1.log)"; }
cp $CK $O/c3-parity.uor-lut; ob=$(od -An -t u1 -j 48 -N 1 $O/c3-parity.uor-lut | tr -d ' ')
printf "$(printf '\\%03o' $(( ob ^ 1 )))" | dd of=$O/c3-parity.uor-lut bs=1 seek=48 conv=notrunc status=none
[ "$(cmp -l $CK $O/c3-parity.uor-lut | wc -l)" = 1 ] || stop "C3 the parity flip did not change exactly one byte"
say "C3 planted defect c3-parity: stored parity byte 48 $ob -> $((ob ^ 1))"
wfail c3-parity $O/c3-parity.uor-lut $O/cref-c3/greedy_log.json
perl -pe 'if (!$d && s/("expectedTokenIds": \[)(\d+)/$1.($2+1)/e) { $d = 1 }' $O/cref-c3/greedy_log.json > $O/c3-greedy.json
[ "$(diff $O/cref-c3/greedy_log.json $O/c3-greedy.json | grep -c '^>')" = 1 ] || stop "C3 the greedy edit did not change exactly one case"
say "C3 planted defect c3-greedy: case 0 first expected id $(grep -m1 -oE '"expectedTokenIds": \[[0-9]+' $O/cref-c3/greedy_log.json | grep -oE '[0-9]+$') -> $(grep -m1 -oE '"expectedTokenIds": \[[0-9]+' $O/c3-greedy.json | grep -oE '[0-9]+$')"
wfail c3-greedy $CK $O/c3-greedy.json
rm -f $O/c3-parity.uor-lut
say "GATES_PASS $(date -u +%FT%TZ) trainer $(b16 $T)"

# ---------- arms
fuse() { grep "fuse hits this step" $O/e-$1.log | grep -oE "$2=[0-9]+" | cut -d= -f2 | awk '{s+=$1} END{print s+0}'; }
isnan() { grep -qiE '^\[(TRAIN|VAL|DONE TRAIN|V10-EXPORT).*nll[= ]*(nan|-?inf)' $1 || grep -qiE 'grad_norm[^|]*=[ ]*[-+]?(nan|inf)' $1 || grep -q 'Non-finite' $1; }
parity() { local l g r; l=$(grep "^\[V10-EXPORT\]" $O/e-$1.log | tail -1)
  g=$(grep -oE "GPU==CPU parity=0x[0-9a-f]{16}" <<< "$l" | cut -d= -f4); r=$(grep -oE "disk reload parity=0x[0-9a-f]{16}" <<< "$l" | cut -d= -f2)
  [ -n "$g" ] && [ "$g" = "$r" ] && ! grep -qE "PARITY FAILURE|panicked|^Error" $O/e-$1.log; }
train() { # name data stop extra
  for f in $O/e-$1.log $O/e-$1.uor-lut; do [ ! -e $f ] || stop "$f already exists"; done
  say "=== arm $1 ($2, stop $3, $SH $4) start $(date -u +%FT%TZ)"
  (cd $O && exec $T $B --mem-mode v11f $SH $4 --w-sh-out-init-q10 2048 --tokens-path $D/$2/train.tokens.u16 --mask-path $D/$2/train.mask.u8 \
     --stop-at-step $3 --eval-every 250 --v10-run v11f-mixcur-$1 --v10-data $2 --out $O/e-$1.uor-lut > $O/e-$1.log 2>&1) &
  local p=$! e; while kill -0 $p 2>/dev/null; do if isnan $O/e-$1.log; then kill $p; wait $p; stop "arm $1 NaN or infinite loss"; fi; sleep 30; done
  wait $p; e=$?
  say "=== arm $1 exit=$e end $(date -u +%FT%TZ) dhmem=$(fuse $1 dhmem) d_qk=$(fuse $1 d_qk)"
  grep -E "^\[SPLIT|^\[VAL +step=( *0|[0-9]*000)/|DONE TRAIN|V10-EXPORT|PARITY FAILURE|^Error|panicked" $O/e-$1.log | cut -c1-230 >> $S
  [ $e = 0 ] || stop "arm $1 trainer exit $e"; isnan $O/e-$1.log && stop "arm $1 NaN or infinite loss"; parity $1 || stop "arm $1 parity"
  [ -s $O/e-$1.uor-lut ] || stop "arm $1 did not export"; sha256sum $O/e-$1.uor-lut > $O/e-$1.export.sha256; say "arm $1 export sha256 $(cut -c1-64 $O/e-$1.export.sha256)"; }
probes() { # name
  ( sha256sum $O/e-$1.uor-lut; $RP $O/e-$1.uor-lut $CD/train.tokens.u16 128 16 $LS --mem-mode v11f; echo "exit=$?" ) > $O/probe-e-$1.log 2>&1
  ( sha256sum $O/e-$1.uor-lut; $KQ $O/e-$1.uor-lut $CD/train.tokens.u16 128 16 $LS --mem-mode v11f; echo "exit=$?" ) > $O/kq-e-$1.log 2>&1
  grep -E "RECALL L=|self-check|^exit" $O/probe-e-$1.log | cut -c1-140 >> $S; grep -E "self-check|BETA L= *[0-9]+\] ALL|^exit" $O/kq-e-$1.log | cut -c1-160 >> $S
  grep -q "forward pred on 0 runs" $O/probe-e-$1.log || stop "arm $1 recallprobe self-check"
  [ "$(grep -c 'mismatches = 0 ' $O/kq-e-$1.log)" = 5 ] || stop "arm $1 kqprobe self-check"
  [ "$(grep -c '^exit=0' $O/probe-e-$1.log)$(grep -c '^exit=0' $O/kq-e-$1.log)" = 11 ] || stop "arm $1 probe exit"
  sha256sum -c --status $O/e-$1.export.sha256 || stop "arm $1 file changed between export and the contract run"
  contract $1 $O/e-$1.uor-lut; local e=$?; sha256sum -c --status $O/e-$1.export.sha256 || stop "arm $1 file changed during the contract run"; [ $e = 0 ] && cpass $1 || stop "arm $1 browser contract exit=$e: $(csum $1)"
  say "arm $1 contract: sha256 at export == before == after the browser run ($(cut -c1-16 $O/e-$1.export.sha256)) | $(csum $1) | $(head -1 $O/cref-$1/contract-ref.log | cut -c1-160)"; }
train m mixcur-90-10 11000 "--steps 22000"; probes m
train p clean_direct 10000 ""; probes p

# ---------- bars and the side-by-side table
val() { grep -E "^\[VAL +step=$2/" $O/e-$1.log | grep -oE 'NLL=[0-9.]+' | head -1 | cut -d= -f2; }
rec() { grep -E "^\[RECALL L= *$2\]" $O/probe-e-$1.log | sed -E 's/.*M= *([0-9.]+) M0\(no mem\)= *([0-9.]+) alt\(v unseen\)= *([0-9.]+) .*/\1 \2 \3/'; }
malt() { rec $1 $2 | awk '{printf "%.1f", $1 - $3}'; }
h7() { grep -E "^\[BETA L=512\] b[0-9]+ +h7 " $O/kq-e-$1.log | grep -oE 'med gap [-+][0-9]+' | awk '{print $3+0}'; }
VM=$(val m 11000); VP=$(val p 10000); [ -n "$VM" ] && [ -n "$VP" ] || stop "a final val line is missing"
b1=$(awk -v m=$VM -v p=$VP 'BEGIN{print (m <= p + 0.015) ? "PASS" : "FAIL"}')
say "=== RESULT $(date -u +%FT%TZ)"
say "bar 1 prose: M $VM vs P $VP (+0.015 allowed, gap $(awk -v m=$VM -v p=$VP 'BEGIN{printf "%+.4f", m - p}')): $b1"
say "| L | M: M / M0 / alt / M-alt | P: M / M0 / alt / M-alt | 2a bar | 2a | 2b M-alt(M) - M-alt(P) >= +30 |"
b2a=PASS; b2b=PASS
for L in 16 64 128 256 512; do case $L in 256) th=70;; 512) th=35;; *) th=85;; esac
  read -r m1 m2 m3 <<< "$(rec m $L)"; read -r p1 p2 p3 <<< "$(rec p $L)"; am=$(malt m $L); ap=$(malt p $L); d=$(awk -v a=$am -v b=$ap 'BEGIN{printf "%+.1f", a - b}')
  r2a=$(awk -v a=$am -v t=$th 'BEGIN{print (a >= t) ? "PASS" : "FAIL"}'); r2b=$(awk -v d=$d 'BEGIN{print (d >= 30) ? "PASS" : "FAIL"}')
  [ $r2a = PASS ] || b2a=FAIL; [ $r2b = PASS ] || b2b=FAIL
  say "| $L | $m1 / $m2 / $m3 / $am | $p1 / $p2 / $p3 / $ap | >= +$th | $r2a | $d $r2b |"; done
HM=$(h7 m | tr '\n' ' '); HP=$(h7 p | tr '\n' ' ')
nm=$(h7 m | awk '$1 > 0' | wc -l); [ "$(h7 m | wc -l)" = 12 ] || stop "h7 BETA lines missing"
med() { h7 $1 | sort -n | awk '{a[NR]=$1} END{print (a[6] + a[7]) / 2}'; }
b2c=$([ $nm -ge 10 ] && echo PASS || echo FAIL)
say "bar 2c h7 BETA med gap at L=512, blocks b0..b11: M [$HM] ($nm of 12 > 0, median $(med m)) | P [$HP] ($(h7 p | awk '$1 > 0' | wc -l) of 12 > 0, median $(med p)): $b2c"
say "bar 2a: $b2a | bar 2b: $b2b"
say "bar 3: no NaN or infinite loss, GPU==CPU==disk parity, probe self-checks 0 and the browser contract pass on both arms (else the script stopped): PASS"
say "fuses (reported, not gated): M dhmem $(fuse m dhmem) d_qk $(fuse m d_qk) | P dhmem $(fuse p dhmem) d_qk $(fuse p d_qk) | V11-F: prose 24x512 dhmem 0 d_qk 6-7, recall 6x2048 0 and 0"
say "MIXCUR_DONE $(date -u +%FT%TZ)"
