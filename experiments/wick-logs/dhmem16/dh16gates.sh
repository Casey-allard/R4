#!/usr/bin/env bash
# Gates for Experiment A: the dhmem fuse of the memory backward +-4 -> +-16 (Studio ruling on PRs 19 and 20). Usage: dh16gates.sh HEAD
#   ref = PR 20's kernels (worktree v11grid, trainer 9f51166a077a5d3e) and its logs in v11grid-runs
#   G1 PTX: 45 of 50 kernels identical to PR 20 (40 non-memory, 5 memory forward); only the 5 memory backward kernels change
#      --fwd-check 36 cases x 50 repeats
#      --mem-equiv against PR 20: forward lines identical; backward lines identical wherever nothing passed +-4; where
#      something did, only d_q, d_k, d_v and their fuse counts may differ (d_carrier, w_conv, w_out never read dhmem)
#   G2 smokes, mode 0 and modes 1-9: GPU == CPU == disk; the file hash against PR 20 is reported
#   G3 --grad-check-paired: no miss beyond the waived seed 0x11 count (12); --grad-check is reported
#   G4 planted defect: fuse at +-0.1 -> fuse counts spike and backward --mem-equiv lines differ; restore, git diff empty,
#      the rebuilt binary equals the one G2 used
# Any failure stops the script; nothing is repaired.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; P=$R/v11grid-runs; O=$R/v11dh16-runs; mkdir -p $O; S=$O/gates-dh16.log; W=$R/v11dh16
K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu; T=$W/uor-r4-native/target/release/uor-r4-cuda-train
stop() { echo "STOPPED: $1" >> $S; git -C $W checkout -- $K; echo DH16_STOPPED >> $S; exit 1; }
b16() { sha256sum $1 | cut -c1-16; }
NB=$(b16 $T); echo "=== $(date -u +%FT%TZ) head $(git -C $W rev-parse --short=7 HEAD) trainer $NB" >> $S
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$1" ] && [ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree"
[ "$(b16 $R/v11grid/uor-r4-native/target/release/uor-r4-cuda-train)" = 9f51166a077a5d3e ] || stop "PR 20 trainer"
pgrep -x uor-r4-cuda-tra > /dev/null && stop "a trainer is running"
echo "--- G1 PTX" >> $S
ptx() { find $R/$1/uor-r4-native/target/release/build -name uor_r4_gate1.ptx -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2; }
for v in v11grid v11dh16; do rm -rf $O/k_$v; mkdir $O/k_$v; awk -v d=$O/k_$v '/^\.visible \.entry|^\.entry/ {n=$0; sub(/.*\.entry /,"",n); sub(/\(.*/,"",n); f=d"/"n} f{print > f} /^}/{if(f){close(f); f=""}}' $(ptx $v); done
norm() { sed -E 's/__local_depot[0-9]+/__local_depot/g; s/L__BB[0-9]+_/L__BB_/g' $1; }
same=0; df=""; for k in $(ls $O/k_v11grid); do cmp -s <(norm $O/k_v11grid/$k) <(norm $O/k_v11dh16/$k) && same=$((same+1)) || df="$df $k"; done
echo "  $same of $(ls $O/k_v11grid | wc -l) PR 20 kernels identical, $(ls $O/k_v11dh16 | wc -l) in total; changed:$df" >> $S
[ "$same" = 45 ] && [ "$(tr ' ' '\n' <<< "$df" | grep -c '^hopf_qkn_seq_bwd_')" = 5 ] && [ "$(ls $O/k_v11dh16 | wc -l)" = 50 ] || stop "G1 kernels"
$T --fwd-check --tier 6m > $O/fwdcheck.log 2>&1; e=$?; echo "--- G1 fwd-check exit=$e | $(grep -c ' 50/50 repeats bit-identical' $O/fwdcheck.log) of 36 cases 50/50" >> $S
[ $e = 0 ] && [ "$(grep -c ' 50/50 repeats bit-identical' $O/fwdcheck.log)" = 36 ] || stop "G1 fwd-check"
$T --mem-equiv --tier 6m > $O/equiv.log 2>&1 || stop "mem-equiv"
ex() { grep "^\[EQUIV\] $2" $1; }
fw=$(diff <(ex $P/equiv-new.log fwd) <(ex $O/equiv.log fwd) | grep -c '^>')
# one row per backward case: old line, new line, new count past +-4
paste -d'\t' <(ex $P/equiv-new.log bwd) <(ex $O/equiv.log bwd) <(grep '^\[GT4\]' $O/equiv.log | awk '{print $NF}') > $O/equiv-pairs.tsv
read -r n q0 q1 badsame badkeep <<< "$(awk -F'\t' '
  function keep(s){ gsub(/ d_[qkv] [0-9a-f]+/,"",s); s=gensub(/fuses \[[0-9]+, [0-9]+, [0-9]+, ([0-9]+)\]/,"fuses [\\1]",1,s); return s }
  {n++; old=$1; sub(/.*fuses \[/,"",old); sub(/,.*/,"",old); hit=(old>0||$3>0); if(hit)h++; else z++; if(!hit && $1!=$2)bs++; if(keep($1)!=keep($2))bk++} END{print n+0,z+0,h+0,bs+0,bk+0}' $O/equiv-pairs.tsv)"
echo "--- G1 mem-equiv against PR 20: forward lines differing $fw of $(ex $O/equiv.log fwd | wc -l) | backward $n cases: $q0 with nothing past +-4 ($badsame differ, must be 0), $q1 with values past +-4 ($(awk -F'\t' '$1!=$2' $O/equiv-pairs.tsv | wc -l) differ); d_carrier, w_conv, w_out or the d_carrier fuse differ in $badkeep (must be 0)" >> $S
[ "$(ex $O/equiv.log fwd | wc -l)" = 36 ] && [ "$n" = 72 ] && [ "$fw" = 0 ] && [ "$badsame" = 0 ] && [ "$badkeep" = 0 ] && [ "$q0" -gt 0 ] || stop "G1 mem-equiv"
echo "--- G2 smokes" >> $S
Q="--carrier-exact-bwd --norm-true-scale"
for a in "plain:8a470c28c5e1a58b:" "nts:2606804a8d53beb5:--norm-true-scale" "exact:f4a721de55c5fd92:$Q" "d1:41ef18ef987e16c8:$Q --mem-mode d1" "d2:4e006dd14270e343:$Q --mem-mode d2" \
         "s1:404712997d015117:$Q --mem-mode d2_kshift" "s2:dfe23955fc145b89:$Q --mem-mode d2_kshift_tied" "v11a:962beeadb3273d1f:$Q --mem-mode v11a" "v11b:69f975eaf053c086:$Q --mem-mode v11b" \
         "v11c:7b79e2c57a5f98d4:$Q --mem-mode v11c" "v11d:cdec8cb106ae8cb1:$Q --mem-mode v11d" "v11e:0e5dd7d72513ee51:$Q --mem-mode v11e"; do
  n=${a%%:*}; r=${a#*:}; want=${r%%:*}; f=${r#*:}; rm -f $O/smoke-$n.uor-lut
  $T --gate1 --smoke-test $f --out $O/smoke-$n.uor-lut > $O/smoke-$n.log 2>&1; e=$?; got=$(b16 $O/smoke-$n.uor-lut)
  echo "  $n exit=$e | $(grep -m1 -oE 'BIT-EXACT|FULL-MODEL PARITY FAILURE[^"]*' $O/smoke-$n.log) | file $got, PR 20 $want $([ "$got" = "$want" ] && echo same || echo DIFFERENT)" >> $S
  [ $e = 0 ] && grep -q BIT-EXACT $O/smoke-$n.log || stop "G2 $n"
done
echo "--- G3 gradcheck" >> $S
$T --grad-check-paired --tier 6m > $O/gradcheck-paired.log 2>&1; e=$?
echo "  paired exit=$e | $(grep RESULT $O/gradcheck-paired.log) | lines changed from PR 20: $(diff $P/gradcheck-paired-new.log $O/gradcheck-paired.log | grep -c '^>')" >> $S
grep '^\[PAIRED\]   ' $O/gradcheck-paired.log | sed 's/^/  /' >> $S
grep -q '^\[PAIRED\] RESULT' $O/gradcheck-paired.log || stop "G3 paired did not finish"
while read -r l; do [ -z "$l" ] && continue; c=$(grep -oE 'seed 0x11: V11E cos count [0-9]+' <<< "$l" | awk '{print $NF}'); [ -n "$c" ] && [ "$c" -le 12 ] || stop "G3 new miss: $l"; done <<< "$(grep '^\[PAIRED\]   ' $O/gradcheck-paired.log)"
$T --grad-check --tier 6m > $O/gradcheck-single.log 2>&1; echo "  single exit=$? | $(grep RESULT $O/gradcheck-single.log | head -1) (PR 20: 21) | lines changed from PR 20: $(diff $P/gradcheck-single-new.log $O/gradcheck-single.log | grep -c '^>')" >> $S
echo "--- G4 planted defect: dhmem fuse +-0.1" >> $S
perl -0pi -e 's/QKN_DHMEM_FUSE = 16\.0f;/QKN_DHMEM_FUSE = 0.1f;/' $K; [ "$(git -C $W diff | grep -cE '^[-+][^-+]')" = 2 ] || stop "defect not planted"
(cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1 || stop "defect build"
$T --mem-equiv --tier 6m > $O/equiv-defect.log 2>&1
fs() { ex $1 bwd | sed -E 's/.*fuses \[([0-9]+),.*/\1/' | awk '{s+=$1} END{print s+0}'; }
nx=$(diff <(ex $O/equiv.log bwd) <(ex $O/equiv-defect.log bwd) | grep -c '^>'); a=$(fs $O/equiv.log); b=$(fs $O/equiv-defect.log)
echo "  backward lines differing $nx of 72 | dhmem fuse total, clean $a, defect $b" >> $S
git -C $W checkout -- $K; (cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1 || stop "clean rebuild"
[ "$nx" -gt 0 ] && [ "$b" -gt $((10 * a)) ] || stop "G4 defect was not caught"
[ "$(git -C $W diff | wc -l)" = 0 ] || stop "G4 git diff not empty"
[ "$(b16 $T)" = "$NB" ] || stop "G4 rebuilt binary is $(b16 $T), not $NB"
echo "  restored: git diff empty, rebuilt binary $(b16 $T) equals G2's" >> $S
echo "DH16_DONE $(date -u +%FT%TZ)" >> $S
