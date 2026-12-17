#!/usr/bin/env bash
# Gates for the (B, num_heads) grid (docs/v11-next-steps-spec.md section 1). Usage: gridgates.sh NEW_HEAD
#   old  = PR 19's trainer 2cd899552cae8b90; base = the commit before the refactor (old kernels + --mem-equiv); new = the refactor
#   G1 PTX: the 40 non-memory kernels identical to PR 19, only the 10 memory kernels changed; --fwd-check 36 cases x 50 repeats
#      --mem-equiv base vs new: every forward and backward output identical at 1x2048, 24x512, 12x1024, 6x2048, modes 1-9
#      planted defect: head 0 also writes the write-gate columns of d_q (the literal spec) -> --mem-equiv must differ
#   G2 smokes: mode 0 and modes 1-9 GPU == CPU == disk with PR 19's file hashes
#   G3 --grad-check-paired and --grad-check print the same as PR 19's clean run; old is rerun as the noise reference
#   G4 10- and 60-step runs at 6x2048, v11e, old and new: projected 4k <= 30 min, 10k <= 75 min, VRAM <= 21504 MiB
# G1-G3 stop at the first failure and nothing is repaired. A G4 miss is reported, not stopped on.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; P=$R/v11-runs; O=$R/v11grid-runs; mkdir -p $O; S=$O/gates-grid.log; W=$R/v11grid
bin() { echo $R/$1/uor-r4-native/target/release/uor-r4-cuda-train; }
OLD=$(bin v11e); BASE=$(bin v11gridbase); NEW=$(bin v11grid); K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
stop() { echo "STOPPED: $1" >> $S; git -C $W checkout -- $K; echo GRID_STOPPED >> $S; exit 1; }
b16() { sha256sum $1 | cut -c1-16; }
echo "=== $(date -u +%FT%TZ) new head $(git -C $W rev-parse --short=7 HEAD) | old $(b16 $OLD) base $(b16 $BASE) new $(b16 $NEW)" >> $S
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$1" ] && [ "$(git -C $W diff | wc -l)" = 0 ] || stop "grid worktree"
[ "$(git -C $R/v11gridbase rev-parse HEAD)" = "$(git -C $W rev-parse HEAD~1)" ] || stop "base is not the parent commit"
[ "$(b16 $OLD)" = 2cd899552cae8b90 ] || stop "old trainer"
pgrep -x uor-r4-cuda-tra > /dev/null && stop "a trainer is running"
NB=$(b16 $NEW)
echo "--- G1 PTX" >> $S
ptx() { find $R/$1/uor-r4-native/target/release/build -name uor_r4_gate1.ptx -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2; }
for v in v11e v11gridbase v11grid; do rm -rf $O/k_$v; mkdir $O/k_$v; awk -v d=$O/k_$v '/^\.visible \.entry|^\.entry/ {n=$0; sub(/.*\.entry /,"",n); sub(/\(.*/,"",n); f=d"/"n} f{print > f} /^}/{if(f){close(f); f=""}}' $(ptx $v); done
norm() { sed -E 's/__local_depot[0-9]+/__local_depot/g; s/L__BB[0-9]+_/L__BB_/g' $1; }
cmpk() { same=0; df=""; for k in $(ls $O/k_v11e); do cmp -s <(norm $O/k_v11e/$k) <(norm $O/k_$1/$k) && same=$((same+1)) || df="$df $k"; done; echo "  $1: $same of $(ls $O/k_v11e | wc -l) PR 19 kernels identical, $(ls $O/k_$1 | wc -l) in total; changed:${df:- none}" >> $S; }
cmpk v11gridbase; [ "$same" = 50 ] || stop "G1 base kernels"
cmpk v11grid; [ "$same" = 40 ] && [ "$(tr ' ' '\n' <<< "$df" | grep -c '^hopf_qkn_seq_')" = 10 ] && [ "$(ls $O/k_v11grid | wc -l)" = 50 ] || stop "G1 new kernels"
$NEW --fwd-check --tier 6m > $O/fwdcheck-grid.log 2>&1; e=$?; echo "--- G1 fwd-check exit=$e | $(grep -c ' 50/50 repeats bit-identical' $O/fwdcheck-grid.log) of 36 cases 50/50 | $(grep RESULT $O/fwdcheck-grid.log)" >> $S
[ $e = 0 ] && [ "$(grep -c ' 50/50 repeats bit-identical' $O/fwdcheck-grid.log)" = 36 ] || stop "G1 fwd-check"
echo "--- G1 mem-equiv base vs new" >> $S
$BASE --mem-equiv --tier 6m > $O/equiv-base.log 2>&1 || stop "mem-equiv base"
$NEW --mem-equiv --tier 6m > $O/equiv-new.log 2>&1 || stop "mem-equiv new"
ex() { grep '^\[EQUIV\]' $1 | sed -E 's/~[0-9.e+-]+/~/g'; }
nf() { grep '^\[EQUIV\]' $1 | grep -oE '~[0-9.e+-]+' | tr -d '~'; }
rel=$(paste <(nf $O/equiv-base.log) <(nf $O/equiv-new.log) | awk '{d=($1-$2)/($1?$1:1); if(d<0)d=-d; if(d>m)m=d} END{printf "%.2e %d", m, NR}')
nd=$(diff <(ex $O/equiv-base.log) <(ex $O/equiv-new.log) | grep -c '^>')
echo "  $(ex $O/equiv-new.log | grep -c mode) hash lines, $nd differ | summed weight gradients at B > 1: worst relative gap and count $rel | nonzero fuse lines $(grep bwd $O/equiv-new.log | grep -vc 'fuses \[0, 0, 0, 0\]')" >> $S
[ "$(ex $O/equiv-new.log | grep -c mode)" = 108 ] && [ "$nd" = 0 ] && awk -v r="${rel% *}" 'BEGIN{exit !(r<=1e-5)}' || stop "G1 mem-equiv"
echo "--- G2 smokes" >> $S
Q="--carrier-exact-bwd --norm-true-scale"
for a in "plain:8a470c28c5e1a58b:" "nts:2606804a8d53beb5:--norm-true-scale" "exact:f4a721de55c5fd92:$Q" "d1:41ef18ef987e16c8:$Q --mem-mode d1" "d2:4e006dd14270e343:$Q --mem-mode d2" \
         "s1:404712997d015117:$Q --mem-mode d2_kshift" "s2:dfe23955fc145b89:$Q --mem-mode d2_kshift_tied" "v11a:962beeadb3273d1f:$Q --mem-mode v11a" "v11b:69f975eaf053c086:$Q --mem-mode v11b" \
         "v11c:7b79e2c57a5f98d4:$Q --mem-mode v11c" "v11d:cdec8cb106ae8cb1:$Q --mem-mode v11d" "v11e:0e5dd7d72513ee51:$Q --mem-mode v11e"; do
  n=${a%%:*}; r=${a#*:}; want=${r%%:*}; f=${r#*:}; rm -f $O/smoke-$n.uor-lut
  $NEW --gate1 --smoke-test $f --out $O/smoke-$n.uor-lut > $O/smoke-$n.log 2>&1; e=$?; got=$(b16 $O/smoke-$n.uor-lut)
  echo "  $n exit=$e PR 19 $want got $got | $(grep -m1 -oE 'BIT-EXACT|FULL-MODEL PARITY FAILURE[^"]*' $O/smoke-$n.log)" >> $S
  [ $e = 0 ] && grep -q BIT-EXACT $O/smoke-$n.log && [ "$got" = "$want" ] || stop "G2 $n"
done
echo "--- G3 gradcheck" >> $S
for x in paired:--grad-check-paired:gradcheck-e-paired.log single:--grad-check:gradcheck-e.log; do IFS=: read -r n f ref <<< "$x"
  $OLD $f --tier 6m > $O/gradcheck-$n-old.log 2>&1; eo=$?; $NEW $f --tier 6m > $O/gradcheck-$n-new.log 2>&1; en=$?
  d1=$(diff $P/$ref $O/gradcheck-$n-old.log | grep -c '^>'); d2=$(diff $P/$ref $O/gradcheck-$n-new.log | grep -c '^>')
  echo "  $n exit old=$eo new=$en | of $(wc -l < $P/$ref) lines, changed from PR 19's clean run: old rerun $d1, new $d2 | $(grep RESULT $O/gradcheck-$n-new.log | head -1)" >> $S
  [ $eo = $en ] && [ "$d2" -le "$d1" ] || { diff $P/$ref $O/gradcheck-$n-new.log | head -40 >> $S; stop "G3 $n"; }
done
echo "--- planted defect: head 0 also writes the write-gate columns of d_q" >> $S
perl -0pi -e 's/if \(!GATE \|\| col >= num_heads\) (d_q_out)/$1/' $K; echo "  $(git -C $W diff | grep -cE '^[-+][^-+]') changed lines" >> $S
[ "$(git -C $W diff | grep -cE '^[-+][^-+]')" = 2 ] || stop "defect not planted"
(cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1 || stop "defect build"
$NEW --mem-equiv --tier 6m > $O/equiv-defect.log 2>&1; nx=$(diff <(ex $O/equiv-base.log) <(ex $O/equiv-defect.log) | grep -c '^>')
echo "  mem-equiv: $nx hash lines differ (must be > 0); modes: $(diff <(ex $O/equiv-base.log) <(ex $O/equiv-defect.log) | grep '^>' | grep -oE 'mode [0-9]' | sort | uniq -c | tr '\n' ';')" >> $S
git -C $W checkout -- $K; (cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1 || stop "clean rebuild"
[ "$nx" -gt 0 ] || stop "the defect was not caught"
[ "$(b16 $NEW)" = "$NB" ] || stop "clean rebuild is not $NB"
echo "--- G4 timing at 6x2048, v11e" >> $S
B="--gate1 --tier 6m --tokenizer $D/tokenizer.json --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --steps 20000 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20 --mem-mode v11e --batch 6 --seq-len 2048 --w-sh-out-init-q10 2048 --tokens-path $D/recall-interleaved-16-512/train.tokens.u16 --mask-path $D/recall-interleaved-16-512/train.mask.u8 --eval-every 1000 --v10-data recall-interleaved-16-512"
secs() { grep 'DONE TRAIN' $O/t-$1.log | grep -oE 'in [0-9.]+s' | tr -dc '0-9.'; }
run() { local T=$1 n=$2 pk=0 m p e; (cd $O && exec $T $B --stop-at-step $3 --v10-run grid-$n --out $O/t-$n.uor-lut > $O/t-$n.log 2>&1) & p=$!
  while kill -0 $p 2>/dev/null; do m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p=$p '$1==p{print $2}'); [ "${m:-0}" -gt $pk ] && pk=$m; sleep 0.5; done; wait $p; e=$?
  echo "  $n ($3 steps) exit=$e train time $(secs $n) s, peak VRAM $pk MiB | $(grep '^\[V10-EXPORT\]' $O/t-$n.log | grep -oE '(GPU==CPU|disk reload) parity=0x[0-9a-f]+' | tr '\n' ' ')" >> $S; [ $e = 0 ] || stop "G4 $n"
  [ "$(grep '^\[V10-EXPORT\]' $O/t-$n.log | grep -oE 'parity=0x[0-9a-f]+' | sort -u | wc -l)" = 1 ] || stop "G4 $n parity"; }
for v in old:$OLD new:$NEW; do run ${v#*:} ${v%%:*}10 10; run ${v#*:} ${v%%:*}60 60; done
# same projection as PR 19: steps x marginal step time + one whole 10-step time per val pass (17 in 4k, 41 in 10k)
for v in old new; do awk -v v=$v -v a=$(secs ${v}10) -v b=$(secs ${v}60) 'BEGIN{s=(b-a)/50; printf "  %s: %.3f s per step, projected 4k %.1f min (target 30), 10k %.1f min (target 75)\n", v, s, (4000*s+17*a)/60, (10000*s+41*a)/60}' >> $S; done
echo "GRID_DONE $(date -u +%FT%TZ)" >> $S
