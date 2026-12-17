#!/usr/bin/env bash
# Gates for V11-F, the per-head gate bias (--mem-mode v11f = 10). Usage: v11fgates.sh HEAD
#   ref = PR 21 (worktree v11dh16, trainer 6d240ea5b1d28761) and its logs in v11dh16-runs
#   G1 PTX: all 50 PR 21 kernels identical, only the 2 bias kernels new; --fwd-check 40 cases x 50 repeats;
#      --mem-equiv: modes 1-9 equal PR 21, mode 10 with zero bias equals mode 9; mode 0-9 smokes equal PR 21's file hashes
#   G2 core tests; mode 10 smoke GPU == CPU == disk, twice (the second with --diag-every 20 --clip-norm 1e30, which clips nothing, to show the learned biases)
#   G3 planted defect A: the CPU ignores the bias -> the parity check must fail; restore, rebuilt binary equals G2's
#   G4 --grad-check-paired (mode 9 vs 10, random biases) must PASS, with the V11-E column equal to PR 21's log; planted
#      defect B: no sqrt(d_head) in the bias gradient -> all 18 gated bias checks must fail; restore, binary equals G2's
#   G5 100 steps of mode 10 at 6 x 2048: peak VRAM <= 21504 MiB; probes with 0 self-check mismatches; the new probes
#      reproduce PR 21's probe logs on its checkpoint
# Any failure stops the script; nothing is repaired.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; P=$R/v11dh16-runs; O=$R/v11f-runs; mkdir -p $O; S=$O/gates-f.log; W=$R/v11f
K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu; M=$W/uor-r4-native/crates/uor-r4-core/src/model.rs
T=$W/uor-r4-native/target/release/uor-r4-cuda-train; WL=$W/experiments/wick-logs
stop() { echo "STOPPED: $1" >> $S; git -C $W checkout -- $K $M; echo V11F_STOPPED >> $S; exit 1; }
b16() { sha256sum $1 2>/dev/null | cut -c1-16; }
build() { (cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1 || stop "build $1"; }
clean() { [ "$(git -C $W diff | wc -l)" = 0 ] || stop "git diff not empty ($1)"; }
sm() { rm -f $O/smoke-$1.uor-lut; (cd $O && $T --gate1 --smoke-test $2 --out $O/smoke-$1.uor-lut > $O/smoke-$1.log 2>&1); }
plant() { perl -0pi -e "$2" $1; local n; n=$(git -C $W diff -U0 | grep -E '^[-+][^-+]' | tee -a $S | wc -l); [ "$n" = 2 ] || stop "defect not planted ($n lines)"; }
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$1" ] || stop "head is not $1"; clean start
pgrep -x uor-r4-cuda-tra > /dev/null && stop "a trainer is running"
[ "$(b16 $R/v11dh16/uor-r4-native/target/release/uor-r4-cuda-train)" = 6d240ea5b1d28761 ] || stop "PR 21 trainer"
build start; NB=$(b16 $T)
for p in kqprobe recallprobe; do (cd $WL/$p && cargo build -q --release) >> $O/build.log 2>&1 || stop "build $p"; done
KQ=$WL/kqprobe/target/release/kqprobe; RP=$WL/recallprobe/target/release/recallprobe
echo "=== $(date -u +%FT%TZ) head $1 trainer $NB kqprobe $(b16 $KQ) recallprobe $(b16 $RP)" >> $S
echo "--- G1 PTX" >> $S
ptx() { find $R/$1/uor-r4-native/target/release/build -name uor_r4_gate1.ptx -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2; }
for v in v11dh16 v11f; do rm -rf $O/k_$v; mkdir $O/k_$v; awk -v d=$O/k_$v '/^\.visible \.entry|^\.entry/ {n=$0; sub(/.*\.entry /,"",n); sub(/\(.*/,"",n); f=d"/"n} f{print > f} /^}/{if(f){close(f); f=""}}' $(ptx $v); done
# The new template flag appears in mangled names as a fourth bool (Lb0E in every old kernel).
norm() { sed -E 's/(hopf_qkn_seq_(fwd|bwd)_bodyILi[0-9]+ELb[01]ELb[01]ELb[01])ELb0E/\1E/g; s/__local_depot[0-9]+/__local_depot/g; s/L__BB[0-9]+_/L__BB_/g' $1; }
same=0; df=""; for k in $(ls $O/k_v11dh16); do cmp -s <(norm $O/k_v11dh16/$k) <(norm $O/k_v11f/$k) && same=$((same+1)) || df="$df $k"; done
new=$(comm -13 <(ls $O/k_v11dh16 | LC_ALL=C sort) <(ls $O/k_v11f | LC_ALL=C sort) | tr '\n' ' ')
echo "  $same of $(ls $O/k_v11dh16 | wc -l) PR 21 kernels identical; changed:${df:- none}; new: $new" >> $S
[ "$same" = 50 ] && [ -z "$df" ] && [ "$new" = "hopf_qkn_seq_bwd_dk16_gate_q10_l3_bias_kernel hopf_qkn_seq_fwd_dk16_gate_q10_l3_bias_kernel " ] || stop "G1 kernels"
# w_sh_q storage: no mode 6-9 memory kernel may load its w_sh_q argument (forward) or grad_w_sh_q argument (backward).
for d in fwd:8 bwd:13; do for k in dk16 dk16_gate dk16_gate_q10 dk16_gate_q10_l3 dk16_gate_q10_l3_bias; do
  n=$(grep -cE "ld\.param.*hopf_qkn_seq_${d%%:*}_${k}_kernel_param_${d##*:}\]" $O/k_v11f/hopf_qkn_seq_${d%%:*}_${k}_kernel)
  echo "  ${d%%:*} $k loads its w_sh_q argument $n times" >> $S
  case $k in *bias) [ "$n" -gt 0 ];; *) [ "$n" = 0 ];; esac || stop "G1 w_sh_q use in $k"; done; done
$T --fwd-check --tier 6m > $O/fwdcheck.log 2>&1; e=$?; n=$(grep -c ' 50/50 repeats bit-identical' $O/fwdcheck.log); echo "--- G1 fwd-check exit=$e | $n of 40 cases 50/50 (mode 10: $(grep -c 'mode 10 .* 50/50 repeats' $O/fwdcheck.log) of 4)" >> $S
[ $e = 0 ] && [ "$n" = 40 ] || stop "G1 fwd-check"
$T --mem-equiv --tier 6m > $O/equiv.log 2>&1 || stop "G1 mem-equiv"
ln() { grep -E "^\[(EQUIV|GT4)\] (fwd|bwd) mode $2 " $1; }
ol=$(grep -cE "^\[(EQUIV|GT4)\] (fwd|bwd)" $P/equiv.log); dl=$(diff <(ln $P/equiv.log '[1-9]') <(ln $O/equiv.log '[1-9]') | grep -c '^[<>]')
n9=$(ln $O/equiv.log 9 | wc -l); d9=$(diff <(ln $O/equiv.log 9) <(ln $O/equiv.log 10b0 | sed 's/mode 10b0/mode 9/') | grep -c '^[<>]'); dr=$(diff <(ln $O/equiv.log 9 | cut -d: -f2-) <(ln $O/equiv.log 10 | cut -d: -f2-) | grep -c '^>')
echo "--- G1 mem-equiv: modes 1-9, $ol PR 21 lines, $dl differ | mode 10 with zero bias against mode 9, $n9 lines, $d9 differ | mode 10 with random biases, $dr lines differ (must be > 0)" >> $S
grep '^\[BIAS\]' $O/equiv.log | sed 's/^/  /' >> $S
[ "$ol" = 180 ] && [ "$dl" = 0 ] && [ "$n9" = 20 ] && [ "$d9" = 0 ] && [ "$dr" -gt 0 ] && [ "$(grep -c '^\[BIAS\]' $O/equiv.log)" = 16 ] || stop "G1 mem-equiv"
echo "--- G1 smokes, modes 0-9" >> $S
Q="--carrier-exact-bwd --norm-true-scale"
for a in "plain:8a470c28c5e1a58b:" "nts:2606804a8d53beb5:--norm-true-scale" "exact:f4a721de55c5fd92:$Q" "d1:41ef18ef987e16c8:$Q --mem-mode d1" "d2:4e006dd14270e343:$Q --mem-mode d2" \
         "s1:404712997d015117:$Q --mem-mode d2_kshift" "s2:dfe23955fc145b89:$Q --mem-mode d2_kshift_tied" "v11a:962beeadb3273d1f:$Q --mem-mode v11a" "v11b:69f975eaf053c086:$Q --mem-mode v11b" \
         "v11c:7b79e2c57a5f98d4:$Q --mem-mode v11c" "v11d:cdec8cb106ae8cb1:$Q --mem-mode v11d" "v11e:0e5dd7d72513ee51:$Q --mem-mode v11e"; do
  n=${a%%:*}; r=${a#*:}; want=${r%%:*}; f=${r#*:}; sm $n "$f"; e=$?; got=$(b16 $O/smoke-$n.uor-lut)
  echo "  $n exit=$e | $(grep -m1 -oE 'BIT-EXACT|FULL-MODEL PARITY FAILURE[^"]*' $O/smoke-$n.log) | file $got $([ "$got" = "$want" ] && echo same || echo "DIFFERENT from $want")" >> $S
  [ $e = 0 ] && grep -q BIT-EXACT $O/smoke-$n.log && [ "$got" = "$want" ] || stop "G1 smoke $n"
done
echo "--- G2 core tests and mode 10 smokes" >> $S
(cd $W/uor-r4-native && RUST_MIN_STACK=67108864 cargo test --release -p uor-r4-core) > $O/coretest.log 2>&1; e=$?
grep -E "v11f_|w_sh_q_|^test result" $O/coretest.log | sed 's/^/  /' >> $S; [ $e = 0 ] || stop "G2 core tests"
for t in v11f_gate_bias_rounds_half_away_clamps_and_round_trips v11f_bias_survives_the_file_and_adds_no_bytes v11f_matches_v11e_at_zero_bias_and_differs_otherwise w_sh_q_has_no_effect_in_modes_6_to_9; do grep -q "$t ... ok" $O/coretest.log || stop "G2 $t did not run"; done
[ "$(b16 $T)" = "$NB" ] || stop "G2 trainer binary changed"
sm v11f "$Q --mem-mode v11f"; e=$?; sm v11f-diag "$Q --mem-mode v11f --diag-every 20 --clip-norm 1e30"; e2=$?; FS=$(b16 $O/smoke-v11f.uor-lut)
echo "  v11f exit=$e $(grep -m1 BIT-EXACT $O/smoke-v11f.log | cut -c1-160) | file $FS | second run exit=$e2 file $(b16 $O/smoke-v11f-diag.uor-lut)" >> $S
g=$(grep '^\[GATEBIAS' $O/smoke-v11f-diag.log | tail -1); echo "  $g" >> $S
[ $e = 0 ] && [ $e2 = 0 ] && grep -q BIT-EXACT $O/smoke-v11f.log && grep -q BIT-EXACT $O/smoke-v11f-diag.log || stop "G2 v11f smoke"
[ "$FS" = "$(b16 $O/smoke-v11f-diag.uor-lut)" ] && [ "$FS" != 0e5dd7d72513ee51 ] || stop "G2 v11f smoke files"
sed 's/.*this step: //; s/b[0-9]* \[//g' <<< "$g" | grep -qE '[1-9]' || stop "G2 the learned biases are all zero"
echo "--- G3 planted defect A: the CPU model ignores the bias" >> $S
plant $M 's/gate_z_eff\(state\.q_proj\[h\], blk\.w_sh_q\[h\]\)/gate_z_eff(state.q_proj[h], 0)/'
build defA; sm defA "$Q --mem-mode v11f" && stop "G3 defect A was not caught"
echo "  caught: $(grep -m1 -E 'PARITY FAILURE' $O/smoke-defA.log | cut -c1-200)" >> $S; grep -q "PARITY FAILURE" $O/smoke-defA.log || stop "G3 failed without a parity failure"
git -C $W checkout -- $M; clean G3; build after-G3; [ "$(b16 $T)" = "$NB" ] || stop "G3 clean rebuild is $(b16 $T), not $NB"
echo "  restored: git diff empty, rebuilt binary $(b16 $T) equals G2's" >> $S
echo "--- G4 gradcheck" >> $S
$T --grad-check-paired --tier 6m > $O/gradcheck-paired.log 2>&1; e=$?
col() { grep -E '^  (input|b[01]) ' $1 | grep -v gate_bias | awk -F'|' -v c=$2 '{l=$1; if(c==1){sub(/ +[-0-9.]+ +[-+][0-9.]+ +[-0-9.]+ +[0-9]+ *$/,"",l); v=$1; sub(/.*(h=[0-9]+|carrier|w_conv|w_sh_out| v| k) +/,"",v)}else{sub(/ +[-0-9.]+ +[-+][0-9.]+ +[-0-9.]+ +[0-9]+ *$/,"",l); v=$2} gsub(/ +/," ",v); gsub(/^ | $/,"",v); gsub(/ +$/,"",l); print l": "v}'; }
col $P/gradcheck-paired.log 2 > $O/e-col-pr21.txt; col $O/gradcheck-paired.log 1 > $O/e-col-new.txt
echo "  paired exit=$e | $(grep RESULT $O/gradcheck-paired.log) | V11-E column: $(wc -l < $O/e-col-new.txt) checks, $(diff $O/e-col-pr21.txt $O/e-col-new.txt | grep -c '^>') differ from PR 21's log" >> $S
grep -E '^\[PAIRED\] (seed .* summary|  )|^\[PAIRED\]   |gate_bias h=16' $O/gradcheck-paired.log | sed 's/^/  /' >> $S
[ $e = 0 ] && grep -q '^\[PAIRED\] RESULT: PASS' $O/gradcheck-paired.log && [ "$(grep -c 'gate_bias h=16' $O/gradcheck-paired.log)" = 18 ] || stop "G4 paired gradcheck"
$T --grad-check --tier 6m > $O/gradcheck-single.log 2>&1; echo "  single exit=$? | $(grep RESULT $O/gradcheck-single.log | head -1) | lines changed from PR 21: $(diff $P/gradcheck-single.log $O/gradcheck-single.log | grep -c '^>')" >> $S
echo "--- G4 planted defect B: the bias gradient without sqrt(d_head)" >> $S
plant $K 's/sqrtf\(static_cast<float>\(d_head\)\) \* fminf\(fmaxf\(dz/fminf(fmaxf(dz/'
build defB; $T --grad-check-paired --tier 6m > $O/gradcheck-defB.log 2>&1
n=$(grep 'gate_bias h=16' $O/gradcheck-defB.log | grep -c FAIL); m=$(grep -E '^\[PAIRED\]   ' $O/gradcheck-defB.log | grep -vc gate_bias)
echo "  $(grep RESULT $O/gradcheck-defB.log) | gated bias checks failing $n of 18, other misses $m | $(grep -m1 'gate_bias h=16' $O/gradcheck-defB.log | tr -s ' ')" >> $S
git -C $W checkout -- $K; clean G4; build after-G4
[ "$n" = 18 ] && [ "$m" = 0 ] || stop "G4 defect B was not caught cleanly"
[ "$(b16 $T)" = "$NB" ] || stop "G4 clean rebuild is $(b16 $T), not $NB"
sm v11f-final "$Q --mem-mode v11f"; [ "$(b16 $O/smoke-v11f-final.uor-lut)" = "$FS" ] || stop "G4 final smoke differs"
echo "  restored: git diff empty, rebuilt binary $(b16 $T) and smoke $FS equal G2's" >> $S
echo "--- G5 VRAM and probes" >> $S
V11E10K_LIB=1; . $R/v11-runs/v11e10k.sh $1 $NB
S=$O/gates-f.log; O=$R/v11f-runs; W=$R/v11f; S=$O/gates-f.log; T=$W/uor-r4-native/target/release/uor-r4-cuda-train; KQ=$WL/kqprobe/target/release/kqprobe; RP=$WL/recallprobe/target/release/recallprobe
stop() { echo "STOPPED: $1" >> $S; echo V11F_STOPPED >> $S; exit 1; }
MM=v11f; rm -f $O/e-g5.uor-lut $O/peak $O/peak.done
( while [ ! -e $O/peak.done ] && kill -0 $$ 2>/dev/null; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | while IFS=", " read -r gp gm; do grep -qa e-g5.uor-lut /proc/$gp/cmdline 2>/dev/null && echo $gm >> $O/peak; done; sleep 0.5; done ) &
train g5 $RD 2048 100 1000 "$SH"; touch $O/peak.done; wait; PK=$(sort -n $O/peak 2>/dev/null | tail -1); rm -f $O/peak.done
echo "  peak trainer VRAM at 6 x 2048: ${PK:-none} MiB (bar 21504; PR 21 about 13022) | $(grep '^\[GATEBIAS step=  100\]' $O/e-g5.log | cut -c1-300)" >> $S
[ -n "$PK" ] && [ "$PK" -le 21504 ] || stop "G5 VRAM"
probes g5 16,64,512 16,64,512 16
[ "$(grep -c '^\[ZEFF L=512\] ALL' $O/kq-e-g5.log)" = 8 ] || stop "G5 no ZEFF lines"
cp $P/e-dh16.uor-lut $O/e-ref21.uor-lut; MM=v11e; probes ref21 16,64,128,256,512 16,64,512 128
for a in probe kq; do f=$(diff <(grep -v uor-lut $P/$a-e-dh16.log) <(grep -v uor-lut $O/$a-e-ref21.log) | grep -c '^[<>]'); echo "  new $a on PR 21's checkpoint: $f lines differ from PR 21's log ($(wc -l < $O/$a-e-ref21.log) lines)" >> $S; [ "$f" = 0 ] || stop "G5 $a changed on V11-E"; done
rm -f $O/e-ref21.uor-lut
echo "V11F_GATES_DONE $(date -u +%FT%TZ) trainer $NB kqprobe $(b16 $KQ) recallprobe $(b16 $RP)" >> $S
