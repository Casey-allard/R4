#!/usr/bin/env bash
# Stage 2A gates: the SU(2) key rotor (--mem-mode v11rotor = 11, v11turn = 12). Usage: rotorgates.sh HEAD
#   G0 every kernel of merged main (worktree memmode) is unchanged, only the 8 rotor_* kernels are new; mode 0-10 smokes keep their file hashes
#      (legacy smoke files: main's reference file, or 1 byte differing by at most 2 past byte 128; Studio ruling 17 Dec, G0-STOP2.md)
#   G1/G2 core tests; on V11-F's checkpoint mode 11 with zero weights equals mode 10 at all 2,048 tokens, random weights do not
#   G3/G4 rotor length error <= 1e-8 over 16,384 tokens; matches do not depend on the starting rotor (<= 1e-12 in float64): core tests
#   G5 --grad-check-rotor with random weights in +-64 passes on seeds 0x2A-0x2C (gate bias logged only) and the planted defect fails at h = 8 and 16 in all 12 rotor checks (Studio rulings 17 Dec, G5-STOP.md to G5-STOP3.md; G5 locked after this)
#   G6 --rotor-check: GPU == CPU for dq, q and turned keys, 16 cases x 10 runs; --fwd-check 40 cases x 50
#   G7 smokes and 20-step v10 exports of all three rotor arms: GPU == CPU == disk, mode from the file; planted CPU defect (keys not turned) must fail parity
#   G8 peak VRAM <= 21504 MiB at 24 x 512 and 6 x 2048; step time <= 1.10 x mode 10 at both; probe self-checks 0
# Any failure stops the script; nothing is repaired.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data
G=$1; V11E10K_LIB=1; . $R/v11-runs/v11e10k.sh $G none
W=$R/rotor; O=$R/rotor-runs; mkdir -p $O; S=$O/gates.log; WL=$W/experiments/wick-logs; M=$W/uor-r4-native/crates/uor-r4-core/src/model.rs
T=$W/uor-r4-native/target/release/uor-r4-cuda-train; KQ=$WL/kqprobe/target/release/kqprobe; RP=$WL/recallprobe/target/release/recallprobe
stop() { echo "STOPPED: $1" | tee -a $S; git -C $W checkout -- $M; echo ROTOR_GATES_STOPPED >> $S; exit 1; }
say() { echo "$1" | tee -a $S; }
b16() { sha256sum $1 2>/dev/null | cut -c1-16; }
build() { (cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1 || stop "build $1"; }
sm() { rm -f $O/smoke-$1.uor-lut; (cd $O && $T --gate1 --smoke-test $2 --out $O/smoke-$1.uor-lut > $O/smoke-$1.log 2>&1); }
[ "$(git -C $W rev-parse --short=7 HEAD)" = "$G" ] && [ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree is not a clean $G"
pgrep -x uor-r4-cuda-tra > /dev/null && stop "a trainer is running"
build start; (cd $W/uor-r4-native && cargo build -q --release -p uor-r4-core --example rotor_start_check) >> $O/build.log 2>&1 || stop "build example"
for p in kqprobe recallprobe; do (cd $WL/$p && cargo build -q --release) >> $O/build.log 2>&1 || stop "build $p"; done
NB=$(b16 $T); say "=== $(date -u +%FT%TZ) head $G trainer $NB kqprobe $(b16 $KQ) recallprobe $(b16 $RP)"
ptx() { find $R/$1/uor-r4-native/target/release/build -name uor_r4_gate1.ptx -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2; }
for v in memmode rotor; do rm -rf $O/k_$v; mkdir $O/k_$v; awk -v d=$O/k_$v '/^\.visible \.entry|^\.entry/ {n=$0; sub(/.*\.entry /,"",n); sub(/\(.*/,"",n); f=d"/"n} f{print > f} /^}/{if(f){close(f); f=""}}' $(ptx $v); done
norm() { sed -E 's/__local_depot[0-9]+/__local_depot/g; s/L__BB[0-9]+_/L__BB_/g' $1; }
same=0; df=""; for k in $(ls $O/k_memmode); do cmp -s <(norm $O/k_memmode/$k) <(norm $O/k_rotor/$k) && same=$((same+1)) || df="$df $k"; done
new=$(comm -13 <(ls $O/k_memmode | LC_ALL=C sort) <(ls $O/k_rotor | LC_ALL=C sort) | tr '\n' ' ')
say "G0 $same of $(ls $O/k_memmode | wc -l) kernels of main identical; changed:${df:- none}; new: $new"
[ "$same" = 52 ] && [ -z "$df" ] && [ "$(wc -w <<< "$new")" = 8 ] && ! tr ' ' '\n' <<< "$new" | grep -v '^$' | grep -qv '^rotor_' || stop "G0 kernels"
Q="--carrier-exact-bwd --norm-true-scale"
# Legacy smokes (Studio ruling 17 Dec, G0-STOP2.md): exit 0, BIT-EXACT, parity checksum, train NLL start and end, post-training val NLL,
# file size and bytes 0..127 equal main's reference run; the rest equals the reference file or differs in 1 byte by at most 2.
# References: main's runs in rotor-runs/smokeset, copied to rotor-runs/g0ref; S1's pre-training val NLL varies on main and is not compared.
REF=$O/g0ref
key() { echo "$(grep -m1 -o BIT-EXACT $1) $(grep -m1 -oE 'checksum=0x[0-9a-f]+' $1) $(grep 'DONE TRAIN' $1 | grep -oE 'train NLL [0-9.]+ -> [0-9.]+') val-after $(grep 'DONE TRAIN' $1 | grep -oE 'val NLL [0-9.]+ -> [0-9.]+' | sed 's/.*-> //')"; }
for a in "plain:8a470c28c5e1a58b:" "nts:2606804a8d53beb5:--norm-true-scale" "exact:f4a721de55c5fd92:$Q" "d1:41ef18ef987e16c8:$Q --mem-mode d1" "d2:4e006dd14270e343:$Q --mem-mode d2" \
         "s1:404712997d015117:$Q --mem-mode d2_kshift" "s2:dfe23955fc145b89:$Q --mem-mode d2_kshift_tied" "v11a:962beeadb3273d1f:$Q --mem-mode v11a" "v11b:69f975eaf053c086:$Q --mem-mode v11b" \
         "v11c:7b79e2c57a5f98d4:$Q --mem-mode v11c" "v11d:cdec8cb106ae8cb1:$Q --mem-mode v11d" "v11e:0e5dd7d72513ee51:$Q --mem-mode v11e" "v11f:e94d4c628e879a7b:$Q --mem-mode v11f"; do
  n=${a%%:*}; r=${a#*:}; want=${r%%:*}; f=${r#*:}; rf=$REF/$n-$want.uor-lut; rl=$REF/$n-$want.log
  [ "$(b16 $rf)" = "$want" ] && [ -s $rl ] || stop "G0 reference of $n is missing or changed"
  sm $n "$f"; e=$?; got=$(b16 $O/smoke-$n.uor-lut); k=$(key $O/smoke-$n.log); kr=$(key $rl)
  [ $e = 0 ] && grep -q BIT-EXACT $O/smoke-$n.log && [ -n "$got" ] || stop "G0 smoke $n: exit=$e $(grep -m1 -o BIT-EXACT $O/smoke-$n.log)"
  [ "$k" = "$kr" ] && [ "$(wc -w <<< "$k")" = 9 ] || stop "G0 smoke $n: [$k] is not the reference [$kr]"
  [ "$(stat -c %s $O/smoke-$n.uor-lut)" = "$(stat -c %s $rf)" ] || stop "G0 smoke $n: file size $(stat -c %s $O/smoke-$n.uor-lut), reference $(stat -c %s $rf)"
  dl=$(cmp -l $rf $O/smoke-$n.uor-lut); nd=$(grep -c . <<< "$dl")
  if [ "$got" = "$want" ]; then say "  smoke $n exit=0 BIT-EXACT file $got: the reference file | $k"
  elif [ "$nd" = 1 ]; then read -r off o1 o2 <<< "$dl"; b1=$((8#$o1)); b2=$((8#$o2)); dd=$((b1 > b2 ? b1 - b2 : b2 - b1))
    say "  smoke $n exit=0 BIT-EXACT file $got: 1 byte differs from the reference, offset $((off - 1)), reference $b1, this run $b2 | $k"
    [ $((off - 1)) -ge 128 ] && [ $dd -le 2 ] || stop "G0 smoke $n: the byte differs in the header or by more than 2"
  else stop "G0 smoke $n: $nd bytes differ from the reference file"; fi
done
(cd $W/uor-r4-native && RUST_MIN_STACK=67108864 cargo test --release -p uor-r4-core) > $O/coretest.log 2>&1 || stop "core tests"
for t in zero_weights_are_exactly_the_identity length_error_stays_below_1e_8_over_16384_tokens matches_do_not_depend_on_the_starting_rotor rotor_matches_v11f_at_zero_weights_and_differs_otherwise golden_vector_shared_with_the_browser; do grep -q "$t ... ok" $O/coretest.log || stop "core test $t did not run"; done
l=$($W/uor-r4-native/target/release/examples/rotor_start_check $R/memmode-runs/e-f10k.stamped.uor-lut 2048 2>&1) || stop "G1/G2: $l"
say "G1-G4 $(grep '^test result' $O/coretest.log | head -1) | V11-F checkpoint: $l"
$T --grad-check-rotor --tier 6m > $O/gradcheck-rotor.log 2>&1; e=$?
grep -E '^\[ROTORGRAD\] (seed|RESULT|  )' $O/gradcheck-rotor.log | cut -c1-420 | tee -a $S; grep -E "w_rotor h=(8|16)|gate_bias|w_conv" $O/gradcheck-rotor.log | tee -a $S
[ $e = 0 ] && grep -q '^\[ROTORGRAD\] RESULT: PASS' $O/gradcheck-rotor.log || stop "G5 rotor gradient check"
say "G5 pass"
$T --rotor-check --tier 6m > $O/rotorcheck.log 2>&1; e=$?; grep ROTORCHECK $O/rotorcheck.log | cut -c1-260 | tee -a $S; [ $e = 0 ] && grep -q 'RESULT: 0 of 16' $O/rotorcheck.log || stop "G6 rotor check"
$T --fwd-check --tier 6m > $O/fwdcheck.log 2>&1; e=$?; n=$(grep -c ' 50/50 repeats bit-identical' $O/fwdcheck.log); [ $e = 0 ] && [ "$n" = 40 ] || stop "G6 fwd-check $n of 40"
say "G6 pass: rotor 16 of 16 cases, memory kernels $n of 40 cases 50/50"
for a in "a1:--mem-mode v11rotor" "a2:--mem-mode v11rotor --rotor-frozen" "a3:--mem-mode v11turn"; do n=${a%%:*}
  sm $n "$Q ${a#*:} --diag-every 20 --clip-norm 1e30"; e=$?
  say "G7 $n exit=$e $(grep -m1 BIT-EXACT $O/smoke-$n.log | cut -c1-170) | file $(b16 $O/smoke-$n.uor-lut)"; grep -E '^\[ROTOR' $O/smoke-$n.log | tail -1 | cut -c1-330 | tee -a $S
  [ $e = 0 ] && grep -q BIT-EXACT $O/smoke-$n.log || stop "G7 smoke $n"; done
P24="--batch 24 --seq-len 512"
for a in "a1 v11rotor 11 " "a2 v11rotor 11 --rotor-frozen" "a3 v11turn 12 "; do read -r n MM mn fl <<< "$a"; rm -f $O/e-x20$n.uor-lut
  train x20$n clean_direct 2048 20 100000 "$P24 $fl"; l=$(grep "^\[V10-EXPORT\]" $O/e-x20$n.log)
  say "G7 export $n: $(cut -d"|" -f4- <<< "$l" | cut -c1-220) | flags $(od -An -tx1 -j80 -N4 $O/e-x20$n.uor-lut | tr -d " ")"; grep -q "mem_mode=$mn (from the file)" <<< "$l" || stop "G7 mode of $n"; done
perl -0pi -e 's/            crate::rotor::rotate_keys\(state\.s3_states\[b\], &mut state\.k_proj\[\.\.keys\]\);\n//' $M; [ "$(git -C $W diff -U0 | grep -cE '^[-+][^-+]')" = 1 ] || stop "G7 defect not planted"
build defect; sm defect "$Q --mem-mode v11rotor --rotor-frozen --clip-norm 1e30" && stop "G7 the planted CPU defect was not caught"
grep -q 'PARITY FAILURE' $O/smoke-defect.log || stop "G7 the defect run failed for another reason"; say "G7 planted CPU defect caught: $(grep -m1 'PARITY FAILURE' $O/smoke-defect.log | cut -c1-170)"
git -C $W checkout -- $M; [ "$(git -C $W diff | wc -l)" = 0 ] || stop "G7 restore"; build restore; [ "$(b16 $T)" = "$NB" ] || stop "G7 clean rebuild is $(b16 $T), not $NB"
secs() { grep '^\[DONE TRAIN\]' $O/e-$1.log | grep -oE ' in [0-9.]+s' | grep -oE '[0-9.]+'; }
peak() { rm -f $O/peak $O/peak.done $O/e-$1.uor-lut; ( while [ ! -e $O/peak.done ] && kill -0 $$ 2>/dev/null; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | while IFS=", " read -r gp gm; do grep -qa e-$1.uor-lut /proc/$gp/cmdline 2>/dev/null && echo $gm >> $O/peak; done; sleep 0.5; done ) & local w=$!
  train "$@"; touch $O/peak.done; wait $w; PK=$(sort -n $O/peak | tail -1); rm -f $O/peak.done; }
RD=recall-interleaved-16-512
for s in "24x512|clean_direct|$P24" "6x2048|$RD|$SH"; do IFS='|' read -r sn da sh <<< "$s"
  for m in v11f v11rotor; do MM=$m; train t20-$m-$sn $da 2048 20 100000 "$sh"; peak t120-$m-$sn $da 2048 120 100000 "$sh"; [ "$PK" -le 21504 ] || stop "G8 VRAM $PK MiB at $sn"; eval "ms_$m=$(awk -v a=$(secs t20-$m-$sn) -v b=$(secs t120-$m-$sn) 'BEGIN{printf "%.1f", (b-a)*10}')"; pk="$PK"; done
  say "G8 $sn: step $ms_v11f ms in mode 10, $ms_v11rotor ms with the rotor, ratio $(awk -v a=$ms_v11f -v b=$ms_v11rotor 'BEGIN{printf "%.3f", b/a}') (bar 1.10) | peak $pk MiB (bar 21504)"
  awk -v a=$ms_v11f -v b=$ms_v11rotor 'BEGIN{exit !(a>0 && b>0 && b<=1.1*a)}' || stop "G8 step time at $sn"; done
MM=v11rotor; cp $O/e-t120-v11rotor-6x2048.uor-lut $O/e-g8.uor-lut; probes g8 16,64,512 16,64,512 16; grep -E '^\[TURN L=512' $O/kq-e-g8.log | tee -a $S; [ "$(grep -c '^\[TURN L=512' $O/kq-e-g8.log)" = 12 ] || stop "G8 no TURN lines"
echo "ROTOR_GATES_DONE $(date -u +%FT%TZ) trainer $NB kqprobe $(b16 $KQ) recallprobe $(b16 $RP)" | tee -a $S
