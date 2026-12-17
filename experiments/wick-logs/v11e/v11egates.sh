#!/usr/bin/env bash
# V11-E gates G1-G4 (Studio 15 Dec), --mem-mode v11e (9) = V11-D with the cubic write gate beta_gate_q8_v11e.
# Usage: v11egates.sh HEAD. Exits at the first failed gate (GATES_STOPPED); GATES_PASS only when every gate below held.
# Nothing is repaired here: the only edits are the planted defects, and each is reverted with git checkout.
#   G1 all 48 PR 18 GPU kernels identical (PTX, up to symbol names/labels); --fwd-check modes 1-9 at 4 shapes x 50 repeats;
#      mode 0 smokes byte-for-byte PR 18; every mode 1-8 smoke GPU == CPU == disk (hashes reported, not gated)
#   G2 core unit tests + V11-E smoke GPU == CPU == reload, twice, identical file sha, different from the V11-D smoke
#   G3 planted forward defect A: CPU mode 9 uses the V11-D gate beta_gate_q8 -> parity must fail; restore, rebuild
#   G4 paired gradcheck V11-D vs V11-E (3 seeds x 256 directions, bars in run_grad_check_paired); the single-seed
#      --grad-check is logged, and stops only on non-finite gradients, unused-input leaks or a clamp-stats mismatch
#      planted backward defect B: mode 9 uses the V11-D gate derivative -> >= 6 gated z_in checks must newly fail;
#      restore, rebuild, binary sha == G2 binary, smoke sha == G2 smoke
#   Then G5 and the runs: exec v11erun.sh.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; O=$R/v11-runs; S=$O/gates-e.log; W=$R/v11e
TB=$W/uor-r4-native/target/release/uor-r4-cuda-train
M=$W/uor-r4-native/crates/uor-r4-core/src/model.rs; K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
stop() { echo "STOPPED: $1" >> $S; git -C $W checkout -- $M $K; echo GATES_STOPPED >> $S; exit 1; }
bsha() { sha256sum $TB | cut -c1-16; }
build() { (cd $W/uor-r4-native && nice -n 10 cargo build -q --release -p uor-r4-cuda-train) >> $O/build-e.log 2>&1; local e=$?; echo "build-$1 exit=$e binary $(bsha)" >> $S; [ $e = 0 ] || stop "build $1"; }
sm() { # name flags -> sha and parity line; returns the trainer's exit code
  rm -f $O/smokee-$1.uor-lut; (cd $O && $TB --gate1 --smoke-test $2 --out $O/smokee-$1.uor-lut > $O/smokee-$1.log 2>&1); local e=$?
  echo "smoke-$1 exit=$e sha=$(sha $1) | $(grep -m1 -oE 'BIT-EXACT|FULL-MODEL PARITY FAILURE[^"]*' $O/smokee-$1.log) $(grep -m1 BIT-EXACT $O/smokee-$1.log | grep -o 'checksum=0x[0-9a-f]*')" >> $S; return $e; }
sha() { sha256sum $O/smokee-$1.uor-lut 2>/dev/null | cut -c1-16; }
clean() { [ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree not clean ($1)"; }
echo "=== $(date -u +%FT%TZ) branch $(git -C $W rev-parse --short HEAD) diff $(git -C $W diff | wc -l)" >> $S
[ "$(git -C $W rev-parse --short HEAD)" = "$1" ] || stop "head is not $1"
clean start
build start; BIN=$(bsha)
for p in kqprobe recallprobe recallgen; do (cd $W/experiments/wick-logs/$p && cargo build -q --release) >> $O/build-e.log 2>&1 || stop "build $p"; done
Q="--carrier-exact-bwd --norm-true-scale"
echo "--- G1 legacy kernels, forward determinism, legacy smokes" >> $S
A=$R/v11d/uor-r4-native/target/release/uor-r4-cuda-train
[ "$(sha256sum $A | cut -c1-16)" = 3783402044f10f17 ] && [ "$(git -C $R/v11d diff | wc -l)" = 0 ] || stop "G1 PR 18 binary is not 3783402044f10f17"
G=$O/g1e; mkdir -p $G
ptx() { find $R/$1/uor-r4-native/target/release/build -name uor_r4_gate1.ptx -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2; }
for v in v11d v11e; do rm -rf $G/k_$v; mkdir $G/k_$v; awk -v d=$G/k_$v '/^\.visible \.entry|^\.entry/ {n=$0; sub(/.*\.entry /,"",n); sub(/\(.*/,"",n); f=d"/"n} f{print > f} /^}/{if(f){close(f); f=""}}' $(ptx $v); done
# The new template flag appears in the mangled names of __shared__ variables as a fourth argument (ELb0E for old kernels).
norm() { sed -E 's/(hopf_qkn_seq_(fwd|bwd)_bodyILi[0-9]+ELb[01]ELb[01])ELb0E/\1E/g; s/__local_depot[0-9]+/__local_depot/g; s/L__BB[0-9]+_/L__BB_/g' $1; }
same=0; df=""; for k in $(ls $G/k_v11d | LC_ALL=C sort); do cmp -s <(norm $G/k_v11d/$k) <(norm $G/k_v11e/$k) && same=$((same+1)) || df="$df $k"; done
new=$(comm -13 <(ls $G/k_v11d | LC_ALL=C sort) <(ls $G/k_v11e | LC_ALL=C sort) | tr '\n' ' ')
echo "  G1 PTX: $same of $(ls $G/k_v11d | wc -l) PR 18 kernels identical; changed:${df:- none}; new: $new" >> $S
[ "$same" = 48 ] && [ -z "$df" ] && [ "$new" = "hopf_qkn_seq_bwd_dk16_gate_q10_l3_kernel hopf_qkn_seq_fwd_dk16_gate_q10_l3_kernel " ] || stop "G1 PTX"
$TB --fwd-check --tier 6m > $O/fwdcheck-e.log 2>&1; e=$?; sed 's/^/  /' $O/fwdcheck-e.log | cut -c1-230 >> $S
[ $e = 0 ] && [ "$(grep -c ' 50/50 repeats bit-identical' $O/fwdcheck-e.log)" = 36 ] || stop "G1 forward determinism"
for a in "plain:8a470c28c5e1a58b:" "nts:2606804a8d53beb5:--norm-true-scale" "exact:f4a721de55c5fd92:$Q" \
         "d1:41ef18ef987e16c8:$Q --mem-mode d1" "d2:4e006dd14270e343:$Q --mem-mode d2" "s1:404712997d015117:$Q --mem-mode d2_kshift" \
         "s2:dfe23955fc145b89:$Q --mem-mode d2_kshift_tied" "v11a:962beeadb3273d1f:$Q --mem-mode v11a" "v11b:69f975eaf053c086:$Q --mem-mode v11b" \
         "v11c:7b79e2c57a5f98d4:$Q --mem-mode v11c" "v11d:cdec8cb106ae8cb1:$Q --mem-mode v11d"; do
  n=${a%%:*}; r=${a#*:}; want=${r%%:*}; f=${r#*:}
  sm $n "$f" || stop "G1 $n exit"; grep -q BIT-EXACT $O/smokee-$n.log || stop "G1 $n not bit-exact"; got=$(sha $n)
  echo "  G1 $n PR 18 $want got $got $([ $got = $want ] && echo same || echo DIFFERENT)" >> $S
  case $n in plain|nts|exact) [ "$got" = "$want" ] || stop "G1 mode 0 $n differs from PR 18";; esac
done
echo "--- G2 core unit tests + V11-E smoke parity" >> $S
(cd $W/uor-r4-native && RUST_MIN_STACK=33554432 cargo test --release -p uor-r4-core) > $O/coretest-e.log 2>&1; e=$?
grep -E "v11[bcde]_|^test result" $O/coretest-e.log >> $S; [ $e = 0 ] || stop "core tests"
for t in v11e_cubic_gate_is_antisymmetric_monotone_and_hits_the_spec_points v11e_matches_v11d_at_a_zero_gate_and_differs_otherwise; do grep -q "$t ... ok" $O/coretest-e.log || stop "G2 $t did not run"; done
for r in 1 2; do sm v11e-$r "$Q --mem-mode v11e" || stop "G2 v11e smoke $r"; grep -q BIT-EXACT $O/smokee-v11e-$r.log || stop "G2 no BIT-EXACT $r"; done
[ "$(sha v11e-1)" = "$(sha v11e-2)" ] || stop "G2 the two V11-E smoke files differ"
[ "$(sha v11e-1)" != "$(sha v11d)" ] || stop "V11-E smoke equals V11-D (cubic gate not active)"
[ "$(bsha)" = "$BIN" ] || stop "trainer binary changed during G2"
plant() { perl -0pi -e "$2" $1; local n=$(git -C $W diff | grep -cE '^[-+][^-+]'); echo "planted: $n changed lines" >> $S; git -C $W diff -U0 | grep -E '^[-+][^-+]' >> $S; [ $n = 2 ] || stop "defect not planted"; }
echo "--- G3 planted defect A: CPU mode 9 = the V11-D gate beta_gate_q8" >> $S
plant $M 's/beta_gate_q8_v11e\(state\.q_proj\[h\]\)/beta_gate_q8(state.q_proj[h])/'
build defA; sm defA "$Q --mem-mode v11e" && stop "G3 defect A was not caught"
grep -q "PARITY FAILURE" $O/smokee-defA.log || stop "G3 defect A failed without a parity failure"
git -C $W checkout -- $M; clean "after G3"
build after-G3; [ "$(bsha)" = "$BIN" ] || stop "G3 clean rebuild is not $BIN"
MISS=""; echo "--- G4 gradcheck (single seed, 24 directions: logged)" >> $S
$TB --grad-check --tier 6m > $O/gradcheck-e.log 2>&1; e=$?; echo "gradcheck exit=$e | $(grep RESULT $O/gradcheck-e.log)" >> $S; [ $e = 0 ] || stop "G4 gradcheck exit"
grep -E "cos/flip summary|strict cos summary" $O/gradcheck-e.log >> $S
fl() { sed -n '/RESULT/,$p' $1 | grep '^\[GRADCHECK\]   ' | grep -v 'QKN V11E'; }
cmp -s <(fl $O/gradcheck-d.log) <(fl $O/gradcheck-e.log) && echo "  modes 0-8: same outside-tolerance list as PR 18, $(fl $O/gradcheck-e.log | wc -l) lines" >> $S || { echo "  modes 0-8: list differs from PR 18 (logged only)" >> $S; diff <(fl $O/gradcheck-d.log) <(fl $O/gradcheck-e.log) >> $S; }
sed -n '/RESULT/,$p' $O/gradcheck-e.log | grep "QKN V11E" >> $S
[ "$(sed -n '/QKN V11E scenario/,$p' $O/gradcheck-e.log | grep -cE ' cos -?[0-9.]+ flips ')" = 33 ] || stop "G4 expected 33 V11E check lines"
grep -q "MISMATCH" $O/gradcheck-e.log && MISS="$MISS clamp-stats"
[ "$(sed -n '/RESULT/,$p' $O/gradcheck-e.log | grep "QKN V11E" | grep -vc slope)" = 0 ] || MISS="$MISS v11e-nonfinite-or-unused-input"
[ -z "$MISS" ] || stop "G4 missed:$MISS"
echo "--- G4 paired V11-D vs V11-E" >> $S
$TB --grad-check-paired --tier 6m > $O/gradcheck-e-paired.log 2>&1; e=$?; echo "paired exit=$e" >> $S
grep -vE "^$" $O/gradcheck-e-paired.log >> $S
[ $e = 0 ] && grep -q "^\[PAIRED\] RESULT: PASS" $O/gradcheck-e-paired.log && [ "$(grep -c 'PAIRED\] seed .* summary: .*/27 .*/27 ' $O/gradcheck-e-paired.log)" = 3 ] || stop "G4 paired check"
echo "--- G4 planted defect B: mode 9 backward = the V11-D gate derivative 256*32/(64+|z|)^2" >> $S
plant $K 's/\(384\.0f \* r \* r \* r \/ den\)/(256.0f * 32.0f \/ ((den - 64.0f) * (den - 64.0f)))/'
build defB; $TB --grad-check-paired --tier 6m > $O/gradcheck-e-defB.log 2>&1; echo "paired-defB exit=$? | $(grep RESULT $O/gradcheck-e-defB.log)" >> $S
grep '^\[PAIRED\]   ' $O/gradcheck-e-defB.log >> $S
# Clean code passes every gated z_in check (required above), so each z_in failure here is new.
z=$(grep '^\[PAIRED\]   ' $O/gradcheck-e-defB.log | grep -c "z_in h="); echo "defect B: $z of 18 gated z_in checks fail that pass on clean code (bar 6)" >> $S
[ "$z" -ge 6 ] || stop "G4 defect B was not caught sharply"
git -C $W checkout -- $K; clean "after G4"
build final; [ "$(bsha)" = "$BIN" ] || stop "final rebuild is not the G2 binary $BIN"
sm v11e-final "$Q --mem-mode v11e" || stop "final smoke"; [ "$(sha v11e-final)" = "$(sha v11e-1)" ] || stop "final smoke differs from the G2 smoke"
echo "GATES_PASS $(date -u +%FT%TZ) binary $BIN smoke $(sha v11e-1)" >> $S
exec bash $O/v11erun.sh $1 $BIN
