#!/usr/bin/env bash
# V11-D gates G1-G4 (Studio 15 Dec), --mem-mode v11d (8) = V11-C + per-head decays in Q10 (HEAD_DECAY_Q10_V11D / 1024).
# Usage: v11dgates.sh HEAD. Exits at the first failed gate (GATES_STOPPED); GATES_PASS only when every gate below held.
# Nothing is repaired here: the only edits are the planted defects, and each is reverted with git checkout.
#   G1 legacy smokes (modes 0..7) vs the PR 17 shas under the rule Studio approved 15 Dec (stated at G1 below)
#   G2 core unit tests + V11-D smoke GPU == CPU == reload, twice, identical file sha, different from the V11-C smoke
#   G3 planted forward defect A: CPU mode 8 decays with HEAD_DECAY_Q8_V6 + decay_q18 -> parity must fail; restore, rebuild
#   G4 gradcheck: all 27 V11D checks and 6 z_in checks inside slope +-20% / corr >= 0.9; strict cos < 0.995 count <= 14/27,
#      lowest cos >= 0.919; legacy outside-tolerance list identical to PR 17 (gradcheck-c.log)
#      planted backward defect B: the V11-D backward decay divided by 256 -> V11D checks must fail; restore, rebuild,
#      binary sha == G2 binary, smoke sha == G2 smoke
#   Then G5 and the runs: exec v11drun.sh.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; O=$R/v11-runs; S=$O/gates-d.log; W=$R/v11d
TB=$W/uor-r4-native/target/release/uor-r4-cuda-train
M=$W/uor-r4-native/crates/uor-r4-core/src/model.rs; K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
stop() { echo "STOPPED: $1" >> $S; git -C $W checkout -- $M $K; echo GATES_STOPPED >> $S; exit 1; }
bsha() { sha256sum $TB | cut -c1-16; }
build() { (cd $W/uor-r4-native && nice -n 10 cargo build -q --release -p uor-r4-cuda-train) >> $O/build-d.log 2>&1; local e=$?; echo "build-$1 exit=$e binary $(bsha)" >> $S; [ $e = 0 ] || stop "build $1"; }
sm() { # name flags -> sha and parity line; returns the trainer's exit code
  rm -f $O/smoked-$1.uor-lut; (cd $O && $TB --gate1 --smoke-test $2 --out $O/smoked-$1.uor-lut > $O/smoked-$1.log 2>&1); local e=$?
  echo "smoke-$1 exit=$e sha=$(sha256sum $O/smoked-$1.uor-lut 2>/dev/null | cut -c1-16) | $(grep -m1 -oE 'BIT-EXACT|FULL-MODEL PARITY FAILURE[^"]*' $O/smoked-$1.log) $(grep -m1 BIT-EXACT $O/smoked-$1.log | grep -o 'checksum=0x[0-9a-f]*')" >> $S; return $e; }
sha() { sha256sum $O/smoked-$1.uor-lut 2>/dev/null | cut -c1-16; }
clean() { [ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree not clean ($1)"; }
[ "$(git -C $W rev-parse --short HEAD)" = "$1" ] || { echo "head is not $1" >> $S; exit 1; }
echo "=== $(date -u +%FT%TZ) branch $(git -C $W rev-parse --short HEAD) diff $(git -C $W diff | wc -l)" >> $S
clean start
build start; BIN=$(bsha)
for p in kqprobe recallprobe recallgen; do (cd $W/experiments/wick-logs/$p && cargo build -q --release) >> $O/build-d.log 2>&1 || stop "build $p"; done
Q="--carrier-exact-bwd --norm-true-scale"
echo "--- G1 legacy smokes vs PR 17" >> $S
# G1 rule approved by Studio 15 Dec: D1 may give either hash PR 17's binary gives; S1 by parity checksum; any other mode
# that misses is rerun 20 times on both unmodified binaries and passes only if V11-D gives no hash PR 17 does not give.
# Every smoke must be GPU == CPU == disk bit-exact. All 46 PR 17 kernels must have the same PTX up to symbol names/labels.
A=$R/v11c/uor-r4-native/target/release/uor-r4-cuda-train
[ "$(sha256sum $A | cut -c1-16)" = edc4aba78e1a03f7 ] && [ "$(git -C $R/v11c diff | wc -l)" = 0 ] || stop "G1 PR 17 binary is not edc4aba78e1a03f7"
G=$O/g1rerun; mkdir -p $G
ptx() { find $R/$1/uor-r4-native/target/release/build -name uor_r4_gate1.ptx -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2; }
for v in v11c v11d; do rm -rf $G/k_$v; mkdir $G/k_$v; awk -v d=$G/k_$v '/^\.visible \.entry|^\.entry/ {n=$0; sub(/.*\.entry /,"",n); sub(/\(.*/,"",n); f=d"/"n} f{print > f} /^}/{if(f){close(f); f=""}}' $(ptx $v); done
norm() { sed -E 's/(hopf_qkn_seq_(fwd|bwd)_bodyILi[0-9]+ELb[01])ELb0E/\1E/g; s/__local_depot[0-9]+/__local_depot/g; s/L__BB[0-9]+_/L__BB_/g' $1; }
same=0; for k in $(ls $G/k_v11c); do cmp -s <(norm $G/k_v11c/$k) <(norm $G/k_v11d/$k) && same=$((same+1)); done
echo "  G1 PTX: $same of $(ls $G/k_v11c | wc -l) PR 17 kernels identical" >> $S
[ "$same" = 46 ] && [ "$(ls $G/k_v11c | wc -l)" = 46 ] || stop "G1 legacy kernel PTX differs"
rerun() { # name flags first-hash: both binaries 20 times; 0 when every V11-D hash is also a PR 17 hash
  local v T i; : > $G/$1.A; echo "$3" > $G/$1.B
  for i in $(seq 1 20); do for v in A B; do T=$A; [ $v = B ] && T=$TB
    (cd $G && $T --gate1 --smoke-test $2 --out $G/r.uor-lut > $G/r.log 2>&1) && grep -q BIT-EXACT $G/r.log || stop "G1 rerun $1 $v$i not bit-exact"
    sha256sum $G/r.uor-lut | cut -c1-16 >> $G/$1.$v; done; done
  for v in A B; do echo "  G1 rerun $1 $v: $(sort $G/$1.$v | uniq -c | awk '{printf "%s x%s  ", $2, $1}')" >> $S; done
  [ -z "$(comm -13 <(sort -u $G/$1.A) <(sort -u $G/$1.B))" ]; }
for a in "plain:8a470c28c5e1a58b:" "nts:2606804a8d53beb5:--norm-true-scale" "exact:f4a721de55c5fd92:$Q" "d1:41ef18ef987e16c8:$Q --mem-mode d1" \
         "d2:4e006dd14270e343:$Q --mem-mode d2" "s1:0x890d0e3d49b37bfa:$Q --mem-mode d2_kshift" "s2:dfe23955fc145b89:$Q --mem-mode d2_kshift_tied" \
         "v11a:962beeadb3273d1f:$Q --mem-mode v11a" "v11b:69f975eaf053c086:$Q --mem-mode v11b" "v11c:7b79e2c57a5f98d4:$Q --mem-mode v11c"; do
  n=${a%%:*}; r=${a#*:}; want=${r%%:*}; f=${r#*:}
  sm $n "$f" || stop "G1 $n exit"; grep -q BIT-EXACT $O/smoked-$n.log || stop "G1 $n not bit-exact"; got=$(sha $n)
  [ $n = s1 ] && got=$(grep -m1 BIT-EXACT $O/smoked-s1.log | grep -o '0x[0-9a-f]*' | head -1)
  echo "  G1 $n want $want got $got" >> $S; [ "$got" = "$want" ] && continue
  [ $n = d1 ] && [ "$got" = b172c2e6a9f5b554 ] && { echo "  G1 d1: the second PR 17 hash (accepted)" >> $S; continue; }
  [ $n = s1 ] && stop "G1 s1 parity checksum differs"
  rerun $n "$f" "$got" || stop "G1 $n gives a hash PR 17 does not give"
done
echo "--- G2 core unit tests + V11-D smoke parity" >> $S
(cd $W/uor-r4-native && RUST_MIN_STACK=33554432 cargo test --release -p uor-r4-core) > $O/coretest-d.log 2>&1; e=$?
grep -E "v11[bcd]_|^test result" $O/coretest-d.log >> $S; [ $e = 0 ] || stop "core tests"
for t in v11d_decay_q18_q10_is_odd_and_needs_i64 v11d_uses_the_q10_decays_and_keeps_the_v11c_gate; do grep -q "$t ... ok" $O/coretest-d.log || stop "G2 $t did not run"; done
for r in 1 2; do sm v11d-$r "$Q --mem-mode v11d" || stop "G2 v11d smoke $r"; grep -q BIT-EXACT $O/smoked-v11d-$r.log || stop "G2 no BIT-EXACT $r"; done
[ "$(sha v11d-1)" = "$(sha v11d-2)" ] || stop "G2 the two V11-D smoke files differ"
[ "$(sha v11d-1)" != "$(sha v11c)" ] || stop "V11-D smoke equals V11-C (Q10 decay not active)"
[ "$(bsha)" = "$BIN" ] || stop "trainer binary changed during G2"
plant() { perl -0pi -e "$2" $1; local n=$(git -C $W diff | grep -cE '^[-+][^-+]'); echo "planted: $n changed lines" >> $S; git -C $W diff -U0 | grep -E '^[-+][^-+]' >> $S; [ $n = 2 ] || stop "defect not planted"; }
echo "--- G3 planted defect A: CPU mode 8 = HEAD_DECAY_Q8_V6 + decay_q18" >> $S
plant $M 's/if q10_decay \{ decay_q18_q10\(x, decay_q10\) \}/if q10_decay { decay_q18(x, decay) }/'
build defA; sm defA "$Q --mem-mode v11d" && stop "G3 defect A was not caught"
grep -q "PARITY FAILURE" $O/smoked-defA.log || stop "G3 defect A failed without a parity failure"
git -C $W checkout -- $M; clean "after G3"
build after-G3; [ "$(bsha)" = "$BIN" ] || stop "G3 clean rebuild is not $BIN"
echo "--- G4 gradcheck" >> $S
$TB --grad-check --tier 6m > $O/gradcheck-d.log 2>&1; e=$?; echo "gradcheck exit=$e | $(grep RESULT $O/gradcheck-d.log)" >> $S; [ $e = 0 ] || stop "G4 gradcheck exit"
grep -E "cos/flip summary|strict cos summary" $O/gradcheck-d.log >> $S
sed -n '/QKN V11D scenario/,/QKN V11D z_in/p' $O/gradcheck-d.log | grep "z_in" | grep -v summary >> $S
bad() { sed -n '/RESULT/,$p' $1 | grep "QKN V11D" | grep -c "$2"; }
fl() { sed -n '/RESULT/,$p' $1 | grep '^\[GRADCHECK\]   ' | grep -v 'QKN V11D'; }
grep -q "QKN V11D strict cos summary" $O/gradcheck-d.log || stop "G4 no V11D section"
[ "$(sed -n '/QKN V11D scenario/,$p' $O/gradcheck-d.log | grep -cE ' cos -?[0-9.]+ flips ')" = 33 ] || stop "G4 expected 33 V11D check lines"
cmp -s <(fl $O/gradcheck-c.log) <(fl $O/gradcheck-d.log) || { diff <(fl $O/gradcheck-c.log) <(fl $O/gradcheck-d.log) >> $S; stop "G4 legacy outside-tolerance list differs from PR 17"; }
echo "  legacy modes: same outside-tolerance list as PR 17 (gradcheck-c.log), $(fl $O/gradcheck-d.log | wc -l) lines" >> $S
grep -q "MISMATCH" $O/gradcheck-d.log && stop "G4 clamp-stats mismatch"
[ "$(bad $O/gradcheck-d.log .)" = 0 ] || { sed -n '/RESULT/,$p' $O/gradcheck-d.log | grep V11D >> $S; stop "G4 V11D checks outside slope/corr tolerance"; }
read CM CL <<< "$(grep 'QKN V11D strict cos' $O/gradcheck-d.log | sed -E 's/.*summary: ([0-9]+)\/27 .*lowest cos (-?[0-9.]+).*/\1 \2/')"
awk -v m="$CM" -v l="$CL" 'BEGIN{exit !(m != "" && l != "" && m+0 <= 14 && l+0 >= 0.919)}' || stop "G4 V11D strict cos misses $CM (bar 14), lowest cos $CL (bar 0.919)"
echo "--- G4 planted defect B: V11-D backward decay / 256" >> $S
plant $K 's/static_cast<float>\(decay_q\) \* \(1\.0f \/ 1024\.0f\)/static_cast<float>(decay_q) * (1.0f \/ 256.0f)/'
build defB; $TB --grad-check --tier 6m > $O/gradcheck-d-defB.log 2>&1; echo "gradcheck-defB exit=$? | $(grep RESULT $O/gradcheck-d-defB.log)" >> $S
z=$(bad $O/gradcheck-d-defB.log slope); echo "gradcheck-defB: $z V11D slope/corr checks of 33 outside tolerance" >> $S
sed -n '/RESULT/,$p' $O/gradcheck-d-defB.log | grep "QKN V11D" | head -40 >> $S
grep "strict cos summary" $O/gradcheck-d-defB.log | grep V11D >> $S
[ "$z" -gt 0 ] || stop "G4 defect B was not caught"
git -C $W checkout -- $K; clean "after G4"
build final; [ "$(bsha)" = "$BIN" ] || stop "final rebuild is not the G2 binary $BIN"
sm v11d-final "$Q --mem-mode v11d" || stop "final smoke"; [ "$(sha v11d-final)" = "$(sha v11d-1)" ] || stop "final smoke differs from the G2 smoke"
echo "GATES_PASS $(date -u +%FT%TZ) binary $BIN smoke $(sha v11d-1)" >> $S
exec bash $O/v11drun.sh $1 $BIN
