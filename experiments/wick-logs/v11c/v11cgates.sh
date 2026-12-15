#!/usr/bin/env bash
# V11-C gates (Studio 15 Dec), --mem-mode v11c (7) = V11-B + learned per-head write gate beta(z) in w_attn_q (8 rows).
# Exits at the first failed gate (GATES_STOPPED); GATES_PASS only when every gate below held.
#   G1 legacy smokes (modes 0..6) vs the shas in gates-b.log (3d06979); mode 3 (S1) by parity checksum (known one-bit
#      run-to-run difference in its file)
#   G2 core unit tests (gate arithmetic; zeroed w_attn_q == mode 6 bit for bit) + V11-C smoke GPU == CPU == reload, twice
#   G4 gradcheck: every V11C check (k_in, v_in, carrier, z_in, ...) inside slope +-20% / corr >= 0.9, cos misses <= 17/27,
#      lowest cos >= 0.919
#   G3 planted defect A: CPU writes with beta_q8 = 128 -> parity must fail
#   G4 planted defects B: d_beta dropped; 32/(64+|z|)^2 replaced by 1/64 -> z_in must fail
#   (G5 runs in v11crun.sh.)
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; O=$R/v11-runs; S=$O/gates-c.log; W=$R/v11c
TB=$W/uor-r4-native/target/release/uor-r4-cuda-train
M=$W/uor-r4-native/crates/uor-r4-core/src/model.rs; K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
stop() { echo "STOPPED: $1" >> $S; git -C $W checkout -- $M $K; echo GATES_STOPPED >> $S; exit 1; }
build() { (cd $W/uor-r4-native && nice -n 10 cargo build -q --release -p uor-r4-cuda-train) >> $O/build-c.log 2>&1; local e=$?; echo "build-$1 exit=$e binary $(sha256sum $TB | cut -c1-16)" >> $S; [ $e = 0 ] || stop "build $1"; }
sm() { # name flags -> sha and parity line; returns the trainer's exit code
  rm -f $O/smokec-$1.uor-lut; (cd $O && $TB --gate1 --smoke-test $2 --out $O/smokec-$1.uor-lut > $O/smokec-$1.log 2>&1); local e=$?
  echo "smoke-$1 exit=$e sha=$(sha256sum $O/smokec-$1.uor-lut 2>/dev/null | cut -c1-16) | $(grep -m1 -oE 'BIT-EXACT|FULL-MODEL PARITY FAILURE[^"]*' $O/smokec-$1.log) $(grep -m1 BIT-EXACT $O/smokec-$1.log | grep -o 'checksum=0x[0-9a-f]*')" >> $S; return $e; }
sha() { sha256sum $O/smokec-$1.uor-lut 2>/dev/null | cut -c1-16; }
echo "=== $(date -u +%FT%TZ) branch $(git -C $W rev-parse --short HEAD) diff $(git -C $W diff | wc -l)" >> $S
[ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree not clean"
build start
for p in kqprobe recallprobe; do (cd $W/experiments/wick-logs/$p && cargo build -q --release) >> $O/build-c.log 2>&1 || stop "build $p"; done
echo "--- G2 core unit tests" >> $S
(cd $W/uor-r4-native && RUST_MIN_STACK=33554432 cargo test --release -p uor-r4-core) > $O/coretest-c.log 2>&1; e=$?
grep -E "v11c_|^test result" $O/coretest-c.log >> $S; [ $e = 0 ] || stop "core tests"
Q="--carrier-exact-bwd --norm-true-scale"
echo "--- G1 legacy smokes vs 3d06979" >> $S
for a in "plain:8a470c28c5e1a58b:" "nts:2606804a8d53beb5:--norm-true-scale" "exact:f4a721de55c5fd92:$Q" "d1:41ef18ef987e16c8:$Q --mem-mode d1" \
         "d2:4e006dd14270e343:$Q --mem-mode d2" "s1:0x890d0e3d49b37bfa:$Q --mem-mode d2_kshift" "s2:dfe23955fc145b89:$Q --mem-mode d2_kshift_tied" \
         "v11a:962beeadb3273d1f:$Q --mem-mode v11a" "v11b:69f975eaf053c086:$Q --mem-mode v11b"; do
  n=${a%%:*}; r=${a#*:}; want=${r%%:*}; f=${r#*:}
  sm $n "$f" || stop "G1 $n exit"; got=$(sha $n)
  [ $n = s1 ] && got=$(grep -m1 BIT-EXACT $O/smokec-s1.log | grep -o '0x[0-9a-f]*' | head -1)
  echo "  G1 $n want $want got $got" >> $S; [ "$got" = "$want" ] || stop "G1 $n differs"
done
echo "--- G2 V11-C smoke parity" >> $S
for r in 1 2; do sm v11c-$r "$Q --mem-mode v11c" || stop "G2 v11c smoke $r"; grep -q BIT-EXACT $O/smokec-v11c-$r.log || stop "G2 no BIT-EXACT $r"; done
[ "$(sha v11c-1)" = "$(sha v11c-2)" ] || echo "  note: the two V11-C smoke files differ" >> $S
[ "$(sha v11c-1)" != "$(sha v11b)" ] || stop "V11-C smoke equals V11-B (gate not active)"
echo "--- G4 gradcheck" >> $S
$TB --grad-check --tier 6m > $O/gradcheck-c.log 2>&1; echo "gradcheck exit=$? | $(grep RESULT $O/gradcheck-c.log)" >> $S
grep "cos/flip summary" $O/gradcheck-c.log >> $S; grep "z_in" $O/gradcheck-c.log | grep -v summary >> $S
bad() { sed -n '/RESULT/,$p' $1 | grep "QKN V11C" | grep -c "$2"; }
grep -q "QKN V11C cos/flip summary" $O/gradcheck-c.log || stop "G4 no V11C section"
fl() { sed -n '/RESULT/,$p' $1 | grep '^\[GRADCHECK\]   ' | grep -v 'QKN V11C'; }
cmp -s <(fl $O/gradcheck-b.log) <(fl $O/gradcheck-c.log) && echo "  legacy modes: same outside-tolerance list as V11-B (gradcheck-b.log)" >> $S || { echo "  NOTE legacy outside-tolerance list differs from gradcheck-b.log:" >> $S; diff <(fl $O/gradcheck-b.log) <(fl $O/gradcheck-c.log) >> $S; }
[ "$(bad $O/gradcheck-c.log .)" = 0 ] || { sed -n '/RESULT/,$p' $O/gradcheck-c.log | grep V11C >> $S; stop "G4 V11C checks outside tolerance"; }
read CM CL <<< "$(grep 'QKN V11C cos/flip' $O/gradcheck-c.log | sed -E 's/.*summary: ([0-9]+)\/27 .*lowest cos (-?[0-9.]+).*/\1 \2/')"
awk -v m="$CM" -v l="$CL" 'BEGIN{exit !(m != "" && l != "" && m+0 <= 17 && l+0 >= 0.919)}' || stop "G4 V11C worse than S2 (misses $CM, lowest cos $CL)"
grep -q "MISMATCH" $O/gradcheck-c.log && stop "G4 clamp-stats mismatch"
plant() { perl -0pi -e "$2" $1; local n=$(git -C $W diff | grep -cE '^[-+][^-+]'); echo "planted: $n changed lines" >> $S; [ $n = 2 ] || stop "defect not planted"; }
echo "--- G3 planted defect A: CPU beta_q8 = 128" >> $S
plant $M 's/beta_gate_q8\(state\.q_proj\[h\]\)/128/'
build defA; sm defA "$Q --mem-mode v11c" && stop "G3 defect A was not caught"
grep -q "PARITY FAILURE" $O/smokec-defA.log || stop "G3 defect A failed without a parity failure"
git -C $W checkout -- $M
for v in 'drop:s/dq_raw = db \* inv_sqrt_dh \* \(256\.0f \* 32\.0f \/ \(den \* den\)\);/dq_raw = 0.0f * db * inv_sqrt_dh * den;/' \
         'slope:s/\(256\.0f \* 32\.0f \/ \(den \* den\)\)/(256.0f \/ 64.0f)/'; do
  n=${v%%:*}; e=${v#*:}; echo "--- G4 planted defect B-$n" >> $S
  plant $K "$e"; build defB-$n; $TB --grad-check --tier 6m > $O/gradcheck-c-defB-$n.log 2>&1
  z=$(bad $O/gradcheck-c-defB-$n.log z_in); echo "gradcheck-defB-$n: $z of 6 z_in checks outside tolerance" >> $S
  [ "$z" -gt 0 ] || stop "G4 defect B-$n was not caught"
  git -C $W checkout -- $K
done
build final; sm v11c-final "$Q --mem-mode v11c" || stop "final smoke"
[ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree not restored"
echo "GATES_PASS $(date -u +%FT%TZ)" >> $S
