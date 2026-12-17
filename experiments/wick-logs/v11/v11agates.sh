#!/usr/bin/env bash
# V11-A gates (Studio 15 Dec), --mem-mode v11a (5) = S2 with Q18 hmem and round-half-away decay:
#   G1 legacy smokes (modes 0..4) byte-identical to main c3d5bd1 (sha of the exported .uor-lut)
#   G2 V11-A smoke: GPU == CPU == disk-reload bit-exact parity, twice
#   G3 planted defect A: CPU decay floor (>> 8) / trunc (/ 256) vs GPU round -> explicit parity failure
#   G4 gradcheck: mode 5 cos >= 0.995 and 0 sign flips; planted defect B (backward /1024, then >> 10) -> gradcheck FAIL
#   G5 kqprobe --surv-synth: symmetric decay, L=64 ~37*256, 510-step ratio 0.018 +- 0.002
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; O=$R/v11-runs; mkdir -p $O; S=$O/gates-a.log; W=$R/v11; WM=$R/main-c3d
TB=$W/uor-r4-native/target/release/uor-r4-cuda-train
TM=$WM/uor-r4-native/target/release/uor-r4-cuda-train
M=$W/uor-r4-native/crates/uor-r4-core/src/model.rs; K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
KQD=$W/experiments/wick-logs/kqprobe
build() { (cd $W/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) >> $O/build.log 2>&1; echo "build-$1 exit=$? binary $(sha256sum $TB | cut -c1-16)" >> $S; }
sm() { # binary name flags -> sha and parity line
  (cd $O && $1 --gate1 --smoke-test $3 --out $O/smoke-$2.uor-lut > $O/smoke-$2.log 2>&1); local e=$?
  echo "smoke-$2 exit=$e sha=$(sha256sum $O/smoke-$2.uor-lut 2>/dev/null | cut -c1-16) | $(grep -m1 -oE 'BIT-EXACT|FULL-MODEL PARITY FAILURE[^"]*' $O/smoke-$2.log) $(grep -m1 BIT-EXACT $O/smoke-$2.log | grep -o 'checksum=0x[0-9a-f]*')" >> $S; }
echo "=== $(date -u +%FT%TZ) branch $(git -C $W rev-parse --short HEAD) main $(git -C $WM rev-parse --short HEAD) diff $(git -C $W diff | wc -l)" >> $S
(cd $WM/uor-r4-native && cargo build -q --release -p uor-r4-cuda-train) >> $O/build-main.log 2>&1; echo "build-main exit=$? binary $(sha256sum $TM | cut -c1-16)" >> $S
build start
(cd $KQD && cargo build -q --release) >> $O/build.log 2>&1; echo "build-kqprobe exit=$?" >> $S
(cd $W/experiments/wick-logs/recallprobe && cargo build -q --release) >> $O/build.log 2>&1; echo "build-recallprobe exit=$?" >> $S
Q="--carrier-exact-bwd --norm-true-scale"
echo "--- G1 legacy smokes, main vs branch" >> $S
for a in "plain:" "nts:--norm-true-scale" "exact:$Q" "d1:$Q --mem-mode d1" "d2:$Q --mem-mode d2" "s1:$Q --mem-mode d2_kshift" "s2:$Q --mem-mode d2_kshift_tied"; do
  n=${a%%:*}; f=${a#*:}; sm $TM $n-main "$f"; sm $TB $n-br "$f"
done
echo "--- G2 V11-A smoke parity" >> $S
for r in 1 2; do sm $TB v11a-$r "$Q --mem-mode v11a"; done
echo "--- G4 gradcheck (all modes; V11A held to cos >= 0.995, 0 sign flips)" >> $S
$TB --grad-check --tier 6m > $O/gradcheck.log 2>&1; echo "gradcheck exit=$? | $(grep RESULT $O/gradcheck.log)" >> $S
grep -A16 "QKN V11A scenario" $O/gradcheck.log >> $S; grep -A20 "outside tolerance" $O/gradcheck.log >> $S
echo "--- G5 kqprobe --surv-synth" >> $S
$KQD/target/release/kqprobe --surv-synth >> $S 2>&1; echo "surv-synth exit=$?" >> $S
for v in "floor:(x * decay) >> 8" "trunc:(x * decay) / 256"; do
  n=${v%%:*}; e=${v#*:}
  echo "--- G3 planted defect A-$n: CPU mode-5 decay = $e, GPU round half away" >> $S
  E="$e" perl -0pi -e 's/if q18 \{ decay_q18\(x, decay\) \}/"if q18 { $ENV{E} }"/e' $M; echo "diff lines $(git -C $W diff | grep -c '^[-+] ')" >> $S
  build defA-$n; sm $TB defA-$n "$Q --mem-mode v11a"
  git -C $W checkout -- $M; echo "restored A-$n: diff $(git -C $W diff | wc -l)" >> $S
done
for v in "scale:s/const float hm_scale = q18 \? \(1\.0f \/ 262144\.0f\)/const float hm_scale = q18 ? (1.0f \/ 1024.0f)/" \
         "shift:s/const int hm_shift = q18 \? 18 : 10;\n    const float hm_scale/const int hm_shift = q18 ? 10 : 10;\n    const float hm_scale/"; do
  n=${v%%:*}; e=${v#*:}
  echo "--- G4 planted defect B-$n: backward mode-5 $n left at Q10" >> $S
  perl -0pi -e "$e" $K; echo "diff lines $(git -C $W diff | grep -c '^[-+] ')" >> $S
  build defB-$n; $TB --grad-check --tier 6m > $O/gradcheck-defB-$n.log 2>&1; echo "gradcheck-defB-$n exit=$? | $(grep RESULT $O/gradcheck-defB-$n.log)" >> $S
  grep -A16 "QKN V11A scenario" $O/gradcheck-defB-$n.log | grep -E "scenario|OUTSIDE|GATE" >> $S
  git -C $W checkout -- $K; echo "restored B-$n: diff $(git -C $W diff | wc -l)" >> $S
done
build final
sm $TB v11a-final "$Q --mem-mode v11a"; sm $TB s2-final "$Q --mem-mode d2_kshift_tied"
echo "=== done $(date -u +%FT%TZ)" >> $S
