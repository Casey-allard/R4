#!/usr/bin/env bash
# V11-B gates (Studio 15 Dec), --mem-mode v11b (6) = V11-A at d_k 16 (16 modes/head, tied keys, W_q 0 rows):
#   G1 legacy smokes (modes 0..5) byte-identical to the shas recorded in gates-a.log (main c3d5bd1 / V11-A 0d2236d)
#   G2 V11-B smoke: GPU == CPU == disk-reload bit-exact parity, twice, same sha
#   G3 planted defect: CPU QK-Norm over the first 8 of the 16 modes only -> explicit parity failure
#   G4 gradcheck at d_k 16 (Studio rule: every check inside slope +-20% / corr >= 0.9; V11B no worse than S2,
#      i.e. cos-miss count <= 17 of 27 and lowest cos >= 0.919); planted defect B (backward Q18 scale / shift left
#      at Q10, shared template) -> V11B checks outside tolerance
#   (G5, the kqprobe/recallprobe self-checks, run in v11brun.sh on the full-shape 10-step VRAM-smoke export.)
set -uo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
R=/mnt/nvme2tb/claude/uor-native/runs; D=/mnt/nvme2tb/claude/uor-native/data; O=$R/v11-runs; S=$O/gates-b.log; W=$R/v11b
TB=$W/uor-r4-native/target/release/uor-r4-cuda-train
M=$W/uor-r4-native/crates/uor-r4-core/src/model.rs; K=$W/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_gate1.cu
build() { (cd $W/uor-r4-native && nice -n 10 cargo build -q --release -p uor-r4-cuda-train) >> $O/build-b.log 2>&1; echo "build-$1 exit=$? binary $(sha256sum $TB | cut -c1-16)" >> $S; }
sm() { # name flags -> sha and parity line
  (cd $O && $TB --gate1 --smoke-test $2 --out $O/smokeb-$1.uor-lut > $O/smokeb-$1.log 2>&1); local e=$?
  echo "smoke-$1 exit=$e sha=$(sha256sum $O/smokeb-$1.uor-lut 2>/dev/null | cut -c1-16) | $(grep -m1 -oE 'BIT-EXACT|FULL-MODEL PARITY FAILURE[^"]*' $O/smokeb-$1.log) $(grep -m1 BIT-EXACT $O/smokeb-$1.log | grep -o 'checksum=0x[0-9a-f]*')" >> $S; }
echo "=== $(date -u +%FT%TZ) branch $(git -C $W rev-parse --short HEAD) diff $(git -C $W diff | wc -l)" >> $S
build start
(cd $W/experiments/wick-logs/kqprobe && cargo build -q --release) >> $O/build-b.log 2>&1; echo "build-kqprobe exit=$?" >> $S
(cd $W/experiments/wick-logs/recallprobe && cargo build -q --release) >> $O/build-b.log 2>&1; echo "build-recallprobe exit=$?" >> $S
Q="--carrier-exact-bwd --norm-true-scale"
echo "--- G1 legacy smokes vs recorded shas" >> $S
for a in "plain:8a470c28c5e1a58b:" "nts:2606804a8d53beb5:--norm-true-scale" "exact:f4a721de55c5fd92:$Q" "d1:41ef18ef987e16c8:$Q --mem-mode d1" \
         "d2:4e006dd14270e343:$Q --mem-mode d2" "s1:404712997d015117:$Q --mem-mode d2_kshift" "s2:dfe23955fc145b89:$Q --mem-mode d2_kshift_tied" \
         "v11a:962beeadb3273d1f:$Q --mem-mode v11a"; do
  n=${a%%:*}; r=${a#*:}; want=${r%%:*}; f=${r#*:}
  sm $n "$f"; got=$(sha256sum $O/smokeb-$n.uor-lut 2>/dev/null | cut -c1-16); echo "  G1 $n want $want got $got $([ "$got" = "$want" ] && echo SAME || echo DIFFERENT)" >> $S
done
echo "--- G2 V11-B smoke parity" >> $S
for r in 1 2; do sm v11b-$r "$Q --mem-mode v11b"; done
nvidia-smi --query-gpu=memory.used --format=csv,noheader >> $S
echo "--- G4 gradcheck (all modes, V11B on the 16-mode harness)" >> $S
$TB --grad-check --tier 6m > $O/gradcheck-b.log 2>&1; echo "gradcheck exit=$? | $(grep RESULT $O/gradcheck-b.log)" >> $S
grep "cos/flip summary" $O/gradcheck-b.log >> $S; grep -A40 "outside tolerance" $O/gradcheck-b.log | grep -v "V11-A gate" >> $S
echo "--- G3 planted defect: CPU QK-Norm over the first 8 of 16 modes" >> $S
perl -0pi -e 's/qk_norm_head_q8_into\(&state.k_proj\[h \* shm..\(h \+ 1\) \* shm\], &mut k_sh\);/qk_norm_head_q8_into(&state.k_proj[h * shm..h * shm + 8], &mut k_sh);/' $M; echo "diff lines $(git -C $W diff | grep -c '^[-+] ')" >> $S
build defC; sm defC "$Q --mem-mode v11b"; sm defC-s2 "$Q --mem-mode d2_kshift_tied"
git -C $W checkout -- $M; echo "restored C: diff $(git -C $W diff | wc -l)" >> $S
for v in "scale:s/const float hm_scale = q18 \? \(1\.0f \/ 262144\.0f\)/const float hm_scale = q18 ? (1.0f \/ 1024.0f)/" \
         "shift:s/const int hm_shift = q18 \? 18 : 10;\n    const float hm_scale/const int hm_shift = q18 ? 10 : 10;\n    const float hm_scale/"; do
  n=${v%%:*}; e=${v#*:}
  echo "--- G4 planted defect B-$n: backward Q18 $n left at Q10" >> $S
  perl -0pi -e "$e" $K; echo "diff lines $(git -C $W diff | grep -c '^[-+] ')" >> $S
  build defB-$n; $TB --grad-check --tier 6m > $O/gradcheck-b-defB-$n.log 2>&1; echo "gradcheck-defB-$n exit=$? | $(grep RESULT $O/gradcheck-b-defB-$n.log)" >> $S
  grep "cos/flip summary" $O/gradcheck-b-defB-$n.log | grep V11B >> $S; grep "QKN V11B" $O/gradcheck-b-defB-$n.log | grep -c "slope" | sed 's/^/  V11B outside-tolerance lines: /' >> $S
  git -C $W checkout -- $K; echo "restored B-$n: diff $(git -C $W diff | wc -l)" >> $S
done
build final
sm v11b-final "$Q --mem-mode v11b"; sm s2-final "$Q --mem-mode d2_kshift_tied"
echo "=== done $(date -u +%FT%TZ)" >> $S
