#!/usr/bin/env bash
# V11-C gates, part 2 (Studio accepted G4 on ebfe945): G3 + G4 planted defects, restore, binary check, then v11crun.sh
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
bad() { sed -n "/RESULT/,\$p" $1 | grep "QKN V11C" | grep -c "$2"; }
Q="--carrier-exact-bwd --norm-true-scale"; WANT=edc4aba78e1a03f7
echo "=== part 2 $(date -u +%FT%TZ) branch $(git -C $W rev-parse --short HEAD) (G4 accepted by Studio)" >> $S
[ "$(git -C $W diff | wc -l)" = 0 ] || stop "worktree not clean"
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
[ "$(sha256sum $TB | cut -c1-16)" = $WANT ] || stop "rebuilt binary is not $WANT"
[ "$(sha v11c-final)" = 7b79e2c57a5f98d4 ] || stop "final smoke differs from the G2 smoke"
echo "GATES2_PASS $(date -u +%FT%TZ)" >> $S
exec bash $O/v11crun.sh 37217cc $WANT
