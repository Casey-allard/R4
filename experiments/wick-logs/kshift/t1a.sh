# usage: t1a.sh LOG LABEL  -> per step (200 500 1000 2000): per block mix RMS, dhmem, d_qk
L=$1
for s in 200 500 1000 2000; do
  mix=$(grep -E "^\[P2 +step= *$s\] b" $L | sed -E 's/.* (b[0-9]+) rms x_norm=[0-9.]+ conv=[0-9.]+ mix=([0-9.]+).*/\1 \2/' | sort -V | awk '{printf "%s ", $2}')
  fz=$(grep -E "^\[P1 +step= *$s\] exact mixer backward" $L | grep -oE "b[0-9]+ dhmem=[0-9]+ d_v=[0-9]+ d_qk=[0-9]+" | sed -E 's/b([0-9]+) dhmem=([0-9]+) d_v=[0-9]+ d_qk=([0-9]+)/\1 \2 \3/' | sort -n | awk '{printf "%s/%s ", $2, $3}')
  echo "$2 step $s | mix b0..b11: $mix| dhmem/d_qk b0..b11: $fz"
done
