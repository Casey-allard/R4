#!/usr/bin/env bash
# Usage: gbsummary.sh RUN.log [STEP...]   (read-only; prints the gate quantities at each step)
L=$1; shift; STEPS=${@:-"1000 2000"}
for st in $STEPS; do
  echo "--- $(basename $L) step $st"
  grep -E "^\[VAL +step= *$st/" $L | cut -c1-80
  grep -E "^\[DIAG +step= *$st\] carrier grad" $L | sed "s/| into_embed.*//" | awk '{n=split($0,a,"rms="); mx=0; pk=""; for(i=2;i<=n;i++){v=a[i]+0; if(v>mx){mx=v}}; b11=a[2]+0; printf "carrier grad: b11=%.4g peak=%.4g peak/b11=%.2f\n", b11, mx, mx/b11}'
  grep -E "^\[P1 +step= *$st\] exact mixer" $L | awk '{split("dhmem d_v d_qk d_carrier",k," "); for(j=1;j<=4;j++){n=split($0,a,k[j]"="); t=0; for(i=2;i<=n;i++) t+=a[i]+0; printf "%s=%d ", k[j], t}; print "(fuse hits, all blocks, this step)"}'
  grep -E "^\[P1 +step= *$st\] w_conv carrier gain" $L | grep -o "b[0-9]* max|wc|[^|]*|[^|]*" | sed -E 's/max\|wc\|=[0-9.]+ 1\+sum\(wc\) mean=([0-9.]+) max=[0-9.]+ \| \|\|u\|\|_1 mean=([0-9.]+) max_ch=([0-9.]+)/1+sum=\1 L1mean=\2 L1max=\3/' | tr '\n' ';'; echo
  grep -E "^\[P2 +step= *$st\]" $L | sed -E 's/^\[P2 +step= *[0-9]+\] (b[0-9]+) rms x_norm=([0-9.]+) conv=([0-9.]+) mix=([0-9.]+) .*cos\(x,conv\)=([-+0-9.]+).*/\1 conv=\3 mix=\4 cos=\5/' | tr '\n' ';'; echo
  grep -E "^\[D97 +step= *$st\]" $L | grep -o "b[0-9]* hinge2=[0-9.]* below256=[0-9.]*%" | sed 's/hinge2=[0-9.]* //' | tr '\n' ';'; echo
done
