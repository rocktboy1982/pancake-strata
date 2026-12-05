#!/bin/sh
# READ-ONLY: summarises a hw-sample file (usage: sh hw_sample_sum.sh results/hw-sample-LABEL.txt) -> stdout only (the caller redirects into results/hw-*.txt).
f=$1; [ -f "$f" ] || { echo "no file"; exit 2; }
grep -v '^#' "$f" | awk '$2>=50{n++; sc+=$3; w+=$4; j+=$6; if(!mn||$3<mn)mn=$3; cm+=$8; if(!cmin||$9<cmin)cmin=$9} {if(NR==1){f0=$16;t0=$17;d0=$18;s0=$19} f1=$16;t1=$17;d1=$18;s1=$19; if(!fmin||$15<fmin)fmin=$15; if($12>pm)pm=$12; if($13>pi)pi=$13}
END{nb=n; if(n==0)n=1; printf "rows=%d busy(>=50%%)=%d | busy: sclk mean %.0f min %d, power mean %.0f W, junction mean %.1f C, cpu MHz mean %.0f\n",NR,nb,sc/n,mn,w/n,j/n,cm/n; printf "psi mem some10 max %.2f io some10 max %.2f | min free2M GiB %.1f | delta compact_stall %d thp_fallback %d pgscan_direct %d idle_s2_entries %d\n",pm,pi,fmin,f1-f0,t1-t0,d1-d0,s1-s0}'
