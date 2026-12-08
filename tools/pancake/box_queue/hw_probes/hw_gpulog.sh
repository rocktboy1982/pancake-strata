#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-gpulog[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-gpulog.txt; [ ! -e "$OUT" ] || OUT=$R/hw-gpulog-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# lever 4b: thermal / power evidence from the harness lines "gpu SCLK/MCLK MHz TC WW" in results/*.stdout (all past runs on this box)
main(){
echo "hw_gpulog $(date '+%F %T')"
N=$(ls $R/*.stdout 2>/dev/null | wc -l); echo "stdout files: $N"
grep -H -o -E 'gpu [0-9]+/[0-9]+ MHz [0-9]+C [0-9]+W' $R/*.stdout 2>/dev/null | sort -u | sed -E 's/^([^:]*):gpu ([0-9]+)\/([0-9]+) MHz ([0-9]+)C ([0-9]+)W/\1 \2 \3 \4 \5/' > $R/.hw-gl.$$
sec summary; awk '{n++; s+=$2; if(min==""||$2<min)min=$2; if($2>max)max=$2; t+=$4; if($4>tm)tm=$4; w+=$5; if($5>wm)wm=$5; if($5>=255)cap++; if($4>=83)hot++; if($2<2300)low++} END{printf "lines=%d sclk mean=%.0f min=%d max=%d | temp mean=%.1f max=%d | power mean=%.0f max=%d | at-cap(>=255W)=%d | temp>=83C=%d | sclk<2300=%d\n",n,s/n,min,max,t/n,tm,w/n,wm,cap,hot,low}' $R/.hw-gl.$$
sec sclk-histogram-100MHz; awk '{b=int($2/100)*100; h[b]++} END{for(k in h) print k, h[k]}' $R/.hw-gl.$$ | sort -n
sec temp-histogram; awk '{h[$4]++} END{for(k in h) print k"C", h[k]}' $R/.hw-gl.$$ | sort -n | tail -12
sec hottest-10-lines; sort -k4 -n -r $R/.hw-gl.$$ | head -10
sec lowest-sclk-10-lines; sort -k2 -n $R/.hw-gl.$$ | head -10
sec correlation-sclk-vs-temp-bands; awk '{b=($4<70)?"<70":($4<78)?"70-77":($4<83)?"78-82":">=83"; n[b]++; s[b]+=$2} END{for(k in n) printf "%s n=%d mean_sclk=%.0f\n",k,n[k],s[k]/n[k]}' $R/.hw-gl.$$
rm -f $R/.hw-gl.$$
echo "READ: if mean sclk is flat across temperature bands and power sits at the cap, the card is POWER-limited not thermally limited (T-1996/T-2067 already: raising the cap gave nothing)."
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=gpulog out=$OUT"
