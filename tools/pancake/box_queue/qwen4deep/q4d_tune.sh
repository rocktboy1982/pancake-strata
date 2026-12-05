#!/bin/sh
# q4d_tune.sh (stage q4dtune): the hipBLASLt tuner on the Qwen4 dense shapes.  PC-written 2026-12-05, NOT RUN.  Needs the GPU alone (205 s for 73 cases was MEASURED for the Flash-Next set, T-2032).
# ONLY after stage q4dprof wrote VERDICT=GO (dense share upper bound >= 10%: the owner kill rule).  Tuner: $D/build-hb-102/tune_hipblaslt (built by stage hlallmake against ROCm 10.2 = hipBLASLt key 100500).
# Shape list: the 23 distinct (dtype, n, k, ldy) of the q4_lite rows that upstream added to the gfx1151 table (commit 8133866e3, 138 rows = 23 shapes x 6 T buckets); the gfx1100 tables hold none of them.
# T values: Q4D_TUNE_T (default 1024,2048,4096: the engine's prompt chunk is 4096 rows; the lookup takes the nearest bucket).  Case syntax of the tuner: --case dtype,T,N,K,ldy.
# Output: results/q4d/gfx1100-hipblaslt-100500-q4.txt = header + the stock gfx1100 100500 rows of the q4make tree (keys not re-tuned here) + the new rows; raw tuner output + log beside it.
# rc: 0 | 1 tuner failed / header mismatch | 2 inputs | 3 busy / floors.  Last line Q4DTUNE_DONE rc=N.
set -u
STAGE=q4dtune
. "${Q4D_Q:-${Q4D_D:-/home/dan/clone-of-d/pancake-box/leads-test}/q4d}/q4d_common.sh"
TUNE=${Q4D_TUNE:-$D/build-hb-102/tune_hipblaslt}
need_nvme
busy && { say "ERROR box busy"; finish 3; }
need_rc q4proof
grep -q "VERDICT=GO" "$QR/q4dprof.verdict" 2>/dev/null || { say "ERROR $QR/q4dprof.verdict is not GO (kill rule: dense share < 10% = dead): no tuning"; finish 2; }
[ -x "$TUNE" ] || { say "ERROR no tuner $TUNE (stage hlallmake)"; finish 2; }
STOCK=$TREE/terminal/tools/hip/gfx1100-hipblaslt-100500.txt
[ -f "$STOCK" ] || { say "ERROR no stock table $STOCK"; finish 2; }
TS=${Q4D_TUNE_T:-1024,2048,4096}
SHAPES="bf16,1,2048,1 bf16,128,2048,128 bf16,2048,2048,2048 bf16,2048,4096,2048 bf16,2048,512,2048 bf16,256,2048,256 bf16,256,8192,256 bf16,32,2048,32 bf16,32,2048,64 bf16,4,8192,4 bf16,4096,2048,4096 bf16,512,2048,512 bf16,8192,2048,8192 bf16,8192,256,8192 f16,1024,2048,1024 f16,128,2048,128 f16,2048,2048,2048 f16,2048,4096,2048 f16,2048,512,2048 f16,256,2048,256 f16,4096,2048,4096 f16,512,2048,512 f16,8192,2048,8192"
: > "$QR/q4dtune.cases"
for s in $SHAPES; do
  dt=${s%%,*}; rest=${s#*,}; n=${rest%%,*}; rest=${rest#*,}; k=${rest%%,*}; ldy=${rest#*,}
  for t in $(echo "$TS" | tr ',' ' '); do echo "--case $dt,$t,$n,$k,$ldy" >> "$QR/q4dtune.cases"; done
done
NC=$(wc -l < "$QR/q4dtune.cases"); say "cases=$NC (23 shapes x T $TS)"
export LD_LIBRARY_PATH="$ROCM/lib:${LD_LIBRARY_PATH:-}" HIP_VISIBLE_DEVICES=0
W=$(grep -m1 ",4096,2048,2048" "$QR/q4dtune.cases" | sed 's/--case //')
[ -n "$W" ] && "$TUNE" --case "$W" --tuning-out "$QR/q4dtune.warm.txt" > "$QR/q4dtune.warm.log" 2>&1       # clocks ramp; output discarded
T0=$(date +%s)
# shellcheck disable=SC2046
timeout -k 60 "${Q4D_TUNE_CAP:-1800}" "$TUNE" $(tr '\n' ' ' < "$QR/q4dtune.cases") --tuning-out "$QR/q4dtune.raw.txt" > "$QR/q4dtune.tuner.log" 2>&1 || { say "ERROR tuner failed or timed out (tail: $(tail -3 "$QR/q4dtune.tuner.log" | tr '\n' ' '))"; finish 1; }
say "tuned in $(( $(date +%s) - T0 )) s"
H=$(grep -m1 '^STRATA_HIPBLASLT_TUNING_V' "$QR/q4dtune.raw.txt")
say "tuner header: $H"
case "$H" in "STRATA_HIPBLASLT_TUNING_V1 gfx1100 100500") :;; *) say "ERROR header is not 'STRATA_HIPBLASLT_TUNING_V1 gfx1100 100500' (wrong ROCm / build pair)"; finish 1;; esac
NR=$(grep -vc '^#\|^STRATA_' "$QR/q4dtune.raw.txt"); [ "$NR" -ge "$NC" ] || { say "ERROR only $NR rows for $NC cases (a case without a usable solution is dropped by the tuner)"; finish 1; }
# merge: header, then stock rows whose key (dtype n k ldy T) is not re-tuned, then the new rows
{ echo "# gfx1100 hipBLASLt 100500: stock rows (q4make tree) + Qwen4 q4_lite shapes tuned by stage q4dtune on /opt/rocm/core-10.2 ($(date +%F))"; echo "STRATA_HIPBLASLT_TUNING_V1 gfx1100 100500"
  awk 'NR==FNR { if ($0 !~ /^#/ && $0 !~ /^STRATA_/ && NF>=6) new[$1" "$2" "$3" "$4" "$5]=1; next }
       $0 ~ /^#/ || $0 ~ /^STRATA_/ { next } NF>=6 && !(($1" "$2" "$3" "$4" "$5) in new) { print }' "$QR/q4dtune.raw.txt" "$STOCK"
  grep -v '^#\|^STRATA_' "$QR/q4dtune.raw.txt"; } > "$Q4D_TABLE.tmp"
DUP=$(awk '!/^#/ && !/^STRATA_/ && NF>=6 {k=$1" "$2" "$3" "$4" "$5; if (seen[k]++) print k}' "$Q4D_TABLE.tmp" | head -1)
[ -z "$DUP" ] || { say "ERROR duplicate key in the merged table: $DUP"; finish 1; }
mv "$Q4D_TABLE.tmp" "$Q4D_TABLE"
say "table $Q4D_TABLE: $(grep -vc '^#\|^STRATA_' "$Q4D_TABLE") rows ($NR new, stock rows kept: $(( $(grep -vc '^#\|^STRATA_' "$Q4D_TABLE") - NR )))"
finish 0
