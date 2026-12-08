#!/bin/sh
# ft_ink_run.sh SLICE [--check]     SLICE = ink-p1 (prefill) | ink-d1 (decode)     stage nbft-SLICE     PC-written 2026-12-05, NOT RUN on the box.  UNVERIFIED on the box: only stub-tested.
# Inkling screen in the form of the existing ink harness (abtest cannot drive strata-inkling): ONE fresh engine process per (arm, length, repetition):
#     $INK_BIN --bench --native <pack> --max-context 131072 --vram-experts-gb <fit> --draft off --prompt-len N --gen G      -> '[bench] prefill=X ppts (..s) decode=Y tps agg (..)'
# Arms = the arm table written by ft_gen_specs.py (DIR/ink-SLICE.armtab: name|ENV WORDS|proofs|class|control).  Arms stock + stock-late (nothing set) frame the table; an arm is judged against the mean of stock and stock-late.
# Lengths: ink-p1 prefill 4096 and 32768 (gen 16), ink-d1 decode with prompt 4096 (gen 128) and 32768 (gen 64); n = 2 reps (FT_INK_REPS).  Proof strings of an arm must ALL be in its log, else INERT (skipped); an arm with no proof string
# is checked by the environ sampler (ft_envsample.sh) the same way as in ft_run.sh.  Rule words as in ft_sum.py: PROMOTE >= +0.2% in a case and no case below -3%.  Output: results/ft-SLICE.csv, .summary.txt, .rc.
# Run through the shim:  RD_STAGE=nbft-ink-p1 RD_LABEL=ft-ink-p1 sh $D/nb/rd_run.sh build-dev27 sh $D/ft/ft_ink_run.sh ink-p1      (rd_run exports INK_BIN = $D/bin/ink-dev27.bin and refuses when it is missing)
# Overrides (stub tests ONLY): FT_D FT_HOME FT_INK_COMMON FT_INK_REPS FT_NOGATE FT_SPECDIR FT_PY.
set -u
FT_D=${FT_D:-/home/dan/clone-of-d/pancake-box/leads-test}
SL=${1:-}; CHECK=0; [ "${2:-}" = "--check" ] && CHECK=1
case "$SL" in ink-p1) LENS="4096 32768"; GEN=16;; ink-d1) LENS="4096 32768"; GEN=128;; *) echo "usage: ft_ink_run.sh ink-p1|ink-d1 [--check]"; exit 2;; esac
D=$FT_D; R=$D/results; NR=$R/nb; FT=${FT_HOME:-$D/ft}; PY=${FT_PY:-python3}; REPS=${FT_INK_REPS:-2}
STAGE=nbft-$SL; mkdir -p "$R" "$NR"
say() { echo "$(date '+%F %T') $*" | tee -a "$NR/$STAGE.log"; }
finish() { echo "$1" > "$R/$STAGE.rc"; say "${STAGE}_DONE rc=$1"; exit "$1"; }
INK_BIN=${INK_BIN:-$D/bin/ink-dev27.bin}; export INK_BIN
COMMON=${FT_INK_COMMON:-$D/inkling/chain2/ink_chain_common.sh}
[ -f "$COMMON" ] || { say "ERROR $COMMON missing (the Inkling chain common file of the ink packages)"; finish 2; }
. "$COMMON"          # IK RES OUT MODEL VISION VRAM_EXPERTS_GIB BIN STOCK_BIN say pack_where free_bytes (names as used by ink_fast_screen.sh)
[ -x "$INK_BIN" ] || { say "ERROR $INK_BIN missing (stage nbink-dev27)"; finish 2; }
if [ "${FT_NOGATE:-0}" != 1 ]; then
  [ "$(cat "$R/nbmake-dev27.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/nbmake-dev27.rc is not 0"; finish 2; }
  pack_where; [ "${HDDPACK:-1}" = 0 ] || { say "ERROR pack / vision / drafter is a symlink to the HDD: run stage nbink-unpark first"; finish 2; }
fi
ARMTAB=${FT_SPECDIR:-$R/ft-spec}/$SL.armtab
[ -s "$ARMTAB" ] || "$PY" "$FT/ft_gen_specs.py" --slice "$SL" --out "$(dirname "$ARMTAB")" >> "$NR/$STAGE.log" 2>&1
[ -s "$ARMTAB" ] || { say "ERROR no arm table $ARMTAB"; finish 2; }
CSV=$R/ft-$SL.csv; LOGD=$R/ft-$SL-logs; mkdir -p "$LOGD"
[ ! -s "$CSV" ] || { say "ERROR $CSV exists (never overwritten)"; finish 2; }
if [ $CHECK = 1 ]; then say "check ok $SL: lens [$LENS] gen $GEN reps $REPS arms: $(cut -d'|' -f1 "$ARMTAB" | tr '\n' ' ')"; echo "FT_CHECK ok"; exit 0; fi
echo "arm,len,rep,rc,prefill_ppts,decode_tps,kv,note" > "$CSV"
{ sed -n 's/^\(.*\)$/\1/p' /dev/null; echo stock; cut -d'|' -f1 "$ARMTAB"; echo stock-late; } > "$LOGD/order.txt"
run_arm() {   # name envwords proofs
  an=$1; aenv=$2; aproof=$3; dead=0
  for n in $LENS; do
    [ $dead = 1 ] && break
    r=1
    while [ $r -le "$REPS" ]; do
      log=$LOGD/$an-$n-$r.log
      say "RUN $an (env [$aenv]) len=$n rep=$r"
      # shellcheck disable=SC2086
      env $aenv timeout -k 60 3000 "$INK_BIN" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --prompt-len "$n" --gen "$GEN" < /dev/null > "$log" 2>&1
      rc=$?
      line=$(grep '^\[bench\]' "$log" | tail -1)
      pp=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts.*/\1/p'); dt=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg.*/\1/p')
      miss=""
      OLDIFS=$IFS; IFS=';'; for pr in $aproof; do [ -n "$pr" ] && { grep -q -a -F -- "$pr" "$log" || miss="$miss [$pr]"; }; done; IFS=$OLDIFS
      if [ $rc -ne 0 ] || { [ -z "$pp" ] && [ -z "$dt" ]; } || [ -n "$miss" ]; then
        echo "$an,$n,$r,${rc:-9},,,,failed${miss:+ proofs-missing$miss}" >> "$CSV"; say "FAILED $an len=$n rc=$rc missing=[$miss]"
        [ -n "$miss" ] && { dead=1; break; }
      else
        echo "$an,$n,$r,0,$pp,$dt,,ok" >> "$CSV"; say "  $line"
      fi
      r=$((r + 1)); sleep 5
    done
  done
}
run_arm stock "" ""
while IFS='|' read -r an aenv aproof acls aref; do
  [ -n "$an" ] || continue
  run_arm "$an" "$aenv" "$aproof"
done < "$ARMTAB"
run_arm stock-late "" ""
"$PY" -I - "$CSV" "$ARMTAB" "$SL" > "$R/ft-$SL.summary.txt" 2>&1 <<'PYEOF'
import csv, sys, statistics
rows = list(csv.DictReader(open(sys.argv[1]))); tab = [l.rstrip("\n").split("|") for l in open(sys.argv[2]) if l.strip()]
metric = "prefill_ppts" if sys.argv[3] == "ink-p1" else "decode_tps"
v = {}
for r in rows:
    if r["rc"] == "0" and r[metric]:
        v.setdefault((r["arm"], r["len"]), []).append(float(r[metric]))
lens = sorted({k[1] for k in v}, key=int)
m = lambda arm, n: statistics.mean(v[(arm, n)]) if v.get((arm, n)) else None
print("== FT INK SUMMARY %s metric %s (cut +0.2%%, floor -3%%, order 5%%)" % (sys.argv[3], metric))
order_bad = [n for n in lens if m("stock", n) and m("stock-late", n) and abs(m("stock-late", n) / m("stock", n) - 1) > 0.05]
promo = []
for t in tab:
    an, cls, ref = t[0], t[3], [x for x in t[4].split(",") if x]
    pcts = {}
    for n in lens:
        refs = [m(x, n) for x in (ref or ["stock", "stock-late"])]
        refs = [x for x in refs if x]
        a = m(an, n)
        if a and refs:
            pcts[n] = (a / (sum(refs) / len(refs)) - 1) * 100
    if not pcts:
        vd = "INERT/NO DATA"
    elif order_bad:
        vd = "MUDDY (order effect at %s)" % ",".join(order_bad)
    elif max(pcts.values()) >= 0.2 and min(pcts.values()) > -3:
        vd = "PROMOTE"; promo.append(an)
    elif max(pcts.values()) >= 0.2:
        vd = "MIXED"
    else:
        vd = "BAD (no gain, not retested)"
    print("%-10s %-6s %s  %s" % (an, cls, "  ".join("%s:%+.1f%%" % (n, pcts[n]) for n in lens if n in pcts), vd))
print("FT_PROMOTE: " + (",".join(promo) or "none"))
PYEOF
tail -12 "$R/ft-$SL.summary.txt" | tee -a "$NR/$STAGE.log"
finish 0
