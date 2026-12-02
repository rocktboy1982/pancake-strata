#!/bin/sh
# ple_fincore.sh PLE_GGUF OUTFILE LABEL [INTERVAL_S] - READ-ONLY residency probe of the PLE table (spec 1090, stage pleram).
# One sample = a '## LABEL <date>' header, `fincore` of the PLE gguf (pages of the file in the page cache) and /proc/meminfo Cached, Mapped,
# Mlocked, MemAvailable, MemFree.  Appends to OUTFILE.  Without INTERVAL_S: one sample, then exit (stage: label 'before' / 'after').
# With INTERVAL_S: samples every INTERVAL_S seconds until stopped; pid in OUTFILE.pid; stop with:  kill $(cat OUTFILE.pid)   (no pkill; exits by itself after 6 hours).
# Reads no file data (fincore asks the kernel through mincore); changes nothing; a missing fincore (util-linux) is said in OUTFILE, never an error for the stage.
# Usage:  sh ple_fincore.sh $PLE results/pleram-fincore.txt before
#         (sh ple_fincore.sh $PLE results/pleram-fincore.txt run 15 &) ... replay ... kill $(cat results/pleram-fincore.txt.pid)
#         sh ple_fincore.sh $PLE results/pleram-fincore.txt after
PLE=${1:?usage: ple_fincore.sh PLE_GGUF OUTFILE LABEL [INTERVAL_S]}
OUT=${2:?usage: ple_fincore.sh PLE_GGUF OUTFILE LABEL [INTERVAL_S]}
LABEL=${3:-sample}
IV=${4:-0}
mkdir -p "$(dirname "$OUT")"
sample() {
  {
    echo "## $LABEL $(date -Is)"
    if command -v fincore >/dev/null 2>&1; then fincore "$PLE" 2>&1; else echo "fincore not installed (util-linux): no residency number"; fi
    grep -E '^(Cached|Mapped|Mlocked|MemAvailable|MemFree):' /proc/meminfo
  } >> "$OUT"
}
if [ "$IV" -le 0 ] 2>/dev/null; then sample; exit 0; fi
echo $$ > "$OUT.pid"
n=0
while [ $n -lt $((10800 / IV)) ]; do sample; n=$((n + 1)); sleep "$IV"; done
