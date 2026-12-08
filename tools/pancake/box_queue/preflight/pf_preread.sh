#!/bin/sh
# pf_preread.sh PATH [PATH...]      stage / helper: read the model pack files into the page cache BEFORE a screen.  PC-written 2026-12-05, NOT RUN on the box.
# GPU-free, no engine, writes nothing: `cat FILE > /dev/null` under ionice -c3 / nice 19; idempotent (a second run finds the pages cached and is fast); a directory = its regular files (not subdirectories), like the harness.
# Budget: PF_PREREAD_BUDGET_GIB (default 80% of MemTotal): a pack larger than the page cache cannot be held hot - files are read in the given order until the budget is used and the rest is NOT read (said in the summary).
# Env: PF_PREREAD_DRY=1 (print the plan, read nothing)  PF_MEMTOTAL_KB (tests)  PF_PREREAD_MAX_S (time cap per call, default 600).
# Prints  PREREAD <file> <GiB> <s>  per file and  PREREAD_DONE files=N read_gib=X skipped=M s=T  ; rc 0 (also when the cap or the budget stops it), rc 2 = no readable path given.
# NOTE: the harness has its own pre-start pre-read (ABTEST_PREREAD=1: mincore-aware, before EVERY start); T-1006 found that the engine pins its arena before it reads the file, which can evict what a pre-read cached:
#   this stage is the owner-ordered cheap version for the whole screen; whether it lowers the start-to-start floor is UNVERIFIED (the noise-floor stage measures exactly that).
set -u
[ $# -ge 1 ] || { echo "usage: pf_preread.sh PATH [PATH...]"; exit 2; }
DRY=${PF_PREREAD_DRY:-0}
MAXS=${PF_PREREAD_MAX_S:-600}
MEMKB=${PF_MEMTOTAL_KB:-$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null)}
MEMKB=${MEMKB:-0}
BUDGET_B=$(awk -v kb="$MEMKB" -v g="${PF_PREREAD_BUDGET_GIB:-0}" 'BEGIN { if (g + 0 > 0) printf "%.0f", g * 1073741824; else printf "%.0f", kb * 1024 * 0.8 }')
LIST=$(mktemp "${TMPDIR:-/tmp}/pf-preread.XXXXXX") || exit 2
trap 'rm -f "$LIST"' EXIT
for p in "$@"; do
  if [ -d "$p" ]; then ls -1 "$p" | sort | while IFS= read -r f; do [ -f "$p/$f" ] && echo "$p/$f"; done >> "$LIST"
  elif [ -f "$p" ]; then echo "$p" >> "$LIST"
  else echo "PREREAD skip (missing): $p"; fi
done
[ -s "$LIST" ] || { echo "PREREAD_DONE files=0 read_gib=0 skipped=0 s=0 (no readable path)"; exit 2; }
START=$(date +%s); used=0; nread=0; nskip=0
PRI=""; command -v ionice >/dev/null 2>&1 && PRI="ionice -c3"
while IFS= read -r f; do
  sz=$(wc -c < "$f" | tr -d ' ')
  if [ $((used + sz)) -gt "$BUDGET_B" ] && [ "$BUDGET_B" -gt 0 ]; then
    echo "PREREAD skip (budget): $f $(awk -v b="$sz" 'BEGIN { printf "%.2f", b / 1073741824 }') GiB would pass the budget $(awk -v b="$BUDGET_B" 'BEGIN { printf "%.1f", b / 1073741824 }') GiB: the pack is larger than the page cache can hold"
    nskip=$((nskip + 1)); continue
  fi
  now=$(date +%s)
  if [ $((now - START)) -ge "$MAXS" ]; then echo "PREREAD skip (time cap ${MAXS}s): $f"; nskip=$((nskip + 1)); continue; fi
  t0=$(date +%s)
  if [ "$DRY" = 1 ]; then echo "PREREAD plan $f $(awk -v b="$sz" 'BEGIN { printf "%.2f", b / 1073741824 }') GiB"
  else $PRI nice -n 19 cat "$f" > /dev/null 2>&1 || echo "PREREAD warn: read of $f failed"
  fi
  t1=$(date +%s)
  echo "PREREAD $f $(awk -v b="$sz" 'BEGIN { printf "%.2f", b / 1073741824 }') $((t1 - t0)) s"
  used=$((used + sz)); nread=$((nread + 1))
done < "$LIST"
echo "PREREAD_DONE files=$nread read_gib=$(awk -v b="$used" 'BEGIN { printf "%.2f", b / 1073741824 }') skipped=$nskip s=$(( $(date +%s) - START ))"
exit 0
