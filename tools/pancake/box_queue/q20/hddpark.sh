#!/bin/sh
# hddpark.sh PATH...  : park real files of Strata-data on the HDD, never deleting data: rsync to /mnt/hdd1/archive-pancake/<path relative to Strata-data>, SHA-256 of source and copy,
# and only on a match replace the source by a symlink (the recipe of move_to_hdd.sh of 2026-12-03 13:05; files only, not directories).  Prepared on the PC 2026-12-03, NOT RUN, NOT queued.
# Uses: (a) free ~11 GiB after the Inkling GGUF stages (Inkling2-Mini GGUF, SQ-10 set) before q20ret; (b) after the Q2_0 program: park the Q2_0 shard again (it is the same file q20ret copied back).
# For (b) the HDD copy already exists and is identical: with HDDPARK_REUSE=1 an existing destination of the same size and hash is kept (no copy, only verify + replace by link).
D=/home/dan/clone-of-d; T=/mnt/hdd1/archive-pancake; LOG=$D/pancake-box/leads-test/results/hddpark.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
[ -d /mnt/hdd1/archive-pancake ] || { log "ERROR /mnt/hdd1/archive-pancake missing (mount the HDD first)"; exit 2; }
rc=0
for src in "$@"; do
  [ -f "$src" ] && [ ! -L "$src" ] || { log "SKIP $src (not a real file)"; continue; }
  case "$src" in $D/Strata-data/*) rel=${src#$D/Strata-data/};; *) log "SKIP $src (outside Strata-data)"; continue;; esac
  dst=$T/$rel; mkdir -p "$(dirname "$dst")"
  a=$(ionice -c3 nice -n 19 sha256sum "$src" | cut -c1-16)
  if [ "${HDDPARK_REUSE:-0}" = 1 ] && [ -f "$dst" ] && [ "$(stat -c %s "$dst")" = "$(stat -c %s "$src")" ]; then :; else
    log "COPY $src -> $dst"; ionice -c3 nice -n 19 rsync -a --partial --inplace --bwlimit=${HDDPARK_BWLIMIT:-120000} "$src" "$dst" >> $LOG 2>&1 || { log "ERROR rsync $src"; rc=1; continue; }
  fi
  b=$(ionice -c3 nice -n 19 sha256sum "$dst" | cut -c1-16)
  if [ "$a" = "$b" ] && [ -n "$a" ]; then rm -f "$src" && ln -s "$dst" "$src" && log "PARKED $src -> $dst ($a)"; else log "MISMATCH $src ($a vs $b): source kept"; rc=1; fi
done
log "END hddpark rc=$rc free: $(df -h $D | tail -1 | tr -s ' ' | cut -d' ' -f4)"
exit $rc
