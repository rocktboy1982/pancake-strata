#!/bin/sh
# move_mfh.sh (stage nbmovemfh): move /home/dan/clone-of-d/moved-from-home (18 GB, owner click 2026-12-05 'Move moved-from-home to the HDD') to the HDD with the recipe of move_to_hdd.sh:
# rsync (idle I/O class, bwlimit), SHA-256 of every file on both sides, ONLY THEN replace the source by a symlink to the copy.  Nothing else is touched.  Guards: HDD keep >= 30 GiB after the copy (rc 3), no process may mention the directory (rc 4).
D=/home/dan/clone-of-d; SRC=$D/moved-from-home; T=/mnt/hdd1/archive-pancake; DST=$T/moved-from-home
LOG=$D/pancake-box/leads-test/results/hddmove.log; RC=$D/pancake-box/leads-test/results/nbmovemfh.rc
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fin() { log "NBMOVEMFH_DONE rc=$1"; echo "$1" > $RC; exit "$1"; }
[ -d "$SRC" ] && [ ! -L "$SRC" ] || { log "SKIP $SRC (missing or already a link)"; fin 0; }
for p in /proc/[0-9]*/cmdline; do
  if tr '\0' ' ' < "$p" 2>/dev/null | grep -q "moved-from-home"; then pid=${p#/proc/}; pid=${pid%/cmdline}; [ "$pid" = "$$" ] && continue; log "ERROR process $pid mentions moved-from-home: not moving"; fin 4; fi
done
need=$(du -sk "$SRC" | cut -f1); free=$(df -k --output=avail "$T" 2>/dev/null | tail -1 | tr -d ' ')
[ -n "$free" ] && [ $((free - need)) -ge $((30*1024*1024)) ] || { log "ERROR HDD free ${free} KiB, need ${need} KiB + 30 GiB keep"; fin 3; }
mkdir -p "$T" || fin 1
log "COPY $SRC -> $DST ($(du -sh "$SRC" | cut -f1))"
ionice -c3 nice -n 19 rsync -a --bwlimit=80000 "$SRC" "$T/" >> $LOG 2>&1 || { log "ERROR rsync"; fin 5; }
a=$(cd "$SRC" && find . -type f -print0 | sort -z | xargs -0 ionice -c3 sha256sum | sha256sum | cut -c1-16)
b=$(cd "$DST" && find . -type f -print0 | sort -z | xargs -0 ionice -c3 sha256sum | sha256sum | cut -c1-16)
if [ "$a" = "$b" ] && [ -n "$a" ]; then
  log "VERIFIED $SRC ($a): replacing it by a symlink"
  rm -rf "$SRC" && ln -s "$DST" "$SRC" && { log "DONE $SRC -> $DST"; fin 0; } || fin 6
else
  log "MISMATCH $SRC ($a vs $b): source kept, copy left at $DST"; fin 7
fi
