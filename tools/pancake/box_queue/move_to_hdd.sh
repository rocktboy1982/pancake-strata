#!/bin/sh
# move_to_hdd.sh: move unused project data to the HDD (sda1, NTFS, mounted at /mnt/hdd1): rsync (idle I/O class, bandwidth capped so the running screens are not disturbed),
# verify by SHA-256 of source and copy, only then replace the source by a symlink to the copy (nothing breaks: the data stays reachable, just on the slow disk).
D=/home/dan/clone-of-d
T=/mnt/hdd1/archive-pancake
LOG=$D/pancake-box/leads-test/results/hddmove.log
log() { echo "$(date '+%F %T') $*" >> $LOG; }
mkdir -p $T || { log "ERROR cannot create $T"; exit 1; }
move() { # move SRC DEST_REL
  src=$1; rel=$2; dst=$T/$rel
  [ -e "$src" ] && [ ! -L "$src" ] || { log "SKIP $src (missing or already a link)"; return; }
  mkdir -p "$(dirname "$dst")"
  log "COPY $src -> $dst ($(du -sh "$src" | cut -f1))"
  ionice -c3 nice -n 19 rsync -a --bwlimit=80000 "$src" "$dst" >> $LOG 2>&1 || { log "ERROR rsync $src"; return; }
  if [ -d "$src" ]; then
    a=$(cd "$src" && find . -type f -print0 | sort -z | xargs -0 ionice -c3 sha256sum | sha256sum | cut -c1-16)
    b=$(cd "$dst" && find . -type f -print0 | sort -z | xargs -0 ionice -c3 sha256sum | sha256sum | cut -c1-16)
  else
    a=$(ionice -c3 sha256sum "$src" | cut -c1-16); b=$(ionice -c3 sha256sum "$dst" | cut -c1-16)
  fi
  if [ "$a" = "$b" ] && [ -n "$a" ]; then
    log "VERIFIED $src ($a): replacing it by a symlink"
    rm -rf "$src" && ln -s "$dst" "$src" && log "DONE $src -> $dst"
  else
    log "MISMATCH $src ($a vs $b): source kept, copy left at $dst"
  fi
}
log "START move_to_hdd"
move $D/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
move $D/Strata-data/packs/q2_0 packs/q2_0
move $D/Strata-data/mtp/mtp-q2_0.gguf mtp/mtp-q2_0.gguf
log "END move_to_hdd; free now: $(df -h $D | tail -1 | tr -s ' ' | cut -d' ' -f4)"
