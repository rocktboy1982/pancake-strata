#!/bin/sh
# ink_unpark.sh (stage inkunpark): the reverse of stage inkpark (q20/hddpark.sh).  Copies the Inkling SQ-10 pack, the vision file and the DFlash 2 drafter BACK from the HDD archive to the nvme paths
# where hddpark.sh left symlinks, and only after a SHA-256 match replaces each symlink by the real file.  The HDD copies are never touched (they stay as the archive).  Box job, NOT RUN.
#   state per file (names below):  symlink to $HDD/inkling2-mini/<name>  -> to copy;   real file -> nothing to do (idempotent: a second run is a no-op, rc 0);   anything else -> rc 2.
#   1. HDD mounted and every source present (regular file) else rc 2; a symlink that points anywhere else than the archive file is refused (rc 2).
#   2. DISK LEDGER first, for all files together: free bytes on the nvme volume minus the bytes still to be written must stay >= the floor (default 25 GiB, env INKUNPARK_FLOOR_GIB), else rc 3 and NOTHING is
#      copied (a half-copied pack would hold the disk).  Bytes already in a <name>.unpark.part of an earlier interrupted run are counted as written.
#   3. per file: rsync -a --partial --inplace --bwlimit=$INKUNPARK_BWLIMIT (KB/s, default 120000 = the hddpark.sh value) to <name>.unpark.part next to the symlink (idle I/O class), size check, SHA-256 of the HDD
#      file and of the part (full 64 hex; also cross-checked with the 16-hex prefix the park run logged in results/hddpark.log: a difference means the HDD copy changed since parking -> rc 4, part removed,
#      symlink kept).  Only on a match: mv -fT part name  (rename(2) over the symlink = atomic, the link is replaced, the HDD file is not followed or touched).
#   4. log: results/inkunpark.log (and stdout); last line  INKUNPARK_DONE rc=N ; rc file results/ink/inkunpark.rc.   Env: INKUNPARK_FILES (space separated names), INKUNPARK_FLOOR_GIB, INKUNPARK_BWLIMIT.
# ESTIMATE (NOT measured; inkpark took 100 s for the 10.5 GB pack, 8 s vision, 5 s drafter in the 22:11-22:13 run): about 2-3 min copy plus about 2 min hashing the HDD side for the 10.9 GiB.
# Do NOT run stage inkdl after unparking either (unchanged: its check is not needed any more, the .ok markers stay valid because name and size are the same).
D=/home/dan/clone-of-d/pancake-box/leads-test
DATA=/home/dan/clone-of-d/Strata-data/inkling2-mini
HDD=/mnt/hdd1/archive-pancake/inkling2-mini
PARKLOG=$D/results/hddpark.log
RES=$D/results; LOG=$RES/inkunpark.log; mkdir -p "$RES/ink"
FLOOR_GIB=${INKUNPARK_FLOOR_GIB:-25}; BW=${INKUNPARK_BWLIMIT:-120000}
FILES=${INKUNPARK_FILES:-"Inkling-2-Mini-SQ-10.strata Inkling-2-Mini-Vision-v2.strata dflash2.safetensors"}
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
finish() { say "INKUNPARK_DONE rc=$1"; echo "$1" > "$RES/ink/inkunpark.rc"; exit "$1"; }
free_b() { df -B1 --output=avail "$1" | tail -1 | tr -d ' '; }
fsz() { if [ -f "$1" ]; then stat -L -c %s "$1"; else echo 0; fi; }
FLOOR=$((FLOOR_GIB * 1073741824))
say "START inkunpark floor=${FLOOR_GIB}GiB bwlimit=${BW}KB/s files: $FILES; free now $(( $(free_b "$DATA") / 1048576 )) MiB"
[ -d "$DATA" ] || { say "ERROR: $DATA missing"; finish 2; }
NEED=0; TODO=""
for n in $FILES; do
  dst=$DATA/$n; src=$HDD/$n; part=$dst.unpark.part
  if [ -L "$dst" ]; then
    [ -d "$HDD" ] || { say "ERROR: $HDD missing (mount the HDD first: sudo mount ... ntfs3 as for the park)"; finish 2; }
    tgt=$(readlink "$dst")
    [ "$tgt" = "$src" ] || { say "ERROR: $dst points to $tgt, not to the archive file $src: not touching it"; finish 2; }
    [ -f "$src" ] && [ ! -L "$src" ] || { say "ERROR: archive file $src missing or not a regular file"; finish 2; }
    sz=$(fsz "$src"); have=$(fsz "$part"); [ "$have" -le "$sz" ] || have=0
    NEED=$((NEED + sz - have)); TODO="$TODO $n"
    say "todo   $n: $((sz / 1048576)) MiB on the HDD, $((have / 1048576)) MiB already in the part file"
  elif [ -f "$dst" ]; then
    say "ok     $n: already a real file ($(( $(fsz "$dst") / 1048576 )) MiB), nothing to do"
    if [ -f "$src" ] && [ "$(fsz "$src")" != "$(fsz "$dst")" ]; then say "WARNING: size of $dst differs from the archive copy $src ($(fsz "$dst") vs $(fsz "$src")): not touched"; fi
  else
    say "ERROR: $dst is neither a symlink nor a real file"; finish 2
  fi
done
[ -n "$TODO" ] || { say "nothing to unpark (idempotent no-op)"; finish 0; }
FREE=$(free_b "$DATA")
say "ledger: need $((NEED / 1048576)) MiB, free $((FREE / 1048576)) MiB, floor $((FLOOR / 1048576)) MiB, free after $(( (FREE - NEED) / 1048576 )) MiB"
if [ $((FREE - NEED)) -lt $FLOOR ]; then
  say "REFUSED: the copy would leave $(( (FREE - NEED) / 1073741824 )) GiB free, below the ${FLOOR_GIB} GiB floor. Nothing was copied. Free space first (e.g. stage q20park2: HDDPARK_REUSE=1 hddpark.sh of the Q2_0 shard, 35 GiB), then queue this stage again under a new name."
  finish 3
fi
rc=0
for n in $TODO; do
  dst=$DATA/$n; src=$HDD/$n; part=$dst.unpark.part; sz=$(fsz "$src")
  say "COPY $src -> $part ($((sz / 1048576)) MiB)"
  ionice -c3 nice -n 19 rsync -a --partial --inplace --bwlimit="$BW" "$src" "$part" >> "$LOG" 2>&1 || { say "ERROR rsync failed for $n (part kept for a resume, symlink kept)"; rc=5; continue; }
  [ "$(fsz "$part")" = "$sz" ] || { say "ERROR size $(fsz "$part") != $sz for $part (part kept, symlink kept)"; rc=4; continue; }
  a=$(ionice -c3 nice -n 19 sha256sum "$src" | cut -d' ' -f1)
  b=$(ionice -c3 nice -n 19 sha256sum "$part" | cut -d' ' -f1)
  if [ -z "$a" ] || [ "$a" != "$b" ]; then say "MISMATCH $n: HDD ${a:-none} vs copy ${b:-none}: removing the script's own part file, symlink kept"; rm -f "$part"; rc=4; continue; fi
  logged=$(grep "PARKED .*/$n -> " "$PARKLOG" 2>/dev/null | tail -1 | sed -n 's/.*(\([0-9a-f]\{16\}\))$/\1/p')
  if [ -n "$logged" ] && [ "$logged" != "$(echo "$a" | cut -c1-16)" ]; then
    say "MISMATCH $n: the HDD file hashes to $(echo "$a" | cut -c1-16) but the park run logged $logged: the archive copy changed since parking; part removed, symlink kept"; rm -f "$part"; rc=4; continue
  fi
  [ -n "$logged" ] || say "note: no park-log entry for $n in $PARKLOG (HDD-vs-copy match only)"
  mv -fT "$part" "$dst" && [ ! -L "$dst" ] && [ "$(fsz "$dst")" = "$sz" ] || { say "ERROR: could not replace the symlink of $n by the copy"; rc=6; continue; }
  say "UNPARKED $dst ($sz bytes, sha256 $a): the symlink is replaced by the real file; archive copy $src untouched"
done
say "free after: $(( $(free_b "$DATA") / 1048576 )) MiB"
finish $rc
