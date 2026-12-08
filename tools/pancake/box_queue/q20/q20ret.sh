#!/bin/sh
# q20ret.sh (stage q20ret): copy the Q2_0 first shard (and mtp-q2_0.gguf) BACK from the HDD to the nvme.  Prepared on the PC 2026-12-03, NOT RUN.
# State on the box (2026-12-03 ~14:00, read with ls): Strata-data/models/Q2_0/...-00001-of-00002.gguf and Strata-data/mtp/mtp-q2_0.gguf are SYMLINKS to
# /mnt/hdd1/archive-pancake/...; the real files are on the HDD (shard 37,623,740,192 B, mtp 889,017,216 B).  SHA-256 prefixes (16 hex) verified when they were moved:
# shard 69820c02ec7d0b45, mtp a22206a4d74eafbf.  packs/q2_0 never left the nvme (its HDD copy MISMATCHED: it is not used and not trusted).
# Steps: (1) disk ledger check for BOTH items up front (refuse, rc 3, if free after the copy would be below the floor, default 25 GiB);
#        (2) rsync to <name>.q20part next to the symlink (idle I/O class, --bwlimit), (3) size + SHA-256 of the copy against the expected prefix,
#        (4) only then rename the part over the symlink (mv -T replaces the link itself, the HDD file is NOT touched), (5) packs/q2_0 integrity (same dir-hash recipe as move_to_hdd.sh,
#        expected cea57d6494ae6117 = the nvme side of the 13:16 log line), (6) state marker $D/state-q20/ret.ok.  On a hash mismatch the script's OWN part file is removed (it would hold 35 GB of disk) and rc 4 is returned.
# mtp-q2_0.gguf is NOT read by the engine on Linux (--mtp points at mtp/rt, whose experts.bin is on the nvme; drafting.py:1238 reads the .gguf only on a Mac); it is copied by default because the owner order names it;
# Q20RET_MTP=0 skips it (saves 0.83 GiB).  Env: Q20RET_FLOOR_GIB (25), Q20RET_BWLIMIT (KB/s, default 120000), Q20RET_MTP (1).
# Last line: Q20RET_DONE rc=N.  Log: results/q20ret.log (+ stdout).
D=/home/dan/clone-of-d/pancake-box/leads-test
DATA=/home/dan/clone-of-d/Strata-data
RES=$D/results; LOG=$RES/q20ret.log; ST=$D/state-q20
FLOOR_GIB=${Q20RET_FLOOR_GIB:-25}; BW=${Q20RET_BWLIMIT:-120000}; WITH_MTP=${Q20RET_MTP:-1}
mkdir -p "$RES" "$ST" "$D/tmp"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
finish() { say "Q20RET_DONE rc=$1"; echo "$1" > "$RES/q20ret.rc"; exit "$1"; }
free_b() { df -B1 --output=avail "$1" | tail -1 | tr -d ' '; }
fsz() { [ -f "$1" ] && stat -c %s "$1" || echo 0; }

SHARD=$DATA/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf; SHARD_SZ=37623740192; SHARD_H=69820c02ec7d0b45
MTP=$DATA/mtp/mtp-q2_0.gguf;                                                  MTP_SZ=889017216;     MTP_H=a22206a4d74eafbf
PACK=$DATA/packs/q2_0;                                                        PACK_H=cea57d6494ae6117
FLOOR=$((FLOOR_GIB * 1073741824))

# item state: "ok" (real file, size right, marker with the hash), "link" (needs the copy), "bad"
need_for() { # need_for DST SZ -> bytes still to be written
  if [ -L "$1" ]; then echo $(( $2 - $(fsz "$1.q20part") )); elif [ -f "$1" ] && [ "$(fsz "$1")" = "$2" ]; then echo 0; else echo "BAD"; fi
}
say "START q20ret floor=${FLOOR_GIB}GiB bwlimit=${BW}KB/s mtp=$WITH_MTP; free now $(( $(free_b "$DATA") / 1048576 )) MiB"
touch "$DATA/.q20ret-probe" 2>/dev/null && rm -f "$DATA/.q20ret-probe" || { say "ERROR: $DATA not writable"; finish 2; }

N1=$(need_for "$SHARD" $SHARD_SZ); N2=0
[ "$WITH_MTP" = 1 ] && N2=$(need_for "$MTP" $MTP_SZ)
[ "$N1" = BAD ] && { say "ERROR: $SHARD is neither a symlink nor a complete real file"; finish 2; }
[ "$N2" = BAD ] && { say "ERROR: $MTP is neither a symlink nor a complete real file"; finish 2; }
NEED=$((N1 + N2)); FREE=$(free_b "$DATA")
say "ledger: need $((NEED / 1048576)) MiB (shard $((N1 / 1048576)) + mtp $((N2 / 1048576))), free $((FREE / 1048576)) MiB, floor $((FLOOR / 1048576)) MiB, free after $(( (FREE - NEED) / 1048576 )) MiB"
if [ $((FREE - NEED)) -lt $FLOOR ]; then
  say "REFUSED: the copy would leave $(( (FREE - NEED) / 1073741824 )) GiB free, below the ${FLOOR_GIB} GiB floor. Free space first (second-pass cleanup / park Inkling files with hddpark.sh), or Q20RET_MTP=0 (-0.83 GiB), then re-run."
  finish 3
fi

copy_item() { # copy_item DST SZ HASH
  dst=$1; sz=$2; want=$3; part=$dst.q20part
  [ -L "$dst" ] || { say "$dst: already a real file (size ok): hash check only"; part=$dst; }
  if [ -L "$dst" ]; then
    src=$(readlink -f "$dst")
    [ -f "$src" ] && [ "$(fsz "$src")" = "$sz" ] || { say "ERROR: source $src missing or wrong size (is /mnt/hdd1 mounted? sudo mount ... ntfs3 as in the 13:05 move)"; return 2; }
    say "COPY $src -> $part ($((sz / 1048576)) MiB)"
    ionice -c3 nice -n 19 rsync -a --partial --inplace --bwlimit=$BW "$src" "$part" >> "$LOG" 2>&1 &
    rp=$!
    while kill -0 $rp 2>/dev/null; do sleep 30; say "  copy $(( $(fsz "$part") * 100 / sz ))% ($(( $(fsz "$part") / 1048576 )) MiB), free $(( $(free_b "$DATA") / 1048576 )) MiB"; done
    wait $rp || { say "ERROR rsync failed for $dst (part kept for a resume)"; return 5; }
  fi
  [ "$(fsz "$part")" = "$sz" ] || { say "ERROR size $(fsz "$part") != $sz for $part"; return 4; }
  say "SHA-256 of $part (expect $want)"
  h=$(ionice -c3 nice -n 19 sha256sum "$part" | cut -c1-16)
  if [ "$h" != "$want" ]; then say "MISMATCH $h != $want: removing the script's own part file $part"; [ "$part" != "$dst" ] && rm -f "$part"; return 4; fi
  if [ "$part" != "$dst" ]; then mv -fT "$part" "$dst" && say "VERIFIED $dst ($h): the symlink is replaced by the real file (the HDD copy is untouched)" || return 6; fi
  echo "$h $(date '+%F %T')" > "$ST/$(basename "$dst").ok"
  return 0
}
rc=0
copy_item "$SHARD" $SHARD_SZ $SHARD_H || rc=$?
[ $rc = 0 ] && [ "$WITH_MTP" = 1 ] && { copy_item "$MTP" $MTP_SZ $MTP_H || rc=$?; }
if [ $rc = 0 ]; then
  # P0 pack check: packs/q2_0 stayed on the nvme; same recipe as move_to_hdd.sh
  ph=$(cd "$PACK" && find . -type f -print0 | sort -z | xargs -0 ionice -c3 sha256sum | sha256sum | cut -c1-16)
  if [ "$ph" = "$PACK_H" ]; then say "packs/q2_0 dir hash $ph = expected (nvme side)"; else say "WARNING: packs/q2_0 dir hash $ph != $PACK_H: the nvme pack changed since 13:16 or the recipe differs; do not run before reading why"; rc=7; fi
  for f in dense.bin index.txt native_experts.txt conversions.json; do [ -s "$PACK/$f" ] || { say "ERROR: $PACK/$f missing or empty"; rc=7; }; done
  head -1 "$PACK/native_experts.txt" | grep -q "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf" && say "native_experts.txt names the shard (arena payload 33,973,862,400 B = 31.64 GiB, from its header)" || { say "ERROR: native_experts.txt does not name the Q2_0 shard"; rc=7; }
fi
ls -l "$SHARD" "$MTP" >> "$LOG" 2>&1
say "free after: $(( $(free_b "$DATA") / 1048576 )) MiB"
[ $rc = 0 ] && echo "$(date '+%F %T')" > "$ST/ret.ok"
finish $rc
