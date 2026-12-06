#!/bin/sh
# q4_dl.sh (stage q4dl): download the Qwen4-35B-A3B UD-IQ4_XS GGUF pack + the shared PLE (n-gram) shard + Unsloth's MTP sidecar to the HDD ONLY.  PC-written 2026-12-05, NOT RUN.
# Source (all MEASURED by a read-only fetch of the HF tree API on 2026-12-05 and equal to upstream v0.2.27 terminal/strata_control/qwen4_family.py GGUF_QUANTS / GGUF_FILES):
#   repo unsloth/Qwen4-35B-A3B-GGUF  revision 85a51187d937d87d799be9a10fa30732ee31432c   (public; no token)
#   UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf   20,516,282,464 B  sha256 513d029c...120c
#   UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf   11,520,258,240 B  sha256 419b9385...c4b4   (the PLE table, byte-identical in every quant; saved under upstream's local name ...UD-Q4_K_XL-00002...)
#   MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf                           2,006,805,984 B  sha256 397b01d2...1f89   (upstream v0.2.27 NO LONGER downloads it: its default drafter is built from the Qwen repo, q4_prep.sh route A; this file feeds route B)
# Writes only under $HDDROOT (/mnt/hdd1/archive-pancake/models-new/qwen4-35b-a3b).  Resumable (curl -C -), idle I/O class (ionice -c3, nice 19), rate-limited (Q4_RATE, default 30M = under the ~40 MB/s once MEASURED).
# Refuses (rc 3) when the nvme is below 25 GiB free or the HDD would drop below 30 GiB free after the remaining bytes.  Verifies size + sha256 of every file; a mismatch moves the file to NAME.bad (rc 4).
# rc: 0 ok | 2 refused input | 3 disk floor | 4 size/sha256 mismatch | 5 network failure after retries.  Records results/q4/q4dl.sizes.txt (name bytes sha256 verified).  Last line: Q4DL_DONE rc=N
# Runs fine beside a GPU stage (idle class); it does not check busy().  Query / headers carry no personal or project data (User-Agent q4dl/1).
set -u
STAGE=q4dl
. "${Q4_Q:-${Q4_D:-/home/dan/clone-of-d/pancake-box/leads-test}/q4}/q4_common.sh"
REV=85a51187d937d87d799be9a10fa30732ee31432c
BASEURL=${Q4_URL:-https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$REV}
RATE=${Q4_RATE:-30M}
TABLE=${Q4_TABLE:-$Q/q4_dl.table}
if [ ! -f "$TABLE" ]; then
  TABLE=$QR/q4_dl.table.default
  cat > "$TABLE" <<'T'
Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|20516282464|513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c|UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf|11520258240|419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4|UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
mtp-Qwen4-35B-A3B-Q8_0.gguf|2006805984|397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89|MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
T
fi
command -v curl >/dev/null 2>&1 || { say "ERROR no curl"; finish 2; }
command -v sha256sum >/dev/null 2>&1 || { say "ERROR no sha256sum"; finish 2; }
[ -d "$HDDROOT_MNT" ] && case "$HDDROOT" in /mnt/hdd1/*|"${Q4_HDDROOT:-/nonexistent}") :;; *) say "ERROR HDDROOT $HDDROOT is not on /mnt/hdd1"; finish 2;; esac
if [ "${Q4_HDDROOT:-}" = "" ]; then mountpoint -q /mnt/hdd1 2>/dev/null || [ -d /mnt/hdd1/archive-pancake ] || { say "ERROR /mnt/hdd1/archive-pancake missing (HDD not mounted)"; finish 2; }; fi
need_nvme
mkdir -p "$HDDROOT" || { say "ERROR cannot create $HDDROOT"; finish 2; }
: > "$QR/q4dl.sizes.txt"
# remaining bytes of every file not yet verified
REMAIN=0
while IFS='|' read -r NAME BYTES SHA RPATH; do
  [ -n "$NAME" ] || continue
  if [ -f "$HDDROOT/$NAME.ok" ] && [ -f "$HDDROOT/$NAME" ] && [ "$(stat -c %s "$HDDROOT/$NAME")" = "$BYTES" ]; then continue; fi
  have=0; [ -f "$HDDROOT/$NAME.part" ] && have=$(stat -c %s "$HDDROOT/$NAME.part")
  REMAIN=$(( REMAIN + BYTES - have ))
done < "$TABLE"
NEEDG=$(( REMAIN / 1073741824 + 1 ))
say "remaining to download: $REMAIN B (~$NEEDG GiB); HDD free $(free_gib "$HDDROOT_MNT") GiB; nvme free $(free_gib "$NVME") GiB; rate limit $RATE"
need_hdd "$NEEDG"
FAILRC=0
while IFS='|' read -r NAME BYTES SHA RPATH; do
  [ -n "$NAME" ] || continue
  DST=$HDDROOT/$NAME
  if [ -f "$DST.ok" ] && [ -f "$DST" ] && [ "$(stat -c %s "$DST")" = "$BYTES" ]; then
    say "$NAME already verified (.ok), skipped"; echo "$NAME $BYTES $SHA verified-earlier" >> "$QR/q4dl.sizes.txt"; continue
  fi
  have=0; [ -f "$DST.part" ] && have=$(stat -c %s "$DST.part")
  need_hdd $(( (BYTES - have) / 1073741824 + 1 ))
  need_nvme
  try=0
  while :; do
    cur=0; [ -f "$DST.part" ] && cur=$(stat -c %s "$DST.part")
    [ "$cur" = "$BYTES" ] && break
    [ "$cur" -gt "$BYTES" ] && { say "ERROR $NAME.part is larger than expected ($cur > $BYTES): moved to .bad"; mv "$DST.part" "$DST.bad"; finish 4; }
    try=$((try + 1))
    [ $try -le 6 ] || { say "ERROR $NAME: network failure after 6 tries ($cur of $BYTES bytes kept for resume)"; FAILRC=5; break; }
    say "download $NAME try $try from byte $cur of $BYTES"
    $IDLE curl -L --fail -sS -C - --limit-rate "$RATE" --connect-timeout 30 --retry 3 --retry-delay 10 -A "q4dl/1" -o "$DST.part" "$BASEURL/$RPATH" 2>> "$QR/q4dl.curl.err"
    crc=$?
    say "curl rc=$crc, $(stat -c %s "$DST.part" 2>/dev/null || echo 0) B on disk"
    [ "$crc" = 0 ] || sleep 20
  done
  [ "$FAILRC" = 0 ] || break
  say "verify sha256 of $NAME (idle class)"
  got=$($IDLE sha256sum "$DST.part" | cut -d' ' -f1)
  if [ "$got" != "$SHA" ]; then
    say "ERROR $NAME sha256 $got != $SHA: moved to $NAME.bad"; mv "$DST.part" "$DST.bad"; echo "$NAME $BYTES $got MISMATCH" >> "$QR/q4dl.sizes.txt"; finish 4
  fi
  mv "$DST.part" "$DST" && echo "$BYTES $SHA" > "$DST.ok"
  echo "$NAME $BYTES $SHA verified" >> "$QR/q4dl.sizes.txt"; say "$NAME OK ($BYTES B, sha256 verified)"
done < "$TABLE"
[ "$FAILRC" = 0 ] || finish "$FAILRC"
cat "$QR/q4dl.sizes.txt"; say "HDD free after: $(free_gib "$HDDROOT_MNT") GiB; nvme free: $(free_gib "$NVME") GiB"
finish 0
