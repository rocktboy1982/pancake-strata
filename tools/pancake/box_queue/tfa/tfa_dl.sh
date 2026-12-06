#!/bin/sh
# tfa_dl.sh KEY : resumable, hash-verified download of ONE model file to the HDD (owner 2026-12-03: 'ok to download but it needs to be on the hdd').  NOT RUN.
# KEY: q36q6 (Qwen3.6 UD-Q6_K_XL 32.6 GB) | q36q8 (Qwen3.6 Q8_0 37.8 GB) | ornq4 (Ornith Q4_K_M 21.7 GB) | ornq6 (Ornith Q6_K 29.2 GB)
# Source, size and sha256 are the PINNED values of terminal/setup.py (QWEN36_FILES / ORNITH_FILES, HF_REVISIONS), the same ones setup.py checks.  Public repositories, no token.
# Target: $HDD/archive-pancake/models-new/<sub>/<file> ; the nvme gets only a symlink dir $DATA/models-new/<sub> -> that folder (a symlink, no file bytes).
# Safety: refuses when the HDD would drop below 30 GiB free after the file; ionice idle + nice 19; curl -C - resumes a .part; a size or hash mismatch RENAMES the part to .bad-<time> (nothing is deleted); never touches an existing real file.
# Marker state-tfa/dl-KEY.done on success; log results/tfa-dl-KEY.log (the stage writes stdout there); last line: tfa-dl-KEY DONE rc=N.
. "${TFA_COMMON:-$(dirname "$0")/tfa_common.sh}"
KEY=${1:-none}
EP=${TFA_HF:-https://huggingface.co}
case "$KEY" in
  q36q6) REPO=unsloth/Qwen3.6-35B-A3B-MTP-GGUF; REV=5bc3e238d916f48a861bac2f8a1990a0e9b7e98d; FILE=Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf; SIZE=32611711264; SHA=35fce994cd36104a7dc1bd8a4bdf13778145664c00fdef6773aebc9246e5019c; SUB=qwen36-UD-Q6_K_XL;;
  q36q8) REPO=unsloth/Qwen3.6-35B-A3B-MTP-GGUF; REV=5bc3e238d916f48a861bac2f8a1990a0e9b7e98d; FILE=Qwen3.6-35B-A3B-Q8_0.gguf; SIZE=37801097504; SHA=c1283d8b80c3e38b2735ddbc9766d3b3126f44d6c484be419d4e101d09a76131; SUB=qwen36-Q8_0;;
  ornq4) REPO=ornith-ai/Ornith-1.5-35B-A3B-GGUF; REV=12393612fd4f730ff5aadc23e9b8f9648aa49ceb; FILE=Ornith-1.5-35B-Q4_K_M.gguf; SIZE=21713463040; SHA=42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f; SUB=ornith-Q4_K_M;;
  ornq6) REPO=ornith-ai/Ornith-1.5-35B-A3B-GGUF; REV=12393612fd4f730ff5aadc23e9b8f9648aa49ceb; FILE=Ornith-1.5-35B-Q6_K.gguf; SIZE=29208731392; SHA=15d4658bbfc9c6034621729c15bbb50662c82b32a7ddd9624a1e545a74bdbb4b; SUB=ornith-Q6_K;;
  *) fail "tfa-dl-$KEY" 2 "unknown key (q36q6 q36q8 ornq4 ornq6)";;
esac
SIZE=${TFA_TEST_SIZE:-$SIZE}; SHA=${TFA_TEST_SHA:-$SHA}      # test hooks for the stub dry-run only
ST=tfa-dl-$KEY
URL=$EP/$REPO/resolve/$REV/$FILE
DEST=$HDD/archive-pancake/models-new/$SUB
mkdir -p "$DEST" || fail $ST 2 "cannot create $DEST"
F=$DEST/$FILE
link_it() {
  mkdir -p "$DATA/models-new" || return 1
  L=$DATA/models-new/$SUB
  if [ -L "$L" ]; then return 0; fi
  [ ! -e "$L" ] || { say "WARNING $L exists and is not a symlink: left alone"; return 1; }
  ln -s "$DEST" "$L"
}
if [ -f "$F" ] && [ -f "$F.sha.ok" ] && [ "$(stat -c %s "$F")" = "$SIZE" ]; then
  link_it; touch "$S/dl-$KEY.done"; echo 0 > "$R/$ST.rc"; say "$ST already verified"; echo "$ST DONE rc=0"; exit 0
fi
[ ! -e "$F" ] || fail $ST 2 "$F exists without a verified marker: not touched (hash it by hand)"
have=0; [ -f "$F.part" ] && have=$(stat -c %s "$F.part")
[ "$have" -le "$SIZE" ] || fail $ST 4 "$F.part is larger than the pinned size"
need=$((SIZE - have)); avail=$(free_bytes "$HDD"); floor=$((30 * 1073741824))
[ $((avail - need)) -ge $floor ] || fail $ST 3 "HDD free $avail B - need $need B would leave less than 30 GiB"
say "$ST start: $URL -> $F.part (have $have of $SIZE B)"
n=0
while :; do
  ionice -c3 nice -n 19 curl -L --fail --silent --show-error --retry 3 --retry-delay 20 --connect-timeout 30 -C - -o "$F.part" "$URL"
  rc=$?
  have=0; [ -f "$F.part" ] && have=$(stat -c %s "$F.part")
  [ "$have" = "$SIZE" ] && break
  n=$((n + 1)); say "$ST curl rc=$rc size $have of $SIZE (attempt $n)"
  [ $n -lt 8 ] || fail $ST 5 "incomplete after 8 attempts ($have of $SIZE)"
  sleep ${TFA_RETRY_S:-30}
done
say "$ST downloaded, hashing (ionice idle)"
got=$(ionice -c3 nice -n 19 sha256sum "$F.part" | cut -d' ' -f1)
if [ "$got" != "$SHA" ]; then mv "$F.part" "$F.bad-$(date +%H%M%S)"; fail $ST 6 "sha256 $got != $SHA (part renamed .bad-*, nothing deleted)"; fi
mv "$F.part" "$F" && echo "$SHA $FILE $SIZE" > "$F.sha.ok" || fail $ST 2 "rename failed"
link_it
touch "$S/dl-$KEY.done"; echo 0 > "$R/$ST.rc"
say "$ST OK"; echo "$ST DONE rc=0"; exit 0
