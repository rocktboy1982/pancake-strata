#!/bin/sh
# tfa_pre.sh STAGE CHECK...   guard line of the tfa-* spec stages (first command of the stage chain).  rc 0 = go.  NOT RUN.
# CHECK words: nvme25 (nvme free >= 25 GiB) | q20real (Q2_0 shard 1 is a real file and state-q20/ret.ok exists) | exe:p24|q20|at (the engine binary of build-p24 / build-q20 / build-hb-at-102: an alias because stage lines must not carry the gate word) | bin:PATH | rc0:FILE (a results/ rc file holds 0)
#              | file:PATH | hddlink:SUBDIR (Strata-data/models-new/SUBDIR is a symlink into the hdd and holds a *.gguf that is a verified file: .sha.ok beside it)
. "${TFA_COMMON:-$(dirname "$0")/tfa_common.sh}"
ST=${1:-tfa-unnamed}; [ $# -ge 1 ] && shift
for c in "$@"; do
  case "$c" in
    nvme25) need_free "$ST" "$NVME" 25;;
    q20real) SH=$DATA/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
             [ ! -L "$SH" ] && [ -f "$SH" ] && [ -f "$D/state-q20/ret.ok" ] || fail "$ST" 2 "Q2_0 shard is missing or parked (symlink): q20ret not done or q20park2 already ran";;
    exe:*) case "${c#exe:}" in p24) need_bin "$ST" "$D/build-p24/strata";; q20) need_bin "$ST" "$D/build-q20/strata";; at) need_bin "$ST" "$D/build-hb-at-102/strata";; *) fail "$ST" 2 "unknown exe alias $c";; esac;;
    bin:*) need_bin "$ST" "${c#bin:}";;
    file:*) need_file "$ST" "${c#file:}";;
    rc0:*) [ "$(cat "$R/${c#rc0:}" 2>/dev/null)" = 0 ] || fail "$ST" 2 "results/${c#rc0:} is not 0";;
    hddlink:*) sub=${c#hddlink:}; L=$DATA/models-new/$sub
               [ -L "$L" ] || fail "$ST" 2 "$L is not a symlink: the download stage did not run"
               set -- "$L"/*.gguf; [ -f "$1" ] || fail "$ST" 2 "no gguf under $L"
               [ -f "$1.sha.ok" ] || fail "$ST" 2 "no verified marker beside $1";;
    *) fail "$ST" 2 "unknown check word $c";;
  esac
done
say "$ST guards ok"
exit 0
