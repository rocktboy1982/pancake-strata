#!/bin/sh
# q36pf_pre.sh STAGE CHECK...  guard line of the q36pf-* stages (first command of each chain).  rc 0 = go.  NOT RUN.  POSIX sh, safe under sh -u.
# CHECK words: nvme25 | built (results/q36pfmake.rc holds 0 and the engine file of build-q36pf exists: an alias because stage lines must not carry the gate word)
#              | hddlink:SUBDIR (as tfa_pre.sh) | nvmemodel (the Qwen3.6 UD-Q4_K_XL GGUF is on the nvme) | rc0:FILE
. "${TFA_COMMON:-/home/dan/clone-of-d/pancake-box/leads-test/tfa/tfa_common.sh}"
ST=${1:-q36pf-unnamed}; [ $# -ge 1 ] && shift
for c in "$@"; do
  case "$c" in
    nvme25) need_free "$ST" "$NVME" 25;;
    built) [ "$(cat "$R/q36pfmake.rc" 2>/dev/null)" = 0 ] || fail "$ST" 2 "results/q36pfmake.rc is not 0: the q36pfmake stage did not finish clean"
           need_bin "$ST" "$D/build-q36pf/strata";;
    nvmemodel) need_file "$ST" "$NVME/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf";;
    hddlink:*) sub=${c#hddlink:}; L=$DATA/models-new/$sub
               [ -L "$L" ] || fail "$ST" 2 "$L is not a symlink"
               set -- "$L"/*.gguf; [ -f "$1" ] || fail "$ST" 2 "no gguf under $L"
               [ -f "$1.sha.ok" ] || fail "$ST" 2 "no verified marker beside $1";;
    rc0:*) [ "$(cat "$R/${c#rc0:}" 2>/dev/null)" = 0 ] || fail "$ST" 2 "results/${c#rc0:} is not 0";;
    *) fail "$ST" 2 "unknown check word $c";;
  esac
done
say "$ST guards ok"
exit 0
