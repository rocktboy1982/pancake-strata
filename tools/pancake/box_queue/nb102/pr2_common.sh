# pr2_common.sh - sourced by the stages nbposinkbin nbposinksmoke nbposinkscreen (Inkling verification of the FINAL positives line on build-pos27).  POSIX sh, safe under `sh -u`.
# PC-written 2026-12-05, NOT RUN on the box, NOT queued.  Self contained: it sources only nb_common.sh (D R NR say finish need_floor busy free_gib), NOT the old chain / cmb common files
# (those have hard paths, the STOCK sha guard and the ink-all proof of the old binary).  The helper functions below (tokdiff, make_tsv, split_answers, ...) are copies of ink_cmb_common.sh.
# Overrides for stub tests ONLY (the real stages never set them): NB_D NB_N NB_R PR2_P PR2_DATA PR2_WT PR2_IDS PR2_PY PR2_NOROCM PR2_FLOOR_GIB.
D=${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}
N=${NB_N:-$D/nb102}      # 10.2 package (nb102): its nb_common.sh carries the runtime-proof sampler
. "$N/nb_common.sh"
P2=${PR2_P:-$D/nb102}
DATA=${PR2_DATA:-/home/dan/clone-of-d/Strata-data/inkling2-mini}
MODEL=$DATA/Inkling-2-Mini-SQ-10.strata
VISION=$DATA/Inkling-2-Mini-Vision-v2.strata
DF2=$DATA/dflash2.safetensors
TOK=$DATA/tokenizer
VRAM_EXPERTS_GIB=9.81            # = ink_common.sh for SQ-10 on a 20 GiB card (the value every earlier Inkling stage used)
WT=${PR2_WT:-$D/pos27wt}         # the SAME tree as the binary (server front end, corpus, pancake_profile.py); PR2_WT=$D/inkwt takes the old chain's tools tree
IDS=${PR2_IDS:-$D/results/ink/inkcmb/ids}   # ids-N.txt of the finished stage inkcmbids (real text, nested prefixes of one corpus text)
IK=$D/inkling
INK_ROCM=${INK_ROCM:-/opt/rocm/core-10.2}   # 10.2 ONLY (owner decision 2026-12-05): the 10.0 default of the old file is gone
case "$INK_ROCM" in /opt/rocm/core-10.2) ;; *) echo "ERROR INK_ROCM=$INK_ROCM is not /opt/rocm/core-10.2: no result may come from another runtime"; exit 2;; esac
STRATA_ROCM_ROOT=$INK_ROCM; export STRATA_ROCM_ROOT
SUF=-102                 # every build / binary name of these stages carries the 10.2 suffix
PYV=${PR2_PY:-/home/dan/clone-of-d/src/Strata-win/.venv/bin/python}
[ -x "$PYV" ] || PYV=python3
if [ "${PR2_NOROCM:-0}" != 1 ]; then
  PATH=$INK_ROCM/bin:$PATH; LD_LIBRARY_PATH=$INK_ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}; ROCM_PATH=$INK_ROCM; HIP_VISIBLE_DEVICES=0
  export PATH LD_LIBRARY_PATH ROCM_PATH HIP_VISIBLE_DEVICES
fi
PYTHONDONTWRITEBYTECODE=1; export PYTHONDONTWRITEBYTECODE
mkdir -p "$D/tmp" 2>/dev/null; TMPDIR=$D/tmp; export TMPDIR
PR2R=$R/pr2; mkdir -p "$PR2R" 2>/dev/null
POSBIN=$D/bin/ink-pos27-102.bin      # the Inkling engine of build-pos27 (stage nbposinkbin; same name as nb_inkbin.sh pos27 would use)
BASEBIN=$D/bin/ink-up27-102.bin      # the Inkling engine of stock v0.2.27 (build-up27), optional
# every INK switch the arms may set: removed from the environment before each run (a stray export can never leak into an "unset" arm)
INK_NAMES="STRATA_INK_DEC_FUSE STRATA_INK_GQA_SHARED STRATA_INK_GQA_SPLITS STRATA_INK_GQA_CHUNK STRATA_INK_DEC_SPLITS STRATA_INK_DEC_SPLITS_MIN_CTX STRATA_INK_HASH"
# marker names: the switches that were SPLIT OUT of the positives (must be absent from the pos27 binary) and the verified members (must be present)
INK_ABSENT="STRATA_INK_GFX11_FAST STRATA_INK_KV_INT8 STRATA_INK_VERIFY_ECAP STRATA_INK_ROUTE_TRACE STRATA_INK_SYNC_H2D"
INK_PRESENT="STRATA_INK_DEC_FUSE STRATA_INK_GQA_SHARED STRATA_INK_DEC_SPLITS"
# rc / usable guards of the build stage nbmake-pos27 (nb_make.sh): results/nbmake-pos27.rc = 0 and its log carries 'NB_USABLE tag=pos27 ... usable=1'
pr2_build_guard() { # $1 = tag (pos27|up27): the 10.2 build nbmake-$1-102 is checked
  set -- "$1-102"
  [ "$(cat "$R/nbmake-$1.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/nbmake-$1.rc is not 0 (stage nbmake-$1 did not finish USABLE)"; return 1; }
  grep -q "NB_USABLE tag=$1 .*usable=1" "$NR/nbmake-$1.log" 2>/dev/null || { say "ERROR no 'NB_USABLE tag=$1 ... usable=1' line in $NR/nbmake-$1.log"; return 1; }
  return 0
}
# the engine file of a build dir (same search as nb_make.sh / nb_inkbin.sh)
pr2_find_ink() { find "$D/build-$1-102" -maxdepth 4 -name strata-inkling -type f 2>/dev/null | head -1; }
pr2_tools() { for _t in sha256sum md5sum cmp awk sed tr df grep timeout env; do command -v "$_t" >/dev/null 2>&1 || { say "ERROR tool $_t missing"; return 1; }; done; return 0; }
# guard of the smoke / screen: binaries (sha against the record of stage nbposinkbin), pack on the nvme, ids, floor
pr2_guard() { # $1 = "needids" to require ids-N.txt for $PR2_CTXS
  pr2_tools || return 1
  [ "$(cat "$R/nbposinkbin.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/nbposinkbin.rc is not 0 (stage nbposinkbin first)"; return 1; }
  [ -x "$POSBIN" ] || { say "ERROR $POSBIN missing"; return 1; }
  _want=$(cut -d' ' -f1 "$R/ink_pos27_102_bin.sha256" 2>/dev/null); _have=$(sha256sum "$POSBIN" | cut -d' ' -f1)
  [ -n "$_want" ] && [ "$_want" = "$_have" ] || { say "ERROR sha256 of $POSBIN ($_have) is not the recorded one ($_want)"; return 1; }
  BASEMODE=sibling; [ "$(cat "$R/nbposinkbin.base" 2>/dev/null)" = up27 ] && [ -x "$BASEBIN" ] && BASEMODE=stock
  if [ "$BASEMODE" = stock ]; then
    _wb=$(cut -d' ' -f1 "$R/ink_up27_102_bin.sha256" 2>/dev/null); _hb=$(sha256sum "$BASEBIN" | cut -d' ' -f1)
    [ -n "$_wb" ] && [ "$_wb" = "$_hb" ] || { say "ERROR sha256 of $BASEBIN ($_hb) is not the recorded one ($_wb)"; return 1; }
  fi
  [ -f "$MODEL.ok" ] || { say "ERROR pack not verified ($MODEL.ok missing)"; return 1; }
  HDDPACK=0; for _pf in "$MODEL" "$VISION" "$DF2"; do [ -e "$_pf" ] || { say "ERROR $_pf missing"; return 1; }; if [ -L "$_pf" ]; then say "NOTE $_pf is a symlink (HDD)"; HDDPACK=1; fi; done
  [ "$HDDPACK" = 0 ] || [ "${INK_ALLOW_HDD:-0}" = 1 ] || { say "ERROR pack / vision / drafter still a symlink to the HDD: stage nbpos-ink-unpark first (INK_ALLOW_HDD=1 overrides: cold loads)"; return 1; }
  _f=$(free_gib "$D"); [ "${_f:-0}" -ge "${PR2_FLOOR_GIB:-25}" ] || { say "ERROR free disk ${_f:-?} GiB below the floor ${PR2_FLOOR_GIB:-25} GiB"; return 1; }
  if [ "${1:-}" = needids ]; then
    for _n in $PR2_CTXS; do [ -s "$IDS/ids-$_n.txt" ] || { say "ERROR $IDS/ids-$_n.txt missing (stage inkcmbids made it on 2026-12-04)"; return 1; }; done
  fi
  return 0
}
# ---- helpers (copies of ink_cmb_common.sh)
MAXC_FOR() { m=$(( $1 + 512 )); [ "$m" -ge 8192 ] || m=8192; echo "$m"; }
max_of() { _m=0; for _n in $1; do [ "$_n" -gt "$_m" ] && _m=$_n; done; echo "$_m"; }
make_tsv() { : > "$2"; for _n in $1; do { printf 'L%s\t' "$_n"; tr -d '\r\n' < "$IDS/ids-$_n.txt"; printf '\t%s\n' "$3"; } >> "$2"; done; }
split_answers() { mkdir -p "$2"; awk -F'\t' -v dir="$2" '{ p = substr($1, 2) + 0; n = split($2, a, ","); s = ""; for (i = p + 1; i <= n; i++) s = s (i > p + 1 ? "," : "") a[i]; print s > (dir "/" $1 ".ans") }' "$1"; }
# tokdiff A B -> "common_prefix_tokens tokens_in_A tokens_in_B"
tokdiff() { awk -F, 'NR==FNR { if (NF > n) n = NF; for (i = 1; i <= NF; i++) a[i] = $i; next } { m = NF; k = 0; for (i = 1; i <= NF && i <= n; i++) { if ($i != a[i]) break; k++ } print k, n, m }' "$1" "$2"; }
# envrun "A=1 B=2" cmd args... : run with every INK switch removed from the environment first, then the arm's words
INK_ENVU=""; for _n in $INK_NAMES; do INK_ENVU="$INK_ENVU -u $_n"; done
envrun() { _w=$1; shift; env $INK_ENVU $_w "$@"; }
# proofs_missing LIST FILE... -> the '|' separated proofs that are in none of the files, each in [ ]
proofs_missing() {
  _pl=$1; shift
  printf '%s\n' "$_pl" | tr '|' '\n' | while IFS= read -r _p; do
    [ -n "$_p" ] || continue
    grep -q -a -F -- "$_p" "$@" 2>/dev/null || printf '[%s] ' "$_p"
  done
}
# present_any LIST FILE... -> the '|' separated strings that ARE in a file (used for the must-be-absent lists)
present_any() {
  _pl=$1; shift
  printf '%s\n' "$_pl" | tr '|' '\n' | while IFS= read -r _p; do
    [ -n "$_p" ] || continue
    grep -q -a -F -- "$_p" "$@" 2>/dev/null && printf '[%s] ' "$_p"
  done
}
# the exact env of `--profile pancake-inkling-longctx`: INK_ENV of terminal/strata_control/pancake_profile.py at the head, read as text (no import). Prints "A=1 B=2 C=3" or nothing
pr2_profile_env() {
  _pf=$WT/terminal/strata_control/pancake_profile.py; [ -f "$_pf" ] || return 1
  grep -E '^INK_ENV = \{' "$_pf" | head -1 | sed -e 's/^[^{]*{//' -e 's/}.*$//' | tr ',' '\n' | sed -e 's/[" ]//g' -e 's/:/=/' | grep '=' | sort | tr '\n' ' ' | sed 's/ $//'
}
