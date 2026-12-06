#!/bin/sh
# rd_run.sh [--dry-run] BUILD-DIR-NAME ORIGINAL-STAGE-COMMAND...      PC-written 2026-12-05, NOT RUN on the box.
# The REDIRECT SHIM: run an existing stage (spec files + stage scripts of the old packages) against ANOTHER build WITHOUT editing any original.
#   BUILD-DIR-NAME: build-pos27 | build-dev27 | build-up27 | build-pos27-102 | build-dev27-102     (the builds of nb_make.sh; nothing else is accepted)
#   ORIGINAL COMMAND: the command field of the old stages.txt line, either as words or as ONE quoted string (compound lines with && need the quotes).
# What it does (all copies live in $D/rd/<stage>/, the originals are never written; their sha256 is recorded before and compared after):
#   1. rd_patch.py makes patched COPIES of every directory the command names that holds an old build / worktree / env-file / rc / Inkling-binary token (spec JSON: the exe values only),
#      prints the diff, the sha256 of every original and of every patched copy, the patched command;  every patched *.sh is `sh -n` checked here, ON THE BOX, before it is used.
#   2. it exports the override variables the old packages already know (CL_EXE TL_EXE TRN_EXE Q36KV_EXE GDN_EXE MP_EXE KN_EXE B4_EXE + *_ENVFILE, TL_TREE ..., INK_BIN for Inkling stages),
#   2b. results of the SAME label from an older run are MOVED to $D/results/rd-old/ (nothing deleted),
#   3. writes the result header $D/results/nb/<stage>.rd-header.txt (binary path, sha256, size, mtime, worktree head, original + patched command, hashes) [+ $D/results/<RD_LABEL>.rd-binary.txt when RD_LABEL is set],
#   4. runs the patched command (the harness itself is unchanged), while a sampler records /proc/<pid>/exe of every process whose binary lives under $D/build-* or $D/bin (read only),
#   5. PROOF (rd_proof.py): every 'engine started: <exe>' line of every log written during the run must name the target binary; another build dir's binary = RD_PROOF BAD = VOID, rc 7.
# Environment: RD_STAGE (stage name; default adhoc-PID), RD_SUBST 'old=new;old2=new2' (label renames, e.g. results labels that already exist), RD_LABEL, RD_D (stub tests only), RD_PY (default python3),
#   RD_NOPROC=1 (stub tests: no /proc sampler), RD_NOGATE=1 (stub tests: skip the nbmake rc gate).
# Last lines: RD_PROOF ... / RD_DONE stage=S target=T rc=N proof=ok|BAD|NONE|MISSING.   Exit: the stage rc; 2 = refused (nothing started); 7 = ran but the proof is BAD.
set -u
D=${RD_D:-/home/dan/clone-of-d/pancake-box/leads-test}
N=${RD_N:-$D/nb}
PY=${RD_PY:-python3}
DRY=0; [ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
[ $# -ge 2 ] || { echo "usage: rd_run.sh [--dry-run] build-pos27|build-dev27|build-up27|build-pos27-102|build-dev27-102 ORIGINAL-COMMAND..."; exit 2; }
BN=$1; shift
CMD="$*"
STAGE=${RD_STAGE:-adhoc-$$}
R=$D/results; NR=$R/nb; RDROOT=$D/rd/$STAGE
mkdir -p "$NR" 2>/dev/null
refuse() { echo "RD_REFUSED stage=$STAGE: $1"; echo "RD_DONE stage=$STAGE target=${TAG:-?} rc=2 proof=none"; exit 2; }
case "$BN" in
  build-pos27|build-dev27|build-up27|build-pos27-102|build-dev27-102) TAG=${BN#build-};;
  *) TAG=""; refuse "build dir name '$BN' is not one of build-pos27 build-dev27 build-up27 build-pos27-102 build-dev27-102";;
esac
BASE=${TAG%-102}
EXE=$D/$BN/strata; ENVF=$D/env-$TAG.sh
[ -x "$EXE" ] || refuse "missing executable $EXE (stage nbmake-$TAG)"
[ -f "$ENVF" ] || refuse "missing env file $ENVF (written by nbmake-$TAG)"
if [ "${RD_NOGATE:-0}" != 1 ]; then [ "$(cat "$R/nbmake-$TAG.rc" 2>/dev/null)" = 0 ] || refuse "results/nbmake-$TAG.rc is not 0 (the build is not USABLE)"; fi
command -v "$PY" >/dev/null 2>&1 || refuse "no $PY"
SUBARGS=""
if [ -n "${RD_SUBST:-}" ]; then
  OLDIFS=$IFS; IFS=';'; for s in $RD_SUBST; do SUBARGS="$SUBARGS --subst $s"; done; IFS=$OLDIFS
fi
echo "rd_run: stage=$STAGE target=$BN exe=$EXE"
# ---- 1. patched copies (the originals are only read)
# shellcheck disable=SC2086
"$PY" -I "$N/rd_patch.py" --d "$D" --tag "$TAG" --rd "$RDROOT" --cmd "$CMD" --out-cmd "$NR/$STAGE.rd-cmd.txt" --report "$NR/$STAGE.rd-report.txt" $SUBARGS || refuse "rd_patch.py failed (see above)"
PCMD=$(cat "$NR/$STAGE.rd-cmd.txt")
echo "---- report head ($NR/$STAGE.rd-report.txt):"; sed -n '1,12p' "$NR/$STAGE.rd-report.txt" | cut -c1-300
echo "---- diff (first 120 lines; the whole diff is in the report):"; sed -n '/^diff (unified/,$p' "$NR/$STAGE.rd-report.txt" | sed -n '2,121p' | cut -c1-260
# sh -n on EVERY patched copy script (box-side audit)
BADSH=0
if [ -d "$RDROOT" ]; then
  for f in $(find "$RDROOT" -type f -name '*.sh' 2>/dev/null); do sh -n "$f" 2>"$NR/$STAGE.shn.err" || { echo "SH_N_FAIL $f: $(head -2 "$NR/$STAGE.shn.err")"; BADSH=1; }; done
fi
[ $BADSH = 0 ] || refuse "a patched script fails sh -n (nothing started)"
echo "$PCMD" | grep -q -E "build-(p24|d24|dm|q20|trn|q36pf|tp|kn|b4|q3k)([^A-Za-z0-9_-]|$)" && echo "WARN: the patched command still names an old build dir: $(echo "$PCMD" | grep -o -E 'build-(p24|d24|dm|q20|trn|q36pf|tp|kn|b4|q3k)[A-Za-z0-9-]*' | sort -u | tr '\n' ' ')"
# originals: hash before
ORIGS=$(grep '^  COPY ' "$NR/$STAGE.rd-report.txt" | awk '{print $2}')
for od in $ORIGS; do find "$od" -type f 2>/dev/null; done | sort | xargs -r sha256sum > "$NR/$STAGE.rd-orig.before" 2>/dev/null
INKX=""
case "$CMD $PCMD" in *inkling*|*ink_*|*ink-*|*s1_ink*) INKX=$D/bin/ink-$BASE.bin; [ -x "$INKX" ] || refuse "Inkling stage: $INKX missing (stage nbink-$BASE)";; esac
# ---- 3. header
sz=$(stat -c %s "$EXE" 2>/dev/null); mt=$(stat -c %y "$EXE" 2>/dev/null | cut -c1-19); sh256=$(sha256sum "$EXE" | cut -d' ' -f1)
{ echo "RD_HEADER stage=$STAGE target=$BN"
  echo "binary=$EXE"; echo "binary_sha256=$sh256"; echo "binary_size=$sz"; echo "binary_mtime=$mt"
  echo "worktree_head=$(head -1 "$R/nbmake-$BASE-head.txt" 2>/dev/null)"
  echo "ink_bin=${INKX:-none}"
  echo "started=$(date '+%F %T')"; echo "original_command=$CMD"; echo "patched_command=$PCMD"
  echo "report=$NR/$STAGE.rd-report.txt"
  grep '^command sha256' "$NR/$STAGE.rd-report.txt"; } > "$NR/$STAGE.rd-header.txt"
[ -z "${RD_LABEL:-}" ] || cp "$NR/$STAGE.rd-header.txt" "$R/$RD_LABEL.rd-binary.txt"
cat "$NR/$STAGE.rd-header.txt" | cut -c1-400
if [ $DRY = 1 ]; then echo "RD_DRYRUN ok: nothing started (copies under $RDROOT)"; echo "RD_DONE stage=$STAGE target=$TAG rc=0 proof=dry"; exit 0; fi
# results of the SAME label from an older binary (the harness refuses to overwrite them): MOVED aside, never deleted
if [ -n "${RD_LABEL:-}" ]; then
  OLDF=$(ls -d "$R/$RD_LABEL".* "$R/$RD_LABEL" 2>/dev/null | grep -v "\.rd-binary\.txt$")
  if [ -n "$OLDF" ]; then
    OLDD=$R/rd-old/$RD_LABEL-$(date +%Y%m%d-%H%M%S); mkdir -p "$OLDD" || refuse "cannot make $OLDD"
    for f in $OLDF; do mv "$f" "$OLDD/" || refuse "cannot move $f"; done
    echo "rd_run: results of an earlier run with label $RD_LABEL moved to $OLDD (nothing deleted)"
  fi
fi
# ---- 2. the override variables of the old packages
export CL_EXE=$EXE TL_EXE=$EXE TRN_EXE=$EXE Q36KV_EXE=$EXE GDN_EXE=$EXE MP_EXE=$EXE KN_EXE=$EXE B4_EXE=$EXE
export CL_ENVFILE=$ENVF TL_ENVFILE=$ENVF TRN_ENVFILE=$ENVF KN_ENVFILE=$ENVF GDN_ENVFILE=$ENVF MP_ENVFILE=$ENVF B4_ENVFILE=$ENVF
export TL_TREE=$D/${BASE}wt TRN_TREE=$D/${BASE}wt KN_TREE=$D/${BASE}wt
[ -z "$INKX" ] || export INK_BIN=$INKX
# ---- 4. run + sampler
MARK=$NR/$STAGE.rd-start; : > "$MARK"
PROCS=$NR/$STAGE.rd-procs; : > "$PROCS.raw"
SAMP=""
if [ "${RD_NOPROC:-0}" != 1 ] && [ -d /proc/self ]; then
  ( while :; do for p in /proc/[0-9]*; do e=$(readlink "$p/exe" 2>/dev/null); case "$e" in "$D"/build-*|"$D"/bin/*) echo "${e% (deleted)}" >> "$PROCS.raw";; esac; done; sleep 10; done ) &
  SAMP=$!
fi
sh -c "$PCMD"; rc=$?
[ -z "$SAMP" ] || { kill "$SAMP" 2>/dev/null; wait "$SAMP" 2>/dev/null; }
sort -u "$PROCS.raw" > "$PROCS" 2>/dev/null
# originals: hash after
for od in $ORIGS; do find "$od" -type f 2>/dev/null; done | sort | xargs -r sha256sum > "$NR/$STAGE.rd-orig.after" 2>/dev/null
if cmp -s "$NR/$STAGE.rd-orig.before" "$NR/$STAGE.rd-orig.after"; then ORIGST="originals unchanged ($(wc -l < "$NR/$STAGE.rd-orig.after" | tr -d ' ') files, sha256 before = after)"; else ORIGST="ORIGINALS CHANGED DURING THE RUN (a stage wrote into an original dir: read $NR/$STAGE.rd-orig.before / .after)"; fi
# ---- 5. proof
EXP="--expect $EXE"; [ -z "$INKX" ] || EXP="$EXP --expect $INKX"
"$PY" -I "$N/rd_proof.py" --results "$R" --since "$MARK" $EXP --procs "$PROCS" --build-root "$D" --out "$NR/$STAGE.rd-proof.txt"; prc=$?
{ echo "run_rc=$rc"; echo "$ORIGST"; tail -1 "$NR/$STAGE.rd-proof.txt"; } >> "$NR/$STAGE.rd-header.txt"
[ -z "${RD_LABEL:-}" ] || cp "$NR/$STAGE.rd-header.txt" "$R/$RD_LABEL.rd-binary.txt"
echo "$ORIGST"
PV=$(tail -1 "$NR/$STAGE.rd-proof.txt" | awk '{print $2}')
echo "RD_DONE stage=$STAGE target=$TAG rc=$rc proof=$PV"
[ $prc -eq 7 ] && [ $rc -eq 0 ] && rc=7
exit $rc
