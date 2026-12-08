#!/bin/sh
# nb102m/rd_run.sh = nb102x/rd_run.sh (= live nb102/rd_run.sh after the fail-fast install) COPY made by the box-queue agent 2026-12-06 for the MQ27 package: ONLY (1) the build-name whitelist is build-mq27w-102 | build-mq27-102,
#   (2) BASE=mq27 (the harness tree of both builds is $D/mq27wt), (3) results/nbmake-TAG.rc is written by mq_prep.sh after the successful build stage (mqmw / mqmk rc 0), (4) rd_patch_m.py instead of rd_patch_x.py.  Watchdog, proof, sampler: unchanged
#   (RD_WATCH_DRY is NOT set by the stage lines: the fail-fast watchdog is live).  Originals untouched.  Undo: rm -r $D/nb102m.
# rd_run_x.sh = nb102/rd_run.sh (live copy after the fail-fast install, 2026-12-06 01:1x) with ONLY the build-name whitelist extended by build-pf27-102 build-q4x-102 build-kn27-102 and rd_patch_x.py instead of rd_patch.py.
#   Made by the box-queue agent 2026-12-06 (new files; rd_run.sh / rd_patch.py are untouched).  Everything else is byte-identical to rd_run.sh.  Undo: delete rd_run_x.sh and rd_patch_x.py.
# nb102 VARIANT of nb/rd_run.sh (owner 2026-12-05 'remove ROCm 10.0 from the tests: run everything on ROCm 10.2'): ONLY the 10.2 builds are accepted (build-pos27-102 | build-dev27-102 | build-up27-102; the 10.0 names are REFUSED, rc 2),
#   the env of the target is env-TAG.sh (written by nbprep102: 10.2 libs + STRATA_ROCM_ROOT + INK_ROCM) and is gated; the 10.2 runtime is also EXPORTED here (PATH LD_LIBRARY_PATH ROCM_PATH STRATA_ROCM_ROOT INK_ROCM) for scripts that do not source it;
#   the Inkling binary is $D/bin/ink-TAG.bin (nbink-dev27 -> ink-dev27-102.bin); RUNTIME PROOF: besides the 'engine started' proof a /proc/PID/maps sampler (rtp_*) records every HIP / hipBLASLt / HSA library the engine mapped: any path outside
#   /opt/rocm/core-10.2/ = RT_PROOF BAD = VOID, rc 7 (and the engine logs' 'hipBLASLt tuning enabled (N rows, ARCH, version V)' lines must say version 100500); the header records the tuning folder (row counts, sha256).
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
# SHIM (failfast): shim102/sitecustomize.py via PYTHONPATH rewrites core-10.0 / a stale hipBLASLt table key in every subprocess of a python of the stage (RD102_SHIM=0 = off); rd_patch --out-env exports every X_ENVFILE.
# FAIL-FAST WATCHDOG (failfast 2026-12-05): the stage command runs in the background and nb102/rd_watch.py watches it every RD_WATCH_PERIOD s (default 20): the first BAD runtime verdict (engine log 'hipBLASLt tuning enabled ... version V' with V != 100500,
#   'hipBLASLt version mismatch', another build's 'engine started', a core-10.0 HIP/hipBLASLt library in /proc/PID/maps of a process of THIS stage) writes results/nb/STAGE.rd-watch.fired, TERMs the stage's process tree by exact pid (children first, orphans
#   found by the RD_WATCH_TOKEN env of the stage) and the stage ends rc 7 at once instead of after its whole run.  RD_WATCH=0 switches it off, RD_WATCH_DRY=1 = log + .would-fire marker only (kills nothing), RD_WATCH_TRAP=0 = no tree kill when rd_run itself
#   gets TERM/INT/HUP (default 1: a stopped stage no longer leaves orphan engines behind).  The end-of-stage proof below is unchanged and stays the safety net.
set -u
D=${RD_D:-/home/dan/clone-of-d/pancake-box/leads-test}
N=${RD_N:-$D/nb102}
PY=${RD_PY:-python3}
DRY=0; [ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
[ $# -ge 2 ] || { echo "usage: rd_run.sh [--dry-run] build-pos27-102|build-dev27-102|build-up27-102 ORIGINAL-COMMAND..."; exit 2; }
BN=$1; shift
CMD="$*"
STAGE=${RD_STAGE:-adhoc-$$}
R=$D/results; NR=$R/nb; RDROOT=$D/rd/$STAGE
mkdir -p "$NR" 2>/dev/null
NB_D=$D; NB_N=$N; . "$N/nb_common.sh"      # rtp_start / rtp_stop / rtp_verdict (D R NR are the same values)
refuse() { echo "RD_REFUSED stage=$STAGE: $1"; echo "RD_DONE stage=$STAGE target=${TAG:-?} rc=2 proof=none"; exit 2; }
case "$BN" in
  build-mq27w-102|build-mq27-102) TAG=${BN#build-};;
  *) TAG=""; refuse "build dir name '$BN' is not one of build-mq27w-102 build-mq27-102 (ROCm 10.2 only: the 10.0 builds must not produce a result)";;
esac
BASE=mq27   # mq27 copy: both builds (own int8 WMMA route = mq27w, v0.2.15 MMQ oracle = mq27) are driven by the ONE patched harness tree $D/mq27wt
RCF=mqmk; [ "$TAG" = mq27w-102 ] && RCF=mqmw
EXE=$D/$BN/strata; ENVF=$D/env-$TAG.sh
[ -x "$EXE" ] || refuse "missing executable $EXE (stage nbmake-$TAG)"
[ -f "$ENVF" ] || refuse "missing env file $ENVF (written by nbmake-$TAG / nbprep102)"
grep -q "STRATA_ROCM_ROOT=/opt/rocm/core-10.2" "$ENVF" || refuse "$ENVF does not export STRATA_ROCM_ROOT=/opt/rocm/core-10.2 (stage nbprep102 regenerates it)"
if [ "${RD_NOGATE:-0}" != 1 ]; then grep -q "def rocm_root_for_config" "$D/${BASE}wt/tools/pancake/abtest.py" 2>/dev/null && grep -q "def neutralise_stale_table" "$D/${BASE}wt/tools/pancake/abtest.py" 2>/dev/null || refuse "the harness of $D/${BASE}wt lacks harn102 P1 (STRATA_ROCM_ROOT) or P2 (stale 100401 table env): stage nbprep102 / harn102.py first"; fi
# the 10.2 runtime for this shell and every child (the sourced env file does the same inside the stage scripts)
export PATH=/opt/rocm/core-10.2/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ROCM_PATH=/opt/rocm/core-10.2 HIP_VISIBLE_DEVICES=0 STRATA_ROCM_ROOT=/opt/rocm/core-10.2 INK_ROCM=/opt/rocm/core-10.2
if [ "${RD_NOGATE:-0}" != 1 ]; then [ "$(cat "$R/nbmake-$TAG.rc" 2>/dev/null)" = 0 ] || refuse "results/nbmake-$TAG.rc is not 0 (the build is not USABLE)"; fi
command -v "$PY" >/dev/null 2>&1 || refuse "no $PY"
SUBARGS=""
if [ -n "${RD_SUBST:-}" ]; then
  OLDIFS=$IFS; IFS=';'; for s in $RD_SUBST; do SUBARGS="$SUBARGS --subst $s"; done; IFS=$OLDIFS
fi
echo "rd_run: stage=$STAGE target=$BN exe=$EXE"
# ---- 1. patched copies (the originals are only read)
# shellcheck disable=SC2086
"$PY" -I "$D/nb102m/rd_patch_m.py" --d "$D" --tag "$TAG" --rd "$RDROOT" --cmd "$CMD" --out-cmd "$NR/$STAGE.rd-cmd.txt" --report "$NR/$STAGE.rd-report.txt" --out-env "$NR/$STAGE.rd-envvars.sh" $SUBARGS || refuse "rd_patch.py failed (see above)"
PCMD=$(cat "$NR/$STAGE.rd-cmd.txt")
echo "---- report head ($NR/$STAGE.rd-report.txt):"; sed -n '1,12p' "$NR/$STAGE.rd-report.txt" | cut -c1-300
echo "---- diff (first 120 lines; the whole diff is in the report):"; sed -n '/^diff (unified/,$p' "$NR/$STAGE.rd-report.txt" | sed -n '2,121p' | cut -c1-260
# sh -n on EVERY patched copy script (box-side audit)
BADSH=0
if [ -d "$RDROOT" ]; then
  for f in $(find "$RDROOT" -type f -name '*.sh' 2>/dev/null); do sh -n "$f" 2>"$NR/$STAGE.shn.err" || { echo "SH_N_FAIL $f: $(head -2 "$NR/$STAGE.shn.err")"; BADSH=1; }; done
fi
[ $BADSH = 0 ] || refuse "a patched script fails sh -n (nothing started)"
echo "$PCMD" | grep -q -E "core-10\.0" && echo "WARN: the patched command still names core-10.0: $(echo "$PCMD" | grep -o -E '[^ ]*core-10\.0[^ ]*' | sort -u | tr '
' ' ')"
grep -a "^RD_RESIDUE_10_0" "$NR/$STAGE.rd-report.txt" | sed 's/^/rd_run: /'
echo "$PCMD" | grep -q -E "build-(p24|d24|dm|q20|trn|q36pf|tp|kn|b4|q3k)([^A-Za-z0-9_-]|$)" && echo "WARN: the patched command still names an old build dir: $(echo "$PCMD" | grep -o -E 'build-(p24|d24|dm|q20|trn|q36pf|tp|kn|b4|q3k)[A-Za-z0-9-]*' | sort -u | tr '\n' ' ')"
# originals: hash before
ORIGS=$(grep '^  COPY ' "$NR/$STAGE.rd-report.txt" | awk '{print $2}')
for od in $ORIGS; do find "$od" -type f 2>/dev/null; done | sort | xargs -r sha256sum > "$NR/$STAGE.rd-orig.before" 2>/dev/null
INKX=""
case "$CMD $PCMD" in *inkling*|*ink_*|*ink-*|*s1_ink*) INKX=$D/bin/ink-$TAG.bin; [ -x "$INKX" ] || refuse "Inkling stage: $INKX missing (stage nbink-dev27 / nbposinkbin copy it from build-$TAG)";; esac
# ---- 3. header
sz=$(stat -c %s "$EXE" 2>/dev/null); mt=$(stat -c %y "$EXE" 2>/dev/null | cut -c1-19); sh256=$(sha256sum "$EXE" | cut -d' ' -f1)
{ echo "RD_HEADER stage=$STAGE target=$BN"
  echo "binary=$EXE"; echo "binary_sha256=$sh256"; echo "binary_size=$sz"; echo "binary_mtime=$mt"
  echo "worktree_head=$(head -1 "$R/$RCF-head.txt" 2>/dev/null)"
  echo "ink_bin=${INKX:-none}"
  echo "runtime=/opt/rocm/core-10.2  hipblaslt_lib=$(ls /opt/rocm/core-10.2/lib 2>/dev/null | grep -E '^libhipblaslt\.so\.[0-9.]+$' | head -1)  hipblaslt_key_expected=100500"
  for tf in "$D/build-$TAG"/tuning/gfx1100-hipblaslt-100500.txt; do [ -f "$tf" ] && echo "tuning_table=$tf rows=$(grep -v '^#' "$tf" | grep -vc TUNING_V) sha256=$(sha256sum "$tf" | cut -d' ' -f1)" || echo "tuning_table=none beside build-$TAG (no table: the engine falls back to hipBLASEx)"; done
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
[ ! -f "$NR/$STAGE.rd-envvars.sh" ] || . "$NR/$STAGE.rd-envvars.sh"      # failfast: every X_ENVFILE the copied scripts name (WBG_ENVFILE ...) = the target env unless the stage line set it
# ---- 4. run + sampler
MARK=$NR/$STAGE.rd-start; : > "$MARK"
PROCS=$NR/$STAGE.rd-procs; : > "$PROCS.raw"
SAMP=""
if [ "${RD_NOPROC:-0}" != 1 ] && [ -d /proc/self ]; then
  ( while :; do for p in /proc/[0-9]*; do e=$(readlink "$p/exe" 2>/dev/null); case "$e" in "$D"/build-*|"$D"/bin/*) echo "${e% (deleted)}" >> "$PROCS.raw";; esac; done; sleep 10; done ) &
  SAMP=$!
fi
rtp_start "$NR/$STAGE.rd-rtp"
# ---- 4b. the command runs in the background; rd_watch.py (fail-fast proof watchdog) watches it; stdin stays rd_run's own (fd 3 copy)
WATCHPY=$N/rd_watch.py; WMARK=$NR/$STAGE.rd-watch.fired; WPID=""; CPID=""
EXPW="--expect $EXE"; [ -z "$INKX" ] || EXPW="$EXPW --expect $INKX"
[ ! -f "$WMARK" ] || mv -f "$WMARK" "$WMARK.old-$(date +%H%M%S)"
[ ! -f "$WMARK.would-fire" ] || mv -f "$WMARK.would-fire" "$WMARK.would-fire.old-$(date +%H%M%S)"
RD_TOK=rdw-$STAGE-$$-$(date +%s)
if [ "${RD102_SHIM:-1}" = 1 ] && [ -f "$N/shim102/sitecustomize.py" ]; then : > "$NR/$STAGE.rd-shim.log"; export RD102_SHIM=1 RD102_SHIM_LOG="$NR/$STAGE.rd-shim.log" PYTHONPATH="$N/shim102${PYTHONPATH:+:$PYTHONPATH}"; else export RD102_SHIM=0; fi   # failfast: no child of a python of this stage starts on core-10.0 (see shim102/sitecustomize.py)
rd_abort() {   # TERM / INT / HUP to rd_run: end the watcher, kill the whole stage tree (incl. orphans), leave
  trap '' TERM INT HUP
  [ -z "$WPID" ] || kill "$WPID" 2>/dev/null
  if [ "${RD_WATCH_TRAP:-1}" = 1 ] && [ -n "$CPID" ] && [ -f "$WATCHPY" ]; then "$PY" -I "$WATCHPY" kill --root-pid "$CPID" --token "$RD_TOK" >> "$NR/$STAGE.rd-watch.log" 2>&1; fi
  [ -z "$SAMP" ] || kill "$SAMP" 2>/dev/null
  rtp_stop
  echo "RD_ABORTED stage=$STAGE (signal): stage tree killed by exact pids (RD_WATCH_TRAP=${RD_WATCH_TRAP:-1})"
  exit 143
}
trap rd_abort TERM INT HUP
exec 3<&0     # keep rd_run's stdin for the stage (dash gives a background command /dev/null before it applies an explicit <&0)
RD_WATCH_TOKEN=$RD_TOK sh -c "$PCMD" <&3 3<&- &
CPID=$!
exec 3<&-
if [ "${RD_WATCH:-1}" = 1 ] && [ "${RD_NOPROC:-0}" != 1 ] && [ -f "$WATCHPY" ] && [ -d /proc/self ]; then
  # shellcheck disable=SC2086
  "$PY" -I "$WATCHPY" watch --results "$R" --since "$MARK" --root-pid "$CPID" --token "$RD_TOK" --marker "$WMARK" --stage "$STAGE" $EXPW --build-root "$D" --runtime-version 100500 --lib-root /opt/rocm/core-10.2/ --period "${RD_WATCH_PERIOD:-20}" ${RD_WATCH_DRY:+--dry} >> "$NR/$STAGE.rd-watch.log" 2>&1 &
  WPID=$!
fi
wait "$CPID"; rc=$?
trap - TERM INT HUP
[ -z "$WPID" ] || { kill "$WPID" 2>/dev/null; wait "$WPID" 2>/dev/null; }
WFIRED=0; [ ! -f "$WMARK" ] || { WFIRED=1; echo "RD_WATCH_FIRED stage=$STAGE: the proof watchdog ended the stage early (marker $WMARK):"; sed -n '1,6p' "$WMARK" | cut -c1-300; }
[ ! -f "$WMARK.would-fire" ] || { echo "RD_WATCH_WOULD_FIRE (dry): $(sed -n '3p' "$WMARK.would-fire" | cut -c1-300)"; }
rtp_stop
[ -z "$SAMP" ] || { kill "$SAMP" 2>/dev/null; wait "$SAMP" 2>/dev/null; }
sort -u "$PROCS.raw" > "$PROCS" 2>/dev/null
# originals: hash after
for od in $ORIGS; do find "$od" -type f 2>/dev/null; done | sort | xargs -r sha256sum > "$NR/$STAGE.rd-orig.after" 2>/dev/null
if cmp -s "$NR/$STAGE.rd-orig.before" "$NR/$STAGE.rd-orig.after"; then ORIGST="originals unchanged ($(wc -l < "$NR/$STAGE.rd-orig.after" | tr -d ' ') files, sha256 before = after)"; else ORIGST="ORIGINALS CHANGED DURING THE RUN (a stage wrote into an original dir: read $NR/$STAGE.rd-orig.before / .after)"; fi
# ---- 5. proof
EXP="--expect $EXE"; [ -z "$INKX" ] || EXP="$EXP --expect $INKX"
"$PY" -I "$N/rd_proof.py" --results "$R" --since "$MARK" $EXP --procs "$PROCS" --build-root "$D" --runtime-version 100500 --out "$NR/$STAGE.rd-proof.txt"; prc=$?
rtp_verdict "$NR/$STAGE.rd-rtp" | tee -a "$NR/$STAGE.rd-proof.txt"; RTV=$(tail -1 "$NR/$STAGE.rd-proof.txt")
case "$RTV" in "RT_PROOF BAD"*) prc=7; echo "RD_RUNTIME_BAD stage=$STAGE: the engine mapped a ROCm library outside core-10.2: the result is VOID";; esac
cp "$NR/$STAGE.rd-rtp" "$NR/$STAGE.rd-rtp.keep" 2>/dev/null
{ echo "run_rc=$rc"; echo "$ORIGST"; echo "$RTV"; grep -a "hipBLASLt table lines\|version mismatch lines\|using hipBLASEx" "$NR/$STAGE.rd-proof.txt"; grep -a "^RD_PROOF" "$NR/$STAGE.rd-proof.txt" | tail -1; } >> "$NR/$STAGE.rd-header.txt"
[ -z "${RD_LABEL:-}" ] || cp "$NR/$STAGE.rd-header.txt" "$R/$RD_LABEL.rd-binary.txt"
echo "$ORIGST"
PV=$(grep -a "^RD_PROOF" "$NR/$STAGE.rd-proof.txt" | tail -1 | awk '{print $2}'); case "$RTV" in "RT_PROOF BAD"*) PV=BAD;; esac
[ "$WFIRED" = 0 ] || { PV=BAD; rc=7; }
echo "RD_DONE stage=$STAGE target=$TAG rc=$rc proof=$PV watch=$([ "$WFIRED" = 1 ] && echo fired || { [ -n "$WPID" ] && echo ok || echo off; })"
[ $prc -eq 7 ] && [ $rc -eq 0 ] && rc=7
exit $rc
