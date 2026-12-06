#!/bin/sh
# ft_stack.sh iq3gen | stackgen STACK | profile STACK      stages nbft-iq3gen, nbft-stackgen-STACK, nbft-profile-STACK     PC-written 2026-12-05, NOT RUN.  NO GPU, no engine: reads the ft-*.sum.json of the screens and writes files.
#   iq3gen      : IQ2_XS winners (verdict PROMOTE, exact members; lossy ones only with FT_LOSSY=1) -> results/ft-spec/ft-iq3-w.json for stage nbft-iq3-w;  nothing to re-screen -> results/ft-iq3gen.none (rc 0: the later stage skips)
#   stackgen S  : the winners of one stack merged into ONE spec (stack-all + leave-one-out arms = the interaction check) -> results/ft-spec/ft-stack-S.json for stage nbft-stack-S;  < 2 winners -> results/ft-stackgen-S.none (rc 0)
#   profile S   : the owner's profile of the box from the winners (and the stack-S verdict when results/ft-stack-S.sum.json exists) -> results/ft-profile-S.{env,json,md}.  Never edits a preset or a repo file.
# The stage rc is ALWAYS 0 when the script ran (a missing winner is an information file, never a failed stage that would stop the waiter's queue).
set -u
FT_D=${FT_D:-/home/dan/clone-of-d/pancake-box/leads-test}
D=$FT_D; R=${FT_R:-$D/results}; NR=$R/nb; FT=${FT_HOME:-$D/ft}; PY=${FT_PY:-python3}; SPECDIR=${FT_SPECDIR:-$R/ft-spec}
CMD=${1:-}; ST=${2:-}
STAGE=nbft-$CMD${ST:+-$ST}; mkdir -p "$R" "$NR" "$SPECDIR"
say() { echo "$(date '+%F %T') $*" | tee -a "$NR/$STAGE.log"; }
finish() { echo "$1" > "$R/$STAGE.rc"; say "${STAGE}_DONE rc=$1"; exit "$1"; }
EXE=${FT_EXE:-$D/build-dev27-102/strata}; LOSSY=""; [ "${FT_LOSSY:-0}" = 1 ] && LOSSY="--include-lossy"
case "$CMD" in
  iq3gen)
    rm -f "$R/ft-iq3gen.none"
    "$PY" "$FT/ft_stack.py" iq3gen --sums "$R" $LOSSY --exe "$EXE" --out "$SPECDIR" --log-dir "$R/ft-logs" >> "$NR/$STAGE.log" 2>&1; rc=$?
    [ $rc = 0 ] || { [ $rc = 3 ] && { : > "$R/ft-iq3gen.none"; say "no winners: nothing to re-screen on IQ3_S (marker ft-iq3gen.none)"; finish 0; }; say "ERROR ft_stack.py rc=$rc"; finish 0; }
    say "IQ3_S winner spec written: $SPECDIR/ft-iq3-w.json"; finish 0;;
  stackgen)
    case "$ST" in iq2xs|iq3s|q36q4|q36orn) ;; *) echo "usage: ft_stack.sh stackgen iq2xs|iq3s|q36q4|q36orn"; exit 2;; esac
    rm -f "$R/ft-stackgen-$ST.none"
    "$PY" "$FT/ft_stack.py" stackgen --stack "$ST" --sums "$R" $LOSSY --exe "$EXE" --out "$SPECDIR" --log-dir "$R/ft-logs" >> "$NR/$STAGE.log" 2>&1; rc=$?
    [ $rc = 0 ] || { [ $rc = 3 ] && { : > "$R/ft-stackgen-$ST.none"; say "fewer than 2 winners for $ST: no stack stage (marker ft-stackgen-$ST.none)"; finish 0; }; say "ERROR ft_stack.py rc=$rc (a CONFLICT line names the two arms: the owner decides)"; finish 0; }
    say "stack spec written: $SPECDIR/ft-stack-$ST.json"; finish 0;;
  profile)
    case "$ST" in iq2xs|iq3s|q36q4|q36orn) ;; *) echo "usage: ft_stack.sh profile iq2xs|iq3s|q36q4|q36orn"; exit 2;; esac
    SS=""; [ -f "$R/ft-stack-$ST.sum.json" ] && SS="--stack-sum $R/ft-stack-$ST.sum.json"
    "$PY" "$FT/ft_stack.py" profile --stack "$ST" --sums "$R" $LOSSY --out "$R" $SS >> "$NR/$STAGE.log" 2>&1 || say "ERROR ft_stack.py profile failed"
    say "profile: $R/ft-profile-$ST.env"; finish 0;;
  *) echo "usage: ft_stack.sh iq3gen | stackgen STACK | profile STACK"; exit 2;;
esac
