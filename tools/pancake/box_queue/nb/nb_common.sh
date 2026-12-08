# nb_common.sh - sourced by the stages nbmake-* nbtest nbtrio-* nbink-*.  POSIX sh, safe under `sh -u`.  PC-written 2026-12-05, NOT RUN on the box.
# Overrides (stub tests ONLY; the real stages never set them): NB_D (leads-test dir), NB_N (this dir), NB_FLOOR_GIB, NB_SKIP_LDD, NB_BUILD4, NB_P102.
D=${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}
N=${NB_N:-$D/nb}
R=${NB_R:-$D/results}
NR=$R/nb
mkdir -p "$R" "$NR" 2>/dev/null
FLOOR=${NB_FLOOR_GIB:-25}
say() { echo "$(date '+%F %T') $*" | tee -a "$NR/${STAGE:-nb}.log"; }
finish() { echo "$1" > "$R/${RCNAME:-${STAGE:-nb}}.rc"; say "${STAGE:-nb}_DONE rc=$1"; exit "$1"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
need_floor() { f=$(free_gib "$1"); [ "${f:-0}" -ge "$FLOOR" ] || { say "ERROR free space ${f:-?} GiB on $1 < floor $FLOOR GiB: refusing"; finish 3; }; }
busy() { pgrep -f "[a]btest.py|[s]erve/server.py|[q]uality_gate.py|[r]eplay_turns.py|[t]une_hipblaslt|[r]ocprof|[c]test" >/dev/null 2>&1; }
# the gate words of the waiter must not appear in a stage LINE (scripts may contain them)
