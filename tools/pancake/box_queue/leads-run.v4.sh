#!/bin/sh
# leads-run.v4.sh - PATCHED COPY of leads-run.v3.sh (PC session 2026-12-05, owner order: FASTER WAITER). v3 is NOT edited. Install = waiter_swap_v4.sh (at a stage boundary).
# What changed against v3 (everything else, incl. every log line format read by hl/timeloss.py, is the same):
#   1. QUIET_S default 5 (v3: 15), POLL_S default 2 (v3: 5). The stage-field multipliers keep their meaning and scale with the base:
#        field 0 -> 0 s, 1 -> QUIET_S (5), 2..9 -> 2 x QUIET_S (10), 10 or more (idle-only stages) -> QUIET_IDLE_S = 4 x QUIET_S (20; v3: 60 = 4 x 15), or an explicit 'Ns'.
#      Env overrides: QUIET_S, POLL_S, QUIET_IDLE_S (set 60 to keep the v3 idle-only wait).  Quiet is now measured on the clock (date +%s), not by counting polls.
#   2. The gate wait comes FIRST, then stages.txt is READ AGAIN and the marker re-checked right before START: an edited line is the line that runs (v3 ran the line it had picked
#      BEFORE the wait). If the stage list changed so that another stage is first, the new one is gated instead ('stage list changed' line).
#   3. busy() is orphan-safe.  Match = pgrep -f PAT (PAT byte-identical to v3 unless LEADS_PAT is set, test use only).  A match is
#        mine    : its ppid chain reaches this waiter (as v3)                                  -> never busy
#        ours    : not in the chain, but cwd / exe / cmdline / environ is under $R (the box test dir) -> an orphan of our own harness (e.g. after a regime-pause restart)
#        young   : not mine, not ours, older than ORPHAN_AGE_S (20) is false
#        foreign : not mine, not ours, older than ORPHAN_AGE_S seconds
#      WHILE A STAGE RUNS only a FOREIGN match makes the box busy (the stage is killed, v3 behaviour, but no longer for its own orphans).
#      BEFORE A STAGE STARTS (gate) every non-mine match is busy (ours and young too: an engine of the previous stage that is still shutting down owns the GPU), as in v3.
#   4. every INTERRUPT writes the match list (pid, ppid, etime, class, why, cmdline 200 chars; START/END/FAIL/INTERRUPT words defanged) as '  match ...' lines, so the cause shows next time.
#   5. After TERM the stage group gets up to 20 s to exit (polled each second) instead of an unconditional 20 s sleep; the end of a stage is noticed within 1 s (v3: up to POLL_S);
#   6. FIX: v3 stops a stage with 'kill -TERM -- -PID', which dash (the box /bin/sh) rejects ('Illegal number: -', MEASURED with hl/killprobe.sh): in v3 the INTERRUPT / CANCEL group kill signalled nothing. v4 uses 'kill -s TERM -- -PID' (works under dash, checked).
#      a zombie child counts as ended; the gate honours LEADS_PAUSE also for field 0, and a stage that was killed by INTERRUPT is retried only after a quiet gap even when its field is 0; ALL_STAGES_DONE looks for a new stage every 2 s (log line every 120 s as before).
# Unchanged: LEADS_PAUSE (running stage killed, retried when the file is gone), LEADS_CANCEL (children killed, script exits), RUN-BEGIN / START / END / FAIL / 'interrupted, will retry' / hb lines.
#   pause : touch $R/LEADS_PAUSE      cancel: touch $R/LEADS_CANCEL
# Stages are read from stages.txt (one line: name|quiet_min|command), finished ones are marked in state/NAME.done or NAME.failed.
# It only ever signals its own children. Never edits the checkout of the port session or its builds.
R=${LEADS_R:-/home/dan/clone-of-d/pancake-box/leads-test}
QUIET_S=${QUIET_S:-5}; POLL_S=${POLL_S:-2}
QUIET_IDLE_S=${QUIET_IDLE_S:-$((QUIET_S*4))}
ORPHAN_AGE_S=${ORPHAN_AGE_S:-20}
S=$R/state; LOG=$R/run.log; STG=$R/stages.txt
mkdir -p "$S" "$R/tmp" "$R/out"
export TMPDIR=$R/tmp PYTHONDONTWRITEBYTECODE=1
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
now() { date +%s; }
PAT=${LEADS_PAT:-"[s]trata --serve|[s]trata-|[f]orce_check|[q]uality_gate|[a]btest|[b]ench-|[c]test|[r]eplay_turns|[t]ask_gate|[c]make --build|[n]inja|[c]lang\+\+|[c]c1plus|[s]erve/server.py|[n]ight_queue|[r]un-queue-us|[w]in-chain|[v]alu_rate|[w]mma_rate|[r]etained_replay|[r]ocprofv3|[h]ipflags-build|[k]res-t9|[c]hain[0-9a-zA-Z]*\.sh|[a]fter-gate|[s]moke\.py|[w]ait_free|[g]ate-attrib|[g]o-when-free|[b]uild\.sh|[e]xl3_kld_check|[e]xl3-run"}
P_PPID=""; P_ET=0; P_CMD=""; P_WHY=""; P_CLASS=""; BUSY=0; BLOCKERS=""
PICK=""; PNM=""; PQ=""; PCMD=""; RETRY=""
is_mine() { ip=$1; [ -d "/proc/$ip" ] || return 0; while [ -n "$ip" ] && [ "$ip" -gt 1 ] 2>/dev/null; do [ "$ip" = "$$" ] && return 0; [ -d "/proc/$ip" ] || return 0; ip=$(ps -o ppid= -p "$ip" 2>/dev/null | tr -d " "); [ -n "$ip" ] || return 0; done; return 1; }
under_r() { # echo why when the process belongs to our box test dir ($R), else nothing
  up=$1
  c=$(readlink "/proc/$up/cwd" 2>/dev/null); case "$c" in "$R"|"$R"/*) echo "cwd=$c"; return;; esac
  e=$(readlink "/proc/$up/exe" 2>/dev/null); case "$e" in "$R"/*) echo "exe=$e"; return;; esac
  full=$(tr '\0' ' ' < "/proc/$up/cmdline" 2>/dev/null); case "$full" in *"$R/"*) echo "cmdline"; return;; esac
  if tr '\0' '\n' < "/proc/$up/environ" 2>/dev/null | grep -qF -- "$R/"; then echo "environ"; return; fi
}
pinfo() { # classify one pid -> P_CLASS (mine|ours|young|foreign|gone) P_WHY P_PPID P_ET P_CMD
  fp=$1
  P_CLASS=gone; P_WHY=""; P_PPID=""; P_ET=0; P_CMD=""
  [ -d "/proc/$fp" ] || return 0
  P_PPID=$(ps -o ppid= -p "$fp" 2>/dev/null | tr -d " ")
  P_ET=$(ps -o etimes= -p "$fp" 2>/dev/null | tr -d " "); [ -n "$P_ET" ] || P_ET=0
  P_CMD=$(tr '\0' ' ' < "/proc/$fp/cmdline" 2>/dev/null | cut -c1-200 | sed 's/START/STAR_T/g;s/END/EN_D/g;s/FAIL/FAI_L/g;s/INTERRUPT/INTERRUP_T/g')
  if is_mine "$fp"; then P_CLASS=mine; P_WHY="ppid-chain"; return 0; fi
  P_WHY=$(under_r "$fp")
  if [ -n "$P_WHY" ]; then P_CLASS=ours; return 0; fi
  if [ "$P_ET" -ge "$ORPHAN_AGE_S" ] 2>/dev/null; then P_CLASS=foreign; P_WHY="outside-R older-than-${ORPHAN_AGE_S}s"
  else P_CLASS=young; P_WHY="outside-R younger-than-${ORPHAN_AGE_S}s"; fi
  return 0
}
scan() { # scan gate|run : sets BUSY (0/1) and BLOCKERS ("pid:class ..."). gate: every non-mine match blocks; run: only foreign blocks.
  BUSY=0; BLOCKERS=""
  for sp in $(pgrep -f "$PAT" 2>/dev/null); do
    is_mine "$sp" && continue
    pinfo "$sp"
    [ "$P_CLASS" = gone ] && continue
    case "$1" in
      gate) BUSY=1; BLOCKERS="$BLOCKERS $sp:$P_CLASS";;
      *) if [ "$P_CLASS" = foreign ]; then BUSY=1; BLOCKERS="$BLOCKERS $sp:$P_CLASS"; fi;;
    esac
  done
}
log_matches() { # the full pgrep match list into run.log (all classes), one line each
  mn=0
  for mp in $(pgrep -f "$PAT" 2>/dev/null); do
    pinfo "$mp"; [ "$P_CLASS" = gone ] && continue
    mn=$((mn+1)); log "  match pid=$mp ppid=$P_PPID etime=${P_ET}s class=$P_CLASS why=$P_WHY cmd=$P_CMD"
  done
  [ $mn -eq 0 ] && log "  match (none any more)"
  return 0
}
cancelled() { [ -e "$R/LEADS_CANCEL" ]; }
paused() { [ -e "$R/LEADS_PAUSE" ]; }
alive() { kill -0 "$1" 2>/dev/null || return 1; st=$(ps -o stat= -p "$1" 2>/dev/null | tr -d " "); case "$st" in ''|Z*) return 1;; esac; return 0; }
qsecs() { # stage field -> seconds of quiet needed
  case ${1:-} in
    *s) echo ${1%s};;
    0|'') echo 0;;
    1) echo $QUIET_S;;
    [2-9]) echo $((QUIET_S*2));;
    *) echo $QUIET_IDLE_S;;
  esac
}
gate() { # block until quiet for $1 (stage field) and not paused; polls every POLL_S seconds
  need=$(qsecs "${1:-1}"); qs=0; n=0
  while :; do
    cancelled && { log "CANCELLED"; exit 0; }
    t=$(now); BUSY=0; BLOCKERS=""
    if paused; then qs=0; [ $((n % 30)) -eq 0 ] && log "hb PAUSED"
    elif [ "$need" -eq 0 ]; then return 0
    else
      scan gate
      if [ "$BUSY" -eq 1 ]; then qs=0; elif [ "$qs" -eq 0 ]; then qs=$t; fi
    fi
    q=0; [ "$qs" -ne 0 ] && q=$((t-qs))
    [ "$qs" -ne 0 ] && [ "$q" -ge "$need" ] && return 0
    n=$((n+1))
    [ $((n % 30)) -eq 0 ] && log "hb waiting load=$(cut -d' ' -f1-3 /proc/loadavg) quiet=${q}s/${need}s busy=$BUSY blockers=${BLOCKERS:-none}"
    sleep $POLL_S
  done
}
stopgroup() { # TERM the stage group, up to 20 s to exit, then KILL
  g=$1
  kill -s TERM -- "-$g" 2>/dev/null
  k=0; while [ $k -lt 20 ] && alive "$g"; do sleep 1; k=$((k+1)); done
  kill -s KILL -- "-$g" 2>/dev/null
}
supervise() { # kill the child group when paused / a FOREIGN process becomes busy; return 99 to retry
  setsid "$@" &
  pid=$!
  i=0
  while alive "$pid"; do
    sleep 1
    i=$((i+1))
    if cancelled; then stopgroup "$pid"; wait "$pid" 2>/dev/null; log "CANCELLED"; exit 0; fi
    [ $((i % POLL_S)) -eq 0 ] || continue
    pz=0; paused && pz=1
    scan run; bz=$BUSY
    if [ "$pz" -eq 1 ] || [ "$bz" -eq 1 ]; then
      log "INTERRUPT (pause=$pz busy=$bz): killing stage"
      log "  blockers=${BLOCKERS:-none} (orphan-safe busy: only a foreign match older than ${ORPHAN_AGE_S}s outside $R counts)"
      log_matches
      stopgroup "$pid"; wait "$pid" 2>/dev/null; return 99
    fi
  done
  wait "$pid"; return $?
}
pick() { # read stages.txt NOW: first line without a .done / .failed marker -> PICK PNM PQ PCMD (empty when none)
  PICK=""; PNM=""; PQ=""; PCMD=""
  while IFS='|' read -r a b c; do
    case "$a" in ''|'#'*) continue;; esac
    [ -e "$S/$a.done" ] && continue
    [ -e "$S/$a.failed" ] && continue
    PICK="$a|$b|$c"; PNM=$a; PQ=$b; PCMD=$c; break
  done < "$STG"
}
log "RUN-BEGIN pid $$ (waits for a quiet box, QUIET_S=$QUIET_S s, poll $POLL_S s; pause file LEADS_PAUSE, cancel file LEADS_CANCEL) waiter v4"
while :; do
  cancelled && { log "CANCELLED"; exit 0; }
  pick
  if [ -z "$PNM" ]; then
    log "ALL_STAGES_DONE (waiting for new stages)"
    w=0; while [ $w -lt 60 ]; do sleep 2; cancelled && { log "CANCELLED"; exit 0; }; pick; [ -n "$PNM" ] && break; w=$((w+1)); done
    continue
  fi
  first=$PICK; fnm=$PNM
  g=$PQ; if [ "$RETRY" = "$PNM" ]; then case "$g" in 0|'') g=1;; esac; fi   # a stage killed by INTERRUPT is retried only after a quiet gap (v3: field 0 retried at once and flapped)
  gate "$g"
  pick                                     # READ AGAIN after the wait: the line and the marker as they are NOW
  [ -z "$PNM" ] && continue
  if [ "$PNM" != "$fnm" ]; then log "stage list changed during the wait ($fnm -> $PNM): gating $PNM"; continue; fi
  [ "$PICK" != "$first" ] && log "line of $PNM changed during the wait: the new line runs"
  paused && continue
  nm=$PNM; cmd=$PCMD; RETRY=""
  log "START $nm"
  supervise nice -n 10 ionice -c2 -n7 sh -c "$cmd" >> "$R/out/$nm.log" 2>&1
  rc=$?
  if [ $rc -eq 99 ]; then log "$nm interrupted, will retry"; RETRY=$nm; continue; fi
  if [ $rc -eq 0 ]; then touch "$S/$nm.done"; log "END $nm rc=0"
  else touch "$S/$nm.failed"; log "FAIL $nm rc=$rc (see $R/out/$nm.log); next stages go on"; fi
done
