#!/bin/sh
# leads-run.v3.sh (v2 with the waits in seconds: QUIET_S / POLL_S) - PC session's lead test of port/v0223-leads on the box (owner order 2026-11-28). Staged and resumable.
# Waits until the box is quiet for QUIET_S seconds (default 15; stage field 0 -> 0 s, 1 -> QUIET_S, 5 -> 2 x QUIET_S, 10 or more (idle-only stages) -> 60 s, or an explicit Ns; same busy patterns as the EXL3 waiter, PAT byte-identical to v2), runs nice/ionice, stops for a PAUSE file.
#   pause : touch /home/dan/clone-of-d/pancake-box/leads-test/LEADS_PAUSE   (the running stage is killed, retried when the file is gone)
#   cancel: touch /home/dan/clone-of-d/pancake-box/leads-test/LEADS_CANCEL  (children killed, script exits)
# Stages are read from stages.txt (one line: name|quiet_min|command), finished ones are marked in state/NAME.done.
# It only ever signals its own children. Never edits the checkout of the port session or its builds.
R=/home/dan/clone-of-d/pancake-box/leads-test
QUIET_S=${QUIET_S:-15}; POLL_S=${POLL_S:-5}
S=$R/state; LOG=$R/run.log; STG=$R/stages.txt
mkdir -p "$S" "$R/tmp" "$R/out"
export TMPDIR=$R/tmp PYTHONDONTWRITEBYTECODE=1
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
PAT="[s]trata --serve|[s]trata-|[f]orce_check|[q]uality_gate|[a]btest|[b]ench-|[c]test|[r]eplay_turns|[t]ask_gate|[c]make --build|[n]inja|[c]lang\+\+|[c]c1plus|[s]erve/server.py|[n]ight_queue|[r]un-queue-us|[w]in-chain|[v]alu_rate|[w]mma_rate|[r]etained_replay|[r]ocprofv3|[h]ipflags-build|[k]res-t9|[c]hain[0-9a-zA-Z]*\.sh|[a]fter-gate|[s]moke\.py|[w]ait_free|[g]ate-attrib|[g]o-when-free|[b]uild\.sh|[e]xl3_kld_check|[e]xl3-run"
is_mine() { p=$1; [ -d "/proc/$p" ] || return 0; while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do [ "$p" = "$$" ] && return 0; [ -d "/proc/$p" ] || return 0; p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d " "); [ -n "$p" ] || return 0; done; return 1; }
busy() { for p in $(pgrep -f "$PAT" 2>/dev/null); do is_mine "$p" || return 0; done; return 1; }
cancelled() { [ -e "$R/LEADS_CANCEL" ]; }
paused() { [ -e "$R/LEADS_PAUSE" ]; }
qsecs() { # stage field -> seconds of quiet needed
  case $1 in
    *s) echo ${1%s};;
    0|'') echo 0;;
    1) echo $QUIET_S;;
    [2-9]) echo $((QUIET_S*2));;
    *) echo 60;;
  esac
}
gate() { # block until quiet for $1 (stage field) and not paused; polls every POLL_S seconds
  q=0; need=$(qsecs "${1:-1}"); n=0
  while :; do
    cancelled && { log "CANCELLED"; exit 0; }
    if paused; then q=0; [ $((n % 12)) -eq 0 ] && log "hb PAUSED"
    elif busy; then q=0
    else q=$((q+POLL_S)); fi
    [ $q -ge "$need" ] && return 0
    n=$((n+1))
    [ $((n % 12)) -eq 0 ] && log "hb waiting load=$(cut -d' ' -f1-3 /proc/loadavg) quiet=${q}s/${need}s busy=$(busy && echo 1 || echo 0)"
    sleep $POLL_S
  done
}
supervise() { # kill the child group when paused / others become busy; return 99 to retry
  setsid "$@" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep $POLL_S
    if cancelled; then kill -TERM -- "-$pid" 2>/dev/null; sleep 5; kill -KILL -- "-$pid" 2>/dev/null; log "CANCELLED"; exit 0; fi
    if paused || busy; then
      log "INTERRUPT (pause=$(paused && echo 1 || echo 0) busy=$(busy && echo 1 || echo 0)): killing stage"
      kill -TERM -- "-$pid" 2>/dev/null; sleep 20; kill -KILL -- "-$pid" 2>/dev/null; wait "$pid" 2>/dev/null; return 99
    fi
  done
  wait "$pid"; return $?
}
log "RUN-BEGIN pid $$ (waits for a quiet box, QUIET_S=$QUIET_S s, poll $POLL_S s; pause file LEADS_PAUSE, cancel file LEADS_CANCEL)"
while :; do
  cancelled && { log "CANCELLED"; exit 0; }
  next=""
  while IFS='|' read -r nm qm cmd; do
    case "$nm" in ''|'#'*) continue;; esac
    [ -e "$S/$nm.done" ] && continue
    [ -e "$S/$nm.failed" ] && continue
    next="$nm|$qm|$cmd"; break
  done < "$STG"
  [ -z "$next" ] && { log "ALL_STAGES_DONE (waiting for new stages)"; sleep 120; continue; }
  nm=${next%%|*}; rest=${next#*|}; qm=${rest%%|*}; cmd=${rest#*|}
  gate "$qm"
  log "START $nm"
  supervise nice -n 10 ionice -c2 -n7 sh -c "$cmd" >> "$R/out/$nm.log" 2>&1
  rc=$?
  if [ $rc -eq 99 ]; then log "$nm interrupted, will retry"; continue; fi
  if [ $rc -eq 0 ]; then touch "$S/$nm.done"; log "END $nm rc=0"
  else touch "$S/$nm.failed"; log "FAIL $nm rc=$rc (see $R/out/$nm.log); next stages go on"; fi
done
