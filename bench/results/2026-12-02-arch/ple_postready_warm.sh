#!/bin/sh
# ple_postready_warm.sh OUTFILE PLE_GGUF [PORT] [MARK] - a POST-READY warm of the PLE table for the replay arm 'ple-mmap-postready' (spec 1090, stage pleram).
# Why: the replay harness (tools/pancake/replay_turns.py -> abtest.start_server) has NO hook that runs a command after the server is ready, and
# STRATA_PLE_WARM=1 runs at PLE open BEFORE the expert arena fill, which then evicts the table (T-1755).  This watcher runs beside the replay and, only
# for the arm that asks for it, reads the PLE gguf into the page cache AFTER the server answers, so the table is warm at the first request (--ple-io mmap reads it through the page cache).
# How it finds the arm: every 2 s it looks up the pid listening on PORT (default 8080, the replay's default; `ss -ltnp`, own processes), reads that process's
# --config path from /proc/PID/cmdline and warms only if that config file contains "MARK": "1" (default MARK = PLE_POSTREADY_WARM, an env key of the arm that
# nothing else reads; the harness writes the arm's env into that config).  Each listener pid is handled once (so a new server of the next arm is seen again).
# What it does when it matches: waits until GET /v1/models answers 200 (curl, 2 s timeout), then `dd if=PLE of=/dev/null bs=8M` under nice 19 / ionice idle
# (class 3 where ionice exists), into the page cache, one pass.  WARM_GIB (env, default 0 = the whole file) caps the read (dd count).
# Log: OUTFILE (timestamps: seen, ready, warm start, warm end with seconds).  Pids: OUTFILE.pid = this watcher, OUTFILE.warm.pid = the running dd.
# Stop (no pkill, only the own pid files):  kill $(cat OUTFILE.pid)  - the trap also ends a running dd.  Exits by itself after 6 hours.
# Read-only on the model: it never writes the gguf.  Run it in the background around the replay, like iostat_during.sh:
#   (sh ple_postready_warm.sh $D/results/pleram-warm.txt $PLE 8080 &) ; sleep 2 ; replay ... ; kill $(cat $D/results/pleram-warm.txt.pid) 2>/dev/null ; true
OUT=${1:?usage: ple_postready_warm.sh OUTFILE PLE_GGUF [PORT] [MARK]}
PLE=${2:?usage: ple_postready_warm.sh OUTFILE PLE_GGUF [PORT] [MARK]}
PORT=${3:-8080}
MARK=${4:-PLE_POSTREADY_WARM}
mkdir -p "$(dirname "$OUT")"
echo $$ > "$OUT.pid"
echo "# started $(date -Is) port $PORT mark $MARK file $PLE" > "$OUT"
[ -r "$PLE" ] || { echo "ERROR: cannot read $PLE" >> "$OUT"; exit 0; }
trap 'if [ -f "$OUT.warm.pid" ]; then kill "$(cat "$OUT.warm.pid")" 2>/dev/null; fi; exit 0' TERM INT
say() { echo "$(date -Is) $*" >> "$OUT"; }
listener() { ss -ltnp "sport = :$PORT" 2>/dev/null | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' | head -1; }
LAST=""
END=$(( $(date +%s) + 21600 ))
while [ "$(date +%s)" -lt "$END" ]; do
  P=$(listener)
  if [ -n "$P" ] && [ "$P" != "$LAST" ]; then
    LAST=$P
    CFG=$(tr '\0' '\n' < /proc/$P/cmdline 2>/dev/null | sed -n '/^--config$/{n;p;}' | head -1)
    if [ -n "$CFG" ] && grep -q "\"$MARK\": *\"1\"" "$CFG" 2>/dev/null; then
      say "seen listener pid $P config $CFG: this arm asks for the post-ready warm"
      until [ "$(curl -s -o /dev/null -m 2 -w '%{http_code}' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)" = "200" ]; do
        kill -0 "$P" 2>/dev/null || break
        sleep 1
      done
      if kill -0 "$P" 2>/dev/null; then
        say "server answers: warm start"
        T0=$(date +%s)
        CNT=""
        [ "${WARM_GIB:-0}" -gt 0 ] 2>/dev/null && CNT="count=$(( ${WARM_GIB} * 128 ))"
        if command -v ionice >/dev/null 2>&1; then
          nice -n 19 ionice -c3 dd if="$PLE" of=/dev/null bs=8M $CNT status=none &
        else
          nice -n 19 dd if="$PLE" of=/dev/null bs=8M $CNT status=none &
        fi
        echo $! > "$OUT.warm.pid"
        wait $!
        say "warm end after $(( $(date +%s) - T0 )) s"
        rm -f "$OUT.warm.pid"
      else
        say "listener $P gone before it answered: no warm"
      fi
    else
      say "seen listener pid $P config ${CFG:-?}: no mark, no warm"
    fi
  fi
  sleep 2
done
