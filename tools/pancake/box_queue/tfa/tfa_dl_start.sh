#!/bin/sh
# tfa_dl_start.sh KEY... : DETACHED download queue (stage tfa-dl-start): starts one background shell (setsid nohup) that runs tfa_dl.sh for every KEY in order, then returns AT ONCE.
# The waiter's stage ends (rc 0) while the downloads go on; the stage tfa-dl-wait later waits for the markers.  Recommended window: GPU-idle / correctness stages (inkbuildall2, inkparityall2).
# Never overlap with a timing stage, with q20park2 / inkunpark (HDD copy jobs) or with an HDD-resident test.  NOT RUN.
. "${TFA_COMMON:-$(dirname "$0")/tfa_common.sh}"
ST=tfa-dl-start
[ $# -ge 1 ] || fail $ST 2 "no keys"
PID=$S/dlq.pid
if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then say "$ST: a download queue is already running (pid $(cat "$PID"))"; echo "$ST DONE rc=0"; exit 0; fi
for k in "$@"; do case "$k" in q36q6|q36q8|ornq4|ornq6) ;; *) fail $ST 2 "bad key $k";; esac; done
need_free $ST "$HDD" 60
command -v setsid >/dev/null 2>&1 || fail $ST 2 "setsid not found"
[ -f "$S/dlq.finished" ] && mv "$S/dlq.finished" "$S/dlq.finished.old-$(date +%H%M%S)"
echo "$*" > "$S/dlq.keys"
# AUDIT3: the inner shell writes ITS OWN pid ($$) to dlq.pid: `$!` is the pid of `setsid`, which forks (and exits) when it is a process-group leader, so $! could name a dead process
# and make this stage fail although the queue runs.  The inner sh stays the group leader of its own session (setsid), curl/sha256sum are its children.
rm -f "$PID"
setsid nohup sh -c 'echo $$ > "$5"; for k in $(cat "$1"); do sh "$2/tfa_dl.sh" "$k" >> "$3/tfa-dl-$k.log" 2>&1; done; echo finished > "$4"' sh "$S/dlq.keys" "$T" "$R" "$S/dlq.finished" "$PID" > "$R/tfa-dlq.log" 2>&1 < /dev/null &
w=0; while [ ! -s "$PID" ] && [ $w -lt 10 ]; do sleep 1; w=$((w + 1)); done
[ -s "$PID" ] || fail $ST 2 "the background queue wrote no pid in 10 s: read results/tfa-dlq.log"
sleep "${TFA_START_CHECK_S:-2}"
kill -0 "$(cat "$PID")" 2>/dev/null || [ -f "$S/dlq.finished" ] || fail $ST 2 "the background queue died at once: read results/tfa-dlq.log"
say "$ST: queue pid $(cat "$PID") keys: $*"
echo 0 > "$R/$ST.rc"; echo "$ST DONE rc=0"; exit 0
