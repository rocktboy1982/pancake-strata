#!/bin/sh
# v4_stubtest.sh WAITER_V4 [WAITER_V3] - STUB test of leads-run.v4.sh (run it with: sh -u v4_stubtest.sh ...). CPU only, no GPU, no real box dir touched:
# everything lives in /tmp/lrv4stub.PID (fake stage dir, fake stages.txt with echo/sleep stages, fake engine processes named 'fakeeng'); the waiter under test gets
# LEADS_R=<stub dir> and LEADS_PAT='[f]akeeng' so it can never see (or signal) a real box process, and the real waiter never sees the stub (no real busy word is used).
# Proves: (i) no kill on an orphan under R (cmdline under R, and environ-only), (ii) kill + match list on a real foreign match (and no kill while it is younger than 20 s),
# (iii) an edited stage line / inserted stage / new marker between pick and run is honoured, (iv) the gap per stage for quiet fields 1/5/10 (v4, and v3 as a baseline when given),
# (v) pause kills the running stage, cancel kills it and exits, (vi) a stage appended after ALL_STAGES_DONE starts within seconds.
set -u
W=${1:?waiter v4 path}; V3=${2:-}
T=/tmp/lrv4stub.$$
mkdir -p "$T/foreign"
PASS=0; FAILS=0
ok() { PASS=$((PASS+1)); echo "PASS: $*"; }
bad() { FAILS=$((FAILS+1)); echo "FAIL: $*"; }
WPIDS=""
mkeng() { printf '#!/bin/sh\nsleep "$1"\ndate +%%s%%N > "$2"\n' > "$1x" 2>/dev/null; }
newR() { # newR NAME -> sets R, prepares the fake dir
  R=$T/$1; rm -rf "$R"; mkdir -p "$R/state" "$R/eng" "$R/ts" "$R/out" "$R/tmp"
  printf '#!/bin/sh\nsleep "$1"\ndate +%%s%%N > "$2"\n' > "$R/eng/fakeeng"
  printf '#!/bin/sh\nsleep "$1"\ndate +%%s%%N > "$2"\n' > "$T/foreign/fakeeng"
  : > "$R/stages.txt"; : > "$R/run.log"
}
startw() { # startw WAITERFILE [nou] -> starts it in its own session (sh -u; v3 without), sets WP
  SHF=-u; [ "${2:-}" = nou ] && SHF=-e
  ( cd "$R" && LEADS_R="$R" LEADS_PAT='[f]akeeng' setsid sh $SHF "$1" > "$R/run.out" 2>&1 < /dev/null & )
  n=0; WP=""
  while [ $n -lt 20 ]; do
    WP=$(sed -n 's/.*RUN-BEGIN pid \([0-9]*\) .*/\1/p' "$R/run.log" | tail -n 1); [ -n "$WP" ] && break
    n=$((n+1)); sleep 0.5
  done
  WPIDS="$WPIDS $WP"
}
stopw() { touch "$R/LEADS_CANCEL"; n=0; while [ $n -lt 40 ] && kill -0 "$WP" 2>/dev/null; do sleep 0.5; n=$((n+1)); done; kill -9 "$WP" 2>/dev/null; true; }
waitgrep() { # waitgrep FILE REGEX SECS
  n=0; while [ $n -lt $3 ]; do grep -qE "$2" "$1" 2>/dev/null && return 0; n=$((n+1)); sleep 1; done; return 1
}
foreign() { # foreign SECS -> a fakeeng process OUTSIDE the stub dir, clean environment, cwd /tmp; sets FP
  env -i PATH="$PATH" sh -c "cd /tmp; setsid sh $T/foreign/fakeeng $1 $T/foreign/end.$$ > /dev/null 2>&1 < /dev/null & echo \$! > $T/foreign/pid"
  sleep 1; FP=$(pgrep -f "[s]h $T/foreign/fakeeng $1" | head -n 1)
}
ns() { cat "$1" 2>/dev/null | tr -d '\n'; }

# ---------------------------------------------------------------- (0) parse / PAT identity is checked on the PC; here: syntax under dash
sh -n "$W" && ok "sh -n $W" || bad "sh -n"

# ---------------------------------------------------------------- (iv) gaps per quiet field
gaptest() { # gaptest WAITERFILE LABEL [nou]
  newR "gap$2"
  for s in g0:0 g1:1 g5:5 g10:10 g1b:1; do nm=${s%%:*}; q=${s##*:}
    echo "$nm|$q|date +%s%N > $R/ts/b.$nm; sleep 1; date +%s%N > $R/ts/e.$nm" >> "$R/stages.txt"; done
  startw "$1" "${3:-}"
  waitgrep "$R/run.log" 'ALL_STAGES_DONE' 200 || bad "gap $2: stages did not finish"
  stopw
  prev=g0; out="gap $2 (seconds between the end of a stage and the start of the next):"
  for nm in g1 g5 g10 g1b; do
    g=$(awk -v b="$(ns $R/ts/b.$nm)" -v e="$(ns $R/ts/e.$prev)" 'BEGIN{printf "%.2f",(b-e)/1e9}')
    out="$out $nm=$g"; eval "GAP_$2_$nm=$g"; prev=$nm
  done
  echo "MEASURED $out"
}
gaptest "$W" v4
if [ -n "$V3" ]; then
  # v3 baseline: same file with R and PAT replaced (QUIET_S 15 / POLL_S 5 are v3's own defaults)
  sed "s#^R=.*#R=$T/gapv3#;s#^PAT=\".*\"#PAT=\"[f]akeeng\"#" "$V3" > "$T/v3copy.sh"
  gaptest "$T/v3copy.sh" v3 nou
fi
awk -v a="$GAP_v4_g1" 'BEGIN{exit !(a>=4 && a<=9)}' && ok "(iv) field 1 gap ${GAP_v4_g1} s in 4..9" || bad "(iv) field 1 gap ${GAP_v4_g1}"
awk -v a="$GAP_v4_g5" 'BEGIN{exit !(a>=9 && a<=14)}' && ok "(iv) field 5 gap ${GAP_v4_g5} s in 9..14" || bad "(iv) field 5 gap ${GAP_v4_g5}"
awk -v a="$GAP_v4_g10" 'BEGIN{exit !(a>=19 && a<=25)}' && ok "(iv) field 10 gap ${GAP_v4_g10} s in 19..25" || bad "(iv) field 10 gap ${GAP_v4_g10}"

# ---------------------------------------------------------------- (i) orphans of our own harness: no kill (the stage runs 30 s, the orphan lives 40 s: older than 20 s while the stage runs)
newR orph
echo "o1|0|(setsid sh $R/eng/fakeeng 40 $R/ts/orph1.end > /dev/null 2>&1 &) ; sleep 30; echo o1done" >> "$R/stages.txt"
echo "o2|1|date +%s%N > $R/ts/b.o2" >> "$R/stages.txt"
echo "o1e|0|(cd / && setsid sh $T/foreign/fakeeng 40 $R/ts/orph2.end > /dev/null 2>&1 &) ; sleep 30; echo o1edone" >> "$R/stages.txt"
echo "o3|1|date +%s%N > $R/ts/b.o3" >> "$R/stages.txt"
startw "$W"
waitgrep "$R/run.log" 'ALL_STAGES_DONE' 200 || bad "orphan test did not finish"
stopw
grep -q 'INTERRUPT' "$R/run.log" && { bad "(i) a stage was killed with an orphan of our own harness around"; grep -E 'INTERRUPT|match' "$R/run.log"; } || ok "(i) no INTERRUPT with orphans (cmdline under R / environ only) older than 20 s"
grep -q 'END o1 rc=0' "$R/run.log" && grep -q 'END o1e rc=0' "$R/run.log" && ok "(i) both orphan stages ended rc=0" || bad "(i) orphan stages did not end rc=0"
e1=$(ns "$R/ts/orph1.end"); b2=$(ns "$R/ts/b.o2"); e2=$(ns "$R/ts/orph2.end"); b3=$(ns "$R/ts/b.o3")
[ -n "$e1" ] && [ -n "$b2" ] && [ "$b2" -ge "$e1" ] && ok "(i) the gate waited for the orphan (next stage started after the orphan exited)" || bad "(i) gate did not wait for the orphan ($e1 vs $b2)"
[ -n "$e2" ] && [ -n "$b3" ] && [ "$b3" -ge "$e2" ] && ok "(i) same for the environ-only orphan" || bad "(i) environ-only orphan not waited for"

# ---------------------------------------------------------------- (ii) real foreign match: kill + match list; and a short-lived foreign one is not killed
newR forn
echo "y1|0|sleep 24.1; echo y1done" >> "$R/stages.txt"
startw "$W"
waitgrep "$R/run.log" 'START y1' 20 || bad "y1 did not start"
foreign 8
waitgrep "$R/run.log" 'END y1' 60 || bad "y1 did not end"
grep -q 'INTERRUPT' "$R/run.log" && bad "(ii) a foreign match younger than 20 s killed the stage" || ok "(ii) foreign match younger than 20 s: no kill"
echo "f1|0|sleep 59.7; echo f1done" >> "$R/stages.txt"
waitgrep "$R/run.log" 'START f1' 60 || bad "f1 did not start"
foreign 120; FPID=$FP
t0=$(date +%s)
waitgrep "$R/run.log" 'INTERRUPT' 60 && ok "(ii) INTERRUPT after $(( $(date +%s) - t0 )) s (expected ~20-24 s)" || bad "(ii) no INTERRUPT for a real foreign match"
sleep 2
grep -qE "INTERRUPT \(pause=0 busy=1\)" "$R/run.log" && ok "(ii) log says pause=0 busy=1" || bad "(ii) log line"
grep -E "  match pid=$FPID .*class=foreign" "$R/run.log" > /dev/null && ok "(ii) match list names pid $FPID class=foreign with etime and cmdline" || { bad "(ii) match list lacks the foreign pid"; cat "$R/run.log"; }
pgrep -f "[s]leep 59.7" > /dev/null && bad "(ii) the stage is still running after INTERRUPT" || ok "(ii) the stage group is gone after INTERRUPT"
grep -q 'f1 interrupted, will retry' "$R/run.log" && ok "(ii) 'interrupted, will retry' line" || bad "(ii) retry line"
# the retry must use the EDITED line (iii) and wait for the foreign process to leave (gate blocks while it lives)
sed 's#^f1|0|.*#f1|0|echo f1-retry-new-line > '"$R"'/ts/f1.out#' "$R/stages.txt" > "$R/stages.new" && mv "$R/stages.new" "$R/stages.txt"
kill "$FPID" 2>/dev/null; pkill -P "$FPID" 2>/dev/null
waitgrep "$R/run.log" 'END f1' 40 && ok "(iii) f1 retried and ended" || bad "(iii) f1 retry did not end"
[ "$(ns $R/ts/f1.out)" = "f1-retry-new-line" ] && ok "(iii) the retry ran the EDITED line" || bad "(iii) retry did not run the edited line"
stopw

# ---------------------------------------------------------------- (iii) edit between pick and run
newR edit
echo "e1|1|echo OLD > $R/ts/e1.out" >> "$R/stages.txt"
foreign 14
startw "$W"
sleep 3
sed 's#^e1|1|.*#e1|1|echo NEW > '"$R"'/ts/e1.out#' "$R/stages.txt" > "$R/stages.new" && mv "$R/stages.new" "$R/stages.txt"
waitgrep "$R/run.log" 'END e1' 60 || bad "e1 did not end"
[ "$(ns $R/ts/e1.out)" = "NEW" ] && ok "(iii) edited line (changed during the gate wait) is the one that ran" || bad "(iii) old line ran: $(ns $R/ts/e1.out)"
grep -q 'line of e1 changed during the wait' "$R/run.log" && ok "(iii) log notes the changed line" || bad "(iii) no 'line changed' log"
stopw
newR ins
echo "e1|1|echo e1 >> $R/ts/order.txt" >> "$R/stages.txt"
foreign 14
startw "$W"
sleep 3
{ echo "n1|1|echo n1 >> $R/ts/order.txt"; cat "$R/stages.txt"; } > "$R/stages.new" && mv "$R/stages.new" "$R/stages.txt"
waitgrep "$R/run.log" 'END e1' 80 || bad "e1 did not end (insert test)"
[ "$(tr '\n' ' ' < $R/ts/order.txt)" = "n1 e1 " ] && ok "(iii) stage inserted during the wait runs first, then e1" || bad "(iii) order: $(tr '\n' ' ' < $R/ts/order.txt)"
grep -q 'stage list changed during the wait (e1 -> n1)' "$R/run.log" && ok "(iii) log notes the changed stage list" || bad "(iii) no 'stage list changed' log"
stopw
newR mark
echo "m1|1|echo m1 >> $R/ts/order.txt" >> "$R/stages.txt"
echo "m2|1|echo m2 >> $R/ts/order.txt" >> "$R/stages.txt"
foreign 12
startw "$W"
sleep 3; touch "$R/state/m1.done"
waitgrep "$R/run.log" 'END m2' 80 || bad "m2 did not end"
[ "$(tr '\n' ' ' < $R/ts/order.txt)" = "m2 " ] && ok "(iii) a marker set during the wait is honoured (m1 never ran)" || bad "(iii) marker race: $(tr '\n' ' ' < $R/ts/order.txt)"
stopw

# ---------------------------------------------------------------- (v) pause / cancel / (vi) new stage after ALL_STAGES_DONE
newR pause
echo "p1|0|sleep 59.6; echo p1done" >> "$R/stages.txt"
startw "$W"
waitgrep "$R/run.log" 'START p1' 20 || bad "p1 did not start"
sleep 1; touch "$R/LEADS_PAUSE"; t0=$(date +%s)
waitgrep "$R/run.log" 'p1 interrupted, will retry' 45 && ok "(v) pause killed the running stage in $(( $(date +%s) - t0 )) s" || bad "(v) pause did not interrupt"
grep -qE "INTERRUPT \(pause=1 busy=0\)" "$R/run.log" && ok "(v) log says pause=1 busy=0" || bad "(v) pause log line"
pgrep -f "[s]leep 59.6" > /dev/null && bad "(v) stage process survived the pause" || ok "(v) stage process gone"
grep -q 'hb PAUSED' "$R/run.log" && ok "(v) PAUSED heartbeat" || bad "(v) no PAUSED heartbeat"
sed 's#^p1|0|.*#p1|0|echo p1ok > '"$R"'/ts/p1.out#' "$R/stages.txt" > "$R/stages.new" && mv "$R/stages.new" "$R/stages.txt"
rm -f "$R/LEADS_PAUSE"
waitgrep "$R/run.log" 'END p1' 20 && ok "(v) after the pause is removed the stage reruns with the current line" || bad "(v) no rerun after pause"
t0=$(date +%s)
echo "late|0|echo late > $R/ts/late.out" >> "$R/stages.txt"
waitgrep "$R/run.log" 'END late' 30 && ok "(vi) stage appended after ALL_STAGES_DONE ran after $(( $(date +%s) - t0 )) s" || bad "(vi) appended stage not picked up"
echo "c1|0|sleep 59.5; echo c1done" >> "$R/stages.txt"
waitgrep "$R/run.log" 'START c1' 20 || bad "c1 did not start"
sleep 1; touch "$R/LEADS_CANCEL"
waitgrep "$R/run.log" 'CANCELLED' 30 && ok "(v) cancel logged" || bad "(v) cancel not logged"
sleep 1
kill -0 "$WP" 2>/dev/null && bad "(v) waiter still alive after cancel" || ok "(v) waiter exited after cancel"
pgrep -f "[s]leep 59.5" > /dev/null && bad "(v) stage survived cancel" || ok "(v) stage killed by cancel"
stopw

# ---------------------------------------------------------------- cleanup
for p in $WPIDS; do kill -9 "$p" 2>/dev/null; done
for p in $(pgrep -f "[s]h $T/"); do pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done
echo "RESULT: $PASS passed, $FAILS failed (stub dir $T kept for inspection; remove with rm -rf)"
[ "$FAILS" -eq 0 ]
