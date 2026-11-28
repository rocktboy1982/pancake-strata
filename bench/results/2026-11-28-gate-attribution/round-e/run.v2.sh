#!/bin/bash
# v2: pause file honoured at arm boundaries; first finishes the check of an arm whose scorer outlived v1
D=/home/dan/auto-runs/gate-attrib-2026-11-27
G=/home/dan/auto-runs/benchsweep/final-gate2
H=/home/dan/clone-of-d/pancake-box/benchsweep/harness
cd $H
busy() { pgrep -f "[s]trata --serve|[p]arity|[f]orce_check|[q]uality_gate|ctest|[c]lang\+\+" >/dev/null; }
wait_free() {
  waited=0
  while true; do
    if [ -e $D/PAUSE ]; then echo "$(date +%T) PAUSED ($1)" >> $D/log.txt; sleep 60; continue; fi
    busy || break
    echo "$(date +%T) busy, waiting ($1)" >> $D/log.txt; sleep 300; waited=$((waited+300))
    [ $waited -ge 10800 ] && { echo "GAVE UP waiting $1" >> $D/log.txt; exit 3; }
  done
}
docheck() {
  A=$1
  python3 tools/force_check.py check --stock $G/plain-upstream-a.tsv $G/plain-upstream-b.tsv --cand $D/$A.tsv --json $D/$A.verdict.json > $D/$A.verdict.txt 2>&1
  echo "$(date +%T) DONE $A $(python3 -c "import json;d=json.load(open(\"$D/$A.verdict.json\"));print(d[\"diff_pts\"],d[\"diff_ci90_pts\"],d[\"events_cand\"],d[\"verdict\"])")" >> $D/log.txt
}
for A in "$@"; do
  if [ "${A:0:1}" = "+" ]; then   # +ARM: only the check of an arm scored by v1
    A=${A:1}
    while pgrep -f "[f]orce_check.py score $D/$A.json" >/dev/null; do sleep 20; done
    [ -f $D/$A.verdict.json ] || docheck $A
    continue
  fi
  wait_free $A
  [ $(df --output=avail -BG / | tail -1 | tr -dc 0-9) -lt 2 ] && { echo "disk low" >> $D/log.txt; exit 4; }
  echo "$(date +%T) START $A" >> $D/log.txt
  nice -n 5 ionice -c3 tools/pancake/capped.sh python3 tools/force_check.py score $D/$A.json bench/quality/set-v2.json $D/$A.tsv > $D/$A.stdout 2>&1
  rc=$?
  echo "$(date +%T) score rc=$rc $A" >> $D/log.txt
  [ $rc -ne 0 ] && { echo "FAILED $A" >> $D/log.txt; exit 5; }
  docheck $A
done
echo ALLDONE >> $D/log.txt
