#!/bin/sh
# dm_run.sh WHAT - the work of the dual-mode stages dmmix, dmscreen, dmdraft, dmqg, dmtg.  NOT RUN (PC session 2026-12-03).  Gate words live only in this file, never in a stage line.
#   dmmix    spec 1400 (mixed trace, replay plan dualwc): policy vs fixed exact / fixed ECAP
#   dmscreen spec 1401 (abtest screen: count cap vs rank tail vs both vs policy)
#   dmdraft  spec 1403 (replay plan dualwc: the drafter selector against the fixed drafters; built to be killed fast)
#   dmqg     token-forcing gate (quality_gate.py) on spec 1402 WITHOUT the policy arm (the token-forcing harness drives the engine directly: it cannot see a per-request key)
#   dmtg     task gate (task_gate.py, bench/tasks/default.json, 18 tasks x 5 reps) on spec 1402 incl. the policy arm: tool-call tasks must equal ref
# Every stage runs from $D/dmwt (the dm-policy tree made by stage dmmake): the SERVER of every arm is terminal/serve/server.py of the tree the harness runs in, and the request policy lives there.
# Guards: results/dmmake.rc must be 0, build-dm/strata must exist, free disk >= 25 GiB.  Results: $D/results/<stage>.* ; per-arm engine logs: $D/results/dm-logs/ (abtest-path stages and gates; the REPLAY stages write <out>/<arm>-r1.engine.log and .server.out instead: replay_turns overrides the config's log).
# Void-run checks the summary prints: per arm the count of `per-request ecap=0` (fast), `per-request ecap=-1` (exact) and `STRATA_REQUEST_ECAP=1` startup lines in the engine log.
D=/home/dan/clone-of-d/pancake-box/leads-test
W=$1
case "$W" in dmmix|dmscreen|dmdraft|dmqg|dmtg) ;; *) echo "usage: dm_run.sh dmmix|dmscreen|dmdraft|dmqg|dmtg"; exit 2;; esac
. $D/env-p24.sh || exit 1
R=$D/results; mkdir -p "$R/dm-logs" "$R/dm-gates"
refuse() { echo "REFUSED $W: $1" > "$R/$W.stdout"; echo 2 > "$R/$W.rc"; cat "$R/$W.stdout"; exit 2; }
[ -f "$R/dmmake.rc" ] && grep -qx 0 "$R/dmmake.rc" || refuse "results/dmmake.rc is not 0 (stage dmmake failed or did not run)"
[ -x "$D/build-dm/strata" ] || refuse "no $D/build-dm/strata"
[ -d "$D/dmwt/terminal/serve" ] || refuse "no worktree $D/dmwt"
FREE=$(df -BG "$D" | tail -1 | awk '{gsub("G","",$4); print $4}')
[ "${FREE:-0}" -ge 25 ] || refuse "free disk ${FREE} GB < 25 GB floor"
# the gate data files live on the positives line (p24wt), not on dev: read them from there by absolute path
SETV2=$D/p24wt/bench/quality/set-v2.json; TASKS=$D/p24wt/bench/tasks/default.json
[ -f "$SETV2" ] && [ -f "$TASKS" ] || refuse "missing $SETV2 or $TASKS"
cd "$D/dmwt" || exit 1
for s in 1400-dm-mixed-replay 1401-dm-cap-policies 1402-dm-gate 1403-dm-drafter; do cp "$D/dm/$s.json" bench/specs/ || refuse "missing $D/dm/$s.json"; done
. $D/mrgwt/bench/results/2026-12-02-arch/screenp.sh     # defines screenp (the abtest screen with the cold-64K floor given)
clear_logs() { for f in "$R"/dm-logs/$1-*.log; do [ -f "$f" ] && : > "$f"; done; }
case "$W" in
  dmmix)    clear_logs 1400; replay dmmix 1400-dm-mixed-replay --arms warmup,fix-exact,fix-ecap,pol-default,pol-nockpt,fix-exact-late; rc=$? ;;
  dmdraft)  clear_logs 1403; replay dmdraft 1403-dm-drafter --arms warmup,fix-df2,fix-dual-route,sel-tps,sel-tps-len,fix-df2-late; rc=$? ;;
  dmscreen) clear_logs 1401; screenp dmscreen 1401-dm-cap-policies 1000; rc=$? ;;
  dmqg)
    SPEC=$D/dm/1402-dm-gate-qg.json
    $ABTEST_PYTHON - bench/specs/1402-dm-gate.json "$SPEC" <<'PYEOF' || refuse "cannot write the token-forcing spec"
import json, sys
d = json.load(open(sys.argv[1])); d["arms"].pop("policy", None)
d["note"] = "token-forcing copy of spec 1402 without the policy arm (the harness has no request key)"
json.dump(d, open(sys.argv[2], "w"), indent=1)
PYEOF
    O=$R/dmqg; mkdir -p "$O"; for a in ref ecap tail7 tail4 policy; do : > "$R/dm-gates/engine-$a.log"; done
    $ABTEST_PYTHON tools/pancake/quality_gate.py "$SPEC" --out "$O" --set "$SETV2" --dry-run > "$R/dmqg.dry.txt" 2>&1 || { echo 2 > "$R/dmqg.rc"; cat "$R/dmqg.dry.txt"; exit 2; }
    timeout -k 100 9000 $ABTEST_PYTHON tools/pancake/quality_gate.py "$SPEC" --out "$O" --set "$SETV2" --near-tie > "$R/dmqg.stdout" 2>&1; rc=$?
    for a in ecap tail7 tail4; do [ -f "$O/$a.verdict.txt" ] && cp "$O/$a.verdict.txt" "$R/dmqg-$a.verdict.txt" && { echo "== $a"; head -12 "$O/$a.verdict.txt"; } >> "$R/dmqg.stdout"; done ;;
  dmtg)
    SPEC=$D/dm/1402-dm-gate.json; O=$R/dmtg; for a in ref ecap tail7 tail4 policy; do : > "$R/dm-gates/engine-$a.log"; done
    $ABTEST_PYTHON tools/pancake/task_gate.py "$SPEC" --tasks "$TASKS" --reps ${TG_REPS:-5} --no-base-repeat --dry-run > "$R/dmtg.dry.txt" 2>&1 || { echo 2 > "$R/dmtg.rc"; cat "$R/dmtg.dry.txt"; exit 2; }
    timeout -k 100 12000 $ABTEST_PYTHON tools/pancake/task_gate.py "$SPEC" --out "$O" --tasks "$TASKS" --reps ${TG_REPS:-5} --no-base-repeat > "$R/dmtg.stdout" 2>&1; rc=$?
    [ -f "$O/REPORT.txt" ] && cp "$O/REPORT.txt" "$R/dmtg-report.txt" ;;
esac
echo ${rc:-1} > "$R/$W.rc"
# summary: how many requests each arm's engine took as fast / exact (the void-run check of the policy arms) and the startup lines
{
  echo "== per-arm engine-log counts ($W)"
  for f in "$R"/dm-logs/*.log "$R"/dm-gates/engine-*.log "$R/$W"/*.engine.log; do
    [ -s "$f" ] || continue
    fa=$(grep -a -c "strata serve: per-request ecap=0 " "$f"); ex=$(grep -a -c "strata serve: per-request ecap=-1 " "$f"); st=$(grep -a -c "STRATA_REQUEST_ECAP=1 (LOSSY" "$f")
    echo "$(basename "$f"): fast=$fa exact=$ex startup_line=$st"
  done
  # the server side: the class the policy chose per request (replay writes <out>/<arm>-r1.server.out, which carries the server's stdout)
  for f in "$R/$W"/*.server.out; do
    [ -s "$f" ] || continue
    echo "$(basename "$f"): $(grep -a -o 'policy: class=[a-z]* regime=[a-z-]*' "$f" | sort | uniq -c | tr '
' ';')"
  done
} >> "$R/$W.stdout" 2>&1
echo "DM_DONE $W rc=${rc:-1}" >> "$R/$W.stdout"
exit ${rc:-1}
