#!/bin/sh
# READ-ONLY run of the preflight and the planner on the real box: reads files, starts nothing, writes nothing (no bytecode, no --json).
D=/home/dan/clone-of-d/pancake-box/leads-test
export PYTHONDONTWRITEBYTECODE=1
cd "$D/hl/tv2/dg" || exit 1
python3 --version
for c in ornith-pf-route q36-fa-stack iq2xs-tail4 canary-v1; do
  echo "=== $c"
  s=$(date +%s)
  python3 preflight_v2.py "cards/$c.json" --box "$D" -v | grep -v '^PASS'
  e=$(date +%s)
  echo "seconds: $((e - s))"
done
echo "=== PLAN"
python3 dg2.py plan cards/ornith-pf-route.json cards/q36-fa-stack.json cards/iq2xs-tail4.json cards/canary-v1.json --box "$D"
