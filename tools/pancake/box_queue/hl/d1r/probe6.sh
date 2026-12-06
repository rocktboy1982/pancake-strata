#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 1
rm -rf /tmp/d1rchk; mkdir -p /tmp/d1rchk
ls results/nbft-q4-d1r.* results/ft-q4-d1r.* dev27wt/bench/specs/ft-q4-d1r.json 2>&1 | head -3
FT_SPECDIR=/tmp/d1rchk PREREAD=1 sh ft/ft_run_d1r.sh q4-d1r --check 2>&1 | cut -c1-420 | tail -12
echo "rc=$?"
python3 - <<'PYEOF'
import json, copy
s = json.load(open('/tmp/d1rchk/ft-q4-d1r.json')); print('arms (own base kept):', list(s['arms']), 'cases', s['cases'])
r = copy.deepcopy(s); del r['arms']['base']; r['proof'].pop('base', None); r['compare'] = []; r['predict'] = [p for p in r['predict'] if p['arm'] != 'base']
import os; os.makedirs('/tmp/d1rchk/red', exist_ok=True); json.dump(r, open('/tmp/d1rchk/red/ft-q4-d1r.json', 'w'), indent=1)
PYEOF
cd dev27wt && python3 tools/pancake/spec_lint.py --dir /tmp/d1rchk/red 2>&1 | tail -5; echo "lint rc=$?"
