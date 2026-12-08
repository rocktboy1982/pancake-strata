#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for f in ink_cap_make.sh ink_cap_bench.sh ink_cap_http.sh ink_cap_gate.sh ink_cap_arms.sh; do sh -n $D/inkling/cap/$f || echo BAD $f; done
grep -q '^inkcapmake|' $D/stages.txt && { echo already; exit 0; }
cp $D/stages.txt $D/stages.txt.bak-inkcap-ins
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
new=[l.replace('$D',D) for l in open(D+'/inkling/cap/ink_cap_stage_lines.txt').read().split('\n') if l.strip() and not l.startswith('#')]
src=open(D+'/stages.txt').read().split('\n'); out=[]; done=False
for l in src:
    out.append(l)
    if l.startswith('inkfusebench|') and not done: out+=new; done=True
if not done: raise SystemExit('anchor inkfusebench missing')
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued',[l.split('|')[0] for l in new])
PY
grep -n -E '^(inkfusebench|inkcapmake|inkcapbench|inkcaphttp|inkcapgate|inkvk)\|' $D/stages.txt | cut -c1-28
