#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
grep -q '^q20r2compat|' $D/stages.txt && { echo already; exit 0; }
python3 -c "import ast,sys; ast.parse(open('$D/q20r2/q20r2_compat.py').read())" && echo compat.py parses
cp $D/stages.txt $D/stages.txt.bak-q20r2compat
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
new=[l.replace('$D',D) for l in open(D+'/q20r2/stage_lines_q20r2.txt').read().split('\n') if l.startswith('q20r2compat|')]
src=open(D+'/stages.txt').read().split('\n'); out=[]; done=False
for l in src:
    out.append(l)
    if l.startswith('hlauto|') and not done: out+=new; done=True
if not done: raise SystemExit('anchor hlauto missing')
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued q20r2compat')
PY
grep -n -E '^(hlauto|q20r2compat|inkbuild)\|' $D/stages.txt | cut -c1-24
