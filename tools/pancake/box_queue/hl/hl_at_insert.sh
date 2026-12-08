#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for f in hlatmake.sh hl_at_prep.sh; do sh -n $D/hl/$f || echo BAD $f; done
git -C $D/wt bundle verify $D/hipb-autotune.bundle 2>&1 | tail -1
grep -q '^hlatmake|' $D/stages.txt && { echo already; exit 0; }
cp $D/stages.txt $D/stages.txt.bak-hlat-ins
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
new=[l for l in open(D+'/hl/hl_at_stage_lines.txt').read().split('\n') if l.strip() and not l.startswith('#')]
src=open(D+'/stages.txt').read().split('\n'); out=[]; done=False
for l in src:
    out.append(l)
    if l.startswith('hltune-b2|') and not done: out+=new; done=True
if not done: raise SystemExit('anchor hltune-b2 missing')
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued',[l.split('|')[0] for l in new])
PY
grep -n -E '^(hltune-b2|hlatmake|hlauto|inkbuild)\|' $D/stages.txt | cut -c1-24
