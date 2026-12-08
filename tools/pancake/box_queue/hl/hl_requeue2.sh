#!/bin/sh
# re-queues the hipBLASLt group 3 as *2 stages (names with suffix 2) after hlreg, before inkbuild; uses the fixed bundle/scripts
D=/home/dan/clone-of-d/pancake-box/leads-test
git -C $D/wt bundle verify $D/hipb-all.bundle 2>&1 | tail -1
git -C $D/wt bundle list-heads $D/hipb-all.bundle 2>&1 | head -2
for f in hlallmake.sh hl_health.sh hl_nk_tune.sh; do sh -n $D/hl/$f || echo BAD $f; done
grep -q '^hlallmake2|' $D/stages.txt && { echo already; exit 0; }
cp $D/stages.txt $D/stages.txt.bak-requeue2
python3 - <<'PY'
import os,re
D='/home/dan/clone-of-d/pancake-box/leads-test'
g3=[l for l in open(D+'/hl/hl_stage_lines_g3.txt').read().split('\n') if l.strip() and not l.startswith('#')]
want=['hlallmake','hlhealth','hlnk-tune','hlnk-run','hltune-a','hltune-b']
new=[]
for n in want:
    l=[x for x in g3 if x.split('|')[0]==n][0].replace('$D',D)
    p=l.split('|',2); new.append(p[0]+'2|'+p[1]+'|'+p[2])
src=open(D+'/stages.txt').read().split('\n'); out=[]; done=False
for l in src:
    if l.startswith('inkbuild|') and not done: out+=new; done=True
    out.append(l)
if not done: raise SystemExit('anchor inkbuild missing')
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('queued',[l.split('|')[0] for l in new])
PY
grep -n -E '^(hlreg|hlallmake2|hlhealth2|hlnk-tune2|hlnk-run2|hltune-a2|hltune-b2|inkbuild)\|' $D/stages.txt | cut -c1-24
