#!/bin/sh
# removes the 4 stages that need the tuner binary (build failed) from stages.txt (backup), keeps them in hl/deferred-tuner-stages.txt, unpauses
D=/home/dan/clone-of-d/pancake-box/leads-test
cp $D/stages.txt $D/stages.txt.bak-defer-tuner
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
names=('hlnk-tune','hlnk-run','hltune-a','hltune-b')
src=open(D+'/stages.txt').read().split('\n')
keep=[l for l in src if l.split('|')[0] not in names]
gone=[l for l in src if l.split('|')[0] in names]
open(D+'/hl/deferred-tuner-stages.txt','w').write('\n'.join(gone)+'\n')
open(D+'/stages.txt.tmp','w').write('\n'.join(keep)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('deferred',[l.split('|')[0] for l in gone])
PY
rm -f $D/LEADS_PAUSE
grep -n -E '^(hlallmake|hlhealth|hlreg|inkbuild)\|' $D/stages.txt | cut -c1-30
