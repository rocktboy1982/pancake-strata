#!/bin/sh
# the Inkling make/bench chain cannot build on the box (p24wt CMakeLists registers ink_hip_port1_test twice; PC-line commits missing in wt): defer those stages, keep them in hl/deferred-ink-stages.txt, unpause
D=/home/dan/clone-of-d/pancake-box/leads-test
cp $D/stages.txt $D/stages.txt.bak-ink-defer
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
names=('inkfuseparity','inkfusebench','inkcapmake','inkcapbench','inkcaphttp','inkcapgate','inkr2make','inkr2parity','inkr2trace','inkr2mall','inkr2bench')
src=open(D+'/stages.txt').read().split('\n')
gone=[l for l in src if l.split('|')[0] in names]
keep=[l for l in src if l.split('|')[0] not in names]
open(D+'/hl/deferred-ink-stages.txt','w').write('\n'.join(gone)+'\n')
open(D+'/stages.txt.tmp','w').write('\n'.join(keep)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('deferred',[l.split('|')[0] for l in gone])
PY
rm -f $D/LEADS_PAUSE
grep -n -E '^(inkfusemake|inkvk|inkdlgguf|inkvkbench|inkpark|q20ret|q20base|q20flags)\|' $D/stages.txt | cut -c1-26
