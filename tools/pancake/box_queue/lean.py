import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
park=['tune102','tune102-rep','a102','a1071','diet1044b','dualwc2','m974c']
src=open(D+'/stages.txt').read().split('\n'); out=[]; done=[]
for l in src:
    n=l.split('|')[0]
    if n in park and not l.startswith('#'):
        l='# PARKED 2026-12-02 (lean queue, owner: dont overdo the tests) '+l; done.append(n)
    out.append(l)
open(D+'/stages.txt.bak-lean','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('parked',done)
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('p24make')
print('next stages:',act[i-1:i+14])
