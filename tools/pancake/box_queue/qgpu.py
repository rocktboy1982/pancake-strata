import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
e=". "+D+"/env-d24.sh && . "+D+"/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp "
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('iq3gpu24|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('iq3q424|'): out.append('iq3gpu24|1|'+e+'iq3gpu24 1138-v24-iq3s-gpukern 1000')
open(D+'/stages.txt.bak-gpu','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('iq3a24c'); print(act[i:i+10])
