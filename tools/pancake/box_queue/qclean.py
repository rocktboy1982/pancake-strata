import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
e=". "+D+"/env-d24.sh && . "+D+"/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp "
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('iq3clean24|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('iq3fork24|'): out.append('iq3clean24|1|'+e+'iq3clean24 1136-v24-iq3s-clean 1000')
open(D+'/stages.txt.bak-clean','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('iq3place24'); print(act[i:i+9])
