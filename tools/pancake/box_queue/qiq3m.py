import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
e=". "+D+"/env-d24.sh && . "+D+"/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp "
new=['d24iq3-make|1|sh '+D+'/d24iq3_make.sh',
     'iq3ctl|1|'+e+'iq3ctl 1130-v24-iq3s-ctl 1000',
     'iq3swap24|1|'+e+'iq3swap24 1131-v24-iq3s-swap 1000']
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('d24iq3-make|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    if l.startswith('d24ctl-make|') or l.startswith('iq3ctl|'):
        if l.startswith('d24ctl-make|'): out+=new
        continue
    out.append(l)
open(D+'/stages.txt.bak-iq3m','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('iq3a24'); print(act[i:i+8])
