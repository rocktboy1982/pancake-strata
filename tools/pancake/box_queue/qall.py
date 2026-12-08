import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
e=". "+D+"/env-d24.sh && . "+D+"/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp "
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('d24all-make|') for l in src): print('already'); raise SystemExit
new=['d24all-make|1|sh '+D+'/d24all_make.sh',
     'iq3spare24|1|'+e+'iq3spare24 1134-v24-iq3s-spare 1000',
     'iq3fork24|1|'+e+'iq3fork24 1135-v24-iq3s-forkcpu 1000']
out=[]
for l in src:
    out.append(l)
    if l.startswith('iq3a24c|'): out+=new
open(D+'/stages.txt.bak-all','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('iq3place24'); print(act[i:i+8])
