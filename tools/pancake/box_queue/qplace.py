import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
e=". "+D+"/env-d24.sh && . "+D+"/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp "
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('iq3place24|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    if l.startswith('d24iq3-make|'): l='d24iq3-make|1|sh '+D+'/d24iq3p_make.sh'
    out.append(l)
    if l.startswith('iq3swap24|'): out.append('iq3place24|1|'+e+'iq3place24 1132-v24-iq3s-place 1000')
open(D+'/stages.txt.bak-place','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('iq3t24'); print(act[i:i+8])
