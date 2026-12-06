import os,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
shutil.copy(D+'/iq3tin/1122.json',D+'/specs-extra/1122-v24-iq3s-arena-confirm.json')
line=('iq3a24b|1|. '+D+'/env-p24.sh && [ -s /home/dan/clone-of-d/Strata-data/packs/iq3_s/native_experts.txt ] && cp '+D+'/specs-extra/1122-v24-iq3s-arena-confirm.json '+D+'/p24wt/bench/specs/ && export CAP=58G && . '+D+'/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp iq3a24b 1122-v24-iq3s-arena-confirm 1000')
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('iq3a24b|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('iq3t24|'): out.append(line)
open(D+'/stages.txt.bak-conf','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('iq3t24'); print(act[i:i+6])
