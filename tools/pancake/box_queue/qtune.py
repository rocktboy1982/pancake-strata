import os,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
shutil.copy(D+'/iq3tin/1140.json',D+'/specs-extra/1140-v24-iq3s-tune.json')
line=('tuneiq3|1|. '+D+'/env-d24.sh && [ -s /home/dan/clone-of-d/Strata-data/packs/iq3_s/native_experts.txt ] && cp '+D+'/specs-extra/1140-v24-iq3s-tune.json '+D+'/d24wt/bench/specs/ && export CAP=58G && . '+D+'/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp tuneiq3 1140-v24-iq3s-tune 1000')
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('tuneiq3|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('iq3gpu24|'): out.append(line)
open(D+'/stages.txt.bak-tune','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('iq3clean24'); print(act[i:i+8])
