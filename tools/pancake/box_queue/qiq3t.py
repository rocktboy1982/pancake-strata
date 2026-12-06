import os,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
shutil.copy(D+'/iq3tin/1120-v24-iq3s-tuning.json',D+'/specs-extra/1120-v24-iq3s-tuning.json')
line=('iq3t24|1|. '+D+'/env-p24.sh && [ -s /home/dan/clone-of-d/Strata-data/packs/iq3_s/native_experts.txt ] && cp '+D+'/specs-extra/1120-v24-iq3s-tuning.json '+D+'/p24wt/bench/specs/ && . '+D+'/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp iq3t24 1120-v24-iq3s-tuning 1000')
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('iq3t24|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('p102tests|') or (l.startswith('a1111|') and False): pass
    if l.startswith('a1111|'): out.append(line)
open(D+'/stages.txt.bak-iq3t','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('up24'); print('queue:',act[i:i+12])
