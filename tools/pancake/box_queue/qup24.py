import os,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
shutil.copy(D+'/up24in/1100-lean.json',D+'/specs-extra/1100-v24-upstream-flags-combo.json')
line='up24|1|. '+D+'/env-p24.sh && cp '+D+'/specs-extra/1100-v24-upstream-flags-combo.json '+D+'/p24wt/bench/specs/ && screen up24 1100-v24-upstream-flags-combo'
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('up24|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('p24sctl|'): out.append(line)
open(D+'/stages.txt.bak-up24','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued up24 after p24sctl')
