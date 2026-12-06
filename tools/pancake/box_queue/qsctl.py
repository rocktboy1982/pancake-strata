import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
line='p24sctl|1|sh '+D+'/p24s_ctl.sh > '+D+'/results/p24sctl.stdout 2>&1'
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('p24sctl|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    if l.startswith('diet1044|'): out.append(l); out.append(line); continue
    out.append(l)
open(D+'/stages.txt.bak-sctl','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
os.system("sed -i 's/\r$//' "+D+"/p24s_ctl.sh"); print('queued p24sctl right after diet1044')
