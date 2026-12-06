import os,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
shutil.copy(D+'/flagsin/1162-pos-iq3s-async-confirm.json',D+'/flagsin/1162.copy')
line=('iq3async2|1|. '+D+'/env-p24.sh && cp '+D+'/flagsin/1162-pos-iq3s-async-confirm.json '+D+'/p24wt/bench/specs/ && export CAP=58G && . '+D+'/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp iq3async2 1162-pos-iq3s-async-confirm 1000')
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('iq3async2|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    if l.startswith('inkbuild|'): out.append(line)
    out.append(l)
open(D+'/stages.txt.bak-async','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print([l.split('|')[0] for l in out if l.strip() and not l.startswith('#')][-16:])
