import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('par24|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    if l.startswith('iq3fork24|'): out.append('par24|1|sh '+D+'/par24.sh')
    out.append(l)
open(D+'/stages.txt.bak-par','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('d24all2-make'); print(act[i:i+10])
