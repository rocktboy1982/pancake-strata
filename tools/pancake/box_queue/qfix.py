import os,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('d24all2-make|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    if l.startswith('d24all2-make|'): continue
    out.append(l)
    if l.startswith('iq3a24c|'): out.append('d24all2-make|1|sh '+D+'/d24all_make.sh')
open(D+'/stages.txt.bak-fix','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('iq3a24c'); print(act[i:i+10])
# set aside state markers of the aborted stages so they run again
os.makedirs(D+'/state/aborted-0203',exist_ok=True)
for n in ('iq3spare24','d24all-make'):
    for ext in ('.done','.failed','.started','.running'):
        f=D+'/state/'+n+ext
        if os.path.exists(f): shutil.move(f,D+'/state/aborted-0203/'+n+ext); print('moved',n+ext)
