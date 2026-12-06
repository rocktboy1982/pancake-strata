import os,subprocess
D='/home/dan/clone-of-d/pancake-box/leads-test'
print([l[:120] for l in subprocess.run(['ps','-eo','etime,args'],capture_output=True,text=True).stdout.splitlines() if 'mrg102' in l and 'ps -eo' not in l])
print(sorted(os.listdir(D+'/state'),key=lambda n:os.path.getmtime(D+'/state/'+n))[-3:])
src=open(D+'/stages.txt').read().split('\n'); out=[]; n=0
for l in src:
    if l.startswith('m102make|') and 'ALLOW_HEAD_DIFF' not in l:
        l=l.replace('sh '+D+'/mrgwt/bench/results/2026-12-02-arch/mrg102_make.sh','ALLOW_HEAD_DIFF=1 sh '+D+'/mrgwt/bench/results/2026-12-02-arch/mrg102_make.sh'); n+=1
        if n==0 or 'ALLOW_HEAD_DIFF' not in l: print('NOT PATCHED:',l[:300])
    out.append(l)
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('patched',n)
print([l[:260] for l in out if l.startswith('m102make|')])
