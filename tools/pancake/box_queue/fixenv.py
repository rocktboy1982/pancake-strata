import os,shutil,subprocess,re
D='/home/dan/clone-of-d/pancake-box/leads-test'
src=open(D+'/env-mrg.sh').read()
new=src.replace('build-mrg','build-p24').replace('mrgwt','p24wt')
open(D+'/env-p24.sh.bak-light','w').write(open(D+'/env-p24.sh').read())
open(D+'/env-p24.sh','w').write(new)
os.system("sed -i 's/\r$//' "+D+"/env-p24.sh")
print('env-p24.sh now',len(new),'bytes; functions:',re.findall(r'^(\w+)\(\)',new,re.M)[:10])
print([l[:150] for l in new.split('\n') if 'screen' in l][:4])
# stages
shutil.copy(D+'/cmp24in/1081-v24-tune.json',D+'/specs-extra/1081-v24-tune.json')
tl='tune24|1|. '+D+'/env-p24.sh && cp '+D+'/specs-extra/1081-v24-tune.json '+D+'/specs-extra/1080-v24-stock-vs-port.json '+D+'/p24wt/bench/specs/ && screen tune24 1081-v24-tune'
src=open(D+'/stages.txt').read().split('\n'); out=[]
if not any(l.startswith('tune24|') for l in src):
    for l in src:
        if l.startswith('cmp24|'): out.append(tl)
        out.append(l)
    open(D+'/stages.txt.bak-tune24','w').write('\n'.join(src))
    open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('tune24 queued before cmp24')
p=D+'/state/cmp24.failed'
if os.path.exists(p): os.remove(p); print('cmp24.failed cleared')
