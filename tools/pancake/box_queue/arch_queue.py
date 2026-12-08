import os,time,sys
D='/home/dan/clone-of-d/pancake-box/leads-test'
new=[l.rstrip('\n') for l in open(D+'/arch_stage_lines.txt') if l.strip()]
names=[l.split('|')[0] for l in new]
src=open(D+'/stages.txt').read().split('\n')
have=[l.split('|')[0] for l in src]
if 'bwkit' in have: print('already queued'); sys.exit(0)
first=[l for l in new if l.split('|')[0] in ('bwkit','bwkit-an','gpuprof2')]
rest=[l for l in new if l not in first]
out=[]
for l in src:
    n=l.split('|')[0]
    if n=='mrgmake3': out+=first
    out.append(l)
    if n=='tune3': out+=rest
bak=D+'/stages.txt.bak-'+time.strftime('%H%M')
open(bak,'w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out))
os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('ok',len(out)-len(src),'added; backup',bak)
