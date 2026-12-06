import os,time
D='/home/dan/clone-of-d/pancake-box/leads-test'
new=[l.rstrip('\n') for l in open(D+'/p24_stage_lines.txt') if l.strip()]
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('p24make|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('a1071|'): out+=new
open(D+'/stages.txt.bak-p24','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('queued',len(new))
