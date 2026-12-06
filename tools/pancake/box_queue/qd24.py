import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
new=[l.rstrip('\n') for l in open(D+'/d24_stage_lines.txt') if l.strip()]
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('d24make|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('diet1044|'): out+=new
open(D+'/stages.txt.bak-d24','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued',len(new),'after diet1044')
os.system("sed -i 's/\r$//' "+D+"/d24_make.sh "+D+"/d24_tests.sh "+D+"/env-d24.sh")
