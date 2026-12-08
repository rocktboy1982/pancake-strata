import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
L=[l for l in open(D+'/posin/posguard_stage_lines.txt').read().split('\n') if l and not l.startswith('#')]
L=[l.replace('$D',D) for l in L]
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('posguard-make|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('tuneiq3|'): out+=L
open(D+'/stages.txt.bak-pos','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('tuneiq3'); print(act[i:i+6]); print([l[:120] for l in L])
