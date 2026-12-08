import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
L=[l for l in open(D+'/iq3tin/d24ctl_stage_lines.txt').read().split('\n') if l and not l.startswith('#')]
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('d24ctl-make|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('iq3t24|'): out+=L
open(D+'/stages.txt.bak-ctl','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('a1111'); print(act[i:i+8])
