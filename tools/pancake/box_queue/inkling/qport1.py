import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
L=[l.replace('$D',D) for l in open(D+'/inkling/ink_port1_stage_lines.txt').read().split('\n') if l.strip() and not l.startswith('#')]
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('inkport1make|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('inkbasehttp|'): out+=L
open(D+'/stages.txt.bak-inkport1','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print([l.split('|')[0] for l in out if l.strip() and not l.startswith('#')][-12:])
