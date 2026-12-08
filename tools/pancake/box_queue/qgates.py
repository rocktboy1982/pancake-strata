import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
L=[l.strip() for l in open(D+'/gates-iq3s/stage-lines-iq3s-gates.txt') if l.strip() and not l.startswith('#')]
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('qgiq3s|') for l in src): print('already'); raise SystemExit
os.makedirs(D+'/results',exist_ok=True)
out=[l for l in src if l!='']+L
open(D+'/stages.txt.bak-gates','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)+'\n'); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print([l.split('|')[0] for l in L])
