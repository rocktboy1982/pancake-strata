import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
src=open(D+'/stages.txt').read().split('\n'); out=[]; n=0
for l in src:
    if l.startswith('mrgmake4|'):
        l='mrgmake4|5|sh '+D+'/mrg_make4.sh > '+D+'/results/mrgmake4.stdout 2>&1'; n+=1
    out.append(l)
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
os.system("sed -i 's/\r$//' "+D+"/mrg_make4.sh")
print('patched',n)
