import os, shutil, sys
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-priokvw')
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
kv = ['kvw-s1', 'kvw-g-q4', 'kvw-kl-q4', 'kvw-c-q4']
assert all(n in names for n in kv), [n for n in kv if n not in names]
src = {l.split('|')[0]: l for l in L}
L2 = [l for l in L if l.split('|')[0] not in kv]
# first marker-less stage position: right after the stages that already have a marker and the running one: put before tpscreen
j = [l.split('|')[0] for l in L2].index('tpscreen')
L2[j:j] = [src[n] for n in kv]
open(p + '.tmp', 'w').write('\n'.join(L2)); os.replace(p + '.tmp', p)
print('kv stages placed before tpscreen')
