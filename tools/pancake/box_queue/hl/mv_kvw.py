import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-mvkvw')
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
assert 'kvw-s1' in names and 'tpscreen' in names
src = [l for l in L if l.split('|')[0] == 'kvw-s1'][0]
L2 = [l for l in L if l.split('|')[0] != 'kvw-s1']
j = [l.split('|')[0] for l in L2].index('tpscreen')
L2.insert(j + 1, src)
open(p + '.tmp', 'w').write('\n'.join(L2)); os.replace(p + '.tmp', p)
print('kvw-s1 moved after tpscreen')
