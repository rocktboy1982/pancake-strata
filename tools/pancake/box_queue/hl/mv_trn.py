import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-mvtrn')
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
mv = ['trnmake', 'trnscreen']
assert all(n in names for n in mv)
src = {l.split('|')[0]: l for l in L}
L2 = [l for l in L if l.split('|')[0] not in mv]
j = [l.split('|')[0] for l in L2].index('tpscreen')
L2[j:j] = [src[n] for n in mv]
open(p + '.tmp', 'w').write('\n'.join(L2)); os.replace(p + '.tmp', p)
print('trn screens placed before tpscreen')
