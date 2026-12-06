import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-mvwbg')
L = open(p).read().split('\n')
mv = ['wbg-iq3-qg','wbg-iq3-tg','wbgret','wbg-q20-qg','wbg-q20-tg','wbg-q20-tgh','q3kcensus4','wbgpark']
names = [l.split('|')[0] for l in L]
assert all(n in names for n in mv)
src = {l.split('|')[0]: l for l in L}
L2 = [l for l in L if l.split('|')[0] not in mv]
j = [l.split('|')[0] for l in L2].index('tfa-h1')
L2[j+1:j+1] = [src[n] for n in mv]
open(p + '.tmp', 'w').write('\n'.join(L2)); os.replace(p + '.tmp', p)
print('moved', len(mv), 'stages after tfa-h1')
