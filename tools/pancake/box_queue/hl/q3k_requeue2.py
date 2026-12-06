import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-q3k3')
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
assert 'q3kret2' not in names and 'tfa-q36kv' in names
j = names.index('tfa-q36kv')
src = {l.split('|')[0]: l for l in L}
ret = 'q3kret2|5|sh ' + D + '/q20/q20ret.sh'
cen = 'q3kcensus3|5|Q3C_BUILD=q3k sh ' + D + '/q3kcensus/q3kcensus.sh'
park = src['q3kpark'].replace('q3kpark|', 'q3kpark2|', 1)
L[j + 1:j + 1] = [ret, cen, park]
open(p + '.tmp', 'w').write('\n'.join(L))
os.replace(p + '.tmp', p)
print('ok')
