import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-addpwr')
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
assert 's1-pwr' not in names and 's1-mem' in names
while L and L[-1] == '':
    L.pop()
j = [l.split('|')[0] for l in L].index('s1-mem')
L.insert(j + 1, 's1-pwr|10|sh %s/s1/s1_pwr.sh' % D)
open(p + '.tmp', 'w').write('\n'.join(L) + '\n'); os.replace(p + '.tmp', p)
print('s1-pwr added after s1-mem')
