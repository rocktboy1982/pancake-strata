import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-rmq20g')
drop = {'q20gret', 'qgq20', 'tgq20', 'tgq20h', 'q20gpark'}
L = open(p).read().split('\n')
for n in drop:
    f = D + '/state/' + n + '.done'
    assert not os.path.exists(f), n
L2 = [l for l in L if l.split('|')[0] not in drop]
assert len(L) - len(L2) == 5, len(L) - len(L2)
open(p + '.tmp', 'w').write('\n'.join(L2)); os.replace(p + '.tmp', p)
print('removed 5 unrun stage lines (backup stages.txt.bak-rmq20g)')
