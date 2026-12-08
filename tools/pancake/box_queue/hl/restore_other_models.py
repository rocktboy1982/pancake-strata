import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-restore')
held = {}
for l in open(D + '/stages.held.txt').read().split('\n'):
    if l and not l.startswith('#'):
        held[l.split('|')[0]] = l
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
for n in ('kvw-c-q6', 'kvw-c-orn', 'tl-iq3-tgh'):
    assert n in held and n not in names, n
while L and L[-1] == '':
    L.pop()
j = names.index('tl-iq2-tgh')
L.insert(j + 1, held['tl-iq3-tgh'])
L += [held['kvw-c-q6'], held['kvw-c-orn']]
open(p + '.tmp', 'w').write('\n'.join(L) + '\n'); os.replace(p + '.tmp', p)
print('restored tl-iq3-tgh (after tl-iq2-tgh), kvw-c-q6, kvw-c-orn (end)')
