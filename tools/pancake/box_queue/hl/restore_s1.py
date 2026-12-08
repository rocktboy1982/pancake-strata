import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-restore-s1')
held = {}
for l in open(D + '/stages.held.txt').read().split('\n'):
    if l and not l.startswith('#'):
        held[l.split('|')[0]] = l
order = ['s1-mem','s1-r9','s1-r14','s1-recqsa','s1-record','s1-recscan','s1-reccopy','s1-swapclk','s1-combine','s1-ecapmr','s1-inkunpark','s1-ink','s1-inkpark']
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
for n in order:
    assert n in held and n not in names, n
while L and L[-1] == '':
    L.pop()
L += [held[n] for n in order]
open(p + '.tmp', 'w').write('\n'.join(L) + '\n'); os.replace(p + '.tmp', p)
print('restored', len(order), 'stages at the end')
