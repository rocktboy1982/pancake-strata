import os, shutil, time
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-s1trim')
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
s1 = [n for n in names if n.startswith('s1-')]
keep_now = ['s1-q36fl', 's1-q36res']
assert all(n in names for n in keep_now), s1
src = {l.split('|')[0]: l for l in L}
held = [src[n] for n in s1 if n not in keep_now]
for n in s1:
    st = [D + '/state/' + n + e for e in ('.done', '.failed')]
    assert not any(os.path.exists(s) for s in st), n
L2 = [l for l in L if l.split('|')[0] not in s1]
j = [l.split('|')[0] for l in L2].index('q36pf-scr-qw')
L2[j + 1:j + 1] = [src[n] for n in keep_now]
open(p + '.tmp', 'w').write('\n'.join(L2)); os.replace(p + '.tmp', p)
open(D + '/stages.held.txt', 'a').write('# held ' + time.strftime('%F %T') + ' (stage-1 package: only q36fl + q36res queued now)\n' + '\n'.join(held) + '\n')
print('queued', keep_now, 'held', len(held))
