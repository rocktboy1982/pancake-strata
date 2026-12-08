import os, shutil, time
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-trim')
drop = ['kvw-kl-q4', 'kvw-c-q4', 'tl-iq3-tg', 'tl-iq3-tgh',
        'kvw-g-q6', 'kvw-kl-q6', 'kvw-c-q6', 'kvw-c-orn', 'kvw-g-orn']
L = open(p).read().split('\n')
held, keep = [], []
for l in L:
    n = l.split('|')[0]
    if n in drop:
        st = [D + '/state/' + n + e for e in ('.done', '.failed')]
        assert not any(os.path.exists(s) for s in st), n
        held.append(l)
    else:
        keep.append(l)
open(p + '.tmp', 'w').write('\n'.join(keep)); os.replace(p + '.tmp', p)
open(D + '/stages.held.txt', 'a').write('# held ' + time.strftime('%F %T') + ' (owner: one follow-up test per feature after the screen)\n' + '\n'.join(held) + '\n')
print('held', len(held), 'stages')
