import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-q20gates')
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
assert 'q20gret' not in names and 'tfa-h1' in names
src = {l.split('|')[0]: l for l in L}
j = names.index('tfa-h1')
new = [
 'q20gret|5|sh ' + D + '/q20/q20ret.sh',
 'qgq20|1|sh ' + D + '/q20/qg_q20.sh',
 'tgq20|1|sh ' + D + '/q20/tg_q20.sh',
 'tgq20h|1|TG_SET=history sh ' + D + '/q20/tg_q20.sh',
 src['dmqpark'].replace('dmqpark|', 'q20gpark|', 1),
]
L[j + 1:j + 1] = new
open(p + '.tmp', 'w').write('\n'.join(L)); os.replace(p + '.tmp', p)
print('ok', [n for n in new])
