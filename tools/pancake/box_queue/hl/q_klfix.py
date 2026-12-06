import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-klfix')
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
assert 'inkklunpark' not in names and 'tfa-ornq4' in names
src = {l.split('|')[0]: l for l in L}
new = [src['inkcmbunpark'].replace('inkcmbunpark|', 'inkklunpark|', 1),
       'inkcmbkl|5|sh ' + D + '/inkling/cmb/ink_cmb_klgate.sh',
       src['inkcmbpark'].replace('inkcmbpark|', 'inkklpark|', 1)]
j = names.index('tfa-ornq4')
L[j + 1:j + 1] = new
open(p + '.tmp', 'w').write('\n'.join(L)); os.replace(p + '.tmp', p)
print('ok'); print('\n'.join(new))
