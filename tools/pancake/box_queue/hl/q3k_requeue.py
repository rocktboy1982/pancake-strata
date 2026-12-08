import os, shutil
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
shutil.copy(p, p + '.bak-q3k2')
L = open(p).read().split('\n')
names = [l.split('|')[0] for l in L]
assert 'q3kcensus' in names and 'q3kret' not in names
L = [l for l in L if l.split('|')[0] != 'q3kcensus']
L = [('q3kmake|30|EXPECT_HEAD=1ae2e5b676bbe5e8f763f9fdb7e7f4ae130cf409 sh ' + D + '/q3kbuild/q3kmake.sh') if l.startswith('q3kmake|') else l for l in L]
i = [l.split('|')[0] for l in L].index('q3kmake')
ret = 'q3kret|5|sh ' + D + '/q20/q20ret.sh'
cen = 'q3kcensus2|5|Q3C_BUILD=q3k sh ' + D + '/q3kcensus/q3kcensus.sh'
park = [l for l in open(p).read().split('\n') if l.startswith('dmqpark|')][0].replace('dmqpark|', 'q3kpark|', 1)
L[i + 1:i + 1] = [ret, cen, park]
open(p + '.tmp', 'w').write('\n'.join(L))
os.replace(p + '.tmp', p)
for n in ('q3kmake',):
    f = D + '/state/' + n + '.failed'
    if os.path.exists(f):
        os.rename(f, f + '.old-headfix')
print('ok')
