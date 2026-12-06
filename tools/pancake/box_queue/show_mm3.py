import re
D='/home/dan/clone-of-d/pancake-box/leads-test'
for f in ('mrg_make3.sh','env-mrg.sh'):
    print('==',f)
    for i,l in enumerate(open(D+'/'+f)):
        if re.search(r'build|PATH|ninja|linuxbrew|-j',l): print(i+1,l.rstrip()[:230])
