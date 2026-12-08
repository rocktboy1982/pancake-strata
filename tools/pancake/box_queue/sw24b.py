import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
src=open(D+'/stages.txt').read().split('\n'); out=[]
sync='d24sync|1|tar xmf '+D+'/plesync.tar -C '+D+'/d24wt && sed -i "s/\r$//" '+D+'/d24wt/bench/results/2026-12-02-arch/ple_postready_warm.sh '+D+'/d24wt/bench/results/2026-12-02-arch/ple_fincore.sh'
for l in src:
    n=l.split('|')[0]
    if n=='pleram' and not l.startswith('#'):
        l=l.replace('env-mrg.sh','env-d24.sh').replace('mrgwt','d24wt')
    out.append(l)
    if n=='d24make': out.append(sync)
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('d24make'); print('queue:',act[i-1:i+8])
if os.path.exists(D+'/LEADS_PAUSE'): os.remove(D+'/LEADS_PAUSE'); print('unpaused')
