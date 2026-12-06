import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
line=('posctest|1|. '+D+'/env-p24.sh && /home/linuxbrew/.linuxbrew/bin/ctest --test-dir '+D+'/build-p24 --output-on-failure --timeout 900 > '+D+'/results/posctest.txt 2>&1; tail -25 '+D+'/results/posctest.txt; echo POSCTEST_DONE')
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('posctest|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('pleram|'): out.append(line)
open(D+'/stages.txt.bak-posctest','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('d24tests'); print(act[i:i+5])
