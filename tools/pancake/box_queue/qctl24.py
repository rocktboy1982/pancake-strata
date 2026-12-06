import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
CT='/home/linuxbrew/.linuxbrew/bin/ctest'
line=('p24ctl|1|. '+D+'/env-p24.sh && mkdir -p '+D+'/results/p24ctl && '
 '(cd '+D+'/build-p24 && for i in 1 2; do '+CT+' -R "^batch_rows_parity$" --output-on-failure > '+D+'/results/p24ctl/p24-run$i.log 2>&1; done); '
 '(cd '+D+'/build-mrg && '+CT+' -R "^batch_rows_parity$" --output-on-failure > '+D+'/results/p24ctl/mrg.log 2>&1); true')
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('p24ctl|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    if l.startswith('cmp24|'): out.append(line)
    out.append(l)
open(D+'/stages.txt.bak-p24ctl','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('p24ctl queued before cmp24')
