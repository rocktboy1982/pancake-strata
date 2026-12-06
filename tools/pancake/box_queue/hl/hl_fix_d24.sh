#!/bin/sh
# 10.2 stages must use the DEV harness (d24wt honours STRATA_ROCM_ROOT for LD_LIBRARY_PATH; p24wt hardcodes core-10.0):
# makes hl_health3.sh/.py (p24wt -> d24wt, env-p24.sh -> env-hl102d.sh) and stages hlhealth3, hlnk-run3 after hltune-b2
D=/home/dan/clone-of-d/pancake-box/leads-test
set -e
sed -e 's#/p24wt#/d24wt#g' -e 's#env-p24[.]sh#env-hl102d.sh#g' -e 's#hl_health[.]py#hl_health3.py#g' $D/hl/hl_health.sh > $D/hl/hl_health3.sh
sed -e "s#/p24wt#/d24wt#g" $D/hl/hl_health.py > $D/hl/hl_health3.py
sh -n $D/hl/hl_health3.sh
grep -n 'd24wt\|env-hl102d\|hl_health3' $D/hl/hl_health3.sh | cut -c1-150 | head -6
grep -q '^hlhealth3|' $D/stages.txt && { echo already; exit 0; }
cp $D/stages.txt $D/stages.txt.bak-d24fix
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
src=open(D+'/stages.txt').read().split('\n')
old=[l for l in src if l.startswith('hlnk-run2|')][0]
run3=old.replace('hlnk-run2|','hlnk-run3|',1).replace('/p24wt/','/d24wt/').replace('env-p24.sh','env-hl102d.sh').replace('screenp hlnk-run ','screenp hlnk-run3 ')
new=['hlhealth3|5|sh %s/hl/hl_health3.sh'%D, run3]
out=[]
for l in src:
    out.append(l)
    if l.startswith('hltune-b2|'): out+=new
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued',[x.split('|')[0] for x in new]); print(run3[:420])
PY
grep -n -E '^(hltune-a2|hltune-b2|hlhealth3|hlnk-run3|hlatmake)\|' $D/stages.txt | cut -c1-26
