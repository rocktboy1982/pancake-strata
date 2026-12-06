#!/bin/sh
# 10.2 arms need the DEV harness (d24wt: honours STRATA_ROCM_ROOT for LD_LIBRARY_PATH); p24wt's harness hardcodes core-10.0. Adds env-hl102d.sh + stage hlscreen102d after hlscreen102.
D=/home/dan/clone-of-d/pancake-box/leads-test
set -e
sed -e 's#/p24wt#/d24wt#g' $D/env-hl102.sh > $D/env-hl102d.sh
grep -n 'cd \$D\|SPEC_EXE\|LD_LIBRARY' $D/env-hl102d.sh | cut -c1-140
ls $D/d24wt/bench/specs | head -2 >/dev/null
grep -q '^hlscreen102d|' $D/stages.txt && { echo already; exit 0; }
cp $D/stages.txt $D/stages.txt.bak-hlfix102b
python3 - <<'PY'
D='/home/dan/clone-of-d/pancake-box/leads-test'
L='hlscreen102d|1|[ "$(cat %s/results/hlprobe.rc 2>/dev/null)" = 0 ] && cp %s/hl/1173-hl-t1-r102-libs.json %s/d24wt/bench/specs/ && . %s/env-hl102d.sh && . %s/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp hlscreen102d 1173-hl-t1-r102-libs 1000; rc=$?; echo "runtime 100500 proof lines (expect >= 1): $(grep -c "version 100500" %s/results/hlscreen102d.stdout)" >> %s/results/hlscreen102d.stdout; [ $rc -eq 0 ]'%((D,)*7)
src=open(D+'/stages.txt').read().split('\n'); out=[]
for l in src:
    out.append(l)
    if l.startswith('hlscreen102|'): out.append(L)
import os
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('added hlscreen102d')
PY
grep -n -E '^(hlscreen102|hlscreen102d|hlreport)\|' $D/stages.txt | cut -c1-40
