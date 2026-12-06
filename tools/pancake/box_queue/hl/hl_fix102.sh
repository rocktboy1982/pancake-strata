#!/bin/sh
# builds env-hl102.sh (10.2 libs + build-d24-102) and spec 1173 (10.2 arms only) from spec 1170; adds stage hlscreen102 after hlscreen
D=/home/dan/clone-of-d/pancake-box/leads-test
set -e
grep -v '^\[ -x ' $D/env-p24-102.sh | sed -e 's#build-p24-102#build-d24-102#g' -e 's#^\# env-p24-102.sh.*#\# env-hl102.sh: 10.2 libs + build-d24-102 (made by hl_fix102.sh)#' > $D/env-hl102.sh
grep -n 'LD_LIBRARY_PATH\|SPEC_EXE' $D/env-hl102.sh | cut -c1-160
python3 - <<'PY'
import json
D='/home/dan/clone-of-d/pancake-box/leads-test'
d=json.load(open(D+'/hl/1170-hl-t1-table-vs-heuristic-vs-fallback.json'))
keep=['a102-table','a102-fallback','a102-heur','a102-table-late']
arms={'warmup':json.loads(json.dumps(d['arms']['a102-table']))}
for k in keep: arms[k]=d['arms'][k]
proof={}
for k,a in arms.items():
    base=d['proof'].get(k) or d['proof'].get('a102-table') or []
    p=[x.replace('version 100401','version 100500') for x in base]
    tbl=('table' in k) or k=='warmup'
    if not tbl:
        p=[x for x in p if 'tuning enabled' not in x]
    proof[k]=p
d['arms']=arms; d['proof']=proof
d['note']='REPEAT of the ROCm 10.2 arms of spec 1170: the first run loaded the 10.0 libraries (runtime=100401): run with LD_LIBRARY_PATH=core-10.2 (env-hl102.sh). '+d.get('note','')
json.dump(d,open(D+'/hl/1173-hl-t1-r102-libs.json','w'),indent=1)
print('arms',list(arms)); print('proof warmup',proof['warmup'][-1][:90])
PY
grep -q '^hlscreen102|' $D/stages.txt && { echo already; exit 0; }
cp $D/stages.txt $D/stages.txt.bak-hlfix102
python3 - <<'PY'
D='/home/dan/clone-of-d/pancake-box/leads-test'
L='hlscreen102|1|[ "$(cat %s/results/hlprobe.rc 2>/dev/null)" = 0 ] && cp %s/hl/1173-hl-t1-r102-libs.json %s/p24wt/bench/specs/ && . %s/env-hl102.sh && . %s/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp hlscreen102 1173-hl-t1-r102-libs 1000; rc=$?; echo "runtime 100500 proof lines (expect >= 1): $(grep -c "version 100500" %s/results/hlscreen102.stdout)" >> %s/results/hlscreen102.stdout; [ $rc -eq 0 ]'%((D,)*7)
src=open(D+'/stages.txt').read().split('\n'); out=[]
for l in src:
    out.append(l)
    if l.startswith('hlscreen|'): out.append(L)
open(D+'/stages.txt.tmp','w').write('\n'.join(out))
import os; os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('added hlscreen102')
PY
grep -n -E '^(hlscreen|hlscreen102|hlreport)\|' $D/stages.txt | cut -c1-50
