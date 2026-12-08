#!/bin/sh
# builds spec 1174 (performance regression of the merged hipBLASLt branch vs the same dev build without it, both ROCm 10.2, tuned stack, all bench cases) and queues stage hlreg after hlnk-run
D=/home/dan/clone-of-d/pancake-box/leads-test
set -e
python3 - <<'PY'
import json,copy
D='/home/dan/clone-of-d/pancake-box/leads-test'
d=json.load(open(D+'/hl/1173-hl-t1-r102-libs.json'))
ref=d['arms']['a102-table']
hb=copy.deepcopy(ref); hb['exe']=D+'/build-hb-102/strata'
hbr=copy.deepcopy(hb); hbr['env']['STRATA_HIPBLASLT_REPORT']='1'; hbr['env']['STRATA_HIPBLASLT_TABLE_STRICT']='2'
arms={'warmup':copy.deepcopy(ref),'ref-d24':ref,'hb':hb,'hb-report':hbr,'ref-d24-late':copy.deepcopy(ref),'hb-late':copy.deepcopy(hb)}
tp=[x for x in d['proof']['a102-table']]
proof={k:list(tp) for k in arms}
proof['hb-report']=tp+[r'hipBLASLt table: file=[^ ]+ version=[0-9]+ rows=[0-9]+ applied=[0-9]+ rejected=0 ']
d['arms']=arms; d['proof']=proof
d['cases']=['short','edit','longdec32k','long64k','long100k']
d['reps']=1
d['predict']=[{"arm":"hb","case":"long64k","lo":-3.0,"hi":3.0,"why":"no-regression check: the merged hipBLASLt code changes nothing on a matching build (same table, index path): DERIVED, not measured"},{"arm":"hb-report","case":"long64k","lo":-3.0,"hi":3.0,"why":"REPORT/STRICT=2 only add startup work (resolve every row once): DERIVED, not measured"}]
d['stop']=["hb vs ref-d24 outside +-5% on any fast-regime row of edit/long64k: record and investigate (the merged branch must not change speed on a matching build)","hb-report refusing to start (rejected rows): the table does not resolve on the hb build: stop and read the REPORT line","an arm whose proof lines count 0 did not run its switch: INERT, not a result"]
d['note']='PERFORMANCE REGRESSION of branch hipb-all (T2+T3+T4 merged, build-hb-102) vs the same dev code without it (build-d24-102), both ROCm 10.2 libs, retuned 73-row table, tuned IQ2_XS stack, all bench cases. '+d.get('note','')
json.dump(d,open(D+'/hl/1174-hl-regress-hipb-all.json','w'),indent=1); print('arms',list(arms),'cases',d['cases'])
PY
grep -q '^hlreg|' $D/stages.txt && { echo already; exit 0; }
cp $D/stages.txt $D/stages.txt.bak-hlreg
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
L='hlreg|1|[ -x %s/build-hb-102/strata ] && cp %s/hl/1174-hl-regress-hipb-all.json %s/d24wt/bench/specs/ && . %s/env-hl102d.sh && . %s/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp hlreg 1174-hl-regress-hipb-all 1000'%((D,)*5)
src=open(D+'/stages.txt').read().split('\n'); out=[]; done=False
for l in src:
    out.append(l)
    if l.startswith('hlnk-run|') and not done: out.append(L); done=True
if not done: raise SystemExit('anchor hlnk-run missing')
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('added hlreg')
PY
grep -n -E '^(hlnk-run|hlreg|hltune-a)\|' $D/stages.txt | cut -c1-40
