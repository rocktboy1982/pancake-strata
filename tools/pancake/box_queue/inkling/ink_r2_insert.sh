#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for f in ink_r2_make.sh ink_r2_parity.sh ink_r2_bench.sh ink_r2_trace.sh ink_mall_probe.sh; do sh -n $D/inkling/$f || echo BAD $f; done
grep -q '^inkr2make|' $D/stages.txt && { echo already; exit 0; }
cp $D/stages.txt $D/stages.txt.bak-inkr2-ins
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
new=[l.replace('$D',D) for l in open(D+'/inkling/ink_r2_stage_lines.txt').read().split('\n') if l.strip() and not l.startswith('#')]
src=open(D+'/stages.txt').read().split('\n'); out=[]; done=False
for l in src:
    out.append(l)
    if l.startswith('inkcapgate|') and not done: out+=new; done=True
if not done: raise SystemExit('anchor inkcapgate missing')
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued',[l.split('|')[0] for l in new])
PY
grep -n -E '^(inkcapgate|inkr2make|inkr2parity|inkr2trace|inkr2mall|inkr2bench|inkvk)\|' $D/stages.txt | cut -c1-26
