#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for f in ink_fuse_make.sh ink_fuse_parity.sh ink_fuse_bench.sh; do sh -n $D/inkling/$f || echo BAD $f; done
grep -q '^inkfusemake|' $D/stages.txt && { echo already; exit 0; }
cp $D/stages.txt $D/stages.txt.bak-inkfuse-ins
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
new=[l.replace('$D',D) for l in open(D+'/inkling/ink_fuse_stage_lines.txt').read().split('\n') if l.strip() and not l.startswith('#')]
src=open(D+'/stages.txt').read().split('\n'); out=[]; done=False
for l in src:
    out.append(l)
    if l.startswith('inkport1bench|') and not done: out+=new; done=True
if not done: raise SystemExit('anchor inkport1bench missing')
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued',[l.split('|')[0] for l in new])
PY
grep -n -E '^(inkport1make|inkport1bench|inkfusemake|inkfuseparity|inkfusebench|inkvk)\|' $D/stages.txt | cut -c1-30
