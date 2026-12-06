#!/bin/sh
# full-speed reorder (owner 2026-12-03): the Inkling build chain is blocked, so the box runs what works NOW:
# after inkvk: inklaunchprobe, inktune, inktunebench (no build needed, short), inkpark (frees ~12 GB), q20r2make, q20ret, q20base, q20flags, q20kern, q20r2ecap, q20r2trace, then inkdlgguf, inkvkbench (Vulkan reference)
D=/home/dan/clone-of-d/pancake-box/leads-test
cp $D/stages.txt $D/stages.txt.bak-fullspeed
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
src=open(D+'/stages.txt').read().split('\n')
order=['inklaunchprobe','inktune','inktunebench','inkpark','q20r2make','q20ret','q20base','q20flags','q20kern','q20r2ecap','q20r2trace','inkdlgguf','inkvkbench']
byname={}
for l in src:
    n=l.split('|')[0]
    if n in order and n not in byname: byname[n]=l
missing=[n for n in order if n not in byname]
if missing: raise SystemExit('missing '+str(missing))
rest=[l for l in src if l.split('|')[0] not in order]
out=[]; done=False
for l in rest:
    out.append(l)
    if l.startswith('inkvk|') and not done:
        out+= [byname[n] for n in order]; done=True
if not done: raise SystemExit('anchor inkvk missing')
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('reordered')
PY
grep -n -E '^(inkvk|inklaunchprobe|inktune|inktunebench|inkpark|q20r2make|q20ret|q20base|q20flags|q20kern|q20r2ecap|q20r2trace|inkdlgguf|inkvkbench)\|' $D/stages.txt | cut -c1-22
tail -3 $D/run.log | cut -c1-120
