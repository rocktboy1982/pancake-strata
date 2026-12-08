import os,time,subprocess,re
D='/home/dan/clone-of-d/pancake-box/leads-test'
# 1. pause so the waiter kills the retried diet1044, then block its retry with a marker
open(D+'/LEADS_PAUSE','w').close(); print('paused'); time.sleep(40)
ps=subprocess.run(['ps','-eo','pid,args'],capture_output=True,text=True).stdout.splitlines()
print('still running:',[l[:100] for l in ps if 'tools/pancake/ab' in l and 'ps -eo' not in l])
open(D+'/state/diet1044.done','w').close(); print('marker diet1044.done created (blocks the v0.2.23 retry)')
# 2. rebuild the d24sync stage line cleanly via a script file
open(D+'/d24sync.sh','w').write('#!/bin/sh\nD=/home/dan/clone-of-d/pancake-box/leads-test\ntar xmf $D/plesync.tar -C $D/d24wt || exit 1\nsed -i "s/\r$//" $D/d24wt/bench/results/2026-12-02-arch/ple_postready_warm.sh $D/d24wt/bench/results/2026-12-02-arch/ple_fincore.sh\nexit 0\n')
raw=open(D+'/stages.txt',newline='').read()
lines=raw.replace('\r\n','\n').split('\n')
fixed=[];skip=False
for l in lines:
    if l.startswith('d24sync|'): 
        l='d24sync|1|sh '+D+'/d24sync.sh'
    elif '\r' in l:
        parts=[p for p in l.split('\r')]
        print('line with CR:',repr(l[:80])); l=l.replace('\r','')
    fixed.append(l)
# drop junk fragments that are not stage lines (start with $// or contain no '|' and are not comments/blank)
clean=[]
for l in fixed:
    if l.strip() and not l.startswith('#') and '|' not in l.split(' ')[0] and not re.match(r'^[A-Za-z0-9_.-]+\|',l):
        print('dropping fragment:',repr(l[:80])); continue
    clean.append(l)
open(D+'/stages.txt.tmp','w').write('\n'.join(clean)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in clean if l.strip() and not l.startswith('#')]
i=act.index('wsplit-an'); print('queue:',act[i:i+10])
print([l[:120] for l in clean if l.startswith('d24sync')])
os.remove(D+'/LEADS_PAUSE'); print('unpaused')
