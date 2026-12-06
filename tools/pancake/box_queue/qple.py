import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
new={l.split('|')[0]:l.rstrip('\n') for l in open(D+'/ple_stage_lines.txt') if l.strip()}
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('pleram|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('d24tests|'): out+=[new['pleram'],new['iq3chk']]
open(D+'/stages.txt.bak-ple','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued pleram, iq3chk after d24tests (iq3pack, iq3s held for owner)')
