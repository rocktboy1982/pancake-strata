import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('hlhealth4|') for l in src): print('already'); raise SystemExit
open(D+'/stages.txt.bak-health4','w').write('\n'.join(src))
L='hlhealth4|5|sh %s/hl/hl_health4.sh'%D
out=[]; done=False
for l in src:
    out.append(l)
    if l.startswith('q20r2compat|') and not done: out.append(L); done=True
if not done: raise SystemExit('anchor q20r2compat missing')
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued hlhealth4')
