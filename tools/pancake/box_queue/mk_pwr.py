import os,time
D='/home/dan/clone-of-d/pancake-box/leads-test'
CAP='/sys/class/drm/card1/device/hwmon/hwmon3/power1_cap'
base=[l.strip() for l in open(D+'/stages.txt') if l.startswith('clk613|')][0]
def mk(name,uw):
    chk='[ "$(cat %s)" = "%d" ] || { echo "PWR_CAP_MISMATCH want %d got $(cat %s)"; false; } && echo "power1_cap $(cat %s)" > %s/results/%s.cap && '%(CAP,uw,uw,CAP,CAP,D,name)
    l=base.replace('clk613',name)
    head,rest=l.split('|',2)[0:2],l.split('|',2)[2]
    return name+'|2|'+chk+rest
lines={n:mk(n,u) for n,u in (('pwr257a',257000000),('pwr270',270000000),('pwr257b',257000000))}
open(D+'/pwr_stage_lines.txt','w').write('\n'.join(lines[k] for k in ('pwr257a','pwr270','pwr257b'))+'\n')
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('pwr257a|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('m102make|'): out.append(lines['pwr257a'])
open(D+'/stages.txt.bak-pwr','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('queued pwr257a after m102make; sample:'); print(lines['pwr270'][:420])
