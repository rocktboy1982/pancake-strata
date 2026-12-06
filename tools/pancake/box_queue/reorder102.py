import os,time,subprocess,signal
D='/home/dan/clone-of-d/pancake-box/leads-test'
src=open(D+'/stages.txt').read().split('\n')
names=[l.split('|')[0] for l in src]
order=['mrgmake4','mrgtests4','clk613','m102make','m102res','m102tests','a102n','tune102','tune102-rep','a102','a1071','wsplit','wsplit-an','diet1044','diet1044b']
missing=[n for n in order if n not in names]
print('missing',missing)
byname={l.split('|')[0]:l for l in src if l.strip() and not l.startswith('#')}
block=[byname[n] for n in order if n in byname]
out=[];placed=False
for l in src:
    n=l.split('|')[0]
    if n in order: continue
    out.append(l)
    if n=='pciefrac':
        out+=block; placed=True
print('placed',placed,len(block))
if placed:
    open(D+'/stages.txt.bak-reorder','w').write('\n'.join(src))
    open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
for m in ('mrgmake4.failed','mrgtests4.done','mrgtests4.failed'):
    p=D+'/state/'+m
    if os.path.exists(p): os.remove(p); print('removed',m)
