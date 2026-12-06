import os,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
os.makedirs(D+'/specs-extra',exist_ok=True)
shutil.copy(D+'/cmp24in/1080-v24-stock-vs-port.json',D+'/specs-extra/1080-v24-stock-vs-port.json')
for f in ('p24s_make.sh',): shutil.copy(D+'/cmp24in/'+f,D+'/'+f)
os.system("sed -i 's/\r$//' "+D+"/p24s_make.sh")
lines=['p24smake|1|sh '+D+'/p24s_make.sh > '+D+'/results/p24smake.stdout 2>&1',
       'cmp24|1|. '+D+'/env-p24.sh && cp '+D+'/specs-extra/1080-v24-stock-vs-port.json '+D+'/p24wt/bench/specs/ && screen cmp24 1080-v24-stock-vs-port']
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('p24smake|') for l in src): print('already'); raise SystemExit
# remove p24make/p24tests from their old place, re-add p24make, p24smake, cmp24, p24tests after m102ctl
keep=[l for l in src if not l.startswith(('p24make|','p24tests|'))]
mk=[l for l in src if l.startswith('p24make|')][0]; tst=[l for l in src if l.startswith('p24tests|')][0]
out=[]
for l in keep:
    out.append(l)
    if l.startswith('m102ctl|'): out+= [mk]+lines+[tst]
open(D+'/stages.txt.bak-cmp24','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('queued')
