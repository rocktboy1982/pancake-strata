import os,time,sys
D='/home/dan/clone-of-d/pancake-box/leads-test'
new={l.split('|')[0]:l.rstrip('\n') for l in open(D+'/rocm_stage_lines.txt') if l.strip()}
src=open(D+'/stages.txt').read().split('\n')
have=[l.split('|')[0] for l in src]
if 'clk613' in have: print('already'); sys.exit(0)
early=['clk613','m102make','m102res','m102tests']
late=['a102n','tune102','tune102-rep','a102','a1071']
out=[]
for l in src:
    out.append(l)
    n=l.split('|')[0]
    if n=='wsplit-an': out+=[new[k] for k in early]
    if n=='diet1044b': out+=[new[k] for k in late]
if 'wsplit-an' not in have or 'diet1044b' not in have: print('anchor missing'); sys.exit(1)
open(D+'/stages.txt.bak-'+time.strftime('%H%M'),'w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('ok',len(out)-len(src))
