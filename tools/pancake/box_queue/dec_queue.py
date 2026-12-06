import os,time,sys
D='/home/dan/clone-of-d/pancake-box/leads-test'
new=[l.rstrip('\n') for l in open(D+'/decode_stage_lines.txt') if l.strip()]
src=open(D+'/stages.txt').read().split('\n')
have=[l.split('|')[0] for l in src]
if 'mrgmake4' in have: print('already'); sys.exit(0)
out=[]
placed=False
for l in src:
    out.append(l)
    if l.split('|')[0]=='pciefrac':
        out+=new; placed=True
if not placed: print('pciefrac not found'); sys.exit(1)
open(D+'/stages.txt.bak-'+time.strftime('%H%M'),'w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('ok',len(new),'added after pciefrac')
