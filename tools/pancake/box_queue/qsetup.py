import os,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
src=open(D+'/stages.txt').read().split('\n')
names=[l.split('|')[0] for l in src]
i=names.index('posctest')
head=src[:i+1]; tail=src[i+1:]
if any(l.startswith('setupiq3make|') for l in src): print('already'); raise SystemExit
shutil.copy(D+'/stages.txt',D+'/stages.txt.pre-tail-0203')
open(D+'/stages-tail-obsolete-0203.txt','w').write('\n'.join(tail))
L=[l for l in open(D+'/setup3in/setupiq3_stage_lines.txt').read().split('\n') if l and not l.startswith('#')]
open(D+'/stages.txt.tmp','w').write('\n'.join(head+L)+'\n'); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('kept',len(head),'moved tail',len(tail),'new',[l.split('|')[0] for l in L])
