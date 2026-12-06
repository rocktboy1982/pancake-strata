import os,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
shutil.copy(D+'/stages.txt',D+'/stages.txt.bak-fixpath')
CM='/home/linuxbrew/.linuxbrew/bin/cmake'
out=[];n=0
for l in open(D+'/stages.txt').read().split('\n'):
    if l.startswith('mrgmake4|') and CM not in l:
        l=l.replace('cmake --build',CM+' --build'); n+=1
    out.append(l)
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
print('patched',n, 'cmake exists', os.path.exists(CM), 'ninja exists', os.path.exists('/home/linuxbrew/.linuxbrew/bin/ninja'))
print('pause marker', os.path.exists(D+'/LEADS_PAUSE'))
