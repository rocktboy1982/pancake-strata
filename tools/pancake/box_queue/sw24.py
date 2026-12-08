import os,glob,signal,subprocess,time,re
D='/home/dan/clone-of-d/pancake-box/leads-test'
open(D+'/LEADS_PAUSE','w').close(); print('paused')
out=subprocess.run(['ps','-eo','pid,args'],capture_output=True,text=True).stdout.splitlines()
pids=[int(l.split()[0]) for l in out if 'tools/pancake/ab' in l and '1044-v0223' in l and 'timeout -k' not in l]
print('runner pids',pids)
for p in pids:
    try: os.kill(p,signal.SIGTERM); print('TERM',p)
    except Exception as e: print('err',e)
time.sleep(30)
out=subprocess.run(['ps','-eo','pid,etime,args'],capture_output=True,text=True).stdout.splitlines()
print('leftover:',[l[:120] for l in out if ('serve/server.py' in l or 'build-hip/' in l or '1044-v0223' in l) and 'ps -eo' not in l])
for p in glob.glob(D+'/state/diet1044.*'): os.remove(p); print('removed',os.path.basename(p))
# env-d24.sh from env-mrg.sh
src=open(D+'/env-mrg.sh').read().replace('build-mrg','build-d24').replace('mrgwt','d24wt')
open(D+'/env-d24.sh.bak-light','w').write(open(D+'/env-d24.sh').read()) if os.path.exists(D+'/env-d24.sh') else None
open(D+'/env-d24.sh','w').write(src); os.system("sed -i 's/\r$//' "+D+"/env-d24.sh")
print('env-d24.sh rebuilt from env-mrg.sh; functions:',re.findall(r'^(\w+)\(\)',src,re.M))
# stage lines
stages=open(D+'/stages.txt').read().split('\n')
byname={l.split('|')[0]:l for l in stages if l.strip() and not l.startswith('#')}
diet=byname['diet1044']
# diet24: same command, env-d24
d24=diet.replace('diet1044|','diet24|',1).replace('env-mrg.sh','env-d24.sh').replace('screen1 diet1044','screen1 diet24').replace('mrgwt','d24wt')
print('diet24 line:',d24[:300])
order=['d24make','p24sctl','diet24','up24','d24tests']
names=[l.split('|')[0] for l in stages]
new=[]; skipped=set(['diet1044','d24make','d24tests','p24sctl','up24'])
for l in stages:
    n=l.split('|')[0]
    if n in skipped and not l.startswith('#'): continue
    new.append(l)
    if n=='wsplit-an':
        new+= [byname['d24make'],byname['p24sctl'],d24,byname['up24'],byname['d24tests']]
        new.append('# PARKED 2026-12-02 (screen on the v0.2.23 dev build replaced by diet24 on build-d24, owner: test on 0.2.24) '+diet)
open(D+'/stages.txt.bak-sw24','w').write('\n'.join(stages))
open(D+'/stages.txt.tmp','w').write('\n'.join(new)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in new if l.strip() and not l.startswith('#')]
i=act.index('wsplit-an'); print('queue:',act[i:i+9])
