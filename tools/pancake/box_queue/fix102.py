import os,glob,signal,subprocess,time,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
open(D+'/LEADS_PAUSE','w').close(); print('paused')
out=subprocess.run(['ps','-eo','pid,args'],capture_output=True,text=True).stdout.splitlines()
pids=[int(l.split()[0]) for l in out if 'tools/pancake/ab' in l and 'a102n' in l or ('tools/pancake/ab' in l and '1070n' in l and 'timeout -k' not in l)]
pids=sorted(set(p for p in pids))
print('runner pids',pids)
for p in pids:
    try: os.kill(p,signal.SIGTERM); print('TERM',p)
    except Exception as e: print('err',e)
time.sleep(30)
out=subprocess.run(['ps','-eo','pid,etime,args'],capture_output=True,text=True).stdout.splitlines()
print('leftover:',[l[:130] for l in out if ('serve/server.py' in l or 'build-hip/' in l or 'build-102/' in l or '1070n' in l) and 'ps -eo' not in l])
shutil.copy(D+'/results/mrgmake4/mrgmake4-head.txt',D+'/results/mrgmake4-head.txt'); print('head file copied')
for n in ('m102make','m102res','m102tests','a102n'):
    for p in glob.glob(D+'/state/'+n+'.*'): os.remove(p); print('removed',os.path.basename(p))
print('state tail',sorted(os.listdir(D+'/state'),key=lambda n:os.path.getmtime(D+'/state/'+n))[-4:])
