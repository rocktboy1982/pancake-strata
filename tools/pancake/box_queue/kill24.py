import os,signal,subprocess,time
D='/home/dan/clone-of-d/pancake-box/leads-test'
def ps(): return subprocess.run(['ps','-eo','pid,etime,args'],capture_output=True,text=True).stdout.splitlines()
pids=[int(l.split()[0]) for l in ps() if 'tools/pancake/ab' in l and '1044-v0223' in l and 'timeout -k' not in l]
print('runner',pids)
for p in pids: os.kill(p,signal.SIGTERM); print('TERM',p)
time.sleep(35)
print('left:',[l[:110] for l in ps() if ('serve/server.py' in l or 'build-hip/' in l or '1044-v0223' in l) and 'ps -eo' not in l])
print(open(D+'/run.log').read().split('\n')[-4:])
print(sorted(os.listdir(D+'/state'),key=lambda n:os.path.getmtime(D+'/state/'+n))[-4:])
