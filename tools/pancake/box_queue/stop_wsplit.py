import os,signal,time,subprocess
out=subprocess.run(['ps','-eo','pid,args'],capture_output=True,text=True).stdout.splitlines()
pids=[int(l.split()[0]) for l in out if 'tools/pancake/ab' in l and '1045-v0223-window-split' in l and 'timeout -k' not in l]
print('runner pids',pids)
for p in pids:
    os.kill(p,signal.SIGTERM); print('TERM',p)
time.sleep(25)
out=subprocess.run(['ps','-eo','pid,etime,args'],capture_output=True,text=True).stdout.splitlines()
left=[l[:140] for l in out if ('serve/server.py' in l or 'build-hip/' in l or '1045-v0223' in l) and 'ps -eo' not in l]
print('leftover:',left)
