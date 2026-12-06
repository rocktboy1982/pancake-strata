import os,subprocess,signal,time
D='/home/dan/clone-of-d/pancake-box/leads-test'
ps=subprocess.run(['ps','-eo','pid,etime,args'],capture_output=True,text=True).stdout.splitlines()
run=[l[:130] for l in ps if ('tools/pancake/ab' in l or 'd24_make' in l or 'build4' in l) and 'ps -eo' not in l]
print('running:',run)
print(open(D+'/run.log').read().split('\n')[-5:])
act=[l.split('|')[0] for l in open(D+'/stages.txt') if l.strip() and not l.startswith('#')]
print('diet1044 active in file:', 'diet1044' in act, '; next:', act[act.index('wsplit-an'):act.index('wsplit-an')+5])
