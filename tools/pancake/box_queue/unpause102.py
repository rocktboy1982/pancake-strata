import os,glob,time
D='/home/dan/clone-of-d/pancake-box/leads-test'
time.sleep(5)
for p in sorted(glob.glob(D+'/state/wsplit*')): print('marker',os.path.basename(p)); os.remove(p)
print('state tail', sorted(os.listdir(D+'/state'),key=lambda n:os.path.getmtime(D+'/state/'+n))[-5:])
if os.path.exists(D+'/LEADS_PAUSE'): os.remove(D+'/LEADS_PAUSE'); print('unpaused')
