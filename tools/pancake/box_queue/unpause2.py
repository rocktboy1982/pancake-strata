import os,glob
D='/home/dan/clone-of-d/pancake-box/leads-test'
for p in glob.glob(D+'/state/a102n.*'): os.remove(p); print('removed',os.path.basename(p))
if os.path.exists(D+'/LEADS_PAUSE'): os.remove(D+'/LEADS_PAUSE'); print('unpaused')
