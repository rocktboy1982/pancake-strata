import subprocess,glob,os
D='/home/dan/clone-of-d/pancake-box/leads-test'
print('sudo -n:', subprocess.run(['sudo','-n','true'],capture_output=True,text=True).returncode)
for h in glob.glob('/sys/class/drm/card*/device/hwmon/hwmon*/power1_cap'):
    print(h, open(h).read().strip(), oct(os.stat(h).st_mode)[-4:], os.stat(h).st_uid)
for l in open(D+'/stages.txt'):
    if l.startswith('clk613|'): print('CLK613 LINE:\n'+l.strip())
