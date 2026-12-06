# Runs ON THE BOX (python3) by the coordinator: appends the stage inklaunchprobe at the END of stages.txt. Idempotent (by stage name), backup stages.txt.bak-inklaunch (first run only),
# os.replace-atomic.  --dry-run prints only.  Same shape as ink_queue.py.
import os
import sys

D = '/home/dan/clone-of-d/pancake-box/leads-test'
need = ['ink_launch_stage_lines.txt', 'ink_launch_probe.sh', 'ink_launch_probe.cpp']
for f in need:
    if not os.path.isfile(D + '/inkling/' + f):
        raise SystemExit('missing ' + D + '/inkling/' + f)
new = [l.replace('$D', D) for l in open(D + '/inkling/ink_launch_stage_lines.txt').read().split('\n') if l.strip() and not l.startswith('#')]
src = open(D + '/stages.txt').read().split('\n')
have = {l.split('|')[0] for l in src if l.strip() and not l.startswith('#')}
add = [l for l in new if l.split('|')[0] not in have]
for l in add:
    if l.count('|') < 2:
        raise SystemExit('bad stage line: ' + l)
if not add:
    print('already'); raise SystemExit
if '--dry-run' in sys.argv:
    print('\n'.join(add)); raise SystemExit
if not os.path.exists(D + '/stages.txt.bak-inklaunch'):
    open(D + '/stages.txt.bak-inklaunch', 'w').write('\n'.join(src))
out = [l for l in src if l.strip() != ''] + add
open(D + '/stages.txt.tmp', 'w').write('\n'.join(out) + '\n')
os.replace(D + '/stages.txt.tmp', D + '/stages.txt')
print('added', [l.split('|')[0] for l in add])
