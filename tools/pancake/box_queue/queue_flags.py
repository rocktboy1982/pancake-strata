# Runs ON THE BOX (python3) by the coordinator; appends the two flag-screen stages at the END of stages.txt
# (nothing else is pending after the running gate tgiq3sh, so this is 'next after the gate').  Idempotent, writes a backup.
import os
D = '/home/dan/clone-of-d/pancake-box/leads-test'
L = [l.replace('$D', D) for l in open(D + '/flagsin/stage_lines.txt').read().split('\n') if l.strip() and not l.startswith('#')]
for f in ('1160-pos-iq3s-upstream-flags.json', '1161-pos-iq2xs-upstream-flags.json'):
    if not os.path.isfile(D + '/flagsin/' + f):
        raise SystemExit('missing ' + D + '/flagsin/' + f)
src = open(D + '/stages.txt').read().split('\n')
if any(l.startswith('iq3flags|') for l in src):
    print('already'); raise SystemExit
out = [l for l in src if l.strip() != ''] + L
open(D + '/stages.txt.bak-flags', 'w').write('\n'.join(src))
open(D + '/stages.txt.tmp', 'w').write('\n'.join(out) + '\n')
os.replace(D + '/stages.txt.tmp', D + '/stages.txt')
act = [l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
print(act[-6:])
