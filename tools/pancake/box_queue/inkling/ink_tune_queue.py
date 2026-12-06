# Runs ON THE BOX (python3) by the coordinator: appends the Inkling hipBLASLt stages at the END of stages.txt. Idempotent (a stage whose name is already there is not added),
# writes a backup stages.txt.bak-inktune first (first run only), replaces os.replace-atomically.  --with-102 adds the ROCm 10.2 pair.  --dry-run prints only.
# Same shape as ink_queue.py (stage line = name|quiet_min|command, $D replaced).
import os
import sys

D = '/home/dan/clone-of-d/pancake-box/leads-test'
files = ['ink_tune_stage_lines.txt'] + (['ink_tune_stage_lines_102.txt'] if '--with-102' in sys.argv else [])
need = ['ink_common.sh', 'ink_native_summary.py', 'ink_cases.txt', 'ink_cases_experts.txt', 'ink_tune_hipblaslt.sh', 'ink_tune_bench.sh']
for f in files + need:
    if not os.path.isfile(D + '/inkling/' + f):
        raise SystemExit('missing ' + D + '/inkling/' + f)
new = []
for f in files:
    new += [l.replace('$D', D) for l in open(D + '/inkling/' + f).read().split('\n') if l.strip() and not l.startswith('#')]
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
if not os.path.exists(D + '/stages.txt.bak-inktune'):
    open(D + '/stages.txt.bak-inktune', 'w').write('\n'.join(src))
out = [l for l in src if l.strip() != ''] + add
open(D + '/stages.txt.tmp', 'w').write('\n'.join(out) + '\n')
os.replace(D + '/stages.txt.tmp', D + '/stages.txt')
print('added', [l.split('|')[0] for l in add])
