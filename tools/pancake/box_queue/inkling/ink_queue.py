# Runs ON THE BOX (python3) by the coordinator: appends the Inkling stages at the END of stages.txt. Idempotent (a stage whose name is already there is not added),
# writes a backup stages.txt.bak-ink first, replaces os.replace-atomically.  --with-sq15 appends the optional SQ-15 stages, --with-qwenvk the optional qwenvkbench stage.  --dry-run prints only.
# Modelled on iq3dev/flags/queue.py.  Needs $D/inkling/ink_stage_lines.txt (and ink_stage_lines_sq15.txt for --with-sq15) and the scripts beside them.
import os
import sys

D = '/home/dan/clone-of-d/pancake-box/leads-test'
files = ['ink_stage_lines.txt'] + (['ink_stage_lines_sq15.txt'] if '--with-sq15' in sys.argv else []) + (['ink_stage_lines_qwenvk.txt'] if '--with-qwenvk' in sys.argv else [])
need = ['ink_common.sh', 'ink_dl.sh', 'ink_build.sh', 'ink_selfcheck.sh', 'ink_bench_native.sh', 'ink_native_summary.py', 'ink_bench_http.sh', 'bench_ink.py', 'ink_vk.sh', 'ink_vk_bench.sh']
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
if not os.path.exists(D + '/stages.txt.bak-ink'):
    open(D + '/stages.txt.bak-ink', 'w').write('\n'.join(src))
out = [l for l in src if l.strip() != ''] + add
open(D + '/stages.txt.tmp', 'w').write('\n'.join(out) + '\n')
os.replace(D + '/stages.txt.tmp', D + '/stages.txt')
print('added', [l.split('|')[0] for l in add])
