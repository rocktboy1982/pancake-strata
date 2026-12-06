# queue_q20r2.py - runs ON THE BOX (python3) by the coordinator, NOT RUN.  Appends q20r2compat, q20r2trace, q20r2ecap at the END of stages.txt.
#   python3 queue_q20r2.py            append the three stages (idempotent: second run prints 'already')
#   python3 queue_q20r2.py --dry-run  print what would be appended, change nothing
#   python3 queue_q20r2.py --undo     restore stages.txt from the newest stages.txt.bak-q20r2* backup (refuses if a q20r2 stage already has a state marker)
# Backup first (never overwritten: a time suffix is added), atomic replace.  Delays nothing already queued (end of queue); the Q2_0 shard must be on the nvme (q20ret).
import glob, os, sys, time
D = '/home/dan/clone-of-d/pancake-box/leads-test'
Q = D + '/q20r2'
args = sys.argv[1:]
names = ['q20r2compat', 'q20r2trace', 'q20r2ecap']
for f in ['stage_lines_q20r2.txt', '1303-q20r2-ecap.json', 'q20r2_trace.sh', 'q20r2_compat.py']:
    if not os.path.isfile(Q + '/' + f):
        raise SystemExit('missing ' + Q + '/' + f)
new = [l.replace('$D', D) for l in open(Q + '/stage_lines_q20r2.txt').read().split('\n') if l.strip() and not l.startswith('#')]
src = open(D + '/stages.txt').read().split('\n')
if '--undo' in args:
    if any(os.path.exists(D + '/state/%s.%s' % (n, s)) for n in names for s in ('done', 'failed')):
        raise SystemExit('a q20r2 stage already ran: refuse to undo')
    baks = sorted(glob.glob(D + '/stages.txt.bak-q20r2*'))
    if not baks:
        raise SystemExit('no backup')
    open(D + '/stages.txt.tmp', 'w').write(open(baks[-1]).read())
    os.replace(D + '/stages.txt.tmp', D + '/stages.txt')
    print('restored from', baks[-1]); raise SystemExit
if any(l.startswith('q20r2compat|') for l in src):
    print('already'); raise SystemExit
cur = [l for l in src if l.strip() != '']
out = cur + new
if '--dry-run' in args:
    print('\n'.join(new)); raise SystemExit
bak = D + '/stages.txt.bak-q20r2'
if os.path.exists(bak):
    bak += '.' + time.strftime('%H%M%S')
open(bak, 'w').write('\n'.join(src))
open(D + '/stages.txt.tmp', 'w').write('\n'.join(out) + '\n')
os.replace(D + '/stages.txt.tmp', D + '/stages.txt')
print([l.split('|')[0] for l in out][-4:])
