# queue_dm.py (AUDIT3 version) - runs ON THE BOX (python3) by the coordinator.  Inserts the dual-mode quantisation stages into stages.txt.
#   python3 queue_dm.py --dry-run [--block B] [--after NAME]     print what would be added and where, change nothing
#   python3 queue_dm.py [--block B] [--after NAME]               insert
#   python3 queue_dm.py --undo                                   remove ONLY the lines of this script (refuses when a state marker state/<name>.* exists)
# --block a      dmcompat3, dmacc                               (default anchor q20r2trace: Q2_0 shard is still a real file; ~1 h est.)
# --block b      dmsens, dmhyb                                   (default anchor q20r2trace; ~2.9 h est.; delays q20park2 and the Inkling chain by that much)
# --block all    a + b  (the original behaviour; default)       (default anchor q20r2trace)
# --block window       dmikpark, dmret, dmcompat3, dmacc, dmqpark   (AUDIT3 2026-12-04, the Q2_0 shard is PARKED now: ONE Q2_0 window at the END of stages.txt: Inkling files to the HDD, shard back (q20ret.sh), the two cheap quant stages, shard parked again;
#                        stages that need the real shard (tfa-a1 / l2 / d1) are inserted by tfa_queue.py --b1-after dmret)
# --block window+sens  the same plus dmsens, dmhyb (+~2.9 h est.) between dmacc and dmqpark
# --block b-end  dmikpark, dmret, dmsens, dmhyb, dmqpark         (default: appended at the END of stages.txt: after the Inkling chain the Inkling files go back to the HDD, the Q2_0 shard comes back, then dmsens / dmhyb, then the shard is parked again)
# Idempotent (a stage already present is skipped), backup stages.txt.bak-dm (time suffix when it exists), atomic os.replace.  Refuses (rc 2) when the anchor is missing, a needed file is
# missing in $D/dualmode/, or a stage command carries a gate word.  DM_D=<dir> runs against another directory (PC test).
import glob
import os
import sys
import time

D = os.environ.get('DM_D', '/home/dan/clone-of-d/pancake-box/leads-test')
Q = D + '/dualmode'
args = sys.argv[1:]
ALL = ['dmcompat3', 'dmacc', 'dmsens', 'dmhyb', 'dmikpark', 'dmret', 'dmqpark']
BLOCKS = {'window': ['dmikpark', 'dmret', 'dmcompat3', 'dmacc', 'dmqpark'], 'window+sens': ['dmikpark', 'dmret', 'dmcompat3', 'dmacc', 'dmsens', 'dmhyb', 'dmqpark'], 'a': ['dmcompat3', 'dmacc'], 'b': ['dmsens', 'dmhyb'], 'all': ['dmcompat3', 'dmacc', 'dmsens', 'dmhyb'], 'b-end': ['dmikpark', 'dmret', 'dmsens', 'dmhyb', 'dmqpark']}
NEED = ['stage_lines_dm.txt', 'dm_common.sh', 'dm_build_packs.sh', 'dm_compat3.sh', 'dm_acc.sh', 'dm_sens.sh', 'dm_hyb.sh', 'dm_ikpark.sh', 'dm-acc-spec.json', 'hybrid_pack.py', 'layer_sens.py', 'accept_model.py']
GATE_WORDS = ['abtest', 'strata', 'ctest', 'ninja', 'cmake', 'clang', 'bench-', 'quality_gate', 'server.py', 'force_check', 'replay_turns', 'build.sh', 'smoke.py', 'task_gate']


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default


block = opt('--block', 'all')
if block not in BLOCKS:
    raise SystemExit('--block must be one of ' + ', '.join(BLOCKS))
anchor = opt('--after', None)


def name_of(line):
    return line.split('|')[0]


def save(out):
    open(D + '/stages.txt.tmp', 'w').write('\n'.join(out) + '\n')
    os.replace(D + '/stages.txt.tmp', D + '/stages.txt')


def backup(src, tag=''):
    bak = D + '/stages.txt.bak-dm' + tag
    if os.path.exists(bak):
        bak += '.' + time.strftime('%H%M%S')
    open(bak, 'w').write('\n'.join(src))
    return bak


src = open(D + '/stages.txt').read().split('\n')
cur = [l for l in src if l.strip() != '']
if '--undo' in args:
    busy = [n for n in ALL if glob.glob(D + '/state/' + n + '.*')]
    if busy:
        raise SystemExit('refuse to undo: state markers exist for ' + ', '.join(busy))
    out = [l for l in cur if l.startswith('#') or name_of(l) not in ALL]
    if len(out) == len(cur):
        print('nothing to undo')
        raise SystemExit
    print('backup', backup(src, '-undo'))
    save(out)
    print('removed', len(cur) - len(out), 'lines')
    raise SystemExit
for f in NEED:
    if not os.path.isfile(Q + '/' + f):
        raise SystemExit('missing ' + Q + '/' + f)
every = {name_of(l): l.replace('$D', D) for l in open(Q + '/stage_lines_dm.txt').read().split('\n') if l.strip() and not l.startswith('#')}
if sorted(every) != sorted(ALL):
    raise SystemExit('stage_lines_dm.txt does not hold exactly ' + str(ALL))
names = BLOCKS[block]
new = [every[n] for n in names]
for l in new:
    if l.count('|') < 2:
        raise SystemExit('bad stage line: ' + l[:80])
    hit = [w for w in GATE_WORDS if w in l.split('|', 2)[2]]
    if hit:
        raise SystemExit('stage ' + name_of(l) + ' carries gate words ' + str(hit))
have = [name_of(l) for l in cur if not l.startswith('#')]
if block in ('b-end', 'window', 'window+sens') and any(n in have for n in ('dmsens', 'dmhyb')) and not all(n in have for n in names):
    raise SystemExit('dmsens / dmhyb are already queued by another block: undo first (b-end needs its own sandwich)')
if anchor is None and block not in ('b-end', 'window', 'window+sens'):
    anchor = 'q20r2trace'
if anchor is not None and anchor not in have:
    raise SystemExit('anchor stage ' + anchor + ' is not in stages.txt: not inserting')
todo = [l for l in new if name_of(l) not in have]
if not todo:
    print('already')
    raise SystemExit
out = []
for l in cur:
    out.append(l)
    if anchor is not None and not l.startswith('#') and name_of(l) == anchor:
        out.extend(todo)
if anchor is None:
    out.extend(todo)
if '--dry-run' in args:
    idx = [name_of(l) if not l.startswith('#') else '#' for l in out]
    i = idx.index(name_of(todo[0]))
    print('would add %s after %s before %s' % ([name_of(l) for l in todo], idx[i - 1], idx[i + len(todo)] if i + len(todo) < len(out) else '(end)'))
    for l in todo:
        print(l)
    raise SystemExit
print('backup', backup(src))
save(out)
print('added', [name_of(l) for l in todo])
