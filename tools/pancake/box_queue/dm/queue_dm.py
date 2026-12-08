# queue_dm.py - runs ON THE BOX (python3) by the coordinator, NOT RUN.  Inserts the six dual-mode stages (dmmake dmscreen dmmix dmtg dmqg dmdraft) into stages.txt as ONE contiguous block.
#   python3 queue_dm.py --dry-run                 print where the block would go and the lines; change nothing
#   python3 queue_dm.py                           append the block at the END of stages.txt (delays nothing that is queued)
#   python3 queue_dm.py --after NAME              put the block right after the stage NAME (a NAMED priority position; everything after NAME is delayed by the block's runtime, see README-dm.txt)
#   python3 queue_dm.py --undo                    remove ONLY these six lines (other agents' later changes stay); refuses when a stage has a state marker (state/<name>.*)
# Idempotent (stages already present are skipped; 'already' when none is left), backup stages.txt.bak-dm (a time suffix is added when it exists), atomic os.replace.
# Refuses (rc 2) when --after names a stage that is not in stages.txt, when a needed file is missing in $D/dm/, or when a stage command contains a gate word (only script files may).
# Test hook: DM_D=<dir> runs against another directory (used on the PC against a read-only copy of stages.txt).
import glob, os, sys, time
D = os.environ.get('DM_D', '/home/dan/clone-of-d/pancake-box/leads-test')
Q = D + '/dm'
args = sys.argv[1:]
NAMES = ['dmmake', 'dmscreen', 'dmmix', 'dmtg', 'dmqg', 'dmdraft']
NEED = ['stage_lines_dm.txt', 'dmmake.sh', 'dm_run.sh', 'dm-policy-thin.bundle', '1400-dm-mixed-replay.json', '1401-dm-cap-policies.json', '1402-dm-gate.json', '1403-dm-drafter.json']
GATE_WORDS = ['abtest', 'strata', 'ctest', 'ninja', 'cmake', 'clang', 'bench-', 'quality_gate', 'server.py', 'force_check', 'replay_turns', 'build.sh', 'smoke.py', 'task_gate']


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
    busy = [n for n in NAMES if glob.glob(D + '/state/' + n + '.*')]
    if busy:
        raise SystemExit('refuse to undo: state markers exist for ' + ', '.join(busy))
    out = [l for l in cur if l.startswith('#') or name_of(l) not in NAMES]
    if len(out) == len(cur):
        print('nothing to undo'); raise SystemExit
    print('backup', backup(src, '-undo')); save(out); print('removed', len(cur) - len(out), 'lines'); raise SystemExit
for f in NEED:
    if not os.path.isfile(Q + '/' + f):
        raise SystemExit('missing ' + Q + '/' + f)
new = [l.replace('$D', D) for l in open(Q + '/stage_lines_dm.txt').read().split('\n') if l.strip() and not l.startswith('#')]
for l in new:
    if l.count('|') < 2:
        raise SystemExit('bad stage line: ' + l[:80])
    hit = [w for w in GATE_WORDS if w in l.split('|', 2)[2]]
    if hit:
        raise SystemExit('stage ' + name_of(l) + ' carries gate words ' + str(hit))
if [name_of(l) for l in new] != NAMES:
    raise SystemExit('stage_lines_dm.txt does not hold exactly ' + str(NAMES) + ' in this order')
have = {name_of(l) for l in cur if not l.startswith('#')}
todo = [l for l in new if name_of(l) not in have]
if not todo:
    print('already'); raise SystemExit
anchor = args[args.index('--after') + 1] if '--after' in args else None
if anchor is not None and anchor not in have:
    raise SystemExit('--after ' + anchor + ': not a stage in stages.txt')
out = []
for l in cur:
    out.append(l)
    if anchor is not None and not l.startswith('#') and name_of(l) == anchor:
        out.extend(todo)
if anchor is None:
    out.extend(todo)
if '--dry-run' in args:
    names = [name_of(l) if not l.startswith('#') else '#' for l in out]
    i = names.index(name_of(todo[0]))
    print('would add %s after %s%s' % ([name_of(l) for l in todo], names[i - 1] if i else '(start)', '' if i + len(todo) >= len(out) else ' before ' + names[i + len(todo)]))
    for l in todo:
        print(l[:200])
    raise SystemExit
print('backup', backup(src)); save(out); print('added', [name_of(l) for l in todo])
