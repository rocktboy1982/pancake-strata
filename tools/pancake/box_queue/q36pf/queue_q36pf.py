# queue_q36pf.py - runs ON THE BOX (python3) by the coordinator, NOT RUN.  Inserts the q36 prefill stages into stages.txt, in two separately orderable groups.
#   python3 queue_q36pf.py --mode screen  [--pos end|first|after:NAME|before:NAME] [--expect-last NAME] [--dry-run]    q36pfmake q36pf-scr-orn q36pf-scr-qw
#   python3 queue_q36pf.py --mode confirm [--pos ...] [--expect-last NAME] [--dry-run]                                  q36pf-cfm-orn q36pf-cfm-logits   (needs q36pfmake already in stages.txt)
#   python3 queue_q36pf.py --undo [--mode screen|confirm|all]    removes ONLY these stage names (surgical); refuses when a state marker state/<name>.* exists
# --pos end (default): after the last non-comment line; with --expect-last NAME refuses (rc 2) unless that line is the last stage (the coordinator names the real last stage; on 2026-12-04 it was tlpark).
# --pos first: before the first stage line; after:NAME / before:NAME: next to that stage.  Idempotent (a name already present is skipped), backup stages.txt.bak-q36pf[-tag] (never overwritten:
# a time suffix is added), atomic os.replace.  Refuses (rc 2) when a needed file is missing in $D/q36pf/, a stage command carries a gate word, or an anchor is missing.
# Test hook: Q36PF_D=<dir> runs against another directory.
import glob, os, sys, time

D = os.environ.get('Q36PF_D', '/home/dan/clone-of-d/pancake-box/leads-test')
Q = D + '/q36pf'
args = sys.argv[1:]
GROUPS = {'screen': ['q36pfmake', 'q36pf-scr-orn', 'q36pf-scr-qw'], 'confirm': ['q36pf-cfm-orn', 'q36pf-cfm-logits']}
ALL = GROUPS['screen'] + GROUPS['confirm']
NEED = ['stage_lines_q36pf.txt', 'q36pf_make.sh', 'q36pf_pre.sh', 'q36pf_logits.sh', 'q36pf_cmp.py', '1470-q36pf-screen-ornith.json', '1471-q36pf-screen-qwen.json',
        '1472-q36pf-confirm-ornith.json', 'q36pf.bundle']
GATE_WORDS = ['abtest', 'strata', 'ctest', 'ninja', 'cmake', 'clang', 'bench-', 'quality_gate', 'server.py', 'force_check', 'replay_turns', 'build.sh', 'smoke.py', 'task_gate']


def opt(name, default=None):
    if name in args:
        i = args.index(name)
        if i + 1 >= len(args):
            raise SystemExit(name + ' needs a value')
        return args[i + 1]
    return default


def name_of(line):
    return line.split('|')[0]


def live(lines):
    return [l for l in lines if l.strip() != '']


def save(out):
    open(D + '/stages.txt.tmp', 'w').write('\n'.join(out) + '\n')
    os.replace(D + '/stages.txt.tmp', D + '/stages.txt')


def backup(src, tag=''):
    bak = D + '/stages.txt.bak-q36pf' + tag
    if os.path.exists(bak):
        bak += '.' + time.strftime('%H%M%S')
    open(bak, 'w').write('\n'.join(src))
    return bak


src = open(D + '/stages.txt').read().split('\n')
cur = live(src)
mode = opt('--mode')

if '--undo' in args:
    names = ALL if mode in (None, 'all') else GROUPS[mode]
    busy = [n for n in names if glob.glob(D + '/state/' + n + '.*')]
    if busy:
        raise SystemExit('refuse to undo: state markers exist for ' + ', '.join(busy))
    out = [l for l in cur if l.startswith('#') or name_of(l) not in names]
    if len(out) == len(cur):
        print('nothing to undo')
        raise SystemExit
    print('backup', backup(src, '-undo'))
    save(out)
    print('removed', len(cur) - len(out), 'lines')
    raise SystemExit

if mode not in GROUPS:
    raise SystemExit('give --mode screen|confirm (or --undo)')
for f in NEED:
    if not os.path.isfile(Q + '/' + f):
        raise SystemExit('missing ' + Q + '/' + f)
new = [l.replace('$D', D) for l in open(Q + '/stage_lines_q36pf.txt').read().split('\n') if l.strip() and not l.startswith('#')]
for l in new:
    if l.count('|') < 2:
        raise SystemExit('bad stage line: ' + l[:80])
    hit = [w for w in GATE_WORDS if w in l.split('|', 2)[2]]
    if hit:
        raise SystemExit('stage ' + name_of(l) + ' carries gate words ' + str(hit) + ': move that work into a script file')
if sorted(name_of(l) for l in new) != sorted(ALL):
    raise SystemExit('stage_lines_q36pf.txt does not hold exactly ' + str(ALL))
by = {name_of(l): l for l in new}
stage_lines = [l for l in cur if not l.startswith('#')]
have = set(name_of(l) for l in stage_lines)
if mode == 'confirm' and 'q36pfmake' not in have:
    raise SystemExit('q36pfmake is not in stages.txt: queue --mode screen first (the confirm stages need the build)')
todo = [n for n in GROUPS[mode] if n not in have]
if not todo:
    print('already')
    raise SystemExit
pos = opt('--pos', 'end')
exp = opt('--expect-last')
if pos == 'end' and exp is not None:
    if not stage_lines or name_of(stage_lines[-1]) != exp:
        raise SystemExit('the last stage is %s, not %s: not inserting' % (name_of(stage_lines[-1]) if stage_lines else '(none)', exp))
ins = [by[n] for n in todo]
out = []
if pos == 'first':
    done = False
    for l in cur:
        if not done and not l.startswith('#'):
            out.extend(ins); done = True
        out.append(l)
elif pos == 'end':
    out = list(cur) + ins
elif pos.startswith('after:') or pos.startswith('before:'):
    kind, anchor = pos.split(':', 1)
    if anchor not in have:
        raise SystemExit('anchor stage ' + anchor + ' is not in stages.txt')
    for l in cur:
        if kind == 'before' and not l.startswith('#') and name_of(l) == anchor:
            out.extend(ins)
        out.append(l)
        if kind == 'after' and not l.startswith('#') and name_of(l) == anchor:
            out.extend(ins)
else:
    raise SystemExit('bad --pos ' + pos)
names = [name_of(l) if not l.startswith('#') else '#' for l in out]
if '--dry-run' in args:
    for n in todo:
        i = names.index(n)
        print('would add %-18s after %-14s before %s' % (n, names[i - 1] if i else '(start)', names[i + 1] if i + 1 < len(names) else '(end)'))
    for n in todo:
        print(by[n][:220] + ('...' if len(by[n]) > 220 else ''))
    raise SystemExit
print('backup', backup(src))
save(out)
print('added', todo)
