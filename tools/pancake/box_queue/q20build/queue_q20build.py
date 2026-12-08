# queue_q20build.py - runs ON THE BOX (python3) by the coordinator, NOT RUN.  Inserts the Q2_0 build stages into stages.txt.
#   python3 queue_q20build.py                    q20r2compat2 right after the line q20r2compat; q20r2make, q20kern, q20r2ecap, q20r2trace right after the line q20flags (before inktune)
#   python3 queue_q20build.py --make-before-ret  put q20r2make right BEFORE the line q20ret instead (the build then runs while the disk is still ~63 GB free; q20ret's own floor still applies)
#   python3 queue_q20build.py --dry-run          print the lines that would be added and where, change nothing
#   python3 queue_q20build.py --undo             remove ONLY these five stage lines from the current stages.txt (surgical: other agents' later changes stay);
#                                                refuses when any of the five has a state marker (state/<name>.*)
# Idempotent (a stage whose name is already in stages.txt is skipped; 'already' when nothing is left), backup stages.txt.bak-q20build (a time suffix is added when it exists: never overwritten),
# atomic os.replace.  Refuses (rc 2) when an anchor line is missing, a needed file is missing in $D/q20build/, or a stage command contains a gate word (those only belong inside script files).
# Test hook: Q20BUILD_D=<dir> runs against another directory (used on the PC against a read-only copy of stages.txt).
import glob
import os
import sys
import time

D = os.environ.get('Q20BUILD_D', '/home/dan/clone-of-d/pancake-box/leads-test')
Q = D + '/q20build'
args = sys.argv[1:]
NAMES = ['q20r2make', 'q20kern', 'q20r2ecap', 'q20r2trace', 'q20r2compat2']
NEED = ['stage_lines_q20build.txt', 'q20r2make.sh', 'q20_gguf_venv.sh', 'q20r2_compat2.py', 'q20r2trace.sh', 'q20r2_trace_cfg.py', 'q20r2_conv_trace.py',
        '1302-q20-kernels.json', '1303-q20r2-ecap.json', 'q20-r2.bundle']
GATE_WORDS = ['abtest', 'strata', 'ctest', 'ninja', 'cmake', 'clang', 'bench-', 'quality_gate', 'server.py', 'force_check', 'replay_turns', 'build.sh', 'smoke.py', 'task_gate']


def name_of(line):
    return line.split('|')[0]


def live(lines):
    return [l for l in lines if l.strip() != '']


def save(out):
    open(D + '/stages.txt.tmp', 'w').write('\n'.join(out) + '\n')
    os.replace(D + '/stages.txt.tmp', D + '/stages.txt')


def backup(src, tag=''):
    bak = D + '/stages.txt.bak-q20build' + tag
    if os.path.exists(bak):
        bak += '.' + time.strftime('%H%M%S')
    open(bak, 'w').write('\n'.join(src))
    return bak


src = open(D + '/stages.txt').read().split('\n')
cur = live(src)

if '--undo' in args:
    busy = [n for n in NAMES if glob.glob(D + '/state/' + n + '.*')]
    if busy:
        raise SystemExit('refuse to undo: state markers exist for ' + ', '.join(busy))
    out = [l for l in cur if l.startswith('#') or name_of(l) not in NAMES]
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
new = [l.replace('$D', D) for l in open(Q + '/stage_lines_q20build.txt').read().split('\n') if l.strip() and not l.startswith('#')]
for l in new:
    if l.count('|') < 2:
        raise SystemExit('bad stage line: ' + l[:80])
    cmd = l.split('|', 2)[2]
    hit = [w for w in GATE_WORDS if w in cmd]
    if hit:
        raise SystemExit('stage ' + name_of(l) + ' carries gate words ' + str(hit) + ': move that work into a script file')
if sorted(name_of(l) for l in new) != sorted(NAMES):
    raise SystemExit('stage_lines_q20build.txt does not hold exactly ' + str(NAMES))
by = {name_of(l): l for l in new}
names_now = [name_of(l) for l in cur if not l.startswith('#')]
have = set(names_now)
make_early = '--make-before-ret' in args

def need_anchor(n):
    if n not in have:
        raise SystemExit('anchor stage ' + n + ' is not in stages.txt: not inserting (read stages.txt, decide the place by hand)')

todo = [n for n in NAMES if n not in have]
if not todo:
    print('already')
    raise SystemExit
need_anchor('q20r2compat')
need_anchor('q20flags')
if make_early:
    need_anchor('q20ret')
out = []
for l in cur:
    if make_early and not l.startswith('#') and name_of(l) == 'q20ret' and 'q20r2make' in todo:
        out.append(by['q20r2make'])
    out.append(l)
    if l.startswith('#'):
        continue
    if name_of(l) == 'q20r2compat' and 'q20r2compat2' in todo:
        out.append(by['q20r2compat2'])
    if name_of(l) == 'q20flags':
        for n in ['q20r2make', 'q20kern', 'q20r2ecap', 'q20r2trace']:
            if n in todo and not (n == 'q20r2make' and make_early):
                out.append(by[n])
added = [name_of(l) for l in out if not l.startswith('#') and name_of(l) in todo]
if '--dry-run' in args:
    for n in added:
        i = [name_of(l) if not l.startswith('#') else '#' for l in out].index(n)
        print('would add %-13s after %-12s before %s' % (n, name_of(out[i - 1]), name_of(out[i + 1]) if i + 1 < len(out) else '(end)'))
    for n in added:
        print(by[n][:200] + ('...' if len(by[n]) > 200 else ''))
    raise SystemExit
print('backup', backup(src))
save(out)
print('added', added)
