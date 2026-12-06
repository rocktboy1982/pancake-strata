#!/usr/bin/env python3
"""q36kv_queue.py : appends the Qwen3.6 K/V-width stages to the box's stages.txt AFTER THE REAL LAST STAGE.  RUNS ON THE BOX (python3).  WRITTEN ONLY, NOT RUN.
  python3 q36kv_queue.py --mode screen --dry-run        print what would be appended and where
  python3 q36kv_queue.py --mode screen                  append the SCREEN stage (kvw-s1: Q4_K_XL, 32K/64K, 3 reps, <= 45 min)
  python3 q36kv_queue.py --mode confirm                 append the CONFIRM / GATE stages (refuses unless kvw-s1 is in stages.txt or results/kvw-s1.rc exists; --no-screen-check overrides)
  python3 q36kv_queue.py --mode all                     screen first, then confirm
  python3 q36kv_queue.py --undo                         remove ONLY the kvw-* lines (refuses when one has a state marker)
  --expect-last NAME   the stage that must be the last non-comment line right now (default tlpark; a kvw-* stage of this script also counts, so confirm can follow screen); refuses otherwise, so a changed queue is never appended to blindly
Backup stages.txt.bak-kvw[.HHMMSS] before every write, atomic os.replace.  Refuses a stage command with a gate word.
Test hook: KVW_QUEUE_D=<dir> runs against another directory (stages.txt + q36kv/ there)."""
import glob, os, sys, time

D = os.environ.get('KVW_QUEUE_D', '/home/dan/clone-of-d/pancake-box/leads-test')
K = D + '/q36kv'
args = sys.argv[1:]
GATE_WORDS = ['abtest', 'strata', 'ctest', 'ninja', 'cmake', 'clang', 'bench-', 'quality_gate', 'server.py', 'force_check', 'replay_turns', 'build.sh', 'smoke.py', 'task_gate']


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


def speed(name, key, spec, soft, quiet=5):
    return '%s|%s|sh %s/kv_speed.sh %s %s %s 200 %d' % (name, quiet, K, name, key, spec, soft)


def gate(name, key, mode, quiet=1):
    return '%s|%s|sh %s/kv_gate.sh %s %s %s' % (name, quiet, K, name, key, mode)


SCREEN = [speed('kvw-s1', 'q4', '1470-q36kv-screen-q4', 2400)]
CONFIRM = [gate('kvw-g-q4', 'q4', 'ang'),                  # quality first: it decides whether the speed numbers matter
           gate('kvw-kl-q4', 'q4', 'kl'),
           speed('kvw-c-q4', 'q4', '1471-q36kv-conf-q4', 3600),
           gate('kvw-g-q6', 'q6', 'ang'),
           gate('kvw-kl-q6', 'q6', 'kl'),
           speed('kvw-c-q6', 'q6', '1472-q36kv-conf-q6', 5400),
           speed('kvw-c-orn', 'orn', '1473-q36kv-conf-orn', 5400),
           gate('kvw-g-orn', 'orn', 'ang')]
NEED = ['q36kv_common.sh', 'kv_speed.sh', 'kv_gate.sh', 'q36kv_gate.py', 'specs/1470-q36kv-screen-q4.json', 'specs/1471-q36kv-conf-q4.json',
        'specs/1472-q36kv-conf-q6.json', 'specs/1473-q36kv-conf-orn.json']
ALL = SCREEN + CONFIRM


def name_of(l):
    return l.split('|')[0]


def save(out):
    open(D + '/stages.txt.tmp', 'w', newline='\n').write('\n'.join(out) + '\n')
    os.replace(D + '/stages.txt.tmp', D + '/stages.txt')


def backup(src, tag=''):
    bak = D + '/stages.txt.bak-kvw' + tag
    if os.path.exists(bak):
        bak += '.' + time.strftime('%H%M%S')
    open(bak, 'w', newline='\n').write('\n'.join(src))
    return bak


for l in ALL:
    hit = [w for w in GATE_WORDS if w in l.split('|', 2)[2]]
    if hit or l.count('|') < 2:
        raise SystemExit('stage %s is bad (gate words %s)' % (name_of(l), hit))
src = open(D + '/stages.txt').read().split('\n')
cur = [l for l in src if l.strip() != '']
have = [name_of(l) for l in cur if not l.startswith('#')]
mode = opt('--mode', '')

if '--undo' in args:
    mine = set(name_of(l) for l in ALL)
    busy = [n for n in mine if glob.glob(D + '/state/' + n + '.*')]
    if busy:
        raise SystemExit('refuse to undo: state markers exist for ' + ', '.join(sorted(busy)))
    out = [l for l in cur if l.startswith('#') or name_of(l) not in mine]
    if len(out) == len(cur):
        print('nothing to undo'); raise SystemExit
    print('backup', backup(src, '-undo')); save(out); print('removed', len(cur) - len(out), 'lines'); raise SystemExit

if mode not in ('screen', 'confirm', 'all'):
    raise SystemExit('give --mode screen|confirm|all (or --undo)')
for f in NEED:
    if not os.path.isfile(K + '/' + f):
        raise SystemExit('missing ' + K + '/' + f)
add = (SCREEN if mode in ('screen', 'all') else []) + (CONFIRM if mode in ('confirm', 'all') else [])
if mode == 'confirm' and '--no-screen-check' not in args:
    if 'kvw-s1' not in have and not os.path.exists(D + '/results/kvw-s1.rc'):
        raise SystemExit('owner rule: screen first. kvw-s1 is neither queued nor has a result: run --mode screen (or pass --no-screen-check)')
add = [l for l in add if name_of(l) not in have]
if not add:
    print('already'); raise SystemExit
real = [n for n in have]
last = real[-1] if real else None
exp = opt('--expect-last', 'tlpark')
if last != exp and last not in set(name_of(l) for l in ALL):
    raise SystemExit('the last stage is %r, not %r: not appending blindly (re-read stages.txt, pass --expect-last NAME)' % (last, exp))
out = cur + add
if '--dry-run' in args:
    print('last stage now: %s (matches --expect-last)' % last)
    for l in add:
        print('would append after %-12s %s' % (last, name_of(l))); last = name_of(l)
        print('   ' + l)
    raise SystemExit
print('backup', backup(src)); save(out); print('added', [name_of(l) for l in add])
