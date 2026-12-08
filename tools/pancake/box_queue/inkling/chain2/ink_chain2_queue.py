# ink_chain2_queue.py - runs ON THE BOX (python3).  Inserts the repaired Inkling chain stages (names with suffix 2) into $D/stages.txt directly AFTER the stage q20r2trace (before the tail inkdlgguf, inkvkbench).
#   --dry-run     print what would be inserted and where, change nothing
#   --undo        remove the lines of these stage names again (their state markers are not touched)
#   --with-q20park  also insert q20park2 (Q2_0 shard back to the HDD) before inkunpark: OWNER DECISION, needed so that inkunpark can keep the 25 GiB floor
#   --sets a,b    subset of park,unpark,core,bench,http (default unpark,core,bench,http; park only through --with-q20park)
#   --after NAME  other anchor (default q20r2trace);  --force-anchor  skip the check that the anchor line runs q20build/q20r2trace.sh
# Idempotent (a name already in stages.txt is not added again).  Backup $D/stages.txt.bak-inkchain2 (first run only; undo: .bak-inkchain2-undo), atomic replace (temp file + os.replace); every other line is
# written back byte for byte (no blank-line clean-up).  Refuses (exit 3) when the anchor is missing / not the expected stage, or a needed file is missing, or a stage line has no 2 '|'.
# Env INK_D overrides the box folder (tests).
import os, sys

D = os.environ.get('INK_D', '/home/dan/clone-of-d/pancake-box/leads-test')
CH = D + '/inkling/chain2/'
SETS = {
    'park': ['q20park2'],
    'unpark': ['inkunpark'],
    'core': ['inkbuildall2', 'inkparityall2', 'inktraceall2', 'inkmallall2'],
    'bench': ['inkbenchall2', 'inkp1triage2'],
    'http': ['inkhttpall2'],
}
ORDER = ('park', 'unpark', 'core', 'bench', 'http')
ALL = [n for s in ORDER for n in SETS[s]]
args = sys.argv[1:]
dry = '--dry-run' in args
undo = '--undo' in args


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default


sets = (opt('--sets') or 'unpark,core,bench,http').split(',')
if '--with-q20park' in args and 'park' not in sets:
    sets = ['park'] + sets
for s in sets:
    if s not in SETS:
        raise SystemExit('unknown set ' + s)
want = [n for s in ORDER if s in sets for n in SETS[s]]


def name_of(line):
    return line.split('|')[0] if line.strip() and not line.startswith('#') else None


def write_atomic(lines):
    tmp = D + '/stages.txt.tmp-inkchain2'
    with open(tmp, 'w', newline='') as f:
        f.write('\n'.join(lines))
    os.replace(tmp, D + '/stages.txt')


src = open(D + '/stages.txt', newline='').read().split('\n')   # a trailing newline gives a last '' element: kept
names = [name_of(l) for l in src]
if undo:
    gone = [n for n in names if n in ALL]
    if not gone:
        print('nothing to undo'); raise SystemExit
    if dry:
        print('would remove', gone); raise SystemExit
    if not os.path.exists(D + '/stages.txt.bak-inkchain2-undo'):
        open(D + '/stages.txt.bak-inkchain2-undo', 'w', newline='').write('\n'.join(src))
    write_atomic([l for l in src if name_of(l) not in ALL]); print('removed', gone); raise SystemExit

anchor = opt('--after') or 'q20r2trace'
if anchor not in names:
    print('refusing: anchor stage %s is not in stages.txt' % anchor); raise SystemExit(3)
ai = names.index(anchor)
if anchor == 'q20r2trace' and 'q20build/q20r2trace.sh' not in src[ai] and '--force-anchor' not in args:
    print('refusing: the line of stage q20r2trace does not run q20build/q20r2trace.sh: %s' % src[ai][:200]); raise SystemExit(3)
need = ['ink_chain2_stage_lines.txt', 'ink_chain_common.sh', 'ink_chain_arms.sh', 'ink_buildall.sh', 'ink_chain_parity.sh', 'ink_chain_bench.sh', 'ink_chain_http.sh',
        'ink_chain_trace.sh', 'ink_chain_mall.sh', 'ink_route_trace.py', 'ink_mall_probe.hip.cpp', 'ink_unpark.sh']
for f in need:
    if not os.path.isfile(CH + f):
        raise SystemExit('missing ' + CH + f)
for f in (D + '/inkling/all/ink-all-full.bundle', D + '/inkling/ink_common.sh', D + '/inkling/ink_native_summary.py', D + '/inkling/bench_ink.py', D + '/q20/hddpark.sh'):
    if not os.path.isfile(f):
        raise SystemExit('missing ' + f)
lines = {}
for l in open(CH + 'ink_chain2_stage_lines.txt').read().split('\n'):
    if l.strip() and not l.startswith('#'):
        if l.count('|') < 2:
            raise SystemExit('bad stage line: ' + l)
        lines[l.split('|')[0]] = l.replace('$D', D)
missing = [n for n in want if n not in lines]
if missing:
    raise SystemExit('no stage line for ' + str(missing))
have = {n for n in names if n}
add_names = [n for n in want if n not in have]
add = [lines[n] for n in add_names]
if not add:
    print('already there'); raise SystemExit
# each new line goes behind the last of OUR lines that comes earlier in ALL (or behind the anchor): the order park, unpark, core, bench, http holds after a partial earlier insert too
out = list(src)
pos_first = None
for n in add_names:
    rank = ALL.index(n)
    last = None
    for k, l in enumerate(out):
        nm = name_of(l)
        if nm == anchor and last is None:
            last = k
        if nm in ALL and ALL.index(nm) < rank:
            last = k
    out.insert(last + 1, lines[n])
    if pos_first is None:
        pos_first = last + 1
i = pos_first
if dry:
    print('insert %d stage(s) after %s (first new line is line %d of %d):' % (len(add), anchor, i + 1, len(out))); print('\n'.join(add))
    print('stage after the last inserted line: %s' % ([name_of(l) for l in out[i + len(add):] if name_of(l)] or ['none'])[0]); raise SystemExit
if not os.path.exists(D + '/stages.txt.bak-inkchain2'):
    open(D + '/stages.txt.bak-inkchain2', 'w', newline='').write('\n'.join(src))
write_atomic(out)
print('added', [l.split('|')[0] for l in add], 'after', anchor)
