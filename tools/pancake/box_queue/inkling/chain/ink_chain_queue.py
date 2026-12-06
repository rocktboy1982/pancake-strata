# ink_chain_queue.py - runs ON THE BOX (python3) by the coordinator.  Inserts the Inkling chain v2 stages into $D/stages.txt.
#   default: sets core,bench,http, inserted as one block directly BEFORE the stage inkpark (it moves the SQ-10 pack, the vision file and the drafter to the HDD and replaces them by symlinks:
#            every Inkling stage that follows would read the pack from the HDD), falling back to before q20ret.  --before NAME overrides the anchor, --after NAME inserts after that stage instead.
#   --sets a,b      subset of core,bench,http,gate (gate is never in the default)
#   --dry-run       print what would be inserted and where, change nothing
#   --undo          remove the chain stage lines again (their .done / .failed markers are NOT touched)
# Idempotent (a stage name that is already in stages.txt is not added), backup $D/stages.txt.bak-inkchain (first run only; undo: .bak-inkchain-undo), atomic replace (temp file + os.replace).
# Refuses (exit 3) when the anchor stage is missing or already has a .done / .failed marker in $D/state (the waiter would never reach the block), when a needed file is missing, or when a stage name has no 2 '|'.
import os, sys

D = os.environ.get('INK_D', '/home/dan/clone-of-d/pancake-box/leads-test')
CH = D + '/inkling/chain/'
SETS = {
    'core': ['p24restore', 'inkbuildall', 'inkparityall', 'inktraceall', 'inkmallall'],
    'bench': ['inkbenchall', 'inkp1triage'],
    'http': ['inkhttpall'],
    'gate': ['inkgateall'],
}
ALL = [n for s in ('core', 'bench', 'http', 'gate') for n in SETS[s]]
args = sys.argv[1:]
dry = '--dry-run' in args
undo = '--undo' in args


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default


sets = (opt('--sets') or 'core,bench,http').split(',')
for s in sets:
    if s not in SETS:
        raise SystemExit('unknown set ' + s)
want = [n for s in ('core', 'bench', 'http', 'gate') if s in sets for n in SETS[s]]


def name_of(line):
    return line.split('|')[0] if line.strip() and not line.startswith('#') else None


def write_atomic(lines):
    tmp = D + '/stages.txt.tmp-inkchain'
    with open(tmp, 'w') as f:
        f.write('\n'.join(l for l in lines if l.strip() != '') + '\n')
    os.replace(tmp, D + '/stages.txt')


src = open(D + '/stages.txt').read().split('\n')
names = [name_of(l) for l in src]
if undo:
    gone = [n for n in names if n in ALL]
    if not gone:
        print('nothing to undo'); raise SystemExit
    if dry:
        print('would remove', gone); raise SystemExit
    if not os.path.exists(D + '/stages.txt.bak-inkchain-undo'):
        open(D + '/stages.txt.bak-inkchain-undo', 'w').write('\n'.join(src))
    write_atomic([l for l in src if name_of(l) not in ALL]); print('removed', gone); raise SystemExit

need = ['ink_chain_stage_lines.txt', 'ink_chain_common.sh', 'ink_chain_arms.sh', 'ink_buildall.sh', 'ink_p24_restore.sh', 'ink_chain_parity.sh', 'ink_chain_bench.sh',
        'ink_chain_http.sh', 'ink_chain_trace.sh', 'ink_chain_mall.sh', 'ink_route_trace.py', 'ink_mall_probe.hip.cpp']
if 'gate' in sets:
    need += ['ink_chain_gate.sh', 'ink_cap_gate.py']
for f in need:
    if not os.path.isfile(CH + f):
        raise SystemExit('missing ' + CH + f)
if not os.path.isfile(D + '/inkling/all/ink-all-full.bundle'):
    raise SystemExit('missing ' + D + '/inkling/all/ink-all-full.bundle')
for f in ('ink_common.sh', 'ink_native_summary.py', 'bench_ink.py'):
    if not os.path.isfile(D + '/inkling/' + f):
        raise SystemExit('missing baseline file ' + D + '/inkling/' + f)
lines = {}
for l in open(CH + 'ink_chain_stage_lines.txt').read().split('\n'):
    if l.strip() and not l.startswith('#'):
        if l.count('|') < 2:
            raise SystemExit('bad stage line: ' + l)
        lines[l.split('|')[0]] = l.replace('$D', D)
have = {n for n in names if n}
add = [lines[n] for n in want if n not in have]
if not add:
    print('already there'); raise SystemExit
anchor_mode = 'before'
anchor = opt('--before')
if opt('--after'):
    anchor, anchor_mode = opt('--after'), 'after'
if not anchor:
    for cand in ('inkpark', 'q20ret'):
        if cand in names:
            anchor = cand; break
if anchor not in names:
    print('refusing: anchor stage %s is not in stages.txt' % anchor); raise SystemExit(3)
for suf in ('done', 'failed'):
    if anchor_mode == 'before' and os.path.exists('%s/state/%s.%s' % (D, anchor, suf)):
        print('refusing: anchor %s already has a .%s marker (the block would never run)' % (anchor, suf)); raise SystemExit(3)
i = names.index(anchor) + (1 if anchor_mode == 'after' else 0)
out = src[:i] + add + src[i:]
if dry:
    print('insert %d stages %s %s (line %d):' % (len(add), anchor_mode, anchor, i + 1)); print('\n'.join(add)); raise SystemExit
if not os.path.exists(D + '/stages.txt.bak-inkchain'):
    open(D + '/stages.txt.bak-inkchain', 'w').write('\n'.join(src))
write_atomic(out)
print('added', [l.split('|')[0] for l in add], anchor_mode, anchor)
