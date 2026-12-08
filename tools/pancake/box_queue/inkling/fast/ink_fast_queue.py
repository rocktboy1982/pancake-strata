# ink_fast_queue.py - runs ON THE BOX (python3).  Appends the stages of the GFX11_FAST decomposition package (inkfastbuild, inkfastunpark, inkfastscreen, inkfastkl, inkfastpark) after the REAL last line of $D/stages.txt.
#   --dry-run          print what would be appended (and the lint result), change nothing
#   --undo             remove the lines of exactly these stage names again (markers / results untouched); backup stages.txt.bak-inkfast-undo (first undo only)
#   --sets a,b         subset of build,unpark,screen,kl,park (default all, in that order; 'kl' needs 'screen' queued or done)
#   --kl-arms "..."    put INK_FAST_KL_ARMS="..." in front of the kl stage command (default: the arms the screen report lists as GAIN)
# Same discipline as ink_cmb_queue.py (copied): idempotent, backup stages.txt.bak-inkfast (first run only), atomic replace, existing lines byte for byte, GATE WORD lint (exit 3), missing script check (exit 3).
import os, re, sys

D = os.environ.get('INK_D', '/home/dan/clone-of-d/pancake-box/leads-test')
CH = D + '/inkling/fast/'
ORDER = ['build', 'unpark', 'screen', 'kl', 'park']
SETS = {'build': 'inkfastbuild', 'unpark': 'inkfastunpark', 'screen': 'inkfastscreen', 'kl': 'inkfastkl', 'park': 'inkfastpark'}
ALL = [SETS[s] for s in ORDER]
GATE_WORDS = ['abtest', 'strata', 'ctest', 'ninja', 'cmake', 'clang', 'bench-', 'quality_gate', 'server.py', 'force_check', 'replay_turns', 'build.sh', 'smoke.py']
args = sys.argv[1:]
dry = '--dry-run' in args
undo = '--undo' in args


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default


def name_of(line):
    return line.split('|')[0] if line.strip() and not line.startswith('#') else None


def write_atomic(lines):
    tmp = D + '/stages.txt.tmp-inkfast'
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
    if not os.path.exists(D + '/stages.txt.bak-inkfast-undo'):
        open(D + '/stages.txt.bak-inkfast-undo', 'w', newline='').write('\n'.join(src))
    write_atomic([l for l in src if name_of(l) not in ALL]); print('removed', gone); raise SystemExit

sets = (opt('--sets') or ','.join(ORDER)).split(',')
for s in sets:
    if s not in SETS:
        raise SystemExit('unknown set ' + s)
if 'kl' in sets and 'screen' not in sets and 'inkfastscreen' not in [n for n in names if n]:
    print('refusing: the kl stage needs the screen stage (inkfastscreen) queued or done'); raise SystemExit(3)
want = [SETS[s] for s in ORDER if s in sets]
need = ['ink_fast_stage_lines.txt', 'ink_fast_common.sh', 'ink_fast_arms.sh', 'ink_fast_mk.sh', 'ink_fast_screen.sh', 'ink_fast_kl.sh', 'ink-fast.bundle']
for f in need:
    if not os.path.isfile(CH + f):
        print('refusing: missing ' + CH + f); raise SystemExit(3)
for f in (D + '/inkling/chain2/ink_chain_common.sh', D + '/inkling/chain2/ink_chain_arms.sh', D + '/inkling/chain2/ink_unpark.sh', D + '/inkling/ink_common.sh', D + '/inkling/bench_ink.py',
          D + '/inkling/ink_native_summary.py', D + '/dualmode/dm_ikpark.sh', D + '/q20/hddpark.sh', D + '/inkling/cmb/ink_cmb_unpark.sh', D + '/inkling/all/ink-all-full.bundle', D + '/bin/stock-inkling.bin'):
    if not os.path.isfile(f):
        print('refusing: missing ' + f); raise SystemExit(3)
lines = {}
for l in open(CH + 'ink_fast_stage_lines.txt').read().split('\n'):
    if l.strip() and not l.startswith('#'):
        if l.count('|') < 2:
            raise SystemExit('bad stage line: ' + l)
        l = l.replace('$D', D)
        n = l.split('|')[0]
        if n == 'inkfastkl' and opt('--kl-arms'):
            l = l.replace('|sh ', '|INK_FAST_KL_ARMS="%s" sh ' % opt('--kl-arms'), 1)
        lines[n] = l
bad = [(n, w) for n, l in lines.items() if n in want for w in GATE_WORDS if w in l.split('|', 2)[2]]
if bad:
    print('refusing: gate word in a stage command:', bad); raise SystemExit(3)
missing = [n for n in want if n not in lines]
if missing:
    raise SystemExit('no stage line for ' + str(missing))
have = {n for n in names if n}
add = [lines[n] for n in want if n not in have]
if not add:
    print('already there'); raise SystemExit
last_stage = [n for n in names if n][-1] if any(names) else 'none'
out = list(src)
pos = len(out) - 1 if out and out[-1] == '' else len(out)     # before the trailing '' element = after the last line
out[pos:pos] = add
if dry:
    print('append %d stage(s) at the END of stages.txt (after the current last stage %s; lines %d-%d of %d):' % (len(add), last_stage, pos + 1, pos + len(add), len(out)))
    print('\n'.join(add))
    print('lint: no gate word, every line has name|quiet|command; needed scripts present'); raise SystemExit
if not os.path.exists(D + '/stages.txt.bak-inkfast'):
    open(D + '/stages.txt.bak-inkfast', 'w', newline='').write('\n'.join(src))
write_atomic(out)
print('appended', [l.split('|')[0] for l in add], 'after', last_stage)
