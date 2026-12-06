# ink_q8t_queue.py - runs ON THE BOX (python3).  Appends the stages of the Inkling Q8 trunk / Q8 unembedding package (inkq8build, inkq8unpark, inkq8screen, inkq8kl, inkq8park) after the REAL last line of $D/stages.txt.
#   --expect-last NAME  REQUIRED for an append and for --dry-run (not for --undo): the name of the stage that must be the LAST stage of stages.txt right now.  The PC session cannot know it (the queue is
#                      appended to by other agents): look at it first (python3 -c "..." or tail -3 $D/stages.txt) and pass it.  A different last stage = exit 3, nothing written.
#   --dry-run          print what would be appended (and the lint result), change nothing
#   --undo             remove the lines of exactly these stage names again (markers / results untouched); backup stages.txt.bak-inkq8-undo (first undo only)
#   --sets a,b         subset of build,unpark,screen,kl,park (default all, in that order; 'kl' needs 'screen' queued or done)
#   --kl-arms "..."    put INK_Q8T_KL_ARMS="..." in front of the kl stage command (default: the arms the screen report lists as GAIN)
#   --http-arms "..."  put INK_Q8T_HTTP_ARMS="..." in front of the screen stage command (default: the GAIN arms of the plain phase; "all" = every non-NOOP q8 arm)
# Same discipline as ink_fast_queue.py / ink_cmb_queue.py: idempotent, backup stages.txt.bak-inkq8 (first append only), atomic replace (temp file + os.replace), existing lines byte for byte, GATE WORD lint (exit 3),
# missing script check (exit 3).
import os, sys

D = os.environ.get('INK_D', '/home/dan/clone-of-d/pancake-box/leads-test')
CH = D + '/inkling/q8t/'
ORDER = ['build', 'unpark', 'screen', 'kl', 'park']
SETS = {'build': 'inkq8build', 'unpark': 'inkq8unpark', 'screen': 'inkq8screen', 'kl': 'inkq8kl', 'park': 'inkq8park'}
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
    tmp = D + '/stages.txt.tmp-inkq8'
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
    if not os.path.exists(D + '/stages.txt.bak-inkq8-undo'):
        open(D + '/stages.txt.bak-inkq8-undo', 'w', newline='').write('\n'.join(src))
    write_atomic([l for l in src if name_of(l) not in ALL]); print('removed', gone); raise SystemExit

expect = opt('--expect-last')
if not expect:
    print('refusing: --expect-last NAME is required (the stage that is the last one of stages.txt now; it is not known to the PC session)'); raise SystemExit(3)
real_last = [n for n in names if n][-1] if any(names) else 'none'
if real_last != expect:
    print('refusing: the last stage of stages.txt is %r, not the expected %r: look again and pass the real one' % (real_last, expect)); raise SystemExit(3)
sets = (opt('--sets') or ','.join(ORDER)).split(',')
for s in sets:
    if s not in SETS:
        raise SystemExit('unknown set ' + s)
if 'kl' in sets and 'screen' not in sets and 'inkq8screen' not in [n for n in names if n]:
    print('refusing: the kl stage needs the screen stage (inkq8screen) queued or done'); raise SystemExit(3)
want = [SETS[s] for s in ORDER if s in sets]
need = ['ink_q8t_stage_lines.txt', 'ink_q8t_common.sh', 'ink_q8t_arms.sh', 'ink_q8t_mk.sh', 'ink_q8t_screen.sh', 'ink_q8t_kl.sh', 'ink_q8t_parse.py', 'ink_q8t_report.py', 'ink_q8t_prof.py', 'ink-q8.bundle']
for f in need:
    if not os.path.isfile(CH + f):
        print('refusing: missing ' + CH + f); raise SystemExit(3)
for f in (D + '/inkling/chain2/ink_chain_common.sh', D + '/inkling/chain2/ink_chain_arms.sh', D + '/inkling/chain2/ink_unpark.sh', D + '/inkling/ink_common.sh', D + '/inkling/bench_ink.py',
          D + '/inkling/ink_native_summary.py', D + '/dualmode/dm_ikpark.sh', D + '/q20/hddpark.sh', D + '/inkling/cmb/ink_cmb_unpark.sh', D + '/inkling/cmb/ink_cmb_common.sh', D + '/inkling/cmb/ink_cmb_arms.sh',
          D + '/inkling/cmb/ink_cmb_summary.py', D + '/inkling/all/ink-all-full.bundle', D + '/bin/stock-inkling.bin'):
    if not os.path.isfile(f):
        print('refusing: missing ' + f); raise SystemExit(3)
lines = {}
for l in open(CH + 'ink_q8t_stage_lines.txt').read().split('\n'):
    if l.strip() and not l.startswith('#'):
        if l.count('|') < 2:
            raise SystemExit('bad stage line: ' + l)
        l = l.replace('$D', D)
        n = l.split('|')[0]
        if n == 'inkq8kl' and opt('--kl-arms'):
            l = l.replace('|sh ', '|INK_Q8T_KL_ARMS="%s" sh ' % opt('--kl-arms'), 1)
        if n == 'inkq8screen' and opt('--http-arms'):
            l = l.replace('|sh ', '|INK_Q8T_HTTP_ARMS="%s" sh ' % opt('--http-arms'), 1)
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
out = list(src)
pos = len(out) - 1 if out and out[-1] == '' else len(out)     # before the trailing '' element = after the last line
out[pos:pos] = add
if dry:
    print('append %d stage(s) at the END of stages.txt (after the current last stage %s = the expected one; lines %d-%d of %d):' % (len(add), real_last, pos + 1, pos + len(add), len(out)))
    print('\n'.join(add))
    print('lint: no gate word, every line has name|quiet|command; needed scripts present'); raise SystemExit
if not os.path.exists(D + '/stages.txt.bak-inkq8'):
    open(D + '/stages.txt.bak-inkq8', 'w', newline='').write('\n'.join(src))
write_atomic(out)
print('appended', [l.split('|')[0] for l in add], 'after', real_last)
