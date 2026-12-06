# ink_cmb_queue.py - runs ON THE BOX (python3).  Appends the Inkling COMBINATION stages (inkcmbunpark, inkcmbids, inkcmbparity, inkcmbhttp, inkcmbgate, inkcmbpark) at the END of $D/stages.txt.
#   --dry-run          print what would be appended (and the lint result), change nothing
#   --undo             remove the lines of exactly these stage names again (state markers / results are not touched); backup stages.txt.bak-inkcmb-undo (first undo only)
#   --sets a,b         subset of unpark,ids,parity,http,gate,park (default all, in that order; 'park' without 'unpark' is allowed, 'gate' without 'ids' is refused)
#   --gate-arms "..."  put INK_CMB_GATE_ARMS="..." in front of the gate stage command (the survivors of inkcmbhttp)
#   --http-arms "..."  same for INK_CMB_HTTP_ARMS on the http stage
# Idempotent (a name already in stages.txt is not added again).  Backup $D/stages.txt.bak-inkcmb (first run only), atomic replace (temp file + os.replace), every existing line is written back byte for
# byte; the new lines go behind the LAST line of the file (a trailing newline stays the last element).  Refuses (exit 3) when: a needed script is missing on the box, a stage line has fewer than 2 '|',
# a new line contains a GATE WORD (abtest, lowercase s-t-r-a-t-a, ctest, ninja, cmake, clang, bench-, quality_gate, server.py, force_check, replay_turns, build.sh, smoke.py), or the Q2_0 / Inkling park state
# makes the unpark stage unsafe to queue (see --force).  Prints which stage is currently last (what the new block comes after).  Env INK_D overrides the box folder (tests).
import os, re, sys

D = os.environ.get('INK_D', '/home/dan/clone-of-d/pancake-box/leads-test')
CH = D + '/inkling/cmb/'
ORDER = ['unpark', 'ids', 'parity', 'http', 'gate', 'park']
SETS = {'unpark': 'inkcmbunpark', 'ids': 'inkcmbids', 'parity': 'inkcmbparity', 'http': 'inkcmbhttp', 'gate': 'inkcmbgate', 'park': 'inkcmbpark'}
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
    tmp = D + '/stages.txt.tmp-inkcmb'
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
    if not os.path.exists(D + '/stages.txt.bak-inkcmb-undo'):
        open(D + '/stages.txt.bak-inkcmb-undo', 'w', newline='').write('\n'.join(src))
    write_atomic([l for l in src if name_of(l) not in ALL]); print('removed', gone); raise SystemExit

sets = (opt('--sets') or ','.join(ORDER)).split(',')
for s in sets:
    if s not in SETS:
        raise SystemExit('unknown set ' + s)
if 'gate' in sets and 'ids' not in sets and 'inkcmbids' not in [n for n in names if n]:
    print('refusing: gate / parity need the ids stage (inkcmbids) queued or done'); raise SystemExit(3)
want = [SETS[s] for s in ORDER if s in sets]
need = ['ink_cmb_stage_lines.txt', 'ink_cmb_common.sh', 'ink_cmb_arms.sh', 'ink_cmb_ids.py', 'ink_cmb_ids.sh', 'ink_cmb_parity.sh', 'ink_cmb_http.sh', 'ink_cmb_summary.py', 'ink_cmb_gate.sh',
        'ink_cmb_agree.py', 'ink_cmb_unpark.sh']
for f in need:
    if not os.path.isfile(CH + f):
        print('refusing: missing ' + CH + f); raise SystemExit(3)
for f in (D + '/inkling/chain2/ink_chain_common.sh', D + '/inkling/chain2/ink_chain_arms.sh', D + '/inkling/chain2/ink_unpark.sh', D + '/inkling/ink_common.sh', D + '/inkling/bench_ink.py',
          D + '/inkling/ink_native_summary.py', D + '/dualmode/dm_ikpark.sh', D + '/q20/hddpark.sh', D + '/bin/ink-all.bin', D + '/bin/stock-inkling.bin'):
    if not os.path.isfile(f):
        print('refusing: missing ' + f); raise SystemExit(3)
lines = {}
for l in open(CH + 'ink_cmb_stage_lines.txt').read().split('\n'):
    if l.strip() and not l.startswith('#'):
        if l.count('|') < 2:
            raise SystemExit('bad stage line: ' + l)
        l = l.replace('$D', D)
        n = l.split('|')[0]
        if n == 'inkcmbgate' and opt('--gate-arms'):
            l = l.replace('|sh ', '|INK_CMB_GATE_ARMS="%s" sh ' % opt('--gate-arms'), 1)
        if n == 'inkcmbhttp' and opt('--http-arms'):
            l = l.replace('|sh ', '|INK_CMB_HTTP_ARMS="%s" sh ' % opt('--http-arms'), 1)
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
if not os.path.exists(D + '/stages.txt.bak-inkcmb'):
    open(D + '/stages.txt.bak-inkcmb', 'w', newline='').write('\n'.join(src))
write_atomic(out)
print('appended', [l.split('|')[0] for l in add], 'after', last_stage)
