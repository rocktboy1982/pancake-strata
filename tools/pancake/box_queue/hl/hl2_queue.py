#!/usr/bin/env python3
# hl2_queue.py - runs ON THE BOX (python3) by the coordinator.  NOT RUN (PC session 2026-12-03).  Inserts GROUP 3 of the hipBLASLt program (hlallmake, hlhealth, hlnk-tune, hlnk-run,
# hltune-a, hltune-b: builds + T2/T3/T4 verification of branch hipb-all) into $D/stages.txt.  Sibling of hl_queue.py (groups 1 and 2); never touches a line it did not add.
# Default anchor: right AFTER 'hlreport' (the end of group 1 = the T1 measurements first, these builds next).  If group 2 (hlh2h, hlwarm, hlqg) is already queued after hlreport, group 3 lands
# BEFORE it; use --after hlqg to put group 3 behind group 2.
#   python3 hl2_queue.py                 insert after 'hlreport'
#   python3 hl2_queue.py --after NAME    anchor = after the stage NAME (e.g. --after hlqg); refuses when NAME is not in stages.txt
#   python3 hl2_queue.py --dry-run       print the resulting order, change nothing
#   python3 hl2_queue.py --undo          remove exactly the stage names of hl_stage_lines_g3.txt (backup first)
# Idempotent (a second run says 'already inserted'); backup stages.txt.bak-hl2-<time> before every write; tmp file + os.replace (the waiter never sees a half file).
# Files that must exist in $D/hl/ (checked first, not for --undo): see NEED.  Environment HL2_D overrides the base dir (PC tests only).
import os, sys, time
D = os.environ.get('HL2_D', '/home/dan/clone-of-d/pancake-box/leads-test')
ST = D + '/stages.txt'
NEED = ['hlallmake.sh', 'hl_health.sh', 'hl_health.py', 'hl_nk_tune.sh', 'nk_tables.py', '1172-hl-nk-v3-name-key.json', 'hl_stage_lines_g3.txt']
DEFAULT_ANCHOR = 'hlreport'
NAMES = ['hlallmake', 'hlhealth', 'hlnk-tune', 'hlnk-run', 'hltune-a', 'hltune-b']
args = sys.argv[1:]
def opt(n):
    return args[args.index(n) + 1] if n in args and args.index(n) + 1 < len(args) else None
dry = '--dry-run' in args
after = opt('--after') or DEFAULT_ANCHOR
def name(l): return l.split('|')[0].strip()
def stage_lines(l): return [x for x in l if x.strip() and not x.startswith('#')]
p = D + '/hl/hl_stage_lines_g3.txt'
g3 = stage_lines(open(p).read().split('\n')) if os.path.isfile(p) else []
all_names = [name(l) for l in g3] or NAMES
if not os.path.isfile(ST): raise SystemExit('no %s' % ST)
src = open(ST).read().split('\n')
if '--undo' in args:
    out = [l for l in src if name(l) not in all_names or l.startswith('#')]
    print('removing', [name(l) for l in src if name(l) in all_names and not l.startswith('#')])
else:
    miss = [f for f in NEED if not os.path.isfile(D + '/hl/' + f)]
    if miss: raise SystemExit('missing in %s/hl: %s' % (D, miss))
    if not os.path.isfile(D + '/hipb-all.bundle'): raise SystemExit('missing %s/hipb-all.bundle (stage hlallmake fetches it)' % D)
    if [name(l) for l in g3] != NAMES: raise SystemExit('hl_stage_lines_g3.txt has %s, expected %s' % ([name(l) for l in g3], NAMES))
    out = list(src)
    present = [n for n in NAMES if any(name(l) == n for l in out if not l.startswith('#'))]
    if present:
        print('already inserted:', present)
        if len(present) != len(NAMES): raise SystemExit('group 3 is only partly in stages.txt (%s): run --undo first, then again' % present)
    else:
        idx = [i for i, l in enumerate(out) if not l.startswith('#') and name(l) == after]
        if not idx: raise SystemExit("anchor '%s' not found in stages.txt: refusing (try --after hlqg, --after hlreport or --after iq3async2)" % after)
        pos = idx[0] + 1
        out = out[:pos] + g3 + out[pos:]
res = [name(l) for l in out if l.strip() and not l.startswith('#')]
print('order:', res)
if out == src: print('no change'); raise SystemExit(0)
if dry: raise SystemExit(0)
open(ST + '.bak-hl2-' + time.strftime('%Y%m%d-%H%M%S'), 'w').write('\n'.join(src))
open(ST + '.tmp-hl2', 'w').write('\n'.join(l for i, l in enumerate(out) if not (l == '' and i == len(out) - 1)) + '\n')
os.replace(ST + '.tmp-hl2', ST)
print('done')
