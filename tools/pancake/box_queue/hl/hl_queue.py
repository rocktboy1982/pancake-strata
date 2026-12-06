# hl_queue.py - runs ON THE BOX (python3) by the coordinator.  NOT RUN (PC session 2026-12-03).  Owner order 2026-12-03: the hipBLASLt stages go IMMEDIATELY AFTER iq3async2 and BEFORE inkbuild
# (Inkling), Q2_0 (q20*) and inktune / inklaunchprobe.  Idempotent; writes a backup first; tmp file + os.replace (the waiter never sees a half file); never touches a line it did not add.
#   python3 hl_queue.py                   group 1 after 'iq3async2' (if iq3async2 is gone: before 'inkbuild'; both gone: refuse), group 2 right after group 1
#   python3 hl_queue.py --dry-run         print the resulting order, change nothing
#   python3 hl_queue.py --group 1|2       only that group (group 2 anchors after the last group-1 stage if present, else after iq3async2, unless --after NAME)
#   python3 hl_queue.py --after NAME      anchor for the chosen group(s) (e.g. --group 2 --after inkbasehttp to defer T10 / T11 / the gate behind the first Inkling stages)
#   python3 hl_queue.py --undo            remove exactly the lines this script adds (all names of both stage-line files); backup again first
# Stage lines come from $D/hl/hl_stage_lines.txt (group 1) and hl_stage_lines_g2.txt (group 2).  Files that must exist in $D/hl/ are checked first.
import os, sys, time
D = '/home/dan/clone-of-d/pancake-box/leads-test'
ST = D + '/stages.txt'
NEED = ['1170-hl-t1-table-vs-heuristic-vs-fallback.json', '1171-hl-t11-first-call-warm.json', 'hl-gate-spec.json', 'hl_h2h.cpp', 'hl_cases_thin.txt', 'hl_cases_rb.txt', 'hl_probe.sh',
        'hl102_make.sh', 'hl_report.sh', 'hl_h2h.sh', 'qg_hl.sh', 'hl_stage_lines.txt', 'hl_stage_lines_g2.txt']
args = sys.argv[1:]
def opt(n):
    return args[args.index(n) + 1] if n in args else None
dry = '--dry-run' in args
group = opt('--group'); after = opt('--after')
def read(f):
    p = D + '/hl/' + f
    return [l for l in open(p).read().split('\n') if l.strip() and not l.startswith('#')] if os.path.isfile(p) else []
g1, g2 = read('hl_stage_lines.txt'), read('hl_stage_lines_g2.txt')
def name(l): return l.split('|')[0].strip()
all_names = [name(l) for l in g1 + g2] or ['hlprobe', 'hlnames100', 'hlnames102', 'hl102make', 'hlscreen', 'hlreport', 'hlh2h', 'hlwarm', 'hlqg']
src = open(ST).read().split('\n')
if '--undo' in args:
    out = [l for l in src if name(l) not in all_names]
    print('removing', [name(l) for l in src if name(l) in all_names])
else:
    miss = [f for f in NEED if not os.path.isfile(D + '/hl/' + f)]
    if miss: raise SystemExit('missing in %s/hl: %s' % (D, miss))
    todo = []
    if group in (None, '1'): todo.append(g1)
    if group in (None, '2'): todo.append(g2)
    out = list(src)
    for lines in todo:
        if any(name(l) == name(lines[0]) for l in out): print('already inserted:', name(lines[0])); continue
        def idx(n):
            r = [i for i, l in enumerate(out) if name(l) == n]
            return r[0] if r else None
        pos = None
        if after:
            i = idx(after)
            pos = None if i is None else i + 1
        elif lines is g2 and idx(name(g1[-1])) is not None:
            pos = idx(name(g1[-1])) + 1
        else:
            for a, plus in (('iq3async2', 1), ('inkbuild', 0)):
                i = idx(a)
                if i is not None: pos = i + plus; break
        if pos is None: raise SystemExit('anchor not found in stages.txt (%s / iq3async2 / inkbuild): refusing' % after)
        out = out[:pos] + lines + out[pos:]
res = [name(l) for l in out if l.strip() and not l.startswith('#')]
print('order:', res)
if out == src: print('no change'); raise SystemExit(0)
if dry: raise SystemExit(0)
open(ST + '.bak-hl-' + time.strftime('%Y%m%d-%H%M%S'), 'w').write('\n'.join(src))
open(ST + '.tmp-hl', 'w').write('\n'.join(l for i, l in enumerate(out) if not (l == '' and i == len(out) - 1)) + '\n')
os.replace(ST + '.tmp-hl', ST)
print('done')
