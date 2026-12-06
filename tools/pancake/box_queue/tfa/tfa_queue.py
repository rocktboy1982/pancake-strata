#!/usr/bin/env python3
"""tfa_queue.py : idempotent insertion of the transfer-program (phase A) stages into the box's stages.txt.  RUNS ON THE BOX (python3).  NOT RUN.
  python3 tfa_queue.py --dry-run                 print where each stage would go and why, change nothing
  python3 tfa_queue.py                           insert all blocks (backup stages.txt.bak-tfa[-HHMMSS], atomic os.replace)
  python3 tfa_queue.py --only b1,dl,b2,gates     only these blocks (default: b1,dl,b2; the guarded gates are added only on request)
  python3 tfa_queue.py --block2-after NAME       anchor of block b2 (AUDIT3 default inkvkbench = the LAST stage of stages.txt = after everything Inkling, delays nothing; inkhttpall2 = end of the chain2 but BEFORE inkdlgguf / inkvkbench;
                                                 inkmallall2 = before the 3 h Inkling bench: transferables first, bench +~2.5 h)
  python3 tfa_queue.py --blocking-dl             downloads as ordinary blocking stages right before their first user (no detached queue; GPU idle ~10-15 min each)
  python3 tfa_queue.py --dl-keys q36q6,ornq4     which downloads (default q36q6,ornq4; q36q8 and ornq6 are optional extras)
  python3 tfa_queue.py --undo                    remove ONLY the tfa-* lines of this script (refuses when one has a state marker); other agents' later changes stay
AUDIT3 2026-12-04 (the queue is past q20r2trace / inkbuildall2 and the Q2_0 shard is parked):
  --b1-after NAME        anchor of block b1 (default q20r2trace: it is DONE and the shard is parked, so use --b1-after dmret, the stage of the Q2_0 window made by box-quant/queue_dm.py --block window)
  --dl-start-before NAME tfa-dl-start goes right before NAME (default inkbuildall2: already done; use dmacc = a timing-insensitive quality stage; the download hashes a 33 GB file on one CPU core)
Blocks: b1 = tfa-a1, tfa-l2, tfa-d1 right AFTER q20r2trace (they need the Q2_0 shard on the nvme: before q20park2)
        dl = tfa-dl-start right BEFORE inkbuildall2 (GPU-idle build) and tfa-dl-wait right BEFORE the first stage that needs a download (tfa-q36q6 / tfa-ornq4; AUDIT3: it used to sit after
             inkparityall2, where a slow download would hold the waiter idle for up to 90 min while the GPU does nothing; here it only costs time if the download is really still running)
        b2 = tfa-q36q4, tfa-q36kv, tfa-l1, tfa-b1, tfa-b2, tfa-c1, tfa-h1, tfa-q36q6, tfa-ornq4 after the b2 anchor
        gates = tfa-b1g-*, tfa-b2g-* at the very END (guarded by state-tfa/<name>.go markers)
Refuses (rc 2): an anchor missing, a needed file missing in $D/tfa, a stage command with a gate word (abtest, strata, ctest, ninja, cmake, clang, bench-, quality_gate, server.py, force_check, replay_turns, build.sh, smoke.py, task_gate).
Test hook: TFA_QUEUE_D=<dir> runs against another directory (stages.txt + tfa/ there)."""
import glob, os, sys, time

D = os.environ.get('TFA_QUEUE_D', '/home/dan/clone-of-d/pancake-box/leads-test')
T = D + '/tfa'
args = sys.argv[1:]
GATE_WORDS = ['abtest', 'strata', 'ctest', 'ninja', 'cmake', 'clang', 'bench-', 'quality_gate', 'server.py', 'force_check', 'replay_turns', 'build.sh', 'smoke.py', 'task_gate']
SCREENP = D + '/mrgwt/bench/results/2026-12-02-arch/screenp.sh'
PRE = 'sh %s/tfa_pre.sh ' % T
CPY = ' && cp %s/specs/%s %s/p24wt/bench/specs/'
SCR = ' && . ' + D + '/env-p24.sh && . ' + SCREENP + ' && screenp %s %s %s'


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


def spec_line(name, quiet, checks, spec, pmin, pre='', export=''):
    cmd = PRE + name + ' ' + checks + (CPY % (T, spec + '.json', D)) + (' && ' + pre if pre else '') + (' && ' + export if export else '') + (SCR % (name, spec, pmin))
    return '%s|%s|%s' % (name, quiet, cmd)


Q20 = 'nvme25 q20real exe:p24'
LINES = {}
LINES['tfa-a1'] = spec_line('tfa-a1', 5, Q20, '1450-tfa-a1-q20-arena-exact', 1000)
LINES['tfa-l2'] = spec_line('tfa-l2', 5, Q20, '1455-tfa-l2-chunk-gdn-q20', 1000)
LINES['tfa-d1'] = ('tfa-d1|5|sh %s/tfa_d1_prep.sh && cp %s/specs/1453-tfa-d1-q20-hipblaslt-selection.json %s/d24wt/bench/specs/ && . %s/env-hl102d.sh && . %s && screenp tfa-d1 1453-tfa-d1-q20-hipblaslt-selection 1000'
                   % (T, T, D, D, SCREENP))
b2chk = 'nvme25 rc0:q20r2make.rc exe:q20'
LINES['tfa-l1'] = spec_line('tfa-l1', 5, 'nvme25 exe:p24', '1454-tfa-l1-chunk-gdn-iq2xs', 1000)
LINES['tfa-c1'] = spec_line('tfa-c1', 5, 'nvme25 exe:p24', '1456-tfa-c1-iq2xs-resident-costguard', 1000, export='export CAP=30G')
LINES['tfa-b1'] = spec_line('tfa-b1', 5, b2chk, '1451-tfa-b1-iq2xs-ecap-vs-wbudget', 1000)
LINES['tfa-b2'] = spec_line('tfa-b2', 5, b2chk, '1452-tfa-b2-iq3s-arena-ecap-vs-wbudget', 1000, export='export CAP=58G')
LINES['tfa-h1'] = 'tfa-h1|5|sh %s/tfa_h1.sh' % T
q36chk = 'nvme25 exe:p24'
LINES['tfa-q36q4'] = ('tfa-q36q4|5|sh %s/tfa_q36prep.sh && cp %s/specs/1460-tfa-q36-base-q4kxl.json %s/p24wt/bench/specs/' % (T, T, D)
                      + ' && . ' + D + '/env-p24.sh && . ' + SCREENP + ' && screenp tfa-q36q4 1460-tfa-q36-base-q4kxl 200')
LINES['tfa-q36kv'] = ('tfa-q36kv|5|sh %s/tfa_q36prep.sh && cp %s/specs/1463-tfa-f1-q36-kv-width.json %s/p24wt/bench/specs/' % (T, T, D)
                      + ' && . ' + D + '/env-p24.sh && . ' + SCREENP + ' && screenp tfa-q36kv 1463-tfa-f1-q36-kv-width 200')
LINES['tfa-q36q6'] = spec_line('tfa-q36q6', 5, q36chk + ' hddlink:qwen36-UD-Q6_K_XL', '1461-tfa-q36-base-q6kxl', 200, pre='sh %s/tfa_q36prep.sh' % T)
LINES['tfa-ornq4'] = spec_line('tfa-ornq4', 5, q36chk + ' hddlink:ornith-Q4_K_M', '1462-tfa-ornith-base-q4km', 200, pre='sh %s/tfa_q36prep.sh' % T)
for num, arms in ((1451, 'ecap0,wb15'), (1452, 'ecap0,wb15')):
    for kind in ('qg', 'tg', 'tgh'):
        nm = 'tfa-gate-%s-%d' % (kind, num)       # the same name tfa_gate.sh uses for its go marker: state-tfa/<name>.go
        LINES[nm] = '%s|1|sh %s/tfa_gate.sh %s %d %s' % (nm, T, kind, num, arms)

dl_keys = opt('--dl-keys', 'q36q6,ornq4').split(',')
NEEDFILES = ['tfa_common.sh', 'tfa_pre.sh', 'tfa_q36prep.sh', 'tfa_d1_prep.sh', 'tfa_dl.sh', 'tfa_dl_start.sh', 'tfa_dl_wait.sh', 'tfa_h1.sh', 'tfa_gate.sh', 'tfa_gatespec.py',
             'qwen36-ud-q4_k_xl-q36-box.json'] + ['specs/' + n for n in (
                 '1450-tfa-a1-q20-arena-exact.json', '1451-tfa-b1-iq2xs-ecap-vs-wbudget.json', '1452-tfa-b2-iq3s-arena-ecap-vs-wbudget.json',
                 '1453-tfa-d1-q20-hipblaslt-selection.json', '1454-tfa-l1-chunk-gdn-iq2xs.json', '1455-tfa-l2-chunk-gdn-q20.json', '1456-tfa-c1-iq2xs-resident-costguard.json', '1463-tfa-f1-q36-kv-width.json', '1460-tfa-q36-base-q4kxl.json', '1461-tfa-q36-base-q6kxl.json', '1462-tfa-ornith-base-q4km.json')]


def name_of(l):
    return l.split('|')[0]


def save(out):
    open(D + '/stages.txt.tmp', 'w').write('\n'.join(out) + '\n')
    os.replace(D + '/stages.txt.tmp', D + '/stages.txt')


def backup(src, tag=''):
    bak = D + '/stages.txt.bak-tfa' + tag
    if os.path.exists(bak):
        bak += '.' + time.strftime('%H%M%S')
    open(bak, 'w').write('\n'.join(src))
    return bak


src = open(D + '/stages.txt').read().split('\n')
cur = [l for l in src if l.strip() != '']
ALLNAMES = set(LINES) | {'tfa-dl-start', 'tfa-dl-wait'} | set('tfa-dl-' + k for k in ('q36q6', 'q36q8', 'ornq4', 'ornq6'))

if '--undo' in args:
    busy = [n for n in ALLNAMES if glob.glob(D + '/state/' + n + '.*')]
    if busy:
        raise SystemExit('refuse to undo: state markers exist for ' + ', '.join(sorted(busy)))
    out = [l for l in cur if l.startswith('#') or name_of(l) not in ALLNAMES]
    if len(out) == len(cur):
        print('nothing to undo'); raise SystemExit
    print('backup', backup(src, '-undo')); save(out); print('removed', len(cur) - len(out), 'lines'); raise SystemExit

blocks = opt('--only', 'b1,dl,b2').split(',')      # gates only on request: --only gates (they wait for owner go markers)
b2after = opt('--block2-after', 'inkvkbench')
blocking = '--blocking-dl' in args
for f in NEEDFILES:
    if not os.path.isfile(T + '/' + f):
        raise SystemExit('missing ' + T + '/' + f)
dl_start = 'tfa-dl-start|1|sh %s/tfa_dl_start.sh %s' % (T, ' '.join(dl_keys))
dl_wait = 'tfa-dl-wait|1|sh %s/tfa_dl_wait.sh %s' % (T, ' '.join(dl_keys))
for k in dl_keys:
    LINES['tfa-dl-' + k] = 'tfa-dl-%s|1|sh %s/tfa_dl.sh %s' % (k, T, k)
LINES['tfa-dl-start'] = dl_start
LINES['tfa-dl-wait'] = dl_wait
for n, l in LINES.items():
    if l.count('|') < 2:
        raise SystemExit('bad stage line ' + n)
    hit = [w for w in GATE_WORDS if w in l.split('|', 2)[2]]
    if hit:
        raise SystemExit('stage %s carries gate words %s: move the work into a script file' % (n, hit))
have = set(name_of(l) for l in cur if not l.startswith('#'))


def anchor(n):
    if n not in have:
        raise SystemExit('anchor stage %s is not in stages.txt: not inserting (decide the place by hand)' % n)


after, before, tail = {}, {}, []
if 'b1' in blocks:
    b1a = opt('--b1-after', 'q20r2trace'); anchor(b1a); after.setdefault(b1a, []).extend(['tfa-a1', 'tfa-l2', 'tfa-d1'])
if 'dl' in blocks and not blocking:
    dsa = opt('--dl-start-before', 'inkbuildall2'); anchor(dsa)
    before.setdefault(dsa, []).append('tfa-dl-start')       # tfa-dl-wait is put into the b2 sequence below (before the first consumer)
if 'b2' in blocks:
    anchor(b2after)
    seq = ['tfa-q36q4', 'tfa-q36kv', 'tfa-l1', 'tfa-b1', 'tfa-b2', 'tfa-c1', 'tfa-h1']
    waited = False
    for n in ['tfa-q36q6', 'tfa-ornq4']:
        key = {'tfa-q36q6': 'q36q6', 'tfa-ornq4': 'ornq4'}[n]
        if key in dl_keys:
            if blocking:
                seq.append('tfa-dl-' + key)
            elif 'dl' in blocks and not waited:
                seq.append('tfa-dl-wait'); waited = True      # AUDIT3: the wait sits right before its first consumer
            seq.append(n)
    after.setdefault(b2after, []).extend(seq)
if 'gates' in blocks:
    tail = [n for n in LINES if n.startswith('tfa-gate-')]
out = []
added = []
for l in cur:
    n = None if l.startswith('#') else name_of(l)
    for b in before.get(n, []):
        if b not in have:
            out.append(LINES[b]); added.append(b)
    out.append(l)
    for a in after.get(n, []):
        if a not in have:
            out.append(LINES[a]); added.append(a)
for t in tail:
    if t not in have:
        out.append(LINES[t]); added.append(t)
if not added:
    print('already'); raise SystemExit
if '--dry-run' in args:
    names = [None if l.startswith('#') else name_of(l) for l in out]
    for n in added:
        i = names.index(n)
        print('would add %-14s after %-14s before %s' % (n, names[i - 1], names[i + 1] if i + 1 < len(names) else '(end)'))
    for n in added:
        print('   ' + LINES[n][:230] + ('...' if len(LINES[n]) > 230 else ''))
    raise SystemExit
print('backup', backup(src)); save(out); print('added', added)
