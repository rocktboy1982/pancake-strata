import os, datetime
D = '/home/dan/clone-of-d/pancake-box/leads-test'
p = D + '/stages.txt'
L = open(p).read().splitlines()
by = {}
for l in L:
    n = l.split('|')[0]
    if n and not n.startswith('#'):
        by[n] = l
done = set(f.rsplit('.', 1)[0] for f in os.listdir(D + '/state'))
ED = '. %s/env-dev.sh' % D
new = {
    'devbuild': 'devbuild|1|sh %s/devbuild.sh > %s/results/devbuild.stdout 2>&1' % (D, D),
    'devctest': 'devctest|1|sh %s/devctest.sh > %s/results/devctest.stdout 2>&1; true' % (D, D),
    'sc1': 'sc1|1|%s && python3 %s/mk_sc1.py && screen sc1 sc1-v0223-ecap-defer-combo' % (ED, D),
    's753': 's753|1|%s && replay s753 753-v0223-ple-early-followups-replay --arms base,plus-ple-early,plus-ple-early-cache-1g' % ED,
    's753b': 's753b|1|%s && screen1 s753b 753b-v0223-ple-early-cold-prefill short,long32k plus-ple-early,plus-ple-early-cache-1g' % ED,
    's610': 's610|1|%s && screen1 s610 610-v0223-prefill-restore-bundle short,long64k,long100k plus-restore-2' % ED,
    'pfsync': 'pfsync|1|cd %s/wt && git fetch -q ../pf.bundle origin/port/v0223-prefill:refs/heads/port/v0223-prefill1 && ([ -d %s/pfwt ] || git worktree add -q ../pfwt port/v0223-prefill1)' % (D, D),
    'gpuprof': 'gpuprof|10|%s && EXE=%s/build-dev/strata sh %s/pfwt/tools/pancake/box_chains/gpu-profile-cleanexit.v1.sh > %s/results/gpuprof.stdout 2>&1; true' % (ED, D, D, D),
    's950': 's950|1|%s && screen1 s950 950-v0223-ktune-topk short,long64k plus-ktune-topk' % ED,
    's951': 's951|1|%s && screen1 s951 951-v0223-ktune-scores-multi edit,longdec32k plus-ktune-scores' % ED,
    'cpk1': 'cpk1|1|%s && python3 %s/cpk1gen.py && screen cpk1 cpk1-iq-kernels' % (ED, D),
    's537': 's537|1|%s && screen1 s537 537-v0223-cpukern-adapt-kmiss edit,longdec32k plus-kmiss-2-4' % ED,
}
core = [('devbuild', 8), ('devctest', 15), ('sc1', 14), ('s753', 14), ('s753b', 9), ('s610', 12), ('pfsync', 1), ('gpuprof', 15), ('s950', 8), ('s951', 7),
        ('cpk1', 13), ('s537', 7), ('x22', 5), ('x16build', 5), ('x16test', 1), ('s504', 7), ('s500', 6), ('s500proof', 1), ('r501f', 8)]
tail = [('s750', 12), ('c5build', 4), ('c5ctest', 1), ('s522', 7), ('s512', 9), ('parbuild', 4), ('s900', 8), ('s901', 9), ('s800', 6), ('utilsample', 10),
        ('hostprobe', 4), ('pabuild', 1), ('commkit', 4), ('bwbuild', 5), ('bwd', 3), ('bwi', 6), ('bwp', 8), ('msgckpt', 30), ('r402c', 15), ('c4build', 4),
        ('s506c', 12), ('s506cproof', 1), ('s506cpar', 2), ('tune100', 30), ('s615', 12)]
drop = set(['pipbuild2', 'pfbuild', 'pfctest', 'hipchk', 'ktbuild', 'ktparity', 'cpbuild', 'cpctest', 's960'])
first = None
for i, l in enumerate(L):
    n = l.split('|')[0]
    if n and not n.startswith('#') and n not in done:
        first = i
        break
head = L[:first]
front = [n for n in ('qg535', 'tg535') if n in by and n not in done]
park = []
seen = False
for l in L:
    if l.startswith('# PARKED'):
        seen = True
        continue
    if seen and l and not l.startswith('#'):
        park.append(l)
out = list(head)
used = set()
for n in front:
    out.append(by[n])
    used.add(n)
for n, m in core:
    if n in done or n in drop:
        continue
    out.append(new.get(n) or by[n])
    used.add(n)
out.append('# FINAL (dev build + final comparison): the coordinator inserts the final comparison stages here')
out.append('# TAIL (runs after FINAL, only if time remains)')
for n, m in tail:
    if n in done:
        continue
    out.append(by[n])
    used.add(n)
out.append('# PARKED until first results (owner order: finish in hours; nothing deleted)')
for l in park:
    n = l.split('|')[0]
    if n not in used and n not in done and n not in drop:
        out.append(l)
open(p + '.new', 'w').write('\n'.join(out) + '\n')
os.replace(p + '.new', p)
start = datetime.datetime.now() + datetime.timedelta(minutes=24)
cum = 0
txt = []
for n, m in core + [('FINAL', 0)] + tail:
    cum += m
    txt.append('%-12s %3d min  ETA %s' % (n, m, (start + datetime.timedelta(minutes=cum)).strftime('%H:%M')))
open(D + '/results/replan3-table.txt', 'w').write('\n'.join(txt) + '\n')
print('\n'.join(txt[:24]))
print('missing', [n for n, m in core + tail if n not in by and n not in new])
