#!/usr/bin/env python3
"""decode_timing_table.py ENGINE.log [...]: pairs every 'strata decode timing: N windows ...' line with the 'strata serve: prompt N tokens' line that follows it
(one request) and prints per request the ms per window split: GPU-reach wait, per-layer host (CPU experts, plan, actq, jobs), stage, draft, adapt wait,
tokens per window, and CPU experts per layer-window.  Mean per request class (short < 100 prompt tokens, edit < 8K, longdec32k, longdec64k) at the end."""
import re, sys, statistics as S
TIM = re.compile(r'decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = adapt wait ([\d.]+) \+ verify ([\d.]+) \(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+) \[plan ([\d.]+) actq ([\d.]+) jobs ([\d.]+) CPU ([\d.]+)\] \+ stage ([\d.]+)\) \+ commit/emit ([\d.]+) \+ draft ([\d.]+)')
EXP = re.compile(r'CPU experts ([\d.]+) \(([\d.]+) entries\)')
PRM = re.compile(r'strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read')
def cls(n): return 'short' if n < 100 else 'edit' if n < 8000 else 'longdec32k' if n < 40000 else 'longdec64k'
rows = []
for fn in sys.argv[1:]:
    cur = None
    for l in open(fn, errors='replace'):
        m = TIM.search(l)
        if m:
            e = EXP.search(l); cur = [float(x) for x in m.groups()] + [float(e.group(1)) if e else 0.0]
            continue
        p = PRM.search(l)
        if p and cur:
            rows.append((fn.split('/')[-1], cls(int(p.group(1))), int(p.group(1)), cur)); cur = None
cols = ['windows','avgT','tok/win','ms/win','adaptwait','verify','GPUreach','host','plan','actq','jobs','CPUexp','stage','commit','draft','CPUexp/layer-win']
print('file\tclass\tprompt\t' + '\t'.join(cols))
for f, c, n, v in rows: print('%s\t%s\t%d\t%s' % (f, c, n, '\t'.join('%.2f' % x for x in v)))
print('\nmean per class (all given logs): ms/window split')
for c in ('short', 'edit', 'longdec32k', 'longdec64k'):
    r = [v for _, k, _, v in rows if k == c]
    if not r: continue
    m = [S.mean(x[i] for x in r) for i in range(len(cols))]
    print('%-11s n=%d  ms/win %.1f = GPU-reach wait %.1f (%.0f%%) + per-layer host %.1f (%.0f%%; CPU experts %.1f, plan+actq+jobs %.1f) + stage %.1f + adapt wait %.1f + draft %.1f; tok/win %.2f; CPU-expert rows per layer-window %.2f' % (
        c, len(r), m[3], m[6], 100 * m[6] / m[3], m[7], 100 * m[7] / m[3], m[11], m[8] + m[9] + m[10], m[12], m[4], m[14], m[2], m[15]))
