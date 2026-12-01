#!/usr/bin/env python3
"""pack_rate_table.py OUT.tsv STDOUT [STDOUT ...]: one row per engine start of abtest confirm/screen stdout files: pack load rate
(STARTLOAD GiB/s, PREFETCH GiB/s) against the start's cold prompt rates (mean of its passes and the first pass alone '_p_pass1', tok/s) and its decode rates; then the
Pearson and Spearman correlation of the load rate with each prompt rate and decode rate over all starts.  Starts are paired with 'rep'
rows in order (STARTLOAD / PREFETCH / rep rows come once per engine start; a slow start that was redone keeps its row)."""
import re, sys, statistics as S

def pearson(x, y):
    mx, my = S.mean(x), S.mean(y)
    sx = sum((a - mx) ** 2 for a in x) ** .5
    sy = sum((b - my) ** 2 for b in y) ** .5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float('nan')

def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r

def parse(fn):
    txt = open(fn, encoding='utf-8', errors='replace').read().replace('\r', '')
    loads = [float(m.group(1)) for m in re.finditer(r'^STARTLOAD .*? at ([\d.]+) GiB/s', txt, re.M)]
    pref = [float(m.group(1)) for m in re.finditer(r'^PREFETCH .*? \(([\d.]+) GiB/s', txt, re.M)]
    rows = []
    for m in re.finditer(r'^rep (\d+) (\S+)\s+(.*?)(?:\s+foreign CPU|$)', txt, re.M):
        if m.group(2).endswith(':'): continue
        toks = m.group(3).split(); d = {}; i = 0
        while i + 1 < len(toks):
            c, v = toks[i], toks[i + 1]
            if '/' in v:
                dec, pr = v.split('/'); d.setdefault(c + '_dec', []).append(float(dec)); d.setdefault(c + '_p', []).append(float(pr.rstrip('p')))
                i += 3 if i + 2 < len(toks) and toks[i + 2].endswith('t') else 2
            else:
                try: d.setdefault(c + '_dec', []).append(float(v))
                except ValueError: break
                i += 2
        for c in [k for k in list(d) if k.endswith('_p')]: d[c[:-2] + '_p_pass1'] = d[c][:1]
        rows.append((m.group(2), d))
    n = min(len(loads), len(pref), len(rows))
    if not (len(loads) == len(pref) == len(rows)): print('NOTE %s: %d STARTLOAD, %d PREFETCH, %d rep rows: first %d paired' % (fn, len(loads), len(pref), len(rows), n), file=sys.stderr)
    return [(fn.split('/')[-1], rows[k][0], loads[k], pref[k], rows[k][1]) for k in range(n)]

def main():
    out, files = sys.argv[1], sys.argv[2:]
    rec = [r for f in files for r in parse(f)]
    cols = sorted({k for r in rec for k in r[4]})
    with open(out, 'w') as f:
        f.write('file\tarm\tload_GiBps\tprefetch_GiBps\t' + '\t'.join(cols) + '\n')
        for fn, arm, ld, pf, d in rec:
            f.write('%s\t%s\t%.2f\t%.2f\t%s\n' % (fn, arm, ld, pf, '\t'.join('%.1f' % S.mean(d[c]) if c in d else '' for c in cols)))
    print('%d starts' % len(rec))
    for c in cols:
        x = [r[2] for r in rec if c in r[4]]; y = [S.mean(r[4][c]) for r in rec if c in r[4]]
        if len(x) < 4: continue
        print('%-14s n=%2d  pearson %+.2f  spearman %+.2f   (rate %.2f..%.2f GiB/s; %s %.0f..%.0f)' % (c, len(x), pearson(x, y), pearson(ranks(x), ranks(y)), min(x), max(x), c, min(y), max(y)))

main()
