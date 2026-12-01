#!/usr/bin/env python3
"""start_corr.py STDOUT [...]: per engine start: pack load rate (STARTLOAD) with the STARTDIAG fields (gap, prev run, cached, nvme temp, compact_stall delta)
and the foreign-CPU kcompactd0 share of the rep row that follows; then the Pearson correlation of the load rate with each, and the slow (<0.6 GiB/s) share."""
import re, sys, statistics as S
rows = []
for fn in sys.argv[1:]:
    diag = None
    for l in open(fn, errors='replace'):
        if l.startswith('STARTDIAG'):
            diag = dict(re.findall(r'(\w+)=(\S+)', l)); continue
        m = re.match(r'STARTLOAD (\S+) loaded [\d.]+ GiB at ([\d.]+) GiB/s', l)
        if m and diag is not None:
            rows.append({'file': fn.split('/')[-1], 'time': m.group(1), 'rate': float(m.group(2)), 'diag': diag, 'kc': None}); diag = None; continue
        m = re.match(r'rep \d+ (\S+)\s.*foreign CPU (\d+)% (\[.*?\])', l)
        if m and rows and rows[-1]['kc'] is None:
            k = re.search(r"\('kcompactd0', (\d+)\)", m.group(3)); rows[-1]['kc'] = int(k.group(1)) if k else 0; rows[-1]['fc'] = int(m.group(2))
def num(r, k):
    try: return float(r['diag'][k])
    except Exception: return None
fields = ['gap_s', 'prev_run_s', 'cached_kb', 'memavail_kb', 'nvme_temp_c', 'compact_stall_d']
print('starts', len(rows))
print('file time rate | ' + ' '.join(fields) + ' | kcompactd0% foreign%')
for r in rows:
    print('%-12s %s %.2f | %s | %s %s' % (r['file'], r['time'][-8:], r['rate'], ' '.join(str(num(r, k)) for k in fields), r['kc'], r.get('fc')))
def corr(vals):
    x = [a for a, b in vals if a is not None and b is not None]; y = [b for a, b in vals if a is not None and b is not None]
    if len(x) < 5: return None, len(x)
    mx, my = S.mean(x), S.mean(y); sx = sum((a - mx) ** 2 for a in x) ** .5; sy = sum((b - my) ** 2 for b in y) ** .5
    return (sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx * sy else None), len(x)
for k in fields:
    print('%-16s pearson %s n=%d' % ((k,) + corr([(r['rate'], num(r, k)) for r in rows])))
print('%-16s pearson %s n=%d' % (('kcompactd0%',) + corr([(r['rate'], r['kc']) for r in rows])))
print('slow (<0.6): %d of %d' % (sum(r['rate'] < 0.6 for r in rows), len(rows)))
