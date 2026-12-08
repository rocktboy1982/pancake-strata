import json, copy
d = json.load(open('bench/specs/700-v0223-defer-cpu-screen.json'))
a = d['arms']
c = dict(d)
c['arms'] = {'base': a['base'], 'plus-defer': a['plus-defer'], 'base-late': copy.deepcopy(a['base']), 'plus-defer-b': copy.deepcopy(a['plus-defer'])}
c['cases'] = ['edit', 'longdec32k']
c['proof'] = {k: d['proof']['plus-defer'] for k in ('plus-defer', 'plus-defer-b')}
c['note'] = '[700c CONFIRM A-B-A-B (PC session 2026-12-01): s700 gave plus-defer edit +11.1% / longdec32k +11.0% against a drifting base; order base, plus, base, plus] ' + d.get('note', '')
json.dump(c, open('bench/specs/700c-v0223-defer-abab.json', 'w'), indent=1)
g = dict(d)
plain = {k: v for k, v in a['base'].items() if k != 'env'}
ov_args = {'--adapt-every': '1'}
g['arms'] = {'plain': plain,
             'plus-defer': {'env': {'STRATA_VERIFY_DEFER_CPU': '1'}},
             'plus-adapt-overlap': {'args': ov_args, 'env': {'STRATA_ADAPT_OVERLAP': '1'}},
             'plus-defer-and-overlap': {'args': ov_args, 'env': {'STRATA_VERIFY_DEFER_CPU': '1', 'STRATA_ADAPT_OVERLAP': '1'}}}
g['cases'] = ['short', 'edit']
g.pop('proof', None)
g['note'] = ('[700g quality gate (token forcing): plain scored twice, then plus-defer, plus-adapt-overlap (as spec 538: --adapt-every 1 + STRATA_ADAPT_OVERLAP=1; note the preset already has --adapt-swaps 32) '
             'and plus-defer-and-overlap (both: the likely final combination); stage guarded by state/qg700.go] ') + d.get('note', '')
json.dump(g, open('bench/specs/700g-v0223-defer-exactness-gate.json', 'w'), indent=1)
print('700c', list(c['arms']), '700g', list(g['arms']))
