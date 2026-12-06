import json, copy
d = json.load(open('bench/specs/700-v0223-defer-cpu-screen.json'))
e = json.load(open('bench/specs/702-v0223-defer-top-fold.json'))
t = {'STRATA_DECODE_TIMING': '1'}
c = dict(d)
c['arms'] = {'base': {'env': dict(t)},
             'plus-defer': d['arms']['plus-defer'],
             'plus-defer-top2-fold1': e['arms']['plus-defer-top2-fold1'],
             'plus-defer-top2': e['arms']['plus-defer-top2'],
             'base-late': {'env': dict(t)}}
c['cases'] = ['edit', 'longdec32k']
pr = {}
for k in ('plus-defer',): pr[k] = d['proof']['plus-defer']
for k in ('plus-defer-top2-fold1', 'plus-defer-top2'): pr[k] = e['proof'][k]
c['proof'] = pr
c['note'] = '[702c (PC session 2026-12-01): one screen with base, plus-defer (default BELOW 0.1), plus-defer-top2-fold1, plus-defer-top2, base-late; edit and longdec32k; judged on fast-regime rows] ' + d.get('note', '')
json.dump(c, open('bench/specs/702c-v0223-defer-variants.json', 'w'), indent=1)
g = dict(d)
plain = {k: v for k, v in d['arms']['base'].items() if k != 'env'}
g['arms'] = {'plain': plain,
             'plus-defer-top2-fold1': {'env': {'STRATA_VERIFY_DEFER_CPU': '1', 'STRATA_VERIFY_DEFER_CPU_TOP': '2', 'STRATA_VERIFY_DEFER_CPU_FOLD': '1'}},
             'plus-defer-top2': {'env': {'STRATA_VERIFY_DEFER_CPU': '1', 'STRATA_VERIFY_DEFER_CPU_TOP': '2'}}}
g['cases'] = ['short', 'edit']
g.pop('proof', None)
g['note'] = '[702g quality gate (token forcing): plain scored twice, then the two TOP=2 deferral variants; plus-defer default already PASSED in qg700; guarded by state/qg702.go] ' + d.get('note', '')
json.dump(g, open('bench/specs/702g-v0223-defer-top-gate.json', 'w'), indent=1)
print('702c', list(c['arms']), '702g', list(g['arms']))
