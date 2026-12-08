import json, copy
b = json.load(open('bench/specs/535b-v0223-cpukern-ecap-lower-gate.json'))
a = b['arms']
g = dict(b)
plain = {k: v for k, v in a['base'].items() if k != 'env'}
def strip(arm):
    x = copy.deepcopy(arm)
    if 'env' in x: x['env'] = {k: v for k, v in x['env'].items() if k != 'STRATA_DECODE_TIMING'}
    return x
g['arms'] = {'plain': plain,
             'plus-ecap0-from5': strip(a['plus-ecap0-from5']),
             'plus-mtp-lookup12-ecap0-from9': strip(a['plus-mtp-lookup12-ecap0-from9'])}
g['cases'] = ['short', 'edit']
g.pop('proof', None)
g['note'] = '[535g quality gate (token forcing): plain scored twice, then plus-ecap0-from5 (STRATA_VERIFY_ECAP=0, MIN_ROWS 5, DFlash 2 default) and plus-mtp-lookup12-ecap0-from9 (drafting mtp, --lookup-max-t 12, ECAP gate 9), the exact arms of s535b; guarded by state/qg535.go. The ECAP + deferral combination needs the defer build (deleted for disk space) and is gated separately] ' + b.get('note', '')
json.dump(g, open('bench/specs/535g-v0223-ecap-exactness-gate.json', 'w'), indent=1)
print('535g', {k: (v.get('args'), v.get('env'), v.get('drafting')) for k, v in g['arms'].items()})
