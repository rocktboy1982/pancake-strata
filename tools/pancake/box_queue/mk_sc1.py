import json, copy
b = json.load(open('bench/specs/535b-v0223-cpukern-ecap-lower-gate.json'))
a = b['arms']
t = {'STRATA_DECODE_TIMING': '1'}
ecap = {k: v for k, v in a['plus-ecap0-from5']['env'].items()}
d = dict(b)
d['arms'] = {'base': {'env': dict(t)},
             'plus-ecap0-from5': {'env': dict(ecap)},
             'plus-defer': {'env': dict(t, STRATA_VERIFY_DEFER_CPU='1')},
             'plus-ecap0-from5-defer': {'env': dict(ecap, STRATA_VERIFY_DEFER_CPU='1')}}
d['cases'] = ['edit', 'longdec32k', 'short']
d['lossy'] = True
d['proof'] = {'plus-ecap0-from5': [r'STRATA_VERIFY_ECAP=0 \(changes the output\)'],
              'plus-defer': [r'STRATA_VERIFY_DEFER_CPU=1 \(changes the output\)', r'capturing the \d+-token window .*, deferred'],
              'plus-ecap0-from5-defer': [r'STRATA_VERIFY_ECAP=0 \(changes the output\)', r'STRATA_VERIFY_DEFER_CPU=1 \(changes the output\)', r'capturing the \d+-token window .*, deferred']}
d['note'] = '[sc1 (PC session 2026-12-01): ECAP (gate 5) and the expert deferral alone and together on the DEV build (origin/dev a4fb0b1b6); check the engine log for both lines and for a refusal "without deferral (reason)"] ' + b.get('note', '')
json.dump(d, open('bench/specs/sc1-v0223-ecap-defer-combo.json', 'w'), indent=1)
print('sc1', list(d['arms']))
