import json
b = json.load(open('bench/specs/530-v0223-cpukern-iq2xs-sctab.json'))
g = json.load(open('bench/specs/531-v0223-cpukern-iq2xs-gupair.json'))
s = json.load(open('bench/specs/534-v0223-cpukern-silu-vexp.json'))
d = dict(b)
d['arms'] = {'base': b['arms']['base'], 'plus-iq2xs-sctab': b['arms']['plus-iq2xs-sctab'],
             'plus-iq2xs-gupair': g['arms']['plus-iq2xs-gupair'], 'plus-silu-vexp': s['arms']['plus-silu-vexp']}
d['proof'] = {}
for x in (b, g, s):
    for k, v in x.get('proof', {}).items(): d['proof'][k] = v
d['cases'] = ['edit', 'longdec32k']
d['lossy'] = True
d['note'] = '[cpk1: the CPU-kernel arms of specs 530, 531 and 534 in ONE screen (one base): sctab, gupair, silu-vexp (lossy-small)] ' + b.get('note', '')
json.dump(d, open('bench/specs/cpk1-iq-kernels.json', 'w'), indent=1)
print('cpk1 spec', list(d['arms']))
