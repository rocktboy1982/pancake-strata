import json, copy
d = json.load(open('bench/specs/538-v0223-cpukern-adapt-overlap.json'))
a = d['arms']
d['arms'] = {'base': a['base'], 'plus-adapt-overlap': a['plus-adapt-overlap'], 'base-late': copy.deepcopy(a['base']), 'plus-adapt-overlap-b': copy.deepcopy(a['plus-adapt-overlap'])}
d['cases'] = ['edit', 'longdec32k']
d['proof'] = {k: d['proof']['plus-adapt-overlap'] for k in ('plus-adapt-overlap', 'plus-adapt-overlap-b')}
d['note'] = '[538c CONFIRM (PC session 2026-12-01): s538 gave plus-adapt-overlap edit +13.5% but the late base was -17.5% (order effect, MUDDY); arms in the order base, plus, base(late), plus (A-B-A-B) so drift shows inside the confirm; cases edit, longdec32k] ' + d.get('note', '')
json.dump(d, open('bench/specs/538c-v0223-cpukern-adapt-overlap-abab.json', 'w'), indent=1)
print('538c', list(d['arms']))
