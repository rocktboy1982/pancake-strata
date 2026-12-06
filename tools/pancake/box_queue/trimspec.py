#!/usr/bin/env python3
"""trimspec.py IN.json OUT.json CASES(comma) [DROP(comma) | +KEEP(comma)]: faster screening copy.
  default: cases limited, base-m<N> arms dropped (base, warmup, base-late kept), proof of dropped arms removed;
  4th arg 'a,b': also drop arms a, b;  4th arg '+a,b': keep ONLY base and the arms a, b (no warmup, no base-late, no base-m)"""
import json, re, sys
d = json.load(open(sys.argv[1]))
cases = sys.argv[3].split(',')
d['cases'] = cases
arg = sys.argv[4] if len(sys.argv) > 4 else ''
if arg.startswith('+'):
    keep = {'base'} | set(x for x in arg[1:].split(',') if x)
    d['arms'] = {k: v for k, v in d['arms'].items() if k in keep}
    what = 'arms base + %s' % arg[1:]
else:
    drop = set(x for x in arg.split(',') if x)
    d['arms'] = {k: v for k, v in d['arms'].items() if not re.fullmatch(r'base-m\d+', k) and k not in drop}
    what = 'base-m arms dropped'
import os
if os.environ.get('SPEC_EXE'):
    for v in d['arms'].values():
        if isinstance(v.get('exe'), str) and '/leads-test/build-' in v['exe']: v['exe'] = os.environ['SPEC_EXE']
if isinstance(d.get('proof'), dict):
    d['proof'] = {k: v for k, v in d['proof'].items() if k in d['arms']}
if isinstance(d.get('predict'), list):
    d['predict'] = [p for p in d['predict'] if p.get('arm') in d['arms']]
d['note'] = '[SCREEN TRIM (owner, finish in hours): cases %s, %s] ' % (','.join(cases), what) + d.get('note', '')
json.dump(d, open(sys.argv[2], 'w'), indent=1)
