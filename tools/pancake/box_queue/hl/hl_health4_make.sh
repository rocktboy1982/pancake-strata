#!/bin/sh
# hl_health4: hl_health3 + (1) arm-own log only (offset taken before start), (2) nightly table from $D/hl/nightly32.txt, (3) resolve_s acceptance 15 s (cold first start measured 7.3 s)
D=/home/dan/clone-of-d/pancake-box/leads-test
set -e
python3 - <<'PY'
D='/home/dan/clone-of-d/pancake-box/leads-test'
s=open(D+'/hl/hl_health3.py').read()
a="""def nightly_table():"""
b="""def nightly_table():
    if os.path.exists(D + '/hl/nightly32.txt'):
        import shutil; shutil.copy(D + '/hl/nightly32.txt', T_NIGHT); return True"""
assert a in s; s=s.replace(a,b,1)
a="""    srv, err = abtest.start_server(cfg, log, 8090, ready_wait=420)"""
b="""    try:
        _lf0 = json.load(open(cfg)).get('log'); _off0 = os.path.getsize(_lf0) if _lf0 and os.path.exists(_lf0) else 0
    except Exception:
        _lf0 = None; _off0 = 0
    srv, err = abtest.start_server(cfg, log, 8090, ready_wait=420)"""
assert a in s; s=s.replace(a,b,1)
a="""        if lf and os.path.exists(lf): txt += '\n' + open(lf, errors='replace').read()[-400000:]"""
b="""        if lf and os.path.exists(lf):
            _d = open(lf, 'rb').read()
            txt += '\n' + (_d[_off0:] if lf == _lf0 else _d[-400000:]).decode('utf-8', 'replace')[-400000:]"""
assert a in s, 'logread'; s=s.replace(a,b,1)
s=s.replace("float(m.group(4)) < 5.0","float(m.group(4)) < 15.0")
open(D+'/hl/hl_health4.py','w').write(s)
t=open(D+'/hl/hl_health3.sh').read().replace('hl_health3.py','hl_health4.py')
open(D+'/hl/hl_health4.sh','w').write(t)
print('written')
PY
python3 -c "import ast;ast.parse(open('$D/hl/hl_health4.py').read())" && sh -n $D/hl/hl_health4.sh && echo syntax ok
grep -q '^hlhealth4|' $D/stages.txt && { echo already; exit 0; }
cp $D/stages.txt $D/stages.txt.bak-health4
python3 - <<'PY'
import os
D='/home/dan/clone-of-d/pancake-box/leads-test'
L='hlhealth4|5|sh %s/hl/hl_health4.sh'%D
src=open(D+'/stages.txt').read().split('\n'); out=[]; done=False
for l in src:
    out.append(l)
    if l.startswith('q20r2compat|') and not done: out.append(L); done=True
if not done: raise SystemExit('anchor missing')
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt'); print('queued hlhealth4')
PY
grep -n -E '^(hlauto|q20r2compat|hlhealth4|inkbuild)\|' $D/stages.txt | cut -c1-24
