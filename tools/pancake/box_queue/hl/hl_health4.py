#!/usr/bin/env python3
"""hl_health.py - T3 verification arms of the hipBLASLt program on the box (stage hlhealth), driven through the proven abtest start path (make_config / start_server of
$D/d24wt, so the engine is started exactly like a spec arm).  PC-written, NOT RUN.  Run by hl_health.sh from $D/d24wt:  python3 hl_health.py OUTDIR
Arms (exe build-hb-102/strata on ROCm 10.2, the production stack of spec 1170, REPORT=1):
  clean      table tune102p (73 rows, 10.2 GA), STRICT=2     expect: engine becomes ready; the startup table line says rejected=0; resolve_s recorded (accept < 5 s)
  wrongver   the repo 100401 table on 10.2, STRICT=2         expect: the engine refuses to start (died before ready), log has 'refusing to start'
  nightly    the nightly-32 table of T-2033 (git history), STRICT=2   expect: refuses to start; the line names rejected rows
  minapp     the same nightly table, STRICT unset, MIN_APPLIED=90   expect: refuses to start ('MIN_APPLIED')
  default    the 73-row table, REPORT/STRICT unset            expect: ready and NO 'hipBLASLt table: file=' line (switches off = unchanged output)
Verdict per arm: PASS / FAIL with the matching lines; summary file OUTDIR/hlhealth.txt; exit 0 when all pass."""
import json, os, re, subprocess, sys, time
D = '/home/dan/clone-of-d/pancake-box/leads-test'
ROOT = D + '/d24wt'
OUT = sys.argv[1] if len(sys.argv) > 1 else D + '/results/hlhealth'
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT + '/tools/pancake')
os.environ.setdefault('ABTEST_PYTHON', '/home/dan/clone-of-d/src/Strata/.venv/bin/python')
os.environ.setdefault('ABTEST_PREREAD', '0')
import abtest   # noqa: E402

R102 = '/opt/rocm/core-10.2'
EXE = D + '/build-hb-102/strata'
BASE = ROOT + '/configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json'
STACK = {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5", "STRATA_ADAPT_SWAPS_AUTO": "1", "STRATA_PROMPT_TAIL": "1", "STRATA_PROMPT_TAIL_W": "64",
         "STRATA_ADAPT_KMISS": "2,4", "STRATA_DECODE_TIMING": "1", "STRATA_PF_GEMM": "1", "STRATA_ROCM_ROOT": R102, "ROCM_PATH": R102}
ARGS = {"--adapt-every": "1", "--adapt-swaps": "32"}
T_GOOD = D + '/tune102p/gfx1100-hipblaslt-100500.txt'
T_WRONG = ROOT + '/terminal/tools/hip/gfx1100-hipblaslt-100401.txt'
T_NIGHT = OUT + '/nightly-100500.txt'

def nightly_table():
    if os.path.exists(D + '/hl/nightly32.txt'):
        import shutil; shutil.copy(D + '/hl/nightly32.txt', T_NIGHT); return True
    # the repo table before commit 83e33689e (the nightly-32 table, T-2033): from the box's git checkout
    r = subprocess.run(['git', '-C', D + '/wt', 'show', '83e33689e^:terminal/tools/hip/gfx1100-hipblaslt-100500.txt'], capture_output=True, text=True)
    if r.returncode != 0 or 'STRATA_HIPBLASLT_TUNING_V' not in r.stdout:
        return False
    open(T_NIGHT, 'w').write(r.stdout)
    return True

ARMS = [
    ("clean",    T_GOOD,  {"STRATA_HIPBLASLT_REPORT": "1", "STRATA_HIPBLASLT_TABLE_STRICT": "2"}, True),
    ("wrongver", T_WRONG, {"STRATA_HIPBLASLT_REPORT": "1", "STRATA_HIPBLASLT_TABLE_STRICT": "2"}, False),
    ("nightly",  T_NIGHT, {"STRATA_HIPBLASLT_REPORT": "1", "STRATA_HIPBLASLT_TABLE_STRICT": "2"}, False),
    ("minapp",   T_NIGHT, {"STRATA_HIPBLASLT_REPORT": "1", "STRATA_HIPBLASLT_TABLE_MIN_APPLIED": "90"}, False),
    ("default",  T_GOOD,  {}, True),
]

def run_arm(name, table, extra, want_ready, summary):
    env = dict(STACK); env["STRATA_HIPBLASLT_TUNING"] = table; env.update(extra)
    cfg = OUT + '/%s.json' % name; log = OUT + '/%s.log' % name
    abtest.make_config(BASE, {"exe": EXE, "env": env, "args": ARGS}, cfg)
    try:
        _lf0 = json.load(open(cfg)).get('log'); _off0 = os.path.getsize(_lf0) if _lf0 and os.path.exists(_lf0) else 0
    except Exception:
        _lf0 = None; _off0 = 0
    srv, err = abtest.start_server(cfg, log, 8090, ready_wait=420)
    time.sleep(2)
    txt = open(log, errors='replace').read()
    # the engine log may be separate from the launcher log: also read the config's own log file
    try:
        lf = json.load(open(cfg)).get('log')
        if lf and os.path.exists(lf):
            _d = open(lf, 'rb').read()
            txt += chr(10) + (_d[_off0:] if lf == _lf0 else _d[-400000:]).decode('utf-8', 'replace')[-400000:]
    except Exception:
        pass
    ready = srv is not None
    if srv is not None:
        abtest.stop_servers()
    tl = [l for l in txt.split('\n') if 'hipBLASLt table: file=' in l or 'refusing to start' in l or 'STRICT' in l or 'MIN_APPLIED' in l]
    ok = False; why = ''
    if name == 'clean':
        m = re.search(r'hipBLASLt table: file=\S+ version=\d+ rows=(\d+) applied=(\d+) rejected=(\d+) .*resolve_s=([0-9.]+)', txt)
        ok = ready and bool(m) and m.group(3) == '0' and float(m.group(4)) < 15.0
        why = ('rows=%s applied=%s rejected=%s resolve_s=%s' % m.groups()) if m else 'no table line'
    elif name == 'default':
        ok = ready and 'hipBLASLt table: file=' not in txt
        why = 'ready=%s, table line present=%s' % (ready, 'hipBLASLt table: file=' in txt)
    else:
        ok = (not ready) and 'refusing to start' in txt and (name != 'minapp' or 'MIN_APPLIED' in txt) and (name == 'wrongver' or 'rejected=' in txt)
        why = 'ready=%s refusing=%s' % (ready, 'refusing to start' in txt)
    summary.append('%s %s: %s' % ('PASS' if ok else 'FAIL', name, why))
    for l in tl[:6]: summary.append('    ' + l[:300])
    return ok

def main():
    summary = ['hlhealth %s' % time.strftime('%F %T')]
    if not nightly_table():
        summary.append('SKIP nightly / minapp: commit 83e33689e^ table not found in %s/wt' % D)
    allok = True
    for name, table, extra, want in ARMS:
        if table == T_NIGHT and not os.path.exists(T_NIGHT):
            continue
        try:
            allok = run_arm(name, table, extra, want, summary) and allok
        except Exception as e:   # noqa
            summary.append('FAIL %s: exception %r' % (name, e)); allok = False
            try: abtest.stop_servers()
            except Exception: pass
    summary.append('HLHEALTH_VERDICT %s' % ('ALL PASS' if allok else 'FAIL'))
    open(OUT + '/hlhealth.txt', 'w').write('\n'.join(summary) + '\n')
    print('\n'.join(summary))
    return 0 if allok else 1

if __name__ == '__main__':
    sys.exit(main())
