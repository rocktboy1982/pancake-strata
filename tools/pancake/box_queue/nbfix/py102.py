# py102.py: run a python script with ROCm 10.0 -> 10.2 for quality_gate.py WITHOUT changing the worktree:
# (1) the in-source LD_LIBRARY_PATH="/opt/rocm/core-10.0/lib" (2 places) is rewritten in memory;
# (2) the engine config json that force_check.py reads has lib_dirs=['/opt/rocm/core-10.0/lib'] (from the base preset) and
#     force_check PREPENDS lib_dirs to LD_LIBRARY_PATH: score() and fill() first rewrite that file's lib_dirs to core-10.2.
# Pass-through for every other script.
import os, sys, runpy

NL = chr(10)
sc = sys.argv[1]
sys.argv = sys.argv[1:]
if os.path.basename(sc) == "quality_gate.py":
    src = open(sc, encoding="utf-8").read()
    n = src.count("/opt/rocm/core-10.0/lib")
    helper = NL.join([
        "def _fix102(p):",
        "    import json as _j",
        "    c = _j.load(open(p))",
        "    if isinstance(c, dict) and c.get('lib_dirs'):",
        "        c['lib_dirs'] = [d.replace('/opt/rocm/core-10.0', '/opt/rocm/core-10.2') for d in c['lib_dirs']]",
        "        _j.dump(c, open(p, 'w'), indent=1)",
        "        sys.stderr.write('py102: lib_dirs fixed ' + p + chr(10))",
        "    if isinstance(c, dict):",
        "        e = c.get('env') or {}",
        "        t = e.get('STRATA_HIPBLASLT_TUNING')",
        "        if t and '100401' in t:",
        "            e['STRATA_HIPBLASLT_TUNING'] = '/home/dan/clone-of-d/pancake-box/leads-test/build-pos27-102/tuning/gfx1100-hipblaslt-100500.txt'",
        "            c['env'] = e",
        "            _j.dump(c, open(p, 'w'), indent=1)",
        "            sys.stderr.write('py102: tuning table of ' + p + ' -> 100500 (10.2)' + chr(10))",
        "",
    ])
    src = src.replace("/opt/rocm/core-10.0/lib", "/opt/rocm/core-10.2/lib")
    a = "def score(cfg_path, set_path, tsv):" + NL
    b = "def fill(st, cfg_path, out):" + NL
    assert a in src and b in src, "quality_gate.py layout changed"
    src = src.replace(a, a + "    _fix102(cfg_path)" + NL).replace(b, b + "    _fix102(cfg_path)" + NL)
    src = helper + NL + src
    sys.stderr.write("py102: %s: %d x core-10.0 -> core-10.2 in memory; lib_dirs fix injected%s" % (sc, n, NL))
    sys.path.insert(0, os.path.dirname(os.path.abspath(sc)))
    exec(compile(src, sc, "exec"), {"__name__": "__main__", "__file__": sc, "__builtins__": __builtins__})
else:
    runpy.run_path(sc, run_name="__main__")
