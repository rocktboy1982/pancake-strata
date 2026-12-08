#!/usr/bin/env python3
"""harn102.py apply|check|undo [--tree DIR]   (stdlib, python3, ON THE BOX).  PC-written 2026-12-05, NOT RUN on the box.
Gives the HARNESS of a worktree the STRATA_ROCM_ROOT support that dev's tools/pancake/abtest.py already has (rocm_root_for_config / apply_rocm_root_to_config, copied VERBATIM from origin/dev-v0227 tools/pancake/abtest.py lines 1249-1296),
so that the positives tree ($D/pos27wt, default) can drive 10.2 runs.  WHY: the harness of origin/positives-v0227 hard-codes LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib in start_server (abtest.py line 1142) and the base presets carry
lib_dirs core-10.0: without the patch every arm would load the 10.0 libraries whatever the stage sources (state log 2026-12-03 16:20, 'hlscreen102 VOID: ROOT CAUSE FOUND').  Test tooling only: no engine / server source is touched;
with STRATA_ROCM_ROOT unset the behaviour is identical to before (core-10.0 default), so a 10.0 run would be unchanged.
TWO patches, each skipped when already present (dev27wt has P1 natively, so only P2 is added there):
  P1 STRATA_ROCM_ROOT support (above).
  P2 STALE TABLE NEUTRALISER: the base preset configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json (and every preset of that family) carries env STRATA_HIPBLASLT_TUNING = <REPO>/terminal/tools/hip/gfx1100-hipblaslt-100401.txt, a table of
     the 10.0 library (key 100401).  On core-10.2 (hipBLASLt 1.5.0 = key 100500) the engine refuses it ('hipBLASLt version mismatch: file=100401 runtime=100500; using hipBLASEx'): the arm would run WITHOUT a table (prompt GEMMs on the
     hipBLASEx fallback, -23..-31% prefill, MOD_PLAN / state log T-2033).  P2: in start_server, when the arm's ROCm root is core-10.2 and cfg env STRATA_HIPBLASLT_TUNING names a table whose key (...-hipblaslt-NNNNNN.txt) is not 100500,
     it is emptied = the engine's packaged route (<exe dir>/tuning/gfx1100-hipblaslt-100500.txt, which the 10.2 builds carry), and one line 'HIPBLASLT_TUNING ... emptied' is printed.  An explicit 100500 table, an empty value, an absent
     file or STRATA_HIPBLASLT_TABLE=off are left alone (those arms mean what they say).  Past valid 10.2 specs (a102p, hlscreen102d) set STRATA_HIPBLASLT_TUNING in every arm for the same reason.
Edits tools/pancake/abtest.py of DIR in two places (anchors must each occur exactly once, else REFUSED, nothing written): the helper block goes in front of `def start_server`, and the env line of start_server becomes dev's three lines.
Backup DIR/tools/pancake/abtest.py.orig-102 (never overwritten); atomic replace; the result must compile and the helper functions are self-tested here.  undo = restore the backup.  Result record: results/nbprep102-harness.txt.
Exit: 0 ok / already patched, 2 refused."""
import hashlib, json, os, shutil, sys, tempfile

BLOCK = 'ROCM_ROOT_DEFAULT = "/opt/rocm/core-10.0"\n\n\ndef rocm_root_dir(environ=None):\n    """The ROCm tree the engine runs against: STRATA_ROCM_ROOT (for the ROCm 10.2 build-vs-build screens, LEADS.md Part T T1; the\n    box keeps /opt/rocm/core-10.0 and /opt/rocm/core-10.2 side by side), else core-10.0.  A trailing slash is dropped; empty = unset."""\n    e = os.environ if environ is None else environ\n    v = (e.get("STRATA_ROCM_ROOT") or "").strip().rstrip("/")\n    return v or ROCM_ROOT_DEFAULT\n\n\ndef rocm_lib_dirs_for(lib_dirs, root):\n    """`lib_dirs` of a preset with every /opt/rocm/<tree>/lib entry pointed at `root`/lib (other entries stay, order stays)."""\n    out = []\n    for d in lib_dirs or []:\n        out.append(root + "/lib" if isinstance(d, str) and d.startswith("/opt/rocm/") and d.rstrip("/").endswith("/lib") else d)\n    return out\n\n\ndef rocm_root_for_config(cfg_path, environ=None):\n    """The ROCm root of one arm: the arm\'s own env key (a spec arm {"env": {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2"}} makes a 10.2 arm\n    beside 10.0 arms in one run), else the process environment, else core-10.0."""\n    try:\n        v = ((json.loads(Path(cfg_path).read_text()).get("env") or {}).get("STRATA_ROCM_ROOT") or "").strip().rstrip("/")\n        if v:\n            return v\n    except (OSError, ValueError, TypeError, AttributeError):\n        pass\n    return rocm_root_dir(environ)\n\n\ndef apply_rocm_root_to_config(cfg_path, root):\n    """The server puts the preset\'s lib_dirs first on the library path (terminal/serve/server.py), so with STRATA_ROCM_ROOT set the\n    arm\'s work-dir config gets the same root.  Nothing is written when the root is the default or the lib_dirs already say it."""\n    if root == ROCM_ROOT_DEFAULT:\n        return False\n    try:\n        cfg = json.loads(Path(cfg_path).read_text())\n        new = rocm_lib_dirs_for(cfg.get("lib_dirs"), root)\n        if new == (cfg.get("lib_dirs") or []):\n            return False\n        cfg["lib_dirs"] = new\n        Path(cfg_path).write_text(json.dumps(cfg, indent=1))\n        print(f"ROCM_ROOT {root} (lib_dirs of the arm config: {new})", flush=True)\n        return True\n    except (OSError, ValueError, TypeError):\n        return False\n'
P2_FUNC = """def neutralise_stale_table(cfg_path, root):
    \"\"\"nb102: on core-10.2 a preset env STRATA_HIPBLASLT_TUNING that names a table of ANOTHER key (-hipblaslt-100401.txt of the v0223 stock preset) can never load (version mismatch, hipBLASEx fallback);
    it is emptied = the engine's packaged route (<exe dir>/tuning/).  Prints one line when it acts.\"\"\"
    if not str(root).rstrip("/").endswith("core-10.2"):
        return False
    try:
        cfg = json.loads(Path(cfg_path).read_text())
        env = cfg.get("env") or {}
        v = env.get("STRATA_HIPBLASLT_TUNING") or ""
        m = re.search(r"-hipblaslt-([0-9]+)[.]txt$", v)
        if m and m.group(1) != "100500":
            env["STRATA_HIPBLASLT_TUNING"] = ""
            cfg["env"] = env
            Path(cfg_path).write_text(json.dumps(cfg, indent=1))
            print(f"HIPBLASLT_TUNING {v} (key {m.group(1)}) cannot load on core-10.2: emptied = packaged table route", flush=True)
            return True
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return False
"""
P2_CALL_OLD = "    apply_rocm_root_to_config(cfg_path, rocm_root)\n"
P2_CALL_NEW = "    apply_rocm_root_to_config(cfg_path, rocm_root)\n    neutralise_stale_table(cfg_path, rocm_root)   # nb102 P2\n"
OLD_ENV = '    env = dict(os.environ, LD_LIBRARY_PATH="/opt/rocm/core-10.0/lib", HIP_VISIBLE_DEVICES="0")\n'
NEW_ENV = ('    rocm_root = rocm_root_for_config(cfg_path)   # STRATA_ROCM_ROOT of the arm\'s env, else of this process (unset: /opt/rocm/core-10.0, as before)\n'
           '    env = dict(os.environ, LD_LIBRARY_PATH=rocm_root + "/lib", HIP_VISIBLE_DEVICES="0")\n'
           '    apply_rocm_root_to_config(cfg_path, rocm_root)\n')
DEF = 'def start_server(cfg_path, log_out, port, ready_wait=None):\n'
D = os.environ.get("NB_D", "/home/dan/clone-of-d/pancake-box/leads-test")


def die(m, rc=2):
    print("REFUSED:", m)
    sys.exit(rc)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def selftest(block, p2func):
    import re
    from pathlib import Path
    ns = {"os": os, "json": json, "Path": Path, "re": re}
    exec(compile(block, "<helper block>", "exec"), ns)
    exec(compile(p2func, "<p2>", "exec"), ns)
    assert ns["rocm_root_dir"]({}) == "/opt/rocm/core-10.0"
    assert ns["rocm_root_dir"]({"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2/"}) == "/opt/rocm/core-10.2"
    assert ns["rocm_lib_dirs_for"](["/opt/rocm/core-10.0/lib", "/home/x/l"], "/opt/rocm/core-10.2") == ["/opt/rocm/core-10.2/lib", "/home/x/l"]
    t = tempfile.mkdtemp()
    try:
        c = os.path.join(t, "c.json")
        json.dump({"lib_dirs": ["/opt/rocm/core-10.0/lib"], "env": {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2"}}, open(c, "w"))
        assert ns["rocm_root_for_config"](c, {}) == "/opt/rocm/core-10.2"
        assert ns["apply_rocm_root_to_config"](c, "/opt/rocm/core-10.2") is True
        assert json.load(open(c))["lib_dirs"] == ["/opt/rocm/core-10.2/lib"]
        d = os.path.join(t, "d.json")
        json.dump({"env": {"STRATA_HIPBLASLT_TUNING": "/x/terminal/tools/hip/gfx1100-hipblaslt-100401.txt"}}, open(d, "w"))
        assert ns["neutralise_stale_table"](d, "/opt/rocm/core-10.0") is False                      # 10.0 root: untouched
        assert ns["neutralise_stale_table"](d, "/opt/rocm/core-10.2") is True
        assert json.load(open(d))["env"]["STRATA_HIPBLASLT_TUNING"] == ""
        for keep in ("/x/gfx1100-hipblaslt-100500.txt", "", "/x/absent-table.txt"):
            json.dump({"env": {"STRATA_HIPBLASLT_TUNING": keep}}, open(d, "w"))
            assert ns["neutralise_stale_table"](d, "/opt/rocm/core-10.2") is False and json.load(open(d))["env"]["STRATA_HIPBLASLT_TUNING"] == keep
    finally:
        shutil.rmtree(t, ignore_errors=True)


def main(argv):
    if not argv or argv[0] not in ("apply", "check", "undo"):
        die("usage: harn102.py apply|check|undo [--tree DIR]")
    cmd = argv[0]
    tree = os.path.join(D, "pos27wt")
    if "--tree" in argv:
        tree = argv[argv.index("--tree") + 1]
    p = os.path.join(tree, "tools", "pancake", "abtest.py")
    bk = p + ".orig-102"
    rec = os.path.join(os.environ.get("NB_R", os.path.join(D, "results")), "nbprep102-harness-%s.txt" % os.path.basename(os.path.normpath(tree)))
    if not os.path.isfile(p):
        die("no %s" % p)
    raw = open(p, encoding="utf-8", newline="").read()
    crlf = "\r\n" in raw                      # a Windows checkout has CRLF; the box has LF: work on LF, write back the original line ending
    txt = raw.replace("\r\n", "\n")
    p1 = "def rocm_root_for_config" in txt
    p2 = "def neutralise_stale_table" in txt
    patched = p1 and p2
    if cmd == "undo":
        if not os.path.exists(bk):
            die("no backup %s (nothing to undo)" % bk)
        shutil.copyfile(bk, p + ".tmp"); os.replace(p + ".tmp", p)
        print("UNDONE: %s restored from %s" % (p, bk)); return 0
    if cmd == "check":
        print("P1 rocm-root %s, P2 stale-table %s : %s" % ("yes" if p1 else "NO", "yes" if p2 else "NO", p))
        return 0 if patched else 2
    if patched:
        print("already patched (P1 + P2):", p); return 0
    new = txt
    if txt.count(DEF) != 1:
        die("anchor: %d x def start_server (need 1): the harness is not the one this patch was written for" % txt.count(DEF))
    if not p1:
        if txt.count(OLD_ENV) != 1 or txt.index(OLD_ENV) < txt.index(DEF):
            die("anchors: %d x the hard-coded LD_LIBRARY_PATH line (need 1, inside start_server)" % txt.count(OLD_ENV))
        new = new.replace(OLD_ENV, NEW_ENV).replace(DEF, BLOCK + "\n\n" + DEF)
    if not p2:
        if new.count(P2_CALL_OLD) != 1:
            die("anchor: %d x 'apply_rocm_root_to_config(cfg_path, rocm_root)' in start_server (need 1)" % new.count(P2_CALL_OLD))
        new = new.replace(P2_CALL_OLD, P2_CALL_NEW).replace(DEF, P2_FUNC + "\n\n" + DEF)
    compile(new, p, "exec")
    selftest(BLOCK, P2_FUNC)
    if crlf:
        new = new.replace("\n", "\r\n")
    if not os.path.exists(bk):
        shutil.copyfile(p, bk)
    open(p + ".tmp", "w", encoding="utf-8", newline="").write(new)
    os.replace(p + ".tmp", p)
    compile(open(p, encoding="utf-8").read(), p, "exec")
    os.makedirs(os.path.dirname(rec), exist_ok=True)
    open(rec, "w").write("harn102 applied to %s\nsha256 before %s\nsha256 after  %s\nbackup %s\n" % (p, sha(bk), sha(p), bk))
    print("PATCHED %s (sha256 %s -> %s); backup %s; self-test ok" % (p, sha(bk)[:12], sha(p)[:12], bk))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
