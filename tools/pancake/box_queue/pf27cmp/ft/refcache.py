#!/usr/bin/env python3
"""refcache.py - cache of REFERENCE results per (engine binary, preset, ref env, task/quality set) so a new feature gate needs only its own arm.

    python3 refcache.py key  --exe EXE --preset FILE --set FILE [--env KEY=VAL ...] [--kind tg|qg]      print the key (sha1 of the four fingerprints + kind)
    python3 refcache.py get  KEY [--root DIR]                     print the cached directory (rc 0) or nothing (rc 1)
    python3 refcache.py put  KEY SRC_DIR [--root DIR] [--note T]  copy the reference result files in (rc 2 when the key exists: never overwritten)
    python3 refcache.py ls   [--root DIR]
    python3 refcache.py selftest
MEASURED (README-ft.txt): the ref arm is 25-33% of a history task gate (300 runs = 13.5 min of 41-82) and 18 of 38 minutes of a token-forcing gate (generation 6 + ref-a 6 + ref-b 6);
two refs of the SAME pack differ by +0.7 pts [-2.0, +3.3] (Q2_0) and +0.7 [-2.1, +3.4] (IQ3_S): pooling them is valid, a different exe / preset / set is NOT (IQ2_XS vs IQ3_S refs differ by 5-6 pts).
The key therefore holds the engine binary sha1, the preset sha1, the ref arm's env (sorted) and the set's sha1.  INTEGRATION NOT DONE: the task / quality scripts need an option that takes the cached
ref runs instead of running the ref arm (task_gate.py was not read in this work; the option is a small change there, see README-ft.txt).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

DEF_ROOT = os.environ.get("REFCACHE_ROOT", "/home/dan/clone-of-d/pancake-box/leads-test/refcache")


def sha1_file(p):
    h = hashlib.sha1()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def key(exe, preset, setf, env, kind):
    fp = {"exe": sha1_file(exe), "preset": sha1_file(preset), "set": sha1_file(setf), "env": sorted(env), "kind": kind}
    return hashlib.sha1(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:20], fp


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("key")
    k.add_argument("--exe", required=True)
    k.add_argument("--preset", required=True)
    k.add_argument("--set", required=True)
    k.add_argument("--env", action="append", default=[])
    k.add_argument("--kind", default="tg")
    g = sub.add_parser("get")
    g.add_argument("key")
    g.add_argument("--root", default=DEF_ROOT)
    p = sub.add_parser("put")
    p.add_argument("key")
    p.add_argument("src")
    p.add_argument("--root", default=DEF_ROOT)
    p.add_argument("--note", default="")
    ls = sub.add_parser("ls")
    ls.add_argument("--root", default=DEF_ROOT)
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "key":
        kk, fp = key(a.exe, a.preset, a.set, a.env, a.kind)
        print(kk)
        return 0
    if a.cmd == "get":
        d = os.path.join(a.root, a.key)
        if os.path.isdir(d):
            print(d)
            return 0
        return 1
    if a.cmd == "put":
        d = os.path.join(a.root, a.key)
        if os.path.exists(d):
            print("REFUSED: %s exists (a cached reference is never overwritten)" % d)
            return 2
        os.makedirs(a.root, exist_ok=True)
        shutil.copytree(a.src, d)
        json.dump({"created": time.strftime("%F %T"), "src": a.src, "note": a.note}, open(os.path.join(d, "refcache.meta.json"), "w"))
        print("cached", d)
        return 0
    if a.cmd == "ls":
        for n in sorted(os.listdir(a.root)) if os.path.isdir(a.root) else []:
            m = os.path.join(a.root, n, "refcache.meta.json")
            print(n, open(m).read() if os.path.exists(m) else "")
        return 0
    import tempfile
    td = tempfile.mkdtemp()
    f = {}
    for n, t in (("exe", "binary-A"), ("preset", "{}"), ("set", "tasks")):
        f[n] = os.path.join(td, n)
        open(f[n], "w").write(t)
    k1, _ = key(f["exe"], f["preset"], f["set"], ["STRATA_X=1"], "tg")
    k2, _ = key(f["exe"], f["preset"], f["set"], ["STRATA_X=1"], "tg")
    assert k1 == k2
    open(f["exe"], "w").write("binary-B")
    k3, _ = key(f["exe"], f["preset"], f["set"], ["STRATA_X=1"], "tg")
    assert k3 != k1, "a different binary must give a different key"
    k4, _ = key(f["exe"], f["preset"], f["set"], ["STRATA_X=2"], "tg")
    assert k4 != k3
    src = os.path.join(td, "src")
    os.makedirs(src)
    open(os.path.join(src, "runs-ref.jsonl"), "w").write("{}\n")
    root = os.path.join(td, "root")
    assert main(["get", k1, "--root", root]) == 1
    assert main(["put", k1, src, "--root", root]) == 0
    assert main(["put", k1, src, "--root", root]) == 2
    assert main(["get", k1, "--root", root]) == 0
    print("refcache selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
