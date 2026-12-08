#!/usr/bin/env python3
"""Tests of rdwalk.py (the rd_patch directory walk as a pure function) and of the preflight dirsize check built on it.
FIXTURE testdata/rdwalk_pf27.json = the REAL chain recorded read-only on the box 2026-12-07 (RecordFs over the leads-test tree): the old pf27cmpo line was REFUSED, the new pf27cmpo2 line passes."""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import card as C            # noqa: E402
import preflight_v2 as P    # noqa: E402
import rdwalk as RW         # noqa: E402

D = P.BOX_D
FIX = json.load(open(os.path.join(HERE, "testdata", "rdwalk_pf27.json")))
OLD = "pf27cmpo|5|RD_STAGE=pf27cmpo RD_LABEL=pf27cmpo sh %s/nb102x/rd_run.sh build-pf27-102 sh %s/pf27/pf27_cmp.sh pf27cmpo" % (D, D)
NEW = "pf27cmpo2|5|RD_STAGE=pf27cmpo2 RD_LABEL=pf27cmpo2 sh %s/nb102x/rd_run.sh build-pf27-102 sh %s/pf27cmp/pf27_cmp.sh pf27cmpo2" % (D, D)


def walk(line):
    return RW.walk(RW.seed_command(line), RW.JsonFs(FIX), D)


def test_seed_is_the_command_after_the_shim_and_build():
    assert RW.seed_command(OLD) == "sh %s/pf27/pf27_cmp.sh pf27cmpo" % D
    assert RW.seed_command("x|1|sh a.sh") == "sh a.sh"


def test_old_pf27cmpo_line_is_refused_through_hl():            # MEASURED 2026-12-06 14:34: REFUSED directory $D/hl too large (2049 files)
    r = walk(OLD)
    assert [x["dir"] for x in r["refused"]] == ["hl"]
    assert r["refused"][0]["n"] > 600 and r["refused"][0]["bytes"] > 40 * 1024 * 1024
    assert "hl/ft/packplan.py" in r["refused"][0]["via"] and "reorder_queue.py" in r["refused"][0]["via"]
    assert {"pf27", "hl/ft", "hl/ftcp"} <= set(r["copied"])      # the transitive chain pf27 -> hl/ft -> hl/ftcp / hl


def test_new_pf27cmpo2_line_passes_in_its_own_small_directory():
    r = walk(NEW)
    assert r["refused"] == []
    assert "pf27cmp" in r["copied"] and not any(d == "hl" or d.startswith("hl/") for d in set(r["copied"]) | set(r["kept"]))
    assert all(n <= RW.MAXFILES and b <= RW.MAXBYTES for n, b in r["copied"].values())


def test_recorded_expectation_matches_the_replay():           # the box run of the real Patcher classes (same walk) gave exactly this
    for name, line in (("old", OLD), ("new", NEW)):
        r = walk(line)
        assert sorted(r["copied"]) == FIX["expect"][name]["copied"], name
        assert sorted(r["kept"]) == FIX["expect"][name]["kept"], name
        assert [x["dir"] for x in r["refused"]] == [x["dir"] for x in FIX["expect"][name]["refused"]], name


class Mem:
    """tiny in-memory tree: files {rel: text} -> the JsonFs the walk reads"""

    def __init__(self, files):
        kinds, dirs = {}, {}
        for rel, t in files.items():
            kinds[rel] = "file"
            parts = rel.split("/")
            for i in range(1, len(parts)):
                kinds["/".join(parts[:i])] = "dir"
            dirs.setdefault(os.path.dirname(rel), {"n": 0, "bytes": 0, "texts": {}})
            dd = dirs[os.path.dirname(rel)]
            dd["n"] += 1
            dd["bytes"] += len(t)
            dd["texts"][os.path.basename(rel)] = t
        envs = {k[4:-3]: v for k, v in files.items() if k.startswith("env-") and k.endswith(".sh")}
        self.fs = RW.JsonFs({"kinds": kinds, "dirs": dirs, "envs": envs})


# (name, files, command, copied dirs, refused dir or None)   one row per rule of the real walk
ROWS = [
    ("no token: not copied, its references are not followed", {"a/x.sh": "echo $D/big/y.sh\n", "big/y.sh": "build-p24"}, "sh $D/a/x.sh", [], None),
    ("token: copied", {"a/x.sh": "build-p24\n"}, "sh $D/a/x.sh", ["a"], None),
    ("transitive: a copied file names another dir", {"a/x.sh": "build-p24 $D/b/y.py\n", "b/y.py": "core /opt/rocm/core-10.0\n"}, "sh $D/a/x.sh", ["a", "b"], None),
    ("missing path maps to its parent directory", {"a/x.sh": "build-p24\n"}, "ls $D/a/missing.txt", ["a"], None),
    ("top level $D/file maps to nothing", {"x.sh": "build-p24\n"}, "sh $D/x.sh", [], None),
    ("skip list top component", {"results/x.sh": "build-p24\n"}, "sh $D/results/x.sh", [], None),
    ("build-*, *wt, env-*, stages* top components", {"dev27wt/x.sh": "build-p24\n", "env-a.sh": "build-p24\n"}, "$D/dev27wt/x.sh $D/env-a.sh $D/stages.txt", [], None),
    ("env file of the 10.0 class is a token", {"a/x.sh": ". $D/env-old.sh\n", "env-old.sh": "export P=/opt/rocm/core-10.0\n"}, "sh $D/a/x.sh", ["a"], None),
    ("env file of the 10.2 class is no token", {"a/x.sh": ". $D/env-new.sh\n", "env-new.sh": "export P=/opt/rocm/core-10.2\n"}, "sh $D/a/x.sh", [], None),
    ("over 600 files refused", dict({"a/x.sh": "build-p24\n"}, **{"a/f%d" % i: "x" for i in range(600)}), "sh $D/a/x.sh", [], "a"),
    ("exactly 600 files passes", dict({"a/x.sh": "build-p24\n"}, **{"a/f%d" % i: "x" for i in range(599)}), "sh $D/a/x.sh", ["a"], None),
    ("over 40 MiB refused", {"a/x.sh": "build-p24\n" + "y" * (41 << 20)}, "sh $D/a/x.sh", [], "a"),
    ("depth 8 followed, depth 9 not", dict({"d0/f": "build-p24 $D/d1/f\n"}, **{"d%d/f" % i: "build-p24 $D/d%d/f\n" % (i + 1) for i in range(1, 9)}, d9={}), "sh $D/d0/f", ["d%d" % i for i in range(8)], None),
]


def test_rules_table():
    for name, files, cmd, copied, refused in ROWS:
        files = {k: v for k, v in files.items() if k != "d9"}
        if name.startswith("depth"):
            files["d9/f"] = "build-p24\n"
        r = RW.walk(cmd, Mem(files).fs, D)
        assert sorted(r["copied"]) == sorted(copied), (name, r["copied"])
        assert ([x["dir"] for x in r["refused"]] or [None])[0] == refused, (name, r["refused"])


def test_preflight_dirsize_uses_the_walk_old_fails_new_passes():
    c = C.load(os.path.join(HERE, "cards", "ornith-pf-route.json"))
    env = lambda: P.Env(facts={"rdwalk_fixture": FIX}, d=D)   # noqa: E731
    for line, level, word in ((OLD, "FAIL", "REFUSED"), (NEW, "PASS", "within")):
        c2 = copy.deepcopy(c)
        c2["preflight"]["stage"] = {"shim": "rd102-failfast", "runner": "nb102x/rd_run.sh", "line": line}
        F = [f for f in P.run(c2, env(), only={"dirsize"})]
        assert [f.level for f in F] == [level] and word in F[0].msg, F[0].line()
    c2["preflight"]["stage"] = {"shim": "rd102-failfast", "runner": "nb102x/rd_run.sh", "line": OLD}
    assert "hl/ft/packplan.py" in P.run(c2, env(), only={"dirsize"})[0].msg


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
