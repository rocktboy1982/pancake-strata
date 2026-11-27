"""T-1186: disk_report.py against a fake directory tree and a fake df / du (nothing walks the real filesystem)."""
import json
import os

import pytest

import disk_report as D

HOME = "/home/dan"
KIB = 1024  # a fake file of 1 "unit" = 1 MiB = 1024 KiB

TREE = {   # path -> MiB of its own files
    "/home/dan/.cache/pip": 3000,
    "/home/dan/.cache/huggingface/hub": 9000,
    "/home/dan/auto-runs/benchsweep/final": 20000,
    "/home/dan/repos/pancake-strata/build-us": 8000,
    "/home/dan/repos/pancake-strata/build-up": 5000,
    "/home/dan/repos/pancake-strata/bench/results/2026-11-27-x": 2500,
    "/home/dan/venvs/rocm/.venv": 4000,
    "/home/dan/.local/share/claude/versions/2.1.50": 200,
    "/home/dan/.local/share/claude/versions/2.1.60": 210,
    "/home/dan/models/qwen": 30000,
    "/var/cache/apt/archives": 1500,
    "/var/log/journal/abc": 900,
    "/var/lib/snapd/snaps": 2000,
    "/usr/lib/modules/6.1.0-old": 400,
    "/opt/odd": 300,
}
DF = ("Filesystem 1024-blocks Used Available Capacity Mounted on\n"
      "/dev/sda2 112000000 108100000 3900000 97% /\n"
      "tmpfs 8000000 100 7999900 1% /dev/shm\n"
      "/dev/sdb1 500000000 1000 499999000 1% /mnt/with space\n")


def fake_du(argv):
    """du -x -k -d N PATH over TREE: every directory down to depth N below PATH, tab separated, children before the parent (as du prints)."""
    root, depth = argv[-1].rstrip("/") or "/", int(argv[argv.index("-d") + 1])
    sizes = {}
    for path, mib in TREE.items():
        parts = path.strip("/").split("/")
        for i in range(len(parts) + 1):
            d = "/" + "/".join(parts[:i])
            sizes[d] = sizes.get(d, 0) + mib * KIB
    base = len([x for x in root.split("/") if x])
    lines = []
    for d, k in sorted(sizes.items(), key=lambda x: -len(x[0])):
        n = len([x for x in d.split("/") if x])
        if (d == root or d.startswith(root.rstrip("/") + "/")) and n - base <= depth:
            lines.append(f"{k}\t{d}")
    return "\n".join(lines)


CALLS = []


def runner(argv):
    CALLS.append(list(argv))
    cmd = [x for x in argv if x in ("df", "du")][0]
    return DF if cmd == "df" else fake_du(argv)


def report(top=25, depth=6):
    return D.build_report(D.parse_df(DF), D.parse_du(fake_du(["du", "-x", "-k", "-d", str(depth), "/"])), "/", top, HOME)


def by_path(rep):
    return {it["path"]: it for it in rep["top"]}


def test_parse_df_keeps_every_mount_including_a_space_in_the_name():
    rows = D.parse_df(DF)
    assert [r["mount"] for r in rows] == ["/", "/dev/shm", "/mnt/with space"]
    assert rows[0]["avail_kib"] == 3900000 and rows[0]["use_pct"] == "97%"


@pytest.mark.parametrize("path,verdict,group", [
    ("/home/dan/.cache/pip", "REGENERABLE", "home caches"),
    ("/home/dan/.cache/huggingface/hub", "ASK", "home caches"),
    ("/home/dan/repos/pancake-strata/build-us", "REGENERABLE", "build dirs"),
    ("/var/cache/apt/archives", "REGENERABLE", "apt cache"),
    ("/var/log/journal/abc", "REGENERABLE", "journal"),
    ("/var/lib/snapd/snaps", "REGENERABLE", "snaps"),
    ("/usr/lib/modules/6.1.0-old", "REGENERABLE", "old kernels"),
    ("/home/dan/.local/share/claude/versions", "REGENERABLE", "old claude versions"),
    ("/home/dan/auto-runs/benchsweep/final", "NEVER", "protected data"),
    ("/home/dan/models/qwen", "NEVER", "protected data"),
    ("/data/packs", "NEVER", "protected data"),
    ("/home/dan/Strata-data", "NEVER", "protected data"),
    ("/mnt/backups/x", "NEVER", "protected data"),
    ("/home/dan/venvs/rocm/.venv", "ASK", "venvs"),
    ("/home/dan/repos/pancake-strata/bench/results/2026-11-27-x", "ASK", "results"),
    ("/opt/odd", "ASK", "other"),
])
def test_rules_table(path, verdict, group):
    v, g, _, _ = D.classify(path, HOME)
    assert (v, g) == (verdict, group)


def test_never_wins_over_a_regenerable_rule():
    # a build-* directory inside auto-runs is measured data, not a build dir
    assert D.classify("/home/dan/auto-runs/build-x", HOME)[0] == "NEVER"
    assert D.classify("/home/dan/.cache/models", HOME)[0] == "NEVER"


def test_report_top_list_groups_and_no_double_counting():
    rep = report()
    ps = by_path(rep)
    assert ps["/home/dan/models/qwen"]["verdict"] == "NEVER"
    assert "/home/dan" not in ps and "/home" not in ps   # containers are not listed with their children
    assert rep["top"][0]["kib"] >= rep["top"][-1]["kib"]
    assert set(rep["groups"]) >= {"home caches", "build dirs", "apt cache", "journal", "snaps", "old kernels", "protected data", "venvs", "results"}
    assert rep["regenerable_kib"] == sum(i["kib"] for i in rep["top"] if i["verdict"] == "REGENERABLE")
    assert report(top=3)["top"] == rep["top"][:3]


def test_commands_are_split_by_sudo_and_never_include_protected_paths():
    c = report()["commands"]
    no, yes = [x["command"] for x in c["no_sudo"]], [x["command"] for x in c["needs_sudo"]]
    assert any(x.startswith("rm -rf -- /home/dan/.cache/pip") for x in no)
    assert any("build-us" in x for x in no)
    assert any(x.startswith("cd /home/dan/.local/share/claude/versions && ls -1t | tail -n +2") for x in no)
    assert "sudo apt-get clean" in yes and "sudo journalctl --vacuum-size=200M" in yes and "sudo apt-get autoremove --purge" in yes
    assert any(x.startswith("sudo snap list --all") or "snap remove" in x for x in yes)
    blob = "\n".join(no + yes)
    for protected in ("auto-runs", "models", "huggingface", ".venv", "bench/results", "/opt/odd"):
        assert protected not in blob
    assert len(set(no + yes)) == len(no + yes)   # no duplicates


def test_paths_with_a_space_are_quoted():
    v, g, n, cmds = D.classify("/home/dan/.cache/my dir", HOME)
    assert cmds == [(False, "rm -rf -- '/home/dan/.cache/my dir'")]
    assert D.classify("/srv/build-x", HOME)[3] == [(True, "rm -rf -- /srv/build-x")]   # outside the home directory: needs sudo


def test_main_text_and_json_run_only_df_and_du_and_delete_nothing(capsys, tmp_path):
    marker = tmp_path / "keep"
    marker.write_text("x")
    CALLS.clear()
    assert D.main(["--top", "10"], runner=runner, home=HOME, prefix=["nice", "-n", "19"]) == 0
    out = capsys.readouterr().out
    assert "READ-ONLY (deletes nothing" in out and "/mnt/with space" in out and "no sudo:" in out and "needs sudo:" in out
    assert "NEVER" in out and "REGENERABLE" in out
    assert {c[3] if c[0] == "nice" else c[0] for c in CALLS} == {"df", "du"}
    assert all("-x" in c and c[:3] == ["nice", "-n", "19"] for c in CALLS if "du" in c)
    assert D.main(["--json", "--path", "/home", "--depth", "2"], runner=runner, home=HOME, prefix=[]) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["read_only"] is True and j["root"] == "/home" and all(i["path"].startswith("/home") for i in j["top"])
    assert set(j["commands"]) == {"no_sudo", "needs_sudo"}
    assert marker.read_text() == "x" and os.path.exists(marker)


def test_low_priority_uses_what_exists(monkeypatch):
    monkeypatch.setattr(D.shutil, "which", lambda n: "/usr/bin/" + n if n == "nice" else None)
    assert D.low_priority() == ["nice", "-n", "19"]
    monkeypatch.setattr(D.shutil, "which", lambda n: None)
    assert D.low_priority() == []


def test_the_module_never_calls_a_deleting_command():
    src = open(D.__file__, encoding="utf-8").read()
    code = src.split("# ------------------------------------------------------------------------------------------------ the only two commands it runs")[1]
    assert "os.remove" not in code and "rmtree" not in code and "unlink" not in code and "os.system" not in code
    assert code.count("subprocess.run") == 1


def test_a_shallow_scan_never_offers_the_whole_cache_dir_with_huggingface_in_it():
    rep = report(depth=3)   # /home/dan/.cache is listed, its children are below the depth
    it = by_path(rep)["/home/dan/.cache"]
    assert it["verdict"] == "REGENERABLE"
    cmd = it["commands"][0]["command"]
    assert "! -name huggingface" in cmd and cmd.startswith("find /home/dan/.cache -mindepth 1")
    deep = by_path(report(depth=6))   # children visible: the mixed parent is replaced by them
    assert "/home/dan/.cache" not in deep and deep["/home/dan/.cache/huggingface/hub"]["verdict"] == "ASK"
    assert deep["/home/dan/.cache/pip"]["verdict"] == "REGENERABLE"
