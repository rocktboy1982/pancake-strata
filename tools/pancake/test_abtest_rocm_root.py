"""STRATA_ROCM_ROOT in abtest.py (LEADS.md Part T T1): the ROCm tree of an arm.  Unset = the highest installed /opt/rocm/core-X.Y (rocm_root.py; ROCm 10.0
is gone from the box, no root is hard-coded); a root that does not exist or has no libamdhip64 stops the start with one line.  No server, no GPU.

Run: python3 -m pytest -q tools/pancake/test_abtest_rocm_root.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abtest as A  # noqa: E402


def fake_base(tmp_path, names=("core-10.2", "core-10.0")):
    for n in names:
        (tmp_path / n / "lib").mkdir(parents=True)
        (tmp_path / n / "lib" / "libamdhip64.so.7").write_text("x")
    return {"STRATA_ROCM_BASE": str(tmp_path)}


def test_default_is_the_highest_installed_tree(tmp_path):
    e = fake_base(tmp_path)
    assert A.ROCM_ROOT_DEFAULT == "/opt/rocm"                      # the base only, never a versioned tree
    assert A.rocm_root_dir(e) == str(tmp_path) + "/core-10.2"
    assert A.rocm_root_dir({**e, "STRATA_ROCM_ROOT": ""}) == str(tmp_path) + "/core-10.2"
    assert A.rocm_root_dir({**e, "STRATA_ROCM_ROOT": "  "}) == str(tmp_path) + "/core-10.2"


def test_root_is_read_and_trailing_slash_dropped():
    assert A.rocm_root_dir({"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2"}) == "/opt/rocm/core-10.2"
    assert A.rocm_root_dir({"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2/"}) == "/opt/rocm/core-10.2"


def test_lib_dirs_rewritten_only_for_rocm_lib_entries():
    got = A.rocm_lib_dirs_for(["/opt/rocm/core-10.0/lib", "/home/x/mylibs", "/opt/rocm/core-10.0/bin"], "/opt/rocm/core-10.2")
    assert got == ["/opt/rocm/core-10.2/lib", "/home/x/mylibs", "/opt/rocm/core-10.0/bin"]
    assert A.rocm_lib_dirs_for(None, "/opt/rocm/core-10.2") == []


def test_config_rewritten_with_root_and_empty_lib_dirs_left_alone(tmp_path):
    cfg = tmp_path / "c.json"
    body = {"exe": "x", "lib_dirs": ["/opt/rocm/core-10.0/lib"], "env": {}}    # an old preset: still handled
    cfg.write_text(json.dumps(body))
    assert A.apply_rocm_root_to_config(str(cfg), "/opt/rocm/core-10.2") is True
    assert json.loads(cfg.read_text())["lib_dirs"] == ["/opt/rocm/core-10.2/lib"]
    assert json.loads(cfg.read_text())["exe"] == "x"
    assert A.apply_rocm_root_to_config(str(cfg), "/opt/rocm/core-10.2") is False   # already says it
    cfg.write_text(json.dumps({"exe": "x", "lib_dirs": [], "env": {}}))             # a preset without a root: nothing is written
    before = cfg.read_text()
    assert A.apply_rocm_root_to_config(str(cfg), "/opt/rocm/core-10.2") is False
    assert cfg.read_text() == before
    assert A.apply_rocm_root_to_config(str(tmp_path / "missing.json"), "/opt/rocm/core-10.2") is False


def test_arm_env_key_wins_over_process_env(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"lib_dirs": [], "env": {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2/"}}))
    assert A.rocm_root_for_config(str(cfg), {"STRATA_ROCM_ROOT": "/opt/rocm/other"}) == "/opt/rocm/core-10.2"
    cfg.write_text(json.dumps({"env": {}}))
    assert A.rocm_root_for_config(str(cfg), {"STRATA_ROCM_ROOT": "/opt/rocm/other"}) == "/opt/rocm/other"
    e = fake_base(tmp_path / "base")
    assert A.rocm_root_for_config(str(cfg), e) == str(tmp_path / "base") + "/core-10.2"
    assert A.rocm_root_for_config(str(tmp_path / "missing.json"), e) == str(tmp_path / "base") + "/core-10.2"


def test_start_server_fails_loudly_on_a_missing_root(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"exe": "x", "lib_dirs": [], "env": {"STRATA_ROCM_ROOT": str(tmp_path / "nope")}}))
    srv, err = A.start_server(str(cfg), str(tmp_path / "log"), 18080)
    assert srv is None and "does not exist" in err and str(tmp_path / "nope") in err
    assert len(capsys.readouterr().out.splitlines()) == 1     # one line, before any engine start
    (tmp_path / "bare").mkdir()
    cfg.write_text(json.dumps({"exe": "x", "lib_dirs": [], "env": {"STRATA_ROCM_ROOT": str(tmp_path / "bare")}}))
    srv, err = A.start_server(str(cfg), str(tmp_path / "log"), 18080)
    assert srv is None and "libamdhip64" in err
