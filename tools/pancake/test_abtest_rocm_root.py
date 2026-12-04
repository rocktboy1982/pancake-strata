"""STRATA_ROCM_ROOT in abtest.py (LEADS.md Part T T1): the ROCm tree of an arm.  Unset = /opt/rocm/core-10.0 exactly as before.
No server, no GPU.

Run: python3 -I -m pytest -q tools/pancake/test_abtest_rocm_root.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abtest as A  # noqa: E402


def test_default_is_core_10_0():
    assert A.rocm_root_dir({}) == "/opt/rocm/core-10.0"
    assert A.rocm_root_dir({"STRATA_ROCM_ROOT": ""}) == "/opt/rocm/core-10.0"
    assert A.rocm_root_dir({"STRATA_ROCM_ROOT": "  "}) == "/opt/rocm/core-10.0"


def test_root_is_read_and_trailing_slash_dropped():
    assert A.rocm_root_dir({"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2"}) == "/opt/rocm/core-10.2"
    assert A.rocm_root_dir({"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2/"}) == "/opt/rocm/core-10.2"


def test_lib_dirs_rewritten_only_for_rocm_lib_entries():
    got = A.rocm_lib_dirs_for(["/opt/rocm/core-10.0/lib", "/home/x/mylibs", "/opt/rocm/core-10.0/bin"], "/opt/rocm/core-10.2")
    assert got == ["/opt/rocm/core-10.2/lib", "/home/x/mylibs", "/opt/rocm/core-10.0/bin"]
    assert A.rocm_lib_dirs_for(None, "/opt/rocm/core-10.2") == []


def test_config_untouched_by_default_and_rewritten_with_root(tmp_path):
    cfg = tmp_path / "c.json"
    body = {"exe": "x", "lib_dirs": ["/opt/rocm/core-10.0/lib"], "env": {}}
    cfg.write_text(json.dumps(body))
    before = cfg.read_text()
    assert A.apply_rocm_root_to_config(str(cfg), A.ROCM_ROOT_DEFAULT) is False
    assert cfg.read_text() == before                      # default: not one byte written
    assert A.apply_rocm_root_to_config(str(cfg), "/opt/rocm/core-10.2") is True
    assert json.loads(cfg.read_text())["lib_dirs"] == ["/opt/rocm/core-10.2/lib"]
    assert json.loads(cfg.read_text())["exe"] == "x"
    assert A.apply_rocm_root_to_config(str(cfg), "/opt/rocm/core-10.2") is False   # already says it
    assert A.apply_rocm_root_to_config(str(tmp_path / "missing.json"), "/opt/rocm/core-10.2") is False


def test_arm_env_key_wins_over_process_env(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"lib_dirs": ["/opt/rocm/core-10.0/lib"], "env": {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2/"}}))
    assert A.rocm_root_for_config(str(cfg), {"STRATA_ROCM_ROOT": "/opt/rocm/other"}) == "/opt/rocm/core-10.2"
    cfg.write_text(json.dumps({"env": {}}))
    assert A.rocm_root_for_config(str(cfg), {"STRATA_ROCM_ROOT": "/opt/rocm/other"}) == "/opt/rocm/other"
    assert A.rocm_root_for_config(str(cfg), {}) == "/opt/rocm/core-10.0"
    assert A.rocm_root_for_config(str(tmp_path / "missing.json"), {}) == "/opt/rocm/core-10.0"
