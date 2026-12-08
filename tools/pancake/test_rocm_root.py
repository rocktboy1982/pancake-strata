"""The ROCm root rule (rocm_root.py and rocm_root.sh): env override, highest installed tree by version number, base fallback, loud failure.
Both implementations are tested on a fake base (STRATA_ROCM_BASE), sh and dash.  No GPU.

Run: python3 -I -m pytest -q tools/pancake/test_rocm_root.py"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rocm_root as R  # noqa: E402

SHELLS = [s for s in ("sh", "dash") if shutil.which(s)]


def tree(base, name, hip=True):
    d = base / name
    (d / "lib").mkdir(parents=True)
    if hip:
        (d / "lib" / "libamdhip64.so.7").write_text("x")
    return d


def env_for(base, **kw):
    e = {"STRATA_ROCM_BASE": str(base)}
    e.update(kw)
    return e


def test_highest_version_by_number_not_text(tmp_path):
    for n in ("core-10.2", "core-10.10", "core-9.9", "core", "core-10", "core-10.2.1", "core-x.y"):
        tree(tmp_path, n)
    assert R.resolve(env_for(tmp_path)) == str(tmp_path) + "/core-10.10"
    assert R.installed_trees(str(tmp_path))[:2] == [str(tmp_path) + "/core-9.9", str(tmp_path) + "/core-10.2"]


def test_env_override_wins_and_slash_dropped(tmp_path):
    tree(tmp_path, "core-10.2")
    assert R.resolve(env_for(tmp_path, STRATA_ROCM_ROOT="/x/y/")) == "/x/y"
    assert R.resolve(env_for(tmp_path, STRATA_ROCM_ROOT="  ")) == str(tmp_path) + "/core-10.2"


def test_base_fallback_and_missing(tmp_path):
    assert R.resolve(env_for(tmp_path / "none")) == str(tmp_path / "none")
    tree(tmp_path, "core")          # plain names only: base itself
    assert R.resolve(env_for(tmp_path)) == str(tmp_path)


def test_check_messages(tmp_path):
    good = tree(tmp_path, "core-10.2")
    assert R.check(str(good)) is None
    assert "does not exist" in R.check(str(tmp_path / "core-1.0"))
    bad = tree(tmp_path, "core-11.0", hip=False)
    assert "libamdhip64" in R.check(str(bad))
    with pytest.raises(SystemExit):
        R.resolve_checked(env_for(tmp_path, STRATA_ROCM_ROOT=str(bad)))


def run_sh(shell, base, **kw):
    code = '. "%s"; echo "$STRATA_ROCM_ROOT"' % (HERE / "rocm_root.sh").as_posix()
    e = {"PATH": os.environ.get("PATH", ""), "STRATA_ROCM_BASE": Path(base).as_posix()}
    e.update(kw)
    return subprocess.run([shell, "-c", code], env=e, capture_output=True, text=True)


@pytest.mark.parametrize("shell", SHELLS)
def test_sh_matches_python(shell, tmp_path):
    for n in ("core-10.2", "core-10.10", "core-9.9", "core", "core-10"):
        tree(tmp_path, n)
    b = tmp_path.as_posix()
    r = run_sh(shell, b)
    assert r.returncode == 0 and r.stdout.strip() == b + "/core-10.10", r
    assert r.stdout.strip() == R.resolve({"STRATA_ROCM_BASE": b})
    r = run_sh(shell, b, STRATA_ROCM_ROOT=b + "/core-10.2/")      # env override, slash dropped, behaviour of a set root unchanged
    assert r.returncode == 0 and r.stdout.strip() == b + "/core-10.2"


@pytest.mark.parametrize("shell", SHELLS)
def test_sh_fails_loudly_one_line(shell, tmp_path):
    r = run_sh(shell, tmp_path / "nothing")
    assert r.returncode == 3 and r.stdout == "" and r.stderr.count("\n") == 1 and "does not exist" in r.stderr
    bad = tree(tmp_path, "core-10.2", hip=False)
    r = run_sh(shell, tmp_path)
    assert r.returncode == 3 and "libamdhip64" in r.stderr and r.stderr.count("\n") == 1
    good = tree(tmp_path, "core-10.0")
    r = run_sh(shell, tmp_path, STRATA_ROCM_ROOT=good.as_posix())
    assert r.returncode == 0 and r.stdout.strip() == good.as_posix()
    r = run_sh(shell, tmp_path, STRATA_ROCM_ROOT=bad.as_posix())
    assert r.returncode == 3


def test_cli(tmp_path):
    tree(tmp_path, "core-10.2")
    e = dict(os.environ, STRATA_ROCM_BASE=str(tmp_path))
    e.pop("STRATA_ROCM_ROOT", None)
    r = subprocess.run([sys.executable, "-I", str(HERE / "rocm_root.py"), "--check"], env=e, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == str(tmp_path) + "/core-10.2"
    e["STRATA_ROCM_BASE"] = str(tmp_path / "x")
    r = subprocess.run([sys.executable, "-I", str(HERE / "rocm_root.py"), "--check"], env=e, capture_output=True, text=True)
    assert r.returncode == 3 and "does not exist" in r.stderr
