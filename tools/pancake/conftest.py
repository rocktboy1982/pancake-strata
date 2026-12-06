"""Shared pytest setup for tools/pancake.

abtest.py reads os.sysconf("SC_CLK_TCK") at import (Linux only).  On a host without os.sysconf (Windows) that
fails every module that imports abtest at collection time, so give those modules a harmless stand-in.  The guard is
a hasattr check: on Linux os.sysconf exists and this file changes nothing.
"""
import os

if not hasattr(os, "sysconf"):
    os.sysconf = lambda name: 100  # clock ticks per second, the usual Linux value


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _fake_rocm_root(monkeypatch, tmp_path_factory):
    """The harness stops at a ROCm root that does not exist or has no libamdhip64 (tools/pancake/rocm_root.py).  Tests that start an engine
    (Popen is replaced) run on a fake tree through STRATA_ROCM_ROOT; the tests of the rule itself pass their own environment."""
    root = tmp_path_factory.getbasetemp() / "fake-rocm"
    (root / "lib").mkdir(parents=True, exist_ok=True)
    (root / "lib" / "libamdhip64.so").write_text("x")
    monkeypatch.setenv("STRATA_ROCM_ROOT", str(root))
