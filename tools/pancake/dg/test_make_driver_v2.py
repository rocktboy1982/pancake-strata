#!/usr/bin/env python3
"""Tests of make_driver_v2.py: every patch matches the base driver exactly once, a miss names the patch, the checked-in abtest_ft3.py is exactly the generator's output."""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_driver_v2 as M   # noqa: E402

CRLF, LF = bytes([13, 10]), bytes([10])
BASE = os.path.join(HERE, "testdata", "drvbase_ft.pys")   # the box file dev27wt/tools/pancake/abtest_ft.py (sha1 6d011968...), read-only copy


def base_text():
    raw = open(BASE, "rb").read().replace(CRLF, LF)   # a checkout with autocrlf turns LF into CRLF
    assert hashlib.sha1(raw).hexdigest() == M.BASE_SHA1
    return raw.decode("utf-8")


def test_every_patch_matches_exactly_once_and_names_are_unique():
    src = base_text()
    names = [n for n, _, _ in M.PATCHES]
    assert len(names) == len(set(names))
    for name, old, new in M.PATCHES:
        assert src.count(old) == 1, name
        assert old != new, name


def test_a_miss_names_the_patch_and_the_count():
    src = base_text()
    name, old, _ = M.PATCHES[3]
    for bad, n in ((src.replace(old, "x", 1), 0), (src + "\n" + old, 2)):
        try:
            M.apply(bad)
        except SystemExit as e:
            msg = str(e)
            assert ("patch '%s' matches %d times" % (name, n)) in msg and "need exactly 1" in msg, msg
        else:
            raise AssertionError("no refusal")


def test_output_compiles_and_the_checked_in_driver_is_the_generator_output():
    out = M.apply(base_text(), "ft_abort_rule3")
    compile(out, "abtest_ft3.py", "exec")
    assert "@RULE_MODULE@" not in out and "import ft_abort_rule3 as FTR" in out
    assert open(os.path.join(HERE, "abtest_ft3.py"), "rb").read().replace(CRLF, LF) == out.encode("utf-8"), "abtest_ft3.py is stale: run make_driver_v2.py testdata/drvbase_ft.pys abtest_ft3.py --diff abtest_ft3.diff --rule-module ft_abort_rule3"
    assert "import ft_abort_rule as FTR" in M.apply(base_text())


def test_the_old_start_failed_line_survives_for_real_failures_only():
    out = M.apply(base_text())
    assert out.count('f"NOT-MEASURED {') == 2 and out.count('else f"START-FAILED') == 2


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
