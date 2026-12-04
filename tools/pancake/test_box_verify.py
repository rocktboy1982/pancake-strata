import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import box_verify as bv


def test_chk_levels():
    bv.ROWS.clear()
    bv.chk("ledger T-1", "a", "+45", [("fast/base", 44.8)])
    bv.chk("ledger T-1", "b", "-3", [("fast/base", -3.65)])
    bv.chk("ledger T-1", "c", "+52", [("fast/base", 47.1), ("table", 51.9)])
    bv.chk("ledger T-1", "d", "0", [("raw", 1.0)], strict=True)
    got = [r[6] for r in bv.ROWS]
    assert got == ["yes", "approx", "yes", "no"]
    assert bv.ROWS[2][5] == "table" and "agrees with table only" in bv.ROWS[2][7]


def test_decimals():
    assert bv.decimals("+94") == 0 and bv.decimals("97.3") == 1


def test_stage_claims_run():
    # the archive of 2026-12-02 is in the repo: every claim row has 8 columns and the key claims hold
    bv.ROWS.clear()
    bv.claims()
    assert len(bv.ROWS) > 300 and all(len(r) == 8 for r in bv.ROWS)
    assert any(r[1] == "T-1953" and r[6] == "no" for r in bv.ROWS)
