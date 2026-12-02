"""turn_multistate.py on a synthetic turn log.  Run: python -m pytest -q tools/pancake/test_turn_multistate.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import turn_multistate as M  # noqa: E402


def row(t, tot, reused, out=100, ms=1000.0):
    return {"time": t, "prompt_total": tot, "reused": reused, "output_tokens": out, "prompt_ms": ms}


def test_interleaved_conversations_hit_with_two_slots_not_one():
    # A grows 20000 -> 20300; B (60000) interrupts, cold; A returns cold at 20600: distance 1
    rows = [row(1, 20000, 0), row(2, 60000, 0), row(3, 20300, 0), row(4, 60300, 0)]
    turns = M.group(rows)
    assert [t["conv"] for t in turns] == [0, 1, 0, 1] and [t["first"] for t in turns] == [True, True, False, False]
    rep = M.analyse(turns, slots=(1, 2))
    assert rep["cold_rereads"] == 2 and rep["distance_hist"] == {"1": 2}
    assert rep["slots"]["1"]["hit"] == 0 and rep["slots"]["2"]["hit"] == 2
    assert rep["slots"]["2"]["saved_tokens"] == 20100 + 60100


def test_warm_turn_is_not_a_reread_and_side_requests_are_skipped():
    rows = [row(1, 20000, 0), row(2, 100, 0), row(3, 20300, 19900)]
    rep = M.analyse(M.group(rows), slots=(1,))
    assert rep["agent_turns"] == 2 and rep["cold_rereads"] == 0 and rep["cold_first_turns"] == 1
