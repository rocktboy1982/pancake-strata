import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import prompt_rows as pr  # noqa: E402


def rec(arm, p, case="long64k", **extra):
    r = {"rep": 1, "arm": arm, "rows": [{"case": "short", "decode_tps": 50.0},
                                         {"case": case, "prompt": 64000, "prompt_tps": p, "decode_tps": 30.0}]}
    r.update(extra)
    return r


def write(tmp_path, recs):
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\ngarbage line\n", encoding="utf-8")
    return str(p)


def test_effect_against_local_base_pair(tmp_path):
    recs = [rec("base", 2000), rec("a", 2100), rec("a", 2100), rec("base", 2000)]
    rows = pr.analyse(pr.load([write(tmp_path, recs)]), "long64k")
    assert len(rows) == 1 and rows[0]["verdict"] == "HIGH" and abs(rows[0]["effect"] - 5.0) < 1e-9 and rows[0]["n"] == 2


def test_negative_and_low(tmp_path):
    recs = [rec("base", 2000), rec("lo", 2010), rec("neg", 1900), rec("base", 2000)]
    by = {r["arm"]: r for r in pr.analyse(pr.load([write(tmp_path, recs)]), "long64k")}
    assert by["lo"]["verdict"] == "LOW" and by["neg"]["verdict"] == "NEGATIVE"


def test_base_drift_is_inconclusive(tmp_path):
    recs = [rec("base", 2000), rec("a", 2300), rec("base", 1700)]
    rows = pr.analyse(pr.load([write(tmp_path, recs)]), "long64k")
    assert rows[0]["verdict"] == "INCONCLUSIVE" and rows[0]["effect"] is None


def test_arm_without_base_on_both_sides_and_slow_records(tmp_path):
    recs = [rec("a", 2100), rec("base", 2000)]
    assert pr.analyse(pr.load([write(tmp_path, recs)]), "long64k")[0]["verdict"] == "INCONCLUSIVE"
    recs = [rec("base", 2000), rec("a", 900, regime={"slow": True}), rec("a", 2100), rec("base", 2000)]
    row = pr.analyse(pr.load([write(tmp_path, recs)]), "long64k")[0]
    assert row["n"] == 1 and row["verdict"] == "HIGH"


def test_cases_and_main(tmp_path, capsys):
    path = write(tmp_path, [rec("base", 2000), rec("a", 2100), rec("base", 2000)])
    assert pr.cases_with_prompt(pr.load([path])) == ["long64k"]
    assert pr.main([path]) == 0
    out = capsys.readouterr().out
    assert "case long64k" in out and "HIGH" in out
    short_only = tmp_path / "s.jsonl"
    short_only.write_text(json.dumps({"arm": "base", "rows": [{"case": "short", "decode_tps": 1.0}]}) + "\n", encoding="utf-8")
    assert pr.main([str(short_only)]) == 1
