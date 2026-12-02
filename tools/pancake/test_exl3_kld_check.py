"""Tests of tools/pancake/exl3_kld_check.py (LEADS.md Part R XL1 + XL2): synthetic logits only, no engine, no torch, no model.

Run: python3 -I -m pytest -q tools/pancake/test_exl3_kld_check.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exl3_kld_check as K  # noqa: E402


def test_selftest_runs():
    assert K.cmd_selftest(None) == 0


def test_kld_matches_dense_formula_with_tail(tmp_path):
    rng = np.random.default_rng(3)
    V = 120
    items = [("a", [1, 2, 3], list(map(int, rng.integers(0, V, 30))))]
    pos = range(2, 2 + 30)
    ref_l = {p: rng.normal(0, 2.5, V) for p in pos}
    cand_l = {p: ref_l[p] + rng.normal(0, 0.3, V) for p in pos}
    K.write_synth_arm(str(tmp_path / "r.tsv"), items, lambda r, p: ref_l[p], topk=V)       # full list: no tail, no substitution
    K.write_synth_arm(str(tmp_path / "c.tsv"), items, lambda r, p: cand_l[p], topk=V)
    r, c = K.load_arm(str(tmp_path / "r.tsv")), K.load_arm(str(tmp_path / "c.tsv"))
    got = K.compare_arms(r, c)["a"][0]
    sm = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
    dense = np.mean([np.sum(sm(ref_l[p]) * np.log(sm(ref_l[p]) / sm(cand_l[p]))) for p in pos])
    assert abs(got - dense) < 1e-4
    # a short list is a lower bound up to the substitution effect: it must stay close and never negative
    K.write_synth_arm(str(tmp_path / "r8.tsv"), items, lambda r, p: ref_l[p], topk=16)
    K.write_synth_arm(str(tmp_path / "c8.tsv"), items, lambda r, p: cand_l[p], topk=16)
    short = K.compare_arms(K.load_arm(str(tmp_path / "r8.tsv")), K.load_arm(str(tmp_path / "c8.tsv")))["a"][0]
    assert 0 <= short < 3 * dense + 0.05


def test_cli_compare_json(tmp_path, capsys):
    rng = np.random.default_rng(5)
    V = 150
    items = [("q%d" % i, [4, 5], list(map(int, rng.integers(0, V, 25)))) for i in range(10)]
    base = {(r, p): rng.normal(0, 3, V) for r, pr, co in items for p in range(len(pr) - 1, len(pr) + len(co) - 1)}
    for name, s in (("ref", 0.0), ("iq2", 0.5), ("exl3", 0.2)):
        K.write_synth_arm(str(tmp_path / (name + ".tsv")), items, lambda r, p, s=s: base[(r, p)] + (np.random.default_rng(hash((r, p, name)) % 2**32).normal(0, s, V) if s else 0), topk=48)
    out = tmp_path / "o.json"
    sys.argv = ["x", "compare", "--ref", str(tmp_path / "ref.tsv"), "--anchor", "iq2=" + str(tmp_path / "iq2.tsv"),
                "--cand", "exl3=" + str(tmp_path / "exl3.tsv"), "--json", str(out)]
    assert K.main() == 0
    d = json.loads(out.read_text())
    arms = {a["name"]: a for a in d["arms"]}
    assert arms["exl3"]["kld"] < arms["iq2"]["kld"]
    assert arms["exl3"]["vs_anchor"]["verdict"] == "BETTER"
    assert 0.99 <= arms["exl3"]["coverage"] <= 1.0
    assert "TRAPS" in capsys.readouterr().out


def test_missing_topk_refused():
    row = (0, -1.0, 0, -1.0, {})
    try:
        K.kld_position(row, row)
    except ValueError:
        return
    raise AssertionError("an empty top-K list must be refused")
