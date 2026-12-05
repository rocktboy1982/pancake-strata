"""Tests for head_vocab_classes.py (LEADS.md S14 offline half).  Synthetic rows only, no model:  python -m pytest -q tools/pancake/test_head_vocab_classes.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import head_vocab_classes as hv  # noqa: E402
from hot_overlay import row_bytes  # noqa: E402

V, D = 1200, 256
TYPES = [21, 23, 13, 14]


def _data(seed=0):
    rng = np.random.default_rng(seed)
    rows = rng.normal(size=(V, D)).astype(np.float32) * rng.uniform(0.5, 2.0, size=(V, 1)).astype(np.float32)
    probs = 1.0 / np.arange(1, V + 1) ** 1.1          # Zipf
    probs /= probs.sum()
    return rows, probs


def test_proxy_error_falls_with_bits():
    rows, _ = _data()
    e = [hv.rtn_row_error(rows, b).sum() for b in (3, 4, 5, 6)]
    assert e[0] > e[1] > e[2] > e[3] > 0


def test_assignment_respects_the_budget_and_beats_the_uniform_head_at_equal_bytes():
    rows, probs = _data()
    errs = np.stack([hv.rtn_row_error(rows, hv.NOMINAL_BITS[t]) for t in TYPES], 1)
    cb = np.array([row_bytes(t, D) for t in TYPES], np.float64)
    budget = cb[1] * V
    cls = hv.assign(probs[:, None] * errs, cb, budget)
    assert cb[cls].sum() <= budget
    w = probs[:, None] * errs
    assert w[np.arange(V), cls].sum() < w[:, 1].sum()                       # strictly better than all-IQ4_XS at the same bytes
    assert probs[cls >= 2].sum() > probs[cls == 0].sum()                   # the probable rows got the bigger classes
    assert (cls[:50] >= 2).mean() > (cls[-400:] >= 2).mean()                # head of the Zipf curve vs its tail
    assert (hv.assign(probs[:, None] * errs, cb, budget) == cls).all()      # deterministic


def test_table_round_trip_and_refusals(tmp_path):
    cls = np.arange(V) % 4
    p = tmp_path / "t.vcl"
    hv.write_table(p, TYPES, cls, D)
    t, c, d = hv.read_table(p)
    assert t == TYPES and d == D and (c == cls).all()
    b = p.read_bytes()
    for bad in (b"XCL1" + b[4:], b[:-1], b[:10]):
        p.write_bytes(bad)
        with pytest.raises(ValueError):
            hv.read_table(p)


def test_cli_assign_and_eval(tmp_path, capsys):
    rows, probs = _data()
    rp, pp, hp, tp = tmp_path / "r.npy", tmp_path / "p.npy", tmp_path / "h.npy", tmp_path / "t.vcl"
    np.save(rp, rows); np.save(pp, probs)
    np.save(hp, (rows[np.random.default_rng(1).integers(0, 300, size=40)] * 0.9 + 0.05).astype(np.float32))
    assert hv.main(["assign", str(rp), "--probs", str(pp), "--out", str(tp)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["bytes"] <= rep["bytes_all_base"] and rep["weighted_error_ratio"] < 1.0 and rep["label"].startswith("PROXY")
    assert sum(rep["rows_per_class"]) == V
    assert hv.main(["eval", str(tp), str(rp), str(hp)]) == 0
    ev = json.loads(capsys.readouterr().out)
    assert 0.0 <= ev["mixed_classes"]["top1_agreement"] <= 1.0 and ev["mixed_classes"]["mean_kl"] >= 0.0 and "PROXY" in ev["label"]


def test_ids_file_gives_smoothed_unigram_probs(tmp_path, capsys):
    rows, _ = _data()
    rp, ip, tp = tmp_path / "r.npy", tmp_path / "ids.txt", tmp_path / "t.vcl"
    np.save(rp, rows)
    ip.write_text(" ".join(str(i % 40) for i in range(5000)))
    assert hv.main(["assign", str(rp), "--ids", str(ip), "--out", str(tp)]) == 0
    t, c, _ = hv.read_table(tp)
    assert (c[:40] >= 2).all()                           # the 40 seen tokens (all the probability mass) get the 5- and 6-bit classes
    assert (c[40:] <= 1).mean() > 0.9                    # the 1160 unseen ones (equal, tiny smoothed mass) stay in the two small classes
