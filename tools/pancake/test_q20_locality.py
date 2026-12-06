"""Tests of q20_locality.py on a tiny synthetic --dump-routing trace (2 layers, k = 3, 8 experts)."""
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q20_locality as q  # noqa: E402


def write_trace(path, windows, nl=2, k=3):
    """windows: list of arrays [rows, nl, k] of expert ids; written layer by layer, rows consecutive."""
    with open(path, "wb") as f:
        for w in windows:
            rows = w.shape[0]
            for l in range(nl):
                for r in range(rows):
                    f.write(struct.pack("<ii", l, k))
                    f.write(struct.pack("<%di" % k, *[int(x) for x in w[r, l]]))
                    f.write(struct.pack("<%df" % k, *([0.0] * k)))


def make_windows():
    a = np.array([[[0, 1, 2], [3, 4, 5]]])                                   # 1 row
    b = np.array([[[0, 1, 2], [3, 4, 5]], [[0, 1, 6], [3, 4, 7]]])           # 2 rows
    c = np.array([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]], [[7, 0, 1], [0, 1, 2]]])   # 3 rows
    return [a, b, c]


def test_read_trace_windows(tmp_path):
    p = tmp_path / "t.trace"
    ws = make_windows()
    write_trace(p, ws)
    ids, nl, k, wins = q.read_trace(str(p))
    assert (nl, k) == (2, 3)
    assert ids.shape == (6, 2, 3)
    assert wins == [(0, 1), (1, 2), (3, 3)]
    assert (ids[1:3] == ws[1]).all() and (ids[3:6] == ws[2]).all()


def test_incomplete_window_is_refused(tmp_path):
    p = tmp_path / "t.trace"
    write_trace(p, make_windows())
    raw = p.read_bytes()
    p.write_bytes(raw[:-(8 + 24)])                     # drop the last record
    with pytest.raises(SystemExit):
        q.read_trace(str(p))


def test_hit_rate_and_union(tmp_path):
    p = tmp_path / "t.trace"
    write_trace(p, make_windows())
    ids, nl, k, wins = q.read_trace(str(p))
    mask = np.zeros((2, 8), dtype=bool)
    mask[0, [0, 1, 2]] = True
    mask[1, [3, 4, 5]] = True
    h = q.hit_rate(ids, mask)
    n = ids.shape[0] * nl * k
    manual = sum(mask[l][ids[t, l, j]] for t in range(ids.shape[0]) for l in range(nl) for j in range(k)) / n
    assert h == pytest.approx(manual)
    u, miss = q.union_stats(ids[1:3], mask, 2, 8)     # positions 1,2 (the 2-row window): layer 0 {0,1,2,6}, layer 1 {3,4,5,7}
    assert u == pytest.approx((4 + 4) / 2) and miss == pytest.approx((1 + 1) / 2)


def test_top_pairs_and_profile(tmp_path):
    ids = np.zeros((4, 2, 3), dtype=np.int64)
    ids[:, 0, :] = [0, 1, 2]
    ids[:, 1, :] = [5, 6, 7]
    f = q.freq_table(ids, 2, 8)
    pairs = q.top_pairs(f, 4)
    assert len(pairs) == 4 and f[pairs[:, 0], pairs[:, 1]].min() == 4
    per = q.top_pairs(f, 4, per_layer=True)
    assert sorted(set(per[:, 0].tolist())) == [0, 1] and len(per) == 4
    prof = tmp_path / "p.bin"
    ranked = [(0, 0), (1, 5), (0, 1)]
    with open(prof, "wb") as fh:
        fh.write(b"STRP" + struct.pack("<5I", 1, 2, 8, 3, 3))
        for a, b in ranked:
            fh.write(struct.pack("<HH", a, b))
    got, nl, ne = q.read_profile(str(prof), 2)
    assert got.tolist() == [[0, 0], [1, 5]] and (nl, ne) == (2, 8)
