"""Tests for head_bound_check.py (the offline checker of lead STRATA_HEAD_BOUND_PRUNE): synthetic data only, no GPU, no engine.
Run: python -m pytest tools/pancake/test_head_bound_check.py   (or python tools/pancake/test_head_bound_check.py)"""
import contextlib
import io
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import head_bound_check as H  # noqa: E402


def run(v=4096, n=256, h=6, gap=12.0, seed=3):
    x, _ = H.synth_x(seed, v, n, h, gap, seed + 1)
    return H.run_chunks(H.synth_rows(v, n, seed, chunk=1024), x, [0.5, 0.875], 0.026)


def test_no_bound_ever_loses_the_argmax_across_gaps_and_seeds():
    for seed in (1, 2, 3):
        for gap in (0.0, 4.0, 12.0, 30.0):
            for name, r in run(gap=gap, seed=seed).items():
                assert r["argmax_lost"] == 0, (name, gap, seed)


def test_bitplane_prunes_more_as_the_gap_grows():
    a, b = run(gap=6.0)["bitplane"]["pruned_frac"], run(gap=30.0)["bitplane"]["pruned_frac"]
    assert b > a and b > 0.9


def test_plain_norm_bound_is_weak_at_a_realistic_gap():
    r = run(gap=10.0)
    assert r["cs"]["pruned_frac"] < 0.2          # Cauchy-Schwarz on the whole row: the lead as written does not prune
    assert r["prefix0.5"]["pruned_frac"] < 0.01  # half the dims read, nothing pruned: saves nothing


def test_bitplane_decode_ceiling_is_bounded_by_the_unread_plane():
    # stage 1 reads 146/210 of a Q6_K head whatever the prune rate, so 0.026 * (1 - 146/210) = 0.79 % is the hard ceiling
    for gap in (10.0, 30.0, 1e3):
        assert run(gap=gap)["bitplane"]["decode_gain_ceiling_pct"] <= 0.80


def test_quantizer_round_trip_and_hi_plane_residual():
    w = np.random.default_rng(0).standard_normal((8, 64)).astype(np.float32)
    full, hi = H.planes(w)
    assert np.abs(full - w).max() < 0.05 * np.abs(w).max()   # half a step of the 16-block scale
    assert 0 < np.linalg.norm(full - hi) < 0.3 * np.linalg.norm(full)


def test_logits_mode_reads_a_dump_and_reports(tmp_path):
    v = 1000
    rng = np.random.default_rng(1)
    norms = np.full(v, 1.0)
    np.save(tmp_path / "n.npy", norms)
    logits = rng.standard_normal((2, v)).astype(np.float32)
    logits[:, 7] = 40.0
    with open(tmp_path / "d.bin", "wb") as f:
        f.write(struct.pack("<iiiiq", 0x53474F4C, 2, v, 0, 5))
        f.write(logits.astype("<f4").tobytes())
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        assert H.main(["logits", "--dump", str(tmp_path / "d.bin"), "--norms", str(tmp_path / "n.npy")]) == 0
    assert "bitplane_optimistic" in out.getvalue()


def test_cli_synth_exit_zero():
    with contextlib.redirect_stdout(io.StringIO()):
        assert H.main(["synth", "--vocab", "2048", "--dim", "128", "--hidden", "2"]) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
