"""Tests for hot_overlay.py (LEADS.md S15 offline half).  Pure python, no model, no GPU:  python -m pytest -q tools/pancake/test_hot_overlay.py"""
import json
import re
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hot_overlay as ho  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = [[5, 0, 9, 9, 1, 0], [0] * 6, [2, 2, 2, 7, 0, 2]]   # the same vector as engine/src/core/hot_overlay_test.cpp


def test_blob_bytes_match_the_daily_pack_and_the_candidates():
    assert ho.blob_bytes(42, 42) == 1382400
    assert ho.blob_bytes(42, 6) == 2048000
    assert ho.blob_bytes(8, 8) == 5222400
    assert ho.blob_bytes(12, 6) == 2969600
    assert ho.blob_bytes(30, 30) == 9830400
    assert ho.blob_bytes(42, 13) == 0          # K-quant down: 640 values per row is not a whole number of 256-blocks
    assert ho.blob_bytes(99, 42) == 0
    assert ho.row_bytes(42, 2560) == 720 and ho.row_bytes(42, 640) == 180 and ho.row_bytes(6, 640) == 440


def test_type_table_equals_the_cpp_header():
    src = (ROOT / "engine/include/strata/core/hot_overlay.hpp").read_text()
    cpp = {int(m[1]): (int(m[2]), int(m[3])) for m in re.finditer(r"case (\d+):\s+vals = (\d+);\s+bytes = (\d+);", src)}
    py = {t: (v[0], v[1]) for t, v in ho.TYPES.items()}
    assert cpp == py


def test_golden_selection_vectors_equal_the_cpp_test():
    assert ho.select_per_layer(GOLDEN, 2) == [(0, 2), (0, 3), (2, 0), (2, 3)]
    assert ho.select_budget(GOLDEN, 10, 35) == [(0, 2), (0, 3), (2, 3)]
    assert ho.select_budget(GOLDEN, 10, 5) == []
    assert ho.select_per_layer(GOLDEN, 0) == []


def test_pick_share_and_plan():
    hot = ho.select_per_layer(GOLDEN, 1)
    assert hot == [(0, 2), (2, 3)]
    assert ho.pick_share(GOLDEN, hot) == pytest.approx((9 + 7) / 39)
    p = ho.plan(hot, "down-q5_0", 1382400, slot_bytes=1382400, slots=100)
    assert p["extra_bytes"] == 2 * 665600 and p["slots_displaced"] == 1 and p["slots_displaced_pct"] == 1.0
    assert p["servable_by_existing_kernels"] is True
    assert ho.plan(hot, "bf16", 1382400)["servable_by_existing_kernels"] is False


def test_profile_ranks_become_ordered_counts(tmp_path):
    ranked = [(1, 3), (0, 5), (1, 0)]
    f = tmp_path / "p.bin"
    f.write_bytes(b"STRP" + struct.pack("<5I", 1, 2, 8, len(ranked), len(ranked)) + b"".join(struct.pack("<HH", *r) for r in ranked))
    c = ho.counts_from_profile(f)
    assert ho.select_per_layer(c, 1) == [(0, 5), (1, 3)]


def test_trace_counts(tmp_path):
    rec = lambda layer, ids: struct.pack("<ii", layer, len(ids)) + struct.pack("<%di" % len(ids), *ids) + struct.pack("<%di" % len(ids), *([0] * len(ids)))
    f = tmp_path / "t.bin"
    f.write_bytes(rec(0, [3, 4]) + rec(0, [3, 5]) + rec(1, [7, 7]) + struct.pack("<ii", 0, 99))   # last record is cut: ignored
    c = ho.counts_from_traces([f], n_layers=2, n_expert=8)
    assert c[0][3] == 2 and c[0][4] == 1 and c[1][7] == 2 and sum(map(sum, c)) == 6


# ---- a tiny GGUF (v3) with Q8_0 expert tensors: 2 layers, 4 experts, n_embd 64, n_ff 32
def _tiny_gguf(path, gate_type=8):
    n_embd, n_ff, n_exp = 64, 32, 4
    tensors, blobs, off = [], [], 0
    for layer in range(2):
        for role, shape in (("gate", (n_embd, n_ff, n_exp)), ("up", (n_embd, n_ff, n_exp)), ("down", (n_ff, n_embd, n_exp))):
            typ = gate_type if role != "down" else 8
            nbytes = shape[2] * shape[1] * ho.row_bytes(typ, shape[0])
            data = bytes((layer * 37 + len(blobs) * 11 + i) % 251 for i in range(nbytes))
            tensors.append((f"blk.{layer}.ffn_{role}_exps.weight", shape, typ, off))
            blobs.append(data)
            off += (nbytes + 31) // 32 * 32
    def s(x): return struct.pack("<Q", len(x)) + x.encode()
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0)
    for name, shape, typ, o in tensors:
        head += s(name) + struct.pack("<I", len(shape)) + struct.pack("<%dQ" % len(shape), *shape) + struct.pack("<IQ", typ, o)
    pad = (-len(head)) % 32
    body = b""
    for (name, shape, typ, o), d in zip(tensors, blobs):
        body += d + b"\0" * ((-len(d)) % 32)
    Path(path).write_bytes(head + b"\0" * pad + body)
    return blobs


def test_build_reads_the_experts_of_a_higher_precision_gguf_and_hov1_round_trips(tmp_path):
    src, out = tmp_path / "hq.gguf", tmp_path / "o.hov"
    blobs = _tiny_gguf(src)
    hot = [(0, 1), (1, 3)]
    n = ho.build(hot, str(src), "q8_0", str(out), base_blob=1000, n_layers=2, n_expert=4, n_embd=64, n_ff=32)
    assert n == 2
    h = ho.read_hov1(out)
    assert h["n_layers"] == 2 and h["n_embd"] == 64 and h["base_blob"] == 1000
    raw = out.read_bytes()
    gate_slab = 32 * ho.row_bytes(8, 64)
    down_slab = 64 * ho.row_bytes(8, 32)
    for (layer, e, gu, d, nb, off), (l, ex) in zip(h["entries"], hot):
        assert (layer, e, gu, d) == (l, ex, 8, 8) and nb == 2 * gate_slab + down_slab
        g, u, dn = blobs[layer * 3], blobs[layer * 3 + 1], blobs[layer * 3 + 2]
        want = g[e * gate_slab:(e + 1) * gate_slab] + u[e * gate_slab:(e + 1) * gate_slab] + dn[e * down_slab:(e + 1) * down_slab]
        assert raw[off:off + nb] == want


def test_build_refuses_a_source_of_another_type_and_never_converts(tmp_path):
    src = tmp_path / "hq.gguf"
    _tiny_gguf(src, gate_type=6)    # gate/up are Q5_0, the recipe q8_0 wants Q8_0
    with pytest.raises(SystemExit):
        ho.build([(0, 0)], str(src), "q8_0", str(tmp_path / "o.hov"), 1000, n_layers=2, n_expert=4, n_embd=64, n_ff=32)


def test_hov1_reader_refuses_the_same_mutations_as_the_cpp_parser(tmp_path):
    entries = [(0, 3, 42, 6), (1, 7, 42, 6)]
    ob = ho.blob_bytes(42, 6)
    good = tmp_path / "g.hov"
    ho.write_hov1(good, entries, [b"\1" * ob, b"\2" * ob], 48, 512, 2560, 640, 1382400)
    base = good.read_bytes()
    assert ho.read_hov1(good)["entries"][1][:2] == (1, 7)
    def patch(fmt, at, v):
        b = bytearray(base)
        struct.pack_into(fmt, b, at, v)
        return bytes(b)
    cases = {
        "magic": b"XOV1" + base[4:], "version": patch("<I", 4, 2), "zero layers": patch("<I", 8, 0), "zero experts": patch("<I", 12, 0),
        "count": patch("<I", 24, 48 * 512 + 1), "layer": patch("<H", 32, 48), "expert": patch("<H", 34, 512), "duplicate": bytes(bytearray(patch("<H", 56, 0))[:58]) + struct.pack("<H", 3) + patch("<H", 56, 0)[60:],
        "type": patch("<i", 36, 99), "bytes": patch("<I", 44, 1234), "offset low": patch("<Q", 48, 8), "unaligned": patch("<Q", 48, 129),
        "overlap": patch("<Q", 72, 128), "truncated": base[:-1], "short": base[:20], "table cut": base[:60],
    }
    for name, blob in cases.items():
        p = tmp_path / "m.hov"
        p.write_bytes(blob)
        with pytest.raises(ValueError):
            ho.read_hov1(p)
        assert name


def test_cli_select_prints_a_plan_without_inventing_a_quality_number(tmp_path, capsys):
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"counts": GOLDEN}))
    assert ho.main(["select", "--counts", str(c), "--per-layer", "1", "--recipe", "down-q5_0", "--slot-bytes", "1382400"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["plan"]["entries"] == 2 and "estimate" not in out and out["pick_share"] == pytest.approx(16 / 39, abs=1e-6)
    assert ho.main(["select", "--counts", str(c), "--per-layer", "1", "--recipe", "down-q5_0", "--recovered", "0.5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["estimate"]["label"].startswith("ESTIMATE") and out["estimate"]["removed"] == pytest.approx(16 / 39 * 0.5, abs=1e-6)
