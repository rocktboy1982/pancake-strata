"""q20_hybrid_plan.py on synthetic manifests (no model, no GPU).  python -m pytest tools/pancake/test_q20_hybrid_plan.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q20_hybrid_plan as H  # noqa: E402


def man(blobs, gu=42, d=42):
    return "# strata native experts v3: x\n" + "".join("%d %d %d 0 %d 1 2 3\n" % (l, gu, d, b) for l, b in enumerate(blobs))


def test_parse_and_budget():
    _, base = H.parse_manifest(man([1382400] * 6))
    _, donor = H.parse_manifest(man([2112000, 1971200, 1510400, 2176000, 1382400, 1305600], gu=22, d=20))
    gib = 1 << 30
    p = H.plan(base, donor, None, int(0.5 * gib))
    assert p["uniform_sensitivity"]
    assert p["extra_bytes"] <= int(0.5 * gib)
    # cheapest bytes per layer first: layer 2 (+128,000/expert), then 1
    assert p["layers"][0] == 1 or 2 in p["layers"]
    p2 = H.plan(base, donor, {"0": 5.0, "3": 0.1}, 10 * gib)
    assert p2["layers"] == [0, 3]   # only layers with a positive sensitivity are candidates
    p3 = H.plan(base, donor, {"0": 5.0, "3": 0.1}, int(0.4 * gib))
    assert p3["layers"] == [0] and p3["extra_bytes"] == 512 * (2112000 - 1382400)


def test_hybrid_rows_offsets_and_shard():
    _, base = H.parse_manifest(man([100, 100, 100]))
    _, donor = H.parse_manifest(man([300, 300, 300], gu=22, d=20))
    rows, total = H.hybrid_rows(base, donor, {1}, "donor.gguf")
    assert total == 512 * (100 + 300 + 100)
    f = rows[1].split()
    assert f[1:3] == ["22", "20"] and f[3] == str(512 * 100) and f[-1] == "donor.gguf"
    assert rows[0].split()[1:3] == ["42", "42"] and len(rows[0].split()) == 8


def test_cli(tmp_path, capsys):
    b, d, o = tmp_path / "b.txt", tmp_path / "d.txt", tmp_path / "o.txt"
    b.write_text(man([1382400] * 4)); d.write_text(man([1971200] * 4, gu=22, d=20))
    assert H.main(["--base", str(b), "--donor", str(d), "--extra-gib", "0.5", "--manifest", str(o)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_layers"] >= 1 and o.read_text().startswith("# strata native experts v3")
