"""layer_sens.py on synthetic TSVs, the real manifests and a template spec.   python -m pytest tools/pancake/test_layer_sens.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer_sens as S  # noqa: E402
import accept_model as AM  # noqa: E402
from test_accept_model import write_arm  # noqa: E402

FIX = Path(__file__).resolve().parent / "dm_fixtures"


def test_fmt_and_groups():
    assert S.fmt_layers([0, 1, 2, 3, 8]) == "0-3,8"
    assert S.group_layers(10, 4) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert S.group_layers(10, 2, {1, 2, 7}) == [[1, 2], [7]]


def mk_tsv(path, lps, ams, P=2):
    n = len(lps)
    ids = list(range(10, 10 + P + n))
    write_arm(path, {"r": (P, ids, [a if a is not None else ids[P + j] for j, a in enumerate(ams)])})
    # rewrite logprob column
    lines = Path(path).read_text().splitlines()
    out = []
    for j, ln in enumerate(lines):
        f = ln.split("\t")
        f[2] = str(lps[j])
        out.append("\t".join(f))
    Path(path).write_text("\n".join(out) + "\n")


def test_metrics_and_analyze(tmp_path):
    n = 200
    ref = [-0.2] * n
    mk_tsv(tmp_path / "ra.tsv", ref, [None] * n)
    mk_tsv(tmp_path / "rb.tsv", [-0.2005] * n, [None] * n)
    mk_tsv(tmp_path / "g.tsv", [-0.4] * n, [-1 if j % 10 == 0 else None for j in range(n)])
    ra, rb, g = (AM.load_tsv(str(tmp_path / x)) for x in ("ra.tsv", "rb.tsv", "g.tsv"))
    noise, per, sens = S.analyze(ra, rb, {"g": ([4, 5], g)})
    assert abs(noise["nll_gap"] - 0.0005) < 1e-9 and noise["agree_ref_pct"] == 100.0
    m = per["g"]
    assert abs(m["nll_gap"] - 0.2) < 1e-9 and abs(m["mismatch_pct"] - 10.0) < 1e-9 and m["above_noise"]
    assert sens == {"4": 0.1, "5": 0.1}


def test_arms_generates_spec_and_script(tmp_path):
    tpl = {"base": "b.json", "cases": ["short"], "note": "n", "arms": {"ref": {"exe": "x", "env": {}, "args": {"--pack": "P/iq3", "--native": "M/a-00001-of-00002.gguf",
           "--ple-gguf": "M/a-00002-of-00002.gguf"}, "config": {"tokenizer": "P/iq3/tokenizer", "log": "/r/engine-ref.log"}}}}
    (tmp_path / "t.json").write_text(json.dumps(tpl))
    argv = ["arms", "--template", str(tmp_path / "t.json"), "--group", "16", "--src", "iq3", "P/iq3", "M/IQ3_S/a-IQ3_S-00001-of-00002.gguf", "--src", "q20", "P/q20",
            "M/Q2_0/a-Q2_0-00001-of-00002.gguf", "--data", "/d", "--hybrid-tool", "/t/hybrid_pack.py", "--out-spec", str(tmp_path / "o.json"), "--out-script", str(tmp_path / "b.sh")]
    assert S.main(argv) == 0
    spec = json.load(open(tmp_path / "o.json"))
    assert list(spec["arms"]) == ["ref", "dmsens-L0-15", "dmsens-L16-31", "dmsens-L32-47"]
    a = spec["arms"]["dmsens-L16-31"]
    assert a["args"]["--pack"] == "/d/packs/dmsens-L16-31" and a["args"]["--native"].endswith("/a-IQ3_S-00001-of-00002.gguf")
    assert a["args"]["--ple-gguf"].endswith("a-IQ3_S-00002-of-00002.gguf") and a["config"]["log"].endswith("engine-dmsens-L16-31.log")
    sh = (tmp_path / "b.sh").read_text()
    assert "--take q20 16-31" in sh and "--default iq3" in sh and "\r" not in sh


def test_downgrade_plan_on_real_tables():
    _, _, r = __import__("hybrid_pack").parse_manifest((FIX / "iq3_s_native_experts.txt").read_text())
    _, _, l = __import__("hybrid_pack").parse_manifest((FIX / "q2_0_native_experts.txt").read_text())
    sens = {str(i): 0.001 * (i + 1) for i in range(48)}
    sens["7"] = 0.0
    p = S.downgrade_plan(sens, r, l, 4 * 2 ** 30, noise=0.0)
    assert p["freed_bytes"] >= 4 * 2 ** 30 and 7 in p["layers"] and 47 not in p["layers"]
    assert all(512 * (r[x]["blob"] - l[x]["blob"]) > 0 for x in p["layers"])


def test_explicit_named_hybrids(tmp_path):
    tpl = {"base": "b.json", "arms": {"ref": {"exe": "x", "env": {}, "args": {"--pack": "P", "--native": "M/a-00001-of-00002.gguf", "--ple-gguf": "q"},
           "config": {"tokenizer": "t", "log": "/r/engine-ref.log"}}}}
    (tmp_path / "t.json").write_text(json.dumps(tpl))
    argv = ["arms", "--template", str(tmp_path / "t.json"), "--src", "iq3", "P/iq3", "M/a-00001-of-00002.gguf", "--src", "q20", "P/q20", "M/b-00001-of-00002.gguf",
            "--data", "/d", "--hybrid-tool", "/t/h.py", "--out-spec", str(tmp_path / "o.json"), "--out-script", str(tmp_path / "b.sh"),
            "--explicit", "hyb-a=0-7,40", "--explicit", "hyb-b=20-23"]
    assert S.main(argv) == 0
    assert list(json.load(open(tmp_path / "o.json"))["arms"]) == ["ref", "hyb-a", "hyb-b"]
    assert "--take q20 0-7,40" in (tmp_path / "b.sh").read_text()


def test_prior_ranks_the_authors_high_bit_layers_first():
    hp = __import__("hybrid_pack")
    _, _, r = hp.parse_manifest((FIX / "iq3_s_native_experts.txt").read_text())
    _, _, l = hp.parse_manifest((FIX / "q2_0_native_experts.txt").read_text())
    pr = S.prior_from_tables(r, l)
    assert abs(sum(pr.values()) - 1) < 1e-6
    assert pr["47"] == max(pr.values())          # IQ4_XS / IQ4_NL layer: the most bytes above Q2_0
    assert pr["1"] < pr["47"] and pr["21"] > pr["1"]
