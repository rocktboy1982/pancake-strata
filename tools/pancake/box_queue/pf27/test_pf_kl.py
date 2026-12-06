"""Host test of pf_kl.py (no GPU: run_engine is replaced by a fake that writes logit dumps).  Needs numpy and q36kv_gate.py (dir in env PF_Q36KV_DIR); skipped without them.

    PF_Q36KV_DIR=/path/to/q36kv python -m pytest tools/pancake/box_queue/pf27/test_pf_kl.py
"""
import os
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
KVDIR = os.environ.get("PF_Q36KV_DIR", "")
if not KVDIR or not (Path(KVDIR) / "q36kv_gate.py").exists():
    pytest.skip("PF_Q36KV_DIR (the q36kv directory with q36kv_gate.py) not set", allow_module_level=True)
sys.path.insert(0, KVDIR)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pf_kl  # noqa: E402
import q36kv_gate as G  # noqa: E402

V, STEPS = 50, 8


class FakeTok:
    def encode(self, text, parse_special=False):
        return [(ord(c) % 200) + 1 for c in text]


def good_log(arm_patterns_text):
    return "\n".join(arm_patterns_text) + "\n"


LINES = {
    "layout": "strata-q36: /m.gguf: 753 tensors (layout checked), 1.65 GiB on the GPU in 0.3 s (x)",
    "native": "strata-q36: prompt experts on the native grouped kernels",
    "res": "strata-q36: hybrid experts: 130 of 256 per layer in VRAM (9.47 GiB), all 18.66 GiB in pinned host memory",
    "prompt": "strata-q36: prompt 4134 tokens in 78838.8 ms (52.4 tok/s), 65 generated in 1331.8 ms (48.8 tok/s)",
    "table": "prefill gemm: hipBLASLt tuning enabled (73 rows, gfx1100, version 100500)",
    "pfg": "strata-q36: STRATA_Q36_PF_GROUPED=1: 20 of 41 layers have no faster prompt route; x",
    "int8pfg": "strata-q36: prompt experts: 0 of 41 layers on the fused int8 kernels, 21 on our int8 kernels, 20 on MMQ (int8), x",
}


def make_fake(tmp, arms_noise, logs):
    rng = np.random.default_rng(1)
    base = rng.normal(size=(STEPS + 1, V)).astype(np.float32) * 3

    def fake(exe, gguf, ids, force, n, dump, ctx, extra_args, env, log):
        arm = "def"
        if env.get("STRATA_Q36_PF_GROUPED") == "1":
            arm = "pfg"
        elif env.get("STRATA_Q36_REQUANT_DOWN") == "1":
            arm = "rq"
        assert "STRATA_Q36_FA" not in env or arm != "def"
        noise = arms_noise.get(arm, 0.0)
        lg = base + noise * np.random.default_rng(7).normal(size=base.shape).astype(np.float32)
        Path(dump).write_bytes(lg.astype(np.float32).tobytes())
        Path(log).write_text(logs[arm])
        return list(map(int, lg[:STEPS].argmax(axis=1))) + [0], logs[arm]
    return fake


def run(tmp, noise, logs, arms_key="orn"):
    corpus = Path(tmp) / "src"
    corpus.mkdir()
    (corpus / "a.py").write_text("x = 1\n" * 4000)
    a = type("A", (), dict(model=arms_key, out=str(Path(tmp) / "out"), exe="fake", gguf="g", lens="64", steps=STEPS, expert_vram=0.0))()
    files = [corpus / "a.py"]
    pf_kl.run_engine = make_fake(tmp, noise, logs)
    return pf_kl.run_probe(a, FakeTok(), files, G, {"STRATA_Q36_FA": "1", "PATH": "x"}, say=lambda s: None)


def test_floor_zero_and_arm_nonzero_and_clean_env():
    with tempfile.TemporaryDirectory() as tmp:
        d = good_log([LINES[k] for k in ("layout", "native", "res", "prompt", "table")])
        logs = {"def": d, "pfg": good_log([LINES[k] for k in ("layout", "pfg", "int8pfg", "res", "prompt", "table")]),
                "rq": good_log([LINES[k] for k in ("layout", "res", "prompt", "table")])}
        res = run(tmp, {"pfg": 0.05, "rq": 0.05}, logs)
        row = res["lens"]["64"]["arms"]
        assert row["def-b"]["mean_kl"] == 0.0 and row["def-b"]["top1"] == 1.0
        assert row["pfg"]["mean_kl"] > 0.0
        assert row["pfg"]["inert"] == [] and row["pfg"]["resident"]["n"] == 130
        assert row["rq"]["inert"], "the rq log lacks its REQUANT line: INERT"
        assert any("INERT" in p for p in res["problems"])
        assert "PASS" not in pf_kl.render(res) and "FAIL" not in pf_kl.render(res)


def test_contamination_detected():
    with tempfile.TemporaryDirectory() as tmp:
        d = good_log([LINES[k] for k in ("layout", "native", "res", "prompt", "table")])
        dirty = d + LINES["pfg"] + "\n"
        logs = {"def": d, "pfg": dirty, "rq": d}
        res = run(tmp, {}, {"def": d, "pfg": good_log([LINES[k] for k in ("layout", "pfg", "int8pfg", "res", "prompt", "table")]), "rq": d})
        assert not [p for p in res["problems"] if "CONTAMINATED" in p and (p.startswith("64:def") or p.startswith("64:pfg"))]
        logs2 = {"def": dirty, "pfg": good_log([LINES[k] for k in ("layout", "pfg", "int8pfg", "res", "prompt", "table")]), "rq": d}
        res2 = run(tmp + "-x" if False else tempfile.mkdtemp(), {}, logs2)
        assert any("CONTAMINATED" in p and p.startswith("64:def") for p in res2["problems"])


def test_arm_env_strips_strata_q36():
    e = pf_kl.arm_env({"STRATA_Q36_FA": "1", "STRATA_OTHER": "2", "PATH": "p"}, {"STRATA_Q36_PF_GROUPED": "1"})
    assert e == {"STRATA_OTHER": "2", "PATH": "p", "STRATA_Q36_PF_GROUPED": "1"}


def test_armsets_match_the_specs():
    import json
    root = Path(__file__).resolve().parents[4] / "bench" / "specs"
    for spec_name, model, mapping in (("1913-pf27-ornith-confirm-32k.json", "orn", {"def": "orn-def", "pfg": "orn-pfg", "rq-fa": "orn-rq-fa"}),
                                      ("1915-pf27-q36-fa-confirm.json", "q36", {"def": "q36-def", "fa": "q36-fa"})):
        spec = json.loads((root / spec_name).read_text())
        for name, env, _proofs in pf_kl.ARMSETS[model]:
            if name in mapping:
                sp_env = {k: v for k, v in spec["arms"][mapping[name]]["env"].items() if k.startswith("STRATA_Q36_") and k != "STRATA_Q36_PREFILL_TIMING"}
                assert sp_env == env, (name, sp_env, env)


def test_arms_subset_runs_only_the_named_arms():
    with tempfile.TemporaryDirectory() as tmp:
        d = good_log([LINES[k] for k in ("layout", "native", "res", "prompt", "table")])
        logs = {"def": d, "pfg": good_log([LINES[k] for k in ("layout", "pfg", "int8pfg", "res", "prompt", "table")]), "rq": d}
        corpus = Path(tmp) / "src"
        corpus.mkdir()
        (corpus / "a.py").write_text("x = 1\n" * 4000)
        a = type("A", (), dict(model="orn", out=str(Path(tmp) / "out"), exe="fake", gguf="g", lens="64", steps=STEPS, expert_vram=0.0, arms="def,pfg"))()
        pf_kl.run_engine = make_fake(tmp, {"pfg": 0.05}, logs)
        res = pf_kl.run_probe(a, FakeTok(), [corpus / "a.py"], G, {"PATH": "x"}, say=lambda s: None)
        assert list(res["lens"]["64"]["arms"]) == ["def", "pfg"] and res["problems"] == []
        a.arms = "pfg"
        with pytest.raises(SystemExit):
            pf_kl.run_probe(a, FakeTok(), [corpus / "a.py"], G, {"PATH": "x"}, say=lambda s: None)
