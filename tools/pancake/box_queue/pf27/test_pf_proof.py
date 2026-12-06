"""Host test of pf_proof.py.  python -m pytest tools/pancake/box_queue/pf27/test_pf_proof.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pf_proof  # noqa: E402

SPECS = Path(__file__).resolve().parents[4] / "bench" / "specs"


def write(tmp, name, lines):
    p = Path(tmp) / name
    p.write_text("\n".join(lines) + "\n")
    return p


LAYOUT = "strata-q36: /m.gguf: 753 tensors (layout checked), 1.65 GiB on the GPU in 0.3 s (x)"
NATIVE = "strata-q36: prompt experts on the native grouped kernels"
RES = "strata-q36: hybrid experts: 130 of 256 per layer in VRAM (9.47 GiB), all"
TIM = "strata-q36: prefill timing (STRATA_Q36_PREFILL_TIMING=1): 31407 tokens in 16 chunks, 1 ms (1 tok/s): x"
SERVE = "strata serve: session 0: prompt 29 tokens = 0 reused + 29 read in 300 ms (96.7 tok/s), 5"
INT8PFG = "strata-q36: prompt experts: 0 of 41 layers on the fused int8 kernels, 21 on our int8 kernels, 20 on MMQ (int8), x"
PFG = "strata-q36: STRATA_Q36_PF_GROUPED=1: 20 of 41 layers have no faster prompt route; x"


def test_real_spec_clean_default_and_pfg():
    spec = SPECS / "1913-pf27-ornith-confirm-32k.json"
    with tempfile.TemporaryDirectory() as tmp:
        d = write(tmp, "orn-def-r0-a0.engine.log", [LAYOUT, NATIVE, RES, TIM, SERVE])
        g = write(tmp, "orn-pfg-r0-a0.engine.log", [LAYOUT, PFG, INT8PFG, RES, TIM, SERVE])
        assert pf_proof.main(["x", str(spec), "--glob-dir", tmp, "orn-def", "orn-pfg"]) == 0
        # the default arm with a PF_GROUPED line = contaminated
        write(tmp, "orn-def-r1-a0.engine.log", [LAYOUT, NATIVE, RES, TIM, SERVE, PFG])
        assert pf_proof.main(["x", str(spec), "--glob-dir", tmp, "orn-def"]) == 7
        # a pfg start that still shows the default route line = contaminated (the route did not change)
        write(tmp, "orn-pfg-r2-a0.engine.log", [LAYOUT, PFG, INT8PFG, RES, TIM, SERVE, NATIVE])
        assert pf_proof.main(["x", str(spec), "orn-pfg", str(Path(tmp) / "orn-pfg-r2-a0.engine.log")]) == 7
        # a pfg start without its proof line = inert
        write(tmp, "orn-pfg-r1-a0.engine.log", [LAYOUT, RES, TIM, SERVE])
        assert pf_proof.main(["x", str(spec), "orn-pfg", str(Path(tmp) / "orn-pfg-r1-a0.engine.log")]) == 7
        assert d.exists() and g.exists()


def test_usage_errors():
    assert pf_proof.main(["x", "nofile.json", "a", "b"]) == 2
    with tempfile.TemporaryDirectory() as tmp:
        spec = SPECS / "1913-pf27-ornith-confirm-32k.json"
        assert pf_proof.main(["x", str(spec), "--glob-dir", tmp, "orn-def"]) == 2     # no log
        assert pf_proof.main(["x", str(spec), "no-such-arm", str(Path(tmp) / "x")]) == 2


def test_switch_patterns_cover_the_switches():
    s = json.loads((SPECS / "1913-pf27-ornith-confirm-32k.json").read_text())
    sw = pf_proof.switch_patterns(s)
    assert any("route census" in p for p in sw) and any("PF_GROUPED" in p for p in sw) and any("FA=1" in p for p in sw) and any("native grouped" in p for p in sw)
