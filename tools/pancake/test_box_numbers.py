import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import box_numbers as bn

LOG = """rep 0 arm base (attempt 0)
rep 0 base                 edit 77.9 edit 124.3 longdec32k 61.2/2101p 31407t short 88.4 short 96.9  foreign CPU 2% [('a', 3)]  gpu 1
rep 0 plus-x               edit 48.5 edit 100.0 longdec32k 48.5/1694p 31407t  foreign CPU 3% [('a', 3)]  NOISY
REGIME-PAUSE plus-x: SLOW box state (cold 64K prefill 1694; limits 1900 tok/s / 0.8 GiB/s): idle
rep 0 plus-x               edit 138.0 edit 160.0 longdec32k 65.4/2116p 31407t  foreign CPU 3% [('a', 3)]
REGIME-RECOVERED plus-x: first start prefill 1694
rep 0 base-late            edit 75.2 edit 123.4 longdec32k 58.7/2102p 31407t  foreign CPU 2% [('a', 1)]
"""


def test_parse_and_fast():
    starts, lim = bn.parse_stdout(LOG)
    assert lim == 1900 and len(starts) == 4
    assert starts[0].cases["edit"] == [77.9, 124.3] and starts[0].prefill["longdec32k"] == 2101
    assert starts[1].slow and not starts[2].slow
    fast = bn.fast_rows(starts)
    assert fast["plus-x"].idx == 2
    d = bn.deltas(fast, "base")
    assert round(d["plus-x"]["longdec32k"], 1) == 6.9
    assert round(d["base-late"]["edit"], 1) == -1.8
