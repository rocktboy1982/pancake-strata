import sys, os, pathlib
sys.path.insert(0, os.getcwd())
from strata_control import hipblaslt_tuning as H
T = pathlib.Path(sys.argv[1])
for sub in ("p5", "p4"):
    d = H.resolve(T / sub, ["gfx1100"], environ={})
    print(sub, repr(d.path), "|", d.message, "|", d.level)
