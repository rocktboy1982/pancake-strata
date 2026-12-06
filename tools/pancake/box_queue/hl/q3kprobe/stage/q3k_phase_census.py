#!/usr/bin/env python3
"""q3k_phase_census.py TRACE.csv PHASES.json [--phase decode_short] [--arm LABEL] [--top 8]: the Q3_K census of q3k_census.py, cut by the DRIVER'S OWN phase window
(phases.json of q3k_profile_driver.py: CLOCK_MONOTONIC ns, the clock rocprofv3 stamps kernels with) instead of the combine/wait_flag heuristic of gpu_profile.py.
Lives next to q3k_census.py and probes/trace_common.py (the q3kcensus directory on the box).  Prints q3k_census's table and its Q3K_CENSUS machine line.  Reads two files, runs nothing else.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "probes"))
import q3k_census as C  # noqa: E402
import trace_common as tc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("phases")
    ap.add_argument("--phase", default="decode_short")
    ap.add_argument("--arm", default="?")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()
    ph = {p["name"]: p for p in json.load(open(a.phases))["phases"]}
    if a.phase not in ph:
        print("Q3K_CENSUS no phase %s in %s (have %s)" % (a.phase, a.phases, sorted(ph)), file=sys.stderr)
        return 1
    p = ph[a.phase]
    rows = [r for r in tc.load(a.trace) if p["start_ns"] <= r["start"] < p["end_ns"]]
    if not rows:
        print("Q3K_CENSUS no kernels in phase %s" % a.phase, file=sys.stderr)
        return 1
    c = C.census(rows)
    # the phase window is the wall (decode_short = first token .. DONE): census() uses first start .. last end of the rows, which can be slightly narrower
    c["wall"] = max(c["wall"], p["end_ns"] - p["start_ns"])
    print(C.render(c, int(p.get("tokens") or 0), a.arm, a.top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
