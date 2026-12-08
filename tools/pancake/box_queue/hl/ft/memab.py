#!/usr/bin/env python3
"""memab.py - did a box change (memory policy, early abort, ...) change the share of SLOW engine starts?  MEASURED comparison of two time windows of the stage stdout files.

    python3 memab.py RESDIR --cut 2026-12-07T09:00:00 [--until ...] [--slow 0.8]

A start is SLOW when its pack load ran below --slow GiB/s (MEASURED: 74% of those starts have a slow cold prefill, 5% of the others).  Prints, for starts before / after the cut:
n, slow share, median load rate, and the two-proportion z test.  Baseline 2026-12-04..06: 96 of the 367 starts that printed a load rate (26.2%) were below 0.8 GiB/s, median 0.96 GiB/s.
Reading it: with n >= 100 starts per side a drop from 20% to 10% gives z about 2.3; fewer starts than that cannot show it.
"""
import argparse
import glob
import math
import os
import statistics as S
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tl3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("res")
    ap.add_argument("--cut", required=True)
    ap.add_argument("--until", default="2099-01-01T00:00:00")
    ap.add_argument("--slow", type=float, default=0.8)
    a = ap.parse_args()
    cut, until = tl3.pt(a.cut), tl3.pt(a.until)
    pre, post = [], []
    for f in glob.glob(os.path.join(a.res, "*.stdout")):
        for s in tl3.parse_stdout(f):
            if s["rate"] is None:
                continue
            (pre if s["t0"] < cut else post).append(s["rate"]) if s["t0"] <= until else None
    def line(name, xs):
        if not xs:
            print("%-7s n=0" % name)
            return
        slow = sum(1 for x in xs if x < a.slow)
        print("%-7s n=%4d  slow(<%.1f GiB/s) %4d = %.1f%%  median rate %.2f GiB/s" % (name, len(xs), a.slow, slow, 100 * slow / len(xs), S.median(xs)))
    line("before", pre)
    line("after", post)
    if pre and post:
        p1 = sum(1 for x in pre if x < a.slow) / len(pre)
        p2 = sum(1 for x in post if x < a.slow) / len(post)
        p = (p1 * len(pre) + p2 * len(post)) / (len(pre) + len(post))
        se = math.sqrt(p * (1 - p) * (1 / len(pre) + 1 / len(post))) or 1e-9
        print("difference %.1f pts, z = %.2f (|z| > 2 = a real change at about 5%%)" % (100 * (p2 - p1), (p2 - p1) / se))


if __name__ == "__main__":
    main()
