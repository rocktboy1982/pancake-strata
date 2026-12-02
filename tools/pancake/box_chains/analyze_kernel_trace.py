#!/usr/bin/env python3
"""analyze_kernel_trace.py - top kernels per phase from a rocprofv3 `--kernel-trace` CSV (the clean-exit profile stage, gpu-profile-cleanexit.v1.sh).

    python3 analyze_kernel_trace.py <kernel_trace.csv> <phases.json> [--top 20] [--json out.json]

phases.json is written by profile_driver.py: {"clock": "CLOCK_MONOTONIC ns", "phases": [{"name": "prefill64k", "start_ns": .., "end_ns": ..}, ...]}.
For every phase it prints, over the kernels whose start lies in the phase window: the wall time of the window, the kernel time (sum of durations),
the BUSY time (union of all kernel intervals, queues merged: what the GPU was working), the GAP (wall - busy: launch gaps, host waits, copies without
kernels), the number of launches, and the top N kernels by total time with their share of the kernel time, launches and mean duration (us).
Prefix of a kernel name up to the first '(' or '<' (after dropping '(anonymous namespace)' markers and a leading 'void') is what the table groups by (template arguments of one kernel are summed, `--by full` keeps them).
No GPU needed; tests: python -m pytest -q tools/pancake/test_analyze_kernel_trace.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys

START_KEYS = ("Start_Timestamp", "start_timestamp", "StartTimestamp", "BeginNs", "begin_ns")
END_KEYS = ("End_Timestamp", "end_timestamp", "EndTimestamp", "EndNs", "end_ns")
NAME_KEYS = ("Kernel_Name", "kernel_name", "KernelName", "Name")
QUEUE_KEYS = ("Queue_Id", "queue_id", "Stream_Id", "stream_id")


def pick(row, keys):
    for k in keys:
        if k in row and row[k] != "":
            return row[k]
    return None


_ANON = re.compile(r"\((?:anonymous|anonymous namespace|unnamed)\)|\{(?:anonymous|anonymous namespace|unnamed)\}|<(?:anonymous|anonymous namespace|unnamed)>")
_QUALS = re.compile(r"^(?:(?:__global__|static|inline|extern|const|volatile)\s+)*(?:void\s+)?")


def short_name(name: str, by: str = "short") -> str:
    """Kernel name up to its template arguments / parameter list.  Anonymous-namespace markers inside the qualified name
    ('strata::kernels::(anonymous namespace)::foo<float>(int*)') are dropped first, otherwise the cut at the first '(' or '<'
    leaves only the 'strata::kernels::' prefix and every such kernel lands in one bucket."""
    n = name.strip().strip('"')
    if by == "full":
        return n
    n = _QUALS.sub("", n)
    n = _ANON.sub("", n)
    n = re.sub(r"::{2,}", "::", n).lstrip(":")
    cut = min([i for i in (n.find("("), n.find("<")) if i >= 0] or [len(n)])
    out = n[:cut].strip().rstrip(":")
    return out or n[:60]


def load_trace(path):
    """[(start_ns, end_ns, name, queue)] from the CSV."""
    out = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            s, e, n = pick(row, START_KEYS), pick(row, END_KEYS), pick(row, NAME_KEYS)
            if s is None or e is None or n is None:
                continue
            try:
                out.append((int(s), int(e), n, pick(row, QUEUE_KEYS) or "0"))
            except ValueError:
                continue
    return out


def union_ns(intervals):
    """Total length of the union of (start, end) intervals."""
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def analyze(trace, phases, top=20, by="short"):
    res = []
    for ph in phases:
        a, b = ph["start_ns"], ph["end_ns"]
        ks = [k for k in trace if a <= k[0] < b]
        wall = max(0, b - a)
        kernel_ns = sum(max(0, e - s) for s, e, _, _ in ks)
        busy = union_ns([(max(s, a), min(e, b)) for s, e, _, _ in ks])
        agg = {}
        for s, e, n, q in ks:
            t = agg.setdefault(short_name(n, by), [0, 0])
            t[0] += max(0, e - s)
            t[1] += 1
        rows = sorted(agg.items(), key=lambda kv: -kv[1][0])[:top]
        # inter-kernel gaps on the queue that carries the most kernel time
        by_q = {}
        for s, e, n, q in ks:
            by_q.setdefault(q, []).append((s, e))
        main_q = max(by_q, key=lambda q: sum(e - s for s, e in by_q[q])) if by_q else None
        qgap = 0
        if main_q is not None:
            iv = sorted(by_q[main_q])
            for (s0, e0), (s1, e1) in zip(iv, iv[1:]):
                qgap += max(0, s1 - e0)
        res.append({"phase": ph["name"], "wall_ms": wall / 1e6, "kernel_ms": kernel_ns / 1e6, "busy_ms": busy / 1e6,
                    "gap_ms": (wall - busy) / 1e6, "launches": len(ks), "main_queue": main_q, "main_queue_gap_ms": qgap / 1e6,
                    "top": [{"kernel": n, "total_ms": v[0] / 1e6, "share_pct": 100.0 * v[0] / kernel_ns if kernel_ns else 0.0,
                             "launches": v[1], "mean_us": v[0] / v[1] / 1e3} for n, v in rows]})
    return res


def render(res):
    lines = []
    for r in res:
        lines.append("== phase %s: wall %.1f ms, kernel time %.1f ms, GPU busy %.1f ms (%.1f%% of wall), gap %.1f ms (%.1f%%), %d launches; "
                     "main queue %s: gaps between its kernels %.1f ms" % (
                         r["phase"], r["wall_ms"], r["kernel_ms"], r["busy_ms"], 100 * r["busy_ms"] / r["wall_ms"] if r["wall_ms"] else 0,
                         r["gap_ms"], 100 * r["gap_ms"] / r["wall_ms"] if r["wall_ms"] else 0, r["launches"], r["main_queue"], r["main_queue_gap_ms"]))
        lines.append("   %-58s %10s %7s %9s %10s" % ("kernel", "total ms", "share", "launches", "mean us"))
        for t in r["top"]:
            lines.append("   %-58s %10.2f %6.1f%% %9d %10.1f" % (t["kernel"][:58], t["total_ms"], t["share_pct"], t["launches"], t["mean_us"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trace")
    ap.add_argument("phases")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--by", choices=("short", "full"), default="short")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    phases = json.load(open(a.phases))["phases"]
    res = analyze(load_trace(a.trace), phases, a.top, a.by)
    print(render(res))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
