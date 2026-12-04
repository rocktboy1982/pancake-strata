#!/usr/bin/env python3
"""q3k_census.py - the Q3_K GEMV's share of the decode window, from a rocprofv3 kernel trace (the census of the Q3_K kernel work, item 1).

Why a trace and not an engine log: decode runs inside recorded graphs (Verifier::record_window; strata::dispatch::served counts once per CAPTURE,
see dispatch_stats.hpp), so an event pair around a dispatch name would time the capture, not the replays.  rocprofv3 --kernel-trace sees every
replayed kernel; this script cuts the decode window the way tools/pancake/probes/trace_common.py does (first combine / wait_flag kernel to the last,
not before the last prefill kernel) and sorts the kernels into families:

  q3k_wave_fast    rdna_kq_kernel<11, ...>          the wave32 kernel behind STRATA_RDNA_Q3K=1 (unchanged)
  q3k_wave_variant rdna_q3k_kernel<...>             exact / repack / hoist variants (STRATA_RDNA_Q3K=exact, _REPACK, _HOIST)
  q3k_generic      native_q3_k_mmvq_kernel, native_mmvq_multi_kernel / native_mmvq_wave_exact_kernel / b6 rows of Q3KTraits, the Q3_K interleaved kernel
  other            everything else

    python tools/pancake/q3k_census.py TRACE.csv [--tokens N] [--whole] [--top 8] [--bench BENCH.jsonl]
    -> a table plus one machine line:  Q3K_CENSUS arm=<label> wall_ms=.. busy_ms=.. q3k_ms=.. share_busy=.. share_wall=.. calls=.. calls_per_token=.. mean_us=..

READING IT.  share_wall is the most a Q3_K kernel speed-up can ever remove from the decode window (a kernel twice as fast saves share_wall / 2); the
window also holds launch gaps (decode is launch-bound: the GPU wait is ~15 ms against an 8-11 ms byte floor), so the gain of kernel work is bounded by
share_wall, not share_busy.  The profiler slows decode (~1.6x): read shares and counts, not absolute times.  A compile is not a measurement; this
script measures nothing by itself, it parses a trace.  Tests: python -m pytest -q tools/pancake/test_q3k_census.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "probes"))
import trace_common as tc  # noqa: E402

FAMILIES = [
    ("q3k_wave_variant", re.compile(r"rdna_q3k_kernel")),
    ("q3k_wave_fast", re.compile(r"rdna_kq_kernel<\s*11\s*,")),
    ("q3k_generic", re.compile(r"native_q3_k_mmvq_kernel|Q3KTraits|IlQ3K|il_q3k")),
]


def classify(name: str) -> str:
    for fam, rx in FAMILIES:
        if rx.search(name):
            return fam
    return "other"


def census(rows):
    """rows of trace_common.load, already cut to the window -> dict of numbers (ns / counts)."""
    if not rows:
        return None
    wall = rows[-1]["end"] - rows[0]["start"]
    end = max(r["end"] for r in rows)
    wall = max(wall, end - rows[0]["start"])
    busy = sum(r["dur"] for r in rows)
    fam = {}
    for r in rows:
        f = classify(r["name"])
        e = fam.setdefault(f, {"ns": 0, "n": 0, "names": {}})
        e["ns"] += r["dur"]
        e["n"] += 1
        k = re.sub(r"\s+", " ", tc.short(r["name"]))
        e["names"][k] = e["names"].get(k, 0) + r["dur"]
    return {"wall": wall, "busy": busy, "fam": fam, "launches": len(rows)}


def render(c, tokens=0, arm="?", top=8):
    q3 = sum(v["ns"] for f, v in c["fam"].items() if f.startswith("q3k"))
    n3 = sum(v["n"] for f, v in c["fam"].items() if f.startswith("q3k"))
    wall, busy = c["wall"], c["busy"]
    out = [f"decode window: {wall / 1e6:.1f} ms wall, kernels {busy / 1e6:.1f} ms ({100.0 * busy / wall if wall else 0:.0f}% busy), {c['launches']} kernels"
           + (f", {tokens} tokens" if tokens else "")]
    out.append(f"{'family':18s} {'ms':>9s} {'%kernel':>8s} {'%wall':>7s} {'calls':>8s} {'us/call':>8s}")
    for f in ("q3k_wave_fast", "q3k_wave_variant", "q3k_generic", "other"):
        v = c["fam"].get(f)
        if not v:
            continue
        out.append(f"{f:18s} {v['ns'] / 1e6:9.2f} {100.0 * v['ns'] / busy if busy else 0:8.2f} {100.0 * v['ns'] / wall if wall else 0:7.2f} "
                   f"{v['n']:8d} {v['ns'] / v['n'] / 1e3:8.2f}")
    for f in ("q3k_wave_fast", "q3k_wave_variant", "q3k_generic"):
        v = c["fam"].get(f)
        if v:
            for k, ns in sorted(v["names"].items(), key=lambda kv: -kv[1])[:top]:
                out.append(f"    {f}: {k}  {ns / 1e6:.2f} ms")
    sb = 100.0 * q3 / busy if busy else 0.0
    sw = 100.0 * q3 / wall if wall else 0.0
    out.append(f"Q3_K total: {q3 / 1e6:.2f} ms = {sb:.2f}% of kernel time, {sw:.2f}% of the decode window wall time, {n3} calls"
               + (f" ({n3 / tokens:.1f} per token, {q3 / 1e3 / tokens:.1f} us per token)" if tokens else ""))
    out.append(f"bound: a Q3_K kernel that takes half the time removes at most {sw / 2:.2f}% of the decode window; a free one removes {sw:.2f}%")
    out.append("Q3K_CENSUS arm=%s wall_ms=%.1f busy_ms=%.1f q3k_ms=%.2f share_busy=%.2f share_wall=%.2f calls=%d calls_per_token=%s mean_us=%.2f" % (
        arm, wall / 1e6, busy / 1e6, q3 / 1e6, sb, sw, n3, "%.2f" % (n3 / tokens) if tokens else "na", q3 / n3 / 1e3 if n3 else 0.0))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--tokens", type=int, help="decoded tokens in the trace (default: 'new' of the first line of --bench / OUTDIR/bench.jsonl)")
    ap.add_argument("--bench", help="bench.jsonl of the profiled run (default: next to the trace)")
    ap.add_argument("--arm", default=None, help="label for the machine line (default: the trace's directory name)")
    ap.add_argument("--whole", action="store_true", help="the whole trace, not the decode window")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args(argv)
    rows = tc.decode_window(tc.load(a.trace), a.whole)
    if not rows:
        print("Q3K_CENSUS no kernels in the decode window", file=sys.stderr)
        return 1
    tokens = a.tokens
    if tokens is None:
        for p in (a.bench, str(Path(a.trace).parent / "bench.jsonl")):
            try:
                tokens = int(json.loads(open(p).readline())["new"])
                break
            except Exception:
                continue
        tokens = tokens or 0
    c = census(rows)
    print(render(c, tokens, a.arm or Path(a.trace).resolve().parent.name, a.top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
