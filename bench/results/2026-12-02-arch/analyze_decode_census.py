#!/usr/bin/env python3
"""analyze_decode_census.py - decode-window census of a rocprofv3 kernel trace (stage gpuprof2).

    python3 analyze_decode_census.py kernel_trace.csv phases.json [--layers 48] [--wgap-us 1000,500,2000] [--top 25] [--json out.json]

For the decode phases (decode_short, decode32k; others skipped) it prints:
  1. the phase totals (wall, GPU busy = union of all kernel intervals, gap = wall - busy, launches), from analyze_kernel_trace.analyze;
  2. WINDOWS: the busy intervals are cut into decode windows wherever the GPU is idle for at least --wgap-us (first value = the main cut; the others are a
     sensitivity check: the window count must be stable across them, else the cut is not a window boundary).  Per window (median / p90 over windows):
     wall ms, busy ms, gap ms (idle GPU inside the window), launches, and the same per layer (value / --layers: layers is the model's 48, an average, NOT a
     per-layer measurement: the trace has no layer markers);  inter-window idle (host: sampling, drafter, CPU-expert wait between windows) per window;
  3. GAP HISTOGRAM inside windows: idle intervals between consecutive kernels of the union, in buckets <5us, 5-20, 20-100, 100-500, >=500 us: count and total ms.
     Many small gaps (<20 us) = launch latency / small kernels; few big ones (>=100 us) = syncs, waiting for the CPU experts or a copy;
  4. LAUNCHES PER WINDOW BY KERNEL: the top kernels by time with launches per window (a kernel at exactly 48, 36 or 12 per window validates the window count:
     48 layers, 36 GDN, 12 full attention), total ms, share, mean us.
Reading: busy/window versus the ~8-11 ms memory floor says whether the GPU is the limit; gap/window is the launch + sync loss; launches/window x ~5 us is the
pure launch cost.  Compare the stack run (stack) and the control (stock) of the same stage.  No GPU needed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent / "tools" / "pancake" / "box_chains"))
import analyze_kernel_trace as K  # noqa: E402

DECODE = ("decode_short", "decode32k")


def union_list(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else 0.0


def census(trace, ph, wgap_us, layers, top):
    a, b = ph["start_ns"], ph["end_ns"]
    ks = [k for k in trace if a <= k[0] < b]
    out = {"phase": ph["name"], "tokens": ph.get("tokens"), "wall_ms": (b - a) / 1e6, "launches": len(ks)}
    if not ks:
        return out
    u = union_list([(max(s, a), min(e, b)) for s, e, _, _ in ks])
    out["busy_ms"] = sum(e - s for s, e in u) / 1e6
    out["gap_ms"] = out["wall_ms"] - out["busy_ms"]
    res = {}
    for g_us in wgap_us:
        wins, cur = [], [u[0][0], u[0][1]]
        for s, e in u[1:]:
            if s - cur[1] >= g_us * 1000:
                wins.append(tuple(cur))
                cur = [s, e]
            else:
                cur[1] = e
        wins.append(tuple(cur))
        res[g_us] = wins
    main_g = wgap_us[0]
    wins = res[main_g]
    out["window_count_by_wgap_us"] = {str(g): len(w) for g, w in res.items()}
    rows = []
    for i, (ws, we) in enumerate(wins):
        inside = [(max(s, ws), min(e, we)) for s, e, _, _ in ks if s >= ws and s < we]
        busy = sum(e - s for s, e in union_list(inside))
        n = sum(1 for s, e, _, _ in ks if ws <= s < we)
        nxt = wins[i + 1][0] - we if i + 1 < len(wins) else None
        rows.append({"wall_ms": (we - ws) / 1e6, "busy_ms": busy / 1e6, "gap_ms": ((we - ws) - busy) / 1e6, "launches": n,
                     "idle_after_ms": nxt / 1e6 if nxt is not None else None})
    out["windows"] = len(rows)
    for key in ("wall_ms", "busy_ms", "gap_ms", "launches"):
        v = [r[key] for r in rows]
        out[key + "_median"], out[key + "_p90"] = statistics.median(v), pct(v, 0.9)
        out[key + "_per_layer_median"] = out[key + "_median"] / layers
    idle = [r["idle_after_ms"] for r in rows if r["idle_after_ms"] is not None]
    out["idle_between_windows_ms_median"] = statistics.median(idle) if idle else None
    # gap histogram inside windows (idle intervals of the union that are shorter than the window cut)
    edges = [5, 20, 100, 500, float("inf")]
    hist = [[0, 0.0] for _ in edges]
    for (s0, e0), (s1, e1) in zip(u, u[1:]):
        gus = (s1 - e0) / 1000.0
        if gus >= main_g:
            continue
        for j, ed in enumerate(edges):
            if gus < ed:
                hist[j][0] += 1
                hist[j][1] += gus / 1000.0
                break
    out["gap_hist"] = [{"bucket_us": ("<%g" % ed) if j == 0 else ("%g-%g" % (edges[j - 1], ed) if ed != float("inf") else ">=%g" % edges[j - 1]),
                        "count": h[0], "total_ms": h[1], "per_window_count": h[0] / len(rows)} for j, (ed, h) in enumerate(zip(edges, hist))]
    agg = {}
    for s, e, n, q in ks:
        t = agg.setdefault(K.short_name(n), [0, 0])
        t[0] += max(0, e - s)
        t[1] += 1
    tot = sum(v[0] for v in agg.values())
    out["top"] = [{"kernel": n, "total_ms": v[0] / 1e6, "share_pct": 100.0 * v[0] / tot if tot else 0, "launches": v[1],
                   "per_window": v[1] / len(rows), "mean_us": v[0] / v[1] / 1e3}
                  for n, v in sorted(agg.items(), key=lambda kv: -kv[1][0])[:top]]
    return out


def render(r, layers):
    L = []
    if "busy_ms" not in r:
        return "== %s: no kernels in the window" % r["phase"]
    L.append("== %s (%s tokens): wall %.1f ms, GPU busy %.1f ms (%.1f%%), gap %.1f ms, %d launches" % (
        r["phase"], r["tokens"], r["wall_ms"], r["busy_ms"], 100 * r["busy_ms"] / r["wall_ms"], r["gap_ms"], r["launches"]))
    L.append("   windows (idle >= first wgap): %d; count by wgap us: %s  (stable = a real boundary)" % (r["windows"], r["window_count_by_wgap_us"]))
    L.append("   per WINDOW  median / p90: wall %.2f / %.2f ms, busy %.2f / %.2f ms, gap %.2f / %.2f ms, launches %.0f / %.0f; idle between windows median %s ms" % (
        r["wall_ms_median"], r["wall_ms_p90"], r["busy_ms_median"], r["busy_ms_p90"], r["gap_ms_median"], r["gap_ms_p90"], r["launches_median"], r["launches_p90"],
        "%.2f" % r["idle_between_windows_ms_median"] if r["idle_between_windows_ms_median"] is not None else "n/a"))
    L.append("   per LAYER (median window / %d, an average): wall %.3f ms, busy %.3f ms, gap %.3f ms, launches %.1f" % (
        layers, r["wall_ms_per_layer_median"], r["busy_ms_per_layer_median"], r["gap_ms_per_layer_median"], r["launches_per_layer_median"]))
    L.append("   gaps inside windows:   bucket us    count  per window  total ms")
    for h in r["gap_hist"]:
        L.append("                          %-10s %8d %10.1f %9.2f" % (h["bucket_us"], h["count"], h["per_window_count"], h["total_ms"]))
    L.append("   %-52s %9s %6s %9s %10s %8s" % ("kernel", "total ms", "share", "launches", "per window", "mean us"))
    for t in r["top"]:
        L.append("   %-52s %9.2f %5.1f%% %9d %10.1f %8.1f" % (t["kernel"][:52], t["total_ms"], t["share_pct"], t["launches"], t["per_window"], t["mean_us"]))
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trace")
    ap.add_argument("phases")
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--wgap-us", default="1000,500,2000")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    trace = K.load_trace(a.trace)
    wg = [float(x) for x in a.wgap_us.split(",")]
    res = []
    for ph in json.load(open(a.phases))["phases"]:
        if ph["name"] in DECODE:
            r = census(trace, ph, wg, a.layers, a.top)
            res.append(r)
            print(render(r, a.layers))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
