#!/usr/bin/env python3
"""b4_curve.py TRACE.stwt OUTBASE [B4WT] : the per-M WINDOW COST CURVE and EXPERT-UNION counts of the B4 follow-up (spec 1471; read-only; needs numpy; PC 2026-12-04, selftest on a synthetic trace only).
Input of expert-aware draft selection (LEADS AF3 / AF7): what a verify window of M rows costs, and how many DISTINCT experts it makes the cache / PCIe / CPU pool read.
Reads the trace with wtrace.py of the B4 tree (tools/pancake/trace/wtrace.py; B4WT default $B4_WT or the leads-test b4wt), splits it into REQUESTS (a request = windows with non-decreasing positions; a position
that goes back, or a merged prompt window after decode windows, starts the next), classes a request by the position of its first window (1900..2700 = the harness EDIT prompt, 2203 tokens) and prints for the EDIT class (all classes with --all):
  per row count M: windows, mean accepted drafts, mean distinct experts per layer (union), mean union per window (all layers), union / (M x k) (1.0 = no sharing between rows),
                   marginal union of the M-th row (union(M) - union(M-1)), mean / p50 / p90 run_ms, mean wait_ms (GPU-reach wait), mean pool_ms (host expert time), CPU-critical % (pool >= wait),
                   run_ms per produced token (accepted + 1), marginal run_ms of the M-th row
  a placement mix per M: share of entries VRAM / PCIe / peer / CPU / skipped (kind 0 / 1 / 2 / -1 / -2).
and the shipped reports (wtrace.union_hist, wtrace.cpu_critical) for the same windows.  Writes OUTBASE.txt and OUTBASE.json.  A trace written without STRATA_WINDOW_TRACE_TIMING has no ms columns (said so).
  python b4_curve.py TRACE.stwt OUTBASE [B4WT]          python b4_curve.py --selftest"""
import json, os, struct, sys, tempfile
from pathlib import Path

import numpy as np

EDIT_LO, EDIT_HI = 1900, 2700


def load_wtrace(b4wt):
    sys.path.insert(0, str(Path(b4wt) / "tools" / "pancake" / "trace"))
    import wtrace
    return wtrace


def split_requests(tr):
    """A request = a run of windows with non-decreasing sequence positions; a position that goes back, or a merged prompt window (accepted None) after decode windows, starts the next one.
    (Prompt chunks are NOT traced: the trace keeps only windows of up to 255 rows, so a request shows up as its last prompt window, if any, and its decode windows.)
    start_pos = the position of the request's first window (about the prompt length)."""
    reqs, cur, prev_pos, last_decode = [], None, None, False
    for w in tr.windows:
        prompt = w.accepted is None
        back = w.position is not None and prev_pos is not None and w.position < prev_pos
        if cur is None or back or (prompt and last_decode):
            cur = {"start_pos": int(w.position or 0), "prompt_windows": 0, "decode": []}
            reqs.append(cur)
            last_decode = False
        if prompt:
            cur["prompt_windows"] += 1
        else:
            cur["decode"].append(w)
            last_decode = True
        if w.position is not None:
            prev_pos = w.position
    return reqs


def klass(r):
    p = r["start_pos"]
    return "edit" if EDIT_LO <= p <= EDIT_HI else "other"


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else None


def curve(windows):
    by = {}
    for w in windows:
        if not w.layers:
            continue
        m = int(w.rows or 0)
        e = by.setdefault(m, {"w": [], "acc": [], "ul": [], "run": [], "wait": [], "pool": [], "crit": [], "kinds": np.zeros(5, np.int64)})
        us = [len(np.unique(l.ids)) for l in w.layers.values()]
        e["w"].append(w)
        e["ul"].append(float(np.mean(us)))
        if w.accepted is not None:
            e["acc"].append(int(w.accepted))
        if w.run_ms is not None:
            e["run"].append(float(w.run_ms))
        if w.wait_ms is not None and w.pool_ms is not None:
            e["wait"].append(float(w.wait_ms)); e["pool"].append(float(w.pool_ms)); e["crit"].append(w.pool_ms >= w.wait_ms)
        for l in w.layers.values():
            k = l.kind
            e["kinds"] += np.array([(k == 0).sum(), (k == 1).sum(), (k == 2).sum(), (k == -1).sum(), (k == -2).sum()])
    out = {}
    prev = None
    for m in sorted(by):
        e = by[m]
        n = len(e["w"])
        k = int(e["w"][0].layers[next(iter(e["w"][0].layers))].ids.shape[1]) if n else 0
        row = {"M": m, "windows": n, "accepted_mean": float(np.mean(e["acc"])) if e["acc"] else None,
               "union_per_layer": float(np.mean(e["ul"])), "k": k,
               "sharing": float(np.mean(e["ul"]) / (m * k)) if m and k else None,
               "run_ms_mean": float(np.mean(e["run"])) if e["run"] else None, "run_ms_p50": pct(e["run"], 50), "run_ms_p90": pct(e["run"], 90),
               "wait_ms_mean": float(np.mean(e["wait"])) if e["wait"] else None, "pool_ms_mean": float(np.mean(e["pool"])) if e["pool"] else None,
               "cpu_critical_pct": 100.0 * float(np.mean(e["crit"])) if e["crit"] else None}
        row["tokens_mean"] = (row["accepted_mean"] + 1) if row["accepted_mean"] is not None else None
        row["ms_per_token"] = row["run_ms_mean"] / row["tokens_mean"] if row["run_ms_mean"] and row["tokens_mean"] else None
        tot = e["kinds"].sum()
        row["mix_pct"] = {nm: (100.0 * float(c) / tot if tot else None) for nm, c in zip(("vram", "pcie", "peer", "cpu", "skip"), e["kinds"])}
        if prev is not None and m == prev["M"] + 1:
            row["marginal_union_per_layer"] = row["union_per_layer"] - prev["union_per_layer"]
            row["marginal_run_ms"] = (row["run_ms_mean"] - prev["run_ms_mean"]) if row["run_ms_mean"] is not None and prev["run_ms_mean"] is not None else None
        out[m] = row
        prev = row
    return out


def fmt(x, f="%.2f"):
    return "-" if x is None else f % x


def report(tr, wt, label, windows, L, js):
    sub = wt.Trace(tr.n_layers, tr.n_expert, tr.k, windows)
    c = curve(windows)
    timed = any(r["run_ms_mean"] is not None for r in c.values())
    L.append(f"== {label}: {len(windows)} decode windows, {len(c)} distinct row counts" + ("" if timed else "   (NO timing records: ms columns empty; rerun with STRATA_WINDOW_TRACE_TIMING=1)"))
    L.append("   M  windows  acc  union/layer  sharing  marg.union  run_ms(mean/p50/p90)   wait   pool  cpuCrit%  ms/tok  marg.ms   mix% vram/pcie/peer/cpu/skip")
    for m, r in c.items():
        mx = r["mix_pct"]
        L.append("  %2d  %7d  %4s  %10.2f  %7s  %10s  %8s/%6s/%6s  %6s %6s  %8s  %6s  %7s   %s" % (
            m, r["windows"], fmt(r["accepted_mean"], "%.1f"), r["union_per_layer"], fmt(r["sharing"]), fmt(r.get("marginal_union_per_layer")),
            fmt(r["run_ms_mean"], "%.1f"), fmt(r["run_ms_p50"], "%.1f"), fmt(r["run_ms_p90"], "%.1f"), fmt(r["wait_ms_mean"], "%.1f"), fmt(r["pool_ms_mean"], "%.1f"),
            fmt(r["cpu_critical_pct"], "%.0f"), fmt(r["ms_per_token"], "%.2f"), fmt(r.get("marginal_run_ms"), "%.2f"),
            "/".join(fmt(mx[n], "%.0f") for n in ("vram", "pcie", "peer", "cpu", "skip"))))
    L.append("   shipped reports on the same windows:")
    uh = wt.union_hist(sub)
    cc = wt.cpu_critical(sub)
    L.append(f"     union_hist: {uh['windows']} windows, distinct experts per layer {fmt(uh['mean_per_layer'])}, per window {fmt(uh['mean_per_window'], '%.1f')}; per-layer histogram "
             + "  ".join(f"<={b if b != float('inf') else 'more'}: {n}" for b, n in uh["hist"].items()))
    L.append(f"     cpu_critical [{cc['basis']}]: {cc['critical']} of {cc['windows']} = " + fmt(cc["critical_pct"], "%.1f") + "%"
             + (f"; pool = {cc['pool_share_pct']:.1f}% of window wall time" if cc.get("pool_share_pct") is not None else ""))
    L.append("")
    js[label] = {"curve": {str(m): r for m, r in c.items()}, "union_hist": {"windows": uh["windows"], "mean_per_layer": uh["mean_per_layer"], "mean_per_window": uh["mean_per_window"]},
                 "cpu_critical": {k: cc[k] for k in ("basis", "windows", "critical", "critical_pct", "pool_share_pct")}}


def main(path, outbase, b4wt, force_small=False):
    wt = load_wtrace(b4wt)
    if not Path(path).exists() or Path(path).stat().st_size < (1 if force_small else 1024):
        print(f"no usable trace at {path} ({Path(path).stat().st_size if Path(path).exists() else 'absent'} bytes)")
        return 3
    tr = wt.read(path)
    reqs = split_requests(tr)
    L, js = [], {}
    L.append(f"trace {path}: {len(tr.windows)} windows, n_layers {tr.n_layers}, n_expert {tr.n_expert}, k {tr.k}; {len(reqs)} request(s)")
    for i, r in enumerate(reqs):
        L.append(f"  request {i}: first window at position {r['start_pos']} ({r['prompt_windows']} prompt window(s)), {len(r['decode'])} decode windows -> class {klass(r)}")
    L.append("")
    js["requests"] = [{"i": i, "start_pos": r["start_pos"], "decode_windows": len(r["decode"]), "class": klass(r)} for i, r in enumerate(reqs)]
    edit = [w for r in reqs if klass(r) == "edit" for w in r["decode"]]
    if edit:
        report(tr, wt, "EDIT requests (first window at position %d..%d)" % (EDIT_LO, EDIT_HI), edit, L, js)
    else:
        L.append("NO request of the edit class found (start positions outside %d..%d): reporting all decode windows below" % (EDIT_LO, EDIT_HI))
    if "--all" in sys.argv or not edit:
        allw = [w for r in reqs for w in r["decode"]]
        report(tr, wt, "ALL decode windows", allw, L, js)
    Path(outbase + ".txt").write_text("\n".join(L) + "\n")
    json.dump(js, open(outbase + ".json", "w"), indent=1, default=float)
    print("\n".join(L))
    return 0


def selftest():
    wt = load_wtrace(os.environ.get("B4_WT", ""))
    k, nl = 4, 2
    with tempfile.NamedTemporaryFile(delete=False, suffix=".stwt") as f:
        f.write(b"STWT" + struct.pack("<4I", 1, nl, 64, k))
        def window(rows, acc, pos, timing=None):
            f.write(struct.pack("<BBBBqf", 2, rows, acc, 1 if timing else 0, pos, 5.0) + (struct.pack("<3f", *timing) if timing else b""))
            for l in range(nl):
                f.write(struct.pack("<BBBB", 1, l, rows, 0))
                for i in range(rows * k):
                    f.write(struct.pack("<hb", (i // 2 + l) % 40, 0 if i % 3 else -1))
        pos = 2203
        window(40, 255, pos, (1.0, 1.0, 3.0))                      # merged prompt tail window of the edit request
        for rows in (3, 4, 4, 5, 3, 4):
            window(rows, rows - 1, pos, (1.0 + rows * 0.2, 1.5, 6.0 + rows)); pos += rows
        pos = 29
        window(30, 255, pos, (1.0, 1.0, 3.0))                      # a short request: position went back
        for rows in (2, 3):
            window(rows, rows - 1, pos, (1.0, 2.0, 5.0)); pos += rows
        f.flush()
        path = f.name
    base = path[:-5] + "-curve"
    rc = main(path, base, os.environ.get("B4_WT", ""), force_small=True)
    assert rc == 0
    js = json.load(open(base + ".json"))
    assert [r["class"] for r in js["requests"]] == ["edit", "other"], js["requests"]
    key = [k for k in js if k.startswith("EDIT")][0]
    c = js[key]["curve"]
    assert sorted(int(m) for m in c) == [3, 4, 5] and c["4"]["windows"] == 3 and c["3"]["windows"] == 2 and c["5"]["windows"] == 1, c
    assert abs(c["4"]["run_ms_mean"] - 10.0) < 1e-6 and c["4"]["marginal_union_per_layer"] is not None
    assert js[key]["cpu_critical"]["basis"] == "timing"
    for x in (path, base + ".txt", base + ".json"):
        os.unlink(x)
    print("selftest ok")
    return 0


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    if len(a) < 2:
        print(__doc__.split("\n")[0] + "\nusage: b4_curve.py TRACE.stwt OUTBASE [B4WT] [--all]")
        sys.exit(2)
    sys.exit(main(a[0], a[1], a[2] if len(a) > 2 else os.environ.get("B4_WT", "/home/dan/clone-of-d/pancake-box/leads-test/b4wt")))
