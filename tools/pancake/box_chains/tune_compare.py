#!/usr/bin/env python3
"""tune_compare.py - compare an extended-tuner run (T4: tune-hipblaslt-amd.v1.sh, tune_hipblaslt --measure amd) with the shipped table / the earlier tune.log.

    python tune_compare.py --old-table SHIPPED.txt --new-table candidate-table.txt --new-log tune.log [--old-log OLD_tune.log] [--gate-pct 3]

Per shape (dtype N K ldy T):
  * rows that differ between the two tables (solution id old -> new), and which of them pass the gate (new time more than --gate-pct faster than the old
    solution's time in the SAME new log, i.e. the same timing mode; the old log's time is shown but is a different measurement mode)
  * best_ms ratio old/new (old = the lt_best line of --old-log, new = the lt_best line of --new-log; needs --old-log)
  * TFLOPS per shape from the new log (2*T*N*K / best_ms)
  * the thin-K anomaly: for each (dtype N K ldy) seen at both T=8192 and T=32768, the TFLOPS at each T from the old log and the new log
  * census: rank_json lines (heuristic winner index, whether it is in the heuristic's first 16) and the summary line
Reads text only; no GPU.  Every number printed comes from the files given; nothing is estimated.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import OrderedDict

KEY = r"dtype=(\w+) T=(\d+) N=(\d+) K=(\d+) ldy=(\d+)"


def parse_table(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        p = line.split()
        if not p or p[0].startswith("#") or p[0].startswith("STRATA_HIPBLASLT_TUNING_V") or len(p) < 6:
            continue
        if p[0] in ("bf16", "f16"):
            out[(p[0], int(p[1]), int(p[2]), int(p[3]), int(p[4]))] = int(p[5])   # dtype N K ldy T -> solution
    return out


def tflops(t: int, n: int, k: int, ms: float) -> float:
    return 2.0 * t * n * k / (ms * 1e-3) / 1e12 if ms > 0 else 0.0


def parse_log(text: str) -> dict:
    """-> {'best': {(dtype,N,K,ldy,T): (solution_id, ms)}, 'cands': {key: {solution_id: ms}}, 'rank': [json], 'summary': str|None, 'phases': str|None}"""
    best, cands, rank = {}, {}, []
    summary = phases = None
    for line in text.splitlines():
        m = re.match(r"(lt|lt_best) " + KEY, line)
        if m:
            dt, t, n, k, ld = m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6))
            sid = re.search(r"solution_id=(\d+)", line)
            ms = re.search(r" mean_ms=([\d.]+)", line)
            if not sid or not ms:
                continue
            key = (dt, n, k, ld, t)
            if m.group(1) == "lt_best":
                best[key] = (int(sid.group(1)), float(ms.group(1)))
            else:
                cands.setdefault(key, {})[int(sid.group(1))] = float(ms.group(1))
        elif line.startswith("rank_json="):
            try:
                rank.append(json.loads(line[len("rank_json="):]))
            except ValueError:
                pass
        elif line.startswith("summary "):
            summary = line.strip()
        elif line.startswith("phase_times "):
            phases = line.strip()
    return {"best": best, "cands": cands, "rank": rank, "summary": summary, "phases": phases}


def compare(old_table: dict, new_table: dict, new_log: dict, old_log: dict | None, gate_pct: float) -> dict:
    rows, differ = [], []
    for key in sorted(set(old_table) | set(new_table)):
        o, n = old_table.get(key), new_table.get(key)
        nb = new_log["best"].get(key)
        ob = old_log["best"].get(key) if old_log else None
        old_in_new = new_log["cands"].get(key, {}).get(o) if o is not None else None
        r = {"key": key, "old_sol": o, "new_sol": n, "new_best_ms": nb[1] if nb else None, "old_best_ms": ob[1] if ob else None,
             "old_solution_ms_in_new_log": old_in_new}
        r["ratio_old_over_new"] = (ob[1] / nb[1]) if ob and nb and nb[1] > 0 else None
        r["tflops_new"] = tflops(key[4], key[1], key[2], nb[1]) if nb else None
        r["changed"] = o is not None and n is not None and o != n
        gain = None
        if r["changed"] and old_in_new and nb:
            gain = (old_in_new / nb[1] - 1.0) * 100.0
        r["gain_pct_vs_old_solution"] = gain
        r["passes_gate"] = bool(r["changed"] and gain is not None and gain > gate_pct)
        rows.append(r)
        if r["changed"]:
            differ.append(r)
    anomaly = []
    shapes = OrderedDict()
    for (dt, n, k, ld, t) in set(new_log["best"]) | set(old_log["best"] if old_log else ()):
        shapes.setdefault((dt, n, k, ld), set()).add(t)
    for sk, ts in sorted(shapes.items()):
        if 8192 in ts and 32768 in ts:
            a = {"shape": sk}
            for tag, lg in (("old", old_log), ("new", new_log)):
                if not lg:
                    continue
                for t in (8192, 32768):
                    b = lg["best"].get(sk + (t,))
                    a[f"{tag}_tflops_T{t}"] = tflops(t, sk[1], sk[2], b[1]) if b else None
            anomaly.append(a)
    return {"rows": rows, "differ": differ, "anomaly": anomaly}


def _f(x, spec=".4f"):
    return "-" if x is None else format(x, spec)


def report(res: dict, new_log: dict, gate_pct: float) -> str:
    out = ["# per shape (dtype N K ldy T): old_sol new_sol | old_best_ms new_best_ms ratio(old/new) | TFLOPS(new) | changed gain%vs_old_solution gate"]
    for r in res["rows"]:
        out.append(" ".join(map(str, r["key"])) + f": {r['old_sol']} {r['new_sol']} | {_f(r['old_best_ms'])} {_f(r['new_best_ms'])} {_f(r['ratio_old_over_new'], '.3f')} | "
                   f"{_f(r['tflops_new'], '.2f')} | {'CHANGED' if r['changed'] else 'same'} {_f(r['gain_pct_vs_old_solution'], '.2f')} {'GATE_PASS' if r['passes_gate'] else '-'}")
    out.append(f"# rows differing: {len(res['differ'])}, passing the {gate_pct}% gate: {sum(1 for r in res['differ'] if r['passes_gate'])}")
    out.append("# thin-K anomaly (TFLOPS at T=8192 vs T=32768, same dtype N K ldy)")
    for a in res["anomaly"]:
        out.append(" ".join(map(str, a["shape"])) + ": " + " ".join(f"{k}={_f(v, '.2f')}" for k, v in a.items() if k != "shape"))
    nt = [j for j in new_log["rank"] if not j.get("in_heuristic_top16", True)]
    out.append(f"# census: {len(new_log['rank'])} rank_json lines, {len(nt)} with a winner outside the heuristic top 16")
    for j in nt:
        out.append(f"  non-top16 winner {j.get('dtype')} T={j.get('T')} N={j.get('N')} K={j.get('K')} ldy={j.get('ldy')} heuristic_index={j.get('winner_heuristic_index')}")
    if new_log["summary"]:
        out.append("# " + new_log["summary"])
    if new_log["phases"]:
        out.append("# " + new_log["phases"])
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old-table", required=True)
    ap.add_argument("--new-table", required=True)
    ap.add_argument("--new-log", required=True)
    ap.add_argument("--old-log")
    ap.add_argument("--gate-pct", type=float, default=3.0)
    a = ap.parse_args(argv)
    read = lambda p: open(p, encoding="utf-8", errors="replace").read()
    res = compare(parse_table(read(a.old_table)), parse_table(read(a.new_table)), parse_log(read(a.new_log)),
                  parse_log(read(a.old_log)) if a.old_log else None, a.gate_pct)
    print(report(res, parse_log(read(a.new_log)), a.gate_pct))
    return 0


if __name__ == "__main__":
    sys.exit(main())
