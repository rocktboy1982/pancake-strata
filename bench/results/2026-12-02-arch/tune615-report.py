#!/usr/bin/env python3
"""tune615-report.py - read a tune_hipblaslt stdout (tune.log) and print, per case, the time of the solution the engine runs today
(bf16 1036 / f16 2106, the solution of the T 8192 row) against the tuner's best at the same T: the exact upper bound of the hipBLASLt table lever.
usage: python3 tune615-report.py tune.log [more logs]      (reads only; no GPU)"""
import re, sys, collections
import os
CUR = {"bf16": int(os.environ.get("TUNE_CUR_BF16", 1036)), "f16": int(os.environ.get("TUNE_CUR_F16", 2106))}   # 100401 ids; on 10.2 the same number is NOT the same kernel: read best vs hipblasGemmEx there
kv = re.compile(r"(\w+)=(\S+)")
cur, best, base = {}, {}, {}
for path in sys.argv[1:]:
    for line in open(path, errors="replace"):
        if not line.startswith(("lt ", "lt_best ", "case ")):
            continue
        d = dict(kv.findall(line))
        key = (d["dtype"], int(d["T"]), int(d["N"]), int(d["K"]), int(d["ldy"]))
        if line.startswith("case "):
            base[key] = float(d["mean_ms"])
        elif line.startswith("lt_best "):
            best[key] = (int(d["solution_id"]), float(d["mean_ms"]))
        elif int(d["solution_id"]) == CUR[d["dtype"]]:
            cur[key] = float(d["mean_ms"])
print(f"{'dtype':5} {'T':>6} {'N':>6} {'K':>6}  cur_ms  best_ms  best_id  gain%  hipblasGemmEx_ms  TFLOPS(best)")
tot_c = tot_b = 0.0
for key in sorted(best):
    dt, T, N, K, ldy = key
    bid, bms = best[key]
    c = cur.get(key)
    flops = 2.0 * T * N * K
    g = f"{100 * (c - bms) / c:5.1f}" if c else "  n/a"
    print(f"{dt:5} {T:6d} {N:6d} {K:6d}  {c if c else float('nan'):6.3f}  {bms:7.3f}  {bid:7d}  {g}  {base.get(key, float('nan')):16.3f}  {flops / bms / 1e9:9.1f}")
    if c:
        tot_c += c; tot_b += bms
if tot_c:
    print(f"sum over cases with the current solution timed: cur {tot_c:.2f} ms, best {tot_b:.2f} ms, gain {100 * (tot_c - tot_b) / tot_c:.1f}%")
print("NOTE: the current solution is only listed if the tuner's heuristic candidates include it; n/a = it was not a candidate at that T.")
