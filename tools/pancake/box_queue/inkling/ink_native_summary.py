"""Summary of ink_bench_native.sh: median / min / max of prefill and decode per (arm, len) from the CSV. stdlib only."""
import csv
import statistics
import sys

rows = list(csv.DictReader(open(sys.argv[1], newline="")))
groups = {}
for r in rows:
    if r["rc"] != "0" or not r["prefill_ppts"]:
        continue
    groups.setdefault((r["arm"], int(r["len"])), []).append((float(r["prefill_ppts"]), float(r["decode_tps"])))
print(f"{'arm':9s} {'prompt':>7s} {'n':>2s} | {'prefill tok/s med (min-max)':>30s} | {'decode tok/s med (min-max)':>28s}")
for (arm, n), v in sorted(groups.items()):
    p = [x[0] for x in v]
    d = [x[1] for x in v]
    print(f"{arm:9s} {n:7d} {len(v):2d} | {statistics.median(p):12.1f} ({min(p):.1f}-{max(p):.1f}) | {statistics.median(d):10.2f} ({min(d):.2f}-{max(d):.2f})")
bad = [r for r in rows if r["rc"] != "0" or not r["prefill_ppts"]]
if bad:
    print(f"{len(bad)} failed run(s): " + ", ".join(f"{r['arm']}/{r['len']}/{r['rep']}" for r in bad))
