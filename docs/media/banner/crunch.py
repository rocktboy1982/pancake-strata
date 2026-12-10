"""Number cruncher for the pancake-strata banner.
Run:  python -I crunch.py numbers.json figures.json
Computes percent gains from raw (before, after), checks each gain against its
null, and writes figures.json, the only input of render.py."""
import json, sys

def pct(before, after):
    return (after / before - 1.0) * 100.0

def main(src, dst):
    d = json.load(open(src, encoding="utf-8"))
    ex = {m["id"]: m for m in d["exact_only"]["metrics"]}
    rows, warn = [], []
    for m in d["full_recipe"]["metrics"]:
        g = pct(m["before"], m["after"])
        if abs(g - m["reported_pct"]) > 0.06:
            sys.exit(f"{m['id']}: computed {g:.2f} differs from ledger {m['reported_pct']}")
        g = m["reported_pct"]  # ledger value, computed from unrounded rates; equals ours within 0.06
        e = ex[m["id"]]
        implied_stock = e["after"] / (1 + e["reported_pct"] / 100)
        drift = (implied_stock / m["before"] - 1) * 100
        row = {
            "id": m["id"], "group": m["group"], "label": m["label"], "unit": m["unit"],
            "before": m["before"], "full_after": m["after"],
            "full_pct": round(g, 1), "full_null": m["null_pct"],
            "full_above_null": g > m["null_pct"],
            "exact_after": e["after"], "exact_pct": e["reported_pct"], "exact_null": e["null_pct"],
            "exact_above_null": e["reported_pct"] > e["null_pct"],
            "exact_implied_stock": round(implied_stock, 1),
            "exact_stock_drift_pct": round(drift, 1),
        }
        for k in ("full", "exact"):
            if not row[k + "_above_null"]:
                warn.append(f"{m['id']}: {k} gain not above null")
        if abs(drift) > 2.5:
            warn.append(f"{m['id']}: exact card stock differs {drift:.1f}% from card2 stock")
        rows.append(row)
    out = {"setup": d["setup"], "rows": rows, "quality": d["quality"], "footer": d["footer"], "warnings": warn}
    json.dump(out, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)
    for r in rows:
        print(f"{r['id']:5} {r['before']:8.1f} -> {r['full_after']:8.1f} {r['full_pct']:+6.1f}% [null {r['full_null']}] "
              f"ok={r['full_above_null']} | exact {r['exact_after']:8.1f} {r['exact_pct']:+5.1f}% [null {r['exact_null']}] "
              f"implied stock {r['exact_implied_stock']} ({r['exact_stock_drift_pct']:+.1f}%)")
    print("WARNINGS:", warn or "none")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
