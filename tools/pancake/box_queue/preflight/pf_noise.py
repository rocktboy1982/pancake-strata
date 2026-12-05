#!/usr/bin/env python3
"""pf_noise.py - the stored NOISE FLOOR per pack per day.  stdlib only; reads an abtest jsonl, writes results/noise-floor.json.  PC-written 2026-12-05, NOT RUN on the box.

  python3 pf_noise.py add JSONL PACK [--file results/noise-floor.json] [--day YYYY-MM-DD]   add the base-vs-base measurement of one pack (pf_noise.sh calls this)
  python3 pf_noise.py show [--file F]                                                       print the floors
  python3 pf_noise.py floor PACK CASE [--file F]                                            print the floor of one case in % (exit 1 when there is none)
  python3 pf_noise.py has PACK [--day D] [--file F]                                         exit 0 when an entry of that pack exists for the day (default today)

What the measurement is: the spec of the stage has ONE arm (the base binary / env of the screens of that pack); the harness (tier confirm, --block K --reps K) runs it as TWO engine
starts with K passes each.  Per case this gives: the two start means -> delta% = |m1 - m2| / mean (what a spurious 'gain' between two single starts of the SAME config looks like),
the pass-to-pass SD inside a start (within_sd%), and the pass-0 bias (first measured pass vs the later ones).  The floor of a case = RMS of delta% over the last 5 days' entries of that pack
(one entry has one degree of freedom: pooling days is the only way to a stable number; a single entry is flagged 'n_days 1').
A PROMOTE needs gain > max(0.2%, 2 x floor) (pf_verdict.py).
"""
import argparse, datetime as dt, json, math, os, statistics as st, sys

LONG_DEC = ("longdec10k", "longdec32k", "longdec64k", "longdec100k", "longdec128k")
DEFAULT_FILE = os.path.join(os.environ.get("PF_D", "/home/dan/clone-of-d/pancake-box/leads-test"), "results", "noise-floor.json")


def metric(case):
    return "prompt_tps" if case.startswith("long") and case not in LONG_DEC else "decode_tps"


def starts_of(rows, arm=None):
    """One record per (arm, rep): the last attempt (a redone slow start is replaced), regime-discarded records dropped."""
    best = {}
    for r in rows:
        if arm and r.get("arm") != arm:
            continue
        if (r.get("regime") or {}).get("discarded"):
            continue
        k = (r["arm"], r["rep"])
        if k not in best or r.get("attempt", 0) >= best[k].get("attempt", 0):
            best[k] = r
    return [best[k] for k in sorted(best, key=lambda k: (k[0], k[1]))]


def measure(rows):
    """{case: {...}} from the records of ONE arm (>= 2 starts)."""
    ss = starts_of(rows)
    cases = sorted({x["case"] for r in ss for x in r["rows"]})
    out = {}
    for c in cases:
        key = metric(c)
        per = []
        for r in ss:
            xs = [x for x in r["rows"] if x["case"] == c]
            xs.sort(key=lambda x: x.get("pass", 0))
            per.append([x[key] for x in xs])
        if len(per) < 2 or any(not p for p in per):
            continue
        means = [st.mean(p) for p in per]
        grand = st.mean(means)
        d = 100 * abs(means[0] - means[1]) / grand
        wsd = [100 * st.stdev(p) / st.mean(p) for p in per if len(p) > 2]
        p0 = [100 * (p[0] - st.mean(p[1:])) / st.mean(p[1:]) for p in per if len(p) > 2]
        out[c] = {"mean": round(grand, 2), "delta_pct": round(d, 3), "within_sd_pct": round(st.mean(wsd), 3) if wsd else None,
                  "pass0_bias_pct": round(st.mean(p0), 3) if p0 else None, "n_starts": len(per), "n_passes": [len(p) for p in per]}
    return out


def load(path):
    try:
        d = json.load(open(path, encoding="utf-8"))
        return d if isinstance(d, dict) and "entries" in d else {"version": 1, "entries": {}}
    except (OSError, ValueError):
        return {"version": 1, "entries": {}}


def floors(db, pack, days=5):
    """{case: {"floor_pct": RMS of delta_pct over the last `days` entries, "n_days": n, "pass0_bias_pct": mean}}"""
    ent = (db.get("entries") or {}).get(pack) or {}
    ds = sorted(ent)[-days:]
    out = {}
    for c in {c for d in ds for c in ent[d]["cases"]}:
        v = [ent[d]["cases"][c]["delta_pct"] for d in ds if c in ent[d]["cases"]]
        b = [ent[d]["cases"][c]["pass0_bias_pct"] for d in ds if c in ent[d]["cases"] and ent[d]["cases"][c].get("pass0_bias_pct") is not None]
        out[c] = {"floor_pct": round(math.sqrt(st.mean(x * x for x in v)), 3), "n_days": len(v), "pass0_bias_pct": round(st.mean(b), 3) if b else None}
    return out


def add(jsonl, pack, path, day=None):
    rows = [json.loads(l) for l in open(jsonl, encoding="utf-8") if l.strip()]
    arms = {r["arm"] for r in rows}
    if len(arms) != 1:
        print("pf_noise: the jsonl must hold ONE arm (found %s): is it the noise stage's file?" % sorted(arms))
        return 2
    m = measure(rows)
    if not m:
        print("pf_noise: fewer than 2 starts with data in %s: no floor written" % jsonl)
        return 3
    db = load(path)
    day = day or dt.date.today().isoformat()
    db["entries"].setdefault(pack, {})[day] = {"cases": m, "jsonl": os.path.basename(jsonl)}
    db["floor"] = {p: floors(db, p) for p in db["entries"]}
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(db, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
    for c, v in sorted(m.items()):
        print("NOISE %s %s %s: delta %.2f%% within-SD %s pass0-bias %s (n starts %d)" % (pack, day, c, v["delta_pct"], v["within_sd_pct"], v["pass0_bias_pct"], v["n_starts"]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["add", "show", "floor", "has"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--day")
    a = ap.parse_args(argv)
    if a.cmd == "add":
        if len(a.args) != 2:
            ap.print_help()
            return 2
        return add(a.args[0], a.args[1], a.file, a.day)
    db = load(a.file)
    if a.cmd == "show":
        for p in sorted(db.get("floor") or {}):
            for c, v in sorted(db["floor"][p].items()):
                print("%-24s %-12s floor %6.2f%% (n_days %d, pass0 bias %s)" % (p, c, v["floor_pct"], v["n_days"], v["pass0_bias_pct"]))
        return 0
    if a.cmd == "has":
        if len(a.args) != 1:
            ap.print_help()
            return 2
        return 0 if (a.day or dt.date.today().isoformat()) in ((db.get("entries") or {}).get(a.args[0]) or {}) else 1
    if len(a.args) != 2:
        ap.print_help()
        return 2
    v = (db.get("floor") or {}).get(a.args[0], {}).get(a.args[1])
    if not v:
        return 1
    print(v["floor_pct"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
