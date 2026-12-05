#!/usr/bin/env python3
"""pf_seed.py - SEED a noise floor from an EARLIER measured jsonl (no GPU, no engine, no new run).  stdlib only.  PC-written 2026-12-05, NOT RUN on the box.

  python3 pf_seed.py add JSONL PACK --arms a,b,c [--file results/noise-floor.json] [--day YYYY-MM-DD] [--include-discarded] [--all-attempts] [--note TEXT]
  python3 pf_seed.py show JSONL --arms a,b,c [--include-discarded]        print the per-case values and the floor that `add` would store (writes nothing)

WHY: pf_noise.sh needs 2 starts x K passes of the base config (5-30 minutes of GPU per pack, and about 2 HOURS on Ornith whose 32K / 64K cold prefill is minutes per request).
The older screens of the same config already hold several IDENTICAL starts (a base arm, a base-late arm, a warmup arm of the same body): their start-to-start spread IS the noise
floor of the pack.  --arms names those arms (they must be the same configuration; the caller says so, nothing here can prove it).

WHAT IT STORES (same layout as pf_noise.py add, so pf_verdict.py reads it unchanged): per case, from the LAST request of each start (the same row pf_verdict judges in screen1 mode),
the start values v_1..v_n (n >= 2): delta_pct = sqrt(2) x sample-SD(v) / mean(v) x 100.  For n = 2 this is exactly |v1 - v2| / mean, the quantity pf_noise.py stores; for n > 2 it is the
RMS start-to-start delta that a pure-noise pair of starts would show.  Entry fields: seeded true, arms, jsonl, n_starts.  A day that already holds a REAL (non-seeded) pf_noise entry for
the pack is never overwritten (rc 3); a seeded entry of the same day is replaced (idempotent).  The file is written atomically (tmp + os.replace).

ASSUMPTIONS (said, not proven): the seeding starts ran the same config on a possibly different BINARY / ROCm than the screen that will be judged (UNVERIFIED that the noise carries over);
n is 3-4 starts of ONE day (the floor is flagged n_days 1 by pf_verdict's reader).  pf_noise.py `has PACK` is true for a seeded day, so a later pf_noise.sh of that pack on the same day
SKIPs unless PF_NOISE_FORCE=1.
rc: 0 ok | 2 usage / nothing usable | 3 refused (real entry for the day).
"""
import argparse, datetime as dt, json, math, os, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pf_noise as N


def collect(jsonl, arms, include_discarded, all_attempts=False):
    rows = [json.loads(l) for l in open(jsonl, encoding="utf-8") if l.strip()]
    want = [a for a in arms.split(",") if a]
    best = {}
    for r in rows:
        if r.get("arm") not in want:
            continue
        if not include_discarded and (r.get("regime") or {}).get("discarded"):
            continue
        k = (r["arm"], r["rep"], r.get("attempt", 0)) if all_attempts else (r["arm"], r["rep"])
        if k not in best or r.get("attempt", 0) >= best[k].get("attempt", 0):
            best[k] = r
    starts = [best[k] for k in sorted(best, key=lambda k: (want.index(k[0]),) + tuple(k[1:]))]
    per = {}
    for r in starts:
        seen = {}
        for x in r.get("rows", []):
            seen[x["case"]] = x          # last request of the case in this start
        for c, x in seen.items():
            v = x.get(N.metric(c))
            if v is not None:
                per.setdefault(c, []).append(float(v))
    return starts, per


def floors_from(per):
    out = {}
    for c, v in sorted(per.items()):
        if len(v) < 2:
            continue
        m = st.mean(v)
        out[c] = {"mean": round(m, 2), "delta_pct": round(math.sqrt(2) * 100 * st.stdev(v) / m, 3), "within_sd_pct": None, "pass0_bias_pct": None, "n_starts": len(v), "values": [round(x, 2) for x in v]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["add", "show"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--file", default=N.DEFAULT_FILE)
    ap.add_argument("--day")
    ap.add_argument("--include-discarded", action="store_true")
    ap.add_argument("--all-attempts", action="store_true", help="every attempt of a (arm, rep) is a start of its own (a redone start ran the same config again: more samples; use with --include-discarded for starts the regime canary flagged slow)")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    jsonl = a.args[0]
    if not os.path.isfile(jsonl):
        print("pf_seed: %s missing: nothing seeded (the screen will read UNJUDGED; no harm)" % jsonl)
        return 2
    starts, per = collect(jsonl, a.arms, a.include_discarded, a.all_attempts)
    fl = floors_from(per)
    if not fl:
        print("pf_seed: fewer than 2 usable starts of arms %s in %s: nothing seeded" % (a.arms, jsonl))
        return 2
    for c, v in fl.items():
        print("SEED %s %s: n %d values %s mean %.2f floor-equivalent delta %.2f%%" % (a.args[1] if a.cmd == "add" else "-", c, v["n_starts"], v["values"], v["mean"], v["delta_pct"]))
    if a.cmd == "show":
        return 0
    if len(a.args) != 2:
        ap.print_help()
        return 2
    pack = a.args[1]
    day = a.day or dt.date.today().isoformat()
    db = N.load(a.file)
    old = (db["entries"].get(pack) or {}).get(day)
    if old and not old.get("seeded"):
        print("pf_seed: a REAL noise entry of pack %s for %s exists in %s: not overwritten" % (pack, day, a.file))
        return 3
    db["entries"].setdefault(pack, {})[day] = {"cases": {c: {k: v for k, v in d.items() if k != "values"} for c, d in fl.items()}, "jsonl": os.path.basename(jsonl),
                                              "seeded": True, "arms": a.arms.split(","), "note": a.note or "seeded from an earlier run of the same config (pf_seed.py)"}
    db["floor"] = {p: N.floors(db, p) for p in db["entries"]}
    tmp = a.file + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(a.file)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(db, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, a.file)
    print("pf_seed: pack %s day %s seeded from %d start(s) of arms %s -> %s" % (pack, day, len(starts), a.arms, a.file))
    return 0


if __name__ == "__main__":
    sys.exit(main())
