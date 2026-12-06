#!/usr/bin/env python3
"""memstats.py - MEASURED evidence for the box memory policy: how often is an engine start slow, and does it follow the free 2 MiB blocks?

    python3 memstats.py RESDIR [--json out.json]

Per engine start (a STARTDIAG block of a stage stdout file):
  big_gib    from the line before it "WARNING: only N GiB of free RAM in 2 MiB blocks" (no warning = at least 33 GiB, recorded as 99)
  rate       STARTLOAD GiB/s (the pack load); slowload = a SLOWLOAD line (engine not ready after 60 s)
  stall_d    compact_stall_d of STARTDIAG (direct-compaction stalls since the previous start)
  cached_gib page cache at start (STARTDIAG cached_kb)
  kcomp      kcompactd0 share of one core (%) from the rep line's foreign-CPU list of that start
  pref       prefill tok/s of the first cold long prompt of the start (longdec/long 'p' value), pref_ratio vs the file+arm median
Buckets by big_gib: starts, mean rate, % slowload, % starts with rate < 0.8 GiB/s (the regime canary load limit), % starts with prefill ratio < 0.9.
"""
import argparse
import glob
import json
import os
import re
import statistics as S

SD = re.compile(r"^STARTDIAG (\S+) .*?cached_kb=(\d+).*?compact_stall_d=(\S+)")
SL = re.compile(r"^STARTLOAD (\S+) loaded ([\d.]+) GiB at ([\d.]+) GiB/s")
WARN = re.compile(r"only (\d+) GiB of free RAM in 2 MiB blocks")
REPL = re.compile(r"^rep \d+ (\S+)\s+(.*?)\s+foreign CPU (\d+)% (\[.*?\])")
PF = re.compile(r"(long\w*)\s+[\d.]+/([\d.]+)p")
KC = re.compile(r"kcompactd0', (\d+)")


def parse(path):
    starts, cur, big = [], None, 99
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        m = WARN.search(line)
        if m:
            big = int(m.group(1))
            continue
        m = SD.match(line)
        if m:
            cur = {"file": os.path.basename(path), "big_gib": big, "cached_gib": int(m.group(2)) / 1048576,
                   "stall_d": None if m.group(3) == "NA" else int(m.group(3)), "rate": None, "slowload": False, "kcomp": None,
                   "pref": None, "arm": ""}
            starts.append(cur)
            big = 99
            continue
        if cur is None:
            continue
        m = SL.match(line)
        if m:
            cur["rate"] = float(m.group(3))
        elif line.startswith("SLOWLOAD"):
            cur["slowload"] = True
        else:
            m = REPL.match(line)
            if m and cur["arm"] == "":
                cur["arm"] = m.group(1)
                kc = KC.search(m.group(4))
                cur["kcomp"] = int(kc.group(1)) if kc else 0
                p = PF.findall(m.group(2))
                if p:
                    # the last pass of the start: the earlier ones include the cold first pass
                    cur["pref"] = float(p[-1][1])
    return starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("res")
    ap.add_argument("--json")
    a = ap.parse_args()
    allst = []
    for f in sorted(glob.glob(os.path.join(a.res, "*.stdout"))):
        allst += parse(f)
    # prefill reference per (file, arm) is noisy across stages: use the global median of the same long case instead
    prefs = [s["pref"] for s in allst if s["pref"]]
    med = S.median(prefs) if prefs else None
    # per-model medians would be better; the file-level median keeps one model per file
    byfile = {}
    for s in allst:
        if s["pref"]:
            byfile.setdefault(s["file"], []).append(s["pref"])
    for s in allst:
        fm = S.median(byfile[s["file"]]) if s["file"] in byfile else None
        s["pref_ratio"] = s["pref"] / fm if s["pref"] and fm else None
    print("engine starts parsed: %d in %d files" % (len(allst), len(set(s["file"] for s in allst))))
    print("starts with a SLOWLOAD line: %d (%.1f%%); with load rate < 0.8 GiB/s: %d (%.1f%%)" % (
        sum(s["slowload"] for s in allst), 100 * sum(s["slowload"] for s in allst) / len(allst),
        sum(1 for s in allst if s["rate"] and s["rate"] < 0.8), 100 * sum(1 for s in allst if s["rate"] and s["rate"] < 0.8) / len(allst)))
    rates = [s["rate"] for s in allst if s["rate"]]
    print("load rate GiB/s: median %.2f, p10 %.2f, min %.2f" % (S.median(rates), sorted(rates)[len(rates) // 10], min(rates)))
    print()
    print("%-18s %5s %9s %9s %12s %12s %9s %9s" % ("free 2MiB blocks", "n", "rate", "slowload%", "rate<0.8 %", "pref<0.9 %", "kcomp%", "stall_d"))
    for name, lo, hi in (("<5 GiB", 0, 5), ("5-9", 5, 10), ("10-14", 10, 15), ("15-19", 15, 20), ("20-32", 20, 33), (">=33 (no warn)", 33, 1000)):
        b = [s for s in allst if lo <= s["big_gib"] < hi]
        if not b:
            continue
        r = [s["rate"] for s in b if s["rate"]]
        pr = [s for s in b if s["pref_ratio"]]
        kc = [s["kcomp"] for s in b if s["kcomp"] is not None]
        sd = [s["stall_d"] for s in b if s["stall_d"] is not None]
        print("%-18s %5d %9.2f %9.1f %12.1f %12.1f %9.1f %9.1f" % (
            name, len(b), S.mean(r) if r else 0, 100 * sum(s["slowload"] for s in b) / len(b),
            100 * sum(1 for s in b if s["rate"] and s["rate"] < 0.8) / len(b),
            100 * sum(1 for s in pr if s["pref_ratio"] < 0.9) / len(pr) if pr else 0,
            S.mean(kc) if kc else 0, S.mean(sd) if sd else 0))
    # page cache vs big blocks
    print()
    print("cached_gib at start vs free 2 MiB blocks: median cached %.1f GiB (all starts); correlation of cached and big_gib: %s" % (
        S.median(s["cached_gib"] for s in allst), ("%.2f" % corr([s["cached_gib"] for s in allst], [s["big_gib"] for s in allst]))))
    if a.json:
        json.dump(allst, open(a.json, "w"), indent=1)


def corr(x, y):
    if len(x) < 3:
        return float("nan")
    mx, my = S.mean(x), S.mean(y)
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


if __name__ == "__main__":
    main()
