#!/usr/bin/env python3
"""prefill_regress.py - spec writer and table / decision for bench-prefill-regress.v1.sh (old pancake main against new main, prefill on gfx1100).

  prefill_regress.py spec  --old EXE --new EXE --up EXE --us-src DIR --spec220 FILE --base CONFIG --out SPEC.json [--timing]
      writes an abtest spec: arms old-default, new-default (the flags terminal/data/tuned-flags.json gives gfx1100 at the normal start),
      new-plain (the same binary, no tuned flags = STRATA_TUNED_FLAGS=0), new-updated (the `updated` arm of spec 220, exe replaced),
      and stock-0216 when --up names a binary (use "-" for none); cases long10k, long32k, long64k (prompt tok/s of the engine's own log
      line = the `prompt_tps` field).  --timing: one case (long32k), STRATA_PREFILL_TIMING=1 in every arm (the per-stage line of the engine log).
  prefill_regress.py table --jsonl FILE [--timing-dir DIR] [--ratio-min 0.92] [--stage-grow 0.15]
      prints prompt tok/s per arm and case (mean of the clean runs), ratios against old-default, the per-stage timing comparison, then the
      verdict line: exit 10 = REGRESSION PRESENT ON GFX1100, exit 11 = NOT REPRODUCED ON GFX1100, exit 2 = no usable rows.
The metric is NOT the 'prefill max' of the Monitor card (the fastest of the newest 500 requests of any size, v0.2.16 only): it is a cold prompt of a fixed size."""
import argparse
import glob
import json
import os
import re
import statistics
import sys

CASES = ("long10k", "long32k", "long64k")
ORDER = ["old-default", "stock-0212", "stock-0212-notable", "new-default", "new-plain", "new-updated", "stock-0216", "stock-0216-table"]


def tuned_flags(us_src):
    """env and args the normal start of the new main adds on gfx1100 (the shipped profile), <ROOT> = the source folder."""
    path = os.path.join(us_src, "terminal", "data", "tuned-flags.json")
    data = json.load(open(path, encoding="utf-8-sig"))
    prof = next(p for p in data["profiles"] if p["match"].get("gfx") == "gfx1100")
    env, args = {}, {}
    for f in prof["flags"]:
        val = str(f["value"]).replace("<ROOT>", us_src)
        (env if f["kind"] == "env" else args)[f["name"]] = val
    return env, args


def cmd_spec(a):
    s220 = json.load(open(a.spec220, encoding="utf-8"))
    upd = json.loads(json.dumps(s220["arms"]["updated"]))
    upd["exe"] = a.new
    tenv, targs = tuned_flags(a.us_src)
    arms = {
        "old-default": {"exe": a.old},
        "new-default": {"exe": a.new, "env": tenv, "args": targs},
        "new-plain": {"exe": a.new, "env": {"STRATA_TUNED_FLAGS": "0"}},
        "new-updated": upd,
    }
    if a.up and a.up != "-":
        arms["stock-0216"] = {"exe": a.up}
    if a.st12 and a.st12 != "-":   # v2 chain: stock upstream v0.2.12 (engine 0.1.58), the source the fork's old main contains
        arms["stock-0212"] = {"exe": a.st12}
    if a.table and a.table != "-":   # S1 isolation arms (T-1170): the table switched off on 0212, and switched on by path on 0216
        if a.st12 and a.st12 != "-":
            arms["stock-0212-notable"] = {"exe": a.st12, "env": {"STRATA_HIPBLASLT_TABLE": "off"}}
        if a.up and a.up != "-":
            arms["stock-0216-table"] = {"exe": a.up, "env": {"STRATA_HIPBLASLT_TUNING": a.table}}
    cases, reps = (["long32k"], 1) if a.timing else (list(CASES), 3)
    if a.timing:
        for arm in arms.values():
            arm.setdefault("env", {})["STRATA_PREFILL_TIMING"] = "1"
    spec = {"drift_check": False, "base": a.base, "lossy": True, "prefill": True, "cases": cases, "reps": reps, "arms": arms}
    json.dump(spec, open(a.out, "w"), indent=1)
    print(f"spec {a.out}: arms {', '.join(arms)}; cases {', '.join(cases)}; reps {reps}")
    return 0


def load_runs(path):
    runs = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("clean") is False:
            continue
        for row in rec.get("rows", []):
            if row.get("case") in CASES and row.get("prompt_tps"):
                runs.setdefault((rec["arm"], row["case"]), []).append(float(row["prompt_tps"]))
    return runs


HEAD = re.compile(r"strata prefill timing: (\d+) tokens, GPU timeline ([0-9.]+) ms, wall ([0-9.]+) ms, host staging ([0-9.]+) ms:(.*)")
PHASE = re.compile(r"([A-Za-z0-9+/:\- ]+?) ([0-9]+) \(([0-9.]+)%\)")


def load_timing(tdir):
    """arm -> {stage: ms}: the timing line of the longest prompt in the first engine log of the arm."""
    out = {}
    for f in sorted(glob.glob(os.path.join(tdir, "*.engine.log"))):
        arm = os.path.basename(f).split("-r")[0]
        if arm in out:
            continue
        best = None
        for line in open(f, encoding="utf-8", errors="replace"):
            m = HEAD.search(line)
            if m and (best is None or int(m.group(1)) > best[0]):
                best = (int(m.group(1)), m)
        if best:
            m = best[1]
            st = {"GPU timeline": float(m.group(2)), "wall": float(m.group(3)), "host staging": float(m.group(4))}
            for name, ms, _pct in PHASE.findall(m.group(5)):
                st[name.strip()] = float(ms)
            out[arm] = st
    return out


def cmd_table(a):
    runs = load_runs(a.jsonl)
    if not runs:
        print("no clean prompt rows in", a.jsonl)
        return 2
    arms = sorted({k[0] for k in runs}, key=lambda x: ORDER.index(x) if x in ORDER else 9)
    print("prompt tok/s of a cold prompt (mean of the clean runs, n in brackets)")
    print("%-14s" % "arm" + "".join("%20s" % c for c in CASES))
    mean = {}
    for arm in arms:
        cells = []
        for c in CASES:
            v = runs.get((arm, c), [])
            mean[(arm, c)] = statistics.mean(v) if v else None
            cells.append(("%.1f [%d]" % (mean[(arm, c)], len(v))) if v else "-")
        print("%-14s" % arm + "".join("%20s" % x for x in cells))
    print("ratio against old-default")
    worst = None
    for arm in arms:
        if arm == "old-default":
            continue
        rs = []
        for c in CASES:
            o, n = mean.get(("old-default", c)), mean.get((arm, c))
            rs.append(n / o if o and n else None)
        print("%-14s" % arm + "".join("%20s" % ("%.3f" % r if r else "-") for r in rs))
        if arm in ("new-default", "new-plain"):
            for r in rs:
                if r is not None and (worst is None or r < worst):
                    worst = r
    fs = [(mean.get(("stock-0212", c)), mean.get(("old-default", c))) for c in CASES]
    if any(x and y for x, y in fs):   # v2: is the fork's old main (default flags) the same engine as stock v0.2.12 for prompt reading?
        print("fork-0158 (old-default) against stock-0212: " + ", ".join(
            "%s %.3f" % (c, y / x) if x and y else "%s -" % c for c, (x, y) in zip(CASES, fs)) + "  (1.000 = identical; |diff| < 0.03 = same engine for prefill)")
    grown = []
    if a.timing_dir and os.path.isdir(a.timing_dir):
        t = load_timing(a.timing_dir)
        if "old-default" in t:
            for arm in ("new-default", "new-plain"):
                if arm not in t:
                    continue
                print(f"per-stage ms of one long32k read, {arm} against old-default (stages over 2% of the old GPU timeline)")
                tot = t["old-default"]["GPU timeline"]
                for st, o in sorted(t["old-default"].items(), key=lambda kv: -kv[1]):
                    n = t[arm].get(st)
                    if n is None or o < 0.02 * tot:
                        continue
                    g = n / o - 1.0 if o else 0.0
                    print("  %-28s old %9.0f  new %9.0f  %+6.1f%%" % (st, o, n, 100 * g))
                    if g > a.stage_grow and st not in ("GPU timeline", "wall"):
                        grown.append((arm, st, g))
        else:
            print("no per-stage timing for old-default in", a.timing_dir)
    why = ""
    if worst is not None and worst < a.ratio_min:
        why = f"worst new/old ratio {worst:.3f} < {a.ratio_min}"
    if grown:
        why += ("; " if why else "") + "stage grew > %.0f%%: %s" % (100 * a.stage_grow, ", ".join(f"{s} ({arm}) {100 * g:+.0f}%" for arm, s, g in grown))
    if why:
        print("REGRESSION PRESENT ON GFX1100: run the bisect  [" + why + "]")
        return 10
    print("NOT REPRODUCED ON GFX1100: the cause is likely gfx1200-specific (gfx1100-tuned flags or RDNA4 paths): send the reporter the A/B plan")
    return 11


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spec")
    for k in ("old", "new", "up", "us-src", "spec220", "base", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--st12", default="-", help="stock v0.2.12 binary (bench-prefill-regress.v2.sh); '-' = none")
    s.add_argument("--table", default="-", help="gfx1100 hipBLASLt table path: adds stock-0212-notable and stock-0216-table; '-' = none")
    s.add_argument("--timing", action="store_true")
    t = sub.add_parser("table")
    t.add_argument("--jsonl", required=True)
    t.add_argument("--timing-dir")
    t.add_argument("--ratio-min", type=float, default=0.92)
    t.add_argument("--stage-grow", type=float, default=0.15)
    a = p.parse_args()
    return cmd_spec(a) if a.cmd == "spec" else cmd_table(a)


if __name__ == "__main__":
    sys.exit(main())
