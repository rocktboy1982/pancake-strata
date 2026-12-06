#!/usr/bin/env python3
"""tl3.py - where does the test time go?  (MEASURED from run.log + the stage stdout files; read-only, runs anywhere.)

    python3 tl3.py --log run.log --res RESDIR [--since 2026-12-05T00:00:00] [--until ...] [--csv out.csv] [--json out.json]

Per engine start the harness prints (box clock, no gate words needed to read it):
  STARTDIAG <ts> prev_run_s=<alive s of the PREVIOUS engine> gap_s=<previous STARTDIAG -> this one>   (the engine start)
  STARTLOAD <ts> loaded <GiB> at <rate> GiB/s                                                        (arena loaded, engine ready soon)
  SLOWLOAD ... / REGIME-PAUSE ... / REGIME-RECOVERED / REGIME-STILL-SLOW / SETTLE n / PREREAD ...
From these, per stage (stage window = run.log START .. END/FAIL, matched to a stdout file by its first STARTDIAG):
  load_s     STARTLOAD - STARTDIAG   (pack load + engine init)
  alive_s    engine alive time of start k = prev_run_s printed by start k+1 (the last start: stage end - STARTDIAG - tail guess)
  measure_s  alive - load            (warm-up + measured passes + long prefill)
  between_s  gap - alive             (settle, quiet gate, preread wait: the harness idle between two starts)
  redo       a start followed by REGIME-PAUSE is DISCARDED and redone: its whole gap counts as REDO waste
  slow_x     load seconds above the normal load (median of the start loads of the stage) of a SLOWLOAD start
  pre_s      stage START -> first STARTDIAG (quiet wait, preread, config)
  tail_s     last start end -> stage END (scoring, gate arithmetic, summary)
Stages without a STARTDIAG are classed by name (build / ctest / memfix-ret-park / other) and counted whole.
Output: per-stage table, then the ranked time sinks (minutes, % of stage time), over the window.
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import re
import statistics
import sys

TS = "%Y-%m-%d %H:%M:%S"
RUNLINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (START|END|FAIL|INTERRUPT)\b\s*(\S*)")
SD = re.compile(r"^STARTDIAG (\S+) prev_run_s=(\S+) gap_s=(\S+)")
SL = re.compile(r"^STARTLOAD (\S+) loaded ([\d.]+) GiB at ([\d.]+) GiB/s")
PR = re.compile(r"^PREREAD .* ([\d.]+) s[ (:]")
SETTLE = re.compile(r"^SETTLE (\d+)")
QUIET = re.compile(r"quiet after (\d+) s")
REPL = re.compile(r"^rep \d+ (\S+)")


def pt(s):
    return dt.datetime.strptime(s.replace("T", " "), TS)


def stages_from_log(path, since, until):
    """[(name, start, end, kind)] one entry per START..END/FAIL/INTERRUPT segment (a retry is its own segment)."""
    seg, open_ = [], {}
    for line in open(path, errors="replace"):
        m = RUNLINE.match(line)
        if not m:
            continue
        t, k, n = pt(m.group(1)), m.group(2), m.group(3)
        if k == "START":
            open_[n] = t
        elif n in open_:
            seg.append((n, open_.pop(n), t, k))
    seg.sort(key=lambda x: x[1])
    return [s for s in seg if since <= s[1] <= until]


def parse_stdout(path):
    """starts: [{t0, load_s, alive_s(None), gap_s, slow, redo, rate, settle_s, pre_s, label}] in file order."""
    starts, cur = [], None
    pre_acc, quiet_acc = 0.0, 0.0
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        m = SD.match(line)
        if m:
            t0 = pt(m.group(1))
            if cur is not None:
                pr = m.group(2)
                cur["alive_s"] = float(pr) if pr not in ("NA", "") else None
                cur["gap_s"] = (t0 - cur["t0"]).total_seconds()
            cur = {"t0": t0, "load_s": None, "alive_s": None, "gap_s": None, "slow": False, "redo": False, "rate": None,
                   "settle_s": 0.0, "pre_s": pre_acc, "quiet_s": quiet_acc, "label": ""}
            pre_acc, quiet_acc = 0.0, 0.0
            starts.append(cur)
            continue
        m = SL.match(line)
        if m and cur is not None:
            cur["load_s"] = (pt(m.group(1)) - cur["t0"]).total_seconds()
            cur["rate"] = float(m.group(3))
            continue
        m = PR.match(line)
        if m:
            pre_acc += float(m.group(1))
            continue
        m = QUIET.search(line)
        if m:
            quiet_acc += float(m.group(1))
            continue
        if cur is not None:
            if line.startswith("SLOWLOAD"):
                cur["slow"] = True
            elif line.startswith("REGIME-PAUSE"):
                cur["redo"] = True
            else:
                m = SETTLE.match(line)
                if m:
                    cur["settle_s"] += float(m.group(1))
                else:
                    m = REPL.match(line)
                    if m and not cur["label"]:
                        cur["label"] = m.group(1)
    return starts


def first_start(path):
    for line in open(path, errors="replace"):
        m = SD.match(line)
        if m:
            return pt(m.group(1))
    return None


NAME_CLASS = [("build", re.compile(r"make|build|prep|dl$")), ("ctest", re.compile(r"test$")),
              ("memfix/ret/park", re.compile(r"memfix|ret|park|move|mfh|unpark|^gp-mf")),
              ("gate-no-startdiag (KL/quality/kv/task gates, token-forcing, q4base)", re.compile(r"qg\d?$|tg$|tgh$|kvg|kvl|kvw|q2h|q4base|pwr|cfo|klo|cfq|tgo|tgq"))]


def klass(name):
    for k, r in NAME_CLASS:
        if r.search(name):
            return k
    return "other-nonengine"


def analyse(stages, res_files):
    firsts = {}
    for f in res_files:
        t = first_start(f)
        if t:
            firsts[f] = t
    out = []
    for name, b, e, k in stages:
        wall = (e - b).total_seconds()
        row = {"stage": name, "begin": b.strftime("%m-%d %H:%M"), "rc": k, "wall_s": wall, "starts": 0, "load_s": 0.0,
               "slow_x_s": 0.0, "measure_s": 0.0, "between_s": 0.0, "redo_s": 0.0, "pre_s": 0.0, "tail_s": 0.0,
               "unattr_s": 0.0, "class": "", "file": ""}
        match = [f for f, t in firsts.items() if b <= t <= e]
        if not match:
            row["class"] = klass(name)
            row["unattr_s"] = wall
            out.append(row)
            continue
        f = sorted(match, key=lambda x: firsts[x])[0]
        row["file"] = os.path.basename(f)
        row["class"] = "engine"
        st = [s for s in parse_stdout(f) if b <= s["t0"] <= e]
        loads = [s["load_s"] for s in st if s["load_s"] and not s["slow"]]
        normal = statistics.median(loads) if loads else 55.0
        row["starts"] = len(st)
        row["pre_s"] = max(0.0, (st[0]["t0"] - b).total_seconds()) if st else 0.0
        for i, s in enumerate(st):
            last = i == len(st) - 1
            alive = s["alive_s"]
            gap = s["gap_s"]
            load = s["load_s"] if s["load_s"] is not None else 0.0
            if last or alive is None or gap is None:
                end_of = e
                span = (end_of - s["t0"]).total_seconds()
                alive = alive if alive is not None else span
                gap = span
                tail = 0.0
            else:
                tail = 0.0
            between = max(0.0, gap - alive)
            meas = max(0.0, alive - load)
            slow_x = max(0.0, load - normal) if s["slow"] else 0.0
            if s["redo"]:   # discarded start: everything it cost is waste
                row["redo_s"] += gap
            else:
                row["load_s"] += load - slow_x
                row["slow_x_s"] += slow_x
                row["measure_s"] += meas
                row["between_s"] += between
        used = row["load_s"] + row["slow_x_s"] + row["measure_s"] + row["between_s"] + row["redo_s"] + row["pre_s"]
        row["tail_s"] = 0.0
        row["unattr_s"] = max(0.0, wall - used)
        out.append(row)
    return out


SINKS = [("measure_s", "generation / measurement inside an engine (warm-up + passes + long prefill + gate generation)"),
         ("load_s", "engine start: pack load + init at the normal rate"),
         ("between_s", "idle between starts (settle, quiet gate, preread wait)"),
         ("redo_s", "REGIME-PAUSE redo: a whole discarded start"),
         ("slow_x_s", "slow starts: load seconds above the normal load (SLOWLOAD)"),
         ("pre_s", "stage start -> first engine start (preread, config, quiet)"),
         ("unattr_s", "unattributed in engine stages (scoring, summary, last-start tail)")]


def report(rows, gaps_s, void_rc):
    tot_wall = sum(r["wall_s"] for r in rows)
    void = [r for r in rows if r["rc"] != "END"]
    ok = [r for r in rows if r["rc"] == "END"]
    eng = [r for r in ok if r["class"] == "engine"]
    non = [r for r in ok if r["class"] != "engine"]
    print("%-24s %-11s %-4s %6s %3s %6s %6s %6s %6s %6s %6s %6s" % ("stage", "begin", "rc", "wall", "n", "load", "slowx", "meas", "betw", "redo", "pre", "unat"))
    for r in rows:
        if r["class"] != "engine":
            print("%-24s %-11s %-4s %6.1f  -  [%s] %.1f min" % (r["stage"][:24], r["begin"], r["rc"][:4], r["wall_s"] / 60, r["class"], r["wall_s"] / 60))
            continue
        print("%-24s %-11s %-4s %6.1f %3d %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f" % (
            r["stage"][:24], r["begin"], r["rc"][:4], r["wall_s"] / 60, r["starts"], r["load_s"] / 60, r["slow_x_s"] / 60,
            r["measure_s"] / 60, r["between_s"] / 60, r["redo_s"] / 60, r["pre_s"] / 60, r["unattr_s"] / 60))
    print()
    eng_wall = sum(r["wall_s"] for r in eng)
    print("window: %d stage segments, stage time %.2f h (engine stages %.2f h in %d segments with %d engine starts; "
          "non-engine stages %.2f h in %d); gaps between segments %.2f h; failed segments %d = %.2f h" % (
              len(rows), tot_wall / 3600, eng_wall / 3600, len(eng), sum(r["starts"] for r in eng), sum(r["wall_s"] for r in non) / 3600,
              len(non), gaps_s / 3600, sum(1 for r in rows if r["rc"] == "FAIL"), sum(r["wall_s"] for r in rows if r["rc"] == "FAIL") / 3600))
    print()
    print("RANKED TIME SINKS (minutes, MEASURED; share of ALL stage time + gaps; successful segments split by cause, FAIL segments in one VOID line)")
    items = []
    for key, text in SINKS:
        items.append((sum(r[key] for r in eng) / 60, text))
    byk = {}
    for r in non:
        byk[r["class"]] = byk.get(r["class"], 0.0) + r["wall_s"] / 60
    for k, v in byk.items():
        items.append((v, "non-engine stages: " + k))
    items.append((gaps_s / 60, "gaps between stages (queue quiet wait ~96 s each + idle)"))
    items.append((sum(r["wall_s"] for r in void) / 60, "VOID: segments that ended FAIL/INTERRUPT (all classes; incl. %d engine-stage fails with %d starts)" % (
        sum(1 for r in void if r["class"] == "engine"), sum(r["starts"] for r in void))))
    denom = (tot_wall + gaps_s) / 60
    for m, text in sorted(items, key=lambda x: -x[0]):
        print("  %8.1f min  %5.1f%%  %s" % (m, 100 * m / denom if denom else 0, text))
    # void time: failed segments + their share
    print()
    print("FAILED/INTERRUPTED segments (void time): %.1f min; longest: %s" % (
        sum(r["wall_s"] for r in void) / 60, ", ".join("%s %.0f" % (r["stage"], r["wall_s"] / 60) for r in sorted(void, key=lambda r: -r["wall_s"])[:6])))
    nst = sum(r["starts"] for r in eng)
    if nst:
        print("per engine start (mean): load %.0f s, slow excess %.0f s, measure %.0f s, between %.0f s, redo %.0f s" % tuple(
            sum(r[k] for r in eng) / nst for k in ("load_s", "slow_x_s", "measure_s", "between_s", "redo_s")))
    return items


def roles(stages, res_files):
    """Seconds of engine time (gap = whole start incl. load + idle) by the ROLE of the start: warmup arm, base, base-late (drift guard), other arms, discarded redo."""
    tot = {}
    cnt = {}
    for name, b, e, k in stages:
        if k != "END":
            continue
        for f in res_files:
            t0 = first_start(f)
            if not t0 or not (b <= t0 <= e):
                continue
            st = [x for x in parse_stdout(f) if b <= x["t0"] <= e]
            for x in st:
                if x["gap_s"] is None:
                    continue
                lab = x["label"] or "?"
                if x["redo"]:
                    role = "redo (discarded)"
                elif lab.startswith("warmup"):
                    role = "warmup arm"
                elif lab.startswith("base-late") or lab.endswith("-late"):
                    role = "base-late / *-late (drift guard)"
                elif lab.startswith("base") or lab in ("ref", "stock", "q20-stock"):
                    role = "base / ref arm"
                else:
                    role = "candidate arms"
                tot[role] = tot.get(role, 0.0) + x["gap_s"]
                cnt[role] = cnt.get(role, 0) + 1
            break
    print()
    print("ENGINE STARTS BY ROLE (complete starts with a next-start gap; minutes, count, mean s)")
    allt = sum(tot.values()) or 1
    for r, v in sorted(tot.items(), key=lambda x: -x[1]):
        print("  %-34s %7.1f min  %4d starts  %5.0f s each  %4.1f%%" % (r, v / 60, cnt[r], v / cnt[r], 100 * v / allt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--since", default="2026-12-05T00:00:00")
    ap.add_argument("--until", default="2099-01-01T00:00:00")
    ap.add_argument("--json")
    ap.add_argument("--csv")
    a = ap.parse_args()
    since, until = pt(a.since), pt(a.until)
    stages = stages_from_log(a.log, since, until)
    files = glob.glob(os.path.join(a.res, "*.stdout"))
    rows = analyse(stages, files)
    gaps = 0.0
    for i in range(len(stages) - 1):
        g = (stages[i + 1][1] - stages[i][2]).total_seconds()
        if g > 0:
            gaps += g
    items = report(rows, gaps, None)
    roles(stages, files)
    if a.json:
        json.dump({"rows": rows, "sinks": items}, open(a.json, "w"), indent=1)
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
