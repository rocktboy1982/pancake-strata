#!/usr/bin/env python3
"""q20_order_lint.py - QUEUE ORDERING RULE for the Q2_0 shard return / park cycle.  PC-written 2026-12-05, python3 stdlib, reads files only.

BACKGROUND (MEASURED, run.log 2026-12-05): the Q2_0 first shard (37.6 GB) lives on the HDD as a symlink; a stage that needs it requires  q20ret (HDD -> nvme copy, ~6.2 min, + memfix 0.5)
and, afterwards, q20park (replace by symlink again, ~4.0 min, + memfix 0.4).  One window = ret ... park = ~11 min.  Needing the shard while it is a symlink = the stage refuses at once (rc 2).
RULES (what this lint checks over the PENDING lines of stages.txt, or over the executed order of a run.log with --history):
  Q1  FAIL  a shard-needing stage is placed after a park (or with no ret before it while the shard is parked): it will refuse (rc 2) -- this is exactly gp-q20-qg at 20:18 (0.0 min, but the owner had to re-queue ret2 + qg2 + park2).
  Q2  WARN  a ret that follows a park while a shard-needing stage still sits BEFORE that park's window was closed: i.e. the window was split; the extra ret+park cycle costs ~11 min (MEASURED).  Merge: move the stage into the open window or delay the park.
  Q3  WARN  a park that is followed (before the next ret) by a shard-needing stage that is already queued: the park is too early.
  Q4  WARN  two rets with no park between them (second is redundant), or a park without any ret before it in the same lint range.
  Q5  INFO  every window with its measured cost, and the number of shard-needing stages inside; a window with 0 needers is wasted (~11 min).
  Rule for qinstall / pf_stage: (a) when a shard-needing stage FAILS or is VOIDED while the shard is real, re-queue its rerun INSIDE the open window (directly after it), never behind the park;
  (b) the park is queued only after the LAST pending shard-needing stage of the program; (c) run this lint over the queue after every edit (exit 4 on Q1).
A shard-needing stage: name or command naming q20 as a pack argument (wbg_qg.sh q20, wbg_tg.sh q20, tl_q20*), the Q2_0 shard path, or a name starting gp-q20 / nbtl-q20 / wbg-q20 that is not a ret / park / memfix.
Usage: q20_order_lint.py --stages stages.txt [--state DIR] [--shard parked|real] [--from NAME]        lint the pending lines
       q20_order_lint.py --stages stages.txt --history run.log [--since 'YYYY-MM-DD HH:MM:SS']      lint the order the stages actually ran in
Exit: 0 ok, 3 warnings, 4 a Q1 failure.
"""
import argparse
import datetime
import os
import re
import sys


def classify(name, cmd):
    if "q20ret.sh" in cmd:
        return "ret"
    if "hddpark.sh" in cmd and "Q2_0" in cmd:
        return "park"
    if "memfix" in cmd or re.search(r"(^|-)mf(-|$)", name) or "memfix" in name:
        return "memfix"
    if re.search(r"wbg_(qg|tg)\.sh q20\b|tl_q20|/q20/(?!q20ret|hddpark)|Q2_0-00001-of-00002\.gguf", cmd) or re.match(r"(gp-|nb|wbg-)?(tl-)?q20-|^gp-q20-|^nbtl-q20", name):
        if "hddpark" in cmd or "q20ret" in cmd:
            return "other"
        return "need"
    return "other"


def read_stages(path):
    out = []
    for l in open(path, encoding="utf-8").read().split("\n"):
        if not l.strip() or l.startswith("#"):
            continue
        p = l.split("|", 2)
        if len(p) == 3:
            out.append((p[0], p[2]))
    return out


def lint(seq, shard_state="parked", label=""):
    """seq = [(name, kind)] in order -> (findings [(code, text)], windows)"""
    f = []
    state = shard_state
    windows = []
    cur = None
    last_park = None
    needers_in_window = 0
    for i, (n, k) in enumerate(seq):
        if k == "ret":
            if state == "real":
                f.append(("Q4", "WARN %s: ret while the shard is already real (redundant ~6 min) -- previous window still open" % n))
            if last_park is not None:
                # Q2: a window re-opened after a park: was anything needing the shard queued before the park?
                nxt_park = next((j for j in range(i + 1, len(seq)) if seq[j][1] == "park"), len(seq))
                f.append(("Q2", "WARN %s: ret after park %s: the window was split, extra cycle ~11 min (MEASURED); needers of this second window: %s" % (
                    n, last_park, ",".join(m for m, kk in seq[i + 1:nxt_park] if kk == "need") or "-")))
            state = "real"
            cur = {"ret": n, "park": None, "needers": []}
            windows.append(cur)
        elif k == "park":
            if cur is None:
                f.append(("Q4", "WARN %s: park with no ret before it in this range" % n))
            else:
                cur["park"] = n
            later = [m for m, kk in seq[i + 1:] if kk == "need"]
            nxt_ret = next((j for j in range(i + 1, len(seq)) if seq[j][1] == "ret"), None)
            between = [m for m, kk in (seq[i + 1:nxt_ret] if nxt_ret is not None else seq[i + 1:]) if kk == "need"]
            if between:
                f.append(("Q3", "WARN %s: park too early: shard-needing stage(s) %s are queued after it before the next ret" % (n, ",".join(between))))
            state = "parked"
            last_park = n
            cur = None
        elif k == "need":
            if state != "real":
                f.append(("Q1", "FAIL %s: needs the Q2_0 shard but it is %s here (no ret in front / after a park): the stage will refuse with rc 2" % (n, "parked")))
            elif cur is not None:
                cur["needers"].append(n)
    return f, windows


def pending_seq(stages, state_dir, frm):
    seq = []
    started = frm is None
    for n, c in stages:
        if not started and n == frm:
            started = True
        if not started:
            continue
        if state_dir and (os.path.exists(os.path.join(state_dir, n + ".done")) or os.path.exists(os.path.join(state_dir, n + ".failed"))):
            continue
        k = classify(n, c)
        if k != "other":
            seq.append((n, k))
    return seq


def history_seq(stages, runlog, since):
    cmds = {n: c for n, c in stages}
    t0 = datetime.datetime.strptime(since, "%Y-%m-%d %H:%M:%S") if since else None
    seq, dur = [], {}
    op = {}
    for l in open(runlog, encoding="utf-8", errors="replace"):
        m = re.match(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (START|END|FAIL) (\S+)(?: rc=(\d+))?", l)
        if not m:
            continue
        t = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        if t0 and t < t0:
            continue
        if m.group(2) == "START":
            op[m.group(3)] = t
            k = classify(m.group(3), cmds.get(m.group(3), ""))
            if k != "other" and not (seq and seq[-1][0] == m.group(3) and seq[-1][3] is None):    # a restart right after an interrupt / setup fail is the same event
                seq.append([m.group(3), k, t, None])
        elif m.group(3) in op:
            d = (t - op.pop(m.group(3))).total_seconds() / 60
            if m.group(2) == "END" and m.group(4) == "0":
                dur.setdefault(m.group(3), []).append(d)
                for e in reversed(seq):
                    if e[0] == m.group(3):
                        e[3] = d
                        break
    return seq, dur


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", required=True)
    ap.add_argument("--state")
    ap.add_argument("--shard", default="parked", choices=("parked", "real"))
    ap.add_argument("--from", dest="frm")
    ap.add_argument("--history")
    ap.add_argument("--since")
    a = ap.parse_args(argv)
    stages = read_stages(a.stages)
    if a.history:
        hs, dur = history_seq(stages, a.history, a.since)
        seq = [(n, k) for n, k, t, d in hs]
        f, wins = lint(seq, a.shard)
        print("HISTORY: %d memfix/ret/park/needer starts since %s" % (len(seq), a.since or "start"))
        for n, k, t, d in hs:
            print("  %s %-7s %-16s %s" % (t.strftime("%H:%M"), k, n, ("%.1f min (ok)" % d) if d is not None else "not ok / voided / refused"))
        costs = {k: [] for k in ("ret", "park", "memfix")}
        for n, k, t, d in hs:
            if k in costs and d is not None:
                costs[k].append(d)
        mean = {k: (sum(v) / len(v) if v else 0.0) for k, v in costs.items()}
        print("MEASURED means (rc 0 runs only): ret %.1f min, park %.1f min, memfix %.1f min" % (mean["ret"], mean["park"], mean["memfix"]))
    else:
        seq = pending_seq(stages, a.state, a.frm)
        f, wins = lint(seq, a.shard)
        mean = {"ret": 6.2, "park": 4.0, "memfix": 0.45}
        print("PENDING shard-related stages in order: %s" % (" ".join("%s(%s)" % (n, k) for n, k in seq) or "none"))
    cyc = mean["ret"] + mean["park"] + 2 * mean["memfix"]
    for i, w in enumerate(wins, 1):
        print("Q5 INFO window %d: %s ... %s, needers %s, cost ~%.1f min%s" % (i, w["ret"], w["park"] or "(open)", ",".join(w["needers"]) or "NONE", cyc, "  WASTED: no shard-needing stage inside" if not w["needers"] and w["park"] else ""))
    for code, t in f:
        print("%s %s" % (code, t))
    if len(wins) > 1:
        print("Q5 INFO %d windows = %.1f min of cycle cost; ONE window would cost %.1f min: potential saving %.1f min (ESTIMATE from the measured means)" % (len(wins), len(wins) * cyc, cyc, (len(wins) - 1) * cyc))
    if any(c == "Q1" for c, _ in f):
        return 4
    return 3 if f else 0


if __name__ == "__main__":
    sys.exit(main())
