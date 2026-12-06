#!/usr/bin/env python3
"""packplan.py - PURE planner: how many model-pack / engine "windows" does the pending queue have, what would regrouping save, and the exact box commands.

    python3 packplan.py --stages stages.txt --state state_ls.txt [--runlog run.log] [--map pack_map.json] [--json out.json]

Reads (never writes): the stage list, the state listing (names of state/*.done|.failed|.running|.go), run.log (stage durations).
Output: the pending order with a pack label per stage, the windows per pack (maximal runs of the same pack, ignoring non-engine stages),
the MEASURED cost of one extra window, the saving of the stable regrouping, and the exact commands (DRY-RUN FIRST) of the EXISTING, box-tested mover
$D/hl/reorder_queue.py (it permutes pending lines among their own slots, never moves a running / marked / earlier-than-running line, writes a backup, has --undo).
This tool does NOT reorder anything itself: a queue file can only be changed by qinstall (insert-only) or reorder_queue.py (permute-with-undo).

Cost model (parameters MEASURED from run.log / stage stdout 2026-12-05/06, see README-ft.txt):
  engine start in a new pack vs a warm one: first-start load excess -3.5 s (median -2.0 s, 40 stages), PREREAD before the first start 2.7 s  -> ~0.1 min
  nbmemfix-*: 0.4-0.5 min each (one per switch that needs it)
  Q2_0 return + park: 6.1 + 4.0 = 10.1 min per window; Inkling unpark 1.9 + park 0.3..2.0 = ~3 min per window
"""
import argparse
import datetime as dt
import json
import os
import re
import statistics as S
import sys

COST_MIN = {"default": 0.1 + 0.4, "q20": 10.1, "ink": 3.0}
DEFAULT_MAP = [
    # (regex on stage name, pack)   first match wins; "" = transparent (build / memfix / probe: no engine of its own)
    (r"^nbmemfix|memfix", ""),
    (r"^nbmake|^q4mk|^q4dmk|^q4xmk|^nbmake-q4x|build|prep|^kn27rb", ""),
    (r"ink", "ink"),
    (r"^pf27.*o$|pf27orn|-orn", "orn"),
    (r"q36|^pf27.*q$|pf27fa", "q36"),
    (r"q4", "q4"),
    (r"q20|q2h|tlpark|tlret", "q20"),
    (r"^nbtrn|^nbtl|iq2|nbs1|nbgdn|nbkn|nbft-stack|nbft-iq2", "iq2"),
    (r"iq3", "iq3"),
]


def pack_of(name, rules):
    for rx, p in rules:
        if re.search(rx, name):
            return p
    return "?"


def read_stages(path):
    out = []
    for l in open(path, errors="replace"):
        l = l.rstrip("\n")
        if not l.strip() or l.startswith("#"):
            continue
        out.append(l.split("|")[0])
    return out


def durations(runlog):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tl3
    seg = tl3.stages_from_log(runlog, dt.datetime(2026, 11, 1), dt.datetime(2099, 1, 1))
    d = {}
    for n, b, e, k in seg:
        if k == "END":
            d.setdefault(n, []).append((e - b).total_seconds() / 60)
    return {n: S.median(v) for n, v in d.items()}


def family(n):
    return re.sub(r"(\d+[a-z]?|-[a-z]\d?)$", "", n)


def est(n, dur):
    if n in dur:
        return dur[n], "own"
    for suffix in ("b", "2", "3"):
        if n.endswith(suffix) and n[:-len(suffix)] in dur:
            return dur[n[:-len(suffix)]], "of " + n[:-len(suffix)]
    fam = [v for k, v in dur.items() if family(k) == family(n) and family(n)]
    if fam:
        return S.median(fam), "family"
    return 20.0, "default 20"


def windows(seq):
    """[(pack, [names])] maximal runs of the same pack; stages with pack '' are transparent."""
    w = []
    for n, p in seq:
        if p == "":
            continue
        if w and w[-1][0] == p:
            w[-1][1].append(n)
        else:
            w.append((p, [n]))
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True)
    ap.add_argument("--state", required=True, help="file with the names in $D/state (one per line: NAME.done / NAME.failed / ...)")
    ap.add_argument("--runlog")
    ap.add_argument("--map")
    ap.add_argument("--json")
    a = ap.parse_args()
    rules = DEFAULT_MAP
    if a.map:
        rules = [(r[0], r[1]) for r in json.load(open(a.map))]
    st = set(l.strip() for l in open(a.state))
    names = read_stages(a.stages)
    pend = [n for n in names if not any(n + s in st for s in (".done", ".failed"))]
    dur = durations(a.runlog) if a.runlog else {}
    seq = [(n, pack_of(n, rules)) for n in pend]
    total, rows = 0.0, []
    for n, p in seq:
        m, src = est(n, dur)
        total += m
        rows.append((n, p, m, src))
    print("PENDING %d stages, ESTIMATE total %.1f h (per-stage minutes from run.log medians of the same / sibling name; 'default 20' where none)" % (len(pend), total / 60))
    for n, p, m, src in rows:
        print("  %-22s pack %-4s %6.1f min  (%s)" % (n, p or "-", m, src))
    w = windows(seq)
    byp = {}
    for p, ns in w:
        byp.setdefault(p, []).append(ns)
    print()
    print("WINDOWS in the current order: " + " | ".join("%s(%d)" % (p, len(ns)) for p, ns in w))
    saving, notes = 0.0, []
    # stable regroup: first appearance order of the packs, order inside a pack kept (prerequisites live inside a pack)
    order = []
    for n, p in seq:
        if p not in [x for x, _ in order]:
            order.append((p, []))
    for n, p in seq:
        for x, l in order:
            if x == p:
                l.append(n)
    for p, ns in byp.items():
        extra = len(ns) - 1
        if extra > 0 and p not in ("?",):
            c = COST_MIN.get(p, COST_MIN["default"])
            saving += extra * c
            notes.append("pack %s: %d windows -> 1 (merge %s): -%d x %.1f min" % (p, len(ns), " + ".join("[" + ",".join(x) + "]" for x in ns), extra, c))
    print("SAVING of the stable regrouping (MEASURED costs x counted extra windows): %.1f min" % saving)
    for x in notes:
        print("  " + x)
    unknown = [n for n, p in seq if p == "?"]
    if unknown:
        print("UNCLASSIFIED (pinned in place by any reorder): " + " ".join(unknown))
    print()
    if saving < 5:
        print("RECOMMENDATION: do NOT reorder (saving %.1f min is below the 5-min cost of one race with the waiter)." % saving)
    else:
        last = names[-1]
        D = "$D"
        print("EXACT STEPS (box; nothing here runs them):")
        print("  1. python3 %s/hl/reorder_queue.py --dry-run --expect-last %s       # prints BEFORE / AFTER / held; writes nothing" % (D, last))
        print("  2. python3 %s/hl/reorder_queue.py --expect-last %s                  # writes backups stages.txt.bak-reorder (+ stages.held.txt.bak-reorder), atomic" % (D, last))
        print("  3. UNDO: python3 %s/hl/reorder_queue.py --undo                      # byte-identical restore (refused if stages.txt changed since)" % D)
        print("  target order: " + " -> ".join("%s[%s]" % (p, ",".join(ns)) for p, ns in order))
    if a.json:
        json.dump({"pending": rows, "windows": [(p, ns) for p, ns in w], "saving_min": saving, "total_min": total}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
