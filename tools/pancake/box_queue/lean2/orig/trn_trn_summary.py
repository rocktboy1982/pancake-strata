#!/usr/bin/env python3
"""trn_summary.py - summary + PROOF lines of the tail-renorm gates and screen (adapted from tailgate/tl_summary.py; read-only: reads result files, runs nothing).

    trn_summary.py qg OUTDIR RESULTS_DIR LABEL PACK ARMS             OUTDIR = quality_gate --out directory   -> RESULTS_DIR/<LABEL>-summary.txt, <LABEL>-proof.txt
    trn_summary.py tg OUTDIR RESULTS_DIR LABEL PACK ARMS LOGTAG      OUTDIR = task_gate --out directory      (engine logs RESULTS_DIR/trn-gates/engine-LOGTAG-ARM.log)
    trn_summary.py screen RESULTS_DIR LABEL PACK ARMS STDOUT_FILE    arms of the speed screen (engine logs RESULTS_DIR/trn-logs/1600-ARM.log); appends the tail of the abtest stdout
    trn_summary.py proof PACK KIND ARM LOGFILE                       proof lines of one engine log
    PACK = iq2xs; ARMS = comma list, ref first (ref, tail7, tail7r, tail4, tail4r; screen also warmup, ref-late).

Proof (engine log of every arm) decides whether the arm ran its switch; a missing line = INERT, the arm is not a result:
  ref / warmup / ref-late : no 'ROUTE_TAIL_SKIP=N is ON', no 'route tail skip:' counter, no renorm line / counter
  tailN                   : 'STRATA_ROUTE_TAIL_SKIP=N is ON' + counter 'route tail skip: M missed experts skipped' > 0 + NO renorm line / counter
  tailNr                  : the tailN lines + 'STRATA_ROUTE_TAIL_RENORM=1 is ON (LOSSY)' + counter 'route tail renorm: K token rows' > 0 + no 'NOT taken' / 'has no effect' line
Common lines: SWAPS_AUTO, PROMPT_TAIL, KMISS=2,4 tier admits; 'expert arena' present and no 'resident RAM mode'.
Classes (qg): A NO LOSS BEYOND NOISE (PASS) / B SMALL INSIDE MARGIN (PASS) / C LOSSY (REJECT) / D UNDECIDED.  tg: PASS / BETTER = lower bound >= -5 pts; REJECT; INCONCLUSIVE.
"""
import json
import re
import sys
from pathlib import Path

COMMON = [r"STRATA_ADAPT_SWAPS_AUTO: swaps per round chosen online", r"STRATA_PROMPT_TAIL: \d+-token prompt", r"STRATA_ADAPT_KMISS=2,4: the tier admits"]
RESIDENT = r"resident RAM mode: [0-9.]+ GiB of experts in RAM"
ARENA = r"expert arena"
TAIL_ON = r"STRATA_ROUTE_TAIL_SKIP=(\d+) is ON"
TAIL_CNT = r"route tail skip: (\d+) missed experts skipped"
RN_ON = r"STRATA_ROUTE_TAIL_RENORM=1 is ON \(LOSSY\)"
RN_NO = r"STRATA_ROUTE_TAIL_RENORM=1 (is NOT taken|has no effect)"
RN_CNT = r"route tail renorm: (\d+) token rows"


def proof(arm, pack, text):
    """-> list of (ok, what) for one engine log"""
    out = [(re.search(p, text) is not None, "line present: " + p) for p in COMMON]
    out.append((re.search(RESIDENT, text) is None and re.search(ARENA, text) is not None, "arena mode (no resident line, 'expert arena' line present)"))
    tail_on = [int(x) for x in re.findall(TAIL_ON, text)]
    tail_n = [int(x) for x in re.findall(TAIL_CNT, text)]
    rn_on = re.search(RN_ON, text) is not None
    rn_no = re.search(RN_NO, text) is not None
    rn_n = [int(x) for x in re.findall(RN_CNT, text)]
    m = re.fullmatch(r"tail(\d)(r?)", arm)
    if m is None:
        out.append((not tail_on and not tail_n and not rn_on and not rn_n, "exact reference: no tail-skip line/counter, no renorm line/counter"))
        return out
    r = int(m.group(1))
    out.append((r in tail_on and set(tail_on) == {r}, "line 'STRATA_ROUTE_TAIL_SKIP=%d is ON' present (saw %s)" % (r, sorted(set(tail_on)) or "none")))
    out.append((bool(tail_n) and max(tail_n) > 0, "tail-skip counter ran: missed experts skipped > 0 (saw %s)" % (max(tail_n) if tail_n else "none")))
    if m.group(2):
        out.append((rn_on and not rn_no, "line 'STRATA_ROUTE_TAIL_RENORM=1 is ON (LOSSY)' present and no refusal / no-effect line"))
        out.append((bool(rn_n) and max(rn_n) > 0, "renorm counter ran: token rows > 0 (saw %s)" % (max(rn_n) if rn_n else "none")))
    else:
        out.append((not rn_on and not rn_no and not rn_n, "no renorm line/counter"))
    return out


def read(p):
    try:
        return Path(p).read_text(errors="replace")
    except OSError:
        return ""


def pt(x):
    return f"{x:+.3f}"


def qg_class(v):
    if v["verdict"] == "REJECT":
        return "C LOSSY"
    if v["verdict"] == "INCONCLUSIVE":
        return "D UNDECIDED"
    return "A NO LOSS BEYOND NOISE" if v["diff_ci90_pts"][0] <= 0 else "B SMALL, INSIDE MARGIN (PASS)"


def main():
    if sys.argv[1] == "screen":
        res, label, pack, arms_s, so = Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
        lines, bad = [], []
        for a in [x for x in arms_s.split(",") if x]:
            lg = res / "trn-logs" / f"1600-{a}.log"
            t = read(lg)
            if not t:
                lines.append(f"{a}: NO LOG {lg}")
                bad.append(a)
                continue
            fails = [w for ok, w in proof(a, pack, t) if not ok]
            rn = [int(x) for x in re.findall(RN_CNT, t)]
            tn = [int(x) for x in re.findall(TAIL_CNT, t)]
            lines.append(f"{a} [{lg.name}]: " + ("PROOF OK" if not fails else "PROOF FAIL (INERT?): " + "; ".join(fails)) + f"  (last counters: tail experts {tn[-1] if tn else '-'}, renorm rows {rn[-1] if rn else '-'})")
            if fails:
                bad.append(a)
        if bad:
            lines.append(f"{label} PROOF PROBLEM in arm(s) {sorted(set(bad))}: those rows are INERT / unproven, not results")
        lines.append("--- last 60 lines of the abtest stdout (speed table: read the per-case rows vs ref and the ref / ref-late null) ---")
        lines += read(so).splitlines()[-60:]
        (res / f"{label}-summary.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return 0
    if sys.argv[1] == "proof":
        pack, kind, arm, lg = sys.argv[2:6]
        t = read(lg)
        if not t:
            print("NO LOG", lg)
            return 2
        res = proof(arm, pack, t)
        for ok, w in res:
            print(("ok   " if ok else "FAIL ") + w)
        print("PROOF OK" if all(ok for ok, _ in res) else "PROOF FAIL (INERT?)")
        return 0 if all(ok for ok, _ in res) else 1
    kind, out, res, label, pack = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
    arms = ["ref"] + [a for a in sys.argv[6].split(",") if a and a != "ref"]
    lines, plines, bad, gate = [], [], [], {}
    if kind == "qg":
        logs = {a: ([out / "ref-a.tsv.engine.log", out / "ref-b.tsv.engine.log"] if a == "ref" else [out / f"{a}.tsv.engine.log"]) for a in arms}
    else:
        logtag = sys.argv[7]
        logs = {a: [res / "trn-gates" / f"engine-{logtag}-{a}.log"] for a in arms}
    for a in arms:
        for lg in logs[a]:
            t = read(lg)
            if not t:
                plines.append(f"{a}: NO LOG {lg}")
                bad.append(a)
                continue
            fails = [w for ok, w in proof(a, pack, t) if not ok]
            plines.append(f"{a} [{lg.name}]: " + ("PROOF OK" if not fails else "PROOF FAIL (INERT?): " + "; ".join(fails)))
            if fails:
                bad.append(a)
    if kind == "qg":
        for a in arms[1:]:
            f = out / f"{a}.verdict.json"
            if not f.exists():
                lines.append(f"{label} {a}: NO VERDICT (not scored)")
                gate[a] = "NO VERDICT"
                continue
            v = json.load(open(f))
            lo, hi = v["diff_ci90_pts"]
            lines.append(f"{label} {a}: {v['verdict']} (rate {v['rate_rule']}, events {v['event_rule']}) diff {pt(v['diff_pts'])} pt, 90% interval [{pt(lo)}, {pt(hi)}], "
                         f"mismatch {v['mismatch_rate_cand_pct']}% vs ref {v['mismatch_rate_stock_arms_pct']}%, large-margin events {v['events_cand']} vs {v['events_stock_arms']} "
                         f"(p {v['events_p']}), {v['tokens_cand']} tokens, class {qg_class(v)}")
            gate[a] = "PASS" if v["verdict"] == "PASS" and a not in bad else ("INERT" if a in bad else v["verdict"])
        f = out / (arms[1] + ".verdict.json")
        if f.exists():
            r = json.load(open(f))["mismatch_rate_stock_arms_pct"]
            lines.append(f"{label} noise: the two ref scorings differ by {abs(r[0] - r[1]):.3f} pt ({r[0]}% / {r[1]}%)")
    else:
        f = out / "summary.json"
        if not f.exists():
            lines.append(f"{label}: NO summary.json (the run did not finish)")
        else:
            rep = json.load(open(f))
            s0 = rep["arms"]["ref"]["stats"]
            lines.append(f"{label} ref: {s0['ok']}/{s0['n']} = {s0['rate'] * 100:.1f}% (Wilson 95% [{s0['lo'] * 100:.1f}, {s0['hi'] * 100:.1f}])")
            for a in arms[1:]:
                e = rep["arms"].get(a) or {}
                if "success_diff" not in e:
                    lines.append(f"{label} {a}: {e.get('verdict', 'not run')}")
                    gate[a] = "NO VERDICT"
                    continue
                d, st = e["success_diff"], e["stats"]
                vd = e.get("validity_diff")
                lines.append(f"{label} {a}: {e['verdict']} success {st['ok']}/{st['n']} = {st['rate'] * 100:.1f}%, diff {d['diff'] * 100:+.1f} pts, 95% interval "
                             f"[{d['lo'] * 100:+.1f}, {d['hi'] * 100:+.1f}] ({e['success_verdict']}, margin {rep['margin'] * 100:.0f} pts)"
                             + (f", tool-call validity diff {vd['diff'] * 100:+.1f} [{vd['lo'] * 100:+.1f}, {vd['hi'] * 100:+.1f}] ({e['validity_verdict']})" if vd else "")
                             + f", s/success {st['s_per_success']:.1f}, task flips (>= 40 pts) {len(e.get('task_flips', []))}")
                ok = e["success_verdict"] in ("PASS", "BETTER") and e.get("validity_verdict", "PASS") in ("PASS", "BETTER")
                gate[a] = "PASS" if ok and a not in bad else ("INERT" if a in bad else (e["success_verdict"] if not ok else "PASS"))
            for w in rep.get("warnings", []):
                lines.append(f"{label} WARNING: {w}")
            if s0["rate"] > 0.97:
                lines.append(f"{label} NOTE: the reference passes > 97% of its runs: a ceiling; a PASS here cannot show a small loss (use the history set for that)")
    for a in arms[1:]:
        lines.append(f"{label} GATE {a}: {gate.get(a, 'NO VERDICT')}")
    if bad:
        lines.append(f"{label} PROOF PROBLEM in arm(s) {sorted(set(bad))}: those rows are INERT / unproven, not results (see {label}-proof.txt)")
    (res / f"{label}-summary.txt").write_text("\n".join(lines) + "\n")
    (res / f"{label}-proof.txt").write_text("\n".join(plines) + "\n")
    print("\n".join(lines))
    print("\n".join(plines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
