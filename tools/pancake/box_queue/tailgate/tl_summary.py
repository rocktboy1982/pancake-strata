#!/usr/bin/env python3
"""tl_summary.py - summary + PROOF lines of the tailgate quality / task gates (adapted from wbg_summary.py; read-only: reads result files, runs nothing).

    tl_summary.py qg OUTDIR RESULTS_DIR LABEL PACK ARMS             OUTDIR = quality_gate --out directory   -> RESULTS_DIR/<LABEL>-summary.txt, <LABEL>-proof.txt
    tl_summary.py tg OUTDIR RESULTS_DIR LABEL PACK ARMS LOGTAG      OUTDIR = task_gate --out directory      (engine logs RESULTS_DIR/tl-gates/engine-LOGTAG-ARM.log)
    tl_summary.py proof PACK KIND ARM LOGFILE                       print the proof lines of one engine log (probe / retro check of an existing log; KIND = qg | tg)
    PACK = iq2xs | iq3s; ARMS = comma list, ref first (ref, ecap, tail7, tail6, tail5, tail4).

Proof (engine log of every arm) decides whether the arm ran its switch; a missing line = INERT, the arm is not a result:
  ref   : no ECAP line, no 'ROUTE_TAIL_SKIP=N is ON' line, no 'route tail skip:' counter, no ECAP counter
  ecap  : 'STRATA_VERIFY_ECAP=0 (changes the output)' + the ECAP counter 'draft-only CPU experts skipped' > 0 + no tail line / counter
  tailN : 'STRATA_ROUTE_TAIL_SKIP=N is ON' + the tail counter 'route tail skip: M missed experts skipped' > 0 (the engine's own counter: generate.cpp) + no ECAP line
Common lines (all arms): SWAPS_AUTO, PROMPT_TAIL, KMISS=2,4 tier admits; 'expert arena' present and no 'resident RAM mode'; iq3s additionally the adaptive overlap line.
Classes (qg): A NO LOSS BEYOND NOISE (PASS) / B SMALL INSIDE MARGIN (PASS) / C LOSSY (REJECT) / D UNDECIDED.  tg: PASS / BETTER = lower bound >= -5 pts; REJECT; INCONCLUSIVE.
"""
import json
import re
import sys
from pathlib import Path

COMMON = [r"STRATA_ADAPT_SWAPS_AUTO: swaps per round chosen online", r"STRATA_PROMPT_TAIL: \d+-token prompt", r"STRATA_ADAPT_KMISS=2,4: the tier admits"]
RESIDENT = r"resident RAM mode: [0-9.]+ GiB of experts in RAM"
ARENA = r"expert arena"
ECAP_ANY = r"STRATA_VERIFY_ECAP=\d+ \(changes the output\)"
ECAP_CNT = r"STRATA_VERIFY_ECAP: (\d+) draft-only CPU experts skipped"
TAIL_ON = r"STRATA_ROUTE_TAIL_SKIP=(\d+) is ON"
TAIL_CNT = r"route tail skip: (\d+) missed experts skipped"
OVERLAP = r"adaptive overlap \(STRATA_ADAPT_OVERLAP=0 turns it off\)"


def proof(arm, pack, text):
    """-> list of (ok, what) for one engine log"""
    out = [(re.search(p, text) is not None, "line present: " + p) for p in COMMON]
    out.append((re.search(RESIDENT, text) is None and re.search(ARENA, text) is not None, "arena mode (no resident line, 'expert arena' line present)"))
    if pack == "iq3s":
        out.append((re.search(OVERLAP, text) is not None, "overlap line present"))
    tail_on = [int(x) for x in re.findall(TAIL_ON, text)]
    tail_n = [int(x) for x in re.findall(TAIL_CNT, text)]
    ecap_n = [int(x) for x in re.findall(ECAP_CNT, text)]
    ecap_line = re.search(ECAP_ANY, text) is not None
    if arm == "ref":
        out.append((not ecap_line and not ecap_n and not tail_on and not tail_n, "exact reference: no ECAP line/counter, no tail-skip line/counter"))
    elif arm == "ecap":
        out.append((re.search(r"STRATA_VERIFY_ECAP=0 \(changes the output\)", text) is not None, "ECAP=0 line present"))
        out.append((bool(ecap_n) and max(ecap_n) > 0, "ECAP counter ran (saw %s)" % (max(ecap_n) if ecap_n else "none")))
        out.append((not tail_on and not tail_n, "no tail-skip line/counter"))
    else:
        r = int(arm[4:])
        out.append((r in tail_on and set(tail_on) == {r}, "line 'STRATA_ROUTE_TAIL_SKIP=%d is ON' present (saw %s)" % (r, sorted(set(tail_on)) or "none")))
        out.append((bool(tail_n) and max(tail_n) > 0, "tail-skip counter ran: missed experts skipped > 0 (saw %s)" % (max(tail_n) if tail_n else "none")))
        out.append((not ecap_line and not ecap_n, "no ECAP line/counter"))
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
        logs = {a: [res / "tl-gates" / f"engine-{logtag}-{a}.log"] for a in arms}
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
