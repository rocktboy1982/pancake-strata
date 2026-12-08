#!/usr/bin/env python3
"""gate_summary.py - summary + proof lines of the IQ3_S quality / task gates (read-only: reads result files, runs nothing).

    gate_summary.py qg OUTDIR RESULTS_DIR [LABEL]     OUTDIR = quality_gate.py --out directory   -> RESULTS_DIR/<LABEL>-summary.txt, <LABEL>-proof.txt
    gate_summary.py tg OUTDIR RESULTS_DIR [LABEL]     OUTDIR = task_gate.py --out directory      -> same names

Arms (iq3s-gate-spec.json): ref (reference, exact, resident), ecap-res, arena-exact, arena-ecap.
Classes (decision rule, see the report):
  qg  A  NO LOSS BEYOND NOISE   verdict PASS and the 90% interval includes 0
      B  SMALL, INSIDE MARGIN   verdict PASS, interval above 0 (upper bound <= +0.5 pt)
      C  LOSSY                  verdict REJECT (lower bound > +0.5 pt, or more large-margin events, p < 0.05)
      D  UNDECIDED              INCONCLUSIVE
  tg  PASS / BETTER = no loss beyond the margin (lower bound of the success difference >= -5 pts); REJECT; INCONCLUSIVE.
Proof lines (engine log of each arm) decide whether the arm ran its switches: a missing line = INERT, the arm is not a result.
"""
import json
import re
import sys
from pathlib import Path

ARMS = ["ref", "ecap-res", "arena-exact", "arena-ecap"]
EXPECT = {   # arm: (resident?, ecap?, overlap?)
    "ref": (True, False, False), "ecap-res": (True, True, False),
    "arena-exact": (False, False, True), "arena-ecap": (False, True, True)}
COMMON = [r"STRATA_ADAPT_SWAPS_AUTO: swaps per round chosen online", r"STRATA_PROMPT_TAIL: \d+-token prompt",
          r"STRATA_ADAPT_KMISS=2,4: the tier admits"]
RESIDENT = r"resident RAM mode: [0-9.]+ GiB of experts in RAM"
ARENA = r"expert arena"
ECAP_ON = r"STRATA_VERIFY_ECAP=0 \(changes the output\)"
ECAP_CNT = r"STRATA_VERIFY_ECAP: (\d+) draft-only CPU experts skipped"
OVERLAP = r"adaptive overlap \(STRATA_ADAPT_OVERLAP=0 turns it off\)"


def proof(arm, text):
    """-> list of (ok, what) for one engine log"""
    res, ecap, ovl = EXPECT[arm]
    out = []
    for p in COMMON:
        out.append((re.search(p, text) is not None, "line present: " + p))
    has_res = re.search(RESIDENT, text) is not None
    if res:
        out.append((has_res, "resident RAM mode line"))
    else:
        out.append((not has_res and re.search(ARENA, text) is not None, "arena mode (no resident line, 'expert arena' line present)"))
    on = re.search(ECAP_ON, text) is not None
    out.append((on == ecap, "ECAP line " + ("present" if ecap else "absent")))
    if ecap:
        nums = [int(x) for x in re.findall(ECAP_CNT, text)]
        out.append((bool(nums) and max(nums) > 0, "ECAP counter ran (draft-only experts skipped > 0; saw %s)" % (max(nums) if nums else "none")))
    has_ovl = re.search(OVERLAP, text) is not None
    out.append((has_ovl == ovl, "overlap line " + ("present" if ovl else "absent")))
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
    kind, out, res = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    label = sys.argv[4] if len(sys.argv) > 4 else ("qgiq3s" if kind == "qg" else "tgiq3s")
    lines, plines = [], []
    if kind == "qg":
        logs = {"ref": [out / "ref-a.tsv.engine.log", out / "ref-b.tsv.engine.log"], "ecap-res": [out / "ecap-res.tsv.engine.log"],
                "arena-exact": [out / "arena-exact.tsv.engine.log"], "arena-ecap": [out / "arena-ecap.tsv.engine.log"]}
    else:
        logs = {a: [res / "iq3s-gates" / f"engine-{a}.log"] for a in ARMS}
    bad = []
    for a in ARMS:
        for lg in logs[a]:
            t = read(lg)
            if not t:
                plines.append(f"{a}: NO LOG {lg}")
                bad.append(a)
                continue
            r = proof(a, t)
            fails = [w for ok, w in r if not ok]
            plines.append(f"{a} [{lg.name}]: " + ("PROOF OK" if not fails else "PROOF FAIL (INERT?): " + "; ".join(fails)))
            if fails:
                bad.append(a)
    if kind == "qg":
        for a in ARMS[1:]:
            f = out / f"{a}.verdict.json"
            if not f.exists():
                lines.append(f"{label} {a}: NO VERDICT (not scored)")
                continue
            v = json.load(open(f))
            lo, hi = v["diff_ci90_pts"]
            lines.append(f"{label} {a}: {v['verdict']} (rate {v['rate_rule']}, events {v['event_rule']}) diff {pt(v['diff_pts'])} pt, 90% interval [{pt(lo)}, {pt(hi)}], "
                         f"mismatch {v['mismatch_rate_cand_pct']}% vs ref {v['mismatch_rate_stock_arms_pct']}%, large-margin events {v['events_cand']} vs {v['events_stock_arms']} "
                         f"(p {v['events_p']}), {v['tokens_cand']} tokens, class {qg_class(v)}")
        x = out / "x-arena-given-ecap.json"
        if x.exists():
            v = json.load(open(x))
            lo, hi = v["diff_ci90_pts"]
            lines.append(f"{label} arena-ecap vs ecap-res (ONE reference arm, supplementary: the arena on top of ECAP): {v['verdict']} diff {pt(v['diff_pts'])} pt, "
                         f"90% interval [{pt(lo)}, {pt(hi)}], events {v['events_cand']} vs {v['events_stock_arms']}")
        f = out / "ecap-res.verdict.json"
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
            for a in ARMS[1:]:
                e = rep["arms"].get(a) or {}
                if "success_diff" not in e:
                    lines.append(f"{label} {a}: {e.get('verdict', 'not run')}")
                    continue
                d, st = e["success_diff"], e["stats"]
                vd = e.get("validity_diff")
                lines.append(f"{label} {a}: {e['verdict']} success {st['ok']}/{st['n']} = {st['rate'] * 100:.1f}%, diff {d['diff'] * 100:+.1f} pts, 95% interval "
                             f"[{d['lo'] * 100:+.1f}, {d['hi'] * 100:+.1f}] ({e['success_verdict']}, margin {rep['margin'] * 100:.0f} pts)"
                             + (f", tool-call validity diff {vd['diff'] * 100:+.1f} [{vd['lo'] * 100:+.1f}, {vd['hi'] * 100:+.1f}] ({e['validity_verdict']})" if vd else "")
                             + f", s/success {st['s_per_success']:.1f}, task flips (>= 40 pts) {len(e.get('task_flips', []))}")
            for w in rep.get("warnings", []):
                lines.append(f"{label} WARNING: {w}")
            if rep["arms"]["ref"]["stats"]["rate"] > 0.97:
                lines.append(f"{label} NOTE: the reference passes > 97% of its runs: a ceiling; a PASS here cannot show a small loss (use the history set for that)")
    if bad:
        lines.append(f"{label} PROOF PROBLEM in arm(s) {sorted(set(bad))}: those rows are INERT / unproven, not results (see {label}-proof.txt)")
    (res / f"{label}-summary.txt").write_text("\n".join(lines) + "\n")
    (res / f"{label}-proof.txt").write_text("\n".join(plines) + "\n")
    print("\n".join(lines))
    print("\n".join(plines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
