#!/usr/bin/env python3
"""wbg_summary.py - summary + proof lines of the WBUDGET quality / task gates (adapted from q20/gate_summary_q20.py; read-only: reads result files, runs nothing).

    wbg_summary.py qg OUTDIR RESULTS_DIR LABEL TAG ARMS     OUTDIR = quality_gate.py --out directory   -> RESULTS_DIR/<LABEL>-summary.txt, <LABEL>-proof.txt
    wbg_summary.py tg OUTDIR RESULTS_DIR LABEL TAG ARMS     OUTDIR = task_gate.py --out directory      -> same names
    TAG = q20 | iq3s (the pack: decides the overlap expectation and the engine-log names), ARMS = comma list, ref first (ref, ecap, ecap1, wb30, wb15).

Arms: ref (exact, arena), ecap (STRATA_VERIFY_ECAP=0 MIN_ROWS 5), ecap1 (ECAP cap 1), wb30 / wb15 (STRATA_VERIFY_ECAP_WBUDGET=0.3 / 0.15).  All on build-q20.
Classes (qg): A NO LOSS BEYOND NOISE (PASS, 90% interval includes 0) / B SMALL INSIDE MARGIN (PASS, interval above 0) / C LOSSY (REJECT) / D UNDECIDED (INCONCLUSIVE).
tg: PASS / BETTER = lower bound of the success difference >= -5 pts; REJECT; INCONCLUSIVE.  GATE line per arm: PASS only when the verdict passes AND the proof lines are OK.
Proof lines (engine log of each arm) decide whether the arm ran its switches: a missing line = INERT, the arm is not a result.
"""
import json
import re
import sys
from pathlib import Path

COMMON = [r"STRATA_ADAPT_SWAPS_AUTO: swaps per round chosen online", r"STRATA_PROMPT_TAIL: \d+-token prompt", r"STRATA_ADAPT_KMISS=2,4: the tier admits"]
RESIDENT = r"resident RAM mode: [0-9.]+ GiB of experts in RAM"
ARENA = r"expert arena"
ECAP_ANY = r"STRATA_VERIFY_ECAP=\d+ \(changes the output\)"
WB_ANY = r"STRATA_VERIFY_ECAP_WBUDGET=[0-9.]+ \(LOSSY"
ECAP_CNT = r"STRATA_VERIFY_ECAP: (\d+) draft-only CPU experts skipped"     # cumulative counter; the weight rule adds to the same counter (expert_source.cpp ecap_experts)
OVERLAP = r"adaptive overlap \(STRATA_ADAPT_OVERLAP=0 turns it off\)"
ARM_LINE = {"ecap": r"STRATA_VERIFY_ECAP=0 \(changes the output\)", "ecap1": r"STRATA_VERIFY_ECAP=1 \(changes the output\)",
            "wb30": r"STRATA_VERIFY_ECAP_WBUDGET=0\.3 \(LOSSY", "wb15": r"STRATA_VERIFY_ECAP_WBUDGET=0\.15 \(LOSSY"}


def proof(arm, tag, text):
    """-> list of (ok, what) for one engine log"""
    out = [(re.search(p, text) is not None, "line present: " + p) for p in COMMON]
    has_res = re.search(RESIDENT, text) is not None
    out.append((not has_res and re.search(ARENA, text) is not None, "arena mode (no resident line, 'expert arena' line present)"))
    ovl = tag == "iq3s"
    out.append(((re.search(OVERLAP, text) is not None) == ovl, "overlap line " + ("present" if ovl else "absent")))
    if arm == "ref":
        out.append((re.search(ECAP_ANY, text) is None and re.search(WB_ANY, text) is None, "no ECAP / WBUDGET line (exact reference)"))
    else:
        out.append((re.search(ARM_LINE[arm], text) is not None, "arm line present: " + ARM_LINE[arm]))
        # the other rule must be absent: ecap arms carry no WBUDGET line, wb arms no ECAP line
        other = WB_ANY if arm.startswith("ecap") else ECAP_ANY
        out.append((re.search(other, text) is None, "the other rule's line absent"))
        nums = [int(x) for x in re.findall(ECAP_CNT, text)]
        out.append((bool(nums) and max(nums) > 0, "counter ran (draft-only experts skipped > 0; saw %s)" % (max(nums) if nums else "none")))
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
    kind, out, res, label, tag = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
    arms = ["ref"] + [a for a in sys.argv[6].split(",") if a and a != "ref"]
    lines, plines, bad, gate = [], [], [], {}
    if kind == "qg":
        logs = {a: ([out / "ref-a.tsv.engine.log", out / "ref-b.tsv.engine.log"] if a == "ref" else [out / f"{a}.tsv.engine.log"]) for a in arms}
    else:
        logs = {a: [res / "wbg-gates" / f"engine-{tag}-{a}.log"] for a in arms}
    for a in arms:
        for lg in logs[a]:
            t = read(lg)
            if not t:
                plines.append(f"{a}: NO LOG {lg}")
                bad.append(a)
                continue
            fails = [w for ok, w in proof(a, tag, t) if not ok]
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
