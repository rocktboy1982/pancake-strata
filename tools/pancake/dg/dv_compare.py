#!/usr/bin/env python3
"""dv_compare.py - DRIVER VALIDATION comparator (stage ftval1).  Stdlib only, READ-ONLY, no GPU.  PC-written 2026-12-06.

  python3 dv_compare.py --old STEM_OLD --new STEM_NEW [--old-min M] [--new-min M] [--old-drv-min M] [--new-drv-min M] [--out FILE]
STEM = path without suffix, e.g. results/ft-iq2-l1 and results/ftval1.  Files read per STEM: STEM.sum.json (the verdicts of ft_sum.py), STEM.stdout (the driver's own output),
STEM.jsonl (one record per kept engine start).  Nothing is written except --out (and stdout).

What is compared, per arm of the OLD screen (the warmup arm is not judged by ft_sum; it is listed as 'dropped' when the new run has no such record):
  VERDICT   the word of ft_sum (PROMOTE / BAD / MUDDY / INERT / ...), the +HIGH flag, and the set of cases whose text differs from base.      <- decides verdicts=SAME|DIFF
  PCT       per case the % vs the reference (new - old, in points), information only (decode noise of one start is 3-8 points; it never decides).
  WIDTH     the +- of the mean and of the 'vs base' % printed in the driver summary (old / new / ratio), information only.
  STARTS    engine starts = STARTDIAG lines of the stdout (a redo start counts), kept records = jsonl lines, EARLY-ABORT / EARLY-REDO / REGIME-PAUSE / START-FAILED counts.
  MINUTES   given by the stage script (old = run.log of nbft-iq2-l1, new = the stage's own wall clock); driver-only minutes in the same way.
How a DIFF is read (printed in the report too):
  * ANCHOR  ecap-ref (edit decode +47% in the old run) must be PROMOTE in both and its edit gain must have the same sign and be > +20% in the new one: if not, the new
            driver / the dropped warm-up start changed a LARGE effect: that is a real DIFF, do not adopt.
  * BORDER  an arm whose best case lies within 3.5 points of the +0.2% promote cut or whose worst case lies within 3.5 points of the -3% floor (old OR new) can flip on decode noise
            alone (ecap-ctx8k best -0.2% and vexp best +2.9% in the old run are such arms).  A DIFF only on BORDER arms = 'noise-level flip': not a driver fault, one repeat decides;
            a DIFF on a non-BORDER arm or on the ANCHOR = real.
Output: report lines (prefix DV_) and then ONE line  DRIVER_VALIDATION verdicts=SAME|DIFF starts OLD/NEW minutes OLD/NEW | ... details.   Exit 0 always (rc 3 when a file is missing).
"""
import argparse, json, os, re, statistics, sys

CUT, FLOOR, BAND = 0.2, -3.0, 3.5


def rd(path):
    try:
        return open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None


def load(stem):
    d = {"stem": stem}
    s = rd(stem + ".sum.json")
    d["sum"] = json.loads(s) if s else None
    d["stdout"] = rd(stem + ".stdout")
    j = rd(stem + ".jsonl")
    d["jsonl"] = [json.loads(l) for l in j.splitlines() if l.strip()] if j is not None else None
    return d


def counts(txt):
    t = txt or ""
    return {"starts": len(re.findall(r"^STARTDIAG ", t, re.M)), "early_abort": len(re.findall(r"^EARLY-ABORT ", t, re.M)),
            "early_redo": len(re.findall(r"^EARLY-REDO ", t, re.M)), "regime": len(re.findall(r"REGIME-PAUSE", t)),
            "start_failed": len(re.findall(r"^START-FAILED ", t, re.M)), "no_warm": "no-warmup-arm" in t}


SUMLINE = re.compile(r"^\s{2}(\S+)\s+(\S+)\s+([0-9.]+) \+-\s+(\S+)\s+\(n=(\d+)\)(?:\s+vs base:\s+([+-][0-9.]+)% \+-\s+(\S+)%\s+->\s+(.*))?$")


def widths(txt):
    """{(case, arm): (mean_pm, vs_pm, word)} from the driver summary (first occurrence of a pair)."""
    out = {}
    for l in (txt or "").splitlines():
        m = SUMLINE.match(l)
        if m and (m[1], m[2]) not in out:
            def f(x):
                try:
                    return float(x)
                except (TypeError, ValueError):
                    return None
            out[(m[1], m[2])] = (f(m[4]), f(m[7]), (m[8] or "").strip())
    return out


def word(v):
    return (v.get("verdict") or "?")


def high(v):
    return "+HIGH" in (v.get("detail") or "")


def border(v):
    pc = list((v.get("pcts") or {}).values())
    if not pc:
        return False
    return abs(max(pc) - CUT) <= BAND or abs(min(pc) - FLOOR) <= BAND


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old-min")
    ap.add_argument("--new-min")
    ap.add_argument("--old-drv-min")
    ap.add_argument("--new-drv-min")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    o, n = load(a.old), load(a.new)
    L = []
    miss = [x for x in ("sum", "stdout", "jsonl") if o[x] is None or n[x] is None]
    if miss:
        L.append("DV_ERROR missing file(s): %s (old %s, new %s)" % (",".join(miss), a.old, a.new))
        L.append("DRIVER_VALIDATION verdicts=DIFF starts ?/? minutes %s/%s | ERROR missing %s" % (a.old_min or "?", a.new_min or "?", ",".join(miss)))
        print("\n".join(L))
        return 3
    oa, na = o["sum"]["arms"], n["sum"]["arms"]
    diffs, borders, rows = [], [], []
    for arm in oa:
        ov, nv = oa[arm], na.get(arm)
        if nv is None:
            diffs.append(arm)
            rows.append("DV_ARM %-12s MISSING in the new result (old %s)" % (arm, word(ov)))
            continue
        w_same = word(ov) == word(nv) and high(ov) == high(nv)
        t_same = sorted(ov.get("text_differs") or []) == sorted(nv.get("text_differs") or [])
        bd = border(ov) or border(nv)
        if bd:
            borders.append(arm)
        ok = w_same and t_same
        if not ok:
            diffs.append(arm)
        pcs = []
        for c in sorted(set(ov.get("pcts") or {}) | set(nv.get("pcts") or {})):
            x, y = (ov.get("pcts") or {}).get(c), (nv.get("pcts") or {}).get(c)
            pcs.append("%s %s/%s" % (c, "%+.1f" % x if x is not None else "-", "%+.1f" % y if y is not None else "-"))
        rows.append("DV_ARM %-12s old %s%s | new %s%s | text-differs old %s new %s | pct old/new: %s | %s%s" % (
            arm, word(ov), "+HIGH" if high(ov) else "", word(nv), "+HIGH" if high(nv) else "", ",".join(ov.get("text_differs") or []) or "-",
            ",".join(nv.get("text_differs") or []) or "-", "; ".join(pcs), "SAME" if ok else "DIFF", " (BORDER: flips on noise)" if bd and not ok else ""))
        if nv.get("proof_problems"):
            rows.append("DV_ARM %-12s NEW PROOF PROBLEMS: %s" % (arm, "; ".join(nv["proof_problems"])))
    for arm in na:
        if arm not in oa:
            rows.append("DV_ARM %-12s only in the new result: %s" % (arm, word(na[arm])))
            diffs.append(arm)
    # anchor
    anchor = "ok"
    ov, nv = oa.get("ecap-ref"), na.get("ecap-ref")
    if ov and nv:
        e_old, e_new = (ov.get("pcts") or {}).get("edit"), (nv.get("pcts") or {}).get("edit")
        if word(nv) != "PROMOTE" or e_new is None or e_new <= 20.0:
            anchor = "BROKEN"
    else:
        anchor = "n/a"
    hard = [x for x in diffs if x not in borders]
    verdicts = "SAME" if not diffs and anchor != "BROKEN" else "DIFF"
    # widths
    wo, wn = widths(o["stdout"]), widths(n["stdout"])
    ratios, wrows = [], []
    for k in sorted(wo):
        if k in wn and wo[k][0] and wn[k][0] and wo[k][0] == wo[k][0] and wn[k][0] == wn[k][0]:
            r = wn[k][0] / wo[k][0]
            ratios.append(r)
            wrows.append("DV_WIDTH %-10s %-12s mean+- old %s new %s ratio %.2f | vs-base+- old %s new %s | word old '%s' new '%s'" % (
                k[0], k[1], wo[k][0], wn[k][0], r, wo[k][1], wn[k][1], wo[k][2], wn[k][2]))
    wd = sum(1 for k in wo if k in wn and wo[k][2] != wn[k][2])
    co, cn = counts(o["stdout"]), counts(n["stdout"])
    L.append("DV_COMPARE old=%s new=%s (cut +%.1f%%, floor %.0f%%, border band %.1f pts)" % (a.old, a.new, CUT, FLOOR, BAND))
    L += rows
    L += wrows
    L.append("DV_NOTE driver-summary words (better / no difference / worse) differ in %d of %d (case,arm) cells: information only, the verdict is ft_sum's" % (wd, len([k for k in wo if k in wn])))
    L.append("DV_STARTS old: engine starts %d, kept records %d, regime-pause %d, early-abort %d, early-redo %d, start-failed %d | new: engine starts %d, kept records %d, regime-pause %d, early-abort %d, early-redo %d, start-failed %d, no-warmup-arm printed %s"
             % (co["starts"], len(o["jsonl"]), co["regime"], co["early_abort"], co["early_redo"], co["start_failed"],
                cn["starts"], len(n["jsonl"]), cn["regime"], cn["early_abort"], cn["early_redo"], cn["start_failed"], cn["no_warm"]))
    L.append("DV_MINUTES stage old/new %s/%s ; driver-only old/new %s/%s (old = run.log of nbft-iq2-l1; new = the stage's own wall clock)" % (a.old_min or "?", a.new_min or "?", a.old_drv_min or "?", a.new_drv_min or "?"))
    if diffs or anchor == "BROKEN":
        L.append("DV_READ DIFF arms: %s | hard (not BORDER): %s | BORDER: %s | anchor %s -> %s" % (
            ",".join(diffs) or "none", ",".join(hard) or "none", ",".join(borders) or "none", anchor,
            "REAL DIFF: do not adopt the driver as default" if (hard or anchor == "BROKEN") else "noise-level flip on BORDER arms only: repeat once (owner call), do not adopt on this run alone"))
    else:
        L.append("DV_READ all verdict words equal; anchor %s -> the new flags may become the default (also check widths and the early-abort / redo counts above)" % anchor)
    wr = "%.2f" % statistics.median(ratios) if ratios else "n/a"
    L.append("DRIVER_VALIDATION verdicts=%s starts %d/%d minutes %s/%s | diff_arms=%s anchor=%s width_ratio_median=%s early_abort=%d early_redo=%d"
             % (verdicts, co["starts"], cn["starts"], a.old_min or "?", a.new_min or "?", ",".join(diffs) or "none", anchor, wr, cn["early_abort"], cn["early_redo"]))
    txt = "\n".join(L)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
