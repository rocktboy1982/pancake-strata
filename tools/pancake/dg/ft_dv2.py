#!/usr/bin/env python3
"""ft_dv2.py - the SHORT driver re-validation (stage ftval3): spec filter, per-start minutes, acceptance rule.  Stdlib only, READ-ONLY, no GPU.

  python3 ft_dv2.py mkspec  OLD_SPEC OUT_SPEC --arms warmup,base,ecap-ref,base-late --logdir DIR     (a copy of the old spec limited to those arms; arm logs under DIR)
  python3 ft_dv2.py judge   --old STEM --new STEM [--ctl STEM] [--anchor ecap-ref] [--arms base,ecap-ref,base-late] [--new-min M] [--ctl-min M] [--out FILE]
STEM = path without suffix (STEM.sum.json, STEM.stdout, STEM.jsonl).  --old is the stored finished run (results/ft-iq2-l1), --new the fixed driver on the same cases, --ctl an optional
SAME-SESSION run of the stock driver (information: it tells box drift from a driver fault, because the old data was taken at another box state).

ACCEPTANCE (owner order 2026-12-07 'redo slow anchor starts'; all five must hold, and no anchor/base record may be a slow-kept start):
  1 anchor     the anchor arm (ecap-ref) is PROMOTE in the new run and its edit gain is > +20% (old run: PROMOTE+HIGH, edit +47.1%)
  2 no flip    every compared arm has the same verdict word and +HIGH flag as in the stored old run
  3 no failed  start-failed == 0 (an aborted start is NOT-MEASURED: it is redone by the policy and is never a result nor a failure; a NOT-MEASURED start whose arm has no record fails check 5)
  4 minutes    new driver minutes <= the minutes of the same-session STOCK-driver control + 10% (the control re-runs slow starts too, so the box state cancels; the old-run minutes are only the
               fallback when there is no control: another box state, not comparable); the 10% is this script's own tolerance, not an owner number
  5 complete   every compared arm has at least one record
VERDICT  ACCEPT | REJECT | INCONCLUSIVE-BOX (a check failed and the same-session stock run fails the same anchor check: box state, not the driver) |
         INCONCLUSIVE-REGIME (a slow-load start was KEPT on an anchor/base arm - all tries slow or the abort budget gone - or the gate timed out: such an anchor can never give PROMOTE / MUDDY
         by itself, whatever the other checks say).  Only ACCEPT lets the driver become a default.
Last line  DRIVER_VALIDATION2 verdict=... checks=... minutes new/old ... slow_kept_records=... gate_timeout=N ; exit 0 always (rc 3 when a file is missing).
"""
import argparse
import datetime as dt
import json
import re
import sys

TOL = 1.10
PCT_ANCHOR = 20.0


def rd(path):
    try:
        return open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None


def load(stem):
    j = rd(stem + ".jsonl")
    s = rd(stem + ".sum.json")
    return {"stem": stem, "sum": json.loads(s) if s else None, "stdout": rd(stem + ".stdout"),
            "jsonl": [json.loads(x) for x in j.splitlines() if x.strip()] if j is not None else None}


def counts(txt):
    """Counters of a driver stdout.  Legacy logs (abtest_ft.py) printed an abort as START-FAILED: those lines are reclassified as aborts here."""
    t = txt or ""
    sf = re.findall(r"^START-FAILED (\S+) (.*)$", t, re.M)
    legacy = sum(1 for _, e in sf if "early abort" in e)
    return {"starts": len(re.findall(r"^STARTDIAG ", t, re.M)),
            "early_abort": len(re.findall(r"^EARLY-ABORT ", t, re.M)),
            "not_measured": len(re.findall(r"^NOT-MEASURED ", t, re.M)) + legacy,
            "start_failed": len(sf) - legacy,
            "gate_timeout": len(re.findall(r"^GATE-TIMEOUT", t, re.M)),
            "slow_kept": len(re.findall(r"^SLOW-KEPT ", t, re.M)),
            "regime": len(re.findall(r"REGIME-PAUSE", t)),
            "early_fail": len(re.findall(r"^EARLY-FAIL", t, re.M))}


def durations(stdout, last_t):
    """[(arm, seconds)] per engine start of a finished driver stdout: STARTDIAG to the next STARTDIAG; the last start ends at last_t ('YYYY-MM-DD HH:MM:SS', the last record)."""
    f = "%Y-%m-%dT%H:%M:%S"
    starts, cur = [], None
    for line in (stdout or "").splitlines():
        m = re.match(r"STARTDIAG (\S+)", line)
        if m:
            cur = {"t": dt.datetime.strptime(m[1], f), "arm": None}
            starts.append(cur)
            continue
        m = re.match(r"(?:rep \d+ (\S+?):? +(?:short|edit|long|prefill|cold|FAILED)|EARLY-ABORT (\S+?):)", line)
        if m and cur is not None and cur["arm"] is None:
            cur["arm"] = m[1] or m[2]
    out = []
    end_last = dt.datetime.strptime(last_t, "%Y-%m-%d %H:%M:%S") if last_t else None
    for i, s in enumerate(starts):
        end = starts[i + 1]["t"] if i + 1 < len(starts) else end_last
        out.append((s["arm"], (end - s["t"]).total_seconds() if end else None))
    return out


def minutes_of(run, arms=None, include_failed=True):
    """Minutes the starts of `arms` (None = all) took in a finished run: all starts including the discarded ones (they cost time too)."""
    last = run["jsonl"][-1]["t"] if run["jsonl"] else None
    d = durations(run["stdout"], last)
    tot = sum(s for a, s in d if s is not None and (arms is None or a in arms))
    return tot / 60.0


def span_minutes(run):
    """First STARTDIAG to the last record."""
    m = re.search(r"^STARTDIAG (\S+)", run["stdout"] or "", re.M)
    if not m or not run["jsonl"]:
        return None
    t0 = dt.datetime.strptime(m[1], "%Y-%m-%dT%H:%M:%S")
    t1 = dt.datetime.strptime(run["jsonl"][-1]["t"], "%Y-%m-%d %H:%M:%S")
    return (t1 - t0).total_seconds() / 60.0


def word(v):
    return (v or {}).get("verdict") or "?"


def high(v):
    return "+HIGH" in ((v or {}).get("detail") or "")


def anchor_ok(sumarms, anchor):
    v = (sumarms or {}).get(anchor)
    if not v:
        return False, None
    e = (v.get("pcts") or {}).get("edit")
    return (word(v) == "PROMOTE" and e is not None and e > PCT_ANCHOR), e


def judge(old, new, ctl=None, anchor="ecap-ref", arms=("base", "ecap-ref", "base-late"), new_min=None, ctl_min=None):
    """The acceptance record: {'verdict', 'checks': {name: bool}, 'lines': [...]}."""
    oa, na = old["sum"]["arms"], new["sum"]["arms"]
    cn = counts(new["stdout"])
    L, chk = [], {}
    ok, e_new = anchor_ok(na, anchor)
    chk["anchor"] = ok
    L.append("FV_ANCHOR %s old %s edit %s | new %s edit %s -> %s" % (anchor, word(oa.get(anchor)), (oa.get(anchor, {}).get("pcts") or {}).get("edit"), word(na.get(anchor)), e_new, "ok" if ok else "FAIL"))
    flips = []
    for a in arms:
        if a in oa and (a not in na or word(oa[a]) != word(na[a]) or high(oa[a]) != high(na[a])):
            flips.append("%s old %s%s new %s%s" % (a, word(oa[a]), "+HIGH" if high(oa[a]) else "", word(na.get(a)), "+HIGH" if high(na.get(a)) else ""))
    chk["no_flip"] = not flips
    L.append("FV_FLIP %s" % ("none" if not flips else "; ".join(flips)))
    chk["no_failed"] = cn["start_failed"] == 0
    L.append("FV_STARTS engine starts %d, kept records %d, not-measured %d, start-failed %d, slow-kept %d, early-abort %d" % (cn["starts"], len(new["jsonl"]), cn["not_measured"], cn["start_failed"], cn["slow_kept"], cn["early_abort"]))
    old_same = minutes_of(old, set(arms))
    nm = new_min if new_min is not None else span_minutes(new)
    ref, ref_what = (ctl_min, "same-session stock-driver control") if ctl_min else (old_same, "old run, same starts (another box state)")
    chk["minutes"] = nm is not None and nm <= ref * TOL
    L.append("FV_MINUTES new driver %s min vs %s %.1f min (+10%% tolerance = %.1f; old run %.1f) -> %s" % ("%.1f" % nm if nm is not None else "?", ref_what, ref, ref * TOL, old_same, "ok" if chk["minutes"] else "FAIL"))
    have = {r["arm"] for r in new["jsonl"]}
    miss = [a for a in arms if a not in have]
    chk["complete"] = not miss and cn["early_fail"] == 0
    L.append("FV_COMPLETE missing records: %s" % (",".join(miss) or "none"))
    slow_anchor = [r["arm"] for r in new["jsonl"] if r.get("slow_load") is not None and (r["arm"] == anchor or r["arm"].startswith("base"))]
    ctl_fail = None
    if ctl is not None and ctl.get("sum"):
        cok, ce = anchor_ok(ctl["sum"]["arms"], anchor)
        ctl_fail = not cok
        L.append("FV_CONTROL same-session stock driver: anchor %s edit %s -> %s%s" % (word(ctl["sum"]["arms"].get(anchor)), ce, "ok" if cok else "FAIL", ", minutes %s" % ("%.1f" % ctl_min if ctl_min else "?")))
    regime = bool(slow_anchor) or cn["gate_timeout"] > 0
    if all(chk.values()) and not regime:
        verdict = "ACCEPT"
    elif ctl_fail and not chk["anchor"]:
        verdict = "INCONCLUSIVE-BOX"
    elif regime:
        verdict = "INCONCLUSIVE-REGIME"
    else:
        verdict = "REJECT"
    L.append("DRIVER_VALIDATION2 verdict=%s checks=%s minutes new/old %s/%.1f slow_kept_records=%s gate_timeout=%d" % (
        verdict, ",".join("%s=%s" % (k, "ok" if v else "FAIL") for k, v in chk.items()), "%.1f" % nm if nm is not None else "?", old_same, ",".join(slow_anchor) or "none", cn["gate_timeout"]))
    return {"verdict": verdict, "checks": chk, "lines": L}


def mkspec(old_spec, arms, logdir):
    """A copy of the old spec limited to `arms` (every per-arm table filtered; compare / predict entries of dropped arms removed; arm logs re-pointed to logdir)."""
    s = json.loads(json.dumps(old_spec))
    keep = [a for a in arms if a in s["arms"]]
    unknown = [a for a in arms if a not in s["arms"]]
    if unknown:
        raise SystemExit("ft_dv2 mkspec: arm(s) not in the old spec: %s" % ",".join(unknown))
    s["arms"] = {a: s["arms"][a] for a in keep}
    for a, v in s["arms"].items():
        v.setdefault("config", {})["log"] = "%s/%s.log" % (logdir.rstrip("/"), a)
    for key in ("classes", "proof", "forbid"):
        if isinstance(s.get(key), dict):
            s[key] = {a: v for a, v in s[key].items() if a in s["arms"]}
    if isinstance(s.get("compare"), list):
        s["compare"] = [c for c in s["compare"] if c["arm"] in s["arms"] and all(r in s["arms"] for r in c["ref"])]
    if isinstance(s.get("predict"), list):
        s["predict"] = [p for p in s["predict"] if p["arm"] in s["arms"]]
    s["note"] = "FTVAL (driver re-validation): " + str(s.get("note", ""))[:200]
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mkspec")
    m.add_argument("old_spec")
    m.add_argument("out_spec")
    m.add_argument("--arms", required=True)
    m.add_argument("--logdir", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--old", required=True)
    j.add_argument("--new", required=True)
    j.add_argument("--ctl")
    j.add_argument("--anchor", default="ecap-ref")
    j.add_argument("--arms", default="base,ecap-ref,base-late")
    j.add_argument("--new-min", type=float)
    j.add_argument("--ctl-min", type=float)
    j.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "mkspec":
        s = mkspec(json.load(open(a.old_spec)), a.arms.split(","), a.logdir)
        json.dump(s, open(a.out_spec, "w"), indent=1)
        print("ftval spec: %d arms (%s)" % (len(s["arms"]), ",".join(s["arms"])))
        return 0
    old, new = load(a.old), load(a.new)
    ctl = load(a.ctl) if a.ctl else None
    miss = [x for x in ("sum", "stdout", "jsonl") if old[x] is None or new[x] is None]
    if miss:
        print("FV_ERROR missing file(s) %s" % ",".join(miss))
        print("DRIVER_VALIDATION2 verdict=REJECT checks=missing-files")
        return 3
    r = judge(old, new, ctl, a.anchor, tuple(a.arms.split(",")), a.new_min, a.ctl_min)
    txt = "\n".join(r["lines"])
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
