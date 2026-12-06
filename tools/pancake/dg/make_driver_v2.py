#!/usr/bin/env python3
"""make_driver_v2.py BASE_abtest_ft.py OUT_abtest_ft2.py [--diff OUT.diff] - applies the early-abort FIX to the fast-start driver COPY.  Stdlib only, no GPU.

BASE must have sha1 6d01196803d81fb9085da45739b468b2734b3682 (the file that ran as stage ftval2 and sits at dev27wt/tools/pancake/abtest_ft.py on the box).  Every replacement must
match exactly once or nothing is written.  The live harness (abtest.py) is never read or written; the output is a NEW file next to the old copy.
What changes (see ft_abort_rule.py for the why):  the abort decision goes through AbortPolicy (anchor floor, per-slot cap, stage cap, time budget, observation window); a
slow start the policy keeps is printed SLOW-KEPT and its record gets slow_load=<rate>; an abort prints NOT-MEASURED (not START-FAILED); the run ends with EARLY-REPORT and
EARLY-FAIL (rc 2) when a planned arm has no record.  New flags: --early-max-stage, --early-waste-s, --early-min-window, --early-anchor; --early-retries now defaults to 1.
"""
import difflib
import hashlib
import sys

BASE_SHA1 = "6d01196803d81fb9085da45739b468b2734b3682"

R = []   # (old, new)

R.append(('''EARLY = {"rate": 0.0, "retries": 3, "pause": 5.0, "interleave": False, "aborts": 0}
''', '''EARLY = {"rate": 0.0, "retries": 1, "pause": 5.0, "interleave": False, "aborts": 0}
POLICY = None   # the AbortPolicy of this run (ft_abort_rule.py), made in main() when --early-abort-load > 0
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ft_abort_rule as FTR
except Exception:   # noqa: BLE001  (the argument checker reads this file without a __file__: the rule is only needed when --early-abort-load > 0)
    FTR = None


def set_policy(**kw):
    global POLICY
    POLICY = FTR.AbortPolicy(**kw)
'''))

R.append(('''    if EARLY["rate"] <= 0:
        return False
    rate = load_rate_since(log, s0)
    if rate is not None and rate < EARLY["rate"]:
        EARLY["aborts"] += 1
        say(f"EARLY-ABORT {name}: pack load {rate:g} GiB/s < {EARLY['rate']:g} (slow box state, visible at load time): engine stopped, start redone")
        stop_servers()
        return True
    return False
''', '''    EARLY.pop("slow_rate", None)
    if EARLY["rate"] <= 0:
        return False
    rate = load_rate_since(log, s0)
    gib = None
    try:
        gib = FTR.parse_load("\\n".join(log_lines(log)[s0:]))[0]
    except (OSError, ValueError, TypeError, AttributeError):
        gib = None
    action, reason = POLICY.decide(EARLY.get("slot", name), name, rate, gib)
    if action == FTR.KEEP_SLOW:   # slow load, but the policy keeps the start (anchor floor / redo cap / stage budget): measured, flagged, never discarded
        EARLY["slow_rate"] = rate
        say(f"SLOW-KEPT {name}: pack load {rate:g} GiB/s < {EARLY['rate']:g}, the start is kept and flagged slow_load ({reason})")
        return False
    if action == FTR.ABORT:
        EARLY["aborts"] += 1
        say(f"EARLY-ABORT {name}: pack load {rate:g} GiB/s < {EARLY['rate']:g} ({reason}): engine stopped, this start is NOT MEASURED and is redone")
        stop_servers()
        return True
    return False
'''))

# shared-start loop: START-FAILED -> NOT-MEASURED for an abort, slot id, kept counter, slow flag
R.append(('''                    if err.startswith(("slow load", "start crashed")):
                        print(f"START-FAILED {sid} {err}", flush=True)
                        stop_servers()
                    if err.startswith("slow load") and slow_n < (EARLY["retries"] if "early abort" in err else 1):
                        slow_n += 1
                        if "early abort" in err:''', '''                    if err.startswith(("slow load", "start crashed")):
                        print(f"NOT-MEASURED {sid} {err}" if "early abort" in err else f"START-FAILED {sid} {err}", flush=True)
                        stop_servers()
                    if err.startswith("slow load") and slow_n < (EARLY["retries"] if "early abort" in err else 1):
                        slow_n += 1
                        if "early abort" in err:'''))

R.append(('''                for rr in recs:
                    records.append(rr)
                    out.write(json.dumps(rr) + "\\n")''', '''                for rr in recs:
                    if EARLY.get("slow_rate") is not None:
                        rr["slow_load"] = EARLY["slow_rate"]
                    if POLICY is not None:
                        POLICY.note_kept(rr["arm"])
                    records.append(rr)
                    out.write(json.dumps(rr) + "\\n")'''))

R.append(('''                sid = f"{work.name}-s{n_start}"
''', '''                sid = f"{work.name}-s{n_start}"
                EARLY["slot"] = (r, gi)
'''))

# one start per arm loop
R.append(('''            ROT[1] = r
            TUNE.clear()
            TUNE.update(spec["arms"][arm].get("request_overrides") or {})   # one start per arm: the arm's knob rides on every request of its start''',
          '''            ROT[1] = r
            EARLY["slot"] = (r, arm, i)   # the slot of this start (an abort and its redo share it)
            TUNE.clear()
            TUNE.update(spec["arms"][arm].get("request_overrides") or {})   # one start per arm: the arm's knob rides on every request of its start'''))

R.append(('''                if err.startswith(("slow load", "start crashed")):
                    print(f"START-FAILED {arm} {err}", flush=True)
                    stop_servers()   # (no record: the start is invalid)''', '''                if err.startswith(("slow load", "start crashed")):
                    print(f"NOT-MEASURED {arm} {err}" if "early abort" in err else f"START-FAILED {arm} {err}", flush=True)
                    stop_servers()   # (no record: the start is invalid)'''))

R.append(('''            rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "rep": r, "arm": arm, "attempt": attempt, "clean": clean, **res,
                   "opts": opts}
''', '''            rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "rep": r, "arm": arm, "attempt": attempt, "clean": clean, **res,
                   "opts": opts}
            if EARLY.get("slow_rate") is not None:
                rec["slow_load"] = EARLY["slow_rate"]   # kept although the pack load was slow (see SLOW-KEPT): the reader decides what to do with it
            if POLICY is not None:
                POLICY.note_kept(arm)
'''))

# end of run: report + loud failure
R.append(('''    results, dropped = select(records)   # gate: per arm and rep the first clean attempt, else the quietest (as above)
''', '''    if EARLY["rate"] > 0 and POLICY is not None:
        print(POLICY.report(), flush=True)
        missing = [x for x in arms if x != WARM_ARM and not any(rr["arm"] == x for rr in records)]
        if missing:
            EARLY["fail"] = True
            print(f"EARLY-FAIL: no record for arm(s) {', '.join(missing)} (every start of the slot failed, or SOFT-STOP skipped it): the result is NOT complete", flush=True)
    results, dropped = select(records)   # gate: per arm and rep the first clean attempt, else the quietest (as above)
'''))

R.append(('''    if dispatch_report_enabled():
        print_dispatch_verdicts(records, spec, ref_arm)


if __name__ == "__main__":''', '''    if dispatch_report_enabled():
        print_dispatch_verdicts(records, spec, ref_arm)
    return 2 if EARLY.get("fail") else None


if __name__ == "__main__":'''))

# arguments
R.append(('''    ap.add_argument("--early-retries", type=int, default=3, help="with --early-abort-load: redos per start slot before the slow start is kept")
''', '''    ap.add_argument("--early-retries", type=int, default=1, help="with --early-abort-load: aborts (then redos) per start slot before the slow start is KEPT and flagged (measured slow runs last 5-7 min: more redos only burn loads)")
    ap.add_argument("--early-max-stage", type=int, default=2, help="with --early-abort-load: aborts per run; past it slow starts are kept and flagged")
    ap.add_argument("--early-waste-s", type=float, default=300.0, help="with --early-abort-load: seconds of discarded loads per run; past it slow starts are kept and flagged")
    ap.add_argument("--early-min-window", type=float, default=20.0, help="with --early-abort-load: a load shorter than this many seconds (GiB / rate) is never judged slow")
    ap.add_argument("--early-anchor", nargs="*", default=[], metavar="ARM", help="with --early-abort-load: arms that are never aborted while they hold no kept start (base*, warmup and the closing base always are)")
'''))

R.append(('''    EARLY.update(rate=max(0.0, a.early_abort_load), retries=max(0, a.early_retries), pause=max(0.0, a.early_pause), interleave=bool(a.interleave))
''', '''    EARLY.update(rate=max(0.0, a.early_abort_load), retries=max(0, a.early_retries), pause=max(0.0, a.early_pause), interleave=bool(a.interleave))
    if EARLY["rate"] > 0:
        if FTR is None:
            raise SystemExit("abtest: --early-abort-load needs ft_abort_rule.py next to this file")
        set_policy(rate=EARLY["rate"], max_slot=EARLY["retries"], max_stage=a.early_max_stage, max_waste_s=a.early_waste_s,
                   min_window_s=a.early_min_window, anchors=tuple(a.early_anchor or ()))
'''))

# the regime canary's LOAD half is delegated to the abort policy while --early-abort-load is on: a start the policy KEEPS (slow, flagged) must not be discarded again by the
# canary after its measurement (that was the old ~190 s redo); the PREFILL half of the canary stays as it was
R.append(('regime_of({"rows": [x for rr in recs for x in rr["rows"]]}, log_out, a.regime_prefill_min, a.regime_load_min)',
          'regime_of({"rows": [x for rr in recs for x in rr["rows"]]}, log_out, a.regime_prefill_min, 0.0 if EARLY["rate"] > 0 else a.regime_load_min)'))
R.append(('regime_of(res, str(work / f"{arm}-r{r}-a{attempt}.out"), a.regime_prefill_min, a.regime_load_min)',
          'regime_of(res, str(work / f"{arm}-r{r}-a{attempt}.out"), a.regime_prefill_min, 0.0 if EARLY["rate"] > 0 else a.regime_load_min)'))


def apply(src):
    for old, new in R:
        n = src.count(old)
        if n != 1:
            raise SystemExit("make_driver_v2: a replacement matches %d times (need 1): %r" % (n, old[:90]))
        src = src.replace(old, new)
    return src


def main(argv):
    args = [x for x in argv if not x.startswith("--diff")]
    diff = argv[argv.index("--diff") + 1] if "--diff" in argv else None
    if diff:
        args = [x for x in args if x != diff]
    if len(args) != 2:
        raise SystemExit(__doc__)
    base, out = args
    raw = open(base, "rb").read()
    sha = hashlib.sha1(raw).hexdigest()
    if sha != BASE_SHA1:
        raise SystemExit("make_driver_v2: base sha1 %s is not %s" % (sha, BASE_SHA1))
    src = raw.decode("utf-8")
    new = apply(src)
    compile(new, out, "exec")
    open(out, "wb").write(new.encode("utf-8"))
    if diff:
        d = "".join(difflib.unified_diff(src.splitlines(True), new.splitlines(True), "abtest_ft.py", "abtest_ft2.py", n=2))
        open(diff, "w", encoding="utf-8", newline="\n").write(d)
    print("abtest_ft2.py written: sha1 %s, %d lines" % (hashlib.sha1(new.encode("utf-8")).hexdigest(), new.count("\n")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
