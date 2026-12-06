"""make_driver_v2.py BASE_abtest_ft.py OUT_driver.py [--diff OUT.diff] [--rule-module NAME] - applies the early-abort FIX to the fast-start driver COPY.  Stdlib only, no GPU.

BASE must have sha1 6d01196803d81fb9085da45739b468b2734b3682 (the file that ran as stage ftval2 and sits at dev27wt/tools/pancake/abtest_ft.py on the box).  Every patch must match
exactly once or nothing is written (the error names the patch, the count and the text it looked for).  The live harness (abtest.py) is never read or written; the output is a NEW file.
What changes (see ft_abort_rule.py for the why): the abort decision goes through AbortPolicy (anchor redos, per-slot cap, run budgets, observation window); a slow start the policy keeps is
printed SLOW-KEPT and its record gets slow_load=<rate>; an abort prints NOT-MEASURED (not START-FAILED); the run ends with EARLY-REPORT and EARLY-FAIL (rc 2) when a planned arm has no
record.  Flags: --early-max-stage, --early-waste-s, --early-min-window, --early-anchor, --early-anchor-redos, --gate-fast-loads, --gate-max-wait-min; --early-retries defaults to 1.
--rule-module NAME: the module the driver imports the policy from (default ft_abort_rule; the box copy of the 2026-12-07 rule is a NEW file name so the ftval3 files stay as reviewed).
"""
import argparse
import difflib
import hashlib
import sys

BASE_SHA1 = "6d01196803d81fb9085da45739b468b2734b3682"
RULE_TOKEN = "@RULE_MODULE@"

PATCHES = []   # (name, old, new)


def patch(name, old, new):
    PATCHES.append((name, old, new))


patch("policy-import", '''EARLY = {"rate": 0.0, "retries": 3, "pause": 5.0, "interleave": False, "aborts": 0}
''', '''EARLY = {"rate": 0.0, "retries": 1, "pause": 5.0, "interleave": False, "aborts": 0}
POLICY = None   # the AbortPolicy of this run (@RULE_MODULE@.py), made in main() when --early-abort-load > 0
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import @RULE_MODULE@ as FTR
except Exception:   # noqa: BLE001  (the argument checker reads this file without a __file__: the rule is only needed when --early-abort-load > 0)
    FTR = None


def set_policy(**kw):
    global POLICY
    POLICY = FTR.AbortPolicy(**kw)
''')

patch("early-abort-decision", '''    if EARLY["rate"] <= 0:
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
    if action == FTR.KEEP_SLOW:   # slow load, but the policy keeps the start (redo cap / run budget): measured, flagged, never discarded
        EARLY["slow_rate"] = rate
        say(f"SLOW-KEPT {name}: pack load {rate:g} GiB/s < {EARLY['rate']:g}, the start is kept and flagged slow_load ({reason})")
        return False
    if action == FTR.ABORT:
        EARLY["aborts"] += 1
        say(f"EARLY-ABORT {name}: pack load {rate:g} GiB/s < {EARLY['rate']:g} ({reason}): engine stopped, this start is NOT MEASURED and is redone")
        stop_servers()
        return True
    return False


def box_gate(a, spec, base, work, first_arm, say=print, clock=time.time, nap=time.sleep):
    """--gate-fast-loads N: before the first measured start, load-only probes (engine start, read the load rate, stop) until N engine loads in a row were fast, at most
    --gate-max-wait-min minutes; then the run goes on (flagged GATE-TIMEOUT when the gate gave up).  Each probe costs one load (65-110 s)."""
    gate = FTR.FastLoadGate(a.gate_fast_loads, EARLY["rate"] or 0.8, a.gate_max_wait_min * 60.0)
    t0 = clock()
    while True:
        cfg_path = str(work / "gate.json")
        cfg = make_config(base, spec["arms"][first_arm], cfg_path)
        s0 = len(log_lines(cfg.get("log")))
        try:
            srv, err = start_server(cfg_path, str(work / f"gate-p{gate.probes}.out"), a.port)
            rate = None if err else load_rate_since(cfg.get("log"), s0)
        except Exception as e:   # noqa: BLE001  a probe that cannot start counts as a slow load
            rate = None
        stop_servers()
        d = gate.feed(rate, clock() - t0)
        say(f"GATE-PROBE {gate.probes}: load {'none' if rate is None else '%g GiB/s' % rate}: {d.reason}")
        if d.action != FTR.WAIT:
            break
        nap(max(EARLY["pause"], 5.0))
    EARLY["gate_timeout"] = d.action == FTR.GIVE_UP
    say(("GATE-TIMEOUT " if EARLY["gate_timeout"] else "GATE-OPEN ") + f"after {clock() - t0:.0f} s and {gate.probes} probe(s): {d.reason}")
    return d
''')

# shared-start loop: START-FAILED -> NOT-MEASURED for an abort, slot id, slow flag
patch("shared-not-measured", '''                    if err.startswith(("slow load", "start crashed")):
                        print(f"START-FAILED {sid} {err}", flush=True)
                        stop_servers()''', '''                    if err.startswith(("slow load", "start crashed")):
                        print(f"NOT-MEASURED {sid} {err}" if "early abort" in err else f"START-FAILED {sid} {err}", flush=True)
                        stop_servers()''')
patch("shared-slow-flag", '''                for rr in recs:
                    records.append(rr)
                    out.write(json.dumps(rr) + "\\n")''', '''                for rr in recs:
                    if EARLY.get("slow_rate") is not None:
                        rr["slow_load"] = EARLY["slow_rate"]
                    records.append(rr)
                    out.write(json.dumps(rr) + "\\n")''')
patch("shared-slot", '''                sid = f"{work.name}-s{n_start}"
''', '''                sid = f"{work.name}-s{n_start}"
                EARLY["slot"] = (r, gi)
''')

# one start per arm loop
patch("arm-slot", '''            ROT[1] = r
            TUNE.clear()
            TUNE.update(spec["arms"][arm].get("request_overrides") or {})   # one start per arm: the arm's knob rides on every request of its start''',
      '''            ROT[1] = r
            EARLY["slot"] = (r, arm, i)   # the slot of this start (an abort and its redo share it)
            TUNE.clear()
            TUNE.update(spec["arms"][arm].get("request_overrides") or {})   # one start per arm: the arm's knob rides on every request of its start''')
patch("arm-not-measured", '''                if err.startswith(("slow load", "start crashed")):
                    print(f"START-FAILED {arm} {err}", flush=True)
                    stop_servers()   # (no record: the start is invalid)''', '''                if err.startswith(("slow load", "start crashed")):
                    print(f"NOT-MEASURED {arm} {err}" if "early abort" in err else f"START-FAILED {arm} {err}", flush=True)
                    stop_servers()   # (no record: the start is invalid)''')
patch("arm-slow-flag", '''            rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "rep": r, "arm": arm, "attempt": attempt, "clean": clean, **res,
                   "opts": opts}
''', '''            rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "rep": r, "arm": arm, "attempt": attempt, "clean": clean, **res,
                   "opts": opts}
            if EARLY.get("slow_rate") is not None:
                rec["slow_load"] = EARLY["slow_rate"]   # kept although the pack load was slow (see SLOW-KEPT): the reader decides what to do with it
''')

# end of run: report + loud failure
patch("end-report", '''    results, dropped = select(records)   # gate: per arm and rep the first clean attempt, else the quietest (as above)
''', '''    if EARLY["rate"] > 0 and POLICY is not None:
        print(POLICY.report(), flush=True)
        missing = [x for x in arms if x != WARM_ARM and not any(rr["arm"] == x for rr in records)]
        if missing:
            EARLY["fail"] = True
            print(f"EARLY-FAIL: no record for arm(s) {', '.join(missing)} (every start of the slot failed, or SOFT-STOP skipped it): the result is NOT complete", flush=True)
    results, dropped = select(records)   # gate: per arm and rep the first clean attempt, else the quietest (as above)
''')
patch("exit-code", '''    if dispatch_report_enabled():
        print_dispatch_verdicts(records, spec, ref_arm)


if __name__ == "__main__":''', '''    if dispatch_report_enabled():
        print_dispatch_verdicts(records, spec, ref_arm)
    return 2 if EARLY.get("fail") else None


if __name__ == "__main__":''')

# arguments
patch("arguments", '''    ap.add_argument("--early-retries", type=int, default=3, help="with --early-abort-load: redos per start slot before the slow start is kept")
''', '''    ap.add_argument("--early-retries", type=int, default=1, help="with --early-abort-load: aborts (then redos) per start slot of a NON-anchor arm before the slow start is KEPT and flagged (measured slow runs last 5-7 min: more redos only burn loads)")
    ap.add_argument("--early-anchor-redos", type=int, default=2, help="with --early-abort-load: redos of a slow ANCHOR start (base*, warmup, base-late, --early-anchor arms) per slot; all tries slow = the last is kept, flagged SLOW-KEPT (the verdict is INCONCLUSIVE-REGIME)")
    ap.add_argument("--early-max-stage", type=int, default=8, help="with --early-abort-load: aborts per run; past it slow starts are kept and flagged")
    ap.add_argument("--early-waste-s", type=float, default=900.0, help="with --early-abort-load: seconds of discarded loads per run (8 aborts x ~110 s); past it slow starts are kept and flagged")
    ap.add_argument("--early-min-window", type=float, default=20.0, help="with --early-abort-load: a load shorter than this many seconds (GiB / rate) is never judged slow")
    ap.add_argument("--early-anchor", nargs="*", default=[], metavar="ARM", help="with --early-abort-load: arms treated like the base (redone up to --early-anchor-redos times; base*, warmup and the closing base always are)")
    ap.add_argument("--gate-fast-loads", type=int, default=0, metavar="N", help="box-state gate: before the first measured start wait until N engine loads in a row were fast (load-only probes); 0 = off")
    ap.add_argument("--gate-max-wait-min", type=float, default=15.0, help="with --gate-fast-loads: give up after this many minutes and go on, flagged GATE-TIMEOUT")
''')
patch("policy-setup", '''    EARLY.update(rate=max(0.0, a.early_abort_load), retries=max(0, a.early_retries), pause=max(0.0, a.early_pause), interleave=bool(a.interleave))
''', '''    EARLY.update(rate=max(0.0, a.early_abort_load), retries=max(0, a.early_retries), pause=max(0.0, a.early_pause), interleave=bool(a.interleave))
    if EARLY["rate"] > 0 or a.gate_fast_loads > 0:
        if FTR is None:
            raise SystemExit("abtest: --early-abort-load / --gate-fast-loads need @RULE_MODULE@.py next to this file")
    if EARLY["rate"] > 0:
        set_policy(rate=EARLY["rate"], max_slot=EARLY["retries"], anchor_redos=max(0, a.early_anchor_redos), max_stage=a.early_max_stage, max_waste_s=a.early_waste_s,
                   min_window_s=a.early_min_window, anchors=tuple(a.early_anchor or ()))
        EARLY["retries"] = POLICY.max_redos   # the redo loops below allow what the policy allows; the policy decides who is redone
''')
patch("gate-call", '''    if shared:   # "share_start": arms that differ only in request_overrides run as blocks inside one engine start
''', '''    if a.gate_fast_loads > 0:
        box_gate(a, spec, base, work, ref_arm)
    if shared:   # "share_start": arms that differ only in request_overrides run as blocks inside one engine start
''')

# the regime canary's LOAD half is delegated to the abort policy while --early-abort-load is on: a start the policy KEEPS (slow, flagged) must not be discarded again by the
# canary after its measurement (that was the old ~190 s redo); the PREFILL half of the canary stays as it was
patch("canary-load-shared", 'regime_of({"rows": [x for rr in recs for x in rr["rows"]]}, log_out, a.regime_prefill_min, a.regime_load_min)',
      'regime_of({"rows": [x for rr in recs for x in rr["rows"]]}, log_out, a.regime_prefill_min, 0.0 if EARLY["rate"] > 0 else a.regime_load_min)')
patch("canary-load-arm", 'regime_of(res, str(work / f"{arm}-r{r}-a{attempt}.out"), a.regime_prefill_min, a.regime_load_min)',
      'regime_of(res, str(work / f"{arm}-r{r}-a{attempt}.out"), a.regime_prefill_min, 0.0 if EARLY["rate"] > 0 else a.regime_load_min)')


def apply(src, rule_module="ft_abort_rule"):
    """src with every patch applied; SystemExit with the patch name and count when one does not match exactly once."""
    for name, old, new in PATCHES:
        n = src.count(old)
        if n != 1:
            raise SystemExit("make_driver_v2: patch '%s' matches %d times in the base driver (need exactly 1): %r" % (name, n, old.strip()[:100]))
        src = src.replace(old, new)
    return src.replace(RULE_TOKEN, rule_module)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--diff")
    ap.add_argument("--rule-module", default="ft_abort_rule")
    a = ap.parse_args(argv)
    raw = open(a.base, "rb").read()
    sha = hashlib.sha1(raw).hexdigest()
    if sha != BASE_SHA1:
        raise SystemExit("make_driver_v2: base sha1 %s is not %s" % (sha, BASE_SHA1))
    src = raw.decode("utf-8")
    new = apply(src, a.rule_module)
    compile(new, a.out, "exec")
    open(a.out, "wb").write(new.encode("utf-8"))
    if a.diff:
        d = "".join(difflib.unified_diff(src.splitlines(True), new.splitlines(True), "abtest_ft.py", "driver.py", n=2))
        open(a.diff, "w", encoding="utf-8", newline=chr(10)).write(d)
    print("driver written: sha1 %s, %d lines" % (hashlib.sha1(new.encode("utf-8")).hexdigest(), new.count(chr(10))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
