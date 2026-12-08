#!/usr/bin/env python3
"""trn_spec.py cut SRC.json OUT.json ARMS LOGDIR LOGTAG EXE : cut the tail-renorm gate spec to the wanted arms ('ref' always first = the stock that is scored twice), point every arm's
                                                            engine log at LOGDIR/engine-LOGTAG-ARM.log, REFUSE (exit 2) unless every kept arm runs the one binary EXE and the arm env matches
                                                            the arm name: ref = no cap switch; tailN = STRATA_ROUTE_TAIL_SKIP=N only; tailNr = STRATA_ROUTE_TAIL_SKIP=N + STRATA_ROUTE_TAIL_RENORM=1.
   trn_spec.py cases SRC.json OUT.json CASES               rewrite the cases of the screen spec (comma list), nothing else.
Stdlib only; reads one file, writes one file.  (Adapted from tailgate/tl_spec.py: that one refuses a renorm arm name.)"""
import json, re, sys

CAPVARS = ("STRATA_VERIFY_ECAP", "STRATA_VERIFY_ECAP_MIN_ROWS", "STRATA_VERIFY_ECAP_WBUDGET", "STRATA_ROUTE_TAIL_SKIP", "STRATA_ROUTE_TAIL_RENORM", "STRATA_REQUEST_ECAP", "STRATA_REQUEST_POLICY")


def expected(name):
    if name == "ref":
        return {}
    m = re.fullmatch(r"tail(\d)(r?)", name)
    if not m:
        sys.exit("trn_spec: arm name %r has no known meaning" % name)
    e = {"STRATA_ROUTE_TAIL_SKIP": m.group(1)}
    if m.group(2):
        e["STRATA_ROUTE_TAIL_RENORM"] = "1"
    return e


def cut(src, out, names, logdir, tag, exe):
    s = json.load(open(src))
    want = ["ref"] + [n for n in names.split(",") if n and n != "ref"]
    bad = [n for n in want if n not in s["arms"]]
    if bad:
        sys.exit("trn_spec: unknown arm(s) %s (spec has %s)" % (bad, list(s["arms"])))
    if len(set(want)) != len(want):
        sys.exit("trn_spec: duplicate arm in %s" % want)
    if len(want) < 2:
        sys.exit("trn_spec: no candidate arm named in %s" % names)
    arms = {}
    for n in want:
        a = s["arms"][n]
        if a.get("exe") != exe:
            sys.exit("trn_spec: arm %s exe %r != %r (same-binary rule)" % (n, a.get("exe"), exe))
        env = a.setdefault("env", {})
        env.pop("STRATA_DECODE_TIMING", None)
        got = {k: env[k] for k in CAPVARS if k in env}
        if got != expected(n):
            sys.exit("trn_spec: arm %s cap env %s != expected %s" % (n, got, expected(n)))
        a.setdefault("config", {})["log"] = "%s/engine-%s-%s.log" % (logdir, tag, n)
        arms[n] = a
    s["arms"] = arms
    json.dump(s, open(out, "w"), indent=1)
    print("trn_spec: wrote %s arms %s exe %s" % (out, want, exe))


def cases(src, out, names):
    s = json.load(open(src))
    c = [x for x in names.split(",") if x]
    if not c:
        sys.exit("trn_spec: no case")
    s["cases"] = c
    json.dump(s, open(out, "w"), indent=1)
    print("trn_spec: wrote %s cases %s" % (out, c))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "cut" and len(sys.argv) == 8:
        cut(*sys.argv[2:8])
    elif len(sys.argv) == 5 and sys.argv[1] == "cases":
        cases(*sys.argv[2:5])
    else:
        sys.exit(__doc__)
