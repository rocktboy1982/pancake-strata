#!/usr/bin/env python3
"""tl_spec.py SRC.json OUT.json ARMS LOGDIR LOGTAG EXE : cut a tailgate gate spec to the wanted arms (comma list; 'ref' always first = the stock that is scored twice),
point every arm's engine log at LOGDIR/engine-LOGTAG-ARM.log, and REFUSE (exit 2) unless
  - every kept arm runs the one binary EXE (same-binary rule),
  - the arm env matches the arm name: ref = no cap switch at all; ecap = ECAP 0 + MIN_ROWS 5 and no tail; tailN = STRATA_ROUTE_TAIL_SKIP=N and no ECAP.
Stdlib only; reads one file, writes one file."""
import json, re, sys

src, out, names, logdir, tag, exe = sys.argv[1:7]
s = json.load(open(src))
want = ["ref"] + [n for n in names.split(",") if n and n != "ref"]
bad = [n for n in want if n not in s["arms"]]
if bad:
    sys.exit("tl_spec: unknown arm(s) %s (spec has %s)" % (bad, list(s["arms"])))
if len(set(want)) != len(want):
    sys.exit("tl_spec: duplicate arm in %s" % want)
if len(want) < 2:
    sys.exit("tl_spec: no candidate arm named in TL_ARMS=%s" % names)
CAPVARS = ("STRATA_VERIFY_ECAP", "STRATA_VERIFY_ECAP_MIN_ROWS", "STRATA_VERIFY_ECAP_WBUDGET", "STRATA_ROUTE_TAIL_SKIP", "STRATA_REQUEST_ECAP", "STRATA_REQUEST_POLICY")
arms = {}
for n in want:
    a = s["arms"][n]
    if a.get("exe") != exe:
        sys.exit("tl_spec: arm %s exe %r != %r (same-binary rule)" % (n, a.get("exe"), exe))
    env = a.setdefault("env", {})
    env.pop("STRATA_DECODE_TIMING", None)
    got = {k: env[k] for k in CAPVARS if k in env}
    if n == "ref":
        exp = {}
    elif n == "ecap":
        exp = {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5"}
    else:
        m = re.fullmatch(r"tail(\d)", n)
        if not m:
            sys.exit("tl_spec: arm name %r has no known meaning" % n)
        exp = {"STRATA_ROUTE_TAIL_SKIP": m.group(1)}
    if got != exp:
        sys.exit("tl_spec: arm %s cap env %s != expected %s" % (n, got, exp))
    a.setdefault("config", {})["log"] = "%s/engine-%s-%s.log" % (logdir, tag, n)
    arms[n] = a
s["arms"] = arms
json.dump(s, open(out, "w"), indent=1)
print("tl_spec: wrote %s arms %s exe %s" % (out, want, exe))
