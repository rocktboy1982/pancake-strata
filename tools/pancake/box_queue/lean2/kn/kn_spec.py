#!/usr/bin/env python3
"""kn_spec.py cut SRC.json OUT.json ARMS EXE REPS [CASES] : cut the kernels screen spec (1700) to the wanted arms in the given order ('warmup' is put first when it is not named: the first start of a
   build is slow; 'ref' must be named), set reps (the follow-up uses 2) and, when CASES is not empty, the cases (comma list), REFUSE (exit 2) unless every kept arm runs the one binary EXE and the arm env
   matches the arm name exactly:
     warmup / ref / ref-late : none of STRATA_NH_TILE, STRATA_RDNA_Q6K, STRATA_RDNA_UNR
     t192 / t256             : STRATA_NH_TILE=192 / 256 only
     rq                      : STRATA_RDNA_Q6K=1 only
     rq-unr8 / rq-unr4       : STRATA_RDNA_Q6K=1 + STRATA_RDNA_UNR=8 / 4 only
   The proof list of the spec is cut to the kept arms.  Stdlib only; reads one file, writes one file.  (Adapted from trailing tailrenorm/trn_spec.py.)
   LEAN (lean2, trailing flag --lean, set by kn_run.sh under PREREAD=1): 'warmup' is NOT added and 'ref-late' is removed (the screen has no warmup start and no late arm; drift_check False);
   without the flag the behavior is exactly as before."""
import json, re, sys

SW = ("STRATA_NH_TILE", "STRATA_RDNA_Q6K", "STRATA_RDNA_UNR")


def expected(name):
    if name in ("warmup", "ref", "ref-late"):
        return {}
    m = re.fullmatch(r"t(192|256)", name)
    if m:
        return {"STRATA_NH_TILE": m.group(1)}
    if name == "rq":
        return {"STRATA_RDNA_Q6K": "1"}
    m = re.fullmatch(r"rq-unr(4|8)", name)
    if m:
        return {"STRATA_RDNA_Q6K": "1", "STRATA_RDNA_UNR": m.group(1)}
    sys.exit("kn_spec: arm name %r has no known meaning" % name)


def cut(src, out, names, exe, reps, cases, lean=False):
    s = json.load(open(src))
    want = [n for n in names.split(",") if n]
    if lean:
        want = [n for n in want if n not in ("warmup", "ref-late")]
    if "ref" not in want:
        sys.exit("kn_spec: ref must be named in %s" % names)
    if "warmup" not in want and not lean:
        want = ["warmup"] + want
    if len(set(want)) != len(want):
        sys.exit("kn_spec: duplicate arm in %s" % want)
    bad = [n for n in want if n not in s["arms"]]
    if bad:
        sys.exit("kn_spec: unknown arm(s) %s (spec has %s)" % (bad, list(s["arms"])))
    arms = {}
    for n in want:
        a = s["arms"][n]
        if a.get("exe") != exe:
            sys.exit("kn_spec: arm %s exe %r != %r (same-binary rule)" % (n, a.get("exe"), exe))
        env = a.get("env", {})
        got = {k: env[k] for k in SW if k in env}
        if got != expected(n):
            sys.exit("kn_spec: arm %s switch env %s != expected %s" % (n, got, expected(n)))
        arms[n] = a
    s["arms"] = arms
    s["proof"] = {k: v for k, v in s.get("proof", {}).items() if k in arms}
    s["reps"] = int(reps)
    if lean:
        s["drift_check"] = False
    if cases:
        c = [x for x in cases.split(",") if x]
        s["cases"] = c
    json.dump(s, open(out, "w"), indent=1)
    print("kn_spec: wrote %s arms %s reps %s cases %s exe %s" % (out, want, s["reps"], s["cases"], exe))


if __name__ == "__main__":
    LEANF = "--lean" in sys.argv
    if LEANF:
        sys.argv.remove("--lean")
    if len(sys.argv) in (7, 8) and sys.argv[1] == "cut":
        cut(*(sys.argv[2:7] + [sys.argv[7] if len(sys.argv) == 8 else ""]), lean=LEANF)
    else:
        sys.exit(__doc__)
