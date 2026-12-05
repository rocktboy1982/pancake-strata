#!/usr/bin/env python3
"""pf_lean.py - the LEAN SCREEN transform and helpers.  stdlib only, no GPU, no engine.  PC-written 2026-12-05, NOT RUN on the box.  Owner order 2026-12-05 (2) and (3).

  python3 pf_lean.py spec IN.json OUT.json [--block K]     lean copy of a spec (see below); prints a one-line summary
  python3 pf_lean.py noisespec IN.json OUT.json [--block K] the spec of the noise-floor stage: ONLY the base arm (the first arm that is not 'warmup'), same cases / env / binary
  python3 pf_lean.py args --pmin N [--block K] [--retries R] the abtest argument tail of a lean screen (printed, nothing run)
  python3 pf_lean.py packs SPEC.json                       the model / pack paths of the spec's arms (for pf_preread.sh), one per line
  python3 pf_lean.py cases SPEC.json                       the spec's cases, space separated

What `spec` does (PREREAD=1 design of the owner order):
  - drops the 'warmup' arm (an extra engine start of the base, never judged: its job - warm page cache - is done by pf_preread.sh and the harness's own ABTEST_PREREAD=1);
  - drops the late control arms ('base-late', '<x>-late', 'stock-late') whose body equals the base arm's (log path ignored) - the drift decision comes from the stored noise floor
    (results/noise-floor.json, pf_noise.sh) instead of one more start; and it sets drift_check False so abtest does not append its own 'base-late';
  - removes the dropped arms from 'compare' / 'proof' / 'predict' / 'forbid' and from the refs of the other arms;
  - --block K (4..6): mode 'block' = tier confirm with K passes per start; the spec gets "reps": K.  Without --block: mode 'screen1' = tier screen (one start per arm, 2 requests per case).
A spec that has no 'warmup' / late arm passes through unchanged (idempotent).  Original arms keep their order; the first remaining arm is the base.

TIER FACTS (read from the harness source tools/pancake/abtest.py of origin/dev-v0227, main()): --tier screen forces reps = 1 and 2 requests per case per start, ignores --reps,
and REJECTS --block and --outlier robust (ap.error).  So reps per start of 4-6 need --tier confirm --block K: that tier runs MAX(2, ceil(reps / K)) starts per arm
(A B B A ...), i.e. at least TWO starts per arm.  Cost: 2 x (N+1) starts for N arms, each start = S + warm-up request + K passes.
"""
import argparse, copy, json, os, re, sys

LATE = re.compile(r"(^|-)late$")


def body_key(arm):
    a = copy.deepcopy(arm)
    (a.get("config") or {}).pop("log", None)
    return json.dumps(a, sort_keys=True)


def lean_spec(spec, block=0):
    arms = spec.get("arms") or {}
    names = list(arms)
    base = next((n for n in names if n != "warmup"), None)
    drop = set()
    if "warmup" in arms:
        drop.add("warmup")
    if base:
        for n in names:
            if n != base and LATE.search(n) and body_key(arms[n]) == body_key(arms[base]):
                drop.add(n)
    out = copy.deepcopy(spec)
    out["arms"] = {n: a for n, a in arms.items() if n not in drop}
    out["drift_check"] = False
    for key in ("proof", "forbid"):
        if isinstance(out.get(key), dict):
            out[key] = {n: v for n, v in out[key].items() if n not in drop}
    if isinstance(out.get("compare"), list):
        cmp_ = []
        for c in out["compare"]:
            if c.get("arm") in drop:
                continue
            c = dict(c)
            if "ref" in c:
                c["ref"] = [r for r in c["ref"] if r not in drop] or ([base] if base and c.get("arm") != base else [])
            cmp_.append(c)
        out["compare"] = cmp_
    if isinstance(out.get("predict"), list):
        out["predict"] = [p for p in out["predict"] if p.get("arm") not in drop]
    if block:
        out["reps"] = block
    out["lean"] = {"dropped_arms": sorted(drop), "mode": "block" if block else "screen1", "block": block,
                   "judge": "pf_verdict.py with results/noise-floor.json: PROMOTE needs gain > max(0.2%, 2 x floor)"}
    return out, sorted(drop)


def noise_spec(spec, block=6):
    out = copy.deepcopy(spec)
    arms = out.get("arms") or {}
    base = next((n for n in arms if n != "warmup"), None)
    out["arms"] = {"base": arms[base]} if base else {}
    out["drift_check"] = False
    for key in ("proof", "forbid"):
        if isinstance(out.get(key), dict):
            out[key] = {"base": out[key][base]} if base in out[key] else {}
    out["compare"], out["predict"] = [], []
    out["reps"] = block
    out["lean"] = {"mode": "noise", "block": block, "note": "one arm, two starts of the SAME binary/env (confirm tier runs max(2, ceil(reps/block)) starts): base-vs-base = the noise floor"}
    return out


def args_tail(pmin, block, retries):
    common = "--no-early-stop --regime-all --regime-prefill-min %d --regime-retries 2 --regime-pause 10" % pmin
    if block:
        return "--tier confirm --block %d --reps %d --outlier robust %s" % (block, block, common)
    return "--tier screen --reps 1 --retries %d %s" % (retries, common)


def pack_paths(spec):
    seen, out = [], []
    data = os.environ.get("STRATA_DATA", "/home/dan/clone-of-d/Strata-data")
    for a in (spec.get("arms") or {}).values():
        args = a.get("args") or {}
        if isinstance(args, list):
            args = {args[i]: args[i + 1] for i in range(len(args) - 1) if str(args[i]).startswith("--")}
        for k in ("--pack", "--native", "--ple-gguf", "--native-dense-gguf"):
            v = args.get(k)
            if v:
                v = str(v).replace("<STRATA_DATA>", data)
                if v not in seen:
                    seen.append(v)
                    out.append(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["spec", "noisespec", "args", "packs", "cases"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--pmin", type=int, default=0)
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args(argv)
    if a.block and not 4 <= a.block <= 6:
        print("pf_lean: --block must be 4..6 (owner order: 4-6 reps per start)", file=sys.stderr)
        return 2
    if a.cmd == "args":
        print(args_tail(a.pmin, a.block, a.retries))
        return 0
    if not a.files:
        ap.print_help()
        return 2
    spec = json.load(open(a.files[0], encoding="utf-8"))
    if a.cmd == "packs":
        print("\n".join(pack_paths(spec)))
        return 0
    if a.cmd == "cases":
        print(" ".join(spec.get("cases") or []))
        return 0
    if len(a.files) < 2:
        ap.print_help()
        return 2
    if a.cmd == "spec":
        out, drop = lean_spec(spec, a.block)
        print("pf_lean: arms %s -> %s (dropped %s), mode %s" % (list(spec["arms"]), list(out["arms"]), drop or "none", out["lean"]["mode"]))
    else:
        out = noise_spec(spec, a.block or 6)
        print("pf_lean: noise spec: arm %s, block %d" % (list(out["arms"]), out["reps"]))
    with open(a.files[1], "w", newline="\n", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
