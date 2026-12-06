#!/usr/bin/env python3
"""ft_stack.py - IQ3_S winner re-screen, combine ('stack') stage and profile writer of the flag-tuning program.  stdlib only, PC-written 2026-12-05, NOT RUN on the box.
  python3 ft_stack.py iq3gen  --sums DIR [--include-lossy] --exe EXE --out DIR      IQ2_XS PROMOTE arms (results/ft-iq2-*.sum.json) -> DIR/ft-iq3-w.json (+ ft-iq3-w.list); rc 3 = nothing to re-screen
  python3 ft_stack.py stackgen --stack iq2xs|iq3s|q36q4|q36orn --sums DIR [--include-lossy] --exe EXE --out DIR     -> DIR/ft-stack-<stack>.json : base, stack-all (every winner env merged), leave-one-out arms (interaction check), stack-late
  python3 ft_stack.py profile --stack S --sums DIR --out DIR [--stack-sum FILE]      -> DIR/ft-profile-S.env (export lines) + .json (env/args) + .md : the owner's box profile (winners that survived the stack stage)
Winner = verdict PROMOTE in a ft-<slice>.sum.json (>= +0.2% on a case, no case below -3%, proof clean, no order effect).  A winner that is HIGH (>= +2%) is marked.  Lossy winners are NEVER merged unless --include-lossy
(and the profile marks them LOSSY: a gate stage is still needed: owner rules 2026-11-21/12-01).  Merge rule: two arms that set the same variable to different values CONFLICT: the generator stops and names them (owner decides); control arms
(the ref of another arm) are never winners by themselves.  Nothing here edits a preset or a repo file: output files only."""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_plan as P

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["iq3gen", "stackgen", "profile"])
ap.add_argument("--sums"); ap.add_argument("--stack", default="iq2xs"); ap.add_argument("--exe"); ap.add_argument("--out", required=True)
ap.add_argument("--include-lossy", action="store_true"); ap.add_argument("--stack-sum"); ap.add_argument("--log-dir", default=P.D + "/results/ft-logs")
ap.add_argument("--max-arms", type=int, default=7)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

def arm_by_name(name):
    for sl in P.SLICES:
        for ar in sl["arms"]:
            if ar["name"] == name:
                return sl, ar
    raise KeyError(name)

def winners(prefixes):
    out = []
    for f in sorted(glob.glob(os.path.join(a.sums, "ft-*.sum.json"))):
        base = os.path.basename(f)[3:-9]
        if not any(base.startswith(p) for p in prefixes):
            continue
        d = json.load(open(f))
        for nm, v in d["arms"].items():
            if v.get("verdict") != "PROMOTE":
                continue
            try:
                sl, ar = arm_by_name(nm)
            except KeyError:
                continue
            if ar["lossy"] and not a.include_lossy:
                continue
            if ar.get("control"):
                continue                      # a pure control arm (ew-ref, pa-ref, ecap-ref, gqa-ref), not a switch
            out.append((nm, sl, ar, v))
    return out

def merged_env(ws):
    env, args, owner = {}, {}, {}
    for nm, sl, ar, v in ws:
        for k, val in ar["env"].items():
            if k in env and env[k] != val:
                sys.exit("CONFLICT: %s sets %s=%s but %s set %s=%s: the owner picks one (not merged)" % (nm, k, val, owner[k], k, env[k]))
            env[k], owner[k] = val, nm
        for k, val in ar["args"].items():
            if k in args and args[k] != val:
                sys.exit("CONFLICT (arg): %s sets %s=%s but %s set %s" % (nm, k, val, owner.get(k), args[k]))
            args[k], owner[k] = val, nm
    return env, args

if a.cmd == "iq3gen":
    ws = winners(["iq2-"])
    if not ws:
        print("ft_stack: no PROMOTE arm in the IQ2_XS summaries: nothing to re-screen on IQ3_S")
        sys.exit(3)
    ws = ws[: a.max_arms]
    arms, cases = [], ["short", "edit", "longdec32k"]
    prefill = any(sl["prefill"] for _, sl, _, _ in ws)
    if prefill:
        cases.append("long64k")
    names = {nm for nm, _, _, _ in ws}
    for nm, sl, ar, v in ws:
        for r in (ar.get("ref") or []):
            names.add(r)
    ctrl = [arm_by_name(r)[1:] for r in sorted(names - {nm for nm, _, _, _ in ws})]
    sel = [ar for _, _, ar, _ in ws] + [c[1] for c in ctrl]
    sl3 = P.S("iq3-w", "iq3s", "IQ3_S re-screen of the IQ2_XS winners (generated)", [dict(x) for x in sel], cases=cases, prefill=prefill, lossy=any(x["lossy"] for x in sel))
    spec = P.build_spec(sl3, a.exe or P.D + "/build-dev27-102/strata", a.log_dir)
    json.dump(spec, open(os.path.join(a.out, "ft-iq3-w.json"), "w"), indent=1)
    open(os.path.join(a.out, "ft-iq3-w.list"), "w").write("\n".join("%s from %s best %+.1f%% worst %+.1f%%" % (nm, sl["id"], v["best"], v["worst"]) for nm, sl, _, v in ws) + "\n")
    print("ft_stack iq3gen: %d winner arm(s) + %d control arm(s) -> %s/ft-iq3-w.json (est %.0f min)" % (len(ws), len(ctrl), a.out, P.slice_minutes(sl3)))
    sys.exit(0)

prefix = {"iq2xs": ["iq2-"], "iq3s": ["iq3-"], "q36q4": ["q36-"], "q36orn": ["q36-"]}[a.stack]
if a.cmd == "stackgen":
    ws = winners(prefix)
    if len(ws) < 2:
        print("ft_stack: fewer than 2 winners for %s: no stack stage needed (the single winner is its own follow-up)" % a.stack)
        sys.exit(3)
    env, args = merged_env(ws)
    sel = []
    sel.append(dict(P.base_arm("stack-all"), env=env, args=args, cls="E1", note="all winners merged"))
    for nm, sl, ar, v in ws:
        rest = [x for x in ws if x[0] != nm]
        e2, a2 = merged_env(rest)
        sel.append(dict(P.base_arm("minus-" + nm), env=e2, args=a2, cls="E1", note="stack without " + nm))
    sl3 = P.S("stack-" + a.stack, a.stack, "combined winners of %s (interaction check)" % a.stack, sel[: a.max_arms + 1], cases=(P.STACKS[a.stack]["cases"] + (["long64k"] if any(s_["prefill"] for _, s_, _, _ in ws) else [])), prefill=any(s_["prefill"] for _, s_, _, _ in ws), lossy=any(x[2]["lossy"] for x in ws))
    # leave-one-out arms keep the arm names minus-<winner>; compare every arm against base / base-late, stack-all vs base
    spec = P.build_spec(sl3, a.exe or P.D + "/build-dev27-102/strata", a.log_dir)
    spec["compare"] = [{"arm": "stack-all", "ref": ["base", "base-late"]}] + [{"arm": x["name"], "ref": ["stack-all"]} for x in sel[1:]] + [{"arm": "base-late", "ref": ["base"]}]
    spec["note"] += " INTERACTION RULE: stack-all must be >= the best single winner on every case (else the winners do not add: report the pair); minus-X vs stack-all shows what X adds inside the stack."
    json.dump(spec, open(os.path.join(a.out, "ft-stack-%s.json" % a.stack), "w"), indent=1)
    print("ft_stack stackgen %s: %d winners -> %s (arms %s)" % (a.stack, len(ws), os.path.join(a.out, "ft-stack-%s.json" % a.stack), ",".join(spec["arms"])))
    sys.exit(0)

# profile
ws = winners(prefix)
survive = ws
if a.stack_sum and os.path.exists(a.stack_sum):
    ss = json.load(open(a.stack_sum))
    sa = ss["arms"].get("stack-all", {})
    note = "stack stage verdict of stack-all: %s" % sa.get("detail", "not run")
    if sa.get("verdict") != "PROMOTE":
        survive = []
        note += " -> NO PROFILE ENTRIES (the stack did not survive its own screen)"
else:
    note = "no stack stage summary given: profile = the single-screen winners, NOT interaction-checked"
env, args = merged_env(survive) if survive else ({}, {})
lossy = [nm for nm, _, ar, _ in survive if ar["lossy"]]
with open(os.path.join(a.out, "ft-profile-%s.env" % a.stack), "w", newline="\n") as f:
    f.write("# ft-profile-%s.env  generated by ft_stack.py profile (flag-tuning program); %s\n# source it BEFORE starting the engine / pass the lines as env of the preset; args below are engine flags\n" % (a.stack, note))
    for k, v in sorted(env.items()):
        f.write("export %s='%s'\n" % (k, v))
    for k, v in sorted(args.items()):
        f.write("# arg: %s %s\n" % (k, v))
    if lossy:
        f.write("# LOSSY members present (%s): a quality gate (token forcing + task gate) is still required before this is a default\n" % ",".join(lossy))
json.dump({"stack": a.stack, "note": note, "env": env, "args": args, "winners": [nm for nm, _, _, _ in survive], "lossy": lossy}, open(os.path.join(a.out, "ft-profile-%s.json" % a.stack), "w"), indent=1)
with open(os.path.join(a.out, "ft-profile-%s.md" % a.stack), "w", newline="\n") as f:
    f.write("# profile %s\n\n%s\n\n| arm | slice | class | best case %% | worst case %% | source |\n|---|---|---|---|---|---|\n" % (a.stack, note))
    for nm, sl, ar, v in survive:
        f.write("| %s | %s | %s | %+.1f | %+.1f | %s |\n" % (nm, sl["id"], ar["cls"], v["best"], v["worst"], ar["src"]))
print("ft_stack profile %s: %d entries -> %s" % (a.stack, len(survive), a.out))
