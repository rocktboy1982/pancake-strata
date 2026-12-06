#!/usr/bin/env python3
"""ft_gen_specs.py - writes the abtest spec JSON of one flag-tuning screen slice (or every slice), or the arm table of an Inkling slice.  stdlib only, PC-written 2026-12-05, NOT RUN on the box.
    python3 ft_gen_specs.py --list
    python3 ft_gen_specs.py --slice iq2-d1 --exe /path/build-dev27-102/strata --out DIR [--log-dir DIR] [--arms a,b,c]
    python3 ft_gen_specs.py --all --exe EXE --out DIR            (every abtest slice; Qwen4 slices need --q4-preset)
    Qwen4: --q4-preset DIR/q4-preset-bf16.json --q4-profile STRP --q4-table TABLE  (outputs of the q4 package; the exe is the q4_lite build)
Inkling slices (kind ink) write DIR/<id>.armtab: one line per arm  name|ENV WORDS|proof strings separated by ;|class|ref   (read by ft_ink_run.sh).
Spec file names: ft-<slice>.json  (spec_lint clean is checked by ft_test.sh against a repo tree)."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_plan as P

ap = argparse.ArgumentParser()
ap.add_argument("--list", action="store_true"); ap.add_argument("--all", action="store_true"); ap.add_argument("--slice")
ap.add_argument("--exe"); ap.add_argument("--out"); ap.add_argument("--log-dir"); ap.add_argument("--arms")
ap.add_argument("--q36-expert-vram", help="GiB for the expvram+ arm = the base arm value + 0.5 (read from the base log); without it the arm is dropped")
ap.add_argument("--q4-preset"); ap.add_argument("--q4-profile"); ap.add_argument("--q4-table")
a = ap.parse_args()
if a.list:
    for s in P.SLICES:
        print("%-8s %-7s %-6s arms %2d est %5.1f min  %s" % (s["id"], s["stack"], s["kind"], len(s["arms"]), P.slice_minutes(s), s["title"]))
    sys.exit(0)
if not (a.slice or a.all) or not a.out:
    sys.exit(__doc__)
os.makedirs(a.out, exist_ok=True)
sel = P.SLICES if a.all else [P.SLICE_BY_ID[a.slice]]
n = 0
for sl in sel:
    if sl["kind"] == "ink":
        with open(os.path.join(a.out, sl["id"] + ".armtab"), "w", newline="\n") as f:
            for ar in sl["arms"]:
                f.write("%s|%s|%s|%s|%s\n" % (ar["name"], " ".join("%s=%s" % kv for kv in sorted(ar["env"].items())), ";".join(ar["proof"]), ar["cls"], ",".join(ar.get("ref") or [])))
        print("armtab", sl["id"], len(sl["arms"]), "arms")
        n += 1
        continue
    if sl["stack"] == "q4" and not a.q4_preset:
        if a.all:
            print("skip", sl["id"], "(needs --q4-preset)")
            continue
        sys.exit("slice %s needs --q4-preset (the preset written by the q4 package)" % sl["id"])
    exe = a.exe or (P.D + "/" + P.STACKS[sl["stack"]]["binary"] + "/strata")
    ld = a.log_dir or (P.D + "/results/ft-logs")
    af = set(a.arms.split(",")) if a.arms else None
    if sl["stack"].startswith("q36") and not a.q36_expert_vram:
        af = (af or {x["name"] for x in sl["arms"]}) - {"expvram+"}
    if af:
        for r in [x for x in sl["arms"] if x["name"] in af]:
            af |= set(r.get("ref") or [])
    spec = P.build_spec(sl, exe, ld, q4_preset=a.q4_preset, q4_profile=a.q4_profile, q4_table=a.q4_table, arms_filter=af)
    if a.q36_expert_vram:
        spec = json.loads(json.dumps(spec).replace("<EXPERT_VRAM_PLUS>", a.q36_expert_vram))
    path = os.path.join(a.out, "ft-%s.json" % sl["id"])
    with open(path, "w", newline="\n") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    print("spec", path, "arms", ",".join(spec["arms"]))
    n += 1
print("ft_gen_specs: %d written" % n)
