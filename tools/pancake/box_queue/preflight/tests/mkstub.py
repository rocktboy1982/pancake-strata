#!/usr/bin/env python3
"""mkstub.py - builds a STUB copy of the box's leads-test dir from REAL files (copies kept in the scratchpad: scripts of the packages, the live stages.txt
read-only from the box on 2026-12-05, the listing of the worktree presets and of state/) so pf_stage can be tested on the PC.  Nothing here touches the box.
   build(dst, variant)  variant: 'bad' = the failing 12-05 situation (nb_trio.sh with --outlier robust, pos27wt without the q36 preset, results/nbtrio-iq2xs.jsonl present)
                        'fixed' = nb_trio.sh as patched in nb102, preset copied into pos27wt, no stale jsonl"""
import json, os, re, shutil, stat, sys
sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)
NEWDEV = os.path.abspath(os.path.join(PF, "..", ".."))
SCR = os.path.abspath(os.path.join(NEWDEV, ".."))
ABTEST = os.environ.get("PF_ABTEST_REF") or os.path.join(os.environ.get("TEMP", "/tmp"), "abtest_ref.py")   # git show origin/dev-v0227:tools/pancake/abtest.py
ABTEST_LOCAL = os.path.join(HERE, "abtest_ref.py")             # a copy kept next to the tests (the reference harness, read from origin/dev-v0227)


def cp(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)


def build(dst, variant="fixed"):
    D = dst
    os.makedirs(D, exist_ok=True)
    live = os.path.join(PF, "live")
    cp(os.path.join(live, "stages.live.txt"), os.path.join(D, "stages.txt"))
    # real package scripts
    for f in os.listdir(os.path.join(NEWDEV, "box102", "nb102")):
        p = os.path.join(NEWDEV, "box102", "nb102", f)
        if os.path.isfile(p):
            cp(p, os.path.join(D, "nb102", f))
    cp(os.path.join(NEWDEV, "box102", "live", "bx", "nb", "nb_common.sh"), os.path.join(D, "nb", "nb_common.sh"))
    if variant == "bad":
        cp(os.path.join(NEWDEV, "box102", "orig", "nb_trio.sh"), os.path.join(D, "nb102", "nb_trio.sh"))   # CMD with --outlier robust (the 12-05 03:45 failure)
    for f in os.listdir(os.path.join(SCR, "q36kv")):
        p = os.path.join(SCR, "q36kv", f)
        if os.path.isfile(p):
            cp(p, os.path.join(D, "q36kv", f))
    for f in os.listdir(os.path.join(SCR, "q36kv", "specs")):
        cp(os.path.join(SCR, "q36kv", "specs", f), os.path.join(D, "q36kv", "specs", f))
    cp(os.path.join(NEWDEV, "box102", "live", "bx", "pk", "tfa", "tfa_common.sh"), os.path.join(D, "tfa", "tfa_common.sh")) if os.path.exists(os.path.join(NEWDEV, "box102", "live", "bx", "pk", "tfa", "tfa_common.sh")) else None
    for f in os.listdir(os.path.join(NEWDEV, "flagtune")):
        p = os.path.join(NEWDEV, "flagtune", f)
        if os.path.isfile(p) and f.startswith("ft_") and f != "ft_run.sh":
            cp(p, os.path.join(D, "ft", f))
    cp(os.path.join(live, "ft_run.sh.box"), os.path.join(D, "ft", "ft_run.sh"))              # the ft_run.sh that is ON the box (scp 2026-12-05 10:02): --outlier robust with --tier screen
    for f in os.listdir(os.path.join(NEWDEV, "box102", "live", "bx", "q4")):
        if not os.path.isfile(os.path.join(NEWDEV, "box102", "live", "bx", "q4", f)):
            continue
        cp(os.path.join(NEWDEV, "box102", "live", "bx", "q4", f), os.path.join(D, "q4", f))
    # harness trees: abtest reference + the 10.2 patch marker, presets from the box listing of 12-05
    ab = ABTEST_LOCAL if os.path.exists(ABTEST_LOCAL) else ABTEST
    listing = open(os.path.join(live, "boxlist.txt")).read().split("\n")
    presets = {}
    cur = None
    for l in listing[listing.index("## wt presets") + 1:]:
        if l.startswith("-- "):
            cur = l[3:].strip()
            presets[cur] = []
        elif l.startswith("##"):
            break
        elif cur and l.endswith(".json"):
            presets[cur].append(l.strip())
    presets.setdefault("dev27wt", presets.get("pos27wt", []))
    for wt, files in presets.items():
        if wt == "up27wt":
            continue
        t = os.path.join(D, wt)
        text = open(ab, encoding="utf-8").read() + "\n\ndef neutralise_stale_table(*a):   # stub marker of harn102 P2 (the real tree has it)\n    pass\n"
        os.makedirs(os.path.join(t, "tools/pancake"), exist_ok=True)
        open(os.path.join(t, "tools/pancake/abtest.py"), "w", newline="\n").write(text)
        for f in files:
            if wt == "pos27wt" and variant == "bad" and "qwen36-ud-q4_k_xl-q36-box" in f:
                continue                      # 12-05 06:35: the preset existed only in p24wt
            p = os.path.join(t, "configs/pancake", f)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump({"exe": "x", "env": {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2"}, "args": []}, open(p, "w"))
    # builds + env files + rc + state markers
    for tag in ("pos27-102", "dev27-102", "up27-102"):
        e = os.path.join(D, "build-" + tag, "strata")
        os.makedirs(os.path.dirname(e), exist_ok=True)
        open(e, "w", newline="\n").write("#!/bin/sh\n")
        os.chmod(e, 0o755)
        open(os.path.join(D, "env-%s.sh" % tag), "w", newline="\n").write("export STRATA_ROCM_ROOT=/opt/rocm/core-10.2\ncd \"$D/%swt\"\n" % tag[:-4])
        os.makedirs(os.path.join(D, "results"), exist_ok=True)
        open(os.path.join(D, "results", "nbmake-%s.rc" % tag), "w", newline="\n").write("0\n")
    os.makedirs(os.path.join(D, "state"), exist_ok=True)
    for l in listing[listing.index("## state") + 1:listing.index("## wt presets")]:
        l = l.strip()
        if l.endswith((".done", ".failed")):
            open(os.path.join(D, "state", l), "w").close()
    shutil.copyfile(os.path.join(NEWDEV, "docs1205", "raw", "results", "nbtrio-iq3s.jsonl"), os.path.join(D, "results", "nbtrio-iq3s.jsonl"))
    if variant == "bad":
        open(os.path.join(D, "results", "nbtrio-iq2xs.jsonl"), "w").write('{"arm": "warmup", "t": "2026-12-05 09:14:00"}\n')   # 09:22:01 'ERROR ...jsonl exists (never overwritten)'
    return D


if __name__ == "__main__":
    import sys
    print(build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "fixed"))
