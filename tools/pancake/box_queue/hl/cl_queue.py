#!/usr/bin/env python3
"""cl_queue.py - queue the CHEAP-LEADS stages (AF4 ADAPT_MID, AF9 HSA env, AF1 pass-size KL probe, AF11 per-start health) in two GROUPS.  NOT RUN.  PC 2026-12-04; model: hl/tl_queue.py.

    python3 cl_queue.py --screens  [options]     the 4 SCREEN stages (short, <= 45 min each): cl-adapt-scr, cl-hsa-scr, cl-health-scr, cl-pass-scr
    python3 cl_queue.py --confirms [options]     the 4 CONFIRM / GATE stages (longer): cl-adapt-cnf, cl-hsa-cnf, cl-health-cnf, cl-pass-cnf
    python3 cl_queue.py --all [options]          screens, then confirms, at ONE position
    python3 cl_queue.py --undo (--screens|--confirms|--all) [--dry-run]    remove the cl lines of that group that have no state marker (backup stages.txt.bak-cl-undo)
Position (default = append after the last stage; --expect-last NAME refuses unless the last stage is NAME: on 2026-12-04 21:50 it was tlpark):
    --before NAME      insert in front of stage NAME (must exist; refused if NAME has a .done/.failed marker or is the stage running now): e.g. all screens ahead of tl-iq3-qg
    --after NAME       insert behind stage NAME (same refusals)
Other: --only a,b   only these stages of the group (names as above)      --dry-run   print the plan, the lines and the disk ledger; change nothing
       --set STAGE:KEY=VAL   (repeatable) a CL_* override for ONE stage line, e.g. --set cl-health-scr:CL_REPS=12   --set cl-pass-scr:CL_BUDGET=12000
                             (without STAGE: it goes on every line of the group)
Backup stages.txt.bak-cl, atomic replace.  Idempotent per group: all wanted names present = nothing to do; a partial set = refuse.  Env LEADS_D overrides the leads-test dir (stub dry run).
Stage lines carry none of the waiter's gate words (checked here).  Install order of the files: see README.md (scp, sh -n ON THE BOX, then this script with --dry-run)."""
import os, re, shutil, sys

D = os.environ.get("LEADS_D", "/home/dan/clone-of-d/pancake-box/leads-test")
P = D + "/stages.txt"
FORBIDDEN = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate", "pkill"]
SCREENS = [("cl-adapt-scr", "adapt-scr"), ("cl-hsa-scr", "hsa-scr"), ("cl-health-scr", "health-scr"), ("cl-pass-scr", "pass-scr")]
CONFIRMS = [("cl-adapt-cnf", "adapt-cnf"), ("cl-hsa-cnf", "hsa-cnf"), ("cl-health-cnf", "health-cnf"), ("cl-pass-cnf", "pass-cnf")]
ALLN = [n for n, _ in SCREENS + CONFIRMS]
EST = {"cl-adapt-scr": "13-20 min", "cl-hsa-scr": "11-17", "cl-health-scr": "13-22", "cl-pass-scr": "22-40",
       "cl-adapt-cnf": "28-40", "cl-hsa-cnf": "28-40", "cl-health-cnf": "27-40", "cl-pass-cnf": "30-55"}


def arg(flag, default=None):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        return sys.argv[i + 1] if i + 1 < len(sys.argv) else default
    return default


def read_lines():
    return open(P).read().split("\n")


def write_atomic(lines):
    open(P + ".tmp", "w", newline="\n").write("\n".join(lines))
    os.replace(P + ".tmp", P)


def stage_name(l):
    return l.split("|")[0] if "|" in l else None


def marked(n):
    return any(os.path.exists("%s/state/%s.%s" % (D, n, m)) for m in ("done", "failed"))


def running_now():
    """the stage the waiter started last and has not ended (run.log: 'START name' without a later 'END name' / 'FAIL name'); None if unknown"""
    try:
        t = open(D + "/run.log", errors="replace").read().split("\n")[-400:]
    except OSError:
        return None
    cur = None
    for l in t:
        m = re.search(r" START (\S+)", l)
        if m:
            cur = m.group(1)
        m = re.search(r" (?:END|FAIL) (\S+)", l)
        if m and m.group(1) == cur:
            cur = None
    return cur


def main():
    dry = "--dry-run" in sys.argv
    groups = []
    if "--screens" in sys.argv or "--all" in sys.argv:
        groups += SCREENS
    if "--confirms" in sys.argv or "--all" in sys.argv:
        groups += CONFIRMS
    if not groups:
        print(__doc__); return 2
    only = arg("--only")
    if only:
        want_names = only.split(",")
        bad = [n for n in want_names if n not in [g[0] for g in groups]]
        if bad:
            print("REFUSED: --only names not in the chosen group:", bad); return 2
        groups = [g for g in groups if g[0] in want_names]
    sets = []
    for i, a in enumerate(sys.argv):
        if a == "--set" and i + 1 < len(sys.argv):
            sets.append(sys.argv[i + 1])
    sets_for = {}
    for s in sets:
        m = re.match(r"^(?:(cl-[a-z]+-(?:scr|cnf)):)?(CL_[A-Z]+=[A-Za-z0-9_,.-]+)$", s)
        if not m or (m.group(1) and m.group(1) not in ALLN):
            print("REFUSED: --set %r must look like [STAGE:]CL_KEY=value (value of letters, digits, _ , . -)" % s); return 2
        sets_for.setdefault(m.group(1), []).append(m.group(2))
    pre_of = lambda n: "".join(x + " " for x in sets_for.get(None, []) + sets_for.get(n, []))
    L = read_lines()
    names = [stage_name(l) for l in L]
    wanted = [g[0] for g in groups]
    if "--undo" in sys.argv:
        keep, gone, held = [], [], []
        for l in L:
            n = stage_name(l)
            if n in wanted:
                if marked(n):
                    held.append(n); keep.append(l)
                else:
                    gone.append(n)
            else:
                keep.append(l)
        print("undo: remove", gone, "; kept (state marker exists):", held)
        if dry or not gone:
            return 0
        shutil.copy(P, P + ".bak-cl-undo")
        write_atomic(keep)
        print("ok (backup stages.txt.bak-cl-undo)")
        return 0
    present = [n for n in wanted if n in names]
    if present and len(present) == len(wanted):
        print("already queued:", present); return 0
    if present:
        print("REFUSED: partial set already in stages.txt:", present, "(use --undo first)"); return 2
    nonempty = [i for i, l in enumerate(L) if l.strip()]
    last = nonempty[-1]
    exp = arg("--expect-last")
    before, after = arg("--before"), arg("--after")
    if before and after:
        print("REFUSED: --before and --after together"); return 2
    if before or after:
        anchor = before or after
        if anchor not in names:
            print("REFUSED: anchor stage %r is not in stages.txt" % anchor); return 2
        if marked(anchor):
            print("REFUSED: anchor %r already has a .done/.failed marker (the waiter is past it)" % anchor); return 2
        if running_now() == anchor:
            print("REFUSED: anchor %r is the stage running now" % anchor); return 2
        pos = names.index(anchor) + (0 if before else 1)
        where = "%s %s" % ("before" if before else "after", anchor)
    else:
        anchor = stage_name(L[last])
        if exp and anchor != exp:
            print("REFUSED: the last stage is %r, expected %r (the queue moved: re-read it)" % (anchor, exp)); return 2
        pos = last + 1
        where = "after the last stage %s" % anchor
    new = ["%s|1|%ssh %s/cheapleads/cl_run.sh %s" % (n, pre_of(n), D, m) for n, m in groups]
    for l in new:
        bad = [w for w in FORBIDDEN if w in l]
        if bad:
            print("REFUSED: gate word(s) %s in line: %s" % (bad, l)); return 2
    need = ["cl_run.sh", "cl_sum.py", "cl_cut.py", "cl_pass.py", "cl_mkset.py", "1510-cl-adapt-mid.json", "1511-cl-hsa-env.json", "1512-cl-health.json", "cl-pass-spec.json"]
    missing = [f for f in need if not os.path.isfile("%s/cheapleads/%s" % (D, f))]
    if missing and not dry:
        print("REFUSED: not installed under %s/cheapleads: %s" % (D, missing)); return 2
    print("position: %s; the new stages go there in this order:" % where)
    for l in new:
        print("  " + l + "   [est %s min, LABELLED ESTIMATE]" % EST[l.split("|")[0]].replace(" min", ""))
    if missing:
        print("NOTE (dry-run): not installed yet:", missing)
    print("disk ledger (nvme 65 GiB free at 2026-12-04 21:50, floor 25): every cl stage = no copy, engine spill <= 2 GiB, results < 0.2 GiB; free space stays ~65 GiB (after tlret ~32: >= 25 floor; each stage checks CL_FLOOR_GIB itself, rc 3).")
    print("note: cl-* stages need NO Q2_0 shard (IQ2_XS pack is real on the nvme); they run on build-dm (results/dmmake.rc 0).")
    if dry or missing:
        print("dry run: nothing written" if dry else ""); return 0 if dry else 2
    shutil.copy(P, P + ".bak-cl")
    write_atomic(L[:pos] + new + L[pos:])
    print("ok: %d lines inserted %s (backup stages.txt.bak-cl)" % (len(new), where))
    return 0


if __name__ == "__main__":
    sys.exit(main())
