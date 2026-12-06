#!/usr/bin/env python3
"""wbg_queue.py - queue the WBUDGET gate stages at the END of stages.txt (after the last existing stage).  NOT RUN.  Prepared on the PC 2026-12-04; model: hl/q3k_requeue.py, hl/q20_gates_queue.py.

    python3 wbg_queue.py --dry-run [--arms ref,ecap,wb30] [--with-iq3-history] [--with-census] [--expect-last NAME]   print the plan, the lines and the disk ledger; change nothing
    python3 wbg_queue.py [same options]                                                              back up stages.txt (stages.txt.bak-wbg), insert, atomic replace
    python3 wbg_queue.py --undo                                                                      remove the wbg lines that have no state marker (backup stages.txt.bak-wbg-undo first)

Order (the IQ3_S gates need no shard, so they run first; the Q2_0 window is separate, with its own wbgret / wbgpark = copies of the q20gret / q20gpark lines):
  wbg-iq3-qg, wbg-iq3-tg, [wbg-iq3-tgh], wbgret, wbg-q20-qg, wbg-q20-tg, wbg-q20-tgh, [q3kcensus4], wbgpark
Idempotent: all names present = nothing to do; a partial set = refuse.  Env: LEADS_D overrides the leads-test directory (stub dry-run).  Stage lines carry none of the waiter's gate words (checked here).
"""
import os, shutil, sys

D = os.environ.get("LEADS_D", "/home/dan/clone-of-d/pancake-box/leads-test")
P = D + "/stages.txt"
FORBIDDEN = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate"]
NAMES_FIXED = ["wbg-iq3-qg", "wbg-iq3-tg", "wbgret", "wbg-q20-qg", "wbg-q20-tg", "wbg-q20-tgh", "wbgpark"]
OPT = "wbg-iq3-tgh"
CEN = "q3kcensus4"
ALL = NAMES_FIXED + [OPT, CEN]


def arg(flag, default=None):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        return sys.argv[i + 1] if i + 1 < len(sys.argv) else default
    return default


def read_lines():
    return open(P).read().split("\n")


def write_atomic(lines):
    open(P + ".tmp", "w").write("\n".join(lines))
    os.replace(P + ".tmp", P)


def stage_name(l):
    return l.split("|")[0] if "|" in l else None


def main():
    dry = "--dry-run" in sys.argv
    if "--undo" in sys.argv:
        L = read_lines()
        keep, gone, held = [], [], []
        for l in L:
            n = stage_name(l)
            if n in ALL:
                if any(os.path.exists("%s/state/%s.%s" % (D, n, m)) for m in ("done", "failed")):
                    held.append(n); keep.append(l)
                else:
                    gone.append(n)
            else:
                keep.append(l)
        print("undo: remove", gone, "; kept (state marker exists):", held)
        if dry or not gone:
            return 0
        shutil.copy(P, P + ".bak-wbg-undo")
        write_atomic(keep)
        print("ok (backup stages.txt.bak-wbg-undo)")
        return 0
    arms = arg("--arms")
    pre = ("WBG_ARMS=%s " % arms) if arms and arms != "ref,ecap,wb30" else ""
    L = read_lines()
    names = [stage_name(l) for l in L]
    present = [n for n in ALL if n in names]
    if present and set(present) >= set(NAMES_FIXED):
        print("already queued:", present); return 0
    if present:
        print("REFUSED: partial set already in stages.txt:", present, "(use --undo first)"); return 2
    nonempty = [i for i, l in enumerate(L) if l.strip()]
    last = nonempty[-1]
    anchor = stage_name(L[last])
    exp = arg("--expect-last")
    if exp and anchor != exp:
        print("REFUSED: the last stage is %r, expected %r (the queue moved: re-read it)" % (anchor, exp)); return 2
    src = {stage_name(l): l for l in L if stage_name(l)}
    ret = src.get("q20gret") or src.get("q20ret")
    park = src.get("q20gpark") or src.get("q3kpark2")
    if not ret or not park:
        print("REFUSED: no q20gret/q20ret or q20gpark/q3kpark2 line to copy"); return 2
    ret_new = "wbgret|" + ret.split("|", 1)[1]
    park_new = "wbgpark|" + park.split("|", 1)[1]
    sc = lambda f: "sh %s/wbg/%s" % (D, f)
    new = [
        "wbg-iq3-qg|1|%s%s iq3s" % (pre, sc("wbg_qg.sh")),
        "wbg-iq3-tg|1|%s%s iq3s" % (pre, sc("wbg_tg.sh")),
    ]
    if "--with-iq3-history" in sys.argv:
        new.append("wbg-iq3-tgh|1|%s%s iq3s history" % (pre, sc("wbg_tg.sh")))
    new += [
        ret_new,
        "wbg-q20-qg|1|%s%s q20" % (pre, sc("wbg_qg.sh")),
        "wbg-q20-tg|1|%s%s q20" % (pre, sc("wbg_tg.sh")),
        "wbg-q20-tgh|1|%s%s q20 history" % (pre, sc("wbg_tg.sh")),
    ]
    if "--with-census" in sys.argv:   # the rewritten Q3_K census runs INSIDE this Q2_0 window (one shard copy for both): after the gates, before the park
        new.append("q3kcensus4|5|Q3C_BUILD=q3k sh %s/q3kcensus/q3kcensus.sh" % D)
    new.append(park_new)
    for l in new:
        bad = [w for w in FORBIDDEN if w in l]
        if bad:
            print("REFUSED: gate word(s) %s in line: %s" % (bad, l)); return 2
    need_c = ["q3kcensus/q3kcensus.sh", "q3kcensus/q3k_profile_driver.py", "q3kcensus/q3k_phase_census.py"] if "--with-census" in sys.argv else []
    need = ["wbg_qg.sh", "wbg_tg.sh", "wbg_common.sh", "wbg_spec.py", "wbg_summary.py", "wbg-q20-spec.json", "wbg-iq3s-spec.json"]
    missing = [f for f in need if not os.path.isfile("%s/wbg/%s" % (D, f))] + [f for f in need_c if not os.path.isfile("%s/%s" % (D, f))]
    if missing and not dry:
        print("REFUSED: not installed under %s/wbg: %s" % (D, missing)); return 2
    print("anchor (last existing stage):", anchor, "; the new stages go after it, in this order:")
    for l in new:
        print("  " + l)
    if missing:
        print("NOTE (dry-run): not installed yet:", missing)
    print("disk ledger (nvme 70 GiB free at 2026-12-04 08:00, floor 25; the queued q20g* window nets 0 before this):")
    print("  wbg-iq3-qg/tg/tgh : no copy; spill <= 2 GiB per engine, results < 0.2 GiB    -> ~68 free")
    print("  wbgret            : +35.04 GiB shard (+0.83 mtp if still a link)             -> ~33-35 free (>= 25)")
    if "--with-census" in sys.argv:
        print("  q3kcensus4        : traces ~80 MB per arm x 5 (gpuprof2 measured 83 MB for 2 phases), spill <= 2 GiB  -> ~33 free")
    print("  wbg-q20-qg/tg/tgh : spill <= 2 GiB, results < 0.2 GiB                        -> ~33 free")
    print("  wbgpark           : -35.04 GiB (shard back to the HDD link)                  -> ~68-70 free")
    if missing or dry:
        print("dry run: nothing written" if dry else ""); return 0 if dry else 2
    shutil.copy(P, P + ".bak-wbg")
    write_atomic(L[:last + 1] + new + L[last + 1:])
    print("ok: %d lines inserted after %s (backup stages.txt.bak-wbg)" % (len(new), anchor))
    return 0


if __name__ == "__main__":
    sys.exit(main())
