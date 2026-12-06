#!/usr/bin/env python3
"""tl_queue.py - queue the TAILGATE stages (tail-skip quality gates on IQ2_XS + IQ3_S, clean Q2_0 speed confirm) at the END of stages.txt (after the last stage that is there now).  NOT RUN.  PC 2026-12-04; model: hl/wbg_queue.py.

    python3 tl_queue.py --dry-run [options]      print the plan, the lines, the disk ledger; change nothing
    python3 tl_queue.py [options]                back up stages.txt (stages.txt.bak-tl), insert after the last stage, atomic replace
    python3 tl_queue.py --undo [--dry-run]       remove the tl lines that have no state marker (backup stages.txt.bak-tl-undo first)
Options: --arms LIST        gate arms (default ref,ecap,tail7,tail4; add tail6,tail5 for the full rank sweep: ref,ecap,tail7,tail6,tail5,tail4)
         --with-iq2-qg      also queue tl-iq2-qg (IQ2_XS token forcing WITH proof; dmqg already runs the same arms without a proof check)
         --with-iq2-tg      also queue tl-iq2-tg (IQ2_XS default task set WITH proof; dmtg already ran it: ceiling 100%, no proof)
         --no-speed         no Q2_0 window (tlret / tl-q20-speed / tlpark)
         --speed-first      the Q2_0 window before the IQ3_S / IQ2_XS gates (default: gates first, window last)
         --expect-last NAME refuse unless the last stage in stages.txt is NAME (on 2026-12-04 21:03 it was tpscreen: re-read the file first)
Order (default): tl-iq3-qg, tl-iq3-tg, tl-iq3-tgh, tl-iq2-tgh, [tl-iq2-qg], [tl-iq2-tg], tlret, tl-q20-speed, tlpark.   (tlret / tlpark = copies of the existing wbgret / wbgpark lines)
Idempotent: all wanted names present = nothing to do; a partial set = refuse.  Env: LEADS_D overrides the leads-test directory (stub dry-run).  Stage lines carry none of the waiter's gate words (checked here).
"""
import os, shutil, sys

D = os.environ.get("LEADS_D", "/home/dan/clone-of-d/pancake-box/leads-test")
P = D + "/stages.txt"
FORBIDDEN = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate", "pkill"]
ALL = ["tl-iq3-qg", "tl-iq3-tg", "tl-iq3-tgh", "tl-iq2-tgh", "tl-iq2-qg", "tl-iq2-tg", "tlret", "tl-q20-speed", "tlpark"]
DEFAULT_ARMS = "ref,ecap,tail7,tail4"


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
        shutil.copy(P, P + ".bak-tl-undo")
        write_atomic(keep)
        print("ok (backup stages.txt.bak-tl-undo)")
        return 0
    arms = arg("--arms", DEFAULT_ARMS)
    if not arms.startswith("ref"):
        print("REFUSED: --arms must start with ref"); return 2
    pre = ("TL_ARMS=%s " % arms) if arms != DEFAULT_ARMS else ""
    L = read_lines()
    names = [stage_name(l) for l in L]
    sc = lambda f, a: "%ssh %s/tailgate/%s %s" % (pre, D, f, a)
    gates = [("tl-iq3-qg", sc("tl_qg.sh", "iq3s")), ("tl-iq3-tg", sc("tl_tg.sh", "iq3s")), ("tl-iq3-tgh", sc("tl_tg.sh", "iq3s history")), ("tl-iq2-tgh", sc("tl_tg.sh", "iq2xs history"))]
    if "--with-iq2-qg" in sys.argv:
        gates.append(("tl-iq2-qg", sc("tl_qg.sh", "iq2xs")))
    if "--with-iq2-tg" in sys.argv:
        gates.append(("tl-iq2-tg", sc("tl_tg.sh", "iq2xs")))
    want = [n for n, _ in gates]
    speed = "--no-speed" not in sys.argv
    if speed:
        want += ["tlret", "tl-q20-speed", "tlpark"]
    present = [n for n in ALL if n in names]
    if present and set(present) >= set(want):
        print("already queued:", present); return 0
    if present:
        print("REFUSED: partial set already in stages.txt:", present, "(use --undo first)"); return 2
    nonempty = [i for i, l in enumerate(L) if l.strip()]
    last = nonempty[-1]
    anchor = stage_name(L[last])
    exp = arg("--expect-last")
    if exp and anchor != exp:
        print("REFUSED: the last stage is %r, expected %r (the queue moved: re-read it)" % (anchor, exp)); return 2
    new_speed = []
    if speed:
        src = {stage_name(l): l for l in L if stage_name(l)}
        ret = src.get("wbgret") or src.get("q20gret") or src.get("q20ret")
        park = src.get("wbgpark") or src.get("q20gpark") or src.get("q3kpark2")
        if not ret or not park:
            print("REFUSED: no wbgret/q20gret line or wbgpark/q20gpark line to copy"); return 2
        new_speed = ["tlret|" + ret.split("|", 1)[1], "tl-q20-speed|1|sh %s/tailgate/tl_speed.sh" % D, "tlpark|" + park.split("|", 1)[1]]
    new = ["%s|1|%s" % (n, c) for n, c in gates]
    new = new_speed + new if "--speed-first" in sys.argv else new + new_speed
    for l in new:
        bad = [w for w in FORBIDDEN if w in l]
        if bad:
            print("REFUSED: gate word(s) %s in line: %s" % (bad, l)); return 2
    need = ["tl_qg.sh", "tl_tg.sh", "tl_common.sh", "tl_spec.py", "tl_summary.py", "tl-iq2xs-spec.json", "tl-iq3s-spec.json"]
    if speed:
        need += ["tl_speed.sh", "tl_speedsum.py", "1500-tl-q20-clean-speed.json"]
    missing = [f for f in need if not os.path.isfile("%s/tailgate/%s" % (D, f))]
    if missing and not dry:
        print("REFUSED: not installed under %s/tailgate: %s" % (D, missing)); return 2
    print("anchor (last existing stage):", anchor, "; the new stages go after it, in this order:")
    for l in new:
        print("  " + l)
    if missing:
        print("NOTE (dry-run): not installed yet:", missing)
    print("disk ledger (nvme 69 GiB free at 2026-12-04 21:00, floor 25):")
    print("  tl-iq3-*, tl-iq2-*  : no copy; spill <= 2 GiB per engine, results < 0.3 GiB   -> ~67 free")
    if speed:
        print("  tlret               : +35.04 GiB shard (+0.83 if mtp is a link)               -> ~32-34 free (>= 25; q20ret.sh refuses below the floor itself)")
        print("  tl-q20-speed        : spill <= 2 GiB, results < 0.1 GiB                       -> ~32 free")
        print("  tlpark              : -35.04 GiB (shard back to the HDD link)                 -> ~67-69 free")
    if missing or dry:
        print("dry run: nothing written" if dry else ""); return 0 if dry else 2
    shutil.copy(P, P + ".bak-tl")
    write_atomic(L[:last + 1] + new + L[last + 1:])
    print("ok: %d lines inserted after %s (backup stages.txt.bak-tl)" % (len(new), anchor))
    return 0


if __name__ == "__main__":
    sys.exit(main())
