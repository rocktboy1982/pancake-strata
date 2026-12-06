#!/usr/bin/env python3
"""trn_queue.py - queue the TAIL-RENORM stages at the END of stages.txt (after the real last stage).  Runs ON THE BOX (python3).  NOT RUN.  PC 2026-12-04; model: tailgate/tl_queue.py, dm/queue_dm.py.

Two groups with separate modes (owner rule 2026-12-04: screens of new features first, confirm / gate tests in a second stage):
    --screen   trnmake (build of branch tx-tailrenorm into build-trn) + trnscreen (speed screen, spec 1600: ref, tail7, tail7r, tail4, tail4r, ref-late; ESTIMATE <= 45 min)
    --gate     trnqg (token forcing) + trntg (task gate, default set) + trntgh (history set)         needs a binary: refused unless trnmake is in stages.txt or results/trnmake.rc is 0
    (one of the two is required; both together = screen first, then gate)

    python3 trn_queue.py --dry-run --screen|--gate [--expect-last NAME]    print anchor (last stage), the lines, the disk ledger; write nothing
    python3 trn_queue.py --screen|--gate --expect-last NAME                 backup stages.txt (stages.txt.bak-trn), insert after the last stage, atomic replace
    python3 trn_queue.py --undo [--screen|--gate] [--dry-run]              remove the trn lines that have no state marker (backup stages.txt.bak-trn-undo)
--expect-last NAME is REQUIRED for a real install: the queue moves (on 2026-12-04 21:25 the last stage was tlpark; re-read `tail -1 stages.txt` first).
Idempotent: a wanted stage already present is skipped; all present = 'already'.  Env: LEADS_D overrides the leads-test directory (stub dry run).  Stage lines carry none of the waiter's gate words (checked here)."""
import glob, os, shutil, sys, time

D = os.environ.get("LEADS_D", "/home/dan/clone-of-d/pancake-box/leads-test")
P = D + "/stages.txt"
FORBIDDEN = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate", "pkill"]
SCREEN = [("trnmake", 30, "sh %s/trn/trn_make.sh" % D), ("trnscreen", 5, "sh %s/trn/trn_run.sh screen" % D)]
GATE = [("trnqg", 5, "sh %s/trn/trn_run.sh qg" % D), ("trntg", 5, "sh %s/trn/trn_run.sh tg" % D), ("trntgh", 5, "sh %s/trn/trn_run.sh tgh" % D)]
ALL = [n for n, _, _ in SCREEN + GATE]
NEED = ["trn_make.sh", "trn_run.sh", "trn_spec.py", "trn_summary.py", "trn-gate-spec.json", "1600-trn-screen.json", "trn-thin.bundle"]


def arg(flag):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        return sys.argv[i + 1] if i + 1 < len(sys.argv) else None
    return None


def stage_name(l):
    return l.split("|")[0] if "|" in l else None


def write_atomic(lines):
    open(P + ".tmp", "w").write("\n".join(lines))
    os.replace(P + ".tmp", P)


def backup(tag):
    bak = P + ".bak-trn" + tag
    if os.path.exists(bak):
        bak += "." + time.strftime("%H%M%S")
    shutil.copy(P, bak)
    return bak


def main():
    dry = "--dry-run" in sys.argv
    want_s, want_g = "--screen" in sys.argv, "--gate" in sys.argv
    L = open(P).read().split("\n")
    names = [stage_name(l) for l in L]
    if "--undo" in sys.argv:
        pick = (["trnmake", "trnscreen"] if want_s else []) + (["trnqg", "trntg", "trntgh"] if want_g else []) or ALL
        keep, gone, held = [], [], []
        for l in L:
            n = stage_name(l)
            if n in pick:
                if glob.glob("%s/state/%s.*" % (D, n)):
                    held.append(n); keep.append(l)
                else:
                    gone.append(n)
            else:
                keep.append(l)
        print("undo: remove", gone, "; kept (state marker exists):", held)
        if dry or not gone:
            return 0
        print("backup", backup("-undo")); write_atomic(keep); print("ok")
        return 0
    if not (want_s or want_g):
        print("REFUSED: name a group: --screen and / or --gate"); return 2
    new = []
    if want_s:
        new += SCREEN
    if want_g:
        if not want_s and "trnmake" not in names and not (os.path.isfile(D + "/results/trnmake.rc") and open(D + "/results/trnmake.rc").read().strip() == "0"):
            print("REFUSED: --gate needs a binary: trnmake is not in stages.txt and results/trnmake.rc is not 0 (queue --screen first)"); return 2
        new += GATE
    todo = [(n, q, c) for n, q, c in new if n not in names]
    if not todo:
        print("already queued:", [n for n, _, _ in new]); return 0
    lines = ["%s|%d|%s" % t for t in todo]
    for l in lines:
        bad = [w for w in FORBIDDEN if w in l]
        if bad:
            print("REFUSED: gate word(s) %s in line: %s" % (bad, l)); return 2
    nonempty = [i for i, l in enumerate(L) if l.strip()]
    last = nonempty[-1]
    anchor = stage_name(L[last])
    exp = arg("--expect-last")
    if exp is None and not dry:
        print("REFUSED: --expect-last NAME is required (last stage now: %r)" % anchor); return 2
    if exp is not None and anchor != exp:
        print("REFUSED: the last stage is %r, expected %r (the queue moved: re-read it)" % (anchor, exp)); return 2
    missing = [f for f in NEED if not os.path.isfile("%s/trn/%s" % (D, f))]
    if missing and not dry:
        print("REFUSED: not installed under %s/trn: %s" % (D, missing)); return 2
    print("anchor (last existing stage):", anchor, "; the new stages go after it, in this order:")
    for l in lines:
        print("  " + l)
    if missing:
        print("NOTE (dry-run): not installed yet:", missing)
    print("disk ledger (nvme 67 GiB free 2026-12-04 21:25, floor 25; ESTIMATE):")
    if any(n == "trnmake" for n, _, _ in todo):
        print("  trnmake   : +~1.7 GB build dir +~0.4 GB worktree (the dm build was of this size); trnmake refuses below 30 GiB itself  -> ~65 free")
    print("  trnscreen / trnqg / trntg / trntgh : no copy; engine spill <= 2 GiB, results < 0.3 GiB each")
    if dry:
        print("dry run: nothing written"); return 0
    print("backup", backup(""))
    write_atomic(L[:last + 1] + lines + L[last + 1:])
    print("ok: %d lines inserted after %s" % (len(lines), anchor))
    return 0


if __name__ == "__main__":
    sys.exit(main())
