#!/usr/bin/env python3
"""s1_queue.py - queue the STAGE-1 SCREEN stages at the END of stages.txt (after the last stage that is there now).  NOT RUN.  PC 2026-12-04; model: hl/tl_queue.py / hl/wbg_queue.py.

    python3 s1_queue.py --dry-run [options]     print the plan, the lines, the prerequisites and the disk ledger; change nothing
    python3 s1_queue.py --expect-last NAME ...  back up stages.txt (stages.txt.bak-s1), insert after the last stage, atomic replace
    python3 s1_queue.py --undo [--dry-run]      remove the s1 lines that have no state marker (backup stages.txt.bak-s1-undo first)
Options: --expect-last NAME   REQUIRED for a real run: refuse unless the last stage in stages.txt is NAME (on 2026-12-04 22:10 it was tlpark; the tailgate and cheapleads packages may append first: re-read
                              `tail -1` and pass the real name; this script appends AFTER whatever is last)
         --sets LIST          groups, default all, in this order: q36 (s1-q36fl, s1-q36res), hw (s1-mem, s1-pwr), mix (s1-r9, s1-r14, s1-recqsa, s1-record, s1-recscan, s1-reccopy, s1-swapclk, s1-combine, s1-ecapmr),
                              ink (s1-inkunpark, s1-ink, s1-inkpark)
         --no-pwr             leave s1-pwr out (no root grant installed)
Idempotent: every wanted name present = nothing to do; a partial set = refuse (use --undo first).  Env: LEADS_D overrides the leads-test directory (stub dry-run).
The ink group copies the REAL lines of inkklunpark / inkklpark (renamed s1-inkunpark / s1-inkpark: state markers are per name) and refuses when they are missing.  Stage lines carry none of the waiter's gate words."""
import os, shutil, sys

D = os.environ.get("LEADS_D", "/home/dan/clone-of-d/pancake-box/leads-test")
P = D + "/stages.txt"
FORBIDDEN = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate", "pkill"]
GROUPS = ["q36", "hw", "mix", "ink"]
NAMES = {"q36": ["s1-q36fl", "s1-q36res"], "hw": ["s1-mem", "s1-pwr"],
         "mix": ["s1-r9", "s1-r14", "s1-recqsa", "s1-record", "s1-recscan", "s1-reccopy", "s1-swapclk", "s1-combine", "s1-ecapmr"],
         "ink": ["s1-inkunpark", "s1-ink", "s1-inkpark"]}
ALL = [n for g in GROUPS for n in NAMES[g]]
SCRIPTS = ["s1_common.sh", "s1_run.sh", "s1_spec.py", "s1_sum.py", "s1_mem.sh", "s1_membw.py", "s1_pwr.sh", "s1_pwr_root.sh", "s1_grant.sh", "s1_pwrsum.py", "s1_r14.sh", "s1_r14sum.py", "s1_ink.sh", "s1_inksum.py"]
LABEL = {"s1-q36fl": "s1q36fl", "s1-q36res": "s1q36res", "s1-r9": "s1r9", "s1-recqsa": "s1recqsa", "s1-record": "s1record", "s1-recscan": "s1recscan", "s1-reccopy": "s1reccopy",
         "s1-swapclk": "s1swapclk", "s1-combine": "s1combine", "s1-ecapmr": "s1ecapmr"}
QUIET = {"s1-q36fl": 5, "s1-q36res": 5, "s1-mem": 10, "s1-pwr": 10, "s1-ink": 5}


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
    return l.split("|")[0] if "|" in l and not l.startswith("#") else None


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
        shutil.copy(P, P + ".bak-s1-undo")
        write_atomic(keep)
        print("ok (backup stages.txt.bak-s1-undo)")
        return 0
    sets = [s for s in (arg("--sets", ",".join(GROUPS)) or "").split(",") if s]
    bad = [s for s in sets if s not in GROUPS]
    if bad:
        print("REFUSED: unknown group(s)", bad); return 2
    sets = [g for g in GROUPS if g in sets]
    want = [n for g in sets for n in NAMES[g]]
    if "--no-pwr" in sys.argv:
        want = [n for n in want if n != "s1-pwr"]
    L = read_lines()
    names = [stage_name(l) for l in L]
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
    if not exp and not dry:
        print("REFUSED: --expect-last NAME is required for a real run (the last stage now is %r)" % anchor); return 2
    src = {stage_name(l): l for l in L if stage_name(l)}
    new = []
    for n in want:
        if n in LABEL:
            new.append("%s|%d|sh %s/s1/s1_run.sh %s" % (n, 1 if n not in QUIET else QUIET[n], D, LABEL[n]))
        elif n == "s1-mem":
            new.append("s1-mem|10|sh %s/s1/s1_mem.sh" % D)
        elif n == "s1-pwr":
            new.append("s1-pwr|10|sh %s/s1/s1_pwr.sh" % D)
        elif n == "s1-r14":
            new.append("s1-r14|1|sh %s/s1/s1_r14.sh" % D)
        elif n == "s1-ink":
            new.append("s1-ink|5|sh %s/s1/s1_ink.sh" % D)
        elif n in ("s1-inkunpark", "s1-inkpark"):
            s0 = src.get("inkklunpark" if n == "s1-inkunpark" else "inkklpark")
            if not s0:
                print("REFUSED: no inkklunpark / inkklpark line to copy for %s" % n); return 2
            new.append("%s|%s" % (n, s0.split("|", 1)[1]))
    for l in new:
        badw = [w for w in FORBIDDEN if w in l]
        if badw:
            print("REFUSED: gate word(s) %s in line: %s" % (badw, l)); return 2
        if l.count("|") < 2:
            print("REFUSED: malformed line: %s" % l); return 2
    missing = [f for f in SCRIPTS if not os.path.isfile("%s/s1/%s" % (D, f))]
    if missing and not dry:
        print("REFUSED: not installed under %s/s1: %s" % (D, missing)); return 2
    print("anchor (last existing stage):", anchor, "; the new stages go after it, in this order:")
    for l in new:
        print("  " + l)
    if missing:
        print("NOTE (dry-run): not installed yet:", missing)
    # ---- prerequisites seen now (read-only) and the disk ledger
    def sym(p):
        return "missing" if not os.path.lexists(p) else "SYMLINK (HDD)" if os.path.islink(p) else "real file"
    print("prerequisites seen now:")
    print("  Q2_0 shard    : " + sym("/home/dan/clone-of-d/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf") + "  (Inkling unpark refuses while it is a real file: a queued tlret .. tlpark window must be over before s1-inkunpark)")
    print("  Inkling pack  : " + sym("/home/dan/clone-of-d/Strata-data/inkling2-mini/Inkling-2-Mini-SQ-10.strata") + "  (unparked by s1-inkunpark, parked again by s1-inkpark)")
    print("  IQ2_XS shard  : " + sym("/home/dan/clone-of-d/Strata-data/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf") + "  (must be a real file for every mix stage)")
    print("  Qwen3.6 GGUF  : " + sym("/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf") + "  (22.85 GB, nvme)")
    print("  root grant    : " + ("installed" if os.path.exists("/usr/local/sbin/s1-pwr-root") else "NOT installed: s1-pwr will refuse rc 6 and s1-mem prints NEEDS_SUDO (README: s1_grant.sh); --no-pwr leaves s1-pwr out"))
    print("disk ledger (nvme 67 GB free at 2026-12-04 22:10, floor 25; labelled ESTIMATES except where a figure is from a script header):")
    print("  q36 / mix / hw stages : no copy; results < 0.3 GiB, spill <= 2 GiB per engine           -> ~65 free")
    print("  s1-inkunpark          : +10.9 GiB (ink_cmb_unpark.sh header: 'the 10.9 GiB')            -> ~54 free (>= 25: the script checks its own ledger)")
    print("  s1-ink                : no copy; logs < 0.05 GiB                                          -> ~54 free")
    print("  s1-inkpark            : -10.9 GiB (dm_ikpark.sh: files back to the HDD, hash-verified)   -> ~65 free")
    if missing or dry:
        print("dry run: nothing written" if dry else ""); return 0 if dry else 2
    shutil.copy(P, P + ".bak-s1")
    write_atomic(L[:last + 1] + new + L[last + 1:])
    print("ok: %d lines inserted after %s (backup stages.txt.bak-s1)" % (len(new), anchor))
    return 0


if __name__ == "__main__":
    sys.exit(main())
