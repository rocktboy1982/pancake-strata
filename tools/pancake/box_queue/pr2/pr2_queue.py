#!/usr/bin/env python3
"""pr2_queue.py - append the five Inkling-verification stages of the FINAL positives line to stages.txt.  Runs ON THE BOX (python3).  PC-written 2026-12-05, NOT RUN, NOT installed, nothing queued.

    python3 pr2_queue.py --dry-run --expect-last NAME      print the lines, the checks and the diff; write nothing
    python3 pr2_queue.py --expect-last NAME                install: backup stages.txt.bak-pr2, atomic replace, verify, restore at once on any failure
    python3 pr2_queue.py --undo [--dry-run] [--force]      restore stages.txt byte-identical from the backup of the install

--expect-last NAME is REQUIRED (also for --dry-run): the last stage line of stages.txt right now (`tail -n 1 stages.txt`; the queue moves).  Only APPENDS after that line; no existing line is touched, moved or
deleted; the running stage is never involved.  Refuses (rc 2, nothing written): the anchor moved; a state file of an earlier install exists; a stage name that is already in stages.txt or has a marker
(.done / .failed) in state/; a missing file a stage needs; a GATE WORD in a stage line (lint, the same list as nbq.py + task_gate + pkill); the build stage nbmake-pos27 neither in stages.txt nor marked done
(--allow-no-build overrides: then the stages refuse themselves at run time through the nbmake-pos27.rc guard).  Env LEADS_D overrides the leads-test dir (stub tests).
ORDER (each line is  name|quiet_minutes|command ):
  nbposinkbin       copy ink-pos27.bin (+ ink-up27.bin when nbmake-up27 is rc 0) and prove the strings            ~1 min
  nbpos-ink-unpark  the existing unpark script (idempotent; refuses while the Q2_0 shard is a real file)         ~3 min E (package figure)
  nbposinksmoke     the PARITY SMOKE (parts T, F, H)                                                              70-100 min E (UNMEASURED)
  nbposinkscreen    ONE screen, plain decode 32K, hard budget 45 min                                              15-20 min E (UNMEASURED), cap 45
  nbpos-ink-park    the existing park script (HDDPARK_REUSE=1 ...)                                                ~3 min E (package figure)
Estimates are LABELLED E; nothing here was measured."""
import difflib, hashlib, json, os, shutil, sys, time

D = os.environ.get("LEADS_D", "/home/dan/clone-of-d/pancake-box/leads-test")
STG = D + "/stages.txt"; STATE_F = D + "/stages.pr2.state"; SDIR = D + "/state"
FORBIDDEN = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate", "pkill"]
NEW = [
    ("nbposinkbin", 2, "sh $D/pr2/pr2_inkbin.sh", (1, 2, "E: a copy + sha256"), ["pr2/pr2_inkbin.sh", "pr2/pr2_common.sh", "nb/nb_common.sh"]),
    ("nbpos-ink-unpark", 1, "sh $D/inkling/cmb/ink_cmb_unpark.sh", (3, 3, "E: package figure"), ["inkling/cmb/ink_cmb_unpark.sh"]),
    ("nbposinksmoke", 10, "sh $D/pr2/pr2_smoke.sh", (70, 100, "E: UNMEASURED; 17 arms x 2-3 min + 4 servers x 8-12 min"), ["pr2/pr2_smoke.sh", "pr2/pr2_common.sh", "inkling/cmb/ink_cmb_agree.py", "inkling/bench_ink.py"]),
    ("nbposinkscreen", 10, "sh $D/pr2/pr2_screen.sh", (15, 20, "E: UNMEASURED; hard budget 45"), ["pr2/pr2_screen.sh", "pr2/pr2_common.sh"]),
    ("nbpos-ink-park", 1, "HDDPARK_REUSE=1 sh $D/dualmode/dm_ikpark.sh", (3, 3, "E: package figure"), ["dualmode/dm_ikpark.sh"]),
]

def sha(b): return hashlib.sha256(b).hexdigest()
def name_of(l):
    l = l.strip()
    return None if (not l or l.startswith("#")) else l.split("|")[0]
def marker(n): return os.path.exists("%s/%s.done" % (SDIR, n)) or os.path.exists("%s/%s.failed" % (SDIR, n))

def main(a):
    dry = "--dry-run" in a; undo = "--undo" in a; force = "--force" in a; nobuild = "--allow-no-build" in a
    def opt(f): return a[a.index(f) + 1] if f in a and a.index(f) + 1 < len(a) else None
    if undo: return do_undo(dry, force)
    expect = opt("--expect-last")
    if not expect:
        print("REFUSED: --expect-last NAME is REQUIRED (the last stage of stages.txt right now: tail -n 1 stages.txt)"); return 2
    raw = open(STG, "rb").read(); text = raw.decode("utf-8")
    body = text.split("\n"); trail = text.endswith("\n")
    if trail: body = body[:-1]
    names = [name_of(l) for l in body]; real = [n for n in names if n]
    last = real[-1] if real else None
    print("anchor: last stage of stages.txt = %s (expected %s)" % (last, expect))
    if last != expect:
        print("REFUSED: the queue moved (last stage is %s): re-read tail -n 1 stages.txt" % last); return 2
    if os.path.exists(STATE_F):
        print("REFUSED: %s exists: an install is recorded; --undo first" % STATE_F); return 2
    errs = []
    present = set(n for n in names if n)
    new = [(n, q, c.replace("$D", D), e, need) for (n, q, c, e, need) in NEW]
    for (n, q, c, e, need) in new:
        line = "%s|%s|%s" % (n, q, c)
        for w in FORBIDDEN:
            if w in line: errs.append("%s: the stage line contains the gate word '%s'" % (n, w))
        if n in present: errs.append("%s: already in stages.txt" % n)
        if marker(n): errs.append("%s: a state marker exists (name clash)" % n)
        for f in need:
            if not os.path.exists("%s/%s" % (D, f)): errs.append("%s: missing file %s/%s" % (n, D, f))
    if "nbmake-pos27" not in present and not marker("nbmake-pos27") and not nobuild:
        errs.append("nbmake-pos27 is neither in stages.txt nor marked: the build stage must be queued first (nbq.py of the new-base package); --allow-no-build overrides")
    if errs:
        print("REFUSED:"); [print("  " + e) for e in sorted(set(errs))]; return 2
    if "nbmake-pos27" in present:
        pos = {n: i for i, n in enumerate(real)}
        print("order check: nbmake-pos27 is at stage position %d of %d, the new stages come after it" % (pos["nbmake-pos27"] + 1, len(real)))
    newlines = ["%s|%s|%s" % (n, q, c) for (n, q, c, e, need) in new]
    new_text = "\n".join(body + newlines) + "\n"
    lo = sum(e[0] for (_, _, _, e, _) in new); hi = sum(e[1] for (_, _, _, e, _) in new)
    print("\n== NEW STAGES appended after the real last line (%d):" % len(new))
    for (n, q, c, e, need) in new: print("  %-18s q=%-3s est %d-%d min [%s]\n      %s" % (n, q, e[0], e[1], e[2], c))
    print("  SUM of the listed estimates: %d-%d min = %.1f-%.1f h (ESTIMATE; nothing measured)" % (lo, hi, lo / 60.0, hi / 60.0))
    print("\n== DIFF stages.txt (old -> new)")
    for d in difflib.unified_diff(body, new_text.rstrip("\n").split("\n"), "stages.txt", "stages.txt.new", lineterm="", n=1): print(d)
    if dry: print("\nDRY RUN: nothing written."); return 0
    stamp = time.strftime("%Y%m%d-%H%M%S")
    bak = STG + ".bak-pr2"
    if os.path.exists(bak): bak = "%s.bak-pr2-%s" % (STG, stamp)     # never overwrite an earlier backup
    shutil.copyfile(STG, bak)
    tmp = STG + ".pr2.tmp"
    open(tmp, "wb").write(new_text.encode("utf-8")); os.replace(tmp, STG)
    st = {"stamp": stamp, "bak": bak, "bak_sha": sha(raw), "new_sha": sha(open(STG, "rb").read()), "added": [x[0] for x in new]}
    open(STATE_F, "w").write(json.dumps(st, indent=1) + "\n")
    chk = open(STG, "rb").read().decode("utf-8").split("\n")[:-1]
    ok = chk[:len(body)] == body and chk[len(body):] == newlines
    cn = [name_of(l) for l in chk if name_of(l)]
    if len(cn) != len(set(cn)): ok = False
    if not ok:
        print("VERIFY FAIL: restoring the backup at once"); shutil.copyfile(bak, STG); os.remove(STATE_F); return 3
    print("\nINSTALLED: %d lines appended; backup %s; state %s; undo: python3 pr2_queue.py --undo" % (len(newlines), bak, STATE_F))
    return 0

def do_undo(dry, force):
    if not os.path.exists(STATE_F): print("nothing to undo: no %s" % STATE_F); return 2
    st = json.load(open(STATE_F)); cur = sha(open(STG, "rb").read())
    print("current stages.txt sha256 %s; install wrote %s" % (cur[:12], st["new_sha"][:12]))
    if cur != st["new_sha"]:
        old = open(st["bak"], "rb").read().decode().split("\n")
        lost = [l for l in open(STG, "rb").read().decode().split("\n") if l and l not in old and name_of(l) not in st["added"]]
        print("stages.txt changed after the install (lines added since, that a restore would LOSE):"); [print("   " + l[:200]) for l in lost]
        if not force: print("REFUSED: --force restores anyway (the lines above are lost)"); return 2
    if sha(open(st["bak"], "rb").read()) != st["bak_sha"]: print("REFUSED: the backup file changed"); return 2
    if dry: print("DRY RUN: would restore %s; nothing written" % st["bak"]); return 0
    shutil.copyfile(st["bak"], STG); os.remove(STATE_F)
    print("UNDONE: stages.txt restored byte-identical (sha256 %s)" % sha(open(STG, "rb").read())[:12]); return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
