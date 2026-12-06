#!/usr/bin/env python3
"""q4_queue.py - append the Qwen4 stages (q4dl q4make q4prep q4proof q4base) to stages.txt.  Runs ON THE BOX (python3).  PC-written 2026-12-05, NOT RUN, NOT installed.

    python3 q4_queue.py --dry-run --expect-last NAME [--skip NAME,NAME]     print anchor, running stage, the new lines, the diff; write nothing
    python3 q4_queue.py --expect-last NAME [--skip ...]                      install: backup stages.txt.bak-q4b, atomic write (tmp + rename), append AFTER the real last stage
    python3 q4_queue.py --undo [--dry-run] [--force]                         restore stages.txt byte-identical from stages.txt.bak-q4b (refused when someone appended since: --force)

--expect-last NAME is REQUIRED (the last stage line of stages.txt right now: `tail -n 1 stages.txt`; the queue moves).  Nothing existing is moved, edited or deleted; nothing is appended before the real last line.
Refused (nothing written): a stage line holding a waiter gate word; a package file missing under $D (listed); a name already in stages.txt or with a .done/.failed marker; the state file of an earlier install.
Order: q4dl q4make q4prep q4proof q4base (each stage refuses itself when its predecessor's results/NAME.rc is not 0).  Env LEADS_D overrides the leads-test dir (stub tests only).
"""
import difflib, hashlib, json, os, shutil, sys

D = os.environ.get("LEADS_D", "/home/dan/clone-of-d/pancake-box/leads-test")
STG = D + "/stages.txt"; BAK = STG + ".bak-q4b"; STATE_F = D + "/stages.q4.state"; SDIR = D + "/state"
FORBIDDEN = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate", "pkill"]
PKG = ["q4/q4_common.sh", "q4/q4_dl.sh", "q4/q4_make.sh", "q4/q4_prep.sh", "q4/q4_proof.sh", "q4/q4_base.sh", "q4/q4_spec.py", "q4/q4_sum.py"]
NEEDS = ["nb/pos27.bundle", "nb/up27.head", "pos27wt/tools/pancake/abtest.py", "build4.sh"]
# name, quiet minutes, command, estimate (min lo, hi, label) - ESTIMATES are labelled, none = not found
NEW = [
 ("q4dl", 30, "sh $D/q4/q4_dl.sh", (20, 60, "E: 34.0 GB at the 30M limit = 19 min + sha256 of 34 GB on the HDD; 11.7 GB once took 4.8 min (research report)")),
 ("q4make", 30, "sh $D/q4/q4_make.sh", (20, 45, "E: no q4_lite build was timed")),
 ("q4prep", 30, "sh $D/q4/q4_prep.sh", (15, 45, "E: split + iq_pack of a 20 GB file on the HDD + ~5 GB range read")),
 ("q4proof", 10, "sh $D/q4/q4_proof.sh", (10, 20, "E: up to two cold starts")),
 ("q4base", 10, "sh $D/q4/q4_base.sh", (30, 45, "E: 5 arms, 45 min cap")),
]

def sha(b): return hashlib.sha256(b).hexdigest()
def name_of(l):
    l = l.strip()
    return None if (not l or l.startswith("#")) else l.split("|")[0]
def markers(n):
    return os.path.exists("%s/%s.done" % (SDIR, n)) or os.path.exists("%s/%s.failed" % (SDIR, n))
def running():
    p = D + "/run.log"
    if not os.path.exists(p): return None
    import re
    last = None
    for l in open(p, errors="replace").read().splitlines()[-400:]:
        m = re.match(r"\S+ \S+ START (\S+)", l)
        if m: last = m.group(1)
        m = re.match(r"\S+ \S+ (?:END|FAIL) (\S+)", l)
        if m and last == m.group(1): last = None
    return last

def main(argv):
    a = argv[1:]
    dry = "--dry-run" in a; undo = "--undo" in a; force = "--force" in a
    def opt(f): return a[a.index(f) + 1] if f in a and a.index(f) + 1 < len(a) else None
    if undo: return do_undo(dry, force)
    expect = opt("--expect-last")
    if not expect:
        print("REFUSED: --expect-last NAME is REQUIRED (tail -n 1 stages.txt)"); return 2
    skip = [s for s in (opt("--skip") or "").split(",") if s]
    raw = open(STG, "rb").read(); text = raw.decode("utf-8")
    body = text.split("\n")[:-1] if text.endswith("\n") else text.split("\n")
    names = [name_of(l) for l in body]; real = [n for n in names if n]
    last = real[-1] if real else None
    print("anchor: last stage of stages.txt = %s (expected %s)" % (last, expect))
    if last != expect:
        print("REFUSED: the queue moved (last stage is %s): re-read tail -n 1 stages.txt" % last); return 2
    print("running stage (last START without END/FAIL in run.log): %s  (never touched: only appended after the last line)" % running())
    if os.path.exists(STATE_F): print("REFUSED: %s exists (an install is recorded): --undo first" % STATE_F); return 2
    if os.path.exists(BAK): print("REFUSED: %s exists already" % BAK); return 2
    errs = []; new = []
    for (n, q, cmd, est) in NEW:
        if n in skip: continue
        line = "%s|%s|%s" % (n, q, cmd.replace("$D", D)); new.append((n, line, est))
        for w in FORBIDDEN:
            if w in line: errs.append("%s: gate word '%s' in the stage line" % (n, w))
        if n in real: errs.append("%s: already in stages.txt" % n)
        if markers(n): errs.append("%s: a state marker exists (name clash)" % n)
    for f in PKG + NEEDS:
        if not os.path.exists("%s/%s" % (D, f)): errs.append("missing file %s/%s" % (D, f))
    if errs:
        print("REFUSED:"); [print("  " + e) for e in sorted(set(errs))]; return 2
    newbody = body + [l for _, l, _ in new]
    new_stg = "\n".join(newbody) + "\n"
    print("\n== NEW STAGES appended after the real last line (%d):" % len(new))
    lo = hi = 0
    for n, l, est in new:
        print("  %s   est %d-%d min [%s]" % (l, est[0], est[1], est[2])); lo += est[0]; hi += est[1]
    print("  SUM %d-%d min (ESTIMATE; nothing measured; the owner's disk floors are enforced inside each stage)" % (lo, hi))
    print("\n== DIFF")
    for d in difflib.unified_diff(body, newbody, "stages.txt", "stages.txt.new", lineterm="", n=1): print(d)
    if dry: print("\nDRY RUN: nothing written."); return 0
    shutil.copyfile(STG, BAK)
    tmp = STG + ".q4.tmp"; open(tmp, "wb").write(new_stg.encode("utf-8")); os.replace(tmp, STG)
    st = {"bak": BAK, "bak_sha": sha(raw), "new_sha": sha(open(STG, "rb").read()), "names": [n for n, _, _ in new]}
    open(STATE_F, "w").write(json.dumps(st, indent=1) + "\n")
    chk = open(STG, "rb").read().decode("utf-8").split("\n")[:-1]
    cn = [name_of(l) for l in chk if name_of(l)]
    if chk[:len(body)] != body or len(cn) != len(set(cn)):
        print("VERIFY FAIL: restoring the backup at once"); shutil.copyfile(BAK, STG); os.remove(STATE_F); return 3
    print("\nINSTALLED %d lines; backup %s; undo: python3 q4_queue.py --undo" % (len(new), BAK)); return 0

def do_undo(dry, force):
    if not os.path.exists(STATE_F): print("nothing to undo: no %s" % STATE_F); return 2
    st = json.load(open(STATE_F)); cur = sha(open(STG, "rb").read())
    if cur != st["new_sha"]:
        lost = [l for l in open(STG, "rb").read().decode().split("\n") if l and l.split("|")[0] not in st["names"] and l not in open(BAK, "rb").read().decode().split("\n")]
        print("stages.txt changed since the install; lines the restore would LOSE:"); [print("   " + l[:200]) for l in lost]
        if not force: print("REFUSED: --force restores anyway"); return 2
    if dry: print("DRY RUN: would restore %s -> stages.txt; nothing written" % BAK); return 0
    if sha(open(BAK, "rb").read()) != st["bak_sha"]: print("REFUSED: the backup file changed"); return 2
    shutil.copyfile(BAK, STG); os.remove(STATE_F); os.replace(BAK, BAK + ".undone")
    print("UNDONE: stages.txt restored byte-identical (sha256 %s); backup renamed %s.undone" % (sha(open(STG, "rb").read())[:12], BAK)); return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
