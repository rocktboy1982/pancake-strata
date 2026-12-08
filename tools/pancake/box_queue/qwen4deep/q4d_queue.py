#!/usr/bin/env python3
"""q4d_queue.py - install the Qwen4 deep-dive stages into stages.txt.  Runs ON THE BOX (python3).  PC-written 2026-12-05, NOT RUN, NOT installed.

    python3 q4d_queue.py --dry-run --expect-last NAME [--group front|tail|all] [--before NAME] [--skip NAME,NAME]
    python3 q4d_queue.py            --expect-last NAME [--group ...]        install: backup stages.txt.bak-q4d, atomic write (tmp + rename)
    python3 q4d_queue.py --undo [--dry-run] [--force]                       restore stages.txt byte-identical from stages.txt.bak-q4d

--expect-last NAME is REQUIRED (the last stage line of stages.txt right now: `tail -n 1 stages.txt`; the queue moves).  Nothing existing is edited or deleted.
Groups: front = q4dpreset (+ q4dmkfp8 q4dnan when --group all): inserted BEFORE the stage named by --before (default nbft-q4-p2: the queued Qwen4 flag screens, which cannot start without
        results/q4/q4-preset-bf16.json: MEASURED missing); refused when that stage is the running one or has a done / failed marker.  tail (default) = the other stages appended AFTER the real last line.
Refused (nothing written): a stage line holding a waiter gate word; a package file missing under $D (listed); a name already in stages.txt or with a .done / .failed marker; an earlier install's state file.
Each stage refuses itself (rc 2 / 3) when its predecessor's results/NAME.rc is not 0 or the box is busy.  Env LEADS_D overrides the leads-test dir (stub tests only).
Preflight (pf_stage) compatible: lines are name|quiet|sh /abs/script args, no env prefix, no redirect, every path exists.
"""
import difflib, hashlib, json, os, re, shutil, sys

D = os.environ.get("LEADS_D", "/home/dan/clone-of-d/pancake-box/leads-test")
STG = D + "/stages.txt"; BAK = STG + ".bak-q4d"; STATE_F = D + "/stages.q4d.state"; SDIR = D + "/state"
FORBIDDEN = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate", "pkill"]
PKG = ["q4d/q4d_common.sh", "q4d/q4d_run.sh", "q4d/q4d_make.sh", "q4d/q4d_tune.sh", "q4d/q4d_fixpreset.sh", "q4d/q4d_spec.py", "q4d/q4d_sum.py",
       "q4/q4_common.sh", "q4/gen/q4-preset-base-bf16.json", "q4/mtp_route.txt"]
NEEDS = ["pos27wt/tools/pancake/abtest.py", "pos27wt/tools/pancake/spec_lint.py", "results/q4make.rc", "results/q4proof.rc", "build-q4l-102/strata"]
OPTIONAL = ["build-hb-102/tune_hipblaslt"]          # only q4dtune needs it: a warning, not a refusal
# group, name, quiet minutes, command, estimate (min lo, hi, label)
NEW = [
 ("front", "q4dpreset", 1, "sh $D/q4d/q4d_fixpreset.sh", (0, 1, "E: one cp; fixes the missing results/q4/q4-preset-bf16.json of the queued nbft-q4-* stages")),
 ("front", "q4dmkfp8", 10, "sh $D/q4d/q4d_make.sh fp8", (2, 6, "E: the stock q4_lite build took 121 s (MEASURED, q4make.log); CPU only")),
 ("front", "q4dnan", 10, "sh $D/q4d/q4d_run.sh nan", (22, 32, "E: 5 starts x ~4 min + 31K / 64K reads; a fatal GPU error costs a restart")),
 ("tail", "q4dmkfp8", 10, "sh $D/q4d/q4d_make.sh fp8", (2, 6, "E: as above")),
 ("tail", "q4dnan", 10, "sh $D/q4d/q4d_run.sh nan", (22, 32, "E: as above")),
 ("tail", "q4dfp8", 10, "sh $D/q4d/q4d_run.sh fp8", (20, 30, "E: 6 starts (3 per arm) x ~3.3 min")),
 ("tail", "q4dspec", 10, "sh $D/q4d/q4d_run.sh spec", (26, 38, "E: 9 starts (3 per arm) x ~3 min")),
 ("tail", "q4dminp", 10, "sh $D/q4d/q4d_run.sh minp", (7, 14, "E: ONE shared start + request blocks")),
 ("tail", "q4dple", 10, "sh $D/q4d/q4d_run.sh ple", (26, 38, "E: 9 starts; a cold PLE load took 64-108 s (MEASURED q4base)")),
 ("tail", "q4dprof", 10, "sh $D/q4d/q4d_run.sh prof", (14, 26, "E: 2 starts + a 64K read each")),
 ("tail", "q4dtune", 10, "sh $D/q4d/q4d_tune.sh", (4, 12, "E: 69 cases; 73 cases took 205 s (MEASURED T-2032); self-skips (rc 2) unless q4dprof says GO")),
 ("tail", "q4dhlt", 10, "sh $D/q4d/q4d_run.sh hlt", (22, 34, "E: 6 starts; self-skips (rc 2) unless q4dprof says GO")),
 ("tail", "q4dmkopt", 10, "sh $D/q4d/q4d_make.sh opt", (2, 6, "E: CPU; EXPECTED to fail to compile / link: the error list is the port work list")),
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
    group = opt("--group") or "tail"
    if group not in ("front", "tail", "all"):
        print("REFUSED: --group front|tail|all"); return 2
    before = opt("--before") or "nbft-q4-p2"
    skip = [s for s in (opt("--skip") or "").split(",") if s]
    raw = open(STG, "rb").read(); text = raw.decode("utf-8")
    if "\r" in text:
        print("REFUSED: CR in stages.txt"); return 2
    body = text.split("\n")[:-1] if text.endswith("\n") else text.split("\n")
    real = [n for n in (name_of(l) for l in body) if n]
    last = real[-1] if real else None
    print("anchor: last stage of stages.txt = %s (expected %s)" % (last, expect))
    if last != expect:
        print("REFUSED: the queue moved (last stage is %s): re-read tail -n 1 stages.txt" % last); return 2
    run = running()
    print("running stage (last START without END/FAIL in run.log): %s" % run)
    if os.path.exists(STATE_F): print("REFUSED: %s exists (an install is recorded): --undo first" % STATE_F); return 2
    if os.path.exists(BAK): print("REFUSED: %s exists already" % BAK); return 2
    # which rows: front = group front rows; tail = tail rows; all = front rows + the tail rows that are not already in the front
    want_front = [r for r in NEW if r[0] == "front" and r[1] not in skip and (group in ("front", "all") and (group == "all" or r[1] == "q4dpreset"))]
    front_names = [r[1] for r in want_front]
    want_tail = [r for r in NEW if r[0] == "tail" and r[1] not in skip and group in ("tail", "all") and r[1] not in front_names]
    errs, warns, new_front, new_tail = [], [], [], []
    for grp, rows, dest in (("front", want_front, new_front), ("tail", want_tail, new_tail)):
        for (_, n, q, cmd, est) in rows:
            line = "%s|%s|%s" % (n, q, cmd.replace("$D", D)); dest.append((n, line, est))
            for w in FORBIDDEN:
                if w in line: errs.append("%s: gate word '%s' in the stage line" % (n, w))
            if n in real: errs.append("%s: already in stages.txt" % n)
            if markers(n): errs.append("%s: a state marker exists (name clash)" % n)
    allnames = [n for n, _, _ in new_front + new_tail]
    if len(allnames) != len(set(allnames)): errs.append("duplicate names in the new block")
    if new_front:
        if before not in real: errs.append("--before %s: not a stage of stages.txt" % before)
        elif before == run: errs.append("--before %s: that stage is RUNNING" % before)
        elif markers(before): errs.append("--before %s: has a done / failed marker (already ran)" % before)
    for f in PKG + NEEDS:
        if not os.path.exists("%s/%s" % (D, f)): errs.append("missing file %s/%s" % (D, f))
    for f in OPTIONAL:
        if not os.path.exists("%s/%s" % (D, f)): warns.append("missing %s/%s: stage q4dtune will refuse (rc 2)" % (D, f))
    if errs:
        print("REFUSED:"); [print("  " + e) for e in sorted(set(errs))]; return 2
    for w in warns: print("WARN " + w)
    newbody = list(body)
    if new_front:
        i = next(k for k, l in enumerate(newbody) if name_of(l) == before)
        newbody[i:i] = [l for _, l, _ in new_front]
        print("\nRACE NOTE: the front lines go before %s; if the waiter is idle it may pick %s the moment the file changes (the line it already read is never changed)." % (before, before))
    newbody += [l for _, l, _ in new_tail]
    print("\n== NEW STAGES: %d front (before %s), %d tail (after the last line)" % (len(new_front), before, len(new_tail)))
    lo = hi = 0
    for n, l, est in new_front + new_tail:
        print("  %s   est %d-%d min [%s]" % (l, est[0], est[1], est[2])); lo += est[0]; hi += est[1]
    print("  SUM %d-%d min (ESTIMATE; nothing was timed; floors and busy checks are inside each stage)" % (lo, hi))
    print("\n== DIFF")
    for d in difflib.unified_diff(body, newbody, "stages.txt", "stages.txt.new", lineterm="", n=1): print(d)
    if dry: print("\nDRY RUN: nothing written."); return 0
    shutil.copyfile(STG, BAK)
    tmp = STG + ".q4d.tmp"; open(tmp, "wb").write(("\n".join(newbody) + "\n").encode("utf-8")); os.replace(tmp, STG)
    st = {"bak": BAK, "bak_sha": sha(raw), "new_sha": sha(open(STG, "rb").read()), "names": allnames}
    open(STATE_F, "w").write(json.dumps(st, indent=1) + "\n")
    chk = open(STG, "rb").read().decode("utf-8").split("\n")[:-1]
    cn = [name_of(l) for l in chk if name_of(l)]
    rest = [l for l in chk if name_of(l) not in allnames]
    if rest != body or len(cn) != len(set(cn)):
        print("VERIFY FAIL: restoring the backup at once"); shutil.copyfile(BAK, STG); os.remove(STATE_F); return 3
    print("\nINSTALLED %d lines; backup %s; undo: python3 q4d_queue.py --undo" % (len(allnames), BAK)); return 0


def do_undo(dry, force):
    if not os.path.exists(STATE_F): print("nothing to undo: no %s" % STATE_F); return 2
    st = json.load(open(STATE_F)); cur = sha(open(STG, "rb").read())
    if cur != st["new_sha"]:
        bak_lines = open(BAK, "rb").read().decode().split("\n")
        lost = [l for l in open(STG, "rb").read().decode().split("\n") if l and l.split("|")[0] not in st["names"] and l not in bak_lines]
        print("stages.txt changed since the install; lines the restore would LOSE:"); [print("   " + l[:200]) for l in lost]
        if not force: print("REFUSED: --force restores anyway"); return 2
    if dry: print("DRY RUN: would restore %s -> stages.txt; nothing written" % BAK); return 0
    if sha(open(BAK, "rb").read()) != st["bak_sha"]: print("REFUSED: the backup file changed"); return 2
    shutil.copyfile(BAK, STG); os.remove(STATE_F); os.replace(BAK, BAK + ".undone")
    print("UNDONE: stages.txt restored byte-identical (sha256 %s); backup renamed %s.undone" % (sha(open(STG, "rb").read())[:12], BAK)); return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
