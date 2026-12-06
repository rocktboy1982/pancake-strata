#!/usr/bin/env python3
"""to102.py - rewrite the PENDING stages of the live queue so that every test runs on ROCm 10.2.   PC-written 2026-12-05 (stdlib, python3, run ON THE BOX by the owner / coordinator later), NOT RUN on the box.
Owner decision 2026-12-05 (interactive click): 'Remove ROCm 10.0 from the tests: run everything on ROCm 10.2'.  TESTS ONLY: nothing is uninstalled, the 10.0 builds stay as cache / fallback artifacts, but no test, screen, trio or gate
result may come from a 10.0 build or a 10.0 runtime any more.

  python3 to102.py --expect-last NAME [--dry-run] [--with-test102] [--skip name,name]     rewrite   (--expect-last is REQUIRED: the name of the real last line of stages.txt, from `tail -n 1`)
  python3 to102.py --undo [--force-undo]                                                    restore stages.txt.bak-102

What it does to $D/stages.txt (ONE atomic replace; backup stages.txt.bak-102, never overwritten):
  * every PENDING stage (no state/NAME.done / NAME.failed marker, not the RUNNING stage) that uses a 10.0 binary / runtime gets its COMMAND rewritten to the nb102 package:
        .../nb/rd_run.sh build-pos27|dev27 ...   ->  .../nb102/rd_run.sh build-pos27-102|dev27-102 ...       (the redirect shim of nb102: 10.2 builds only, runtime proof)
        .../nb/nb_trio.sh ...                    ->  .../nb102/nb_trio.sh ...                                (stock / positives / dev on the three 10.2 builds)
        .../nb/nb_inkbin.sh dev27                ->  .../nb102/nb_inkbin.sh dev27-102                        (Inkling engine of the 10.2 dev build)
        .../pr2/pr2_(inkbin|smoke|screen).sh     ->  .../nb102/pr2_(inkbin|smoke|screen).sh                  (Inkling verification of the positives, 10.2 engine)
        .../q4/q4_(proof|base).sh                ->  STRATA_ROCM_ROOT=/opt/rocm/core-10.2 in front of the command (the Qwen4 package already builds / runs on core-10.2)
  * stages that need no rewrite stay byte-identical: nbmake-dev27 (the 10.0 build is only the REFCACHE source of the 10.2 build), nbmake-dev27-102, nbmake-pos27-102, the pack park / unpark stages (no binary).
  * NEW stages are inserted (names must be new; an existing name is skipped with a note, never duplicated):
        nbmake-up27-102   after nbmake-dev27-102   (stock v0.2.27 on 10.2: REFCACHE = build-up27/CMakeCache.txt, its OWN 32-row tuning table)
        nbprep102         after nbmake-up27-102    (env-*-102.sh with STRATA_ROCM_ROOT, harness patch of pos27wt, table / ldd / audit checks; no GPU)
        nbtest-102        after nbprep102          ONLY with --with-test102 (ctest of up27-102 pos27-102: about 2 h, see README-102.txt)
        nbink-dev27-102   after nbprep102          ONLY when nbink-dev27 already ran on the 10.0 build (marker): the 10.2 Inkling engine copy, bin/ink-dev27-102.bin
        nbparity102       before nbtpscreen        (the GPU table parity tests on build-pos27-102 = what tpparity was for tpscreen)
  * NEVER touched: the RUNNING stage (last START without END/FAIL in run.log), every line with a state .done / .failed marker, comment lines, everything else byte-identical and in the same order.
  * refuses (rc 2, nothing written): a missing --expect-last / a different real last line, an existing backup, an unknown pending stage name, a rewritten / new line that holds a waiter gate word, names a 10.0 build, the old nb dir or
    core-10.0, a referenced script / python file that does not exist, a duplicate stage name, a new stage that would come before the running stage.
  * after the replace the file is re-read and verified (kept lines identical, order, no duplicate); any failure restores the backup at once.
Env: NB_D (stub tests; default the real leads-test directory).
"""
import hashlib, os, re, shutil, sys

D = os.environ.get("NB_D", "/home/dan/clone-of-d/pancake-box/leads-test")
ST = os.path.join(D, "stages.txt")
BK = ST + ".bak-102"
STATE = BK + ".state"
SDIR = os.path.join(D, "state")
GATE = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate", "pkill"]
REAL_D = "/home/dan/clone-of-d/pancake-box/leads-test"

# stages that stay byte-identical (no 10.0 binary or runtime involved, or the 10.0 sibling build the 10.2 build needs)
KEEP = {"q4proof", "q4base", "nbtlret2", "nbpark-q20-early", "q4dl", "q4make", "q4prep", "nbmake-up27-102", "nbprep102", "nbtest-102", "nbparity102", "nbmake-dev27", "nbmake-dev27-102", "nbmake-pos27-102", "nbmake-up27", "nbmake-pos27", "nbtlpark", "nbtlret", "nbpos-ink-unpark", "nbpos-ink-park", "nbink-unpark", "nbink-park"}
# stages that must be rewritten (when pending): every other stage the 10.2 package knows
REWRITE_PREFIX = ("nbtrio-", "nbink-dev27", "nbtl-", "nbtpscreen", "nbkvw-", "nbposink", "nbkn-", "nbs1-", "nbq36pf27-", "nbcl-", "nbtrn", "nbgdn-", "nbb4-", "nbmp-", "nbinkfast-", "nbinkq8-", "q4proof", "q4base")


def die(msg, rc=2):
    print("REFUSED: " + msg)
    sys.exit(rc)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def name_of(line):
    s = line.strip()
    return None if (not s or s.startswith("#")) else s.split("|")[0]


def marker(n):
    return os.path.exists("%s/%s.done" % (SDIR, n)) or os.path.exists("%s/%s.failed" % (SDIR, n))


def running():
    p = os.path.join(D, "run.log")
    if not os.path.exists(p):
        return None
    last = None
    for l in open(p, errors="replace").read().splitlines()[-400:]:
        m = re.match(r"\S+ \S+ START (\S+)", l)
        if m:
            last = m.group(1)
        m = re.match(r"\S+ \S+ (?:END|FAIL) (\S+)", l)
        if m and last == m.group(1):
            last = None
    return last


def convert(cmd):
    """the 10.2 command of an old command line (text rules, nothing else); returns (new, rules-applied)"""
    new = cmd
    rules = []
    if "/nb/rd_run.sh" in new:
        new = new.replace("/nb/rd_run.sh", "/nb102/rd_run.sh")
        new2 = re.sub(r"(rd_run\.sh build-(?:pos27|dev27|up27))(?!-102)(?![A-Za-z0-9_])", r"\1-102", new)
        rules.append("rd_run -> nb102/rd_run.sh" + (" + build-X-102" if new2 != new else ""))
        new = new2
    if "/nb/nb_trio.sh" in new:
        new = new.replace("/nb/nb_trio.sh", "/nb102/nb_trio.sh")
        rules.append("nb_trio -> nb102")
    if "/nb/nb_inkbin.sh" in new:
        new = re.sub(r"/nb/nb_inkbin\.sh (dev27|pos27|up27)(?!-102)", r"/nb102/nb_inkbin.sh \1-102", new)
        rules.append("nb_inkbin -> nb102 + dev27-102")
    if re.search(r"/q4/q4_(?:proof|base)\.sh", new) and "STRATA_ROCM_ROOT=" not in new:
        new = "STRATA_ROCM_ROOT=/opt/rocm/core-10.2 " + new
        rules.append("q4: STRATA_ROCM_ROOT=core-10.2 in the env (their harness is pos27wt: harn102 P1 reads it; the q4 scripts already use core-10.2 / build-q4l-102)")
    m = re.search(r"/pr2/(pr2_(?:inkbin|smoke|screen)\.sh)", new)
    if m:
        new = re.sub(r"/pr2/(pr2_(?:inkbin|smoke|screen)\.sh)", r"/nb102/\1", new)
        rules.append("pr2 -> nb102")
    return new, rules


def lint(name, line):
    """problems of a NEW / REWRITTEN line"""
    bad = []
    for g in GATE:
        if g in line:
            bad.append("%s: gate word '%s' in the line" % (name, g))
    cmd = line.split("|", 2)[2] if line.count("|") >= 2 else ""
    if re.search(r"build-(?:pos27|dev27|up27|p24|d24|dm|q20|trn|q36pf|tp|kn|b4|q3k)(?!-102)(?![A-Za-z0-9_-])", cmd):
        bad.append("%s: names a build dir that is not a 10.2 build" % name)
    if re.search(r"leads-test/nb/", cmd):
        bad.append("%s: still names the old nb directory (10.0 package)" % name)
    if "core-10.0" in cmd:
        bad.append("%s: names core-10.0" % name)
    for p in re.findall(r"(%s/[A-Za-z0-9_./-]+\.(?:sh|py|json|bundle|head))" % re.escape(D), cmd):
        if not os.path.exists(p):
            bad.append("%s: missing file %s" % (name, p))
    return bad


def new_line(name, quiet, cmd):
    return "%s|%s|%s" % (name, quiet, cmd)


def main(argv):
    a = argv

    def opt(n):
        return n in a

    def val(n):
        return a[a.index(n) + 1] if n in a and a.index(n) + 1 < len(a) else None

    if opt("--undo"):
        if not os.path.exists(BK):
            die("no backup " + BK)
        cur = open(ST, "rb").read()
        if os.path.exists(STATE) and open(STATE).read().split()[0] != sha_bytes(cur) and not opt("--force-undo"):
            die("stages.txt changed after to102.py wrote it (a later append / install): undo would lose that; read it, then --force-undo")
        shutil.copyfile(BK, ST + ".tmp")
        os.replace(ST + ".tmp", ST)
        print("UNDONE: stages.txt restored from " + BK)
        return 0
    last = val("--expect-last")
    if not last:
        die("--expect-last NAME is required (the real last line of stages.txt: tail -n 1)")
    if not os.path.exists(ST):
        die("no " + ST)
    raw = open(ST, "rb").read()
    text = raw.decode("utf-8")
    cur = text.split("\n")
    trailing_nl = text.endswith("\n")
    if trailing_nl:
        cur = cur[:-1]
    real = [l for l in cur if name_of(l)]
    if not real or name_of(real[-1]) != last:
        die("the last stage is %s, not %s" % (name_of(real[-1]) if real else "(none)", last))
    names = [name_of(l) for l in real]
    if len(set(names)) != len(names):
        die("stages.txt has duplicate names already")
    run = running()
    skip = set((val("--skip") or "").split(",")) - {""}
    withtest = opt("--with-test102")
    out = []
    changed = []        # (name, old, new, rules)
    inserted = []
    notes = []
    problems = []
    for l in cur:
        n = name_of(l)
        if n is None:
            out.append(l)
            continue
        if n == run:
            out.append(l)
            if "nb102" not in l and n not in KEEP:
                notes.append("RUNNING stage %s keeps its OLD (10.0) line: its result is NOT a 10.2 result, ignore it / repeat it later" % n)
            continue
        if marker(n) or n in KEEP or n in skip:
            out.append(l)
            continue
        if not n.startswith(REWRITE_PREFIX):
            if n in ("nbtest",):
                notes.append("pending 10.0 stage 'nbtest' kept (host tests of the 10.0 trees: its result is void for the 10.2 decision)")
                out.append(l)
                continue
            problems.append("unknown pending stage %s (not in the 10.2 conversion table: never guessed)" % n)
            out.append(l)
            continue
        parts = l.split("|", 2)
        if len(parts) < 3:
            problems.append("%s: not name|quiet|command" % n)
            out.append(l)
            continue
        if "/nb102/" in parts[2] or "STRATA_ROCM_ROOT=" in parts[2]:       # already converted (a second run): kept as it is
            problems.extend(lint(n, l))
            out.append(l)
            continue
        newcmd, rules = convert(parts[2])
        if not rules:
            problems.append("%s: no conversion rule matched (command: %s)" % (n, parts[2][:100]))
            out.append(l)
            continue
        nl = new_line(parts[0], parts[1], newcmd)
        problems.extend(lint(n, nl))
        changed.append((n, l, nl, rules))
        out.append(nl)

    # ---- inserts
    def idx_of(lines, nm):
        for i, x in enumerate(lines):
            if name_of(x) == nm:
                return i
        return -1

    have = set(name_of(l) for l in out if name_of(l))
    plan = [
        ("nbmake-up27-102", "30", "sh %s/nb102/nb_make.sh up27 102" % D, "nbmake-dev27-102"),
        ("nbprep102", "1", "sh %s/nb102/nb_prep102.sh" % D, "nbmake-up27-102"),
    ]
    if withtest:
        plan.append(("nbtest-102", "10", "sh %s/nb102/nb_tests.sh up27-102 pos27-102" % D, "nbprep102"))
    if marker("nbink-dev27") or run == "nbink-dev27":
        # the 10.0 Inkling copy (bin/ink-dev27.bin from build-dev27) is already made / failed / running: the 10.2 engine is a NEW stage with its own name and its own file (bin/ink-dev27-102.bin)
        plan.insert(2 if not withtest else 3, ("nbink-dev27-102", "1", "sh %s/nb102/nb_inkbin.sh dev27-102" % D, "nbtest-102" if withtest else "nbprep102"))
    plan.append(("nbparity102", "1", "sh %s/nb102/nb_parity102.sh" % D, "BEFORE:nbtpscreen"))
    run_idx = idx_of(out, run) if run else -1
    for nm, q, cmd, anchor in plan:
        if nm in have or marker(nm):
            notes.append("new stage %s already exists / has a marker: not inserted" % nm)
            continue
        ln = new_line(nm, q, cmd)
        problems.extend(lint(nm, ln))
        if anchor.startswith("BEFORE:"):
            i = idx_of(out, anchor[7:])
            if i < 0:
                notes.append("anchor %s not in stages.txt (already run / removed?): %s not inserted" % (anchor[7:], nm))
                continue
            pos = i
        else:
            i = idx_of(out, anchor)
            if i < 0:
                problems.append("anchor stage %s for %s is not in stages.txt" % (anchor, nm))
                continue
            pos = i + 1
        if run_idx >= 0 and pos <= run_idx:
            pos = run_idx + 1       # never before the running stage
        out.insert(pos, ln)
        inserted.append((nm, ln, anchor))
        have.add(nm)
        run_idx = idx_of(out, run) if run else -1
    if problems:
        die("; ".join(problems[:14]))
    # ---- order sanity: nbmake-up27-102 and nbprep102 before the first stage that needs them
    order = [name_of(x) for x in out if name_of(x)]
    first_need = None
    for i, nme in enumerate(order):
        if nme and nme.startswith(("nbtrio-", "nbposink", "nbtl-q20", "nbtpscreen", "nbkn-", "nbs1-", "nbq36pf27-", "nbcl-", "nbtrn", "nbgdn-", "nbb4-", "nbmp-", "nbinkfast", "nbinkq8", "nbkvw-", "nbtl-iq", "nbink-dev27", "q4proof", "q4base")) and not marker(nme) and nme != run:
            first_need = i
            break
    for nm in ("nbprep102", "nbmake-up27-102", "nbink-dev27-102"):
        if nm in order and first_need is not None and order.index(nm) > first_need and not marker(nm):
            die("%s would come after %s (the first stage that needs it)" % (nm, order[first_need]))

    print("running stage (last START without END/FAIL in run.log): %s" % run)
    print("real last line: %s   pending lines rewritten: %d   new stages: %d" % (last, len(changed), len(inserted)))
    for n, old, nl, rules in changed:
        print("  CHANGED %s   [%s]" % (n, "; ".join(rules)))
        print("     before: %s" % old)
        print("     after : %s" % nl)
    for nm, ln, anchor in inserted:
        print("  NEW     %s   (%s)" % (nm, anchor))
        print("     line  : %s" % ln)
    for n in notes:
        print("  NOTE    " + n)
    if opt("--dry-run"):
        print("DRY RUN: nothing written.")
        return 0
    if os.path.exists(BK):
        die("backup %s exists: --undo, or remove it by hand, first" % BK)
    shutil.copyfile(ST, BK)
    data = ("\n".join(out) + ("\n" if trailing_nl else "")).encode("utf-8")
    with open(ST + ".tmp", "wb") as f:
        f.write(data)
    os.replace(ST + ".tmp", ST)
    open(STATE, "w").write("%s  stages.txt as written by to102.py\n" % sha_bytes(data))
    # ---- verify
    chk = open(ST, "rb").read().decode("utf-8").split("\n")
    if chk and chk[-1] == "":
        chk = chk[:-1]
    ok = True
    changed_names = set(c[0] for c in changed)
    ins_names = set(i[0] for i in inserted)
    kept_old = [l for l in cur if name_of(l) not in changed_names]
    kept_new = [l for l in chk if name_of(l) not in changed_names and name_of(l) not in ins_names]
    if kept_old != kept_new:
        ok = False
        print("VERIFY FAIL: kept lines differ")
    if len(chk) != len(cur) + len(inserted):
        ok = False
        print("VERIFY FAIL: line count")
    nn = [name_of(l) for l in chk if name_of(l)]
    if len(set(nn)) != len(nn):
        ok = False
        print("VERIFY FAIL: duplicate names")
    if run and run not in nn:
        ok = False
        print("VERIFY FAIL: running stage line gone")
    if not ok:
        shutil.copyfile(BK, ST + ".tmp")
        os.replace(ST + ".tmp", ST)
        die("verification failed: stages.txt restored from the backup", 3)
    print("INSTALLED: %d lines rewritten, %d stages inserted; backup %s" % (len(changed), len(inserted), BK))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
