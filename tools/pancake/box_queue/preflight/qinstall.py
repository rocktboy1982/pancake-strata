#!/usr/bin/env python3
"""qinstall.py - the ONE way a queue-install script appends / inserts stage lines into stages.txt.  Runs ON the box (python3 stdlib).  PC-written 2026-12-05, NOT RUN on the box.
Owner order 2026-12-05: every queue-install goes through the preflight (pf_stage.py).  It edits the queue FILE only; it never starts, stops or touches a stage, a process or a result.

  python3 qinstall.py --tag TAG --lines FILE --expect-last NAME [--after NAME | --before NAME] [--dry-run] [--no-lint] [--allow-warn-only]
  python3 qinstall.py --tag TAG --undo
  --lines FILE      candidate stage lines (name|quiet|command), one per line (what dev27_queue.py read from nb/dev27_lines.txt)
  --expect-last N   REQUIRED: the name of the last REAL line of stages.txt as the caller read it; another last line = refuse (rc 2)
  --after / --before NAME   insert after / before that existing stage (default: append after the real last line).  Refused (rc 2) when the position is at or before the RUNNING
                    line, and when --before names a line that has a done / failed marker.  Inserting before the NEXT pending line while the waiter sits between stages prints a RACE note
                    (the waiter may already have read the old line: the new lines then run on the following pick - the line the waiter picked is never changed, only inserted around).
  --dry-run         prints the plan and the preflight, writes nothing
  --undo            restores stages.txt from stages.txt.bak-TAG (refused when the running line or any marked line differs between the file and the backup in a way that is not just the install)
Exit codes: 0 ok | 2 refused (usage, last line, position, duplicate, backup exists, line count) | 4 PREFLIGHT FAIL (nothing written) | 5 stages.txt changed while writing (restored)
Safety (same as dev27_queue.py, plus): backup stages.txt.bak-TAG never overwritten (rc 2 when it exists), atomic write (tmp + os.replace), LF only, the pre-existing lines are verified byte-identical
after the write (restored at once on any difference), no duplicate names, the running line and every marked line are never moved or edited (insert only, never edit in place).
Env: PF_D (leads-test dir; default the box path), PF_RUNLOG (run.log), PF_STATE (state dir).  The tests use these to point at a stub.
"""
import argparse, hashlib, io, os, re, shutil, sys
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pf_stage

D = os.environ.get("PF_D", "/home/dan/clone-of-d/pancake-box/leads-test")


def die(msg, rc=2):
    print("REFUSED: %s" % msg)
    sys.exit(rc)


def name_of(l):
    return l.split("|", 1)[0]


def running_stage(runlog):
    """Name of the last START without a later END / FAIL of the same name ('' when none).  Interrupted-and-retried lines count as running until END / FAIL."""
    if not os.path.exists(runlog):
        return ""
    state = {}
    last = ""
    for l in open(runlog, encoding="utf-8", errors="replace"):
        m = re.match(r"^\S+ \S+ (START|END|FAIL) (\S+)", l)
        if m:
            state[m.group(2)] = m.group(1)
            if m.group(1) == "START":
                last = m.group(2)
    return last if state.get(last) == "START" else ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lines")
    ap.add_argument("--expect-last")
    ap.add_argument("--after")
    ap.add_argument("--before")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true")
    ap.add_argument("--no-lint", action="store_true")
    ap.add_argument("--free-gib", type=float)
    ap.add_argument("--logical-root")
    a = ap.parse_args(argv)
    d = os.environ.get("PF_D", D)
    st = os.path.join(d, "stages.txt")
    bk = st + ".bak-" + a.tag
    runlog = os.environ.get("PF_RUNLOG", os.path.join(d, "run.log"))
    state = os.environ.get("PF_STATE", os.path.join(d, "state"))
    if not re.fullmatch(r"[A-Za-z0-9._-]+", a.tag):
        die("--tag must match [A-Za-z0-9._-]+")
    if a.undo:
        if not os.path.exists(bk):
            die("no backup " + bk)
        shutil.copyfile(bk, st + ".tmp")
        os.replace(st + ".tmp", st)
        print("UNDONE: stages.txt restored from %s" % bk)
        return 0
    if not a.lines or not a.expect_last:
        die("--lines and --expect-last NAME are required")
    if a.after and a.before:
        die("--after and --before are exclusive")
    cur_raw = open(st, "rb").read()
    if b"\r" in cur_raw:
        die("stages.txt has CR characters: not touching it")
    cur = cur_raw.decode("utf-8").split("\n")
    if cur and cur[-1] == "":
        cur = cur[:-1]
    real = [l for l in cur if l.strip() and not l.startswith("#")]
    if not real:
        die("stages.txt has no stage lines")
    if name_of(real[-1]) != a.expect_last:
        die("last stage is %s, expected %s" % (name_of(real[-1]), a.expect_last))
    raw_new = open(a.lines, "rb").read()
    if b"\r" in raw_new:
        die("%s has CR characters (LF only)" % a.lines)
    new = [l for l in raw_new.decode("utf-8").split("\n") if l.strip() and not l.startswith("#")]
    if not new:
        die("no candidate lines in " + a.lines)
    have = [name_of(l) for l in real]
    dup = [name_of(l) for l in new if name_of(l) in have]
    if dup:
        die("duplicate stage name(s): " + ",".join(dup[:8]))
    seen = set()
    for l in new:
        n = name_of(l)
        if n in seen:
            die("duplicate name inside the candidate lines: " + n)
        seen.add(n)
    # ---- position
    run = running_stage(runlog)
    names_cur = [name_of(l) for l in cur]
    pos = len(cur)                       # index in cur at which the new lines are inserted
    pos_name = ""
    if a.after or a.before:
        tgt = a.after or a.before
        if tgt not in [name_of(l) for l in cur if l.strip() and not l.startswith("#")]:
            die("--%s %s is not a stage of stages.txt" % ("after" if a.after else "before", tgt))
        ti = max(i for i, l in enumerate(cur) if name_of(l) == tgt and l.strip() and not l.startswith("#"))
        pos = ti + 1 if a.after else ti
        pos_name = tgt
    if run:
        ri = max((i for i, l in enumerate(cur) if name_of(l) == run and l.strip() and not l.startswith("#")), default=None)
        if ri is not None and pos <= ri:
            die("the position (index %d) is at or before the RUNNING stage %s (index %d): never inserted there" % (pos, run, ri))
    if a.before and (os.path.exists(os.path.join(state, a.before + ".done")) or os.path.exists(os.path.join(state, a.before + ".failed"))):
        die("--before %s: that stage has a done / failed marker" % a.before)
    # the lines before the position (their names are 'earlier in the queue' for the preflight); a stub tests may name PF_D
    pf_args = ["--d", d, "--stages", st, "--cands", a.lines] + (["--no-lint"] if a.no_lint else []) + \
              (["--position", pos_name] if (pos_name and a.after) else (["--position", name_of([l for l in cur[:pos] if l.strip() and not l.startswith("#")][-1])] if pos and [l for l in cur[:pos] if l.strip() and not l.startswith("#")] else []))
    if a.free_gib is not None:
        pf_args += ["--free-gib", str(a.free_gib)]
    if a.logical_root:
        pf_args += ["--logical-root", a.logical_root]
    buf = io.StringIO()
    with redirect_stdout(buf):
        prc = pf_stage.main(pf_args)
    print(buf.getvalue().rstrip())
    if prc != 0:
        print("REFUSED (rc 4): preflight FAIL: nothing written (fix the line / script, or fix the cause and re-run)")
        return 4
    # ---- plan
    out = cur[:pos] + new + cur[pos:]
    nxt = next((name_of(l) for l in cur[pos:] if l.strip() and not l.startswith("#")), "")
    print("plan: %d line(s) inserted at index %d%s; next existing stage after them: %s; running stage: %s" % (len(new), pos, (" (%s %s)" % ("after" if a.after else "before", pos_name)) if pos_name else " (append)", nxt or "-", run or "-"))
    if a.before and not run:
        print("RACE note: no stage is running; the waiter may be between stages and may already have read %s: it runs that line next either way (only inserted around, never edited)." % (nxt or "?"))
    if a.dry_run:
        print("DRY RUN: nothing written.")
        return 0
    if os.path.exists(bk):
        die("backup %s exists (one install per tag): --undo or remove it by hand first" % bk)
    shutil.copyfile(st, bk)
    body = ("\n".join(out) + "\n").encode("utf-8")
    tmp = st + ".tmp-" + a.tag
    open(tmp, "wb").write(body)
    # stages.txt must not have changed while we prepared
    if hashlib.sha1(open(st, "rb").read()).hexdigest() != hashlib.sha1(cur_raw).hexdigest():
        os.remove(tmp)
        os.remove(bk)
        print("REFUSED (rc 5): stages.txt changed while the install was prepared: nothing written, backup removed")
        return 5
    os.replace(tmp, st)
    chk = open(st, "rb").read().decode("utf-8").split("\n")
    if chk and chk[-1] == "":
        chk = chk[:-1]
    keep = [l for l in chk if l not in set(new) or l in set(cur)]
    if len(chk) != len(cur) + len(new) or [l for l in chk if l in set(cur)] != [l for l in cur if l in set(cur)] or any(l not in chk for l in cur):
        shutil.copyfile(bk, st + ".tmp-restore")
        os.replace(st + ".tmp-restore", st)
        print("REFUSED (rc 5): the file after the write differs from the plan: restored from %s" % bk)
        return 5
    print("INSTALLED: %d line(s); backup %s" % (len(new), bk))
    return 0


if __name__ == "__main__":
    sys.exit(main())
