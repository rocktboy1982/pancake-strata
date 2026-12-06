#!/usr/bin/env python3
"""install_failfast.py - installs the FAIL-FAST package into the live nb102 tooling.  Runs ON the box (python3 stdlib), by the owner.  PC-written 2026-12-05, NOT RUN on the box.
Starts no engine, touches no GPU, no process, no result, never stages.txt.

    python3 install_failfast.py --expect-last NAME --dry-run        # plan + all checks, writes NOTHING (do this first)
    python3 install_failfast.py --expect-last NAME                  # install
    python3 install_failfast.py --undo                              # put the two replaced files back from their backups (new files stay, they are inert without the new rd_run.sh)

WHAT IT DOES (staged files sit beside this script: scp them first, see README-failfast.txt):
  NEW files (refused if a different file already sits there):   $D/nb102/rd_watch.py      $D/nb102/shim102/sitecustomize.py      $D/pf/pf_estimate.py      $D/pf/q20_order_lint.py
  REPLACED files (live sha256 must equal the sha256 the staged copy was built on, MEASURED 2026-12-05 23:20; any other = refuse, diff first):
        $D/nb102/rd_patch.py   (backup rd_patch.py.bak-TAG)       swapped FIRST: the new rd_patch also works under the old rd_run.sh
        $D/nb102/rd_run.sh     (backup rd_run.sh.bak-TAG)         swapped LAST:  it needs rd_watch.py, shim102 and the new rd_patch.py to be in place
  Each swap = copy to LIVE.tmp-TAG (mode of the live file), compile / sh -n check, os.replace (atomic: a running sh keeps its old inode); on any error everything already done is rolled back.
REFUSES (rc 2) when a stage is running: the last START of run.log without END / FAIL / interrupted line, OR a process whose command line names rd_run.sh or rd_watch.py (read from /proc), OR the last real stage
of stages.txt is not --expect-last, OR a backup of this --tag exists (one install per tag, never overwritten).  There is deliberately NO flag that allows installing while a stage runs.
TAG default ff1.  Overrides for the stub tests: --d DIR --runlog F --stages-file F --proc DIR.
Exit: 0 ok | 2 refused | 5 verification failed (rolled back).
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_D = "/home/dan/clone-of-d/pancake-box/leads-test"
# (live rel path, staged name beside this script, sha256 of the LIVE file the staged copy was built on (MEASURED on the box 2026-12-05 23:20), kind)
REPLACE = [
    ("nb102/rd_patch.py", "rd_patch.py.new", "14fbfb2d4b34e120038df40b060101f37a2dfd7d36328227f808685524ae2d65", "py"),
    ("nb102/rd_run.sh", "rd_run.sh.new", "f4ebac586fa33554576fd00bcea11e7581c4670ff32a1f58fbb7bae18df75c42", "sh"),
]
NEW = [
    ("nb102/rd_watch.py", "rd_watch.py", "py"),
    ("nb102/shim102/sitecustomize.py", "shim102/sitecustomize.py", "py"),
    ("pf/pf_estimate.py", "pf_estimate.py", "py"),
    ("pf/q20_order_lint.py", "q20_order_lint.py", "py"),
]
MARKERS = {"rd_run.sh.new": ["rd_watch.py", "--out-env", "shim102", "rd_abort"], "rd_patch.py.new": ["class EnvRule", "--out-env"], "rd_watch.py": ["def judge_line", "RD_WATCH_TOKEN"],
           "shim102/sitecustomize.py": ["RD102_SHIM"], "pf_estimate.py": ["def fit"], "q20_order_lint.py": ["def classify"]}


class Refuse(Exception):
    def __init__(self, rc, msg):
        super().__init__(msg)
        self.rc, self.msg = rc, msg


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def running_stage(runlog):
    """name of the stage whose last START has no END / FAIL / interrupted line after it, else ''"""
    if not os.path.exists(runlog):
        return ""
    st, last = {}, ""
    for l in open(runlog, encoding="utf-8", errors="replace"):
        m = re.match(r"^\S+ \S+ (START|END|FAIL) (\S+)", l)
        if m:
            st[m.group(2)] = m.group(1)
            if m.group(1) == "START":
                last = m.group(2)
            continue
        m = re.match(r"^\S+ \S+ (\S+) interrupted, will retry", l)
        if m:
            st[m.group(1)] = "INT"
    return last if st.get(last) == "START" else ""


def live_processes(proc):
    """pids whose command line names rd_run.sh or rd_watch.py (exact substring of /proc/PID/cmdline), never this process"""
    out = []
    try:
        names = os.listdir(proc)
    except OSError:
        return out
    for n in names:
        if not n.isdigit() or int(n) == os.getpid():
            continue
        try:
            c = open("%s/%s/cmdline" % (proc, n), "rb").read().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "rd_run.sh" in c or "rd_watch.py" in c:
            out.append((int(n), c[:100]))
    return out


def last_stage(stages):
    last = ""
    for l in open(stages, encoding="utf-8").read().split("\n"):
        if l.strip() and not l.startswith("#"):
            last = l.split("|", 1)[0]
    return last


def check_syntax(path, kind):
    if kind == "py":
        compile(open(path, encoding="utf-8").read(), path, "exec")
    else:
        r = subprocess.run(["sh", "-n", path], capture_output=True, text=True)
        if r.returncode != 0:
            raise Refuse(2, "sh -n %s: %s" % (path, r.stderr.strip()[:200]))


def stage_check(name, kind):
    p = os.path.join(HERE, name)
    if not os.path.isfile(p):
        raise Refuse(2, "staged file %s missing (scp it first)" % p)
    raw = open(p, "rb").read()
    if b"\r" in raw:
        raise Refuse(2, "CR characters in %s (files for the box must be LF)" % p)
    try:
        check_syntax(p, kind)
    except SyntaxError as e:
        raise Refuse(2, "python syntax %s:%s" % (p, e.lineno))
    for m in MARKERS.get(name, []):
        if m.encode() not in raw:
            raise Refuse(2, "%s does not contain %r: not the failfast version" % (name, m))
    return p


def swap_in(src, dst, tag, kind, done):
    tmp = dst + ".tmp-" + tag
    shutil.copyfile(src, tmp)
    if os.path.exists(dst):
        shutil.copymode(dst, tmp)
    else:
        os.chmod(tmp, 0o755 if kind == "sh" else 0o644)
    check_syntax(tmp, kind)
    os.replace(tmp, dst)


def do_install(a, d):
    runlog = a.runlog or os.path.join(d, "run.log")
    stages = a.stages_file or os.path.join(d, "stages.txt")
    run = running_stage(runlog)
    if run:
        raise Refuse(2, "stage %s is running (run.log): install between stages, not during one" % run)
    lp = live_processes(a.proc)
    if lp:
        raise Refuse(2, "process(es) of a stage are alive (rd_run.sh / rd_watch.py in the command line): %s" % lp)
    if not a.expect_last:
        raise Refuse(2, "--expect-last NAME is required")
    ll = last_stage(stages)
    if ll != a.expect_last:
        raise Refuse(2, "last stage of stages.txt is %s, expected %s" % (ll, a.expect_last))
    plan = []
    for rel, staged, want, kind in REPLACE:
        src, dst = stage_check(staged, kind), os.path.join(d, rel)
        if not os.path.isfile(dst):
            raise Refuse(2, "live file %s missing" % dst)
        cur = sha(dst)
        if cur == sha(src):
            print("FILE  %-22s already the failfast copy (skip)" % rel)
            continue
        if cur != want:
            raise Refuse(2, "live %s differs from the file the staged copy was built on (sha256 %s.. expected %s..): diff it, rebase the staged copy, update the table" % (rel, cur[:12], want[:12]))
        bk = dst + ".bak-" + a.tag
        if os.path.exists(bk):
            raise Refuse(2, "backup %s exists (one install per tag, never overwritten): use another --tag or --undo" % bk)
        plan.append(("replace", rel, src, dst, kind, bk))
    for rel, staged, kind in NEW:
        src, dst = stage_check(staged, kind), os.path.join(d, rel)
        if os.path.exists(dst):
            if sha(dst) == sha(src):
                print("FILE  %-34s already there, identical (skip)" % rel)
                continue
            raise Refuse(2, "%s exists and differs from the staged copy: refusing to overwrite a new-file target (move it aside yourself)" % dst)
        plan.append(("new", rel, src, dst, kind, None))
    if not plan:
        raise Refuse(2, "nothing to do")
    # order: new files first (they are inert), then rd_patch.py, then rd_run.sh last
    plan.sort(key=lambda p: (0 if p[0] == "new" else 1 if p[1].endswith("rd_patch.py") else 2))
    for kind_, rel, src, dst, k, bk in plan:
        print("PLAN  %-8s %-34s %s" % (kind_, rel, ("backup " + os.path.basename(bk)) if bk else "new file"))
    if a.dry_run:
        print("DRY RUN: nothing written (staged files compile / sh -n, markers present, live sha256 as expected, no stage running, last stage = %s)." % ll)
        return 0
    done = []
    try:
        for kind_, rel, src, dst, k, bk in plan:
            if kind_ == "replace":
                shutil.copy2(dst, bk)
                done.append(("replace", dst, bk))
            else:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                done.append(("new", dst, None))
            swap_in(src, dst, a.tag, k, done)
            print("DONE  %-8s %s" % (kind_, rel))
        for kind_, rel, src, dst, k, bk in plan:
            if sha(dst) != sha(src):
                raise Refuse(5, "verification failed: %s differs from the staged copy" % dst)
        # last look: nothing started in the meantime
        run2 = running_stage(runlog)
        print("INSTALLED %d file(s); stage running now: %s" % (len(plan), run2 or "none"))
        return 0
    except Refuse as e:
        rollback(done)
        raise
    except Exception as e:
        rollback(done)
        raise Refuse(5, "error %r: rolled back" % (e,))


def rollback(done):
    for kind_, dst, bk in reversed(done):
        try:
            if kind_ == "replace" and bk and os.path.exists(bk):
                shutil.copy2(bk, dst + ".tmp-rb")
                os.replace(dst + ".tmp-rb", dst)
                os.remove(bk)
                print("ROLLBACK %s" % dst)
            elif kind_ == "new" and os.path.exists(dst):
                os.replace(dst, dst + ".rolledback")
                print("ROLLBACK %s (kept as .rolledback)" % dst)
        except OSError as e:
            print("ROLLBACK FAILED %s: %r" % (dst, e))


def do_undo(a, d):
    runlog = a.runlog or os.path.join(d, "run.log")
    run = running_stage(runlog)
    if run:
        raise Refuse(2, "stage %s is running: undo between stages" % run)
    if live_processes(a.proc):
        raise Refuse(2, "process(es) of a stage are alive")
    did = 0
    for rel, staged, want, kind in reversed(REPLACE):          # rd_run.sh first, then rd_patch.py
        dst = os.path.join(d, rel)
        bk = dst + ".bak-" + a.tag
        if not os.path.exists(bk):
            print("FILE  %-22s no backup %s: nothing to restore" % (rel, os.path.basename(bk)))
            continue
        src = os.path.join(HERE, staged)
        if os.path.isfile(src) and sha(dst) != sha(src):
            raise Refuse(2, "live %s is not the failfast copy any more (someone changed it): restore by hand from %s" % (rel, bk))
        if a.dry_run:
            print("DRY   would restore %s from %s" % (rel, os.path.basename(bk)))
            continue
        shutil.copy2(bk, dst + ".tmp-rb")
        os.replace(dst + ".tmp-rb", dst)
        os.remove(bk)
        print("UNDONE %s restored from backup (sha256 %s)" % (rel, sha(dst)[:12]))
        did += 1
    print("The new files (rd_watch.py, shim102/, pf_estimate.py, q20_order_lint.py) stay: inert under the old rd_run.sh.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expect-last")
    ap.add_argument("--tag", default="ff1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true")
    ap.add_argument("--d")
    ap.add_argument("--runlog")
    ap.add_argument("--stages-file")
    ap.add_argument("--proc", default="/proc")
    a = ap.parse_args(argv)
    d = (a.d or DEFAULT_D).rstrip("/")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", a.tag):
        print("REFUSED: --tag must match [A-Za-z0-9._-]+")
        return 2
    try:
        return do_undo(a, d) if a.undo else do_install(a, d)
    except Refuse as e:
        print("REFUSED (rc %d): %s" % (e.rc, e.msg))
        return e.rc


if __name__ == "__main__":
    sys.exit(main())
