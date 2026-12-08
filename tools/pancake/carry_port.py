#!/usr/bin/env python3
"""carry_port.py: carry our delivered tree onto a newer upstream release (stdlib only).

First cut of the 'carry package' tool (LEADS.md register U, U2 / U4). It derives the
file lists from git and stores no patches. Three passes, run from the working tree of
the target (a worktree created with `git worktree add <dir> -b <branch> <upstream-tag>`):

  ADD     every path we ADDED vs BASE that the target does not have: copy our blob wholesale.
          If the target has the path with different content: COLLISION (never overwritten).
  SWAP    every path we MODIFIED vs BASE where the target blob equals the BASE blob
          (upstream did not touch it): copy our blob wholesale (safe by hash equality).
  MERGE   the other modified paths: 3-way `git merge-file` (base = BASE blob, ours = our
          blob, theirs = target blob). Clean merges are written; conflicts are written WITH
          markers and listed (never commit them). Binary files with a real divergence are
          listed as BINARY and the target's file is kept.
  DELETE  a path we deleted vs BASE: removed only if the target blob equals the BASE blob.

Refs: --base is the upstream tag our tree was built on (e.g. v0.2.27), --ours is our
delivered ref, --target is the new upstream ref (default: the tag named by --target-ref,
NOT HEAD, so reruns after commits still see the pristine upstream blobs).

Idempotent: a path whose working-tree content already equals the wanted result is
reported 'already'; a MERGE path whose working file no longer equals the target blob
(already merged or hand-resolved) is left alone ('touched') unless --force-merge.
--dry-run writes nothing. The JSON report lists every decision.

Example:
  python tools/pancake/carry_port.py --base v0.2.27 --ours fe61777d9 --target v0.2.29 \
      --report carry-report.json [--dry-run] [--passes add,swap,merge,delete] [--stage]
Exit code: 0 clean, 2 when conflicts / collisions / binary divergences remain.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile

MARK = (b"<<<<<<< ", b"=======", b">>>>>>> ")


def git(repo, *args, check=True, input=None):
    r = subprocess.run(["git", "-C", repo, *args], input=input, capture_output=True)
    if check and r.returncode != 0:
        sys.exit("git %s failed: %s" % (" ".join(args)[:200], r.stderr.decode("utf-8", "replace")[:2000]))
    return r


def ls_tree(repo, ref):
    """{path: (mode, sha)} for every blob of ref."""
    out = git(repo, "ls-tree", "-r", "-z", "--full-tree", ref).stdout
    res = {}
    for ent in out.split(b"\0"):
        if not ent:
            continue
        meta, path = ent.split(b"\t", 1)
        mode, typ, sha = meta.decode().split()
        if typ == "blob":
            res[path.decode("utf-8", "surrogateescape")] = (mode, sha)
    return res


class Blobs:
    """One persistent `git cat-file --batch` process."""

    def __init__(self, repo):
        self.p = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def get(self, sha):
        self.p.stdin.write(sha.encode() + b"\n")
        self.p.stdin.flush()
        head = self.p.stdout.readline().split()
        if len(head) < 3:
            raise RuntimeError("blob %s missing: %r" % (sha, head))
        data = self.p.stdout.read(int(head[2]))
        self.p.stdout.read(1)
        return data

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def area(path):
    parts = path.split("/")
    return "/".join(parts[:2]) if len(parts) > 2 else parts[0]


def is_binary(b):
    return b"\0" in b[:8000]


def same(a, b):
    """Byte equality that ignores CRLF vs LF (core.autocrlf checkouts on Windows)."""
    if a is None or b is None:
        return a is b
    crlf, lf = bytes([13, 10]), bytes([10])
    return a == b or a.replace(crlf, lf) == b.replace(crlf, lf)


def has_markers(b):
    return any(m in b for m in (b"\n<<<<<<< ", b"\n>>>>>>> ")) or b.startswith(b"<<<<<<< ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".", help="working tree of the target (default .)")
    ap.add_argument("--base", required=True, help="upstream ref our tree was built on")
    ap.add_argument("--ours", required=True, help="our delivered ref")
    ap.add_argument("--target", required=True, help="new upstream ref (pristine, not HEAD)")
    ap.add_argument("--passes", default="add,swap,merge,delete")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-merge", action="store_true", help="re-merge paths already touched")
    ap.add_argument("--stage", action="store_true", help="git add the paths written by each pass")
    ap.add_argument("--report", default="", help="JSON report path")
    ap.add_argument("--exclude", action="append", default=[],
                    help="path prefix taken from the target (theirs) without any pass; repeatable "
                         "(e.g. .github/workflows: plumbing, upstream's copy wins)")
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    passes = set(a.passes.split(","))

    base, ours, tgt = ls_tree(repo, a.base), ls_tree(repo, a.ours), ls_tree(repo, a.target)
    excl = tuple(a.exclude)
    taken = sorted(p for p in set(ours) | set(base) if excl and p.startswith(excl))
    for d in (base, ours):
        for p in taken:
            d.pop(p, None)
    added = sorted(p for p in ours if p not in base)
    deleted = sorted(p for p in base if p not in ours)
    modified = sorted(p for p in ours if p in base and ours[p][1] != base[p][1])
    modeonly = sorted(p for p in ours if p in base and ours[p][1] == base[p][1] and ours[p][0] != base[p][0])

    blobs = Blobs(repo)
    rows = []          # (pass, path, status)
    detail = {}
    written = collections.defaultdict(list)

    def wt(p):
        return os.path.join(repo, *p.split("/"))

    def read_wt(p):
        try:
            with open(wt(p), "rb") as f:
                return f.read()
        except OSError:
            return None

    def write_wt(p, data):
        if a.dry_run:
            return
        fp = wt(p)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        with open(fp, "wb") as f:
            f.write(data)

    def rec(ps, p, st, note=""):
        rows.append((ps, p, st))
        if note:
            detail[p] = note

    skipped_kinds = lambda p: ours.get(p, base.get(p, ("", "")))[0] in ("120000", "160000")

    # ---- ADD
    if "add" in passes:
        for p in added:
            if skipped_kinds(p):
                rec("add", p, "SKIPPED-SYMLINK"); continue
            if p in tgt:
                if tgt[p][1] == ours[p][1]:
                    rec("add", p, "same-in-target")
                else:
                    rec("add", p, "COLLISION", "target has a different blob; not overwritten")
                continue
            cur = read_wt(p)
            data = blobs.get(ours[p][1])
            if same(cur, data):
                rec("add", p, "already"); continue
            if cur is not None:
                rec("add", p, "COLLISION", "working file exists with other content; not overwritten"); continue
            write_wt(p, data); written["add"].append(p); rec("add", p, "added")

    # ---- SWAP / MERGE
    for p in modified:
        if skipped_kinds(p):
            rec("swap", p, "SKIPPED-SYMLINK"); continue
        if p not in tgt:
            if "merge" in passes:
                rec("merge", p, "TARGET-DELETED", "upstream removed a path we modified; decide by hand")
            continue
        if tgt[p][1] == base[p][1]:
            if "swap" not in passes:
                continue
            data = blobs.get(ours[p][1])
            if same(read_wt(p), data):
                rec("swap", p, "already"); continue
            write_wt(p, data); written["swap"].append(p); rec("swap", p, "swapped")
            continue
        if "merge" not in passes:
            continue
        if tgt[p][1] == ours[p][1]:
            rec("merge", p, "same-in-target"); continue
        b, o, t = blobs.get(base[p][1]), blobs.get(ours[p][1]), blobs.get(tgt[p][1])
        cur = read_wt(p)
        if cur is not None and not same(cur, t) and not a.force_merge:
            rec("merge", p, "touched", "working file differs from the target blob (merged or hand-resolved); left alone")
            continue
        if is_binary(b) or is_binary(o) or is_binary(t):
            rec("merge", p, "BINARY", "both sides changed a binary file; target kept"); continue
        with tempfile.TemporaryDirectory() as td:
            fo, fb, ft = (os.path.join(td, n) for n in ("ours", "base", "theirs"))
            for fn, d in ((fo, o), (fb, b), (ft, t)):
                with open(fn, "wb") as f:
                    f.write(d)
            r = subprocess.run(["git", "merge-file", "-p", "-L", "ours", "-L", "base", "-L", "theirs", fo, fb, ft],
                               capture_output=True)
        if r.returncode < 0 or r.returncode > 127:
            rec("merge", p, "ERROR", r.stderr.decode("utf-8", "replace")[:200]); continue
        write_wt(p, r.stdout); written["merge"].append(p)
        if r.returncode == 0:
            rec("merge", p, "merged-clean")
        else:
            rec("merge", p, "CONFLICT", "%d conflict hunk(s), markers in the working tree" % r.returncode)

    # ---- DELETE
    if "delete" in passes:
        for p in deleted:
            if p not in tgt:
                rec("delete", p, "already-gone"); continue
            if tgt[p][1] != base[p][1]:
                rec("delete", p, "DELETE-KEPT", "upstream changed a path we deleted; kept"); continue
            if not a.dry_run and os.path.exists(wt(p)):
                os.remove(wt(p))
            written["delete"].append(p); rec("delete", p, "deleted")

    blobs.close()
    if a.stage and not a.dry_run:
        ok = ("added", "swapped", "merged-clean", "deleted", "already")
        lst = [p for ps, p, st in rows if st in ok and ps in passes]
        for i in range(0, len(lst), 200):
            git(repo, "-c", "core.autocrlf=false", "add", "-A", "-f", "--", *lst[i:i + 200])

    # ---- summary
    cnt = collections.Counter((ps, st) for ps, _, st in rows)
    print("base=%s ours=%s target=%s%s" % (a.base, a.ours, a.target, "  [DRY RUN]" if a.dry_run else ""))
    if taken:
        print("excluded (theirs kept, %d paths) under: %s" % (len(taken), ", ".join(excl)))
    print("ours vs base: %d added, %d modified (%d mode-only), %d deleted"
          % (len(added), len(modified), len(modeonly), len(deleted)))
    print("\n%-8s %-18s %6s" % ("pass", "status", "count"))
    for (ps, st), n in sorted(cnt.items()):
        print("%-8s %-18s %6d" % (ps, st, n))
    ar = collections.defaultdict(collections.Counter)
    for ps, p, st in rows:
        ar[area(p)][ps + ":" + st] += 1
    print("\nper area (pass:status count):")
    for k in sorted(ar):
        print("  %-28s %s" % (k, " ".join("%s=%d" % kv for kv in sorted(ar[k].items()))))
    bad = [(ps, p, st) for ps, p, st in rows
           if st in ("COLLISION", "CONFLICT", "BINARY", "ERROR", "TARGET-DELETED", "DELETE-KEPT")]
    print("\nneeds attention (%d):" % len(bad))
    for ps, p, st in bad:
        print("  %-8s %-15s %s  %s" % (ps, st, p, detail.get(p, "")))
    if a.report:
        rep = {"base": a.base, "ours": a.ours, "target": a.target, "dry_run": a.dry_run,
               "excluded_prefixes": list(excl), "excluded_paths": taken,
               "totals": {"added": len(added), "modified": len(modified), "modeonly": len(modeonly),
                          "deleted": len(deleted)},
               "counts": {"%s:%s" % k: v for k, v in sorted(cnt.items())},
               "per_area": {k: dict(v) for k, v in sorted(ar.items())},
               "attention": [{"pass": ps, "path": p, "status": st, "note": detail.get(p, "")} for ps, p, st in bad],
               "rows": [{"pass": ps, "path": p, "status": st} for ps, p, st in rows]}
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        print("\nreport: " + a.report)
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
