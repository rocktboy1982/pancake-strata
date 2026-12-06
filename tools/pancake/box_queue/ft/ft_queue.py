#!/usr/bin/env python3
"""ft_queue.py - installs the FLAG-TUNING stages into the box queue stages.txt.  PC-written 2026-12-05, NOT RUN.  It edits the queue FILE only: it never starts, stops or touches a stage, a process or the GPU.
  python3 ft_queue.py --expect-last NAME [--dry-run] [--groups iq2,iq3,q36,stack] [--skip a,b] [--stages PATH] [--ink-before nbink-park]
  python3 ft_queue.py --undo [--stages PATH]
  python3 ft_queue.py --list-groups
--expect-last is REQUIRED: the name of the LAST stage line of stages.txt as the caller read it (the new block is appended after the REAL last line; a different last line = refuse, rc 2, nothing written).
Safety: backup stages.txt.bak-ft (refused when it already exists: one install at a time; --undo removes the install and the backup), atomic replace (tmp + rename), line endings LF only, every stage line is linted for the waiter's
gate words (abtest, strata, ctest, ninja, cmake, clang, bench-, quality_gate, server.py, force_check, replay_turns, build.sh, smoke.py), every file a new stage needs must exist (checked on the box: run it there), no name clash with an
existing stage, a stage whose predecessor-in-the-plan is absent only warns.  The RUNNING stage and every earlier line stay byte-identical (verified after the write; restored at once on any mismatch).
Groups (default iq2,iq3,q36,stack; each = the order the owner asked: IQ2_XS first, IQ3_S winners, Qwen3.6, then the combine step; ink and q4 are separate and explicit):
  iq2   nbft-iq2-d1 -p1 -p2 -p3 -l1                 IQ2_XS screens (5 slices, <= 45 min each)
  iq3   nbft-iq3gen (no GPU), nbft-iq3-w            IQ3_S: winners only (skipped by itself when there is no winner)
  q36   nbft-q36-d1 -p1 (Q4_K_XL), nbft-q36o-d1 -p1 (Ornith, winners only)
  stack nbft-stackgen-S, nbft-stack-S, nbft-profile-S for S = iq2xs, iq3s, q36q4        the combine / interaction check and the profile (each skips itself without 2 winners)
  ink   nbft-ink-p1, nbft-ink-d1    inserted BEFORE the stage named by --ink-before (default nbink-park: the Inkling window of the new-base queue); refused when that stage is not in stages.txt or already has a marker
  q4    nbft-q4-d1 -p1 -p2          Qwen4: only after the q4 package stages (q4dl q4make q4proof q4base) are in stages.txt; the stage refuses itself while q4proof.rc is not 0
"""
import argparse, hashlib, os, re, sys, time

D = os.environ.get("FT_D", "/home/dan/clone-of-d/pancake-box/leads-test")
GATE = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py"]
RD = "sh %s/nb102/rd_run.sh build-dev27-102" % D
RDP = "sh %s/nb102/rd_run.sh build-dev27-102" % D


def fline(name, q, cmd):
    return "%s|%d|%s" % (name, q, cmd)


def rd_stage(slice_id, label=None, nine=False):
    return fline("nbft-" + slice_id, 5, "RD_STAGE=nbft-%s RD_LABEL=%s %s sh %s/ft/ft_run.sh %s" % (slice_id, label or "ft-" + slice_id, RD, D, slice_id))


GROUPS = {
    "iq2": [rd_stage(s) for s in ("iq2-d1", "iq2-p1", "iq2-p2", "iq2-p3", "iq2-l1")],
    "iq3": [fline("nbft-iq3gen", 1, "FT_LOSSY=1 sh %s/ft/ft_stack.sh iq3gen" % D), rd_stage("iq3-w")],
    "q36": [rd_stage("q36-d1"), rd_stage("q36-p1"), rd_stage("q36o-d1"), rd_stage("q36o-p1")],
    "stack": [],
    "ink": [fline("nbft-ink-p1", 5, "RD_STAGE=nbft-ink-p1 RD_LABEL=ft-ink-p1 %s sh %s/ft/ft_ink_run.sh ink-p1" % (RDP, D)),
            fline("nbft-ink-d1", 5, "RD_STAGE=nbft-ink-d1 RD_LABEL=ft-ink-d1 %s sh %s/ft/ft_ink_run.sh ink-d1" % (RDP, D))],
    "q4": [fline("nbft-q4-" + s, 5, "sh %s/ft/ft_run.sh q4-%s" % (D, s)) for s in ("d1", "p1", "p2")],
}
for S in ("iq2xs", "iq3s", "q36q4"):
    GROUPS["stack"] += [fline("nbft-stackgen-" + S, 1, "FT_LOSSY=1 sh %s/ft/ft_stack.sh stackgen %s" % (D, S)), rd_stage("stack-" + S), fline("nbft-profile-" + S, 1, "sh %s/ft/ft_stack.sh profile %s" % (D, S))]
FILES = {"iq2": ["ft/ft_run.sh", "ft/ft_gen_specs.py", "ft/ft_plan.py", "ft/ft_sum.py", "ft/ft_envsample.sh", "nb102/rd_run.sh", "nb/nb_common.sh"],
         "iq3": ["ft/ft_stack.sh", "ft/ft_stack.py", "ft/ft_run.sh", "ft/ft_plan.py", "nb102/rd_run.sh"], "q36": ["ft/ft_run.sh", "ft/ft_gen_specs.py", "nb102/rd_run.sh"],
         "stack": ["ft/ft_stack.sh", "ft/ft_stack.py", "ft/ft_run.sh", "nb102/rd_run.sh"], "ink": ["ft/ft_ink_run.sh", "ft/ft_gen_specs.py", "nb102/rd_run.sh"], "q4": ["ft/ft_run.sh", "ft/ft_gen_specs.py", "q4/q4_proof.sh"]}
DEFAULT = ["iq2", "iq3", "q36", "stack"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--expect-last"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--undo", action="store_true"); ap.add_argument("--list-groups", action="store_true")
ap.add_argument("--groups", default=",".join(DEFAULT)); ap.add_argument("--skip", default=""); ap.add_argument("--stages", default=os.path.join(D, "stages.txt")); ap.add_argument("--ink-before", default="nbink-park")
ap.add_argument("--no-file-check", action="store_true", help="stub tests only")
a = ap.parse_args()
if a.list_groups:
    for g, ls in GROUPS.items():
        print("[%s]" % g)
        for l in ls:
            print("  " + l)
    sys.exit(0)
ST = a.stages; BAK = ST + ".bak-ft"; SHA = ST + ".ft-sha"


def read(p):
    return open(p, "rb").read()


def lines_of(b):
    t = b.decode("utf-8")
    return t.split("\n")


def real_last(ls):
    for l in reversed(ls):
        if l.strip() and not l.lstrip().startswith("#"):
            return l.split("|", 1)[0]
    return None


def die(msg, rc=2):
    print("ft_queue: REFUSED: " + msg)
    sys.exit(rc)


if a.undo:
    if not os.path.exists(BAK):
        die("no backup %s (nothing installed by this script)" % BAK)
    want = open(SHA).read().strip() if os.path.exists(SHA) else ""
    have = hashlib.sha256(read(ST)).hexdigest()
    if want and want != have:
        die("stages.txt changed after the install (sha mismatch): a later append exists; undo by hand from %s (nothing written)" % BAK)
    tmp = ST + ".ft-tmp"
    open(tmp, "wb").write(read(BAK))
    os.replace(tmp, ST)
    os.remove(BAK)
    if os.path.exists(SHA):
        os.remove(SHA)
    print("ft_queue: undone: %s restored byte-identical from the backup (backup removed)" % ST)
    sys.exit(0)
if not a.expect_last:
    die("--expect-last NAME is REQUIRED (the name of the last stage line of stages.txt as you read it)")
if not os.path.exists(ST):
    die("no %s" % ST)
if os.path.exists(BAK):
    die("%s exists: a previous install is still in place (run --undo first)" % BAK)
raw = read(ST)
if b"\r" in raw:
    die("stages.txt contains CR characters (CRLF broke the waiter before): fix the file first")
ls = lines_of(raw)
last = real_last(ls)
if last != a.expect_last:
    die("the real last stage is '%s', not '%s' (the queue moved: re-read it)" % (last, a.expect_last))
groups = [g for g in a.groups.split(",") if g]
bad = [g for g in groups if g not in GROUPS]
if bad:
    die("unknown group(s) %s" % bad)
skip = set(x for x in a.skip.split(",") if x)
names_have = {l.split("|", 1)[0] for l in ls if l.strip() and not l.lstrip().startswith("#")}
new_tail, ink_lines, warns = [], [], []
for g in groups:
    if g == "q4":
        miss = [n for n in ("q4proof", "q4base", "q4make") if n not in names_have]
        if miss:
            die("group q4: the q4 package stages %s are not in stages.txt (install the q4 queue first: the Qwen4 slices need the pack, the q4_lite build and the MTP proof)" % miss)
    for l in GROUPS[g]:
        nm = l.split("|", 1)[0]
        if nm in skip:
            continue
        if nm in names_have:
            die("stage name %s is already in stages.txt (no clash allowed)" % nm)
        for w in GATE:
            if w in l:
                die("gate word '%s' in stage line %s: %s" % (w, nm, l))
        if not re.match(r"^[A-Za-z0-9._-]+\|\d+\|[^|]+$", l):
            die("stage line shape: %s" % l)
        (ink_lines if g == "ink" else new_tail).append(l)
    if not a.no_file_check:
        for f in FILES.get(g, []):
            if not os.path.exists(os.path.join(D, f)):
                die("group %s needs %s (place the package first: README-ft.txt)" % (g, os.path.join(D, f)))
out_ls = list(ls)
while out_ls and out_ls[-1] == "":
    out_ls.pop()
if ink_lines:
    idx = next((i for i, l in enumerate(out_ls) if l.split("|", 1)[0] == a.ink_before), None)
    mark = os.path.join(os.path.dirname(ST), "state", a.ink_before + ".done")
    if idx is None:
        die("group ink: stage %s is not in stages.txt (the Inkling window of the new-base queue: nbq.py --groups ink first)" % a.ink_before)
    if os.path.exists(mark):
        die("group ink: stage %s already has a .done marker: the Inkling pack is parked again, the ink slices would run on a parked pack" % a.ink_before)
    out_ls[idx:idx] = ink_lines
out_ls += new_tail
new = ("\n".join(out_ls) + "\n").encode("utf-8")
# verification: every old line is still there, in order, unchanged
old_nn = [l for l in ls if l != ""]
it = iter(l for l in out_ls if l != "")
ok = all(any(o == n for n in it) for o in old_nn)
if not ok:
    die("internal check: an old line would change or move (nothing written)")
print("ft_queue: %d new stage line(s): %d appended after '%s'%s" % (len(new_tail) + len(ink_lines), len(new_tail), a.expect_last, ", %d inserted before %s" % (len(ink_lines), a.ink_before) if ink_lines else ""))
for l in ink_lines + new_tail:
    print("  +", l)
if a.dry_run:
    print("ft_queue: --dry-run: nothing written (backup would be %s)" % BAK)
    sys.exit(0)
open(BAK, "wb").write(raw)
tmp = ST + ".ft-tmp"
open(tmp, "wb").write(new)
os.replace(tmp, ST)
chk = read(ST)
if hashlib.sha256(chk).hexdigest() != hashlib.sha256(new).hexdigest() or not all(o in lines_of(chk) for o in old_nn):
    open(tmp, "wb").write(raw)
    os.replace(tmp, ST)
    os.remove(BAK)
    die("verification after the write failed: stages.txt restored from the backup")
open(SHA, "w").write(hashlib.sha256(chk).hexdigest() + "\n")
print("ft_queue: installed. backup %s ; undo: python3 %s --undo" % (BAK, os.path.basename(sys.argv[0])))
