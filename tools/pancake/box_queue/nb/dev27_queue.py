#!/usr/bin/env python3
"""dev27_queue.py - second install for the dev-v0227 stages (nbq.py refuses a second run).  Reads nb/dev27_lines.txt (name|quiet|command, taken from the nbq dry-run).
  --expect-last NAME (REQUIRED)  --dry-run  --undo
Inserts the 5 early stages (builds + no-regression trio) right AFTER the line 'nbmake-pos27-102' and appends the rest after the real last line.
Backup stages.txt.bak-dev27 (never overwritten), atomic replace, no running line touched, no duplicate names, gate-word lint, referenced files must exist."""
import os, re, sys, shutil
D = os.environ.get("NB_D", "/home/dan/clone-of-d/pancake-box/leads-test")
ST = os.path.join(D, "stages.txt"); BK = ST + ".bak-dev27"; SRC = os.path.join(D, "nb", "dev27_lines.txt")
EARLY = ["nbmake-dev27", "nbmake-dev27-102", "nbink-dev27", "nbtrio-iq2xs", "nbtrio-iq3s"]
ANCHOR = "nbmake-pos27-102"
GATE = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate"]
a = sys.argv[1:]
def opt(n): return n in a
def val(n):
    return a[a.index(n) + 1] if n in a and a.index(n) + 1 < len(a) else None
def die(m, rc=2): print("REFUSED:", m); sys.exit(rc)
if opt("--undo"):
    if not os.path.exists(BK): die("no backup " + BK)
    shutil.copyfile(BK, ST + ".tmp"); os.replace(ST + ".tmp", ST); print("UNDONE: stages.txt restored from", BK); sys.exit(0)
last = val("--expect-last")
if not last: die("--expect-last NAME is required")
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
real = [l for l in cur if l.strip() and not l.startswith("#")]
if real[-1].split("|")[0] != last: die("last stage is %s, expected %s" % (real[-1].split("|")[0], last))
new = [l.rstrip("\n") for l in open(SRC, encoding="utf-8") if l.strip()]
have = set(l.split("|")[0] for l in real)
bad = []
for l in new:
    n = l.split("|")[0]
    if n in have: bad.append("duplicate " + n)
    for g in GATE:
        if g in l: bad.append("%s: gate word %s" % (n, g))
    for p in re.findall(r"(/home/dan/clone-of-d/pancake-box/leads-test/[A-Za-z0-9_./-]+\.(?:sh|py|json|bundle|head))", l):
        if not os.path.exists(p): bad.append("%s: missing file %s" % (n, p))
if ANCHOR not in have: bad.append("anchor stage %s not in stages.txt" % ANCHOR)
if bad: die("; ".join(bad[:12]))
early = [l for l in new if l.split("|")[0] in EARLY]; late = [l for l in new if l.split("|")[0] not in EARLY]
out = []
for l in cur:
    out.append(l)
    if l.split("|")[0] == ANCHOR: out.extend(early)
out.extend(late)
print("early inserted after %s: %s" % (ANCHOR, [l.split("|")[0] for l in early]))
print("appended after %s: %d stages" % (last, len(late)))
if opt("--dry-run"): print("DRY RUN: nothing written."); sys.exit(0)
if os.path.exists(BK): die("backup %s exists: --undo or remove it by hand first" % BK)
shutil.copyfile(ST, BK)
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
chk = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
if len(chk) != len(cur) + len(new): shutil.copyfile(BK, ST); die("line count mismatch: restored")
print("INSTALLED: %d lines; backup %s" % (len(new), BK))
