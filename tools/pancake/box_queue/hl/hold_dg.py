#!/usr/bin/env python3
# owner click 2026-12-06 (decision-grade testing): HOLD four groups (move the lines to stages.held.txt, nothing deleted): new noise floors + their memfix, q4x*, pf27cf64 + pf27klq, Inkling KL pairs. Under the edit lock; refuses marked or running lines; backup stages.txt.bak-dg1206; atomic.
import os, shutil, sys, time
D = "/home/dan/clone-of-d/pancake-box/leads-test"
ST = D + "/stages.txt"; HELD = D + "/stages.held.txt"; BK = ST + ".bak-dg1206"
G = {
 "noise floors (owner dg 2026-12-06)": ["pfnoise2-ft-q36q4", "pfnoise2-ft-iq2xs", "pfnoise2-ft-iq3s", "nbmemfix-rp2", "nbmemfix-rp3"],
 "q4x follow-ups, conditional on q4dnan/q4dple": ["q4xmk", "nbmake-q4x-102", "q4xnan", "q4xple"],
 "extra confirms pf27 (screen already answers; task gate decides)": ["pf27cf64", "pf27klq"],
 "Inkling KL pairs, only after a KEEP-CANDIDATE screen": ["nbinkfast-kl", "nbinkq8-kl"],
}
if os.path.exists(BK): sys.exit("backup exists")
run = ""
for l in open(D + "/run.log", errors="replace"):
    if " START " in l: run = l.split()[-1]
    elif " END " in l or " FAIL " in l: run = ""
L = open(ST, encoding="utf-8").read().split("\n")[:-1]
want = {n: g for g, ns in G.items() for n in ns}
out = []; moved = []; stamp = time.strftime("%Y-%m-%d %H:%M:%S")
for l in L:
    nm = l.split("|", 1)[0]
    if nm in want:
        if nm == run or any(os.path.exists("%s/state/%s.%s" % (D, nm, s)) for s in ("done", "failed")):
            print("SKIP (running or marked):", nm); out.append(l); continue
        moved.append((nm, want[nm], l))
    else:
        out.append(l)
shutil.copyfile(ST, BK)
with open(HELD, "a", encoding="utf-8", newline="\n") as f:
    for nm, why, l in moved:
        f.write("# held %s owner click (decision-grade testing): %s\n%s\n" % (stamp, why, l))
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
print("held %d stage(s): %s" % (len(moved), " ".join(n for n, _, _ in moved)))
