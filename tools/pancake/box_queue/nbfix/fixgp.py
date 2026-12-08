#!/usr/bin/env python3
# gp-q20-qg/tg/tgh sourced the ROCm 10.0 env (wbg scripts default env-p24.sh): VOID by the proof. Add WBG_ENVFILE=env-pos27-102.sh (or dev27 102 file that exists), rename the failed marker. backup stages.txt.bak-gpenv
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-gpenv"
ENV = None
for c in ("env-pos27-102.sh", "env-dev27-102.sh"):
    if os.path.exists(D + "/" + c): ENV = D + "/" + c; break
assert ENV, "no 10.2 env file"
print("env:", ENV)
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK)
out = []; n = 0
for l in cur:
    nm = l.split("|")[0]
    if nm in ("gp-q20-qg", "gp-q20-tg", "gp-q20-tgh") and "WBG_ENVFILE=" not in l:
        a, q, cmd = l.split("|", 2); l = "%s|%s|WBG_ENVFILE=%s %s" % (a, q, ENV, cmd); n += 1
    out.append(l)
assert n == 3, n
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
m = D + "/state/gp-q20-qg.failed"
if os.path.exists(m): os.rename(m, m + ".void-10.0-env-1745"); print("renamed marker")
print("edited", n)
