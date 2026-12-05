#!/usr/bin/env python3
# default-env lines (${X_ENVFILE:-.../env-p24.sh} = ROCm 10.0) are NOT rewritten by rd_patch: set the 10.2 env of the stage's target build. backup stages.txt.bak-env2
import os, re, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-env2"
VAR = {"nbgdn-iq2": "GDN_ENVFILE", "nbkn-screen": "KN_ENVFILE", "nbtrnscreen": "TRN_ENVFILE"}
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK); out = []; n = 0
for l in cur:
    nm = l.split("|")[0]
    if nm in VAR and VAR[nm] + "=" not in l:
        m = re.search(r"build-(dev27|pos27|up27)-102", l)
        tag = m.group(1) if m else "dev27"
        env = "%s/env-%s-102.sh" % (D, tag)
        assert os.path.exists(env), env
        a, q, cmd = l.split("|", 2); l = "%s|%s|%s=%s %s" % (a, q, VAR[nm], env, cmd); n += 1
        print(nm, "->", env, "(target %s)" % tag)
    out.append(l)
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
print("edited", n)
