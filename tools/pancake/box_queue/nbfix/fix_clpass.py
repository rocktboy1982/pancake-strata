#!/usr/bin/env python3
# nbcl-pass ran on the 10.0 env (cl_run.sh sources env-p24.sh / the shim's env-dev27.sh = ROCm 10.0): the 10.2 proof guard VOIDED it (rc 7). Add CL_ENVFILE=env-dev27-102.sh to the stage line and rename the .failed marker so it reruns. backup stages.txt.bak-clpass, atomic.
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-clpass"
ENV = D + "/env-dev27-102.sh"
assert os.path.exists(ENV), ENV
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK)
out = []; n = 0
for l in cur:
    if l.split("|")[0] == "nbcl-pass" and "CL_ENVFILE=" not in l:
        nm, q, cmd = l.split("|", 2); l = "%s|%s|CL_ENVFILE=%s %s" % (nm, q, ENV, cmd); n += 1
    out.append(l)
assert n == 1
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
m = D + "/state/nbcl-pass.failed"
if os.path.exists(m): os.rename(m, m + ".void-10.0-env-1635"); print("renamed marker")
print("edited nbcl-pass line")
