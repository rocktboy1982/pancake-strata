# READ-ONLY: copies stage scripts/specs (small text) into hl/blcp2 with path-flattened names
import os, sys, glob, shutil
D = sys.argv[1]
out = os.path.join(D, "hl", "blcp2"); os.makedirs(out, exist_ok=True)
pats = ["results/ft-spec/*.json","pf27/specs/*","pf27/*.sh","pf27/*.py","s1/specs/*","s1/cfg/*","s1/*.sh","s1/s1_spec.py","ft/*.sh","ft/*.py",
 "hl/ftq36b/*","hl/ftval/*","trn/*.json","trn/*.sh","trn/*.py","trn/README-trn.txt","mq27g/*","mq27/*.sh","q4d/*.sh","q4d/*.py",
 "inkling/fast/*.sh","inkling/q8t/*.sh","nb102/pr2_*.sh","nb102/rd_run.sh","nb102/rd_proof.py","others/pkg/*.sh","pf/*.sh","pf/*.py","hl/memfix.sh","env-dev27-102.sh","nb102x/rd_run.sh","nb102m/rd_run.sh"]
n = 0; tot = 0
for p in pats:
    for f in glob.glob(os.path.join(D, p)):
        if os.path.isfile(f) and os.path.getsize(f) < 400000:
            rel = os.path.relpath(f, D).replace(os.sep, "__")
            shutil.copyfile(f, os.path.join(out, rel)); n += 1; tot += os.path.getsize(f)
print("files", n, "bytes", tot)
