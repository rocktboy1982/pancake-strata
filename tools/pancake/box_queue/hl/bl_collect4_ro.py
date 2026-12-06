# READ-ONLY: copies the Inkling bench csv/summary files and a few small gate summaries into hl/blcp4 (flat names)
import os, sys, glob, shutil
D = sys.argv[1]; R = os.path.join(D, "results")
out = os.path.join(D, "hl", "blcp4"); os.makedirs(out, exist_ok=True)
pats = ["ink/*.csv", "ink/*summary.txt", "ink/inkcmb/*.csv", "ink/inkcmb/*summary*", "ink/inkcmb/*report*", "q36pf/*.txt", "gdn/*.txt"]
n = 0
for p in pats:
    for f in glob.glob(os.path.join(R, p)):
        if os.path.isfile(f) and os.path.getsize(f) < 400000:
            shutil.copyfile(f, os.path.join(out, os.path.relpath(f, R).replace(os.sep, "__"))); n += 1
print("files", n)
