# READ-ONLY: copies nested jsonl + gate summary/verdict/report text files (small) into hl/blcp3, names path-flattened with "__"
import os, sys, shutil, fnmatch
D = sys.argv[1]; R = os.path.join(D, "results")
out = os.path.join(D, "hl", "blcp3"); os.makedirs(out, exist_ok=True)
pats = ["*.jsonl", "*summary*", "*verdict*", "*report*", "*.header", "*.sum.json", "*accept*.json", "*.exe.sha1"]
skip = ("void", ".engine.log", ".stdout")
n = tot = 0
for dp, dns, fns in os.walk(R):
    depth = os.path.relpath(dp, R).count(os.sep) + (0 if dp == R else 1)
    if depth > 2:
        dns[:] = []; continue
    if dp == R:
        continue                       # top level already collected by bl_collect_ro.py
    for fn in fns:
        if any(s in fn for s in skip) and not fn.endswith(".jsonl"):
            continue
        if any(fnmatch.fnmatch(fn, p) for p in pats):
            f = os.path.join(dp, fn)
            try: sz = os.path.getsize(f)
            except OSError: continue
            if sz > 600000: continue
            shutil.copyfile(f, os.path.join(out, os.path.relpath(f, R).replace(os.sep, "__"))); n += 1; tot += sz
# top-level gate/verdict/report text files too
for fn in os.listdir(R):
    f = os.path.join(R, fn)
    if os.path.isfile(f) and any(fnmatch.fnmatch(fn, p) for p in ["*summary*", "*verdict*", "*report*", "*accept*.json"]) and "void" not in fn:
        try: sz = os.path.getsize(f)
        except OSError: continue
        if sz < 600000:
            shutil.copyfile(f, os.path.join(out, "TOP__" + fn)); n += 1; tot += sz
print("files", n, "bytes", tot)
