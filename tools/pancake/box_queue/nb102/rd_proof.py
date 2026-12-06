#!/usr/bin/env python3
"""rd_proof.py - proof of WHICH binary a stage ran.  Written on the PC 2026-12-05, NOT RUN on the box.
Reads every log / stdout file under --results that is newer than --since (a marker file) and collects the executable of each engine start from the line
    [strata] <date> engine started: <EXE> --serve ...      (shape read from results/dm-logs/1401-ref.log on the box, 2026-12-05; the Inkling engine prints its own start line: then NONE)
and, when --procs FILE is given, the /proc/<pid>/exe samples of rd_run.sh (one path per line).
Verdict line (last line printed):  RD_PROOF ok n=<starts> exe=<path>          every start used the expected binary
                                   RD_PROOF BAD other=<paths> ...            another build dir's binary started (the redirected arm did NOT run the new binary: VOID)
                                   RD_PROOF MISSING expected=<paths> ...     (--require-all) an expected binary never started
                                   RD_PROOF NONE ...                         no start line found (not an engine stage, or the log names differ): read the proc samples / logs by hand
nb102 PATCH: --runtime-version N (e.g. 100500 = ROCm 10.2 hipBLASLt 1.5.0): the engine logs are also scanned for
    prefill gemm: hipBLASLt tuning enabled (ROWS rows, ARCH, version V)      and      hipBLASLt version mismatch: file=F runtime=V      and   "using hipBLASEx"
and any V other than N (a 10.0 runtime reports 100401) is RD_PROOF BAD (rc 7).  The lines are counted by (rows, version) in the report; a table-less arm (STRATA_HIPBLASLT_TABLE=off) legitimately has none.
Usage: rd_proof.py --results DIR --since MARKER --expect EXE [--expect EXE2 ...] [--require-all] [--procs FILE] [--build-root D] [--out FILE]
Exit: 0 ok or NONE, 7 BAD, 6 MISSING."""
import argparse, os, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--since", required=True)
ap.add_argument("--expect", action="append", required=True)
ap.add_argument("--require-all", action="store_true")
ap.add_argument("--procs")
ap.add_argument("--build-root", default="")
ap.add_argument("--out")
ap.add_argument("--runtime-version", type=int, default=0)
a = ap.parse_args()
LINE = re.compile(r"engine started: (\S+)")
t0 = os.path.getmtime(a.since) if os.path.exists(a.since) else 0
starts = {}
files = 0
TBL = re.compile(r"hipBLASLt tuning enabled \((\d+) rows, (\S+), version (\d+)\)")
MIS = re.compile(r"hipBLASLt version mismatch: file=(\d+) runtime=(\d+)")
tbl = {}
mis = {}
fallback = 0
for root, dirs, fs in os.walk(a.results):
    for f in fs:
        if not re.search(r"\.(log|stdout|txt|out)$|engine", f):
            continue
        p = os.path.join(root, f)
        try:
            if os.path.getmtime(p) < t0 or os.path.getsize(p) > 400 * 1024 * 1024:
                continue
            files += 1
            with open(p, "rb") as fh:
                for raw in fh:
                    if b"engine started:" in raw:
                        m = LINE.search(raw.decode("utf-8", "replace"))
                        if m:
                            starts[m.group(1)] = starts.get(m.group(1), 0) + 1
                    if a.runtime_version and b"hipBLASLt" in raw:
                        s = raw.decode("utf-8", "replace")
                        m = TBL.search(s)
                        if m:
                            k = (int(m.group(1)), int(m.group(3))); tbl[k] = tbl.get(k, 0) + 1
                        m = MIS.search(s)
                        if m:
                            k = (int(m.group(1)), int(m.group(2))); mis[k] = mis.get(k, 0) + 1
                        if b"using hipBLASEx" in raw:
                            fallback += 1
        except OSError:
            pass
exp = [e.rstrip("/") for e in a.expect]
out = ["rd_proof: files scanned=%d (newer than %s)" % (files, a.since)]
for e, n in sorted(starts.items()):
    out.append("  start line exe=%s x%d %s" % (e, n, "EXPECTED" if e in exp else "OTHER"))
other = sorted(e for e in starts if e not in exp)
procs = set()
if a.procs and os.path.exists(a.procs):
    procs = set(l.strip() for l in open(a.procs) if l.strip())
    for p in sorted(procs):
        out.append("  /proc sample exe=%s %s" % (p, "EXPECTED" if p in exp else "other"))
if a.build_root:
    bad_proc = sorted(p for p in procs if p.startswith(a.build_root.rstrip("/") + "/build-") and p not in exp)
else:
    bad_proc = []
for (rows, ver), c in sorted(tbl.items()):
    out.append("  hipBLASLt table lines: %d rows, runtime version %d x%d %s" % (rows, ver, c, "OK" if ver == a.runtime_version else "WRONG RUNTIME"))
for (fv, rv), c in sorted(mis.items()):
    out.append("  hipBLASLt version mismatch lines: file=%d runtime=%d x%d %s" % (fv, rv, c, "STALE TABLE: the arm ran without a table (hipBLASEx fallback)" if rv == a.runtime_version else "WRONG RUNTIME"))
if a.runtime_version:
    out.append("  'using hipBLASEx' lines: %d" % fallback)
bad_rt = sorted(set([v for (_, v) in tbl if v != a.runtime_version] + [rv for (_, rv) in mis if rv != a.runtime_version])) if a.runtime_version else []
stale = sorted(set(fv for (fv, rv) in mis if rv == a.runtime_version)) if a.runtime_version else []   # a table of another key was offered to the 10.2 runtime: that arm ran WITHOUT a table
n = sum(starts.values())
rc = 0
if stale:
    v = "RD_PROOF BAD stale hipBLASLt table key(s) %s offered to runtime %d ('version mismatch' lines: those arms ran on the hipBLASEx fallback, not the table: VOID; the preset env STRATA_HIPBLASLT_TUNING of the 10.0 key must be emptied, harn102 P2)" % (",".join(map(str, stale)), a.runtime_version)
    rc = 7
elif bad_rt:
    v = "RD_PROOF BAD runtime hipBLASLt version(s) %s seen in the engine logs, expected %d (the arm ran on another ROCm runtime: VOID)" % (",".join(map(str, bad_rt)), a.runtime_version)
    rc = 7
elif other or bad_proc:
    v = "RD_PROOF BAD other=%s proc_other=%s n=%d expected=%s" % (",".join(other) or "-", ",".join(bad_proc) or "-", n, ",".join(exp))
    rc = 7
elif not starts and not procs:
    v = "RD_PROOF NONE expected=%s (no 'engine started:' line and no /proc sample found)" % ",".join(exp)
elif a.require_all and any(e not in starts for e in exp):
    v = "RD_PROOF MISSING expected=%s seen=%s" % (",".join(exp), ",".join(sorted(starts)) or "-")
    rc = 6
else:
    v = "RD_PROOF ok n=%d exe=%s" % (n, ",".join(sorted(set(starts) | (procs & set(exp)))) or "-")
out.append(v)
txt = "\n".join(out) + "\n"
if a.out:
    open(a.out, "w", newline="\n").write(txt)
sys.stdout.write(txt)
sys.exit(rc)
