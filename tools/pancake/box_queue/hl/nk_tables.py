#!/usr/bin/env python3
"""nk_tables.py - derives the three tables of the hlnk-run arms from ONE V3 table written by tune_hipblaslt --format v3 (stage hlnk-tune).  PC-written, NOT RUN on the box.

    python3 nk_tables.py V3_TABLE OUTDIR

Writes OUTDIR/nk-v1/<arch>-hipblaslt-<ver>.txt  the SAME rows as a V1 table (index only; same solution ids: nk-v1 and nk-v3 differ only in how a row is found)
       OUTDIR/nk-v3/<arch>-hipblaslt-<ver>.txt  the V3 table unchanged (arm needs STRATA_HIPBLASLT_NAMEKEY=1)
       OUTDIR/nk-v3-mut/<arch>-hipblaslt-<ver>.txt  the V3 table with the solution hash of the TWO bf16 rows of the highest T (N > 1, file order on ties) flipped in its last
                                                  hex digit and their alternates removed: those rows must be REFUSED by name ('rejected by name'), never applied by index
Prints the mutated rows.  Exit 0 on success, 2 on a bad input.  Idempotent (rewrites the files)."""
import os
import re
import sys


def die(msg):
    print("ERROR nk_tables: " + msg)
    sys.exit(2)


def main(argv):
    if len(argv) != 3:
        die("usage: nk_tables.py V3_TABLE OUTDIR")
    src, out = argv[1], argv[2]
    lines = open(src, encoding="utf-8").read().split("\n")
    hdr = [i for i, l in enumerate(lines) if l.startswith("STRATA_HIPBLASLT_TUNING_V3 ")]
    if len(hdr) != 1:
        die("need exactly one STRATA_HIPBLASLT_TUNING_V3 header line, found %d" % len(hdr))
    h = lines[hdr[0]].split()
    if len(h) < 3:
        die("short header")
    arch, ver = h[1], h[2]
    rows = []   # (line index, fields, comment)
    for i, l in enumerate(lines):
        if i == hdr[0] or not l.strip() or l.startswith("#"):
            continue
        body, _, cmt = l.partition("#")
        f = body.split()
        if len(f) < 9 or len(f) > 11 or f[0] not in ("bf16", "f16") or not all(re.fullmatch(r"[0-9a-f]{16}", x) for x in f[7:]):
            die("line %d is not a V3 row: %r" % (i + 1, l))
        rows.append((i, f, cmt.strip()))
    if not rows:
        die("no rows")
    name = "%s-hipblaslt-%s.txt" % (arch, ver)
    for d in ("nk-v1", "nk-v3", "nk-v3-mut"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    # nk-v1: the same rows by index only
    with open(os.path.join(out, "nk-v1", name), "w", encoding="utf-8", newline="\n") as f:
        f.write("# solution IDs are scoped to this hipBLASLt version and device architecture (nk-v1: the rows of the V3 table %s, index only)\n" % os.path.basename(src))
        f.write("STRATA_HIPBLASLT_TUNING_V1 %s %s\n" % (arch, ver))
        for _, fl, _ in rows:
            f.write(" ".join(fl[:6]) + "\n")
    # nk-v3: unchanged
    with open(os.path.join(out, "nk-v3", name), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines).rstrip("\n") + "\n")
    # nk-v3-mut: two highest-T bf16 rows (N > 1)
    cand = [(int(fl[4]), -k, k) for k, (_, fl, _) in enumerate(rows) if fl[0] == "bf16" and int(fl[1]) > 1]
    cand.sort(reverse=True)
    pick = sorted(c[2] for c in cand[:2])
    if len(pick) < 2:
        die("fewer than two bf16 rows with N > 1 to mutate")
    mlines = list(lines)
    for k in pick:
        i, fl, cmt = rows[k]
        sh = fl[7]
        flipped = sh[:-1] + format(int(sh[-1], 16) ^ 0xF, "x")   # last hex digit XOR 0xf: always a different hash
        nf = fl[:7] + [flipped, fl[8]]   # alternates dropped: the row has no other way to resolve
        mlines[i] = " ".join(nf) + ("   # " + cmt if cmt else "")
        print("mutated row: %s N=%s K=%s ldy=%s T=%s solution_id=%s sol_hash %s -> %s (alternates removed)" % (fl[0], fl[1], fl[2], fl[3], fl[4], fl[5], sh, flipped))
    with open(os.path.join(out, "nk-v3-mut", name), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(mlines).rstrip("\n") + "\n")
    print("nk_tables: %d rows; wrote %s/{nk-v1,nk-v3,nk-v3-mut}/%s" % (len(rows), out, name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
