#!/usr/bin/env python3
"""at_tables.py - makes the table of the 'mut' arms of spec 1175 (stage hlauto).  PC-written, NOT RUN on the box.

    python3 at_tables.py TUNED_TABLE OUTDIR

Writes OUTDIR/mut/<arch>-hipblaslt-<ver>.txt : the TUNED_TABLE (V1 or V2 rows, one header line) with the solution id of EVERY bf16 row replaced by 999999 (an id
the library does not have): the engine rejects those rows (REPORT: missing_index) and the f16 rows stay valid.  V2 rows keep their kernel name (the id is checked first).
Also creates the empty folder OUTDIR/none (the 'no table' arms point at a file inside it that does not exist).  Prints how many rows were mutated.
Exit 0 on success, 2 on a bad input.  Idempotent (rewrites the files)."""
import os
import sys


def main(argv):
    if len(argv) != 3:
        print("ERROR at_tables: usage: at_tables.py TUNED_TABLE OUTDIR")
        return 2
    src, out = argv[1], argv[2]
    lines = open(src, encoding="utf-8").read().split("\n")
    hdr = [i for i, l in enumerate(lines) if l.startswith("STRATA_HIPBLASLT_TUNING_V")]
    if len(hdr) != 1:
        print("ERROR at_tables: need exactly one STRATA_HIPBLASLT_TUNING_V* header, found %d" % len(hdr))
        return 2
    h = lines[hdr[0]].split()
    if len(h) < 3 or h[0] not in ("STRATA_HIPBLASLT_TUNING_V1", "STRATA_HIPBLASLT_TUNING_V2"):
        print("ERROR at_tables: only a V1 / V2 table is mutated (a V3 row is keyed by hash, not by this id)")
        return 2
    arch, ver = h[1], h[2]
    n_bf = n_f16 = 0
    res = []
    for i, l in enumerate(lines):
        f = l.split()
        if i == hdr[0] or not f or l.lstrip().startswith("#"):
            res.append(l)
            continue
        if f[0] == "bf16" and len(f) >= 6:
            f[5] = "999999"
            res.append(" ".join(f))
            n_bf += 1
        else:
            res.append(l)
            n_f16 += 1
    if n_bf == 0:
        print("ERROR at_tables: no bf16 row to mutate")
        return 2
    os.makedirs(os.path.join(out, "mut"), exist_ok=True)
    os.makedirs(os.path.join(out, "none"), exist_ok=True)
    name = "%s-hipblaslt-%s.txt" % (arch, ver)
    with open(os.path.join(out, "mut", name), "w", encoding="utf-8", newline="\n") as fo:
        fo.write("\n".join(res).rstrip("\n") + "\n")
    print("at_tables: %d bf16 rows mutated (solution 999999), %d other rows kept; wrote %s/mut/%s" % (n_bf, n_f16, out, name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
