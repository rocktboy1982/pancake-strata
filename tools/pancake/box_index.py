#!/usr/bin/env python3
"""box_index.py - archive raw box output under bench/results/<run>/<stage>/ and write a machine index (stage, file, bytes, sha256).

Machine output only: no prose is written.  Stage of a top-level file = its name up to the first '.', with the
aliases in ALIASES (bench-mrg-run.log -> benchmrg, <x>make-head.txt -> <x>make, ...); a directory keeps its own name.

    python tools/pancake/box_index.py --copy SRC --dest bench/results/2026-12-02-box   copy SRC into <dest>/<stage>/ then index
    python tools/pancake/box_index.py --dest bench/results/2026-12-02-box              (re)write <dest>/index.tsv only
Tests: python -m pytest -q tools/pancake/test_box_index.py
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
from pathlib import Path

ALIASES = {
    "bench-mrg-run": "benchmrg", "bench-pos0-run": "benchpos0", "bench-pos3-run": "pos3bench",
    "pos2bench-run": "pos2bench", "s500-proof": "s500proof", "x16-fixed-test": "x16test",
    "stock_bundle_verify": "stockmake",
}


def stage_of(name: str) -> str:
    base = name.split(".", 1)[0]
    if base in ALIASES:
        return ALIASES[base]
    m = re.match(r"^(.*make2?)-(head|failed-targets)$", base)
    return m.group(1) if m else base


def copy_tree(src: Path, dest: Path) -> int:
    n = 0
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        top = rel.parts[0]
        stage = top if len(rel.parts) > 1 else stage_of(top)
        out = dest / stage / (Path(*rel.parts[1:]) if len(rel.parts) > 1 else rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, out)
        n += 1
    return n


def write_index(dest: Path) -> int:
    rows = []
    for p in sorted(dest.rglob("*")):
        if p.is_file() and p.name != "index.tsv" and p.name != "verification.tsv":
            rel = p.relative_to(dest).as_posix()
            stage, _, f = rel.partition("/")
            data = p.read_bytes()
            rows.append(f"{stage}\t{f}\t{len(data)}\t{hashlib.sha256(data).hexdigest()}")
    (dest / "index.tsv").write_text("stage\tfile\tbytes\tsha256\n" + "\n".join(rows) + "\n", newline="\n")
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", type=Path)
    ap.add_argument("--dest", type=Path, required=True)
    a = ap.parse_args()
    if a.copy:
        print("copied", copy_tree(a.copy, a.dest))
    print("indexed", write_index(a.dest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
