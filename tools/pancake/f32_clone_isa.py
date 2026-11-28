#!/usr/bin/env python3
"""f32_clone_isa.py - LEADS.md Part U U2b: gfx1100 compile-only report of the f32 clones (STRATA_SAMPLER_F32 / STRATA_ROUTER_F32) next to the f64 originals, with the ROCm SDK
clang of the Windows PC (no GPU): per kernel the instruction count, the number of f64 instructions (target 0 for a clone), VGPRs, SGPRs, scratch bytes and VGPR spills; and the
check that every kernel of the parent revision still has an identical instruction stream in the default instantiation (isa_default_check.compare).
  python tools/pancake/f32_clone_isa.py --rev <parent> [--json out.json]
Exit 0 when the default kernels are identical and every clone has 0 f64 instructions and 0 spills, 1 otherwise, 2 without the toolchain.
Sampler kernels are templates ending in `bool F32`: the last bool template argument of the mangled name (`Lb0E` / `Lb1E`) is F32.  Router clones are new kernels named *_f32_kernel.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isa_default_check as I  # noqa: E402

FILES = ["engine/src/kernels/cuda/sampler.cu", "engine/src/kernels/cuda/router_top10.cu"]
CLONE_BASES = ("sampler_kernel", "sampler_one_block_kernel", "sampler_split_merge_kernel", "staged_split_merge_kernel", "coupled_merge_kernel", "spec_draft_merge_kernel", "spec_verify_merge_kernel")
SKIP = ("sampler_greedy", "router_top10_wave")   # not touched by the clones (no f64 / gfx906 only)


def functions(asm: str) -> dict:
    """{symbol: {instr, f64, vgpr, sgpr, scratch, spill}} of every kernel of an AMDGPU .s."""
    out, cur = {}, None
    for line in asm.splitlines():
        m = re.match(r"^(_Z\w+):", line)
        if m:
            cur = m.group(1)
            out[cur] = {"instr": 0, "f64": 0, "vgpr": None, "sgpr": None, "scratch": None, "spill": 0}
            continue
        if cur is None:
            continue
        if re.match(r"^\t[a-z]", line) and not line.startswith("\t."):
            op = line.strip().split()[0]
            out[cur]["instr"] += 1
            if "f64" in op:
                out[cur]["f64"] += 1
            continue
        for key, pat in (("vgpr", r"^; NumVgprs: (\d+)"), ("sgpr", r"^; NumSgprs: (\d+)"), ("scratch", r"^; ScratchSize: (\d+)")):
            mm = re.match(pat, line)
            if mm:
                out[cur][key] = int(mm.group(1))
        mm = re.match(r"^\s*\.vgpr_spill_count:\s*(\d+)", line)
        if mm:
            out[cur]["spill"] = max(out[cur]["spill"], int(mm.group(1)))
    return out


def label(sym: str) -> str:
    base = I.base_name(sym)
    flags = re.findall(r"Lb([01])E", sym)
    return f"{base}<{','.join(flags)}>" if flags else base


def is_clone(sym: str) -> bool:
    b = I.base_name(sym)
    if "_f32_" in b:
        return True
    flags = re.findall(r"Lb([01])E", sym)
    return bool(flags) and flags[-1] == "1" and b.startswith(CLONE_BASES)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rev", required=True)
    ap.add_argument("--files", nargs="*", default=FILES)
    ap.add_argument("--json", default=None)
    ap.add_argument("--clang", default=os.environ.get("STRATA_ROCM_CLANG") or I.find(I.CLANG_CANDIDATES))
    ap.add_argument("--sdk-include", default=os.environ.get("STRATA_ROCM_INCLUDE") or I.find(I.SDK_INCLUDES))
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args(argv)
    if not a.clang or not Path(a.clang).exists():
        print("no ROCm clang found (--clang / STRATA_ROCM_CLANG)", file=sys.stderr)
        return 2
    root = Path(a.root)
    bad, report = 0, {}
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "base"
        subprocess.run(["git", "-C", str(root), "archive", a.rev, "--format=tar", "-o", str(Path(td) / "base.tar"), "engine/src", "engine/include"], check=True)
        base.mkdir()
        subprocess.run(["tar", "-xf", str(Path(td) / "base.tar"), "-C", str(base)], check=True)
        for rel in a.files:
            old = I.compile_one(a.clang, base, rel, Path(td) / "old.s", a.sdk_include, [])
            new = I.compile_one(a.clang, root, rel, Path(td) / "new.s", a.sdk_include, [])
            diff = I.compare(old, new)
            print(f"{rel}: default kernels {'IDENTICAL to ' + a.rev if not diff else 'DIFFER: ' + ', '.join(diff[:6])}")
            bad += bool(diff)
            fo, fn = functions(old), functions(new)
            old_by_label = {label(s): v for s, v in fo.items()}
            print(f"  {'kernel':44s} {'instr':>6s} {'f64':>5s} {'vgpr':>5s} {'sgpr':>5s} {'scratch':>7s} {'spill':>5s}")
            for sym, v in sorted(fn.items(), key=lambda kv: label(kv[0])):
                lab = label(sym)
                if I.base_name(sym).startswith(SKIP):
                    continue
                clone = is_clone(sym)
                print(f"  {lab + (' [f32 clone]' if clone else ''):44s} {v['instr']:6d} {v['f64']:5d} {v['vgpr']!s:>5s} {v['sgpr']!s:>5s} {v['scratch']!s:>7s} {v['spill']:5d}")
                report.setdefault(rel, {})[lab] = dict(v, clone=clone)
                if clone and (v["f64"] != 0 or v["spill"] != 0 or (v["scratch"] or 0) != 0):
                    bad += 1
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
