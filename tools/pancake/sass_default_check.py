#!/usr/bin/env python3
"""sass_default_check.py - LEADS.md Part U U2b, the CUDA twin of isa_default_check.py: compile some .cu files with nvcc (sm_75 by default) at a baseline revision and in the working
tree, dump the SASS with cuobjdump, and compare the INSTRUCTION STREAM of every kernel (address and encoding stripped).  A kernel that became a template (name<false>) is matched by
its base name, so `F32 = false` must equal the old kernel.  The report adds, per kernel of the new build, the SASS instruction count, the f64 instruction count (DADD / DMUL / DFMA /
DSETP / DMNMX / F2F.F64 / MUFU.*64H ...; target 0 for an f32 clone), registers, stack and local bytes (a nonzero stack is a spill or a local array).
  python tools/pancake/sass_default_check.py --rev <parent> [--arch sm_75] [--files src/kernels/cuda/sampler.cu src/kernels/cuda/router_top10.cu] [--json out.json]
Windows: nvcc needs cl.exe, so the build runs inside `vcvars64.bat` of VS BuildTools (--vcvars to override).  Exit 0 identical, 1 a difference, 2 toolchain missing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FILES = ["engine/src/kernels/cuda/sampler.cu", "engine/src/kernels/cuda/router_top10.cu"]
VCVARS = ["C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat",
          "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat"]
F64_OP = re.compile(r"^(D(ADD|MUL|FMA|SETP|SET|MNMX)|.*F64.*|MUFU\.\w*64H)")


def run(cmd: str, vcvars: str | None) -> subprocess.CompletedProcess:
    if os.name == "nt" and vcvars:
        with tempfile.NamedTemporaryFile("w", suffix=".bat", delete=False, encoding="ascii") as f:   # cmd /c mangles the nested quotes
            f.write("\n".join(["@echo off", f'call "{vcvars}" >nul', cmd, ""]))
        try:
            return subprocess.run(["cmd", "/c", f.name], capture_output=True, text=True)
        finally:
            os.unlink(f.name)
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def parse_name(sym: str):
    """(base identifier, [bool template args]) of an nvcc-mangled kernel symbol (the anonymous-namespace hash in it differs between builds)."""
    m = re.search(r"_cu_[0-9a-f]{8}(\d+)", sym)
    if not m:
        return sym, []
    n = int(m.group(1))
    start = m.end(1)
    return sym[start:start + n], re.findall(r"Lb([01])E", sym[start + n:])


def parse_sass(text: str) -> dict:
    """{symbol: [normalised instruction]}"""
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^\s*Function : (\S+)", line)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        if cur is None:
            continue
        m = re.match(r"^\s*/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;\s*/\*", line)
        if m:
            out[cur].append(re.sub(r"\s+", " ", m.group(1)))
    return out


def parse_res(text: str) -> dict:
    out = {}
    cur = None
    for line in text.splitlines():
        m = re.match(r"^\s*Function (\S+):", line)
        if m:
            cur = m.group(1)
            continue
        m = re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", line)
        if m and cur:
            out[cur] = {"reg": int(m.group(1)), "stack": int(m.group(2)), "shared": int(m.group(3)), "local": int(m.group(4))}
    return out


def build(root: Path, rel: str, out: Path, arch: str, vcvars) -> tuple:
    obj = out / (Path(rel).stem + ".obj")
    r = run(f'nvcc -std=c++17 -O3 -arch={arch} -I "{root / "engine/include"}" -I "{root / "engine/src"}" -c "{root / rel}" -o "{obj}"', vcvars)
    if r.returncode != 0:
        raise RuntimeError(f"nvcc {rel}: {(r.stdout + r.stderr)[-800:]}")
    sass = run(f'cuobjdump -sass "{obj}"', vcvars).stdout
    res = run(f'cuobjdump -res-usage "{obj}"', vcvars).stdout
    return parse_sass(sass), parse_res(res)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rev", required=True)
    ap.add_argument("--arch", default="sm_75")
    ap.add_argument("--files", nargs="*", default=FILES)
    ap.add_argument("--vcvars", default=next((v for v in VCVARS if Path(v).exists()), None))
    ap.add_argument("--json", default=None)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args(argv)
    if shutil.which("nvcc") is None or shutil.which("cuobjdump") is None:
        print("nvcc / cuobjdump not on PATH", file=sys.stderr)
        return 2
    root = Path(a.root)
    bad, report = 0, {}
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "base"
        subprocess.run(["git", "-C", str(root), "archive", a.rev, "--format=tar", "-o", str(Path(td) / "base.tar"), "engine/src", "engine/include"], check=True)
        base.mkdir()
        subprocess.run(["tar", "-xf", str(Path(td) / "base.tar"), "-C", str(base)], check=True)
        (Path(td) / "o").mkdir()
        (Path(td) / "n").mkdir()
        for rel in a.files:
            old, _ = build(base, rel, Path(td) / "o", a.arch, a.vcvars)
            new, res = build(root, rel, Path(td) / "n", a.arch, a.vcvars)
            groups = {}
            for sym, ins in new.items():
                groups.setdefault(parse_name(sym)[0], []).append(ins)
            diff = [parse_name(s)[0] for s, ins in old.items() if ins not in groups.get(parse_name(s)[0], [])]
            print(f"{rel} ({a.arch}): {len(old)} kernels at {a.rev}, {len(new)} now, {'IDENTICAL default kernels' if not diff else 'DIFFER: ' + ', '.join(diff[:6])}")
            bad += bool(diff)
            print(f"  {'kernel':44s} {'instr':>6s} {'f64':>5s} {'reg':>4s} {'stack':>6s} {'local':>6s}")
            for sym, ins in sorted(new.items(), key=lambda kv: parse_name(kv[0])):
                name, flags = parse_name(sym)
                lab = f"{name}<{','.join(flags)}>" if flags else name
                n64 = sum(1 for i in ins if F64_OP.match(re.sub(r"^@!?U?P\w+\s+", "", i)))
                r = res.get(sym, {})
                print(f"  {lab:44s} {len(ins):6d} {n64:5d} {r.get('reg', -1):4d} {r.get('stack', -1):6d} {r.get('local', -1):6d}")
                report.setdefault(rel, {})[lab] = {"instr": len(ins), "f64": n64, **r}
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
