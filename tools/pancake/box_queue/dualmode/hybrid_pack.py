#!/usr/bin/env python3
"""hybrid_pack.py - build a LAYER-GRANULAR HYBRID pack (Q2_0 / IQ2_XS / IQ3_S ... per layer) from existing packs, without copying expert bytes.

Branch dm-quant (dual-mode program, 2026-12-03).  Nothing here runs the engine; the engine needs no change (see below).

How the engine reads a native pack (read from engine/src/kernels/cpu/expert_layout.cpp expert_layout_load and engine/src/core/expert_source.cpp
expert_gguf_file / check_experts_gguf / FileExpertSource::open_gguf, branch q20-r2 5e1541b0d):
  * the pack directory holds dense.bin + index.txt (+ conversions.json, tokenizer/) for the NON-expert tensors and native_experts.txt for the experts;
    there is NO experts.bin: the routed experts are read straight from the GGUF shards (--native SHARD1 [--ple-gguf SHARD2]).
  * native_experts.txt, one line per layer: layer gu_type d_type arena_offset blob_bytes gate_off up_off down_off [shard]
    - gu_type / d_type / blob_bytes are PER LAYER (engine checks blob == bytes its two ggml types make, native_fmt); arena_offset must be contiguous
      (layer l starts where l-1 ended: blob_bytes * n_expert);
    - gate_off / up_off / down_off are ABSOLUTE byte offsets of the three expert tensors in a GGUF file (data_start + tensor offset);
    - the optional last column names the GGUF file that holds the layer (v3: one name for all three roles; v4: "gate,up,down", an empty field = the
      --native shard).  The name is resolved BESIDE the --native shard (directory of the --native path + name).  No name = the --native shard.
  * the IQ2_XS and IQ3_S packs already are per-layer type mixes, and no engine code assumes one type for every layer.
  => a hybrid pack is: a NEW pack directory whose native_experts.txt takes row l from the chosen source pack (its types, its offsets, its shard), with
     the shard column naming the right GGUF, a NEW models directory that holds links to the source shards (so "beside --native" holds), and the dense
     files (dense.bin, index.txt, conversions.json, tokenizer) linked from ONE source pack.  Extra disk: a few KB (the text file + link entries).

Disk (the box nvme has ~36 GB free, floor 25 GB): default link mode is a symlink (zero bytes); hardlink works only on the same filesystem (zero bytes
as well); copy mode (explicit --link copy) copies dense.bin (1.5 GB) and is refused unless --allow-copy.  The shards are NEVER copied.

Unverified premise (see quant-research.md): the donor's experts share the base's channel basis (measured r=0.80-0.95 for Q2_0 vs the IQ2_XS pack's IQ2_S /
IQ2_XXS / Q2_0 tensors, stage q20r2compat2; NOT measured for the IQ3_S pack's IQ3_XXS / IQ4_NL tensors: stage dmcompat3) and the router / dense weights of
the DENSE-FROM pack are the ones the experts were quantised for (all packs come from one GSQ-RCO source model).  The pack has never run in the engine.

usage
  hybrid_pack.py build --out-pack DIR --out-models DIR --source NAME PACKDIR SHARD1 [--source ...] --default NAME [--take NAME LAYERS ...]
                       [--dense-from NAME] [--native-source NAME] [--link symlink|hardlink|copy] [--allow-copy] [--dry-run] [--n-embd 2560 --n-ff 640]
  hybrid_pack.py verify PACKDIR [--models-dir DIR] [--n-embd .. --n-ff ..]       (engine rules re-implemented on the text file; no engine)
  LAYERS: "0-5,12,20-23" | "all" | "rest".
It prints the arguments to give the engine: --pack OUT_PACK --native OUT_MODELS/<native shard name> --ple-gguf OUT_MODELS/<ple shard name>.
"""
import argparse
import json
import os
import shutil
import sys

# bytes per block and elements per block of the ggml types the Flash-Next packs use (checked against the three real manifests in the tests)
BLOCK = {10: (256, 84), 16: (256, 66), 17: (256, 74), 18: (256, 98), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56),
         42: (64, 18), 12: (256, 144), 13: (256, 176), 14: (256, 210), 8: (32, 34), 2: (32, 18)}
TYPE_NAME = {10: "Q2_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 42: "Q2_0",
             12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 8: "Q8_0", 2: "Q4_0"}
NE_DEFAULT = 512
TAG = "# strata native experts v"


def role_bytes(gu, d, n_embd, n_ff):
    """per-expert bytes of (gate, up, down) for the types, or None for a type this tool has no geometry for.  gate/up rows: n_ff rows of n_embd cols;
    down: n_embd rows of n_ff cols."""
    for t in (gu, d):
        if t not in BLOCK:
            return None
    ge, gb = BLOCK[gu]
    de, db = BLOCK[d]
    if n_embd % ge or n_ff % de:
        return None
    g = n_ff * (n_embd // ge) * gb
    return g, g, n_embd * (n_ff // de) * db


def parse_manifest(text):
    """-> (version, n_expert or None, {layer: row}).  row: gu, d, off, blob, go, uo, do, parts (3 shard names, '' = the pack's --native shard)."""
    version, n_expert, rows = None, None, {}
    for line in text.splitlines():
        if line.startswith("#"):
            if line.startswith(TAG):
                version = int(line[len(TAG):].split(":", 1)[0])
            at = line.find("(n_expert ")
            if at >= 0:
                n_expert = int(line[at + 10:].split(",", 1)[0].split(")", 1)[0])
            continue
        f = line.split()
        if not f:
            continue
        if len(f) < 8:
            raise ValueError("a native_experts.txt line without GGUF offsets (a pack older than v2): " + line)
        layer, gu, d, off, blob, go, uo, do = (int(x) for x in f[:8])
        parts = ["", "", ""]
        if len(f) > 8:
            p = f[8].split(",")
            if len(p) == 1:
                p = p * 3
            if len(p) != 3 or len(f) > 9:
                raise ValueError("the shard column is one name or gate,up,down: " + line)
            parts = p
        if layer in rows:
            raise ValueError("layer %d twice" % layer)
        rows[layer] = dict(gu=gu, d=d, off=off, blob=blob, go=go, uo=uo, do=do, parts=parts)
    return version, n_expert, rows


def check_rows(rows, n_expert, n_embd, n_ff, n_layers=None):
    """the engine's own load checks on a parsed table -> list of problems (empty = the engine would accept it, as far as the text file goes)."""
    bad = []
    if n_layers is None:
        n_layers = len(rows)
    at = 0
    for l in range(n_layers):
        r = rows.get(l)
        if r is None:
            bad.append("layer %d missing" % l)
            continue
        if r["off"] != at:
            bad.append("layer %d: arena offset %d, expected %d (not contiguous)" % (l, r["off"], at))
        rb = role_bytes(r["gu"], r["d"], n_embd, n_ff)
        if rb is None:
            bad.append("layer %d: types %s/%s unknown to this tool (blob size unchecked)" % (l, r["gu"], r["d"]))
        elif sum(rb) != r["blob"]:
            bad.append("layer %d: blob %d but types %s/%s make %d" % (l, r["blob"], TYPE_NAME.get(r["gu"], r["gu"]), TYPE_NAME.get(r["d"], r["d"]), sum(rb)))
        at += r["blob"] * n_expert
    return bad


def read_source(name, pack_dir, shard1):
    with open(os.path.join(pack_dir, "native_experts.txt"), encoding="utf-8") as f:
        version, ne, rows = parse_manifest(f.read())
    if version is not None and version >= 5:
        raise ValueError("source %s is native_experts v%d (Hadamard-folded experts): not supported" % (name, version))
    if os.path.exists(os.path.join(pack_dir, "hadamard.txt")):
        raise ValueError("source %s has hadamard.txt: not supported" % name)
    return dict(name=name, pack=pack_dir, shard1=shard1, primary=os.path.basename(shard1), mdir=os.path.dirname(os.path.abspath(shard1)),
                version=version, n_expert=ne or NE_DEFAULT, rows=rows)


def parse_layers(spec, n_layers):
    out = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok == "all":
            out |= set(range(n_layers))
        elif "-" in tok:
            a, b = tok.split("-", 1)
            out |= set(range(int(a), int(b) + 1))
        else:
            out.add(int(tok))
    bad = [x for x in out if x < 0 or x >= n_layers]
    if bad:
        raise ValueError("layers out of range 0-%d: %s" % (n_layers - 1, sorted(bad)))
    return out


def assign(sources, default, takes, n_layers):
    """-> {layer: source name}.  takes: [(name, 'layers spec')], later takes win; every layer must end up with a source that has it."""
    amap = {l: default for l in range(n_layers)}
    for name, spec in takes:
        for l in sorted(parse_layers(spec, n_layers)):
            amap[l] = name
    for l, n in amap.items():
        if n not in sources:
            raise ValueError("unknown source %r" % n)
        if l not in sources[n]["rows"]:
            raise ValueError("source %s has no row for layer %d" % (n, l))
    return amap


def build_table(sources, amap, native_source, n_layers):
    """-> (text of native_experts.txt, total arena bytes, {abs path of source file -> published name}, n_split)"""
    n_expert = {s["n_expert"] for s in sources.values()}
    if len(n_expert) != 1:
        raise ValueError("the sources disagree on n_expert: %s" % sorted(n_expert))
    ne = n_expert.pop()
    prim = sources[native_source]["primary"]
    files = {}                      # published name -> abs source path
    lines, off, n_split = [], 0, 0
    for l in range(n_layers):
        s = sources[amap[l]]
        r = s["rows"][l]
        names = []
        for p in r["parts"]:
            nm = p or s["primary"]
            ap = os.path.abspath(os.path.join(s["mdir"], nm))
            if nm in files and not _same(files[nm], ap):
                raise ValueError("two different source files are both called %s (%s and %s): the hybrid models dir cannot hold both" % (nm, files[nm], ap))
            files[nm] = ap
            names.append("" if nm == prim else nm)
        if len(set(names)) == 1:
            col = names[0]
        else:
            col = ",".join(names)
            n_split += 1
        # the shard column of a row whose three roles all sit in the --native shard is omitted (the engine reads "no name" as the --native shard)
        lines.append("%d %d %d %d %d %d %d %d%s" % (l, r["gu"], r["d"], off, r["blob"], r["go"], r["uo"], r["do"], (" " + col) if col else ""))
        off += r["blob"] * ne
    ver = 4 if n_split else 3
    head = ("%s%d: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard%s] (n_expert %d, total %d; absolute offsets in %s, or in the named "
            "shard beside it%s)\n" % (TAG, ver, " | gate,up,down" if ver == 4 else "", ne, off, prim, " - per role where the column is gate,up,down" if ver == 4 else ""))
    mix = {}
    for l in range(n_layers):
        mix[amap[l]] = mix.get(amap[l], 0) + 1
    head += "# HYBRID pack built by tools/pancake/hybrid_pack.py: layers per source %s; native shard %s\n" % (json.dumps(mix, sort_keys=True), prim)
    return head + "".join(x + "\n" for x in lines), off, files, n_split


def _same(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.abspath(a) == os.path.abspath(b)


def _link(src, dst, mode):
    """-> bytes really copied"""
    if mode == "symlink":
        os.symlink(os.path.abspath(src), dst, target_is_directory=os.path.isdir(src))
        return 0
    if mode == "hardlink":
        if os.path.isdir(src):          # a directory: the same tree of hard-linked files
            os.makedirs(dst)
            for nm in sorted(os.listdir(src)):
                _link(os.path.join(src, nm), os.path.join(dst, nm), mode)
            return 0
        os.link(src, dst)
        return 0
    if os.path.isdir(src):
        shutil.copytree(src, dst)
        return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(dst) for f in fs)
    shutil.copy2(src, dst)
    return os.path.getsize(dst)


def plan_build(a):
    sources = {}
    for name, pack, shard1 in a.source:
        if name in sources:
            raise ValueError("source %s twice" % name)
        sources[name] = read_source(name, pack, shard1)
    if a.default not in sources:
        raise ValueError("--default %r is not a --source" % a.default)
    n_layers = max(len(s["rows"]) for s in sources.values())
    for s in sources.values():
        if sorted(s["rows"]) != list(range(len(s["rows"]))):
            raise ValueError("source %s: layers are not 0..n-1" % s["name"])
        if len(s["rows"]) != n_layers:
            raise ValueError("source %s has %d layers, others %d" % (s["name"], len(s["rows"]), n_layers))
    native_source = a.native_source or a.default
    dense_from = a.dense_from or a.default
    for n in (native_source, dense_from):
        if n not in sources:
            raise ValueError("unknown source %r" % n)
    amap = assign(sources, a.default, a.take or [], n_layers)
    text, total, files, n_split = build_table(sources, amap, native_source, n_layers)
    _, _, rows2 = parse_manifest(text)
    bad = check_rows(rows2, sources[a.default]["n_expert"], a.n_embd, a.n_ff, n_layers)
    bad = [b for b in bad if "unknown to this tool" not in b]
    if bad:
        raise ValueError("the hybrid table fails the engine's checks: " + "; ".join(bad[:5]))
    ds = sources[dense_from]
    dense = sorted(x for x in os.listdir(ds["pack"]) if x != "native_experts.txt")
    return dict(sources=sources, amap=amap, text=text, total=total, files=files, native_source=native_source, dense_from=dense_from, dense=dense, n_split=n_split)


def cmd_build(a):
    p = plan_build(a)
    ds = p["sources"][p["dense_from"]]
    prim = p["sources"][p["native_source"]]["primary"]
    mix = {}
    for l, n in p["amap"].items():
        mix[n] = mix.get(n, 0) + 1
    expert_bytes = p["total"]
    sizes = {n: sum(r["blob"] for r in s["rows"].values()) * s["n_expert"] for n, s in p["sources"].items()}
    print("hybrid: layers per source %s; arena payload %.2f GiB (sources alone: %s); table v%d%s" % (
        mix, expert_bytes / 2 ** 30, ", ".join("%s %.2f GiB" % (n, v / 2 ** 30) for n, v in sorted(sizes.items())), 4 if p["n_split"] else 3,
        " (per-role shard columns in %d layers)" % p["n_split"] if p["n_split"] else ""))
    print("dense files from %s: %s" % (p["dense_from"], ", ".join(p["dense"])))
    print("shards linked into %s: %s" % (a.out_models, ", ".join(sorted(p["files"]))))
    copy_bytes = 0
    if a.link == "copy":
        copy_bytes = sum(os.path.getsize(os.path.join(ds["pack"], x)) if not os.path.isdir(os.path.join(ds["pack"], x)) else
                         sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(os.path.join(ds["pack"], x)) for f in fs) for x in p["dense"])
    print("DISK: native_experts.txt %d B; link mode %s: %s" % (len(p["text"].encode()), a.link, "copies %.2f GB of dense files" % (copy_bytes / 1e9) if copy_bytes else "0 bytes of data"))
    if a.link == "copy" and not a.allow_copy:
        print("ERROR: --link copy copies dense.bin; add --allow-copy if the disk has room")
        return 2
    show = "--pack %s --native %s --ple-gguf %s" % (a.out_pack, os.path.join(a.out_models, prim), os.path.join(a.out_models, _ple(p, prim)))
    print("ENGINE ARGS: " + show)
    if a.dry_run:
        print("DRY RUN: nothing written")
        return 0
    if os.path.exists(a.out_pack) or os.path.exists(a.out_models):
        # idempotent: an identical earlier build is fine, anything else is refused (new directories only, never overwritten)
        same = _identical(a, p)
        print("EXISTS: %s" % ("identical to this build: left untouched" if same else "differs from this build: refusing to overwrite (use new directory names)"))
        return 0 if same else 2
    os.makedirs(a.out_pack)
    os.makedirs(a.out_models)
    with open(os.path.join(a.out_pack, "native_experts.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(p["text"])
    for x in p["dense"]:
        _link(os.path.join(ds["pack"], x), os.path.join(a.out_pack, x), a.link)
    for nm, src in sorted(p["files"].items()):
        _link(src, os.path.join(a.out_models, nm), _shard_mode(a.link))
    # a shard the native source names but no row uses is still linked so that --native and --ple-gguf resolve
    for s in (p["sources"][p["native_source"]],):
        nm = s["primary"]
        if nm not in p["files"]:
            _link(s["shard1"], os.path.join(a.out_models, nm), _shard_mode(a.link))
    ple = _ple(p, prim)
    if ple and not os.path.exists(os.path.join(a.out_models, ple)):
        src = os.path.join(p["sources"][p["native_source"]]["mdir"], ple)
        if os.path.exists(src):
            _link(src, os.path.join(a.out_models, ple), _shard_mode(a.link))
    print("BUILT %s and %s" % (a.out_pack, a.out_models))
    return 0


def _shard_mode(mode):
    """shards are never copied: in copy mode they are hard linked (same filesystem) or, failing that, symlinked"""
    return "hardlink" if mode == "copy" else mode


def _ple(p, prim):
    """the sibling shard (…-00002-of-00002.gguf) of the native shard, by the usual GGUF naming; '' when the name does not follow it"""
    if "-00001-of-" in prim:
        return prim.replace("-00001-of-", "-00002-of-")
    return ""


def _identical(a, p):
    try:
        with open(os.path.join(a.out_pack, "native_experts.txt"), encoding="utf-8") as f:
            if f.read() != p["text"]:
                return False
    except OSError:
        return False
    ds = p["sources"][p["dense_from"]]
    for x in p["dense"]:
        d = os.path.join(a.out_pack, x)
        if not os.path.exists(d):
            return False
        if os.path.isdir(d) and not os.path.islink(d):     # a hard-linked directory is a new directory of linked files
            if sorted(os.listdir(d)) != sorted(os.listdir(os.path.join(ds["pack"], x))):
                return False
        elif not _same(d, os.path.join(ds["pack"], x)):
            return False
    for nm, src in p["files"].items():
        d = os.path.join(a.out_models, nm)
        if not os.path.exists(d) or not _same(d, src):
            return False
    return True


def cmd_verify(a):
    with open(os.path.join(a.pack, "native_experts.txt"), encoding="utf-8") as f:
        version, ne, rows = parse_manifest(f.read())
    ne = ne or NE_DEFAULT
    bad = check_rows(rows, ne, a.n_embd, a.n_ff)
    ok = not [b for b in bad if "unknown to this tool" not in b]
    for b in bad:
        print("PROBLEM " + b)
    if a.models_dir:
        names = {nm for r in rows.values() for nm in r["parts"] if nm}
        for nm in sorted(names):
            fp = os.path.join(a.models_dir, nm)
            if not os.path.exists(fp):
                print("PROBLEM shard %s not beside the native shard (%s)" % (nm, a.models_dir))
                ok = False
                continue
            size = os.path.getsize(fp)
            for l, r in rows.items():
                for role, off in enumerate((r["go"], r["uo"], r["do"])):
                    if (r["parts"][role] or "") == nm and off >= size:
                        print("PROBLEM layer %d role %d offset %d is past the end of %s (%d)" % (l, role, off, nm, size))
                        ok = False
    types = {}
    for r in rows.values():
        k = "%s/%s" % (TYPE_NAME.get(r["gu"], r["gu"]), TYPE_NAME.get(r["d"], r["d"]))
        types[k] = types.get(k, 0) + 1
    print("layers %d, version %s, arena payload %.2f GiB, types %s" % (len(rows), version, sum(r["blob"] for r in rows.values()) * ne / 2 ** 30, json.dumps(types, sort_keys=True)))
    print("VERIFY " + ("OK" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out-pack", required=True)
    b.add_argument("--out-models", required=True)
    b.add_argument("--source", nargs=3, action="append", metavar=("NAME", "PACKDIR", "SHARD1"), required=True)
    b.add_argument("--default", required=True)
    b.add_argument("--take", nargs=2, action="append", metavar=("NAME", "LAYERS"))
    b.add_argument("--dense-from")
    b.add_argument("--native-source")
    b.add_argument("--link", choices=["symlink", "hardlink", "copy"], default="symlink")
    b.add_argument("--allow-copy", action="store_true")
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--n-embd", type=int, default=2560)
    b.add_argument("--n-ff", type=int, default=640)
    v = sub.add_parser("verify")
    v.add_argument("pack")
    v.add_argument("--models-dir")
    v.add_argument("--n-embd", type=int, default=2560)
    v.add_argument("--n-ff", type=int, default=640)
    a = ap.parse_args(argv)
    try:
        return cmd_build(a) if a.cmd == "build" else cmd_verify(a)
    except (ValueError, OSError) as e:
        print("ERROR: %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
