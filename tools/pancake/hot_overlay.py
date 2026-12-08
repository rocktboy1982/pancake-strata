#!/usr/bin/env python3
"""hot_overlay.py - LEADS.md S15 (protected hot experts at a higher precision), the offline half.

The idea (THIRD-PARTY, hipfire's Flash-Next recipe: ten experts kept in bf16, five-bit down projections recover about 80% of what bf16 down
projections would for +4% bytes): the most routed (layer, expert) pairs are served from a higher-quality copy than the pack holds.  This tool
(1) picks the hot set from our own routing counts, (2) does the memory math for the card and the arena, (3) writes the HOV1 overlay file that
the engine's STRATA_HOT_OVERLAY switch validates (core/hot_overlay.hpp), taking the hot experts' rows from a HIGHER-PRECISION GGUF of the same
model.  It never quantises: the source GGUF must already hold the overlay types (a Q8_0 or Q5_0-down build of the model); a tensor of another
type is refused, never converted.  The engine side only validates and logs today (serving is NOT wired: see the header); numbers here about
quality are the ESTIMATE formula printed by `select`, not a measurement.

    python tools/pancake/hot_overlay.py recipes                                  blob bytes of the candidate type pairs (2560 x 640)
    python tools/pancake/hot_overlay.py select (--profile STRP | --trace T [T..] | --counts C.json) (--per-layer K | --budget-mib M) \
                 --recipe NAME [--slots N --slot-bytes B --base-blob B --out hot.json] [--recovered R]
    python tools/pancake/hot_overlay.py build  hot.json --source SRC.gguf --recipe NAME --out overlay.hov [--base-blob B]
    python tools/pancake/hot_overlay.py verify overlay.hov [--slot-bytes B]

Inputs for `select`: --profile = a data/expert-profile*.bin ranking (STRP; ranks only, no counts: a per-layer hot set by rank, no pick share);
--trace = `--dump-routing` files (records int32 layer, int32 k, k int32 ids, k int32 weights; the counts and the pick share are exact);
--counts = JSON {"counts": [[...512 per layer...] x 48]} or a bare list of lists.  Selection rules are the C++ header's (hot_select_per_layer /
hot_select_budget), pinned by a golden vector in test_hot_overlay.py and in src/core/hot_overlay_test.cpp.
"""
import argparse
import json
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
N_LAYERS, N_EXPERT, N_EMBD, N_FF = 48, 512, 2560, 640     # Qwen3.8-Flash-Next (geometry.hpp defaults)

# ggml type -> (values per block, bytes per block, name); the same table as hot_type_info() in core/hot_overlay.hpp (a test compares them)
TYPES = {
    1: (1, 2, "F16"), 30: (1, 2, "BF16"), 2: (32, 18, "Q4_0"), 6: (32, 22, "Q5_0"), 7: (32, 24, "Q5_1"), 8: (32, 34, "Q8_0"),
    12: (256, 144, "Q4_K"), 13: (256, 176, "Q5_K"), 14: (256, 210, "Q6_K"), 17: (256, 74, "IQ2_XS"), 20: (32, 18, "IQ4_NL"),
    21: (256, 110, "IQ3_S"), 23: (256, 136, "IQ4_XS"), 42: (64, 18, "Q2_0"),
}
# gate/up and down types the engine's grouped expert kernels already take (engine/src/kernels/cuda/i8_expert.cuh i8_gu_type / i8_d_type; the
# n_ff = 640 shape rules out the K-quants for down by row size).  BF16 / F16 need a new kernel: flagged "NEW KERNEL" in the table.
GPU_GU = {8, 12, 13, 14, 17, 21, 22, 23, 42, 16, 18, 29}
GPU_D = {20, 42, 6, 8, 7}
# recipe name -> (gate/up type, down type)
RECIPES = {
    "base-q2_0": (42, 42),
    "down-q5_0": (42, 6),        # five-bit down only (the recipe's cheap step); mixed (gu, d) blobs exist in the pack format
    "down-q8_0": (42, 8),
    "guq4k-down-q5_0": (12, 6),
    "guq5k-down-q5_0": (13, 6),
    "q8_0": (8, 8),
    "bf16": (30, 30),            # the author's choice; not servable by today's kernels
}
KB_HEADER, KB_ENTRY = 32, 24


def row_bytes(t, n):
    if t not in TYPES:
        return 0
    v, b, _ = TYPES[t]
    return n // v * b if n > 0 and n % v == 0 else 0


def blob_bytes(gu, d, n_embd=N_EMBD, n_ff=N_FF):
    g, dn = row_bytes(gu, n_embd), row_bytes(d, n_ff)
    return 2 * n_ff * g + n_embd * dn if g > 0 and dn > 0 else 0


def servable(gu, d):
    return gu in GPU_GU and d in GPU_D


# ---------------------------------------------------------------------------------------------------- selection (mirrors the header)
def select_per_layer(counts, k):
    """k most counted experts of every layer; ties: lower expert index; never-routed experts are not taken.  -> sorted [(layer, expert)]."""
    out = []
    for layer, row in enumerate(counts):
        order = sorted(range(len(row)), key=lambda e: (-row[e], e))
        take = [e for e in order[:max(0, k)] if row[e] > 0]
        out += [(layer, e) for e in sorted(take)]
    return out


def select_budget(counts, extra_per_expert, budget_bytes):
    """Experts of all layers by count (ties: lower layer, then lower expert), each costing extra_per_expert, until the budget is spent."""
    if extra_per_expert <= 0:
        return []
    ne = len(counts[0]) if counts else 0
    flat = sorted(((layer * ne + e) for layer in range(len(counts)) for e in range(ne)), key=lambda i: (-counts[i // ne][i % ne], i))
    max_n = budget_bytes // extra_per_expert
    out = []
    for i in flat:
        if len(out) >= max_n or counts[i // ne][i % ne] == 0:
            break
        out.append((i // ne, i % ne))
    return sorted(out)


def counts_from_profile(path):
    """A STRP ranking -> pseudo counts that keep the rank order (rank r of R gets R - r): NOT routing counts, only a way to reuse the selection."""
    b = Path(path).read_bytes()
    if b[:4] != b"STRP":
        raise SystemExit(f"{path}: not a Strata profile")
    _, nl, ne, _, n = struct.unpack_from("<5I", b, 4)
    counts = [[0] * ne for _ in range(nl)]
    for i in range(n):
        layer, e = struct.unpack_from("<HH", b, 24 + 4 * i)
        counts[layer][e] = n - i
    return counts


def counts_from_traces(paths, n_layers=N_LAYERS, n_expert=N_EXPERT):
    counts = [[0] * n_expert for _ in range(n_layers)]
    for p in paths:
        blob = Path(p).read_bytes()
        off = 0
        while off + 8 <= len(blob):
            layer, k = struct.unpack_from("<ii", blob, off)
            off += 8
            if k < 0 or off + 8 * k > len(blob):
                break
            for e in struct.unpack_from("<%di" % k, blob, off):
                if 0 <= layer < n_layers and 0 <= e < n_expert:
                    counts[layer][e] += 1
            off += 8 * k
    return counts


def load_counts(path):
    d = json.loads(Path(path).read_text())
    return d["counts"] if isinstance(d, dict) else d


# ---------------------------------------------------------------------------------------------------- plan / memory math
def plan(entries, recipe, base_blob, slot_bytes=0, slots=0, n_embd=N_EMBD, n_ff=N_FF):
    gu, d = RECIPES[recipe]
    ob = blob_bytes(gu, d, n_embd, n_ff)
    if ob == 0:
        raise SystemExit(f"recipe {recipe}: the type pair does not fit {n_embd} x {n_ff}")
    n = len(entries)
    extra = n * (ob - base_blob)
    p = {"recipe": recipe, "types": [TYPES[gu][2], TYPES[d][2]], "entries": n, "overlay_blob_bytes": ob, "base_blob_bytes": base_blob,
         "overlay_bytes": n * ob, "extra_bytes": extra, "servable_by_existing_kernels": servable(gu, d)}
    if slot_bytes > 0 and extra > 0:
        p["slots_displaced"] = -(-extra // slot_bytes)
        if slots > 0:
            p["slots_displaced_pct"] = round(100.0 * p["slots_displaced"] / slots, 2)
    return p


def pick_share(counts, entries):
    tot = sum(sum(r) for r in counts)
    hot = sum(counts[layer][e] for layer, e in entries)
    return hot / tot if tot else 0.0


# ---------------------------------------------------------------------------------------------------- HOV1
def write_hov1(path, entries, blobs, n_layers, n_expert, n_embd, n_ff, base_blob):
    """entries: sorted [(layer, expert, gu, d)], blobs: parallel list of bytes.  Blobs are 64-byte aligned after the table."""
    table_end = KB_HEADER + len(entries) * KB_ENTRY
    off = (table_end + 63) // 64 * 64
    offs = []
    for b in blobs:
        offs.append(off)
        off = (off + len(b) + 63) // 64 * 64
    with open(path, "wb") as f:
        f.write(b"HOV1" + struct.pack("<7I", 1, n_layers, n_expert, n_embd, n_ff, len(entries), base_blob))
        for (layer, e, gu, d), b, o in zip(entries, blobs, offs):
            f.write(struct.pack("<HHiiIQ", layer, e, gu, d, len(b), o))
        for b, o in zip(blobs, offs):
            f.write(b"\0" * (o - f.tell()))
            f.write(b)


def read_hov1(path):
    """Strict reader with the C++ parser's refusals.  -> dict(header, entries [(layer, expert, gu, d, bytes, offset)])."""
    b = Path(path).read_bytes()
    size = len(b)
    if size < KB_HEADER:
        raise ValueError("shorter than the 32-byte header")
    if b[:4] != b"HOV1":
        raise ValueError("not a HOV1 file")
    ver, nl, ne, n_embd, n_ff, n, base = struct.unpack_from("<7I", b, 4)
    if ver != 1:
        raise ValueError("unknown HOV1 version")
    if not (0 < nl <= 4096 and 0 < ne <= 65536 and 0 < n_embd <= 1 << 20 and 0 < n_ff <= 1 << 20):
        raise ValueError("geometry out of range")
    if n > 1 << 20 or n > nl * ne:
        raise ValueError("entry count out of range")
    table_end = KB_HEADER + n * KB_ENTRY
    if size < table_end:
        raise ValueError("the entry table is cut short")
    ents, prev, iv = [], -1, []
    for i in range(n):
        layer, e, gu, d, nb, off = struct.unpack_from("<HHiiIQ", b, KB_HEADER + i * KB_ENTRY)
        if layer >= nl or e >= ne:
            raise ValueError(f"entry {i}: layer or expert out of range")
        key = layer * ne + e
        if key <= prev:
            raise ValueError(f"entry {i}: not strictly ascending by (layer, expert)")
        prev = key
        want = blob_bytes(gu, d, n_embd, n_ff)
        if want <= 0:
            raise ValueError(f"entry {i}: type pair {gu}/{d} does not fit the geometry")
        if nb != want:
            raise ValueError(f"entry {i}: blob bytes disagree with its types")
        if off < table_end or off % 64 or off > size or nb > size - off:
            raise ValueError(f"entry {i}: blob outside the file, before the table or unaligned")
        iv.append((off, off + nb))
        ents.append((layer, e, gu, d, nb, off))
    iv.sort()
    for a, c in zip(iv, iv[1:]):
        if c[0] < a[1]:
            raise ValueError("two blobs overlap")
    return {"n_layers": nl, "n_expert": ne, "n_embd": n_embd, "n_ff": n_ff, "base_blob": base, "entries": ents}


# ---------------------------------------------------------------------------------------------------- a minimal GGUF reader (v2/v3)
class Gguf:
    """Header + tensor infos only; tensor bytes are read on demand.  Enough for [ne0, ne1, n_expert] expert tensors."""
    _SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        f = self.f
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"{path}: GGUF version {ver}")
        self.align = 32
        for _ in range(n_kv):
            key = self._str()
            val = self._val(struct.unpack("<I", f.read(4))[0])
            if key == "general.alignment":
                self.align = int(val)
        self.tensors = {}
        for _ in range(n_t):
            name = self._str()
            nd = struct.unpack("<I", f.read(4))[0]
            shape = struct.unpack("<%dQ" % nd, f.read(8 * nd))
            typ, off = struct.unpack("<IQ", f.read(12))
            self.tensors[name] = (typ, shape, off)
        pos = f.tell()
        self.data = (pos + self.align - 1) // self.align * self.align

    def _str(self):
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n).decode("utf-8", "replace")

    def _val(self, t):
        f = self.f
        if t in self._SIZES:
            raw = f.read(self._SIZES[t])
            fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}[t]
            return struct.unpack("<" + fmt, raw)[0]
        if t == 8:
            return self._str()
        if t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            return [self._val(et) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {t}")

    def expert_slab(self, name, expert):
        """The bytes of expert `expert` of a [ne0, ne1, n_expert] tensor, and its type."""
        typ, shape, off = self.tensors[name]
        if len(shape) != 3:
            raise ValueError(f"{name}: not a 3-D expert tensor")
        ne0, ne1, ne2 = shape
        slab = ne1 * row_bytes(typ, ne0)
        if slab == 0 or expert >= ne2:
            raise ValueError(f"{name}: type {typ} cannot hold rows of {ne0} values (or expert out of range)")
        self.f.seek(self.data + off + expert * slab)
        b = self.f.read(slab)
        if len(b) != slab:
            raise ValueError(f"{name}: the file is cut short")
        return typ, b


def build(hot, source, recipe, out, base_blob, n_layers=N_LAYERS, n_expert=N_EXPERT, n_embd=N_EMBD, n_ff=N_FF):
    """Writes the HOV1 file of `hot` (sorted [(layer, expert)]) from SOURCE's tensors; the geometry is Flash-Next's unless given (tests use a tiny one)."""
    gu, d = RECIPES[recipe]
    g = Gguf(source)
    entries, blobs = [], []
    for layer, e in hot:
        parts = []
        for role, want in (("gate", gu), ("up", gu), ("down", d)):
            typ, b = g.expert_slab(f"blk.{layer}.ffn_{role}_exps.weight", e)
            if typ != want:
                raise SystemExit(f"blk.{layer}.ffn_{role}_exps.weight is ggml type {typ}, the recipe {recipe} needs {want}")
            parts.append(b)
        entries.append((layer, e, gu, d))
        blobs.append(b"".join(parts))
    write_hov1(out, entries, blobs, n_layers, n_expert, n_embd, n_ff, base_blob)
    return len(entries)


# ---------------------------------------------------------------------------------------------------- CLI
def cmd_recipes(_):
    base = blob_bytes(42, 42)
    print(f"{'recipe':<18}{'gate/up':<8}{'down':<8}{'blob B':>10}{'x base':>8}{'extra B':>10}  GPU kernels")
    for name, (gu, d) in RECIPES.items():
        ob = blob_bytes(gu, d)
        print(f"{name:<18}{TYPES[gu][2]:<8}{TYPES[d][2]:<8}{ob:>10,}{ob / base:>8.2f}{ob - base:>10,}  "
              f"{'existing' if servable(gu, d) else 'NEW KERNEL'}")
    return 0


def cmd_select(a):
    if a.profile:
        counts, exact = counts_from_profile(a.profile), False
    elif a.trace:
        counts, exact = counts_from_traces(a.trace), True
    else:
        counts, exact = load_counts(a.counts), True
    gu, d = RECIPES[a.recipe]
    ob = blob_bytes(gu, d)
    base = a.base_blob
    if a.per_layer is not None:
        hot = select_per_layer(counts, a.per_layer)
    else:
        hot = select_budget(counts, max(1, ob - base), int(a.budget_mib * 1048576))
    p = plan(hot, a.recipe, base, a.slot_bytes, a.slots)
    p["host_ram_bytes_if_mapped"] = p["overlay_bytes"]
    out = {"recipe": a.recipe, "hot": [list(x) for x in hot], "plan": p, "counts_are_routing_counts": exact}
    if exact:
        f = pick_share(counts, hot)
        out["pick_share"] = round(f, 6)
        out["pick_share_label"] = "MEASURED on the trace given (share of routed expert picks that land on the hot set)"
        if a.recovered is not None:
            out["estimate"] = {"label": "ESTIMATE (model, not a measurement)", "model": "relative expert error mass removed = pick_share x recovered",
                               "recovered": a.recovered, "removed": round(f * a.recovered, 6)}
    else:
        out["note"] = "profile = ranks only: no pick share"
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


def cmd_build(a):
    hot = [tuple(x) for x in json.loads(Path(a.hot).read_text())["hot"]]
    n = build(hot, a.source, a.recipe, a.out, a.base_blob)
    print(f"wrote {a.out}: {n} experts, recipe {a.recipe}")
    return 0


def cmd_verify(a):
    try:
        h = read_hov1(a.file)
    except ValueError as ex:
        print(f"REFUSED: {ex}")
        return 1
    tot = sum(e[4] for e in h["entries"])
    extra = tot - len(h["entries"]) * h["base_blob"]
    print(f"{len(h['entries'])} experts, overlay {tot / 1048576:.1f} MiB, extra over base {extra / 1048576:+.1f} MiB (base blob {h['base_blob']} B)")
    if a.slot_bytes and extra > 0:
        print(f"arena slots displaced: {-(-extra // a.slot_bytes)}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("recipes").set_defaults(fn=cmd_recipes)
    s = sp.add_parser("select")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--profile")
    g.add_argument("--trace", nargs="+")
    g.add_argument("--counts")
    m = s.add_mutually_exclusive_group(required=True)
    m.add_argument("--per-layer", type=int)
    m.add_argument("--budget-mib", type=float)
    s.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    s.add_argument("--base-blob", type=int, default=blob_bytes(42, 42))
    s.add_argument("--slot-bytes", type=int, default=0)
    s.add_argument("--slots", type=int, default=0)
    s.add_argument("--recovered", type=float, default=None, help="fraction of the hot experts' error the recipe removes (an INPUT: no default)")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_select)
    b = sp.add_parser("build")
    b.add_argument("hot")
    b.add_argument("--source", required=True)
    b.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    b.add_argument("--out", required=True)
    b.add_argument("--base-blob", type=int, default=blob_bytes(42, 42))
    b.set_defaults(fn=cmd_build)
    v = sp.add_parser("verify")
    v.add_argument("file")
    v.add_argument("--slot-bytes", type=int, default=0)
    v.set_defaults(fn=cmd_verify)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
