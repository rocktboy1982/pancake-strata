#!/usr/bin/env python3
"""q20r2_compat2.py - does a donor pack (IQ2_XS / IQ3_S) of Qwen3.8-Flash-Next share the Q2_0 pack's expert channel basis?   (stage q20r2compat2)
Runs ON THE BOX with the python of $D/tmp-gguf-venv (gguf + numpy), NOT RUN, UNTESTED ON THE BOX.  READ-ONLY on both GGUFs (np.memmap of a few expert slices).

Replaces q20r2_compat.py (stage q20r2compat, FAILED rc 1: no gguf module).  Three defects of the first script were found while preparing this one:
  1. `pip install gguf` alone would NOT have fixed it: gguf-py has no enum member for ggml type 42 (Q2_0), so gguf.GGUFReader(Q2_0 shard) raises (the repo's own
     terminal/tools/gguf_reader.py says so in its header).  Here BOTH files' tensor tables are read with the repo's GGUFFile (header only, knows type 42).
  2. the first script passed a 2-D numpy slice [rows, bytes] to gguf_writer.dequantize_q2_0(raw: bytes), which counts blocks as len(raw)//18 and reads with struct: wrong for a numpy
     matrix.  Here the slice is flattened per row and Q2_0 is dequantised with a numpy version; the FIRST block of every Q2_0 slice is cross-checked against the repo's
     dequantize_q2_0 (a mismatch is rc 3: the numpy decode is not trusted then).
  3. its sys.path.insert(0, "terminal/tools") needed the cwd to be a checkout; here --tools gives the directory (the stage passes the one q20_gguf_venv.sh found).
Premise of the hybrid-pack idea (tools/pancake/q20_hybrid_plan.py): for the same (layer, expert) the dequantised weights of both packs agree up to quantisation noise.  GSQ-RCO may
permute channels (the 'RCO' part is unexplained here): if so the correlation is ~0 and a hybrid is impossible without re-permuting.
PASS = median Pearson r >= MIN_R (default 0.5, --min-r) over the sampled experts for gate, up, down AND the control median (the same expert of A against a DIFFERENT expert of B, which
shares no signal) below MIN_R/2.  The first script's 0.8 was too strict: two independent 2-bit quantisations of one weight matrix correlate at about r1*r2 (the repo's own Q2_0 writer
gives r~0.75 against the exact weights on Gaussian data), i.e. ~0.7 for a Q2_0 vs IQ2_XS pair with an IDENTICAL basis; a permuted basis gives ~0.  Bands printed: r >= 0.8 clearly shared,
0.5-0.8 shared but noisy, < 0.5 not shared / permuted (rc 1).
rc: 0 PASS, 1 FAIL (a real finding), 2 environment/input problem (missing file, no tensors sampled), 3 numpy Q2_0 decode disagrees with the repo's.
usage: q20r2_compat2.py --tools DIR Q2_0_SHARD1.gguf DONOR_SHARD1.gguf [--layers 0,10,24,47] [--experts 0,17,255]
"""
import argparse
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--tools", required=True, help="the repo's terminal/tools directory (gguf_reader.py, gguf_writer.py), or @FILE holding that path")
ap.add_argument("--layers", default="0,10,24,47")
ap.add_argument("--experts", default="0,17,255")
ap.add_argument("--min-r", type=float, default=0.5)
o = ap.parse_args()
tools = open(o.tools[1:]).read().strip() if o.tools.startswith("@") else o.tools   # "@FILE": the directory is the first line of FILE (results/q20gguf-tools.txt)
sys.path.insert(0, tools)
try:
    import gguf
    from gguf_reader import GGUFFile, BLOCK_GEOMETRY
    from gguf_writer import dequantize_q2_0 as repo_dequantize_q2_0
except ImportError as e:
    sys.exit("environment: %s (run this with $D/tmp-gguf-venv/bin/python and --tools <checkout>/terminal/tools)" % e)


def q2_0_np(raw):
    """raw uint8 [rows, nb*18] -> float32 [rows, nb*64]; block = f16 d + 16 bytes, weight j = ((qs[j//4] >> 2*(j%4)) & 3) - 1) * d (as gguf_writer.dequantize_q2_0)."""
    rows = raw.shape[0]
    b = np.ascontiguousarray(raw).reshape(rows, -1, 18)
    d = np.ascontiguousarray(b[:, :, :2]).view("<f2").astype(np.float32).reshape(rows, -1, 1)
    qs = b[:, :, 2:]
    codes = (qs[:, :, :, None] >> (2 * np.arange(4, dtype=np.uint8))[None, None, None, :]) & 3
    return ((codes.reshape(rows, -1, 64).astype(np.float32) - 1.0) * d).reshape(rows, -1)


class Pack:
    def __init__(self, path):
        self.path = path
        self.f = GGUFFile(path)
        self.t = {t.name: t for t in self.f.tensors}

    def expert(self, name, e):
        """float32 [rows, cols] of expert e of the 3-D tensor `name`; None when the tensor is not in this shard / not 3-D / e out of range."""
        t = self.t.get(name)
        if t is None or len(t.shape) != 3 or e >= t.shape[2]:
            return None
        cols, rows, nexp = t.shape
        elems, blk = BLOCK_GEOMETRY[t.type_name]
        bpr = cols // elems * blk
        off = self.f.data_start + t.offset + e * rows * bpr
        raw = np.asarray(np.memmap(self.path, dtype=np.uint8, mode="r", offset=off, shape=(rows, bpr)))
        if t.type_name == "Q2_0":
            w = q2_0_np(raw)
            ref = repo_dequantize_q2_0(bytes(raw[0, :18]))
            if not np.allclose(w[0, :64], ref, rtol=0, atol=1e-6):
                print("Q2_0 numpy decode DISAGREES with gguf_writer.dequantize_q2_0 on the first block of", name, "expert", e)
                sys.exit(3)
            return w
        qt = getattr(gguf.GGMLQuantizationType, t.type_name, None)
        if qt is None:
            print("donor type %s of %s is not in gguf-py: skipped" % (t.type_name, name))
            return None
        return np.asarray(gguf.quants.dequantize(np.ascontiguousarray(raw), qt), dtype=np.float32)


def main():
    A, B = Pack(o.a), Pack(o.b)
    print("A %s: %s" % (o.a.rsplit("/", 1)[-1], A.f.by_type()))
    print("B %s: %s" % (o.b.rsplit("/", 1)[-1], B.f.by_type()))
    res = {"gate": [], "up": [], "down": []}
    ctl = {"gate": [], "up": [], "down": []}
    exps = [int(x) for x in o.experts.split(",")]
    for l in map(int, o.layers.split(",")):
        for role, nm in (("gate", "ffn_gate_exps"), ("up", "ffn_up_exps"), ("down", "ffn_down_exps")):
            k = "blk.%d.%s.weight" % (l, nm)
            if k not in A.t or k not in B.t:
                print("missing", k, "in A" if k not in A.t else "in B", "(a shard boundary? pass the other shard)")
                continue
            print("%s: A %s %s, B %s %s" % (k, A.t[k].type_name, A.t[k].shape, B.t[k].type_name, B.t[k].shape))
            for ei, e in enumerate(exps):
                wa = A.expert(k, e)
                wb = B.expert(k, e)
                if wa is None or wb is None:
                    continue
                if wa.shape != wb.shape:
                    print("SHAPE MISMATCH", k, wa.shape, wb.shape)
                    continue
                r = float(np.corrcoef(wa.ravel(), wb.ravel())[0, 1])
                res[role].append(r)
                e2 = exps[(ei + 1) % len(exps)]
                wc = B.expert(k, e2) if e2 != e else None
                rc_ = float(np.corrcoef(wa.ravel(), wc.ravel())[0, 1]) if wc is not None and wc.shape == wa.shape else None
                if rc_ is not None:
                    ctl[role].append(rc_)
                print("layer %d %s expert %d r=%.3f   control (A %d vs B %d) r=%s" % (l, role, e, r, e, e2, "%.3f" % rc_ if rc_ is not None else "n/a"), flush=True)
    for role, v in res.items():
        print(role, "median r", (float(np.median(v)) if v else None), "n", len(v))
    if not any(res.values()):
        print("COMPAT NO-DATA (no tensor sampled: wrong shard or layers)")
        sys.exit(2)
    for role, v in ctl.items():
        print(role, "control median r", (float(np.median(v)) if v else None), "n", len(v))
    ok = all(v and np.median(v) >= o.min_r for v in res.values()) and all((not v) or abs(np.median(v)) < o.min_r / 2 for v in ctl.values())
    for role, v in res.items():
        if v:
            m = float(np.median(v))
            print(role, "band:", "clearly shared (>=0.8)" if m >= 0.8 else "shared but noisy (0.5-0.8)" if m >= 0.5 else "NOT shared / permuted (<0.5)")
    print("COMPAT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
