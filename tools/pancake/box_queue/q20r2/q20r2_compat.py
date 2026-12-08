#!/usr/bin/env python3
"""q20r2_compat.py - does a donor pack (IQ2_XS / IQ3_S) of Qwen3.8-Flash-Next share the Q2_0 pack's expert channel basis?
Runs ON THE BOX (python3 + numpy; gguf-py optional), NOT RUN, UNTESTED.  READ-ONLY on both GGUFs.
Premise of the hybrid-pack idea (tools/pancake/q20_hybrid_plan.py): for the same (layer, expert) the dequantised weights of both
packs agree up to quantisation noise.  GSQ-RCO may permute channels (the 'RCO' part is unexplained here): if so the correlation
is ~0 and a hybrid is impossible without re-permuting.  PASS = median Pearson r >= 0.8 over the sampled experts for gate, up, down
(2-bit noise alone cannot push a shared-basis pair far below that); FAIL otherwise.
usage: q20r2_compat.py Q2_0_SHARD1.gguf DONOR_SHARD1.gguf [--layers 0,10,24,47] [--experts 0,17,255]
"""
import sys, argparse
import numpy as np
try:
    import gguf
except ImportError:
    sys.exit("needs gguf-py: pip install gguf (and, for type 42 = Q2_0, the repo's terminal/tools/gguf_writer.dequantize_q2_0)")
sys.path.insert(0, "terminal/tools")

def dequant(t, row_slice):
    """One expert slice of a 3D tensor [n_expert, rows, cols] -> float32 [rows, cols]."""
    ty = int(t.tensor_type)
    raw = t.data  # memmap, shape [n_expert, rows, bytes_per_row] for quantised types
    sl = np.asarray(raw[row_slice])
    if ty == 42:
        from gguf_writer import dequantize_q2_0
        return dequantize_q2_0(sl)
    return gguf.quants.dequantize(sl, t.tensor_type).astype(np.float32)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--layers", default="0,10,24,47"); ap.add_argument("--experts", default="0,17,255")
    o = ap.parse_args()
    A, B = gguf.GGUFReader(o.a), gguf.GGUFReader(o.b)
    ta = {t.name: t for t in A.tensors}; tb = {t.name: t for t in B.tensors}
    res = {"gate": [], "up": [], "down": []}
    for l in map(int, o.layers.split(",")):
        for role, nm in (("gate", "ffn_gate_exps"), ("up", "ffn_up_exps"), ("down", "ffn_down_exps")):
            k = "blk.%d.%s.weight" % (l, nm)
            if k not in ta or k not in tb:
                print("missing", k, "(a shard boundary? pass the other shard)"); continue
            for e in map(int, o.experts.split(",")):
                wa = dequant(ta[k], e).ravel(); wb = dequant(tb[k], e).ravel()
                if wa.shape != wb.shape: print("SHAPE MISMATCH", k, wa.shape, wb.shape); continue
                r = float(np.corrcoef(wa, wb)[0, 1]); res[role].append(r)
                print("layer %d %s expert %d r=%.3f" % (l, role, e, r))
    ok = all(v and np.median(v) >= 0.8 for v in res.values())
    for role, v in res.items(): print(role, "median r", (float(np.median(v)) if v else None), "n", len(v))
    print("COMPAT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
