#!/usr/bin/env python3
"""head_vocab_classes.py - LEADS.md S14 (vocabulary-probability-weighted lm_head), OFFLINE half only.

The idea (THIRD-PARTY, the IQR-V4 pack: head rows in four bit-width classes chosen by the row's token-probability-weighted output error, 4.0 / 4.5 /
5.0 bits mean): a frequent token's logit error costs more than a rare token's, so spend the head's bytes where p(token) is high.  This tool does the
assignment and the host-side probe; THERE IS NO ENGINE HALF (no mixed-class head kernel or loader exists, so no STRATA_HEAD_VOCAB_CLASSES switch is
coded: LOSSY lane, design only; see the commit text).

    python tools/pancake/head_vocab_classes.py assign ROWS.npy (--ids IDS.txt | --probs P.npy) --out TABLE.vcl [--classes 21,23,13,14] [--base 23]
                                                [--errs E.npy] [--seed 0]
    python tools/pancake/head_vocab_classes.py eval TABLE.vcl ROWS.npy HIDDEN.npy [--base 23]

ROWS.npy: float [vocab, n_embd] (the dequantised head, exported by whoever has the model).  IDS: token ids of a corpus (JSON list or whitespace
integers; the unigram probabilities are the add-0.5 smoothed counts).  HIDDEN.npy: float [steps, n_embd] final hidden states of real decode steps.
Classes are ggml types whose rows the engine's head kernels could hold (23 IQ4_XS, 12 Q4_K, 13 Q5_K, 14 Q6_K, 21 IQ3_S); row bytes are exact for
n_embd (core/hot_overlay.hpp table).  PROXY: the per-row error of a class is, unless --errs gives MEASURED errors [vocab, n_classes], the squared error of
a 32-value group asymmetric round-to-nearest quantiser at that class's nominal bit width (IQ3_S 3, IQ4_XS 4, Q4_K 4, Q5_K 5, Q6_K 6): the shape of the
trade-off, not the GGUF types' real errors (label PROXY in every output).  The assignment minimises sum_v p_v * err_v(class_v) under the byte budget of
the all-`--base` head (Lagrangian bisection, deterministic).  TABLE.vcl (little endian): "VCL1", u32 vocab, u32 n_embd, u32 n_classes, i32 type[n_classes],
u8 class[vocab].
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hot_overlay import TYPES, row_bytes  # noqa: E402

NOMINAL_BITS = {21: 3, 23: 4, 12: 4, 13: 5, 14: 6, 8: 8}
MAGIC = b"VCL1"


def rtn_row_error(rows, bits, group=32):
    """Squared error per row of a `group`-value asymmetric RTN quantiser at `bits` (PROXY of a GGUF type)."""
    v, d = rows.shape
    assert d % group == 0
    x = rows.reshape(v, d // group, group).astype(np.float64)
    lo, hi = x.min(2, keepdims=True), x.max(2, keepdims=True)
    scale = np.maximum(hi - lo, 1e-30) / (2 ** bits - 1)
    q = np.round((x - lo) / scale) * scale + lo
    return ((x - q) ** 2).sum((1, 2))


def quantise_rows(rows, bits, group=32):
    v, d = rows.shape
    x = rows.reshape(v, d // group, group).astype(np.float64)
    lo, hi = x.min(2, keepdims=True), x.max(2, keepdims=True)
    scale = np.maximum(hi - lo, 1e-30) / (2 ** bits - 1)
    return (np.round((x - lo) / scale) * scale + lo).reshape(v, d).astype(np.float32)


def unigram_probs(ids, vocab):
    c = np.bincount(np.asarray(ids, np.int64), minlength=vocab).astype(np.float64)[:vocab] + 0.5
    return c / c.sum()


def assign(weighted_err, class_bytes, budget):
    """weighted_err [V, C], class_bytes [C], budget (total bytes).  Lagrangian: per row the class minimising err + lam * bytes, lam bisected to the
    cheapest feasible plan that spends at most `budget`; ties to the lower class index.  -> int array [V]."""
    v, c = weighted_err.shape
    cb = np.asarray(class_bytes, np.float64)

    def pick(lam):
        return (weighted_err + lam * cb[None, :]).argmin(1)

    lo, hi = 0.0, 1.0
    while cb[pick(hi)].sum() > budget and hi < 1e300:
        hi *= 4.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if cb[pick(mid)].sum() > budget:
            lo = mid
        else:
            hi = mid
    cls = pick(hi)
    # spend what is left: upgrade the rows with the largest error saving per extra byte while the budget holds
    spent = cb[cls].sum()
    order = np.argsort(-cb)             # classes by size, biggest first
    for _ in range(4):
        gain = np.zeros(v)
        best = cls.copy()
        for k in order:
            extra = cb[k] - cb[cls]
            sav = weighted_err[np.arange(v), cls] - weighted_err[:, k]
            ok = (extra > 0) & (sav > 0)
            g = np.where(ok, sav / np.maximum(extra, 1e-9), 0.0)
            better = g > gain
            gain = np.where(better, g, gain)
            best = np.where(better, k, best)
        idx = np.argsort(-gain)
        changed = False
        for i in idx:
            if gain[i] <= 0:
                break
            extra = cb[best[i]] - cb[cls[i]]
            if spent + extra <= budget:
                spent += extra
                cls[i] = best[i]
                changed = True
        if not changed:
            break
    return cls.astype(np.int64)


def write_table(path, types, cls, n_embd):
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<III", len(cls), n_embd, len(types)))
        f.write(struct.pack("<%di" % len(types), *types))
        f.write(np.asarray(cls, np.uint8).tobytes())


def read_table(path):
    b = Path(path).read_bytes()
    if len(b) < 16 or b[:4] != MAGIC:
        raise ValueError("not a VCL1 file")
    v, d, c = struct.unpack_from("<III", b, 4)
    if c == 0 or c > 16 or v == 0 or len(b) != 16 + 4 * c + v:
        raise ValueError("VCL1: size disagrees with its header")
    types = list(struct.unpack_from("<%di" % c, b, 16))
    cls = np.frombuffer(b, np.uint8, v, 16 + 4 * c).astype(np.int64)
    if cls.max() >= c:
        raise ValueError("VCL1: a row names a class that does not exist")
    return types, cls, d


def report(rows, probs, types, cls, base, errs=None):
    v, d = rows.shape
    cb = np.array([row_bytes(t, d) for t in types], np.float64)
    if (cb == 0).any():
        raise SystemExit("a class type cannot hold rows of %d values" % d)
    if errs is None:
        errs = np.stack([rtn_row_error(rows, NOMINAL_BITS[t]) for t in types], 1)
    base_i = types.index(base)
    w = probs[:, None] * errs
    n = np.arange(v)
    return {
        "label": "PROXY (round-to-nearest group quantiser at the nominal bit width) unless --errs gave measured errors",
        "vocab": v, "n_embd": d, "classes": [TYPES[t][2] for t in types],
        "rows_per_class": [int((cls == k).sum()) for k in range(len(types))],
        "prob_mass_per_class": [round(float(probs[cls == k].sum()), 6) for k in range(len(types))],
        "bytes": int(cb[cls].sum()), "bytes_all_base": int(cb[base_i] * v),
        "mean_bits_per_value": round(float(cb[cls].sum()) * 8 / (v * d), 4),
        "weighted_error": float(w[n, cls].sum()), "weighted_error_all_base": float(w[:, base_i].sum()),
        "weighted_error_ratio": float(w[n, cls].sum() / w[:, base_i].sum()),
    }


def cmd_assign(a):
    rows = np.load(a.rows).astype(np.float32)
    v, d = rows.shape
    types = [int(x) for x in a.classes.split(",")]
    if a.base not in types:
        raise SystemExit("--base must be one of --classes")
    if a.probs:
        probs = np.load(a.probs).astype(np.float64)
        probs = probs / probs.sum()
    else:
        txt = Path(a.ids).read_text()
        ids = json.loads(txt) if txt.lstrip().startswith(("[", "{")) else [int(x) for x in txt.replace(",", " ").split()]
        probs = unigram_probs(ids["ids"] if isinstance(ids, dict) else ids, v)
    cb = np.array([row_bytes(t, d) for t in types], np.float64)
    errs = np.load(a.errs).astype(np.float64) if a.errs else np.stack([rtn_row_error(rows, NOMINAL_BITS[t]) for t in types], 1)
    budget = cb[types.index(a.base)] * v
    cls = assign(probs[:, None] * errs, cb, budget)
    write_table(a.out, types, cls, d)
    rep = report(rows, probs, types, cls, a.base, errs if a.errs else None)
    print(json.dumps(rep, indent=1))
    return 0


def cmd_eval(a):
    types, cls, d = read_table(a.table)
    rows = np.load(a.rows).astype(np.float32)
    hid = np.load(a.hidden).astype(np.float32)
    if rows.shape[0] != len(cls) or rows.shape[1] != d or hid.shape[1] != d:
        raise SystemExit("shapes disagree with the table")
    ref = hid @ rows.T
    q_mix = rows.copy()
    for k, t in enumerate(types):
        m = cls == k
        if m.any():
            q_mix[m] = quantise_rows(rows[m], NOMINAL_BITS[t])
    q_base = quantise_rows(rows, NOMINAL_BITS[a.base])

    def stats(q):
        lg = hid @ q.T
        p = np.exp(ref - ref.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        r = np.exp(lg - lg.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
        kl = (p * (np.log(p + 1e-30) - np.log(r + 1e-30))).sum(1).mean()
        return {"top1_agreement": float((lg.argmax(1) == ref.argmax(1)).mean()), "mean_kl": float(kl)}
    print(json.dumps({"label": "PROXY quantiser; head alone, steps given", "steps": int(hid.shape[0]), "mixed_classes": stats(q_mix),
                      "all_base": stats(q_base)}, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("assign")
    s.add_argument("rows")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--ids")
    g.add_argument("--probs")
    s.add_argument("--out", required=True)
    s.add_argument("--classes", default="21,23,13,14")
    s.add_argument("--base", type=int, default=23)
    s.add_argument("--errs")
    s.set_defaults(fn=cmd_assign)
    e = sp.add_parser("eval")
    e.add_argument("table")
    e.add_argument("rows")
    e.add_argument("hidden")
    e.add_argument("--base", type=int, default=23)
    e.set_defaults(fn=cmd_eval)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
