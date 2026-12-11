#!/usr/bin/env python3
"""Offline checker for the two-stage verify head with a norm bound (lead STRATA_HEAD_BOUND_PRUNE, serboox d1eea56e6b).

THE IDEA.  The greedy verify head is argmax_v <W_v, x> over a ~248K-row vocabulary.  Stage 1 gets, per row v, an
approximate logit a_v and a slack s_v with |<W_v, x> - a_v| <= s_v (Cauchy-Schwarz on what stage 1 did not read:
s_v = ||unread part of W_v|| * ||matching part of x||).  With lo = max_u (a_u - s_u) (a lower bound on the maximum
logit) every row with a_v + s_v < lo can never be the argmax.  Stage 2 reads the survivors in full.

EXACTNESS (class E0, argued).  Let v* be the argmax of the exact logit l_v = <W_v, x> (the number the engine's own head
kernel produces).  l_v* >= l_u for all u, so l_v* >= max_u l_u >= max_u (a_u - s_u) = lo, and a_v* + s_v* >= l_v* >= lo,
so v* is never pruned (ties: a row equal to the max is kept, the compare is `<`).  The result is the same token as the
full head as long as (1) stage 2 computes l_v with the engine's own arithmetic and the same lowest-index tie rule, and (2)
the bound is evaluated with a margin that covers the float rounding of a_v and s_v (a few ulp relative).  This script
computes in float64, so (2) is not what it tests: it tests the LOGIC (argmax never lost) and the PRUNE RATE.

THREE BOUNDS are compared (all exact by the argument above):
  cs      stage 1 reads nothing but a per-row norm table: a_v = 0, s_v = ||W_v|| * ||x||, lo = the exact logit of ONE
          candidate (here the TRUE argmax: an oracle, the best case for the bound, e.g. a perfect draft token).
  prefix  stage 1 reads the first p of the dimensions: a_v = <W_v[:k], x[:k]>, s_v = ||W_v[k:]|| * ||x[k:]||.
  bitplane stage 1 reads the high 4 bits of a Q6_K-like code (codes>>2), the unread part is the low 2 bits:
          a_v = <W_hi, x>, s_v = rho_v * ||x||, rho_v = ||W_v - W_hi_v||.  This is what the existing CUDA-only
          vhead_bitplane (engine/src/kernels/cuda/vhead_bitplane.cu, sm_80+) does.
The report gives, per bound: the mean fraction of rows pruned, the head bytes read (stage 1 + survivors' stage 2, as a
fraction of one full head read), the argmax rows lost (must be 0) and the decode-% ceiling for an assumed head share.

MODES (command line):
  synth  a synthetic head and hidden vectors (planted argmax `--gap` logit-standard-deviations above the field).
  files  your own data: --rows head.npy (V x N float32/16, DEQUANTISED output.weight) and --x hidden.npy (H x N float32).
  logits real STRATA_LOGITS_DUMP records + head row norms: an OPTIMISTIC ceiling that needs no hidden-vector dump
         (||x|| is replaced by its smallest possible value max_v |l_v| / ||W_v||, and a_v by l_v).
  rows-from-gguf  (box) write head.npy / norms.npy from a GGUF with the `gguf` python package (not run on the PC).

Run with `python -I tools/pancake/head_bound_check.py <mode> ...` (numpy needed; nothing is written unless --out).
No GPU, no engine.  KILL RULE (MOD_PLAN lead 13): fewer than 60 % of the rows pruned by the best exact bound on real
data -> the lead is dead.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys

import numpy as np

Q6K_HI_BYTES = 146.0 / 210.0   # per 256-weight Q6_K block: 128 B high nibbles + 16 B scales + 2 B d, of 210 B


def quantize_q6k_like(w: np.ndarray):
    """Rows `w` (R x N, N % 16 == 0) -> (codes 0..63 as int16, per-16-block scales float32).  w ~ s * (q - 32)."""
    r, n = w.shape
    blk = w.reshape(r, n // 16, 16)
    s = np.abs(blk).max(axis=2, keepdims=True) / 31.0
    s = np.where(s == 0.0, 1.0, s)
    q = np.clip(np.rint(blk / s) + 32, 0, 63).astype(np.int16)
    return q, s.astype(np.float32)


def planes(w: np.ndarray):
    """The dequantised rows and the high-4-bit approximation (midpoint reconstruction of the dropped 2 bits)."""
    q, s = quantize_q6k_like(w)
    r, n = w.shape
    full = (s * (q.astype(np.float32) - 32.0)).reshape(r, n)
    hi = (s * ((q >> 2 << 2).astype(np.float32) + 1.5 - 32.0)).reshape(r, n)
    return full.astype(np.float64), hi.astype(np.float64)


class Acc:
    """Accumulates, per bound, over hidden vectors x chunks of rows."""

    def __init__(self, h: int, prefixes):
        self.h = h
        self.prefixes = list(prefixes)
        self.names = ["cs"] + [f"prefix{p:g}" for p in self.prefixes] + ["bitplane"]
        self.parts = {k: [] for k in self.names}   # name -> list of (a, s) arrays V_chunk x H
        self.exact = []

    def add(self, full: np.ndarray, hi: np.ndarray, x: np.ndarray):
        n = full.shape[1]
        xn = np.linalg.norm(x, axis=1)                         # H
        exact = full @ x.T                                     # R x H
        self.exact.append(exact)
        wn = np.linalg.norm(full, axis=1)[:, None]
        self.parts["cs"].append((np.zeros_like(exact), wn * xn[None, :]))
        for p in self.prefixes:
            k = (int(round(n * p)) // 16) * 16
            a = full[:, :k] @ x[:, :k].T
            tn = np.linalg.norm(full[:, k:], axis=1)[:, None] if k < n else np.zeros_like(wn)
            xt = np.linalg.norm(x[:, k:], axis=1) if k < n else np.zeros_like(xn)
            self.parts[f"prefix{p:g}"].append((a, tn * xt[None, :]))
        rho = np.linalg.norm(full - hi, axis=1)[:, None]
        self.parts["bitplane"].append((hi @ x.T, rho * xn[None, :]))

    def report(self, head_share: float):
        exact = np.concatenate(self.exact, axis=0)             # V x H
        v = exact.shape[0]
        top = exact.max(axis=0)
        argm = exact.argmax(axis=0)
        out = {}
        for name in self.names:
            a = np.concatenate([p[0] for p in self.parts[name]], axis=0)
            s = np.concatenate([p[1] for p in self.parts[name]], axis=0)
            if name == "cs":
                lo = top                                        # oracle candidate: its exact logit
            else:
                lo = (a - s).max(axis=0)
            surv = (a + s) >= lo[None, :]
            lost = int((~surv[argm, np.arange(exact.shape[1])]).sum())
            surv_frac = float(surv.mean())
            if name == "cs":
                read = surv_frac                                # nothing read in stage 1 (norm table only)
            elif name == "bitplane":
                read = Q6K_HI_BYTES + (1.0 - Q6K_HI_BYTES) * surv_frac
            else:
                p = float(name[len("prefix"):])
                read = p + (1.0 - p) * surv_frac
            out[name] = {"pruned_frac": 1.0 - surv_frac, "survivors_mean": surv_frac * v, "argmax_lost": lost,
                         "head_bytes_frac": read, "decode_gain_ceiling_pct": 100.0 * head_share * (1.0 - read)}
        return out


def run_chunks(rows_iter, x: np.ndarray, prefixes, head_share: float):
    acc = Acc(x.shape[0], prefixes)
    for w in rows_iter:
        full, hi = planes(w.astype(np.float32))
        acc.add(full, hi, x.astype(np.float64))
    return acc.report(head_share)


def synth_rows(v: int, n: int, seed: int, chunk: int = 8192):
    """Embedding-like rows: a shared low-rank component (anisotropy) + row noise, lognormal row scale."""
    rng = np.random.default_rng(seed)
    basis = rng.standard_normal((8, n)).astype(np.float32)
    for lo_ in range(0, v, chunk):
        m = min(chunk, v - lo_)
        base = rng.standard_normal((m, 8)).astype(np.float32) @ basis * 0.4
        w = (rng.standard_normal((m, n)).astype(np.float32) + base) * np.exp(0.25 * rng.standard_normal((m, 1))).astype(np.float32)
        yield w * 0.02


def synth_x(rows_seed: int, v: int, n: int, h: int, gap: float, seed: int):
    """Hidden vectors with a planted argmax: x = noise (+ a few massive dims) + alpha * W_target / ||W_target||, alpha
    chosen so the target's logit is `gap` standard deviations of the field above the field mean."""
    rng = np.random.default_rng(seed)
    targets = rng.integers(0, v, size=h)
    need = {int(t): i for i, t in enumerate(targets)}
    trows = {}
    base = 0
    for w in synth_rows(v, n, rows_seed):
        for t in list(need):
            if base <= t < base + w.shape[0]:
                trows[t] = w[t - base].copy()
        base += w.shape[0]
    x = rng.standard_normal((h, n)).astype(np.float32)
    x[:, rng.choice(n, 4, replace=False)] *= 12.0              # massive activations
    # the field's logit standard deviation for the noise-only x (second pass over the rows), then the aligned part
    # alpha_i * W_t / ||W_t|| with alpha_i ||W_t|| = gap * std_i: the planted token sits `gap` field-stds above the mean
    sq = np.zeros(h)
    cnt = 0
    for w in synth_rows(v, n, rows_seed):
        l = w.astype(np.float64) @ x.astype(np.float64).T
        sq += (l * l).sum(axis=0)
        cnt += l.shape[0]
    std = np.sqrt(sq / cnt)
    for i, t in enumerate(targets):
        wt = trows[int(t)]
        x[i] += (gap * std[i] / np.linalg.norm(wt) ** 2 * 1.0) * wt
    return x, targets


def cmd_synth(a) -> int:
    x, targets = synth_x(a.seed, a.vocab, a.dim, a.hidden, a.gap, a.seed + 1)
    res = run_chunks(synth_rows(a.vocab, a.dim, a.seed), x, a.prefix, a.head_share)
    emit(res, a)
    return 0 if all(r["argmax_lost"] == 0 for r in res.values()) else 1


def load_arr(path: str) -> np.ndarray:
    return np.load(path, mmap_mode="r")


def cmd_files(a) -> int:
    rows = load_arr(a.rows)
    x = np.asarray(np.load(a.x), dtype=np.float32)

    def it():
        for lo_ in range(0, rows.shape[0], 8192):
            yield np.asarray(rows[lo_:lo_ + 8192], dtype=np.float32)

    res = run_chunks(it(), x, a.prefix, a.head_share)
    emit(res, a)
    return 0 if all(r["argmax_lost"] == 0 for r in res.values()) else 1


def read_logit_records(path: str):
    """STRATA_LOGITS_DUMP: {int32 magic 0x53474F4C, int32 T, int32 n_vocab, int32 record, int64 position} then T*n_vocab f32."""
    with open(path, "rb") as f:
        while True:
            hdr = f.read(24)
            if len(hdr) < 24:
                return
            magic, t, nv, _rec, _pos = struct.unpack("<iiiiq", hdr)
            if magic != 0x53474F4C:
                raise SystemExit("not a STRATA_LOGITS_DUMP file (bad magic)")
            data = np.frombuffer(f.read(4 * t * nv), dtype="<f4")
            if data.size != t * nv:
                return
            yield data.reshape(t, nv)


def cmd_logits(a) -> int:
    norms = np.asarray(np.load(a.norms), dtype=np.float64)     # V head-row L2 norms (dequantised)
    rho = norms * a.rho_frac
    n_rows = pruned = 0.0
    for rec in read_logit_records(a.dump):
        for row in rec:
            l = row.astype(np.float64)
            if not np.isfinite(l).all():
                continue
            xn = float(np.max(np.abs(l) / np.maximum(norms, 1e-12)))   # smallest ||x|| consistent with the logits
            lo = float((l - rho * xn).max())
            surv = (l + rho * xn) >= lo
            pruned += float((~surv).mean())
            n_rows += 1
    if n_rows == 0:
        raise SystemExit("no usable logit rows")
    frac = pruned / n_rows
    read = Q6K_HI_BYTES + (1 - Q6K_HI_BYTES) * (1 - frac)
    res = {"bitplane_optimistic": {"pruned_frac": frac, "rows": int(n_rows), "head_bytes_frac": read,
                                   "decode_gain_ceiling_pct": 100.0 * a.head_share * (1.0 - read)}}
    emit(res, a)
    print(f"KILL RULE (< 60 % pruned even optimistically): {'KILL' if frac < 0.6 else 'keep'}", file=sys.stderr)
    return 0


def cmd_gguf(a) -> int:
    import gguf  # box only: pip install gguf
    from gguf import quants
    rd = gguf.GGUFReader(a.gguf)
    t = next(x for x in rd.tensors if x.name == "output.weight")
    rows = np.asarray(quants.dequantize(t.data, t.tensor_type), dtype=np.float32)
    np.save(a.out_rows, rows)
    np.save(a.out_norms, np.linalg.norm(rows.astype(np.float64), axis=1))
    print(f"wrote {a.out_rows} {rows.shape} and {a.out_norms}", file=sys.stderr)
    return 0


def emit(res, a):
    if getattr(a, "json", False):
        print(json.dumps(res, indent=1))
        return
    print(f"{'bound':<12}{'pruned':>9}{'survivors':>11}{'lost':>6}{'head bytes':>12}{'decode ceiling':>16}")
    for k, r in res.items():
        print(f"{k:<12}{100 * r['pruned_frac']:>8.2f}%{r.get('survivors_mean', float('nan')):>11.1f}"
              f"{r.get('argmax_lost', 0):>6}{100 * r['head_bytes_frac']:>11.1f}%{r['decode_gain_ceiling_pct']:>14.2f}%")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--prefix", type=float, nargs="*", default=[0.5, 0.875, 0.96875], help="prefix read fractions")
        p.add_argument("--head-share", type=float, default=0.026, help="assumed head share of a verify window (0.026)")
        p.add_argument("--json", action="store_true")

    s = sub.add_parser("synth")
    s.add_argument("--vocab", type=int, default=32768)
    s.add_argument("--dim", type=int, default=2560)
    s.add_argument("--hidden", type=int, default=16)
    s.add_argument("--gap", type=float, default=8.0, help="planted top logit, in field standard deviations")
    s.add_argument("--seed", type=int, default=1)
    common(s)
    f = sub.add_parser("files")
    f.add_argument("--rows", required=True)
    f.add_argument("--x", required=True)
    common(f)
    g = sub.add_parser("logits")
    g.add_argument("--dump", required=True)
    g.add_argument("--norms", required=True)
    g.add_argument("--rho-frac", type=float, default=0.09, help="residual norm / row norm of the dropped 2 bits")
    g.add_argument("--head-share", type=float, default=0.026)
    g.add_argument("--json", action="store_true")
    r = sub.add_parser("rows-from-gguf")
    r.add_argument("--gguf", required=True)
    r.add_argument("--out-rows", required=True)
    r.add_argument("--out-norms", required=True)
    a = ap.parse_args(argv)
    return {"synth": cmd_synth, "files": cmd_files, "logits": cmd_logits, "rows-from-gguf": cmd_gguf}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
