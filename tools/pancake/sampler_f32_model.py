#!/usr/bin/env python3
"""sampler_f32_model.py - LEADS.md Part U U2b: host emulation of the f32 clones (STRATA_SAMPLER_F32, STRATA_ROUTER_F32) against the f64 originals, numpy only.

What is emulated, operation by operation (the device order of src/kernels/cuda/sampler.cu `sampled_tail_warp` / `sampler_kernel` and of router_top10.cu):
  * the sampled TAIL over the top_k list (the selection is shared code on both arms and not modelled): max, top_p cut (ordered f64 / f32 sum, e / sum, ordered cumulative
    sum against top_p), min_p threshold, temperature, ordered sum, the Philox draw u (24-bit float) against the ordered cumulative sum, and the Gumbel-max pick;
  * the ROUTER softmax, selection by p (largest p, lowest index on a tie) and renormalisation, f64 original against the f32 clone, with the serial and with the tree sum.
Device `expf` is not the host's: the f32 exp is modelled as the correctly rounded f32 of the exact exp (`exp_mode='exact'`) and, to bound a device libm that is up to
2 ulp off (CUDA expf documents 2 ulp, ocml 1), with a random +-1 / +-2 ulp perturbation per element (`ulp=1` / `ulp=2`).  The f64 side uses numpy's float64 exp (within
1 ulp of the device's `exp`: not bit-modelled; a 1-ulp f64 difference is 2^-29 of an f32 ulp and cannot move a result that the f32 rounding decides).
What this proves and what it does not:
  * PROVEN by the tests (tools/pancake/test_sampler_f32_model.py): the f32 tail picks the same token as the f64 tail except when u falls within the f32 tail's own measured
    cumulative error of a cumulative boundary (every mismatch row is checked to be such a row), that error is below 2^-20 on these inputs, the mismatch rate is far below 1e-3,
    the token law of the f32 tail passes a chi-square test against the exact law, the f32 Gumbel noise law passes it too, the router ids agree except where p is within a few ulp.
  * NOT proven: bit equality of the pick (it is false at a boundary), device expf behaviour (modelled with perturbations only), anything about the served text.
    Both arms are LOSSY; the gates of AGENTS.md (quality_gate.py / task_gate.py, sampled-text distribution check) decide.
  python tools/pancake/sampler_f32_model.py [tail|gumbel|law|router|all]
"""
from __future__ import annotations

import math
import sys

import numpy as np

M32 = np.uint64(0xFFFFFFFF)


# ---------------------------------------------------------------- generators of the device (sampler.cu)
def philox_uniform(seed: int, counter: np.ndarray) -> np.ndarray:
    """`philox_uniform`: Philox 4x32 with the file's constants, 10 rounds, c0 >> 8 times 2^-24 as float32."""
    counter = np.asarray(counter, dtype=np.uint64)
    c0 = counter & M32
    c1 = counter >> np.uint64(32)
    c2 = np.full_like(c0, np.uint64(seed) & M32)
    c3 = np.full_like(c0, (np.uint64(seed) >> np.uint64(32)) & M32)
    for i in range(10):
        p0 = np.uint64(0x9E3779B9) * c0
        p1 = np.uint64(0xBB67AE85) * c2
        hi0, lo0 = p0 >> np.uint64(32), p0 & M32
        hi1, lo1 = p1 >> np.uint64(32), p1 & M32
        n0 = hi1 ^ c1 ^ np.uint64(i)
        n2 = hi0 ^ c3
        c0, c1, c2, c3 = n0, lo1, n2, lo0
    return (c0 >> np.uint64(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)


def _mix(seed: int, counter: np.ndarray, token: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = np.uint64(seed) ^ (np.asarray(counter, np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (np.asarray(token, np.uint64) * np.uint64(0xD1B54A32D192ED03))
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def gumbel_exp_f64(seed, counter, token):
    z = _mix(seed, counter, token)
    u = ((z >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / 9007199254740992.0)
    return -np.log(u)


def gumbel_exp_f32(seed, counter, token):
    """`gumbel_exp_f32`: z >> 41 (23 bits, exact in f32), + 0.5, * 2^-23: u in (0, 1)."""
    z = _mix(seed, counter, token)
    u = ((z >> np.uint64(41)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 8388608.0)
    return -np.log(u.astype(np.float64)).astype(np.float32)   # logf within 1 ulp on the device; the host log is rounded once


# ---------------------------------------------------------------- f32 exp model
def _perturb(x32: np.ndarray, ulp: int, rng) -> np.ndarray:
    if ulp <= 0:
        return x32
    steps = rng.integers(-ulp, ulp + 1, size=x32.shape)
    out = x32.copy()
    for s in range(1, ulp + 1):
        out = np.where(steps == s, np.nextafter(out, np.float32(np.inf)), out)
        out = np.where(steps == -s, np.nextafter(out, np.float32(-np.inf)), out)
    return out


def exp32(x32: np.ndarray, ulp: int = 0, rng=None) -> np.ndarray:
    """f32 expf: the correctly rounded f32 of exp(x), then +-ulp random steps (a device libm bound)."""
    r = np.exp(x32.astype(np.float64)).astype(np.float32)
    return _perturb(r, ulp, rng) if ulp else r


# ---------------------------------------------------------------- the sampled tail, vectorised over rows (columns = the kept list, descending)
def _ordered_cumsum(a: np.ndarray, dt) -> np.ndarray:
    """cum[:, i] = (((a0 + a1) + a2) ...) in dtype dt, one addition at a time (the device's lane-0 loop)."""
    out = np.empty(a.shape, dtype=dt)
    acc = np.zeros(a.shape[0], dtype=dt)
    for i in range(a.shape[1]):
        acc = (acc + a[:, i].astype(dt)).astype(dt)
        out[:, i] = acc
    return out


def tail(sel_logit: np.ndarray, u: np.ndarray, *, top_p: float, min_p: float, temperature: float, min_keep: int = 1, f32: bool, ulp: int = 0, rng=None,
         gumbel: tuple | None = None, sel_ids: np.ndarray | None = None):
    """The tail of `sampled_tail_warp` for each row of sel_logit (R x k, float32, descending).  Returns (pick index into the list, cum or prob matrix, n_keep).
    gumbel = (seed, counters R, ids R x k) switches to the Gumbel-max pick (then u is unused)."""
    dt = np.float32 if f32 else np.float64
    R, k = sel_logit.shape
    sel = sel_logit.astype(np.float32)
    inv_t = np.float32(1.0) / np.float32(temperature) if temperature > 0 else np.float32(0)
    mx = sel.max(axis=1)
    n_keep = np.full(R, k, dtype=np.int64)

    def e_of(a32, b32):   # exp(a - b)
        if f32:
            return exp32((a32 - b32[:, None]).astype(np.float32), ulp, rng)
        return np.exp(a32.astype(np.float64) - b32.astype(np.float64)[:, None])

    if top_p < 1.0:
        e = e_of(sel, mx).astype(dt)
        s = _ordered_cumsum(e, dt)[:, -1]
        cum = _ordered_cumsum((e / s[:, None]).astype(dt), dt)
        hit = cum >= dt(np.float32(top_p))
        cut = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, k)
        cut = np.maximum(cut, min(min_keep, k))
        n_keep = cut
    if min_p > 0.0:
        thresh = (sel[:, 0] + np.float32(np.log(np.float32(min_p)))).astype(np.float32)
        below = sel < thresh[:, None]
        within = np.arange(k)[None, :] < n_keep[:, None]
        hit = below & within
        n_keep = np.where(hit.any(axis=1), hit.argmax(axis=1), n_keep)
    scaled = (sel * inv_t).astype(np.float32)
    smx = scaled[:, 0]
    mask = np.arange(k)[None, :] < n_keep[:, None]
    e = np.where(mask, e_of(scaled, smx), 0).astype(dt)
    s = _ordered_cumsum(e, dt)[:, -1]
    prob = (e / s[:, None]).astype(dt)
    if gumbel is not None:
        seed, ctr, ids = gumbel
        g = (gumbel_exp_f32 if f32 else gumbel_exp_f64)(seed, ctr[:, None], ids)
        r = np.where(mask, prob / g.astype(dt), dt(-1.0))
        best = r.argmax(axis=1)   # first maximum: the device keeps the first of equal ratios (strict >)
        return best, prob, n_keep
    cum = _ordered_cumsum(np.where(mask, prob, 0).astype(dt), dt)
    hit = (u.astype(dt)[:, None] < cum) & mask
    pick = np.where(hit.any(axis=1), hit.argmax(axis=1), np.maximum(n_keep - 1, 0))
    return pick, cum, n_keep


def make_lists(rng, rows: int, k: int, spread: float = 3.0, ties: bool = False) -> np.ndarray:
    """Descending top-k logit lists like an LLM's head: the largest of a wide normal draw, optionally quantised (equal logits)."""
    x = rng.normal(8.0, spread, size=(rows, 4 * k)).astype(np.float32)
    x = -np.sort(-x, axis=1)[:, :k]
    if ties:
        x = np.round(x * 2) / 2
        x = x.astype(np.float32)
    return x


# ---------------------------------------------------------------- tail comparison
def compare_tail(rows=200000, k=20, top_p=0.95, min_p=0.0, temperature=0.7, ulp=0, seed=1234, ties=False, rng_seed=0) -> dict:
    rng = np.random.default_rng(rng_seed)
    sel = make_lists(rng, rows, k, ties=ties)
    u = philox_uniform(seed, np.arange(rows, dtype=np.uint64))
    kw = dict(top_p=top_p, min_p=min_p, temperature=temperature)
    p64, c64, n64 = tail(sel, u, f32=False, **kw)
    p32, c32, n32 = tail(sel, u, f32=True, ulp=ulp, rng=np.random.default_rng(rng_seed + 1), **kw)
    mism = p32 != p64
    # the error of the f32 cumulative scan, per row, on the common kept prefix
    # (rows whose top_p cut or min_p count differs are separate events: the kept set, hence the normalisation, differs; they are counted in cut_differs)
    n = np.minimum(n64, n32)
    mask = (np.arange(k)[None, :] < n[:, None]) & (n32 == n64)[:, None]
    err = np.where(mask, np.abs(c32.astype(np.float64) - c64), 0).max(axis=1)
    # a mismatch must be a boundary event: u within err (+ f32 resolution of u vs cum) of some cum64 boundary (or the cut / min_p differs: n32 != n64)
    dist = np.where(np.arange(k)[None, :] < np.maximum(n64, n32)[:, None], np.abs(u.astype(np.float64)[:, None] - c64), np.inf).min(axis=1)
    explained = np.ones(rows, dtype=bool)
    bad = mism & ~((dist <= err + 2.0 ** -23) | (n32 != n64))
    explained[bad] = False
    return {"rows": rows, "mismatch": int(mism.sum()), "rate": float(mism.mean()), "max_cum_err": float(err.max()), "cut_differs": int((n32 != n64).sum()),
            "unexplained": int(bad.sum())}


def compare_gumbel(rows=100000, k=20, top_p=0.95, temperature=0.7, seed=99, ulp=0, rng_seed=0) -> dict:
    """The f32 Gumbel arm uses a different (23-bit) noise, so the tokens are not compared: the law is (law_test)."""
    rng = np.random.default_rng(rng_seed)
    sel = make_lists(rng, rows, k)
    ids = np.tile(np.arange(k, dtype=np.uint64), (rows, 1))
    ctr = np.arange(rows, dtype=np.uint64)
    b64, _, _ = tail(sel, None, top_p=top_p, min_p=0.0, temperature=temperature, f32=False, gumbel=(seed, ctr, ids))
    b32, _, _ = tail(sel, None, top_p=top_p, min_p=0.0, temperature=temperature, f32=True, ulp=ulp, rng=np.random.default_rng(rng_seed + 1), gumbel=(seed, ctr, ids))
    return {"rows": rows, "same_token_fraction": float((b64 == b32).mean())}


# ---------------------------------------------------------------- the law (chi-square on toy logits)
def chi2_crit(df: int, z: float = 3.719) -> float:
    """Wilson-Hilferty upper critical value of chi-square for a one-sided p ~ 1e-4 (z = 3.719)."""
    return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3


def exact_law(sel: np.ndarray, top_p: float, min_p: float, temperature: float) -> np.ndarray:
    """The f64 law of the kept list (what the tail samples from), computed with python floats."""
    x = [float(v) for v in sel]
    mx = max(x)
    k = len(x)
    n = k
    if top_p < 1.0:
        e = [math.exp(v - mx) for v in x]
        s = sum(e)
        cum = 0.0
        n = k
        for i in range(k):
            cum += e[i] / s
            if cum >= float(np.float32(top_p)):
                n = i + 1
                break
    if min_p > 0.0:
        th = float(np.float32(x[0]) + np.float32(math.log(float(np.float32(min_p)))))
        for i in range(n):
            if x[i] < th:
                n = i
                break
    inv_t = float(np.float32(1.0) / np.float32(temperature))
    sc = [float(np.float32(v) * np.float32(inv_t)) for v in x[:n]]
    e = [math.exp(v - sc[0]) for v in sc]
    s = sum(e)
    return np.array([v / s for v in e])


def law_test(n_draws=400000, top_p=0.9, min_p=0.0, temperature=1.0, seed=7, f32=True, ulp=0, gumbel=False) -> dict:
    sel = np.array([5.0, 4.6, 4.2, 4.2, 3.9, 3.0, 2.2, 2.0, 1.1, 0.5, 0.0, -1.0], dtype=np.float32)   # includes a tie (4.2, 4.2)
    rows = np.tile(sel, (n_draws, 1))
    ctr = np.arange(n_draws, dtype=np.uint64)
    u = philox_uniform(seed, ctr)
    ids = np.tile(np.arange(len(sel), dtype=np.uint64), (n_draws, 1))
    pick, _, n_keep = tail(rows, u, top_p=top_p, min_p=min_p, temperature=temperature, f32=f32, ulp=ulp, rng=np.random.default_rng(5),
                           gumbel=(seed, ctr, ids) if gumbel else None)
    p = exact_law(sel, top_p, min_p, temperature)
    cnt = np.bincount(pick, minlength=len(sel))[: len(p)].astype(np.float64)
    expected = p * n_draws
    keep = expected >= 5
    chi = float((((cnt - expected) ** 2) / np.where(keep, expected, 1))[keep].sum())
    df = int(keep.sum()) - 1
    outside = int(np.bincount(pick, minlength=len(sel))[len(p):].sum())
    return {"draws": n_draws, "chi2": chi, "df": df, "crit": chi2_crit(df), "outside_support": outside, "tv_to_exact": float(0.5 * np.abs(cnt / n_draws - p).sum())}


def tv_f32_vs_f64(n_draws=400000, top_p=0.9, temperature=1.0, seed=7) -> dict:
    """Total variation between the empirical f32 and f64 token laws on the same u stream, and between two independent f64 streams (the sampling scale)."""
    sel = np.array([5.0, 4.6, 4.2, 4.2, 3.9, 3.0, 2.2, 2.0, 1.1, 0.5, 0.0, -1.0], dtype=np.float32)
    rows = np.tile(sel, (n_draws, 1))
    ctr = np.arange(n_draws, dtype=np.uint64)
    u1 = philox_uniform(seed, ctr)
    u2 = philox_uniform(seed + 1, ctr)
    kw = dict(top_p=top_p, min_p=0.0, temperature=temperature)
    a = tail(rows, u1, f32=False, **kw)[0]
    b = tail(rows, u1, f32=True, **kw)[0]
    c = tail(rows, u2, f32=False, **kw)[0]
    K = len(sel)
    h = lambda x: np.bincount(x, minlength=K) / n_draws
    return {"tv_f32_f64_same_stream": float(0.5 * np.abs(h(a) - h(b)).sum()), "tv_f64_f64_independent": float(0.5 * np.abs(h(a) - h(c)).sum()),
            "same_token_fraction": float((a == b).mean())}


# ---------------------------------------------------------------- the router
def router_f64(logits: np.ndarray, k: int):
    """router_top10_kernel: f64 exp, serial f64 sum, inv = (float) (1.0 / sum), p = (float) (ex * inv), top-k by p (ties: lowest index), renormalise in f64 with the 2^-14 clamp."""
    R, n = logits.shape
    l = logits.astype(np.float32)
    mx = l.max(axis=1)
    ex = np.exp(l.astype(np.float64) - mx.astype(np.float64)[:, None])
    s = _ordered_cumsum(ex, np.float64)[:, -1]
    inv = (1.0 / s).astype(np.float32)
    p = (ex * inv.astype(np.float64)[:, None]).astype(np.float32)
    return _topk_renorm(p, k, f32=False)


def router_f32(logits: np.ndarray, k: int, *, tree: bool, ulp: int = 0, rng=None):
    """router_top10_f32_kernel (serial f32 sum) or router_top10_fast_f32_kernel (tree: per-thread strided chains, a 32-lane butterfly, the warps in order)."""
    R, n = logits.shape
    l = logits.astype(np.float32)
    mx = l.max(axis=1)
    ex = exp32((l - mx[:, None]).astype(np.float32), ulp, rng)
    if not tree:
        s = _ordered_cumsum(ex, np.float32)[:, -1]
    else:
        nt = min(n, 512)
        nt = (nt + 31) & ~31
        part = np.zeros((R, nt), dtype=np.float32)
        for e0 in range(0, n, nt):
            blk = ex[:, e0:e0 + nt]
            part[:, : blk.shape[1]] = (part[:, : blk.shape[1]] + blk).astype(np.float32)
        lanes = part.reshape(R, nt // 32, 32)
        off = 16
        while off > 0:   # xor butterfly: lane i adds lane i ^ off (f32 additions in the order of the shuffles)
            idx = np.arange(32) ^ off
            lanes = (lanes + lanes[:, :, idx]).astype(np.float32)
            off >>= 1
        warp = lanes[:, :, 0]
        s = np.zeros(R, dtype=np.float32)
        for w in range(warp.shape[1]):
            s = (s + warp[:, w]).astype(np.float32)
    inv = (np.float32(1.0) / s).astype(np.float32)
    p = (ex * inv[:, None]).astype(np.float32)
    return _topk_renorm(p, k, f32=True)


def _topk_renorm(p: np.ndarray, k: int, f32: bool):
    R, n = p.shape
    # stable descending argsort: ties to the lowest index
    order = np.argsort(-p.astype(np.float64), axis=1, kind="stable")[:, :k]
    w = np.take_along_axis(p, order, axis=1)
    if f32:
        s = _ordered_cumsum(w, np.float32)[:, -1]
        sc = np.maximum(s, np.float32(2.0 ** -14))
        out = (w / sc[:, None]).astype(np.float32)
    else:
        s = _ordered_cumsum(w.astype(np.float64), np.float64)[:, -1]
        sc = np.maximum(s, 2.0 ** -14)
        out = (w.astype(np.float64) / sc[:, None]).astype(np.float32)
    return order, out, p


def router_rows(rng, rows: int, n: int, kind: str) -> np.ndarray:
    if kind == "normal":
        return rng.normal(0, 2.0, size=(rows, n)).astype(np.float32)
    if kind == "peaky":
        x = rng.normal(0, 1.0, size=(rows, n)).astype(np.float32)
        x[np.arange(rows)[:, None], rng.integers(0, n, size=(rows, 6))] += rng.uniform(3, 9, size=(rows, 6)).astype(np.float32)
        return x
    if kind == "ties":   # equal logits (exact ties, broken by the lower index on both arms)
        x = np.round(rng.normal(0, 2.0, size=(rows, n)) * 2) / 2
        return x.astype(np.float32)
    if kind == "neartie":   # pairs a few ulp apart
        x = rng.normal(0, 2.0, size=(rows, n)).astype(np.float32)
        j = rng.integers(0, n, size=rows)
        top = x.max(axis=1)
        x[np.arange(rows), j] = top
        j2 = (j + 1) % n
        x[np.arange(rows), j2] = np.nextafter(top, np.float32(0), dtype=np.float32) if False else top * np.float32(1 - 2.0 ** -22)
        return x
    raise ValueError(kind)


def compare_router(rows=20000, n=512, k=10, kind="normal", tree=False, ulp=0, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    x = router_rows(rng, rows, n, kind)
    i64, w64, p64 = router_f64(x, k)
    i32, w32, p32 = router_f32(x, k, tree=tree, ulp=ulp, rng=np.random.default_rng(seed + 1))
    set_same = np.array([set(a) == set(b) for a, b in zip(i64, i32)])
    ord_same = (i64 == i32).all(axis=1)
    rel = np.abs(w32.astype(np.float64) - w64.astype(np.float64)) / np.maximum(w64.astype(np.float64), 1e-30)
    bit_same = (w32.view(np.uint32) == w64.view(np.uint32)).all(axis=1)
    return {"rows": rows, "kind": kind, "tree": tree, "ulp": ulp, "set_mismatch": int((~set_same).sum()), "order_mismatch": int((~ord_same).sum()),
            "max_weight_rel_err": float(rel.max()), "rows_weights_bit_equal": float(bit_same.mean()), "ids_equal_rows": float(ord_same.mean())}


def main(argv=None) -> int:
    what = (argv or sys.argv[1:] or ["all"])[0]
    if what in ("tail", "all"):
        for kw in (dict(k=20, top_p=0.95, temperature=0.7), dict(k=40, top_p=0.9, min_p=0.05, temperature=1.3), dict(k=64, top_p=1.0, temperature=1.0),
                   dict(k=20, top_p=0.95, temperature=0.7, ties=True), dict(k=20, top_p=0.95, temperature=0.7, ulp=2)):
            print("tail", kw, compare_tail(**kw))
    if what in ("gumbel", "all"):
        print("gumbel", compare_gumbel())
    if what in ("law", "all"):
        print("law f64", law_test(f32=False))
        print("law f32", law_test(f32=True))
        print("law f32 ulp2", law_test(f32=True, ulp=2))
        print("law f32 gumbel", law_test(f32=True, gumbel=True))
        print("law f64 gumbel", law_test(f32=False, gumbel=True))
        print("tv", tv_f32_vs_f64())
    if what in ("router", "all"):
        for kind in ("normal", "peaky", "ties", "neartie"):
            for tree in (False, True):
                print("router", compare_router(kind=kind, tree=tree))
        print("router ulp2", compare_router(kind="normal", tree=True, ulp=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
