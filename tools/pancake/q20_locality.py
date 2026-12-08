"""q20_locality.py - offline routing-locality analysis of a --dump-routing trace against a STRP expert profile.

Offline only (numpy, no GPU, no engine).  Reads the trace (records: int32 layer, int32 k, k int32 ids, k float32
weights), an optional requests.json (the trace recorder's per-request `end_record`, `conv`, `domain`) and an
optional expert profile (STRP, ranked (layer, expert) pairs).  Prints:
  1. the layout check (records per position, layer order), positions per request;
  2. the hit rate of resident sets of SLOTS experts: the given profile (static), a profile ranked on this trace
     (IN-SAMPLE, an upper bound), a leave-one-request-out profile (held out), and a per-layer uniform budget;
  3. the expert union per layer of M consecutive positions (the verify-window row count), real against the uniform
     formula E(1-(1-k/E)^M), and the distinct NON-resident experts of the same windows (the CPU's reads);
  4. the temporal reuse: the share of a position's experts that the previous 1 / 2 / 4 positions also routed.
Windows here are consecutive trace positions: the recorder may include draft rows, so the numbers are routing
statistics of the recorded stream, not a replay of the engine's windows.  Used for MOD_PLAN 'Q2_0 PROGRAM' (AE51).

    python tools/pancake/q20_locality.py TRACE [--requests REQ.json] [--profile PROFILE.bin] [--slots 10909] [--json OUT]
"""
import argparse
import json
import sys

import numpy as np

E_DEFAULT = 512


def read_trace(path):
    """Returns (ids[n_pos, nl, k] in window order, nl, k, wins) with wins = [(first position, rows)] per window.
    A window of m rows is written layer by layer, m consecutive records per layer (layer 0 first)."""
    raw = np.fromfile(path, dtype=np.uint8)
    layer0, k0 = np.frombuffer(raw[:8].tobytes(), dtype=np.int32)
    k = int(k0)
    rec = 8 + 8 * k
    if raw.size % rec != 0:
        raise SystemExit("trace size %d is not a multiple of the record size %d" % (raw.size, rec))
    n = raw.size // rec
    recs = raw.reshape(n, rec)
    layers = recs[:, 0:4].copy().view(np.int32).ravel()
    ks = recs[:, 4:8].copy().view(np.int32).ravel()
    if not (ks == k).all():
        raise SystemExit("k varies between records")
    ids = recs[:, 8:8 + 4 * k].copy().view(np.int32).reshape(n, k)
    nl = int(layers.max()) + 1
    out_rows = []
    wins = []
    i = 0
    pos = 0
    while i < n:
        if layers[i] != 0:
            raise SystemExit("window does not start at layer 0 (record %d)" % i)
        m = 1
        while i + m < n and layers[i + m] == 0:
            m += 1
        blk = layers[i:i + m * nl]
        if blk.size != m * nl or not (blk.reshape(nl, m) == np.arange(nl)[:, None]).all():
            raise SystemExit("incomplete window at record %d (m=%d)" % (i, m))
        w = ids[i:i + m * nl].reshape(nl, m, k).transpose(1, 0, 2)   # [m, nl, k]
        out_rows.append(w)
        wins.append((pos, m))
        pos += m
        i += m * nl
    return np.concatenate(out_rows, axis=0), nl, k, wins


def read_profile(path, slots):
    with open(path, "rb") as f:
        if f.read(4) != b"STRP":
            raise SystemExit("not a STRP profile")
        hdr = np.frombuffer(f.read(20), dtype=np.uint32)
        n_ranked = int(hdr[4])
        pairs = np.frombuffer(f.read(4 * n_ranked), dtype=np.uint16).reshape(-1, 2)
    return pairs[:slots].astype(np.int64), int(hdr[1]), int(hdr[2])


def resident_mask(pairs, nl, ne):
    m = np.zeros((nl, ne), dtype=bool)
    m[pairs[:, 0], pairs[:, 1]] = True
    return m


def freq_table(ids, nl, ne):
    f = np.zeros((nl, ne), dtype=np.int64)
    for l in range(nl):
        f[l] = np.bincount(ids[:, l, :].ravel(), minlength=ne)[:ne]
    return f


def top_pairs(freq, slots, per_layer=False):
    nl, ne = freq.shape
    if per_layer:
        per = slots // nl
        out = []
        for l in range(nl):
            top = np.argsort(-freq[l], kind="stable")[:per]
            out += [(l, int(e)) for e in top]
        return np.array(out, dtype=np.int64)
    flat = np.argsort(-freq.ravel(), kind="stable")[:slots]
    return np.stack([flat // ne, flat % ne], axis=1).astype(np.int64)


def hit_rate(ids, mask):
    n, nl, k = ids.shape
    hits = 0
    for l in range(nl):
        hits += mask[l][ids[:, l, :]].sum()
    return hits / float(n * nl * k)


def union_stats(ids, mask, m, ne):
    """mean per layer distinct experts over non-overlapping windows of m positions, and distinct non-resident ones."""
    n, nl, k = ids.shape
    nw = n // m
    u = 0.0
    miss = 0.0
    for l in range(nl):
        w = ids[:nw * m, l, :].reshape(nw, m * k)
        for row in w:
            d = np.unique(row)
            u += d.size
            miss += int((~mask[l][d]).sum())
    return u / (nw * nl), miss / (nw * nl)


def reuse(ids, back):
    n, nl, k = ids.shape
    tot = 0
    got = 0
    for l in range(nl):
        a = ids[:, l, :]
        for t in range(back, n):
            prev = np.unique(a[t - back:t].ravel())
            got += np.isin(a[t], prev).sum()
            tot += k
    return got / float(tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--requests")
    ap.add_argument("--profile")
    ap.add_argument("--slots", type=int, default=10909)
    ap.add_argument("--experts", type=int, default=E_DEFAULT)
    ap.add_argument("--json")
    a = ap.parse_args()
    ids, nl, k, wins = read_trace(a.trace)
    n = ids.shape[0]
    ne = a.experts
    out = {"positions": int(n), "layers": nl, "k": k, "slots": a.slots}
    print("trace: %d positions x %d layers x k=%d, %d windows" % (n, nl, k, len(wins)))
    hist = np.bincount([m for _, m in wins])
    print("window rows histogram (rows: windows): %s" % {int(r): int(c) for r, c in enumerate(hist) if c})
    out["windows"] = len(wins)
    out["rows_hist"] = {int(r): int(c) for r, c in enumerate(hist) if c}
    # requests
    bounds = [(0, n)]
    reqs = []
    if a.requests:
        reqs = json.load(open(a.requests))
        prev = 0
        bounds = []
        for r in reqs:
            e = r["end_record"] // nl
            bounds.append((prev, e))
            prev = e
        print("requests: %d, positions per request: %s" % (len(reqs), [b[1] - b[0] for b in bounds]))
        out["req_positions"] = [b[1] - b[0] for b in bounds]
    freq = freq_table(ids, nl, ne)
    res = {}
    if a.profile:
        pairs, pl, pe = read_profile(a.profile, a.slots)
        res["profile(given)"] = hit_rate(ids, resident_mask(pairs, nl, ne))
    res["own, global rank, IN-SAMPLE"] = hit_rate(ids, resident_mask(top_pairs(freq, a.slots), nl, ne))
    res["own, per-layer uniform, IN-SAMPLE"] = hit_rate(ids, resident_mask(top_pairs(freq, a.slots, True), nl, ne))
    if len(bounds) > 1:
        tot_h = 0.0
        tot_n = 0
        for (s, e) in bounds:
            rest = np.concatenate([ids[x:y] for (x, y) in bounds if (x, y) != (s, e)], axis=0)
            m = resident_mask(top_pairs(freq_table(rest, nl, ne), a.slots), nl, ne)
            h = hit_rate(ids[s:e], m)
            tot_h += h * (e - s)
            tot_n += e - s
        res["own, leave-one-request-out"] = tot_h / tot_n
    first = n // 2
    mh = resident_mask(top_pairs(freq_table(ids[:first], nl, ne), a.slots), nl, ne)
    res["own, first half -> second half"] = hit_rate(ids[first:], mh)
    print("\nHIT RATE (share of routed entries served by a resident expert), %d slots of %d (%.1f%%):" % (a.slots, nl * ne, 100.0 * a.slots / (nl * ne)))
    for kk, v in res.items():
        print("  %-40s %.4f" % (kk, v))
    out["hit"] = res
    if a.profile and reqs:
        mg = resident_mask(pairs, nl, ne)
        print("  per request, given profile:", ["%s %.3f" % (r["domain"], hit_rate(ids[s:e], mg)) for r, (s, e) in zip(reqs, bounds)])
    print("\nUNION per layer of M consecutive positions (real / uniform formula E(1-(1-k/E)^M)); distinct NON-resident (given or own profile):")
    mask = resident_mask(pairs, nl, ne) if a.profile else resident_mask(top_pairs(freq, a.slots), nl, ne)
    out["union"] = {}
    for m in (1, 2, 3, 4, 6, 8, 12):
        u, ms = union_stats(ids, mask, m, ne)
        uni = ne * (1 - (1 - k / ne) ** m)
        print("  M=%2d  union %6.2f  uniform %6.2f  ratio %.3f   non-resident %6.2f" % (m, u, uni, u / uni, ms))
        out["union"][m] = [u, uni, ms]
    print("\nREAL WINDOWS (as recorded): per layer distinct experts / non-resident per window of m rows")
    out["real_windows"] = {}
    for mm in sorted({m for _, m in wins}):
        sel = [p for p, m in wins if m == mm]
        if len(sel) < 5:
            continue
        us = 0.0
        ms = 0.0
        for p0 in sel:
            for l in range(nl):
                d = np.unique(ids[p0:p0 + mm, l, :].ravel())
                us += d.size
                ms += int((~mask[l][d]).sum())
        den = len(sel) * nl
        print("  m=%2d  windows %4d  union %6.2f (uniform %6.2f)  non-resident %6.2f" % (mm, len(sel), us / den, ne * (1 - (1 - k / ne) ** mm), ms / den))
        out["real_windows"][mm] = [len(sel), us / den, ms / den]
    print("\nTEMPORAL REUSE (share of a position's experts routed by the previous B positions; uniform = 1-(1-k/E)^B):")
    out["reuse"] = {}
    for b in (1, 2, 4):
        r = reuse(ids, b)
        print("  B=%d  %.4f   uniform %.4f" % (b, r, 1 - (1 - k / ne) ** (b * 1)))
        out["reuse"][b] = r
    cum = np.sort(freq.ravel())[::-1].cumsum() / freq.sum()
    for top in (2000, 6000, a.slots):
        print("  top %5d (layer, expert) pairs cover %.3f of the routed entries (in-sample)" % (top, cum[top - 1]))
        out.setdefault("cover", {})[top] = float(cum[top - 1])
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
