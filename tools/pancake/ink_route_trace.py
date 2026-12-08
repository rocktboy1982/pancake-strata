#!/usr/bin/env python3
"""ink_route_trace.py - statistics of an Inkling expert routing trace (STRATA_INK_ROUTE_TRACE=file, ink-r2) for the looped-core questions.

    python tools/pancake/ink_route_trace.py TRACE [--json OUT] [--lru 28,96,192,384,1536] [--pin 28,100,300,1000] [--windows 2,5,8,12]
    python tools/pancake/ink_route_trace.py --selftest

Trace format (ink_hip_port1.h): header "# ink-route-trace v1 n_visits=N top_k=K n_experts=E visit_layer=l0,l1,..." then one line per row
"R <seq> <dec|win> <B> <row> <pos> <tok> <ids visit 0>|<ids visit 1>|...".  Only "dec" lines (one-token steps) are used for the sequence statistics
(consecutive tokens of one stream); "win" lines only for the window-union table.  A layer visited more than once (the looped core) has several visits in visit_layer.
Reported (every number is a measurement of the TRACE it is run on, nothing else):
  loop_overlap     per looped layer: mean |S(loop j) & S(loop j+1)| / top_k for j = 1, 2 and |S(1) & S(3)| / top_k; chance level = top_k / n_experts
  token_overlap    per visit group: mean |S(t) & S(t-1)| / top_k (same visit, adjacent tokens)
  lru              LRU hit rate of the expert reads in execution order (token after token) for each capacity in experts (one expert = one cache unit)
  pin              share of all expert reads, and of the looped-core reads, covered by the P most frequently read (layer, expert) pairs of the trace itself (an upper bound for a static pin)
  union            for windows of M consecutive decode tokens: mean distinct experts per visit, next to the independent-routing value E*(1-(1-K/E)^M)
"""
from __future__ import annotations
import argparse, json, math, random, sys
from collections import Counter, OrderedDict, defaultdict


def parse(path):
    hdr = None; rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# ink-route-trace"):
                kv = dict(p.split("=", 1) for p in line.split()[3:] if "=" in p)
                hdr = {"n_visits": int(kv["n_visits"]), "top_k": int(kv["top_k"]), "n_experts": int(kv["n_experts"]),
                       "visit_layer": [int(x) for x in kv["visit_layer"].split(",")]}
            elif line.startswith("R "):
                p = line.rstrip("\n").split(" ", 7)
                ids = [[int(x) for x in v.split(",")] for v in p[7].split("|")]
                rows.append({"seq": int(p[1]), "kind": p[2], "B": int(p[3]), "row": int(p[4]), "pos": int(p[5]), "tok": int(p[6]), "ids": ids})
    if hdr is None:
        raise SystemExit("no header line: not an ink-route-trace file")
    return hdr, rows


def analyze(hdr, rows, lru_caps=(28, 96, 192, 384, 1536), pins=(28, 100, 300, 1000), wins=(2, 5, 8, 12)):
    K, E, NV = hdr["top_k"], hdr["n_experts"], hdr["n_visits"]
    vl = hdr["visit_layer"]
    by_layer = defaultdict(list)
    for v, l in enumerate(vl):
        by_layer[l].append(v)
    looped = {l: vs for l, vs in by_layer.items() if len(vs) > 1}
    dec = [r for r in rows if r["kind"] == "dec"]
    valid = [r for r in dec if all(x >= 0 for vs in r["ids"] for x in vs)]
    out = {"n_rows": len(rows), "n_dec": len(dec), "n_dec_valid": len(valid), "chance": K / E, "looped_layers": sorted(looped)}
    S = lambda r, v: set(r["ids"][v])
    # loop overlap
    ov12 = []; ov23 = []; ov13 = []
    for r in valid:
        for l, vs in looped.items():
            if len(vs) >= 2: ov12.append(len(S(r, vs[0]) & S(r, vs[1])) / K)
            if len(vs) >= 3:
                ov23.append(len(S(r, vs[1]) & S(r, vs[2])) / K); ov13.append(len(S(r, vs[0]) & S(r, vs[2])) / K)
    mean = lambda a: (sum(a) / len(a)) if a else None
    out["loop_overlap"] = {"loop1_loop2": mean(ov12), "loop2_loop3": mean(ov23), "loop1_loop3": mean(ov13)}
    # token overlap (consecutive seq numbers of dec rows)
    tov = []
    for a, b in zip(valid, valid[1:]):
        if b["seq"] == a["seq"] + 1:
            for v in range(NV): tov.append(len(S(a, v) & S(b, v)) / K)
    out["token_overlap"] = mean(tov)
    # LRU over reads in execution order
    reads = [(vl[v], e) for r in valid for v in range(NV) for e in r["ids"][v]]
    out["n_reads"] = len(reads)
    lru = {}
    for C in lru_caps:
        cache = OrderedDict(); hit = 0
        for key in reads:
            if key in cache: hit += 1; cache.move_to_end(key)
            else:
                cache[key] = 1
                if len(cache) > C: cache.popitem(last=False)
        lru[str(C)] = hit / len(reads) if reads else None
    out["lru"] = lru
    # static pin upper bound
    cnt = Counter(reads); tot = len(reads)
    core_reads = [k for k in reads if k[0] in looped]
    cnt_core = Counter(core_reads)
    ranked = [c for _, c in cnt.most_common()]
    ranked_core = [c for _, c in cnt_core.most_common()]
    out["pin"] = {str(P): {"all": (sum(ranked[:P]) / tot if tot else None), "core": (sum(ranked_core[:P]) / len(core_reads) if core_reads else None)} for P in pins}
    # union per window
    un = {}
    dseq = valid
    for M in wins:
        vals = []
        for i in range(0, len(dseq) - M + 1, M):
            w = dseq[i:i + M]
            if all(w[j]["seq"] == w[0]["seq"] + j for j in range(M)):
                for v in range(NV): vals.append(len(set().union(*[set(x["ids"][v]) for x in w])))
        un[str(M)] = {"measured": mean(vals), "independent": E * (1 - (1 - K / E) ** M)}
    out["union"] = un
    return out


def synth(path, n_tok=300, a=0.5, b=0.3, s=1.0, seed=1, n_core=12, n_pre=6, n_coda=6, loops=3, E=128, K=8):
    """Synthetic trace for the self test only: logits = -s*ln(rank+1) + noise; the noise of a loop shares weight a with a per-token component, the tokens share weight b."""
    rnd = random.Random(seed)
    layers = list(range(n_pre)) + [l for _ in range(loops) for l in range(n_pre, n_pre + n_core)] + list(range(n_pre + n_core, n_pre + n_core + n_coda))
    perm = {l: rnd.sample(range(E), E) for l in set(layers)}
    base = {l: [0.0] * E for l in set(layers)}
    for l in base:
        for rank, e in enumerate(perm[l]): base[l][e] = -s * math.log(rank + 1)
    slow = {(l, j): [rnd.gauss(0, 1) for _ in range(E)] for l in set(layers) for j in range(loops)}
    with open(path, "w", encoding="utf-8") as f:
        f.write("# ink-route-trace v1 n_visits=%d top_k=%d n_experts=%d visit_layer=%s\n" % (len(layers), K, E, ",".join(map(str, layers))))
        for t in range(n_tok):
            tokc = {l: [rnd.gauss(0, 1) for _ in range(E)] for l in set(layers)}
            seen = defaultdict(int); parts = []
            for v, l in enumerate(layers):
                j = seen[l]; seen[l] += 1
                for e in range(E): slow[(l, j)][e] = 0.9 * slow[(l, j)][e] + (1 - 0.81) ** 0.5 * rnd.gauss(0, 1)
                lg = [base[l][e] + (a ** 0.5) * tokc[l][e] + (b ** 0.5) * slow[(l, j)][e] + (max(0.0, 1 - a - b) ** 0.5) * rnd.gauss(0, 1) for e in range(E)]
                top = sorted(range(E), key=lambda e: -lg[e])[:K]
                parts.append(",".join(map(str, top)))
            f.write("R %d dec 1 0 %d %d %s\n" % (t, 100 + t, 1000 + t, "|".join(parts)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", nargs="?"); ap.add_argument("--json"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--lru", default="28,96,192,384,1536"); ap.add_argument("--pin", default="28,100,300,1000"); ap.add_argument("--windows", default="2,5,8,12")
    a = ap.parse_args(argv)
    ints = lambda s: tuple(int(x) for x in s.split(",") if x)
    if a.selftest:
        import tempfile, os
        d = tempfile.mkdtemp(); p = os.path.join(d, "t.txt")
        synth(p, n_tok=40, a=0.8, b=0.0, seed=3)
        h, r = parse(p); o = analyze(h, r, (28, 96, 400), (28, 300), (2, 4))
        assert o["n_dec_valid"] == 40 and o["n_reads"] == 40 * 36 * 0 + 40 * h["n_visits"] * 8
        assert o["loop_overlap"]["loop1_loop2"] > o["chance"], o
        synth(p, n_tok=40, a=0.0, b=0.0, s=0.0, seed=3); h, r = parse(p); o2 = analyze(h, r, (28,), (28,), (2,))
        assert abs(o2["loop_overlap"]["loop1_loop2"] - o2["chance"]) < 0.05, o2
        assert abs(o2["union"]["2"]["measured"] - o2["union"]["2"]["independent"]) < 1.0, o2["union"]
        print("ink_route_trace selftest ok", round(o["loop_overlap"]["loop1_loop2"], 3), round(o2["loop_overlap"]["loop1_loop2"], 3))
        return 0
    if not a.trace: ap.error("TRACE or --selftest")
    h, r = parse(a.trace); o = analyze(h, r, ints(a.lru), ints(a.pin), ints(a.windows))
    if a.json: json.dump(o, open(a.json, "w"), indent=1)
    print(json.dumps(o, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
