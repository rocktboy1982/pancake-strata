#!/usr/bin/env python3
"""noise_analysis.py - within-start vs between-start noise from the raw abtest jsonl of 2026-12-05 (PC-side, read-only).
Usage: python noise_analysis.py RESULTS_DIR      (RESULTS_DIR = the results/ copy: nbtrio-iq3s.jsonl, tpscreen.jsonl, q4/q4base-*.jsonl, ...)
A 'start' = one jsonl row (one engine start).  Groups = starts of the SAME binary / env / config (replicates), chosen by hand from the specs.
Per group and case it prints: n starts, mean, between-start SD (of the start means, % of mean), first-request vs later-request effect, and a power table."""
import json, math, statistics as st, sys, glob, os
R = sys.argv[1] if len(sys.argv) > 1 else "."
def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]
def starts(rows, arms, final_only=False):
    return [r for r in rows if r["arm"] in arms and not (final_only and (r.get("regime") or {}).get("discarded"))]
def metric(c):
    return "prompt_tps" if c.startswith("long") and not c.startswith("longdec") else "decode_tps"
G = {}   # name -> list of starts (jsonl rows)
t = load(os.path.join(R, "nbtrio-iq3s.jsonl"))
G["trio-iq3s stock binary (stock, stock-late, base-late)"] = starts(t, {"stock", "stock-late", "base-late"})
G["trio-iq3s pos27 binary (warmup, pos)"] = starts(t, {"warmup", "pos"})
s = load(os.path.join(R, "s1q36fl.jsonl"))
G["s1q36fl base config (warmup, base, base-late x2)"] = starts(s, {"warmup", "base", "base-late"})
q = load(os.path.join(R, "q36pf-scr-qw.jsonl"))
G["q36pf qwen default (warmup, qw-def, base-late)"] = starts(q, {"warmup", "qw-def", "base-late"})
o = load(os.path.join(R, "q36pf-scr-orn.jsonl"))
G["q36pf ornith default (warmup x3 attempts, orn-def; all slow-regime)"] = starts(o, {"warmup", "orn-def"})
b = load(glob.glob(os.path.join(R, "q4", "q4base-*.jsonl"))[0])
G["q4base nomtp (attempts 0..2 of the same arm)"] = starts(b, {"nomtp"})
tp = load(os.path.join(R, "tpscreen.jsonl"))
G["tpscreen packaged config (packaged, packaged-late, base-late), final attempts"] = starts(tp, {"tp-packaged", "tp-packaged-late", "base-late"}, True)
G["tpscreen fallback config (3 attempts)"] = starts(tp, {"tp-fallback"})
kv = load(os.path.join(R, "kvw-s1.jsonl"))
for arm in ("kvdef", "kv16", "kv8"):
    G["kvw-s1 confirm arm %s (3 starts)" % arm] = starts(kv, {arm})
def per_start(rs):
    """{(case, slot): [value per start]}  slot = nth request of that case in the start"""
    out = {}
    for r in rs:
        seen = {}
        for x in r["rows"]:
            c = x["case"]; k = seen.get(c, 0); seen[c] = k + 1
            out.setdefault((c, k), []).append(x[metric(c)])
    return out
def sd(xs):
    return st.stdev(xs) if len(xs) > 1 else float("nan")
lines = []
P = lines.append
P("NOISE ANALYSIS (MEASURED from the raw jsonl of 2026-12-05; start = one engine start; slot k = k-th request of a case in a start)")
P("%-62s %-12s %3s %8s %9s %7s" % ("group", "case/slot", "n", "mean", "SDbetw", "CV%"))
cv_rows = []
for name, rs in G.items():
    ps = per_start(rs)
    for (c, k), xs in sorted(ps.items()):
        if len(xs) < 2: continue
        m = st.mean(xs); P("%-62s %-12s %3d %8.1f %9.2f %7.1f" % (name[:62], "%s/%d" % (c[:8], k), len(xs), m, sd(xs), 100 * sd(xs) / m))
        cv_rows.append((name, c, k, len(xs), m, sd(xs)))
P("")
P("FIRST vs SECOND request inside one start (same case, same start; difference second - first, in % of first), over ALL starts of the files above")
pairs = {}
for name, rs in G.items():
    for r in rs:
        by = {}
        for x in r["rows"]:
            by.setdefault(x["case"], []).append(x[metric(x["case"])])
        for c, v in by.items():
            if len(v) == 2:
                pairs.setdefault(c, []).append(100 * (v[1] / v[0] - 1))
for c, v in sorted(pairs.items()):
    P("  %-8s n=%3d  mean %+6.1f%%  SD %5.1f%%  (positive = second request faster)" % (c, len(v), st.mean(v), sd(v)))
P("")
# pooled within-start SD of the two requests of a case (as CV, difference/sqrt2) vs pooled between-start CV of the start means
P("POOLED, per case (decode_tps cases only): within-start SD (|r2-r1|/sqrt2, % of mean) vs between-start SD of the start MEANS (% of mean)")
for c in ("short", "edit"):
    w = []; bm = {}
    for name, rs in G.items():
        means = []
        for r in rs:
            v = [x["decode_tps"] for x in r["rows"] if x["case"] == c]
            if len(v) == 2:
                w.append(abs(v[1] - v[0]) / math.sqrt(2) / st.mean(v) * 100); means.append(st.mean(v))
        if len(means) > 2: bm[name] = 100 * sd(means) / st.mean(means)
    if w:
        P("  %-6s within-start SD %.1f%% (n=%d starts)   between-start SD of means, per group: median %.1f%% range %.1f..%.1f%% (groups=%d)" % (c, math.sqrt(st.mean([x * x for x in w])), len(w), st.median(bm.values()), min(bm.values()), max(bm.values()), len(bm)))
P("")
P("Noise of the QUIET groups (regime not slow, same config): short between-start CV, edit slot1 (warm second request) CV, longdec CV")
for n, c, k, nn, m, s_ in cv_rows:
    if any(w in n for w in ("trio-iq3s stock", "s1q36fl", "q36pf qwen")) and (c, k) in (("short", 0), ("short", 1), ("edit", 0), ("edit", 1), ("longdec32k", 0), ("long64k", 0)):
        P("  %-58s %-10s n=%d CV %.1f%%" % (n[:58], "%s/%d" % (c, k), nn, 100 * s_ / m))
text = "\n".join(lines)
print(text)
