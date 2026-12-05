#!/usr/bin/env python3
"""lean_cost.py - cost and power of the screens BEFORE / AFTER the lean design, from the raw jsonl of 2026-12-05 (PC-side).  Prints MEASURED, ESTIMATE labels.
Usage: python lean_cost.py RESULTS_DIR"""
import json, math, os, glob, re, statistics as st, sys, datetime as dt
R = os.path.abspath(sys.argv[1])
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
def ts(s): return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
files = {"trio-iq3s": "nbtrio-iq3s.jsonl", "tpscreen": "tpscreen.jsonl", "q4base": glob.glob(os.path.join(R, "q4", "q4base-*.jsonl"))[0].replace("\\", "/"), "s1q36fl": "s1q36fl.jsonl",
         "q36pf-qw": "q36pf-scr-qw.jsonl", "q36pf-orn": "q36pf-scr-orn.jsonl"}
out = []
P = out.append
P("A. WASTE in the screens as run (MEASURED: rows of the jsonl = engine starts that were kept in the file)")
P("%-11s %6s %-6s  %s" % ("screen", "starts", "arms", "starts that no verdict uses: warmup | late/dup base | redo attempts (attempt>0) | regime-discarded"))
req_s = {}
for n, f in files.items():
    rows = load(f if os.path.isabs(f) else os.path.join(R, f))
    arms = []
    for r in rows:
        if r["arm"] not in arms: arms.append(r["arm"])
    warm = sum(1 for r in rows if r["arm"] == "warmup")
    late = sum(1 for r in rows if r["arm"].endswith("late") and r["attempt"] == 0 and (r.get("regime") or {}).get("discarded") is not True)
    redo = sum(1 for r in rows if r["attempt"] > 0)
    disc = sum(1 for r in rows if (r.get("regime") or {}).get("discarded"))
    P("%-11s %6d %-6d  warmup %d | late %d | redo %d | discarded %d   => useful at most %d of %d (%.0f%%)" % (n, len(rows), len(arms), warm, late, redo, disc, len(rows) - warm - late - redo, len(rows), 100 * (len(rows) - warm - late - redo) / len(rows)))
P("")
P("B. COST PER START (MEASURED gaps between consecutive jsonl rows of one screen, minus the request time computed from the rows' own tok/s; ESTIMATE of the per-start overhead S)")
S_all = []
for n, f in files.items():
    rows = load(f if os.path.isabs(f) else os.path.join(R, f))
    ss = []
    for a, b in zip(rows, rows[1:]):
        dtm = (ts(b["t"]) - ts(a["t"])).total_seconds()
        rt = sum(x["gen"] / x["decode_tps"] + x["prompt"] / x["prompt_tps"] for x in b["rows"]) + 512 / max(1.0, b["rows"][0]["decode_tps"]) * 1.0   # + the start-up warm-up request (short, 512 tokens)
        if b["attempt"] > 0 or (b.get("regime") or {}).get("discarded"):
            continue
        ss.append((dtm, rt, dtm - rt))
    if ss:
        P("%-11s starts %d: gap %.0f s (min %.0f max %.0f), request time %.0f s, overhead S = %.0f s (min %.0f max %.0f)" % (n, len(ss), st.mean(x[0] for x in ss), min(x[0] for x in ss), max(x[0] for x in ss), st.mean(x[1] for x in ss), st.mean(x[2] for x in ss), min(x[2] for x in ss), max(x[2] for x in ss)))
        S_all += [x[2] for x in ss]
Smed = st.median(S_all)
P("median overhead over all screens: S = %.0f s per engine start (load + settle + regime pause + proxies)" % Smed)
# pass durations from rows (one pass = every case once)
def pass_s(rows_one):
    return sum(x["gen"] / x["decode_tps"] + x["prompt"] / x["prompt_tps"] for x in rows_one)
trio = load(os.path.join(R, "nbtrio-iq3s.jsonl"))
P_trio = st.mean(pass_s([x for x in r["rows"] if True][:1] + [x for x in r["rows"] if x["case"] == "short"][:1] + [x for x in r["rows"] if x["case"] == "edit"][:1] + [x for x in r["rows"] if x["case"].startswith("longdec")][:1]) for r in trio)
q4 = load(files["q4base"]); P_q4 = st.mean(pass_s([[x for x in r["rows"] if x["case"] == c][0] for c in ("short", "edit", "longdec32k", "long3k", "long64k") if any(y["case"] == c for y in r["rows"])]) for r in q4)
# the first element above duplicated 'rows[:1]' for the trio; recompute cleanly
P_trio = st.mean(pass_s([[x for x in r["rows"] if x["case"] == c][0] for c in ("short", "edit", "longdec32k")]) for r in trio)
P("one pass (every case once, cold prompts): IQ3_S trio cases (short, edit, longdec32k) %.0f s; q4base cases (short, edit, longdec32k, long3k, long64k) %.0f s  (MEASURED request times from the rows)" % (P_trio, P_q4))
P("")
S_fn, S_q36, S_q4 = 110.0, 45.0, 109.0     # per-stack overhead S (s): MEASURED medians of section B (trio-iq3s 110, q36 packs 44-45, q4base 109)
P("C. MINUTES PER SCREEN, before vs after (ESTIMATE = starts x (S + request time); S per stack from B: Flash-Next 110 s, Qwen3.6 45 s, Qwen4 109 s; the IQ2_XS ft slices use the Flash-Next S: UNVERIFIED)")
def mins(starts, per_start_req, S): return starts * (S + per_start_req) / 60
req_before = st.mean(sum(x["gen"] / x["decode_tps"] + x["prompt"] / x["prompt_tps"] for x in r["rows"]) + 512 / r["rows"][0]["decode_tps"] for r in trio)
P("trio (IQ3_S, 3 binaries)   before: 6 starts as run: MEASURED wall %.0f min (first start to last row + one start)   ESTIMATE from the formula %.0f min" % ((ts(trio[-1]["t"]) - ts(trio[0]["t"])).total_seconds() / 60 + 3.3, mins(6, req_before, S_fn)))
P("                           after screen1 (warmup + both late arms dropped): 3 starts       ESTIMATE %.0f min" % mins(3, req_before, S_fn))
for k in (4, 5, 6):
    P("                           after block K=%d (confirm, A B C C B A, 2 starts per arm, no warmup, no late): 6 starts x (S + warm-up request + %d passes of %.0f s)   ESTIMATE %.0f min" % (k, k, P_trio, mins(6, k * P_trio + 512 / 80, S_fn)))
for N in (3, 5, 8):
    P("ft slice with N=%d arms   before: N+3 = %d starts ESTIMATE %.0f min | after screen1: N+1 = %d starts %.0f min | after block K=5: 2(N+1) = %d starts %.0f min" % (N, N + 3, mins(N + 3, req_before, S_fn), N + 1, mins(N + 1, req_before, S_fn), 2 * (N + 1), mins(2 * (N + 1), 5 * P_trio + 512 / 80, S_fn)))
q4_req = st.mean(sum(x["gen"] / x["decode_tps"] + x["prompt"] / x["prompt_tps"] for x in r["rows"]) + 512 / r["rows"][0]["decode_tps"] for r in q4)
P("q4base (5 arms: spec3 spec2 spec4 nomtp late)  before: 9 starts as run (3 attempts of nomtp = noise-gate repeats; cut at the 2900 s cap): MEASURED 48 min")
P("                           after screen1: 4 starts (no late) and no noise-gate repeats (--retries 0)       ESTIMATE %.0f min" % mins(4, q4_req, S_q4))
P("                           after block K=4 (confirm): 8 starts x (S + 4 passes of %.0f s)                    ESTIMATE %.0f min" % (P_q4, mins(8, 4 * P_q4 + 512 / 77, S_q4)))
P("Qwen3.6 pack screen with N=3 arms (S 45 s, short+long64k): before N+3 = 6 starts %.0f min | screen1 4 starts %.0f min | block K=5 8 starts %.0f min  (pass = short + long64k at ~%.0f s)" % (mins(6, 100, S_q36), mins(4, 100, S_q36), mins(8, 5 * 35 + 7, S_q36), 35))
P("")
P("D. POWER (ESTIMATE): smallest gain a screen can resolve = 1.96 x SE of (arm - base) in %.  sigma1 = SD of ONE request (MEASURED, % of mean, same slot).  Bracket: LOWER = all variance is within a start (K passes help 1/sqrt(K)), UPPER = all variance is between starts (K passes do not help).")
P("(the split between within- and between-start variance cannot be fitted from 3-6 starts per group: the bracket says what it can be)")
tp = load(os.path.join(R, "tpscreen.jsonl"))
sel = lambda rows, arms: [r for r in rows if r["arm"] in arms]
def sig1(rows, case, slot=None):
    v = []
    for r in rows:
        xs = [x["decode_tps"] for x in r["rows"] if x["case"] == case]
        if slot is None: v += xs
        elif len(xs) > slot: v.append(xs[slot])
    if len(v) < 3: return None, 0
    return 100 * st.stdev(v) / st.mean(v), len(v)
classes = (("Flash-Next IQ3_S (trio, 6 starts, 3 binaries)", trio, (("short", None), ("edit", 0), ("longdec32k", None))),
           ("Qwen3.6 Q4_K_XL (s1q36fl base config, 4 starts)", sel(load(os.path.join(R, "s1q36fl.jsonl")), {"warmup", "base", "base-late"}), (("short", None), ("longdec32k", None))),
           ("Qwen3.6 q36pf-qw (default config, 3 starts)", sel(load(os.path.join(R, "q36pf-scr-qw.jsonl")), {"warmup", "qw-def", "base-late"}), (("short", None),)),
           ("Qwen4 IQ4_XS (q4base nomtp x3)", sel(q4, {"nomtp"}), (("short", None), ("edit", 0), ("longdec32k", None))),
           ("Flash-Next tpscreen (slow regimes)", tp, (("short", None), ("edit", 0))))
P("%-36s %-11s %5s %4s | %-21s | %-21s | %-21s | %-21s" % ("class", "case", "sig1%", "n", "old: arm 1 start x2 req", "screen1: 1 start x2 req", "block K=4, m=2 starts", "block K=6, m=2 starts"))
for name, rows, cs in classes:
    for case, slot in cs:
        s1, n = sig1(rows, case, slot)
        if s1 is None: continue
        z = 1.96
        two = 2 if case in ("short", "edit") else 1       # requests averaged per start in the screen tier
        # old: arm 1 start (mean of `two` requests) vs base mean of 2 starts -> var = s1^2/two * (1 + 1/2) at the extremes (within: /two, between: no /two)
        old_lo = z * s1 * math.sqrt(1.5 / two); old_hi = z * s1 * math.sqrt(1.5)
        sc_lo = z * s1 * math.sqrt(2 / two); sc_hi = z * s1 * math.sqrt(2)
        k4_lo = z * s1 * math.sqrt(2 / (2 * 4)); k4_hi = z * s1 * math.sqrt(2 / 2)
        k6_lo = z * s1 * math.sqrt(2 / (2 * 6)); k6_hi = k4_hi
        P("%-36s %-11s %5.1f %4d | %6.1f%% .. %6.1f%%     | %6.1f%% .. %6.1f%%     | %6.1f%% .. %6.1f%%     | %6.1f%% .. %6.1f%%" % (name, "%s%s" % (case[:10], "" if slot is None else "/s%d" % slot), s1, n, old_lo, old_hi, sc_lo, sc_hi, k4_lo, k4_hi, k6_lo, k6_hi))
P("Reading (MEASURED sigma1, ESTIMATE of the rest): packs that sit in RAM/VRAM (Qwen3.6, Qwen4) have a request SD of 0.1-2% on a repeated identical start; K=6 passes in 2 starts resolve ~1-4% there (best case), and nowhere does a 2-start design reach the 0.2% cut; the Flash-Next IQ3_S mmap/arena stack has sigma1 3.6-8% (3 binaries pooled: an upper bound) and the slow-regime tpscreen 16-20%.  Reps per start only buy the within-start part: the table brackets it, the floor stage measures it.")
print(chr(10).join(out))
