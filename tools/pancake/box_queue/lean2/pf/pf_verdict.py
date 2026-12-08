#!/usr/bin/env python3
"""pf_verdict.py - the verdict of a LEAN screen: gain per arm and case against the stored noise floor.  stdlib only.  PC-written 2026-12-05, NOT RUN on the box.

  python3 pf_verdict.py JSONL --pack PACK [--file results/noise-floor.json] [--mode screen1|block] [--cut 0.2] [--mult 2] [--floor-pct X] [--drop-pass0] [--out F]

Rule (owner order 2026-12-05): an arm is PROMOTE only when its best case gain > max(cut, mult x floor_case) AND no case is below -3% (the harness's own floor) ;
a clear LOSS is a case below -max(3, mult x floor); in screen1 mode a PROMOTE / LOSS on a pack whose floor is above --screen1-max-floor (2%%) is NEEDS-BLOCK (one start per arm
cannot be trusted there: rerun the arm in block mode); a positive best case at or below the threshold is BELOW-FLOOR (not a result: say so, never PROMOTE);
best <= 0 is DROP.  No stored floor for the pack (and no in-screen replicate, see below) = UNJUDGED (never PROMOTE).
Floor used per case = max(stored floor of the pack, in-screen floor), where the in-screen floor exists in block mode only: every arm has >= 2 starts (A B B A), so the RMS of
|start1 - start2| / mean over the arms is a free, same-session floor (the late-base arm of the old screens is not needed).  --floor-pct X overrides (demonstration).
Rows used: screen1 = the LAST request of each case per start (the first request of a start is discarded: it pays the cold state; the harness's screen tier forces 2 requests per
case, so this is a post-analysis rule, no harness change); block = all measured passes (pass 0 dropped with --drop-pass0, or automatically when the stored pass-0 bias of the case
is larger than its floor).  Regime-discarded starts are ignored; of a redone start the last attempt stands.
"""
import argparse, json, math, os, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pf_noise as N


def arm_values(rows, mode, drop_pass0):
    """{arm: {case: [start mean, ...]}}"""
    out = {}
    for r in N.starts_of(rows):
        if r["arm"] == "warmup":
            continue
        per = {}
        for x in r["rows"]:
            per.setdefault(x["case"], []).append(x)
        for c, xs in per.items():
            xs.sort(key=lambda x: x.get("pass", 0))
            if mode == "screen1":
                xs = xs[-1:]
            elif drop_pass0 and len(xs) > 1:
                xs = xs[1:]
            out.setdefault(r["arm"], {}).setdefault(c, []).append(st.mean(x[N.metric(c)] for x in xs))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--file", default=N.DEFAULT_FILE)
    ap.add_argument("--mode", choices=["screen1", "block"], default="screen1")
    ap.add_argument("--cut", type=float, default=0.2)
    ap.add_argument("--mult", type=float, default=2.0)
    ap.add_argument("--floor-pct", type=float)
    ap.add_argument("--drop-pass0", action="store_true")
    ap.add_argument("--screen1-max-floor", type=float, default=2.0, help="screen1 only: above this floor (%%) a one-start verdict is NEEDS-BLOCK, never PROMOTE / LOSS (heavy-tailed first starts: see README)")
    ap.add_argument("--needs-block-scope", choices=["all", "best"], default="all", help="screen1 NEEDS-BLOCK test: 'all' (default, as installed 2026-12-05) = the largest floor over EVERY judged case; 'best' (lean2) = only the floor of the case that decides the verdict (best case for PROMOTE, worst case for LOSS): a noisy unrelated case (e.g. a 32K decode at 2-3%%) must not void a clean prefill gain")
    ap.add_argument("--partial-floor", action="store_true", help="a case without a stored floor is not judged for PROMOTE / LOSS (printed as unfloored) instead of making the whole arm UNJUDGED; an unfloored case at or below -3%% still blocks a PROMOTE (MIXED)")
    ap.add_argument("--base")
    ap.add_argument("--out")
    ap.add_argument("--sum-json", help="ft_sum.py's sum.json: arms whose ft_sum verdict is PROMOTE but whose pf verdict is not get that pf verdict word (so ft_stack.py / the q36orn winners slice never see a below-floor PROMOTE)")
    a = ap.parse_args(argv)
    pfv = {}
    rows = [json.loads(l) for l in open(a.jsonl, encoding="utf-8") if l.strip()]
    stored = N.floors(N.load(a.file), a.pack)
    # pass-0 handling needs the stored bias; decided per case below, so compute both views
    av = arm_values(rows, a.mode, a.drop_pass0)
    av0 = arm_values(rows, a.mode, True)
    arms = list(av)
    base = a.base or next((r["arm"] for r in rows if r["arm"] != "warmup"), None)
    if base not in av:
        print("pf_verdict: no base arm data")
        return 2
    cases = sorted(av[base])
    lines = []
    infl = {}
    if a.mode == "block":
        for c in cases:
            ds = []
            for arm in arms:
                v = av[arm].get(c) or []
                if len(v) >= 2:
                    ds.append(100 * abs(v[0] - v[1]) / st.mean(v[:2]))
            if ds:
                infl[c] = math.sqrt(st.mean(d * d for d in ds))
    floor = {}
    for c in cases:
        f = [x for x in (a.floor_pct, (stored.get(c) or {}).get("floor_pct"), infl.get(c)) if x is not None]
        floor[c] = max(f) if f else None
    lines.append("pf_verdict: pack %s mode %s base %s cut %.2f%% mult %g; floors: %s" % (a.pack, a.mode, base, a.cut, a.mult,
                 "  ".join("%s %s" % (c, "none" if floor[c] is None else "%.2f%%" % floor[c]) for c in cases)))
    for arm in arms:
        if arm == base:
            continue
        res = {}
        for c in cases:
            use = av0 if (a.mode == "block" and (stored.get(c) or {}).get("pass0_bias_pct") is not None and floor[c] is not None and abs(stored[c]["pass0_bias_pct"]) > floor[c]) else av
            b, x = use[base].get(c), use[arm].get(c)
            if b and x:
                res[c] = (100 * (st.mean(x) / st.mean(b) - 1), floor[c])
        if not res:
            lines.append("VERDICT %s NO-DATA" % arm)
            continue
        unf = {c: g for c, (g, f) in res.items() if f is None}
        allres = dict(res)
        if a.partial_floor and unf:
            res = {c: v for c, v in res.items() if v[1] is not None}
        if any(f is None for _, f in res.values()) or not res:
            lines.append("VERDICT %s UNJUDGED (no noise floor for pack %s: run pf_noise.sh first) gains %s" % (arm, a.pack, " ".join("%s%+.1f%%" % (c, g) for c, (g, _) in allres.items())))
            continue
        thr = {c: max(a.cut, a.mult * f) for c, (g, f) in res.items()}
        bc = max(res, key=lambda c: res[c][0] - thr[c])
        wc = min(res, key=lambda c: res[c][0])
        best, worst = res[bc][0], res[wc][0]
        if best > thr[bc] and (worst <= -3.0 or (a.partial_floor and any(g <= -3.0 for g in unf.values()))):
            v = "MIXED"        # a case clears the bar but another is at or below -3%: the harness's own rule says not PROMOTE (protocol: HIGH in one case, loss in another)
        elif worst < -max(3.0, a.mult * res[wc][1]):
            v = "LOSS"
        elif best > thr[bc]:
            v = "PROMOTE"
        elif best <= 0:
            v = "DROP"
        else:
            v = "BELOW-FLOOR"
        if a.mode == "screen1" and v in ("PROMOTE", "LOSS"):
            judged = [res[bc][1]] + ([res[wc][1]] if v == "LOSS" else []) if a.needs_block_scope == "best" else [f for _, f in res.values()]
            if max(judged) > a.screen1_max_floor:
                v = "NEEDS-BLOCK"
        pfv[arm] = v
        lines.append("VERDICT %s %s best %s %+.2f%% (needs > %.2f%% = max(%.2f, %g x floor %.2f)) worst %s %+.2f%%  | %s%s" % (
            arm, v, bc, best, thr[bc], a.cut, a.mult, res[bc][1], wc, worst, " ".join("%s%+.1f%%" % (c, g) for c, (g, _) in res.items()),
            ("  | unfloored (not judged): " + " ".join("%s%+.1f%%" % (c, g) for c, g in unf.items())) if (unf and a.partial_floor) else ""))
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8", newline="\n").write(txt + "\n")
    if a.sum_json and os.path.exists(a.sum_json):
        sj = json.load(open(a.sum_json, encoding="utf-8"))
        n = 0
        for arm, d in (sj.get("arms") or {}).items():
            if d.get("verdict") == "PROMOTE" and arm in pfv and pfv[arm] != "PROMOTE":
                d["detail"] = "PF-FLOOR %s (was %s)" % (pfv[arm], d.get("detail", "PROMOTE"))
                d["verdict"] = pfv[arm]
                n += 1
        with open(a.sum_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(sj, f, indent=1)
        print("pf_verdict: %d ft_sum PROMOTE verdict(s) downgraded in %s" % (n, a.sum_json))
    return 0


if __name__ == "__main__":
    sys.exit(main())
