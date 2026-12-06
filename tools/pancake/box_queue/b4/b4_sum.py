#!/usr/bin/env python3
"""b4_sum.py JSONL WORKDIR OUTFILE [B4WT] : summary, proof and cross-check of the B4 telemetry overhead screen (spec 1470; read-only, stdlib; PC 2026-12-04, NOT RUN on real data).
Arms: off / off-late (STRATA_TELEMETRY unset), on (STRATA_TELEMETRY=1), on-trace (+ STRATA_WINDOW_TRACE, _TIMING).  Same binary (build-b4).
Per arm and case (short, edit, longdec32k): DECODE tok/s of the KEPT starts (regime-discarded starts dropped; of several attempts of a rep the last kept one counts).
Then on / on-trace vs the MEAN of off and off-late; verdict WITHIN NOISE when |diff| <= max(3.7%, 2 x combined standard error) (3.7% = the same-shape decode noise floor, MEASURED earlier), COST when slower beyond that,
FASTER when faster beyond that (a telemetry switch cannot speed anything up: read it as noise / order); n >= 3 per side or 'no verdict'.  Null test off-late vs off within 5% or ORDER-AFFECTED.
PROOF per kept start from WORKDIR/<arm>-r<rep>-a<att>.engine.log: on / on-trace need 'strata telemetry: req=' lines (>= 1) and 'strata switch: STRATA_TELEMETRY acted'; on-trace also 'window records carry the host timing';
off / off-late need NONE of them (a telemetry line in an off arm = VOID); 'strata telemetry: no verify-window routing was recorded' in an on arm = INERT for union / critical numbers; 'resident RAM mode' = the arena did not engage.
CROSS-CHECK (tools/pancake/telemetry_parse.py of B4WT, default $B4_WT or the leads-test b4wt): the i-th telemetry line against the i-th 'decode expert cache hit rate' line and the i-th 'strata decode timing' line of the same log
(hit / pcie within rounding, rows histogram sums to windows, cpu_exposed within 3 points of DECODE_TIMING's per-layer host / ms-per-window); lists of different length = skipped with a note."""
import json, math, os, re, statistics, sys
from pathlib import Path

jsonl, work, outp = sys.argv[1:4]
b4wt = sys.argv[4] if len(sys.argv) > 4 else os.environ.get("B4_WT", "/home/dan/clone-of-d/pancake-box/leads-test/b4wt")
NOISE = 3.7
ARMS = ("off", "on", "on-trace", "off-late")
CASES = ("short", "edit", "longdec32k")
recs = [json.loads(l) for l in open(jsonl) if l.strip()]
kept = {}
for r in recs:
    if r["arm"] == "warmup" or (r.get("regime") or {}).get("discarded"):
        continue
    kept[(r["arm"], r["rep"])] = r
vals = {}
for (arm, rep), r in sorted(kept.items()):
    for x in r["rows"]:
        if x.get("decode_tps") is not None and x["case"] in CASES:
            vals.setdefault((arm, x["case"]), []).append(x["decode_tps"])
arms = [a for a in ARMS if any(k[0] == a for k in vals)]
mean = lambda v: sum(v) / len(v)
sd = lambda v: statistics.stdev(v) if len(v) > 1 else float("nan")
L = []
L.append("== decode tok/s per arm and case (kept starts)")
for c in CASES:
    for a in arms:
        v = vals.get((a, c), [])
        if v:
            L.append(f"  {c:11s} {a:9s} n={len(v)} mean {mean(v):7.1f} sd {sd(v):5.1f}  values {', '.join('%.1f' % x for x in v)}")
L.append("")
L.append(f"== on / on-trace vs mean(off, off-late); noise floor {NOISE}% (percent)")
order_bad = False
cost = False
judged = 0
for c in CASES:
    o, ol = vals.get(("off", c), []), vals.get(("off-late", c), [])
    if not o:
        L.append(f"  {c}: no off values")
        continue
    ref = o + ol
    base = mean(ref)
    seb = sd(ref) / math.sqrt(len(ref)) if len(ref) > 1 else float("nan")
    if ol:
        d = (mean(ol) / mean(o) - 1) * 100
        order_bad |= abs(d) > 5
        L.append(f"  {c:11s} NULL off-late vs off {d:+.1f}%" + ("  -> ORDER EFFECT (> 5%)" if abs(d) > 5 else "  (within 5%)"))
    for a in ("on", "on-trace"):
        v = vals.get((a, c), [])
        if not v:
            continue
        db = (mean(v) / base - 1) * 100
        se = math.sqrt((sd(v) / math.sqrt(len(v))) ** 2 + seb ** 2) / base * 100 if len(v) > 1 and seb == seb else float("nan")
        thr = max(NOISE, 2 * se) if se == se else NOISE
        if min(len(v), len(ref)) < 3:
            word = "n<3 (no verdict)"
        else:
            judged += 1
            word = "FASTER (noise / order: a counter cannot speed up decode)" if db > thr else "COST" if db < -thr else "WITHIN NOISE"
            cost |= db < -thr
        L.append(f"  {c:11s} {a:9s} vs mean(off, off-late) {db:+.1f}% (+-{se:.1f} 1se, bar {thr:.1f})  -> {word}")
L.append("")
L.append("== regime canary (every attempt)")
for r in recs:
    g = r.get("regime")
    if g:
        L.append(f"  {r['arm']:9s} rep {r['rep']} attempt {r['attempt']}: prefill {g.get('prefill')} load {g.get('load')} slow={g.get('slow')} discarded={g.get('discarded')}")
L.append("")
# ---- telemetry numbers carried by the rows ('telemetry' key of abtest rows)
L.append("== telemetry in the rows (kept starts of on / on-trace): union_mean, cpu_critical_windows %, cpu_exposed %, hit %, pcie %")
for a in ("on", "on-trace"):
    t = [x["telemetry"] for (arm, rep), r in kept.items() if arm == a for x in r["rows"] if x.get("telemetry")]
    nrows = sum(len(r["rows"]) for (arm, rep), r in kept.items() if arm == a)
    def m(k):
        v = [x[k] for x in t if isinstance(x.get(k), (int, float))]
        return "%.2f" % mean(v) if v else "-"
    L.append(f"  {a:9s} rows with a telemetry line {len(t)} of {nrows}; union_mean {m('union_mean')}  cpu_critical {m('cpu_critical_windows_pct')}  cpu_exposed {m('cpu_exposed_pct')}  hit {m('hit_pct')}  pcie {m('pcie_pct')}")
off_t = [x for (arm, rep), r in kept.items() if arm in ("off", "off-late") for x in r["rows"] if x.get("telemetry")]
if off_t:
    L.append(f"  VOID: {len(off_t)} row(s) of an off arm carry a telemetry line")
L.append("")
# ---- proof + cross-check from the engine logs
sys.path.insert(0, str(Path(b4wt) / "tools" / "pancake"))
try:
    import telemetry_parse as tp
except Exception as e:   # noqa
    tp = None
    L.append(f"(telemetry_parse not importable from {b4wt}/tools/pancake: {e}; the cross-check is skipped)")
L.append("== proof (engine logs) and cross-check")
bad, findings, skipped = [], [], []
for (arm, rep), r in sorted(kept.items()):
    stem = f"{arm}-r{rep}-a{r.get('attempt', 0)}"
    lg = Path(work) / (stem + ".engine.log")
    if not lg.exists():
        L.append(f"  {stem}: no engine log -> PROOF FAIL")
        bad.append(stem)
        continue
    t = lg.read_text(errors="replace")
    lines = t.splitlines()
    ntel = sum(1 for ln in lines if "strata telemetry: req=" in ln)
    nsw = sum(1 for ln in lines if "strata switch: STRATA_TELEMETRY acted" in ln)
    nnr = sum(1 for ln in lines if "strata telemetry: no verify-window routing was recorded" in ln)
    ntim = sum(1 for ln in lines if "window records carry the host timing" in ln)
    problems = []
    if re.search(r"resident RAM mode: [0-9.]+ GiB of experts in RAM", t):
        problems.append("resident RAM mode (arena did not engage)")
    if arm in ("on", "on-trace"):
        if ntel < 1:
            problems.append("no 'strata telemetry: req=' line (INERT)")
        if nsw < 1:
            problems.append("no 'strata switch: STRATA_TELEMETRY acted' line")
        if nnr:
            problems.append(f"{nnr} request(s) with no verify-window routing recorded (INERT for union / critical numbers)")
        if arm == "on-trace" and ntim < 1:
            problems.append("no 'window records carry the host timing' line (trace timing INERT)")
        if arm == "on" and ntim:
            problems.append("trace timing line in the 'on' arm (STRATA_WINDOW_TRACE leaked in)")
    else:
        if ntel or nsw or ntim:
            problems.append(f"VOID: off arm shows telemetry output (tel {ntel}, switch {nsw}, trace timing {ntim})")
    cc = ""
    if tp is not None and arm in ("on", "on-trace") and ntel:
        tels = [tp.parse_line(ln) for ln in lines if "strata telemetry: req=" in ln]
        hits = [tp.parse_hit_line(ln) for ln in lines if "decode expert cache hit rate" in ln]
        hits = [h for h in hits if h]
        tims = [tp.parse_timing_line(ln) for ln in lines if "strata decode timing:" in ln]
        tims = [x for x in tims if x]
        if len(tels) == len(hits) == len(tims):
            nf = 0
            for i, (a_, h_, tm_) in enumerate(zip(tels, hits, tims)):
                for f in tp.crosscheck(a_, h_, tm_):
                    findings.append(f"{stem} request {i}: {f}")
                    nf += 1
            cc = f"; crosscheck {len(tels)} request(s): " + ("ok" if not nf else f"{nf} finding(s)")
        else:
            skipped.append(stem)
            cc = f"; crosscheck skipped (telemetry {len(tels)} / hit-rate {len(hits)} / decode-timing {len(tims)} lines differ in number)"
            for i, a_ in enumerate(tels):   # the internal check still runs: histogram sums to the windows
                for f in tp.crosscheck(a_):
                    findings.append(f"{stem} request {i}: {f}")
    L.append(f"  {stem}: telemetry lines {ntel}, switch lines {nsw}, trace-timing lines {ntim} -> " + ("PROOF OK" if not problems else "PROOF FAIL: " + "; ".join(problems)) + cc)
    if problems:
        bad.append(stem)
if not kept:
    L.append("  NO kept starts")
    bad.append("none")
if findings:
    L.append("")
    L.append("== cross-check findings")
    L.extend("  " + f for f in findings)
L.append("")
if bad:
    L.append(f"B4 PROOF PROBLEM in {len(bad)} start(s): those arms are INERT / VOID, not results")
if order_bad:
    L.append("B4 ORDER EFFECT: off-late differs from off by more than 5%: the on-vs-off columns are unconfirmed")
nk = {a: sum(1 for k in kept if k[0] == a) for a in arms}
L.append("B4 kept starts per arm: " + ", ".join(f"{a}={n}" for a, n in nk.items()))
L.append("B4 proof=%s order=%s overhead=%s crosscheck=%s" % ("PROBLEM" if bad else "ok", "AFFECTED" if order_bad else "ok",
                                                        "COST" if cost else "WITHIN-NOISE" if judged else "n/a", "FINDINGS(%d)" % len(findings) if findings else "ok" if tp is not None else "skipped"))
Path(outp).write_text("\n".join(L) + "\n")
print("\n".join(L))
