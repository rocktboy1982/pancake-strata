#!/usr/bin/env python3
"""gdn_sum.py JSONL WORKDIR OUTFILE : summary + proof of the GDN_CHUNKED clean confirm screen (specs 1480 / 1481; read-only, stdlib; PC 2026-12-04, NOT RUN on real data).
Per arm and case: the KEPT starts (a start the regime canary discarded is dropped; of several attempts of one rep the last non-discarded one counts): n, mean, sd.
  columns: long64k PREFILL tok/s (prompt_tps), edit PREFILL tok/s (prompt_tps), short / edit / longdec32k DECODE tok/s (decode_tps).
Then each gdn arm vs base, vs the MEAN of base and base-late (order-effect-proof reference), the null test base-late vs base (and gdn-late vs gdn).
Verdict words are PROPOSED thresholds (not owner rules): GAIN / LOSS when |diff vs mean reference| > max(3%, 2 x combined standard error) AND n >= 3 per side; the null test must be within 5% or the run is ORDER-AFFECTED.
PROOF per kept start from WORKDIR/<arm>-r<rep>-a<att>.dispatch.json (the served-path census, ABTEST_DISPATCH_REPORT=1): counter pf.gdn.rec.wmma_chunked > 0 in gdn arms, == 0 in base arms
(base > 0 = VOID: the scan is already on by default; gdn == 0 = INERT; no file = NO-REPORT, proof unverified for that start).  Engine logs: 'resident RAM mode' = the arena did not engage.
TEXTS: the harness hashes the short / edit replies per start (row key "texts"); same-arm starts differ on their own, so identity is read as: every gdn hash is inside the set of base hashes."""
import json, math, re, statistics, sys
from pathlib import Path

jsonl, work, outp = sys.argv[1:4]
COUNTER = "pf.gdn.rec.wmma_chunked"
recs = [json.loads(l) for l in open(jsonl) if l.strip()]
GROUP = {"base": "base", "base-late": "base", "gdn": "gdn", "gdn-late": "gdn"}
kept = {}
for r in recs:
    if r["arm"] == "warmup":
        continue
    if (r.get("regime") or {}).get("discarded"):
        continue
    kept[(r["arm"], r["rep"])] = r     # later attempts overwrite earlier ones
COLS = [("long64k", "prefill", "prompt_tps"), ("edit", "prefill", "prompt_tps"), ("short", "decode", "decode_tps"), ("edit", "decode", "decode_tps"), ("longdec32k", "decode", "decode_tps")]
vals = {}
for (arm, rep), r in sorted(kept.items()):
    for x in r["rows"]:
        for case, kind, key in COLS:
            if x["case"] == case and x.get(key) is not None:
                vals.setdefault((arm, case, kind), []).append(x[key])
arms = [a for a in ("base", "gdn", "base-late", "gdn-late") if any(k[0] == a for k in vals)]
mean = lambda v: sum(v) / len(v)
sd = lambda v: statistics.stdev(v) if len(v) > 1 else float("nan")
L = []
L.append("== per arm and case (kept starts; prefill = prompt tok/s of the row, decode = decode tok/s of the row; regime-discarded starts dropped)")
for case, kind, _ in COLS:
    for a in arms:
        v = vals.get((a, case, kind), [])
        if v:
            L.append(f"  {case:11s} {kind:8s} {a:10s} n={len(v)} mean {mean(v):8.1f} sd {sd(v):6.1f}  values {', '.join('%.0f' % x for x in v)}")
L.append("")
L.append("== gdn vs base, vs mean(base, base-late), null tests (percent)")
order_bad = False
verdicts = {}
for case, kind, _ in COLS:
    b, bl = vals.get(("base", case, kind), []), vals.get(("base-late", case, kind), [])
    if not b:
        continue
    ref = b + bl
    base = mean(ref)
    seb = sd(ref) / math.sqrt(len(ref)) if len(ref) > 1 else float("nan")
    if bl:
        d = (mean(bl) / mean(b) - 1) * 100
        order_bad |= abs(d) > 5
        L.append(f"  {case:11s} {kind:8s} NULL base-late vs base {d:+.1f}%" + ("  -> ORDER EFFECT (> 5%)" if abs(d) > 5 else "  (within 5%)"))
    for a in ("gdn", "gdn-late"):
        v = vals.get((a, case, kind), [])
        if not v:
            continue
        dr = (mean(v) / mean(b) - 1) * 100
        db = (mean(v) / base - 1) * 100
        se = math.sqrt((sd(v) / math.sqrt(len(v))) ** 2 + seb ** 2) / base * 100 if len(v) > 1 and seb == seb else float("nan")
        thr = max(3.0, 2 * se) if se == se else 3.0
        word = "n<3 (no verdict)" if min(len(v), len(ref)) < 3 else "GAIN" if db > thr else "LOSS" if db < -thr else "no difference"
        verdicts[(a, case, kind)] = word
        L.append(f"  {case:11s} {kind:8s} {a:9s} vs base {dr:+.1f}%, vs mean(base, base-late) {db:+.1f}% (+-{se:.1f} 1se, bar {thr:.1f})  -> {word}")
    v, vl = vals.get(("gdn", case, kind), []), vals.get(("gdn-late", case, kind), [])
    if v and vl:
        d = (mean(vl) / mean(v) - 1) * 100
        order_bad |= abs(d) > 5
        L.append(f"  {case:11s} {kind:8s} NULL gdn-late vs gdn {d:+.1f}%" + ("  -> ORDER EFFECT (> 5%)" if abs(d) > 5 else "  (within 5%)"))
L.append("")
L.append("== regime canary (every attempt)")
for r in recs:
    g = r.get("regime")
    if g:
        L.append(f"  {r['arm']:10s} rep {r['rep']} attempt {r['attempt']}: prefill {g.get('prefill')} load {g.get('load')} slow={g.get('slow')} discarded={g.get('discarded')}")
L.append("")
L.append("== texts (short / edit reply hashes per kept start; same-arm starts differ on their own on this model)")
for case in ("short", "edit"):
    hs = {"base": [], "gdn": []}
    for (arm, rep), r in sorted(kept.items()):
        h = (r.get("texts") or {}).get(case)
        if h is not None and arm in GROUP:
            hs[GROUP[arm]].append(h)
    if not hs["base"] and not hs["gdn"]:
        L.append(f"  {case}: no hashes in the rows")
        continue
    sb, sg = set(hs["base"]), set(hs["gdn"])
    L.append(f"  {case}: base starts {len(hs['base'])} distinct {len(sb)}; gdn starts {len(hs['gdn'])} distinct {len(sg)}; gdn hashes inside the base set: "
             + ("yes (identical-class evidence)" if sg and sg <= sb else "NO" if sg else "n/a") + (f"; gdn-only hashes {len(sg - sb)}" if sg - sb else ""))
L.append("")
L.append("== proof (served-path census + engine logs)")
bad, unknown = [], []


def counter_of(path):
    try:
        t = Path(path).read_text(errors="replace")
    except OSError:
        return None
    d = None
    try:
        d = json.loads(t)
    except ValueError:
        lines = t.splitlines()
        for i in range(len(lines) - 1):
            if lines[i].strip() == "{" and lines[i + 1].lstrip().startswith('"launches"'):
                for j in range(i + 1, len(lines)):
                    if lines[j].rstrip() == "}":
                        try:
                            d = json.loads("\n".join(lines[i:j + 1]))
                        except ValueError:
                            pass
                        break
                break
    if not isinstance(d, dict):
        return None
    e = (d.get("served") or {}).get(COUNTER)
    if e is None:
        return 0
    if isinstance(e, dict):
        return int(e.get("n", 0))
    if isinstance(e, (list, tuple)):
        return int(e[0])
    return int(e)


for (arm, rep), r in sorted(kept.items()):
    att = r.get("attempt", 0)
    stem = f"{arm}-r{rep}-a{att}"
    problems = []
    c = counter_of(Path(work) / (stem + ".dispatch.json"))
    if c is None:
        c = counter_of(Path(work) / (stem + ".engine.log"))
    grp = GROUP.get(arm)
    if c is None:
        unknown.append(stem)
        cs = "NO-REPORT (proof unverified)"
    else:
        cs = f"{COUNTER}={c}"
        if grp == "gdn" and c <= 0:
            problems.append("gdn arm: chunked counter 0 (INERT)")
        if grp == "base" and c > 0:
            problems.append("base arm: chunked counter > 0 (VOID: already on by default)")
    lg = Path(work) / (stem + ".engine.log")
    if lg.exists():
        if re.search(r"resident RAM mode: [0-9.]+ GiB of experts in RAM", lg.read_text(errors="replace")):
            problems.append("resident RAM mode (arena did not engage)")
    else:
        problems.append("no engine log")
    L.append(f"  {stem}: {cs} " + ("PROOF OK" if not problems and c is not None else "PROOF FAIL: " + "; ".join(problems) if problems else "PROOF UNVERIFIED"))
    if problems:
        bad.append(stem)
if not kept:
    L.append("  NO kept starts")
    bad.append("none")
L.append("")
if bad:
    L.append(f"GDN PROOF PROBLEM in {len(bad)} start(s): those arms are INERT / VOID / unproven, not results")
if unknown:
    L.append(f"GDN PROOF UNVERIFIED for {len(unknown)} start(s) (no dispatch report: the engine did not exit cleanly or the census was off)")
if order_bad:
    L.append("GDN ORDER EFFECT: a null test differs by more than 5%: judge nothing from this run without the mean-reference columns; consider a re-run")
nk = {a: sum(1 for k in kept if k[0] == a) for a in arms}
L.append("GDN kept starts per arm: " + ", ".join(f"{a}={n}" for a, n in nk.items()))
L.append("GDN proof=%s order=%s long64k-prefill=%s" % ("PROBLEM" if bad else "ok" if not unknown else "unverified", "AFFECTED" if order_bad else "ok", "VOID (proof problem)" if bad else verdicts.get(("gdn", "long64k", "prefill"), "n/a")))
Path(outp).write_text("\n".join(L) + "\n")
print("\n".join(L))
