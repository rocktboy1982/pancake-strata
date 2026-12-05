#!/usr/bin/env python3
"""s1_sum.py JSONL WORKDIR CFG OUTFILE : summary + PROOF + void-run guards of one stage-1 screen (read-only, stdlib).
Per arm and case: the metric of the KEPT starts (a start the regime canary discarded is dropped; of several attempts of one rep the last non-discarded one counts):
prompt tok/s for the cold prefill cases (long, long32k, long64k ...), decode tok/s for the others (short, edit, longdec*).  Then: every arm against the MEAN of the control arms
(ref, mid, late: the order-effect-proof reference), the null tests (late vs ref, mid vs ref), the pair test (plus vs plus-r), and the PROOF per arm from the engine logs
(WORKDIR/<arm>-r<rep>-a<attempt>.engine.log) using the spec's own proof regexes (every regex must match in every log of the arm, else the arm is INERT).
CFG keys: arms (run order), cases, ref / late / mid, pair, extract [{name, regex, agg}], differ [[a, b, name]] (a's value must differ from b's, else INERT), exceed [[a, b, name]] (a's value must be larger),
same_extract [[name, ref arm]] (printed against the ref), forbid {arm: [text]} (a text in a log = INERT), no_proof_note {arm: why no engine line exists}, texts info|same_expected.
Verdict words are PROPOSED thresholds (not owner rules): POSITIVE >= +2.0% and larger than the control drift, NEGATIVE <= -2.0%, else FLAT; the owner's flag-testing cut (0.2% clean, 2% high) is quoted, not applied."""
import json, math, re, statistics, sys
from pathlib import Path

LEAN = "--lean" in sys.argv          # lean2 (PREREAD=1, screen1): no warmup start, no late arm; judged row = the LAST request of each case in a start; the verdict words come from pf_verdict.py (appended by s1_run.sh)
if LEAN:
    sys.argv.remove("--lean")
jsonl, work, cfgp, outp = sys.argv[1:5]
cfg = json.load(open(cfgp))
if LEAN:
    cfg["arms"] = [a for a in cfg["arms"] if a != cfg.get("late")]      # the late arm does not exist in a lean screen: it is neither expected, nor a control, nor MISSING
    cfg["late"] = None
spec_proof = {}
try:
    sp = json.load(open(cfg.get("spec_path", ""))) if cfg.get("spec_path") else None
except Exception:
    sp = None
recs = [json.loads(l) for l in open(jsonl) if l.strip()] if Path(jsonl).exists() else []
PREFILL = re.compile(r"^long(\d+k)?$")      # prefill cases: long, long3k, long32k, long64k, long100k (decode cases are longdec*)


def metric(case):
    return "prompt_tps" if PREFILL.match(case) else "decode_tps"


mean = lambda v: sum(v) / len(v)
sd = lambda v: statistics.stdev(v) if len(v) > 1 else float("nan")
L = []
kept = {}
for r in recs:
    if r.get("arm") == "warmup":
        continue
    if (r.get("regime") or {}).get("discarded"):
        continue
    kept[(r["arm"], r["rep"])] = r
vals, texts = {}, {}
for (arm, rep), r in sorted(kept.items()):
    rws = r.get("rows", [])
    if LEAN:                                   # the first request of a case in a start pays the cold state: keep the last one
        last = {}
        for x in rws:
            last[x["case"]] = x
        rws = list(last.values())
    for x in rws:
        m = metric(x["case"])
        if x.get(m) is not None:
            vals.setdefault((arm, x["case"]), []).append(x[m])
    t = r.get("texts")
    if isinstance(t, dict):
        for c, v in t.items():
            texts.setdefault((arm, c), []).append(json.dumps(v, sort_keys=True))
arms, cases = cfg["arms"], cfg["cases"]
missing = [a for a in arms if not any(k[0] == a for k in vals)]
L.append("== metric per arm and case (kept starts; prompt tok/s for long* prefill cases, decode tok/s otherwise)")
for c in cases:
    for a in arms:
        v = vals.get((a, c), [])
        if v:
            L.append(f"  {c:11s} {a:24s} {metric(c)[:6]} n={len(v)} mean {mean(v):8.1f} sd {sd(v):6.1f}  values {', '.join('%.1f' % x for x in v)}")
        else:
            L.append(f"  {c:11s} {a:24s} NO VALUES")
L.append("")
ref, late, mid = cfg.get("ref"), cfg.get("late"), cfg.get("mid")
ctrl = [a for a in (ref, mid, late) if a]
L.append("== arm vs MEAN of the control arms %s (percent); control spread = max-min of the control means" % ctrl)
order_bad = False
for c in cases:
    cm = {a: mean(vals[(a, c)]) for a in ctrl if vals.get((a, c))}
    if ref not in cm:
        L.append(f"  {c}: no ref values"); continue
    base = mean(list(cm.values()))
    spread = (max(cm.values()) - min(cm.values())) / base * 100 if len(cm) > 1 else 0.0
    L.append(f"  {c:11s} controls " + ", ".join(f"{a} {m:.1f}" for a, m in cm.items()) + f"  -> base {base:.1f}, control spread {spread:.1f}%" + ("  ORDER EFFECT (> 5%)" if spread > 5 else ""))
    order_bad |= spread > 5
    for a in arms:
        if a in ctrl:
            continue
        v = vals.get((a, c), [])
        if not v:
            continue
        d = (mean(v) / base - 1) * 100
        dr = (mean(v) / cm[ref] - 1) * 100
        word = "POSITIVE" if d >= 2.0 and d > spread else "NEGATIVE" if d <= -2.0 else "FLAT"
        if LEAN:
            word = "see the LEAN VERDICT below (floor from results/noise-floor.json, not the +-2% rule)"
        L.append(f"  {c:11s} {a:24s} vs controls {d:+6.1f}%  (vs {ref} alone {dr:+.1f}%, n={len(v)})  -> {word}")
    pr = cfg.get("pair")
    if pr and vals.get((pr[0], c)) and vals.get((pr[1], c)):
        a1, a2 = mean(vals[(pr[0], c)]), mean(vals[(pr[1], c)])
        dd = (a2 / a1 - 1) * 100
        L.append(f"  {c:11s} PAIR {pr[1]} vs {pr[0]} {dd:+.1f}%" + ("  -> the two plus rows disagree by > 5%: NOT a stable result" if abs(dd) > 5 else "  (consistent)"))
L.append("")
L.append("== regime canary (every attempt)")
for r in recs:
    g = r.get("regime")
    if g:
        L.append(f"  {r['arm']:24s} rep {r['rep']} attempt {r.get('attempt')}: prefill {g.get('prefill')} load {g.get('load')} slow={g.get('slow')} discarded={g.get('discarded')}")
L.append("")
# ------------------------------------------------------------------------------------------------ proof and extracts
spec_name = sys.argv[5] if len(sys.argv) > 5 else cfg.get("spec_file")
proof_re = {}
try:
    sj = json.load(open(spec_name)) if spec_name else {}
    proof_re = sj.get("proof") or (sj.get("replay") or {}).get("proof") or {}
except Exception:
    proof_re = {}
L.append("== proof (engine logs; the spec's own regexes must ALL match in EVERY log of the arm)")
bad, ext_vals = [], {}
logs = sorted(Path(work).glob("*.engine.log"))
for f in logs:
    m = re.match(r"(.+)-r(\d+)-a(\d+)\.engine\.log", f.name)
    if not m or m.group(1) == "warmup":
        continue
    arm = m.group(1)
    t = f.read_text(errors="replace")
    problems = []
    for rx in proof_re.get(arm, []):
        if not re.search(rx, t):
            problems.append("missing /%s/" % rx)
    for txt in (cfg.get("forbid") or {}).get(arm, []):
        if txt in t:
            problems.append("forbidden text present: %s" % txt)
    for e in cfg.get("extract", []):
        vs = [float(x) for x in re.findall(e["regex"], t)]
        if vs:
            ext_vals.setdefault((arm, e["name"]), []).append(max(vs) if e.get("agg") == "max" else vs[-1])
    L.append(f"  {f.name}: " + ("PROOF OK" if not problems else "PROOF FAIL: " + "; ".join(problems)))
    if problems:
        bad.append(f.name)
if not [f for f in logs if not f.name.startswith("warmup-")]:
    L.append("  NO engine logs in " + work)
    bad.append("none")
for a, why in (cfg.get("no_proof_note") or {}).items():
    L.append(f"  NOTE {a}: {why}")
for a in missing:
    L.append(f"  MISSING ARM {a}: no kept values (the arm never produced a fast-regime start, or failed)")
    bad.append("missing:" + a)
L.append("")
if cfg.get("extract"):
    L.append("== extracted engine-log values per arm (last of each log; max for counters)")
    for e in cfg["extract"]:
        for a in arms:
            v = ext_vals.get((a, e["name"]))
            if v:
                L.append(f"  {e['name']:26s} {a:24s} {v}")
    for a, b, name in cfg.get("differ", []):
        va, vb = ext_vals.get((a, name)), ext_vals.get((b, name))
        if va and vb and va[-1] == vb[-1]:
            L.append(f"  INERT: {name} of {a} ({va[-1]:g}) equals {b} ({vb[-1]:g})")
            bad.append(f"inert:{a}")
        elif va and vb:
            L.append(f"  ok: {name} of {a} = {va[-1]:g} differs from {b} = {vb[-1]:g} ({va[-1] - vb[-1]:+g})")
    for a, b, name in cfg.get("exceed", []):
        va, vb = ext_vals.get((a, name)), ext_vals.get((b, name))
        if va and vb and not va[-1] > vb[-1]:
            L.append(f"  INERT: {name} of {a} ({va[-1]:g}) is not larger than {b} ({vb[-1]:g})")
            bad.append(f"inert:{a}")
        elif va and vb:
            L.append(f"  ok: {name} of {a} = {va[-1]:g} > {b} = {vb[-1]:g}")
    L.append("")
if cfg.get("texts"):
    L.append("== text identity vs the ref arm (informational; abtest.py's own text compare is in its stdout)")
    for c in cases:
        r0 = texts.get((ref, c))
        for a in arms:
            if a == ref or not texts.get((a, c)) or not r0:
                continue
            same = texts[(a, c)][0] == r0[0]
            L.append(f"  {c:11s} {a:24s} text {'IDENTICAL' if same else 'DIFFERENT'} to {ref}" + ("" if same or cfg["texts"] != "same_expected" else "   <-- an EXACT switch changed the text: investigate (placement noise can also do it on a lossy stack)"))
    L.append("")
if bad:
    L.append(f"S1 PROOF PROBLEM in {len(bad)} item(s): {sorted(set(bad))}: those arms are INERT / unproven / missing, NOT results")
if order_bad:
    L.append("S1 ORDER EFFECT: the control arms differ by more than 5% on a case: judge nothing from that case without the control spread")
L.append("S1 proof=%s order=%s" % ("PROBLEM" if bad else "ok", "AFFECTED" if order_bad else "ok"))
Path(outp).write_text("\n".join(L) + "\n")
print("\n".join(L))
