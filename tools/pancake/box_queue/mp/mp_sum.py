#!/usr/bin/env python3
"""mp_sum.py JSONL WORKDIR OUTFILE : summary + proof of the spec-min-p cutoff A/B (spec 1650; read-only, stdlib).
Per arm and case: decode tok/s, ONE value per kept engine start (the mean of that start's rows of the case; a regime-discarded start is dropped, of several attempts of a rep the last kept one counts), n = starts.
Then every minp arm vs base, vs the MEAN of base and base-late (order-proof reference), the null test base-late vs base, exactness (text hashes of short / edit equal to base), acceptance per arm.
PROOF per engine log (WORKDIR/<arm>-r<rep>-a<attempt>.engine.log): the 'engine started:' line must carry '--spec-min-p <arm value>' (base arms: 0.5), there must be NO 'drafting: DFlash2 alone' line (that drafter strips
--spec-min-p: the arm would be INERT), and the 'drafts accepted A of O' counters must be present with O > 0 (the control that speculation ran); offered drafts per generated token are printed per arm (a higher cutoff must lower them).
Verdict words are PROPOSED thresholds (not owner rules): GAIN / LOSS when |diff| > max(3%, 2 x combined standard error) against the mean reference; the null test must be within 5% or the run is ORDER-AFFECTED."""
import json, math, re, statistics, sys
from pathlib import Path

jsonl, work, outp = sys.argv[1:4]
CUT = {"warmup": "0.5", "base": "0.5", "base-late": "0.5", "minp06": "0.6", "minp07": "0.7", "minp08": "0.8"}
CASES = ["short", "edit", "longdec32k"]
recs = [json.loads(l) for l in open(jsonl) if l.strip()]
kept = {}
for r in recs:
    if r["arm"] == "warmup" or (r.get("regime") or {}).get("discarded"):
        continue
    kept[(r["arm"], r["rep"])] = r          # later attempts overwrite earlier ones
vals, accs, texts = {}, {}, {}
for (arm, rep), r in sorted(kept.items()):
    for c in CASES:
        v = [x["decode_tps"] for x in r["rows"] if x.get("case") == c and x.get("decode_tps") is not None]
        a = [x["accept"] for x in r["rows"] if x.get("case") == c and x.get("accept") is not None]
        if v:
            vals.setdefault((arm, c), []).append(sum(v) / len(v))
        if a:
            accs.setdefault((arm, c), []).append(sum(a) / len(a))
    for c, h in (r.get("texts") or {}).items():
        texts.setdefault((arm, c), []).append(h)
arms = [a for a in CUT if a != "warmup" and any(k[0] == a for k in vals)]
mean = lambda v: sum(v) / len(v)
sd = lambda v: statistics.stdev(v) if len(v) > 1 else float("nan")
L = []
L.append("== decode tok/s per arm (one value per kept engine start; n = starts)")
for c in CASES:
    for a in arms:
        v = vals.get((a, c), [])
        if v:
            L.append(f"  {c:11s} {a:10s} n={len(v)} mean {mean(v):7.1f} sd {sd(v):5.1f}  values {', '.join('%.1f' % x for x in v)}")
L.append("")
L.append("== vs base, vs mean(base, base-late), null test (percent; offline model predicted minp07 about +4.7 short, +3.2 longdec32k, 0 edit)")
order_bad = False
for c in CASES:
    b, bl = vals.get(("base", c), []), vals.get(("base-late", c), [])
    if not b:
        L.append(f"  {c}: no base values"); continue
    ref = b + bl
    m = mean(ref); seb = sd(ref) / math.sqrt(len(ref)) if len(ref) > 1 else float("nan")
    if bl:
        d = (mean(bl) / mean(b) - 1) * 100
        L.append(f"  {c:11s} NULL base-late vs base {d:+.1f}%" + ("  -> ORDER EFFECT (> 5%)" if abs(d) > 5 else "  (within 5%)"))
        order_bad |= abs(d) > 5
    for a in ("minp06", "minp07", "minp08"):
        v = vals.get((a, c), [])
        if not v:
            continue
        dr = (mean(v) / mean(b) - 1) * 100
        db = (mean(v) / m - 1) * 100
        se = math.sqrt((sd(v) / math.sqrt(len(v))) ** 2 + seb ** 2) / m * 100 if len(v) > 1 and seb == seb else float("nan")
        thr = max(3.0, 2 * se) if se == se else 3.0
        word = "GAIN" if db > thr else "LOSS" if db < -thr else "no difference"
        L.append(f"  {c:11s} {a:10s} vs base {dr:+.1f}%, vs mean(base,base-late) {db:+.1f}% (+-{se:.1f} 1se, n={len(v)})  -> {word}")
L.append("")
L.append("== acceptance per arm (mean of the rows' accept field; a higher cutoff offers fewer, surer drafts)")
for c in CASES:
    for a in arms:
        v = accs.get((a, c), [])
        if v:
            L.append(f"  {c:11s} {a:10s} accept {mean(v):.3f} (n={len(v)})")
L.append("")
L.append("== exactness (text hash of short / edit per kept start; the cutoff only changes speculation, so every arm should give base's hash)")
for c in ("short", "edit"):
    bh = texts.get(("base", c), []) + texts.get(("base-late", c), [])
    ref = max(set(bh), key=bh.count) if bh else None
    for a in arms:
        h = texts.get((a, c), [])
        if h and ref:
            same = sum(1 for x in h if x == ref)
            L.append(f"  {c:6s} {a:10s} {same} of {len(h)} equal to base's modal hash" + ("" if same == len(h) else "  <- DIFFERS (verify-batch numerics or a real change: run the task gate on this arm before any promotion)"))
L.append("")
L.append("== regime canary (every attempt)")
for r in recs:
    g = r.get("regime")
    if g:
        L.append(f"  {r['arm']:10s} rep {r['rep']} attempt {r['attempt']}: prefill {g.get('prefill')} load {g.get('load')} slow={g.get('slow')} discarded={g.get('discarded')}")
L.append("")
L.append("== proof (engine logs)")
bad, per_arm = [], {}
logs = sorted(Path(work).glob("*.engine.log"))
for f in logs:
    m = re.match(r"(.+)-r(\d+)-a(\d+)\.engine\.log", f.name)
    if not m or m.group(1) not in CUT:
        continue
    arm = m.group(1)
    t = f.read_text(errors="replace")
    started = [ln for ln in t.splitlines() if "engine started:" in ln]
    got = re.findall(r"--spec-min-p (\S+)", started[0]) if started else []
    acc = [(int(a), int(o)) for a, o in re.findall(r"drafts accepted (\d+) of (\d+)", t)]
    gen = [int(g) for g in re.findall(r"(\d+) generated in", t)]
    problems = []
    if not started:
        problems.append("no 'engine started:' line")
    elif got != [CUT[arm]]:
        problems.append(f"command line --spec-min-p {got} != {CUT[arm]}")
    if "drafting: DFlash2 alone" in t:
        problems.append("DFlash2 drafting (--spec-min-p stripped: INERT)")
    off = sum(o for _, o in acc); ok = sum(a for a, _ in acc)
    if off <= 0:
        problems.append("no 'drafts accepted A of O' counter with O > 0 (speculation did not run)")
    if arm != "warmup":
        per_arm.setdefault(arm, []).append((ok, off, sum(gen)))
    L.append(f"  {f.name}: " + ("PROOF OK" if not problems else "PROOF FAIL: " + "; ".join(problems)) + f" (cutoff {got[0] if got else '-'}, drafts {ok} of {off} accepted, {sum(gen)} tokens)")
    if problems and arm != "warmup":
        bad.append(f.name)
if not logs:
    L.append("  NO engine logs in " + work)
    bad.append("none")
L.append("")
L.append("== control: offered drafts per generated token, accepted share (all kept logs of the arm; must fall as the cutoff rises, else the cutoff did not act)")
for a in arms:
    p = per_arm.get(a)
    if p:
        ok, off, gen = (sum(x[i] for x in p) for i in range(3))
        L.append(f"  {a:10s} offered/token {off / gen if gen else float('nan'):.3f}  accepted share {ok / off if off else float('nan'):.3f}  ({len(p)} logs)")
L.append("")
if bad:
    L.append(f"MP PROOF PROBLEM in {len(bad)} log(s): those arms are INERT / unproven, not results")
if order_bad:
    L.append("MP ORDER EFFECT: base-late differs from base by more than 5%: judge nothing without the mean-reference columns; consider a re-run")
L.append("MP proof=%s order=%s" % ("PROBLEM" if bad else "ok", "AFFECTED" if order_bad else "ok"))
Path(outp).write_text("\n".join(L) + "\n")
print("\n".join(L))
