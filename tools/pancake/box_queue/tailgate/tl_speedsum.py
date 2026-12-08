#!/usr/bin/env python3
"""tl_speedsum.py JSONL WORKDIR OUTFILE : summary + proof of the clean Q2_0 speed confirm (spec 1500; read-only, stdlib).
Per arm and case: decode tok/s of the KEPT starts (a start whose regime canary discarded it is dropped; of several attempts of one rep the last non-discarded one counts), n, mean, sd.
Then: every arm vs ref, vs the MEAN of ref and ref-late (order-effect-proof reference), the null test ref-late vs ref (and ecap-late vs ecap), and the PROOF per arm from the engine logs in WORKDIR
(<arm>-r<rep>-a<attempt>.engine.log): ecap arms need the startup line 'STRATA_VERIFY_ECAP=N (changes the output)' and the counter 'draft-only CPU experts skipped' > 0; ref arms none of them; 'resident RAM mode' anywhere = arena did not engage.
Verdict words are PROPOSED thresholds (not owner rules): GAIN / LOSS when |diff| > max(3%, 2 x combined standard error) against the mean reference; the null test must be within 5% or the run is ORDER-AFFECTED."""
import json, math, re, statistics, sys
from pathlib import Path

jsonl, work, outp = sys.argv[1:4]
recs = [json.loads(l) for l in open(jsonl) if l.strip()]
WANT = {"ref": None, "ecap": ("0",), "ecap1": ("1",), "ref-late": None, "ecap-late": ("0",)}
kept = {}
for r in recs:
    if r["arm"] == "warmup":
        continue
    if (r.get("regime") or {}).get("discarded"):
        continue
    kept[(r["arm"], r["rep"])] = r     # later attempts overwrite earlier ones
vals = {}
for (arm, rep), r in sorted(kept.items()):
    for x in r["rows"]:
        if x.get("decode_tps") is not None and x["case"] in ("short", "edit", "longdec32k"):
            vals.setdefault((arm, x["case"]), []).append(x["decode_tps"])
arms = [a for a in WANT if any(k[0] == a for k in vals)]
cases = ["short", "edit", "longdec32k"]
L = []
mean = lambda v: sum(v) / len(v)
sd = lambda v: statistics.stdev(v) if len(v) > 1 else float("nan")
L.append("== decode tok/s per arm (kept starts; n = starts x passes; regime-discarded starts dropped)")
for c in cases:
    for a in arms:
        v = vals.get((a, c), [])
        if v:
            L.append(f"  {c:11s} {a:10s} n={len(v)} mean {mean(v):7.1f} sd {sd(v):5.1f}  values {', '.join('%.1f' % x for x in v)}")
L.append("")
L.append("== vs ref, vs mean(ref, ref-late), null tests (percent)")
order_bad = False
for c in cases:
    r, rl = vals.get(("ref", c), []), vals.get(("ref-late", c), [])
    if not r:
        L.append(f"  {c}: no ref values"); continue
    base = mean(r + rl) if rl else mean(r)
    sebase = (sd(r + rl) / math.sqrt(len(r + rl))) if len(r + rl) > 1 else float("nan")
    if rl:
        d = (mean(rl) / mean(r) - 1) * 100
        L.append(f"  {c:11s} NULL ref-late vs ref {d:+.1f}%" + ("  -> ORDER EFFECT (> 5%)" if abs(d) > 5 else "  (within 5%)"))
        order_bad |= abs(d) > 5
    for a in ("ecap", "ecap1", "ecap-late"):
        v = vals.get((a, c), [])
        if not v:
            continue
        dr = (mean(v) / mean(r) - 1) * 100
        db = (mean(v) / base - 1) * 100
        se = math.sqrt((sd(v) / math.sqrt(len(v))) ** 2 + sebase ** 2) / base * 100 if len(v) > 1 else float("nan")
        thr = max(3.0, 2 * se) if se == se else 3.0
        word = "GAIN" if db > thr else "LOSS" if db < -thr else "no difference"
        L.append(f"  {c:11s} {a:10s} vs ref {dr:+.1f}%, vs mean(ref,ref-late) {db:+.1f}% (+-{se:.1f} 1se)  -> {word}")
    v, vl = vals.get(("ecap", c), []), vals.get(("ecap-late", c), [])
    if v and vl:
        d = (mean(vl) / mean(v) - 1) * 100
        L.append(f"  {c:11s} NULL ecap-late vs ecap {d:+.1f}%" + ("  -> ORDER EFFECT (> 5%)" if abs(d) > 5 else "  (within 5%)"))
        order_bad |= abs(d) > 5
L.append("")
L.append("== regime canary (every attempt)")
for r in recs:
    g = r.get("regime")
    if g:
        L.append(f"  {r['arm']:10s} rep {r['rep']} attempt {r['attempt']}: prefill {g.get('prefill')} load {g.get('load')} slow={g.get('slow')} discarded={g.get('discarded')}")
L.append("")
L.append("== proof (engine logs)")
bad = []
for f in sorted(Path(work).glob("*.engine.log")):
    m = re.match(r"(.+)-r(\d+)-a(\d+)\.engine\.log", f.name)
    if not m or m.group(1) == "warmup":
        continue
    arm = m.group(1)
    t = f.read_text(errors="replace")
    ecap_line = re.findall(r"STRATA_VERIFY_ECAP=(\d+) \(changes the output\)", t)
    cnt = [int(x) for x in re.findall(r"STRATA_VERIFY_ECAP: (\d+) draft-only CPU experts skipped", t)]
    problems = []
    if re.search(r"resident RAM mode: [0-9.]+ GiB of experts in RAM", t):
        problems.append("resident RAM mode (arena did not engage)")
    want = WANT.get(arm, "?")
    if want is None:
        if ecap_line or cnt:
            problems.append("exact arm shows ECAP line/counter")
    elif want == "?":
        problems.append("unknown arm")
    else:
        if ecap_line != [want[0]]:
            problems.append(f"ECAP startup line {ecap_line} != {want[0]}")
        if not cnt or max(cnt) <= 0:
            problems.append("ECAP counter 0/absent (INERT)")
    L.append(f"  {f.name}: " + ("PROOF OK" if not problems else "PROOF FAIL: " + "; ".join(problems)) + (f" (counter {max(cnt) if cnt else 0})" if want not in (None, "?") else ""))
    if problems:
        bad.append(f.name)
if not list(Path(work).glob("*.engine.log")):
    L.append("  NO engine logs in " + work)
    bad.append("none")
L.append("")
if bad:
    L.append(f"TL_SPEED PROOF PROBLEM in {len(bad)} log(s): those arms are INERT / unproven, not results")
if order_bad:
    L.append("TL_SPEED ORDER EFFECT: a null test differs by more than 5%: judge nothing from this run without the mean-reference columns; consider a re-run")
L.append("TL_SPEED proof=%s order=%s" % ("PROBLEM" if bad else "ok", "AFFECTED" if order_bad else "ok"))
Path(outp).write_text("\n".join(L) + "\n")
print("\n".join(L))
