#!/usr/bin/env python3
"""cl_sum.py screen SPEC JSONL WORKDIR OUTFILE   |   cl_sum.py health JSONL WORKDIR OUTFILE      (stdlib only, read-only)
screen: per arm and case decode tok/s of the kept starts, every compare entry of the spec (arm vs the mean of its reference arms), the null test ref-late vs ref,
  PROOF from the engine logs in WORKDIR (<arm>-r<rep>-a<attempt>.engine.log): every regex of spec["proof"][arm] must match, no regex of spec["forbid"][arm] may match,
  'resident RAM mode' = arena did not engage; expert-cache slot count per arm (a different count between arms = VOID).
  Words are PROPOSED thresholds (agent, not owner rules): GAIN / LOSS when |diff| > max(5%, 2 x combined standard error) (screen n = 1-2).
health: one row per engine start (no start dropped), decode tok/s of both cases, cold 10K prefill, pack load GiB/s, free 2 MiB blocks, arena line; spread, slow starts (< 92% of the fast-half median) and a bimodality verdict (PROPOSED)."""
import json, math, re, statistics, sys
from pathlib import Path

mean = lambda v: sum(v) / len(v)
sd = lambda v: statistics.stdev(v) if len(v) > 1 else float("nan")


def load(jsonl):
    return [json.loads(l) for l in open(jsonl) if l.strip()]


def logs_of(work):
    out = {}
    for f in sorted(Path(work).glob("*.engine.log")):
        m = re.match(r"(.+)-r(\d+)-a(\d+)\.engine\.log", f.name)
        if m:
            out[(m.group(1), int(m.group(2)), int(m.group(3)))] = f.read_text(errors="replace")
    return out


def screen(specp, jsonl, work, outp, minpct=5.0):
    spec = json.load(open(specp))
    recs = load(jsonl)
    kept = {}
    for r in recs:
        if r["arm"] == "warmup" or (r.get("regime") or {}).get("discarded"):
            continue
        kept[(r["arm"], r["rep"])] = r
    vals = {}
    for (arm, rep), r in sorted(kept.items()):
        for x in r["rows"]:
            if x.get("decode_tps") is not None:
                vals.setdefault((arm, x["case"]), []).append(x["decode_tps"])
    arms = [a for a in spec["arms"] if a != "warmup"]
    L = ["== decode tok/s per arm and case (screen: n = requests of the kept starts; a regime-discarded start is dropped)"]
    for c in spec["cases"]:
        for a in arms:
            v = vals.get((a, c), [])
            if v:
                L.append(f"  {c:11s} {a:11s} n={len(v)} mean {mean(v):7.1f}  values {', '.join('%.1f' % x for x in v)}")
    L += ["", "== compare (percent; reference = mean of the named reference arms' values)"]
    order_bad = False
    for c in spec["cases"]:
        for cmp_ in spec.get("compare", []):
            a, refs = cmp_["arm"], cmp_["ref"]
            v = vals.get((a, c), [])
            rv = [x for r in refs for x in vals.get((r, c), [])]
            if not v or not rv:
                L.append(f"  {c:11s} {a:11s} vs {'+'.join(refs)}: no values")
                continue
            d = (mean(v) / mean(rv) - 1) * 100
            se = math.sqrt((sd(v) / math.sqrt(len(v))) ** 2 + (sd(rv) / math.sqrt(len(rv))) ** 2) / mean(rv) * 100 if len(v) > 1 and len(rv) > 1 else float("nan")
            thr = max(minpct, 2 * se) if se == se else minpct
            if a == "ref-late":
                word = "ORDER EFFECT (> 5%)" if abs(d) > 5 else "null within 5%"
                order_bad |= abs(d) > 5
            else:
                word = "GAIN" if d > thr else "LOSS" if d < -thr else "no difference"
            L.append(f"  {c:11s} {a:11s} vs {'+'.join(refs):12s} {d:+6.1f}% (+-{se:.1f} 1se, n {len(v)} vs {len(rv)})  -> {word}")
    L += ["", "== regime canary (every attempt)"]
    for r in recs:
        g = r.get("regime")
        if g:
            L.append(f"  {r['arm']:11s} rep {r['rep']} attempt {r['attempt']}: prefill {g.get('prefill')} load {g.get('load')} slow={g.get('slow')} discarded={g.get('discarded')}")
    L += ["", "== proof (engine logs)"]
    logs = logs_of(work)
    bad, slots = [], {}
    for (arm, rep, att), t in logs.items():
        probs = []
        if arm not in spec["arms"]:
            continue
        for rx in spec.get("proof", {}).get(arm, []):
            if not re.search(rx, t):
                probs.append("missing: " + rx)
        for rx in spec.get("forbid", {}).get(arm, []):
            if re.search(rx, t):
                probs.append("forbidden line present: " + rx)
        if re.search(r"resident RAM mode: [0-9.]+ GiB of experts in RAM", t):
            probs.append("resident RAM mode (arena did not engage)")
        m = re.search(r"expert cache (\d+) slots", t)
        if m and arm != "warmup":
            slots.setdefault(arm, set()).add(int(m.group(1)))
        mid = re.search(r"strata serve: #4870 mid-coverage[^\n]*", t)
        tag = (" | " + mid.group(0)[:200]) if mid else ""
        L.append(f"  {arm}-r{rep}-a{att}: " + ("PROOF OK" if not probs else "PROOF FAIL: " + "; ".join(probs)) + (f" (slots {m.group(1)})" if m else "") + tag)
        if probs and arm != "warmup":
            bad.append(f"{arm}-r{rep}-a{att}")
    if not logs:
        L.append("  NO engine logs in " + work)
        bad.append("none")
    allslots = set().union(*slots.values()) if slots else set()
    if len(allslots) > 1:
        L.append(f"  VOID: expert cache slot counts differ between starts {dict((k, sorted(v)) for k, v in slots.items())}: an arm with a smaller cache is a false loss")
        bad.append("slots")
    L.append("")
    if bad:
        L.append(f"CL_SUM PROOF PROBLEM in {len(bad)}: {', '.join(bad)}: those arms are INERT / void, not results")
    if order_bad:
        L.append("CL_SUM ORDER EFFECT: ref-late differs from ref by more than 5% on a case: no gain / loss claim from this screen on that case")
    L.append("CL_SUM proof=%s order=%s" % ("PROBLEM" if bad else "ok", "AFFECTED" if order_bad else "ok"))
    Path(outp).write_text("\n".join(L) + "\n")
    print("\n".join(L))


def health(jsonl, work, outp):
    recs = [r for r in load(jsonl) if r["arm"] != "warmup"]
    logs = logs_of(work)
    rows = []
    for r in recs:
        key = (r["arm"], r["rep"], r["attempt"])
        t = logs.get(key, "")
        d = {}
        for x in r["rows"]:
            if x.get("decode_tps") is not None:
                d.setdefault(x["case"], []).append(x["decode_tps"])
                if x.get("prompt_tps") is not None and x["case"].startswith("long"):
                    d["prefill"] = [x["prompt_tps"]]
        ld = re.findall(r"loaded [0-9.]+ GiB at ([0-9.]+) GiB/s", t)
        fb = re.findall(r"only (\d+) GiB of free 2 MiB blocks", t)
        arena = "hugetlb" if re.search(r"MAP_HUGETLB (ok|mapped|enabled)", t) else ("no-hugetlb" if "MAP_HUGETLB unavailable" in t else "?")
        rows.append({"rep": r["rep"], "att": r["attempt"], "t": r.get("t", ""), "short": mean(d["short"]) if d.get("short") else None,
                     "ld": mean(d["longdec10k"]) if d.get("longdec10k") else None, "pf": d.get("prefill", [None])[0],
                     "load": float(ld[0]) if ld else (r.get("regime") or {}).get("load"), "big": r.get("big_free_gib_start"),
                     "short_blocks": int(fb[0]) if fb else None, "arena": arena, "tier": r.get("tier"), "noise": r.get("noise"),
                     "ram": bool(re.search(r"resident RAM mode: [0-9.]+ GiB of experts in RAM", t))})
    L = [f"== per-start health ({len(rows)} starts of arm ref, none dropped; decode tok/s; pf = cold 10K prefill tok/s; load = pack read GiB/s; big = free 2 MiB-block GiB at start)"]
    L.append("  rep att  short     ld10k     pf     load   big   blocks_msg arena       foreign%")
    f1 = lambda x, w, p=1: (f"{x:{w}.{p}f}" if x is not None else " " * (w - 1) + "-")
    for r in rows:
        L.append(f"  {r['rep']:3d} {r['att']:3d} {f1(r['short'], 7)} {f1(r['ld'], 9)} {f1(r['pf'], 7, 0)} {f1(r['load'], 6, 2)} {f1(r['big'], 5)}  {str(r['short_blocks'] or '-'):>9s} {r['arena']:11s} {f1(r['noise'], 5, 0)}")
    verdicts = []
    for name in ("ld", "short"):
        v = [r[name] for r in rows if r[name] is not None]
        if len(v) < 4:
            L.append(f"== {name}: only {len(v)} values: no bimodality statement")
            continue
        s = sorted(v)
        fast = statistics.median(s[len(s) // 2:])
        slow = [x for x in v if x < 0.92 * fast]
        gaps = max((s[i + 1] / s[i] - 1) * 100 for i in range(len(s) - 1))
        spread = (s[-1] / s[0] - 1) * 100
        L.append(f"== {name}: n={len(v)} median {statistics.median(v):.1f} fast-half median {fast:.1f} min {s[0]:.1f} max {s[-1]:.1f} spread {spread:.1f}% largest adjacent gap {gaps:.1f}%; slow (< 92% of fast) {len(slow)} of {len(v)} = {100 * len(slow) / len(v):.0f}%"
                 + (f"; slow values {', '.join('%.1f' % x for x in sorted(slow))}; slowdown vs fast {', '.join('%.0f%%' % (100 * (1 - x / fast)) for x in sorted(slow))}" if slow else ""))
        fastv = [x for x in v if x >= 0.92 * fast]
        sep = (min(fastv) / max(slow) - 1) * 100 if slow and fastv else 0.0
        worst = (1 - min(slow) / fast) * 100 if slow else 0.0
        if slow and len(fastv) >= 2 and worst >= 12 and sep >= 4:
            w = "BIMODAL (a slow mode >= 12% below the fast mode, separated by >= 4%: issue #7694 reproduces)"
        elif spread <= 5:
            w = "UNIMODAL (spread <= 5%: no slow starts)"
        elif slow:
            w = "SPREAD with mild slow starts (worst %.0f%% below fast, separation %.1f%%): not the #7694 pattern, read the table" % (worst, sep)
        else:
            w = "SPREAD within 8% of the fast half: no slow mode"
        verdicts.append(w)
        L.append(f"   verdict {name} (PROPOSED rule): {w}")
        sl = [r for r in rows if r[name] is not None and r[name] < 0.92 * fast]
        fa = [r for r in rows if r[name] is not None and r[name] >= 0.92 * fast]
        for lab, key in (("pack load GiB/s", "load"), ("free 2 MiB blocks GiB", "big"), ("cold 10K prefill", "pf")):
            a = [r[key] for r in sl if r[key] is not None]
            b = [r[key] for r in fa if r[key] is not None]
            if a and b:
                L.append(f"   {lab}: slow starts mean {mean(a):.2f} vs fast starts mean {mean(b):.2f}")
    ram = [r["rep"] for r in rows if r["ram"]]
    if ram:
        L.append(f"  VOID: starts with 'resident RAM mode' (arena did not engage): reps {ram}")
    if len(rows) < 8:
        L.append(f"  NOTE: only {len(rows)} starts (< 8 asked): too few for a bimodality statement")
    L.append("CL_HEALTH starts=%d verdict=%s" % (len(rows), " / ".join(verdicts) if verdicts else "none"))
    Path(outp).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "screen" and len(a) in (5, 6):
        screen(*a[1:5], minpct=float(a[5]) if len(a) == 6 else 5.0)
    elif a and a[0] == "health" and len(a) == 4:
        health(*a[1:])
    else:
        sys.exit(__doc__)
