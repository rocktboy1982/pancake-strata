#!/usr/bin/env python3
"""s1_r14sum.py OUTDIR OUTFILE : summary of the swap-block replay (read-only, stdlib).  OUTDIR = the replay_turns.py --out dir (runs.jsonl one record per arm run, replay.jsonl one row per request).
Per arm: runs, total prompt seconds, agent prompt seconds, mean ttft_s of the REUSING agent turns (kind agent, turn >= 1, reused > 0), parked / restored events, and from the logs found under OUTDIR the summed
park / restore milliseconds and the mean GB/s (line format '...conversation cache: parked|restored N tokens ... ; M MB in X ms (Y GB/s)': UNVERIFIED against a real log of this fork, spec 502 documents it).
Proof: runs.jsonl 'proof' = {regex: count}; a count of 0 = INERT for that run.  The control pair base vs base-m1 is the null: the arm effect is read against it (> 5% apart = ORDER EFFECT).
Verdict words are PROPOSED: POSITIVE when the plus arms are lower than BOTH base arms on mean reusing-turn ttft by >= 1% (the kill rule of R14) AND lower than their spread; else FLAT / NEGATIVE."""
import glob, json, os, re, statistics, sys

out, outp = sys.argv[1:3]
runs = [json.loads(l) for l in open(out + "/runs.jsonl") if l.strip()] if os.path.exists(out + "/runs.jsonl") else []
rows = [json.loads(l) for l in open(out + "/replay.jsonl") if l.strip()] if os.path.exists(out + "/replay.jsonl") else []
L, bad = [], []
mean = lambda v: sum(v) / len(v) if v else float("nan")
arms = []
for r in runs:
    if r["arm"] not in arms:
        arms.append(r["arm"])
L.append("== per arm (all reps)")
stat = {}
for a in arms:
    rr = [r for r in runs if r["arm"] == a]
    rw = [x for x in rows if x.get("arm") == a and not x.get("error")]
    reuse = [x["ttft_s"] for x in rw if x.get("kind") == "agent" and (x.get("turn") or 0) >= 1 and (x.get("reused") or 0) > 0 and x.get("ttft_s") is not None]
    tp = [r["totals"]["prompt_s"] for r in rr]
    ta = [r["totals"]["prompt_s_agent"] for r in rr]
    pk = sum(r["totals"].get("parked", 0) for r in rr)
    rs = sum(r["totals"].get("restored", 0) for r in rr)
    stat[a] = {"ttft": mean(reuse), "prompt": mean(tp), "n_reuse": len(reuse)}
    L.append(f"  {a:24s} runs {len(rr)}  prompt_s {', '.join('%.1f' % x for x in tp)} (agent {', '.join('%.1f' % x for x in ta)})  reusing-turn ttft_s mean {mean(reuse):.3f} (n={len(reuse)} rows)  parked {pk} restored {rs}")
    for r in rr:
        for rx, cnt in (r.get("proof") or {}).items():
            if not cnt:
                L.append(f"    PROOF FAIL rep {r.get('rep')}: 0 lines of /{rx}/ (INERT)")
                bad.append(a)
L.append("")
L.append("== park / restore cost from the logs under %s (sum ms, mean GB/s)" % out)
pat = re.compile(r"conversation cache: (parked|restored) (\d+) tokens.*?; ([\d.]+) MB in ([\d.]+) ms \(([\d.]+) GB/s\)")
for a in arms:
    ms = {"parked": [], "restored": []}
    gb = {"parked": [], "restored": []}
    for f in glob.glob(out + "/**/*", recursive=True):
        if os.path.isfile(f) and re.search(r"(^|/)%s-r\d+[^/]*(log|err|out)$" % re.escape(a), f.replace(chr(92), "/")):
            for m in pat.finditer(open(f, errors="replace").read()):
                ms[m[1]].append(float(m[4])); gb[m[1]].append(float(m[5]))
    L.append(f"  {a:24s} park n={len(ms['parked'])} sum {sum(ms['parked']):.0f} ms mean {mean(gb['parked']):.2f} GB/s | restore n={len(ms['restored'])} sum {sum(ms['restored']):.0f} ms mean {mean(gb['restored']):.2f} GB/s")
L.append("")
b, m1 = stat.get("base"), stat.get("base-m1")
p1, p2 = stat.get("plus-swap-block-64"), stat.get("plus-swap-block-64-r")
if b and m1 and p1 and p2:
    cb = (b["ttft"] + m1["ttft"]) / 2
    spread = abs(b["ttft"] - m1["ttft"]) / cb * 100
    pm = (p1["ttft"] + p2["ttft"]) / 2
    d = (pm / cb - 1) * 100
    word = "POSITIVE" if d <= -1.0 and abs(d) > spread else "NEGATIVE" if d >= 1.0 else "FLAT"
    L.append(f"== reusing-turn ttft: controls base {b['ttft']:.3f} / base-m1 {m1['ttft']:.3f} (spread {spread:.1f}%{', ORDER EFFECT' if spread > 5 else ''}); plus mean {pm:.3f} ({d:+.1f}% vs the control mean) -> {word}")
    L.append(f"   total prompt_s: base {b['prompt']:.1f}, base-m1 {m1['prompt']:.1f}, plus {p1['prompt']:.1f} / {p2['prompt']:.1f}")
else:
    L.append("== missing arm(s): cannot form the verdict")
    bad.append("missing-arm")
L.append("")
if bad:
    L.append("S1 PROOF PROBLEM in %d item(s): %s" % (len(bad), sorted(set(bad))))
L.append("S1 proof=%s" % ("PROBLEM" if bad else "ok"))
open(outp, "w").write("\n".join(L) + "\n")
print("\n".join(L))
