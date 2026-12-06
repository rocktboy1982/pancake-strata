#!/usr/bin/env python3
"""ft_sum.py SPEC JSONL [--env-samples FILE] [--logs DIR] [--out-json FILE] - judge one flag-tuning screen slice (stdlib only, read-only).  PC-written 2026-12-05, NOT RUN on the box.
Reads the abtest jsonl (one record per arm start: arm, rep, attempt, rows[{case, decode_tps, prompt_tps}], texts{case: sha1 prefix}, regime{discarded, slow}); keys read defensively.
Per case the metric is abtest's own choice: prompt_tps for the long prompt cases (long64k, long3k, long*), decode_tps for the rest (longdec* = decode).
Reference of an arm = the spec 'compare' entry (default mean of base and base-late).  Rules (owner 2026-11-28/29 + task, PROPOSED words, not verdicts):
  PROMOTE  : >= +0.2% on a case, no case below -3%, proof clean, base-late within 5% of base on that case, text rule satisfied
  BAD      : best case below +0.2% (screen run 1: no gain, not retested; owner triage rule)
  HIGH     : any case >= +2% (flag for the ONE follow-up, with the rescreen rule of the protocol)
  MUDDY    : order effect (base-late vs base > 5% on a case), proof problem, arm regime-discarded twice, or NO DATA: postpone once to the end of the queue, never promote
  INERT    : proof regex absent in the arm's engine log (or the environ pair never seen): not a result
Text rule: the arm's text hash per case is compared with base: class E0 => must be identical (else 'E0 CLAIM BROKEN': text identity is NOT an exactness proof, so this only says run the parity ctest);
  E1 / UNKNOWN / LOSSY => reported only.  Exit 0 always.  --out-json writes {arm: {verdict, best_case, best_pct, worst_pct, cls, ...}} for ft_gen_iq3.py / ft_stack_gen.py."""
import json, math, os, re, statistics, sys

args = sys.argv[1:]
if len(args) < 2:
    sys.exit(__doc__)
spec = json.load(open(args[0], encoding="utf-8"))
jl = args[1]
opt = {}
i = 2
while i < len(args):
    opt[args[i]] = args[i + 1] if i + 1 < len(args) else ""
    i += 2
ENVS = opt.get("--env-samples")
LOGS = opt.get("--logs")
OUTJ = opt.get("--out-json")
CUT = float(opt.get("--cut", "0.2")); FLOOR = float(opt.get("--floor", "-3")); HIGHP = float(opt.get("--high", "2")); ORDER = float(opt.get("--order", "5"))

def metric_of(case):
    return "prompt_tps" if (case.startswith("long") and not case.startswith("longdec")) else "decode_tps"

recs = []
for l in open(jl, encoding="utf-8", errors="replace"):
    l = l.strip()
    if l.startswith("{"):
        try:
            recs.append(json.loads(l))
        except ValueError:
            pass
vals, texts, kept, disc = {}, {}, {}, {}
for r in recs:
    a = r.get("arm")
    if a == "warmup":
        continue
    reg = r.get("regime") or {}
    if reg.get("discarded"):
        disc[a] = disc.get(a, 0) + 1
        continue
    kept[a] = kept.get(a, 0) + 1
    for x in r.get("rows", []) or []:
        c = x.get("case")
        v = x.get(metric_of(c))
        if isinstance(v, (int, float)):
            vals.setdefault((a, c), []).append(float(v))
    for c, h in (r.get("texts") or r.get("res", {}).get("texts") or {}).items():
        texts.setdefault((a, c), set()).add(h)
cases = spec["cases"]
arms = [a for a in spec["arms"] if a != "warmup"]
mean = lambda v: sum(v) / len(v)

def refmean(refs, c):
    v = [x for r in refs for x in vals.get((r, c), [])]
    return mean(v) if v else None

# environ proof
env_seen = set()
if ENVS and os.path.exists(ENVS):
    for l in open(ENVS, encoding="utf-8", errors="replace"):
        l = l.strip()
        if "|" in l:
            env_seen.add(l.split("|", 1)[1])
cls_of = {}
for p in spec.get("predict", []):
    pass
slice_arms = {}
note = spec.get("note", "")
# class + environ pairs come from the plan (optional import) - the spec itself carries env per arm
out, rows_out = {}, []
L = ["== FT SUMMARY %s (cut +%.1f%%, floor %.0f%%, high +%.0f%%, order %.0f%%); metric per case: %s" % (os.path.basename(args[0]), CUT, FLOOR, HIGHP, ORDER, ", ".join("%s=%s" % (c, metric_of(c)) for c in cases)), ""]
L.append("%-14s %s" % ("arm", "  ".join("%-22s" % c for c in cases)) + "   verdict")
base_env = spec["arms"].get("base", {}).get("env", {})
order_bad = set()
for c in cases:
    b, bl = refmean(["base"], c), refmean(["base-late"], c)
    if b and bl and abs(bl / b - 1) * 100 > ORDER:
        order_bad.add(c)
for a in arms:
    if a in ("base", "base-late"):
        mb = [refmean([a], c) for c in cases]
        L.append("%-14s %s" % (a, "  ".join("%-22s" % ("%.1f (n=%d)" % (m, len(vals.get((a, c), []))) if m else "-") for m, c in zip(mb, cases))))
        continue
    refs = next((x["ref"] for x in spec.get("compare", []) if x["arm"] == a), ["base", "base-late"])
    pcts, cells, bad_proof = {}, [], []
    for c in cases:
        m, r_ = refmean([a], c), refmean(refs, c)
        if m and r_:
            pcts[c] = (m / r_ - 1) * 100
        cells.append("%-22s" % (("%+.1f%% (%.1f)" % (pcts[c], m)) if c in pcts else "-"))
    # proof from engine logs
    if LOGS and os.path.isdir(LOGS):
        found = False
        for f in sorted(os.listdir(LOGS)):
            if re.match(r"^(?:.*-)?%s(?:-r\d+-a\d+)?(?:\.engine)?\.log$" % re.escape(a), f):
                found = True
                t = open(os.path.join(LOGS, f), encoding="utf-8", errors="replace").read()
                for rx in spec.get("proof", {}).get(a, []):
                    if not re.search(rx, t):
                        bad_proof.append("missing: " + rx[:70])
                for rx in spec.get("forbid", {}).get(a, []):
                    if re.search(rx, t):
                        bad_proof.append("forbidden: " + rx[:70])
        if not found:
            bad_proof.append("no engine log of the arm in %s" % LOGS)
    envd = {k: v for k, v in spec["arms"][a].get("env", {}).items() if base_env.get(k) != v}
    if ENVS:
        for k, v in envd.items():
            if "%s=%s" % (k, v) not in env_seen:
                bad_proof.append("environ pair never seen: %s=%s" % (k, v))
    # text rule
    ck = None
    tdiff = []
    for c in cases:
        ta, tb = texts.get((a, c)), texts.get(("base", c))
        if ta and tb and ta != tb:
            tdiff.append(c)
    cls = spec.get("classes", {}).get(a, "UNKNOWN")
    best = max(pcts.values()) if pcts else None
    worst = min(pcts.values()) if pcts else None
    ordc = [c for c in pcts if c in order_bad]
    if not pcts or not kept.get(a):
        v = "MUDDY (no data%s)" % (", %d start(s) regime-discarded" % disc[a] if disc.get(a) else "")
    elif bad_proof:
        v = "INERT/PROOF (%s)" % "; ".join(bad_proof[:2])
    elif ordc:
        v = "MUDDY (order effect on %s: base-late vs base > %.0f%%)" % (",".join(ordc), ORDER)
    elif best >= CUT and worst > FLOOR:
        v = "PROMOTE" + (" +HIGH" if best >= HIGHP else "")
    elif worst <= FLOOR and best >= CUT:
        v = "MIXED (best %+.1f%%, worst %+.1f%% below the %.0f%% floor)" % (best, worst, FLOOR)
    else:
        v = "BAD (best %+.1f%% < +%.1f%%): screen run 1 no gain, not retested" % (best, CUT)
    if tdiff:
        v += " | text differs from base on: " + ",".join(tdiff) + (" (class E0 CLAIM NOT CONFIRMED by text: run the parity ctest; text identity is not an exactness proof, protocol 5)" if cls == "E0" else " (class %s: reported only)" % cls)
    L.append("%-14s %s   %s" % (a, "  ".join(cells), v))
    out[a] = dict(cls=cls, verdict=v.split(" ")[0], detail=v, best=best, worst=worst, pcts=pcts, text_differs=tdiff, proof_problems=bad_proof, refs=refs)
L += ["", "base vs base-late per case: " + ", ".join("%s %s" % (c, ("%+.1f%%" % ((refmean(['base-late'], c) / refmean(['base'], c) - 1) * 100)) if refmean(['base'], c) and refmean(['base-late'], c) else "-") for c in cases),
      "order effect on: " + (",".join(sorted(order_bad)) or "none"), "regime-discarded starts: " + (json.dumps(disc) if disc else "none")]
promo = [a for a, d in out.items() if d["verdict"] == "PROMOTE"]
L.append("FT_PROMOTE: " + (",".join(promo) or "none"))
L.append("FT_SUM slice=%s promote=%d arms=%d" % (os.path.basename(args[0]), len(promo), len(out)))
print("\n".join(L))
if OUTJ:
    json.dump({"spec": os.path.basename(args[0]), "arms": out, "order_bad": sorted(order_bad)}, open(OUTJ, "w"), indent=1)
