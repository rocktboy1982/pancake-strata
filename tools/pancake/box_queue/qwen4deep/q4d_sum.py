#!/usr/bin/env python3
"""q4d_sum.py - judge of the Qwen4 deep-dive stages.  PC-written 2026-12-05, NOT RUN on the box (tested on the q4base raw files + synthetic logs).

    python3 q4d_sum.py KIND SIG.json JSONL ENGINE_LOG [--tier screen|confirm] [--verdict FILE] [--safe-env FILE]

KIND nan | spec | minp | ple | fp8 | prof | hlt.  Reads the harness jsonl (decode / prefill tok/s per arm and case) and the engine log (health per engine start:
non-finite logits, fatal GPU errors, driver pauses, PLE state, expert-cache hit rate).  Start -> arm: by SIG.json (flag / exe / log predicates on the engine-started
line; ambiguous = by order of the jsonl records, said in the output).  Prints per-arm tables and ONE last line  Q4D_VERDICT kind=... ; exit 0 | 6 void | 7 no data.
Statistics are descriptive: per-start means, SD, difference to the reference arm with the standard error of the start means; 'RESOLVED' needs |diff| > 2 SE and >= 1%.
A single start per arm is ONE sample (said in the line).  Numbers here are measurements of the run read, never estimates.
"""
import json, math, re, sys

STARTED = re.compile(r"engine started: (\S+) --serve (.*)$")
NONFIN = re.compile(r"non-finite logits \(#879\) in (a decode window|a prompt window|a first decode window)")
FATAL = re.compile(r"^strata serve: (?:fatal GPU error|prefill: the token id upload failed)", re.M)   # the "[strata] ... native ERR" echo is not counted twice
PAUSED = re.compile(r"the graphics driver paused the GPU for (\d+) ms")
HIT = re.compile(r"decode expert cache hit rate: ([\d.]+)% \((\d+) hits / (\d+) lookups\)")
REQ = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (?:(\d+) of )?(\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
PLE_LOCK = re.compile(r"PLE table locked in RAM")
PLE_NOLOCK = re.compile(r"PLE table loaded \(not locked\)|PLE table \(.*\) was not locked|the PLE table .*was not locked")
PLE_GIVEN = re.compile(r"PLE table lock given back")
PLE_LOAD = re.compile(r"PLE table (?:locked in RAM|loaded \(not locked\)) .* in ([\d.]+) s")
SLOTS = re.compile(r"expert cache (\d+) slots, ([\d.]+) GiB")
PHASES = ["embed+steps", "hc read: down+silu", "hc read: up", "hc read: inject", "hc read: mix", "hc read", "gdn conv+gates", "gdn recurrence", "gdn out proj", "gdn",
          "qsa: indexer gemms", "qsa: norm/rope/kv append/q prep", "qsa proj", "qsa indexer", "qsa select", "qsa attn", "router+shared", "host grouping", "gather", "wait copy",
          "dequant", "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "hc write"]
DENSE = ["hc read: down+silu", "hc read: up", "hc read: inject", "qsa proj", "qsa: indexer gemms", "gdn out proj", "router+shared"]
PFT = re.compile(r"strata prefill timing: (\d+) tokens, GPU timeline (\d+) ms, wall (\d+) ms, host staging (\d+) ms:(.*)$")
DECSTAGE = re.compile(r"strata decode GPU stages(?:, stage \d+)? \(ms/window\):(.*)$")
CENSUS = re.compile(r"hipBLASLt census shapes=(\d+) served=(\d+) launches=(\d+) fallbacks=(\d+)")
DECODE_CASES = ("short", "edit", "longdec10k", "longdec32k", "longdec64k", "longdec100k", "longdec128k")


def parse_args(s):
    toks, d, i = s.split(), {}, 0
    while i < len(toks):
        if toks[i].startswith("--"):
            if i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                d[toks[i]] = toks[i + 1]
                i += 2
            else:
                d[toks[i]] = ""
                i += 1
        else:
            i += 1
    return d


def split_starts(lines):
    out, cur = [], None
    for ln in lines:
        m = STARTED.search(ln)
        if m:
            cur = {"exe": m.group(1), "args": parse_args(m.group(2)), "lines": []}
            out.append(cur)
        elif cur is not None:
            cur["lines"].append(ln.rstrip("\n"))
    for s in out:
        t = "\n".join(s["lines"])
        s["text"] = t
        s["nonfinite"] = len(NONFIN.findall(t))
        s["fatal"] = len(FATAL.findall(t))
        s["paused"] = len(PAUSED.findall(t))
        s["ple"] = "locked" if PLE_LOCK.search(t) else ("not-locked" if PLE_NOLOCK.search(t) else ("direct" if "--ple-io" not in s["args"] and "PLE direct read probe" in t else "none"))
        s["given_back"] = bool(PLE_GIVEN.search(t))
        m = PLE_LOAD.search(t)
        s["ple_load_s"] = float(m.group(1)) if m else None
        h = [float(x[0]) for x in HIT.findall(t)]
        s["hit"] = h[-1] if h else None
        m = SLOTS.search(t)
        s["slots"] = int(m.group(1)) if m else None
        s["req"] = [(int(r[0]), float(r[8]), int(r[6]), int(r[9]), int(r[10])) for r in REQ.findall(t)]   # prompt, decode tok/s, generated, accepted, offered
    return out


def matches(sig, st):
    for k, v in sig.items():
        if k == "exe":
            if st["exe"] != v:
                return False
        elif k == "_log":
            if not re.search(v, st["text"]):
                return False
        elif k == "_not_log":
            if re.search(v, st["text"]):
                return False
        elif v is None:
            if k in st["args"]:
                return False
        elif v == "*":
            if k not in st["args"]:
                return False
        elif st["args"].get(k) != v:
            return False
    return True


def assign(starts, sigs, order):
    """arm of every start: unique signature match, else by position in the jsonl order (flag 'order')."""
    names = list(sigs)
    res = []
    for i, st in enumerate(starts):
        m = [n for n in names if matches(sigs[n], st)]
        if len(m) == 1:
            res.append((m[0], "sig"))
        elif order and i < len(order):
            res.append((order[i], "order"))
        else:
            res.append((m[0] if m else "?", "ambiguous" if m else "none"))
    return res


def records(jsonl):
    recs = []
    for ln in open(jsonl, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            recs.append(json.loads(ln))
        except ValueError:
            pass
    return recs


def metric(row):
    return row.get("decode_tps") if row.get("case") in DECODE_CASES else row.get("prompt_tps")


def case_value(rows, tier):
    vals = [metric(r) for r in rows if metric(r) is not None and (metric(r) > 0)]
    if not vals:
        return None
    if tier == "screen":
        return vals[-1]                  # the warm repeat of the same prompt (pf_verdict rule: last request)
    return sum(vals) / len(vals)


def per_arm(recs, tier):
    t = {}
    for r in recs:
        by = {}
        for row in r.get("rows", []):
            by.setdefault(row.get("case"), []).append(row)
        for c, rows in by.items():
            v = case_value(rows, tier)
            if v is not None:
                t.setdefault(r["arm"], {}).setdefault(c, []).append(v)
    return t


def stats(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    return n, m, sd


def table(t, ref, cases):
    out = []
    arms = list(t)
    out.append("%-10s %-11s %3s %9s %7s %8s  %s" % ("arm", "case", "n", "mean", "SD%", "vs " + ref, "verdict"))
    for c in cases:
        if ref not in t or c not in t[ref]:
            continue
        n0, m0, s0 = stats(t[ref][c])
        for a in arms:
            if c not in t[a]:
                continue
            n, m, s = stats(t[a][c])
            if a == ref:
                out.append("%-10s %-11s %3d %9.1f %7s %8s  reference" % (a, c, n, m, "%.1f" % (100 * s / m) if n > 1 else "n/a", "-"))
                continue
            d = 100.0 * (m - m0) / m0
            se = math.sqrt((0 if math.isnan(s) else s * s / n) + (0 if math.isnan(s0) else s0 * s0 / n0)) if (n > 1 or n0 > 1) else float("nan")
            if math.isnan(se):
                v = "ONE SAMPLE (no spread)"
            else:
                v = "RESOLVED" if abs(m - m0) > 2 * se and abs(d) >= 1.0 else "NOT RESOLVED"
            out.append("%-10s %-11s %3d %9.1f %7s %+7.1f%%  %s" % (a, c, n, m, "%.1f" % (100 * s / m) if n > 1 else "n/a", d, v))
    return out


def health(starts, assigned):
    out = ["%-3s %-10s %-9s %3s %9s %6s %7s %5s %-10s %6s" % ("st", "arm", "mapped", "req", "nonfinite", "fatal", "paused", "hit%", "PLE", "slots")]
    for i, (st, (a, how)) in enumerate(zip(starts, assigned), 1):
        out.append("%-3d %-10s %-9s %3d %9d %6d %7d %5s %-10s %6s" % (i, a, how, len(st["req"]), st["nonfinite"], st["fatal"], st["paused"],
                   "%.1f" % st["hit"] if st["hit"] is not None else "-", st["ple"] + ("+back" if st["given_back"] else ""), st["slots"] if st["slots"] else "-"))
    return out


def main(argv):
    pos = [a for a in argv if not a.startswith("--")]
    opt = {}
    for i, a in enumerate(argv):
        if a.startswith("--") and i + 1 < len(argv):
            opt[a] = argv[i + 1]
    if len(pos) < 4:
        print(__doc__)
        return 2
    kind, sigf, jsonl, logf = pos[:4]
    tier = opt.get("--tier", "confirm" if kind in ("spec", "ple", "fp8", "hlt") else "screen")
    sigs = json.load(open(sigf))
    recs = records(jsonl) if jsonl and jsonl != "-" else []
    lines = open(logf, encoding="utf-8", errors="replace").read().splitlines()
    starts = split_starts(lines)
    order = [r["arm"] for r in sorted(recs, key=lambda r: r.get("t", ""))]
    assigned = assign(starts, sigs, order if len(order) >= len(starts) else None)
    print("Q4D_SUMMARY kind=%s tier=%s engine starts=%d jsonl records=%d" % (kind, tier, len(starts), len(recs)))
    print("\n".join(health(starts, assigned)))
    if not starts and not recs:
        print("Q4D_VERDICT kind=%s NO-DATA" % kind)
        return 7
    t = per_arm(recs, tier)
    cases = []
    for a in t.values():
        for c in a:
            if c not in cases:
                cases.append(c)
    verdict = ""
    rc = 0
    if kind == "nan":
        arms = {}
        for st, (a, how) in zip(starts, assigned):
            d = arms.setdefault(a, {"starts": 0, "nonfinite": 0, "fatal": 0, "paused": 0, "short": 0})
            d["starts"] += 1; d["nonfinite"] += st["nonfinite"]; d["fatal"] += st["fatal"]; d["paused"] += st["paused"]
        for r in recs:      # a case with no usable value in a record = the case did not generate
            have = {row.get("case") for row in r.get("rows", []) if metric(row)}
            arms.setdefault(r["arm"], {"starts": 0, "nonfinite": 0, "fatal": 0, "paused": 0, "short": 0})["short"] += 0 if have else 1
        clean = []
        print("\nNAN TABLE (an arm is CLEAN with 0 non-finite and 0 fatal in every one of its starts; one start = one sample)")
        for a in sigs:
            if a.startswith("_"):
                continue
            d = arms.get(a)
            if not d:
                print("  %-9s NO START" % a)
                continue
            ok = d["nonfinite"] == 0 and d["fatal"] == 0 and d["starts"] >= 1
            print("  %-9s starts=%d nonfinite=%d fatal=%d driver-pauses=%d  %s" % (a, d["starts"], d["nonfinite"], d["fatal"], d["paused"], "CLEAN" if ok else "UNSTABLE"))
            if ok:
                clean.append(a)
        verdict = "clean=%s" % (",".join(clean) or "none")
        reserve = 0
        pref = ["s3stock", "s3w4", "s3res", "s2stock", "s2res"]
        pick = next((a for a in pref if a in clean), None)
        if pick in ("s3res", "s2res"):
            reserve = 1536
        if pick is None:
            reserve = 1536
        if "--safe-env" in opt:
            with open(opt["--safe-env"], "w", newline="\n") as f:
                f.write("# written by q4d_sum.py nan from %s\nQ4D_RESERVE=%d\nQ4D_NAN_PICK=%s\nQ4D_NAN_CLEAN=%s\n" % (jsonl, reserve, pick or "none", ",".join(clean) or "none"))
        verdict += " pick=%s reserve=%d" % (pick or "none", reserve)
        if not clean:
            rc = 0
    elif kind == "prof":
        agg = {n: 0.0 for n in PHASES}
        tot = 0.0
        ntok = 0
        nl = 0
        for ln in lines:
            m = PFT.search(ln)
            if not m or int(m.group(1)) < 2000:
                continue
            nl += 1
            ntok += int(m.group(1))
            tot += float(m.group(2))
            body = m.group(5)
            for n in PHASES:
                mm = re.search(r"(?:^|[ :])%s (\d+) \(" % re.escape(n), body)
                if mm:
                    agg[n] += float(mm.group(1))
        print("\nPREFILL GPU TIME BY PHASE over %d prompts >= 2000 tokens (%d tokens, GPU timeline %.0f ms)" % (nl, ntok, tot))
        if tot > 0:
            for n in sorted(agg, key=lambda x: -agg[x]):
                if agg[n] > 0:
                    print("  %-34s %9.0f ms %6.1f%%%s" % (n, agg[n], 100 * agg[n] / tot, "  [dense candidate]" if n in DENSE else ""))
            up = 100.0 * sum(agg[n] for n in DENSE) / tot
            verdict = "DENSE_UPPER_PCT=%.1f VERDICT=%s" % (up, "GO(>=10: the hipBLASLt rows MAY matter: run q4dtune)" if up >= 10 else "DEAD(<10: the owner kill rule)")
            print("  dense candidate phases (upper bound of the library GEMM share): %.1f%%" % up)
        else:
            verdict = "DENSE_UPPER_PCT=n/a VERDICT=NO-DATA(no 'strata prefill timing' line for a >= 2000 token prompt: STRATA_PREFILL_TIMING not honoured?)"
            rc = 7
        for ln in lines:
            m = CENSUS.search(ln)
            if m:
                print("  hipBLASLt census: shapes=%s served=%s launches=%s fallbacks=%s" % m.groups())
        last = [ln for ln in lines if DECSTAGE.search(ln)][-3:]
        for ln in last:
            print("  decode:", DECSTAGE.search(ln).group(0)[:400])
    else:
        ref = {"spec": "k3", "minp": "base", "ple": "dflt", "fp8": "stock", "hlt": "base"}[kind]
        print("\nPERFORMANCE (jsonl, tier %s: %s)" % (tier, "last request of a case" if tier == "screen" else "mean of the passes"))
        print("\n".join(table(t, ref, cases)))
        if kind == "ple":
            print("\nPLE STATE per arm (proof): dflt must say locked and NOT +back; mmap / ram: see below")
            by = {}
            for st, (a, how) in zip(starts, assigned):
                by.setdefault(a, []).append("%s%s load=%s" % (st["ple"], "+back" if st["given_back"] else "", "%.1fs" % st["ple_load_s"] if st["ple_load_s"] is not None else "-"))
            for a, v in by.items():
                print("  %-7s %s" % (a, " | ".join(v)))
            dflt_locked = all(s.startswith("locked") and "+back" not in s for s in by.get("dflt", ["none"]))
            verdict = "dflt_locked=%s" % ("yes" if dflt_locked else "NO(INERT: the lock never happened or was given back: the dflt-vs-mmap pair is void)")
        if kind == "fp8" and "--exe-choice" in opt:
            # the later stages follow the winner: nofp8 must beat stock by >= +3% AND be RESOLVED (|diff| > 2 SE) on BOTH decode cases (short, edit), else the file is removed (stock stays)
            import os
            win = True
            for c in ("short", "edit"):
                if not (c in t.get("stock", {}) and c in t.get("nofp8", {})):
                    win = False
                    break
                n0, m0, s0 = stats(t["stock"][c]); n1, m1, s1 = stats(t["nofp8"][c])
                se = math.sqrt((0 if math.isnan(s0) else s0 * s0 / n0) + (0 if math.isnan(s1) else s1 * s1 / n1)) if (n0 > 1 or n1 > 1) else float("nan")
                if math.isnan(se) or (m1 - m0) <= 2 * se or 100.0 * (m1 - m0) / m0 < 3.0:
                    win = False
            if win:
                with open(opt["--exe-choice"], "w", newline="\n") as fh:
                    fh.write(sigs["nofp8"]["exe"] + "\n")
            elif os.path.exists(opt["--exe-choice"]):
                os.remove(opt["--exe-choice"])
            verdict += " exe_choice=%s" % ("nofp8 (later stages use it)" if win else "stock")
        if kind in ("spec", "minp", "fp8", "hlt"):
            bad = [(a, st["nonfinite"], st["fatal"]) for st, (a, h) in zip(starts, assigned) if st["nonfinite"] or st["fatal"]]
            verdict = "unstable_starts=%s" % (bad or "none")
        if kind == "hlt":
            tabs = [("applied" if re.search(r"hipBLASLt tuning enabled \((\d+) rows, gfx1100, version 100500\)", st["text"]) else "not-applied") for st, (a, h) in zip(starts, assigned) if a == "tab"]
            verdict += " tab_proof=%s" % (",".join(tabs) or "none")
            miss = sorted({m for st, (a, h) in zip(starts, assigned) if a == "tab" for m in re.findall(r"Lt fallback; no calibration for (dtype=\S+ T=\d+ N=\d+ K=\d+ ldy=\d+)", st["text"])})
            print("\nSHAPES THE TABLE STILL MISSES (tab arm, STRATA_HIPBLASLT_VERBOSE): %d" % len(miss))
            for m in miss[:40]:
                print("  " + m)
        nst = {a: len(c) for a, c in ((a, t[a].get(cases[0], [])) for a in t)} if cases else {}
        verdict += " starts_per_arm=%s" % nst
        if all(v == 1 for v in nst.values() if nst):
            verdict += " (ONE start per arm = ONE sample, not a result)"
    print("Q4D_VERDICT kind=%s %s" % (kind, verdict))
    if "--verdict" in opt:
        with open(opt["--verdict"], "w", newline="\n") as f:
            f.write("Q4D_VERDICT kind=%s %s\n" % (kind, verdict))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
