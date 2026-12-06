#!/usr/bin/env python3
"""d1r_base.py - base injection of the REDUCED Qwen4 decode screen nbft-q4-d1r.  stdlib only, no GPU.  PC-written 2026-12-06 (owner click: reduce nbft-q4-d1).

  python3 d1r_base.py pick   --spec SPEC.json --full FULL.json --meta META.json [--d DIR]
  python3 d1r_base.py inject --meta META.json --jsonl IN.jsonl --out OUT.jsonl

pick   : SPEC is the lean spec ft_gen_specs.py made for the d1r arms (first arm = 'base' = the stock K=3 start).  It writes FULL (a copy, unchanged: the spec the summary judges against)
         and looks for a COMPARABLE earlier base: sources in order  q4dspec arm k3 (owner's choice), q4dnan arm s3stock (stock K=3, 1 start, same cases, runs earlier in the queue).
         A source is used ONLY when every check passes (printed per source, PASS / FAIL with the reason):
           runtime ROCm 10.2 | same executable sha256 | same preset (log + exe keys ignored) | same effective arm (env + args + config; qwen4_mtp_spec default 3) | the source spec has all the cases
           of this spec | at least one clean, non-discarded start of the source arm with rows for every case | no 'non-finite' event in the source engine log (Qwen4 is NaN-prone).
         All pass -> SPEC is rewritten WITHOUT the base arm (and its compare refs): the stage saves that engine start; META says where the base comes from.  No source passes -> SPEC is left
         as it is (the stage runs its own base start): the answer is never an unpaired comparison.  Prints 'D1R_BASE injected ...' or 'D1R_BASE own ...' (one line, grep-able).
inject : OUT = IN + the source arm's clean starts relabelled arm 'base' (field injected_from = source jsonl + arm), so ft_sum.py (FULL spec) and pf_verdict.py read them as the base units.
         Without an injected source OUT = IN."""
import argparse, copy, hashlib, json, os, re, sys

D0 = os.environ.get("D1R_D", "/home/dan/clone-of-d/pancake-box/leads-test")
SOURCES = [("q4dspec", "k3"), ("q4dnan", "s3stock")]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def newest(d, kind, ext):
    c = sorted(f for f in os.listdir(d) if re.match(r"^q4d%s-\d{8}-\d{6}\.%s$" % (kind, ext), f)) if os.path.isdir(d) else []
    return os.path.join(d, c[-1]) if c else None


def norm_arm(a):
    """effective arm: env, args, config without the log path; qwen4_mtp_spec defaults to 3 (vendor K=3)"""
    cfg = dict(a.get("config") or {})
    cfg.pop("log", None)
    cfg.setdefault("qwen4_mtp_spec", 3)
    return {"env": dict(a.get("env") or {}), "args": {k: str(v) for k, v in (a.get("args") or {}).items()}, "config": cfg}


def load_json(p):
    return json.load(open(p, encoding="utf-8"))


def preset_core(p):
    d = load_json(p)
    d.pop("log", None)
    d.pop("exe", None)
    return d


def starts_of(jl, arm):
    out = []
    for l in open(jl, encoding="utf-8", errors="replace"):
        l = l.strip()
        if l.startswith("{"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if r.get("arm") == arm and r.get("clean") is not False and not (r.get("regime") or {}).get("discarded"):
                out.append(r)
    return out


def judge(src, arm, spec, d):
    """-> (ok, [lines], info)"""
    kind = src[len("q4d"):]
    res, info = [], {"source": src, "arm": arm}
    R = os.path.join(d, "results", "q4d")
    jl, hd = newest(R, kind, "jsonl"), newest(R, kind, "header")
    log = jl[:-len(".jsonl")] + ".engine.log" if jl else None
    if not jl or not hd:
        return False, ["FAIL %s: no results/q4d/%s-<stamp>.jsonl + .header yet" % (src, src)], info
    info.update(jsonl=jl, header=hd)
    hdr = open(hd, errors="replace").read()
    ok = True

    def chk(name, cond, why):
        nonlocal ok
        res.append("%s %s %s: %s" % ("PASS" if cond else "FAIL", src, name, why))
        ok = ok and bool(cond)
    m = re.search(r"rocm=(\S+)", hdr)
    chk("runtime", bool(m and "10.2" in m.group(1)), "header rocm=%s" % (m.group(1) if m else None))
    m = re.search(r"binary=(\S+) sha256=([0-9a-f]{64})", hdr)
    exe = (spec["arms"]["base"] or {}).get("exe")
    mine = sha256_file(exe) if exe and os.path.exists(exe) else None
    chk("exe sha256", bool(m and mine and m.group(2) == mine), "source %s vs this stage %s" % ((m.group(2)[:12] if m else None), (mine[:12] if mine else None)))
    sm = re.search(r"spec=(\S+)", hdr)
    sp = sm.group(1) if sm and os.path.exists(sm.group(1)) else None
    if not sp:
        cand = [f for f in os.listdir(os.path.join(d, "q4d", "gen")) if f.endswith("-%s.json" % src) and "sig" not in f] if os.path.isdir(os.path.join(d, "q4d", "gen")) else []
        sp = os.path.join(d, "q4d", "gen", cand[0]) if cand else None
    if not sp:
        res.append("FAIL %s spec: the source spec file is not found" % src)
        return False, res, info
    ss = load_json(sp)
    info["source_spec"] = sp
    sarm = ss["arms"].get(arm)
    na, nb = (norm_arm(sarm) if sarm else None), norm_arm(spec["arms"]["base"])
    diff = [k for k in ("env", "args", "config") if na is None or na[k] != nb[k]]
    why = "identical" if not diff else "; ".join("%s: source %s vs stage %s" % (k, json.dumps(na[k] if na else None, sort_keys=True), json.dumps(nb[k], sort_keys=True)) for k in diff)
    chk("effective arm", not diff, why)
    try:
        pc = preset_core(ss["base"]) == preset_core(spec["base"])
    except (OSError, ValueError, KeyError) as e:
        pc = False
    chk("preset", pc, "preset content (log, exe ignored) " + ("equal" if pc else "differs or unreadable"))
    miss = [c for c in spec["cases"] if c not in ss["cases"]]
    chk("cases", not miss, "source cases %s; missing %s" % (ss["cases"], miss or "none"))
    st = starts_of(jl, arm)
    have = [r for r in st if all(any(x.get("case") == c for x in r.get("rows", [])) for c in spec["cases"])]
    chk("clean starts", bool(have), "%d clean non-discarded record(s) of arm %s, %d with every case" % (len(st), arm, len(have)))
    nf = len(re.findall(r"non-?finite", open(log, errors="replace").read(), re.I)) if log and os.path.exists(log) else None
    chk("non-finite", nf == 0, "non-finite events in the source engine log: %s" % ("log missing" if nf is None else nf))
    info["n_starts"] = len(have)
    info["cases"] = list(spec["cases"])
    return ok, res, info


def cmd_pick(a):
    spec = load_json(a.spec)
    json.dump(spec, open(a.full, "w", encoding="utf-8", newline="\n"), indent=1)
    if "base" not in spec["arms"] or next(iter(spec["arms"])) != "base":
        print("D1R_BASE own: the spec has no leading base arm")
        json.dump({"injected": False}, open(a.meta, "w"))
        return 0
    chosen, tried = None, []
    for src, arm in SOURCES:
        ok, lines, info = judge(src, arm, spec, a.d)
        for l in lines:
            print("d1r " + l)
        tried.append({"source": src, "arm": arm, "ok": ok, "lines": lines})
        if ok and not chosen:
            chosen = info
    if not chosen:
        print("D1R_BASE own: no comparable earlier base (see the FAIL lines): the stage keeps its own base start")
        json.dump({"injected": False, "tried": tried}, open(a.meta, "w"), indent=1)
        return 0
    red = copy.deepcopy(spec)
    del red["arms"]["base"]
    for k in ("proof", "forbid"):
        if isinstance(red.get(k), dict):
            red[k].pop("base", None)
    red["compare"] = []
    red["predict"] = [p for p in red.get("predict", []) if p.get("arm") != "base"]
    red["note"] = "[d1r: base arm injected from %s arm %s, see META] " % (chosen["source"], chosen["arm"]) + red.get("note", "")
    json.dump(red, open(a.spec, "w", encoding="utf-8", newline="\n"), indent=1)
    json.dump({"injected": True, "chosen": chosen, "tried": tried}, open(a.meta, "w"), indent=1)
    print("D1R_BASE injected: base = %s arm %s (%d clean start(s) of %s); this stage runs %s" % (chosen["source"], chosen["arm"], chosen["n_starts"], os.path.basename(chosen["jsonl"]), ",".join(red["arms"])))
    return 0


def cmd_inject(a):
    meta = load_json(a.meta)
    lines = [l for l in open(a.jsonl, encoding="utf-8", errors="replace").read().split("\n") if l.strip()]
    n = 0
    if meta.get("injected"):
        c = meta["chosen"]
        for r in starts_of(c["jsonl"], c["arm"]):
            if not all(any(x.get("case") == k for x in r.get("rows", [])) for k in c["cases"]):
                continue
            r = dict(r)
            r["arm"] = "base"
            r["rows"] = [x for x in r.get("rows", []) if x.get("case") in c["cases"]]
            r["injected_from"] = "%s arm %s" % (c["jsonl"], c["arm"])
            lines.append(json.dumps(r))
            n += 1
        print("D1R_INJECT %d base start(s) from %s arm %s (%s); the comparison is paired against stored data of an earlier stage, not a start of this stage" % (n, c["jsonl"], c["arm"], c.get("source_spec")))
    else:
        print("D1R_INJECT none: the stage ran its own base start")
    open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick"); p.add_argument("--spec", required=True); p.add_argument("--full", required=True); p.add_argument("--meta", required=True); p.add_argument("--d", default=D0)
    p = sub.add_parser("inject"); p.add_argument("--meta", required=True); p.add_argument("--jsonl", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return cmd_pick(a) if a.cmd == "pick" else cmd_inject(a)


if __name__ == "__main__":
    sys.exit(main())
