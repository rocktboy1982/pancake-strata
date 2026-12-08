#!/usr/bin/env python3
"""cl_pass.py - AF1 PASS-SIZE KL PROBE (Avalon issue #50: +2.3% PPL, KLD 0.296 vs 0.057 at 1-token passes from a host-side PLE read).  PC-written 2026-12-04, NOT RUN.
   cl_pass.py run SPEC SET OUTDIR [--arms W1,W3,W8,W1r,Bw1,B512,B512r] [--dry-run]     (run from the dm-policy tree: cwd = dmwt; needs tools/pancake/abtest.py there)
   cl_pass.py report OUTDIR [OUTFILE]                                                     (stdlib only; reads <arm>.tsv + .meta.json)
   cl_pass.py selftest
One config (the IQ2_XS stack of spec 1401, arm ref of SPEC) scored through terminal/tools/force_check.py score with FP32 head logits and the top-20 list per position, with the
SAME forced text, while ONLY the size of the passes that read the prompt changes:
  W1 W3 W8 : --path prompt (the whole text is read through the verify WINDOWS: STRATA_LOGPOS, --short-read big); window size = --spec N  (1, 3, 8 tokens); every position scored.
  W1r      : W1 again (the noise floor: two runs of one config are not bit-identical).
  Bw1      : --path decode, no drafter, --spec 1, prompt through 1-token windows (--short-read big), the continuation scored in 1-token decode windows.
  B512     : --path decode, no drafter, --spec 1, --prefill 512 --short-read 0: the prompt goes through the BATCHED prefill in 512-token chunks (the way a normal request is read),
             the continuation is scored in 1-token decode windows (the batched path has no per-position logprob writer: only the continuation after it can be scored).
  B512r    : B512 again (noise).
Read: B512 vs Bw1 = the effect of the prompt pass size (512 vs 1) on everything that is scored after it, decode arithmetic identical.  W3 / W8 vs W1 = the effect of the window size
inside the windows path.  Bw1 vs W1 on the continuation = the method check (same prompt pass size, decode path vs prompt path: must be ~ noise).
The engine reads the PLE rows after the launch in every one of these paths (the lead); the probe measures the NET effect of the pass size, not the PLE read alone.
Metrics per pair over the common positions (id, pos): dNLL of the forced token and the PPL ratio, mean |dlogp|, top-1 agreement, KL symmetric over the top-20 + one tail bucket (an ESTIMATE:
ids of one list missing from the other get the other's tail mass spread uniformly over the vocabulary).  Verdict words are PROPOSED (agent, not owner rules): FLAG when KLsym >= 0.01 or
|dPPL| >= 1% AND more than 3 x the noise pair; SMALL when above 3 x noise only; else within noise."""
import json, math, os, subprocess, sys, time
from pathlib import Path

VOCAB = 248320
TOPK = 20
PROBES = {
    "W1": {"path": "prompt", "spec": 1}, "W3": {"path": "prompt", "spec": 3}, "W8": {"path": "prompt", "spec": 8}, "W1r": {"path": "prompt", "spec": 1},
    "Bw1": {"path": "decode", "spec": 1, "short_read": 1000000}, "B512": {"path": "decode", "spec": 1, "prefill": 512, "short_read": 0},
    "B512r": {"path": "decode", "spec": 1, "prefill": 512, "short_read": 0},
}
DEFAULT_ARMS = ["W1", "W3", "W8", "W1r", "Bw1", "B512", "B512r"]
STRIP = {"--mtp", "--spec", "--spec-min-p", "--draft", "--draft-model", "--draft-fallback", "--mtp-draft-vocab", "--draft-conf", "--draft-cap", "--prefill", "--short-read", "--suffix-draft"}
# (arm, reference arm, scope, noise pair, what)
PAIRS = [
    ("W1r", "W1", "all", None, "NOISE A: the same config twice (windows path)"),
    ("B512r", "B512", "cont", None, "NOISE B: the same config twice (batched prompt)"),
    ("W3", "W1", "all", "W1r|W1", "window size 3 vs 1 (every position)"),
    ("W8", "W1", "all", "W1r|W1", "window size 8 vs 1 (every position)"),
    ("W8", "W3", "all", "W1r|W1", "window size 8 vs 3 (every position)"),
    ("B512", "Bw1", "cont", "B512r|B512", "PROMPT PASS 512 (batched) vs 1 (windows), continuation scored identically"),
    ("Bw1", "W1", "cont", "W1r|W1", "METHOD CHECK: same 1-token prompt passes, decode path vs prompt path (continuation)"),
    ("B512", "W1", "cont", "W1r|W1", "batched 512 prompt vs the all-1-token reference (continuation)"),
]


# ------------------------------------------------------------------ report (pure)
def load_arm(tsv):
    meta = json.load(open(tsv + ".meta.json"))
    lines = open(tsv).read().split("\n")
    rows = {}
    for it in meta["items"]:
        P = it["prompt_len"]
        for ln in lines[it["first_line"]:it["end_line"]]:
            f = ln.split("\t")
            if len(f) < 9:
                continue
            pos = int(f[0])
            top = {}
            for x in f[8:]:
                i, _, v = x.partition(":")
                if v:
                    top[int(i)] = float(v)
            rows[(it["id"], pos)] = (pos >= P - 1, float(f[2]), int(f[3]), top)
    return rows


def kl_dir(pa, pb):
    """KL(a || b) from two top-K logprob dicts + a tail bucket (estimate)."""
    ma = sum(math.exp(v) for v in pa.values())
    mb = sum(math.exp(v) for v in pb.values())
    ta, tb = max(1e-12, 1.0 - ma), max(1e-12, 1.0 - mb)
    unseen = math.log(tb / (VOCAB - len(pb)))
    k = 0.0
    for i, lp in pa.items():
        k += math.exp(lp) * (lp - pb.get(i, unseen))
    return k + ta * math.log(ta / tb)


def compare(a, b, scope):
    ra, rb = load_arm(a), load_arm(b)
    keys = [k for k in ra if k in rb and (scope == "all" or (ra[k][0] and rb[k][0]))]
    n = len(keys)
    if n == 0:
        return None
    dn = [-(rb[k][1] - ra[k][1]) for k in keys]          # NLL(b) - NLL(a)
    kls = [0.5 * (kl_dir(ra[k][3], rb[k][3]) + kl_dir(rb[k][3], ra[k][3])) for k in keys]
    return {"n": n, "nll_a": -sum(ra[k][1] for k in keys) / n, "nll_b": -sum(rb[k][1] for k in keys) / n, "dnll": sum(dn) / n,
            "dppl_pct": (math.exp(sum(dn) / n) - 1) * 100, "mean_abs_dlp": sum(abs(x) for x in dn) / n, "max_abs_dlp": max(abs(x) for x in dn),
            "top1": 100.0 * sum(1 for k in keys if ra[k][2] == rb[k][2]) / n, "klsym": sum(kls) / n, "kl_max": max(kls)}


def report(outdir, outp=None):
    out = Path(outdir)
    L = ["== AF1 pass-size KL probe (engine = the stack of the arm ref of the spec; scored forced text; KL = top-20 + tail estimate)"]
    res = {}
    for arm, ref, scope, noise, what in PAIRS:
        ta, tb = out / (arm + ".tsv"), out / (ref + ".tsv")
        if not (ta.exists() and tb.exists() and Path(str(ta) + ".meta.json").exists() and Path(str(tb) + ".meta.json").exists()):
            L.append(f"  {arm:6s} vs {ref:5s} [{scope}] {what}: arm file missing (the arm failed or was not run)")
            continue
        r = compare(str(tb), str(ta), scope)
        res[(arm, ref)] = r
        if r is None:
            L.append(f"  {arm:6s} vs {ref:5s} [{scope}] {what}: no common positions")
            continue
        word = ""
        if noise:
            na, nb = noise.split("|")
            nr = res.get((na, nb))
            if nr is None:
                word = "  -> no noise pair: no verdict"
            else:
                big = r["klsym"] >= 0.01 or abs(r["dppl_pct"]) >= 1.0
                above = r["klsym"] > 3 * nr["klsym"] and abs(r["dppl_pct"]) > 3 * abs(nr["dppl_pct"])
                word = "  -> FLAG (pass size matters)" if big and above else "  -> SMALL (above 3 x noise only)" if above else "  -> within noise"
        L.append(f"  {arm:6s} vs {ref:5s} [{scope:4s}] n={r['n']:6d} dNLL {r['dnll']:+.5f} dPPL {r['dppl_pct']:+.3f}% mean|dlogp| {r['mean_abs_dlp']:.5f} max {r['max_abs_dlp']:.3f} "
                 f"top1 {r['top1']:.2f}% KLsym {r['klsym']:.6f} (max {r['kl_max']:.4f}){word}")
        L.append(f"         {what}")
    L.append("PROPOSED rule: FLAG = (KLsym >= 0.01 or |dPPL| >= 1%) and > 3 x the noise pair. Avalon's bug: PPL +2.3%, KLD 0.296 (1-token passes) vs 0.057.")
    ok = [k for k, v in res.items() if v]
    L.append("CL_PASS pairs=%d flagged=%d" % (len(ok), sum(1 for l in L if "-> FLAG" in l)))
    txt = "\n".join(L) + "\n"
    if outp:
        Path(outp).write_text(txt)
    print(txt)


# ------------------------------------------------------------------ run (box)
def strip_args(args):
    out, i = [], 0
    while i < len(args):
        if args[i] in STRIP:
            i += 2
        else:
            out.append(args[i])
            i += 1
    return out


def plan_arm(cfg0, name):
    """-> (config dict for force_check, list of extra force_check args, path)"""
    p = PROBES[name]
    cfg = json.loads(json.dumps(cfg0))
    extra = []
    if p["path"] == "prompt":
        extra = ["--arg", "--spec %d" % p["spec"]]
    else:
        a = strip_args(cfg["args"]) + ["--spec", str(p["spec"]), "--short-read", str(p["short_read"])]
        if "prefill" in p:
            a += ["--prefill", str(p["prefill"])]
        else:
            a += ["--prefill", "512"]
        cfg["args"] = a
    return cfg, extra, p["path"]


def run(spec_path, set_path, outdir, arms, dry):
    root = Path.cwd()
    sys.path.insert(0, str(root / "tools" / "pancake"))
    import abtest   # noqa: E402  (the dm-policy tree's harness: presets, quiet gate)
    spec = json.load(open(spec_path))
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    base = spec["base"] if os.path.isabs(spec["base"]) else str(root / spec["base"])
    cfg0 = abtest.make_config(base, spec["arms"]["ref"], str(out / "ref.cfg.json"))
    st = json.load(open(set_path))
    n_cont = sum(len(i["cont"]) for i in st["items"])
    n_all = sum(len(i["prompt"]) + len(i["cont"]) for i in st["items"])
    print("set: %d items, %d tokens, %d scored continuation tokens" % (len(st["items"]), n_all, n_cont), flush=True)
    fc = "terminal/tools/force_check.py"
    bad = [a for a in arms if a not in PROBES]
    if bad:
        print("unknown arms", bad)
        return 2
    env = dict(os.environ, LD_LIBRARY_PATH="/opt/rocm/core-10.0/lib", HIP_VISIBLE_DEVICES="0")
    envs = []
    for k, v in (cfg0.get("env") or {}).items():
        envs += ["--env", "%s=%s" % (k, v)]
    done, failed = [], []
    for name in arms:
        cfg, extra, path = plan_arm(cfg0, name)
        cp = out / (name + ".cfg.json")
        json.dump(cfg, open(cp, "w"), indent=1)
        tsv = out / (name + ".tsv")
        cmd = ([] if os.environ.get("CL_NO_CAPPED") else [str(root / "tools/pancake/capped.sh")]) + [abtest.PY, fc, "score", str(cp), set_path, str(tsv), "--path", path, "--topk", str(TOPK)] + envs + extra
        print("arm %s: path %s, args tail %s, extra %s" % (name, path, " ".join(cfg["args"][-8:]), " ".join(extra) or "-"), flush=True)
        if dry:
            print("   would run: " + " ".join(cmd[:8]) + " ...")
            continue
        for f in (tsv, Path(str(tsv) + ".meta.json")):
            if f.exists():
                f.unlink()
        abtest.stop_servers()
        abtest.quiet_gate(0.0, 50.0, [])
        t0 = time.time()
        with open(out / (name + ".score.log"), "w") as lg:
            try:
                r = subprocess.run(cmd, cwd=str(root), env=env, stdout=lg, stderr=subprocess.STDOUT, timeout=int(os.environ.get("CL_ARM_TIMEOUT", "2400")))
                rc = r.returncode
            except subprocess.TimeoutExpired:
                rc = 124
            except OSError as e:   # the arm failed to start: the others go on
                lg.write("cannot start: %s" % e)
                rc = 126
        print("arm %s: rc %d in %.0f s" % (name, rc, time.time() - t0), flush=True)
        (done if rc == 0 else failed).append(name)
    if dry:
        print("dry run: ok")
        return 0
    print("CL_PASS_RUN done=%s failed=%s" % (",".join(done), ",".join(failed)), flush=True)
    return 0 if done else 1


# ------------------------------------------------------------------ selftest (synthetic TSVs)
def selftest():
    import random, tempfile
    rnd = random.Random(7)
    tmp = Path(tempfile.mkdtemp())

    def mk(name, shift, jitter, seed):
        r = random.Random(seed)
        items, lines = [], []
        for n in range(3):
            P, C = 20, 30
            ids = [r.randrange(1000) for _ in range(P + C)]
            first = len(lines)
            for pos in range(0, P + C - 1):
                rr = random.Random(n * 1000 + pos)           # the 'true' distribution of this position, shared by every arm
                tgt = ids[pos + 1]
                base = [-0.5 - 0.3 * k for k in range(TOPK)]
                z = sum(math.exp(x) for x in base)
                lps = [x - math.log(z) - 0.15 for x in base]  # leaves tail mass
                lps = [x + shift * (1 if k % 2 else -1) * 0.5 + r.gauss(0, jitter) for k, x in enumerate(lps)]
                tops = rr.sample(range(1000), TOPK)
                lt = lps[0] if rr.random() < 0.5 else lps[3]
                f = [str(pos), str(tgt), "%.9f" % (lt + shift), str(tops[0]), "%.9f" % lps[0], "0", "nan", "nan"] + ["%d:%.6f" % (tops[k], lps[k]) for k in range(TOPK)]
                lines.append("\t".join(f))
            items.append({"id": "i%d" % n, "kind": "x", "first_line": first, "end_line": len(lines), "prompt_len": P, "ids": ids})
        (tmp / (name + ".tsv")).write_text("\n".join(lines) + "\n")
        json.dump({"items": items}, open(str(tmp / (name + ".tsv")) + ".meta.json", "w"))
    mk("W1", 0.0, 0.0005, 1); mk("W1r", 0.0, 0.0005, 2); mk("W3", 0.0, 0.0005, 3); mk("W8", 0.15, 0.0005, 4)
    mk("Bw1", 0.0, 0.0005, 5); mk("B512", 0.0, 0.0005, 6); mk("B512r", 0.0, 0.0005, 7)
    same = compare(str(tmp / "W1.tsv"), str(tmp / "W1.tsv"), "all")
    assert same["klsym"] == 0.0 and same["dnll"] == 0.0 and same["top1"] == 100.0, same
    r = compare(str(tmp / "W1.tsv"), str(tmp / "W8.tsv"), "all")
    assert r["dppl_pct"] != 0 and r["klsym"] > 0.001, r
    n0 = compare(str(tmp / "W1.tsv"), str(tmp / "W1r.tsv"), "all")
    assert n0["klsym"] < r["klsym"], (n0, r)
    c = compare(str(tmp / "W1.tsv"), str(tmp / "W8.tsv"), "cont")
    assert c["n"] < r["n"], (c["n"], r["n"])
    report(str(tmp), str(tmp / "report.txt"))
    txt = (tmp / "report.txt").read_text()
    assert "W8" in txt and "FLAG" in txt and "within noise" in txt, txt
    a = strip_args(["--pack", "x", "--mtp", "m", "--spec", "4", "--spec-min-p", "0.5", "--prefill", "auto", "--kv", "int8"])
    assert a == ["--pack", "x", "--kv", "int8"], a
    cfg, extra, path = plan_arm({"args": ["--pack", "x", "--mtp", "m", "--spec", "4", "--prefill", "auto"], "env": {}}, "B512")
    assert cfg["args"] == ["--pack", "x", "--spec", "1", "--short-read", "0", "--prefill", "512"] and path == "decode" and extra == [], cfg
    cfg, extra, path = plan_arm({"args": ["--pack", "x", "--mtp", "m"], "env": {}}, "W3")
    assert cfg["args"] == ["--pack", "x", "--mtp", "m"] and extra == ["--arg", "--spec 3"] and path == "prompt"
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run" and len(a) >= 4:
        arms = a[a.index("--arms") + 1].split(",") if "--arms" in a else DEFAULT_ARMS
        sys.exit(run(a[1], a[2], a[3], arms, "--dry-run" in a))
    elif a and a[0] == "report" and len(a) >= 2:
        report(a[1], a[2] if len(a) > 2 else None)
    elif a and a[0] == "selftest":
        selftest()
    else:
        sys.exit(__doc__)
