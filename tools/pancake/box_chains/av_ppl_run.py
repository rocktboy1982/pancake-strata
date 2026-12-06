#!/usr/bin/env python3
"""av_ppl_run.py - the perplexity gate driver (A-N).  Prepared 2026-12-03 on the PC, NOT RUN on the box (no engine here).  Runs ON THE BOX from the repo tree p24wt.

  python3 tools/pancake/box_chains/av_ppl_run.py --spec bench/specs/1410-av-ppl-gate.json --corpora DIR --out DIR [--mode packs|arms|all] [--dry-run]

mode packs: iq3s-ref, iq3s-ref-b (noise floor), iq2xs-ref, q20-ref        -> the cross-pack PPL table (8 x 4096 per corpus)
mode arms : iq3s-ts7, iq3s-ts6, iq3s-ts5 (STRATA_ROUTE_TAIL_SKIP), iq3s-ecap -> deltas against iq3s-ref (ppl_gate_av.py compare, limit 1.0 %)
Needs DIR/{en,fr,code}/ text files outside the repo, one tokenizer shared by the three packs (the vocab.json sha256 is checked), force_check.py score --path prompt
(STRATA_LOGPOS through the verify windows).  --dry-run builds nothing and starts no engine: it prints every command and the time estimate.
"""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "tools" / "pancake"
PACKS = ["iq3s-ref", "iq3s-ref-b", "iq2xs-ref", "q20-ref"]
ARMS = ["iq3s-ts7", "iq3s-ts6", "iq3s-ts5", "iq3s-ecap"]
# time model (ESTIMATE, labelled so in the report): engine start + warm ~11 min (qg_iq3s.sh's own figure per start), scoring 24 x 4096 positions through windows of 8 rows at ~35 ms
# (decode window ms of the engine log 2026-12-03) = ~7 min; real prefill-through-windows speed is UNMEASURED
MIN_START, MIN_SCORE = 11, 7


def render(text):
    sys.path.insert(0, str(TOOLS))
    import abtest
    return abtest.render_preset(text)


def sh(cmd, env=None, dry=False):
    print("+ " + " ".join(cmd), flush=True)
    if dry:
        return 0
    return subprocess.run(cmd, cwd=ROOT, env=env).returncode


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True); ap.add_argument("--corpora", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["packs", "arms", "all"], default="all")
    ap.add_argument("--windows", type=int, default=8); ap.add_argument("--len", type=int, default=4096)
    ap.add_argument("--python", default=sys.executable); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    spec = json.load(open(a.spec))
    out = Path(a.out)
    names = (PACKS if a.mode in ("packs", "all") else []) + (ARMS if a.mode in ("arms", "all") else [])
    missing = [n for n in names if n not in spec["arms"]]
    if missing:
        raise SystemExit("spec has no arm " + ",".join(missing))
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    base = str(ROOT / spec["base"]) if not os.path.isabs(spec["base"]) else spec["base"]

    # tokenizer: the three packs must tokenize identically (the same token windows are scored on every pack)
    tok_dirs = {}
    for n in names:
        t = (spec["arms"][n].get("config") or {}).get("tokenizer")
        tok_dirs[n] = t
    first_tok = next((t for t in tok_dirs.values() if t), None)
    if first_tok is None:
        raise SystemExit("no arm names a tokenizer (config.tokenizer): set it on iq3s-ref")
    if not a.dry_run:
        first_tok = render(first_tok)
        sig = {}
        for n, t in tok_dirs.items():
            d = render(t) if t else first_tok
            sig[n] = hashlib.sha256((Path(d) / "vocab.json").read_bytes()).hexdigest()
        if len(set(sig.values())) != 1:
            raise SystemExit("the packs' tokenizers differ (vocab.json sha256): one token set cannot be scored on all: " + json.dumps(sig))
    setp = str(out / "ppl-set.json")
    if sh([a.python, str(TOOLS / "ppl_gate_av.py"), "corpus", "--tokenizer", first_tok, "--corpus-dir", a.corpora, "--out", setp,
           "--windows", str(a.windows), "--len", str(a.len)], dry=a.dry_run):
        raise SystemExit("corpus build failed")
    tsv = {}
    for n in names:
        cfgp = str(out / (n + ".json"))
        tsvp = str(out / (n + ".tsv"))
        if a.dry_run:
            print("  make_config(%s, arm %s) -> %s" % (spec["base"], n, cfgp))
            env_args = []
            for k, v in (spec["arms"][n].get("env") or {}).items():
                env_args += ["--env", "%s=%s" % (k, v)]
        else:
            sys.path.insert(0, str(TOOLS))
            import abtest
            abtest.make_config(base, spec["arms"][n], cfgp)
            cfg = json.load(open(cfgp))
            env_args = []
            for k, v in (cfg.get("env") or {}).items():
                env_args += ["--env", "%s=%s" % (k, v)]
        # the same wrapper the quality gate uses (memory scope cap, env stripped by force_check itself)
        sys.path.insert(0, str(TOOLS))
        import rocm_root
        rc = sh([str(TOOLS / "capped.sh"), a.python, str(ROOT / "terminal" / "tools" / "force_check.py"), "score", cfgp, setp, tsvp, "--path", "prompt"] + env_args,
                env=dict(os.environ, LD_LIBRARY_PATH=(rocm_root.resolve() if a.dry_run else rocm_root.resolve_checked()) + "/lib", HIP_VISIBLE_DEVICES="0"), dry=a.dry_run)
        if rc != 0:
            print("%s: scoring FAILED rc=%d" % (n, rc), flush=True)
            continue
        tsv[n] = tsvp
        sh([a.python, str(TOOLS / "ppl_gate_av.py"), "ppl", tsvp, "--json", str(out / (n + ".ppl.json"))], dry=a.dry_run)
    est = len(names) * (MIN_START + MIN_SCORE)
    print("ESTIMATE: %d engine starts x (%d min start + %d min scoring) = %d min (%.1f h); not measured" % (len(names), MIN_START, MIN_SCORE, est, est / 60.0))
    if a.dry_run:
        return 0
    rc_all = 0
    refs = [tsv[n] for n in ("iq3s-ref", "iq3s-ref-b") if n in tsv]
    for n in ARMS:
        if n in tsv and refs:
            r = sh([a.python, str(TOOLS / "ppl_gate_av.py"), "compare", "--ref"] + refs + ["--cand", tsv[n], "--json", str(out / (n + ".compare.json"))])
            print("%s: compare rc=%d (0 pass, 1 reject, 2 inconclusive)" % (n, r), flush=True)
            rc_all = max(rc_all, r)
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
