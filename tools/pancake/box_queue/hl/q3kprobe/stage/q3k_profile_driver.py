#!/usr/bin/env python3
"""q3k_profile_driver.py - the load of the Q3_K census stage (q3kcensus.sh) under rocprofv3.  COPY of tools/pancake/box_chains/profile_driver_stack.py (the driver of the
successful stage gpuprof2) adapted: the preset is a RESOLVED json (q3kcensus/cfg.json: exe, args, env, cwd of the Q2_0 q20-ref preset), the arm's env comes from --env K=V
(repeatable; the driver strips every parent STRATA_ variable first, so the arm env MUST come through here), and the phases are the SHORT decode case (the census wants the decode
window): one 8-token warm-up (traced, not a phase), then  prefill_short = a ~200-token prompt up to its first token,  decode_short = first token .. DONE (--decode tokens).
--mid N (> 0) adds prefill32k / decode32k with an N-token prompt (default 0 = off).  Same stdin protocol (GEN / READY / T / DONE / QUIT); the engine exits by itself so
rocprofv3 flushes its CSV.  Helpers (learn_profile_driver, profile_driver, strata_tokenizer) are imported from --repo (the q20wt worktree: tools/pancake/box_chains, terminal/tools).

    rocprofv3 --kernel-trace --stats --output-format csv -d OUT -o prof -- python3 q3k_profile_driver.py --repo REPO --preset cfg.json --exe EXE --env STRATA_RDNA_Q3K=exact --phases-out OUT/phases.json
--dry-run builds the engine command and the prompts (reads the tokenizer from the GGUF header) and exits: no engine, no GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True, help="checkout whose tools/pancake/box_chains and terminal/tools hold the helper modules (the q20wt worktree)")
    ap.add_argument("--preset", required=True, help="resolved preset json (exe, args, env, cwd)")
    ap.add_argument("--exe", required=True)
    ap.add_argument("--rocm", default=os.environ.get("ROCM", "/opt/rocm/core-10.0"))
    ap.add_argument("--phases-out", required=True)
    ap.add_argument("--env", action="append", default=[], help="K=V engine env of the arm (repeatable)")
    ap.add_argument("--drop-env", action="append", default=None, help="preset env keys to drop (default: STRATA_DECODE_TIMING, a diagnostic that adds syncs)")
    ap.add_argument("--short", type=int, default=200)
    ap.add_argument("--mid", type=int, default=0)
    ap.add_argument("--decode", type=int, default=192)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo / "tools" / "pancake" / "box_chains"))
    sys.path.insert(0, str(repo / "terminal" / "tools"))
    import learn_profile_driver as L  # noqa: E402
    import profile_driver as P  # noqa: E402  (corpus_ids)
    cfg = json.loads(L.render(Path(a.preset).read_text(encoding="utf-8"), repo))
    args = list(cfg["args"])
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("STRATA_"):
            env.pop(k)
    penv = {k: L.render(str(v), repo) for k, v in (cfg.get("env") or {}).items()}
    for k in (a.drop_env if a.drop_env is not None else ["STRATA_DECODE_TIMING"]):
        penv.pop(k, None)
    env.update(penv)
    for kv in a.env:
        k, _, v = kv.partition("=")
        if not k.startswith("STRATA_") or not _:
            raise SystemExit("--env needs STRATA_NAME=value, got %r" % kv)
        env[k] = v
    env["LD_LIBRARY_PATH"] = a.rocm + "/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["HIP_VISIBLE_DEVICES"] = "0"
    print("ENV:", {k: v for k, v in env.items() if k.startswith("STRATA_")}, flush=True)
    print("ENGINE COMMAND:", a.exe, "--serve", " ".join(args), flush=True)
    import strata_tokenizer as ST
    tok = ST.Tokenizer.from_gguf(L.arg_value(args, "--native"))
    pw, ps = P.corpus_ids(tok, repo, 64, 4), P.corpus_ids(tok, repo, a.short, 3)
    pm = P.corpus_ids(tok, repo, a.mid, 2) if a.mid > 0 else None
    print("PROMPTS: warmup %d, short %d, mid %s tokens" % (len(pw), len(ps), len(pm) if pm else "off"), flush=True)
    if a.dry_run:
        print("DRY RUN ok: no engine started", flush=True)
        return 0
    out = Path(a.phases_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    eng = L.Engine(a.exe, args, env, cfg.get("cwd"), str(out) + ".engine.log")
    if not eng.ready():
        print("ERROR the engine ended before READY", flush=True)
        eng.quit(30)
        return 2
    print("READY", flush=True)
    phases = []

    def timed(ids, n):
        eng.p.stdin.write("GEN %d %s\n" % (n, ",".join(map(str, ids))))
        eng.p.stdin.flush()
        t0, t1, got = time.monotonic_ns(), None, 0
        for line in eng.p.stdout:
            if line.startswith("T "):
                got += 1
                if t1 is None:
                    t1 = time.monotonic_ns()
            elif line.startswith("DONE"):
                return t0, t1 or time.monotonic_ns(), time.monotonic_ns(), got
            elif line.startswith("ERR"):
                raise SystemExit("engine: " + line.strip())
        raise SystemExit("the engine closed its output")

    timed(pw, 8)   # warm-up: lazy init, first-use kernels; traced but not a phase
    s, f, d, g = timed(ps, a.decode)
    phases += [{"name": "prefill_short", "start_ns": s, "end_ns": f}, {"name": "decode_short", "start_ns": f, "end_ns": d, "tokens": g}]
    print("short: prefill %.2f s, decode %.2f s (%d tokens)" % ((f - s) / 1e9, (d - f) / 1e9, g), flush=True)
    if pm:
        s, f, d, g = timed(pm, a.decode)
        phases += [{"name": "prefill32k", "start_ns": s, "end_ns": f}, {"name": "decode32k", "start_ns": f, "end_ns": d, "tokens": g}]
        print("mid: prefill %.2f s, decode %.2f s (%d tokens)" % ((f - s) / 1e9, (d - f) / 1e9, g), flush=True)
    rc = eng.quit()
    out.write_text(json.dumps({"clock": "CLOCK_MONOTONIC ns", "env": a.env, "phases": phases, "engine_rc": rc}, indent=1))
    print("PHASES written to %s (engine rc %s)" % (out, rc), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
