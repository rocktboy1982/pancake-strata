#!/usr/bin/env python3
"""profile_driver_stack.py - COPY of tools/pancake/box_chains/profile_driver.py adapted for stage gpuprof2 (architecture review 2026-12-02).
Changes against the original (the original is untouched):
  1. --stack: the STACK config (spec 1022 plus-all) is applied on top of the stock preset: env STRATA_VERIFY_ECAP=0, STRATA_VERIFY_ECAP_MIN_ROWS=5,
     STRATA_ADAPT_SWAPS_AUTO=1, STRATA_PROMPT_TAIL=1, STRATA_PROMPT_TAIL_W=64, STRATA_ADAPT_KMISS=2,4, STRATA_DF2_GEMM_NCOLS=1 and args --adapt-every 1 --adapt-swaps 32.
     Without --stack it is the stock preset (control run).
  2. Phases are DECODE phases: one 1-token warm-up request (not a phase), then
       prefill_short = a ~200-token prompt up to its first token, decode_short = first token .. DONE (--decode tokens),
       prefill32k    = a cold ~32K prompt up to its first token,   decode32k   = first token .. DONE (--decode tokens at 32K context).
     (the 64K prefill of the original is dropped: this stage is about decode windows.)
  3. REPO is two levels deeper (this file lives in bench/results/2026-12-02-arch/), the helper modules are imported from tools/pancake/box_chains.
Same stdin protocol (GEN / READY / T / DONE / QUIT); the engine exits by itself so rocprofv3 writes its CSV.  Run under rocprofv3 by gpuprof2.v1.sh.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO / "tools" / "pancake" / "box_chains"))
sys.path.insert(0, str(REPO / "terminal" / "tools"))
import learn_profile_driver as L  # noqa: E402
import profile_driver as P  # noqa: E402  (corpus_ids)

STACK_ENV = {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5", "STRATA_ADAPT_SWAPS_AUTO": "1", "STRATA_PROMPT_TAIL": "1",
             "STRATA_PROMPT_TAIL_W": "64", "STRATA_ADAPT_KMISS": "2,4", "STRATA_DF2_GEMM_NCOLS": "1"}
STACK_ARGS = ["--adapt-every", "1", "--adapt-swaps", "32"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default=str(REPO / "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json"))
    ap.add_argument("--exe", required=True)
    ap.add_argument("--rocm", default=os.environ.get("ROCM", "/opt/rocm/core-10.0"))
    ap.add_argument("--phases-out", required=True)
    ap.add_argument("--stack", action="store_true", help="apply the plus-all stack env and args")
    ap.add_argument("--mid", type=int, default=32000)
    ap.add_argument("--short", type=int, default=200)
    ap.add_argument("--decode", type=int, default=192)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(L.render(Path(a.preset).read_text(encoding="utf-8"), REPO))
    args = list(cfg["args"])
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("STRATA_"):
            env.pop(k)
    env.update({k: L.render(str(v), REPO) for k, v in (cfg.get("env") or {}).items()})
    if a.stack:
        env.update(STACK_ENV)
        for flag in ("--adapt-every", "--adapt-swaps"):
            if flag in args:
                i = args.index(flag)
                del args[i:i + 2]
        args += STACK_ARGS
    env["LD_LIBRARY_PATH"] = a.rocm + "/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["HIP_VISIBLE_DEVICES"] = "0"
    print("STACK:", a.stack, "ENV:", {k: v for k, v in env.items() if k.startswith("STRATA_")}, flush=True)
    print("ENGINE COMMAND:", a.exe, "--serve", " ".join(args), flush=True)
    import strata_tokenizer as ST
    tok = ST.Tokenizer.from_gguf(L.arg_value(args, "--native"))
    pw, ps, pm = P.corpus_ids(tok, REPO, 64, 4), P.corpus_ids(tok, REPO, a.short, 3), P.corpus_ids(tok, REPO, a.mid, 2)
    print("PROMPTS: warmup %d, short %d, mid %d tokens" % (len(pw), len(ps), len(pm)), flush=True)
    if a.dry_run:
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
    s, f, d, g = timed(pm, a.decode)
    phases += [{"name": "prefill32k", "start_ns": s, "end_ns": f}, {"name": "decode32k", "start_ns": f, "end_ns": d, "tokens": g}]
    print("32k: prefill %.2f s, decode %.2f s (%d tokens)" % ((f - s) / 1e9, (d - f) / 1e9, g), flush=True)
    rc = eng.quit()
    out.write_text(json.dumps({"clock": "CLOCK_MONOTONIC ns", "stack": a.stack, "phases": phases, "engine_rc": rc}, indent=1))
    print("PHASES written to %s (engine rc %s)" % (out, rc), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
