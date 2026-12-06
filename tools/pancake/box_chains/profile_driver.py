#!/usr/bin/env python3
"""profile_driver.py - the load the clean-exit profile stage runs under rocprofv3 (gpu-profile-cleanexit.v1.sh).

Starts ONE engine in `--serve` mode (the GEN / READY / T / DONE / QUIT stdin protocol of terminal/tools/force_check.py), sends one cold ~64K-token prompt
(1 new token), one cold ~32K-token prompt with 128 new tokens, then QUIT so the engine exits by itself (the rocprofv3 CSV is written at the engine's own
exit; the harness kills engines by signal and that is why the earlier trace produced no CSV).  The two prompts are unique texts of this repository's own
source files (plus a unique first line), so nothing is cached.  Phases are timed on CLOCK_MONOTONIC (the clock rocprofv3 stamps kernels with):

    prefill64k  = request 1 sent .. its first token          (a cold 64K read)
    prefill32k  = request 2 sent .. its first token          (a cold 32K read)
    decode32k   = first token of request 2 .. its DONE line  (128 tokens at 32K context)

phases.json (next to --phases-out) is read by analyze_kernel_trace.py.  Run it under rocprofv3, never by hand without a purpose:
    rocprofv3 --kernel-trace --stats --output-format csv -d OUTDIR -o prof -- python3 profile_driver.py --exe .../strata --phases-out OUTDIR/phases.json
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "terminal" / "tools"))
import learn_profile_driver as L  # noqa: E402  (Engine, render, arg_value: the same stdin protocol)

CORPUS = ["terminal/serve/server.py", "tools/pancake/abtest.py", "engine/src/program/generate.cpp", "engine/src/prefill/prefill.cpp",
          "engine/src/core/expert_source.cpp", "engine/src/core/verify.cpp", "MOD_PLAN.md", "TEST_LEDGER.md", "LEADS.md"]


def corpus_ids(tok, repo, n_tokens, salt):
    """About n_tokens ids of repository text, different per salt (starts at another file and another line)."""
    ids = tok.encode("Run %d. Read the following source files and answer with one word.\n\n" % salt)
    k = salt
    while len(ids) < n_tokens:
        src = repo / CORPUS[k % len(CORPUS)]
        k += 1
        lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
        start = (salt * 977) % max(1, len(lines) // 2)
        ids += tok.encode("\n".join(lines[start:start + 400]) + "\n\n")
    return ids[:n_tokens]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default=str(REPO / "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json"))
    ap.add_argument("--exe", required=True)
    ap.add_argument("--rocm", default=os.environ.get("ROCM") or L.rocm_root.resolve())
    ap.add_argument("--phases-out", required=True)
    ap.add_argument("--long", type=int, default=65000)
    ap.add_argument("--mid", type=int, default=32000)
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(L.render(Path(a.preset).read_text(encoding="utf-8"), REPO))
    args = list(cfg["args"])
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("STRATA_"):
            env.pop(k)
    env.update({k: L.render(str(v), REPO) for k, v in (cfg.get("env") or {}).items()})
    env["LD_LIBRARY_PATH"] = a.rocm + "/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["HIP_VISIBLE_DEVICES"] = "0"
    print("ENGINE COMMAND:", a.exe, "--serve", " ".join(args), flush=True)
    import strata_tokenizer as ST
    tok = ST.Tokenizer.from_gguf(L.arg_value(args, "--native"))
    p1, p2 = corpus_ids(tok, REPO, a.long, 1), corpus_ids(tok, REPO, a.mid, 2)
    print("PROMPTS: %d and %d tokens" % (len(p1), len(p2)), flush=True)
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
        """(t_send, t_first_token, t_done) on CLOCK_MONOTONIC ns"""
        eng.p.stdin.write("GEN %d %s\n" % (n, ",".join(map(str, ids))))
        eng.p.stdin.flush()
        t0, t1 = time.monotonic_ns(), None
        for line in eng.p.stdout:
            if line.startswith("T ") and t1 is None:
                t1 = time.monotonic_ns()
            elif line.startswith("DONE"):
                return t0, t1 or time.monotonic_ns(), time.monotonic_ns()
            elif line.startswith("ERR"):
                raise SystemExit("engine: " + line.strip())
        raise SystemExit("the engine closed its output")

    s, f, d = timed(p1, 1)
    phases.append({"name": "prefill64k", "start_ns": s, "end_ns": f})
    print("prefill64k %.2f s" % ((f - s) / 1e9), flush=True)
    s, f, d = timed(p2, a.decode)
    phases.append({"name": "prefill32k", "start_ns": s, "end_ns": f})
    phases.append({"name": "decode32k", "start_ns": f, "end_ns": d})
    print("prefill32k %.2f s, decode32k %.2f s (%d tokens)" % ((f - s) / 1e9, (d - f) / 1e9, a.decode), flush=True)
    rc = eng.quit()      # QUIT on stdin: the engine leaves by itself, rocprofv3 flushes its CSV
    out.write_text(json.dumps({"clock": "CLOCK_MONOTONIC ns", "phases": phases, "engine_rc": rc}, indent=1))
    print("PHASES written to %s (engine rc %s)" % (out, rc), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
