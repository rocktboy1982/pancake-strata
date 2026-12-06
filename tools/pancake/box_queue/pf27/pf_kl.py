#!/usr/bin/env python3
"""pf_kl.py - teacher-forced KL / top-1 probe of a PREFILL arm against the default prefill, on the q36 engine (Qwen3.6, Ornith).

WHY: STRATA_Q36_PF_GROUPED / STRATA_Q36_REQUANT_DOWN / the FA stack (STRATA_Q36_ATT_GROUPED + FA + FA_HEAVY_FIRST) change how the PROMPT is computed
(GPU grouped / int8 kernels instead of the 16-thread CPU pool on Ornith; FP16 flash attention): the generated text differs from the default (screen spec 1912,
pf27tim).  This probe answers one question with raw numbers: how far does the output distribution move?  Mechanism = the one-shot mode of the engine
(--tokens IDS --force IDS --dump-full-logits FILE), the same mechanism as the KV-width probe (q36kv_gate.py --mode kl, stage gp-kvl-orn): the prompt is
read with the arm's prefill (the arm is chosen by ENV at engine start), then the SAME 64 default-run tokens are forced; step 0 of the dump is the logit row
at the last prompt position (pure prefill effect), steps 1..64 add the effect of the arm's KV / GDN state on the decode.  Nothing of q36kv_gate is recoded:
its prompt builder, haystack, KL and 'gen:' parser are imported from --q36kv-dir (the box directory q36kv/).

ARMS (name -> env, proof regexes; the first arm is the reference).  The reference is run TWICE (def, def-b): the repeat of the default is the floor.
  orn : def, def-b, pfg (PF_GROUPED), rq (REQUANT_DOWN: weights exact, route changed), rq-fa (REQUANT_DOWN + the FA stack)
  q36 : def, def-b, fa (the FA stack)
The FA stack is WITHOUT FA_FAST / FA_LAZY (pf27fa: below the 3% kill line).

RAW NUMBERS ONLY (owner decision 2026-12-05: thresholds unvalidated, no PASS / FAIL labels): per (length, arm) mean / median / p99 / max KL(def || arm) in nats, top-1 agreement, step-0
KL and top-1, the arm's prompt tok/s, the resident expert count N, the proof counts.  An arm whose proof regex counts 0 is INERT (it did not act: its row is NOT a result), an arm
that shows a proof line of another arm is CONTAMINATED: both exit 7 AFTER every row was written (the data stays).

    python pf_kl.py --model orn|q36 --gguf FILE --corpus DIR --tools-dir DIR --q36kv-dir DIR --out DIR --name NAME [--exe EXE] [--lens 4096,16000] [--steps 64] [--arms def,pfg]
                    [--expert-vram GIB]   (default: not passed: the engine sizes the resident set itself, as the harness runs did; N is printed per arm)
Engine binary: --exe or env Q36KV_EXE.  Env of the run is the caller's with every STRATA_Q36_* removed, then the arm's.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

LAYOUT = r"strata-q36: .*tensors \(layout checked\), [0-9.]+ GiB on the GPU"
RES = r"strata-q36: hybrid experts: [0-9]+ of 256 per layer in VRAM"
NATIVE = r"strata-q36: prompt experts on the native grouped kernels"
# the engine prints its REQUANT_DOWN line only when LAYER 0's down tensor is rewritten: on Ornith layer 0 has a Q6_K down, so that line NEVER appears
# (spec 1912's regex for it was wrong).  Proof of REQUANT on Ornith = all 41 layers on the int8 prompt kernels + the route census line.
INT8ALL = r"strata-q36: prompt experts: 0 of 41 layers on the fused int8 kernels, 41 on our int8 kernels, 0 on MMQ \(int8\)"
INT8PFG = r"strata-q36: prompt experts: 0 of 41 layers on the fused int8 kernels, 21 on our int8 kernels, 20 on MMQ \(int8\)"
PFG = r"strata-q36: STRATA_Q36_PF_GROUPED=1: [0-9]+ of [0-9]+ layers have no faster prompt route"
CENSUS = r"strata-q36: prompt route census: 0 of 41 layers have no route faster than the grouped kernels \(n_grouped\); the prompt path is on"
FA = r"strata-q36: STRATA_Q36_FA=1: prompt attention on the WMMA flash kernel \(FP16-level lossy\)"
HEAVY = r"strata-q36: STRATA_Q36_FA_HEAVY_FIRST=1: the flash attention's blocks start longest first"
PROMPT = r"strata-q36: prompt [0-9]+ tokens in [0-9.]+ ms"
TABLE = r"prefill gemm: hipBLASLt tuning enabled \(73 rows, gfx1100, version 100500\)"
FA_ENV = {"STRATA_Q36_ATT_GROUPED": "1", "STRATA_Q36_FA": "1", "STRATA_Q36_FA_HEAVY_FIRST": "1"}
# every pattern that belongs to ONE switch: the default arms must show none of them
SWITCH_LINES = [PFG, FA, HEAVY, CENSUS, NATIVE]

ARMSETS = {
    "orn": [
        ("def", {}, [LAYOUT, NATIVE, RES, PROMPT, TABLE]),
        ("def-b", {}, [LAYOUT, NATIVE, RES, PROMPT, TABLE]),
        ("pfg", {"STRATA_Q36_PF_GROUPED": "1"}, [LAYOUT, PFG, INT8PFG, RES, PROMPT, TABLE]),
        ("rq", {"STRATA_Q36_REQUANT_DOWN": "1"}, [LAYOUT, INT8ALL, CENSUS, RES, PROMPT, TABLE]),
        ("rq-fa", dict(FA_ENV, STRATA_Q36_REQUANT_DOWN="1"), [LAYOUT, INT8ALL, CENSUS, FA, HEAVY, RES, PROMPT, TABLE]),
    ],
    "q36": [
        ("def", {}, [LAYOUT, RES, PROMPT, TABLE]),
        ("def-b", {}, [LAYOUT, RES, PROMPT, TABLE]),
        ("fa", dict(FA_ENV), [LAYOUT, FA, HEAVY, RES, PROMPT, TABLE]),
    ],
}
ARG_MAX_CHARS = 120000


def arm_env(base_env, extra):
    """The environment of one run: the caller's without any STRATA_Q36_* key, then the arm's."""
    e = {k: v for k, v in base_env.items() if not k.startswith("STRATA_Q36_")}
    e.update(extra)
    return e


def count_proof(text, patterns):
    lines = text.splitlines()
    return {p: sum(1 for ln in lines if re.search(p, ln)) for p in patterns}


def contaminated(text, arm_patterns):
    """Switch lines present in the log although they are not among the arm's own proof patterns."""
    own = set(arm_patterns)
    lines = text.splitlines()
    return [p for p in SWITCH_LINES if p not in own and any(re.search(p, ln) for ln in lines)]


def parse_prompt_rate(text):
    m = None
    for m in re.finditer(r"strata-q36: prompt ([0-9]+) tokens in ([0-9.]+) ms \(([0-9.]+) tok/s\)", text):
        pass
    return None if m is None else {"tokens": int(m.group(1)), "ms": float(m.group(2)), "tok_s": float(m.group(3))}


def parse_resident(text):
    m = re.search(r"hybrid experts: ([0-9]+) of ([0-9]+) per layer in VRAM \(([0-9.]+) GiB\)", text)
    return None if m is None else {"n": int(m.group(1)), "of": int(m.group(2)), "gib": float(m.group(3))}


def summarize_kl(kl, t1):
    import numpy as np
    return {"mean_kl": float(kl.mean()), "median_kl": float(np.median(kl)), "p99_kl": float(np.percentile(kl, 99)), "max_kl": float(kl.max()),
            "top1": float(t1.mean()), "step0_kl": float(kl[0]), "step0_top1": bool(t1[0]), "steps": int(len(kl))}


def run_engine(exe, gguf, ids, force, n, dump, ctx, extra_args, env, log):
    """One one-shot engine run.  Returns (gen ids, full stderr text).  The FULL stderr goes to `log` (the stage's engine-log proof scans it)."""
    cmd = [exe, "--native", gguf, "--max-context", str(ctx), "--kv", "fp32", *extra_args,
           "--tokens", ",".join(map(str, ids)), "--n", str(n), "--dump-full-logits", str(dump)]
    if force:
        cmd += ["--force", ",".join(map(str, force))]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env)
    Path(log).write_text(r.stdout[-2000:] + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"one-shot engine failed (rc {r.returncode}) after {time.time() - t0:.0f} s, see {log}")
    gen = None
    for line in r.stdout.splitlines():
        if line.startswith("gen:"):
            gen = [int(x) for x in line.split(":", 1)[1].split()]
    if gen is None:
        raise RuntimeError(f"no 'gen:' line in the engine output, see {log}")
    return gen, r.stderr


def run_probe(a, tok, files, G, env0, say=print):
    import numpy as np
    arms = ARMSETS[a.model]
    if getattr(a, "arms", ""):          # --arms def,pfg,...: a subset (the reference 'def' stays first); the one-run comparison stage runs def + the candidates only
        want = [x for x in a.arms.split(",") if x]
        unknown = [x for x in want if x not in [y[0] for y in arms]]
        if unknown or "def" not in want:
            raise SystemExit(f"--arms {a.arms}: unknown arm(s) {unknown} or no 'def' (the reference); arms of {a.model}: {[y[0] for y in arms]}")
        arms = [x for x in arms if x[0] in want]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    extra_args = ["--expert-vram", str(a.expert_vram)] if a.expert_vram else []
    res = {"model": a.model, "arms": [x[0] for x in arms], "lens": {}, "problems": []}
    for n in [int(x) for x in a.lens.split(",") if x]:
        ids = G.make_prompt(tok, G.haystack_ids(tok, files, n), f"pfkl-{n}", None, G.SUMMARY_ASK)
        while len(",".join(map(str, ids))) > ARG_MAX_CHARS:
            n = int(n * 0.93)
            ids = G.make_prompt(tok, G.haystack_ids(tok, files, n), f"pfkl-{n}", None, G.SUMMARY_ASK)
        ctx = len(ids) + a.steps + 256
        row = {"prompt_tokens": len(ids), "steps": a.steps + 1, "arms": {}}
        P = None
        force = []
        for name, aenv, proofs in arms:
            dump = out / f"kl{n}.{name}.full"
            log = out / f"kl{n}.{name}.log"
            say(f"[pf_kl] len {n} arm {name}: start {time.strftime('%H:%M:%S')}")
            try:
                gen, err = run_engine(a.exe, a.gguf, ids, force, a.steps + 1, dump, ctx, extra_args, arm_env(env0, aenv), log)
            except Exception as ex:  # noqa: BLE001  one failed run must not drop the rows already measured
                row["arms"][name] = {"error": str(ex)}
                res["problems"].append(f"{n}:{name}: {ex}")
                say(f"[pf_kl] len {n} arm {name}: FAILED {ex}")
                if name == arms[0][0]:
                    break          # no reference = no row for this length
                continue
            if name == arms[0][0]:
                force = gen[:a.steps]
                P = np.fromfile(dump, dtype=np.float32).reshape(len(force) + 1, -1)
                entry = {"reference": True}
            else:
                Q = np.fromfile(dump, dtype=np.float32).reshape(len(force) + 1, -1)
                kl, t1 = G.kl_rows(P, Q)
                entry = summarize_kl(kl, t1)
            counts = count_proof(err, proofs)
            entry["proof_counts"] = {p: c for p, c in counts.items()}
            entry["inert"] = [p for p, c in counts.items() if c == 0]
            entry["contaminated_by"] = contaminated(err, proofs)
            entry["prompt"] = parse_prompt_rate(err)
            entry["resident"] = parse_resident(err)
            row["arms"][name] = entry
            if entry["inert"]:
                res["problems"].append(f"{n}:{name}: INERT (proof regex count 0: {entry['inert']})")
            if entry["contaminated_by"]:
                res["problems"].append(f"{n}:{name}: CONTAMINATED (lines of another switch: {entry['contaminated_by']})")
            dump.unlink(missing_ok=True)
            e = row["arms"][name]
            if not e.get("reference"):
                say(f"[pf_kl] len {n} {name}: mean KL {e['mean_kl']:.6f} top-1 {e['top1']:.4f} step0 KL {e['step0_kl']:.6f} prompt "
                    f"{(e['prompt'] or {}).get('tok_s')} tok/s N={(e['resident'] or {}).get('n')}")
        res["lens"][str(n)] = row
    return res


def render(res):
    lines = ["pf_kl RAW NUMBERS (no verdict labels: thresholds unvalidated, owner decision); KL(def || arm) in nats, teacher-forced on the default run's tokens"]
    for n, row in res["lens"].items():
        lines.append(f"== prompt {row['prompt_tokens']} tokens, {row['steps']} steps")
        lines.append(f"{'arm':8s} {'mean_kl':>10s} {'median':>10s} {'p99':>10s} {'max':>10s} {'top1':>7s} {'step0_kl':>10s} {'s0top1':>6s} {'prompt tok/s':>12s} {'N/256':>6s} proof")
        for name, e in row["arms"].items():
            if "error" in e:
                lines.append(f"{name:8s} ERROR {e['error']}")
                continue
            pr = (e.get("prompt") or {}).get("tok_s")
            rs = (e.get("resident") or {}).get("n")
            flag = ("INERT " if e["inert"] else "") + ("CONTAMINATED" if e["contaminated_by"] else "")
            if e.get("reference"):
                lines.append(f"{name:8s} {'(reference)':>10s} {'':>10s} {'':>10s} {'':>10s} {'':>7s} {'':>10s} {'':>6s} {pr!s:>12s} {rs!s:>6s} {flag or 'ok'}")
            else:
                lines.append(f"{name:8s} {e['mean_kl']:10.6f} {e['median_kl']:10.6f} {e['p99_kl']:10.6f} {e['max_kl']:10.6f} {e['top1']:7.4f} "
                             f"{e['step0_kl']:10.6f} {int(e['step0_top1']):6d} {pr!s:>12s} {rs!s:>6s} {flag or 'ok'}")
    if res["problems"]:
        lines.append("PROBLEMS: " + "; ".join(res["problems"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(ARMSETS), required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tools-dir", required=True, help="terminal/tools of a worktree (q36_harness, strata_tokenizer)")
    ap.add_argument("--q36kv-dir", required=True, help="the directory holding q36kv_gate.py (the box's q36kv/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="pfkl")
    ap.add_argument("--exe", default=os.environ.get("Q36KV_EXE", ""))
    ap.add_argument("--lens", default="4096,16000")
    ap.add_argument("--arms", default="", help="comma list of arms to run (must include def); default: all arms of the model")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--expert-vram", type=float, default=0.0, help="GiB; 0 = not passed (engine auto-size)")
    a = ap.parse_args(argv)
    if not a.exe:
        raise SystemExit("--exe or Q36KV_EXE is required")
    sys.path.insert(0, a.q36kv_dir)
    import q36kv_gate as G  # noqa: PLC0415
    _eng, Tokenizer = G.import_engine(a.tools_dir)
    tok = Tokenizer.from_gguf(a.gguf)
    files = sorted(p for p in Path(a.corpus).rglob("*") if p.suffix in (".cpp", ".hpp", ".py", ".cu", ".h") and "test" not in p.name)
    if not files:
        raise SystemExit(f"no corpus files under {a.corpus}")
    t0 = time.time()
    res = run_probe(a, tok, files, G, dict(os.environ))
    res["wall_s"] = round(time.time() - t0, 1)
    res["args"] = vars(a)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.name}.kl.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    txt = render(res)
    (Path(a.out) / f"{a.name}.kl.txt").write_text(txt + "\n", encoding="utf-8")
    print("== summary ==")
    print(txt)
    return 7 if res["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
