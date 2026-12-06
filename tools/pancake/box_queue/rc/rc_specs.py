#!/usr/bin/env python3
"""rc_specs.py - writes the abtest spec of the release-candidate verification.  PC-written 2026-12-06, rewritten 2026-12-07 (self-contained: no template spec file is read), NOT RUN until the stage starts.

  rc_specs.py nr  PACK --pos EXE --rc EXE --out FILE [--cases a,b,c] [--reps 2]
        no-regression: arms  warmup(pos exe, not judged)  pos  rc  rc-pos-late (the pos binary again = drift control).  Confirm tier: position-balanced order, so A B B A with reps 2.
  rc_specs.py cmp PACK --old EXE --pos EXE --rc EXE --stock EXE --out FILE [--cases ...] [--reps 3]
        final comparison (NOT installed): arms old / stock / rc.
Every arm carries the SAME env and args: only the exe differs, so a difference IS the new code (every new switch is default off).
PACKS: iq2xs, iq3s (plain v0223 stock preset, the generator of nb_trio.sh), q36 (Qwen3.6 UD-Q4_K_XL), orn (Ornith 1.5): arm = the default arm of the existing specs 1915 / 1913 (args, config), WITHOUT the
experimental env, WITHOUT STRATA_Q36_PREFILL_TIMING (that switch is not in the rc), proof regexes = the two generic lines that every engine of the q36 family prints (tensors line, session line).
(q20 is not a pack here: the Q2_0 shard is parked on the HDD and the copy back needs more free disk than the floor allows.)
"""
import argparse, json, sys, os, copy

DATA = "/home/dan/clone-of-d/Strata-data"
IQ_BASE = "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json"
Q36_BASE = "configs/pancake/qwen36-ud-q4_k_xl-q36-box.json"
ROOT_ENV = {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2", "ROCM_PATH": "/opt/rocm/core-10.2"}
IQ3 = {"--pack": "<STRATA_DATA>/packs/iq3_s",
       "--native": "<STRATA_DATA>/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
       "--ple-gguf": "<STRATA_DATA>/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"}
IQ3C = {"tokenizer": "<STRATA_DATA>/packs/iq3_s/tokenizer", "model_name": "qwen3.8-flash-next-iq3_s"}
Q36_PROOF = [r"strata-q36: .*tensors \(layout checked\), [0-9.]+ GiB on the GPU",
             r"strata serve: session [0-9]+: prompt [0-9]+ tokens = [0-9]+ reused \+ [0-9]+ read in"]
# pack -> (base preset, default cases, regime floor for the cold-prompt canary, arm builder)
def iq_arm(pack):
    a = {"env": dict(ROOT_ENV, STRATA_DECODE_TIMING="1", STRATA_HIPBLASLT_TUNING="")}   # TUNING emptied = the packaged table route of each binary (the preset names a 10.0-key table), as nb_trio.sh
    if pack == "iq3s":
        a["args"] = dict(IQ3); a["config"] = dict(IQ3C)
    return a
def q36_arm(gguf, name):
    return {"env": dict(ROOT_ENV, STRATA_DECODE_TIMING="1"),
            "args": {"--native": gguf, "--max-context": "131072", "--mtp": "2"},
            "config": {"tokenizer": "<STRATA_DATA>/packs/qwen36-ud-q4_k_xl/tokenizer", "model_name": name}}
PACKS = {
    "iq2xs": (IQ_BASE, ["short", "edit", "longdec32k"], lambda: iq_arm("iq2xs"), []),
    "iq3s":  (IQ_BASE, ["short", "edit", "longdec32k"], lambda: iq_arm("iq3s"), []),
    "q36":   (Q36_BASE, ["short", "long32k", "long64k"],
              lambda: q36_arm("/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "qwen3.6-35b-a3b"), Q36_PROOF),
    "orn":   (Q36_BASE, ["short", "long32k"],
              lambda: q36_arm(DATA + "/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf", "ornith-1.5-35b-a3b"), Q36_PROOF),
}


def build(args):
    base, dcases, mkarm, proof = PACKS[args.pack]
    arm = mkarm()
    cases = args.cases.split(",") if args.cases else dcases
    def mk(exe):
        a = copy.deepcopy(arm); a["exe"] = exe; return a
    if args.cmd == "nr":
        arms = {"warmup": mk(args.pos), "pos": mk(args.pos), "rc": mk(args.rc), "rc-pos-late": mk(args.pos)}
        note = f"RC NO-REGRESSION {args.pack}: positives-v0227 build (build-pos27-102) vs release candidate (build-rc27-102), SAME env/args/preset, default path; only the exe differs. Confirm tier, position-balanced order (A B B A with 2 starts), {args.reps} starts per arm. Judge fast-regime rows only. Written 2026-12-07."
    else:
        arms = {"old": mk(args.old), "stock": mk(args.stock), "rc": mk(args.rc)}
        note = f"RC FINAL COMPARISON {args.pack}: old positives line vs stock v0.2.27 vs release candidate, default path of each binary. Confirm tier, {args.reps} starts per arm. Written 2026-12-07."
    pr = {k: list(proof) for k in arms} if proof else {}
    spec = {"base": base, "lossy": False, "prefill": True, "reps": args.reps, "cases": cases, "note": note,
            "stop": ["a start whose engine log has no 'engine started:' line of its own binary: INERT",
                     "more than two slow-regime redos in a row: stop and read the box",
                     "free disk on the nvme below 25 GiB at any time: stop the stage",
                     "judge fast-regime rows only; rc-pos-late more than 5% off pos = MUDDY (drift): rerun"],
            "proof": pr, "arms": arms}
    json.dump(spec, open(args.out, "w"), indent=1)
    print(f"spec {args.cmd} {args.pack}: arms {list(arms)} cases {cases} reps {args.reps} -> {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["nr", "cmp"]); ap.add_argument("pack", choices=sorted(PACKS))
    ap.add_argument("--pos"); ap.add_argument("--rc"); ap.add_argument("--old"); ap.add_argument("--stock")
    ap.add_argument("--out", required=True); ap.add_argument("--cases"); ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    need = ["pos", "rc"] if a.cmd == "nr" else ["old", "stock", "rc"]
    for n in need:
        if not getattr(a, n): ap.error(f"--{n} is required for {a.cmd}")
    build(a)
