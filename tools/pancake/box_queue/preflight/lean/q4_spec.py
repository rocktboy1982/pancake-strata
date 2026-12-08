#!/usr/bin/env python3
"""q4_spec.py - writes the abtest preset (base config) and the spec JSON of the Qwen4 proof and baseline screens.  PC-written 2026-12-05, NOT RUN on the box.

    python3 q4_spec.py proof --route bf16|sc --out-dir DIR [--ple-io ram] [--log FILE]
    python3 q4_spec.py base  --route bf16|sc --out-dir DIR [--ple-io ram] [--log FILE] [--arms spec3,spec2,spec4,nomtp,late]

Writes DIR/q4-preset-<route>.json (the server config: what upstream v0.2.27 setup.py writes for the UD-IQ4_XS GGUF build: terminal/strata_control/qwen4_family.gguf_engine_args + qwen4_mtp keys) and
DIR/<spec-name>.json (spec 1801 q4proof, 1802 q4base; the numbers 18xx are new, free on origin/dev-v0227).  Pure data: no engine, no GPU.

Stock v0.2.27 settings only: no STRATA_* env key anywhere (a stock hand-built engine has no hipBLASLt table; the gfx1100 tables hold 0 Qwen4 shapes per the research report); the only
non-default value is --max-context 73728 (needed by the 64K cold-prefill case; abtest wants > 64K).  --ple-io is passed only when asked (stock = the engine's own residency policy).
Cases (the harness knows no 4K / 16K / 3K-decode case: UNVERIFIED mapping, said in the spec note): decode short, edit, longdec32k; prefill long3k (~3K), long64k.
"""
import argparse, json, os, sys

D = os.environ.get("Q4_D", "/home/dan/clone-of-d/pancake-box/leads-test")
ROOT = os.environ.get("Q4_HDDROOT", "/mnt/hdd1/archive-pancake/models-new/qwen4-35b-a3b")
EXE = os.environ.get("Q4_EXE", D + "/build-q4l-102/strata")
ROCM = "/opt/rocm/core-10.2"
SH2 = ROOT + "/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
TRUNK = ROOT + "/trunk40-UD-IQ4_XS.gguf"
PACK = ROOT + "/pack-UD-IQ4_XS"
PROF = ROOT + "/expert-profile-40x256.bin"
RT = {"bf16": ROOT + "/mtp-rt", "sc": ROOT + "/mtp-rt-sc"}
MAXCTX = "73728"

def preset(route, ple_io, log):
    args = ["--pack", PACK, "--native", TRUNK, "--native-dense-gguf", TRUNK, "--ple-gguf", SH2,
            "--expert-profile", PROF, "--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512",
            "--kv", "int8", "--spec", "2", "--max-context", MAXCTX]
    if ple_io:
        args += ["--ple-io", ple_io]
    return {"exe": EXE, "args": args, "cwd": "<REPO>/terminal", "tokenizer": PACK + "/tokenizer",
            "model_name": "qwen4-35b-a3b-ud-iq4_xs", "arch": "qwen4exp_q4_lite", "log": log, "lib_dirs": [ROCM + "/lib"],
            "port": 8080, "backend": "hip", "drafting": "off", "thinking": "off",
            "qwen4_mtp": RT[route], "qwen4_mtp_mode": "on", "qwen4_mtp_spec": 3,
            "env": {"HIP_VISIBLE_DEVICES": "0", "ROCM_PATH": ROCM}}

LINE_RE = "strata serve: prompt [0-9]+ tokens"
def arm(config=None):
    a = {"exe": EXE}
    if config:
        a["config"] = config
    return a

def proof_spec(preset_path, route):
    return {"base": preset_path,
            "note": "Q4PROOF (PC-written 2026-12-05, NOT RUN): ONE engine start of Qwen4-35B-A3B UD-IQ4_XS on the q4_lite build (v0.2.27, ROCm 10.2) with the %s drafter runtime, spec 3 (upstream default K), thinking off; "
                    "a short generation (case short, 2 requests). The stage script judges the engine log: 'drafts accepted A of O' with O > 0 and A > 0 (the #7852 class: MTP drafts were never accepted on gfx1100/gfx1101 before da92a291e, which IS in v0.2.27), "
                    "the engine-started line naming the q4l binary and the PLE mode line. A > 0 can also come from lookup drafts: the script reports the suffix/lookup counters and labels the proof strong (A minus lookup > 0) or weak." % route,
            "drift_check": False, "lossy": False, "prefill": False, "cases": ["short"], "reps": 1,
            "proof": {"mtp3": [LINE_RE]},
            "stop": ["A or O is 0 in the engine log: the drafter is void (rc 6 of q4proof): do not run q4base",
                     "the engine never became ready: read the engine log (PLE on the HDD, pack load)"],
            "arms": {"mtp3": arm({"qwen4_mtp_spec": 3})}}

ARMS = {"spec3": ("spec3", {"qwen4_mtp_spec": 3}), "spec2": ("spec2", {"qwen4_mtp_spec": 2}), "spec4": ("spec4", {"qwen4_mtp_spec": 4}),
        "nomtp": ("nomtp", {"qwen4_mtp": None, "qwen4_mtp_mode": None}), "late": ("spec3-late", {"qwen4_mtp_spec": 3})}

def base_spec(preset_path, route, which):
    # LEAN (PREREAD=1): the late control arm is dropped here too (pf_lean.py does the same to any spec); drift_check is False
    if os.environ.get("PREREAD") == "1":
        which = [x for x in which if x != "late"]
    arms, proof = {}, {}
    for k in which:
        name, cfg = ARMS[k]
        arms[name] = arm(cfg); proof[name] = [LINE_RE]
    return {"base": preset_path,
            "note": "Q4BASE (PC-written 2026-12-05, NOT RUN): stock upstream v0.2.27 Qwen4-35B-A3B UD-IQ4_XS, q4_lite geometry, HIP gfx1100, ROCm 10.2, uniform expert profile, int8 KV, prompt chunk 4096, thinking off; NO pancake member. "
                    "ONE screen (abtest --tier screen: one A B pass, 2 requests per decode case, 1 per long case). Arms: spec3 = upstream default K=3 with the MTP drafter (--spec 3 --spec-min-p 0.5), spec2, spec4, nomtp (no --mtp: plain --spec 2 = lookup drafting only, "
                    "the control for the MTP gain), spec3-late (drift of the first arm). Cases: short, edit (decode), longdec32k (decode after a 32K cold read), long3k (prefill ~3K tokens; stands in for '4K'), long64k (cold 64K prefill); "
                    "the harness has no 4K / 16K / 3K-decode case (UNVERIFIED mapping; 16K dropped to fit 45 min). Corpus length is calibrated for the Qwen3.x tokenizer: the engine's reported prompt tokens are the truth (abtest warns when > 8% off). "
                    "Every arm that has the drafter must show 'drafts accepted' > 0 in its engine log or its decode is VOID (q4_sum.py checks). Judge: decode tok/s and prompt tok/s of the engine's own log line; one start per arm = ONE sample, NOT a result; the order-effect/drift row decides what is believable.",
            "drift_check": os.environ.get("PREREAD") != "1", "lossy": False, "prefill": True,
            "cases": ["short", "edit", "longdec32k", "long3k", "long64k"], "reps": 1,
            "proof": proof,
            "stop": ["an arm with a drafter whose log shows drafts accepted 0 of N is VOID (the #7852 class)",
                     "a start that dies before ready twice: stop the stage and read the engine log (do not retry more than once)",
                     "free disk below 25 GiB on the nvme or below 30 GiB on the HDD: stop the stage",
                     "total wall above 45 min: the stage timeout ends it; re-run with Q4_ARMS cut to the missing arms"],
            "arms": arms}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["proof", "base"])
    ap.add_argument("--route", choices=["bf16", "sc"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ple-io", default="", choices=["", "direct", "mmap", "ram"])
    ap.add_argument("--log", default=D + "/results/q4/q4-engine.log")
    ap.add_argument("--arms", default="spec3,spec2,spec4,nomtp,late")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pp = os.path.join(a.out_dir, "q4-preset-%s-%s.json" % (a.kind, a.route))
    json.dump(preset(a.route, a.ple_io, a.log), open(pp, "w"), indent=1)
    if a.kind == "proof":
        sp, name = proof_spec(pp, a.route), "1801-q4proof-%s.json" % a.route
    else:
        which = [x for x in a.arms.split(",") if x]
        bad = [x for x in which if x not in ARMS]
        if bad or not which or which[0] not in ("spec3",):
            print("q4_spec: --arms must be a list of %s starting with spec3 (the first arm is the base)" % ",".join(ARMS)); return 2
        sp, name = base_spec(pp, a.route, which), "1802-q4base.json"
    out = os.path.join(a.out_dir, name)
    json.dump(sp, open(out, "w"), indent=1)
    print(out)
    return 0

if __name__ == "__main__":
    sys.exit(main())
