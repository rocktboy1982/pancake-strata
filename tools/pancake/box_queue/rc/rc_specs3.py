#!/usr/bin/env python3
"""rc_specs3.py - spec of the VERY SMALL no-regression test rcsm-* (stages rcsm-iq2xs / rcsm-iq3s).  PC-written 2026-12-07, NOT RUN until the stage starts.
  rc_specs3.py PACK --pos EXE --rc EXE --out FILE [--reps 2]
Arms: pos (positives binary build-pos27-102, shipped preset, L11 switch forced 0 = what pos had) and rc (build-rc27-102 = head 4cf97b940, shipped preset AS SHIPPED incl. STRATA_HIP_RAW_BUFFER_WEIGHTS=2).
reps 2 -> schedule A B B A = pos rc rc pos (2 starts per side).  Cases short + edit decode only.  Base preset = the SHIPPED preset of the pack at the rc head:
iq2xs: flashnext-iq2_xs-v0224-pancake-exact-hip.json (exact tier = bitwise exact vs stock), iq3s: flashnext-iq3_s-v0224-pancake-iq3-hip.json (exact arena recipe).
Both arms: ROCm core-10.2 root, STRATA_DECODE_TIMING=1, STRATA_HIPBLASLT_TUNING emptied (packaged table of each binary: the preset names a 10.0-key table), as rc_specs.py / nb_trio.sh."""
import argparse, json
BASES = {"iq2xs": "configs/pancake/flashnext-iq2_xs-v0224-pancake-exact-hip.json",
         "iq3s": "configs/pancake/flashnext-iq3_s-v0224-pancake-iq3-hip.json"}
ROOT_ENV = {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2", "ROCM_PATH": "/opt/rocm/core-10.2",
            "STRATA_DECODE_TIMING": "1", "STRATA_HIPBLASLT_TUNING": ""}
ap = argparse.ArgumentParser()
ap.add_argument("pack", choices=sorted(BASES)); ap.add_argument("--pos", required=True); ap.add_argument("--rc", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=2)
a = ap.parse_args()
pos_env = dict(ROOT_ENV, STRATA_HIP_RAW_BUFFER_WEIGHTS="0")   # the pos binary has no such switch: 0 = identical to its old preset; the rc arm keeps the preset's value (2)
spec = {"base": BASES[a.pack], "lossy": False, "prefill": False, "reps": a.reps, "cases": ["short", "edit"],
        "note": f"RC SMALL NO-REGRESSION {a.pack}: pos (build-pos27-102, shipped preset without L11) vs rc (build-rc27-102 head 4cf97b940, shipped preset with STRATA_HIP_RAW_BUFFER_WEIGHTS=2). A B B A, short+edit decode. Written 2026-12-07.",
        "stop": ["a start whose engine log has no 'engine started:' line of its own binary: INERT",
                 "free disk on the nvme below 25 GiB at any time: stop the stage",
                 "slow-load starts (< 0.8 GiB/s) are discarded and redone once; fewer than 2 fast starts per side = MUDDY"],
        "proof": {},
        "arms": {"pos": {"exe": a.pos, "env": pos_env}, "rc": {"exe": a.rc, "env": dict(ROOT_ENV)}}}
json.dump(spec, open(a.out, "w"), indent=1)
print(f"spec rcsm {a.pack}: arms pos rc, cases short,edit, reps {a.reps} -> {a.out}")
