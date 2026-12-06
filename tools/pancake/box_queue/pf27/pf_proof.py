#!/usr/bin/env python3
"""pf_proof.py - per-START proof check of an A/B or gate run (stricter than tools/pancake/proof_check.py, which SUMS the lines over all logs of an arm).

    python pf_proof.py SPEC.json ARM LOG [LOG ...]
    python pf_proof.py SPEC.json --glob-dir DIR ARM [ARM ...]        every DIR/<ARM>-r*-a*.engine.log of the abtest harness (one log per start)

For every log: each proof regex of the arm must match at least one line (else the START was INERT: its numbers say nothing about the switch) and no SWITCH line of
ANOTHER arm may appear (a default arm that logs a REQUANT / PF_GROUPED / FA line was contaminated: VOID).  Switch lines = proof patterns that name one of the switches STRATA_Q36_PF_GROUPED / FA / FA_HEAVY_FIRST,
the "prompt route census" line (REQUANT_DOWN) or the default route line "prompt experts on the native grouped kernels", and are not in the arm's own list.
Prints one line per log; exit 0 all clean, 7 any INERT / CONTAMINATED start, 2 usage / read error / no log found.  Read-only.
"""
import json
import re
import sys
from pathlib import Path

SWITCH = re.compile(r"STRATA_Q36_(REQUANT_DOWN|PF_GROUPED|FA|FA_HEAVY_FIRST)=1|prompt route census|prompt experts on the native grouped kernels")


def switch_patterns(spec):
    pf = spec.get("proof") or {}
    return sorted({p for pats in pf.values() for p in pats if SWITCH.search(p)})


def check_log(text, own, switches):
    lines = text.splitlines()
    inert = [p for p in own if not any(re.search(p, ln) for ln in lines)]
    foreign = [p for p in switches if p not in own and any(re.search(p, ln) for ln in lines)]
    return inert, foreign


def main(argv):
    if len(argv) < 4:
        print(__doc__.strip().split("\n")[0] + "\nusage: see the docstring", file=sys.stderr)
        return 2
    try:
        spec = json.load(open(argv[1], encoding="utf-8"))
    except (OSError, ValueError) as ex:
        print(f"pf_proof: {ex}", file=sys.stderr)
        return 2
    pf = spec.get("proof") or {}
    jobs = []   # (arm, log path)
    if argv[2] == "--glob-dir":
        d = Path(argv[3])
        for arm in argv[4:]:
            logs = sorted(d.glob(f"{arm}-r*-a*.engine.log"))
            if not logs:
                print(f"pf_proof: no engine log of arm {arm} under {d}", file=sys.stderr)
                return 2
            jobs += [(arm, p) for p in logs]
    else:
        jobs = [(argv[2], Path(p)) for p in argv[3:]]
    switches = switch_patterns(spec)
    bad = 0
    for arm, p in jobs:
        own = list(pf.get(arm) or [])
        if not own:
            print(f"pf_proof: the spec has no proof patterns for arm {arm!r}", file=sys.stderr)
            return 2
        try:
            text = p.read_text(errors="replace")
        except OSError as ex:
            print(f"pf_proof: {ex}", file=sys.stderr)
            return 2
        inert, foreign = check_log(text, own, switches)
        status = "ok" if not inert and not foreign else ("INERT " if inert else "") + ("CONTAMINATED" if foreign else "")
        print(f"PF_PROOF {arm:10s} {p.name}: {status.strip()}" + (f" missing={inert}" if inert else "") + (f" foreign={foreign}" if foreign else ""))
        bad += bool(inert or foreign)
    print(f"PF_PROOF_SUMMARY logs={len(jobs)} bad={bad}")
    return 7 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
