#!/usr/bin/env python3
"""qinstall_hook.py - the MANDATORY preflight hook for card stages (design reference, PC-tested; NOT installed in qinstall.py).

qinstall.py (speedup/preflight) already refuses an install when pf_stage finds a FAIL (rc 4, nothing written).  This module is the card-aware part qinstall calls next to pf_stage:

    rc, report = check_lines(lines, d, strict=False)      # lines = the candidate `name|quiet|command` lines of the install
    rc 0   every card stage passed (WARNs are printed)           rc 4   at least one card stage FAILed: qinstall prints the report and REFUSES (writes nothing)
A line is a card stage when its command runs `dg2.py run <card.json>` (cards compile to such lines: dg2.py compile CARD).  The card path is resolved against d; an unreadable / invalid card is a FAIL.
Wiring (3 lines in qinstall.main, after the pf_stage call):   import qinstall_hook;  rc, rep = qinstall_hook.check_lines(cand_lines, D);  print(rep);  if rc: die("PREFLIGHT FAIL (card)", 4)
`--strict` makes WARN a refusal too (default: WARN allowed: shim-covered 10.0 text, HDD pack, unverified proofs of a first run).
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import card as C            # noqa: E402
import preflight_v2 as P    # noqa: E402

RUN = re.compile(r"dg2\.py\s+run\s+(\S+\.json)")


def check_lines(lines, d=P.BOX_D, strict=False, env=None):
    env = env or P.Env(d)
    out, rc = [], 0
    for l in lines:
        m = RUN.search(l)
        if not m:
            continue
        name = l.split("|", 1)[0]
        path = m.group(1)
        lp = env.p(path)
        try:
            card = C.load(lp)
        except C.CardError as e:
            out.append("FAIL %s: card %s: %s" % (name, path, e))
            rc = 4
            continue
        F = P.run(card, env)
        v = P.verdict(F)
        c = P.summarize(F)
        out.append("%s %s: card %s (%d PASS, %d WARN, %d FAIL)" % (v, name, card["id"], c["PASS"], c["WARN"], c["FAIL"]))
        out += ["    " + f.line() for f in F if f.level in ("FAIL", "WARN")]
        if v == "FAIL" or (strict and v == "WARN"):
            rc = 4
    if not out:
        out.append("no card stage among the %d candidate line(s)" % len(lines))
    return rc, "\n".join(out)


def _selftest():
    import json
    import tempfile
    from test_preflight_v2 import Box, CANON
    b = Box()
    try:
        card_path = os.path.join(b.d, "dg/cards/ornith-pf-route.json")
        os.makedirs(os.path.dirname(card_path), exist_ok=True)
        with open(os.path.join(HERE, "cards", "ornith-pf-route.json")) as fh, open(card_path, "w") as out:
            out.write(fh.read())
        line = C.stage_line(C.load(card_path))
        env = b.env()
        rc, rep = check_lines([line, "other|1|sh x.sh"], env=env)
        assert rc == 0 and rep.startswith("WARN dg-ornith-pf-route") or rep.startswith("PASS dg-ornith-pf-route"), rep
        # break the card: an inert env arm -> refuse
        card = json.load(open(card_path))
        card["arms"][1]["start_env"]["STRATA_NOT_READ_BY_ENGINE"] = "1"
        json.dump(card, open(card_path, "w"))
        rc, rep = check_lines([line], env=env)
        assert rc == 4 and "INERT" in rep, rep
        os.remove(card_path)
        rc, rep = check_lines([line], env=env)
        assert rc == 4 and "cannot read card" in rep
        assert check_lines(["a|1|sh x"], env=env)[0] == 0
    finally:
        b.close()
    print("qinstall_hook selftest OK")


if __name__ == "__main__":
    _selftest()
