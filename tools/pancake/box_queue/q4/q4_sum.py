#!/usr/bin/env python3
"""q4_sum.py - judges / summarizes the Qwen4 engine logs.  PC-written 2026-12-05, NOT RUN on the box.  Pure text parsing (python3 stdlib).

    python3 q4_sum.py proof ENGINE.log EXPECTED_EXE     rc 0 PASS | 6 VOID (no request line, offered 0 or accepted 0) | 7 no / wrong 'engine started' line
    python3 q4_sum.py base  ENGINE.log EXPECTED_EXE     one block per engine start (the 'engine started: EXE --serve ARGS' line of the server names --mtp / --spec K = the arm); rc 0, or 6 when a drafter start has accepted 0

Lines read (all from upstream v0.2.27 engine/src/program/generate.cpp, read on the PC; the exact texts):
  per request   'strata serve: prompt N tokens = R reused + X read in MS ms (T tok/s), G generated in MS ms (T tok/s), drafts accepted A of O, K checkpoints'
  lookup counters  'strata serve: suffix drafts: W windows, S of T drafts accepted'   'strata serve: lookup chain: C of W windows, X of Y chained drafts accepted'
  PLE           'strata generate: PLE table locked in RAM|loaded (not locked) (--ple-io ram [chosen by the residency policy]) in S s' | '... --ple-io ram chosen by the residency policy (the table is ...' |
                'PLE direct read probe: R rows/s' | '--ple-io direct measures slow here' | 'the n-gram table ... is on a rotational disk' | 'SSD keep-alive off'
  census        'expert cache N slots, X GiB of VRAM' / 'expert cache auto: ...' / 'decode expert cache hit rate: P% (H hits / L lookups)' / 'prompt chunk auto: N tokens' / 'resident RAM mode: ...'
The strong / weak label: A counts ALL drafts (drafter + lookup/suffix); strong = A minus the lookup/suffix counters (summed over the log, so a conservative bound) is > 0.  UNVERIFIED that the counters are disjoint from A.
"""
import re, sys

REQ = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (?:(\d+) of )?(\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
SFX = re.compile(r"suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted")
CHN = re.compile(r"lookup chain: (\d+) of (\d+) windows, (\d+) of (\d+) chained drafts accepted")
STARTED = re.compile(r"engine started: (\S+) --serve (.*)$")
HIT = re.compile(r"decode expert cache hit rate: ([\d.]+)% \((\d+) hits / (\d+) lookups\)")
PLE_KEYS = ("PLE table", "PLE direct read probe", "--ple-io", "n-gram table", "SSD keep-alive")
CENSUS_KEYS = ("expert cache ", "expert cache auto", "prompt chunk auto", "resident RAM mode")

def starts(lines):
    out, cur = [], None
    for l in lines:
        m = STARTED.search(l)
        if m:
            cur = {"exe": m.group(1), "args": m.group(2), "lines": []}; out.append(cur)
        if cur is not None:
            cur["lines"].append(l)
    return out

def analyse(blk):
    reqs = [REQ.search(l) for l in blk["lines"]]; reqs = [m for m in reqs if m]
    A = sum(int(m.group(10)) for m in reqs); O = sum(int(m.group(11)) for m in reqs)
    lk = sum(int(m.group(2)) for l in blk["lines"] for m in [SFX.search(l)] if m) + sum(int(m.group(3)) for l in blk["lines"] for m in [CHN.search(l)] if m)
    return reqs, A, O, lk

def main(argv):
    if len(argv) != 4 or argv[1] not in ("proof", "base"):
        print(__doc__); return 2
    kind, log, exe = argv[1:]
    lines = open(log, errors="replace").read().splitlines()
    sts = starts(lines)
    if kind == "proof":
        if not sts:
            print("Q4PROOF_RESULT VOID rc=7 reason=no 'engine started:' line in %s" % log); return 7
        blk = sts[-1]
        if blk["exe"] != exe:
            print("Q4PROOF_RESULT VOID rc=7 reason=engine started names %s, expected %s" % (blk["exe"], exe)); return 7
        print("ENGINE_STARTED exe=%s args=%s" % (blk["exe"], blk["args"][:400]))
        reqs, A, O, lk = analyse(blk)
        for m in reqs:
            print("REQUEST prompt=%s read_tps=%s generated=%s decode_tps=%s drafts_accepted=%s offered=%s" % (m.group(1), m.group(6), m.group(7), m.group(9), m.group(10), m.group(11)))
        ple = [l for l in blk["lines"] if any(k in l for k in PLE_KEYS)]
        for l in ple: print("PLE_LINE " + l.strip()[:300])
        for l in blk["lines"]:
            if any(k in l for k in CENSUS_KEYS): print("CENSUS_LINE " + l.strip()[:300])
            if re.search(r"\bmtp\b|MTP|draft layer", l) and "strata" in l and "serve: prompt" not in l: print("MTP_LINE " + l.strip()[:300])
        if "--mtp" not in blk["args"]:
            print("Q4PROOF_RESULT VOID rc=6 reason=the start has no --mtp in its arguments (the drafter was dropped: server note '[strata] Qwen4-35B-A3B: ... without it' ?)"); return 6
        if not reqs or O <= 0 or A <= 0:
            print("Q4PROOF_RESULT VOID rc=6 requests=%d accepted=%d offered=%d (need offered > 0 and accepted > 0: the #7852 class)" % (len(reqs), A, O)); return 6
        label = "strong" if A - lk > 0 else "weak"
        rot = any(("rotational disk" in l or "measures slow" in l) for l in ple) and not any(("locked in RAM" in l or "residency policy" in l) for l in ple)
        print("Q4PROOF_RESULT PASS rc=0 label=%s accepted=%d offered=%d lookup_counters=%d ple_lines=%d ple_direct_on_hdd=%s" % (label, A, O, lk, len(ple), "YES" if rot else "no"))
        return 0
    # base
    rc = 0
    print("Q4BASE_SUMMARY engine starts in the log: %d (arms in order; a retry shows as an extra start)" % len(sts))
    for i, blk in enumerate(sts):
        reqs, A, O, lk = analyse(blk)
        mt = "--mtp" in blk["args"]; sp = re.search(r"--spec (\d+)", blk["args"])
        print("START %d exe=%s mtp=%s spec=%s requests=%d accepted=%d offered=%d lookup_counters=%d%s" % (i + 1, "OK" if blk["exe"] == exe else "WRONG:" + blk["exe"], "yes" if mt else "no", sp.group(1) if sp else "?", len(reqs), A, O, lk,
              "" if blk["exe"] == exe else "  <-- VOID: not the q4l binary"))
        for m in reqs:
            print("  prompt=%s read=%s tok/s generated=%s decode=%s tok/s drafts=%s/%s" % (m.group(1), m.group(6), m.group(7), m.group(9), m.group(10), m.group(11)))
        hits = [HIT.search(l) for l in blk["lines"]]; hits = [h for h in hits if h]
        if hits: print("  expert cache hit rate (last): %s%% (%s hits / %s lookups)" % (hits[-1].group(1), hits[-1].group(2), hits[-1].group(3)))
        for l in blk["lines"]:
            if any(k in l for k in PLE_KEYS + CENSUS_KEYS) and "serve: prompt" not in l: print("  " + l.strip()[:260])
        if blk["exe"] != exe: rc = max(rc, 6)
        if mt and (O <= 0 or A <= 0): print("  VOID: drafter start with accepted=%d offered=%d" % (A, O)); rc = 6
    return rc

if __name__ == "__main__":
    sys.exit(main(sys.argv))
