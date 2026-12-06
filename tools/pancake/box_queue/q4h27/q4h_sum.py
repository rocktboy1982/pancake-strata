#!/usr/bin/env python3
"""q4h_sum.py ENGINE_LOG - reads the engine log of a q4xnan / q4xadapt / q4xple run and prints, per engine start: non-finite events with the
STRATA_NAN_CTX fields (flagged-row masks, widest window, free VRAM), the restart line of STRATA_NAN_RESTART, fatal GPU errors, driver pauses, the
STRATA_SPEC_ADAPT cutoff trail, the PLE state lines and the prompt-read rates.  Pure text; no engine, no GPU.  PC-written 2026-12-06, NOT RUN on the box."""
import re, sys
from collections import Counter

def main(path):
    starts = []
    cur = None
    for line in open(path, errors="replace"):
        if "engine started:" in line:
            cur = {"nf": 0, "masks": Counter(), "widest": Counter(), "vram": [], "streak": 0, "restart_line": 0, "fatal": 0, "pauses": 0,
                   "cut": [], "ple": [], "reads": [], "restart_exit": 0}
            starts.append(cur)
            continue
        if cur is None:
            continue
        if "non-finite logits (#879) in a" in line:
            cur["nf"] += 1
        m = re.search(r"STRATA_NAN_CTX: (\w[\w ]*?) window, rows flagged (0x[0-9a-f]+).*widest window (\d+) rows, free VRAM (-?\d+) MiB of (-?\d+) MiB, (\d+) request", line)
        if m:
            cur["masks"][m.group(2)] += 1; cur["widest"][int(m.group(3))] += 1; cur["vram"].append(int(m.group(4))); cur["streak"] = max(cur["streak"], int(m.group(6)))
        if "STRATA_NAN_RESTART=" in line and "the engine ends" in line and "once" in line:
            cur["restart_line"] += 1
        if "fatal GPU error (non-finite logits (#879) in" in line:
            cur["restart_exit"] += 1
        elif "fatal GPU error (" in line:
            cur["fatal"] += 1
        if "the graphics driver paused the GPU" in line:
            cur["pauses"] += 1
        m = re.search(r"STRATA_SPEC_ADAPT: draft cutoff ([0-9.]+) -> ([0-9.]+) \((\w+);", line)
        if m:
            cur["cut"].append(m.group(2))
        if "PLE table" in line:
            cur["ple"].append(line.strip()[:110])
        m = re.search(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of \d+)? read in (\d+) ms \(([0-9.]+) tok/s\), (\d+) generated in (\d+) ms \(([0-9.]+) tok/s\)", line)
        if m:
            cur["reads"].append((int(m.group(1)), int(m.group(3)), float(m.group(5)), float(m.group(8))))
    print("Q4H_SUMMARY starts=%d" % len(starts))
    for i, s in enumerate(starts, 1):
        print("start %d: nonfinite=%d fatal_other=%d restart_exits=%d driver_pauses=%d" % (i, s["nf"], s["fatal"], s["restart_exit"], s["pauses"]))
        if s["masks"]:
            print("   NAN_CTX masks %s widest %s free VRAM MiB min %d max %d max streak %d" % (dict(s["masks"]), dict(s["widest"]), min(s["vram"]), max(s["vram"]), s["streak"]))
        if s["restart_line"]:
            print("   STRATA_NAN_RESTART startup line seen: %d" % s["restart_line"])
        if s["cut"]:
            print("   SPEC_ADAPT cutoff trail (last 12): %s" % " ".join(s["cut"][-12:]))
        for l in s["ple"][:3]:
            print("   " + l)
        big = [r for r in s["reads"] if r[1] >= 20000]
        if big:
            print("   long reads (tokens, read tok/s, decode tok/s): %s" % ", ".join("%d %.0f %.1f" % (r[0], r[2], r[3]) for r in big))
    return 0

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: q4h_sum.py ENGINE_LOG"); sys.exit(2)
    sys.exit(main(sys.argv[1]))
