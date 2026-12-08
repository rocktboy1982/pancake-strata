#!/usr/bin/env python3
"""ink_q8t_parse.py LOGFILE -> one line "prefill_ppts prefill_s decode_tps decode_s kv" (fields empty when the last [bench] line lacks them).

The last line of the engine's native --bench output that starts with "[bench]" carries   prefill=X ppts (Ys) ... decode=Z tps agg (..., Ws) ... kv=NAME   (the same text ink_fast_screen.sh parsed with sed).
Exit 0 always; an unreadable log prints four empty fields."""
import re
import sys

try:
    lines = [l for l in open(sys.argv[1], errors="replace").read().splitlines() if l.startswith("[bench]")]
except OSError:
    lines = []
line = lines[-1] if lines else ""
pf = re.search(r"prefill=([0-9.]+) ppts [(]([0-9.]+)s[)]", line)
dc = re.search(r"decode=([0-9.]+) tps agg [(].*, ([0-9.]+)s[)]", line)
kv = re.search(r"kv=([a-z0-9_]+)", line)
print(" ".join([pf.group(1) if pf else "", pf.group(2) if pf else "", dc.group(1) if dc else "", dc.group(2) if dc else "", kv.group(1) if kv else ""]))
