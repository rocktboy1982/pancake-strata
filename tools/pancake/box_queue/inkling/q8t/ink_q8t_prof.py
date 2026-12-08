#!/usr/bin/env python3
"""ink_q8t_prof.py LOG [LOG ...] -> per log: the MEDIAN of the engine's per-token section timings over its B=1 "[HIP-PROF]" lines (stdlib only).

The engine prints, when STRATA_HIP_PROF=2 is set (the decode graph is then OFF, every section is timed with hipEvents), one line per forward pass:
  [HIP-PROF] B=1 sum=X ms unemb=Y ms tot=Z ms (T tok/s) | res_ctrl=a qkvrg=b sconv_kv=c attn=d wo_post=e moe_prep=f moe_w13=g moe_w2_post=h
Output per log: n rows, tot, unemb, and each section in ms plus its share of tot; the first 8 rows are skipped (warm-up).  The share of qkvrg + wo_post + unemb is the answer to
"how much of a token do the dense GEMVs take" (the kill rule of the lead: < 30 % of the token).  Not a speed number: events and the missing graph make the absolute time larger than the graph run."""
import re
import statistics
import sys

pat = re.compile(re.escape("[HIP-PROF] B=1 sum=") + r"([0-9.]+)ms unemb=([0-9.]+)ms tot=([0-9.]+)ms [(]([0-9.]+) tok/s[)] [|] res_ctrl=([0-9.]+) qkvrg=([0-9.]+) sconv_kv=([0-9.]+) attn=([0-9.]+) wo_post=([0-9.]+) moe_prep=([0-9.]+) moe_w13=([0-9.]+) moe_w2_post=([0-9.]+)")
names = ["sum", "unemb", "tot", "toks", "res_ctrl", "qkvrg", "sconv_kv", "attn", "wo_post", "moe_prep", "moe_w13", "moe_w2_post"]
for path in sys.argv[1:]:
    rows = []
    try:
        for line in open(path, errors="replace"):
            m = pat.search(line)
            if m:
                rows.append([float(x) for x in m.groups()])
    except OSError:
        pass
    rows = rows[8:]
    if not rows:
        print("%s: no B=1 [HIP-PROF] rows" % path)
        continue
    med = {n: statistics.median(r[i] for r in rows) for i, n in enumerate(names)}
    tot = med["tot"] or 1.0
    dense = med["qkvrg"] + med["wo_post"] + med["unemb"]
    print("%s: n=%d tot=%.2f ms (%.1f tok/s) unemb=%.2f (%.0f%%) | " % (path, len(rows), med["tot"], med["toks"], med["unemb"], 100 * med["unemb"] / tot)
          + " ".join("%s=%.2f(%.0f%%)" % (k, med[k], 100 * med[k] / tot) for k in names[4:])
          + " | dense (qkvrg+wo_post+unemb) = %.2f ms = %.0f%% of the token" % (dense, 100 * dense / tot))
