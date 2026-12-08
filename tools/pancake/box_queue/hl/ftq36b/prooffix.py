# prooffix.py SPEC.json : replace the stale proof regex 'strata-q36: tier' (no such line in the dev27 q36 engine) by lines the engine really prints, per arm.  COPY of the spec only.
import json, re, sys
p = sys.argv[1]; s = json.load(open(p))
TIER = "strata-q36: tier"
BASE = r"strata-q36: hybrid experts: \d+ of 256 per layer in VRAM"
extra = {"mtp1": r"engine started: .* --mtp 1 ", "mtp3": r"engine started: .* --mtp 3 ", "mtp4": r"engine started: .* --mtp 4 ",
         "cpu8": r"rows on 9 CPU threads", "cpu24": r"rows on 25 CPU threads", "hrows64": r"batch of <= 64 rows", "hrows256": r"batch of <= 256 rows",
         "chunk1024": r"strata-q36: context \d+ cells, prompt chunk 1024,", "chunk4096": r"strata-q36: context \d+ cells, prompt chunk 4096,",
         "ckpt2k": r"GDN checkpoints: .* every 2048 tokens", "ckpt8k": r"GDN checkpoints: .* every 8192 tokens"}
n = 0
for arm, pr in s.get("proof", {}).items():
    new = []
    for r in pr:
        if r == TIER:
            new.append(BASE); n += 1
        else:
            new.append(r)
    if arm in extra and extra[arm] not in new:
        new.append(extra[arm])
    s["proof"][arm] = new
json.dump(s, open(p, "w"), indent=1)
print("prooffix: replaced %d tier regexes in %s" % (n, p))
