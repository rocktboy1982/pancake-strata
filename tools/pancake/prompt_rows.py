#!/usr/bin/env python3
"""Read-only prompt rows of an abtest result (LEADS.md Part T row T7, the T-919 gap).

Why: the screens of prompt-side switches (STRATA_PF_COPY_BATCH, the copy-batch arms of the 10.2 bundle) were judged on the
decode columns of the verdict line; the prompt tok/s of the long cases were never read (TEST_LEDGER.md T-919 'prompt rows not
read').  abtest.py already keeps them: every record of its .jsonl has rows[{case, prompt, prompt_tps, decode_tps, ...}].
This tool only READS such a file (or several) and prints, per case that has prompt rows, each arm's mean prompt tok/s and its
effect against the mean of the two base starts around it (the FLAG TESTING PROTOCOL rule: the local base pair, never a base
from the other end of a block).  Nothing is written, no engine and no GPU is needed, so it runs on any machine against the
copies of the box's results.

  python tools/pancake/prompt_rows.py RESULT.jsonl [MORE.jsonl ...] [--base base] [--drift 5] [--cases long64k,long32k]

Per (case, arm) line: n, mean prompt tok/s, the local base mean, effect in percent (arm over base), the verdict word:
  HIGH (>= +2%), LOW (0..+2%), NEGATIVE (<= 0), INCONCLUSIVE (the two bases around the arm differ by more than --drift percent
  on this case, or an arm has no base on both sides).  A prompt row counts only when the record has a positive prompt_tps; a
  record flagged regime.slow / regime.discarded is skipped (the slow box state is not a measurement of the arm).
"""
import argparse
import json
import statistics
import sys


def load(paths):
    recs = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and "arm" in r and isinstance(r.get("rows"), list):
                    recs.append(r)
    return recs


def usable(rec):
    reg = rec.get("regime") or {}
    return not (reg.get("slow") or reg.get("discarded"))


def prompt_of(rec, case):
    for x in rec["rows"]:
        if x.get("case") == case and (x.get("prompt_tps") or 0) > 0:
            return float(x["prompt_tps"])
    return None


def cases_with_prompt(recs):
    seen = []
    for r in recs:
        for x in r["rows"]:
            if (x.get("prompt_tps") or 0) > 0 and x["case"] not in seen:
                seen.append(x["case"])
    return seen


def analyse(recs, case, base_arm="base", drift=5.0):
    """Rows of one case: list of dicts (arm, n, mean, base, effect, verdict), arms in file order."""
    seq = [(r["arm"], prompt_of(r, case)) for r in recs if usable(r)]
    seq = [(a, v) for a, v in seq if v is not None]
    out = []
    arms = []
    for a, _ in seq:
        if a not in arms:
            arms.append(a)
    for arm in arms:
        if arm == base_arm:
            continue
        vals, bases, drifts = [], [], []
        for i, (a, v) in enumerate(seq):
            if a != arm:
                continue
            vals.append(v)
            before = next((seq[j][1] for j in range(i - 1, -1, -1) if seq[j][0] == base_arm), None)
            after = next((seq[j][1] for j in range(i + 1, len(seq)) if seq[j][0] == base_arm), None)
            if before is not None and after is not None:
                bases.append((before + after) / 2.0)
                drifts.append(abs(before - after) / max(before, after) * 100.0)
        mean = statistics.fmean(vals)
        if not bases or max(drifts) > drift:
            out.append({"arm": arm, "n": len(vals), "mean": mean, "base": statistics.fmean(bases) if bases else None,
                        "effect": None, "verdict": "INCONCLUSIVE"})
            continue
        base = statistics.fmean(bases)
        eff = (mean / base - 1.0) * 100.0
        verdict = "HIGH" if eff >= 2.0 else "LOW" if eff > 0 else "NEGATIVE"
        out.append({"arm": arm, "n": len(vals), "mean": mean, "base": base, "effect": eff, "verdict": verdict})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--base", default="base")
    ap.add_argument("--drift", type=float, default=5.0)
    ap.add_argument("--cases", default="")
    a = ap.parse_args(argv)
    recs = load(a.files)
    if not recs:
        print("no abtest records in " + ", ".join(a.files))
        return 2
    cases = [c for c in a.cases.split(",") if c] or cases_with_prompt(recs)
    if not cases:
        print("no record has a prompt_tps row (a screen without the long cases): nothing to read")
        return 1
    for c in cases:
        print(f"case {c}:")
        rows = analyse(recs, c, a.base, a.drift)
        if not rows:
            print("  no arm with prompt rows and a base start")
        for r in rows:
            eff = "n/a" if r["effect"] is None else f"{r['effect']:+.1f}%"
            base = "n/a" if r["base"] is None else f"{r['base']:.0f}"
            print(f"  {r['arm']:28s} n={r['n']} prompt {r['mean']:.0f} tok/s, local base {base}, effect {eff}  {r['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
