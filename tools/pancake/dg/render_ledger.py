#!/usr/bin/env python3
"""render_ledger.py - record (results/dg/<id>.json, record.schema.json) -> TEST_LEDGER.md row (facts only, raw file names).  stdlib only.

    python3 render_ledger.py RECORD.json [...] [--first-id 2300]       one `| T-nnnn | date | item | test | hw | tier/reps | arms -> result | exact/text | verdict | archive |` row per record
    python3 render_ledger.py selftest

The row states what the record contains and nothing else: no interpretation, no prose verdict beyond the rule's own word and the record's `why`.  The ids T-???? are
assigned by the docs pass (next free id); --first-id numbers them for a preview.  Columns follow the ledger header: id | date | item | test | hw | tier/reps | arms -> result | exact/text | verdict | archive.
"""
import json
import os
import sys


def cell(s):
    return str(s).replace("|", "/").replace("\n", " ").strip()


def short(h, n=9):
    return (h or "unknown")[:n]


def render(rec, tid="T-????"):
    pv = rec["provenance"]
    bx = pv.get("box", {})
    item = "%s (stage dg-%s, %s .. %s; engine %s; exe sha1 %s, preset sha1 %s; ROCm %s, hipBLASLt key %s; card sha1 %s)" % (
        rec["card_id"], rec["card_id"], rec["started"], rec["finished"], pv["engine_ref"], short(pv["exe_sha1"]), short(pv["preset_sha1"]),
        pv["rocm_root"].rsplit("-", 1)[-1], pv["hipblaslt_key"], short(pv["card_sha1"]))
    pre = rec["preflight"]
    steps = ", ".join("%s rc %d" % (s["step"], s["rc"]) for s in rec["steps"]) or "none"
    test = "dg2 run: L0 preflight %s (%s); %s" % (pre["verdict"], ", ".join("%d %s" % (v, k) for k, v in pre["counts"].items() if v) or "not run", steps)
    hw = "box %s kernel %s, MemAvailable %s GiB, NVMe free %s GiB, load1 %s" % (bx.get("hostname"), bx.get("kernel"), _f(bx.get("mem_available_gib")), _f(bx.get("nvme_free_gib")), _f(bx.get("load1")))
    tier = "%s; %s; baseline %s (%s)" % (", ".join(s["step"] for s in rec["steps"]) or "none", rec["minutes"] and "%.1f min actual / %.1f min estimated" % (rec["minutes"]["actual"], rec["minutes"]["estimated"]),
                                          rec["baseline"]["mode"], rec["baseline"]["reason"][:70])
    parts = []
    for c in rec["cases"]:
        if c.get("lo") is None and c.get("value") is not None:
            parts.append("%s %s %.1f (%+.2f%% vs known answer, n=%d)" % (c["arm"], c["case"], c["value"], c["pct_vs_base"], c["n"]))
        else:
            iv = "" if c.get("lo") is None else " [%+.1f, %+.1f]" % (c["lo"], c["hi"])
            parts.append("%s %s %+.1f%%%s n=%d" % (c["arm"], c["case"], c["pct_vs_base"], iv, c["n"]))
    result = "; ".join(parts) or "no per-case values (%s)" % rec["verdict"]
    q = ["%s: %s" % (a, d["quality"]) for a, d in rec["decisions"].items() if "quality" in d]
    kills = ["kill hit %s/%s ratio %s (%s)" % (k["arm"], k["case"], k["observed_ratio"], k["effect"]) for k in rec.get("kill_hits", [])]
    exact = "; ".join(q + kills) or "n/a"
    verdict = "%s: %s" % (rec["verdict"], rec["why"])
    per_arm = ["%s %s" % (a, d.get("final", d.get("screen", "-"))) for a, d in rec["decisions"].items()]
    if per_arm:
        verdict += " [" + ", ".join(per_arm) + "]"
    archive = ", ".join(os.path.basename(s) for s in rec["sources"]) + (", " if rec["sources"] else "") + "results/dg/%s.json" % rec["id"]
    return "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % tuple(cell(x) for x in (tid, rec["finished"][:10], item, test, hw, tier, result, exact, verdict, archive))


def _f(v):
    return "?" if v is None else ("%.1f" % v if isinstance(v, (int, float)) else str(v))


def main(argv):
    if len(argv) < 2 or argv[1] == "selftest":
        return selftest()
    first, paths = None, []
    i = 1
    while i < len(argv):
        if argv[i] == "--first-id":
            first = int(argv[i + 1])
            i += 2
        else:
            paths.append(argv[i])
            i += 1
    for k, p in enumerate(paths):
        rec = json.load(open(p))
        print(render(rec, "T-%d" % (first + k) if first else "T-????"))
    return 0


def selftest():
    rec = {"schema": "record/1", "id": "x", "card_id": "x", "started": "2026-12-07 01:00:00", "finished": "2026-12-07 01:40:00", "verdict": "KEEP", "why": "per arm: fa=KEEP",
           "rule_text": "owner rule text here for the test", "provenance": {"exe_path": "/e", "exe_sha1": "ab" * 20, "preset_path": None, "preset_sha1": None, "rocm_root": "/opt/rocm/core-10.2",
                                                                              "hipblaslt_key": "100500", "engine_ref": "dev@abc", "box": {"hostname": "box", "kernel": "6.8", "mem_available_gib": 50.0}, "card_sha1": "cd" * 20},
           "arms": [], "cases": [{"arm": "fa", "case": "long64k.pf", "metric": "prompt_tps", "n": 2, "pct_vs_base": 63.7, "lo": 62.0, "hi": 65.0, "unit": "u"}], "decisions": {"fa": {"screen": "KEEP-CANDIDATE", "quality": "PASS", "final": "KEEP"}},
           "baseline": {"mode": "stored", "key": "k", "trusted": True, "reason": "canary within tolerance"}, "preflight": {"verdict": "PASS", "counts": {"PASS": 20, "WARN": 1, "FAIL": 0}, "findings": []},
           "steps": [{"step": "screen", "rc": 0, "tool": "stub"}], "sources": ["/r/x.screen.jsonl"], "minutes": {"estimated": 24.0, "actual": 22.5}}
    row = render(rec, "T-9999")
    assert row.startswith("| T-9999 | 2026-12-07 |") and row.count(" | ") == 9, row
    assert "fa long64k.pf +63.7% [+62.0, +65.0] n=2" in row and "fa: PASS" in row and "x.screen.jsonl" in row
    assert "|" not in cell("a|b")
    print("render_ledger selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
