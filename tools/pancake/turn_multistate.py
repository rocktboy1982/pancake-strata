#!/usr/bin/env python3
"""turn_multistate.py - LEADS.md B36 (multi-state prefix store), offline on the served turn log (numbers only, no text).

Question: how often does a COLD agent turn (reads more than half of its prompt) belong to a conversation that an
earlier turn already read, and how many other conversations were served in between?  A store of N parked states
(LRU by conversation) would turn exactly the re-reads with stack distance <= N warm.  The grouping is the rule of
replay_turns.plan_from_rows (a request of >= --conv-min tokens extends the open conversation whose last prompt it can
grow from).  Saved time = tokens that the parked state would hold x the log's prompt ms per read token (--ms-per-1k).
What the log cannot show: a shared prefix between two DIFFERENT conversations (no text); that part is only bounded by
--shared-tokens (the system prompt both start with), counted for the first turn of each conversation.

    python tools/pancake/turn_multistate.py pancake-turns.jsonl [--slots 1,2,4,8] [--conv-min 8192] [--max-growth 16384]
                                            [--ms-per-1k 426] [--shared-tokens 0] [--agent-only] [--json OUT.json]
    python -m pytest -q tools/pancake/test_turn_multistate.py
"""
import argparse
import json


def load(path):
    rows = []
    for line in open(path, errors="replace"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("prompt_total") is not None and r.get("time") is not None:
            rows.append(r)
    rows.sort(key=lambda r: r["time"])
    return rows


def is_agent(r, agent_max_new=4096):
    """turn_budget.py's heuristic: an agent client sends a large max_new, the benchmark cases 24 to 1024."""
    return (r.get("max_new") or 0) >= agent_max_new or (r.get("temperature") not in (None, 0, 0.0))


def group(rows, conv_min=8192, max_growth=16384):
    """Per agent turn: dict(conv, first, tot, reused, out, ms, gen_after).  Side requests (< conv_min) are skipped."""
    convs, out_rows = [], []
    for r in rows:
        tot = int(r["prompt_total"])
        if tot < conv_min:
            continue
        reused = int(r.get("reused") or 0)
        gen = max(1, int(r.get("output_tokens") or 0))
        cands = [c for c in convs if c["last"] <= tot <= c["last"] + c["out"] + max_growth]
        c = max(cands, key=lambda c: c["last"]) if cands else None
        first = c is None
        prev_last = None if first else c["last"] + c["out"]
        if first:
            c = {"id": len(convs), "last": tot, "out": gen}
            convs.append(c)
        out_rows.append({"conv": c["id"], "first": first, "tot": tot, "reused": reused, "out": gen,
                         "ms": float(r.get("prompt_ms") or 0.0), "prev_state": prev_last})
        c["last"], c["out"] = tot, gen
    return out_rows


def analyse(turns, slots=(1, 2, 4, 8), ms_per_1k=426.0, cold_share=0.5, shared_tokens=0):
    """LRU stack over conversations.  A cold re-read with stack distance d (distinct other conversations since the
    conversation's last turn) is saved by every store with more than d slots; the saving is the tokens the parked state
    holds (prev_state, at most the prompt) minus what was reused anyway."""
    stack, res = [], {n: {"hit": 0, "saved_tokens": 0} for n in slots}
    cold = [t for t in turns if t["reused"] < cold_share * t["tot"]]
    dist_hist, first_cold, rereads = {}, 0, 0
    all_ms = sum(t["ms"] for t in turns)
    cold_ms = 0.0
    for t in turns:
        c = t["conv"]
        d = stack.index(c) if c in stack else None
        is_cold = t["reused"] < cold_share * t["tot"]
        if is_cold and t["first"]:
            first_cold += 1
        if is_cold and not t["first"]:
            rereads += 1
            cold_ms += t["ms"]
            dist_hist[d] = dist_hist.get(d, 0) + 1
            hold = min(t["prev_state"] or 0, t["tot"]) - t["reused"]
            for n in slots:
                if d is not None and d < n:       # d = 0 would be the live slot itself: still counted as a slot-1 hit
                    res[n]["hit"] += 1
                    res[n]["saved_tokens"] += max(hold, 0)
        if c in stack:
            stack.remove(c)
        stack.insert(0, c)
    for n in slots:
        res[n]["saved_s"] = res[n]["saved_tokens"] * ms_per_1k / 1e6
    return {"agent_turns": len(turns), "conversations": len({t["conv"] for t in turns}), "cold_turns": len(cold),
            "cold_first_turns": first_cold, "cold_rereads": rereads, "reread_prompt_s": cold_ms / 1000.0,
            "agent_prompt_s": all_ms / 1000.0, "distance_hist": {str(k): v for k, v in sorted(dist_hist.items(), key=lambda kv: (kv[0] is None, kv[0]))},
            "slots": {str(n): res[n] for n in slots},
            "shared_prefix_bound_s": first_cold * shared_tokens * ms_per_1k / 1e6}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--slots", default="1,2,4,8")
    ap.add_argument("--conv-min", type=int, default=8192)
    ap.add_argument("--max-growth", type=int, default=16384)
    ap.add_argument("--ms-per-1k", type=float, default=426.0)
    ap.add_argument("--shared-tokens", type=int, default=0)
    ap.add_argument("--agent-only", action="store_true", help="keep agent-like turns only (max_new >= 4096): the benchmark cases are cold by design")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rows = load(a.log)
    if a.agent_only:
        rows = [r for r in rows if is_agent(r)]
    turns = group(rows, a.conv_min, a.max_growth)
    rep = analyse(turns, tuple(int(x) for x in a.slots.split(",")), a.ms_per_1k, shared_tokens=a.shared_tokens)
    print(json.dumps(rep, indent=1))
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
