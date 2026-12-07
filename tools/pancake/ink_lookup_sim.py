#!/usr/bin/env python3
"""ink_lookup_sim.py - offline simulator of STRATA_INK_LOOKUP (prompt-lookup drafts for the Inkling serve loop).

The engine switch (engine/src/inkling2/ink_lookup.h, hooked in ink_serve.h) drafts from the request's own history: the continuation of the most recent earlier occurrence
of the last N tokens.  Whether that pays depends only on the TEXT (how much of the answer is copied from the prompt or from earlier output), not on the GPU, so it can be
simulated on real prompt+answer token ids before any box time is spent.  The algorithm here is the same as the C++ (same index rule, same cool-off governor, same step
loop as the serve loop: the anchor is the last token of the history, a window verifies the drafts, the longest correct prefix is accepted and the target adds one token).

Input (one of):
  --ids FILE --prompt-len P     one comma / whitespace separated id list, the first P ids are the prompt, the rest is the answer (what the target produced)
  --tail-gen-out FILE           the engine's --tail-gen-out file: lines  L<prompt_len> TAB <ids of prompt+answer> [TAB ...]
  --selftest                    synthetic checks, no input

The answer must be the target's own greedy answer for the prompt (a drafted token is accepted exactly when it equals the answer's next token, which is what greedy verify does).

Cost model (an ESTIMATE, the same constants as ink_lookup.h lookup_window_cost; replace them with measured numbers when the box has them):
  plain step                 = 1.0
  verify window of M rows    = 1 + (U(M)/U(1) - 1) * share_experts,   U(M) = 128 (1 - (1 - 8/128)^M),  share_experts = 0.15   (reproduces the ink-cap model 1.56 / 1.76 / 2.07 at M = 5 / 8 / 12)
  neural draft call          = draft_ms / plain_ms = 3.4 / 14.0 = 0.24   (the 3.4 ms is the comment in ink_hip_backend df2_draft; the 14 ms is the measured plain step, T-2110)
Reported speedups are against plain decoding of the same answer.  'lookup only' runs a plain step on every miss; 'lookup + neural' runs a neural window on every miss with the mean
accepted drafts per window given by --neural-accept (UNKNOWN until measured: no default is claimed, the column is printed only when the option is given).
"""
import argparse
import re
import sys

KEY_MATCH_DEFAULT = 4
COOL_AFTER = 2
COOL_STEPS = 16


def window_cost(rows, share=0.15):
    if rows <= 1:
        return 1.0
    um = 128.0 * (1.0 - (1.0 - 8.0 / 128.0) ** rows)
    u1 = 128.0 * (1.0 - (1.0 - 8.0 / 128.0))
    return 1.0 + (um / u1 - 1.0) * share


class Index:
    """Same rule as LookupIndex: n-gram (ending at i, with a successor) -> most recent end position."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.end = {}
        self.next = 0
        self.seen = 0
        self.n = 0

    def sync(self, hist, n):
        if n != self.n or len(hist) < self.seen:
            self.reset()
        self.n = n
        self.seen = len(hist)
        while self.next + 1 < len(hist):
            if self.next + 1 >= n:
                self.end[tuple(hist[self.next + 1 - n:self.next + 1])] = self.next
            self.next += 1

    def draft(self, hist, n, max_draft):
        sz = len(hist)
        if n < 1 or max_draft < 1 or sz < n + 1:
            return []
        self.sync(hist, n)
        e = self.end.get(tuple(hist[sz - n:]))
        if e is None or e + 1 >= sz:
            return []
        avail = sz - 1 - e
        k = min(avail, max_draft)
        return hist[e + 1:e + 1 + k]


class Gov:
    def __init__(self):
        self.zero = 0
        self.cool = 0

    def allow(self):
        if self.cool > 0:
            self.cool -= 1
            return False
        return True

    def feedback(self, accepted):
        if accepted > 0:
            self.zero = 0
            return
        self.zero += 1
        if self.zero >= COOL_AFTER:
            self.zero = 0
            self.cool = COOL_STEPS


def simulate(prompt, answer, n=KEY_MATCH_DEFAULT, max_draft=6, share=0.15, neural_accept=None, draft_cost=0.24, use_gov=True):
    """Walk the answer the way the serve loop does.  Returns a dict of counters and modelled costs."""
    hist = list(prompt)
    if not answer:
        return None
    hist.append(answer[0])                       # the first token comes from the prefill step; it is the anchor
    t = 1                                        # answer[t:] still to produce
    idx, gov = Index(), Gov()
    steps = hits = drafted = accepted_tot = zero_w = paused = 0
    cost_plain = float(len(answer))              # plain decoding: one unit per token (the first token is free in every mode: prefill)
    cost_plain -= 1.0
    cost_lookup = 0.0                            # lookup, plain step on a miss
    cost_neural_miss = 0.0                       # lookup, neural window on a miss
    tok_in_hits = 0
    miss_steps = 0
    while t < len(answer):
        steps += 1
        d = []
        if use_gov and not gov.allow():
            paused += 1
        else:
            d = idx.draft(hist, n, min(max_draft, len(answer) - t - 1)) if len(answer) - t - 1 > 0 else []
        if d:
            hits += 1
            acc = 0
            for i, tok in enumerate(d):
                if t + i < len(answer) and tok == answer[t + i]:
                    acc += 1
                else:
                    break
            # the window verifies d; emitted = acc drafts + the target's own next token
            emit = min(acc + 1, len(answer) - t)
            drafted += len(d)
            accepted_tot += acc
            if acc == 0:
                zero_w += 1
            if use_gov:
                gov.feedback(acc)
            c = window_cost(1 + len(d), share)
            cost_lookup += c
            cost_neural_miss += c
            tok_in_hits += emit
        else:
            emit = 1
            miss_steps += 1
            cost_lookup += 1.0
            if neural_accept is not None:
                m = max(1, int(round(neural_accept))) + 1
                emit_n = neural_accept + 1.0
                cost_neural_miss += (draft_cost + window_cost(m, share)) * (1.0 / emit_n)   # per emitted token, spread over emit_n tokens
                emit = 1                                                                      # the loop advances by one token; cost is charged per token
            else:
                cost_neural_miss += 1.0
        for i in range(emit):
            hist.append(answer[t + i])
        t += emit
    out = dict(answer_tokens=len(answer), steps=steps, hits=hits, drafted=drafted, accepted=accepted_tot, zero_windows=zero_w, paused=paused,
               tokens_in_hits=tok_in_hits, miss_steps=miss_steps,
               speedup_lookup_only=(cost_plain / cost_lookup) if cost_lookup > 0 else 1.0)
    if neural_accept is not None:
        # neural-only reference: every step a neural window producing neural_accept + 1 tokens
        m = max(1, int(round(neural_accept))) + 1
        cost_neural_only = (len(answer) - 1) / (neural_accept + 1.0) * (draft_cost + window_cost(m, share))
        out["speedup_neural_only"] = cost_plain / cost_neural_only
        out["speedup_lookup_plus_neural"] = cost_plain / cost_neural_miss if cost_neural_miss > 0 else 1.0
    return out


def read_ids(text):
    return [int(x) for x in re.split(r"[,\s]+", text.strip()) if x != ""]


def selftest():
    bad = 0

    def chk(c, what):
        nonlocal bad
        if not c:
            print("FAIL:", what)
            bad += 1
    # the vector of ink_lookup_test.cpp
    ix = Index()
    chk(ix.draft([1, 2, 3, 4, 5, 6, 1, 2, 3], 3, 6) == [4, 5, 6, 1, 2, 3], "C++ test vector: continuation to the end of the history")
    chk(Index().draft([7, 8, 9, 100, 7, 8, 9, 200, 300, 7, 8, 9], 3, 3) == [200, 300, 7], "most recent occurrence wins")
    chk(Index().draft([9, 9, 9, 9, 9, 9], 2, 7) == [9], "periodic: cut at the end of the history")
    chk(Index().draft([1, 2, 3, 4], 3, 4) == [], "no earlier occurrence")
    chk(abs(window_cost(5) - 1.56) < 0.06 and abs(window_cost(8) - 1.76) < 0.06 and abs(window_cost(12) - 2.07) < 0.10, "window model reproduces ink-cap 1.56 / 1.76 / 2.07")
    # a pure copy: prompt = block, answer = the same block: lookup finds it after n tokens
    import random
    rnd = random.Random(5)
    block = [rnd.randrange(1000, 60000) for _ in range(300)]
    r = simulate(block, block, n=4, max_draft=6)
    chk(r["accepted"] >= 250 and r["zero_windows"] == 0, "a verbatim copy is accepted almost entirely (%s)" % r)
    chk(r["speedup_lookup_only"] > 2.0, "a verbatim copy is worth > 2x under the window model (%.2f)" % r["speedup_lookup_only"])
    # unrelated answer: no hits (random ids from a huge alphabet) and no slowdown
    other = [rnd.randrange(100000, 200000) for _ in range(300)]
    r = simulate(block, other, n=4, max_draft=6)
    chk(r["hits"] == 0 and abs(r["speedup_lookup_only"] - 1.0) < 1e-9, "no overlap: no hit, speed 1.0")
    # a copy with an edit every 12 tokens: hits continue after each edit once n tokens re-match
    edited = []
    for i, tkn in enumerate(block):
        edited.append(tkn if i % 12 else 70000 + i)
    r = simulate(block, edited, n=4, max_draft=6)
    chk(r["hits"] > 20 and r["accepted"] > 100, "a copy with edits still hits (%s)" % r)
    # wrong drafts must trigger the cool-off: a prompt full of a repeated n-gram followed by different tokens each time
    p = []
    for i in range(80):
        p += [11, 12, 13, 14, 1000 + i, 2000 + i]
    a = []
    for i in range(60):
        a += [11, 12, 13, 14, 5000 + i, 6000 + i]
    r1 = simulate(p, a, n=4, max_draft=6, use_gov=True)
    r2 = simulate(p, a, n=4, max_draft=6, use_gov=False)
    chk(r1["paused"] > 0 and r1["zero_windows"] <= r2["zero_windows"], "the cool-off pauses after empty windows (%d paused, %d vs %d empty windows)" % (r1["paused"], r1["zero_windows"], r2["zero_windows"]))
    chk(r1["speedup_lookup_only"] >= r2["speedup_lookup_only"] - 1e-9, "the cool-off never hurts on a misleading prompt")
    # reading helpers
    chk(read_ids("1,2, 3\n4") == [1, 2, 3, 4], "id list parser")
    print("ink_lookup_sim selftest: " + ("ok" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


def load_cases(args):
    cases = []
    if args.ids:
        ids = read_ids(open(args.ids).read())
        if args.prompt_len <= 0 or args.prompt_len >= len(ids):
            sys.exit("--prompt-len must be in 1..%d" % (len(ids) - 1))
        cases.append((args.ids, ids[:args.prompt_len], ids[args.prompt_len:]))
    if args.tail_gen_out:
        for ln in open(args.tail_gen_out):
            f = ln.rstrip("\r\n").split("\t")
            if len(f) < 2 or not f[0].startswith("L"):
                continue
            p = int(f[0][1:])
            ids = read_ids(f[1])
            if 0 < p < len(ids):
                cases.append((f[0], ids[:p], ids[p:]))
    return cases


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids")
    ap.add_argument("--prompt-len", type=int, default=0)
    ap.add_argument("--tail-gen-out")
    ap.add_argument("--n", default="3,4,5,6", help="n-gram lengths to sweep (comma separated)")
    ap.add_argument("--max-draft", default="3,6", help="drafts per window to sweep")
    ap.add_argument("--share", type=float, default=0.15, help="expert share of the window cost model")
    ap.add_argument("--draft-cost", type=float, default=0.24, help="neural draft call as a fraction of a plain step")
    ap.add_argument("--neural-accept", type=float, default=None, help="mean accepted drafts per neural window (measured elsewhere); enables the lookup+neural and neural-only columns")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    cases = load_cases(a)
    if not cases:
        ap.error("no input (use --ids/--prompt-len, --tail-gen-out or --selftest)")
    print("# ink_lookup_sim: answer = the target's own tokens; model constants share=%.2f draft_cost=%.2f (ESTIMATES, see the docstring)" % (a.share, a.draft_cost))
    hdr = "case n maxd answer hits(%steps) drafted accepted(%) empty paused tok_in_hits(%) lookup_only"
    if a.neural_accept is not None:
        hdr += " neural_only lookup+neural"
    print(hdr)
    for name, prompt, answer in cases:
        for n in [int(x) for x in a.n.split(",")]:
            for md in [int(x) for x in a.max_draft.split(",")]:
                r = simulate(prompt, answer, n=n, max_draft=md, share=a.share, neural_accept=a.neural_accept, draft_cost=a.draft_cost)
                if r is None:
                    continue
                row = "%s %d %d %d %d(%.0f%%) %d %d(%.0f%%) %d %d %d(%.0f%%) x%.2f" % (
                    name, n, md, r["answer_tokens"], r["hits"], 100.0 * r["hits"] / max(1, r["steps"]), r["drafted"], r["accepted"],
                    100.0 * r["accepted"] / max(1, r["drafted"]), r["zero_windows"], r["paused"], r["tokens_in_hits"],
                    100.0 * r["tokens_in_hits"] / max(1, r["answer_tokens"]), r["speedup_lookup_only"])
                if a.neural_accept is not None:
                    row += " x%.2f x%.2f" % (r["speedup_neural_only"], r["speedup_lookup_plus_neural"])
                print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
