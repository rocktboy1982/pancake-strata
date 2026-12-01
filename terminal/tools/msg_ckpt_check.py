#!/usr/bin/env python3
"""msg_ckpt_check.py: does STRATA_MSG_CKPT_TAIL change the model's answer?  (LEADS.md Part X X8; engine/tests/program/message_cut_test.cpp names this tool.)

Why: text identity cannot decide it.  On this model two starts of the same build already differ in many replies (TEST_LEDGER.md T-1750), so a replay that compares
generated text says nothing.  This tool compares what the model would SAY: the FP32 head log-probabilities of the first N forced reply tokens (teacher forcing, the
engine's own STRATA_FOLLOW / STRATA_FOLLOW_DIR / STRATA_FOLLOW_LOGPOS path of force_check.py), after the prompt was read three ways:

  A  cold      --prompt-cache 0: nothing is reused, no checkpoint.  Every request is sent TWICE in the same start: the second is the noise floor (cold against cold).
  R  reuse     the preset's own cache settings, STRATA_MSG_CKPT_TAIL unset: the turns reuse the live conversation / the periodic checkpoints as always.
  B  tail      the same start as R with STRATA_MSG_CKPT_TAIL=<N> (4096): the read also checkpoints in front of the last (transient) message.

The conversation is the replay harness's own plan_multiturn conversation S (tools/pancake/replay_turns.py: 9K tokens growing by 1,200 a turn, every turn after the
first ends with a transient last message the next turn drops), built as TOKEN IDS with the server's tokenizer and chat template and sent to the engine's stdin protocol
(GEN), so no HTTP server, no sampling and no drafter are involved (drafting flags are dropped; --keep-drafter keeps them).  The forced reply is one fixed 64-token text
for every turn and every start.  Turn 0 is cold in every start (A against B on it measures the start-to-start noise); turn 1 is the first turn that reuses (its read is
where the checkpoint lands inside the same prompt read: r603's request 2); later turns reuse the previous ones.

Per request and per pair the tool prints: positions compared, max and mean |log p(forced)| difference, argmax flips (positions where the two arms' argmax tokens differ).

  PASS    for every reusing turn of B against A: flips == 0 and max |dlogp| <= bound, where bound = max(2 x the largest of the two noise floors, --abs-floor);
          the floors are A against A (same start, same prompt twice) and A against B on the cold turn 0 (two starts).  --abs-floor (default 0.02) is the rounding
          that a different chunking of the same read always has (a read split at a checkpoint sums in another order); a floor of exactly 0 would FAIL a split read.
  FAIL    otherwise (the offending requests are listed)
  INERT   B never printed the engine's line `message checkpoint (STRATA_MSG_CKPT_TAIL) at ..`, or a reusing turn of B / R reused nothing: the run says nothing.
  R against A is printed as a reference: the same bound; if R fails too, reuse itself moves the answer (not this switch).

  msg_ckpt_check.py run    --preset P.json [--tail 4096] [--turns 4] [--n 64] [--out DIR] [--abs-floor 0.02] [--keep-drafter]     (needs the box: three engine starts)
  msg_ckpt_check.py run    --spec S.json --base-arm base --cand-arm plus-msg-ckpt-tail ...                                     (arm env / args of an abtest spec)
  msg_ckpt_check.py compare DIR [--abs-floor 0.02]       the verdict again from the saved rows of a run
  msg_ckpt_check.py selftest                              the statistics and the parsing on synthetic rows (no engine)
Exit code: 0 PASS, 1 FAIL, 2 INERT or an error.
"""
import argparse
import json
import math
import os
import pathlib
import re
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]                          # terminal/tools -> terminal -> the repository
sys.path.insert(0, str(HERE))

DRAFT_DROP_VALUE = {"--draft", "--draft-model", "--draft-fallback", "--mtp-draft-vocab", "--spec", "--draft-conf", "--draft-cap", "--mtp", "--spec-min-p",
                    "--suffix-draft"}
CKPT_LINE = re.compile(r"message checkpoint \(STRATA_MSG_CKPT_TAIL\) at (\d+) \(read from (\d+), prompt (\d+)\)")
PROMPT_LINE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+")


# ------------------------------------------------------------------------------------------------ pure parts (unit tested)
def prompt_key(ids):
    """FNV-1a 64 over the prompt ids, 16 hex digits: the name generate.cpp gives a STRATA_FOLLOW_DIR file."""
    h = 1469598103934665603
    for t in ids:
        h ^= int(t) & 0xFFFFFFFFFFFFFFFF
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def parse_rows(lines):
    """STRATA_LOGPOS rows -> {position: (forced token, logp(forced), argmax, logp(argmax))}"""
    out = {}
    for ln in lines:
        f = ln.rstrip("\n").split("\t")
        if len(f) < 5:
            continue
        try:
            out[int(f[0])] = (int(f[1]), float(f[2]), int(f[3]), float(f[4]))
        except ValueError:
            continue
    return out


def compare_rows(a, b):
    """two requests' rows -> {n, max, mean, flips, tok_mismatch}: |logp(forced)| differences and argmax flips over the positions both have"""
    pos = sorted(set(a) & set(b))
    d = [abs(a[p][1] - b[p][1]) for p in pos]
    return {"n": len(pos), "max": max(d) if d else float("nan"), "mean": sum(d) / len(d) if d else float("nan"),
            "flips": sum(1 for p in pos if a[p][2] != b[p][2]), "tok_mismatch": sum(1 for p in pos if a[p][0] != b[p][0])}


def bound_of(floors, abs_floor, factor=2.0):
    fl = [f for f in floors if f == f]
    return max(factor * (max(fl) if fl else 0.0), abs_floor)


def verdict(cmp_by_turn, floors, abs_floor, reusing):
    """cmp_by_turn: {turn: compare_rows result of B against A}; reusing: the turns that really reused in B -> (PASS | FAIL, bound, [offenders])"""
    bound = bound_of(floors, abs_floor)
    bad = []
    for t in sorted(cmp_by_turn):
        if t not in reusing:
            continue
        c = cmp_by_turn[t]
        if c["n"] == 0 or c["flips"] > 0 or not (c["max"] <= bound) or c["tok_mismatch"] > 0:
            bad.append((t, c))
    return ("FAIL" if bad else "PASS"), bound, bad


def fmt_cmp(c):
    return "n=%d max=%.4g mean=%.4g flips=%d" % (c["n"], c["max"], c["mean"], c["flips"])


# ------------------------------------------------------------------------------------------------ conversation and engine (the box)
def build_prompts(cfg, turns, n_forced):
    """-> [(turn, ids)], forced ids: the plan_multiturn conversation S as token ids (server tokenizer and chat template)"""
    sys.path.insert(0, str(ROOT / "tools" / "pancake"))
    import replay_turns as RT
    bc_tok = cfg.get("tokenizer")
    counter = RT.Counter(bc_tok, effort_end=cfg.get("effort_position", "end") == "end")
    if not counter.exact:
        raise SystemExit("msg_ckpt_check: the tokenizer and chat template did not load (%s): ids would be a guess" % counter.why)
    corpus = RT.Corpus(RT.ROOT / "engine")
    convs = RT.Conversations(counter, corpus)
    plan = [e for e in RT.plan_multiturn(gap_s=0.0) if e["conv"] == "S"][:turns]
    out = []
    for e in plan:
        msgs, _ = convs.build(e)
        out.append((e["turn"], list(counter.pe.encode(counter.render(msgs, False)))))
        convs.placeholder_reply(e)
    text, _ = corpus.take(corpus.start("msg-ckpt-forced"), n_forced + 24, counter.block)
    forced = list(counter.tok.encode(text))[:n_forced]
    if len(forced) < n_forced:
        raise SystemExit("msg_ckpt_check: only %d forced tokens could be built" % len(forced))
    return out, forced


def strip_args(args, keep_drafter):
    out, i = [], 0
    while i < len(args):
        x = args[i]
        if x in ("--serve", "--vision"):
            i += 1
        elif not keep_drafter and x in DRAFT_DROP_VALUE:
            i += 2
        else:
            out.append(x)
            i += 1
    return out


def with_value(args, flag, value):
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2
        else:
            out.append(args[i])
            i += 1
    return out + [flag, str(value)]


def run_start(label, cfg, args, env, requests, forced, outdir, n_forced):
    """One engine start: `requests` = [(turn, ids)] in order -> ({request index: rows}, log text).  The forced continuation is keyed by the prompt (STRATA_FOLLOW_DIR)."""
    import force_check as FC
    fdir = outdir / (label + ".follow")
    fdir.mkdir(parents=True, exist_ok=True)
    for _, ids in requests:
        (fdir / (prompt_key(ids) + ".txt")).write_text(",".join(map(str, forced)) + "\n")
    lp = outdir / (label + ".logpos.tsv")
    if lp.exists():
        lp.unlink()
    env = dict(env)
    env.update({"STRATA_FOLLOW_DIR": str(fdir), "STRATA_FOLLOW_LOGPOS": str(lp), "STRATA_LOGPOS_TOPK": "2"})
    log = outdir / (label + ".engine.log")
    eng = FC.Engine(cfg, FC.fresh_profile(cfg, args, str(outdir / label)), env, str(log))

    def nlines():
        try:
            return sum(1 for _ in open(lp))
        except OSError:
            return 0
    rows = {}
    try:
        if not eng.ready():
            raise SystemExit("msg_ckpt_check: the engine of start %s ended before READY, see %s" % (label, log))
        for k, (turn, ids) in enumerate(requests):
            n0 = nlines()
            toks, _ = eng.gen(ids, n_forced)
            for _ in range(50):                       # the rows are written by the engine's own stream: wait until they stop growing
                time.sleep(0.1)
                n1 = nlines()
                if n1 - n0 >= n_forced // 2:
                    time.sleep(0.2)
                    n1 = nlines()
                    break
            lines = open(lp).read().splitlines()[n0:n1]
            rows[k] = parse_rows(lines)
            print("[%s] request %d (turn %d, %d prompt tokens): %d rows" % (label, k, turn, len(ids), len(rows[k])), flush=True)
            if len(rows[k]) < n_forced // 2:
                raise SystemExit("msg_ckpt_check: request %d scored only %d positions (STRATA_FOLLOW_DIR not in this build, or the drafter flags are still on?)" % (k, len(rows[k])))
    finally:
        eng.close()
    return rows, open(log, errors="replace").read()


def log_facts(text):
    """-> (message checkpoint lines [(at, read_from, prompt)], per request reused tokens [..])"""
    return [tuple(int(x) for x in m.groups()) for m in CKPT_LINE.finditer(text)], [int(m.group(2)) for m in PROMPT_LINE.finditer(text)]


def load_config(a):
    if a.spec:
        sys.path.insert(0, str(ROOT / "tools" / "pancake"))
        import abtest
        spec = json.load(open(a.spec))
        base = spec["base"] if os.path.isabs(spec["base"]) else str(ROOT / spec["base"])

        def make(arm_name):
            p = pathlib.Path(a.out) / (arm_name + ".cfg.json")
            return abtest.make_config(base, spec["arms"][arm_name], str(p))
        return make(a.base_arm), make(a.cand_arm)
    cfg = json.load(open(a.preset, encoding="utf-8-sig"))
    sys.path.insert(0, str(ROOT / "tools" / "pancake"))
    try:
        import abtest
        cfg = json.loads(abtest.render_preset(json.dumps(cfg)))
    except Exception:  # noqa: BLE001 - a preset with no placeholders needs no rendering
        pass
    cand = json.loads(json.dumps(cfg))
    cand.setdefault("env", {})["STRATA_MSG_CKPT_TAIL"] = str(a.tail)
    return cfg, cand


def cmd_run(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base_cfg, cand_cfg = load_config(a)
    prompts, forced = build_prompts(base_cfg, a.turns, a.n)
    print("conversation: %s tokens (turn: prompt length), forced reply %d tokens" % (", ".join("%d: %d" % (t, len(i)) for t, i in prompts), len(forced)), flush=True)
    args_base = strip_args(list(base_cfg["args"]), a.keep_drafter)
    args_cand = strip_args(list(cand_cfg["args"]), a.keep_drafter)
    env_base = dict(base_cfg.get("env", {}))
    env_cand = dict(cand_cfg.get("env", {}))
    if "STRATA_MSG_CKPT_TAIL" not in env_cand:
        raise SystemExit("msg_ckpt_check: the candidate arm has no STRATA_MSG_CKPT_TAIL in its env")
    env_base.pop("STRATA_MSG_CKPT_TAIL", None)
    # A: cold, each prompt twice in a row (the second is the same-start noise floor)
    reqs_a = [(t, ids) for t, ids in prompts for _ in (0, 1)]
    rows_a, log_a = run_start("A", base_cfg, with_value(args_base, "--prompt-cache", 0), env_base, reqs_a, forced, out, a.n)
    rows_r, log_r = run_start("R", base_cfg, args_base, env_base, prompts, forced, out, a.n)
    rows_b, log_b = run_start("B", cand_cfg, args_cand, env_cand, prompts, forced, out, a.n)
    json.dump({"turns": [t for t, _ in prompts], "A": {str(k): {str(p): v for p, v in r.items()} for k, r in rows_a.items()},
               "R": {str(k): {str(p): v for p, v in r.items()} for k, r in rows_r.items()},
               "B": {str(k): {str(p): v for p, v in r.items()} for k, r in rows_b.items()},
               "ckpt_B": log_facts(log_b)[0], "reused_A": log_facts(log_a)[1], "reused_R": log_facts(log_r)[1], "reused_B": log_facts(log_b)[1],
               "n": a.n, "tail": a.tail}, open(out / "rows.json", "w"))
    return report(out, a.abs_floor)


def load_saved(out):
    d = json.load(open(pathlib.Path(out) / "rows.json"))

    def conv(x):
        return {int(k): {int(p): tuple(v) for p, v in r.items()} for k, r in x.items()}
    return d, conv(d["A"]), conv(d["R"]), conv(d["B"])


def report(out, abs_floor):
    d, rows_a, rows_r, rows_b = load_saved(out)
    turns = d["turns"]
    # A holds each turn twice: requests 2i and 2i+1; R and B hold each turn once: request i
    floors, lines = [], []
    for i, t in enumerate(turns):
        f = compare_rows(rows_a[2 * i], rows_a[2 * i + 1])
        floors.append(f["max"])
        lines.append("turn %d  A against A (same start, cold twice)   %s" % (t, fmt_cmp(f)))
    start_floor = compare_rows(rows_a[0], rows_b[0])      # turn 0 is cold in every start: two starts
    floors.append(start_floor["max"])
    print("\n".join(lines))
    print("turn %d  A against B (cold in both: two starts)       %s" % (turns[0], fmt_cmp(start_floor)))
    cmp_b, cmp_r = {}, {}
    for i, t in enumerate(turns):
        if i == 0:
            continue
        cmp_b[t] = compare_rows(rows_a[2 * i], rows_b[i])
        cmp_r[t] = compare_rows(rows_a[2 * i], rows_r[i])
        print("turn %d  A against R (reuse, no tail, reference)      %s" % (t, fmt_cmp(cmp_r[t])))
        print("turn %d  A against B (reuse + STRATA_MSG_CKPT_TAIL)   %s" % (t, fmt_cmp(cmp_b[t])))
    reused_b, reused_r = d.get("reused_B", []), d.get("reused_R", [])
    reusing_b = {t for i, t in enumerate(turns) if i > 0 and i < len(reused_b) and reused_b[i] > 0}
    reusing_r = {t for i, t in enumerate(turns) if i > 0 and i < len(reused_r) and reused_r[i] > 0}
    ck = d.get("ckpt_B", [])
    print("B: reused tokens per request %s; message checkpoints %s" % (reused_b, ck))
    print("R: reused tokens per request %s" % (reused_r,))
    if not ck or not reusing_b:
        print("INERT: B printed no `message checkpoint (STRATA_MSG_CKPT_TAIL)` line or no reusing turn reused anything: the run says nothing about the switch")
        return 2
    v, bound, bad = verdict(cmp_b, floors, abs_floor, reusing_b)
    vr, _, _ = verdict(cmp_r, floors, abs_floor, reusing_r)
    print("bound = max(2 x largest noise floor %.4g, abs floor %.4g) = %.4g; reference R against A: %s" % (max([f for f in floors if f == f] or [0.0]), abs_floor, bound, vr))
    for t, c in bad:
        print("  offender: turn %d  %s (tokens that differ from the forced ones: %d)" % (t, fmt_cmp(c), c["tok_mismatch"]))
    print("%s: STRATA_MSG_CKPT_TAIL=%s on %d reusing turn(s): flips %d, worst |dlogp| %.4g against bound %.4g" % (
        v, d.get("tail"), len(reusing_b), sum(c["flips"] for c in cmp_b.values()), max([c["max"] for c in cmp_b.values()] or [float("nan")]), bound))
    return 0 if v == "PASS" else 1


# ------------------------------------------------------------------------------------------------ selftest
def selftest():
    ids = [1, 2, 3, 248046]
    assert prompt_key(ids) == prompt_key(list(ids)) and prompt_key(ids) != prompt_key(ids[:-1]) and len(prompt_key(ids)) == 16
    # FNV-1a 64 of nothing is the offset basis; of the byte-sized id 0 it is basis * prime
    assert prompt_key([]) == "%016x" % 1469598103934665603
    assert prompt_key([0]) == "%016x" % ((1469598103934665603 * 1099511628211) & 0xFFFFFFFFFFFFFFFF)
    rows = parse_rows(["10\t5\t-1.5\t5\t-1.5\t1\t0\t0\t5:-1.5\t7:-3.0", "bad", "11\t6\t-2.0\t9\t-0.5\t0\t0\t0"])
    assert rows == {10: (5, -1.5, 5, -1.5), 11: (6, -2.0, 9, -0.5)}
    a = {p: (p, -1.0 - 0.01 * p, p, -1.0) for p in range(10)}
    b = {p: (p, -1.0 - 0.01 * p + (0.003 if p % 2 else 0.0), p, -1.0) for p in range(10)}
    c = compare_rows(a, b)
    assert c["n"] == 10 and abs(c["max"] - 0.003) < 1e-9 and c["flips"] == 0 and c["tok_mismatch"] == 0
    flip = dict(b)
    flip[3] = (3, -1.03, 99, -0.9)
    assert compare_rows(a, flip)["flips"] == 1
    assert compare_rows(a, {})["n"] == 0
    # the bound: twice the largest floor, never below the absolute floor
    assert bound_of([0.001, 0.004], 0.02) == 0.02 and abs(bound_of([0.02, float("nan")], 0.005) - 0.04) < 1e-12 and bound_of([], 0.02) == 0.02
    ok = {1: {"n": 64, "max": 0.004, "mean": 0.001, "flips": 0, "tok_mismatch": 0}}
    assert verdict(ok, [0.001], 0.02, {1})[0] == "PASS"
    assert verdict({1: dict(ok[1], flips=1)}, [0.001], 0.02, {1})[0] == "FAIL"           # a flip fails whatever the size
    assert verdict({1: dict(ok[1], max=0.5)}, [0.001], 0.02, {1})[0] == "FAIL"           # beyond the bound
    assert verdict({1: dict(ok[1], n=0, max=float("nan"))}, [0.001], 0.02, {1})[0] == "FAIL"   # nothing compared is not a pass
    assert verdict({1: dict(ok[1], max=0.5)}, [0.001], 0.02, set())[0] == "PASS"         # a turn that did not reuse is not judged here (the caller says INERT)
    text = ("strata serve: message checkpoint (STRATA_MSG_CKPT_TAIL) at 10311 (read from 8820, prompt 10345)\n"
            "strata serve: prompt 10345 tokens = 8820 reused + 1525 read in 700 ms (2178.6 tok/s), 64 generated in 900 ms (71.1 tok/s)\n")
    assert log_facts(text) == ([(10311, 8820, 10345)], [8820])
    assert strip_args(["--serve", "--spec", "4", "--mtp", "x", "--kv", "int8"], False) == ["--kv", "int8"]
    assert strip_args(["--spec", "4", "--kv", "int8"], True) == ["--spec", "4", "--kv", "int8"]
    assert with_value(["--prompt-cache", "3", "--kv", "int8"], "--prompt-cache", 0) == ["--kv", "int8", "--prompt-cache", "0"]
    # a saved run through report(): rows A (each turn twice), R and B (once)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        def req(shift):
            return {str(p): [p, -1.0 - 0.01 * p + shift, p, -1.0] for p in range(64)}
        d = {"turns": [0, 1], "A": {"0": req(0), "1": req(0.001), "2": req(0), "3": req(0.001)}, "R": {"0": req(0), "1": req(0.004)}, "B": {"0": req(0.001), "1": req(0.006)},
             "ckpt_B": [[10311, 8820, 10345]], "reused_A": [0, 0, 0, 0], "reused_R": [0, 8820], "reused_B": [0, 8820], "n": 64, "tail": 4096}
        json.dump(d, open(pathlib.Path(td) / "rows.json", "w"))
        assert report(td, 0.02) == 0
        d["B"]["1"] = {str(p): [p, -1.0 - 0.01 * p + 0.5, p, -1.0] for p in range(64)}
        json.dump(d, open(pathlib.Path(td) / "rows.json", "w"))
        assert report(td, 0.02) == 1
        d["ckpt_B"] = []
        json.dump(d, open(pathlib.Path(td) / "rows.json", "w"))
        assert report(td, 0.02) == 2
    print("msg_ckpt_check selftest: ok")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--preset")
    r.add_argument("--spec")
    r.add_argument("--base-arm", default="base")
    r.add_argument("--cand-arm", default="plus-msg-ckpt-tail")
    r.add_argument("--tail", type=int, default=4096)
    r.add_argument("--turns", type=int, default=4)
    r.add_argument("--n", type=int, default=64)
    r.add_argument("--out", required=True)
    r.add_argument("--abs-floor", type=float, default=0.02)
    r.add_argument("--keep-drafter", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("out")
    c.add_argument("--abs-floor", type=float, default=0.02)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "compare":
        return report(a.out, a.abs_floor)
    if not (a.preset or a.spec):
        raise SystemExit("run needs --preset or --spec")
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
