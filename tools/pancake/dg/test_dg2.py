#!/usr/bin/env python3
"""Tests of dg2.py (plan, compile, spec, stub run), record.schema.json and render_ledger.py.  Run: python3 test_dg2.py (or pytest)"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import card as C                 # noqa: E402
import dg2                       # noqa: E402
import preflight_v2 as P         # noqa: E402
import render_ledger as R        # noqa: E402
import bs_store as BS            # noqa: E402
from test_preflight_v2 import Box, card as load_card, CANON   # noqa: E402

CARDS = ["ornith-pf-route", "q36-fa-stack", "iq2xs-tail4", "canary-v1"]


def rec(arm, rep, short=None, long32k=None, long64k=None, edit=None, start="s"):
    rows = []
    for case, vals, field in (("short", short, "decode_tps"), ("edit", edit, "decode_tps"), ("long32k", long32k, "prompt_tps"), ("long64k", long64k, "prompt_tps")):
        for k, v in enumerate(vals or []):
            rows.append({"case": case, "pass": k, field: v})
    return {"arm": arm, "rep": rep, "rows": rows, "engine_start_id": "%s-%s-%d" % (start, arm, rep)}


def ornith_screen(pfg_short=144.0, pfg_long=585.0):
    return [rec("def", 0, short=[146.0, 146.2, 145.9], long32k=[82.1]), rec("pfg", 0, short=[pfg_short] * 3, long32k=[pfg_long]),
            rec("rq", 0, short=[144.5] * 3, long32k=[571.0]), rec("def-late", 0, short=[146.1, 145.8, 146.0], long32k=[82.0])]


def test_plan_three_cards_with_canary_sharing_and_budget():
    cards = [load_card(n) for n in CARDS]
    pl = dg2.plan(cards, budget_min=300)
    assert pl["cards"] == ["ornith-pf-route", "q36-fa-stack", "iq2xs-tail4"] and pl["canary_cards"] == ["canary-v1"]
    kinds = [e["kind"] for w in pl["windows"] for e in w["starts"]]
    assert kinds.count("canary") == 2                                   # canary-v1's own two arms (q36 dev27, Ornith) + none for the IQ2_XS pack; the pf27 FA card has another exe: no store reuse
    # the default starts of the two cards whose pack has a canary arm are replaced by the canary start
    ids = [a for w in pl["windows"] for e in w["starts"] for a in e["arms"]]
    assert "ornith-pf-route:def" not in ids and "q36-fa-stack:def" in ids and "iq2xs-tail4:ref" in ids      # the FA card runs build-pf27-102: its default must be measured, the dev27 canary cannot vouch for it
    o, cn = load_card("ornith-pf-route"), load_card("canary-v1")
    sub = dg2.plan([o, cn], 300)
    assert sub["minutes_total"] < C.estimate(o)["minutes"] + C.estimate(cn)["minutes"]      # the Ornith default start is replaced by the shared canary start
    assert abs(pl["minutes_total"] - sum(w["minutes"] for w in pl["windows"])) < 0.2
    # window order: grouped by build then pack; canary first inside a window
    for w in pl["windows"]:
        ks = [e["kind"] for e in w["starts"]]
        assert ks == sorted(ks, key=lambda k: {"canary": 0, "candidate": 1, "base": 2, "late-base": 3, "quality-if-keep": 4}[k]), ks
    assert not pl["over_budget"] and dg2.plan(cards, budget_min=20)["over_budget"]
    text = dg2.render_plan(pl, cards, {"ornith-pf-route": "PASS"})
    assert "L0 static preflight" in text and "L4 integration" in text and "QUEUE LINES" in text and "OVER BUDGET" not in text
    assert "OVER BUDGET" in dg2.render_plan(dg2.plan(cards, budget_min=20), cards, {})
    assert len(pl["lines"]) == 3 and all(l.startswith("dg-") for l in pl["lines"])


def test_shared_start_across_cards_and_request_time_fold():
    a = load_card("ornith-pf-route")
    b = json.loads(json.dumps(a))
    b["id"] = "ornith-pf-route-copy"
    b["baseline"]["use_store"] = False
    a["baseline"]["use_store"] = False
    pl = dg2.plan([a, b], 300)
    shared = [e for w in pl["windows"] for e in w["starts"] if len(set(e["cards"])) > 1]
    assert len(shared) == 3 and shared[0]["kind"] in ("base", "candidate")      # def, pfg, rq starts are identical in both cards: ONE start each
    # request-time arm folds into the start that carries it
    c = load_card("ornith-pf-route")
    c["arms"][1]["start_env"] = dict(c["arms"][0]["start_env"])
    c["arms"][1]["request"] = {"mode": "fast"}
    assert len(C.start_groups(c)) == 2 and C.start_groups(c)[0]["shared"]
    assert dg2.to_spec(c)["share_start"] is True


def test_compile_and_spec():
    c = load_card("q36-fa-stack")
    line = dg2.compile_line(c)
    assert line.startswith("dg-q36-fa-stack|1|") and "rd_run.sh build-pf27-102" in line
    sp = dg2.to_spec(c)
    assert sorted(sp["arms"]) == ["def", "fa"] and sp["arms"]["fa"]["env"]["STRATA_Q36_FA"] == "1" and sp["cases"] == ["short", "long32k", "long64k"]
    assert sp["proof"]["fa"][1].endswith("flash kernel") or "WMMA flash kernel" in sp["proof"]["fa"][1]
    o = dg2.to_spec(load_card("ornith-pf-route"))
    assert "def-late" in o["arms"] and o["reps"] == 1


def _box_run(card, script, preflight=True, store=None, mutate=None):
    b = Box()
    try:
        if mutate:
            mutate(b)
        tools = dg2.StubTools(script)
        r = dg2.run_card(card, tools, b.env(), b.d, store=store, preflight=preflight)
        return r, tools, b
    finally:
        b.close()


def test_run_flat_screen_drops_and_record_validates():
    c = load_card("ornith-pf-route")
    flat = [rec("def", 0, short=[146.0] * 3, long32k=[82.1]), rec("pfg", 0, short=[146.0] * 3, long32k=[82.3]), rec("rq", 0, short=[146.1] * 3, long32k=[82.0]), rec("def-late", 0, short=[146.0] * 3, long32k=[82.0])]
    r, tools, _ = _box_run(c, {"screen": flat})
    assert r["verdict"] == "DROP", (r["verdict"], r["why"])
    assert tools.log == ["screen " + tools.log[0].split(" ", 1)[1]]       # no confirm, no quality step after a DROP
    assert "record_errors" not in r, r.get("record_errors")
    assert r["preflight"]["verdict"] in ("PASS", "WARN") and r["provenance"]["exe_sha1"]


def test_run_keep_path_confirm_and_quality():
    c = load_card("ornith-pf-route")
    r, tools, _ = _box_run(c, {"screen": ornith_screen(), "quality": {"pfg": "PASS", "rq": "PASS"}})
    assert r["verdict"] == "KEEP", (r["verdict"], r["why"], r["decisions"])
    assert [s["step"] for s in r["steps"]] == ["screen", "confirm", "quality:one-run-cmp"]
    assert r["decisions"]["pfg"]["final"] == "KEEP" and r["decisions"]["rq"]["screen"] == "KEEP-CANDIDATE"
    assert any(x["arm"] == "pfg" and x["case"] == "long32k.pf" or x["arm"] == "pfg" and x["case"] == "long32k" for x in r["cases"])
    assert "record_errors" not in r, r.get("record_errors")
    # quality REJECT drops, silence stays NEEDS-MORE (never KEEP by silence)
    r2, _, _ = _box_run(c, {"screen": ornith_screen(), "quality": {"pfg": "FAIL", "rq": "FAIL"}})
    assert r2["verdict"] == "DROP"
    r3, _, _ = _box_run(c, {"screen": ornith_screen()})
    assert r3["verdict"] == "NEEDS-MORE" and r3["decisions"]["pfg"]["quality"] == "NEEDS-MORE"


def test_run_kill_criterion_and_preflight_fail_and_screen_rc():
    c = load_card("ornith-pf-route")
    slow_short = ornith_screen(pfg_short=146.0)
    slow_short[2] = rec("rq", 0, short=[130.0] * 3, long32k=[571.0])        # rq short -11%: below the card's 0.95 line, effect 'optional'
    r, _, _ = _box_run(c, {"screen": slow_short, "quality": {"pfg": "PASS", "rq": "PASS"}})
    assert r["kill_hits"] and r["kill_hits"][0]["arm"] == "rq" and r["kill_hits"][0]["effect"] == "optional"
    # inert arm -> PREFLIGHT-FAIL, no tool is called
    c2 = load_card("ornith-pf-route")
    c2["arms"][1]["start_env"]["STRATA_NOT_IN_THE_ENGINE"] = "1"
    r2, tools2, _ = _box_run(c2, {"screen": ornith_screen()})
    assert r2["verdict"] == "PREFLIGHT-FAIL" and tools2.log == [] and "INERT" in r2["why"]
    assert "record_errors" not in r2
    # screen stage rc != 0 -> NEEDS-MORE
    r3, _, _ = _box_run(c, {"screen": [], "screen_rc": 7})
    assert r3["verdict"] == "NEEDS-MORE" and "rc 7" in r3["why"]


def test_canary_ok_and_fail():
    c = load_card("canary-v1")
    ok, _, _ = _box_run(c, {"canary": {"long64k": 641.9, "long32k": 81.4}})
    assert ok["verdict"] == "CANARY-OK" and "record_errors" not in ok, ok.get("record_errors")
    bad, _, _ = _box_run(c, {"canary": {"long64k": 600.0, "long32k": 82.0}})
    assert bad["verdict"] == "CANARY-FAIL" and "q36-default-64k" in bad["why"] and "BOX DRIFT" in bad["canary"]["fail_means"] and "STOP feature verdicts" in bad["canary"]["action"]
    none, _, _ = _box_run(c, {"canary": {}})
    assert none["verdict"] == "CANARY-FAIL" and "no value" in none["why"]
    # the Qwen tolerance is 1% and the Ornith one 3%: 82.1 * 0.97 = 79.6 passes, 641.0 * 0.985 = 631.4 fails
    assert dg2.run_card(c, dg2.StubTools({"canary": {"long64k": 631.0, "long32k": 79.7}}), Box().env(), tempfile.mkdtemp())["verdict"] == "CANARY-FAIL"


def test_stored_baseline_trusted_only_after_canary():
    c = load_card("q36-fa-stack")
    store = tempfile.mkdtemp()
    b = Box()
    try:
        exe_sha = dg2.sha1(b.env().p(c["engine"]["exe"]))
        fields = dict(c["baseline"]["key_fields"], exe_sha1=exe_sha)
        BS.put(store, fields, "long64k", "prefill_tps", [641.0, 641.2], "ft-q36-p1+s1q36res", "2026-12-06")
        BS.put(store, fields, "short", "decode_tps", [114.5, 114.0], "s1q36res", "2026-12-06")
        # the fa screen carries NO base start: the stored base supplies the paired reference
        screen = [rec("fa", 0, short=[117.0] * 3, long32k=[1312.0], long64k=[1049.0]), rec("fa", 1, short=[117.2] * 3, long32k=[1311.0], long64k=[1050.0])]
        r = dg2.run_card(c, dg2.StubTools({"screen": screen, "canary": {"long64k": 641.3}, "quality": {"fa": "PASS"}}), b.env(), b.d, store=store)
        assert r["baseline"]["mode"] == "stored" and r["baseline"]["trusted"], r["baseline"]
        assert r["canary"]["trusted"] is True and r["decisions"]["fa"]["screen"] in ("KEEP-CANDIDATE", "NEEDS-MORE"), r["decisions"]
        # a canary outside tolerance: the store is not used
        r2 = dg2.run_card(c, dg2.StubTools({"screen": screen, "canary": {"long64k": 588.1}}), b.env(), b.d, store=store)
        assert r2["baseline"]["mode"] == "measured" and r2["baseline"]["trusted"] is False and "OUTSIDE" in r2["baseline"]["reason"]
    finally:
        b.close()


def test_record_to_ledger_row():
    c = load_card("ornith-pf-route")
    r, _, _ = _box_run(c, {"screen": ornith_screen(), "quality": {"pfg": "PASS", "rq": "PASS"}})
    row = R.render({k: v for k, v in r.items() if not k.startswith("_")}, "T-9000")
    assert row.startswith("| T-9000 |") and row.count(" | ") == 9
    assert "KEEP" in row and "pfg" in row and "exe sha1" in row and "ornith-pf-route.screen.jsonl" in row and "one-run-cmp" in row
    assert "\n" not in row


def test_cli_plan_and_dry_run_prints_commands():
    import io
    from contextlib import redirect_stdout
    b = Box()
    try:
        json.dump(b.facts, open(os.path.join(b.td, "f.json"), "w"))
        args = ["--box", b.d, "--map", CANON + "=" + b.clone, "--logs", b.logs, "--facts", os.path.join(b.td, "f.json")]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = dg2.main(["plan"] + [os.path.join(HERE, "cards", n + ".json") for n in CARDS] + args + ["--no-preflight"])
        assert rc == 0 and "ENGINE STARTS" in buf.getvalue() and "BUDGET" in buf.getvalue(), buf.getvalue()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = dg2.main(["plan", os.path.join(HERE, "cards", "q36-fa-stack.json"), "--budget-min", "5"] + args + ["--no-preflight"])
        assert rc == 3                                                    # over budget without the owner's OK
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = dg2.main(["run", os.path.join(HERE, "cards", "q36-fa-stack.json"), "--cwd", b.td] + args)
        assert "dry run" in buf.getvalue() or rc in (0, 1)
    finally:
        b.close()


def main():
    n = 0
    for k, v in sorted(globals().items()):
        if k.startswith("test_") and callable(v):
            v()
            n += 1
            print("ok", k)
    print("dg2 tests OK (%d)" % n)


if __name__ == "__main__":
    main()
