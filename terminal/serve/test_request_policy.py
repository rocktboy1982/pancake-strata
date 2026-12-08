"""serve/test_request_policy.py - pancake request-class policy (default off): classes, the quality-aware cap rule, the regret guard, the drafter / length
selectors, the keys a request gets.  No GPU, no engine.

    python -m pytest -q serve/test_request_policy.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import request_mode as RM  # noqa: E402
from serve import request_policy as RP  # noqa: E402
from serve.server import StrataEngine  # noqa: E402

ON = SimpleNamespace(ecap_request=True)
OFF = SimpleNamespace(ecap_request=False)
CODE_MSG = [{"role": "user", "content": "fix this function:\n```python\ndef f(x):\n    return x+1\n```\nTraceback (most recent call last):\n  File \"a.py\", line 3"}]
PROSE_MSG = [{"role": "user", "content": "Tell me about the history of Rome in a few paragraphs."}]
TOOL = [{"type": "function", "function": {"name": "t"}}]


def pol(env):
    return RP.from_env(env)


class Parse(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIsNone(pol({}))
        for v in ("", "0", "off", "no"):
            self.assertIsNone(pol({"STRATA_REQUEST_POLICY": v, "STRATA_POLICY_DRAFTER": v}))

    def test_default_table(self):
        p = pol({"STRATA_REQUEST_POLICY": "1"})
        self.assertEqual(p.cfg["table"], {"tool": "exact", "long": "exact", "edit": "fast", "chat": "exact"})

    def test_table_override_and_stock_spelling(self):
        p = pol({"STRATA_REQUEST_POLICY": "edit=exact,chat=fast,long_tokens=8000,guard=off,nockpt=1,tool=stock"})
        self.assertEqual((p.cfg["table"]["edit"], p.cfg["table"]["chat"], p.cfg["table"]["tool"]), ("exact", "fast", "exact"))
        self.assertEqual((p.cfg["long_tokens"], p.cfg["guard"], p.cfg["nockpt"]), (8000, 0.0, True))

    def test_typo_is_off(self):
        for v in ("edit=fats", "foo=1", "edit", "guard=x", "long_tokens=abc"):
            self.assertIsNone(pol({"STRATA_REQUEST_POLICY": v}), v)

    def test_drafter_values(self):
        self.assertEqual(RP.parse_drafter("1"), {"reward": "tps", "margin": 0.03, "explore": 8, "minp": None})
        self.assertEqual(RP.parse_drafter("accept,0.05,4,0.3"), {"reward": "accept", "margin": 0.05, "explore": 4, "minp": 0.3})
        for v in ("fast", "tps,x", "tps,0.1,4,0.3,9"):
            self.assertIsNone(RP.parse_drafter(v), v)


class Classes(unittest.TestCase):
    def cls(self, req, msgs, tools=None, rf=None, lt=RP.LONG_TOKENS):
        return RP.classify(RP.features(req, msgs, tools, rf), lt)

    def test_tool_json_grammar(self):
        self.assertEqual(self.cls({}, CODE_MSG, TOOL), "tool")
        self.assertEqual(self.cls({}, CODE_MSG, None, {"type": "json_schema"}), "tool")
        self.assertEqual(self.cls({"grammar": "x"}, CODE_MSG), "tool")
        self.assertEqual(self.cls({"tool_choice": "none"}, CODE_MSG, TOOL), "edit")     # tools present but switched off

    def test_code_prose_long(self):
        self.assertEqual(self.cls({}, CODE_MSG), "edit")
        self.assertEqual(self.cls({}, PROSE_MSG), "chat")
        big = [{"role": "user", "content": "word " * 30000}]
        self.assertEqual(self.cls({}, big), "long")
        self.assertEqual(self.cls({}, big, TOOL), "tool")                              # tool wins over long
        self.assertEqual(self.cls({}, PROSE_MSG, lt=256), "chat")

    def test_buckets(self):
        f = RP.Features(chars=3 * 3000)
        self.assertEqual(RP.size_bucket(f), 0)
        self.assertEqual(RP.size_bucket(RP.Features(chars=3 * 5000)), 1)
        self.assertEqual(RP.size_bucket(RP.Features(chars=3 * 20000)), 2)


class CapRule(unittest.TestCase):
    def test_tool_is_always_exact(self):
        self.assertEqual(RP.cap_rule("tool", "fast", None)[0], "exact")
        self.assertEqual(RP.cap_rule("tool", "fast", "fast")[0], "exact")
        self.assertEqual(RP.cap_rule("tool", "exact", "fast", allow_client_fast_tools=True)[0], "fast")

    def test_client_wins_elsewhere(self):
        self.assertEqual(RP.cap_rule("edit", "fast", "exact")[0], "exact")
        self.assertEqual(RP.cap_rule("chat", "exact", "fast")[0], "fast")
        self.assertEqual(RP.cap_rule("edit", "fast", None)[0], "fast")


class Guard(unittest.TestCase):
    def test_trips_and_probes(self):
        g = RP.RegretGuard(tol=0.15, cooloff=3)
        for _ in range(4):
            g.feed("edit", "exact", 100, 80)
        for _ in range(4):
            g.feed("edit", "fast", 100, 50)           # 0.5 vs 0.8: a 37% drop
        self.assertFalse(g.allows_fast("edit"))
        self.assertFalse(g.allows_fast("edit"))
        self.assertFalse(g.allows_fast("edit"))
        self.assertTrue(g.allows_fast("edit"))        # cool-off over: one probe
        self.assertTrue(g.allows_fast("chat"))        # other classes untouched

    def test_no_baseline_no_trip(self):
        g = RP.RegretGuard()
        for _ in range(10):
            g.feed("edit", "fast", 100, 10)
        self.assertTrue(g.allows_fast("edit"))

    def test_close_is_no_trip_and_off(self):
        g = RP.RegretGuard(tol=0.15)
        for _ in range(6):
            g.feed("edit", "exact", 100, 80)
            g.feed("edit", "fast", 100, 74)           # -7.5%
        self.assertTrue(g.allows_fast("edit"))
        g0 = RP.RegretGuard(tol=0.0)
        for _ in range(6):
            g0.feed("edit", "exact", 100, 80)
            g0.feed("edit", "fast", 100, 10)
        self.assertTrue(g0.allows_fast("edit"))


class Selector(unittest.TestCase):
    def test_prior_then_try_other_then_incumbent(self):
        s = RP.DrafterSelector(explore=100)
        self.assertEqual(s.choose(0, False)[0], "dflash2")              # prior for small prompts
        self.assertEqual(s.choose(2, False)[0], "mtp")                  # prior for large ones
        for _ in range(2):
            s.feed(0, False, "dflash2", 100.0, None, None)
        self.assertEqual(s.choose(0, False)[0], "mtp")                  # other arm tried until it has 2 samples
        for _ in range(2):
            s.feed(0, False, "mtp", 90.0, None, None)
        self.assertEqual(s.choose(0, False)[0], "dflash2")              # incumbent stays (mtp slower)

    def test_hysteresis_and_switch(self):
        s = RP.DrafterSelector(explore=100, margin=0.03)
        for _ in range(2):
            s.feed(0, True, "dflash2", 100.0, None, None)
            s.feed(0, True, "mtp", 102.0, None, None)                   # +2% < margin: stay
        self.assertEqual(s.ctx[(0, True)]["inc"], "dflash2")
        for _ in range(6):
            s.feed(0, True, "mtp", 130.0, None, None)                   # clearly better
        self.assertEqual(s.ctx[(0, True)]["inc"], "mtp")

    def test_contexts_are_independent(self):
        s = RP.DrafterSelector()
        for _ in range(3):
            s.feed(0, False, "dflash2", 100.0, None, None)
            s.feed(0, False, "mtp", 150.0, None, None)
        self.assertEqual(s.ctx[(0, False)]["inc"], "mtp")
        self.assertEqual(s.choose(0, True)[0], "dflash2")                # warm context has no samples: the prior

    def test_exploration_and_backoff(self):
        s = RP.DrafterSelector(explore=4, max_explore=16)
        for a in ("dflash2", "mtp"):
            for _ in range(2):
                s.feed(0, False, a, 100.0 if a == "dflash2" else 80.0, None, None)
        picks = [s.choose(0, False)[0] for _ in range(4)]
        self.assertEqual(picks, ["dflash2", "dflash2", "dflash2", "mtp"])   # the 4th is the exploration
        s.feed(0, False, "mtp", 80.0, None, None)
        self.assertEqual(s.ctx[(0, False)]["every"], 8)                  # it changed nothing: the period doubles
        s2 = RP.DrafterSelector(explore=4, max_explore=16)
        self.assertEqual(s2.report(), {})

    def test_accept_reward_ignores_missing(self):
        s = RP.DrafterSelector(reward="accept")
        s.feed(0, False, "dflash2", 100.0, None, None)
        self.assertEqual(s.ctx.get((0, False)), None)
        s.feed(0, False, "dflash2", 100.0, 10, 8)
        self.assertAlmostEqual(s.ctx[(0, False)]["arms"]["dflash2"].ema, 0.8)

    def test_length_selector_default_prior(self):
        s = RP.DrafterSelector(arms=("default", "0.3"), prior_bucket=99)
        self.assertEqual(s.choose(2, False)[0], "default")


class Assign(unittest.TestCase):
    def run_one(self, env, msgs, engine=ON, tools=None, req=None):
        p = pol(env)
        r = dict(req or {})
        t = p.assign(r, msgs, tools, r.get("response_format"), engine)
        return p, r, t

    def test_edit_fast_chat_exact_tool_exact(self):
        env = {"STRATA_REQUEST_POLICY": "1"}
        _, r, t = self.run_one(env, CODE_MSG)
        self.assertEqual((t["cls"], r[RM.REQUEST_KEY]), ("edit", "0"))
        _, r, t = self.run_one(env, PROSE_MSG)
        self.assertEqual((t["cls"], r[RM.REQUEST_KEY]), ("chat", "off"))
        _, r, t = self.run_one(env, CODE_MSG, tools=TOOL)
        self.assertEqual((t["cls"], r[RM.REQUEST_KEY]), ("tool", "off"))
        self.assertEqual(RM.engine_key(r[RM.REQUEST_KEY]), " ecap=off")

    def test_client_fast_on_tool_request_is_downgraded(self):
        _, r, _ = self.run_one({"STRATA_REQUEST_POLICY": "1"}, CODE_MSG, tools=TOOL, req={"strata": {"mode": "fast"}})
        self.assertEqual(r[RM.REQUEST_KEY], "off")

    def test_engine_without_the_key_gets_nothing(self):
        _, r, t = self.run_one({"STRATA_REQUEST_POLICY": "1"}, CODE_MSG, engine=OFF)
        self.assertNotIn(RM.REQUEST_KEY, r)
        self.assertEqual(t["regime"], "fast")                           # the decision is logged; the engine just cannot take it

    def test_client_cannot_inject_ticket_or_key(self):
        _, r, _ = self.run_one({"STRATA_REQUEST_POLICY": "1"}, PROSE_MSG, req={RP.POLICY_KEY: {"cls": "x"}, RM.REQUEST_KEY: "0"})
        self.assertEqual(r[RM.REQUEST_KEY], "off")
        self.assertEqual(r[RP.POLICY_KEY]["cls"], "chat")

    def test_nockpt(self):
        _, r, _ = self.run_one({"STRATA_REQUEST_POLICY": "nockpt=1"}, CODE_MSG)
        self.assertIs(r.get("strata_checkpoint"), False)
        _, r, _ = self.run_one({"STRATA_REQUEST_POLICY": "nockpt=1"}, PROSE_MSG)
        self.assertNotIn("strata_checkpoint", r)

    def test_drafter_key_and_clients_own_wins(self):
        env = {"STRATA_POLICY_DRAFTER": "1"}
        _, r, t = self.run_one(env, PROSE_MSG)
        self.assertEqual(r["strata_tune"], {"draft": "dflash2"})
        self.assertNotIn(RM.REQUEST_KEY, r)                              # drafter policy alone sets no cap key
        _, r, _ = self.run_one(env, PROSE_MSG, req={"strata_tune": {"draft": "mtp", "pcie_frac": 0.2}})
        self.assertEqual(r["strata_tune"], {"draft": "mtp", "pcie_frac": 0.2})

    def test_length_arm_key(self):
        p = pol({"STRATA_POLICY_DRAFTER": "tps,0.03,2,0.3"})
        for _ in range(2):
            p.length.feed(0, False, "default", 100.0, None, None)
        r = {}
        p.assign(r, PROSE_MSG, None, None, ON)
        self.assertEqual(r["strata_tune"]["spec_min_p"], 0.3)            # the candidate is tried once the default has its samples

    def test_feed_updates_guard_and_selector(self):
        p, r, t = self.run_one({"STRATA_REQUEST_POLICY": "1", "STRATA_POLICY_DRAFTER": "1"}, CODE_MSG)
        p.feed(t, 100, 90.0, 10, 8, True)
        self.assertEqual(p.guard.st["edit"]["fast"].n, 1)
        self.assertEqual(p.drafter.ctx[(t["bucket"], t["warm"])]["arms"][t["arm"]].n, 1)
        p.feed(t, 5, 90.0, 10, 8, True)                                  # under 16 tokens: not a sample for the drafter
        self.assertEqual(p.drafter.ctx[(t["bucket"], t["warm"])]["arms"][t["arm"]].n, 1)
        p.feed(t, 100, 90.0, 10, 8, False)                               # unfinished: nothing
        self.assertEqual(p.guard.st["edit"]["fast"].n, 2)

    def test_guard_holds_class_exact(self):
        p = pol({"STRATA_REQUEST_POLICY": "guard=0.15"})
        for _ in range(4):
            p.guard.feed("edit", "exact", 100, 80)
            p.guard.feed("edit", "fast", 100, 40)
        r = {}
        t = p.assign(r, CODE_MSG, None, None, ON)
        self.assertEqual((t["regime"], r[RM.REQUEST_KEY]), ("exact", "off"))
        self.assertEqual(p.guard_held, 1)

    def test_banner_says_inert_without_the_engine_key(self):
        p = pol({"STRATA_REQUEST_POLICY": "1"})
        self.assertIn("INERT", p.banner(OFF))
        self.assertNotIn("INERT", p.banner(ON))


class ServerHook(unittest.TestCase):
    def test_service_without_policy_adds_nothing(self):
        import serve.server as S
        self.assertIsNone(S.REQUEST_POLICY)                              # unset env: the module global is None
        svc = SimpleNamespace(engine=OFF)
        req = {RP.POLICY_KEY: {"cls": "x"}}
        S.Service.mode_for(svc, req, PROSE_MSG, None)
        self.assertNotIn(RP.POLICY_KEY, req)
        self.assertNotIn(RM.REQUEST_KEY, req)


if __name__ == "__main__":
    unittest.main()
