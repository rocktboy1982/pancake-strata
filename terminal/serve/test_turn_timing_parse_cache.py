"""serve/test_turn_timing_parse_cache.py - LEADS.md Part W row B88: STRATA_TURN_TIMING and STRATA_PARSE_CACHE.

    python -m unittest serve.test_turn_timing_parse_cache -v

Property: for random chat histories built from the fixtures of serve/chat_golden.json (messages, tools, kwargs of the
template's own golden cases) with random edits, the ids of the memoized encode_prompt equal those of a server with no
prompt encoder and no memo (a full encode every time); any change of the request is a miss; memory is bounded.  Default
off: neither switch's code runs.
"""
from __future__ import annotations

import copy
import json
import os
import random
import sys
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from serve import parse_cache, turn_timing  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

GOLDEN = json.loads((ROOT / "serve/chat_golden.json").read_text(encoding="utf-8"))
TEMPLATE = ChatTemplate(ROOT / "serve/chat_template.jinja")
TOOLS = next(c.get("tools") for c in GOLDEN if c.get("tools"))
WORDS = ["hello", "é你", "<think>", "</think>", "<|im_start|>", "line\n\n\n", "x" * 9, "tool", "{\"a\": 1}", "ok"]
HI = [{"role": "user", "content": "hi"}]


def service(prompts=True):
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "ok", max_context=1 << 22), tok, TEMPLATE)
    if not prompts:
        svc.prompts = None
    return svc


def env(**switches):
    """The process environment without any STRATA_* variable, plus `switches`."""
    keep = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    keep.update(switches)
    return mock.patch.dict(os.environ, keep, clear=True)


def random_history(rng):
    """A conversation from the golden cases' messages plus random turns, and the golden case's tools and kwargs."""
    case = copy.deepcopy(rng.choice(GOLDEN))
    msgs = case["messages"]
    kwargs = {}
    if rng.random() < 0.3:
        kwargs["enable_thinking"] = rng.choice([True, False])
    for _ in range(rng.randint(0, 6)):
        role = rng.choice(["user", "assistant"])
        msgs.append({"role": role, "content": " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 40)))})
    if msgs and msgs[-1]["role"] != "user":
        msgs.append({"role": "user", "content": "next"})
    return msgs, (TOOLS if rng.random() < 0.3 else None), kwargs


def post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read()


class Cache(unittest.TestCase):
    def test_bounds(self):
        with env(STRATA_PARSE_CACHE_ENTRIES="3", STRATA_PARSE_CACHE_TOKENS="50"):
            c = parse_cache.ParseCache()
            for i in range(10):
                c.put(f"k{i}", list(range(10)), True)
                self.assertLessEqual(len(c.entries), 3)
                self.assertLessEqual(c.tokens, 50)
            self.assertEqual(list(c.entries), ["k7", "k8", "k9"])
            c.put("big", list(range(51)), True)                       # larger than the whole bound: not kept
            self.assertNotIn("big", c.entries)
            self.assertEqual(c.tokens, 30)
            c.get("k7", True)                                          # a hit is the newest
            c.put("k10", [1], True)
            self.assertEqual(list(c.entries), ["k9", "k7", "k10"])
            self.assertEqual(c.tokens, 21)

    def test_counted_prompt_is_not_a_hit_for_the_request(self):
        c = parse_cache.ParseCache()
        c.put("k", [1, 2, 3], False)
        self.assertEqual(c.get("k", False), [1, 2, 3])
        self.assertIsNone(c.get("k", True))
        c.put("k", [1, 2, 3], True)
        self.assertEqual(c.get("k", True), [1, 2, 3])
        got = c.get("k", True)
        got.append(9)                                                 # the caller's list is its own
        self.assertEqual(c.get("k", True), [1, 2, 3])

    def test_forget(self):
        c = parse_cache.ParseCache()
        c.put("a", [1, 2], True)
        c.put("b", [3], True)
        c.forget([1, 2])
        self.assertEqual(list(c.entries), ["b"])
        self.assertEqual(c.tokens, 1)

    def test_key_is_exact_and_refuses_non_json(self):
        user = [{"role": "user", "content": "a"}]
        k = parse_cache.key_of(user, None, {}, ())
        self.assertEqual(k, parse_cache.key_of(copy.deepcopy(user), None, {}, ()))
        for other in (parse_cache.key_of([{"role": "user", "content": "b"}], None, {}, ()),
                      parse_cache.key_of(user, [], {}, ()),
                      parse_cache.key_of(user, None, {"x": 1}, ()),
                      parse_cache.key_of(user, None, {}, (1,)),
                      parse_cache.key_of([{"content": "a", "role": "user"}], None, {}, ())):   # key order is part of the key
            self.assertNotEqual(k, other)
        self.assertIsNone(parse_cache.key_of([object()], None, {}, ()))


class Exact(unittest.TestCase):
    def test_property_cached_ids_equal_uncached(self):
        rng = random.Random(88)
        hits = 0
        for conv in range(120):
            with env():
                ref = service(prompts=False)                           # the reference: no encoder, no memo
                plain = service()                                      # the default path
            with env(STRATA_PARSE_CACHE="1"):
                cached = service()
                msgs, tools, kw = random_history(rng)
                for turn in range(6):
                    with self.subTest(conv=conv, turn=turn):
                        with env():
                            want = ref.encode_prompt(msgs, tools, kw)
                            self.assertEqual(plain.encode_prompt(msgs, tools, kw), want)
                        for store in (False, True, True, False):       # a count, the request, a retry, a count
                            self.assertEqual(cached.encode_prompt(msgs, tools, kw, store=store), want)
                    # the next turn: a growth, or an edit anywhere in the history (the memo must miss on it)
                    msgs = copy.deepcopy(msgs)
                    r = rng.random()
                    if r < 0.5:
                        msgs.append({"role": "assistant", "content": rng.choice(WORDS) * 3})
                        msgs.append({"role": "user", "content": rng.choice(WORDS) * 2})
                    elif r < 0.8:
                        m = rng.choice(msgs)
                        if isinstance(m.get("content"), str):
                            m["content"] += rng.choice(WORDS)
                        else:
                            msgs.append({"role": "user", "content": "edit"})
                    elif r < 0.9:
                        tools = None if tools else TOOLS
                    else:
                        kw = {**kw, "enable_thinking": not kw.get("enable_thinking", True)}
                hits += cached.parse_cache.hits
                self.assertLessEqual(len(cached.parse_cache.entries), parse_cache.DEFAULT_ENTRIES)
        self.assertGreater(hits, 0)

    def test_a_mutated_message_is_a_miss(self):
        with env(STRATA_PARSE_CACHE="1"):
            svc = service()
            msgs = [{"role": "user", "content": "one"}]
            a = svc.encode_prompt(msgs, None, {})
            hits = svc.parse_cache.hits
            self.assertEqual(svc.encode_prompt(msgs, None, {}), a)
            self.assertEqual(svc.parse_cache.hits, hits + 1)
            msgs[0]["content"] = "two"                                 # the same list object, changed in place
            b = svc.encode_prompt(msgs, None, {})
            self.assertNotEqual(a, b)
            self.assertEqual(svc.parse_cache.hits, hits + 1)
            with mock.patch.dict(os.environ, {"STRATA_PROMPT_NL_NORMALIZE": "1"}):    # a render switch: a miss
                svc.encode_prompt(msgs, None, {})
            self.assertEqual(svc.parse_cache.hits, hits + 1)
            svc.family = "other"                                       # the model family: a miss
            svc.encode_prompt(msgs, None, {})
            self.assertEqual(svc.parse_cache.hits, hits + 1)

    def test_a_refused_prompt_is_forgotten(self):
        with env(STRATA_PARSE_CACHE="1"):
            svc = service()
            ids = svc.encode_prompt(HI, None, {})
            self.assertEqual(len(svc.parse_cache.entries), 1)
            svc.forget_prompt(ids)
            self.assertEqual(len(svc.parse_cache.entries), 0)


class Default(unittest.TestCase):
    def test_default_never_calls_the_new_code(self):
        boom = mock.Mock(side_effect=AssertionError("new code called with the switches unset"))
        with env(), mock.patch.object(parse_cache, "ParseCache", boom), \
                mock.patch.object(parse_cache, "key_of", boom), mock.patch.object(turn_timing, "begin", boom), \
                mock.patch.object(turn_timing, "add", boom), mock.patch.object(turn_timing, "line", boom), \
                mock.patch.object(turn_timing, "current", boom), mock.patch.object(turn_timing, "rounded", boom):
            svc = service()
            ids, thinking, max_new = svc.prepare(copy.deepcopy(HI), None, {}, 8, req={})
            self.assertTrue(ids)
            self.assertIsNone(svc.parse_cache)
            httpd = serve(svc, port=0)
            try:
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                for path, body in (("/v1/chat/completions", {"model": "m", "messages": HI}),
                                   ("/v1/chat/completions", {"model": "m", "stream": True, "messages": HI}),
                                   ("/v1/messages", {"model": "m", "max_tokens": 8, "messages": HI}),
                                   ("/v1/messages", {"model": "m", "max_tokens": 8, "stream": True, "messages": HI}),
                                   ("/v1/messages/count_tokens", {"model": "m", "messages": HI})):
                    self.assertEqual(post(base, path, body)[0], 200)
            finally:
                httpd.shutdown()
                httpd.server_close()
            self.assertTrue(svc.history)
            self.assertTrue(all("turn_timing" not in h for h in svc.history))


class Timing(unittest.TestCase):
    def test_line_and_fields(self):
        with env(STRATA_TURN_TIMING="1"):
            cur = turn_timing.begin()
            turn_timing.add("parse_ms", 0.0015)
            turn_timing.add("nope", 1.0)
            self.assertEqual(turn_timing.rounded(cur), {"parse_ms": 1.5, "render_ms": 0.0, "encode_ms": 0.0, "response_ms": 0.0})
            self.assertEqual(turn_timing.line(cur, "r1"),
                             "[strata] turn timing: id=r1 parse_ms=1.5 render_ms=0.0 encode_ms=0.0 response_ms=0.0")

    def test_served_turn_carries_all_four_stages(self):
        for path, body in (("/v1/chat/completions", {"model": "m", "stream": True}),
                           ("/v1/chat/completions", {"model": "m"}),
                           ("/v1/messages", {"model": "m", "max_tokens": 8, "stream": True}),
                           ("/v1/messages", {"model": "m", "max_tokens": 8})):
            with env(STRATA_TURN_TIMING="1"):
                svc = service()
                httpd = serve(svc, port=0)
                try:
                    body = {**body, "messages": [{"role": "user", "content": "hi " * 200}]}
                    post(f"http://127.0.0.1:{httpd.server_address[1]}", path, body)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                tt = list(svc.history)[-1]["turn_timing"]
                with self.subTest(path=path, stream=body.get("stream")):
                    self.assertEqual(set(tt), set(turn_timing.KEYS))
                    for k in turn_timing.KEYS:
                        self.assertGreater(tt[k], 0.0, k)
                    self.assertEqual(svc.history[-1]["turn_timing"], tt)   # (v0.2.23 has no _recent_turns status view: the history record, which the turn log copies, carries it)


if __name__ == "__main__":
    unittest.main()
