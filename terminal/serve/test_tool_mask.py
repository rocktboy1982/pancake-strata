"""serve/test_tool_mask.py - STRATA_TOOL_MASK_ARGS=1 (constrain.ToolConstraint) without a GPU: one turn under the tool grammar, and the
switch over HTTP.  Skipped without llguidance.    python -m unittest serve.test_tool_mask -v
"""
from __future__ import annotations
import base64
import json
import os
import random
import unittest
from unittest import mock

from serve import constrain as C
from serve.server import IM_END, MockEngine
from serve.test_constrain import FMT, Http, need
from serve.test_tool_grammar import TOOLS, CallTokenizer, Holds as _Holds, TextTokenizer, WordTokenizer, Base as Grammar, call, objects, tool


@need
class Turn(Grammar):
    def turn(self, text="", cls=CallTokenizer, tools=TOOLS, **kw):
        v = self.vocab(cls)
        c = C.ToolConstraint(v, C.tool_matcher(v, tools), **{"armed": True, **kw})
        for t in v.tok.encode(text, parse_special=True):
            c.feed(t)
        return v, c

    def test_drafts_live_outside_and_inside_a_call(self):
        v, c = self.turn("think", armed=False)
        self.assertEqual(c.reply([1, 2]), "MF cut=" + ",".join(map(str, v.cut)))
        v, c = self.turn("Hello")
        self.assertEqual(c.reply([1, 2]), f"MF cut={v.single('<tool_call>')}")
        for before, drafts, rows in (("<tool_call>\n<function=read>\n<parameter=p", "ath>\nx", 7), ("<tool_call>\n<function=stop>\n</function>", "\n</tool_call>", 3),
                                     ("<tool_call>\n<function=read>\n<parameter=path>\n", "a<tool_call>b", 4), ("<tool_call>\n<function=", "stoq", 4)):
            _, c = self.turn(before)
            bits = c.m.compute_bitmask()
            self.assertEqual(c.reply(v.tok.encode(drafts, parse_special=True)).split()[:2], ["MKN", str(rows)], before)
            self.assertEqual(c.m.compute_bitmask(), bits)
        _, c = self.turn("a " + call("stop"))
        self.assertEqual((c.idle, c.failed), (True, None))

    def test_a_matcher_that_fails_frees_the_turn(self):
        _, c = self.turn("<tool_call>")
        c.m = mock.Mock(compute_bitmask=lambda: b"\0" * 40, is_error=lambda: False, stop_reason=lambda: "NotStopped")
        self.assertEqual(c.reply([1]), "MF")
        self.assertIsNotNone(c.failed)
        _, c = self.turn("<tool_call>x")
        self.assertEqual((bool(c.failed), c.reply([1])), (True, "MF"))
        c.restart()
        c.feed(c.tool_call)
        self.assertIsNone(c.failed)
        self.assertTrue(c.reply().startswith("MK "))

    def test_a_set_is_compiled_once(self):
        v = self.vocab(CallTokenizer)
        with mock.patch.object(C, "_compile_tools", wraps=C._compile_tools) as made:
            for _ in range(3):
                C.tool_matcher(v, [tool("only_here")])
            self.assertEqual(made.call_count, 1)
            for i in range(C.TOOL_SETS + 2):
                C.tool_matcher(v, [tool(f"t{i}")])
            self.assertEqual(len(v.tool_sets), C.TOOL_SETS)

    def test_a_grammar_that_does_not_compile_is_held_by_name(self):
        said, real = [], C.tool_grammar.Calls.value
        with mock.patch.object(C.tool_grammar.Calls, "value", lambda s, schema, root, where: "nowhere" if "tool bad" in where else real(s, schema, root, where)), \
                mock.patch("builtins.print", lambda *a, **k: said.append(str(a[0]))):
            v = self.vocab(CallTokenizer)
            m = C.tool_matcher(v, [tool("bad", {"x": {"type": "integer"}}), tool("good", {"x": {"type": "integer"}})])
        for text, ok in ((call("bad", ("x", "any")), True), (call("good", ("x", 1)), True), (call("good", ("x", "any")), False)):
            ids = v.tok.encode(text, parse_special=True)
            self.assertEqual(m.deep_copy().try_consume_tokens(ids) == len(ids), ok, text)
        self.assertIn("tool bad: only its name is held", "\n".join(said))

    def test_the_check_behind_a_window_says_what_the_masks_say(self):
        r, refusals = random.Random(3), 0
        for n in range(45):
            s, make = objects(r)
            args = make()
            if n % 3 == 0:
                args[r.choice(list(s["properties"]))] = r.choice(["zz", 7.5, None, {}, [1]])
            v, before = self.turn("", cls=(CallTokenizer, TextTokenizer, WordTokenizer)[n % 3], armed=True, tools=[TOOLS[0], {"name": "t", "parameters": s}])
            fast = C.ToolConstraint(v, before.unused, True)
            ids, i = v.tok.encode("Look: " + call("t", *args.items()) + "\n" + call("read", ("path", "a")) + " ok." + IM_END, parse_special=True), 0
            while i < len(ids):
                window, want = ids[i:i + r.randint(1, 9)], "MO"
                got = fast.check(window)
                for k, t in enumerate(window):
                    bits = before.mask()
                    if bits is not None and not before.allowed(bits, t):
                        want = f"MR {k} " + base64.b64encode(bits).decode()
                        break
                    before.feed(t)
                self.assertEqual(got, want, (args, i))
                if want != "MO":
                    refusals += 1
                    break
                for t in window:
                    fast.feed(t)
                i += len(window)
        self.assertGreater(refusals, 5)
        self.assertEqual((C.gen_key(fast, {"mask_check": "1"}), C.gen_key(fast, {})), (" mask=2", " mask=1"))


@need
class Forms(Grammar):
    """One call at most, and a JSON format beside the tools."""
    def walk(self, text, tools=TOOLS, cls=CallTokenizer, **kw):
        v, kw = self.vocab(cls), {"single": False, "rf": None, **kw}
        c = C.ToolConstraint(v, C.tool_matcher(v, tools, (), kw["single"], kw["rf"]), True, kw["single"], kw["rf"] is not None)
        ids = v.tok.encode(text, parse_special=True)
        for i, t in enumerate(ids):
            c.feed(t)
            if c.failed:
                return v.tok.decode(ids[:i])
        bits = c.mask()
        return None if bits is None or any(c.allowed(bits, e) for e in v.eos) else text

    both, refused = _Holds.both, _Holds.refused

    def test_one_call_at_most(self):
        one = call("stop")
        self.both("Now: " + one, single=True)
        self.both(one + "\n", single=True)
        self.refused(one + "\n", "<", single=True)

    def test_json_format_with_tools(self):
        self.both('{"n": 3}', rf=FMT)
        self.both(call("read", ("path", "x")) + "\n" + call("stop"), rf=FMT)
        self.refused('{"n": ', '"', rf=FMT)
        self.refused("<tool_call>\n<function=read>\n</", "f", rf=FMT)
        self.refused("", "H", rf=FMT)
        self.refused(call("stop"), "<", rf=FMT, single=True)


@need
class Server(Http):
    tok = CallTokenizer()
    PROSE, WRONG = "Hi there", "<tool_call>\n<function=reed>\n<parameter=limit>\nx7\n</parameter>\n<parameter=path>\na.c\n</parameter>\n</function>\n</tool_call>"
    BODY = {"messages": [{"role": "user", "content": "go"}], "tools": TOOLS, "reasoning_effort": "none"}

    def setUp(self):
        self.start(MockEngine(self.tok, self.WRONG, max_context=65536))
        self.engine.supports_mask = True
        self.addCleanup(mock.patch.stopall)
        mock.patch.dict(os.environ, {"STRATA_TOOL_MASK_ARGS": "1"}).start()

    def says(self, text):
        self.engine.script = self.tok.encode(text, parse_special=True) + self.tok.encode(IM_END, parse_special=True)
        self.engine.scripts = [self.engine.script]

    def calls(self, **kw):
        code, r = self.post("/v1/chat/completions", {**self.BODY, **kw})
        self.assertEqual(code, 200, r)
        return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in r["choices"][0]["message"].get("tool_calls") or []]

    def test_a_wrong_call_comes_out_right(self):
        self.says("Look.\n\n" + self.WRONG.replace("reed", "rxead"))
        self.assertEqual(self.calls(), [("read", {"limit": 7, "path": "a.c"})])
        self.assertIsInstance(self.engine.last_sampling_constraint, C.ToolConstraint)

    def test_forced_calls_are_held_from_their_opening(self):
        self.says("<parameter=limit>\nx7\n</parameter>\n<parameter=path>\na.c\n</parameter>\n</function>\n</tool_call>")
        self.assertEqual(self.calls(tool_choice={"type": "function", "function": {"name": "read"}}), [("read", {"limit": 7, "path": "a.c"})])
        self.says("<function=zstop>\n</function>\n</tool_call>")
        self.assertEqual(self.calls(tool_choice="required"), [("stop", {})])
        self.says("hm</think>")
        self.engine.scripts.append(self.tok.encode("<function=zstop>\n</function>\n</tool_call>" + IM_END, parse_special=True))
        self.assertEqual(self.calls(tool_choice="required", reasoning_effort="high"), [("stop", {})])
        self.assertIsNone(self.engine.last_sampling_constraint.failed)

    def test_parallel_calls_off(self):
        self.says(call("stop") + "\n" + call("stop"))
        self.assertEqual(len(self.calls()), 2)
        self.says(call("stop") + "\n" + call("stop"))
        self.assertEqual(len(self.calls(parallel_tool_calls=False)), 1)

    def test_who_goes_without_it(self):
        self.says(self.PROSE)
        for kw, env in (({"tool_choice": "none"}, "1"), ({"tools": []}, "1"), ({}, "0")):
            with mock.patch.dict(os.environ, {"STRATA_TOOL_MASK_ARGS": env}):
                self.assertEqual(self.calls(**kw), [])
                self.assertIsNone(self.engine.last_sampling_constraint)
        self.svc.undeclared_tool_calls = "call"
        self.calls()
        self.assertIsNone(self.engine.last_sampling_constraint)

if __name__ == "__main__":
    unittest.main()
