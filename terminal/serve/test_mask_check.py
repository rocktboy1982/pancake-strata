"""serve/test_mask_check.py - STRATA_MASK_CHECK=1 (GEN mask=2) without a GPU: the engine shows a window's tokens behind it (`MV`,
constrain.Constraint.check) instead of asking for masks before it.  Skipped without llguidance.
    python -m unittest serve.test_mask_check -v
"""
from __future__ import annotations
import base64
import contextlib
import io
import json
import math
import os
import random
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import constrain as C
from serve import server as S
from serve.server import IM_END, ByteTokenizer, Service, StrataEngine
from serve.test_constrain import FMT, TEMPLATE, TOOLS, TagTokenizer, need

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}, "tags": {"type": "array", "items": {"enum": ["a", "bb"]}}, "s": {"type": "string", "maxLength": 9}},
          "required": ["n", "tags"], "additionalProperties": False}
RF = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}


class Base(unittest.TestCase):
    def turn(self, rf=RF, tools=False, cls=TagTokenizer, **kw):
        tok = cls()
        v = C.Vocab(tok, set(tok.encode(IM_END, parse_special=True)))
        text = C.grammar(rf, tools, v, tool_names=["exec_command"] if kw.get("name_enum") else None)
        return v, *(C.Constraint(v, text, **{"armed": True, **kw}) for _ in range(2))

    def same(self, v, before, fast, ids, r):
        """Feeds `ids` in windows both ways; how many of them stood until the first refusal, None: all."""
        i = 0
        while i < len(ids):
            window, want = ids[i:i + r.randint(1, 9)], "MO"
            got = fast.check(window)
            for k, t in enumerate(window):
                bits = before.mask()
                if bits is not None and not before.allowed(bits, t):
                    want = f"MR {k} " + base64.b64encode(bits).decode()
                    break
                before.feed(t)
            self.assertEqual(got, want, v.tok.decode(ids[:i]))
            if want != "MO":
                return i + k
            for t in window:
                fast.feed(t)
            self.assertEqual((fast.armed, fast.failed), (before.armed, before.failed))
            i += len(window)
        return None


@need
class Check(Base):
    def test_the_same_tokens_stand_and_the_same_mask_comes_back(self):
        good = ('{"n": 12, "tags": ["a", "bb"], "s": "x y"}', ' {"n":-3,"tags":[]}')
        bad = (("Sure! {", 0), ('{"n": "3"', 6), ('{"n": 3, "tags": ["c"', 19), ('{"n": 3}', 7), ('{"n": 3, "tags": []} ok', None))
        for seed in range(5):
            for text, at in [*((g, None) for g in good), *bad]:
                with self.subTest(text=text):
                    v, before, fast = self.turn()
                    got = self.same(v, before, fast, v.tok.encode(text), random.Random(seed))
                    if text.endswith("ok"):
                        self.assertIsNotNone(got)
                    else:
                        self.assertEqual(got, at)

    def test_thinking_and_tool_calls_stay_free(self):
        call = "<tool_call>\n<function=exec_command>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>"
        for kw, text, at in (({"armed": False}, 'free {x}</think>{"n": "', 22), ({"tools": True}, call + IM_END, None), ({"tools": True}, '{"n": 1, "tags": [<tool_call>', 18),
                             ({"tools": True, "name_enum": True}, "<tool_call>exec_command\nls", None), ({"tools": True, "name_enum": True}, "<tool_call>exit", 3)):
            for seed in range(5):
                with self.subTest(text=text):
                    v, before, fast = self.turn(**kw)
                    self.assertEqual(self.same(v, before, fast, v.tok.encode(text, parse_special=True), random.Random(seed)), at)

    def test_a_check_changes_nothing_and_the_engine_may_keep_less(self):
        v, _, c = self.turn()
        ids = v.tok.encode('{"n": 1, "tags": []}' + IM_END, parse_special=True)
        for t in ids[:-1]:
            self.assertEqual(c.check(ids[ids.index(t):] if t == ids[0] else [t]), "MO")
            c.feed(t)
        self.assertEqual(c.check([*ids[-1:], ord("x")]), "MO")                # nothing behind the end is emitted
        self.assertTrue(c.check([ord("x")]).startswith("MR 0 "))
        self.assertIsNone(c.failed)

    def test_the_same_reply_for_a_seed(self):
        """A model of random scores, greedy and with a seed's own noise on every token's score (that is how a draw by temperature can
        be written): masks before every token, and windows that run free and are checked, write the same ids."""
        redrawn = 0
        for seed in range(8):
            v, before, fast = self.turn()
            wish = v.tok.encode('{"n": 407, "tags": ["bb", "a"], "s": "hello"}')

            def score(ids, noise):
                r, g = random.Random(f"{ids[-3:]} {len(ids)}"), random.Random(f"{seed} {len(ids)}")
                row = [r.gauss(0, 1) for _ in range(v.n)]
                row[wish[len(ids)] if len(ids) < len(wish) else v.eos[0]] += r.choice((9, 9, 9, 2))
                return [x - math.log(-math.log(g.random() or .5)) for x in row] if noise else row

            def pick(row, bits=None):
                return max((t for t in range(v.n) if bits is None or C.Constraint.allowed(bits, t)), key=row.__getitem__)
            for noise in (False, True):
                _, before, fast = self.turn()
                a, b = [], []
                while len(a) < 70 and (not a or a[-1] not in v.eos):
                    a.append(pick(score(a, noise), before.mask()))
                    before.feed(a[-1])
                while len(b) < 70 and (not b or b[-1] not in v.eos):
                    window = []
                    for _ in range(5):
                        window.append(pick(score(b + window, noise)))
                    answer = fast.check(window)
                    if answer != "MO":
                        k, bits = int(answer.split()[1]), base64.b64decode(answer.split()[2])
                        window = window[:k] + [pick(score(b + window[:k], noise), bits)]
                        redrawn += 1
                    for t in window:                    # (up to the turn's end, as the engine emits them)
                        b.append(t)
                        fast.feed(t)
                        if t in v.eos or len(b) == 70:
                            break
                self.assertEqual(a, b)
                self.assertIsNone(fast.failed)
        self.assertGreater(redrawn, 10)

    def test_a_refused_draw_taken_again_has_the_masked_distribution(self):
        """By temperature alone: q(y) + q(not allowed) * p(y) = p(y)."""
        r = random.Random(1)
        row = [math.exp(r.gauss(0, 2)) for _ in range(50)]
        allowed = set(r.sample(range(50), 20))
        q, inside = [x / sum(row) for x in row], sum(row[t] for t in allowed)
        for t in range(50):
            p = row[t] / inside if t in allowed else 0.0
            self.assertAlmostEqual((q[t] if t in allowed else 0.0) + (1 - sum(q[a] for a in allowed)) * p, p)


@need
@unittest.skipIf(os.name == "nt", "the fake engine is started through a POSIX shell script")
class Pipe(unittest.TestCase):
    def answers(self, switch, *args):
        """(the reply, the kinds of the server's answers) over serve/fake_mask_engine.py."""
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"FAKE_LOG": d + "/log", "FAKE_SCRIPT": 'Sure! {"n": "7"} done', "STRATA_MASK_CHECK": switch}):
            exe = Path(d, "strata")
            exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{Path(C.__file__).with_name("fake_mask_engine.py")}" "$@"\n')
            exe.chmod(0o755)
            engine = StrataEngine(str(exe), ["--max-context", "8192", *args])
            try:
                svc = Service(engine, ByteTokenizer(), TEMPLATE)
                held = svc._with_constraint({"response_format": FMT}, None, False)
                text = svc.tok.decode([t for t in engine.generate([1, 2], 99, held, threading.Event()) if t is not None and t < 256])
                gen = engine.generate([1, 2], 99, svc._with_constraint({"response_format": FMT}, None, False), threading.Event())
                next(gen)
                gen.close()                             # stopped while the engine waits for an answer
                self.assertEqual(len([t for t in engine.generate([1, 2], 9, {}, threading.Event()) if t is not None]), 9)
            finally:
                engine.close()
            return text, set(Path(d, "log").read_text().split())

    def test_who_is_asked_how(self):
        text, kinds = self.answers("1", "--check")
        self.assertEqual((json.loads(text), kinds), ({"n": 7}, {"MO", "MR"}))
        for switch, args in (("0", ["--check"]), ("1", [])):    # not switched on; an engine that cannot
            text, kinds = self.answers(switch, *args)
            self.assertEqual(json.loads(text), {"n": 7})
            self.assertLessEqual(kinds, {"MK", "MF"})


class _Reached(Exception):
    """raised by the patched serve(): main() has read the switches."""


class FromTheRunConfig(unittest.TestCase):
    def on_after_main(self, name, process, config):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ), \
                mock.patch.object(S, "serve", side_effect=_Reached), contextlib.redirect_stdout(io.StringIO()):
            os.environ.pop(name, None)
            os.environ.update(process)
            p = Path(d) / "cfg.json"
            p.write_text(json.dumps({"env": config}), encoding="utf-8")
            with self.assertRaises(_Reached):
                S.main(["--engine", "mock", "--port", "0", "--config", str(p)])
            return os.environ.get(name) == "1"

    def test_it_works_from_both_and_the_config_wins(self):
        for name in C.SWITCHES:
            with self.subTest(name=name):
                self.assertFalse(self.on_after_main(name, {}, {}))
                self.assertTrue(self.on_after_main(name, {}, {name: 1}))               # a JSON number
                self.assertTrue(self.on_after_main(name, {name: "1"}, {}))
                self.assertFalse(self.on_after_main(name, {name: "1"}, {name: "0"}))


if __name__ == "__main__":
    unittest.main()
