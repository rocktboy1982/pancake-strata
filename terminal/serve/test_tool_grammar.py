"""serve/test_tool_grammar.py - STRATA_TOOL_MASK_ARGS=1 (serve/tool_grammar.py, constrain.ToolConstraint) without a GPU: what the
grammar takes and refuses token by token, random schemas against a plain JSON Schema check, and the switch over HTTP.
Skipped without llguidance.    python -m unittest serve.test_tool_grammar -v
"""
from __future__ import annotations
import json
import math
import os
import random
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import constrain as C
from serve import tool_grammar as G
from serve.frontend import parse_tool_call
from serve.server import IM_END, ByteTokenizer, MockEngine, Service, StrataEngine
from serve.test_constrain import FMT, TEMPLATE, Http, TagTokenizer, need


class TextTokenizer(ByteTokenizer):
    """<tool_call> and </tool_call> as plain text."""


class CallTokenizer(ByteTokenizer):
    """Both as one token, as the Qwen packs have them."""
    SPECIALS = ByteTokenizer.SPECIALS + [t for t in ("<tool_call>", "</tool_call>") if t not in ByteTokenizer.SPECIALS]


class WordTokenizer(CallTokenizer):
    """... and tokens of many bytes, which run over the borders of the grammar's parts."""
    WORDS = ['">', ">\n", "</", "<", "parameter", "function", "=", ">\n<", "\n</", "\n\n", '":', '": "', '", "', '"}', "}\n", "true", "12", "file",
             "path", "ab", "\n<", "name", "_path", ">\n\n", "1\n</", "]\n", "\n}", "e\n</"]

    def encode(self, text, parse_special=False, **kw):
        ids, out, base = super().encode(text, parse_special=parse_special), [], 256 + len(self.SPECIALS)
        while ids:
            w = max((w for w in self.WORDS if ids[:len(w)] == list(w.encode())), key=len, default=None)
            out.append(ids[0] if w is None else base + self.WORDS.index(w))
            ids = ids[1 if w is None else len(w):]
        return out

    def token_bytes(self, i):
        n = len(self.SPECIALS)
        return bytes([i]) if i < 256 else self.SPECIALS[i - 256].encode() if i < 256 + n else self.WORDS[i - 256 - n].encode()

    def decode(self, ids, **kw):
        return b"".join(map(self.token_bytes, ids)).decode("utf-8", "replace")

    @property
    def n_vocab(self):
        return 256 + len(self.SPECIALS) + len(self.WORDS)

    @property
    def types(self):
        return [1] * 256 + [4 if s in ("<tool_call>", "</tool_call>") else 3 for s in self.SPECIALS] + [1] * len(self.WORDS)


def tool(name, props=None, required=(), **more):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": props or {}, "required": list(required), **more}}}


def call(name, *args):
    return f"<tool_call>\n<function={name}>\n" + "".join(
        f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n" for k, v in args) + "</function>\n</tool_call>"


TOOLS = [
    tool("read", {"path": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}, "raw": {"type": "boolean"}}, ["path"]),
    tool("read_file", {"path": {"type": "string"}, "mode": {"enum": ["text", "bin"]}, "ratio": {"type": "number"}}, ["path", "mode"]),
    tool("edit", {"edits": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/edit"}}, "tag": {"anyOf": [{"type": "string", "enum": ["a", "b"]}, {"type": "null"}]}},
         ["edits"], **{"$defs": {"edit": {"type": "object", "properties": {"old": {"type": "string"}, "line": {"type": "integer"}}, "required": ["old"],
                                          "additionalProperties": False}}}),
    tool("find", {"id": {"type": "string", "pattern": "^[a-z]{2}-[0-9]+$"}, "q": {"type": "string", "minLength": 2, "maxLength": 5}, "day": {"type": "string", "format": "date"}}),
    tool("stop"),
]


class Base(unittest.TestCase):
    vocabs: dict = {}

    def vocab(self, cls):
        if cls not in self.vocabs:
            tok = cls()
            self.vocabs[cls] = C.Vocab(tok, set(tok.encode(IM_END, parse_special=True)))
        return self.vocabs[cls]

    def walk(self, text, tools=TOOLS, cls=CallTokenizer, **kw):
        """The text the mask let through before the token it refused; None: all of it, and the turn may end there."""
        v = self.vocab(cls)
        kw = {"single": False, "rf": None, "called": (), **kw}
        c = C.ToolConstraint(v, C.tool_matcher(v, tools, kw["called"], kw["single"], kw["rf"]), True, kw["single"], kw["rf"] is not None)
        ids = v.tok.encode(text, parse_special=True)
        for i, t in enumerate(ids):
            bits = c.mask()
            self.assertIsNone(c.failed, text)
            c.feed(t)
            if bits is not None:
                self.assertEqual(c.allowed(bits, t), c.failed is None, (text, i))      # the mask and the matcher agree
            if c.failed:
                return v.tok.decode(ids[:i])
        bits = c.mask()
        return None if bits is None or any(c.allowed(bits, e) for e in v.eos) else text


@need
class Holds(Base):
    def both(self, text, want=None, **kw):
        for cls in (CallTokenizer, TextTokenizer, WordTokenizer):
            with self.subTest(text=text, cls=cls.__name__):
                got = self.walk(text, cls=cls, **kw)
                if want is None:
                    self.assertIsNone(got)
                else:
                    self.assertIsNotNone(got)
                    self.assertTrue(want.startswith(got) and len(got) > len(want) - 16, (got, want))    # (a long token is refused at its start)

    def refused(self, good, bad, **kw):
        """`good` goes through, and the character(s) `bad` behind it do not."""
        self.both(good + bad, want=good + bad[:-1], **kw)

    def test_valid_calls(self):
        for text in (call("read", ("path", "a.txt")), call("read", ("raw", True), ("path", "x"), ("limit", 3)), call("stop"), call("find"),
                     call("read_file", ("mode", "bin"), ("ratio", -1.5e3), ("path", "")), call("find", ("id", "ab-12"), ("q", "h\u00e9llo"), ("day", "2027-01-02")),
                     call("edit", ("tag", None), ("edits", [{"old": "a</b>\n", "line": 2}, {"old": ""}])), call("edit", ("edits", [{"old": "x"}]), ("tag", "b")),
                     call("read", ("path", "x")).replace("x\n</p", "x\n</parameter>\n<parameter=raw>\nTrue\n</p")):
            self.both(text)
            self.both("I look.\n\n" + text + "\n" + call("stop"))
        self.both("Only prose, 1 < 2 and <b>.")
        self.both("The `<tool_call>` tag opens a call.")
        self.both("")

    def test_refusals(self):
        f = "<tool_call>\n<function="
        for good, bad in ((f, "x"), (f + "read", "_x"), (f + "stop>\n<", "p"), (f + "read>\n<parameter=", "q"), (f + "read>\n</", "f"),
                          (f + "read>\n<parameter=path>\na\n</parameter>\n<parameter=", "pa"), (f + "read>\n<parameter=limit>\n", "x"),
                          (f + "read>\n<parameter=limit>\n", "0"), (f + "read>\n<parameter=limit>\n3\n</parameter>\n</", "f"), (f + "read>\n<parameter=raw>\n", "1"),
                          (f + "read_file>\n<parameter=mode>\nb", "x"), (f + "read_file>\n<parameter=path>\nx\n</parameter>\n", "</"),
                          (f + 'edit>\n<parameter=edits>\n[{"', "x"), (f + 'edit>\n<parameter=edits>\n[', "]"), (f + 'edit>\n<parameter=edits>\n[{"line": ', '"'),
                          (f + 'edit>\n<parameter=edits>\n[{"line": 1', "}"), (f + "find>\n<parameter=id>\nab", "1"), (f + "find>\n<parameter=id>\nab-1", "x"),
                          (f + "find>\n<parameter=q>\nabcde", "f"), (f + "find>\n<parameter=day>\n2027-", "2")):
            self.refused(good, bad)

    def test_a_free_string_ends_where_the_parser_ends_it(self):
        inner = call("x", ("a", "1"))
        for value in ("a</parameter>\nb", "<p></parameter></p>", "one\n\n", "if a < b: </function>", "doc:\n" + inner + "\nend", "say <think>", inner + "\n" + inner):
            for args in ([("path", value)], [("path", value), ("limit", 2)], [("limit", 2), ("path", value)]):
                text = call("read", *args)
                self.both(text)
                got = parse_tool_call(text[len("<tool_call>"):-len("</tool_call>")], TOOLS[0]["function"])
                self.assertEqual(got.arguments, dict(args))
        self.both(call("read", ("path", "abc")).replace("\n</parameter>", ""))       # the close left out: the parser reads this one too
        self.refused(call("read", ("raw", True), ("limit", 2), ("path", "x"))[:-len("</function>\n</tool_call>")], "<parameter=")

    def test_nested_keys_in_any_order_each_once(self):
        address = {"type": "object", "properties": {"street": {"type": "string"}, "zip": {"type": "string", "pattern": "^[0-9]{5}$"}, "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2}},
                   "required": ["zip"]}
        tools = [tool("ship", {"to": address, "all": {"type": "array", "items": {"$ref": "#/$defs/n"}}, "any": {"type": "object", "properties": {"k": {"type": "integer"}}, "additionalProperties": True}},
                      **{"$defs": {"n": {"type": "object", "properties": {"v": {"type": ["integer", "null"]}, "next": {"$ref": "#/$defs/n"}}}}})]
        for v in ({"zip": "12345", "street": "x"}, {"tags": ["a", "b"], "street": "", "zip": "00000"}, {"zip": "12345"}):
            self.both(call("ship", ("to", v)), tools=tools)
        self.both(call("ship", ("all", [{}, {"next": {"next": {"v": None}, "v": 1}}]), ("any", {"z": [1, {"y": 2}], "k": 3})), tools=tools)
        f = "<tool_call>\n<function=ship>\n<parameter="
        for good, bad in ((f + 'to>\n{"street": "x"', "}"), (f + 'to>\n{"zip": "1234', '"'), (f + 'to>\n{"zip": "12345", "', "z"), (f + 'to>\n{"', "c"), (f + 'to>\n{"tags": ["a", "b"', ","),
                          (f + 'all>\n[{"next": {"', "w"), (f + 'any>\n{"k": ', '"')):
            self.refused(good, bad, tools=tools)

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

    def test_what_cannot_be_held_falls_back_alone(self):
        odd = [tool("a", {"x": {"type": "string", "pattern": "^(?=b)b$"}, "y": {"type": "integer"}}), tool("b", {"k": {"$ref": "#/nowhere"}, "y": {"type": "integer"}}),
               {"name": "c", "input_schema": {"anyOf": [{"type": "object"}, {"type": "string"}]}}, tool("d", {"y": {"type": "integer"}}, additionalProperties={"type": "boolean"}),
               tool("e", {"z": {"type": "string", "pattern": "^a{3}$", "maxLength": 2}, "o": {"type": "object", "properties": {"u": {"$ref": "#/nowhere"}}}}),
               {"name": "f", "parameters": {"type": "object"}}]
        C._noted.clear()
        with mock.patch("builtins.print") as said:
            for text in (call("a", ("x", "zz"), ("y", 1)), call("b", ("k", "any"), ("y", 2)), call("c", ("what", "ever")), call("d", ("y", 1), ("more", True)),
                         call("e", ("z", "q"), ("o", {"u": 1})), call("f", ("any", "thing")), call("old", ("p", "1"))):
                self.both(text, tools=odd, called=["old"])
            f = "<tool_call>\n<function="
            for good, bad in ((f + "a>\n<parameter=y>\n", "x"), (f + "d>\n<parameter=more>\n", "1"), (f + "d>\n<parameter=y>\n", "t"), (f + "e>\n<parameter=o>\n", "["), (f, "g")):
                self.refused(good, bad, tools=odd, called=["old"])
        text = "\n".join(str(c.args[0]) for c in said.call_args_list)
        for where in ("tool a, parameter x", "tool c", "tool e, parameter z", "tool e, parameter o"):
            self.assertIn(where, text)
        with self.assertRaises(ValueError):
            C.tool_matcher(self.vocab(CallTokenizer), [])

    def test_many_parameters(self):
        for n in (12, 63, 64, 100):
            big = [tool("t", {f"p{i}": {"type": "integer"} if i % 2 else {"type": "string"} for i in range(n)}, [f"p{i}" for i in range(0, n, 3)])]
            args = [(f"p{i}", i if i % 2 else f"v{i}") for i in reversed(range(n))]
            self.assertIsNone(self.walk(call("t", *args), tools=big))
            self.assertIsNotNone(self.walk(call("t", *args[:-1]), tools=big))          # p0 is required
            self.assertIsNotNone(self.walk(call("t", *args[-2:], args[-1]), tools=big))

    def test_the_grammar_grows_with_the_parameters_not_their_orders(self):
        size = [len(G.Calls(self.vocab(CallTokenizer), print, lambda text: True).rules) for _ in (1,)]
        for n in (10, 20):
            g = G.Calls(self.vocab(CallTokenizer), print, lambda text: True)
            g.add(tool("t", {f"p{i}": {"type": "string"} for i in range(n)})["function"])
            size.append(len(g.lark(False)))
        self.assertLess(size[2], 2 * size[1])


# ------------------------------------------------------------------------------------- against a plain schema check
def valid(v, s) -> bool:
    """A plain JSON Schema check of the keywords schema() below writes."""
    if "anyOf" in s:
        return any(valid(v, x) for x in s["anyOf"])
    if "enum" in s:
        return any(type(v) is type(x) and v == x for x in s["enum"])
    kind = {str: "string", bool: "boolean", int: "integer", float: "number", list: "array", dict: "object", type(None): "null"}[type(v)]
    if s["type"] != kind and (s["type"], kind) != ("number", "integer"):
        return False
    if kind in ("integer", "number"):
        return s.get("minimum", v) <= v <= s.get("maximum", v)
    if kind == "string":
        return s.get("minLength", 0) <= len(v) <= s.get("maxLength", len(v)) and re.search(s.get("pattern", ""), v) is not None
    if kind == "array":
        return s.get("minItems", 0) <= len(v) <= s.get("maxItems", len(v)) and all(valid(x, s["items"]) for x in v)
    return kind != "object" or (set(s["required"]) <= set(v) <= set(s["properties"]) and all(valid(x, s["properties"][k]) for k, x in v.items()))


def schema(r, depth=0):
    """(a random schema, a maker of values it takes)."""
    kind = r.choice(["string", "string", "enum", "integer", "number", "boolean", "pattern", "length", "maybe"] + ["array", "object"] * (depth < 3))
    if kind == "string":
        return {"type": "string"}, lambda: "".join(r.choice(['a', ' ', '\n', '"', '<', '\\', '\u00e9', '</b>', '{', '1']) for _ in range(r.randrange(9)))
    if kind == "enum":
        words = r.sample(["red", "green", "dark red", "r", "re", "x-1"], 3) if r.random() < .7 else r.sample([1, 2, 10, 12, None], 3)
        return {"enum": words, **({"type": "string"} if isinstance(words[0], str) else {})}, lambda: r.choice(words)
    if kind == "integer":
        lo = r.randrange(-20, 20)
        return {"type": "integer", "minimum": lo, "maximum": lo + 150}, lambda: r.randint(lo, lo + 150)
    if kind == "number":
        return {"type": "number"}, lambda: r.choice([0, -3, 1.5, 2e-3, 1e21])
    if kind == "boolean":
        return {"type": "boolean"}, lambda: r.random() < .5
    if kind == "pattern":
        return {"type": "string", "pattern": "^[a-c]+/[0-9]{2}$"}, lambda: "".join(r.choices("abc", k=r.randint(1, 4))) + f"/{r.randrange(100):02}"
    if kind == "length":
        return {"type": "string", "minLength": 2, "maxLength": 6}, lambda: "".join(r.choices("xy z\u00e9", k=r.randint(2, 6)))
    if kind == "maybe":
        s, make = schema(r, 3)
        return {"anyOf": [s, {"type": "null"}]}, lambda: make() if r.random() < .6 else None
    if kind == "array":
        s, make = schema(r, depth + 1)
        return {"type": "array", "items": s, "minItems": 1, "maxItems": 4}, lambda: [make() for _ in range(r.randint(1, 4))]
    return objects(r, depth + 1)


def objects(r, depth=0):
    props = {f"{r.choice(['name', 'name_x', 'id', 'file'])}{i or ''}": schema(r, depth) for i in range(r.randint(1, 6 if depth == 0 else 3))}
    need_ = [k for k in props if r.random() < .5]

    def make():
        keys = [k for k in props if k in need_ or r.random() < .6]
        r.shuffle(keys)
        return {k: props[k][1]() for k in keys}
    return {"type": "object", "properties": {k: s for k, (s, _) in props.items()}, "required": need_, "additionalProperties": False}, make


def plain(v, s):
    """What the parser cannot give back as it is: an optional string that reads as JSON (frontend.coerce_value)."""
    return not ("anyOf" in s and isinstance(v, str))


@need
class Random(Base):
    ROUNDS = int(os.environ.get("TOOL_GRAMMAR_ROUNDS", "60"))

    def broken(self, r, args, s):
        """`args` with one thing wrong, somewhere in it."""
        out, keys = json.loads(json.dumps(args)), list(s["properties"])
        how, k = r.choice(["drop", "name", "value", "value", "value", "deep", "deep"]), r.choice(keys)
        if how == "drop":
            out.pop(k, None)
        elif how == "name":
            out[k + "_"] = "x"
        elif how == "value" or not isinstance(out.get(k), (list, dict)) or not out[k]:
            out[k] = r.choice(["zz", "", 7.5, -999, True, None, [], {}, [1], {"q": 1}])
        elif isinstance(out[k], list):
            out[k][-1] = r.choice(["zz", -999.5, {"q": 1}, [[]]])
        else:
            out[k][r.choice([*out[k], "new"])] = r.choice(["zz", -999.5, {"q": 1}])
        return out

    def test_random_schemas(self):
        r, bad = random.Random(20270102), 0
        for n in range(self.ROUNDS):
            s, make = objects(r)
            tools = [TOOLS[0], {"name": "t", "parameters": s}, TOOLS[1]]
            cls = (CallTokenizer, TextTokenizer, WordTokenizer)[n % 3]
            for _ in range(4):
                args = make()
                self.assertTrue(valid(args, s))
                text = call("t", *args.items())
                with self.subTest(n=n, schema=s, text=text):
                    self.assertIsNone(self.walk(text, tools=tools, cls=cls))
                    if all(plain(v, s["properties"][k]) for k, v in args.items()):
                        self.assertEqual(parse_tool_call(text[11:-12], tools[1]).arguments, args)
                worse = self.broken(r, args, s)
                # a value that stands as text is that text: 7.5 for a string is "7.5"
                read = {k: v if isinstance(v, str) or valid(v, s["properties"].get(k, {"enum": []})) or not valid(json.dumps(v), s["properties"].get(k, {"enum": []}))
                        else json.dumps(v) for k, v in worse.items()}
                if not valid(read, s):
                    bad += 1
                    with self.subTest(n=n, schema=s, worse=worse):
                        self.assertIsNotNone(self.walk(call("t", *worse.items()), tools=tools, cls=cls))
        self.assertGreater(bad, self.ROUNDS)

    def test_any_walk_ends_in_a_valid_call(self):
        """Tokens drawn at random from the masks: never a dead end, and the call that comes out follows its schema."""
        r, done, goal = random.Random(7), 0, b'"\n</parameter>\n</function>\n</tool_call>'
        for n in range(self.ROUNDS):
            s, _ = objects(r)
            v = self.vocab((CallTokenizer, WordTokenizer)[n % 2])
            one = {"name": "t", "parameters": s}
            c, text = C.ToolConstraint(v, C.tool_matcher(v, [one]), True), b"\n"
            c.feed(c.tool_call)
            c.feed(ord("\n"))
            for _ in range(900):
                bits = c.mask()
                self.assertIsNone(c.failed, (s, text))
                if bits is None:
                    break
                may = [t for t in range(v.n) if c.allowed(bits, t)]
                self.assertTrue(may and not set(may) & set(v.eos), (s, text))
                may = [t for t in may if not (text[-1:].isdigit() and v.tokens[t][:1] in b"eE")] or may      # (1e999 is a number, and infinite)
                k = next(k for k in range(len(goal), -1, -1) if text.endswith(goal[:k]))        # mostly on towards the end
                near = [t for t in may if v.tokens[t].startswith((goal[k:k + 1] or b"?", b"</", b"}", b"]", b"\xff</tool_call"))]
                t = r.choice(near if near and r.random() < .7 else may)
                text += v.tokens[t].lstrip(b"\xff")
                c.feed(t)
            if c.idle:
                done += 1
                body = text.decode("utf-8", "replace")
                args = parse_tool_call(body[:body.rindex("</tool_call>")], one).arguments
                for k, x in args.items():
                    self.assertIn(k, s["properties"])
                    self.assertTrue(valid(x, s["properties"][k]) or not plain(x, s["properties"][k]) or "anyOf" in s["properties"][k] or "\ufffd" in str(x), (s, body, k))
                self.assertLessEqual(set(s["required"]), set(args), (s, body))
        self.assertGreater(done, self.ROUNDS // 3)


# ------------------------------------------------------------------------------------------------ one turn, and the server
@need
class Turn(Base):
    def turn(self, text="", cls=CallTokenizer, **kw):
        v = self.vocab(cls)
        c = C.ToolConstraint(v, C.tool_matcher(v, TOOLS), **{"armed": True, **kw})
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
        c.restart(c.vocab.tok.encode("<tool_call>\n<function=", parse_special=True))
        self.assertIsNone(c.failed)
        self.assertTrue(c.reply().startswith("MK "))

    def test_the_loop_guard_stays_and_the_mask_follows_what_it_keeps(self):
        from serve.test_loop_guard import BLOCK, HEAD, LoopingEngine, Server as Guarded, run
        for cls in (CallTokenizer, TextTokenizer):
            class Engine(LoopingEngine):
                supports_mask, info = True, {}

                def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                    for t in super().generate(ids, max_new, sampling, cancel):
                        sampling[C.KEY].feed(t)             # (as StrataEngine does: before the guard reads it)
                        yield t
            tok = cls()
            eng = Engine(tok, HEAD, BLOCK, escape="and so on.\n\n" + call("stop"))
            with mock.patch.dict(os.environ, {"STRATA_TOOL_MASK_ARGS": "1"}):
                run(Guarded().service(eng), tools=[t["function"] for t in TOOLS])
            c = eng.calls[-1][2][C.KEY]
            self.assertGreater(len(eng.calls), 1)
            self.assertLess(len(c.fed), eng.made)
            last = eng.calls[-1][0][2:] + tok.encode("and so on.\n\n" + call("stop"), parse_special=True)
            self.assertEqual((c.failed, c.fed[:len(last)]), (None, last))

    def test_a_set_is_compiled_once(self):
        v = self.vocab(CallTokenizer)
        with mock.patch.object(C, "_compile_tools", wraps=C._compile_tools) as made:
            for _ in range(3):
                C.tool_matcher(v, [tool("only_here")])
            self.assertEqual(made.call_count, 1)
            for i in range(C.TOOL_SETS + 2):
                C.tool_matcher(v, [tool(f"t{i}")])
            self.assertEqual(len(v.tool_sets), C.TOOL_SETS)


@need
class Check(Base):
    """GEN mask=2: the engine shows a window's tokens behind it (MV, ToolConstraint.check) instead of asking for masks before it."""

    def pair(self, cls, tools):
        v = self.vocab(cls)
        return v, *(C.ToolConstraint(v, C.tool_matcher(v, tools), True) for _ in range(2))

    def test_the_same_tokens_stand_and_the_same_mask_comes_back(self):
        r = random.Random(3)
        helper, refusals = Random(), 0
        for n in range(Random.ROUNDS):
            s, make = objects(r)
            tools = [TOOLS[0], {"name": "t", "parameters": s}]
            args = make() if n % 3 else helper.broken(r, make(), s)
            text = "Look: " + call("t", *args.items()) + "\n" + call("read", ("path", "a")) + " ok."
            v, before, fast = self.pair((CallTokenizer, TextTokenizer, WordTokenizer)[n % 3], tools)
            ids, i = v.tok.encode(text + IM_END, parse_special=True), 0
            while i < len(ids):
                window = ids[i:i + r.randint(1, 9)]
                got, want = fast.check(window), "MO"
                for k, t in enumerate(window):
                    bits = before.mask()
                    self.assertIsNone(before.failed)
                    if bits is not None and not before.allowed(bits, t):
                        want = f"MR {k} " + C.base64.b64encode(bits).decode()
                        break
                    before.feed(t)
                self.assertEqual(got, want, (text, i))
                if want != "MO":
                    refusals += 1
                    break
                for t in window:
                    fast.feed(t)
                self.assertEqual((fast.ahead, fast.fed), ([], before.fed))
                i += len(window)
        self.assertGreater(refusals, 5)

    def test_the_same_reply_for_a_seed(self):
        """A model of random scores, greedy and with a seed's own noise on every token's score (that is how a draw by temperature can
        be written): masks before every token, and windows that run free and are checked, write the same ids.  With tokens of many bytes
        both texts follow the grammar, but where only one text can follow, llguidance's mask holds its usual split alone (`>\\n<`), and
        the check lets the model's own (`>\\n`, `<`) stand."""
        for seed in range(6):
            for cls in (CallTokenizer, WordTokenizer):
                v, before, fast = self.pair(cls, TOOLS)
                wish = v.tok.encode("Hm. " + call("read", ("limit", 5), ("path", "x y")) + "\n" + call("stop"), parse_special=True)

                def score(ids, noise):
                    r = random.Random(f"{ids[-3:]} {len(ids)}")
                    row = [r.gauss(0, 1) for _ in range(v.n)]
                    row[wish[len(ids)] if len(ids) < len(wish) else v.eos[0]] += r.choice((9, 9, 9, 2))
                    g = random.Random(f"{seed} {len(ids)}")
                    return [x - math.log(-math.log(g.random() or .5)) for x in row] if noise else row

                def pick(row, bits=None):
                    return max((t for t in range(v.n) if bits is None or C.Constraint.allowed(bits, t)), key=row.__getitem__)
                for noise in (False, True):
                    a, b = [], []
                    before.restart()
                    fast.restart()
                    while len(a) < 90 and (not a or a[-1] not in v.eos):
                        a.append(pick(score(a, noise), before.mask()))
                        before.feed(a[-1])
                    while len(b) < 90 and (not b or b[-1] not in v.eos):
                        window = []
                        for _ in range(5):
                            window.append(pick(score(b + window, noise)))
                        answer = fast.check(window)
                        if answer != "MO":
                            k, bits = int(answer.split()[1]), C.base64.b64decode(answer.split()[2])
                            window = window[:k] + [pick(score(b + window[:k], noise), bits)]
                            self.redrawn += 1
                        for t in window:                # (up to the turn's end, as the engine emits them)
                            b.append(t)
                            fast.feed(t)
                            if t in v.eos or len(b) == 90:
                                break
                    self.assertIsNone(fast.failed)
                    if cls is CallTokenizer:
                        self.assertEqual(a, b)
                    judge = C.ToolConstraint(v, C.tool_matcher(v, TOOLS), True)
                    for t in b:
                        judge.feed(t)
                    self.assertIsNone(judge.failed)
        self.assertGreater(self.redrawn, 10)
    redrawn = 0

    def test_a_refused_draw_taken_again_has_the_masked_distribution(self):
        """By temperature alone: q(y) + q(not allowed) * p(y) = p(y)."""
        r = random.Random(1)
        row = [math.exp(r.gauss(0, 2)) for _ in range(50)]
        allowed = set(r.sample(range(50), 20))
        q, inside = [x / sum(row) for x in row], sum(row[t] for t in allowed)
        for t in range(50):
            p = row[t] / inside if t in allowed else 0.0
            self.assertAlmostEqual((q[t] if t in allowed else 0.0) + (1 - sum(q[a] for a in allowed)) * p, p)

    def test_the_engine_may_keep_less_than_it_showed(self):
        v, _, c = self.pair(CallTokenizer, TOOLS)
        ids = v.tok.encode(call("read", ("path", "ab")), parse_special=True)
        self.assertEqual(c.check(ids[:20]), "MO")
        for t in ids[:12]:
            c.feed(t)
        self.assertEqual(c.check(ids[12:]), "MO")
        for t in ids[12:]:
            c.feed(t)
        self.assertEqual((c.idle, c.failed, c.ahead), (True, None, []))
        self.assertTrue(c.check([c.tool_call, *v.eos]).startswith("MR 1 "))      # no end inside a call
        self.assertEqual(c.check([ord("a"), v.eos[0], c.tool_call, ord("x")]), "MO")       # nothing behind the end is emitted

    @unittest.skipIf(os.name == "nt", "the fake engine is started through a POSIX shell script")
    def test_over_the_pipe(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"FAKE_LOG": d + "/log", "STRATA_TOOL_MASK_ARGS": "1"}):
            exe = Path(d, "strata")
            exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{Path(C.__file__).with_name("fake_mask_engine.py")}" "$@"\n')
            exe.chmod(0o755)
            os.environ["FAKE_SCRIPT"] = "Look.\n\n" + Server.WRONG.replace("reed", "rxead") + "\n" + call("stop")
            engine = StrataEngine(str(exe), ["--max-context", "65536", "--check"])
            try:
                svc, tools = Service(engine, TextTokenizer(), TEMPLATE), [t["function"] for t in TOOLS]
                got = [x.call for k, x in svc.run(svc.tok.encode("go"), False, tools, 999, {}, threading.Event()) if k == "event" and x.kind == "tool_call"]
                self.assertEqual([(c.name, c.arguments) for c in got], [("read", {"limit": 7, "path": "a.c"}), ("stop", {})])
                gen = engine.generate([1, 2], 99, svc._with_constraint({}, tools, False, called=["read"]), threading.Event())
                next(gen)
                gen.close()                             # stopped while the engine waits for an answer
                self.assertEqual(len(list(engine.generate([1, 2], 9, {}, threading.Event()))), 9)
            finally:
                engine.close()
            self.assertEqual(set(Path(d, "log").read_text().split()), {"MO", "MR"})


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

    def test_neither_the_guard_nor_the_engine_grammar_beside_it(self):
        from serve import grammar as grammar_api, tool_guard
        self.engine.info = {"tool_guard": "1"}
        with mock.patch.dict(os.environ, {"STRATA_TOOL_GUARD": "1"}):
            held = self.svc._with_constraint({grammar_api.REQUEST_KEY: {"kind": "tools"}}, TOOLS, False, called=["read"])
            self.assertNotIn(grammar_api.REQUEST_KEY, held)
            self.assertIsNone(tool_guard.for_request(self.svc, held, TOOLS, [], False))
            self.assertIsNotNone(tool_guard.for_request(self.svc, {}, TOOLS, [], False))


@need
class Unchanged(unittest.TestCase):
    def test_the_grammars_without_the_switch(self):
        """Byte for byte those of v0.2.49."""
        tok = TagTokenizer()
        v = C.Vocab(tok, set(tok.encode(IM_END, parse_special=True)))
        tag = f"<[{v.single('<tool_call>')}]>"
        head, rest = "start: WS? answer\nWS: /[ \\t\\r\\n]+/\n", "REST: /[\\s\\S]*/\n"
        prose = "answer: calls | PROSE\nPROSE: /[^<][\\s\\S]*/\n"
        for args, want in (((None, True, v), head + prose + f"calls: {tag} REST\n" + rest),
                           ((None, True, v, ["a", "ab"]), head + prose + f"calls: {tag} WS? NAME REST\nNAME: /(?:ab|a)[\\s<]/\n" + rest),
                           ((FMT, True, v), head + "answer: json | calls\njson: %json " + json.dumps(FMT["json_schema"]["schema"]) + f"\ncalls: {tag} REST\n" + rest)):
            self.assertEqual(C.grammar(*args), want)


class Configure(unittest.TestCase):
    def test_the_run_configs_env_wins(self):
        with mock.patch.dict(os.environ, {"STRATA_TOOL_MASK_ARGS": "0"}):
            C.configure({"STRATA_TOOL_MASK_ARGS": "1", "OTHER_SWITCH": "x"})
            self.assertEqual(os.environ["STRATA_TOOL_MASK_ARGS"], "1")
            self.assertNotIn("OTHER_SWITCH", os.environ)
            C.configure(None)
            self.assertEqual(os.environ["STRATA_TOOL_MASK_ARGS"], "1")


if __name__ == "__main__":
    unittest.main()
