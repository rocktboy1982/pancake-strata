"""serve/test_tool_grammar.py - what serve/tool_grammar.py's grammar takes and refuses, token by token (llguidance over byte tokenizers).
Skipped without llguidance.    python -m unittest serve.test_tool_grammar -v
"""
from __future__ import annotations
import json
import os
import random
import re
import unittest

from serve import constrain as C
from serve import tool_grammar as G
from serve.frontend import parse_tool_call
from serve.server import IM_END, ByteTokenizer
from serve.test_constrain import need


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

    def setUp(self):
        self.said: list[str] = []

    def vocab(self, cls):
        if cls not in self.vocabs:
            tok = cls()
            self.vocabs[cls] = C.Vocab(tok, set(tok.encode(IM_END, parse_special=True)))
        return self.vocabs[cls]

    def matcher(self, cls, tools, called=()):
        v = self.vocab(cls)

        def made(text):
            return C._llg.LLMatcher(v.lltok, C._llg.LLMatcher.grammar_from_lark(text), log_level=0)

        def ok(text):
            m = made(text)
            return not m.is_error() and any(m.compute_bitmask()) and m.stop_reason() == "NotStopped"
        calls = G.Calls(v, self.said.append, ok)
        for fn in map(G.function_of, tools):
            calls.add(fn)
        for name in called:
            calls.add({"name": name}, free=True)
        m = made(calls.lark(False))
        self.assertFalse(m.is_error(), m.get_error())
        return m

    def walk(self, text, tools=None, cls=CallTokenizer, called=()):
        """The text the grammar let through before the token it refused; None: all of it, and it may end there."""
        v, m = self.vocab(cls), self.matcher(cls, TOOLS if tools is None else tools, called)
        ids = v.tok.encode(text, parse_special=True)
        for i, t in enumerate(ids):
            bits = m.compute_bitmask()
            self.assertEqual(C.Constraint.allowed(bits, t), bool(m.try_consume_tokens([t])), (text, i))       # the mask and the matcher agree
            if not C.Constraint.allowed(bits, t):
                return v.tok.decode(ids[:i])
        return None if m.is_accepting() else text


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
        for text in ("I look.\n\n" + call("stop") + "\n" + call("read", ("path", "x")), "Only prose, 1 < 2 and <b>.", "The `<tool_call>` tag opens a call.", ""):
            self.assertIsNone(self.walk(text, cls=TextTokenizer))           # (the whole turn: with the tag as one token the grammar is one call)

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

    def test_what_cannot_be_held_falls_back_alone(self):
        odd = [tool("a", {"x": {"type": "string", "pattern": "^(?=b)b$"}, "y": {"type": "integer"}}), tool("b", {"k": {"$ref": "#/nowhere"}, "y": {"type": "integer"}}),
               {"name": "c", "input_schema": {"anyOf": [{"type": "object"}, {"type": "string"}]}}, tool("d", {"y": {"type": "integer"}}, additionalProperties={"type": "boolean"}),
               tool("e", {"z": {"type": "string", "pattern": "^a{3}$", "maxLength": 2}, "o": {"type": "object", "properties": {"u": {"$ref": "#/nowhere"}}}}),
               {"name": "f", "parameters": {"type": "object"}}]
        for text in (call("a", ("x", "zz"), ("y", 1)), call("b", ("k", "any"), ("y", 2)), call("c", ("what", "ever")), call("d", ("y", 1), ("more", True)),
                     call("e", ("z", "q"), ("o", {"u": 1})), call("f", ("any", "thing")), call("old", ("p", "1"))):
            self.both(text, tools=odd, called=["old"])
        f = "<tool_call>\n<function="
        for good, bad in ((f + "a>\n<parameter=y>\n", "x"), (f + "d>\n<parameter=more>\n", "1"), (f + "d>\n<parameter=y>\n", "t"), (f + "e>\n<parameter=o>\n", "["), (f, "g")):
            self.refused(good, bad, tools=odd, called=["old"])
        text = "\n".join(self.said)
        for where in ("tool a, parameter x", "tool c", "tool e, parameter z", "tool e, parameter o"):
            self.assertIn(where, text)
        with self.assertRaises(ValueError):
            self.matcher(CallTokenizer, [])

    def test_many_parameters(self):
        for n in (12, 63, 64, 100):
            big = [tool("t", {f"p{i}": {"type": "integer"} if i % 2 else {"type": "string"} for i in range(n)}, [f"p{i}" for i in range(0, n, 3)])]
            args = [(f"p{i}", i if i % 2 else f"v{i}") for i in reversed(range(n))]
            self.assertIsNone(self.walk(call("t", *args), tools=big))
            self.assertIsNotNone(self.walk(call("t", *args[:-1]), tools=big))          # p0 is required
            self.assertIsNotNone(self.walk(call("t", *args[-2:], args[-1]), tools=big))

    def test_the_grammar_grows_with_the_parameters_not_their_orders(self):
        size = []
        for n in (10, 20):
            g = G.Calls(self.vocab(CallTokenizer), print, lambda text: True)
            g.add(tool("t", {f"p{i}": {"type": "string"} for i in range(n)})["function"])
            size.append(len(g.lark(False)))
        self.assertLess(size[1], 2 * size[0])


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
            m, text = self.matcher(type(v.tok), [one]), b"\n"
            m.consume_tokens([v.single("<tool_call>"), ord("\n")])
            for _ in range(900):
                if m.is_accepting():
                    break
                bits = m.compute_bitmask()
                may = [t for t in range(v.n) if C.Constraint.allowed(bits, t)]
                self.assertTrue(may and not set(may) & set(v.eos), (s, text))
                may = [t for t in may if not (text[-1:].isdigit() and v.tokens[t][:1] in b"eE")] or may      # (1e999 is a number, and infinite)
                k = next(k for k in range(len(goal), -1, -1) if text.endswith(goal[:k]))        # mostly on towards the end
                near = [t for t in may if v.tokens[t].startswith((goal[k:k + 1] or b"?", b"</", b"}", b"]", b"\xff</tool_call"))]
                t = r.choice(near if near and r.random() < .7 else may)
                text += v.tokens[t].lstrip(b"\xff")
                self.assertTrue(m.consume_token(t))
            if m.is_accepting():
                done += 1
                body = text.decode("utf-8", "replace")
                args = parse_tool_call(body[:body.rindex("</tool_call>")], one).arguments
                for k, x in args.items():
                    self.assertIn(k, s["properties"])
                    self.assertTrue(valid(x, s["properties"][k]) or not plain(x, s["properties"][k]) or "anyOf" in s["properties"][k] or "\ufffd" in str(x), (s, body, k))
                self.assertLessEqual(set(s["required"]), set(args), (s, body))
        self.assertGreater(done, self.ROUNDS // 3)

if __name__ == "__main__":
    unittest.main()
