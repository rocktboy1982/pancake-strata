"""serve/tool_grammar.py - a request's tools as a Lark grammar that holds the whole call, for llguidance (serve/constrain.py).

    <tool_call>\\n<function=NAME>\\n<parameter=NAME>\\nVALUE\\n</parameter>\\n ... </function>\\n</tool_call>

Held: the tool's name; the parameters' names, in any order, each once (llguidance's rule parameter: one bit per parameter, so the
grammar grows with their number and not with their orders); the required ones before the close; and the values:
  * anything but a string is JSON: its objects and arrays by rules of this file (keys in any order, each once), all else by
    llguidance's %json with the value's own schema, which wants the keys of the few objects left to it (ONLY_JSON) in the
    schema's order.  An object that lists `properties` and does not speak of others takes only those;
  * a string stands in the call as it is, so its enum / const, pattern, minLength / maxLength (to MAX_LENGTH) and the formats of
    FORMATS are written as a regex here;
  * a free string ends where the server's parser ends it (frontend.param_end): at a `</parameter>` that the next `<parameter=` or
    `</function>` follows, outside a call the string itself quotes.  While required parameters are missing no `</` may follow one.
Not held: what llguidance leaves out of a JSON schema (it says so, and the log repeats it), a pattern with look-around or anchors
inside it, other formats, conditions over several parameters (anyOf / if / dependentRequired beside `properties`), "each once" from
the 64th parameter on and for names that `additionalProperties` lets in.  A schema that cannot be held costs that parameter or that
tool alone its check, with one log line that names it.
"""
from __future__ import annotations

import json
import re
from urllib.parse import unquote

from serve.frontend import CALL_END, CALL_START, FUNC_END, FUNC_START, PARAM_END, PARAM_START, declared_type

BITS = 63                               # of llguidance's rule parameter (it has 64, but a condition counts to 63)
MAX_LENGTH, MAX_DEPTH = 512, 16
NOTES = {"title", "description", "default", "examples", "example", "deprecated", "readOnly", "writeOnly", "$comment", "$schema", "$id",
         "$defs", "definitions"}        # keywords that say nothing about a value
ONLY_JSON = ("enum", "const", "if", "not", "patternProperties", "propertyNames", "minProperties", "maxProperties", "dependentRequired",
             "dependentSchemas", "dependencies", "unevaluatedProperties", "prefixItems", "contains")     # left to %json
TYPES = ("string", "integer", "number", "boolean", "null", "array", "object")
OPTIONS = {"lenient": True, "coerce_one_of": True, "json_allow_general_unicode_escapes": True}     # of llguidance's %json
_DATE = r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"
_TIME = r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\.[0-9]+)?(?:[zZ]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
_BYTE = r"(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])"
FORMATS = {"date": _DATE, "time": _TIME, "date-time": _DATE + "[tT]" + _TIME, "ipv4": rf"(?:{_BYTE}\.){{3}}{_BYTE}",
           "uuid": "[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"}


def ref_target(ref, root):
    """What a local $ref names, or None."""
    if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
        return None
    for part in ref.split("/")[1:]:
        part = unquote(part).replace("~1", "/").replace("~0", "~")
        root = root.get(part) if isinstance(root, dict) else \
            root[int(part)] if isinstance(root, list) and part.isdigit() and int(part) < len(root) else None
    return root


# ------------------------------------------------------------------------------------------------ the schemas
def _both(a, b):
    """One schema that says what `a` and `b` say, or None when that takes more than putting them together."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    out = dict(a)
    for k, v in b.items():
        if k in NOTES or k not in out or out[k] == v:
            out[k] = v
        elif k == "required" and isinstance(v, list) and isinstance(out[k], list):
            out[k] = out[k] + [x for x in v if x not in out[k]]
        elif k == "properties" and isinstance(v, dict) and isinstance(out[k], dict) and not set(v) & set(out[k]):
            out[k] = {**out[k], **v}
        elif k == "type":
            x, y = (t if isinstance(t, list) else [t] for t in (out[k], v))
            out[k] = [t for t in x if t in y or (t == "integer" and "number" in y)] + ["integer"] * ("number" in x and "integer" in y and "integer" not in x)
        else:
            return None
    return out


def _flat(schema, root, depth=0):
    """`schema` with its own $ref and allOf put into it; None: not possible."""
    if schema is True:
        return {}
    if not isinstance(schema, dict) or depth > MAX_DEPTH:
        return None
    out = {k: v for k, v in schema.items() if k not in ("$ref", "allOf")}
    for part in ([ref_target(schema["$ref"], root)] if "$ref" in schema else []) + list(schema.get("allOf") or []):
        out = _both(_flat(part, root, depth + 1), out)
    return out


def _kinds(schema, root, depth=0):
    """A parameter's schema as a list of ("text", schema) - a string, written as it is - and ("json", schema); None: any text."""
    s = _flat(schema, root, depth)
    if s is None or depth > MAX_DEPTH:
        return None
    for key in ("anyOf", "oneOf"):
        if isinstance(s.get(key), list) and s[key]:
            out, rest = [], {k: v for k, v in s.items() if k != key}
            for part in s[key]:
                found = _kinds(_both(_flat(part, root, depth + 1), rest), root, depth + 1)
                if found is None:
                    return None
                out += found
            return out
    types = s.get("type", "object" if "properties" in s else "array" if "items" in s else None)
    types = types if isinstance(types, list) else [types] if types is not None else []
    if "const" in s or "enum" in s:
        values = [s["const"]] if "const" in s else s["enum"]
        if not isinstance(values, list) or not values:
            return None
        text, other = [v for v in values if isinstance(v, str)], [v for v in values if not isinstance(v, str)]
        rest = {k: v for k, v in s.items() if k not in ("const", "enum")}
        return ([("text", {**rest, "enum": text})] if text and (not types or "string" in types) else []) + \
               ([("json", {"enum": other})] if other and types != ["string"] else [])
    if not types or any(t not in TYPES for t in types):
        return None
    other = [t for t in types if t != "string"]
    return ([("text", s)] if "string" in types else []) + ([("json", {**s, "type": other[0] if len(other) == 1 else other})] if other else [])


def _standalone(schema, root) -> dict:
    """`schema` as a document of its own: what its $refs name goes into its $defs."""
    names, defs = {}, {}

    def walk(node):
        if not isinstance(node, dict):
            return node
        out = {}
        for k, v in node.items():
            if k in ("properties", "patternProperties", "dependentSchemas") and isinstance(v, dict):
                out[k] = {name: walk(x) for name, x in v.items()}
            elif k not in NOTES and k != "$ref":
                out[k] = v if k in ("enum", "const") else [walk(x) for x in v] if isinstance(v, list) else walk(v)
        if node.get("properties") and not any(k in node for k in ("additionalProperties", "patternProperties", "anyOf", "oneOf", "allOf", "if", "$ref")):
            out["additionalProperties"] = False
        if "$ref" in node:
            ref = node["$ref"]
            if ref not in names:
                target = ref_target(ref, root)
                if target is None:
                    raise ValueError(f"$ref {ref!r} names nothing in the tool's schema")
                names[ref] = f"d{len(names)}"
                defs[names[ref]] = walk(target)
            out["$ref"] = "#/$defs/" + names[ref]
        return out
    out = walk(schema)
    return {**out, "$defs": defs} if defs else out


def _regex(pattern: str) -> str | None:
    """A schema's `pattern` (found anywhere in the string) as a Lark regex over the whole string; None: not one it can be."""
    parts, cur, depth, cls, i = [], "", 0, False, 0
    start = end = False                 # of the branch being read: anchored there
    any_text = "(?s:.*)"

    def close():
        parts.append(("" if start else any_text) + "(?:" + cur + ")" + ("" if end else any_text))
    while i < len(pattern):
        c, two = pattern[i], pattern[i:i + 2]
        if c == "\\":
            if len(two) < 2 or two[1] in "bBAZzGkpP123456789" or (cls and two[1] in "DWS"):
                return None
            sets = {"d": "0-9", "w": "A-Za-z0-9_"}.get(two[1].lower())
            two = two if sets is None else sets if cls else f"[{'^' * two[1].isupper()}{sets}]"
            cur, i = cur + two, i + 1
        elif end and c != "|":
            return None                 # text behind a `$`
        elif cls:
            cls = c != "]" or cur.endswith(("[", "[^")) and not cur.endswith(("\\[", "\\[^"))
            cur += "\\" * (c in "[&~/") + c
        elif c == "^" and not cur and depth == 0:
            start = True
        elif c == "$" and depth == 0:
            end = True
        elif c in "^$" or two == "(?" and pattern[i:i + 3] != "(?:":
            return None
        elif c == "|" and depth == 0:
            close()
            cur, start, end = "", False, False
        else:
            cls, depth = c == "[", depth + (c == "(") - (c == ")")
            cur += "\\/" if c == "/" else "\\n" if c == "\n" else c
        i += 1
    close()
    try:
        re.compile(pattern)
    except re.error:
        return None
    return "/" + "|".join(parts) + "/"


# ------------------------------------------------------------------------------------------------ the grammar
def function_of(tool) -> dict:
    """A tool's function in any API's shape; {} for none."""
    fn = tool.get("function") if isinstance(tool, dict) and isinstance(tool.get("function"), dict) else tool
    return fn if isinstance(fn, dict) and isinstance(fn.get("name"), str) else {}


_WRITABLE = re.compile(r"[^<>\s\"\\\x00-\x1f]{1,200}")       # a name a tag can carry


class Calls:
    """The rules of one request's tools.  `say(text)`: one log line.  `ok(grammar)`: does it compile and allow a first token?
    Asked for a string's pattern and lengths (they may leave no string at all), and when `careful` for every JSON schema."""

    def __init__(self, vocab, say, ok, careful: bool = False):
        self.say, self.ok, self.careful = say, ok, careful
        self.rules, self.known, self.trees, self.calls = [], {}, {}, []
        self.tag, self.end = vocab.single(CALL_START), vocab.single(CALL_END)
        if any(vocab.single(x) is not None for x in (FUNC_START, FUNC_END, PARAM_START, PARAM_END)) or (self.tag is None) != (self.end is None):
            raise ValueError("this pack writes a call's inner tags as special tokens")
        self.close = f"<[{self.end}]>" if self.end is not None else json.dumps(CALL_END)
        typed = [i for i in vocab.specials if not vocab.tokens[i].startswith(b"\xff<|")]       # <think>, ...: not the turn's own (<|im_end|>)
        self._texts([i for i in typed if i not in (self.tag, self.end)])

    def _texts(self, free):
        """The rules of free text inside a call, from small terminals (one regex that says it all is too much for llguidance).
        `o`: text after which more may come; `u`: text that ends in a `</parameter>`, which closes the value if the right tag follows
        (fp: the next parameter's, fe: the function's end) and is a part of it if not (NEXT: the texts a close may not be followed by)."""
        ws, one = r"[ \t\r\n]*", self.end is not None
        self.rules += [r"NOCLOSE: ~/(?s:.*)<\/parameter>(?s:.*)/", "WSS: /[ \\t\\r\\n]+/", r"CLOSE: /(?s:.*)<\/parameter>/",
                       r"QUOTE: /(?s:.*)<function=[^<>\s]+>\s*<parameter=/", "quote[lazy]: QUOTE", r"quoted[lazy]: /(?s:.*)<\/function>/",
                       rf"LOST: /(?s:.*)\n<\/function>{ws}{'' if one else '<' + chr(92) + '/tool_call>'}/", "CHUNK: /(?s:.+)/", r"w: /[ \t\r\n]+/?",
                       rf"PARAM: /{ws}<parameter=/", rf"FEND: /{ws}<\/function>/", "close[lazy]: CLOSE",
                       f"q: quoted (WSS? {self.close})?" if one else "q: quoted", f'fe: u FEND "\\n" {self.close} | o ' + (f"LOST {self.close} | u LOSTN {self.close}" if one else "lost | u lostn"),
                       "fp: u PARAM", "fpm: um PARAM"]
        # the tags this pack has one token for may stand in a value too (a file about chat templates): a regex cannot name them
        if one:
            self.rules += [f"tags: <[{','.join(map(str, sorted([*free, self.tag])))}]>", f"fbody: (CHUNK? tags)* VF {self.close}", r"VF: /(?s:.*)<\/function>\s*/",
                           "LOSTN: LOST & ~NEXT"]
        else:
            self.rules += ["lost[lazy]: LOST", "lostn[lazy]: LOST & ~NEXT", r"fbody[lazy]: /(?s:.*)<\/function>\s*<\/tool_call>/"]
        for m, never in (("", r"<\/function>|<\/tool_call>|<\/<|<\/invoke>|<parameter=|<parameter name="), ("m", r"<\/|<parameter=|<parameter name=")):   # m: required ones are missing
            self.rules += [f"NEXT{m.upper()}: /{ws}(?:{never})(?s:.*)/",
                           f"o{m}: \"\" | o{m} quote q | u{m} quote{m}n q" + (f" | o{m} CHUNK? tags | u{m} CHUNK{m.upper()}N? tags" if one else ""),
                           f"u{m}: o{m} close | u{m} close{m}n",
                           f"close{m}n[lazy]: CLOSE & ~NEXT{m.upper()}", f"quote{m}n[lazy]: QUOTE & ~NEXT{m.upper()}", f"CHUNK{m.upper()}N: CHUNK & ~NEXT{m.upper()}"]

    def _rule(self, prefix: str, body: str, how: str = "") -> str:
        """The name of the rule or terminal `body`: one for all that are the same."""
        if body not in self.known:
            self.known[body] = f"{prefix}{len(self.known)}"
            self.rules.append(f"{self.known[body]}{how}: {body}")
        return self.known[body]

    def _text(self, s: dict, where: str) -> str | None:
        """A string's terminal, its `</parameter>` included; None: a free one."""
        held = []
        if "enum" in s:
            words = [w for w in s["enum"] if PARAM_END not in w]
            if len(words) < len(s["enum"]):
                self.say(f"{where}: an enum value holds {PARAM_END}: not held")
                return None
            return self._rule("S", "(" + " | ".join(json.dumps(w, ensure_ascii=False) for w in words) + f') "\\n{PARAM_END}"')
        if isinstance(s.get("pattern"), str):
            held.append(_regex(s["pattern"]))
            if held[-1] is None:
                self.say(f"{where}: the pattern {s['pattern'][:80]!r} is not held")
        if s.get("format") in FORMATS:
            held.append(f"/{FORMATS[s['format']]}/")
        lo, hi = (s.get(k) if isinstance(s.get(k), int) else None for k in ("minLength", "maxLength"))
        lo, hi = lo if lo and lo <= MAX_LENGTH else None, hi if hi is not None and hi <= MAX_LENGTH else None
        held, size = [h for h in held if h], f"(?s:.{{{lo or 0},{'' if hi is None else hi}}})"
        if not held and not lo and hi is None:
            return None
        if held or lo:
            body = f'({" & ".join([*held, *([f"/{size}/"] if lo or hi is not None else []), "NOCLOSE"])}) "\\n{PARAM_END}"'
        else:                                   # (a lazy rule needs no NOCLOSE, which is dear beside a long count)
            body = rf"/{size}\n?<\/parameter>/"
        if body not in self.known and not self.ok(f"start: S\nS: {body}\n{self.rules[0]}\n"):
            self.say(f"{where}: no string follows its pattern and lengths, or llguidance does not take them: not held")
            return None
        name = self._rule("S", body)
        return name if held or lo else self._rule("s", name, "[lazy]")

    def _json(self, s: dict, root, where: str, declared) -> str:
        """A JSON value, or Python's word for it where the parser reads that: by the type the parameter declares (coerce_value)."""
        declared = declared if isinstance(declared, list) else [declared]
        words, types = s.get("enum") or [], s.get("type") or []
        says = lambda w, kind: "string" not in declared and kind in declared and (any(x is w for x in words) if words else kind in types)   # noqa: E731
        return " | ".join([self._tree(s, root, where)] + [f'"{w}"' for w, yes in (("True", says(True, "boolean")), ("False", says(False, "boolean")),
                                                                                ("None", says(None, "null"))) if yes])

    def _leaf(self, schema, root, where: str) -> str:
        """A JSON value by llguidance's %json."""
        kind = {"type": schema["type"]} if isinstance(schema, dict) and schema.get("type") else {}
        for s in (schema, kind):
            try:
                s = _standalone(s, root)
                body = "%json " + json.dumps({**s, "x-guidance": OPTIONS} if isinstance(s, dict) else s, ensure_ascii=False)
            except (ValueError, RecursionError) as e:
                self.say(f"{where}: {str(e)[:160]}: only its type is held")
                continue
            if not self.careful or self.ok("start: " + body):
                return self._rule("j", body)
            self.say(f"{where}: llguidance does not take its schema: only its type is held")
        return self._rule("j", "%json {}")

    def _tree(self, schema, root, where: str) -> str:
        """A JSON value whose objects take their keys in any order.  (%json wants the schema's order: a model that begins with a
        later key could not write an optional earlier one any more, and would leave it out.)"""
        text = json.dumps(schema, ensure_ascii=False)
        if '"properties"' not in text and '"$ref"' not in text:
            return self._leaf(schema, root, where)
        key = (text, id(root) if '"$ref"' in text else 0)
        if key in self.trees:
            return self.trees[key]
        name = self.trees[key] = f"t{len(self.trees)}"
        s, alts = _flat(schema, root), []
        if s is not None and not any(k in s for k in ONLY_JSON):
            either = next((k for k in ("anyOf", "oneOf") if isinstance(s.get(k), list) and s[k]), None)
            types = s.get("type", "object" if "properties" in s else "array" if "items" in s else None)
            if either:
                rest = {k: v for k, v in s.items() if k != either}
                parts = [_both(_flat(p, root), rest) for p in s[either]]
                alts = [self._tree(p, root, where) for p in parts] if None not in parts else []
            else:
                for t in types if isinstance(types, list) else [types] if types else []:
                    if t == "object" and isinstance(s.get("properties"), dict) and 0 < len(s["properties"]) <= BITS:
                        alts.append(self._object(name, s, root, where))
                    elif t == "array" and isinstance(s.get("items"), dict):
                        item, lo, hi = self._tree(s["items"], root, where), s.get("minItems") or 0, s.get("maxItems")
                        more = f'(w "," w {item})' + (f"{{{max(lo - 1, 0)},{'' if hi is None else hi - 1}}}" if lo > 1 or hi is not None else "*")
                        alts.append('"[" w ' + ('"]"' if hi == 0 else f'{item} {more} w "]"' if lo else f'({item} {more} w)? "]"'))
                    else:
                        alts.append(self._leaf({**s, "type": t}, root, where))
        self.rules.append(f"{name}: " + (" | ".join(alts) or self._leaf(schema, root, where)))
        return name

    def _object(self, name: str, s: dict, root, where: str) -> str:
        """An object's rules: as the parameters' own (add), one bit per key."""
        order = sorted(s["properties"], key=lambda k: k not in (s.get("required") or []))
        r, n, extra = sum(k in (s.get("required") or []) for k in order), len(order), s.get("additionalProperties")
        opened = bool(extra) or extra == {}
        keys = [f'{json.dumps(json.dumps(k, ensure_ascii=False), ensure_ascii=False)} w ":" w {self._tree(s["properties"][k], root, where)} {name}n::set_bit({i}) %if bit_clear({i})'
                for i, k in enumerate(order)]
        if opened:
            other = self._rule("K", r'/"(?:[^"\\\x00-\x1F\x7F]|\\["\\\/bfnrtu])*"/' + "".join(f" & ~{json.dumps(json.dumps(k, ensure_ascii=False), ensure_ascii=False)}" for k in order))
            keys.append(f'{other} w ":" w {self._tree(extra, root, where)} {name}n::_')
        self.rules += [f"{name}k::_: " + "\n    | ".join(keys),
                       f'{name}n::_: w "}}"' + (f" %if is_ones([0:{r}])" if r else "") + f' | w "," w {name}k::_' + ("" if opened else f" %if bit_count_lt([0:{n}], {n})")]
        return f'"{{" w ' + (f"{name}k::0" if r else f'({name}k::0 | "}}")')

    def value(self, schema, root, where: str) -> str | None:
        """The rule of a parameter's value with its `</parameter>`; None: free text."""
        kinds, out = _kinds(schema, root), []
        for kind, s in kinds or []:
            if kind == "text":
                out.append(self._text(s, where))
            else:
                out.append(f'({self._json(s, root, where, declared_type(schema))}) "\\n{PARAM_END}"')
            if out[-1] is None:
                return None
        if kinds == []:
            self.say(f"{where}: its schema allows no value: not held")
        return self._rule("v", " | ".join(dict.fromkeys(out))) if out else None

    def add(self, fn: dict, free: bool = False):
        """One tool.  `free`: only its name is held."""
        name, i = fn["name"], len(self.calls)
        where = f"tool {name}"
        if not _WRITABLE.fullmatch(name):
            return self.say(f"{where}: no tag can carry this name: it cannot be called")
        params = fn["parameters"] if fn.get("parameters") is not None else fn.get("input_schema")
        root = params
        flat = {"properties": {}} if params is None else _flat(params, root)
        props = flat.get("properties") if flat else None
        if free or flat is None or not isinstance(props or {}, dict) or not all(_WRITABLE.fullmatch(p) for p in props or {}) \
                or flat.get("type", "object") != "object":
            if not free:
                self.say(f"{where}: its arguments are not one plain object: only its name is held")
            self.calls.append(f'"{name}>" fbody')
            return None
        wider = [k for k in ("anyOf", "oneOf", "not", "if", "dependentSchemas", "dependentRequired", "dependencies", "patternProperties") if k in flat]
        if wider:
            self.say(f"{where}: {', '.join(wider)} beside its parameters is not held")
        extra = flat.get("additionalProperties")
        opened = bool(extra) or extra == {} or (extra is None and props is None) or (bool(wider) and extra is not False)
        props = props or {}
        required = [p for p in flat.get("required") or [] if isinstance(p, str)]
        if not all(p in props for p in required) and not opened:
            self.say(f"{where}: it requires a parameter that it does not declare")
        order = sorted(props, key=lambda p: p not in required)
        r, n = min(BITS, sum(p in required for p in props)), min(BITS, len(order))
        if r == BITS and sum(p in required for p in props) > BITS:
            self.say(f"{where}: more than {BITS} required parameters: the first {BITS} are held")
        always = opened or len(order) > BITS         # there is always one more parameter that may come
        rules, body, names = [], f"b{i}", f"p{i}"
        bits, first = ("::_", "::0") if order else ("", "")       # (a rule that reads no bit may not have them)
        left = lambda k: [] if always else [f"bit_count_lt([0:{n}], {n - k})"]                                  # noqa: E731
        when = lambda *c: f" %if and({c[0]}, {when(*c[1:])[5:]})" if len(c) > 1 else f" %if {c[0]}" if c else ""  # noqa: E731
        opens = [names + bits + when(*(left(0) if order else []))] if order or opened else []
        rules.append(f"{body}{bits}: " + " | ".join(['"\\n</function>\\n" ' + self.close + when(*([f"is_ones([0:{r}])"] if r else []))]
                                                 + [f'"\\n{PARAM_START}" ' + o for o in opens]))
        rows = [(json.dumps(p, ensure_ascii=False)[:-1] + '>\\n"', k if k < BITS else None, props[p], f"{where}, parameter {p}") for k, p in enumerate(order)]
        if opened:
            other = self._rule("N", '(/[^<>\\s]{1,200}/' + "".join(f" & ~{json.dumps(p, ensure_ascii=False)}" for p in order) + ') ">\\n"')
            rows.append((other, None, extra if isinstance(extra, dict) else {}, f"{where}, other parameters"))
        alts = []
        for opener, k, schema, place in rows:
            clear, then = ([], bits) if k is None else ([f"bit_clear({k})"], f"::set_bit({k})")
            rule = self.value(schema, root, place)
            if rule:
                alts.append(f"{opener} {rule} {body}{then}" + when(*clear))
                continue
            mine = k is not None and k < r             # this parameter is one of the required
            done = [f"bit_count_ge([0:{r}], {r - mine})"] if r - mine > 0 else []
            more = left(1 if k is not None else 0)
            alts.append(f"{opener} fp {names}{then}" + when(*clear, *more, *done))
            alts.append(f"{opener} fe" + when(*clear, *done))
            if done:
                alts.append(f"{opener} fpm {names}{then}" + when(*clear, *more, f"bit_count_lt([0:{r}], {r - mine})"))
        if alts:
            rules.append(f"{names}{bits}: " + "\n    | ".join(alts))
        self.rules += rules
        self.calls.append(f'"{name}>" {body}{first}')
        return None

    def lark(self, single: bool, schema: dict | None = None) -> str:
        """The grammar.  With the tag as one token and no `schema` it is one call, from its tag on (to be asked only inside calls); else the whole turn: text and calls, or the `schema`'s JSON or calls.  `single`: one call at most."""
        if not self.calls:
            raise ValueError("no tool that can be called")
        tag, ws = f"<[{self.tag}]>" if self.tag is not None else json.dumps(CALL_START), "WS: /[ \\t\\r\\n]+/"
        call = [f'call: {tag} "\\n{FUNC_START}" func', "func: " + "\n    | ".join(self.calls)]
        if schema is not None:
            head = ["start: WS? (answer WS? | call " + ("WS?)" if single else "(WS? call)* WS?)"), "answer: %json " + json.dumps(schema, ensure_ascii=False), ws]
        elif self.tag is not None:          # (a tag that the text only shows, in code quotes, is no call)
            head = ["start: call" + (" WS?" if single else "") + f' | {tag} "`"', ws]
        else:
            opened = rf"<tool_call>\s*<function="
            head = ["start: " + ("TAIL | open func WS?" if single else "(open func)* TAIL"), "open[lazy]: OPEN", rf"OPEN: /(?s:.*){opened}/",
                    rf"TAIL: ~/(?s:.*){opened}(?s:.*)/", ws]
            call = call[1:]
        return "\n".join(head + call + self.rules) + "\n"
