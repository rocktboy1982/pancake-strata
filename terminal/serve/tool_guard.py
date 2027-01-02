"""serve/tool_guard.py - STRATA_TOOL_GUARD=1 (default off): tool calls held to the request's tools by the engine itself.

The masks of serve/constrain.py free the turn once a tool call has opened.  Here the server turns the tools into a short
text, `tool_guard=` on GEN, and the engine follows each call with it (program/tool_guard.hpp has the format): a token that
leaves it is drawn again from those that stay.  Held: the tool's name, the parameters' names (each once), the required ones,
the values of the types integer, number, boolean and null and of enum / const, and the JSON of arrays and objects.
A tool that lists `properties` and says nothing about others takes only those; with `additionalProperties` other than false,
or arguments that are not one plain object, only its name is held.
"""
from __future__ import annotations

import json
import os
import re
from typing import NamedTuple
from urllib.parse import quote

from serve import constrain, grammar as grammar_api
from serve.frontend import CALL_START, OutputParser
from serve.tool_grammar import ref_target as _target

KEY = "_strata_tool_guard"          # the sampling dict's key (a Spec: a client's own value under it is never one)
MAX_PARAMETERS, MAX_WORDS, MAX_DEPTH = 256, 256, 4
MAX_NODES, MAX_KEYS, MAX_NESTED = 1000, 64, 32
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,100}")
_WIDER = ("$ref", "anyOf", "oneOf", "allOf", "patternProperties")


class Spec(str):
    """The text of one pass's guard."""


def _words(values) -> list[str] | None:
    """An enum's values as a call's tags write them; None: one they cannot write so that it is read back as itself."""
    out = []
    for v in values if isinstance(values, list) and 0 < len(values) <= MAX_WORDS else [""]:
        if v is None or isinstance(v, bool):
            out += [json.dumps(v), str(v)]                  # the parser reads the Python spelling too
        elif isinstance(v, int) or (isinstance(v, str) and v and v == v.strip() and "<" not in v):
            out.append(str(v))
        else:
            return None
    return out


def _value(schema, root, depth=0) -> tuple[set, list[str]] | None:
    """A parameter's schema -> (kinds, words) as the engine reads them; None: a free value.  `root` holds what a $ref names."""
    if not isinstance(schema, dict) or depth > MAX_DEPTH or "allOf" in schema or "not" in schema:
        return None
    if "$ref" in schema:                                    # its target alone; what stands beside it only narrows
        return _value(_target(schema["$ref"], root), root, depth + 1)
    if "const" in schema or "enum" in schema:
        words = _words([schema["const"]] if "const" in schema else schema["enum"])
        return None if words is None else (set(), words)
    kinds, words, types = set(), [], schema.get("type")
    parts = schema.get("anyOf") or schema.get("oneOf")
    if types is None and isinstance(parts, list):           # an optional value: any of them
        for part in parts:
            found = _value(part, root, depth + 1)
            if found is None:
                return None
            kinds, words = kinds | found[0], words + found[1]
        return kinds, words
    for t in types if isinstance(types, list) and types else [types]:
        if t in ("integer", "number"):
            kinds.add(t[0])
        elif t in ("boolean", "null"):
            words += _words([True, False] if t == "boolean" else [None])
        else:
            return None
    return kinds, words


class _Nodes:
    """The JSON values of a request's tools (tool_guard.hpp: <node>); add() returns a schema's node number, "" for any value."""
    def __init__(self):
        self.texts, self.known, self.root = [], {}, None

    def _plain(self, schema, depth=0) -> list | None:
        """The schemas without $ref and anyOf / oneOf that a value may follow; None: not a list of those."""
        if not isinstance(schema, dict) or depth > MAX_DEPTH or any(k in schema for k in ("allOf", "not", "if")):
            return None
        if "$ref" in schema:
            return self._plain(_target(schema["$ref"], self.root), depth + 1)
        parts, out = schema.get("anyOf") or schema.get("oneOf"), []
        if not isinstance(parts, list) or any(k in schema for k in ("type", "enum", "const", "properties", "items")):
            return None if parts else [schema]
        for part in parts:
            found = self._plain(part, depth + 1)
            if found is None or len(out) + len(found) > MAX_WORDS:
                return None
            out += found
        return out

    def add(self, schema, nested=0) -> str:
        if isinstance(schema, dict) and isinstance(schema.get("$ref"), str):
            schema = _target(schema["$ref"], self.root)     # (by its target: a schema that names itself is one node)
        if id(schema) not in self.known:
            if not isinstance(schema, dict) or len(self.texts) >= MAX_NODES or nested > MAX_NESTED:
                return ""
            at = len(self.texts)
            self.known[id(schema)] = str(at)
            self.texts.append("*")
            text = self._text(self._plain(schema) or [], nested)
            if text is None:
                self._drop(at + 1)
            else:
                self.texts[at] = text
        return self.known[id(schema)]

    def _drop(self, size: int):
        """Forget the nodes from number `size` on: nothing names them any more."""
        del self.texts[size:]
        self.known = {k: v for k, v in self.known.items() if int(v) < size}

    def _text(self, parts, nested) -> str | None:
        kinds, words, items, others, keys = set(), [], "", "", []
        for part in parts:
            if "const" in part or "enum" in part:
                values = [part["const"]] if "const" in part else part["enum"]
                if not isinstance(values, list) or not 0 < len(values) <= MAX_WORDS or not all(v is None or isinstance(v, (bool, int, str)) for v in values):
                    return None
                words += [json.dumps(v, ensure_ascii=False) for v in values]
                continue
            types = part.get("type", "object" if "properties" in part else "array" if "items" in part else None)
            for t in types if isinstance(types, list) and types else [types]:
                if t not in ("string", "integer", "number", "boolean", "null", "array", "object") or (t[0] in "ao" and t[0] in kinds):
                    return None                             # (two kinds of objects cannot be told apart at their first byte)
                if t in ("boolean", "null"):
                    words += ["true", "false"] if t == "boolean" else ["null"]
                    continue
                kinds.add(t[0])
                if t == "array" and "prefixItems" not in part:
                    items = self.add(part["items"], nested + 1) if "items" in part else ""
                elif t == "object":
                    props, extra = part.get("properties") or {}, part.get("additionalProperties")
                    if not isinstance(props, dict) or len(props) > MAX_KEYS:
                        return None
                    if extra is False or (extra is None and "properties" in part and "patternProperties" not in part):
                        others = "x"
                    elif "patternProperties" not in part:
                        others = self.add(extra, nested + 1)
                    required = part["required"] if isinstance(part.get("required"), list) else []
                    keys = [f"{_q(json.dumps(k, ensure_ascii=False)[1:-1])}/{self.add(v, nested + 1)}{'r' * (k in required)}"
                            for k, v in props.items()]
        words = [w for w in words if not (w[0] == '"' and "s" in kinds) and not (w[0] in "-0123456789" and kinds & {"i", "n"})]
        if not kinds and not words:
            return None
        return ":".join(("".join(sorted(kinds)), "|".join(map(_q, words)), items, others, ",".join(keys)))

    def parameter(self, schema) -> str | None:
        """The node of a parameter that is written as JSON, never as bare text; None: it is not one."""
        before, node = len(self.texts), self.add(schema)
        kinds = self.texts[int(node)].split(":")[0] if node else ""
        if ("a" in kinds or "o" in kinds) and "s" not in kinds:
            return node
        self._drop(before)
        return None


def _q(text: str) -> str:
    return quote(text, safe="")


def _parameter(name: str, schema, nodes: _Nodes, required: bool) -> str:
    kinds, words = _value(schema, nodes.root) or (set(), [])
    if kinds and any(w[0] in "-0123456789" for w in words):  # a word that begins like a number: the engine tells them by that
        kinds, words = set(), []
    node = nodes.parameter(schema) if not kinds and not words else None
    if node is not None:
        return f",{name}:{'r' * required}j:{node}"
    text = "r" * required + "".join(sorted(kinds)) + "w" * bool(words)
    return f",{name}" + (f":{text}" if text else "") + (":" + "|".join(map(_q, words)) if words else "")


def _function(name: str, params, nodes: _Nodes) -> str:
    """One tool: its name and parameters, or its name and `*`."""
    props = params.get("properties") if isinstance(params, dict) else None
    if (not isinstance(props, dict) or len(props) > MAX_PARAMETERS or not all(_NAME.fullmatch(p) for p in props)
            or params.get("additionalProperties") not in (None, False) or any(k in params for k in _WIDER)):
        return name + "*"
    required = params.get("required")
    required = required if isinstance(required, list) else []
    nodes.root = params
    return name + "".join(_parameter(p, schema, nodes, p in required) for p, schema in props.items())


def functions(tools, called=()) -> str | None:
    """The request's tools as the engine reads them.  `called`: names the parser takes beside them (called earlier in the
    conversation, #4663), with any arguments.  None: a tool with an odd name."""
    out, nodes = {}, _Nodes()
    for t in [*(tools or []), *({"name": n} for n in called)]:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            return None
        if name not in out:
            out[name] = _function(name, fn.get("parameters"), nodes)
    return ";".join(out.values()) + ("!" + ";".join(nodes.texts) if nodes.texts else "") if out else None


class Guard(NamedTuple):
    """One request's guard; pass_key() is what one engine pass of it carries."""
    call: int
    think_end: int | None
    text: str

    def pass_key(self, parser, prompt) -> Spec | None:
        """`prompt`: the pass's ids.  A call that is open at their end (a forced tool_choice, a pass that goes on inside one) is
        read by the engine first.  None: a thinking whose end is not one token, or a reply that stands elsewhere."""
        thinking, at = parser.state == "reasoning", ""
        if (parser.state == "call" or (parser.state == "content" and CALL_START in parser.buf)) and self.call in prompt:
            at = f":{prompt[::-1].index(self.call) + 1}"
        elif (thinking and self.think_end is None) or (not thinking and (parser.state != "content" or parser.buf)):
            return None
        return Spec(f"{self.call}:{self.think_end if thinking else -1}{at}!{self.text}")


def for_request(svc, sampling, tools, declared, any_name) -> Guard | None:
    """The request's guard.  None: switched off, no XML calls, any name goes, or a mask holds the call."""
    if os.environ.get("STRATA_TOOL_GUARD") != "1" or not tools or any_name:
        return None
    if str((getattr(svc.engine, "info", None) or {}).get("tool_guard")) != "1":
        return constrain.note_once("STRATA_TOOL_GUARD=1: this engine has no tool guard (INFO tool_guard=1); calls are not checked")
    if (sampling or {}).get(grammar_api.REQUEST_KEY):
        return constrain.note_once("STRATA_TOOL_GUARD=1: a request that the engine holds to a grammar (--grammar on) goes without the tool guard")
    mask = (sampling or {}).get(constrain.KEY)
    if svc.family not in (None, "qwen4") or svc.parser_cls is not OutputParser or (
            mask and (mask.name_enum or mask.custom_calls or isinstance(mask, constrain.ToolConstraint))):
        return None

    def one(text):
        ids = svc.tok.encode(text, parse_special=True)
        return int(ids[0]) if len(ids) == 1 else None
    try:
        call, text = one(CALL_START), functions(tools, declared)
    except Exception as e:                                  # noqa: BLE001 - a schema nobody thought of: this request runs unguarded
        return constrain.note_once(f"STRATA_TOOL_GUARD: off for a request: {str(e)[:200]}")
    return Guard(call, one(svc.think_end), text) if call is not None and text else None


def carry(sampling, out):
    """The sampling of an engine call that goes on in the same pass behind the ids `out` (the loop guard's, loop_guard_api.py):
    the thinking may have ended in them and a call may have opened, which the key made for the pass's own prompt does not say."""
    spec = (sampling or {}).get(KEY)
    if not out or not isinstance(spec, Spec):
        return sampling
    head, text = spec.split("!", 1)
    call, think, was_open = ([int(x) for x in head.split(":")] + [0])[:3]
    rest = list(out)
    if think >= 0:
        if think not in rest:
            return sampling                                 # still thinking
        rest = rest[rest.index(think) + 1:]
    at = was_open + len(rest) if was_open else len(rest) - rest.index(call) if call in rest else 0
    return {**sampling, KEY: Spec(f"{call}:-1{f':{at}' if at else ''}!{text}")}


def engine_key(sampling, engine=None) -> str:
    """The GEN key.  `engine`: the one that gets the line; one whose own INFO line does not say tool_guard=1 is not sent it (a
    replica of another build; the all-cards split engine would end the request at a key it does not know)."""
    spec = (sampling or {}).get(KEY)
    if not isinstance(spec, Spec):
        return ""
    if engine is not None and (getattr(engine, "split_engine", False) or str((getattr(engine, "info", None) or {}).get("tool_guard")) != "1"):
        constrain.note_once("STRATA_TOOL_GUARD=1: the engine that answers has no tool guard (INFO tool_guard=1); its calls are not checked")
        return ""
    return f" tool_guard={spec}"
