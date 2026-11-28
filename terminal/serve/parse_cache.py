"""serve/parse_cache.py - STRATA_PARSE_CACHE=1 (default off; LEADS.md Part W row B88).

An exact memo of Service.encode_prompt: the token ids of one whole request (messages, tools, template kwargs) are kept
under a SHA-256 of everything the render and the encode read, so a request that arrives again unchanged (the
count_tokens call and the request that follows it, a client retry, a turn the server answered 429 or 503) is not
rendered and encoded a second time.  The key holds the request's canonical JSON (key order kept: a different order is a
different key), the model family, the template's and tokenizer's identity, the server's render switches and every
`STRATA_*` environment variable, so any change to the input or to a switch is a miss, never a stale hit.  A request that
cannot be written as JSON is not cached.

Why not a cache of the rendered prefix of the history: a Jinja chat template is a function of the whole message list (the
index of the last user query, `loop.last`, the tools block), so the text of messages[:k] is a prefix of the text of
messages[:n] only for some templates and some histories, and that cannot be known without rendering.  The ids of a
changed history are already reused by tools/strata_tokenizer.py PromptEncoder (only the text after the last shared
special token is encoded).  This memo adds nothing that could be inexact.

Memory is bounded twice: at most STRATA_PARSE_CACHE_ENTRIES (default 8) prompts and STRATA_PARSE_CACHE_TOKENS (default
1048576) token ids over all of them; the oldest entry goes first, and a prompt larger than the token bound is not kept.
"""
from __future__ import annotations

import array
import hashlib
import json
import os
import threading
from collections import OrderedDict

DEFAULT_ENTRIES = 8
DEFAULT_TOKENS = 1 << 20


def enabled() -> bool:
    return os.environ.get("STRATA_PARSE_CACHE") == "1"


def _int_env(name: str, default: int) -> int:
    try:
        v = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return v if v > 0 else default


def key_of(messages, tools, kwargs, context: tuple) -> str | None:
    """SHA-256 hex of the request and the server's render state, or None when the request is not plain JSON."""
    try:
        body = json.dumps([messages, tools, kwargs, context], ensure_ascii=True, allow_nan=True)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(body.encode("utf-8", "surrogatepass")).hexdigest()


def env_state() -> tuple:
    return tuple(sorted((k, v) for k, v in os.environ.items() if k.startswith("STRATA_")))


class ParseCache:
    def __init__(self):
        self.lock = threading.Lock()
        self.entries: OrderedDict[str, tuple[array.array, bool]] = OrderedDict()   # key -> (ids, stored)
        self.tokens = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: str, store: bool):
        """The ids, or None.  A prompt that was only counted (store=False) is a hit for a count only: the request that
        follows must still reach PromptEncoder so that the conversation's entry is written."""
        with self.lock:
            e = self.entries.get(key)
            if e is None or (store and not e[1]):
                self.misses += 1
                return None
            self.entries.move_to_end(key)
            self.hits += 1
            return e[0].tolist()

    def put(self, key: str, ids, store: bool) -> None:
        cap_tokens, cap_entries = _int_env("STRATA_PARSE_CACHE_TOKENS", DEFAULT_TOKENS), \
            _int_env("STRATA_PARSE_CACHE_ENTRIES", DEFAULT_ENTRIES)
        if len(ids) > cap_tokens:
            return
        try:
            arr = array.array("q", ids)
        except (TypeError, OverflowError):
            return
        with self.lock:
            old = self.entries.pop(key, None)
            if old is not None:
                self.tokens -= len(old[0])
                store = store or old[1]
            self.entries[key] = (arr, store)
            self.tokens += len(arr)
            while self.entries and (len(self.entries) > cap_entries or self.tokens > cap_tokens):
                _, dropped = self.entries.popitem(last=False)
                self.tokens -= len(dropped[0])

    def forget(self, ids) -> None:
        """A prompt the server refused (ContextOverflow) is not kept, as PromptEncoder.forget."""
        want = list(ids)
        with self.lock:
            for k in [k for k, e in self.entries.items() if e[0].tolist() == want]:
                self.tokens -= len(self.entries.pop(k)[0])

    def clear(self) -> None:
        with self.lock:
            self.entries.clear()
            self.tokens = 0
