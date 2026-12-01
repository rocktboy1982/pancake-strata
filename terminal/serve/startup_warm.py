"""STRATA_STARTUP_WARM (opt-in, default off; MOD_PLAN.md "Prefill regression hunt", TEST_LEDGER.md T-1758 ff.).

Why: on the 5950X box the FIRST long64k request after an engine start read about 15% slower than the next two (2280 / 2204 / 2285
against 2680 tok/s), with and without a pre-read pack, and the first edit request decoded about 20% slower; when short and edit ran
first (spec 600) the first long64k read was already fast.  Something the first requests touch for the first time is paid by the
user's first long request: kernel modules and hipBLASLt catalogs, first-touch pages of the non-expert weights and of the
pinned buffers, graph capture.  This module sends a few throw-away requests through the engine's normal path BEFORE the
server prints `ready: http` so that the user's first request does not pay for them:

  1. a short prompt (about 64 tokens) with 8 new tokens: the decode window, graph capture, sampler;
  2. one prompt of STRATA_STARTUP_WARM_TOKENS tokens (default 4096; one chunk of the long-prompt GEMM, attention and expert-stream
     shapes) with 2 new tokens.  A chunk of 32768 warms the 32K GEMM shapes too and costs about 13 s of start time.

The replies are dropped; nothing is stored by the server.  The engine keeps the last prompt like it keeps every prompt (its own prefix
cache), which can only be reused by a request that starts with exactly the same tokens (a warm text no user sends); a reused prefix gives
the same numbers as a read one.  A failure never stops the start: it is one log line.  Unset, empty or 0: this module does nothing.
"""
from __future__ import annotations

import os
import threading
import time

DEFAULT_TOKENS = 4096
MAX_TOKENS = 65280          # the engine's largest prompt chunk (engine/src/program/generate.cpp kMaxChunk)
SHORT_TOKENS = 64

_FILLER = ("The quick brown fox jumps over the lazy dog while the engine reads a throw-away text that no user will ever send. "
           "Numbers: 3 1 4 1 5 9 2 6 5 3 5 8 9 7 9 3 2 3 8 4 6 2 6 4 3 3 8 3 2 7 9 5. ")


def warm_requested(environ=None) -> bool:
    e = os.environ if environ is None else environ
    v = (e.get("STRATA_STARTUP_WARM") or "").strip()
    return bool(v) and v.lower() not in ("0", "no", "off", "false", "n", "f", "none")


def warm_tokens(environ=None) -> int:
    e = os.environ if environ is None else environ
    try:
        n = int((e.get("STRATA_STARTUP_WARM_TOKENS") or "").strip() or DEFAULT_TOKENS)
    except ValueError:
        n = DEFAULT_TOKENS
    return max(SHORT_TOKENS, min(n, MAX_TOKENS))


def make_ids(tok, n: int, salt: int = 0) -> list[int]:
    """`n` token ids of a fixed filler text (cut to n), a different text per `salt` so that the two requests share no prefix."""
    text = f"[{salt}] " + _FILLER
    ids: list[int] = []
    reps = 1
    while len(ids) < n and reps < 100000:
        ids = list(tok.encode(text * reps))
        if not ids:
            break
        reps = max(reps + 1, int(reps * n / max(1, len(ids)) * 1.02) + 1)
    return ids[:n]


def run_warm(engine, tok, tokens: int, say=print, clock=time.monotonic) -> dict:
    """Runs the two throw-away requests; returns {"short_s", "long_s", "long_tokens", "ok"}.  Never raises."""
    out = {"ok": False, "short_s": None, "long_s": None, "long_tokens": 0}
    try:
        for name, n, new, salt in (("short", SHORT_TOKENS, 8, 1), ("long", tokens, 2, 2)):
            ids = make_ids(tok, n, salt)
            if len(ids) < min(n, 8):
                raise RuntimeError("the tokenizer gave no ids for the warm text")
            t0 = clock()
            got = 0
            for t in engine.generate(ids, new, {}, threading.Event()):
                if t is not None:
                    got += 1
            out[name + "_s"] = round(clock() - t0, 2)
            if name == "long":
                out["long_tokens"] = len(ids)
        out["ok"] = True
    except Exception as e:   # noqa: BLE001 - a warm-up must never stop a start
        say(f"[strata] STRATA_STARTUP_WARM: stopped early ({type(e).__name__}: {e}); the server starts anyway")
    return out


def maybe_warm(engine, tok, lazy: bool = False, environ=None, say=print) -> dict | None:
    """Called once before the server prints `ready: http`.  None when it is off (or the engine starts lazily)."""
    if not warm_requested(environ):
        return None
    if lazy or not hasattr(engine, "generate"):
        say("[strata] STRATA_STARTUP_WARM: skipped (the engine starts on its first request)")
        return None
    n = warm_tokens(environ)
    say(f"[strata] STRATA_STARTUP_WARM: reading a {SHORT_TOKENS}-token and a {n}-token throw-away prompt before ready (replies dropped)")
    t0 = time.monotonic()
    res = run_warm(engine, tok, n, say=say)
    say(f"[strata] STRATA_STARTUP_WARM: {'done' if res['ok'] else 'incomplete'} in {time.monotonic() - t0:.1f} s "
        f"(short {res['short_s']} s, long {res['long_tokens']} tokens {res['long_s']} s)")
    return res
