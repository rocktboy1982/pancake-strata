"""serve/turn_timing.py - STRATA_TURN_TIMING=1 (default off, log only; LEADS.md Part W row B88).

Per-turn host time of the Python server, in milliseconds: request parse (`parse_ms`: the client's body turned into
chat messages), template render (`render_ms`: think-literal marking, Jinja render, unmarking), tokenize/encode
(`encode_ms`: the prompt's ids) and response encode (`response_ms`: json.dumps of the chunks / events written to
the client).  Written as one `[strata] turn timing:` log line per request and as the history field `turn_timing`
(the turn log and the `turns` of the health output carry it).  Unset: `enabled()` is the only function of this
module the server calls, and no field, line or key is added.

The collector is a thread-local dict: the HTTP handler thread parses, prepares and writes the response, so one
request's numbers never mix with another's.  `current()` hands the dict itself to the request (`req["_turn_timing"]`),
so the response time added while the stream goes on shows in the history record afterwards.
"""
from __future__ import annotations

import os
import threading

KEYS = ("parse_ms", "render_ms", "encode_ms", "response_ms")
_local = threading.local()


def enabled() -> bool:
    return os.environ.get("STRATA_TURN_TIMING") == "1"


def begin() -> dict:
    """A fresh collector for the request this thread starts to serve."""
    _local.cur = {k: 0.0 for k in KEYS}
    return _local.cur


def current() -> dict | None:
    return getattr(_local, "cur", None)


def add(key: str, seconds: float) -> None:
    cur = getattr(_local, "cur", None)
    if cur is not None and key in cur:
        cur[key] += seconds * 1000.0


def rounded(cur: dict | None) -> dict | None:
    return None if cur is None else {k: round(v, 3) for k, v in cur.items()}


def line(cur: dict | None, request_id=None) -> str:
    """The log line of one request."""
    r = rounded(cur) or {}
    return "[strata] turn timing: " + (f"id={request_id} " if request_id is not None else "") + \
        " ".join(f"{k}={r.get(k, 0.0)}" for k in KEYS)
