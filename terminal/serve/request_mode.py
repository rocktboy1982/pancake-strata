"""serve/request_mode.py - pancake per-request mode (default OFF): a client chooses `exact` or `fast` for ONE request.

Only the engine's speculative-window expert cap (STRATA_VERIFY_ECAP, LOSSY) is read per decode window, so it is the only switch a request can
carry.  The request body may hold the /v1 extension

    "strata": {"mode": "fast" | "exact"}

* absent / anything else: nothing is sent, the engine line is as it always was (the server's start-up setting stands);
* "exact": ` ecap=off`  - this request runs exact even when the server was started with the lossy cap (tool calls, patches that must apply);
* "fast":  ` ecap=<FAST_CAP>` - this request runs with the lossy cap (measured at cap 0 + STRATA_VERIFY_ECAP_MIN_ROWS 5: edit decode +92% cold /
  +40% warm on IQ2_XS, TEST_LEDGER.md T-2007); the client opted into lossy output for this request.

Nothing is sent unless the engine says it takes the key: it was started with STRATA_REQUEST_ECAP=1 (READY ... ecapreq, StrataEngine.ecap_request).
A client's own value under REQUEST_KEY is dropped (only attach() sets it).  The engine itself refuses a cap it cannot honour (--remote-expert-opt,
STRATA_ROUTE_TAIL_RENORM, a cap of k or more) and then runs exact.  Evidence rule: `fast` carries the quality-gate evidence of the lossy profile
(quality_gate.py + task_gate.py on the pack); until those pass on the build in use, an operator should not start the engine with STRATA_REQUEST_ECAP=1.
"""
from __future__ import annotations

import os

REQUEST_KEY = "_strata_ecap"        # the request's (= the sampling dict's) key: set by attach() only
FIELD = "strata"                    # the request body's extension object
KEY_TEXT = " ecap="
FAST_CAP = 0                        # the measured cap (STRATA_VERIFY_ECAP=0); STRATA_REQUEST_FAST_CAP overrides it (0..63)
MODES = ("exact", "fast")


def enabled(engine) -> bool:
    """The engine takes a request's ecap key (StrataEngine.ecap_request: READY ... ecapreq, no batch slots)."""
    return getattr(engine, "ecap_request", False) is True


def fast_cap(environ=None) -> int:
    v = (os.environ if environ is None else environ).get("STRATA_REQUEST_FAST_CAP", "")
    try:
        n = int(v)
    except ValueError:
        return FAST_CAP
    return n if 0 <= n < 64 else FAST_CAP


def mode_of(req: dict) -> str | None:
    """The mode the request asks for ("exact" | "fast"), or None (absent, not an object, any other value)."""
    ext = req.get(FIELD) if isinstance(req, dict) else None
    m = ext.get("mode") if isinstance(ext, dict) else None
    return m if m in MODES else None


def attach(req: dict, engine, environ=None) -> dict:
    """Sets req[REQUEST_KEY] to "off" (exact) or the cap (fast) for an engine that takes the key; a value the client sent under the key is
    dropped.  Any other engine, or a request without a mode: nothing is set and the request is as it came."""
    req.pop(REQUEST_KEY, None)
    if enabled(engine):
        m = mode_of(req)
        if m == "exact":
            req[REQUEST_KEY] = "off"
        elif m == "fast":
            req[REQUEST_KEY] = str(fast_cap(environ))
    return req


def engine_key(value) -> str:
    """The engine protocol's ` ecap=off` / ` ecap=<n>` for REQUEST_KEY's value, or "" (no key: the engine's line is unchanged)."""
    if value == "off":
        return KEY_TEXT + "off"
    if isinstance(value, str) and value.isdigit() and 0 <= int(value) < 64:
        return KEY_TEXT + str(int(value))
    return ""
