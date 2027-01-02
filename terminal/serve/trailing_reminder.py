"""STRATA_TRAILING_REMINDER=1 (off by default).

Some agent clients end a request with a user message that holds nothing but <system-reminder> blocks, and leave it out of the
next request.  As a user turn it is the template's last question, and it sits where the next request has the model's reply, so
less of the conversation is reused.  With the switch and "effort_position": "end", its text goes into the system turn right
before the reply (the turn the engine keeps a checkpoint in front of, --tail-role-token).

The text stays in the prompt, at the same place; only its turn's role changes from user to system.  The request is rendered as
sent when the template cannot do this, or when any message text would appear less often than before (Service.render_prompt).

The text gains the weight of a system message, so the switch is for servers whose clients are all trusted.

Adapted from Ben1078/Strata, commit 8b90ab8077 (MIT): the method is theirs.
"""
from __future__ import annotations

import re

ON = False                      # set once at start-up by configure()

_BLOCK = re.compile(r"<system-reminder>[\s\S]*?</system-reminder>")


def configure(env, applies: bool = True, say=print) -> bool:
    """`applies`: this server renders with a trailing system turn, so the switch can act."""
    global ON
    value = (env.get("STRATA_TRAILING_REMINDER") or "").strip()
    ON = value == "1"
    if ON:
        what = ("a last user message of <system-reminder> blocks goes into the system turn before the reply" if applies else
                'no effect here: it needs "effort_position": "end", an engine with --tail-role-token and a model on the Qwen3 path')
        say(f"[strata] STRATA_TRAILING_REMINDER={value}: on: {what}")
    return ON


def _text(content) -> str | None:
    """The message's text, or None when it holds anything else (a picture)."""
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        content = "".join(p.get("text") or "" for p in content)
    return content if isinstance(content, str) else None


def _reminder_only(text: str) -> bool:
    return "<system-reminder>" in text and not _BLOCK.sub("", text).strip()


def find(messages) -> str | None:
    """The text of a last user message that is only reminder blocks, when an earlier user message asks something.  Else None."""
    if not ON or len(messages) < 2 or messages[-1].get("role") != "user":
        return None
    text = _text(messages[-1].get("content"))
    if text is None or not _reminder_only(text):
        return None
    for m in messages[:-1]:
        if m.get("role") == "user":
            asked = (_text(m.get("content")) or "").strip()
            if not (asked.startswith("<tool_response>") or _reminder_only(asked)):
                return text.strip()
    return None


def nothing_lost(messages, as_sent: str, moved: str) -> bool:
    """True when every text and reasoning of `messages` is in the `moved` prompt at least as often as in the one rendered as sent."""
    for m in messages:
        content = m.get("content")
        parts = [p.get("text") for p in content if isinstance(p, dict)] if isinstance(content, list) else [content]
        for t in [*parts, m.get("reasoning_content")]:
            t = t.strip() if isinstance(t, str) else ""
            if t and moved.count(t) < as_sent.count(t):
                return False
    return True
