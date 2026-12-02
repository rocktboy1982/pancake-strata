"""terminal/serve/domain_classify.py - the request kind for the engine's expert-tier seed (STRATA_DOMAIN_PROFILES; group E3 hand-port of
the old serve/server.py classify_domain, MOD_PLAN 11 item 4).  Opt-in, default off: with the variable unset nothing is classified or sent."""
from __future__ import annotations

import os
import re

# MOD_PLAN 11 item 4 (pancake-strata, opt-in): STRATA_DOMAIN_PROFILES=<dir> in the server's environment (the engine reads
# the same variable; run-pancake.sh passes the shell's environment to both) makes every request carry domain=<name>, the
# kind of text it is, so the engine seeds its adaptive expert tier from <dir>/<name>.bin
# (include/strata/program/expert_seed.hpp).  Placement only: the reply is the same with or without it.  The classifier is
# a few regular expressions over the last messages (well under a millisecond on 12K characters): code when the recent
# text holds code fences, diffs or many code-shaped lines (an agent's tool results are usually file contents), else tool
# when the request offers tools or answers a tool call, else prose.
_DOMAIN_CODE_LINE = re.compile(
    r"^\s*(?:def |class |import |from \S+ import |#include|#define|fn |func |pub |public |private |static |return\b|"
    r"if ?\(|for ?\(|while ?\(|\}|const |let |var |@@ |--- a/|\+\+\+ b/|diff --git|<<<<<<< |>>>>>>> )", re.M)
DOMAIN_NAME = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def domain_profiles_on(env=None) -> bool:
    env = os.environ if env is None else env
    return bool(str(env.get("STRATA_DOMAIN_PROFILES") or "").strip())


def classify_domain(messages, tools, tail_chars: int = 12000) -> str:
    """'code', 'tool' or 'prose' for a chat request (see above)."""
    parts = []
    for m in (messages or [])[-4:]:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    parts.append(p["text"])
                elif isinstance(p, dict) and isinstance(p.get("content"), str):   # Anthropic tool_result
                    parts.append(p["content"])
    text = "\n".join(parts)[-tail_chars:]
    lines = text.count("\n") + 1
    code_lines = len(_DOMAIN_CODE_LINE.findall(text))
    if text.count("```") >= 2 or code_lines >= 8 or (lines >= 4 and code_lines * 7 >= lines):
        return "code"
    recent = [m for m in (messages or [])[-4:] if isinstance(m, dict)]
    if tools or any(m.get("role") == "tool" or m.get("tool_calls") for m in recent):
        return "tool"
    return "prose"
