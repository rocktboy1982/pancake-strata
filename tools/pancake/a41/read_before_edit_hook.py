#!/usr/bin/env python3
"""A41 read-before-edit check: a Claude Code PreToolUse hook for Edit, MultiEdit and Write.

Reads the call as JSON on stdin, scans the transcript of the agent that makes the call for an earlier read of the
same file, and:
  - allows the call when the file was read earlier by that agent, or does not exist yet;
  - HOLD mode (RBE_MODE=hold, default): blocks the call (exit 2, reason on stderr);
  - WARN mode (RBE_MODE=warn): allows the call and prints a warning (JSON on stdout, text on stderr).
What counts as a read: a Read tool call, a Write of the whole file by the same agent (it knows the content), or a Bash call that views the file (cat, sed, head, tail, less, more, nl, bat,
grep, rg, awk, view) with the path as an argument, or one that creates the file by redirection (cat > f, tee f).
Whose transcript: the payload's transcript_path is the MAIN session. A subagent has its own transcript,
<session dir>/subagents/agent-<agent_id>.jsonl; the payload names the agent (agent_id). Without an agent_id the hook
cannot tell main from subagent (or finds no file for that id), so it takes the union of the main transcript and every subagent transcript of the
session (lenient, logged as scope=union).
Logs (directory RBE_LOG_DIR, default ~/.claude/a41): warnings.jsonl, one line per warning or hold (ts, mode, tool, path,
session, agent, scope, transcripts used), and payload-keys.jsonl, one line per distinct payload key set (debug).
Tests: test_read_before_edit.py next to this file.
"""
import json
import os
import re
import shlex
import sys
import time

CHECKED = {"Edit", "MultiEdit", "Write"}
READERS = {"cat", "sed", "head", "tail", "less", "more", "nl", "bat", "grep", "egrep", "fgrep", "rg", "awk", "view"}
WRAPPERS = {"sudo", "env", "command", "time", "nice"}


def norm(path, cwd):
    if not path:
        return ""
    p = os.path.expanduser(path)
    if not os.path.isabs(p):
        p = os.path.join(cwd or os.getcwd(), p)
    return os.path.normpath(p).rstrip("/")


def _segments(line):
    """Split one shell line into command segments of words; quotes are respected (a pipe inside a grep pattern stays).
    Redirections come out as the operator word (">", ">>", "2>&1" parts) followed by the target word."""
    try:
        lex = shlex.shlex(line, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        words = list(lex)
    except ValueError:
        words = line.split()
    seg = []
    for w in words:
        if w in ("|", "||", "&&", ";", "&", ";;"):
            yield seg
            seg = []
        else:
            seg.append(w)
    yield seg


def bash_read_paths(command, cwd):
    """Normalised paths a Bash command views through a reader command (cat, sed, head ...), following cd, plus files
    it creates by redirection (`cat > f`, `tee f`): the author knows that content."""
    found = set()
    cwd = cwd or os.getcwd()
    for line in (command or "").split("\n"):
        for words in _segments(line):
            while words and (words[0] in WRAPPERS or re.match(r"^\w+=", words[0])):
                words = words[1:]
            if not words:
                continue
            if words[0] == "cd" and len(words) > 1:
                cwd = norm(words[1], cwd)
                continue
            name = os.path.basename(words[0])
            reader = name in READERS
            skip = False
            for w in words[1:]:
                if skip:
                    skip = False
                    # target of a plain ">" redirect: the file was written by this command
                    if redirect == ">" and w and not w.startswith("&"):
                        found.add(norm(w, cwd))
                    continue
                if re.match(r"^[<>&]+$", w):
                    skip, redirect = True, w
                    continue
                if not w or w.startswith("-") or not (reader or name == "tee"):
                    continue
                found.add(norm(w, cwd))
    return found


def reads_in_transcript(transcript_path, cwd, stop_id=None):
    """Paths read (Read tool or Bash viewer) in one transcript, in call order, up to the tool_use `stop_id` if given."""
    read = set()
    if not transcript_path or not os.path.exists(transcript_path):
        return read
    with open(transcript_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            content = (d.get("message") or {}).get("content")
            if not isinstance(content, list):
                continue
            line_cwd = d.get("cwd") or cwd
            for block in content:
                if not (isinstance(block, dict) and block.get("type") == "tool_use"):
                    continue
                if stop_id and block.get("id") == stop_id:
                    return read
                inp = block.get("input") or {}
                if block.get("name") in ("Read", "Write") and inp.get("file_path"):
                    read.add(norm(inp["file_path"], line_cwd))
                elif block.get("name") == "Bash" and inp.get("command"):
                    read |= bash_read_paths(inp["command"], line_cwd)
    return read


def agent_transcript(transcript_path, agent_id):
    """Path of a subagent transcript next to the main one: <main stem>/subagents/agent-<id>.jsonl."""
    stem = os.path.splitext(transcript_path)[0]
    return os.path.join(stem, "subagents", f"agent-{agent_id}.jsonl")


def transcripts_for(call):
    """(paths, scope) of the transcripts that hold the calling agent's own history."""
    tp = call.get("transcript_path") or ""
    agent = call.get("agent_id") or call.get("agentId") or ""
    if agent and os.path.exists(agent_transcript(tp, agent)):
        return [agent_transcript(tp, agent)], "agent"
    # no agent id, or its transcript file is not where expected: fall back to the lenient union
    sub_dir = os.path.join(os.path.splitext(tp)[0], "subagents")
    subs = []
    if tp and os.path.isdir(sub_dir):
        subs = [os.path.join(sub_dir, n) for n in sorted(os.listdir(sub_dir)) if n.endswith(".jsonl")]
    return [tp] + subs, ("union" if subs else "main")


def files_read_before(call, cwd):
    paths, scope = transcripts_for(call)
    read = set()
    for p in paths:
        read |= reads_in_transcript(p, cwd)
    return read, scope, paths


def log_dir():
    return os.environ.get("RBE_LOG_DIR") or os.path.expanduser("~/.claude/a41")


def log_line(name, record):
    try:
        os.makedirs(log_dir(), exist_ok=True)
        with open(os.path.join(log_dir(), name), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
    except Exception:
        pass


def log_payload_keys(call):
    """Once per distinct key set (top level plus tool_input), so the file stays small."""
    try:
        sig = sorted(call.keys()) + ["tool_input:" + k for k in sorted((call.get("tool_input") or {}).keys())]
        path = os.path.join(log_dir(), "payload-keys.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                if any(json.loads(l).get("keys") == sig for l in f if l.strip()):
                    return
        log_line("payload-keys.jsonl", {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "keys": sig,
                                        "tool": call.get("tool_name"),
                                        "agent_id": call.get("agent_id") or call.get("agentId"),
                                        "agent_type": call.get("agent_type")})
    except Exception:
        pass


def main():
    call = json.load(sys.stdin)
    log_payload_keys(call)
    tool = call.get("tool_name", "")
    if tool not in CHECKED:
        return 0
    cwd = call.get("cwd") or os.getcwd()
    target = norm((call.get("tool_input") or {}).get("file_path", ""), cwd)
    if not target or not os.path.exists(target):
        return 0
    read, scope, used = files_read_before(call, cwd)
    if target in read:
        return 0
    mode = os.environ.get("RBE_MODE", "hold").lower()
    log_line("warnings.jsonl", {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": mode, "tool": tool, "path": target,
                                "session": call.get("session_id"),
                                "agent": call.get("agent_id") or call.get("agentId") or "main",
                                "scope": scope, "transcripts": used,
                                "decision": "warn" if mode == "warn" else "hold"})
    msg = (f"read-before-edit: {target} was not read in this session. "
           f"Read it first, then edit.")
    if mode == "warn":
        print(msg, file=sys.stderr)
        # stderr on exit 0 reaches nobody: the JSON shows the warning to the user (systemMessage) and the model
        # (additionalContext) without blocking the call.
        print(json.dumps({"systemMessage": msg,
                          "hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": msg}}))
        return 0
    print(msg, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
