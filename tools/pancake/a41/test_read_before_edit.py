#!/usr/bin/env python3
"""Tests for read_before_edit_hook.py (A41). Run: python3 -I tools/pancake/a41/test_read_before_edit.py

The hook is a Claude Code PreToolUse hook. It gets the call as JSON on stdin (tool_name, tool_input, transcript_path)
and reads the session transcript (JSONL, assistant lines carry tool_use blocks in call order). It must:
  - allow an Edit of a file the session has already Read (earlier in the transcript);
  - block (exit 2, reason on stderr) an Edit of an existing file never Read in this session, in HOLD mode;
  - warn only (exit 0, warning on stderr) in WARN mode;
  - allow Edit of a file that does not exist yet (nothing to read);
  - not count an earlier Edit as a Read;
  - match paths written differently (relative to the cwd vs absolute, trailing slashes).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HOOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "read_before_edit_hook.py")


def tool_line(name, path):
    return json.dumps({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": name, "input": {"file_path": path}}]}}) + "\n"


class HookCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="rbe-")
        self.target = os.path.join(self.dir, "target.py")
        with open(self.target, "w", encoding="utf-8") as f:
            f.write("x = 1\n")
        self.transcript = os.path.join(self.dir, "session.jsonl")
        self.logdir = os.path.join(self.dir, "log")

    def write_transcript(self, lines):
        with open(self.transcript, "w", encoding="utf-8") as f:
            f.writelines(lines)

    def run_hook(self, file_path, mode="hold", tool="Edit", extra=None):
        env = dict(os.environ, RBE_MODE=mode, RBE_LOG_DIR=self.logdir)
        payload = {"tool_name": tool, "tool_input": {"file_path": file_path},
                   "transcript_path": self.transcript, "cwd": self.dir, "session_id": "t"}
        payload.update(extra or {})
        p = subprocess.run([sys.executable, "-I", HOOK], input=json.dumps(payload), capture_output=True,
                           text=True, env=env, timeout=60)
        return p.returncode, p.stdout, p.stderr


class ReadBeforeEdit(HookCase):
    def test_read_then_edit_is_allowed(self):
        self.write_transcript([tool_line("Read", self.target)])
        rc, _, err = self.run_hook(self.target)
        self.assertEqual(rc, 0, err)

    def test_edit_without_read_is_blocked_in_hold_mode(self):
        self.write_transcript([])
        rc, _, err = self.run_hook(self.target, mode="hold")
        self.assertEqual(rc, 2)
        self.assertIn("not read", err.lower())

    def test_edit_without_read_only_warns_in_warn_mode(self):
        self.write_transcript([])
        rc, out, err = self.run_hook(self.target, mode="warn")
        self.assertEqual(rc, 0)
        self.assertIn("not read", err.lower())
        # the same warning as JSON, so the user and the model actually see it (stderr on exit 0 is invisible)
        d = json.loads(out)
        self.assertIn("not read", d["systemMessage"].lower())
        self.assertEqual(d["hookSpecificOutput"]["hookEventName"], "PreToolUse")
        self.assertIn("not read", d["hookSpecificOutput"]["additionalContext"].lower())

    def test_allowed_call_prints_nothing_in_warn_mode(self):
        self.write_transcript([tool_line("Read", self.target)])
        rc, out, err = self.run_hook(self.target, mode="warn")
        self.assertEqual((rc, out.strip(), err.strip()), (0, "", ""))

    def test_new_file_is_allowed(self):
        self.write_transcript([])
        rc, _, err = self.run_hook(os.path.join(self.dir, "new.py"), mode="hold")
        self.assertEqual(rc, 0, err)

    def test_an_earlier_edit_is_not_a_read(self):
        self.write_transcript([tool_line("Edit", self.target)])
        rc, _, _ = self.run_hook(self.target, mode="hold")
        self.assertEqual(rc, 2)

    def test_relative_and_absolute_paths_match(self):
        self.write_transcript([tool_line("Read", "target.py")])
        rc, _, err = self.run_hook(self.target, mode="hold")
        self.assertEqual(rc, 0, err)

    def test_read_tool_itself_is_not_checked(self):
        self.write_transcript([])
        rc, _, _ = self.run_hook(self.target, mode="hold", tool="Read")
        self.assertEqual(rc, 0)

    def test_write_is_checked_like_edit(self):
        self.write_transcript([])
        rc, _, _ = self.run_hook(self.target, mode="hold", tool="Write")
        self.assertEqual(rc, 2)


def px(path):
    """The path as a POSIX-style string.  Bash commands in the synthetic transcripts go through shlex in POSIX mode, which reads a
    backslash as an escape, so a Windows path with backslashes would be mangled; the hook runs on Linux, where paths already look
    like this.  The hook's norm() takes forward slashes on Windows too, so the checks mean the same thing on both."""
    return path.replace(os.sep, "/")


def bash_line(command, cwd=None):
    d = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "Bash", "input": {"command": command}}]}}
    if cwd:
        d["cwd"] = cwd
    return json.dumps(d) + "\n"


class SubagentAndBash(HookCase):
    """Synthetic transcripts: main session read, subagent read, Bash read, genuine unread, new file."""

    def write_agent(self, agent_id, lines):
        d = os.path.join(self.dir, "session", "subagents")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"agent-{agent_id}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(lines)

    def warnings(self):
        p = os.path.join(self.logdir, "warnings.jsonl")
        return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

    def test_main_session_read(self):
        self.write_transcript([tool_line("Read", self.target)])
        rc, out, err = self.run_hook(self.target, mode="warn")
        self.assertEqual((rc, out.strip(), err.strip()), (0, "", ""))
        self.assertEqual(self.warnings(), [])

    def test_subagent_read_in_its_own_transcript(self):
        # the main transcript has no Read; the subagent's own transcript has one
        self.write_transcript([])
        self.write_agent("A1", [tool_line("Read", self.target)])
        rc, out, err = self.run_hook(self.target, mode="warn", extra={"agent_id": "A1"})
        self.assertEqual((rc, out.strip(), err.strip()), (0, "", ""))
        self.assertEqual(self.warnings(), [])

    def test_subagent_does_not_inherit_a_sibling_or_main_read(self):
        self.write_transcript([tool_line("Read", self.target)])
        self.write_agent("A1", [tool_line("Read", self.target)])
        self.write_agent("A2", [])
        rc, _, _ = self.run_hook(self.target, mode="hold", extra={"agent_id": "A2"})
        self.assertEqual(rc, 2)
        w = self.warnings()
        self.assertEqual((len(w), w[0]["agent"], w[0]["scope"], w[0]["decision"]), (1, "A2", "agent", "hold"))

    def test_no_agent_id_accepts_a_read_in_any_session_transcript(self):
        self.write_transcript([])
        self.write_agent("A1", [tool_line("Read", self.target)])
        rc, _, err = self.run_hook(self.target, mode="hold")
        self.assertEqual(rc, 0, err)

    def test_bash_cat_sed_head_count_as_reads(self):
        t, d = px(self.target), px(self.dir)
        for cmd in (f"cat {t}", f"sed -n '1,40p' {t}", f"head -n 20 {t} | grep x",
                    f"cd {d} && cat target.py", f"grep -n x {t}", f"less {t}"):
            self.write_transcript([bash_line(cmd)])
            rc, _, err = self.run_hook(self.target, mode="hold")
            self.assertEqual(rc, 0, cmd + " " + err)

    def test_bash_that_does_not_view_the_file_is_not_a_read(self):
        for cmd in (f"ls {self.target}", f"echo {self.target}",
                    f"python3 {self.target}", f"cat {self.target}.bak"):
            self.write_transcript([bash_line(cmd)])
            rc, _, _ = self.run_hook(self.target, mode="hold")
            self.assertEqual(rc, 2, cmd)

    def test_a_file_the_agent_wrote_itself_counts_as_known(self):
        self.write_transcript([tool_line("Write", self.target)])
        rc, _, err = self.run_hook(self.target, mode="hold")
        self.assertEqual(rc, 0, err)
        self.write_transcript([bash_line(f"cat > {px(self.target)} <<'EOF'\nx = 2\nEOF"), ])
        rc, _, err = self.run_hook(self.target, mode="hold")
        self.assertEqual(rc, 0, err)

    def test_quoted_pipe_in_a_grep_pattern_does_not_hide_the_path(self):
        self.write_transcript([bash_line(f"grep -n 'foo\|bar' -A3 {px(self.target)} | head -20")])
        rc, _, err = self.run_hook(self.target, mode="hold")
        self.assertEqual(rc, 0, err)

    def test_agent_id_without_its_transcript_file_falls_back_to_union(self):
        self.write_transcript([tool_line("Read", self.target)])
        rc, _, err = self.run_hook(self.target, mode="hold", extra={"agent_id": "GONE"})
        self.assertEqual(rc, 0, err)

    def test_genuine_unread_is_logged_with_path_session_agent_decision(self):
        self.write_transcript([])
        rc, out, _ = self.run_hook(self.target, mode="warn")
        self.assertEqual(rc, 0)
        self.assertIn("not read", out.lower())
        w = self.warnings()
        self.assertEqual(len(w), 1)
        self.assertEqual((w[0]["path"], w[0]["session"], w[0]["agent"], w[0]["decision"], w[0]["tool"]),
                         (self.target, "t", "main", "warn", "Edit"))

    def test_new_file_is_allowed_and_not_logged(self):
        self.write_transcript([])
        rc, out, _ = self.run_hook(os.path.join(self.dir, "brand-new.py"), mode="warn", tool="Write")
        self.assertEqual((rc, out.strip()), (0, ""))
        self.assertEqual(self.warnings(), [])

    def test_payload_keys_are_logged_once_per_key_set(self):
        self.write_transcript([tool_line("Read", self.target)])
        for _ in range(3):
            self.run_hook(self.target, mode="warn")
        self.run_hook(self.target, mode="warn", extra={"agent_id": "A1"})
        lines = open(os.path.join(self.logdir, "payload-keys.jsonl"), encoding="utf-8").read().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("agent_id", json.loads(lines[1])["keys"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
